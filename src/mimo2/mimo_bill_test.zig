//! MiMo's bill tests that need MLX: they run in the MLX tier; the rest of mimo_bill.zig runs in test-host.
const std = @import("std");
const bills_policy = @import("../billing/policy.zig");
const mlx = @import("../mlx.zig");

/// MLX memory above where it started that one sliding layer's kv8 ring holds across one-row appends after its first
/// compaction, the pool emptied and, when `seed`, left 64 free 3-page buffers.
fn ringAppendHeld(seed: bool) !u64 {
    const kv_cache = @import("../kv_cache.zig");
    const s = mlx.gpuStream();
    var cache = try kv_cache.KVCache.initWithConfig(std.testing.allocator, 1, @import("../kv_quant.zig").KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.setSwaRing(128);
    var arrays: [4]mlx.mlx_array = undefined;
    for (&arrays, [_][4]c_int{ .{ 1, 8, 700, 192 }, .{ 1, 8, 700, 128 }, .{ 1, 8, 1, 192 }, .{ 1, 8, 1, 128 } }) |*a, shape| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(a, &shape, 4, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(a.*));
    }
    defer for (arrays) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try @import("../test_support.zig").seedMlxPool(s, 3 * 16384, if (seed) 64 else 0);
    var before: usize = 0;
    for (0..5) |step| {
        var view = try cache.update(0, arrays[if (step == 0) 0 else 2], arrays[if (step == 0) 1 else 3], s, 128);
        view.deinit();
        const e = &cache.entries[0];
        const bufs = [_]mlx.mlx_array{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array };
        const vec = mlx.mlx_vector_array_new_data(&bufs, bufs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        try mlx.check(mlx.mlx_synchronize(s));
        if (step == 0) {
            _ = mlx.mlx_get_active_memory(&before);
            _ = mlx.mlx_reset_peak_memory();
        }
    }
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    return peak -| before;
}

test "a kv8 sliding ring's appends on MLX stay inside the slot bill when MLX's pool holds buffers two pages past its scale rows" {
    try mlx.requireGpu();
    const cfg = @import("../billing/fixtures_test.zig").mimoV2FlashBillConfig();
    // Each append copies the ring's scale and bias rows off the page grid (640 rows of 48 B and 32 B); the slot bill
    // holds every sliding layer's copy.
    const copied = try ringAppendHeld(true) -| try ringAppendHeld(false);
    try std.testing.expect(copied > 0);
    try std.testing.expect(copied <= bills_policy.ringAppendCopyBytes(&cfg, 8) / 39);
}

test "mimo fp8Scratch guards tail-merge cap cliffs, o_proj width, and non-NAX fallback" {
    const t = std.testing;
    const mimo_bill = @import("mimo_bill.zig");
    const fp8_block = @import("../fp8_block.zig");
    const fp8_int8_nax = @import("../fp8_int8_nax.zig");

    const saved_ov = fp8_int8_nax.block_override;
    const saved_max = fp8_int8_nax.block_max_m;
    const saved_ref = fp8_block.reference_route;
    defer {
        fp8_int8_nax.block_override = saved_ov;
        fp8_int8_nax.block_max_m = saved_max;
        fp8_block.reference_route = saved_ref;
    }

    var cfg = @import("../billing/fixtures_test.zig").mimoV2FlashBillConfig();
    cfg.expert_layout = .mxfp4_individual;
    cfg.intermediate_size = 12288;
    fp8_block.reference_route = false;

    fp8_int8_nax.block_override = false;
    const bf16_bytes = mimo_bill.fp8Scratch(&cfg, 512).?;
    try t.expect(bf16_bytes > 100 * 1024 * 1024);

    fp8_int8_nax.block_override = null;
    {
        const matrix_on = @import("sushi_exl3").device.forceMatrix(true);
        defer matrix_on.end();

        try t.expect(fp8_int8_nax.takesBlock(512));
        // Finite cap admitting 512 but not 512 + TAIL_MERGE_MAX must retain the BF16 dequant bill.
        fp8_int8_nax.block_max_m = 512;
        try t.expectEqual(bf16_bytes, mimo_bill.fp8Scratch(&cfg, 512).?);

        // Uncapped takes the much smaller INT8 activation scratch bill through M=4096.
        fp8_int8_nax.block_max_m = std.math.maxInt(usize);
        const int8_512 = mimo_bill.fp8Scratch(&cfg, 512).?;
        const int8_2048 = mimo_bill.fp8Scratch(&cfg, 2048).?;
        try t.expect(int8_512 > 0 and int8_512 < bf16_bytes / 4);
        try t.expect(int8_2048 > int8_512 and int8_2048 < bf16_bytes);

        // Widening o_proj input past intermediate_size increases the billed INT8 scratch.
        var wide_o = cfg;
        wide_o.v_head_dim = 256;
        try t.expect(mimo_bill.fp8Scratch(&wide_o, 512).? > int8_512);

        // Reference route retains the full BF16 dequant bill.
        fp8_block.reference_route = true;
        try t.expectEqual(bf16_bytes, mimo_bill.fp8Scratch(&cfg, 512).?);
        fp8_block.reference_route = false;
    }
    {
        const matrix_off = @import("sushi_exl3").device.forceMatrix(false);
        defer matrix_off.end();
        try t.expect(!fp8_int8_nax.takesBlock(512));
        try t.expectEqual(bf16_bytes, mimo_bill.fp8Scratch(&cfg, 512).?);
    }
}

test "mimo Wave-3 producer fusion tightens wired fp8Scratch to unfused o_proj width and guards fallback" {
    const t = std.testing;
    const mimo_bill = @import("mimo_bill.zig");
    const fp8_block = @import("../fp8_block.zig");
    const fp8_int8_nax = @import("../fp8_int8_nax.zig");

    const saved_bov = fp8_int8_nax.block_override;
    const saved_bmax = fp8_int8_nax.block_max_m;
    const saved_ref = fp8_block.reference_route;
    defer {
        fp8_int8_nax.block_override = saved_bov;
        fp8_int8_nax.block_max_m = saved_bmax;
        fp8_block.reference_route = saved_ref;
    }
    fp8_int8_nax.block_override = null;
    fp8_int8_nax.block_max_m = std.math.maxInt(usize);
    fp8_block.reference_route = false;

    var fp8_cfg = @import("../billing/fixtures_test.zig").mimoV2FlashBillConfig();
    fp8_cfg.expert_layout = .mxfp4_individual;
    fp8_cfg.intermediate_size = 12288;

    const matrix_on = @import("sushi_exl3").device.forceMatrix(true);
    defer matrix_on.end();

    // Tightened fp8Scratch holds only unfused o_proj INT8 scratch (o_in=8192), strictly < unfused 2x widest_in (12288).
    const fused_2048 = mimo_bill.fp8Scratch(&fp8_cfg, 2048).?;
    const fused_4096 = mimo_bill.fp8Scratch(&fp8_cfg, 4096).?;
    const want_2048 = fp8_int8_nax.scratchBytesBlock(2048, 64 * 128);
    const want_4096 = fp8_int8_nax.scratchBytesBlock(4096, 64 * 128);
    const unfused_2x_2048 = 2 * fp8_int8_nax.scratchBytesBlock(2048, fp8_cfg.intermediate_size);
    try t.expectEqual(want_2048, fused_2048);
    try t.expectEqual(want_4096, fused_4096);
    try t.expect(fused_2048 < unfused_2x_2048 / 2);

    // Reference route and tail-merge cliff revert to full BF16 dequant scratch (widest is sliding QKV=14848 > 12288).
    const qkv_w: u64 = 64 * 192 + 8 * (192 + 128);
    const bf16_2048 = 2 * @max(@as(u64, fp8_cfg.intermediate_size), qkv_w) * @as(u64, fp8_cfg.hidden_size) * 2;
    fp8_block.reference_route = true;
    try t.expectEqual(bf16_2048, mimo_bill.fp8Scratch(&fp8_cfg, 2048).?);
    fp8_block.reference_route = false;

    fp8_int8_nax.block_max_m = 2048;
    try t.expectEqual(bf16_2048, mimo_bill.fp8Scratch(&fp8_cfg, 2048).?);
}
