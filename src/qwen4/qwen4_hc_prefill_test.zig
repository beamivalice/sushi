//! The hyper-connection prefill kernels against Flash-Next's compiled closures.
const trunk = @import("../trunk.zig");
const KVCache = trunk.KVCache;
const Trunk = trunk.Trunk;
const test_support = @import("../test_support.zig");
const attn256MaxDiff = test_support.attn256MaxDiff;
const attn256RandBf16 = test_support.attn256RandBf16;
const mlx = @import("../mlx.zig");
const qwen4_state = @import("qwen4_state.zig");
const standinOnes = trunk.standinOnes;
const std = @import("std");
const testing = std.testing;

fn hcRandBf16(rnd: std.Random, shape: []const c_int) !mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(u16, n);
    defer testing.allocator.free(buf);
    rnd.bytes(std.mem.sliceAsBytes(buf));
    for (buf) |*v| v.* = (v.* & 0x807F) | 0x3E80;
    return mlx.newData(buf.ptr, shape, .bfloat16);
}

test "hc prefill: pending write, normalized streams, native inject reduction and BF16 mix across shapes" {
    try mlx.requireGpu();
    const hp = @import("../hc_prefill.zig");
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
    const q4 = qwen4_state.stateOf(&xfm);
    @import("qwen4_hc.zig").compileQwen4Hc(&xfm);
    defer q4.clearCompiled();
    try testing.expect(q4.compiled_hc_write != null and q4.compiled_hc_mix != null);
    var prng = std.Random.DefaultPrng.init(0x91831);
    const rnd = prng.random();
    const eps = mlx.mlx_array_new_float(1e-6);
    defer _ = mlx.mlx_array_free(eps);
    for ([_][4]c_int{ .{ 2, 17, 4, 2560 }, .{ 1, 65, 4, 2560 }, .{ 1, 513, 4, 2560 }, .{ 1, 17, 1, 128 }, .{ 1, 33, 8, 4096 }, .{ 1, hp.max_seq, 4, 2560 } }) |shape| {
        const b = shape[0];
        const seq = shape[1];
        xfm.config.hc_count = @intCast(shape[2]);
        xfm.config.hidden_size = @intCast(shape[3]);
        const hc: c_int = @intCast(xfm.config.hc_count);
        const hidden: c_int = @intCast(xfm.config.hidden_size);
        const width = hc * hidden;
        const w = try attn256RandBf16(rnd, &.{ hc, hidden }, s);
        defer _ = mlx.mlx_array_free(w);
        const iw = try attn256RandBf16(rnd, &.{ width, hc }, s);
        defer _ = mlx.mlx_array_free(iw);
        try testing.expect(hp.eligible(b, seq, xfm.config.hc_count, xfm.config.hidden_size, iw, .bfloat16));
        const ones = try standinOnes(&.{hidden}, s);
        defer _ = mlx.mlx_array_free(ones);
        const x = try hcRandBf16(rnd, &.{ b, seq, hc, hidden });
        defer _ = mlx.mlx_array_free(x);
        const wo = try hcRandBf16(rnd, &.{ b, seq, 1, hidden });
        defer _ = mlx.mlx_array_free(wo);
        const wi = try hcRandBf16(rnd, &.{ b, seq, hc, 1 });
        defer _ = mlx.mlx_array_free(wi);
        try testing.expect((try hp.norm(s, x, w, .{ .ctx = null }, eps, b, seq, null)) == null);
        try testing.expect((try hp.norm(s, x, w, iw, eps, b, 16, null)) == null);
        var f32_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f32_w);
        try mlx.check(mlx.mlx_astype(&f32_w, w, .float32, s));
        try testing.expect((try hp.norm(s, x, f32_w, iw, eps, b, seq, null)) == null);
        try testing.expect((try hp.mix(s, x, x, b, seq + 1)) == null);
        const written = (try @import("qwen4_common.zig").applyClosure(q4.compiled_hc_write, &.{ x, wo, wi })) orelse return error.MissingCompiledHc;
        defer _ = mlx.mlx_array_free(written);
        for ([_]bool{ false, true }) |pending| {
            const stream = if (pending) written else x;
            const n = (try hp.norm(s, x, w, iw, eps, b, seq, if (pending) .{ .out = wo, .inj = wi } else null)) orelse return error.HcFusedDeclined;
            defer n.deinit();
            var state = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(state);
            try mlx.check(mlx.mlx_reshape(&state, n.stream, &[_]c_int{ b, seq, hc, hidden }, 4, s));
            try testing.expectEqual(@as(f32, 0), try attn256MaxDiff(state, stream, s));
            var rms = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rms);
            try mlx.check(mlx.mlx_fast_rms_norm(&rms, stream, ones, 1e-6, s));
            var normed = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(normed);
            try mlx.check(mlx.mlx_multiply(&normed, rms, w, s));
            try testing.expectEqual(@as(f32, 0), try attn256MaxDiff(n.normalized, normed, s));
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_reshape(&flat, normed, &[_]c_int{ b, seq, width }, 3, s));
            var raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(raw);
            try mlx.check(mlx.mlx_matmul(&raw, flat, iw, s));
            try testing.expectEqual(@as(f32, 0), try attn256MaxDiff(n.raw_inject, raw, s));
            const expected = (try @import("qwen4_common.zig").applyClosure(q4.compiled_hc_mix, &.{ x, normed })) orelse return error.MissingCompiledHc;
            defer _ = mlx.mlx_array_free(expected);
            const mixed = (try hp.mix(s, x, normed, b, seq)) orelse return error.HcFusedDeclined;
            defer _ = mlx.mlx_array_free(mixed);
            try testing.expectEqual(@as(f32, 0), try attn256MaxDiff(mixed, expected, s));
        }
    }
}

test "hc mix -> int8: bit-exact parity across HC 1..8, affine/fp8/mxfp8, tiny/NaN/Inf, MLX and Cooler" {
    try mlx.requireGpu();
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const hp = @import("../hc_prefill.zig");
    const qwen4_hc = @import("qwen4_hc.zig");
    const linear_mod = @import("../linear.zig");
    const affine_int8 = @import("../affine_int8_nax.zig");
    const fp8_int8 = @import("../fp8_int8_nax.zig");
    const sushi_exl3 = @import("sushi_exl3");

    const was_engine = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_engine);

    const streams = [_]mlx.mlx_stream{ mlx.gpuStream(), mlx.engine.stream() };
    const plans = [_]linear_mod.PreQuantPlan{ .affine_g64, .affine_g128, .fp8_block_g128, .mxfp8_g32 };
    var prng = std.Random.DefaultPrng.init(0x4C18_1007);
    const rnd = prng.random();

    for (streams) |s| {
        for ([_][4]c_int{ .{ 1, 19, 1, 128 }, .{ 1, 23, 2, 256 }, .{ 2, 17, 4, 256 }, .{ 1, 33, 8, 512 } }) |geo| {
            const batch = geo[0];
            const seq = geo[1];
            const hc = geo[2];
            const hidden = geo[3];
            const n: usize = @intCast(batch * seq * hc * hidden);
            const up_bits = try testing.allocator.alloc(u16, n);
            defer testing.allocator.free(up_bits);
            const norm_bits = try testing.allocator.alloc(u16, n);
            defer testing.allocator.free(norm_bits);
            for (up_bits) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 6.0)) >> 16);
            for (norm_bits) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 3.0)) >> 16);
            // Row 0: tiny values -> `tiny_grp`; Row 1: NaN; Row 2: +/-Inf.
            for (0..@as(usize, @intCast(hc * hidden))) |i| {
                up_bits[i] = 0xC180;
                norm_bits[i] = 0x0001 + @as(u16, @intCast(i % 13));
            }
            norm_bits[@as(usize, @intCast(hc * hidden)) + 2] = 0x7FC0;
            norm_bits[@as(usize, @intCast(2 * hc * hidden)) + 5] = 0x7F80;
            norm_bits[@as(usize, @intCast(2 * hc * hidden)) + 7] = 0xFF80;

            const up4_h = try mlx.newData(up_bits.ptr, &[_]c_int{ batch, seq, hc, hidden }, .bfloat16);
            defer _ = mlx.mlx_array_free(up4_h);
            var up4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(up4);
            try mlx.check(mlx.mlx_contiguous(&up4, up4_h, false, s));
            const n4_h = try mlx.newData(norm_bits.ptr, &[_]c_int{ batch, seq, hc, hidden }, .bfloat16);
            defer _ = mlx.mlx_array_free(n4_h);
            var n4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(n4);
            try mlx.check(mlx.mlx_contiguous(&n4, n4_h, false, s));
            try mlx.check(mlx.mlx_array_eval(up4));
            try mlx.check(mlx.mlx_array_eval(n4));

            const mixed_ref = (try hp.mix(s, up4, n4, batch, seq)) orelse return error.HcFusedDeclined;
            defer _ = mlx.mlx_array_free(mixed_ref);

            for (plans) |plan| {
                const want: linear_mod.PreQuantActivation = switch (plan) {
                    .affine_g64 => .{ .affine = (try affine_int8.quantizeRows(s, mixed_ref, 64, false)) orelse return error.TestUnexpectedResult },
                    .affine_g128 => .{ .affine = (try affine_int8.quantizeRows(s, mixed_ref, 128, false)) orelse return error.TestUnexpectedResult },
                    .fp8_block_g128 => blk_ref: {
                        var flat2 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(flat2);
                        try mlx.check(mlx.mlx_reshape(&flat2, mixed_ref, &[_]c_int{ batch * seq, hidden }, 2, s));
                        break :blk_ref .{ .fp8 = (try fp8_int8.quantizeRowsGs(s, flat2, false, 128)) orelse return error.TestUnexpectedResult };
                    },
                    .mxfp8_g32 => blk_ref: {
                        var flat2 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(flat2);
                        try mlx.check(mlx.mlx_reshape(&flat2, mixed_ref, &[_]c_int{ batch * seq, hidden }, 2, s));
                        break :blk_ref .{ .fp8 = (try fp8_int8.quantizeRowsGs(s, flat2, false, 32)) orelse return error.TestUnexpectedResult };
                    },
                    .none => unreachable,
                };
                defer want.deinit();

                const calls_before = qwen4_hc.hc_mix_int8_calls;
                const got = (try qwen4_hc.hcMixPreQuant(s, up4, n4, batch, seq, plan)) orelse return error.TestUnexpectedResult;
                defer got.deinit();
                try testing.expectEqual(calls_before + 1, qwen4_hc.hc_mix_int8_calls);

                const wq = switch (want) {
                    .affine => |a| a.xq,
                    .fp8 => |f| f.xq,
                };
                const ws = switch (want) {
                    .affine => |a| a.xs,
                    .fp8 => |f| f.xs,
                };
                const gq = switch (got) {
                    .affine => |a| a.xq,
                    .fp8 => |f| f.xq,
                };
                const gs = switch (got) {
                    .affine => |a| a.xs,
                    .fp8 => |f| f.xs,
                };
                try testing.expectEqualSlices(c_int, mlx.getShape(wq), mlx.getShape(gq));
                try testing.expectEqualSlices(c_int, mlx.getShape(ws), mlx.getShape(gs));
                const eval_vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ wq, gq, ws, gs }, 4);
                defer _ = mlx.mlx_vector_array_free(eval_vec);
                try mlx.check(mlx.mlx_eval(eval_vec));
                _ = mlx.mlx_synchronize(s);
                try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(wq).?[0..mlx.mlx_array_size(wq)], mlx.mlx_array_data_uint8(gq).?[0..mlx.mlx_array_size(gq)]);
                const wsd = mlx.mlx_array_data_float32(ws).?[0..mlx.mlx_array_size(ws)];
                const gsd = mlx.mlx_array_data_float32(gs).?[0..mlx.mlx_array_size(gs)];
                for (wsd, gsd) |a, b| {
                    if (std.math.isNan(a)) {
                        try testing.expect(std.math.isNan(b));
                    } else {
                        try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
                    }
                }
            }
            // Guard checks: bad seq, plan=.none, and non-NAX decline cleanly.
            try testing.expect((try qwen4_hc.hcMixPreQuant(s, up4, n4, batch, seq + 1, .affine_g64)) == null);
            try testing.expect((try qwen4_hc.hcMixPreQuant(s, up4, n4, batch, seq, .none)) == null);
            {
                const no_nax = sushi_exl3.device.forceMatrix(false);
                defer no_nax.end();
                try testing.expect((try qwen4_hc.hcMixPreQuant(s, up4, n4, batch, seq, .affine_g64)) == null);
            }
        }
    }
}

test "hc prefill up+mix NAX: bit-equal to quantized up projection then the mix across Qwen4 shapes" {
    try mlx.requireGpu();
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable() or !nax_gate.qsaNaxOsOk()) return error.SkipZigTest;
    const hp = @import("../hc_prefill.zig");
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x4D1F);
    const rnd = prng.random();
    // seq, hidden, low rank (4 * hidden / 8), bits: Qwen4-35B-A3B and Flash-Next (H=2560, R=320) across 4/5/6/8-bit.
    for ([_][4]c_int{ .{ 65, 2048, 256, 8 }, .{ 300, 2048, 256, 4 }, .{ 2048, 2560, 320, 8 }, .{ 131, 2560, 320, 5 }, .{ 4097, 2048, 256, 6 }, .{ 8703, 2048, 256, 8 } }) |geo| {
        const seq = geo[0];
        const hidden = geo[1];
        const r = geo[2];
        const bits: u32 = @intCast(geo[3]);
        const act = try attn256RandBf16(rnd, &.{ 1, seq, r }, s);
        defer _ = mlx.mlx_array_free(act);
        const normed = try attn256RandBf16(rnd, &.{ 1, seq, 4, hidden }, s);
        defer _ = mlx.mlx_array_free(normed);
        const wf = try attn256RandBf16(rnd, &.{ 4 * hidden, r }, s);
        defer _ = mlx.mlx_array_free(wf);
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, wf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
        var q: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (q) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (&q, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, qv, i));
        // Reference: MLX's quantized matmul then the mix kernel, exactly what `upMix` replaces.
        var up = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up);
        try mlx.check(mlx.mlx_quantized_matmul(&up, act, q[0], q[1], q[2], true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", s));
        var up4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up4);
        try mlx.check(mlx.mlx_reshape(&up4, up, &[_]c_int{ 1, seq, 4, hidden }, 4, s));
        const want = (try hp.mix(s, up4, normed, 1, seq)) orelse return error.HcFusedDeclined;
        defer _ = mlx.mlx_array_free(want);
        const got = (try hp.upMix(s, act, q[0], q[1], q[2], normed, bits, 64, 1, seq)) orelse return error.UpMixDeclined;
        defer _ = mlx.mlx_array_free(got);
        try testing.expectEqual(@as(f32, 0), try attn256MaxDiff(got, want, s));
        // Off its layout (group 32) and off prefill geometry (S=16) it declines rather than mis-summing.
        try testing.expect((try hp.upMix(s, act, q[0], q[1], q[2], normed, bits, 32, 1, seq)) == null);
        try testing.expect((try hp.upMix(s, act, q[0], q[1], q[2], normed, bits, 64, 1, 16)) == null);
    }
}

test "hc prefill: hcReadPendingPreQuant declines non-bf16 norm_w cleanly without mutating h or pending" {
    try mlx.requireGpu();
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const qwen4_hc = @import("qwen4_hc.zig");
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
    xfm.config.hc_count = 4;
    xfm.config.hidden_size = 128;
    xfm.config.rms_norm_eps = 1e-6;

    var prng = std.Random.DefaultPrng.init(0x9C11);
    const rnd = prng.random();
    var h = try hcRandBf16(rnd, &.{ 1, 20, 4 * 128 });
    defer _ = mlx.mlx_array_free(h);
    const pend_out = try hcRandBf16(rnd, &.{ 1, 20, 128 });
    const pend_inj = try hcRandBf16(rnd, &.{ 1, 20, 4, 1 });
    var pending: ?qwen4_hc.HcPending = .{ .out = pend_out, .inj = pend_inj };
    defer if (pending) |*pd| pd.deinit();

    var norm_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(norm_f32);
    try mlx.check(mlx.mlx_ones(&norm_f32, &[_]c_int{ 4, 128 }, 2, .float32, s));
    const w: trunk.HcWeights = .{ .norm_w = norm_f32, .down_w = .{}, .down_s = .{}, .down_b = .{}, .up_w = .{}, .up_s = .{}, .up_b = .{} };

    const orig_h_ctx = h.ctx;
    const orig_out_ctx = pend_out.ctx;
    const res = try qwen4_hc.hcReadPendingPreQuant(&xfm, &h, &w, 1, 20, &pending, .affine_g64);
    try testing.expect(res == null);
    try testing.expectEqual(orig_h_ctx, h.ctx);
    try testing.expect(pending != null);
    try testing.expectEqual(orig_out_ctx, pending.?.out.ctx);
}
