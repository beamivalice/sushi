//! Where a Flash-Next load runs, decided once at the load: Sushi Cooler, the engine of our own, or MLX.
const std = @import("std");
const mlx = @import("../mlx.zig");
const ModelConfig = @import("../model.zig").ModelConfig;

const sushi_exl3 = @import("sushi_exl3");
const expectError = @import("../test_expect.zig").expectError;

fn isExl3Codebook(cb: sushi_exl3.format.Codebook) bool {
    return cb == .mcg or cb == .mul1;
}

fn isTrellisCodebook(cb: sushi_exl3.format.Codebook) bool {
    return cb.hasTable() or isExl3Codebook(cb);
}

fn trunkAndMtpCoolerOk(config: *const ModelConfig) bool {
    if (config.mtp_expert_quant) |m| if (!isTrellisCodebook(m.codebook)) return false;
    const t = config.trunk_quant orelse return true;
    // `trunk_stq` decodes STQ-tabled trunk banks only; EXL3 packs with an affine trunk leave `trunk_quant == null`.
    return t.codebook.hasTable();
}

/// An STQ pack: its routed experts are trellis banks of an STQ codebook (`std1`, `spec1`, `pair1`), its trunk affine
/// or STQ banks, and its optional `mtp_quant` an STQ or EXL3 (`mcg`, `mul1`) codebook.
pub fn isStq(config: *const ModelConfig) bool {
    if (config.expert_layout != .exl3_k4 or !config.expert_quant_codebook.hasTable()) return false;
    return trunkAndMtpCoolerOk(config);
}

/// An EXL3 trellis pack: its routed experts are trellis banks of `.mcg` or `.mul1`, its trunk affine (or STQ banks),
/// and its optional `mtp_quant` an EXL3 or STQ codebook.
pub fn isExl3(config: *const ModelConfig) bool {
    if (config.expert_layout != .exl3_k4 or !isExl3Codebook(config.expert_quant_codebook)) return false;
    return trunkAndMtpCoolerOk(config);
}

/// The formats a Flash-Next load runs on Sushi Cooler, and no other: trellis packs (STQ `.std1`/`.spec1`/`.pair1`
/// and EXL3 `.mcg`/`.mul1`) and the release's own BF16 checkpoint. Pure affine and MXFP4 packs keep MLX.
pub const Format = enum {
    stq,
    exl3,
    bf16,

    pub fn isTrellis(self: Format) bool {
        return self == .stq or self == .exl3;
    }
};

pub fn formatOf(config: *const ModelConfig) ?Format {
    if (isStq(config)) return .stq;
    if (isExl3(config)) return .exl3;
    const bf16_experts = config.expert_layout == .bf16_individual or config.expert_layout == .bf16_fused;
    if (bf16_experts and config.quant_bits == 0 and config.trunk_quant == null) return .bf16;
    return null;
}

/// The loads a Flash-Next pack cannot run on Sushi Cooler (`cooler_side.sideOf` asks): any but its formats,
/// or a load carrying a DFlash2 sidecar (`--drafter`, which runs on MLX until DFlash2 rounds run on Cooler plans).
pub fn coolerGap(config: *const ModelConfig) ?[]const u8 {
    if (formatOf(config) == null) return "Sushi Cooler runs Flash-Next's STQ/EXL3 packs and its BF16 checkpoint only";
    if (config.dflash.loaded) return "Sushi Cooler does not support DFlash2 (--drafter) on Flash-Next yet";
    return null;
}

test "qwen4 cooler: STQ/EXL3 packs and the BF16 checkpoint take the engine, no other format, and the opt-out outranks it" {
    const cooler_side = @import("../cooler_side.zig");
    var c: ModelConfig = .{ .model_type = "qwen4_exp", .expert_layout = .exl3_k4, .expert_quant_codebook = .spec1, .cooler = .{ .for_test = true } };
    try std.testing.expectEqual(@as(?Format, .stq), formatOf(&c));
    try std.testing.expect(cooler_side.sideOf(&c) == .engine);
    c.trunk_quant = .{ .codebook = .spec1 };
    try std.testing.expect(cooler_side.sideOf(&c) == .engine);
    c.expert_quant_codebook = .std1;
    try std.testing.expect(cooler_side.sideOf(&c) == .engine);
    c.expert_quant_codebook = .pair1;
    try std.testing.expect(cooler_side.sideOf(&c) == .engine);
    c.mtp_expert_quant = .{ .rate = .{ .n = 64 }, .codebook = .spec1, .window = .w15 };
    try std.testing.expect(cooler_side.sideOf(&c) == .engine);
    c.mtp_expert_quant = .{ .rate = .{ .n = 64 }, .codebook = .mcg, .window = .w15 };
    try std.testing.expect(cooler_side.sideOf(&c) == .engine);
    c.mtp_expert_quant = .{ .rate = .{ .n = 64 }, .codebook = .mul1, .window = .w16 };
    try std.testing.expect(cooler_side.sideOf(&c) == .engine);
    c.mtp_expert_quant = .{ .rate = .{ .n = 64 }, .codebook = .alpha, .window = .w15 };
    try std.testing.expect(cooler_side.sideOf(&c) == .mlx_gap);
    c.mtp_expert_quant = null;
    c.expert_quant_codebook = .spec1;
    c.cooler.ask = .flag;
    try std.testing.expect(cooler_side.sideOf(&c) == .mlx_by_flag);
    c.cooler.ask = .setting;
    try std.testing.expect(cooler_side.sideOf(&c) == .mlx_by_setting);
    c.cooler.ask = .none;
    // Non-STQ trunk_quant remains off Cooler even on trellis experts (`trunk_stq` is STQ-only).
    c.trunk_quant = .{ .codebook = .mcg };
    try std.testing.expect(cooler_side.sideOf(&c) == .mlx_gap);
    // EXL3 (.mcg / .mul1) packs with affine trunk (`trunk_quant == null`) run on Sushi Cooler.
    c.trunk_quant = null;
    c.quant_bits = 8;
    c.expert_quant_codebook = .mcg;
    c.expert_quant_window = .w15;
    try std.testing.expectEqual(@as(?Format, .exl3), formatOf(&c));
    try std.testing.expect(cooler_side.sideOf(&c) == .engine);
    c.expert_quant_codebook = .mul1;
    c.expert_quant_window = .w16;
    try std.testing.expectEqual(@as(?Format, .exl3), formatOf(&c));
    try std.testing.expect(cooler_side.sideOf(&c) == .engine);
    // Non-STQ trunk_quant on EXL3 experts still routes off Cooler.
    c.trunk_quant = .{ .codebook = .mul1 };
    try std.testing.expect(cooler_side.sideOf(&c) == .mlx_gap);
    c.trunk_quant = null;
    // Unsupported `.alpha` routed experts stay off Cooler.
    c.expert_quant_codebook = .alpha;
    try std.testing.expect(cooler_side.sideOf(&c) == .mlx_gap);
    c.expert_quant_codebook = .spec1;
    c.quant_bits = 0;
    c.expert_layout = .bf16_individual;
    try std.testing.expectEqual(@as(?Format, .bf16), formatOf(&c));
    try std.testing.expect(cooler_side.sideOf(&c) == .engine);
    c.quant_bits = 4;
    try std.testing.expectEqualStrings("Sushi Cooler runs Flash-Next's STQ/EXL3 packs and its BF16 checkpoint only", cooler_side.sideOf(&c).mlx_gap);
    c.expert_layout = .quantized_split;
    try std.testing.expect(cooler_side.sideOf(&c) == .mlx_gap);
    c.quant_bits = 0;
    c.expert_layout = .mxfp4_split;
    try std.testing.expect(cooler_side.sideOf(&c) == .mlx_gap);
    c.expert_layout = .exl3_k4;
    c.cooler.for_test = null;
    try std.testing.expect(cooler_side.sideOf(&c) == .mlx_in_test);
}

test "qwen4 cooler: DFlash2 (--drafter) routes off Sushi Cooler cleanly via coolerGap" {
    const cooler_side = @import("../cooler_side.zig");
    var c: ModelConfig = .{ .model_type = "qwen4_exp", .expert_layout = .exl3_k4, .expert_quant_codebook = .spec1, .cooler = .{ .for_test = true }, .dflash = .{ .loaded = true } };
    try std.testing.expect(cooler_side.sideOf(&c) == .mlx_gap);
}

test "qwen4 sample plan: kept refuses when all token slots are held instead of escaping onto arena, and preserves lazy shape" {
    const t = std.testing;
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const qwen4_plan = @import("qwen4_plan.zig");
    const qwen4_sample = @import("qwen4_sample_plan.zig");

    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const page: u64 = 65536;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.s = s;
    const p = try t.allocator.create(qwen4_plan.Plans);
    p.* = .{ .gpa = t.allocator, .reach = 64, .joined = 1 };
    defer {
        p.sample.deinit();
        t.allocator.destroy(p);
    }
    p.sample.planned = true;
    try qwen4_sample.makeTokens(&xfm, &p.sample);
    xfm.arch_state.qwen4.plans = p;

    // 1. Verify shape preservation: a 1-D [1] lazy token must return a 1-D [1] view, and 0-D [] a 0-D [] view.
    {
        try t.expect(try qwen4_sample.begin(&xfm, .{ .entry = .step, .rows = 1 }));
        var val: u32 = 42;
        const lazy1 = try mlx.newData(&val, &[_]c_int{1}, .uint32);
        const out1 = try qwen4_sample.token(&xfm, lazy1);
        defer _ = mlx.mlx_array_free(out1);
        try t.expectEqual(@as(usize, 1), mlx.mlx_array_ndim(out1));
    }
    {
        try t.expect(try qwen4_sample.begin(&xfm, .{ .entry = .step, .rows = 1 }));
        var val: u32 = 7;
        const lazy0 = try mlx.newData(&val, &.{}, .uint32);
        const out0 = try qwen4_sample.token(&xfm, lazy0);
        defer _ = mlx.mlx_array_free(out0);
        try t.expectEqual(@as(usize, 0), mlx.mlx_array_ndim(out0));
    }

    // 2. Hold references to all 32 token slots so none is sole. `token()` must fail cleanly with
    // `Qwen4SampleTokensHeld` (NOT `PlanEscape` and NOT clobbering `p.sample.tokens[turn]`!).
    var held: [qwen4_sample.token_slots]mlx.mlx_array = undefined;
    var n_held: usize = 0;
    defer for (held[0..n_held]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (0..qwen4_sample.token_slots) |i| {
        try t.expect(try qwen4_sample.begin(&xfm, .{ .entry = .step, .rows = 1 }));
        var val: u32 = @intCast(i);
        const lazy = try mlx.newData(&val, &[_]c_int{1}, .uint32);
        held[i] = try qwen4_sample.token(&xfm, lazy);
        n_held = i + 1;
    }

    try t.expect(try qwen4_sample.begin(&xfm, .{ .entry = .step, .rows = 1 }));
    var extra: u32 = 999;
    const lazy_extra = try mlx.newData(&extra, &[_]c_int{1}, .uint32);
    try expectError(error.Qwen4SampleTokensHeld, qwen4_sample.token(&xfm, lazy_extra));
}

test "qwen4 plan: keepInFixedSlice refuses null slots under sealed pool and makePassFixed scales with max_concurrent" {
    const t = std.testing;
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const mlx_pages = @import("../mlx_pages.zig");
    const qwen4_plan = @import("qwen4_plan.zig");

    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    // 1. Partially-filled bank under a sealed pool: holding slot 0 must fail with Qwen4FixedBlocksHeld,
    // never escape to allocate slot 1 on a closed pool.
    var bank: [4]?mlx.mlx_array = @splat(null);
    defer for (&bank) |*b| if (b.*) |a| {
        _ = mlx.mlx_array_free(a);
        b.* = null;
    };
    {
        const w = core.widePhase();
        defer w.end();
        bank[0] = (try mlx_pages.ringBuffer(&.{ 8, 1 }, .bfloat16, s)).array;
    }
    var held_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(held_view);
    {
        const w = core.widePhase();
        defer w.end();
        try mlx.check(mlx.mlx_slice(&held_view, bank[0].?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 4, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    }
    var vals = [_]f32{ 1, 2, 3, 4 };
    const src_f32 = try mlx.newData(&vals, &[_]c_int{ 1, 4 }, .float32);
    defer _ = mlx.mlx_array_free(src_f32);
    var src = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(src);
    {
        const w = core.widePhase();
        defer w.end();
        try mlx.check(mlx.mlx_astype(&src, src_f32, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(src));
    }
    const prev_gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.gatePool(prev_gate);

    var turn: usize = 0;
    try expectError(error.Qwen4FixedBlocksHeld, qwen4_plan.keepInFixedSlice(&bank, &turn, &src, 1, s));
    try t.expect(bank[1] == null);

    // 2. makePassFixed must size hidden_fixed, hidden_all_fixed, glue_bf16, and mtp_*_fixed for max_concurrent > 8.
    core.gatePool(.open);
    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.config.vocab_size = 64;
    xfm.config.hidden_size = 32;
    xfm.config.hc_count = 4;
    xfm.config.max_concurrent = 16;

    const p = try t.allocator.create(qwen4_plan.Plans);
    p.* = .{ .gpa = t.allocator, .reach = 64, .joined = 8, .has_mtp = true };
    defer {
        p.deinit();
        t.allocator.destroy(p);
    }
    try p.makeLogitsBlocks(&xfm);
    try p.makePassFixed(&xfm);
    try t.expect(p.verify_logits_fixed[17] != null);
    try t.expect(p.verify_logits_fixed[18] == null);
    try t.expect(p.hidden_fixed[23] != null);
    try t.expect(p.hidden_all_fixed[23] != null);
    try t.expect(p.glue_bf16[19] != null);
    try t.expect(p.mtp_logits_fixed[15][0] != null);
    try t.expect(p.mtp_stream_fixed[15][0] != null);
    try t.expect(p.mtp_mixed_fixed[15][0] != null);

    // 3. Streamed MTP config (joined == 0, max_concurrent == 1, as QWEN4_BF16_TINY) must still pre-allocate
    // enough verify_logits_fixed slots for warmupSpecVerify / live multi-slot ungrouped verify under a sealed pool,
    // and scale glue_f32_vocab / glue_f32_verify when max_concurrent > 1.
    xfm.config.max_concurrent = 1;
    xfm.config.vocab_size = 2048;
    const p_stream = try t.allocator.create(qwen4_plan.Plans);
    p_stream.* = .{ .gpa = t.allocator, .reach = 64, .joined = 0, .has_mtp = true };
    defer {
        p_stream.deinit();
        t.allocator.destroy(p_stream);
    }
    try p_stream.makeLogitsBlocks(&xfm);
    try p_stream.makePassFixed(&xfm);
    try t.expect(p_stream.verify_logits_fixed[9] != null);
    try t.expect(p_stream.verify_logits_fixed[10] == null);
    try t.expect(p_stream.glue_f32_vocab[7] != null);
    try t.expect(p_stream.glue_f32_vocab[8] == null);
    try t.expect(p_stream.glue_f32_verify[1] != null);
    try t.expect(p_stream.glue_f32_verify[2] == null);

    xfm.config.max_concurrent = 4;
    const p_stream_conc = try t.allocator.create(qwen4_plan.Plans);
    p_stream_conc.* = .{ .gpa = t.allocator, .reach = 64, .joined = 0, .has_mtp = true };
    defer {
        p_stream_conc.deinit();
        t.allocator.destroy(p_stream_conc);
    }
    try p_stream_conc.makeLogitsBlocks(&xfm);
    try p_stream_conc.makePassFixed(&xfm);
    try t.expect(p_stream_conc.glue_f32_vocab[31] != null);
    try t.expect(p_stream_conc.glue_f32_vocab[32] == null);
    try t.expect(p_stream_conc.glue_f32_verify[3] != null);
    try t.expect(p_stream_conc.glue_f32_verify[4] == null);

    xfm.config.max_concurrent = 1;
    xfm.config.vocab_size = 64;
    const p_plain = try t.allocator.create(qwen4_plan.Plans);
    p_plain.* = .{ .gpa = t.allocator, .reach = 64, .joined = 0, .has_mtp = false };
    defer {
        p_plain.deinit();
        t.allocator.destroy(p_plain);
    }
    try p_plain.makeLogitsBlocks(&xfm);
    try p_plain.makePassFixed(&xfm);
    try t.expect(p_plain.verify_logits_fixed[1] != null);
    try t.expect(p_plain.verify_logits_fixed[2] == null);

    var big_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(big_bf16);
    {
        const w = core.widePhase();
        defer w.end();
        try mlx.check(mlx.mlx_zeros(&big_bf16, &[_]c_int{ 1, 2, 2048 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(big_bf16));
    }

    try core.closePool(.refuse);
    var held_verify: [10]mlx.mlx_array = @splat(.{});
    defer for (&held_verify) |*a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };
    for (held_verify[0..8]) |*out| {
        var copy = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&copy, src));
        errdefer _ = mlx.mlx_array_free(copy);
        try qwen4_plan.keepInFixedSlice(&p_stream.verify_logits_fixed, &p_stream.verify_logits_turn, &copy, 1, s);
        out.* = copy;
    }
    // `keepGlue` must route verify-sized bf16 tensors (> decode_logits_fixed cap) into the remaining
    // `verify_logits_fixed` slots without overwriting held slots or growing on a sealed pool, and refuse when full.
    xfm.config.vocab_size = 2048;
    xfm.arch_state.qwen4.plans = p_stream;
    defer xfm.arch_state.qwen4.plans = null;
    for (held_verify[8..10]) |*out| {
        var copy = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&copy, big_bf16));
        errdefer _ = mlx.mlx_array_free(copy);
        try qwen4_plan.keepGlue(&xfm, &copy);
        out.* = copy;
    }
    {
        var extra = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&extra, big_bf16));
        defer _ = mlx.mlx_array_free(extra);
        try expectError(error.Qwen4FixedBlocksHeld, qwen4_plan.keepGlue(&xfm, &extra));
        try t.expect(p_stream.verify_logits_fixed[10] == null);
    }
    // Non-MTP small-vocab `keepGlue` must fall through null `glue_bf16_small` to `decode_logits_fixed`.
    xfm.config.vocab_size = 64;
    xfm.arch_state.qwen4.plans = p_plain;
    {
        var small_copy = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&small_copy, src));
        defer _ = mlx.mlx_array_free(small_copy);
        try qwen4_plan.keepGlue(&xfm, &small_copy);
    }
}

const Trunk = @import("../trunk.zig").Trunk;
const layer_weights = @import("../layer_weights.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");

/// Every weight a Flash-Next load holds: the trunk's, the final mixer's, the MTP head's, and the loop adapter's.
pub fn appendWeights(xfm: *const Trunk, vec: mlx.mlx_vector_array) !void {
    try xfm.appendWeights(vec);
    const q = &xfm.arch_state.qwen4;
    if (q.mixer) |*mx| layer_weights.appendStructArrays(vec, mx);
    if (q.mtp) |*h| {
        layer_weights.appendStructArrays(vec, h);
        layer_weights.appendStructArrays(vec, &h.mixer);
        layer_weights.appendLayerWeights(vec, &h.layer);
        if (h.rerank) |*rc| {
            for ([_]mlx.mlx_array{ rc.q.w, rc.q.s, rc.q.b }) |arr| if (arr.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, arr);
            };
        }
        for (h.owned) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_vector_array_append_value(vec, arr);
        };
    }
    if (q.loop) |lp| lp.appendWeights(vec);
}

/// On a Cooler load, every weight the init built with an op moves from the engine's pool into owned slab(s)
/// with a single GPU sync upfront.
pub fn ownBuiltWeights(xfm: *const Trunk) !void {
    const scope = mlx.engine.enter(xfm.s);
    defer scope.end();
    const all = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(all);
    try appendWeights(xfm, all);
    const n = mlx.mlx_vector_array_size(all);
    if (n == 0) return;
    const items = try xfm.allocator.alloc(mlx.mlx_array, n);
    defer {
        for (items) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr);
        };
        xfm.allocator.free(items);
    }
    @memset(items, .{});
    for (0..n) |i| {
        try mlx.check(mlx.mlx_vector_array_get(&items[i], all, i));
    }
    try model_weights.ownInPlaceBatch(xfm.allocator, items);
}

test "qwen4 cooler: ownBuiltWeights packs pool-built trunk weights into 1 owned slab with bit-exact bytes and zero leaks" {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    mlx.engine.close();

    const regions0 = model_weights.ownedRegionCount();
    const owned0 = model.owned_bytes.load(.monotonic);
    const mapped0 = mlx.engine.stats().mapped_bytes;

    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.allocator = t.allocator;
    xfm.s = s;
    xfm.emb = .{};
    xfm.head = .{};
    xfm.moe_layers = null;
    defer {
        for ([_]*mlx.mlx_array{ &xfm.emb.w, &xfm.emb.s, &xfm.head.w }) |p| {
            if (p.ctx != null) {
                _ = mlx.mlx_array_free(p.*);
                p.* = .{};
            }
        }
        mlx.engine.close();
    }

    const scale = mlx.engine.mlx_array_new_data(&[_]f32{3.0}, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scale);
    var src0: [64]f32 = undefined;
    var src1: [32]f32 = undefined;
    var src2: [48]f32 = undefined;
    for (&src0, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    for (&src1, 0..) |*v, i| v.* = @floatFromInt(i + 100);
    for (&src2, 0..) |*v, i| v.* = @floatFromInt(i + 200);
    const h0 = mlx.engine.mlx_array_new_data(&src0, &[_]c_int{ 8, 8 }, 2, .float32);
    defer _ = mlx.mlx_array_free(h0);
    const h1 = mlx.engine.mlx_array_new_data(&src1, &[_]c_int{32}, 1, .float32);
    defer _ = mlx.mlx_array_free(h1);
    const h2 = mlx.engine.mlx_array_new_data(&src2, &[_]c_int{ 6, 8 }, 2, .float32);
    defer _ = mlx.mlx_array_free(h2);
    try mlx.check(mlx.mlx_multiply(&xfm.emb.w, h0, scale, s));
    try mlx.check(mlx.mlx_multiply(&xfm.emb.s, h1, scale, s));
    try mlx.check(mlx.mlx_multiply(&xfm.head.w, h2, scale, s));

    try ownBuiltWeights(&xfm);
    try t.expectEqual(regions0 + 1, model_weights.ownedRegionCount());
    for ([_]mlx.mlx_array{ xfm.emb.w, xfm.emb.s, xfm.head.w }) |arr| {
        try t.expect(model_weights.ownsPointer(mlx.engine.storePointer(arr)));
    }
    const got0 = mlx.mlx_array_data_float32(xfm.emb.w).?[0..64];
    const got1 = mlx.mlx_array_data_float32(xfm.emb.s).?[0..32];
    const got2 = mlx.mlx_array_data_float32(xfm.head.w).?[0..48];
    for (src0, got0) |v, g| try t.expectEqual(v * 3.0, g);
    for (src1, got1) |v, g| try t.expectEqual(v * 3.0, g);
    for (src2, got2) |v, g| try t.expectEqual(v * 3.0, g);

    for ([_]*mlx.mlx_array{ &xfm.emb.w, &xfm.emb.s, &xfm.head.w }) |p| {
        _ = mlx.mlx_array_free(p.*);
        p.* = .{};
    }
    mlx.engine.close();
    try t.expectEqual(regions0, model_weights.ownedRegionCount());
    try t.expectEqual(owned0, model.owned_bytes.load(.monotonic));
    try t.expectEqual(mapped0, mlx.engine.stats().mapped_bytes);
}

test "qwen4 cooler: ownBuiltWeights discovers and slab-owns every Linear-only weight without misses or double-counts" {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    mlx.engine.close();

    const regions0 = model_weights.ownedRegionCount();
    const owned0 = model.owned_bytes.load(.monotonic);
    const mapped0 = mlx.engine.stats().mapped_bytes;

    const scale = mlx.engine.mlx_array_new_data(&[_]f32{2.0}, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scale);

    // Build 18 distinct pool-backed arrays covering every Linear-only field whose *_w shadow was removed:
    // DenseMlpWeights.{gate(1), up(3), down(1)}, HcWeights.inject(3), MoeMlpWeights.{router(3), shared_expert_gate(1)},
    // mixer.inject(1), Qwen4Mtp.{fc_emb(3), fc_hid(1)} + 1 shadowed control (hc.down_w + hc.down) = 18 arrays.
    var pool_arrs: [18]mlx.mlx_array = @splat(.{});
    defer {
        for (&pool_arrs) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
            a.* = .{};
        };
        mlx.engine.close();
    }
    for (&pool_arrs, 0..) |*dst, idx| {
        var host: [16]f32 = undefined;
        for (&host, 0..) |*v, j| v.* = @floatFromInt(idx * 100 + j + 1);
        const h = mlx.engine.mlx_array_new_data(&host, &[_]c_int{ 4, 4 }, 2, .float32);
        defer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_multiply(dst, h, scale, s));
    }

    var solved_dummy: @import("../linear.zig").Affine.Solved = .{};
    const mkAffine = struct {
        fn f(w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, cell: *@import("../linear.zig").Affine.Solved) layer_weights.Linear {
            return .{ .affine = .{ .w = w, .s = sc, .b = bi, .solved = cell } };
        }
    }.f;

    const empty_attn: layer_weights.FullAttnWeights = std.mem.zeroInit(layer_weights.FullAttnWeights, .{});
    var layers: [2]layer_weights.MoeLayerWeights = .{
        .{
            .input_norm = .{},
            .post_attn_norm = .{},
            .is_linear = false,
            .attn = .{ .full = empty_attn },
            .hc_attn = std.mem.zeroInit(layer_weights.HcWeights, .{
                // Shadowed control: both `down_w` and `down` reference `pool_arrs[17]` — must be appended ONCE.
                .down_w = pool_arrs[17],
                .down = layer_weights.Linear{ .dense = pool_arrs[17] },
                .inject = mkAffine(pool_arrs[5], pool_arrs[6], pool_arrs[7], &solved_dummy),
            }),
            .mlp = .{ .dense = .{
                .gate = .{ .dense = pool_arrs[0] },
                .up = mkAffine(pool_arrs[1], pool_arrs[2], pool_arrs[3], &solved_dummy),
                .down = .{ .dense = pool_arrs[4] },
            } },
        },
        .{
            .input_norm = .{},
            .post_attn_norm = .{},
            .is_linear = false,
            .attn = .{ .full = empty_attn },
            .mlp = .{ .moe = std.mem.zeroInit(layer_weights.MoeMlpWeights, .{
                .router = mkAffine(pool_arrs[8], pool_arrs[9], pool_arrs[10], &solved_dummy),
                .shared_expert_gate = layer_weights.Linear{ .dense = pool_arrs[11] },
            }) },
        },
    };

    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.allocator = t.allocator;
    xfm.s = s;
    xfm.emb = .{};
    xfm.head = .{};
    xfm.moe_layers = &layers;
    xfm.arch_state.qwen4.mixer = std.mem.zeroInit(layer_weights.HcWeights, .{
        .inject = layer_weights.Linear{ .dense = pool_arrs[12] },
    });
    xfm.arch_state.qwen4.mtp = .{
        .layer = .{
            .input_norm = .{},
            .post_attn_norm = .{},
            .is_linear = false,
            .attn = .{ .full = empty_attn },
            .mlp = .{ .dense = .{} },
        },
        .pre_norm_emb = .{},
        .pre_norm_hidden = .{},
        .fc_emb = mkAffine(pool_arrs[13], pool_arrs[14], pool_arrs[15], &solved_dummy),
        .fc_hid = .{ .dense = pool_arrs[16] },
        .mixer = std.mem.zeroInit(layer_weights.HcWeights, .{}),
        .owned = &.{},
        .cache = undefined,
        .entry = undefined,
    };

    // Exact count check: 18 unique arrays appended (zero missed, zero double-counted on shadowed `down`).
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        try appendWeights(&xfm, vec);
        try t.expectEqual(@as(usize, 18), mlx.mlx_vector_array_size(vec));
    }

    try ownBuiltWeights(&xfm);
    try t.expectEqual(regions0 + 1, model_weights.ownedRegionCount());
    for (pool_arrs, 0..) |arr, idx| {
        try t.expect(model_weights.ownsPointer(mlx.engine.storePointer(arr)));
        const got = mlx.mlx_array_data_float32(arr).?[0..16];
        for (got, 0..) |g, j| {
            const want: f32 = @as(f32, @floatFromInt(idx * 100 + j + 1)) * 2.0;
            try t.expectEqual(want, g);
        }
    }

    for (&pool_arrs) |*a| {
        _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    }
    mlx.engine.close();
    try t.expectEqual(regions0, model_weights.ownedRegionCount());
    try t.expectEqual(owned0, model.owned_bytes.load(.monotonic));
    try t.expectEqual(mapped0, mlx.engine.stats().mapped_bytes);
}

test "qwen4 plan_exec: 32-row joined decode decouples MTP/verify-only fixed rings and sizes verify_joined_fixed by joined" {
    const t = std.testing;
    try mlx.requireGpu();
    const qwen4_plan = @import("qwen4_plan_exec.zig");
    const mtp_mod = @import("../mtp.zig");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const vocab: usize = 64;
    const verify_max: usize = @min(mtp_mod.MAX_DEPTH + 1, 17);
    const nonNull = struct {
        fn count(slice: []const ?mlx.mlx_array) usize {
            var n: usize = 0;
            for (slice) |slot| if (slot != null) {
                n += 1;
            };
            return n;
        }
    }.count;

    // 1. M5 NAX joined=32 with max_concurrent=4: decode_logits_fixed & verify_joined_fixed cover 32 rows,
    // while MTP/verify-only rings stay decoupled at max_mtp_joined_slots (16) instead of doubling.
    {
        var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
        xfm.s = s;
        xfm.config.vocab_size = vocab;
        xfm.config.hidden_size = 64;
        xfm.config.hc_count = 4;
        xfm.config.max_concurrent = 4;
        const p = try t.allocator.create(qwen4_plan.Plans);
        p.* = .{ .gpa = t.allocator, .reach = 64, .joined = 32, .has_mtp = true };
        defer {
            p.deinit();
            t.allocator.destroy(p);
        }
        try p.makeLogitsBlocks(&xfm);
        try p.makePassFixed(&xfm);

        try t.expectEqual(@as(usize, 2 * 32), nonNull(&p.decode_logits_fixed));
        try t.expectEqual(@as(usize, qwen4_plan.max_mtp_joined_slots + 2), nonNull(&p.verify_logits_fixed));
        try t.expectEqual(@as(usize, 40), nonNull(&p.hidden_fixed));
        try t.expectEqual(@as(usize, 4 + qwen4_plan.max_mtp_joined_slots + 4), nonNull(&p.hidden_all_fixed));
        try t.expect(p.mtp_logits_fixed[qwen4_plan.max_mtp_joined_slots - 1][0] != null);
        try t.expect(p.mtp_logits_fixed[qwen4_plan.max_mtp_joined_slots][0] == null);
        try t.expectEqual(@as(usize, qwen4_plan.max_mtp_joined_slots), nonNull(&p.glue_f32_verify));
        try t.expectEqual(@as(usize, 32 * vocab), mlx.mlx_array_size(p.verify_joined_fixed[0].?));
    }

    // 2. M1 / SIMD joined=8 with max_concurrent=4: verify_joined_fixed sizes to verify_max (9), not 32.
    {
        var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
        xfm.s = s;
        xfm.config.vocab_size = vocab;
        xfm.config.hidden_size = 64;
        xfm.config.hc_count = 4;
        xfm.config.max_concurrent = 4;
        const p = try t.allocator.create(qwen4_plan.Plans);
        p.* = .{ .gpa = t.allocator, .reach = 64, .joined = 8, .has_mtp = true };
        defer {
            p.deinit();
            t.allocator.destroy(p);
        }
        try p.makeLogitsBlocks(&xfm);
        try p.makePassFixed(&xfm);

        try t.expectEqual(@as(usize, 16), nonNull(&p.decode_logits_fixed));
        try t.expectEqual(verify_max * vocab, mlx.mlx_array_size(p.verify_joined_fixed[0].?));
        try t.expectEqual(@as(usize, 10), nonNull(&p.verify_logits_fixed));
        try t.expectEqual(@as(usize, 16), nonNull(&p.hidden_fixed));
        try t.expectEqual(@as(usize, 16), nonNull(&p.hidden_all_fixed));
    }

    // 3. Explicit max_concurrent=32 scales per-slot rings to match (including 2*N+4 hidden_fixed so 32 crowded
    // MTP slots holding live last_hidden views can keep 32 new hidden tensors on a sealed pool without FixedBlocksHeld).
    {
        const core = @import("../tensor/core.zig");
        var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
        xfm.s = s;
        xfm.config.vocab_size = vocab;
        xfm.config.hidden_size = 64;
        xfm.config.hc_count = 4;
        xfm.config.max_concurrent = 32;
        const p = try t.allocator.create(qwen4_plan.Plans);
        p.* = .{ .gpa = t.allocator, .reach = 64, .joined = 32, .has_mtp = true };
        defer {
            p.deinit();
            t.allocator.destroy(p);
        }
        try p.makeLogitsBlocks(&xfm);
        try p.makePassFixed(&xfm);

        try t.expectEqual(@as(usize, 34), nonNull(&p.verify_logits_fixed));
        try t.expectEqual(@as(usize, 68), nonNull(&p.hidden_fixed));
        try t.expectEqual(@as(usize, 52), nonNull(&p.hidden_all_fixed));
        try t.expect(p.mtp_logits_fixed[31][0] != null);
        try t.expectEqual(@as(usize, 32), nonNull(&p.glue_f32_verify));

        var src = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(src);
        {
            const w = core.widePhase();
            defer w.end();
            try mlx.check(mlx.mlx_zeros(&src, &[_]c_int{ 1, 1, 256 }, 3, .bfloat16, s));
            try mlx.check(mlx.mlx_array_eval(src));
        }
        const prev_gate = core.poolGate();
        try core.closePool(.refuse);
        defer core.gatePool(prev_gate);
        const asks0 = core.stats().closed_asks;

        var held_prev: [32]mlx.mlx_array = @splat(.{});
        defer for (&held_prev) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
            a.* = .{};
        };
        for (&held_prev) |*out| {
            var copy = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&copy, src));
            errdefer _ = mlx.mlx_array_free(copy);
            try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, &copy, 1, s);
            out.* = copy;
        }
        var held_next: [32]mlx.mlx_array = @splat(.{});
        defer for (&held_next) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
            a.* = .{};
        };
        for (&held_next) |*out| {
            var copy = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&copy, src));
            errdefer _ = mlx.mlx_array_free(copy);
            try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, &copy, 1, s);
            out.* = copy;
        }
        try t.expectEqual(asks0, core.stats().closed_asks);
    }
}

test "qwen4_store: ensureQsaLayerFixed trims replaced pooled and score buffers on Cooler stream" {
    const t = std.testing;
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const mlx_pages = @import("../mlx_pages.zig");
    const trunk_mod = @import("../trunk.zig");
    const qwen4_store = @import("qwen4_store.zig");
    const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
    const qwen4_qsa_select = @import("qwen4_qsa_select.zig");

    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const wide = core.widePhase();
    defer wide.end();

    // Force composed score bank path (non-NAX geometry) so score_buf replacement is also exercised.
    const fused_was = qwen4_qsa_select.qsa_score_fused_override;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = fused_was;

    const cfg: ModelConfig = .{ .model_type = "qwen4_exp", .indexer_head_dim = 128, .indexer_n_heads = 4, .indexer_compress_ratio = 4, .indexer_budget = 2048 };
    var entries: [3]trunk_mod.SSMCacheEntry = undefined;
    for (&entries) |*e| {
        e.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4 };
    }
    defer for (&entries) |*e| qwen4_qsa_state.ssmFreeQsaState(e);

    // Seed restored pooled history across layers, then reserve to a larger reach.
    for (&entries) |*e| {
        var pooled = try mlx_pages.inPlaceBuffer(&.{ 1, 1024, 128 }, .bfloat16, s);
        errdefer pooled.deinit();
        try mlx.check(mlx.mlx_array_eval(pooled.array));
        e.qsa_pooled = pooled.array;
        pooled = .none;
        var aux = try mlx_pages.ringBuffer(&.{ 1, 4, 128 }, .bfloat16, s);
        errdefer aux.deinit();
        try mlx.check(mlx.mlx_array_eval(aux.array));
        e.aux_state = aux.array;
        aux = .none;
    }
    mlx.engine.close();
    mlx.engine.trim();

    qwen4_qsa_state.reserveQsaHistory(&entries, .{ .reserve = 16384, .end = 16384 });
    for (&entries) |*e| {
        try qwen4_store.ensureQsaLayerFixed(e, 1, 128, 4, 4, 16384, &cfg, false, s);
    }
    try t.expectEqual(@as(u64, 0), mlx.engine.poolFree());

    // Growing again replaces both `pooled_buf` and `score_buf` and must leave zero free buffers stranded.
    qwen4_qsa_state.reserveQsaHistory(&entries, .{ .reserve = 32768, .end = 32768 });
    for (&entries) |*e| {
        try qwen4_store.ensureQsaLayerFixed(e, 1, 128, 4, 4, 32768, &cfg, false, s);
    }
    try t.expectEqual(@as(u64, 0), mlx.engine.poolFree());
}

test "issue #483: qwen4_cooler ownBuiltWeights moves loop adapter weights into mapped slabs and residentExtra bills them" {
    const t = std.testing;
    const io = std.testing.io;
    const a = t.allocator;
    const core = @import("../tensor/core.zig");
    const qwen4_loop = @import("qwen4_loop.zig");
    const qwen4_loop_rt = @import("qwen4_loop_rt.zig");
    const arch_admission = @import("../arch/config.zig");
    const load_settings = @import("../model_load/settings.zig");
    try mlx.requireGpu();

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    mlx.engine.close();
    mlx.engine.trim();

    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.allocator = a;
    xfm.s = s;
    xfm.emb = .{};
    xfm.head = .{};
    xfm.moe_layers = null;
    xfm.config.num_hidden_layers = 8;
    xfm.config.full_attention_interval = 4;
    xfm.config.hidden_size = 64;
    xfm.config.hc_count = 4;
    xfm.config.num_attention_heads = 4;
    xfm.config.num_key_value_heads = 2;
    xfm.config.head_dim = 16;
    xfm.config.linear_num_key_heads = 2;
    xfm.config.linear_num_value_heads = 4;
    xfm.config.linear_key_head_dim = 16;
    xfm.config.linear_value_head_dim = 16;
    xfm.config.num_experts = 4;
    xfm.config.shared_expert_intermediate_size = 32;
    xfm.config.expert_layout = .exl3_k4;
    xfm.config.expert_quant_codebook = .spec1;
    @import("../cooler_side.zig").forTest(&xfm.config, true);

    const geom: qwen4_loop.Geometry = .{
        .layers = xfm.config.num_hidden_layers,
        .full_attention_interval = xfm.config.full_attention_interval,
        .hidden_size = xfm.config.hidden_size,
        .hc_count = xfm.config.hc_count,
        .num_attention_heads = xfm.config.num_attention_heads,
        .num_key_value_heads = xfm.config.num_key_value_heads,
        .head_dim = xfm.config.head_dim,
        .linear_num_key_heads = xfm.config.linear_num_key_heads,
        .linear_num_value_heads = xfm.config.linear_num_value_heads,
        .linear_key_head_dim = xfm.config.linear_key_head_dim,
        .linear_value_head_dim = xfm.config.linear_value_head_dim,
        .num_experts = xfm.config.num_experts,
        .shared_expert_intermediate_size = xfm.config.shared_expert_intermediate_size,
    };
    const adapter_dir = try qwen4_loop.writeMinimalTestAdapter(a, io, tmp.dir, "loop", geom, .{
        .num_passes = 2,
        .core_start = 2,
        .core_end = 6,
        .wdt = .float16,
        .delta_rms_match = true,
        .sushi_compat = true,
    });
    defer a.free(adapter_dir);
    var root_buf: [512]u8 = undefined;
    const model_dir = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // Pre-load probe via `stampLoopAvailability` must stamp residentExtra before `loadForConfig`.
    xfm.config.loop.spec = .{ .enabled = true, .depth = 2 };
    load_settings.stampLoopAvailability(io, &xfm.config, model_dir);
    try t.expect(!xfm.config.loop.active);
    try t.expect(xfm.config.loop.planned_active);
    const preload_extra = arch_admission.residentExtra(&xfm.config);
    try t.expect(preload_extra > 0);

    const rt = (try qwen4_loop_rt.loadForConfig(io, a, &xfm.config, model_dir, s)).?;
    xfm.arch_state.qwen4.loop = rt;
    defer {
        xfm.arch_state.qwen4.deinit(a);
        mlx.engine.close();
        mlx.engine.trim();
    }

    // Before ownBuiltWeights, uploaded loop tensors sit in dynamic `.pool`.
    try t.expect(core.of(rt.entry.a_flat_t).store.origin == .pool);

    try ownBuiltWeights(&xfm);

    // After ownBuiltWeights, every loop weight tensor must live in owned `.mapped` slabs and `residentExtra` must cover them.
    try t.expect(core.of(rt.entry.a_flat_t).store.origin == .mapped);
    try t.expect(core.of(rt.entry.b_per_hc).store.origin == .mapped);
    try t.expect(core.of(rt.entry.norm_s_w).store.origin == .mapped);
    try t.expect(core.of(rt.entry.norm_a_w).store.origin == .mapped);
    try t.expect(core.of(rt.entry.gs_tanh[0]).store.origin == .mapped);
    try t.expect(core.of(rt.entry.gm[0]).store.origin == .mapped);
    try t.expect(arch_admission.residentExtra(&xfm.config) >= rt.resident_bytes);
    try t.expectEqual(rt.resident_bytes, preload_extra);

    // `--loop --loop-depth 1` must bill 0 resident bytes and skip GPU upload (`loadForConfig` returns null).
    var cfg_d1 = xfm.config;
    cfg_d1.loop = .{ .spec = .{ .enabled = true, .depth = 1 } };
    load_settings.stampLoopAvailability(io, &cfg_d1, model_dir);
    try t.expect(cfg_d1.loop.probed);
    try t.expect(!cfg_d1.loop.planned_active);
    try t.expect(!cfg_d1.loop.billedActive());
    try t.expectEqual(@as(u64, 0), arch_admission.residentExtra(&cfg_d1));
    const pool_before_d1 = mlx.engine.poolTotal();
    const mapped_before_d1 = mlx.engine.stats().mapped_bytes;
    const rt_d1 = try qwen4_loop_rt.loadForConfig(io, a, &cfg_d1, model_dir, s);
    try t.expect(rt_d1 == null);
    try t.expect(!cfg_d1.loop.active);
    try t.expectEqual(@as(u32, 1), cfg_d1.loop.depth);
    try t.expectEqual(@as(u64, 0), arch_admission.residentExtra(&cfg_d1));
    try t.expectEqual(pool_before_d1, mlx.engine.poolTotal());
    try t.expectEqual(mapped_before_d1, mlx.engine.stats().mapped_bytes);

    // Re-probing a missing/corrupt adapter dir must clear stale pre-load probe fields.
    var cfg_reprobe = xfm.config;
    cfg_reprobe.loop = .{ .spec = .{ .enabled = true, .depth = 2 } };
    load_settings.stampLoopAvailability(io, &cfg_reprobe, model_dir);
    try t.expect(cfg_reprobe.loop.planned_active);
    try t.expect(cfg_reprobe.loop.resident_bytes > 0);
    try t.expect(cfg_reprobe.loop.digest != 0);
    cfg_reprobe.loop.spec = .{ .enabled = true, .dir = "/nonexistent/corrupt/loop", .depth = 2 };
    load_settings.stampLoopAvailability(io, &cfg_reprobe, model_dir);
    try t.expect(!cfg_reprobe.loop.planned_active);
    try t.expect(!cfg_reprobe.loop.probed);
    try t.expectEqual(@as(u64, 0), cfg_reprobe.loop.resident_bytes);
    try t.expectEqual(@as(u64, 0), cfg_reprobe.loop.digest);
    try t.expectEqual(@as(u32, 0), cfg_reprobe.loop.core_start);
    try t.expectEqual(@as(u32, 0), cfg_reprobe.loop.core_end);

    // Incompatible spec (--loopcd-omega != 0 with --loop-depth 1) must fail with LoopRefused BEFORE opening/hashing weights.
    var cfg_bad_spec = xfm.config;
    cfg_bad_spec.loop = .{ .spec = .{ .enabled = true, .dir = "/nonexistent/never/hashed", .depth = 1, .cd_omega = 0.25 } };
    try expectError(error.LoopRefused, qwen4_loop_rt.loadForConfig(io, a, &cfg_bad_spec, model_dir, s));

    // Adapter whose core/coda exceeds model layers must fail with LoopRefused BEFORE hashing weights (even without weights file).
    var bad_dir_tmp = t.tmpDir(.{});
    defer bad_dir_tmp.cleanup();
    const oob_manifest =
        \\{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"0000000000000000000000000000000000000000000000000000000000000000","num_passes":3,"core_start":1,"core_end":99,"hc_count":1,"hidden_size":16,"mixer_layers":[],"mixer_source":"core_exit","s_hat_mode":"mul_ref_rms","coda_lora_layers":0,"loop_cd_omega":0.0,"loop_cd_ref":"prev","loop_cd_rms_mode":"per_stream","dtype":"bfloat16","tensor_count":1}
    ;
    try bad_dir_tmp.dir.writeFile(io, .{ .sub_path = "loop_adapter_mlx.json", .data = oob_manifest });
    var oob_buf: [512]u8 = undefined;
    const oob_dir = oob_buf[0..try bad_dir_tmp.dir.realPath(io, &oob_buf)];
    var cfg_oob = xfm.config;
    cfg_oob.loop = .{ .spec = .{ .enabled = true, .dir = oob_dir, .depth = 2 } };
    try expectError(error.LoopRefused, qwen4_loop_rt.loadForConfig(io, a, &cfg_oob, model_dir, s));
}

test "qwen4 plan_exec (issue #661): concurrent solo MTP rows spill across all pre-allocated mtp_*_fixed rows on a sealed pool and still refuse when every row is held" {
    const t = std.testing;
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const qwen4_plan = @import("qwen4_plan.zig");

    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.config.vocab_size = 64;
    xfm.config.hidden_size = 32;
    xfm.config.hc_count = 4;
    xfm.config.max_concurrent = 6;

    // 6-slot serve (`--max-concurrent 6`, MTP on): `makePassFixed` pre-allocates 8 MTP rows
    // (32 stream slots, 32 mixed slots, 16 logits slots) for `joined = 0` and 16 rows for `joined = 32`.
    const p = try t.allocator.create(qwen4_plan.Plans);
    p.* = .{ .gpa = t.allocator, .reach = 64, .joined = 0, .has_mtp = true };
    defer {
        p.deinit();
        t.allocator.destroy(p);
    }
    try p.makeLogitsBlocks(&xfm);
    try p.makeIdsBlock(&xfm);
    try p.makePassFixed(&xfm);

    // Build transient bf16 source tensors matching MTP stream `[1, 1, hc*H]`, mixed `[1, 1, H]`, logits `[1, 1, V]`.
    var stream_src = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream_src);
    var mixed_src = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mixed_src);
    var logits_src = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits_src);
    {
        const w = core.widePhase();
        defer w.end();
        try mlx.check(mlx.mlx_zeros(&stream_src, &[_]c_int{ 1, 1, 128 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_zeros(&mixed_src, &[_]c_int{ 1, 1, 32 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_zeros(&logits_src, &[_]c_int{ 1, 1, 64 }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(stream_src));
        try mlx.check(mlx.mlx_array_eval(mixed_src));
        try mlx.check(mlx.mlx_array_eval(logits_src));
    }

    const prev_gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.gatePool(prev_gate);
    const asks0 = core.stats().closed_asks;

    // 1. Reproduce Issue #661: 6 concurrent solo MTP rows (every one calling `qwen4MtpForwardLive`
    //    with `preferred_row = 0`) each retain `mtp_pre_draft.h_chain` across ticks, then advance a
    //    multi-step draft chain (holding old `h_chain` while retaining the next `h` before freeing old).
    //    Previously failed deterministically with `error.Qwen4FixedBlocksHeld` on the 4th row because
    //    `mtp_stream_fixed[0]` has only 4 slots (`mtp_stream_slots == 4`).
    var h_chains: [6]mlx.mlx_array = @splat(.{});
    defer for (&h_chains) |*a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };
    for (&h_chains) |*hc| {
        var cur = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&cur, stream_src));
        errdefer _ = mlx.mlx_array_free(cur);
        try qwen4_plan.keepMtpStream(p, 0, &cur, s);
        hc.* = cur;
    }
    // Simulate 3 rounds of concurrent chunk-B / pre-draft chain steps across all 6 solo rows
    // (old `h_chain` remains live while the new step's `h` is kept, plus mixed & logits keeps).
    for (0..3) |_| {
        for (0..6) |slot_i| {
            for (0..4) |_| {
                var next_h = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&next_h, stream_src));
                errdefer _ = mlx.mlx_array_free(next_h);
                try qwen4_plan.keepMtpStream(p, 0, &next_h, s);

                var next_m = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&next_m, mixed_src));
                defer _ = mlx.mlx_array_free(next_m);
                try qwen4_plan.keepMtpMixed(p, 0, &next_m, s);

                var next_l = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&next_l, logits_src));
                defer _ = mlx.mlx_array_free(next_l);
                try qwen4_plan.keepMtpLogits(p, 0, &next_l, s);

                _ = mlx.mlx_array_free(h_chains[slot_i]);
                h_chains[slot_i] = next_h;
            }
        }
    }
    // Interleaved batched MTP rows 0..5 also succeed while all 6 solo `h_chains` remain pinned.
    {
        var batch_h: [6]mlx.mlx_array = @splat(.{});
        defer for (&batch_h) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
            a.* = .{};
        };
        for (0..6) |ri| {
            var cur = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&cur, stream_src));
            errdefer _ = mlx.mlx_array_free(cur);
            try qwen4_plan.keepMtpStream(p, ri, &cur, s);
            batch_h[ri] = cur;
        }
    }
    // Also verify `keepMtpMixed` (>4 slots) and `keepMtpLogits` (>2 slots) spill across rows on a sealed pool.
    {
        var held_mixed: [6]mlx.mlx_array = @splat(.{});
        defer for (&held_mixed) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
            a.* = .{};
        };
        var held_logits: [6]mlx.mlx_array = @splat(.{});
        defer for (&held_logits) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
            a.* = .{};
        };
        for (0..6) |i| {
            var m = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&m, mixed_src));
            errdefer _ = mlx.mlx_array_free(m);
            try qwen4_plan.keepMtpMixed(p, 0, &m, s);
            held_mixed[i] = m;

            var l = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&l, logits_src));
            errdefer _ = mlx.mlx_array_free(l);
            try qwen4_plan.keepMtpLogits(p, 0, &l, s);
            held_logits[i] = l;
        }
    }
    for (&h_chains) |*a| {
        _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    }

    // 2. Sealed-pool invariant: holding EVERY pre-allocated `mtp_stream_fixed` slot across all
    //    8 pre-allocated rows (`8 * 4 = 32` slots) MUST refuse with `error.Qwen4FixedBlocksHeld`
    //    and MUST NOT allocate row 8 (`p.mtp_stream_fixed[8][0] == null`).
    const total_prealloc = 8 * qwen4_plan.mtp_stream_slots;
    var held_all: [total_prealloc]mlx.mlx_array = @splat(.{});
    defer for (&held_all) |*a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    };
    for (&held_all) |*out| {
        var cur = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&cur, stream_src));
        errdefer _ = mlx.mlx_array_free(cur);
        try qwen4_plan.keepMtpStream(p, 0, &cur, s);
        out.* = cur;
    }
    {
        var extra = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&extra, stream_src));
        defer _ = mlx.mlx_array_free(extra);
        try expectError(error.Qwen4FixedBlocksHeld, qwen4_plan.keepMtpStream(p, 0, &extra, s));
        try t.expect(p.mtp_stream_fixed[8][0] == null);
    }
    try t.expectEqual(asks0, core.stats().closed_asks);
}

test "qwen4 plan_exec: held final_span_logits_fixed refuses inside active wide arena without PlanEscape or poison across qwen4_exp and qwen4_moe" {
    const t = std.testing;
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const qwen4_plan = @import("qwen4_plan.zig");

    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer @import("../test_support.zig").restoreEngine(eng_was);
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    inline for ([_][]const u8{ "qwen4_exp", "qwen4_moe" }) |model_type| {
        var xfm = @import("../test_support.zig").testTrunk(model_type);
        xfm.s = s;
        xfm.config.vocab_size = 64;
        xfm.config.hidden_size = 32;
        xfm.config.hc_count = 4;
        xfm.config.max_concurrent = 4;

        const p = try t.allocator.create(qwen4_plan.Plans);
        p.* = .{ .gpa = t.allocator, .reach = 128, .joined = 2, .has_mtp = true, .logits_rows = 64 };
        defer {
            p.deinit();
            t.allocator.destroy(p);
        }
        try p.makeLogitsBlocks(&xfm);
        try t.expect(p.final_span_logits_fixed != null);
        const orig_ptr = mlx.engine.storePointer(p.final_span_logits_fixed.?);

        // Simulate a stale external view pinning `final_span_logits_fixed` (e.g., an un-glued slice across ticks).
        var held_view = mlx.mlx_array_new();
        defer if (held_view.ctx != null) {
            _ = mlx.mlx_array_free(held_view);
        };
        try mlx.check(mlx.mlx_slice(&held_view, p.final_span_logits_fixed.?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 64, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));

        // Active wide execution (like req=105 finish()) MUST refuse with Qwen4FixedBlocksHeld BEFORE
        // mutating `p.final_span_logits_fixed`, and `endWide()` MUST succeed with 0 escaped stores.
        {
            try core.beginWide();
            errdefer core.abortWide();
            {
                var lgs = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(lgs);
                try mlx.check(mlx.mlx_zeros(&lgs, &[_]c_int{ 1, 24, 64 }, 3, .bfloat16, s));
                try expectError(error.Qwen4FixedBlocksHeld, qwen4_plan.keepInFixedOne(&p.final_span_logits_fixed, &lgs, 1, s));
                _ = core.takeRefusal();
            }
            try core.endWide();
        }
        try t.expectEqual(orig_ptr, mlx.engine.storePointer(p.final_span_logits_fixed.?));

        // Once the external view drops, the next wide execution (like req=106 finish()) writes cleanly with no poison/panic.
        _ = mlx.mlx_array_free(held_view);
        held_view = .{ .ctx = null };
        const kept = blk: {
            try core.beginWide();
            errdefer core.abortWide();
            var lgs2 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(lgs2);
            try mlx.check(mlx.mlx_zeros(&lgs2, &[_]c_int{ 1, 31, 64 }, 3, .bfloat16, s));
            try qwen4_plan.keepInFixedOne(&p.final_span_logits_fixed, &lgs2, 1, s);
            try core.endWide();
            break :blk lgs2;
        };
        defer _ = mlx.mlx_array_free(kept);
        try t.expectEqual(orig_ptr, mlx.engine.storePointer(p.final_span_logits_fixed.?));
        try t.expectEqualSlices(c_int, &.{ 1, 31, 64 }, mlx.getShape(kept));
        try mlx.check(mlx.mlx_array_eval(kept));
    }
}
