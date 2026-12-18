//! Unit tests for Flash-Next (`qwen4_exp`) forward, attention kernels, MoE, and native MTP head.

const std = @import("std");
const testing = std.testing;
const sushi_exl3 = @import("sushi_exl3");
const expert_exl3 = sushi_exl3.format;
const expert_exl3_kernels = sushi_exl3.kernels;
const mlx = @import("../mlx.zig");
const kv_quant = @import("../kv_quant.zig");
const trunk_mod = @import("../trunk.zig");
const layer_weights = @import("../layer_weights.zig");
const moe_gqmv = @import("../moe_gqmv.zig");
const expert_plan = @import("../expert_plan.zig");
const expert_stream_mod = @import("../expert_stream.zig");
const expert_stream_fixtures = @import("../expert_stream_fixtures_test.zig");
const expert_quant_mod = @import("../expert_quant.zig");
const imatrix_capture = @import("../imatrix.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const arch_meta = @import("../arch/meta.zig");
const test_support = @import("../test_support.zig");

const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_attn_kernels = @import("qwen4_attn_kernels.zig");
const qwen4_attn = @import("qwen4_attn.zig");
const qwen4_moe = @import("qwen4_moe.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const qwen4_hc = @import("qwen4_hc.zig");
const qwen4_mod = @import("qwen4_exp.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_state = @import("qwen4_state.zig");
const qwen4_test_support = @import("qwen4_test_support.zig");
const expectError = @import("../test_expect.zig").expectError;

const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const FullAttnWeights = trunk_mod.FullAttnWeights;
const HcWeights = trunk_mod.HcWeights;
const KVCache = trunk_mod.KVCache;
const KVQuantConfig = kv_quant.KVQuantConfig;
const LinearAttnWeights = trunk_mod.LinearAttnWeights;
const ModelConfig = trunk_mod.ModelConfig;
const MoeDecodeDispatchArm = trunk_mod.MoeDecodeDispatchArm;
const MoeLayerWeights = trunk_mod.MoeLayerWeights;
const MoeMlpWeights = trunk_mod.MoeMlpWeights;
const DenseMlpWeights = trunk_mod.DenseMlpWeights;
const PleWeights = trunk_mod.PleWeights;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const SSMCacheEntrySnapshot = trunk_mod.SSMCacheEntrySnapshot;
const SingleVerifyFeature = trunk_mod.SingleVerifyFeature;
const bindLinears = layer_weights.bindLinears;
const moeDecodeDispatchArm = trunk_mod.moeDecodeDispatchArm;
const ropeAngleRows = trunk_mod.ropeAngleRows;
const sliceAttentionSeq = trunk_mod.sliceAttentionSeq;
const ssmFreeQsaState = qwen4_qsa_state.ssmFreeQsaState;
const ssmSnapshotDeinit = trunk_mod.ssmSnapshotDeinit;

const Qwen4TestSlot = qwen4_test_support.Qwen4TestSlot;
const attn256QsaMask = qwen4_test_support.attn256QsaMask;
const expectRowsByteEqual = qwen4_test_support.expectRowsByteEqual;
const expectSlotStateEqual = qwen4_test_support.expectSlotStateEqual;
const qwen4BatchedPleForward = qwen4_test_support.qwen4BatchedPleForward;
const qwen4ExpectMoeBitsEqual = qwen4_test_support.qwen4ExpectMoeBitsEqual;

const testTrunk = test_support.testTrunk;
const Exl3MoeHarness = test_support.Exl3MoeHarness;
const attn256MaxDiff = test_support.attn256MaxDiff;
const attn256RandBf16 = test_support.attn256RandBf16;
const attn256RandBf16Scaled = test_support.attn256RandBf16Scaled;
const attn256Reference = test_support.attn256Reference;
const qkvExpectBitsEqual = test_support.qkvExpectBitsEqual;
const qkvIdentityArray = test_support.qkvIdentityArray;
const qwen4ReadF32 = test_support.qwen4ReadF32;

const forwardQwen4With = qwen4_forward.forwardQwen4With;
const forwardQwen4PrefillRows = qwen4_forward.forwardQwen4PrefillRows;
const forwardMoeBatchedRows = qwen4_forward.forwardMoeBatchedRows;
const qwen4DecodeLadderStride = qwen4_common.qwen4DecodeLadderStride;
const Qwen4AttnProf = qwen4_common.Qwen4AttnProf;
const ropeAngleRow = qwen4_common.ropeAngleRow;
const yarnScaleRotated = qwen4_common.yarnScaleRotated;
const fusedQkNormRope = qwen4_attn_kernels.fusedQkNormRope;
const fusedQkNormRope256 = qwen4_attn_kernels.fusedQkNormRope256;
const sdpaForceFusedFor = qwen4_attn_kernels.sdpaForceFusedFor;
const splitCausalSdpa = qwen4_attn_kernels.splitCausalSdpa;
const splitMaskedSdpa256 = qwen4_attn_kernels.splitMaskedSdpa256;
const gatedAttnTail = qwen4_attn.gatedAttnTail;
const qwen4AttnProjected = qwen4_attn.qwen4AttnProjected;
const mtpMoeRows = qwen4_moe.mtpMoeRows;
const restoreStreamH = qwen4_moe.restoreStreamH;
const streamedSuccessorSafe = qwen4_moe.streamedSuccessorSafe;
const Qwen4Mtp = qwen4_mtp.Qwen4Mtp;
const Qwen4MtpState = qwen4_mtp.Qwen4MtpState;
const qwen4MtpLiveState = qwen4_mtp.qwen4MtpLiveState;
const qwen4MtpActivate = qwen4_mtp.qwen4MtpActivate;
const qwen4MtpRelease = qwen4_mtp.qwen4MtpRelease;
const qwen4MtpAdopt = qwen4_mtp.qwen4MtpAdopt;
const qwen4MtpApplyKvQuant = qwen4_mtp.qwen4MtpApplyKvQuant;
const qwen4MtpResetOwned = qwen4_mtp.qwen4MtpResetOwned;
const mtpHeadRowsFit = qwen4_mtp.mtpHeadRowsFit;

/// Like attn256MaxDiff but errors on any non-finite element on either side —
/// NaN > max_err is false, so an all-NaN pair would otherwise diff to 0.
fn attn256FiniteMaxDiff(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    var a32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a32);
    var b32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b32);
    try mlx.check(mlx.mlx_astype(&a32, a, .float32, s));
    try mlx.check(mlx.mlx_astype(&b32, b, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a32));
    try mlx.check(mlx.mlx_array_eval(b32));
    const ad = mlx.mlx_array_data_float32(a32) orelse return error.InvalidDtype;
    const bd = mlx.mlx_array_data_float32(b32) orelse return error.InvalidDtype;
    const n = mlx.mlx_array_size(a32);
    if (n != mlx.mlx_array_size(b32)) return error.ShapeMismatch;
    var max_diff: f32 = 0;
    for (0..n) |i| {
        if (!std.math.isFinite(ad[i]) or !std.math.isFinite(bd[i])) return error.NonFinite;
        max_diff = @max(max_diff, @abs(ad[i] - bd[i]));
    }
    return max_diff;
}

/// Composed reference for the fused QK-norm+RoPE tests: the EXACT shipped
/// chain (reshape → fast_rms_norm → transpose → fast_rope → optional bf16
/// mscale multiply), returning [1, H, 1, 128].
fn qkComposedRef(
    s: mlx.mlx_stream,
    flat: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    ms: ?mlx.mlx_array,
    h: c_int,
    rd: c_int,
    base: mlx.mlx_optional_float,
    freqs: mlx.mlx_array,
    offset: c_int,
    eps: f32,
) !mlx.mlx_array {
    const shape4 = [_]c_int{ 1, 1, h, 128 };
    var r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_reshape(&r, flat, &shape4, 4, s));
    var normed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(normed);
    try mlx.check(mlx.mlx_fast_rms_norm(&normed, r, norm_w, eps, s));
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_transpose_axes(&t, normed, &perm, 4, s));
    var roped = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(roped);
    try mlx.check(mlx.mlx_fast_rope(&roped, t, rd, false, base, 1.0, offset, freqs, s));
    if (ms) |m| {
        var scaled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, roped, m, s));
        _ = mlx.mlx_array_free(roped);
        return scaled;
    }
    return roped;
}

const Qwen4LadderHostFixture = struct {
    bytes: []align(std.heap.page_size_min) u8,
    st: qwen4_mod.Qwen4State,
    xfm_bytes: [@sizeOf(Trunk)]u8 align(@alignOf(Trunk)),
    cache_bytes: [@sizeOf(KVCache)]u8 align(@alignOf(KVCache)),

    pub fn init(self: *Qwen4LadderHostFixture) !void {
        const tag = arch_meta.ofModelType("qwen4_exp") orelse return error.SkipZigTest;
        const hash = try qwen4_mod.NgramHash.init(1000, 3, 8, 500, 1, 1234, 0, 999);
        const dim = 64;
        self.bytes = try testing.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), @intCast(hash.total_rows * dim * 2));
        var prng = std.Random.DefaultPrng.init(21);
        for (0..self.bytes.len / 2) |i| {
            const v = (prng.random().float(f32) - 0.5) * 2;
            std.mem.writeInt(u16, self.bytes[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little);
        }
        self.st = .{ .hash = hash, .table = .{ .inline_bytes = self.bytes, .rows = hash.total_rows, .dim = dim, .bits = 16, .group_size = 0, .w_off = 0, .s_off = 0, .b_off = 0, .wcols = dim, .scols = 0 } };
        self.xfm_bytes = @splat(0);
        self.cache_bytes = @splat(0);
        const x = self.xfm();
        x.allocator = testing.allocator;
        x.s = mlx.gpuStream();
        qwen4_state.of(x).model = &self.st;
        x.arch = tag;
    }

    fn xfm(self: *Qwen4LadderHostFixture) *Trunk {
        return @ptrCast(&self.xfm_bytes);
    }

    pub fn deinit(self: *Qwen4LadderHostFixture) void {
        testing.allocator.free(self.bytes);
    }
};
fn ladderPleEntry() SSMCacheEntry {
    return .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
}

fn ladderPleIds(ids: []const u32, batch: c_int) mlx.HostArrayRefused!mlx.mlx_array {
    var buf: [64]i32 = undefined;
    for (ids, 0..) |v, i| buf[i] = @intCast(v);
    const shape = [_]c_int{ batch, @divExact(@as(c_int, @intCast(ids.len)), batch) };
    return try mlx.newData(&buf, &shape, .int32);
}

fn expectLadderPleHistoryEqual(want: *const SSMCacheEntry, got: *const SSMCacheEntry) !void {
    try testing.expectEqual(want.ple_prev_valid, got.ple_prev_valid);
    try testing.expectEqualSlices(u32, &want.ple_prev, &got.ple_prev);
    try testing.expectEqual(want.spec_ple_len, got.spec_ple_len);
    try testing.expectEqualSlices(u32, want.spec_ple_tokens[0..want.spec_ple_len], got.spec_ple_tokens[0..got.spec_ple_len]);
}

const Qwen4LadderRig = struct {
    fx: Qwen4LadderHostFixture,
    layer_bytes: [LAYERS * @sizeOf(MoeLayerWeights)]u8 align(@alignOf(MoeLayerWeights)),
    arrs: [40]mlx.mlx_array,
    n: usize,

    const LAYERS = 4;
    const HIDDEN = 128;
    const HC = 2;
    const RANK = 16;
    const VOCAB = 64;

    const Slot = struct {
        entries: [LAYERS]SSMCacheEntry,
        off: usize,

        pub fn init() Slot {
            var s: Slot = .{ .entries = undefined, .off = 0 };
            for (&s.entries) |*e| e.* = ladderPleEntry();
            return s;
        }

        pub fn deinit(self: *Slot) void {
            for (&self.entries) |*e| ssmFreeQsaState(e);
        }
    };

    const Step = struct { logits: []f32, pending: bool };

    pub fn init(self: *Qwen4LadderRig) !void {
        try self.fx.init();
        self.n = 0;
        errdefer self.deinit();
        const x = self.fx.xfm();
        const st = qwen4_state.ofConst(x).model.?;
        const emb_dim: c_int = @intCast(st.table.dim * st.hash.n_heads);
        x.config = .{ .model_type = "qwen4_exp", .hidden_size = HIDDEN, .hc_count = HC, .num_hidden_layers = LAYERS, .vocab_size = VOCAB };
        var prng = std.Random.DefaultPrng.init(59);
        const r = prng.random();
        x.emb.w = try self.weight(r, &.{ VOCAB, HIDDEN });
        x.head.w = try self.weight(r, &.{ VOCAB, HIDDEN });
        var ones = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{HIDDEN}, 1, .bfloat16, x.s));
        self.keep(ones);
        qwen4_state.of(x).ones_hidden = ones;
        const none: mlx.mlx_array = .{ .ctx = null };
        qwen4_state.of(x).mixer = .{
            .norm_w = try self.weight(r, &.{ HC, HIDDEN }),
            .down_w = try self.weight(r, &.{ HC * HIDDEN, RANK }),
            .down_s = none,
            .down_b = none,
            .up_w = try self.weight(r, &.{ RANK, HC * HIDDEN }),
            .up_s = none,
            .up_b = none,
        };
        self.layer_bytes = @splat(0);
        const layers: [*]MoeLayerWeights = @ptrCast(&self.layer_bytes);
        for (layers[0..LAYERS]) |*lw| {
            lw.hc_attn = null;
            lw.hc_mlp = null;
            lw.ple = null;
        }
        layers[0].ple = .{
            .key_w = try self.weight(r, &.{ emb_dim, HC * HIDDEN }),
            .key_s = none,
            .key_b = none,
            .value_w = try self.weight(r, &.{ emb_dim, HIDDEN }),
            .value_s = none,
            .value_b = none,
            .norm_key = try self.weight(r, &.{ HC, HIDDEN }),
            .norm_query = try self.weight(r, &.{ HC, HIDDEN }),
            .norm_conv = try self.weight(r, &.{ HC, HIDDEN }),
            .conv_w = try self.weight(r, &.{ HC * HIDDEN, @intCast(x.config.ple_conv_kernel), 1 }),
        };
        try bindLinears(&qwen4_state.of(x).mixer.?, &x.config);
        try bindLinears(&layers[0].ple.?, &x.config);
        x.moe_layers = layers[0..LAYERS];
        x.decode_async_ladder = 0;
        qwen4_state.of(x).decode_async_ladder = qwen4DecodeLadderStride(null);
    }

    pub fn deinit(self: *Qwen4LadderRig) void {
        for (self.arrs[0..self.n]) |a| _ = mlx.mlx_array_free(a);
        self.fx.deinit();
    }

    fn keep(self: *Qwen4LadderRig, a: mlx.mlx_array) void {
        self.arrs[self.n] = a;
        self.n += 1;
    }

    fn weight(self: *Qwen4LadderRig, r: std.Random, shape: []const c_int) !mlx.mlx_array {
        const a = try attn256RandBf16(r, shape, self.fx.xfm().s);
        self.keep(a);
        return a;
    }

    /// One serial decode step on a deferred PLE leaf at serial ladder stride `ladder`; reports whether the leaf was
    /// still pending when the build returned, then fills it and reads the logits.
    fn step(self: *Qwen4LadderRig, slot: *Slot, ids: mlx.mlx_array, ladder: u32) !Step {
        const x = self.fx.xfm();
        x.decode_async_ladder = ladder;
        defer x.decode_async_ladder = 0;
        var ctx: ForwardCtx = .{ .cache = @ptrCast(&self.fx.cache_bytes), .moe_seq_offset = &slot.off, .ssm_entries = &slot.entries, .capture_hidden = null, .vision_embeddings = null, .lazy_ids = true };
        const logits = try forwardQwen4With(x, &ctx, ids);
        defer _ = mlx.mlx_array_free(logits);
        const pending = qwen4_state.ctxOfConst(&ctx).ple_pending != null;
        try qwen4_hc.flushDeferredPle(x, &ctx);
        return .{ .logits = try qwen4ReadF32(testing.allocator, logits, x.s), .pending = pending };
    }

    fn prefill(self: *Qwen4LadderRig, sl: *Qwen4TestSlot, ids: []const i32) !void {
        sl.bindPass(ids.len);
        const shape = [_]c_int{ 1, @intCast(ids.len) };
        const arr = try mlx.newData(@ptrCast(ids.ptr), &shape, .int32);
        defer _ = mlx.mlx_array_free(arr);
        const logits = try forwardQwen4With(self.fx.xfm(), &sl.ctx, arr);
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
    }

    /// One batched decode step over `slots` at batched ladder stride `ladder`, filling (or discarding) the leaf.
    fn batchedStep(self: *Qwen4LadderRig, slots: []const *Qwen4TestSlot, ids: []const i32, ladder: u32, fill: bool) !Step {
        const x = self.fx.xfm();
        qwen4_state.of(x).decode_async_ladder = ladder;
        defer qwen4_state.of(x).decode_async_ladder = qwen4DecodeLadderStride(null);
        for (slots) |sl| sl.bindPass(1);
        const run = try qwen4BatchedPleForward(x, slots, ids, 1, false, true, fill);
        defer _ = mlx.mlx_array_free(run.logits);
        return .{ .logits = try qwen4ReadF32(testing.allocator, run.logits, x.s), .pending = run.pending };
    }
};

fn expectLogitBitsEqual(want: []const f32, got: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    if (std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got))) return;
    var n: usize = 0;
    var max: f32 = 0;
    for (want, got) |a, b| {
        if (@as(u32, @bitCast(a)) == @as(u32, @bitCast(b))) continue;
        n += 1;
        max = @max(max, @abs(a - b));
    }
    std.debug.print("logits differ in {d}/{d} entries, max |diff| {d}\n", .{ n, want.len, max });
    return error.TestExpectedEqual;
}

const StreamDeferredRig = struct {
    fx: Qwen4LadderHostFixture,
    layers: [4]MoeLayerWeights,
    arrays: [96]mlx.mlx_array = undefined,
    count: usize = 0,

    fn weight(self: *StreamDeferredRig, r: std.Random, shape: []const c_int) !mlx.mlx_array {
        const a = try attn256RandBf16(r, shape, self.fx.xfm().s);
        self.arrays[self.count] = a;
        self.count += 1;
        return a;
    }

    pub fn init(self: *StreamDeferredRig, pack: *const expert_stream_fixtures.TinyQuantPack) !void {
        try self.fx.init();
        const x = self.fx.xfm();
        x.config = .{
            .model_type = "qwen4_exp",
            .hidden_size = 64,
            .hc_count = 4,
            .num_hidden_layers = 4,
            .vocab_size = 16,
            .num_experts = 4,
            .num_experts_per_tok = 2,
            .moe_intermediate_size = 64,
            .hidden_act = .silu,
            .linear_num_key_heads = 1,
            .linear_num_value_heads = 1,
            .linear_key_head_dim = 32,
            .linear_value_head_dim = 32,
            .linear_conv_kernel_dim = 4,
            .quant_group_size = 32,
            .quant_bits = 4,
        };
        var prng = std.Random.DefaultPrng.init(183);
        const r = prng.random();
        const none: mlx.mlx_array = .{ .ctx = null };
        x.emb.w = try self.weight(r, &.{ 16, 64 });
        x.head.w = try self.weight(r, &.{ 16, 64 });
        x.scalars = .{ .one = try mlx.newFloat(1) };
        qwen4_state.of(x).ones_hidden = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&qwen4_state.of(x).ones_hidden.?, &[_]c_int{64}, 1, .bfloat16, x.s));
        var hc_weights = HcWeights{
            .norm_w = try self.weight(r, &.{ 4, 64 }),
            .down_w = try self.weight(r, &.{ 256, 8 }),
            .down_s = none,
            .down_b = none,
            .up_w = try self.weight(r, &.{ 8, 256 }),
            .up_s = none,
            .up_b = none,
            .inject = .{ .dense = try self.weight(r, &.{ 256, 4 }) },
        };
        try bindLinears(&hc_weights, &x.config);
        qwen4_state.of(x).mixer = hc_weights;
        var mw: MoeMlpWeights = std.mem.zeroInit(MoeMlpWeights, .{});
        mw.router = .{ .dense = try self.weight(r, &.{ 64, 4 }) };
        mw.switch_gate_w = try pack.residentBank(4, 0);
        mw.switch_gate_s = try pack.residentBank(4, 1);
        mw.switch_gate_b = try pack.residentBank(4, 2);
        mw.switch_up_w = try pack.residentBank(4, 3);
        mw.switch_up_s = try pack.residentBank(4, 4);
        mw.switch_up_b = try pack.residentBank(4, 5);
        mw.switch_down_w = try pack.residentBank(4, 6);
        mw.switch_down_s = try pack.residentBank(4, 7);
        mw.switch_down_b = try pack.residentBank(4, 8);
        for ([_]mlx.mlx_array{ mw.switch_gate_w, mw.switch_gate_s, mw.switch_gate_b, mw.switch_up_w, mw.switch_up_s, mw.switch_up_b, mw.switch_down_w, mw.switch_down_s, mw.switch_down_b }) |a| {
            self.arrays[self.count] = a;
            self.count += 1;
        }
        var la = LinearAttnWeights{
            .qkv_w = try self.weight(r, &.{ 64, 96 }),
            .qkv_s = none,
            .qkv_b = none,
            .z_w = try self.weight(r, &.{ 64, 32 }),
            .z_s = none,
            .z_b = none,
            .a_w = try self.weight(r, &.{ 64, 1 }),
            .a_s = none,
            .a_b = none,
            .b_w = try self.weight(r, &.{ 64, 1 }),
            .b_s = none,
            .b_b = none,
            .out_w = try self.weight(r, &.{ 32, 64 }),
            .out_s = none,
            .out_b = none,
            .conv1d_w = try self.weight(r, &.{ 96, 4, 1 }),
            .norm_w = try self.weight(r, &.{32}),
            .A_log = try self.weight(r, &.{1}),
            .dt_bias = try self.weight(r, &.{1}),
        };
        try bindLinears(&la, &x.config);
        try bindLinears(&mw, &x.config);
        for (&self.layers) |*layer| layer.* = .{
            .input_norm = none,
            .post_attn_norm = none,
            .is_linear = true,
            .attn = .{ .linear = la },
            .mlp = .{ .moe = mw },
            .hc_attn = hc_weights,
            .hc_mlp = hc_weights,
        };
        x.moe_layers = &self.layers;
    }

    pub fn deinit(self: *StreamDeferredRig) void {
        const x = self.fx.xfm();
        for (self.arrays[0..self.count]) |a| _ = mlx.mlx_array_free(a);
        inline for (.{ "gdn_q_scale", "gdn_k_scale", "gdn_eps", "gdn_ones_w" }) |name|
            if (@field(qwen4_state.ofConst(x).*, name)) |a| {
                _ = mlx.mlx_array_free(a);
            };
        if (qwen4_state.ofConst(x).ones_hidden) |a| _ = mlx.mlx_array_free(a);
        _ = mlx.mlx_array_free(x.scalars.one);
        self.fx.deinit();
    }
};

fn streamDeferredCheckpoint(dir: std.Io.Dir, pack: *const expert_stream_fixtures.TinyQuantPack) !void {
    const a = testing.allocator;
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try index.appendSlice(a, "{\"weight_map\":{");
    const header_len: usize = @intCast(std.mem.readInt(u64, pack.file[0..8], .little));
    for (0..4) |layer| {
        const copy = try a.dupe(u8, pack.file);
        defer a.free(copy);
        var pos: usize = 8;
        while (std.mem.indexOfPos(u8, copy[0 .. 8 + header_len], pos, "layers.0")) |found| {
            copy[found + 7] = @intCast('0' + layer);
            pos = found + 8;
        }
        var buf: [32]u8 = undefined;
        const file = try std.fmt.bufPrint(&buf, "layer-{d}.safetensors", .{layer});
        try dir.writeFile(testing.io, .{ .sub_path = file, .data = copy });
        for (0..expert_quant_mod.component_count) |ci| {
            var key_buf: [192]u8 = undefined;
            const key = try expert_quant_mod.tensorKey(&key_buf, @intCast(layer), @fromBackingInt(@intCast(ci)));
            const item = try std.fmt.allocPrint(a, "{s}\"{s}\":\"{s}\"", .{ if (layer == 0 and ci == 0) "" else ",", key, file });
            defer a.free(item);
            try index.appendSlice(a, item);
        }
    }
    try index.appendSlice(a, "}}");
    try dir.writeFile(testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

test "qwen4 MTP head: two explicit states with different origins and stash lengths round-trip" {
    try mlx.requireGpu();
    const t = std.testing;
    var xfm = testTrunk("qwen4_exp");
    xfm.s = mlx.gpuStream();
    xfm.allocator = t.allocator;
    qwen4_state.of(&xfm).mtp_owner = null;
    const head_cache = try KVCache.init(t.allocator, 1);
    var head: Qwen4Mtp = undefined;
    head.cache = head_cache;
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = 0;
    qwen4_state.of(&xfm).mtp = head;
    const m = &qwen4_state.of(&xfm).mtp.?;
    defer m.cache.deinit();

    const ca = try KVCache.init(t.allocator, 1);
    var a: Qwen4MtpState = .{ .cache = ca, .entry = m.entry, .seq_offset = 7, .pos_base = 3 };
    a.cache.step = 7;
    defer a.deinit();
    const cb = try KVCache.init(t.allocator, 1);
    var b: Qwen4MtpState = .{ .cache = cb, .entry = m.entry, .seq_offset = 2, .pos_base = 11 };
    b.cache.step = 2;
    defer b.deinit();

    const live_a = qwen4MtpLiveState(&a);
    const live_b = qwen4MtpLiveState(&b);
    try t.expect(live_a.cache == &a.cache);
    try t.expect(live_b.cache == &b.cache);
    try t.expect(qwen4_state.ofConst(&xfm).mtp_owner == null);
    try t.expectEqual(@as(usize, 0), m.seq_offset);

    const sa = a.meta();
    const sb = b.meta();
    try t.expectEqual(@as(usize, 7), sa.stash_len);
    try t.expectEqual(@as(c_int, 3), sa.origin);
    try t.expectEqual(@as(usize, 2), sb.stash_len);
    try t.expectEqual(@as(c_int, 11), sb.origin);

    live_a.seq_offset.* = 99;
    live_b.pos_base.* = -1;
    try t.expectEqual(@as(usize, 0), m.seq_offset);
    try t.expectEqual(@as(c_int, 0), m.pos_base);

    a.restoreMeta(sa);
    b.restoreMeta(sb);
    try t.expectEqual(sa, a.meta());
    try t.expectEqual(sb, b.meta());
    try t.expect(qwen4_state.ofConst(&xfm).mtp_owner == null);
}

test "qwen4 MTP head: two requests keep their own state through activate/release" {
    // Bar: after A appends and B activates, A's rows are not on the module; A re-activating
    // sees them again; releasing hands the module its own copy back.
    try mlx.requireGpu();
    const t = std.testing;
    var xfm = testTrunk("qwen4_exp");
    xfm.s = mlx.gpuStream();
    xfm.allocator = t.allocator;
    qwen4_state.of(&xfm).mtp_owner = null;
    const head_cache = try KVCache.init(t.allocator, 1);
    var head: Qwen4Mtp = undefined;
    head.cache = head_cache;
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = 0;
    qwen4_state.of(&xfm).mtp = head;
    const m = &qwen4_state.of(&xfm).mtp.?;
    defer m.cache.deinit();

    const ca = try KVCache.init(t.allocator, 1);
    var a: Qwen4MtpState = .{ .cache = ca, .entry = m.entry };
    defer a.deinit();
    const cb = try KVCache.init(t.allocator, 1);
    var b: Qwen4MtpState = .{ .cache = cb, .entry = m.entry };
    defer b.deinit();

    qwen4MtpActivate(&xfm, &a);
    m.seq_offset = 7;
    m.pos_base = 3;
    qwen4MtpActivate(&xfm, &a); // idempotent
    try t.expectEqual(@as(usize, 7), m.seq_offset);
    qwen4MtpActivate(&xfm, &b);
    try t.expectEqual(@as(usize, 0), m.seq_offset);
    try t.expectEqual(@as(c_int, -1), m.pos_base);
    m.seq_offset = 2;
    qwen4MtpActivate(&xfm, &a);
    try t.expectEqual(@as(usize, 7), m.seq_offset);
    try t.expectEqual(@as(c_int, 3), m.pos_base);
    try t.expectEqual(@as(usize, 2), b.seq_offset);
    qwen4MtpRelease(&xfm, &a);
    try t.expectEqual(@as(usize, 0), m.seq_offset);
    try t.expectEqual(@as(usize, 7), a.seq_offset);
    try t.expect(qwen4_state.ofConst(&xfm).mtp_owner == null);
}

test "exl3 MTP rows wider than the decode arm refuse by Exl3MtpRowsExceedDecode" {
    const s = mlx.gpuStream();
    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.config = .{
        .expert_layout = .exl3_k4,
        .num_experts = 4,
        .num_experts_per_tok = 4,
        .hidden_size = 8,
        .moe_intermediate_size = 8,
        .quant_bits = 0,
        .quant_group_size = 64,
        .quant_mode = .affine,
    };
    xfm.scalars = .{ .one = mlx.mlx_array_new_float(1.0) };
    defer _ = mlx.mlx_array_free(xfm.scalars.one);
    xfm.arch_state = .{};
    xfm.cells = .{};
    xfm.closures = .{};
    xfm.spec = .{};
    xfm.spec_capture_ssm = false;
    var mw: MoeMlpWeights = .{
        .switch_gate_w = mlx.mlx_array_new(),
        .switch_gate_s = mlx.mlx_array_new(),
        .switch_gate_b = mlx.mlx_array_new(),
        .switch_up_w = mlx.mlx_array_new(),
        .switch_up_s = mlx.mlx_array_new(),
        .switch_up_b = mlx.mlx_array_new(),
        .switch_down_w = mlx.mlx_array_new(),
        .switch_down_s = mlx.mlx_array_new(),
        .switch_down_b = mlx.mlx_array_new(),
        .shared_gate_w = mlx.mlx_array_new(),
        .shared_gate_s = mlx.mlx_array_new(),
        .shared_gate_b = mlx.mlx_array_new(),
        .shared_up_w = mlx.mlx_array_new(),
        .shared_up_s = mlx.mlx_array_new(),
        .shared_up_b = mlx.mlx_array_new(),
        .shared_down_w = mlx.mlx_array_new(),
        .shared_down_s = mlx.mlx_array_new(),
        .shared_down_b = mlx.mlx_array_new(),
    };
    try bindLinears(&mw, &xfm.config);
    defer {
        const arrs = [_]mlx.mlx_array{
            mw.switch_gate_w, mw.switch_gate_s, mw.switch_gate_b,
            mw.switch_up_w,   mw.switch_up_s,   mw.switch_up_b,
            mw.switch_down_w, mw.switch_down_s, mw.switch_down_b,
            mw.shared_gate_w, mw.shared_gate_s, mw.shared_gate_b,
            mw.shared_up_w,   mw.shared_up_s,   mw.shared_up_b,
            mw.shared_down_w, mw.shared_down_s, mw.shared_down_b,
        };
        for (arrs) |a| _ = mlx.mlx_array_free(a);
    }
    const shape = [_]c_int{ 17, 1, 8 };
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &shape, 3, .float16, s));
    try expectError(error.Exl3MtpRowsExceedDecode, mtpMoeRows(&xfm, x, &mw));
}

test "exl3 MTP fused rows match N solo calls on the same kernel" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const exl3 = expert_exl3;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const suh_meta = parsed.value.object.get("suh").?.object;
    const svh_meta = parsed.value.object.get("svh").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(suh_meta.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(suh_meta.get("data_offsets").?.array.items[1].integer);
    const v0: usize = @intCast(svh_meta.get("data_offsets").?.array.items[0].integer);
    const v1: usize = @intCast(svh_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const svh_bits = std.mem.bytesAsSlice(u16, data[v0..v1]);
    const E: usize = 4;
    const dim: usize = 128;
    const rows: usize = 8;
    const tile_n = 8 * 8 * 64;
    const stacked_t = try alloc.alloc(u16, E * tile_n);
    const stacked_suh = try alloc.alloc(u16, E * dim);
    const stacked_svh = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(stacked_t[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(stacked_suh[e * dim ..][0..dim], suh_bits);
        @memcpy(stacked_svh[e * dim ..][0..dim], svh_bits);
    }
    var prng = std.Random.DefaultPrng.init(47);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, rows * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const rw = try alloc.alloc(u16, dim * E);
    for (rw) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 0.05);
    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.config = .{
        .expert_layout = .exl3_k4,
        .num_experts = @intCast(E),
        .num_experts_per_tok = @intCast(E),
        .hidden_size = @intCast(dim),
        .moe_intermediate_size = @intCast(dim),
        .quant_bits = 0,
        .quant_group_size = 64,
        .quant_mode = .affine,
        .hidden_act = .silu,
    };
    xfm.scalars = .{ .one = mlx.mlx_array_new_float(1.0) };
    defer _ = mlx.mlx_array_free(xfm.scalars.one);
    xfm.arch_state = .{};
    xfm.cells = .{};
    xfm.closures = .{};
    xfm.spec = .{};
    xfm.spec_capture_ssm = false;
    const prev_st = qwen4_common.qwen4_standin_override;
    qwen4_common.qwen4_standin_override = .{ .moe_shared = true };
    defer qwen4_common.qwen4_standin_override = prev_st;
    const tr = mlx.mlx_array_new_data(stacked_t.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const suh = mlx.mlx_array_new_data(stacked_suh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const svh = mlx.mlx_array_new_data(stacked_svh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const router = mlx.mlx_array_new_data(rw.ptr, &[_]c_int{ @intCast(dim), @intCast(E) }, 2, .float16);
    defer _ = mlx.mlx_array_free(router);
    const none = mlx.mlx_array{ .ctx = null };
    const ident = try alloc.alloc(u16, dim * dim);
    @memset(ident, 0);
    for (0..dim) |i| ident[i * dim + i] = exl3.f32ToF16Bits(1.0);
    const sh_gate = mlx.mlx_array_new_data(ident.ptr, &[_]c_int{ @intCast(dim), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(sh_gate);
    const sh_up = mlx.mlx_array_new_data(ident.ptr, &[_]c_int{ @intCast(dim), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(sh_up);
    const sh_down = mlx.mlx_array_new_data(ident.ptr, &[_]c_int{ @intCast(dim), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(sh_down);
    const gbits = try alloc.alloc(u16, dim);
    @memset(gbits, 0);
    const sh_eg = mlx.mlx_array_new_data(gbits.ptr, &[_]c_int{ @intCast(dim), 1 }, 2, .float16);
    defer _ = mlx.mlx_array_free(sh_eg);
    var mw: MoeMlpWeights = .{
        .router = .{ .dense = router },
        .switch_gate_w = tr,
        .switch_gate_s = suh,
        .switch_gate_b = svh,
        .switch_up_w = tr,
        .switch_up_s = suh,
        .switch_up_b = svh,
        .switch_down_w = tr,
        .switch_down_s = suh,
        .switch_down_b = svh,
        .shared_gate_w = sh_gate,
        .shared_gate_s = none,
        .shared_gate_b = none,
        .shared_up_w = sh_up,
        .shared_up_s = none,
        .shared_up_b = none,
        .shared_down_w = sh_down,
        .shared_down_s = none,
        .shared_down_b = none,
        .shared_expert_gate = .{ .dense = sh_eg },
    };
    try bindLinears(&mw, &xfm.config);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), 1, @intCast(dim) }, 3, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    try mlx.check(mlx.mlx_array_eval(tr));
    try mlx.check(mlx.mlx_array_eval(suh));
    try mlx.check(mlx.mlx_array_eval(svh));
    try mlx.check(mlx.mlx_array_eval(router));
    try mlx.check(mlx.mlx_array_eval(sh_gate));
    try mlx.check(mlx.mlx_array_eval(sh_up));
    try mlx.check(mlx.mlx_array_eval(sh_down));
    try mlx.check(mlx.mlx_array_eval(sh_eg));
    try mlx.check(mlx.mlx_array_eval(x_arr));
    expert_exl3_kernels.resetFusedDispatchCount();
    expert_exl3_kernels.setPairSplitsForTest(1);
    defer expert_exl3_kernels.setPairSplitsForTest(null);
    const fused = try mtpMoeRows(&xfm, x_arr, &mw);
    defer _ = mlx.mlx_array_free(fused);
    const n_disp = expert_exl3_kernels.fusedDispatchCount();
    var c_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_f);
    try mlx.check(mlx.mlx_contiguous(&c_f, fused, false, s));
    try mlx.check(mlx.mlx_array_eval(c_f));
    const sf = mlx.mlx_array_data_float16(c_f) orelse return error.F16Unreadable;
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        const x1 = mlx.mlx_array_new_data(xh[r * dim ..][0..dim].ptr, &[_]c_int{ 1, 1, @intCast(dim) }, 3, .float16);
        defer _ = mlx.mlx_array_free(x1);
        const solo = try mtpMoeRows(&xfm, x1, &mw);
        defer _ = mlx.mlx_array_free(solo);
        var c_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_s);
        try mlx.check(mlx.mlx_contiguous(&c_s, solo, false, s));
        try mlx.check(mlx.mlx_array_eval(c_s));
        const ss = mlx.mlx_array_data_float16(c_s) orelse return error.F16Unreadable;
        for (0..dim) |i| {
            const a: u16 = @bitCast(sf[r * dim + i]);
            const b: u16 = @bitCast(ss[i]);
            try t.expectEqual(b, a);
        }
    }
    try t.expectEqual(@as(u32, 3), n_disp);
}

test "exl3 MoE prefill chunks return live mlx bytes to baseline" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var h = try Exl3MoeHarness.init(arena.allocator(), s, expert_exl3_kernels.DECODE_ROWS_MAX * 2, 53);
    defer h.deinit();
    const prev_st = qwen4_common.qwen4_standin_override;
    qwen4_common.qwen4_standin_override = .{};
    defer qwen4_common.qwen4_standin_override = prev_st;
    const chunk = struct {
        fn run(hh: *Exl3MoeHarness) !void {
            const y = try hh.xfm.moeMLP(hh.x, &hh.mw);
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_array_eval(y));
        }
    };
    try chunk.run(&h);
    try chunk.run(&h);
    try mlx.check(mlx.mlx_synchronize(s));
    _ = mlx.mlx_clear_cache();
    var base: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&base));
    try chunk.run(&h);
    try chunk.run(&h);
    try chunk.run(&h);
    try mlx.check(mlx.mlx_synchronize(s));
    _ = mlx.mlx_clear_cache();
    var after: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&after));
    try t.expectEqual(base, after);
}

test "exl3 MoE taps the layer's input rows and routing for a calibration capture" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const rows: usize = 6;
    var h = try Exl3MoeHarness.init(arena.allocator(), s, rows, 61);
    defer h.deinit();
    const prev_st = qwen4_common.qwen4_standin_override;
    defer qwen4_common.qwen4_standin_override = prev_st;
    qwen4_common.qwen4_standin_override = .{};
    const col = try imatrix_capture.Collector.init(t.allocator, s, "/dev/null", 1, Exl3MoeHarness.E, @import("qwen4_kld.zig").imatrix_naming);
    defer col.deinit();
    col.armRows(0);

    var ids_host: [rows * Exl3MoeHarness.E]i32 = undefined;
    var w_host: [rows * Exl3MoeHarness.E]u16 = undefined;
    for (0..rows) |r| for (0..Exl3MoeHarness.E) |k| {
        ids_host[r * Exl3MoeHarness.E + k] = @intCast((r + k) % Exl3MoeHarness.E);
        w_host[r * Exl3MoeHarness.E + k] = expert_exl3.f32ToF16Bits(0.25);
    };
    const shape3 = [_]c_int{ 1, rows, Exl3MoeHarness.E };
    const inds = mlx.mlx_array_new_data(&ids_host, &shape3, 3, .int32);
    defer _ = mlx.mlx_array_free(inds);
    const globals = mlx.mlx_array_new_data(&ids_host, &[_]c_int{ rows, Exl3MoeHarness.E }, 2, .int32);
    defer _ = mlx.mlx_array_free(globals);
    const scores = mlx.mlx_array_new_data(&w_host, &shape3, 3, .float16);
    defer _ = mlx.mlx_array_free(scores);
    const y = try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, true, null, .{
        .inds = inds,
        .norm_scores = scores,
        .imatrix = .{ .collector = col, .layer = 0, .global_ids = globals },
    });
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const taken = try col.takeRows();
    defer _ = mlx.mlx_array_free(taken.x);
    defer t.allocator.free(taken.ids);
    try t.expectEqualSlices(c_int, &[_]c_int{ rows, Exl3MoeHarness.dim }, mlx.getShape(taken.x));
    try t.expectEqual(@as(usize, Exl3MoeHarness.E), taken.topk);
    try t.expectEqualSlices(i32, &ids_host, taken.ids);
}

test "exl3 MoE answers the shared-expert standin with the routed sum" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var h = try Exl3MoeHarness.init(arena.allocator(), s, expert_exl3_kernels.DECODE_ROWS_MAX * 2, 59);
    defer h.deinit();
    const prev_st = qwen4_common.qwen4_standin_override;
    defer qwen4_common.qwen4_standin_override = prev_st;
    qwen4_common.qwen4_standin_override = .{};
    const routed = try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, true, null, null);
    defer _ = mlx.mlx_array_free(routed);
    qwen4_common.qwen4_standin_override = .{ .moe_shared = true };
    const got = try h.xfm.moeMLP(h.x, &h.mw);
    defer _ = mlx.mlx_array_free(got);
    var c_r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_r);
    var c_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_g);
    try mlx.check(mlx.mlx_contiguous(&c_r, routed, false, s));
    try mlx.check(mlx.mlx_contiguous(&c_g, got, false, s));
    try mlx.check(mlx.mlx_array_eval(c_r));
    try mlx.check(mlx.mlx_array_eval(c_g));
    const pr = mlx.mlx_array_data_float16(c_r) orelse return error.F16Unreadable;
    const pg = mlx.mlx_array_data_float16(c_g) orelse return error.F16Unreadable;
    const n = Exl3MoeHarness.dim * expert_exl3_kernels.DECODE_ROWS_MAX * 2;
    for (0..n) |i| {
        const a: u16 = @bitCast(pr[i]);
        const b: u16 = @bitCast(pg[i]);
        try t.expectEqual(a, b);
    }
}

test "exl3 loop LoRA MoE: a router + shared-expert LoRA wide prefill keeps the prefill expert kernels; only joined rows run as verify rows" {
    // A loop LoRA's wide prefill passes a router override AND skips the shared expert (its LoRA path runs it), which
    // once read as joined verify rows: every one of a 4096-row chunk's rows took the one-row decode kernel.
    const t = std.testing;
    try mlx.requireGpu();
    const was_engine = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_engine);
    const prev_st = qwen4_common.qwen4_standin_override;
    defer qwen4_common.qwen4_standin_override = prev_st;
    qwen4_common.qwen4_standin_override = .{};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gpu = mlx.gpuStream();
    const rows: usize = expert_exl3_kernels.DECODE_ROWS_MAX * 2 + 8;
    var h = try Exl3MoeHarness.initDtype(a, gpu, rows, 97, .bfloat16);
    defer h.deinit();
    h.xfm.allocator = t.allocator;
    const es = mlx.engine.stream();
    h.xfm.s = es;
    defer h.xfm.s = gpu;

    const D: c_int = @intCast(Exl3MoeHarness.dim);
    const E: c_int = @intCast(Exl3MoeHarness.E);
    const r: c_int = 4;
    const Mk = struct {
        fn bf16(st: mlx.mlx_stream, data: []const f32, shape: []const c_int) !mlx.mlx_array {
            const host = mlx.engine.enter(st);
            defer host.end();
            const f = try mlx.newData(data.ptr, shape, .float32);
            defer _ = mlx.mlx_array_free(f);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(out));
            return out;
        }
    };
    var prng = std.Random.DefaultPrng.init(97);
    const a_host = try a.alloc(f32, @intCast(3 * r * D));
    for (a_host) |*v| v.* = (prng.random().float(f32) * 2 - 1) * 0.05;
    const zeros = try a.alloc(f32, @intCast(r * D));
    @memset(zeros, 0);
    // One stacked down-projection on `x` for the router and the shared expert's gate/up; zero ups keep the sum exact.
    var lora: qwen4_common.LayerLoraGpu = .{};
    defer lora.deinit();
    lora.moe_in_a_t = try Mk.bf16(es, a_host, &.{ 3 * r, D });
    lora.moe_gate = .{ .b = try Mk.bf16(es, zeros[0..@intCast(r * E)], &.{ r, E }), .rank = r, .r_off = 0 };
    lora.shared_gate = .{ .b = try Mk.bf16(es, zeros, &.{ r, D }), .rank = r, .r_off = r };
    lora.shared_up = .{ .b = try Mk.bf16(es, zeros, &.{ r, D }), .rank = r, .r_off = 2 * r };
    try t.expect(lora.moe_gate.present() and lora.hasSharedMoe());

    const was = trunk_mod.mtp_verify_expert_rows_calls;
    const wide = try qwen4_moe.moeMlpWithLora(&h.xfm, h.x, &h.mw, null, &lora);
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_array_eval(wide));
    try t.expectEqual(was, trunk_mod.mtp_verify_expert_rows_calls);

    var parts: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (parts) |p| {
        _ = mlx.mlx_array_free(p);
    };
    try mlx.check(mlx.mlx_slice(&parts[0], h.x, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 3, D }, 3, &[_]c_int{ 1, 1, 1 }, 3, gpu));
    try mlx.check(mlx.mlx_slice(&parts[1], h.x, &[_]c_int{ 0, 3, 0 }, 3, &[_]c_int{ 1, 5, D }, 3, &[_]c_int{ 1, 1, 1 }, 3, gpu));
    for (parts) |p| try mlx.check(mlx.mlx_array_eval(p));
    const joined = try qwen4_moe.moeRowsWithLora(&h.xfm, &parts, &h.mw, &lora);
    defer {
        for (joined) |v| _ = mlx.mlx_array_free(v);
        t.allocator.free(joined);
    }
    for (joined) |v| try mlx.check(mlx.mlx_array_eval(v));
    try t.expectEqual(was + 1, trunk_mod.mtp_verify_expert_rows_calls);
}

test "exl3 resident decode folds the shared-expert gate tail into the finish reduce" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const prev_st = qwen4_common.qwen4_standin_override;
    defer qwen4_common.qwen4_standin_override = prev_st;
    qwen4_common.qwen4_standin_override = .{};
    for ([_]u64{ 71, 72, 73 }) |seed| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        var h = try Exl3MoeHarness.initDtype(arena.allocator(), s, 1, seed, .bfloat16);
        defer h.deinit();
        var rng = std.Random.DefaultPrng.init(seed);
        const seg = try attn256RandBf16Scaled(rng.random(), &.{ Exl3MoeHarness.dim, 1 }, 8.0, s);
        defer _ = mlx.mlx_array_free(seg);
        h.mw.shared_expert_gate = .{ .dense = seg };

        for ([_]bool{ true, false }) |skip| _ = mlx.mlx_array_free(try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, skip, null, null));
        const ops0 = mlx.op_count.load(.monotonic);
        const routed = try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, true, null, null);
        defer _ = mlx.mlx_array_free(routed);
        const down = (try h.xfm.moeSharedDown(.qmatmul, h.x, &h.mw, &.{})).?;
        defer _ = mlx.mlx_array_free(down);
        const logit = try h.xfm.moeSharedGateLogit(h.x, &h.mw);
        defer _ = mlx.mlx_array_free(logit);
        const ops2 = mlx.op_count.load(.monotonic);
        const want = try h.xfm.moeSharedGateTail(routed, logit, down);
        defer _ = mlx.mlx_array_free(want);

        const ops3 = mlx.op_count.load(.monotonic);
        const got = try h.xfm.moeMLP(h.x, &h.mw);
        defer _ = mlx.mlx_array_free(got);
        // The routed sum plus the shared projections, and nothing for sigmoid, multiply or add.
        try t.expectEqual(ops2 - ops0, mlx.op_count.load(.monotonic) - ops3);
        try qwen4ExpectMoeBitsEqual(want, got);
    }
}

test "exl3 MoE given its route folds the shared-expert gate tail as when it routes itself" {
    // A resident streamed layer hands its route in: the gate tail rides the routed launches all the same.
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const prev_st = qwen4_common.qwen4_standin_override;
    defer qwen4_common.qwen4_standin_override = prev_st;
    qwen4_common.qwen4_standin_override = .{};
    for ([_]usize{ 1, 7 }) |rows| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        var h = try Exl3MoeHarness.initDtype(arena.allocator(), s, rows, 80 + rows, .bfloat16);
        defer h.deinit();
        var rng = std.Random.DefaultPrng.init(rows);
        const seg = try attn256RandBf16Scaled(rng.random(), &.{ Exl3MoeHarness.dim, 1 }, 8.0, s);
        defer _ = mlx.mlx_array_free(seg);
        h.mw.shared_expert_gate = .{ .dense = seg };
        const k: usize = @intCast(h.xfm.config.num_experts_per_tok);
        const ids = try arena.allocator().alloc(u32, rows * k);
        const probs = try arena.allocator().alloc(u16, rows * k);
        for (0..rows) |r| for (0..k) |j| {
            ids[r * k + j] = @intCast((r + j) % Exl3MoeHarness.E);
            probs[r * k + j] = 0x3e80 + @as(u16, @intCast(j)) * 0x40;
        };
        const inds = try mlx.newData(ids.ptr, &.{ 1, @intCast(rows), @intCast(k) }, .uint32);
        defer _ = mlx.mlx_array_free(inds);
        const scores = try mlx.newData(probs.ptr, &.{ 1, @intCast(rows), @intCast(k) }, .bfloat16);
        defer _ = mlx.mlx_array_free(scores);

        for ([_]bool{ true, false }) |skip| _ = mlx.mlx_array_free(try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, skip, null, .{ .inds = inds, .norm_scores = scores }));
        const ops0 = mlx.op_count.load(.monotonic);
        const routed = try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, true, null, .{ .inds = inds, .norm_scores = scores });
        defer _ = mlx.mlx_array_free(routed);
        const down = (try h.xfm.moeSharedDown(.qmatmul, h.x, &h.mw, &.{})).?;
        defer _ = mlx.mlx_array_free(down);
        const logit = try h.xfm.moeSharedGateLogit(h.x, &h.mw);
        defer _ = mlx.mlx_array_free(logit);
        const ops2 = mlx.op_count.load(.monotonic);
        const want = try h.xfm.moeSharedGateTail(routed, logit, down);
        defer _ = mlx.mlx_array_free(want);

        const ops3 = mlx.op_count.load(.monotonic);
        const got = try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, false, null, .{ .inds = inds, .norm_scores = scores });
        defer _ = mlx.mlx_array_free(got);
        // The finish reduce takes the tail at one row; wider, both chains compose it.
        if (rows == 1) try t.expectEqual(ops2 - ops0, mlx.op_count.load(.monotonic) - ops3);
        try qwen4ExpectMoeBitsEqual(want, got);
    }
}

test "qwen4 elementwise tails run as one engine kernel each and give MLX's bytes, at decode and prefill widths" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    var xfm = test_support.testTrunk("qwen4_exp");
    const sides = [_]mlx.mlx_stream{ mlx.gpuStream(), mlx.engine.stream() };
    const hidden = 2560;
    const hc = 4;
    const Tail = enum { gated_add, inject, write, silu, attn_gate };
    xfm.config.attn_output_gate = true;
    const heads = 8;
    var rng = std.Random.DefaultPrng.init(0x5eed);
    for ([_]c_int{ 1, 7, 512 }) |rows| inline for (comptime std.enums.values(Tail)) |tail| {
        const shapes: []const []const c_int = switch (tail) {
            .gated_add => &.{ &.{ 1, rows, hidden }, &.{ 1, rows, 1 }, &.{ 1, rows, hidden } },
            .inject => &.{&.{ 1, rows, hc }},
            .write => &.{ &.{ 1, rows, hc, hidden }, &.{ 1, rows, 1, hidden }, &.{ 1, rows, hc, 1 } },
            .silu => &.{&.{ 1, rows, hidden }},
            .attn_gate => &.{ &.{ 1, heads, rows, 256 }, &.{ 1, rows, heads, 512 } },
        };
        var host: [3][]u16 = undefined;
        for (shapes, 0..) |sh, i| {
            var n: usize = 1;
            for (sh) |d| n *= @intCast(d);
            host[i] = try t.allocator.alloc(u16, n);
            rng.random().bytes(std.mem.sliceAsBytes(host[i]));
            for (host[i]) |*v| v.* = (v.* & 0x807F) | 0x3E80;
        }
        defer for (host[0..shapes.len]) |h| t.allocator.free(h);
        var bytes: [2][]u8 = undefined;
        var made: usize = 0;
        defer for (bytes[0..made]) |b| t.allocator.free(b);
        for (sides, 0..) |s, side| {
            xfm.s = s;
            var in: [3]mlx.mlx_array = undefined;
            for (shapes, 0..) |sh, i| {
                const h = try mlx.newData(host[i].ptr, sh, .bfloat16);
                defer _ = mlx.mlx_array_free(h);
                in[i] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_contiguous(&in[i], h, false, s));
                try mlx.check(mlx.mlx_array_eval(in[i]));
            }
            defer for (in[0..shapes.len]) |a| {
                _ = mlx.mlx_array_free(a);
            };
            const d0 = mlx.engine.stats().dispatches;
            const out = switch (tail) {
                .gated_add => try xfm.moeSharedGateTail(in[0], in[1], in[2]),
                .inject => try qwen4_hc.hcInjChain(&xfm, in[0]),
                .write => try qwen4_hc.hcWriteChain(&xfm, in[0], in[1], in[2]),
                .silu => try xfm.silu(in[0]),
                .attn_gate => blk: {
                    // The gate is the query projection's second half: a strided view, as the forward splits it.
                    var gate = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(gate);
                    try mlx.check(mlx.mlx_slice(&gate, in[1], &[_]c_int{ 0, 0, 0, 256 }, 4, &[_]c_int{ 1, rows, heads, 512 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                    break :blk try gatedAttnTail(&xfm, in[0], gate, undefined, .{ 1, rows, heads * 256 }, true);
                },
            };
            defer _ = mlx.mlx_array_free(out);
            if (side == 1) try t.expectEqual(@as(u64, 1), mlx.engine.stats().dispatches - d0);
            var c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_contiguous(&c, out, false, s));
            try mlx.check(mlx.mlx_array_eval(c));
            const n = mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c);
            bytes[side] = try t.allocator.dupe(u8, mlx.mlx_array_data_uint8(c).?[0..n]);
            made += 1;
        }
        try t.expectEqualSlices(u8, bytes[0], bytes[1]);
    };
}

test "exl3 MoE on the engine past one row adds the shared expert's gated tail as one kernel, with MLX's bytes" {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const prev_st = qwen4_common.qwen4_standin_override;
    defer qwen4_common.qwen4_standin_override = prev_st;
    qwen4_common.qwen4_standin_override = .{};
    const gpu = mlx.gpuStream();
    for ([_]usize{ 7, 64 }) |rows| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        var h = try Exl3MoeHarness.initDtype(arena.allocator(), gpu, rows, 90 + rows, .bfloat16);
        defer h.deinit();
        var rng = std.Random.DefaultPrng.init(rows);
        const seg = try attn256RandBf16Scaled(rng.random(), &.{ Exl3MoeHarness.dim, 1 }, 8.0, gpu);
        defer _ = mlx.mlx_array_free(seg);
        h.mw.shared_expert_gate = .{ .dense = seg };
        const k: usize = @intCast(h.xfm.config.num_experts_per_tok);
        const ids = try arena.allocator().alloc(u32, rows * k);
        const probs = try arena.allocator().alloc(u16, rows * k);
        for (0..rows) |r| for (0..k) |j| {
            ids[r * k + j] = @intCast((r + j) % Exl3MoeHarness.E);
            probs[r * k + j] = 0x3e80 + @as(u16, @intCast(j)) * 0x40;
        };
        const inds = try mlx.newData(ids.ptr, &.{ 1, @intCast(rows), @intCast(k) }, .uint32);
        defer _ = mlx.mlx_array_free(inds);
        const scores = try mlx.newData(probs.ptr, &.{ 1, @intCast(rows), @intCast(k) }, .bfloat16);
        defer _ = mlx.mlx_array_free(scores);
        const want = try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, false, null, .{ .inds = inds, .norm_scores = scores });
        defer _ = mlx.mlx_array_free(want);
        try mlx.check(mlx.mlx_array_eval(want));

        h.xfm.s = mlx.engine.stream();
        for ([_]bool{ true, false }) |skip| _ = mlx.mlx_array_free(try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, skip, null, .{ .inds = inds, .norm_scores = scores }));
        const d0 = mlx.engine.stats().dispatches;
        _ = mlx.mlx_array_free(try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, true, null, .{ .inds = inds, .norm_scores = scores }));
        const down = (try h.xfm.moeSharedDown(.qmatmul, h.x, &h.mw, &.{})).?;
        _ = mlx.mlx_array_free(down);
        const logit = try h.xfm.moeSharedGateLogit(h.x, &h.mw);
        _ = mlx.mlx_array_free(logit);
        const parts = mlx.engine.stats().dispatches - d0;
        const d1 = mlx.engine.stats().dispatches;
        const got = try h.xfm.moeMLP2WithRouter(h.x, h.x, &h.mw, null, false, null, .{ .inds = inds, .norm_scores = scores });
        defer _ = mlx.mlx_array_free(got);
        // The finish reduce folds the gated tail across decode/verify rows (`<= DECODE_ROWS_MAX`); wider prefill runs one tail kernel.
        const want_dispatches = if (rows <= sushi_exl3.kernels.DECODE_ROWS_MAX) parts else parts + 1;
        try t.expectEqual(want_dispatches, mlx.engine.stats().dispatches - d1);
        try qwen4ExpectMoeBitsEqual(want, got);
        h.xfm.s = gpu;
    }
}

test "qwen4 PLE spec capture follows the verify flag, streamed or not" {
    var state: qwen4_mod.Qwen4State = undefined;
    state.hash.ngram_size = 3;
    var xfm = testTrunk("qwen4_exp");
    qwen4_state.of(&xfm).model = &state;
    xfm.expert_stream = null;
    xfm.spec_capture_ssm = false;
    var entry = SSMCacheEntry{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    entry.spec_ple_len = 17;
    try testing.expect(!qwen4_hc.pleClaimSpecCapture(&xfm, &entry, 4));
    try testing.expectEqual(@as(u32, 0), entry.spec_ple_len);
    xfm.spec_capture_ssm = true;
    try testing.expect(qwen4_hc.pleClaimSpecCapture(&xfm, &entry, 4));
    try testing.expectEqual(@as(u32, 6), entry.spec_ple_len);
    var engine: expert_stream_mod.Engine = undefined;
    xfm.expert_stream = &engine;
    entry.spec_ple_len = 17;
    try testing.expect(qwen4_hc.pleClaimSpecCapture(&xfm, &entry, 4));
    try testing.expectEqual(@as(u32, 6), entry.spec_ple_len);
    xfm.spec_capture_ssm = false;
    try testing.expect(!qwen4_hc.pleClaimSpecCapture(&xfm, &entry, 4));
    try testing.expectEqual(@as(u32, 0), entry.spec_ple_len);
}

test "moe decode dispatch: rows vs sorted vs gatherQmv" {
    moe_gqmv.moe_rows_fused_override = true;
    defer moe_gqmv.moe_rows_fused_override = null;
    qwen4_common.qwen4_standin_override = .{};
    defer qwen4_common.qwen4_standin_override = null;
    const K: c_int = 10;
    var b: c_int = 2;
    while (b <= 8) : (b += 1) {
        try std.testing.expectEqual(MoeDecodeDispatchArm.rows, moeDecodeDispatchArm(b, 1, K));
    }
    try std.testing.expectEqual(MoeDecodeDispatchArm.sorted, moeDecodeDispatchArm(9, 1, K));
    try std.testing.expectEqual(MoeDecodeDispatchArm.rows, moeDecodeDispatchArm(2, 2, K));
    for (2..17) |width| try std.testing.expectEqual(MoeDecodeDispatchArm.rows, moeDecodeDispatchArm(1, @intCast(width), K));
    try std.testing.expectEqual(MoeDecodeDispatchArm.rows, moeDecodeDispatchArm(8, 2, K));
    try std.testing.expectEqual(MoeDecodeDispatchArm.sorted, moeDecodeDispatchArm(8, 3, K));
    try std.testing.expectEqual(MoeDecodeDispatchArm.sorted, moeDecodeDispatchArm(1, 17, K));
    try std.testing.expectEqual(MoeDecodeDispatchArm.gather_qmv, moeDecodeDispatchArm(1, 1, K));
    qwen4_common.qwen4_standin_override = .{ .moe_gateup = true };
    try std.testing.expectEqual(MoeDecodeDispatchArm.sorted, moeDecodeDispatchArm(2, 1, K));
    qwen4_common.qwen4_standin_override = .{ .moe_down = true };
    try std.testing.expectEqual(MoeDecodeDispatchArm.sorted, moeDecodeDispatchArm(2, 1, K));
    qwen4_common.qwen4_standin_override = .{};
}

test "ropeAtPositions YaRN: cos/sin carry mscale on the rotated slice" {
    // Power-of-two mscale so the rotated slice is an exact doubling of the
    // mscale-1.0 arm (same yarn_inv_freq, yarnActive stays on). The pass-through
    // tail must not move: those dims never enter the rotation.
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var c = ModelConfig{};
    c.model_type = "qwen4_exp";
    c.head_dim = 256;
    c.partial_rotary_factor = 0.25;
    c.rope_theta = 10_000_000.0;
    c.rope_yarn = true;
    c.yarn_factor = 4.0;
    c.yarn_orig_max_pos = 262_144;
    c.yarn_attention_factor = 2.0;
    c.yarn_beta_fast = 32.0;
    c.yarn_beta_slow = 1.0;

    const rotary: c_int = 64;
    const half: usize = 32;
    const inv = try testing.allocator.alloc(f64, half);
    defer testing.allocator.free(inv);
    trunk_mod.yarnSpec(&c).invFreq(inv);

    var den_f32: [half]f32 = undefined;
    for (inv, 0..) |v, i| den_f32[i] = @floatCast(1.0 / v);
    const fshape = [_]c_int{@intCast(half)};
    const freqs = mlx.mlx_array_new_data(&den_f32, &fshape, 1, .float32);
    defer _ = mlx.mlx_array_free(freqs);

    var t: Trunk = undefined;
    t.s = s;
    t.allocator = testing.allocator;
    t.config = c;
    t.yarn = .{ .freqs = freqs, .inv_freq = inv };
    try testing.expect(t.yarnActive());

    var ones: [256]f32 = @splat(1.0);
    const xshape = [_]c_int{ 1, 1, 1, 256 };
    const x = mlx.mlx_array_new_data(&ones, &xshape, 4, .float32);
    defer _ = mlx.mlx_array_free(x);

    const scaled = try t.ropeAtPositions(x, rotary, c.rope_theta, 1234.0, 1.0, 1);
    defer _ = mlx.mlx_array_free(scaled);

    t.config.yarn_attention_factor = 1.0;
    try testing.expect(t.yarnActive());
    const unscaled = try t.ropeAtPositions(x, rotary, c.rope_theta, 1234.0, 1.0, 1);
    defer _ = mlx.mlx_array_free(unscaled);

    var sf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sf);
    var uf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uf);
    try mlx.check(mlx.mlx_astype(&sf, scaled, .float32, s));
    try mlx.check(mlx.mlx_astype(&uf, unscaled, .float32, s));
    try mlx.check(mlx.mlx_array_eval(sf));
    try mlx.check(mlx.mlx_array_eval(uf));
    const sv = mlx.mlx_array_data_float32(sf).?;
    const uv = mlx.mlx_array_data_float32(uf).?;
    for (0..64) |i| try testing.expectEqual(uv[i] * 2.0, sv[i]);
    for (64..256) |i| try testing.expectEqual(uv[i], sv[i]);
}

test "qwen4_exp yarn: the device denominator and the host spectrum are one spectrum" {
    // The engine spells the SAME YaRN spectrum twice: mlx_fast_rope and the
    // fused-angle probe take a DENOMINATOR array (angle = position / freqs),
    // while the host cos/sin tables (`fillCosSin`, `ropeAtPositions`) take
    // inv_freq (angle = position × inv_freq). If the two ever drift, prefill and
    // decode rotate differently — the model would hold one position for the
    // prompt and another for everything generated after it, and nothing errors.
    var c = ModelConfig{};
    c.model_type = "qwen4_exp";
    c.head_dim = 256;
    c.partial_rotary_factor = 0.25;
    c.rope_theta = 10_000_000.0;
    c.rope_yarn = true;
    c.yarn_factor = 4.0;
    c.yarn_orig_max_pos = 262_144;
    c.yarn_attention_factor = 1.138629436111989;
    c.yarn_beta_fast = 32.0;
    c.yarn_beta_slow = 1.0;
    c.max_position_embeddings = 1_048_576;

    // qwen4's ONE trunk rope: 64 of 256 dims, 32 frequencies — which is also
    // the width the QSA indexer rotates (it takes rope_dims from head_dim, not
    // from indexer_head_dim), so a single table serves every consumer.
    try testing.expectEqual(@as(u32, 64), c.yarnRotaryDim());
    try testing.expectApproxEqAbs(@as(f32, 0.25), c.yarnPartial(), 1e-9);
    try testing.expectEqual(@as(u32, 1_048_576), c.contextCap());

    var inv: [32]f64 = undefined;
    trunk_mod.yarnSpec(&c).invFreq(&inv);
    var den: [32]f64 = undefined;
    trunk_mod.computeYarnFreqs(
        &den,
        c.head_dim,
        c.yarnPartial(),
        c.rope_theta,
        c.yarn_factor,
        c.yarn_beta_fast,
        c.yarn_beta_slow,
        c.yarn_orig_max_pos,
        c.yarn_truncate,
    );
    for (inv, den) |a, b| try testing.expectApproxEqRel(@as(f64, 1.0), a * b, 1e-12);
    // Wavelengths run from one token (the fastest rotary dim) to the whole
    // stretched window (the slowest), strictly increasing — the shape every
    // consumer assumes when it indexes the table by dim.
    try testing.expectApproxEqRel(@as(f64, 1.0), den[0], 1e-12);
    for (den[1..], 1..) |b, i| try testing.expect(b > den[i - 1]);
    // The table's width is what the composed path multiplies: attention_factor
    // across exactly the first `yarnRotaryDim` dims of the head, 1.0 across the
    // 192 pass-through dims (scaling those would change values RoPE never wrote).
    const rotary = c.yarnRotaryDim();
    try testing.expectEqual(@as(usize, rotary), inv.len * 2);
    try testing.expect(rotary < c.head_dim); // partial rotary ⇒ a real pass-through tail
    try testing.expect(c.yarn_attention_factor > 1.0); // factor 4 ⇒ mscale 1.1386…
}

test "splitMaskedSdpa256: verify-width array-mask rows split through the vector kernel match one dispatch" {
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x5b5b);
    const rnd = prng.random();
    // gqa 12 like qwen4_exp (24/2): qL 4 is the unfused fallback in stock MLX.
    const q_shape = [_]c_int{ 1, 24, 4, 256 };
    const kv_shape = [_]c_int{ 1, 2, 300, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    const mask = try attn256QsaMask(rnd, 4, 300);
    defer _ = mlx.mlx_array_free(mask);
    const scale: f32 = 1.0 / 16.0;
    const split = (try splitMaskedSdpa256(s, q, k, v, scale, mask)) orelse return error.SplitDeclined;
    defer _ = mlx.mlx_array_free(split);
    const ref = try attn256Reference(q, k, v, scale, "array", mask, s);
    defer _ = mlx.mlx_array_free(ref);
    try std.testing.expect(try attn256MaxDiff(split, ref, s) < 0.005);
    // qL 2 already fits the vector kernel: declined.
    const q2_shape = [_]c_int{ 1, 24, 2, 256 };
    const q2 = try attn256RandBf16(rnd, &q2_shape, s);
    defer _ = mlx.mlx_array_free(q2);
    const m2 = try attn256QsaMask(rnd, 2, 300);
    defer _ = mlx.mlx_array_free(m2);
    try std.testing.expect((try splitMaskedSdpa256(s, q2, k, v, scale, m2)) == null);
}

test "causal verify attention rows are bit-identical to decode at Qwen3.8 geometry" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8) }) |config| {
        for ([_]c_int{ 37, 1022, 8190 }) |prefix| {
            for ([_]usize{ 2, 5, 8 }) |wi| {
                const width: c_int = @intCast(wi);
                var cache = try KVCache.initWithConfig(testing.allocator, 1, config);
                defer cache.deinit();
                cache.bound(test_request_end);
                const k = try qkvIdentityArray(s, 2, prefix + width, 256, 0.17, .bfloat16);
                defer _ = mlx.mlx_array_free(k);
                const v = try qkvIdentityArray(s, 2, prefix + width, 256, 3.37, .bfloat16);
                defer _ = mlx.mlx_array_free(v);
                var view = try cache.update(0, k, v, s, 0);
                defer view.deinit();
                const q = try qkvIdentityArray(s, 24, width, 256, 9.13, .bfloat16);
                defer _ = mlx.mlx_array_free(q);
                var verify = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(verify);
                if (try splitCausalSdpa(s, q, view.k, view.v, 1.0 / 16.0)) |out| {
                    _ = mlx.mlx_array_free(verify);
                    verify = out;
                } else {
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&verify, q, view.k, view.v, 1.0 / 16.0, "causal", .{ .ctx = null }, .{ .ctx = null }, false, s));
                }
                for (0..wi) |ri| {
                    const row: c_int = @intCast(ri);
                    const qr = try sliceAttentionSeq(s, q, row, row + 1);
                    defer _ = mlx.mlx_array_free(qr);
                    const kr = try sliceAttentionSeq(s, view.k, 0, prefix + row + 1);
                    defer _ = mlx.mlx_array_free(kr);
                    const vr = try sliceAttentionSeq(s, view.v, 0, prefix + row + 1);
                    defer _ = mlx.mlx_array_free(vr);
                    var tick = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(tick);
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&tick, qr, kr, vr, 1.0 / 16.0, "", .{ .ctx = null }, .{ .ctx = null }, false, s));
                    const got = try sliceAttentionSeq(s, verify, row, row + 1);
                    defer _ = mlx.mlx_array_free(got);
                    qkvExpectBitsEqual(s, tick, got) catch |err| {
                        std.debug.print("causal Qwen3.8 kv bits={d} prefix={d} width={d} row={d}\n", .{ config.bits, prefix, width, row });
                        return err;
                    };
                }
            }
        }
    }
}

test "splitCausalSdpa: parity vs single causal sdpa at GQA=6 (q 6..9) and GQA=8 (q 5..9)" {
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x5D9A);
    const rnd = prng.random();

    // Verify both GQA=6 (Qwen3.6-27B: 12/2, group=5, q 6..9) and GQA=8 (Qwen4-35B-A3B: 16/2, group=4, q 5..9)
    // over a long-ish KV so prefix key slices differ measurably from full kL.
    const kL: c_int = 193;
    const cases = [_]struct { hq: c_int, min_q: c_int }{
        .{ .hq = 12, .min_q = 6 },
        .{ .hq = 16, .min_q = 5 },
    };
    for (cases) |c| {
        var qL: c_int = c.min_q;
        while (qL <= 9) : (qL += 1) {
            const q_shape = [_]c_int{ 1, c.hq, qL, 256 };
            const kv_shape = [_]c_int{ 1, 2, kL, 256 };
            const q = try attn256RandBf16(rnd, &q_shape, s);
            defer _ = mlx.mlx_array_free(q);
            const k = try attn256RandBf16(rnd, &kv_shape, s);
            defer _ = mlx.mlx_array_free(k);
            const v = try attn256RandBf16(rnd, &kv_shape, s);
            defer _ = mlx.mlx_array_free(v);
            const scale: f32 = 1.0 / 16.0;

            const split = (try splitCausalSdpa(s, q, k, v, scale)) orelse return error.SplitDeclined;
            defer _ = mlx.mlx_array_free(split);
            const ref = try attn256Reference(q, k, v, scale, "causal", .{ .ctx = null }, s);
            defer _ = mlx.mlx_array_free(ref);

            // Tolerance, not byte-identity: the split changes which sdpa kernel
            // runs and therefore the reduction order (the verify-lane rule).
            const max_diff = try attn256FiniteMaxDiff(split, ref, s);
            try std.testing.expect(max_diff < 0.005);
        }
    }
}

test "splitCausalSdpa: declines outside its envelope" {
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x5DEC);
    const rnd = prng.random();

    const kv_shape = [_]c_int{ 1, 2, 64, 256 };
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);

    // q_len within vector envelope (GQA=6 q=5 -> 30<=32; GQA=8 q=4 -> 32<=32) and 10 (above split window).
    const q5_gqa6_shape = [_]c_int{ 1, 12, 5, 256 };
    const q5_gqa6 = try attn256RandBf16(rnd, &q5_gqa6_shape, s);
    defer _ = mlx.mlx_array_free(q5_gqa6);
    try std.testing.expect((try splitCausalSdpa(s, q5_gqa6, k, k, 1.0)) == null);
    const q4_gqa8_shape = [_]c_int{ 1, 16, 4, 256 };
    const q4_gqa8 = try attn256RandBf16(rnd, &q4_gqa8_shape, s);
    defer _ = mlx.mlx_array_free(q4_gqa8);
    try std.testing.expect((try splitCausalSdpa(s, q4_gqa8, k, k, 1.0)) == null);
    const q10_shape = [_]c_int{ 1, 16, 10, 256 };
    const q10 = try attn256RandBf16(rnd, &q10_shape, s);
    defer _ = mlx.mlx_array_free(q10);
    try std.testing.expect((try splitCausalSdpa(s, q10, k, k, 1.0)) == null);

    // Batch 2 -> null (their gate; the exactness argument is B==1 only).
    const qb_shape = [_]c_int{ 2, 16, 7, 256 };
    const qb = try attn256RandBf16(rnd, &qb_shape, s);
    defer _ = mlx.mlx_array_free(qb);
    const kb_shape = [_]c_int{ 2, 2, 64, 256 };
    const kb = try attn256RandBf16(rnd, &kb_shape, s);
    defer _ = mlx.mlx_array_free(kb);
    try std.testing.expect((try splitCausalSdpa(s, qb, kb, kb, 1.0)) == null);

    // head_dim 128 -> null (MLX's own full kernel already covers it).
    const q128_shape = [_]c_int{ 1, 16, 7, 128 };
    const q128 = try attn256RandBf16(rnd, &q128_shape, s);
    defer _ = mlx.mlx_array_free(q128);
    const k128_shape = [_]c_int{ 1, 2, 64, 128 };
    const k128 = try attn256RandBf16(rnd, &k128_shape, s);
    defer _ = mlx.mlx_array_free(k128);
    try std.testing.expect((try splitCausalSdpa(s, q128, k128, k128, 1.0)) == null);

    // KV shorter than q -> null (no window to split).
    const kshort_shape = [_]c_int{ 1, 2, 5, 256 };
    const kshort = try attn256RandBf16(rnd, &kshort_shape, s);
    defer _ = mlx.mlx_array_free(kshort);
    const q7_shape = [_]c_int{ 1, 16, 7, 256 };
    const q7 = try attn256RandBf16(rnd, &q7_shape, s);
    defer _ = mlx.mlx_array_free(q7);
    try std.testing.expect((try splitCausalSdpa(s, q7, kshort, kshort, 1.0)) == null);
}

test "qk norm rope fused: bit-identical at the qwen geometry (rd=32, strided post-split q)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x40FD);
    const rnd = prng.random();

    const hq: c_int = 8;
    const hk: c_int = 2;
    const eps: f32 = 1.0e-6;
    const eps_arr = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_arr);
    const base = mlx.mlx_optional_float{ .value = 5000000.0, .has_value = true };
    const no_freqs = mlx.mlx_array{ .ctx = null };

    for ([_]c_int{ 0, 4093 }) |offset| {
        // q arrives as the attn_output_gate SPLIT view: [1,1,hq,256] with the
        // first 128 of each 256 being the query half — a strided view, which
        // ensure_row_contiguous must materialize without changing values.
        const qg_shape = [_]c_int{ 1, 1, hq, 256 };
        const q_gate = try attn256RandBf16(rnd, &qg_shape, s);
        defer _ = mlx.mlx_array_free(q_gate);
        var split_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(split_vec);
        try mlx.check(mlx.mlx_split(&split_vec, q_gate, 2, -1, s));
        var q_view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_view);
        try mlx.check(mlx.mlx_vector_array_get(&q_view, split_vec, 0)); // [1,1,hq,128] strided

        const k_shape = [_]c_int{ 1, 1, hk * 128 };
        const k = try attn256RandBf16(rnd, &k_shape, s);
        defer _ = mlx.mlx_array_free(k);
        const w_shape = [_]c_int{128};
        const qw = try attn256RandBf16(rnd, &w_shape, s);
        defer _ = mlx.mlx_array_free(qw);
        const kw = try attn256RandBf16(rnd, &w_shape, s);
        defer _ = mlx.mlx_array_free(kw);

        const angles = try ropeAngleRow(s, 32, base, no_freqs, offset, std.testing.allocator);
        defer _ = mlx.mlx_array_free(angles);
        const pair = (try fusedQkNormRope(s, q_view, k, qw, kw, angles, null, eps_arr, hq, hk, 32)) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(pair[0]);
        defer _ = mlx.mlx_array_free(pair[1]);

        // Composed reference over the SAME strided view (the shipped chain
        // norms the view directly).
        var qn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qn);
        try mlx.check(mlx.mlx_fast_rms_norm(&qn, q_view, qw, eps, s));
        const perm = [_]c_int{ 0, 2, 1, 3 };
        var qt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qt);
        try mlx.check(mlx.mlx_transpose_axes(&qt, qn, &perm, 4, s));
        var rq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rq);
        try mlx.check(mlx.mlx_fast_rope(&rq, qt, 32, false, base, 1.0, offset, no_freqs, s));

        const rk = try qkComposedRef(s, k, kw, null, hk, 32, base, no_freqs, offset, eps);
        defer _ = mlx.mlx_array_free(rk);

        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pair[0], rq, s));
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pair[1], rk, s));
    }
}

test "qk norm rope fused hd-256: bit-identical at qwen 24q/4kv rd=64, S 1..16 incl. strided q" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x256A);
    const rnd = prng.random();

    const hq: c_int = 24;
    const hk: c_int = 4;
    const rd: c_int = 64;
    const eps: f32 = 1.0e-6;
    const eps_arr = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_arr);
    const base = mlx.mlx_optional_float{ .value = 10000000.0, .has_value = true };
    const no_freqs = mlx.mlx_array{ .ctx = null };
    const perm = [_]c_int{ 0, 2, 1, 3 };

    for ([_]c_int{ 1, 3, 9, 16, 32 }) |seq| {
        for ([_]c_int{ 0, 8191 }) |offset| {
            // q arrives as the attn_output_gate SPLIT view: [1,S,hq,512] with
            // the first 256 of each 512 being the query half.
            const qg_shape = [_]c_int{ 1, seq, hq, 512 };
            const q_gate = try attn256RandBf16(rnd, &qg_shape, s);
            defer _ = mlx.mlx_array_free(q_gate);
            var split_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(split_vec);
            try mlx.check(mlx.mlx_split(&split_vec, q_gate, 2, -1, s));
            var q_view = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_view);
            try mlx.check(mlx.mlx_vector_array_get(&q_view, split_vec, 0)); // [1,S,hq,256] strided

            const k_shape = [_]c_int{ 1, seq, hk, 256 };
            const k = try attn256RandBf16(rnd, &k_shape, s);
            defer _ = mlx.mlx_array_free(k);
            const w_shape = [_]c_int{256};
            const qw = try attn256RandBf16(rnd, &w_shape, s);
            defer _ = mlx.mlx_array_free(qw);
            const kw = try attn256RandBf16(rnd, &w_shape, s);
            defer _ = mlx.mlx_array_free(kw);

            const angles = try ropeAngleRows(s, rd, base, no_freqs, offset, seq, std.testing.allocator, 1.0);
            defer _ = mlx.mlx_array_free(angles);
            const pair = (try fusedQkNormRope256(s, q_view, k, qw, kw, angles, eps_arr, hq, hk, seq, rd)) orelse return error.FusedDeclined;
            defer _ = mlx.mlx_array_free(pair[0]);
            defer _ = mlx.mlx_array_free(pair[1]);
            // Direct packed q+gate [1, S, HQ, 512] input must produce identical bytes with zero copy.
            const packed_pair = (try fusedQkNormRope256(s, q_gate, k, qw, kw, angles, eps_arr, hq, hk, seq, rd)) orelse return error.FusedDeclined;
            defer _ = mlx.mlx_array_free(packed_pair[0]);
            defer _ = mlx.mlx_array_free(packed_pair[1]);
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pair[0], packed_pair[0], s));
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pair[1], packed_pair[1], s));

            // Composed reference over the SAME inputs (norm → transpose → rope).
            inline for (.{ .{ q_view, qw, pair[0] }, .{ k, kw, pair[1] } }) |case| {
                var n = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(n);
                try mlx.check(mlx.mlx_fast_rms_norm(&n, case[0], case[1], eps, s));
                var t = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(t);
                try mlx.check(mlx.mlx_transpose_axes(&t, n, &perm, 4, s));
                var r = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(r);
                try mlx.check(mlx.mlx_fast_rope(&r, t, rd, false, base, 1.0, offset, no_freqs, s));
                try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(case[2], r, s));
            }
        }
    }
}

test "qk norm rope fused hd-256 serves prefill widths: the composed chain's bytes past 32 rows, one engine pipeline for every width" {
    try mlx.requireGpu();
    var prng = std.Random.DefaultPrng.init(0x256B);
    const rnd = prng.random();
    const hq: c_int = 24;
    const hk: c_int = 2;
    const rd: c_int = 64;
    const eps: f32 = 1.0e-6;
    const base = mlx.mlx_optional_float{ .value = 10000000.0, .has_value = true };
    const no_freqs = mlx.mlx_array{ .ctx = null };
    const perm = [_]c_int{ 0, 2, 1, 3 };
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const gpu = mlx.gpuStream();
    var made: ?u64 = null;
    for ([_]c_int{ 33, 512, 4097 }) |seq| {
        // Generate & evaluate the read-only inputs ONCE per width on the gpu stream, then reuse them
        // on both streams (they are immutable after eval; the fused kernel only reads them).
        const eps_arr = mlx.mlx_array_new_float(eps);
        defer _ = mlx.mlx_array_free(eps_arr);
        const qg_shape = [_]c_int{ 1, seq, hq, 512 };
        const q_gate = try attn256RandBf16(rnd, &qg_shape, gpu);
        defer _ = mlx.mlx_array_free(q_gate);
        var split_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(split_vec);
        try mlx.check(mlx.mlx_split(&split_vec, q_gate, 2, -1, gpu));
        var q_view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_view);
        try mlx.check(mlx.mlx_vector_array_get(&q_view, split_vec, 0));
        const k_shape = [_]c_int{ 1, seq, hk, 256 };
        const k = try attn256RandBf16(rnd, &k_shape, gpu);
        defer _ = mlx.mlx_array_free(k);
        const w_shape = [_]c_int{256};
        const qw = try attn256RandBf16(rnd, &w_shape, gpu);
        defer _ = mlx.mlx_array_free(qw);
        const kw = try attn256RandBf16(rnd, &w_shape, gpu);
        defer _ = mlx.mlx_array_free(kw);
        const offset: c_int = 8191;
        const angles = try ropeAngleRows(gpu, rd, base, no_freqs, offset, seq, std.testing.allocator, 1.0);
        defer _ = mlx.mlx_array_free(angles);
        // Materialize a contiguous [1, S, HQ, 256] slice up front so the pipeline-count check below
        // isolates `sushi_qk_norm_rope_256` (not `ensure_row_contiguous`'s copy kernel for strided `q_view`).
        var q_contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_contig);
        try mlx.check(mlx.mlx_contiguous(&q_contig, q_view, false, gpu));
        try mlx.check(mlx.mlx_array_eval(q_contig));
        // Force the shared inputs to materialize once so both arms just read them.
        const inputs_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(inputs_vec);
        try mlx.check(mlx.mlx_vector_array_append_value(inputs_vec, q_gate));
        try mlx.check(mlx.mlx_vector_array_append_value(inputs_vec, k));
        try mlx.check(mlx.mlx_vector_array_append_value(inputs_vec, qw));
        try mlx.check(mlx.mlx_vector_array_append_value(inputs_vec, kw));
        try mlx.check(mlx.mlx_vector_array_append_value(inputs_vec, angles));
        try mlx.check(mlx.mlx_vector_array_append_value(inputs_vec, q_contig));
        try mlx.check(mlx.mlx_eval(inputs_vec));

        for ([_]mlx.mlx_stream{ gpu, mlx.engine.stream() }, 0..) |s, arm| {
            const before = mlx.engine.pipelinesMade().count;
            const pair = (try fusedQkNormRope256(s, q_gate, k, qw, kw, angles, eps_arr, hq, hk, seq, rd)) orelse return error.FusedDeclined;
            defer _ = mlx.mlx_array_free(pair[0]);
            defer _ = mlx.mlx_array_free(pair[1]);
            try mlx.check(mlx.mlx_array_eval(pair[0]));
            if (arm == 1) {
                if (made != null) try std.testing.expectEqual(before, mlx.engine.pipelinesMade().count);
                made = mlx.engine.pipelinesMade().count;
            }
            // Verify a contiguous [1, S, HQ, 256] input shares the exact same single pipeline and bytes.
            const unpacked_pair = (try fusedQkNormRope256(s, q_contig, k, qw, kw, angles, eps_arr, hq, hk, seq, rd)) orelse return error.FusedDeclined;
            defer _ = mlx.mlx_array_free(unpacked_pair[0]);
            defer _ = mlx.mlx_array_free(unpacked_pair[1]);
            try mlx.check(mlx.mlx_array_eval(unpacked_pair[0]));
            if (arm == 1) try std.testing.expectEqual(made.?, mlx.engine.pipelinesMade().count);
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pair[0], unpacked_pair[0], s));
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pair[1], unpacked_pair[1], s));
            inline for (.{ .{ q_view, qw, pair[0] }, .{ k, kw, pair[1] } }) |case| {
                var n = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(n);
                try mlx.check(mlx.mlx_fast_rms_norm(&n, case[0], case[1], eps, s));
                var t = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(t);
                try mlx.check(mlx.mlx_transpose_axes(&t, n, &perm, 4, s));
                var r = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(r);
                try mlx.check(mlx.mlx_fast_rope(&r, t, rd, false, base, 1.0, offset, no_freqs, s));
                try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(case[2], r, s));
            }
        }
    }
}

test "qsa indexer Q norm+rope fused: bit-identical to composed chain (HD=128 and HD=256) and zero late pipelines on Cooler" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const qsel = @import("qwen4_qsa_select.zig");
    var prng = std.Random.DefaultPrng.init(0x1D40_0128);
    const rnd = prng.random();
    const eps: f32 = 1e-6;
    const eps_arr = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_arr);
    const nh: c_int = 4;
    const base = mlx.mlx_optional_float{ .value = 10_000_000.0, .has_value = true };
    const no_freqs = mlx.mlx_array{ .ctx = null };
    const perm = [_]c_int{ 0, 2, 1, 3 };
    const strides3 = [_]c_int{ 1, 1, 1 };

    const mlx_before = mlx.engine.mlxCalls();

    for ([_]c_int{ 128, 256 }) |hd| {
        const qk_stride: c_int = (nh + 1) * hd; // [1, S, (nh+1)*hd] packed Q+K layout
        const qw = try attn256RandBf16(rnd, &[_]c_int{hd}, s);
        defer _ = mlx.mlx_array_free(qw);

        const rds: []const c_int = if (hd == 128) &.{ 32, 64, 128 } else &.{ 32, 64, 128, 256 };
        for (rds) |rd| {
            for ([_]c_int{ 1, 4, 16 }) |seq| {
                const qk = try attn256RandBf16(rnd, &[_]c_int{ 1, seq, qk_stride }, s);
                defer _ = mlx.mlx_array_free(qk);
                const offset: c_int = 4093;
                const angles = try ropeAngleRows(s, rd, base, no_freqs, offset, seq, std.testing.allocator, 1.0);
                defer _ = mlx.mlx_array_free(angles);

                const got = (try qsel.fusedIdxQNormRope(s, qk, qw, angles, eps_arr, nh, seq, hd, rd)) orelse return error.FusedIdxQDeclined;
                defer _ = mlx.mlx_array_free(got);

                // Composed reference: slice -> reshape -> rmsNorm -> transpose -> rope.
                var q_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_sl);
                try mlx.check(mlx.mlx_slice(&q_sl, qk, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, seq, nh * hd }, 3, &strides3, 3, s));
                var q4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q4);
                try mlx.check(mlx.mlx_reshape(&q4, q_sl, &[_]c_int{ 1, seq, nh, hd }, 4, s));
                var qn = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qn);
                try mlx.check(mlx.mlx_fast_rms_norm(&qn, q4, qw, eps, s));
                var qt = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qt);
                try mlx.check(mlx.mlx_transpose_axes(&qt, qn, &perm, 4, s));
                var ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ref);
                try mlx.check(mlx.mlx_fast_rope(&ref, qt, rd, false, base, 1.0, offset, no_freqs, s));

                try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, ref, s));
            }
        }

        // YaRN freqs + mscale parity (rotated slice scaled by mscale, pass-through tail untouched)
        // and non-zero byte-offset sliced `qk` row (as `qsaMaskBatched` passes for slot i > 0).
        const yarn_rds: []const c_int = if (hd == 128) &.{64} else &.{ 64, 256 };
        const stacked = try attn256RandBf16(rnd, &[_]c_int{ 3, 4, qk_stride }, s);
        defer _ = mlx.mlx_array_free(stacked);
        var qk_sliced = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qk_sliced);
        try mlx.check(mlx.mlx_slice(&qk_sliced, stacked, &[_]c_int{ 1, 0, 0 }, 3, &[_]c_int{ 2, 4, qk_stride }, 3, &strides3, 3, s));
        const no_base = mlx.mlx_optional_float{ .value = 0, .has_value = false };

        for (yarn_rds) |yrd| {
            const half_yrd: usize = @intCast(@divExact(yrd, 2));
            const freq_buf = try std.testing.allocator.alloc(f32, half_yrd);
            defer std.testing.allocator.free(freq_buf);
            for (freq_buf, 0..) |*f, i| f.* = std.math.pow(f32, 500000.0, @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(half_yrd)));
            const freqs = mlx.mlx_array_new_data(freq_buf.ptr, &[_]c_int{@intCast(half_yrd)}, 1, .float32);
            defer _ = mlx.mlx_array_free(freqs);

            for ([_]f32{ 2.0, 1.34657359 }) |mscale| {
                const angles = try ropeAngleRows(s, yrd, no_base, freqs, 8197, 4, std.testing.allocator, mscale);
                defer _ = mlx.mlx_array_free(angles);
                const got = (try qsel.fusedIdxQNormRope(s, qk_sliced, qw, angles, eps_arr, nh, 4, hd, yrd)) orelse return error.FusedIdxQDeclined;
                defer _ = mlx.mlx_array_free(got);

                var q_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_sl);
                try mlx.check(mlx.mlx_slice(&q_sl, qk_sliced, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 4, nh * hd }, 3, &strides3, 3, s));
                var q4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q4);
                try mlx.check(mlx.mlx_reshape(&q4, q_sl, &[_]c_int{ 1, 4, nh, hd }, 4, s));
                var qn = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qn);
                try mlx.check(mlx.mlx_fast_rms_norm(&qn, q4, qw, eps, s));
                var qt = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qt);
                try mlx.check(mlx.mlx_transpose_axes(&qt, qn, &perm, 4, s));
                var ref_unscaled = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ref_unscaled);
                try mlx.check(mlx.mlx_fast_rope(&ref_unscaled, qt, yrd, false, no_base, 1.0, 8197, freqs, s));
                const ms_buf = try std.testing.allocator.alloc(f32, @intCast(hd));
                defer std.testing.allocator.free(ms_buf);
                for (ms_buf, 0..) |*m, i| m.* = if (i < @as(usize, @intCast(yrd))) mscale else 1.0;
                const ms_f32 = mlx.mlx_array_new_data(ms_buf.ptr, &[_]c_int{hd}, 1, .float32);
                defer _ = mlx.mlx_array_free(ms_f32);
                var ref_f32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ref_f32);
                try mlx.check(mlx.mlx_astype(&ref_f32, ref_unscaled, .float32, s));
                var ref_scaled_f32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ref_scaled_f32);
                try mlx.check(mlx.mlx_multiply(&ref_scaled_f32, ref_f32, ms_f32, s));
                var ref = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ref);
                try mlx.check(mlx.mlx_astype(&ref, ref_scaled_f32, .bfloat16, s));

                const diff = try attn256MaxDiff(got, ref, s);
                if (mscale == 2.0) {
                    try std.testing.expectEqual(@as(f32, 0.0), diff);
                } else {
                    try std.testing.expect(diff <= 2e-2);
                }
            }
        }

        // Bad dtype / ndim / geometry inputs decline cleanly instead of throwing MetalCompile.
        const ang_f32 = try ropeAngleRows(s, 64, base, no_freqs, 0, 4, std.testing.allocator, 1.0);
        defer _ = mlx.mlx_array_free(ang_f32);
        var ang_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ang_bf);
        try mlx.check(mlx.mlx_astype(&ang_bf, ang_f32, .bfloat16, s));
        try std.testing.expect((try qsel.fusedIdxQNormRope(s, qk_sliced, qw, ang_bf, eps_arr, nh, 4, hd, 64)) == null);
        var eps_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eps_bf);
        try mlx.check(mlx.mlx_astype(&eps_bf, eps_arr, .bfloat16, s));
        try std.testing.expect((try qsel.fusedIdxQNormRope(s, qk_sliced, qw, ang_f32, eps_bf, nh, 4, hd, 64)) == null);
        const eps_1d = mlx.mlx_array_new_data(&[_]f32{eps}, &[_]c_int{1}, 1, .float32);
        defer _ = mlx.mlx_array_free(eps_1d);
        try std.testing.expect((try qsel.fusedIdxQNormRope(s, qk_sliced, qw, ang_f32, eps_1d, nh, 4, hd, 64)) == null);
        try std.testing.expect(!qsel.fusedIdxQNormRopeApplies(s, qk_sliced, qw, eps_arr, nh, 4, hd, 48));
        if (hd == 128) {
            try std.testing.expect(!qsel.fusedIdxQNormRopeApplies(s, qk_sliced, qw, eps_arr, nh, 4, 128, 256));
        }
        try std.testing.expect(!qsel.fusedIdxQNormRopeApplies(s, qk_sliced, qw, eps_arr, nh, 4, 64, 64));
    }
    try std.testing.expectEqual(mlx_before, mlx.engine.mlxCalls());

    // Seal after warming RD=64 for both HD=128 and HD=256 and confirm a new width compiles 0 late pipelines.
    const qw128 = try attn256RandBf16(rnd, &[_]c_int{128}, s);
    defer _ = mlx.mlx_array_free(qw128);
    const qw256 = try attn256RandBf16(rnd, &[_]c_int{256}, s);
    defer _ = mlx.mlx_array_free(qw256);
    const qk_late_128 = try attn256RandBf16(rnd, &[_]c_int{ 1, 9, (nh + 1) * 128 }, s);
    defer _ = mlx.mlx_array_free(qk_late_128);
    const qk_late_256 = try attn256RandBf16(rnd, &[_]c_int{ 1, 9, (nh + 1) * 256 }, s);
    defer _ = mlx.mlx_array_free(qk_late_256);
    const ang_late = try ropeAngleRows(s, 64, base, no_freqs, 1234, 9, std.testing.allocator, 1.35);
    defer _ = mlx.mlx_array_free(ang_late);
    inline for (.{ qw128, qw256, qk_late_128, qk_late_256, ang_late }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late_before = mlx.engine.latePipelines();
    const got_late_128 = (try qsel.fusedIdxQNormRope(s, qk_late_128, qw128, ang_late, eps_arr, nh, 9, 128, 64)) orelse return error.FusedIdxQDeclined;
    defer _ = mlx.mlx_array_free(got_late_128);
    try mlx.check(mlx.mlx_array_eval(got_late_128));
    const got_late_256 = (try qsel.fusedIdxQNormRope(s, qk_late_256, qw256, ang_late, eps_arr, nh, 9, 256, 64)) orelse return error.FusedIdxQDeclined;
    defer _ = mlx.mlx_array_free(got_late_256);
    try mlx.check(mlx.mlx_array_eval(got_late_256));
    try std.testing.expectEqual(late_before, mlx.engine.latePipelines());
}

test "qkAngleRowsFor keys cache slot on mscale" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var xfm: Trunk = undefined;
    xfm.allocator = std.testing.allocator;
    xfm.s = s;
    xfm.qk_angle_cache = .{ .{}, .{} };
    xfm.qk_angle_cache_owned = false;
    defer xfm.clearQkAngleCache();

    const base = mlx.mlx_optional_float{ .value = 10_000_000.0, .has_value = true };
    const no_freqs = mlx.mlx_array{ .ctx = null };
    const scaled = try xfm.qkAngleRowsFor(1, 64, base, no_freqs, 4093, 1, 1.35);
    defer scaled.deinit();
    var scaled_copy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled_copy);
    try mlx.check(mlx.mlx_copy(&scaled_copy, scaled.arr, s));
    try mlx.check(mlx.mlx_array_eval(scaled_copy));

    // Same (family, offset, rd, rows) with mscale=1.0 must NOT alias the cached 1.35 table.
    const unscaled = try xfm.qkAngleRowsFor(1, 64, base, no_freqs, 4093, 1, 1.0);
    defer unscaled.deinit();
    const ref_unscaled = try ropeAngleRows(s, 64, base, no_freqs, 4093, 1, std.testing.allocator, 1.0);
    defer _ = mlx.mlx_array_free(ref_unscaled);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(unscaled.arr, ref_unscaled, s));
    try std.testing.expect((try attn256MaxDiff(unscaled.arr, scaled_copy, s)) > 0.1);
}

test "issue #1053: qkAngleRowsFor stays transient inside unowned active arena without caching" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    var xfm: Trunk = undefined;
    xfm.allocator = std.testing.allocator;
    xfm.s = s;
    xfm.qk_angle_cache = .{ .{}, .{} };
    xfm.qk_angle_cache_owned = false;
    defer xfm.clearQkAngleCache();

    const base = mlx.mlx_optional_float{ .value = 10_000_000.0, .has_value = true };
    const no_freqs = mlx.mlx_array{ .ctx = null };
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            const angles = try xfm.qkAngleRowsFor(0, 64, base, no_freqs, 17, 4, 1.0);
            defer angles.deinit();
            try std.testing.expect(angles.owned);
            try std.testing.expect(xfm.qk_angle_cache[0].arr.ctx == null);
        }
        try core.endWide();
    }
}

test "qk norm rope fused: bit-identical to the composed chain (sliding, rd=128)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x40FE);
    const rnd = prng.random();

    const hq: c_int = 8;
    const hk: c_int = 2;
    const eps: f32 = 1.0e-6;
    const eps_arr = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_arr);
    const base = mlx.mlx_optional_float{ .value = 10000.0, .has_value = true };
    const no_freqs = mlx.mlx_array{ .ctx = null };

    for ([_]c_int{ 0, 977, 65533 }) |offset| {
        const q_shape = [_]c_int{ 1, 1, hq * 128 };
        const k_shape = [_]c_int{ 1, 1, hk * 128 };
        const w_shape = [_]c_int{128};
        const q = try attn256RandBf16(rnd, &q_shape, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &k_shape, s);
        defer _ = mlx.mlx_array_free(k);
        const qw = try attn256RandBf16(rnd, &w_shape, s);
        defer _ = mlx.mlx_array_free(qw);
        const kw = try attn256RandBf16(rnd, &w_shape, s);
        defer _ = mlx.mlx_array_free(kw);

        const angles = try ropeAngleRow(s, 128, base, no_freqs, offset, std.testing.allocator);
        defer _ = mlx.mlx_array_free(angles);
        const pair = (try fusedQkNormRope(s, q, k, qw, kw, angles, null, eps_arr, hq, hk, 128)) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(pair[0]);
        defer _ = mlx.mlx_array_free(pair[1]);

        const rq = try qkComposedRef(s, q, qw, null, hq, 128, base, no_freqs, offset, eps);
        defer _ = mlx.mlx_array_free(rq);
        const rk = try qkComposedRef(s, k, kw, null, hk, 128, base, no_freqs, offset, eps);
        defer _ = mlx.mlx_array_free(rk);

        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pair[0], rq, s));
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pair[1], rk, s));
    }
}

test "qk norm rope fused: bit-identical incl. YaRN freqs + mscale (rd=64)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x40FF);
    const rnd = prng.random();

    const hq: c_int = 48;
    const hk: c_int = 8;
    const eps: f32 = 1.0e-6;
    const eps_arr = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_arr);

    // YaRN-shaped freqs vector [rd/2] f32 and a YaRN mscale table:
    // the YaRN factor on the rotated 64, exactly 1.0 on the pass-through tail.
    var freq_buf: [32]f32 = undefined;
    for (&freq_buf, 0..) |*f, i| f.* = std.math.pow(f32, 500000.0, @as(f32, @floatFromInt(i)) / 32.0);
    const f_shape = [_]c_int{32};
    const freqs = mlx.mlx_array_new_data(&freq_buf, &f_shape, 1, .float32);
    defer _ = mlx.mlx_array_free(freqs);
    const no_base = mlx.mlx_optional_float{ .value = 0, .has_value = false };

    var ms_buf: [128]f32 = undefined;
    for (&ms_buf, 0..) |*m, i| m.* = if (i < 64) 1.3465735912322998 else 1.0;
    const ms_shape = [_]c_int{128};
    const ms_f32 = mlx.mlx_array_new_data(&ms_buf, &ms_shape, 1, .float32);
    defer _ = mlx.mlx_array_free(ms_f32);
    var ms_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ms_bf);
    try mlx.check(mlx.mlx_astype(&ms_bf, ms_f32, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(ms_bf));

    for ([_]c_int{ 0, 12345 }) |offset| {
        const q_shape = [_]c_int{ 1, 1, hq * 128 };
        const k_shape = [_]c_int{ 1, 1, hk * 128 };
        const w_shape = [_]c_int{128};
        const q = try attn256RandBf16(rnd, &q_shape, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &k_shape, s);
        defer _ = mlx.mlx_array_free(k);
        const qw = try attn256RandBf16(rnd, &w_shape, s);
        defer _ = mlx.mlx_array_free(qw);
        const kw = try attn256RandBf16(rnd, &w_shape, s);
        defer _ = mlx.mlx_array_free(kw);

        const angles = try ropeAngleRow(s, 64, no_base, freqs, offset, std.testing.allocator);
        defer _ = mlx.mlx_array_free(angles);
        const pair = (try fusedQkNormRope(s, q, k, qw, kw, angles, ms_bf, eps_arr, hq, hk, 64)) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(pair[0]);
        defer _ = mlx.mlx_array_free(pair[1]);

        const rq = try qkComposedRef(s, q, qw, ms_bf, hq, 64, no_base, freqs, offset, eps);
        defer _ = mlx.mlx_array_free(rq);
        const rk = try qkComposedRef(s, k, kw, ms_bf, hk, 64, no_base, freqs, offset, eps);
        defer _ = mlx.mlx_array_free(rk);

        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pair[0], rq, s));
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pair[1], rk, s));
    }
}

test "sdpaForceFusedFor: only shapes MLX has a fused kernel for (hd 256, > 8 rows, q <= k)" {
    try testing.expect(sdpaForceFusedFor(true, 16, 4096, 256));
    try testing.expect(sdpaForceFusedFor(true, 9, 9, 256));
    // <= 8 rows is the vector kernel; its q*gqa <= 32 wall makes force_fused THROW.
    try testing.expect(!sdpaForceFusedFor(true, 8, 4096, 256));
    // hd <= 128 already fuses on its own; hd 192/exotic dims are not ours to force.
    try testing.expect(!sdpaForceFusedFor(true, 16, 4096, 128));
    try testing.expect(!sdpaForceFusedFor(true, 16, 4096, 192));
    try testing.expect(!sdpaForceFusedFor(true, 16, 8, 256));
    try testing.expect(!sdpaForceFusedFor(false, 16, 4096, 256));
}

test "sdpa force_fused: hd-256 causal blocks the gate admits match the unforced call (plumbing + shape gate)" {
    // The shapes sdpaForceFusedFor admits (hd 256, > 8 rows, q <= k): the
    // forced kernel (steel on M1-M4, the NAX variant on M5) must agree with
    // the unforced dispatch (unfused at hd 256 on non-NAX) and never throw.
    // <= 8 rows is NOT covered on purpose: that is the vector kernel, and
    // force_fused on a gqa-8 block there throws (the gate's whole point).
    const s = mlx.engine.stream();
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    const cases = [_][3]c_int{ .{ 16, 4096, 8 }, .{ 9, 512, 8 }, .{ 64, 64, 2 } }; // q, k, gqa
    for (cases) |c| {
        const q_shape = [_]c_int{ 1, 2 * c[2], c[0], 256 };
        const k_shape = [_]c_int{ 1, 2, c[1], 256 };
        try std.testing.expect(sdpaForceFusedFor(true, c[0], c[1], 256));
        const q = try attn256RandBf16(rnd, &q_shape, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &k_shape, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &k_shape, s);
        defer _ = mlx.mlx_array_free(v);
        var plain = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(plain);
        var forced = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(forced);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&plain, q, k, v, 0.0625, "causal", none, .{ .ctx = null }, false, s));
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&forced, q, k, v, 0.0625, "causal", none, .{ .ctx = null }, true, s));
        const diff = try attn256MaxDiff(plain, forced, s);
        try std.testing.expect(diff < 5e-3);
    }
}

test "qwen4 MTP head KV stays dense under the engine-default trunk scheme unless opted in" {
    const t = std.testing;
    const saved = Trunk.mtp_head_kv_quant_override;
    defer Trunk.mtp_head_kv_quant_override = saved;
    Trunk.mtp_head_kv_quant_override = false;
    var xfm = testTrunk("qwen4_exp");
    xfm.config.num_hidden_layers = 4;
    xfm.config.head_dim = 64;
    xfm.allocator = t.allocator;
    var head: Qwen4Mtp = undefined;
    const head_cache = try KVCache.init(t.allocator, xfm.config.num_hidden_layers + 1);
    head.cache = head_cache;
    qwen4_state.of(&xfm).mtp = head;
    defer qwen4_state.of(&xfm).mtp.?.cache.deinit();
    try t.expectEqual(kv_quant.Scheme.off, qwen4_state.ofConst(&xfm).mtp.?.cache.config.scheme);
    const trunk = kv_quant.KVQuantConfig.engine_default;
    try t.expect(trunk.isQuant());
    try qwen4MtpApplyKvQuant(&xfm, trunk);
    try t.expectEqual(kv_quant.Scheme.off, qwen4_state.ofConst(&xfm).mtp.?.cache.config.scheme);
    Trunk.mtp_head_kv_quant_override = true;
    try qwen4MtpApplyKvQuant(&xfm, trunk);
    try t.expectEqual(trunk.scheme, qwen4_state.ofConst(&xfm).mtp.?.cache.config.scheme);
    try t.expectEqual(trunk.bits, qwen4_state.ofConst(&xfm).mtp.?.cache.config.bits);
}

test "head row coverage declines virtual widths before any stacked dispatch" {
    try testing.expect(mtpHeadRowsFit(&.{1}, 4));
    try testing.expect(mtpHeadRowsFit(&.{ 1, 1 }, 4));
    try testing.expect(mtpHeadRowsFit(&.{ 1, 1, 1, 1 }, 4));
    try testing.expect(mtpHeadRowsFit(&.{ 1, 1, 1, 1, 1 }, 4));
    try testing.expect(mtpHeadRowsFit(&.{ 1, 1, 1, 1, 1, 1, 1, 1 }, 4));
    try testing.expect(mtpHeadRowsFit(&.{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }, 4));
    try testing.expect(!mtpHeadRowsFit(&.{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }, 4));
    try testing.expect(!mtpHeadRowsFit(&.{ 2, 3 }, 4));
    try testing.expect(!mtpHeadRowsFit(&.{ 2, 2 }, 4));
    try testing.expect(!mtpHeadRowsFit(&.{}, 4));
    try testing.expect(!mtpHeadRowsFit(&.{1}, 0));
}

test "verify MoE rows preserve every value with fewer graph operations" {
    const path = std.c.getenv("MTP_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const stream = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_parse.parseConfig(io, allocator, std.mem.span(path));
    defer if (config.ngram_table_path) |name| allocator.free(name);
    var weights = try model_weights.loadWeights(io, allocator, std.mem.span(path));
    defer weights.deinit();
    model_weights.resolveWeightPrefix(&config, &weights);
    var xfm = try Trunk.init(io, allocator, config, &weights);
    defer xfm.deinit();
    try testing.expect(qwen4_state.ofConst(&xfm).model != null);
    xfm.compileMoeRouting();
    var prng = std.Random.DefaultPrng.init(924);
    for ([_]usize{ 0, config.num_hidden_layers / 2, config.num_hidden_layers - 1 }) |layer| {
        const mw = &xfm.moe_layers.?[layer].mlp.moe;
        for ([_]usize{ 2, 4 }) |n| for ([_][4]c_int{ .{ 2, 2, 2, 2 }, .{ 5, 5, 5, 5 }, .{ 5, 3, 2, 4 } }) |lengths| {
            var inputs: [4]mlx.mlx_array = undefined;
            defer for (inputs[0..n]) |input| {
                _ = mlx.mlx_array_free(input);
            };
            for (0..n) |row| {
                inputs[row] = try attn256RandBf16(prng.random(), &.{ 1, lengths[row], @intCast(config.hidden_size) }, stream);
                const warm = try xfm.moeMLP(inputs[row], mw);
                try mlx.check(mlx.mlx_array_eval(warm));
                _ = mlx.mlx_array_free(warm);
            }
            var solo: [4]mlx.mlx_array = undefined;
            defer for (solo[0..n]) |value| {
                _ = mlx.mlx_array_free(value);
            };
            const start_solo = mlx.op_count.load(.monotonic);
            for (0..n) |row| solo[row] = try xfm.moeMLP(inputs[row], mw);
            const solo_ops = mlx.op_count.load(.monotonic) - start_solo;
            const shared_before = trunk_mod.mtp_verify_shared_rows_calls;
            const start_group = mlx.op_count.load(.monotonic);
            const group = try xfm.moeVerifyRows(inputs[0..n], mw);
            const group_ops = mlx.op_count.load(.monotonic) - start_group;
            try testing.expectEqual(shared_before + 1, trunk_mod.mtp_verify_shared_rows_calls);
            defer {
                for (group) |value| _ = mlx.mlx_array_free(value);
                allocator.free(group);
            }
            for (0..n) |row| try expectRowsByteEqual(allocator, stream, solo[row], group[row], "verify MoE rows");
            errdefer std.debug.print("[verify-moe] layer={d} N={d} widths={any} ops solo={d} grouped={d}\n", .{ layer, n, lengths[0..n], solo_ops, group_ops });
            if (group_ops >= solo_ops) {
                const reused_start = mlx.op_count.load(.monotonic);
                const reused = try xfm.moeVerifyRows(inputs[0..n], mw);
                const reused_ops = mlx.op_count.load(.monotonic) - reused_start;
                for (reused) |value| _ = mlx.mlx_array_free(value);
                allocator.free(reused);
                std.debug.print("[verify-moe] reused configurations: grouped={d} solo={d}\n", .{ reused_ops, solo_ops });
            }
            try testing.expect(group_ops < solo_ops);
        };
    }
}

test "qwen4 MTP adopt rejects a negative origin before mutating nonempty state" {
    const allocator = testing.allocator;
    var source = try KVCache.init(allocator, 1);
    defer source.deinit();
    var snapshot = try source.snapshot();
    defer snapshot.deinit();
    snapshot.step = 1;

    const pooled_data = [_]f32{0};
    const pooled = mlx.mlx_array_new_data(&pooled_data, &.{ 1, 1, 1 }, 3, .float32);
    var aux = SSMCacheEntrySnapshot{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = false,
        .qsa_pooled = pooled,
        .qsa_rows = 1,
    };
    defer ssmSnapshotDeinit(&aux);

    var xfm = testTrunk("qwen4_exp");
    xfm.allocator = allocator;
    xfm.s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(xfm.s);
    const head_cache = try KVCache.init(allocator, 1);
    var head: Qwen4Mtp = undefined;
    head.cache = head_cache;
    head.entry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
    head.seq_offset = 0;
    head.pos_base = 7;
    head.qsa_marks = .{};
    qwen4_state.of(&xfm).mtp = head;
    defer {
        const live = &qwen4_state.of(&xfm).mtp.?;
        live.cache.deinit();
        _ = mlx.mlx_array_free(live.entry.conv_state);
        _ = mlx.mlx_array_free(live.entry.ssm_state);
        ssmFreeQsaState(&live.entry);
        live.qsa_marks.deinit();
    }

    try testing.expectError(error.MtpHeadInvalidOrigin, qwen4MtpAdopt(&xfm, &snapshot, &aux, &.{}, -1, 1));
    try testing.expectEqual(@as(usize, 0), qwen4_state.ofConst(&xfm).mtp.?.cache.step);
    try testing.expectEqual(@as(usize, 0), qwen4_state.ofConst(&xfm).mtp.?.seq_offset);
    try testing.expectEqual(@as(c_int, 7), qwen4_state.ofConst(&xfm).mtp.?.pos_base);
    try qwen4MtpAdopt(&xfm, &snapshot, &aux, &.{}, 8, 1);
    try testing.expectEqual(@as(usize, 1), qwen4_state.ofConst(&xfm).mtp.?.cache.step);
    try testing.expectEqual(@as(usize, 1), qwen4_state.ofConst(&xfm).mtp.?.seq_offset);
    try testing.expectEqual(@as(c_int, 8), qwen4_state.ofConst(&xfm).mtp.?.pos_base);
}

test "single-stream verify feature selection excludes prefill and ordinary decoding" {
    var xfm = testTrunk("qwen4_exp");
    var qwen4: qwen4_mod.Qwen4State = undefined;
    const old_features = trunk_mod.single_verify_test_features;
    defer trunk_mod.single_verify_test_features = old_features;
    trunk_mod.single_verify_test_features = @splat(true);
    inline for (.{ SingleVerifyFeature.routing, SingleVerifyFeature.down_reduce, SingleVerifyFeature.hc_graph }) |feature| {
        for ([_]bool{ false, true }) |is_qwen4| {
            qwen4_state.of(&xfm).model = if (is_qwen4) &qwen4 else null;
            for ([_]bool{ false, true }) |capture| {
                xfm.spec_capture_ssm = capture;
                for ([_]c_int{ 1, 2, 4 }) |batch| {
                    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 4096 }) |width| {
                        try testing.expectEqual(is_qwen4 and capture and batch == 1 and width >= 2 and width <= 9, xfm.verifyFeatureEnabled(feature, false, batch, width));
                        try testing.expectEqual(is_qwen4, xfm.verifyFeatureEnabled(feature, true, batch, width));
                    }
                }
            }
        }
        qwen4_state.of(&xfm).model = &qwen4;
        xfm.spec_capture_ssm = true;
        trunk_mod.single_verify_test_features[@backingInt(feature)] = false;
        try testing.expect(!xfm.verifyFeatureEnabled(feature, false, 1, 5));
        try testing.expect(xfm.verifyFeatureEnabled(feature, true, 1, 5));
        trunk_mod.single_verify_test_features[@backingInt(feature)] = true;
    }
}

/// A random `[rows, cols]` bf16 weight stored as a 4-bit affine triple, kept by the rig.
fn ladderAffine(rig: *Qwen4LadderRig, r: std.Random, rows: c_int, cols: c_int) ![3]mlx.mlx_array {
    const s = rig.fx.xfm().s;
    const dense = try rig.weight(r, &.{ rows, cols });
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, dense, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", .{ .ctx = null }, s));
    var q: [3]mlx.mlx_array = undefined;
    for (&q, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, parts, i));
        rig.keep(a.*);
    }
    return q;
}

test "qwen4 forward: the layer dispatch resolves an affine projection once, in the weights it stores" {
    try mlx.requireGpu();
    qwen4_common.qwen4_standin_override = .{ .gdn = true, .mlp = true, .hc = true };
    defer qwen4_common.qwen4_standin_override = null;
    var rig: Qwen4LadderRig = undefined;
    try rig.init();
    defer rig.deinit();
    const x = rig.fx.xfm();
    x.config.num_attention_heads = 2;
    x.config.num_key_value_heads = 1;
    x.config.head_dim = 128;
    x.config.query_pre_attn_scalar = 128;
    x.config.partial_rotary_factor = 0.25;
    x.config.attn_output_gate = true;
    x.config.rms_norm_eps = 1e-6;
    x.config.quant_bits = 4;
    x.config.quant_group_size = 64;
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const r = prng.random();
    const dims = [4][2]c_int{ .{ 512, 128 }, .{ 128, 128 }, .{ 128, 128 }, .{ 128, 256 } };
    var t: [4][3]mlx.mlx_array = undefined;
    for (&t, dims) |*triple, d| triple.* = try ladderAffine(&rig, r, d[0], d[1]);
    var fa = std.mem.zeroInit(FullAttnWeights, .{
        .q_w = t[0][0],
        .q_s = t[0][1],
        .q_b = t[0][2],
        .k_w = t[1][0],
        .k_s = t[1][1],
        .k_b = t[1][2],
        .v_w = t[2][0],
        .v_s = t[2][1],
        .v_b = t[2][2],
        .o_w = t[3][0],
        .o_s = t[3][1],
        .o_b = t[3][2],
        .q_norm = try rig.weight(r, &.{128}),
        .k_norm = try rig.weight(r, &.{128}),
    });
    try bindLinears(&fa, &x.config);
    for (x.moe_layers.?) |*lw| lw.attn = .{ .full = fa };

    var sl = try Qwen4TestSlot.init(testing.allocator, Qwen4LadderRig.LAYERS);
    defer sl.deinit(testing.allocator);
    // A prefill chunk, then a decode tick: both reach the dispatch.
    try rig.prefill(sl, &.{ 5, 17, 42, 9 });
    sl.off += 4;
    try rig.prefill(sl, &.{13});
    for (x.moe_layers.?) |lw| {
        const bound = lw.attn.full;
        inline for (.{ "q", "k", "v", "o" }) |name| try testing.expect(@field(bound, name).affine.solved.bits != 0);
    }
}

test "qwen4 decode ladder: stride resolution keeps an explicit off and leaves other arches off" {
    try testing.expectEqual(@as(u32, 4), qwen4DecodeLadderStride(null));
    try testing.expectEqual(@as(u32, 0), qwen4DecodeLadderStride("0"));
    try testing.expectEqual(@as(u32, 0), qwen4DecodeLadderStride("off"));
    try testing.expectEqual(@as(u32, 0), qwen4DecodeLadderStride(""));
    try testing.expectEqual(@as(u32, 2), qwen4DecodeLadderStride("2"));
    try testing.expectEqual(@as(u32, 8), qwen4DecodeLadderStride("auto"));
    try testing.expectEqual(@as(u32, 0), Trunk.decodeAsyncLadderStride(null));
}

test "qwen4 decode ladder: serial decode keeps the default off; an explicit stride fills host ids first, skips lazy ones" {
    try mlx.requireGpu();
    qwen4_common.qwen4_standin_override = .{ .gdn = true, .attn = true, .mlp = true, .hc = true };
    defer qwen4_common.qwen4_standin_override = null;
    var rig: Qwen4LadderRig = undefined;
    try rig.init();
    defer rig.deinit();
    const s = rig.fx.xfm().s;
    const strides = [_]u32{ 1, 4 };

    var off = Qwen4LadderRig.Slot.init();
    defer off.deinit();
    var on: [strides.len]Qwen4LadderRig.Slot = .{ Qwen4LadderRig.Slot.init(), Qwen4LadderRig.Slot.init() };
    defer for (&on) |*sl| sl.deinit();
    var lazy = Qwen4LadderRig.Slot.init();
    defer lazy.deinit();
    const zero = mlx.mlx_array_new_int(0);
    defer _ = mlx.mlx_array_free(zero);
    for ([_]u32{ 11, 42, 7 }) |tok| {
        const ids = try ladderPleIds(&[_]u32{tok}, 1);
        defer _ = mlx.mlx_array_free(ids);
        // The batched default does not reach a serial forward.
        moe_gqmv.decode_ladder_engaged = false;
        const want = try rig.step(&off, ids, 0);
        defer testing.allocator.free(want.logits);
        try testing.expect(want.pending);
        try testing.expect(!moe_gqmv.decode_ladder_engaged);

        // Host-readable ids: the guard fills the leaf mid-build and the ladder fires.
        for (strides, &on) |stride, *sl| {
            moe_gqmv.decode_ladder_engaged = false;
            const got = try rig.step(sl, ids, stride);
            defer testing.allocator.free(got.logits);
            try expectLogitBitsEqual(want.logits, got.logits);
            try testing.expect(!got.pending);
            try testing.expect(moe_gqmv.decode_ladder_engaged);
        }

        // Ids still a lazy sample (pipelined decode): the ladder stands down instead of syncing on them.
        var lazy_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lazy_ids);
        try mlx.check(mlx.mlx_add(&lazy_ids, ids, zero, s));
        moe_gqmv.decode_ladder_engaged = false;
        const got = try rig.step(&lazy, lazy_ids, 1);
        defer testing.allocator.free(got.logits);
        try expectLogitBitsEqual(want.logits, got.logits);
        try testing.expect(got.pending);
        try testing.expect(!moe_gqmv.decode_ladder_engaged);
    }
}

test "qwen4 decode ladder: batched N=2 decode fills the PLE leaf first, logits and per-slot history bit-identical to off" {
    try mlx.requireGpu();
    qwen4_common.qwen4_standin_override = .{ .gdn = true, .attn = true, .mlp = true, .hc = true };
    defer qwen4_common.qwen4_standin_override = null;
    var rig: Qwen4LadderRig = undefined;
    try rig.init();
    defer rig.deinit();
    const alloc = testing.allocator;
    // Arms: off, on at stride 1, on at the shipped stride, and an unfilled leaf.
    const strides = [_]u32{ 0, 1, qwen4DecodeLadderStride(null) };
    const prompts = [2][]const i32{ &.{ 5, 17, 42, 9 }, &.{ 11, 4, 19 } };
    var slots: [strides.len + 1][2]*Qwen4TestSlot = undefined;
    var made: usize = 0;
    defer for (0..made) |k| slots[k / 2][k % 2].deinit(alloc);
    for (&slots) |*arm| for (arm, prompts) |*sl, p| {
        sl.* = try Qwen4TestSlot.init(alloc, Qwen4LadderRig.LAYERS);
        made += 1;
        try rig.prefill(sl.*, p);
    };

    const steps = [_][2]i32{ .{ 13, 6 }, .{ 27, 3 }, .{ 40, 12 } };
    for (steps, 0..) |ids, k| {
        const want = try rig.batchedStep(&slots[0], &ids, strides[0], true);
        defer alloc.free(want.logits);
        try testing.expect(want.pending);
        if (k == 0) {
            // The harness has teeth: a leaf left unfilled changes the logits.
            const zeroed = try rig.batchedStep(&slots[strides.len], &ids, strides[0], false);
            defer alloc.free(zeroed.logits);
            try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(want.logits), std.mem.sliceAsBytes(zeroed.logits)));
        }
        for (strides[1..], slots[1..strides.len]) |stride, *arm| {
            moe_gqmv.decode_ladder_engaged = false;
            const got = try rig.batchedStep(arm, &ids, stride, true);
            defer alloc.free(got.logits);
            try expectLogitBitsEqual(want.logits, got.logits);
            try testing.expect(!got.pending);
            try testing.expect(moe_gqmv.decode_ladder_engaged);
            for (slots[0], arm.*) |a, b| {
                for (a.entries, b.entries) |*ea, *eb| {
                    try expectLadderPleHistoryEqual(ea, eb);
                    if (ea.aux_state.ctx != null or eb.aux_state.ctx != null) {
                        try testing.expect(ea.aux_state.ctx != null and eb.aux_state.ctx != null);
                        try qkvExpectBitsEqual(rig.fx.xfm().s, ea.aux_state, eb.aux_state);
                    }
                }
            }
        }
    }
}

test "qwen4 attention profiler: off and narrow widths stay idle, reset clears forward totals" {
    const saved_on = Qwen4AttnProf.on;
    defer Qwen4AttnProf.on = saved_on;
    defer Qwen4AttnProf.reset();
    Qwen4AttnProf.reset();
    Qwen4AttnProf.on = false;
    try std.testing.expect(!Qwen4AttnProf.begin(.{ .ctx = null }, 8192));
    Qwen4AttnProf.on = true;
    for ([_]c_int{ 1, 2, 15, 16 }) |width| {
        try std.testing.expect(!Qwen4AttnProf.begin(.{ .ctx = null }, width));
    }
    try std.testing.expectEqual(@as(u32, 0), Qwen4AttnProf.layers);
    try std.testing.expect(Qwen4AttnProf.begin(.{ .ctx = null }, 17));
    try std.testing.expect(Qwen4AttnProf.active);
    try std.testing.expectEqual(@as(u32, 1), Qwen4AttnProf.layers);
    Qwen4AttnProf.ns = .{ 1, 2, 3, 4 };
    Qwen4AttnProf.reset();
    try std.testing.expect(!Qwen4AttnProf.active);
    try std.testing.expectEqual(@as(u32, 0), Qwen4AttnProf.layers);
    try std.testing.expectEqual([_]u64{ 0, 0, 0, 0 }, Qwen4AttnProf.ns);
}

test "streamed deferred verification crosses only GDN MoE layers without PLE" {
    var layer: MoeLayerWeights = undefined;
    layer.attn = .{ .linear = std.mem.zeroInit(LinearAttnWeights, .{}) };
    layer.mlp = .{ .moe = std.mem.zeroInit(MoeMlpWeights, .{}) };
    layer.ple = null;
    try testing.expect(streamedSuccessorSafe(&layer));
    layer.ple = std.mem.zeroInit(PleWeights, .{});
    try testing.expect(!streamedSuccessorSafe(&layer));
    layer.ple = null;
    layer.attn = .{ .full = std.mem.zeroInit(FullAttnWeights, .{}) };
    try testing.expect(!streamedSuccessorSafe(&layer));
    layer.attn = .{ .linear = std.mem.zeroInit(LinearAttnWeights, .{}) };
    layer.mlp = .{ .dense = std.mem.zeroInit(DenseMlpWeights, .{}) };
    try testing.expect(!streamedSuccessorSafe(&layer));
}

test "streamed deferred verification preserves outputs states and accounting on hits misses and workspace" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pack = try expert_stream_fixtures.writeTinyQuantCheckpoint(a, tmp.dir, 32, 4, 64, 64, 32, .{ 4, 4, 4 });
    defer pack.deinit();
    try streamDeferredCheckpoint(tmp.dir, &pack);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(testing.io, &path_buf);
    const path = path_buf[0..path_len];
    var rig: StreamDeferredRig = .{ .fx = undefined, .layers = undefined };
    try rig.init(&pack);
    defer rig.deinit();
    const x = rig.fx.xfm();
    const geom = expert_plan.Geometry{ .layers = 4, .experts = 4, .hidden = 64, .intermediate = 64 };
    const per = try expert_plan.expertBytesFor(a, path, geom, .quantized_split);
    const old_sync = qwen4_common.expert_defer_sync_env;
    defer qwen4_common.expert_defer_sync_env = old_sync;
    const warm = [_]u16{ 0, 1, 2, 3 };
    for ([_]u16{ 4, 2, 1 }) |slots| {
        var baseline = try expert_stream_mod.Engine.initWithOptions(a, path, geom, per * 4 * slots, x.s, .{ .layout = .quantized_split, .bounce_size = 1 << 20 });
        defer baseline.deinit();
        var candidate = try expert_stream_mod.Engine.initWithOptions(a, path, geom, per * 4 * slots, x.s, .{ .layout = .quantized_split, .bounce_size = 1 << 20 });
        defer candidate.deinit();
        if (slots == 4) for (0..4) |layer| {
            var b = try baseline.prepareHost(@intCast(layer), &warm);
            b.deinit();
            var c = try candidate.prepareHost(@intCast(layer), &warm);
            c.deinit();
        };
        const bs = try Qwen4TestSlot.init(a, 4);
        defer bs.deinit(a);
        const cs = try Qwen4TestSlot.init(a, 4);
        defer cs.deinit(a);
        const verified = qwen4_moe.expert_deferred_layers;
        const rolled_back = qwen4_moe.expert_deferred_rollbacks;
        for ([_]i32{ 1, 2, 3, 6, 9, 12, 4, 1 }) |token| {
            x.expert_stream = &baseline;
            qwen4_common.expert_defer_sync_env = true;
            const expected = try bs.forward(x, &.{token});
            defer _ = mlx.mlx_array_free(expected);
            const ev = try qwen4ReadF32(a, expected, x.s);
            defer a.free(ev);
            x.expert_stream = &candidate;
            qwen4_common.expert_defer_sync_env = false;
            const got = try cs.forward(x, &.{token});
            defer _ = mlx.mlx_array_free(got);
            const gv = try qwen4ReadF32(a, got, x.s);
            defer a.free(gv);
            try testing.expectEqualSlices(f32, ev, gv);
            try expectSlotStateEqual(a, x.s, bs, cs, 0);
            try testing.expectEqual(baseline.fill_experts_total, candidate.fill_experts_total);
            try testing.expectEqual(baseline.breakdown().hits, candidate.breakdown().hits);
            try testing.expectEqual(baseline.breakdown().union_members, candidate.breakdown().union_members);
        }
        try testing.expect(qwen4_moe.expert_deferred_layers > verified);
        if (slots == 4) try testing.expectEqual(rolled_back, qwen4_moe.expert_deferred_rollbacks);
        if (slots == 1) try testing.expect(qwen4_moe.expert_deferred_rollbacks > rolled_back);
        x.expert_stream = null;
    }
}

test "streamed rollback owns HC handle after injected MLX failure" {
    const current_data = [_]f32{3};
    const saved_data = [_]f32{7};
    var h = mlx.mlx_array_new_data(&current_data, &[_]c_int{1}, 1, .float32);
    var saved = mlx.mlx_array_new_data(&saved_data, &[_]c_int{1}, 1, .float32);
    const saved_ctx = saved.ctx;
    // Check ownership before reading h; the source owns cleanup until
    // transfer succeeds, including an injected reference failure.
    defer if (saved.ctx != null) {
        _ = mlx.mlx_array_free(saved);
    } else {
        _ = mlx.mlx_array_free(h);
    };
    const Rollback = struct {
        fn run(dst: *mlx.mlx_array, src: *mlx.mlx_array) !void {
            restoreStreamH(dst, src);
            try mlx.check(mlx.mlx_array_eval(dst.*));
        }
    };
    mlx.fault.arm(1);
    const result = Rollback.run(&h, &saved);
    const fired = mlx.fault.didFire();
    mlx.fault.disarm();
    try expectError(error.MlxError, result);
    try testing.expect(fired);
    try testing.expectEqual(saved_ctx, h.ctx);
    try testing.expect(saved.ctx == null);
    try mlx.check(mlx.mlx_array_eval(h));
    try testing.expectEqual(@as(f32, 7), mlx.mlx_array_data_float32(h).?[0]);
}

test "qsa indexer scalar rope applies yarn mscale to first rope_dims only" {
    // The QSA indexer is 128-wide with 64 rotary dims. mlx_fast_rope scale
    // stays 1.0 (never the mscale); yarnScaleRotated then scales the rotated
    // slice only. NOT applyMrope — that path already carries mscale via
    // fillCosSin. A 256-wide yarnScaleQK table would silently scale the
    // pass-through tail (or crash on a shape mismatch).
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var t: Trunk = undefined;
    t.s = s;
    t.config = .{};
    t.config.yarn_attention_factor = 2.0;
    t.config.rope_yarn = true;
    t.config.rope_theta = 10_000_000.0;

    var data: [128]f32 = undefined;
    for (&data, 0..) |*d, i| d.* = @floatFromInt(i + 1);
    const shape = [_]c_int{ 1, 1, 1, 128 };
    const x = mlx.mlx_array_new_data(&data, &shape, 4, .float32);
    defer _ = mlx.mlx_array_free(x);

    var roped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(roped);
    try mlx.check(mlx.mlx_fast_rope(&roped, x, 64, false, mlx.mlx_optional_float{
        .value = t.config.rope_theta,
        .has_value = true,
    }, 1.0, 0, .{ .ctx = null }, s));

    var unscaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unscaled);
    try mlx.check(mlx.mlx_array_set(&unscaled, roped));

    try yarnScaleRotated(&t, &roped, 64);

    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    var b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_astype(&a, roped, .float32, s));
    try mlx.check(mlx.mlx_astype(&b, unscaled, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a));
    try mlx.check(mlx.mlx_array_eval(b));
    const av = mlx.mlx_array_data_float32(a).?;
    const bv = mlx.mlx_array_data_float32(b).?;
    for (0..64) |i| try testing.expectEqual(bv[i] * 2.0, av[i]);
    for (64..128) |i| try testing.expectEqual(bv[i], av[i]);
}

test "qwen4MtpResetOwned: a non-MTP request leaves the head untouched" {
    var xfm: Trunk = undefined;
    xfm.s = mlx.gpuStream();
    xfm.allocator = testing.allocator;
    xfm.arch_state = .{};
    const head_cache = try KVCache.init(testing.allocator, 1);
    var head: Qwen4Mtp = undefined;
    head.cache = head_cache;
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    head.qsa_marks = .{};
    head.seq_offset = 7;
    head.pos_base = 3;
    qwen4_state.of(&xfm).mtp = head;
    const m = &qwen4_state.of(&xfm).mtp.?;
    defer {
        ssmFreeQsaState(&m.entry);
        m.qsa_marks.deinit();
        m.cache.deinit();
    }
    qwen4MtpResetOwned(&xfm, false);
    try testing.expectEqual(@as(usize, 7), m.seq_offset);
    try testing.expectEqual(@as(i32, 3), m.pos_base);
}

test "qwen4MtpResetOwned: leaves a sibling active mtp_owner untouched during concurrent QSA-gap retry" {
    var xfm: Trunk = undefined;
    xfm.s = mlx.gpuStream();
    xfm.allocator = testing.allocator;
    xfm.config = .{ .num_hidden_layers = 0 };
    xfm.arch_state = .{};
    const head_cache = try KVCache.init(testing.allocator, 1);
    var head: Qwen4Mtp = undefined;
    head.cache = head_cache;
    head.entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    head.qsa_marks = .{};
    head.seq_offset = 0;
    head.pos_base = -1;
    qwen4_state.of(&xfm).mtp = head;
    const m = &qwen4_state.of(&xfm).mtp.?;
    defer {
        ssmFreeQsaState(&m.entry);
        m.qsa_marks.deinit();
        m.cache.deinit();
    }

    var sibling: Qwen4MtpState = .{
        .cache = try KVCache.init(testing.allocator, 1),
        .entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true },
        .seq_offset = 19,
        .pos_base = 5,
    };
    defer {
        qwen4MtpRelease(&xfm, &sibling);
        sibling.deinit();
    }

    // Sibling slot currently owns the shared MTP module (interleaved decode/prefill).
    qwen4MtpActivate(&xfm, &sibling);
    try testing.expectEqual(@as(usize, 19), m.seq_offset);
    try testing.expectEqual(@as(c_int, 5), m.pos_base);

    // Retrying slot with enable_mtp=true must NOT wipe sibling's live MTP state!
    qwen4MtpResetOwned(&xfm, true);
    try testing.expectEqual(@intFromPtr(&sibling), @intFromPtr(qwen4_state.ofConst(&xfm).mtp_owner.?));
    try testing.expectEqual(@as(usize, 19), m.seq_offset);
    try testing.expectEqual(@as(c_int, 5), m.pos_base);

    // Once unowned, qwen4MtpResetOwned still clears module-resident leftover state.
    qwen4MtpRelease(&xfm, &sibling);
    try testing.expectEqual(@as(usize, 19), sibling.seq_offset);
    try testing.expectEqual(@as(c_int, 5), sibling.pos_base);
    m.seq_offset = 9;
    m.pos_base = 2;
    qwen4MtpResetOwned(&xfm, true);
    try testing.expectEqual(@as(usize, 0), m.seq_offset);
    try testing.expectEqual(@as(c_int, -1), m.pos_base);
}

test "batched rows refuse a trunk that holds no Flash-Next state" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.moe_layers = &.{};
    xfm.fwd_gen = 0;
    var ctx: ForwardCtx = undefined;
    const ctxs = [_]*ForwardCtx{&ctx};
    try expectError(error.BatchedRowsNeedQwen4State, forwardMoeBatchedRows(&xfm, .{ .ctx = null }, &ctxs, &.{0}, false, null, null));
}

test "batched GDN decode and rows refuse an active loop" {
    var q4_state: qwen4_mod.Qwen4State = undefined;
    var lp: @import("qwen4_loop_rt.zig").LoopRuntime = undefined;
    lp.depth = 2;
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    qwen4_state.of(&xfm).model = &q4_state;
    qwen4_state.of(&xfm).loop = &lp;
    xfm.moe_layers = &.{};
    var ctx: ForwardCtx = undefined;
    const ctxs = [_]*ForwardCtx{&ctx};
    try expectError(error.BatchedGdnUnsupportedWithLoop, qwen4_forward.forwardMoeBatchedDecode(&xfm, &.{1}, &ctxs, &.{0}, null));
    try expectError(error.BatchedGdnUnsupportedWithLoop, forwardMoeBatchedRows(&xfm, .{ .ctx = null }, &ctxs, &.{0}, false, null, null));
}

test "qwen4AttnProjected: shares INT8 activation across Q/K/V/idx_qk and gates on batch * seq_len >= MIN_M" {
    try mlx.requireGpu();
    const affine_int8 = @import("../affine_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    const saved_override = affine_int8.shared().override;
    affine_int8.shared().override = true;
    defer affine_int8.shared().override = saved_override;

    var rig: Qwen4LadderRig = undefined;
    try rig.init();
    defer rig.deinit();
    const xfm = rig.fx.xfm();
    xfm.config.num_attention_heads = 2;
    xfm.config.num_key_value_heads = 1;
    xfm.config.head_dim = 128;
    xfm.config.query_pre_attn_scalar = 128;
    xfm.config.partial_rotary_factor = 0.25;
    xfm.config.attn_output_gate = true;
    xfm.config.rms_norm_eps = 1e-6;
    xfm.config.quant_bits = 4;
    xfm.config.quant_group_size = 64;
    xfm.config.quant_mode = .affine;
    xfm.config.indexer_n_heads = 2;
    xfm.config.indexer_head_dim = 128;
    xfm.config.indexer_budget = 64;
    xfm.config.indexer_compress_ratio = 4;

    var prng = std.Random.DefaultPrng.init(0x94A1);
    const r = prng.random();
    const q_t = try ladderAffine(&rig, r, 512, 128);
    const k_t = try ladderAffine(&rig, r, 128, 128);
    const v_t = try ladderAffine(&rig, r, 128, 128);
    const o_t = try ladderAffine(&rig, r, 128, 256);
    const idx_t = try ladderAffine(&rig, r, 384, 128); // (n_idx + 1) * idx_hd = 3 * 128
    var fa = std.mem.zeroInit(FullAttnWeights, .{
        .q_w = q_t[0],
        .q_s = q_t[1],
        .q_b = q_t[2],
        .k_w = k_t[0],
        .k_s = k_t[1],
        .k_b = k_t[2],
        .v_w = v_t[0],
        .v_s = v_t[1],
        .v_b = v_t[2],
        .o_w = o_t[0],
        .o_s = o_t[1],
        .o_b = o_t[2],
        .idx_qk_w = idx_t[0],
        .idx_qk_s = idx_t[1],
        .idx_qk_b = idx_t[2],
        .q_norm = try rig.weight(r, &.{128}),
        .k_norm = try rig.weight(r, &.{128}),
        .idx_q_norm = try rig.weight(r, &.{128}),
        .idx_k_norm = try rig.weight(r, &.{128}),
    });
    try bindLinears(&fa, &xfm.config);

    // 1. batch=1, seq_len=256 with QSA active: q, k, v, idx_qk share ONE INT8 activation quantization (4 GEMMs, 1 quant call).
    {
        var kv = try KVCache.init(testing.allocator, 1);
        defer kv.deinit();
        kv.bound(test_request_end);
        var seq_off: usize = 0;
        var ctx: ForwardCtx = .{ .cache = &kv, .moe_seq_offset = &seq_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = test_request_end }) };
        defer ssmFreeQsaState(&entry);
        const x_in = try rig.weight(r, &.{ 1, @intCast(affine_int8.MIN_M), 128 });
        const eng_before = affine_int8.shared().engaged;
        const q_before = affine_int8.shared().quant_calls;
        const out = try qwen4AttnProjected(xfm, &ctx, x_in, &fa, &entry, 0, 0, 0, 1, @intCast(affine_int8.MIN_M), true, null, false);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        try testing.expectEqual(eng_before + 4, affine_int8.shared().engaged);
        try testing.expectEqual(q_before + 1, affine_int8.shared().quant_calls);
    }

    // 2. batch=2, seq_len=128 (seq_len < MIN_M, batch * seq_len == MIN_M): qmatmulShared still engages via batch * seq_len >= MIN_M.
    {
        var fa_no_qsa = fa;
        fa_no_qsa.idx_qk_w = .{ .ctx = null };
        fa_no_qsa.idx_qk = .absent;
        var kv = try KVCache.init(testing.allocator, 1);
        defer kv.deinit();
        kv.bound(test_request_end);
        var seq_off: usize = 0;
        var ctx: ForwardCtx = .{ .cache = &kv, .moe_seq_offset = &seq_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
        const x_in = try rig.weight(r, &.{ 2, @intCast(affine_int8.MIN_M / 2), 128 });
        const eng_before = affine_int8.shared().engaged;
        const q_before = affine_int8.shared().quant_calls;
        const out = try qwen4AttnProjected(xfm, &ctx, x_in, &fa_no_qsa, &entry, 0, 0, 0, 2, @intCast(affine_int8.MIN_M / 2), true, null, false);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        try testing.expectEqual(eng_before + 3, affine_int8.shared().engaged);
        try testing.expectEqual(q_before + 1, affine_int8.shared().quant_calls);
    }

    // 3. When INT8 NAX is disabled (or non-affine), QSA runs on the pre-QKV path without engaging INT8 NAX.
    {
        affine_int8.shared().override = false;
        defer affine_int8.shared().override = true;
        var kv = try KVCache.init(testing.allocator, 1);
        defer kv.deinit();
        kv.bound(test_request_end);
        var seq_off: usize = 0;
        var ctx: ForwardCtx = .{ .cache = &kv, .moe_seq_offset = &seq_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = test_request_end }) };
        defer ssmFreeQsaState(&entry);
        const x_in = try rig.weight(r, &.{ 1, @intCast(affine_int8.MIN_M), 128 });
        const eng_before = affine_int8.shared().engaged;
        const q_before = affine_int8.shared().quant_calls;
        const out = try qwen4AttnProjected(xfm, &ctx, x_in, &fa, &entry, 0, 0, 0, 1, @intCast(affine_int8.MIN_M), true, null, false);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        try testing.expectEqual(eng_before, affine_int8.shared().engaged);
        try testing.expectEqual(q_before, affine_int8.shared().quant_calls);
    }
}

/// A unit test's cache stands for one request whose end lies past every row the test writes: the +25% policy alone
/// sizes its grows (`KVCache.heldRows`).
const test_request_end: usize = 1 << 20;

test "attnGatePreQuant: bit-exact parity across GATED 0/1/2, affine/fp8/mxfp8, batch 1..2, tiny/NaN/Inf, MLX and Cooler" {
    try mlx.requireGpu();
    const linear_mod = @import("../linear.zig");
    const affine_int8 = @import("../affine_int8_nax.zig");
    const fp8_int8 = @import("../fp8_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    const was_engine = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_engine);

    const sides = [_]mlx.mlx_stream{ mlx.gpuStream(), mlx.engine.stream() };
    const plans = [_]linear_mod.PreQuantPlan{ .affine_g64, .affine_g128, .fp8_block_g128, .mxfp8_g32 };
    const geometries = [_][4]c_int{
        .{ 1, 4, 13, 128 }, // non-64-aligned seq, B=1, D=128
        .{ 2, 2, 33, 256 }, // B=2, Qwen4 D=256
    };

    var prng = std.Random.DefaultPrng.init(0xA778);
    const rnd = prng.random();

    for (sides, 0..) |s, side_idx| {
        var cooler_pipelines: ?u64 = null;
        for (geometries) |geo| {
            const batch = geo[0];
            const heads = geo[1];
            const seq = geo[2];
            const hd = geo[3];
            const k = heads * hd;

            const n_attn: usize = @intCast(batch * heads * seq * hd);
            const n_qg: usize = @intCast(batch * seq * heads * 2 * hd);
            const attn_bits = try testing.allocator.alloc(u16, n_attn);
            defer testing.allocator.free(attn_bits);
            const qg_bits = try testing.allocator.alloc(u16, n_qg);
            defer testing.allocator.free(qg_bits);
            for (attn_bits) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 4.0)) >> 16);
            for (qg_bits) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 6.0)) >> 16);

            // Inject edge cases: row 0 tiny (`tiny_grp`), row 1 NaN, row 2 +/-Inf.
            for (0..@as(usize, @intCast(heads))) |h| {
                for (0..@as(usize, @intCast(hd))) |d| {
                    const a0 = ((0 * @as(usize, @intCast(heads)) + h) * @as(usize, @intCast(seq)) + 0) * @as(usize, @intCast(hd)) + d;
                    attn_bits[a0] = 0x0001 + @as(u16, @intCast(d % 7));
                }
            }
            const a_nan = ((0 * @as(usize, @intCast(heads)) + 0) * @as(usize, @intCast(seq)) + 1) * @as(usize, @intCast(hd)) + 3;
            const a_pinf = ((0 * @as(usize, @intCast(heads)) + 0) * @as(usize, @intCast(seq)) + 2) * @as(usize, @intCast(hd)) + 5;
            const a_ninf = ((0 * @as(usize, @intCast(heads)) + 0) * @as(usize, @intCast(seq)) + 2) * @as(usize, @intCast(hd)) + 7;
            attn_bits[a_nan] = 0x7FC0;
            attn_bits[a_pinf] = 0x7F80;
            attn_bits[a_ninf] = 0xFF80;

            const attn_h = try mlx.newData(attn_bits.ptr, &[_]c_int{ batch, heads, seq, hd }, .bfloat16);
            defer _ = mlx.mlx_array_free(attn_h);
            var attn_out = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(attn_out);
            try mlx.check(mlx.mlx_contiguous(&attn_out, attn_h, false, s));

            const qg_h = try mlx.newData(qg_bits.ptr, &[_]c_int{ batch, seq, heads, 2 * hd }, .bfloat16);
            defer _ = mlx.mlx_array_free(qg_h);
            var q_gate_r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_gate_r);
            try mlx.check(mlx.mlx_contiguous(&q_gate_r, qg_h, false, s));

            var gate_strided = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gate_strided);
            try mlx.check(mlx.mlx_slice(&gate_strided, q_gate_r, &[_]c_int{ 0, 0, 0, hd }, 4, &[_]c_int{ batch, seq, heads, 2 * hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            var gate_contig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gate_contig);
            try mlx.check(mlx.mlx_contiguous(&gate_contig, gate_strided, false, s));
            try mlx.check(mlx.mlx_array_eval(attn_out));
            try mlx.check(mlx.mlx_array_eval(q_gate_r));
            try mlx.check(mlx.mlx_array_eval(gate_contig));

            // Reference BF16 activations for ungated (GATED=0) and gated (GATED=1/2).
            var transposed = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(transposed);
            try mlx.check(mlx.mlx_transpose_axes(&transposed, attn_out, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
            var ref_ungated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_ungated);
            try mlx.check(mlx.mlx_reshape(&ref_ungated, transposed, &[_]c_int{ batch * seq, k }, 2, s));

            var sig_gate = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig_gate);
            try mlx.check(mlx.mlx_sigmoid(&sig_gate, gate_contig, s));
            var mul_gated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mul_gated);
            try mlx.check(mlx.mlx_multiply(&mul_gated, transposed, sig_gate, s));
            var ref_gated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_gated);
            try mlx.check(mlx.mlx_reshape(&ref_gated, mul_gated, &[_]c_int{ batch * seq, k }, 2, s));

            for (plans) |plan| {
                for ([_]u8{ 0, 1, 2 }) |mode| {
                    const ref_bf16 = if (mode == 0) ref_ungated else ref_gated;
                    const want: linear_mod.PreQuantActivation = switch (plan) {
                        .affine_g64 => .{ .affine = (try affine_int8.quantizeRows(s, ref_bf16, 64, false)) orelse return error.TestUnexpectedResult },
                        .affine_g128 => .{ .affine = (try affine_int8.quantizeRows(s, ref_bf16, 128, false)) orelse return error.TestUnexpectedResult },
                        .fp8_block_g128 => .{ .fp8 = (try fp8_int8.quantizeRowsGs(s, ref_bf16, false, 128)) orelse return error.TestUnexpectedResult },
                        .mxfp8_g32 => .{ .fp8 = (try fp8_int8.quantizeRowsGs(s, ref_bf16, false, 32)) orelse return error.TestUnexpectedResult },
                        .none => unreachable,
                    };
                    defer want.deinit();

                    const calls_before = qwen4_attn_kernels.attn_gate_int8_calls;
                    const got = (try qwen4_attn_kernels.attnGatePreQuant(
                        s,
                        attn_out,
                        if (mode == 1) gate_contig else gate_strided,
                        if (mode == 2) q_gate_r else null,
                        mode != 0,
                        plan,
                    )) orelse return error.TestUnexpectedResult;
                    defer got.deinit();
                    try testing.expectEqual(calls_before + 1, qwen4_attn_kernels.attn_gate_int8_calls);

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
                    const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ wq, gq, ws, gs }, 4);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    try mlx.check(mlx.mlx_eval(vec));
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
            }

            // On Cooler, re-running with a different `seq` width (same H/D/plan/mode) must incur 0 new pipelines.
            if (side_idx == 1 and batch == 1 and hd == 128) {
                const warm_after = mlx.engine.pipelinesMade().count;
                cooler_pipelines = warm_after;
                const a2_shape = [_]c_int{ 1, heads, 19, hd };
                const qg2_shape = [_]c_int{ 1, 19, heads, 2 * hd };
                var a2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(a2);
                try mlx.check(mlx.mlx_zeros(&a2, &a2_shape, 4, .bfloat16, s));
                var qg2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qg2);
                try mlx.check(mlx.mlx_zeros(&qg2, &qg2_shape, 4, .bfloat16, s));
                try mlx.check(mlx.mlx_array_eval(a2));
                try mlx.check(mlx.mlx_array_eval(qg2));
                const g2 = (try qwen4_attn_kernels.attnGatePreQuant(s, a2, a2, qg2, true, .affine_g64)) orelse return error.TestUnexpectedResult;
                defer g2.deinit();
                try mlx.check(mlx.mlx_array_eval(g2.affine.xq));
                try testing.expectEqual(cooler_pipelines.?, mlx.engine.pipelinesMade().count);
            }

            // Guards: plan=.none, missing gate when gated=true, non-NAX decline cleanly.
            try testing.expect((try qwen4_attn_kernels.attnGatePreQuant(s, attn_out, gate_contig, q_gate_r, true, .none)) == null);
            try testing.expect((try qwen4_attn_kernels.attnGatePreQuant(s, attn_out, .{ .ctx = null }, null, true, .affine_g64)) == null);
            {
                const no_nax = sushi_exl3.device.forceMatrix(false);
                defer no_nax.end();
                try testing.expect((try qwen4_attn_kernels.attnGatePreQuant(s, attn_out, gate_contig, q_gate_r, true, .affine_g64)) == null);
            }
        }
    }
}

fn fusionRandBf16(list: *std.ArrayList(mlx.mlx_array), r: std.Random, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const a = try attn256RandBf16Scaled(r, shape, scale, s);
    try list.append(testing.allocator, a);
    return a;
}

fn fusionQuantAffine(list: *std.ArrayList(mlx.mlx_array), r: std.Random, rows: c_int, cols: c_int, scale: f32, s: mlx.mlx_stream) ![3]mlx.mlx_array {
    const dense = try attn256RandBf16Scaled(r, &.{ rows, cols }, scale, s);
    defer _ = mlx.mlx_array_free(dense);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, dense, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", .{ .ctx = null }, s));
    var q: [3]mlx.mlx_array = undefined;
    for (&q, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, parts, i));
        try mlx.check(mlx.mlx_array_eval(a.*));
        try list.append(testing.allocator, a.*);
    }
    return q;
}

fn fusionQuantFp8Block(list: *std.ArrayList(mlx.mlx_array), r: std.Random, rows: c_int, cols: c_int, scale: f32, s: mlx.mlx_stream) ![3]mlx.mlx_array {
    const nw: usize = @intCast(rows * cols);
    const w_buf = try testing.allocator.alloc(u8, nw);
    defer testing.allocator.free(w_buf);
    for (w_buf) |*b| {
        // Finite E4M3 codes (sign bit + exponent/mantissa in [0x00..0x4F], never NaN 0x7F).
        const mag: u8 = r.intRangeAtMost(u8, 0, 0x4F);
        b.* = mag | (if (r.boolean()) @as(u8, 0x80) else 0);
    }
    const wh = try mlx.newData(w_buf.ptr, &[_]c_int{ rows, cols }, .uint8);
    defer _ = mlx.mlx_array_free(wh);
    var w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&w, wh, false, s));
    try mlx.check(mlx.mlx_array_eval(w));
    try list.append(testing.allocator, w);

    const sr: c_int = @divTrunc(rows + 127, 128);
    const sc: c_int = @divTrunc(cols + 127, 128);
    const s_buf = try testing.allocator.alloc(f32, @intCast(sr * sc));
    defer testing.allocator.free(s_buf);
    for (s_buf) |*v| v.* = scale * (0.5 + r.float(f32));
    const sh = try mlx.newData(s_buf.ptr, &[_]c_int{ sr, sc }, .float32);
    defer _ = mlx.mlx_array_free(sh);
    var sc_arr = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&sc_arr, sh, false, s));
    try mlx.check(mlx.mlx_array_eval(sc_arr));
    try list.append(testing.allocator, sc_arr);
    return .{ w, sc_arr, .{ .ctx = null } };
}

fn fusionMakeProj(list: *std.ArrayList(mlx.mlx_array), r: std.Random, fp8: bool, rows: c_int, cols: c_int, scale: f32, s: mlx.mlx_stream) ![3]mlx.mlx_array {
    return if (fp8)
        fusionQuantFp8Block(list, r, rows, cols, scale, s)
    else
        fusionQuantAffine(list, r, rows, cols, scale, s);
}

fn fusionExpectClose(want: mlx.mlx_array, got: mlx.mlx_array, s: mlx.mlx_stream, max_rel_rms: f64) !void {
    const a = try qwen4ReadF32(testing.allocator, want, s);
    defer testing.allocator.free(a);
    const b = try qwen4ReadF32(testing.allocator, got, s);
    defer testing.allocator.free(b);
    try testing.expectEqual(a.len, b.len);
    var sq_err: f64 = 0;
    var sq_ref: f64 = 0;
    for (a, b) |x, y| {
        try testing.expect(std.math.isFinite(x) and std.math.isFinite(y));
        const d = @as(f64, x) - @as(f64, y);
        sq_err += d * d;
        sq_ref += @as(f64, x) * @as(f64, x);
    }
    try testing.expect(sq_ref > 0);
    const rel_rms = @sqrt(sq_err / sq_ref);
    try testing.expect(rel_rms < max_rel_rms);
}

test "qwen4 prefill producer -> int8 fusion: end-to-end parity across affine, fp8_block, GDN, QSA share_idx_qk, dense MLP, MTP, PLE, Cooler + MLX, and fallback guards" {
    try mlx.requireGpu();
    const qwen4_gdn = @import("qwen4_gdn.zig");
    const linear_mod = @import("../linear.zig");
    const affine_int8 = @import("../affine_int8_nax.zig");
    const fp8_int8 = @import("../fp8_int8_nax.zig");
    const nax_gate = @import("../nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    const was_engine = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_engine);

    const saved_affine = affine_int8.shared().override;
    const saved_fp8 = fp8_int8.shared().block_override;
    const saved_standin = qwen4_common.qwen4_standin_override;
    const saved_tap = trunk_mod.shared().linear_tap;
    const saved_trace = qwen4_common.qwen4_trace;
    defer {
        affine_int8.shared().override = saved_affine;
        fp8_int8.shared().block_override = saved_fp8;
        qwen4_common.qwen4_standin_override = saved_standin;
        trunk_mod.shared().linear_tap = saved_tap;
        qwen4_common.qwen4_trace = saved_trace;
    }
    qwen4_common.qwen4_standin_override = .{};

    const Arm = struct { fp8: bool, cooler: bool };
    const arms = [_]Arm{
        .{ .fp8 = false, .cooler = false },
        .{ .fp8 = false, .cooler = true },
        .{ .fp8 = true, .cooler = false },
    };

    const HIDDEN: c_int = 512;
    const HC: c_int = 4;
    const RANK: c_int = 128;
    const VOCAB: c_int = 512;
    const INTER: c_int = 512;
    const H: c_int = 2;
    const KV_H: c_int = 1;
    const HD: c_int = 256;
    const HK: c_int = 4;
    const HV: c_int = 32; // ab_out = 64 >= MIN_SHARED_N (matches real Qwen4 GDN Hv)
    const DK: c_int = 128;
    const DV: c_int = 128;
    const IDX_H: c_int = 2;
    const IDX_D: c_int = 128;
    const SEQ: c_int = 256;

    for (arms) |arm| {
        var diag_stage: []const u8 = "init";
        errdefer {
            var ebuf: [512]u8 = undefined;
            const emsg = mlx.takeError(&ebuf) orelse "(none)";
            std.debug.print("[fusion-test] fp8={} cooler={} stage={s} mlx_err={s}\n", .{ arm.fp8, arm.cooler, diag_stage, emsg });
        }
        const s = if (arm.cooler) mlx.engine.stream() else mlx.gpuStream();
        var owned: std.ArrayList(mlx.mlx_array) = .empty;
        defer {
            for (owned.items) |a| _ = mlx.mlx_array_free(a);
            owned.deinit(testing.allocator);
        }

        var fx: Qwen4LadderHostFixture = undefined;
        try fx.init();
        defer fx.deinit();
        const xfm = fx.xfm();
        xfm.s = s;
        defer inline for (.{
            &qwen4_state.of(xfm).gdn_q_scale,
            &qwen4_state.of(xfm).gdn_k_scale,
            &qwen4_state.of(xfm).gdn_eps,
            &qwen4_state.of(xfm).gdn_ones_w,
        }) |p| {
            if (p.*) |a| _ = mlx.mlx_array_free(a);
            p.* = null;
        };

        const st = qwen4_state.ofConst(xfm).model.?;
        const ple_emb_dim: c_int = @intCast(st.table.dim * st.hash.n_heads); // 64 * 8 = 512
        xfm.config = .{
            .model_type = "qwen4_exp",
            .hidden_size = @intCast(HIDDEN),
            .hc_count = @intCast(HC),
            .hc_lowrank = @intCast(RANK),
            .num_hidden_layers = 2,
            .vocab_size = @intCast(VOCAB),
            .intermediate_size = @intCast(INTER),
            .num_attention_heads = @intCast(H),
            .num_key_value_heads = @intCast(KV_H),
            .head_dim = @intCast(HD),
            .query_pre_attn_scalar = @intCast(HD),
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .attn_output_gate = true,
            .rms_norm_eps = 1e-6,
            .quant_bits = if (arm.fp8) 0 else 4,
            .quant_group_size = 64,
            .quant_mode = .affine,
            .hidden_act = .silu,
            .linear_num_key_heads = @intCast(HK),
            .linear_num_value_heads = @intCast(HV),
            .linear_key_head_dim = @intCast(DK),
            .linear_value_head_dim = @intCast(DV),
            .linear_conv_kernel_dim = 4,
            .indexer_n_heads = @intCast(IDX_H),
            .indexer_head_dim = @intCast(IDX_D),
            .indexer_budget = 64,
            .indexer_compress_ratio = 4,
            .ple_embed_dim = @intCast(ple_emb_dim),
            .ple_conv_kernel = 3,
        };
        xfm.scalars = try trunk_mod.ScalarConsts.make(s, 1e-6, false, true);
        defer xfm.scalars.free();

        var prng = std.Random.DefaultPrng.init(0xF051);
        const r = prng.random();

        const w_scale: f32 = if (arm.fp8) 0.015 else 0.04;
        xfm.emb.w = try fusionRandBf16(&owned, r, &.{ VOCAB, HIDDEN }, 0.25, s);
        const head_t = try fusionMakeProj(&owned, r, arm.fp8, VOCAB, HIDDEN, w_scale, s);
        xfm.head.w = head_t[0];
        xfm.head.s = head_t[1];
        xfm.head.b = head_t[2];
        xfm.head.linear = try linear_mod.Linear.bind(&xfm.config, head_t[0], head_t[1], head_t[2]);

        var ones = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{HIDDEN}, 1, .bfloat16, s));
        try owned.append(testing.allocator, ones);
        qwen4_state.of(xfm).ones_hidden = ones;

        const makeHc = struct {
            fn build(list: *std.ArrayList(mlx.mlx_array), rnd_g: std.Random, cfg: *const ModelConfig, stream: mlx.mlx_stream, with_inj: bool) !HcWeights {
                const none: mlx.mlx_array = .{ .ctx = null };
                var hc_w: HcWeights = .{
                    .norm_w = try fusionRandBf16(list, rnd_g, &.{ HC, HIDDEN }, 0.2, stream),
                    .down_w = try fusionRandBf16(list, rnd_g, &.{ HC * HIDDEN, RANK }, 0.03, stream),
                    .down_s = none,
                    .down_b = none,
                    .up_w = try fusionRandBf16(list, rnd_g, &.{ RANK, HC * HIDDEN }, 0.03, stream),
                    .up_s = none,
                    .up_b = none,
                    .inject_flat = if (with_inj) try fusionRandBf16(list, rnd_g, &.{ HC * HIDDEN, HC }, 0.02, stream) else none,
                };
                try bindLinears(&hc_w, cfg);
                if (with_inj) hc_w.inject = .{ .dense = hc_w.inject_flat };
                return hc_w;
            }
        }.build;

        const makeDenseMlp = struct {
            fn build(list: *std.ArrayList(mlx.mlx_array), rnd_g: std.Random, cfg: *const ModelConfig, is_fp8: bool, sc: f32, stream: mlx.mlx_stream) !DenseMlpWeights {
                const gt = try fusionMakeProj(list, rnd_g, is_fp8, INTER, HIDDEN, sc, stream);
                const ut = try fusionMakeProj(list, rnd_g, is_fp8, INTER, HIDDEN, sc, stream);
                const dt = try fusionMakeProj(list, rnd_g, is_fp8, HIDDEN, INTER, sc, stream);
                return .{
                    .gate = try linear_mod.Linear.bind(cfg, gt[0], gt[1], gt[2]),
                    .up = try linear_mod.Linear.bind(cfg, ut[0], ut[1], ut[2]),
                    .down = try linear_mod.Linear.bind(cfg, dt[0], dt[1], dt[2]),
                };
            }
        }.build;

        const makeFullAttn = struct {
            fn build(list: *std.ArrayList(mlx.mlx_array), rnd_g: std.Random, cfg: *const ModelConfig, is_fp8: bool, sc: f32, stream: mlx.mlx_stream) !FullAttnWeights {
                const qt = try fusionMakeProj(list, rnd_g, is_fp8, H * HD * 2, HIDDEN, sc, stream);
                const kt = try fusionMakeProj(list, rnd_g, is_fp8, KV_H * HD, HIDDEN, sc, stream);
                const vt = try fusionMakeProj(list, rnd_g, is_fp8, KV_H * HD, HIDDEN, sc, stream);
                const ot = try fusionMakeProj(list, rnd_g, is_fp8, HIDDEN, H * HD, sc, stream);
                const it = try fusionMakeProj(list, rnd_g, is_fp8, (IDX_H + 1) * IDX_D, HIDDEN, sc, stream);
                var fa = std.mem.zeroInit(FullAttnWeights, .{
                    .q_w = qt[0],
                    .q_s = qt[1],
                    .q_b = qt[2],
                    .k_w = kt[0],
                    .k_s = kt[1],
                    .k_b = kt[2],
                    .v_w = vt[0],
                    .v_s = vt[1],
                    .v_b = vt[2],
                    .o_w = ot[0],
                    .o_s = ot[1],
                    .o_b = ot[2],
                    .idx_qk_w = it[0],
                    .idx_qk_s = it[1],
                    .idx_qk_b = it[2],
                    .q_norm = try fusionRandBf16(list, rnd_g, &.{HD}, 0.5, stream),
                    .k_norm = try fusionRandBf16(list, rnd_g, &.{HD}, 0.5, stream),
                    .idx_q_norm = try fusionRandBf16(list, rnd_g, &.{IDX_D}, 0.5, stream),
                    .idx_k_norm = try fusionRandBf16(list, rnd_g, &.{IDX_D}, 0.5, stream),
                });
                try bindLinears(&fa, cfg);
                return fa;
            }
        }.build;

        qwen4_state.of(xfm).mixer = try makeHc(&owned, r, &xfm.config, s, false);

        // Layer 0: GDN + PLE + Dense MLP
        const qkv_dim = HK * DK * 2 + HV * DV;
        const val_dim = HV * DV;
        const qkv_t = try fusionMakeProj(&owned, r, arm.fp8, qkv_dim, HIDDEN, w_scale, s);
        const z_t = try fusionMakeProj(&owned, r, arm.fp8, val_dim, HIDDEN, w_scale, s);
        const ab_t = try fusionMakeProj(&owned, r, arm.fp8, 2 * HV, HIDDEN, w_scale, s);
        const gdn_out_t = try fusionMakeProj(&owned, r, arm.fp8, HIDDEN, val_dim, w_scale, s);
        var la = std.mem.zeroInit(LinearAttnWeights, .{
            .qkv_w = qkv_t[0],
            .qkv_s = qkv_t[1],
            .qkv_b = qkv_t[2],
            .z_w = z_t[0],
            .z_s = z_t[1],
            .z_b = z_t[2],
            .ab_w = ab_t[0],
            .ab_s = ab_t[1],
            .ab_b = ab_t[2],
            .conv1d_w = try fusionRandBf16(&owned, r, &.{ qkv_dim, 4, 1 }, 0.1, s),
            .A_log = try fusionRandBf16(&owned, r, &.{HV}, 0.2, s),
            .dt_bias = try fusionRandBf16(&owned, r, &.{HV}, 0.2, s),
            .norm_w = try fusionRandBf16(&owned, r, &.{DV}, 0.5, s),
            .out_w = gdn_out_t[0],
            .out_s = gdn_out_t[1],
            .out_b = gdn_out_t[2],
        });
        try bindLinears(&la, &xfm.config);

        const ple_k = try fusionMakeProj(&owned, r, arm.fp8, HC * HIDDEN, ple_emb_dim, w_scale, s);
        const ple_v = try fusionMakeProj(&owned, r, arm.fp8, HIDDEN, ple_emb_dim, w_scale, s);
        var ple: PleWeights = .{
            .key_w = ple_k[0],
            .key_s = ple_k[1],
            .key_b = ple_k[2],
            .value_w = ple_v[0],
            .value_s = ple_v[1],
            .value_b = ple_v[2],
            .norm_key = try fusionRandBf16(&owned, r, &.{ HC, HIDDEN }, 0.3, s),
            .norm_query = try fusionRandBf16(&owned, r, &.{ HC, HIDDEN }, 0.3, s),
            .norm_conv = try fusionRandBf16(&owned, r, &.{ HC, HIDDEN }, 0.3, s),
            .conv_w = try fusionRandBf16(&owned, r, &.{ HC * HIDDEN, 3, 1 }, 0.1, s),
        };
        try bindLinears(&ple, &xfm.config);

        var layers: [2]MoeLayerWeights = .{
            .{
                .input_norm = .{},
                .post_attn_norm = .{},
                .is_linear = true,
                .attn = .{ .linear = la },
                .mlp = .{ .dense = try makeDenseMlp(&owned, r, &xfm.config, arm.fp8, w_scale, s) },
                .hc_attn = try makeHc(&owned, r, &xfm.config, s, true),
                .hc_mlp = try makeHc(&owned, r, &xfm.config, s, true),
                .ple = ple,
            },
            .{
                .input_norm = .{},
                .post_attn_norm = .{},
                .is_linear = false,
                .attn = .{ .full = try makeFullAttn(&owned, r, &xfm.config, arm.fp8, w_scale, s) },
                .mlp = .{ .dense = try makeDenseMlp(&owned, r, &xfm.config, arm.fp8, w_scale, s) },
                .hc_attn = try makeHc(&owned, r, &xfm.config, s, true),
                .hc_mlp = try makeHc(&owned, r, &xfm.config, s, true),
                .ple = null,
            },
        };
        xfm.moe_layers = &layers;

        // Attach MTP head to cover `pre_norm_emb -> int8 -> fc_emb` + MTP full-attn + dense MLP.
        const fc_emb_t = try fusionMakeProj(&owned, r, arm.fp8, HIDDEN, HIDDEN, w_scale, s);
        const fc_hid_t = try fusionMakeProj(&owned, r, arm.fp8, HIDDEN, HIDDEN, w_scale, s);
        var mtp_cache = try KVCache.init(testing.allocator, 3);
        mtp_cache.bound(test_request_end);
        const mtp_layer: MoeLayerWeights = .{
            .input_norm = .{},
            .post_attn_norm = .{},
            .is_linear = false,
            .attn = .{ .full = try makeFullAttn(&owned, r, &xfm.config, arm.fp8, w_scale, s) },
            .mlp = .{ .dense = try makeDenseMlp(&owned, r, &xfm.config, arm.fp8, w_scale, s) },
            .hc_attn = try makeHc(&owned, r, &xfm.config, s, true),
            .hc_mlp = try makeHc(&owned, r, &xfm.config, s, true),
            .ple = null,
        };
        qwen4_state.of(xfm).mtp = .{
            .layer = mtp_layer,
            .pre_norm_emb = try fusionRandBf16(&owned, r, &.{HIDDEN}, 0.5, s),
            .pre_norm_hidden = try fusionRandBf16(&owned, r, &.{HC * HIDDEN}, 0.5, s),
            .fc_emb = try linear_mod.Linear.bind(&xfm.config, fc_emb_t[0], fc_emb_t[1], fc_emb_t[2]),
            .fc_hid = try linear_mod.Linear.bind(&xfm.config, fc_hid_t[0], fc_hid_t[1], fc_hid_t[2]),
            .mixer = try makeHc(&owned, r, &xfm.config, s, false),
            .owned = &.{},
            .cache = mtp_cache,
            .entry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = test_request_end }) },
        };
        defer {
            const m = &qwen4_state.of(xfm).mtp.?;
            ssmFreeQsaState(&m.entry);
            m.qsa_marks.deinit();
            m.cache.deinit();
            qwen4_state.of(xfm).mtp = null;
        }

        var ids: [SEQ]i32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast((i * 13 + 7) % @as(usize, @intCast(VOCAB)));
        const ids_h = try mlx.newData(&ids, &[_]c_int{ 1, SEQ }, .int32);
        defer _ = mlx.mlx_array_free(ids_h);
        var ids_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids_arr);
        try mlx.check(mlx.mlx_contiguous(&ids_arr, ids_h, false, s));
        try mlx.check(mlx.mlx_array_eval(ids_arr));

        const mtp_stream = try fusionRandBf16(&owned, r, &.{ 1, SEQ, HC * HIDDEN }, 0.3, s);

        // 1. Reference unfused pass (INT8 NAX off for this format).
        diag_stage = "ref_trunk";
        affine_int8.shared().override = false;
        fp8_int8.shared().block_override = false;
        const ref_slot = try Qwen4TestSlot.init(testing.allocator, 2);
        defer ref_slot.deinit(testing.allocator);
        ref_slot.bindPass(SEQ);
        const ref_logits = try forwardQwen4With(xfm, &ref_slot.ctx, ids_arr);
        defer _ = mlx.mlx_array_free(ref_logits);
        try mlx.check(mlx.mlx_array_eval(ref_logits));

        diag_stage = "ref_mtp";
        const ref_mtp = try qwen4_mtp.qwen4MtpForward(xfm, mtp_stream, ids_arr, 0, null, .all_rows);
        defer {
            if (ref_mtp.logits.ctx != null) _ = mlx.mlx_array_free(ref_mtp.logits);
            if (ref_mtp.stream.ctx != null) _ = mlx.mlx_array_free(ref_mtp.stream);
            if (ref_mtp.mixed.ctx != null) _ = mlx.mlx_array_free(ref_mtp.mixed);
        }
        try mlx.check(mlx.mlx_array_eval(ref_mtp.logits));
        try qwen4_mtp.qwen4MtpReset(xfm);

        // 2. Fused producer -> INT8 NAX pass: assert every fusion site fires and matches reference.
        diag_stage = "fused_trunk";
        affine_int8.shared().override = !arm.fp8;
        fp8_int8.shared().block_override = arm.fp8;
        const c_gdn_in = qwen4_gdn.gdn_input_prequant_calls;
        const c_gdn_ng = qwen4_gdn.gdn_normgate_int8_calls;
        const c_attn_in = qwen4_attn.attn_input_prequant_calls;
        const c_attn_gate = qwen4_attn_kernels.attn_gate_int8_calls;
        const c_hc_mix = qwen4_hc.hc_mix_int8_calls;
        const c_swiglu = if (arm.fp8) fp8_int8.shared().fused_swiglu_quant_calls else affine_int8.shared().fused_swiglu_quant_calls;
        const c_mtp_emb = qwen4_mtp.mtp_pre_norm_emb_int8_calls;

        const fused_slot = try Qwen4TestSlot.init(testing.allocator, 2);
        defer fused_slot.deinit(testing.allocator);
        fused_slot.bindPass(SEQ);
        const fused_logits = try forwardQwen4With(xfm, &fused_slot.ctx, ids_arr);
        defer _ = mlx.mlx_array_free(fused_logits);
        try mlx.check(mlx.mlx_array_eval(fused_logits));

        diag_stage = "fused_mtp";
        const fused_mtp = try qwen4_mtp.qwen4MtpForward(xfm, mtp_stream, ids_arr, 0, null, .all_rows);
        defer {
            if (fused_mtp.logits.ctx != null) _ = mlx.mlx_array_free(fused_mtp.logits);
            if (fused_mtp.stream.ctx != null) _ = mlx.mlx_array_free(fused_mtp.stream);
            if (fused_mtp.mixed.ctx != null) _ = mlx.mlx_array_free(fused_mtp.mixed);
        }
        try mlx.check(mlx.mlx_array_eval(fused_mtp.logits));
        try qwen4_mtp.qwen4MtpReset(xfm);
        diag_stage = "assert";

        // Every fusion counter must fire:
        // - Layer 0 GDN: input prequant (1) + normgate->int8 (1) + dense MLP SwiGLU->int8 (1)
        // - Layer 1 FullAttn (QSA): input prequant (1) + attn_gate->int8 (1) + dense MLP SwiGLU->int8 (1)
        // - Final mixer -> lm_head: hc_mix->int8 (total >= 5 across trunk + MTP)
        // - MTP: pre_norm_emb->int8 (1) + FullAttn input prequant (+1) + attn_gate->int8 (+1) + dense MLP SwiGLU->int8 (+1)
        try testing.expectEqual(c_gdn_in + 1, qwen4_gdn.gdn_input_prequant_calls);
        try testing.expectEqual(c_gdn_ng + 1, qwen4_gdn.gdn_normgate_int8_calls);
        try testing.expectEqual(c_attn_in + 2, qwen4_attn.attn_input_prequant_calls);
        try testing.expectEqual(c_attn_gate + 2, qwen4_attn_kernels.attn_gate_int8_calls);
        try testing.expect(qwen4_hc.hc_mix_int8_calls >= c_hc_mix + 7);
        const c_swiglu_after = if (arm.fp8) fp8_int8.shared().fused_swiglu_quant_calls else affine_int8.shared().fused_swiglu_quant_calls;
        try testing.expectEqual(c_swiglu + 3, c_swiglu_after);
        try testing.expectEqual(c_mtp_emb + 1, qwen4_mtp.mtp_pre_norm_emb_int8_calls);

        try fusionExpectClose(ref_logits, fused_logits, s, 0.06);
        try fusionExpectClose(ref_mtp.logits, fused_mtp.logits, s, 0.06);

        // 3. Mixed dense `idx_qk` + quantized `q/k/v/o`: `attnInputPreQuantPlan` declines cleanly
        // (zero `attn_input_prequant_calls`), while `attnGatePreQuant` still fuses `fa.o`.
        if (!arm.fp8 and !arm.cooler) {
            const saved_idx_lin = layers[1].attn.full.idx_qk;
            const dense_idx = try fusionRandBf16(&owned, r, &.{ HIDDEN, (IDX_H + 1) * IDX_D }, 0.04, s);
            layers[1].attn.full.idx_qk = .{ .dense = dense_idx };
            defer layers[1].attn.full.idx_qk = saved_idx_lin;

            const mix_slot = try Qwen4TestSlot.init(testing.allocator, 2);
            defer mix_slot.deinit(testing.allocator);
            mix_slot.bindPass(SEQ);
            const ai0 = qwen4_attn.attn_input_prequant_calls;
            const ag0 = qwen4_attn_kernels.attn_gate_int8_calls;
            const mix_out = try forwardQwen4With(xfm, &mix_slot.ctx, ids_arr);
            defer _ = mlx.mlx_array_free(mix_out);
            try mlx.check(mlx.mlx_array_eval(mix_out));
            try testing.expectEqual(ai0, qwen4_attn.attn_input_prequant_calls);
            try testing.expectEqual(ag0 + 1, qwen4_attn_kernels.attn_gate_int8_calls);

            // 4. Non-NAX fallback (`forceMatrix(false)`): 0 fused calls across every site.
            {
                const no_nax = sushi_exl3.device.forceMatrix(false);
                defer no_nax.end();
                layers[1].attn.full.idx_qk = saved_idx_lin;
                const fb_slot = try Qwen4TestSlot.init(testing.allocator, 2);
                defer fb_slot.deinit(testing.allocator);
                fb_slot.bindPass(SEQ);
                const g0 = qwen4_gdn.gdn_normgate_int8_calls;
                const gi0 = qwen4_gdn.gdn_input_prequant_calls;
                const h0 = qwen4_hc.hc_mix_int8_calls;
                const a0 = qwen4_attn.attn_input_prequant_calls;
                const ag1 = qwen4_attn_kernels.attn_gate_int8_calls;
                const sw0 = affine_int8.shared().fused_swiglu_quant_calls;
                const fb_out = try forwardQwen4With(xfm, &fb_slot.ctx, ids_arr);
                defer _ = mlx.mlx_array_free(fb_out);
                try mlx.check(mlx.mlx_array_eval(fb_out));
                try testing.expectEqual(g0, qwen4_gdn.gdn_normgate_int8_calls);
                try testing.expectEqual(gi0, qwen4_gdn.gdn_input_prequant_calls);
                try testing.expectEqual(h0, qwen4_hc.hc_mix_int8_calls);
                try testing.expectEqual(a0, qwen4_attn.attn_input_prequant_calls);
                try testing.expectEqual(ag1, qwen4_attn_kernels.attn_gate_int8_calls);
                try testing.expectEqual(sw0, affine_int8.shared().fused_swiglu_quant_calls);
                try expectRowsByteEqual(testing.allocator, s, ref_logits, fb_out, "qwen4 non-NAX fallback");
            }

            // 5. `linear_tap` and `qwen4_trace` guards: fused producer paths decline cleanly so
            // calibration taps and per-layer trace captures always observe BF16 activations.
            {
                var tap_hits: u64 = 0;
                const TapFn = struct {
                    fn record(ctx_ptr: *anyopaque, _: mlx.mlx_array, _: mlx.mlx_array) void {
                        const hits: *u64 = @ptrCast(@alignCast(ctx_ptr));
                        hits.* += 1;
                    }
                };
                trunk_mod.shared().linear_tap = .{ .ctx = @ptrCast(&tap_hits), .record = TapFn.record };
                defer trunk_mod.shared().linear_tap = null;
                layers[1].attn.full.idx_qk = saved_idx_lin;
                const tap_slot = try Qwen4TestSlot.init(testing.allocator, 2);
                defer tap_slot.deinit(testing.allocator);
                tap_slot.bindPass(SEQ);
                const g0 = qwen4_gdn.gdn_normgate_int8_calls;
                const gi0 = qwen4_gdn.gdn_input_prequant_calls;
                const h0 = qwen4_hc.hc_mix_int8_calls;
                const a0 = qwen4_attn.attn_input_prequant_calls;
                const ag1 = qwen4_attn_kernels.attn_gate_int8_calls;
                const sw0 = affine_int8.shared().fused_swiglu_quant_calls;
                const tap_out = try forwardQwen4With(xfm, &tap_slot.ctx, ids_arr);
                defer _ = mlx.mlx_array_free(tap_out);
                try mlx.check(mlx.mlx_array_eval(tap_out));
                try testing.expect(tap_hits > 0);
                try testing.expectEqual(g0, qwen4_gdn.gdn_normgate_int8_calls);
                try testing.expectEqual(gi0, qwen4_gdn.gdn_input_prequant_calls);
                try testing.expectEqual(h0, qwen4_hc.hc_mix_int8_calls);
                try testing.expectEqual(a0, qwen4_attn.attn_input_prequant_calls);
                try testing.expectEqual(ag1, qwen4_attn_kernels.attn_gate_int8_calls);
                try testing.expectEqual(sw0, affine_int8.shared().fused_swiglu_quant_calls);
            }
            {
                var tr: qwen4_common.Qwen4Trace = .{};
                defer tr.deinit();
                qwen4_common.qwen4_trace = &tr;
                defer qwen4_common.qwen4_trace = null;
                layers[1].attn.full.idx_qk = saved_idx_lin;
                const tr_slot = try Qwen4TestSlot.init(testing.allocator, 2);
                defer tr_slot.deinit(testing.allocator);
                tr_slot.bindPass(SEQ);
                const tr_out = try forwardQwen4With(xfm, &tr_slot.ctx, ids_arr);
                defer _ = mlx.mlx_array_free(tr_out);
                try mlx.check(mlx.mlx_array_eval(tr_out));
                try testing.expect(tr.mixed_attn.ctx != null and tr.mixed_mlp.ctx != null);
            }

            // 6. Legacy MLX producer-int8 warmup compiles active hc_mix/gdn_normgate/attn_gate specs
            // without mutating telemetry, and skips cleanly on non-NAX and Cooler engine streams.
            {
                layers[1].attn.full.idx_qk = saved_idx_lin;
                const plans = qwen4_forward.collectMlxProducerInt8Plans(xfm);
                const want_bit = qwen4_forward.ProducerInt8WarmPlans.bit(if (arm.fp8) .fp8_block_g128 else .affine_g64);
                try testing.expect((plans.hc_mix & want_bit) != 0);
                try testing.expect((plans.gdn_normgate & want_bit) != 0);
                try testing.expect((plans.attn_gate & want_bit) != 0);

                const hc_w0 = qwen4_hc.hc_mix_int8_calls;
                const gdn_w0 = qwen4_gdn.gdn_normgate_int8_calls;
                const ag_w0 = qwen4_attn_kernels.attn_gate_int8_calls;
                try qwen4_forward.warmMlxProducerInt8Kernels(xfm);
                try testing.expectEqual(hc_w0, qwen4_hc.hc_mix_int8_calls);
                try testing.expectEqual(gdn_w0, qwen4_gdn.gdn_normgate_int8_calls);
                try testing.expectEqual(ag_w0, qwen4_attn_kernels.attn_gate_int8_calls);

                // Non-NAX hardware: plans are empty and warmup is a no-op.
                {
                    const no_nax = sushi_exl3.device.forceMatrix(false);
                    defer no_nax.end();
                    try testing.expect(!qwen4_forward.collectMlxProducerInt8Plans(xfm).hasAny());
                    try qwen4_forward.warmMlxProducerInt8Kernels(xfm);
                }

                // Cooler engine stream: warmup strictly declines without touching engine state.
                if (!arm.cooler) {
                    const saved_s = xfm.s;
                    xfm.s = mlx.engine.stream();
                    defer xfm.s = saved_s;
                    try qwen4_forward.warmMlxProducerInt8Kernels(xfm);
                    try testing.expectEqual(hc_w0, qwen4_hc.hc_mix_int8_calls);
                    try testing.expectEqual(gdn_w0, qwen4_gdn.gdn_normgate_int8_calls);
                    try testing.expectEqual(ag_w0, qwen4_attn_kernels.attn_gate_int8_calls);
                }
            }
        }
    }
}

test "splitMaskedSdpa256: enforces sdpa_split envelope guards (gqa > 32, gqa=3 qL=11 row cap, Hkv<=0, non-divisible heads)" {
    const t = testing;
    const sdpa_split = @import("../sdpa_split.zig");
    const maskedSplitGroup = qwen4_attn_kernels.maskedSplitGroup;

    // Pure planner guards mirror sdpa_split.causalSplitGroup:
    try t.expectEqual(@as(?c_int, null), sdpa_split.causalSplitGroup(1, 64, 1, 2, 4, 256));
    try t.expectEqual(@as(?c_int, null), maskedSplitGroup(1, 64, 1, 2, 256)); // gqa=64 > 32
    try t.expectEqual(@as(?c_int, null), maskedSplitGroup(1, 16, 0, 5, 256)); // Hkv = 0
    try t.expectEqual(@as(?c_int, null), maskedSplitGroup(1, 0, 2, 5, 256)); // Hq = 0
    try t.expectEqual(@as(?c_int, null), maskedSplitGroup(1, 15, 2, 5, 256)); // Hq % Hkv != 0
    try t.expectEqual(@as(?c_int, null), maskedSplitGroup(2, 24, 2, 4, 256)); // batch != 1
    try t.expectEqual(@as(?c_int, null), maskedSplitGroup(1, 24, 2, 4, 128)); // head_dim != 256
    try t.expectEqual(@as(?c_int, null), maskedSplitGroup(1, 24, 2, 16, 256)); // qL >= FUSED256_MIN_Q_LEN

    // gqa=3 (6/2): vector kernel serves qL <= 8, while qL=9..15 must clamp group=8 (VECTOR_MAX_ROWS), NOT 10.
    try t.expectEqual(@as(?c_int, null), maskedSplitGroup(1, 6, 2, 8, 256));
    try t.expectEqual(@as(?c_int, sdpa_split.VECTOR_MAX_ROWS), maskedSplitGroup(1, 6, 2, 9, 256));
    try t.expectEqual(@as(?c_int, sdpa_split.VECTOR_MAX_ROWS), maskedSplitGroup(1, 6, 2, 11, 256));
    try t.expect(maskedSplitGroup(1, 6, 2, 11, 256).? <= sdpa_split.VECTOR_MAX_ROWS);

    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    // 1) gqa > 32 (Hq=64, Hkv=1): splitMaskedSdpa256 declines instead of splitting into 1-row dispatches.
    {
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        var v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v);
        var mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mask);

        try mlx.check(mlx.mlx_zeros(&q, &[_]c_int{ 1, 64, 2, 256 }, 4, .float32, cpu));
        try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 1, 4, 256 }, 4, .float32, cpu));
        try mlx.check(mlx.mlx_zeros(&v, &[_]c_int{ 1, 1, 4, 256 }, 4, .float32, cpu));
        try mlx.check(mlx.mlx_zeros(&mask, &[_]c_int{ 1, 1, 2, 4 }, 4, .bool_, cpu));

        const got = try splitMaskedSdpa256(cpu, q, k, v, 0.0625, mask);
        if (got) |a| _ = mlx.mlx_array_free(a);
        try t.expect(got == null);
    }

    // 2) Hkv = 0: splitMaskedSdpa256 declines cleanly without dividing by zero.
    {
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        var v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v);
        var mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mask);

        try mlx.check(mlx.mlx_zeros(&q, &[_]c_int{ 1, 16, 4, 256 }, 4, .float32, cpu));
        try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 0, 4, 256 }, 4, .float32, cpu));
        try mlx.check(mlx.mlx_zeros(&v, &[_]c_int{ 1, 0, 4, 256 }, 4, .float32, cpu));
        try mlx.check(mlx.mlx_zeros(&mask, &[_]c_int{ 1, 1, 4, 4 }, 4, .bool_, cpu));

        const got = try splitMaskedSdpa256(cpu, q, k, v, 0.0625, mask);
        if (got) |a| _ = mlx.mlx_array_free(a);
        try t.expect(got == null);
    }

    // 3) Non-divisible Hq % Hkv != 0 (Hq=15, Hkv=2): declines cleanly without truncating gqa.
    {
        var q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q);
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        var v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v);
        var mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mask);

        try mlx.check(mlx.mlx_zeros(&q, &[_]c_int{ 1, 15, 5, 256 }, 4, .float32, cpu));
        try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 2, 8, 256 }, 4, .float32, cpu));
        try mlx.check(mlx.mlx_zeros(&v, &[_]c_int{ 1, 2, 8, 256 }, 4, .float32, cpu));
        try mlx.check(mlx.mlx_zeros(&mask, &[_]c_int{ 1, 1, 5, 8 }, 4, .bool_, cpu));

        const got = try splitMaskedSdpa256(cpu, q, k, v, 0.0625, mask);
        if (got) |a| _ = mlx.mlx_array_free(a);
        try t.expect(got == null);
    }

    // 4) gqa=3, qL=11 end-to-end parity on GPU: splits with group=8 (8 + 3) and matches reference.
    {
        const s = mlx.gpuStream();
        var prng = std.Random.DefaultPrng.init(0x3b11);
        const rnd = prng.random();
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 6, 11, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, 64, 256 }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, 64, 256 }, s);
        defer _ = mlx.mlx_array_free(v);
        const mask = try attn256QsaMask(rnd, 11, 64);
        defer _ = mlx.mlx_array_free(mask);
        const scale: f32 = 1.0 / 16.0;
        const split = (try splitMaskedSdpa256(s, q, k, v, scale, mask)) orelse return error.SplitDeclined;
        defer _ = mlx.mlx_array_free(split);
        const ref = try attn256Reference(q, k, v, scale, "array", mask, s);
        defer _ = mlx.mlx_array_free(ref);
        try t.expect(try attn256MaxDiff(split, ref, s) < 0.005);
    }
}

test "packed prefill: three prompts forward jointly identical (logits, hiddens, state) to solo — both qwen4 packs" {
    try mlx.requireGpu();
    // The stand-in override silences HC/GDN/attn/mlp sub-kernels exactly as the ladder tests do; both arms run the
    // same composed chain, so the packed concat/slice discipline is what the equality pins.
    qwen4_common.qwen4_standin_override = .{ .gdn = true, .attn = true, .mlp = true, .hc = true };
    defer qwen4_common.qwen4_standin_override = null;
    const alloc = testing.allocator;
    const prompts = [_][]const i32{ &.{ 5, 17, 42, 9, 3 }, &.{ 11, 4, 19, 60 }, &.{ 2, 7, 13, 21, 8, 33 } };
    for ([_][]const u8{ "qwen4_exp", "qwen4_moe" }) |model_type| {
        var rig: Qwen4LadderRig = undefined;
        try rig.init();
        defer rig.deinit();
        const x = rig.fx.xfm();
        x.config.model_type = model_type;
        const s = x.s;
        // Solo arms.
        var solo: [prompts.len]*Qwen4TestSlot = undefined;
        for (&solo, prompts) |*sl, p| {
            sl.* = try Qwen4TestSlot.init(alloc, Qwen4LadderRig.LAYERS);
            try rig.prefill(sl.*, p);
        }
        defer for (solo) |sl| sl.deinit(alloc);
        // Packed arm: one joint forward over the three prompts' token rows.
        var packed_slots: [prompts.len]*Qwen4TestSlot = undefined;
        for (&packed_slots) |*sl| sl.* = try Qwen4TestSlot.init(alloc, Qwen4LadderRig.LAYERS);
        defer for (packed_slots) |sl| sl.deinit(alloc);
        var token_rows: [prompts.len]mlx.mlx_array = undefined;
        var ctxs: [prompts.len]*ForwardCtx = undefined;
        var rows: [prompts.len]@import("../model_handle.zig").PrefilledRow = @splat(.{});
        defer for (&rows) |*row| row.deinit();
        var row_ptrs: [prompts.len]*@import("../model_handle.zig").PrefilledRow = undefined;
        for (&packed_slots, prompts, 0..) |*sl, p, i| {
            sl.*.bindPass(p.len);
            const shape = [_]c_int{ 1, @intCast(p.len) };
            token_rows[i] = try mlx.newData(@ptrCast(p.ptr), &shape, .int32);
            ctxs[i] = &sl.*.ctx;
            row_ptrs[i] = &rows[i];
        }
        defer for (token_rows) |a| {
            _ = mlx.mlx_array_free(a);
        };
        try forwardQwen4PrefillRows(x, &token_rows, &ctxs, &row_ptrs);
        for (&rows, prompts) |*row, p| try testing.expectEqual(p.len, row.spans[0].len);
        // Full state comparison against the solo arms.
        for (&packed_slots, &solo, 0..) |*ps, *ss, row| try expectSlotStateEqual(alloc, s, ps.*, ss.*, row);
    }
}

test "packed prefill: PrefilledRow.take hands spans in order, fills captures, refuses wrong widths" {
    var off: usize = 0;
    var cache = try trunk_mod.KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    const PrefilledRow = @import("../model_handle.zig").PrefilledRow;
    var row: PrefilledRow = .{};
    defer row.deinit();
    const vals = [_]f32{ 1, 2, 3 };
    for (&row.spans, [_]usize{ 5, 2 }) |*span, len| {
        span.* = .{
            .len = len,
            .logits = mlx.mlx_array_new_data(@ptrCast(&vals), &[_]c_int{ 1, 1, 3 }, 3, .float32),
            .last = mlx.mlx_array_new_data(@ptrCast(&vals), &[_]c_int{ 1, 1, 3 }, 3, .float32),
            .all = mlx.mlx_array_new_data(@ptrCast(&vals), &[_]c_int{ 1, 1, 3 }, 3, .float32),
        };
    }
    row.n_spans = 2;
    ctx.prefilled = &row;
    try expectError(error.PrefilledSpanMismatch, row.take(&ctx, 2));
    try testing.expect(ctx.prefilled != null);
    var all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all);
    ctx.capture_hidden_all = &all;
    const l0 = try row.take(&ctx, 5);
    _ = mlx.mlx_array_free(l0);
    try testing.expect(all.ctx != null and mlx.mlx_array_size(all) == 3);
    try testing.expect(ctx.prefilled != null);
    ctx.capture_hidden_all = null;
    const l1 = try row.take(&ctx, 2);
    _ = mlx.mlx_array_free(l1);
    try testing.expect(ctx.prefilled == null);
    try expectError(error.PrefilledSpanMismatch, row.take(&ctx, 2));

    // Chunk spans run with `ctx.skip_lm_head = true` and null `span.logits`; non-skip refuses null logits.
    var skip_row: PrefilledRow = .{};
    defer skip_row.deinit();
    skip_row.spans[0] = .{ .len = 4 };
    skip_row.n_spans = 1;
    ctx.prefilled = &skip_row;
    ctx.skip_lm_head = false;
    try expectError(error.PrefilledSpanMismatch, skip_row.take(&ctx, 4));
    skip_row.next = 0;
    ctx.prefilled = &skip_row;
    ctx.skip_lm_head = true;
    const empty_lg = try skip_row.take(&ctx, 4);
    _ = mlx.mlx_array_free(empty_lg);
    try testing.expect(ctx.prefilled == null);
}

test "packed prefill: PackedGroup generation reset and mid-group row deinit unblock group close" {
    const prefill_job = @import("../prefill_job.zig");
    var group: prefill_job.PackedGroup = .{};
    defer group.deinit();
    group.resetForOpen(2048);
    const g1 = group.gen;
    try testing.expect(g1 != 0);
    try testing.expectEqual(@as(usize, 2048), group.max_tokens);
    // Simulate a row whose tail span was never taken because its job aborted mid-group.
    const vals = [_]f32{ 1, 2, 3 };
    group.n = 1;
    group.done = true;
    group.rows[0].prefilled.spans[0] = .{
        .len = 3,
        .logits = mlx.mlx_array_new_data(@ptrCast(&vals), &[_]c_int{ 1, 1, 3 }, 3, .float32),
    };
    group.rows[0].prefilled.n_spans = 1;
    try testing.expect(group.rows[0].prefilled.next < group.rows[0].prefilled.n_spans);
    group.rows[0].deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), group.rows[0].prefilled.n_spans);
    try testing.expectEqual(@as(usize, 0), group.rows[0].prefilled.next);
    group.resetForOpen(4096);
    try testing.expect(group.gen != g1);
}

test "qwen4AttnSlotBatchEligible and qwen4AttnSlotsCompatible: budget, seq_len, affine, mrope, and adaptive nsplit guards" {
    // Eligibility inspects the stream tag and handle presence without dispatching a kernel.
    const was_eng = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_eng;
    var model: qwen4_mod.Qwen4State = undefined;
    var trunk = test_support.testTrunk("qwen4_exp");
    const xfm = &trunk;
    xfm.s = mlx.engine.stream();
    qwen4_state.of(xfm).model = &model;
    xfm.spec_capture_ssm = false;
    xfm.config.head_dim = 256;
    xfm.config.indexer_budget = 64;
    xfm.config.indexer_compress_ratio = 4;
    const dummy_arr: mlx.mlx_array = .{ .ctx = @ptrCast(&model) };
    xfm.scalars.rms_eps_arr = dummy_arr;
    var fa = std.mem.zeroInit(FullAttnWeights, .{
        .idx_qk_w = dummy_arr,
        .q_norm = dummy_arr,
        .k_norm = dummy_arr,
    });

    var kv_aff = try KVCache.initWithConfig(testing.allocator, 1, .{ .scheme = .affine, .bits = 8, .group_size = 64 });
    defer kv_aff.deinit();
    var kv_aff4 = try KVCache.initWithConfig(testing.allocator, 1, .{ .scheme = .affine, .bits = 4, .group_size = 64 });
    defer kv_aff4.deinit();
    var kv_dense = try KVCache.initWithConfig(testing.allocator, 1, .{ .scheme = .off, .bits = 0, .group_size = 0 });
    defer kv_dense.deinit();

    var off_ok: usize = 64 + 4 - 1; // exact budget + ratio - 1
    var off_low: usize = 64 + 4 - 2; // last dense decode prefix
    var ctx_ok = ForwardCtx{ .cache = &kv_aff, .moe_seq_offset = &off_ok, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var ctx_low = ForwardCtx{ .cache = &kv_aff, .moe_seq_offset = &off_low, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var ctx_dense = ForwardCtx{ .cache = &kv_dense, .moe_seq_offset = &off_ok, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var ctx_aff4 = ForwardCtx{ .cache = &kv_aff4, .moe_seq_offset = &off_ok, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };

    // Budget boundary & seq_len bounds (0, 1, 15, 16).
    try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_ok, &fa, 1));
    try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_ok, &fa, 15));
    {
        const rt = try testing.allocator.create(@import("qwen4_offload.zig").Runtime);
        defer testing.allocator.destroy(rt);
        qwen4_state.of(xfm).kv_offload = rt;
        defer qwen4_state.of(xfm).kv_offload = null;
        // Sparse Cooler slots use the slab kernel through width 16. Dense slots keep the ordinary cutoff.
        try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_ok, &fa, 1));
        try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_ok, &fa, 16));
        try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_ok, &fa, 17));
        try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_low, &fa, 1));
        try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_low, &fa, 2));
    }
    try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_ok, &fa, 0));
    try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_ok, &fa, 16));
    try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_low, &fa, 1));
    try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_low, &fa, 2));
    var no_idx = fa;
    no_idx.idx_qk_w = .{};
    try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_low, &no_idx, 2));
    try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_dense, &fa, 1));

    {
        const gather = @import("qwen4_qsa_gather.zig");
        const saved = gather.qsa_gather_override;
        defer gather.qsa_gather_override = saved;
        gather.qsa_gather_override = false;
        try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_low, &fa, 1));
        try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_ok, &no_idx, 1));
        try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_ok, &fa, 1));
    }

    // batch_slots / batch_rope_offsets / mrope_cos_cur decline.
    var ctx_mrope = ctx_ok;
    qwen4_state.ctxOf(&ctx_mrope).mrope_cos_cur = dummy_arr;
    try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_mrope, &fa, 2));
    var ctx_brop = ctx_ok;
    ctx_brop.batch_rope_offsets = dummy_arr;
    try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_brop, &fa, 2));
    var bslots: [1]*ForwardCtx = .{&ctx_ok};
    var ctx_bs = ctx_ok;
    ctx_bs.batch_slots = &bslots;
    try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_bs, &fa, 2));

    // Both supported BF16 geometries can batch below budget and through width 8.
    xfm.config.num_key_value_heads = 2;
    for ([_]u32{ 16, 24 }) |hq| {
        xfm.config.num_attention_heads = hq;
        try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_dense, &no_idx, 2));
        try testing.expect(qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_dense, &fa, 8));
        try testing.expect(!qwen4_attn.qwen4AttnSlotBatchEligible(xfm, &ctx_dense, &fa, 9));
    }

    // Compatibility: KVQuantConfig mismatch & adaptive nsplit mismatch.
    try testing.expect(qwen4_attn.qwen4AttnSlotsCompatible(xfm, &ctx_ok, &ctx_ok));
    try testing.expect(!qwen4_attn.qwen4AttnSlotsCompatible(xfm, &ctx_ok, &ctx_aff4));
    var dummy_cap: @import("../model_handle.zig").CaptureLayers = undefined;
    var ctx_cap = ctx_ok;
    ctx_cap.capture_layers = &dummy_cap;
    xfm.spec_capture_ssm = false;
    try testing.expect(!qwen4_attn.qwen4AttnSlotsCompatible(xfm, &ctx_ok, &ctx_cap));
    // Under spec_capture_ssm = true, both slots have adaptive_nsplit = false -> compatible.
    xfm.spec_capture_ssm = true;
    try testing.expect(qwen4_attn.qwen4AttnSlotsCompatible(xfm, &ctx_ok, &ctx_cap));
}

test "qwen4AttnProjectedSubBatched: unequal widths, singletons, mixed pre-budget parity, engagement, state restoration, and Cooler seal" {
    try checkProjectedSlots(true);
}

test "qwen4_moe dense quantized attention eight slots match solo under Cooler seal and denseStackedAttn affine parity" {
    try checkProjectedSlots(false);
}

fn checkProjectedSlots(indexed: bool) !void {
    try mlx.requireGpu();
    const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
    const attn_kernels = @import("../attn_kernels.zig");
    const core = @import("../tensor/core.zig");

    var rig: Qwen4LadderRig = undefined;
    try rig.init();
    defer rig.deinit();

    const was_eng = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_eng);
    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;
    const prev_override = qwen4_qsa_attn.qsa_batched_slots_override;
    qwen4_qsa_attn.qsa_batched_slots_override = true;
    defer qwen4_qsa_attn.qsa_batched_slots_override = prev_override;

    const es = mlx.engine.stream();
    const host = mlx.engine.enter(es);
    defer host.end();

    const xfm = rig.fx.xfm();
    xfm.s = es;
    const eps_arr = try mlx.newFloat(1e-6);
    defer _ = mlx.mlx_array_free(eps_arr);
    xfm.scalars.rms_eps_arr = eps_arr;
    defer xfm.scalars.rms_eps_arr = .{};

    const hq: c_int = if (indexed) 24 else 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const hidden: c_int = Qwen4LadderRig.HIDDEN;
    const idx_h: c_int = 2;
    const idx_hd: c_int = 128;
    const q_dim: c_int = hq * hd * 2; // attn_output_gate = true
    const kv_dim: c_int = hkv * hd;
    const flat_dim: c_int = hq * hd;

    xfm.config.model_type = if (indexed) "qwen4_exp" else "qwen4_moe";
    xfm.config.num_attention_heads = @intCast(hq);
    xfm.config.num_key_value_heads = @intCast(hkv);
    xfm.config.head_dim = @intCast(hd);
    xfm.config.query_pre_attn_scalar = @intCast(hd);
    xfm.config.partial_rotary_factor = 0.25;
    xfm.config.attn_output_gate = true;
    xfm.config.rms_norm_eps = 1e-6;
    xfm.config.indexer_n_heads = @intCast(idx_h);
    xfm.config.indexer_head_dim = @intCast(idx_hd);
    xfm.config.indexer_budget = if (indexed) 64 else 0;
    xfm.config.indexer_compress_ratio = if (indexed) 4 else 0;

    const kv_cfg: KVQuantConfig = .{ .scheme = .affine, .bits = 8, .group_size = 64 };
    attn_kernels.forgetQsaGrants();
    defer attn_kernels.forgetQsaGrants();
    core.sealed = false;
    const builds = attn_kernels.qsa_attn_cfgs.builds;
    try qwen4_qsa_attn.settleQsaAttnWidth(es, &xfm.config, kv_cfg);
    try testing.expectEqual(builds, attn_kernels.qsa_attn_cfgs.builds);

    var prng = std.Random.DefaultPrng.init(0x5B8A7);
    const rnd = prng.random();
    // Check the first dense launches after settlement, before any unsealed attention.
    {
        var cache = try KVCache.initWithConfig(testing.allocator, 1, kv_cfg);
        defer cache.deinit();
        cache.bound(test_request_end);
        const length: c_int = if (indexed) 57 else 515;
        const k = try attn256RandBf16(rnd, &.{ 1, hkv, length, hd }, es);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &.{ 1, hkv, length, hd }, es);
        defer _ = mlx.mlx_array_free(v);
        var view = try cache.update(0, k, v, es, 0);
        defer view.deinit();
        const q = try attn256RandBf16(rnd, &.{ 1, hq, 6, hd }, es);
        defer _ = mlx.mlx_array_free(q);
        const stacked = try Trunk.concatAxis0(es, &.{ q, q });
        defer _ = mlx.mlx_array_free(stacked);
        var views = [_]trunk_mod.DenseKVView{ view, view };
        const late = mlx.engine.latePipelines();
        core.sealed = true;
        const verify = (try qwen4_qsa_attn.qsaDenseAttnWith(es, q, &view, 0.0625, false)) orelse return error.SplitKDeclined;
        defer _ = mlx.mlx_array_free(verify);
        var arms: [2]qwen4_qsa_state.QsaArm = @splat(.verify_gather);
        const before = qwen4_qsa_attn.qsa_batched_slots_dispatches;
        const batch = try qwen4_qsa_attn.qsaBatchedGatherAttn(testing.allocator, es, stacked, &views, &.{ .{}, .{} }, &.{}, 1, 0.0625, &arms, 0);
        defer _ = mlx.mlx_array_free(batch);
        try testing.expectEqual(before + 1, qwen4_qsa_attn.qsa_batched_slots_dispatches);
        for (arms) |arm| try testing.expectEqual(qwen4_qsa_state.QsaArm.mask, arm);
        try mlx.check(mlx.mlx_array_eval(batch));
        try testing.expectEqual(late, mlx.engine.latePipelines());
        core.sealed = false;
        const want = try Trunk.concatAxis0(es, &.{ verify, verify });
        defer _ = mlx.mlx_array_free(want);
        try qkvExpectBitsEqual(es, want, batch);
        for (0..6) |r| {
            const row: c_int = @intCast(r);
            var prefix = try trunk_mod.KvPrefixView.init(es, view, length - 6 + row + 1);
            defer prefix.deinit();
            const qr = try sliceAttentionSeq(es, q, row, row + 1);
            defer _ = mlx.mlx_array_free(qr);
            const tick = (try qwen4_qsa_attn.qsaDenseAttnWith(es, qr, &prefix.view, 0.0625, false)) orelse return error.SplitKDeclined;
            defer _ = mlx.mlx_array_free(tick);
            const got = try sliceAttentionSeq(es, verify, row, row + 1);
            defer _ = mlx.mlx_array_free(got);
            try qkvExpectBitsEqual(es, tick, got);
        }
    }

    var fa = std.mem.zeroInit(FullAttnWeights, .{
        .q_w = try rig.weight(rnd, &.{ hidden, q_dim }),
        .k_w = try rig.weight(rnd, &.{ hidden, kv_dim }),
        .v_w = try rig.weight(rnd, &.{ hidden, kv_dim }),
        .o_w = try rig.weight(rnd, &.{ flat_dim, hidden }),
        .idx_qk_w = if (indexed) try rig.weight(rnd, &.{ hidden, (idx_h + 1) * idx_hd }) else mlx.mlx_array{},
        .q_norm = try rig.weight(rnd, &.{hd}),
        .k_norm = try rig.weight(rnd, &.{hd}),
        .idx_q_norm = try rig.weight(rnd, &.{idx_hd}),
        .idx_k_norm = try rig.weight(rnd, &.{idx_hd}),
    });
    try bindLinears(&fa, &xfm.config);

    const SlotPair = struct {
        kv_b: KVCache,
        kv_s: KVCache,
        off_b: usize,
        off_s: usize,
        ctx_b: ForwardCtx,
        ctx_s: ForwardCtx,
        ent_b: SSMCacheEntry,
        ent_s: SSMCacheEntry,

        fn init(alloc: std.mem.Allocator, qcfg: KVQuantConfig) !@This() {
            var sp: @This() = .{
                .kv_b = try KVCache.initWithConfig(alloc, 1, qcfg),
                .kv_s = try KVCache.initWithConfig(alloc, 1, qcfg),
                .off_b = 0,
                .off_s = 0,
                .ctx_b = undefined,
                .ctx_s = undefined,
                .ent_b = .{ .conv_state = .{}, .ssm_state = .{}, .initialized = true, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = test_request_end }) },
                .ent_s = .{ .conv_state = .{}, .ssm_state = .{}, .initialized = true, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = test_request_end }) },
            };
            sp.kv_b.bound(test_request_end);
            sp.kv_s.bound(test_request_end);
            return sp;
        }

        fn wire(self: *@This()) void {
            self.ctx_b = .{ .cache = &self.kv_b, .moe_seq_offset = &self.off_b, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
            self.ctx_s = .{ .cache = &self.kv_s, .moe_seq_offset = &self.off_s, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
        }

        fn deinit(self: *@This()) void {
            ssmFreeQsaState(&self.ent_b);
            ssmFreeQsaState(&self.ent_s);
            self.kv_b.deinit();
            self.kv_s.deinit();
        }
    };

    if (!indexed) {
        // Drive the stacked forward path with the same projected rows as each solo.
        var pairs: [2]SlotPair = undefined;
        var inited: usize = 0;
        defer for (pairs[0..inited]) |*pair| pair.deinit();
        var slots: [2]*ForwardCtx = undefined;
        var solo: [2]mlx.mlx_array = @splat(.{});
        defer for (solo) |out| {
            if (out.ctx != null) _ = mlx.mlx_array_free(out);
        };
        const x = try attn256RandBf16(rnd, &.{ 1, 2, hidden }, es);
        defer _ = mlx.mlx_array_free(x);
        const xs = try Trunk.concatAxis0(es, &.{ x, x });
        defer _ = mlx.mlx_array_free(xs);
        var flat: qwen4_attn.AttnVerifyInputs = .{};
        defer flat.deinit();
        var batch: qwen4_attn.AttnVerifyInputs = .{};
        defer batch.deinit();
        inline for (.{ "q", "k", "v" }, .{ q_dim, kv_dim, kv_dim }) |field, dim| {
            @field(flat, field) = try attn256RandBf16(rnd, &.{ 1, 4, dim }, es);
            try mlx.check(mlx.mlx_reshape(&@field(batch, field), @field(flat, field), &.{ 2, 2, dim }, 3, es));
        }
        for (&pairs, 0..) |*pair, i| {
            pair.* = try SlotPair.init(testing.allocator, kv_cfg);
            inited += 1;
            pair.wire();
            slots[i] = &pair.ctx_b;
            var rows = try flat.slice(es, @intCast(i * 2), 2);
            defer rows.deinit();
            solo[i] = try qwen4AttnProjected(xfm, &pair.ctx_s, x, &fa, &pair.ent_s, 0, 0, 0, 1, 2, true, &rows, true);
        }
        var ctx = pairs[0].ctx_b;
        ctx.batch_slots = &slots;
        const before = qwen4_qsa_attn.qsa_batched_slots_dispatches;
        const got = try qwen4AttnProjected(xfm, &ctx, xs, &fa, &pairs[0].ent_b, 0, 0, 0, 2, 2, true, &batch, true);
        defer _ = mlx.mlx_array_free(got);
        try testing.expectEqual(before + 1, qwen4_qsa_attn.qsa_batched_slots_dispatches);
        const want = try Trunk.concatAxis0(es, &solo);
        defer _ = mlx.mlx_array_free(want);
        try qkvExpectBitsEqual(es, want, got);
    }

    const Case = struct {
        n: usize,
        prefixes: []const usize,
        widths: []const c_int,
        want_slots_dispatches: u64,
        bf16: bool = false,
        check_sealed: bool,
        steps: usize = 1,
    };

    const dense_cases = [_]Case{
        .{ .n = 2, .prefixes = &.{ 32, 61 }, .widths = &.{ 2, 2 }, .bf16 = true, .want_slots_dispatches = 1, .check_sealed = false },
        .{ .n = 8, .prefixes = &.{ 16, 20, 24, 28, 32, 36, 40, 44 }, .widths = &@as([8]c_int, @splat(4)), .want_slots_dispatches = 2, .check_sealed = false },
        .{ .n = 8, .prefixes = &.{ 20, 24, 28, 32, 36, 40, 44, 48 }, .widths = &@as([8]c_int, @splat(4)), .want_slots_dispatches = 2, .check_sealed = true },
    };
    const sparse_cases = [_]Case{
        // Finish dense at KV=67 and immediately select sparse blocks at KV=68 on the same histories.
        .{ .n = 2, .prefixes = &.{ 66, 66 }, .widths = &.{ 1, 1 }, .want_slots_dispatches = 1, .check_sealed = false, .steps = 2 },
        // Interleaved unequal widths {3, 1, 3, 1}: 2 sub-batches ({0,2} w=3, {1,3} w=1).
        .{ .n = 4, .prefixes = &.{ 72, 80, 96, 68 }, .widths = &.{ 3, 1, 3, 1 }, .want_slots_dispatches = 2, .check_sealed = false },
        // Same unequal shape under Cooler seal after pipelines are warm: 0 late pipelines.
        .{ .n = 4, .prefixes = &.{ 76, 84, 92, 70 }, .widths = &.{ 3, 1, 3, 1 }, .want_slots_dispatches = 2, .check_sealed = true },
        // Two equal slots + one singleton {3, 3, 1}: 1 sub-batch ({0,1}) + 1 solo ({2}).
        .{ .n = 3, .prefixes = &.{ 72, 88, 76 }, .widths = &.{ 3, 3, 1 }, .want_slots_dispatches = 1, .check_sealed = false },
        // Mixed pre-budget (prefix=16 < 67) + post-budget (72, 84) at equal width {2, 2, 2}:
        // slot 0 falls back to solo dense-prefix, slots {1,2} sub-batch.
        .{ .n = 3, .prefixes = &.{ 16, 72, 84 }, .widths = &.{ 2, 2, 2 }, .want_slots_dispatches = 1, .check_sealed = false },
        // Five sparse slots must split 3+2, with a separate dense triple.
        .{ .n = 8, .prefixes = &.{ 72, 16, 80, 24, 76, 32, 84, 88 }, .widths = &@as([8]c_int, @splat(1)), .want_slots_dispatches = 3, .check_sealed = false },
        .{ .n = 8, .prefixes = &.{ 72, 16, 80, 24, 76, 32, 84, 88 }, .widths = &@as([8]c_int, @splat(1)), .want_slots_dispatches = 3, .check_sealed = true },
        // Warm and replay two full sparse chunks under seal at uniform verify width.
        .{ .n = 8, .prefixes = &.{ 72, 80, 96, 68, 76, 84, 92, 70 }, .widths = &@as([8]c_int, @splat(2)), .want_slots_dispatches = 2, .check_sealed = false },
        .{ .n = 8, .prefixes = &.{ 76, 84, 92, 70, 72, 80, 96, 68 }, .widths = &@as([8]c_int, @splat(2)), .want_slots_dispatches = 2, .check_sealed = true },
    };

    const cases: []const Case = if (indexed) &(dense_cases ++ sparse_cases) else &dense_cases;
    for (cases) |tc| {
        core.sealed = false;
        var pairs: [8]SlotPair = undefined;
        var inited: usize = 0;
        defer for (pairs[0..inited]) |*p| p.deinit();
        for (0..tc.n) |i| {
            pairs[i] = try SlotPair.init(testing.allocator, if (tc.bf16) KVQuantConfig.dense else kv_cfg);
            inited = i + 1;
            pairs[i].wire();
            const pref_in = try attn256RandBf16(rnd, &.{ 1, @intCast(tc.prefixes[i]), hidden }, es);
            defer _ = mlx.mlx_array_free(pref_in);
            const ob = try qwen4AttnProjected(xfm, &pairs[i].ctx_b, pref_in, &fa, &pairs[i].ent_b, 0, 0, 0, 1, @intCast(tc.prefixes[i]), true, null, true);
            defer _ = mlx.mlx_array_free(ob);
            const os = try qwen4AttnProjected(xfm, &pairs[i].ctx_s, pref_in, &fa, &pairs[i].ent_s, 0, 0, 0, 1, @intCast(tc.prefixes[i]), true, null, true);
            defer _ = mlx.mlx_array_free(os);
            try mlx.check(mlx.mlx_array_eval(ob));
            try mlx.check(mlx.mlx_array_eval(os));
            pairs[i].off_b = tc.prefixes[i];
            pairs[i].off_s = tc.prefixes[i];
            try testing.expectEqual(tc.prefixes[i], pairs[i].kv_b.seqLen(0));
            try testing.expectEqual(tc.prefixes[i], pairs[i].kv_s.seqLen(0));
        }

        for (0..tc.steps) |step| {
            var total_w: c_int = 0;
            var inputs: [8]mlx.mlx_array = @splat(.{});
            defer for (inputs[0..tc.n]) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            };
            for (0..tc.n) |i| {
                inputs[i] = try attn256RandBf16(rnd, &.{ 1, tc.widths[i], hidden }, es);
                total_w += tc.widths[i];
            }
            var projections: qwen4_attn.AttnVerifyInputs = .{
                .q = try attn256RandBf16(rnd, &.{ 1, total_w, q_dim }, es),
                .k = try attn256RandBf16(rnd, &.{ 1, total_w, kv_dim }, es),
                .v = try attn256RandBf16(rnd, &.{ 1, total_w, kv_dim }, es),
            };
            defer projections.deinit();

            var ctxs_b: [8]*ForwardCtx = undefined;
            var ents_b: [8]*SSMCacheEntry = undefined;
            var gens: [8]u64 = undefined;
            for (0..tc.n) |i| {
                ctxs_b[i] = &pairs[i].ctx_b;
                ents_b[i] = &pairs[i].ent_b;
                gens[i] = 100 + @as(u64, @intCast(step * tc.n + i));
            }

            const sentinel_cap = true;
            const sentinel_gen: u64 = 0xCAFE_BABE;
            xfm.spec_capture_ssm = sentinel_cap;
            xfm.fwd_gen = sentinel_gen;

            var out_b: [8]mlx.mlx_array = @splat(.{});
            defer for (out_b[0..tc.n]) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            };
            const disp_before = qwen4_qsa_attn.qsa_batched_slots_dispatches;
            const late_before = mlx.engine.latePipelines();
            if (tc.check_sealed) core.sealed = true;
            try qwen4_attn.qwen4AttnProjectedSubBatched(
                xfm,
                ctxs_b[0..tc.n],
                inputs[0..tc.n],
                &fa,
                ents_b[0..tc.n],
                gens[0..tc.n],
                tc.widths[0..tc.n],
                0,
                &projections,
                null,
                out_b[0..tc.n],
            );
            if (tc.check_sealed) {
                try testing.expectEqual(late_before, mlx.engine.latePipelines());
                core.sealed = false;
            }
            try testing.expectEqual(disp_before + tc.want_slots_dispatches, qwen4_qsa_attn.qsa_batched_slots_dispatches);
            try testing.expectEqual(sentinel_cap, xfm.spec_capture_ssm);
            try testing.expectEqual(sentinel_gen, xfm.fwd_gen);

            // Solo reference: exact same per-slot contract as verifyRowsJoinedMixed.
            var out_s: [8]mlx.mlx_array = @splat(.{});
            defer for (out_s[0..tc.n]) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            };
            var off: c_int = 0;
            for (0..tc.n) |i| {
                xfm.spec_capture_ssm = tc.widths[i] >= 2;
                xfm.fwd_gen = gens[i];
                var values = try projections.slice(es, off, tc.widths[i]);
                defer values.deinit();
                out_s[i] = try qwen4AttnProjected(xfm, &pairs[i].ctx_s, inputs[i], &fa, &pairs[i].ent_s, 0, @intCast(pairs[i].off_s), 0, 1, tc.widths[i], tc.widths[i] > 1, &values, true);
                off += tc.widths[i];
            }

            for (0..tc.n) |i| {
                try testing.expectEqual(pairs[i].off_b + @as(usize, @intCast(tc.widths[i])), pairs[i].kv_b.seqLen(0));
                try testing.expectEqual(pairs[i].kv_s.seqLen(0), pairs[i].kv_b.seqLen(0));
                try qkvExpectBitsEqual(es, out_s[i], out_b[i]);
                if (tc.steps == 2) try testing.expectEqual(@as(u32, @intCast(step)), qwen4_state.ctxOfConst(&pairs[i].ctx_b).qsa_arms.decode);
                pairs[i].off_b = pairs[i].kv_b.seqLen(0);
                pairs[i].off_s = pairs[i].kv_s.seqLen(0);
            }
        }
    }

    if (!indexed) return;

    // Partial-failure errdefer cleanup: sub-batch {0,1} (widths 2,2) succeeds and fills out_flat[0..2],
    // then singleton slot 2 (offset 4, width 1) fails because projections only has 4 rows.
    {
        core.sealed = false;
        var pairs: [3]SlotPair = undefined;
        var inited: usize = 0;
        defer for (pairs[0..inited]) |*p| p.deinit();
        const prefixes = [_]usize{ 72, 80, 76 };
        const widths = [_]c_int{ 2, 2, 1 };
        for (0..3) |i| {
            pairs[i] = try SlotPair.init(testing.allocator, kv_cfg);
            inited = i + 1;
            pairs[i].wire();
            const pref_in = try attn256RandBf16(rnd, &.{ 1, @intCast(prefixes[i]), hidden }, es);
            defer _ = mlx.mlx_array_free(pref_in);
            const ob = try qwen4AttnProjected(xfm, &pairs[i].ctx_b, pref_in, &fa, &pairs[i].ent_b, 0, 0, 0, 1, @intCast(prefixes[i]), true, null, true);
            defer _ = mlx.mlx_array_free(ob);
            try mlx.check(mlx.mlx_array_eval(ob));
            pairs[i].off_b = prefixes[i];
        }
        var inputs: [3]mlx.mlx_array = @splat(.{});
        defer for (&inputs) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        for (0..3) |i| inputs[i] = try attn256RandBf16(rnd, &.{ 1, widths[i], hidden }, es);
        var short_proj: qwen4_attn.AttnVerifyInputs = .{
            .q = try attn256RandBf16(rnd, &.{ 1, 4, q_dim }, es),
            .k = try attn256RandBf16(rnd, &.{ 1, 4, kv_dim }, es),
            .v = try attn256RandBf16(rnd, &.{ 1, 4, kv_dim }, es),
        };
        defer short_proj.deinit();
        var ctxs_b = [_]*ForwardCtx{ &pairs[0].ctx_b, &pairs[1].ctx_b, &pairs[2].ctx_b };
        var ents_b = [_]*SSMCacheEntry{ &pairs[0].ent_b, &pairs[1].ent_b, &pairs[2].ent_b };
        const gens = [_]u64{ 1, 2, 3 };
        var out_b: [3]mlx.mlx_array = @splat(.{});
        defer for (&out_b) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        xfm.spec_capture_ssm = false;
        xfm.fwd_gen = 0x1234;
        try expectError(error.MlxError, qwen4_attn.qwen4AttnProjectedSubBatched(
            xfm,
            &ctxs_b,
            &inputs,
            &fa,
            &ents_b,
            &gens,
            &widths,
            0,
            &short_proj,
            null,
            &out_b,
        ));
        var ebuf: [256]u8 = undefined;
        _ = mlx.takeError(&ebuf);
        for (out_b) |a| try testing.expect(a.ctx == null);
        try testing.expectEqual(false, xfm.spec_capture_ssm);
        try testing.expectEqual(@as(u64, 0x1234), xfm.fwd_gen);
    }
}

test "packed prefill: three MTP prompts match solo chunk and tail captures and final logits on Cooler and MLX" {
    const contract = @import("../cooler_contract_test.zig");
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            for ([_]bool{ true, false }) |cooler| {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, cooler);
                try ld.loadServed(dir);
                defer _ = ld.close();
                const turn = @import("../arch/handle.zig").turnFor(ld.h, &ld.config);
                defer turn.end();
                defer @import("../arch/sched.zig").endRequest(&ld.config);
                try testing.expectEqual(cooler, ld.onEngine());
                if (cooler) try testing.expect(qwen4_state.ofConst(ld.xfm).plans.?.has_mtp);
                try parity(ld.xfm, ids, false);
                try parity(ld.xfm, ids, true);
                if (cooler) try wideMissingRefusesWithoutMutation(ld.xfm, ids);
            }
        }

        fn wideMissingRefusesWithoutMutation(x: *Trunk, ids: []const u32) !void {
            const a = testing.allocator;
            const p = qwen4_state.of(x).plans.?;
            const saved = p.wide_hidden_all_fixed[1];
            p.wide_hidden_all_fixed[1] = null;
            defer p.wide_hidden_all_fixed[1] = saved;
            const sl = try Qwen4TestSlot.initWith(a, x.config.num_hidden_layers, x.cache.config);
            defer sl.deinit(a);
            sl.bindPass(10);
            var prompt: [10]i32 = undefined;
            for (&prompt, 0..) |*t, j| t.* = @intCast(ids[j % ids.len]);
            const tok = try @import("../generate.zig").idsArray(x, &prompt, &.{ 1, 10 });
            defer _ = mlx.mlx_array_free(tok);
            var row: @import("../model_handle.zig").PrefilledRow = .{};
            defer row.deinit();
            const off_before = sl.ctx.moe_seq_offset.*;
            try expectError(error.PackedPrefillUnsupported, forwardQwen4PrefillRows(x, &.{tok}, &.{&sl.ctx}, &.{&row}));
            try testing.expectEqual(off_before, sl.ctx.moe_seq_offset.*);
            try testing.expectEqual(@as(usize, 0), row.n_spans);
        }

        fn parity(x: *Trunk, ids: []const u32, wide_and_cached: bool) !void {
            const a = testing.allocator;
            const Row = @import("../model_handle.zig").PrefilledRow;
            // wide_and_cached=false: 3 cold prompts (chunk [3,2,2], tail [2,2,2]) exercising shared chunk + small tail.
            // wide_and_cached=true: 2 prompts with 10-token chunk + 10-token tail (> MAX_DEPTH+1=9) so BOTH
            // wide_hidden_all_fixed[0] and [1] are held simultaneously, with slot 0 starting from a restored prefix (offset=3).
            const n_slots: usize = if (wide_and_cached) 2 else 3;
            const prefix_len: usize = if (wide_and_cached) 3 else 0;
            var rows: [3]Row = @splat(.{});
            defer for (rows[0..n_slots]) |*row| row.deinit();
            var ctxs: [3]*ForwardCtx = undefined;
            var row_ptrs: [3]*Row = undefined;
            var prompts: [3][23]i32 = undefined;
            var spans: [2][3][]const i32 = undefined;
            var slots: [3]*Qwen4TestSlot = undefined;
            var solos: [3]*Qwen4TestSlot = undefined;
            var made: usize = 0;
            defer for (slots[0..made]) |sl| sl.deinit(a);
            var solo_made: usize = 0;
            defer for (solos[0..solo_made]) |sl| sl.deinit(a);
            for (0..n_slots) |i| {
                for (&prompts[i], 0..) |*t, j| t.* = @intCast(ids[(i * 3 + j) % ids.len]);
                slots[i] = try Qwen4TestSlot.initWith(a, x.config.num_hidden_layers, x.cache.config);
                made += 1;
                solos[i] = try Qwen4TestSlot.initWith(a, x.config.num_hidden_layers, x.cache.config);
                solo_made += 1;
                const p_off: usize = if (wide_and_cached and i == 0) prefix_len else 0;
                const chunk_len: usize = if (wide_and_cached) 10 else if (i == 0) 3 else 2;
                const tail_len: usize = if (wide_and_cached) 10 else 2;
                if (p_off > 0) {
                    slots[i].ctx.skip_lm_head = true;
                    const p_lg = try slots[i].forward(x, prompts[i][0..p_off]);
                    _ = mlx.mlx_array_free(p_lg);
                    solos[i].ctx.skip_lm_head = true;
                    const s_lg = try solos[i].forward(x, prompts[i][0..p_off]);
                    _ = mlx.mlx_array_free(s_lg);
                }
                spans[0][i] = prompts[i][p_off..][0..chunk_len];
                spans[1][i] = prompts[i][p_off + chunk_len ..][0..tail_len];
                slots[i].bindPass(p_off + chunk_len + tail_len);
                ctxs[i] = &slots[i].ctx;
                row_ptrs[i] = &rows[i];
            }
            // Hold all chunk views across the tail forward, as PackedGroup.joint does.
            for (0..2) |pass| {
                var tokens: [3]mlx.mlx_array = undefined;
                var count: usize = 0;
                defer for (tokens[0..count]) |tok| {
                    _ = mlx.mlx_array_free(tok);
                };
                for (0..n_slots) |i| {
                    ctxs[i].skip_lm_head = pass == 0;
                    tokens[i] = try @import("../generate.zig").idsArray(x, spans[pass][i].ptr, &.{ 1, @intCast(spans[pass][i].len) });
                    count += 1;
                }
                try forwardQwen4PrefillRows(x, tokens[0..n_slots], ctxs[0..n_slots], row_ptrs[0..n_slots]);
            }
            // Both packed passes still own their wide banks. Detach the tail views so
            // the independent solo forwards can reuse one bank while the chunk stays live.
            if (wide_and_cached and mlx.engine.isStream(x.s)) {
                const wide = mlx.engine.widePhase();
                defer wide.end();
                for (rows[0..n_slots]) |*row| {
                    const all = &row.spans[1].all;
                    const copy = try @import("../mlx_util.zig").materializedOwnedCopy(x.s, all.*);
                    _ = mlx.mlx_array_free(all.*);
                    all.* = copy;
                }
            }
            for (0..n_slots) |i| {
                const row = &rows[i];
                const ctx = ctxs[i];
                const solo = solos[i];
                ctx.prefilled = row;
                for (0..2) |pass| {
                    const part = spans[pass][i];
                    ctx.skip_lm_head = pass == 0;
                    solo.ctx.skip_lm_head = ctx.skip_lm_head;
                    var last = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(last);
                    var all = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(all);
                    solo.ctx.capture_hidden = &last;
                    solo.ctx.capture_hidden_all = &all;
                    defer {
                        solo.ctx.capture_hidden = null;
                        solo.ctx.capture_hidden_all = null;
                    }
                    const logits = try solo.forward(x, part);
                    defer _ = mlx.mlx_array_free(logits);
                    var got_last = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(got_last);
                    var got_all = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(got_all);
                    ctx.capture_hidden = &got_last;
                    ctx.capture_hidden_all = &got_all;
                    defer {
                        ctx.capture_hidden = null;
                        ctx.capture_hidden_all = null;
                    }
                    const got = try row.take(ctx, part.len);
                    defer _ = mlx.mlx_array_free(got);
                    const wide = mlx.engine.widePhase();
                    defer wide.end();
                    try expectRowsByteEqual(a, x.s, last, got_last, "MTP last");
                    try expectRowsByteEqual(a, x.s, all, got_all, "MTP all");
                    if (pass == 1) {
                        var final = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(final);
                        try trunk_mod.ssm_cache.capturePrefillHiddenLast(x.s, &final, logits, false);
                        try expectRowsByteEqual(a, x.s, final, got, "final logits");
                    }
                }
                try testing.expect(ctx.prefilled == null);
            }
        }
    }.run);
}
