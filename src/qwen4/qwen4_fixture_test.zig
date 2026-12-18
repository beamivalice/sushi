const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_hc = @import("qwen4_hc.zig");
const trunk = @import("../trunk.zig");
const verify_qmm = @import("../verify_qmm.zig");
const kv_cache = @import("../kv_cache.zig");
const std = @import("std");
const qwen4_mod = @import("qwen4_exp.zig");
const expert_plan = @import("../expert_plan.zig");
const expert_stream_mod = @import("../expert_stream.zig");
const mlx = @import("../mlx.zig");
const mrope = @import("../mrope.zig");
const kv_quant = @import("../kv_quant.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const qwen4_state = @import("qwen4_state.zig");
const verifyLmHeadProjection = qwen4_common.verifyLmHeadProjection;
const KVQuantConfig = kv_quant.KVQuantConfig;
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const io_util_mod = @import("../io_util.zig");
const diagEnvOn = io_util_mod.diagEnvOn;
const testing = std.testing;
const qwen4_test_support = @import("qwen4_test_support.zig");
const Qwen4TestSlot = qwen4_test_support.Qwen4TestSlot;
const expectRowsByteEqual = qwen4_test_support.expectRowsByteEqual;
const expectSlotStateEqual = qwen4_test_support.expectSlotStateEqual;
const logicalSsmCapture = qwen4_test_support.logicalSsmCapture;
const qwen4BatchedPleForward = qwen4_test_support.qwen4BatchedPleForward;
const qwen4ExpectMoeBitsEqual = qwen4_test_support.qwen4ExpectMoeBitsEqual;
const rollbackRowToAccepted = qwen4_test_support.rollbackRowToAccepted;
const test_support = @import("../test_support.zig");
const expectError = @import("../test_expect.zig").expectError;
const attn256RandBf16 = test_support.attn256RandBf16;
const mlxSettledActiveBytes = test_support.mlxSettledActiveBytes;
const qkvExpectBitsEqual = test_support.qkvExpectBitsEqual;
const qkvIdentityArray = test_support.qkvIdentityArray;
const qsaArraysAllEqual = test_support.qsaArraysAllEqual;
const qwen4ReadF32 = test_support.qwen4ReadF32;
const CaptureLayers = trunk.CaptureLayers;
const ForwardCtx = trunk.ForwardCtx;
const KVCache = trunk.KVCache;
const MoeMlpWeights = trunk.MoeMlpWeights;
const QuantParams = trunk.QuantParams;
const SSMCacheEntry = trunk.SSMCacheEntry;
const Trunk = trunk.Trunk;
const affineParamsFromGeometry = trunk.affineParamsFromGeometry;
const qmatmulBits = trunk.qmatmulBits;
const sliceAttentionSeq = trunk.sliceAttentionSeq;
const ssmFreeQsaState = qwen4_qsa_state.ssmFreeQsaState;
const ssmFreeSpecCapture = trunk.ssmFreeSpecCapture;
const ssmLiveAux = trunk.ssmLiveAux;
const ssmRestore = trunk.ssmRestore;
const ssmRollbackFromCapture = trunk.ssmRollbackFromCapture;
const ssmSnapshot = trunk.ssmSnapshot;
const ssmSnapshotDeinit = trunk.ssmSnapshotDeinit;
const standinRef = trunk.standinRef;
const transposeBf16Weight = trunk.transposeBf16Weight;
const verifySharedHardware = trunk.verifySharedHardware;

fn qwen4TransposeExpertBank(source: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_transpose_axes(&view, source, &[_]c_int{ 0, 2, 1 }, 3, s));
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_contiguous(&result, view, false, s));
    try mlx.check(mlx.mlx_array_eval(result));
    return result;
}

fn qwen4StreamedResidentArm(xfm: *Trunk, resident_mw: *const MoeMlpWeights, source_dir: []const u8, cache_slots: u16, batch: c_int, seq: c_int) !void {
    const cfg = &xfm.config;
    const expert_bytes = (@as(u64, 2) * cfg.moe_intermediate_size * cfg.hidden_size + @as(u64, cfg.hidden_size) * cfg.moe_intermediate_size) * 2;
    const cache_bytes = expert_bytes * cache_slots * cfg.num_hidden_layers;
    var engine = try expert_stream_mod.Engine.initWithOptions(testing.allocator, source_dir, .{
        .layers = @intCast(cfg.num_hidden_layers),
        .experts = @intCast(cfg.num_experts),
        .hidden = cfg.hidden_size,
        .intermediate = cfg.moe_intermediate_size,
    }, cache_bytes, xfm.s, .{ .bounce_size = 1024 * 1024 });
    defer engine.deinit();
    const count: usize = @intCast(batch * seq * @as(c_int, @intCast(cfg.hidden_size)));
    const data = try testing.allocator.alloc(u16, count);
    defer testing.allocator.free(data);
    for (data, 0..) |*value, i| value.* = @intCast(0x3c00 + i % 257);
    const x = mlx.mlx_array_new_data(data.ptr, &[_]c_int{ batch, seq, @intCast(cfg.hidden_size) }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const resident = try xfm.moeMLP2(x, x, resident_mw);
    defer _ = mlx.mlx_array_free(resident);
    xfm.expert_stream = &engine;
    defer xfm.expert_stream = null;
    var ctx = xfm.defaultCtx();
    const streamed = try xfm.moeMLP2WithRouter(x, x, resident_mw, null, false, .{ .ctx = &ctx, .layer = 0 }, null);
    defer _ = mlx.mlx_array_free(streamed);
    try qwen4ExpectMoeBitsEqual(resident, streamed);
    if (cache_slots == cfg.num_experts) {
        engine.beginForward();
        const cached = try xfm.moeMLP2WithRouter(x, x, resident_mw, null, false, .{ .ctx = &ctx, .layer = 0 }, null);
        defer _ = mlx.mlx_array_free(cached);
        try qwen4ExpectMoeBitsEqual(resident, cached);
        try testing.expectEqual(@as(u64, cfg.num_experts), engine.layerHits(0));
    } else {
        try testing.expect(engine.layerUnionMembers(0) > cache_slots);
    }
}

/// Packed `[E, 2M, X]` gate/up expert tensor (HF layout, gate rows first) → contiguous halves.
fn splitPackedGateUp(arr: mlx.mlx_array, s: mlx.mlx_stream) !struct { gate: mlx.mlx_array, up: mlx.mlx_array } {
    const shape = mlx.getShape(arr);
    if (shape.len != 3) return error.BadPackedGateUpShape;
    const two_m = shape[1];
    const m = @divExact(two_m, 2);
    const strides = [_]c_int{ 1, 1, 1 };

    var gate_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_view);
    const g_start = [_]c_int{ 0, 0, 0 };
    const g_stop = [_]c_int{ shape[0], m, shape[2] };
    try mlx.check(mlx.mlx_slice(&gate_view, arr, &g_start, 3, &g_stop, 3, &strides, 3, s));

    var up_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up_view);
    const u_start = [_]c_int{ 0, m, 0 };
    const u_stop = [_]c_int{ shape[0], two_m, shape[2] };
    try mlx.check(mlx.mlx_slice(&up_view, arr, &u_start, 3, &u_stop, 3, &strides, 3, s));

    // gather_qmm reads the expert weight buffers as ROW-CONTIGUOUS: a lazy slice view
    // has parent strides and silently produces zeros.
    var gate = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_contiguous(&gate, gate_view, false, s));
    var up = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(up);
    try mlx.check(mlx.mlx_contiguous(&up, up_view, false, s));

    return .{ .gate = gate, .up = up };
}

fn qwen4StreamedResidentFixtureParity(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, source_dir: []const u8) !void {
    var config = try model_parse.parseConfig(io, allocator, model_dir);
    defer if (config.ngram_table_path) |p| allocator.free(p);
    var weights = try model_weights.loadWeights(io, allocator, model_dir);
    defer weights.deinit();
    model_weights.resolveWeightPrefix(&config, &weights);
    var xfm = try Trunk.init(io, allocator, config, &weights);
    defer xfm.deinit();
    xfm.expert_bf16_kernels = false;
    var source = try model_weights.loadWeights(io, allocator, source_dir);
    defer source.deinit();
    const packed_gate_up = source.get("model.language_model.layers.0.mlp.experts.gate_up_proj") orelse return error.MissingFixtureTensor;
    const down_source = source.get("model.language_model.layers.0.mlp.experts.down_proj") orelse return error.MissingFixtureTensor;
    const pair = try splitPackedGateUp(packed_gate_up, xfm.s);
    defer _ = mlx.mlx_array_free(pair.gate);
    defer _ = mlx.mlx_array_free(pair.up);
    const gate = try qwen4TransposeExpertBank(pair.gate, xfm.s);
    defer _ = mlx.mlx_array_free(gate);
    const up = try qwen4TransposeExpertBank(pair.up, xfm.s);
    defer _ = mlx.mlx_array_free(up);
    const down = try qwen4TransposeExpertBank(down_source, xfm.s);
    defer _ = mlx.mlx_array_free(down);
    var resident_mw = xfm.moe_layers.?[0].mlp.moe;
    resident_mw.switch_gate_w = gate;
    resident_mw.switch_gate_s = mlx.mlx_array_new();
    resident_mw.switch_gate_b = mlx.mlx_array_new();
    resident_mw.switch_up_w = up;
    resident_mw.switch_up_s = mlx.mlx_array_new();
    resident_mw.switch_up_b = mlx.mlx_array_new();
    resident_mw.switch_down_w = down;
    resident_mw.switch_down_s = mlx.mlx_array_new();
    resident_mw.switch_down_b = mlx.mlx_array_new();
    const experts: u16 = @intCast(config.num_experts);
    try qwen4StreamedResidentArm(&xfm, &resident_mw, source_dir, experts, 1, 1);
    try qwen4StreamedResidentArm(&xfm, &resident_mw, source_dir, experts, 1, 64);
    try qwen4StreamedResidentArm(&xfm, &resident_mw, source_dir, experts, 2, 4);
    try qwen4StreamedResidentArm(&xfm, &resident_mw, source_dir, @max(experts / 2, 1), 1, 1);
    try qwen4StreamedResidentArm(&xfm, &resident_mw, source_dir, @max(experts / 2, 1), 1, 64);
}

const Qwen4RowCmp = struct { min_cos: f64, argmax_agree: usize, rows: usize };

/// Per-row cosine + argmax agreement between `a` and `b`, both `[rows][v]`.
/// The tiny random oracle's near ties, acquitted by the REFERENCE's own
/// numbers, never ours: a row whose QSA block selection (`qsa_gap`, the
/// relative margin between the last selected and first rejected block score,
/// min over the QSA layers — relu leaves exact zeros) sits under 3% flips
/// under 1% kernel noise and its whole row differs; a row whose top-2 logit
/// margin (`logit_margin`) is under 3% of the row's RMS logit has a coin-flip
/// argmax. Rows without a tensor are never acquitted.
const QWEN4_TIE_REL: f32 = 0.03;
/// Expert-selection acquittal: the router sees a bf16 residual (noisier than
/// the f32 QSA scores) — a k=2 tiny fixture flipped a row at a 3.5% margin.
const QWEN4_TIE_REL_ROUTE: f32 = 0.05;

const Qwen4Ties = struct {
    qsa_gap: ?[]const f32,
    /// Min over MoE layers of the relative softmax margin at the top-k
    /// boundary (k < E fixtures; absent or 1.0 when every expert runs).
    route_gap: ?[]const f32,
    logit_margin: ?[]const f32,
    fn read(alloc: std.mem.Allocator, fx: *const model_weights.Weights, s: mlx.mlx_stream) !Qwen4Ties {
        return .{
            .qsa_gap = if (fx.get("qsa_gap")) |g| try qwen4ReadF32(alloc, g, s) else null,
            .route_gap = if (fx.get("route_gap")) |g| try qwen4ReadF32(alloc, g, s) else null,
            .logit_margin = if (fx.get("logit_margin")) |g| try qwen4ReadF32(alloc, g, s) else null,
        };
    }
    pub fn deinit(self: Qwen4Ties, alloc: std.mem.Allocator) void {
        if (self.qsa_gap) |g| alloc.free(g);
        if (self.route_gap) |g| alloc.free(g);
        if (self.logit_margin) |g| alloc.free(g);
    }
    /// Row-level acquittal: a QSA block selection OR an expert selection
    /// near-tie in the reference.
    fn rowTied(self: Qwen4Ties, row: usize) bool {
        if (self.qsa_gap) |g| if (g[row] < QWEN4_TIE_REL) return true;
        if (self.route_gap) |g| if (g[row] < QWEN4_TIE_REL_ROUTE) return true;
        return false;
    }
    fn margin(self: Qwen4Ties, row: usize) f32 {
        var m: f32 = 1.0;
        if (self.qsa_gap) |g| m = @min(m, g[row]);
        if (self.route_gap) |g| m = @min(m, g[row]);
        return m;
    }
    /// Argmax acquittal: row-tied OR a near-tie top-2 logit.
    fn argmaxTied(self: Qwen4Ties, row: usize, ref_row: []const f32) bool {
        if (self.rowTied(row)) return true;
        const mg = self.logit_margin orelse return false;
        var ss: f64 = 0;
        for (ref_row) |x| ss += @as(f64, x) * x;
        const rms: f32 = @floatCast(@sqrt(ss / @as(f64, @floatFromInt(ref_row.len))));
        return mg[row] < QWEN4_TIE_REL * rms;
    }
};

const Qwen4TiedCmp = struct { min_cos: f64, agree: usize, decisive: usize, tied: usize };

/// Row-wise compare over `rows` starting at fixture row `row0`: min cos over
/// non-tied rows, argmax agreement over decisive rows.
fn qwen4CompareTied(tag: []const u8, a: []const f32, b: []const f32, rows: usize, v: usize, row0: usize, ties: Qwen4Ties) Qwen4TiedCmp {
    var out: Qwen4TiedCmp = .{ .min_cos = 1.0, .agree = 0, .decisive = 0, .tied = 0 };
    for (0..rows) |r| {
        const ref_row = b[r * v ..][0..v];
        const rc = qwen4CompareRows(a[r * v ..][0..v], ref_row, 1, v);
        if (ties.rowTied(row0 + r)) {
            out.tied += 1;
            continue;
        }
        if (rc.min_cos < out.min_cos) out.min_cos = rc.min_cos;
        if (diagEnvOn("QWEN4_FIXTURE_ROWS")) std.debug.print("    {s} row {d}: cos {d:.4} margin {d:.4}\n", .{ tag, row0 + r, rc.min_cos, ties.margin(row0 + r) });
        if (ties.argmaxTied(row0 + r, ref_row)) continue;
        out.decisive += 1;
        out.agree += rc.argmax_agree;
    }
    return out;
}

fn qwen4CompareRows(a: []const f32, b: []const f32, rows: usize, v: usize) Qwen4RowCmp {
    var r: Qwen4RowCmp = .{ .min_cos = 1.0, .argmax_agree = 0, .rows = rows };
    for (0..rows) |i| {
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        var ia: usize = 0;
        var ib: usize = 0;
        for (0..v) |j| {
            const x: f64 = a[i * v + j];
            const y: f64 = b[i * v + j];
            dot += x * y;
            na += x * x;
            nb += y * y;
            if (x > a[i * v + ia]) ia = j;
            if (y > b[i * v + ib]) ib = j;
        }
        const cos = dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
        if (cos < r.min_cos) r.min_cos = cos;
        if (ia == ib) r.argmax_agree += 1;
    }
    return r;
}

fn qwen4Rows(arr: mlx.mlx_array) c_int {
    return if (arr.ctx != null) mlx.getShape(arr)[1] else -1;
}

fn qwen4BitEqualFlag(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(a);
    try testing.expectEqual(dt, mlx.mlx_array_dtype(b));
    try testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    var ac = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ac);
    var bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bc);
    try mlx.check(mlx.mlx_contiguous(&ac, a, false, s));
    try mlx.check(mlx.mlx_contiguous(&bc, b, false, s));
    const int_dt: ?mlx.mlx_dtype = switch (dt) {
        .float32 => .uint32,
        .bfloat16, .float16 => .uint16,
        else => null,
    };
    var eq_all = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(eq_all);
    if (int_dt) |idt| {
        var av = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(av);
        var bv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bv);
        try mlx.check(mlx.mlx_view(&av, ac, idt, s));
        try mlx.check(mlx.mlx_view(&bv, bc, idt, s));
        try mlx.check(mlx.mlx_array_equal(&eq_all, av, bv, false, s));
        var fin = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(fin);
        try mlx.check(mlx.mlx_isfinite(&fin, ac, s));
        var all_fin = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(all_fin);
        try mlx.check(mlx.mlx_all(&all_fin, fin, false, s));
        var both = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(both);
        try mlx.check(mlx.mlx_logical_and(&both, eq_all, all_fin, s));
        _ = mlx.mlx_array_free(eq_all);
        return both;
    }
    try mlx.check(mlx.mlx_array_equal(&eq_all, ac, bc, false, s));
    return eq_all;
}

fn qwen4EvalFlags(flags: []const mlx.mlx_array) !bool {
    if (flags.len == 0) return true;
    const vec = mlx.mlx_vector_array_new_data(flags.ptr, flags.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    for (flags) |f| {
        var ok = false;
        try mlx.check(mlx.mlx_array_item_bool(&ok, f));
        if (!ok) return false;
    }
    return true;
}

fn qwen4BitsEqual(alloc: std.mem.Allocator, a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    _ = alloc;
    if (a.ctx == null or b.ctx == null) return a.ctx == b.ctx;
    const flag = try qwen4BitEqualFlag(s, a, b);
    defer _ = mlx.mlx_array_free(flag);
    try mlx.check(mlx.mlx_array_eval(flag));
    var ok = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, flag));
    return ok;
}

fn qwen4PrefillNoLogits(xfm: *Trunk, slot: *Qwen4TestSlot, ids: []const i32) !void {
    const saved = slot.ctx.skip_lm_head;
    slot.ctx.skip_lm_head = true;
    defer slot.ctx.skip_lm_head = saved;
    const out = try slot.forward(xfm, ids);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
}

fn qwen4CloneSlot(dst: *Qwen4TestSlot, src: *const Qwen4TestSlot, s: mlx.mlx_stream) !void {
    var kv = try src.cache.snapshot();
    defer kv.deinit();
    try dst.cache.restore(&kv);
    dst.cache.bound(src.cache.end_tokens);
    dst.off = src.off;
    for (src.entries, dst.entries) |*se, *de| {
        var snap = ssmSnapshot(se, s);
        defer ssmSnapshotDeinit(&snap);
        try ssmRestore(de, &snap, s);
        qwen4_qsa_state.qsaAccel(de).end_rows = qwen4_qsa_state.qsaAccelConst(se).end_rows;
    }
}

/// Value bar for a deferred-PLE forward: everything it publishes must hold the
/// same bytes as the eager arm, not the graph as it stood while the PLE leaf
/// was still zero. Reports every arm before the test fails, so one run names
/// which tensors a regression poisoned.
fn captureMismatch(a: []const f32, b: []const f32, width: usize, label: []const u8) !bool {
    try testing.expectEqual(a.len, b.len);
    var differ: usize = 0;
    var max_abs: f32 = 0;
    for (a, b) |x, y| {
        if (x == y) continue;
        differ += 1;
        const d = @abs(x - y);
        if (d > max_abs) max_abs = d;
    }
    if (differ == 0) return false;
    std.debug.print("[S={d} {s}] {d}/{d} values differ, max abs diff {d}\n", .{ width, label, differ, a.len, max_abs });
    return true;
}

fn qwen4ReplayPrompt(xfm: *Trunk, slot: *Qwen4TestSlot, prompt: []const i32) !void {
    try qwen4PrefillNoLogits(xfm, slot, prompt[0 .. prompt.len - 1]);
    try qwen4PrefillNoLogits(xfm, slot, prompt[prompt.len - 1 ..]);
}

const GpuTop2Result = struct { id: usize, gap: f32 };

fn qwen4GpuTop2Rows(alloc: std.mem.Allocator, logits: mlx.mlx_array, rows: usize, s: mlx.mlx_stream) ![]GpuTop2Result {
    var fin = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fin);
    try mlx.check(mlx.mlx_isfinite(&fin, logits, s));
    var all_fin = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all_fin);
    try mlx.check(mlx.mlx_all(&all_fin, fin, false, s));
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, logits, -1, false, s));
    var topk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(topk);
    try mlx.check(mlx.mlx_topk_axis(&topk, logits, 2, -1, s));
    var topk32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(topk32);
    try mlx.check(mlx.mlx_astype(&topk32, topk, .float32, s));
    const arrs = [_]mlx.mlx_array{ all_fin, am, topk32 };
    const vec = mlx.mlx_vector_array_new_data(&arrs, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    var ok_fin = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok_fin, all_fin));
    try testing.expect(ok_fin);
    const ids = mlx.mlx_array_data_uint32(am) orelse return error.Unreadable;
    const vals = mlx.mlx_array_data_float32(topk32) orelse return error.Unreadable;
    const out = try alloc.alloc(GpuTop2Result, rows);
    for (0..rows) |r| {
        const a = vals[r * 2];
        const b = vals[r * 2 + 1];
        out[r] = .{ .id = ids[r], .gap = @abs(a - b) };
    }
    return out;
}

const L10VerifySlots = struct {
    solo: [2]*Qwen4TestSlot,
    group: [2]*Qwen4TestSlot,

    pub fn init(alloc: std.mem.Allocator, xfm: *Trunk, n_layers: u32, prompts: [2][]const i32) !L10VerifySlots {
        var out: L10VerifySlots = undefined;
        for (0..2) |i| {
            out.solo[i] = try Qwen4TestSlot.init(alloc, n_layers);
            out.group[i] = try Qwen4TestSlot.init(alloc, n_layers);
            try qwen4PrefillNoLogits(xfm, out.solo[i], prompts[i]);
            try qwen4CloneSlot(out.group[i], out.solo[i], xfm.s);
        }
        return out;
    }
    pub fn deinit(self: *L10VerifySlots, alloc: std.mem.Allocator) void {
        for (0..2) |i| {
            self.solo[i].deinit(alloc);
            self.group[i].deinit(alloc);
        }
    }
};

fn qwen4RowDiff(s: mlx.mlx_stream, serial: mlx.mlx_array, verify: mlx.mlx_array, width: c_int, row_index: c_int, label: []const u8) !bool {
    if (serial.ctx == null or verify.ctx == null) {
        try testing.expectEqual(serial.ctx == null, verify.ctx == null);
        return false;
    }
    const shape = mlx.getShape(verify);
    var begin: [5]c_int = @splat(0);
    var end: [5]c_int = @splat(1);
    const step: [5]c_int = @splat(1);
    @memcpy(end[0..shape.len], shape);
    if (shape.len >= 3 and shape[0] == 1 and shape[1] == width) {
        begin[1] = row_index;
        end[1] = row_index + 1;
    } else if (shape.len == 2 and shape[0] == width) {
        begin[0] = row_index;
        end[0] = row_index + 1;
    } else return error.BadTraceShape;
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_slice(&row, verify, &begin, shape.len, &end, shape.len, &step, shape.len, s));
    if (try qwen4BitsEqual(testing.allocator, serial, row, s)) return false;
    var ac = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ac);
    var bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bc);
    try mlx.check(mlx.mlx_contiguous(&ac, serial, false, s));
    try mlx.check(mlx.mlx_contiguous(&bc, row, false, s));
    const ah = try qwen4ReadF32(testing.allocator, ac, s);
    defer testing.allocator.free(ah);
    const bh = try qwen4ReadF32(testing.allocator, bc, s);
    defer testing.allocator.free(bh);
    try testing.expectEqual(ah.len, bh.len);
    var differences: usize = 0;
    var maximum: f32 = 0;
    var first: usize = 0;
    for (ah, bh, 0..) |x, y, i| {
        try testing.expect(std.math.isFinite(x) and std.math.isFinite(y));
        if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
            if (differences == 0) first = i;
            differences += 1;
            maximum = @max(maximum, @abs(x - y));
        }
    }
    if (differences == 0) return false;
    std.debug.print("{s}: {d}/{d} differ; first {d}: {d} vs {d}; max {d}\n", .{ label, differences, ah.len, first, ah[first], bh[first], maximum });
    return true;
}

const SharedQwen4Model = struct {
    dir: []u8,
    config: model_mod.ModelConfig,
    weights: model_weights.Weights,
    xfm: Trunk,
};

var shared_qwen4_models: [4]*SharedQwen4Model = undefined;
var shared_qwen4_count: usize = 0;

fn sharedQwen4Rest(w: *std.Io.Writer) bool {
    _ = w;
    for (shared_qwen4_models[0..shared_qwen4_count]) |m| {
        qwen4_state.of(&m.xfm).stream_f32 = false;
        m.xfm.spec_capture_ssm = false;
        m.xfm.resetCache() catch {};
        if (qwen4_state.ofConst(&m.xfm).mtp != null) qwen4_mtp.qwen4MtpReset(&m.xfm) catch {};
    }
    return false;
}

fn sharedQwen4Close(w: *std.Io.Writer) bool {
    _ = w;
    const a = std.heap.smp_allocator;
    while (shared_qwen4_count > 0) {
        shared_qwen4_count -= 1;
        const m = shared_qwen4_models[shared_qwen4_count];
        m.xfm.deinit();
        m.weights.deinit();
        if (m.config.ngram_table_path) |p| a.free(p);
        a.free(m.dir);
        a.destroy(m);
    }
    @import("../test_rest.zig").held = .{};
    return false;
}

pub fn sharedQwen4TestModel(model_dir: []const u8) !*Trunk {
    for (shared_qwen4_models[0..shared_qwen4_count]) |m| {
        if (std.mem.eql(u8, m.dir, model_dir)) return &m.xfm;
    }
    if (shared_qwen4_count == shared_qwen4_models.len) return error.TooManyHeldModels;
    const a = std.heap.smp_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const m = try a.create(SharedQwen4Model);
    errdefer a.destroy(m);
    m.dir = try a.dupe(u8, model_dir);
    errdefer a.free(m.dir);
    m.config = try model_parse.parseConfig(io, a, model_dir);
    errdefer if (m.config.ngram_table_path) |p| a.free(p);
    m.weights = try model_weights.loadWeights(io, a, model_dir);
    errdefer m.weights.deinit();
    model_weights.resolveWeightPrefix(&m.config, &m.weights);
    m.xfm = try Trunk.init(io, a, m.config, &m.weights);
    errdefer m.xfm.deinit();
    qwen4_hc.compileQwen4Hc(&m.xfm);
    qwen4_gdn.compileGdnGate(&m.xfm);
    m.xfm.compileMoeRouting();
    shared_qwen4_models[shared_qwen4_count] = m;
    shared_qwen4_count += 1;
    const test_rest = @import("../test_rest.zig");
    test_rest.held = .{ .holds = test_rest.held.holds, .warm_skipped = test_rest.held.warm_skipped, .rest = sharedQwen4Rest, .close = sharedQwen4Close };
    return &m.xfm;
}

/// One verify against serial ticks on a fresh pair of slots of `xfm`: the slots' state is the case's own.
fn qwen4LayerIdentityCase(xfm: *Trunk, layers: u32, capture_layers: bool, capture_hidden: bool, width: c_int, prefix: usize, row_index: c_int) !void {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const serial = try Qwen4TestSlot.init(a, layers);
    defer serial.deinit(a);
    const verify = try Qwen4TestSlot.init(a, layers);
    defer verify.deinit(a);
    const prompt = [_]i32{ 248045, 846, 198, 7734, 264, 2716, 3255, 883, 264, 11952, 6618, 310, 5984, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271 };
    const history = [_]i32{ 4413, 220, 22, 18, 19, 11, 852, 14459, 310, 381, 2512, 328, 57517, 1288, 1467, 524, 3418, 3069, 279, 12313, 36811, 948, 781, 6749, 506, 279, 41564, 13, 1946, 28970, 11, 264 };
    try serial.cache.reinit(layers, KVQuantConfig.affine(8));
    try verify.cache.reinit(layers, KVQuantConfig.affine(8));
    try qwen4ReplayPrompt(xfm, serial, &prompt);
    try qwen4CloneSlot(verify, serial, s);
    for ([_]*Qwen4TestSlot{ serial, verify }) |slot| {
        var begin: usize = 0;
        while (begin < prefix) {
            const stop = @min(prefix, begin + if (slot == serial) @as(usize, 1) else @as(usize, @intCast(width)));
            const ids = mlx.mlx_array_new_data(history[begin..stop].ptr, &.{ 1, @intCast(stop - begin) }, 2, .int32);
            defer _ = mlx.mlx_array_free(ids);
            var hidden = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hidden);
            var all = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(all);
            slot.ctx.lazy_ids = slot == verify;
            slot.ctx.capture_ssm_seq = slot == verify;
            const out = if (slot == serial) try slot.forward(xfm, history[begin..stop]) else try xfm.forwardWithCaptureAll(&slot.ctx, ids, &hidden, &all);
            defer _ = mlx.mlx_array_free(out);
            try qwen4_hc.flushDeferredPle(xfm, &slot.ctx);
            try mlx.check(mlx.mlx_array_eval(out));
            for (slot.entries) |*entry| ssmFreeSpecCapture(entry);
            begin = stop;
        }
    }
    const layer_ids = try a.alloc(u32, layers);
    defer a.free(layer_ids);
    const sa = try a.alloc(mlx.mlx_array, layer_ids.len);
    defer a.free(sa);
    const va = try a.alloc(mlx.mlx_array, layer_ids.len);
    defer a.free(va);
    for (layer_ids, sa, va, 0..) |*id, *x, *y, i| {
        id.* = @intCast(i);
        x.* = mlx.mlx_array_new();
        y.* = mlx.mlx_array_new();
    }
    defer for (sa, va) |x, y| {
        _ = mlx.mlx_array_free(x);
        _ = mlx.mlx_array_free(y);
    };
    var sc = CaptureLayers{ .ids = layer_ids, .out = sa };
    var vc = CaptureLayers{ .ids = layer_ids, .out = va };
    if (capture_layers) {
        serial.ctx.capture_layers = &sc;
        verify.ctx.capture_layers = &vc;
    }
    var st = qwen4_common.Qwen4Trace{};
    defer st.deinit();
    var vt = qwen4_common.Qwen4Trace{};
    defer vt.deinit();
    for (history[prefix..][0..@intCast(row_index)]) |token| {
        const out = try serial.forward(xfm, &.{token});
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
    }
    qwen4_common.qwen4_trace = &st;
    defer qwen4_common.qwen4_trace = null;
    const sr = try serial.forward(xfm, &.{history[prefix + @as(usize, @intCast(row_index))]});
    defer _ = mlx.mlx_array_free(sr);
    try mlx.check(mlx.mlx_array_eval(sr));
    qwen4_common.qwen4_trace = &vt;
    verify.ctx.capture_ssm_seq = true;
    verify.ctx.lazy_ids = capture_hidden;
    var hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden);
    var all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all);
    const tokens = history[prefix..][0..@intCast(width)];
    const ids = mlx.mlx_array_new_data(tokens.ptr, &[_]c_int{ 1, width }, 2, .int32);
    defer _ = mlx.mlx_array_free(ids);
    const vr = if (capture_hidden) try xfm.forwardWithCaptureAll(&verify.ctx, ids, &hidden, &all) else try verify.forward(xfm, tokens);
    defer _ = mlx.mlx_array_free(vr);
    try qwen4_hc.flushDeferredPle(xfm, &verify.ctx);
    try mlx.check(mlx.mlx_array_eval(vr));
    var mismatch = false;
    inline for (.{ "mixed_attn", "inj_attn", "attn_out", "mixed_mlp", "inj_mlp", "mlp_out", "ple_emb", "ple_out", "attn3_input", "q3_raw", "k3_raw", "v3_raw", "gate3", "attn3_out" }) |name| {
        if (try qwen4RowDiff(s, @field(st, name), @field(vt, name), width, row_index, name)) mismatch = true;
    }
    inline for (.{ "q3_rope", "k3_rope", "v3_t", "kv3_k", "kv3_v", "attn3_pre_tail" }) |name| {
        const ref = @field(st, name);
        const begin = if (comptime std.mem.startsWith(u8, name, "kv")) 0 else row_index;
        const row = try sliceAttentionSeq(s, @field(vt, name), begin, begin + mlx.getShape(ref)[2]);
        defer _ = mlx.mlx_array_free(row);
        qkvExpectBitsEqual(s, ref, row) catch {
            std.debug.print("attention stage differs: {s}\n", .{name});
            mismatch = true;
        };
    }
    if (capture_layers) for (sa, va, 0..) |x, y, i| {
        var buf: [48]u8 = undefined;
        const label = try std.fmt.bufPrint(&buf, "layer {d}", .{i});
        if (try qwen4RowDiff(s, x, y, width, row_index, label)) mismatch = true;
    };
    if (!capture_layers) for (xfm.moe_layers.?, serial.entries, verify.entries, 0..) |layer, se, *ve, i| {
        if (layer.attn != .linear) continue;
        const sequence = try logicalSsmCapture(s, ve);
        defer _ = mlx.mlx_array_free(sequence);
        const zero = mlx.mlx_array_new_int(row_index);
        defer _ = mlx.mlx_array_free(zero);
        var first = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(first);
        try mlx.check(mlx.mlx_take_axis(&first, sequence, zero, 0, s));
        qkvExpectBitsEqual(s, se.ssm_state, first) catch {
            std.debug.print("recurrent state differs: layer={d} row={d}\n", .{ i, row_index });
            mismatch = true;
        };
    };
    for (serial.cache.entries, verify.cache.entries, 0..) |se, ve, layer| {
        if (!se.initialized) continue;
        inline for (.{ "key_view", "value_view", "key_scales_view", "key_biases_view", "value_scales_view", "value_biases_view" }) |field| {
            const ref = @field(se, field);
            if (ref.ctx != null) {
                const row = try sliceAttentionSeq(s, @field(ve, field), 0, mlx.getShape(ref)[2]);
                defer _ = mlx.mlx_array_free(row);
                if (!try qsaArraysAllEqual(ref, row, s)) {
                    std.debug.print("KV prefix differs: layer={d} field={s}\n", .{ layer, field });
                    mismatch = true;
                }
            }
        }
    }
    if (try qwen4RowDiff(s, sr, vr, width, row_index, "logits")) mismatch = true;
    if (mismatch) return error.VerifyLayerRowDivergence;
}

test "qwen4 MTP head: a load that fails at any allocation frees what it took (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_parse.parseConfig(io, t.allocator, std.mem.span(model_dir));
    defer config.deinit(t.allocator);
    var weights = try model_weights.loadWeights(io, t.allocator, std.mem.span(model_dir));
    defer weights.deinit();
    model_weights.resolveWeightPrefix(&config, &weights);
    var name_buf: [256]u8 = undefined;
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var attempt_weights = try @import("../test_support.zig").cloneWeightHandles(t.allocator, &weights);
        defer attempt_weights.deinit();
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_index });
        const head = qwen4_mtp.loadQwen4Mtp(failing.allocator(), config, &attempt_weights, &name_buf, s) catch |err| {
            try t.expectEqual(error.OutOfMemory, err);
            continue;
        };
        var h = head orelse return error.SkipZigTest;
        h.deinit(failing.allocator());
        break;
    }
    try t.expect(fail_index > 0);
}

test "MTP head: N=4 mlx_equal drafts/logits vs solo, with and without a stash" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const t = std.testing;
    const allocator = t.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try t.expect(qwen4_state.ofConst(xfm).mtp != null);

    var host_ids: [32]i32 = undefined;
    for (&host_ids, 0..) |*v, i| v.* = @intCast(1 + i);
    const slot_a = try Qwen4TestSlot.init(allocator, config.num_hidden_layers);
    defer slot_a.deinit(allocator);
    const slot_b = try Qwen4TestSlot.init(allocator, config.num_hidden_layers);
    defer slot_b.deinit(allocator);
    var stream_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream_a);
    var stream_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream_b);
    qwen4_state.ctxOf(&slot_a.ctx).capture_stream_all = &stream_a;
    qwen4_state.ctxOf(&slot_b.ctx).capture_stream_all = &stream_b;
    try qwen4PrefillNoLogits(xfm, slot_a, host_ids[0..8]);
    try qwen4PrefillNoLogits(xfm, slot_b, host_ids[3..8]);

    const H = struct {
        fn row(st: mlx.mlx_stream, arr: mlx.mlx_array, at: usize) !mlx.mlx_array {
            return span(st, arr, at, 1);
        }
        fn span(st: mlx.mlx_stream, arr: mlx.mlx_array, at: usize, count: usize) !mlx.mlx_array {
            const sh = mlx.getShape(arr);
            var out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&out, arr, &[_]c_int{ 0, @intCast(at), 0 }, 3, &[_]c_int{ sh[0], @intCast(at + count), sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
            return out;
        }
        fn tok(v: i32) mlx.mlx_array {
            const sh = [_]c_int{ 1, 1 };
            var x: i32 = v;
            return mlx.mlx_array_new_data(@ptrCast(&x), &sh, 2, .int32);
        }
        fn top2(alloc: std.mem.Allocator, logits: mlx.mlx_array, st: mlx.mlx_stream) !struct { id: i32 } {
            const f = try qwen4ReadF32(alloc, logits, st);
            defer alloc.free(f);
            var b0: f32 = -std.math.inf(f32);
            var id: i32 = 0;
            for (f, 0..) |x, i| {
                if (x > b0) {
                    b0 = x;
                    id = @intCast(i);
                }
            }
            return .{ .id = id };
        }
        fn pos(st: *qwen4_mtp.Qwen4MtpState) c_int {
            return if (st.seq_offset == 0) st.pos_base else st.pos_base + @as(c_int, @intCast(st.seq_offset));
        }
    };
    const ha = try H.row(s, stream_a, 0);
    defer _ = mlx.mlx_array_free(ha);
    const hb = try H.row(s, stream_b, 0);
    defer _ = mlx.mlx_array_free(hb);
    {
        var warm = try qwen4_mtp.qwen4MtpStateNew(xfm);
        defer warm.deinit();
        // One head step: one row.
        warm.cache.bound(1);
        qwen4_qsa_state.qsaAccel(&warm.entry).end_rows = 1;
        const idw = H.tok(host_ids[1]);
        defer _ = mlx.mlx_array_free(idw);
        const o = try qwen4_mtp.qwen4MtpForwardOn(xfm, &warm, ha, idw, 1, null, .last_row);
        try mlx.check(mlx.mlx_array_eval(o.logits));
        if (o.logits.ctx != null) _ = mlx.mlx_array_free(o.logits);
        _ = mlx.mlx_array_free(o.stream);
        try mlx.check(mlx.mlx_synchronize(s));
    }

    // Rows 0 and 1 of four are what two rows run; a depth past one feeds each row's stream back, so 4 covers 2.
    const ns = [_]usize{4};
    const depths = [_]u32{3};
    for ([_]bool{ false, true }) |with_stash| {
        for (ns) |N| {
            const n_use: usize = N;
            for (depths) |depth| {
                var solo: [4]qwen4_mtp.Qwen4MtpState = undefined;
                var bat: [4]qwen4_mtp.Qwen4MtpState = undefined;
                for (0..n_use) |k| {
                    solo[k] = try qwen4_mtp.qwen4MtpStateNew(xfm);
                    bat[k] = try qwen4_mtp.qwen4MtpStateNew(xfm);
                    solo[k].pos_base = @intCast(1 + (k % 2) * 7);
                    bat[k].pos_base = solo[k].pos_base;
                    // Each head writes a row per depth step.
                    for ([_]*qwen4_mtp.Qwen4MtpState{ &solo[k], &bat[k] }) |st| {
                        st.cache.bound(depth);
                        qwen4_qsa_state.qsaAccel(&st.entry).end_rows = depth;
                    }
                }
                defer for (0..n_use) |k| {
                    solo[k].deinit();
                    bat[k].deinit();
                };
                var hs: [4]mlx.mlx_array = undefined;
                var hb2: [4]mlx.mlx_array = undefined;
                const srcs = [_]mlx.mlx_array{ ha, hb, ha, hb };
                const tok0 = [_]i32{ host_ids[1], host_ids[4], host_ids[2], host_ids[5] };
                for (0..n_use) |k| {
                    hs[k] = mlx.mlx_array_new();
                    const initial = if (with_stash) try H.span(s, if (k % 2 == 0) stream_a else stream_b, 0, 2 + k % 2) else try H.row(s, srcs[k], 0);
                    defer _ = mlx.mlx_array_free(initial);
                    try mlx.check(mlx.mlx_array_set(&hs[k], initial));
                    hb2[k] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_array_set(&hb2[k], hs[k]));
                }
                defer for (hs[0..n_use], hb2[0..n_use]) |a, c| {
                    _ = mlx.mlx_array_free(a);
                    _ = mlx.mlx_array_free(c);
                };
                var tok_s: [4]i32 = tok0;
                var tok_b: [4]i32 = tok0;
                var steps_s: [4]u32 = @splat(0);
                var steps_b: [4]u32 = @splat(0);
                var d: u32 = 0;
                while (d < depth) : (d += 1) {
                    var ids_s: [4]mlx.mlx_array = undefined;
                    var ids_b: [4]mlx.mlx_array = undefined;
                    for (0..n_use) |k| {
                        if (with_stash and d == 0) {
                            const count = 2 + k % 2;
                            const shape = [_]c_int{ 1, @intCast(count) };
                            ids_s[k] = mlx.mlx_array_new_data(host_ids[k + 1 ..][0..count].ptr, &shape, 2, .int32);
                            ids_b[k] = mlx.mlx_array_new_data(host_ids[k + 1 ..][0..count].ptr, &shape, 2, .int32);
                        } else {
                            ids_s[k] = H.tok(tok_s[k]);
                            ids_b[k] = H.tok(tok_b[k]);
                        }
                    }
                    defer for (0..n_use) |k| {
                        _ = mlx.mlx_array_free(ids_s[k]);
                        _ = mlx.mlx_array_free(ids_b[k]);
                    };
                    var solo_out: [4]qwen4_mtp.Qwen4MtpOut = undefined;
                    for (0..n_use) |k| {
                        solo_out[k] = try qwen4_mtp.qwen4MtpForwardOn(xfm, &solo[k], hs[k], ids_s[k], H.pos(&solo[k]), null, .last_row);
                    }
                    defer for (0..n_use) |k| {
                        if (solo_out[k].logits.ctx != null) _ = mlx.mlx_array_free(solo_out[k].logits);
                        _ = mlx.mlx_array_free(solo_out[k].stream);
                    };
                    var brows_buf: [4]qwen4_mtp.Qwen4MtpBatchRow = undefined;
                    for (0..n_use) |k| {
                        brows_buf[k] = .{ .st = &bat[k], .stream = hb2[k], .token_ids = ids_b[k], .pos_offset = H.pos(&bat[k]) };
                    }
                    const bout = try qwen4_mtp.qwen4MtpForwardBatched(xfm, brows_buf[0..n_use], .last_row, depth);
                    defer {
                        for (bout) |o| {
                            if (o.logits.ctx != null) _ = mlx.mlx_array_free(o.logits);
                            if (o.stream.ctx != null) _ = mlx.mlx_array_free(o.stream);
                            if (o.mixed.ctx != null) _ = mlx.mlx_array_free(o.mixed);
                        }
                        xfm.allocator.free(bout);
                    }
                    var eq_arrs: [4]mlx.mlx_array = @splat(.{ .ctx = null });
                    var id_s_arrs: [4]mlx.mlx_array = @splat(.{ .ctx = null });
                    var id_b_arrs: [4]mlx.mlx_array = @splat(.{ .ctx = null });
                    defer for (0..n_use) |k| {
                        if (eq_arrs[k].ctx != null) _ = mlx.mlx_array_free(eq_arrs[k]);
                        if (id_s_arrs[k].ctx != null) _ = mlx.mlx_array_free(id_s_arrs[k]);
                        if (id_b_arrs[k].ctx != null) _ = mlx.mlx_array_free(id_b_arrs[k]);
                    };
                    const ev = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(ev);
                    for (0..n_use) |k| {
                        eq_arrs[k] = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_array_equal(&eq_arrs[k], solo_out[k].logits, bout[k].logits, false, s));
                        id_s_arrs[k] = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_argmax_axis(&id_s_arrs[k], solo_out[k].logits, -1, false, s));
                        id_b_arrs[k] = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_argmax_axis(&id_b_arrs[k], bout[k].logits, -1, false, s));
                        _ = mlx.mlx_vector_array_append_value(ev, eq_arrs[k]);
                        _ = mlx.mlx_vector_array_append_value(ev, id_s_arrs[k]);
                        _ = mlx.mlx_vector_array_append_value(ev, id_b_arrs[k]);
                    }
                    try mlx.check(mlx.mlx_eval(ev));
                    for (0..n_use) |k| {
                        var eq_logits = false;
                        try mlx.check(mlx.mlx_array_item_bool(&eq_logits, eq_arrs[k]));
                        if (!eq_logits) {
                            const eq_stream = try qsaArraysAllEqual(solo_out[k].stream, bout[k].stream, s);
                            var row_mix = try qwen4_hc.hcRead(xfm, bout[k].stream, &qwen4_state.ofConst(xfm).mtp.?.mixer, 1, 1);
                            defer row_mix.deinit();
                            const row_logits = try xfm.lmHeadProject(row_mix.mixed, false);
                            defer _ = mlx.mlx_array_free(row_logits);
                            const eq_readout = try qsaArraysAllEqual(row_logits, bout[k].logits, s);
                            std.debug.print("[mtp mlx_equal] N={d} depth={d} step={d} row={d} logits=NE stream={} readout={}\n", .{ N, depth, d, k, eq_stream, eq_readout });
                        }
                        try t.expect(eq_logits);
                        const ts_id: i32 = @intCast((mlx.mlx_array_data_uint32(id_s_arrs[k]) orelse return error.Unreadable)[0]);
                        const tb_id: i32 = @intCast((mlx.mlx_array_data_uint32(id_b_arrs[k]) orelse return error.Unreadable)[0]);
                        try t.expectEqual(ts_id, tb_id);
                        tok_s[k] = ts_id;
                        tok_b[k] = tb_id;
                        steps_s[k] += 1;
                        steps_b[k] += 1;
                        _ = mlx.mlx_array_free(hs[k]);
                        _ = mlx.mlx_array_free(hb2[k]);
                        hs[k] = mlx.mlx_array_new();
                        hb2[k] = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_array_set(&hs[k], solo_out[k].stream));
                        try mlx.check(mlx.mlx_array_set(&hb2[k], bout[k].stream));
                    }
                }
            }
        }
    }
}

test "verify vocabulary projections preserve solo logits across request widths (MTP_LMHEAD_TEST_FILE)" {
    if (mlx.noGpuBackend() or !verifySharedHardware()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x5A4E);
    const path = std.c.getenv("MTP_LMHEAD_TEST_FILE") orelse return error.SkipZigTest;
    var weights = try model_weights.loadWeightsSingleFile(testing.allocator, std.mem.span(path));
    defer weights.deinit();
    const w = weights.get("language_model.lm_head.weight") orelse return error.MissingLmHead;
    const sc = weights.get("language_model.lm_head.scales") orelse return error.MissingLmHead;
    const bi = weights.get("language_model.lm_head.biases") orelse return error.MissingLmHead;
    const k: c_int = 2560;
    const n: c_int = 248320;
    {
        for ([_]usize{ 2, 3, 4, 8 }) |count| for ([_][8]c_int{ @splat(2), @splat(3), @splat(4), @splat(5), @splat(6), @splat(7), .{ 5, 3, 2, 4, 2, 2, 3, 3 } }) |lengths| {
            var total: c_int = 0;
            for (lengths[0..count]) |width| total += width;
            const x = try attn256RandBf16(prng.random(), &.{ 1, total, k }, s);
            defer _ = mlx.mlx_array_free(x);
            if (total > 16 or lengths[0] > 6) {
                try testing.expect((try verifyLmHeadProjection(s, x, w, sc, bi, lengths[0..count])) == null);
                continue;
            }
            const grouped = (try verifyLmHeadProjection(s, x, w, sc, bi, lengths[0..count])) orelse return error.LmHeadProjectionDeclined;
            defer _ = mlx.mlx_array_free(grouped);
            var offset: c_int = 0;
            for (lengths[0..count]) |width| {
                var row = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(row);
                try mlx.check(mlx.mlx_slice(&row, x, &.{ 0, offset, 0 }, 3, &.{ 1, offset + width, k }, 3, &.{ 1, 1, 1 }, 3, s));
                const expected = try qmatmulBits(row, w, sc, bi, 8, 64, .affine, s);
                defer _ = mlx.mlx_array_free(expected);
                var actual = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(actual);
                try mlx.check(mlx.mlx_slice(&actual, grouped, &.{ 0, offset, 0 }, 3, &.{ 1, offset + width, n }, 3, &.{ 1, 1, 1 }, 3, s));
                try testing.expect(try qsaArraysAllEqual(expected, actual, s));
                offset += width;
            }
        };
        const x = try attn256RandBf16(prng.random(), &.{ 1, 8, k }, s);
        defer _ = mlx.mlx_array_free(x);
        for ([_][]const c_int{ &.{ 1, 7 }, &.{8}, &.{ 2, 2 }, &.{ 0, 8 } }) |widths| {
            try testing.expect((try verifyLmHeadProjection(s, x, w, sc, bi, widths)) == null);
        }
        try testing.expect((try verifyLmHeadProjection(s, x, w, sc, .{}, &.{ 4, 4 })) == null);
        const wide = try attn256RandBf16(prng.random(), &.{ 1, 25, k }, s);
        defer _ = mlx.mlx_array_free(wide);
        try testing.expect((try verifyLmHeadProjection(s, wide, w, sc, bi, &.{ 5, 5, 5, 5, 5 })) == null);
        const old = verify_qmm.vqmm_mixed_plain_test_force;
        verify_qmm.vqmm_mixed_plain_test_force = true;
        defer verify_qmm.vqmm_mixed_plain_test_force = old;
        try testing.expect((try verifyLmHeadProjection(s, x, w, sc, bi, &.{ 4, 4 })) == null);
    }
}

test "qwen4 fixture vision: tower parity, pre-tile splice + M-RoPE prefill/decode, QSA mask at 3-D block positions (QWEN4_FIXTURE_VISION)" {
    // `tests/qwen4/dump_qwen4_exp_fixtures.py build|dump --vision` + the converter's
    // `--add-vision --src`. Proves, together: the tower on this arch's names,
    // the splice BEFORE the hyper-connection tile, the M-RoPE chunk tables
    // reaching attention AND the QSA indexer, and the indexer's pooled block
    // keys roped at 3-D block-start positions (the layer-3 mask is EXACT).
    const qwen_vision = @import("qwen_vision.zig");
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    const fixture_path = std.c.getenv("QWEN4_FIXTURE_VISION") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var config = try model_parse.parseConfig(io, allocator, std.mem.span(model_dir));
    defer if (config.ngram_table_path) |p| allocator.free(p);
    try testing.expect(config.qwen_vision and config.image_token_id != 0);
    var weights = try model_weights.loadWeightsWithVision(io, allocator, std.mem.span(model_dir));
    defer weights.deinit();
    model_weights.resolveWeightPrefix(&config, &weights);
    var xfm = try Trunk.init(io, allocator, config, &weights);
    defer xfm.deinit();
    try testing.expect(qwen4_state.ofConst(&xfm).model != null);
    qwen4_state.of(&xfm).stream_f32 = true;
    qwen4_hc.compileQwen4Hc(&xfm);
    qwen4_gdn.compileGdnGate(&xfm);
    xfm.compileMoeRouting();
    var qv = try qwen_vision.QwenVision.init(allocator, config, &weights);
    defer qv.deinit();

    var fx = try model_weights.loadWeightsSingleFile(allocator, std.mem.span(fixture_path));
    defer fx.deinit();
    const ids_arr = fx.get("input_ids") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(ids_arr));
    const T: usize = mlx.mlx_array_size(ids_arr);
    const ids_src = mlx.mlx_array_data_int32(ids_arr) orelse return error.Unreadable;
    const v: usize = @intCast(config.vocab_size);
    const ref_full = try qwen4ReadF32(allocator, fx.get("logits_full") orelse return error.MissingFixtureTensor, s);
    defer allocator.free(ref_full);
    const ref_last = try qwen4ReadF32(allocator, fx.get("logits_prefill_last") orelse return error.MissingFixtureTensor, s);
    defer allocator.free(ref_last);
    const ref_dec = try qwen4ReadF32(allocator, fx.get("logits_decode") orelse return error.MissingFixtureTensor, s);
    defer allocator.free(ref_dec);
    const ties = try Qwen4Ties.read(allocator, &fx, s);
    defer ties.deinit(allocator);
    const t_dec: usize = ref_dec.len / v;
    const t_pre: usize = T - t_dec;
    // Our own full-forward logits, the bar for the chunked arm below.
    const ours_full = try allocator.alloc(f32, T * v);
    defer allocator.free(ours_full);

    // [a] tower: pixel_values → post-merger rows vs the reference pooler_output.
    const grid_arr = fx.get("image_grid_thw") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(grid_arr));
    const grid = mlx.mlx_array_data_int32(grid_arr) orelse return error.Unreadable;
    const gt: u32 = @intCast(grid[0]);
    const gh: u32 = @intCast(grid[1]);
    const gw: u32 = @intCast(grid[2]);
    const px = fx.get("pixel_values") orelse return error.MissingFixtureTensor;
    const emb = try qv.forward(px, gh, gw); // [1, N/merge², out_hidden]
    defer _ = mlx.mlx_array_free(emb);
    const ref_emb = try qwen4ReadF32(allocator, fx.get("image_embeds") orelse return error.MissingFixtureTensor, s);
    defer allocator.free(ref_emb);
    const our_emb = try qwen4ReadF32(allocator, emb, s);
    defer allocator.free(our_emb);
    try testing.expectEqual(ref_emb.len, our_emb.len);
    const hid: usize = @intCast(config.qv_out_hidden);
    const n_img: usize = ref_emb.len / hid;
    const re = qwen4CompareRows(our_emb, ref_emb, n_img, hid);
    errdefer std.debug.print("[qwen4 fixture vision] tower {d}x{d}x{d} -> {d} rows: min row cos {d:.5}\n", .{ gt, gh, gw, n_img, re.min_cos });
    try testing.expect(re.min_cos > 0.99);

    // [b] 3-D positions: our get_rope_index == the reference table + delta.
    const ref_pos_arr = fx.get("position_ids") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(ref_pos_arr));
    const ref_pos = mlx.mlx_array_data_int32(ref_pos_arr) orelse return error.Unreadable;
    const ref_delta_arr = fx.get("rope_delta") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(ref_delta_arr));
    const ref_delta = (mlx.mlx_array_data_int32(ref_delta_arr) orelse return error.Unreadable)[0];
    const host_ids = try allocator.alloc(u32, T);
    defer allocator.free(host_ids);
    for (0..T) |i| host_ids[i] = @intCast(ids_src[i]);
    const grids = [_]mrope.ImageGrid{.{ .t = gt, .h = gh, .w = gw }};
    var ri = try mrope.getRopeIndex(allocator, host_ids, &grids, &.{}, config.image_token_id, config.video_token_id, config.vision_start_token_id, config.qv_merge);
    defer ri.deinit();
    try testing.expectEqual(ref_delta, ri.delta);
    const pos_flat = try allocator.alloc(i32, 3 * T);
    defer allocator.free(pos_flat);
    for (0..3) |axis| for (0..T) |i| {
        pos_flat[axis * T + i] = ri.pos[axis][i];
        try testing.expectEqual(ref_pos[axis * T + i], ri.pos[axis][i]);
    };
    var n_pad_total: usize = 0;
    for (host_ids) |t| {
        if (t == config.image_token_id) n_pad_total += 1;
    }
    try testing.expectEqual(n_img, n_pad_total);

    // [c] one full-prompt forward: streams, final logits, layer-3 QSA mask EXACT.
    {
        const shape = [_]c_int{ 1, @intCast(T) };
        const ids = mlx.mlx_array_new_data(@ptrCast(ids_src), &shape, 2, .int32);
        defer _ = mlx.mlx_array_free(ids);
        var ctx = xfm.defaultCtx();
        ctx.vision_embeddings = emb;
        qwen4_state.ctxOf(&ctx).mrope_pos = pos_flat;
        qwen4_state.ctxOf(&ctx).mrope_total = T;
        qwen4_state.ctxOf(&ctx).mrope_delta = ri.delta;
        var trace: qwen4_common.Qwen4Trace = .{};
        defer trace.deinit();
        qwen4_common.qwen4_trace = &trace;
        defer qwen4_common.qwen4_trace = null;
        const logits = try xfm.forwardWith(&ctx, ids);
        defer _ = mlx.mlx_array_free(logits);
        // The reference's own cos/sin table [T, rope_dims] vs our chunk build.
        if (fx.get("rope_cos")) |ref_cos_arr| {
            const ref_cos = try qwen4ReadF32(allocator, ref_cos_arr, s);
            defer allocator.free(ref_cos);
            const ours_cs = try xfm.mropeCosSinAt(.{ .pos = pos_flat, .total = T, .delta = ri.delta }, 0, 1, T, .float32);
            defer _ = mlx.mlx_array_free(ours_cs.cos);
            defer _ = mlx.mlx_array_free(ours_cs.sin);
            const our_cos = try qwen4ReadF32(allocator, ours_cs.cos, s);
            defer allocator.free(our_cos);
            try testing.expectEqual(ref_cos.len, our_cos.len);
            var max_d: f32 = 0;
            for (ref_cos, our_cos) |a, b| max_d = @max(max_d, @abs(a - b));
            errdefer std.debug.print("[qwen4 fixture vision] M-RoPE cos table vs reference: max |d| {e:.3}\n", .{max_d});
            try testing.expect(max_d < 1e-4);
        }
        // The mask is the direct guard for the pooled-key angles: a scalar
        // rope on the image blocks picks different blocks.
        const ref_mask = try qwen4ReadF32(allocator, fx.get("l3_qsa_mask") orelse return error.MissingFixtureTensor, s);
        defer allocator.free(ref_mask);
        try testing.expect(trace.qsa_mask.ctx != null);
        const our_mask = try qwen4ReadF32(allocator, trace.qsa_mask, s);
        defer allocator.free(our_mask);
        try testing.expectEqual(ref_mask.len, our_mask.len);
        var mask_bad: usize = 0;
        var mask_tied_rows: usize = 0;
        for (0..T) |row| {
            if (ties.rowTied(row)) {
                mask_tied_rows += 1;
                continue;
            }
            for (0..T) |c| {
                if (ref_mask[row * T + c] != our_mask[row * T + c]) mask_bad += 1;
            }
        }
        errdefer std.debug.print("[qwen4 fixture vision] layer-3 QSA mask: {d} mismatched over {d} decisive rows ({d} acquitted)\n", .{ mask_bad, T - mask_tied_rows, mask_tied_rows });
        try testing.expect(mask_tied_rows < T / 2);
        try testing.expectEqual(@as(usize, 0), mask_bad);
        const ours = try qwen4ReadF32(allocator, logits, s);
        defer allocator.free(ours);
        try testing.expectEqual(T * v, ours.len);
        @memcpy(ours_full, ours);
        const r = qwen4CompareTied("logits", ours, ref_full, T, v, 0, ties);
        errdefer std.debug.print("[qwen4 fixture vision] full prefill T={d}: min cos {d:.5} ({d} rows acquitted) argmax {d}/{d} decisive rows\n", .{ T, r.min_cos, r.tied, r.agree, r.decisive });
        try testing.expect(r.min_cos > 0.995);
        // A k < E fixture (`build --topk`) ties in most trunk rows across
        // every MoE layer; its selection coverage is the MTP head's ONE
        // MoE layer (decisive floor above). k = E fixtures keep the T/2 floor.
        try testing.expect(r.decisive >= (if (ties.route_gap != null) @as(usize, 2) else T / 2) and r.agree == r.decisive);
    }

    // [d] fresh state: prefill in TWO chunks split inside the image span
    // (`vision_splice_offset` + pooled block keys built across chunks), then
    // decode past the table (positions abs + delta) vs the reference.
    {
        var cache = try KVCache.init(allocator, config.num_hidden_layers);
        defer cache.deinit();
        var off: usize = 0;
        const entries = try allocator.alloc(SSMCacheEntry, config.num_hidden_layers);
        defer allocator.free(entries);
        for (entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        defer for (entries) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        };
        var ctx: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &off, .ssm_entries = entries, .capture_hidden = null, .vision_embeddings = emb };
        qwen4_state.ctxOf(&ctx).mrope_pos = pos_flat;
        qwen4_state.ctxOf(&ctx).mrope_total = T;
        qwen4_state.ctxOf(&ctx).mrope_delta = ri.delta;
        var first_pad: usize = 0;
        while (first_pad < T and host_ids[first_pad] != config.image_token_id) first_pad += 1;
        const t1: usize = first_pad + n_img / 2;
        try testing.expect(t1 < t_pre);
        const c1 = mlx.mlx_array_new_data(@ptrCast(ids_src), &[_]c_int{ 1, @intCast(t1) }, 2, .int32);
        defer _ = mlx.mlx_array_free(c1);
        const l1 = try xfm.forwardWith(&ctx, c1);
        _ = mlx.mlx_array_free(l1);
        ctx.vision_splice_offset = t1 - first_pad;
        const c2 = mlx.mlx_array_new_data(@ptrCast(ids_src + t1), &[_]c_int{ 1, @intCast(t_pre - t1) }, 2, .int32);
        defer _ = mlx.mlx_array_free(c2);
        const plog = try xfm.forwardWith(&ctx, c2);
        defer _ = mlx.mlx_array_free(plog);
        ctx.vision_splice_offset = 0;
        const pours = try qwen4ReadF32(allocator, plog, s);
        defer allocator.free(pours);
        // The chunking invariant is OUR full forward: the split lands inside
        // the image and the last row may be a reference near-tie, but chunked
        // == unchunked is ours to keep (chunk-boundary rounding only).
        const last = pours[(t_pre - t1 - 1) * v ..][0..v];
        const rself = qwen4CompareRows(last, ours_full[(t_pre - 1) * v ..][0..v], 1, v);
        const rp = qwen4CompareTied("prefill-last", last, ref_last, 1, v, t_pre - 1, ties);
        errdefer std.debug.print("[qwen4 fixture vision] chunked prefill {d}+{d}: last-row cos vs our full forward {d:.5}, vs reference {d:.5}\n", .{ t1, t_pre - t1, rself.min_cos, rp.min_cos });
        try testing.expect(rself.min_cos > 0.999);
        try testing.expect(rp.min_cos > 0.995);

        var dec: Qwen4TiedCmp = .{ .min_cos = 1.0, .agree = 0, .decisive = 0, .tied = 0 };
        for (0..t_dec) |k| {
            const dshape = [_]c_int{ 1, 1 };
            const did = mlx.mlx_array_new_data(@ptrCast(ids_src + t_pre + k), &dshape, 2, .int32);
            defer _ = mlx.mlx_array_free(did);
            const dlog = try xfm.forwardWith(&ctx, did);
            defer _ = mlx.mlx_array_free(dlog);
            const dours = try qwen4ReadF32(allocator, dlog, s);
            defer allocator.free(dours);
            const rd = qwen4CompareTied("decode", dours, ref_dec[k * v ..][0..v], 1, v, t_pre + k, ties);
            if (rd.min_cos < dec.min_cos) dec.min_cos = rd.min_cos;
            dec.agree += rd.agree;
            dec.decisive += rd.decisive;
            dec.tied += rd.tied;
        }
        errdefer std.debug.print("[qwen4 fixture vision] decode x{d}: min cos {d:.5} ({d} acquitted) argmax {d}/{d} decisive rows\n", .{ t_dec, dec.min_cos, dec.tied, dec.agree, dec.decisive });
        try testing.expect(dec.min_cos > 0.995);
        try testing.expect(dec.decisive >= (if (ties.route_gap != null) @as(usize, 0) else 2) and dec.agree == dec.decisive);
    }
}

test "qwen4 fixture bf16: residual streams track a bf16 reference (QWEN4_FIXTURE_BF16)" {
    // `tests/qwen4/dump_qwen4_exp_fixtures.py` with QWEN4_REF_DTYPE=bf16. The shipped
    // checkpoint runs bf16 residual streams; against the f32 fixture that path
    // reads 0.905 at the logits (bf16 rounding compounds through the tiny
    // random model), against a bf16 reference the streams agree to 0.9998.
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    const fixture_path = std.c.getenv("QWEN4_FIXTURE_BF16") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_parse.parseConfig(io, allocator, std.mem.span(model_dir));
    defer if (config.ngram_table_path) |p| allocator.free(p);
    var weights = try model_weights.loadWeights(io, allocator, std.mem.span(model_dir));
    defer weights.deinit();
    model_weights.resolveWeightPrefix(&config, &weights);
    var xfm = try Trunk.init(io, allocator, config, &weights);
    defer xfm.deinit();
    qwen4_hc.compileQwen4Hc(&xfm);
    qwen4_gdn.compileGdnGate(&xfm);
    xfm.compileMoeRouting();
    var fx = try model_weights.loadWeightsSingleFile(allocator, std.mem.span(fixture_path));
    defer fx.deinit();
    const ids_arr = fx.get("input_ids") orelse return error.MissingFixtureTensor;
    const ids_shape = mlx.getShape(ids_arr);
    const T: usize = @intCast(ids_shape[ids_shape.len - 1]);
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    const tshape = [_]c_int{ 1, @intCast(T) };
    try mlx.check(mlx.mlx_reshape(&ids, ids_arr, &tshape, 2, s));

    var ctx = xfm.defaultCtx();
    const n_layers: usize = config.num_hidden_layers;
    const cap_ids = try allocator.alloc(u32, n_layers);
    defer allocator.free(cap_ids);
    const cap_out = try allocator.alloc(mlx.mlx_array, n_layers);
    defer allocator.free(cap_out);
    for (0..n_layers) |i| {
        cap_ids[i] = @intCast(i);
        cap_out[i] = mlx.mlx_array_new();
    }
    defer for (cap_out) |o| {
        _ = mlx.mlx_array_free(o);
    };
    var cap_layers: CaptureLayers = .{ .ids = cap_ids, .out = cap_out };
    ctx.capture_layers = &cap_layers;
    const logits = try xfm.forwardWith(&ctx, ids);
    defer _ = mlx.mlx_array_free(logits);
    var checked: usize = 0;
    for (1..n_layers) |i| {
        var nb: [32]u8 = undefined;
        const key = std.fmt.bufPrint(&nb, "stream_{d}", .{i}) catch unreachable;
        const ref = fx.get(key) orelse continue;
        const ref_h = try qwen4ReadF32(allocator, ref, s);
        defer allocator.free(ref_h);
        const our_h = try qwen4ReadF32(allocator, cap_out[i - 1], s);
        defer allocator.free(our_h);
        if (our_h.len != ref_h.len) continue;
        const rc = qwen4CompareRows(our_h, ref_h, T, ref_h.len / T);
        errdefer std.debug.print("[qwen4 fixture bf16] after layer {d}: min row cos {d:.5}\n", .{ i - 1, rc.min_cos });
        try testing.expect(rc.min_cos > 0.999);
        checked += 1;
    }
    try testing.expect(checked >= n_layers - 2);
}

test "qwen4 fixture bf16 streamed experts are bit-identical to resident experts" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    const source_dir = std.c.getenv("QWEN4_TEST_HF_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    try qwen4StreamedResidentFixtureParity(std.testing.allocator, std.testing.io, std.mem.span(model_dir), std.mem.span(source_dir));
}

test "qwen4 hc_mean capture is the mean of the four HC streams at the layer output (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;

    const hc: usize = 4;
    const hidden: usize = @intCast(config.hidden_size);
    const prompt = [_]i32{ 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000 };
    // Layers 5 and 15 of the served 48; a smaller pack (the tiny fixture's 8) takes its own last two.
    const n_layers: u32 = config.num_hidden_layers;
    const layer_ids = [_]u32{ @min(5, n_layers - 2), @min(15, n_layers - 1) };
    var raw_out = [_]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    var mean_out = [_]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (raw_out ++ mean_out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    inline for (.{ &raw_out, &mean_out }, .{ 0, hc }) |outs, mean_streams| {
        const slot = try Qwen4TestSlot.init(allocator, config.num_hidden_layers);
        defer slot.deinit(allocator);
        var cl: CaptureLayers = .{ .ids = &layer_ids, .out = outs, .hc_mean = mean_streams };
        slot.ctx.capture_layers = &cl;
        try qwen4PrefillNoLogits(xfm, slot, &prompt);
    }
    for (raw_out, mean_out) |raw_arr, mean_arr| {
        const raw = try qwen4ReadF32(allocator, raw_arr, s);
        defer allocator.free(raw);
        const got = try qwen4ReadF32(allocator, mean_arr, s);
        defer allocator.free(got);
        try testing.expectEqual(prompt.len * hc * hidden, raw.len);
        try testing.expectEqual(prompt.len * hidden, got.len);
        var worst: f32 = 0;
        for (0..prompt.len) |row| {
            for (0..hidden) |c| {
                var acc: f32 = 0;
                for (0..hc) |k| acc += raw[(row * hc + k) * hidden + c];
                const want = acc / @as(f32, hc);
                const err = @abs(got[row * hidden + c] - want) / @max(1.0, @abs(want));
                worst = @max(worst, err);
            }
        }
        // bf16 output of an f32-accumulated mean of bf16 streams.
        try testing.expect(worst < 0.01);
    }
}

test "qwen4 batched decode: one forwardMoeBatchedDecode tick == two serial ticks (GDN + PLE history + QSA keys/mask)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    const fixture_path = std.c.getenv("QWEN4_FIXTURE") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_forward.supportsBatchedGdnDecode(xfm));
    qwen4_state.of(xfm).stream_f32 = true;
    defer qwen4_state.of(xfm).stream_f32 = false;

    var fx = try model_weights.loadWeightsSingleFile(allocator, std.mem.span(fixture_path));
    defer fx.deinit();
    const ids_arr = fx.get("input_ids") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(ids_arr));
    const T: usize = mlx.mlx_array_size(ids_arr);
    const ids = (mlx.mlx_array_data_int32(ids_arr) orelse return error.Unreadable)[0..T];
    const v: usize = @intCast(config.vocab_size);
    const n_layers = config.num_hidden_layers;

    // Two prompts of DIFFERENT length (pads the shorter slot's KV) whose
    // continuations run every slot past the indexer budget.
    const pa: usize = T / 2;
    const pb: usize = pa - 3;
    const K: usize = T - pa;
    const a_ids = ids[0 .. pa + K];
    const b_ids = ids[3 .. 3 + pb + K];

    const a_s = try Qwen4TestSlot.init(allocator, n_layers);
    defer a_s.deinit(allocator);
    const b_s = try Qwen4TestSlot.init(allocator, n_layers);
    defer b_s.deinit(allocator);
    const a_b = try Qwen4TestSlot.init(allocator, n_layers);
    defer a_b.deinit(allocator);
    const b_b = try Qwen4TestSlot.init(allocator, n_layers);
    defer b_b.deinit(allocator);
    _ = mlx.mlx_array_free(try a_s.forward(xfm, a_ids[0..pa]));
    _ = mlx.mlx_array_free(try b_s.forward(xfm, b_ids[0..pb]));
    _ = mlx.mlx_array_free(try a_b.forward(xfm, a_ids[0..pa]));
    _ = mlx.mlx_array_free(try b_b.forward(xfm, b_ids[0..pb]));

    var min_cos: f64 = 1.0;
    var checked: usize = 0;
    var agreed: usize = 0;
    for (0..K) |k| {
        const ta = a_ids[pa + k];
        const tb = b_ids[pb + k];
        const la = try a_s.forward(xfm, &.{ta});
        defer _ = mlx.mlx_array_free(la);
        const lb = try b_s.forward(xfm, &.{tb});
        defer _ = mlx.mlx_array_free(lb);

        const ctxs = [_]*ForwardCtx{ &a_b.ctx, &b_b.ctx };
        const offs = [_]u32{ @intCast(a_b.off), @intCast(b_b.off) };
        const out = try qwen4_forward.forwardMoeBatchedDecode(xfm, &.{ @intCast(ta), @intCast(tb) }, &ctxs, &offs, null);
        defer {
            for (out) |o| _ = mlx.mlx_array_free(o);
            xfm.allocator.free(out);
        }
        // The scheduler advances each slot's own position after the tick.
        a_b.off += 1;
        b_b.off += 1;
        try testing.expectEqual(a_s.off, a_b.off);
        try testing.expectEqual(b_s.off, b_b.off);

        inline for (.{ la, lb }, .{ out[0], out[1] }) |ser, bat| {
            const sh = try qwen4ReadF32(allocator, ser, s);
            defer allocator.free(sh);
            const bh = try qwen4ReadF32(allocator, bat, s);
            defer allocator.free(bh);
            try testing.expectEqual(sh.len, bh.len);
            const rc = qwen4CompareRows(sh, bh, 1, v);
            if (rc.min_cos < min_cos) min_cos = rc.min_cos;
            // argmax must agree wherever the serial top-2 is decisive (3%).
            var top: f32 = -std.math.inf(f32);
            var second: f32 = -std.math.inf(f32);
            for (sh) |x| {
                if (x > top) {
                    second = top;
                    top = x;
                } else if (x > second) second = x;
            }
            if (@abs(top - second) > 0.03 * @abs(top)) {
                checked += 1;
                agreed += rc.argmax_agree;
            }
        }
        // Per-slot state moved identically: PLE history, QSA key rows, pooled blocks.
        for (0..n_layers) |l| {
            inline for (.{ .{ a_s, a_b }, .{ b_s, b_b } }) |pair| {
                const es = &pair[0].entries[l];
                const eb = &pair[1].entries[l];
                try testing.expectEqual(es.ple_prev_valid, eb.ple_prev_valid);
                try testing.expectEqualSlices(u32, &es.ple_prev, &eb.ple_prev);
                try testing.expectEqual(qwen4Rows(es.aux_state), qwen4Rows(ssmLiveAux(eb)));
                try testing.expectEqual(qwen4Rows(es.qsa_pooled), qwen4Rows(eb.qsa_pooled));
            }
        }
    }
    errdefer std.debug.print("[qwen4 batched] {d} ticks x 2 slots: min cos {d:.5}, argmax {d}/{d} decisive rows\n", .{ K, min_cos, agreed, checked });
    try testing.expect(min_cos > 0.995);
    try testing.expect(checked >= 2 and agreed == checked);
    // Both slots crossed the budget: the batched QSA mask path ran.
    var pooled = false;
    for (b_b.entries) |*e| if (e.qsa_pooled.ctx != null) {
        pooled = true;
    };
    try testing.expect(pooled);
}

// The cut pack's trunk is affine, the tiny's a trellis bank: each joins its rows through its own kernels.
test "qwen4 per-row batched decode == solo ticks bit for bit (ragged KV, join/leave, M-RoPE; QWEN4_TEST_MODEL, QWEN4_STQ_TINY)" {
    try mlx.requireGpu();
    var ran = false;
    for ([_][*:0]const u8{ "QWEN4_TEST_MODEL", "QWEN4_STQ_TINY" }) |env| {
        const model_dir = std.c.getenv(env) orelse continue;
        ran = true;
        errdefer std.debug.print("[qwen4 rows] fixture {s}\n", .{env});
        try perRowDecodeEqualsSolo(model_dir);
    }
    if (!ran) return error.SkipZigTest;
}

fn perRowDecodeEqualsSolo(model_dir: [*:0]const u8) !void {
    const old_path = diagEnvOn("QWEN4_ROWS_OLD");
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_forward.supportsBatchedQwen4Rows(xfm));
    const n_layers = config.num_hidden_layers;

    // Each slot past the indexer budget, at a distinct length of its own.
    const base: usize = @as(usize, @intCast(config.indexer_budget)) + 16;
    const lens = [_]usize{ base + 40, base + 80, base + 20, base + 4 };
    const mrope_slot = 3;
    const delta: i32 = -3;
    const mrope_len = lens[mrope_slot];
    const table = try allocator.alloc(i32, 3 * mrope_len);
    defer allocator.free(table);
    for (0..3) |axis| for (0..mrope_len) |i| {
        table[axis * mrope_len + i] = @intCast(i);
    };
    var solo: [4]*Qwen4TestSlot = undefined;
    var batch: [4]*Qwen4TestSlot = undefined;
    var made: usize = 0;
    defer for (0..made) |i| {
        solo[i].deinit(allocator);
        batch[i].deinit(allocator);
    };
    const prompt = try allocator.alloc(i32, base + 80);
    defer allocator.free(prompt);
    // Share the `base`-token prefix across non-M-RoPE slots 0..2 and give each slot its own unique tail,
    // keeping ragged KV lengths past the indexer budget while avoiding redundant 2k-token prefills.
    var shared_prefix: ?*Qwen4TestSlot = null;
    defer if (shared_prefix) |sp| sp.deinit(allocator);
    {
        var x: u64 = 0x9e3779b97f4a7c15;
        for (prompt[0..base]) |*id| {
            x = x *% 6364136223846793005 +% 1442695040888963407;
            id.* = @intCast(1000 + (x >> 33) % 100000);
        }
        shared_prefix = try Qwen4TestSlot.initWith(allocator, n_layers, KVQuantConfig.affine(8));
        try qwen4PrefillNoLogits(xfm, shared_prefix.?, prompt[0..base]);
    }
    for (0..4) |slot| {
        solo[slot] = try Qwen4TestSlot.initWith(allocator, n_layers, KVQuantConfig.affine(8));
        batch[slot] = try Qwen4TestSlot.initWith(allocator, n_layers, KVQuantConfig.affine(8));
        made += 1;
        if (slot == mrope_slot) {
            var x: u64 = 0x9e3779b97f4a7c15 +% slot;
            for (prompt[0..lens[slot]]) |*id| {
                x = x *% 6364136223846793005 +% 1442695040888963407;
                id.* = @intCast(1000 + (x >> 33) % 100000);
            }
            qwen4_state.ctxOf(&solo[slot].ctx).mrope_pos = table;
            qwen4_state.ctxOf(&solo[slot].ctx).mrope_total = mrope_len;
            try qwen4PrefillNoLogits(xfm, solo[slot], prompt[0..lens[slot]]);
            qwen4_state.ctxOf(&solo[slot].ctx).mrope_delta = delta;
        } else {
            try qwen4CloneSlot(solo[slot], shared_prefix.?, s);
            var x: u64 = 0x9e3779b97f4a7c15 +% slot;
            const tail_len = lens[slot] - base;
            for (prompt[base .. base + tail_len]) |*id| {
                x = x *% 6364136223846793005 +% 1442695040888963407;
                id.* = @intCast(1000 + (x >> 33) % 100000);
            }
            try qwen4PrefillNoLogits(xfm, solo[slot], prompt[base .. base + tail_len]);
        }

        // Clone KV and SSM/QSA state from `solo` instead of running a duplicate prefill.
        try qwen4CloneSlot(batch[slot], solo[slot], s);
        if (slot == mrope_slot) {
            qwen4_state.ctxOf(&batch[slot].ctx).mrope_pos = table;
            qwen4_state.ctxOf(&batch[slot].ctx).mrope_total = mrope_len;
            qwen4_state.ctxOf(&batch[slot].ctx).mrope_delta = delta;
        }
    }

    const joined0 = qwen4_common.trellis_rows_joined;
    const shared0 = trunk.mtp_verify_shared_rows_calls;
    // Slots 0 and 1 run together, 2 joins, 0 leaves as 3 joins, 2 is cancelled, 0 comes back.
    const active = [_][]const usize{
        &.{ 0, 1 }, &.{ 0, 1, 2 }, &.{ 1, 2, 3 }, &.{ 1, 3 }, &.{ 0, 1, 3 }, &.{ 0, 1, 2, 3 },
    };
    var mismatched: usize = 0;
    for (active, 0..) |set, tick| {
        var ctxs: [4]*ForwardCtx = undefined;
        var toks: [4]u32 = undefined;
        var offs: [4]u32 = undefined;
        for (set, 0..) |slot, i| {
            ctxs[i] = &batch[slot].ctx;
            toks[i] = @intCast(5000 + (slot * 131 + tick * 17) % 90000);
            offs[i] = @intCast(batch[slot].off);
        }
        const out = if (old_path)
            try qwen4_forward.forwardMoeBatchedDecode(xfm, toks[0..set.len], ctxs[0..set.len], offs[0..set.len], null)
        else
            try qwen4_forward.forwardQwen4DecodeRows(xfm, toks[0..set.len], ctxs[0..set.len], null);
        defer {
            for (out) |o| _ = mlx.mlx_array_free(o);
            xfm.allocator.free(out);
        }
        var refs: [4]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (0..set.len) |i| if (refs[i].ctx != null) {
            _ = mlx.mlx_array_free(refs[i]);
        };
        var flags: [4]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (0..set.len) |i| if (flags[i].ctx != null) {
            _ = mlx.mlx_array_free(flags[i]);
        };
        for (set, 0..) |slot, i| {
            if (old_path) batch[slot].off += 1;
            const id: i32 = @intCast(toks[i]);
            refs[i] = try solo[slot].forward(xfm, &.{id});
            flags[i] = try qwen4BitEqualFlag(s, refs[i], out[i]);
            try testing.expectEqual(solo[slot].off, batch[slot].off);
        }
        const fvec = mlx.mlx_vector_array_new_data(&flags, set.len);
        defer _ = mlx.mlx_vector_array_free(fvec);
        try mlx.check(mlx.mlx_eval(fvec));
        for (set, 0..) |slot, i| {
            var ok = false;
            try mlx.check(mlx.mlx_array_item_bool(&ok, flags[i]));
            if (!ok) {
                mismatched += 1;
                std.debug.print("[qwen4 rows] tick {d} slot {d} (rows {d}): logits differ\n", .{ tick, slot, set.len });
            }
        }
    }
    try testing.expectEqual(@as(usize, 0), mismatched);
    if (old_path) return;
    // A trellis trunk's projections and shared expert ran once over the joined rows, not once a row.
    if (config.trunk_quant != null) {
        try testing.expect(qwen4_common.trellis_rows_joined > joined0);
        try testing.expect(trunk.mtp_verify_shared_rows_calls > shared0);
    }

    var state_flags: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (state_flags.items) |f| _ = mlx.mlx_array_free(f);
        state_flags.deinit(allocator);
    }
    for (0..4) |slot| {
        for (0..n_layers) |l| {
            const es = &solo[slot].entries[l];
            const eb = &batch[slot].entries[l];
            try testing.expectEqual(es.ple_prev_valid, eb.ple_prev_valid);
            try testing.expectEqualSlices(u32, &es.ple_prev, &eb.ple_prev);
            inline for (.{ "conv_state", "ssm_state", "aux_state", "qsa_pooled" }) |field| {
                const a_arr = @field(es, field);
                const b_arr = @field(eb, field);
                if (a_arr.ctx == null or b_arr.ctx == null) {
                    try testing.expectEqual(a_arr.ctx == null, b_arr.ctx == null);
                } else {
                    try state_flags.append(allocator, try qwen4BitEqualFlag(s, a_arr, b_arr));
                }
            }
            if (xfm.moe_layers.?[l].attn == .full) {
                var ds = try solo[slot].cache.denseView(@intCast(l), s);
                defer ds.deinit();
                var db = try batch[slot].cache.denseView(@intCast(l), s);
                defer db.deinit();
                try state_flags.append(allocator, try qwen4BitEqualFlag(s, ds.k, db.k));
                try state_flags.append(allocator, try qwen4BitEqualFlag(s, ds.v, db.v));
                // Evaluate while `ds`/`db` views are live.
                try testing.expect(try qwen4EvalFlags(state_flags.items));
                for (state_flags.items) |f| _ = mlx.mlx_array_free(f);
                state_flags.clearRetainingCapacity();
            }
        }
    }
    try testing.expect(try qwen4EvalFlags(state_flags.items));
}

test "qwen4 deferred PLE: pipelined decode AND MTP verify widths match the direct forward (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    // The profiler's synchronizing lap fills the leaf inside the build, so a
    // deferral test has nothing left to observe under it.
    if (diagEnvOn("QWEN4_PROFILE_FWD")) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_state.ofConst(xfm).model != null);

    const State = struct {
        cache: KVCache,
        off: usize = 0,
        entries: []SSMCacheEntry,
        pub fn init(a: std.mem.Allocator, n_layers: u32) !@This() {
            const entries = try a.alloc(SSMCacheEntry, n_layers);
            for (entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = test_request_end }) };
            var cache = try KVCache.init(a, n_layers);
            cache.bound(test_request_end);
            return .{ .cache = cache, .entries = entries };
        }
        pub fn deinit(self: *@This(), a: std.mem.Allocator) void {
            for (self.entries) |*e| {
                _ = mlx.mlx_array_free(e.conv_state);
                _ = mlx.mlx_array_free(e.ssm_state);
                ssmFreeQsaState(e);
            }
            a.free(self.entries);
            self.cache.deinit();
        }
        fn ctx(self: *@This()) ForwardCtx {
            return .{ .cache = &self.cache, .moe_seq_offset = &self.off, .ssm_entries = self.entries, .capture_hidden = null, .vision_embeddings = null };
        }
    };
    var direct = try State.init(allocator, config.num_hidden_layers);
    defer direct.deinit(allocator);
    var deferred = try State.init(allocator, config.num_hidden_layers);
    defer deferred.deinit(allocator);
    var dctx = direct.ctx();
    var lctx = deferred.ctx();

    const prompt = [_]i32{ 5, 17, 42, 9, 23, 8, 31, 2 };
    const pshape = [_]c_int{ 1, prompt.len };
    {
        const pids = mlx.mlx_array_new_data(&prompt, &pshape, 2, .int32);
        defer _ = mlx.mlx_array_free(pids);
        dctx.skip_lm_head = true;
        defer dctx.skip_lm_head = false;
        const l = try xfm.forwardWith(&dctx, pids);
        try mlx.check(mlx.mlx_array_eval(l));
        _ = mlx.mlx_array_free(l);
    }
    {
        var kv = try direct.cache.snapshot();
        defer kv.deinit();
        try deferred.cache.restore(&kv);
        deferred.cache.bound(direct.cache.end_tokens);
        deferred.off = direct.off;
        for (direct.entries, deferred.entries) |*se, *de| {
            var snap = ssmSnapshot(se, s);
            defer ssmSnapshotDeinit(&snap);
            try ssmRestore(de, &snap, s);
            qwen4_qsa_state.qsaAccel(de).end_rows = qwen4_qsa_state.qsaAccelConst(se).end_rows;
        }
    }

    // Two decode steps: the deferred arm builds on an unfilled leaf, then
    // fills it before eval. Both steps must match bit for bit (the second one
    // proves the n-gram history advanced at flush time).
    const steps = [_]i32{ 11, 4 };
    for (steps) |tok| {
        const dshape = [_]c_int{ 1, 1 };
        const did = mlx.mlx_array_new_data(&tok, &dshape, 2, .int32);
        defer _ = mlx.mlx_array_free(did);
        const dl = try xfm.forwardWith(&dctx, did);
        defer _ = mlx.mlx_array_free(dl);

        lctx.lazy_ids = true;
        const ll = try xfm.forwardWith(&lctx, did);
        defer _ = mlx.mlx_array_free(ll);
        lctx.lazy_ids = false;
        try testing.expect(qwen4_state.ctxOfConst(&lctx).ple_pending != null);
        try qwen4_hc.flushDeferredPle(xfm, &lctx);
        try testing.expect(qwen4_state.ctxOfConst(&lctx).ple_pending == null);

        try testing.expect(try qwen4BitsEqual(allocator, dl, ll, s));
    }

    // Verify-width arm: an MTP round builds `[1, 1+m]` over a chain of LAZY
    // drafts with per-position SSM capture on. Deferred must match eager in
    // logits AND in the rollback state the capture leaves behind — the PLE
    // layer's own conv capture runs later in the same forward and keys on
    // `spec_ple_len`, which the deferred gather has not written yet.
    {
        const rows = [_]i32{ 13, 6, 27, 3, 19, 40, 12 };
        for ([_]usize{ 4, 7 }) |w| {
            const vshape = [_]c_int{ 1, @intCast(w) };
            const vids = mlx.mlx_array_new_data(&rows, &vshape, 2, .int32);
            defer _ = mlx.mlx_array_free(vids);

            dctx.capture_ssm_seq = true;
            const dl = try xfm.forwardWith(&dctx, vids);
            defer _ = mlx.mlx_array_free(dl);
            dctx.capture_ssm_seq = false;

            lctx.capture_ssm_seq = true;
            lctx.lazy_ids = true;
            const ll = try xfm.forwardWith(&lctx, vids);
            defer _ = mlx.mlx_array_free(ll);
            lctx.lazy_ids = false;
            lctx.capture_ssm_seq = false;
            try testing.expect(qwen4_state.ctxOfConst(&lctx).ple_pending != null);
            try qwen4_hc.flushDeferredPle(xfm, &lctx);
            try testing.expect(qwen4_state.ctxOfConst(&lctx).ple_pending == null);

            try testing.expect(try qwen4BitsEqual(allocator, dl, ll, s));

            var saw_ple = false;
            for (direct.entries, deferred.entries) |*de, *le| {
                try testing.expectEqual(de.spec_ple_len, le.spec_ple_len);
                try testing.expectEqual(de.ple_prev_valid, le.ple_prev_valid);
                try testing.expectEqualSlices(u32, &de.ple_prev, &le.ple_prev);
                // A deferred gather that never claimed the slot leaves this
                // null while eager holds a capture: `ssmRollbackFromCapture`
                // would then silently take the non-PLE branch.
                try testing.expectEqual(de.spec_ple_input.ctx == null, le.spec_ple_input.ctx == null);
                if (de.spec_ple_len > 0) {
                    saw_ple = true;
                    try testing.expect(de.spec_ple_len >= @as(u32, @intCast(w)));
                    const n: usize = de.spec_ple_len;
                    try testing.expectEqualSlices(u32, de.spec_ple_tokens[0..n], le.spec_ple_tokens[0..n]);
                    try testing.expect(de.spec_ple_input.ctx != null);
                }
            }
            try testing.expect(saw_ple);
            for (direct.entries) |*e| ssmFreeSpecCapture(e);
            for (deferred.entries) |*e| ssmFreeSpecCapture(e);
        }
    }

    // Load-bearing arm: an unflushed leaf is NOT the direct forward.
    {
        const tok: i32 = 7;
        const dshape = [_]c_int{ 1, 1 };
        const did = mlx.mlx_array_new_data(&tok, &dshape, 2, .int32);
        defer _ = mlx.mlx_array_free(did);
        const dl = try xfm.forwardWith(&dctx, did);
        defer _ = mlx.mlx_array_free(dl);
        lctx.lazy_ids = true;
        const ll = try xfm.forwardWith(&lctx, did);
        defer _ = mlx.mlx_array_free(ll);
        lctx.lazy_ids = false;
        const same = try qwen4BitsEqual(allocator, dl, ll, s);
        qwen4_hc.discardDeferredPle(xfm, &lctx);
        try testing.expect(!same);
    }
}

test "qwen4 deferred PLE: the captured hidden the MTP head reads matches the eager capture (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_state.ofConst(xfm).model != null);

    const eager = try Qwen4TestSlot.init(allocator, config.num_hidden_layers);
    defer eager.deinit(allocator);
    const lazy = try Qwen4TestSlot.init(allocator, config.num_hidden_layers);
    defer lazy.deinit(allocator);

    const prompt = [_]i32{ 5, 17, 42, 9, 23, 8, 31, 2 };
    for ([_]*Qwen4TestSlot{ eager, lazy }) |sl| {
        const l = try sl.forward(xfm, &prompt);
        defer _ = mlx.mlx_array_free(l);
        try mlx.check(mlx.mlx_array_eval(l));
    }

    // A prefill-width chunk (past the eval cadence, which evaluates the stream
    // mid-layer-loop) and a verify build (per-position SSM capture on, the
    // shape an MTP round runs). Both captures feed the MTP head.
    var rows: [40]i32 = undefined;
    for (&rows, 0..) |*r, i| r.* = @intCast(3 + (i * 37) % 900);
    var mismatched = false;
    for ([_]struct { w: usize, ssm: bool }{ .{ .w = 4, .ssm = true }, .{ .w = 40, .ssm = false } }) |arm| {
        const shape = [_]c_int{ 1, @intCast(arm.w) };
        const ids = mlx.mlx_array_new_data(&rows, &shape, 2, .int32);
        defer _ = mlx.mlx_array_free(ids);

        var e_last = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e_last);
        var e_all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e_all);
        eager.ctx.capture_ssm_seq = arm.ssm;
        const e_logits = try xfm.forwardWithCaptureAll(&eager.ctx, ids, &e_last, &e_all);
        defer _ = mlx.mlx_array_free(e_logits);
        eager.ctx.capture_ssm_seq = false;
        try testing.expect(qwen4_state.ctxOfConst(&eager.ctx).ple_pending == null);

        var d_last = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d_last);
        var d_all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d_all);
        lazy.ctx.capture_ssm_seq = arm.ssm;
        lazy.ctx.lazy_ids = true;
        const d_logits = try xfm.forwardWithCaptureAll(&lazy.ctx, ids, &d_last, &d_all);
        defer _ = mlx.mlx_array_free(d_logits);
        lazy.ctx.lazy_ids = false;
        lazy.ctx.capture_ssm_seq = false;
        // Filled by an eval inside the build or here: either way the capture
        // must not be holding the zero leaf.
        try qwen4_hc.flushDeferredPle(xfm, &lazy.ctx);
        try testing.expect(qwen4_state.ctxOfConst(&lazy.ctx).ple_pending == null);

        for ([_]struct { e: mlx.mlx_array, d: mlx.mlx_array, label: []const u8 }{
            .{ .e = e_logits, .d = d_logits, .label = "logits" },
            .{ .e = e_all, .d = d_all, .label = "hidden all" },
            .{ .e = e_last, .d = d_last, .label = "hidden last" },
        }) |cmp| {
            const a = try qwen4ReadF32(allocator, cmp.e, s);
            defer allocator.free(a);
            const b = try qwen4ReadF32(allocator, cmp.d, s);
            defer allocator.free(b);
            if (try captureMismatch(a, b, arm.w, cmp.label)) mismatched = true;
        }
        for (eager.entries) |*e| ssmFreeSpecCapture(e);
        for (lazy.entries) |*e| ssmFreeSpecCapture(e);
    }
    if (mismatched) return error.DeferredPleCaptureMismatch;
}

test "qwen4 grow to the reservation before the prefill keeps greedy logits bit-identical (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_state.ofConst(xfm).model != null);

    const grown = try Qwen4TestSlot.init(allocator, config.num_hidden_layers);
    defer grown.deinit(allocator);
    const lazy = try Qwen4TestSlot.init(allocator, config.num_hidden_layers);
    defer lazy.deinit(allocator);

    // The warm shape: the prompt's buffers hold 256 rows, the reservation 1024. One slot grows
    // before the next chunk; the other at the decode step past 256.
    const prompt = [_]i32{ 5, 17, 42, 9, 23, 8, 31, 2 };
    try qwen4PrefillNoLogits(xfm, grown, &prompt);
    try qwen4CloneSlot(lazy, grown, s);
    grown.cache.reserve(1024);
    lazy.cache.reserve(1024);
    try grown.cache.growToReservation(s);
    for (grown.cache.entries) |*e| {
        if (e.initialized and !e.ringed) try testing.expect(KVCache.bufferCapacity(e.keys.array) >= 1024);
    }

    // A chunk to 248 rows, inside the lazy slot's 256, then decode steps past them: the lazy slot grows at step 9.
    var chunk: [240]i32 = undefined;
    for (&chunk, 0..) |*r, i| r.* = @intCast(3 + (i * 37) % 900);
    var ids: []const i32 = &chunk;
    var next: [1]i32 = undefined;
    var step: usize = 0;
    while (step < 17) : (step += 1) {
        const g = try grown.forward(xfm, ids);
        defer _ = mlx.mlx_array_free(g);
        const l = try lazy.forward(xfm, ids);
        defer _ = mlx.mlx_array_free(l);
        const eq = try qwen4BitEqualFlag(s, g, l);
        defer _ = mlx.mlx_array_free(eq);
        const sh = mlx.getShape(g);
        var last_row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(last_row);
        try mlx.check(mlx.mlx_slice(&last_row, g, &[_]c_int{ 0, sh[1] - 1, 0 }, 3, &[_]c_int{ 1, sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var am = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(am);
        try mlx.check(mlx.mlx_argmax_axis(&am, last_row, -1, false, s));
        const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ eq, am }, 2);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
        var ok = false;
        try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
        try testing.expect(ok);
        next[0] = @intCast((mlx.mlx_array_data_uint32(am) orelse return error.Unreadable)[0]);
        ids = &next;
    }
}

test "qwen4 MTP verify token values equal serial ticks without near-tie acquittals (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const stream = mlx.gpuStream();
    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_state.ofConst(xfm).model != null);
    const prompt = [_]i32{ 248045, 846, 198, 7734, 264, 2716, 3255, 883, 264, 11952, 6618, 310, 5984, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271 };
    const prefix_len = if (std.c.getenv("QWEN4_TEST_PREFIX_TOKENS")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else 0;
    const replay_prompt = try a.alloc(i32, prefix_len + prompt.len);
    defer a.free(replay_prompt);
    for (replay_prompt[0..prefix_len], 0..) |*token, i| token.* = prompt[3 + i % 10];
    @memcpy(replay_prompt[prefix_len..], &prompt);
    const continuation = [_]i32{ 4413, 220, 22, 18, 19, 11, 852, 14459, 310, 381, 2512, 328, 57517, 1288, 1467, 524, 3418, 3069, 279, 12313, 36811, 948, 781, 6749 };
    var mismatch = false;
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8) }) |kv| {
        const base_slot = try Qwen4TestSlot.init(a, config.num_hidden_layers);
        defer base_slot.deinit(a);
        try base_slot.cache.reinit(config.num_hidden_layers, kv);
        try qwen4ReplayPrompt(xfm, base_slot, replay_prompt);
        const serial = try Qwen4TestSlot.init(a, config.num_hidden_layers);
        defer serial.deinit(a);
        try serial.cache.reinit(config.num_hidden_layers, kv);
        try qwen4CloneSlot(serial, base_slot, stream);
        var expected: [continuation.len]usize = undefined;
        var gaps: [continuation.len]f32 = undefined;
        for (continuation, 0..) |token, row| {
            const out = try serial.forward(xfm, &.{token});
            defer _ = mlx.mlx_array_free(out);
            const tops = try qwen4GpuTop2Rows(a, out, 1, stream);
            defer a.free(tops);
            expected[row] = tops[0].id;
            gaps[row] = tops[0].gap;
        }
        // The narrowest group, an odd middle one and the widest.
        for ([_]usize{ 2, 5, 8 }) |width| {
            const verify = try Qwen4TestSlot.init(a, config.num_hidden_layers);
            defer verify.deinit(a);
            try verify.cache.reinit(config.num_hidden_layers, kv);
            try qwen4CloneSlot(verify, base_slot, stream);
            var begin: usize = 0;
            var reported: usize = 0;
            while (begin < continuation.len) {
                const end = @min(begin + width, continuation.len);
                const rows = end - begin;
                const ids = mlx.mlx_array_new_data(continuation[begin..end].ptr, &[_]c_int{ 1, @intCast(rows) }, 2, .int32);
                defer _ = mlx.mlx_array_free(ids);
                var hidden = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(hidden);
                var all = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(all);
                verify.ctx.lazy_ids = true;
                verify.ctx.capture_ssm_seq = true;
                const out = try xfm.forwardWithCaptureAll(&verify.ctx, ids, &hidden, &all);
                defer _ = mlx.mlx_array_free(out);
                try qwen4_hc.flushDeferredPle(xfm, &verify.ctx);
                const tops = try qwen4GpuTop2Rows(a, out, rows, stream);
                defer a.free(tops);
                for (0..rows) |row| {
                    const got = tops[row];
                    const position = begin + row;
                    if (expected[position] != got.id) {
                        mismatch = true;
                        if (reported < 3) std.debug.print("MTP value divergence: kv={d} width={d} token={d} serial={d} verify={d} serial_gap={d} verify_gap={d}\n", .{ kv.bits, width, position, expected[position], got.id, gaps[position], got.gap });
                        reported += 1;
                    }
                }
                for (verify.entries) |*entry| ssmFreeSpecCapture(entry);
                begin = end;
            }
        }
    }
    if (mismatch) return error.MtpSerialTokenDivergence;
}

test "batched PLE defer engages at N=2 and matches eager at S=1 and S=4, with the decode ladder off and on" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_state.ofConst(xfm).model != null);
    qwen4_state.of(xfm).stream_f32 = true;
    defer qwen4_state.of(xfm).stream_f32 = false;

    const ladder_default = qwen4_state.ofConst(xfm).decode_async_ladder;
    try testing.expect(ladder_default != 0);
    defer qwen4_state.of(xfm).decode_async_ladder = ladder_default;
    const n_layers = config.num_hidden_layers;
    const prompt_a = [_]i32{ 5, 17, 42, 9, 23, 8, 31, 2 };
    const prompt_b = [_]i32{ 11, 4, 19, 7, 28, 3 };
    const base_a = try Qwen4TestSlot.init(allocator, n_layers);
    defer base_a.deinit(allocator);
    const base_b = try Qwen4TestSlot.init(allocator, n_layers);
    defer base_b.deinit(allocator);
    try qwen4PrefillNoLogits(xfm, base_a, &prompt_a);
    try qwen4PrefillNoLogits(xfm, base_b, &prompt_b);

    // The decode ladder (one-row steps only) fills a pending PLE leaf at its first step past the PLE layer: with it
    // on, a decode step's deferral ends filled and a verify's stays pending; the bytes match eager either way.
    for ([_]bool{ false, true }) |ladder| {
        qwen4_state.of(xfm).decode_async_ladder = if (ladder) ladder_default else 0;
        const a_e = try Qwen4TestSlot.init(allocator, n_layers);
        defer a_e.deinit(allocator);
        const b_e = try Qwen4TestSlot.init(allocator, n_layers);
        defer b_e.deinit(allocator);
        const a_d = try Qwen4TestSlot.init(allocator, n_layers);
        defer a_d.deinit(allocator);
        const b_d = try Qwen4TestSlot.init(allocator, n_layers);
        defer b_d.deinit(allocator);
        try qwen4CloneSlot(a_e, base_a, s);
        try qwen4CloneSlot(b_e, base_b, s);
        try qwen4CloneSlot(a_d, base_a, s);
        try qwen4CloneSlot(b_d, base_b, s);

        const widths = [_]c_int{ 1, 4 };
        const decode_ids = [_]i32{ 13, 6 };
        const verify_ids = [_]i32{ 13, 6, 27, 3, 19, 40, 12, 8 };
        for (widths) |w| {
            const ids: []const i32 = if (w == 1) &decode_ids else &verify_ids;
            const capture = w > 1;
            const eager_slots = [_]*Qwen4TestSlot{ a_e, b_e };
            const defer_slots = [_]*Qwen4TestSlot{ a_d, b_d };
            const eager = try qwen4BatchedPleForward(xfm, &eager_slots, ids, w, capture, false, true);
            defer _ = mlx.mlx_array_free(eager.logits);
            try testing.expect(!eager.pending);
            const deferred = try qwen4BatchedPleForward(xfm, &defer_slots, ids, w, capture, true, true);
            defer _ = mlx.mlx_array_free(deferred.logits);
            try testing.expectEqual(!(ladder and w == 1), deferred.pending);
            try testing.expect(try qwen4BitsEqual(allocator, eager.logits, deferred.logits, s));
            for (a_e.entries, a_d.entries) |*ee, *de| {
                try testing.expectEqual(ee.ple_prev_valid, de.ple_prev_valid);
                try testing.expectEqualSlices(u32, &ee.ple_prev, &de.ple_prev);
                try testing.expectEqual(ee.spec_ple_len, de.spec_ple_len);
                const n: usize = ee.spec_ple_len;
                try testing.expectEqualSlices(u32, ee.spec_ple_tokens[0..n], de.spec_ple_tokens[0..n]);
            }
            for (b_e.entries, b_d.entries) |*ee, *de| {
                try testing.expectEqual(ee.ple_prev_valid, de.ple_prev_valid);
                try testing.expectEqualSlices(u32, &ee.ple_prev, &de.ple_prev);
                try testing.expectEqual(ee.spec_ple_len, de.spec_ple_len);
                const n: usize = ee.spec_ple_len;
                try testing.expectEqualSlices(u32, ee.spec_ple_tokens[0..n], de.spec_ple_tokens[0..n]);
            }
            if (capture) {
                const acc: u32 = 1;
                const vl: u32 = @intCast(w);
                for (a_e.entries, a_d.entries) |*ee, *de| {
                    try ssmRollbackFromCapture(ee, acc, vl, s);
                    try ssmRollbackFromCapture(de, acc, vl, s);
                    try testing.expectEqualSlices(u32, &ee.ple_prev, &de.ple_prev);
                }
                for (b_e.entries, b_d.entries) |*ee, *de| {
                    try ssmRollbackFromCapture(ee, acc, vl, s);
                    try ssmRollbackFromCapture(de, acc, vl, s);
                    try testing.expectEqualSlices(u32, &ee.ple_prev, &de.ple_prev);
                }
                for (a_e.entries) |*e| ssmFreeSpecCapture(e);
                for (b_e.entries) |*e| ssmFreeSpecCapture(e);
                for (a_d.entries) |*e| ssmFreeSpecCapture(e);
                for (b_d.entries) |*e| ssmFreeSpecCapture(e);
            }
        }
    }
}

test "qwen4 fixture: full prefill, chunked prefill + decode past the QSA budget match the HF reference" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    const fixture_path = std.c.getenv("QWEN4_FIXTURE") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_state.ofConst(xfm).model != null);
    // A `build --yarn` pack carries `rope_type: "yarn"` in its config: the same
    // fixture then measures the context extension end to end (attention, QSA
    // indexer, M-RoPE table, MTP head) at positions past the trained window.
    // Red probe: the YaRN fixture against the no-YaRN pack (same weights)
    // fails at the first check (MTP head cos 0.971 vs the 0.995 bar).
    try testing.expectEqual(config.rope_yarn, xfm.yarnActive());
    // The fixture renders the reference in f32; run our streams in f32 too so
    // the bar measures the math. The shipped bf16 path is pinned by the
    // `qwen4 fixture bf16` test below (streams vs a bf16 reference) — a tiny
    // random model's final logits are chaotic between any two bf16 renderings.
    qwen4_state.of(xfm).stream_f32 = true;
    defer qwen4_state.of(xfm).stream_f32 = false;

    var fx = try model_weights.loadWeightsSingleFile(allocator, std.mem.span(fixture_path));
    defer fx.deinit();
    const ids_arr = fx.get("input_ids") orelse return error.MissingFixtureTensor;
    const ref_full = try qwen4ReadF32(allocator, fx.get("logits_full") orelse return error.MissingFixtureTensor, s);
    defer allocator.free(ref_full);
    const ref_last = try qwen4ReadF32(allocator, fx.get("logits_prefill_last") orelse return error.MissingFixtureTensor, s);
    defer allocator.free(ref_last);
    const ref_dec = try qwen4ReadF32(allocator, fx.get("logits_decode") orelse return error.MissingFixtureTensor, s);
    defer allocator.free(ref_dec);
    const ties = try Qwen4Ties.read(allocator, &fx, s);
    defer ties.deinit(allocator);
    try mlx.check(mlx.mlx_array_eval(ids_arr));
    const T: usize = mlx.mlx_array_size(ids_arr);
    const ids_src = mlx.mlx_array_data_int32(ids_arr) orelse return error.Unreadable;
    const v: usize = @intCast(config.vocab_size);
    const t_dec: usize = ref_dec.len / v;
    const t_pre: usize = T - t_dec;

    // [1] one full-prompt forward.
    {
        const shape = [_]c_int{ 1, @intCast(T) };
        const ids = mlx.mlx_array_new_data(@ptrCast(ids_src), &shape, 2, .int32);
        defer _ = mlx.mlx_array_free(ids);
        var ctx = xfm.defaultCtx();
        var stream_all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stream_all);
        qwen4_state.ctxOf(&ctx).capture_stream_all = &stream_all;
        if (fx.get("l1_ngram_ids")) |ref_ids_arr| {
            const st = qwen4_state.ofConst(xfm).model.?;
            var f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f);
            try mlx.check(mlx.mlx_astype(&f, ref_ids_arr, .int32, s));
            try mlx.check(mlx.mlx_array_eval(f));
            const ref_ids = mlx.mlx_array_data_int32(f) orelse return error.Unreadable;
            const nh: usize = st.hash.n_heads;
            const host_ids = try allocator.alloc(u32, T);
            defer allocator.free(host_ids);
            for (0..T) |i| host_ids[i] = @intCast(ids_src[i]);
            const rows = try allocator.alloc(i64, T * nh);
            defer allocator.free(rows);
            var prev: [8]u32 = @splat(st.hash.eos);
            st.hash.rowIds(prev[0 .. st.hash.ngram_size - 1], host_ids, rows);
            for (0..T * nh) |i| try testing.expectEqual(@as(i64, ref_ids[i]), rows[i]);
        }
        const logits = try xfm.forwardWith(&ctx, ids);
        defer _ = mlx.mlx_array_free(logits);
        // MTP head: stream rows 0..T-2 + tokens 1..T-1 at positions 1.. → logits for 2..T.
        if (fx.get("mtp_logits")) |ref_mtp_arr| if (qwen4_state.ofConst(xfm).mtp != null) {
            const ref_mtp = try qwen4ReadF32(allocator, ref_mtp_arr, s);
            defer allocator.free(ref_mtp);
            const tm: c_int = @intCast(T - 1);
            var stream_prev = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(stream_prev);
            const st_shape = mlx.getShape(stream_all);
            try mlx.check(mlx.mlx_slice(&stream_prev, stream_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, tm, st_shape[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            const tshape = [_]c_int{ 1, tm };
            const next_ids = mlx.mlx_array_new_data(@ptrCast(ids_src + 1), &tshape, 2, .int32);
            defer _ = mlx.mlx_array_free(next_ids);
            try qwen4_mtp.qwen4MtpReset(xfm);
            const mo = try qwen4_mtp.qwen4MtpForward(xfm, stream_prev, next_ids, 1, null, .all_rows);
            defer _ = mlx.mlx_array_free(mo.logits);
            defer _ = mlx.mlx_array_free(mo.stream);
            const ours_m = try qwen4ReadF32(allocator, mo.logits, s);
            defer allocator.free(ours_m);
            // The head's own router ties are acquitted by its own margins.
            const head_ties = Qwen4Ties{
                .qsa_gap = null,
                .route_gap = if (fx.get("mtp_route_gap")) |g| try qwen4ReadF32(allocator, g, s) else null,
                .logit_margin = null,
            };
            defer head_ties.deinit(allocator);
            const rm = qwen4CompareTied("mtp", ours_m, ref_mtp, T - 1, v, 0, head_ties);
            errdefer std.debug.print("[qwen4 fixture] MTP head T-1={d}: min cos {d:.5} ({d} rows acquitted) argmax {d}/{d} decisive rows\n", .{ T - 1, rm.min_cos, rm.tied, rm.agree, rm.decisive });
            try testing.expect(rm.min_cos > 0.995);
            try testing.expect(rm.decisive >= (T - 1) / 2);
        };
        const ours = try qwen4ReadF32(allocator, logits, s);
        defer allocator.free(ours);
        try testing.expectEqual(T * v, ours.len);
        const r = qwen4CompareTied("logits", ours, ref_full, T, v, 0, ties);
        errdefer std.debug.print("[qwen4 fixture] full prefill T={d}: min cos {d:.5} ({d} rows acquitted) argmax {d}/{d} decisive rows\n", .{ T, r.min_cos, r.tied, r.agree, r.decisive });
        try testing.expect(r.min_cos > 0.995);
        // A k < E fixture (`build --topk`) ties in most trunk rows across
        // every MoE layer; its selection coverage is the MTP head's ONE
        // MoE layer (decisive floor above). k = E fixtures keep the T/2 floor.
        try testing.expect(r.decisive >= (if (ties.route_gap != null) @as(usize, 2) else T / 2) and r.agree == r.decisive);
    }

    // [2] fresh state: prefill the first t_pre tokens, then decode one at a
    // time past the indexer budget (the sparse mask + key history path).
    {
        var cache = try KVCache.init(allocator, config.num_hidden_layers);
        defer cache.deinit();
        var off: usize = 0;
        const entries = try allocator.alloc(SSMCacheEntry, config.num_hidden_layers);
        defer allocator.free(entries);
        for (entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        defer for (entries) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        };
        var ctx: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &off, .ssm_entries = entries, .capture_hidden = null, .vision_embeddings = null };

        const pshape = [_]c_int{ 1, @intCast(t_pre) };
        const pids = mlx.mlx_array_new_data(@ptrCast(ids_src), &pshape, 2, .int32);
        defer _ = mlx.mlx_array_free(pids);
        const plog = try xfm.forwardWith(&ctx, pids);
        defer _ = mlx.mlx_array_free(plog);
        const pours = try qwen4ReadF32(allocator, plog, s);
        defer allocator.free(pours);
        const rp = qwen4CompareTied("prefill-last", pours[(t_pre - 1) * v ..], ref_last, 1, v, t_pre - 1, ties);
        errdefer std.debug.print("[qwen4 fixture] prefill {d}: last-row cos {d:.5}\n", .{ t_pre, rp.min_cos });
        try testing.expect(rp.min_cos > 0.995);

        var dec: Qwen4TiedCmp = .{ .min_cos = 1.0, .agree = 0, .decisive = 0, .tied = 0 };
        for (0..t_dec) |k| {
            const dshape = [_]c_int{ 1, 1 };
            const did = mlx.mlx_array_new_data(@ptrCast(ids_src + t_pre + k), &dshape, 2, .int32);
            defer _ = mlx.mlx_array_free(did);
            const dlog = try xfm.forwardWith(&ctx, did);
            defer _ = mlx.mlx_array_free(dlog);
            const dours = try qwen4ReadF32(allocator, dlog, s);
            defer allocator.free(dours);
            const rd = qwen4CompareTied("decode", dours, ref_dec[k * v ..][0..v], 1, v, t_pre + k, ties);
            if (rd.min_cos < dec.min_cos) dec.min_cos = rd.min_cos;
            dec.agree += rd.agree;
            dec.decisive += rd.decisive;
            dec.tied += rd.tied;
        }
        errdefer std.debug.print("[qwen4 fixture] decode x{d}: min cos {d:.5} ({d} acquitted) argmax {d}/{d} decisive rows\n", .{ t_dec, dec.min_cos, dec.tied, dec.agree, dec.decisive });
        try testing.expect(dec.min_cos > 0.995);
        try testing.expect(dec.decisive >= (if (ties.route_gap != null) @as(usize, 0) else 2) and dec.agree == dec.decisive);
    }

    // [3] spec-verify rollback: prefill P, a CAPTURING verify of 4 tokens,
    // roll back to 1 accepted (GDN state + PLE window/tokens + QSA key
    // histories), continue 4 tokens — must match a fresh forward.
    {
        const P: usize = 10;
        const VL: usize = 4;
        const ACC: u32 = 1;
        const cont: usize = 4;
        var cache = try KVCache.init(allocator, config.num_hidden_layers);
        defer cache.deinit();
        var off: usize = 0;
        const entries = try allocator.alloc(SSMCacheEntry, config.num_hidden_layers);
        defer allocator.free(entries);
        for (entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        defer for (entries) |*e| {
            ssmFreeSpecCapture(e);
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        };
        var ctx: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &off, .ssm_entries = entries, .capture_hidden = null, .vision_embeddings = null };
        const pids = mlx.mlx_array_new_data(@ptrCast(ids_src), &[_]c_int{ 1, @intCast(P) }, 2, .int32);
        defer _ = mlx.mlx_array_free(pids);
        _ = mlx.mlx_array_free(try xfm.forwardWith(&ctx, pids));
        const kv_step_snap = cache.step;
        ctx.capture_ssm_seq = true;
        const vids = mlx.mlx_array_new_data(@ptrCast(ids_src + P), &[_]c_int{ 1, @intCast(VL) }, 2, .int32);
        defer _ = mlx.mlx_array_free(vids);
        _ = mlx.mlx_array_free(try xfm.forwardWith(&ctx, vids));
        ctx.capture_ssm_seq = false;
        try cache.truncate(P + 1 + ACC, s);
        cache.step = kv_step_snap;
        for (entries) |*e| try ssmRollbackFromCapture(e, ACC, @intCast(VL), s);
        for (entries) |*e| ssmFreeSpecCapture(e);
        off = P + 1 + ACC;
        const kept = P + 1 + ACC;
        const cids = mlx.mlx_array_new_data(@ptrCast(ids_src + kept), &[_]c_int{ 1, @intCast(cont) }, 2, .int32);
        defer _ = mlx.mlx_array_free(cids);
        const clog = try xfm.forwardWith(&ctx, cids);
        defer _ = mlx.mlx_array_free(clog);
        const ours_c = try qwen4ReadF32(allocator, clog, s);
        defer allocator.free(ours_c);

        var cache2 = try KVCache.init(allocator, config.num_hidden_layers);
        defer cache2.deinit();
        var off2: usize = 0;
        const entries2 = try allocator.alloc(SSMCacheEntry, config.num_hidden_layers);
        defer allocator.free(entries2);
        for (entries2) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        defer for (entries2) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        };
        var ctx2: ForwardCtx = .{ .cache = &cache2, .moe_seq_offset = &off2, .ssm_entries = entries2, .capture_hidden = null, .vision_embeddings = null };
        const fids = mlx.mlx_array_new_data(@ptrCast(ids_src), &[_]c_int{ 1, @intCast(kept + cont) }, 2, .int32);
        defer _ = mlx.mlx_array_free(fids);
        const flog = try xfm.forwardWith(&ctx2, fids);
        defer _ = mlx.mlx_array_free(flog);
        const fresh = try qwen4ReadF32(allocator, flog, s);
        defer allocator.free(fresh);
        const rr = qwen4CompareRows(ours_c, fresh[kept * v ..], cont, v);
        errdefer std.debug.print("[qwen4 fixture] rollback (P={d}, verify {d}, accept {d}, +{d}): min cos {d:.5} argmax {d}/{d}\n", .{ P, VL, ACC, cont, rr.min_cos, rr.argmax_agree, rr.rows });
        try testing.expect(rr.min_cos > 0.999);
        try testing.expect(rr.argmax_agree == rr.rows);
    }

    // [4] cross-round MTP head bookkeeping (mirrors mtpChainBuild / Phase 5a
    // stash / consume-time truncate): prefill history, two rounds of
    // draft → verify(capture) → accept a → trunk rollback → stash, then the
    // third round's merged (stash ++ t1) head forward must match a fresh head
    // over the full committed rows. Head KV + aux keys + pooled blocks all
    // ride qwen4MtpTruncate.
    if (qwen4_state.ofConst(xfm).mtp != null) {
        const P: usize = 8;
        const M: usize = 2; // drafts per round
        const accs = [_]u32{ 1, 0 };
        const H = struct {
            fn rows(st: mlx.mlx_stream, arr: mlx.mlx_array, from: usize, to: usize) !mlx.mlx_array {
                const sh = mlx.getShape(arr);
                var out = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&out, arr, &[_]c_int{ 0, @intCast(from), 0 }, 3, &[_]c_int{ sh[0], @intCast(to), sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
                return out;
            }
            fn cat(st: mlx.mlx_stream, parts: []const mlx.mlx_array) !mlx.mlx_array {
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                for (parts) |p| _ = mlx.mlx_vector_array_append_value(vec, p);
                var out = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, st));
                return out;
            }
            fn ids(vals: []const i32) mlx.mlx_array {
                const sh = [_]c_int{ 1, @intCast(vals.len) };
                return mlx.mlx_array_new_data(@ptrCast(vals.ptr), &sh, 2, .int32);
            }
            fn argmaxLast(alloc: std.mem.Allocator, logits: mlx.mlx_array, st: mlx.mlx_stream, vv: usize) !i32 {
                const f = try qwen4ReadF32(alloc, logits, st);
                defer alloc.free(f);
                const row = f[f.len - vv ..];
                var best: usize = 0;
                for (row, 0..) |x, i| if (x > row[best]) {
                    best = i;
                };
                return @intCast(best);
            }
        };
        // Trunk: prefill P with the pre-mixer stream captured.
        var cache = try KVCache.init(allocator, config.num_hidden_layers);
        defer cache.deinit();
        var off: usize = 0;
        const entries = try allocator.alloc(SSMCacheEntry, config.num_hidden_layers);
        defer allocator.free(entries);
        for (entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        defer for (entries) |*e| {
            ssmFreeSpecCapture(e);
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        };
        var ctx: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &off, .ssm_entries = entries, .capture_hidden = null, .vision_embeddings = null };
        var h_all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h_all);
        ctx.capture_hidden_all = &h_all;
        const pids = H.ids(ids_src[0..P]);
        defer _ = mlx.mlx_array_free(pids);
        _ = mlx.mlx_array_free(try xfm.forwardWith(&ctx, pids));

        // Head history like the prefill chunk loop: rows (h[j], id[j+1]),
        // j < P-1, at position 1 (the last prompt row is round 1's job).
        try qwen4_mtp.qwen4MtpReset(xfm);
        {
            const hp = try H.rows(s, h_all, 0, P - 1);
            defer _ = mlx.mlx_array_free(hp);
            const tp = H.ids(ids_src[1..P]);
            defer _ = mlx.mlx_array_free(tp);
            const o = try qwen4_mtp.qwen4MtpForward(xfm, hp, tp, 1, null, .all_rows);
            _ = mlx.mlx_array_free(o.logits);
            _ = mlx.mlx_array_free(o.stream);
        }
        // Committed rows for the fresh-head replay: hidden + token per row.
        var fresh_h: std.ArrayList(mlx.mlx_array) = .empty;
        defer {
            for (fresh_h.items) |a| _ = mlx.mlx_array_free(a);
            fresh_h.deinit(allocator);
        }
        var fresh_ids: std.ArrayList(i32) = .empty;
        defer fresh_ids.deinit(allocator);
        try fresh_h.append(allocator, try H.rows(s, h_all, 0, P - 1));
        try fresh_ids.appendSlice(allocator, ids_src[1..P]);

        var last_hidden = try H.rows(s, h_all, P - 1, P);
        defer _ = mlx.mlx_array_free(last_hidden);
        var t1: i32 = ids_src[P];
        var next_free: usize = P + 1; // fixture ids handed out as "sampled" tokens
        var stash_ids: std.ArrayList(i32) = .empty;
        defer stash_ids.deinit(allocator);
        var stash_h: ?mlx.mlx_array = null;
        defer if (stash_h) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var stash_off0: usize = 0;
        var off0: usize = qwen4_state.ofConst(xfm).mtp.?.seq_offset;
        var last_logits: mlx.mlx_array = .{ .ctx = null };
        defer if (last_logits.ctx != null) {
            _ = mlx.mlx_array_free(last_logits);
        };

        for (accs, 0..) |acc, round| {
            // Chain build (i = 0 merges the pending stash; i > 0 chains the
            // head's own stream).
            var drafts: [M]i32 = undefined;
            var h_chain: ?mlx.mlx_array = null;
            defer if (h_chain) |a| {
                _ = mlx.mlx_array_free(a);
            };
            for (0..M) |i| {
                const prev_tok: i32 = if (i == 0) t1 else drafts[i - 1];
                const o = if (i == 0 and stash_h != null) blk: {
                    try qwen4_mtp.qwen4MtpTruncate(xfm, stash_off0);
                    try stash_ids.append(allocator, prev_tok);
                    const mids = H.ids(stash_ids.items);
                    defer _ = mlx.mlx_array_free(mids);
                    const mh = try H.cat(s, &.{ stash_h.?, last_hidden });
                    defer _ = mlx.mlx_array_free(mh);
                    _ = mlx.mlx_array_free(stash_h.?);
                    stash_h = null;
                    stash_ids.clearRetainingCapacity();
                    break :blk try qwen4_mtp.qwen4MtpForward(xfm, mh, mids, @intCast(stash_off0 + 1), null, .all_rows);
                } else blk: {
                    const one = [_]i32{prev_tok};
                    const tid = H.ids(&one);
                    defer _ = mlx.mlx_array_free(tid);
                    break :blk try qwen4_mtp.qwen4MtpForward(xfm, if (i == 0) last_hidden else h_chain.?, tid, @intCast(off0 + i + 1), null, .all_rows);
                };
                if (h_chain) |a| _ = mlx.mlx_array_free(a);
                h_chain = try H.rows(s, o.stream, @intCast(mlx.getShape(o.stream)[1] - 1), @intCast(mlx.getShape(o.stream)[1]));
                _ = mlx.mlx_array_free(o.stream);
                drafts[i] = try H.argmaxLast(allocator, o.logits, s, v);
                _ = mlx.mlx_array_free(o.logits);
            }
            // Verify [t1, drafts] with capture, roll the trunk back to acc.
            var vids_buf: [1 + M]i32 = undefined;
            vids_buf[0] = t1;
            for (drafts, 0..) |d, i| vids_buf[1 + i] = d;
            const kv_step_snap = cache.step;
            ctx.capture_ssm_seq = true;
            var vh_all = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vh_all);
            ctx.capture_hidden_all = &vh_all;
            const vids = H.ids(&vids_buf);
            defer _ = mlx.mlx_array_free(vids);
            _ = mlx.mlx_array_free(try xfm.forwardWith(&ctx, vids));
            ctx.capture_ssm_seq = false;
            ctx.capture_hidden_all = null;
            try cache.truncate(kv_step_snap + 1 + acc, s);
            cache.step = kv_step_snap;
            for (entries) |*e| try ssmRollbackFromCapture(e, acc, @intCast(1 + M), s);
            for (entries) |*e| ssmFreeSpecCapture(e);
            off = kv_step_snap + 1 + acc;
            // Phase 5a stash: ids [t1, drafts[0..acc]], hidden [last_hidden, vh[0..acc]].
            try stash_ids.append(allocator, t1);
            for (drafts[0..acc]) |d| try stash_ids.append(allocator, d);
            const vh_acc = try H.rows(s, vh_all, 0, acc);
            defer _ = mlx.mlx_array_free(vh_acc);
            stash_h = if (acc == 0) try H.cat(s, &.{last_hidden}) else try H.cat(s, &.{ last_hidden, vh_acc });
            stash_off0 = off0;
            off0 = stash_off0 + 1 + acc;
            // Fresh replay rows mirror the stash.
            try fresh_h.append(allocator, try H.cat(s, &.{last_hidden}));
            try fresh_ids.append(allocator, t1);
            if (acc > 0) {
                try fresh_h.append(allocator, try H.rows(s, vh_all, 0, acc));
                try fresh_ids.appendSlice(allocator, drafts[0..acc]);
            }
            // Phase 5b: last_hidden = vh[acc], t1 = the "sampled" next token.
            _ = mlx.mlx_array_free(last_hidden);
            last_hidden = try H.rows(s, vh_all, acc, acc + 1);
            t1 = ids_src[next_free];
            next_free += 1;
            _ = round;
        }
        // Round 3's merged forward: stash ++ [t1].
        try qwen4_mtp.qwen4MtpTruncate(xfm, stash_off0);
        try stash_ids.append(allocator, t1);
        const n_merged = stash_ids.items.len;
        {
            const mids = H.ids(stash_ids.items);
            defer _ = mlx.mlx_array_free(mids);
            const mh = try H.cat(s, &.{ stash_h.?, last_hidden });
            defer _ = mlx.mlx_array_free(mh);
            const o = try qwen4_mtp.qwen4MtpForward(xfm, mh, mids, @intCast(stash_off0 + 1), null, .all_rows);
            _ = mlx.mlx_array_free(o.stream);
            last_logits = o.logits;
        }
        const ours_x = try qwen4ReadF32(allocator, last_logits, s);
        defer allocator.free(ours_x);
        try testing.expectEqual(n_merged * v, ours_x.len);
        // Fresh head over every committed row in one forward.
        try fresh_h.append(allocator, try H.cat(s, &.{last_hidden}));
        try fresh_ids.append(allocator, t1);
        try qwen4_mtp.qwen4MtpReset(xfm);
        const fh = try H.cat(s, fresh_h.items);
        defer _ = mlx.mlx_array_free(fh);
        const fids = H.ids(fresh_ids.items);
        defer _ = mlx.mlx_array_free(fids);
        try testing.expectEqual(@as(c_int, @intCast(fresh_ids.items.len)), mlx.getShape(fh)[1]);
        const fo = try qwen4_mtp.qwen4MtpForward(xfm, fh, fids, 1, null, .all_rows);
        defer _ = mlx.mlx_array_free(fo.logits);
        defer _ = mlx.mlx_array_free(fo.stream);
        const fresh_x = try qwen4ReadF32(allocator, fo.logits, s);
        defer allocator.free(fresh_x);
        const n_rows = fresh_ids.items.len;
        const rx = qwen4CompareRows(ours_x, fresh_x[(n_rows - n_merged) * v ..], n_merged, v);
        errdefer std.debug.print("[qwen4 fixture] MTP cross-round (P={d}, rounds {d}, acc {d}/{d}, merged {d} rows of {d}): min cos {d:.5} argmax {d}/{d}\n", .{ P, accs.len, accs[0], accs[1], n_merged, n_rows, rx.min_cos, rx.argmax_agree, rx.rows });
        try testing.expect(rx.min_cos > 0.999);
        try testing.expect(rx.argmax_agree == rx.rows);
    }
}

test "qwen4 MTP head: last-row and no-logits projections match the full block (QWEN4_TEST_MODEL)" {
    // `MtpHeadRef.qwen4Step` consumes ONE row of logits, and the merged
    // history step after a partial accept hands the head `1 + accepted` rows —
    // so the mixer read + the vocab-wide lm_head used to run over the whole
    // block for a single row. `.last_row` cuts the stream first, `.none`
    // (appendHistory) skips both stages.
    //
    // Bars: the STREAM is a pure slice / a pure skip, so it is bit-identical
    // on both. The last row's LOGITS are not asserted bit-identical past S=1 —
    // a quantized projection at M=1 and at M=S are different kernels, and only
    // the S=1 arm shares one — so the multi-row arm takes the fixture bar.
    // That is the right bar here: these logits only steer which DRAFTS the
    // head proposes, and the trunk's verify forward decides every byte that
    // ships, so a last-ulp difference can move acceptance and never output.
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    xfm.bindOwnRows(test_request_end);
    if (qwen4_state.ofConst(xfm).mtp == null) return error.SkipZigTest;

    const hcH: usize = @as(usize, config.hc_count) * @as(usize, config.hidden_size);
    const dt = mlx.mlx_array_dtype(qwen4_state.ofConst(xfm).mtp.?.pre_norm_hidden);

    for ([_]usize{ 1, 5 }) |S| {
        // Distinct rows: identical rows cannot tell a last-row slice from a
        // first-row one.
        const host = try allocator.alloc(f32, S * hcH);
        defer allocator.free(host);
        var rs: u64 = 0x9E3779B97F4A7C15;
        for (host) |*x| {
            rs = rs *% 6364136223846793005 +% 1442695040888963407;
            x.* = (@as(f32, @floatFromInt((rs >> 40) & 0xFFFF)) / 32768.0) - 1.0;
        }
        const hshape = [_]c_int{ 1, @intCast(S), @intCast(hcH) };
        const sp_f32 = mlx.mlx_array_new_data(host.ptr, &hshape, 3, .float32);
        defer _ = mlx.mlx_array_free(sp_f32);
        var stream_prev = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stream_prev);
        try mlx.check(mlx.mlx_astype(&stream_prev, sp_f32, dt, s));

        var id_buf: [5]i32 = undefined;
        for (0..S) |i| id_buf[i] = @intCast(7 + i * 13);
        const ishape = [_]c_int{ 1, @intCast(S) };
        const ids = mlx.mlx_array_new_data(&id_buf, &ishape, 2, .int32);
        defer _ = mlx.mlx_array_free(ids);

        try qwen4_mtp.qwen4MtpReset(xfm);
        const full = try qwen4_mtp.qwen4MtpForward(xfm, stream_prev, ids, 1, null, .all_rows);
        defer _ = mlx.mlx_array_free(full.logits);
        defer _ = mlx.mlx_array_free(full.stream);
        const full_l = try qwen4ReadF32(allocator, full.logits, s);
        defer allocator.free(full_l);
        const full_h = try qwen4ReadF32(allocator, full.stream, s);
        defer allocator.free(full_h);
        try testing.expectEqual(S * hcH, full_h.len);
        const v: usize = full_l.len / S;

        try qwen4_mtp.qwen4MtpReset(xfm);
        const last = try qwen4_mtp.qwen4MtpForward(xfm, stream_prev, ids, 1, null, .last_row);
        defer _ = mlx.mlx_array_free(last.logits);
        defer _ = mlx.mlx_array_free(last.stream);
        const last_l = try qwen4ReadF32(allocator, last.logits, s);
        defer allocator.free(last_l);
        const last_h = try qwen4ReadF32(allocator, last.stream, s);
        defer allocator.free(last_h);
        try testing.expectEqual(v, last_l.len);
        try testing.expectEqualSlices(f32, full_h[(S - 1) * hcH ..], last_h);
        if (S == 1) {
            try testing.expectEqualSlices(f32, full_l, last_l);
        } else {
            const c = qwen4CompareRows(last_l, full_l[(S - 1) * v ..], 1, v);
            errdefer std.debug.print("[qwen4] MTP last-row projection S={d}: cos {d:.6} argmax {d}/1\n", .{ S, c.min_cos, c.argmax_agree });
            try testing.expect(c.min_cos > 0.9999);
            try testing.expect(c.argmax_agree == 1);
        }

        try qwen4_mtp.qwen4MtpReset(xfm);
        const bare = try qwen4_mtp.qwen4MtpForward(xfm, stream_prev, ids, 1, null, .none);
        defer _ = mlx.mlx_array_free(bare.stream);
        try testing.expect(bare.logits.ctx == null);
        const bare_h = try qwen4ReadF32(allocator, bare.stream, s);
        defer allocator.free(bare_h);
        try testing.expectEqualSlices(f32, full_h, bare_h);
    }
}

test "qwen4 MTP head: quantized KV rollback + re-append matches dense draft ids (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    xfm.bindOwnRows(test_request_end);
    if (qwen4_state.ofConst(xfm).mtp == null) return error.SkipZigTest;

    const saved = Trunk.mtp_head_kv_quant_override;
    defer Trunk.mtp_head_kv_quant_override = saved;
    Trunk.mtp_head_kv_quant_override = true;

    const hcH: usize = @as(usize, config.hc_count) * @as(usize, config.hidden_size);
    const dt = mlx.mlx_array_dtype(qwen4_state.ofConst(xfm).mtp.?.pre_norm_hidden);
    const S: usize = 4;
    const keep: usize = 2;
    const host = try allocator.alloc(f32, S * hcH);
    defer allocator.free(host);
    var rs: u64 = 0x9E3779B97F4A7C15;
    for (host) |*x| {
        rs = rs *% 6364136223846793005 +% 1442695040888963407;
        x.* = (@as(f32, @floatFromInt((rs >> 40) & 0xFFFF)) / 32768.0) - 1.0;
    }
    const hshape = [_]c_int{ 1, @intCast(S), @intCast(hcH) };
    const sp_f32 = mlx.mlx_array_new_data(host.ptr, &hshape, 3, .float32);
    defer _ = mlx.mlx_array_free(sp_f32);
    var stream_prev = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream_prev);
    try mlx.check(mlx.mlx_astype(&stream_prev, sp_f32, dt, s));
    var id_buf: [4]i32 = .{ 7, 20, 33, 46 };
    const ishape = [_]c_int{ 1, @intCast(S) };
    const ids = mlx.mlx_array_new_data(&id_buf, &ishape, 2, .int32);
    defer _ = mlx.mlx_array_free(ids);

    const saved_kv_cfg = qwen4_state.ofConst(xfm).mtp.?.cache.config;
    defer qwen4_state.of(xfm).mtp.?.cache.config = saved_kv_cfg;
    try qwen4_mtp.qwen4MtpApplyKvQuant(xfm, kv_quant.KVQuantConfig.affine(8));
    defer _ = qwen4_mtp.qwen4MtpReset(xfm) catch {};
    xfm.bindOwnRows(test_request_end);
    try testing.expectEqual(kv_quant.Scheme.affine, qwen4_state.ofConst(xfm).mtp.?.cache.config.scheme);
    try testing.expectEqual(@as(u8, 8), qwen4_state.ofConst(xfm).mtp.?.cache.config.bits);

    const Run = struct {
        fn straightLogits(xf: *Trunk, st: mlx.mlx_stream, alloc: std.mem.Allocator, stream: mlx.mlx_array, tok: mlx.mlx_array, kkeep: usize) ![]f32 {
            try qwen4_mtp.qwen4MtpReset(xf);
            const sh = mlx.getShape(stream);
            var head = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(head);
            try mlx.check(mlx.mlx_slice(&head, stream, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ sh[0], @intCast(kkeep), sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
            const tsh = mlx.getShape(tok);
            var thead = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(thead);
            try mlx.check(mlx.mlx_slice(&thead, tok, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ tsh[0], @intCast(kkeep) }, 2, &[_]c_int{ 1, 1 }, 2, st));
            const first = try qwen4_mtp.qwen4MtpForward(xf, head, thead, 1, null, .last_row);
            _ = mlx.mlx_array_free(first.logits);
            _ = mlx.mlx_array_free(first.stream);
            var tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tail);
            try mlx.check(mlx.mlx_slice(&tail, stream, &[_]c_int{ 0, @intCast(kkeep), 0 }, 3, &[_]c_int{ sh[0], sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
            var ttail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ttail);
            try mlx.check(mlx.mlx_slice(&ttail, tok, &[_]c_int{ 0, @intCast(kkeep) }, 2, &[_]c_int{ tsh[0], tsh[1] }, 2, &[_]c_int{ 1, 1 }, 2, st));
            const more = try qwen4_mtp.qwen4MtpForward(xf, tail, ttail, @intCast(kkeep + 1), null, .last_row);
            defer _ = mlx.mlx_array_free(more.logits);
            defer _ = mlx.mlx_array_free(more.stream);
            return qwen4ReadF32(alloc, more.logits, st);
        }
        fn rollbackLogits(xf: *Trunk, st: mlx.mlx_stream, alloc: std.mem.Allocator, stream: mlx.mlx_array, tok: mlx.mlx_array, kkeep: usize) ![]f32 {
            try qwen4_mtp.qwen4MtpReset(xf);
            const full = try qwen4_mtp.qwen4MtpForward(xf, stream, tok, 1, null, .all_rows);
            defer _ = mlx.mlx_array_free(full.logits);
            defer _ = mlx.mlx_array_free(full.stream);
            try qwen4_mtp.qwen4MtpTruncate(xf, kkeep);
            const sh = mlx.getShape(stream);
            var tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tail);
            try mlx.check(mlx.mlx_slice(&tail, stream, &[_]c_int{ 0, @intCast(kkeep), 0 }, 3, &[_]c_int{ sh[0], sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
            const tsh = mlx.getShape(tok);
            var ttail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ttail);
            try mlx.check(mlx.mlx_slice(&ttail, tok, &[_]c_int{ 0, @intCast(kkeep) }, 2, &[_]c_int{ tsh[0], tsh[1] }, 2, &[_]c_int{ 1, 1 }, 2, st));
            const more = try qwen4_mtp.qwen4MtpForward(xf, tail, ttail, @intCast(kkeep + 1), null, .last_row);
            defer _ = mlx.mlx_array_free(more.logits);
            defer _ = mlx.mlx_array_free(more.stream);
            return qwen4ReadF32(alloc, more.logits, st);
        }
    };

    const straight_l = try Run.straightLogits(xfm, s, allocator, stream_prev, ids, keep);
    defer allocator.free(straight_l);
    const rollback_l = try Run.rollbackLogits(xfm, s, allocator, stream_prev, ids, keep);
    defer allocator.free(rollback_l);
    try testing.expectEqualSlices(f32, straight_l, rollback_l);
}

test "qwen4MtpForward: every error path of the MTP head forward releases its stream (fault-injected, QWEN4_TEST_MODEL)" {
    // The claim under proof: `h` is born with ONE function-scope errdefer, and
    // every later rebind either consumes the old handle (`hcWrite`, which
    // frees its input only past its last `try`) or frees it itself (the
    // `.last_row` slice) — so no error path leaks it and none frees it twice.
    // Argument cannot settle that; a sweep can.
    //
    // Method: fault the first call of each checked mlx-c call site the
    // `.last_row` forward reaches (every site the other projections reach, and
    // the slice), at S > 1 so the slice path is live, and
    // require live Metal bytes back at the pre-call baseline each time. The
    // head's own state (KV, aux, seq_offset) is reset on BOTH sides of the
    // measurement, so only ownership can move the number.
    //
    // What the oracle can and cannot see: MLX is lazy, so a handle leaked
    // before anything downstream of it has been evaluated holds no buffer and
    // is invisible here — the equality is a NECESSARY condition, sharp for
    // every k at or past the first evaluation inside the head (the QSA host
    // reads, the eval cadence, the projection) and weak before it. The static
    // scan above covers the whole function unconditionally, and the DOUBLE
    // free half is unconditional at every k: it aborts this binary rather
    // than failing an assertion.
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    xfm.bindOwnRows(test_request_end);
    if (qwen4_state.ofConst(xfm).mtp == null) return error.SkipZigTest;

    const S: usize = 5; // > 1: keeps the `.last_row` / `.mixed_last_row` slice live
    const hcH: usize = @as(usize, config.hc_count) * @as(usize, config.hidden_size);
    const dt = mlx.mlx_array_dtype(qwen4_state.ofConst(xfm).mtp.?.pre_norm_hidden);
    const host = try allocator.alloc(f32, S * hcH);
    defer allocator.free(host);
    var rs: u64 = 0x243F6A8885A308D3;
    for (host) |*x| {
        rs = rs *% 6364136223846793005 +% 1442695040888963407;
        x.* = (@as(f32, @floatFromInt((rs >> 40) & 0xFFFF)) / 32768.0) - 1.0;
    }
    const hshape = [_]c_int{ 1, @intCast(S), @intCast(hcH) };
    const sp_f32 = mlx.mlx_array_new_data(host.ptr, &hshape, 3, .float32);
    defer _ = mlx.mlx_array_free(sp_f32);
    var stream_prev = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream_prev);
    try mlx.check(mlx.mlx_astype(&stream_prev, sp_f32, dt, s));
    var id_buf: [S]i32 = undefined;
    for (0..S) |i| id_buf[i] = @intCast(7 + i * 13);
    const ishape = [_]c_int{ 1, @intCast(S) };
    const ids = mlx.mlx_array_new_data(&id_buf, &ishape, 2, .int32);
    defer _ = mlx.mlx_array_free(ids);

    const Run = struct {
        xfm: *Trunk,
        stream: mlx.mlx_array,
        ids: mlx.mlx_array,
        fn go(r: @This()) anyerror!void {
            const o = try qwen4_mtp.qwen4MtpForward(r.xfm, r.stream, r.ids, 1, null, .last_row);
            if (o.logits.ctx != null) _ = mlx.mlx_array_free(o.logits);
            if (o.mixed.ctx != null) _ = mlx.mlx_array_free(o.mixed);
            if (o.stream.ctx != null) _ = mlx.mlx_array_free(o.stream);
        }
    };
    const run: Run = .{ .xfm = xfm, .stream = stream_prev, .ids = ids };
    // Un-faulted warm-up: builds every lazy artefact the forward touches, so the recorded run and the faulted runs
    // take the same calls. Its outputs are freed inside `go`, or every later baseline would carry them.
    try qwen4_mtp.qwen4MtpReset(xfm);
    try run.go();
    try qwen4_mtp.qwen4MtpReset(xfm);
    mlx.fault.sites = .{ .lasts = false };
    defer mlx.fault.sites = .{};
    const points = try mlx.sweepPoints(allocator, &mlx.fault.sites, run, Run.go);
    defer allocator.free(points);

    var errs: usize = 0;
    for (points) |k| {
        // The first faulted run may take a fallback arm the warm-up never did and build its lazy tables; the
        // second runs the same path with them built, so only what a faulted call leaves each time moves the bytes.
        var base: usize = 0;
        for (0..2) |pass| {
            try qwen4_mtp.qwen4MtpReset(xfm);
            base = mlxSettledActiveBytes(s);
            mlx.fault.arm(k);
            // Success is reachable only where a fallback arm below the head swallowed the injected error.
            const r = run.go();
            mlx.fault.disarm();
            if (r) |_| {} else |_| {
                if (pass == 1) errs += 1;
            }
        }
        try qwen4_mtp.qwen4MtpReset(xfm);
        try testing.expectEqual(base, mlxSettledActiveBytes(s));
    }
    errdefer std.debug.print("[qwen4] MTP fault sweep: {d} sites, {d} error paths, live bytes back at baseline on all\n", .{ points.len, errs });
    try testing.expect(errs >= 1);
    try qwen4_mtp.qwen4MtpReset(xfm);
}

test "row-axis verify: every row of a group verify is byte-identical to its solo verify" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_state.ofConst(xfm).model != null);
    const n_layers = config.num_hidden_layers;

    var ids: [640]i32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % 40000);
    const prompts = [2][]const i32{ ids[0..320], ids[64..232] };
    const indexed_before = trunk.mtp_verify_indexed_input_calls;
    const reduce_before = trunk.mtp_verify_expert_reduce_calls;
    const expert_before = trunk.mtp_verify_expert_pairs_calls;
    const rows_before = trunk.mtp_verify_expert_rows_calls;
    const attn_before = qwen4_common.mtp_verify_attn_rows_calls;
    const lmhead_before = qwen4_common.mtp_verify_lmhead_rows_calls;
    const gdn_before = qwen4_common.mtp_verify_gdn_rows_calls;
    const shared_gate_before = trunk.mtp_verify_shared_gate_rows_calls;
    const grouped_before = qwen4_common.mtp_verify_moe_group_graphs;

    var base_slots: [2]*Qwen4TestSlot = undefined;
    for (0..2) |i| {
        base_slots[i] = try Qwen4TestSlot.init(allocator, n_layers);
        try qwen4PrefillNoLogits(xfm, base_slots[i], prompts[i]);
    }
    defer for (base_slots) |sl| sl.deinit(allocator);

    // Ragged and narrow, equal at the widest single-stream verify, ragged across the whole range.
    for ([_][2]usize{ .{ 2, 3 }, .{ 9, 9 }, .{ 2, 9 } }) |S_row| {
        var slots: L10VerifySlots = undefined;
        for (0..2) |i| {
            slots.solo[i] = try Qwen4TestSlot.init(allocator, n_layers);
            slots.group[i] = try Qwen4TestSlot.init(allocator, n_layers);
            try qwen4CloneSlot(slots.solo[i], base_slots[i], s);
            try qwen4CloneSlot(slots.group[i], base_slots[i], s);
        }
        defer slots.deinit(allocator);

        var rows: [2]mlx.mlx_array = undefined;
        defer for (rows) |r| {
            _ = mlx.mlx_array_free(r);
        };
        for (0..2) |i| {
            const shape = [_]c_int{ 1, @intCast(S_row[i]) };
            rows[i] = mlx.mlx_array_new_data(@ptrCast(ids[400 + i * 32 ..][0..S_row[i]].ptr), &shape, 2, .int32);
        }

        var solo_logits: [2]mlx.mlx_array = undefined;
        var solo_last: [2]mlx.mlx_array = undefined;
        var solo_all: [2]mlx.mlx_array = undefined;
        defer for (0..2) |i| {
            _ = mlx.mlx_array_free(solo_logits[i]);
            _ = mlx.mlx_array_free(solo_last[i]);
            _ = mlx.mlx_array_free(solo_all[i]);
        };
        for (0..2) |i| {
            const one_row = [_]mlx.mlx_array{rows[i]};
            const one_ctx = [_]*ForwardCtx{&slots.solo[i].ctx};
            try xfm.forwardRowAxisVerify(&one_row, &one_ctx, solo_logits[i .. i + 1], solo_last[i .. i + 1], solo_all[i .. i + 1], null, null);
        }

        var grp_logits: [2]mlx.mlx_array = undefined;
        var grp_last: [2]mlx.mlx_array = undefined;
        var grp_all: [2]mlx.mlx_array = undefined;
        defer for (0..2) |i| {
            _ = mlx.mlx_array_free(grp_logits[i]);
            _ = mlx.mlx_array_free(grp_last[i]);
            _ = mlx.mlx_array_free(grp_all[i]);
        };
        const grp_ctxs = [_]*ForwardCtx{ &slots.group[0].ctx, &slots.group[1].ctx };
        try xfm.forwardRowAxisVerify(&rows, &grp_ctxs, &grp_logits, &grp_last, &grp_all, null, null);

        for (0..2) |i| {
            try expectRowsByteEqual(allocator, s, solo_logits[i], grp_logits[i], "logits");
            try expectRowsByteEqual(allocator, s, solo_all[i], grp_all[i], "hidden_all");
            try expectRowsByteEqual(allocator, s, solo_last[i], grp_last[i], "hidden_last");
            try testing.expectEqual(prompts[i].len + S_row[i], slots.group[i].off);
            try testing.expectEqual(slots.solo[i].off, slots.group[i].off);
        }
    }
    try testing.expectEqual(@as(u64, 3), qwen4_common.mtp_verify_moe_group_graphs - grouped_before);
    try testing.expectEqual(indexed_before, trunk.mtp_verify_indexed_input_calls);
    try testing.expectEqual(reduce_before, trunk.mtp_verify_expert_reduce_calls);
    try testing.expectEqual(expert_before, trunk.mtp_verify_expert_pairs_calls);
    // The joined-row projections take only an 8-bit group-64 affine trunk: any other runs each row's own
    // projections, so the rows are still byte-identical and the counters stay put.
    if (@import("qwen4_test_support.zig").joinedRowsTrunk(xfm)) {
        try testing.expect(trunk.mtp_verify_expert_rows_calls > rows_before);
        try testing.expect(qwen4_common.mtp_verify_gdn_rows_calls > gdn_before);
        try testing.expect(trunk.mtp_verify_shared_gate_rows_calls > shared_gate_before);
        try testing.expect(qwen4_common.mtp_verify_attn_rows_calls > attn_before);
        try testing.expect(qwen4_common.mtp_verify_lmhead_rows_calls > lmhead_before);
    }
    try testing.expect(qwen4_common.mtp_verify_moe_group_last_ops > 0);
}

test "deferred PLE at N rows: a failed row abandons every row's claim and leaves the slots usable" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_state.ofConst(xfm).model != null);
    const n_layers = config.num_hidden_layers;

    var ids: [640]i32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % 40000);
    const prompts = [2][]const i32{ ids[0..192], ids[64..200] };
    const S: usize = 4;

    var slots = try L10VerifySlots.init(allocator, xfm, n_layers, prompts);
    defer slots.deinit(allocator);
    var rows: [2]mlx.mlx_array = undefined;
    defer for (rows) |r| {
        _ = mlx.mlx_array_free(r);
    };
    for (0..2) |i| {
        const shape = [_]c_int{ 1, @intCast(S) };
        rows[i] = mlx.mlx_array_new_data(@ptrCast(ids[400 + i * 32 ..][0..S].ptr), &shape, 2, .int32);
    }
    const ctxs = [_]*ForwardCtx{ &slots.group[0].ctx, &slots.group[1].ctx };

    var logits: [2]mlx.mlx_array = undefined;
    var last: [2]mlx.mlx_array = undefined;
    var all: [2]mlx.mlx_array = undefined;
    const c0 = mlx.op_count.load(.monotonic);
    {
        const one_row = [_]mlx.mlx_array{rows[0]};
        const one_ctx = [_]*ForwardCtx{&slots.solo[0].ctx};
        try xfm.forwardRowAxisVerify(&one_row, &one_ctx, logits[0..1], last[0..1], all[0..1], null, null);
    }
    const n_ops = mlx.op_count.load(.monotonic) - c0;
    for (0..1) |i| {
        _ = mlx.mlx_array_free(logits[i]);
        _ = mlx.mlx_array_free(last[i]);
        _ = mlx.mlx_array_free(all[i]);
    }
    try testing.expect(n_ops > 8);

    // A round that never commits must not move any row's n-gram history.
    const ple_layer = blk: {
        for (xfm.moe_layers.?, 0..) |*lw, l| {
            if (lw.ple != null) break :blk l;
        }
        return error.SkipZigTest;
    };
    var prev_before: [2][qwen4_mod.MAX_NGRAM_SIZE]u32 = undefined;
    var prev_valid_before: [2]bool = undefined;
    for (ctxs, 0..) |c, i| {
        prev_before[i] = c.ssm_entries.?[ple_layer].ple_prev;
        prev_valid_before[i] = c.ssm_entries.?[ple_layer].ple_prev_valid;
    }

    var offsets_before: [2]usize = undefined;
    var cache_steps_before: [2]usize = undefined;
    var kv_offsets_before: [2][]usize = undefined;
    for (ctxs, 0..) |ctx, row| {
        offsets_before[row] = ctx.moe_seq_offset.*;
        cache_steps_before[row] = ctx.cache.step;
        kv_offsets_before[row] = try allocator.alloc(usize, ctx.cache.entries.len);
        for (ctx.cache.entries, 0..) |entry, layer| kv_offsets_before[row][layer] = entry.offset;
    }
    defer for (kv_offsets_before) |offsets| allocator.free(offsets);

    if (qwen4_forward.qwen4VerifyRowsEligible(xfm, &rows, &ctxs)) {
        qwen4_common.verify_fault_after_ple_row = 1;
    } else mlx.fault.arm(n_ops + 8);
    defer qwen4_common.verify_fault_after_ple_row = null;
    const r = xfm.forwardRowAxisVerify(&rows, &ctxs, &logits, &last, &all, null, null);
    mlx.fault.disarm();
    qwen4_common.verify_fault_after_ple_row = null;
    try testing.expect(mlx.fault.didFire());
    try expectError(error.MlxError, r);

    for (ctxs, 0..) |c, row| {
        errdefer std.debug.print("[mtp failure state] row={d} before={d} after={d}\n", .{ row, offsets_before[row], c.moe_seq_offset.* });
        try testing.expectEqual(offsets_before[row], c.moe_seq_offset.*);
        try testing.expectEqual(cache_steps_before[row], c.cache.step);
        for (c.cache.entries, 0..) |entry, layer| try testing.expectEqual(kv_offsets_before[row][layer], entry.offset);
        try testing.expect(qwen4_state.ctxOfConst(c).ple_pending == null);
        for (c.ssm_entries.?) |*e| {
            try testing.expectEqual(@as(u32, 0), e.spec_ple_len);
            try testing.expect(e.spec_state_seq.ctx == null);
            try testing.expect(e.spec_conv_input.ctx == null);
            try testing.expect(e.spec_ple_input.ctx == null);
        }
    }
    for (ctxs, 0..) |c, i| {
        const e = &c.ssm_entries.?[ple_layer];
        try testing.expectEqualSlices(u32, &prev_before[i], &e.ple_prev);
        try testing.expectEqual(prev_valid_before[i], e.ple_prev_valid);
    }

    const sync_before = kv_cache.deferred_ple_group_syncs;
    kv_cache.verify_fail_after_flush = 1;
    const flushed_failure = xfm.forwardRowAxisVerify(&rows, &ctxs, &logits, &last, &all, null, null);
    kv_cache.verify_fail_after_flush = null;
    try expectError(error.InjectedGroupFlushFailure, flushed_failure);
    try testing.expectEqual(@as(u64, 1), kv_cache.deferred_ple_group_syncs - sync_before);
    for (ctxs, 0..) |ctx, row| {
        try testing.expectEqual(offsets_before[row], ctx.moe_seq_offset.*);
        for (ctx.cache.entries, 0..) |entry, layer| try testing.expectEqual(kv_offsets_before[row][layer], entry.offset);
        const entry = &ctx.ssm_entries.?[ple_layer];
        try testing.expectEqualSlices(u32, &prev_before[row], &entry.ple_prev);
        try testing.expectEqual(prev_valid_before[row], entry.ple_prev_valid);
        try testing.expect(qwen4_state.ctxOfConst(ctx).ple_pending == null);
    }

    try xfm.forwardRowAxisVerify(&rows, &ctxs, &logits, &last, &all, null, null);
    defer for (0..2) |i| {
        _ = mlx.mlx_array_free(logits[i]);
        _ = mlx.mlx_array_free(last[i]);
        _ = mlx.mlx_array_free(all[i]);
    };
    for (0..2) |i| {
        const h = try qwen4ReadF32(allocator, logits[i], s);
        defer allocator.free(h);
        for (h) |x| try testing.expect(std.math.isFinite(x));
    }
    for (0..2) |i| {
        const reference = try Qwen4TestSlot.init(allocator, n_layers);
        defer reference.deinit(allocator);
        _ = mlx.mlx_array_free(try reference.forward(xfm, prompts[i]));
        var ref_logits: [1]mlx.mlx_array = undefined;
        var ref_last: [1]mlx.mlx_array = undefined;
        var ref_all: [1]mlx.mlx_array = undefined;
        try xfm.forwardRowAxisVerify(rows[i..][0..1], &.{&reference.ctx}, &ref_logits, &ref_last, &ref_all, null, null);
        defer {
            _ = mlx.mlx_array_free(ref_logits[0]);
            _ = mlx.mlx_array_free(ref_last[0]);
            _ = mlx.mlx_array_free(ref_all[0]);
        }
        try testing.expect(try qsaArraysAllEqual(ref_logits[0], logits[i], s));
        try testing.expect(try qsaArraysAllEqual(ref_all[0], all[i], s));
    }
}

test "N=4 rollback: rejects, partial accepts and full accept restore solo states" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const config = xfm.config;
    try testing.expect(qwen4_state.ofConst(xfm).model != null);
    const n_layers = config.num_hidden_layers;

    var ids: [640]i32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % 40000);
    const prompts = [4][]const i32{ ids[0..320], ids[64..232], ids[16..128], ids[128..384] };

    const S: usize = 5;
    const accepts = [4]u32{ 0, 3, 1, 4 };
    var left = try L10VerifySlots.init(allocator, xfm, n_layers, prompts[0..2].*);
    defer left.deinit(allocator);
    var right = try L10VerifySlots.init(allocator, xfm, n_layers, prompts[2..4].*);
    defer right.deinit(allocator);
    const slots = .{
        .solo = [_]*Qwen4TestSlot{ left.solo[0], left.solo[1], right.solo[0], right.solo[1] },
        .group = [_]*Qwen4TestSlot{ left.group[0], left.group[1], right.group[0], right.group[1] },
    };

    var rows: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (rows) |r| {
        _ = mlx.mlx_array_free(r);
    };
    for (0..4) |i| {
        const shape = [_]c_int{ 1, @intCast(S) };
        rows[i] = mlx.mlx_array_new_data(@ptrCast(ids[400 + i * 32 ..][0..S].ptr), &shape, 2, .int32);
    }

    var off_snap: [4]usize = undefined;
    var step_snap: [4]usize = undefined;
    for (0..4) |i| {
        off_snap[i] = slots.solo[i].off;
        step_snap[i] = slots.solo[i].cache.step;
        try testing.expectEqual(off_snap[i], slots.group[i].off);
        try testing.expectEqual(step_snap[i], slots.group[i].cache.step);
    }

    var solo_logits: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    var solo_last: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    var solo_all: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (0..4) |i| {
        _ = mlx.mlx_array_free(solo_logits[i]);
        _ = mlx.mlx_array_free(solo_last[i]);
        _ = mlx.mlx_array_free(solo_all[i]);
    };
    for (0..4) |i| {
        const one_row = [_]mlx.mlx_array{rows[i]};
        const one_ctx = [_]*ForwardCtx{&slots.solo[i].ctx};
        try xfm.forwardRowAxisVerify(&one_row, &one_ctx, solo_logits[i .. i + 1], solo_last[i .. i + 1], solo_all[i .. i + 1], null, null);
    }

    var grp_logits: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    var grp_last: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    var grp_all: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (0..4) |i| {
        _ = mlx.mlx_array_free(grp_logits[i]);
        _ = mlx.mlx_array_free(grp_last[i]);
        _ = mlx.mlx_array_free(grp_all[i]);
    };
    var grp_ctxs: [4]*ForwardCtx = undefined;
    for (0..4) |i| grp_ctxs[i] = &slots.group[i].ctx;
    try xfm.forwardRowAxisVerify(&rows, &grp_ctxs, &grp_logits, &grp_last, &grp_all, null, null);

    for (0..4) |i| {
        const a_start = [_]c_int{ 0, @intCast(accepts[i]), 0 };
        const a_stop = [_]c_int{ 1, @as(c_int, @intCast(accepts[i])) + 1, mlx.getShape(solo_all[i])[2] };
        const stride = [_]c_int{ 1, 1, 1 };
        var h_solo = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h_solo);
        var h_grp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h_grp);
        try mlx.check(mlx.mlx_slice(&h_solo, solo_all[i], &a_start, 3, &a_stop, 3, &stride, 3, s));
        try mlx.check(mlx.mlx_slice(&h_grp, grp_all[i], &a_start, 3, &a_stop, 3, &stride, 3, s));
        try expectRowsByteEqual(allocator, s, h_solo, h_grp, "next-round hidden");
    }

    for (0..4) |i| {
        try rollbackRowToAccepted(slots.solo[i], accepts[i], @intCast(S), off_snap[i], step_snap[i], s);
        try rollbackRowToAccepted(slots.group[i], accepts[i], @intCast(S), off_snap[i], step_snap[i], s);
        try testing.expectEqual(off_snap[i] + 1 + accepts[i], slots.group[i].off);
        try expectSlotStateEqual(allocator, s, slots.solo[i], slots.group[i], i);
    }

    for (0..4) |i| {
        const next = [_]i32{ids[500 + i]};
        const la = try slots.solo[i].forward(xfm, &next);
        defer _ = mlx.mlx_array_free(la);
        const lb = try slots.group[i].forward(xfm, &next);
        defer _ = mlx.mlx_array_free(lb);
        try expectRowsByteEqual(allocator, s, la, lb, "next-token logits");
    }
}

test "qwen4 verify history row and cache identity, first-row layer identity, and unflushed stream and recurrent state identity (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const xfm = try sharedQwen4TestModel(std.mem.span(model_dir));
    const Case = struct { what: []const u8, capture_layers: bool, capture_hidden: bool, width: c_int, prefix: usize, row_index: c_int };
    for ([_]Case{
        .{ .what = "first-row layer identity", .capture_layers = true, .capture_hidden = false, .width = 2, .prefix = 0, .row_index = 0 },
        .{ .what = "unflushed stream and recurrent state identity", .capture_layers = false, .capture_hidden = true, .width = 2, .prefix = 0, .row_index = 0 },
        .{ .what = "history row and cache identity", .capture_layers = false, .capture_hidden = true, .width = 8, .prefix = 24, .row_index = 1 },
    }) |c| {
        errdefer std.debug.print("qwen4 verify {s}\n", .{c.what});
        try qwen4LayerIdentityCase(xfm, xfm.config.num_hidden_layers, c.capture_layers, c.capture_hidden, c.width, c.prefix, c.row_index);
    }
}

test "qwen4 checkpoint affine8 and dense projections are row-identical (QWEN4_TEST_MODEL)" {
    const path = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    const config = try model_parse.parseConfig(io, a, std.mem.span(path));
    defer if (config.ngram_table_path) |p| a.free(p);
    if (config.quant_bits != 8 or config.quant_mode != .affine) return error.SkipZigTest;
    var weights = try model_weights.loadWeights(io, a, std.mem.span(path));
    defer weights.deinit();
    var checked: usize = 0;
    var it = weights.map.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        const quantized = std.mem.endsWith(u8, name, ".scales");
        const router = std.mem.endsWith(u8, name, ".mlp.gate.weight") or std.mem.endsWith(u8, name, ".mlp.shared_expert_gate.weight");
        if (!quantized and !router) continue;
        const sc = if (quantized) entry.value_ptr.* else mlx.mlx_array{};
        if (quantized and mlx.getShape(sc).len != 2) continue;
        const stem = name[0 .. name.len - (if (quantized) @as(usize, ".scales".len) else ".weight".len)];
        const wn = try std.fmt.allocPrint(a, "{s}.weight", .{stem});
        defer a.free(wn);
        const bn = try std.fmt.allocPrint(a, "{s}.biases", .{stem});
        defer a.free(bn);
        const raw = weights.get(wn) orelse return error.MissingProjectionWeight;
        if (!quantized and mlx.mlx_array_dtype(raw) == .uint32) continue;
        const bi = weights.get(bn) orelse if (quantized) return error.MissingProjectionBiases else mlx.mlx_array{};
        const w = if (quantized) try standinRef(raw) else try transposeBf16Weight(raw, s);
        defer _ = mlx.mlx_array_free(w);
        const ws = mlx.getShape(w);
        try testing.expectEqual(@as(usize, 2), ws.len);
        const k = if (quantized) ws[1] * 4 else ws[0];
        const qp = if (quantized) affineParamsFromGeometry(w, sc, @intCast(k)) orelse return error.InvalidAffine8Geometry else QuantParams{ .bits = 0, .group_size = 64, .mode = .affine };
        for ([_]c_int{ 2, 9 }) |rows| {
            const x = try qkvIdentityArray(s, 1, rows, k, 0.039 * @as(f32, @floatFromInt(rows)), mlx.mlx_array_dtype(if (quantized) sc else w));
            defer _ = mlx.mlx_array_free(x);
            const together = try qmatmulBits(x, w, sc, bi, qp.bits, qp.group_size, .affine, s);
            defer _ = mlx.mlx_array_free(together);
            var flags: [9]mlx.mlx_array = @splat(.{ .ctx = null });
            defer for (0..@intCast(rows)) |ri| if (flags[ri].ctx != null) {
                _ = mlx.mlx_array_free(flags[ri]);
            };
            for (0..@intCast(rows)) |row| {
                const begin: c_int = @intCast(row);
                const xr = try sliceAttentionSeq(s, x, begin, begin + 1);
                defer _ = mlx.mlx_array_free(xr);
                const single = try qmatmulBits(xr, w, sc, bi, qp.bits, qp.group_size, .affine, s);
                defer _ = mlx.mlx_array_free(single);
                const candidate = try sliceAttentionSeq(s, together, begin, begin + 1);
                defer _ = mlx.mlx_array_free(candidate);
                flags[row] = try qwen4BitEqualFlag(s, single, candidate);
            }
            if (!try qwen4EvalFlags(flags[0..@intCast(rows)])) {
                for (0..@intCast(rows)) |row| {
                    var ok = false;
                    try mlx.check(mlx.mlx_array_item_bool(&ok, flags[row]));
                    if (!ok) {
                        std.debug.print("projection {s} gs={d} rows={d} row={d}\n", .{ stem, qp.group_size, rows, row });
                        return error.RowNotBitIdentical;
                    }
                }
            }
        }
        checked += 1;
    }
    try testing.expect(checked > 0);
}

/// A unit test's cache stands for one request whose end lies past every row the test writes: the +25% policy alone
/// sizes its grows (`KVCache.heldRows`).
const test_request_end: usize = 1 << 20;

test "qwen4 cooler: where the GPU grants the QSA split pass 384 threads a group, the load settles its width before its plans record and its request says the full-width tokens (QWEN4_STQ_TINY)" {
    const contract = @import("../cooler_contract_test.zig");
    try contract.servedOn("qwen4", &.{"QWEN4_STQ_TINY"}, struct {
        fn tokens(comptime C: type, dir: []const u8, prompt: []const u32) !std.ArrayList(u32) {
            var ld: contract.Load = undefined;
            try ld.openLight(C, dir, true);
            defer _ = ld.close();
            return contract.greedy(&ld, prompt, 12);
        }

        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const attn_kernels = @import("../attn_kernels.zig");
            const prompt = ids[0..@min(ids.len, 30)];
            attn_kernels.forgetQsaGrants();
            defer attn_kernels.forgetQsaGrants();
            var want = try tokens(C, dir, prompt);
            defer want.deinit(testing.allocator);
            attn_kernels.forgetQsaGrants();
            mlx.engine.kernel.grant_cap = 384;
            mlx.engine.kernel.grant_cap_name = "sushi_attn_qsa256_qsplit";
            defer {
                mlx.engine.kernel.grant_cap = std.math.maxInt(usize);
                mlx.engine.kernel.grant_cap_name = "";
            }
            var got = try tokens(C, dir, prompt);
            defer got.deinit(testing.allocator);
            try testing.expectEqualSlices(u32, want.items, got.items);
        }
    }.run);
}

test "qwen4 plan: resident planBuild skips wide-arena tail aliasing (QWEN4_STQ_TINY)" {
    const contract = @import("../cooler_contract_test.zig");
    const core = @import("../tensor/core.zig");
    const model_load_streaming = @import("../model_load/streaming.zig");
    const streaming_budget = @import("../billing/budget.zig");
    const qwen4_arch = @import("arch.zig");
    const plan_api = @import("../tensor/plan/plan_api.zig");
    try contract.servedOn("qwen4", &.{"QWEN4_STQ_TINY"}, struct {
        fn run(comptime C: type, dir: []const u8, _: []const u32) !void {
            const a = testing.allocator;
            var ld: contract.Load = undefined;
            try ld.prepare(C, dir, true);
            {
                errdefer ld.config.deinit(a);
                var budget: u64 = 1 << 30;
                const sp = while (budget <= 64 << 30) : (budget += 1 << 30) {
                    break model_load_streaming.planExpertStreamingWith(testing.io, a, &ld.config, dir, budget, false, 0) catch continue;
                } else return error.TestUnexpectedResult;
                streaming_budget.applyStreamingPlan(&ld.config, sp, budget);
                if (ld.config.expert_source_dir == null) ld.config.expert_source_dir = try a.dupe(u8, dir);
                ld.config.test_skip_warm = true;
            }
            try ld.loadServed(dir);
            defer _ = ld.close();
            const eng = ld.xfm.expert_stream orelse return error.MissingExpertStream;
            try testing.expect(eng.layers.len > 0);

            // Rebuild plans with `borrow_from = 0` and `plan.resident = true` (as a mixed-rate resident STQ pack sets).
            if (qwen4_state.of(ld.xfm).plans) |old| {
                old.deinit();
                ld.xfm.allocator.destroy(old);
                qwen4_state.of(ld.xfm).plans = null;
            }
            const borrow_was = eng.borrow_from;
            const resident_was = eng.plan.resident;
            eng.borrow_from = 0;
            eng.plan.resident = true;
            defer {
                eng.borrow_from = borrow_was;
                eng.plan.resident = resident_was;
            }

            ld.xfm.config.static_prefill_chunk = 2048;
            try qwen4_arch.planBuild(ld.xfm);
            const plans = qwen4_state.of(ld.xfm).plans orelse return error.TestUnexpectedResult;
            // Non-vacuous check: `.within_wide` had enough tail budget to alias at least one layer if ungated.
            const base_l = plans.layout();
            const narrow_g = plan_api.region.withNarrowHeadroom(plans.narrow, plans.alignment).scratch;
            const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
            const h_bytes = base_l.h * base_l.replicas;
            const keep = std.mem.alignForward(u64, h_bytes + narrow_g, page) - h_bytes;
            const ap = eng.aliasPlan(eng.borrow_from, base_l.g -| keep);
            try testing.expect(ap.layer_count > 0);

            try testing.expect(plans.host.alias_engine == null);
            try testing.expect(core.arenaTail() == null);
            for (eng.layers) |*layer| {
                try testing.expect(!layer.aliased);
                try testing.expect(!layer.borrowed);
            }
        }
    }.run);
}

test "qwen4 plan: aliasEngineForServing gates tail aliasing to streamed loads unless force_alias_for_test is set" {
    const qwen4_plan = @import("qwen4_plan.zig");
    const was_force = qwen4_plan.force_alias_for_test;
    defer qwen4_plan.force_alias_for_test = was_force;
    qwen4_plan.force_alias_for_test = false;

    try testing.expect(qwen4_plan.aliasEngineForServing(null) == null);

    var eng: expert_stream_mod.Engine = undefined;
    eng.plan = std.mem.zeroes(expert_plan.CachePlan);
    eng.plan.resident = false;
    try testing.expectEqual(@as(?*expert_stream_mod.Engine, &eng), qwen4_plan.aliasEngineForServing(&eng));

    eng.plan.resident = true;
    try testing.expect(qwen4_plan.aliasEngineForServing(&eng) == null);

    qwen4_plan.force_alias_for_test = true;
    try testing.expectEqual(@as(?*expert_stream_mod.Engine, &eng), qwen4_plan.aliasEngineForServing(&eng));
}

test "qwen4 plan: abortExec on wide Exec and qwen4_sample_plan.begin both release the wide-arena tail lease" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const core = @import("../tensor/core.zig");
    const qwen4_plan = @import("qwen4_plan.zig");
    const sample_plan = @import("qwen4_sample_plan.zig");
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);

    const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
    try core.arenaFor(.{ .g = 2 * page, .h = page, .replicas = 2, .alignment = 256, .keep = page });
    defer core.arenaRelease() catch {};

    var eng: expert_stream_mod.Engine = undefined;
    eng.layers = &.{};
    eng.pending = @splat(null);
    eng.s = mlx.engine.stream();

    var plans: qwen4_plan.Plans = .{
        .gpa = a,
        .reach = 1,
        .host = .{ .alias_engine = &eng, .has_arena = false },
        .sample = .{ .planned = true },
    };
    defer plans.deinit();
    defer plans.releaseAliasLease() catch {};

    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.s = mlx.engine.stream();
    xfm.qk_angle_cache = @splat(.{});
    xfm.qk_angle_cache_owned = false;
    xfm.arch_state = .{};
    qwen4_state.of(&xfm).plans = &plans;
    try sample_plan.makeTokens(&xfm, &plans.sample);

    // 1. Mid-wide abort via `qwen4_plan.abortExec` MUST call abortWide AND release the tail lease.
    var ex = try qwen4_plan.beginExec(&xfm, true);
    try testing.expect(core.arenaLeaseHeld());
    qwen4_plan.abortExec(&ex);
    try testing.expect(!core.arenaLeaseHeld());

    // 2. Narrow `qwen4_sample_plan.begin` MUST release a held wide-arena tail lease.
    var ex2 = try qwen4_plan.beginExec(&xfm, true);
    try qwen4_plan.endExec(&ex2);
    try testing.expect(core.arenaLeaseHeld());
    try testing.expect(try sample_plan.begin(&xfm, .{ .entry = .step, .greedy = true }));
    defer sample_plan.fail(&xfm);
    try testing.expect(!core.arenaLeaseHeld());
    try sample_plan.end(&xfm);

    // 3. `glueBegin` releases a held tail lease and `glueEnd` failure disarms `glue_guard` so `glueAbort` does not double-abort.
    const qwen4_arch = @import("arch.zig");
    var ex3 = try qwen4_plan.beginExec(&xfm, true);
    try qwen4_plan.endExec(&ex3);
    try testing.expect(core.arenaLeaseHeld());
    try testing.expect(try qwen4_arch.glueBegin(&xfm));
    try testing.expect(!core.arenaLeaseHeld());
    try testing.expect(plans.glue_guard.active);
    var escaped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(escaped);
    try mlx.check(mlx.engine.freshArray(&escaped, &[_]c_int{4}, .float32));
    try expectError(error.PlanEscape, qwen4_arch.glueEnd(&xfm));
    try testing.expect(!plans.glue_guard.active);
    qwen4_arch.glueAbort(&xfm); // idempotent no-op after glueEnd failure
}

fn checkCoolerRow32OnFixture(comptime fixture_env: [:0]const u8, comptime verify_slots: usize, comptime verify_seq: usize, comptime expect_trellis: bool) !void {
    const contract = @import("../cooler_contract_test.zig");
    const core = @import("../tensor/core.zig");
    const arch_handle = @import("../arch/handle.zig");
    const arch_sched = @import("../arch/sched.zig");
    const arch_state = @import("../arch/handle.zig");
    const mtp_policy = @import("../mtp_policy.zig");
    const qwen4_plan = @import("qwen4_plan.zig");
    const qwen4_store = @import("qwen4_store.zig");

    if (arch_sched.hwJoinedRowsMax() <= 16) return error.SkipZigTest;

    const Runner = struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            var ld: contract.Load = undefined;
            try ld.prepare(C, dir, true);
            const verify_cap: ?usize = if (@hasDecl(C, "specTokens")) mtp_policy.mtpVerifyDraftsMax(&ld.config) else null;
            try ld.loadServedWith(dir, verify_cap);
            defer _ = ld.close();

            const cap = arch_sched.hwJoinedRowsMax();
            try testing.expectEqual(@as(?usize, cap), arch_sched.rowCap(&ld.config));
            try testing.expectEqual(cap, arch_sched.coolerRows(&ld.config).rows);

            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            defer arch_sched.endRequest(&ld.config);

            const max_slots: usize = 32;
            const slots = try a.alloc(*Trunk.SpecWarmSlot, max_slots);
            defer a.free(slots);
            var made: usize = 0;
            defer for (slots[0..made]) |sl| {
                arch_state.releaseGroup(ld.xfm, &sl.ctx) catch {};
                sl.deinit(ld.xfm.allocator);
            };
            const prompt_len: usize = @min(ids.len, 12);
            const prompt_i32 = try a.alloc(i32, prompt_len);
            defer a.free(prompt_i32);
            for (prompt_i32, 0..) |*dst, i| dst.* = @intCast(ids[i]);
            for (0..max_slots) |i| {
                slots[i] = try Trunk.SpecWarmSlot.init(ld.xfm, ld.xfm.cache.config, prompt_len + 16);
                made += 1;
                try qwen4_store.reserveFor(ld.xfm, &slots[i].cache, slots[i].entries, prompt_len + 16, null);
                const p_arr = (try qwen4_plan.idsInput(ld.xfm, prompt_i32)) orelse return error.UnexpectedNull;
                defer _ = mlx.mlx_array_free(p_arr);
                slots[i].ctx.skip_lm_head = true;
                defer slots[i].ctx.skip_lm_head = false;
                const lg = try ld.xfm.forwardWith(&slots[i].ctx, p_arr);
                defer _ = mlx.mlx_array_free(lg);
                try mlx.check(mlx.mlx_array_eval(lg));
            }

            const ctxs = try a.alloc(*ForwardCtx, max_slots);
            defer a.free(ctxs);
            const toks = try a.alloc(u32, max_slots);
            defer a.free(toks);
            for (0..max_slots) |i| {
                ctxs[i] = &slots[i].ctx;
                toks[i] = ids[i % ids.len];
            }

            const tok_rows = try a.alloc(mlx.mlx_array, verify_slots);
            defer a.free(tok_rows);
            var built_rows: usize = 0;
            defer for (tok_rows[0..built_rows]) |arr| {
                _ = mlx.mlx_array_free(arr);
            };
            const row_buf = try a.alloc(i32, verify_seq);
            defer a.free(row_buf);
            for (0..verify_slots) |i| {
                for (row_buf, 0..) |*dst, j| dst.* = @intCast(ids[(i + j) % ids.len]);
                tok_rows[i] = (try qwen4_plan.idsInput(ld.xfm, row_buf)) orelse return error.UnexpectedNull;
                built_rows += 1;
            }

            try testing.expect(core.poolGate() == .refuse);
            const late0 = mlx.engine.latePipelines();
            const asks0 = core.stats().closed_asks;

            // 1. Joined decode at 17, 23, 31 (64-expert joined-MoE cliff), and 32 concurrent slots on sealed Cooler plans.
            for ([_]usize{ 17, 23, 31, 32 }) |n| {
                const trellis0 = qwen4_common.trellis_rows_joined;
                var hidden_out: ?[]mlx.mlx_array = null;
                const lgs = try qwen4_forward.forwardQwen4DecodeRows(ld.xfm, toks[0..n], ctxs[0..n], &hidden_out);
                defer {
                    for (lgs) |arr| _ = mlx.mlx_array_free(arr);
                    ld.xfm.allocator.free(lgs);
                    if (hidden_out) |hs| {
                        for (hs) |arr| _ = mlx.mlx_array_free(arr);
                        ld.xfm.allocator.free(hs);
                    }
                }
                {
                    const ev = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(ev);
                    for (lgs) |arr| _ = mlx.mlx_vector_array_append_value(ev, arr);
                    if (hidden_out) |hs| {
                        for (hs) |arr| _ = mlx.mlx_vector_array_append_value(ev, arr);
                    }
                    try mlx.check(mlx.mlx_eval(ev));
                }
                try testing.expectEqual(n, lgs.len);
                if (expect_trellis) try testing.expect(qwen4_common.trellis_rows_joined > trellis0);
            }

            // 2. Joined verify at >16 total rows (`verify_slots * verify_seq`).
            {
                const out_lgs = try a.alloc(mlx.mlx_array, verify_slots);
                defer a.free(out_lgs);
                const out_last = try a.alloc(mlx.mlx_array, verify_slots);
                defer a.free(out_last);
                const out_all = try a.alloc(mlx.mlx_array, verify_slots);
                defer a.free(out_all);
                const grp0 = qwen4_common.mtp_verify_moe_group_graphs;
                const trellis_v0 = qwen4_common.trellis_rows_joined;
                const lm0 = qwen4_common.mtp_verify_lmhead_rows_calls;
                const attn0 = qwen4_common.mtp_verify_attn_rows_calls;
                const gdn0 = qwen4_common.mtp_verify_gdn_rows_calls;
                try ld.xfm.forwardRowAxisVerify(tok_rows, ctxs[0..verify_slots], out_lgs, out_last, out_all, null, null);
                defer {
                    ld.xfm.releaseJoinedVerifyLogits();
                    for (0..verify_slots) |i| {
                        _ = mlx.mlx_array_free(out_lgs[i]);
                        _ = mlx.mlx_array_free(out_last[i]);
                        _ = mlx.mlx_array_free(out_all[i]);
                    }
                }
                {
                    const ev = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(ev);
                    for (0..verify_slots) |i| {
                        _ = mlx.mlx_vector_array_append_value(ev, out_lgs[i]);
                        _ = mlx.mlx_vector_array_append_value(ev, out_last[i]);
                        _ = mlx.mlx_vector_array_append_value(ev, out_all[i]);
                    }
                    try mlx.check(mlx.mlx_eval(ev));
                }
                for (0..verify_slots) |i| {
                    try testing.expectEqual(@as(c_int, verify_seq), mlx.getShape(out_lgs[i])[1]);
                }
                try testing.expectEqual(grp0 + 1, qwen4_common.mtp_verify_moe_group_graphs);
                if (expect_trellis) {
                    try testing.expect(qwen4_common.trellis_rows_joined > trellis_v0);
                    try testing.expect(qwen4_common.mtp_verify_attn_rows_calls > attn0);
                    try testing.expect(qwen4_common.mtp_verify_lmhead_rows_calls > lm0);
                    if (ld.config.hidden_size == 2560) try testing.expect(qwen4_common.mtp_verify_gdn_rows_calls > gdn0);
                } else if (qwen4_test_support.joinedRowsTrunk(ld.xfm)) {
                    try testing.expect(qwen4_common.mtp_verify_lmhead_rows_calls > lm0);
                    try testing.expect(qwen4_common.mtp_verify_attn_rows_calls > attn0);
                    try testing.expect(qwen4_common.mtp_verify_gdn_rows_calls > gdn0);
                }
            }

            try testing.expectEqual(late0, mlx.engine.latePipelines());
            try testing.expectEqual(asks0, core.stats().closed_asks);
        }
    };
    try contract.servedOn("qwen4", &.{fixture_env}, Runner.run);
}

test "qwen4 cooler: planned 32-row joined decode and 24-row joined verify run on STQ trunk with zero PlanEscape and zero late pipelines (QWEN4_STQ_TINY)" {
    try checkCoolerRow32OnFixture("QWEN4_STQ_TINY", 6, 4, true);
}

test "qwen4 cooler: planned 32-row joined decode and 32-row joined verify run on affine trunk with zero PlanEscape and zero late pipelines (QWEN4_TEST_MODEL)" {
    try checkCoolerRow32OnFixture("QWEN4_TEST_MODEL", 8, 4, false);
}

test "qwen4 plan: non-NAX without MTP routes multi-row forwards (2..9) to wide arena without WideFull (QWEN4_STQ_TINY)" {
    const contract = @import("../cooler_contract_test.zig");
    const core = @import("../tensor/core.zig");
    const qwen4_arch = @import("arch.zig");
    const qwen4_plan = @import("qwen4_plan.zig");
    const sushi_exl3 = @import("sushi_exl3");
    try contract.servedOn("qwen4", &.{"QWEN4_STQ_TINY"}, struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const no_nax = sushi_exl3.device.forceMatrix(false);
            defer no_nax.end();

            var ld: contract.Load = undefined;
            try ld.openLight(C, dir, true);
            defer _ = ld.close();

            // Simulate a non-NAX pack with no MTP head (`has_mtp = false`) and rebuild plans via `planBuild`.
            if (qwen4_state.of(ld.xfm).mtp) |*m| {
                m.deinit(ld.xfm.allocator);
                qwen4_state.of(ld.xfm).mtp = null;
            }
            if (qwen4_state.of(ld.xfm).plans) |old| {
                old.deinit();
                ld.xfm.allocator.destroy(old);
                qwen4_state.of(ld.xfm).plans = null;
            }
            if (qwen4_state.of(ld.xfm).recorded) |old| {
                old.deinit();
                ld.xfm.allocator.destroy(old);
                qwen4_state.of(ld.xfm).recorded = null;
            }
            try testing.expectEqual(@as(c_int, 1), qwen4_plan.narrowMaxRows(ld.xfm));

            try qwen4_arch.planBuild(ld.xfm);
            const plans = qwen4_state.of(ld.xfm).plans orelse return error.TestUnexpectedResult;
            try testing.expect(!plans.has_mtp);

            // Every width across the non-NAX PROJECT_ROWS_MAX (8 -> 9) cliff and cooler_warm narrow_max (17)
            // must succeed with zero WideFull when `has_mtp == false`.
            var tok_buf: [17]i32 = undefined;
            for (&tok_buf, 0..) |*dst, i| dst.* = @intCast(ids[i % ids.len]);
            for ([_]usize{ 1, 2, 8, 9, 10, 17 }) |w| {
                const slot = try Qwen4TestSlot.initWith(testing.allocator, ld.xfm.config.num_hidden_layers, plans.kv);
                defer slot.deinit(testing.allocator);
                const in_ids = (try qwen4_plan.idsInput(ld.xfm, tok_buf[0..w])) orelse try mlx.newData(tok_buf[0..w].ptr, &[_]c_int{ 1, @intCast(w) }, .int32);
                defer _ = mlx.mlx_array_free(in_ids);
                const logits = try qwen4_forward.forwardQwen4With(ld.xfm, &slot.ctx, in_ids);
                defer _ = mlx.mlx_array_free(logits);
                try mlx.check(mlx.mlx_array_eval(logits));
                try testing.expectEqual(@as(c_int, @intCast(w)), mlx.getShape(logits)[1]);
            }

            // Non-vacuity check: routing `tok_seq = 9` (past PROJECT_ROWS_MAX=8, engaging gemm_simdmat)
            // into a solo (`joined = 1`, `has_mtp = false`) narrow arena must fail with `error.WideFull`
            // and latch `refused_wide.narrow = true` ("WideFull: a narrow execution's").
            const solo_plans = try qwen4_plan.record(ld.xfm, ld.xfm.allocator, plans.reach, plans.kv, 1);
            defer {
                solo_plans.deinit();
                ld.xfm.allocator.destroy(solo_plans);
            }
            _ = try qwen4_plan.regionAt(ld.xfm, solo_plans, @min(@as(usize, 64), solo_plans.reach));
            plans.host.deinit();
            try qwen4_plan.makeArenaWithBorrowBudget(ld.xfm, solo_plans, null, .within_wide);
            qwen4_state.of(ld.xfm).plans = solo_plans;
            defer {
                solo_plans.host.deinit();
                qwen4_state.of(ld.xfm).plans = plans;
            }
            const fail_slot = try Qwen4TestSlot.initWith(testing.allocator, ld.xfm.config.num_hidden_layers, solo_plans.kv);
            defer fail_slot.deinit(testing.allocator);
            try @import("qwen4_store.zig").reserveFor(ld.xfm, &fail_slot.cache, fail_slot.entries, 16, null);
            const in9 = (try qwen4_plan.idsInput(ld.xfm, tok_buf[0..9])) orelse try mlx.newData(tok_buf[0..9].ptr, &[_]c_int{ 1, 9 }, .int32);
            defer _ = mlx.mlx_array_free(in9);
            var ex = try qwen4_plan.beginExec(ld.xfm, false);
            defer qwen4_plan.abortExec(&ex);
            const res = qwen4_forward.forwardQwen4With(ld.xfm, &fail_slot.ctx, in9);
            if (res) |lg| {
                _ = mlx.mlx_array_free(lg);
                return error.TestExpectedError;
            } else |err| {
                try testing.expect(err == error.WideFull or err == error.MlxError);
                try testing.expect(core.refused_wide != null and core.refused_wide.?.narrow);
                try testing.expect(core.refused_wide.?.asked > core.refused_wide.?.room);
                var said: [512]u8 = undefined;
                const msg = mlx.takeError(&said) orelse "";
                try testing.expect(std.mem.indexOf(u8, msg, "WideFull: a narrow execution's") != null);
            }
        }
    }.run);
}

test "qwen4 BF16 loads resident by default with PLE on SSD, matches streamed BF16 on Cooler and MLX, and runs MTP and PLE-less qwen4_moe (QWEN4_BF16_TINY)" {
    try mlx.requireGpu();
    const t = testing;
    const a = t.allocator;
    const io = t.io;
    const dir = std.mem.span(std.c.getenv("QWEN4_BF16_TINY") orelse return error.SkipZigTest);
    const cooler_side = @import("../cooler_side.zig");
    const qwen4_load = @import("qwen4_load.zig");
    const qwen4_contract = @import("qwen4_contract.zig");
    const model_discovery = @import("../model_discovery.zig");

    // 1. Discovery & billing: pure PLE shards excluded from bytes_on_disk; residentLoadBytes excludes all PLE tensors.
    const probe = try model_discovery.probeModelDir(io, a, dir);
    try t.expect(probe.bytes_on_disk != null and probe.bytes_on_disk.? > 0);
    if (probe.bytes_total) |tot| try t.expect(probe.bytes_on_disk.? < tot);

    const prompt = [_]u32{ 5, 17, 29, 41, 53, 65, 77, 89 };
    const n_gen: u32 = 6;

    // Helper: load QWEN4_BF16_TINY on MLX or Cooler, resident or streamed, and run greedy + optional MTP tokens.
    const Runner = struct {
        fn runGreedy(
            alloc: std.mem.Allocator,
            io_arg: std.Io,
            model_dir: []const u8,
            use_cooler: bool,
            streamed: bool,
            bf16_kernels: bool,
            ids: []const u32,
            n: u32,
            check_mtp: bool,
        ) !struct { tokens: []u32, logits: []f32 } {
            var cfg = try model_parse.parseConfig(io_arg, alloc, model_dir);
            defer cfg.deinit(alloc);
            try t.expect(cfg.supportsExpertStreaming() and !cfg.expertStreamingRequired());
            if (streamed) {
                cfg.expert_streaming = true;
                cfg.stream_mtp_head = false;
                cfg.expert_cache_bytes = 64 << 20;
                cfg.expert_source_dir = try alloc.dupe(u8, model_dir);
            }
            cooler_side.forTest(&cfg, use_cooler);
            if (!streamed) {
                const res_bill = (try qwen4_load.residentLoadBytes(io_arg, alloc, model_dir, &cfg, false, true)) orelse return error.TestUnexpectedResult;
                try t.expect(res_bill > 0);
            }
            var weights = try model_weights.loadWeightsForConfig(io_arg, alloc, model_dir, &cfg, false);
            defer weights.deinit();
            model_weights.resolveWeightPrefix(&cfg, &weights);
            var xfm = try Trunk.init(io_arg, alloc, cfg, &weights);
            defer xfm.deinit();
            xfm.expert_bf16_kernels = bf16_kernels;
            try t.expectEqual(streamed, xfm.config.expert_streaming);
            // PLE table must stay on SSD via sharded BF16 pread on BOTH resident and streamed loads.
            const st = qwen4_state.ofConst(&xfm).model orelse return error.TestUnexpectedResult;
            if (cfg.ple_layer_idx >= 0) {
                try t.expect(st.table.bf16 != null);
            } else {
                try t.expect(st.table.bf16 == null and st.table.rows == 0);
            }
            if (!streamed) {
                try t.expect(xfm.expert_stream == null);
                try t.expect(qwen4_state.ofConst(&xfm).mtp != null);
            }
            // Capture prefill last-token logits for cosine parity against streamed BF16.
            var prompt_i32: [8]i32 = undefined;
            for (ids, 0..) |id, i| prompt_i32[i] = @intCast(id);
            const slot = try Qwen4TestSlot.initWith(alloc, xfm.config.num_hidden_layers, xfm.cache.config);
            defer slot.deinit(alloc);
            const prefill_logits = try slot.forward(&xfm, prompt_i32[0..ids.len]);
            defer _ = mlx.mlx_array_free(prefill_logits);
            const sh = mlx.getShape(prefill_logits);
            var last_logits = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(last_logits);
            try mlx.check(mlx.mlx_slice(&last_logits, prefill_logits, &[_]c_int{ 0, sh[1] - 1, 0 }, 3, &[_]c_int{ 1, sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, xfm.s));
            const logits_f32 = try qwen4ReadF32(alloc, last_logits, xfm.s);
            errdefer alloc.free(logits_f32);

            var tok = @import("../text/tokenizer.zig").Tokenizer.initEmpty(alloc);
            defer tok.deinit();
            var gen = try @import("../prefill_job.zig").init(io_arg, alloc, &xfm, &tok, ids, n, .{ .temperature = 0.0 }, &.{});
            defer gen.deinit(alloc);
            var out = try alloc.alloc(u32, n);
            errdefer alloc.free(out);
            for (0..n) |i| out[i] = (try gen.next(alloc)) orelse return error.TestUnexpectedResult;
            if (check_mtp and !streamed and use_cooler) {
                try t.expectEqual(@as(usize, 0), try qwen4_contract.weightsOutsideRegions(&xfm));
                // Verify resident BF16 MTP rounds execute cleanly on Cooler.
                var spec = try qwen4_contract.specTokens(alloc, &xfm, ids, n);
                defer spec.deinit(alloc);
                try t.expectEqual(@as(usize, n), spec.items.len);
            }
            return .{ .tokens = out, .logits = logits_f32 };
        }

        fn cosine(x: []const f32, y: []const f32) f64 {
            var dot: f64 = 0;
            var nx: f64 = 0;
            var ny: f64 = 0;
            for (x, y) |a_v, b_v| {
                const fa: f64 = a_v;
                const fb: f64 = b_v;
                dot += fa * fb;
                nx += fa * fa;
                ny += fb * fb;
            }
            return dot / (@sqrt(nx) * @sqrt(ny));
        }
    };

    const was_eng = mlx.engine.enabled;
    defer @import("../test_support.zig").restoreEngine(was_eng);
    mlx.engine.enable();

    // 2. Compare resident BF16 against streamed BF16 (same gather_mm path -> exact token + logit parity,
    //    and default fused-kernel streamed path -> > 0.999 logit cosine).
    const mlx_streamed = try Runner.runGreedy(a, io, dir, false, true, false, &prompt, n_gen, false);
    defer a.free(mlx_streamed.tokens);
    defer a.free(mlx_streamed.logits);
    const mlx_resident = try Runner.runGreedy(a, io, dir, false, false, false, &prompt, n_gen, false);
    defer a.free(mlx_resident.tokens);
    defer a.free(mlx_resident.logits);
    try t.expectEqualSlices(u32, mlx_streamed.tokens, mlx_resident.tokens);
    const cos_mlx = Runner.cosine(mlx_streamed.logits, mlx_resident.logits);
    errdefer std.debug.print("cos_mlx={d:.6}\n", .{cos_mlx});
    try t.expect(cos_mlx > 0.99999);

    const cooler_streamed = try Runner.runGreedy(a, io, dir, true, true, false, &prompt, n_gen, false);
    defer a.free(cooler_streamed.tokens);
    defer a.free(cooler_streamed.logits);
    const cooler_resident = try Runner.runGreedy(a, io, dir, true, false, false, &prompt, n_gen, true);
    defer a.free(cooler_resident.tokens);
    defer a.free(cooler_resident.logits);
    try t.expectEqualSlices(u32, cooler_streamed.tokens, cooler_resident.tokens);
    const cos_cooler = Runner.cosine(cooler_streamed.logits, cooler_resident.logits);
    errdefer std.debug.print("cos_cooler={d:.6}\n", .{cos_cooler});
    try t.expect(cos_cooler > 0.99999);

    const cooler_streamed_fused = try Runner.runGreedy(a, io, dir, true, true, true, &prompt, 1, false);
    defer a.free(cooler_streamed_fused.tokens);
    defer a.free(cooler_streamed_fused.logits);
    const cos_fused = Runner.cosine(cooler_streamed_fused.logits, cooler_resident.logits);
    errdefer std.debug.print("cos_fused={d:.6}\n", .{cos_fused});
    try t.expect(cos_fused > 0.999);

    // 3. `qwen4_moe` with `ple_layer_ids: []` (no PLE table required) loads and generates cleanly resident.
    {
        var tmp = t.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try @import("../test_support.zig").linkInto(tmp.dir, dir, &.{"config.json"});
        var src_dir = try std.Io.Dir.openDirAbsolute(io, dir, .{});
        defer src_dir.close(io);
        const raw_cfg = try src_dir.readFileAlloc(io, "config.json", a, .limited(1 << 20));
        defer a.free(raw_cfg);
        // Rewrite model_type to qwen4_moe / qwen4_moe_text and empty ple_layer_ids (handles pretty-printed JSON).
        const r1 = try std.mem.replaceOwned(u8, a, raw_cfg, "\"qwen4_exp_text\"", "\"qwen4_moe_text\"");
        defer a.free(r1);
        const r2 = try std.mem.replaceOwned(u8, a, r1, "\"qwen4_exp\"", "\"qwen4_moe\"");
        defer a.free(r2);
        const ple_pos = std.mem.indexOf(u8, r2, "\"ple_layer_ids\"") orelse return error.TestUnexpectedResult;
        const ple_end = std.mem.indexOfScalarPos(u8, r2, ple_pos, ']') orelse return error.TestUnexpectedResult;
        const r3 = try std.mem.concat(a, u8, &.{ r2[0..ple_pos], "\"ple_layer_ids\": []", r2[ple_end + 1 ..] });
        defer a.free(r3);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = r3 });
        var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
        const no_ple_dir = tmp_buf[0..try tmp.dir.realPath(io, &tmp_buf)];
        const no_ple = try Runner.runGreedy(a, io, no_ple_dir, true, false, false, &prompt, 3, false);
        defer a.free(no_ple.tokens);
        defer a.free(no_ple.logits);
        try t.expectEqual(@as(usize, 3), no_ple.tokens.len);
    }
}

test "qwen4 cooler: batched MTP head (s_max=1 fused mixer + unpadded per-slot SDPA + QSA gather) matches solo with zero PlanEscape and zero late pipelines (QWEN4_STQ_TINY)" {
    const contract = @import("../cooler_contract_test.zig");
    const core = @import("../tensor/core.zig");
    const arch_handle = @import("../arch/handle.zig");
    const arch_sched = @import("../arch/sched.zig");
    const mtp_policy = @import("../mtp_policy.zig");
    const qwen4_store = @import("qwen4_store.zig");

    const Runner = struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const qwen4_plan = @import("qwen4_plan.zig");
            const a = testing.allocator;
            var ld: contract.Load = undefined;
            try ld.prepare(C, dir, true);
            const verify_cap: ?usize = if (@hasDecl(C, "specTokens")) mtp_policy.mtpVerifyDraftsMax(&ld.config) else null;
            try ld.loadServedWith(dir, verify_cap);
            defer _ = ld.close();

            const xfm = ld.xfm;
            const s = xfm.s;
            try testing.expect(qwen4_state.ofConst(xfm).mtp != null);

            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            defer arch_sched.endRequest(&ld.config);
            try testing.expect(core.poolGate() == .refuse);

            const N: usize = 4;
            const budget: usize = xfm.config.indexer_budget;
            const ratio: usize = xfm.config.indexer_compress_ratio;
            // Start slots below QSA budget with ragged depths, then step across budget+ratio into QSA batched gather.
            const seed_lens = [N]usize{ 2, 4, 3, 5 };
            const extra_steps: usize = (budget + ratio) - 2 + 2;
            const max_kv: usize = 5 + extra_steps + 6;

            // Capture a real trunk stream sequence on Cooler to feed the MTP head.
            var cap_slot = try Trunk.SpecWarmSlot.init(xfm, xfm.cache.config, max_kv);
            defer {
                arch_handle.releaseGroup(xfm, &cap_slot.ctx) catch {};
                cap_slot.deinit(xfm.allocator);
            }
            try qwen4_store.reserveFor(xfm, &cap_slot.cache, cap_slot.entries, max_kv, null);
            const p_len: usize = @min(ids.len, 16);
            const p_i32 = try a.alloc(i32, p_len);
            defer a.free(p_i32);
            for (p_i32, 0..) |*dst, idx| dst.* = @intCast(ids[idx]);
            var cap_stream = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cap_stream);
            {
                const p_arr = (try qwen4_plan.idsInput(xfm, p_i32)) orelse return error.UnexpectedNull;
                defer _ = mlx.mlx_array_free(p_arr);
                cap_slot.ctx.skip_lm_head = true;
                qwen4_state.ctxOf(&cap_slot.ctx).capture_stream_all = &cap_stream;
                defer {
                    cap_slot.ctx.skip_lm_head = false;
                    qwen4_state.ctxOf(&cap_slot.ctx).capture_stream_all = null;
                }
                const lg = try xfm.forwardWith(&cap_slot.ctx, p_arr);
                defer _ = mlx.mlx_array_free(lg);
                try mlx.check(mlx.mlx_array_eval(cap_stream));
            }

            var solo: [N]qwen4_mtp.Qwen4MtpState = undefined;
            var bat: [N]qwen4_mtp.Qwen4MtpState = undefined;
            var solo_h: [N]mlx.mlx_array = @splat(.{ .ctx = null });
            var bat_h: [N]mlx.mlx_array = @splat(.{ .ctx = null });
            for (0..N) |k| {
                solo[k] = try qwen4_mtp.qwen4MtpStateNew(xfm);
                bat[k] = try qwen4_mtp.qwen4MtpStateNew(xfm);
                solo[k].pos_base = @intCast(1 + (k % 2) * 5);
                bat[k].pos_base = solo[k].pos_base;
                for ([_]*qwen4_mtp.Qwen4MtpState{ &solo[k], &bat[k] }) |st| {
                    var live = qwen4_mtp.qwen4MtpLiveState(st);
                    try qwen4_store.reserveMtpLive(xfm, &live, max_kv);
                }
                // Seed each slot to its ragged initial length via solo history append (still below QSA budget).
                const slen: c_int = @intCast(seed_lens[k]);
                const csh = mlx.getShape(cap_stream);
                var seed_stream = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(seed_stream);
                const glue = try arch_handle.beginGlue(xfm);
                errdefer glue.abort();
                try mlx.check(mlx.mlx_slice(&seed_stream, cap_stream, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, slen, csh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                try glue.keep(&seed_stream);
                try glue.end();
                const seed_toks = (try qwen4_plan.idsInput(xfm, p_i32[0..seed_lens[k]])) orelse return error.UnexpectedNull;
                defer _ = mlx.mlx_array_free(seed_toks);
                const os = try qwen4_mtp.qwen4MtpForwardOn(xfm, &solo[k], seed_stream, seed_toks, solo[k].pos_base, null, .last_row);
                defer if (os.logits.ctx != null) {
                    _ = mlx.mlx_array_free(os.logits);
                };
                const ob = try qwen4_mtp.qwen4MtpForwardOn(xfm, &bat[k], seed_stream, seed_toks, bat[k].pos_base, null, .last_row);
                defer if (ob.logits.ctx != null) {
                    _ = mlx.mlx_array_free(ob.logits);
                };
                solo_h[k] = os.stream;
                bat_h[k] = ob.stream;
            }
            defer for (0..N) |k| {
                solo[k].deinit();
                bat[k].deinit();
                if (solo_h[k].ctx != null) _ = mlx.mlx_array_free(solo_h[k]);
                if (bat_h[k].ctx != null) _ = mlx.mlx_array_free(bat_h[k]);
            };

            const eqBf16 = struct {
                fn check(a_arr: mlx.mlx_array, b_arr: mlx.mlx_array) !bool {
                    try mlx.check(mlx.mlx_array_eval(a_arr));
                    try mlx.check(mlx.mlx_array_eval(b_arr));
                    const na = mlx.mlx_array_size(a_arr);
                    const nb = mlx.mlx_array_size(b_arr);
                    if (na != nb) return false;
                    const pa = mlx.mlx_array_data_bfloat16(a_arr) orelse return error.Unreadable;
                    const pb = mlx.mlx_array_data_bfloat16(b_arr) orelse return error.Unreadable;
                    return std.mem.eql(u16, pa[0..na], pb[0..nb]);
                }
            }.check;

            const late0 = mlx.engine.latePipelines();
            const asks0 = core.stats().closed_asks;

            // Step through:
            // - below QSA budget (hits Cooler unpadded per-slot SDPA + s_max=1 fused mixer),
            // - straddling QSA budget and past budget+ratio (hits qsaBatchedAttn + s_max=1 fused mixer),
            // - all 3 project modes (.mixed_last_row, .last_row, .none).
            const projs = [_]qwen4_mtp.Qwen4MtpProject{ .mixed_last_row, .last_row, .none };
            for (0..extra_steps) |step| {
                const proj = projs[step % projs.len];
                var tok_arrs: [N]mlx.mlx_array = @splat(.{ .ctx = null });
                defer for (tok_arrs) |arr| {
                    if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
                };
                var solo_outs: [N]qwen4_mtp.Qwen4MtpOut = undefined;
                var solo_built: usize = 0;
                defer for (solo_outs[0..solo_built]) |o| {
                    if (o.logits.ctx != null) _ = mlx.mlx_array_free(o.logits);
                    if (o.stream.ctx != null) _ = mlx.mlx_array_free(o.stream);
                    if (o.mixed.ctx != null) _ = mlx.mlx_array_free(o.mixed);
                };
                var brows: [N]qwen4_mtp.Qwen4MtpBatchRow = undefined;
                for (0..N) |k| {
                    const tid = [_]i32{p_i32[(step + k) % p_len]};
                    tok_arrs[k] = (try qwen4_plan.idsInput(xfm, &tid)) orelse return error.UnexpectedNull;
                    const pos_s = solo[k].pos_base + @as(c_int, @intCast(solo[k].seq_offset));
                    const pos_b = bat[k].pos_base + @as(c_int, @intCast(bat[k].seq_offset));
                    try testing.expectEqual(pos_s, pos_b);
                    solo_outs[k] = try qwen4_mtp.qwen4MtpForwardOn(xfm, &solo[k], solo_h[k], tok_arrs[k], pos_s, null, proj);
                    solo_built = k + 1;
                    brows[k] = .{ .st = &bat[k], .stream = bat_h[k], .token_ids = tok_arrs[k], .pos_offset = pos_b };
                }
                const bat_outs = try qwen4_mtp.qwen4MtpForwardBatched(xfm, &brows, proj, 3);
                defer {
                    for (bat_outs) |o| {
                        if (o.logits.ctx != null) _ = mlx.mlx_array_free(o.logits);
                        if (o.stream.ctx != null) _ = mlx.mlx_array_free(o.stream);
                        if (o.mixed.ctx != null) _ = mlx.mlx_array_free(o.mixed);
                    }
                    xfm.allocator.free(bat_outs);
                }

                // Every slot's post-MLP stream AND projection output must match solo bit-for-bit.
                for (0..N) |k| {
                    const eq_s = try eqBf16(solo_outs[k].stream, bat_outs[k].stream);
                    if (!eq_s) {
                        std.debug.print("[cooler mtp batch] step={d} proj={s} row={d} kv={d} stream MISMATCH\n", .{ step, @tagName(proj), k, bat[k].seq_offset });
                    }
                    try testing.expect(eq_s);
                    switch (proj) {
                        .last_row => {
                            const eq_l = try eqBf16(solo_outs[k].logits, bat_outs[k].logits);
                            if (!eq_l) {
                                std.debug.print("[cooler mtp batch] step={d} proj=last_row row={d} kv={d} logits MISMATCH\n", .{ step, k, bat[k].seq_offset });
                            }
                            try testing.expect(eq_l);
                        },
                        .mixed_last_row => {
                            const eq_m = try eqBf16(solo_outs[k].mixed, bat_outs[k].mixed);
                            if (!eq_m) {
                                std.debug.print("[cooler mtp batch] step={d} proj=mixed_last_row row={d} kv={d} mixed MISMATCH\n", .{ step, k, bat[k].seq_offset });
                            }
                            try testing.expect(eq_m);
                        },
                        .none => {
                            try testing.expect(bat_outs[k].logits.ctx == null);
                            try testing.expect(bat_outs[k].mixed.ctx == null);
                        },
                        .all_rows => unreachable,
                    }
                    _ = mlx.mlx_array_free(solo_h[k]);
                    _ = mlx.mlx_array_free(bat_h[k]);
                    solo_h[k] = mlx.mlx_array_new();
                    bat_h[k] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_array_set(&solo_h[k], solo_outs[k].stream));
                    try mlx.check(mlx.mlx_array_set(&bat_h[k], bat_outs[k].stream));
                }
            }

            const late1 = mlx.engine.latePipelines();
            const asks1 = core.stats().closed_asks;
            if (late1 != late0 or asks1 != asks0) {
                std.debug.print("[cooler mtp batch] latePipelines {d}->{d} closed_asks {d}->{d}\n", .{ late0, late1, asks0, asks1 });
            }
            try testing.expectEqual(late0, late1);
            try testing.expectEqual(asks0, asks1);
        }
    };
    try contract.servedOn("qwen4", &.{"QWEN4_STQ_TINY"}, Runner.run);
}

test "qwen vision: a video the scheduler encodes a frame group a step gives forwardVideo's bytes" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const vision_queue = @import("../vision_queue.zig");
    const qwen_vision = @import("qwen_vision.zig");
    var cfg = qwen_vision.tinyConfig();
    cfg.qwen_vision = true;
    var w = try qwen_vision.tinyTower();
    defer w.deinit();
    var enc = try @import("../vision.zig").VisionEncoder.init(a, cfg, &w);
    defer enc.deinit();
    const grid_t: u32 = 3;
    const feat: usize = 3 * 2 * 4 * 4;
    const px = try a.alloc(f32, grid_t * 16 * feat);
    defer a.free(px);
    var prng = std.Random.DefaultPrng.init(11);
    for (px) |*x| x.* = prng.random().float(f32) * 2 - 1;

    const whole = blk: {
        const p = try mlx.newData(px.ptr, &[_]c_int{ @intCast(grid_t * 16), @intCast(feat) }, .float32);
        defer _ = mlx.mlx_array_free(p);
        break :blk try enc.forwardVideoPatches(p, grid_t, 4, 4);
    };
    defer _ = mlx.mlx_array_free(whole);
    try mlx.check(mlx.mlx_array_eval(whole));

    var sch = @import("../scheduler.zig").Scheduler.initForTest(std.testing.io, a);
    sch.io = std.testing.io;
    sch.allocator = a;
    var model: @import("../model_registry.zig").LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = &enc;
    var steps: usize = 1;
    const videos = [_]vision_queue.VisionVideoPixels{.{ .pixels = std.mem.sliceAsBytes(px), .grid_t = grid_t, .grid_h = 4, .grid_w = 4 }};
    var req = vision_queue.VisionEncodeRequest{ .model = &model, .images = &.{}, .videos = &videos, .allocator = a };
    var run = vision_queue.EncodeRun.begin(&sch, &req);
    defer run.end();
    while (run.step() == .more) steps += 1;
    if (req.error_name) |name| {
        defer a.free(name);
        std.debug.print("qwen vision: the stepped encode failed: {s}\n", .{name});
        return error.TestUnexpectedResult;
    }
    const stepped = req.result.?;
    defer _ = mlx.mlx_array_free(stepped);
    try mlx.check(mlx.mlx_array_eval(stepped));
    try std.testing.expectEqual(@as(usize, grid_t), steps);
    try std.testing.expectEqual(@as(usize, grid_t * 4), req.n_video_tokens);
    try std.testing.expectEqualSlices(c_int, mlx.getShape(whole), mlx.getShape(stepped));
    const n = mlx.mlx_array_size(whole) * mlx.mlx_array_itemsize(whole);
    try std.testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(whole).?[0..n], mlx.mlx_array_data_uint8(stepped).?[0..n]);
}

test "R4P-03 qwen4 plan: wide forward with skip_lm_head=false past logits_rows runs without WideFull (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const qp = @import("qwen4_plan.zig");
    const qwen4_contract = @import("qwen4_contract.zig");
    const contract = @import("../cooler_contract_test.zig");
    const qwen4_store = @import("qwen4_store.zig");
    const core = @import("../tensor/core.zig");
    try mlx.requireGpu();
    const raw = std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);

    var ld: contract.Load = undefined;
    try ld.prepare(qwen4_contract, dir, true);
    ld.config.test_skip_warm = true;
    try ld.load(dir);
    defer _ = ld.close();

    const xfm = ld.xfm;
    const reach: usize = 256;
    const kv = @import("../kv_quant.zig").KVQuantConfig.engine_default;
    const p = try qp.record(xfm, t.allocator, reach, kv, 0);
    defer {
        qwen4_state.of(xfm).plans = null;
        p.deinit();
        t.allocator.destroy(p);
    }
    _ = try qp.regionAt(xfm, p, 128);
    try qp.makeArenaWithBorrowBudget(xfm, p, null, .within_wide);
    qwen4_state.of(xfm).plans = p;

    const sl = try qp.DrySlot.init(xfm, t.allocator, kv, false);
    defer sl.deinit();
    sl.ctx.skip_lm_head = false;
    try qwen4_store.reserveFor(xfm, &sl.cache, sl.entries, reach, null);

    var ids_buf: [64]i32 = undefined;
    for (&ids_buf, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % 128);
    const tok_arr = (try qp.idsInput(xfm, &ids_buf)) orelse return error.ExpectedIdsInput;
    defer _ = mlx.mlx_array_free(tok_arr);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const ref0 = core.pool_refusals;

    const out = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok_arr);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const sh = mlx.getShape(out);
    try t.expectEqual(@as(usize, 3), sh.len);
    try t.expectEqual(@as(c_int, 1), sh[0]);
    try t.expectEqual(@as(c_int, 1), sh[1]);
    try t.expectEqual(@as(c_int, @intCast(xfm.config.vocab_size)), sh[2]);
    try t.expectEqual(ref0, core.pool_refusals);
}

test "R4P-02 qwen4 plan: capture_layers retains slices in fixed ring without PlanEscape (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const qp = @import("qwen4_plan.zig");
    const qwen4_contract = @import("qwen4_contract.zig");
    const contract = @import("../cooler_contract_test.zig");
    const qwen4_store = @import("qwen4_store.zig");
    const trunk_mod = @import("../trunk.zig");
    const core = @import("../tensor/core.zig");
    try mlx.requireGpu();
    const raw = std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);

    var ld: contract.Load = undefined;
    try ld.prepare(qwen4_contract, dir, true);
    ld.config.test_skip_warm = true;
    try ld.load(dir);
    defer _ = ld.close();

    const xfm = ld.xfm;
    const reach: usize = 128;
    const kv = @import("../kv_quant.zig").KVQuantConfig.engine_default;
    const p = try qp.record(xfm, t.allocator, reach, kv, 0);
    defer {
        qwen4_state.of(xfm).plans = null;
        p.deinit();
        t.allocator.destroy(p);
    }
    _ = try qp.regionAt(xfm, p, 64);
    try qp.makeArenaWithBorrowBudget(xfm, p, null, .within_wide);
    qwen4_state.of(xfm).plans = p;

    const sl = try qp.DrySlot.init(xfm, t.allocator, kv, false);
    defer sl.deinit();
    try qwen4_store.reserveFor(xfm, &sl.cache, sl.entries, reach, null);

    const cap_ids = [_]u32{0};
    const hidden: c_int = @intCast(xfm.config.hidden_size);
    const hc_hidden: c_int = @intCast(xfm.config.hc_count * xfm.config.hidden_size);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const ref0 = core.pool_refusals;

    {
        var cap_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cap_in);
        var cap_out = [_]mlx.mlx_array{mlx.mlx_array_new()};
        defer _ = mlx.mlx_array_free(cap_out[0]);
        var cl: trunk_mod.CaptureLayers = .{
            .ids = &cap_ids,
            .out = &cap_out,
            .input = &cap_in,
            .hc_mean = xfm.config.hc_count,
        };
        sl.ctx.capture_layers = &cl;
        defer sl.ctx.capture_layers = null;

        const tok = (try qp.idsInput(xfm, &.{7})) orelse return error.ExpectedIdsInput;
        defer _ = mlx.mlx_array_free(tok);
        const out = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        try t.expect(cap_in.ctx != null);
        try t.expect(cap_out[0].ctx != null);
        try mlx.check(mlx.mlx_array_eval(cap_in));
        try mlx.check(mlx.mlx_array_eval(cap_out[0]));
        try t.expectEqualSlices(c_int, &.{ 1, 1, hc_hidden }, mlx.getShape(cap_in));
        try t.expectEqualSlices(c_int, &.{ 1, 1, hidden }, mlx.getShape(cap_out[0]));
        try t.expectEqual(ref0, core.pool_refusals);
    }

    {
        var cap_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cap_in);
        var cap_out = [_]mlx.mlx_array{mlx.mlx_array_new()};
        defer _ = mlx.mlx_array_free(cap_out[0]);
        var cl: trunk_mod.CaptureLayers = .{
            .ids = &cap_ids,
            .out = &cap_out,
            .input = &cap_in,
            .hc_mean = 0,
        };
        sl.ctx.capture_layers = &cl;
        defer sl.ctx.capture_layers = null;

        const tok5 = (try qp.idsInput(xfm, &.{ 1, 2, 3, 4, 5 })) orelse return error.ExpectedIdsInput;
        defer _ = mlx.mlx_array_free(tok5);
        const out5 = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok5);
        defer _ = mlx.mlx_array_free(out5);
        try mlx.check(mlx.mlx_array_eval(out5));
        try t.expect(cap_in.ctx != null);
        try t.expect(cap_out[0].ctx != null);
        try mlx.check(mlx.mlx_array_eval(cap_in));
        try mlx.check(mlx.mlx_array_eval(cap_out[0]));
        try t.expectEqualSlices(c_int, &.{ 1, 5, hc_hidden }, mlx.getShape(cap_in));
        try t.expectEqualSlices(c_int, &.{ 1, 5, hc_hidden }, mlx.getShape(cap_out[0]));
        try t.expectEqual(ref0, core.pool_refusals);
    }

    {
        var over_ids: [20]i32 = undefined;
        for (&over_ids, 0..) |*v, i| v.* = @intCast(i + 1);
        var cap_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cap_in);
        var cap_out = [_]mlx.mlx_array{mlx.mlx_array_new()};
        defer _ = mlx.mlx_array_free(cap_out[0]);
        var cl: trunk_mod.CaptureLayers = .{
            .ids = &cap_ids,
            .out = &cap_out,
            .input = &cap_in,
            .hc_mean = 0,
        };
        sl.ctx.capture_layers = &cl;
        defer sl.ctx.capture_layers = null;

        const tok20 = (try qp.idsInput(xfm, &over_ids)) orelse return error.ExpectedIdsInput;
        defer _ = mlx.mlx_array_free(tok20);
        try t.expectError(error.Qwen4FixedBlocksHeld, qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok20));
        try t.expect(cap_in.ctx == null);
        try t.expectEqual(ref0, core.pool_refusals);
    }
}

test "851 qwen4 plan: wide region sized with M-RoPE covers live multimodal prefill and suffix without WideFull (QWEN4_STQ_TINY)" {
    const t = std.testing;
    const qp = @import("qwen4_plan.zig");
    const qwen4_contract = @import("qwen4_contract.zig");
    const contract = @import("../cooler_contract_test.zig");
    const plan_api = @import("../tensor/plan/plan_api.zig");
    const core = @import("../tensor/core.zig");
    const log = @import("../log.zig");
    try mlx.requireGpu();
    const raw = std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);

    var ld: contract.Load = undefined;
    try ld.prepare(qwen4_contract, dir, true);
    ld.config.test_skip_warm = true;
    try ld.load(dir);
    defer _ = ld.close();

    const xfm = ld.xfm;
    const saved_img = xfm.config.image_token_id;
    const saved_video = xfm.config.video_token_id;
    const saved_qv = xfm.config.qwen_vision;
    const saved_keep = xfm.config.keeps_tower;
    const saved_sec = xfm.config.mrope_section;
    const saved_inter = xfm.config.mrope_interleaved;
    defer {
        xfm.config.image_token_id = saved_img;
        xfm.config.video_token_id = saved_video;
        xfm.config.qwen_vision = saved_qv;
        xfm.config.keeps_tower = saved_keep;
        xfm.config.mrope_section = saved_sec;
        xfm.config.mrope_interleaved = saved_inter;
    }
    const img_id: u32 = 248056;
    xfm.config.image_token_id = img_id;
    xfm.config.video_token_id = 0;
    xfm.config.qwen_vision = true;
    xfm.config.keeps_tower = true;
    xfm.config.mrope_section = .{ 11, 11, 10 };
    xfm.config.mrope_interleaved = true;
    try t.expect(xfm.config.vocab_size > img_id);

    const reach: usize = 256;
    const kv = @import("../kv_quant.zig").KVQuantConfig.engine_default;
    const trial_rows: usize = 64;

    xfm.config.mrope_section = .{ 0, 0, 0 };
    const p_no_mrope = try qp.record(xfm, t.allocator, reach, kv, 0);
    defer {
        p_no_mrope.deinit();
        t.allocator.destroy(p_no_mrope);
    }
    const need_no_mrope = try qp.regionAt(xfm, p_no_mrope, trial_rows);

    xfm.config.mrope_section = .{ 11, 11, 10 };
    const p = try qp.record(xfm, t.allocator, reach, kv, 0);
    defer {
        qwen4_state.of(xfm).plans = null;
        p.deinit();
        t.allocator.destroy(p);
    }
    const need = try qp.regionAt(xfm, p, trial_rows);
    try t.expect(need.scratch >= need_no_mrope.scratch);
    try t.expect(need.host > need_no_mrope.host);

    var plain_wide: plan_api.region.Need = .{};
    try qp.measureProbe(xfm, p, &plain_wide, .{ .kind = .wide, .rows = trial_rows, .n = reach -| trial_rows, .has_img = false, .has_mrope = false, .skip_lm_head = true });
    var mrope_wide: plan_api.region.Need = .{};
    try qp.measureProbe(xfm, p, &mrope_wide, .{ .kind = .wide, .rows = trial_rows, .n = reach -| trial_rows, .has_img = true, .has_mrope = true, .skip_lm_head = true });
    try t.expect(mrope_wide.host > plain_wide.host);
    try t.expect(need.scratch >= mrope_wide.scratch);
    try t.expect(need.host >= mrope_wide.host);

    const key_no_mrope = qp.envelopeKey(.{ .manifest_key = .{ .scope = @splat('m'), .build = @splat('1') }, .reach = reach, .joined = 1, .kv = kv, .has_vision = true, .has_mrope = false });
    const key_mrope = qp.envelopeKey(.{ .manifest_key = .{ .scope = @splat('m'), .build = @splat('1') }, .reach = reach, .joined = 1, .kv = kv, .has_vision = true, .has_mrope = true });
    try t.expect(!std.mem.eql(u8, &key_no_mrope, &key_mrope));

    try qp.makeArenaWithBorrowBudget(xfm, p, null, .within_wide);
    qwen4_state.of(xfm).plans = p;

    const sl = try qp.DrySlot.init(xfm, t.allocator, kv, false);
    defer sl.deinit();
    const n0: usize = reach - trial_rows;
    try sl.seedAt(xfm, reach, n0, trial_rows);
    sl.ctx.skip_lm_head = true;

    const mrope_total: usize = reach;
    const mrope_pos = try t.allocator.alloc(i32, 3 * mrope_total);
    defer t.allocator.free(mrope_pos);
    qp.fillDryMropePos(mrope_pos, mrope_total);
    qwen4_state.ctxOf(&sl.ctx).setMrope(mrope_pos, mrope_total, 0);

    const hidden: c_int = @intCast(xfm.config.hidden_size);
    var vision_emb = mlx.mlx_array_new();
    defer qp.freeAndNull(&vision_emb);
    try mlx.check(mlx.engine.freshArray(&vision_emb, &[_]c_int{ 1, 2, hidden }, .bfloat16));
    sl.ctx.vision_embeddings = vision_emb;
    defer sl.ctx.vision_embeddings = null;
    defer qwen4_state.ctxOf(&sl.ctx).setMrope(null, 0, 0);

    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};
    const ref0 = core.pool_refusals;

    var ids_buf: [64]i32 = undefined;
    for (&ids_buf, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % 128);
    ids_buf[1] = @intCast(img_id);
    ids_buf[2] = @intCast(img_id);
    const tok_arr = (try qp.idsInput(xfm, &ids_buf)) orelse return error.ExpectedIdsInput;
    defer _ = mlx.mlx_array_free(tok_arr);

    const out = qwen4_forward.forwardQwen4With(xfm, &sl.ctx, tok_arr) catch |e| {
        log.err("[851-repro] live M-RoPE wide forward rows={d} n={d} failed {t} (region scratch={d} B, host={d} B)\n", .{ trial_rows, n0, e, need.scratch, need.host });
        return e;
    };
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    try t.expectEqual(ref0, core.pool_refusals);

    sl.ctx.vision_embeddings = null;
    sl.ctx.skip_lm_head = false;
    try sl.seedAt(xfm, reach, reach - 2, 2);
    const suffix_arr = (try qp.idsInput(xfm, &[_]i32{ 5, 9 })) orelse return error.ExpectedIdsInput;
    defer _ = mlx.mlx_array_free(suffix_arr);
    const suffix_out = try qwen4_forward.forwardQwen4With(xfm, &sl.ctx, suffix_arr);
    defer _ = mlx.mlx_array_free(suffix_out);
    try mlx.check(mlx.mlx_array_eval(suffix_out));
    try t.expectEqual(ref0, core.pool_refusals);
}
