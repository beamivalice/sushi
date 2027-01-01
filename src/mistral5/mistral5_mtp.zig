//! One Megatron head reused at successive positions. The target owns both vocabulary matrices.
const std = @import("std");
const idx_mod = @import("mistral5_index.zig");
const attn_mod = @import("mistral5_attn.zig");
const DsaW = @import("mistral5_weights.zig").DsaW;
const fwd = @import("mistral5_forward.zig");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const Arr = api.Arr;
const types = @import("mistral5_types.zig");
const offload = @import("mistral5_offload.zig");
const model_mod = @import("mistral5_model.zig");
const Model = model_mod.Model;
const Request = model_mod.Request;
const max_slots = shortlist.max_slots;
const Trunk = @import("../trunk.zig").Trunk;
const kind = @import("../spec_kind.zig");
pub const kinds = [_]kind.Kind{.mtp};
pub const head_kind: kind.Kind = .mtp;
pub const uses_drafter_rounds = true;
pub const Head = *Trunk;
pub const checkpoint_depth = types.mtp_checkpoint_depth;
pub const depth: usize = types.mtp_depth;
pub const max_rows: usize = types.mtp_max_rows;

inline fn asOffload(op: *types.OffloadRuntimeOpaque) *offload.Runtime {
    return @ptrCast(@alignCast(op));
}

pub fn headOf(xfm: *Trunk, enabled: bool, _: ?*anyopaque) ?Head {
    if (!enabled) return null;
    const model = @import("mistral5_state.zig").ofConst(xfm).model orelse return null;
    return if (types.callCore("modelMtpEnabled", .{model})) xfm else null;
}

pub const diag_env = "SUSHI_MISTRAL5_MTP_ROWS";
pub fn drafterDiag() @import("../drafter_rows.zig").Diag {
    const value = std.c.getenv(diag_env) orelse return .off;
    return @import("../drafter_rows.zig").parseDiag(std.mem.span(value), max_rows);
}

pub fn soloCostPriorsForWorld(
    config: *const @import("../model.zig").ModelConfig,
    has_g17: bool,
    tp_world: @import("../tp/contract.zig").TpWorld,
) ?@import("../drafter_rows.zig").CostPriors {
    if (!config.expert_resident) return null;
    return types.specProfileForDevice(config, tp_world, has_g17).solo_priors;
}

pub fn soloCostPriorsForTp(hidden_size: usize, expert_resident: bool, has_g17: bool, tp_on: bool) ?@import("../drafter_rows.zig").CostPriors {
    if (!expert_resident) return null;
    return types.soloCostPriorsForWorld(hidden_size > 4096, .mxfp4_dense, has_g17, if (tp_on) .tp2 else .tp1);
}

pub fn soloCostPriorsFor(hidden_size: usize, expert_resident: bool, has_g17: bool) ?@import("../drafter_rows.zig").CostPriors {
    return soloCostPriorsForTp(hidden_size, expert_resident, has_g17, false);
}

pub fn soloCostPriors(xfm: *const Trunk) ?@import("../drafter_rows.zig").CostPriors {
    if (!xfm.config.expert_resident) return null;
    const tp = @import("../tp_types.zig");
    const has_g17 = @import("sushi_device").current().has(.matrix_g17);
    const world: tp.TpWorld = if (tp.on())
        (tp.TpWorld.checkedFromSize(tp.effSize()) catch .tp2)
    else
        .tp1;
    return types.specProfileForDevice(&xfm.config, world, has_g17).solo_priors;
}

pub fn exactVerifyRowsFor(is_pair1: bool, has_g17: bool, max_h: usize) usize {
    if (is_pair1 and has_g17) {
        const limit: usize = @intCast(@max(0, @import("mistral5_pair1_moe.zig").decodeTokensG17(max_h)));
        return @min(@as(usize, max_rows), limit);
    }
    return max_rows;
}

// G17 uses INT8 for sorted ragged routes. Stay below both triggers in needsSort.
pub fn exactLosslessRowsG17(nax_min_rows: usize, top_k: usize) usize {
    return @min(max_rows, nax_min_rows -| 1, 512 / @max(top_k, 1));
}

pub fn exactVerifyRows(xfm: *const Trunk) usize {
    const c = @import("mistral5_config.zig").Config.ofPtr(&xfm.config) orelse return max_rows;
    const is_pair1 = @import("mistral5_bill.zig").isPair1(c);
    const has_g17 = @import("sushi_device").current().has(.matrix_g17);
    var limit = exactVerifyRowsFor(is_pair1, has_g17, c.moe.expert_hidden_dim);
    if (has_g17 and c.pack != null and (!is_pair1 or c.hybridProbe())) {
        const lossless = @import("mistral5_lossless_kernels.zig");
        limit = @min(limit, exactLosslessRowsG17(@intCast(lossless.naxMinRows()), c.moe.top_k));
    }
    return limit;
}

pub fn stageBlock(xfm: *const Trunk) u32 {
    return @intCast(@min(@as(usize, depth), exactVerifyRows(xfm) -| 1));
}

const shortlist = @import("mistral5_shortlist.zig");
const mtp_gate = @import("../mtp_gate.zig");
const Pick = shortlist.Pick;
const sampler = @import("../sampler.zig");
const spec = @import("../spec_commit.zig");
pub const early_stop_cum_p: f32 = 0.20;
pub const non_nax_early_stop_cum_p: f32 = 0.30;
pub const early_stop_step_p: f32 = 0.28;
pub const non_nax_early_stop_step_p: f32 = 0.38;

const Sample = struct {
    sampling: sampler.SamplingParams,
    suppress: ?[]const bool,
    root: u64,
    base: u64,

    fn pick(self: *const Sample, allocator: std.mem.Allocator, row: []const f32, i: usize) !Pick {
        var q = try spec.FilteredRow.init(allocator, row, self.suppress, self.sampling);
        defer q.deinit(allocator);
        const u = spec.drawUniform(self.root, self.base +% i, spec.DRAFT_DRAW_SALT);
        const id = q.sample(row, self.suppress, u);
        const p = std.math.clamp(q.probOf(row, self.suppress, id), 1e-12, 1 - 1e-12);
        return .{ .id = id, .conf = @floatCast(std.math.clamp(@log(p / (1 - p)), -12, 12)) };
    }
};

pub const Draft = types.Draft;

fn earlyStopThresholds() struct { cum_p: f32, step_p: f32 } {
    return if (@import("sushi_device").current().has(.matrix_g17))
        .{ .cum_p = early_stop_cum_p, .step_p = early_stop_step_p }
    else
        .{ .cum_p = non_nax_early_stop_cum_p, .step_p = non_nax_early_stop_step_p };
}

fn shouldStop(cum_p: *f32, conf: f32, i: usize) bool {
    const p = 1 / (1 + @exp(-conf));
    const thr = earlyStopThresholds();
    cum_p.* *= p;
    return std.math.isNan(conf) or cum_p.* < thr.cum_p or (i >= 1 and p < thr.step_p);
}

fn chain(allocator: std.mem.Allocator, session: anytype, pending: u32, limit: usize, vocab: usize, early_stop: bool) !Draft {
    const n: usize = @min(limit, depth);
    var ids: [max_rows]u32 = undefined;
    var conf: [depth]f32 = undefined;
    var logits = try allocator.alloc(f32, n * vocab);
    errdefer allocator.free(logits);
    ids[0] = pending;
    var cum_p: f32 = 1;
    var k: usize = 0;
    for (0..n) |i| {
        const pick = try session.step(ids[i], logits[i * vocab ..][0..vocab], i);
        k = i + 1;
        ids[k] = pick.id;
        conf[i] = pick.conf;
        if (early_stop and k < n and shouldStop(&cum_p, pick.conf, i)) break;
    }
    if (k < n and vocab != 0) logits = try allocator.realloc(logits, k * vocab);
    const tokens = try allocator.dupe(u32, ids[0 .. k + 1]);
    errdefer allocator.free(tokens);
    return .{ .allocator = allocator, .ids = tokens, .conf = try allocator.dupe(f32, conf[0..k]), .logits = logits };
}

// Single-row priming and decode can write both stock RMS results directly into
// the projection input. With several rows the two destination slices are strided.
fn normPair(e: Arr, h: Arr, we: Arr, wh: Arr, d: c_int, eps: f32) !Arr {
    const core = api.core_mod;
    const mlp = @import("mistral5_mlp.zig");
    const out = try core.fresh(.bfloat16, &.{ 1, 2 * d });
    errdefer core.release(out);
    const looped = d > 4096;
    const k = try @import("../tensor/stock.zig").kernel(if (looped) "rms_loopedbfloat16" else "rmsbfloat16");
    const axis: u32 = @intCast(d);
    const group = if (looped) k.max_threads else 32 * ((axis + 127) / 128);
    if (group > k.max_threads) return error.TensorShape;
    for ([_]Arr{ e, h }, [_]Arr{ we, wh }, [_]c_int{ 0, d }) |x, w, start| {
        try mlp.check(x, .bfloat16, &.{ 1, d });
        try mlp.check(w, .bfloat16, &.{d});
        const src = try api.ops_mod.contiguous(try core.ready(x));
        defer core.release(src);
        const weight = try core.ready(w);
        const dst = try api.ops_mod.slice(out, &.{ 0, start }, &.{ 1, start + d }, &.{ 1, 1 });
        defer core.release(dst);
        const pass = try core.pass();
        pass.pipeline(k);
        core.bind(pass, src, 0);
        core.bind(pass, weight, 1);
        if (start == 0) core.bindOut(pass, dst, 2) else core.bindOutDisjoint(pass, dst, 2);
        pass.constant(eps, 3);
        pass.constant(axis, 4);
        pass.constant(@as(u32, @intCast(weight.strides[0])), 5);
        core.dispatch(pass, .{ .x = group }, .{ .x = group });
    }
    return core.handle(out);
}

pub fn prime(m: *Model, req: *Request, pos: usize, embedding: Arr, hidden: Arr) !Arr {
    return predict(m, req, pos, embedding, hidden, true);
}

/// When `shortcut_moe_pre_norm` is present (Nano), the routed branch reads the pre-attention projection;
/// otherwise (Flash) both branches read post-attention `ffn_norm(residual)` per `mtp.py`.
fn predict(m: *Model, req: *Request, pos: usize, embedding: Arr, hidden: Arr, comptime prime_only: bool) !Arr {
    return predictRows(m, &.{req}, pos, embedding, hidden, prime_only, false);
}

fn predictBatch(m: *Model, reqs: []const *Request, step: usize, embedding: Arr, hidden: Arr) !Arr {
    if (reqs.len == 1) return predict(m, reqs[0], reqs[0].cache.pos - 1 + step, embedding, hidden, false);
    return predictRows(m, reqs, step, embedding, hidden, false, true);
}

fn predictRows(m: *Model, reqs: []const *Request, pos_or_step: usize, embedding: Arr, hidden: Arr, comptime prime_only: bool, comptime batched: bool) !Arr {
    const w = &m.weights.mtp.?;
    const head_cfg = m.config.mtp.?;
    var o: Ops = .{ .s = m.s };
    defer o.deinit();
    const eps = m.config.norm_eps;
    const d: c_int = @intCast(m.config.dim);
    const joined = if (api.size(embedding) == d)
        try o.own(try normPair(embedding, hidden, w.norm_e, w.norm_h, d, eps))
    else
        try o.concat(&.{ try o.rms(embedding, w.norm_e, eps), try o.rms(hidden, w.norm_h, eps) }, 1);
    const x = try fwd.linear(&o, joined, w.linear);
    const attn_in = try o.rms(x, w.attention_norm, eps);
    if (prime_only) {
        const mtp_slot = m.config.num_dsa_blocks;
        const cache = &reqs[0].cache.dsaSlice()[mtp_slot];
        const pos: c_int = @intCast(pos_or_step);
        const aw = w.attention;
        try idx_mod.writeIndexKeys(o.s, attn_in, idxWeights(aw), cache.index, pos, head_cfg.dsa.norm_eps);
        const kv_pair = try projectKvOnly(&o, attn_in, aw);
        if (reqs[0].offload_rt) |raw_rt| {
            const rt = asOffload(raw_rt);
            const req_slot = reqs[0].offload_slot orelse return error.InvalidSlot;
            try rt.appendKv(req_slot, @intCast(mtp_slot), kv_pair[0], kv_pair[1], pos_or_step);
        } else {
            try attn_mod.writeKv(kv_pair[0], kv_pair[1], cache.kv, pos);
        }
        return api.none;
    }
    const attn = if (batched)
        try attentionBatch(&o, m, reqs, pos_or_step, attn_in)
    else
        try fwd.attention(&o, reqs[0], m.config.num_dsa_blocks, pos_or_step, attn_in, w.attention, head_cfg.dsa);
    const residual = try o.binary(.add, x, attn);
    const shared = try o.rms(residual, w.ffn_norm, eps);
    const routed = if (w.moe.shortcut_moe_pre_norm) |pre| try o.rms(x, pre, eps) else shared;
    const branches = try fwd.experts(&o, w.moe, shared, routed, &m.config, null);
    const update = try o.binary(.add, branches.routed, branches.shared);
    return api.retain(try o.rms(try o.binary(.add, residual, update), w.norm, eps));
}

/// Minimum already-warmed FAST6-G1 output width covering the trailing 512 KV rows of `qkv_proj`.
/// Keeps `mtp.prime` off the wasted Q rows (8,192/8,704 on Flash) without introducing unwarmed PSOs:
/// - NAX `t <= 3`: `512` hits pre-warmed `splitk` (`BM_V = 1..3`); `t >= 9`: `512` hits pre-warmed `regnax`/`tgnax`.
/// - NAX `4 <= t <= 8`: `1088` (`> 1024`, multiple of 64) hits pre-warmed `sg8x8` / `gemv_w6a16`.
/// - Non-NAX `t <= 8`: `1088` hits pre-warmed `gemv_bm1` / `sg8x8_f16`; `t >= 9`: `512` hits pre-warmed `smat`/dequant.
fn primeKvTailWidth(n_total: c_int, t: c_int, nax: bool) c_int {
    const want: c_int = if (t >= 9 or (nax and t <= 3)) 512 else 1088;
    return @min(n_total, want);
}

fn projectKvOnly(o: *Ops, x: Arr, w: DsaW) ![2]Arr {
    const fast6 = @import("../fast6_dense.zig");
    const fast8 = @import("../fast8_dense.zig");
    if (w.qkv_proj) |proj| {
        if (!proj.hasLora() and proj.mode == .bf16) {
            const w_shape = api.getShape(proj.weight);
            if (w_shape.len == 2 and w_shape[0] > 512) {
                const n_total = w_shape[0];
                const w_kv = try api.slice(proj.weight, &.{ n_total - 512, 0 }, &.{ n_total, w_shape[1] }, &.{ 1, 1 });
                defer api.free(w_kv);
                const kv = try o.own(try @import("mistral5_mlp.zig").linear(x, w_kv));
                const k_out = try o.contiguous(try o.slice(kv, 1, 0, 256));
                const v_out = try o.contiguous(try o.slice(kv, 1, 256, 512));
                return .{ k_out, v_out };
            }
        }
        if (!proj.hasLora() and proj.mode == .fast6_g1 and fast6.isFast6G1(proj.weight, proj.scales)) {
            const w_shape = api.getShape(proj.weight);
            const sc_shape = api.getShape(proj.scales);
            const x_shape = api.getShape(x);
            const valid_sc = w_shape.len == 2 and
                ((sc_shape.len == 2 and sc_shape[0] == 1 and sc_shape[1] == w_shape[0]) or
                    (sc_shape.len == 1 and sc_shape[0] == w_shape[0]));
            if (valid_sc and x_shape.len == 2 and w_shape[0] > 512) {
                const n_total = w_shape[0];
                const nax = @import("../nax_gate.zig").verifyQmmNaxAvailable();
                const tail_n = primeKvTailWidth(n_total, x_shape[0], nax);
                if (tail_n < n_total) {
                    const n_start = n_total - tail_n;
                    const w_kv = try api.slice(proj.weight, &.{ n_start, 0 }, &.{ n_total, w_shape[1] }, &.{ 1, 1 });
                    defer api.free(w_kv);
                    const sc_kv = if (sc_shape.len == 2)
                        try api.slice(proj.scales, &.{ 0, n_start }, &.{ 1, n_total }, &.{ 1, 1 })
                    else
                        try api.slice(proj.scales, &.{n_start}, &.{n_total}, &.{1});
                    defer api.free(sc_kv);
                    const kv = try o.own(try fast6.linear(o.s, x, w_kv, sc_kv, proj.k_offset));
                    const k_off = tail_n - 512;
                    const k_out = try o.contiguous(try o.slice(kv, 1, k_off, k_off + 256));
                    const v_out = try o.contiguous(try o.slice(kv, 1, k_off + 256, tail_n));
                    return .{ k_out, v_out };
                }
            }
        }
        const qkv = try projectQkv(o, x, w);
        return .{ qkv[1], qkv[2] };
    }
    if (!w.wk.hasLora() and !w.wv.hasLora() and (w.wk.mode == .fast6_g1 or w.wk.mode == .fast8) and w.wk.mode == w.wv.mode and w.wk.k_offset.isZero() and w.wv.k_offset.isZero()) {
        if (o.values.len - o.count < 2) return error.GraphTooLarge;
        const weights = [_]Arr{ w.wk.weight, w.wv.weight };
        const scales = [_]Arr{ w.wk.scales, w.wv.scales };
        var kv: [2]Arr = undefined;
        if (w.wk.mode == .fast6_g1) try fast6.linearShared(o.s, x, &weights, &scales, &kv) else try fast8.linearShared(o.s, x, &weights, &scales, &kv);
        for (kv) |v| _ = try o.own(v);
        return kv;
    }
    return .{ try fwd.linear(o, x, w.wk), try fwd.linear(o, x, w.wv) };
}

fn projectQkv(o: *Ops, x: Arr, w: DsaW) ![3]Arr {
    const fast6 = @import("../fast6_dense.zig");
    const fast8 = @import("../fast8_dense.zig");
    if (o.values.len - o.count < 3) return error.GraphTooLarge;
    var qkv: [3]Arr = undefined;
    if (w.qkv_proj) |proj| {
        const raw_joined = if (proj.mode == .bf16)
            try @import("mistral5_mlp.zig").linear(x, proj.weight)
        else
            try fast6.linear(o.s, x, proj.weight, proj.scales, proj.k_offset);
        const joined = try fwd.applyLoraConsumeBase(o.s, raw_joined, x, proj.lora, null);
        defer api.free(joined);
        qkv = try @import("mistral5_mlp.zig").splitQkv(joined);
    } else if (!w.wq.hasLora() and !w.wk.hasLora() and !w.wv.hasLora() and (w.wq.mode == .fast6_g1 or w.wq.mode == .fast8) and w.wq.mode == w.wk.mode and w.wq.mode == w.wv.mode and w.wq.k_offset.isZero() and w.wk.k_offset.isZero() and w.wv.k_offset.isZero()) {
        const weights = [_]Arr{ w.wq.weight, w.wk.weight, w.wv.weight };
        const scales = [_]Arr{ w.wq.scales, w.wk.scales, w.wv.scales };
        if (w.wq.mode == .fast6_g1) try fast6.linearShared(o.s, x, &weights, &scales, &qkv) else try fast8.linearShared(o.s, x, &weights, &scales, &qkv);
    } else return .{ try fwd.linear(o, x, w.wq), try fwd.linear(o, x, w.wk), try fwd.linear(o, x, w.wv) };
    for (qkv) |v| _ = try o.own(v);
    return qkv;
}

fn idxWeights(w: DsaW) idx_mod.Weights {
    const idx = w.indexer;
    return .{
        .q_input_norm = .{ .w = idx.q_input_norm, .bias = idx.q_input_norm_bias },
        .k_norm = .{ .w = idx.k_norm, .bias = idx.k_norm_bias },
        .wk = idx.wk.weight,
        .wk_lora = idx.wk.lora,
        .weights_proj = idx.weights_proj.weight,
        .weights_proj_lora = idx.weights_proj.lora,
        .wq_b = idx.wq_b,
    };
}

pub fn needsScores(reqs: []const *Request, step: usize) bool {
    for (reqs) |req| {
        if (req.cache.pos + step > idx_mod.topk) return true;
    }
    return false;
}

fn attentionBatch(o: *Ops, m: *Model, reqs: []const *Request, step: usize, x: Arr) !Arr {
    const w = m.weights.mtp.?.attention;
    const mtp_slot = m.config.num_dsa_blocks;
    var any_offload = false;
    for (reqs) |req| {
        if (req.offload_rt != null) {
            any_offload = true;
            break;
        }
    }
    if (any_offload) {
        var proj = try idx_mod.projectBatch(o.s, x, idxWeights(w), m.config.mtp.?.dsa.norm_eps, needsScores(reqs, step));
        defer proj.deinit();
        var qkv_opt: ?[3]Arr = null;
        var out: Arr = api.none;
        var sub_start: usize = 0;
        while (sub_start < reqs.len) {
            // Chunk to `W_INFLIGHT` so a batch > 32 reqs never exhausts the ring window slots.
            const sub_end = @min(sub_start + offload.W_INFLIGHT, reqs.len);
            const sub = reqs[sub_start..sub_end];
            const defer_unpin = sub.len > 1;
            var picks_arr: [offload.W_INFLIGHT]?Arr = @splat(null);
            defer for (picks_arr[0..sub.len]) |p| if (p) |ids| api.free(ids);
            var preps: [offload.W_INFLIGHT]offload.PreparedAttn = @splat(.{});
            defer for (preps[0..sub.len]) |*pr| pr.deinit();
            var batch_rt: ?*offload.Runtime = null;
            defer if (batch_rt) |rt| rt.releaseBatchWindows(preps[0..sub.len]);

            for (sub, 0..) |req, i| {
                const b = sub_start + i;
                const cache = &req.cache.dsaSlice()[mtp_slot];
                const pos_u = req.cache.pos - 1 + step;
                picks_arr[i] = try idx_mod.selectFromBatch(o.s, &proj, @intCast(b), 1, cache.index, @intCast(pos_u), .shared);
                if (req.offload_rt) |raw_rt| {
                    const rt = asOffload(raw_rt);
                    if (batch_rt == null) batch_rt = rt;
                    const req_slot = req.offload_slot orelse return error.InvalidSlot;
                    preps[i] = try rt.prepareAttentionDeferred(req_slot, @intCast(mtp_slot), pos_u, 1, picks_arr[i], false, false, defer_unpin);
                }
            }
            if (qkv_opt == null) {
                qkv_opt = try projectQkv(o, x, w);
                out = try o.own(api.core_mod.handle(try api.core_mod.fresh(.bfloat16, api.getShape(qkv_opt.?[0]))));
            }
            const qkv = qkv_opt.?;
            for (sub, 0..) |req, i| {
                const b = sub_start + i;
                var tmp: Ops = .{ .s = o.s };
                defer tmp.deinit();
                var a: [3]Arr = undefined;
                for (qkv, &a) |v, *dst| dst.* = try tmp.own(try model_mod.rows(v, b, b + 1));
                if (req.offload_rt) |raw_rt| {
                    const rt = asOffload(raw_rt);
                    const dst = try tmp.own(try model_mod.rows(out, b, b + 1));
                    api.free(try rt.finishAttention(&preps[i], a[0], a[1], a[2], picks_arr[i], dst, false, false));
                } else {
                    const cache = &req.cache.dsaSlice()[mtp_slot];
                    try attn_mod.attentionInto(a[0], a[1], a[2], cache.kv, @intCast(req.cache.pos - 1 + step), picks_arr[i], out, @intCast(b));
                }
            }
            sub_start = sub_end;
        }
        return fwd.linear(o, out, w.wo);
    }

    const qkv = try projectQkv(o, x, w);
    var proj = try idx_mod.projectBatch(o.s, x, idxWeights(w), m.config.mtp.?.dsa.norm_eps, needsScores(reqs, step));
    defer proj.deinit();
    const out = try o.own(api.core_mod.handle(try api.core_mod.fresh(.bfloat16, api.getShape(qkv[0]))));
    if (reqs.len >= 2 and reqs.len <= attn_mod.batch_wave) {
        var idx_caches: [attn_mod.batch_wave]Arr = undefined;
        var kv_caches: [attn_mod.batch_wave]Arr = undefined;
        var positions: [attn_mod.batch_wave]c_int = undefined;
        const row_counts: [attn_mod.batch_wave]c_int = @splat(1);
        var meta_buf: [attn_mod.batch_wave * 2]i32 = undefined;
        var row_bytes: c_int = 0;
        var uniform_kv = true;
        for (reqs, 0..) |req, b| {
            const cache = &req.cache.dsaSlice()[mtp_slot];
            const pos: c_int = @intCast(req.cache.pos - 1 + step);
            idx_caches[b] = cache.index;
            kv_caches[b] = cache.kv;
            positions[b] = pos;
            meta_buf[b * 2 + 0] = @intCast(b);
            meta_buf[b * 2 + 1] = pos;
            const c_shape = api.getShape(cache.kv);
            if (c_shape.len != 2 or (c_shape[1] != attn_mod.fp8_row_bytes and c_shape[1] != attn_mod.bf16_row_bytes)) {
                uniform_kv = false;
            } else if (b == 0) {
                row_bytes = c_shape[1];
            } else if (c_shape[1] != row_bytes) {
                uniform_kv = false;
            }
        }
        if (uniform_kv) {
            const kv_meta = try api.newData(&meta_buf, &.{@intCast(reqs.len * 2)}, .int32);
            defer api.free(kv_meta);
            var picks_arr: [attn_mod.batch_wave]?Arr = @splat(null);
            defer for (picks_arr[0..reqs.len]) |p| if (p) |ids| api.free(ids);
            try idx_mod.selectWave(
                o.s,
                &proj,
                0,
                idx_caches[0..reqs.len],
                positions[0..reqs.len],
                row_counts[0..reqs.len],
                kv_meta,
                picks_arr[0..reqs.len],
                .solo,
            );
            try attn_mod.attentionWave(
                qkv[0],
                qkv[1],
                qkv[2],
                kv_caches[0..reqs.len],
                positions[0..reqs.len],
                row_counts[0..reqs.len],
                picks_arr[0..reqs.len],
                kv_meta,
                out,
                0,
            );
            return fwd.linear(o, out, w.wo);
        }
    }
    for (reqs, 0..) |req, b| {
        var tmp: Ops = .{ .s = o.s };
        defer tmp.deinit();
        const cache = &req.cache.dsaSlice()[mtp_slot];
        const pos: c_int = @intCast(req.cache.pos - 1 + step);
        const picks = try idx_mod.selectFromBatch(o.s, &proj, @intCast(b), 1, cache.index, pos, .shared);
        defer if (picks) |ids| api.free(ids);
        var a: [3]Arr = undefined;
        for (qkv, &a) |v, *dst| dst.* = try tmp.own(try model_mod.rows(v, b, b + 1));
        try attn_mod.attentionInto(a[0], a[1], a[2], cache.kv, pos, picks, out, @intCast(b));
    }
    return fwd.linear(o, out, w.wo);
}

const Session = struct {
    m: *Model,
    req: *Request,
    pos: usize,
    hidden: Arr,
    sample: ?Sample,

    fn step(self: *Session, id: u32, row: []f32, i: usize) !Pick {
        const emb = try self.m.embed(&.{id});
        defer api.free(emb);
        const h = try predict(self.m, self.req, self.pos, emb, self.hidden, false);
        api.free(self.hidden);
        self.hidden = h;
        self.pos += 1;
        if (self.sample) |sample| {
            const scores = try self.m.lmHead(h);
            defer api.free(scores);
            @memcpy(row, try api.hostResult(f32, scores, null));
            return sample.pick(self.m.allocator, row, i);
        }
        return shortlist.pickDraft(self.m, h);
    }
};

/// Drafts only overwrite the uncommitted tail. Target replay replaces those KV rows.
pub fn draft(m: *Model, req: *Request, pending: u32, limit: usize) !Draft {
    return run(m, req, pending, limit, null);
}

/// Off: a draft here keeps no GPU logits, so a sampled draft pays the full head, a host copy and a host verdict
/// per token. Unseeded sampled requests take the shortlist draft and the position-keyed draw check instead.
pub fn stochasticDraftEnabled() bool {
    return false;
}

pub fn draftSampled(m: *Model, req: *Request, pending: u32, limit: usize, sampling: sampler.SamplingParams, round_root: u64, draw_base: u64) !Draft {
    if (!spec.stochasticSpecEligible(sampling)) return draft(m, req, pending, limit);
    return run(m, req, pending, limit, .{
        .sampling = sampling,
        .suppress = if (sampling.suppress_mask) |mask| try api.hostResult(bool, mask, null) else null,
        .root = round_root,
        .base = draw_base,
    });
}

fn draftCapacity(m: *Model, req: *Request, limit: usize) !usize {
    if (!m.mtp_enabled or req.cache.pos == 0 or req.hidden.ctx == null) return error.Mistral5MissingHistory;
    const need = @min(req.limit, req.cache.pos + @min(depth, limit) + 1);
    try req.reserve(req.reserveGoal(need, req.end_tokens));
    return @min(depth, limit, req.cache.capacity -| (req.cache.pos + 1));
}

fn earlyStopEnabled() bool {
    return switch (drafterDiag()) {
        .rows, .sweep => false,
        .off, .log => true,
    };
}

fn isContiguousRange(indices: []const usize) bool {
    if (indices.len <= 1) return true;
    const base = indices[0];
    for (indices[1..], 1..) |idx, offset| {
        if (idx != base + offset) return false;
    }
    return true;
}

const BatchSlot = struct {
    ids: [max_rows]u32 = undefined,
    conf: [depth]f32 = undefined,
    cum_p: f32 = 1,
    count: usize = 0,
    cap: usize,
};

fn sortActiveDescByCap(order: []usize, slots: []const BatchSlot) void {
    // Insertion sort is stable: equal caps keep exact original slot order.
    for (1..order.len) |i| {
        const key = order[i];
        const key_cap = slots[key].cap;
        var j = i;
        while (j > 0 and slots[order[j - 1]].cap < key_cap) : (j -= 1) {
            order[j] = order[j - 1];
        }
        order[j] = key;
    }
}

fn activeCountAtStep(order: []const usize, slots: []const BatchSlot, step: usize) usize {
    var count: usize = 0;
    for (order) |slot_idx| {
        if (slots[slot_idx].cap > step) count += 1 else break;
    }
    return count;
}

/// Encodes all multi-slot draft steps (`0..max_cap`) into a single Cooler command buffer with
/// per-slot GPU early-stop (`encodeStepGate`) and batch-wide GPU indirect-dispatch gating
/// (`encodeBatchContinueGate` / direct single-slot tail gate), replacing `max_cap` host-sync
/// CBs with 1 CB + 1 final readback. Returns `false` when unavailable (dry mode or offload).
fn runBatchIndirect(
    m: *Model,
    reqs: []const *Request,
    order: []const usize,
    slots: *[max_slots]BatchSlot,
) !bool {
    const n0 = order.len;
    if (n0 < 2 or api.core_mod.dryOn()) return false;
    const max_cap = slots[order[0]].cap;
    if (max_cap < 2 or max_cap > depth) return false;
    for (order) |slot_idx| {
        if (reqs[slot_idx].offload_rt != null) return false;
        if (slots[slot_idx].ids[0] >= m.config.vocab_size) return error.InvalidMistral5Input;
    }

    const words_per_step: usize = @as(usize, mtp_gate.max_gate_slots) * 3;
    const total_words: usize = (max_cap - 1) * words_per_step;
    var full_stack: [(depth - 1) * mtp_gate.max_gate_slots * 3]u32 = undefined;
    const full_cpu = full_stack[0..total_words];
    @memset(full_cpu, 0);

    const cond_buf = try api.newData(full_cpu.ptr, &.{@intCast(total_words)}, .uint32);
    defer api.free(cond_buf);
    const full_buf = try api.newData(full_cpu.ptr, &.{@intCast(total_words)}, .uint32);
    defer api.free(full_buf);
    const dummy_full = try api.zeros(&.{1}, .uint32);
    defer api.free(dummy_full);
    const dummy_cond = try api.zeros(&.{1}, .uint32);
    defer api.free(dummy_cond);
    const zero_tok = try api.zeros(&.{1}, .uint32);
    defer api.free(zero_tok);

    var tok_zero: [depth]u32 = @splat(0);
    var conf_zero: [depth]f32 = @splat(0);
    const scratch_tok = try api.newData(&tok_zero, &.{@intCast(max_cap)}, .uint32);
    defer api.free(scratch_tok);
    const scratch_conf = try api.newData(&conf_zero, &.{@intCast(max_cap)}, .float32);
    defer api.free(scratch_conf);

    var state_bufs: [max_slots]Arr = @splat(api.none);
    defer for (state_bufs[0..n0]) |a| api.free(a);
    var tokens_outs: [max_slots]Arr = @splat(api.none);
    defer for (tokens_outs[0..n0]) |a| api.free(a);
    var confs_outs: [max_slots]Arr = @splat(api.none);
    defer for (confs_outs[0..n0]) |a| api.free(a);

    const state_init = [mtp_gate.step_state_words]u32{ 1, 0, @bitCast(@as(f32, 1.0)), 0 };
    var init_ids: [max_slots]u32 = undefined;
    var init_rows: [max_slots]Arr = undefined;
    for (order, 0..) |slot_idx, j| {
        const cap_j = slots[slot_idx].cap;
        state_bufs[j] = try api.newData(&state_init, &.{mtp_gate.step_state_words}, .uint32);
        tokens_outs[j] = try api.newData(&tok_zero, &.{@intCast(cap_j)}, .uint32);
        confs_outs[j] = try api.newData(&conf_zero, &.{@intCast(cap_j)}, .float32);
        init_ids[j] = slots[slot_idx].ids[0];
        init_rows[j] = reqs[slot_idx].hidden;
    }

    var prev_tok = try api.newData(&init_ids, &.{@intCast(n0)}, .uint32);
    defer api.free(prev_tok);

    try api.beginNoKick();
    defer api.endNoKick();

    var hidden = try api.concat(init_rows[0..n0], 0);
    defer api.free(hidden);

    const thr = earlyStopThresholds();
    var prev_n: usize = n0;
    var bad_total: u32 = 0;
    for (0..max_cap) |step| {
        const n_step = activeCountAtStep(order, slots, step);
        const n_next = if (step + 1 < max_cap) activeCountAtStep(order, slots, step + 1) else 0;

        var gate_open = false;
        defer if (gate_open) {
            _ = api.endDispatchGate();
        };
        if (step > 0) {
            const gidx = step - 1;
            const full_dst = full_cpu[gidx * words_per_step ..][0..words_per_step];
            gate_open = try api.beginDispatchGate(cond_buf, gidx * words_per_step * @sizeOf(u32), full_dst, mtp_gate.max_gate_slots);
            if (!gate_open) return false;
        }

        var live: [max_slots]*Request = undefined;
        for (order[0..n_step], 0..) |slot_idx, j| live[j] = reqs[slot_idx];
        const tok_slice = if (n_step < prev_n) try api.slice(prev_tok, &.{0}, &.{@intCast(n_step)}, &.{1}) else api.none;
        defer api.free(tok_slice);
        const h_slice = if (n_step < prev_n) try model_mod.rows(hidden, 0, n_step) else api.none;
        defer api.free(h_slice);

        const emb = try m.embedIndices(if (n_step < prev_n) tok_slice else prev_tok);
        defer api.free(emb);
        const next_h = try predictBatch(m, live[0..n_step], step, emb, if (n_step < prev_n) h_slice else hidden);
        api.free(hidden);
        hidden = next_h;
        const dp = try shortlist.pickDraftBatchDevice(m, hidden);
        api.free(prev_tok);
        prev_tok = dp.id;
        defer api.free(dp.conf);
        prev_n = n_step;

        if (gate_open) {
            const res = api.endDispatchGate();
            gate_open = false;
            bad_total +|= res.bad;
        }

        const single_next = n_next == 1;
        for (0..n_step) |j| {
            const tok_j = if (n_step == 1) dp.id else try api.slice(dp.id, &.{@intCast(j)}, &.{@intCast(j + 1)}, &.{1});
            defer if (n_step != 1) api.free(tok_j);
            const conf_j = if (n_step == 1) dp.conf else try api.slice(dp.conf, &.{@intCast(j)}, &.{@intCast(j + 1)}, &.{1});
            defer if (n_step != 1) api.free(conf_j);
            const direct_gate = single_next and j == 0;
            try mtp_gate.encodeStepGate(
                tok_j,
                conf_j,
                if (direct_gate) full_buf else dummy_full,
                if (direct_gate) cond_buf else dummy_cond,
                state_bufs[j],
                tokens_outs[j],
                confs_outs[j],
                @intCast(step),
                @intCast(slots[order[j]].cap),
                @intCast(m.config.vocab_size),
                if (direct_gate) @intCast(words_per_step) else 0,
                thr.cum_p,
                thr.step_p,
            );
        }
        if (n_next >= 2) {
            try mtp_gate.encodeBatchContinueGate(
                state_bufs[0..n_next],
                full_buf,
                cond_buf,
                zero_tok,
                scratch_tok,
                scratch_conf,
                @intCast(step),
                @intCast(max_cap),
                @intCast(words_per_step),
            );
        }
    }

    try api.writeSharedWords(full_buf, 0, full_cpu);

    if (bad_total > 0 and !fallback_warned) {
        fallback_warned = true;
        @import("../log.zig").warn("[mistral5-mtp] indirect gate encountered {d} non-indirectable dispatch(es); using direct dispatch for this round\n", .{bad_total});
    }

    var eval_buf: [max_slots * 3]Arr = undefined;
    for (0..n0) |j| {
        eval_buf[j * 3 + 0] = state_bufs[j];
        eval_buf[j * 3 + 1] = tokens_outs[j];
        eval_buf[j * 3 + 2] = confs_outs[j];
    }
    try api.evalAll(eval_buf[0 .. n0 * 3]);

    for (order, 0..) |slot_idx, j| {
        const cap_j = slots[slot_idx].cap;
        const state_host = try api.hostResult(u32, state_bufs[j], null);
        const k_j: usize = state_host[1];
        if (k_j == 0 or k_j > cap_j) return error.TensorShape;
        const tok_host = try api.hostResult(u32, tokens_outs[j], @intCast(m.config.vocab_size));
        for (tok_host[0..k_j]) |id| if (id >= m.config.vocab_size) return error.InvalidMistral5Input;
        const conf_host = try api.hostResult(f32, confs_outs[j], null);
        const slot = &slots[slot_idx];
        @memcpy(slot.ids[1 .. k_j + 1], tok_host[0..k_j]);
        @memcpy(slot.conf[0..k_j], conf_host[0..k_j]);
        slot.count = k_j;
    }
    return true;
}

/// Encodes all multi-slot draft steps (`0..max_cap`) into a single CB when early-stop is disabled
/// (`SUSHI_MISTRAL5_MTP_ROWS`), eliminating per-step `evalAll` host syncs with zero gate dispatches.
fn runBatchFixed(
    m: *Model,
    reqs: []const *Request,
    order: []const usize,
    slots: *[max_slots]BatchSlot,
) !bool {
    const n0 = order.len;
    if (n0 < 2 or api.core_mod.dryOn()) return false;
    const max_cap = slots[order[0]].cap;
    if (max_cap < 2 or max_cap > depth) return false;
    for (order) |slot_idx| {
        if (reqs[slot_idx].offload_rt != null) return false;
        if (slots[slot_idx].ids[0] >= m.config.vocab_size) return error.InvalidMistral5Input;
    }

    var init_ids: [max_slots]u32 = undefined;
    var init_rows: [max_slots]Arr = undefined;
    for (order, 0..) |slot_idx, j| {
        init_ids[j] = slots[slot_idx].ids[0];
        init_rows[j] = reqs[slot_idx].hidden;
    }

    var step_ids: [depth]Arr = @splat(api.none);
    defer for (step_ids[0..max_cap]) |a| api.free(a);
    var step_confs: [depth]Arr = @splat(api.none);
    defer for (step_confs[0..max_cap]) |a| api.free(a);
    var step_n: [depth]usize = undefined;

    const init_tok = try api.newData(&init_ids, &.{@intCast(n0)}, .uint32);
    defer api.free(init_tok);

    {
        try api.beginNoKick();
        defer api.endNoKick();

        var hidden = try api.concat(init_rows[0..n0], 0);
        defer api.free(hidden);

        var prev_tok = init_tok;
        var prev_n: usize = n0;
        for (0..max_cap) |step| {
            const n_step = activeCountAtStep(order, slots, step);
            step_n[step] = n_step;
            var live: [max_slots]*Request = undefined;
            for (order[0..n_step], 0..) |slot_idx, j| live[j] = reqs[slot_idx];
            const tok_slice = if (n_step < prev_n) try api.slice(prev_tok, &.{0}, &.{@intCast(n_step)}, &.{1}) else api.none;
            defer api.free(tok_slice);
            const h_slice = if (n_step < prev_n) try model_mod.rows(hidden, 0, n_step) else api.none;
            defer api.free(h_slice);

            const emb = try m.embedIndices(if (n_step < prev_n) tok_slice else prev_tok);
            defer api.free(emb);
            const next_h = try predictBatch(m, live[0..n_step], step, emb, if (n_step < prev_n) h_slice else hidden);
            api.free(hidden);
            hidden = next_h;
            const dp = try shortlist.pickDraftBatchDevice(m, hidden);
            step_ids[step] = dp.id;
            step_confs[step] = dp.conf;
            prev_tok = dp.id;
            prev_n = n_step;
        }
    }

    var eval_buf: [depth * 2]Arr = undefined;
    for (0..max_cap) |step| {
        eval_buf[step * 2 + 0] = step_ids[step];
        eval_buf[step * 2 + 1] = step_confs[step];
    }
    try api.evalAll(eval_buf[0 .. max_cap * 2]);

    for (0..max_cap) |step| {
        const n_step = step_n[step];
        const tok_host = try api.hostResult(u32, step_ids[step], @intCast(m.config.vocab_size));
        const conf_host = try api.hostResult(f32, step_confs[step], null);
        if (tok_host.len != n_step or conf_host.len != n_step) return error.TensorShape;
        for (order[0..n_step], 0..) |slot_idx, j| {
            const slot = &slots[slot_idx];
            slot.ids[step + 1] = tok_host[j];
            slot.conf[step] = conf_host[j];
            slot.count = step + 1;
        }
    }
    return true;
}

/// Each live row advances by one position. Only the uncommitted head cache is written.
pub fn draftBatch(m: *Model, reqs: []const *Request, pendings: []const u32, limits: []const usize, drafts_out: []Draft) !void {
    if (reqs.len == 0 or reqs.len > max_slots or reqs.len != pendings.len or reqs.len != limits.len or reqs.len != drafts_out.len) return error.InvalidMistral5Input;
    if (reqs.len == 1) {
        drafts_out[0] = try draft(m, reqs[0], pendings[0], limits[0]);
        return;
    }
    var slots: [max_slots]BatchSlot = undefined;
    var active: [max_slots]usize = undefined;
    var n: usize = 0;
    for (reqs, pendings, limits, 0..) |r, id, limit, i| {
        slots[i] = .{ .cap = try draftCapacity(m, r, limit) };
        slots[i].ids[0] = id;
        if (slots[i].cap == 0) continue;
        active[n] = i;
        n += 1;
    }
    const early = earlyStopEnabled();
    if (n >= 2 and indirectEnabled()) {
        var order: [max_slots]usize = undefined;
        @memcpy(order[0..n], active[0..n]);
        sortActiveDescByCap(order[0..n], &slots);
        const completed = if (early)
            try runBatchIndirect(m, reqs, order[0..n], &slots)
        else
            try runBatchFixed(m, reqs, order[0..n], &slots);
        if (completed) n = 0;
    }
    var hidden = api.none;
    defer api.free(hidden);
    var step: usize = 0;
    // A surviving slot's source is its row before compaction.
    var source: [max_slots]usize = undefined;
    while (n != 0) : (step += 1) {
        if (n == 1 and early and indirectEnabled()) {
            const slot_idx = active[0];
            const slot = &slots[slot_idx];
            if (slot.cap - step >= 2 and reqs[slot_idx].offload_rt == null) {
                var tail_tmp: Ops = .{ .s = m.s };
                defer tail_tmp.deinit();
                const h_in = if (step == 0)
                    reqs[slot_idx].hidden
                else if (api.getShape(hidden)[0] == 1)
                    hidden
                else
                    try tail_tmp.own(try model_mod.rows(hidden, source[0], source[0] + 1));
                if (try runIndirectFrom(
                    m,
                    reqs[slot_idx],
                    reqs[slot_idx].cache.pos - 1 + step,
                    h_in,
                    slot.ids[step],
                    step,
                    slot.cap,
                    slot.cum_p,
                    slot.ids[1..],
                    slot.conf[0..],
                )) |k| {
                    slot.count = k;
                    break;
                }
            }
        }
        var live: [max_slots]*Request = undefined;
        var ids: [max_slots]u32 = undefined;
        var rows: [max_slots]Arr = undefined;
        var tmp: Ops = .{ .s = m.s };
        defer tmp.deinit();
        const reuse = step != 0 and api.getShape(hidden)[0] == n;
        const contiguous = !reuse and step != 0 and isContiguousRange(source[0..n]);
        for (active[0..n], 0..) |i, b| {
            live[b] = reqs[i];
            ids[b] = slots[i].ids[step];
            if (!reuse and !contiguous) rows[b] = if (step == 0) reqs[i].hidden else try tmp.own(try model_mod.rows(hidden, source[b], source[b] + 1));
        }
        const emb = try tmp.own(try m.embed(ids[0..n]));
        const h = if (reuse)
            hidden
        else if (contiguous)
            try tmp.own(try model_mod.rows(hidden, source[0], source[0] + n))
        else if (n == 1)
            rows[0]
        else
            try tmp.own(try api.concat(rows[0..n], 0));
        const next = try predictBatch(m, live[0..n], step, emb, h);
        api.free(hidden);
        hidden = next;
        var picks: [max_slots]Pick = undefined;
        try shortlist.pickDraftBatch(m, hidden, picks[0..n]);
        var kept: usize = 0;
        for (active[0..n], picks[0..n], 0..) |i, pick, b| {
            const slot = &slots[i];
            slot.ids[step + 1] = pick.id;
            slot.conf[step] = pick.conf;
            slot.count = step + 1;
            if (slot.count == slot.cap or (early and shouldStop(&slot.cum_p, pick.conf, step))) continue;
            active[kept] = i;
            source[kept] = b;
            kept += 1;
        }
        n = kept;
    }
    var done: usize = 0;
    errdefer for (drafts_out[0..done]) |*d| d.deinit();
    for (slots[0..reqs.len], drafts_out) |slot, *out| {
        const ids = try m.allocator.dupe(u32, slot.ids[0 .. slot.count + 1]);
        errdefer m.allocator.free(ids);
        out.* = .{ .allocator = m.allocator, .ids = ids, .conf = try m.allocator.dupe(f32, slot.conf[0..slot.count]) };
        done += 1;
    }
}

var indirect_env_cached: ?bool = null;
var fallback_warned: bool = false;

fn indirectEnabled() bool {
    return mtp_gate.envEnabled(&indirect_env_cached, "SUSHI_MISTRAL5_MTP_INDIRECT");
}

/// Encodes steps `start_step..cap` into a single Cooler command buffer using GPU indirect-dispatch
/// early-exit gating (`sushi_mtp_indirect_gate_step`), writing drafted tokens into `tokens_dst[start_step..k]`
/// and confidences into `confs_dst[start_step..k]`. Returns final count `k`, or `null` when unavailable.
fn runIndirectFrom(
    m: *Model,
    req: *Request,
    pos0: usize,
    initial_hidden: Arr,
    pending: u32,
    start_step: usize,
    cap: usize,
    init_cum_p: f32,
    tokens_dst: []u32,
    confs_dst: []f32,
) !?usize {
    if (api.core_mod.dryOn() or req.offload_rt != null or cap > depth or start_step >= cap or cap - start_step < 2) return null;
    if (tokens_dst.len < cap or confs_dst.len < cap) return error.TensorShape;
    if (pending >= m.config.vocab_size) return error.InvalidMistral5Input;
    const words_per_step: usize = @as(usize, mtp_gate.max_gate_slots) * 3;
    const total_words: usize = (cap - 1) * words_per_step;

    var full_stack: [(depth - 1) * mtp_gate.max_gate_slots * 3]u32 = undefined;
    const full_cpu = full_stack[0..total_words];
    @memset(full_cpu, 0);

    const cond_buf = try api.newData(full_cpu.ptr, &.{@intCast(total_words)}, .uint32);
    defer api.free(cond_buf);
    const full_buf = try api.newData(full_cpu.ptr, &.{@intCast(total_words)}, .uint32);
    defer api.free(full_buf);

    const state_init = [mtp_gate.step_state_words]u32{ 1, @intCast(start_step), @bitCast(init_cum_p), 0 };
    const state_buf = try api.newData(&state_init, &.{mtp_gate.step_state_words}, .uint32);
    defer api.free(state_buf);
    var tok_zero: [depth]u32 = @splat(0);
    var conf_zero: [depth]f32 = @splat(0);
    const tokens_out = try api.newData(&tok_zero, &.{@intCast(cap)}, .uint32);
    defer api.free(tokens_out);
    const confs_out = try api.newData(&conf_zero, &.{@intCast(cap)}, .float32);
    defer api.free(confs_out);

    const thr = earlyStopThresholds();
    var hidden = try api.retain(initial_hidden);
    defer api.free(hidden);
    var prev_tok = try api.newData(&pending, &.{1}, .uint32);
    defer api.free(prev_tok);

    try api.beginNoKick();
    defer api.endNoKick();

    var bad_total: u32 = 0;
    for (start_step..cap) |i| {
        var gate_open = false;
        defer if (gate_open) {
            _ = api.endDispatchGate();
        };
        if (i > start_step) {
            const gidx = i - 1;
            const full_dst = full_cpu[gidx * words_per_step ..][0..words_per_step];
            gate_open = try api.beginDispatchGate(cond_buf, gidx * words_per_step * @sizeOf(u32), full_dst, mtp_gate.max_gate_slots);
            if (!gate_open) return null;
        }

        const emb = try m.embedIndices(prev_tok);
        defer api.free(emb);
        const h = try predict(m, req, pos0 + (i - start_step), emb, hidden, false);
        api.free(hidden);
        hidden = h;
        const dp = try shortlist.pickDraftDevice(m, h);
        api.free(prev_tok);
        prev_tok = dp.id;
        defer api.free(dp.conf);

        if (gate_open) {
            const res = api.endDispatchGate();
            gate_open = false;
            bad_total +|= res.bad;
        }

        const has_next = (i + 1) < cap;
        const next_words: u32 = if (has_next) @intCast(words_per_step) else 0;
        try mtp_gate.encodeStepGate(
            dp.id,
            dp.conf,
            full_buf,
            cond_buf,
            state_buf,
            tokens_out,
            confs_out,
            @intCast(i),
            @intCast(cap),
            @intCast(m.config.vocab_size),
            next_words,
            thr.cum_p,
            thr.step_p,
        );
    }

    // Populate shared-memory `full_buf` right before the single pass submission so every
    // `gate_k` sees the exact recorded indirect grids for step `k + 1`.
    try api.writeSharedWords(full_buf, 0, full_cpu);

    if (bad_total > 0 and !fallback_warned) {
        fallback_warned = true;
        @import("../log.zig").warn("[mistral5-mtp] indirect gate encountered {d} non-indirectable dispatch(es); using direct dispatch for this round\n", .{bad_total});
    }

    // Single CPU-GPU sync for the entire draft chain.
    try api.evalAll(&.{ state_buf, tokens_out, confs_out });
    const state_host = try api.hostResult(u32, state_buf, null);
    const k: usize = state_host[1];
    if (k <= start_step or k > cap) return error.TensorShape;
    const tok_host = try api.hostResult(u32, tokens_out, @intCast(m.config.vocab_size));
    for (tok_host[start_step..k]) |id| if (id >= m.config.vocab_size) return error.InvalidMistral5Input;
    const conf_host = try api.hostResult(f32, confs_out, null);

    @memcpy(tokens_dst[start_step..k], tok_host[start_step..k]);
    @memcpy(confs_dst[start_step..k], conf_host[start_step..k]);
    return k;
}

/// Encodes all `cap` draft steps into a single Cooler command buffer using GPU indirect-dispatch
/// early-exit gating (`sushi_mtp_indirect_gate_step`). Reduces up to 7 CPU-GPU syncs/round to 1.
/// Caller must reserve uncommitted KV rows via `draftCapacity(m, req, limit)` first.
/// Returns `null` when unavailable (dry recording or gate incompatibility fallback).
fn runIndirect(m: *Model, req: *Request, pending: u32, cap: usize) !?Draft {
    var tok_buf: [depth]u32 = undefined;
    var conf_buf: [depth]f32 = undefined;
    const k = (try runIndirectFrom(m, req, req.cache.pos - 1, req.hidden, pending, 0, cap, 1.0, &tok_buf, &conf_buf)) orelse return null;
    var tokens = try m.allocator.alloc(u32, k + 1);
    errdefer m.allocator.free(tokens);
    tokens[0] = pending;
    @memcpy(tokens[1 .. k + 1], tok_buf[0..k]);
    const conf = try m.allocator.dupe(f32, conf_buf[0..k]);
    return .{ .allocator = m.allocator, .ids = tokens, .conf = conf, .logits = &.{} };
}

fn run(m: *Model, req: *Request, pending: u32, limit: usize, sample: ?Sample) !Draft {
    const cap = try draftCapacity(m, req, limit);
    if (sample == null and cap >= 2 and earlyStopEnabled() and indirectEnabled()) {
        if (try runIndirect(m, req, pending, cap)) |d| return d;
    }
    var session: Session = .{ .m = m, .req = req, .pos = req.cache.pos - 1, .hidden = try api.retain(req.hidden), .sample = sample };
    defer api.free(session.hidden);
    return chain(m.allocator, &session, pending, cap, if (sample != null) m.config.vocab_size else 0, earlyStopEnabled() and !api.core_mod.dryOn());
}

test "mistral5 draft feeds each chosen token and the previous hidden back through one layer" {
    const Probe = struct {
        hidden: u32 = 1,
        fn step(self: *@This(), id: u32, _: []f32, _: usize) !Pick {
            self.hidden += id;
            return .{ .id = self.hidden + 1, .conf = 0.5 };
        }
    };
    var probe: Probe = .{};
    var d = try chain(std.testing.allocator, &probe, 3, max_rows, 0, false);
    defer d.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 3, 5, 10, 20, 40, 80, 160, 320 }, d.ids);
    try std.testing.expectEqualSlices(f32, &.{ 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5 }, d.conf);
    var short = try chain(std.testing.allocator, &probe, 1, 1, 0, true);
    defer short.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 1, 321 }, short.ids);
}

test "mistral5 draft shortlist reranks strided buckets and reuses model storage" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    try shortlist.checkGpu();
}

test "mistral5 draft coarse2 signed thresholds and little-endian packing" {
    try shortlist.checkPacking();
}

test "mistral5 draft confidence uses the selected support and lowest token on ties" {
    try shortlist.checkConfidence();
}

test "mistral5 draft Gaussian 4096 x 3072 coarse2 bucket recall exceeds 99 percent" {
    try shortlist.checkRecall();
}

test "mistral5 draft contiguous range check detects edge-compacted batches" {
    try std.testing.expect(isContiguousRange(&.{}));
    try std.testing.expect(isContiguousRange(&.{3}));
    try std.testing.expect(isContiguousRange(&.{ 0, 1, 2, 3 }));
    try std.testing.expect(isContiguousRange(&.{ 2, 3, 4 }));
    try std.testing.expect(!isContiguousRange(&.{ 0, 2 }));
    try std.testing.expect(!isContiguousRange(&.{ 0, 1, 3, 4 }));
    try std.testing.expect(!isContiguousRange(&.{ 2, 1 }));
}

test "mistral5 draft batch cap ordering preserves ties and yields contiguous step prefixes" {
    const t = std.testing;
    // Equal caps keep exact original order.
    {
        var slots: [max_slots]BatchSlot = @splat(.{ .cap = 0 });
        for (0..4) |i| slots[i].cap = 4;
        var order = [_]usize{ 0, 1, 2, 3 };
        sortActiveDescByCap(&order, &slots);
        try t.expectEqualSlices(usize, &.{ 0, 1, 2, 3 }, &order);
        for (0..4) |step| try t.expectEqual(@as(usize, 4), activeCountAtStep(&order, &slots, step));
        try t.expectEqual(@as(usize, 0), activeCountAtStep(&order, &slots, 4));
    }
    // Mixed caps sort descending and shrink strictly from the tail.
    {
        var slots: [max_slots]BatchSlot = @splat(.{ .cap = 0 });
        for ([_]usize{ 2, 4, 3, 6 }, 0..) |cap, i| slots[i].cap = cap;
        var order = [_]usize{ 0, 1, 2, 3 };
        sortActiveDescByCap(&order, &slots);
        try t.expectEqualSlices(usize, &.{ 3, 1, 2, 0 }, &order);
        const want_counts = [_]usize{ 4, 4, 3, 2, 1, 1, 0 };
        for (want_counts, 0..) |want, step| {
            try t.expectEqual(want, activeCountAtStep(&order, &slots, step));
        }
    }
    // Stability across ties with a zero-cap slot excluded.
    {
        var slots: [max_slots]BatchSlot = @splat(.{ .cap = 0 });
        for ([_]usize{ 3, 0, 5, 3, 5, 1 }, 0..) |cap, i| slots[i].cap = cap;
        var order = [_]usize{ 0, 2, 3, 4, 5 };
        sortActiveDescByCap(&order, &slots);
        try t.expectEqualSlices(usize, &.{ 2, 4, 0, 3, 5 }, &order);
        try t.expectEqual(@as(usize, 5), activeCountAtStep(&order, &slots, 0));
        try t.expectEqual(@as(usize, 4), activeCountAtStep(&order, &slots, 1));
        try t.expectEqual(@as(usize, 4), activeCountAtStep(&order, &slots, 2));
        try t.expectEqual(@as(usize, 2), activeCountAtStep(&order, &slots, 3));
        try t.expectEqual(@as(usize, 2), activeCountAtStep(&order, &slots, 4));
        try t.expectEqual(@as(usize, 0), activeCountAtStep(&order, &slots, 5));
    }
}

test "mistral5 draft batch indirect gate simulation matches step-by-step early stop across mixed caps and cutoffs" {
    const t = std.testing;
    const device = @import("sushi_device");
    const simStep = struct {
        fn run(
            state: *[4]u32,
            toks_out: []u32,
            confs_out: []f32,
            tok: u32,
            conf: f32,
            k: u32,
            max_steps: u32,
            vocab_size: u32,
            cum_p_thr: f32,
            step_p_thr: f32,
        ) void {
            const was_alive = state[0];
            var next_go: u32 = 0;
            if (was_alive != 0 and k < max_steps) {
                toks_out[k] = tok;
                confs_out[k] = conf;
                state[1] = k + 1;
                if (k + 1 < max_steps) {
                    const p: f32 = 1.0 / (1.0 + @exp(-conf));
                    const cp: f32 = @as(f32, @bitCast(state[2])) * p;
                    state[2] = @bitCast(cp);
                    const bad_tok = vocab_size != 0 and tok >= vocab_size;
                    const stop = bad_tok or std.math.isNan(conf) or cp < cum_p_thr or (k >= 1 and p < step_p_thr);
                    next_go = if (stop) 0 else 1;
                }
                state[0] = next_go;
            }
        }
    }.run;

    const nax_scope = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax_scope.end();
    const thr = earlyStopThresholds();

    // 4 slots with mixed caps {2, 6, 4, 5} and mixed confidence profiles:
    // slot 0: high conf (hits cap 2)
    // slot 1: stops at step 1 via step_p (0.95 then 0.20)
    // slot 2: NaN at step 0 (freezes at count 1)
    // slot 3: high conf throughout (reaches cap 5 alone on tail step 4)
    const caps = [_]usize{ 2, 6, 4, 5 };
    const conf_seq = [4][depth]f32{
        .{ 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0 },
        .{ @log(0.95 / 0.05), @log(0.20 / 0.80), 4.0, 4.0, 4.0, 4.0, 4.0 },
        .{ std.math.nan(f32), 4.0, 4.0, 4.0, 4.0, 4.0, 4.0 },
        .{ 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5 },
    };

    var slots: [max_slots]BatchSlot = @splat(.{ .cap = 0 });
    var order = [_]usize{ 0, 1, 2, 3 };
    for (caps, 0..) |c, i| slots[i].cap = c;
    sortActiveDescByCap(&order, &slots);
    const max_cap = slots[order[0]].cap;

    var states: [4][4]u32 = @splat(.{ 1, 0, @bitCast(@as(f32, 1.0)), 0 });
    var toks: [4][depth]u32 = @splat(@splat(0));
    var confs: [4][depth]f32 = @splat(@splat(0));
    var batch_go = true;
    var executed_steps: usize = 0;

    for (0..max_cap) |step| {
        const n_step = activeCountAtStep(&order, &slots, step);
        const n_next = if (step + 1 < max_cap) activeCountAtStep(&order, &slots, step + 1) else 0;
        if (batch_go) executed_steps += 1;
        for (0..n_step) |j| {
            const slot_idx = order[j];
            // Simulate poisoned/stale outputs when a step was skipped by the GPU gate.
            const tok_in: u32 = if (batch_go) @intCast(100 + slot_idx * 10 + step) else 999_999;
            const conf_in: f32 = if (batch_go) conf_seq[slot_idx][step] else std.math.nan(f32);
            simStep(&states[j], &toks[j], &confs[j], tok_in, conf_in, @intCast(step), @intCast(caps[slot_idx]), 1000, thr.cum_p, thr.step_p);
        }
        if (n_next == 1) {
            batch_go = states[0][0] != 0;
        } else if (n_next >= 2) {
            var alives: [4]u32 = undefined;
            for (0..n_next) |j| alives[j] = states[j][0];
            batch_go = mtp_gate.batchContinueDecision(alives[0..n_next]);
        }
    }

    // Slot 1 (cap 6, order[0]) stopped at step 1, while slot 3 (cap 5, order[1]) stayed alive through step 4;
    // step 5 had only order[0] (already stopped) -> skipped by the gate!
    try t.expectEqual(@as(usize, 5), executed_steps);

    // Compare every slot against independent CPU `shouldStop` reference.
    for (order, 0..) |slot_idx, j| {
        var cum_p: f32 = 1.0;
        var want_k: usize = 0;
        for (0..caps[slot_idx]) |step| {
            want_k = step + 1;
            if (want_k < caps[slot_idx] and shouldStop(&cum_p, conf_seq[slot_idx][step], step)) break;
        }
        try t.expectEqual(want_k, states[j][1]);
        for (0..want_k) |step| {
            try t.expectEqual(@as(u32, @intCast(100 + slot_idx * 10 + step)), toks[j][step]);
            if (std.math.isNan(conf_seq[slot_idx][step])) {
                try t.expect(std.math.isNan(confs[j][step]));
            } else {
                try t.expectEqual(conf_seq[slot_idx][step], confs[j][step]);
            }
        }
    }
}

test "mistral5 primeKvTailWidth keeps KV tail within warmed FAST6-G1 regimes" {
    for ([_]c_int{ 4608, 8704 }) |n_total| {
        for ([_]c_int{ 1, 2, 3, 9, 17, 65, 512 }) |t| {
            const w = primeKvTailWidth(n_total, t, true);
            try std.testing.expectEqual(@as(c_int, 512), w);
            try std.testing.expectEqual(@as(c_int, 0), @rem(n_total - w, 64));
        }
        for ([_]c_int{ 4, 5, 6, 7, 8 }) |t| {
            const w = primeKvTailWidth(n_total, t, true);
            try std.testing.expectEqual(@as(c_int, 1088), w);
            try std.testing.expect(w > 1024);
            try std.testing.expectEqual(@as(c_int, 0), @rem(w, 8));
            try std.testing.expectEqual(@as(c_int, 0), @rem(n_total - w, 64));
        }
        for ([_]c_int{ 1, 2, 4, 8 }) |t| {
            try std.testing.expectEqual(@as(c_int, 1088), primeKvTailWidth(n_total, t, false));
        }
        for ([_]c_int{ 9, 64 }) |t| {
            try std.testing.expectEqual(@as(c_int, 512), primeKvTailWidth(n_total, t, false));
        }
    }
    try std.testing.expectEqual(@as(c_int, 512), primeKvTailWidth(1024, 1, true));
    try std.testing.expectEqual(@as(c_int, 1024), primeKvTailWidth(1024, 4, true));
}

test "mistral5 draft chain stops on cumulative confidence and preserves confident depth" {
    const device = @import("sushi_device");
    const Probe = struct {
        p: f32,
        first: ?f32 = null,
        calls: usize = 0,
        fn step(self: *@This(), id: u32, _: []f32, _: usize) !Pick {
            self.calls += 1;
            const p = if (self.calls == 1) self.first orelse self.p else self.p;
            return .{ .id = id + 1, .conf = @log(p / (1 - p)) };
        }
    };
    {
        const nax_scope = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer nax_scope.end();
        for ([_]f32{ 0.85, 0.55, 0.45, 0.25, 0.19 }, [_]usize{ 7, 3, 3, 2, 1 }) |p, k| {
            var probe: Probe = .{ .p = p };
            var d = try chain(std.testing.allocator, &probe, 7, depth, 0, true);
            defer d.deinit();
            try std.testing.expectEqual(k, probe.calls);
            try std.testing.expectEqual(k, d.conf.len);
            try std.testing.expectEqual(k + 1, d.ids.len);
            try std.testing.expectEqual(7 + k, d.ids[k]);
        }
        for ([_]f32{ 0.27, 0.29 }, [_]usize{ 2, 3 }) |p, k| {
            var probe: Probe = .{ .first = 0.95, .p = p };
            var d = try chain(std.testing.allocator, &probe, 7, depth, 0, true);
            defer d.deinit();
            try std.testing.expectEqual(k, probe.calls);
        }
    }
    // Non-NAX tightens early-stop (cum_p < 0.30 or i >= 1 and p < 0.38) while keeping high-confidence depth.
    {
        const non_nax_scope = device.withProfile(device.simdOnly());
        defer non_nax_scope.end();
        for ([_]f32{ 0.85, 0.55, 0.45, 0.29, 0.19 }, [_]usize{ 7, 3, 2, 1, 1 }) |p, k| {
            var probe: Probe = .{ .p = p };
            var d = try chain(std.testing.allocator, &probe, 7, depth, 0, true);
            defer d.deinit();
            try std.testing.expectEqual(k, probe.calls);
            try std.testing.expectEqual(k, d.conf.len);
        }
        for ([_]f32{ 0.37, 0.39 }, [_]usize{ 2, 3 }) |p, k| {
            var probe: Probe = .{ .first = 0.95, .p = p };
            var d = try chain(std.testing.allocator, &probe, 7, depth, 0, true);
            defer d.deinit();
            try std.testing.expectEqual(k, probe.calls);
        }
    }
}

test "mistral5 draft chain keeps sampled rows paired through a stop and forced width" {
    const Probe = struct {
        sample: Sample,
        fn step(self: *@This(), id: u32, row: []f32, i: usize) !Pick {
            @memset(row, 0);
            row[3] = @floatFromInt(id + 10);
            return self.sample.pick(std.testing.allocator, row, i);
        }
    };
    var probe: Probe = .{ .sample = .{
        .sampling = .{ .temperature = 0.8 },
        .suppress = &.{ false, false, false, true },
        .root = 91,
        .base = 17,
    } };
    for ([_]bool{ true, false }, [_]usize{ 2, depth }) |stop, k| {
        var d = try chain(std.testing.allocator, &probe, 7, depth, 4, stop);
        defer d.deinit();
        try std.testing.expectEqual(k * 4, d.logits.len);
        try std.testing.expectEqual(k + 1, d.ids.len);
        for (0..k) |i| {
            const row = d.logits[i * 4 ..][0..4];
            try std.testing.expectEqual(@as(f32, @floatFromInt(d.ids[i] + 10)), row[3]);
            try std.testing.expectEqual(try spec.sampleFromLogits(std.testing.allocator, row, probe.sample.suppress, probe.sample.sampling, 91, 17 + i), d.ids[i + 1]);
            try std.testing.expectApproxEqAbs(-@log(@as(f32, 2)), d.conf[i], 1e-6);
        }
    }
}

test "mistral5 draft solo priors split at Nano width and adapt to NAX vs non-NAX" {
    const Priors = @import("../drafter_rows.zig").CostPriors;
    const device = @import("sushi_device");
    var xfm: Trunk = undefined;
    xfm.config = .{ .hidden_size = 4096, .expert_resident = false };
    try std.testing.expectEqual(null, soloCostPriors(&xfm));
    {
        const nax_scope = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer nax_scope.end();
        xfm.config.expert_resident = true;
        xfm.config.hidden_size = 4096;
        try std.testing.expectEqual(Priors{ .plain_ms = 7.8, .step_ms = 0.7, .draft_ms = 0.8 }, soloCostPriors(&xfm).?);
        xfm.config.hidden_size = 4097;
        try std.testing.expectEqual(Priors{ .plain_ms = 20.5, .step_ms = 2.2, .draft_ms = 1.0 }, soloCostPriors(&xfm).?);
    }
    {
        const non_nax_scope = device.withProfile(device.simdOnly());
        defer non_nax_scope.end();
        xfm.config.expert_resident = true;
        xfm.config.hidden_size = 4096;
        try std.testing.expectEqual(Priors{ .plain_ms = 16.0, .step_ms = 3.0, .draft_ms = 3.5 }, soloCostPriors(&xfm).?);
        xfm.config.hidden_size = 4097;
        try std.testing.expectEqual(Priors{ .plain_ms = 42.0, .step_ms = 7.5, .draft_ms = 4.5 }, soloCostPriors(&xfm).?);
        xfm.config.expert_resident = false;
        try std.testing.expectEqual(null, soloCostPriors(&xfm));
    }
    // TP2 scaling applies to BOTH Nano (<= 4096) AND Flash (5632) across G17 and SIMD!
    const nano_tp1 = soloCostPriorsForTp(3072, true, true, false).?;
    const nano_tp2 = soloCostPriorsForTp(3072, true, true, true).?;
    try std.testing.expect(nano_tp2.plain_ms < nano_tp1.plain_ms);
    try std.testing.expect(nano_tp2.step_ms < nano_tp1.step_ms);
    const flash_tp1 = soloCostPriorsForTp(5632, true, true, false).?;
    const flash_tp2 = soloCostPriorsForTp(5632, true, true, true).?;
    try std.testing.expect(flash_tp2.plain_ms < flash_tp1.plain_ms);
    try std.testing.expect(flash_tp2.step_ms < flash_tp1.step_ms);
    try std.testing.expectEqual(flash_tp1.draft_ms, flash_tp2.draft_ms);
}

test "mistral5 draft paired norms preserve BF16 rounding and row order" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    for ([_]c_int{ 3072, 5632 }) |d| {
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        var data: [5632]u16 = undefined;
        var args: [4]Arr = undefined;
        var rng = std.Random.DefaultPrng.init(53);
        for (&args, 0..) |*arg, i| {
            for (&data) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().float(f32) * 2 - 1)) >> 16);
            arg.* = try o.own(try api.newData(&data, if (i < 2) &.{ 1, d } else &.{d}, .bfloat16));
        }
        const eps = 1e-5;
        const a = try o.rms(args[0], args[2], eps);
        const b = try o.rms(args[1], args[3], eps);
        const joined = try o.concat(&.{ a, b }, 1);
        const pair = try o.own(try normPair(args[0], args[1], args[2], args[3], d, eps));
        try std.testing.expectEqualSlices(u16, try api.data(u16, joined), try api.data(u16, pair));
    }
}

test "mistral5 draft batch matches independent mixed positions and limits" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const config = @import("mistral5_config.zig");
    const schema = @import("mistral5_weights.zig");
    const a = std.testing.allocator;
    var c = try config.Config.parseParamsJson(a, @import("mistral5_fixtures.zig").config);
    defer c.deinit(a);
    c.n_blocks = 0;
    c.n_sublayers = 0;
    c.num_gdp_blocks = 0;
    c.num_dsa_blocks = 0;
    c.n_heads = 2;
    c.dim = 128;
    c.hidden_dim = 256;
    c.vocab_size = 64;
    c.moe.num_experts = 4;
    c.moe.top_k = 2;
    c.moe.latent_dim = 128;
    c.moe.expert_hidden_dim = 128;
    c.fp8_trunk = false;

    const Reader = struct {
        o: @import("../tensor_ops.zig").Ops,
        rng: std.Random.DefaultPrng = .init(42),

        pub fn conv(self: *@This(), p: []const u8, dims: [3]c_int, k: c_int) !Arr {
            return self.get(p, "conv", &.{ try schema.convRows(dims), k }, .bf16);
        }

        pub fn get(self: *@This(), _: []const u8, name: []const u8, shape: []const c_int, weight_kind: schema.Kind) !Arr {
            const core = api.core_mod;
            const t = try core.freshHost(weight_kind.dtype(), shape);
            const result = try self.o.own(core.handle(t));
            const buf = try core.hostBytes(t);
            switch (weight_kind) {
                .bf16 => {
                    for (std.mem.bytesAsSlice(u16, buf)) |*v| {
                        // Sharpen logits so confidence stopping cannot mask a compaction error.
                        const f: f32 = if (std.mem.eql(u8, name, "mtp_norm.weight")) 128 else if (shape.len == 1) 1 else (self.rng.random().float(f32) - 0.5) / 8;
                        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
                    }
                },
                .experts => if (std.mem.endsWith(u8, name, "_scale")) @memset(buf, 120) else self.rng.random().bytes(buf),
                .i32 => self.rng.random().bytes(buf),
                .widen, .f32 => @memset(std.mem.bytesAsSlice(f32, buf), if (std.mem.eql(u8, name, "scales")) 0.002 else 0),
                else => unreachable,
            }
            return result;
        }
    };
    var reader: Reader = .{ .o = .{ .s = api.stream() } };
    defer reader.o.deinit();
    const empty: Request = .{ .spec = @import("mistral5_state.zig").Spec.fromConfig(&c), .dim = c.dim, .limit = 32, .mtp_enabled = true };
    var m: Model = .{ .allocator = a, .config = c, .storage = @import("../trunk.zig").Weights.init(a), .weights = try schema.describe(a, &c, &reader, false), .s = api.stream(), .mtp_enabled = true, .own = empty };
    defer m.storage.deinit();
    defer m.weights.deinit(a);
    const lengths = [_]usize{ 1, 5, 11, 19 };
    const ids = [_]u32{ 3, 9, 12, 17 };
    var slots: [4]Request = @splat(empty);
    defer for (&slots) |*r| r.deinit();
    var reqs: [4]*Request = undefined;

    const limits = [_]usize{ 2, 4, 3, 6 };
    for (&slots, lengths, ids, 0..) |*r, n, id, i| {
        reqs[i] = r;
        try r.reserve(n);
        r.cache.pos = n;
        r.hidden = try m.embed(&.{id + 1});
        if (n > 1) {
            const prompt: [18]u32 = @splat(id);
            const emb = try m.embed(prompt[0 .. n - 1]);
            defer api.free(emb);
            api.free(try prime(&m, r, 0, emb, emb));
        }
    }
    var copies: [4]Request = @splat(empty);
    defer for (&copies) |*r| r.deinit();
    for (&copies, reqs) |*copy, r| {
        copy.cache = try r.cache.clone();
        copy.hidden = try api.retain(r.hidden);
    }
    var sync_copies: [4]Request = @splat(empty);
    defer for (&sync_copies) |*r| r.deinit();
    var sync_reqs: [4]*Request = undefined;
    for (&sync_copies, reqs, 0..) |*copy, r, i| {
        copy.cache = try r.cache.clone();
        copy.hidden = try api.retain(r.hidden);
        sync_reqs[i] = copy;
    }

    const saved_indirect = indirect_env_cached;
    defer indirect_env_cached = saved_indirect;

    // 1. Single-CB indirect `draftBatch` vs step-by-step sync `draftBatch` and solo `chain`/`runIndirect`.
    indirect_env_cached = true;
    var got: [4]Draft = undefined;
    try draftBatch(&m, &reqs, &ids, &limits, &got);
    defer for (&got) |*g| g.deinit();

    indirect_env_cached = false;
    var sync_got: [4]Draft = undefined;
    try draftBatch(&m, &sync_reqs, &ids, &limits, &sync_got);
    defer for (&sync_got) |*g| g.deinit();

    indirect_env_cached = true;
    for (reqs, ids, limits, got, sync_got, lengths, &copies) |r, id, limit, g, sg, n, *copy| {
        try std.testing.expectEqual(n, r.cache.pos);
        const ref_cap = try draftCapacity(&m, copy, limit);
        var direct: Session = .{ .m = &m, .req = copy, .pos = n - 1, .hidden = try api.retain(copy.hidden), .sample = null };
        defer api.free(direct.hidden);
        var ref = try chain(a, &direct, id, ref_cap, 0, true);
        defer ref.deinit();
        const gated_cap = try draftCapacity(&m, r, limit);
        var gated = (try runIndirect(&m, r, id, gated_cap)) orelse return error.TestUnexpectedNull;
        defer gated.deinit();
        try std.testing.expectEqualSlices(u32, ref.ids, gated.ids);
        try std.testing.expectEqualSlices(f32, ref.conf, gated.conf);
        try std.testing.expectEqual(n, r.cache.pos);
        try std.testing.expectEqualSlices(u32, ref.ids, g.ids);
        try std.testing.expectEqualSlices(u32, sg.ids, g.ids);
        try std.testing.expectEqual(limit, g.conf.len);
        try std.testing.expectEqual(ref.conf.len, g.conf.len);
        try std.testing.expectEqual(sg.conf.len, g.conf.len);
        for (ref.conf, g.conf) |want, actual| try std.testing.expect(@abs(want - actual) < 1e-4);
        for (sg.conf, g.conf) |want, actual| try std.testing.expect(@abs(want - actual) < 1e-4);
    }

    // 2. Fixed-depth single-CB path (`runBatchFixed`) matches step-by-step sync bit-for-bit on mixed caps.
    {
        var fixed_slots: [max_slots]BatchSlot = undefined;
        var fixed_order: [4]usize = .{ 0, 1, 2, 3 };
        for (reqs, ids, limits, 0..) |r, id, limit, i| {
            fixed_slots[i] = .{ .cap = try draftCapacity(&m, r, limit) };
            fixed_slots[i].ids[0] = id;
        }
        sortActiveDescByCap(&fixed_order, &fixed_slots);
        try std.testing.expect(try runBatchFixed(&m, &reqs, &fixed_order, &fixed_slots));
        for (got, 0..) |g, i| {
            try std.testing.expectEqual(g.conf.len, fixed_slots[i].count);
            try std.testing.expectEqualSlices(u32, g.ids, fixed_slots[i].ids[0 .. fixed_slots[i].count + 1]);
            for (g.conf, fixed_slots[i].conf[0..fixed_slots[i].count]) |want, actual| {
                try std.testing.expect(@abs(want - actual) < 1e-4);
            }
        }
    }

    if (earlyStopEnabled()) {
        // 3. Moderate norm exercises mixed partial per-slot early-stop while sibling slots continue.
        const saved_norm = m.weights.mtp.?.norm;
        defer m.weights.mtp.?.norm = saved_norm;
        {
            const mid_bits: [128]u16 = @splat(@truncate(@as(u32, @bitCast(@as(f32, 8.0))) >> 16));
            const mid_norm = try api.newData(&mid_bits, &.{128}, .bfloat16);
            defer api.free(mid_norm);
            m.weights.mtp.?.norm = mid_norm;

            indirect_env_cached = true;
            var mixed: [4]Draft = undefined;
            try draftBatch(&m, &reqs, &ids, &limits, &mixed);
            defer for (&mixed) |*g| g.deinit();

            indirect_env_cached = false;
            var mixed_sync: [4]Draft = undefined;
            try draftBatch(&m, &sync_reqs, &ids, &limits, &mixed_sync);
            defer for (&mixed_sync) |*g| g.deinit();

            for (mixed, mixed_sync) |g, sg| {
                try std.testing.expectEqualSlices(u32, sg.ids, g.ids);
                try std.testing.expectEqual(sg.conf.len, g.conf.len);
                for (sg.conf, g.conf) |want, actual| try std.testing.expect(@abs(want - actual) < 1e-4);
            }
        }

        // 4. Zero norm forces all active slots to stop at step 0 across mixed caps & a zero-cap slot.
        const zero_norm = try api.zeros(&.{128}, .bfloat16);
        defer api.free(zero_norm);
        m.weights.mtp.?.norm = zero_norm;
        const stop_cap = try draftCapacity(&m, reqs[2], 4);
        var gated = (try runIndirect(&m, reqs[2], ids[2], stop_cap)) orelse return error.TestUnexpectedNull;
        defer gated.deinit();
        try std.testing.expectEqual(@as(usize, 1), gated.conf.len);
        try std.testing.expectEqual(lengths[2], reqs[2].cache.pos);

        indirect_env_cached = true;
        var stopped: [3]Draft = undefined;
        try draftBatch(&m, reqs[0..3], ids[0..3], &.{ 3, 0, 4 }, &stopped);
        defer for (&stopped) |*g| g.deinit();

        indirect_env_cached = false;
        var stopped_sync: [3]Draft = undefined;
        try draftBatch(&m, sync_reqs[0..3], ids[0..3], &.{ 3, 0, 4 }, &stopped_sync);
        defer for (&stopped_sync) |*g| g.deinit();

        for (stopped, stopped_sync, ids[0..3], [_]usize{ 1, 0, 1 }) |g, sg, pending, count| {
            try std.testing.expectEqual(pending, g.ids[0]);
            try std.testing.expectEqual(count, g.conf.len);
            try std.testing.expectEqualSlices(u32, sg.ids, g.ids);
            try std.testing.expectEqualSlices(f32, sg.conf, g.conf);
        }
    }
}
