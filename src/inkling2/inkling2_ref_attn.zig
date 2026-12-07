//! Inkling-2's attention for ONE layer, CPU f32 reference — the oracle the Metal kernels are checked
//! against. Paths below are relative to /Users/siu/testing/inkling2-small-ref/sglang/. The layer order:
//! 1. Projection (the kvqr linear) producing q, k, v, r, gate, sinks — outside this file
//!    (inkling_common/inkling2_attn.py:547 `_project_sources`).
//! 2. Short conv on k and v (global layers add the dynamic input): inkling2_attn.py:394 `_prologue`
//!    lines 396-407, kernel kernels_ops/mamba/inkling2_sconv.py. Already implemented in
//!    inkling2_ref_ops.zig (`shortConv`/`dynamicConv`); `attend` receives k and v ALREADY convolved.
//! 3. tau (log scaling), global layers only: tau = 1 + alpha * log(max((pos + 1) / n_floor, 1))
//!    — inkling2_attn.py:408-414, kernels_ops/attention/inkling2_attn.py:358 `_tau_kernel`.
//! 4. l2 clip with learnable per-head scale and eps 1e-6: q (tau as output_scale), k (no tau, no
//!    scale in the real config), r (tau); then gamma-less RMSNorm on v (eps = layer.v_norm_eps)
//!    — inkling2_attn.py:415-425; the formula is kernels_ops/attention/inkling2_attn_prologue.py:40
//!    `_l2_clip` (coeff = min(threshold / (eps + norm), 1), tau multiplied AFTER the clip, lines
//!    84-86) and kernels_ops/layernorm/inkling2_qk_l2_clip.py; v_norm: inkling_common/inkling2_norm.py:7.
//! 5. rel bias: einsum("thd,de->the", r, proj), proj [d_rel, extent] — inkling_common/attn.py:183
//!    `RelLogitsProj` (`_project`, line 203).
//! 6. score = (q . k) * head_dim^-0.5 + rel_bias[t, h, dist], dist = pos_q - pos_k clamped: the bias
//!    applies only for 0 <= dist < extent, else 0 — inkling_common/attn.py:62 `score_mod_rel_bias`;
//!    the scaling is inkling2_attn.py:217 (`self.scaling = head_dim**-0.5`) into RadixAttention (line 320).
//!    Causal mask always; local layers also a sliding window (inkling2_attn.py:325 passes
//!    sliding_window_size - 1 as FA's left window, so distances 0..1023 are attended: here `window`
//!    counts attended distances, 0 <= dist < window, and is sliding_window_size = 1024).
//! 7. Softmax with the sink: out = sum_j exp(s_j) v_j / (sum_j exp(s_j) + exp(sink)), the exact form
//!    of FA-output * sigmoid(lse - sink) — kernels_ops/attention/inkling2_attn.py:42 `_gate_sink_kernel`
//!    lines 66-70.
//! 8. Elementwise gate: out *= sigmoid(gate[t, h, d]) — the same kernel, line 68 (gate is per
//!    (token, head, dim), from the GATE shard of the projection).
//! 9. Output is [tokens, heads, head_dim], BEFORE `o_proj` (`wo_ud`) — inkling2_attn.py:845-870.
//!
//! GQA: q head h reads kv head h / (heads / kv_heads) — the FA backend's standard mapping (real config:
//! 48 q heads, 8 kv heads). Local layers (config.json `local_layer_ids`) have no tau and only the
//! static conv; global layers have tau and the dynamic conv. Everything is f32, one sequence, no batch.
const std = @import("std");
const ref_ops = @import("inkling2_ref_ops.zig");

/// An input slice's size does not match the explicit geometry, or a scratch buffer ran out of memory.
pub const Error = error{ ShapeMismatch, OutOfMemory };

/// tau = 1 + alpha * log(max((pos + 1) / n_floor, 1)) — inkling_common/attn.py:95-101
/// `compute_log_scaling_tau` and kernels_ops/attention/inkling2_attn.py:358-375 `_tau_kernel`
/// (`ratio = max((pos + 1) * (1 / FLOOR), 1)`).
pub fn logScalingTau(pos: u32, n_floor: u32, alpha: f32) f32 {
    const n: f32 = @floatFromInt(pos + 1);
    const ratio = @max(n / @as(f32, @floatFromInt(n_floor)), 1.0);
    return 1.0 + alpha * @log(ratio);
}

/// `out[t, h, e] = sum_d r[t, h, d] * proj[d, e]` — einsum("thd,de->the") of `RelLogitsProj._project`
/// (inkling_common/attn.py:203). All slices flat row-major: r [tokens, heads, d_rel],
/// proj [d_rel, extent], out [tokens, heads, extent].
pub fn relBias(
    r: []const f32,
    proj: []const f32,
    tokens: usize,
    heads: usize,
    d_rel: usize,
    extent: usize,
    out: []f32,
) Error!void {
    if (r.len != tokens * heads * d_rel) return error.ShapeMismatch;
    if (proj.len != d_rel * extent) return error.ShapeMismatch;
    if (out.len != tokens * heads * extent) return error.ShapeMismatch;
    for (0..tokens) |t| {
        for (0..heads) |h| {
            for (0..extent) |e| {
                var s: f32 = 0;
                for (0..d_rel) |d| {
                    s += r[(t * heads + h) * d_rel + d] * proj[d * extent + e];
                }
                out[(t * heads + h) * extent + e] = s;
            }
        }
    }
}

/// One layer's geometry and constants. Real config (config.json text_config): heads 48, kv_heads 8,
/// head_dim 128, d_rel 16, extent 1024, qk_threshold 22.627416997969522 (qk_l2_clip_threshold),
/// rel_threshold 8.0 (rel_l2_clip_threshold), n_floor 8192 (log_scaling_n_floor), alpha 0.1
/// (log_scaling_alpha), v_norm_eps 1e-6 (rms_norm_eps, use_value_norm_no_gamma = true). Local layers
/// (config.json `local_layer_ids`) use window = sliding_window_size = 1024 (FA left window 1023) and no tau.
pub const Layer = struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    extent: u32,
    qk_threshold: f32,
    rel_threshold: f32,
    /// Attended distances are [0, window); null = global layer (full causal attention).
    window: ?u32 = null,
    /// Log-scaling floor; null, or a local layer (window != null), means no tau at all.
    n_floor: ?u32 = null,
    alpha: f32 = 0.0,
    /// RMSNorm eps applied to v after the conv; null = no v_norm.
    v_norm_eps: ?f32 = null,
};

/// Gamma-less RMSNorm on one row: x * rsqrt(mean(x^2) + eps) — inkling_common/inkling2_norm.py:7-25
/// (elementwise_affine = false) and the prologue's `_rms_norm128`
/// (inkling2_attn_prologue.py:95-112, `rstd = rsqrt(total / 128 + eps)`).
fn rmsNormRow(row: []f32, eps: f32) void {
    var ss: f32 = 0;
    for (row) |x| ss += x * x;
    const rstd = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(row.len)) + eps);
    for (row) |*x| x.* *= rstd;
}

/// Clips one row in place: copy into `buf`, apply `ref_ops.l2Clip` (per-column scale, eps 1e-6 baked
/// in, matching QKL2Clip's `eps=1e-6` at inkling2_attn.py:255-261), then multiply by `tau` — the
/// output_scale, applied AFTER the clip (inkling2_attn_prologue.py:84-86). `tau` is 1.0 when the
/// layer has no log scaling.
fn clipRow(buf: []f32, row: []f32, scale: ?[]const f32, threshold: f32, tau: f32) Error!void {
    @memcpy(buf[0..row.len], row);
    try ref_ops.l2Clip(buf[0..row.len], row.len, scale, threshold);
    for (0..row.len) |d| row[d] = buf[d] * tau;
}

/// The prologue's outputs on owned copies; the caller frees every slice.
const Prep = struct {
    qc: []f32,
    kc: []f32,
    vc: []f32,
    rc: []f32,
    rel: []f32,
    fn deinit(self: Prep, allocator: std.mem.Allocator) void {
        allocator.free(self.qc);
        allocator.free(self.kc);
        allocator.free(self.vc);
        allocator.free(self.rc);
        allocator.free(self.rel);
    }
};

/// The prologue on copies of q, k, v, r (inkling2_attn.py:394-425 `_prologue`): RMSNorm on v when
/// `v_norm_eps` is set, l2 clip of q/k/r with their per-head scales, tau multiplied into q and r
/// (global layers only), then the rel-bias einsum. The conv is NOT here: k and v arrive convolved.
fn prepQKR(
    allocator: std.mem.Allocator,
    layer: Layer,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    r: []const f32,
    q_scale: ?[]const f32,
    k_scale: ?[]const f32,
    r_scale: ?[]const f32,
    proj: []const f32,
    q_positions: []const u32,
) Error!Prep {
    const hd: usize = layer.head_dim;
    const dr: usize = layer.d_rel;
    const heads: usize = layer.heads;
    const kvh: usize = layer.kv_heads;
    const nq = q.len / (heads * hd);
    const nh = k.len / (kvh * hd);
    var qc = try allocator.dupe(f32, q);
    errdefer allocator.free(qc);
    var kc = try allocator.dupe(f32, k);
    errdefer allocator.free(kc);
    var vc = try allocator.dupe(f32, v);
    errdefer allocator.free(vc);
    var rc = try allocator.dupe(f32, r);
    errdefer allocator.free(rc);
    if (layer.v_norm_eps) |eps| {
        for (0..vc.len / hd) |row| rmsNormRow(vc[row * hd ..][0..hd], eps);
    }
    const buf = try allocator.alloc(f32, @max(hd, dr));
    defer allocator.free(buf);
    for (0..nq) |i| {
        // tau only on global layers with a floor (inkling2_attn.py:408-414).
        var tau: f32 = 1.0;
        if (layer.window == null) {
            if (layer.n_floor) |nf| tau = logScalingTau(q_positions[i], nf, layer.alpha);
        }
        for (0..heads) |h| {
            try clipRow(buf, qc[(i * heads + h) * hd ..][0..hd], if (q_scale) |s| s[h * hd ..][0..hd] else null, layer.qk_threshold, tau);
            try clipRow(buf, rc[(i * heads + h) * dr ..][0..dr], if (r_scale) |s| s[h * dr ..][0..dr] else null, layer.rel_threshold, tau);
        }
    }
    for (0..nh) |j| {
        for (0..kvh) |h| {
            try clipRow(buf, kc[(j * kvh + h) * hd ..][0..hd], if (k_scale) |s| s[h * hd ..][0..hd] else null, layer.qk_threshold, 1.0);
        }
    }
    const rel = try allocator.alloc(f32, nq * heads * layer.extent);
    errdefer allocator.free(rel);
    try relBias(rc, proj, nq, heads, dr, layer.extent, rel);
    return .{ .qc = qc, .kc = kc, .vc = vc, .rc = rc, .rel = rel };
}

/// Decode and any q-over-history case: q, r, gate, sinks and q_positions carry the last `nq` rows;
/// k, v and kv_positions carry the whole history. `attend` below is the nq == nh single-sequence case.
pub fn attendRows(
    allocator: std.mem.Allocator,
    layer: Layer,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    r: []const f32,
    gate: []const f32,
    sinks: []const f32,
    q_scale: ?[]const f32,
    k_scale: ?[]const f32,
    r_scale: ?[]const f32,
    proj: []const f32,
    q_positions: []const u32,
    kv_positions: []const u32,
    out: []f32,
) Error!void {
    const hd: usize = layer.head_dim;
    const heads: usize = layer.heads;
    const kvh: usize = layer.kv_heads;
    if (heads == 0 or kvh == 0 or hd == 0 or layer.d_rel == 0 or layer.extent == 0) return error.ShapeMismatch;
    if (heads % kvh != 0) return error.ShapeMismatch;
    const nq = q.len / (heads * hd);
    const nh = k.len / (kvh * hd);
    if (q.len != nq * heads * hd or k.len != nh * kvh * hd or v.len != k.len) return error.ShapeMismatch;
    if (r.len != nq * heads * layer.d_rel or gate.len != q.len or sinks.len != nq * heads) return error.ShapeMismatch;
    if (proj.len != layer.d_rel * layer.extent) return error.ShapeMismatch;
    if (q_positions.len != nq or kv_positions.len != nh or out.len != q.len) return error.ShapeMismatch;

    var prep = try prepQKR(allocator, layer, q, k, v, r, q_scale, k_scale, r_scale, proj, q_positions);
    defer prep.deinit(allocator);

    const group = heads / kvh;
    const scale_a: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const neg_inf = -std.math.inf(f32);
    var scores = try allocator.alloc(f32, nh);
    defer allocator.free(scores);
    for (0..nq) |i| {
        for (0..heads) |h| {
            const g = h / group;
            @memset(scores, neg_inf);
            var m = neg_inf;
            for (0..nh) |j| {
                const dist = @as(i64, q_positions[i]) - @as(i64, kv_positions[j]);
                if (dist < 0) continue;
                if (layer.window) |w| {
                    if (dist >= @as(i64, w)) continue;
                }
                var dot: f32 = 0;
                for (0..hd) |d| dot += prep.qc[(i * heads + h) * hd + d] * prep.kc[(j * kvh + g) * hd + d];
                // score_mod_rel_bias (inkling_common/attn.py:81-89): the bias is 0 once dist >= extent.
                const bias = if (dist < @as(i64, layer.extent)) prep.rel[(i * heads + h) * layer.extent + @as(usize, @intCast(dist))] else 0;
                const s = dot * scale_a + bias;
                scores[j] = s;
                if (s > m) m = s;
            }
            const obase = (i * heads + h) * hd;
            if (m == neg_inf) {
                @memset(out[obase .. obase + hd], 0);
                continue;
            }
            var l: f32 = 0;
            for (scores) |s| l += @exp(s - m);
            const denom = l + @exp(sinks[i * heads + h] - m);
            for (0..hd) |d| {
                var acc: f32 = 0;
                for (0..nh) |j| acc += @exp(scores[j] - m) * prep.vc[(j * kvh + g) * hd + d];
                const gz = gate[obase + d];
                out[obase + d] = acc / denom * (1.0 / (1.0 + @exp(-gz)));
            }
        }
    }
}

/// Prefill of one sequence: `positions` applies to q and to k/v alike (decode is `attendRows`).
pub fn attend(
    allocator: std.mem.Allocator,
    layer: Layer,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    r: []const f32,
    gate: []const f32,
    sinks: []const f32,
    q_scale: ?[]const f32,
    k_scale: ?[]const f32,
    r_scale: ?[]const f32,
    proj: []const f32,
    positions: []const u32,
    out: []f32,
) Error!void {
    return attendRows(allocator, layer, q, k, v, r, gate, sinks, q_scale, k_scale, r_scale, proj, positions, positions, out);
}

// --------------------------------------------------------------------------- tests

const testing = std.testing;

/// A test layer: 1 head, 2 dims, d_rel 1, extent 4; thresholds 1e30 make the l2 clip the identity;
/// no tau (n_floor null), no v_norm.
fn tinyLayer() Layer {
    return .{
        .heads = 1,
        .kv_heads = 1,
        .head_dim = 2,
        .d_rel = 1,
        .extent = 4,
        .qk_threshold = 1e30,
        .rel_threshold = 1e30,
    };
}

test "logScalingTau" {
    // n_floor 8, alpha 0.1: pos < 7 clamps to 1 => tau = 1; pos 7 => (8/8) => 1; pos 8 => ln(1.125);
    // pos 15 => ln(2).
    try testing.expectEqual(@as(f32, 1.0), logScalingTau(0, 8, 0.1));
    try testing.expectEqual(@as(f32, 1.0), logScalingTau(7, 8, 0.1));
    try testing.expectApproxEqAbs(@as(f32, 1.0117783), logScalingTau(8, 8, 0.1), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0693147), logScalingTau(15, 8, 0.1), 1e-6);
    // Real config values: n_floor 8192, alpha 0.1.
    try testing.expectEqual(@as(f32, 1.0), logScalingTau(8191, 8192, 0.1));
    try testing.expectApproxEqAbs(@as(f32, 1.0693147), logScalingTau(16383, 8192, 0.1), 1e-6);
}

test "tiny case computed by hand" {
    // 3 tokens, 1 head, head_dim 2, d_rel 1, extent 4. scale = 1/sqrt(2) = 0.7071068.
    // rel_logits[t][e] = r[t] * proj[e] with proj = [1, 2, 3, 4]; bias(t, j) = rel_logits[t][t - j].
    // gate = 0 => sigmoid(gate) = 0.5 per dim; sink = 0; clip is the identity (thresholds 1e30).
    // t0: score = (1*1 + 0*0)*scale + 1*1 = 1.7071068; lse = 1.7071068;
    //     out = v0 * 0.5 * sigmoid(1.7071068) = [1, 0] * 0.4232303.
    // t1: scores = (0 + 0)*scale + 2*2 = 4.0 and (0 + 0)*scale + 2*1 = 2.0;
    //     weights = [sigmoid(2), 1 - sigmoid(2)] = [0.8807971, 0.1192029]; lse = 4.1269280;
    //     out = 0.5 * sigmoid(4.1269280) * (0.8807971*[1,0] + 0.1192029*[0,1]).
    // t2: scores = 0.7071068 + 9, + 6, + 3 = [9.7071068, 6.7071068, 3.7071068];
    //     weights = [0.9503302, 0.0473142, 0.0023556]; lse = 9.7580525;
    //     out = 0.5 * sigmoid(9.7580525) * (w0*[1,0] + w1*[0,1] + w2*[1,1]).
    const q = [_]f32{ 1, 0, 0, 1, 1, 1 };
    const k = [_]f32{ 1, 0, 1, 0, 0, 1 };
    const v = [_]f32{ 1, 0, 0, 1, 1, 1 };
    const r = [_]f32{ 1, 2, 3 };
    const gate = [_]f32{ 0, 0, 0, 0, 0, 0 };
    const sinks = [_]f32{ 0, 0, 0 };
    const proj = [_]f32{ 1, 2, 3, 4 };
    const positions = [_]u32{ 0, 1, 2 };
    var out = [_]f32{ 0, 0, 0, 0, 0, 0 };
    try attend(testing.allocator, tinyLayer(), &q, &k, &v, &r, &gate, &sinks, null, null, null, &proj, &positions, &out);
    const want = [_]f32{ 0.4232303, 0.0, 0.4334067, 0.0586552, 0.4763154, 0.0248335 };
    for (want, out) |w, o| try testing.expectApproxEqAbs(w, o, 1e-5);
}

test "causality: changing k/v of token t+1 leaves rows <= t untouched" {
    const q = [_]f32{ 1, 0, 0, 1, 1, 1, 0.5, 0.5 };
    var k = [_]f32{ 1, 0, 0, 1, 1, 1, 1, 0 };
    var v = [_]f32{ 1, 0, 0, 1, 1, 1, 2, 2 };
    const r = [_]f32{ 1, 2, 3, 4 };
    const gate = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const sinks = [_]f32{ 0, 0, 0, 0 };
    const proj = [_]f32{ 1, 2, 3, 4 };
    const positions = [_]u32{ 0, 1, 2, 3 };
    var out1 = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var out2 = out1;
    try attend(testing.allocator, tinyLayer(), &q, &k, &v, &r, &gate, &sinks, null, null, null, &proj, &positions, &out1);
    k[6] = -1;
    k[7] = 3;
    v[6] = -5;
    v[7] = 9;
    try attend(testing.allocator, tinyLayer(), &q, &k, &v, &r, &gate, &sinks, null, null, null, &proj, &positions, &out2);
    try testing.expectEqualSlices(f32, out1[0..6], out2[0..6]);
}

test "local window: token 3 does not depend on token 0 with window = 2" {
    var layer = tinyLayer();
    layer.window = 2;
    const q = [_]f32{ 1, 0, 0, 1, 1, 1, 0.5, 0.5 };
    var k = [_]f32{ 1, 0, 0, 1, 1, 1, 1, 0 };
    var v = [_]f32{ 1, 0, 0, 1, 1, 1, 2, 2 };
    const r = [_]f32{ 1, 2, 3, 4 };
    const gate = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const sinks = [_]f32{ 0, 0, 0, 0 };
    const proj = [_]f32{ 1, 2, 3, 4 };
    const positions = [_]u32{ 0, 1, 2, 3 };
    var out1 = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var out2 = out1;
    try attend(testing.allocator, layer, &q, &k, &v, &r, &gate, &sinks, null, null, null, &proj, &positions, &out1);
    k[0] = 9;
    k[1] = -9;
    v[0] = 7;
    v[1] = -7;
    try attend(testing.allocator, layer, &q, &k, &v, &r, &gate, &sinks, null, null, null, &proj, &positions, &out2);
    // Token 3 attends distances [0, 2) = tokens 3 and 2 only: unchanged.
    try testing.expectEqualSlices(f32, out1[6..8], out2[6..8]);
    // Token 1 attends distances [0, 2) = tokens 1 and 0: it DOES change (the edit is real).
    var changed = false;
    for (out1[2..4], out2[2..4]) |a, b| changed = changed or a != b;
    try testing.expect(changed);
}

test "huge sink drives the output to zero" {
    // out = A / (L + exp(sink - m)): with sink = 50 the exp(sink - m) term dwarfs L, so out -> 0.
    // In SGLang's words the factor is sigmoid(lse - sink) (inkling2_attn.py:69-70), which -> 0.
    const q = [_]f32{ 1, 0, 0, 1, 1, 1 };
    const k = [_]f32{ 1, 0, 1, 0, 0, 1 };
    const v = [_]f32{ 1, 0, 0, 1, 1, 1 };
    const r = [_]f32{ 1, 2, 3 };
    const gate = [_]f32{ 0, 0, 0, 0, 0, 0 };
    const sinks = [_]f32{ 50, 50, 50 };
    const proj = [_]f32{ 1, 2, 3, 4 };
    const positions = [_]u32{ 0, 1, 2 };
    var out = [_]f32{ 0, 0, 0, 0, 0, 0 };
    try attend(testing.allocator, tinyLayer(), &q, &k, &v, &r, &gate, &sinks, null, null, null, &proj, &positions, &out);
    for (out) |o| try testing.expect(o < 1e-3);
}

test "GQA: heads 0 and 1 read kv head 0" {
    // 4 q heads, 2 kv heads, group 2: heads 0,1 -> kv 0 and heads 2,3 -> kv 1. Heads 0 and 1 get
    // identical q, r, gate and sinks, so identical outputs PROVE they read the same kv head (if
    // head 1 read kv 1 instead, its scores would differ and so would the output).
    const layer = Layer{
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 2,
        .d_rel = 1,
        .extent = 4,
        .qk_threshold = 1e30,
        .rel_threshold = 1e30,
    };
    const q = [_]f32{ 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1 };
    const k = [_]f32{ 1, 0, 0, 2, 1, 0, 0, 2 };
    const v = [_]f32{ 1, 0, 0, 1, 1, 0, 0, 1 };
    const r = [_]f32{ 1, 1, 2, 2, 1, 1, 2, 2 };
    const gate = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const sinks = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const proj = [_]f32{ 1, 2, 3, 4 };
    const positions = [_]u32{ 0, 1 };
    var out = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    try attend(testing.allocator, layer, &q, &k, &v, &r, &gate, &sinks, null, null, null, &proj, &positions, &out);
    // Token 0: head 0 = out[0..2], head 1 = out[2..4]; token 1: out[8..10] vs out[10..12].
    try testing.expectApproxEqAbs(out[0], out[2], 0);
    try testing.expectApproxEqAbs(out[1], out[3], 0);
    try testing.expectApproxEqAbs(out[8], out[10], 0);
    try testing.expectApproxEqAbs(out[9], out[11], 0);
}

test "decode equals prefill: the last row of attend matches attendRows over the history" {
    const q = [_]f32{ 1, 0, 0, 1, 1, 1, 0.5, 0.5 };
    const k = [_]f32{ 1, 0, 0, 1, 1, 1, 1, 0 };
    const v = [_]f32{ 1, 0, 0, 1, 1, 1, 2, 2 };
    const r = [_]f32{ 1, 2, 3, 4 };
    const gate = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const sinks = [_]f32{ 0, 0, 0, 0 };
    const proj = [_]f32{ 1, 2, 3, 4 };
    const positions = [_]u32{ 0, 1, 2, 3 };
    var out_full = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    try attend(testing.allocator, tinyLayer(), &q, &k, &v, &r, &gate, &sinks, null, null, null, &proj, &positions, &out_full);
    // Decode: k/v are the whole history, q/r/gate/sinks only the last row at position 3.
    const q_pos = [_]u32{3};
    const kv_pos = [_]u32{ 0, 1, 2, 3 };
    var out_last = [_]f32{ 0, 0 };
    try attendRows(
        testing.allocator,
        tinyLayer(),
        q[6..8],
        &k,
        &v,
        r[3..4],
        gate[6..8],
        sinks[3..4],
        null,
        null,
        null,
        &proj,
        &q_pos,
        &kv_pos,
        &out_last,
    );
    try testing.expectApproxEqAbs(out_full[6], out_last[0], 1e-6);
    try testing.expectApproxEqAbs(out_full[7], out_last[1], 1e-6);
}

test "rel bias is zero beyond extent on a global layer (no read past the row)" {
    // extent 2, 4 tokens, q = 0 so only the bias and the sink shape the weights. Token 3 sees distances 0..3:
    // bias(0) = r*proj[0] = 1, bias(1) = r*proj[1] = 2, distances 2 and 3 get 0 (attn.py:85-89).
    var layer = tinyLayer();
    layer.extent = 2;
    const q = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const k = [_]f32{ 1, 0, 0, 1, 1, 1, 1, 0 };
    const v = [_]f32{ 1, 0, 0, 1, 1, 1, 2, 2 };
    const r = [_]f32{ 1, 1, 1, 1 };
    const gate = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const sinks = [_]f32{ 0, 0, 0, 0 };
    const proj = [_]f32{ 1, 2 };
    const positions = [_]u32{ 0, 1, 2, 3 };
    var out = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    try attend(testing.allocator, layer, &q, &k, &v, &r, &gate, &sinks, null, null, null, &proj, &positions, &out);
    // token 3 scores: j3 -> 1, j2 -> 2, j1 -> 0, j0 -> 0; sink 0. denom = e + e^2 + 1 + 1 + 1.
    const e1 = @exp(@as(f32, 1));
    const e2 = @exp(@as(f32, 2));
    const denom = e1 + e2 + 3;
    // v: j0 [1,0], j1 [0,1], j2 [1,1], j3 [2,2]; gate 0 halves.
    const want0 = 0.5 * (1 + e2 * 1 + e1 * 2) / denom;
    const want1 = 0.5 * (1 + e2 * 1 + e1 * 2) / denom;
    try testing.expectApproxEqAbs(want0, out[6], 1e-5);
    try testing.expectApproxEqAbs(want1, out[7], 1e-5);
}
