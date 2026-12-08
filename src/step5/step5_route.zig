//! Step-5-Preview MoE router kernel: sigmoid + selection-only FP32 `router_bias` top-k selection.
//!
//! Reference math (verified from `Step-5-Preview-BF16/inference/model.py:2020-2031`):
//! - `logits = linear(hidden.float(), moe.gate.float())` (`[T, E]` FP32, NEVER BF16!)
//! - `gate_prob = sigmoid(logits)`
//! - `scores = gate_prob + router_bias`
//! - `top_scores, expert_ids = topk(scores, top_k)` (ties broken by ascending expert id)
//! - `weights = top_scores - router_bias[expert_ids]`
//! - if `renormalize`: `weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)`
//! - `weights = weights * scaling_factor` (`3.0`)
const std = @import("std");
const mlx = @import("../mlx.zig");
const metal_keys = @import("../metal_keys.zig");
const Arr = mlx.mlx_array;
const Kcfg = @import("step5_norm.zig").Kcfg;

pub const max_experts: c_int = 1024;
pub const max_k: c_int = 32;

const bar = "threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n";

pub const header: [:0]const u8 = metal_keys.HEADER ++
    \\inline ulong step5_sg_shuffle(ulong v, ushort l) {
    \\  return (ulong(metal::simd_shuffle(uint(v >> 32), l)) << 32) | ulong(metal::simd_shuffle(uint(v), l));
    \\}
    \\inline ulong step5_sg_xor(ulong v, ushort j) {
    \\  return (ulong(metal::simd_shuffle_xor(uint(v >> 32), j)) << 32) | ulong(metal::simd_shuffle_xor(uint(v), j));
    \\}
    \\inline ulong step5_sg_sort32(ulong key, uint lane) {
    \\  #pragma clang loop unroll(full)
    \\  for (uint k = 2; k <= 32; k <<= 1) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = k >> 1; j > 0; j >>= 1) {
    \\      ulong other = step5_sg_xor(key, ushort(j));
    \\      key = (((lane & j) == 0) == ((lane & k) == 0)) ? metal::min(key, other) : metal::max(key, other);
    \\    }
    \\  }
    \\  return key;
    \\}
    \\inline ulong step5_sg_merge32(ulong key, uint lane) {
    \\  #pragma clang loop unroll(full)
    \\  for (uint j = 16; j > 0; j >>= 1) {
    \\    ulong other = step5_sg_xor(key, ushort(j));
    \\    key = ((lane & j) == 0) ? metal::min(key, other) : metal::max(key, other);
    \\  }
    \\  return key;
    \\}
    \\inline ulong step5_sg_best16_of4(threadgroup const ulong* lists, uint lane) {
    \\  ulong a = step5_sg_merge32(lane < 16 ? lists[lane] : lists[16 + (31 - lane)], lane);
    \\  ulong b = step5_sg_merge32(lane < 16 ? lists[32 + lane] : lists[48 + (31 - lane)], lane);
    \\  ulong b_rev = step5_sg_shuffle(b, ushort(31 - lane));
    \\  return step5_sg_merge32(lane < 16 ? a : b_rev, lane);
    \\}
;

const head =
    \\#pragma clang fp contract(off)
    \\const uint i = thread_position_in_threadgroup.x;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint lane = i & 31u;
    \\#ifdef SUSHI_METALLIB
    \\threadgroup float sc[1024];
    \\threadgroup ulong keys[1024];
    \\threadgroup ulong cand[256];
    \\threadgroup ulong cand2[64];
    \\threadgroup uint picked_id[32];
    \\#else
    \\threadgroup float sc[E];
    \\threadgroup ulong keys[(N > 32 && !FAST) ? N : 1];
    \\threadgroup ulong cand[FAST ? 256 : 1];
    \\threadgroup ulong cand2[FAST ? 64 : 1];
    \\threadgroup uint picked_id[FAST ? 1 : K];
    \\#endif
    \\threadgroup float total[1];
    \\ulong key = ~0ul;
    \\if (i < uint(E)) {
    \\  const float x = logits[size_t(row) * size_t(E) + size_t(i)];
    \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    \\  const float s = (x < 0.0f) ? y : (1.0f - y);
    \\#ifdef SUSHI_METALLIB
    \\  const float b = sushi_fc_ld(bias, i, TB_DT);
    \\#else
    \\  const float b = static_cast<float>(bias[i]);
    \\#endif
    \\  const float biased = s + b;
    \\  // Match `model.py:2027`: `weights = top_scores - router_bias[expert_ids]`.
    \\  sc[i] = biased - b;
    \\  const uint hi = sushi_float_key_nan_high(-biased);
    \\  key = (ulong(hi) << 32) | ulong(i);
    \\}
    \\if (FAST) {
    \\
;

const fast_body =
    \\key = step5_sg_sort32(key, lane);
    \\if (lane < 16u) cand[(i >> 5) * 16u + lane] = key;
    \\
++ bar ++
    \\if ((i >> 5) < 4u) {
    \\  ulong best = step5_sg_best16_of4(cand + (i >> 5) * 64u, lane);
    \\  if (lane < 16u) cand2[(i >> 5) * 16u + lane] = best;
    \\}
    \\
++ bar ++
    \\if ((i >> 5) == 0u) {
    \\  const uint e = uint(step5_sg_best16_of4(cand2, lane));
    \\  float t = 0.0f;
    \\  for (int r = 0; r < K; ++r) t = t + sc[metal::simd_shuffle(e, ushort(r))];
    \\  const float denom = NORM ? (t + 1e-20f) : 1.0f;
    \\  if (lane < uint(K)) {
    \\    const size_t out_i = size_t(row) * size_t(K) + size_t(lane);
    \\    picks[out_i] = e;
    \\    weights[out_i] = (sc[e] / denom) * as_type<float>(SCALE);
    \\    if (MAP) slots[out_i] = static_cast<uint>(map[e]);
    \\  }
    \\}
    \\
;

const full_sort =
    \\} else {
    \\for (uint k = 2u; k <= uint(N); k <<= 1) {
    \\  for (uint j = k >> 1; j > 0u; j >>= 1) {
    \\    ulong other;
    \\    if (j < 32u) {
    \\      other = step5_sg_xor(key, ushort(j));
    \\    } else {
    \\      keys[i] = key;
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      other = keys[i ^ j];
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    }
    \\    const bool low = (i & j) == 0u;
    \\    const bool up = (i & k) == 0u;
    \\    key = (low == up) ? metal::min(key, other) : metal::max(key, other);
    \\  }
    \\}
    \\if (i < uint(K)) picked_id[i] = uint(key);
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (i == 0u) {
    \\  float t = 0.0f;
    \\  for (int r = 0; r < K; ++r) t = t + sc[picked_id[r]];
    \\  total[0] = NORM ? (t + 1e-20f) : 1.0f;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (i < uint(K)) {
    \\  const uint e = picked_id[i];
    \\  const size_t out_i = size_t(row) * size_t(K) + size_t(i);
    \\  picks[out_i] = e;
    \\  weights[out_i] = (sc[e] / total[0]) * as_type<float>(SCALE);
    \\  if (MAP) slots[out_i] = static_cast<uint>(map[e]);
    \\}
    \\}
;

pub const source: [:0]const u8 = head ++ fast_body ++ full_sort;

var kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getKernel() !mlx.mlx_fast_metal_kernel {
    if (kernel) |k| return k;
    const ins = [_][*:0]const u8{ "logits", "bias", "map" };
    const outs = [_][*:0]const u8{ "picks", "weights", "slots" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("sushi_step5_route", iv, ov, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kernel = k;
    return k;
}

pub fn fastPath(e: c_int, k: c_int) bool {
    return e > 256 and e <= 512 and k <= 16;
}

pub fn applies(s: mlx.mlx_stream, logits: Arr, bias: Arr, k: c_int) bool {
    const sh = mlx.getShape(logits);
    const bd = mlx.mlx_array_dtype(bias);
    return mlx.streamIsGpu(s) and sh.len == 2 and sh[0] >= 1 and mlx.mlx_array_dtype(logits) == .float32 and
        k >= 1 and k <= max_k and k <= sh[1] and sh[1] <= max_experts and
        mlx.mlx_array_size(bias) == @as(usize, @intCast(sh[1])) and (bd == .float32 or bd == .bfloat16);
}

const Key = struct { engine: bool, t: c_int, e: c_int, k: c_int, map: bool, fast: bool, norm: bool, scale: c_int };
var cfgs: Kcfg.Cache(Key) = .{};

fn build(key: Key) !Kcfg.Config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for ([_]mlx.mlx_dtype{ .uint32, .float32, .uint32 }) |dt| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ key.t, key.k }, 2, dt));
    }
    const tg: c_int = @intCast(@max(32, std.math.ceilPowerOfTwoAssert(u32, @intCast(key.e))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, key.t, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", key.e));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", tg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", key.k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "MAP", key.map));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "FAST", key.fast));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "NORM", key.norm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SCALE", key.scale));
    return cfg;
}

pub const Picked = struct {
    picks: Arr,
    weights: Arr,
    slots: ?Arr,

    pub fn deinit(self: Picked) void {
        _ = mlx.mlx_array_free(self.picks);
        _ = mlx.mlx_array_free(self.weights);
        if (self.slots) |sl| _ = mlx.mlx_array_free(sl);
    }
};

/// Selects top-`k` experts per row of `logits [T, E]` F32 with selection-only `bias [E]`.
pub fn pick(s: mlx.mlx_stream, logits: Arr, bias: Arr, k: c_int, renormalize: bool, scale: f32, map: ?Arr) !Picked {
    const sh = mlx.getShape(logits);
    const t = sh[0];
    const e = sh[1];
    if (t < 1 or e < 1 or e > max_experts or k < 1 or k > max_k or k > e) return error.Step5RouteBounds;
    const fast = fastPath(e, k);
    const kern = try getKernel();
    const cfg = try cfgs.get(.{
        .engine = mlx.engine.enabled,
        .t = t,
        .e = e,
        .k = k,
        .map = map != null,
        .fast = fast,
        .norm = renormalize,
        .scale = Kcfg.bits(scale),
    }, build);
    const ins = [_]Arr{ logits, bias, map orelse bias };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out: [3]Arr = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (out) |x| {
        _ = mlx.mlx_array_free(x);
    };
    for (&out, 0..) |*o, idx| try mlx.check(mlx.mlx_vector_array_get(o, ov, idx));
    if (map == null) _ = mlx.mlx_array_free(out[2]);
    return .{ .picks = out[0], .weights = out[1], .slots = if (map != null) out[2] else null };
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "step5 route: release 352 experts top-8 (fast path) and tiny 8 experts top-2 match reference exactly" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    const cases = [_]struct { e: c_int, k: c_int, t: c_int }{
        .{ .e = 352, .k = 8, .t = 4 },
        .{ .e = 8, .k = 2, .t = 5 },
    };
    for (cases, 0..) |c, ci| {
        const eu: usize = @intCast(c.e);
        const ku: usize = @intCast(c.k);
        const tu: usize = @intCast(c.t);
        const lg = try testing.allocator.alloc(f32, tu * eu);
        defer testing.allocator.free(lg);
        const bs = try testing.allocator.alloc(f32, eu);
        defer testing.allocator.free(bs);
        var prng = std.Random.DefaultPrng.init(ci + 100);
        for (lg) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 2.0);
        for (bs) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.25);

        const logits = try mlx.newData(lg.ptr, &.{ c.t, c.e }, .float32);
        defer _ = mlx.mlx_array_free(logits);
        const bias = try mlx.newData(bs.ptr, &.{c.e}, .float32);
        defer _ = mlx.mlx_array_free(bias);

        const got = try pick(s, logits, bias, c.k, true, 3.0, null);
        defer got.deinit();
        try mlx.check(mlx.mlx_array_eval(got.picks));
        try mlx.check(mlx.mlx_array_eval(got.weights));
        const got_ids = (mlx.mlx_array_data_uint32(got.picks) orelse return error.HostRead)[0 .. tu * ku];
        const got_w = (mlx.mlx_array_data_float32(got.weights) orelse return error.HostRead)[0 .. tu * ku];

        const Pair = struct { score: f32, weight: f32, idx: u32 };
        const pairs = try testing.allocator.alloc(Pair, eu);
        defer testing.allocator.free(pairs);
        for (0..tu) |r| {
            for (0..eu) |i| {
                const x = lg[r * eu + i];
                const sig: f32 = 1.0 / (1.0 + @exp(-x));
                const b = bs[i];
                const biased = sig + b;
                pairs[i] = .{ .score = biased, .weight = biased - b, .idx = @intCast(i) };
            }
            std.mem.sort(Pair, pairs, {}, struct {
                fn lt(_: void, a: Pair, b: Pair) bool {
                    return a.score > b.score or (a.score == b.score and a.idx < b.idx);
                }
            }.lt);
            var sum: f32 = 0;
            for (0..ku) |j| sum += pairs[j].weight;
            for (0..ku) |j| {
                try testing.expectEqual(pairs[j].idx, got_ids[r * ku + j]);
                const want_w = (pairs[j].weight / (sum + 1e-20)) * 3.0;
                try testing.expectApproxEqAbs(want_w, got_w[r * ku + j], 1e-5);
            }
        }
    }
}
