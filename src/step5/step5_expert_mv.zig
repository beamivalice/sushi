//! Step-5-Preview BF16 multi-vector expert GEMV and slot-order top-k gather kernels.
//!
//! Reads `[E, N, K]` BF16 expert weight slabs directly (zero f32 widening cast), sharing each
//! loaded weight tile across up to `NV = 4` tokens routed to the same expert:
//! - `product` (`sushi_step5_expert_mv`): generic BF16 expert bank × planned picks (`down_proj`, etc.).
//! - `gateUpSwiglu` (`sushi_step5_expert_gate_up_mv`): fused `gate_proj` + `up_proj` + BF16 barrier
//!   + post-SiLU `clamped_swiglu(limit)` in one launch, reading each input token row once.
//! - `topkGather` (`sushi_step5_topk_gather`): exact slot-order (`0..TOP_K-1`) FP32 weighted
//!   accumulation -> BF16, matching `Step5MoE.forward` (`inference/model.py:2070-2077`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const Kcfg = @import("step5_norm.zig").Kcfg;
const Arr = api.Arr;

/// Output rows covered per threadgroup: 4 simdgroups × 4 rows per simdgroup.
pub const tile_rows: c_int = 16;
/// Maximum input vectors served per loaded matrix tile.
pub const vectors: usize = 4;

// ── Generic BF16 multi-vector expert GEMV (`sushi_step5_expert_mv`) ──────────────────────────────

pub const mv_source: [:0]const u8 =
    \\constexpr int TM = 4;
    \\constexpr int TN = 4;
    \\constexpr int BLOCK = 32 * TN;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint g = threadgroup_position_in_grid.x;
    \\const uint row0 = (threadgroup_position_in_grid.y * 4u + sg) * uint(TM);
    \\if (row0 >= uint(NDIM)) return;
    \\const uint expert = groups[g * 3u];
    \\const uint start = groups[g * 3u + 1u];
    \\const uint count = groups[g * 3u + 2u];
    \\if (count == 0u) return;
    \\const device bfloat16_t* mat = bank + ((size_t)expert * (size_t)NDIM + (size_t)row0) * (size_t)KDIM;
    \\int r_off[TM];
    \\#pragma clang loop unroll(full)
    \\for (int tm = 0; tm < TM; ++tm) r_off[tm] = (int(row0) + tm < NDIM) ? (tm * KDIM) : 0;
    \\#ifdef SUSHI_METALLIB
    \\size_t vec_off[NV];
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < NV; ++v) {
    \\  const uint pick = start + (uint(v) < count ? uint(v) : 0u);
    \\  vec_off[v] = (size_t)picks[pick * 2u] * (size_t)KDIM;
    \\}
    \\#else
    \\const device T* vec[NV];
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < NV; ++v) {
    \\  const uint pick = start + (uint(v) < count ? uint(v) : 0u);
    \\  vec[v] = rows + (size_t)picks[pick * 2u] * (size_t)KDIM;
    \\}
    \\#endif
    \\float result[NV][TM];
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < NV; ++v)
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) result[v][tm] = 0.0f;
    \\const int n_iter = KDIM / BLOCK;
    \\int bn = int(lane) * TN;
    \\for (int i = 0; i < n_iter; ++i) {
    \\  float inter[TM][TN];
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm)
    \\    #pragma clang loop unroll(full)
    \\    for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = static_cast<float>(mat[r_off[tm] + bn + tn]);
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < NV; ++v) {
    \\    float coeff[TN];
    \\    #pragma clang loop unroll(full)
    \\#ifdef SUSHI_METALLIB
    \\    for (int tn = 0; tn < TN; ++tn) coeff[tn] = sushi_fc_ld(rows, vec_off[v] + size_t(bn + tn), T_DT);
    \\#else
    \\    for (int tn = 0; tn < TN; ++tn) coeff[tn] = static_cast<float>(vec[v][bn + tn]);
    \\#endif
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm)
    \\      #pragma clang loop unroll(full)
    \\      for (int tn = 0; tn < TN; ++tn) result[v][tm] += inter[tm][tn] * coeff[tn];
    \\  }
    \\  bn += BLOCK;
    \\}
    \\if (KDIM - n_iter * BLOCK > 0) {
    \\  float inter[TM][TN];
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm)
    \\    #pragma clang loop unroll(full)
    \\    for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = (bn + tn < KDIM) ? static_cast<float>(mat[r_off[tm] + bn + tn]) : 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < NV; ++v) {
    \\    float coeff[TN];
    \\    #pragma clang loop unroll(full)
    \\#ifdef SUSHI_METALLIB
    \\    for (int tn = 0; tn < TN; ++tn) coeff[tn] = (bn + tn < KDIM) ? sushi_fc_ld(rows, vec_off[v] + size_t(bn + tn), T_DT) : 0.0f;
    \\#else
    \\    for (int tn = 0; tn < TN; ++tn) coeff[tn] = (bn + tn < KDIM) ? static_cast<float>(vec[v][bn + tn]) : 0.0f;
    \\#endif
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm)
    \\      #pragma clang loop unroll(full)
    \\      for (int tn = 0; tn < TN; ++tn) result[v][tm] += inter[tm][tn] * coeff[tn];
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < NV; ++v)
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) {
    \\    #pragma clang loop unroll(full)
    \\    for (ushort sn = 16; sn >= 1; sn >>= 1) result[v][tm] += metal::simd_shuffle_down(result[v][tm], sn);
    \\  }
    \\if (lane == 0u) {
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < NV; ++v) if (uint(v) < count) {
    \\#ifdef SUSHI_METALLIB
    \\    const size_t o_off = (size_t)picks[(start + uint(v)) * 2u + 1u] * (size_t)NDIM + (size_t)row0;
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      if (int(row0) + tm < NDIM) sushi_fc_st(out, o_off + size_t(tm), result[v][tm], OT_DT);
    \\    }
    \\#else
    \\    device OT* o = out + (size_t)picks[(start + uint(v)) * 2u + 1u] * (size_t)NDIM + (size_t)row0;
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      if (int(row0) + tm < NDIM) o[tm] = static_cast<OT>(result[v][tm]);
    \\    }
    \\#endif
    \\  }
    \\}
;

var mv_kernel: ?api.Kernel = null;

fn getMvKernel() !api.Kernel {
    if (mv_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_expert_mv", &.{ "bank", "rows", "groups", "picks" }, &.{"out"}, mv_source, "", true, false);
    mv_kernel = k;
    return k;
}

// ── Fused Gate + Up + Clamped SwiGLU (`sushi_step5_expert_gate_up_mv`) ───────────────────────────

pub const gate_up_source: [:0]const u8 =
    \\constexpr int TM = 4;
    \\constexpr int TN = 4;
    \\constexpr int BLOCK = 32 * TN;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint g = threadgroup_position_in_grid.x;
    \\const uint row0 = (threadgroup_position_in_grid.y * 4u + sg) * uint(TM);
    \\if (row0 >= uint(NDIM)) return;
    \\const uint expert = groups[g * 3u];
    \\const uint start = groups[g * 3u + 1u];
    \\const uint count = groups[g * 3u + 2u];
    \\if (count == 0u) return;
    \\const size_t mat_off = ((size_t)expert * (size_t)NDIM + (size_t)row0) * (size_t)KDIM;
    \\const device bfloat16_t* gmat = gate_bank + mat_off;
    \\const device bfloat16_t* umat = up_bank + mat_off;
    \\int r_off[TM];
    \\#pragma clang loop unroll(full)
    \\for (int tm = 0; tm < TM; ++tm) r_off[tm] = (int(row0) + tm < NDIM) ? (tm * KDIM) : 0;
    \\#ifdef SUSHI_METALLIB
    \\size_t vec_off[NV];
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < NV; ++v) {
    \\  const uint pick = start + (uint(v) < count ? uint(v) : 0u);
    \\  vec_off[v] = (size_t)picks[pick * 2u] * (size_t)KDIM;
    \\}
    \\#else
    \\const device T* vec[NV];
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < NV; ++v) {
    \\  const uint pick = start + (uint(v) < count ? uint(v) : 0u);
    \\  vec[v] = rows + (size_t)picks[pick * 2u] * (size_t)KDIM;
    \\}
    \\#endif
    \\float g_res[NV][TM];
    \\float u_res[NV][TM];
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < NV; ++v)
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) { g_res[v][tm] = 0.0f; u_res[v][tm] = 0.0f; }
    \\const int n_iter = KDIM / BLOCK;
    \\int bn = int(lane) * TN;
    \\for (int i = 0; i < n_iter; ++i) {
    \\  float coeff[NV][TN];
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < NV; ++v)
    \\    #pragma clang loop unroll(full)
    \\#ifdef SUSHI_METALLIB
    \\    for (int tn = 0; tn < TN; ++tn) coeff[v][tn] = sushi_fc_ld(rows, vec_off[v] + size_t(bn + tn), T_DT);
    \\#else
    \\    for (int tn = 0; tn < TN; ++tn) coeff[v][tn] = static_cast<float>(vec[v][bn + tn]);
    \\#endif
    \\  {
    \\    float inter[TM][TN];
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm)
    \\      #pragma clang loop unroll(full)
    \\      for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = static_cast<float>(gmat[r_off[tm] + bn + tn]);
    \\    #pragma clang loop unroll(full)
    \\    for (int v = 0; v < NV; ++v)
    \\      #pragma clang loop unroll(full)
    \\      for (int tm = 0; tm < TM; ++tm)
    \\        #pragma clang loop unroll(full)
    \\        for (int tn = 0; tn < TN; ++tn) g_res[v][tm] += inter[tm][tn] * coeff[v][tn];
    \\  }
    \\  {
    \\    float inter[TM][TN];
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm)
    \\      #pragma clang loop unroll(full)
    \\      for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = static_cast<float>(umat[r_off[tm] + bn + tn]);
    \\    #pragma clang loop unroll(full)
    \\    for (int v = 0; v < NV; ++v)
    \\      #pragma clang loop unroll(full)
    \\      for (int tm = 0; tm < TM; ++tm)
    \\        #pragma clang loop unroll(full)
    \\        for (int tn = 0; tn < TN; ++tn) u_res[v][tm] += inter[tm][tn] * coeff[v][tn];
    \\  }
    \\  bn += BLOCK;
    \\}
    \\if (KDIM - n_iter * BLOCK > 0) {
    \\  float coeff[NV][TN];
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < NV; ++v)
    \\    #pragma clang loop unroll(full)
    \\#ifdef SUSHI_METALLIB
    \\    for (int tn = 0; tn < TN; ++tn) coeff[v][tn] = (bn + tn < KDIM) ? sushi_fc_ld(rows, vec_off[v] + size_t(bn + tn), T_DT) : 0.0f;
    \\#else
    \\    for (int tn = 0; tn < TN; ++tn) coeff[v][tn] = (bn + tn < KDIM) ? static_cast<float>(vec[v][bn + tn]) : 0.0f;
    \\#endif
    \\  {
    \\    float inter[TM][TN];
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm)
    \\      #pragma clang loop unroll(full)
    \\      for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = (bn + tn < KDIM) ? static_cast<float>(gmat[r_off[tm] + bn + tn]) : 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int v = 0; v < NV; ++v)
    \\      #pragma clang loop unroll(full)
    \\      for (int tm = 0; tm < TM; ++tm)
    \\        #pragma clang loop unroll(full)
    \\        for (int tn = 0; tn < TN; ++tn) g_res[v][tm] += inter[tm][tn] * coeff[v][tn];
    \\  }
    \\  {
    \\    float inter[TM][TN];
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm)
    \\      #pragma clang loop unroll(full)
    \\      for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = (bn + tn < KDIM) ? static_cast<float>(umat[r_off[tm] + bn + tn]) : 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int v = 0; v < NV; ++v)
    \\      #pragma clang loop unroll(full)
    \\      for (int tm = 0; tm < TM; ++tm)
    \\        #pragma clang loop unroll(full)
    \\        for (int tn = 0; tn < TN; ++tn) u_res[v][tm] += inter[tm][tn] * coeff[v][tn];
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < NV; ++v)
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; ++tm) {
    \\    #pragma clang loop unroll(full)
    \\    for (ushort sn = 16; sn >= 1; sn >>= 1) {
    \\      g_res[v][tm] += metal::simd_shuffle_down(g_res[v][tm], sn);
    \\      u_res[v][tm] += metal::simd_shuffle_down(u_res[v][tm], sn);
    \\    }
    \\  }
    \\const float lim = as_type<float>(LIMIT_BITS);
    \\if (lane == 0u) {
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < NV; ++v) if (uint(v) < count) {
    \\    device bfloat16_t* o = out + (size_t)picks[(start + uint(v)) * 2u + 1u] * (size_t)NDIM + (size_t)row0;
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; ++tm) {
    \\      if (int(row0) + tm < NDIM) {
    \\        // Exact BF16 intermediate barrier matching PyTorch Step5MoE gate_proj/up_proj -> clamped_swiglu.
    \\        const float gf = static_cast<float>(static_cast<bfloat16_t>(g_res[v][tm]));
    \\        const float uf = static_cast<float>(static_cast<bfloat16_t>(u_res[v][tm]));
    \\        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(gf)));
    \\        const float sig = (gf < 0.0f) ? y : (1.0f - y);
    \\        float s = gf * sig;
    \\        float u = uf;
    \\        if (lim > 0.0f) {
    \\          s = metal::min(s, lim);
    \\          u = metal::clamp(u, -lim, lim);
    \\        }
    \\        o[tm] = static_cast<bfloat16_t>(s * u);
    \\      }
    \\    }
    \\  }
    \\}
;

var gate_up_kernel: ?api.Kernel = null;

fn getGateUpKernel() !api.Kernel {
    if (gate_up_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_expert_gate_up_mv", &.{ "gate_bank", "up_bank", "rows", "groups", "picks" }, &.{"out"}, gate_up_source, "", true, false);
    gate_up_kernel = k;
    return k;
}

// ── Slot-order weighted top-k gather (`sushi_step5_topk_gather`) ─────────────────────────────────

pub const gather_source: [:0]const u8 =
    \\const uint col = thread_position_in_grid.x;
    \\const uint row = thread_position_in_grid.y;
    \\if (col >= uint(H)) return;
    \\float acc = 0.0f;
    \\const size_t base_off = (size_t)row * (size_t)TOP_K * (size_t)H + (size_t)col;
    \\const size_t w_off = (size_t)row * (size_t)TOP_K;
    \\for (int s = 0; s < TOP_K; ++s) {
    \\#ifdef SUSHI_METALLIB
    \\acc += sushi_fc_ld(slot_out, base_off + (size_t)s * (size_t)H, T_DT) * weights[w_off + (size_t)s];
    \\#else
    \\acc += static_cast<float>(slot_out[base_off + (size_t)s * (size_t)H]) * weights[w_off + (size_t)s];
    \\#endif
    \\}
    \\#ifdef SUSHI_METALLIB
    \\sushi_fc_st(out, (size_t)row * (size_t)H + (size_t)col, acc, OT_DT);
    \\#else
    \\out[(size_t)row * (size_t)H + (size_t)col] = static_cast<OT>(acc);
    \\#endif
;

var gather_kernel: ?api.Kernel = null;

fn getGatherKernel() !api.Kernel {
    if (gather_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_topk_gather", &.{ "slot_out", "weights" }, &.{"out"}, gather_source, "", true, false);
    gather_kernel = k;
    return k;
}

// ── Planning helpers ─────────────────────────────────────────────────────────────────────────────

/// Grouped expert picks: each group covers up to `vectors` picks of one expert, and `picks` stores
/// `[src_row, dst_row]` pairs for each ordered pick.
pub const Plan = struct {
    groups: Arr,
    picks: Arr,
    n_groups: usize,

    pub fn deinit(self: Plan) void {
        api.free(self.groups);
        api.free(self.picks);
    }
};

/// Paired up/down plans for one MoE layer forward over `T` tokens × `top_k` picks.
/// `up_picks` maps `(token_row -> expert_sorted_idx)` and `down_picks` maps `(expert_sorted_idx -> flat_slot_idx)`.
pub const MoePlan = struct {
    groups: Arr,
    up_picks: Arr,
    down_picks: Arr,
    n_groups: usize,
    /// Host array of `[P]` expert IDs in `expert_sorted_idx` order (matching `act` rows for calibration taps).
    experts_sorted: []u32,
    gpa: std.mem.Allocator,

    pub fn deinit(self: MoePlan) void {
        api.free(self.groups);
        api.free(self.up_picks);
        api.free(self.down_picks);
        self.gpa.free(self.experts_sorted);
    }

    pub fn upPlan(self: *const MoePlan) Plan {
        return .{ .groups = self.groups, .picks = self.up_picks, .n_groups = self.n_groups };
    }

    pub fn downPlan(self: *const MoePlan) Plan {
        return .{ .groups = self.groups, .picks = self.down_picks, .n_groups = self.n_groups };
    }
};

/// Plans picks `order` (indices into `bank_rows`, equal bank rows adjacent): the `j`-th ordered pick
/// reads operand row `operand[j]` and writes output row `dest[j]`.
pub fn plan(
    gpa: std.mem.Allocator,
    bank_rows: []const u32,
    order: []const u32,
    operand: []const u32,
    dest: []const u32,
) !Plan {
    std.debug.assert(order.len == operand.len and order.len == dest.len);
    var groups: std.ArrayList(u32) = .empty;
    defer groups.deinit(gpa);
    var at: usize = 0;
    while (at < order.len) {
        const e = bank_rows[order[at]];
        var n: usize = 1;
        while (n < vectors and at + n < order.len and bank_rows[order[at + n]] == e) n += 1;
        try groups.appendSlice(gpa, &.{ e, @intCast(at), @intCast(n) });
        at += n;
    }
    const pairs = try gpa.alloc(u32, @max(2 * order.len, 2));
    defer gpa.free(pairs);
    if (order.len == 0) {
        pairs[0] = 0;
        pairs[1] = 0;
    } else {
        for (0..order.len) |i| {
            pairs[2 * i] = operand[i];
            pairs[2 * i + 1] = dest[i];
        }
    }
    const n_groups = @import("../tensor/plan/plan_api.zig").bound(groups.items.len / 3, order.len);
    const pad_groups = @max(n_groups, 1);
    if (3 * pad_groups > groups.items.len) {
        try groups.appendNTimes(gpa, 0, 3 * pad_groups - groups.items.len);
    }
    const g_arr = try api.newData(groups.items.ptr, &.{@intCast(groups.items.len)}, .uint32);
    errdefer api.free(g_arr);
    const p_arr = try api.newData(pairs.ptr, &.{@intCast(pairs.len)}, .uint32);
    return .{ .groups = g_arr, .picks = p_arr, .n_groups = n_groups };
}

/// Plans both gate/up and down projections for flat router picks `ids[0 .. t * top_k]`.
pub fn planMoe(gpa: std.mem.Allocator, ids: []const u32, t: usize, top_k: usize) !MoePlan {
    const p_len = t * top_k;
    std.debug.assert(ids.len == p_len);
    const order = try gpa.alloc(u32, p_len);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, order, ids, struct {
        fn less(bank_rows: []const u32, a: u32, b: u32) bool {
            return bank_rows[a] < bank_rows[b] or (bank_rows[a] == bank_rows[b] and a < b);
        }
    }.less);

    var groups: std.ArrayList(u32) = .empty;
    defer groups.deinit(gpa);
    var at: usize = 0;
    while (at < p_len) {
        const e = ids[order[at]];
        var n: usize = 1;
        while (n < vectors and at + n < p_len and ids[order[at + n]] == e) n += 1;
        try groups.appendSlice(gpa, &.{ e, @intCast(at), @intCast(n) });
        at += n;
    }

    const up_pairs = try gpa.alloc(u32, @max(2 * p_len, 2));
    defer gpa.free(up_pairs);
    const down_pairs = try gpa.alloc(u32, @max(2 * p_len, 2));
    defer gpa.free(down_pairs);
    const experts_sorted = try gpa.alloc(u32, p_len);
    errdefer gpa.free(experts_sorted);

    if (p_len == 0) {
        up_pairs[0] = 0;
        up_pairs[1] = 0;
        down_pairs[0] = 0;
        down_pairs[1] = 0;
    } else {
        for (order, 0..) |flat_slot, j| {
            const row = flat_slot / @as(u32, @intCast(top_k));
            up_pairs[2 * j] = row;
            up_pairs[2 * j + 1] = @intCast(j);
            down_pairs[2 * j] = @intCast(j);
            down_pairs[2 * j + 1] = flat_slot;
            experts_sorted[j] = ids[flat_slot];
        }
    }

    const n_groups = @import("../tensor/plan/plan_api.zig").bound(groups.items.len / 3, p_len);
    const pad_groups = @max(n_groups, 1);
    if (3 * pad_groups > groups.items.len) {
        try groups.appendNTimes(gpa, 0, 3 * pad_groups - groups.items.len);
    }
    const g_arr = try api.newData(groups.items.ptr, &.{@intCast(groups.items.len)}, .uint32);
    errdefer api.free(g_arr);
    const u_arr = try api.newData(up_pairs.ptr, &.{@intCast(up_pairs.len)}, .uint32);
    errdefer api.free(u_arr);
    const d_arr = try api.newData(down_pairs.ptr, &.{@intCast(down_pairs.len)}, .uint32);
    return .{
        .groups = g_arr,
        .up_picks = u_arr,
        .down_picks = d_arr,
        .n_groups = n_groups,
        .experts_sorted = experts_sorted,
        .gpa = gpa,
    };
}

// ── Launchers ────────────────────────────────────────────────────────────────────────────────────

/// `out[dest j] = bank[e_j] @ rows[operand j]` for every planned pick.
/// `bank`: `[E, N, K]` BF16, `rows`: `[R, K]` BF16/F32, `out`: `[out_rows, N]` `out_dt`.
pub fn product(_: api.Stream, bank: Arr, rows: Arr, p: Plan, out_rows: c_int, out_dt: api.Dtype) !Arr {
    const bs = api.getShape(bank);
    const dtype = api.dtype(rows);
    if (bs.len != 3 or api.dtype(bank) != .bfloat16) return error.Step5ExpertMvOperand;
    if ((dtype != .bfloat16 and dtype != .float32) or (out_dt != .bfloat16 and out_dt != .float32)) return error.Step5ExpertMvOperand;
    const n = bs[1];
    const k = bs[2];
    if (api.getShape(rows)[1] != k) return error.Step5ExpertMvOperand;
    const y_tiles = @divFloor(n + tile_rows - 1, tile_rows);
    var cfg: api.KernelConfig = .{};
    try cfg.addOutput(&.{ out_rows, n }, out_dt);
    cfg.grid = .{ 32 * @as(c_int, @intCast(@max(p.n_groups, 1))), 4 * y_tiles, 1 };
    cfg.group = .{ 32, 4, 1 };
    try cfg.addTemplate("T", .{ .dtype = dtype });
    try cfg.addTemplate("OT", .{ .dtype = out_dt });
    try cfg.addTemplate("NV", .{ .int = @as(c_int, vectors) });
    try cfg.addTemplate("NDIM", .{ .int = n });
    try cfg.addTemplate("KDIM", .{ .int = k });
    return api.launch1(try getMvKernel(), &.{ bank, rows, p.groups, p.picks }, &cfg);
}

/// Fused `clamped_swiglu(bf16(gate_bank[e] @ x), bf16(up_bank[e] @ x), limit)` -> `[out_rows, I]` BF16.
pub fn gateUpSwiglu(
    _: api.Stream,
    gate_bank: Arr,
    up_bank: Arr,
    rows: Arr,
    p: Plan,
    out_rows: c_int,
    limit: f32,
) !Arr {
    const gs = api.getShape(gate_bank);
    const us = api.getShape(up_bank);
    const dtype = api.dtype(rows);
    if (gs.len != 3 or us.len != 3) return error.Step5ExpertMvOperand;
    if (api.dtype(gate_bank) != .bfloat16 or api.dtype(up_bank) != .bfloat16) return error.Step5ExpertMvOperand;
    if (dtype != .bfloat16 and dtype != .float32) return error.Step5ExpertMvOperand;
    if (gs[0] != us[0] or gs[1] != us[1] or gs[2] != us[2]) return error.Step5ExpertMvOperand;
    const n = gs[1];
    const k = gs[2];
    if (api.getShape(rows)[1] != k) return error.Step5ExpertMvOperand;
    const y_tiles = @divFloor(n + tile_rows - 1, tile_rows);
    var cfg: api.KernelConfig = .{};
    try cfg.addOutput(&.{ out_rows, n }, .bfloat16);
    cfg.grid = .{ 32 * @as(c_int, @intCast(@max(p.n_groups, 1))), 4 * y_tiles, 1 };
    cfg.group = .{ 32, 4, 1 };
    try cfg.addTemplate("T", .{ .dtype = dtype });
    try cfg.addTemplate("NV", .{ .int = @as(c_int, vectors) });
    try cfg.addTemplate("NDIM", .{ .int = n });
    try cfg.addTemplate("KDIM", .{ .int = k });
    try cfg.addTemplate("LIMIT_BITS", .{ .int = Kcfg.bits(limit) });
    return api.launch1(try getGateUpKernel(), &.{ gate_bank, up_bank, rows, p.groups, p.picks }, &cfg);
}

const GatherKey = struct {
    rows: c_int,
    h: c_int,
    top_k: c_int,
    in_dt: api.Dtype,
    out_dt: api.Dtype,
};
var gather_cfgs: Kcfg.Cache(GatherKey) = .{};

fn buildGather(k: GatherKey) !Kcfg.Config {
    const tg: c_int = 256;
    const gx = @divFloor(k.h + tg - 1, tg) * tg;
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.h }, k.out_dt);
    cfg.grid = .{ gx, k.rows, 1 };
    cfg.group = .{ tg, 1, 1 };
    try cfg.addTemplate("T", .{ .dtype = k.in_dt });
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("TOP_K", .{ .int = k.top_k });
    return cfg;
}

/// Slot-order FP32 weighted sum of `slot_out [T * top_k, H]` × `weights [T, top_k]` F32 -> `[T, H]` `out_dt`.
pub fn topkGather(_: api.Stream, slot_out: Arr, weights: Arr, out_dt: api.Dtype) !Arr {
    const ss = api.getShape(slot_out);
    const ws = api.getShape(weights);
    if (ss.len != 2 or ws.len != 2) return error.Step5ExpertMvOperand;
    const rows = ws[0];
    const top_k = ws[1];
    const h = ss[1];
    if (ss[0] != rows * top_k or api.dtype(weights) != .float32) return error.Step5ExpertMvOperand;
    const in_dt = api.dtype(slot_out);
    if ((in_dt != .bfloat16 and in_dt != .float32) or (out_dt != .bfloat16 and out_dt != .float32)) return error.Step5ExpertMvOperand;
    const cfg = try gather_cfgs.get(.{ .rows = rows, .h = h, .top_k = top_k, .in_dt = in_dt, .out_dt = out_dt }, buildGather);
    return api.launch1(try getGatherKernel(), &.{ slot_out, weights }, cfg);
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn bf16RoundHost(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% 0x7FFF +% lsb) & 0xFFFF_0000);
}

test "step5 expert_mv: gateUpSwiglu, product, and slot-order topkGather match f64 truth for decode and NV=4 batches" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const e_num: usize = 6;
    const h: usize = 160; // exercises both 128-wide main loop AND 32-element tail!
    const inter: usize = 96;
    const top_k: usize = 2;
    const limit: f32 = 7.0;

    var prng = std.Random.DefaultPrng.init(4242);
    const rnd = prng.random();

    const gate_h = try testing.allocator.alloc(f32, e_num * inter * h);
    defer testing.allocator.free(gate_h);
    const up_h = try testing.allocator.alloc(f32, e_num * inter * h);
    defer testing.allocator.free(up_h);
    const down_h = try testing.allocator.alloc(f32, e_num * h * inter);
    defer testing.allocator.free(down_h);
    for (gate_h) |*v| v.* = bf16RoundHost(@floatCast(rnd.floatNorm(f64) * 0.25));
    for (up_h) |*v| v.* = bf16RoundHost(@floatCast(rnd.floatNorm(f64) * 0.25));
    for (down_h) |*v| v.* = bf16RoundHost(@floatCast(rnd.floatNorm(f64) * 0.25));

    const gf32 = try api.newData(gate_h.ptr, &.{ e_num, inter, h }, .float32);
    defer api.free(gf32);
    const uf32 = try api.newData(up_h.ptr, &.{ e_num, inter, h }, .float32);
    defer api.free(uf32);
    const df32 = try api.newData(down_h.ptr, &.{ e_num, h, inter }, .float32);
    defer api.free(df32);
    const g_bank = try api.astype(gf32, .bfloat16);
    defer api.free(g_bank);
    const u_bank = try api.astype(uf32, .bfloat16);
    defer api.free(u_bank);
    const d_bank = try api.astype(df32, .bfloat16);
    defer api.free(d_bank);

    // Test both T=1 (decode, tests constant-space small weights/picks!) and T=10 (multi-vector NV=4 groups!).
    for ([_]usize{ 1, 10 }) |t| {
        const p_len = t * top_k;
        const x_h = try testing.allocator.alloc(f32, t * h);
        defer testing.allocator.free(x_h);
        for (x_h) |*v| v.* = bf16RoundHost(@floatCast(rnd.floatNorm(f64) * 1.2));

        const ids = try testing.allocator.alloc(u32, p_len);
        defer testing.allocator.free(ids);
        const w_h = try testing.allocator.alloc(f32, p_len);
        defer testing.allocator.free(w_h);
        for (0..t) |ti| {
            // Force repeated experts across tokens so NV=4 batching is heavily exercised.
            const e0: u32 = @intCast(ti % 2);
            const e1: u32 = @intCast(2 + (ti % 4));
            ids[ti * top_k + 0] = e0;
            ids[ti * top_k + 1] = e1;
            w_h[ti * top_k + 0] = 1.8;
            w_h[ti * top_k + 1] = 1.2;
        }

        const xf32 = try api.newData(x_h.ptr, &.{ @intCast(t), h }, .float32);
        defer api.free(xf32);
        const x_bf = try api.astype(xf32, .bfloat16);
        defer api.free(x_bf);
        const w_arr = try api.newData(w_h.ptr, &.{ @intCast(t), top_k }, .float32);
        defer api.free(w_arr);

        const pl = try planMoe(testing.allocator, ids, t, top_k);
        defer pl.deinit();
        const act = try gateUpSwiglu(s, g_bank, u_bank, x_bf, pl.upPlan(), @intCast(p_len), limit);
        defer api.free(act);
        const slot_out = try product(s, d_bank, act, pl.downPlan(), @intCast(p_len), .bfloat16);
        defer api.free(slot_out);
        const out = try topkGather(s, slot_out, w_arr, .bfloat16);
        defer api.free(out);

        const of32 = try api.astype(out, .float32);
        defer api.free(of32);
        try api.eval(of32);
        const got = (try api.data(f32, of32))[0 .. t * h];

        var worst: f64 = 0.0;
        var peak: f64 = 1e-30;
        var num: f64 = 0.0;
        var den: f64 = 1e-30;
        var act_row: [inter]f32 = undefined;
        for (0..t) |ti| {
            var acc: [h]f32 = @splat(0.0);
            for (0..top_k) |slot| {
                const e = ids[ti * top_k + slot];
                for (0..inter) |ni| {
                    var gd: f64 = 0;
                    var ud: f64 = 0;
                    for (0..h) |ki| {
                        const xv: f64 = x_h[ti * h + ki];
                        gd += @as(f64, gate_h[(e * inter + ni) * h + ki]) * xv;
                        ud += @as(f64, up_h[(e * inter + ni) * h + ki]) * xv;
                    }
                    const gf = bf16RoundHost(@floatCast(gd));
                    const uf = bf16RoundHost(@floatCast(ud));
                    const silu = @min(gf / (1.0 + @exp(-gf)), limit);
                    const bnd = std.math.clamp(uf, -limit, limit);
                    act_row[ni] = bf16RoundHost(silu * bnd);
                }
                const wt = w_h[ti * top_k + slot];
                for (0..h) |ho| {
                    var dd: f64 = 0;
                    for (0..inter) |ni| dd += @as(f64, down_h[(e * h + ho) * inter + ni]) * @as(f64, act_row[ni]);
                    acc[ho] += bf16RoundHost(@floatCast(dd)) * wt;
                }
            }
            for (0..h) |ho| {
                const want: f64 = bf16RoundHost(acc[ho]);
                const diff = @as(f64, got[ti * h + ho]) - want;
                worst = @max(worst, @abs(diff));
                peak = @max(peak, @abs(want));
                num += diff * diff;
                den += want * want;
            }
        }
        try testing.expect(worst / peak < 1e-2);
        try testing.expect(@sqrt(num / den) < 2e-3);
    }
}
