//! The sparse-select kernels Sushi Cooler's archs share: the indexer's relu-weighted scores over cached keys (one
//! thread a key, or a matrix tile for a wide block) and the top-k of each row (one threadgroup a row, or split in
//! chunks and merged; ties to the lower index). Each launch takes a stream and returns an array the caller frees.
const std = @import("std");
const kernel_cells = @import("kernel_cells.zig");
const msl = @import("kernels/msl/sparse.zig");
const mlx = @import("tensor.zig");
const metal_def = @import("metal_def.zig");
const nax_gate = @import("nax_gate.zig");
const log = @import("log.zig");

const A = mlx.mlx_array;
const Def = metal_def.Def;
const OutSpec = metal_def.OutSpec;
const Tmpl = metal_def.Tmpl;
const launch = metal_def.launch;

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn ints(vals: []const i32) !A {
    return mlx.newData(vals.ptr, &.{ci(vals.len)}, .int32);
}

/// The K largest of each row of `x` [L, n] f32 (K <= n), ascending with ties to the lower index: 11+11+10-bit
/// radix select with threadgroup candidate compaction (direct ascending emission when n <= K per
/// proof/dsv41-route/SparseSelectSoundness.lean: full_scan; no-op when K == 0 or n <= 0). A variant defines `n`, `xr`, `ELEM(i)`, and `EMIT(p, i)`.
pub const TOPK_BODY = msl.TOPK_BODY;

pub const TOPK_PRE = msl.TOPK_PRE;

pub const TOPK_SOURCE = msl.TOPK_SOURCE;

/// Chunk g of G of each row: its K picks as row indices, `[L, G * K]`; kk = {K, G}.
pub const TOPK_CHUNK_SOURCE = msl.TOPK_CHUNK_SOURCE;

/// `TOPK_SOURCE` that writes -1 for a pick not under its row's length `lens[l]`.
pub const TOPK_BELOW_SOURCE = msl.TOPK_BELOW_SOURCE;

/// The K largest of each row of `x` among its candidate indices `ids` `[L, C]` (ascending).
pub const TOPK_MERGE_SOURCE = msl.TOPK_MERGE_SOURCE;

pub const TOPK_HEADER = msl.TOPK_HEADER;

/// The indexer's scores `[L, nb]`: sum over heads of weight * relu(q_h . k_n), a weight being its projection times
/// `wsc`, keys read in their cached dtype, -inf past the groups row l's query sees ((p0 + l + 1) / ratio).
/// meta = {p0, ratio}.
pub const IDX_SCORE_FIRST = msl.IDX_SCORE_FIRST;

pub const IDX_SCORE_SECOND = msl.IDX_SCORE_SECOND;

pub const IDX_SCORE_DOT = msl.IDX_SCORE_DOT;

pub const IDX_SCORE_TAIL = msl.IDX_SCORE_TAIL;

pub const IDX_SCORE_LAST = msl.IDX_SCORE_LAST;

pub const IDX_SCORE_SOURCE = msl.IDX_SCORE_SOURCE;

/// `IDX_SCORE_SOURCE` for a wide block: one 256-thread threadgroup scores 8 query rows across two padded
/// `KT / 2` key sub-tiles, reducing heads directly from `thread_elements()` with no reduction barriers.
/// Unseen tiles write -inf without compute; `q` is in keys' dtype and `meta = {p0, ratio, key offset}`.
pub const IDX_TILE_SOURCE =
    \\const int L = q_shape[0], nb = keys_shape[0];
    \\const int l0 = int(threadgroup_position_in_grid.y) * 8;
    \\const int n0 = int(threadgroup_position_in_grid.x) * KT;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int l = l0 + int(sg);
    \\const int l_max = metal::min(l0 + 7, L - 1);
    \\const int max_seen = (meta[0] + l_max + 1) / meta[1] - meta[2];
    \\const int end = metal::min(nb, n0 + KT);
    \\if (n0 >= max_seen) {
    \\  for (int rr = l0; rr <= l_max; ++rr)
    \\    for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\  return;
    \\}
    \\const int seen = l < L ? ((meta[0] + l + 1) / meta[1] - meta[2]) : 0;
    \\#ifdef SUSHI_METALLIB
    \\constexpr int IHD_CAP = 128;
    \\#else
    \\constexpr int IHD_CAP = IHD;
    \\#endif
    \\constexpr int KSTEP = KT / 2;
    \\constexpr int CK = KSTEP / 8;
    \\constexpr int PAD = 4;
    \\const int RT = IH / 8, C4 = IHD / 4, KS = IHD + PAD, CS4 = C4 + 1;
    \\using T4 = metal::vec<T, 4>;
    \\alignas(T4) threadgroup T kt[KSTEP * (IHD_CAP + PAD)];
    \\const ushort qid = lane >> 2;
    \\const int fm = int((qid & 4u) | ((lane >> 1) & 3u));
    \\const int fn = int(((qid & 2u) << 1) | ((lane & 1u) << 1));
    \\const float wsc_v = wsc[0];
    \\float w_reg[8];
    \\if (l < L) {
    \\  const size_t wb = size_t(l) * IH;
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < 8; ++r) {
    \\    if (r >= RT) break;
    \\    w_reg[r] = float(w[wb + size_t(r * 8 + fm)]) * wsc_v;
    \\  }
    \\}
    \\const device T* qr = (l < L) ? (q + size_t(l) * IH * IHD) : nullptr;
    \\const uint total_t4 = uint(KSTEP * C4);
    \\for (int step = 0; step < 2; ++step) {
    \\  const int ns = n0 + step * KSTEP;
    \\  if (ns >= nb) break;
    \\  if (ns >= max_seen) {
    \\    const int send = metal::min(nb, ns + KSTEP);
    \\    for (int rr = l0; rr <= l_max; ++rr)
    \\      for (int n = ns + int(tid); n < send; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\    break;
    \\  }
    \\  for (uint i = tid; i < total_t4; i += 256) {
    \\    const int row = int(i / uint(C4));
    \\    const int col4 = int(i % uint(C4));
    \\    const int n = ns + row;
    \\    ((threadgroup T4*)kt)[row * CS4 + col4] = n < nb ? ((const device T4*)keys)[size_t(n) * C4 + col4] : T4(0);
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (l < L) {
    \\    if (ns >= seen) {
    \\      const int send = metal::min(nb, ns + KSTEP);
    \\      for (int n = ns + int(lane); n < send; n += 32) scores[size_t(l) * nb + n] = -INFINITY;
    \\    } else {
    \\      float s0[CK], s1[CK];
    \\      #pragma clang loop unroll(full)
    \\      for (int c = 0; c < CK; ++c) { s0[c] = 0.0f; s1[c] = 0.0f; }
    \\      #pragma clang loop unroll(full)
    \\      for (int r0 = 0; r0 < 8; r0 += 4) {
    \\        if (r0 >= RT) break;
    \\        metal::simdgroup_matrix<float, 8, 8> acc[4][CK];
    \\        #pragma clang loop unroll(full)
    \\        for (int r = 0; r < 4; ++r) {
    \\          if (r0 + r >= RT) break;
    \\          #pragma clang loop unroll(full)
    \\          for (int c = 0; c < CK; ++c) acc[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\        }
    \\        #pragma clang loop unroll_count(2)
    \\        for (int d = 0; d < IHD; d += 8) {
    \\          metal::simdgroup_matrix<T, 8, 8> a[4], b[CK];
    \\          #pragma clang loop unroll(full)
    \\          for (int r = 0; r < 4; ++r) {
    \\            if (r0 + r >= RT) break;
    \\            metal::simdgroup_load(a[r], qr + (r0 + r) * 8 * IHD + d, IHD);
    \\          }
    \\          #pragma clang loop unroll(full)
    \\          for (int c = 0; c < CK; ++c) {
    \\            metal::simdgroup_load(b[c], kt + c * 8 * KS + d, KS, metal::ulong2(0, 0), true);
    \\          }
    \\          #pragma clang loop unroll(full)
    \\          for (int r = 0; r < 4; ++r) {
    \\            if (r0 + r >= RT) break;
    \\            #pragma clang loop unroll(full)
    \\            for (int c = 0; c < CK; ++c) metal::simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
    \\          }
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (int r = 0; r < 4; ++r) {
    \\          if (r0 + r >= RT) break;
    \\          const float w_head = w_reg[r0 + r];
    \\          #pragma clang loop unroll(full)
    \\          for (int c = 0; c < CK; ++c) {
    \\            const auto e = acc[r][c].thread_elements();
    \\            s0[c] += metal::max(e[0], 0.0f) * w_head;
    \\            s1[c] += metal::max(e[1], 0.0f) * w_head;
    \\          }
    \\        }
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (int c = 0; c < CK; ++c) {
    \\        s0[c] += metal::simd_shuffle_xor(s0[c], ushort(2));
    \\        s0[c] += metal::simd_shuffle_xor(s0[c], ushort(4));
    \\        s0[c] += metal::simd_shuffle_xor(s0[c], ushort(16));
    \\        s1[c] += metal::simd_shuffle_xor(s1[c], ushort(2));
    \\        s1[c] += metal::simd_shuffle_xor(s1[c], ushort(4));
    \\        s1[c] += metal::simd_shuffle_xor(s1[c], ushort(16));
    \\      }
    \\      if (fm == 0) {
    \\        #pragma clang loop unroll(full)
    \\        for (int c = 0; c < CK; ++c) {
    \\          const int n_even = ns + c * 8 + fn;
    \\          if (n_even < nb) scores[size_t(l) * nb + n_even] = n_even < seen ? s0[c] : -INFINITY;
    \\          if (n_even + 1 < nb) scores[size_t(l) * nb + n_even + 1] = (n_even + 1) < seen ? s1[c] : -INFINITY;
    \\        }
    \\      }
    \\    }
    \\  }
    \\  if (step == 0) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
;

var topk_def = Def{ .name = "sushi_topk", .ins = &.{ "x", "kk" }, .outs = &.{"out"}, .source = TOPK_SOURCE, .header = TOPK_HEADER };
var topk_below_def = Def{ .name = "sushi_topk_below", .ins = &.{ "x", "kk", "lens" }, .outs = &.{"out"}, .source = TOPK_BELOW_SOURCE, .header = TOPK_HEADER };
var topk_chunk_def = Def{ .name = "sushi_topk_chunk", .ins = &.{ "x", "kk" }, .outs = &.{"out"}, .source = TOPK_CHUNK_SOURCE, .header = TOPK_HEADER };
var topk_merge_def = Def{ .name = "sushi_topk_merge", .ins = &.{ "x", "ids", "kk" }, .outs = &.{"out"}, .source = TOPK_MERGE_SOURCE, .header = TOPK_HEADER };
var idx_score_def = Def{ .name = "sushi_index_scores", .ins = &.{ "q", "keys", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_SCORE_SOURCE };
var idx_tile_def = Def{ .name = "sushi_index_tile", .ins = &.{ "q", "keys", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_TILE_SOURCE };

/// `IDX_TILE_SOURCE` on the matrix units (`sushi_nax_mma<16, 32>`) for IH=32, IHD=128, bf16 operands: 8 query rows
/// per threadgroup (1 per simdgroup) share each cooperatively loaded 32-key tile in transposed threadgroup memory,
/// keeping every query head in registers across IT=4 steps (128 keys) and reducing all 32 heads via 3 register
/// shuffles with zero threadgroup scratch and zero reduction barriers.
pub const IDX_TILE_NAX_SOURCE =
    \\using B4 = metal::vec<bfloat, 4>;
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int L = q_shape[0], nb = keys_shape[0];
    \\const int l0 = threadgroup_position_in_grid.y * 8;
    \\const int l = l0 + int(sg);
    \\const int l_max = metal::min(l0 + 7, L - 1);
    \\const int tile0 = threadgroup_position_in_grid.x * (IT * 32);
    \\const int max_seen = (meta[0] + l_max + 1) / meta[1] - meta[2];
    \\if (tile0 >= max_seen) {
    \\  const int end = metal::min(nb, tile0 + IT * 32);
    \\  for (int rr = l0; rr <= l_max; ++rr)
    \\    for (int n = tile0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\  return;
    \\}
    \\const int seen = l < L ? ((meta[0] + l + 1) / meta[1] - meta[2]) : 0;
    \\const short r0 = sushi_nax_r(lane, 0), cb = sushi_nax_c(lane, 0);
    \\bfloat a[4][2][16];
    \\float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    \\if (l < L) {
    \\  const float sc = wsc[0];
    \\  const size_t wb = size_t(l) * 32;
    \\  w0 = float(w[wb + r0]) * sc;
    \\  w1 = float(w[wb + r0 + 8]) * sc;
    \\  w2 = float(w[wb + r0 + 16]) * sc;
    \\  w3 = float(w[wb + r0 + 24]) * sc;
    \\  const device bfloat* qr = q + size_t(l) * 32 * 128;
    \\  #pragma clang loop unroll(full)
    \\  for (int hh = 0; hh < 2; ++hh) {
    \\    const device bfloat* qh0 = qr + (hh * 16 + r0) * 128;
    \\    const device bfloat* qh1 = qr + (hh * 16 + r0 + 8) * 128;
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < 4; ++g) {
    \\      const B4 v0 = *(const device B4*)(qh0 + g * 32 + cb);
    \\      const B4 v1 = *(const device B4*)(qh1 + g * 32 + cb);
    \\      const B4 v2 = *(const device B4*)(qh0 + g * 32 + 16 + cb);
    \\      const B4 v3 = *(const device B4*)(qh1 + g * 32 + 16 + cb);
    \\      a[g][hh][0] = v0[0]; a[g][hh][1] = v0[1]; a[g][hh][2] = v0[2]; a[g][hh][3] = v0[3];
    \\      a[g][hh][4] = v1[0]; a[g][hh][5] = v1[1]; a[g][hh][6] = v1[2]; a[g][hh][7] = v1[3];
    \\      a[g][hh][8] = v2[0]; a[g][hh][9] = v2[1]; a[g][hh][10] = v2[2]; a[g][hh][11] = v2[3];
    \\      a[g][hh][12] = v3[0]; a[g][hh][13] = v3[1]; a[g][hh][14] = v3[2]; a[g][hh][15] = v3[3];
    \\    }
    \\  }
    \\}
    \\// Each 8-channel by 16-key panel is 32 B4s in NAX lane order.
    \\// Rotate the four-key groups across chunks on the staging side.
    \\threadgroup B4 kt[16 * 2 * 32];
    \\const int chunk = int(tid) & 7;
    \\const int k_local = (int(tid) >> 3) ^ (chunk * 4);
    \\const int c_chunk = chunk * 16;
    \\const int panel = chunk * 4 + (k_local >> 4);
    \\const int group_lane = ((k_local >> 2) & 1) | (k_local & 8);
    \\for (int it = 0; it < IT; ++it) {
    \\  const int n0 = tile0 + it * 32;
    \\  if (n0 >= nb) break;
    \\  if (n0 >= max_seen) {
    \\    const int end = metal::min(nb, tile0 + IT * 32);
    \\    for (int rr = l0; rr <= l_max; ++rr)
    \\      for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\    break;
    \\  }
    \\  const int kn = n0 + k_local;
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < 4; ++v) {
    \\    B4 vals = B4(bfloat(0.0f));
    \\    if (kn < nb) vals = *(const device B4*)(keys + size_t(kn) * 128 + c_chunk + v * 4);
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      const int dst = (panel + (v >> 1) * 2) * 32 + (v & 1) * 16 + j * 2 + group_lane;
    \\      ((threadgroup bfloat*)kt)[dst * 4 + (k_local & 3)] = vals[j];
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (l < L) {
    \\    #pragma clang loop unroll(full)
    \\    for (int u = 0; u < 2; ++u) {
    \\      float c0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    \\      float c1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < 4; ++g) {
    \\        bfloat b[16];
    \\        const int base = (g * 8 + u) * 32 + lane;
    \\        const B4 b0 = kt[base];
    \\        const B4 b1 = kt[base + 64];
    \\        const B4 b2 = kt[base + 128];
    \\        const B4 b3 = kt[base + 192];
    \\        b[0] = b0[0]; b[1] = b0[1]; b[2] = b0[2]; b[3] = b0[3];
    \\        b[4] = b1[0]; b[5] = b1[1]; b[6] = b1[2]; b[7] = b1[3];
    \\        b[8] = b2[0]; b[9] = b2[1]; b[10] = b2[2]; b[11] = b2[3];
    \\        b[12] = b3[0]; b[13] = b3[1]; b[14] = b3[2]; b[15] = b3[3];
    \\        sushi_nax_mma<16, 32>(c0, a[g][0], b);
    \\        sushi_nax_mma<16, 32>(c1, a[g][1], b);
    \\      }
    \\      float s[4];
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        float acc = metal::max(c0[j], 0.0f) * w0
    \\                  + metal::max(c0[4 + j], 0.0f) * w1
    \\                  + metal::max(c1[j], 0.0f) * w2
    \\                  + metal::max(c1[4 + j], 0.0f) * w3;
    \\        acc += metal::simd_shuffle_xor(acc, ushort(2));
    \\        acc += metal::simd_shuffle_xor(acc, ushort(4));
    \\        acc += metal::simd_shuffle_xor(acc, ushort(16));
    \\        s[j] = acc;
    \\      }
    \\      if (r0 == 0) {
    \\        #pragma clang loop unroll(full)
    \\        for (int j = 0; j < 4; ++j) {
    \\          const int n = n0 + u * 16 + int(cb) + j;
    \\          if (n < nb) scores[size_t(l) * nb + n] = n < seen ? s[j] : -INFINITY;
    \\        }
    \\      }
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
;
var idx_tile_nax_def = Def{ .name = "sushi_index_tile_nax", .ins = &.{ "q", "keys", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_TILE_NAX_SOURCE, .header = metal_def.NAX_HEADER };

/// Threads a top-k threadgroup runs; `probeTopk` halves it where the GPU caps a kernel lower.
pub const SharedState = kernel_cells.SparseSelectState;
pub const state_cell = kernel_cells.sparse_select_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// Launches the top-k kernels (one threadgroup a row, chunked and merged, cut at each row's length) at `topk_tg`
/// threads, halving it until they run: Metal grants them fewer than 1024 threads a group on some GPUs (M1, M2). Every
/// arch whose forward launches one runs this at its load, before a plan records a launch; all four are launched, so
/// the width is the GPU's, whichever arch loads first.
pub fn probeTopk(s: mlx.mlx_stream) !void {
    defer mlx.setExpectedRefusal(null);
    const widest = shared().topk_tg;
    while (true) {
        // The floor's refusal is the load's error, logged as one.
        mlx.setExpectedRefusal(if (shared().topk_tg > 32) "Thread group size" else null);
        probeTopkOnce(s) catch |e| {
            if (e != error.TensorError or shared().topk_tg <= 32 or !mlx.takeErrorIf("Thread group size")) return e;
            shared().topk_tg /= 2;
            continue;
        };
        if (shared().topk_tg < widest) log.info("[engine] top-k kernels run {d} threads a group on this GPU (widest {d})\n", .{ shared().topk_tg, widest });
        return;
    }
}

fn probeTopkOnce(s: mlx.mlx_stream) !void {
    const host = mlx.engine.enter(s);
    defer host.end();
    const zeros: [64]f32 = @splat(0);
    const x = try mlx.newData(&zeros, &.{ 1, 64 }, .float32);
    defer _ = mlx.mlx_array_free(x);
    const lens = try mlx.newData(&[_]i32{64}, &.{ 1, 1 }, .int32);
    defer _ = mlx.mlx_array_free(lens);
    var outs: [3]A = undefined;
    var made: usize = 0;
    defer for (outs[0..made]) |o| {
        _ = mlx.mlx_array_free(o);
    };
    outs[0] = try topkIndicesSplit(s, x, 4, 1);
    made = 1;
    outs[1] = try topkIndicesSplit(s, x, 4, 2);
    made = 2;
    outs[2] = try topkIndicesBelow(s, x, 1, 4, lens);
    made = 3;
    const vec = mlx.mlx_vector_array_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

/// Whether a top-k launch is alone on the GPU (`solo`) or shares it with other queued top-k launches (`shared`).
pub const TopkLoad = enum { solo, shared };

/// Chunks a row of `n` scores splits into for its top-k. Past these sizes one threadgroup a row leaves the GPU idle;
/// below them, or at a wide k, the merge costs what the split saves (`sushi-ubench run dsv41.topk`, `dsv41.topk_splits`).
/// Shared launches split wide rows less eagerly because concurrent calls already fill the GPU.
pub fn topkSplits(rows: usize, n: usize, k: usize) usize {
    return topkSplitsWith(rows, n, k, .shared);
}

/// `topkSplits` for an explicit `load`: a solo wide k=2048 launch splits 8 ways from 262144; a shared one waits
/// longer for rows above 4, splits rows 12..16 four ways from 524288, and splits every row from 1048576.
pub fn topkSplitsWith(rows: usize, n: usize, k: usize, load: TopkLoad) usize {
    if (rows > topk_split_rows) return 1;
    if (k <= topk_split_max_k) {
        if (n >= (if (rows == 1) topk_split_min_n_one_row else topk_split_min_n)) return topk_splits;
        if (rows == 1 and n >= 32768) return @max(@as(usize, 2), @min(@as(usize, 8), n / 4096));
        return 1;
    }
    if (k == 2048) {
        if (rows <= 4 and n >= topk_split_min_n) return topk_splits;
        if (n >= topk_split_min_n) {
            if (load == .solo) return topk_splits;
            if (n >= 4 * topk_split_min_n) return topk_splits;
            if (n >= 2 * topk_split_min_n) {
                if (rows <= 7) return topk_splits;
                if (rows >= 12) return 4;
            }
        }
    }
    if (rows == 1 and k <= 2048 and n >= 16384) {
        const s = @min(@as(usize, 4), n / k);
        return if (s >= 2) s else 1;
    }
    return 1;
}

const topk_split_rows = 16;
const topk_split_max_k = 512;
pub const topk_split_min_n_one_row: usize = 131072;
pub const topk_split_min_n: usize = 262144;
pub const topk_splits: usize = 8;

/// The indices of the `k` largest of each row of `x` `[L, n]` (f32), ascending, ties to the lower index.
pub fn topkIndices(s: mlx.mlx_stream, x: A, k: usize) !A {
    return topkIndicesWith(s, x, k, .shared);
}

/// `topkIndices` for an explicit `load` (`topkSplitsWith`).
pub fn topkIndicesWith(s: mlx.mlx_stream, x: A, k: usize, load: TopkLoad) !A {
    return topkIndicesSplit(s, x, k, topkSplitsWith(dim(x, 0), dim(x, 1), k, load));
}

/// `topkIndices` of `x` `[rows, n]`, which `topkSplits` leaves in one threadgroup a row, with every pick not under its
/// row's `lens[row]` (int32 `[rows, 1]`) given as -1, in the one launch.
pub fn topkIndicesBelow(s: mlx.mlx_stream, x: A, rows: usize, k: usize, lens: A) !A {
    const kk = try ints(&.{@intCast(k)});
    defer _ = mlx.mlx_array_free(kk);
    var o: [1]A = undefined;
    try launch(s, &topk_below_def, &.{ x, kk, lens }, &.{.{ .shape = &.{ ci(rows), ci(k) }, .dt = .int32 }}, .{ shared().topk_tg, rows, 1 }, .{ shared().topk_tg, 1, 1 }, &.{.{ .name = "TG", .v = ci(shared().topk_tg) }}, &.{}, &o);
    return o[0];
}

/// `topkIndices` over `splits` chunks of each row (1: one threadgroup a row); each chunk holds at least `k` scores.
pub fn topkIndicesSplit(s: mlx.mlx_stream, x: A, k: usize, splits: usize) !A {
    const L = dim(x, 0);
    var o: [1]A = undefined;
    const tmpl: []const Tmpl = &.{.{ .name = "TG", .v = ci(shared().topk_tg) }};
    const spec: []const OutSpec = &.{.{ .shape = &.{ ci(L), ci(k) }, .dt = .int32 }};
    // k rides in a buffer: as a template arg every index width up to index_topk was its own Metal compile.
    const kk = try ints(&.{@intCast(k)});
    defer _ = mlx.mlx_array_free(kk);
    if (splits <= 1) {
        try launch(s, &topk_def, &.{ x, kk }, spec, .{ shared().topk_tg, L, 1 }, .{ shared().topk_tg, 1, 1 }, tmpl, &.{}, &o);
        return o[0];
    }
    const ks = try ints(&.{ @intCast(k), @intCast(splits) });
    defer _ = mlx.mlx_array_free(ks);
    var cand: [1]A = undefined;
    try launch(s, &topk_chunk_def, &.{ x, ks }, &.{.{ .shape = &.{ ci(L), ci(splits * k) }, .dt = .int32 }}, .{ shared().topk_tg * splits, L, 1 }, .{ shared().topk_tg, 1, 1 }, tmpl, &.{}, &cand);
    defer _ = mlx.mlx_array_free(cand[0]);
    try launch(s, &topk_merge_def, &.{ x, cand[0], kk }, spec, .{ shared().topk_tg, L, 1 }, .{ shared().topk_tg, 1, 1 }, tmpl, &.{}, &o);
    return o[0];
}

/// Keys one threadgroup of `indexScoresTile` scores for keys of `dt`: a slice scored at an offset must start on one.
pub fn indexKeyTile(dt: mlx.mlx_dtype) usize {
    return if (dt == .float32) 32 else 64;
}

/// Whether `indexScoresTile` serves `ih` heads of `ihd` channels (the matrix tiles need multiples of 8).
pub fn indexTileFits(ih: usize, ihd: usize, nb: usize) bool {
    return nb > 0 and ih >= 8 and ih <= 64 and ih % 8 == 0 and ihd >= 8 and ihd <= 128 and ihd % 8 == 0;
}

/// Threadgroup SRAM bucket for `sushi_index_scores` (`qs[QS_CAP]`), keeping small indexers at 8 KiB and DS41 at 16 KiB.
pub fn indexScoresQsCap(ih: usize, ihd: usize) usize {
    const elems = ih * ihd;
    return if (elems <= 2048) 2048 else if (elems <= 4096) 4096 else 8192;
}

/// Scores `[L, nb]` of `q` `[L, IH, IHD]` (f32) against `keys` `[nb, IHD]`, one thread a key: the decode arm. `w`
/// `[L, IH]` are the head weights, times `wscale`; a key past the groups row l sees, `(p0 + l + 1) / ratio`, is -inf.
pub fn indexScores(s: mlx.mlx_stream, q: A, keys: A, w: A, wscale: f32, p0: i32, ratio: usize) !A {
    const L = dim(q, 0);
    const ih = dim(q, 1);
    const ihd = dim(q, 2);
    if (ih == 0 or ih > 64 or ihd == 0 or ihd > 128 or ih * ihd > 8192) return error.UnsupportedIndexGeometry;
    const nb = dim(keys, 0);
    const meta = try ints(&.{ p0, @intCast(ratio) });
    defer _ = mlx.mlx_array_free(meta);
    const wsc = try mlx.newData(&[_]f32{wscale}, &.{1}, .float32);
    defer _ = mlx.mlx_array_free(wsc);
    const tg: usize = 256;
    var o: [1]A = undefined;
    try launch(s, &idx_score_def, &.{ q, keys, w, meta, wsc }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ (nb + tg - 1) / tg * tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "QS_CAP", .v = ci(indexScoresQsCap(ih, ihd)) }, .{ .name = "IH", .v = ci(ih) }, .{ .name = "IHD", .v = ci(ihd) },
    }, &.{.{ .name = "KT", .dt = mlx.mlx_array_dtype(keys) }}, &o);
    return o[0];
}

/// `indexScores` for a wide block on 8x8 matrix ops; `q` in the keys' dtype. `keys` are the list's rows from `key0`
/// on, a multiple of the kernel's key tile, so a slice scores the bits the whole list's columns would.
pub fn indexScoresTile(s: mlx.mlx_stream, q: A, keys: A, w: A, wscale: f32, p0: i32, ratio: usize, key0: usize) !A {
    const L = dim(q, 0);
    const ih = dim(q, 1);
    const ihd = dim(keys, 1);
    const nb = dim(keys, 0);
    if (!indexTileFits(ih, ihd, nb)) return error.UnsupportedIndexGeometry;
    const dt = mlx.mlx_array_dtype(keys);
    const kt = indexKeyTile(dt);
    std.debug.assert(key0 % kt == 0 and mlx.mlx_array_dtype(q) == dt);
    const meta = try ints(&.{ p0, @intCast(ratio), @intCast(key0) });
    defer _ = mlx.mlx_array_free(meta);
    const wsc = try mlx.newData(&[_]f32{wscale}, &.{1}, .float32);
    defer _ = mlx.mlx_array_free(wsc);
    var o: [1]A = undefined;
    if (dt == .bfloat16 and ih == 32 and ihd == 128 and mlx.engine.isStream(s) and nax_gate.verifyQmmNaxAvailable()) {
        const it: usize = 4;
        const step = it * 32;
        try launch(s, &idx_tile_nax_def, &.{ q, keys, w, meta, wsc }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ (nb + step - 1) / step * 256, (L + 7) / 8, 1 }, .{ 256, 1, 1 }, &.{
            .{ .name = "IT", .v = ci(it) },
        }, &.{}, &o);
        return o[0];
    }
    try launch(s, &idx_tile_def, &.{ q, keys, w, meta, wsc }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ (nb + kt - 1) / kt * 256, (L + 7) / 8, 1 }, .{ 256, 1, 1 }, &.{
        .{ .name = "IH", .v = ci(ih) }, .{ .name = "IHD", .v = ci(ihd) }, .{ .name = "KT", .v = ci(kt) },
    }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}
