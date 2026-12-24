//! One to eight rows through a BF16 weight widened in the register: `x · Wᵀ`, `x` [T, K] f32, `W` [N, K] as stored,
//! [T, N] f32, each row the bytes it has alone, the weight read once; for the f32 linears a decode row or verify block runs (router, Engram, the indexer's query). A simdgroup sums `TM` output rows over
//! the inputs as MLX's `gemv` (bm4 bn1 sm1 sn32 tm4 tn4) sums each of its rows: 4 inputs a lane a step, then the lanes
//! folded by `simd_shuffle_down`. A row's sum is its own whatever the rows beside it, so `TM` and `NSG` spread the rows
//! over more simdgroups than MLX's tile with the bytes of the f32 product over the widened weight. Where MLX takes its
//! bm1 bn8 tile (`K ≥ 16·N`: the indexer's token key and head weights), the launch is that tile as MLX runs it, the
//! weight read as stored in place of its widened copy.
//! Also hosts the unified `Cache(Key)` and `bits(f32)` helpers for Cooler `*api.KernelConfig`
//! (replacing deleted `hy4_kcfg.zig`), and absorbs `hy4_gemv.zig`'s BF16-operand GEMV (`rowsThru`, `rowsStored`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;

/// Cooler `*api.KernelConfig` cache (replaces deleted `hy4_kcfg.zig`).
pub const Config = *api.KernelConfig;

const cfg_cache_cap = 256;
const cfg_gpa = std.heap.c_allocator;

pub var cfg_builds: std.atomic.Value(u64) = .init(0);

pub fn Cache(comptime K: type) type {
    return struct {
        map: std.AutoHashMapUnmanaged(K, Config) = .empty,

        pub fn get(self: *@This(), key: K, comptime build_fn: fn (K) anyerror!Config) !Config {
            if (self.map.get(key)) |c| return c;
            if (self.map.count() >= cfg_cache_cap) self.clear();
            _ = cfg_builds.fetchAdd(1, .monotonic);
            const c = try build_fn(key);
            self.map.put(cfg_gpa, key, c) catch |e| {
                api.freeKernelConfig(c);
                return e;
            };
            return c;
        }

        fn clear(self: *@This()) void {
            var it = self.map.valueIterator();
            while (it.next()) |c| api.freeKernelConfig(c.*);
            self.map.clearRetainingCapacity();
        }
    };
}

/// An f32 constant encoded as template int bits (`as_type<float>(NAME)` in MSL).
pub fn bits(v: f32) c_int {
    return @bitCast(v);
}


/// Output rows a simdgroup sums, and simdgroups a threadgroup: a router's 512 rows are 256 simdgroups.
const tm = 2;
const nsg = 2;
pub const max_rows: c_int = 16;

pub const source: [:0]const u8 =
    \\using B4 = metal::vec<bfloat16_t, 4>;
    \\using F4 = metal::vec<float, 4>;
    \\constexpr int TN = 4;
    \\constexpr int BLOCK_N = 32 * TN;
    \\constexpr int MAX_R = 16;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\int out_row = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * TM;
    \\const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
    \\#ifndef SUSHI_METALLIB
    \\static_assert(K % BLOCK_N == 0, "a row off the gemv tile");
    \\#endif
    \\float result[MAX_R][TM];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < MAX_R; ++r) {
    \\  if (r >= R) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < TM; ++t) result[r][t] = 0.0f;
    \\}
    \\int bn = int(lane) * TN;
    \\const int n_iter = K / BLOCK_N;
    \\for (int i = 0; i < n_iter; ++i) {
    \\  float inter[TM][TN];
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < TM; ++t) {
    \\    const B4 mv = *(const device B4*)(mat + (size_t)t * (size_t)K + bn);
    \\    #pragma clang loop unroll(full)
    \\    for (int tn = 0; tn < TN; ++tn) inter[t][tn] = static_cast<float>(mv[tn]);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < MAX_R; ++r) {
    \\    if (r >= R) break;
    \\    const F4 cv = *(const device F4*)(x + (size_t)r * (size_t)K + bn);
    \\    #pragma clang loop unroll(full)
    \\    for (int t = 0; t < TM; ++t) {
    \\      #pragma clang loop unroll(full)
    \\      for (int tn = 0; tn < TN; ++tn) result[r][t] += inter[t][tn] * cv[tn];
    \\    }
    \\  }
    \\  bn += BLOCK_N;
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < MAX_R; ++r) {
    \\  if (r >= R) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < TM; ++t) {
    \\    #pragma clang loop unroll(full)
    \\    for (ushort sn = 16; sn >= 1; sn >>= 1) result[r][t] += simd_shuffle_down(result[r][t], sn);
    \\  }
    \\}
    \\if (lane == 0u) {
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < MAX_R; ++r) {
    \\    if (r >= R) break;
    \\    #pragma clang loop unroll(full)
    \\    for (int t = 0; t < TM; ++t) out[(size_t)r * (size_t)N + out_row + t] = result[r][t];
    \\  }
    \\}
;

/// The arm for `K ≥ 16·N` (the indexer's token key and head weights): MLX's `gemv` at bm1 bn8 sm1 sn32 tm4 tn4. A
/// threadgroup's 8 simdgroups each take every eighth block of 128 inputs for its 4 rows (the last partial block read
/// safe, zeros past K, as MLX's `load_safe`), the lanes fold by `simd_shuffle_down`, and simdgroup 0 adds the others'
/// sums in order.
pub const wide_source: [:0]const u8 =
    \\constexpr int TM = 4, TN = 4, BN = 8, SN = 32;
    \\constexpr int BLOCK_N = BN * SN * TN;
    \\constexpr int MAX_R = 16;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\threadgroup float tgp[BN * MAX_R * TM];
    \\float result[MAX_R][TM];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < MAX_R; r++) {
    \\  if (r >= R) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; tm++) result[r][tm] = 0.0f;
    \\}
    \\float inter[TM][TN];
    \\float v_coeff[TN];
    \\const int out_row = int(threadgroup_position_in_grid.x) * TM;
    \\const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
    \\int bn = (SN * int(sg) + int(lane)) * TN;
    \\const int n_iter = K / BLOCK_N;
    \\const int leftover = K - BLOCK_N * n_iter;
    \\for (int i = 0; i < n_iter; ++i) {
    \\  int mat_offset = 0;
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; tm++) {
    \\    #pragma clang loop unroll(full)
    \\    for (int tn = 0; tn < TN; tn++) inter[tm][tn] = static_cast<float>(mat[mat_offset + bn + tn]);
    \\    mat_offset += K;
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < MAX_R; r++) {
    \\    if (r >= R) break;
    \\    const device float* xr = x + (size_t)r * (size_t)K;
    \\    #pragma clang loop unroll(full)
    \\    for (int tn = 0; tn < TN; tn++) v_coeff[tn] = xr[bn + tn];
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; tm++) {
    \\      #pragma clang loop unroll(full)
    \\      for (int tn = 0; tn < TN; tn++) result[r][tm] += inter[tm][tn] * v_coeff[tn];
    \\    }
    \\  }
    \\  bn += BLOCK_N;
    \\}
    \\if (leftover > 0) {
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; tm++) {
    \\    #pragma clang loop unroll(full)
    \\    for (int tn = 0; tn < TN; tn++) inter[tm][tn] = bn + tn < K ? static_cast<float>(mat[tm * K + bn + tn]) : 0.0f;
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < MAX_R; r++) {
    \\    if (r >= R) break;
    \\    const device float* xr = x + (size_t)r * (size_t)K;
    \\    #pragma clang loop unroll(full)
    \\    for (int tn = 0; tn < TN; tn++) v_coeff[tn] = bn + tn < K ? xr[bn + tn] : 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; tm++) {
    \\      #pragma clang loop unroll(full)
    \\      for (int tn = 0; tn < TN; tn++) result[r][tm] += inter[tm][tn] * v_coeff[tn];
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < MAX_R; r++) {
    \\  if (r >= R) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int tm = 0; tm < TM; tm++) {
    \\    #pragma clang loop unroll(full)
    \\    for (ushort sn = SN / 2; sn >= 1; sn >>= 1) result[r][tm] += simd_shuffle_down(result[r][tm], sn);
    \\  }
    \\}
    \\threadgroup float* mine = tgp + sg * (R * TM);
    \\if (lane == 0) {
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < MAX_R; r++) {
    \\    if (r >= R) break;
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; tm++) mine[r * TM + tm] = result[r][tm];
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0 && lane == 0) {
    \\  #pragma clang loop unroll(full)
    \\  for (int sgn = 1; sgn < BN; sgn++) {
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < MAX_R; r++) {
    \\      if (r >= R) break;
    \\      #pragma clang loop unroll(full)
    \\      for (int tm = 0; tm < TM; tm++) result[r][tm] += tgp[sgn * (R * TM) + r * TM + tm];
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < MAX_R; r++) {
    \\    if (r >= R) break;
    \\    #pragma clang loop unroll(full)
    \\    for (int tm = 0; tm < TM; tm++) out[(size_t)r * (size_t)N + out_row + tm] = result[r][tm];
    \\  }
    \\}
;

var kernels: [2]?api.Kernel = .{ null, null };

fn getKernel(wide: bool) !api.Kernel {
    const slot = &kernels[@intFromBool(wide)];
    if (slot.*) |k| return k;
    const k = try api.createKernel(if (wide) "sushi_hy4_row_f32_wide" else "sushi_hy4_row_f32", &.{ "w", "x" }, &.{"out"}, if (wide) wide_source else source, "", true, false);
    slot.* = k;
    return k;
}

/// Whether MLX's `gemv` takes `w` [n, k] at its bm1 bn8 tile (`k >= 16·n`) rather than the four-rows tile.
fn wideTile(n: c_int, k: c_int) bool {
    return k >= 16 * n;
}

/// Whether `rowF32` takes `x` [T ≤ 8, K] f32 against `w` [N, K] BF16 on a GPU stream, at the shapes MLX's `gemv` runs
/// with either tile: more than 64 inputs; under `16·N` inputs a multiple of 128 and under 4096 rows, a multiple of a
/// threadgroup's; from `16·N` on (bm1 bn8) rows a multiple of 4.
pub fn applies(s: api.Stream, x: Arr, w: Arr) bool {
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    if (xs.len != 2 or ws.len != 2 or xs[0] < 1 or xs[0] > max_rows or xs[1] != ws[1]) return false;
    const n = ws[0];
    const k = ws[1];
    if (!api.streamIsGpu(s) or api.dtype(w) != .bfloat16 or api.dtype(x) != .float32 or k <= 64) return false;
    if (wideTile(n, k)) return n >= 4 and @rem(n, 4) == 0;
    return n < 4096 and @rem(n, 16) == 0 and @rem(n, tm * nsg) == 0 and @rem(k, 128) == 0;
}

const Key = struct { rows: c_int, n: c_int, k: c_int };
var cfgs: Cache(Key) = .{};

fn build(key: Key) !Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ key.rows, key.n }, .float32);
    if (wideTile(key.n, key.k)) {
        // MLX's grid: a threadgroup of 8 simdgroups a block of 4 rows.
        cfg.grid = .{ 32 * @divExact(key.n, 4), 8, 1 };
        cfg.group = .{ 32, 8, 1 };
        try cfg.addTemplate("K", .{ .int = key.k });
        try cfg.addTemplate("N", .{ .int = key.n });
        try cfg.addTemplate("R", .{ .int = key.rows });
        return cfg;
    }
    cfg.grid = .{ 32 * @divExact(key.n, tm * nsg), nsg, 1 };
    cfg.group = .{ 32, nsg, 1 };
    try cfg.addTemplate("TM", .{ .int = tm });
    try cfg.addTemplate("NSG", .{ .int = nsg });
    try cfg.addTemplate("K", .{ .int = key.k });
    try cfg.addTemplate("N", .{ .int = key.n });
    try cfg.addTemplate("R", .{ .int = key.rows });
    return cfg;
}

/// `x · Wᵀ` [T, N] f32 for `applies`' shapes, each row its one-row launch's bytes; `x` contiguous. The caller frees it.
pub fn rowF32(_: api.Stream, x: Arr, w: Arr) !Arr {
    const xs = api.getShape(x);
    if (xs[0] < 1 or xs[0] > max_rows) return error.Hy4RowRows;
    const ws = api.getShape(w);
    const kern = try getKernel(wideTile(ws[0], ws[1]));
    const cfg = try cfgs.get(.{ .rows = xs[0], .n = ws[0], .k = ws[1] }, build);
    return api.launch1(kern, &.{ w, x }, cfg);
}

// ── Absorbed BF16-operand GEMV (`rowsThru`, `rowsStored` — replaces deleted `hy4_gemv.zig`) ──

pub const thru_source: [:0]const u8 =
    \\using B4 = metal::vec<bfloat16_t, 4>;
    \\using F4 = metal::vec<float, 4>;
    \\#ifndef SUSHI_METALLIB
    \\using X4 = metal::vec<decltype(x[0] + x[0]), 4>;
    \\#endif
    \\constexpr int TM = 2;
    \\constexpr int NSG = 2;
    \\constexpr int TN = 4;
    \\constexpr int BLOCK_N = 32 * TN;
    \\constexpr int MAX_R = 16;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\int out_row = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * TM;
    \\const device bfloat16_t* mat = w + (size_t)out_row * (size_t)K;
    \\#ifndef SUSHI_METALLIB
    \\static_assert(K % BLOCK_N == 0, "a row off the gemv tile");
    \\#endif
    \\float result[MAX_R][TM];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < MAX_R; ++r) {
    \\  if (r >= R) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < TM; ++t) result[r][t] = 0.0f;
    \\}
    \\int bn = int(lane) * TN;
    \\const int n_iter = K / BLOCK_N;
    \\for (int i = 0; i < n_iter; ++i) {
    \\  F4 cv[MAX_R];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < MAX_R; ++r) {
    \\    if (r >= R) break;
    \\#if defined(SUSHI_METALLIB)
    \\    const float4 sv = sushi_fc_ld4(x, (size_t)r * (size_t)K + (size_t)bn, XT_DT);
    \\#else
    \\    const X4 sv = *(const device X4*)(x + (size_t)r * (size_t)K + (size_t)bn);
    \\#endif
    \\    const auto xv = sv;
    \\    cv[r] = F4(
    \\      static_cast<float>(static_cast<bfloat16_t>(xv[0])),
    \\      static_cast<float>(static_cast<bfloat16_t>(xv[1])),
    \\      static_cast<float>(static_cast<bfloat16_t>(xv[2])),
    \\      static_cast<float>(static_cast<bfloat16_t>(xv[3])));
    \\  }
    \\  const B4 m0 = *(const device B4*)(mat + bn);
    \\  const B4 m1 = *(const device B4*)(mat + (size_t)K + bn);
    \\  {
    \\    const float w0 = static_cast<float>(m0[0]), w1 = static_cast<float>(m0[1]);
    \\    const float w2 = static_cast<float>(m0[2]), w3 = static_cast<float>(m0[3]);
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < MAX_R; ++r) {
    \\      if (r >= R) break;
    \\      result[r][0] += w0 * cv[r][0];
    \\      result[r][0] += w1 * cv[r][1];
    \\      result[r][0] += w2 * cv[r][2];
    \\      result[r][0] += w3 * cv[r][3];
    \\    }
    \\  }
    \\  {
    \\    const float w0 = static_cast<float>(m1[0]), w1 = static_cast<float>(m1[1]);
    \\    const float w2 = static_cast<float>(m1[2]), w3 = static_cast<float>(m1[3]);
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < MAX_R; ++r) {
    \\      if (r >= R) break;
    \\      result[r][1] += w0 * cv[r][0];
    \\      result[r][1] += w1 * cv[r][1];
    \\      result[r][1] += w2 * cv[r][2];
    \\      result[r][1] += w3 * cv[r][3];
    \\    }
    \\  }
    \\  bn += BLOCK_N;
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < MAX_R; ++r) {
    \\  if (r >= R) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < TM; ++t) {
    \\    #pragma clang loop unroll(full)
    \\    for (ushort sn = 16; sn >= 1; sn >>= 1) result[r][t] += simd_shuffle_down(result[r][t], sn);
    \\  }
    \\}
    \\if (lane == 0u) {
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < MAX_R; ++r) {
    \\    if (r >= R) break;
    \\    #pragma clang loop unroll(full)
    \\    for (int t = 0; t < TM; ++t) {
    \\      const bfloat16_t bv = static_cast<bfloat16_t>(result[r][t]);
    \\#if defined(SUSHI_METALLIB)
    \\      sushi_fc_st(out, (size_t)r * (size_t)N + out_row + t, static_cast<float>(bv), OT_DT);
    \\#else
    \\      out[(size_t)r * (size_t)N + out_row + t] = static_cast<OT>(bv);
    \\#endif
    \\    }
    \\  }
    \\}
;

var thru_kernel: ?api.Kernel = null;

fn getThruKernel() !api.Kernel {
    if (thru_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_gemv_thru", &.{ "w", "x" }, &.{"out"}, thru_source, "", true, false);
    thru_kernel = k;
    return k;
}

fn thruOk(s: api.Stream, x: Arr, w: Arr) bool {
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    if (xs.len != 2 or ws.len != 2 or xs[0] < 1 or xs[0] > max_rows or xs[1] != ws[1]) return false;
    const n = ws[0];
    const k = ws[1];
    const xdt = api.dtype(x);
    return api.streamIsGpu(s) and api.dtype(w) == .bfloat16 and (xdt == .float32 or xdt == .bfloat16) and
        k > 64 and k < 16 * n and n < 4096 and @rem(n, 16) == 0 and @rem(n, tm * nsg) == 0 and @rem(k, 128) == 0;
}

pub fn appliesThru(s: api.Stream, x: Arr, w: Arr) bool {
    return thruOk(s, x, w);
}

pub fn appliesStored(s: api.Stream, x: Arr, w: Arr) bool {
    return thruOk(s, x, w);
}

const ThruKey = struct { rows: c_int, n: c_int, k: c_int, xdt: api.Dtype, odt: api.Dtype };
var thru_cfgs: Cache(ThruKey) = .{};

fn buildThru(key: ThruKey) !Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ key.rows, key.n }, key.odt);
    cfg.grid = .{ 32 * @divExact(key.n, tm * nsg), nsg, 1 };
    cfg.group = .{ 32, nsg, 1 };
    try cfg.addTemplate("XT", .{ .dtype = key.xdt });
    try cfg.addTemplate("OT", .{ .dtype = key.odt });
    try cfg.addTemplate("K", .{ .int = key.k });
    try cfg.addTemplate("N", .{ .int = key.n });
    try cfg.addTemplate("R", .{ .int = key.rows });
    return cfg;
}

fn runThru(_: api.Stream, x: Arr, w: Arr, odt: api.Dtype) !Arr {
    const xs = api.getShape(x);
    if (xs[0] < 1 or xs[0] > max_rows) return error.Hy4RowRows;
    const ws = api.getShape(w);
    const cfg = try thru_cfgs.get(.{ .rows = xs[0], .n = ws[0], .k = ws[1], .xdt = api.dtype(x), .odt = odt }, buildThru);
    return api.launch1(try getThruKernel(), &.{ w, x }, cfg);
}

/// `x · Wᵀ` [T, N] f32 with BF16 input/output rounding inside one launch.
pub fn rowsThru(s: api.Stream, x: Arr, w: Arr) !Arr {
    return runThru(s, x, w, .float32);
}

/// `x · Wᵀ` [T, N] bfloat16 with BF16 input rounding inside one launch.
pub fn rowsStored(s: api.Stream, x: Arr, w: Arr) !Arr {
    return runThru(s, x, w, .bfloat16);
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;

/// One row against a random BF16 weight [n, k], against the f32 product over the widened weight, byte for byte.
fn rowCase(s: api.Stream, n: c_int, k: c_int, seed: u64) !void {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const w_bits = try gpa.alloc(u16, @intCast(n * k));
    defer gpa.free(w_bits);
    for (w_bits) |*v| v.* = @intCast(@as(u32, @bitCast(@as(f32, @floatCast(rnd.floatNorm(f64) * 0.05)))) >> 16);
    const x_host = try gpa.alloc(f32, @intCast(k));
    defer gpa.free(x_host);
    for (x_host) |*v| v.* = @floatCast(rnd.floatNorm(f64));
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const w = try o.own(try api.newData(w_bits.ptr, &.{ n, k }, .bfloat16));
    const x = try o.own(try api.newData(x_host.ptr, &.{ 1, k }, .float32));
    try testing.expect(applies(s, x, w));
    const want = try o.binary(.mm, x, try o.transpose(try o.cast(w, .float32), &.{ 1, 0 }));
    const got = try o.own(try rowF32(s, x, w));
    try api.eval(got);
    try api.eval(want);
    try testing.expectEqualSlices(c_int, api.getShape(want), api.getShape(got));
    const a = try api.data(f32, want);
    const b = try api.data(f32, got);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

test "hy4 row: one row through a BF16 weight widened in the register is the f32 product's bytes, at the router's, Engram's, the indexer query's, token key's and head weights' shapes and the tiny's" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    try rowCase(es, 512, 3072, 1);
    try rowCase(es, 3072, 1536, 2);
    try rowCase(es, 2048, 1024, 3);
    try rowCase(es, 16, 128, 4);
    // MLX's bm1 bn8 tile: the indexer's token key and head weights, and the tiny's head weights (a leftover block).
    try rowCase(es, 128, 3072, 5);
    try rowCase(es, 16, 3072, 6);
    try rowCase(es, 4, 128, 7);
}

fn blockCase(s: api.Stream, t: c_int, n: c_int, k: c_int, seed: u64) !void {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const w_bits = try gpa.alloc(u16, @intCast(n * k));
    defer gpa.free(w_bits);
    for (w_bits) |*v| v.* = @intCast(@as(u32, @bitCast(@as(f32, @floatCast(rnd.floatNorm(f64) * 0.05)))) >> 16);
    const x_host = try gpa.alloc(f32, @intCast(t * k));
    defer gpa.free(x_host);
    for (x_host) |*v| v.* = @floatCast(rnd.floatNorm(f64));
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const w = try o.own(try api.newData(w_bits.ptr, &.{ n, k }, .bfloat16));
    const x = try o.own(try api.newData(x_host.ptr, &.{ t, k }, .float32));
    try testing.expect(applies(s, x, w));
    try api.eval(w);
    try api.eval(x);
    const before = api.engine.stats().dispatches;
    const got = try o.own(try rowF32(s, x, w));
    try api.eval(got);
    try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
    try testing.expectEqualSlices(c_int, &.{ t, n }, api.getShape(got));
    const got_data = try api.data(f32, got);
    const nu: usize = @intCast(n);
    const ku: usize = @intCast(k);
    for (0..@intCast(t)) |r| {
        const xr = try o.own(try api.newData(x_host[r * ku ..].ptr, &.{ 1, k }, .float32));
        const want = try o.own(try rowF32(s, xr, w));
        try api.eval(want);
        const want_data = try api.data(f32, want);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_data), std.mem.sliceAsBytes(got_data[r * nu ..][0..nu]));
    }
}

test "hy4 row: 2, 3, 6 and 8 rows through a BF16 weight in one launch equal each row alone through the one-row kernel, at the router's, Engram's, the indexer's and the tiny's shapes" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    const shapes = [_][2]c_int{
        .{ 512, 3072 },
        .{ 3072, 1536 },
        .{ 2048, 1024 },
        .{ 128, 3072 },
        .{ 16, 3072 },
        .{ 16, 128 },
        .{ 4, 128 },
    };
    const widest: c_int = @import("hy4_forward.zig").joinedRowsMax();
    for ([_]c_int{ 2, 3, 6, 8, 9, 16 }, 0..) |t, ti| {
        if (t > widest) continue;
        for (shapes, 0..) |sh, si| {
            try blockCase(es, t, sh[0], sh[1], 100 + ti * 16 + si);
        }
    }
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const x17 = try o.zeros(&.{ 17, 3072 }, .float32);
    const w17 = try o.zeros(&.{ 512, 3072 }, .bfloat16);
    try testing.expect(!applies(es, x17, w17));
}
