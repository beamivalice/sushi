const device = @import("sushi_device");
const policy = @import("policy.zig");
const exl3 = @import("expert_exl3.zig");
const kernel_src = @import("kernel_source.zig");
const mlx = @import("mlx_host").mlx;
const host_side = @import("host_side.zig");
const side_cache = @import("side_cache.zig");
const std = @import("std");
const kernels = @import("expert_exl3_kernels.zig");
const src_f16 = @import("kernels_source_f16.zig");
const src_i8 = @import("kernels_source_i8.zig");

/// The suh + H128 (or svh + H128) butterfly of one 128-block over a simdgroup, unscaled: lane l holds
/// elements l, l+32, l+64, l+96, in `PREPARE_SOURCE`'s arithmetic order.
pub const ROWS_HELPERS: [:0]const u8 =
    \\static inline size_t exl3_seg_at(uint r, uint col, uint rows, uint odim, uint b1, uint b2, uint b3) {
    \\  const uint lo = col < b1 ? 0u : col < b2 ? b1 : col < b3 ? b2 : b3;
    \\  const uint hi = col < b1 ? b1 : col < b2 ? b2 : col < b3 ? b3 : odim;
    \\  return (size_t)lo * rows + (size_t)r * (hi - lo) + (col - lo);
    \\}
    \\static inline void exl3_store(device float *p, float v) { *p = v; }
    \\static inline void exl3_store(device half *p, float v) { *p = half(v); }
    \\static inline void exl3_store(device bfloat16_t *p, float v) { *p = bfloat16_t(v); }
    \\static inline float4 exl3_h128(float4 v, uint lane) {
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 p = simd_shuffle_xor(v, bit);
    \\    v = (lane & bit) == 0u ? v + p : p - v;
    \\  }
    \\  const float s0 = v.x + v.y;
    \\  const float s1 = v.x - v.y;
    \\  const float s2 = v.z + v.w;
    \\  const float s3 = v.z - v.w;
    \\  return float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\}
    \\// Four consecutive columns per lane. The two register butterflies precede the five SIMD stages.
    \\static inline float4 exl3_finish4(const device float *part, uint splits, uint stride, uint lane) {
    \\  float4 v = 0.0f;
    \\  for (uint s = 0; s < splits; ++s) v += *((const device float4 *)(part + (size_t)s * stride));
    \\  const float4 a(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    \\  v = float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float4 other = simd_shuffle_xor(v, bit);
    \\    v = (lane & bit) == 0u ? v + other : other - v;
    \\  }
    \\  return v;
    \\}
    \\template <typename OutT>
    \\static inline OutT exl3_rope_lane(OutT a, uint ch, uint lane, float pf, const device float *freqs, int HD, int RD) {
    \\  #pragma clang fp contract(off)
    \\  const uint HEAD = uint(HD - RD);
    \\  if (ch < HEAD) return a;
    \\  const float xv = float(a);
    \\  const float partner = metal::simd_shuffle_xor(xv, ushort(1));
    \\  const float x1 = (lane & 1u) == 0u ? xv : partner;
    \\  const float x2 = (lane & 1u) == 0u ? partner : xv;
    \\  const float theta = pf * freqs[(ch - HEAD) >> 1u];
    \\  const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\  return OutT((lane & 1u) == 0u ? x1 * cs - x2 * sn : x1 * sn + x2 * cs);
    \\}
    \\
;

/// A chunk's read of row r's 128-block at k: the input times suh, through the input H128.
const ROWS_X_PLAIN: []const u8 =
    \\    const auto xr = x + (size_t)r * uint(IDIM) + k;
    \\    const float4 v = exl3_h128(float4(
    \\      float(xr[lane]) * float(suh[k + lane]),
    \\      float(xr[lane + 32u]) * float(suh[k + lane + 32u]),
    \\      float(xr[lane + 64u]) * float(suh[k + lane + 64u]),
    \\      float(xr[lane + 96u]) * float(suh[k + lane + 96u])), lane);
    \\
;

/// `ROWS_X_PLAIN` over f32 rows, each element rounded to bf16 as it is read (`Mode.thru_bf16`).
const ROWS_X_THRU: []const u8 =
    \\    const auto xr = x + (size_t)r * uint(IDIM) + k;
    \\    const float4 v = exl3_h128(float4(
    \\      float(bfloat16_t(xr[lane])) * float(suh[k + lane]),
    \\      float(bfloat16_t(xr[lane + 32u])) * float(suh[k + lane + 32u]),
    \\      float(bfloat16_t(xr[lane + 64u])) * float(suh[k + lane + 64u]),
    \\      float(bfloat16_t(xr[lane + 96u])) * float(suh[k + lane + 96u])), lane);
    \\
;

/// `ROWS_X_PLAIN` where `x` holds the k-split partials of the launch before this one (`[XG * ROWS * XSPLIT, XODIM]` f32,
/// that launch's bank g making input columns `g * XODIM` on): the block is first finished as `ROWS_FINISH_SOURCE`
/// finishes it, in its order, and rounded to that launch's output type `XT`, so the prepared row is the same bytes.
const ROWS_X_PENDING: []const u8 =
    \\    static_assert(GROUPS == 1, "a launch that reads partials has one bank");
    \\    const uint xg = k / uint(XODIM);
    \\    const uint xc = k - xg * uint(XODIM) + lane;
    \\    float4 xv = 0.0f;
    \\    for (uint xs = 0u; xs < uint(XSPLIT); xs++) {
    \\      const device float *xp = x + ((size_t)(xg * uint(ROWS) + r) * uint(XSPLIT) + xs) * uint(XODIM) + xc;
    \\      xv += float4(xp[0], xp[32], xp[64], xp[96]);
    \\    }
    \\    xv = exl3_h128(xv, lane);
    \\    const auto xw = xsvh + (size_t)xg * uint(XODIM) + xc;
    \\    xv = float4(float(XT(xv.x * psc * float(xw[0]))), float(XT(xv.y * psc * float(xw[32]))), float(XT(xv.z * psc * float(xw[64]))), float(XT(xv.w * psc * float(xw[96]))));
    \\    const float4 v = exl3_h128(float4(
    \\      xv.x * float(suh[k + lane]),
    \\      xv.y * float(suh[k + lane + 32u]),
    \\      xv.z * float(suh[k + lane + 64u]),
    \\      xv.w * float(suh[k + lane + 96u])), lane);
    \\
;

/// The multi-row kernels' k walk: KT k-tiles from tk0, CHUNK halves per row at a time, each chunk first
/// prepared (suh + H128) for every row into `prep`, element e of a 128-block at offset `PREP_SLOT`.
const ROWS_CHUNK_OPEN: []const u8 =
    \\for (uint c0 = tk0; c0 < tk0 + KT; c0 += CT) {
    \\  const uint c1 = min(c0 + CT, tk0 + KT);
    \\  const uint nb = (c1 - c0) / 8u;
    \\  if (c0 != tk0) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint item = sg; item < uint(ROWS) * nb; item += SGS) {
    \\    const uint r = item / nb;
    \\    const uint b = (item - r * nb) * 128u;
    \\    const uint k = c0 * TILE + b;
    \\
++ ROWS_X_PLAIN ++
    \\    threadgroup half *pw = prep + r * uint(CHUNK) + b + PREP_SLOT;
    \\    pw[0] = half(v.x * psc);
    \\    pw[32] = half(v.y * psc);
    \\    pw[64] = half(v.z * psc);
    \\    pw[96] = half(v.w * psc);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
;

/// The fold: row r's 128 output sums, KPARTS partials each in `tgm`, through the output H128 + svh.
const ROWS_FOLD: []const u8 =
    \\  for (uint r = sg; r < uint(ROWS); r += SGS) {
    \\    float4 v = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) {
    \\      const threadgroup float *pr = tgm + (r * KPARTS + k) * 128u + lane;
    \\      v += float4(pr[0], pr[32], pr[64], pr[96]);
    \\    }
    \\    v = exl3_h128(v, lane);
    \\    const uint ob = ot0 * TILE + lane;
    \\    const auto yr = y + exl3_seg_at(r, ob, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\    yr[0] = OutT(v.x * psc * float(svh[ob]));
    \\    yr[32] = OutT(v.y * psc * float(svh[ob + 32u]));
    \\    yr[64] = OutT(v.z * psc * float(svh[ob + 64u]));
    \\    yr[96] = OutT(v.w * psc * float(svh[ob + 96u]));
    \\  }
    \\
;

/// `ROWS_FOLD` with in-register tail RoPE on each `HD`-channel head's last `RD` channels (zero DRAM roundtrip).
const ROWS_FOLD_ROPE: []const u8 =
    \\  for (uint r = sg; r < uint(ROWS); r += SGS) {
    \\    float4 v = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) {
    \\      const threadgroup float *pr = tgm + (r * KPARTS + k) * 128u + lane;
    \\      v += float4(pr[0], pr[32], pr[64], pr[96]);
    \\    }
    \\    v = exl3_h128(v, lane);
    \\    const uint ob = ot0 * TILE + lane;
    \\    const uint ch = (ot0 * TILE) % uint(HD) + lane;
    \\    const float pf = float(pos[r]);
    \\    const auto yr = y + exl3_seg_at(r, ob, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\    yr[0] = exl3_rope_lane<OutT>(OutT(v.x * psc * float(svh[ob])), ch, lane, pf, freqs, HD, RD);
    \\    yr[32] = exl3_rope_lane<OutT>(OutT(v.y * psc * float(svh[ob + 32u])), ch + 32u, lane, pf, freqs, HD, RD);
    \\    yr[64] = exl3_rope_lane<OutT>(OutT(v.z * psc * float(svh[ob + 64u])), ch + 64u, lane, pf, freqs, HD, RD);
    \\    yr[96] = exl3_rope_lane<OutT>(OutT(v.w * psc * float(svh[ob + 96u])), ch + 96u, lane, pf, freqs, HD, RD);
    \\  }
    \\
;

const ROWS_HEAD: []const u8 =
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint KT = uint(IDIM) / uint(NSPLIT) / TILE;
    \\constexpr uint CT = uint(CHUNK) / TILE;
    \\constexpr uint PREP_F = uint(ROWS) * uint(CHUNK) / 2u;
    \\threadgroup float tgm[PREP_F > PART_F ? PREP_F : PART_F];
    \\threadgroup half *prep = (threadgroup half *)tgm;
    \\const uint ot0 = uint(threadgroup_position_in_grid.x) * TGT;
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint tk0 = split * KT;
    \\const float psc = 0.08838834764831845f;
    \\if constexpr (GROUPS > 1) {
    \\  const size_t grp = threadgroup_position_in_grid.z;
    \\  x += grp * uint(ROWS) * uint(IDIM);
    \\  trellis += grp * (uint(IDIM) / TILE) * OT * N;
    \\  suh += grp * uint(IDIM);
    \\  svh += grp * uint(ODIM);
    \\  y += grp * (FOLD ? uint(ROWS) : uint(ROWS) * uint(NSPLIT)) * uint(ODIM);
    \\}
    \\if constexpr (uint(SB1) < uint(ODIM)) {
    \\  const uint c0 = ot0 * TILE;
    \\  suh += (uint(c0 >= uint(SB1)) + uint(c0 >= uint(SB2)) + uint(c0 >= uint(SB3))) * uint(IDIM);
    \\}
    \\
;

/// `projectIndexed` over ROWS activation rows of one dense matrix: a lane decodes each of its weights
/// once and feeds every row. A threadgroup owns TGRP output tile pairs, with KPH simdgroups per pair
/// splitting its k range; it prepares that range for every row in threadgroup memory, in GEMV lane
/// order. With one 128-wide output block per threadgroup and no k split (FOLD) it also applies the output
/// H128 + svh; otherwise each k split stores f32 partials that `ROWS_FINISH_SOURCE` sums.
pub const ROWS_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_BODY, "PREP_SLOT", src_f16.LANE_ORDER_SLOT);

pub const COLUMN_ADDRESS = "const uint OT = uint(OT_STRIDE);\ntrellis += size_t(OT_LO) * N;";
pub const FOLD_COLUMN_ADDRESS = "const uint OT = (OT_STRIDE != 0) ? uint(OT_STRIDE) : (uint(ODIM) / TILE);\nif (OT_LO != 0) trellis += size_t(OT_LO) * N;";

var column_kernel_slots: [2]kernel_src.KernelSlots = @splat(kernel_src.no_kernels);
var column_rope_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

pub fn columnVariant(comptime nax: bool) struct { slots: *kernel_src.KernelSlots, name: [:0]const u8 } {
    const name = "sushi_exl3_rows" ++ (if (nax) "_nax" else "") ++ "_columns";
    return .{ .slots = &column_kernel_slots[@intFromBool(nax)], .name = name };
}

fn columnKernel(comptime nax: bool) !mlx.mlx_fast_metal_kernel {
    const body = if (nax) ROWS_NAX_SOURCE else ROWS_SOURCE;
    const variant = columnVariant(nax);
    return kernel_src.codebookKernelWith(variant.slots, variant.name, &ROWS_INS, &.{"y"}, src_f16.metalReplaceFound(body, "constexpr uint OT = uint(ODIM) / TILE;", COLUMN_ADDRESS), if (nax) ROWS_NAX_FRAGS else ROWS_HELPERS);
}

fn columnRopeKernel() !mlx.mlx_fast_metal_kernel {
    return kernel_src.codebookKernelWith(&column_rope_kernel, "sushi_exl3_rows_nax_rope_columns", &ROWS_ROPE_INS, &.{"y"}, src_f16.metalReplaceFound(ROWS_NAX_ROPE_SOURCE, "constexpr uint OT = uint(ODIM) / TILE;", COLUMN_ADDRESS), ROWS_NAX_FRAGS);
}

pub fn columnRowsGeometry(in_dim: c_int, out_dim: c_int, rows: c_int, n: c_int, mode: Mode) RowsGeom {
    return policy.rowsGeometry(in_dim, out_dim, rows, 1, n, mode, device.current(), nax_force, nax_geom_force, .{ .gemm_nax_failed = kernels.gemm_nax_failed, .smat_force = false });
}

/// Pure host-verifiable check that a column-slice `TileView` fits a `[1, it_stride, ot_stride, n]` bank for
/// `sushi_exl3_dense_row32_i8_columns` (full input range, valid 128-col-aligned output slice within `ot_stride`).
pub fn tileViewFitsRow32(tiles: kernels.TileView, it_stride: c_int, ot_stride: c_int) bool {
    return tiles.fits(it_stride, ot_stride) and tiles.it_lo == 0 and tiles.it == it_stride;
}

fn projectColumnsI8Serves(x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, tiles: kernels.TileView, mode: Mode) bool {
    if (!mode.i8_row32 or mode.thru_bf16 or dyn_rows or nax_geom_force != null) return false;
    if (nax_force) |f| if (!f) return false;
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1) return false;
    if (!tileViewFitsRow32(tiles, ts[1], ts[2])) return false;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return false;
    switch (mlx.mlx_array_dtype(x)) {
        .float16, .bfloat16, .float32 => {},
        else => return false,
    }
    const rows = xs[0];
    const in_dim = xs[1];
    if (rows <= ROWS_NAX_BF16_MAX or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[1] * 16 != in_dim or tiles.ot <= 0 or @rem(tiles.ot, 8) != 0) return false;
    const out_dim = tiles.ot * 16;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(in_dim))) return false;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(out_dim))) return false;
    const rate = kernels.packedRate(ts[3]) catch return false;
    return kernels.int8NaxServes(kernels.activeDecode(), rate, out_dim);
}

pub fn projectColumns(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, tiles: kernels.TileView, mode: Mode) !mlx.mlx_array {
    const ts = mlx.getShape(trellis);
    const sh = mlx.getShape(x);
    if (ts.len != 4 or sh.len != 2 or ts[0] != 1 or !tiles.fits(ts[1], ts[2]) or tiles.it_lo != 0 or tiles.it != ts[1] or
        sh[1] != tiles.it * 16 or @rem(sh[1], 128) != 0 or @rem(tiles.ot, 8) != 0 or
        mlx.mlx_array_dtype(trellis) != .uint16 or
        mlx.mlx_array_size(svh) != @as(usize, @intCast(tiles.ot)) * 16) return error.BadExl3Shape;
    switch (mlx.mlx_array_dtype(x)) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadExl3Shape,
    }
    if (sh[0] <= 0 or sh[0] > rowsMax(mode)) return error.BadExl3Shape;
    if (mode.thru_bf16) {
        var inner_mode = mode;
        inner_mode.thru_bf16 = false;
        inner_mode.out_f32 = false;
        var xb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb);
        try mlx.check(mlx.mlx_astype(&xb, x, .bfloat16, s));
        const y = try projectColumns(s, xb, trellis, suh, svh, tiles, inner_mode);
        defer _ = mlx.mlx_array_free(y);
        var y_f32 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_f32);
        try mlx.check(mlx.mlx_astype(&y_f32, y, .float32, s));
        return y_f32;
    }
    const out = tiles.ot * 16;
    if (sh[0] > ROWS_NAX_BF16_MAX and projectColumnsI8Serves(x, trellis, suh, svh, tiles, mode)) {
        const slots = try getRow32Slots(s, 1, sh[0]);
        defer if (slots.owned) {
            _ = mlx.mlx_array_free(slots.arr);
        };
        var prepared = try kernels.prepareIndexedI8(s, x, suh, slots.arr);
        defer prepared.deinit();
        const out_dt: mlx.mlx_dtype = if (mode.out_f32) .float32 else mlx.mlx_array_dtype(x);
        return projectRowsI8PreparedView(s, prepared, trellis, svh, out_dt, null, tiles);
    }
    const g = columnRowsGeometry(sh[1], out, sh[0], ts[3], mode);
    const cap = geomRowsMax(g);
    if (sh[0] > cap) return projectRowsChunked(s, x, trellis, suh, svh, 1, sh[0], sh[1], out, ts[3], cap, mode, tiles);
    return launchColumns(s, x, trellis, suh, svh, tiles, mode, g);
}

fn launchColumns(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, tiles: kernels.TileView, mode: Mode, g: RowsGeom) !mlx.mlx_array {
    const ts = mlx.getShape(trellis);
    const sh = mlx.getShape(x);
    const out = tiles.ot * 16;
    const x_dt = mlx.mlx_array_dtype(x);
    const out_dt: mlx.mlx_dtype = if (mode.out_f32) .float32 else x_dt;
    std.debug.assert(!g.smat);
    const l: RowsLaunch = .{
        .in_dim = sh[1],
        .out_dim = out,
        .rows = sh[0],
        .groups = 1,
        .n = (try kernels.packedRate(ts[3])).n,
        .out_dt = out_dt,
        .in_dt = if (out_dt == x_dt) null else x_dt,
        .ot_stride = ts[2],
        .ot_lo = tiles.ot_lo,
    };
    const kernel = if (g.nax) try columnKernel(true) else try columnKernel(false);
    return launchRows(s, x, trellis, suh, svh, l, g, kernel, null, null);
}

/// The k walk of a chunk: each k-tile's weights decode once, into registers, and every row multiplies them. A row
/// loop runs at most `ROWS_LOOP_MAX` rows: Metal compiles a longer one 2 to 3x slower (the sums leave registers).
const ROWS_LOOP_MAX: usize = 4;

pub const ROWS_K_LOOP: []const u8 = rowsKLoop();

fn rowsKLoop() []const u8 {
    comptime {
        var s: []const u8 =
            \\  for (uint tk = c0 + kph; tk < c1; tk += 2u * uint(KPH)) {
            \\    exl3_lane_bits<N> merged[2][2];
            \\    for (uint u = 0u; u < 2u; u++) {
            \\      for (uint o = 0u; o < 2u; o++) {
            \\        merged[u][o] = exl3_lane<N>(wp + u * uint(KPH) * OT * PACKED_W + o * PACKED_W, lane);
            \\      }
            \\    }
            \\    for (uint u = 0u; u < 2u; u++) {
            \\      float2 wd[2][4];
            \\      for (uint o = 0u; o < 2u; o++) {
            \\        for (uint p = 0u; p < 4u; p++) {
            \\          const uint2 cw = uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(0xffffu);
            \\          wd[o][p] = exl3_decode2(cw);
            \\        }
            \\      }
            \\
        ;
        var r0: usize = 0;
        while (r0 < @as(usize, @intCast(PROJECT_ROWS_MAX))) : (r0 += ROWS_LOOP_MAX) {
            s = s ++ std.fmt.comptimePrint(
                \\      if constexpr (uint(ROWS) > {0d}u) {{
                \\        constexpr uint RN = uint(ROWS) - {0d}u < {1d}u ? uint(ROWS) - {0d}u : {1d}u;
                \\        for (uint r = 0u; r < RN; r++) {{
                \\          const float4 xr = float4(*((const threadgroup half4 *)(pp + ({0d}u + r) * uint(CHUNK) + u * uint(KPH) * TILE)));
                \\          for (uint o = 0u; o < 2u; o++) {{
                \\            for (uint p = 0u; p < 4u; p++) {{
                \\              const float2 i2 = (p & 1u) != 0u ? xr.zw : xr.xy;
                \\              acc[{0d}u + r][o][p >> 1u] = fma(i2.y, wd[o][p].y, fma(i2.x, wd[o][p].x, acc[{0d}u + r][o][p >> 1u]));
                \\            }}
                \\          }}
                \\        }}
                \\      }}
                \\
            , .{ r0, ROWS_LOOP_MAX });
        }
        return s ++
            \\    }
            \\    wp += 2u * uint(KPH) * OT * PACKED_W;
            \\    pp += 2u * uint(KPH) * TILE;
            \\  }
            \\
        ;
    }
}

pub const ROWS_BODY: [:0]const u8 =
    \\constexpr uint SGS = uint(TGRP) * uint(KPH);
    \\constexpr uint KPARTS = uint(KPH);
    \\constexpr uint TGT = 2u * uint(TGRP);
    \\constexpr uint PART_F = uint(ROWS) * KPARTS * TGT * 16u;
    \\
++ ROWS_HEAD ++
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\const uint tgp = sg % uint(TGRP);
    \\const uint kph = sg / uint(TGRP);
    \\constexpr uint sh[8] = {exl3_lane_sh(N, 0u), exl3_lane_sh(N, 1u), exl3_lane_sh(N, 2u), exl3_lane_sh(N, 3u), exl3_lane_sh(N, 4u), exl3_lane_sh(N, 5u), exl3_lane_sh(N, 6u), exl3_lane_sh(N, 7u)};
    \\float acc[ROWS][2][2] = {};
    \\const device uint *wt = (const device uint *)trellis + (size_t)(ot0 + 2u * tgp) * PACKED_W;
    \\
++ ROWS_CHUNK_OPEN ++
    \\  const device uint *wp = wt + (size_t)(c0 + kph) * OT * PACKED_W;
    \\  const threadgroup half *pp = prep + kph * TILE + (lane & 3u) * 4u;
++ ROWS_K_LOOP ++
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint r = 0u; r < uint(ROWS); r++) {
    \\  for (uint o = 0u; o < 2u; o++) {
    \\    float lo = acc[r][o][0];
    \\    float hi = acc[r][o][1];
    \\    lo += simd_shuffle_xor(lo, 1u);
    \\    hi += simd_shuffle_xor(hi, 1u);
    \\    lo += simd_shuffle_xor(lo, 2u);
    \\    hi += simd_shuffle_xor(hi, 2u);
    \\    if ((lane & 3u) == 0u) {
    \\      threadgroup float *pr = tgm + ((r * KPARTS + kph) * TGT + 2u * tgp + o) * 16u + (lane >> 2u);
    \\      pr[0] = exl3_out(lo);
    \\      pr[8] = exl3_out(hi);
    \\    }
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if constexpr (FOLD) {
    \\
++ ROWS_FOLD ++
    \\} else {
    \\  for (uint i = lid; i < uint(ROWS) * TGT * 16u; i += SGS * 32u) {
    \\    const uint r = i / (TGT * 16u);
    \\    const uint c = i - r * TGT * 16u;
    \\    float sum = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) sum += tgm[(r * KPARTS + k) * TGT * 16u + c];
    \\    exl3_store(y + (size_t)(r * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c, sum);
    \\  }
    \\}
;

/// `ROWS_SOURCE` on non-NAX hardware using `simdgroup_matrix<half, 8, 8>` (128 cols/TG, `TGRP = 4`,
/// `KPH = 1`, up to `ROWS_SMAT_MAX = 16` rows in one launch). Each simdgroup owns 2 adjacent
/// 16-wide output tiles (32 cols) and accumulates `MB = ceil(ROWS / 8)` 8-row blocks (`1` for `1..8`,
/// `2` for `9..16`). For `ROWS <= 8` (`FC` constant-folded in metallib), the `mb == 1` path is dead-code
/// eliminated; every row keeps identical sum order across `ROWS = 1..16`.
pub const ROWS_SMAT_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_SMAT_BODY, "PREP_SLOT", "lane");

const ROWS_SMAT_BODY: [:0]const u8 =
    \\constexpr uint SGS = 4u * uint(KPH);
    \\constexpr uint KPARTS = uint(KPH);
    \\constexpr uint TGT = 8u;
    \\constexpr uint PART_F = uint(ROWS) * KPARTS * 128u;
    \\constexpr uint MB = (uint(ROWS) + 7u) / 8u;
    \\
++ ROWS_HEAD ++
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\const uint col0 = sg & 3u;
    \\const uint kslice = sg >> 2u;
    \\const ushort qid = ushort(lane >> 2u);
    \\const ushort fm = (qid & 4u) + ((ushort(lane) >> 1u) & 3u);
    \\const ushort fn = (qid & 2u) * 2u + (ushort(lane) & 1u) * 2u;
    \\const uint g = uint(fm) * 4u + uint(fn >> 1u);
    \\constexpr uint sh[8] = {exl3_lane_sh(N, 0u), exl3_lane_sh(N, 1u), exl3_lane_sh(N, 2u), exl3_lane_sh(N, 3u), exl3_lane_sh(N, 4u), exl3_lane_sh(N, 5u), exl3_lane_sh(N, 6u), exl3_lane_sh(N, 7u)};
    \\const uint r0_0 = min(uint(fn), uint(ROWS) - 1u);
    \\const uint r1_0 = min(uint(fn) + 1u, uint(ROWS) - 1u);
    \\const uint r0_1 = min(8u + uint(fn), uint(ROWS) - 1u);
    \\const uint r1_1 = min(8u + uint(fn) + 1u, uint(ROWS) - 1u);
    \\simdgroup_matrix<float, 8, 8> acc[4][MB];
    \\SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) {
    \\  SMAT_UNROLL for (uint mb = 0u; mb < MB; mb++) acc[nb][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\}
    \\const device uint *wcol = (const device uint *)trellis + ((size_t)tk0 * OT + ot0 + 2u * col0) * PACKED_W;
    \\
++ ROWS_CHUNK_OPEN ++
    \\  const threadgroup half *p00 = prep + r0_0 * uint(CHUNK) + uint(fm);
    \\  const threadgroup half *p01 = prep + r1_0 * uint(CHUNK) + uint(fm);
    \\  const threadgroup half *p10 = (MB > 1u && uint(ROWS) > 8u) ? (prep + r0_1 * uint(CHUNK) + uint(fm)) : p00;
    \\  const threadgroup half *p11 = (MB > 1u && uint(ROWS) > 8u) ? (prep + r1_1 * uint(CHUNK) + uint(fm)) : p01;
    \\  for (uint tk = c0 + (kslice + uint(KPH) - (c0 - tk0) % uint(KPH)) % uint(KPH); tk < c1; tk += 2u * uint(KPH)) {
    \\    if constexpr (EXL3_LANE_FIRST == 0u) {
    \\      exl3_lane_bits<N> merged[2][2];
    \\      #pragma clang loop unroll(full)
    \\      for (uint u = 0u; u < 2u; u++) {
    \\        const device uint *wp = wcol + (size_t)(tk + u * uint(KPH) - tk0) * OT * PACKED_W;
    \\        SMAT_UNROLL for (uint t = 0u; t < 2u; t++) {
    \\          merged[u][t] = exl3_lane<N>(wp + t * PACKED_W, g);
    \\        }
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (uint u = 0u; u < 2u; u++) {
    \\        const uint koff = (tk + u * uint(KPH) - c0) * TILE;
    \\        simdgroup_matrix<half, 8, 8> b0[2];
    \\        b0[0].thread_elements()[0] = p00[koff];
    \\        b0[0].thread_elements()[1] = p01[koff];
    \\        b0[1].thread_elements()[0] = p00[koff + 8u];
    \\        b0[1].thread_elements()[1] = p01[koff + 8u];
    \\        simdgroup_matrix<half, 8, 8> b1[2];
    \\        if constexpr (MB > 1u) {
    \\          if (uint(ROWS) > 8u) {
    \\            b1[0].thread_elements()[0] = p10[koff];
    \\            b1[0].thread_elements()[1] = p11[koff];
    \\            b1[1].thread_elements()[0] = p10[koff + 8u];
    \\            b1[1].thread_elements()[1] = p11[koff + 8u];
    \\          }
    \\        }
    \\        SMAT_UNROLL for (uint t = 0u; t < 2u; t++) {
    \\          simdgroup_matrix<half, 8, 8> a[2][2];
    \\          SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\            const uint2 cw = uint2(exl3_lane_word(merged[u][t], sh[2u * j]), exl3_lane_word(merged[u][t], sh[2u * j + 1u])) & uint2(0xffffu);
    \\            const half2 w = exl3_mma_pairh(cw);
    \\            a[j >> 1u][j & 1u].thread_elements()[0] = w.x;
    \\            a[j >> 1u][j & 1u].thread_elements()[1] = w.y;
    \\          }
    \\          SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) {
    \\            SMAT_UNROLL for (uint nb = 0u; nb < 2u; nb++) simdgroup_multiply_accumulate(acc[2u * t + nb][0], a[nb][kb], b0[kb], acc[2u * t + nb][0]);
    \\          }
    \\          if constexpr (MB > 1u) {
    \\            if (uint(ROWS) > 8u) {
    \\              SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) {
    \\                SMAT_UNROLL for (uint nb = 0u; nb < 2u; nb++) simdgroup_multiply_accumulate(acc[2u * t + nb][1], a[nb][kb], b1[kb], acc[2u * t + nb][1]);
    \\              }
    \\            }
    \\          }
    \\        }
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll(full)
    \\      for (uint u = 0u; u < 2u; u++) {
    \\        const device uint *wp = wcol + (size_t)(tk + u * uint(KPH) - tk0) * OT * PACKED_W;
    \\        const uint koff = (tk + u * uint(KPH) - c0) * TILE;
    \\        simdgroup_matrix<half, 8, 8> b0[2];
    \\        b0[0].thread_elements()[0] = p00[koff];
    \\        b0[0].thread_elements()[1] = p01[koff];
    \\        b0[1].thread_elements()[0] = p00[koff + 8u];
    \\        b0[1].thread_elements()[1] = p01[koff + 8u];
    \\        simdgroup_matrix<half, 8, 8> b1[2];
    \\        if constexpr (MB > 1u) {
    \\          if (uint(ROWS) > 8u) {
    \\            b1[0].thread_elements()[0] = p10[koff];
    \\            b1[0].thread_elements()[1] = p11[koff];
    \\            b1[1].thread_elements()[0] = p10[koff + 8u];
    \\            b1[1].thread_elements()[1] = p11[koff + 8u];
    \\          }
    \\        }
    \\        SMAT_UNROLL for (uint t = 0u; t < 2u; t++) {
    \\          half2 wf[4];
    \\          smat_group<N>(wp + t * PACKED_W, g, wf);
    \\          simdgroup_matrix<half, 8, 8> a[2][2];
    \\          SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\            a[j >> 1u][j & 1u].thread_elements()[0] = wf[j].x;
    \\            a[j >> 1u][j & 1u].thread_elements()[1] = wf[j].y;
    \\          }
    \\          SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) {
    \\            SMAT_UNROLL for (uint nb = 0u; nb < 2u; nb++) simdgroup_multiply_accumulate(acc[2u * t + nb][0], a[nb][kb], b0[kb], acc[2u * t + nb][0]);
    \\          }
    \\          if constexpr (MB > 1u) {
    \\            if (uint(ROWS) > 8u) {
    \\              SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) {
    \\                SMAT_UNROLL for (uint nb = 0u; nb < 2u; nb++) simdgroup_multiply_accumulate(acc[2u * t + nb][1], a[nb][kb], b1[kb], acc[2u * t + nb][1]);
    \\              }
    \\            }
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\SMAT_UNROLL for (uint mb = 0u; mb < MB; mb++) {
    \\  if (mb == 0u || uint(ROWS) > 8u) {
    \\    const uint r0 = mb * 8u + uint(fn);
    \\    const uint r1 = r0 + 1u;
    \\    SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) {
    \\      const uint col = col0 * 32u + nb * 8u + uint(fm);
    \\      const float v0 = acc[nb][mb].thread_elements()[0];
    \\      const float v1 = acc[nb][mb].thread_elements()[1];
    \\      if (r0 < uint(ROWS)) {
    \\        if constexpr (FOLD || KPARTS > 1u) tgm[(r0 * KPARTS + kslice) * 128u + col] = v0;
    \\        else exl3_store(y + (size_t)(r0 * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, exl3_out(v0));
    \\      }
    \\      if (r1 < uint(ROWS)) {
    \\        if constexpr (FOLD || KPARTS > 1u) tgm[(r1 * KPARTS + kslice) * 128u + col] = v1;
    \\        else exl3_store(y + (size_t)(r1 * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, exl3_out(v1));
    \\      }
    \\    }
    \\  }
    \\}
    \\if constexpr (FOLD) {
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float psc = exl3_out(0.08838834764831845f);
    \\
++ ROWS_FOLD ++
    \\} else if constexpr (KPARTS > 1u) {
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint i = lid; i < uint(ROWS) * 128u; i += SGS * 32u) {
    \\    const uint r = i / 128u;
    \\    const uint c = i - r * 128u;
    \\    float sum = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) sum += tgm[(r * KPARTS + k) * 128u + c];
    \\    exl3_store(y + (size_t)(r * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c, exl3_out(sum));
    \\  }
    \\}
;

/// `ROWS_SOURCE` on the matrix units: a simdgroup owns 32 outputs, decodes them into `matmul2d` weight
/// fragments (the NAX GEMM's) and multiplies every k-tile with a 16-row tile holding the prepared rows
/// (rows past ROWS repeat the last row; their sums are never stored), so a row costs no ALU of its own.
/// A threadgroup owns one 128-wide output block; FOLD as in `ROWS_SOURCE`. UNR k-tiles' fragments are read
/// before their MMAs run, in the one-tile walk's order; R32 reads them on 32-bit funnels where they fit.
pub const ROWS_NAX_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_NAX_BODY, "PREP_SLOT", "lane");

const ROWS_NAX_BODY: [:0]const u8 =
    \\static_assert(UNR == 1 || UNR == 2, "unrolled walk is 1 or 2 k-tiles");
    \\constexpr uint SGS = 4u * uint(KPH);
    \\constexpr uint KPARTS = uint(KPH);
    \\constexpr uint TGT = 8u;
    \\constexpr uint PART_F = uint(ROWS) * KPARTS * 128u;
    \\
++ ROWS_HEAD ++
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto destination = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\nax_zero(destination);
    \\const short2 origin = nax_origin(lane);
    \\const uint xrow = min(uint(origin.y), uint(ROWS) - 1u);
    \\const uint xrow8 = min(uint(origin.y) + 8u, uint(ROWS) - 1u);
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\const uint col0 = sg & 3u;
    \\const uint kslice = sg >> 2u;
    \\const device uint *wcol = (const device uint *)trellis + ((size_t)tk0 * OT + ot0 + 2u * col0) * PACKED_W;
    \\
++ ROWS_CHUNK_OPEN ++
    \\  const threadgroup half *pl = prep + xrow * uint(CHUNK) + uint(origin.x);
    \\  const threadgroup half *pl8 = prep + xrow8 * uint(CHUNK) + uint(origin.x);
    \\  for (uint tk = c0 + (kslice + uint(KPH) - (c0 - tk0) % uint(KPH)) % uint(KPH); tk < c1; tk += uint(UNR) * uint(KPH)) {
    \\    nfrag wf[UNR][2];
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < uint(UNR); u++) {
    \\      const device uint *wp = wcol + (size_t)(tk + u * uint(KPH) - tk0) * OT * PACKED_W;
    \\      wf[u][0] = rows_wfrag<N, R32, SW>(wp, lane);
    \\      wf[u][1] = rows_wfrag<N, R32, SW>(wp + PACKED_W, lane);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < uint(UNR); u++) {
    \\      for (short s = 0; s < 8; s++) {
    \\        right[s] = wf[u][0][s];
    \\        right[8 + s] = wf[u][1][s];
    \\      }
    \\      const half4 v = *((const threadgroup half4 *)(pl + (tk + u * uint(KPH) - c0) * TILE));
    \\      const half4 v8 = ROWS > 8 ? *((const threadgroup half4 *)(pl8 + (tk + u * uint(KPH) - c0) * TILE)) : half4(0.0h);
    \\      for (uint c = 0u; c < 4u; c++) {
    \\        left[c] = v[c];
    \\        left[4 + c] = v8[c];
    \\      }
    \\      op.run(left, right, destination);
    \\    }
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint h = 0u; h < (ROWS > 8 ? 2u : 1u); h++) {
    \\  const uint row = uint(origin.y) + 8u * h;
    \\  if (row >= uint(ROWS)) continue;
    \\  for (uint ct = 0u; ct < 2u; ct++) {
    \\    for (uint c = 0u; c < 4u; c++) {
    \\      const uint col = col0 * 32u + ct * 16u + uint(origin.x) + c;
    \\      if constexpr (FOLD || KPARTS > 1u) tgm[(row * KPARTS + kslice) * 128u + col] = destination[ct * 8u + 4u * h + c];
    \\      else exl3_store(y + (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, exl3_out(float(destination[ct * 8u + 4u * h + c])));
    \\    }
    \\  }
    \\}
    \\if constexpr (FOLD) {
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float psc = exl3_out(0.08838834764831845f);
    \\
++ ROWS_FOLD ++
    \\} else if constexpr (KPARTS > 1u) {
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint i = lid; i < uint(ROWS) * 128u; i += SGS * 32u) {
    \\    const uint r = i / 128u;
    \\    const uint c = i - r * 128u;
    \\    float sum = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) sum += tgm[(r * KPARTS + k) * 128u + c];
    \\    exl3_store(y + (size_t)(r * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c, exl3_out(sum));
    \\  }
    \\}
;

const ROWS_PREPPED_HEAD: []const u8 =
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint KT = uint(IDIM) / uint(NSPLIT) / TILE;
    \\threadgroup float tgm[(FOLD || KPARTS > 1u) ? PART_F : 1u];
    \\const uint ot0 = uint(threadgroup_position_in_grid.x) * TGT;
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint tk0 = split * KT;
    \\
;

/// `ROWS_NAX_SOURCE` reading already Hadamard-prepared `[ROWS, IDIM]` f16 rows directly in linear `lane` order
/// (no `suh`, no input H128, no threadgroup prep buffer).
pub const ROWS_NAX_PREPPED_SOURCE: [:0]const u8 =
    \\static_assert(UNR == 1 || UNR == 2, "unrolled walk is 1 or 2 k-tiles");
    \\constexpr uint SGS = 4u * uint(KPH);
    \\constexpr uint KPARTS = uint(KPH);
    \\constexpr uint TGT = 8u;
    \\constexpr uint PART_F = uint(ROWS) * KPARTS * 128u;
    \\
++ ROWS_PREPPED_HEAD ++
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto destination = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\nax_zero(destination);
    \\const short2 origin = nax_origin(lane);
    \\const uint xrow = min(uint(origin.y), uint(ROWS) - 1u);
    \\const uint xrow8 = min(uint(origin.y) + 8u, uint(ROWS) - 1u);
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\const uint col0 = sg & 3u;
    \\const uint kslice = sg >> 2u;
    \\const device uint *wcol = (const device uint *)trellis + ((size_t)tk0 * OT + ot0 + 2u * col0) * PACKED_W;
    \\const device half *pl = (const device half *)x + (size_t)xrow * uint(IDIM) + uint(origin.x);
    \\const device half *pl8 = (const device half *)x + (size_t)xrow8 * uint(IDIM) + uint(origin.x);
    \\for (uint tk = tk0 + kslice; tk < tk0 + KT; tk += uint(UNR) * uint(KPH)) {
    \\  nfrag wf[UNR][2];
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < uint(UNR); u++) {
    \\    const device uint *wp = wcol + (size_t)(tk + u * uint(KPH) - tk0) * OT * PACKED_W;
    \\    wf[u][0] = rows_wfrag<N, R32, SW>(wp, lane);
    \\    wf[u][1] = rows_wfrag<N, R32, SW>(wp + PACKED_W, lane);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < uint(UNR); u++) {
    \\    for (short s = 0; s < 8; s++) {
    \\      right[s] = wf[u][0][s];
    \\      right[8 + s] = wf[u][1][s];
    \\    }
    \\    const half4 v = *((const device half4 *)(pl + (tk + u * uint(KPH)) * TILE));
    \\    const half4 v8 = ROWS > 8 ? *((const device half4 *)(pl8 + (tk + u * uint(KPH)) * TILE)) : half4(0.0h);
    \\    for (uint c = 0u; c < 4u; c++) {
    \\      left[c] = v[c];
    \\      left[4 + c] = v8[c];
    \\    }
    \\    op.run(left, right, destination);
    \\  }
    \\}
    \\for (uint h = 0u; h < (ROWS > 8 ? 2u : 1u); h++) {
    \\  const uint row = uint(origin.y) + 8u * h;
    \\  if (row >= uint(ROWS)) continue;
    \\  for (uint ct = 0u; ct < 2u; ct++) {
    \\    for (uint c = 0u; c < 4u; c++) {
    \\      const uint col = col0 * 32u + ct * 16u + uint(origin.x) + c;
    \\      if constexpr (FOLD || KPARTS > 1u) tgm[(row * KPARTS + kslice) * 128u + col] = destination[ct * 8u + 4u * h + c];
    \\      else exl3_store(y + (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, exl3_out(float(destination[ct * 8u + 4u * h + c])));
    \\    }
    \\  }
    \\}
    \\if constexpr (FOLD) {
    \\  const float psc = exl3_out(0.08838834764831845f);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
++ ROWS_FOLD ++
    \\} else if constexpr (KPARTS > 1u) {
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint i = lid; i < uint(ROWS) * 128u; i += SGS * 32u) {
    \\    const uint r = i / 128u;
    \\    const uint c = i - r * 128u;
    \\    float sum = 0.0f;
    \\    for (uint k = 0u; k < KPARTS; k++) sum += tgm[(r * KPARTS + k) * 128u + c];
    \\    exl3_store(y + (size_t)(r * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c, exl3_out(sum));
    \\  }
    \\}
;

/// Sums a row's k-split partials, then applies the output H128 + svh.
/// Where a finished block of a bank's row lands: bank-major rows, segmented.
const ROWS_FINISH_AT =
    \\device OutT *yr = y + (size_t)g * uint(ROWS) * uint(ODIM) + exl3_seg_at(uint(threadgroup_position_in_grid.y), b, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
;

/// The same block of an unsegmented launch with the banks side by side in each row: `[rows, groups * out]`.
const ROWS_FINISH_AT_ROW_MAJOR =
    \\device OutT *yr = y + ((size_t)threadgroup_position_in_grid.y * uint(GRP) + g) * uint(ODIM) + b;
    \\
;

pub const ROWS_FINISH_SOURCE: [:0]const u8 =
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x) * 128u + lane * 4u;
    \\const uint g = uint(threadgroup_position_in_grid.z);
    \\const uint r = g * uint(ROWS) + uint(threadgroup_position_in_grid.y);
    \\const float4 v = exl3_finish4(part + (size_t)r * uint(NSPLIT) * uint(ODIM) + b, uint(NSPLIT), uint(ODIM), lane);
    \\const float psc = 0.08838834764831845f;
++ ROWS_FINISH_AT ++
    \\for (uint i = 0; i < 4; ++i) yr[i] = OutT(v[i] * psc * float(svh[g * uint(ODIM) + b + i]));
;

/// `ROWS_FINISH_SOURCE` storing each output as its OutT (bf16) rounding into f32 rows (`Mode.thru_bf16`).
pub const ROWS_FINISH_THRU_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_FINISH_SOURCE, "device OutT *yr", "device float *yr");

pub const ROWS_FINISH_ROW_MAJOR_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_FINISH_SOURCE, ROWS_FINISH_AT, ROWS_FINISH_AT_ROW_MAJOR);

/// `ROWS_FINISH_SOURCE` for a one-bank query projection whose `HD`-channel heads leave tail-rotated by `RD`.
pub const ROWS_FINISH_ROPE_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x) * 128u + lane * 4u;
    \\const uint r = uint(threadgroup_position_in_grid.y);
    \\float4 v = exl3_finish4(part + (size_t)r * uint(NSPLIT) * uint(ODIM) + b, uint(NSPLIT), uint(ODIM), lane);
    \\const float psc = 0.08838834764831845f;
    \\for (uint i = 0; i < 4; ++i) v[i] = float(OutT(v[i] * psc * float(svh[b + i])));
    \\const uint ch = b % uint(HD);
    \\if (ch >= uint(HD - RD)) {
    \\  for (uint i = 0; i < 4; i += 2) {
    \\    const float theta = float(pos[r]) * freqs[(ch + i - uint(HD - RD)) / 2u];
    \\    const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\    const float x1 = v[i], x2 = v[i + 1];
    \\    v[i] = x1 * cs - x2 * sn;
    \\    v[i + 1] = x1 * sn + x2 * cs;
    \\  }
    \\}
    \\device OutT *yr = y + (size_t)r * uint(ODIM) + b;
    \\for (uint i = 0; i < 4; ++i) yr[i] = OutT(v[i]);
;

/// `ROWS_FINISH_SOURCE` of a one-bank launch whose row `y` leaves as HC streams: stream i is
/// `fma(post[i], y, sum over j of fma(comb[j][i], x[j], acc))` rounded to OutT, `y` rounded to OutT first.
pub const ROWS_FINISH_EXPAND_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x) * 128u + lane;
    \\const uint r = uint(threadgroup_position_in_grid.y);
    \\float4 v = 0.0f;
    \\for (uint s = 0u; s < uint(NSPLIT); s++) {
    \\  const device float *p = part + (size_t)(r * uint(NSPLIT) + s) * uint(ODIM) + b;
    \\  v += float4(p[0], p[32], p[64], p[96]);
    \\}
    \\v = exl3_h128(v, lane);
    \\const float psc = 0.08838834764831845f;
    \\const size_t row = (size_t)r * uint(HC);
    \\for (uint q = 0u; q < 4u; q++) {
    \\  const uint col = b + 32u * q;
    \\  const float yv = float(OutT(v[q] * psc * float(svh[col])));
    \\  float sv[HC];
    \\  for (uint j = 0u; j < uint(HC); j++) sv[j] = float(x[(row + j) * uint(ODIM) + col]);
    \\  for (uint i = 0u; i < uint(HC); i++) {
    \\    float acc = 0.0f;
    \\    for (uint j = 0u; j < uint(HC); j++) acc = metal::fma(comb[(row + j) * uint(HC) + i], sv[j], acc);
    \\    y[(row + i) * uint(ODIM) + col] = OutT(metal::fma(post[row + i], yv, acc));
    \\  }
    \\}
;

/// `ROWS_FINISH_SOURCE` for a stacked launch whose first NORM columns leave rms-normed with `w`, one threadgroup a
/// row. The norm is MLX's `rms_single_row` on the finished row, sum for sum: a thread squares four neighbours with a
/// fused multiply-add (as MLX's compiled kernel does: f32 outputs show the ulp), a simdgroup sums its 128 columns,
/// simdgroup 0 the simdgroups', and an output is `w * OutT(x * inv)`.
pub const ROWS_FINISH_RMS_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint r = uint(threadgroup_position_in_grid.y);
    \\threadgroup float fin[NORM];
    \\threadgroup float sums[32];
    \\threadgroup float inv_mean[1];
    \\const uint b = sg * 128u + lane;
    \\const bool normed = sg * 128u < uint(NORM);
    \\float4 v = 0.0f;
    \\for (uint s = 0u; s < uint(NSPLIT); s++) {
    \\  const device float *p = part + (size_t)(r * uint(NSPLIT) + s) * uint(ODIM) + b;
    \\  v += float4(p[0], p[32], p[64], p[96]);
    \\}
    \\v = exl3_h128(v, lane);
    \\const float psc = 0.08838834764831845f;
    \\const OutT o0 = OutT(v.x * psc * float(svh[b]));
    \\const OutT o1 = OutT(v.y * psc * float(svh[b + 32u]));
    \\const OutT o2 = OutT(v.z * psc * float(svh[b + 64u]));
    \\const OutT o3 = OutT(v.w * psc * float(svh[b + 96u]));
    \\if (normed) {
    \\  fin[b] = float(o0);
    \\  fin[b + 32u] = float(o1);
    \\  fin[b + 64u] = float(o2);
    \\  fin[b + 96u] = float(o3);
    \\} else {
    \\  device OutT *yr = y + exl3_seg_at(r, b, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\  yr[0] = o0;
    \\  yr[32] = o1;
    \\  yr[64] = o2;
    \\  yr[96] = o3;
    \\}
    \\if (sg == 0u) sums[lane] = 0.0f;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float tx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\float acc = 0.0f;
    \\if (normed) {
    \\  for (int i = 0; i < 4; i++) {
    \\    tx[i] = fin[sg * 128u + lane * 4u + uint(i)];
    \\    acc = metal::fma(tx[i], tx[i], acc);
    \\  }
    \\}
    \\acc = simd_sum(acc);
    \\if (lane == 0u && normed) sums[sg] = acc;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  acc = simd_sum(sums[lane]);
    \\  if (lane == 0u) inv_mean[0] = metal::precise::rsqrt(acc / uint(NORM) + eps[0]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (normed) {
    \\  const uint c0 = sg * 128u + lane * 4u;
    \\  device OutT *yr = y + exl3_seg_at(r, c0, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\  for (int i = 0; i < 4; i++) yr[i] = w[c0 + uint(i)] * OutT(tx[i] * inv_mean[0]);
    \\}
;

pub const ROWS_RING_HELPERS: [:0]const u8 = ROWS_HELPERS ++
    \\static inline float exl3_round_scale(float v) {
    \\  uint b = as_type<uint>(v);
    \\  int e = int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
    \\  return as_type<float>(uint(clamp(e + 127, 1, 254)) << 23);
    \\}
    \\static inline float exl3_round_e4m3(float v) {
    \\  if (v == 0.0f) return 0.0f;
    \\  int e = max(int((as_type<uint>(v) >> 23) & 0xFFu) - 127, -6);
    \\  float step = as_type<float>(uint(e - 3 + 127) << 23);
    \\  return min(rint(v / step) * step, 448.0f);
    \\}
    \\static inline float exl3_qat_scale0(float amax) {
    \\  return exl3_round_scale(max(amax, 1e-4f) * (1.0f / 448.0f));
    \\}
    \\static inline float exl3_qat_round0(float v, float s) {
    \\  const float t = clamp(precise::divide(v, s), -448.0f, 448.0f);
    \\  return copysign(exl3_round_e4m3(fabs(t)), t) * s;
    \\}
;

/// `ROWS_FINISH_RMS_SOURCE` for a 2-segment `[NORM, KV_D]` attention input (`wq_a` + `wkv`) that also applies
/// `kv_norm` + tail RoPE + optional fp8 QAT on the `KV_D` segment in the idle simdgroups and copies unchanged rows
/// of `ring` into `rout` in parallel threadgroups, eliminating the `ropeKvRing` barrier and DRAM roundtrip.
const ROWS_FINISH_RMS_RING_BODY: [:0]const u8 =
    \\threadgroup float sums[32];
    \\threadgroup float ksums[32];
    \\threadgroup float inv_mean[1];
    \\threadgroup float kinv[1];
    \\const uint b = sg * 128u + lane * 4u;
    \\const bool normed = sg * 128u < uint(NORM);
    \\constexpr uint Q_SGS = uint(NORM) / 128u;
    \\const uint ksg = sg - Q_SGS;
    \\const float4 v = exl3_finish4(part + (size_t)r * uint(NSPLIT) * uint(ODIM) + b, uint(NSPLIT), uint(ODIM), lane);
    \\const float psc = 0.08838834764831845f;
    \\float4 tx;
    \\float acc = 0.0f;
    \\for (uint i = 0; i < 4; ++i) {
    \\  tx[i] = float(OutT(v[i] * psc * float(svh[b + i])));
    \\  acc = metal::fma(tx[i], tx[i], acc);
    \\}
    \\acc = simd_sum(acc);
    \\if (lane == 0u) {
    \\  if (normed) sums[sg] = acc;
    \\  else ksums[ksg] = acc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float s = simd_sum(lane < Q_SGS ? sums[lane] : 0.0f);
    \\  if (lane == 0u) inv_mean[0] = metal::precise::rsqrt(s / uint(NORM) + eps[0]);
    \\} else if (sg == Q_SGS) {
    \\  const float s = simd_sum(lane < uint(KV_D) / 128u ? ksums[lane] : 0.0f);
    \\  if (lane == 0u) kinv[0] = metal::precise::rsqrt(s / float(KV_D) + eps[0]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (normed) {
    \\  const uint c0 = sg * 128u + lane * 4u;
    \\  device OutT *qr = qout + (size_t)r * uint(NORM) + c0;
    \\  for (int i = 0; i < 4; i++) qr[i] = w[c0 + uint(i)] * OutT(tx[i] * inv_mean[0]);
    \\} else {
    \\  const uint kt = ksg * 32u + lane;
    \\  const float inv = kinv[0];
    \\  float kv[4];
    \\  for (int i = 0; i < 4; i++) kv[i] = float(kw[kt * 4u + uint(i)] * OutT(tx[i] * inv));
    \\  constexpr uint KHEAD = uint(KV_D - RD);
    \\  for (int i = 0; i < 4; i += 2) {
    \\    const uint idx = kt * 4u + uint(i);
    \\    if (idx >= KHEAD) {
    \\      const float theta = float(pos[r]) * freqs[(idx - KHEAD) >> 1u];
    \\      const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\      const float x1 = kv[i], x2 = kv[i + 1];
    \\      kv[i] = float(OutT(x1 * cs - x2 * sn));
    \\      kv[i + 1] = float(OutT(x1 * sn + x2 * cs));
    \\    }
    \\  }
    \\  if (QAT != 0) {
    \\    float amax = 0.0f;
    \\    for (int i = 0; i < 4; i++) amax = metal::max(amax, metal::abs(kv[i]));
    \\    for (ushort m = 4; m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
    \\    const float sc = exl3_qat_scale0(amax);
    \\    for (int i = 0; i < 4; i++) kv[i] = exl3_qat_round0(kv[i], sc);
    \\  }
    \\  device OutT *dst = rout + (size_t)(int(pos[r]) % cap) * uint(KV_D) + kt * 4u;
    \\  for (int i = 0; i < 4; i++) dst[i] = OutT(kv[i]);
    \\}
;

pub const ROWS_FINISH_RMS_RING_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint tgid = uint(threadgroup_position_in_grid.x);
    \\const int cap = ring_shape[0];
    \\if (tgid >= uint(ROWS)) {
    \\  constexpr uint U = uint(KV_D) * sizeof(OutT) / 16u;
    \\  const uint u = (tgid - uint(ROWS)) * uint(threads_per_threadgroup.x) + uint(thread_position_in_threadgroup.x);
    \\  if (u >= uint(cap) * U) return;
    \\  if ((int(u / U) + cap - int(pos[0]) % cap) % cap < int(ROWS)) return;
    \\  ((device metal::uint4 *)rout)[u] = ((const device metal::uint4 *)ring)[u];
    \\  return;
    \\}
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint r = tgid;
    \\
++ ROWS_FINISH_RMS_RING_BODY;

/// In-place variant of `ROWS_FINISH_RMS_RING_SOURCE`: writes `ROWS` rows directly into `rout` (the owned KV ring)
/// with no `ring` read and no copy threadgroups.
pub const ROWS_FINISH_RMS_RING_IP_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint r = uint(threadgroup_position_in_grid.x);
    \\const int cap = int(CAP);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\
++ ROWS_FINISH_RMS_RING_BODY;

pub const ROWS_NAX_ROPE_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_NAX_SOURCE, ROWS_FOLD, ROWS_FOLD_ROPE);

/// `ROWS_FINISH_RMS_SOURCE` of a launch through bf16 (`Mode.thru_bf16`): each finished output rounded to bf16 and widened,
/// the norm in f32 over `w` widened as stored, the rows f32 (OutT): the through launch, then MLX's f32 rms norm.
pub const ROWS_FINISH_RMS_THRU_SOURCE: [:0]const u8 = blk: {
    var t: []const u8 = ROWS_FINISH_RMS_SOURCE;
    for ([_][]const u8{ "o0", "o1", "o2", "o3" }) |o| t = src_f16.metalReplaceFound(t, "const OutT " ++ o ++ " = OutT(", "const float " ++ o ++ " = THRU_BF16(");
    t = src_f16.metalReplaceFound(t, "yr[i] = w[c0 + uint(i)] * OutT(tx[i] * inv_mean[0]);", "yr[i] = float(w[c0 + uint(i)]) * (tx[i] * inv_mean[0]);");
    break :blk src_f16.metalReplaceFound(t, "#pragma clang fp contract(off)\n", "#pragma clang fp contract(off)\n#define THRU_BF16(v) float(bfloat16_t(v))\n");
};

pub const PROJECT_ROWS_MAX: c_int = policy.PROJECT_ROWS_MAX;

/// The legacy BF16 NAX kernel (`ROWS_NAX_SOURCE`) runs one 16-row MMA tile, serving up to 16 rows in one launch.
pub const ROWS_NAX_BF16_MAX: c_int = policy.ROWS_NAX_BF16_MAX;

/// The SIMD `simdgroup_matrix<half,8,8>` kernel (`ROWS_SMAT_SOURCE`) serves up to 16 rows in one launch.
pub const ROWS_SMAT_MAX: c_int = policy.ROWS_SMAT_MAX;

/// Maximum joined decode rows served on NAX hardware (`1..16` BF16 NAX tile, `17..32` INT8 NAX row-32 or 2x16 BF16 fallback).
pub const NAX_ROWS_MAX: c_int = policy.NAX_ROWS_MAX;

/// Maximum rows a single launch with geometry `g` serves without row chunking.
pub fn geomRowsMax(g: RowsGeom) c_int {
    return policy.geomRowsMax(g);
}

/// How a multi-row launch is built, per call.
pub const Mode = policy.RowsMode;

/// The most rows whose dense trellis arithmetic matches a 1-row decode step bit-for-bit (`16` NAX, `8` SIMD).
pub fn exactRowsMax() c_int {
    return policy.exactRowsMax(device.current(), .{ .gemm_nax_failed = kernels.gemm_nax_failed });
}

/// The most rows a multi-row launch serves in `mode`.
pub fn rowsMax(mode: Mode) c_int {
    return policy.rowsMax(mode, device.current(), .{ .gemm_nax_failed = kernels.gemm_nax_failed });
}

/// One multi-row launch: `tgrp` output tile pairs per threadgroup, `kph` simdgroups per pair over its k
/// range, `nsplit` threadgroups over the k dim, `chunk` halves per row staged at a time. `nax` launches
/// `ROWS_NAX_SOURCE`, whose threadgroup is always tgrp 4, kph 1; its `unr` (kph 1 only), `r32` and `sw` (n96: the four
/// words a lane's windows span, loaded once) change how the fragments are read, never a byte.
pub const RowsGeom = policy.RowsGeom;
const NaxSplit = policy.NaxSplit;

/// What a launch reads in place of finished input rows: the partials of the launch before it, `xsplit` k-split parts a
/// row of `xodim` columns a bank, finished to `xdt`. `xsplit` 0: plain rows.
pub const Pending = struct { xsplit: c_int = 0, xodim: c_int = 0, xdt: mlx.mlx_dtype = .float32 };

const RowsKey = struct { in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: u32, in_dt: mlx.mlx_dtype = .bfloat16, out_dt: mlx.mlx_dtype, bounds: [3]c_int, geom: RowsGeom, pend: Pending = .{}, thru: bool = false, ot_stride: c_int = 0, ot_lo: c_int = 0 };

const RowsFinishKey = struct { out_dim: c_int, rows: c_int, groups: c_int, nsplit: c_int, out_dt: mlx.mlx_dtype, bounds: [3]c_int, thru: bool = false };

/// DeepSeek's trunk alone holds a dozen shapes at each of a decode and a verify width, so a smaller cache thrashes.
var rows_cfgs: kernel_src.CfgCache(RowsKey, 64) = .{};

var rows_finish_cfgs: kernel_src.CfgCache(RowsFinishKey, 256) = .{};

var rows_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_smat_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_nax_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_pend_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_smat_pend_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_nax_pend_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_finish_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// Joined rows of a batch (`trunk.joinedRows`): a NAX or SMAT launch of any row total runs one of two pipelines, compiled at
/// eight rows or the cap's and their chunk, its kernel reading the row count off its input, so a total no warm met
/// compiles nothing. On both arms the k walk never depends on the row count (`rowsLaunch`), so a row keeps its bits.
pub var dyn_rows: bool = false;

var rows_smat_dyn_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_nax_dyn_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_finish_dyn_kernel: ?mlx.mlx_fast_metal_kernel = null;

var rows_dyn_cfgs: kernel_src.CfgCache(RowsKey, 64) = .{};

var rows_finish_dyn_cfgs: kernel_src.CfgCache(RowsFinishKey, 64) = .{};

/// `src` with its row count `RN`, read at run time as `rn`; the threadgroup arrays keep the compiled ROWS (the cap).
fn dynRowsSource(comptime src: []const u8, comptime rn: []const u8) [:0]const u8 {
    comptime {
        var t: []const u8 = src_f16.metalReplaceFound(src, "uint(ROWS)", "RN");
        // Past eight rows is decided at compile time on an eight-row pipeline, at run time on the cap's.
        if (std.mem.indexOf(u8, t, "ROWS > 8") != null) t = src_f16.metalReplaceFound(t, "ROWS > 8", "(ROWS > 8 && RN > 8u)");
        for ([_][]const u8{ "PREP_F", "PART_F" }) |f| {
            if (std.mem.indexOf(u8, t, "constexpr uint " ++ f ++ " = RN") != null)
                t = src_f16.metalReplaceFound(t, "constexpr uint " ++ f ++ " = RN", "constexpr uint " ++ f ++ " = uint(ROWS)");
        }
        if (std.mem.indexOf(u8, t, "constexpr uint MB = (RN + 7u) / 8u;") != null)
            t = src_f16.metalReplaceFound(t, "constexpr uint MB = (RN + 7u) / 8u;", "constexpr uint MB = (uint(ROWS) + 7u) / 8u;");
        return "const uint RN = " ++ rn ++ ";\n" ++ t;
    }
}

pub const ROWS_NAX_DYN_SOURCE: [:0]const u8 = dynRowsSource(ROWS_NAX_SOURCE, "uint(x_shape[0]) / uint(GROUPS)");

pub const ROWS_SMAT_DYN_SOURCE: [:0]const u8 = dynRowsSource(ROWS_SMAT_SOURCE, "uint(x_shape[0]) / uint(GROUPS)");

pub const ROWS_FINISH_DYN_SOURCE: [:0]const u8 = dynRowsSource(ROWS_FINISH_SOURCE, "uint(threadgroups_per_grid.y)");

/// The rows a dynamic-rows launch of `rows` compiles at: eight or the 16-row BF16 NAX cap, so a small total keeps a wide chunk.
fn dynCap(rows: c_int) c_int {
    return if (rows <= 8) 8 else ROWS_NAX_BF16_MAX;
}

/// The geometry a dynamic-rows launch compiles at: `g`'s, staged at its cap's chunk.
fn dynGeom(l: RowsLaunch, g: RowsGeom) RowsGeom {
    var d = g;
    d.chunk = rowsChunk(l.in_dim, dynCap(l.rows), g.nsplit);
    return d;
}

/// How many template sets a dynamic-rows launch of this shape compiles over every row total: one a cap.
fn dynTemplates(in_dim: c_int, out_dim: c_int, groups: c_int, n: u32, mode: Mode, expected: NaxSplit) !usize {
    const Set = struct { cap: c_int, geom: RowsGeom };
    var seen: [@intCast(ROWS_NAX_BF16_MAX)]Set = undefined;
    var count: usize = 0;
    for (1..@as(usize, @intCast(ROWS_NAX_BF16_MAX)) + 1) |rows| {
        const l: RowsLaunch = .{ .in_dim = in_dim, .out_dim = out_dim, .rows = @intCast(rows), .groups = groups, .n = n, .out_dt = .bfloat16 };
        const d: Set = .{ .cap = dynCap(l.rows), .geom = dynGeom(l, rowsGeometry(in_dim, out_dim, @intCast(rows), groups, @intCast(l.n), mode)) };
        try std.testing.expectEqual(expected, NaxSplit{ .kph = d.geom.kph, .nsplit = d.geom.nsplit });
        for (seen[0..count]) |x| {
            if (std.meta.eql(x, d)) break;
        } else {
            seen[count] = d;
            count += 1;
        }
    }
    return count;
}

/// Whether `launchRowsDyn` serves `l` under `g` on codebook `cb` (`sushi_exl3_rows_{nax,smat}_dyn_scalar`).
pub fn dynRowsFits(l: RowsLaunch, g: RowsGeom, cb: exl3.Codebook) bool {
    if (l.thru or cb == .pair1 or l.rows < 1 or l.rows > ROWS_NAX_BF16_MAX) return false;
    const fold = rowsFolds(g);
    if (l.xDt() == .float32 or (fold and l.out_dt == .float32)) return false;
    if (g.nax) return g.tgrp == 4 and g.unr == 2 and (g.kph == 1 or g.kph == 2 or g.kph == 4);
    if (g.smat) return g.tgrp == 4 and g.kph == 1;
    return false;
}

fn launchRowsDyn(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, bounds: [3]c_int) !mlx.mlx_array {
    const d = dynGeom(l, g);
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = d };
    const cfg = rows_dyn_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(l, d, bounds, .{}, dynCap(l.rows), false);
        rows_dyn_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = if (g.nax)
        try kernel_src.codebookKernelWith(&rows_nax_dyn_kernel, "sushi_exl3_rows_nax_dyn", &ROWS_INS, &.{"y"}, ROWS_NAX_DYN_SOURCE, ROWS_NAX_FRAGS)
    else
        try kernel_src.codebookKernelWith(&rows_smat_dyn_kernel, "sushi_exl3_rows_smat_dyn", &ROWS_INS, &.{"y"}, ROWS_SMAT_DYN_SOURCE, ROWS_SMAT_FRAGS);
    const ov = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (rowsFolds(d)) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    const fkey = RowsFinishKey{ .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .nsplit = d.nsplit, .out_dt = l.out_dt, .bounds = bounds };
    const fcfg = rows_finish_dyn_cfgs.get(fkey) orelse blk: {
        const c = try buildFinishCfg(l, d.nsplit, bounds, dynCap(l.rows));
        rows_finish_dyn_cfgs.put(fkey, c);
        break :blk c;
    };
    const fk = try kernels.getNamedKernel(&rows_finish_dyn_kernel, "sushi_exl3_rows_finish_dyn", &.{ "part", "svh" }, &.{"y"}, ROWS_FINISH_DYN_SOURCE, ROWS_HELPERS);
    const fv = try kernels.applyOuts(s, fk, &.{ y, svh }, fcfg, 1);
    defer _ = mlx.mlx_vector_array_free(fv);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, fv, 0));
    return out;
}

const RowsFinishRmsKey = struct { out_dim: c_int, rows: c_int, nsplit: c_int, out_dt: mlx.mlx_dtype, bounds: [3]c_int, norm: c_int, thru: bool = false };

/// A stacked shape at each of its decode widths.
var rows_finish_rms_cfgs: kernel_src.CfgCache(RowsFinishRmsKey, 64) = .{};

var rows_finish_rms_kernel: ?mlx.mlx_fast_metal_kernel = null;

var rows_finish_rms_thru_kernel: ?mlx.mlx_fast_metal_kernel = null;

const RowsFinishRmsRingKey = struct { out_dim: c_int, rows: c_int, nsplit: c_int, out_dt: mlx.mlx_dtype, norm: c_int, kv_dim: c_int, rd: c_int, qat: bool, cap: c_int };

var rows_finish_rms_ring_cfgs: kernel_src.CfgCache(RowsFinishRmsRingKey, 32) = .{};

var rows_finish_rms_ring_kernel: ?mlx.mlx_fast_metal_kernel = null;

var rows_finish_rms_ring_ip_cfgs: kernel_src.CfgCache(RowsFinishRmsRingKey, 32) = .{};

var rows_finish_rms_ring_ip_kernel: ?mlx.mlx_fast_metal_kernel = null;

const RowsNaxRopeKey = struct { base: RowsKey, hd: c_int, rd: c_int };

var rows_nax_rope_cfgs: kernel_src.CfgCache(RowsNaxRopeKey, 128) = .{};

var rows_nax_rope_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

const RowsFinishRopeKey = struct { out_dim: c_int, rows: c_int, nsplit: c_int, out_dt: mlx.mlx_dtype, hd: c_int, rd: c_int };

var rows_finish_rope_cfgs: kernel_src.CfgCache(RowsFinishRopeKey, 64) = .{};

var rows_finish_rope_kernel: ?mlx.mlx_fast_metal_kernel = null;

const ROWS_ROPE_INS = [_][*:0]const u8{ "x", "trellis", "suh", "svh", "freqs", "pos" };

const RowsFinishExpandKey = struct { out_dim: c_int, rows: c_int, nsplit: c_int, out_dt: mlx.mlx_dtype, hc: c_int };

var rows_finish_expand_cfgs: kernel_src.CfgCache(RowsFinishExpandKey, 64) = .{};

var rows_finish_expand_kernel: ?mlx.mlx_fast_metal_kernel = null;

var rows_finish_row_major_cfgs: kernel_src.CfgCache(RowsFinishKey, 64) = .{};

var rows_finish_row_major_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub const ROWS_INS = [_][*:0]const u8{ "x", "trellis", "suh", "svh" };

pub const ROWS_NAX_FRAGS: [:0]const u8 = src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS ++ ROWS_HELPERS ++ W32_FRAGS;

pub const ROWS_SMAT_FRAGS: [:0]const u8 = src_f16.GEMM_SIMDMAT_FRAGS ++ ROWS_HELPERS;

/// `rows_wfrag` delegates to `nax_wfrag_k`, which now carries all branchless funnel fast paths across n16..n128.
const W32_FRAGS: [:0]const u8 =
    \\template<uint N, uint R32, uint SW>
    \\__attribute__((always_inline)) static inline nfrag rows_wfrag(const device uint *words, uint lane) {
    \\  return nax_wfrag_k<N>(words, lane);
    \\}
    \\
;

const ROWS_PEND_INS = ROWS_INS ++ [_][*:0]const u8{"xsvh"};

pub const ROWS_PEND_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_SOURCE, ROWS_X_PLAIN, ROWS_X_PENDING);

pub const ROWS_SMAT_PEND_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_SMAT_SOURCE, ROWS_X_PLAIN, ROWS_X_PENDING);

pub const ROWS_NAX_PEND_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_NAX_SOURCE, ROWS_X_PLAIN, ROWS_X_PENDING);

/// `rowsKernel` for a launch whose input is another launch's partials (`Pending`).
pub fn rowsPendKernel(g: RowsGeom) !mlx.mlx_fast_metal_kernel {
    if (g.nax) return kernel_src.codebookKernelWith(&rows_nax_pend_kernel, "sushi_exl3_rows_nax_pend", &ROWS_PEND_INS, &.{"y"}, ROWS_NAX_PEND_SOURCE, ROWS_NAX_FRAGS);
    if (g.smat) return kernel_src.codebookKernelWith(&rows_smat_pend_kernel, "sushi_exl3_rows_smat_pend", &ROWS_PEND_INS, &.{"y"}, ROWS_SMAT_PEND_SOURCE, ROWS_SMAT_FRAGS);
    return kernel_src.codebookKernelWith(&rows_pend_kernel, "sushi_exl3_rows_pend", &ROWS_PEND_INS, &.{"y"}, ROWS_PEND_SOURCE, ROWS_HELPERS);
}

pub const ROWS_THRU_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_SOURCE, ROWS_X_PLAIN, ROWS_X_THRU);

pub const ROWS_SMAT_THRU_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_SMAT_SOURCE, ROWS_X_PLAIN, ROWS_X_THRU);

pub const ROWS_NAX_THRU_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(ROWS_NAX_SOURCE, ROWS_X_PLAIN, ROWS_X_THRU);

var rows_thru_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_smat_thru_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_nax_thru_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_finish_thru_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `rowsKernel` for a launch through bf16 (`Mode.thru_bf16`): f32 rows rounded where they are read. A folding launch
/// stores its outputs as OutT, bf16, into its f32 rows.
pub fn rowsThruKernel(g: RowsGeom) !mlx.mlx_fast_metal_kernel {
    if (g.nax) return kernel_src.codebookKernelWith(&rows_nax_thru_kernel, "sushi_exl3_rows_nax_thru", &ROWS_INS, &.{"y"}, ROWS_NAX_THRU_SOURCE, ROWS_NAX_FRAGS);
    if (g.smat) return kernel_src.codebookKernelWith(&rows_smat_thru_kernel, "sushi_exl3_rows_smat_thru", &ROWS_INS, &.{"y"}, ROWS_SMAT_THRU_SOURCE, ROWS_SMAT_FRAGS);
    return kernel_src.codebookKernelWith(&rows_thru_kernel, "sushi_exl3_rows_thru", &ROWS_INS, &.{"y"}, ROWS_THRU_SOURCE, ROWS_HELPERS);
}

/// A counted launch's stores: a partial by a relaxed device atomic, which the block's last threadgroup reads back; a
/// finished output as its output's type (`exl3_fin`), or by an atomic where the launch's last reads it back. The
/// SwiGLU is MLX's ops': its Sigmoid functor, then `(g · σ(g)) · u` with no fma contraction.
pub const COUNTED_STORE: [:0]const u8 =
    \\static inline void exl3_store_part(device float *p, float v) { metal::atomic_store_explicit((device metal::atomic_float *)p, v, metal::memory_order_relaxed); }
    \\template <typename T, typename V> static inline void exl3_fin(device T *p, V v) { *p = T(v); }
    \\template <typename V> static inline void exl3_fin_atomic(device float *p, V v) { exl3_store_part(p, float(v)); }
    \\static inline float exl3_sigmoid(float x) {
    \\  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    \\  return (x < 0) ? y : 1 - y;
    \\}
    \\static inline float exl3_swiglu(float g, float u) {
    \\  #pragma clang fp contract(off)
    \\  const float a = g * exl3_sigmoid(g);
    \\  return a * u;
    \\}
    \\
;

/// A counted launch's count-in: every threadgroup counts itself in at its 128-wide output block's counter in the
/// counter page `ctr`, fenced at device scope either side; all but the block's last of `ARRIVALS` return.
const COUNTED_ENTER: [:0]const u8 =
    \\  constexpr uint BT = 128u / (TGT * TILE);
    \\  threadgroup bool t_last[1];
    \\  const uint blk = uint(threadgroup_position_in_grid.x) / BT;
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\  threadgroup_barrier(mem_flags::mem_device);
    \\  if (lid == 0u) {
    \\    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\    t_last[0] = metal::atomic_fetch_add_explicit((device metal::atomic_uint *)ctr + blk, 1u, metal::memory_order_relaxed) == ARRIVALS - 1u;
    \\    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (!t_last[0]) return;
    \\  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\
;

/// The block's partials at `PB` [ROWS · NSPLIT, ODIM] summed into `tgm` [ROWS, 128] as `ROWS_FINISH_SOURCE` sums
/// them: a thread a column, its parts in order. A thread loads the parts of all its columns before it sums any, while
/// they fit 96 registers.
const COUNTED_SUM: [:0]const u8 =
    \\  {
    \\    constexpr uint TT = SGS * 32u;
    \\    constexpr uint PER = (uint(ROWS) * 128u + TT - 1u) / TT;
    \\    constexpr uint BATCH = PER * uint(NSPLIT) <= 96u ? PER : 1u;
    \\    for (uint k0 = 0u; k0 < PER; k0 += BATCH) {
    \\      float pv[BATCH][NSPLIT];
    \\      #pragma clang loop unroll(full)
    \\      for (uint k = 0u; k < BATCH; k++) {
    \\        const uint i = lid + (k0 + k) * TT;
    \\        if (i < uint(ROWS) * 128u) {
    \\          const uint r = i / 128u;
    \\          device metal::atomic_float *p = (device metal::atomic_float *)PB + (size_t)r * uint(NSPLIT) * uint(ODIM) + blk * 128u + (i - r * 128u);
    \\          #pragma clang loop unroll(full)
    \\          for (uint s = 0u; s < uint(NSPLIT); s++) pv[k][s] = metal::atomic_load_explicit(p + (size_t)s * uint(ODIM), metal::memory_order_relaxed);
    \\        }
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (uint k = 0u; k < BATCH; k++) {
    \\        const uint i = lid + (k0 + k) * TT;
    \\        if (i < uint(ROWS) * 128u) {
    \\          float acc = 0.0f;
    \\          #pragma clang loop unroll(full)
    \\          for (uint s = 0u; s < uint(NSPLIT); s++) acc += pv[k][s];
    \\          tgm[i] = acc;
    \\        }
    \\      }
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const uint b = blk * 128u + lane;
    \\
;

/// A one-bank block's finish into `fin` [ROWS, ODIM] (segmented by `SB1..SB3`, reducing to row-major when
/// `SB1 == SB2 == SB3 == ODIM`): a simdgroup a row takes the block's H128 and `psc · svh`, each output rounded
/// to OutT, as `ROWS_FINISH_SOURCE` finishes it; the block's counter goes back to zero.
const COUNTED_FIN: [:0]const u8 =
    \\  for (uint r = sg; r < uint(ROWS); r += SGS) {
    \\    const threadgroup float *pr = tgm + r * 128u + lane;
    \\    const float4 v = exl3_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\    const auto yr = fin + exl3_seg_at(r, b, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
    \\    exl3_fin(yr, OutT(v.x * psc * float(svh[b])));
    \\    exl3_fin(yr + 32u, OutT(v.y * psc * float(svh[b + 32u])));
    \\    exl3_fin(yr + 64u, OutT(v.z * psc * float(svh[b + 64u])));
    \\    exl3_fin(yr + 96u, OutT(v.w * psc * float(svh[b + 96u])));
    \\  }
    \\  if (lid == 0u) metal::atomic_store_explicit((device metal::atomic_uint *)ctr + blk, 0u, metal::memory_order_relaxed);
    \\
;

/// After its block, the launch's last block to finish (its counter `ctr[ODIM / 128]`) rms-norms each finished row
/// over `w` with `eps[0]` as `ROWS_FINISH_RMS_THRU_SOURCE` does: a virtual simdgroup a (row, 128-column block) squares
/// four neighbours a lane by fma and takes their `simd_sum`, a simdgroup a row the blocks' sums, `rsqrt` of the mean
/// plus eps; an output is `w · (x · inv)`. Every row at once: a simdgroup loads all its blocks before it sums any.
const COUNTED_NORM: [:0]const u8 =
    \\  {
    \\    #pragma clang fp contract(off)
    \\    constexpr uint NB = uint(ODIM) / 128u;
    \\    constexpr uint PAIRS = uint(ROWS) * NB;
    \\    constexpr uint PP = (PAIRS + SGS - 1u) / SGS;
    \\    static_assert(NB <= 32u, "a row's block sums are one simdgroup's lanes");
    \\    threadgroup float t_sums[uint(ROWS) * 32u];
    \\    threadgroup float t_inv[ROWS];
    \\    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\    threadgroup_barrier(mem_flags::mem_device);
    \\    if (lid == 0u) {
    \\      metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\      t_last[0] = metal::atomic_fetch_add_explicit((device metal::atomic_uint *)ctr + NB, 1u, metal::memory_order_relaxed) == NB - 1u;
    \\      metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (!t_last[0]) return;
    \\    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
    \\    for (uint i = lid; i < uint(ROWS) * 32u; i += SGS * 32u) t_sums[i] = 0.0f;
    \\    float tx[PP][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint k = 0u; k < PP; k++) {
    \\      const uint p = sg + k * SGS;
    \\      if (p < PAIRS) {
    \\        device metal::atomic_float *fp = (device metal::atomic_float *)fin + (size_t)(p / NB) * uint(ODIM) + (p % NB) * 128u + lane * 4u;
    \\        for (int i = 0; i < 4; i++) tx[k][i] = metal::atomic_load_explicit(fp + i, metal::memory_order_relaxed);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for (uint k = 0u; k < PP; k++) {
    \\      const uint p = sg + k * SGS;
    \\      if (p < PAIRS) {
    \\        float acc = 0.0f;
    \\        for (int i = 0; i < 4; i++) acc = metal::fma(tx[k][i], tx[k][i], acc);
    \\        acc = simd_sum(acc);
    \\        if (lane == 0u) t_sums[(p / NB) * 32u + p % NB] = acc;
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint r = sg; r < uint(ROWS); r += SGS) {
    \\      const float acc = simd_sum(t_sums[r * 32u + lane]);
    \\      if (lane == 0u) t_inv[r] = metal::precise::rsqrt(acc / uint(ODIM) + eps[0]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for (uint k = 0u; k < PP; k++) {
    \\      const uint p = sg + k * SGS;
    \\      if (p < PAIRS) {
    \\        const uint c0 = (p % NB) * 128u + lane * 4u;
    \\        device float *fr = fin + (size_t)(p / NB) * uint(ODIM) + c0;
    \\        for (int i = 0; i < 4; i++) fr[i] = float(w[c0 + uint(i)]) * (tx[k][i] * t_inv[p / NB]);
    \\      }
    \\    }
    \\    if (lid == 0u) metal::atomic_store_explicit((device metal::atomic_uint *)ctr + NB, 0u, metal::memory_order_relaxed);
    \\  }
    \\
;

/// A gate and up pair's block (`launchRowsPair`): its last of both banks' threadgroups finishes the gate's block, then
/// the up's, each as `ROWS_FINISH_THRU_SOURCE` does, and stores `exl3_swiglu` of the two into `fin`.
const COUNTED_PAIR_FIN: [:0]const u8 =
    \\  constexpr uint RPS = (uint(ROWS) + SGS - 1u) / SGS;
    \\  float4 gv[RPS];
    \\  for (uint h = 0u; h < 2u; h++) {
++ src_f16.metalReplaceFound(COUNTED_SUM, "PB", "(y0 + (size_t)h * uint(ROWS) * uint(NSPLIT) * uint(ODIM))") ++
    \\    const auto sv = h == 0u ? svh : svh2;
    \\    #pragma clang loop unroll(full)
    \\    for (uint q = 0u; q < RPS; q++) {
    \\      const uint r = sg + q * SGS;
    \\      if (r < uint(ROWS)) {
    \\        const threadgroup float *pr = tgm + r * 128u + lane;
    \\        const float4 v = exl3_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\        const float4 o = float4(float(OutT(v.x * psc * float(sv[b]))), float(OutT(v.y * psc * float(sv[b + 32u]))), float(OutT(v.z * psc * float(sv[b + 64u]))), float(OutT(v.w * psc * float(sv[b + 96u]))));
    \\        if (h == 0u) {
    \\          gv[q] = o;
    \\        } else {
    \\          device float *yr = fin + (size_t)r * uint(ODIM) + b;
    \\          yr[0] = exl3_swiglu(gv[q].x, o.x);
    \\          yr[32] = exl3_swiglu(gv[q].y, o.y);
    \\          yr[64] = exl3_swiglu(gv[q].z, o.z);
    \\          yr[96] = exl3_swiglu(gv[q].w, o.w);
    \\        }
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (lid == 0u) metal::atomic_store_explicit((device metal::atomic_uint *)ctr + blk, 0u, metal::memory_order_relaxed);
    \\
;

/// A grouped counted launch's bank g (grid z, `GROUPS > 1`): its finished rows at `fin + g · ROWS · ODIM` (the
/// `[G · rows, out]` rows `rows_finish` leaves) and its blocks' counters at `ctr + g · ODIM / 128`. The rows kernel's
/// head has already moved `x`, `trellis`, `suh`, `svh` and the partials `y` to bank g.
const COUNTED_GROUP: [:0]const u8 =
    \\  if constexpr (GROUPS > 1) {
    \\    const size_t grp = threadgroup_position_in_grid.z;
    \\    fin += grp * uint(ROWS) * uint(ODIM);
    \\    ctr += grp * (uint(ODIM) / 128u);
    \\  }
    \\
;

/// The tail a counted launch appends to its rows kernel, `fin` its finished rows.
const COUNTED_TAIL: [:0]const u8 = "{\n  static_assert(PART_F >= uint(ROWS) * 128u, \"the finish sums a block's rows in tgm\");\n" ++ COUNTED_GROUP ++
    src_f16.metalReplaceFound(COUNTED_ENTER, "ARRIVALS", "BT * uint(NSPLIT)") ++ src_f16.metalReplaceFound(COUNTED_SUM, "PB", "y") ++ COUNTED_FIN ++ "}\n";

const COUNTED_NORM_TAIL: [:0]const u8 = "{\n  static_assert(PART_F >= uint(ROWS) * 128u, \"the finish sums a block's rows in tgm\");\n" ++
    src_f16.metalReplaceFound(COUNTED_ENTER, "ARRIVALS", "BT * uint(NSPLIT)") ++ src_f16.metalReplaceFound(COUNTED_SUM, "PB", "y") ++
    src_f16.metalReplaceFound(COUNTED_FIN, "exl3_fin(", "exl3_fin_atomic(") ++ COUNTED_NORM ++ "}\n";

const COUNTED_PAIR_TAIL: [:0]const u8 = "{\n  static_assert(PART_F >= uint(ROWS) * 128u, \"the finish sums a block's rows in tgm\");\n  static_assert(GROUPS == 2, \"a pair is two banks\");\n" ++
    src_f16.metalReplaceFound(COUNTED_ENTER, "ARRIVALS", "2u * BT * uint(NSPLIT)") ++ COUNTED_PAIR_FIN ++ "}\n";

/// A rows source whose partials leave by `exl3_store_part`.
fn countedRows(comptime src: [:0]const u8) [:0]const u8 {
    return src_f16.metalReplaceFound(src, "exl3_store(y + ", "exl3_store_part(y + ");
}

/// `countedRows` of a pair: bank 1's threadgroups (grid z) read `trellis2` and `suh2` over the one input and store
/// their partials past bank 0's; `y0` keeps where bank 0's start.
fn pairRows(comptime src: [:0]const u8) [:0]const u8 {
    return src_f16.metalReplaceFound(countedRows(src),
        \\if constexpr (GROUPS > 1) {
        \\  const size_t grp = threadgroup_position_in_grid.z;
        \\  x += grp * uint(ROWS) * uint(IDIM);
        \\  trellis += grp * (uint(IDIM) / TILE) * OT * N;
        \\  suh += grp * uint(IDIM);
        \\  svh += grp * uint(ODIM);
        \\
    ,
        \\device float *const y0 = y;
        \\if constexpr (GROUPS > 1) {
        \\  const size_t grp = threadgroup_position_in_grid.z;
        \\  if (grp != 0u) {
        \\    trellis = trellis2;
        \\    suh = suh2;
        \\  }
        \\
    );
}

pub const ROWS_THRU_COUNTED_SOURCE: [:0]const u8 = countedRows(ROWS_THRU_SOURCE) ++ COUNTED_TAIL;
pub const ROWS_SMAT_THRU_COUNTED_SOURCE: [:0]const u8 = countedRows(ROWS_SMAT_THRU_SOURCE) ++ COUNTED_TAIL;
pub const ROWS_NAX_THRU_COUNTED_SOURCE: [:0]const u8 = countedRows(ROWS_NAX_THRU_SOURCE) ++ COUNTED_TAIL;
pub const ROWS_THRU_COUNTED_RMS_SOURCE: [:0]const u8 = countedRows(ROWS_THRU_SOURCE) ++ COUNTED_NORM_TAIL;
pub const ROWS_SMAT_THRU_COUNTED_RMS_SOURCE: [:0]const u8 = countedRows(ROWS_SMAT_THRU_SOURCE) ++ COUNTED_NORM_TAIL;
pub const ROWS_NAX_THRU_COUNTED_RMS_SOURCE: [:0]const u8 = countedRows(ROWS_NAX_THRU_SOURCE) ++ COUNTED_NORM_TAIL;
pub const ROWS_THRU_COUNTED_PAIR_SOURCE: [:0]const u8 = pairRows(ROWS_THRU_SOURCE) ++ COUNTED_PAIR_TAIL;
pub const ROWS_SMAT_THRU_COUNTED_PAIR_SOURCE: [:0]const u8 = pairRows(ROWS_SMAT_THRU_SOURCE) ++ COUNTED_PAIR_TAIL;
pub const ROWS_NAX_THRU_COUNTED_PAIR_SOURCE: [:0]const u8 = pairRows(ROWS_NAX_THRU_SOURCE) ++ COUNTED_PAIR_TAIL;

/// A counted launch's kernels: [SIMD, SMAT, NAX] of the one-bank, the normed and the pair's.
var rows_counted_kernels: [3][3]kernel_src.KernelSlots = @splat(@splat(kernel_src.no_kernels));

/// The most rows a trunk launch finishes its own partials for (`trunk`): a block's last threadgroup finishes every row
/// alone, a tail that past three rows outweighs the finish launch it saves (hy4-flash-arch.md).
pub const COUNTED_ROWS_MAX: c_int = 3;

/// `COUNTED_ROWS_MAX` for a launch leaving `c`: a normed launch's last block norms every row of the output alone, a
/// tail that past one row outweighs the finish it saves (hy4-flash-arch.md).
pub fn countedRowsMax(c: Counted) c_int {
    return if (c == .normed) 1 else COUNTED_ROWS_MAX;
}

/// What a counted launch's finisher leaves (`launchRowsCounted`).
pub const Counted = union(enum) {
    /// f32 rows of each output's bf16 rounding, as `rows_finish_thru` stores them.
    thru,
    /// bf16 rows, as `rows_finish` stores the same launch's over the rows cast to bf16.
    stored,
    /// exact unrounded f32 rows from bf16 inputs (`Mode.out_f32`), as `rows_finish` stores them for f32 inputs.
    f32_out,
    /// `thru`'s rows rms-normed over `Norm.w` (the whole row), as `rows_finish_rms_thru` leaves them.
    normed: Norm,
};

/// Maximum rows served by direct-BF16 counted kernels (`X = .bfloat16`, `ROW_CAP = 4` in `sushi.metallib`).
pub const COUNTED_BF16_ROWS_MAX: c_int = 4;

pub const CountedKind = enum { thru, stored, f32_out, normed, pair };
const CountedKey = struct { rows: RowsKey, kind: CountedKind };

var rows_counted_cfgs: kernel_src.CfgCache(CountedKey, 128) = .{};

const ROWS_COUNTED_OUTS = [_][*:0]const u8{ "y", "fin", "ctr" };

/// Pure geometry, dtype, arm, and codebook contract matching `sushi.metallib`'s precompiled counted kernels
/// (excludes stream counter-page capacity and `Norm` array checks, which `countedFits` enforces on top).
pub fn countedKernelFits(l: RowsLaunch, g: RowsGeom, kind: CountedKind, cb: exl3.Codebook) bool {
    if (l.rows < 1 or l.rows > PROJECT_ROWS_MAX) return false;
    if (cb == .pair1 or l.groups < 1 or rowsFolds(g) or l.out_dim <= 0 or @rem(l.out_dim, 128) != 0) return false;
    if (g.nsplit <= 0 or l.in_dim <= 0 or @rem(l.in_dim, g.nsplit * 128) != 0) return false;
    if (g.chunk <= 0 or @rem(g.chunk, 32) != 0 or @as(i64, l.rows) * @as(i64, g.chunk) > policy.ROWS_TG_BYTES / 2) return false;
    if (g.nax) {
        if (g.tgrp != 4 or g.unr != 2 or (g.kph != 1 and g.kph != 2 and g.kph != 4)) return false;
    } else if (g.smat) {
        if (g.tgrp != 4 or g.kph != 1) return false;
    } else {
        const k4_ok = g.kph == 4 and ((g.tgrp == 1 and l.rows == 1) or g.tgrp == 2);
        const k2_ok = g.kph == 2 and g.tgrp == 4;
        if (!k4_ok and !k2_ok) return false;
    }
    const thru_ok = l.thru and l.xDt() == .float32 and !g.smat and kind != .f32_out;
    const direct_bf16_ok = !l.thru and l.xDt() == .bfloat16 and l.rows <= COUNTED_BF16_ROWS_MAX and
        ((kind == .stored and l.out_dt == .bfloat16) or (kind == .f32_out and l.out_dt == .float32));
    if (!thru_ok and !direct_bf16_ok) return false;
    // Banks (`groups > 1`, grid z) finish into their own `[rows, out]` rows and counters: direct BF16 only.
    if (l.groups != 1 and !direct_bf16_ok) return false;
    if (kind == .normed and l.out_dim > 4096) return false;
    return true;
}

/// Whether `launchRowsCounted` serves `l` under `g` on stream `s` leaving `c`: a one-bank through launch
/// (or a direct BF16 `.stored` / `.f32_out` launch of one or more banks) that leaves partials, on a stream whose counter
/// page holds a counter for each bank's 128-wide output block (and, normed, one more).
pub fn countedFits(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom, c: Counted) bool {
    const kind: CountedKind = switch (c) {
        .thru => .thru,
        .stored => .stored,
        .f32_out => .f32_out,
        .normed => .normed,
    };
    if (!countedKernelFits(l, g, kind, kernels.activeDecode().codebook)) return false;
    const blocks = @as(usize, @intCast(l.groups)) * @as(usize, @intCast(@divFloor(l.out_dim, 128))) + @intFromBool(c == .normed);
    if (host_side.counters(s) < blocks) return false;
    return switch (c) {
        .normed => |n| normedFits(l, g, @splat(l.out_dim), n),
        else => true,
    };
}

/// Whether `launchRowsPair` serves a gate and up pair of one shape `l` (one bank's launch) under `g` on stream `s`:
/// as `countedFits` serves one bank's.
pub fn pairFits(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom) bool {
    return countedFits(s, l, g, .thru);
}

fn countedCfg(key: CountedKey, l: RowsLaunch, g: RowsGeom, fin_dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel_config {
    if (rows_counted_cfgs.get(key)) |c| return c;
    const c = try buildRowsCfg(l, g, key.rows.bounds, .{}, null, true);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    // A pair's two banks finish into one `[rows, out]`; every other bank finishes its own rows.
    const fin_rows = if (key.kind == .pair) l.rows else l.groups * l.rows;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ fin_rows, l.out_dim }, 2, fin_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{host_side.counter_page_words}, 1, .uint32));
    rows_counted_cfgs.put(key, c);
    return c;
}

/// The counted launch of `kernel` over `inputs`: its finished rows, or null, with nothing launched, where the stream
/// has no page.
fn applyCountedRows(s: mlx.mlx_stream, kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config) !?mlx.mlx_array {
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(host_side.applyCounted(&ov, kernel, iv, cfg, s) orelse return null);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 1));
    return y;
}

fn countedArm(g: RowsGeom) usize {
    return if (g.nax) 2 else if (g.smat) 1 else 0;
}

/// `launchRowsCounted` with explicit segment bounds `bounds` (`SB1..SB3`, each a multiple of 128; `@splat(l.out_dim)`
/// for unsegmented projections). Supports F32 `thru`, direct BF16 `.stored`, and BF16-in -> unrounded F32-out `.f32_out`;
/// a bank of `l.groups > 1` (direct BF16, unsegmented) leaves `[groups * rows, out]` as `launchRows` does.
pub fn launchRowsCountedBounded(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, c: Counted) !?mlx.mlx_array {
    if (!countedFits(s, l, g, c)) return error.BadExl3Shape;
    const unsegmented = std.mem.eql(c_int, &bounds, &@as([3]c_int, @splat(l.out_dim)));
    if ((c == .normed or l.groups != 1) and !unsegmented) return error.BadExl3Shape;
    const rk = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru };
    const arm = countedArm(g);
    switch (c) {
        .thru, .stored, .f32_out => {
            const kind: CountedKind = switch (c) {
                .thru => .thru,
                .stored => .stored,
                .f32_out => .f32_out,
                .normed => unreachable,
            };
            const fin_dt: mlx.mlx_dtype = if (c == .stored) .bfloat16 else .float32;
            const cfg = try countedCfg(.{ .rows = rk, .kind = kind }, l, g, fin_dt);
            const kernel = if (g.nax)
                try kernel_src.codebookKernelWith(&rows_counted_kernels[0][arm], "sushi_exl3_rows_nax_thru_counted", &ROWS_INS, &ROWS_COUNTED_OUTS, ROWS_NAX_THRU_COUNTED_SOURCE, ROWS_NAX_FRAGS ++ COUNTED_STORE)
            else if (g.smat)
                try kernel_src.codebookKernelWith(&rows_counted_kernels[0][arm], "sushi_exl3_rows_smat_thru_counted", &ROWS_INS, &ROWS_COUNTED_OUTS, ROWS_SMAT_THRU_COUNTED_SOURCE, ROWS_SMAT_FRAGS ++ COUNTED_STORE)
            else
                try kernel_src.codebookKernelWith(&rows_counted_kernels[0][arm], "sushi_exl3_rows_thru_counted", &ROWS_INS, &ROWS_COUNTED_OUTS, ROWS_THRU_COUNTED_SOURCE, ROWS_HELPERS ++ COUNTED_STORE);
            return applyCountedRows(s, kernel, &.{ x, trellis, suh, svh }, cfg);
        },
        .normed => |n| {
            const cfg = try countedCfg(.{ .rows = rk, .kind = .normed }, l, g, .float32);
            const ins = ROWS_INS ++ [_][*:0]const u8{ "w", "eps" };
            const kernel = if (g.nax)
                try kernel_src.codebookKernelWith(&rows_counted_kernels[1][arm], "sushi_exl3_rows_nax_thru_counted_rms", &ins, &ROWS_COUNTED_OUTS, ROWS_NAX_THRU_COUNTED_RMS_SOURCE, ROWS_NAX_FRAGS ++ COUNTED_STORE)
            else if (g.smat)
                try kernel_src.codebookKernelWith(&rows_counted_kernels[1][arm], "sushi_exl3_rows_smat_thru_counted_rms", &ins, &ROWS_COUNTED_OUTS, ROWS_SMAT_THRU_COUNTED_RMS_SOURCE, ROWS_SMAT_FRAGS ++ COUNTED_STORE)
            else
                try kernel_src.codebookKernelWith(&rows_counted_kernels[1][arm], "sushi_exl3_rows_thru_counted_rms", &ins, &ROWS_COUNTED_OUTS, ROWS_THRU_COUNTED_RMS_SOURCE, ROWS_HELPERS ++ COUNTED_STORE);
            return applyCountedRows(s, kernel, &.{ x, trellis, suh, svh, n.w, n.eps }, cfg);
        },
    }
}

/// `launchRows` of a through or BF16 `.stored` launch (`countedFits`) whose finish rides it: the k-split partials leave
/// by device atomics and each output block's last threadgroup to count in finishes it, so the rows `[rows, out]` (f32,
/// or bf16 when `stored`) are the bytes of the launch and its finish (and, `normed`, its rms norm) in one dispatch.
/// Null, with nothing launched, where the stream has no page.
pub fn launchRowsCounted(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, c: Counted) !?mlx.mlx_array {
    return launchRowsCountedBounded(s, x, trellis, suh, svh, l, g, @splat(l.out_dim), c);
}

/// A gate bank `a` and an up bank `b` of one shape over the same f32 rows `x` in one counted launch (`pairFits`, `l`
/// one bank's): each bank's threadgroups run its own launch's sums and the last of a block's to count in finishes both
/// as `rows_finish_thru` does, leaving `silu(gate) · up` `[rows, out]` f32 as MLX's Sigmoid and Multiply give it over
/// the two finished rows. Null, with nothing launched, where the stream has no page.
pub fn launchRowsPair(s: mlx.mlx_stream, x: mlx.mlx_array, a: [3]mlx.mlx_array, b: [3]mlx.mlx_array, l: RowsLaunch, g: RowsGeom) !?mlx.mlx_array {
    if (!pairFits(s, l, g)) return error.BadExl3Shape;
    var lp = l;
    lp.groups = 2;
    const rk = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = 2, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = @splat(l.out_dim), .geom = g, .thru = true };
    const cfg = try countedCfg(.{ .rows = rk, .kind = .pair }, lp, g, .float32);
    const ins = ROWS_INS ++ [_][*:0]const u8{ "trellis2", "suh2", "svh2" };
    const arm = countedArm(g);
    const kernel = if (g.nax)
        try kernel_src.codebookKernelWith(&rows_counted_kernels[2][arm], "sushi_exl3_rows_nax_thru_counted_pair", &ins, &ROWS_COUNTED_OUTS, ROWS_NAX_THRU_COUNTED_PAIR_SOURCE, ROWS_NAX_FRAGS ++ COUNTED_STORE)
    else if (g.smat)
        try kernel_src.codebookKernelWith(&rows_counted_kernels[2][arm], "sushi_exl3_rows_smat_thru_counted_pair", &ins, &ROWS_COUNTED_OUTS, ROWS_SMAT_THRU_COUNTED_PAIR_SOURCE, ROWS_SMAT_FRAGS ++ COUNTED_STORE)
    else
        try kernel_src.codebookKernelWith(&rows_counted_kernels[2][arm], "sushi_exl3_rows_thru_counted_pair", &ins, &ROWS_COUNTED_OUTS, ROWS_THRU_COUNTED_PAIR_SOURCE, ROWS_HELPERS ++ COUNTED_STORE);
    return applyCountedRows(s, kernel, &.{ x, a[0], a[1], a[2], b[0], b[1], b[2] }, cfg);
}

pub fn rowsKernel(g: RowsGeom) !mlx.mlx_fast_metal_kernel {
    if (g.nax) return kernel_src.codebookKernelWith(&rows_nax_kernel, "sushi_exl3_rows_nax", &ROWS_INS, &.{"y"}, ROWS_NAX_SOURCE, ROWS_NAX_FRAGS);
    if (g.smat) return kernel_src.codebookKernelWith(&rows_smat_kernel, "sushi_exl3_rows_smat", &ROWS_INS, &.{"y"}, ROWS_SMAT_SOURCE, ROWS_SMAT_FRAGS);
    return kernel_src.codebookKernelWith(&rows_kernel, "sushi_exl3_rows", &ROWS_INS, &.{"y"}, ROWS_SOURCE, ROWS_HELPERS);
}

fn rowsFolds(g: RowsGeom) bool {
    return policy.rowsFolds(g);
}

fn rowsChunk(in_dim: c_int, rows: c_int, nsplit: c_int) c_int {
    return policy.rowsChunk(in_dim, rows, nsplit);
}

/// Picked on dependent chains of calls: a threadgroup walking a whole k range is
/// latency-bound in a forward, so k splits into ranges of at most 512 over at least 320 threadgroups; only an
/// lm_head-wide output fills the GPU with whole 128-wide blocks and folds the finish.
/// A bench arm: null follows the mode, a value forces the NAX arm on or off at every width.
pub var nax_force: ?bool = null;

/// A bench/test arm: null follows policy, false forces scalar SIMD (`ROWS_SOURCE`), true forces `ROWS_SMAT` when off-NAX.
pub var smat_force: ?bool = null;

/// A bench arm: forces the NAX (or SMAT) arm's `kph` and `nsplit` at every shape.
pub var nax_geom_force: ?NaxSplit = null;

pub fn rowsGeometry(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, mode: Mode) RowsGeom {
    return policy.rowsGeometry(in_dim, out_dim, rows, groups, n, mode, device.current(), nax_force, nax_geom_force, .{ .gemm_nax_failed = kernels.gemm_nax_failed, .smat_force = smat_force });
}

pub fn rowsGeometryArm(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, nax: bool, smat: bool) RowsGeom {
    return policy.rowsGeometryArm(in_dim, out_dim, rows, groups, n, nax, smat, device.current(), nax_geom_force);
}

fn rowsGeometryFor(in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: c_int, nax: bool) RowsGeom {
    return policy.rowsGeometryFor(in_dim, out_dim, rows, groups, n, nax, device.current(), nax_geom_force);
}

/// Parsed segment column ranges `[starts[i], ends[i])` for `projectRowsSegmented`.
pub const SegPlan = struct {
    count: usize,
    starts: [4]c_int,
    ends: [4]c_int,
};

/// Parses `bounds` over `out` columns (each a multiple of 128) into contiguous segment ranges.
pub fn parseSegBounds(out: c_int, bounds: [3]c_int) error{BadExl3Shape}!SegPlan {
    if (out <= 0 or @rem(out, 128) != 0) return error.BadExl3Shape;
    var segs: usize = 1;
    var seg_starts: [4]c_int = .{ 0, out, out, out };
    var seg_ends: [4]c_int = .{ out, out, out, out };
    var prev: c_int = 0;
    for (bounds) |b| {
        if (b < prev or b > out or @rem(b, 128) != 0) return error.BadExl3Shape;
        if (b > prev and b < out) {
            seg_ends[segs - 1] = b;
            seg_starts[segs] = b;
            seg_ends[segs] = out;
            segs += 1;
        }
        prev = b;
    }
    return .{ .count = segs, .starts = seg_starts, .ends = seg_ends };
}

/// Dispatch classification for a `17..32`-row INT8 NAX projection.
pub const Row32Route = enum {
    below_row32,
    row32_i8_folded,
    row32_i8_split,
    fallback,
};

/// Finish-kernel epilogue that can ride a `row32_i8_split` (`NSPLIT > 1`) projection.
pub const Row32Epilogue = enum {
    none,
    q_norm,
    rope,
    row_major,
    hc_expand,
};

/// Pure host-verifiable check for whether `(in_dim, out_dim, rows, groups, rate_n, x_dt)` routes through
/// precompiled `sushi_exl3_dense_row32_i8` (either folded or k-split for finish epilogues).
pub fn row32I8Route(
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    rate_n: c_int,
    x_dt: mlx.mlx_dtype,
    mode: Mode,
    dec: exl3.Decode,
    int8_nax_on: bool,
) Row32Route {
    if (rows <= ROWS_NAX_BF16_MAX) return .below_row32;
    if (!mode.i8_row32 or mode.thru_bf16 or dyn_rows or nax_geom_force != null or !int8_nax_on) return .fallback;
    if (nax_force) |f| if (!f) return .fallback;
    if (rows > ROW32_I8_MAX or groups < 1) return .fallback;
    if (in_dim <= 0 or @rem(in_dim, 128) != 0 or out_dim <= 0 or @rem(out_dim, 128) != 0) return .fallback;
    switch (x_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return .fallback,
    }
    const rate = kernels.packedRate(rate_n) catch return .fallback;
    if (exl3.int8WeightScale(dec, rate) == null) return .fallback;
    return if (row32AutoNsplit(in_dim, out_dim, groups) > 1) .row32_i8_split else .row32_i8_folded;
}

/// Pure host-verifiable check for whether a row-32 INT8 launch can fuse `epilogue` into its precompiled
/// `sushi_exl3_rows_finish_*` dispatch (requires `nsplit > 1` so zero extra partials traffic is introduced).
pub fn row32EpilogueFits(
    epilogue: Row32Epilogue,
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    rate_n: c_int,
    x_dt: mlx.mlx_dtype,
    mode: Mode,
    dec: exl3.Decode,
    int8_nax_on: bool,
) bool {
    const r = row32I8Route(in_dim, out_dim, rows, groups, rate_n, x_dt, mode, dec, int8_nax_on);
    if (epilogue == .none) return r == .row32_i8_folded or r == .row32_i8_split;
    if (r != .row32_i8_split) return false;
    return switch (epilogue) {
        .none => true,
        .q_norm => groups == 1 and out_dim <= 4096,
        .rope => groups == 1,
        .row_major => groups >= 1,
        .hc_expand => groups == 1,
    };
}

/// Pure host-verifiable check for whether `projectRowsSegmented` takes the single-read INT8 row-32 path.
pub fn segmentedRow32I8Fits(
    in_dim: c_int,
    out_dim: c_int,
    bounds: [3]c_int,
    rows: c_int,
    rate_n: c_int,
    x_dt: mlx.mlx_dtype,
    mode: Mode,
    dec: exl3.Decode,
    int8_nax_on: bool,
) bool {
    const plan = parseSegBounds(out_dim, bounds) catch return false;
    for (0..plan.count) |si| {
        const sw = plan.ends[si] - plan.starts[si];
        const r = row32I8Route(in_dim, sw, rows, 1, rate_n, x_dt, mode, dec, int8_nax_on);
        if (r != .row32_i8_folded and r != .row32_i8_split) return false;
    }
    return true;
}

/// Whether a `17..32`-row projection can route directly through the precompiled `sushi_exl3_dense_row32_i8` kernel.
pub fn projectRowsI8Serves(x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, mode: Mode) bool {
    return projectRowsI8ServesFor(x, trellis, suh, svh, mode, kernels.activeDecode());
}

pub fn projectRowsI8ServesFor(x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, mode: Mode, dec: exl3.Decode) bool {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return false;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return false;
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return false;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return false;
    const out_dim = out_tiles * 16;
    const route = row32I8Route(in_dim, out_dim, rows, groups, ts[ts.len - 1], mlx.mlx_array_dtype(x), mode, dec, kernels.int8PrefillActive());
    if (route != .row32_i8_folded and route != .row32_i8_split) return false;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(in_dim))) return false;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return false;
    return true;
}

/// Whether a stacked `projectRowsSegmented` launch at `17..32` rows can route through single-read INT8 NAX.
pub fn projectRowsSegmentedI8Serves(x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, bounds: [3]c_int, mode: Mode) bool {
    return projectRowsSegmentedI8ServesFor(x, trellis, suh, svh, bounds, mode, kernels.activeDecode());
}

pub fn projectRowsSegmentedI8ServesFor(x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, bounds: [3]c_int, mode: Mode, dec: exl3.Decode) bool {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1) return false;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return false;
    const rows = xs[0];
    const in_dim = xs[1];
    const out_tiles = ts[2];
    if (ts[1] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return false;
    const out_dim = out_tiles * 16;
    const plan = parseSegBounds(out_dim, bounds) catch return false;
    if (!segmentedRow32I8Fits(in_dim, out_dim, bounds, rows, ts[3], mlx.mlx_array_dtype(x), mode, dec, kernels.int8PrefillActive())) return false;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != plan.count * @as(usize, @intCast(in_dim))) return false;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(out_dim))) return false;
    return true;
}

/// Whether two independent one-bank projections `(a, b)` over the same `17..32`-row input `x` can share one
/// `sushi_exl3_token_pair_unsorted_i8` activation-quantization dispatch instead of two `prepareIndexedI8` dispatches.
pub fn projectRowsPairI8Serves(
    x: mlx.mlx_array,
    a_trellis: mlx.mlx_array,
    a_suh: mlx.mlx_array,
    a_svh: mlx.mlx_array,
    a_columns: ?kernels.TileView,
    b_trellis: mlx.mlx_array,
    b_suh: mlx.mlx_array,
    b_svh: mlx.mlx_array,
    b_columns: ?kernels.TileView,
    mode: Mode,
) bool {
    const a_ok = if (a_columns) |col| projectColumnsI8Serves(x, a_trellis, a_suh, a_svh, col, mode) else projectRowsI8Serves(x, a_trellis, a_suh, a_svh, mode);
    if (!a_ok) return false;
    const b_ok = if (b_columns) |col| projectColumnsI8Serves(x, b_trellis, b_suh, b_svh, col, mode) else projectRowsI8Serves(x, b_trellis, b_suh, b_svh, mode);
    if (!b_ok) return false;
    const ta = mlx.getShape(a_trellis);
    const tb = mlx.getShape(b_trellis);
    if ((ta.len == 4 and ta[0] != 1) or (tb.len == 4 and tb[0] != 1)) return false;
    return true;
}

/// Projects `rows > chunk_cap` by splitting along rows into `ceil(rows / chunk_cap)` balanced chunks (`<= 4`) so both
/// SIMD (`chunk_cap = 8`) and exact-BF16 NAX (`chunk_cap = 16`) stay bit-identical to 1-row launches with zero new PSOs.
fn projectRowsChunked(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    groups: c_int,
    rows: c_int,
    in_dim: c_int,
    out_dim: c_int,
    rate_w: c_int,
    chunk_cap: c_int,
    mode: Mode,
    columns: ?kernels.TileView,
) !mlx.mlx_array {
    const max_chunks = @divExact(NAX_ROWS_MAX, PROJECT_ROWS_MAX);
    const n_chunks: usize = @intCast(@divFloor(rows + chunk_cap - 1, chunk_cap));
    if (n_chunks < 2 or n_chunks > max_chunks) return error.BadExl3Shape;
    const base = @divFloor(rows, @as(c_int, @intCast(n_chunks)));
    const rem = @rem(rows, @as(c_int, @intCast(n_chunks)));

    var x3: mlx.mlx_array = .{};
    defer _ = mlx.mlx_array_free(x3);
    if (groups > 1) try mlx.check(mlx.mlx_reshape(&x3, x, &[_]c_int{ groups, rows, in_dim }, 3, s));

    var parts: [max_chunks]mlx.mlx_array = @splat(.{});
    defer for (parts[0..n_chunks]) |part| {
        _ = mlx.mlx_array_free(part);
    };
    var start: c_int = 0;
    for (0..n_chunks) |ci| {
        const len: c_int = base + @as(c_int, @intFromBool(@as(c_int, @intCast(ci)) < rem));
        const stop = start + len;
        var xp: mlx.mlx_array = .{};
        defer _ = mlx.mlx_array_free(xp);
        if (groups == 1) {
            try mlx.check(mlx.mlx_slice(&xp, x, &[_]c_int{ start, 0 }, 2, &[_]c_int{ stop, in_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
        } else {
            var x_sl: mlx.mlx_array = .{};
            defer _ = mlx.mlx_array_free(x_sl);
            try mlx.check(mlx.mlx_slice(&x_sl, x3, &[_]c_int{ 0, start, 0 }, 3, &[_]c_int{ groups, stop, in_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&xp, x_sl, &[_]c_int{ groups * len, in_dim }, 2, s));
        }
        const gp = if (columns != null) columnRowsGeometry(in_dim, out_dim, len, rate_w, mode) else rowsGeometry(in_dim, out_dim, len, groups, rate_w, mode);
        const yp = if (columns) |tiles| try launchColumns(s, xp, trellis, suh, svh, tiles, mode, gp) else try projectRowsThru(s, xp, trellis, suh, svh, gp, null, mode.thru_bf16, mode.out_f32);
        if (groups == 1) {
            parts[ci] = yp;
        } else {
            defer _ = mlx.mlx_array_free(yp);
            try mlx.check(mlx.mlx_reshape(&parts[ci], yp, &[_]c_int{ groups, len, out_dim }, 3, s));
        }
        start = stop;
    }
    const joined = mlx.mlx_vector_array_new_data(&parts, n_chunks);
    defer _ = mlx.mlx_vector_array_free(joined);
    var cat: mlx.mlx_array = .{};
    if (groups == 1) {
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, joined, 0, s));
        return cat;
    }
    defer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, joined, 1, s));
    var y: mlx.mlx_array = .{};
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_reshape(&y, cat, &[_]c_int{ groups * rows, out_dim }, 2, s));
    return y;
}

/// Attempts a single-dispatch counted BF16 launch (`.stored` for bf16 output, `.f32_out` for exact unrounded f32 output)
/// for `1..COUNTED_ROWS_MAX` rows when the stream holds a counter page and `dyn_rows` is off; returns null otherwise.
pub fn tryCountedBf16(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, bounds: [3]c_int) !?mlx.mlx_array {
    if (dyn_rows or l.thru or l.groups < 1 or l.xDt() != .bfloat16 or l.rows < 1 or l.rows > COUNTED_ROWS_MAX) return null;
    if (l.groups != 1 and !std.mem.eql(c_int, &bounds, &@as([3]c_int, @splat(l.out_dim)))) return null;
    const kind: Counted = switch (l.out_dt) {
        .bfloat16 => .stored,
        .float32 => .f32_out,
        else => return null,
    };
    if (!countedFits(s, l, g, kind)) return null;
    return launchRowsCountedBounded(s, x, trellis, suh, svh, l, g, bounds, kind);
}

/// `y[r] = svh * H128(W . H128(suh * x[r]))` for every row of `x` (`[rows, in]` f16, bf16 or f32, rows 1 to `rowsMax(mode)`), over one
/// trellis `[in/16, out/16, n]` (or a one-matrix bank), its `suh [in]` and `svh [out]`: `projectIndexed`'s
/// numbers, each weight decoded once for all rows. Returns `[rows, out]` in x's dtype, rounded once from the f32 sum. A bank `[G, in/16, out/16, n]` takes
/// `x` `[G * rows, in]`, group g's rows contiguous, `suh [G, in]` and `svh [G, out]`, and returns `[G * rows, out]`.
pub fn projectRows(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, mode: Mode) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or ts.len < 3) return error.BadExl3Shape;
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadExl3Shape;
    const rows = @divExact(xs[0], groups);
    const out = ts[ts.len - 2] * 16;
    if (mode.thru_bf16 and (kernels.activeDecode().codebook == .pair1 or mlx.mlx_array_dtype(x) == .float16)) {
        var inner_mode = mode;
        inner_mode.thru_bf16 = false;
        inner_mode.out_f32 = false;
        var xb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb);
        try mlx.check(mlx.mlx_astype(&xb, x, .bfloat16, s));
        const y = try projectRows(s, xb, trellis, suh, svh, inner_mode);
        defer _ = mlx.mlx_array_free(y);
        var y_f32 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_f32);
        try mlx.check(mlx.mlx_astype(&y_f32, y, .float32, s));
        return y_f32;
    }
    if (rows > ROWS_NAX_BF16_MAX and rows <= rowsMax(mode) and projectRowsI8Serves(x, trellis, suh, svh, mode)) {
        return projectRowsI8As(s, x, trellis, suh, svh, null, if (mode.out_f32) .float32 else null);
    }
    const g = rowsGeometry(xs[1], out, rows, groups, ts[ts.len - 1], mode);
    const chunk_cap = geomRowsMax(g);
    if (rows <= chunk_cap or rows > rowsMax(mode)) {
        return projectRowsThru(s, x, trellis, suh, svh, g, null, mode.thru_bf16, mode.out_f32);
    }
    return projectRowsChunked(s, x, trellis, suh, svh, groups, rows, xs[1], out, ts[ts.len - 1], chunk_cap, mode, null);
}

/// `projectRows` over linears that share their input, stacked along the output (one trellis `[1, in/16, out/16, n]`,
/// `suh [S, in]` one row per linear, `svh [out]`): linear s owns the columns from `bounds[s - 1]` (0 for s = 0) to
/// `bounds[s]` (`out` past the last), every bound a multiple of 128. Returns `[rows * out]`, each linear's
/// `[rows, width]` contiguous at `start * rows`.
pub fn projectRowsSegmented(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, bounds: [3]c_int, mode: Mode) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1) return error.BadExl3Shape;
    const out = ts[2] * 16;
    const plan = try parseSegBounds(out, bounds);
    const segs = plan.count;
    const seg_starts = plan.starts;
    const seg_ends = plan.ends;
    if (mlx.mlx_array_size(suh) != segs * @as(usize, @intCast(xs[1]))) return error.BadExl3Shape;
    const rows = xs[0];
    if (rows > ROWS_NAX_BF16_MAX and rows <= rowsMax(mode) and projectRowsSegmentedI8Serves(x, trellis, suh, svh, bounds, mode)) {
        const out_dt: mlx.mlx_dtype = if (mode.out_f32) .float32 else mlx.mlx_array_dtype(x);
        var seg_outs_i8: [4]mlx.mlx_array = @splat(.{});
        defer for (seg_outs_i8[0..segs]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        try projectRowsSegmentedI8Outs(s, x, trellis, suh, svh, bounds, out_dt, null, seg_outs_i8[0..segs]);
        if (segs == 1) {
            var flat = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_reshape(&flat, seg_outs_i8[0], &[_]c_int{rows * out}, 1, s));
            return flat;
        }
        var seg_flats: [4]mlx.mlx_array = @splat(.{});
        defer for (seg_flats[0..segs]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (0..segs) |si| {
            const seg_w = seg_ends[si] - seg_starts[si];
            try mlx.check(mlx.mlx_reshape(&seg_flats[si], seg_outs_i8[si], &[_]c_int{rows * seg_w}, 1, s));
        }
        const all_v = mlx.mlx_vector_array_new_data(&seg_flats, segs);
        defer _ = mlx.mlx_vector_array_free(all_v);
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_concatenate_axis(&flat, all_v, 0, s));
        return flat;
    }
    const g = rowsGeometry(xs[1], out, rows, 1, ts[3], mode);
    const chunk_cap = geomRowsMax(g);
    if (rows <= chunk_cap or rows > rowsMax(mode)) {
        const y = try projectRowsThru(s, x, trellis, suh, svh, g, bounds, false, mode.out_f32);
        defer _ = mlx.mlx_array_free(y);
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, y, &[_]c_int{rows * out}, 1, s));
        return flat;
    }
    // Chunk along rows (`<= 16` NAX or `<= 8` SIMD) and reassemble each segment's contiguous `[rows, width]` block.
    const max_chunks = @divExact(NAX_ROWS_MAX, PROJECT_ROWS_MAX);
    const n_chunks: usize = @intCast(@divFloor(rows + chunk_cap - 1, chunk_cap));
    if (n_chunks < 2 or n_chunks > max_chunks) return error.BadExl3Shape;
    const base = @divFloor(rows, @as(c_int, @intCast(n_chunks)));
    const rem = @rem(rows, @as(c_int, @intCast(n_chunks)));
    var chunk_flats: [max_chunks]mlx.mlx_array = @splat(.{});
    var chunk_lens: [max_chunks]c_int = undefined;
    defer for (chunk_flats[0..n_chunks]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var start: c_int = 0;
    for (0..n_chunks) |ci| {
        const len: c_int = base + @as(c_int, @intFromBool(@as(c_int, @intCast(ci)) < rem));
        const stop = start + len;
        chunk_lens[ci] = len;
        var xp: mlx.mlx_array = .{};
        defer _ = mlx.mlx_array_free(xp);
        try mlx.check(mlx.mlx_slice(&xp, x, &[_]c_int{ start, 0 }, 2, &[_]c_int{ stop, xs[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
        const gp = rowsGeometry(xs[1], out, len, 1, ts[3], mode);
        const yp = try projectRowsKernel(s, xp, trellis, suh, svh, gp, try rowsKernel(gp), bounds, false, mode.out_f32, false);
        defer _ = mlx.mlx_array_free(yp);
        try mlx.check(mlx.mlx_reshape(&chunk_flats[ci], yp, &[_]c_int{len * out}, 1, s));
        start = stop;
    }
    var seg_outs: [4]mlx.mlx_array = @splat(.{});
    defer for (seg_outs[0..segs]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (0..segs) |si| {
        const lo = seg_starts[si];
        const hi = seg_ends[si];
        var seg_parts: [max_chunks]mlx.mlx_array = @splat(.{});
        defer for (seg_parts[0..n_chunks]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (0..n_chunks) |ci| {
            const clen = chunk_lens[ci];
            try mlx.check(mlx.mlx_slice(&seg_parts[ci], chunk_flats[ci], &[_]c_int{lo * clen}, 1, &[_]c_int{hi * clen}, 1, &[_]c_int{1}, 1, s));
        }
        const sv = mlx.mlx_vector_array_new_data(&seg_parts, n_chunks);
        defer _ = mlx.mlx_vector_array_free(sv);
        try mlx.check(mlx.mlx_concatenate_axis(&seg_outs[si], sv, 0, s));
    }
    if (segs == 1) {
        const only = seg_outs[0];
        seg_outs[0] = .{};
        return only;
    }
    const all_v = mlx.mlx_vector_array_new_data(&seg_outs, segs);
    defer _ = mlx.mlx_vector_array_free(all_v);
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_concatenate_axis(&flat, all_v, 0, s));
    return flat;
}

pub fn projectRowsWith(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, seg_bounds: ?[3]c_int) !mlx.mlx_array {
    return projectRowsKernel(s, x, trellis, suh, svh, g, kernel, seg_bounds, false, false, false);
}

/// `projectRowsWith` on `g`'s own kernel, through bf16 when `thru` (`Mode.thru_bf16`) or outputting exact f32 when `out_f32`.
fn projectRowsThru(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, g: RowsGeom, seg_bounds: ?[3]c_int, thru: bool, out_f32: bool) !mlx.mlx_array {
    return projectRowsKernel(s, x, trellis, suh, svh, g, if (thru) try rowsThruKernel(g) else try rowsKernel(g), seg_bounds, thru, out_f32, !thru);
}

fn projectRowsKernel(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, seg_bounds: ?[3]c_int, thru: bool, out_f32: bool, try_counted: bool) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadExl3Shape;
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (rows < 1 or rows > geomRowsMax(g) or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or @rem(out_tiles, 8) != 0) return error.BadExl3Shape;
    const x_dt = mlx.mlx_array_dtype(x);
    switch (x_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadExl3Shape,
    }
    if (mlx.mlx_array_dtype(trellis) != .uint16) return error.BadExl3Shape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    const out_dt: mlx.mlx_dtype = if (thru or out_f32) .float32 else x_dt;
    const launch: RowsLaunch = .{
        .in_dim = in_dim,
        .out_dim = out_tiles * 16,
        .rows = rows,
        .groups = groups,
        .n = rate.n,
        .out_dt = out_dt,
        .in_dt = if (out_dt == x_dt) null else x_dt,
        .thru = thru,
    };
    if (try_counted) {
        if (try tryCountedBf16(s, x, trellis, suh, svh, launch, g, seg_bounds orelse @splat(launch.out_dim))) |y| return y;
    }
    return launchRows(s, x, trellis, suh, svh, launch, g, kernel, seg_bounds, null);
}

/// What one multi-row launch reads off its operands: their shapes, the rate and `x`'s dtype.
/// `in_dt`: explicit input dtype when different from `out_dt` (e.g. `.bfloat16` input with `.float32` output); null means `out_dt`.
/// `thru`: f32 rows read through bf16 and outputs stored f32 as their bf16 rounding (`Mode.thru_bf16`; `out_dt` f32).
pub const RowsLaunch = struct {
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    n: u32,
    out_dt: mlx.mlx_dtype,
    in_dt: ?mlx.mlx_dtype = null,
    thru: bool = false,
    ot_stride: c_int = 0,
    ot_lo: c_int = 0,

    pub fn xDt(self: RowsLaunch) mlx.mlx_dtype {
        return self.in_dt orelse self.out_dt;
    }
};

/// The configs of a launch, kept for good so a call looks neither up: the kernel's and, when its k split needs a
/// finish, the finish kernel's.
pub const PinnedCfg = struct { cfg: mlx.mlx_fast_metal_kernel_config, finish: ?mlx.mlx_fast_metal_kernel_config };

var pinned: std.ArrayList(struct { key: RowsKey, cfgs: PinnedCfg }) = .empty;

/// `l`'s configs under `g`, built on first ask and never freed: one set per distinct launch, which the model's shapes
/// bound. For a load to call, not a forward.
pub fn pinCfg(l: RowsLaunch, g: RowsGeom, seg_bounds: ?[3]c_int) !PinnedCfg {
    const bounds = seg_bounds orelse @as([3]c_int, @splat(l.out_dim));
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru };
    for (pinned.items) |p| if (std.meta.eql(p.key, key)) return p.cfgs;
    const cfg = try buildRowsCfg(l, g, bounds, .{}, null, false);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const finish: ?mlx.mlx_fast_metal_kernel_config = if (rowsFolds(g)) null else try buildFinishCfg(l, g.nsplit, bounds, null);
    errdefer if (finish) |f| {
        _ = mlx.mlx_fast_metal_kernel_config_free(f);
    };
    try pinned.append(std.heap.page_allocator, .{ .key = key, .cfgs = .{ .cfg = cfg, .finish = finish } });
    return pinned.items[pinned.items.len - 1].cfgs;
}

/// `tmpl_rows`: the ROWS the kernel is compiled at (null: `l.rows`); a dynamic-rows kernel takes the cap's.
fn buildRowsCfg(l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, pend: Pending, tmpl_rows: ?c_int, counted: bool) !mlx.mlx_fast_metal_kernel_config {
    const fold = rowsFolds(g);
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const sgs = g.tgrp * g.kph;
    const out_shape = [_]c_int{ l.groups * if (fold) l.rows else l.rows * g.nsplit, l.out_dim };
    if (l.ot_stride != 0) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_STRIDE", l.ot_stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_LO", l.ot_lo));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, if (fold) l.out_dt else .float32));
    // Non-folded, non-counted rows kernels only produce f32 partials (`OutT` is unused) and their precompiled
    // metallib binds `dtype(x) == OutT`; bind `OutT = l.xDt()` so `bf16`-in -> `f32`-out hits the precompiled
    // partials kernel while `rowsFinish` writes `l.out_dt` (`.float32`).
    const out_t: mlx.mlx_dtype = if (l.thru) .bfloat16 else if (!fold and !counted) l.xDt() else l.out_dt;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", out_t));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(@divExact(l.out_dim, 16), 2 * g.tgrp) * sgs * 32, g.nsplit, l.groups));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, sgs * 32, 1, 1));
    inline for (.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "CHUNK", "FOLD" }, .{ l.in_dim, l.out_dim, tmpl_rows orelse l.rows, l.groups, g.tgrp, g.kph, g.nsplit, g.chunk, @as(c_int, @intFromBool(fold)) }) |name, v|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(l.n)));
    if (g.nax) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "UNR", g.unr));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "R32", @intFromBool(g.r32)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SW", @intFromBool(g.sw)));
    }
    inline for (.{ "SB1", "SB2", "SB3" }, 0..) |name, i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, bounds[i]));
    if (pend.xsplit > 0) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "XSPLIT", pend.xsplit));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "XODIM", pend.xodim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", pend.xdt));
    }
    return c;
}

/// `projectRowsWith` for operands whose shapes the caller holds already (`l`), with configs it may have pinned.
pub fn launchRows(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, seg_bounds: ?[3]c_int, pin: ?PinnedCfg) !mlx.mlx_array {
    const fold = rowsFolds(g);
    const bounds = seg_bounds orelse @as([3]c_int, @splat(l.out_dim));
    // Folded launches (`nsplit == 1`, e.g. `in_dim == 128` or vocab heads) write final outputs in the rows kernel
    // itself, whose precompiled metallib binds `dtype(x) == OutT`; widen `x` only on this rare path so zero late
    // Metal pipelines compile while all k-split trunk shapes keep 0-cast bit-exactness.
    var x_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_cast);
    var x_in = x;
    var la = l;
    if (fold and !l.thru and l.xDt() != l.out_dt) {
        try mlx.check(mlx.mlx_astype(&x_cast, x, l.out_dt, s));
        x_in = x_cast;
        la.in_dt = null;
    }
    if (dyn_rows and la.ot_stride == 0 and dynRowsFits(la, g, kernels.activeDecode().codebook)) return launchRowsDyn(s, x_in, trellis, suh, svh, la, g, bounds);
    const key = RowsKey{ .in_dim = la.in_dim, .out_dim = la.out_dim, .rows = la.rows, .groups = la.groups, .n = la.n, .in_dt = la.xDt(), .out_dt = la.out_dt, .bounds = bounds, .geom = g, .thru = la.thru, .ot_stride = la.ot_stride, .ot_lo = la.ot_lo };
    const cfg = if (pin) |p| p.cfg else rows_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(la, g, bounds, .{}, null, false);
        rows_cfgs.put(key, c);
        break :blk c;
    };
    const ov = try kernels.applyOuts(s, kernel, &.{ x_in, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    // One owner: the fold hands `y` out and leaves the defer an empty handle.
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (fold) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    return rowsFinish(s, y, svh, la, g.nsplit, bounds, if (pin) |p| p.finish else null);
}

/// The first columns of a stacked launch's output to leave rms-normed: `w` `[cols]` in the output's dtype, `eps` an
/// f32 array whose first value is the norm's epsilon.
pub const Norm = struct { w: mlx.mlx_array, eps: mlx.mlx_array, cols: c_int };

/// Whether `launchRowsNormed` serves `l` under `g` with `bounds` and `norm`: a one-bank launch with a finish, its row
/// one threadgroup wide, the normed columns its first segment, in `w`'s dtype.
pub fn normedFits(l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, norm: Norm) bool {
    const wdt = mlx.mlx_array_dtype(norm.w);
    const w_ok = if (l.thru) wdt == .bfloat16 or wdt == .float32 else wdt == l.out_dt;
    return l.groups == 1 and !rowsFolds(g) and l.out_dim <= 4096 and norm.cols >= 128 and @rem(norm.cols, 128) == 0 and norm.cols <= bounds[0] and
        w_ok and mlx.mlx_array_size(norm.w) == @as(usize, @intCast(norm.cols)) and norm.cols == @min(bounds[0], l.out_dim);
}

/// `rowsFinish` with rms-norm folded into the first `norm.cols` columns (`sushi_exl3_rows_finish_rms[_thru]`).
pub fn rowsFinishRms(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int, bounds: [3]c_int, norm: Norm) !mlx.mlx_array {
    const fkey = RowsFinishRmsKey{ .out_dim = l.out_dim, .rows = l.rows, .nsplit = nsplit, .out_dt = l.out_dt, .bounds = bounds, .norm = norm.cols, .thru = l.thru };
    const fcfg = rows_finish_rms_cfgs.get(fkey) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const threads = @divExact(l.out_dim, 4);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.rows, l.out_dim }, 2, l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, threads, l.rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, threads, 1, 1));
        inline for (.{ "ODIM", "ROWS", "NSPLIT", "NORM" }, .{ l.out_dim, l.rows, nsplit, norm.cols }) |name, v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
        inline for (.{ "SB1", "SB2", "SB3" }, 0..) |name, i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, bounds[i]));
        rows_finish_rms_cfgs.put(fkey, c);
        break :blk c;
    };
    const fk = if (l.thru)
        try kernels.getNamedKernel(&rows_finish_rms_thru_kernel, "sushi_exl3_rows_finish_rms_thru", &.{ "part", "svh", "w", "eps" }, &.{"y"}, ROWS_FINISH_RMS_THRU_SOURCE, ROWS_HELPERS)
    else
        try kernels.getNamedKernel(&rows_finish_rms_kernel, "sushi_exl3_rows_finish_rms", &.{ "part", "svh", "w", "eps" }, &.{"y"}, ROWS_FINISH_RMS_SOURCE, ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, fk, &.{ part, svh, norm.w, norm.eps }, fcfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// `launchRows` of a stacked launch with `mlx_fast_rms_norm(first segment, norm.w, eps)` in place of the first
/// segment: the bytes of the launch, its finish and the norm, in one dispatch fewer.
pub fn launchRowsNormed(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, bounds: [3]c_int, pin: ?PinnedCfg, norm: Norm) !mlx.mlx_array {
    if (!normedFits(l, g, bounds, norm)) return error.BadExl3Shape;
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = 1, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru };
    const cfg = if (pin) |p| p.cfg else rows_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(l, g, bounds, .{}, null, false);
        rows_cfgs.put(key, c);
        break :blk c;
    };
    const pv = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(pv);
    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_vector_array_get(&part, pv, 0));
    return rowsFinishRms(s, part, svh, l, g.nsplit, bounds, norm);
}

/// Tail-RoPE parameters for a query projection (`wq_b`): `hd` head dim (multiple of 128), `rd` rotated tail (multiple
/// of 32), `freqs` `[rd/2]` f32, `pos` `[rows]` i32.
pub const Rope = struct { freqs: mlx.mlx_array, pos: mlx.mlx_array, hd: c_int, rd: c_int };

/// Ring-update parameters for `launchRowsNormedRing`: norms + tail-rotates (+ optional fp8 QAT) the `kv` segment
/// right after `norm.cols` and writes it into `ring` `[cap, kv_dim]` in the same finish dispatch.
/// When `qout_in_place` is set on the Cooler engine stream, writes `qout` and updates `ring` in place with zero copy.
pub const KvRing = struct { kw: mlx.mlx_array, freqs: mlx.mlx_array, pos: mlx.mlx_array, ring: mlx.mlx_array, cap: c_int, kv_dim: c_int, rd: c_int, qat: bool, qout_in_place: mlx.mlx_array = .{} };

pub const NormedRingOut = struct { q: mlx.mlx_array, ring: mlx.mlx_array, in_place: bool = false };

pub fn normedRingFits(l: RowsLaunch, g: RowsGeom, bounds: [3]c_int, norm: Norm, kr: KvRing) bool {
    if (l.thru or !normedFits(l, g, bounds, norm)) return false;
    if (l.out_dim != norm.cols + kr.kv_dim or kr.kv_dim < 128 or kr.kv_dim > 2048 or @rem(kr.kv_dim, 128) != 0) return false;
    if (kr.rd <= 0 or @rem(kr.rd, 4) != 0 or kr.rd > kr.kv_dim or kr.cap < l.rows) return false;
    if (mlx.mlx_array_dtype(kr.kw) != l.out_dt or mlx.mlx_array_dtype(kr.ring) != l.out_dt) return false;
    if (mlx.mlx_array_dtype(kr.freqs) != .float32 or mlx.mlx_array_dtype(kr.pos) != .int32) return false;
    const elem_bytes: c_int = if (l.out_dt == .float32) 4 else 2;
    return @rem(kr.kv_dim * elem_bytes, 16) == 0;
}

fn launchRowsNormedRingPart(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, bounds: [3]c_int, pin: ?PinnedCfg, norm: Norm, kr: KvRing) !mlx.mlx_array {
    if (!normedRingFits(l, g, bounds, norm, kr)) return error.BadExl3Shape;
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = 1, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru };
    const cfg = if (pin) |p| p.cfg else rows_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(l, g, bounds, .{}, null, false);
        rows_cfgs.put(key, c);
        break :blk c;
    };
    const pv = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(pv);
    var part = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_vector_array_get(&part, pv, 0));
    return part;
}

/// `launchRowsNormed` for a 2-segment `[q_lora, kv_row]` attention input that writes the normed query `[rows, norm.cols]`
/// and the updated KV ring `[cap, kv_dim]` in one finish dispatch, eliminating `ropeKvRing`.
pub fn launchRowsNormedRing(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, kernel: mlx.mlx_fast_metal_kernel, bounds: [3]c_int, pin: ?PinnedCfg, norm: Norm, kr: KvRing) !NormedRingOut {
    const part = try launchRowsNormedRingPart(s, x, trellis, suh, svh, l, g, kernel, bounds, pin, norm, kr);
    defer _ = mlx.mlx_array_free(part);
    const fkey = RowsFinishRmsRingKey{ .out_dim = l.out_dim, .rows = l.rows, .nsplit = g.nsplit, .out_dt = l.out_dt, .norm = norm.cols, .kv_dim = kr.kv_dim, .rd = kr.rd, .qat = kr.qat, .cap = kr.cap };
    if (kr.qout_in_place.ctx != null) {
        const fcfg_ip = rows_finish_rms_ring_ip_cfgs.get(fkey) orelse blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            const threads = @divExact(l.out_dim, 4);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.rows, norm.cols }, 2, l.out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ kr.cap, kr.kv_dim }, 2, l.out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", l.out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, l.rows * threads, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, threads, 1, 1));
            inline for (.{ "ODIM", "ROWS", "NSPLIT", "NORM", "KV_D", "RD", "QAT", "CAP" }, .{ l.out_dim, l.rows, g.nsplit, norm.cols, kr.kv_dim, kr.rd, @as(c_int, @intFromBool(kr.qat)), kr.cap }) |name, v|
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
            rows_finish_rms_ring_ip_cfgs.put(fkey, c);
            break :blk c;
        };
        const fk_ip = try kernels.getNamedKernel(&rows_finish_rms_ring_ip_kernel, "sushi_exl3_rows_finish_rms_ring_ip", &.{ "part", "svh", "w", "eps", "kw", "freqs", "pos" }, &.{ "qout", "rout" }, ROWS_FINISH_RMS_RING_IP_SOURCE, ROWS_RING_HELPERS);
        const ins = [_]mlx.mlx_array{ part, svh, norm.w, norm.eps, kr.kw, kr.freqs, kr.pos };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        if (host_side.applyInPlace(fk_ip, iv, fcfg_ip, s, &.{ kr.qout_in_place, kr.ring })) |rc| {
            try mlx.check(rc);
            return .{ .q = kr.qout_in_place, .ring = kr.ring, .in_place = true };
        }
    }
    const fcfg = rows_finish_rms_ring_cfgs.get(fkey) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const threads = @divExact(l.out_dim, 4);
        const elem_bytes: c_int = if (l.out_dt == .float32) 4 else 2;
        const row_vecs = @divExact(kr.kv_dim * elem_bytes, 16);
        const ctgs = @divFloor(kr.cap * row_vecs + threads - 1, threads);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.rows, norm.cols }, 2, l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ kr.cap, kr.kv_dim }, 2, l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, (l.rows + ctgs) * threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, threads, 1, 1));
        inline for (.{ "ODIM", "ROWS", "NSPLIT", "NORM", "KV_D", "RD", "QAT" }, .{ l.out_dim, l.rows, g.nsplit, norm.cols, kr.kv_dim, kr.rd, @as(c_int, @intFromBool(kr.qat)) }) |name, v|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
        rows_finish_rms_ring_cfgs.put(fkey, c);
        break :blk c;
    };
    const fk = try kernels.getNamedKernel(&rows_finish_rms_ring_kernel, "sushi_exl3_rows_finish_rms_ring", &.{ "part", "svh", "w", "eps", "kw", "freqs", "pos", "ring" }, &.{ "qout", "rout" }, ROWS_FINISH_RMS_RING_SOURCE, ROWS_RING_HELPERS);
    const ov = try kernels.applyOuts(s, fk, &.{ part, svh, norm.w, norm.eps, kr.kw, kr.freqs, kr.pos, kr.ring }, fcfg, 2);
    defer _ = mlx.mlx_vector_array_free(ov);
    var qout = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(qout);
    var rout = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rout);
    try mlx.check(mlx.mlx_vector_array_get(&qout, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&rout, ov, 1));
    return .{ .q = qout, .ring = rout, .in_place = false };
}

/// Pure geometry, dtype, and codebook contract for `launchRowsRope` (`sushi_exl3_rows_nax_rope_{scalar,pair1}` when folded).
pub fn ropeKernelFits(l: RowsLaunch, g: RowsGeom, cb: exl3.Codebook) bool {
    if (l.groups != 1 or l.thru or l.rows < 1 or l.rows > geomRowsMax(g)) return false;
    if (l.ot_stride != 0 and g.smat) return false;
    if (rowsFolds(g)) return g.nax and g.tgrp == 4 and (g.kph == 1 or g.kph == 2 or g.kph == 4) and
        (g.unr == 2 or (g.unr == 1 and g.kph == 1 and cb != .pair1)) and
        l.xDt() == l.out_dt;
    return true;
}

pub fn ropeDimsFit(out_dim: c_int, rp: Rope) bool {
    if (rp.hd < 128 or @rem(rp.hd, 128) != 0 or @rem(out_dim, rp.hd) != 0) return false;
    if (rp.rd <= 0 or @rem(rp.rd, 32) != 0 or rp.rd > rp.hd) return false;
    if (mlx.mlx_array_dtype(rp.freqs) != .float32 or mlx.mlx_array_dtype(rp.pos) != .int32) return false;
    return true;
}

pub fn ropeFits(l: RowsLaunch, g: RowsGeom, rp: Rope) bool {
    if (dyn_rows or !ropeKernelFits(l, g, kernels.activeDecode().codebook)) return false;
    return ropeDimsFit(l.out_dim, rp);
}

/// `rowsFinish` with tail RoPE folded into the output store (`sushi_exl3_rows_finish_rope`).
pub fn rowsFinishRope(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int, rp: Rope) !mlx.mlx_array {
    const fkey = RowsFinishRopeKey{ .out_dim = l.out_dim, .rows = l.rows, .nsplit = nsplit, .out_dt = l.out_dt, .hd = rp.hd, .rd = rp.rd };
    const fcfg = rows_finish_rope_cfgs.get(fkey) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.rows, l.out_dim }, 2, l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(l.out_dim, 128) * 32, l.rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        inline for (.{ "ODIM", "NSPLIT", "HD", "RD" }, .{ l.out_dim, nsplit, rp.hd, rp.rd }) |name, v|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
        rows_finish_rope_cfgs.put(fkey, c);
        break :blk c;
    };
    const fk = try kernels.getNamedKernel(&rows_finish_rope_kernel, "sushi_exl3_rows_finish_rope", &.{ "part", "svh", "freqs", "pos" }, &.{"y"}, ROWS_FINISH_ROPE_SOURCE, ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, fk, &.{ part, svh, rp.freqs, rp.pos }, fcfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// `launchRows` with tail RoPE folded into the output store (in `ROWS_NAX_ROPE_SOURCE` when folded, or in
/// `ROWS_FINISH_ROPE_SOURCE` when k-split), eliminating the full-query DRAM roundtrip in `ropeKvRing`.
pub fn launchRowsRope(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, g: RowsGeom, rp: Rope) !mlx.mlx_array {
    if (!ropeFits(l, g, rp)) return error.BadExl3Shape;
    const bounds: [3]c_int = @splat(l.out_dim);
    if (rowsFolds(g)) {
        const key = RowsNaxRopeKey{ .base = .{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = 1, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru, .ot_stride = l.ot_stride, .ot_lo = l.ot_lo }, .hd = rp.hd, .rd = rp.rd };
        const cfg = rows_nax_rope_cfgs.get(key) orelse blk: {
            const c = try buildRowsCfg(l, g, bounds, .{}, null, false);
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HD", rp.hd));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "RD", rp.rd));
            rows_nax_rope_cfgs.put(key, c);
            break :blk c;
        };
        const kernel = if (l.ot_stride != 0)
            try columnRopeKernel()
        else
            try kernel_src.codebookKernelWith(&rows_nax_rope_kernel, "sushi_exl3_rows_nax_rope", &ROWS_ROPE_INS, &.{"y"}, ROWS_NAX_ROPE_SOURCE, ROWS_NAX_FRAGS);
        const ov = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh, rp.freqs, rp.pos }, cfg, 1);
        defer _ = mlx.mlx_vector_array_free(ov);
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
        return y;
    }
    const part = try launchRowsParts(s, x, trellis, suh, svh, l, g);
    defer _ = mlx.mlx_array_free(part);
    return rowsFinishRope(s, part, svh, l, g.nsplit, rp);
}

pub const NAX_WIDE_CHUNK = 512;

fn widenedNaxGeometry(s: mlx.mlx_stream, l: RowsLaunch, g: RowsGeom) RowsGeom {
    if (!g.nax or g.tgrp != 4 or g.kph != 1 or g.unr != 2 or g.nsplit <= 1 or g.chunk > NAX_WIDE_CHUNK or
        l.rows != 1 or l.groups != 1 or l.n != 80 or l.out_dt != .bfloat16 or l.thru or
        !mlx.engine.isStream(s) or !kernels.activeDecode().codebook.isHashMask()) return g;
    const gpu = device.current();
    if (!gpu.has(.matrix_g17) or (gpu.class != .s and gpu.class != .d)) return g;
    if (gpu.class == .d and l.in_dim == 1280 and l.out_dim == 8192) return g;
    var wide = g;
    wide.tgrp = 8;
    return wide;
}

/// `launchRows` without its finish, for a launch that has one (`g` does not fold): the k-split partials
/// `[groups * rows * nsplit, out]` in f32, which `launchRowsFrom` reads.
pub fn launchRowsParts(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, geom: RowsGeom) !mlx.mlx_array {
    const g = if (l.ot_stride == 0 and l.in_dim == 1280 and (l.out_dim == 8192 or l.out_dim == 16384) and geom.nsplit == 5)
        widenedNaxGeometry(s, l, geom)
    else
        geom;
    if (rowsFolds(g)) return error.BadExl3Shape;
    if (l.ot_stride != 0 and (g.smat or l.thru or l.groups != 1)) return error.BadExl3Shape;
    const bounds: [3]c_int = @splat(l.out_dim);
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .thru = l.thru, .ot_stride = l.ot_stride, .ot_lo = l.ot_lo };
    const cfg = rows_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(l, g, bounds, .{}, null, false);
        rows_cfgs.put(key, c);
        break :blk c;
    };
    const k = if (l.ot_stride != 0)
        (if (g.nax) try columnKernel(true) else try columnKernel(false))
    else if (l.thru)
        try rowsThruKernel(g)
    else
        try rowsKernel(g);
    const ov = try kernels.applyOuts(s, k, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var part = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_vector_array_get(&part, ov, 0));
    return part;
}

/// `launchRows` whose input rows are `part`, the partials `launchRowsParts` made under `pend` (`xsvh` that launch's
/// svh): input column `g * pend.xodim + c` of row r is that launch's finished `[g, r, c]`. The bytes of the two launches
/// with a finish between them, one dispatch fewer. With `expand` (fitted to `l` and `g`) the finish expands the rows into it.
pub fn launchRowsFrom(s: mlx.mlx_stream, part: mlx.mlx_array, xsvh: mlx.mlx_array, pend: Pending, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, geom: RowsGeom, expand: ?Fitted) !mlx.mlx_array {
    const g = if (l.out_dim == 5120 and pend.xodim == 1024 and pend.xdt == .bfloat16 and geom.nsplit == 8 and
        ((l.in_dim == 2048 and pend.xsplit == 32) or (l.in_dim == 4096 and pend.xsplit == 16)))
        widenedNaxGeometry(s, l, geom)
    else
        geom;
    if (pend.xsplit < 1 or l.groups != 1 or @rem(pend.xodim, 128) != 0 or @rem(l.in_dim, pend.xodim) != 0) return error.BadExl3Shape;
    const fold = rowsFolds(g);
    const bounds: [3]c_int = @splat(l.out_dim);
    const key = RowsKey{ .in_dim = l.in_dim, .out_dim = l.out_dim, .rows = l.rows, .groups = 1, .n = l.n, .in_dt = l.xDt(), .out_dt = l.out_dt, .bounds = bounds, .geom = g, .pend = pend };
    const cfg = rows_cfgs.get(key) orelse blk: {
        const c = try buildRowsCfg(l, g, bounds, pend, null, false);
        rows_cfgs.put(key, c);
        break :blk c;
    };
    const ov = try kernels.applyOuts(s, try rowsPendKernel(g), &.{ part, trellis, suh, svh, xsvh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (fold) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    if (expand) |e| return rowsFinishExpand(s, y, svh, l, g.nsplit, e);
    return rowsFinish(s, y, svh, l, g.nsplit, bounds, null);
}

/// The streams a one-bank launch's row is expanded into by its finish: `x` `[rows, hc, out]` in the output's dtype,
/// `post` `[rows, hc]` and `comb` `[rows, hc, hc]` in f32. The launch then gives `[rows, hc, out]`.
pub const Expand = struct { x: mlx.mlx_array, post: mlx.mlx_array, comb: mlx.mlx_array };

/// Most streams a finish expands into.
pub const EXPAND_MAX_HC: c_int = 8;

/// The partials `part` of a bank launch that has a finish (`launchRowsParts`), finished with the banks side by side in
/// each row: `[rows, groups * out]`, the transpose of the bank-major rows without its copy.
pub fn rowsFinishRowMajor(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int) !mlx.mlx_array {
    const bounds: [3]c_int = @splat(l.out_dim);
    const key = RowsFinishKey{ .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .nsplit = nsplit, .out_dt = l.out_dt, .bounds = bounds };
    const cfg = rows_finish_row_major_cfgs.get(key) orelse blk: {
        const c = try buildFinishCfg(l, nsplit, bounds, null);
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GRP", l.groups));
        rows_finish_row_major_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernels.getNamedKernel(&rows_finish_row_major_kernel, "sushi_exl3_rows_finish_row_major", &.{ "part", "svh" }, &.{"y"}, ROWS_FINISH_ROW_MAJOR_SOURCE, ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, kernel, &.{ part, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_vector_array_get(&flat, ov, 0));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_reshape(&y, flat, &[_]c_int{ l.rows, l.groups * l.out_dim }, 2, s));
    return y;
}

/// An expand a launch's finish serves; only `fitExpand` makes one.
pub const Fitted = struct { e: Expand, hc: c_int };

/// `e` fitted to `(rows, out_dim, out_dt)` (independent of `RowsGeom`, shared by `fitExpand` and row-32 INT8).
pub fn fitExpandDims(rows: c_int, out_dim: c_int, out_dt: mlx.mlx_dtype, e: Expand) ?Fitted {
    const xs = mlx.getShape(e.x);
    if (xs.len != 3 or xs[0] != rows or xs[1] < 1 or xs[1] > EXPAND_MAX_HC or xs[2] != out_dim or mlx.mlx_array_dtype(e.x) != out_dt) return null;
    if (mlx.mlx_array_dtype(e.post) != .float32 or mlx.mlx_array_dtype(e.comb) != .float32) return null;
    return .{ .e = e, .hc = xs[1] };
}

/// `e` as the finish of `l` under `g` expands into it, or null where it cannot: a one-bank launch with a finish, in
/// the streams' dtype and shape.
pub fn fitExpand(l: RowsLaunch, g: RowsGeom, e: Expand) ?Fitted {
    if (l.groups != 1 or rowsFolds(g)) return null;
    return fitExpandDims(l.rows, l.out_dim, l.out_dt, e);
}

/// The partials `part` of the launch `f` was fitted to, finished into its streams.
pub fn rowsFinishExpand(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int, f: Fitted) !mlx.mlx_array {
    const hc = f.hc;
    const e = f.e;
    const key = RowsFinishExpandKey{ .out_dim = l.out_dim, .rows = l.rows, .nsplit = nsplit, .out_dt = l.out_dt, .hc = hc };
    const cfg = rows_finish_expand_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.rows, hc, l.out_dim }, 3, l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", l.out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(l.out_dim, 128) * 32, l.rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", l.out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSPLIT", nsplit));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HC", hc));
        rows_finish_expand_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernels.getNamedKernel(&rows_finish_expand_kernel, "sushi_exl3_rows_finish_expand", &.{ "part", "svh", "x", "post", "comb" }, &.{"y"}, ROWS_FINISH_EXPAND_SOURCE, ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, kernel, &.{ part, svh, e.x, e.post, e.comb }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Whether `g`'s launch leaves partials a finish sums (`launchRowsParts` serves it).
pub fn hasFinish(g: RowsGeom) bool {
    return !rowsFolds(g);
}

/// Row cap for the Stage-1 row-32 INT8/FP16 NAX multi-row entrypoints (kept opt-in while `NAX_ROWS_MAX = 16`).
pub const ROW32_I8_MAX: c_int = 32;

/// Fused single-pass row-1..32 FP16/BF16 NAX baseline (`8` SGs, `BN=128`, `32x16x16` MMA, 8 KB overlaid TG mem).
pub const ROWS_NAX_32_SOURCE: [:0]const u8 =
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\const uint IT = uint(IDIM) / TILE;
    \\const uint OT = uint(ODIM) / TILE;
    \\const uint KB_TOT = uint(IDIM) / 128u;
    \\const uint ob = uint(threadgroup_position_in_grid.x);
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint grp = uint(threadgroup_position_in_grid.z);
    \\const uint kb0 = (split * KB_TOT) / uint(NSPLIT);
    \\const uint kb1 = ((split + 1u) * KB_TOT) / uint(NSPLIT);
    \\const float psc = 0.08838834764831845f;
    \\const short2 origin = nax_origin(lane);
    \\const uint row_base = grp * uint(ROWS);
    \\const uint last_r = uint(ROWS) - 1u;
    \\const uint col_off = sg * 16u + uint(origin.x);
    \\const device uint *trellis_g = (const device uint *)trellis + (size_t)grp * (size_t)IT * (size_t)OT * PACKED_W;
    \\const device half *suh_g = suh + (size_t)grp * (size_t)IDIM;
    \\threadgroup union {
    \\  half prep[32 * 128];
    \\  float ep[16 * 128];
    \\} tgm;
    \\constexpr auto desc = matmul2d_descriptor(32, 16, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto dst = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\nax_zero(dst);
    \\const uint r0 = min(uint(origin.y), last_r);
    \\const uint r1 = min(uint(origin.y) + 8u, last_r);
    \\const uint r2 = min(uint(origin.y) + 16u, last_r);
    \\const uint r3 = min(uint(origin.y) + 24u, last_r);
    \\const threadgroup half *p0 = tgm.prep + r0 * 128u + uint(origin.x);
    \\const threadgroup half *p1 = tgm.prep + r1 * 128u + uint(origin.x);
    \\const threadgroup half *p2 = tgm.prep + r2 * 128u + uint(origin.x);
    \\const threadgroup half *p3 = tgm.prep + r3 * 128u + uint(origin.x);
    \\const device uint *wcol = trellis_g + (size_t)(ob * 8u + sg) * PACKED_W;
    \\for (uint kb = kb0; kb < kb1; kb++) {
    \\  if (kb > kb0) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const uint k = kb * 128u;
    \\  const float4 sh = float4(float(suh_g[k + lane]), float(suh_g[k + lane + 32u]), float(suh_g[k + lane + 64u]), float(suh_g[k + lane + 96u]));
    \\  for (uint r = sg; r < uint(ROWS); r += 8u) {
    \\    const auto xr = x + (size_t)(row_base + r) * (size_t)IDIM + k;
    \\    const float4 v = exl3_h128(float4(float(xr[lane]) * sh.x, float(xr[lane + 32u]) * sh.y, float(xr[lane + 64u]) * sh.z, float(xr[lane + 96u]) * sh.w), lane);
    \\    threadgroup half *pw = tgm.prep + r * 128u + lane;
    \\    pw[0] = half(v.x * psc); pw[32] = half(v.y * psc); pw[64] = half(v.z * psc); pw[96] = half(v.w * psc);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint t = 0u; t < 8u; t += 2u) {
    \\    nfrag wf[2];
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < 2u; u++) {
    \\      wf[u] = nax_wfrag_k<N>(wcol + (size_t)(kb * 8u + t + u) * (size_t)OT * PACKED_W, lane);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < 2u; u++) {
    \\      for (short s = 0; s < 8; s++) right[s] = wf[u][s];
    \\      const half4 v0 = *(const threadgroup half4 *)(p0 + (t + u) * 16u);
    \\      const half4 v1 = *(const threadgroup half4 *)(p1 + (t + u) * 16u);
    \\      const half4 v2 = *(const threadgroup half4 *)(p2 + (t + u) * 16u);
    \\      const half4 v3 = *(const threadgroup half4 *)(p3 + (t + u) * 16u);
    \\      for (uint c = 0u; c < 4u; c++) { left[c] = v0[c]; left[4u + c] = v1[c]; left[8u + c] = v2[c]; left[12u + c] = v3[c]; }
    \\      op.run(left, right, dst);
    \\    }
    \\  }
    \\}
    \\if (FOLD != 0) {
    \\  const uint ob_col = ob * 128u + lane;
    \\  const device half *sv_g = svh + (size_t)grp * (size_t)ODIM + ob_col;
    \\  const float4 sv = float4(float(sv_g[0]), float(sv_g[32]), float(sv_g[64]), float(sv_g[96]));
    \\  const float out_sc = exl3_out(psc);
    \\  for (uint pass = 0u; pass < 2u; pass++) {
    \\    const uint r_base = pass * 16u;
    \\    if (r_base >= uint(ROWS)) break;
    \\    const uint pass_rows = min(16u, uint(ROWS) - r_base);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (pass == 0u) {
    \\      if (uint(origin.y) < pass_rows) *(threadgroup float4 *)(tgm.ep + uint(origin.y) * 128u + col_off) = float4(dst[0], dst[1], dst[2], dst[3]);
    \\      if (uint(origin.y) + 8u < pass_rows) *(threadgroup float4 *)(tgm.ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(dst[4], dst[5], dst[6], dst[7]);
    \\    } else {
    \\      if (uint(origin.y) < pass_rows) *(threadgroup float4 *)(tgm.ep + uint(origin.y) * 128u + col_off) = float4(dst[8], dst[9], dst[10], dst[11]);
    \\      if (uint(origin.y) + 8u < pass_rows) *(threadgroup float4 *)(tgm.ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(dst[12], dst[13], dst[14], dst[15]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint lr = sg; lr < pass_rows; lr += 8u) {
    \\      const threadgroup float *pr = tgm.ep + lr * 128u + lane;
    \\      const float4 v = exl3_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\      const size_t yoff = (size_t)(row_base + r_base + lr) * (size_t)ODIM + ob_col;
    \\      exl3_store(y + yoff, v.x * out_sc * sv.x);
    \\      exl3_store(y + yoff + 32u, v.y * out_sc * sv.y);
    \\      exl3_store(y + yoff + 64u, v.z * out_sc * sv.z);
    \\      exl3_store(y + yoff + 96u, v.w * out_sc * sv.w);
    \\    }
    \\  }
    \\} else {
    \\  if (uint(origin.y) < uint(ROWS)) {
    \\    const size_t y0 = (size_t)((row_base + uint(origin.y)) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y0 + c, exl3_out(dst[c]));
    \\  }
    \\  if (uint(origin.y) + 8u < uint(ROWS)) {
    \\    const size_t y1 = (size_t)((row_base + uint(origin.y) + 8u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y1 + c, exl3_out(dst[4u + c]));
    \\  }
    \\  if (uint(origin.y) + 16u < uint(ROWS)) {
    \\    const size_t y2 = (size_t)((row_base + uint(origin.y) + 16u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y2 + c, exl3_out(dst[8u + c]));
    \\  }
    \\  if (uint(origin.y) + 24u < uint(ROWS)) {
    \\    const size_t y3 = (size_t)((row_base + uint(origin.y) + 24u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y3 + c, exl3_out(dst[12u + c]));
    \\  }
    \\}
;

/// Pre-prepared row-1..32 FP16/BF16 NAX baseline (`prepareIndexed` + `8` SGs `32x16x16` MMA + fused epilogue)
/// so the microbench isolates pure INT8 NAX ALU speedup from L2-resident input preparation.
pub const ROWS_NAX_32_PREPARED_SOURCE: [:0]const u8 =
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\const uint IT = uint(IDIM) / TILE;
    \\const uint OT = uint(ODIM) / TILE;
    \\const uint KB_TOT = uint(IDIM) / 128u;
    \\const uint ob = uint(threadgroup_position_in_grid.x);
    \\const uint split = uint(threadgroup_position_in_grid.y);
    \\const uint grp = uint(threadgroup_position_in_grid.z);
    \\const uint kb0 = (split * KB_TOT) / uint(NSPLIT);
    \\const uint kb1 = ((split + 1u) * KB_TOT) / uint(NSPLIT);
    \\const float psc = 0.08838834764831845f;
    \\const short2 origin = nax_origin(lane);
    \\const uint row_base = grp * uint(ROWS);
    \\const uint last_r = uint(ROWS) - 1u;
    \\const uint col_off = sg * 16u + uint(origin.x);
    \\const device uint *trellis_g = (const device uint *)trellis + (size_t)grp * (size_t)IT * (size_t)OT * PACKED_W;
    \\threadgroup float ep[16 * 128];
    \\constexpr auto desc = matmul2d_descriptor(32, 16, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto dst = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\nax_zero(dst);
    \\const uint r0 = min(uint(origin.y), last_r);
    \\const uint r1 = min(uint(origin.y) + 8u, last_r);
    \\const uint r2 = min(uint(origin.y) + 16u, last_r);
    \\const uint r3 = min(uint(origin.y) + 24u, last_r);
    \\const device half *p0 = x + (size_t)(row_base + r0) * (size_t)IDIM + uint(origin.x);
    \\const device half *p1 = x + (size_t)(row_base + r1) * (size_t)IDIM + uint(origin.x);
    \\const device half *p2 = x + (size_t)(row_base + r2) * (size_t)IDIM + uint(origin.x);
    \\const device half *p3 = x + (size_t)(row_base + r3) * (size_t)IDIM + uint(origin.x);
    \\const device uint *wcol = trellis_g + (size_t)(ob * 8u + sg) * PACKED_W;
    \\const uint t0 = kb0 * 8u;
    \\const uint t1 = kb1 * 8u;
    \\for (uint t = t0; t < t1; t += 2u) {
    \\  nfrag wf[2];
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; u++) {
    \\    wf[u] = nax_wfrag_k<N>(wcol + (size_t)(t + u) * (size_t)OT * PACKED_W, lane);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; u++) {
    \\    for (short s = 0; s < 8; s++) right[s] = wf[u][s];
    \\    const half4 v0 = *(const device half4 *)(p0 + (t + u) * 16u);
    \\    const half4 v1 = *(const device half4 *)(p1 + (t + u) * 16u);
    \\    const half4 v2 = *(const device half4 *)(p2 + (t + u) * 16u);
    \\    const half4 v3 = *(const device half4 *)(p3 + (t + u) * 16u);
    \\    for (uint c = 0u; c < 4u; c++) { left[c] = v0[c]; left[4u + c] = v1[c]; left[8u + c] = v2[c]; left[12u + c] = v3[c]; }
    \\    op.run(left, right, dst);
    \\  }
    \\}
    \\if (FOLD != 0) {
    \\  const uint ob_col = ob * 128u + lane;
    \\  const device half *sv_g = svh + (size_t)grp * (size_t)ODIM + ob_col;
    \\  const float4 sv = float4(float(sv_g[0]), float(sv_g[32]), float(sv_g[64]), float(sv_g[96]));
    \\  const float out_sc = exl3_out(psc);
    \\  for (uint pass = 0u; pass < 2u; pass++) {
    \\    const uint r_base = pass * 16u;
    \\    if (r_base >= uint(ROWS)) break;
    \\    const uint pass_rows = min(16u, uint(ROWS) - r_base);
    \\    if (pass > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (pass == 0u) {
    \\      if (uint(origin.y) < pass_rows) *(threadgroup float4 *)(ep + uint(origin.y) * 128u + col_off) = float4(dst[0], dst[1], dst[2], dst[3]);
    \\      if (uint(origin.y) + 8u < pass_rows) *(threadgroup float4 *)(ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(dst[4], dst[5], dst[6], dst[7]);
    \\    } else {
    \\      if (uint(origin.y) < pass_rows) *(threadgroup float4 *)(ep + uint(origin.y) * 128u + col_off) = float4(dst[8], dst[9], dst[10], dst[11]);
    \\      if (uint(origin.y) + 8u < pass_rows) *(threadgroup float4 *)(ep + (uint(origin.y) + 8u) * 128u + col_off) = float4(dst[12], dst[13], dst[14], dst[15]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint lr = sg; lr < pass_rows; lr += 8u) {
    \\      const threadgroup float *pr = ep + lr * 128u + lane;
    \\      const float4 v = exl3_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
    \\      const size_t yoff = (size_t)(row_base + r_base + lr) * (size_t)ODIM + ob_col;
    \\      exl3_store(y + yoff, v.x * out_sc * sv.x);
    \\      exl3_store(y + yoff + 32u, v.y * out_sc * sv.y);
    \\      exl3_store(y + yoff + 64u, v.z * out_sc * sv.z);
    \\      exl3_store(y + yoff + 96u, v.w * out_sc * sv.w);
    \\    }
    \\  }
    \\} else {
    \\  if (uint(origin.y) < uint(ROWS)) {
    \\    const size_t y0 = (size_t)((row_base + uint(origin.y)) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y0 + c, exl3_out(dst[c]));
    \\  }
    \\  if (uint(origin.y) + 8u < uint(ROWS)) {
    \\    const size_t y1 = (size_t)((row_base + uint(origin.y) + 8u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y1 + c, exl3_out(dst[4u + c]));
    \\  }
    \\  if (uint(origin.y) + 16u < uint(ROWS)) {
    \\    const size_t y2 = (size_t)((row_base + uint(origin.y) + 16u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y2 + c, exl3_out(dst[8u + c]));
    \\  }
    \\  if (uint(origin.y) + 24u < uint(ROWS)) {
    \\    const size_t y3 = (size_t)((row_base + uint(origin.y) + 24u) * uint(NSPLIT) + split) * (size_t)ODIM + ob * 128u + col_off;
    \\    for (uint c = 0u; c < 4u; c++) exl3_store(y + y3 + c, exl3_out(dst[12u + c]));
    \\  }
    \\}
;

const Row32I8Key = struct {
    stride: c_int = 0,
    lo: c_int = 0,
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    nsplit: c_int,
    n: u32,
    out_dt: mlx.mlx_dtype,
    inv_sw_h_bits: u16,
};

const Row32F16Key = struct {
    in_dim: c_int,
    out_dim: c_int,
    rows: c_int,
    groups: c_int,
    nsplit: c_int,
    n: u32,
    out_dt: mlx.mlx_dtype,
};

var columns_row32_i8_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var dense_row32_i8_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_i8_single_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_32_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_32_prep_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var dense_row32_i8_cfgs: kernel_src.CfgCache(Row32I8Key, 256) = .{};
var rows_nax_i8_single_cfgs: kernel_src.CfgCache(Row32I8Key, 64) = .{};
var rows_nax_32_cfgs: kernel_src.CfgCache(Row32F16Key, 64) = .{};
var rows_nax_32_prep_cfgs: kernel_src.CfgCache(Row32F16Key, 64) = .{};

const Row32SlotsKey = struct { groups: c_int, rows: c_int };
var row32_slots_cache: side_cache.SideCache(Row32SlotsKey, 64) = .{};

pub const Row32ScopeList = std.ArrayList(struct { key: Row32SlotsKey, arr: mlx.mlx_array });

/// Per-execution `projectRowsI8` slot-index table scope (mirrors `linear.GemmScope`): built once per `(groups, rows)`
/// on the active Cooler arena so dry recording and live narrow execution share identical traces with zero `PlanEscape`.
var row32_scope: ?Row32ScopeList = null;

pub fn beginRow32Scope() void {
    std.debug.assert(row32_scope == null);
    row32_scope = .empty;
}

pub fn endRow32Scope() void {
    var list = row32_scope.?;
    for (list.items) |e| _ = mlx.mlx_array_free(e.arr);
    list.deinit(std.heap.page_allocator);
    row32_scope = null;
}

pub fn suspendRow32Scope() ?Row32ScopeList {
    const saved = row32_scope;
    row32_scope = null;
    return saved;
}

pub fn resumeRow32Scope(saved: ?Row32ScopeList) void {
    std.debug.assert(row32_scope == null);
    row32_scope = saved;
}

fn buildRow32Slots(groups: c_int, rows: c_int) !mlx.mlx_array {
    const total: usize = @intCast(groups * rows);
    const buf = try std.heap.page_allocator.alloc(u32, total);
    defer std.heap.page_allocator.free(buf);
    for (0..@as(usize, @intCast(groups))) |g| {
        const base = g * @as(usize, @intCast(rows));
        @memset(buf[base .. base + @as(usize, @intCast(rows))], @intCast(g));
    }
    return host_side.made(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{@intCast(total)}, 1, .uint32));
}

fn getRow32Slots(s: mlx.mlx_stream, groups: c_int, rows: c_int) !struct { arr: mlx.mlx_array, owned: bool } {
    const key = Row32SlotsKey{ .groups = groups, .rows = rows };
    if (row32_scope) |*list| {
        for (list.items) |e| if (std.meta.eql(e.key, key)) return .{ .arr = e.arr, .owned = false };
        const scope = host_side.enter(s);
        defer scope.end();
        const made = try buildRow32Slots(groups, rows);
        list.append(std.heap.page_allocator, .{ .key = key, .arr = made }) catch {
            _ = mlx.mlx_array_free(made);
            return error.OutOfMemory;
        };
        return .{ .arr = made, .owned = false };
    }
    const side = host_side.of(s);
    if (row32_slots_cache.get(side, key)) |hit| return .{ .arr = hit, .owned = false };
    const scope = host_side.enter(s);
    defer scope.end();
    const made = try buildRow32Slots(groups, rows);
    const kept = try row32_slots_cache.put(side, key, made);
    return .{ .arr = kept, .owned = false };
}

/// Auto K-split heuristic for 8-SG `BN=128` row-32 kernels: targets >= 256 threadgroups across output blocks
/// and groups, folding (`NSPLIT = 1`) whenever `groups * (out_dim / 128) >= 256`.
pub fn row32AutoNsplit(in_dim: c_int, out_dim: c_int, groups: c_int) c_int {
    if (in_dim < 128 or out_dim < 128 or groups <= 0) return 1;
    const ob_total = @divFloor(out_dim, 128) * groups;
    const kb_tot = @divFloor(in_dim, 128);
    if (ob_total <= 0 or ob_total >= 256 or kb_tot <= 1) return 1;
    const want = @divFloor(256 + ob_total - 1, ob_total);
    const min_kb: c_int = if (ob_total <= 8) 1 else 2;
    const cap = @min(@as(c_int, 20), @max(@as(c_int, 1), @divFloor(kb_tot, min_kb)));
    const clamped = @min(want, cap);
    // Prefer an exact divisor of `kb_tot` within [clamped, min(cap, clamped + 2)] for balanced splits.
    var cand = clamped;
    const hi = @min(cap, clamped + 2);
    while (cand <= hi) : (cand += 1) {
        if (@rem(kb_tot, cand) == 0) return cand;
    }
    return clamped;
}

fn buildRow32I8Cfg(key: Row32I8Key) !mlx.mlx_fast_metal_kernel_config {
    const fold = key.nsplit == 1;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const out_shape = [_]c_int{ key.groups * if (fold) key.rows else key.rows * key.nsplit, key.out_dim };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, if (fold) key.out_dt else .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(key.out_dim, 128) * 256, key.nsplit, key.groups));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
    inline for (
        .{ "IDIM", "ODIM", "ROWS", "GROUPS", "NSPLIT", "FOLD", "NHW", "INV_SW_H" },
        .{ key.in_dim, key.out_dim, key.rows, key.groups, key.nsplit, @as(c_int, @intFromBool(fold)), @as(c_int, @intCast(key.n)), @as(c_int, @intCast(key.inv_sw_h_bits)) },
    ) |name, v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
    if (key.stride != 0) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_STRIDE", key.stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_LO", key.lo));
    }
    return c;
}

fn buildRow32F16Cfg(key: Row32F16Key) !mlx.mlx_fast_metal_kernel_config {
    const fold = key.nsplit == 1;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const out_shape = [_]c_int{ key.groups * if (fold) key.rows else key.rows * key.nsplit, key.out_dim };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, if (fold) key.out_dt else .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(key.out_dim, 128) * 256, key.nsplit, key.groups));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
    inline for (
        .{ "IDIM", "ODIM", "ROWS", "GROUPS", "NSPLIT", "FOLD", "NHW" },
        .{ key.in_dim, key.out_dim, key.rows, key.groups, key.nsplit, @as(c_int, @intFromBool(fold)), @as(c_int, @intCast(key.n)) },
    ) |name, v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
    return c;
}

/// Projects L2-resident pre-quantized `PreparedI8` (`[groups * rows, in_dim]`, `1 <= rows <= 32`) via the
/// precompiled `sushi_exl3_dense_row32_i8` kernel with fused `H128 * svh` epilogue when `nsplit == 1`, or
/// `rowsFinish` when `nsplit > 1`.
pub fn projectRowsI8Prepared(
    s: mlx.mlx_stream,
    prepared: kernels.PreparedI8,
    trellis: mlx.mlx_array,
    svh: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    nsplit_opt: ?c_int,
) !mlx.mlx_array {
    return projectRowsI8PreparedView(s, prepared, trellis, svh, out_dt, nsplit_opt, null);
}

/// Raw `sushi_exl3_dense_row32_i8[_columns]` dispatch: returns finished `[groups * rows, out_dim]` in `out_dt`
/// when `nsplit == 1` (`FOLD = 1`), or f32 partials `[groups * rows * nsplit, out_dim]` when `nsplit > 1` (`FOLD = 0`).
fn launchDenseRow32I8(
    s: mlx.mlx_stream,
    prepared: kernels.PreparedI8,
    trellis: mlx.mlx_array,
    svh: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    nsplit: c_int,
    columns: ?kernels.TileView,
) !struct { arr: mlx.mlx_array, launch: RowsLaunch } {
    const xsh = mlx.getShape(prepared.q);
    const xssh = mlx.getShape(prepared.scales);
    const ts = mlx.getShape(trellis);
    if (xsh.len != 2 or xssh.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(prepared.q) != .int8 or mlx.mlx_array_dtype(prepared.scales) != .float32) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return error.BadExl3Shape;
    switch (out_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadExl3Shape,
    }
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xsh[0], groups) != 0) return error.BadExl3Shape;
    if (columns) |col| {
        if (groups != 1 or !tileViewFitsRow32(col, ts[ts.len - 3], ts[ts.len - 2])) return error.BadExl3Shape;
    }
    const rows = @divExact(xsh[0], groups);
    const in_dim = xsh[1];
    const out_tiles = if (columns) |col| col.ot else ts[ts.len - 2];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return error.BadExl3Shape;
    const out_dim = out_tiles * 16;
    if (xssh[0] != xsh[0] or xssh[1] * 128 != in_dim) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return error.BadExl3Shape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    if (!kernels.int8NaxServes(kernels.active_decode, rate, out_dim)) return error.BadExl3Shape;
    const ws = exl3.int8WeightScale(kernels.active_decode, rate) orelse return error.BadExl3Shape;
    const kb_tot = @divExact(in_dim, 128);
    if (nsplit < 1 or nsplit > kb_tot) return error.BadExl3Shape;
    const key = Row32I8Key{
        .stride = if (columns != null) ts[ts.len - 2] else 0,
        .lo = if (columns) |col| col.ot_lo else 0,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .rows = rows,
        .groups = groups,
        .nsplit = nsplit,
        .n = rate.n,
        .out_dt = if (nsplit == 1) out_dt else .float32,
        .inv_sw_h_bits = ws.inv_sw_h_bits,
    };
    const cfg = dense_row32_i8_cfgs.get(key) orelse blk: {
        const c = try buildRow32I8Cfg(key);
        dense_row32_i8_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernel_src.codebookKernelWith(
        if (columns != null) &columns_row32_i8_kernel else &dense_row32_i8_kernel,
        if (columns != null) "sushi_exl3_dense_row32_i8_columns" else "sushi_exl3_dense_row32_i8",
        &.{ "x", "xs", "trellis", "svh" },
        &.{"y"},
        if (columns != null) src_i8.DENSE_ROW32_I8_COLUMNS else src_i8.DENSE_ROW32_I8_SOURCE,
        ROWS_NAX_FRAGS,
    );
    const ov = try kernels.applyOuts(s, kernel, &.{ prepared.q, prepared.scales, trellis, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return .{
        .arr = y,
        .launch = .{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .n = rate.n, .out_dt = out_dt },
    };
}

/// Launches `prepareIndexedI8` + `sushi_exl3_dense_row32_i8[_columns]` leaving f32 k-split partials
/// `[groups * rows * nsplit, out_dim]` for `rowsFinishRowMajor`, `rowsFinishExpand`, `rowsFinishRope`, or `rowsFinishRms`.
pub fn launchRowsI8Parts(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    nsplit: c_int,
    columns: ?kernels.TileView,
) !mlx.mlx_array {
    if (nsplit <= 1) return error.BadExl3Shape;
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadExl3Shape;
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadExl3Shape;
    const rows = @divExact(xs[0], groups);
    const sl = try getRow32Slots(s, groups, rows);
    defer if (sl.owned) {
        _ = mlx.mlx_array_free(sl.arr);
    };
    var prepared = try kernels.prepareIndexedI8(s, x, suh, sl.arr);
    defer prepared.deinit();
    const res = try launchDenseRow32I8(s, prepared, trellis, svh, out_dt, nsplit, columns);
    return res.arr;
}

fn projectRowsI8PreparedView(
    s: mlx.mlx_stream,
    prepared: kernels.PreparedI8,
    trellis: mlx.mlx_array,
    svh: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    nsplit_opt: ?c_int,
    columns: ?kernels.TileView,
) !mlx.mlx_array {
    const xsh = mlx.getShape(prepared.q);
    const ts = mlx.getShape(trellis);
    if (xsh.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadExl3Shape;
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    const in_dim = xsh[1];
    const out_tiles = if (columns) |col| col.ot else ts[ts.len - 2];
    const out_dim = out_tiles * 16;
    const nsplit = nsplit_opt orelse row32AutoNsplit(in_dim, out_dim, groups);
    const res = try launchDenseRow32I8(s, prepared, trellis, svh, out_dt, nsplit, columns);
    if (nsplit == 1) return res.arr;
    defer _ = mlx.mlx_array_free(res.arr);
    return rowsFinish(s, res.arr, svh, res.launch, nsplit, @splat(out_dim), null);
}

/// Frees every array handle in `outs` and clears each slot to `.{}` so an outer `defer` free is safe.
pub fn freeZeroedArrays(outs: []mlx.mlx_array) void {
    for (outs) |*o| {
        _ = mlx.mlx_array_free(o.*);
        o.* = .{};
    }
}

/// Projects `x` `[rows, in_dim]` (`17..32` rows) through a stacked segmented bank in a single read of each
/// weight column (`sushi_exl3_dense_row32_i8[_columns]`), pairing `prepareIndexedI8` across adjacent segments
/// via `sushi_exl3_token_pair_unsorted_i8` and optionally fusing `norm_opt` (`q_norm`) into segment 0's finish.
pub fn projectRowsSegmentedI8Outs(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    bounds: [3]c_int,
    out_dt: mlx.mlx_dtype,
    norm_opt: ?Norm,
    outs: []mlx.mlx_array,
) !void {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or ts.len != 4 or ts[0] != 1) return error.BadExl3Shape;
    const rows = xs[0];
    const in_dim = xs[1];
    const out = ts[2] * 16;
    const plan = try parseSegBounds(out, bounds);
    if (outs.len != plan.count) return error.BadExl3Shape;
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[1] * 16 != in_dim) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != plan.count * @as(usize, @intCast(in_dim))) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(out))) return error.BadExl3Shape;

    const suh_sh = mlx.getShape(suh);
    var suh_2d_owned = false;
    var suh_2d = suh;
    if (!(suh_sh.len == 2 and suh_sh[0] == @as(c_int, @intCast(plan.count)) and suh_sh[1] == in_dim)) {
        suh_2d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&suh_2d, suh, &[_]c_int{ @intCast(plan.count), in_dim }, 2, s));
        suh_2d_owned = true;
    }
    defer if (suh_2d_owned) {
        _ = mlx.mlx_array_free(suh_2d);
    };

    const svh_sh = mlx.getShape(svh);
    var svh_1d_owned = false;
    var svh_1d = svh;
    if (!(svh_sh.len == 1 and svh_sh[0] == out)) {
        svh_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&svh_1d, svh, &[_]c_int{out}, 1, s));
        svh_1d_owned = true;
    }
    defer if (svh_1d_owned) {
        _ = mlx.mlx_array_free(svh_1d);
    };

    var suh_segs: [4]mlx.mlx_array = @splat(.{});
    defer for (suh_segs[0..plan.count]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var svh_segs: [4]mlx.mlx_array = @splat(.{});
    defer for (svh_segs[0..plan.count]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (0..plan.count) |si| {
        try mlx.check(mlx.mlx_slice(&suh_segs[si], suh_2d, &[_]c_int{ @intCast(si), 0 }, 2, &[_]c_int{ @intCast(si + 1), in_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_slice(&svh_segs[si], svh_1d, &[_]c_int{plan.starts[si]}, 1, &[_]c_int{plan.ends[si]}, 1, &[_]c_int{1}, 1, s));
    }

    const sl = try getRow32Slots(s, 1, rows);
    defer if (sl.owned) {
        _ = mlx.mlx_array_free(sl.arr);
    };

    var preps: [4]kernels.PreparedI8 = @splat(.{ .q = .{}, .scales = .{} });
    var prep_n: usize = 0;
    defer for (preps[0..prep_n]) |*p| p.deinit();

    var si_prep: usize = 0;
    while (si_prep < plan.count) {
        if (si_prep + 1 < plan.count) {
            const pair = try kernels.pairPrepareFromTokensI8(s, x, suh_segs[si_prep], suh_segs[si_prep + 1], sl.arr, null, in_dim, rows, 1);
            preps[si_prep] = pair.gate;
            preps[si_prep + 1] = pair.up;
            prep_n = si_prep + 2;
            si_prep += 2;
        } else {
            preps[si_prep] = try kernels.prepareIndexedI8(s, x, suh_segs[si_prep], sl.arr);
            prep_n = si_prep + 1;
            si_prep += 1;
        }
    }

    var made: usize = 0;
    errdefer freeZeroedArrays(outs[0..made]);
    for (0..plan.count) |si| {
        const lo = plan.starts[si];
        const hi = plan.ends[si];
        const seg_w = hi - lo;
        const col_view: ?kernels.TileView = if (plan.count == 1) null else .{
            .it_lo = 0,
            .it = ts[1],
            .ot_lo = @divExact(lo, 16),
            .ot = @divExact(seg_w, 16),
        };
        if (si == 0 and norm_opt != null) {
            const norm = norm_opt.?;
            const nsplit = row32AutoNsplit(in_dim, seg_w, 1);
            if (nsplit <= 1 or norm.cols != seg_w or seg_w > 4096) return error.BadExl3Shape;
            const res = try launchDenseRow32I8(s, preps[0], trellis, svh_segs[0], out_dt, nsplit, col_view);
            defer _ = mlx.mlx_array_free(res.arr);
            outs[0] = try rowsFinishRms(s, res.arr, svh_segs[0], res.launch, nsplit, @splat(seg_w), norm);
        } else {
            outs[si] = try projectRowsI8PreparedView(s, preps[si], trellis, svh_segs[si], out_dt, null, col_view);
        }
        made = si + 1;
    }
}

/// Projects `x` `[rows, in_dim]` (`17..32` rows) through two independent one-bank weights `(a, b)` using a single
/// `sushi_exl3_token_pair_unsorted_i8` activation quantization dispatch (reading `x` once) followed by two
/// `sushi_exl3_dense_row32_i8[_columns]` runs.
pub fn projectRowsPairI8(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    a_trellis: mlx.mlx_array,
    a_suh: mlx.mlx_array,
    a_svh: mlx.mlx_array,
    a_columns: ?kernels.TileView,
    b_trellis: mlx.mlx_array,
    b_suh: mlx.mlx_array,
    b_svh: mlx.mlx_array,
    b_columns: ?kernels.TileView,
    out_dt: mlx.mlx_dtype,
) ![2]mlx.mlx_array {
    const xs = mlx.getShape(x);
    if (xs.len != 2) return error.BadExl3Shape;
    const rows = xs[0];
    const in_dim = xs[1];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0) return error.BadExl3Shape;
    const sl = try getRow32Slots(s, 1, rows);
    defer if (sl.owned) {
        _ = mlx.mlx_array_free(sl.arr);
    };
    var pair = try kernels.pairPrepareFromTokensI8(s, x, a_suh, b_suh, sl.arr, null, in_dim, rows, 1);
    defer {
        pair.gate.deinit();
        pair.up.deinit();
    }
    const y0 = try projectRowsI8PreparedView(s, pair.gate, a_trellis, a_svh, out_dt, null, a_columns);
    errdefer _ = mlx.mlx_array_free(y0);
    const y1 = try projectRowsI8PreparedView(s, pair.up, b_trellis, b_svh, out_dt, null, b_columns);
    return .{ y0, y1 };
}

/// Row-1..32 INT8 NAX projection (`prepareIndexedI8` -> `sushi_exl3_dense_row32_i8` [-> `rowsFinish` if `nsplit > 1`]).
/// Opt-in Stage-1 entrypoint; leaves `NAX_ROWS_MAX = 16` and production `projectRows` untouched.
pub fn projectRowsI8(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
) !mlx.mlx_array {
    return projectRowsI8As(s, x, trellis, suh, svh, nsplit_opt, null);
}

/// `projectRowsI8` with an optional output dtype override (`out_dt_opt`, e.g. `.float32` for `Mode.out_f32`).
pub fn projectRowsI8As(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
    out_dt_opt: ?mlx.mlx_dtype,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return error.BadExl3Shape;
    const out_dt = out_dt_opt orelse mlx.mlx_array_dtype(x);
    switch (out_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadExl3Shape,
    }
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadExl3Shape;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return error.BadExl3Shape;
    const out_dim = out_tiles * 16;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(in_dim))) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return error.BadExl3Shape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    if (!kernels.int8NaxServes(kernels.active_decode, rate, out_dim)) return error.BadExl3Shape;
    if (exl3.int8WeightScale(kernels.active_decode, rate) == null) return error.BadExl3Shape;
    const kb_tot = @divExact(in_dim, 128);
    const nsplit = nsplit_opt orelse row32AutoNsplit(in_dim, out_dim, groups);
    if (nsplit < 1 or nsplit > kb_tot) return error.BadExl3Shape;
    const sl = try getRow32Slots(s, groups, rows);
    defer if (sl.owned) {
        _ = mlx.mlx_array_free(sl.arr);
    };
    var prepared = try kernels.prepareIndexedI8(s, x, suh, sl.arr);
    defer prepared.deinit();
    return projectRowsI8Prepared(s, prepared, trellis, svh, out_dt, nsplit);
}

/// True single-pass fused row-1..32 INT8 NAX projection (in-TG `suh * H128 -> int8` + INT8 NAX + fused epilogue).
/// Provided alongside `projectRowsI8` for M5 Ultra microbench ablation of per-TG prep vs L2-prequant.
pub fn projectRowsI8SinglePass(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(trellis) != .uint16) return error.BadExl3Shape;
    const out_dt = mlx.mlx_array_dtype(x);
    switch (out_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadExl3Shape,
    }
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadExl3Shape;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return error.BadExl3Shape;
    const out_dim = out_tiles * 16;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(in_dim))) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return error.BadExl3Shape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    if (!kernels.int8NaxServes(kernels.active_decode, rate, out_dim)) return error.BadExl3Shape;
    const ws = exl3.int8WeightScale(kernels.active_decode, rate) orelse return error.BadExl3Shape;
    const kb_tot = @divExact(in_dim, 128);
    const nsplit = nsplit_opt orelse row32AutoNsplit(in_dim, out_dim, groups);
    if (nsplit < 1 or nsplit > kb_tot) return error.BadExl3Shape;
    const key = Row32I8Key{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .nsplit = nsplit, .n = rate.n, .out_dt = out_dt, .inv_sw_h_bits = ws.inv_sw_h_bits };
    const cfg = rows_nax_i8_single_cfgs.get(key) orelse blk: {
        const c = try buildRow32I8Cfg(key);
        rows_nax_i8_single_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernel_src.codebookKernelWith(
        &rows_nax_i8_single_kernel,
        "sushi_exl3_rows_nax_i8_single",
        &ROWS_INS,
        &.{"y"},
        src_i8.ROWS_NAX_I8_SINGLE_SOURCE,
        ROWS_NAX_FRAGS,
    );
    const ov = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (nsplit == 1) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    const l: RowsLaunch = .{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .n = rate.n, .out_dt = out_dt };
    return rowsFinish(s, y, svh, l, nsplit, @splat(out_dim), null);
}

/// Fused single-pass row-1..32 FP16/BF16 NAX baseline (`8` SGs `32x16x16`) to separate 2x weight reuse from INT8 NAX.
pub fn projectRowsNax32(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(trellis) != .uint16 or !kernels.gemmNaxOn()) return error.BadExl3Shape;
    const out_dt = mlx.mlx_array_dtype(x);
    switch (out_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadExl3Shape,
    }
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadExl3Shape;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return error.BadExl3Shape;
    const out_dim = out_tiles * 16;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(in_dim))) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return error.BadExl3Shape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    const kb_tot = @divExact(in_dim, 128);
    const nsplit = nsplit_opt orelse row32AutoNsplit(in_dim, out_dim, groups);
    if (nsplit < 1 or nsplit > kb_tot) return error.BadExl3Shape;
    const key = Row32F16Key{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .nsplit = nsplit, .n = rate.n, .out_dt = out_dt };
    const cfg = rows_nax_32_cfgs.get(key) orelse blk: {
        const c = try buildRow32F16Cfg(key);
        rows_nax_32_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernel_src.codebookKernelWith(
        &rows_nax_32_kernel,
        "sushi_exl3_rows_nax_32",
        &ROWS_INS,
        &.{"y"},
        ROWS_NAX_32_SOURCE,
        ROWS_NAX_FRAGS,
    );
    const ov = try kernels.applyOuts(s, kernel, &.{ x, trellis, suh, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (nsplit == 1) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    const l: RowsLaunch = .{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .n = rate.n, .out_dt = out_dt };
    return rowsFinish(s, y, svh, l, nsplit, @splat(out_dim), null);
}

/// Pre-prepared row-1..32 FP16/BF16 NAX baseline (`prepareIndexed` -> `8` SGs `32x16x16` + fused epilogue).
pub fn projectRowsNax32Prepared(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    suh: mlx.mlx_array,
    svh: mlx.mlx_array,
    nsplit_opt: ?c_int,
) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(trellis);
    if (xs.len != 2 or !(ts.len == 3 or ts.len == 4)) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(trellis) != .uint16 or !kernels.gemmNaxOn()) return error.BadExl3Shape;
    const out_dt = mlx.mlx_array_dtype(x);
    switch (out_dt) {
        .float16, .bfloat16, .float32 => {},
        else => return error.BadExl3Shape,
    }
    const groups: c_int = if (ts.len == 4) ts[0] else 1;
    if (groups < 1 or @rem(xs[0], groups) != 0) return error.BadExl3Shape;
    const rows = @divExact(xs[0], groups);
    const in_dim = xs[1];
    const out_tiles = ts[ts.len - 2];
    if (rows < 1 or rows > ROW32_I8_MAX or in_dim <= 0 or @rem(in_dim, 128) != 0 or ts[ts.len - 3] * 16 != in_dim or out_tiles <= 0 or @rem(out_tiles, 8) != 0) return error.BadExl3Shape;
    const out_dim = out_tiles * 16;
    if (mlx.mlx_array_dtype(suh) != .float16 or mlx.mlx_array_size(suh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(in_dim))) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(svh) != .float16 or mlx.mlx_array_size(svh) != @as(usize, @intCast(groups)) * @as(usize, @intCast(out_dim))) return error.BadExl3Shape;
    const rate = try kernels.packedRate(ts[ts.len - 1]);
    const kb_tot = @divExact(in_dim, 128);
    const nsplit = nsplit_opt orelse row32AutoNsplit(in_dim, out_dim, groups);
    if (nsplit < 1 or nsplit > kb_tot) return error.BadExl3Shape;
    const sl = try getRow32Slots(s, groups, rows);
    defer if (sl.owned) {
        _ = mlx.mlx_array_free(sl.arr);
    };
    const prep = try kernels.prepareIndexed(s, x, suh, sl.arr);
    defer _ = mlx.mlx_array_free(prep);
    const key = Row32F16Key{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .nsplit = nsplit, .n = rate.n, .out_dt = out_dt };
    const cfg = rows_nax_32_prep_cfgs.get(key) orelse blk: {
        const c = try buildRow32F16Cfg(key);
        rows_nax_32_prep_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernel_src.codebookKernelWith(
        &rows_nax_32_prep_kernel,
        "sushi_exl3_rows_nax_32_prep",
        &.{ "x", "trellis", "svh" },
        &.{"y"},
        ROWS_NAX_32_PREPARED_SOURCE,
        ROWS_NAX_FRAGS,
    );
    const ov = try kernels.applyOuts(s, kernel, &.{ prep, trellis, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    if (nsplit == 1) {
        const whole = y;
        y = mlx.mlx_array_new();
        return whole;
    }
    const l: RowsLaunch = .{ .in_dim = in_dim, .out_dim = out_dim, .rows = rows, .groups = groups, .n = rate.n, .out_dt = out_dt };
    return rowsFinish(s, y, svh, l, nsplit, @splat(out_dim), null);
}

fn buildFinishCfg(l: RowsLaunch, nsplit: c_int, bounds: [3]c_int, tmpl_rows: ?c_int) !mlx.mlx_fast_metal_kernel_config {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ l.groups * l.rows, l.out_dim }, 2, l.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", if (l.thru) .bfloat16 else l.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(l.out_dim, 128) * 32, l.rows, l.groups));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", l.out_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS", tmpl_rows orelse l.rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSPLIT", nsplit));
    inline for (.{ "SB1", "SB2", "SB3" }, 0..) |name, i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, bounds[i]));
    return c;
}

fn rowsFinish(s: mlx.mlx_stream, part: mlx.mlx_array, svh: mlx.mlx_array, l: RowsLaunch, nsplit: c_int, bounds: [3]c_int, pin: ?mlx.mlx_fast_metal_kernel_config) !mlx.mlx_array {
    const key = RowsFinishKey{ .out_dim = l.out_dim, .rows = l.rows, .groups = l.groups, .nsplit = nsplit, .out_dt = l.out_dt, .bounds = bounds, .thru = l.thru };
    const cfg = pin orelse rows_finish_cfgs.get(key) orelse blk: {
        const c = try buildFinishCfg(l, nsplit, bounds, null);
        rows_finish_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = if (l.thru)
        try kernels.getNamedKernel(&rows_finish_thru_kernel, "sushi_exl3_rows_finish_thru", &.{ "part", "svh" }, &.{"y"}, ROWS_FINISH_THRU_SOURCE, ROWS_HELPERS)
    else
        try kernels.getNamedKernel(&rows_finish_kernel, "sushi_exl3_rows_finish", &.{ "part", "svh" }, &.{"y"}, ROWS_FINISH_SOURCE, ROWS_HELPERS);
    const ov = try kernels.applyOuts(s, kernel, &.{ part, svh }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// The multi-row kernels preparing each row from the next row's activations: the defect the
/// multi-row parity bar must convict.
const ROWS_ROW_MUTANT = .{ "x + (size_t)r * uint(IDIM) + k;", "x + (size_t)((r + 1u) % uint(ROWS)) * uint(IDIM) + k;" };

var rows_mutant_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_smat_mutant_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var rows_nax_mutant_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

fn rowsMutantKernel(g: RowsGeom) !mlx.mlx_fast_metal_kernel {
    if (g.nax) return kernel_src.codebookKernelWith(&rows_nax_mutant_kernel, "sushi_exl3_rows_nax_row_mutant", &ROWS_INS, &.{"y"}, src_f16.metalReplaceFound(ROWS_NAX_SOURCE, ROWS_ROW_MUTANT[0], ROWS_ROW_MUTANT[1]), ROWS_NAX_FRAGS);
    if (g.smat) return kernel_src.codebookKernelWith(&rows_smat_mutant_kernel, "sushi_exl3_rows_smat_row_mutant", &ROWS_INS, &.{"y"}, src_f16.metalReplaceFound(ROWS_SMAT_SOURCE, ROWS_ROW_MUTANT[0], ROWS_ROW_MUTANT[1]), ROWS_SMAT_FRAGS);
    return kernel_src.codebookKernelWith(&rows_mutant_kernel, "sushi_exl3_rows_row_mutant", &ROWS_INS, &.{"y"}, src_f16.metalReplaceFound(ROWS_SOURCE, ROWS_ROW_MUTANT[0], ROWS_ROW_MUTANT[1]), ROWS_HELPERS);
}

/// The unnormalized 128-point Walsh-Hadamard transform, in f64.
fn hadamard128F64(v: *[exl3.HAD_DIM]f64) void {
    var h: usize = 1;
    while (h < exl3.HAD_DIM) : (h *= 2) {
        var i: usize = 0;
        while (i < exl3.HAD_DIM) : (i += 2 * h) {
            for (i..i + h) |j| {
                const a = v[j];
                v[j] = a + v[j + h];
                v[j + h] = a - v[j + h];
            }
        }
    }
}

pub const RowsCase = struct {
    n: u32,
    in_dim: usize,
    out_dim: usize,
    rows: usize,
    seed: u64,
    geom: ?RowsGeom = null,
    mutate: kernels.Exl3Mutation = .none,
    mutant_rows: bool = false,
};

/// `projectRows` and `projectIndexed` (each row its own slot) against the f64 projection of the same
/// decoded weights. A projection's output is an orthonormal rotation (psc * H128) of its inner sums, so
/// each 128-wide output block is scored in inner space: its error L2 (over svh) against the L2 of the
/// block's summand magnitudes, the inner bar's scale. A correct arm carries the prepared input's and the
/// output's f16 stores, `projectIndexed` also the inner's, and f32 accumulations `in_dim` and 128 deep.
pub fn rowsParityStats(c: RowsCase) !kernels.Exl3GemmParityStats {
    const dec: exl3.Decode = .{ .codebook = .mcg, .window = .w15 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rate: exl3.Rate = .{ .n = c.n };
    const it = c.in_dim / 16;
    const ot = c.out_dim / 16;
    const nh = rate.halfwords();
    var prng = std.Random.DefaultPrng.init(c.seed);
    const rnd = prng.random();
    const tr = try alloc.alloc(u16, it * ot * nh);
    rnd.bytes(std.mem.sliceAsBytes(tr));
    const suh = try alloc.alloc(u16, c.in_dim);
    const svh = try alloc.alloc(u16, c.out_dim);
    for ([2][]u16{ suh, svh }) |v| for (v) |*e| {
        const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
        e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    };
    const xh = try alloc.alloc(u16, c.rows * c.in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const zeros = try alloc.alloc(u32, c.rows);
    @memset(zeros, 0);
    const x_a = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(c.rows), @intCast(c.in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_a);
    const tr3 = try host_side.made(mlx.mlx_array_new_data(tr.ptr, &[_]c_int{ @intCast(it), @intCast(ot), @intCast(nh) }, 3, .uint16));
    defer _ = mlx.mlx_array_free(tr3);
    var tr4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tr4);
    try mlx.check(mlx.mlx_reshape(&tr4, tr3, &[_]c_int{ 1, @intCast(it), @intCast(ot), @intCast(nh) }, 4, s));
    const suh_a = try host_side.made(mlx.mlx_array_new_data(suh.ptr, &[_]c_int{ 1, @intCast(c.in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(suh_a);
    const svh_a = try host_side.made(mlx.mlx_array_new_data(svh.ptr, &[_]c_int{ 1, @intCast(c.out_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh_a);
    const slots = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{@intCast(c.rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots);
    const geom = c.geom orelse rowsGeometry(@intCast(c.in_dim), @intCast(c.out_dim), @intCast(c.rows), 1, @intCast(nh), .{});
    const got_a = try projectRowsWith(s, x_a, tr3, suh_a, svh_a, geom, if (c.mutant_rows) try rowsMutantKernel(geom) else try rowsKernel(geom), null);
    defer _ = mlx.mlx_array_free(got_a);
    const comp_a = try kernels.projectIndexed(s, x_a, tr4, suh_a, svh_a, slots);
    defer _ = mlx.mlx_array_free(comp_a);
    var got_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_c);
    var comp_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(comp_c);
    try mlx.check(mlx.mlx_contiguous(&got_c, got_a, false, s));
    try mlx.check(mlx.mlx_contiguous(&comp_c, comp_a, false, s));
    const ev = mlx.mlx_vector_array_new_data(&.{ got_c, comp_c }, 2);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const got = mlx.mlx_array_data_float16(got_c) orelse return error.F16Unreadable;
    const comp = mlx.mlx_array_data_float16(comp_c) orelse return error.F16Unreadable;

    const ref_dec = kernels.mutatedDecode(dec, c.mutate);
    const w = try alloc.alloc(f64, c.in_dim * c.out_dim);
    var tile: [exl3.TILE_VALUES]u16 = undefined;
    for (0..it) |tk| for (0..ot) |tn| {
        exl3.decodeTile(tr[(tk * ot + tn) * nh ..][0..nh], rate, ref_dec, &tile);
        for (0..16) |r| for (0..16) |cc| {
            w[(tk * 16 + r) * c.out_dim + tn * 16 + cc] = exl3.f16BitsToF32(tile[r * 16 + cc]);
        };
    };
    const psc: f64 = exl3.HAD_SCALE;
    const prep = try alloc.alloc(f64, c.in_dim);
    const inner = try alloc.alloc(f64, c.out_dim);
    const amag = try alloc.alloc(f64, c.out_dim);
    var st = kernels.Exl3GemmParityStats{ .n = c.rows * c.out_dim, .ceiling = 3 * kernels.Exl3GemmParity.U_F16 + @as(f64, @floatFromInt(c.in_dim + exl3.HAD_DIM)) * kernels.Exl3GemmParity.U_F32 };
    var se_k: f64 = 0;
    var se_c: f64 = 0;
    var blocks: usize = 0;
    const V4 = @Vector(4, f64);
    for (0..c.rows) |r| {
        for (prep, 0..) |*p, k| p.* = @as(f64, exl3.f16BitsToF32(xh[r * c.in_dim + k])) * exl3.f16BitsToF32(suh[k]);
        var b: usize = 0;
        while (b < c.in_dim) : (b += exl3.HAD_DIM) {
            hadamard128F64(prep[b..][0..exl3.HAD_DIM]);
            for (prep[b..][0..exl3.HAD_DIM]) |*p| p.* *= psc;
        }
        @memset(inner, 0);
        @memset(amag, 0);
        for (prep, 0..) |p, k| {
            const pv: V4 = @splat(p);
            const wrow = w[k * c.out_dim ..][0..c.out_dim];
            var col: usize = 0;
            while (col + 4 <= c.out_dim) : (col += 4) {
                const prod = pv * @as(V4, wrow[col..][0..4].*);
                inner[col..][0..4].* = @as(V4, inner[col..][0..4].*) + prod;
                amag[col..][0..4].* = @as(V4, amag[col..][0..4].*) + @abs(prod);
            }
        }
        b = 0;
        while (b < c.out_dim) : (b += exl3.HAD_DIM) {
            const blk = inner[b..][0..exl3.HAD_DIM];
            hadamard128F64(blk);
            var a2: f64 = 0;
            var ek: f64 = 0;
            var ec: f64 = 0;
            for (b..b + exl3.HAD_DIM) |o| {
                const sv: f64 = exl3.f16BitsToF32(svh[o]);
                const want = inner[o] * psc * sv;
                const g: f64 = @floatCast(got[r * c.out_dim + o]);
                const cv: f64 = @floatCast(comp[r * c.out_dim + o]);
                if (!std.math.isFinite(g) or !std.math.isFinite(cv)) {
                    st.finite = false;
                    return st;
                }
                a2 += amag[o] * amag[o];
                ek += ((g - want) / sv) * ((g - want) / sv);
                ec += ((cv - want) / sv) * ((cv - want) / sv);
            }
            const mk = @sqrt(ek / a2);
            const mc = @sqrt(ec / a2);
            st.kern_max = @max(st.kern_max, mk);
            st.comp_max = @max(st.comp_max, mc);
            se_k += mk * mk;
            se_c += mc * mc;
            blocks += 1;
        }
    }
    st.rms_kern = @sqrt(se_k / @as(f64, @floatFromInt(blocks)));
    st.rms_comp = @sqrt(se_c / @as(f64, @floatFromInt(blocks)));
    return st;
}

fn rowsVerdict(c: RowsCase) !?kernels.Exl3GemmParityFail {
    const st = try rowsParityStats(c);
    return kernels.exl3GemmParityVerdict(st.finite, st.kern_max, st.rms_kern, st.rms_comp, st.ceiling);
}

const RowsBatchItem = struct {
    rows: usize,
    geom: RowsGeom,
};

/// Evaluates multiple `(rows, geom)` launches on ONE shared fixture, ONE decoded host f64 truth,
/// ONE `projectIndexed` reference, and ONE batched `mlx_eval`.
fn rowsParityBatch(n: u32, in_dim: usize, out_dim: usize, seed: u64, items: []const RowsBatchItem) !void {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const dec: exl3.Decode = .{ .codebook = .mcg, .window = .w15 };
    kernels.setDecodeParams(dec);
    defer kernels.setDecodeParams(.mul1);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var max_rows: usize = 0;
    for (items) |it| max_rows = @max(max_rows, it.rows);
    const rate: exl3.Rate = .{ .n = n };
    const it_n = in_dim / 16;
    const ot_n = out_dim / 16;
    const nh = rate.halfwords();
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const tr = try alloc.alloc(u16, it_n * ot_n * nh);
    rnd.bytes(std.mem.sliceAsBytes(tr));
    const suh = try alloc.alloc(u16, in_dim);
    const svh = try alloc.alloc(u16, out_dim);
    for ([2][]u16{ suh, svh }) |v| for (v) |*e| {
        const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
        e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    };
    const xh = try alloc.alloc(u16, max_rows * in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const zeros = try alloc.alloc(u32, max_rows);
    @memset(zeros, 0);

    const tr3 = try host_side.made(mlx.mlx_array_new_data(tr.ptr, &[_]c_int{ @intCast(it_n), @intCast(ot_n), @intCast(nh) }, 3, .uint16));
    defer _ = mlx.mlx_array_free(tr3);
    var tr4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tr4);
    try mlx.check(mlx.mlx_reshape(&tr4, tr3, &[_]c_int{ 1, @intCast(it_n), @intCast(ot_n), @intCast(nh) }, 4, s));
    const suh_a = try host_side.made(mlx.mlx_array_new_data(suh.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(suh_a);
    const svh_a = try host_side.made(mlx.mlx_array_new_data(svh.ptr, &[_]c_int{ 1, @intCast(out_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh_a);
    const x_max = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(max_rows), @intCast(in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_max);
    const slots = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{@intCast(max_rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots);

    const comp_a = try kernels.projectIndexed(s, x_max, tr4, suh_a, svh_a, slots);
    defer _ = mlx.mlx_array_free(comp_a);
    var comp_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(comp_c);
    try mlx.check(mlx.mlx_contiguous(&comp_c, comp_a, false, s));

    const got_cs = try alloc.alloc(mlx.mlx_array, items.len);
    var made: usize = 0;
    defer for (got_cs[0..made]) |gc| {
        _ = mlx.mlx_array_free(gc);
    };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_vector_array_append_value(ev, comp_c));

    for (items, 0..) |item, idx| {
        const x_a = if (item.rows == max_rows) x_max else try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(item.rows), @intCast(in_dim) }, 2, .float16));
        defer if (item.rows != max_rows) {
            _ = mlx.mlx_array_free(x_a);
        };
        const got_a = try projectRowsWith(s, x_a, tr3, suh_a, svh_a, item.geom, try rowsKernel(item.geom), null);
        defer _ = mlx.mlx_array_free(got_a);
        got_cs[idx] = mlx.mlx_array_new();
        made += 1;
        try mlx.check(mlx.mlx_contiguous(&got_cs[idx], got_a, false, s));
        try mlx.check(mlx.mlx_vector_array_append_value(ev, got_cs[idx]));
    }
    try mlx.check(mlx.mlx_eval(ev));
    const comp = mlx.mlx_array_data_float16(comp_c) orelse return error.F16Unreadable;

    // Decode weights & compute f64 want / amag / composite error ONCE for all max_rows.
    const w = try alloc.alloc(f64, in_dim * out_dim);
    var tile: [exl3.TILE_VALUES]u16 = undefined;
    for (0..it_n) |tk| for (0..ot_n) |tn| {
        exl3.decodeTile(tr[(tk * ot_n + tn) * nh ..][0..nh], rate, dec, &tile);
        for (0..16) |r| for (0..16) |cc| {
            w[(tk * 16 + r) * out_dim + tn * 16 + cc] = exl3.f16BitsToF32(tile[r * 16 + cc]);
        };
    };
    const psc: f64 = exl3.HAD_SCALE;
    const prep = try alloc.alloc(f64, in_dim);
    const wants = try alloc.alloc(f64, max_rows * out_dim);
    const n_blocks_row = out_dim / exl3.HAD_DIM;
    const block_a2 = try alloc.alloc(f64, max_rows * n_blocks_row);
    const block_mc = try alloc.alloc(f64, max_rows * n_blocks_row);
    const sv_f64 = try alloc.alloc(f64, out_dim);
    for (svh, sv_f64) |bits, *dst| dst.* = exl3.f16BitsToF32(bits);
    const amag = try alloc.alloc(f64, out_dim);
    const V4 = @Vector(4, f64);
    var comp_finite = true;
    for (0..max_rows) |r| {
        for (prep, 0..) |*p, k| p.* = @as(f64, exl3.f16BitsToF32(xh[r * in_dim + k])) * exl3.f16BitsToF32(suh[k]);
        var b: usize = 0;
        while (b < in_dim) : (b += exl3.HAD_DIM) {
            hadamard128F64(prep[b..][0..exl3.HAD_DIM]);
            for (prep[b..][0..exl3.HAD_DIM]) |*p| p.* *= psc;
        }
        const inner = wants[r * out_dim ..][0..out_dim];
        @memset(inner, 0);
        @memset(amag, 0);
        for (prep, 0..) |p, k| {
            const pv: V4 = @splat(p);
            const wrow = w[k * out_dim ..][0..out_dim];
            var col: usize = 0;
            while (col + 4 <= out_dim) : (col += 4) {
                const prod = pv * @as(V4, wrow[col..][0..4].*);
                inner[col..][0..4].* = @as(V4, inner[col..][0..4].*) + prod;
                amag[col..][0..4].* = @as(V4, amag[col..][0..4].*) + @abs(prod);
            }
        }
        var bi: usize = 0;
        b = 0;
        while (b < out_dim) : ({
            b += exl3.HAD_DIM;
            bi += 1;
        }) {
            hadamard128F64(inner[b..][0..exl3.HAD_DIM]);
            var a2: f64 = 0;
            var ec: f64 = 0;
            for (b..b + exl3.HAD_DIM) |o| {
                const sv = sv_f64[o];
                inner[o] = inner[o] * psc * sv;
                const cv: f64 = @floatCast(comp[r * out_dim + o]);
                if (!std.math.isFinite(cv)) comp_finite = false;
                a2 += amag[o] * amag[o];
                ec += ((cv - inner[o]) / sv) * ((cv - inner[o]) / sv);
            }
            block_a2[r * n_blocks_row + bi] = a2;
            block_mc[r * n_blocks_row + bi] = @sqrt(ec / a2);
        }
    }

    const ceiling = 3 * kernels.Exl3GemmParity.U_F16 + @as(f64, @floatFromInt(in_dim + exl3.HAD_DIM)) * kernels.Exl3GemmParity.U_F32;
    for (items, 0..) |item, idx| {
        const got = mlx.mlx_array_data_float16(got_cs[idx]) orelse return error.F16Unreadable;
        var st = kernels.Exl3GemmParityStats{ .n = item.rows * out_dim, .ceiling = ceiling, .finite = comp_finite };
        var se_k: f64 = 0;
        var se_c: f64 = 0;
        var blocks: usize = 0;
        if (st.finite) {
            outer: for (0..item.rows) |r| {
                const wrow = wants[r * out_dim ..][0..out_dim];
                var bi: usize = 0;
                var b: usize = 0;
                while (b < out_dim) : ({
                    b += exl3.HAD_DIM;
                    bi += 1;
                }) {
                    var ek: f64 = 0;
                    for (b..b + exl3.HAD_DIM) |o| {
                        const g: f64 = @floatCast(got[r * out_dim + o]);
                        if (!std.math.isFinite(g)) {
                            st.finite = false;
                            break :outer;
                        }
                        const d = (g - wrow[o]) / sv_f64[o];
                        ek += d * d;
                    }
                    const mk = @sqrt(ek / block_a2[r * n_blocks_row + bi]);
                    const mc = block_mc[r * n_blocks_row + bi];
                    st.kern_max = @max(st.kern_max, mk);
                    st.comp_max = @max(st.comp_max, mc);
                    se_k += mk * mk;
                    se_c += mc * mc;
                    blocks += 1;
                }
            }
            if (st.finite) {
                st.rms_kern = @sqrt(se_k / @as(f64, @floatFromInt(blocks)));
                st.rms_comp = @sqrt(se_c / @as(f64, @floatFromInt(blocks)));
            }
        }
        try kernels.reportGemmParity(st);
    }
}

/// A random bank of `groups` matrices with up to `PROJECT_ROWS_MAX` activation rows each, run through a chosen multi-row
/// kernel; the output is the f16 bits, `[groups * rows, out]`.
const RowsRig = struct {
    in: usize,
    out: usize,
    groups: usize,
    n: u32,
    tr: []u16,
    suh: []u16,
    svh: []u16,
    xh: []u16,

    fn init(alloc: std.mem.Allocator, seed: u64, in: usize, out: usize, groups: usize, n: u32) !RowsRig {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const rate: exl3.Rate = .{ .n = n };
        const tr = try alloc.alloc(u16, groups * (in / 16) * (out / 16) * rate.halfwords());
        if (tr.len >= (1 << 20)) {
            const words = std.mem.sliceAsBytes(tr);
            const n_threads: usize = 8;
            const per = (words.len / n_threads) & ~@as(usize, 7);
            const Fill = struct {
                fn run(slice: []u8, start_byte: usize, s: u64) void {
                    var state: u64 = s +% ((@as(u64, start_byte) / 8) *% 0x9e3779b97f4a7c15);
                    var i: usize = 0;
                    while (i + 8 <= slice.len) : (i += 8) {
                        state +%= 0x9e3779b97f4a7c15;
                        var z = state;
                        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
                        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
                        z ^= z >> 31;
                        std.mem.writeInt(u64, slice[i..][0..8], z, .little);
                    }
                    if (i < slice.len) {
                        state +%= 0x9e3779b97f4a7c15;
                        var z = state;
                        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
                        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
                        z ^= z >> 31;
                        var tmp: [8]u8 = undefined;
                        std.mem.writeInt(u64, &tmp, z, .little);
                        const rem = slice.len - i;
                        @memcpy(slice[i..], tmp[0..rem]);
                    }
                }
            };
            var threads: [n_threads]std.Thread = undefined;
            var spawned: usize = 0;
            for (0..n_threads) |tid| {
                const start = tid * per;
                const end = if (tid == n_threads - 1) words.len else start + per;
                if (tid == n_threads - 1) {
                    Fill.run(words[start..end], start, seed);
                    continue;
                }
                threads[spawned] = std.Thread.spawn(.{}, Fill.run, .{ words[start..end], start, seed }) catch {
                    Fill.run(words[start..end], start, seed);
                    continue;
                };
                spawned += 1;
            }
            for (threads[0..spawned]) |th| th.join();
        } else {
            rnd.bytes(std.mem.sliceAsBytes(tr));
        }
        const suh = try alloc.alloc(u16, groups * in);
        const svh = try alloc.alloc(u16, groups * out);
        for ([2][]u16{ suh, svh }) |v| for (v) |*e| {
            const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
            e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
        };
        const xh = try alloc.alloc(u16, groups * @as(usize, @intCast(NAX_ROWS_MAX)) * in);
        for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
        return .{ .in = in, .out = out, .groups = groups, .n = n, .tr = tr, .suh = suh, .svh = svh, .xh = xh };
    }

    /// Resident GPU tensors uploaded once per stream so callers avoid re-uploading huge trellises on every launch.
    const Uploaded = struct {
        tr: mlx.mlx_array,
        suh: mlx.mlx_array,
        svh: mlx.mlx_array,

        fn init(rig: RowsRig) !Uploaded {
            const rate: exl3.Rate = .{ .n = rig.n };
            const tr = try host_side.made(mlx.mlx_array_new_data(rig.tr.ptr, &[_]c_int{ @intCast(rig.groups), @intCast(rig.in / 16), @intCast(rig.out / 16), @intCast(rate.halfwords()) }, 4, .uint16));
            errdefer _ = mlx.mlx_array_free(tr);
            const suh = try host_side.made(mlx.mlx_array_new_data(rig.suh.ptr, &[_]c_int{ @intCast(rig.groups), @intCast(rig.in) }, 2, .float16));
            errdefer _ = mlx.mlx_array_free(suh);
            const svh = try host_side.made(mlx.mlx_array_new_data(rig.svh.ptr, &[_]c_int{ @intCast(rig.groups), @intCast(rig.out) }, 2, .float16));
            return .{ .tr = tr, .suh = suh, .svh = svh };
        }

        fn deinit(self: Uploaded) void {
            _ = mlx.mlx_array_free(self.tr);
            _ = mlx.mlx_array_free(self.suh);
            _ = mlx.mlx_array_free(self.svh);
        }

        fn launchRun(self: Uploaded, rig: RowsRig, alloc: std.mem.Allocator, s: mlx.mlx_stream, first: usize, rows: usize, geom: RowsGeom, kernel: mlx.mlx_fast_metal_kernel) !mlx.mlx_array {
            const pool: usize = @intCast(NAX_ROWS_MAX);
            const xs = try alloc.alloc(u16, rig.groups * rows * rig.in);
            for (0..rig.groups) |g| @memcpy(xs[g * rows * rig.in ..][0 .. rows * rig.in], rig.xh[(g * pool + first) * rig.in ..][0 .. rows * rig.in]);
            const x = try host_side.made(mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ @intCast(rig.groups * rows), @intCast(rig.in) }, 2, .float16));
            defer _ = mlx.mlx_array_free(x);
            const y = try projectRowsWith(s, x, self.tr, self.suh, self.svh, geom, kernel, null);
            defer _ = mlx.mlx_array_free(y);
            var yc = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(yc);
            try mlx.check(mlx.mlx_contiguous(&yc, y, false, s));
            return yc;
        }

        fn launchProject(self: Uploaded, rig: RowsRig, s: mlx.mlx_stream, first: usize, rows: usize, mode: Mode) !mlx.mlx_array {
            const x = try host_side.made(mlx.mlx_array_new_data(rig.xh[first * rig.in ..].ptr, &[_]c_int{ @intCast(rows), @intCast(rig.in) }, 2, .float16));
            defer _ = mlx.mlx_array_free(x);
            const y = try projectRows(s, x, self.tr, self.suh, self.svh, mode);
            defer _ = mlx.mlx_array_free(y);
            var yc = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(yc);
            try mlx.check(mlx.mlx_contiguous(&yc, y, false, s));
            return yc;
        }
    };

    fn u16View(arr: mlx.mlx_array, count: usize) ![]const u16 {
        const ptr = mlx.mlx_array_data_float16(arr) orelse return error.F16Unreadable;
        return @as([*]const u16, @ptrCast(ptr))[0..count];
    }
};

const SIMD_ROWS_DECODES = [_]struct { dec: exl3.Decode, n: u32 }{
    .{ .dec = exl3.Decode.tabled(.spec1, .w15), .n = 64 },
    .{ .dec = .{ .codebook = .pair1, .window = .w16 }, .n = 32 },
    .{ .dec = .{ .codebook = .mcg, .window = .w15 }, .n = 48 },
};

test "exl3 multi-row projection matches projectIndexed per row against the f64 projection" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const shapes = [_][2]usize{ .{ 512, 640 }, .{ 6144, 384 } };
    // One row takes the one-row arm, three the multi-row arm.
    for ([_]u32{ 40, 64, 112 }) |n| {
        for (shapes) |sh| {
            for ([_]usize{ 1, 3 }) |rows| {
                try kernels.reportGemmParity(try rowsParityStats(.{ .n = n, .out_dim = sh[0], .in_dim = sh[1], .rows = rows, .seed = 1301 }));
            }
        }
    }
}

test "exl3 multi-row projection holds the bar on every launch geometry and at eight rows" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    // The launch classes `rowsGeometryFor` serves: SIMD folded (lm_head-wide), one-row and multi-row k splits; NAX at one
    // simdgroup per pair folded and split, and at sliced k folded and split, each with its served fragment reader.
    const geoms = [_]RowsGeom{
        .{ .tgrp = 4, .kph = 2, .nsplit = 1, .chunk = 384 },
        .{ .tgrp = 1, .kph = 4, .nsplit = 3, .chunk = 128 },
        .{ .tgrp = 2, .kph = 4, .nsplit = 3, .chunk = 128 },
        .{ .tgrp = 4, .kph = 1, .nsplit = 1, .chunk = 0, .nax = true, .unr = 2, .r32 = true, .sw = true },
        .{ .tgrp = 4, .kph = 1, .nsplit = 3, .chunk = 0, .nax = true, .unr = 2, .r32 = true, .sw = true },
        .{ .tgrp = 4, .kph = 4, .nsplit = 1, .chunk = 0, .nax = true, .r32 = true, .sw = true },
        .{ .tgrp = 4, .kph = 2, .nsplit = 3, .chunk = 0, .nax = true, .r32 = true, .sw = true },
    };
    var items: [geoms.len * 2]RowsBatchItem = undefined;
    var n_items: usize = 0;
    for (geoms) |g0| {
        if (g0.nax and !kernels.gemmNaxOn()) continue;
        for ([_]usize{ 1, 8 }) |rows| {
            var g = g0;
            if (g.nax) g.chunk = rowsChunk(384, @intCast(rows), g.nsplit);
            items[n_items] = .{ .rows = rows, .geom = g };
            n_items += 1;
        }
    }
    // n48 takes the 64-bit reader, n96 the 32-bit one with its four-word read.
    for ([_]u32{ 48, 96 }) |n| try rowsParityBatch(n, 384, 512, 1401 + n, items[0..n_items]);
}

test "exl3 multi-row projection holds the bar at every admitted rate on both kernels" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const nax = rowsGeometryFor(256, 256, 3, 1, 0, true);
    const simd_g: RowsGeom = .{ .tgrp = 1, .kph = 4, .nsplit = 2, .chunk = 128 };
    const both = [_]RowsBatchItem{ .{ .rows = 3, .geom = simd_g }, .{ .rows = 3, .geom = nax } };
    const items: []const RowsBatchItem = if (kernels.gemmNaxOn()) &both else both[0..1];
    for ([_]u32{ 16, 24, 32, 42, 48, 64, 80, 96, 128 }) |n| {
        try rowsParityBatch(n, 256, 256, 1601 + n, items);
    }
}

test "exl3 the multi-row parity bar convicts a wrong row and a wrong window" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    const t = std.testing;
    for ([_][2]usize{ .{ 512, 640 }, .{ 6144, 384 } }) |sh| {
        for (2..5) |rows| {
            try t.expect(try rowsVerdict(.{ .n = 112, .out_dim = sh[0], .in_dim = sh[1], .rows = rows, .seed = 1501, .mutant_rows = true }) != null);
        }
        try t.expect(try rowsVerdict(.{ .n = 112, .out_dim = sh[0], .in_dim = sh[1], .rows = 3, .seed = 1503, .mutate = .window }) != null);
    }
}

// A SIMD multi-row launch computes each row exactly as a one-row launch does: the k split and the order of
// every row's sums do not depend on the row count, so a verify row on a machine without NAX equals its serial step.
test "exl3 SIMD multi-row: every row equals the one-row launch bit for bit" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    defer kernels.setDecodeParams(.mul1);
    // A two-bank launch; linear.zig's exact-rows test holds one-bank launches under the SIMD profile.
    const d = SIMD_ROWS_DECODES[2];
    kernels.setDecodeParams(d.dec);
    const sh = [3]usize{ 384, 256, 2 };
    const rig = try RowsRig.init(alloc, 0x51d0 + sh[0], sh[0], sh[1], sh[2], d.n);
    const up = try RowsRig.Uploaded.init(rig);
    defer up.deinit();
    const g1 = rowsGeometryFor(@intCast(sh[0]), @intCast(sh[1]), 1, @intCast(sh[2]), @intCast(d.n), false);
    const k1 = try rowsKernel(g1);
    const max_r: usize = @intCast(PROJECT_ROWS_MAX);
    var alone_arrs: [max_r]mlx.mlx_array = @splat(.{});
    defer for (alone_arrs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    const row_counts = [_]usize{ 2, max_r };
    var many_arrs: [row_counts.len]mlx.mlx_array = @splat(.{});
    defer for (many_arrs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    for (0..max_r) |r| {
        alone_arrs[r] = try up.launchRun(rig, alloc, s, r, 1, g1, k1);
        try mlx.check(mlx.mlx_vector_array_append_value(ev, alone_arrs[r]));
    }
    for (row_counts, 0..) |rows, ci| {
        const g = rowsGeometryFor(@intCast(sh[0]), @intCast(sh[1]), @intCast(rows), @intCast(sh[2]), @intCast(d.n), false);
        many_arrs[ci] = try up.launchRun(rig, alloc, s, 0, rows, g, try rowsKernel(g));
        try mlx.check(mlx.mlx_vector_array_append_value(ev, many_arrs[ci]));
    }
    try mlx.check(mlx.mlx_eval(ev));
    var alone: [max_r][]const u16 = undefined;
    for (0..max_r) |r| alone[r] = try RowsRig.u16View(alone_arrs[r], sh[2] * sh[1]);
    for (row_counts, 0..) |rows, ci| {
        const many = try RowsRig.u16View(many_arrs[ci], sh[2] * rows * sh[1]);
        for (0..rows) |r| {
            for (0..sh[2]) |grp| try std.testing.expectEqualSlices(u16, alone[r][grp * sh[1] ..][0..sh[1]], many[(grp * rows + r) * sh[1] ..][0..sh[1]]);
        }
    }
}

// In exact mode the lm_head keeps the SIMD arm, whose launch holds eight rows, while a wide verify brings up to
// sixteen: its head rows go eight or fewer at a time, each still its one-row launch.
test "exl3 multi-row mode: at the lm_head's shape a wide exact verify of 9 to 16 rows gives each row its one-row launch's bits, on MLX's stream and on the engine's" {
    try mlx.requireGpu();
    if (rowsMax(.{ .exact = true, .wide = true }) < NAX_ROWS_MAX) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    defer kernels.setDecodeParams(.mul1);
    const d = SIMD_ROWS_DECODES[1];
    try d.dec.requireTable();
    kernels.setDecodeParams(d.dec);
    const out: usize = 129280;
    const rig = try RowsRig.init(alloc, 0x1ead, 5120, out, 1, d.n);
    try std.testing.expect(!rowsGeometry(5120, 129280, 9, 1, 64, .{ .exact = true, .wide = true }).nax);
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    const pool: usize = @intCast(NAX_ROWS_MAX);
    const row_counts = [_]usize{ 9, 13, 16, 17, 25, 32 };
    for ([_]bool{ false, true }) |on_engine| {
        mlx.engine.enabled = on_engine;
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
        const scope = if (on_engine) mlx.engine.enter(s) else null;
        defer if (scope) |sc| sc.end();
        defer if (on_engine) side_cache.dropAll(1);

        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();
        var one_arrs: [pool]mlx.mlx_array = @splat(.{});
        defer for (one_arrs) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        var many_arrs: [row_counts.len]mlx.mlx_array = @splat(.{});
        defer for (many_arrs) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (0..pool) |r| {
            one_arrs[r] = try up.launchProject(rig, s, r, 1, .{ .exact = true });
            try mlx.check(mlx.mlx_vector_array_append_value(ev, one_arrs[r]));
        }
        for (row_counts, 0..) |rows, ci| {
            many_arrs[ci] = try up.launchProject(rig, s, 0, rows, .{ .exact = true, .wide = true });
            try mlx.check(mlx.mlx_vector_array_append_value(ev, many_arrs[ci]));
        }
        try mlx.check(mlx.mlx_eval(ev));
        var ones: [pool][]const u16 = undefined;
        for (0..pool) |r| ones[r] = try RowsRig.u16View(one_arrs[r], out);
        for (row_counts, 0..) |rows, ci| {
            const many = try RowsRig.u16View(many_arrs[ci], rows * out);
            for (0..rows) |r| try std.testing.expectEqualSlices(u16, ones[r], many[r * out ..][0..out]);
        }
    }
}

// Past eight rows the NAX arm feeds the tile's second eight rows, which were zero; a row's sums never see another row's,
// so a 9- to 16-row verify row keeps the bytes of its one-row decode tick.
test "exl3 NAX multi-row: at 9 to 16 rows every row equals the one-row launch bit for bit" {
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    defer kernels.setDecodeParams(.mul1);
    const exact: Mode = .{ .exact = true };
    const dec = exl3.Decode.tabled(.spec1, .w15);
    const n: u32 = 96;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    mlx.engine.enabled = true;
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    defer side_cache.dropAll(1);
    const max_r: usize = @intCast(ROWS_NAX_BF16_MAX);
    const row_counts = [_]usize{ 9, max_r };
    // A bank and a deep k split; trunk.zig's wide verify test holds a one-bank launch.
    for ([_][3]usize{ .{ 1024, 256, 2 }, .{ 131072, 256, 1 } }) |sh| {
        const rig = try RowsRig.init(alloc, 0x9a16 + sh[0] + n, sh[0], sh[1], sh[2], n);
        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();
        const g1 = rowsGeometry(@intCast(sh[0]), @intCast(sh[1]), 1, @intCast(sh[2]), @intCast(n), exact);
        const k1 = try rowsKernel(g1);
        var alone_arrs: [max_r]mlx.mlx_array = @splat(.{});
        defer for (alone_arrs) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        var many_arrs: [row_counts.len]mlx.mlx_array = @splat(.{});
        defer for (many_arrs) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (0..max_r) |r| {
            alone_arrs[r] = try up.launchRun(rig, alloc, s, r, 1, g1, k1);
            try mlx.check(mlx.mlx_vector_array_append_value(ev, alone_arrs[r]));
        }
        // 9 and 16 rows stage the two chunk widths `rowsChunk` gives past eight.
        for (row_counts, 0..) |rows, ci| {
            const g = rowsGeometry(@intCast(sh[0]), @intCast(sh[1]), @intCast(rows), @intCast(sh[2]), @intCast(n), exact);
            many_arrs[ci] = try up.launchRun(rig, alloc, s, 0, rows, g, try rowsKernel(g));
            try mlx.check(mlx.mlx_vector_array_append_value(ev, many_arrs[ci]));
        }
        try mlx.check(mlx.mlx_eval(ev));
        var alone: [max_r][]const u16 = undefined;
        for (0..max_r) |r| alone[r] = try RowsRig.u16View(alone_arrs[r], sh[2] * sh[1]);
        for (row_counts, 0..) |rows, ci| {
            const many = try RowsRig.u16View(many_arrs[ci], sh[2] * rows * sh[1]);
            for (0..sh[2]) |grp| for (0..rows) |r|
                try std.testing.expectEqualSlices(u16, alone[r][grp * sh[1] ..][0..sh[1]], many[(grp * rows + r) * sh[1] ..][0..sh[1]]);
        }
    }
}

test "exl3 NAX joined rows: one launch at every row total gives each row its one-row launch's bits, folded and k-split" {
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    defer kernels.setDecodeParams(.mul1);
    const exact: Mode = .{ .exact = true };
    const dec = exl3.Decode.tabled(.spec1, .w15);
    const n: u32 = 96;
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    defer dyn_rows = false;
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    const max_r: usize = @intCast(ROWS_NAX_BF16_MAX);
    // A bank on the folded launch and a deep k split through the finish (all 1..16 rows on Cooler sushi.metallib).
    {
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        defer side_cache.dropAll(1);
        for ([_][3]usize{ .{ 1024, 256, 2 }, .{ 131072, 256, 1 } }) |sh| {
            const rig = try RowsRig.init(alloc, 0x70a1 + sh[0] + n, sh[0], sh[1], sh[2], n);
            const up = try RowsRig.Uploaded.init(rig);
            defer up.deinit();
            const g1 = rowsGeometry(@intCast(sh[0]), @intCast(sh[1]), 1, @intCast(sh[2]), @intCast(n), exact);
            const k1 = try rowsKernel(g1);
            var alone_arrs: [max_r]mlx.mlx_array = @splat(.{});
            defer for (alone_arrs) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            };
            var many_arrs: [max_r]mlx.mlx_array = @splat(.{});
            defer for (many_arrs) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            };
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            dyn_rows = false;
            for (0..max_r) |r| {
                alone_arrs[r] = try up.launchRun(rig, alloc, s, r, 1, g1, k1);
                try mlx.check(mlx.mlx_vector_array_append_value(ev, alone_arrs[r]));
            }
            dyn_rows = true;
            for (1..max_r + 1) |rows| {
                const g = rowsGeometry(@intCast(sh[0]), @intCast(sh[1]), @intCast(rows), @intCast(sh[2]), @intCast(n), exact);
                many_arrs[rows - 1] = try up.launchRun(rig, alloc, s, 0, rows, g, try rowsKernel(g));
                try mlx.check(mlx.mlx_vector_array_append_value(ev, many_arrs[rows - 1]));
            }
            try mlx.check(mlx.mlx_eval(ev));
            var alone: [max_r][]const u16 = undefined;
            for (0..max_r) |r| alone[r] = try RowsRig.u16View(alone_arrs[r], sh[2] * sh[1]);
            for (1..max_r + 1) |rows| {
                const many = try RowsRig.u16View(many_arrs[rows - 1], sh[2] * rows * sh[1]);
                for (0..sh[2]) |grp| for (0..rows) |r| {
                    errdefer std.debug.print("joined rows: {d}x{d} bank of {d}, {d} rows, row {d} of group {d}\n", .{ sh[0], sh[1], sh[2], rows, r, grp });
                    try std.testing.expectEqualSlices(u16, alone[r][grp * sh[1] ..][0..sh[1]], many[(grp * rows + r) * sh[1] ..][0..sh[1]]);
                };
            }
            // Every total ran one template set a cap: eight rows' and the cap's.
            try std.testing.expectEqual(@as(usize, 2), try dynTemplates(@intCast(sh[0]), @intCast(sh[1]), @intCast(sh[2]), n, exact, .{ .kph = g1.kph, .nsplit = g1.nsplit }));
        }
    }
    {
        const profile = device.withProfile(device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
        defer profile.end();
        try std.testing.expectEqual(@as(usize, 2), try dynTemplates(8192, 5120, 1, 80, exact, .{ .kph = 1, .nsplit = 8 }));
        // Class.d (`ultra_all`) uses kph=1, nsplit=8 across all rates on 8192 -> 5120 to avoid the 160-TG cliff.
        try std.testing.expectEqual(@as(usize, 2), try dynTemplates(8192, 5120, 1, 64, exact, .{ .kph = 1, .nsplit = 8 }));
    }
    {
        const profile = device.withProfile(device.Profile.from("g17s", .{ .major = 26, .minor = 2 }, false));
        defer profile.end();
        try std.testing.expectEqual(@as(usize, 2), try dynTemplates(8192, 5120, 1, 64, exact, .{ .kph = 2, .nsplit = 4 }));
    }
}

test "exl3 multi-row projection is one dispatch on an lm_head-wide output and two on a narrower one" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    kernels.setDecodeParams(.{ .codebook = .mcg, .window = .w15 });
    defer kernels.setDecodeParams(.mul1);
    for ([_][3]c_int{ .{ 131072, 256, 1 }, .{ 6144, 2560, 2 }, .{ 512, 2560, 2 } }) |c| {
        const words = try t.allocator.alloc(u16, @intCast(@divExact(c[0], 16) * @divExact(c[1], 16) * 112));
        defer t.allocator.free(words);
        @memset(words, 0x5a5a);
        const ones = try t.allocator.alloc(u16, @intCast(@max(c[0], c[1]) * 4));
        defer t.allocator.free(ones);
        @memset(ones, exl3.f32ToF16Bits(1.0));
        const x = mlx.mlx_array_new_data(ones.ptr, &[_]c_int{ 4, c[1] }, 2, .float16);
        defer _ = mlx.mlx_array_free(x);
        const tr = mlx.mlx_array_new_data(words.ptr, &[_]c_int{ @divExact(c[1], 16), @divExact(c[0], 16), 112 }, 3, .uint16);
        defer _ = mlx.mlx_array_free(tr);
        const suh = mlx.mlx_array_new_data(ones.ptr, &[_]c_int{c[1]}, 1, .float16);
        defer _ = mlx.mlx_array_free(suh);
        const svh = mlx.mlx_array_new_data(ones.ptr, &[_]c_int{c[0]}, 1, .float16);
        defer _ = mlx.mlx_array_free(svh);
        kernels.resetFusedDispatchCount();
        const y = try projectRows(s, x, tr, suh, svh, .{});
        defer _ = mlx.mlx_array_free(y);
        try t.expectEqual(@as(u32, @intCast(c[2])), kernels.fusedDispatchCount());
        try t.expectEqualSlices(c_int, &.{ 4, c[0] }, mlx.getShape(y));
    }
}

test "exl3 multi-row mode: exact puts every width but the lm_head's on the NAX arm, and wide lifts the row ceiling only with exact on NAX" {
    try mlx.requireGpu();
    const nax = kernels.gemmNaxOn();
    try std.testing.expectEqual(PROJECT_ROWS_MAX, rowsMax(.{}));
    try std.testing.expect(!rowsGeometry(2560, 12288, 1, 1, 64, .{}).nax);
    try std.testing.expectEqual(nax, rowsGeometry(2560, 12288, 2, 1, 64, .{}).nax);
    try std.testing.expectEqual(PROJECT_ROWS_MAX, rowsMax(.{ .wide = true }));
    try std.testing.expectEqual(if (nax) NAX_ROWS_MAX else ROWS_SMAT_MAX, rowsMax(.{ .exact = true, .wide = true }));
    try std.testing.expectEqual(nax, rowsGeometry(2560, 12288, 1, 1, 64, .{ .exact = true }).nax);
    try std.testing.expect(!rowsGeometry(5120, 129280, 1, 1, 64, .{ .exact = true }).nax);
    try std.testing.expectEqual(PROJECT_ROWS_MAX, rowsMax(.{ .exact = true }));
}

test "exl3 NAX UNR=2 on KPH=2,4 matches UNR=1 bit for bit and NAX_ULTRA_K6 only activates on M5 Ultra K6" {
    const t = std.testing;
    // 1. NAX_ULTRA_K6 activation & fallback rules (host-level geometry checks across profiles).
    {
        const ultra = device.withProfile(device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
        defer ultra.end();
        const ultra_cases = [_]struct { in: c_int, out: c_int, kph: c_int, nsplit: c_int }{
            .{ .in = 16384, .out = 3072, .kph = 4, .nsplit = 8 },
            .{ .in = 8192, .out = 3072, .kph = 4, .nsplit = 8 },
            .{ .in = 1024, .out = 16384, .kph = 4, .nsplit = 1 },
            .{ .in = 3072, .out = 16384, .kph = 4, .nsplit = 2 },
            .{ .in = 3072, .out = 8192, .kph = 4, .nsplit = 2 },
            .{ .in = 3072, .out = 13824, .kph = 4, .nsplit = 2 },
            .{ .in = 13824, .out = 3072, .kph = 4, .nsplit = 9 },
            .{ .in = 3072, .out = 120832, .kph = 1, .nsplit = 1 },
        };
        for (ultra_cases) |c| {
            const g = rowsGeometryFor(c.in, c.out, 1, 1, 96, true);
            try t.expectEqual(c.kph, g.kph);
            try t.expectEqual(c.nsplit, g.nsplit);
            try t.expectEqual(@as(c_int, 2), g.unr);
        }
        // Non-K6 (n=64) on M5 Ultra must NOT hit NAX_ULTRA_K6.
        try t.expect(rowsGeometryFor(1024, 16384, 1, 1, 64, true).nsplit > 1);
        try t.expect(rowsGeometryFor(3072, 120832, 1, 1, 64, true).nsplit > 1);
        // Non-divisible k_slice falls back to UNR=1 cleanly.
        nax_geom_force = .{ .kph = 4, .nsplit = 3 };
        defer nax_geom_force = null;
        try t.expectEqual(@as(c_int, 1), rowsGeometryFor(192, 256, 1, 1, 96, true).unr);
        try t.expectEqual(@as(c_int, 2), rowsGeometryFor(384, 256, 1, 1, 96, true).unr);
    }
    {
        const max_p = device.withProfile(device.Profile.from("g17s", .{ .major = 26, .minor = 2 }, false));
        defer max_p.end();
        try t.expect(rowsGeometryFor(1024, 16384, 1, 1, 96, true).nsplit > 1);
        try t.expect(rowsGeometryFor(3072, 120832, 1, 1, 96, true).nsplit > 1);
    }
    {
        const simd_p = device.withProfile(device.simdOnly());
        defer simd_p.end();
        try t.expect(!rowsGeometry(1024, 16384, 1, 1, 96, .{ .exact = true }).nax);
        try t.expect(!rowsGeometry(3072, 120832, 1, 1, 96, .{ .exact = true }).nax);
    }

    // 2. GPU bit-exactness of UNR=2 vs UNR=1 on KPH=2 and KPH=4 (folded and split, 1/8/12 rows, n=48/96).
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    defer kernels.setDecodeParams(.mul1);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    const k_cases = [_]struct { kph: c_int, nsplit: c_int }{
        .{ .kph = 2, .nsplit = 1 },
        .{ .kph = 2, .nsplit = 3 },
        .{ .kph = 4, .nsplit = 1 },
        .{ .kph = 4, .nsplit = 3 },
    };
    const row_list = [_]usize{ 1, 8, 12 };
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    // Full 2 n x 4 (kph,nsplit) x 3 rows matrix on Cooler (sushi.metallib) in one eval per n, plus MLX JIT cross-check.
    {
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        defer side_cache.dropAll(1);
        for ([_]u32{ 48, 96 }) |n| {
            const rig = try RowsRig.init(alloc, 0x2002 + n, 384, 512, 1, n);
            const up = try RowsRig.Uploaded.init(rig);
            defer up.deinit();
            var y1s: [k_cases.len * row_list.len]mlx.mlx_array = @splat(.{});
            var y2s: [k_cases.len * row_list.len]mlx.mlx_array = @splat(.{});
            var counts: [k_cases.len * row_list.len]usize = undefined;
            var idx: usize = 0;
            defer for (0..idx) |i| {
                _ = mlx.mlx_array_free(y1s[i]);
                _ = mlx.mlx_array_free(y2s[i]);
            };
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            for (k_cases) |kc| {
                for (row_list) |rows| {
                    const chunk = rowsChunk(384, @intCast(rows), kc.nsplit);
                    const g1: RowsGeom = .{ .tgrp = 4, .kph = kc.kph, .nsplit = kc.nsplit, .chunk = chunk, .nax = true, .unr = 1, .r32 = true, .sw = true };
                    const g2: RowsGeom = .{ .tgrp = 4, .kph = kc.kph, .nsplit = kc.nsplit, .chunk = chunk, .nax = true, .unr = 2, .r32 = true, .sw = true };
                    y1s[idx] = try up.launchRun(rig, alloc, s, 0, rows, g1, try rowsKernel(g1));
                    y2s[idx] = try up.launchRun(rig, alloc, s, 0, rows, g2, try rowsKernel(g2));
                    counts[idx] = rows * 512;
                    try mlx.check(mlx.mlx_vector_array_append_value(ev, y1s[idx]));
                    try mlx.check(mlx.mlx_vector_array_append_value(ev, y2s[idx]));
                    idx += 1;
                }
            }
            try mlx.check(mlx.mlx_eval(ev));
            for (0..idx) |i| {
                try t.expectEqualSlices(u16, try RowsRig.u16View(y1s[i], counts[i]), try RowsRig.u16View(y2s[i], counts[i]));
            }
        }
    }
    // MLX JIT cross-check on KPH=4, nsplit=3, rows=8, n=96.
    {
        mlx.engine.enabled = false;
        const ms = mlx.gpuStream();
        const rig = try RowsRig.init(alloc, 0x2002 + 96, 384, 512, 1, 96);
        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();
        const chunk = rowsChunk(384, 8, 3);
        const g1: RowsGeom = .{ .tgrp = 4, .kph = 4, .nsplit = 3, .chunk = chunk, .nax = true, .unr = 1, .r32 = true, .sw = true };
        const g2: RowsGeom = .{ .tgrp = 4, .kph = 4, .nsplit = 3, .chunk = chunk, .nax = true, .unr = 2, .r32 = true, .sw = true };
        const y1 = try up.launchRun(rig, alloc, ms, 0, 8, g1, try rowsKernel(g1));
        defer _ = mlx.mlx_array_free(y1);
        const y2 = try up.launchRun(rig, alloc, ms, 0, 8, g2, try rowsKernel(g2));
        defer _ = mlx.mlx_array_free(y2);
        const ev = mlx.mlx_vector_array_new_data(&.{ y1, y2 }, 2);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
        try t.expectEqualSlices(u16, try RowsRig.u16View(y1, 8 * 512), try RowsRig.u16View(y2, 8 * 512));
    }
}

test "exl3 counted spill-free sum, two-pass norm, and scalar-gv pair match separate finish at nsplit=32 and rows 1..8 on engine" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    defer kernels.setDecodeParams(.mul1);

    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xc007_f170);
    const rnd = prng.random();
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // Case A: in=4096, out=256, nsplit=32 (> old 24 cap), kph=1 (NAX) / kph=4 (SIMD), rows=1,3,8 (exercises gv0+gv1).
    // Case B: in=1152, out=256, nsplit=9 (Hy4 dense_down split), kph=4 (NAX), rows=1,8.
    const shapes = [_]struct { in: c_int, out: c_int, nsplit: c_int, kph: c_int, nax: bool, rows: []const c_int }{
        .{ .in = 4096, .out = 256, .nsplit = 32, .kph = 1, .nax = true, .rows = &.{ 1, 3, 8 } },
        .{ .in = 1152, .out = 256, .nsplit = 9, .kph = 4, .nax = true, .rows = &.{ 1, 8 } },
        .{ .in = 4096, .out = 256, .nsplit = 32, .kph = 4, .nax = false, .rows = &.{ 1, 3, 8 } },
    };

    for (shapes) |sh| {
        if (sh.nax and !kernels.gemmNaxOn()) continue;
        const rate: exl3.Rate = .{ .n = 96 };
        const in_u: usize = @intCast(sh.in);
        const out_u: usize = @intCast(sh.out);
        var trs: [2]mlx.mlx_array = undefined;
        var suhs: [2]mlx.mlx_array = undefined;
        var svhs: [2]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (0..made) |bi| {
            _ = mlx.mlx_array_free(trs[bi]);
            _ = mlx.mlx_array_free(suhs[bi]);
            _ = mlx.mlx_array_free(svhs[bi]);
        };
        for (0..2) |bi| {
            const tr_h = try alloc.alloc(u16, (in_u / 16) * (out_u / 16) * rate.halfwords());
            rnd.bytes(std.mem.sliceAsBytes(tr_h));
            const su_h = try alloc.alloc(u16, in_u);
            const sv_h = try alloc.alloc(u16, out_u);
            for (su_h) |*v| v.* = exl3.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.005 + rnd.float(f32) * 0.02));
            for (sv_h) |*v| v.* = exl3.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.5 + rnd.float(f32)));
            trs[bi] = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &.{ 1, @divExact(sh.in, 16), @divExact(sh.out, 16), @intCast(rate.halfwords()) }, 4, .uint16));
            errdefer _ = mlx.mlx_array_free(trs[bi]);
            suhs[bi] = try host_side.made(mlx.mlx_array_new_data(su_h.ptr, &.{ 1, sh.in }, 2, .float16));
            errdefer _ = mlx.mlx_array_free(suhs[bi]);
            svhs[bi] = try host_side.made(mlx.mlx_array_new_data(sv_h.ptr, &.{ 1, sh.out }, 2, .float16));
            made += 1;
        }
        const nw_f = try alloc.alloc(f32, out_u);
        for (nw_f) |*v| v.* = 0.5 + rnd.float(f32);
        const nw_f32 = try host_side.made(mlx.mlx_array_new_data(nw_f.ptr, &.{sh.out}, 1, .float32));
        defer _ = mlx.mlx_array_free(nw_f32);
        var nw_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nw_bf16);
        try mlx.check(mlx.mlx_astype(&nw_bf16, nw_f32, .bfloat16, s));
        const eps_v = [_]f32{1e-5};
        const eps = try host_side.made(mlx.mlx_array_new_data(&eps_v, &.{1}, 1, .float32));
        defer _ = mlx.mlx_array_free(eps);

        for (sh.rows) |rows| {
            const xf = try alloc.alloc(f32, @as(usize, @intCast(rows)) * in_u);
            for (xf) |*v| v.* = (rnd.float(f32) * 2 - 1) * 2.0;
            const x = try host_side.made(mlx.mlx_array_new_data(xf.ptr, &.{ rows, sh.in }, 2, .float32));
            defer _ = mlx.mlx_array_free(x);

            const l: RowsLaunch = .{ .in_dim = sh.in, .out_dim = sh.out, .rows = rows, .groups = 1, .n = rate.n, .out_dt = .float32, .thru = true };
            const g: RowsGeom = if (sh.nax)
                .{ .tgrp = 4, .kph = sh.kph, .nsplit = sh.nsplit, .chunk = rowsChunk(sh.in, rows, sh.nsplit), .nax = true, .unr = 2, .r32 = true, .sw = true }
            else
                .{ .tgrp = if (rows == 1) 1 else 2, .kph = 4, .nsplit = sh.nsplit, .chunk = rowsChunk(sh.in, rows, sh.nsplit) };

            const tk = try rowsThruKernel(g);
            const n_elem: usize = @intCast(rows * sh.out);
            // Enqueue all 4 checks (thru, stored, bf16/f32 norm, pair) and evaluate in ONE GPU sync.
            const ref_thru = try launchRows(s, x, trs[0], suhs[0], svhs[0], l, g, tk, null, null);
            defer _ = mlx.mlx_array_free(ref_thru);
            const got_thru = (try launchRowsCounted(s, x, trs[0], suhs[0], svhs[0], l, g, .thru)).?;
            defer _ = mlx.mlx_array_free(got_thru);

            var ref_stored = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_stored);
            try mlx.check(mlx.mlx_astype(&ref_stored, ref_thru, .bfloat16, s));
            const got_stored = (try launchRowsCounted(s, x, trs[0], suhs[0], svhs[0], l, g, .stored)).?;
            defer _ = mlx.mlx_array_free(got_stored);

            const nws = [_]mlx.mlx_array{ nw_bf16, nw_f32 };
            var ref_norms: [2]mlx.mlx_array = @splat(.{});
            var got_norms: [2]mlx.mlx_array = @splat(.{});
            defer for (0..2) |ni| {
                if (ref_norms[ni].ctx != null) _ = mlx.mlx_array_free(ref_norms[ni]);
                if (got_norms[ni].ctx != null) _ = mlx.mlx_array_free(got_norms[ni]);
            };
            for (nws, 0..) |nw, ni| {
                const norm: Norm = .{ .w = nw, .eps = eps, .cols = sh.out };
                ref_norms[ni] = try launchRowsNormed(s, x, trs[0], suhs[0], svhs[0], l, g, tk, @splat(sh.out), null, norm);
                got_norms[ni] = (try launchRowsCounted(s, x, trs[0], suhs[0], svhs[0], l, g, .{ .normed = norm })).?;
            }

            const ref_up = try launchRows(s, x, trs[1], suhs[1], svhs[1], l, g, tk, null, null);
            defer _ = mlx.mlx_array_free(ref_up);
            var sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig);
            try mlx.check(mlx.mlx_sigmoid(&sig, ref_thru, s));
            var silu = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(silu);
            try mlx.check(mlx.mlx_multiply(&silu, ref_thru, sig, s));
            var ref_pair = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_pair);
            try mlx.check(mlx.mlx_multiply(&ref_pair, silu, ref_up, s));
            const got_pair = (try launchRowsPair(s, x, .{ trs[0], suhs[0], svhs[0] }, .{ trs[1], suhs[1], svhs[1] }, l, g)).?;
            defer _ = mlx.mlx_array_free(got_pair);

            const ev = mlx.mlx_vector_array_new_data(&.{ ref_thru, got_thru, ref_stored, got_stored, ref_norms[0], got_norms[0], ref_norms[1], got_norms[1], ref_pair, got_pair }, 10);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(ref_thru) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_float32(got_thru) orelse return error.Unreadable)[0..n_elem]);
            try t.expectEqualSlices(u16, (mlx.mlx_array_data_uint16(ref_stored) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_uint16(got_stored) orelse return error.Unreadable)[0..n_elem]);
            for (0..2) |ni| {
                try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(ref_norms[ni]) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_float32(got_norms[ni]) orelse return error.Unreadable)[0..n_elem]);
            }
            try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(ref_pair) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_float32(got_pair) orelse return error.Unreadable)[0..n_elem]);
        }
    }
}

test "exl3 project_rows: countedFits and normedRingFits enforce SRAM caps and pinCfg keys thru" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.engine.stream();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;

    const g: RowsGeom = .{ .tgrp = 4, .kph = 2, .nsplit = 4, .chunk = 256, .nax = true, .unr = 2, .r32 = true, .sw = true };
    const base_l: RowsLaunch = .{ .in_dim = 1024, .out_dim = 1024, .rows = 8, .groups = 1, .n = 64, .out_dt = .float32, .thru = true };
    try t.expect(countedFits(s, base_l, g, .thru));
    var bad_g = g;
    bad_g.unr = 1;
    try t.expect(!countedFits(s, base_l, bad_g, .thru));
    var bad_l = base_l;
    bad_l.rows = 0;
    try t.expect(!countedFits(s, bad_l, g, .thru));
    bad_l.rows = PROJECT_ROWS_MAX + 1;
    try t.expect(!countedFits(s, bad_l, g, .thru));
    bad_l.rows = NAX_ROWS_MAX;
    try t.expect(!countedFits(s, bad_l, g, .thru));

    const bf2048: [2048]u16 = @splat(0);
    const f0 = [_]f32{1e-5};
    const iv0 = [_]i32{0};
    const scope = host_side.enter(s);
    defer scope.end();
    const w_ok = try host_side.made(mlx.mlx_array_new_data(&bf2048, &.{2048}, 1, .bfloat16));
    defer _ = mlx.mlx_array_free(w_ok);
    const w_hi = try host_side.made(mlx.mlx_array_new_data(&bf2048, &.{1024}, 1, .bfloat16));
    defer _ = mlx.mlx_array_free(w_hi);
    const eps_f = try host_side.made(mlx.mlx_array_new_data(&f0, &.{1}, 1, .float32));
    defer _ = mlx.mlx_array_free(eps_f);
    const pos_i = try host_side.made(mlx.mlx_array_new_data(&iv0, &.{1}, 1, .int32));
    defer _ = mlx.mlx_array_free(pos_i);

    const ring_g: RowsGeom = .{ .tgrp = 1, .kph = 4, .nsplit = 2, .chunk = 512, .nax = false };
    const norm_ok: Norm = .{ .w = w_ok, .eps = eps_f, .cols = 2048 };
    const ring_l_ok: RowsLaunch = .{ .in_dim = 1024, .out_dim = 4096, .rows = 1, .groups = 1, .n = 64, .out_dt = .bfloat16, .thru = false };
    const kr_ok: KvRing = .{ .kw = w_ok, .freqs = eps_f, .pos = pos_i, .ring = w_ok, .cap = 64, .kv_dim = 2048, .rd = 64, .qat = false };
    try t.expect(normedRingFits(ring_l_ok, ring_g, .{ 2048, 4096, 4096 }, norm_ok, kr_ok));

    // Keep out_dim <= 4096 so normedFits passes and ONLY kv_dim > 2048 causes normedRingFits to return false.
    const norm_hi: Norm = .{ .w = w_hi, .eps = eps_f, .cols = 1024 };
    const ring_l_hi: RowsLaunch = .{ .in_dim = 1024, .out_dim = 3200, .rows = 1, .groups = 1, .n = 64, .out_dt = .bfloat16, .thru = false };
    const kr_hi: KvRing = .{ .kw = w_hi, .freqs = eps_f, .pos = pos_i, .ring = w_hi, .cap = 64, .kv_dim = 2176, .rd = 64, .qat = false };
    try t.expect(normedFits(ring_l_hi, ring_g, .{ 1024, 3200, 3200 }, norm_hi));
    try t.expect(!normedRingFits(ring_l_hi, ring_g, .{ 1024, 3200, 3200 }, norm_hi, kr_hi));

    // pinCfg must cache distinct configs for thru=false (OutT=f32) vs thru=true (OutT=bf16) at identical launch geometry.
    const l_plain: RowsLaunch = .{ .in_dim = 512, .out_dim = 512, .rows = 2, .groups = 1, .n = 64, .out_dt = .float32, .thru = false };
    var l_thru = l_plain;
    l_thru.thru = true;
    const p1 = try pinCfg(l_plain, ring_g, null);
    const p2 = try pinCfg(l_thru, ring_g, null);
    try t.expect(p1.cfg.ctx != p2.cfg.ctx);
}

fn expectLmHeadClose(ref_f32: []const f32, got_f32: []const f32, rows: usize, n: u32, dt: mlx.mlx_dtype) !void {
    const t = std.testing;
    var max_diff: f32 = 0;
    var max_abs: f32 = 0;
    var sum_sq_diff: f64 = 0;
    var sum_sq_ref: f64 = 0;
    for (ref_f32, got_f32) |rf, gf| {
        try t.expect(std.math.isFinite(gf));
        const d = @abs(rf - gf);
        if (d > max_diff) max_diff = d;
        if (@abs(rf) > max_abs) max_abs = @abs(rf);
        sum_sq_diff += @as(f64, d) * @as(f64, d);
        sum_sq_ref += @as(f64, rf) * @as(f64, rf);
    }
    const rms_diff = @sqrt(sum_sq_diff / @as(f64, @floatFromInt(ref_f32.len)));
    const rms_ref = @sqrt(sum_sq_ref / @as(f64, @floatFromInt(ref_f32.len)));
    errdefer std.debug.print("lm_head_nax n={d} {s} rows={d}: max_diff={d:.4} max_abs={d:.4} rms_diff={d:.6} rms_ref={d:.4}\n", .{ n, @tagName(dt), rows, max_diff, max_abs, rms_diff, rms_ref });
    try t.expect(rms_diff <= 2e-3 * rms_ref);
    try t.expect(max_diff <= 5e-3 * max_abs + 0.05);
}

test "exl3 multi-row mode: lm_head_nax keeps 1..8 rows on SIMD and switches 9..16 rows to one NAX launch" {
    const t = std.testing;
    const mode: Mode = .{ .exact = true, .wide = true, .lm_head_nax = true };
    const geom_cases = [_]struct { arch: [:0]const u8, n: c_int, nsplit: c_int }{
        .{ .arch = "g17d", .n = 96, .nsplit = 1 },
        .{ .arch = "g17d", .n = 64, .nsplit = 2 },
        .{ .arch = "g17s", .n = 96, .nsplit = 2 },
        .{ .arch = "g17s", .n = 64, .nsplit = 2 },
    };
    for (geom_cases) |gc| {
        const prof = device.withProfile(device.Profile.from(gc.arch, .{ .major = 26, .minor = 2 }, false));
        defer prof.end();
        for ([_][2]c_int{ .{ 5120, 129280 }, .{ 3072, 120832 } }) |dims| {
            for (1..@as(usize, @intCast(NAX_ROWS_MAX)) + 1) |r| {
                const g_off = rowsGeometry(dims[0], dims[1], @intCast(r), 1, gc.n, .{ .exact = true, .wide = true });
                try t.expect(!g_off.nax);
                const g = rowsGeometry(dims[0], dims[1], @intCast(r), 1, gc.n, mode);
                try t.expectEqual(r > @as(usize, @intCast(PROJECT_ROWS_MAX)), g.nax);
                if (g.nax) {
                    const want_kph: c_int = if (std.mem.eql(u8, gc.arch, "g17d") and gc.n == 96 and dims[0] == 5120) 2 else 1;
                    try t.expectEqual(want_kph, g.kph);
                    try t.expectEqual(gc.nsplit, g.nsplit);
                }
            }
        }
    }

    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const prev_eng = mlx.engine.enabled;
    defer mlx.engine.enabled = prev_eng;
    // n=96 exercises folded kph=1,nsplit=1 on M5 Ultra; n=64 exercises nsplit=2 (ROWS_FINISH_SOURCE) on all NAX GPUs.
    // Full 2 dims x 2 rates x 3 rows x 2 dtypes matrix runs on Cooler (sushi.metallib) uploading each 300-500 MB
    // trellis ONCE and batching (y_ref, y_nax, y) per launch; MLX JIT cross-checks 3072x120832 n=64 rows=9 f16.
    for ([_][2]usize{ .{ 5120, 129280 }, .{ 3072, 120832 } }) |dims| {
        const in = dims[0];
        const out = dims[1];
        for ([_]u32{ 96, 64 }) |n| {
            var arena = std.heap.ArenaAllocator.init(t.allocator);
            defer arena.deinit();
            const alloc = arena.allocator();
            const rig = try RowsRig.init(alloc, 0x1ead + n + out, in, out, 1, n);
            const xf32_host = try alloc.alloc(f32, @as(usize, @intCast(NAX_ROWS_MAX)) * in);
            for (rig.xh, xf32_host) |bits, *f| f.* = exl3.f16BitsToF32(bits);

            {
                mlx.engine.enabled = true;
                const s = mlx.engine.stream();
                const scope = mlx.engine.enter(s);
                defer scope.end();
                defer side_cache.dropAll(1);

                const up = try RowsRig.Uploaded.init(rig);
                defer up.deinit();

                if (n == 96) {
                    const r1_ref = try up.launchProject(rig, s, 0, 1, .{ .exact = true, .wide = true });
                    defer _ = mlx.mlx_array_free(r1_ref);
                    const r1_got = try up.launchProject(rig, s, 0, 1, mode);
                    defer _ = mlx.mlx_array_free(r1_got);
                    const r8_ref = try up.launchProject(rig, s, 0, 8, .{ .exact = true, .wide = true });
                    defer _ = mlx.mlx_array_free(r8_ref);
                    const r8_got = try up.launchProject(rig, s, 0, 8, mode);
                    defer _ = mlx.mlx_array_free(r8_got);
                    const ev = mlx.mlx_vector_array_new_data(&.{ r1_ref, r1_got, r8_ref, r8_got }, 4);
                    defer _ = mlx.mlx_vector_array_free(ev);
                    try mlx.check(mlx.mlx_eval(ev));
                    try t.expectEqualSlices(u16, try RowsRig.u16View(r1_ref, out), try RowsRig.u16View(r1_got, out));
                    try t.expectEqualSlices(u16, try RowsRig.u16View(r8_ref, 8 * out), try RowsRig.u16View(r8_got, 8 * out));
                }

                for ([_]usize{ 9, 13, 16 }) |rows| {
                    const g = rowsGeometry(@intCast(in), @intCast(out), @intCast(rows), 1, @intCast(n), mode);
                    try t.expect(g.nax);
                    if (n == 64) try t.expectEqual(@as(c_int, 2), g.nsplit);
                    const want_dispatches: u32 = if (g.nsplit > 1) 2 else 1;

                    for ([_]mlx.mlx_dtype{ .float16, .float32 }) |dt| {
                        const x = if (dt == .float16)
                            try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &[_]c_int{ @intCast(rows), @intCast(in) }, 2, .float16))
                        else
                            try host_side.made(mlx.mlx_array_new_data(xf32_host.ptr, &[_]c_int{ @intCast(rows), @intCast(in) }, 2, .float32));
                        defer _ = mlx.mlx_array_free(x);

                        const y_ref = try projectRows(s, x, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true });
                        defer _ = mlx.mlx_array_free(y_ref);
                        const y_nax = try projectRows(s, x, up.tr, up.suh, up.svh, .{ .exact = false, .wide = true });
                        defer _ = mlx.mlx_array_free(y_nax);
                        kernels.resetFusedDispatchCount();
                        const y = try projectRows(s, x, up.tr, up.suh, up.svh, mode);
                        defer _ = mlx.mlx_array_free(y);
                        try t.expectEqual(want_dispatches, kernels.fusedDispatchCount());
                        try t.expectEqual(dt, mlx.mlx_array_dtype(y));

                        var r_f32 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(r_f32);
                        var n_f32 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(n_f32);
                        var g_f32 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(g_f32);
                        try mlx.check(mlx.mlx_astype(&r_f32, y_ref, .float32, s));
                        try mlx.check(mlx.mlx_astype(&n_f32, y_nax, .float32, s));
                        try mlx.check(mlx.mlx_astype(&g_f32, y, .float32, s));
                        const ev = mlx.mlx_vector_array_new_data(&.{ r_f32, n_f32, g_f32 }, 3);
                        defer _ = mlx.mlx_vector_array_free(ev);
                        try mlx.check(mlx.mlx_eval(ev));
                        const count = rows * out;
                        const ref_f32 = (mlx.mlx_array_data_float32(r_f32) orelse return error.Unreadable)[0..count];
                        const nax_f32 = (mlx.mlx_array_data_float32(n_f32) orelse return error.Unreadable)[0..count];
                        const got_f32 = (mlx.mlx_array_data_float32(g_f32) orelse return error.Unreadable)[0..count];
                        try t.expectEqualSlices(f32, nax_f32, got_f32);
                        try expectLmHeadClose(ref_f32, got_f32, rows, n, dt);
                    }
                }
            }

            if (in == 3072 and n == 64) {
                mlx.engine.enabled = false;
                const ms = mlx.gpuStream();
                const up = try RowsRig.Uploaded.init(rig);
                defer up.deinit();
                const rows: usize = 9;
                const x = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &[_]c_int{ @intCast(rows), @intCast(in) }, 2, .float16));
                defer _ = mlx.mlx_array_free(x);
                const y_nax = try projectRows(ms, x, up.tr, up.suh, up.svh, .{ .exact = false, .wide = true });
                defer _ = mlx.mlx_array_free(y_nax);
                kernels.resetFusedDispatchCount();
                const y = try projectRows(ms, x, up.tr, up.suh, up.svh, mode);
                defer _ = mlx.mlx_array_free(y);
                try t.expectEqual(@as(u32, 2), kernels.fusedDispatchCount());
                try t.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(y));
                var nc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(nc);
                var gc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gc);
                try mlx.check(mlx.mlx_contiguous(&nc, y_nax, false, ms));
                try mlx.check(mlx.mlx_contiguous(&gc, y, false, ms));
                const ev = mlx.mlx_vector_array_new_data(&.{ nc, gc }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                try t.expectEqualSlices(u16, try RowsRig.u16View(nc, rows * out), try RowsRig.u16View(gc, rows * out));
            }
        }
    }
}

fn bf16FromF32(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

fn expectRowsMatch(alone: []const []const u16, got: []const u16, rows: usize, out_dim: usize, bounds: ?[3]c_int, segs: usize) !void {
    const t = std.testing;
    if (bounds) |b| {
        const starts: [4]usize = .{ 0, @intCast(b[0]), @intCast(b[1]), @intCast(b[2]) };
        for (0..segs) |seg| {
            const lo = starts[seg];
            const hi = starts[seg + 1];
            const w = hi - lo;
            for (0..rows) |r| {
                try t.expectEqualSlices(u16, alone[r][lo..hi], got[lo * rows + r * w ..][0..w]);
            }
        }
    } else {
        for (0..rows) |r| try t.expectEqualSlices(u16, alone[r], got[r * out_dim ..][0..out_dim]);
    }
}

fn checkFlashNextParity(
    gpa: std.mem.Allocator,
    s: mlx.mlx_stream,
    in_dim: usize,
    out_dim: usize,
    n: u32,
    dt: mlx.mlx_dtype,
    bounds: ?[3]c_int,
    segs: usize,
    seed: u64,
    static_rows: []const usize,
    dyn_rows_list: []const usize,
) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    var max_rows: usize = 1;
    for (static_rows) |r| max_rows = @max(max_rows, r);
    for (dyn_rows_list) |r| max_rows = @max(max_rows, r);

    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const tr_h = try alloc.alloc(u16, (in_dim / 16) * (out_dim / 16) * n);
    rnd.bytes(std.mem.sliceAsBytes(tr_h));
    const su_h = try alloc.alloc(u16, segs * in_dim);
    const sv_h = try alloc.alloc(u16, out_dim);
    for ([2][]u16{ su_h, sv_h }) |v| for (v) |*e| {
        const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
        e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    };
    const x_h = try alloc.alloc(u16, max_rows * in_dim);
    for (x_h) |*v| {
        const f = rnd.float(f32) * 2 - 1;
        v.* = if (dt == .bfloat16) bf16FromF32(f) else exl3.f32ToF16Bits(f);
    }

    const exact_wide: Mode = .{ .exact = true, .wide = true };
    const tr_shape = [_]c_int{ 1, @divExact(@as(c_int, @intCast(in_dim)), 16), @divExact(@as(c_int, @intCast(out_dim)), 16), @intCast(n) };
    const su_shape = [_]c_int{ @intCast(segs), @intCast(in_dim) };
    const sv_shape = [_]c_int{ 1, @intCast(out_dim) };

    const tr = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &tr_shape, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr);
    const suh = try host_side.made(mlx.mlx_array_new_data(su_h.ptr, &su_shape, 2, .float16));
    defer _ = mlx.mlx_array_free(suh);
    const svh = try host_side.made(mlx.mlx_array_new_data(sv_h.ptr, &sv_shape, 2, .float16));
    defer _ = mlx.mlx_array_free(svh);

    // Batch all 1-row baseline, static_rows, and dyn_rows_list launches into ONE GPU sync barrier.
    const y1s = try alloc.alloc(mlx.mlx_array, max_rows);
    var made_y1: usize = 0;
    defer for (y1s[0..made_y1]) |y1| {
        _ = mlx.mlx_array_free(y1);
    };
    for (0..max_rows) |r| {
        const x1 = try host_side.made(mlx.mlx_array_new_data(x_h[r * in_dim ..].ptr, &.{ 1, @intCast(in_dim) }, 2, dt));
        defer _ = mlx.mlx_array_free(x1);
        y1s[r] = if (bounds) |b|
            try projectRowsSegmented(s, x1, tr, suh, svh, b, exact_wide)
        else
            try projectRows(s, x1, tr, suh, svh, exact_wide);
        made_y1 += 1;
    }
    const y1_vec = mlx.mlx_vector_array_new_data(y1s.ptr, y1s.len);
    defer _ = mlx.mlx_vector_array_free(y1_vec);
    var y1_cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y1_cat);
    try mlx.check(mlx.mlx_concatenate_axis(&y1_cat, y1_vec, 0, s));
    var y1_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y1_c);
    try mlx.check(mlx.mlx_contiguous(&y1_c, y1_cat, false, s));

    const total_many = static_rows.len + dyn_rows_list.len;
    const many_cs = try alloc.alloc(mlx.mlx_array, total_many);
    const many_rows = try alloc.alloc(usize, total_many);
    var made_m: usize = 0;
    defer for (many_cs[0..made_m]) |mc| {
        _ = mlx.mlx_array_free(mc);
    };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_vector_array_append_value(ev, y1_c));

    for (static_rows) |rows| {
        const xm = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &.{ @intCast(rows), @intCast(in_dim) }, 2, dt));
        defer _ = mlx.mlx_array_free(xm);
        const ym = if (bounds) |b|
            try projectRowsSegmented(s, xm, tr, suh, svh, b, exact_wide)
        else
            try projectRows(s, xm, tr, suh, svh, exact_wide);
        defer _ = mlx.mlx_array_free(ym);
        many_cs[made_m] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&many_cs[made_m], ym, false, s));
        many_rows[made_m] = rows;
        try mlx.check(mlx.mlx_vector_array_append_value(ev, many_cs[made_m]));
        made_m += 1;
    }

    if (dyn_rows_list.len > 0) {
        dyn_rows = true;
        defer dyn_rows = false;
        for (dyn_rows_list) |rows| {
            const xm = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &.{ @intCast(rows), @intCast(in_dim) }, 2, dt));
            defer _ = mlx.mlx_array_free(xm);
            const ym = if (bounds) |b|
                try projectRowsSegmented(s, xm, tr, suh, svh, b, exact_wide)
            else
                try projectRows(s, xm, tr, suh, svh, exact_wide);
            defer _ = mlx.mlx_array_free(ym);
            many_cs[made_m] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&many_cs[made_m], ym, false, s));
            many_rows[made_m] = rows;
            try mlx.check(mlx.mlx_vector_array_append_value(ev, many_cs[made_m]));
            made_m += 1;
        }
    }

    try mlx.check(mlx.mlx_eval(ev));
    const u16Ptr = struct {
        fn get(arr: mlx.mlx_array, count: usize, d: mlx.mlx_dtype) ![]const u16 {
            const ptr: [*]const u16 = switch (d) {
                .float16 => @ptrCast(mlx.mlx_array_data_float16(arr) orelse return error.F16Unreadable),
                .bfloat16 => mlx.mlx_array_data_bfloat16(arr) orelse return error.Unreadable,
                else => unreachable,
            };
            return ptr[0..count];
        }
    }.get;
    const alone_flat = try u16Ptr(y1_c, max_rows * out_dim, dt);
    const alone = try alloc.alloc([]const u16, max_rows);
    for (alone, 0..) |*a, r| a.* = alone_flat[r * out_dim ..][0..out_dim];
    for (0..made_m) |mi| {
        const rows = many_rows[mi];
        try expectRowsMatch(alone, try u16Ptr(many_cs[mi], rows * out_dim, dt), rows, out_dim, bounds, segs);
    }
}

test "exl3 NAX_TUNED Flash-Next shapes keep UNR=2, guard Ultra and shared-expert shapes, and hold per-row byte identity across rows 1..16" {
    const t = std.testing;
    const exact_wide: Mode = .{ .exact = true, .wide = true };
    const tuned = [_]struct { in: c_int, out: c_int, kph: c_int, nsplit: c_int, ultra_kph: c_int, ultra_nsplit: c_int }{
        .{ .in = 6144, .out = 2560, .kph = 4, .nsplit = 6, .ultra_kph = 1, .ultra_nsplit = 16 },
        .{ .in = 2560, .out = 16384, .kph = 4, .nsplit = 5, .ultra_kph = 1, .ultra_nsplit = 5 },
        .{ .in = 2560, .out = 13312, .kph = 4, .nsplit = 5, .ultra_kph = 1, .ultra_nsplit = 5 },
        .{ .in = 2560, .out = 248320, .kph = 2, .nsplit = 1, .ultra_kph = 1, .ultra_nsplit = 1 },
    };
    const shared_shapes = [_][2]c_int{ .{ 2560, 1280 }, .{ 640, 2560 } };

    // 1. Host geometry contract on M5 Max (g17s): tuned splits, NAX on (including 2560 -> 248320), UNR=2, tgrp=4,
    //    chunk=256 at rows=16; groups > 1 does not match; shared-expert shapes stay on kph == 1, nsplit >= 2 across rows 1..16.
    {
        const prof = device.withProfile(device.Profile.from("g17s", .{ .major = 26, .minor = 2 }, false));
        defer prof.end();
        for ([_]c_int{ 64, 96 }) |n| {
            for (tuned) |c| {
                for (1..@as(usize, @intCast(NAX_ROWS_MAX)) + 1) |rows| {
                    const g = rowsGeometry(c.in, c.out, @intCast(rows), 1, n, exact_wide);
                    try t.expect(g.nax);
                    try t.expectEqual(@as(c_int, 4), g.tgrp);
                    try t.expectEqual(c.kph, g.kph);
                    try t.expectEqual(c.nsplit, g.nsplit);
                    try t.expectEqual(@as(c_int, 2), g.unr);
                    try t.expectEqual(c.nsplit == 1, rowsFolds(g));
                    try t.expectEqual(@as(c_int, 0), @rem(g.chunk, 128));
                    if (rows == @as(usize, @intCast(ROWS_NAX_BF16_MAX))) try t.expectEqual(@as(c_int, 256), g.chunk);
                    if (rows == @as(usize, @intCast(NAX_ROWS_MAX))) try t.expectEqual(@as(c_int, 128), g.chunk);
                }
                const g2 = rowsGeometry(c.in, c.out, 1, 2, n, exact_wide);
                try t.expect(g2.nax);
                try t.expectEqual(@as(c_int, 1), g2.kph);
            }
            for (shared_shapes) |sh| {
                for (1..@as(usize, @intCast(NAX_ROWS_MAX)) + 1) |rows| {
                    const g = rowsGeometry(sh[0], sh[1], @intCast(rows), 1, n, exact_wide);
                    try t.expect(g.nax);
                    try t.expectEqual(@as(c_int, 4), g.tgrp);
                    try t.expectEqual(@as(c_int, 2), g.unr);
                    try t.expectEqual(@as(c_int, 1), g.kph);
                    try t.expect(g.nsplit >= 2);
                    try t.expect(!rowsFolds(g));
                }
            }
        }
    }

    // 2. Host geometry contract on M5 Ultra (g17d): unmeasured Flash-Next shapes keep the fallback heuristic splits.
    {
        const prof = device.withProfile(device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
        defer prof.end();
        for ([_]c_int{ 64, 96 }) |n| {
            for (tuned) |c| {
                for (1..@as(usize, @intCast(NAX_ROWS_MAX)) + 1) |rows| {
                    const g = rowsGeometry(c.in, c.out, @intCast(rows), 1, n, exact_wide);
                    try t.expect(g.nax);
                    try t.expectEqual(c.ultra_kph, g.kph);
                    try t.expectEqual(c.ultra_nsplit, g.nsplit);
                    try t.expectEqual(c.ultra_nsplit == 1, rowsFolds(g));
                }
            }
            for (shared_shapes) |sh| {
                const g = rowsGeometry(sh[0], sh[1], 1, 1, n, exact_wide);
                try t.expect(g.nax);
                try t.expectEqual(@as(c_int, 1), g.kph);
                try t.expect(g.nsplit >= 2);
            }
        }
    }

    // 3. SIMD-only profile: NAX stays off across all Flash-Next and shared-expert shapes.
    {
        const prof = device.withProfile(device.simdOnly());
        defer prof.end();
        for ([_]c_int{ 64, 96 }) |n| {
            for (tuned) |c| {
                for ([_]c_int{ 1, 8, NAX_ROWS_MAX }) |rows| {
                    const g = rowsGeometry(c.in, c.out, rows, 1, n, exact_wide);
                    try t.expect(!g.nax);
                }
            }
            for (shared_shapes) |sh| {
                const g = rowsGeometry(sh[0], sh[1], 1, 1, n, exact_wide);
                try t.expect(!g.nax);
            }
        }
    }

    // 4. GPU per-row byte identity across rows 1..16 (including chunk=256 and 32,768 B PART_F SRAM cap),
    //    K6/K4, bf16/f16, static + dyn_rows, and Cooler mlx.engine.stream() (ROW_CAP=16 metallib FC path).
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    defer kernels.setDecodeParams(.mul1);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // Unsegmented, segmented, and folded shapes on both Cooler's engine stream (precompiled sushi.metallib: full row
    // sweep across every shape) and MLX's stream (orthogonal sweep covering all 4 geometry classes, K6/bf16 & K4/f16,
    // static & dyn_rows, and every boundary row count 1..32 without redundant JIT specializations).
    const max_rows: usize = @intCast(NAX_ROWS_MAX);
    const bf16_max: usize = @intCast(ROWS_NAX_BF16_MAX);
    const full_rows = [_]usize{ 2, 4, 9, bf16_max, 17, max_rows };
    const full_dyn = [_]usize{ 1, 2, 9, bf16_max };
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    // Cooler (precompiled sushi.metallib): full 1..32 row sweep across all unsegmented, segmented, and folded shapes.
    {
        const prev_eng = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng;
        mlx.engine.enabled = true;
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();

        try checkFlashNextParity(t.allocator, es, 6144, 2560, 96, .bfloat16, null, 1, 0x9401, &full_rows, &full_dyn);
        try checkFlashNextParity(t.allocator, es, 6144, 2560, 64, .float16, null, 1, 0x9411, &full_rows, &.{});
        try checkFlashNextParity(t.allocator, es, 2560, 16384, 96, .bfloat16, .{ 10240, 16384, 16384 }, 2, 0x9402, &full_rows, &full_dyn);
        try checkFlashNextParity(t.allocator, es, 2560, 16384, 64, .float16, .{ 10240, 16384, 16384 }, 2, 0x9412, &full_rows, &.{});
        try checkFlashNextParity(t.allocator, es, 2560, 13312, 96, .bfloat16, .{ 12288, 12800, 13312 }, 3, 0x9403, &full_rows, &full_dyn);
        try checkFlashNextParity(t.allocator, es, 2560, 13312, 64, .float16, .{ 12288, 12800, 13312 }, 3, 0x9413, &full_rows, &.{});
        {
            nax_geom_force = .{ .kph = 2, .nsplit = 1 };
            defer nax_geom_force = null;
            try checkFlashNextParity(t.allocator, es, 2560, 256, 96, .bfloat16, null, 1, 0x9404, &full_rows, &full_dyn);
            try checkFlashNextParity(t.allocator, es, 2560, 256, 64, .float16, null, 1, 0x9414, &full_rows, &.{});
        }
    }

    // MLX JIT: orthogonal cover across all 3 geometry classes (unseg, segmented, folded), K6/bf16 & K4/f16,
    // and both static & dyn_rows (Cooler above covers all 8 shapes across 1..32 rows and full dyn_rows).
    {
        const prev_eng = mlx.engine.enabled;
        defer mlx.engine.enabled = prev_eng;
        mlx.engine.enabled = false;
        const ms = mlx.gpuStream();
        const scope = mlx.engine.enter(ms);
        defer scope.end();

        try checkFlashNextParity(t.allocator, ms, 6144, 2560, 96, .bfloat16, null, 1, 0x9401, &.{ bf16_max, max_rows }, &.{ 2, bf16_max });
        try checkFlashNextParity(t.allocator, ms, 2560, 13312, 64, .float16, .{ 12288, 12800, 13312 }, 3, 0x9413, &.{bf16_max}, &.{});
        {
            nax_geom_force = .{ .kph = 2, .nsplit = 1 };
            defer nax_geom_force = null;
            try checkFlashNextParity(t.allocator, ms, 2560, 256, 96, .bfloat16, null, 1, 0x9404, &.{bf16_max}, &.{9});
        }
    }
}

test "exl3 one-row Q-up: wide NAX uses the measured GPU and shard shapes" {
    const decode = kernels.activeDecode();
    defer kernels.setDecodeParams(decode);
    kernels.setDecodeParams(.{ .codebook = .alpha });
    const geom: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 5, .chunk = 256, .nax = true, .unr = 2 };
    const cases = [_]struct { arch: []const u8, out_dim: c_int, tgrp: c_int }{
        .{ .arch = "applegpu_g17d", .out_dim = 8192, .tgrp = 4 },
        .{ .arch = "applegpu_g17d", .out_dim = 16384, .tgrp = 8 },
        .{ .arch = "applegpu_g17s", .out_dim = 8192, .tgrp = 8 },
    };
    for (cases) |case| {
        const profile = device.withProfile(device.Profile.from(case.arch, .{ .major = 26, .minor = 2 }, false));
        defer profile.end();
        const l: RowsLaunch = .{ .in_dim = 1280, .out_dim = case.out_dim, .rows = 1, .groups = 1, .n = 80, .out_dt = .bfloat16 };
        try std.testing.expectEqual(case.tgrp, widenedNaxGeometry(mlx.engine.stream(), l, geom).tgrp);
    }
}

test "exl3 projectRows i8_row32: routes 17..32 rows through projectRowsI8 across groups, dtypes, and Row32Scope" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or !kernels.gemmNaxOn()) return error.SkipZigTest;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    kernels.setDecodeParams(dec);

    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;
    mlx.engine.enabled = true;
    const es = mlx.engine.stream();
    const eng = mlx.engine.enter(es);
    defer eng.end();

    const Shape = struct { in: usize, out: usize, groups: usize, n: u32, dt: mlx.mlx_dtype };
    const shapes = [_]Shape{
        .{ .in = 512, .out = 512, .groups = 1, .n = 96, .dt = .bfloat16 },
        .{ .in = 512, .out = 512, .groups = 1, .n = 96, .dt = .float32 },
        .{ .in = 256, .out = 512, .groups = 8, .n = 96, .dt = .bfloat16 },
    };
    const mode_i8: Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
    const mode_bf16: Mode = .{ .exact = true, .wide = true, .i8_row32 = false };

    beginRow32Scope();
    defer endRow32Scope();

    for (shapes, 0..) |sh, si| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const rig = try RowsRig.init(a, 0x3281 + si, sh.in, sh.out, sh.groups, sh.n);
        const rate: exl3.Rate = .{ .n = sh.n };
        const tr = try host_side.made(mlx.mlx_array_new_data(rig.tr.ptr, &[_]c_int{ @intCast(sh.groups), @intCast(sh.in / 16), @intCast(sh.out / 16), @intCast(rate.halfwords()) }, 4, .uint16));
        defer _ = mlx.mlx_array_free(tr);
        const suh = try host_side.made(mlx.mlx_array_new_data(rig.suh.ptr, &[_]c_int{ @intCast(sh.groups), @intCast(sh.in) }, 2, .float16));
        defer _ = mlx.mlx_array_free(suh);
        const svh = try host_side.made(mlx.mlx_array_new_data(rig.svh.ptr, &[_]c_int{ @intCast(sh.groups), @intCast(sh.out) }, 2, .float16));
        defer _ = mlx.mlx_array_free(svh);

        for ([_]usize{ 17, 24, 32 }) |rows| {
            const xs = try a.alloc(u16, sh.groups * rows * sh.in);
            const pool: usize = @intCast(NAX_ROWS_MAX);
            for (0..sh.groups) |g| @memcpy(xs[g * rows * sh.in ..][0 .. rows * sh.in], rig.xh[g * pool * sh.in ..][0 .. rows * sh.in]);
            const x16 = try host_side.made(mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ @intCast(sh.groups * rows), @intCast(sh.in) }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, x16, sh.dt, es));
            try mlx.check(mlx.mlx_array_eval(x));

            try t.expect(projectRowsI8Serves(x, tr, suh, svh, mode_i8));
            const y_i8 = try projectRows(es, x, tr, suh, svh, mode_i8);
            defer _ = mlx.mlx_array_free(y_i8);
            const y_bf = try projectRows(es, x, tr, suh, svh, mode_bf16);
            defer _ = mlx.mlx_array_free(y_bf);
            try t.expectEqual(sh.dt, mlx.mlx_array_dtype(y_i8));
            try t.expectEqual(sh.dt, mlx.mlx_array_dtype(y_bf));

            var y_i8_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_i8_f32);
            try mlx.check(mlx.mlx_astype(&y_i8_f32, y_i8, .float32, es));
            try mlx.check(mlx.mlx_array_eval(y_i8_f32));
            var y_bf_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_bf_f32);
            try mlx.check(mlx.mlx_astype(&y_bf_f32, y_bf, .float32, es));
            try mlx.check(mlx.mlx_array_eval(y_bf_f32));

            const n_elem = sh.groups * rows * sh.out;
            const a_ptr = mlx.mlx_array_data_float32(y_i8_f32).?;
            const b_ptr = mlx.mlx_array_data_float32(y_bf_f32).?;
            var err_sq: f64 = 0;
            var ref_sq: f64 = 0;
            for (0..n_elem) |i| {
                try t.expect(std.math.isFinite(a_ptr[i]));
                const d = @as(f64, a_ptr[i]) - @as(f64, b_ptr[i]);
                err_sq += d * d;
                ref_sq += @as(f64, b_ptr[i]) * @as(f64, b_ptr[i]);
            }
            const rel_rms = @sqrt(err_sq / @max(ref_sq, 1e-12));
            try t.expect(rel_rms < 0.03);
        }
    }

    // Vocab-head (`lm_head`) monotonicity: with `lm_head_nax = false, i8_row32 = true` when INT8 is unavailable
    // (`int8_prefill_force = false`), `rowsGeometry` stays SIMD (`g.nax == false`) at both 24 rows and 8-row chunks
    // so `projectRows` falls back cleanly to 3x8 SIMD chunking without `error.BadExl3Shape`.
    {
        const lm_mode: Mode = .{ .exact = true, .wide = true, .lm_head_nax = false, .i8_row32 = true };
        for ([_][2]c_int{ .{ 5120, 129280 }, .{ 3072, 120832 } }) |vh| {
            try t.expect(!rowsGeometry(vh[0], vh[1], 24, 1, 32, lm_mode).nax);
            try t.expect(!rowsGeometry(vh[0], vh[1], 8, 1, 32, lm_mode).nax);
        }
        const prev_i8 = kernels.int8_prefill_force;
        defer kernels.int8_prefill_force = prev_i8;
        kernels.int8_prefill_force = false;
        const in_d: c_int = 3072;
        const out_d: c_int = 120832;
        const rows_v: c_int = 24;
        var x_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_v);
        try mlx.check(mlx.mlx_zeros(&x_v, &[_]c_int{ rows_v, in_d }, 2, .bfloat16, es));
        var tr_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tr_v);
        try mlx.check(mlx.mlx_zeros(&tr_v, &[_]c_int{ 1, @divExact(in_d, 16), @divExact(out_d, 16), 32 }, 4, .uint16, es));
        var suh_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(suh_v);
        try mlx.check(mlx.mlx_zeros(&suh_v, &[_]c_int{ 1, in_d }, 2, .float16, es));
        var svh_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(svh_v);
        try mlx.check(mlx.mlx_zeros(&svh_v, &[_]c_int{ 1, out_d }, 2, .float16, es));
        try t.expect(!projectRowsI8Serves(x_v, tr_v, suh_v, svh_v, lm_mode));
        const y_v = try projectRows(es, x_v, tr_v, suh_v, svh_v, lm_mode);
        defer _ = mlx.mlx_array_free(y_v);
        try mlx.check(mlx.mlx_array_eval(y_v));
        try t.expectEqualSlices(c_int, &.{ rows_v, out_d }, mlx.getShape(y_v));
    }
}

test "exl3 project_rows: countedFits BF16 + SB1..SB3 eliminates rows_finish and matches launchRows bit-for-bit on NAX and SIMD" {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // 1. Predicate checks: admits BF16 .stored at rows=1..3, groups=1 and grouped banks; rejects grouped through launches,
    //    tgrp>4, pair1, rows>PROJECT_ROWS_MAX.
    const g_smat: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 5, .chunk = 512, .smat = true };
    const g_simd42: RowsGeom = .{ .tgrp = 4, .kph = 2, .nsplit = 4, .chunk = 512 };
    const l_bf: RowsLaunch = .{ .in_dim = 2560, .out_dim = 16384, .rows = 3, .groups = 1, .n = 80, .out_dt = .bfloat16, .thru = false };
    try t.expect(countedFits(es, l_bf, g_smat, .stored));
    try t.expect(!countedFits(es, l_bf, g_smat, .thru));
    const l_q4: RowsLaunch = .{ .in_dim = 4096, .out_dim = 2048, .rows = 3, .groups = 1, .n = 96, .out_dt = .bfloat16, .thru = false };
    try t.expect(countedFits(es, l_q4, g_simd42, .stored));
    var g_simd42_fold = g_simd42;
    g_simd42_fold.nsplit = 1;
    try t.expect(!countedFits(es, l_q4, g_simd42_fold, .stored));
    var bad_l = l_bf;
    bad_l.groups = 2;
    try t.expect(countedFits(es, bad_l, g_smat, .stored));
    bad_l.thru = true;
    bad_l.out_dt = .float32;
    try t.expect(!countedFits(es, bad_l, g_smat, .thru));
    bad_l = l_bf;
    bad_l.out_dt = .float16;
    try t.expect(!countedFits(es, bad_l, g_smat, .stored));
    bad_l = l_bf;
    bad_l.rows = PROJECT_ROWS_MAX + 1;
    try t.expect(!countedFits(es, bad_l, g_smat, .stored));
    var bad_g = g_smat;
    bad_g.tgrp = 8;
    try t.expect(!countedFits(es, l_bf, bad_g, .stored));
    kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
    try t.expect(!countedFits(es, l_bf, g_smat, .stored));
    kernels.setDecodeParams(dec);

    // 2. Bit-exact BF16 parity + dispatch drop across unsegmented and SB1..SB3 segmented shapes on both SIMD and NAX.
    const Case = struct { in: usize, out: usize, n: u32, segs: usize, bounds: [3]c_int };
    const cases = [_]Case{
        .{ .in = 640, .out = 2560, .n = 80, .segs = 1, .bounds = .{ 2560, 2560, 2560 } },
        .{ .in = 2560, .out = 16384, .n = 80, .segs = 2, .bounds = .{ 10240, 16384, 16384 } },
        .{ .in = 2560, .out = 13312, .n = 80, .segs = 3, .bounds = .{ 12288, 12800, 13312 } },
        .{ .in = 2048, .out = 9216, .n = 80, .segs = 3, .bounds = .{ 4096, 8192, 9216 } },
        .{ .in = 4096, .out = 2048, .n = 96, .segs = 1, .bounds = .{ 2048, 2048, 2048 } },
        .{ .in = 2048, .out = 640, .n = 96, .segs = 1, .bounds = .{ 640, 640, 640 } },
    };
    const arms: []const bool = if (kernels.gemmNaxOn()) &.{ false, true } else &.{false};
    for (arms) |want_nax| {
        const dev_scope = device.forceMatrix(want_nax);
        defer dev_scope.end();
        for (cases, 0..) |c, ci| {
            var arena = std.heap.ArenaAllocator.init(t.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var prng = std.Random.DefaultPrng.init(0xbc10 + ci + @as(u64, @intFromBool(want_nax)) * 100);
            const rnd = prng.random();
            const tr_h = try a.alloc(u16, (c.in / 16) * (c.out / 16) * c.n);
            rnd.bytes(std.mem.sliceAsBytes(tr_h));
            const su_h = try a.alloc(u16, c.segs * c.in);
            const sv_h = try a.alloc(u16, c.out);
            for ([2][]u16{ su_h, sv_h }) |v| for (v) |*e| {
                const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
                e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
            };
            const tr = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &.{ 1, @divExact(@as(c_int, @intCast(c.in)), 16), @divExact(@as(c_int, @intCast(c.out)), 16), @intCast(c.n) }, 4, .uint16));
            defer _ = mlx.mlx_array_free(tr);
            const suh = try host_side.made(mlx.mlx_array_new_data(su_h.ptr, &.{ @intCast(c.segs), @intCast(c.in) }, 2, .float16));
            defer _ = mlx.mlx_array_free(suh);
            const svh = try host_side.made(mlx.mlx_array_new_data(sv_h.ptr, &.{ 1, @intCast(c.out) }, 2, .float16));
            defer _ = mlx.mlx_array_free(svh);

            for ([_]c_int{ 1, 2, 3, 4 }) |rows| {
                const x_h = try a.alloc(u16, @as(usize, @intCast(rows)) * c.in);
                for (x_h) |*v| v.* = bf16FromF32(rnd.float(f32) * 2 - 1);
                const x = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &.{ rows, @intCast(c.in) }, 2, .bfloat16));
                defer _ = mlx.mlx_array_free(x);
                const g = rowsGeometry(@intCast(c.in), @intCast(c.out), rows, 1, @intCast(c.n), .{ .exact = true, .wide = true });
                const l: RowsLaunch = .{ .in_dim = @intCast(c.in), .out_dim = @intCast(c.out), .rows = rows, .groups = 1, .n = c.n, .out_dt = .bfloat16 };

                const b_arg: ?[3]c_int = if (c.segs > 1) c.bounds else null;
                const d0 = kernels.fusedDispatchCount();
                const ref = try launchRows(es, x, tr, suh, svh, l, g, try rowsKernel(g), b_arg, null);
                defer _ = mlx.mlx_array_free(ref);
                const d_ref = kernels.fusedDispatchCount() - d0;
                try t.expectEqual(@as(u32, 2), d_ref);

                const d1 = kernels.fusedDispatchCount();
                const got = if (c.segs > 1)
                    try projectRowsSegmented(es, x, tr, suh, svh, c.bounds, .{ .exact = true, .wide = true })
                else
                    try projectRows(es, x, tr, suh, svh, .{ .exact = true, .wide = true });
                defer _ = mlx.mlx_array_free(got);
                const d_got = kernels.fusedDispatchCount() - d1;
                if (rows <= COUNTED_ROWS_MAX) {
                    try t.expectEqual(@as(u32, 0), d_got);
                } else {
                    try t.expectEqual(@as(u32, 2), d_got);
                }

                const ev = mlx.mlx_vector_array_new_data(&.{ ref, got }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const n_elem = @as(usize, @intCast(rows)) * c.out;
                const r_ptr = mlx.mlx_array_data_bfloat16(ref) orelse return error.Unreadable;
                const g_ptr = mlx.mlx_array_data_bfloat16(got) orelse return error.Unreadable;
                try t.expectEqualSlices(u16, r_ptr[0..n_elem], g_ptr[0..n_elem]);
            }
        }
    }
}

test "exl3 project_rows: SIMD_SCALAR_TUNED 2048 trunk shapes hold folded single-dispatch, 1-vs-N bit identity, and F32 parity" {
    const t = std.testing;
    try mlx.requireGpu();
    const simd_scope = device.forceMatrix(false);
    defer simd_scope.end();

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // 1. 1-vs-N bit identity across rows 1..8 on all four Qwen4-MoE trunk shapes (including folded 2048->12288).
    const scalar_rows = [_]usize{ 2, 4, 8 };
    try checkFlashNextParity(t.allocator, es, 2048, 12288, 96, .bfloat16, .{ 4096, 8192, 12288 }, 3, 0xb401, &scalar_rows, &.{});
    try checkFlashNextParity(t.allocator, es, 4096, 2048, 96, .bfloat16, null, 1, 0xb402, &scalar_rows, &.{});
    try checkFlashNextParity(t.allocator, es, 2048, 9216, 96, .bfloat16, .{ 4096, 8192, 9216 }, 3, 0xb403, &scalar_rows, &.{});
    try checkFlashNextParity(t.allocator, es, 2048, 640, 96, .bfloat16, null, 1, 0xb404, &scalar_rows, &.{});

    // 2. Folded 2048->12288 single-dispatch + F32 parity vs ROWS_SMAT reference across segmented SB1..SB3.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xb410);
    const rnd = prng.random();
    const in_d: usize = 2048;
    const out_d: usize = 12288;
    const n: u32 = 96;
    const bounds = [3]c_int{ 4096, 8192, 12288 };
    const tr_h = try a.alloc(u16, (in_d / 16) * (out_d / 16) * n);
    rnd.bytes(std.mem.sliceAsBytes(tr_h));
    const su_h = try a.alloc(u16, 3 * in_d);
    const sv_h = try a.alloc(u16, out_d);
    for ([2][]u16{ su_h, sv_h }) |v| for (v) |*e| {
        const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
        e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    };
    const tr = try host_side.made(mlx.mlx_array_new_data(tr_h.ptr, &.{ 1, in_d / 16, out_d / 16, n }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr);
    const suh = try host_side.made(mlx.mlx_array_new_data(su_h.ptr, &.{ 3, in_d }, 2, .float16));
    defer _ = mlx.mlx_array_free(suh);
    const svh = try host_side.made(mlx.mlx_array_new_data(sv_h.ptr, &.{ 1, out_d }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh);

    const x_h = try a.alloc(f32, 2 * in_d);
    for (x_h) |*v| v.* = rnd.float(f32) * 2 - 1;
    const xf = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &.{ 2, in_d }, 2, .float32));
    defer _ = mlx.mlx_array_free(xf);
    var xb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xb);
    try mlx.check(mlx.mlx_astype(&xb, xf, .bfloat16, es));

    const g_fold = rowsGeometry(in_d, out_d, 2, 1, n, .{ .exact = true, .wide = true });
    try t.expect(!g_fold.nax and !g_fold.smat and g_fold.tgrp == 4 and g_fold.kph == 2 and g_fold.nsplit == 1 and rowsFolds(g_fold));
    const d0 = kernels.fusedDispatchCount();
    const y_fold = try projectRowsSegmented(es, xb, tr, suh, svh, bounds, .{ .exact = true, .wide = true });
    defer _ = mlx.mlx_array_free(y_fold);
    try t.expectEqual(@as(u32, 1), kernels.fusedDispatchCount() - d0);

    smat_force = true;
    defer smat_force = null;
    const y_ref = try projectRowsSegmented(es, xb, tr, suh, svh, bounds, .{ .exact = true, .wide = true });
    defer _ = mlx.mlx_array_free(y_ref);

    var y_fold_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_fold_f);
    var y_ref_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_ref_f);
    try mlx.check(mlx.mlx_astype(&y_fold_f, y_fold, .float32, es));
    try mlx.check(mlx.mlx_astype(&y_ref_f, y_ref, .float32, es));
    const ev = mlx.mlx_vector_array_new_data(&.{ y_fold_f, y_ref_f }, 2);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    const got_f = (mlx.mlx_array_data_float32(y_fold_f) orelse return error.Unreadable)[0 .. 2 * out_d];
    const ref_f = (mlx.mlx_array_data_float32(y_ref_f) orelse return error.Unreadable)[0 .. 2 * out_d];
    var sum_sq_err: f64 = 0;
    var sum_sq_ref: f64 = 0;
    for (ref_f, got_f) |rf, gf| {
        try t.expect(std.math.isFinite(gf));
        const d: f64 = @as(f64, gf) - @as(f64, rf);
        sum_sq_err += d * d;
        sum_sq_ref += @as(f64, rf) * @as(f64, rf);
    }
    const rel_rmse = std.math.sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
    try t.expect(rel_rmse < 1e-2);
}

test "exl3 project_rows: ROWS_SMAT rows=1..16 holds <1e-2 F32 parity and 1-vs-N bit identity across 2560/2048 trunk shapes and N=80" {
    const t = std.testing;
    try mlx.requireGpu();
    const simd_scope = device.forceMatrix(false);
    defer simd_scope.end();

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // 1. 1-vs-N bit identity across rows 1..16 (static + dyn_rows) on 2560/2048 trunk shapes at N=80 (k=5) and N=96 (k=6):
    //    default policy keeps 1..8 on scalar SIMD and auto-engages ROWS_SMAT at 9..16 (and 1..16 on shared-expert shapes);
    //    `smat_force = true` exercises ROWS_SMAT across the entire 1..16 range.
    const smat_rows = [_]usize{ 2, 4, 8, 9, 16 };
    const smat_dyn = [_]usize{ 1, 4, 8, 9, 16 };
    // Auto-engaged shared-expert shape (`640 -> 2560`) holds 1-vs-16 bit identity without `smat_force`.
    try t.expect(rowsGeometry(640, 2560, 1, 1, 80, .{ .exact = true, .wide = true }).smat);
    try t.expect(!rowsGeometry(2560, 16384, 8, 1, 80, .{ .exact = true, .wide = true }).smat);
    try t.expect(rowsGeometry(2560, 16384, 9, 1, 80, .{ .exact = true, .wide = true }).smat);
    try checkFlashNextParity(t.allocator, es, 640, 2560, 80, .bfloat16, null, 1, 0xa300, &smat_rows, &smat_dyn);
    {
        smat_force = true;
        defer smat_force = null;
        try checkFlashNextParity(t.allocator, es, 2560, 16384, 80, .bfloat16, .{ 10240, 16384, 16384 }, 2, 0xa301, &smat_rows, &smat_dyn);
        try checkFlashNextParity(t.allocator, es, 6144, 2560, 80, .bfloat16, null, 1, 0xa302, &smat_rows, &smat_dyn);
        try checkFlashNextParity(t.allocator, es, 2560, 13312, 80, .bfloat16, .{ 12288, 12800, 13312 }, 3, 0xa303, &smat_rows, &.{});
        try checkFlashNextParity(t.allocator, es, 2048, 9216, 80, .bfloat16, .{ 4096, 8192, 9216 }, 3, 0xa304, &smat_rows, &smat_dyn);
        try checkFlashNextParity(t.allocator, es, 4096, 2048, 80, .bfloat16, null, 1, 0xa305, &smat_rows, &.{});
        try checkFlashNextParity(t.allocator, es, 2048, 12288, 96, .bfloat16, null, 1, 0xa306, &smat_rows, &.{});
        nax_geom_force = .{ .kph = 1, .nsplit = 1 };
        defer nax_geom_force = null;
        try checkFlashNextParity(t.allocator, es, 2560, 256, 80, .bfloat16, null, 1, 0xa307, &smat_rows, &smat_dyn);
    }

    // 2. F32 numerical parity (<1e-2 max abs diff vs scalar SIMD F32 reference) across rates N in {32, 48, 64, 80, 96} and rows 1..16.
    const exact_wide: Mode = .{ .exact = true, .wide = true };
    for ([_]u32{ 32, 48, 64, 80, 96 }, 0..) |n, ni| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const in_d: usize = 512;
        const out_d: usize = 512;
        const rig = try RowsRig.init(a, 0xa400 + ni, in_d, out_d, 1, n);
        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();

        for ([_]usize{ 1, 4, 8, 9, 16 }) |rows| {
            const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ @intCast(rows), @intCast(in_d) }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16);
            var xf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf);
            try mlx.check(mlx.mlx_astype(&xf, x16, .float32, es));

            smat_force = if (rows > PROJECT_ROWS_MAX) null else true;
            const y_smat = try projectRows(es, xf, up.tr, up.suh, up.svh, exact_wide);
            defer _ = mlx.mlx_array_free(y_smat);

            smat_force = false;
            defer smat_force = null;
            const y_ref = try projectRows(es, xf, up.tr, up.suh, up.svh, exact_wide);
            defer _ = mlx.mlx_array_free(y_ref);

            const ev = mlx.mlx_vector_array_new_data(&.{ y_smat, y_ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const n_elem = rows * out_d;
            const got_f = (mlx.mlx_array_data_float32(y_smat) orelse return error.Unreadable)[0..n_elem];
            const ref_f = (mlx.mlx_array_data_float32(y_ref) orelse return error.Unreadable)[0..n_elem];
            var max_diff: f32 = 0;
            for (ref_f, got_f) |rf, gf| {
                try t.expect(std.math.isFinite(gf));
                const d = @abs(rf - gf);
                if (d > max_diff) max_diff = d;
            }
            try t.expect(max_diff < 1e-2);
        }
    }
}

test "exl3 project_rows: off-NAX SMAT thru/pend/counted, rows 5..8 counted, dyn_rows f32/pair1, and pair1 NAX_TUNED metallib contract" {
    const t = std.testing;
    try mlx.requireGpu();

    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Shared-expert shape 640 -> 2560 where off-NAX policy.rowsGeometry auto-enables g.smat = true for rows 1..16.
    const rig = try RowsRig.init(a, 0x9901, 640, 2560, 1, 80);
    const up = try RowsRig.Uploaded.init(rig);
    defer up.deinit();

    // 1. Off-NAX auto-SMAT: thru & pend across rows 1..16 (ROW_CAP=16 parity), plus counted predicate tightening.
    {
        const simd_scope = device.forceMatrix(false);
        defer simd_scope.end();

        const g1 = rowsGeometry(640, 2560, 1, 1, 80, .{ .exact = true, .wide = true });
        try t.expect(g1.smat and !g1.nax);

        // 1A: SMAT thru_bf16 across rows 1, 4, 8, 9, 16 matches cast_f32(projectRows(cast_bf16(xf))) bit-for-bit on ALL rows.
        for ([_]c_int{ 1, 4, 8, 9, 16 }) |rows| {
            const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ rows, 640 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16);
            var xf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf);
            try mlx.check(mlx.mlx_astype(&xf, x16, .float32, es));
            var xbf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf);
            try mlx.check(mlx.mlx_astype(&xbf, xf, .bfloat16, es));

            const y_smat = try projectRows(es, xf, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true, .thru_bf16 = true });
            defer _ = mlx.mlx_array_free(y_smat);
            const y_bf = try projectRows(es, xbf, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y_bf);
            var y_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_ref);
            try mlx.check(mlx.mlx_astype(&y_ref, y_bf, .float32, es));

            const ev = mlx.mlx_vector_array_new_data(&.{ y_smat, y_ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const n_elem: usize = @intCast(rows * 2560);
            const got = (mlx.mlx_array_data_float32(y_smat) orelse return error.Unreadable)[0..n_elem];
            const ref = (mlx.mlx_array_data_float32(y_ref) orelse return error.Unreadable)[0..n_elem];
            var any_nz = false;
            for (got) |v| {
                try t.expect(std.math.isFinite(v));
                if (v != 0) any_nz = true;
            }
            try t.expect(any_nz);
            try t.expectEqualSlices(f32, ref, got);
        }

        // 1B/1C/1D: SMAT countedFits rejects .thru, .stored (thru=true), .normed, and pairFits.
        {
            const l_thru: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = 1, .groups = 1, .n = 80, .out_dt = .float32, .thru = true };
            try t.expect(!countedFits(es, l_thru, g1, .thru));
            try t.expect(!countedFits(es, l_thru, g1, .stored));
            try t.expect(!pairFits(es, l_thru, g1));

            var nw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nw);
            try mlx.check(mlx.mlx_ones(&nw, &.{2560}, 1, .bfloat16, es));
            var eps_v = [_]f32{1e-6};
            const eps = try host_side.made(mlx.mlx_array_new_data(&eps_v, &.{1}, 1, .float32));
            defer _ = mlx.mlx_array_free(eps);
            const norm: Norm = .{ .w = nw, .eps = eps, .cols = 2560 };
            try t.expect(!countedFits(es, l_thru, g1, .{ .normed = norm }));

            // Direct BF16 .stored and .f32_out still fit at rows=1..4 on SMAT and match launchRows bit-for-bit.
            for ([_]c_int{ 1, 4 }) |rows| {
                const gr = rowsGeometry(640, 2560, rows, 1, 80, .{ .exact = true, .wide = true });
                try t.expect(gr.smat and !gr.nax);
                const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ rows, 640 }, 2, .float16));
                defer _ = mlx.mlx_array_free(x16);
                var xbf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(xbf);
                try mlx.check(mlx.mlx_astype(&xbf, x16, .bfloat16, es));

                const l_st: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = rows, .groups = 1, .n = 80, .out_dt = .bfloat16 };
                try t.expect(countedFits(es, l_st, gr, .stored));
                const y_st = (try launchRowsCounted(es, xbf, up.tr, up.suh, up.svh, l_st, gr, .stored)).?;
                defer _ = mlx.mlx_array_free(y_st);
                const r_st = try launchRows(es, xbf, up.tr, up.suh, up.svh, l_st, gr, try rowsKernel(gr), null, null);
                defer _ = mlx.mlx_array_free(r_st);

                const l_f32: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = rows, .groups = 1, .n = 80, .in_dt = .bfloat16, .out_dt = .float32 };
                try t.expect(countedFits(es, l_f32, gr, .f32_out));
                const y_f32 = (try launchRowsCounted(es, xbf, up.tr, up.suh, up.svh, l_f32, gr, .f32_out)).?;
                defer _ = mlx.mlx_array_free(y_f32);
                const r_f32 = try launchRows(es, xbf, up.tr, up.suh, up.svh, l_f32, gr, try rowsKernel(gr), null, null);
                defer _ = mlx.mlx_array_free(r_f32);

                const ev = mlx.mlx_vector_array_new_data(&.{ y_st, r_st, y_f32, r_f32 }, 4);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const n_elem: usize = @intCast(rows * 2560);
                try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(r_st) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_bfloat16(y_st) orelse return error.Unreadable)[0..n_elem]);
                try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(r_f32) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_float32(y_f32) orelse return error.Unreadable)[0..n_elem]);
            }
        }

        // 1E: SMAT pending (`launchRowsFrom`) across rows 1, 4, 8, 9, 16 matches finish + launchRows bit-for-bit.
        {
            const rig_b = try RowsRig.init(a, 0x9902, 2560, 1280, 1, 80);
            const up_b = try RowsRig.Uploaded.init(rig_b);
            defer up_b.deinit();
            for ([_]c_int{ 1, 4, 8, 9, 16 }) |rows| {
                const ga = rowsGeometry(640, 2560, rows, 1, 80, .{ .exact = true, .wide = true });
                const gb = rowsGeometry(2560, 1280, rows, 1, 80, .{ .exact = true, .wide = true });
                try t.expect(ga.smat and gb.smat and !gb.nax);

                const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ rows, 640 }, 2, .float16));
                defer _ = mlx.mlx_array_free(x16);
                var xbf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(xbf);
                try mlx.check(mlx.mlx_astype(&xbf, x16, .bfloat16, es));

                const la: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = rows, .groups = 1, .n = 80, .out_dt = .bfloat16 };
                const lb: RowsLaunch = .{ .in_dim = 2560, .out_dim = 1280, .rows = rows, .groups = 1, .n = 80, .out_dt = .bfloat16 };
                const part = try launchRowsParts(es, xbf, up.tr, up.suh, up.svh, la, ga);
                defer _ = mlx.mlx_array_free(part);

                const pend: Pending = .{ .xsplit = ga.nsplit, .xodim = 2560, .xdt = .bfloat16 };
                const got = try launchRowsFrom(es, part, up.svh, pend, up_b.tr, up_b.suh, up_b.svh, lb, gb, null);
                defer _ = mlx.mlx_array_free(got);

                const mid = try launchRows(es, xbf, up.tr, up.suh, up.svh, la, ga, try rowsKernel(ga), null, null);
                defer _ = mlx.mlx_array_free(mid);
                const ref = try launchRows(es, mid, up_b.tr, up_b.suh, up_b.svh, lb, gb, try rowsKernel(gb), null, null);
                defer _ = mlx.mlx_array_free(ref);

                const ev = mlx.mlx_vector_array_new_data(&.{ got, ref }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const n_elem: usize = @intCast(rows * 1280);
                try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(ref) orelse return error.Unreadable)[0..n_elem], (mlx.mlx_array_data_bfloat16(got) orelse return error.Unreadable)[0..n_elem]);
            }
        }
    }

    // 2. Direct BF16 countedFits rejects rows = 5..8 on all 3 arms (NAX, SIMD-scalar, SIMD-smat) and NAX unr=1.
    for ([_]struct { nax: bool, smat: ?bool }{
        .{ .nax = true, .smat = null },
        .{ .nax = false, .smat = false },
        .{ .nax = false, .smat = true },
    }) |arm| {
        if (arm.nax and !kernels.gemmNaxOn()) continue;
        const ds = device.forceMatrix(arm.nax);
        defer ds.end();
        smat_force = arm.smat;
        defer smat_force = null;

        for ([_]c_int{ 5, 8 }) |rows| {
            const gr = rowsGeometry(640, 2560, rows, 1, 80, .{ .exact = true, .wide = true });
            const l_st: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = rows, .groups = 1, .n = 80, .out_dt = .bfloat16 };
            const l_f32: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = rows, .groups = 1, .n = 80, .in_dt = .bfloat16, .out_dt = .float32 };
            try t.expect(!countedFits(es, l_st, gr, .stored));
            try t.expect(!countedFits(es, l_f32, gr, .f32_out));
        }
        if (arm.nax) {
            var g1 = rowsGeometry(640, 2560, 1, 1, 80, .{ .exact = true, .wide = true });
            g1.unr = 1;
            const l_st: RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = 1, .groups = 1, .n = 80, .out_dt = .bfloat16 };
            try t.expect(!countedFits(es, l_st, g1, .stored));
        }
    }

    // 3. dyn_rows=true cleanly falls back for F32 input, folded BF16->F32, and .pair1 on both NAX and SMAT.
    {
        const rig_fold = try RowsRig.init(a, 0x9903, 128, 128, 1, 64);
        const up_fold = try RowsRig.Uploaded.init(rig_fold);
        defer up_fold.deinit();

        for ([_]bool{ true, false }) |want_nax| {
            if (want_nax and !kernels.gemmNaxOn()) continue;
            const ds = device.forceMatrix(want_nax);
            defer ds.end();
            smat_force = if (want_nax) null else true;
            defer smat_force = null;

            const x16 = try host_side.made(mlx.mlx_array_new_data(rig.xh.ptr, &.{ 2, 640 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16);
            var xf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf);
            try mlx.check(mlx.mlx_astype(&xf, x16, .float32, es));

            dyn_rows = false;
            const ref_f32 = try projectRows(es, xf, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(ref_f32);
            dyn_rows = true;
            defer dyn_rows = false;
            const got_f32 = try projectRows(es, xf, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(got_f32);

            // Folded (nsplit=1) BF16->F32 under dyn_rows=true.
            const x16_f = try host_side.made(mlx.mlx_array_new_data(rig_fold.xh.ptr, &.{ 2, 128 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16_f);
            var xbf_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf_f);
            try mlx.check(mlx.mlx_astype(&xbf_f, x16_f, .bfloat16, es));
            dyn_rows = false;
            const ref_fold = try projectRows(es, xbf_f, up_fold.tr, up_fold.suh, up_fold.svh, .{ .exact = true, .wide = true, .out_f32 = true });
            defer _ = mlx.mlx_array_free(ref_fold);
            dyn_rows = true;
            const got_fold = try projectRows(es, xbf_f, up_fold.tr, up_fold.suh, up_fold.svh, .{ .exact = true, .wide = true, .out_f32 = true });
            defer _ = mlx.mlx_array_free(got_fold);

            // .pair1 BF16 under dyn_rows=true.
            kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
            defer kernels.setDecodeParams(dec);
            dyn_rows = false;
            const ref_p1 = try projectRows(es, xbf_f, up_fold.tr, up_fold.suh, up_fold.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(ref_p1);
            dyn_rows = true;
            const got_p1 = try projectRows(es, xbf_f, up_fold.tr, up_fold.suh, up_fold.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(got_p1);

            const ev = mlx.mlx_vector_array_new_data(&.{ ref_f32, got_f32, ref_fold, got_fold, ref_p1, got_p1 }, 6);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(ref_f32) orelse return error.Unreadable)[0 .. 2 * 2560], (mlx.mlx_array_data_float32(got_f32) orelse return error.Unreadable)[0 .. 2 * 2560]);
            try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(ref_fold) orelse return error.Unreadable)[0 .. 2 * 128], (mlx.mlx_array_data_float32(got_fold) orelse return error.Unreadable)[0 .. 2 * 128]);
            try t.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(ref_p1) orelse return error.Unreadable)[0 .. 2 * 128], (mlx.mlx_array_data_bfloat16(got_p1) orelse return error.Unreadable)[0 .. 2 * 128]);
        }
    }

    // 4. .pair1 NAX_TUNED (kph=4, ROW_CAP=8 and ROW_CAP=16) parity vs off-NAX SIMD + row-0 bit identity.
    if (kernels.gemmNaxOn()) {
        const rig_p1 = try RowsRig.init(a, 0x9904, 5120, 1792, 1, 64);
        const up_p1 = try RowsRig.Uploaded.init(rig_p1);
        defer up_p1.deinit();
        kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
        defer kernels.setDecodeParams(dec);

        var row0_ref: [1792]u16 = undefined;
        for ([_]c_int{ 1, 2, 9 }) |rows| {
            const gp1 = rowsGeometry(5120, 1792, rows, 1, 64, .{ .exact = true, .wide = true });
            try t.expect(gp1.nax and gp1.kph == 4 and gp1.nsplit == 5);
            const x16 = try host_side.made(mlx.mlx_array_new_data(rig_p1.xh.ptr, &.{ rows, 5120 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16);
            var xbf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf);
            try mlx.check(mlx.mlx_astype(&xbf, x16, .bfloat16, es));
            const y = try projectRows(es, xbf, up_p1.tr, up_p1.suh, up_p1.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y);
            var y_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_f);
            try mlx.check(mlx.mlx_astype(&y_f, y, .float32, es));

            const simd_y_f = blk: {
                const simd_s = device.forceMatrix(false);
                defer simd_s.end();
                const sy = try projectRows(es, xbf, up_p1.tr, up_p1.suh, up_p1.svh, .{ .exact = true, .wide = true });
                defer _ = mlx.mlx_array_free(sy);
                var sy_f = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sy_f);
                try mlx.check(mlx.mlx_astype(&sy_f, sy, .float32, es));
                break :blk sy_f;
            };
            defer _ = mlx.mlx_array_free(simd_y_f);

            const ev = mlx.mlx_vector_array_new_data(&.{ y, y_f, simd_y_f }, 3);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const n_elem: usize = @intCast(rows * 1792);
            const got_u16 = (mlx.mlx_array_data_bfloat16(y) orelse return error.Unreadable)[0..n_elem];
            const got_f = (mlx.mlx_array_data_float32(y_f) orelse return error.Unreadable)[0..n_elem];
            const ref_f = (mlx.mlx_array_data_float32(simd_y_f) orelse return error.Unreadable)[0..n_elem];
            var max_diff: f32 = 0;
            var max_abs: f32 = 0;
            for (got_f, ref_f) |g, r| {
                try t.expect(std.math.isFinite(g));
                max_abs = @max(max_abs, @abs(g));
                max_diff = @max(max_diff, @abs(g - r));
            }
            try t.expect(max_abs > 1e-2);
            try t.expect(max_diff < 2e-2 * @max(@as(f32, 1.0), max_abs));
            if (rows == 1) @memcpy(&row0_ref, got_u16[0..1792]) else try t.expectEqualSlices(u16, &row0_ref, got_u16[0..1792]);
        }
    }

    // 4B: .pair1 k-split (256->256) and folded (128->128) BF16->F32 and F32->F32 cross-arm parity (NAX & SMAT vs SIMD-scalar).
    {
        const rig_ks = try RowsRig.init(a, 0x9905, 256, 256, 1, 64);
        const up_ks = try RowsRig.Uploaded.init(rig_ks);
        defer up_ks.deinit();
        const rig_fl = try RowsRig.init(a, 0x9906, 128, 128, 1, 64);
        const up_fl = try RowsRig.Uploaded.init(rig_fl);
        defer up_fl.deinit();
        kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
        defer kernels.setDecodeParams(dec);

        var ref_ks_bf: [2 * 256]f32 = undefined;
        var ref_ks_f32: [2 * 256]f32 = undefined;
        var ref_fl_bf: [2 * 128]f32 = undefined;
        var ref_fl_f32: [2 * 128]f32 = undefined;

        for ([_]struct { nax: bool, smat: ?bool, is_ref: bool }{
            .{ .nax = false, .smat = false, .is_ref = true },
            .{ .nax = false, .smat = true, .is_ref = false },
            .{ .nax = true, .smat = null, .is_ref = false },
        }) |arm| {
            if (arm.nax and !kernels.gemmNaxOn()) continue;
            const ds = device.forceMatrix(arm.nax);
            defer ds.end();
            smat_force = arm.smat;
            defer smat_force = null;

            const x16_ks = try host_side.made(mlx.mlx_array_new_data(rig_ks.xh.ptr, &.{ 2, 256 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16_ks);
            var xbf_ks = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf_ks);
            try mlx.check(mlx.mlx_astype(&xbf_ks, x16_ks, .bfloat16, es));
            var xf_ks = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf_ks);
            try mlx.check(mlx.mlx_astype(&xf_ks, x16_ks, .float32, es));

            const y_ks_bf = try projectRows(es, xbf_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true, .out_f32 = true });
            defer _ = mlx.mlx_array_free(y_ks_bf);
            const y_ks_f32 = try projectRows(es, xf_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y_ks_f32);

            const x16_fl = try host_side.made(mlx.mlx_array_new_data(rig_fl.xh.ptr, &.{ 2, 128 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16_fl);
            var xbf_fl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf_fl);
            try mlx.check(mlx.mlx_astype(&xbf_fl, x16_fl, .bfloat16, es));
            var xf_fl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf_fl);
            try mlx.check(mlx.mlx_astype(&xf_fl, x16_fl, .float32, es));

            const y_fl_bf = try projectRows(es, xbf_fl, up_fl.tr, up_fl.suh, up_fl.svh, .{ .exact = true, .wide = true, .out_f32 = true });
            defer _ = mlx.mlx_array_free(y_fl_bf);
            const y_fl_f32 = try projectRows(es, xf_fl, up_fl.tr, up_fl.suh, up_fl.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y_fl_f32);

            // 4C: .pair1 thru_bf16=true cleanly falls back to cast_f32(projectRows(cast_bf16(x))) bit-for-bit.
            const y_thru = try projectRows(es, xf_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true, .thru_bf16 = true });
            defer _ = mlx.mlx_array_free(y_thru);
            const y_thru_bf = try projectRows(es, xbf_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y_thru_bf);
            var y_thru_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_thru_ref);
            try mlx.check(mlx.mlx_astype(&y_thru_ref, y_thru_bf, .float32, es));

            const ev = mlx.mlx_vector_array_new_data(&.{ y_ks_bf, y_ks_f32, y_fl_bf, y_fl_f32, y_thru, y_thru_ref }, 6);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));

            const g_ks_bf = (mlx.mlx_array_data_float32(y_ks_bf) orelse return error.Unreadable)[0 .. 2 * 256];
            const g_ks_f32 = (mlx.mlx_array_data_float32(y_ks_f32) orelse return error.Unreadable)[0 .. 2 * 256];
            const g_fl_bf = (mlx.mlx_array_data_float32(y_fl_bf) orelse return error.Unreadable)[0 .. 2 * 128];
            const g_fl_f32 = (mlx.mlx_array_data_float32(y_fl_f32) orelse return error.Unreadable)[0 .. 2 * 128];
            const g_thru = (mlx.mlx_array_data_float32(y_thru) orelse return error.Unreadable)[0 .. 2 * 256];
            const r_thru = (mlx.mlx_array_data_float32(y_thru_ref) orelse return error.Unreadable)[0 .. 2 * 256];
            try t.expectEqualSlices(f32, r_thru, g_thru);

            if (arm.is_ref) {
                @memcpy(&ref_ks_bf, g_ks_bf);
                @memcpy(&ref_ks_f32, g_ks_f32);
                @memcpy(&ref_fl_bf, g_fl_bf);
                @memcpy(&ref_fl_f32, g_fl_f32);
                var max_abs: f32 = 0;
                for (g_ks_bf) |v| max_abs = @max(max_abs, @abs(v));
                try t.expect(max_abs > 1e-2);
            } else {
                for ([_]struct { got: []const f32, ref: []const f32 }{
                    .{ .got = g_ks_bf, .ref = &ref_ks_bf },
                    .{ .got = g_ks_f32, .ref = &ref_ks_f32 },
                    .{ .got = g_fl_bf, .ref = &ref_fl_bf },
                    .{ .got = g_fl_f32, .ref = &ref_fl_f32 },
                }) |pair| {
                    var max_diff: f32 = 0;
                    var max_abs: f32 = 0;
                    for (pair.got, pair.ref) |gv, rv| {
                        try t.expect(std.math.isFinite(gv));
                        max_abs = @max(max_abs, @abs(rv));
                        max_diff = @max(max_diff, @abs(gv - rv));
                    }
                    try t.expect(max_abs > 1e-2);
                    try t.expect(max_diff < 2e-2 * @max(@as(f32, 1.0), max_abs));
                }
            }
        }

        // 4C-f16: float16 input with thru_bf16=true on spec1 also cleanly falls back bit-identically.
        kernels.setDecodeParams(dec);
        {
            const x16_ks = try host_side.made(mlx.mlx_array_new_data(rig_ks.xh.ptr, &.{ 2, 256 }, 2, .float16));
            defer _ = mlx.mlx_array_free(x16_ks);
            var xbf_ks = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf_ks);
            try mlx.check(mlx.mlx_astype(&xbf_ks, x16_ks, .bfloat16, es));
            const y_got = try projectRows(es, x16_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true, .thru_bf16 = true });
            defer _ = mlx.mlx_array_free(y_got);
            const y_bf = try projectRows(es, xbf_ks, up_ks.tr, up_ks.suh, up_ks.svh, .{ .exact = true, .wide = true });
            defer _ = mlx.mlx_array_free(y_bf);
            var y_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_ref);
            try mlx.check(mlx.mlx_astype(&y_ref, y_bf, .float32, es));
            const ev = mlx.mlx_vector_array_new_data(&.{ y_got, y_ref }, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            try t.expectEqualSlices(f32, (mlx.mlx_array_data_float32(y_ref) orelse return error.Unreadable)[0 .. 2 * 256], (mlx.mlx_array_data_float32(y_got) orelse return error.Unreadable)[0 .. 2 * 256]);
        }

        // 4D: Folded NAX tail-RoPE on .pair1 (`sushi_exl3_rows_nax_rope_pair1`, KPH=1 & KPH=4, ROW_CAP=8 & 16, bf16 & f32).
        if (kernels.gemmNaxOn()) {
            kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
            defer kernels.setDecodeParams(dec);
            var freqs_h: [32]f32 = undefined;
            for (&freqs_h, 0..) |*f, i| f.* = 0.01 * @as(f32, @floatFromInt(i + 1));
            const freqs = try host_side.made(mlx.mlx_array_new_data(&freqs_h, &.{32}, 1, .float32));
            defer _ = mlx.mlx_array_free(freqs);

            for ([_]c_int{ 1, 4 }) |kph| {
                nax_geom_force = .{ .kph = kph, .nsplit = 1 };
                defer nax_geom_force = null;
                for ([_]c_int{ 2, 9 }) |rows| {
                    var pos_h: [9]i32 = undefined;
                    for (pos_h[0..@intCast(rows)], 0..) |*p, i| p.* = @intCast(i + 3);
                    const pos = try host_side.made(mlx.mlx_array_new_data(&pos_h, &.{rows}, 1, .int32));
                    defer _ = mlx.mlx_array_free(pos);
                    const rp: Rope = .{ .freqs = freqs, .pos = pos, .hd = 128, .rd = 64 };
                    const g_rp = rowsGeometry(128, 128, rows, 1, 64, .{ .exact = true, .wide = true });
                    try t.expect(g_rp.nax and rowsFolds(g_rp) and g_rp.kph == kph and g_rp.unr == 2);

                    const x16_rp = try host_side.made(mlx.mlx_array_new_data(rig_fl.xh.ptr, &.{ rows, 128 }, 2, .float16));
                    defer _ = mlx.mlx_array_free(x16_rp);

                    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
                        var x_rp = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(x_rp);
                        try mlx.check(mlx.mlx_astype(&x_rp, x16_rp, dt, es));
                        const l_rp: RowsLaunch = .{ .in_dim = 128, .out_dim = 128, .rows = rows, .groups = 1, .n = 64, .out_dt = dt };
                        try t.expect(ropeFits(l_rp, g_rp, rp));

                        const got_rp = try launchRowsRope(es, x_rp, up_fl.tr, up_fl.suh, up_fl.svh, l_rp, g_rp, rp);
                        defer _ = mlx.mlx_array_free(got_rp);
                        const base_rp = try launchRows(es, x_rp, up_fl.tr, up_fl.suh, up_fl.svh, l_rp, g_rp, try rowsKernel(g_rp), null, null);
                        defer _ = mlx.mlx_array_free(base_rp);

                        var got_f = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(got_f);
                        var base_f = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(base_f);
                        try mlx.check(mlx.mlx_astype(&got_f, got_rp, .float32, es));
                        try mlx.check(mlx.mlx_astype(&base_f, base_rp, .float32, es));

                        const ev = mlx.mlx_vector_array_new_data(&.{ got_f, base_f }, 2);
                        defer _ = mlx.mlx_vector_array_free(ev);
                        try mlx.check(mlx.mlx_eval(ev));
                        const n_elem: usize = @intCast(rows * 128);
                        const gf = (mlx.mlx_array_data_float32(got_f) orelse return error.Unreadable)[0..n_elem];
                        const bf = (mlx.mlx_array_data_float32(base_f) orelse return error.Unreadable)[0..n_elem];

                        var max_diff: f32 = 0;
                        var max_abs: f32 = 0;
                        for (0..@intCast(rows)) |r| {
                            const pf: f32 = @floatFromInt(pos_h[r]);
                            const row_off = r * 128;
                            // Unrotated head [0..64) matches base exactly.
                            for (0..64) |c| {
                                max_abs = @max(max_abs, @abs(bf[row_off + c]));
                                max_diff = @max(max_diff, @abs(gf[row_off + c] - bf[row_off + c]));
                            }
                            // Rotated tail [64..128) matches host cos/sin rotation of base.
                            var c: usize = 64;
                            while (c < 128) : (c += 2) {
                                const theta = pf * freqs_h[(c - 64) / 2];
                                const cs = @cos(theta);
                                const sn = @sin(theta);
                                const x1 = bf[row_off + c];
                                const x2 = bf[row_off + c + 1];
                                const e0 = x1 * cs - x2 * sn;
                                const e1 = x1 * sn + x2 * cs;
                                max_abs = @max(max_abs, @max(@abs(e0), @abs(e1)));
                                max_diff = @max(max_diff, @abs(gf[row_off + c] - e0));
                                max_diff = @max(max_diff, @abs(gf[row_off + c + 1] - e1));
                            }
                        }
                        try t.expect(max_abs > 1e-2);
                        const rel_tol: f32 = if (dt == .float32) 1e-5 else 2e-2;
                        try t.expect(max_diff < rel_tol * @max(@as(f32, 1.0), max_abs));
                    }
                }
            }
        }
    }
}

test "exl3 project_rows: grouped counted BF16 banks match launchRows + rows_finish bit-for-bit on NAX and off-NAX" {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const prev_dec = kernels.activeDecode();
    defer kernels.setDecodeParams(prev_dec);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    try dec.requireTable();
    kernels.setDecodeParams(dec);

    // 1. Counter-page capacity: a bank's every 128-wide block takes its own counter, so `groups · out / 128` must fit
    //    the page; grouped through and normed launches stay one-bank.
    {
        const g_smat: RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 5, .chunk = 512, .smat = true };
        var l: RowsLaunch = .{ .in_dim = 2560, .out_dim = 16384, .rows = 2, .groups = 2, .n = 80, .out_dt = .bfloat16 };
        try t.expectEqual(@as(usize, 2 * 128), host_side.counters(es));
        try t.expect(countedFits(es, l, g_smat, .stored));
        l.groups = 3;
        try t.expect(!countedFits(es, l, g_smat, .stored));
        l.groups = 2;
        l.in_dt = .bfloat16;
        l.out_dt = .float32;
        try t.expect(countedFits(es, l, g_smat, .f32_out));
        l.groups = 3;
        try t.expect(!countedFits(es, l, g_smat, .f32_out));
        const g_simd: RowsGeom = .{ .tgrp = 2, .kph = 4, .nsplit = 4, .chunk = 512 };
        const l_thru: RowsLaunch = .{ .in_dim = 2048, .out_dim = 1024, .rows = 2, .groups = 2, .n = 80, .out_dt = .float32, .thru = true };
        try t.expect(!countedFits(es, l_thru, g_simd, .thru));
        try t.expect(!countedFits(es, l_thru, g_simd, .stored));
    }

    // 2. Bit-exact parity of the one-dispatch grouped counted launch with the two-dispatch `launchRows` + `rows_finish`
    //    across banks of 2 and 4, rows 1..4, BF16->BF16 (`.stored`) and BF16->F32 (`.f32_out`), on every arm.
    const Case = struct { in: usize, out: usize, groups: usize, n: u32, must_fit: bool };
    const cases = [_]Case{
        .{ .in = 4096, .out = 1024, .groups = 4, .n = 80, .must_fit = true },
        .{ .in = 4096, .out = 1024, .groups = 2, .n = 80, .must_fit = true },
        .{ .in = 256, .out = 256, .groups = 4, .n = 64, .must_fit = false },
        .{ .in = 256, .out = 256, .groups = 2, .n = 64, .must_fit = false },
    };
    const Arm = struct { nax: bool, smat: ?bool };
    const arms = [_]Arm{ .{ .nax = true, .smat = null }, .{ .nax = false, .smat = false }, .{ .nax = false, .smat = true } };
    var compared: usize = 0;
    for (cases, 0..) |c, ci| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const rig = try RowsRig.init(a, 0x6a00 + ci, c.in, c.out, c.groups, c.n);
        const up = try RowsRig.Uploaded.init(rig);
        defer up.deinit();
        const gi: c_int = @intCast(c.groups);
        for (arms) |arm| {
            if (arm.nax and !kernels.gemmNaxOn()) continue;
            const ds = device.forceMatrix(arm.nax);
            defer ds.end();
            smat_force = arm.smat;
            defer smat_force = null;
            for ([_]c_int{ 1, 2, 3, 4 }) |rows| {
                const ru: usize = @intCast(rows);
                const x_h = try a.alloc(u16, c.groups * ru * c.in);
                var prng = std.Random.DefaultPrng.init(0x6b00 + ci * 16 + ru);
                for (x_h) |*v| v.* = bf16FromF32(prng.random().float(f32) * 2 - 1);
                const x = try host_side.made(mlx.mlx_array_new_data(x_h.ptr, &.{ gi * rows, @intCast(c.in) }, 2, .bfloat16));
                defer _ = mlx.mlx_array_free(x);
                const g = rowsGeometry(@intCast(c.in), @intCast(c.out), rows, gi, @intCast(c.n), .{ .exact = true, .wide = true });
                try t.expectEqual(arm.nax, g.nax);
                const l_st: RowsLaunch = .{ .in_dim = @intCast(c.in), .out_dim = @intCast(c.out), .rows = rows, .groups = gi, .n = c.n, .out_dt = .bfloat16 };
                const l_f32: RowsLaunch = .{ .in_dim = @intCast(c.in), .out_dim = @intCast(c.out), .rows = rows, .groups = gi, .n = c.n, .in_dt = .bfloat16, .out_dt = .float32 };
                const fits_st = countedFits(es, l_st, g, .stored);
                try t.expectEqual(fits_st, countedFits(es, l_f32, g, .f32_out));
                if (c.must_fit) try t.expect(fits_st);
                if (!fits_st) continue;

                // A grouped bank's segmented launch is refused, not mis-finished.
                const seg: [3]c_int = .{ 512, @intCast(c.out), @intCast(c.out) };
                if (c.out > 512) {
                    try t.expectError(error.BadExl3Shape, launchRowsCountedBounded(es, x, up.tr, up.suh, up.svh, l_st, g, seg, .stored));
                    try t.expect((try tryCountedBf16(es, x, up.tr, up.suh, up.svh, l_st, g, seg)) == null);
                }

                const y_st = (try launchRowsCounted(es, x, up.tr, up.suh, up.svh, l_st, g, .stored)).?;
                defer _ = mlx.mlx_array_free(y_st);
                const y_f32 = (try launchRowsCounted(es, x, up.tr, up.suh, up.svh, l_f32, g, .f32_out)).?;
                defer _ = mlx.mlx_array_free(y_f32);
                const d0 = kernels.fusedDispatchCount();
                const r_st = try launchRows(es, x, up.tr, up.suh, up.svh, l_st, g, try rowsKernel(g), null, null);
                defer _ = mlx.mlx_array_free(r_st);
                try t.expectEqual(@as(u32, 2), kernels.fusedDispatchCount() - d0);
                const r_f32 = try launchRows(es, x, up.tr, up.suh, up.svh, l_f32, g, try rowsKernel(g), null, null);
                defer _ = mlx.mlx_array_free(r_f32);

                // The production path (`projectRows`, as `linear.run` takes it) rides the counted launch up to
                // `COUNTED_ROWS_MAX` rows, with no fused dispatch.
                const d1 = kernels.fusedDispatchCount();
                const p_st = try projectRows(es, x, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true });
                defer _ = mlx.mlx_array_free(p_st);
                const p_f32 = try projectRows(es, x, up.tr, up.suh, up.svh, .{ .exact = true, .wide = true, .out_f32 = true });
                defer _ = mlx.mlx_array_free(p_f32);
                try t.expectEqual(@as(u32, if (rows <= COUNTED_ROWS_MAX) 0 else 4), kernels.fusedDispatchCount() - d1);

                const ev = mlx.mlx_vector_array_new_data(&.{ y_st, y_f32, r_st, r_f32, p_st, p_f32 }, 6);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                const n_elem = c.groups * ru * c.out;
                for ([_]mlx.mlx_array{ y_st, y_f32, p_st, p_f32 }) |o| {
                    try t.expectEqualSlices(c_int, &.{ gi * rows, @intCast(c.out) }, mlx.getShape(o));
                }
                const want_st = (mlx.mlx_array_data_bfloat16(r_st) orelse return error.Unreadable)[0..n_elem];
                const want_f32 = (mlx.mlx_array_data_float32(r_f32) orelse return error.Unreadable)[0..n_elem];
                var any_nz = false;
                for (want_f32) |v| {
                    try t.expect(std.math.isFinite(v));
                    if (v != 0) any_nz = true;
                }
                try t.expect(any_nz);
                try t.expectEqualSlices(u16, want_st, (mlx.mlx_array_data_bfloat16(y_st) orelse return error.Unreadable)[0..n_elem]);
                try t.expectEqualSlices(f32, want_f32, (mlx.mlx_array_data_float32(y_f32) orelse return error.Unreadable)[0..n_elem]);
                try t.expectEqualSlices(u16, want_st, (mlx.mlx_array_data_bfloat16(p_st) orelse return error.Unreadable)[0..n_elem]);
                try t.expectEqualSlices(f32, want_f32, (mlx.mlx_array_data_float32(p_f32) orelse return error.Unreadable)[0..n_elem]);
                compared += 1;
            }
        }
    }
    try t.expect(compared > 0);
}

test "exl3 project_rows: row-32 segmented dispatch selection and epilogue routing across rows 16, 17, 24, 32" {
    const t = std.testing;
    const dec = exl3.Decode.tabled(.spec1, .w15);
    const mode_on: Mode = .{ .exact = true, .wide = true, .i8_row32 = true };
    const mode_off: Mode = .{ .exact = true, .wide = true, .i8_row32 = false };
    const mode_thru: Mode = .{ .exact = true, .wide = true, .i8_row32 = true, .thru_bf16 = true };

    // 1. Segment parsing for 1-, 2-, 3-, and 4-segment stacked banks plus invalid bounds rejection.
    {
        const p1 = try parseSegBounds(1280, .{ 1280, 1280, 1280 });
        try t.expectEqual(@as(usize, 1), p1.count);
        try t.expectEqual(@as(c_int, 0), p1.starts[0]);
        try t.expectEqual(@as(c_int, 1280), p1.ends[0]);

        const p2 = try parseSegBounds(1792, .{ 1280, 1792, 1792 });
        try t.expectEqual(@as(usize, 2), p2.count);
        try t.expectEqualSlices(c_int, &.{ 0, 1280 }, p2.starts[0..2]);
        try t.expectEqualSlices(c_int, &.{ 1280, 1792 }, p2.ends[0..2]);

        const p3 = try parseSegBounds(2304, .{ 1280, 1792, 2304 });
        try t.expectEqual(@as(usize, 3), p3.count);
        try t.expectEqualSlices(c_int, &.{ 0, 1280, 1792 }, p3.starts[0..3]);
        try t.expectEqualSlices(c_int, &.{ 1280, 1792, 2304 }, p3.ends[0..3]);

        const p4 = try parseSegBounds(1024, .{ 256, 512, 768 });
        try t.expectEqual(@as(usize, 4), p4.count);
        try t.expectEqualSlices(c_int, &.{ 0, 256, 512, 768 }, p4.starts[0..4]);
        try t.expectEqualSlices(c_int, &.{ 256, 512, 768, 1024 }, p4.ends[0..4]);

        try t.expectError(error.BadExl3Shape, parseSegBounds(1792, .{ 1200, 1792, 1792 }));
        try t.expectError(error.BadExl3Shape, parseSegBounds(1792, .{ 1280, 1024, 1792 }));
        try t.expectError(error.BadExl3Shape, parseSegBounds(1792, .{ 1280, 2048, 2048 }));
    }

    // 2. Strict 1..16 guardrail: rows <= 16 never route to row-32 INT8 or row-32 epilogues.
    for ([_]c_int{ 1, 4, 8, 16 }) |rows| {
        try t.expectEqual(Row32Route.below_row32, row32I8Route(5120, 1280, rows, 1, 80, .bfloat16, mode_on, dec, true));
        try t.expect(!segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, rows, 80, .bfloat16, mode_on, dec, true));
        try t.expect(!row32EpilogueFits(.q_norm, 5120, 1280, rows, 1, 80, .bfloat16, mode_on, dec, true));
        try t.expect(!row32EpilogueFits(.rope, 1280, 16384, rows, 1, 80, .bfloat16, mode_on, dec, true));
        try t.expect(!row32EpilogueFits(.row_major, 4096, 1024, rows, 8, 80, .bfloat16, mode_on, dec, true));
        try t.expect(!row32EpilogueFits(.hc_expand, 8192, 5120, rows, 1, 80, .bfloat16, mode_on, dec, true));
    }

    // 3. Row-32 INT8 single-read segmented & epilogue routing across rows = 17, 24, 32 on DeepSeek-V4.1 shapes.
    for ([_]c_int{ 17, 24, 32 }) |rows| {
        // in_shared 2-seg (wq_a 1280 + wkv 512) and 3-seg ratio-1 (+ comp.wkv 512) at stock N=80 & folded N=96.
        for ([_]c_int{ 80, 96 }) |n| {
            try t.expect(segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, rows, n, .bfloat16, mode_on, dec, true));
            try t.expect(segmentedRow32I8Fits(5120, 2304, .{ 1280, 1792, 2304 }, rows, n, .bfloat16, mode_on, dec, true));
            try t.expect(row32EpilogueFits(.q_norm, 5120, 1280, rows, 1, n, .bfloat16, mode_on, dec, true));
            // comp.shared (wkv 512 + wgate 512) takes f32 input.
            try t.expect(segmentedRow32I8Fits(5120, 1024, .{ 512, 1024, 1024 }, rows, n, .float32, mode_on, dec, true));
            // wo_a grouped (8 x [4096 -> 1024], nsplit = 4) -> fused rowMajor.
            try t.expectEqual(Row32Route.row32_i8_split, row32I8Route(4096, 1024, rows, 8, n, .bfloat16, mode_on, dec, true));
            try t.expect(row32EpilogueFits(.row_major, 4096, 1024, rows, 8, n, .bfloat16, mode_on, dec, true));
            // wo_b (8192 -> 5120, nsplit = 8) -> fused hcExpand.
            try t.expectEqual(Row32Route.row32_i8_split, row32I8Route(8192, 5120, rows, 1, n, .bfloat16, mode_on, dec, true));
            try t.expect(row32EpilogueFits(.hc_expand, 8192, 5120, rows, 1, n, .bfloat16, mode_on, dec, true));
            // wq_b TP2/TP4 (1280 -> 16384 / 8192, nsplit > 1) -> fused rope; TP1 (1280 -> 32768, nsplit = 1) keeps folded + in-place rope.
            try t.expectEqual(Row32Route.row32_i8_split, row32I8Route(1280, 16384, rows, 1, n, .bfloat16, mode_on, dec, true));
            try t.expect(row32EpilogueFits(.rope, 1280, 16384, rows, 1, n, .bfloat16, mode_on, dec, true));
            try t.expectEqual(Row32Route.row32_i8_folded, row32I8Route(1280, 32768, rows, 1, n, .bfloat16, mode_on, dec, true));
            try t.expect(!row32EpilogueFits(.rope, 1280, 32768, rows, 1, n, .bfloat16, mode_on, dec, true));
            // q_norm cap (> 4096 rejected by capRmsNorm).
            try t.expect(!row32EpilogueFits(.q_norm, 8192, 5120, rows, 1, n, .bfloat16, mode_on, dec, true));
        }

        // Mode/hardware/override guardrails cleanly fall back.
        try t.expect(!segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, rows, 80, .bfloat16, mode_off, dec, true));
        try t.expect(!segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, rows, 80, .bfloat16, mode_thru, dec, true));
        try t.expect(!segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, rows, 80, .bfloat16, mode_on, dec, false));
        try t.expect(!row32EpilogueFits(.hc_expand, 8192, 5120, rows, 1, 80, .bfloat16, mode_off, dec, true));
        try t.expect(!row32EpilogueFits(.row_major, 4096, 1024, rows, 8, 80, .bfloat16, mode_on, dec, false));
    }

    // 4. Out-of-range rows (> 32) and test force seams cleanly fall back.
    try t.expectEqual(Row32Route.fallback, row32I8Route(5120, 1280, 33, 1, 80, .bfloat16, mode_on, dec, true));
    try t.expect(!segmentedRow32I8Fits(5120, 1792, .{ 1280, 1792, 1792 }, 33, 80, .bfloat16, mode_on, dec, true));
    {
        nax_force = false;
        defer nax_force = null;
        try t.expectEqual(Row32Route.fallback, row32I8Route(5120, 1280, 24, 1, 80, .bfloat16, mode_on, dec, true));
    }
    {
        dyn_rows = true;
        defer dyn_rows = false;
        try t.expectEqual(Row32Route.fallback, row32I8Route(5120, 1280, 24, 1, 80, .bfloat16, mode_on, dec, true));
    }

    // 5. Column-slice TileView validation for sushi_exl3_dense_row32_i8_columns (bounds, alignment, full input range).
    try t.expect(tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 0, .it = 320, .ot = 80 }, 320, 112));
    try t.expect(tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 80, .it = 320, .ot = 32 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = -8, .it = 320, .ot = 32 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 88, .it = 320, .ot = 32 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 4, .it = 320, .ot = 32 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 0, .it = 320, .ot = 4 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 8, .ot_lo = 0, .it = 312, .ot = 80 }, 320, 112));
    try t.expect(!tileViewFitsRow32(.{ .it_lo = 0, .ot_lo = 0, .it = 160, .ot = 80 }, 320, 112));
}

test "exl3 project_rows: freeZeroedArrays clears freed slots so caller defer free is idempotent" {
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    const Partial = struct {
        fn run(outs: []mlx.mlx_array) !void {
            var made: usize = 0;
            errdefer freeZeroedArrays(outs[0..made]);
            var a0 = [_]f32{ 1.0, 2.0 };
            outs[0] = try host_side.made(mlx.mlx_array_new_data(&a0, &.{2}, 1, .float32));
            made = 1;
            var a1 = [_]f32{ 3.0, 4.0 };
            outs[1] = try host_side.made(mlx.mlx_array_new_data(&a1, &.{2}, 1, .float32));
            made = 2;
            return error.MlxError;
        }
    };

    var outs: [3]mlx.mlx_array = @splat(.{});
    defer for (outs) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try t.expectError(error.MlxError, Partial.run(&outs));
    try t.expect(outs[0].ctx == null);
    try t.expect(outs[1].ctx == null);
    try t.expect(outs[2].ctx == null);
}
