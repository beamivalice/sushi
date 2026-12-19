//! FP8 e4m3fn linears served from their source bytes: `[N, K]` u8 codes plus
//! one f32 scale per 128x128 tile, the weight being `code * scale` in f32 as
//! the checkpoint defines it. Decode rows take a GEMV that multiplies in f32;
//! wider inputs dequantize one weight to bf16 scratch for MLX's matmul, which
//! is the bf16-dequant route's exact arithmetic. A serving forward's middle
//! widths sum those same bf16 weights on the matrix units (`projectServing`).

const std = @import("std");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const nax_gate = @import("nax_gate.zig");
const expectError = @import("test_expect.zig").expectError;

pub const BLOCK: u32 = 128;

/// Widest input the GEMV serves; a wider one dequantizes into scratch.
pub var gemv_max_rows: c_int = 16;
/// Widest input that reads x straight from device memory; wider stages it. Every row of a
/// direct input keeps its one-row arithmetic, so this bounds a MiMo verify's width.
pub var gemv_direct_max_rows: c_int = 8;
/// The serving projection's matrix-unit tile covers these widths; 0 disables it.
pub var tile_min_rows: c_int = 9;
pub var tile_max_rows: c_int = 128;
/// Set where the M5-class matrix units exist: the tile kernel must never be built elsewhere.
pub var tile_nax: bool = false;
/// `kld capture` sets it: the teacher keeps the dequant route at every width past the GEMV.
pub var reference_route: bool = false;

/// How a stored weight's rows map onto its outputs. MiMo's QKV stacks `tp`
/// rank-local slabs of `[q | k | v]` rows and tiles each slab's scales on its
/// own, so a slab's last tile may be partial; a plain linear is one part.
pub const RowSplit = struct {
    tp: u32 = 1,
    parts: [3]u32,
    /// Factor on the third output, rounded to the output dtype first: the
    /// `v * scalar` MiMo applies before caching (`attention_value_scale`).
    v_scale: f32 = 1.0,

    pub fn dense(rows: u32) RowSplit {
        return .{ .parts = .{ rows, 0, 0 } };
    }

    /// The one rank count in {8, 4} that divides every part and tiles each
    /// rank's rows into exactly `scale_rows` grid rows.
    pub fn qkv(q: u64, k: u64, v: u64, scale_rows: u64) !RowSplit {
        var found: ?RowSplit = null;
        for ([_]u64{ 8, 4 }) |tp| {
            if (q % tp != 0 or k % tp != 0 or v % tp != 0) continue;
            const per = (q + k + v) / tp;
            if (scale_rows != tp * ((per + BLOCK - 1) / BLOCK)) continue;
            if (found != null) return error.AmbiguousQkvTensorParallelism;
            found = .{
                .tp = @intCast(tp),
                .parts = .{
                    std.math.cast(u32, q / tp) orelse return error.InvalidQkvGeometry,
                    std.math.cast(u32, k / tp) orelse return error.InvalidQkvGeometry,
                    std.math.cast(u32, v / tp) orelse return error.InvalidQkvGeometry,
                },
            };
        }
        return found orelse error.InvalidQkvGeometry;
    }

    pub fn rowsPerRank(self: RowSplit) u32 {
        return self.parts[0] + self.parts[1] + self.parts[2];
    }

    pub fn blocksPerRank(self: RowSplit) u32 {
        return (self.rowsPerRank() + BLOCK - 1) / BLOCK;
    }

    pub fn outputs(self: RowSplit) usize {
        return if (self.parts[1] == 0 and self.parts[2] == 0) 1 else 3;
    }

    pub fn partRows(self: RowSplit, part: usize) u32 {
        return self.tp * self.parts[part];
    }
};

/// Bit-exact e4m3fn decode of one packed word (4 codes) into 4 floats in byte
/// order: fp8.h's `(b & 127) << 7` half with the sign as the half sign bit;
/// IEEE multiply is sign-magnitude symmetric, so `* 256h` is exact for every
/// code including -0 (0x80).
pub const E4M3_HEADER =
    \\static inline float4 sushi_e4m3_decode4(uint w) {
    \\    uint lo = ((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8);
    \\    uint hs = w >> 8;
    \\    uint hi = ((hs & 0x007F007Fu) << 7) | ((hs & 0x00800080u) << 8);
    \\    half2 h02 = as_type<half2>(lo) * half2((half)256.0f);
    \\    half2 h13 = as_type<half2>(hi) * half2((half)256.0f);
    \\    return float4(float(h02.x), float(h13.x), float(h02.y), float(h13.y));
    \\}
;

const GEOMETRY =
    \\const uint RPR = uint(P0 + P1 + P2);
    \\const uint NROWS = uint(TP) * RPR;
    \\const uint KC = uint(K) / 16u;
    \\const uint KB = uint(K) / 128u;
    \\
;

pub const GEMV_DIRECT_CAP =
    \\#ifdef SUSHI_METALLIB
    \\constexpr int FP8_M_CAP = 8;
    \\constexpr int FP8_NR_CAP = 4;
    \\#else
    \\constexpr int FP8_M_CAP = M;
    \\constexpr int FP8_NR_CAP = NR;
    \\#endif
    \\
;

pub const GEMV_STAGED_CAP =
    \\#ifdef SUSHI_METALLIB
    \\constexpr int FP8_M_CAP = 16;
    \\constexpr int FP8_NR_CAP = 4;
    \\#else
    \\constexpr int FP8_M_CAP = M;
    \\constexpr int FP8_NR_CAP = NR;
    \\#endif
    \\
;

/// One simdgroup owns NR stored rows for all M input rows.
pub const GEMV_HEAD = GEOMETRY ++
    \\uint lane = thread_index_in_simdgroup;
    \\uint row0 = (threadgroup_position_in_grid.x * uint(SGS) + simdgroup_index_in_threadgroup) * uint(NR);
    \\const device uint4* wp[FP8_NR_CAP];
    \\uint srow[FP8_NR_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < FP8_NR_CAP; ++r) {
    \\  if (r >= NR) break;
    \\  uint o = metal::min(row0 + uint(r), NROWS - 1u);
    \\  uint rank = o / RPR;
    \\  srow[r] = (rank * uint(BPR) + (o - rank * RPR) / 128u) * KB;
    \\  wp[r] = (const device uint4*)(w + (size_t)o * (size_t)K);
    \\}
    \\float acc[FP8_M_CAP][FP8_NR_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int m = 0; m < FP8_M_CAP; ++m) {
    \\  if (m >= M) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; acc[m][r] = 0.0f; }
    \\}
    \\
;

/// Lanes stride each row in 16-byte chunks (a chunk never straddles a tile)
/// and read x from device memory: the narrow widths.
pub const GEMV_DIRECT =
    \\for (uint c = lane; c < KC; c += 32u) {
    \\  uint4 wr[FP8_NR_CAP];
    \\  float sc[FP8_NR_CAP];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < FP8_NR_CAP; ++r) {
    \\    if (r >= NR) break;
    \\    wr[r] = wp[r][c];
    \\    sc[r] = scales[srow[r] + (c >> 3)];
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 4; ++i) {
    \\    float4 wv[FP8_NR_CAP];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; wv[r] = sushi_e4m3_decode4(wr[r][i]) * sc[r]; }
    \\    #pragma clang loop unroll(full)
    \\    for (int m = 0; m < FP8_M_CAP; ++m) {
    \\      if (m >= M) break;
    \\      float4 xv = float4(*((const device vec<T, 4>*)(x + (size_t)m * (size_t)K + c * 16u + uint(i) * 4u)));
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; acc[m][r] += dot(xv, wv[r]); }
    \\    }
    \\  }
    \\}
    \\
;

/// x staged per S tiles in threadgroup memory, shared by the SGS*NR rows of
/// the threadgroup: past a few rows, re-reading x per row outweighs the weight.
pub const GEMV_STAGED =
    \\threadgroup float xs[FP8_M_CAP * 128 * S];
    \\uint tid = simdgroup_index_in_threadgroup * 32u + lane;
    \\for (uint k0 = 0; k0 < uint(K); k0 += 128u * uint(S)) {
    \\  for (uint i = tid; i < uint(M) * 128u * uint(S); i += 32u * uint(SGS)) {
    \\    uint m = i / (128u * uint(S));
    \\    xs[i] = float(x[(size_t)m * (size_t)K + k0 + (i - m * 128u * uint(S))]);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int b = 0; b < S; ++b) {
    \\    uint col = k0 + uint(b) * 128u + lane * 4u;
    \\    float4 wv[FP8_NR_CAP];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < FP8_NR_CAP; ++r) {
    \\      if (r >= NR) break;
    \\      wv[r] = sushi_e4m3_decode4(((const device uint*)wp[r])[col >> 2]) * scales[srow[r] + (col >> 7)];
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int m = 0; m < FP8_M_CAP; ++m) {
    \\      if (m >= M) break;
    \\      float4 xv = *((threadgroup const float4*)(xs + m * 128 * S + b * 128) + lane);
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < FP8_NR_CAP; ++r) { if (r >= NR) break; acc[m][r] += dot(xv, wv[r]); }
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\
;

pub const GEMV_TAIL =
    \\#pragma clang loop unroll(full)
    \\for (int m = 0; m < FP8_M_CAP; ++m) {
    \\  if (m >= M) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < FP8_NR_CAP; ++r) {
    \\    if (r >= NR) break;
    \\    float total = simd_sum(acc[m][r]);
    \\    uint o = row0 + uint(r);
    \\    if (lane == 0u && o < NROWS) {
    \\      uint rank = o / RPR;
    \\      uint local = o - rank * RPR;
    \\
;

pub const GEMV_STORE_1 =
    \\      y[(size_t)m * NROWS + o] = T(total);
    \\    }
    \\  }
    \\}
;

pub const GEMV_STORE_3 =
    \\      if (local < uint(P0)) yq[(size_t)m * (TP * P0) + rank * P0 + local] = T(total);
    \\      else if (local < uint(P0 + P1)) yk[(size_t)m * (TP * P1) + rank * P1 + (local - P0)] = T(total);
    \\      else yv[(size_t)m * (TP * P2) + rank * P2 + (local - P0 - P1)] = T(float(T(total)) * as_type<float>(uint(VSB)));
    \\    }
    \\  }
    \\}
;

/// One thread per 16-byte chunk: `bf16(code * scale)`, the value the bf16
/// route stored, written row-major into the output its row belongs to.
pub const DEQUANT_BODY = GEOMETRY ++
    \\uint c = thread_position_in_grid.x;
    \\uint o = thread_position_in_grid.y;
    \\if (c >= KC || o >= NROWS) return;
    \\uint rank = o / RPR;
    \\uint local = o - rank * RPR;
    \\float sc = scales[(rank * uint(BPR) + local / 128u) * KB + (c >> 3)];
    \\uint4 wr = ((const device uint4*)(w + (size_t)o * (size_t)K))[c];
    \\
;

pub const DEQUANT_DST_1 =
    \\device T* dst = y + (size_t)o * (size_t)K;
    \\
;

pub const DEQUANT_DST_3 =
    \\device T* dst = local < uint(P0) ? yq + (size_t)(rank * P0 + local) * (size_t)K
    \\    : local < uint(P0 + P1) ? yk + (size_t)(rank * P1 + local - P0) * (size_t)K
    \\    : yv + (size_t)(rank * P2 + local - P0 - P1) * (size_t)K;
    \\
;

pub const DEQUANT_TAIL =
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 4; ++i) {
    \\  *((device vec<T, 4>*)(dst + c * 16u + uint(i) * 4u)) = vec<T, 4>(sushi_e4m3_decode4(wr[i]) * sc);
    \\}
;

pub const TILE_HEADER = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" ++ E4M3_HEADER;

const TILE_ROW_TILES = 8;

/// 8 simdgroups split K over 32 stored rows; each step one writes the dequant route's own `bf16(code * scale)`
/// into a 16x32 tile and runs it on the matrix units against its z block's MT 16-row tiles of x (zero-padded),
/// summing in f32. `$` text repeats once per row tile.
const TILE_BODY = GEOMETRY ++
    \\using namespace mpp::tensor_ops;
    \\constexpr uint NSG = 8u;
    \\constexpr uint BN = 32u;
    \\const uint KCH = uint(K) / NSG;
    \\uint tid = thread_position_in_threadgroup.x;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\uint lane = thread_index_in_simdgroup;
    \\uint n0 = threadgroup_position_in_grid.y * BN;
    \\threadgroup T b_tile[NSG][16 * BN];
    \\threadgroup float partial[NSG][16 * BN];
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, metal::execution_simdgroup> op;
    \\uint mb = threadgroup_position_in_grid.z * uint(MT) * 16u;
    \\tensor<device T, dextents<int, 2>, tensor_inline> A((device T*)x + (size_t)mb * (size_t)K, dextents<int, 2>{K, MT * 16}, array<int, 2>{1, K});
    \\tensor<threadgroup T, dextents<int, 2>, tensor_inline> B(b_tile[sg], dextents<int, 2>{int(BN), 16}, array<int, 2>{1, int(BN)});
    \\tensor<threadgroup float, dextents<int, 2>, tensor_inline> C(partial[sg], dextents<int, 2>{int(BN), 16}, array<int, 2>{1, int(BN)});
    \\#define SUSHI_FP8_CT op.template get_destination_cooperative_tensor<tensor<device T, extents<int, 16, 16>, tensor_inline>, tensor<threadgroup T, extents<int, 32, 16>, tensor_inline>, float>()
    \\
++ tileRepeat(
    \\auto c$ = SUSHI_FP8_CT;
    \\if (MT > $) { for (uint16_t i = 0; i < c$.get_capacity(); ++i) c$[i] = 0.0f; }
    \\
) ++
    \\uint o_read = metal::min(n0 + lane, NROWS - 1u);
    \\uint rank_read = o_read / RPR;
    \\const device uint4* wrow = (const device uint4*)(w + (size_t)o_read * (size_t)K);
    \\auto srow = scales + (rank_read * uint(BPR) + (o_read - rank_read * RPR) / 128u) * KB;
    \\for (uint k0 = sg * KCH; k0 < (sg + 1u) * KCH; k0 += 16u) {
    \\  uint4 wr = wrow[k0 >> 4];
    \\  float sc = srow[k0 >> 7];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 4; ++i) {
    \\    float4 v = sushi_e4m3_decode4(wr[i]) * sc;
    \\    b_tile[sg][(i * 4 + 0) * BN + lane] = T(v.x);
    \\    b_tile[sg][(i * 4 + 1) * BN + lane] = T(v.y);
    \\    b_tile[sg][(i * 4 + 2) * BN + lane] = T(v.z);
    \\    b_tile[sg][(i * 4 + 3) * BN + lane] = T(v.w);
    \\  }
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  auto tb = B.template slice<32, 16>(0, 0);
    \\
++ tileRepeat(
    \\  if (MT > $) { auto ta = A.template slice<16, 16>(int(k0), $ * 16); op.run(ta, tb, c$); }
    \\
) ++
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\
;

/// One 16-row tile's partials, reduced across the simdgroups in a fixed order, stored for
/// input row `row` and stored row `o`.
const TILE_REDUCE_HEAD =
    \\if (MT > $) {
    \\  c$.store(C.template slice<32, 16>(0, 0));
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint off = tid; off < 16u * BN; off += 32u * NSG) {
    \\    float acc = ((partial[0][off] + partial[1][off]) + (partial[2][off] + partial[3][off])) +
    \\        ((partial[4][off] + partial[5][off]) + (partial[6][off] + partial[7][off]));
    \\    uint row = mb + $u * 16u + off / BN;
    \\    uint o = n0 + off % BN;
    \\    if (row < uint(M) && o < NROWS) {
    \\      uint rank = o / RPR;
    \\      uint local = o - rank * RPR;
    \\
;

const TILE_STORE_1 =
    \\      y[(size_t)row * NROWS + o] = T(acc);
    \\
;

const TILE_STORE_3 =
    \\      if (local < uint(P0)) yq[(size_t)row * (TP * P0) + rank * P0 + local] = T(acc);
    \\      else if (local < uint(P0 + P1)) yk[(size_t)row * (TP * P1) + rank * P1 + (local - P0)] = T(acc);
    \\      else yv[(size_t)row * (TP * P2) + rank * P2 + (local - P0 - P1)] = T(float(T(acc)) * as_type<float>(uint(VSB)));
    \\
;

const TILE_REDUCE_TAIL =
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\
;

/// `text` once per row tile, each `$` replaced by the tile's index.
fn tileRepeat(comptime text: []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        // Split once and join per tile: a comptime loop over every byte costs seconds of Sema.
        var pieces: []const []const u8 = &.{};
        var rest = text;
        while (std.mem.indexOfScalar(u8, rest, '$')) |i| : (rest = rest[i + 1 ..]) pieces = pieces ++ .{rest[0..i]};
        var out: []const u8 = "";
        for (0..TILE_ROW_TILES) |t| {
            for (pieces) |p| out = out ++ p ++ &[_]u8{'0' + t};
            out = out ++ rest;
        }
        return out;
    }
}

pub fn tileSource(comptime three: bool) [:0]const u8 {
    comptime {
        const store = if (three) TILE_STORE_3 else TILE_STORE_1;
        const text = TILE_BODY ++ tileRepeat(TILE_REDUCE_HEAD ++ store ++ TILE_REDUCE_TAIL);
        var buf: [text.len:0]u8 = undefined;
        @memcpy(buf[0..text.len], text);
        const final = buf;
        return &final;
    }
}

const Kind = enum { gemv, staged, dequant, tile };

const KernelSlot = struct {
    kernel: ?mlx.mlx_fast_metal_kernel = null,
    engaged: bool = false,
};

var kernels: [4][2]KernelSlot = @splat(@splat(.{}));

fn getKernel(kind: Kind, three: bool) !mlx.mlx_fast_metal_kernel {
    const slot = &kernels[@intFromEnum(kind)][@intFromBool(three)];
    if (slot.kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "x", "w", "scales" };
    const outs1 = [_][*:0]const u8{"y"};
    const outs3 = [_][*:0]const u8{ "yq", "yk", "yv" };
    const inputs: []const [*:0]const u8 = if (kind == .dequant) input_names[1..] else &input_names;
    const outputs: []const [*:0]const u8 = if (three) &outs3 else &outs1;
    const source: [*:0]const u8 = switch (kind) {
        .gemv => if (three) GEMV_DIRECT_CAP ++ GEMV_HEAD ++ GEMV_DIRECT ++ GEMV_TAIL ++ GEMV_STORE_3 else GEMV_DIRECT_CAP ++ GEMV_HEAD ++ GEMV_DIRECT ++ GEMV_TAIL ++ GEMV_STORE_1,
        .staged => if (three) GEMV_STAGED_CAP ++ GEMV_HEAD ++ GEMV_STAGED ++ GEMV_TAIL ++ GEMV_STORE_3 else GEMV_STAGED_CAP ++ GEMV_HEAD ++ GEMV_STAGED ++ GEMV_TAIL ++ GEMV_STORE_1,
        .dequant => if (three) DEQUANT_BODY ++ DEQUANT_DST_3 ++ DEQUANT_TAIL else DEQUANT_BODY ++ DEQUANT_DST_1 ++ DEQUANT_TAIL,
        .tile => if (three) comptime tileSource(true) else comptime tileSource(false),
    };
    const name: [*:0]const u8 = switch (kind) {
        .gemv => if (three) "sushi_fp8_block_gemv3" else "sushi_fp8_block_gemv",
        .staged => if (three) "sushi_fp8_block_gemv_staged3" else "sushi_fp8_block_gemv_staged",
        .dequant => if (three) "sushi_fp8_block_dequant3" else "sushi_fp8_block_dequant",
        .tile => if (three) "sushi_fp8_block_tile3" else "sushi_fp8_block_tile",
    };
    const in_vec = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const header: [*:0]const u8 = if (kind == .tile) TILE_HEADER else E4M3_HEADER;
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.kernel = kernel;
    return kernel;
}

const CfgKey = struct {
    kind: Kind,
    dtype: mlx.mlx_dtype,
    m: c_int,
    k: c_int,
    tp: u32,
    parts: [3]u32,
    nr: c_int,
    sgs: c_int,
    tiles: c_int,
    /// f32 bits of `RowSplit.v_scale` rounded to `dtype`.
    vsb: u32 = 0,
};

const CFG_CAP = 64;
var cfg_keys: [CFG_CAP]CfgKey = undefined;
var cfg_vals: [CFG_CAP]?mlx.mlx_fast_metal_kernel_config = @splat(null);
var cfg_next: usize = 0;

fn cachedConfig(key: CfgKey) !mlx.mlx_fast_metal_kernel_config {
    for (cfg_vals, 0..) |c, i| {
        if (c != null and std.meta.eql(cfg_keys[i], key)) return c.?;
    }
    const cfg = try buildConfig(key);
    const victim = cfg_next % CFG_CAP;
    if (cfg_vals[victim]) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
    cfg_vals[victim] = cfg;
    cfg_keys[victim] = key;
    cfg_next += 1;
    return cfg;
}

fn buildConfig(key: CfgKey) !mlx.mlx_fast_metal_kernel_config {
    const split = RowSplit{ .tp = key.tp, .parts = key.parts };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const nrows: c_int = @intCast(split.tp * split.rowsPerRank());
    for (0..split.outputs()) |p| {
        const rows: c_int = @intCast(split.partRows(p));
        const shape = [_]c_int{ if (key.kind == .dequant) rows else key.m, if (key.kind == .dequant) key.k else rows };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 2, key.dtype));
    }
    switch (key.kind) {
        .gemv, .staged => {
            const max_m: c_int = if (key.kind == .gemv) 8 else 16;
            if (key.m < 1 or key.m > max_m or (key.nr != 1 and key.nr != 2 and key.nr != 4) or key.sgs < 1 or key.sgs > 32) return error.Fp8ShapeMismatch;
            if (key.kind == .staged and (key.nr != 4 or key.tiles != 1)) return error.Fp8ShapeMismatch;
            const rows_per_group = key.nr * key.sgs;
            const groups = @divTrunc(nrows + rows_per_group - 1, rows_per_group);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * key.sgs * groups, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * key.sgs, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "M", key.m));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NR", key.nr));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS", key.sgs));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", key.tiles));
        },
        .dequant => {
            const kc = @divExact(key.k, 16);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, kc, nrows, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(kc, 256), 1, 1));
        },
        .tile => {
            // `nr` carries the tiles per threadgroup, `sgs` the z blocks.
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, @divTrunc(nrows + 31, 32), key.sgs));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "M", key.m));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MT", key.nr));
        },
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", key.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", key.k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TP", @intCast(split.tp)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "P0", @intCast(split.parts[0])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "P1", @intCast(split.parts[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "P2", @intCast(split.parts[2])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BPR", @intCast(split.blocksPerRank())));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "VSB", @bitCast(key.vsb)));
    return cfg;
}

fn apply(
    s: mlx.mlx_stream,
    kind: Kind,
    inputs: []const mlx.mlx_array,
    key: CfgKey,
    split: RowSplit,
    out: []mlx.mlx_array,
) !void {
    const three = split.outputs() == 3;
    const kernel = try getKernel(kind, three);
    const cfg = try cachedConfig(key);
    const in_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kernel, in_vec, cfg, s));
    if (mlx.mlx_vector_array_size(out_vec) != split.outputs()) return error.MetalKernelBadOutputCount;
    @memset(out[0..split.outputs()], .{});
    errdefer freeOutputs(out[0..split.outputs()]);
    for (out[0..split.outputs()], 0..) |*o, i| {
        try mlx.check(mlx.mlx_vector_array_get(o, out_vec, i));
    }
    const slot = &kernels[@intFromEnum(kind)][@intFromBool(three)];
    if (!slot.engaged) {
        slot.engaged = true;
        log.info("[fp8] block-128 {s} engaged: rows={d} in={d} tp={d} parts={d}/{d}/{d} ({s})\n", .{
            @tagName(kind), key.m, key.k, split.tp, split.parts[0], split.parts[1], split.parts[2], @tagName(key.dtype),
        });
    }
}

fn freeOutputs(out: []mlx.mlx_array) void {
    for (out) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    }
}

fn checkWeight(s: mlx.mlx_stream, w: mlx.mlx_array, scales: mlx.mlx_array, split: RowSplit, outs: usize) !c_int {
    if (!mlx.streamIsGpu(s)) return error.MetalKernelNeedsGpuStream;
    if (mlx.mlx_array_dtype(w) != .uint8) return error.Fp8WeightNotU8;
    if (mlx.mlx_array_dtype(scales) != .float32) return error.Fp8ScalesNotF32;
    const wsh = mlx.getShape(w);
    const ssh = mlx.getShape(scales);
    if (wsh.len != 2 or ssh.len != 2) return error.Fp8ShapeMismatch;
    const k = wsh[1];
    if (k <= 0 or @rem(k, BLOCK) != 0) return error.Fp8ShapeMismatch;
    if (wsh[0] != split.tp * split.rowsPerRank()) return error.Fp8ShapeMismatch;
    if (ssh[1] != @divExact(k, BLOCK) or ssh[0] < split.tp * split.blocksPerRank()) return error.Fp8ScaleGridMismatch;
    if (outs < split.outputs()) return error.Fp8OutputCount;
    return k;
}

fn gemvKey(dtype: mlx.mlx_dtype, m: c_int, k: c_int, split: RowSplit) CfgKey {
    const direct = m <= gemv_direct_max_rows;
    // Past four rows two stored rows per simdgroup share each x read; no row's sum moves.
    const nr: c_int = if (!direct) 4 else if (m <= 4) 1 else 2;
    const sgs: c_int = if (!direct) 8 else if (m <= 4) 2 else 8;
    return .{ .kind = if (direct) .gemv else .staged, .dtype = dtype, .m = m, .k = k, .tp = split.tp, .parts = split.parts, .nr = nr, .sgs = sgs, .tiles = if (direct) 0 else 1, .vsb = @bitCast(roundedTo(dtype, split.v_scale)) };
}

/// `v` as `mlx_astype` would store it in `dtype`, widened back to f32.
fn roundedTo(dtype: mlx.mlx_dtype, v: f32) f32 {
    return switch (dtype) {
        .bfloat16 => bfToF32(bf16Rne(v)),
        .float16 => @floatCast(@as(f16, @floatCast(v))),
        else => v,
    };
}

/// `out[p] = x @ W_p^T` for each output of `split`, shaped `x.shape[:-1] + [rows_p]`.
/// Caller frees `out[0..split.outputs()]`.
pub fn project(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    split: RowSplit,
    out: []mlx.mlx_array,
) !void {
    return projectRoute(s, x, w, scales, split, out, false, false);
}

/// `project` for a serving forward: the matrix-unit tile takes the bf16 widths it covers, and wider prefills ride zero-copy INT8 NAX.
pub fn projectServing(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    split: RowSplit,
    out: []mlx.mlx_array,
) !void {
    return projectRoute(s, x, w, scales, split, out, tile_nax and !reference_route, !reference_route);
}

/// `mt` 16-row tiles per threadgroup over `blocks` z blocks, as even as whole tiles allow.
const TilePlan = struct { mt: c_int, blocks: c_int };

fn tilePlan(m: c_int) TilePlan {
    const tiles = @divTrunc(m + 15, 16);
    const blocks = @divTrunc(tiles + TILE_ROW_TILES - 1, TILE_ROW_TILES);
    return .{ .mt = @divTrunc(tiles + blocks - 1, blocks), .blocks = blocks };
}

fn projectRoute(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    split: RowSplit,
    out: []mlx.mlx_array,
    tile: bool,
    int8_prefill: bool,
) !void {
    const k = try checkWeight(s, w, scales, split, out.len);
    @memset(out[0..split.outputs()], .{});
    errdefer freeOutputs(out[0..split.outputs()]);

    const xsh = mlx.getShape(x);
    if (xsh.len == 0 or xsh[xsh.len - 1] != k) return error.Fp8ShapeMismatch;
    const x_dtype = mlx.mlx_array_dtype(x);
    if (x_dtype != .bfloat16 and x_dtype != .float16 and x_dtype != .float32) return error.Fp8ActivationDtype;
    var lead: [8]c_int = undefined;
    if (xsh.len > lead.len) return error.Fp8ShapeMismatch;
    var m: c_int = 1;
    for (xsh[0 .. xsh.len - 1], 0..) |d, i| {
        lead[i] = d;
        m *= d;
    }
    if (m <= 0) return error.Fp8ShapeMismatch;

    if (tile and x_dtype == .bfloat16 and tile_min_rows > 0 and m >= tile_min_rows and m <= tile_max_rows) {
        const plan = tilePlan(m);
        var rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_reshape(&rows, x, &[_]c_int{ m, k }, 2, s));
        var padded = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(padded);
        const pad = plan.blocks * plan.mt * 16 - m;
        if (pad > 0) {
            var zero = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(zero);
            try mlx.check(mlx.mlx_zeros(&zero, &[_]c_int{}, 0, x_dtype, s));
            try mlx.check(mlx.mlx_pad(&padded, rows, &[_]c_int{0}, 1, &[_]c_int{0}, 1, &[_]c_int{pad}, 1, zero, "constant", s));
        } else {
            try mlx.check(mlx.mlx_array_set(&padded, rows));
        }
        const key = CfgKey{ .kind = .tile, .dtype = x_dtype, .m = m, .k = k, .tp = split.tp, .parts = split.parts, .nr = plan.mt, .sgs = plan.blocks, .tiles = 0, .vsb = @bitCast(roundedTo(x_dtype, split.v_scale)) };
        var flat: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (&flat) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
        };
        try apply(s, .tile, &.{ padded, w, scales }, key, split, &flat);
        for (0..split.outputs()) |p| {
            lead[xsh.len - 1] = @intCast(split.partRows(p));
            try mlx.check(mlx.mlx_reshape(&out[p], flat[p], &lead, xsh.len, s));
        }
        return;
    }

    if (m <= gemv_max_rows) {
        const key = gemvKey(x_dtype, m, k, split);
        var flat: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        defer for (&flat) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
        };
        try apply(s, key.kind, &.{ x, w, scales }, key, split, &flat);
        for (0..split.outputs()) |p| {
            lead[xsh.len - 1] = @intCast(split.partRows(p));
            try mlx.check(mlx.mlx_reshape(&out[p], flat[p], &lead, xsh.len, s));
        }
        return;
    }

    if (int8_prefill) {
        if (try @import("fp8_int8_nax.zig").projectBlock(s, x, w, scales, split, out)) return;
    }

    var dense: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
    defer for (&dense) |*a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
    };
    try dequantize(s, w, scales, split, &dense);
    for (0..split.outputs()) |p| {
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose(&wt, dense[p], s));
        try mlx.check(mlx.mlx_matmul(&out[p], x, wt, s));
    }
    if (split.outputs() == 3 and split.v_scale != 1.0) {
        const raw = try mlx.newFloat(split.v_scale);
        defer _ = mlx.mlx_array_free(raw);
        var scalar = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scalar);
        try mlx.check(mlx.mlx_astype(&scalar, raw, mlx.mlx_array_dtype(out[2]), s));
        var scaled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&scaled, out[2], scalar, s));
        _ = mlx.mlx_array_free(out[2]);
        out[2] = scaled;
    }
}

/// Each output's rows as dense bf16 `[rows_p, K]`, rounded once from the f32
/// product. Caller frees `out[0..split.outputs()]`.
pub fn dequantize(s: mlx.mlx_stream, w: mlx.mlx_array, scales: mlx.mlx_array, split: RowSplit, out: []mlx.mlx_array) !void {
    const k = try checkWeight(s, w, scales, split, out.len);
    const key = CfgKey{ .kind = .dequant, .dtype = .bfloat16, .m = 0, .k = k, .tp = split.tp, .parts = split.parts, .nr = 0, .sgs = 0, .tiles = 0 };
    try apply(s, .dequant, &.{ w, scales }, key, split, out);
}

/// The dense case: one output, `x @ W^T`.
pub fn linear(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, scales: mlx.mlx_array) !mlx.mlx_array {
    const wsh = mlx.getShape(w);
    if (wsh.len != 2 or wsh[0] <= 0) return error.Fp8ShapeMismatch;
    var out: [1]mlx.mlx_array = .{.{}};
    try project(s, x, w, scales, RowSplit.dense(@intCast(wsh[0])), &out);
    return out[0];
}

/// `linear` for a serving forward (`projectServing`).
pub fn linearServing(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, scales: mlx.mlx_array) !mlx.mlx_array {
    const wsh = mlx.getShape(w);
    if (wsh.len != 2 or wsh[0] <= 0) return error.Fp8ShapeMismatch;
    var out: [1]mlx.mlx_array = .{.{}};
    try projectServing(s, x, w, scales, RowSplit.dense(@intCast(wsh[0])), &out);
    return out[0];
}

const testing = std.testing;

fn e4m3Value(code: u8) f64 {
    const sign: f64 = if (code & 0x80 != 0) -1 else 1;
    const e: i32 = (code >> 3) & 15;
    const m: f64 = @floatFromInt(code & 7);
    if (e == 0) return sign * (m / 8.0) * std.math.pow(f64, 2, -6);
    return sign * (1.0 + m / 8.0) * std.math.pow(f64, 2, @floatFromInt(e - 7));
}

fn bf16Rne(value: f32) u16 {
    const bits: u32 = @bitCast(value);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn bfToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// A synthetic FP8 weight in the source layout, scales in the real range.
const TestWeight = struct {
    codes: []u8,
    scales: []f32,
    n: usize,
    k: usize,
    split: RowSplit,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,

    fn init(alloc: std.mem.Allocator, rnd: std.Random, split: RowSplit, k: usize) !TestWeight {
        const n: usize = split.tp * split.rowsPerRank();
        const srows: usize = split.tp * split.blocksPerRank();
        const codes = try alloc.alloc(u8, n * k);
        for (codes) |*c| {
            c.* = rnd.int(u8);
            if (c.* & 0x7f == 0x7f) c.* ^= 1;
        }
        const scales = try alloc.alloc(f32, srows * (k / BLOCK));
        for (scales) |*v| v.* = 2e-5 + rnd.float(f32) * 1e-3;
        return .{
            .codes = codes,
            .scales = scales,
            .n = n,
            .k = k,
            .split = split,
            .w = try mlx.newData(codes.ptr, &[_]c_int{ @intCast(n), @intCast(k) }, .uint8),
            .sc = try mlx.newData(scales.ptr, &[_]c_int{ @intCast(srows), @intCast(k / BLOCK) }, .float32),
        };
    }

    fn deinit(self: *TestWeight, alloc: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.sc);
        alloc.free(self.codes);
        alloc.free(self.scales);
    }

    fn scaleOf(self: *const TestWeight, row: usize, col: usize) f32 {
        const rpr = self.split.rowsPerRank();
        const rank = row / rpr;
        const srow = rank * self.split.blocksPerRank() + (row - rank * rpr) / BLOCK;
        return self.scales[srow * (self.k / BLOCK) + col / BLOCK];
    }

    /// The source's own weight: the f32 product of code and tile scale.
    fn value(self: *const TestWeight, row: usize, col: usize) f32 {
        return @as(f32, @floatCast(e4m3Value(self.codes[row * self.k + col]))) * self.scaleOf(row, col);
    }

    /// Stored row `row`'s (output, row within output).
    fn destOf(self: *const TestWeight, row: usize) struct { part: usize, row: usize } {
        const rpr = self.split.rowsPerRank();
        const rank = row / rpr;
        var local = row - rank * rpr;
        for (0..3) |p| {
            if (local < self.split.parts[p]) return .{ .part = p, .row = rank * self.split.parts[p] + local };
            local -= self.split.parts[p];
        }
        unreachable;
    }
};

const ErrStats = struct { max: f64 = 0, rms: f64 = 0, max_rel_summands: f64 = 0, ulp_rms: f64 = 0, ulp_max: f64 = 0, finite: bool = true };

/// The bf16 spacing at `v`, the unit a bf16 output's rounding is measured in.
fn bf16Ulp(v: f64) f64 {
    if (v == 0) return 0;
    return std.math.ldexp(@as(f64, 1), std.math.frexp(v).exponent - 8);
}

/// How far the kernel's errors may sit above the reference's, in bf16 ulps of the truth: both round their stores
/// to bf16, and a flipped rounding moves an element by one ulp, an rms by a fraction of it.
const NO_WORSE_RMS_ULPS = 0.1;
const NO_WORSE_MAX_ULPS = 1.0;

fn expectNoWorse(kernel: ErrStats, reference: ErrStats) !void {
    try testing.expect(kernel.rms <= reference.rms + NO_WORSE_RMS_ULPS * kernel.ulp_rms);
    try testing.expect(kernel.max <= reference.max + NO_WORSE_MAX_ULPS * kernel.ulp_max);
}

const DequantRef = struct {
    n: usize,
    k: usize,
    f64_w: []f64,
    bf_f64_w: []f64,

    fn init(alloc: std.mem.Allocator, tw: *const TestWeight) !DequantRef {
        const f64_w = try alloc.alloc(f64, tw.n * tw.k);
        errdefer alloc.free(f64_w);
        const bf_f64_w = try alloc.alloc(f64, tw.n * tw.k);
        errdefer alloc.free(bf_f64_w);
        for (0..tw.n) |row| {
            const base = row * tw.k;
            for (0..tw.k) |j| {
                const sc: f64 = tw.scaleOf(row, j);
                const w = e4m3Value(tw.codes[base + j]) * sc;
                f64_w[base + j] = w;
                bf_f64_w[base + j] = @as(f64, bfToF32(bf16Rne(@floatCast(w))));
            }
        }
        return .{ .n = tw.n, .k = tw.k, .f64_w = f64_w, .bf_f64_w = bf_f64_w };
    }

    fn deinit(self: *const DequantRef, alloc: std.mem.Allocator) void {
        alloc.free(self.f64_w);
        alloc.free(self.bf_f64_w);
    }
};

fn dotTruthVec(x_row: []const f32, w_row: []const f64) struct { truth: f64, summands: f64 } {
    var truth_v: @Vector(8, f64) = @splat(0);
    var sum_v: @Vector(8, f64) = @splat(0);
    var j: usize = 0;
    while (j + 8 <= x_row.len) : (j += 8) {
        const xv32: @Vector(8, f32) = x_row[j..][0..8].*;
        const xv: @Vector(8, f64) = xv32;
        const wv: @Vector(8, f64) = w_row[j..][0..8].*;
        const term = xv * wv;
        truth_v += term;
        sum_v += @abs(term);
    }
    var truth: f64 = @reduce(.Add, truth_v);
    var summands: f64 = @reduce(.Add, sum_v);
    while (j < x_row.len) : (j += 1) {
        const term = @as(f64, x_row[j]) * w_row[j];
        truth += term;
        summands += @abs(term);
    }
    return .{ .truth = truth, .summands = summands };
}

/// Error of `got` (one output's [m, rows] values) against the fp64 truth of the
/// source weights, each element also relative to its sum |w*x|.
fn errStats(tw: *const TestWeight, dq: *const DequantRef, x: []const f32, m: usize, part: usize, got: []const f32) ErrStats {
    var st = ErrStats{};
    var acc: f64 = 0;
    var ulp_sq: f64 = 0;
    var count: usize = 0;
    const rows = tw.split.partRows(part);
    for (0..tw.n) |row| {
        const d = tw.destOf(row);
        if (d.part != part) continue;
        const w_row = dq.f64_w[row * tw.k ..][0..tw.k];
        for (0..m) |mi| {
            const dt = dotTruthVec(x[mi * tw.k ..][0..tw.k], w_row);
            const g: f64 = got[mi * rows + d.row];
            if (!std.math.isFinite(g)) st.finite = false;
            const e = @abs(g - dt.truth);
            st.max = @max(st.max, e);
            if (dt.summands > 0) st.max_rel_summands = @max(st.max_rel_summands, e / dt.summands);
            acc += e * e;
            const u = bf16Ulp(dt.truth);
            ulp_sq += u * u;
            st.ulp_max = @max(st.ulp_max, u);
            count += 1;
        }
    }
    st.rms = @sqrt(acc / @as(f64, @floatFromInt(count)));
    st.ulp_rms = @sqrt(ulp_sq / @as(f64, @floatFromInt(count)));
    return st;
}

fn errStatsPair(tw: *const TestWeight, dq: *const DequantRef, x: []const f32, m: usize, part: usize, got: []const f32, want: []const f32) struct { kern: ErrStats, ref: ErrStats } {
    var ks = ErrStats{};
    var rs = ErrStats{};
    var k_acc: f64 = 0;
    var r_acc: f64 = 0;
    var ulp_sq: f64 = 0;
    var count: usize = 0;
    const rows = tw.split.partRows(part);
    for (0..tw.n) |row| {
        const d = tw.destOf(row);
        if (d.part != part) continue;
        const w_row = dq.f64_w[row * tw.k ..][0..tw.k];
        for (0..m) |mi| {
            const dt = dotTruthVec(x[mi * tw.k ..][0..tw.k], w_row);
            const idx = mi * rows + d.row;
            const g: f64 = got[idx];
            const wv: f64 = want[idx];
            if (!std.math.isFinite(g)) ks.finite = false;
            if (!std.math.isFinite(wv)) rs.finite = false;
            const ke = @abs(g - dt.truth);
            const re = @abs(wv - dt.truth);
            ks.max = @max(ks.max, ke);
            rs.max = @max(rs.max, re);
            if (dt.summands > 0) {
                ks.max_rel_summands = @max(ks.max_rel_summands, ke / dt.summands);
                rs.max_rel_summands = @max(rs.max_rel_summands, re / dt.summands);
            }
            k_acc += ke * ke;
            r_acc += re * re;
            const u = bf16Ulp(dt.truth);
            ulp_sq += u * u;
            ks.ulp_max = @max(ks.ulp_max, u);
            rs.ulp_max = ks.ulp_max;
            count += 1;
        }
    }
    const n_f: f64 = @floatFromInt(count);
    ks.rms = @sqrt(k_acc / n_f);
    rs.rms = @sqrt(r_acc / n_f);
    ks.ulp_rms = @sqrt(ulp_sq / n_f);
    rs.ulp_rms = ks.ulp_rms;
    return .{ .kern = ks, .ref = rs };
}

fn readAs32(alloc: std.mem.Allocator, s: mlx.mlx_stream, arr: mlx.mlx_array) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const n = mlx.mlx_array_size(c);
    const src = mlx.mlx_array_data_float32(c) orelse return error.TestUnreadable;
    return alloc.dupe(f32, src[0..n]);
}

/// Casts and makes contiguous every array in `arrs`, evaluates all of them in a single GPU sync,
/// and returns owned f32 slices in matching order.
fn readAs32Batch(alloc: std.mem.Allocator, s: mlx.mlx_stream, arrs: []const mlx.mlx_array) ![][]f32 {
    const cs = try alloc.alloc(mlx.mlx_array, arrs.len);
    defer alloc.free(cs);
    var made: usize = 0;
    defer for (cs[0..made]) |c| {
        _ = mlx.mlx_array_free(c);
    };
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (arrs) |a| {
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
        var c = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(c);
        try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
        cs[made] = c;
        made += 1;
        try mlx.check(mlx.mlx_vector_array_append_value(vec, c));
    }
    try mlx.check(mlx.mlx_eval(vec));
    const out = try alloc.alloc([]f32, arrs.len);
    var duped: usize = 0;
    errdefer {
        for (out[0..duped]) |sl| alloc.free(sl);
        alloc.free(out);
    }
    for (cs[0..made], 0..) |c, i| {
        const n = mlx.mlx_array_size(c);
        const src = mlx.mlx_array_data_float32(c) orelse return error.TestUnreadable;
        out[i] = try alloc.dupe(f32, src[0..n]);
        duped += 1;
    }
    return out;
}

fn freeF32Batch(alloc: std.mem.Allocator, slices: [][]f32) void {
    for (slices) |sl| alloc.free(sl);
    alloc.free(slices);
}

fn randomX(alloc: std.mem.Allocator, rnd: std.Random, m: usize, k: usize) ![]f32 {
    const x = try alloc.alloc(f32, m * k);
    for (x) |*v| v.* = bfToF32(bf16Rne((rnd.float(f32) - 0.5) * 8.0));
    return x;
}

/// The bf16-dequant route this module replaces: weights rounded to bf16 on
/// the host, uploaded `[N, K]`, and MLX's matmul against the transposed view.
fn bf16Route(alloc: std.mem.Allocator, s: mlx.mlx_stream, tw: *const TestWeight, part: usize, xa: mlx.mlx_array) !mlx.mlx_array {
    const rows = tw.split.partRows(part);
    const bits = try alloc.alloc(u16, rows * tw.k);
    defer alloc.free(bits);
    for (0..tw.n) |row| {
        const d = tw.destOf(row);
        if (d.part != part) continue;
        for (0..tw.k) |j| bits[d.row * tw.k + j] = bf16Rne(tw.value(row, j));
    }
    const wb = try mlx.newData(bits.ptr, &[_]c_int{ @intCast(rows), @intCast(tw.k) }, .bfloat16);
    defer _ = mlx.mlx_array_free(wb);
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, wb, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_matmul(&y, xa, wt, s));
    return y;
}

fn uploadX(s: mlx.mlx_stream, x: []const f32, m: usize, k: usize, dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const a = try mlx.newData(x.ptr, &[_]c_int{ 1, @intCast(m), @intCast(k) }, .float32);
    defer _ = mlx.mlx_array_free(a);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, dtype, s));
    return out;
}

const PARITY_SEEDS = [_]u64{0xF8B10C};

test "fp8 block tile text repeats once per row tile with each $ set to the tile index" {
    try std.testing.expectEqualStrings("c0[0];c1[1];c2[2];c3[3];c4[4];c5[5];c6[6];c7[7];", comptime tileRepeat("c$[$];"));
    try std.testing.expectEqualStrings("x\nx\nx\nx\nx\nx\nx\nx\n", comptime tileRepeat("x\n"));
    try std.testing.expectEqualStrings("01234567", comptime tileRepeat("$"));
}

const PARITY_SPLITS = [_]RowSplit{
    RowSplit.dense(256),
    .{ .tp = 4, .parts = .{ 96, 24, 16 } },
    .{ .tp = 2, .parts = .{ 128, 96, 64 } },
};

test "fp8 block GEMV is no worse than the bf16-dequant route against fp64 truth" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    const split_ms = [_][]const usize{
        &.{ 1, 2, 3, 8, 16 },
        &.{ 1, 3, 16 },
        &.{ 2, 8, 16 },
    };
    for (PARITY_SEEDS) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        for (PARITY_SPLITS, split_ms) |split, ms| {
            var tw = try TestWeight.init(alloc, rnd, split, 512);
            defer tw.deinit(alloc);
            var dq = try DequantRef.init(alloc, &tw);
            defer dq.deinit(alloc);
            for (ms) |m| {
                const x = try randomX(alloc, rnd, m, tw.k);
                defer alloc.free(x);
                const xb = try uploadX(s, x, m, tw.k, .bfloat16);
                defer _ = mlx.mlx_array_free(xb);
                var out: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
                try project(s, xb, tw.w, tw.sc, split, &out);
                defer for (out[0..split.outputs()]) |a| {
                    _ = mlx.mlx_array_free(a);
                };
                for (0..split.outputs()) |p| {
                    try testing.expectEqualSlices(c_int, &[_]c_int{ 1, @intCast(m), @intCast(split.partRows(p)) }, mlx.getShape(out[p]));
                    const got = try readAs32(alloc, s, out[p]);
                    defer alloc.free(got);
                    const ref = try bf16Route(alloc, s, &tw, p, xb);
                    defer _ = mlx.mlx_array_free(ref);
                    const want = try readAs32(alloc, s, ref);
                    defer alloc.free(want);
                    const pair = errStatsPair(&tw, &dq, x, m, p, got, want);
                    try testing.expect(pair.kern.finite and pair.ref.finite);
                    try expectNoWorse(pair.kern, pair.ref);
                }
            }
        }
    }
}

test "fp8 block GEMV in f32 errs by no more than an f32 accumulation over the summands" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    for (PARITY_SEEDS) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        var tw = try TestWeight.init(alloc, rnd, PARITY_SPLITS[1], 1024);
        defer tw.deinit(alloc);
        var dq = try DequantRef.init(alloc, &tw);
        defer dq.deinit(alloc);
        for ([_]usize{ 1, 4, 16 }) |m| {
            const x = try randomX(alloc, rnd, m, tw.k);
            defer alloc.free(x);
            const xf = try uploadX(s, x, m, tw.k, .float32);
            defer _ = mlx.mlx_array_free(xf);
            var out: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            try project(s, xf, tw.w, tw.sc, tw.split, &out);
            defer for (out) |a| {
                _ = mlx.mlx_array_free(a);
            };
            const ceiling = @as(f64, @floatFromInt(tw.k + 2)) * std.math.pow(f64, 2, -24);
            for (0..3) |p| {
                const got = try readAs32(alloc, s, out[p]);
                defer alloc.free(got);
                const st = errStats(&tw, &dq, x, m, p, got);
                try testing.expect(st.finite);
                try testing.expect(st.max_rel_summands <= ceiling);
            }
        }
    }
}

/// bf16 activations at a trunk input's spread: a normed body with a few outlier channels.
fn outlierX(alloc: std.mem.Allocator, rnd: std.Random, m: usize, k: usize) ![]f32 {
    const x = try randomX(alloc, rnd, m, k);
    for (x, 0..) |*v, i| {
        if ((i % k) % 97 == 5) v.* = bfToF32(bf16Rne(v.* * 48.0));
    }
    return x;
}

fn naxForTest() bool {
    return mlx.streamIsGpu(mlx.gpuStream()) and nax_gate.verifyQmmNaxAvailable();
}

test "fp8 block serving tile stays within bf16 rounding plus an f32 sum over the dequant route's weights" {
    if (!naxForTest()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const armed = tile_nax;
    defer tile_nax = armed;
    tile_nax = true;
    const armed_max = tile_max_rows;
    defer tile_max_rows = armed_max;
    tile_max_rows = 1 << 20;
    const alloc = testing.allocator;
    const split_ms = [_][]const usize{
        &.{ 17, 40, 128, 300 },
        &.{ 17, 300 },
        &.{ 40, 128 },
    };
    for (PARITY_SEEDS) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        for (PARITY_SPLITS, split_ms) |split, ms| {
            var tw = try TestWeight.init(alloc, rnd, split, 1024);
            defer tw.deinit(alloc);
            var dq = try DequantRef.init(alloc, &tw);
            defer dq.deinit(alloc);
            var max_m: usize = 0;
            for (ms) |m| max_m = @max(max_m, m);
            const x_full = try outlierX(alloc, rnd, max_m, tw.k);
            defer alloc.free(x_full);
            const xb_full = try uploadX(s, x_full, max_m, tw.k, .bfloat16);
            defer _ = mlx.mlx_array_free(xb_full);

            const n_parts = split.outputs();
            var outs_buf: [12]mlx.mlx_array = undefined;
            var n_outs: usize = 0;
            defer for (outs_buf[0..n_outs]) |a| {
                _ = mlx.mlx_array_free(a);
            };
            // A partial tile, one full row block, and three blocks of seven tiles.
            for (ms) |m| {
                var xb = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(xb);
                try mlx.check(mlx.mlx_slice(&xb, xb_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(m), @intCast(tw.k) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                const slot = &kernels[@backingInt(Kind.tile)][@intFromBool(n_parts == 3)];
                slot.engaged = false;
                var out: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
                try projectServing(s, xb, tw.w, tw.sc, split, &out);
                try testing.expect(slot.engaged);
                for (0..n_parts) |p| {
                    try testing.expectEqualSlices(c_int, &[_]c_int{ 1, @intCast(m), @intCast(split.partRows(p)) }, mlx.getShape(out[p]));
                    outs_buf[n_outs] = out[p];
                    n_outs += 1;
                }
            }
            const gots = try readAs32Batch(alloc, s, outs_buf[0..n_outs]);
            defer freeF32Batch(alloc, gots);

            // Compute fp64 truth once for max_m rows (prefix-shared across all ms) and check every (m, part, row, mi).
            const TruthCell = struct { truth: f64, summands: f64 };
            const truth_tbl = try alloc.alloc(TruthCell, tw.n * max_m);
            defer alloc.free(truth_tbl);
            for (0..tw.n) |row| {
                const w_row = dq.bf_f64_w[row * tw.k ..][0..tw.k];
                for (0..max_m) |mi| {
                    const dt = dotTruthVec(x_full[mi * tw.k ..][0..tw.k], w_row);
                    truth_tbl[row * max_m + mi] = .{ .truth = dt.truth, .summands = dt.summands };
                }
            }
            const f32_sum = @as(f64, @floatFromInt(tw.k + 2)) * std.math.pow(f64, 2, -24);
            const bf_eps = std.math.pow(f64, 2, -8);
            var idx: usize = 0;
            for (ms) |m| {
                for (0..n_parts) |p| {
                    const rows = split.partRows(p);
                    const got = gots[idx];
                    idx += 1;
                    for (0..tw.n) |row| {
                        const d = tw.destOf(row);
                        if (d.part != p) continue;
                        for (0..m) |mi| {
                            const dt = truth_tbl[row * max_m + mi];
                            const g: f64 = got[mi * rows + d.row];
                            try testing.expect(std.math.isFinite(g));
                            try testing.expect(@abs(g - dt.truth) <= bf_eps * @abs(dt.truth) + f32_sum * dt.summands);
                        }
                    }
                }
            }
        }
    }
}

test "fp8 block serving builds at every width when the scales array is small enough for MLX's constant space" {
    if (!naxForTest()) return error.SkipZigTest;
    const fp8_int8_nax = @import("fp8_int8_nax.zig");
    const s = mlx.gpuStream();
    const armed = tile_nax;
    defer tile_nax = armed;
    tile_nax = true;
    const armed_int8 = fp8_int8_nax.block_override;
    defer fp8_int8_nax.block_override = armed_int8;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xC0457);
    const rnd = prng.random();
    // MLX binds an input of fewer than 8 elements as `constant`; K = 128 gives one scale per 128-row block.
    const row_ms = [_][]const usize{
        &.{ 1, 20 },
        &.{ 1, 9, 64, 129 },
        &.{ 8, 20, 100, 128 },
    };
    const bar = std.math.pow(f64, 2, -7);
    for ([_]u32{ 128, 128 * 7, 128 * 8 }, row_ms) |rows, ms| {
        var tw = try TestWeight.init(alloc, rnd, RowSplit.dense(rows), 128);
        defer tw.deinit(alloc);
        var dq = try DequantRef.init(alloc, &tw);
        defer dq.deinit(alloc);
        var max_m: usize = 0;
        for (ms) |m| max_m = @max(max_m, m);
        const x_full = try outlierX(alloc, rnd, max_m, tw.k);
        defer alloc.free(x_full);
        const xb_full = try uploadX(s, x_full, max_m, tw.k, .bfloat16);
        defer _ = mlx.mlx_array_free(xb_full);

        var outs_buf: [8]mlx.mlx_array = undefined;
        var out_ms: [8]usize = undefined;
        var out_check_bar: [8]bool = undefined;
        var n_outs: usize = 0;
        defer for (outs_buf[0..n_outs]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (ms) |m| {
            var xb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xb);
            try mlx.check(mlx.mlx_slice(&xb, xb_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(m), @intCast(tw.k) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            fp8_int8_nax.block_override = false;
            var out: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            try projectServing(s, xb, tw.w, tw.sc, tw.split, &out);
            outs_buf[n_outs] = out[0];
            out_ms[n_outs] = m;
            out_check_bar[n_outs] = true;
            n_outs += 1;

            if (m > @as(usize, @intCast(tile_max_rows))) {
                fp8_int8_nax.block_override = true;
                var out_int8: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
                try projectServing(s, xb, tw.w, tw.sc, tw.split, &out_int8);
                outs_buf[n_outs] = out_int8[0];
                out_ms[n_outs] = m;
                out_check_bar[n_outs] = false;
                n_outs += 1;
            }
        }
        const gots = try readAs32Batch(alloc, s, outs_buf[0..n_outs]);
        defer freeF32Batch(alloc, gots);
        for (0..n_outs) |i| {
            const st = errStats(&tw, &dq, x_full[0 .. out_ms[i] * tw.k], out_ms[i], 0, gots[i]);
            // A bf16 weight rounding and a bf16 output rounding per term, whichever bf16 route the width takes.
            try testing.expect(st.finite);
            if (out_check_bar[i]) try testing.expect(st.max_rel_summands <= bar);
        }
    }
}

test "fp8 block serving tile scales V as the composed multiply rounds it" {
    if (!naxForTest()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const armed = tile_nax;
    defer tile_nax = armed;
    tile_nax = true;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7A11E);
    const rnd = prng.random();
    var tw = try TestWeight.init(alloc, rnd, PARITY_SPLITS[1], 512);
    defer tw.deinit(alloc);
    const x = try outlierX(alloc, rnd, 33, tw.k);
    defer alloc.free(x);
    const xb = try uploadX(s, x, 33, tw.k, .bfloat16);
    defer _ = mlx.mlx_array_free(xb);
    var plain: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
    try projectServing(s, xb, tw.w, tw.sc, tw.split, &plain);
    defer for (plain) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var split = tw.split;
    split.v_scale = 0.0883883;
    var scaled: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
    try projectServing(s, xb, tw.w, tw.sc, split, &scaled);
    defer for (scaled) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const factor = roundedTo(.bfloat16, split.v_scale);
    for (0..3) |p| {
        try mlx.check(mlx.mlx_array_eval(plain[p]));
        try mlx.check(mlx.mlx_array_eval(scaled[p]));
        const n = mlx.mlx_array_size(plain[p]);
        const a = (mlx.mlx_array_data_bfloat16(plain[p]) orelse return error.TestUnreadable)[0..n];
        const b = (mlx.mlx_array_data_bfloat16(scaled[p]) orelse return error.TestUnreadable)[0..n];
        for (a, b) |u, v| try testing.expectEqual(if (p == 2) bf16Rne(bfToF32(u) * factor) else u, v);
    }
}

test "fp8 block serving widths outside the tile, and every width under the reference route, keep project's bytes" {
    if (!naxForTest()) return error.SkipZigTest;
    const fp8_int8_nax = @import("fp8_int8_nax.zig");
    const s = mlx.gpuStream();
    const armed = tile_nax;
    defer tile_nax = armed;
    tile_nax = true;
    const armed_int8 = fp8_int8_nax.block_override;
    const saved_max_m = fp8_int8_nax.block_max_m;
    defer {
        fp8_int8_nax.block_override = armed_int8;
        fp8_int8_nax.block_max_m = saved_max_m;
    }
    fp8_int8_nax.block_max_m = 256;
    defer reference_route = false;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x0EF);
    const rnd = prng.random();
    var tw = try TestWeight.init(alloc, rnd, PARITY_SPLITS[2], 512);
    defer tw.deinit(alloc);
    const cases = [_]struct { m: usize, reference: bool, int8_override: ?bool = null }{
        .{ .m = @intCast(tile_min_rows - 1), .reference = false },
        .{ .m = 257, .reference = false },
        .{ .m = @intCast(tile_max_rows + 1), .reference = false, .int8_override = false },
        .{ .m = @intCast(tile_min_rows), .reference = true },
        .{ .m = 64, .reference = true },
        .{ .m = @intCast(tile_max_rows), .reference = true },
        .{ .m = @intCast(tile_max_rows + 1), .reference = true },
    };
    for (cases) |c| {
        reference_route = c.reference;
        fp8_int8_nax.block_override = c.int8_override;
        const x = try outlierX(alloc, rnd, c.m, tw.k);
        defer alloc.free(x);
        const xb = try uploadX(s, x, c.m, tw.k, .bfloat16);
        defer _ = mlx.mlx_array_free(xb);
        var served: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        try projectServing(s, xb, tw.w, tw.sc, tw.split, &served);
        defer for (served) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var plain: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        try project(s, xb, tw.w, tw.sc, tw.split, &plain);
        defer for (plain) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (0..3) |p| {
            try mlx.check(mlx.mlx_array_eval(served[p]));
            try mlx.check(mlx.mlx_array_eval(plain[p]));
            const n = mlx.mlx_array_size(plain[p]);
            try testing.expectEqualSlices(u16, (mlx.mlx_array_data_bfloat16(plain[p]) orelse return error.TestUnreadable)[0..n], (mlx.mlx_array_data_bfloat16(served[p]) orelse return error.TestUnreadable)[0..n]);
        }
    }
}

test "fp8 block dequant writes the bf16 route's bytes for every code" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xDE0A7);
    const rnd = prng.random();
    const split = RowSplit{ .tp = 2, .parts = .{ 128, 96, 64 } };
    var tw = try TestWeight.init(alloc, rnd, split, 256);
    defer tw.deinit(alloc);
    // Every finite code, both signs, in every scale tile.
    for (tw.codes, 0..) |*c, i| {
        c.* = @truncate(i *% 7);
        if (c.* & 0x7f == 0x7f) c.* ^= 1;
    }
    const w = mlx.mlx_array_new_data(tw.codes.ptr, &[_]c_int{ @intCast(tw.n), @intCast(tw.k) }, 2, .uint8);
    defer _ = mlx.mlx_array_free(w);
    var out: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
    try dequantize(s, w, tw.sc, split, &out);
    defer for (out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var views: [3][]const u16 = undefined;
    for (out, 0..) |a, p| {
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(a));
        try mlx.check(mlx.mlx_array_eval(a));
        views[p] = (mlx.mlx_array_data_bfloat16(a) orelse return error.TestUnreadable)[0 .. split.partRows(p) * tw.k];
    }
    for (0..tw.n) |row| {
        const d = tw.destOf(row);
        for (0..tw.k) |j| try testing.expectEqual(bf16Rne(tw.value(row, j)), views[d.part][d.row * tw.k + j]);
    }
}

test "fp8 block QKV split routes rank-local rows and their partial tiles" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    for ([_]u32{ 4, 8 }) |tp| {
        const q_per = 128;
        const k_per = 96;
        const v_per = 64;
        const split = try RowSplit.qkv(q_per * tp, k_per * tp, v_per * tp, tp * 3);
        try testing.expectEqual(tp, split.tp);
        const k: usize = 128;
        const n: usize = tp * (q_per + k_per + v_per);
        const codes = try alloc.alloc(u8, n * k);
        defer alloc.free(codes);
        @memset(codes, 0x38);
        var scales: [24]f32 = undefined;
        for (&scales, 0..) |*v, i| v.* = @floatFromInt(i + 1);
        const w = mlx.mlx_array_new_data(codes.ptr, &[_]c_int{ @intCast(n), @intCast(k) }, 2, .uint8);
        defer _ = mlx.mlx_array_free(w);
        const sc = mlx.mlx_array_new_data(&scales, &[_]c_int{ @intCast(tp * 3), 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(sc);
        // One GEMV width and one dequant width; x = ones makes each output
        // 128 * (its row's tile scale).
        for ([_]usize{ 1, 24 }) |m| {
            const ones = try alloc.alloc(f32, m * k);
            defer alloc.free(ones);
            @memset(ones, 1.0);
            const xb = try uploadX(s, ones, m, k, .bfloat16);
            defer _ = mlx.mlx_array_free(xb);
            var out: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            try project(s, xb, w, sc, split, &out);
            defer for (out) |a| {
                _ = mlx.mlx_array_free(a);
            };
            const parts = [_][]const f32{
                try readAs32(alloc, s, out[0]),
                try readAs32(alloc, s, out[1]),
                try readAs32(alloc, s, out[2]),
            };
            defer for (parts) |p| alloc.free(p);
            const last = m - 1;
            for (0..tp) |rank| {
                const tile: f32 = @floatFromInt(rank * 3);
                for (0..q_per) |r| try testing.expectEqual(128 * (tile + 1), parts[0][last * tp * q_per + rank * q_per + r]);
                for (0..k_per) |r| try testing.expectEqual(128 * (tile + 2), parts[1][last * tp * k_per + rank * k_per + r]);
                for (0..v_per) |r| {
                    const want: f32 = if (r < 32) tile + 2 else tile + 3;
                    try testing.expectEqual(128 * want, parts[2][last * tp * v_per + rank * v_per + r]);
                }
            }
        }
    }
}

test "fp8 block QKV folds the value scale into V as the composed multiply rounds it" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7A1E);
    const rnd = prng.random();
    var tw = try TestWeight.init(alloc, rnd, PARITY_SPLITS[1], 512);
    defer tw.deinit(alloc);
    var scaled_split = tw.split;
    scaled_split.v_scale = 0.707;
    const raw = mlx.mlx_array_new_float(0.707);
    defer _ = mlx.mlx_array_free(raw);
    const x_full = try randomX(alloc, rnd, 24, tw.k);
    defer alloc.free(x_full);

    // Enqueue all (m, dt) pairs and evaluate all 90 outputs in one GPU sync.
    var pairs_buf: [5 * 3 * 6]mlx.mlx_array = undefined;
    var n_arrs: usize = 0;
    defer for (pairs_buf[0..n_arrs]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    // The direct GEMV, the staged GEMV and the dequant route.
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
        const xa_full = try uploadX(s, x_full, 24, tw.k, dt);
        defer _ = mlx.mlx_array_free(xa_full);
        for ([_]usize{ 1, 3, 8, 16, 24 }) |m| {
            var xa = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xa);
            try mlx.check(mlx.mlx_slice(&xa, xa_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(m), @intCast(tw.k) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var plain: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            try project(s, xa, tw.w, tw.sc, tw.split, &plain);
            var folded: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            errdefer for (plain) |a| {
                _ = mlx.mlx_array_free(a);
            };
            try project(s, xa, tw.w, tw.sc, scaled_split, &folded);
            errdefer for (folded) |a| {
                _ = mlx.mlx_array_free(a);
            };
            var scalar = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scalar);
            try mlx.check(mlx.mlx_astype(&scalar, raw, mlx.mlx_array_dtype(plain[2]), s));
            var composed = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(composed);
            try mlx.check(mlx.mlx_multiply(&composed, plain[2], scalar, s));
            try testing.expectEqual(mlx.mlx_array_dtype(plain[2]), mlx.mlx_array_dtype(folded[2]));
            _ = mlx.mlx_array_free(plain[2]);
            pairs_buf[n_arrs] = plain[0];
            pairs_buf[n_arrs + 1] = folded[0];
            pairs_buf[n_arrs + 2] = plain[1];
            pairs_buf[n_arrs + 3] = folded[1];
            pairs_buf[n_arrs + 4] = composed;
            pairs_buf[n_arrs + 5] = folded[2];
            n_arrs += 6;
        }
    }
    const vals = try readAs32Batch(alloc, s, pairs_buf[0..n_arrs]);
    defer freeF32Batch(alloc, vals);
    var i: usize = 0;
    while (i < n_arrs) : (i += 2) {
        try testing.expectEqualSlices(f32, vals[i], vals[i + 1]);
    }
}

fn gpuRandomFp8(s: mlx.mlx_stream, split: RowSplit, k: c_int, seed: u64) !struct { w: mlx.mlx_array, sc: mlx.mlx_array } {
    const n: c_int = @intCast(split.tp * split.rowsPerRank());
    const srows: c_int = @intCast(split.tp * split.blocksPerRank());
    var k0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k0);
    try mlx.check(mlx.mlx_random_key(&k0, seed));
    var k1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k1);
    try mlx.check(mlx.mlx_random_key(&k1, seed + 1));
    // Codes 0..253 skip both NaN encodings (0x7f, 0xff).
    var bits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bits);
    const lo = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(lo);
    const hi = try mlx.newInt(254);
    defer _ = mlx.mlx_array_free(hi);
    try mlx.check(mlx.mlx_random_randint(&bits, lo, hi, &[_]c_int{ n, k }, 2, .int32, k0, s));
    const nan_lo = try mlx.newInt(0x7f);
    defer _ = mlx.mlx_array_free(nan_lo);
    var is_nan = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(is_nan);
    try mlx.check(mlx.mlx_equal(&is_nan, bits, nan_lo, s));
    const zero = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(zero);
    var fixed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fixed);
    try mlx.check(mlx.mlx_where(&fixed, is_nan, zero, bits, s));
    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_astype(&w, fixed, .uint8, s));
    const s_lo = try mlx.newFloat(2e-5);
    defer _ = mlx.mlx_array_free(s_lo);
    const s_hi = try mlx.newFloat(1e-3);
    defer _ = mlx.mlx_array_free(s_hi);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_random_uniform(&u, s_lo, s_hi, &[_]c_int{ srows, @divExact(k, 128) }, 2, .float32, k1, s));
    var sc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_contiguous(&sc, u, false, s));
    try mlx.check(mlx.mlx_array_eval(w));
    try mlx.check(mlx.mlx_array_eval(sc));
    return .{ .w = w, .sc = sc };
}

test "fp8 block direct GEMV keeps each row's one-row arithmetic up to 8 rows at MiMo's trunk shapes" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = testing.allocator;
    const shapes = [_]struct { split: RowSplit, k: c_int }{
        .{ .split = .{ .tp = 4, .parts = .{ 3072, 192, 128 }, .v_scale = 0.707 }, .k = 4096 },
        .{ .split = .{ .tp = 4, .parts = .{ 3072, 384, 256 }, .v_scale = 0.707 }, .k = 4096 },
        .{ .split = RowSplit.dense(16384), .k = 4096 },
        .{ .split = RowSplit.dense(4096), .k = 16384 },
    };
    const row_sets = [_][]const usize{
        &.{ 2, 3, 5, 8 },
        &.{ 2, 4, 8 },
        &.{ 2, 6, 8 },
        &.{ 2, 7, 8 },
    };
    for (shapes, 0..) |shape, si| {
        const tw = try gpuRandomFp8(s, shape.split, shape.k, 0xD1EC7 + si);
        defer _ = mlx.mlx_array_free(tw.w);
        defer _ = mlx.mlx_array_free(tw.sc);
        var prng = std.Random.DefaultPrng.init(0x8F0 + si);
        const x = try randomX(alloc, prng.random(), 8, @intCast(shape.k));
        defer alloc.free(x);
        const x_full = try uploadX(s, x, 8, @intCast(shape.k), .bfloat16);
        defer _ = mlx.mlx_array_free(x_full);

        const n_parts = shape.split.outputs();
        var ones_arr: [8][3]mlx.mlx_array = undefined;
        var ones_made: usize = 0;
        defer for (0..ones_made) |r| {
            for (0..n_parts) |p| _ = mlx.mlx_array_free(ones_arr[r][p]);
        };
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);

        for (0..8) |r| {
            var x1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x1);
            try mlx.check(mlx.mlx_slice(&x1, x_full, &[_]c_int{ 0, @intCast(r), 0 }, 3, &[_]c_int{ 1, @intCast(r + 1), shape.k }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var one: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            try project(s, x1, tw.w, tw.sc, shape.split, &one);
            for (0..n_parts) |p| {
                ones_arr[r][p] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_contiguous(&ones_arr[r][p], one[p], false, s));
                _ = mlx.mlx_array_free(one[p]);
                try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, ones_arr[r][p]));
            }
            ones_made += 1;
        }
        var wides_arr: [4][3]mlx.mlx_array = undefined;
        var wides_made: usize = 0;
        defer for (0..wides_made) |wi| {
            for (0..n_parts) |p| _ = mlx.mlx_array_free(wides_arr[wi][p]);
        };
        for (row_sets[si], 0..) |rows, wi| {
            var xb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xb);
            try mlx.check(mlx.mlx_slice(&xb, x_full, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(rows), shape.k }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try testing.expectEqual(Kind.gemv, gemvKey(.bfloat16, @intCast(rows), shape.k, shape.split).kind);
            var wide: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            try project(s, xb, tw.w, tw.sc, shape.split, &wide);
            for (0..n_parts) |p| {
                wides_arr[wi][p] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_contiguous(&wides_arr[wi][p], wide[p], false, s));
                _ = mlx.mlx_array_free(wide[p]);
                try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, wides_arr[wi][p]));
            }
            wides_made += 1;
        }
        try mlx.check(mlx.mlx_eval(eval_vec));
        for (row_sets[si], 0..) |rows, wi| {
            for (0..n_parts) |p| {
                const n = shape.split.partRows(p);
                const got = (mlx.mlx_array_data_bfloat16(wides_arr[wi][p]) orelse return error.TestUnreadable)[0 .. rows * n];
                for (0..rows) |r| {
                    const want = (mlx.mlx_array_data_bfloat16(ones_arr[r][p]) orelse return error.TestUnreadable)[0..n];
                    try testing.expectEqualSlices(u16, want, got[r * n .. (r + 1) * n]);
                }
            }
        }
    }
}

test "fp8 block refuses weights outside its contract by name" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const codes: [128 * 128]u8 = @splat(0x38);
    const w = mlx.mlx_array_new_data(&codes, &[_]c_int{ 128, 128 }, 2, .uint8);
    defer _ = mlx.mlx_array_free(w);
    const one = [_]f32{1};
    const sc = mlx.mlx_array_new_data(&one, &[_]c_int{ 1, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(sc);
    const xs: [128]f32 = @splat(1);
    const x = mlx.mlx_array_new_data(&xs, &[_]c_int{ 1, 128 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x);
    var out: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
    try expectError(error.Fp8WeightNotU8, project(s, x, sc, sc, RowSplit.dense(128), &out));
    try expectError(error.Fp8ShapeMismatch, project(s, x, w, sc, RowSplit.dense(64), &out));
    try expectError(error.Fp8ScaleGridMismatch, project(s, x, w, sc, .{ .tp = 2, .parts = .{ 32, 16, 16 } }, &out));
    try expectError(error.InvalidQkvGeometry, RowSplit.qkv(128, 96, 64, 5));
    const xw = mlx.mlx_array_new_data(&xs, &[_]c_int{ 2, 64 }, 2, .float32);
    defer _ = mlx.mlx_array_free(xw);
    try expectError(error.Fp8ShapeMismatch, project(s, xw, w, sc, RowSplit.dense(128), &out));
}
