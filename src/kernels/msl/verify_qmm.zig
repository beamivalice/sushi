//! Speculative verification quantized matmul MSL kernel sources (src/verify_qmm.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.
const std = @import("std");

pub fn vqmmAccLines(a: std.mem.Allocator, m: usize, j: usize, idx: []const u8) std.mem.Allocator.Error![]const u8 {
    var out: []const u8 = "";
    for (0..m) |r| {
        out = try vqmmCat(a, out, try std.fmt.allocPrint(a, "        acc[{d}] += float(v{d}[{s}]) * wv;\n", .{ j * m + r, r, idx }));
    }
    return out;
}
pub fn vqmmColumnLoad(a: std.mem.Allocator, j: usize) std.mem.Allocator.Error![]const u8 {
    return std.fmt.allocPrint(a,
        \\  uint32_t p{d}; ulong r{d}; uint32_t a{d}0; uint32_t a{d}1;
        \\  if constexpr (BITS == 4) {{ p{d} = w_q[(n0 + {d}) * K_by_p + pack]; }}
        \\  else {{
        \\    const device uchar* wp = ((const device uchar*)w_q) + (n0 + {d}) * K_bytes + pack * BITS;
        \\    if constexpr (BITS == 8) {{
        \\      const device uint* wu = (const device uint*)wp;
        \\      r{d} = ulong(wu[0]) | (ulong(wu[1]) << 32);
        \\    }} else if constexpr (BITS == 5) {{
        \\      r{d} = ulong(wp[0]) | (ulong(wp[1]) << 8) | (ulong(wp[2]) << 16) |
        \\             (ulong(wp[3]) << 24) | (ulong(wp[4]) << 32);
        \\    }} else {{
        \\      const device ushort* wh = (const device ushort*)wp;
        \\      uint32_t h0 = uint32_t(wh[0]); uint32_t h1 = uint32_t(wh[1]); uint32_t h2 = uint32_t(wh[2]);
        \\      a{d}0 = h0 | ((h1 & 0xFFu) << 16);
        \\      a{d}1 = (h1 >> 8) | (h2 << 8);
        \\    }}
        \\  }}
        \\
    , .{ j, j, j, j, j, j, j, j, j, j, j });
}
pub fn vqmmColumnChain(a: std.mem.Allocator, m: usize, j: usize) std.mem.Allocator.Error![]const u8 {
    const acc_ki = try vqmmAccLines(a, m, j, "ki");
    const acc_hi = try vqmmAccLines(a, m, j, "4 + ki");
    return std.fmt.allocPrint(a,
        \\  {{
        \\    float sj = s{d}; float bj = b{d};
        \\    if constexpr (BITS == 4) {{
        \\      for (int ki = 0; ki < 8; ++ki) {{
        \\        float wv = float((p{d} >> (ki * 4)) & 0xFu) * sj + bj;
        \\{s}      }}
        \\    }} else if constexpr (BITS == 8) {{
        \\      for (int ki = 0; ki < 8; ++ki) {{
        \\        float wv = float(uint32_t((r{d} >> (ki * 8)) & 0xFFul)) * sj + bj;
        \\{s}      }}
        \\    }} else if constexpr (BITS == 5) {{
        \\      for (int ki = 0; ki < 8; ++ki) {{
        \\        float wv = float(uint32_t((r{d} >> (ki * 5)) & 0x1Ful)) * sj + bj;
        \\{s}      }}
        \\    }} else {{
        \\      for (int ki = 0; ki < 4; ++ki) {{
        \\        float wv = float((a{d}0 >> (ki * 6)) & 0x3Fu) * sj + bj;
        \\{s}      }}
        \\      for (int ki = 0; ki < 4; ++ki) {{
        \\        float wv = float((a{d}1 >> (ki * 6)) & 0x3Fu) * sj + bj;
        \\{s}      }}
        \\    }}
        \\  }}
        \\
    , .{ j, j, j, acc_ki, j, acc_ki, j, acc_ki, j, acc_ki, j, acc_hi });
}
pub fn verifyQmmSource(a: std.mem.Allocator, m: usize, bn: usize) std.mem.Allocator.Error![:0]const u8 {
    const nacc = bn * m;
    var body: []const u8 = "";
    // Row activation loads, all up front.
    for (0..m) |r| {
        body = try vqmmCat(a, body, try std.fmt.allocPrint(a, "  Vec8 v{d} = xv[({d} * K + k_base) / 8];\n", .{ r, r }));
    }
    // Weight handles for the owned columns, then scales/biases.
    for (0..bn) |j| {
        body = try vqmmCat(a, body, try vqmmColumnLoad(a, j));
    }
    for (0..bn) |j| {
        body = try vqmmCat(a, body, try std.fmt.allocPrint(a, "  float s{d} = float(scales[(n0 + {d}) * K_by_gs + gi]); float b{d} = float(biases[(n0 + {d}) * K_by_gs + gi]);\n", .{ j, j, j, j }));
    }
    // One sequential dequant+FMA chain per output column (column-major
    // construction; the interleaved form measurably loses).
    for (0..bn) |j| {
        body = try vqmmCat(a, body, try vqmmColumnChain(a, m, j));
    }
    var acc_init: []const u8 = "";
    for (0..nacc) |i| {
        acc_init = try vqmmCat(a, acc_init, try std.fmt.allocPrint(a, "acc[{d}] = 0.0f; ", .{i}));
    }
    var acc_sum: []const u8 = "";
    for (0..nacc) |i| {
        acc_sum = try vqmmCat(a, acc_sum, try std.fmt.allocPrint(a, "acc[{d}] = simd_sum(acc[{d}]); ", .{ i, i }));
    }
    return std.fmt.allocPrintSentinel(a,
        \\auto part = simdgroup_index_in_threadgroup;
        \\auto lane = thread_index_in_simdgroup;
        \\auto tg_n = threadgroup_position_in_grid.y;
        \\
        \\int K = int(K_size);
        \\int N = int(N_size);
        \\int K_by_p = K / 8;
        \\int K_bytes = (K * BITS) / 8;
        \\int K_by_gs = K / GS;
        \\int per_part = K_by_p / K_PARTS;
        \\int n0 = int(tg_n) * {d};
        \\int p_start = int(part) * per_part;
        \\int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;
        \\
        \\float acc[{d}];
        \\{s}
        \\
        \\using Vec8 = vec<T, 8>;
        \\const device Vec8 *xv = (const device Vec8*)x;
        \\
        \\for (int pack = p_start + int(lane); pack < p_end; pack += 32) {{
        \\  int k_base = pack * 8;
        \\  int gi = k_base / GS;
        \\{s}
        \\}}
        \\
        \\{s}
        \\
        \\threadgroup float partials[K_PARTS * {d}];
        \\if (lane == 0) {{
        \\  _Pragma("unroll")
        \\  for (int i = 0; i < {d}; ++i) {{
        \\    partials[int(part) * {d} + i] = acc[i];
        \\  }}
        \\}}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\if (part == 0) {{
        \\  for (int i = int(lane); i < {d}; i += 32) {{
        \\    float total = 0.0f;
        \\    _Pragma("unroll")
        \\    for (int p = 0; p < K_PARTS; ++p) {{
        \\      total += partials[p * {d} + i];
        \\    }}
        \\    int j = i / {d};
        \\    int row = i - j * {d};
        \\    y[row * N + n0 + j] = T(total);
        \\  }}
        \\}}
    , .{ bn, nacc, acc_init, body, acc_sum, nacc, nacc, nacc, nacc, nacc, m, m }, 0);
}
pub fn verifyQmmMsgSource(a: std.mem.Allocator, m: usize, bn: usize) std.mem.Allocator.Error![:0]const u8 {
    const nacc = bn * m;
    var body: []const u8 = "";
    for (0..m) |r| {
        body = try vqmmCat(a, body, try std.fmt.allocPrint(a, "  Vec8 v{d} = xv[({d} * K + k_base) / 8];\n", .{ r, r }));
    }
    for (0..bn) |j| {
        body = try vqmmCat(a, body, try vqmmColumnLoad(a, j));
    }
    for (0..bn) |j| {
        body = try vqmmCat(a, body, try std.fmt.allocPrint(a, "  float s{d} = float(scales[(n0 + {d}) * K_by_gs + gi]); float b{d} = float(biases[(n0 + {d}) * K_by_gs + gi]);\n", .{ j, j, j, j }));
    }
    for (0..bn) |j| {
        body = try vqmmCat(a, body, try vqmmColumnChain(a, m, j));
    }
    var acc_init: []const u8 = "";
    for (0..nacc) |i| {
        acc_init = try vqmmCat(a, acc_init, try std.fmt.allocPrint(a, "acc[{d}] = 0.0f; ", .{i}));
    }
    var acc_sum: []const u8 = "";
    for (0..nacc) |i| {
        acc_sum = try vqmmCat(a, acc_sum, try std.fmt.allocPrint(a, "acc[{d}] = simd_sum(acc[{d}]); ", .{ i, i }));
    }
    return std.fmt.allocPrintSentinel(a,
        \\auto sg = simdgroup_index_in_threadgroup;
        \\auto lane = thread_index_in_simdgroup;
        \\auto tg_n = threadgroup_position_in_grid.y;
        \\
        \\int K = int(K_size);
        \\int N = int(N_size);
        \\int K_by_p = K / 8;
        \\int K_bytes = (K * BITS) / 8;
        \\int K_by_gs = K / GS;
        \\int n0 = (int(tg_n) * NSG + int(sg)) * {d};
        \\if (n0 + {d} >= N) {{ return; }}
        \\
        \\float acc[{d}];
        \\{s}
        \\
        \\using Vec8 = vec<T, 8>;
        \\const device Vec8 *xv = (const device Vec8*)x;
        \\
        \\for (int pack = int(lane); pack < K_by_p; pack += 32) {{
        \\  int k_base = pack * 8;
        \\  int gi = k_base / GS;
        \\{s}
        \\}}
        \\
        \\{s}
        \\
        \\if (lane < {d}) {{
        \\  int j = int(lane) / {d};
        \\  int row = int(lane) - j * {d};
        \\  y[row * N + n0 + j] = T(acc[int(lane)]);
        \\}}
    , .{ bn, bn - 1, nacc, acc_init, body, acc_sum, nacc, m, m }, 0);
}
pub fn vqmmMsgBn(m: c_int) c_int {
    return if (m <= 6) 4 else 2;
}
pub fn vqmmCat(a: std.mem.Allocator, x: []const u8, y: []const u8) std.mem.Allocator.Error![]const u8 {
    return std.mem.concat(a, u8, &.{ x, y });
}
pub const VQMM_NAX_HEADER: [:0]const u8 =
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\
;
pub const VQMM_NAX_NSG: c_int = 4;
pub const VQMM_NAX_SOURCE: [:0]const u8 =
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\
    \\constexpr int BM = 16;
    \\constexpr int BN = 32;
    \\constexpr int BK = 16;
++ "\nconstexpr int NSG = " ++ std.fmt.comptimePrint("{d}", .{VQMM_NAX_NSG}) ++ ";\n" ++
    \\constexpr int K = KCONST;
    \\constexpr int K_bytes = K * BITS / 8;
    \\constexpr int K_by_gs = K / GS;
    \\constexpr int K_chunk = K / NSG;
    \\
    \\uint tid = thread_position_in_threadgroup.x;
    \\uint sg_id = simdgroup_index_in_threadgroup;
    \\uint lane = thread_index_in_simdgroup;
    \\uint tg_n = threadgroup_position_in_grid.y;
    \\uint m_tile = threadgroup_position_in_grid.z;
    \\int m0 = int(m_tile) * BM;
    \\int N = int(N_size);
    \\int n0 = int(tg_n) * BN;
    \\int k_begin = int(sg_id) * K_chunk;
    \\int k_end = k_begin + K_chunk;
    \\
    \\union TgScratch {
    \\    T B_tile[NSG][BK * BN];
    \\    float partial[NSG][BM * BN];
    \\};
    \\static_assert(sizeof(TgScratch) == 8192, "unexpected NAX scratch size");
    \\threadgroup TgScratch tg;
    \\
    \\constexpr auto desc = matmul2d_descriptor(
    \\    16,
    \\    32,
    \\    16,
    \\    false,
    \\    false,
    \\    false,
    \\    matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, metal::execution_simdgroup> op;
    \\
    \\tensor<device T, dextents<int, 2>, tensor_inline> A(
    \\    (device T*)x + size_t(m0) * size_t(K),
    \\    dextents<int, 2>{K, BM},
    \\    array<int, 2>{1, K});
    \\tensor<threadgroup T, dextents<int, 2>, tensor_inline> B(
    \\    tg.B_tile[sg_id],
    \\    dextents<int, 2>{BN, BK},
    \\    array<int, 2>{1, BN});
    \\
    \\auto ct_c = op.template get_destination_cooperative_tensor<
    \\    tensor<device T, extents<int, 16, 16>, tensor_inline>,
    \\    tensor<threadgroup T, extents<int, 32, 16>, tensor_inline>,
    \\    float>();
    \\_Pragma("unroll")
    \\for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
    \\    ct_c[i] = 0.0f;
    \\}
    \\
    \\int n_global = n0 + int(lane);
    \\for (int k0 = k_begin; k0 < k_end; k0 += BK) {
    \\    const device uchar* wp =
    \\        ((const device uchar*)w_q) + (size_t)n_global * (size_t)K_bytes + (size_t)((k0 * BITS) / 8);
    \\    float scale = float(scales[(size_t)n_global * (size_t)K_by_gs + (size_t)(k0 / GS)]);
    \\    float bias = float(biases[(size_t)n_global * (size_t)K_by_gs + (size_t)(k0 / GS)]);
    \\
    \\    if constexpr (BITS == 3) {
    \\        _Pragma("unroll")
    \\        for (int pack = 0; pack < 2; ++pack) {
    \\            uint32_t p =
    \\                uint32_t(wp[pack * 3 + 0]) |
    \\                (uint32_t(wp[pack * 3 + 1]) << 8) |
    \\                (uint32_t(wp[pack * 3 + 2]) << 16);
    \\            _Pragma("unroll")
    \\            for (int ki = 0; ki < 8; ++ki) {
    \\                uint32_t q = (p >> (ki * 3)) & 0x7u;
    \\                tg.B_tile[sg_id][(pack * 8 + ki) * BN + int(lane)] =
    \\                    T(float(q) * scale + bias);
    \\            }
    \\        }
    \\    } else if constexpr (BITS == 4) {
    \\        _Pragma("unroll")
    \\        for (int pack = 0; pack < 2; ++pack) {
    \\            // uint32 weights, K and k0 multiples of 16: whole words
    \\            // even for views whose base has only four-byte alignment.
    \\            uint32_t p = ((const device uint32_t*)wp)[pack];
    \\            _Pragma("unroll")
    \\            for (int ki = 0; ki < 8; ++ki) {
    \\                uint32_t q = (p >> (ki * 4)) & 0xFu;
    \\                tg.B_tile[sg_id][(pack * 8 + ki) * BN + int(lane)] =
    \\                    T(float(q) * scale + bias);
    \\            }
    \\        }
    \\    } else if constexpr (BITS == 5) {
    \\        _Pragma("unroll")
    \\        for (int pack = 0; pack < 2; ++pack) {
    \\            ulong p =
    \\                ulong(wp[pack * 5 + 0]) |
    \\                (ulong(wp[pack * 5 + 1]) << 8) |
    \\                (ulong(wp[pack * 5 + 2]) << 16) |
    \\                (ulong(wp[pack * 5 + 3]) << 24) |
    \\                (ulong(wp[pack * 5 + 4]) << 32);
    \\            _Pragma("unroll")
    \\            for (int ki = 0; ki < 8; ++ki) {
    \\                uint32_t q = uint32_t((p >> (ki * 5)) & 0x1Ful);
    \\                tg.B_tile[sg_id][(pack * 8 + ki) * BN + int(lane)] =
    \\                    T(float(q) * scale + bias);
    \\            }
    \\        }
    \\    } else if constexpr (BITS == 6) {
    \\        _Pragma("unroll")
    \\        for (int pack = 0; pack < 4; ++pack) {
    \\            uint32_t p =
    \\                uint32_t(wp[pack * 3 + 0]) |
    \\                (uint32_t(wp[pack * 3 + 1]) << 8) |
    \\                (uint32_t(wp[pack * 3 + 2]) << 16);
    \\            _Pragma("unroll")
    \\            for (int ki = 0; ki < 4; ++ki) {
    \\                uint32_t q = (p >> (ki * 6)) & 0x3Fu;
    \\                tg.B_tile[sg_id][(pack * 4 + ki) * BN + int(lane)] =
    \\                    T(float(q) * scale + bias);
    \\            }
    \\        }
    \\    } else {
    \\        static_assert(BITS == 8, "unsupported NAX affine width");
    \\        _Pragma("unroll")
    \\        for (int pack = 0; pack < 4; ++pack) {
    \\            uint32_t p = ((const device uint32_t*)wp)[pack];
    \\            _Pragma("unroll")
    \\            for (int ki = 0; ki < 4; ++ki) {
    \\                uint32_t q = (p >> (ki * 8)) & 0xFFu;
    \\                tg.B_tile[sg_id][(pack * 4 + ki) * BN + int(lane)] =
    \\                    T(float(q) * scale + bias);
    \\            }
    \\        }
    \\    }
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    auto tA = A.template slice<16, 16>(k0, 0);
    \\    auto tB = B.template slice<32, 16>(0, 0);
    \\    op.run(tA, tB, ct_c);
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\
    \\// A partial overlaps other simdgroups' B tiles. Finish all reads first.
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\tensor<threadgroup float, dextents<int, 2>, tensor_inline> C(
    \\    tg.partial[sg_id],
    \\    dextents<int, 2>{BN, BM},
    \\    array<int, 2>{1, BN});
    \\auto tC = C.template slice<32, 16>(0, 0);
    \\ct_c.store(tC);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\for (int off = int(tid); off < BM * BN; off += NSG * 32) {
    \\    float acc01 = tg.partial[0][off] + tg.partial[1][off];
    \\    float acc23 = tg.partial[2][off] + tg.partial[3][off];
    \\    float acc = acc01 + acc23;
    \\    int row = off / BN;
    \\    int col = off - row * BN;
    \\    y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = T(acc);
    \\}
;
