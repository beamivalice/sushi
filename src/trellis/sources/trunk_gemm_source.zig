//! Pure Metal source templates for `trunk_gemm.zig` dense decode kernels. Zero `tensor_host` imports.
const src_f16 = @import("kernels_source_f16.zig");

/// A trellis bank `[G, in/16, out/16, n]` decoded to its f16 weight `[G, out, in]` (`[out, in]` when G == 1):
/// the values the GEMMs' fragment reader hands their MMAs, each at its (bank, output, input) place.
pub const DENSE_SOURCE: [:0]const u8 =
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint OT = uint(ODIM) / 16u;
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint pair = uint(threadgroup_position_in_grid.x) * 4u + uint(simdgroup_index_in_threadgroup);
    \\if (pair >= OT / 2u) return;
    \\const uint tk = uint(threadgroup_position_in_grid.y);
    \\const size_t grp = size_t(threadgroup_position_in_grid.z);
    \\const size_t bank_t = grp * (size_t(IDIM) / 16u) * (size_t)OT * PACKED_W;
    \\const size_t bank_y = grp * (size_t)ODIM * (size_t)IDIM;
    \\const device uint *words = (const device uint *)trellis + bank_t + ((size_t)tk * (size_t)OT + pair * 2u) * PACKED_W;
    \\const nfrag w0 = nax_wfrag_k<N, true>(words, lane);
    \\const nfrag w1 = nax_wfrag_k<N, true>(words + PACKED_W, lane);
    \\const short2 o = nax_origin(lane);
    \\const size_t k = (size_t)tk * 16u + uint(o.x);
    \\const size_t n0 = (size_t)pair * 32u + uint(o.y);
    \\*(device half4 *)(y + bank_y + n0 * IDIM + k) = half4(w0[0], w0[1], w0[2], w0[3]);
    \\*(device half4 *)(y + bank_y + (n0 + 8u) * IDIM + k) = half4(w0[4], w0[5], w0[6], w0[7]);
    \\*(device half4 *)(y + bank_y + (n0 + 16u) * IDIM + k) = half4(w1[0], w1[1], w1[2], w1[3]);
    \\*(device half4 *)(y + bank_y + (n0 + 24u) * IDIM + k) = half4(w1[4], w1[5], w1[6], w1[7]);
;

pub const DENSE_COLUMNS_SOURCE = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(DENSE_SOURCE, "* (size_t)OT * PACKED_W", "* (size_t)OT_STRIDE * PACKED_W"),
    "(size_t)tk * (size_t)OT + pair * 2u",
    "(size_t)tk * (size_t)OT_STRIDE + uint(OT_LO) + pair * 2u",
);

pub const DENSE_FOLD_COLUMNS_SOURCE = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(DENSE_SOURCE, "* (size_t)OT * PACKED_W", "* (OT_STRIDE != 0 ? (size_t)OT_STRIDE : (size_t)(OT)) * PACKED_W"),
    "(size_t)tk * (size_t)OT + pair * 2u",
    "(size_t)tk * (OT_STRIDE != 0 ? (size_t)OT_STRIDE : (size_t)(OT)) + uint(OT_LO) + pair * 2u",
);
