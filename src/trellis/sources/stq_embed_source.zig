//! Pure Metal source templates & kernel names for `stq_embed.zig`. Zero `tensor_host` imports.

/// Canonical shared metallib kernel names (single set across all archs, eliminating per-arch duplicate PSOs).
pub const COLS_KERNEL_NAME: [:0]const u8 = "sushi_trellis_stq_embed_cols";
pub const ROWS_KERNEL_NAME: [:0]const u8 = "sushi_trellis_stq_embed_rows";
pub const ROW_FROM_ID_KERNEL_NAME: [:0]const u8 = "sushi_trellis_stq_embed_row_from_id";

/// `hadamard128` down a column: each output `c` the sum over `k` ascending of `had[k][c] · v[k]`, one product then
/// one add a term. Thread (c, o, ch) writes block `o / 128`'s row `ch · 128 + c` at column `o % 128`.
pub const COLS_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint c = thread_position_in_grid.x, o = thread_position_in_grid.y, ch = thread_position_in_grid.z;
    \\const device half *col = d + (size_t)o * uint(DIM) + ch * 128u;
    \\float acc = 0.0f;
    \\for (uint k = 0; k < 128u; ++k) acc = acc + had[k * 128u + c] * float(col[k]);
    \\x[((size_t)(o / 128u) * uint(DIM) + ch * 128u + c) * 128u + o % 128u] = acc;
;

/// `hadamard128` along a row at the token's column, then the row's `suh` times the column's `svh`.
pub const ROWS_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint i = thread_position_in_grid.x, t = thread_position_in_grid.y;
    \\if (i >= uint(DIM)) return;
    \\const uint slot = uint(sel[2u * t]), id = uint(sel[2u * t + 1u]), col = id % 128u;
    \\const device float *row = x + ((size_t)slot * uint(DIM) + i) * 128u;
    \\float acc = 0.0f;
    \\for (uint k = 0; k < 128u; ++k) acc = acc + had[k * 128u + col] * row[k];
    \\e[(size_t)t * uint(DIM) + i] = acc * (float(suh[i]) * float(svh[id]));
;

/// Fused small-batch Hadamard-128 (`rowFromId` and `Gather.rows` for `ids.len <= 32`): computes the row Hadamard
/// along `o = 0..127` for each token's column `col = id % 128` first, then the column Hadamard down `k = 0..127`,
/// using `popcount` signs in registers (`row = threadgroup_position_in_grid.y`, 1 decoded 128-row block per token).
/// `grid.y = 1` is the single-token `rowFromId` case. Eliminates `had_table` upload, `stq_embed_cols`, and permute.
pub const ROW_FROM_ID_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint ch = threadgroup_position_in_grid.x;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint id = uint(id_arr[row]);
    \\const uint col = id % 128u;
    \\constexpr float HSCALE = 0.08838834764831845f;
    \\threadgroup float tmp[128];
    \\{
    \\  const uint k = tid;
    \\  float acc = 0.0f;
    \\  const device half *col_ptr = d + (size_t)row * 128u * uint(DIM) + ch * 128u + k;
    \\  for (uint o = 0u; o < 128u; ++o) {
    \\    const float h = ((metal::popcount(o & col) & 1u) ? -HSCALE : HSCALE);
    \\    acc = acc + h * float(col_ptr[size_t(o) * uint(DIM)]);
    \\  }
    \\  tmp[k] = acc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\{
    \\  const uint c = tid;
    \\  float acc = 0.0f;
    \\  for (uint k = 0u; k < 128u; ++k) {
    \\    const float h = ((metal::popcount(k & c) & 1u) ? -HSCALE : HSCALE);
    \\    acc = acc + h * tmp[k];
    \\  }
    \\  const uint i = ch * 128u + c;
    \\  e[(size_t)row * uint(DIM) + i] = acc * (float(suh[i]) * float(svh[id]));
    \\}
;
