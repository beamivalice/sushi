//! Pure Metal source templates for `shared_trellis.zig`. Zero `tensor_host` imports.
const src_f16 = @import("kernels_source_f16.zig");
const project_rows_source = @import("project_rows_source.zig");

/// The kernels write partials only, so the output type their folded branch names never stores.
pub const OUT_TYPE = "typedef bfloat16_t OutT;\n";

pub const MID_HEADER: [:0]const u8 =
    \\struct mid_row_t {
    \\  bfloat16_t v[4];
    \\  bfloat16_t operator[](uint i) const { return v[i >> 5u]; }
    \\};
    \\static inline mid_row_t mid_row(const device float *part, const device half *svh, const device bfloat16_t *sig, uint r, uint k, uint lane, uint nsplit, uint odim, uint width) {
    \\  float4 g = 0.0f;
    \\  float4 u = 0.0f;
    \\  for (uint s = 0u; s < nsplit; s++) {
    \\    const device float *pg = part + (size_t)(r * nsplit + s) * odim + k + lane;
    \\    g += float4(pg[0], pg[32], pg[64], pg[96]);
    \\    const device float *pu = pg + width;
    \\    u += float4(pu[0], pu[32], pu[64], pu[96]);
    \\  }
    \\  g = trellis_h128(g, lane);
    \\  u = trellis_h128(u, lane);
    \\  const float psc = 0.08838834764831845f;
    \\  mid_row_t m;
    \\  for (uint j = 0u; j < 4u; j++) {
    \\    const bfloat16_t gb = bfloat16_t(g[j] * psc * float(svh[k + lane + 32u * j]));
    \\    const bfloat16_t ub = bfloat16_t(u[j] * psc * float(svh[width + k + lane + 32u * j]));
    \\    const bfloat16_t act = gb * sig[as_type<ushort>(gb)];
    \\    m.v[j] = act * ub;
    \\  }
    \\  return m;
    \\}
    \\
;

/// The down kernel (NAX), preparing its input from the gate/up partials instead of reading it.
pub const DOWN_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    project_rows_source.ROWS_NAX_SOURCE,
    "const auto xr = x + (size_t)r * uint(IDIM) + k;",
    "const mid_row_t xr = mid_row(g1, g1svh, sigmoid, r, k, lane, uint(GNSPLIT), uint(GODIM), uint(GWIDTH));",
);

/// The down kernel (pure-SIMD `simdgroup_matrix<half,8,8>`), preparing its input from the gate/up partials.
pub const DOWN_SIMD_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    project_rows_source.ROWS_SMAT_SOURCE,
    "const auto xr = x + (size_t)r * uint(IDIM) + k;",
    "const mid_row_t xr = mid_row(g1, g1svh, sigmoid, r, k, lane, uint(GNSPLIT), uint(GODIM), uint(GWIDTH));",
);

/// The routed finish reduce with the shared down finish and the sigmoid-gated add: threadgroup `shv` holds the
/// shared expert's block as `rowsFinish` stored it, summed from the `SNSPLIT` partials by one idle simdgroup.
pub const REDUCE_SOURCE: [:0]const u8 = blk: {
    const gated = src_f16.REDUCE_GATED_SHARED_SOURCE;
    const barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);";
    const finish =
        \\if (sg == (uint(TOPK) > 1u ? 1u : 0u)) {
        \\  float4 sv = 0.0f;
        \\  for (uint si = 0u; si < uint(SNSPLIT); si++) {
        \\    const device float *pp = spart + (size_t)(row * uint(SNSPLIT) + si) * uint(ODIM) + base + lane;
        \\    sv += float4(pp[0], pp[32], pp[64], pp[96]);
        \\  }
        \\  sv = trellis_h128(sv, lane);
        \\  const float psc = 0.08838834764831845f;
        \\  shv[lane] = T(sv.x * psc * float(ssvh[base + lane]));
        \\  shv[lane + 32u] = T(sv.y * psc * float(ssvh[base + lane + 32u]));
        \\  shv[lane + 64u] = T(sv.z * psc * float(ssvh[base + lane + 64u]));
        \\  shv[lane + 96u] = T(sv.w * psc * float(ssvh[base + lane + 96u]));
        \\}
        \\
    ;
    const with_finish = src_f16.metalReplaceFound(gated, barrier, finish ++ barrier);
    const rc = src_f16.metalReplaceFound(with_finish, "shared[yb + c]", "shv[c]");
    const r0 = src_f16.metalReplaceFound(rc, "shared[yb + lane + 32u]", "shv[lane + 32u]");
    const r1 = src_f16.metalReplaceFound(r0, "shared[yb + lane + 64u]", "shv[lane + 64u]");
    const r2 = src_f16.metalReplaceFound(r1, "shared[yb + lane + 96u]", "shv[lane + 96u]");
    break :blk "threadgroup T shv[128];\n" ++ src_f16.metalReplaceFound(r2, "shared[yb + lane]", "shv[lane]");
};
