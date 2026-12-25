//! Pure Metal source templates for `sorted_windows.zig`. Zero `tensor_host` imports.
const std = @import("std");
const src_f16 = @import("kernels_source_f16.zig");
const metalReplaceFound = src_f16.metalReplaceFound;

pub const GPU_WINDOW_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint n = uint(count[0]);
    \\const uint capacity = min(n, (n + uint(WIN) - 1u) / uint(WIN) + uint(EXPERTS));
    \\threadgroup uint counts[uint(EXPERTS)];
    \\for (uint i = tid; i < capacity; i += uint(EXPERTS)) { starts[i] = 0u; nlives[i] = 0u; }
    \\for (uint i = tid; i < n; i += uint(EXPERTS)) inverse[uint(order[i])] = i;
    \\uint lo = 0u, hi = n;
    \\while (lo < hi) { uint m = (lo + hi) >> 1u; if (uint(eids[m]) < tid) lo = m + 1u; else hi = m; }
    \\const uint first = lo;
    \\hi = n;
    \\while (lo < hi) { uint m = (lo + hi) >> 1u; if (uint(eids[m]) <= tid) lo = m + 1u; else hi = m; }
    \\const uint length = lo - first;
    \\counts[tid] = (length + uint(WIN) - 1u) / uint(WIN);
    \\threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    \\uint offset = 0u;
    \\for (uint e = 0u; e < tid; e++) offset += counts[e];
    \\for (uint i = 0u; i < counts[tid]; i++) {
    \\  starts[offset + i] = first + i * uint(WIN);
    \\  nlives[offset + i] = min(uint(WIN), length - i * uint(WIN));
    \\}
;

fn sortedInverseWrap(comptime base: [:0]const u8) [:0]const u8 {
    const with_inv = src_f16.metalReplaceFound(
        base,
        "const size_t xb = (size_t)slot * (size_t)(ODIM) + base;",
        "const size_t xb = (size_t)inverse[slot] * (size_t)(ODIM) + base;",
    );
    const guard_open = src_f16.metalReplaceFound(
        with_inv,
        "const size_t sb = (size_t)eid * (size_t)(ODIM) + base;",
        "if (eid < uint(svh_shape[0])) {\nconst size_t sb = (size_t)eid * (size_t)(ODIM) + base;",
    );
    return src_f16.metalReplaceFound(
        guard_open,
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        \\} else {
        \\  vals[sg * 128u + lane] = 0.0f;
        \\  vals[sg * 128u + lane + 32u] = 0.0f;
        \\  vals[sg * 128u + lane + 64u] = 0.0f;
        \\  vals[sg * 128u + lane + 96u] = 0.0f;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        ,
    );
}

const SORTED_INV_PRODUCER_OLD =
    \\threadgroup float vals[uint(TOPK) * 128u];
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint row = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint base = block * 128u;
    \\const uint slot = row * uint(TOPK) + sg;
    \\const uint eid = uint(slots[slot]);
    \\const size_t xb = (size_t)inverse[slot] * (size_t)(ODIM) + base;
    \\if (eid < uint(svh_shape[0])) {
    \\const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\const float scv = 0.08838834764831845f;
    \\float4 v = float4(float(inner[xb + lane]), float(inner[xb + lane + 32u]), float(inner[xb + lane + 64u]), float(inner[xb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float s0 = v.x + v.y;
    \\const float s1 = v.x - v.y;
    \\const float s2 = v.z + v.w;
    \\const float s3 = v.z - v.w;
    \\vals[sg * 128u + lane] = (s0 + s2) * scv * float(svh[sb + lane]);
    \\vals[sg * 128u + lane + 32u] = (s1 + s3) * scv * float(svh[sb + lane + 32u]);
    \\vals[sg * 128u + lane + 64u] = (s0 - s2) * scv * float(svh[sb + lane + 64u]);
    \\vals[sg * 128u + lane + 96u] = (s1 - s3) * scv * float(svh[sb + lane + 96u]);
    \\} else {
    \\  vals[sg * 128u + lane] = 0.0f;
    \\  vals[sg * 128u + lane + 32u] = 0.0f;
    \\  vals[sg * 128u + lane + 64u] = 0.0f;
    \\  vals[sg * 128u + lane + 96u] = 0.0f;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
;

const SORTED_INV_PRODUCER_NEW =
    \\threadgroup float vals[16u * 128u];
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint row = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint base = block * 128u;
    \\const uint slot = row * uint(TOPK) + sg;
    \\const uint eid = uint(slots[slot]);
    \\float w_sg;
    \\{ const uint k = sg; w_sg = float(sc[row * uint(TOPK) + k]); }
    \\float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    \\if (w_sg != 0.0f) {
    \\  if (eid < uint(svh_shape[0])) {
    \\    const size_t xb = (size_t)inverse[slot] * (size_t)(ODIM) + base;
    \\    const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\    const float scv = 0.08838834764831845f;
    \\    const half i0 = inner[xb + lane];
    \\    const half i1 = inner[xb + lane + 32u];
    \\    const half i2 = inner[xb + lane + 64u];
    \\    const half i3 = inner[xb + lane + 96u];
    \\    const half h0 = svh[sb + lane];
    \\    const half h1 = svh[sb + lane + 32u];
    \\    const half h2 = svh[sb + lane + 64u];
    \\    const half h3 = svh[sb + lane + 96u];
    \\    float v0 = float(i0);
    \\    float v1 = float(i1);
    \\    float v2 = float(i2);
    \\    float v3 = float(i3);
    \\    {
    \\      const float p0 = simd_shuffle_xor(v0, 1u);
    \\      const float p1 = simd_shuffle_xor(v1, 1u);
    \\      const float p2 = simd_shuffle_xor(v2, 1u);
    \\      const float p3 = simd_shuffle_xor(v3, 1u);
    \\      const bool lower = (lane & 1u) == 0u;
    \\      v0 = lower ? v0 + p0 : p0 - v0;
    \\      v1 = lower ? v1 + p1 : p1 - v1;
    \\      v2 = lower ? v2 + p2 : p2 - v2;
    \\      v3 = lower ? v3 + p3 : p3 - v3;
    \\    }
    \\    {
    \\      const float p0 = simd_shuffle_xor(v0, 2u);
    \\      const float p1 = simd_shuffle_xor(v1, 2u);
    \\      const float p2 = simd_shuffle_xor(v2, 2u);
    \\      const float p3 = simd_shuffle_xor(v3, 2u);
    \\      const bool lower = (lane & 2u) == 0u;
    \\      v0 = lower ? v0 + p0 : p0 - v0;
    \\      v1 = lower ? v1 + p1 : p1 - v1;
    \\      v2 = lower ? v2 + p2 : p2 - v2;
    \\      v3 = lower ? v3 + p3 : p3 - v3;
    \\    }
    \\    {
    \\      const float p0 = simd_shuffle_xor(v0, 4u);
    \\      const float p1 = simd_shuffle_xor(v1, 4u);
    \\      const float p2 = simd_shuffle_xor(v2, 4u);
    \\      const float p3 = simd_shuffle_xor(v3, 4u);
    \\      const bool lower = (lane & 4u) == 0u;
    \\      v0 = lower ? v0 + p0 : p0 - v0;
    \\      v1 = lower ? v1 + p1 : p1 - v1;
    \\      v2 = lower ? v2 + p2 : p2 - v2;
    \\      v3 = lower ? v3 + p3 : p3 - v3;
    \\    }
    \\    {
    \\      const float p0 = simd_shuffle_xor(v0, 8u);
    \\      const float p1 = simd_shuffle_xor(v1, 8u);
    \\      const float p2 = simd_shuffle_xor(v2, 8u);
    \\      const float p3 = simd_shuffle_xor(v3, 8u);
    \\      const bool lower = (lane & 8u) == 0u;
    \\      v0 = lower ? v0 + p0 : p0 - v0;
    \\      v1 = lower ? v1 + p1 : p1 - v1;
    \\      v2 = lower ? v2 + p2 : p2 - v2;
    \\      v3 = lower ? v3 + p3 : p3 - v3;
    \\    }
    \\    {
    \\      const float p0 = simd_shuffle_xor(v0, 16u);
    \\      const float p1 = simd_shuffle_xor(v1, 16u);
    \\      const float p2 = simd_shuffle_xor(v2, 16u);
    \\      const float p3 = simd_shuffle_xor(v3, 16u);
    \\      const bool lower = (lane & 16u) == 0u;
    \\      v0 = lower ? v0 + p0 : p0 - v0;
    \\      v1 = lower ? v1 + p1 : p1 - v1;
    \\      v2 = lower ? v2 + p2 : p2 - v2;
    \\      v3 = lower ? v3 + p3 : p3 - v3;
    \\    }
    \\    const float s0 = v0 + v1;
    \\    const float s1 = v0 - v1;
    \\    const float s2 = v2 + v3;
    \\    const float s3 = v2 - v3;
    \\    r0 = (s0 + s2) * scv * float(h0);
    \\    r1 = (s1 + s3) * scv * float(h1);
    \\    r2 = (s0 - s2) * scv * float(h2);
    \\    r3 = (s1 - s3) * scv * float(h3);
    \\    if (sg < 16u) {
    \\      vals[sg * 128u + lane] = r0;
    \\      vals[sg * 128u + lane + 32u] = r1;
    \\      vals[sg * 128u + lane + 64u] = r2;
    \\      vals[sg * 128u + lane + 96u] = r3;
    \\    }
    \\  } else if (sg < 16u) {
    \\    vals[sg * 128u + lane] = 0.0f;
    \\    vals[sg * 128u + lane + 32u] = 0.0f;
    \\    vals[sg * 128u + lane + 64u] = 0.0f;
    \\    vals[sg * 128u + lane + 96u] = 0.0f;
    \\  }
    \\} else if (sg < 16u) {
    \\  vals[sg * 128u + lane] = 0.0f;
    \\  vals[sg * 128u + lane + 32u] = 0.0f;
    \\  vals[sg * 128u + lane + 64u] = 0.0f;
    \\  vals[sg * 128u + lane + 96u] = 0.0f;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
;

const SORTED_INV_LOOP_OLD =
    \\    float a = 0.0f;
    \\    for (uint k = 0u; k < uint(TOPK); k++) {
    \\      const float w = float(sc[row * uint(TOPK) + k]);
    \\      if (w != 0.0f) a += vals[k * 128u + c] * w;
    \\    }
;

const SORTED_INV_PHASE1_LOOP =
    \\    const uint n0 = (uint(TOPK) < 16u) ? uint(TOPK) : 16u;
    \\    uint kb = 0u;
    \\    for (; kb + 4u <= n0; kb += 4u) {
    \\      float w0, w1, w2, w3;
    \\      { const uint k = kb; w0 = float(sc[row * uint(TOPK) + k]); }
    \\      { const uint k = kb + 1u; w1 = float(sc[row * uint(TOPK) + k]); }
    \\      { const uint k = kb + 2u; w2 = float(sc[row * uint(TOPK) + k]); }
    \\      { const uint k = kb + 3u; w3 = float(sc[row * uint(TOPK) + k]); }
    \\      const float t0 = vals[kb * 128u + c];
    \\      const float t1 = vals[(kb + 1u) * 128u + c];
    \\      const float t2 = vals[(kb + 2u) * 128u + c];
    \\      const float t3 = vals[(kb + 3u) * 128u + c];
    \\      a += t0 * w0;
    \\      a += t1 * w1;
    \\      a += t2 * w2;
    \\      a += t3 * w3;
    \\    }
    \\    for (uint k = kb; k < n0; k++) {
    \\      const float w = float(sc[row * uint(TOPK) + k]);
    \\      a += vals[k * 128u + c] * w;
    \\    }
;

const SORTED_INV_PHASE2_BLOCK =
    \\  if (uint(TOPK) > 16u) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg >= 16u) {
    \\      vals[(sg - 16u) * 128u + lane] = r0;
    \\      vals[(sg - 16u) * 128u + lane + 32u] = r1;
    \\      vals[(sg - 16u) * 128u + lane + 64u] = r2;
    \\      vals[(sg - 16u) * 128u + lane + 96u] = r3;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg < 4u) {
    \\      for (uint k = 16u; k < uint(TOPK); k++) {
    \\        const float w = float(sc[row * uint(TOPK) + k]);
    \\        a += vals[(k - 16u) * 128u + c] * w;
    \\      }
    \\    }
    \\  }
;

const SORTED_INV_SMALL_LOOP_OLD =
    \\  for (uint k = 0u; k < uint(TOPK); k++) {
    \\    const float w = float(sc[row * uint(TOPK) + k]);
    \\    if (w != 0.0f) {
    \\      a0 += vals[k * 128u + lane] * w;
    \\      a1 += vals[k * 128u + lane + 32u] * w;
    \\      a2 += vals[k * 128u + lane + 64u] * w;
    \\      a3 += vals[k * 128u + lane + 96u] * w;
    \\    }
    \\  }
;

const SORTED_INV_SMALL_LOOP_NEW =
    \\  for (uint k = 0u; k < uint(TOPK); k++) {
    \\    const float w = float(sc[row * uint(TOPK) + k]);
    \\    a0 += vals[k * 128u + lane] * w;
    \\    a1 += vals[k * 128u + lane + 32u] * w;
    \\    a2 += vals[k * 128u + lane + 64u] * w;
    \\    a3 += vals[k * 128u + lane + 96u] * w;
    \\  }
;

fn sortedInverseOpt(comptime base: [:0]const u8, comptime is_expand: bool) [:0]const u8 {
    const r0 = metalReplaceFound(base, SORTED_INV_PRODUCER_OLD, SORTED_INV_PRODUCER_NEW);
    const r1 = metalReplaceFound(r0, SORTED_INV_SMALL_LOOP_OLD, SORTED_INV_SMALL_LOOP_NEW);
    if (!is_expand) {
        return metalReplaceFound(
            r1,
            "if (uint(TOPK) >= 4u) {\n  if (sg < 4u) {\n    const uint c = sg * 32u + lane;\n" ++ SORTED_INV_LOOP_OLD,
            "if (uint(TOPK) >= 4u) {\n  const uint c = sg * 32u + lane;\n  float a = 0.0f;\n  if (sg < 4u) {\n" ++ SORTED_INV_PHASE1_LOOP ++ "  }\n" ++ SORTED_INV_PHASE2_BLOCK ++ "  if (sg < 4u) {\n",
        );
    } else {
        const exp_fp_hdr =
            \\    const uint c = sg * 32u + lane;
            \\    const size_t yb = (size_t)row * (size_t)(ODIM) + base;
            \\    const size_t xo = (size_t)row * 4u * (size_t)(ODIM) + base;
        ;
        const exp_body_old =
            \\    const float shv = float(shared[yb + c]);
            \\    float xv[4];
            \\    for (uint j = 0u; j < 4u; j++) xv[j] = as_type<float>(as_type<uint>(float(x1[xo + j * uint(ODIM) + c])) & 0xFFFFE000u);
            \\    float cb[16];
            \\    for (uint i = 0u; i < 16u; i++) cb[i] = as_type<float>(as_type<uint>(comb[row * 16u + i]) & 0xFFFFE000u);
            \\    float pv[4];
            \\    for (uint k = 0u; k < 4u; k++) pv[k] = post[row * 4u + k];
        ;
        const exp_body_fp32_old =
            \\    const float shv = float(shared[yb + c]);
            \\    float xv[4];
            \\    for (uint j = 0u; j < 4u; j++) xv[j] = float(x1[xo + j * uint(ODIM) + c]);
            \\    float cb[16];
            \\    for (uint i = 0u; i < 16u; i++) cb[i] = comb[row * 16u + i];
            \\    float pv[4];
            \\    for (uint k = 0u; k < 4u; k++) pv[k] = post[row * 4u + k];
        ;
        const is_tf32 = std.mem.indexOf(u8, r1, "0xFFFFE000u") != null;
        const loads = if (is_tf32) exp_body_old else exp_body_fp32_old;
        return metalReplaceFound(
            r1,
            "if (uint(TOPK) >= 4u) {\n  if (sg < 4u) {\n" ++ exp_fp_hdr ++ "\n" ++ loads ++ "\n" ++ SORTED_INV_LOOP_OLD,
            "if (uint(TOPK) >= 4u) {\n  const uint c = sg * 32u + lane;\n  const size_t yb = (size_t)row * (size_t)(ODIM) + base;\n  const size_t xo = (size_t)row * 4u * (size_t)(ODIM) + base;\n  float a = 0.0f;\n  if (sg < 4u) {\n" ++ SORTED_INV_PHASE1_LOOP ++ "  }\n" ++ SORTED_INV_PHASE2_BLOCK ++ "  if (sg < 4u) {\n" ++ loads ++ "\n",
        );
    }
}

pub const SORTED_INVERSE_SOURCE: [:0]const u8 = sortedInverseOpt(sortedInverseWrap(src_f16.REDUCE_SOURCE), false);
pub const SORTED_INVERSE_SHARED_SOURCE: [:0]const u8 = sortedInverseOpt(sortedInverseWrap(src_f16.REDUCE_SHARED_SOURCE), false);
pub const SORTED_INVERSE_SHARED_EXPAND_SOURCE: [:0]const u8 = sortedInverseOpt(sortedInverseWrap(src_f16.REDUCE_SHARED_EXPAND_SOURCE), true);
pub const SORTED_INVERSE_SHARED_EXPAND_FP32_SOURCE: [:0]const u8 = sortedInverseOpt(sortedInverseWrap(src_f16.REDUCE_SHARED_EXPAND_FP32_SOURCE), true);
