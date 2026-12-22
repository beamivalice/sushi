//! Pure Metal source templates for `sorted_windows.zig`. Zero `tensor_host` imports.
const src_f16 = @import("kernels_source_f16.zig");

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

pub const SORTED_INVERSE_SOURCE: [:0]const u8 = sortedInverseWrap(src_f16.REDUCE_SOURCE);
pub const SORTED_INVERSE_SHARED_SOURCE: [:0]const u8 = sortedInverseWrap(src_f16.REDUCE_SHARED_SOURCE);
pub const SORTED_INVERSE_SHARED_EXPAND_SOURCE: [:0]const u8 = sortedInverseWrap(src_f16.REDUCE_SHARED_EXPAND_SOURCE);
pub const SORTED_INVERSE_SHARED_EXPAND_FP32_SOURCE: [:0]const u8 = sortedInverseWrap(src_f16.REDUCE_SHARED_EXPAND_FP32_SOURCE);
