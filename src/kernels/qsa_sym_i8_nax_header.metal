#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#ifndef SUSHI_QSA_SYM_I8_NAX_HEADER
#define SUSHI_QSA_SYM_I8_NAX_HEADER
#define SUSHI_QSA_SYM_I8_UNROLL _Pragma("clang loop unroll(full)")

// Large BF16 groups can have finite FP16 scales whose products exceed half range.
inline half4 sushi_qsa_sym_unpack(uint raw, half scale) {
    return clamp(half4(as_type<char4>(raw)) * scale, half4(-65504.0h), half4(65504.0h));
}

inline int sushi_qsa_sym_i8_pos(const device int* blk, int vi, int sel_len, int tail_start, int ratio) {
    if (vi < sel_len) {
        int b = blk[vi / ratio];
        return (b >= 0 && b < tail_start / ratio) ? (b * ratio + (vi % ratio)) : -1;
    }
    return tail_start + (vi - sel_len);
}

#ifdef QSA_SLAB
inline ulong sushi_qsa_sym_i8_slab_blk_base(int phys_blk, int page_bytes, int blk_bytes) {
    return ulong(uint(phys_blk) >> 4u) * ulong(page_bytes) + ulong(uint(phys_blk) & 0xFu) * ulong(blk_bytes);
}
#endif
#endif
