#ifndef SUSHI_QSA_SYM_I8_UNPACK_HEADER
#define SUSHI_QSA_SYM_I8_UNPACK_HEADER
#define QSA_PACKED 1
#define QSA_SYM_I8 1
// Reject sentinels and incomplete/future blocks before multiplying a block ID.
inline int sushi_sym_pos(const device int* blk, int vi, int sel_len, int tail_start, int ratio) {
    if (vi >= sel_len) return tail_start + (vi - sel_len);
    const int b = blk[vi / ratio];
    return (b >= 0 && b < tail_start / ratio) ? b * ratio + vi % ratio : -1;
}
template <typename T>
inline uint4 sushi_qsa_unpack8_sym_i8(const device uint32_t* wq, const device half* sc, int c8, int gs) {
    const int g = (gs == 32) ? (c8 >> 2) : ((gs == 16) ? (c8 >> 1) : ((c8 * 8) / gs));
    const float sj = float(sc[g]);
    const uint2 w = *((const device uint2*)(wq + c8 * 2));
    const char4 b0 = as_type<char4>(w.x);
    const char4 b1 = as_type<char4>(w.y);
    const vec<T, 2> p0(T(float(b0.x) * sj), T(float(b0.y) * sj));
    const vec<T, 2> p1(T(float(b0.z) * sj), T(float(b0.w) * sj));
    const vec<T, 2> p2(T(float(b1.x) * sj), T(float(b1.y) * sj));
    const vec<T, 2> p3(T(float(b1.z) * sj), T(float(b1.w) * sj));
    return uint4(as_type<uint>(p0), as_type<uint>(p1), as_type<uint>(p2), as_type<uint>(p3));
}
#endif
