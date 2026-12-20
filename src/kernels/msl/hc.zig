//! Hyper-connection MSL kernel sources (src/hc_kernels.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const HC_HEADER =
    \\inline int sushi_scale_at(int m, int hc) { return m < hc ? 0 : (m < 2 * hc ? 1 : 2); }
;
pub const HC_MIX_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int m0 = threadgroup_position_in_grid.x * M, l0 = threadgroup_position_in_grid.y * R;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int N = fn_shape[1], MIX = fn_shape[0], L = x_shape[0];
    \\#ifdef SUSHI_METALLIB
    \\constexpr int R_CAP = 4;
    \\constexpr int M_CAP = 12;
    \\#else
    \\constexpr int R_CAP = R;
    \\constexpr int M_CAP = M;
    \\#endif
    \\float d[R_CAP][M_CAP], ss[R_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < R_CAP; ++r) {
    \\  if (r >= R) break;
    \\  ss[r] = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < M_CAP; ++j) { if (j >= M) break; d[r][j] = 0.0f; }
    \\}
    \\for (int k = tid; k < N; k += TG) {
    \\  float fv[M_CAP];
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < M_CAP; ++j) { if (j >= M) break; fv[j] = fn[size_t(m0 + j) * N + k]; }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < R_CAP; ++r) {
    \\    if (r >= R) break;
    \\    const float v = l0 + r < L ? float(x[size_t(l0 + r) * N + k]) : 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < M_CAP; ++j) { if (j >= M) break; d[r][j] = metal::fma(v, fv[j], d[r][j]); }
    \\    ss[r] = metal::fma(v, v, ss[r]);
    \\  }
    \\}
    \\threadgroup float t_d[R_CAP][M_CAP][32], t_s[R_CAP][32];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < R_CAP; ++r) {
    \\  if (r >= R) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < M_CAP; ++j) { if (j >= M) break; const float v = metal::simd_sum(d[r][j]); if (lane == 0) t_d[r][j][sg] = v; }
    \\  const float v = metal::simd_sum(ss[r]);
    \\  if (lane == 0) t_s[r][sg] = v;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (int(tid) < R * M) {
    \\  const int r = int(tid) / M, j = int(tid) % M;
    \\  float a = 0.0f, b = 0.0f;
    \\  for (int g = 0; g < TG / 32; ++g) { a += t_d[r][j][g]; b += t_s[r][g]; }
    \\  if (l0 + r < L) z[(l0 + r) * MIX + m0 + j] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[sushi_scale_at(m0 + j, HC)] + base[m0 + j];
    \\}
;
pub const HC_MIX_NAX_SOURCE =
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int MIX = fn_shape[0], L = x_shape[0];
    \\const int l0 = threadgroup_position_in_grid.x * 16;
    \\const int STEPS = NK / 16 / NSG;
    \\const int k0 = int(sg) * STEPS * 16;
    \\const int ra = metal::min(l0 + int(sushi_nax_r(lane, 0)), L - 1), rb = metal::min(l0 + int(sushi_nax_r(lane, 4)), L - 1);
    \\const device T* xa = x + size_t(ra) * NK + k0 + sushi_nax_c(lane, 0);
    \\const device T* xb = x + size_t(rb) * NK + k0 + sushi_nax_c(lane, 0);
    \\float d[16];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 16; ++i) d[i] = 0.0f;
    \\float ssa = 0.0f, ssb = 0.0f;
    \\for (int s = 0; s < STEPS; ++s) {
    \\  T a[8];
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) { a[j] = xa[s * 16 + j]; a[4 + j] = xb[s * 16 + j]; }
    \\  half bh[16], bl[16];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) {
    \\    const int mix = (i / 8) * 16 + sushi_nax_c(lane, i % 8);
    \\    const float f = mix < MIXN ? fn[size_t(mix) * NK + k0 + s * 16 + sushi_nax_r(lane, i % 8)] * 1024.0f : 0.0f;
    \\    const half hi = half(f);
    \\    bh[i] = hi;
    \\    bl[i] = half(f - float(hi));
    \\  }
    \\  sushi_nax_mma<32, 16>(d, a, bl);
    \\  sushi_nax_mma<32, 16>(d, a, bh);
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    const float va = float(a[j]), vb = float(a[4 + j]);
    \\    ssa = metal::fma(va, va, ssa);
    \\    ssb = metal::fma(vb, vb, ssb);
    \\  }
    \\}
    \\ssa += metal::simd_shuffle_xor(ssa, ushort(1));
    \\ssa += metal::simd_shuffle_xor(ssa, ushort(8));
    \\ssb += metal::simd_shuffle_xor(ssb, ushort(1));
    \\ssb += metal::simd_shuffle_xor(ssb, ushort(8));
    \\threadgroup float t_d[NSG][16][MIXN], t_s[NSG][16];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 16; ++i) {
    \\  const int col = (i / 8) * 16 + sushi_nax_c(lane, i % 8);
    \\  if (col < MIXN) t_d[sg][sushi_nax_r(lane, i % 8)][col] = d[i];
    \\}
    \\if ((lane & 9) == 0) { t_s[sg][sushi_nax_r(lane, 0)] = ssa; t_s[sg][sushi_nax_r(lane, 4)] = ssb; }
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (tid < 16 * MIXN) {
    \\  const int r = tid / MIXN, j = tid % MIXN;
    \\  float a = 0.0f, b = 0.0f;
    \\  for (int g = 0; g < NSG; ++g) { a += t_d[g][r][j]; b += t_s[g][r]; }
    \\  if (l0 + r < L) z[(l0 + r) * MIX + j] = (a * (1.0f / 1024.0f)) * metal::precise::rsqrt(b / float(NK) + eps[0]) * scale[sushi_scale_at(j, HC)] + base[j];
    \\}
;
pub const HC_SPLIT_BODY =
    \\const float e = eps[1];
    \\if (lane < HC) {
    \\  HC_SPLIT_PRE(lane, 1.0f / (1.0f + metal::precise::exp(-zr[lane])) + e);
    \\  HC_SPLIT_POST(lane, 2.0f / (1.0f + metal::precise::exp(-zr[HC + lane])));
    \\}
    \\const bool act = lane < HC * HC;
    \\const ushort a = act ? lane / HC : 0, b = act ? lane % HC : 0;
    \\float v = zr[2 * HC + a * HC + b];
    \\float mx = metal::simd_shuffle(v, a * HC);
    \\for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
    \\v = metal::precise::exp(v - mx);
    \\float sm = 0.0f;
    \\for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
    \\v = v / sm + e;
    \\for (int t = 0; t < 2 * ITERS - 1; ++t) {
    \\  const bool rows = t % 2 == 1;
    \\  sm = 0.0f;
    \\  for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
    \\  v = v / (sm + e);
    \\}
    \\if (act) HC_SPLIT_COMB(lane, v);
;
pub const HC_SPLIT_GLOBAL =
    \\const uint lane = thread_index_in_simdgroup;
    \\const device float* zr = z + l * ((2 + HC) * HC);
    \\#define HC_SPLIT_PRE(i, v) pre[l * HC + (i)] = (v)
    \\#define HC_SPLIT_POST(i, v) post[l * HC + (i)] = (v)
    \\#define HC_SPLIT_COMB(i, v) comb[l * HC * HC + (i)] = (v)
    \\
;
pub const HC_SPLIT_SOURCE = "#pragma clang fp contract(off)\nconst int l = threadgroup_position_in_grid.y;\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY;
