//! MTP quantized matvec MSL kernel sources (src/mtp_qmv.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint vec0 = threadgroup_position_in_grid.x * NV;
    \\const uint out_row = threadgroup_position_in_grid.y * (2u * RPS) + sg * RPS;
    \\const int K = int(K_size);
    \\const int N = int(N_size);
    \\const int VPT = FAST ? 8 : 4;
    \\const int BLOCK = VPT * 32;
    \\const int groups = K / GS;
    \\const device uchar* ws = (const device uchar*)w + size_t(out_row) * K + lane * VPT;
    \\const device T* sp = sc + size_t(out_row) * groups + lane / (GS / VPT);
    \\const device T* bp = bi + size_t(out_row) * groups + lane / (GS / VPT);
    \\#ifdef SUSHI_METALLIB
    \\constexpr int NV_CAP = 4;
    \\constexpr int RPS_CAP = 4;
    \\#else
    \\constexpr int NV_CAP = NV;
    \\constexpr int RPS_CAP = RPS;
    \\#endif
    \\float result[NV_CAP][RPS_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < NV_CAP; ++v) {
    \\  if (v >= NV) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int row = 0; row < RPS_CAP; ++row) { if (row >= RPS) break; result[v][row] = 0.0f; }
    \\}
    \\for (int k = 0; k < K; k += BLOCK) {
    \\  // Packed affine8 K is a multiple of four, so a tail lane owns four values or none.
    \\  if (!FAST && k + int(lane) * VPT >= K) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int v = 0; v < NV_CAP; ++v) {
    \\    if (v >= NV) break;
    \\    const device T* xp = x + size_t(min(vec0 + uint(v), uint(M - 1))) * K + lane * VPT + k;
    \\    const float4 lo = float4(*reinterpret_cast<const device metal::vec<T, 4>*>(xp));
    \\    const float4 hi = FAST ? float4(*reinterpret_cast<const device metal::vec<T, 4>*>(xp + 4)) : float4(0);
    \\    float sum = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) sum += lo[i];
    \\    if (FAST) {
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 4; ++i) sum += hi[i];
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int row = 0; row < RPS_CAP; ++row) {
    \\      if (row >= RPS) break;
    \\      const device uchar4* q = reinterpret_cast<const device uchar4*>(ws + size_t(row) * K);
    \\      float accum = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 4; ++i) accum += lo[i] * q[0][i];
    \\      if (FAST) {
    \\        #pragma clang loop unroll(full)
    \\        for (int i = 0; i < 4; ++i) accum += hi[i] * q[1][i];
    \\      }
    \\      result[v][row] += float(sp[row * groups]) * accum + sum * float(bp[row * groups]);
    \\    }
    \\  }
    \\  ws += BLOCK;
    \\  sp += BLOCK / GS;
    \\  bp += BLOCK / GS;
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int v = 0; v < NV_CAP; ++v) {
    \\  if (v >= NV) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int row = 0; row < RPS_CAP; ++row) {
    \\    if (row >= RPS) break;
    \\    const float value = simd_sum(result[v][row]);
    \\    if (lane == 0 && vec0 + uint(v) < uint(M)) y[size_t(vec0 + uint(v)) * N + out_row + row] = T(value);
    \\  }
    \\}
;
pub const STREAM_SOURCE =
    \\const int lane = int(thread_index_in_simdgroup);
    \\const int sgi = int(simdgroup_index_in_threadgroup);
    \\const int output0 = (int(threadgroup_position_in_grid.x) * (SPLIT ? SG / 2 : SG) + (SPLIT ? sgi / 2 : sgi)) * O;
    \\const int row0 = SPLIT ? (sgi % 2) * MT : 0;
    \\#ifdef SUSHI_METALLIB
    \\constexpr int O_CAP = 4;
    \\constexpr int MT_CAP = 7;
    \\#else
    \\constexpr int O_CAP = O;
    \\constexpr int MT_CAP = MT;
    \\#endif
    \\float result[MT_CAP][O_CAP];
    \\#pragma clang loop unroll(full)
    \\for (int m = 0; m < MT_CAP; ++m) {
    \\  if (m >= MT) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int o = 0; o < O_CAP; ++o) { if (o >= O) break; result[m][o] = 0.0f; }
    \\}
    \\for (int k = 0; k < K; k += 256) {
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < MT_CAP; ++m) {
    \\    if (m >= MT) break;
    \\    if (row0 + m >= M) break;
    \\    const device bfloat16_t* xp = x + size_t(row0 + m) * K + k + lane * 8;
    \\    const uint4 raw = *reinterpret_cast<const device uint4*>(xp);
    \\    const metal::vec<bfloat16_t, 4> v0 = as_type<metal::vec<bfloat16_t, 4>>(raw.xy);
    \\    const metal::vec<bfloat16_t, 4> v1 = as_type<metal::vec<bfloat16_t, 4>>(raw.zw);
    \\    float xt[8];
    \\    float sum = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) { const float x0 = v0[i]; sum += x0; xt[i] = x0; }
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i) { const float x1 = v1[i]; sum += x1; xt[4 + i] = x1; }
    \\    #pragma clang loop unroll(full)
    \\    for (int o = 0; o < O_CAP; ++o) {
    \\      if (o >= O) break;
    \\      const device uchar4* q = reinterpret_cast<const device uchar4*>(w) + (size_t(output0 + o) * K + k + lane * 8) / 4;
    \\      const int group = (output0 + o) * (K / GS) + (k + lane * 8) / GS;
    \\      float accum = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 4; ++i) accum += xt[i] * float(q[0][i]);
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 4; ++i) accum += xt[4 + i] * float(q[1][i]);
    \\      result[m][o] += float(scales[group]) * accum + sum * float(biases[group]);
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int m = 0; m < MT_CAP; ++m) {
    \\  if (m >= MT) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int o = 0; o < O_CAP; ++o) {
    \\    if (o >= O) break;
    \\    const float value = simd_sum(result[m][o]);
    \\    if (lane == 0 && row0 + m < M) y[(row0 + m) * N + output0 + o] = bfloat16_t(value);
    \\  }
    \\}
;
pub const F32_GEMV_ROWS_SOURCE =
    \\constexpr int BN = 8;
    \\constexpr int SN = 32;
    \\constexpr int TM = 4;
    \\constexpr int TN = 4;
    \\constexpr int blockM = TM;
    \\constexpr int blockN = BN * SN * TN;
    \\const int thrN = int(thread_index_in_simdgroup);
    \\const int sgN = int(simdgroup_index_in_threadgroup) % BN;
    \\const int simdN = SN * sgN;
    \\const int K = int(K_size);
    \\const int N = int(N_size);
    \\const uint row = threadgroup_position_in_grid.z;
    \\threadgroup float tgp_memory[BN * (blockM + TM)];
    \\float result[TM] = {0};
    \\float inter[TN];
    \\float v_coeff[TN];
    \\int bn = (simdN + thrN) * TN;
    \\const int out_row = int(threadgroup_position_in_grid.x) * blockM;
    \\const device float* mat = w + size_t(out_row) * K;
    \\const device float* in_vec = x + size_t(row) * K;
    \\for (int i = 0; i < K / blockN; ++i) {
    \\  for (int tn = 0; tn < TN; tn++) v_coeff[tn] = in_vec[bn + tn];
    \\  int mat_offset = 0;
    \\  for (int tm = 0; tm < TM; tm++) {
    \\    for (int tn = 0; tn < TN; tn++) inter[tn] = mat[mat_offset + bn + tn];
    \\    for (int tn = 0; tn < TN; tn++) result[tm] += inter[tn] * v_coeff[tn];
    \\    mat_offset += K;
    \\  }
    \\  bn += blockN;
    \\}
    \\for (int tm = 0; tm < TM; tm++) {
    \\  for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) result[tm] += simd_shuffle_down(result[tm], sn);
    \\}
    \\threadgroup float* tgp_results = tgp_memory + sgN * (blockM + TM);
    \\if (thrN == 0) {
    \\  for (int tm = 0; tm < TM; tm++) tgp_results[tm] = result[tm];
    \\  threadgroup_barrier(mem_flags::mem_none);
    \\  if (sgN == 0) {
    \\    for (int sgn = 1; sgn < BN; sgn++) {
    \\      for (int tm = 0; tm < TM; tm++) result[tm] += tgp_results[sgn * (blockM + TM) + tm];
    \\    }
    \\  }
    \\}
    \\if (simdN == 0 && thrN == 0) {
    \\  for (int tm = 0; tm < TM; tm++) y[size_t(row) * N + out_row + tm] = result[tm];
    \\}
;
