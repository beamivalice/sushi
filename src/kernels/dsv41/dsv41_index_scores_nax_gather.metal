const int NC = blocks_shape[1] * BS;
#define COLUMN(n, vis, key) { const int blk = (n) < NC ? blocks[size_t(l) * blocks_shape[1] + (n) / BS] : -1; const int raw_k = blk >= 0 ? blk * BS + (n) % BS : 0; vis = blk >= 0 && raw_k < seen && raw_k < codes_shape[0]; key = vis ? raw_k : 0; }
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int l0 = threadgroup_position_in_grid.y * RB;
const int L = qf_shape[0];
#ifdef SUSHI_METALLIB
constexpr int NSG_CAP = 6;
#else
constexpr int NSG_CAP = RB * SPR;
#endif
threadgroup float scr[NSG_CAP * 256];
const int rs = int(sg) / SPR, ks = int(sg) % SPR, l = l0 + rs;
if (l >= L) return;
const short r0 = sushi_nax_r(lane, 0), cb = sushi_nax_c(lane, 0);
half a[4][2][16];
#pragma clang loop unroll(full)
for (int g = 0; g < 4; ++g)
  #pragma clang loop unroll(full)
  for (int hh = 0; hh < 2; ++hh) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; i += 4) {
      const auto src = qa + ((size_t(l) * 32 + hh * 16 + sushi_nax_r(lane, i % 8)) * 4 + g) * 32 + (i / 8) * 16 + cb;
      const half4 v = *(const device half4*)src;
      for (int j = 0; j < 4; ++j) a[g][hh][i + j] = v[j];
    }
  }
const float weight = (sushi_fc_ld(w, size_t(l) * 32 + lane, W_DT) * wsc[0]) * pq[size_t(l) * 32 + lane];
const int sq = sqr[l];
const int seen = (meta[0] + l + 1) / meta[1];
const int it_n = meta[2];
threadgroup float* sc = scr + sg * 256;
const int tile0 = threadgroup_position_in_grid.x * (SPR * it_n * 32);
for (int it = 0; it < it_n; ++it) {
  const int n0 = tile0 + (it * SPR + ks) * 32;
  if (n0 >= NC) break;
  const int n = n0 + int(lane);
  int mykey;
  bool myvis;
  COLUMN(n, myvis, mykey)
  if (!simd_any(myvis)) {
    if (n < NC) scores[size_t(l) * NC + n] = -INFINITY;
    continue;
  }
  const uint sc_word = dsv41_load_u32(scales + size_t(mykey) * 4);
  const uint bg0 = sc_word & 255u, bg1 = (sc_word >> 8) & 255u, bg2 = (sc_word >> 16) & 255u, bg3 = sc_word >> 24;
  const uint bmin = metal::min(metal::min(bg0, bg1), metal::min(bg2, bg3));
  const uint bmax = metal::max(metal::max(bg0, bg1), metal::max(bg2, bg3));
  const bool slow = sq + int(bmax - bmin) > 9 || bmin < 88u || bmax > 168u;
  const float kscale = as_type<float>((bmax - 1u) << 23);
  const uint ps0 = ((15u - metal::min(bmax - bg0, 14u)) << 10) | ((15u - metal::min(bmax - bg1, 14u)) << 26);
  const uint ps1 = ((15u - metal::min(bmax - bg2, 14u)) << 10) | ((15u - metal::min(bmax - bg3, 14u)) << 26);
  float4 dots[2][4];
  #pragma clang loop unroll(full)
  for (int u = 0; u < 2; ++u) {
    int key[4];
    float kj[4];
    half sv[4][4];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const ushort col = ushort(16 * u + cb + j);
      key[j] = metal::simd_shuffle(mykey, col);
      kj[j] = metal::simd_shuffle(kscale, col);
      const uint s0 = metal::simd_shuffle(ps0, col), s1 = metal::simd_shuffle(ps1, col);
      sv[j][0] = as_type<half>(ushort(s0 & 0xffffu));
      sv[j][1] = as_type<half>(ushort(s0 >> 16));
      sv[j][2] = as_type<half>(ushort(s1 & 0xffffu));
      sv[j][3] = as_type<half>(ushort(s1 >> 16));
    }
    half b[4][16];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const auto base_c = codes + size_t(key[j]) * 64 + 2 * r0;
      #pragma clang loop unroll(full)
      for (int g = 0; g < 4; ++g) {
        const ushort pk = dsv41_load_u16(base_c + g * 16);
        const half4 hv = dsv41_e2m1x2_half4(pk) * sv[j][g];
        b[g][j] = hv.x;
        b[g][j + 4] = hv.y;
        b[g][j + 8] = hv.z;
        b[g][j + 12] = hv.w;
      }
    }
    float c[2][8];
    #pragma clang loop unroll(full)
    for (int hh = 0; hh < 2; ++hh) {
      #pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) c[hh][i] = 0.0f;
      #pragma clang loop unroll(full)
      for (int g = 0; g < 4; ++g) sushi_nax_mma<16, 32>(c[hh], a[g][hh], b[g]);
    }
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < 4; ++rr)
      dots[u][rr] = float4(
        metal::max(c[rr >> 1][(rr & 1) * 4] * kj[0], 0.0f), metal::max(c[rr >> 1][(rr & 1) * 4 + 1] * kj[1], 0.0f),
        metal::max(c[rr >> 1][(rr & 1) * 4 + 2] * kj[2], 0.0f), metal::max(c[rr >> 1][(rr & 1) * 4 + 3] * kj[3], 0.0f));
  }
  // Transpose eight heads at a time, keeping the scalar head order.
  // cb occupies bits 2 and 3. XOR the head into bits 0, 1 and 4
  // so both scalar stores and ordered head reads cover all 32 banks.
  float s = 0.0f;
  #pragma clang loop unroll(full)
  for (int rr = 0; rr < 4; ++rr) {
    #pragma clang loop unroll(full)
    for (int u = 0; u < 2; ++u) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j)
        sc[r0 * 32 + ((u * 16 + cb + j) ^ ((r0 & 3) | ((r0 & 4) << 2)))] = dots[u][rr][j];
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int h = 0; h < 8; ++h)
      s += metal::simd_shuffle(weight, ushort(rr * 8 + h)) * sc[h * 32 + (lane ^ ((h & 3) | ((h & 4) << 2)))];
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
  float res = -INFINITY;
  if (myvis) res = slow ? dsv41_idx_scalar_fc(qf, codes, scales, w, wsc, l, mykey, W_DT) : s;
  if (n < NC) scores[size_t(l) * NC + n] = res;
}