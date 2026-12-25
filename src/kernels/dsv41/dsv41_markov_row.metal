const uint tid = thread_index_in_threadgroup, tgx = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int V = logits_shape[1], D = hout_shape[1], k = step[0];
const size_t me_off = size_t(prev[0]) * R;
alignas(16) threadgroup float t_me[512];
if (R <= 512) {
  for (int j = int(tid); j < R; j += TG) t_me[j] = sushi_fc_ld(embed, me_off + j, T_DT);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
const int G = int(threadgroups_per_grid.x);
const int total_tiles = (V + TG - 1) / TG;
const int base_tiles = total_tiles / G;
const int rem_tiles = total_tiles % G;
const int tile_lo = int(tgx) * base_tiles + metal::min(int(tgx), rem_tiles);
const int tile_hi = tile_lo + base_tiles + (int(tgx) < rem_tiles ? 1 : 0);
float best_val = -INFINITY;
int best_idx = 0x7fffffff;
for (int t = tile_lo; t < tile_hi; ++t) {
  const int v = t * TG + int(tid);
  if (v < V) {
    const size_t w_off = size_t(v) * R;
    float4 s = 0.0f;
    int j = 0;
    if (R <= 512) {
      if ((R & 3) == 0) {
        for (; j + 4 <= R; j += 4) {
          const float4 wv = sushi_fc_ld4(head, w_off + j, T_DT);
          const float4 mv = *(const threadgroup float4*)(t_me + j);
          s = metal::fma(wv, mv, s);
        }
      } else {
        for (; j + 4 <= R; j += 4) s = metal::fma(float4(sushi_fc_ld(head, w_off + j, T_DT), sushi_fc_ld(head, w_off + j + 1, T_DT), sushi_fc_ld(head, w_off + j + 2, T_DT), sushi_fc_ld(head, w_off + j + 3, T_DT)), *(const threadgroup float4*)(t_me + j), s);
        for (; j < R; ++j) s.x = metal::fma(sushi_fc_ld(head, w_off + j, T_DT), t_me[j], s.x);
      }
    } else {
      if ((R & 3) == 0) {
        for (; j + 4 <= R; j += 4) {
          const float4 wv = sushi_fc_ld4(head, w_off + j, T_DT);
          const float4 mv = sushi_fc_ld4(embed, me_off + j, T_DT);
          s = metal::fma(wv, mv, s);
        }
      } else {
        for (; j + 4 <= R; j += 4) s = metal::fma(float4(sushi_fc_ld(head, w_off + j, T_DT), sushi_fc_ld(head, w_off + j + 1, T_DT), sushi_fc_ld(head, w_off + j + 2, T_DT), sushi_fc_ld(head, w_off + j + 3, T_DT)), float4(sushi_fc_ld(embed, me_off + j, T_DT), sushi_fc_ld(embed, me_off + j + 1, T_DT), sushi_fc_ld(embed, me_off + j + 2, T_DT), sushi_fc_ld(embed, me_off + j + 3, T_DT)), s);
        for (; j < R; ++j) s.x = metal::fma(sushi_fc_ld(head, w_off + j, T_DT), sushi_fc_ld(embed, me_off + j, T_DT), s.x);
      }
    }
    const float val = logits[size_t(k) * V + v] + ((s.x + s.y) + (s.z + s.w));
    if (WRITE_ROW) row[v] = val;
    if (val > best_val || (best_idx == 0x7fffffff && val == best_val)) {
      best_val = val;
      best_idx = v;
    }
  }
}
threadgroup float sg_val[TG / 32], sg_c[TG / 32];
threadgroup int sg_idx[TG / 32];
const float smx = metal::simd_max(best_val);
const int sbi = metal::simd_min(best_val == smx ? best_idx : 0x7fffffff);
if (lane == 0u) { sg_val[sg] = smx; sg_idx[sg] = sbi; }
if (tgx == 0u) {
  float c = 0.0f;
  for (int i = int(tid); i < D + R; i += TG) {
    const float xv = i < D ? sushi_fc_ld(hout, size_t(k) * D + i, HT_DT) : (R <= 512 ? t_me[i - D] : sushi_fc_ld(embed, me_off + (i - D), T_DT));
    c = metal::fma(xv, cw[i], c);
  }
  c = metal::simd_sum(c);
  if (lane == 0u) sg_c[sg] = c;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0u) {
  const float lv = lane < (TG / 32u) ? sg_val[lane] : -INFINITY;
  const int li = lane < (TG / 32u) ? sg_idx[lane] : 0x7fffffff;
  const float bmx = metal::simd_max(lv);
  const int bbi = metal::simd_min(lv == bmx ? li : 0x7fffffff);
  if (lane == 0u) {
    part_val[tgx] = bmx;
    part_idx[tgx] = bbi;
  }
  if (tgx == 0u) {
    const float cs = metal::simd_sum(lane < (TG / 32u) ? sg_c[lane] : 0.0f);
    if (lane == 0u) conf[0] = cs;
  }
}
