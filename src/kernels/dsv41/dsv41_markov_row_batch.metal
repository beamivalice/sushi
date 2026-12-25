const uint tid = thread_index_in_threadgroup, tgx = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int V = logits_shape[1], D = hout_shape[1];
const int G = int(threadgroups_per_grid.x);
const int total_tiles = (V + TG - 1) / TG;
const int base_tiles = total_tiles / G;
const int rem_tiles = total_tiles % G;
const int tile_lo = int(tgx) * base_tiles + metal::min(int(tgx), rem_tiles);
const int tile_hi = tile_lo + base_tiles + (int(tgx) < rem_tiles ? 1 : 0);
alignas(16) threadgroup float t_me[M * 256];
for (int r = 0; r < M; ++r) {
  const size_t me_off = size_t(prevs[r]) * R;
  for (int j = int(tid); j < R; j += TG) t_me[r * 256 + j] = sushi_fc_ld(embed, me_off + j, T_DT);
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float best_val[M];
int best_idx[M];
#pragma clang loop unroll(full)
for (int r = 0; r < M; ++r) { best_val[r] = -INFINITY; best_idx[r] = 0x7fffffff; }
for (int t = tile_lo; t < tile_hi; ++t) {
  const int v = t * TG + int(tid);
  if (v < V) {
    const size_t w_off = size_t(v) * R;
    float4 s[M];
    #pragma clang loop unroll(full)
    for (int r = 0; r < M; ++r) s[r] = float4(0.0f);
    int j = 0;
    if ((R & 3) == 0) {
      for (; j + 4 <= R; j += 4) {
        const float4 wf = sushi_fc_ld4(head, w_off + j, T_DT);
        #pragma clang loop unroll(full)
        for (int r = 0; r < M; ++r) {
          const float4 mv = *(const threadgroup float4*)(t_me + r * 256 + j);
          s[r] = metal::fma(wf, mv, s[r]);
        }
      }
    } else {
      for (; j + 4 <= R; j += 4) {
        const float4 wf = float4(sushi_fc_ld(head, w_off + j, T_DT), sushi_fc_ld(head, w_off + j + 1, T_DT), sushi_fc_ld(head, w_off + j + 2, T_DT), sushi_fc_ld(head, w_off + j + 3, T_DT));
        #pragma clang loop unroll(full)
        for (int r = 0; r < M; ++r) s[r] = metal::fma(wf, *(const threadgroup float4*)(t_me + r * 256 + j), s[r]);
      }
      for (; j < R; ++j) {
        const float wf = sushi_fc_ld(head, w_off + j, T_DT);
        #pragma clang loop unroll(full)
        for (int r = 0; r < M; ++r) s[r].x = metal::fma(wf, t_me[r * 256 + j], s[r].x);
      }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < M; ++r) {
      const float val = logits[size_t(rows[r]) * V + v] + ((s[r].x + s[r].y) + (s[r].z + s[r].w));
      if (WRITE_ROW) row[size_t(r) * V + v] = val;
      if (val > best_val[r] || (best_idx[r] == 0x7fffffff && val == best_val[r])) {
        best_val[r] = val;
        best_idx[r] = v;
      }
    }
  }
}
threadgroup float sg_val[M * (TG / 32)], sg_c[M * (TG / 32)];
threadgroup int sg_idx[M * (TG / 32)];
#pragma clang loop unroll(full)
for (int r = 0; r < M; ++r) {
  const float smx = metal::simd_max(best_val[r]);
  const int sbi = metal::simd_min(best_val[r] == smx ? best_idx[r] : 0x7fffffff);
  if (lane == 0u) { sg_val[r * (TG / 32) + sg] = smx; sg_idx[r * (TG / 32) + sg] = sbi; }
}
if (tgx == 0u) {
  for (int r = 0; r < M; ++r) {
    const int rk = rows[r];
    float c = 0.0f;
    for (int i = int(tid); i < D + R; i += TG) {
      const float xv = i < D ? sushi_fc_ld(hout, size_t(rk) * D + i, HT_DT) : t_me[r * 256 + (i - D)];
      c = metal::fma(xv, cw[i], c);
    }
    c = metal::simd_sum(c);
    if (lane == 0u) sg_c[r * (TG / 32) + sg] = c;
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0u) {
  for (int r = 0; r < M; ++r) {
    const float lv = lane < (TG / 32u) ? sg_val[r * (TG / 32) + lane] : -INFINITY;
    const int li = lane < (TG / 32u) ? sg_idx[r * (TG / 32) + lane] : 0x7fffffff;
    const float bmx = metal::simd_max(lv);
    const int bbi = metal::simd_min(lv == bmx ? li : 0x7fffffff);
    if (lane == 0u) {
      part_val[size_t(r) * G + tgx] = bmx;
      part_idx[size_t(r) * G + tgx] = bbi;
    }
    if (tgx == 0u) {
      const float cs = metal::simd_sum(lane < (TG / 32u) ? sg_c[r * (TG / 32) + lane] : 0.0f);
      if (lane == 0u) conf[r] = cs;
    }
  }
}
