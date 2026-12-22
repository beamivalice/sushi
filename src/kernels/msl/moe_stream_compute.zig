//! MoE streaming expert-pick MSL kernel source (src/moe_stream_compute.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const EXPERT_PICK_SOURCE =
    \\uint t = thread_position_in_threadgroup.x;
    \\uint T = threads_per_threadgroup.x;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg = simdgroup_index_in_threadgroup;
    \\threadgroup bool taken[1024];
    \\threadgroup int sel[32];
    \\threadgroup int order[32];
    \\threadgroup int nmiss;
    \\threadgroup float red_v[32];
    \\threadgroup int red_i[32];
    \\for (uint e = t; e < uint(E); e += T) taken[e] = false;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (t == 0) {
    \\  int n = 0;
    \\  for (int p = 0; p < K; ++p) {
    \\    int e = ids[p];
    \\    sel[p] = e;
    \\    taken[e] = true;
    \\    if (map[e] >= 0) continue;
    \\    int at = n;
    \\    while (at > 0 && logits[ids[order[at - 1]]] < logits[e]) { order[at] = order[at - 1]; at -= 1; }
    \\    order[at] = p;
    \\    n += 1;
    \\  }
    \\  nmiss = n;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float g = gap[0];
    \\for (int i = 0; i < nmiss; ++i) {
    \\  int pos = order[i];
    \\  int missed = sel[pos];
    \\  if (int(starved[missed]) >= LIMIT) continue;
    \\  float lm = logits[missed];
    \\  float best_v = -INFINITY;
    \\  int best_i = -1;
    \\  for (uint e = t; e < uint(E); e += T) {
    \\    if (taken[e] || map[e] < 0) continue;
    \\    float v = logits[e];
    \\    if (!(v - lm >= g) || !(v > best_v)) continue;
    \\    best_v = v;
    \\    best_i = int(e);
    \\  }
    \\  for (uint off = 16; off > 0; off >>= 1) {
    \\    float ov = simd_shuffle_down(best_v, off);
    \\    int oi = simd_shuffle_down(best_i, off);
    \\    if (lane + off < 32 && oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) { best_v = ov; best_i = oi; }
    \\  }
    \\  if (lane == 0) { red_v[sg] = best_v; red_i[sg] = best_i; }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (t == 0) {
    \\    float bv = -INFINITY;
    \\    int bi = -1;
    \\    for (uint s2 = 0; s2 < (T + 31) / 32; ++s2) {
    \\      int oi = red_i[s2];
    \\      float ov = red_v[s2];
    \\      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    \\    }
    \\    if (bi >= 0) { sel[pos] = bi; taken[bi] = true; }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\if (t < uint(K)) {
    \\  int e = sel[t];
    \\  picked[t] = e;
    \\  slots[t] = max(map[e], 0);
    \\}
;
