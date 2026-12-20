//! Trunk GDN & SwiGLU MSL kernel sources (src/trunk_kernels.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.
const std = @import("std");

pub fn gdnKernelSource(comptime vectorized: bool, comptime capture_seq: bool) [:0]const u8 {
    const g_setup = if (vectorized)
        "auto g_ = g + (b_idx * T * Hv + hv_idx) * Dk;"
    else
        "auto g_ = g + b_idx * T * Hv;";
    const g_off = if (vectorized)
        "((size_t(b_idx) * T * Hv + hv_idx) * Dk)"
    else
        "(size_t(b_idx) * T * Hv)";
    const g_access = if (vectorized) "g_[s_idx]" else "g_[hv_idx]";
    const g_fc_access = if (vectorized) "sushi_fc_ld(g, g_off + s_idx, GT_DT)" else "sushi_fc_ld(g, g_off + hv_idx, GT_DT)";
    const g_advance = if (vectorized) "  g_ += Hv * Dk;" else "  g_ += Hv;";
    const g_fc_advance = if (vectorized) "  g_off += Hv * Dk;" else "  g_off += Hv;";
    const seq_base = if (capture_seq)
        \\#ifdef SUSHI_METALLIB
        \\  const size_t seq_base_off = (size_t(n) * Dv + dv_idx) * Dk;
        \\#else
        \\  auto seq_base = (n * Dv + dv_idx) * Dk;
        \\#endif
        \\
    else
        "";
    const seq_write = if (capture_seq)
        \\  if (t + 1 < T) {
        \\#ifdef SUSHI_METALLIB
        \\    const size_t seq_off = size_t(t) * size_t(seq_stride) + seq_base_off;
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < N_PER_T_CAP; ++i) {
        \\      if (i >= n_per_t) break;
        \\      auto s_idx = n_per_t * dk_idx + i;
        \\      sushi_fc_st(state_seq, seq_off + s_idx, state[i], StT_DT);
        \\      state[i] = sushi_fc_round(state[i], StT_DT);
        \\    }
        \\#else
        \\    auto t_state = state_seq + t * seq_stride + seq_base;
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < N_PER_T_CAP; ++i) {
        \\      if (i >= n_per_t) break;
        \\      auto s_idx = n_per_t * dk_idx + i;
        \\      t_state[s_idx] = static_cast<StT>(state[i]);
        \\      state[i] = static_cast<float>(t_state[s_idx]);
        \\    }
        \\#endif
        \\  }
        \\
    else
        "";
    // comptimePrint re-terminates the concatenation: the `if` expressions above
    // are slices, so `++` alone would drop the NUL the mlx-c entry point needs.
    const body = "auto n = thread_position_in_grid.z;\n" ++
        "auto b_idx = n / Hv;\n" ++
        "auto hv_idx = n % Hv;\n" ++
        "auto hk_idx = hv_idx / (Hv / Hk);\n" ++
        "const int n_per_t = Dk / 32;\n" ++
        "#ifdef SUSHI_METALLIB\n" ++
        "constexpr int N_PER_T_CAP = 8;\n" ++
        "#else\n" ++
        "constexpr int N_PER_T_CAP = Dk / 32;\n" ++
        "#endif\n" ++
        "\n" ++
        "#ifdef SUSHI_METALLIB\n" ++
        "size_t q_off = (size_t(b_idx) * T * Hk * Dk) + size_t(hk_idx) * Dk;\n" ++
        "size_t k_off = q_off;\n" ++
        "size_t v_off = (size_t(b_idx) * T * Hv * Dv) + size_t(hv_idx) * Dv;\n" ++
        "size_t y_off = v_off;\n" ++
        "size_t g_off = " ++ g_off ++ ";\n" ++
        "size_t beta_off = size_t(b_idx) * T * Hv;\n" ++
        "#else\n" ++
        "auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;\n" ++
        "auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;\n" ++
        "auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;\n" ++
        "y += b_idx * T * Hv * Dv + hv_idx * Dv;\n" ++
        "#endif\n" ++
        "auto dk_idx = thread_position_in_threadgroup.x;\n" ++
        "auto dv_idx = thread_position_in_grid.y;\n" ++
        "\n" ++
        "#ifdef SUSHI_METALLIB\n" ++
        "const size_t i_state_off = (size_t(n) * Dv + dv_idx) * Dk;\n" ++
        "const size_t o_state_off = (size_t(n) * Dv + dv_idx) * Dk;\n" ++
        "#else\n" ++
        "auto i_state = state_in + (n * Dv + dv_idx) * Dk;\n" ++
        "auto o_state = state_out + (n * Dv + dv_idx) * Dk;\n" ++
        "#endif\n" ++
        seq_base ++
        "\n" ++
        "float state[N_PER_T_CAP];\n" ++
        "#pragma clang loop unroll(full)\n" ++
        "for (int i = 0; i < N_PER_T_CAP; ++i) {\n" ++
        "  if (i >= n_per_t) break;\n" ++
        "  auto s_idx = n_per_t * dk_idx + i;\n" ++
        "#ifdef SUSHI_METALLIB\n" ++
        "  state[i] = sushi_fc_ld(state_in, i_state_off + s_idx, StT_DT);\n" ++
        "#else\n" ++
        "  state[i] = static_cast<float>(i_state[s_idx]);\n" ++
        "#endif\n" ++
        "}\n" ++
        "\n" ++
        "#ifndef SUSHI_METALLIB\n" ++
        g_setup ++ "\n" ++
        "auto beta_ = beta + b_idx * T * Hv;\n" ++
        "#endif\n" ++
        "\n" ++
        "for (int t = 0; t < T; ++t) {\n" ++
        "  float kv_mem = 0.0f;\n" ++
        "  #pragma clang loop unroll(full)\n" ++
        "  for (int i = 0; i < N_PER_T_CAP; ++i) {\n" ++
        "    if (i >= n_per_t) break;\n" ++
        "    auto s_idx = n_per_t * dk_idx + i;\n" ++
        "#ifdef SUSHI_METALLIB\n" ++
        "    state[i] = state[i] * " ++ g_fc_access ++ ";\n" ++
        "    kv_mem += state[i] * sushi_fc_ld(k, k_off + s_idx, InT_DT);\n" ++
        "#else\n" ++
        "    state[i] = state[i] * " ++ g_access ++ ";\n" ++
        "    kv_mem += state[i] * k_[s_idx];\n" ++
        "#endif\n" ++
        "  }\n" ++
        "  kv_mem = simd_sum(kv_mem);\n" ++
        "\n" ++
        "  auto delta =\n" ++
        "#ifdef SUSHI_METALLIB\n" ++
        "      (sushi_fc_ld(v, v_off + dv_idx, InT_DT) - kv_mem) * sushi_fc_ld(beta, beta_off + hv_idx, BT_DT);\n" ++
        "#else\n" ++
        "      (v_[dv_idx] - kv_mem) * beta_[hv_idx];\n" ++
        "#endif\n" ++
        "\n" ++
        "  float out = 0.0f;\n" ++
        "  #pragma clang loop unroll(full)\n" ++
        "  for (int i = 0; i < N_PER_T_CAP; ++i) {\n" ++
        "    if (i >= n_per_t) break;\n" ++
        "    auto s_idx = n_per_t * dk_idx + i;\n" ++
        "#ifdef SUSHI_METALLIB\n" ++
        "    state[i] = state[i] + sushi_fc_ld(k, k_off + s_idx, InT_DT) * delta;\n" ++
        "    out += state[i] * sushi_fc_ld(q, q_off + s_idx, InT_DT);\n" ++
        "#else\n" ++
        "    state[i] = state[i] + k_[s_idx] * delta;\n" ++
        "    out += state[i] * q_[s_idx];\n" ++
        "#endif\n" ++
        "  }\n" ++
        "  out = simd_sum(out);\n" ++
        "  if (thread_index_in_simdgroup == 0) {\n" ++
        "#ifdef SUSHI_METALLIB\n" ++
        "    sushi_fc_st(y, y_off + dv_idx, out, OutT_DT);\n" ++
        "#else\n" ++
        "    y[dv_idx] = static_cast<OutT>(out);\n" ++
        "#endif\n" ++
        "  }\n" ++
        seq_write ++
        "#ifdef SUSHI_METALLIB\n" ++
        "  q_off += Hk * Dk;\n" ++
        "  k_off += Hk * Dk;\n" ++
        "  v_off += Hv * Dv;\n" ++
        "  y_off += Hv * Dv;\n" ++
        g_fc_advance ++ "\n" ++
        "  beta_off += Hv;\n" ++
        "#else\n" ++
        "  q_ += Hk * Dk;\n" ++
        "  k_ += Hk * Dk;\n" ++
        "  v_ += Hv * Dv;\n" ++
        "  y += Hv * Dv;\n" ++
        g_advance ++ "\n" ++
        "  beta_ += Hv;\n" ++
        "#endif\n" ++
        "}\n" ++
        "#pragma clang loop unroll(full)\n" ++
        "for (int i = 0; i < N_PER_T_CAP; ++i) {\n" ++
        "  if (i >= n_per_t) break;\n" ++
        "  auto s_idx = n_per_t * dk_idx + i;\n" ++
        "#ifdef SUSHI_METALLIB\n" ++
        "  sushi_fc_st(state_out, o_state_off + s_idx, state[i], StT_DT);\n" ++
        "#else\n" ++
        "  o_state[s_idx] = static_cast<StT>(state[i]);\n" ++
        "#endif\n" ++
        "}\n";
    return std.fmt.comptimePrint("{s}", .{body});
}
pub const GDN_KERNEL_HEADER =
    \\inline float sushi_log1p(float x) {
    \\    float xp1 = 1.0f + x;
    \\    if (xp1 == metal::numeric_limits<float>::max()) { return metal::numeric_limits<float>::max(); }
    \\    if (xp1 == 1.0f) { return x; }
    \\    return x * (metal::log(xp1) / (xp1 - 1.0f));
    \\}
;
pub const SWIGLU_SOURCE =
    \\uint i = thread_position_in_grid.x;
    \\if (i >= uint(N_size)) return;
    \\T g = gate[i];
    \\T sig = sigtab[as_type<ushort>(g)];
    \\// mlx Multiply (binary_ops.h), twice: silu(g) = g * sigmoid(g), then * up.
    \\T act = g * sig;
    \\y[i] = act * up[i];
;
