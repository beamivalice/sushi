// Kernels, scalar/table helpers, and dispatch telemetry extracted from trunk.zig.

const std = @import("std");
const mtp_mod = @import("mtp.zig");
const mlx = @import("mlx.zig");
const mrope = @import("mrope.zig");
const attn_kernels = @import("attn_kernels.zig");
const verify_qmm = @import("verify_qmm.zig");
const moe_router = @import("moe_router.zig");
const forward_diag = @import("forward_diag.zig");
const QsaCfgCache = attn_kernels.QsaCfgCache;
const ShapeKey = moe_router.ShapeKey;
const cachedScalarInt = verify_qmm.cachedScalarInt;
const model_mod = @import("model.zig");
const trunk = @import("trunk.zig");
const log = @import("log.zig");
const io_util_mod = @import("io_util.zig");
const ModelConfig = model_mod.ModelConfig;

// ── GatedDeltaNet fused Metal kernel ──
// Ported from mlx-lm/models/gated_delta.py: `_make_gated_delta_kernel(has_mask=False, vectorized=False)`.
// Processes the entire T-step delta recurrence in a single kernel dispatch, eliminating
// the per-token kernel-launch overhead that otherwise caps prefill at ~330 tok/s on
// Qwen 3.5/3.6 MoE. Template args (Dk, Dv, Hk, Hv) specialize the kernel; inputs carry
// the runtime shapes. State math runs in float32 for numerical stability regardless
// of the input/state storage dtype.
// The recurrence exists ONCE, specialized on two independent axes:
//
//   `vectorized` — where the forget gate lives. Flash-Next's GatedDeltaNet has one
//     scalar per (token, value head), so `g` is [B,T,Hv]. KDA (Kimi Delta
//     Attention, GLM) gates per KEY CHANNEL, so `g` is [B,T,Hv,Dk]
//     and each state element decays by its own factor. Mirrors mlx-lm's
//     `_make_gated_delta_kernel(vectorized=…)`, which parameterizes the same
//     three lines.
//
//   `capture_seq` — spec-decode support, used ONLY on the verify forward (small
//     T >= 2). Besides the FINAL state (`state_out`, written from registers like
//     the stock kernel) it records the state after every INTERMEDIATE timestep
//     into `state_seq` ([T-1, B, Hv, Dv, Dk]), so partial-accept rollback restores
//     the accepted position by SLICING — no re-forward of the accepted prefix (the
//     costly part on a 48-layer trunk). Decode and prefill never pay for it.
//     `seq_stride` = (B*Hv)*Dv*Dk = the per-timestep element stride into
//     `state_seq` (passed as a scalar, mirroring `T`).
//     Capture-tail trim (`proof/ssm-gdn/SsmRollback.lean`: `stock_trim`,
//     `trimmed_saving`): only rows `0..T-2` (`t + 1 < T`) are allocated and
//     written — a partial accept reads index `accepted <= T-2` (index `T-1` would
//     be a full accept, which keeps `state_out` via the normal flow), saving one
//     full recurrent state matrix per layer and avoiding a redundant global write.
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

/// One compiled kernel per (vectorized, capture_seq) pair. Each comptime
/// instantiation gets its own cache slot; the Metal name must differ per
/// variant or MLX hands back the wrong compiled function.
pub fn getGdnKernelFor(comptime vectorized: bool, comptime capture_seq: bool) !mlx.mlx_fast_metal_kernel {
    // The two `const`s are load-bearing: a struct declared inside a function
    // that captures NOTHING from the comptime parameters is memoized to ONE
    // type across every instantiation, so all four variants would share a
    // single cache slot and the first kernel compiled would be handed back for
    // the rest (a seq kernel answering a non-seq call = wrong output count).
    const Cache = struct {
        const is_vectorized = vectorized;
        const is_capture_seq = capture_seq;
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const input_names = if (capture_seq)
        [_][*:0]const u8{ "q", "k", "v", "g", "beta", "state_in", "T", "seq_stride" }
    else
        [_][*:0]const u8{ "q", "k", "v", "g", "beta", "state_in", "T" };
    const output_names = if (capture_seq)
        [_][*:0]const u8{ "y", "state_seq", "state_out" }
    else
        [_][*:0]const u8{ "y", "state_out" };
    const name = "gated_delta_step" ++
        (if (capture_seq) "_seq" else "") ++
        (if (vectorized) "_vec" else "");
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        name,
        in_vec,
        out_vec,
        gdnKernelSource(vectorized, capture_seq),
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    Cache.kernel = kernel;
    return kernel;
}

pub fn getGdnKernel(vector_gate: bool) !mlx.mlx_fast_metal_kernel {
    return if (vector_gate) getGdnKernelFor(true, false) else getGdnKernelFor(false, false);
}

// ── Verify-width split-K quantized matmul (spec-decode fast path) ──
//
// Stock MLX qmm is tuned for M=1 decode (qmv) and large-M prefill (steel);
// the M=2..8-row shapes of speculative VERIFY forwards (and small decode
// batches) fall in a dead zone that underuses memory bandwidth, and at huge
// N (lm_head) the tiny-tile grid thrashes the scheduler. This kernel is a
// port of MTPLX's split-K verify family (mtplx/verify_kernels.py,
// Apache-2.0; design + measurement ledger in that file's header — their
// in-context winner over the wide multi-simdgroup tile): each threadgroup
// owns FOUR output columns, the K reduction splits across K_PARTS
// simdgroups (2 for big N, 4 for small N — deep occupancy queues + latency
// hiding under mixed scheduling with attention/GDN kernels), per-column
// sequential dequant+FMA chains (the interleaved construction measurably
// loses), fp32 accumulation, one threadgroup-barrier partial reduction.
// MROWS/GS/K_PARTS ride as template ints so MLX caches one specialization
// per shape class. 4-bit affine only (the shipping trunk class); everything
// else falls through to stock qmm. Numerics: fp32 accumulate in a different
// order than stock → bf16 tail-ULP class differences (same accepted class
// as every fused kernel here); parity pinned by the verifyQmm test.
//
// NAX lane (M5-class machines): on "applegpu_g17" GPUs under macOS >= 26.2
// a fixed 16x32x16 tensor-ops tile (MetalPerformancePrimitives matmul2d on
// the per-core matrix units) extends the family to M 8..16 — past the
// plain-SIMD register cliff at M=8 (T(7) rounds measured 636 ms vs 115
// stock on the M4) — covering deep MTP verify widths (seq 8..9), the merged
// MTP-head forward at high accepted counts, lm_head at M 8..16, and small
// decode batches. Third-generation port; keep the attribution chain:
// DFlash (arXiv:2602.06036) → bstnxbt/dflash-mlx verify_qmm.py (Apache-2.0)
// → MTPLX nax_verify.py (Apache-2.0: the M-padding dispatch, env gating,
// availability probes) → us (plan: todo-m5-nax.md). The kernel object is
// NEVER built — not just never dispatched — where the probe is false:
// matmul2d<.., execution_simdgroup> pipeline creation can fail on non-G17
// hardware. Switch: SUSHI_FORCE_GPU_FAMILY_FALLBACK=1 pretends the units are absent (QA
// rehearsal of the exact M1-M4 path on an M5).

// ── NAX m16 verify tile (M5-class matrix units; see the section comment
// above for provenance, gating, and the never-build-off-probe rule) ──

// ── Fused prefill attention at the head dims MLX has no kernel for ──
//
// MLX's fused SDPA (steel_attention) ships bd 64/96/128 and a 256 dsplit and
// nothing else, so two widths fall back to the composed path that
// MATERIALIZES a [heads, chunk, total_kv] bf16 score tensor per layer: 256
// (a head_dim 256 trunk — 26.8 GB/layer at a 102K prompt,
// the long-context OOM class commit 7550895 budgeted around), and the
// asymmetric 192/128 that mimo_v2's global layers and MLA score at (32 GiB at
// a 512k prompt). `BDK`/`BDV` are the two widths; see `fusedPdDims`. This kernel started as a
// faithful self-contained port of MLX's steel attention (FA-2 online
// softmax, float32 accumulation, exp2 softmax) specialized to BD=256; the
// v2 tiles (BQ=64, BK=32, 8 simdgroups, register-resident Q, uint4 staging
// — see the geometry comment above ATTN_PD_KERNEL_SOURCE) are our own,
// picked by micro-bench sweep. An optional sliding-window band covers
// sliding-window layers ("array" mask during prefill) too, and an optional
// per-head sink column mimo_v2's sliding layers. The score tensor
// never exists — O(tile) working memory — so the three prefill OOM guards
// (prefill_plan.boundedPrefillChunk / prefillEvalCadence / server.prefillMemoryNeeded)
// drop their score term via `prefillHeadDimFused` when this kernel is active.
//
// Scope: seq_len > 1 (prefill), any batch, GQA (Hq % Hk == 0), bf16, causal
// bottom-right alignment (query row r sits at absolute KV position
// kL - qL + r, matching MLX "causal" and createSlidingWindowMask semantics).
// K/V may be non-contiguous cache views (strides used; innermost dim must be
// contiguous — guaranteed for slices along T). The OOM guards and the
// dispatch share one predicate, so they cannot drift.

// The Metal JIT of a cooperative-tensor kernel happens at first eval, not at
// construction, so `qsaNaxArm` runs it once (tiny apply + eval, inference
// thread) and a failure latches the stock gather for the process.

pub const SingleVerifyFeature = enum { routing, down_reduce, hc_graph };
/// The widest single-stream verify: `MAX_DEPTH` drafts and the round's first token.
pub const SINGLE_VERIFY_ROWS_MAX: c_int = mtp_mod.MAX_DEPTH + 1;
pub const SharedProjKind = enum { qmatmul, mtp_rows, verify_rows };

// The lane -> (row, col) map (`fm`/`fn`) is the matmul2d cooperative-fragment layout,
// hand-derived from the SDK; every A, B and C fragment must use it. K stays 8 ascending
// 16-deep `op.run` calls: that is the stock tf32 GEMM's order and the bit-identity contract.

/// The encoder's view of the projections a forward runs: `record(ctx, w, x)` before each `x @ w` that goes
/// through `Trunk.qmatmul`, with `w` the loaded weight handle. Null outside the encoder.
pub const LinearTap = struct {
    ctx: *anyopaque,
    record: *const fn (ctx: *anyopaque, w: mlx.mlx_array, x: mlx.mlx_array) void,
};
pub fn sharedGateRowsEligible(widths: []const c_int) bool {
    return sharedGateRowsEligibleFor(widths, 32);
}

pub fn sharedGateRowsEligibleFor(widths: []const c_int, max_rows: c_int) bool {
    if (widths.len < 2 or widths.len > max_rows) return false;
    var total: c_int = 0;
    for (widths) |width| {
        if (width < 1 or width > SINGLE_VERIFY_ROWS_MAX) return false;
        total += width;
    }
    return total <= max_rows;
}

/// This checkpoint's YaRN spectrum: the config's rope geometry (theta, the
/// rotating slice, the pre-trained window) resolved into `mrope.Yarn`, the one
/// implementation of HF's `_compute_yarn_parameters` in the engine. Only
/// meaningful when `config.rope_yarn`.
pub fn yarnSpec(config: *const ModelConfig) mrope.Yarn {
    return .{
        .theta = config.rope_theta,
        .factor = config.yarn_factor,
        .orig_max = config.yarn_orig_max_pos,
        .rotary_dim = config.yarnRotaryDim(),
        .beta_fast = config.yarn_beta_fast,
        .beta_slow = config.yarn_beta_slow,
        .truncate = config.yarn_truncate,
    };
}

/// The mscale the host cos/sin tables are multiplied by: HF's `attention_factor`
/// when the checkpoint scales its rope, 1.0 (a no-op) when it does not.
pub fn yarnMscale(config: *const ModelConfig) f64 {
    return if (config.rope_yarn) config.yarn_attention_factor else 1.0;
}

/// HF `_compute_yarn_parameters` → the per-dim RoPE DENOMINATOR array (`freqs`)
/// that mlx_fast_rope consumes: mlx computes angle = position / freqs[i], so we
/// return 1/inv_freq where inv_freq is the YaRN-corrected inverse frequency.
/// `out.len` must equal the rotary half-dim (= int(head_dim * partial) / 2).
/// Pure f64 math (no MLX) so it unit-tests directly against reference values.
/// The spectrum itself lives in `mrope.Yarn` — shared with the host cos/sin
/// tables, which need inv_freq and not the reciprocal — so the device and host
/// rope paths can never drift apart. `truncate` is the HF flag (an omitted
/// flag means true).
pub fn computeYarnFreqs(
    out: []f64,
    head_dim: u32,
    partial: f32,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    orig_max: u32,
    truncate: bool,
) void {
    const spec = mrope.Yarn{
        .theta = base,
        .factor = factor,
        .orig_max = orig_max,
        .rotary_dim = @intFromFloat(@floor(@as(f64, @floatFromInt(head_dim)) * @as(f64, partial))),
        .beta_fast = beta_fast,
        .beta_slow = beta_slow,
        .truncate = truncate,
    };
    spec.invFreq(out);
    for (out) |*v| v.* = 1.0 / v.*;
}

pub fn rowsOf(x: mlx.mlx_array) u64 {
    const sh = mlx.getShape(x);
    var n: u64 = 1;
    for (sh[0..sh.len -| 1]) |d| n *= @intCast(d);
    return n;
}

pub const diagEnvOn = io_util_mod.diagEnvOn;
pub const diagEnvOnCached = io_util_mod.diagEnvOnCached;
pub const QkAngleSlot = struct {
    offset: c_int = -1,
    rd: c_int = 0,
    rows: c_int = 0,
    mscale: f32 = 1.0,
    arr: mlx.mlx_array = .{ .ctx = null },
};

// ── Fused decode QK-norm+RoPE (mlxfast 9e06de6 class) ──
//
// At decode the chain q/k reshape → per-head RMSNorm → transpose → RoPE
// (→ YaRN mscale on scaled layers) is strictly serial — SDPA needs its
// output and nothing overlaps it — and costs 4-6 dispatches per layer for a
// few KB of work. One 32-thread-per-head kernel does all of it. cos/sin are
// never re-derived: a per-token PROBE row (ones|zeros through the stock
// `mlx_fast_rope` at the token's offset) extracts the exact floats the stock
// kernel would use, cached per rope family for the forward (2 probe
// dispatches replace ~160 removed ones). Bit-identity with the composed
// chain is the acceptance bar (`qk norm rope fused` parity tests).

/// Multi-position variant: [rows * rd] f32, row p = the cos|sin row at
/// position `offset + p` — the probe is a [1,1,rows,rd] stack of ones|zeros
/// rows, so `mlx_fast_rope` stamps each row at its own position exactly as it
/// would the real tensor.
///
/// `mscale` multiplies the rows (YaRN's attention factor; 1.0 leaves the probe
/// exactly as the stock kernel computed it). Both halves of a rotary pair tile
/// the same frequency, so scaling the rows scales the rotation of the pair —
/// the same product the reference gets from `cos*af, sin*af`.
pub fn ropeAngleRows(
    s: mlx.mlx_stream,
    rd: c_int,
    base: mlx.mlx_optional_float,
    freqs: mlx.mlx_array,
    offset: c_int,
    rows: c_int,
    allocator: std.mem.Allocator,
    mscale: f32,
) !mlx.mlx_array {
    const n: usize = @intCast(rd);
    const nrows: usize = @intCast(rows);
    const buf = try allocator.alloc(f32, n * nrows);
    defer allocator.free(buf);
    for (buf, 0..) |*v, i| v.* = if ((i % n) < n / 2) 1.0 else 0.0;
    const shape = [_]c_int{ 1, 1, rows, rd };
    const probe = try mlx.newData(buf.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(probe);
    var rotated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rotated);
    try mlx.check(mlx.mlx_fast_rope(&rotated, probe, rd, false, base, 1.0, offset, freqs, s));
    if (mscale == 1.0) {
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        const flat_shape = [_]c_int{rows * rd};
        try mlx.check(mlx.mlx_reshape(&flat, rotated, &flat_shape, 1, s));
        return flat;
    }
    // `defer`, not `errdefer`: the reshape below is a view, so the handle is ours to drop on the
    // success path too (an errdefer leaked one array per decode tick to the MTLSharedEvent cap).
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    const ms = try mlx.newFloat(mscale);
    defer _ = mlx.mlx_array_free(ms);
    try mlx.check(mlx.mlx_multiply(&scaled, rotated, ms, s));
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    const flat_shape = [_]c_int{rows * rd};
    try mlx.check(mlx.mlx_reshape(&flat, scaled, &flat_shape, 1, s));
    return flat;
}

// ── Fused QK-norm+RoPE, hd-256 (mlxfast-challenge qwen35_attention_qk_rms_rope port) ──
//
// The hd-128 kernel above never fires on qwen4_exp full-attention layers
// (hd 256), so their decode AND verify
// widths paid the composed per-head RMSNorm → transpose → partial-RoPE chain.
// This is the 256-wide sibling: 64 threads per (head, position) row, RMS via
// the same simdgroup-partials tree `rms_single_row` uses, normalized row
// staged bf16 in threadgroup memory (one rounding — the value the separate
// rms kernel would have written), then the RD-dim rotation reads the staged
// row against a PER-POSITION angle table (`ropeAngleRows` probe — the stock
// kernel's own floats, never re-derived; the challenge computes cos/sin
// in-kernel, which trusts JIT transcendentals our house rule forbids).
// Output is head-major [B,H,S,D], so the transposes vanish. Covers S 1..32
// (verify widths + one-chunk tiny-prompt prefills; challenge raised the same
// gate 16 -> 32 in 033f622).
// Bit-identity with the composed chain is the acceptance bar.

// ── Packed GDN prework mixer (mlxfast-challenge qwen35_packed_gdn_prework port) ──
//
// ONE launch replacing the GDN prework chain at decode and verify widths
// (S 1..9) — conv-state concat + depthwise conv1d + SiLU + q/k/v split +
// reshapes + Q/K rmsNorm-and-scale + conv-state slice + the forget gate
// (exp(-exp(A_log)·softplus(a+dt_bias))) + beta (sigmoid(b)) — ~14
// dispatches per GDN layer per step. Six outputs: normed/scaled Q and K,
// activated V, the next 3-row conv state, g and beta.
// The gate rides the SAME formulas MLX's compiled gate closure emits
// (precise exp, utils.h log1p, GT add rounding), so it is bit-identical
// to `computeGdnGate`; the in-kernel sigmoid (SiLU half, beta) is MLX's own
// unary formula (exp-of-abs form) — the challenge swept all 65,280 finite
// bf16 inputs against it: bit-exact everywhere.
// q/k/v, b and a are read through (offset, row stride) pairs (a combined
// projection could hand them over without slice copies).
// S < 3 rows of the next conv state come from the OLD state (row r reads
// concat(conv_state, qkv)[r + S]); before this generalization the kernel
// was gated to S >= 3 and decode ran the composed chain. Bit-identity with
// the composed chain is the acceptance bar. Test seams `gdn_prework_override` (whole kernel)
// and `gdn_decode_fused_override` (S < 3, in-kernel gate, norm-gate: the pre-fusion decode
// path) select the composed chain.
pub const GDN_KERNEL_HEADER =
    \\inline float sushi_log1p(float x) {
    \\    float xp1 = 1.0f + x;
    \\    if (xp1 == metal::numeric_limits<float>::max()) { return metal::numeric_limits<float>::max(); }
    \\    if (xp1 == 1.0f) { return x; }
    \\    return x * (metal::log(xp1) / (xp1 - 1.0f));
    \\}
;

// ── Fused QSA pooled-key upkeep ──

// ── Fused residual add + RMSNorm ──
//
// `h = h + branch; normed = rms_norm(h, w)` is two dispatches, and unlike the
// attention gate they are STRICTLY serial with everything around them: the norm
// waits on the add, the projections wait on the norm. Every transformer layer
// in the shared MoE loop pays it.
//
// The kernel is `rms_single_row` (rms_norm.metal) with the add folded into its
// load, and it keeps MLX's launch geometry — ceil(AXIS/4) threads, four
// CONSECUTIVE elements each, `simd_sum` per simdgroup, a zero-initialised
// `local_sums` plane, then one `simd_sum` over the partials — so the reduction
// tree is the same tree on the same values, not merely the same total. The sum
// is rounded to T before it is squared, exactly where `mlx_add` writes it, and
// it is emitted as a second output because the residual is still needed.
// `metal::precise::rsqrt` is deliberately the precise variant, as upstream.
//
// MEASURED NEUTRAL-TO-NEGATIVE on the shared MoE loop, so only MiMo's
// fused-norm path wires it. Six pairs, both orders, on a
// machine under other GPU load so only the RATIO is meaningful: ON median
// 14.890 vs OFF 14.747 ms/forward, 4 of 6 pairs favouring OFF.
//
// The reason is instructive and is NOT the critical-path argument that sank the
// attention gate — this pair really is serial. It is that the fusion barely
// removes any WORK: add is 2 reads + 1 write of a 4 KB row, rms_norm is 1 read
// + 1 write, and the fused kernel still does 2 reads + 2 writes because the
// residual sum is needed downstream and has to be emitted. One 4 KB read saved,
// against giving up MLX's metallib-compiled `rms_single_row` for a JIT copy.
// So the round's rule has a second half: a fusion pays when it removes real
// work or a real serialization (the router's 256-wide sort, the SwiGLU's 3-op
// chain, two expert GEMV passes), not when it merely removes a launch around
// an op MLX already does well.

// ── Fused SwiGLU: silu(gate) * up in one dispatch ──
//
// `computeGeglu` only had a fused path for `gelu_approx`, so every SILU model ran sigmoid +
// multiply + multiply as three dispatches, and a MoE layer pays it TWICE
// (routed experts + shared expert). It sits on the expert chain's critical
// path, so the launches are not overlapped: paired
// A/B on a 40-layer MoE measured 13.12 -> 12.81 ms/forward, 3/3 pairs.
//
// Extending mlx_compile to the silu arm gets the same 2.4% but is NOT
// output-preserving — a same-binary greedy A/B diverged at token ~55, so the
// compiled elementwise fusion does not reproduce the chain's intermediate
// rounding. This kernel does: MLX's `Sigmoid` (the two-sided form) evaluated
// and ROUNDED TO T, then two `Multiply`s each promoting to float and rounding
// back, exactly as the three op kernels do.
// The sigmoid is a TABLE LOOKUP, not a recomputation, and that is the whole
// trick. Writing MLX's `Sigmoid` source verbatim is not enough to reproduce it:
// MLX's own kernels live in a metallib built with a different Metal math mode
// than the one `metal_kernel` JITs custom sources with (CompileOptions
// defaults to MathMode::Safe and mlx-c exposes no way to ask for another), so
// `1 / (1 + exp(|x|))` lands a rounding apart. An exhaustive sweep found it on
// exactly ONE of the 65536 bf16 patterns (-6.84375) — which random sampling
// missed and a 260-token greedy run hit within ~55 tokens, because a
// 8192-wide MLP draws 8192 values from that domain every layer.
//
// A 16-bit activation has only 65536 possible inputs, so `mlx_sigmoid` is
// evaluated over ALL of them once at first use and the kernel indexes the
// result by the input's bit pattern. Exact by construction, no transcendental
// in the hot loop, 128 KB resident. The two multiplies need no such care: a
// bf16/f16 product is exact in float, so one rounding is one rounding on any
// compiler.
pub const SWIGLU_SOURCE =
    \\uint i = thread_position_in_grid.x;
    \\if (i >= uint(N_size)) return;
    \\T g = gate[i];
    \\T sig = sigtab[as_type<ushort>(g)];
    \\// mlx Multiply (binary_ops.h), twice: silu(g) = g * sigmoid(g), then * up.
    \\T act = g * sig;
    \\y[i] = act * up[i];
;

/// The sigmoid of every 16-bit pattern of `dt`, made once a process on each side: an array belongs to the side that
/// made it (MLX's streams or the engine's). Shares one `SideCache` with `affine_int8_nax` so Cooler pre-warm and
/// `side_cache.dropAll(1)` manage both `sushi_swiglu` and fused `SwiGLU -> int8` together.
pub fn swigluSigTable(s: mlx.mlx_stream, dt: mlx.mlx_dtype, allocator: std.mem.Allocator) !mlx.mlx_array {
    return @import("affine_int8_nax.zig").swigluSigTable(s, dt, allocator);
}

var swiglu_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_engaged: bool = false;

fn swigluFusedEnabled() bool {
    return trunk.swiglu_fused_override orelse true;
}

fn getSwigluKernel() !mlx.mlx_fast_metal_kernel {
    if (swiglu_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "gate", "up", "sigtab", "N_size" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_swiglu",
        in_vec,
        out_vec,
        SWIGLU_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    swiglu_kernel = kernel;
    return kernel;
}

const SwigluCfgKey = struct { shape: ShapeKey, dtype: mlx.mlx_dtype };
var swiglu_cfgs = QsaCfgCache(SwigluCfgKey, 1){};

/// `silu(gate) * up`, elementwise, one dispatch. Null → caller keeps the chain.
/// Exact by construction (bit-level sigmoid table), so callers outside this
/// file (tts.zig's talker/code-predictor MLPs) reuse it rather than growing a
/// second kernel.
pub fn fusedSwiGLU(s: mlx.mlx_stream, gate: mlx.mlx_array, up: mlx.mlx_array) !?mlx.mlx_array {
    if (!swigluFusedEnabled()) return null;
    const dt = mlx.mlx_array_dtype(gate);
    if (dt != mlx.mlx_array_dtype(up)) return null;
    // FLOAT32 IS DECLINED ON PURPOSE. MLX ships its own kernels in a metallib
    // built with a different Metal math mode than the one `metal_kernel` JITs
    // custom sources with (CompileOptions defaults to MathMode::Safe, and
    // mlx-c exposes no way to ask for another), so an f32 `1 / (1 + exp(..))`
    // lands 1-2 ulps away from the stock sigmoid's. That is invisible in bf16
    // and f16 — both round the result far below the difference, and the test
    // pins them — but it is real in f32, and a fused path that is exact for
    // some dtypes and not others is worse than one that declines.
    if (dt != .bfloat16 and dt != .float16) return null;
    const gsh = mlx.getShape(gate);
    const ush = mlx.getShape(up);
    // No broadcasting: the gated MLP always pairs equal shapes, and a mismatch
    // here would silently read out of bounds rather than fail.
    if (gsh.len != ush.len or gsh.len == 0 or gsh.len > 5) return null;
    var n: i64 = 1;
    for (gsh, ush) |a, b| {
        if (a != b) return null;
        n *= a;
    }
    if (n <= 0 or n > std.math.maxInt(c_int)) return null;
    const ni: c_int = @intCast(n);

    const tg: c_int = @min(@as(c_int, 256), @max(@as(c_int, 32), @divTrunc(ni + 31, 32) * 32));
    const key = SwigluCfgKey{ .shape = ShapeKey.from(gsh), .dtype = dt };
    const swiglu_cfg = blk: {
        if (swiglu_cfgs.get(key)) |hit| break :blk hit[0];
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, gsh.ptr, gsh.len, dt));
        // Grid is rounded UP to the threadgroup so the launch is uniform; the
        // kernel's own bound check drops the tail threads.
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, @divTrunc(ni + tg - 1, tg) * tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
        swiglu_cfgs.put(key, .{config});
        break :blk config;
    };

    const sigtab = try swigluSigTable(s, dt, std.heap.c_allocator);
    const n_owned = mlx.engine.isStream(s);
    const n_arr = if (n_owned) try mlx.newInt(ni) else try cachedScalarInt(ni);
    defer if (n_owned) {
        _ = mlx.mlx_array_free(n_arr);
    };
    const inputs_arr = [_]mlx.mlx_array{ gate, up, sigtab, n_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kernel = try getSwigluKernel();
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, swiglu_cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outputs_vec, 0));
    if (!swiglu_engaged) {
        swiglu_engaged = true;
        log.info("[mlp] fused SwiGLU kernel engaged: n={d} tg={d}\n", .{ ni, tg });
    }
    return y;
}

/// Extra per-MoE-layer elementwise dispatches injected by the sizing probe
/// (`SUSHI_DISPATCH_PROBE`). 0 = off, which is every non-diagnostic run.
var dispatch_probe_cached: ?usize = null;
pub fn dispatchProbeCount() usize {
    if (dispatch_probe_cached) |v| return v;
    const raw = std.c.getenv("SUSHI_DISPATCH_PROBE");
    const n: usize = if (raw) |r| std.fmt.parseInt(usize, std.mem.sliceTo(r, 0), 10) catch 0 else 0;
    dispatch_probe_cached = n;
    return n;
}

pub fn decodeProfReport() void {
    const n = forward_diag.decode_prof.calls;
    if (n == 0) return;
    const per = struct {
        fn ms(ns: u64, calls: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(calls)) / 1.0e6;
        }
    };
    const e = per.ms(forward_diag.decode_prof.embed_ns, n);
    const a = per.ms(forward_diag.decode_prof.attn_ns, n);
    const m = per.ms(forward_diag.decode_prof.mlp_ns, n);
    const l = per.ms(forward_diag.decode_prof.lmhead_ns, n);
    const mr = per.ms(forward_diag.decode_prof.moe_router_ns, n);
    const mx_ = per.ms(forward_diag.decode_prof.moe_experts_ns, n);
    const ms_ = per.ms(forward_diag.decode_prof.moe_shared_ns, n);
    log.info("[decode-prof] n={d} serial/tok={d:.2}ms  embed={d:.2} attn={d:.2} mlp={d:.2} lmhead={d:.2} ms | moe: router={d:.2} experts={d:.2} shared={d:.2} ms\n", .{ n, e + a + m + l, e, a, m, l, mr, mx_, ms_ });
    forward_diag.decode_prof = .{};
}

// ── MoE decode gather-qmv kernel ──
// MLX's `gather_qmm` at decode width costs O(EXPERT BANK SIZE), not O(work), in
// any C/C++ process (it is flat under pip-Python with the identical dylib —
// measured E-sweep in the `MoE decode gather` µbench: 30/50/77/300 us at banks
// of 8/25/50/201 MB, all reading the SAME 10 experts). 141 gathers/token x 300 us
// is the whole 42 ms/token decode. `take` from the same 201 MB bank does
// NOT pay it, so indexed reads are fine; the penalty is specific to gather_qmm's
// addressing.
//
// The shipped workaround (`batchedExpertMm`: take + broadcast + batched qmm)
// dodges it but pays a materialization round-trip — read 9.8 MB of experts,
// write 9.8 MB, read 9.8 MB back = 3x the ideal traffic, which is exactly its
// measured 70 us against a 67 us bandwidth prediction. It cannot go faster.
//
// This kernel reads the bank IN PLACE with GPU-resident indices: one simdgroup
// per (expert slot, output row), each lane striding the packed row and reducing
// with simd_sum. Ideal traffic, no copy, no host sync for the top-K indices.
//
// `X_PER_EXPERT` picks the input layout: 0 = one shared x [K] (gate/up
// projections, every expert sees the same token), 1 = x [TOPK, K] (the down
// projection, where each expert consumes its own activation).

// ── Prefill-width dequant+GEMM qmm route ──
// Stock MLX qmm_t runs a 32x32x32 steel tile; at prefill widths (M >= 2048)
// on the qwen 27B shapes that underuses the compute units by ~10% (µbench,
// M4 Max: gate/up q4 M=2048 stock 28.05 ms vs dequant+bf16-GEMM 25.36 ms
// INCLUDING the per-call dequant; pre-dequantized floor 24.64 ms). oMLX
// closes the same gap by re-instantiating qmm_t at bigger tiles (bm 64-128,
// their qwen35_q4_mlp patch); we get within ~3% of that with zero custom
// kernel: dequantize the weight to a bf16 [N,K] transient and run MLX's
// steel GEMM. The transient repeats identical sizes per layer, so the MLX
// allocator cache recycles it; numerics differ from in-kernel dequant only
// by the bf16 rounding of w = s*q + b (pinned no-worse-than-stock by test).
// Decode (M=1) and spec-verify widths never route.
