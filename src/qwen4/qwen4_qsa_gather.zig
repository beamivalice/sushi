//! Tier 1b QSA leaf: dense/NAX/packed block-gather kernels and masked-SDPA dispatch.
//! Inside `src/qwen4/`, imports ONLY `qwen4_qsa_state.zig`.

const trunk_mod = @import("../trunk.zig");
const std = @import("std");
const mlx = @import("../mlx.zig");
const arm_trial = @import("../arm_trial.zig");
const kv_quant = @import("../kv_quant.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const KVQuantConfig = kv_quant.KVQuantConfig;
const log = @import("../log.zig");
const OneShotBits = qwen4_qsa_state.OneShotBits;
const qsaAttnKernelEnabled = qwen4_qsa_state.qsaAttnKernelEnabled;
const qsaEngagedBit = qwen4_qsa_state.qsaEngagedBit;
const probeTrial = qwen4_qsa_state.probeTrial;
const test_support = @import("../test_support.zig");
const attn256MaxDiff = test_support.attn256MaxDiff;
const attn256RandBf16 = test_support.attn256RandBf16;
const attn256Reference = test_support.attn256Reference;
const testRandWeightBf16 = test_support.testRandWeightBf16;
const ATTN_QSA256_KERNEL_HEADER = trunk_mod.ATTN_QSA256_KERNEL_HEADER;
const DenseKVView = trunk_mod.DenseKVView;
const FUSED256_MIN_Q_LEN = trunk_mod.FUSED256_MIN_Q_LEN;
const KV_UNPACK_HEADER = trunk_mod.KV_UNPACK_HEADER;
const QsaCfgCache = trunk_mod.QsaCfgCache;
const ShapeKey = trunk_mod.ShapeKey;
const attn256Base16Aligned = trunk_mod.attn256Base16Aligned;
const fused256Enabled = trunk_mod.fused256Enabled;
const fusedSdpaPrefillImpl = trunk_mod.fusedSdpaPrefillImpl;
const qsaNaxOsOk = trunk_mod.qsaNaxOsOk;
const qsaNaxOsSupported = trunk_mod.qsaNaxOsSupported;
const qsaProbeAllFinite = trunk_mod.qsaProbeAllFinite;
const qsaProbeCorruptFirst = trunk_mod.qsaProbeCorruptFirst;
const qsaProbeLcgBf16 = trunk_mod.qsaProbeLcgBf16;
const qsaProbeMaxAbsDiff = trunk_mod.qsaProbeMaxAbsDiff;
const sliceAttentionSeq = trunk_mod.sliceAttentionSeq;
const verifyQmmNaxAvailable = trunk_mod.verifyQmmNaxAvailable;

var qsa_fused_logged = false;

/// Array-mask arm of sushi_attn_p256 (qwen4_exp QSA prefill): `mask` is the
/// [B,1,qL,kL] bool visibility with causal folded in. Key blocks no row of a
/// 64-row q tile sees are skipped in-kernel via a per-tile any-visible table
/// built here. Same envelope as the causal arm (q >= 16, hd 256, bf16).
pub fn fusedSdpa256Masked(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    mask: mlx.mlx_array,
) !?mlx.mlx_array {
    if (!fused256Enabled()) return null;
    if (mask.ctx == null or mlx.mlx_array_ndim(mask) != 4 or mlx.mlx_array_dtype(mask) != .bool_) return null;
    const ms = mlx.getShape(mask);
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    if (ms[0] != qs[0] or ms[1] != 1 or ms[2] != qs[2] or ms[3] != ks[2]) return null;
    const out = try fusedSdpaPrefillImpl(s, q, k, v, scale, 0, mask, null, .{ .ctx = null });
    if (out != null and !qsa_fused_logged) {
        qsa_fused_logged = true;
        log.info("[qsa-fused] engaged: sushi_attn_p256 mask arm qL={d} kL={d} Hq={d} Hkv={d}\n", .{ qs[2], ks[2], qs[1], ks[1] });
    }
    return out;
}

pub var qsa_gather_override: ?bool = null;

/// The block-gather kernel serves the qwen4_exp QSA prefill; the override restores the dense
/// [S, kv] mask arm.
pub fn qsaGatherEnabled() bool {
    return qsa_gather_override orelse true;
}

/// Below this many keys the mask arm wins: it reads at most kv rows per
/// 64-row tile, the gather reads 2051 rows per token unshared (ladder: 8k
/// -3%, 16k +4%, 32k +19%, 64k +42%).
pub const QSA_GATHER_MIN_KV_DEFAULT: c_int = 8192;
pub var qsa_gather_min_kv_override: ?c_int = null;

pub fn qsaGatherMinKv() c_int {
    return qsa_gather_min_kv_override orelse QSA_GATHER_MIN_KV_DEFAULT;
}

pub const QSA_GATHER_MIN_KV_NAX: c_int = 2052;

pub fn qsaPrefillGatherMinKvFrom(seq_len: c_int, nax_serves: bool, override: ?c_int) c_int {
    if (override) |v| return v;
    return if (seq_len >= FUSED256_MIN_Q_LEN and nax_serves) QSA_GATHER_MIN_KV_NAX else QSA_GATHER_MIN_KV_DEFAULT;
}

/// Key tile of the gather kernel.
const QSA_GATHER_BK: c_int = 32;

pub var qsa_decode_gather_override: ?bool = null;

/// Decode-width QSA gather (S==1): reuse the sorted block selection and read
/// only the selected blocks + incomplete tail instead of the full KV — O(topk)
/// per step, never O(kv). The override restores the dense bool-mask arm (same selection,
/// full-KV SDPA).
pub fn qsaDecodeGatherEnabled() bool {
    return qsa_decode_gather_override orelse true;
}

pub var qsa_batched_gather_override: ?bool = null;

pub fn qsaBatchedGatherEnabled() bool {
    return qsa_batched_gather_override orelse true;
}

/// sushi_attn_qsa256: one threadgroup per (query token, kv head, batch). The
/// direct-index approach (gather each query's selected blocks, never a dense
/// [S, kv] mask) follows oMLX's Qwen4 exact QSA prefill (jundot/omlx PR
/// #3244, Apache-2.0); no code was ported — the kernel body is derived from
/// our own sushi_attn_p256 (whose K/V staging their kernel credits in turn).
/// token's `gqa` query heads are the tile rows (NSG simdgroups x 8); its keys
/// are gathered by the token's sorted selected blocks (`blocks[b, s, :]`,
/// RATIO tokens each, INT_MAX past the row's count) followed by its own
/// incomplete tail — O(budget) per token, never O(kv). Fragment math,
/// staging and online softmax mirror sushi_attn_p256.
pub const ATTN_QSA256_KERNEL_SOURCE =
    \\constexpr int BD = 256;
    \\constexpr int LDK = BK + 8;
    \\constexpr int LDV = BD + 8;
    \\const int NT = 32 * NSG;
    \\constexpr int KT = BK / 8;
    \\
    \\const int qL = q_shape[2];
    \\const int kL = k_shape[2];
    \\const int Hq = q_shape[1];
    \\const int Hk = k_shape[1];
    \\const int gqa = Hq / Hk;
    \\const int KB = blocks_shape[2];
    \\
    \\const int s = int(threadgroup_position_in_grid.x);
    \\const int hk = int(threadgroup_position_in_grid.y);
    \\const int bb = int(threadgroup_position_in_grid.z);
    \\const ushort lane = ushort(thread_index_in_simdgroup);
    \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
    \\const int tix = int(thread_index_in_threadgroup);
    \\
    \\const float scale_log2e = scl[0] * 1.44269504088896340736f;
    \\// Query s sits at absolute key position p (bottom-right aligned). Its
    \\// visible keys: `count` complete blocks, then the tail [tail_start, p].
    \\const int p = (kL - qL) + s;
    \\const int complete = (p + 1) / RATIO;
    \\const int count = metal::min(complete, KB);
    \\const int sel_len = count * RATIO;
    \\const int tail_start = complete * RATIO;
    \\const int L = sel_len + (p + 1 - tail_start);
    \\
    \\const device int* blk = blocks + (long)bb * blocks_strides[0] + (long)s * blocks_strides[1];
    \\#if QSA_PACKED
    \\const device uint32_t* Kp = k + bb * k_strides[0] + hk * k_strides[1];
    \\const device uint32_t* Vp = v + bb * v_strides[0] + hk * v_strides[1];
    \\const device T* Kscp = ksc + bb * ksc_strides[0] + hk * ksc_strides[1];
    \\const device T* Kbip = kbi + bb * kbi_strides[0] + hk * kbi_strides[1];
    \\const device T* Vscp = vsc + bb * vsc_strides[0] + hk * vsc_strides[1];
    \\const device T* Vbip = vbi + bb * vbi_strides[0] + hk * vbi_strides[1];
    \\#else
    \\const device T* Kp = k + bb * k_strides[0] + hk * k_strides[1];
    \\const device T* Vp = v + bb * v_strides[0] + hk * v_strides[1];
    \\#endif
    \\
    \\threadgroup T KVs[LDK * BD];
    \\threadgroup T* Ks = KVs;
    \\threadgroup T* Vs = KVs;
    \\
    \\const short2 sc = sushi_coord(lane);
    \\const short sn = sc.x;
    \\const short sm = sc.y;
    \\const short tm = 8 * short(warp);
    \\const int Ks_off = sm * LDK + sn;
    \\const int Vs_off = sm * LDV + sn;
    \\const int row = tm + sm;
    \\const bool row_ok = row < gqa;
    \\
    \\float2 Qfrag[BD / 8];
    \\if (row_ok) {
    \\  const device T* Qrow = q + bb * q_strides[0] + (long)(hk * gqa + row) * q_strides[1] + (long)s * q_strides[2];
    \\  for (int dd = 0; dd < BD / 8; ++dd) {
    \\    const vec<T, 2> pr = *((const device vec<T, 2>*)(Qrow + dd * 8 + sn));
    \\    Qfrag[dd] = float2(float(pr.x), float(pr.y));
    \\  }
    \\} else {
    \\  for (int dd = 0; dd < BD / 8; ++dd) Qfrag[dd] = float2(0.0f);
    \\}
    \\float2 Ofrag[BD / 8];
    \\for (int i = 0; i < BD / 8; ++i) Ofrag[i] = float2(0.0f);
    \\float max_score = -3.0e38f;
    \\float sum_score = 0.0f;
    \\
    \\for (int t0 = 0; t0 < L; t0 += BK) {
    \\  const int rows_k = metal::min(BK, L - t0);
    \\
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * (BD / 8); i += NT) {
    \\    const int r = i >> 5;
    \\    const int c8 = i & 31;
    \\    uint4 w = uint4(0);
    \\    if (r < rows_k) {
    \\      const int pos = sushi_qsa_pos(blk, t0 + r, sel_len, tail_start, RATIO);
    \\#if QSA_PACKED
    \\      w = sushi_qsa_unpack8<T>(Kp + (long)pos * k_strides[2], Kscp + (long)pos * ksc_strides[2], Kbip + (long)pos * kbi_strides[2], c8, BITS, GS);
    \\#else
    \\      w = *((const device uint4*)(Kp + (long)pos * k_strides[2]) + c8);
    \\#endif
    \\    }
    \\    thread T* e = (thread T*)&w;
    \\    const int cb = c8 * 8;
    \\    for (int j = 0; j < 8; ++j) Ks[(cb + j) * LDK + r] = e[j];
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\
    \\  float2 Sfrag[KT];
    \\  for (int i = 0; i < KT; ++i) Sfrag[i] = float2(0.0f);
    \\  for (int dd = 0; dd < BD / 8; ++dd) {
    \\    const float2 qf = Qfrag[dd];
    \\    const int kbase = Ks_off + dd * 8 * LDK;
    \\    for (int kt = 0; kt < KT; ++kt) {
    \\      const float2 kf = float2(float(Ks[kbase + kt * 8]), float(Ks[kbase + kt * 8 + 1]));
    \\      sushi_mma(Sfrag[kt], qf, kf);
    \\    }
    \\  }
    \\  for (int kt = 0; kt < KT; ++kt) Sfrag[kt] *= scale_log2e;
    \\  if (rows_k < BK) {
    \\    for (int kt = 0; kt < KT; ++kt) {
    \\      if (kt * 8 + sn >= rows_k) Sfrag[kt].x = -INFINITY;
    \\      if (kt * 8 + sn + 1 >= rows_k) Sfrag[kt].y = -INFINITY;
    \\    }
    \\  }
    \\
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * (BD / 8); i += NT) {
    \\    const int r = i >> 5;
    \\    const int c8 = i & 31;
    \\    uint4 w = uint4(0);
    \\    if (r < rows_k) {
    \\      const int pos = sushi_qsa_pos(blk, t0 + r, sel_len, tail_start, RATIO);
    \\#if QSA_PACKED
    \\      w = sushi_qsa_unpack8<T>(Vp + (long)pos * v_strides[2], Vscp + (long)pos * vsc_strides[2], Vbip + (long)pos * vbi_strides[2], c8, BITS, GS);
    \\#else
    \\      w = *((const device uint4*)(Vp + (long)pos * v_strides[2]) + c8);
    \\#endif
    \\    }
    \\    *((threadgroup uint4*)(Vs + r * LDV) + c8) = w;
    \\  }
    \\
    \\  float new_max = max_score;
    \\  for (int kt = 0; kt < KT; ++kt) new_max = metal::max(new_max, sushi_row_max(Sfrag[kt]));
    \\  float rowsum = 0.0f;
    \\  for (int kt = 0; kt < KT; ++kt) {
    \\    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
    \\    rowsum += sushi_row_sum(Sfrag[kt]);
    \\  }
    \\  const float factor = metal::exp2(max_score - new_max);
    \\  max_score = new_max;
    \\  sum_score = sum_score * factor + rowsum;
    \\  for (int i = 0; i < BD / 8; ++i) Ofrag[i] *= factor;
    \\
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int id = 0; id < BD / 8; ++id) {
    \\    const int vbase = Vs_off + id * 8;
    \\    for (int kt = 0; kt < KT; ++kt) {
    \\      const float2 vf = float2(float(Vs[vbase + kt * 8 * LDV]), float(Vs[vbase + kt * 8 * LDV + 1]));
    \\      sushi_mma(Ofrag[id], Sfrag[kt], vf);
    \\    }
    \\  }
    \\}
    \\
    \\if (row_ok) {
    \\  const float inv = 1.0f / sum_score;
    \\  device T* Optr = out + (((long)bb * Hq + (hk * gqa + row)) * (long)qL + (long)s) * BD + sn;
    \\  for (int id = 0; id < BD / 8; ++id) {
    \\    Optr[id * 8] = T(Ofrag[id].x * inv);
    \\    Optr[id * 8 + 1] = T(Ofrag[id].y * inv);
    \\  }
    \\}
;

var attn_qsa256_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;

fn getAttnQsa256Kernel() !mlx.mlx_fast_metal_kernel {
    if (attn_qsa256_kernel_cached) |kk| return kk;
    const input_names = [_][*:0]const u8{ "q", "k", "v", "scl", "blocks" };
    const output_names = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_attn_qsa256",
        in_vec,
        out_vec,
        ATTN_QSA256_KERNEL_SOURCE,
        ATTN_QSA256_KERNEL_HEADER,
        false, // K/V are cache views (see sushi_attn_p256)
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    attn_qsa256_kernel_cached = kernel;
    return kernel;
}

var qsa_nax_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
pub var qsa_nax_override: ?bool = null;
var qsa_nax_env: ?bool = null;

/// Default on: the hardware gate (`qsaNaxEligible`) decides. `SUSHI_QSA_NAX=0` forces the stock
/// gather.
pub fn qsaNaxEnabledFrom(raw: ?[]const u8) bool {
    const v = raw orelse return true;
    return !std.mem.eql(u8, v, "0");
}

pub fn qsaNaxEnabled() bool {
    if (qsaNaxProbeFailed()) return false;
    if (qsa_nax_override) |v| return v;
    if (qsa_nax_env) |v| return v;
    const raw = std.c.getenv("SUSHI_QSA_NAX");
    const v = qsaNaxEnabledFrom(if (raw) |r| std.mem.sliceTo(r, 0) else null);
    qsa_nax_env = v;
    return v;
}

pub fn qsaNaxEligibleFrom(
    nax_available: bool,
    os_ver: []const u8,
    q_dtype: mlx.mlx_dtype,
    k_dtype: mlx.mlx_dtype,
    v_dtype: mlx.mlx_dtype,
    hd: c_int,
    gqa: c_int,
    q_len: c_int,
) bool {
    if (!nax_available) return false;
    if (!qsaNaxOsSupported(os_ver)) return false;
    if (q_dtype != .bfloat16 or k_dtype != .bfloat16 or v_dtype != .bfloat16) return false;
    if (hd != 256) return false;
    if (gqa < 8 or gqa > 16) return false;
    if (q_len < 16) return false;
    return true;
}

pub fn qsaNaxEligible(
    q_dtype: mlx.mlx_dtype,
    k_dtype: mlx.mlx_dtype,
    v_dtype: mlx.mlx_dtype,
    hd: c_int,
    gqa: c_int,
    q_len: c_int,
) bool {
    if (qsaNaxProbeFailed()) return false;
    return qsaNaxEligibleFrom(
        verifyQmmNaxAvailable(),
        if (qsaNaxOsOk()) "26.3" else "26.2",
        q_dtype,
        k_dtype,
        v_dtype,
        hd,
        gqa,
        q_len,
    );
}

/// The NAX gather's trial, for each side of the host (`arm_trial.Verdict`).
var qsa_nax_trial: arm_trial.Verdict = .{};
pub var qsa_nax_probe_fail_override: bool = false;
pub var qsa_nax_probe_flip_override: bool = false;
pub var qsa_nax_probe_flip_packed_bits: ?u8 = null;
var qsa_nax_kernel_builds: usize = 0;
pub var qsa_gather_used_nax: bool = false;
pub var qsa_gather_engaged_stock: u32 = 0;
pub var qsa_gather_engaged_nax: u32 = 0;

/// Whether the trial declined the arm on the side a forward makes arrays on now.
pub fn qsaNaxProbeFailed() bool {
    return qsa_nax_trial.declined(arm_trial.making());
}

pub fn qsaNaxProbeReset() void {
    qsa_nax_trial.reset();
}

pub fn qsaNaxKernelBuilds() usize {
    return qsa_nax_kernel_builds;
}

/// Probes the NAX gather once a process, on `s`: the load's stream or a forward's.
pub fn qsaNaxArm(s: mlx.mlx_stream) !void {
    const side = arm_trial.sideOf(s);
    if (qsa_nax_probe_fail_override) {
        qsa_nax_trial.set(side, false);
        return;
    }
    if (qsa_nax_trial.tried(side)) return;
    if (qsa_nax_override) |v| {
        if (!v) return;
    } else {
        const raw = std.c.getenv("SUSHI_QSA_NAX");
        if (!qsaNaxEnabledFrom(if (raw) |r| std.mem.sliceTo(r, 0) else null)) return;
    }
    if (!verifyQmmNaxAvailable()) return;
    if (!qsaNaxOsOk()) return;
    qsa_nax_trial.set(side, try arm_trial.run(s, probeTrial(qsaNaxRunProbe), .{s}));
}

const QSA_NAX_PROBE_FLOOR: f32 = 4.9e-4;

fn qsaGatherProbeDispatch(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
    nax: bool,
    packed_kv: ?*const [2]kv_quant.QuantizedKV,
    bits: u8,
) ?mlx.mlx_array {
    const kernel = (if (packed_kv != null) getQsaGatherPackedKernel(nax) else if (nax) getQsaNaxKernel() else getAttnQsa256Kernel()) catch return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const gqa: c_int = @divTrunc(qs[1], ks[1]);
    const nsg: c_int = if (nax) 2 else @divTrunc(gqa + 7, 8);
    const bk: c_int = QSA_GATHER_BK;
    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = mlx.newData(&scl_data, &one, .float32) catch return null;
    defer _ = mlx.mlx_array_free(scl);
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
    if (mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 32, ks[1] * nsg, qs[0]) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio) != 0) return null;
    var inputs_arr = [_]mlx.mlx_array{ q, k, v, scl, blocks, .{}, .{}, .{}, .{} };
    var n_inputs: usize = 5;
    if (packed_kv) |p| {
        if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BITS", bits) != 0) return null;
        if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", 64) != 0) return null;
        inputs_arr = .{ q, p[0].q, p[1].q, scl, blocks, p[0].scales, p[0].biases, p[1].scales, p[1].biases };
        n_inputs = inputs_arr.len;
    }
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, n_inputs);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    if (mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, config, s) != 0) return null;
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return null;
    var out = mlx.mlx_array_new();
    if (mlx.mlx_vector_array_get(&out, outputs_vec, 0) != 0) {
        _ = mlx.mlx_array_free(out);
        return null;
    }
    if (mlx.mlx_array_eval(out) != 0) {
        _ = mlx.mlx_array_free(out);
        return null;
    }
    return out;
}

fn qsaNaxRunProbe(s: mlx.mlx_stream) bool {
    if (mlx.noGpuBackend()) return false;
    if (!mlx.streamIsGpu(s)) return false;
    const q = qsaProbeLcgBf16(s, &[_]c_int{ 1, 24, 16, 256 }, 0x9A7E016) orelse return false;
    defer _ = mlx.mlx_array_free(q);
    const k = qsaProbeLcgBf16(s, &[_]c_int{ 1, 2, 16, 256 }, 0x51A2002) orelse return false;
    defer _ = mlx.mlx_array_free(k);
    const v = qsaProbeLcgBf16(s, &[_]c_int{ 1, 2, 16, 256 }, 0xC0FFEE3) orelse return false;
    defer _ = mlx.mlx_array_free(v);
    var blk: [16 * 512]i32 = undefined;
    for (0..16) |r| {
        const complete = (r + 1) / 4;
        for (0..512) |b| blk[r * 512 + b] = if (b < complete) @intCast(b) else std.math.maxInt(i32);
    }
    const bshape = [_]c_int{ 1, 16, 512 };
    const blocks = mlx.newData(&blk, &bshape, .int32) catch return false;
    defer _ = mlx.mlx_array_free(blocks);
    const scale: f32 = 1.0 / 16.0;
    const ratio: c_int = 4;
    const stock = qsaGatherProbeDispatch(s, q, k, v, scale, blocks, ratio, false, null, 0) orelse return false;
    defer _ = mlx.mlx_array_free(stock);
    var nax = qsaGatherProbeDispatch(s, q, k, v, scale, blocks, ratio, true, null, 0) orelse return false;
    defer _ = mlx.mlx_array_free(nax);
    if (qsa_nax_probe_flip_override) {
        const flipped = qsaProbeCorruptFirst(s, nax) orelse return false;
        _ = mlx.mlx_array_free(nax);
        nax = flipped;
    }
    const ref = qsaGatherF32Reference(q, k, v, scale, blocks, ratio, s) catch return false;
    defer _ = mlx.mlx_array_free(ref);
    if (!qsaProbeAllFinite(s, nax) or !qsaProbeAllFinite(s, stock) or !qsaProbeAllFinite(s, ref)) {
        log.info("[qsa-gather] disabled: probe mismatch (non-finite)\n", .{});
        return false;
    }
    const max_stock = qsaProbeMaxAbsDiff(s, stock, ref) orelse return false;
    const max_nax = qsaProbeMaxAbsDiff(s, nax, ref) orelse return false;
    if (!(max_nax <= @max(1.5 * max_stock, QSA_NAX_PROBE_FLOOR))) {
        log.info("[qsa-gather] disabled: probe mismatch (nax vs stock)\n", .{});
        return false;
    }
    return qsaNaxRunPackedProbe(s, q, k, v, scale, blocks, ratio);
}

/// The packed variant is a JIT of its own per width: the same tile, read from an N-bit cache.
fn qsaNaxRunPackedProbe(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32, blocks: mlx.mlx_array, ratio: c_int) bool {
    for ([_]u8{ 8, 6 }) |bits| {
        if (!qsaNaxRunPackedProbeAt(s, q, k, v, scale, blocks, ratio, bits)) return false;
    }
    return true;
}

fn qsaNaxRunPackedProbeAt(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32, blocks: mlx.mlx_array, ratio: c_int, bits: u8) bool {
    var packed_kv: [2]kv_quant.QuantizedKV = undefined;
    packed_kv[0] = kv_quant.quantizeAffine(s, k, 64, bits) catch return false;
    defer packed_kv[0].deinit();
    packed_kv[1] = kv_quant.quantizeAffine(s, v, 64, bits) catch return false;
    defer packed_kv[1].deinit();
    const kd = kv_quant.dequantizeAffine(s, packed_kv[0].q, packed_kv[0].scales, packed_kv[0].biases, 64, bits) catch return false;
    defer _ = mlx.mlx_array_free(kd);
    const vd = kv_quant.dequantizeAffine(s, packed_kv[1].q, packed_kv[1].scales, packed_kv[1].biases, 64, bits) catch return false;
    defer _ = mlx.mlx_array_free(vd);
    const stock = qsaGatherProbeDispatch(s, q, packed_kv[0].q, packed_kv[1].q, scale, blocks, ratio, false, &packed_kv, bits) orelse return false;
    defer _ = mlx.mlx_array_free(stock);
    var nax = qsaGatherProbeDispatch(s, q, packed_kv[0].q, packed_kv[1].q, scale, blocks, ratio, true, &packed_kv, bits) orelse return false;
    defer _ = mlx.mlx_array_free(nax);
    if (qsa_nax_probe_flip_packed_bits == bits) {
        const flipped = qsaProbeCorruptFirst(s, nax) orelse return false;
        _ = mlx.mlx_array_free(nax);
        nax = flipped;
    }
    const ref = qsaGatherF32Reference(q, kd, vd, scale, blocks, ratio, s) catch return false;
    defer _ = mlx.mlx_array_free(ref);
    if (!qsaProbeAllFinite(s, nax) or !qsaProbeAllFinite(s, stock) or !qsaProbeAllFinite(s, ref)) {
        log.info("[qsa-gather] disabled: packed probe mismatch at {d} bits (non-finite)\n", .{bits});
        return false;
    }
    const max_stock = qsaProbeMaxAbsDiff(s, stock, ref) orelse return false;
    const max_nax = qsaProbeMaxAbsDiff(s, nax, ref) orelse return false;
    if (!(max_nax <= @max(1.5 * max_stock, QSA_NAX_PROBE_FLOOR))) {
        log.info("[qsa-gather] disabled: packed probe mismatch at {d} bits (nax vs stock)\n", .{bits});
        return false;
    }
    return true;
}

fn getQsaNaxKernel() !mlx.mlx_fast_metal_kernel {
    if (!verifyQmmNaxAvailable()) return error.NaxUnavailable;
    if (qsa_nax_kernel_cached) |kernel| return kernel;
    const names = [_][*:0]const u8{ "q", "k", "v", "scl", "blocks" };
    const outputs = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_qsa_nax_precise",
        in_vec,
        out_vec,
        @embedFile("../kernels/qsa_nax.metal"),
        @embedFile("../kernels/qsa_nax_header.metal"),
        false,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_nax_kernel_cached = kernel;
    qsa_nax_kernel_builds += 1;
    return kernel;
}

/// Prepended to a gather kernel's header to build its packed-cache variant: each staged row
/// chunk of 8 is dequantized from the cache's affine words (the qsaSparseAttn arithmetic).
pub const QSA_PACKED_HEADER = "#define QSA_PACKED 1\n" ++ KV_UNPACK_HEADER ++
    \\template <typename T>
    \\inline uint4 sushi_qsa_unpack8(const device uint32_t* wq, const device T* sc, const device T* bi, int c8, int bits, int gs) {
    \\  const int g = (c8 * 8) / gs;
    \\  uint4 out = uint4(0);
    \\  const float sj = float(sc[g]);
    \\  const float bj = float(bi[g]);
    \\  thread T* ev = (thread T*)&out;
    \\  if (bits == 2)      sushi_kv_unpack8<T, 2>(wq, c8, sj, bj, ev);
    \\  else if (bits == 3) sushi_kv_unpack8<T, 3>(wq, c8, sj, bj, ev);
    \\  else if (bits == 4) sushi_kv_unpack8<T, 4>(wq, c8, sj, bj, ev);
    \\  else if (bits == 6) sushi_kv_unpack8<T, 6>(wq, c8, sj, bj, ev);
    \\  else if (bits == 8) sushi_kv_unpack8<T, 8>(wq, c8, sj, bj, ev);
    \\  return out;
    \\}
    \\
;

/// [stock, nax]
var qsa_gather_packed_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };

fn getQsaGatherPackedKernel(nax: bool) !mlx.mlx_fast_metal_kernel {
    if (nax and !verifyQmmNaxAvailable()) return error.NaxUnavailable;
    const slot = &qsa_gather_packed_kernels[@intFromBool(nax)];
    if (slot.*) |kernel| return kernel;
    const names = [_][*:0]const u8{ "q", "k", "v", "scl", "blocks", "ksc", "kbi", "vsc", "vbi" };
    const outputs = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const name: [*:0]const u8 = if (nax) "sushi_qsa_nax_packed" else "sushi_attn_qsa256_packed";
    const source: [*:0]const u8 = if (nax) @embedFile("../kernels/qsa_nax.metal") else ATTN_QSA256_KERNEL_SOURCE;
    const header: [*:0]const u8 = if (nax) QSA_PACKED_HEADER ++ @embedFile("../kernels/qsa_nax_header.metal") else QSA_PACKED_HEADER ++ ATTN_QSA256_KERNEL_HEADER;
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = kernel;
    return kernel;
}

const QsaGatherCfgKey = struct {
    q_shape: ShapeKey,
    h_kv: c_int,
    nsg: c_int,
    bk: c_int,
    ratio: c_int,
    nax: bool,
    dtype: mlx.mlx_dtype,
    /// 0 = dense bf16 K/V.
    packed_bits: u8 = 0,
    packed_gs: u32 = 0,
};
var qsa_gather_cfgs = QsaCfgCache(QsaGatherCfgKey, 1){};
var qsa_gather_packed_engaged_bits: OneShotBits = .{};

/// Block-gathered QSA attention (qwen4_exp prefill): `blocks` is the
/// [B, S, KB] int32 selection, each row ascending with INT_MAX past its
/// count; `ratio` tokens per block. Same envelope as the p256 kernel (hd
/// 256, bf16, q <= k). Null = declined (kill switch, dtype, geometry) — the
/// caller expands the selection to the dense mask arm.
pub fn gatherQsa256(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
) !?mlx.mlx_array {
    return gatherQsa256Impl(s, q, .{ .k = k, .v = v, .owned = false }, scale, blocks, ratio);
}

/// `gatherQsa256` straight off a PACKED cache (`view.has_quant_triple`): the kernel stages only
/// the rows each query gathers, so no layer attends a dense rebuild of the whole cache.
pub fn gatherQsa256Packed(s: mlx.mlx_stream, q: mlx.mlx_array, view: *const DenseKVView, scale: f32, blocks: mlx.mlx_array, ratio: c_int) !?mlx.mlx_array {
    if (!view.has_quant_triple or !qsaAttnKernelEnabled()) return null;
    return gatherQsa256Impl(s, q, view.*, scale, blocks, ratio);
}

fn gatherQsa256Impl(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    view: DenseKVView,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
) !?mlx.mlx_array {
    if (!qsaGatherEnabled()) return null;
    if (!mlx.streamIsGpu(s)) return null;
    const is_packed = view.has_quant_triple;
    const k = if (is_packed) view.k_triple_q else view.k;
    const v = if (is_packed) view.v_triple_q else view.v;
    if (blocks.ctx == null or mlx.mlx_array_ndim(blocks) != 3 or mlx.mlx_array_dtype(blocks) != .int32) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (is_packed) {
        if (!KVQuantConfig.supportedBits(view.bits)) return null;
        if (view.group_size == 0 or 256 % view.group_size != 0 or view.group_size % 8 != 0) return null;
        const g: c_int = @intCast(256 / view.group_size);
        for ([_]mlx.mlx_array{ view.k_triple_scales, view.k_triple_biases, view.v_triple_scales, view.v_triple_biases }) |a| {
            if (a.ctx == null or mlx.mlx_array_ndim(a) != 4 or mlx.mlx_array_dtype(a) != .bfloat16) return null;
            const sh = mlx.getShape(a);
            if (sh[0] != ks[0] or sh[1] != ks[1] or sh[2] != ks[2] or sh[3] != g or mlx.mlx_array_strides(a)[3] != 1) return null;
        }
        if (mlx.mlx_array_dtype(k) != .uint32 or mlx.mlx_array_dtype(v) != .uint32) return null;
        if (mlx.mlx_array_strides(k)[3] != 1 or mlx.mlx_array_strides(v)[3] != 1) return null;
    } else if (mlx.mlx_array_dtype(k) != .bfloat16 or mlx.mlx_array_dtype(v) != .bfloat16 or !attn256Base16Aligned(k) or !attn256Base16Aligned(v)) return null;
    const row_cols: c_int = if (is_packed) kv_quant.packedWords(256, view.bits) else 256;
    if (qs[3] != 256 or ks[3] != row_cols or vs[3] != row_cols) return null;
    if (ks[1] <= 0 or @rem(qs[1], ks[1]) != 0) return null;
    const gqa: c_int = @divTrunc(qs[1], ks[1]);
    if (gqa > 64) return null;
    if (ks[2] < qs[2] or ks[2] != vs[2] or ks[1] != vs[1] or ks[0] != qs[0] or vs[0] != qs[0]) return null;
    if (bs[0] != qs[0] or bs[1] != qs[2] or bs[2] <= 0) return null;
    if (ratio <= 0) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16) return null;

    try qsaNaxArm(s);
    const qst = mlx.mlx_array_strides(q);
    const kst = mlx.mlx_array_strides(k);
    const vst = mlx.mlx_array_strides(v);
    const bst = mlx.mlx_array_strides(blocks);
    const nax_aligned = qst[3] == 1 and kst[3] == 1 and vst[3] == 1 and bst[2] == 1 and
        qst[1] % 8 == 0 and qst[2] % 8 == 0 and
        kst[1] % 8 == 0 and kst[2] % 8 == 0 and
        vst[1] % 8 == 0 and vst[2] % 8 == 0;
    const nax_geometry = is_packed or (nax_aligned and ratio == 4 and qs[0] == 1 and ks[1] >= 1);
    var use_nax = nax_geometry and qsaNaxEnabled() and qsaNaxEligible(.bfloat16, .bfloat16, .bfloat16, qs[3], gqa, qs[2]);
    const kernel = blk: {
        if (use_nax) {
            break :blk (if (is_packed) getQsaGatherPackedKernel(true) else getQsaNaxKernel()) catch {
                qsa_nax_trial.set(arm_trial.sideOf(s), false);
                use_nax = false;
                break :blk (if (is_packed) getQsaGatherPackedKernel(false) else getAttnQsa256Kernel()) catch return null;
            };
        }
        break :blk (if (is_packed) getQsaGatherPackedKernel(false) else getAttnQsa256Kernel()) catch return null;
    };
    qsa_gather_used_nax = use_nax;
    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = try mlx.newData(&scl_data, &one, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const nsg: c_int = if (use_nax) 2 else @divTrunc(gqa + 7, 8);
    const bk: c_int = QSA_GATHER_BK;
    const key = QsaGatherCfgKey{
        .q_shape = ShapeKey.from(qs),
        .h_kv = ks[1],
        .nsg = nsg,
        .bk = bk,
        .ratio = ratio,
        .nax = use_nax,
        .dtype = .bfloat16,
        .packed_bits = if (is_packed) view.bits else 0,
        .packed_gs = if (is_packed) view.group_size else 0,
    };
    const cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_gather_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 32, ks[1] * nsg, qs[0]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
        if (is_packed) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BITS", @intCast(view.bits)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", @intCast(view.group_size)));
        }
        qsa_gather_cfgs.put(key, .{config});
        break :blk .{config};
    };

    const dense_in = [_]mlx.mlx_array{ q, k, v, scl, blocks };
    const packed_in = [_]mlx.mlx_array{ q, k, v, scl, blocks, view.k_triple_scales, view.k_triple_biases, view.v_triple_scales, view.v_triple_biases };
    const inputs: []const mlx.mlx_array = if (is_packed) &packed_in else &dense_in;
    const inputs_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    if (is_packed) {
        if (qsa_gather_packed_engaged_bits.take(@intFromBool(use_nax))) {
            log.info("[qsa-gather] engaged: {s} S={d} kv={d} blocks={d} kv{d}/gs{d}\n", .{ if (use_nax) "sushi_qsa_nax_packed" else "sushi_attn_qsa256_packed", qs[2], ks[2], bs[2], view.bits, view.group_size });
        }
        return out;
    }
    const engaged_bit: u5 = qsaEngagedBit(.prefill_gather, qs[2]) + @as(u5, if (use_nax) 16 else 0);
    if (qwen4_qsa_state.qsa_engaged_bits.take(engaged_bit)) {
        const tgmem: usize = if (use_nax)
            2 * 8 * 32 * 4
        else
            @as(usize, @intCast(bk + 8)) * 256 * 2;
        if (use_nax) {
            qsa_gather_engaged_nax += 1;
            log.info("[qsa-gather] engaged: sushi_qsa_nax_precise S={d} kv={d} blocks={d} bk={d} tgmem={d}\n", .{ qs[2], ks[2], bs[2], bk, tgmem });
        } else {
            qsa_gather_engaged_stock += 1;
            log.info("[qsa-gather] engaged: sushi_attn_qsa256 S={d} kv={d} blocks={d} bk={d} tgmem={d}\n", .{ qs[2], ks[2], bs[2], bk, tgmem });
        }
    }
    return out;
}

pub fn qsaDecodeGatherIdsHost(
    alloc: std.mem.Allocator,
    blocks: []const i32,
    kb: c_int,
    kv: c_int,
    ratio: c_int,
) ![]i32 {
    const kbu: usize = @intCast(kb);
    if (blocks.len != kbu) return error.QsaDecodeBadSelection;
    if (ratio <= 0 or kb <= 0 or kv <= 0) return error.QsaDecodeGeometry;
    const nb: c_int = @divTrunc(kv, ratio);
    const tail_start: c_int = nb * ratio;
    const tail_len: c_int = kv - tail_start;
    const sel_len: c_int = kb * ratio;
    const gathered_len: c_int = sel_len + tail_len;
    const rows = try alloc.alloc(i32, @intCast(gathered_len));
    var r: usize = 0;
    for (0..kbu) |c| {
        const b = blocks[c];
        const use = b >= 0 and b < nb;
        const base: i32 = if (use) b else 0;
        var j: c_int = 0;
        while (j < ratio) : (j += 1) {
            rows[r] = base * ratio + j;
            r += 1;
        }
    }
    var t: c_int = tail_start;
    while (t < kv) : (t += 1) {
        rows[r] = t;
        r += 1;
    }
    return rows;
}

pub fn qsaGatherRowL(p: c_int, kb: c_int, ratio: c_int) c_int {
    const complete: c_int = @divTrunc(p + 1, ratio);
    const sel_len: c_int = @min(complete, kb) * ratio;
    const tail_start: c_int = complete * ratio;
    return sel_len + p + 1 - tail_start;
}

pub fn qsaGatherRowPos(blk_row: []const i32, vi: c_int, p: c_int, kb: c_int, ratio: c_int) u32 {
    const complete: c_int = @divTrunc(p + 1, ratio);
    const sel_len: c_int = @min(complete, kb) * ratio;
    const tail_start: c_int = complete * ratio;
    if (vi < sel_len) {
        const b: c_int = @divTrunc(vi, ratio);
        return @intCast(blk_row[@intCast(b)] * ratio + (vi - b * ratio));
    }
    return @intCast(tail_start + (vi - sel_len));
}

pub fn qsaGatherF32Reference(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
    stream: mlx.mlx_stream,
) !mlx.mlx_array {
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const bs = mlx.getShape(blocks);
    const B = qs[0];
    const Hq = qs[1];
    const qL = qs[2];
    const hd = qs[3];
    const Hk = ks[1];
    const kL = ks[2];
    const kb = bs[2];
    const gqa: c_int = @divTrunc(Hq, Hk);
    if (B != 1) return error.ShapeMismatch;
    try mlx.check(mlx.mlx_array_eval(blocks));
    const bp = mlx.mlx_array_data_int32(blocks) orelse return error.InvalidDtype;
    const nq: usize = @intCast(qL);
    const nkb: usize = @intCast(kb);
    var lmax: c_int = 1;
    for (0..nq) |si| {
        const p: c_int = kL - qL + @as(c_int, @intCast(si));
        lmax = @max(lmax, qsaGatherRowL(p, kb, ratio));
    }
    const nl: usize = @intCast(lmax);
    const ta = std.heap.page_allocator;
    const idx = try ta.alloc(u32, nq * nl);
    defer ta.free(idx);
    const vis = try ta.alloc(bool, nq * nl);
    defer ta.free(vis);
    @memset(idx, 0);
    @memset(vis, false);
    for (0..nq) |si| {
        const p: c_int = kL - qL + @as(c_int, @intCast(si));
        const L = qsaGatherRowL(p, kb, ratio);
        const row = bp[si * nkb .. si * nkb + nkb];
        var vi: c_int = 0;
        while (vi < L) : (vi += 1) {
            idx[si * nl + @as(usize, @intCast(vi))] = qsaGatherRowPos(row, vi, p, kb, ratio);
            vis[si * nl + @as(usize, @intCast(vi))] = true;
        }
    }
    const ishape = [_]c_int{ qL, lmax };
    const vshape = [_]c_int{ 1, 1, qL, lmax };
    const idx_arr = try mlx.newData(idx.ptr, &ishape, .uint32);
    defer _ = mlx.mlx_array_free(idx_arr);
    const vis_arr = try mlx.newData(vis.ptr, &vshape, .bool_);
    defer _ = mlx.mlx_array_free(vis_arr);

    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    var k32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k32);
    var v32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v32);
    try mlx.check(mlx.mlx_astype(&q32, q, .float32, stream));
    try mlx.check(mlx.mlx_astype(&k32, k, .float32, stream));
    try mlx.check(mlx.mlx_astype(&v32, v, .float32, stream));

    var kg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kg);
    var vg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vg);
    try mlx.check(mlx.mlx_take_axis(&kg, k32, idx_arr, 2, stream));
    try mlx.check(mlx.mlx_take_axis(&vg, v32, idx_arr, 2, stream));

    var kge = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kge);
    var vge = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vge);
    try mlx.check(mlx.mlx_expand_dims(&kge, kg, 2, stream));
    try mlx.check(mlx.mlx_expand_dims(&vge, vg, 2, stream));
    const bcast_shape = [_]c_int{ B, Hk, gqa, qL, lmax, hd };
    var kgb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kgb);
    var vgb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vgb);
    try mlx.check(mlx.mlx_broadcast_to(&kgb, kge, &bcast_shape, 6, stream));
    try mlx.check(mlx.mlx_broadcast_to(&vgb, vge, &bcast_shape, 6, stream));
    const gshape = [_]c_int{ B, Hq, qL, lmax, hd };
    var kgr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kgr);
    var vgr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vgr);
    try mlx.check(mlx.mlx_reshape(&kgr, kgb, &gshape, 5, stream));
    try mlx.check(mlx.mlx_reshape(&vgr, vgb, &gshape, 5, stream));

    var qe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qe);
    try mlx.check(mlx.mlx_expand_dims(&qe, q32, 3, stream));
    var dots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dots);
    try mlx.check(mlx.mlx_multiply(&dots, qe, kgr, stream));
    var scores_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_u);
    try mlx.check(mlx.mlx_sum_axis(&scores_u, dots, 4, false, stream));
    const scl = try mlx.newFloat(scale);
    defer _ = mlx.mlx_array_free(scl);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_multiply(&scores, scores_u, scl, stream));

    const ninf = try mlx.newFloat(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(ninf);
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try mlx.check(mlx.mlx_where(&masked, vis_arr, scores, ninf, stream));
    var probs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_softmax_axis(&probs, masked, 3, true, stream));
    var pe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pe);
    try mlx.check(mlx.mlx_expand_dims(&pe, probs, 4, stream));
    var wv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wv);
    try mlx.check(mlx.mlx_multiply(&wv, pe, vgr, stream));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_sum_axis(&out, wv, 3, false, stream));
    return out;
}

/// A materialized `[B,H,T,264]` padded cache sliced on the last axis to `[lo, lo+256)`: a 256-wide view whose
/// row stride passes the 16-byte stride gates while its base sits `lo*2` bytes into the buffer.
pub fn attn256SliceLastDim(parent: mlx.mlx_array, lo: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const ps = mlx.getShape(parent);
    const one = [_]c_int{ 1, 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const stop = [_]c_int{ ps[0], ps[1], ps[2], lo + 256 };
    try mlx.check(mlx.mlx_slice(&out, parent, &[_]c_int{ 0, 0, 0, lo }, 4, &stop, 4, &one, 4, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

pub fn attn256Contiguous(a: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, a, false, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// A sorted qwen4 block selection [1,qL,kb] int32 for rows straddling the
/// "every block fits" boundary (INT_MAX past each row's count), plus the
/// equivalent dense [1,1,qL,kL] mask the composed reference consumes.
pub const QsaBlockFixture = struct {
    blocks: mlx.mlx_array,
    mask: mlx.mlx_array,
    pub fn build(rnd: std.Random, qL: c_int, kL: c_int, kb: c_int, ratio: c_int) !QsaBlockFixture {
        const ta = std.testing.allocator;
        const nq: usize = @intCast(qL);
        const nk: usize = @intCast(kL);
        const nkb: usize = @intCast(kb);
        const blocks = try ta.alloc(i32, nq * nkb);
        defer ta.free(blocks);
        const mask = try ta.alloc(bool, nq * nk);
        defer ta.free(mask);
        const picked = try ta.alloc(bool, @intCast(@divTrunc(kL, ratio) + 1));
        defer ta.free(picked);
        const q_off = kL - qL;
        for (0..nq) |r| {
            const p: c_int = q_off + @as(c_int, @intCast(r));
            const complete: c_int = @divTrunc(p + 1, ratio);
            const count: c_int = @min(complete, kb);
            @memset(picked, false);
            var n: c_int = 0;
            while (n < count) {
                const b: usize = rnd.uintLessThan(usize, @intCast(complete));
                if (picked[b]) continue;
                picked[b] = true;
                n += 1;
            }
            var w: usize = 0;
            for (0..@intCast(complete)) |b| if (picked[b]) {
                blocks[r * nkb + w] = @intCast(b);
                w += 1;
            };
            while (w < nkb) : (w += 1) blocks[r * nkb + w] = std.math.maxInt(i32);
            for (0..nk) |c| {
                const ci: c_int = @intCast(c);
                mask[r * nk + c] = ci <= p and (ci >= complete * ratio or picked[@intCast(@divTrunc(ci, ratio))]);
            }
        }
        const bshape = [_]c_int{ 1, qL, kb };
        const mshape = [_]c_int{ 1, 1, qL, kL };
        return .{
            .blocks = try mlx.newData(blocks.ptr, &bshape, .int32),
            .mask = try mlx.newData(mask.ptr, &mshape, .bool_),
        };
    }
    pub fn deinit(self: *QsaBlockFixture) void {
        _ = mlx.mlx_array_free(self.blocks);
        _ = mlx.mlx_array_free(self.mask);
    }
};

pub fn qsaNaxAssertNoWorseThanStock(
    stream: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
    floor: f32,
) !void {
    const ref = try qsaGatherF32Reference(q, k, v, scale, blocks, ratio, stream);
    defer _ = mlx.mlx_array_free(ref);
    qsa_nax_override = false;
    const stock = (try gatherQsa256(stream, q, k, v, scale, blocks, ratio)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(stock);
    qsa_nax_override = true;
    const nax = (try gatherQsa256(stream, q, k, v, scale, blocks, ratio)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(nax);
    try std.testing.expect(qsa_gather_used_nax);
    try std.testing.expect(qsaProbeAllFinite(stream, nax));
    try std.testing.expect(qsaProbeAllFinite(stream, stock));
    try std.testing.expect(qsaProbeAllFinite(stream, ref));
    const max_stock = try attn256MaxDiff(stock, ref, stream);
    const max_nax = try attn256MaxDiff(nax, ref, stream);
    errdefer std.debug.print("max_stock={e} max_nax={e} floor={e} bar={e}\n", .{ max_stock, max_nax, floor, max_stock });
    try std.testing.expect(max_nax <= max_stock);
}

/// `attn256Reference` a slab of query rows at a time: an hd-256 array mask has no fused sdpa
/// arm, and a prefill-width score sheet would not fit a unit test.
pub fn attn256ReferenceRows(q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32, mask: mlx.mlx_array, rows: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const qs = mlx.getShape(q);
    const kl = mlx.getShape(k)[2];
    var parts: [64]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (parts[0..n]) |p| {
        _ = mlx.mlx_array_free(p);
    };
    var r0: c_int = 0;
    while (r0 < qs[2]) : (r0 += rows) {
        const r1 = @min(qs[2], r0 + rows);
        const qr = try sliceAttentionSeq(s, q, r0, r1);
        defer _ = mlx.mlx_array_free(qr);
        var mr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mr);
        try mlx.check(mlx.mlx_slice(&mr, mask, &[_]c_int{ 0, 0, r0, 0 }, 4, &[_]c_int{ 1, 1, r1, kl }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        parts[n] = try attn256Reference(qr, k, v, scale, "array", mr, s);
        n += 1;
        try mlx.check(mlx.mlx_array_eval(parts[n - 1]));
    }
    const vec = mlx.mlx_vector_array_new_data(&parts, n);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 2, s));
    return out;
}

test "gatherQsa256: an unaligned last-axis slice declines and the fallback reads exactly; aligned is bit-identical to a contiguous copy" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    qsa_gather_override = true;
    defer qsa_gather_override = null;
    qsa_nax_override = false;
    defer qsa_nax_override = null;
    var prng = std.Random.DefaultPrng.init(0x0FF_5E7);
    const rnd = prng.random();

    const qL: c_int = 40;
    const kL: c_int = 101;
    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, qL, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k_pad = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 264 }, s);
    defer _ = mlx.mlx_array_free(k_pad);
    const v_pad = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 264 }, s);
    defer _ = mlx.mlx_array_free(v_pad);
    try mlx.check(mlx.mlx_array_eval(k_pad));
    try mlx.check(mlx.mlx_array_eval(v_pad));
    var fx = try QsaBlockFixture.build(rnd, qL, kL, 512, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;

    const k = try attn256SliceLastDim(k_pad, 3, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256SliceLastDim(v_pad, 3, s);
    defer _ = mlx.mlx_array_free(v);
    try std.testing.expect((try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) == null);
    const ref = try attn256Reference(q, k, v, scale, "array", fx.mask, s);
    defer _ = mlx.mlx_array_free(ref);
    const kc = try attn256Contiguous(k, s);
    defer _ = mlx.mlx_array_free(kc);
    const vc = try attn256Contiguous(v, s);
    defer _ = mlx.mlx_array_free(vc);
    const on_copy = (try gatherQsa256(s, q, kc, vc, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(on_copy);
    try std.testing.expect(try attn256MaxDiff(on_copy, ref, s) < 0.005);

    const k_al = try attn256SliceLastDim(k_pad, 0, s);
    defer _ = mlx.mlx_array_free(k_al);
    const v_al = try attn256SliceLastDim(v_pad, 0, s);
    defer _ = mlx.mlx_array_free(v_al);
    const fast = (try gatherQsa256(s, q, k_al, v_al, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(fast);
    const kac = try attn256Contiguous(k_al, s);
    defer _ = mlx.mlx_array_free(kac);
    const vac = try attn256Contiguous(v_al, s);
    defer _ = mlx.mlx_array_free(vac);
    const twin = (try gatherQsa256(s, q, kac, vac, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(twin);
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(fast, twin, s));
}

test "qsa prefill floor: NAX serving, widths, unavailable hardware and explicit overrides" {
    const expect = std.testing.expectEqual;
    try expect(@as(c_int, 2052), qsaPrefillGatherMinKvFrom(16, true, null));
    try expect(@as(c_int, 2052), qsaPrefillGatherMinKvFrom(8192, true, null));
    for ([_]c_int{ 1, 2, 4, 15 }) |width| {
        try expect(@as(c_int, 8192), qsaPrefillGatherMinKvFrom(width, true, null));
    }
    try expect(@as(c_int, 8192), qsaPrefillGatherMinKvFrom(16, false, null));
    try expect(@as(c_int, 4096), qsaPrefillGatherMinKvFrom(16, true, 4096));
}

test "qsaNaxEnabledFrom: on by default, SUSHI_QSA_NAX=0 restores the stock gather" {
    try std.testing.expect(qsaNaxEnabledFrom(null));
    try std.testing.expect(qsaNaxEnabledFrom("1"));
    try std.testing.expect(!qsaNaxEnabledFrom("0"));
}

test "qsaNaxEligible: kernel predicate names gqa 8..16, hd 256, q_len>=16, bf16, NAX, macOS 26.3" {
    const dt_bf16 = mlx.mlx_dtype.bfloat16;
    const dt_f32 = mlx.mlx_dtype.float32;
    try std.testing.expect(qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 8, 16));
    try std.testing.expect(qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 12, 16));
    try std.testing.expect(qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 16, 16));
    try std.testing.expect(qsaNaxEligibleFrom(true, "26.5", dt_bf16, dt_bf16, dt_bf16, 256, 12, 40));
    try std.testing.expect(!qsaNaxEligibleFrom(false, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.2", dt_bf16, dt_bf16, dt_bf16, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "", dt_bf16, dt_bf16, dt_bf16, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_f32, dt_bf16, dt_bf16, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_f32, dt_bf16, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_f32, 256, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 128, 12, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 7, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 17, 16));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 12, 15));
    try std.testing.expect(!qsaNaxEligibleFrom(true, "26.3", dt_bf16, dt_bf16, dt_bf16, 256, 12, 1));
}

test "gatherQsa256 NAX: precise sparse attention and stock fallback" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    qsa_nax_override = true;
    defer qsa_nax_override = null;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    qsa_gather_override = true;
    defer qsa_gather_override = null;
    var prng = std.Random.DefaultPrng.init(0x9a7e);
    const rnd = prng.random();

    // qwen4_exp geometry (24/2 heads, hd 256, ratio 4) with a tiny block
    // budget so the chunk's rows cross from "every block fits" to top-k.
    const qL: c_int = 40;
    const kL: c_int = 101;
    const kb: c_int = 6;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;

    const ref = try attn256Reference(q, k, v, scale, "array", fx.mask, s);
    defer _ = mlx.mlx_array_free(ref);
    for ([_]bool{ false, true }) |enabled| {
        qsa_nax_override = enabled;
        const out = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(out);
        try std.testing.expect(try attn256MaxDiff(out, ref, s) < 0.005);
        try std.testing.expectEqual(enabled, qsa_gather_used_nax);
    }
}

test "gatherQsa256 NAX: max error vs f32 gather-softmax is no worse than stock" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    qsa_nax_override = true;
    defer qsa_nax_override = null;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    try std.testing.expect(qsaNaxEligibleFrom(true, "26.3", .bfloat16, .bfloat16, .bfloat16, 256, 12, 40));
    const s = mlx.gpuStream();
    qsa_gather_override = true;
    defer qsa_gather_override = null;
    var prng = std.Random.DefaultPrng.init(0x51a2);
    const rnd = prng.random();
    const qL: c_int = 40;
    const kL: c_int = 101;
    const kb: c_int = 512;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;
    try qsaNaxAssertNoWorseThanStock(s, q, k, v, scale, fx.blocks, 4, 4.9e-4);
}

test "gatherQsa256 NAX: top-512 selection and partial causal tail vs f32 gather-softmax" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable() or !qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    qsa_nax_override = true;
    defer qsa_nax_override = saved_nax;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    qsa_gather_override = true;
    defer qsa_gather_override = null;
    var prng = std.Random.DefaultPrng.init(0x4020);
    const rnd = prng.random();
    const qL: c_int = 16;
    const kb: c_int = 512;
    const qshape = [_]c_int{ 1, 24, qL, 256 };
    const q = try attn256RandBf16(rnd, &qshape, s);
    defer _ = mlx.mlx_array_free(q);
    for ([_]c_int{ 2053, 2153 }) |kL| {
        const kvshape = [_]c_int{ 1, 2, kL, 256 };
        const k = try attn256RandBf16(rnd, &kvshape, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &kvshape, s);
        defer _ = mlx.mlx_array_free(v);
        var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
        defer fx.deinit();
        try qsaNaxAssertNoWorseThanStock(s, q, k, v, 1.0 / 16.0, fx.blocks, 4, 4.9e-4);
    }
}

test "gatherQsa256 NAX: dynamic block_topk parity at kb=13, 256, 512, 1024 (MLX and Cooler)" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable() or !qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    qsa_nax_override = true;
    defer qsa_nax_override = saved_nax;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    qsa_gather_override = true;
    defer qsa_gather_override = null;

    const cases = [_]struct { kb: c_int, kL: c_int }{
        // Non-8-aligned edge kb with partial causal tail (complete=14..17 > 13).
        .{ .kb = 13, .kL = 71 },
        // Half-budget (1024 tokens -> kb=256) with partial causal tail.
        .{ .kb = 256, .kL = 1099 },
        // Standard budget=2048 (kb=512).
        .{ .kb = 512, .kL = 2153 },
        // Doubled budget=4096 (kb=1024) with partial causal tail (complete=1046..1050 > 1024).
        .{ .kb = 1024, .kL = 4201 },
    };

    const qL: c_int = 16;
    const scale: f32 = 1.0 / 16.0;
    const qshape = [_]c_int{ 1, 24, qL, 256 };
    const max_kL: c_int = 4201;
    const kv_pool_shape = [_]c_int{ 1, 2, max_kL, 256 };

    for ([_]bool{ false, true }) |use_cooler| {
        const was = mlx.engine.enabled;
        mlx.engine.enabled = use_cooler;
        defer test_support.restoreEngine(was);
        const s = if (use_cooler) mlx.engine.stream() else mlx.gpuStream();
        const scope = if (use_cooler) mlx.engine.enter(s) else null;
        defer if (scope) |sc| sc.end();

        var prng = std.Random.DefaultPrng.init(0x4096_BEEF);
        const rnd = prng.random();
        const q = try attn256RandBf16(rnd, &qshape, s);
        defer _ = mlx.mlx_array_free(q);
        const k_pool = try attn256RandBf16(rnd, &kv_pool_shape, s);
        defer _ = mlx.mlx_array_free(k_pool);
        const v_pool = try attn256RandBf16(rnd, &kv_pool_shape, s);
        defer _ = mlx.mlx_array_free(v_pool);
        try mlx.check(mlx.mlx_array_eval(q));
        try mlx.check(mlx.mlx_array_eval(k_pool));
        try mlx.check(mlx.mlx_array_eval(v_pool));

        for (cases) |c| {
            const k = try sliceAttentionSeq(s, k_pool, 0, c.kL);
            defer _ = mlx.mlx_array_free(k);
            const v = try sliceAttentionSeq(s, v_pool, 0, c.kL);
            defer _ = mlx.mlx_array_free(v);
            var fx = try QsaBlockFixture.build(rnd, qL, c.kL, c.kb, 4);
            defer fx.deinit();

            const ref = try qsaGatherF32Reference(q, k, v, scale, fx.blocks, 4, s);
            defer _ = mlx.mlx_array_free(ref);
            qsa_nax_override = false;
            const stock = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
            defer _ = mlx.mlx_array_free(stock);
            qsa_nax_override = true;
            const nax = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
            defer _ = mlx.mlx_array_free(nax);
            try std.testing.expect(qsa_gather_used_nax);
            try std.testing.expect(qsaProbeAllFinite(s, nax));
            try std.testing.expect(qsaProbeAllFinite(s, stock));
            try std.testing.expect(qsaProbeAllFinite(s, ref));
            const max_stock = try attn256MaxDiff(stock, ref, s);
            const max_nax = try attn256MaxDiff(nax, ref, s);
            errdefer std.debug.print("[cooler={}] kb={d} kL={d}: max_stock={e} max_nax={e}\n", .{ use_cooler, c.kb, c.kL, max_stock, max_nax });
            try std.testing.expect(max_nax <= @max(max_stock, QSA_NAX_PROBE_FLOOR));
        }
    }
}

test "gatherQsa256 NAX: probe failure latches stock gather bit-identical to the stock arm" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    qsa_gather_override = true;
    defer qsa_gather_override = null;
    const saved_nax = qsa_nax_override;
    const saved_fail = qsa_nax_probe_fail_override;
    defer {
        qsa_nax_override = saved_nax;
        qsa_nax_probe_fail_override = saved_fail;
        qsaNaxProbeReset();
    }
    var prng = std.Random.DefaultPrng.init(0xa11);
    const rnd = prng.random();
    const qL: c_int = 16;
    const kL: c_int = 16;
    const kb: c_int = 512;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;
    qsa_nax_override = false;
    const stock = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(stock);
    qsa_nax_probe_fail_override = true;
    qsaNaxProbeReset();
    qsa_nax_override = true;
    const fallback = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(fallback);
    try std.testing.expect(!qsa_gather_used_nax);
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(stock, fallback, s));
}

test "gatherQsa256 NAX: a probe mismatch latches the stock gather" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    qsa_gather_override = true;
    defer qsa_gather_override = null;
    const saved_nax = qsa_nax_override;
    const saved_fail = qsa_nax_probe_fail_override;
    const saved_flip = qsa_nax_probe_flip_override;
    defer {
        qsa_nax_override = saved_nax;
        qsa_nax_probe_fail_override = saved_fail;
        qsa_nax_probe_flip_override = saved_flip;
        qsaNaxProbeReset();
    }
    var prng = std.Random.DefaultPrng.init(0xa11);
    const rnd = prng.random();
    const qL: c_int = 16;
    const kL: c_int = 16;
    const kb: c_int = 512;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, kL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;
    qsa_nax_override = false;
    const stock = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(stock);
    qsa_nax_probe_fail_override = false;
    qsa_nax_probe_flip_override = true;
    qsaNaxProbeReset();
    qsa_nax_override = true;
    const fallback = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(fallback);
    try std.testing.expect(qsaNaxProbeFailed());
    try std.testing.expect(!qsa_gather_used_nax);
    try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(stock, fallback, s));
}

test "gatherQsa256 NAX: a packed probe mismatch at 8 or at 6 bits latches the stock gather" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    const saved_fail = qsa_nax_probe_fail_override;
    const saved_flip = qsa_nax_probe_flip_packed_bits;
    defer {
        qsa_nax_override = saved_nax;
        qsa_nax_probe_fail_override = saved_fail;
        qsa_nax_probe_flip_packed_bits = saved_flip;
        qsaNaxProbeReset();
    }
    qsa_nax_probe_fail_override = false;
    qsa_nax_override = true;
    for ([_]?u8{ 8, 6, null }) |flipped| {
        qsa_nax_probe_flip_packed_bits = flipped;
        qsaNaxProbeReset();
        try qsaNaxArm(mlx.gpuStream());
        try std.testing.expectEqual(flipped != null, qsaNaxProbeFailed());
    }
}

test "gatherQsa256 NAX: probe passes on this machine" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    const saved_fail = qsa_nax_probe_fail_override;
    const saved_flip = qsa_nax_probe_flip_override;
    defer {
        qsa_nax_override = saved_nax;
        qsa_nax_probe_fail_override = saved_fail;
        qsa_nax_probe_flip_override = saved_flip;
        qsaNaxProbeReset();
    }
    qsa_nax_probe_fail_override = false;
    qsa_nax_probe_flip_override = false;
    qsa_nax_override = true;
    qsaNaxProbeReset();
    try qsaNaxArm(mlx.gpuStream());
    try std.testing.expect(!qsaNaxProbeFailed());
    try std.testing.expect(qsaNaxEnabled());
}

test "gatherQsa256 NAX: latch is consulted before NAX kernel construction" {
    const saved_fail = qsa_nax_probe_fail_override;
    const saved_nax = qsa_nax_override;
    defer {
        qsa_nax_probe_fail_override = saved_fail;
        qsa_nax_override = saved_nax;
        qsaNaxProbeReset();
    }
    qsa_nax_probe_fail_override = true;
    qsaNaxProbeReset();
    try qsaNaxArm(mlx.gpuStream());
    try std.testing.expect(qsaNaxProbeFailed());
    try std.testing.expect(!qsaNaxEnabled());
    const builds = qsaNaxKernelBuilds();
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    qsa_gather_override = true;
    defer qsa_gather_override = null;
    qsa_nax_override = true;
    var prng = std.Random.DefaultPrng.init(0xb0);
    const rnd = prng.random();
    const qL: c_int = 16;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, qL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, qL, 512, 4);
    defer fx.deinit();
    const out = (try gatherQsa256(s, q, k, v, 1.0 / 16.0, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(out);
    try std.testing.expect(!qsa_gather_used_nax);
    try std.testing.expectEqual(builds, qsaNaxKernelBuilds());
}

test "gatherQsa256: declines a non-GPU stream before kernel selection" {
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    try std.testing.expect(!mlx.streamIsGpu(cpu));
    qsa_gather_override = true;
    defer qsa_gather_override = null;
    var prng = std.Random.DefaultPrng.init(0xc0);
    const rnd = prng.random();
    const qL: c_int = 16;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, qL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, cpu);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, cpu);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, cpu);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, qL, 4, 4);
    defer fx.deinit();
    try std.testing.expect((try gatherQsa256(cpu, q, k, v, 1.0 / 16.0, fx.blocks, 4)) == null);
}

test "gatherQsa256: stock then NAX each fire one engaged line" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    qsa_gather_override = true;
    defer qsa_gather_override = null;
    const saved_nax = qsa_nax_override;
    defer qsa_nax_override = saved_nax;
    qwen4_qsa_state.qsa_engaged_bits.reset();
    qsa_gather_engaged_stock = 0;
    qsa_gather_engaged_nax = 0;
    var prng = std.Random.DefaultPrng.init(0xd0);
    const rnd = prng.random();
    const qL: c_int = 16;
    const q_shape = [_]c_int{ 1, 24, qL, 256 };
    const kv_shape = [_]c_int{ 1, 2, qL, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, qL, 512, 4);
    defer fx.deinit();
    const scale: f32 = 1.0 / 16.0;
    qsa_nax_override = false;
    const a = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(a);
    qsa_nax_override = true;
    qsa_nax_probe_fail_override = false;
    qsaNaxProbeReset();
    const b = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(b);
    try std.testing.expectEqual(@as(u32, 1), qsa_gather_engaged_stock);
    try std.testing.expectEqual(@as(u32, 1), qsa_gather_engaged_nax);
}

test "qsaBatchedGatherEnabled: default on, override restores the dense padded mask" {
    const prev = qsa_batched_gather_override;
    defer qsa_batched_gather_override = prev;
    qsa_batched_gather_override = true;
    try std.testing.expect(qsaBatchedGatherEnabled());
    qsa_batched_gather_override = false;
    try std.testing.expect(!qsaBatchedGatherEnabled());
}

test "qsa packed FC: sushi_attn_qsa256_packed covers BITS {2,3,4,6,8}, GS {32,64,128}, NSG {1,2,8} bit-exact on sushi.metallib" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0x9A7E_F00D);
    const rnd = prng.random();
    const qL: c_int = 4;
    const kL: c_int = 20;
    const kb: c_int = 3;
    const ratio: c_int = 4;
    const scale: f32 = 1.0 / 16.0;
    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = try mlx.newData(&scl_data, &one, .float32);
    defer _ = mlx.mlx_array_free(scl);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, ratio);
    defer fx.deinit();

    const dense_k = try getAttnQsa256Kernel();
    const packed_k = try getQsaGatherPackedKernel(false);

    const runKernel = struct {
        fn go(
            st: mlx.mlx_stream,
            kern: mlx.mlx_fast_metal_kernel,
            q_arr: mlx.mlx_array,
            ins: []const mlx.mlx_array,
            h_kv: c_int,
            nsg: c_int,
            rat: c_int,
            bits: ?u8,
            gs: ?u32,
        ) !mlx.mlx_array {
            const qs = mlx.getShape(q_arr);
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o_shape, 4, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, qs[2] * 32, h_kv * nsg, qs[0]));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, nsg, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BK", QSA_GATHER_BK));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATIO", rat));
            if (bits) |b| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(b)));
            if (gs) |g| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(g)));
            const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, st));
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
            try mlx.check(mlx.mlx_array_eval(out));
            return out;
        }
    }.go;

    // Sweep all 5 bit widths (2, 3, 4, 6, 8) and all 3 group sizes (32, 64, 128) at NSG=2 (gqa=12).
    const q12 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, qL, 256 }, s);
    defer _ = mlx.mlx_array_free(q12);
    inline for (.{ q12, scl, fx.blocks }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
    const k2 = try testRandWeightBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(k2);
    const v2 = try testRandWeightBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(v2);

    // BITS and GS are orthogonal in sushi_qsa_unpack8 ((c8*8)/gs vs 5-arm BITS leaf); cover all 5 BITS and all 3 GS at NSG=2.
    const combos = [_]struct { bits: u8, gs: u32 }{
        .{ .bits = 2, .gs = 32 },
        .{ .bits = 3, .gs = 64 },
        .{ .bits = 4, .gs = 128 },
        .{ .bits = 6, .gs = 32 },
        .{ .bits = 8, .gs = 64 },
    };
    const have_nax = verifyQmmNaxAvailable() and qsaNaxOsOk();
    const nax_packed_k: ?mlx.mlx_fast_metal_kernel = if (have_nax) try getQsaGatherPackedKernel(true) else null;

    for (combos) |c| {
        var kp = try kv_quant.quantizeAffine(s, k2, c.gs, c.bits);
        defer kp.deinit();
        var vp = try kv_quant.quantizeAffine(s, v2, c.gs, c.bits);
        defer vp.deinit();
        const kd = try kv_quant.dequantizeAffine(s, kp.q, kp.scales, kp.biases, c.gs, c.bits);
        defer _ = mlx.mlx_array_free(kd);
        const vd = try kv_quant.dequantizeAffine(s, vp.q, vp.scales, vp.biases, c.gs, c.bits);
        defer _ = mlx.mlx_array_free(vd);
        // Materialize quantize/dequantize inputs before counting Cooler kernel calls so lazy MLX graphs do not bridge inside runKernel.
        inline for (.{ kp.q, kp.scales, kp.biases, vp.q, vp.scales, vp.biases, kd, vd }) |arr|
            try mlx.check(mlx.mlx_array_eval(arr));

        const mlx_before = mlx.engine.mlxCalls();
        const want = try runKernel(s, dense_k, q12, &.{ q12, kd, vd, scl, fx.blocks }, 2, 2, ratio, null, null);
        defer _ = mlx.mlx_array_free(want);
        const got = try runKernel(s, packed_k, q12, &.{ q12, kp.q, vp.q, scl, fx.blocks, kp.scales, kp.biases, vp.scales, vp.biases }, 2, 2, ratio, c.bits, c.gs);
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqual(mlx_before, mlx.engine.mlxCalls());
        try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(got, want, s));

        if (nax_packed_k) |nk| {
            const nax_before = mlx.engine.mlxCalls();
            const got_nax = try runKernel(s, nk, q12, &.{ q12, kp.q, vp.q, scl, fx.blocks, kp.scales, kp.biases, vp.scales, vp.biases }, 2, 2, ratio, c.bits, c.gs);
            defer _ = mlx.mlx_array_free(got_nax);
            try std.testing.expectEqual(nax_before, mlx.engine.mlxCalls());
            try std.testing.expect(try attn256MaxDiff(got_nax, want, s) < 0.005);
        }
    }

    // Exercise NSG = 1 (gqa=4) and NSG = 8 (gqa=60) on both sushi_attn_qsa256 and sushi_attn_qsa256_packed.
    const k1 = try testRandWeightBf16(rnd, &[_]c_int{ 1, 1, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(k1);
    const v1 = try testRandWeightBf16(rnd, &[_]c_int{ 1, 1, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(v1);
    var kp1 = try kv_quant.quantizeAffine(s, k1, 64, 3);
    defer kp1.deinit();
    var vp1 = try kv_quant.quantizeAffine(s, v1, 64, 3);
    defer vp1.deinit();
    const kd1 = try kv_quant.dequantizeAffine(s, kp1.q, kp1.scales, kp1.biases, 64, 3);
    defer _ = mlx.mlx_array_free(kd1);
    const vd1 = try kv_quant.dequantizeAffine(s, vp1.q, vp1.scales, vp1.biases, 64, 3);
    defer _ = mlx.mlx_array_free(vd1);
    inline for (.{ kp1.q, kp1.scales, kp1.biases, vp1.q, vp1.scales, vp1.biases, kd1, vd1 }) |arr|
        try mlx.check(mlx.mlx_array_eval(arr));
    for ([_][2]c_int{ .{ 4, 1 }, .{ 60, 8 } }) |gn| {
        const qn = try attn256RandBf16(rnd, &[_]c_int{ 1, gn[0], qL, 256 }, s);
        defer _ = mlx.mlx_array_free(qn);
        try mlx.check(mlx.mlx_array_eval(qn));
        const mlx_before = mlx.engine.mlxCalls();
        const want = try runKernel(s, dense_k, qn, &.{ qn, kd1, vd1, scl, fx.blocks }, 1, gn[1], ratio, null, null);
        defer _ = mlx.mlx_array_free(want);
        const got = try runKernel(s, packed_k, qn, &.{ qn, kp1.q, vp1.q, scl, fx.blocks, kp1.scales, kp1.biases, vp1.scales, vp1.biases }, 1, gn[1], ratio, 3, 64);
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqual(mlx_before, mlx.engine.mlxCalls());
        try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(got, want, s));
    }
}

test "gatherQsa256 NAX: qwen4_moe gqa=8 (16/2) engages dense and packed NAX with NSG=2" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable() or !qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    qsa_nax_override = true;
    defer qsa_nax_override = saved_nax;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    const saved_gather = qsa_gather_override;
    qsa_gather_override = true;
    defer qsa_gather_override = saved_gather;

    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x35b8);
    const rnd = prng.random();
    const qL: c_int = 40;
    const kL: c_int = 101;
    const kb: c_int = 6;
    const scale: f32 = 1.0 / 16.0;
    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 16, qL, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(v);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, 4);
    defer fx.deinit();

    // 1. Dense BF16 NAX (`sushi_qsa_nax_precise`) at gqa=8 vs stock & f32 reference.
    const ref = try attn256Reference(q, k, v, scale, "array", fx.mask, s);
    defer _ = mlx.mlx_array_free(ref);
    const out_dense = (try gatherQsa256(s, q, k, v, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(out_dense);
    try std.testing.expect(qsa_gather_used_nax);
    try std.testing.expect(try attn256MaxDiff(out_dense, ref, s) < 0.005);

    // 2. Packed KV8 NAX (`sushi_qsa_nax_packed`, NSG=2) at gqa=8 vs dequantized stock gather.
    var kp = try kv_quant.quantizeAffine(s, k, 64, 8);
    defer kp.deinit();
    var vp = try kv_quant.quantizeAffine(s, v, 64, 8);
    defer vp.deinit();
    const kd = try kv_quant.dequantizeAffine(s, kp.q, kp.scales, kp.biases, 64, 8);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try kv_quant.dequantizeAffine(s, vp.q, vp.scales, vp.biases, 64, 8);
    defer _ = mlx.mlx_array_free(vd);
    const view: DenseKVView = .{
        .k = kd,
        .v = vd,
        .owned = false,
        .has_quant_triple = true,
        .k_triple_q = kp.q,
        .k_triple_scales = kp.scales,
        .k_triple_biases = kp.biases,
        .v_triple_q = vp.q,
        .v_triple_scales = vp.scales,
        .v_triple_biases = vp.biases,
        .bits = 8,
        .group_size = 64,
    };
    const out_packed = (try gatherQsa256Packed(s, q, &view, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(out_packed);
    try std.testing.expect(qsa_gather_used_nax);
    qsa_nax_override = false;
    const out_stock = (try gatherQsa256Packed(s, q, &view, scale, fx.blocks, 4)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(out_stock);
    try std.testing.expect(!qsa_gather_used_nax);
    try std.testing.expect(try attn256MaxDiff(out_packed, out_stock, s) < 0.005);
}
