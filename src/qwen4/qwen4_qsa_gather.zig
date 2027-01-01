//! Tier 1b QSA leaf: dense/NAX/packed block-gather kernels and masked-SDPA dispatch.
//! Inside `src/qwen4/`, imports ONLY `qwen4_qsa_state.zig`.

const trunk_mod = @import("../trunk.zig");
const arch_msl = @import("msl.zig");
const std = @import("std");
const build_options = @import("build_options");
const test_seam_cells = @import("../test_seam_cells.zig");
const mlx = @import("../tensor.zig");
const api = @import("../tensor/api.zig");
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

pub inline fn qsaGatherOverridePtr() *?bool {
    return &test_seam_cells.state().qsa_gather_override;
}

/// The block-gather kernel serves the qwen4_exp QSA prefill; the override restores the dense
/// [S, kv] mask arm.
pub fn qsaGatherEnabled() bool {
    return if (comptime build_options.test_seams) test_seam_cells.state().qsa_gather_override orelse true else true;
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

pub inline fn qsaDecodeGatherOverridePtr() *?bool {
    return &test_seam_cells.state().qsa_decode_gather_override;
}

/// Decode-width QSA gather (S==1): reuse the sorted block selection and read
/// only the selected blocks + incomplete tail instead of the full KV — O(topk)
/// per step, never O(kv). The override restores the dense bool-mask arm (same selection,
/// full-KV SDPA).
pub fn qsaDecodeGatherEnabled() bool {
    return if (comptime build_options.test_seams) test_seam_cells.state().qsa_decode_gather_override orelse true else true;
}

pub inline fn qsaBatchedGatherOverridePtr() *?bool {
    return &test_seam_cells.state().qsa_batched_gather_override;
}

pub fn qsaBatchedGatherEnabled() bool {
    return if (comptime build_options.test_seams) test_seam_cells.state().qsa_batched_gather_override orelse true else true;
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
pub const ATTN_QSA256_KERNEL_SOURCE = arch_msl.qgat.ATTN_QSA256_KERNEL_SOURCE;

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

pub const QSA_TILE_UNION_KERNEL_HEADER = arch_msl.qgat.QSA_TILE_UNION_KERNEL_HEADER;

/// sushi_qsa_tile_union: merges up to 4 consecutive queries' sorted selected block lists
/// (`blocks[b, q_base + i, 0..nsel_i)` plus each query's causal partial tail block `complete_i`
/// when `ntail_i > 0`) into strictly ascending `unique_blocks[b, t, 0..U_t)`, per-block 4-bit
/// `row_mask[b, t, 0..U_t)`, and `tile_counts[b, t] = U_t`. Uses 64 threads per tile with
/// pivot-partitioned 4-way merge (8 bytes TG memory, exact for any KB and qL).
pub const QSA_TILE_UNION_KERNEL_SOURCE = arch_msl.qgat.QSA_TILE_UNION_KERNEL_SOURCE;

/// sushi_attn_qsa256_tiled[_packed]: 4q x gqa exact QSA prefill gather over tile-union blocks.
/// Each threadgroup owns 4 consecutive queries x gqa heads (NSG = ceil(4*gqa/8) simdgroups, 0%
/// MMA row padding at gqa = 8/12/16). Unique K/V blocks are staged (and for packed caches,
/// dequantized once) into a shared row-major 16 KiB TG tile (`LDV == BD`, 8-element XOR
/// swizzle `c8 ^ (row & 7)` on `uint4` staging + swizzled QK scalar / PV `vec<T,2>` reads, so
/// exactly 16,384 B static TG memory lands on the 2-TG/core side of Apple 32 KiB cores) with
/// 4-way unrolled QK MMA (`dd` outer, 4 independent `Sfrag[0..3]` accumulators, `vec<T,2> Qfrag`
/// to avoid register spill). Per-block ids/masks are read straight from device memory
/// (`ublk`/`umask[u0 + b]`, `b < nb_step` guarded) instead of a `tg_blk`/`tg_mask` TG copy.
pub const ATTN_QSA256_TILED_KERNEL_SOURCE = arch_msl.qgat.ATTN_QSA256_TILED_KERNEL_SOURCE;

var qsa_tile_union_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var attn_qsa256_tiled_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };

pub inline fn qsaTiledGatherOverridePtr() *?bool {
    return &test_seam_cells.state().qsa_tiled_gather_override;
}
pub var qsa_gather_used_tiled: bool = false;

pub fn qsaTiledGatherEnabled() bool {
    return if (comptime build_options.test_seams) test_seam_cells.state().qsa_tiled_gather_override orelse true else true;
}

fn getQsaTileUnionKernel() !mlx.mlx_fast_metal_kernel {
    if (qsa_tile_union_kernel_cached) |k| return k;
    const input_names = [_][*:0]const u8{ "blocks", "kl_in", "umax_in" };
    const output_names = [_][*:0]const u8{ "unique_blocks", "row_mask", "tile_counts" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_qsa_tile_union",
        in_vec,
        out_vec,
        QSA_TILE_UNION_KERNEL_SOURCE,
        QSA_TILE_UNION_KERNEL_HEADER,
        false,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    qsa_tile_union_kernel_cached = kernel;
    return kernel;
}

fn getAttnQsa256TiledKernel(is_packed: bool) !mlx.mlx_fast_metal_kernel {
    const slot = &attn_qsa256_tiled_kernels[@intFromBool(is_packed)];
    if (slot.*) |k| return k;
    const dense_names = [_][*:0]const u8{ "q", "k", "v", "scl", "unique_blocks", "row_mask", "tile_counts" };
    const packed_names = [_][*:0]const u8{ "q", "k", "v", "scl", "unique_blocks", "row_mask", "tile_counts", "ksc", "kbi", "vsc", "vbi" };
    const names: []const [*:0]const u8 = if (is_packed) &packed_names else &dense_names;
    const outputs = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(names.ptr, names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const name: [*:0]const u8 = if (is_packed) "sushi_attn_qsa256_tiled_packed" else "sushi_attn_qsa256_tiled";
    const header: [*:0]const u8 = if (is_packed) QSA_PACKED_HEADER ++ ATTN_QSA256_KERNEL_HEADER else ATTN_QSA256_KERNEL_HEADER;
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, ATTN_QSA256_TILED_KERNEL_SOURCE, header, false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = kernel;
    return kernel;
}

pub const QsaTileUnionResult = struct {
    unique_blocks: mlx.mlx_array,
    row_mask: mlx.mlx_array,
    tile_counts: mlx.mlx_array,
    u_max: c_int,

    pub fn deinit(self: *QsaTileUnionResult) void {
        if (self.unique_blocks.ctx != null) _ = mlx.mlx_array_free(self.unique_blocks);
        if (self.row_mask.ctx != null) _ = mlx.mlx_array_free(self.row_mask);
        if (self.tile_counts.ctx != null) _ = mlx.mlx_array_free(self.tile_counts);
        self.unique_blocks = .{ .ctx = null };
        self.row_mask = .{ .ctx = null };
        self.tile_counts = .{ .ctx = null };
    }
};

const QsaTileUnionCfgKey = struct {
    b: c_int,
    n_tiles: c_int,
    u_max: c_int,
    ratio: c_int,
};
var qsa_tile_union_cfgs = QsaCfgCache(QsaTileUnionCfgKey, 1){};

pub fn qsaTileUnionMaxBlocks(k_len: c_int, kb: c_int, ratio: c_int) c_int {
    const nb_all: c_int = @divTrunc(k_len + ratio - 1, ratio);
    const cap: c_int = @intCast(@min(@as(i64, nb_all), 4 * (@as(i64, kb) + 1)));
    return @max(cap, 1);
}

/// Builds per-4q-tile deduplicated sorted block lists and 4-bit row masks for `blocks [B, qL, KB]`.
pub fn qsaTileUnion(
    s: mlx.mlx_stream,
    blocks: mlx.mlx_array,
    k_len: c_int,
    ratio: c_int,
) !QsaTileUnionResult {
    const bs = mlx.getShape(blocks);
    const b: c_int = bs[0];
    const q_len: c_int = bs[1];
    const kb: c_int = bs[2];
    const n_tiles: c_int = @divTrunc(q_len + 3, 4);
    const u_max: c_int = qsaTileUnionMaxBlocks(k_len, kb, ratio);

    const key = QsaTileUnionCfgKey{ .b = b, .n_tiles = n_tiles, .u_max = u_max, .ratio = ratio };
    const cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_tile_union_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const ub_shape = [_]c_int{ b, n_tiles, u_max };
        const tc_shape = [_]c_int{ b, n_tiles };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ub_shape, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ub_shape, 3, .uint8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &tc_shape, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, n_tiles * 64, b, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 64, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
        qsa_tile_union_cfgs.put(key, .{config});
        break :blk .{config};
    };

    const kernel = try getQsaTileUnionKernel();
    const kl_arr = try mlx.newInt(k_len);
    defer _ = mlx.mlx_array_free(kl_arr);
    const umax_arr = try mlx.newInt(u_max);
    defer _ = mlx.mlx_array_free(umax_arr);
    const inputs_arr = [_]mlx.mlx_array{ blocks, kl_arr, umax_arr };
    const iv = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfgs[0], s));
    if (mlx.mlx_vector_array_size(ov) != 3) return error.MetalKernelBadOutputCount;

    var res: QsaTileUnionResult = .{
        .unique_blocks = mlx.mlx_array_new(),
        .row_mask = mlx.mlx_array_new(),
        .tile_counts = mlx.mlx_array_new(),
        .u_max = u_max,
    };
    errdefer res.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&res.unique_blocks, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&res.row_mask, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&res.tile_counts, ov, 2));
    return res;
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

fn qsaNaxGateOn() bool {
    if (qsa_nax_override) |v| return v;
    if (qsa_nax_env) |v| return v;
    const raw = std.c.getenv("SUSHI_QSA_NAX");
    const v = qsaNaxEnabledFrom(if (raw) |r| std.mem.sliceTo(r, 0) else null);
    qsa_nax_env = v;
    return v;
}

pub fn qsaNaxEnabled() bool {
    if (qsaNaxProbeFailed()) return false;
    return qsaNaxGateOn();
}

pub fn qsaNaxSymI8Enabled() bool {
    if (qsaNaxSymI8ProbeFailed()) return false;
    return qsaNaxGateOn();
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
/// Independent NAX trial for `sym_i8` gs=16 so affine and sym_i8 probes cannot mask each other.
var qsa_nax_sym_i8_trial: arm_trial.Verdict = .{};
pub var qsa_nax_probe_fail_override: bool = false;
pub var qsa_nax_probe_flip_override: bool = false;
pub var qsa_nax_probe_flip_packed_bits: ?u8 = null;
pub var qsa_nax_probe_flip_sym_i8: bool = false;
var qsa_nax_kernel_builds: usize = 0;
pub var qsa_gather_used_nax: bool = false;
pub var qsa_gather_used_pair: bool = false;
pub var qsa_gather_engaged_stock: u32 = 0;
pub var qsa_gather_engaged_nax: u32 = 0;

/// Whether the trial declined the arm on the side a forward makes arrays on now.
pub fn qsaNaxProbeFailed() bool {
    return qsa_nax_trial.declined(arm_trial.making());
}

pub fn qsaNaxSymI8ProbeFailed() bool {
    return qsa_nax_sym_i8_trial.declined(arm_trial.making());
}

pub fn qsaNaxProbeReset() void {
    qsa_nax_trial.reset();
    qsa_nax_sym_i8_trial.reset();
}

pub fn qsaNaxKernelBuilds() usize {
    return qsa_nax_kernel_builds;
}

/// Probes the NAX gather once a process, on `s`: the load's stream or a forward's.
pub fn qsaNaxArm(s: mlx.mlx_stream) !void {
    const side = arm_trial.sideOf(s);
    if (qsa_nax_probe_fail_override) {
        qsa_nax_trial.set(side, false);
        qsa_nax_sym_i8_trial.set(side, false);
        return;
    }
    const need_affine = !qsa_nax_trial.tried(side);
    const need_sym = !qsa_nax_sym_i8_trial.tried(side);
    if (!need_affine and !need_sym) return;
    if (!qsaNaxGateOn()) return;
    if (!verifyQmmNaxAvailable()) return;
    if (!qsaNaxOsOk()) return;
    if (need_affine) qsa_nax_trial.set(side, try arm_trial.run(s, probeTrial(qsaNaxRunProbe), .{s}));
    if (need_sym) qsa_nax_sym_i8_trial.set(side, try arm_trial.run(s, probeTrial(qsaNaxRunSymI8Probe), .{s}));
}

const QSA_NAX_PROBE_FLOOR: f32 = 4.9e-4;
const QSA_NAX_SYM_I8_PROBE_FLOOR: f32 = 2.0e-3;

/// A paired NAX tile holds two queries' 8 heads in its 16 rows (GQA 8): its block union is capped
/// by the kernel's `UNI_CAP`.
pub const QSA_NAX_PAIR_UNI_CAP: c_int = 512;

/// Whether the NAX gather pairs two adjacent queries per tile at this geometry: only GQA 8 leaves
/// rows 8..15 of the 16-row tile idle, the union of the pair's block picks must fit the cap, and
/// the packed variant (its own tile walk, one query a threadgroup) stays unpaired.
pub fn qsaNaxPaired(gqa: c_int, kb: c_int, is_packed: bool) bool {
    return !is_packed and gqa == 8 and kb <= QSA_NAX_PAIR_UNI_CAP;
}

/// Threadgroups along the query axis: one a query, or one a query pair.
pub fn qsaGatherGroups(q_len: c_int, paired: bool) c_int {
    return if (paired) @divTrunc(q_len + 1, 2) else q_len;
}

/// Threadgroup memory of the NAX gather: PAIR=0 stages both exchange halves (4,096 B),
/// while PAIR=1 keeps one exchange half (2,048 B) plus the union buffers to stay under 8,192 B.
pub fn qsaNaxTgBytes(paired: bool) usize {
    const xchg_one: usize = 2 * 8 * 32 * 4;
    if (!paired) return 2 * xchg_one;
    return xchg_one + @sizeOf(u32) * (2 * QSA_NAX_PAIR_UNI_CAP + 2) + @sizeOf(u16) * (QSA_NAX_PAIR_UNI_CAP + 2) + 2 * @sizeOf(i32);
}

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
    const paired = nax and qsaNaxPaired(gqa, mlx.getShape(blocks)[2], packed_kv != null);
    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = mlx.newData(&scl_data, &one, .float32) catch return null;
    defer _ = mlx.mlx_array_free(scl);
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
    if (mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_set_grid(config, qsaGatherGroups(qs[2], paired) * 32, ks[1] * nsg, qs[0]) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio) != 0) return null;
    if (nax and packed_kv == null) {
        if (mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(config, "PAIR", paired) != 0) return null;
    }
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
    return qsaNaxProbeHeads(s, 24) and qsaNaxProbeHeads(s, 16);
}

/// One probe per grouped-head geometry the kernel serves: Flash Next's 24 query heads (GQA 12) and
/// Qwen4's 16 (GQA 8, which a tile pairs two queries of).
fn qsaNaxProbeHeads(s: mlx.mlx_stream, hq: c_int) bool {
    const q = qsaProbeLcgBf16(s, &[_]c_int{ 1, hq, 16, 256 }, 0x9A7E016) orelse return false;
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

fn qsaGatherSymI8ProbeDispatch(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    kq: mlx.mlx_array,
    vq: mlx.mlx_array,
    ksc: mlx.mlx_array,
    vsc: mlx.mlx_array,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
    nax: bool,
) ?mlx.mlx_array {
    const kernel = getQsaGatherSymI8Kernel(nax) catch return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(kq);
    const gqa: c_int = @divTrunc(qs[1], ks[1]);
    const nsg: c_int = if (nax) 8 else if (gqa > 16) 4 else if (gqa > 8) 2 else 1;
    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = mlx.newData(&scl_data, &one, .float32) catch return null;
    defer _ = mlx.mlx_array_free(scl);
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
    if (mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16) != 0) return null;
    if (nax) {
        if (mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 256, ks[1], qs[0]) != 0) return null;
        if (mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1) != 0) return null;
    } else {
        if (mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 32, ks[1] * nsg, qs[0]) != 0) return null;
        if (mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1) != 0) return null;
        if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg) != 0) return null;
        if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", QSA_GATHER_BK) != 0) return null;
    }
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio) != 0) return null;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", 16) != 0) return null;
    const inputs_arr = [_]mlx.mlx_array{ q, kq, vq, scl, blocks, ksc, vsc };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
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

fn qsaNaxRunSymI8Probe(s: mlx.mlx_stream) bool {
    if (mlx.noGpuBackend() or !mlx.streamIsGpu(s)) return false;
    return qsaNaxProbeSymI8Heads(s, 24) and qsaNaxProbeSymI8Heads(s, 16);
}

fn qsaNaxProbeSymI8Heads(s: mlx.mlx_stream, hq: c_int) bool {
    const q = qsaProbeLcgBf16(s, &[_]c_int{ 1, hq, 16, 256 }, 0x9A7E016) orelse return false;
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
    var qk = kv_quant.quantizeSymI8(s, k, 16) catch return false;
    defer qk.deinit();
    var qv = kv_quant.quantizeSymI8(s, v, 16) catch return false;
    defer qv.deinit();
    const kd = kv_quant.dequantizeSymI8(s, qk.q, qk.scales, 16, .bfloat16) catch return false;
    defer _ = mlx.mlx_array_free(kd);
    const vd = kv_quant.dequantizeSymI8(s, qv.q, qv.scales, 16, .bfloat16) catch return false;
    defer _ = mlx.mlx_array_free(vd);
    const stock = qsaGatherSymI8ProbeDispatch(s, q, qk.q, qv.q, qk.scales, qv.scales, scale, blocks, ratio, false) orelse return false;
    defer _ = mlx.mlx_array_free(stock);
    var nax = qsaGatherSymI8ProbeDispatch(s, q, qk.q, qv.q, qk.scales, qv.scales, scale, blocks, ratio, true) orelse return false;
    defer _ = mlx.mlx_array_free(nax);
    if (qsa_nax_probe_flip_sym_i8) {
        const flipped = qsaProbeCorruptFirst(s, nax) orelse return false;
        _ = mlx.mlx_array_free(nax);
        nax = flipped;
    }
    const ref = qsaGatherF32Reference(q, kd, vd, scale, blocks, ratio, s) catch return false;
    defer _ = mlx.mlx_array_free(ref);
    if (!qsaProbeAllFinite(s, nax) or !qsaProbeAllFinite(s, stock) or !qsaProbeAllFinite(s, ref)) {
        log.info("[qsa-gather] disabled: sym_i8 gs=16 probe mismatch (non-finite)\n", .{});
        return false;
    }
    const max_stock = qsaProbeMaxAbsDiff(s, stock, ref) orelse return false;
    const max_nax = qsaProbeMaxAbsDiff(s, nax, ref) orelse return false;
    // `sushi_qsa_sym_i8_nax` unpacks K/V to fp16 while stock computes in fp32 (up to ~2 BF16 ULPs).
    if (!(max_nax <= @max(2.0 * max_stock, QSA_NAX_SYM_I8_PROBE_FLOOR))) {
        log.info("[qsa-gather] disabled: sym_i8 gs=16 probe mismatch (nax vs stock)\n", .{});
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
pub const QSA_PACKED_HEADER = arch_msl.qgat.QSA_PACKED_HEADER;

/// [stock, nax]
var qsa_gather_packed_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var qsa_gather_sym_i8_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };

fn getQsaGatherSymI8Kernel(nax: bool) !mlx.mlx_fast_metal_kernel {
    if (nax and !verifyQmmNaxAvailable()) return error.NaxUnavailable;
    const slot = &qsa_gather_sym_i8_kernels[@intFromBool(nax)];
    if (slot.*) |kernel| return kernel;
    const names = [_][*:0]const u8{ "q", "k", "v", "scl", "blocks", "ksc", "vsc" };
    const outputs = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const name: [*:0]const u8 = if (nax) "sushi_qsa_sym_i8_nax" else "sushi_attn_qsa256_sym_i8";
    const source: [*:0]const u8 = if (nax) @embedFile("../kernels/qsa_sym_i8_nax.metal") else ATTN_QSA256_KERNEL_SOURCE;
    const header: [*:0]const u8 = if (nax) @embedFile("../kernels/qsa_sym_i8_nax_header.metal") else @embedFile("../kernels/qsa_sym_i8_header.metal") ++ ATTN_QSA256_KERNEL_HEADER;
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = kernel;
    return kernel;
}

var qsa_sym_i8_cfgs = QsaCfgCache(QsaGatherCfgKey, 1){};
var qsa_sym_i8_engaged_bits: OneShotBits = .{};

fn gatherQsa256SymI8(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    view: DenseKVView,
    scale: f32,
    blocks: mlx.mlx_array,
    ratio: c_int,
) !?mlx.mlx_array {
    if (!qsaGatherEnabled() or !mlx.streamIsGpu(s)) return null;
    if (view.bits != 8 or view.group_size != 16) return null;
    const t = view.quantTriples() orelse return null;
    const k = t.k_q;
    const v = t.v_q;
    const ksc = t.k_scales;
    const vsc = t.v_scales;
    if (blocks.ctx == null or mlx.mlx_array_ndim(blocks) != 3 or mlx.mlx_array_dtype(blocks) != .int32) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;
    if (ksc.ctx == null or vsc.ctx == null or mlx.mlx_array_ndim(ksc) != 4 or mlx.mlx_array_ndim(vsc) != 4) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(k) != .uint32 or mlx.mlx_array_dtype(v) != .uint32) return null;
    if (mlx.mlx_array_dtype(ksc) != .float16 or mlx.mlx_array_dtype(vsc) != .float16) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    const kscs = mlx.getShape(ksc);
    const vscs = mlx.getShape(vsc);
    if (qs[3] != 256 or ks[3] != 64 or vs[3] != 64 or kscs[3] != 16 or vscs[3] != 16) return null;
    if (ks[1] <= 0 or @rem(qs[1], ks[1]) != 0) return null;
    const gqa: c_int = @divTrunc(qs[1], ks[1]);
    if (gqa <= 0 or gqa > 64) return null;
    if (ks[2] < qs[2] or ks[2] != vs[2] or ks[1] != vs[1] or ks[0] != qs[0] or vs[0] != qs[0]) return null;
    if (kscs[0] != ks[0] or kscs[1] != ks[1] or kscs[2] != ks[2]) return null;
    if (vscs[0] != ks[0] or vscs[1] != ks[1] or vscs[2] != ks[2]) return null;
    if (bs[0] != qs[0] or bs[1] != qs[2] or bs[2] <= 0 or ratio <= 0) return null;
    const qst = mlx.mlx_array_strides(q);
    const kst = mlx.mlx_array_strides(k);
    const vst = mlx.mlx_array_strides(v);
    const bst = mlx.mlx_array_strides(blocks);
    if (qst[3] != 1 or kst[3] != 1 or vst[3] != 1 or bst[2] != 1) return null;
    const ksc_st = mlx.mlx_array_strides(ksc);
    const vsc_st = mlx.mlx_array_strides(vsc);
    if (ksc_st[3] != 1 or vsc_st[3] != 1) return null;
    if (!qsaBase4Aligned(q) or qst[1] % 2 != 0 or qst[2] % 2 != 0 or (qs[0] > 1 and qst[0] % 2 != 0)) return null;
    if (!qsaBase8Aligned(k) or !qsaBase8Aligned(v)) return null;
    for ([_]usize{ 0, 1, 2 }) |axis| {
        if (ks[axis] > 1 and (kst[axis] % 2 != 0 or vst[axis] % 2 != 0)) return null;
    }

    try qsaNaxArm(s);
    var use_nax = qsaNaxSymI8Enabled() and verifyQmmNaxAvailable() and qsaNaxOsOk() and gqa >= 1 and gqa <= 16 and
        qsaBase8Aligned(q) and qst[1] % 4 == 0 and qst[2] % 4 == 0 and (qs[0] <= 1 or qst[0] % 4 == 0) and
        qsaBase4Aligned(ksc) and qsaBase4Aligned(vsc) and
        ksc_st[2] % 2 == 0 and vsc_st[2] % 2 == 0 and ksc_st[1] % 2 == 0 and vsc_st[1] % 2 == 0 and
        (qs[0] <= 1 or vsc_st[0] % 2 == 0);
    const kernel = if (use_nax)
        getQsaGatherSymI8Kernel(true) catch blk: {
            qsa_nax_sym_i8_trial.set(arm_trial.sideOf(s), false);
            use_nax = false;
            break :blk getQsaGatherSymI8Kernel(false) catch return null;
        }
    else
        getQsaGatherSymI8Kernel(false) catch return null;

    qsa_gather_used_nax = use_nax;
    qsa_gather_used_tiled = false;
    qsa_gather_used_pair = false;

    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = try mlx.newData(&scl_data, &one, .float32);
    defer _ = mlx.mlx_array_free(scl);

    const nsg: c_int = if (use_nax or gqa > 32) 8 else if (gqa > 16) 4 else if (gqa > 8) 2 else 1;
    const bk: c_int = QSA_GATHER_BK;
    const key = QsaGatherCfgKey{
        .q_shape = ShapeKey.from(qs),
        .h_kv = ks[1],
        .nsg = nsg,
        .bk = bk,
        .ratio = ratio,
        .nax = use_nax,
        .k_blocks = bs[2],
        .dtype = .bfloat16,
        .packed_bits = 8,
        .packed_gs = 16,
    };
    const cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_sym_i8_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16));
        if (use_nax) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 256, ks[1], qs[0]));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", 16));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 32, ks[1] * nsg, qs[0]));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", 16));
        }
        qsa_sym_i8_cfgs.put(key, .{config});
        break :blk .{config};
    };

    const inputs = [_]mlx.mlx_array{ q, k, v, scl, blocks, ksc, vsc };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    if (qsa_sym_i8_engaged_bits.take(@intFromBool(use_nax))) {
        log.info("[qsa-gather] engaged: {s} S={d} kv={d} blocks={d} sym_i8/gs16\n", .{
            if (use_nax) "sushi_qsa_sym_i8_nax" else "sushi_attn_qsa256_sym_i8",
            qs[2],
            ks[2],
            bs[2],
        });
    }
    return out;
}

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
    tiled: bool = false,
    /// The NAX tile holds two queries (GQA 8): the grid is half the queries.
    pair: bool = false,
    /// Block picks a row (`blocks_shape[2]`): the pair gate's union cap reads it.
    k_blocks: c_int = 0,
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
    return gatherQsa256Impl(s, q, DenseKVView.borrowed(k, v), scale, blocks, ratio);
}

/// `gatherQsa256` straight off a PACKED cache (`view.hasQuantTriple()`): the kernel stages only
/// the rows each query gathers, so no layer attends a dense rebuild of the whole cache.
pub fn gatherQsa256Packed(s: mlx.mlx_stream, q: mlx.mlx_array, view: *const DenseKVView, scale: f32, blocks: mlx.mlx_array, ratio: c_int) !?mlx.mlx_array {
    if (!view.hasQuantTriple() or !qsaAttnKernelEnabled()) return null;
    if (view.scheme == .sym_i8) return gatherQsa256SymI8(s, q, view.*, scale, blocks, ratio);
    return gatherQsa256Impl(s, q, view.*, scale, blocks, ratio);
}

fn qsaBase4Aligned(a: mlx.mlx_array) bool {
    if (mlx.engine.byteOffset(a)) |off| return off % 4 == 0;
    var avail = false;
    if (mlx._mlx_array_is_available(&avail, a) != 0 or !avail) return true;
    const p = mlx.mlx_array_data_uint8(a) orelse return true;
    return @intFromPtr(p) % 4 == 0;
}

fn qsaBase8Aligned(a: mlx.mlx_array) bool {
    if (mlx.engine.byteOffset(a)) |off| return off % 8 == 0;
    var avail = false;
    if (mlx._mlx_array_is_available(&avail, a) != 0 or !avail) return true;
    const p = mlx.mlx_array_data_uint8(a) orelse return true;
    return @intFromPtr(p) % 8 == 0;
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
    const triples = view.quantTriples();
    const is_packed = triples != null;
    const k = if (triples) |t| t.k_q else view.kArr();
    const v = if (triples) |t| t.v_q else view.vArr();
    if (blocks.ctx == null or mlx.mlx_array_ndim(blocks) != 3 or mlx.mlx_array_dtype(blocks) != .int32) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (triples) |t| {
        if (!KVQuantConfig.supportedBits(view.bits)) return null;
        if (view.group_size == 0 or 256 % view.group_size != 0 or view.group_size % 8 != 0) return null;
        const g: c_int = @intCast(256 / view.group_size);
        for ([_]mlx.mlx_array{ t.k_scales, t.k_biases, t.v_scales, t.v_biases }) |a| {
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

    const qst = mlx.mlx_array_strides(q);
    const kst = mlx.mlx_array_strides(k);
    const vst = mlx.mlx_array_strides(v);
    const bst = mlx.mlx_array_strides(blocks);
    // Every gather kernel indexes `blk[b]` assuming unit block stride and loads Q as 4B `vec<T,2>` (or wider).
    if (qst[3] != 1 or bst[2] != 1) return null;
    if (!qsaBase4Aligned(q) or qst[1] % 2 != 0 or qst[2] % 2 != 0 or (qs[0] > 1 and qst[0] % 2 != 0)) return null;
    // Dense K/V kernels (NAX, tiled, and untiled) all read rows with 16B `uint4` loads.
    if (!is_packed) {
        if (kst[3] != 1 or vst[3] != 1 or
            kst[1] % 8 != 0 or kst[2] % 8 != 0 or
            vst[1] % 8 != 0 or vst[2] % 8 != 0 or
            (qs[0] > 1 and (kst[0] % 8 != 0 or vst[0] % 8 != 0)))
            return null;
    }
    try qsaNaxArm(s);
    const q_nax_aligned = qst[1] % 8 == 0 and qst[2] % 8 == 0 and attn256Base16Aligned(q);
    const nax_geometry = q_nax_aligned and ratio == 4 and qs[0] == 1 and ks[1] >= 1;
    var use_nax = nax_geometry and qsaNaxEnabled() and qsaNaxEligible(.bfloat16, .bfloat16, .bfloat16, qs[3], gqa, qs[2]);
    var use_tiled = !use_nax and qsaTiledGatherEnabled() and qs[2] >= 4 and gqa >= 1 and gqa <= 16 and
        @rem(QSA_GATHER_BK, ratio) == 0;
    const kernel = blk: {
        if (use_nax) {
            break :blk (if (is_packed) getQsaGatherPackedKernel(true) else getQsaNaxKernel()) catch {
                qsa_nax_trial.set(arm_trial.sideOf(s), false);
                use_nax = false;
                use_tiled = qsaTiledGatherEnabled() and qs[2] >= 4 and gqa >= 1 and gqa <= 16 and
                    @rem(QSA_GATHER_BK, ratio) == 0;
                if (use_tiled) {
                    if (getAttnQsa256TiledKernel(is_packed)) |tk| break :blk tk else |_| {
                        use_tiled = false;
                    }
                }
                break :blk (if (is_packed) getQsaGatherPackedKernel(false) else getAttnQsa256Kernel()) catch return null;
            };
        }
        if (use_tiled) {
            if (getAttnQsa256TiledKernel(is_packed)) |tk| break :blk tk else |_| {
                use_tiled = false;
            }
        }
        break :blk (if (is_packed) getQsaGatherPackedKernel(false) else getAttnQsa256Kernel()) catch return null;
    };
    qsa_gather_used_nax = use_nax;
    qsa_gather_used_tiled = use_tiled;
    qsa_gather_used_pair = use_nax and qsaNaxPaired(gqa, bs[2], is_packed);
    const paired = qsa_gather_used_pair;
    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const scl = try mlx.newData(&scl_data, &one, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const nsg: c_int = if (use_nax) 2 else if (use_tiled) @divTrunc(4 * gqa + 7, 8) else @divTrunc(gqa + 7, 8);
    const bk: c_int = QSA_GATHER_BK;
    const grid_x_tiles: c_int = if (use_tiled) @divTrunc(qs[2] + 3, 4) else qsaGatherGroups(qs[2], paired);
    const key = QsaGatherCfgKey{
        .q_shape = ShapeKey.from(qs),
        .h_kv = ks[1],
        .nsg = nsg,
        .bk = bk,
        .ratio = ratio,
        .nax = use_nax,
        .tiled = use_tiled,
        .pair = paired,
        .k_blocks = bs[2],
        .dtype = .bfloat16,
        .packed_bits = if (is_packed) view.bits else 0,
        .packed_gs = if (is_packed) view.group_size else 0,
    };
    const cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_gather_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, grid_x_tiles * 32, ks[1] * nsg, qs[0]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
        if (use_nax and !is_packed) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(config, "PAIR", paired));
        if (is_packed) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BITS", @intCast(view.bits)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", @intCast(view.group_size)));
        }
        qsa_gather_cfgs.put(key, .{config});
        break :blk .{config};
    };

    var tile_union: ?QsaTileUnionResult = if (use_tiled) try qsaTileUnion(s, blocks, ks[2], ratio) else null;
    defer if (tile_union) |*tu| tu.deinit();

    const t_in = triples orelse DenseKVView.QuantTriples{};
    const dense_in = [_]mlx.mlx_array{ q, k, v, scl, blocks };
    const packed_in = [_]mlx.mlx_array{ q, k, v, scl, blocks, t_in.k_scales, t_in.k_biases, t_in.v_scales, t_in.v_biases };
    const tiled_dense_in = if (tile_union) |tu|
        [_]mlx.mlx_array{ q, k, v, scl, tu.unique_blocks, tu.row_mask, tu.tile_counts }
    else
        [_]mlx.mlx_array{ .{}, .{}, .{}, .{}, .{}, .{}, .{} };
    const tiled_packed_in = if (tile_union) |tu|
        [_]mlx.mlx_array{ q, k, v, scl, tu.unique_blocks, tu.row_mask, tu.tile_counts, t_in.k_scales, t_in.k_biases, t_in.v_scales, t_in.v_biases }
    else
        [_]mlx.mlx_array{ .{}, .{}, .{}, .{}, .{}, .{}, .{}, .{}, .{}, .{}, .{} };
    const inputs: []const mlx.mlx_array = if (use_tiled)
        (if (is_packed) &tiled_packed_in else &tiled_dense_in)
    else
        (if (is_packed) &packed_in else &dense_in);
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
        const packed_bit: u5 = if (use_nax) 1 else if (use_tiled) 2 else 0;
        if (qsa_gather_packed_engaged_bits.take(packed_bit)) {
            const kname = if (use_nax) "sushi_qsa_nax_packed" else if (use_tiled) "sushi_attn_qsa256_tiled_packed" else "sushi_attn_qsa256_packed";
            log.info("[qsa-gather] engaged: {s} S={d} kv={d} blocks={d} kv{d}/gs{d}\n", .{ kname, qs[2], ks[2], bs[2], view.bits, view.group_size });
        }
        return out;
    }
    const engaged_bit: u5 = qsaEngagedBit(.prefill_gather, qs[2]) + @as(u5, if (use_nax) 16 else 0);
    if (qwen4_qsa_state.shared().qsa_engaged_bits.take(engaged_bit)) {
        const tgmem: usize = if (use_nax)
            qsaNaxTgBytes(paired)
        else if (use_tiled)
            @as(usize, @intCast(bk)) * (256 + 8) * 2 + @as(usize, @intCast(bk)) * 5
        else
            @as(usize, @intCast(bk + 8)) * 256 * 2;
        if (use_nax) {
            qsa_gather_engaged_nax += 1;
            log.info("[qsa-gather] engaged: sushi_qsa_nax_precise{s} S={d} kv={d} blocks={d} bk={d} tgmem={d}\n", .{ if (paired) " (paired)" else "", qs[2], ks[2], bs[2], bk, tgmem });
        } else {
            qsa_gather_engaged_stock += 1;
            const kname = if (use_tiled) "sushi_attn_qsa256_tiled" else "sushi_attn_qsa256";
            log.info("[qsa-gather] engaged: {s} S={d} kv={d} blocks={d} bk={d} tgmem={d}\n", .{ kname, qs[2], ks[2], bs[2], bk, tgmem });
        }
    }
    return out;
}

// ── SSD KV-Offload 16 KiB Multi-Block Slab Append & Gather Kernels ───────────────────────────────

pub const QSA_SLAB_HEADER = arch_msl.qgat.QSA_SLAB_HEADER;

/// In-place scatter of `[1, Hk, T, D]` BF16 K/V rows into 16 KiB multi-block slabs.
/// `meta`: `[0]=pos0, [1]=first_blk, [2]=page_bytes, [3]=blk_bytes, [4]=off_kq, [5]=n_slabs, [6]=ratio, [7]=off_vq, [8]=T, [9]=D, [10]=Hk`.
pub const SLAB_APPEND_BF16_SOURCE = arch_msl.qgat.SLAB_APPEND_BF16_SOURCE;

/// Fused paired K+V affine quantize-and-pack (`kv8`/`kv4`, `GS=64`) from strided BF16 `[1, Hk, T, D]`
/// (last stride == 1) directly into 16 KiB multi-block slabs in 1 GPU dispatch (bit-identical to
/// `kv_quant.quantizeAffine` + `SLAB_APPEND_Q_SOURCE`, eliminating 4 dispatches & 6 temp buffers/layer).
/// `meta`: `[0]=pos0, [1]=first_blk, [2]=page_bytes, [3]=blk_bytes, [4..9]=off_kq..off_vb, [10]=n_slabs, [11]=ratio, [12]=T, [13]=Hk, [14]=D, [15]=BITS`.
pub const SLAB_APPEND_QFUSED_SOURCE = arch_msl.qgat.SLAB_APPEND_QFUSED_SOURCE;

/// In-place scatter of affine-quantized (`kv8`/`kv6`/`kv4` g64) `[1, Hk, T, W]` U32 + `[1, Hk, T, G]` BF16
/// K/V planes into 16 KiB multi-block slabs.
/// `meta`: `[0]=pos0, [1]=first_blk, [2]=page_bytes, [3]=blk_bytes, [4..9]=off_kq..off_vb, [10]=n_slabs, [11]=ratio, [12]=T, [13]=Hk, [14]=W, [15]=G`.
pub const SLAB_APPEND_Q_SOURCE = arch_msl.qgat.SLAB_APPEND_Q_SOURCE;

/// Zero-Event GPU-Direct logical-block -> bit-packed `(slab_id << 4) | sub_blk` remapper using
/// a flat per-(slot, layer) `page_lut` in `MTLStorageModeShared` (same Metal CB, zero Split-CBs,
/// zero `MTLSharedEvent`s, bit-identical to `Runtime.resolveOneReq` for both `.rows` and `.tiled`).
/// `meta`: `[0]=rows, [1]=cols, [2]=kL, [3]=ratio, [4]=bps, [5]=lut_stride, [6]=is_tiled`.
pub const SLAB_LUT_REMAP_SOURCE = arch_msl.qgat.SLAB_LUT_REMAP_SOURCE;

var slab_append_bf16_kernel: ?api.Kernel = null;
var slab_append_q_kernel: ?api.Kernel = null;
var slab_append_qfused_kernel: ?api.Kernel = null;
var slab_lut_remap_kernel: ?api.Kernel = null;
var attn_qsa256_slab_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var attn_qsa256_tiled_slab_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var qsa_nax_slab_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var qsa_gather_slab_cfgs = QsaCfgCache(QsaGatherCfgKey, 1){};

fn getSlabAppendBf16Kernel() !api.Kernel {
    if (slab_append_bf16_kernel) |k| return k;
    const k = try api.createKernel(
        "sushi_qwen4_slab_append_bf16",
        &.{ "k", "v", "tail_phys", "meta" },
        &.{"slab"},
        SLAB_APPEND_BF16_SOURCE,
        "",
        false,
        false,
    );
    slab_append_bf16_kernel = k;
    return k;
}

fn getSlabAppendQKernel() !api.Kernel {
    if (slab_append_q_kernel) |k| return k;
    const k = try api.createKernel(
        "sushi_qwen4_slab_append_q",
        &.{ "kq", "ks", "kb", "vq", "vs", "vb", "tail_phys", "meta" },
        &.{"slab"},
        SLAB_APPEND_Q_SOURCE,
        "",
        false,
        false,
    );
    slab_append_q_kernel = k;
    return k;
}

fn getSlabAppendQFusedKernel() !api.Kernel {
    if (slab_append_qfused_kernel) |k| return k;
    const k = try api.createKernel(
        "sushi_qwen4_slab_append_qfused",
        &.{ "k", "v", "tail_phys", "meta" },
        &.{"slab"},
        SLAB_APPEND_QFUSED_SOURCE,
        "",
        false,
        false,
    );
    slab_append_qfused_kernel = k;
    return k;
}

fn getSlabLutRemapKernel() !api.Kernel {
    if (slab_lut_remap_kernel) |k| return k;
    const k = try api.createKernel(
        "sushi_qwen4_slab_lut_remap",
        &.{ "blocks", "page_lut", "meta" },
        &.{ "phys_out", "tail_out" },
        SLAB_LUT_REMAP_SOURCE,
        "",
        false,
        false,
    );
    slab_lut_remap_kernel = k;
    return k;
}

pub const LutRemapResult = struct {
    phys: mlx.mlx_array,
    tail: mlx.mlx_array,

    pub fn deinit(self: *LutRemapResult) void {
        api.free(self.phys);
        api.free(self.tail);
        self.phys = api.none;
        self.tail = api.none;
    }
};

/// GPU-Direct logical-block -> bit-packed `(slab_id << 4) | sub_blk` remapper via `page_lut`.
/// Runs inside the exact same Metal CB with zero Split-CBs and zero `MTLSharedEvent`s.
pub fn remapSlabLut(
    _: mlx.mlx_stream,
    blocks: mlx.mlx_array,
    page_lut: mlx.mlx_array,
    logical_kL: i32,
    ratio: c_int,
    bps: u32,
    lut_stride: u32,
    is_tiled: bool,
) !LutRemapResult {
    const bsh = mlx.getShape(blocks);
    if (bsh.len != 3 or bsh[0] != 1 or bsh[1] <= 0 or bsh[2] <= 0 or ratio <= 0 or bps == 0) {
        return error.ShapeMismatch;
    }
    const rows: c_int = bsh[1];
    const cols: c_int = bsh[2];
    const mv = [_]i32{
        @intCast(rows),
        @intCast(cols),
        logical_kL,
        @intCast(ratio),
        @intCast(bps),
        @intCast(lut_stride),
        if (is_tiled) 1 else 0,
    };
    const meta = try api.newData(&mv, &.{7}, .int32);
    defer api.free(meta);

    const cfg = try api.newKernelConfig();
    defer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ 1, rows, cols }, .int32);
    try cfg.addOutput(&.{rows}, .int32);
    const tg_x: c_int = @min(@max(@divTrunc(cols + 31, 32) * 32, 32), 256);
    cfg.grid = .{ @divTrunc(cols + tg_x - 1, tg_x) * tg_x, rows, 1 };
    cfg.group = .{ tg_x, 1, 1 };
    const outs = try api.launch2(try getSlabLutRemapKernel(), &.{ blocks, page_lut, meta }, cfg);
    return .{ .phys = outs[0], .tail = outs[1] };
}

fn getAttnQsa256SlabKernel(is_packed: bool) !mlx.mlx_fast_metal_kernel {
    const slot = &attn_qsa256_slab_kernels[@intFromBool(is_packed)];
    if (slot.*) |k| return k;
    const names = [_][*:0]const u8{ "q", "slab", "scl", "blocks", "tail_phys", "meta" };
    const outputs = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const name: [*:0]const u8 = if (is_packed) "sushi_attn_qsa256_packed_slab" else "sushi_attn_qsa256_slab";
    const header: [*:0]const u8 = if (is_packed)
        QSA_SLAB_HEADER ++ QSA_PACKED_HEADER ++ ATTN_QSA256_KERNEL_HEADER
    else
        QSA_SLAB_HEADER ++ ATTN_QSA256_KERNEL_HEADER;
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, ATTN_QSA256_KERNEL_SOURCE, header, false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = kernel;
    return kernel;
}

fn getAttnQsa256TiledSlabKernel(is_packed: bool) !mlx.mlx_fast_metal_kernel {
    const slot = &attn_qsa256_tiled_slab_kernels[@intFromBool(is_packed)];
    if (slot.*) |k| return k;
    const names = [_][*:0]const u8{ "q", "slab", "scl", "unique_blocks", "phys_blocks", "row_mask", "tile_counts", "meta" };
    const outputs = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const name: [*:0]const u8 = if (is_packed) "sushi_attn_qsa256_tiled_packed_slab" else "sushi_attn_qsa256_tiled_slab";
    const header: [*:0]const u8 = if (is_packed)
        QSA_SLAB_HEADER ++ QSA_PACKED_HEADER ++ ATTN_QSA256_KERNEL_HEADER
    else
        QSA_SLAB_HEADER ++ ATTN_QSA256_KERNEL_HEADER;
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, ATTN_QSA256_TILED_KERNEL_SOURCE, header, false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = kernel;
    return kernel;
}

fn getQsaNaxSlabKernel(is_packed: bool) !mlx.mlx_fast_metal_kernel {
    if (!verifyQmmNaxAvailable()) return error.NaxUnavailable;
    const slot = &qsa_nax_slab_kernels[@intFromBool(is_packed)];
    if (slot.*) |k| return k;
    const names = [_][*:0]const u8{ "q", "slab", "scl", "blocks", "tail_phys", "meta" };
    const outputs = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const name: [*:0]const u8 = if (is_packed) "sushi_qsa_nax_packed_slab" else "sushi_qsa_nax_slab";
    const header: [*:0]const u8 = if (is_packed)
        QSA_SLAB_HEADER ++ QSA_PACKED_HEADER ++ @embedFile("../kernels/qsa_nax_header.metal")
    else
        QSA_SLAB_HEADER ++ @embedFile("../kernels/qsa_nax_header.metal");
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, @embedFile("../kernels/qsa_nax.metal"), header, false, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = kernel;
    return kernel;
}

/// Appends `[1, Hk, T, D]` BF16 `k_in`/`v_in` into `slab` (`uint8` flat pool) at absolute token
/// positions `[pos0, pos0 + T)` via `tail_phys[blk_id - first_blk]`. `slab_meta` is `SlabLayout.metaHeader`
/// (`[1]=n_slabs, [2]=page_bytes, [3]=blk_bytes, [4..9]=k_q..v_b, [10]=hkv`). Quantized layouts run
/// `kv_quant.quantizeAffine` so slab bytes are bit-identical to `KVCache`.
pub fn appendKvSlab(
    s: mlx.mlx_stream,
    slab_meta: [11]i32,
    bits: u8,
    ratio: c_int,
    slab: mlx.mlx_array,
    tail_phys: mlx.mlx_array,
    k_in: mlx.mlx_array,
    v_in: mlx.mlx_array,
    pos0: c_int,
    first_blk: c_int,
) !void {
    const sh = mlx.getShape(k_in);
    if (sh.len != 4 or sh[0] != 1 or sh[2] <= 0) return error.ShapeMismatch;
    const hkv = sh[1];
    const t = sh[2];
    const d = sh[3];
    if (hkv != slab_meta[10] or ratio <= 0) return error.ShapeMismatch;
    const kst = mlx.mlx_array_strides(k_in);
    const vst = mlx.mlx_array_strides(v_in);
    const k_direct = kst[3] == 1 and mlx.mlx_array_dtype(k_in) == .bfloat16;
    const v_direct = vst[3] == 1 and mlx.mlx_array_dtype(v_in) == .bfloat16;
    const kc = if (k_direct) k_in else try api.contiguous(k_in);
    defer if (!k_direct) api.free(kc);
    const vc = if (v_direct) v_in else try api.contiguous(v_in);
    defer if (!v_direct) api.free(vc);

    const cfg = try api.newKernelConfig();
    defer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{1}, .uint8);

    if (bits >= 16) {
        const mv = [_]i32{
            pos0,
            first_blk,
            slab_meta[2],
            slab_meta[3],
            slab_meta[4],
            slab_meta[1],
            ratio,
            slab_meta[7],
            t,
            d,
            hkv,
        };
        const meta = try api.newData(&mv, &.{11}, .int32);
        defer api.free(meta);
        const tg_x: c_int = @min(d, 256);
        cfg.grid = .{ @divTrunc(d + tg_x - 1, tg_x) * tg_x, t, hkv };
        cfg.group = .{ tg_x, 1, 1 };
        try api.launchInPlace(try getSlabAppendBf16Kernel(), &.{ kc, vc, tail_phys, meta }, cfg, &.{slab});
        return;
    }

    const gs: u32 = 64;
    if ((bits == 8 or bits == 4) and @rem(d, @as(c_int, @intCast(gs))) == 0 and
        mlx.mlx_array_dtype(kc) == .bfloat16 and mlx.mlx_array_dtype(vc) == .bfloat16)
    {
        const n_groups: c_int = @divExact(d, @as(c_int, @intCast(gs)));
        const mv = [_]i32{
            pos0,
            first_blk,
            slab_meta[2],
            slab_meta[3],
            slab_meta[4],
            slab_meta[5],
            slab_meta[6],
            slab_meta[7],
            slab_meta[8],
            slab_meta[9],
            slab_meta[1],
            ratio,
            t,
            hkv,
            d,
            @intCast(bits),
        };
        const meta = try api.newData(&mv, &.{16}, .int32);
        defer api.free(meta);
        const total_threads: c_int = 2 * n_groups * 32;
        const tg_x: c_int = @min(total_threads, 256);
        cfg.grid = .{ @divTrunc(total_threads + tg_x - 1, tg_x) * tg_x, t, hkv };
        cfg.group = .{ tg_x, 1, 1 };
        try api.launchInPlace(try getSlabAppendQFusedKernel(), &.{ kc, vc, tail_phys, meta }, cfg, &.{slab});
        return;
    }

    const kc_q = if (!k_direct) kc else try api.contiguous(k_in);
    defer if (k_direct) api.free(kc_q);
    const vc_q = if (!v_direct) vc else try api.contiguous(v_in);
    defer if (v_direct) api.free(vc_q);
    var kq = try kv_quant.quantizeAffine(s, kc_q, gs, bits);
    defer kq.deinit();
    var vq = try kv_quant.quantizeAffine(s, vc_q, gs, bits);
    defer vq.deinit();
    const w: c_int = @divExact(d * @as(c_int, bits), 32);
    const g: c_int = @divExact(d, @as(c_int, @intCast(gs)));
    const mv = [_]i32{
        pos0,
        first_blk,
        slab_meta[2],
        slab_meta[3],
        slab_meta[4],
        slab_meta[5],
        slab_meta[6],
        slab_meta[7],
        slab_meta[8],
        slab_meta[9],
        slab_meta[1],
        ratio,
        t,
        hkv,
        w,
        g,
    };
    const meta = try api.newData(&mv, &.{16}, .int32);
    defer api.free(meta);
    const tg_x: c_int = @min(w, 64);
    cfg.grid = .{ @divTrunc(w + tg_x - 1, tg_x) * tg_x, t, hkv };
    cfg.group = .{ tg_x, 1, 1 };
    try api.launchInPlace(
        try getSlabAppendQKernel(),
        &.{ kq.q, kq.scales, kq.biases, vq.q, vq.scales, vq.biases, tail_phys, meta },
        cfg,
        &.{slab},
    );
}

/// Whether `gatherQsa256TiledSlab` should be selected for `(q_len, h_q, h_kv, ratio)` when NAX does not serve.
pub fn slabGatherPrefersTiled(s: mlx.mlx_stream, q: mlx.mlx_array, h_kv: c_int, ratio: c_int) !bool {
    const qs = mlx.getShape(q);
    if (qs.len != 4 or qs[0] != 1 or h_kv <= 0 or @rem(qs[1], h_kv) != 0) return false;
    const gqa = @divTrunc(qs[1], h_kv);
    try qsaNaxArm(s);
    const qst = mlx.mlx_array_strides(q);
    const q_nax_aligned = qst[1] % 8 == 0 and qst[2] % 8 == 0 and attn256Base16Aligned(q);
    const use_nax = q_nax_aligned and ratio == 4 and qsaNaxEnabled() and
        qsaNaxEligible(.bfloat16, .bfloat16, .bfloat16, qs[3], gqa, qs[2]);
    if (use_nax) return false;
    return qsaTiledGatherEnabled() and qs[2] >= 4 and gqa >= 1 and gqa <= 16 and @rem(QSA_GATHER_BK, ratio) == 0;
}

/// Slab-backed per-row QSA gather (`sushi_qsa_nax[_packed]_slab` on M5 NAX, else `sushi_attn_qsa256[_packed]_slab`).
pub fn gatherQsa256Slab(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    slab: mlx.mlx_array,
    scale: f32,
    phys_blocks: mlx.mlx_array,
    tail_phys: mlx.mlx_array,
    meta: [11]i32,
    bits: u8,
    ratio: c_int,
) !?mlx.mlx_array {
    if (!qsaGatherEnabled() or !mlx.streamIsGpu(s)) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_dtype(q) != .bfloat16) return null;
    if (phys_blocks.ctx == null or mlx.mlx_array_ndim(phys_blocks) != 3 or mlx.mlx_array_dtype(phys_blocks) != .int32) return null;
    const qs = mlx.getShape(q);
    const bs = mlx.getShape(phys_blocks);
    const h_kv: c_int = meta[10];
    if (qs[0] != 1 or qs[3] != 256 or h_kv <= 0 or @rem(qs[1], h_kv) != 0) return null;
    if (bs[0] != qs[0] or bs[1] != qs[2] or bs[2] <= 0 or ratio <= 0) return null;
    const gqa = @divTrunc(qs[1], h_kv);
    if (gqa > 64) return null;
    const qst = mlx.mlx_array_strides(q);
    const bst = mlx.mlx_array_strides(phys_blocks);
    if (qst[3] != 1 or bst[2] != 1) return null;
    if (!qsaBase4Aligned(q) or qst[1] % 2 != 0 or qst[2] % 2 != 0) return null;

    const is_packed = bits < 16;
    try qsaNaxArm(s);
    const q_nax_aligned = qst[1] % 8 == 0 and qst[2] % 8 == 0 and attn256Base16Aligned(q);
    var use_nax = q_nax_aligned and ratio == 4 and qsaNaxEnabled() and
        qsaNaxEligible(.bfloat16, .bfloat16, .bfloat16, qs[3], gqa, qs[2]);
    const kernel = blk: {
        if (use_nax) {
            break :blk getQsaNaxSlabKernel(is_packed) catch {
                use_nax = false;
                break :blk getAttnQsa256SlabKernel(is_packed) catch return null;
            };
        }
        break :blk getAttnQsa256SlabKernel(is_packed) catch return null;
    };

    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const host = mlx.engine.enter(s);
    defer host.end();
    const scl = try mlx.newData(&scl_data, &one, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const meta_shape = [_]c_int{11};
    const meta_arr = try mlx.newData(&meta, &meta_shape, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    const nsg: c_int = if (use_nax) 2 else @divTrunc(gqa + 7, 8);
    const bk: c_int = QSA_GATHER_BK;
    const key = QsaGatherCfgKey{
        .q_shape = ShapeKey.from(qs),
        .h_kv = h_kv,
        .nsg = nsg,
        .bk = bk,
        .ratio = ratio,
        .nax = use_nax,
        .tiled = false,
        .dtype = .bfloat16,
        .packed_bits = if (is_packed) bits else 0,
        .packed_gs = if (is_packed) 64 else 0,
    };
    const cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_gather_slab_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, qs[2] * 32, h_kv * nsg, qs[0]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
        if (is_packed) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BITS", @intCast(bits)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", 64));
        }
        qsa_gather_slab_cfgs.put(key, .{config});
        break :blk .{config};
    };

    const inputs = [_]mlx.mlx_array{ q, slab, scl, phys_blocks, tail_phys, meta_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    return out;
}

/// Slab-backed 4q tiled QSA prefill gather (`sushi_attn_qsa256_tiled[_packed]_slab`):
/// takes BOTH logical `tile_union.unique_blocks` (for exact causal checks & `pos < kL`) AND
/// CPU-resolved bit-packed `phys_blocks` (for slab reads).
pub fn gatherQsa256TiledSlab(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    slab: mlx.mlx_array,
    scale: f32,
    tile_union: *const QsaTileUnionResult,
    phys_blocks: mlx.mlx_array,
    meta: [11]i32,
    bits: u8,
    ratio: c_int,
) !?mlx.mlx_array {
    if (!qsaGatherEnabled() or !qsaTiledGatherEnabled() or !mlx.streamIsGpu(s)) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_dtype(q) != .bfloat16) return null;
    const qs = mlx.getShape(q);
    const h_kv: c_int = meta[10];
    if (qs[0] != 1 or qs[3] != 256 or h_kv <= 0 or @rem(qs[1], h_kv) != 0) return null;
    const gqa = @divTrunc(qs[1], h_kv);
    if (gqa < 1 or gqa > 16 or ratio <= 0 or @rem(QSA_GATHER_BK, ratio) != 0) return null;
    const qst = mlx.mlx_array_strides(q);
    if (qst[3] != 1 or !qsaBase4Aligned(q) or qst[1] % 2 != 0 or qst[2] % 2 != 0) return null;

    const is_packed = bits < 16;
    const kernel = getAttnQsa256TiledSlabKernel(is_packed) catch return null;

    const one = [_]c_int{1};
    const scl_data = [_]f32{scale};
    const host = mlx.engine.enter(s);
    defer host.end();
    const scl = try mlx.newData(&scl_data, &one, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const meta_shape = [_]c_int{11};
    const meta_arr = try mlx.newData(&meta, &meta_shape, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    const nsg: c_int = @divTrunc(4 * gqa + 7, 8);
    const bk: c_int = QSA_GATHER_BK;
    const grid_x_tiles: c_int = @divTrunc(qs[2] + 3, 4);
    const key = QsaGatherCfgKey{
        .q_shape = ShapeKey.from(qs),
        .h_kv = h_kv,
        .nsg = nsg,
        .bk = bk,
        .ratio = ratio,
        .nax = false,
        .tiled = true,
        .dtype = .bfloat16,
        .packed_bits = if (is_packed) bits else 0,
        .packed_gs = if (is_packed) 64 else 0,
    };
    const cfgs: [1]mlx.mlx_fast_metal_kernel_config = qsa_gather_slab_cfgs.get(key) orelse blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const o_shape = [_]c_int{ qs[0], qs[1], qs[2], 256 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, grid_x_tiles * 32, h_kv * nsg, qs[0]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, nsg, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BK", bk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "RATIO", ratio));
        if (is_packed) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BITS", @intCast(bits)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", 64));
        }
        qsa_gather_slab_cfgs.put(key, .{config});
        break :blk .{config};
    };

    const inputs = [_]mlx.mlx_array{
        q,
        slab,
        scl,
        tile_union.unique_blocks,
        phys_blocks,
        tile_union.row_mask,
        tile_union.tile_counts,
        meta_arr,
    };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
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
        const block_array = try mlx.newData(blocks.ptr, &bshape, .int32);
        errdefer _ = mlx.mlx_array_free(block_array);
        return .{
            .blocks = block_array,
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
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = null;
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
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = null;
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
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = null;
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

test "qsaNaxPaired/qsaGatherGroups/qsaNaxTgBytes: a tile pairs two queries only at GQA 8 under the union cap" {
    try std.testing.expect(qsaNaxPaired(8, 512, false));
    try std.testing.expect(!qsaNaxPaired(8, 512, true));
    try std.testing.expect(!qsaNaxPaired(12, 512, false));
    try std.testing.expect(!qsaNaxPaired(16, 512, false));
    try std.testing.expect(!qsaNaxPaired(8, QSA_NAX_PAIR_UNI_CAP + 1, false));
    try std.testing.expectEqual(@as(c_int, 21), qsaGatherGroups(41, true));
    try std.testing.expectEqual(@as(c_int, 20), qsaGatherGroups(40, true));
    try std.testing.expectEqual(@as(c_int, 41), qsaGatherGroups(41, false));
    try std.testing.expectEqual(@as(usize, 2 * 2 * 8 * 32 * 4), qsaNaxTgBytes(false));
    try std.testing.expect(qsaNaxTgBytes(true) > qsaNaxTgBytes(false));
    try std.testing.expect(qsaNaxTgBytes(true) < 32 * 1024);
}

test "gatherQsa256 NAX: Qwen4's 16 heads pair two tokens a tile, odd counts and deep picks no worse than stock" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable() or !qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    qsa_nax_override = true;
    defer qsa_nax_override = saved_nax;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = null;
    var prng = std.Random.DefaultPrng.init(0x9a1e);
    const rnd = prng.random();
    // An odd query count (its last tile holds one query), a 16-row chunk, and 8k keys.
    for ([_][2]c_int{ .{ 41, 101 }, .{ 16, 2153 }, .{ 17, 8192 } }) |dims| {
        const qL = dims[0];
        const kL = dims[1];
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 16, qL, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
        defer _ = mlx.mlx_array_free(v);
        var fx = try QsaBlockFixture.build(rnd, qL, kL, 512, 4);
        defer fx.deinit();
        try qsaNaxAssertNoWorseThanStock(s, q, k, v, 1.0 / 16.0, fx.blocks, 4, 4.9e-4);
        try std.testing.expect(qsa_gather_used_pair);
    }
}

test "gatherQsa256 NAX: top-512 selection and partial causal tail vs f32 gather-softmax" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable() or !qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    qsa_nax_override = true;
    defer qsa_nax_override = saved_nax;
    if (!qsaNaxEnabled()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = null;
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
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = null;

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

    {
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();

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
            errdefer std.debug.print("[cooler] kb={d} kL={d}: max_stock={e} max_nax={e}\n", .{ c.kb, c.kL, max_stock, max_nax });
            try std.testing.expect(max_nax <= @max(max_stock, QSA_NAX_PROBE_FLOOR));
        }
    }
}

test "gatherQsa256 NAX: probe failure latches stock gather bit-identical to the stock arm" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = null;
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
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = null;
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

test "gatherQsa256 NAX: sym_i8 gs=16 probe runs independently and latches on mismatch" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    const saved_fail = qsa_nax_probe_fail_override;
    const saved_flip_sym = qsa_nax_probe_flip_sym_i8;
    defer {
        qsa_nax_override = saved_nax;
        qsa_nax_probe_fail_override = saved_fail;
        qsa_nax_probe_flip_sym_i8 = saved_flip_sym;
        qsaNaxProbeReset();
    }
    qsa_nax_probe_fail_override = false;
    qsa_nax_override = true;
    // Corrupting sym_i8 gs=16 latches sym_i8 NAX off without falsely failing the affine/BF16 probe.
    qsa_nax_probe_flip_sym_i8 = true;
    qsaNaxProbeReset();
    try qsaNaxArm(mlx.gpuStream());
    try std.testing.expect(qsaNaxSymI8ProbeFailed());
    try std.testing.expect(!qsaNaxSymI8Enabled());
    try std.testing.expect(!qsaNaxProbeFailed());
    // Uncorrupted sym_i8 gs=16 probe passes cleanly.
    qsa_nax_probe_flip_sym_i8 = false;
    qsaNaxProbeReset();
    try qsaNaxArm(mlx.gpuStream());
    try std.testing.expect(!qsaNaxSymI8ProbeFailed());
    try std.testing.expect(qsaNaxSymI8Enabled());
}

test "gatherQsa256SymI8 arms and probes after reset, latching off on mismatch with clean fallback" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    const saved_nax = qsa_nax_override;
    const saved_fail = qsa_nax_probe_fail_override;
    const saved_flip_sym = qsa_nax_probe_flip_sym_i8;
    const saved_gather = qsaGatherOverridePtr().*;
    defer {
        qsa_nax_override = saved_nax;
        qsa_nax_probe_fail_override = saved_fail;
        qsa_nax_probe_flip_sym_i8 = saved_flip_sym;
        qsaGatherOverridePtr().* = saved_gather;
        qsaNaxProbeReset();
    }
    const s = mlx.gpuStream();
    qsa_nax_override = true;
    qsa_nax_probe_fail_override = false;
    qsa_nax_probe_flip_sym_i8 = true;
    qsaGatherOverridePtr().* = true;
    qsaNaxProbeReset();

    const q = qsaProbeLcgBf16(s, &[_]c_int{ 1, 16, 16, 256 }, 0x123456) orelse return error.OutOfMemory;
    defer _ = mlx.mlx_array_free(q);
    const k = qsaProbeLcgBf16(s, &[_]c_int{ 1, 2, 16, 256 }, 0x234567) orelse return error.OutOfMemory;
    defer _ = mlx.mlx_array_free(k);
    const v = qsaProbeLcgBf16(s, &[_]c_int{ 1, 2, 16, 256 }, 0x345678) orelse return error.OutOfMemory;
    defer _ = mlx.mlx_array_free(v);
    var qk = try kv_quant.quantizeSymI8(s, k, 16);
    defer qk.deinit();
    var qv = try kv_quant.quantizeSymI8(s, v, 16);
    defer qv.deinit();
    var blk: [16 * 4]i32 = undefined;
    for (0..16) |r| {
        const complete = (r + 1) / 4;
        for (0..4) |b| blk[r * 4 + b] = if (b < complete) @intCast(b) else std.math.maxInt(i32);
    }
    const blocks = try mlx.newData(&blk, &[_]c_int{ 1, 16, 4 }, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const view = DenseKVView{
        .storage = .{ .deferred_affine = .{ .triples = .{
            .k_q = qk.q,
            .k_scales = qk.scales,
            .v_q = qv.q,
            .v_scales = qv.scales,
        } } },
        .scheme = .sym_i8,
        .bits = 8,
        .group_size = 16,
    };
    const out = (try gatherQsa256SymI8(s, q, view, 1.0 / 16.0, blocks, 4)) orelse return error.TestUnexpectedNull;
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    try std.testing.expect(qsaNaxSymI8ProbeFailed());
    try std.testing.expect(!qsaNaxSymI8Enabled());
    try std.testing.expect(!qsa_gather_used_nax);
    try std.testing.expect(qsaProbeAllFinite(s, out));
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
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = null;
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

test "gatherQsa256: stock then NAX each fire one engaged line" {
    try mlx.requireGpu();
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    if (!qsaNaxOsOk()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = null;
    const saved_nax = qsa_nax_override;
    defer qsa_nax_override = saved_nax;
    qwen4_qsa_state.shared().qsa_engaged_bits.reset();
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
    const prev = qsaBatchedGatherOverridePtr().*;
    defer qsaBatchedGatherOverridePtr().* = prev;
    qsaBatchedGatherOverridePtr().* = true;
    try std.testing.expect(qsaBatchedGatherEnabled());
    qsaBatchedGatherOverridePtr().* = false;
    try std.testing.expect(!qsaBatchedGatherEnabled());
}

test "qsa packed FC: sushi_attn_qsa256_packed covers BITS {2,3,4,6,8}, GS {32,64,128}, NSG {1,2,8} bit-exact on sushi.metallib" {
    try mlx.requireGpu();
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

        const want = try runKernel(s, dense_k, q12, &.{ q12, kd, vd, scl, fx.blocks }, 2, 2, ratio, null, null);
        defer _ = mlx.mlx_array_free(want);
        const got = try runKernel(s, packed_k, q12, &.{ q12, kp.q, vp.q, scl, fx.blocks, kp.scales, kp.biases, vp.scales, vp.biases }, 2, 2, ratio, c.bits, c.gs);
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(got, want, s));

        if (nax_packed_k) |nk| {
            const got_nax = try runKernel(s, nk, q12, &.{ q12, kp.q, vp.q, scl, fx.blocks, kp.scales, kp.biases, vp.scales, vp.biases }, 2, 2, ratio, c.bits, c.gs);
            defer _ = mlx.mlx_array_free(got_nax);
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
        const want = try runKernel(s, dense_k, qn, &.{ qn, kd1, vd1, scl, fx.blocks }, 1, gn[1], ratio, null, null);
        defer _ = mlx.mlx_array_free(want);
        const got = try runKernel(s, packed_k, qn, &.{ qn, kp1.q, vp1.q, scl, fx.blocks, kp1.scales, kp1.biases, vp1.scales, vp1.biases }, 1, gn[1], ratio, 3, 64);
        defer _ = mlx.mlx_array_free(got);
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
    const saved_gather = qsaGatherOverridePtr().*;
    qsaGatherOverridePtr().* = true;
    defer qsaGatherOverridePtr().* = saved_gather;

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
        .storage = .{ .deferred_affine = .{
            .triples = .{
                .k_q = kp.q,
                .k_scales = kp.scales,
                .k_biases = kp.biases,
                .v_q = vp.q,
                .v_scales = vp.scales,
                .v_biases = vp.biases,
            },
            .dense = .{ .k = kd, .v = vd },
            .owns_dense = false,
        } },
        .scheme = .affine,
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

fn buildDisjointBlocksFixture(qL: c_int, kL: c_int, kb: c_int, ratio: c_int) !mlx.mlx_array {
    const ta = std.testing.allocator;
    const nq: usize = @intCast(qL);
    const nkb: usize = @intCast(kb);
    const blocks = try ta.alloc(i32, nq * nkb);
    defer ta.free(blocks);
    const q_off = kL - qL;
    for (0..nq) |r| {
        const p: c_int = q_off + @as(c_int, @intCast(r));
        const complete: c_int = @divTrunc(p + 1, ratio);
        const count: c_int = @min(complete, kb);
        const phase: c_int = @intCast(r % 4);
        var w: usize = 0;
        // Stride-4 disjoint classes across the 4 queries in a tile when complete >= 4 * kb.
        if (complete >= 4 * kb) {
            var k: c_int = 0;
            while (k < count) : (k += 1) {
                blocks[r * nkb + w] = k * 4 + phase;
                w += 1;
            }
        } else {
            // Leave block `complete - 1` unselected on odd rows to test partial-tail vs complete-block boundary.
            var b: c_int = 0;
            while (b < complete and w < @as(usize, @intCast(count))) : (b += 1) {
                if ((r % 2 == 1) and complete > count and b == complete - 1) continue;
                blocks[r * nkb + w] = b;
                w += 1;
            }
        }
        while (w < nkb) : (w += 1) blocks[r * nkb + w] = std.math.maxInt(i32);
    }
    const bshape = [_]c_int{ 1, qL, kb };
    return try mlx.newData(blocks.ptr, &bshape, .int32);
}

fn clearCfgCacheForTest(cache: anytype) void {
    for (&cache.entries) |*e| {
        for (&e.cfg) |*c| {
            if (c.*) |cc| _ = mlx.mlx_fast_metal_kernel_config_free(cc);
            c.* = null;
        }
        e.stamp = 0;
    }
}

test "qsaTileUnion: exact 4-way deduplicated merge, masks, and partial tails across edge shapes" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const ta = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x711E_0410);
    const rnd = prng.random();

    const Case = struct { qL: c_int, kL: c_int, kb: c_int, ratio: c_int, mode: enum { random, disjoint, all_zeros } };
    const cases = [_]Case{
        // Straddling partial causal tails and non-multiple-of-4 qL.
        .{ .qL = 17, .kL = 101, .kb = 8, .ratio = 4, .mode = .random },
        .{ .qL = 29, .kL = 213, .kb = 12, .ratio = 4, .mode = .disjoint },
        .{ .qL = 33, .kL = 33, .kb = 4, .ratio = 4, .mode = .random },
        // Duplicate-block warm shape (all-zero selection like warmPackedGather).
        .{ .qL = 41, .kL = 2089, .kb = 512, .ratio = 4, .mode = .all_zeros },
        // Production budgets: 2048 (kb=512) and 4096 (kb=1024), overlapping and disjoint.
        .{ .qL = 17, .kL = 2201, .kb = 512, .ratio = 4, .mode = .random },
        .{ .qL = 17, .kL = 8303, .kb = 512, .ratio = 4, .mode = .disjoint },
        .{ .qL = 13, .kL = 4251, .kb = 1024, .ratio = 4, .mode = .random },
    };

    clearCfgCacheForTest(&qsa_tile_union_cfgs);
    for (cases) |c| {
        var fx: ?QsaBlockFixture = if (c.mode == .random) try QsaBlockFixture.build(rnd, c.qL, c.kL, c.kb, c.ratio) else null;
        defer if (fx) |*f| f.deinit();
        const blk_arr: mlx.mlx_array = switch (c.mode) {
            .random => fx.?.blocks,
            .disjoint => try buildDisjointBlocksFixture(c.qL, c.kL, c.kb, c.ratio),
            .all_zeros => blk: {
                var z = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ 1, c.qL, c.kb }, 3, .int32, s));
                break :blk z;
            },
        };
        defer if (fx == null) {
            _ = mlx.mlx_array_free(blk_arr);
        };
        try mlx.check(mlx.mlx_array_eval(blk_arr));

        var tu = try qsaTileUnion(s, blk_arr, c.kL, c.ratio);
        defer tu.deinit();
        inline for (.{ tu.unique_blocks, tu.row_mask, tu.tile_counts }) |arr| try mlx.check(mlx.mlx_array_eval(arr));

        const bp = mlx.mlx_array_data_int32(blk_arr).?;
        const ubp = mlx.mlx_array_data_int32(tu.unique_blocks).?;
        const rmp = mlx.mlx_array_data_uint8(tu.row_mask).?;
        const tcp = mlx.mlx_array_data_int32(tu.tile_counts).?;

        const n_tiles: usize = @intCast(@divTrunc(c.qL + 3, 4));
        const u_max: usize = @intCast(tu.u_max);
        const nkb: usize = @intCast(c.kb);
        const nb_all: usize = @intCast(@divTrunc(c.kL + c.ratio - 1, c.ratio));
        const host_mask = try ta.alloc(u8, nb_all);
        defer ta.free(host_mask);

        for (0..n_tiles) |ti| {
            @memset(host_mask, 0);
            const q_base: c_int = @as(c_int, @intCast(ti)) * 4;
            const q_cnt: usize = @intCast(@min(4, c.qL - q_base));
            for (0..q_cnt) |i| {
                const q_idx: usize = @intCast(q_base + @as(c_int, @intCast(i)));
                const p: c_int = (c.kL - c.qL) + @as(c_int, @intCast(q_idx));
                const complete: c_int = @divTrunc(p + 1, c.ratio);
                const nsel: usize = @intCast(@min(c.kb, complete));
                const ntail: c_int = (p + 1) - complete * c.ratio;
                const bit: u8 = @as(u8, 1) << @intCast(i);
                for (0..nsel) |k| {
                    const b: usize = @intCast(bp[q_idx * nkb + k]);
                    host_mask[b] |= bit;
                }
                if (ntail > 0) host_mask[@intCast(complete)] |= bit;
            }
            var want_cnt: usize = 0;
            for (host_mask) |m| if (m != 0) {
                want_cnt += 1;
            };
            try std.testing.expectEqual(@as(i32, @intCast(want_cnt)), tcp[ti]);
            var u: usize = 0;
            for (host_mask, 0..) |m, b| {
                if (m == 0) continue;
                try std.testing.expectEqual(@as(i32, @intCast(b)), ubp[ti * u_max + u]);
                try std.testing.expectEqual(m, rmp[ti * u_max + u]);
                u += 1;
            }
        }
    }
}

test "gatherQsa256 tiled 4q: dense and packed KV parity across gqa 4/8/12/16, budgets 2048/4096, disjoint blocks, and Cooler 0 late pipelines" {
    try mlx.requireGpu();
    const saved_nax = qsa_nax_override;
    const saved_tiled = qsaTiledGatherOverridePtr().*;
    const saved_gather = qsaGatherOverridePtr().*;
    defer {
        qsa_nax_override = saved_nax;
        qsaTiledGatherOverridePtr().* = saved_tiled;
        qsaGatherOverridePtr().* = saved_gather;
    }
    qsaGatherOverridePtr().* = true;
    qsa_nax_override = false;

    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var prng = std.Random.DefaultPrng.init(0x49A_711E);
    const rnd = prng.random();
    const scale: f32 = 1.0 / 16.0;
    const ratio: c_int = 4;

    // 1. Dense BF16 parity across gqa = 4 (NSG=2), 8 (qwen4_moe, NSG=4), 12 (qwen4_exp, NSG=6), 16 (NSG=8),
    // non-multiple-of-4 qL (17, 29, 33), chunked prefill kL > qL with partial causal tails, and disjoint blocks.
    const max_kL: c_int = 4251;
    const k_pool = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, max_kL, 256 }, s);
    defer _ = mlx.mlx_array_free(k_pool);
    const v_pool = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, max_kL, 256 }, s);
    defer _ = mlx.mlx_array_free(v_pool);
    try mlx.check(mlx.mlx_array_eval(k_pool));
    try mlx.check(mlx.mlx_array_eval(v_pool));

    const DenseCase = struct { gqa: c_int, qL: c_int, kL: c_int, kb: c_int, disjoint: bool };
    const dense_cases = [_]DenseCase{
        .{ .gqa = 4, .qL = 17, .kL = 101, .kb = 8, .disjoint = false },
        .{ .gqa = 8, .qL = 29, .kL = 213, .kb = 12, .disjoint = true },
        .{ .gqa = 12, .qL = 33, .kL = 2201, .kb = 512, .disjoint = false },
        .{ .gqa = 12, .qL = 17, .kL = 4251, .kb = 1024, .disjoint = true },
        .{ .gqa = 16, .qL = 21, .kL = 155, .kb = 10, .disjoint = false },
    };

    clearCfgCacheForTest(&qsa_tile_union_cfgs);
    clearCfgCacheForTest(&qsa_gather_cfgs);
    for (dense_cases) |c| {
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 2 * c.gqa, c.qL, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try sliceAttentionSeq(s, k_pool, 0, c.kL);
        defer _ = mlx.mlx_array_free(k);
        const v = try sliceAttentionSeq(s, v_pool, 0, c.kL);
        defer _ = mlx.mlx_array_free(v);
        var fx: ?QsaBlockFixture = if (!c.disjoint) try QsaBlockFixture.build(rnd, c.qL, c.kL, c.kb, ratio) else null;
        defer if (fx) |*f| f.deinit();
        const blk_arr: mlx.mlx_array = if (fx) |f| f.blocks else try buildDisjointBlocksFixture(c.qL, c.kL, c.kb, ratio);
        defer if (fx == null) {
            _ = mlx.mlx_array_free(blk_arr);
        };
        inline for (.{ q, k, v, blk_arr }) |arr| try mlx.check(mlx.mlx_array_eval(arr));

        qsaTiledGatherOverridePtr().* = false;
        const untiled = (try gatherQsa256(s, q, k, v, scale, blk_arr, ratio)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(untiled);
        try std.testing.expect(!qsa_gather_used_tiled);

        qsaTiledGatherOverridePtr().* = true;
        const tiled = (try gatherQsa256(s, q, k, v, scale, blk_arr, ratio)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(tiled);
        try std.testing.expect(qsa_gather_used_tiled);

        const diff_stock = try attn256MaxDiff(tiled, untiled, s);
        try std.testing.expect(qsaProbeAllFinite(s, tiled));
        // Online softmax block-tiling order differs only by tiny f32 rounding (< 2 bf16 ulps).
        errdefer std.debug.print("[tiled-dense] gqa={d} qL={d} kL={d} kb={d} disjoint={}: max_diff={e}\n", .{ c.gqa, c.qL, c.kL, c.kb, c.disjoint, diff_stock });
        try std.testing.expect(diff_stock <= 0.008);

        // Also check against F32 exact gather-softmax on smaller cases.
        if (c.kL <= 256) {
            const ref = try qsaGatherF32Reference(q, k, v, scale, blk_arr, ratio, s);
            defer _ = mlx.mlx_array_free(ref);
            const diff_ref = try attn256MaxDiff(tiled, ref, s);
            try std.testing.expect(diff_ref <= 0.005);
        }
    }

    // 2. Packed KV parity (KV8, KV4, KV2, KV3, KV6 across GS=32/64/128 and gqa=8/12):
    // packed tiled gather must be bit-identical (0.0 diff) to dense tiled gather on dequantized K/V!
    const pk_kL: c_int = 155;
    const pk_qL: c_int = 17;
    const k_sub = try sliceAttentionSeq(s, k_pool, 0, pk_kL);
    defer _ = mlx.mlx_array_free(k_sub);
    const v_sub = try sliceAttentionSeq(s, v_pool, 0, pk_kL);
    defer _ = mlx.mlx_array_free(v_sub);
    var pk_fx = try QsaBlockFixture.build(rnd, pk_qL, pk_kL, 12, ratio);
    defer pk_fx.deinit();
    try mlx.check(mlx.mlx_array_eval(pk_fx.blocks));

    const PackedCase = struct { gqa: c_int, bits: u8, gs: u32 };
    const packed_cases = [_]PackedCase{
        .{ .gqa = 8, .bits = 8, .gs = 64 },
        .{ .gqa = 12, .bits = 8, .gs = 64 },
        .{ .gqa = 12, .bits = 4, .gs = 64 },
        .{ .gqa = 8, .bits = 6, .gs = 32 },
        .{ .gqa = 16, .bits = 4, .gs = 128 },
    };
    qsaTiledGatherOverridePtr().* = true;
    for (packed_cases) |pc| {
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 2 * pc.gqa, pk_qL, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        var kp = try kv_quant.quantizeAffine(s, k_sub, pc.gs, pc.bits);
        defer kp.deinit();
        var vp = try kv_quant.quantizeAffine(s, v_sub, pc.gs, pc.bits);
        defer vp.deinit();
        const kd = try kv_quant.dequantizeAffine(s, kp.q, kp.scales, kp.biases, pc.gs, pc.bits);
        defer _ = mlx.mlx_array_free(kd);
        const vd = try kv_quant.dequantizeAffine(s, vp.q, vp.scales, vp.biases, pc.gs, pc.bits);
        defer _ = mlx.mlx_array_free(vd);
        inline for (.{ q, kp.q, kp.scales, kp.biases, vp.q, vp.scales, vp.biases, kd, vd }) |arr|
            try mlx.check(mlx.mlx_array_eval(arr));

        const view: DenseKVView = .{
            .storage = .{ .deferred_affine = .{
                .triples = .{
                    .k_q = kp.q,
                    .k_scales = kp.scales,
                    .k_biases = kp.biases,
                    .v_q = vp.q,
                    .v_scales = vp.scales,
                    .v_biases = vp.biases,
                },
                .dense = .{ .k = kd, .v = vd },
                .owns_dense = false,
            } },
            .scheme = .affine,
            .bits = pc.bits,
            .group_size = pc.gs,
        };
        const want = (try gatherQsa256(s, q, kd, vd, scale, pk_fx.blocks, ratio)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(want);
        try std.testing.expect(qsa_gather_used_tiled);
        const got = (try gatherQsa256Packed(s, q, &view, scale, pk_fx.blocks, ratio)) orelse return error.PackedGatherDeclined;
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expect(qsa_gather_used_tiled);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want, s));
    }
    // Also exercise 2-bit and 3-bit metallib FC specializations directly through sushi_attn_qsa256_tiled_packed.
    {
        const q12 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, pk_qL, 256 }, s);
        defer _ = mlx.mlx_array_free(q12);
        const scl = try mlx.newData(&[_]f32{scale}, &[_]c_int{1}, .float32);
        defer _ = mlx.mlx_array_free(scl);
        try mlx.check(mlx.mlx_array_eval(q12));
        try mlx.check(mlx.mlx_array_eval(scl));
        var tu = try qsaTileUnion(s, pk_fx.blocks, pk_kL, ratio);
        defer tu.deinit();
        inline for (.{ tu.unique_blocks, tu.row_mask, tu.tile_counts }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
        const tiled_pk = try getAttnQsa256TiledKernel(true);
        const n_tiles: c_int = @divTrunc(pk_qL + 3, 4);
        for ([_]struct { bits: u8, gs: u32 }{ .{ .bits = 2, .gs = 32 }, .{ .bits = 3, .gs = 64 } }) |c| {
            var kp = try kv_quant.quantizeAffine(s, k_sub, c.gs, c.bits);
            defer kp.deinit();
            var vp = try kv_quant.quantizeAffine(s, v_sub, c.gs, c.bits);
            defer vp.deinit();
            const kd = try kv_quant.dequantizeAffine(s, kp.q, kp.scales, kp.biases, c.gs, c.bits);
            defer _ = mlx.mlx_array_free(kd);
            const vd = try kv_quant.dequantizeAffine(s, vp.q, vp.scales, vp.biases, c.gs, c.bits);
            defer _ = mlx.mlx_array_free(vd);
            inline for (.{ kp.q, kp.scales, kp.biases, vp.q, vp.scales, vp.biases, kd, vd }) |arr|
                try mlx.check(mlx.mlx_array_eval(arr));
            const want = (try gatherQsa256(s, q12, kd, vd, scale, pk_fx.blocks, ratio)) orelse return error.GatherDeclined;
            defer _ = mlx.mlx_array_free(want);

            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            const o_shape = [_]c_int{ 1, 24, pk_qL, 256 };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o_shape, 4, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_tiles * 32, 2 * 6, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 6, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", 6));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BK", QSA_GATHER_BK));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RATIO", ratio));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(c.bits)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(c.gs)));
            const ins = [_]mlx.mlx_array{ q12, kp.q, vp.q, scl, tu.unique_blocks, tu.row_mask, tu.tile_counts, kp.scales, kp.biases, vp.scales, vp.biases };
            const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, tiled_pk, iv, cfg, s));
            var got = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got);
            try mlx.check(mlx.mlx_vector_array_get(&got, ov, 0));
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want, s));
        }
    }

    // 3. Seal Cooler after warming gqa=12 dense + kv8 tiled and verify a new qL compiles 0 late pipelines.
    const q_late = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 23, 256 }, s);
    defer _ = mlx.mlx_array_free(q_late);
    var kp8 = try kv_quant.quantizeAffine(s, k_sub, 64, 8);
    defer kp8.deinit();
    var vp8 = try kv_quant.quantizeAffine(s, v_sub, 64, 8);
    defer vp8.deinit();
    var fx_late = try QsaBlockFixture.build(rnd, 23, pk_kL, 12, ratio);
    defer fx_late.deinit();
    inline for (.{ q_late, k_sub, v_sub, kp8.q, kp8.scales, kp8.biases, vp8.q, vp8.scales, vp8.biases, fx_late.blocks }) |arr|
        try mlx.check(mlx.mlx_array_eval(arr));
    const view8: DenseKVView = .{
        .storage = .{ .deferred_affine = .{
            .triples = .{
                .k_q = kp8.q,
                .k_scales = kp8.scales,
                .k_biases = kp8.biases,
                .v_q = vp8.q,
                .v_scales = vp8.scales,
                .v_biases = vp8.biases,
            },
            .dense = .{ .k = k_sub, .v = v_sub },
            .owns_dense = false,
        } },
        .scheme = .affine,
        .bits = 8,
        .group_size = 64,
    };
    mlx.engine.seal(true);
    defer mlx.engine.seal(false);
    const late_before = mlx.engine.latePipelines();
    const out_late_d = (try gatherQsa256(s, q_late, k_sub, v_sub, scale, fx_late.blocks, ratio)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(out_late_d);
    const out_late_p = (try gatherQsa256Packed(s, q_late, &view8, scale, fx_late.blocks, ratio)) orelse return error.PackedGatherDeclined;
    defer _ = mlx.mlx_array_free(out_late_p);
    try mlx.check(mlx.mlx_array_eval(out_late_d));
    try mlx.check(mlx.mlx_array_eval(out_late_p));
    try std.testing.expectEqual(late_before, mlx.engine.latePipelines());
}

test "gatherQsa256Packed declines strided blocks and non-unit q strides and gates packed NAX geometry" {
    try mlx.requireGpu();
    const saved_g = qsaGatherOverridePtr().*;
    const saved_nax = qsa_nax_override;
    qsaGatherOverridePtr().* = true;
    qsa_nax_override = true;
    defer {
        qsaGatherOverridePtr().* = saved_g;
        qsa_nax_override = saved_nax;
    }

    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x57B1_DE01);
    const rnd = prng.random();
    const qL: c_int = 16;
    const kL: c_int = 71;
    const kb: c_int = 10;
    const ratio: c_int = 4;
    const scale: f32 = 1.0 / 16.0;

    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, qL, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 256 }, s);
    defer _ = mlx.mlx_array_free(v);
    var kp = try kv_quant.quantizeAffine(s, k, 64, 8);
    defer kp.deinit();
    var vp = try kv_quant.quantizeAffine(s, v, 64, 8);
    defer vp.deinit();
    const kd = try kv_quant.dequantizeAffine(s, kp.q, kp.scales, kp.biases, 64, 8);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try kv_quant.dequantizeAffine(s, vp.q, vp.scales, vp.biases, 64, 8);
    defer _ = mlx.mlx_array_free(vd);
    var fx = try QsaBlockFixture.build(rnd, qL, kL, kb, ratio);
    defer fx.deinit();
    inline for (.{ q, k, v, kp.q, kp.scales, kp.biases, vp.q, vp.scales, vp.biases, kd, vd, fx.blocks }) |arr|
        try mlx.check(mlx.mlx_array_eval(arr));

    const view: DenseKVView = .{
        .storage = .{ .deferred_affine = .{
            .triples = .{
                .k_q = kp.q,
                .k_scales = kp.scales,
                .k_biases = kp.biases,
                .v_q = vp.q,
                .v_scales = vp.scales,
                .v_biases = vp.biases,
            },
            .dense = .{ .k = kd, .v = vd },
            .owns_dense = false,
        } },
        .scheme = .affine,
        .bits = 8,
        .group_size = 64,
    };

    // 1. Strided `blocks` (`bst[2] == 2`) must decline cleanly for both packed and dense gather.
    const bp = mlx.mlx_array_data_int32(fx.blocks).?;
    const a = std.testing.allocator;
    const nq: usize = @intCast(qL);
    const nkb: usize = @intCast(kb);
    const wide = try a.alloc(i32, nq * nkb * 2);
    defer a.free(wide);
    for (0..nq * nkb) |i| {
        wide[i * 2] = bp[i];
        wide[i * 2 + 1] = 0;
    }
    const wide_arr = try mlx.newData(wide.ptr, &[_]c_int{ 1, qL, kb * 2 }, .int32);
    defer _ = mlx.mlx_array_free(wide_arr);
    var blocks_strided = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blocks_strided);
    try mlx.check(mlx.mlx_slice(&blocks_strided, wide_arr, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, qL, kb * 2 }, 3, &[_]c_int{ 1, 1, 2 }, 3, s));
    try mlx.check(mlx.mlx_array_eval(blocks_strided));
    try std.testing.expectEqual(@as(usize, 2), mlx.mlx_array_strides(blocks_strided)[2]);

    try std.testing.expect((try gatherQsa256Packed(s, q, &view, scale, blocks_strided, ratio)) == null);
    try std.testing.expect((try gatherQsa256(s, q, kd, vd, scale, blocks_strided, ratio)) == null);

    // 2. Non-unit innermost `q` stride (`qst[3] == 2`) must also decline cleanly.
    const q_wide = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, qL, 512 }, s);
    defer _ = mlx.mlx_array_free(q_wide);
    try mlx.check(mlx.mlx_array_eval(q_wide));
    var q_strided = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_strided);
    try mlx.check(mlx.mlx_slice(&q_strided, q_wide, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 24, qL, 512 }, 4, &[_]c_int{ 1, 1, 1, 2 }, 4, s));
    try mlx.check(mlx.mlx_array_eval(q_strided));
    try std.testing.expectEqual(@as(usize, 2), mlx.mlx_array_strides(q_strided)[3]);
    try std.testing.expect((try gatherQsa256Packed(s, q_strided, &view, scale, fx.blocks, ratio)) == null);

    // 3. Unaligned `qst[2] % 8 != 0` on packed KV must decline NAX and still produce accurate fallback output.
    const q_pad = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, qL, 260 }, s);
    defer _ = mlx.mlx_array_free(q_pad);
    try mlx.check(mlx.mlx_array_eval(q_pad));
    var q_unaligned = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_unaligned);
    try mlx.check(mlx.mlx_slice(&q_unaligned, q_pad, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 24, qL, 256 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    try mlx.check(mlx.mlx_array_eval(q_unaligned));
    try std.testing.expect(mlx.mlx_array_strides(q_unaligned)[2] % 8 != 0);
    const ref_unaligned = try qsaGatherF32Reference(q_unaligned, kd, vd, scale, fx.blocks, ratio, s);
    defer _ = mlx.mlx_array_free(ref_unaligned);
    if (try gatherQsa256Packed(s, q_unaligned, &view, scale, fx.blocks, ratio)) |got| {
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expect(!qsa_gather_used_nax);
        try std.testing.expect(try attn256MaxDiff(got, ref_unaligned, s) < 0.01);
    }

    // 4. Dense K with non-unit stride (`kst[3] == 2`) or unaligned row stride (`kst[2] % 8 != 0`) must decline
    //    all dense `uint4` kernels cleanly instead of falling through to tiled/untiled kernels.
    {
        const k_wide = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 512 }, s);
        defer _ = mlx.mlx_array_free(k_wide);
        try mlx.check(mlx.mlx_array_eval(k_wide));
        var k_strided = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_strided);
        try mlx.check(mlx.mlx_slice(&k_strided, k_wide, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 2, kL, 512 }, 4, &[_]c_int{ 1, 1, 1, 2 }, 4, s));
        try mlx.check(mlx.mlx_array_eval(k_strided));
        try std.testing.expectEqual(@as(usize, 2), mlx.mlx_array_strides(k_strided)[3]);
        try std.testing.expect((try gatherQsa256(s, q, k_strided, vd, scale, fx.blocks, ratio)) == null);

        const k_pad = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kL, 260 }, s);
        defer _ = mlx.mlx_array_free(k_pad);
        try mlx.check(mlx.mlx_array_eval(k_pad));
        var k_unaligned = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_unaligned);
        try mlx.check(mlx.mlx_slice(&k_unaligned, k_pad, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 2, kL, 256 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_array_eval(k_unaligned));
        try std.testing.expect(mlx.mlx_array_strides(k_unaligned)[2] % 8 != 0);
        try std.testing.expect((try gatherQsa256(s, q, k_unaligned, vd, scale, fx.blocks, ratio)) == null);
    }

    // 5. Q with odd row stride (`qst[2] % 2 != 0`) or 2B-aligned base must decline all 4B `vec<T,2>` kernels;
    //    4B-aligned (non-16B-aligned) base must decline NAX and match reference via fallback.
    {
        const q_odd_pad = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, qL, 257 }, s);
        defer _ = mlx.mlx_array_free(q_odd_pad);
        try mlx.check(mlx.mlx_array_eval(q_odd_pad));
        var q_odd_stride = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_odd_stride);
        try mlx.check(mlx.mlx_slice(&q_odd_stride, q_odd_pad, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 24, qL, 256 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_array_eval(q_odd_stride));
        try std.testing.expect(mlx.mlx_array_strides(q_odd_stride)[2] % 2 != 0);
        try std.testing.expect((try gatherQsa256Packed(s, q_odd_stride, &view, scale, fx.blocks, ratio)) == null);
        try std.testing.expect((try gatherQsa256(s, q_odd_stride, kd, vd, scale, fx.blocks, ratio)) == null);

        const q_off_pad = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, qL, 264 }, s);
        defer _ = mlx.mlx_array_free(q_off_pad);
        try mlx.check(mlx.mlx_array_eval(q_off_pad));
        var q_2b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_2b);
        try mlx.check(mlx.mlx_slice(&q_2b, q_off_pad, &[_]c_int{ 0, 0, 0, 1 }, 4, &[_]c_int{ 1, 24, qL, 257 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_array_eval(q_2b));
        try std.testing.expect(!qsaBase4Aligned(q_2b));
        try std.testing.expect((try gatherQsa256Packed(s, q_2b, &view, scale, fx.blocks, ratio)) == null);
        try std.testing.expect((try gatherQsa256(s, q_2b, kd, vd, scale, fx.blocks, ratio)) == null);

        var q_4b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_4b);
        try mlx.check(mlx.mlx_slice(&q_4b, q_off_pad, &[_]c_int{ 0, 0, 0, 2 }, 4, &[_]c_int{ 1, 24, qL, 258 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_array_eval(q_4b));
        try std.testing.expect(qsaBase4Aligned(q_4b) and !attn256Base16Aligned(q_4b));
        const ref_4b = try qsaGatherF32Reference(q_4b, kd, vd, scale, fx.blocks, ratio, s);
        defer _ = mlx.mlx_array_free(ref_4b);
        if (try gatherQsa256(s, q_4b, kd, vd, scale, fx.blocks, ratio)) |got_4b| {
            defer _ = mlx.mlx_array_free(got_4b);
            try std.testing.expect(!qsa_gather_used_nax);
            try std.testing.expect(try attn256MaxDiff(got_4b, ref_4b, s) < 0.01);
        }
    }
}
