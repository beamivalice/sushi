//! Tier 2 QSA attention kernels: split-K sparse attention, decode/verify/batched gather
//! orchestration, and block-to-mask expansion. Within `src/qwen4/`, imports only Tiers 0-1
//! (`qwen4_qsa_state`, `qwen4_qsa_select`, `qwen4_qsa_gather`), `qwen4_common`, and `qwen4_attn_kernels`.

const trunk_mod = @import("../trunk.zig");
const qwen4_attn_kernels = @import("qwen4_attn_kernels.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const trunk_helpers_test = @import("../trunk_helpers_test.zig");
const attn_kernels = @import("../attn_kernels.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_state = @import("qwen4_state.zig");
const rep_stage = @import("../rep_stage.zig");
const std = @import("std");
const build_options = @import("build_options");
const test_seam_cells = @import("../test_seam_cells.zig");
const device = @import("sushi_device");
const mlx = @import("../tensor.zig");
const kv_quant = @import("../kv_quant.zig");
const KVQuantConfig = kv_quant.KVQuantConfig;
const model_mod = @import("../model.zig");
const log = @import("../log.zig");
const testing = std.testing;
const test_support = @import("../test_support.zig");
const testTrunk = test_support.testTrunk;
const attn256MaxAbs = test_support.attn256MaxAbs;
const attn256MaxDiff = test_support.attn256MaxDiff;
const attn256RandBf16 = test_support.attn256RandBf16;
const attn256Reference = test_support.attn256Reference;
const qkvExpectBitsEqual = test_support.qkvExpectBitsEqual;
const qkvIdentityArray = test_support.qkvIdentityArray;
const testRandWeightBf16 = test_support.testRandWeightBf16;
const DenseKVView = trunk_mod.DenseKVView;
const FUSED256_MIN_Q_LEN = trunk_mod.FUSED256_MIN_Q_LEN;
const ForwardCtx = trunk_mod.ForwardCtx;
const KVCache = trunk_mod.KVCache;
const KvPrefixView = trunk_mod.KvPrefixView;
const QSA_ATTN_BK = trunk_mod.QSA_ATTN_BK;
const QsaAttnCfgKey = trunk_mod.QsaAttnCfgKey;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const ShapeKey = trunk_mod.ShapeKey;
const bf16Scalar = trunk_mod.bf16Scalar;
const maxAbsDiffF32 = trunk_helpers_test.maxAbsDiffF32;
const sliceAttentionSeq = trunk_mod.sliceAttentionSeq;
const splitKAttnDispatch = trunk_mod.splitKAttnDispatch;
const sdpaForceFused = qwen4_attn_kernels.sdpaForceFused;
const splitCausalSdpa = qwen4_attn_kernels.splitCausalSdpa;
const splitMaskedSdpa256 = qwen4_attn_kernels.splitMaskedSdpa256;
const qwen4Standin = qwen4_common.qwen4Standin;
// Tier 0 (`qwen4_qsa_state`)
const OneShotBits = qwen4_qsa_state.OneShotBits;
const QsaArm = qwen4_qsa_state.QsaArm;
const QsaArmCounts = qwen4_qsa_state.QsaArmCounts;
const QsaDecline = qwen4_qsa_state.QsaDecline;
const QsaDeclineReason = qwen4_qsa_state.QsaDeclineReason;
pub const qsaAttnKernelEnabled = qwen4_qsa_state.qsaAttnKernelEnabled;
const qsaEngagedBit = qwen4_qsa_state.qsaEngagedBit;
const qsaWidthBucket = qwen4_qsa_state.qsaWidthBucket;
const ssmFreeQsaState = qwen4_qsa_state.ssmFreeQsaState;
// Tier 1a (`qwen4_qsa_select`)
const QSA_SCORE_SHEET_BUDGET_MB_DEFAULT = qwen4_qsa_select.QSA_SCORE_SHEET_BUDGET_MB_DEFAULT;
const QSA_SCORE_SHEET_BUDGET_MB_MAX = qwen4_qsa_select.QSA_SCORE_SHEET_BUDGET_MB_MAX;
const qsaPooledRowContiguous = qwen4_qsa_select.qsaPooledRowContiguous;
const qsaPrefillTransientBytes = qwen4_qsa_select.qsaPrefillTransientBytes;
const qsaScoreFusedActiveFor = qwen4_qsa_select.qsaScoreFusedActiveFor;
const qsaScoreFusedEligibleFrom = qwen4_qsa_select.qsaScoreFusedEligibleFrom;
const qsaScoreRowsPerChunk = qwen4_qsa_select.qsaScoreRowsPerChunk;
const qsaScoreSheet = qwen4_qsa_select.qsaScoreSheet;
const qsaScoreSheetBudget = qwen4_qsa_select.qsaScoreSheetBudget;
const qsaScoreSheetComposed = qwen4_qsa_select.qsaScoreSheetComposed;
const qsaScoreSheetMbFrom = qwen4_qsa_select.qsaScoreSheetMbFrom;
// Tier 1b (`qwen4_qsa_gather`)
const QsaBlockFixture = qwen4_qsa_gather.QsaBlockFixture;
const fusedSdpa256Masked = qwen4_qsa_gather.fusedSdpa256Masked;
const gatherQsa256 = qwen4_qsa_gather.gatherQsa256;
const gatherQsa256Packed = qwen4_qsa_gather.gatherQsa256Packed;
const qsaBatchedGatherEnabled = qwen4_qsa_gather.qsaBatchedGatherEnabled;
const qsaDecodeGatherEnabled = qwen4_qsa_gather.qsaDecodeGatherEnabled;
const qsaDecodeGatherIdsHost = qwen4_qsa_gather.qsaDecodeGatherIdsHost;
const qsaGatherEnabled = qwen4_qsa_gather.qsaGatherEnabled;
const qsaGatherMinKv = qwen4_qsa_gather.qsaGatherMinKv;
const qsaGatherRowL = qwen4_qsa_gather.qsaGatherRowL;
const qsaGatherRowPos = qwen4_qsa_gather.qsaGatherRowPos;

/// Baseline split count (and floor): at wider verify widths (`S >= 3`, `h_kv = 2`), 16 already
/// produces >= 96 threadgroups while keeping f32 `pacc` partial traffic bounded.
pub const QSA_ATTN_NSPLIT_DEFAULT: c_int = 16;

/// Ceiling on the split count; past it the f32 partial buffer costs more traffic than it buys
/// (and default `indexer_budget = 2048` / `BK = 32` only has 64 tiles total).
pub const QSA_ATTN_MAX_NSPLIT: c_int = 64;

/// Target threadgroup grid cap (`seq_len * h_kv * nsplit`) for adaptive split-K scaling on 32..40 core
/// Apple Silicon GPUs (Max). At `S=1..2` (non-MTP decode / 2-row batches), targeting 128 TGs avoids
/// leaving wide GPUs under-occupied and skips the `tgs=64` (`nsgt=8`) cliff without inflating `S >= 3`
/// `pacc` partial traffic.
pub const QSA_ATTN_TARGET_TGS_CAP: c_int = 128;

/// Target threadgroup grid cap for 60+ core `Class.d` (Ultra) GPUs (e.g. 64-core M5 Ultra = `4 TGs/core`),
/// keeping `S=2..4` (`h_kv=2`) saturated at `192..256` TGs instead of capping at `2 TGs/core` (`128` TGs).
pub const QSA_ATTN_ULTRA_TARGET_TGS_CAP: c_int = 256;

/// Test and microbench seam: forces the split count.
pub var qsa_attn_nsplit_override: ?c_int = null;

/// Resolve every lazily-cached QSA env read once, from the main thread, before any other
/// thread exists: first touch of a `?bool`/`?c_int` from two threads is a race.
pub fn warmQsaEnvCaches() void {
    _ = qsaScoreSheetBudget();
    _ = device.current();
}

pub fn qsaAttnNSplit() c_int {
    const forced = qsa_attn_nsplit_override orelse 0;
    if (forced > 0) {
        var f: c_int = 1;
        while (f < forced and f < QSA_ATTN_MAX_NSPLIT) f *= 2;
        return f;
    }
    return QSA_ATTN_NSPLIT_DEFAULT;
}

/// Adaptive split-K count for `(seq_len, h_kv)` given physical `gpu_cores`: on 32+ core Max/Ultra
/// Apple Silicon GPUs, doubles from `QSA_ATTN_NSPLIT_DEFAULT` (16) up to `QSA_ATTN_MAX_NSPLIT` (64)
/// while `seq_len * h_kv * (nsplit * 2) <= cap`, where `cap = 128` on 32..59 core Max GPUs
/// (`S=1 -> 64`, `S=2 -> 32`, `S>=3 -> 16` at `h_kv=2`) and `cap = 256` on 60+ core `Class.d`
/// Ultra GPUs (`S=1..2 -> 64`, `S=3..4 -> 32`, `S>=5 -> 16` at `h_kv=2`, `4 TGs/core` on 64-core
/// Ultra). Base/Pro Macs (< 32 cores) and unavailable core counts stay at 16 everywhere.
pub fn qsaAttnNSplitForCores(seq_len: c_int, h_kv: c_int, gpu_cores: u32) c_int {
    const forced = qsa_attn_nsplit_override orelse 0;
    if (forced > 0) {
        var f: c_int = 1;
        while (f < forced and f < QSA_ATTN_MAX_NSPLIT) f *= 2;
        return f;
    }
    if (gpu_cores < 32) return QSA_ATTN_NSPLIT_DEFAULT;
    const target_cap: c_int = if (gpu_cores >= 60) QSA_ATTN_ULTRA_TARGET_TGS_CAP else QSA_ATTN_TARGET_TGS_CAP;
    if (seq_len > target_cap or h_kv > target_cap) return QSA_ATTN_NSPLIT_DEFAULT;
    var nsplit: c_int = QSA_ATTN_NSPLIT_DEFAULT;
    const rows: u64 = @intCast(@max(seq_len, 1));
    const heads: u64 = @intCast(@max(h_kv, 1));
    const cap: u64 = @intCast(target_cap);
    while (nsplit < QSA_ATTN_MAX_NSPLIT and rows *| heads *| @as(u64, @intCast(nsplit * 2)) <= cap) {
        nsplit *= 2;
    }
    return nsplit;
}

pub fn qsaAttnNSplitFor(seq_len: c_int, h_kv: c_int) c_int {
    return qsaAttnNSplitForCores(seq_len, h_kv, device.current().gpu_cores);
}

/// Test and microbench seam: forces the simdgroups per threadgroup (floored at the computing ones).
pub var qsa_attn_simdgroups_override: ?c_int = null;

/// Simdgroups per QSA split-K threadgroup: scale loader simdgroups inversely with grid size
/// (`seq_len * h_kv * nsplit`) across `1x / 3x / 6x` waves of `@max(gpu_cores, 32)` so 64/76/80-core
/// Ultra GPUs keep wide loader groups at 1-6 TGs/core while 32-40 core Max GPUs step down smoothly
/// into 4 resident 8 KiB threadgroups per 32 KiB core. Base/Pro GPUs (< 32 cores) intentionally floor
/// `cores` at 32 so `S = 1` (`tgs = 32`) keeps full 16-simdgroup single-TG loader MLP before stepping
/// down at `S >= 2` (`tgs >= 64`).
pub fn qsaAttnSimdgroupsForCores(seq_len: c_int, h_kv: c_int, nsg: c_int, nsplit: c_int, gpu_cores: u32) c_int {
    const tgs: u64 = @as(u64, @intCast(@max(seq_len, 1))) *|
        @as(u64, @intCast(@max(h_kv, 1))) *|
        @as(u64, @intCast(@max(nsplit, 1)));
    const cores: u64 = if (gpu_cores > 32) @min(@as(u64, gpu_cores), 256) else 32;
    const nsg_clamped: c_int = std.math.clamp(nsg, 1, 32);
    const fallback: c_int = if (tgs <= cores)
        16
    else if (tgs <= 3 * cores)
        4
    else if (tgs <= 6 * cores)
        2
    else
        nsg_clamped;
    return @max(nsg_clamped, @min(qsa_attn_simdgroups_override orelse fallback, 32));
}

pub fn qsaAttnSimdgroups(seq_len: c_int, h_kv: c_int, nsg: c_int, nsplit: c_int) c_int {
    return qsaAttnSimdgroupsForCores(seq_len, h_kv, nsg, nsplit, device.current().gpu_cores);
}

/// Settles the decode split pass's width over a cache stored as `kv` (`attn_kernels.grantedNsgt`)
/// and pre-warms every distinct `nsgt` variant the ladder can select across packed widths before
/// pipeline seal so no served width compiles a pipeline late.
pub fn settleQsaAttnWidth(s: mlx.mlx_stream, cfg: *const model_mod.ModelConfig, kv: KVQuantConfig) !void {
    if (!qsaAttnKernelEnabled() or !mlx.streamIsGpu(s) or cfg.head_dim != 256) return;
    try settleSplitK(s, cfg, kv, false, true);
    if (cfg.indexer_compress_ratio != 0) try settleSplitK(s, cfg, kv, true, true);
}

/// An affine trunk can have a dense draft head. Its sparse queries retain the solo pipeline.
pub fn settleDenseDraftWidth(s: mlx.mlx_stream, cfg: *const model_mod.ModelConfig) !void {
    if (!qsaAttnKernelEnabled() or !mlx.streamIsGpu(s) or cfg.head_dim != 256 or cfg.indexer_compress_ratio == 0) return;
    try settleSplitK(s, cfg, KVQuantConfig.dense, true, false);
}

fn settleSplitK(s: mlx.mlx_stream, cfg: *const model_mod.ModelConfig, kv: KVQuantConfig, sparse: bool, slots: bool) !void {
    const h_kv: c_int = @intCast(cfg.num_key_value_heads);
    if (h_kv <= 0 or @rem(@as(c_int, @intCast(cfg.num_attention_heads)), h_kv) != 0) return;
    const gqa = @divExact(@as(c_int, @intCast(cfg.num_attention_heads)), h_kv);
    if (gqa <= 0 or gqa > 64) return;
    const quant = kv.scheme != .off;
    const nsg = @divTrunc(gqa + 7, 8);
    const max_s: c_int = std.math.clamp(
        qsa_attn_packed_max_s_override orelse QSA_ATTN_PACKED_MAX_S,
        QSA_ATTN_PACKED_MAX_S,
        512,
    );
    // Probe the widest `nsgt` any packed width `1..max_s` or ladder rung can ask for under both
    // width-invariant (MTP) and adaptive (non-MTP) split counts so `grantedNsgt` covers every served width.
    var max_nsgt: c_int = @max(nsg, 16);
    {
        var seq: c_int = 1;
        while (seq <= max_s) : (seq += 1) {
            max_nsgt = @max(max_nsgt, qsaAttnSimdgroups(seq, h_kv, nsg, qsaAttnNSplit()));
            max_nsgt = @max(max_nsgt, qsaAttnSimdgroups(seq, h_kv, nsg, qsaAttnNSplitFor(seq, h_kv)));
        }
    }
    const base_key: QsaAttnCfgKey = .{
        .q_shape = ShapeKey.from(&.{ 1, gqa * h_kv, 1, 256 }),
        .h_kv = h_kv,
        .dv = 256,
        .bits = if (quant) kv.bits else 8,
        .gs = if (quant) kv.group_size else 64,
        .quant = quant,
        .sym_i8 = quant and kv.scheme == .sym_i8,
        .sparse = sparse,
        .nsg = nsg,
        .nsgt = max_nsgt,
        .nsplit = qsaAttnNSplit(),
        .bk = qsaAttnBk(),
        .ratio = if (sparse) @intCast(cfg.indexer_compress_ratio) else 1,
        .dtype = .bfloat16,
    };
    const granted = try attn_kernels.grantedNsgt(s, base_key, 256);
    const granted_slots: c_int = if (slots) try attn_kernels.grantedNsgtSlots(s, base_key, 256) else 0;
    var warmed: u64 = 0;
    var warmed_slots: u64 = 0;
    for ([_]c_int{ 16, 4, 2, nsg }) |rung| {
        const nsgt = @max(nsg, @min(rung, granted));
        const bit = @as(u64, 1) << @intCast(nsgt);
        if ((warmed & bit) == 0) {
            warmed |= bit;
            try attn_kernels.warmSplitKWidth(s, base_key, 256, nsgt);
        }
        if (slots) {
            const snsgt = @max(nsg, @min(rung, granted_slots));
            const sbit = @as(u64, 1) << @intCast(snsgt);
            if ((warmed_slots & sbit) == 0) {
                warmed_slots |= sbit;
                try attn_kernels.warmSplitKSlotsWidth(s, base_key, 256, snsgt);
            }
        }
    }
    var seq: c_int = 1;
    while (seq <= max_s) : (seq += 1) {
        for ([_]c_int{ qsaAttnNSplit(), qsaAttnNSplitFor(seq, h_kv) }) |nsplit| {
            const nsgt = @max(nsg, @min(qsaAttnSimdgroups(seq, h_kv, nsg, nsplit), granted));
            const bit = @as(u64, 1) << @intCast(nsgt);
            if ((warmed & bit) == 0) {
                warmed |= bit;
                try attn_kernels.warmSplitKWidth(s, base_key, 256, nsgt);
            }
            if (slots) {
                const snsgt = @max(nsg, @min(qsaAttnSimdgroups(seq, h_kv, nsg, nsplit), granted_slots));
                const sbit = @as(u64, 1) << @intCast(snsgt);
                if ((warmed_slots & sbit) == 0) {
                    warmed_slots |= sbit;
                    try attn_kernels.warmSplitKSlotsWidth(s, base_key, 256, snsgt);
                }
            }
        }
    }
}

/// Settles and pre-warms the slab-backed split-K decode pass's width (`attn_kernels.grantedNsgtSlab`)
/// before pipeline seal so `--kv-offload on` decode/verify runs full GPU loader parallelism instead of
/// falling back to `nsg` inside a sealed D97 plan.
pub fn settleQsaAttnSlabWidth(s: mlx.mlx_stream, cfg: *const model_mod.ModelConfig, kv: KVQuantConfig) !void {
    if (!qsaAttnKernelEnabled() or !mlx.streamIsGpu(s) or cfg.head_dim != 256 or cfg.indexer_compress_ratio == 0) return;
    const h_kv: c_int = @intCast(cfg.num_key_value_heads);
    if (h_kv <= 0 or @rem(@as(c_int, @intCast(cfg.num_attention_heads)), h_kv) != 0) return;
    const gqa = @divExact(@as(c_int, @intCast(cfg.num_attention_heads)), h_kv);
    const quant = kv.scheme != .off;
    const nsg = @divTrunc(gqa + 7, 8);
    var max_nsgt: c_int = nsg;
    {
        var seq: c_int = 1;
        while (seq <= QSA_ATTN_PACKED_MAX_S) : (seq += 1) {
            max_nsgt = @max(max_nsgt, qsaAttnSimdgroups(seq, h_kv, nsg, qsaAttnNSplit()));
            max_nsgt = @max(max_nsgt, qsaAttnSimdgroups(seq, h_kv, nsg, qsaAttnNSplitFor(seq, h_kv)));
        }
    }
    const base_key: QsaAttnCfgKey = .{
        .q_shape = ShapeKey.from(&.{ 1, gqa * h_kv, 1, 256 }),
        .h_kv = h_kv,
        .dv = 256,
        .bits = if (quant) kv.bits else 8,
        .gs = if (quant) kv.group_size else 64,
        .quant = quant,
        .sym_i8 = quant and kv.scheme == .sym_i8,
        .sparse = true,
        .nsg = nsg,
        .nsgt = max_nsgt,
        .nsplit = qsaAttnNSplit(),
        .bk = qsaAttnBk(),
        .ratio = @intCast(cfg.indexer_compress_ratio),
        .dtype = .bfloat16,
    };
    const granted = try attn_kernels.grantedNsgtSlab(s, base_key, 256);
    var warmed: u64 = 0;
    if (granted > nsg and granted <= 32) warmed |= @as(u64, 1) << @intCast(granted);
    var seq: c_int = 1;
    while (seq <= QSA_ATTN_PACKED_MAX_S) : (seq += 1) {
        for ([_]c_int{ qsaAttnNSplit(), qsaAttnNSplitFor(seq, h_kv) }) |nsplit| {
            const nsgt = @max(nsg, @min(qsaAttnSimdgroups(seq, h_kv, nsg, nsplit), granted));
            const bit = @as(u64, 1) << @intCast(nsgt);
            if ((warmed & bit) != 0) continue;
            warmed |= bit;
            try attn_kernels.warmSplitKSlabWidth(s, base_key, 256, nsgt);
        }
    }
}

/// Widest query width the split-K kernel serves on a PACKED cache: past it the gathers win
/// (measured crossover, 8k-256k keys).
pub const QSA_ATTN_PACKED_MAX_S: c_int = 40;
/// µbench seam: measure the kernel past its cap.
pub var qsa_attn_packed_max_s_override: ?c_int = null;

/// Times a packed gather may stage each cache row on average before one whole rebuild plus the
/// dense gather is cheaper (measured crossover, 4k-256k keys).
pub const QSA_PACKED_GATHER_MAX_REUSE: u64 = 4;

/// Maximum KV length a full-attention layer may dequantize dense before gathering in place from the packed cache:
/// caps per-layer BF16 KV rebuild scratch at 128 MiB (64k tokens on Qwen4) instead of 2 GiB at 1M context.
pub const QSA_DENSE_REBUILD_MAX_KV: c_int = 65_536;

/// Rows a QSA forward of width `fwd` on a packed cache can rebuild: the dense span below the
/// indexer budget (plus a verify block's cut rows), and past the split-K widths every cache the
/// packed gather declines. Null = the packed arms are switched off: the whole cache rebuilds.
pub fn qsaDenseRebuildRows(budget: u32, ratio: u32, fwd: u64) ?u64 {
    if (budget == 0 or ratio == 0 or !qsaAttnKernelEnabled() or !qsaGatherEnabled()) return null;
    const span: u64 = @as(u64, budget) + ratio - 1 + FUSED256_MIN_Q_LEN - 1;
    if (fwd <= @as(u64, @intCast(QSA_ATTN_PACKED_MAX_S))) return span;
    const cap: u64 = @intCast(QSA_DENSE_REBUILD_MAX_KV);
    return @max(span, @min(fwd *| @as(u64, budget) / QSA_PACKED_GATHER_MAX_REUSE, cap));
}

pub fn qsaSparseAttnServes(has_quant_triple: bool, seq_len: c_int) bool {
    if (seq_len < 1) return false;
    if (seq_len < FUSED256_MIN_Q_LEN) return true;
    return has_quant_triple and seq_len <= (qsa_attn_packed_max_s_override orelse QSA_ATTN_PACKED_MAX_S);
}

/// Microbench and test seam: forces the tile depth.
pub var qsa_attn_bk_override: ?c_int = null;

/// Threadgroup tile depth; a multiple of 8 (`KT = BK / 8`).
pub fn qsaAttnBk() c_int {
    const v = qsa_attn_bk_override orelse QSA_ATTN_BK;
    if (v <= 0 or @rem(v, 8) != 0 or v > 32) return QSA_ATTN_BK;
    return v;
}

pub fn qsaAttnCfgBuilds() usize {
    return attn_kernels.qsa_attn_cfgs.builds;
}
var qsa_attn_engaged_bits: OneShotBits = .{};

/// Every position uses the same row body for dense and quantized caches.
pub fn qsaSparseAttn(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array, // [1, Hq, S, 256] bf16, post-RoPE
    kv_view: *const DenseKVView, // cache AFTER this block's append
    blocks: mlx.mlx_array, // [1, S, kb] int32 ascending, INT_MAX padded
    ratio: c_int,
    attn_scale: f32,
) !?mlx.mlx_array {
    return qsaSparseAttnWith(s, q_rope, kv_view, blocks, ratio, attn_scale, false);
}

/// Fused QSA split-K sparse attention. When `adaptive_nsplit` is true (non-MTP loads where
/// speculative verify-vs-serial bit-identity across widths is not required), scales `nsplit`
/// via `qsaAttnNSplitFor(seq_len, h_kv)`; otherwise keeps width-invariant `qsaAttnNSplit()`.
pub fn qsaSparseAttnWith(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array, // [1, Hq, S, 256] bf16, post-RoPE
    kv_view: *const DenseKVView, // cache AFTER this block's append
    blocks: mlx.mlx_array, // [1, S, kb] int32 ascending, INT_MAX padded
    ratio: c_int,
    attn_scale: f32,
    adaptive_nsplit: bool,
) !?mlx.mlx_array {
    if (blocks.ctx == null) return null;
    return splitAttnWith(s, q_rope, kv_view, blocks, ratio, attn_scale, adaptive_nsplit);
}

pub fn qsaDenseAttnWith(s: mlx.mlx_stream, q: mlx.mlx_array, view: *const DenseKVView, scale: f32, adaptive_nsplit: bool) !?mlx.mlx_array {
    if (qwen4Standin().attn_sdpa) return null;
    return splitAttnWith(s, q, view, .{}, 1, scale, adaptive_nsplit);
}

fn splitAttnWith(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array,
    kv_view: *const DenseKVView,
    blocks: mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    adaptive_nsplit: bool,
) !?mlx.mlx_array {
    if (!qsaAttnKernelEnabled() or !mlx.streamIsGpu(s)) return null;
    if (q_rope.ctx == null or mlx.mlx_array_ndim(q_rope) != 4) return null;
    const qs = mlx.getShape(q_rope);
    const seq_len = qs[2];
    if (!qsaSparseAttnServes(kv_view.hasQuantTriple(), seq_len)) return null;
    if (qs[0] != 1 or qs[3] != 256 or mlx.mlx_array_dtype(q_rope) != .bfloat16) return null;
    const sparse = blocks.ctx != null;
    if (sparse) {
        if (ratio <= 0 or mlx.mlx_array_ndim(blocks) != 3 or mlx.mlx_array_dtype(blocks) != .int32) return null;
        const bs = mlx.getShape(blocks);
        if (bs[0] != 1 or bs[1] != seq_len or bs[2] <= 0 or mlx.mlx_array_strides(blocks)[2] != 1) return null;
    } else if (seq_len >= FUSED256_MIN_Q_LEN) return null;

    const triples = kv_view.quantTriples();
    const quant = triples != null;
    const sym_i8 = quant and kv_view.scheme == .sym_i8;
    const bits: u8 = if (quant) kv_view.bits else 8;
    const gs: u32 = if (quant) kv_view.group_size else 64;
    if (!KVQuantConfig.supportedBits(bits)) return null;
    if (sym_i8 and (bits != 8 or gs != 16)) return null;
    if (gs == 0 or @rem(@as(u32, 256), gs) != 0 or gs % 8 != 0) return null;
    const arrays = if (triples) |t|
        (if (sym_i8)
            [_]mlx.mlx_array{ t.k_q, t.k_scales, t.k_scales, t.v_q, t.v_scales, t.v_scales }
        else
            t.asArray())
    else
        [_]mlx.mlx_array{ kv_view.kArr(), kv_view.kArr(), kv_view.kArr(), kv_view.vArr(), kv_view.vArr(), kv_view.vArr() };
    for (arrays) |array| {
        if (array.ctx == null or mlx.mlx_array_ndim(array) != 4 or mlx.mlx_array_strides(array)[3] != 1) return null;
    }
    if (quant) {
        const scale_dt: mlx.mlx_dtype = if (sym_i8) .float16 else .bfloat16;
        if (mlx.mlx_array_dtype(arrays[0]) != .uint32 or mlx.mlx_array_dtype(arrays[3]) != .uint32) return null;
        for ([_]usize{ 1, 2, 4, 5 }) |i| {
            if (mlx.mlx_array_dtype(arrays[i]) != scale_dt) return null;
        }
    } else if (mlx.mlx_array_dtype(arrays[0]) != .bfloat16 or mlx.mlx_array_dtype(arrays[3]) != .bfloat16) return null;
    const ks = mlx.getShape(arrays[0]);
    const vs = mlx.getShape(arrays[3]);
    const row_cols: c_int = if (quant) kv_quant.packedWords(256, bits) else 256;
    if (ks[0] != 1 or vs[0] != 1 or ks[3] != row_cols or vs[3] != row_cols) return null;
    const h_kv = ks[1];
    const kv = ks[2];
    if (h_kv <= 0 or kv < seq_len or vs[1] != h_kv or vs[2] != kv or @rem(qs[1], h_kv) != 0) return null;
    // A slot must reduce the same tiles when it runs alone as when it joins a BF16 batch.
    if (!quant and !sparse and (qs[1] <= 0 or !bf16SlotsServe(@intCast(qs[1]), @intCast(h_kv), seq_len))) return null;
    const gqa = @divExact(qs[1], h_kv);
    if (gqa <= 0 or gqa > 64) return null;
    if (quant) {
        for ([_]usize{ 1, 2, 4, 5 }) |i| {
            const shape = mlx.getShape(arrays[i]);
            if (shape[0] != 1 or shape[1] != h_kv or shape[2] != kv or shape[3] != @as(c_int, @intCast(256 / gs))) return null;
        }
    }
    if (mlx.mlx_array_strides(q_rope)[3] != 1) return null;

    const nsplit = if (adaptive_nsplit) qsaAttnNSplitFor(seq_len, h_kv) else qsaAttnNSplit();
    const key = QsaAttnCfgKey{
        .q_shape = ShapeKey.from(qs),
        .h_kv = h_kv,
        .dv = 256,
        .bits = bits,
        .gs = gs,
        .quant = quant,
        .sym_i8 = sym_i8,
        .sparse = sparse,
        .nsg = @divTrunc(gqa + 7, 8),
        .nsgt = qsaAttnSimdgroups(seq_len, h_kv, @divTrunc(gqa + 7, 8), nsplit),
        .nsplit = nsplit,
        .bk = qsaAttnBk(),
        .ratio = ratio,
        .dtype = .bfloat16,
    };
    const out = blk: {
        const rep = rep_stage.enter(.qsa_attend);
        defer rep.end();
        break :blk (try splitKAttnDispatch(s, q_rope, blocks, arrays, attn_scale, key)) orelse return null;
    };
    if (qsa_attn_engaged_bits.take(qsaWidthBucket(seq_len))) {
        log.info(
            "[qsa-attn] engaged (S={d} kv={d} quant={d}/gs{d}{s} gqa={d} bk={d} nsplit={d} tgs={d})\n",
            .{ seq_len, kv, kv_view.bits, kv_view.group_size, if (sym_i8) ":sym_i8" else "", gqa, key.bk, key.nsplit, seq_len * h_kv * key.nsplit },
        );
    }
    return out;
}

var qsa_decode_decline_bits: OneShotBits = .{};
var qsa_verify_decline_bits: OneShotBits = .{};

/// take_axis + materialized copy: quantized kernels (dequantize included)
/// misread the strided view take hands back, so the gather-then-dequantize
/// path must own contiguous rows first. NOTE: not the `+0` trick — an
/// add-materialized take of packed rows still reads back wrong, so this uses
/// the canonical contiguous primitive.
fn takeContig(s: mlx.mlx_stream, src: mlx.mlx_array, idx: mlx.mlx_array, axis: c_int) !mlx.mlx_array {
    // One owner for `view`: an `errdefer` here plus a `defer` after the take double-freed it
    // when `mlx_contiguous` failed (reachable since #353 turned exit(-1) into an unwind).
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_take_axis(&view, src, idx, axis, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, view, false, s));
    return out;
}

/// Decode-width QSA gather (S==1, sorted `blocks`, no mask): expand the
/// selection + incomplete tail into ascending token indices, gather those rows
/// (quant triples when the view carries them — dequantizing ONLY the subset —
/// else dense rows), then dense SDPA under an additive validity mask. Null =
/// declined (kill switch, dtype, geometry) — the caller keeps the dense mask.
///
/// Parity argument: the mask arm attends exactly the selected complete blocks'
/// tokens ∪ the incomplete tail ∧ causal. At decode the query is the last
/// cache row, so every gathered token is causal-visible and the ascending
/// gather order matches the masked row's summation order; the masked-out slots
/// contributed exact zeros there. Remaining deltas are kernel tiling order.
pub fn qsaDecodeGatherAttn(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array, // [1,Hq,1,D] bf16
    kv_view: *const DenseKVView, // full cache AFTER this token's append
    blocks: mlx.mlx_array, // [1,1,kb] int32 sorted asc, INT_MAX sentinel
    ratio: c_int,
    attn_scale: f32,
) !?mlx.mlx_array {
    var dq = QsaDecline{ .bits = &qsa_decode_decline_bits, .arm = "qsa-decode-gather" };
    if (!qsaDecodeGatherEnabled()) return dq.no(.disabled);
    if (q_rope.ctx == null or blocks.ctx == null or mlx.mlx_array_ndim(q_rope) != 4 or mlx.mlx_array_ndim(blocks) != 3) return dq.no(.geometry);
    const qs = mlx.getShape(q_rope);
    dq.s = qs[2];
    if (qs[0] != 1) return dq.no(.geometry);
    if (qs[2] != 1) return dq.no(.width);
    if (mlx.mlx_array_dtype(q_rope) != .bfloat16) return dq.no(.dtype);
    if (mlx.mlx_array_dtype(blocks) != .int32) return dq.no(.dtype);
    const bs = mlx.getShape(blocks);
    if (bs[0] != 1 or bs[1] != 1) return dq.no(.geometry);
    const kb: c_int = bs[2];
    if (kb <= 0 or ratio <= 0) return dq.no(.geometry);
    const h_q: c_int = qs[1];
    const head_dim: c_int = qs[3];
    if (h_q <= 0 or head_dim <= 0) return dq.no(.geometry);

    // Cache geometry off the view's dense shapes, built or not (`kShape`).
    if (kv_view.isDeferred()) {
        const t = kv_view.quantTriples() orelse return dq.no(.geometry);
        if (t.k_q.ctx == null or t.k_scales.ctx == null or t.v_q.ctx == null or t.v_scales.ctx == null) return dq.no(.geometry);
        if (mlx.mlx_array_ndim(t.k_q) != 4 or mlx.mlx_array_ndim(t.k_scales) != 4 or
            mlx.mlx_array_ndim(t.v_q) != 4 or mlx.mlx_array_ndim(t.v_scales) != 4) return dq.no(.geometry);
    } else if (kv_view.kArr().ctx == null or kv_view.vArr().ctx == null or
        mlx.mlx_array_ndim(kv_view.kArr()) != 4 or mlx.mlx_array_ndim(kv_view.vArr()) != 4) return dq.no(.geometry);
    const ks = kv_view.kShape();
    if (ks[0] != 1) return dq.no(.geometry);
    const h_kv: c_int = ks[1];
    const kv: c_int = ks[2];
    dq.kv = kv;
    if (h_kv <= 0 or kv <= 0 or @rem(h_q, h_kv) != 0) return dq.no(.geometry);
    if (ks[3] != head_dim) return dq.no(.geometry);
    const vs = kv_view.vShape();
    if (vs[0] != 1 or vs[1] != h_kv or vs[2] != kv or vs[3] != head_dim) return dq.no(.geometry);

    const nb: c_int = @divTrunc(kv, ratio);
    const tail_start: c_int = nb * ratio;
    const tail_len: c_int = kv - tail_start;
    if (tail_len < 0) return dq.no(.geometry);
    const sel_len: c_int = kb * ratio;
    const gathered_len: c_int = sel_len + tail_len;
    // No sparsity win (or degenerate): keep the mask arm.
    if (gathered_len <= 0 or gathered_len >= kv) return dq.no(.no_win);

    // Token ids: selected blocks' ratio tokens each (sentinel → 0, masked
    // below) then the incomplete tail. Reachable decode rows have no
    // sentinels — every complete block is visible from the last position, so
    // visible == nb >= kb — and this stays ascending; the mask is the
    // backstop, not the plan.
    const nb_arr = try mlx.newInt(nb);
    defer _ = mlx.mlx_array_free(nb_arr);
    var valid_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid_b);
    try mlx.check(mlx.mlx_less(&valid_b, blocks, nb_arr, s)); // [1,1,kb] bool
    const zero_i = try mlx.newInt(0);
    defer _ = mlx.mlx_array_free(zero_i);
    var safe_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(safe_b);
    try mlx.check(mlx.mlx_where(&safe_b, valid_b, blocks, zero_i, s));
    var blk4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk4);
    try mlx.check(mlx.mlx_expand_dims(&blk4, safe_b, -1, s)); // [1,1,kb,1]
    var rvec = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rvec);
    try mlx.check(mlx.mlx_arange(&rvec, 0, @floatFromInt(ratio), 1.0, .int32, s)); // [ratio]
    var r4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r4);
    try mlx.check(mlx.mlx_reshape(&r4, rvec, &[_]c_int{ 1, 1, 1, ratio }, 4, s));
    const ratio_arr = try mlx.newInt(ratio);
    defer _ = mlx.mlx_array_free(ratio_arr);
    var blk_scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_scaled);
    try mlx.check(mlx.mlx_multiply(&blk_scaled, blk4, ratio_arr, s));
    var tok4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tok4);
    try mlx.check(mlx.mlx_add(&tok4, blk_scaled, r4, s)); // [1,1,kb,ratio]
    var tok_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tok_flat);
    try mlx.check(mlx.mlx_reshape(&tok_flat, tok4, &[_]c_int{sel_len}, 1, s));
    var valid4e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid4e);
    try mlx.check(mlx.mlx_expand_dims(&valid4e, valid_b, -1, s)); // [1,1,kb,1]
    var valid4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid4);
    try mlx.check(mlx.mlx_broadcast_to(&valid4, valid4e, &[_]c_int{ 1, 1, kb, ratio }, 4, s));
    var valid_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid_flat);
    try mlx.check(mlx.mlx_reshape(&valid_flat, valid4, &[_]c_int{sel_len}, 1, s));
    var tail_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_ids);
    var tail_ok = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_ok);
    if (tail_len > 0) {
        try mlx.check(mlx.mlx_arange(&tail_ids, @floatFromInt(tail_start), @floatFromInt(kv), 1.0, .int32, s));
        try mlx.check(mlx.mlx_ones(&tail_ok, &[_]c_int{tail_len}, 1, .bool_, s));
    } else {
        const eshp = [_]c_int{0};
        try mlx.check(mlx.mlx_zeros(&tail_ids, &eshp, 1, .int32, s));
        try mlx.check(mlx.mlx_zeros(&tail_ok, &eshp, 1, .bool_, s));
    }
    const idx_parts = [_]mlx.mlx_array{ tok_flat, tail_ids };
    const idx_vec = mlx.mlx_vector_array_new_data(&idx_parts, 2);
    defer _ = mlx.mlx_vector_array_free(idx_vec);
    var idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx);
    try mlx.check(mlx.mlx_concatenate_axis(&idx, idx_vec, 0, s)); // [K'] int32
    const vok_parts = [_]mlx.mlx_array{ valid_flat, tail_ok };
    const vok_vec = mlx.mlx_vector_array_new_data(&vok_parts, 2);
    defer _ = mlx.mlx_vector_array_free(vok_vec);
    var vok = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vok);
    try mlx.check(mlx.mlx_concatenate_axis(&vok, vok_vec, 0, s)); // [K'] bool
    // take_axis wants unsigned indices; every id is >= 0 by construction.
    var idx_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx_u32);
    try mlx.check(mlx.mlx_astype(&idx_u32, idx, .uint32, s));

    // Additive validity mask, same bf16 convention as the sliding masks.
    const zero_f = try bf16Scalar(0.0, s);
    defer _ = mlx.mlx_array_free(zero_f);
    const neg_inf = try bf16Scalar(-std.math.inf(f32), s);
    defer _ = mlx.mlx_array_free(neg_inf);
    var addv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(addv);
    try mlx.check(mlx.mlx_where(&addv, vok, zero_f, neg_inf, s));
    var add4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(add4);
    try mlx.check(mlx.mlx_reshape(&add4, addv, &[_]c_int{ 1, 1, 1, gathered_len }, 4, s));

    // Gather rows: quant triples when the view carries affine 4/6/8-bit (then
    // dequantize ONLY the subset), else dense rows. Dequantize is per-token
    // along D, so subset-first is exactly full-first-restricted.
    var gk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gk);
    var gv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gv);
    if (kv_view.quantTriples()) |t| {
        if (kv_view.scheme == .sym_i8 and kv_view.bits == 8 and kv_view.group_size == 16) {
            const kq = t.k_q;
            const vq = t.v_q;
            if (kq.ctx == null or vq.ctx == null or t.k_scales.ctx == null or t.v_scales.ctx == null) return dq.no(.quant_layout);
            const kqs = mlx.getShape(kq);
            const vqs = mlx.getShape(vq);
            if (kqs.len != 4 or vqs.len != 4 or kqs[0] != 1 or vqs[0] != 1 or
                kqs[1] != h_kv or vqs[1] != h_kv or kqs[2] != kv or vqs[2] != kv) return dq.no(.quant_layout);
            const gkq = try takeContig(s, kq, idx_u32, 2);
            defer _ = mlx.mlx_array_free(gkq);
            const gks = try takeContig(s, t.k_scales, idx_u32, 2);
            defer _ = mlx.mlx_array_free(gks);
            const gvq = try takeContig(s, vq, idx_u32, 2);
            defer _ = mlx.mlx_array_free(gvq);
            const gvs = try takeContig(s, t.v_scales, idx_u32, 2);
            defer _ = mlx.mlx_array_free(gvs);
            const gkd = try kv_quant.dequantizeSymI8(s, gkq, gks, kv_view.group_size, kv_view.dense_dtype);
            defer _ = mlx.mlx_array_free(gkd);
            const gvd = try kv_quant.dequantizeSymI8(s, gvq, gvs, kv_view.group_size, kv_view.dense_dtype);
            defer _ = mlx.mlx_array_free(gvd);
            try mlx.check(mlx.mlx_array_set(&gk, gkd));
            try mlx.check(mlx.mlx_array_set(&gv, gvd));
        } else if (KVQuantConfig.supportedBits(kv_view.bits)) {
            const kq = t.k_q;
            const vq = t.v_q;
            if (kq.ctx == null or vq.ctx == null or t.k_scales.ctx == null or t.k_biases.ctx == null or
                t.v_scales.ctx == null or t.v_biases.ctx == null) return dq.no(.quant_layout);
            const kqs = mlx.getShape(kq);
            const vqs = mlx.getShape(vq);
            if (kqs.len != 4 or vqs.len != 4 or kqs[0] != 1 or vqs[0] != 1 or
                kqs[1] != h_kv or vqs[1] != h_kv or kqs[2] != kv or vqs[2] != kv) return dq.no(.quant_layout);
            // Contiguous copies: dequantize misreads the strided take views.
            const gkq = try takeContig(s, kq, idx_u32, 2);
            defer _ = mlx.mlx_array_free(gkq);
            const gks = try takeContig(s, t.k_scales, idx_u32, 2);
            defer _ = mlx.mlx_array_free(gks);
            const gkb = try takeContig(s, t.k_biases, idx_u32, 2);
            defer _ = mlx.mlx_array_free(gkb);
            const gvq = try takeContig(s, vq, idx_u32, 2);
            defer _ = mlx.mlx_array_free(gvq);
            const gvs = try takeContig(s, t.v_scales, idx_u32, 2);
            defer _ = mlx.mlx_array_free(gvs);
            const gvb = try takeContig(s, t.v_biases, idx_u32, 2);
            defer _ = mlx.mlx_array_free(gvb);
            const gs: u32 = kv_view.group_size;
            if (gs == 0) return dq.no(.quant_layout);
            const gkd = try kv_quant.dequantizeAffine(s, gkq, gks, gkb, gs, kv_view.bits);
            defer _ = mlx.mlx_array_free(gkd);
            const gvd = try kv_quant.dequantizeAffine(s, gvq, gvs, gvb, gs, kv_view.bits);
            defer _ = mlx.mlx_array_free(gvd);
            try mlx.check(mlx.mlx_array_set(&gk, gkd));
            try mlx.check(mlx.mlx_array_set(&gv, gvd));
        } else {
            if (kv_view.kArr().ctx == null or kv_view.vArr().ctx == null) return dq.no(.geometry);
            try mlx.check(mlx.mlx_take_axis(&gk, kv_view.kArr(), idx_u32, 2, s));
            try mlx.check(mlx.mlx_take_axis(&gv, kv_view.vArr(), idx_u32, 2, s));
        }
    } else {
        if (kv_view.kArr().ctx == null or kv_view.vArr().ctx == null) return dq.no(.geometry);
        try mlx.check(mlx.mlx_take_axis(&gk, kv_view.kArr(), idx_u32, 2, s));
        try mlx.check(mlx.mlx_take_axis(&gv, kv_view.vArr(), idx_u32, 2, s));
    }
    if (mlx.mlx_array_dtype(gk) != mlx.mlx_array_dtype(q_rope)) return dq.no(.dtype);
    const gks2 = mlx.getShape(gk);
    const gvs2 = mlx.getShape(gv);
    if (gks2.len != 4 or gvs2.len != 4 or gks2[0] != 1 or gvs2[0] != 1 or
        gks2[1] != h_kv or gvs2[1] != h_kv or gks2[2] != gathered_len or gvs2[2] != gathered_len or
        gks2[3] != head_dim or gvs2[3] != head_dim) return dq.no(.gather_shape);

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q_rope, gk, gv, attn_scale, "array", add4, .{ .ctx = null }, false, s));
    if (qwen4_qsa_state.shared().qsa_engaged_bits.take(qsaEngagedBit(.decode_gather, qs[2]))) {
        log.info("[qsa-decode-gather] engaged (S={d} kv={d} rows={d})\n", .{ qs[2], kv, gathered_len });
    }
    return out;
}

pub inline fn qsaVerifyGatherOverridePtr() *?bool {
    return &test_seam_cells.state().qsa_verify_gather_override;
}

/// Verify-width QSA gather (2 <= S < FUSED256_MIN_Q_LEN — an MTP verify pass).
/// verify block): read the UNION of the S rows' selections + the union tail
/// instead of the whole cache under a dense [S, kv] mask. With `--kv-quant 8`
/// the dense mask arm also dequantizes the whole stored range per layer per
/// forward; this arm dequantizes only the gathered rows.
/// The override restores the dense mask arm.
pub fn qsaVerifyGatherEnabled() bool {
    return if (comptime build_options.test_seams) test_seam_cells.state().qsa_verify_gather_override orelse true else true;
}

/// The union is FIXED-size (S * budget blocks): at the production budget
/// (512 blocks of 4) S=7 is 14336 rows. On dense KV the gather COPIES those
/// rows while the mask arm reads the cache in place, so the copy only pays
/// once the union is well under half the cache (M4 Max, S=7: gather loses 7%
/// at 17k keys, breaks even at 34k). Quantized KV dequantizes only the
/// gathered rows, so its floor stays lower.
pub const QSA_VERIFY_GATHER_MIN_KV_DENSE: c_int = 32768;
pub const QSA_VERIFY_GATHER_MIN_KV_QUANT: c_int = 16384;
pub var qsa_verify_gather_min_kv_override: ?c_int = null;

/// `quantized` = the arm will dequantize only the gathered rows, i.e. the
/// view carries affine triples (`DenseKVView.has_quant_triple`).
pub fn qsaVerifyGatherMinKvFor(quantized: bool) c_int {
    if (qsa_verify_gather_min_kv_override) |v| return v;
    return if (quantized) QSA_VERIFY_GATHER_MIN_KV_QUANT else QSA_VERIFY_GATHER_MIN_KV_DENSE;
}

/// Geometry of the verify-width QSA gather — pure arithmetic, the ONE owner
/// of R (the gate, the MLX gatherer and the host reference plan all read it).
///
/// The gathered set is two DISJOINT parts:
///   A. the union tail `[tail_start, kv)`, where `tail_start` is row 0's own
///      tail start `ratio * floor((offset+1)/ratio)`. Tail starts are
///      non-decreasing in position and tails are SUFFIXES, so row 0's (the
///      SMALLEST start) is the largest and covers every other row's.
///   B. the union of the rows' selected blocks that lie ENTIRELY below
///      `tail_start` (`b < nb_lo`), deduplicated and padded to a fixed
///      `k_blocks` slots with blocks no row selected. A padded block's tokens
///      are below every row's tail start and in no row's selection, so the
///      per-row mask hides them everywhere — no host sync is needed to learn
///      the real union size.
/// Selected blocks at/above `tail_start` need no slot: their tokens are in A.
pub const QsaVerifyGeom = struct {
    /// Complete blocks in the cache.
    nb: c_int,
    /// Blocks lying entirely below the union tail (`tail_start / ratio`).
    nb_lo: c_int,
    /// Row 0's tail start = the union tail's first token.
    tail_start: c_int,
    tail_len: c_int,
    /// Fixed union slot count (part B).
    k_blocks: c_int,
    /// R — gathered rows total.
    rows: c_int,

    pub fn compute(seq_len: c_int, kv: c_int, ratio: c_int, kb: c_int) ?QsaVerifyGeom {
        if (ratio <= 0 or kb <= 0) return null;
        if (seq_len < 2 or seq_len >= FUSED256_MIN_Q_LEN) return null;
        if (kv <= seq_len) return null;
        const offset = kv - seq_len;
        const nb = @divTrunc(kv, ratio);
        const tail_start = @divTrunc(offset + 1, ratio) * ratio;
        if (tail_start > kv) return null;
        const nb_lo = @divTrunc(tail_start, ratio);
        const k_blocks = @min(nb_lo, seq_len * kb);
        return .{
            .nb = nb,
            .nb_lo = nb_lo,
            .tail_start = tail_start,
            .tail_len = kv - tail_start,
            .k_blocks = k_blocks,
            .rows = k_blocks * ratio + (kv - tail_start),
        };
    }
};

/// Host reference plan for the verify gather: the ascending gathered token
/// ids and the `[S, R]` visibility mask. Executable spec of the MLX arm —
/// `qsaVerifyGatherAttn` builds the same two arrays in ops, and the parity
/// test pins its row ids against this.
pub const QsaVerifyPlan = struct {
    rows: []i32,
    mask: []bool, // [seq_len, rows.len], row-major

    pub fn deinit(self: *QsaVerifyPlan, alloc: std.mem.Allocator) void {
        alloc.free(self.rows);
        alloc.free(self.mask);
        self.rows = &.{};
        self.mask = &.{};
    }
};

pub fn qsaVerifyPlanHost(
    alloc: std.mem.Allocator,
    blocks: []const i32, // [seq_len, kb] ascending, INT_MAX past each row's count
    seq_len: c_int,
    kb: c_int,
    kv: c_int,
    ratio: c_int,
) !QsaVerifyPlan {
    const geom = QsaVerifyGeom.compute(seq_len, kv, ratio, kb) orelse return error.QsaVerifyGeometry;
    const su: usize = @intCast(seq_len);
    const kbu: usize = @intCast(kb);
    if (blocks.len != su * kbu) return error.QsaVerifyBadSelection;
    const ru: usize = @intCast(geom.rows);
    const ku: usize = @intCast(geom.k_blocks);

    const in_union = try alloc.alloc(bool, @intCast(geom.nb_lo));
    defer alloc.free(in_union);
    @memset(in_union, false);
    for (0..su) |i| {
        for (0..kbu) |c| {
            const b = blocks[i * kbu + c];
            if (b >= 0 and b < geom.nb_lo) in_union[@intCast(b)] = true;
        }
    }
    // Union members ascending, then non-union fillers ascending, truncated to
    // the fixed slot count — the `where(u, b, nb_lo + b)` argsort key the MLX
    // arm uses — then sorted so the gathered rows come out ascending.
    const ids = try alloc.alloc(i32, ku);
    defer alloc.free(ids);
    var w: usize = 0;
    for (in_union, 0..) |u, b| {
        if (u and w < ku) {
            ids[w] = @intCast(b);
            w += 1;
        }
    }
    for (in_union, 0..) |u, b| {
        if (!u and w < ku) {
            ids[w] = @intCast(b);
            w += 1;
        }
    }
    std.mem.sortUnstable(i32, ids, {}, std.sort.asc(i32));

    const rows = try alloc.alloc(i32, ru);
    errdefer alloc.free(rows);
    var r: usize = 0;
    for (ids) |b| {
        var j: c_int = 0;
        while (j < ratio) : (j += 1) {
            rows[r] = b * ratio + j;
            r += 1;
        }
    }
    var t: c_int = geom.tail_start;
    while (t < kv) : (t += 1) {
        rows[r] = t;
        r += 1;
    }

    const mask = try alloc.alloc(bool, su * ru);
    errdefer alloc.free(mask);
    @memset(mask, false);
    const offset = kv - seq_len;
    for (0..su) |i| {
        const p: c_int = offset + @as(c_int, @intCast(i));
        const ts: c_int = @divTrunc(p + 1, ratio) * ratio;
        for (rows, 0..) |tok, slot| {
            if (tok > p) continue;
            var vis = tok >= ts;
            if (!vis) {
                const b: i32 = @divTrunc(tok, ratio);
                if (b < geom.nb) {
                    for (0..kbu) |c| {
                        if (blocks[i * kbu + c] == b) {
                            vis = true;
                            break;
                        }
                    }
                }
            }
            mask[i * ru + slot] = vis;
        }
    }
    return .{ .rows = rows, .mask = mask };
}

pub const QsaSlotPlan = struct {
    rows: []i32,
    mask: []bool,

    pub fn deinit(self: *QsaSlotPlan, alloc: std.mem.Allocator) void {
        alloc.free(self.rows);
        if (self.mask.len != 0) alloc.free(self.mask);
        self.rows = &.{};
        self.mask = &.{};
    }
};

pub fn qsaBatchedPlanHost(
    alloc: std.mem.Allocator,
    slot_blocks: []const []const i32,
    seq_len: c_int,
    kb: c_int,
    kv_lens: []const c_int,
    ratio: c_int,
) ![]QsaSlotPlan {
    if (slot_blocks.len != kv_lens.len) return error.QsaBatchedPlanLen;
    const out = try alloc.alloc(QsaSlotPlan, slot_blocks.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |*p| p.deinit(alloc);
        alloc.free(out);
    }
    for (slot_blocks, kv_lens, 0..) |blocks, kv, i| {
        if (seq_len == 1) {
            const rows = try qsaDecodeGatherIdsHost(alloc, blocks, kb, kv, ratio);
            out[i] = .{ .rows = rows, .mask = &.{} };
        } else {
            var plan = try qsaVerifyPlanHost(alloc, blocks, seq_len, kb, kv, ratio);
            out[i] = .{ .rows = plan.rows, .mask = plan.mask };
            plan.rows = &.{};
            plan.mask = &.{};
        }
        built = i + 1;
    }
    return out;
}

/// Verify-width QSA gather (2 <= S < FUSED256_MIN_Q_LEN, sorted `blocks`):
/// gather the fixed-size union of the S rows' selections + the union tail
/// (see `QsaVerifyGeom`), dequantizing ONLY those rows on a quantized cache,
/// then dense SDPA under the per-row `[S, R]` additive mask. Null = declined
/// (kill switch, kv floor, no sparsity win, dtype, geometry) — the caller
/// falls back to the dense `[S, kv]` mask arm.
///
/// Parity argument: the gathered rows are STRICTLY ASCENDING (part B blocks
/// are all below the tail's first token and the block ids are sorted), so no
/// key can be counted twice; the mask is the dense formula evaluated at the
/// gathered tokens; and every token the dense mask shows a row is present
/// (a token below the union tail that a row sees is in that row's selection,
/// hence in the union, and `k_blocks >= |union|` by construction). Remaining
/// deltas are kernel tiling order.
pub fn qsaVerifyGatherAttn(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array, // [1,Hq,S,D] bf16
    kv_view: *const DenseKVView, // full cache AFTER this block's append
    blocks: mlx.mlx_array, // [1,S,kb] int32 sorted asc, INT_MAX sentinel
    ratio: c_int,
    attn_scale: f32,
) !?mlx.mlx_array {
    var dq = QsaDecline{ .bits = &qsa_verify_decline_bits, .arm = "qsa-verify-gather" };
    if (!qsaVerifyGatherEnabled()) return dq.no(.disabled);
    if (q_rope.ctx == null or blocks.ctx == null or mlx.mlx_array_ndim(q_rope) != 4 or mlx.mlx_array_ndim(blocks) != 3) return dq.no(.geometry);
    if (mlx.mlx_array_dtype(q_rope) != .bfloat16 or mlx.mlx_array_dtype(blocks) != .int32) return dq.no(.dtype);
    const qs = mlx.getShape(q_rope);
    if (qs[0] != 1) return dq.no(.geometry);
    const seq_len: c_int = qs[2];
    dq.s = seq_len;
    const head_dim: c_int = qs[3];
    const h_q: c_int = qs[1];
    if (h_q <= 0 or head_dim <= 0) return dq.no(.geometry);
    const bs = mlx.getShape(blocks);
    if (bs[0] != 1 or bs[1] != seq_len or bs[2] <= 0) return dq.no(.geometry);
    const kb: c_int = bs[2];

    if (kv_view.isDeferred()) {
        const t = kv_view.quantTriples() orelse return dq.no(.geometry);
        if (t.k_q.ctx == null or t.k_scales.ctx == null or t.v_q.ctx == null or t.v_scales.ctx == null) return dq.no(.geometry);
        if (mlx.mlx_array_ndim(t.k_q) != 4 or mlx.mlx_array_ndim(t.k_scales) != 4 or
            mlx.mlx_array_ndim(t.v_q) != 4 or mlx.mlx_array_ndim(t.v_scales) != 4) return dq.no(.geometry);
    } else if (kv_view.kArr().ctx == null or kv_view.vArr().ctx == null or
        mlx.mlx_array_ndim(kv_view.kArr()) != 4 or mlx.mlx_array_ndim(kv_view.vArr()) != 4) return dq.no(.geometry);
    const ks = kv_view.kShape();
    if (ks[0] != 1) return dq.no(.geometry);
    const h_kv: c_int = ks[1];
    const kv: c_int = ks[2];
    dq.kv = kv;
    if (h_kv <= 0 or kv <= 0 or @rem(h_q, h_kv) != 0) return dq.no(.geometry);
    if (ks[3] != head_dim) return dq.no(.geometry);
    const vs = kv_view.vShape();
    if (vs[0] != 1 or vs[1] != h_kv or vs[2] != kv or vs[3] != head_dim) return dq.no(.geometry);
    if (kv <= qsaVerifyGatherMinKvFor(kv_view.hasQuantTriple())) return dq.no(.kv_floor);

    const geom = QsaVerifyGeom.compute(seq_len, kv, ratio, kb) orelse return dq.no(.width);
    if (geom.k_blocks <= 0 or geom.rows <= 0 or geom.rows >= kv) return dq.no(.no_win);
    const offset: c_int = kv - seq_len;
    const nb = geom.nb;
    const sel_w: c_int = nb + 2; // [.. nb-1] real, `nb` = the always-false
    // membership sink for tokens past the last complete block, `nb+1` the
    // sentinel sink.

    // Per-row block selection [S, nb+2] bool.
    const nb_arr = try mlx.newInt(nb);
    defer _ = mlx.mlx_array_free(nb_arr);
    const sink_arr = try mlx.newInt(nb + 1);
    defer _ = mlx.mlx_array_free(sink_arr);
    var valid_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid_b);
    try mlx.check(mlx.mlx_less(&valid_b, blocks, nb_arr, s));
    var safe_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(safe_b);
    try mlx.check(mlx.mlx_where(&safe_b, valid_b, blocks, sink_arr, s));
    var falses = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(falses);
    try mlx.check(mlx.engine.zerosOnGpu(&falses, &[_]c_int{ 1, seq_len, sel_w }, .bool_));
    const true_v = try mlx.newBool(true);
    defer _ = mlx.mlx_array_free(true_v);
    var sel3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel3);
    try mlx.check(mlx.mlx_put_along_axis(&sel3, falses, safe_b, true_v, -1, s));
    var sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel);
    try mlx.check(mlx.mlx_reshape(&sel, sel3, &[_]c_int{ seq_len, sel_w }, 2, s)); // [S, nb+2]

    // Union over rows of the blocks BELOW the union tail, then a fixed-size
    // ascending id list: argsort a key that ranks union members first
    // (`b` vs `nb_lo + b`), keep k_blocks, sort so the rows come out
    // ascending. No host sync — the padding blocks mask out everywhere.
    const strides2 = [_]c_int{ 1, 1 };
    var sel_lo = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel_lo);
    try mlx.check(mlx.mlx_slice(&sel_lo, sel, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ seq_len, geom.nb_lo }, 2, &strides2, 2, s));
    var union_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(union_b);
    try mlx.check(mlx.mlx_any_axes(&union_b, sel_lo, &[_]c_int{0}, 1, false, s)); // [nb_lo]
    var lo_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lo_idx);
    try mlx.check(mlx.mlx_arange(&lo_idx, 0, @floatFromInt(geom.nb_lo), 1.0, .int32, s));
    const nb_lo_arr = try mlx.newInt(geom.nb_lo);
    defer _ = mlx.mlx_array_free(nb_lo_arr);
    var lo_shift = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lo_shift);
    try mlx.check(mlx.mlx_add(&lo_shift, lo_idx, nb_lo_arr, s));
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_where(&key, union_b, lo_idx, lo_shift, s));
    var order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order);
    try mlx.check(mlx.mlx_argsort_axis(&order, key, -1, s));
    var order_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order_i32);
    try mlx.check(mlx.mlx_astype(&order_i32, order, .int32, s));
    var picked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(picked);
    try mlx.check(mlx.mlx_slice(&picked, order_i32, &[_]c_int{0}, 1, &[_]c_int{geom.k_blocks}, 1, &[_]c_int{1}, 1, s));
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    try mlx.check(mlx.mlx_sort_axis(&ids, picked, -1, s)); // [K] ascending

    // Token ids: each picked block's `ratio` tokens, then the union tail.
    const ratio_arr = try mlx.newInt(ratio);
    defer _ = mlx.mlx_array_free(ratio_arr);
    var ids2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids2);
    try mlx.check(mlx.mlx_reshape(&ids2, ids, &[_]c_int{ geom.k_blocks, 1 }, 2, s));
    var ids_scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_scaled);
    try mlx.check(mlx.mlx_multiply(&ids_scaled, ids2, ratio_arr, s));
    var rvec = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rvec);
    try mlx.check(mlx.mlx_arange(&rvec, 0, @floatFromInt(ratio), 1.0, .int32, s));
    var r2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r2);
    try mlx.check(mlx.mlx_reshape(&r2, rvec, &[_]c_int{ 1, ratio }, 2, s));
    var tok2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tok2d);
    try mlx.check(mlx.mlx_add(&tok2d, ids_scaled, r2, s)); // [K, ratio]
    var sel_tok = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel_tok);
    try mlx.check(mlx.mlx_reshape(&sel_tok, tok2d, &[_]c_int{geom.k_blocks * ratio}, 1, s));
    var tok = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tok);
    if (geom.tail_len > 0) {
        var tail_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tail_ids);
        try mlx.check(mlx.mlx_arange(&tail_ids, @floatFromInt(geom.tail_start), @floatFromInt(kv), 1.0, .int32, s));
        const parts = [_]mlx.mlx_array{ sel_tok, tail_ids };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&tok, vec, 0, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&tok, sel_tok));
    }
    var tok_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tok_u32);
    try mlx.check(mlx.mlx_astype(&tok_u32, tok, .uint32, s));

    // [S, R] visibility: the dense formula evaluated at the gathered tokens.
    var blk_of = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_of);
    try mlx.check(mlx.mlx_floor_divide(&blk_of, tok, ratio_arr, s)); // [R], <= nb
    var blk_of_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_of_u32);
    try mlx.check(mlx.mlx_astype(&blk_of_u32, blk_of, .uint32, s));
    var member = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(member);
    try mlx.check(mlx.mlx_take_axis(&member, sel, blk_of_u32, 1, s)); // [S, R]
    var pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos);
    try mlx.check(mlx.mlx_arange(&pos, @floatFromInt(offset), @floatFromInt(kv), 1.0, .int32, s));
    var pos2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos2);
    try mlx.check(mlx.mlx_reshape(&pos2, pos, &[_]c_int{ seq_len, 1 }, 2, s));
    const one_i = try mlx.newInt(1);
    defer _ = mlx.mlx_array_free(one_i);
    var p1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p1);
    try mlx.check(mlx.mlx_add(&p1, pos2, one_i, s));
    var nb_p = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(nb_p);
    try mlx.check(mlx.mlx_floor_divide(&nb_p, p1, ratio_arr, s));
    var ts = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ts);
    try mlx.check(mlx.mlx_multiply(&ts, nb_p, ratio_arr, s)); // [S,1]
    var tok_row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tok_row);
    try mlx.check(mlx.mlx_reshape(&tok_row, tok, &[_]c_int{ 1, geom.rows }, 2, s));
    var tailvis = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tailvis);
    try mlx.check(mlx.mlx_greater_equal(&tailvis, tok_row, ts, s));
    var causal = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(causal);
    try mlx.check(mlx.mlx_less_equal(&causal, tok_row, pos2, s));
    var any_vis = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(any_vis);
    try mlx.check(mlx.mlx_logical_or(&any_vis, member, tailvis, s));
    var vis = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vis);
    try mlx.check(mlx.mlx_logical_and(&vis, any_vis, causal, s));
    const zero_f = try bf16Scalar(0.0, s);
    defer _ = mlx.mlx_array_free(zero_f);
    const neg_inf = try bf16Scalar(-std.math.inf(f32), s);
    defer _ = mlx.mlx_array_free(neg_inf);
    var addv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(addv);
    try mlx.check(mlx.mlx_where(&addv, vis, zero_f, neg_inf, s));
    var add4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(add4);
    try mlx.check(mlx.mlx_reshape(&add4, addv, &[_]c_int{ 1, 1, seq_len, geom.rows }, 4, s));

    // Gather rows: quant triples when the view carries affine 4/6/8-bit (then
    // dequantize ONLY the subset — the whole point at `--kv-quant 8`), else
    // dense rows. Dequantize groups along D, so subset-first is exactly
    // full-first-restricted (pinned by the take-then-dequantize test).
    var gk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gk);
    var gv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gv);
    if (kv_view.quantTriples()) |t| {
        if (kv_view.scheme == .sym_i8 and kv_view.bits == 8 and kv_view.group_size == 16) {
            const kq = t.k_q;
            const vq = t.v_q;
            if (kq.ctx == null or vq.ctx == null or t.k_scales.ctx == null or t.v_scales.ctx == null) return dq.no(.quant_layout);
            const kqs = mlx.getShape(kq);
            const vqs = mlx.getShape(vq);
            if (kqs.len != 4 or vqs.len != 4 or kqs[0] != 1 or vqs[0] != 1 or
                kqs[1] != h_kv or vqs[1] != h_kv or kqs[2] != kv or vqs[2] != kv) return dq.no(.quant_layout);
            const gkq = try takeContig(s, kq, tok_u32, 2);
            defer _ = mlx.mlx_array_free(gkq);
            const gks = try takeContig(s, t.k_scales, tok_u32, 2);
            defer _ = mlx.mlx_array_free(gks);
            const gvq = try takeContig(s, vq, tok_u32, 2);
            defer _ = mlx.mlx_array_free(gvq);
            const gvs = try takeContig(s, t.v_scales, tok_u32, 2);
            defer _ = mlx.mlx_array_free(gvs);
            const gkd = try kv_quant.dequantizeSymI8(s, gkq, gks, kv_view.group_size, kv_view.dense_dtype);
            defer _ = mlx.mlx_array_free(gkd);
            const gvd = try kv_quant.dequantizeSymI8(s, gvq, gvs, kv_view.group_size, kv_view.dense_dtype);
            defer _ = mlx.mlx_array_free(gvd);
            try mlx.check(mlx.mlx_array_set(&gk, gkd));
            try mlx.check(mlx.mlx_array_set(&gv, gvd));
        } else if (KVQuantConfig.supportedBits(kv_view.bits)) {
            const kq = t.k_q;
            const vq = t.v_q;
            if (kq.ctx == null or vq.ctx == null or t.k_scales.ctx == null or t.k_biases.ctx == null or
                t.v_scales.ctx == null or t.v_biases.ctx == null) return dq.no(.quant_layout);
            const kqs = mlx.getShape(kq);
            const vqs = mlx.getShape(vq);
            if (kqs.len != 4 or vqs.len != 4 or kqs[0] != 1 or vqs[0] != 1 or
                kqs[1] != h_kv or vqs[1] != h_kv or kqs[2] != kv or vqs[2] != kv) return dq.no(.quant_layout);
            const gs: u32 = kv_view.group_size;
            if (gs == 0) return dq.no(.quant_layout);
            // Contiguous copies: dequantize misreads the strided take views.
            const gkq = try takeContig(s, kq, tok_u32, 2);
            defer _ = mlx.mlx_array_free(gkq);
            const gks = try takeContig(s, t.k_scales, tok_u32, 2);
            defer _ = mlx.mlx_array_free(gks);
            const gkb = try takeContig(s, t.k_biases, tok_u32, 2);
            defer _ = mlx.mlx_array_free(gkb);
            const gvq = try takeContig(s, vq, tok_u32, 2);
            defer _ = mlx.mlx_array_free(gvq);
            const gvs = try takeContig(s, t.v_scales, tok_u32, 2);
            defer _ = mlx.mlx_array_free(gvs);
            const gvb = try takeContig(s, t.v_biases, tok_u32, 2);
            defer _ = mlx.mlx_array_free(gvb);
            const gkd = try kv_quant.dequantizeAffine(s, gkq, gks, gkb, gs, kv_view.bits);
            defer _ = mlx.mlx_array_free(gkd);
            const gvd = try kv_quant.dequantizeAffine(s, gvq, gvs, gvb, gs, kv_view.bits);
            defer _ = mlx.mlx_array_free(gvd);
            try mlx.check(mlx.mlx_array_set(&gk, gkd));
            try mlx.check(mlx.mlx_array_set(&gv, gvd));
        } else {
            if (kv_view.kArr().ctx == null or kv_view.vArr().ctx == null) return dq.no(.geometry);
            try mlx.check(mlx.mlx_take_axis(&gk, kv_view.kArr(), tok_u32, 2, s));
            try mlx.check(mlx.mlx_take_axis(&gv, kv_view.vArr(), tok_u32, 2, s));
        }
    } else {
        if (kv_view.kArr().ctx == null or kv_view.vArr().ctx == null) return dq.no(.geometry);
        try mlx.check(mlx.mlx_take_axis(&gk, kv_view.kArr(), tok_u32, 2, s));
        try mlx.check(mlx.mlx_take_axis(&gv, kv_view.vArr(), tok_u32, 2, s));
    }
    if (mlx.mlx_array_dtype(gk) != .bfloat16 or mlx.mlx_array_dtype(gv) != .bfloat16) return dq.no(.dtype);
    const gks2 = mlx.getShape(gk);
    const gvs2 = mlx.getShape(gv);
    if (gks2.len != 4 or gvs2.len != 4 or gks2[0] != 1 or gvs2[0] != 1 or
        gks2[1] != h_kv or gvs2[1] != h_kv or gks2[2] != geom.rows or gvs2[2] != geom.rows or
        gks2[3] != head_dim or gvs2[3] != head_dim) return dq.no(.gather_shape);

    // hd 256 + an ARRAY mask has no fused arm in MLX: the same row-group
    // split the dense mask arm uses, now over [R] instead of [kv].
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (try splitMaskedSdpa256(s, q_rope, gk, gv, attn_scale, add4)) |split_out| {
        _ = mlx.mlx_array_free(out);
        out = split_out;
    } else {
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q_rope, gk, gv, attn_scale, "array", add4, .{ .ctx = null }, false, s));
    }
    if (qwen4_qsa_state.shared().qsa_engaged_bits.take(qsaEngagedBit(.verify_gather, seq_len))) {
        log.info("[qsa-verify-gather] engaged (S={d} kv={d} rows={d})\n", .{ seq_len, kv, geom.rows });
    }
    return out;
}

/// Dense [B,1,S,kv] bool mask equivalent to a block selection (fallback arm
/// + fixture trace): the selected blocks' tokens ∪ each row's own incomplete
/// tail, ∧ causal. Sentinel entries land in a spare column and are sliced off.
pub fn qsaMaskFromBlocks(s: mlx.mlx_stream, blocks: mlx.mlx_array, kv: c_int, ratio: c_int) !mlx.mlx_array {
    const bs = mlx.getShape(blocks);
    const batch = bs[0];
    const seq_len = bs[1];
    const nb: c_int = @divTrunc(kv, ratio);
    const nb_i = try mlx.newInt(nb);
    defer _ = mlx.mlx_array_free(nb_i);
    var valid = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid);
    try mlx.check(mlx.mlx_less(&valid, blocks, nb_i, s));
    var safe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(safe);
    try mlx.check(mlx.mlx_where(&safe, valid, blocks, nb_i, s));
    var falses = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(falses);
    try mlx.check(mlx.engine.zerosOnGpu(&falses, &[_]c_int{ batch, seq_len, nb + 1 }, .bool_));
    const true_v = try mlx.newBool(true);
    defer _ = mlx.mlx_array_free(true_v);
    var put = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(put);
    try mlx.check(mlx.mlx_put_along_axis(&put, falses, safe, true_v, -1, s));
    var blk_sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_sel);
    const strides3 = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&blk_sel, put, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len, nb }, 3, &strides3, 3, s));
    return qsaMaskFromBlockSel(s, blk_sel, kv - seq_len, seq_len, kv, nb, ratio, batch);
}

/// Expand a [B,S,nb] bool block selection to the [B,1,S,kv] token mask:
/// selected blocks' tokens (zero-padded to kv) ∪ each query's own incomplete
/// tail (tokens at/after ratio*floor((p+1)/ratio) — always visible), ∧ the
/// causal bound. `offset` is the cache position of row 0.
pub fn qsaMaskFromBlockSel(s: mlx.mlx_stream, blk_sel: mlx.mlx_array, offset: c_int, seq_len: c_int, kv: c_int, nb: c_int, ratio: c_int, batch: c_int) !mlx.mlx_array {
    var pos_col = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos_col);
    try mlx.check(mlx.mlx_arange(&pos_col, @floatFromInt(offset), @floatFromInt(offset + seq_len), 1.0, .int32, s));
    var pos2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos2);
    try mlx.check(mlx.mlx_reshape(&pos2, pos_col, &[_]c_int{ seq_len, 1 }, 2, s));
    var sel4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel4);
    try mlx.check(mlx.mlx_expand_dims(&sel4, blk_sel, -1, s)); // [B,S,nb,1]
    var sel_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel_b);
    try mlx.check(mlx.mlx_broadcast_to(&sel_b, sel4, &[_]c_int{ batch, seq_len, nb, ratio }, 4, s));
    var sel_tok = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel_tok);
    try mlx.check(mlx.mlx_reshape(&sel_tok, sel_b, &[_]c_int{ batch, seq_len, nb * ratio }, 3, s));
    var sel_full = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel_full);
    const pad: c_int = kv - nb * ratio;
    if (pad > 0) {
        var zeros_pad = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(zeros_pad);
        try mlx.check(mlx.engine.zerosOnGpu(&zeros_pad, &[_]c_int{ batch, seq_len, pad }, .bool_));
        const parts = [_]mlx.mlx_array{ sel_tok, zeros_pad };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&sel_full, vec, 2, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&sel_full, sel_tok));
    }
    var kv_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kv_idx);
    try mlx.check(mlx.mlx_arange(&kv_idx, 0, @floatFromInt(kv), 1.0, .int32, s));
    var kv_idx2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kv_idx2);
    try mlx.check(mlx.mlx_reshape(&kv_idx2, kv_idx, &[_]c_int{ 1, kv }, 2, s));
    // tail_start[p] = ratio * floor((p+1)/ratio), via integer arithmetic.
    const one_i = try mlx.newInt(1);
    defer _ = mlx.mlx_array_free(one_i);
    const ratio_i = try mlx.newInt(ratio);
    defer _ = mlx.mlx_array_free(ratio_i);
    var p1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p1);
    try mlx.check(mlx.mlx_add(&p1, pos2, one_i, s));
    var nb_p = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(nb_p);
    try mlx.check(mlx.mlx_floor_divide(&nb_p, p1, ratio_i, s));
    var tail_start = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_start);
    try mlx.check(mlx.mlx_multiply(&tail_start, nb_p, ratio_i, s)); // [S,1]
    var tail_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_mask);
    try mlx.check(mlx.mlx_greater_equal(&tail_mask, kv_idx2, tail_start, s)); // [S,kv]
    var tok_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tok_mask);
    try mlx.check(mlx.mlx_logical_or(&tok_mask, sel_full, tail_mask, s));
    var causal = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(causal);
    try mlx.check(mlx.mlx_less_equal(&causal, kv_idx2, pos2, s)); // [S, kv]
    var mask3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask3);
    try mlx.check(mlx.mlx_logical_and(&mask3, tok_mask, causal, s));
    var mask = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(mask);
    try mlx.check(mlx.mlx_reshape(&mask, mask3, &[_]c_int{ batch, 1, seq_len, kv }, 4, s));
    return mask;
}

pub fn qsaBatchedGatherOn(seq_len: c_int) bool {
    const st = qwen4Standin();
    if (st.attn_qsa or st.attn_sdpa) return false;
    if (!qsaBatchedGatherEnabled()) return false;
    if (!qsaGatherEnabled()) return false;
    if (seq_len <= 1) return qsaDecodeGatherEnabled();
    return qsaVerifyGatherEnabled();
}

pub fn qsaBatchedGatherFloor(seq_len: c_int, quantized: bool) c_int {
    if (seq_len >= 2) return @max(qsaGatherMinKv(), qsaVerifyGatherMinKvFor(quantized));
    return qsaGatherMinKv();
}

/// Past the split-K widths: gather the packed cache in place when the cache exceeds the dense
/// rebuild cap (`QSA_DENSE_REBUILD_MAX_KV`) or when each packed row is staged at most
/// `QSA_PACKED_GATHER_MAX_REUSE` times.
pub fn qsaPackedGatherServes(seq_len: c_int, kv: c_int, kb: c_int, ratio: c_int) bool {
    if (seq_len <= 0 or kv <= 0 or kb <= 0 or ratio <= 0) return false;
    if (kv > QSA_DENSE_REBUILD_MAX_KV) return true;
    const staged: u64 = @as(u64, @intCast(seq_len)) * @as(u64, @intCast(kb)) * @as(u64, @intCast(ratio));
    return staged <= QSA_PACKED_GATHER_MAX_REUSE * @as(u64, @intCast(kv));
}

/// On M5+ NAX (`matrix_g17`), `sushi_qsa_sym_i8_nax` beats unpaired BF16 gather (`gqa in 9..16`,
/// e.g. Flash-Next `gqa=12`) and avoids full-cache `dequantizeSymI8` rebuilds across every sparse
/// prefill chunk (`kv <= 64k` included). At `gqa <= 8` (`Qwen4-35B`), `kv <= 64k` stays on
/// `dequantizeSymI8` + paired `sushi_qsa_nax_precise` (16/16 active NAX rows across 2 Q rows),
/// while `kv > 64k` still takes `sushi_qsa_sym_i8_nax` directly via `qsaPackedGatherServes`.
pub fn qsaPackedGatherServesView(view: *const DenseKVView, gqa: c_int, seq_len: c_int, kv: c_int, kb: c_int, ratio: c_int) bool {
    if (!view.hasQuantTriple() or seq_len <= 0 or kv < seq_len or kb <= 0 or ratio <= 0) return false;
    if (qsaPackedGatherServes(seq_len, kv, kb, ratio)) return true;
    return gqa > 8 and gqa <= 16 and view.scheme == .sym_i8 and view.bits == 8 and view.group_size == 16 and
        trunk_mod.verifyQmmNaxAvailable() and trunk_mod.qsaNaxOsOk() and qwen4_qsa_gather.qsaNaxSymI8Enabled();
}

/// One batched call serves every slot in the group with the SAME arm (the
/// stacked-mask SDPA), so it counts once on each participating slot's own
/// tally — a single shared counter would report the group as one request.
pub fn noteQsaArmForSlots(slots: []const *ForwardCtx, arm: QsaArm) void {
    for (slots) |slot_ctx| qwen4_state.ctxOf(slot_ctx).qsa_arms.note(arm);
}

/// A crossing verify block must use each row's serial attention arm.
pub fn qsaAlignedSparseAttn(s: mlx.mlx_stream, q: mlx.mlx_array, view: *DenseKVView, blocks: mlx.mlx_array, ratio: c_int, scale: f32, budget: c_int) !?mlx.mlx_array {
    return qsaAlignedSparseAttnWith(s, q, view, blocks, ratio, scale, budget, false);
}

pub fn qsaAlignedSparseAttnWith(s: mlx.mlx_stream, q: mlx.mlx_array, view: *DenseKVView, blocks: mlx.mlx_array, ratio: c_int, scale: f32, budget: c_int, adaptive_nsplit: bool) !?mlx.mlx_array {
    const width = mlx.getShape(q)[2];
    const length = view.kShape()[2];
    const cut = std.math.clamp(budget + ratio - 1 - (length - width), 0, width);
    if (budget <= 0 or cut == 0) return qsaSparseAttnWith(s, q, view, blocks, ratio, scale, adaptive_nsplit);
    if (width >= FUSED256_MIN_Q_LEN) return null;
    var parts: [FUSED256_MIN_Q_LEN]mlx.mlx_array = @splat(.{});
    var count: usize = 0;
    defer for (parts[0..count]) |part| {
        _ = mlx.mlx_array_free(part);
    };
    // Slice only the quant triples so a deferred cache does not build a dense pair unless needed.
    if (view.quantTriples()) |triples| if (triples.k_q.ctx != null) {
        var prefix: KvPrefixView = .{ .view = view.* };
        defer prefix.deinit();
        var out_t: DenseKVView.QuantTriples = .{ .owns_handles = false };
        inline for (.{ "k_q", "k_scales", "k_biases", "v_q", "v_scales", "v_biases" }, 0..) |field, i| {
            const src_arr = @field(triples, field);
            if (src_arr.ctx != null) {
                prefix.owned[i] = try sliceKv(s, src_arr, length - width + cut);
                @field(out_t, field) = prefix.owned[i];
            }
        }
        prefix.view.storage = .{ .deferred_affine = .{ .triples = out_t, .dense = null, .owns_dense = false } };
        const qr = try sliceAttentionSeq(s, q, 0, cut);
        defer _ = mlx.mlx_array_free(qr);
        if (try qsaDenseAttnWith(s, qr, &prefix.view, scale, adaptive_nsplit)) |out| {
            parts[0] = out;
            count = 1;
        }
    };
    if (count == 0) try view.dense(s);
    var row: c_int = if (count == 0) 0 else cut;
    while (row < cut) : (row += 1) {
        const qr = try sliceAttentionSeq(s, q, row, row + 1);
        defer _ = mlx.mlx_array_free(qr);
        var prefix = try KvPrefixView.init(s, view.*, length - width + row + 1);
        defer prefix.deinit();
        if (!view.hasQuantTriple()) {
            if (try qsaDenseAttnWith(s, qr, &prefix.view, scale, adaptive_nsplit)) |out| {
                parts[count] = out;
                count += 1;
                continue;
            }
        }
        parts[count] = mlx.mlx_array_new();
        count += 1;
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&parts[count - 1], qr, prefix.view.kArr(), prefix.view.vArr(), scale, "", .{ .ctx = null }, .{ .ctx = null }, false, s));
    }
    if (cut < width) {
        const qr = try sliceAttentionSeq(s, q, cut, width);
        defer _ = mlx.mlx_array_free(qr);
        var br = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(br);
        try mlx.check(mlx.mlx_slice(&br, blocks, &[_]c_int{ 0, cut, 0 }, 3, &[_]c_int{ 1, width, mlx.getShape(blocks)[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        parts[count] = (try qsaSparseAttnWith(s, qr, view, br, ratio, scale, adaptive_nsplit)) orelse return null;
        count += 1;
    }
    const vector = mlx.mlx_vector_array_new_data(&parts, count);
    defer _ = mlx.mlx_vector_array_free(vector);
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_concatenate_axis(&result, vector, 2, s));
    return result;
}

/// Slice a `[1,H,T,D]` triple (or dense pair) to its first `len` kv rows.
fn sliceKv(s: mlx.mlx_stream, arr: mlx.mlx_array, len: c_int) !mlx.mlx_array {
    const sh = mlx.getShape(arr);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, arr, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, sh[1], len, sh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    return out;
}

pub var qsa_batched_slots_override: ?bool = null;
pub var qsa_batched_slots_dispatches: u64 = 0;

/// Whether equal-width batched decode/verify slots (`qL >= 1`) on homogeneous caches share ONE
/// split-K launch (`attn_kernels.splitKAttnBatchedDispatch`) instead of N per-slot dispatches.
/// Default on; the override restores the per-slot arms (bit-identical either way —
/// the slots launch runs each slot's rows through the same tiles/splits).
pub fn qsaBatchedSlotsEnabled() bool {
    return qsa_batched_slots_override orelse true;
}

/// One batched decode/verify step's sparse attention for slots whose rows all sit past the
/// indexer budget (the aligned arm's `cut == 0` case): a single slots split-K launch
/// over packed triples or bf16 pairs. Null = declined; the caller keeps its arms.
pub fn qsaBatchedSlotsAttn(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array, // [N, Hq, qL, 256] bf16
    views: []DenseKVView,
    blocks: []const mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    adaptive_nsplit: bool,
) !?mlx.mlx_array {
    if (blocks.len == 0) return null;
    return splitSlotsWith(s, q_rope, views, blocks, ratio, attn_scale, adaptive_nsplit);
}

pub fn qsaDenseAttnBatchedWith(s: mlx.mlx_stream, q: mlx.mlx_array, views: []DenseKVView, scale: f32, adaptive_nsplit: bool) !?mlx.mlx_array {
    if (qwen4Standin().attn_sdpa) return null;
    return splitSlotsWith(s, q, views, &.{}, 1, scale, adaptive_nsplit);
}

const SlotsGeometry = struct { gqa: c_int, nsg: c_int, rows: c_int };

pub fn bf16SlotsServe(hq: u32, hkv: u32, width: c_int) bool {
    return hkv == 2 and (hq == 24 or hq == 16) and width >= 1 and width <= 8;
}

pub fn slotsGeometry(q: []const c_int, hkv: c_int, quant: bool) ?SlotsGeometry {
    if (q.len != 4 or q[0] < 2 or q[0] > attn_kernels.QSA_BF16_SLOTS_MAX or q[2] < 1 or q[3] != 256) return null;
    if (hkv <= 0 or @rem(q[1], hkv) != 0) return null;
    if (quant) {
        if (q[0] > attn_kernels.QSA_ATTN_SLOTS_MAX) return null;
    } else if (q[1] <= 0 or !bf16SlotsServe(@intCast(q[1]), @intCast(hkv), q[2])) return null;
    const gqa = @divExact(q[1], hkv);
    if (gqa <= 0 or gqa > 64) return null;
    return .{ .gqa = gqa, .nsg = @divTrunc(gqa + 7, 8), .rows = q[0] * q[2] };
}

fn splitSlotsWith(
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array,
    views: []DenseKVView,
    blocks: []const mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    adaptive_nsplit: bool,
) !?mlx.mlx_array {
    if (views.len == 0) return null;
    return if (views[0].hasQuantTriple())
        splitSlotsImpl(true, s, q_rope, views, blocks, ratio, attn_scale, adaptive_nsplit)
    else
        splitSlotsImpl(false, s, q_rope, views, blocks, ratio, attn_scale, adaptive_nsplit);
}

fn splitSlotsImpl(
    comptime quant: bool,
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array,
    views: []DenseKVView,
    blocks: []const mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    adaptive_nsplit: bool,
) !?mlx.mlx_array {
    const sparse = blocks.len != 0;
    if (!qsaBatchedSlotsEnabled()) return null;
    if (!qsaAttnKernelEnabled()) return null;
    if (!mlx.streamIsGpu(s)) return null;
    const limit = if (quant) attn_kernels.QSA_ATTN_SLOTS_MAX else attn_kernels.QSA_BF16_SLOTS_MAX;
    const qs = mlx.getShape(q_rope);
    if (qs.len != 4 or qs[0] < 2 or qs[0] > limit) return null;
    const n: usize = @intCast(qs[0]);
    const ql = qs[2];
    if (!qsaSparseAttnServes(quant, ql) or qs[3] != 256 or ratio <= 0) return null;
    if (mlx.mlx_array_dtype(q_rope) != .bfloat16) return null;
    if (views.len != n or (sparse and blocks.len != n)) return null;
    if (!sparse and ql >= FUSED256_MIN_Q_LEN) return null;
    if (quant and views[0].kv_cap <= 0) return null;
    const bits: u8 = if (quant) views[0].bits else 8;
    const gs: u32 = if (quant) views[0].group_size else 64;
    const sym_i8 = quant and views[0].scheme == .sym_i8;
    if (sym_i8 and (bits != 8 or gs != 16)) return null;
    const first_k = if (quant) (views[0].quantTriples() orelse return null).k_q else views[0].kArr();
    if (first_k.ctx == null) return null;
    if (!KVQuantConfig.supportedBits(bits) or gs == 0 or @rem(@as(u32, 256), gs) != 0 or gs % 8 != 0) return null;
    const kq0s = mlx.getShape(first_k);
    if (kq0s.len != 4) return null;
    const h_kv0 = kq0s[1];
    const geometry = slotsGeometry(qs, h_kv0, quant) orelse return null;
    // The key's q_shape[0] is the slot count; the solo key it embeds carries batch 1.
    const nsplit = if (adaptive_nsplit) qsaAttnNSplitFor(ql, h_kv0) else qsaAttnNSplit();
    const key = QsaAttnCfgKey{
        .q_shape = ShapeKey.from(qs),
        .h_kv = h_kv0,
        .dv = 256,
        .bits = bits,
        .gs = gs,
        .quant = quant,
        .sym_i8 = sym_i8,
        .sparse = sparse,
        .nsg = geometry.nsg,
        .nsgt = qsaAttnSimdgroups(geometry.rows, h_kv0, geometry.nsg, nsplit),
        .nsplit = nsplit,
        .bk = qsaAttnBk(),
        .ratio = ratio,
        .dtype = .bfloat16,
    };
    var arrays: [limit][6]mlx.mlx_array = undefined;
    var caps: [limit]c_int = undefined;
    for (views, 0..) |*v, i| {
        if (v.hasQuantTriple() != quant) return null;
        if (!quant) {
            const vk = v.kArr();
            const vv = v.vArr();
            if (vk.ctx == null or vv.ctx == null or mlx.mlx_array_ndim(vk) != 4) return null;
            arrays[i] = .{ vk, vk, vk, vv, vv, vv };
            caps[i] = mlx.getShape(vk)[2];
            continue;
        }
        if (v.scheme != views[0].scheme) return null;
        const t = v.quantTriples() orelse return null;
        if (t.k_q.ctx == null or t.k_scales.ctx == null or t.v_q.ctx == null or t.v_scales.ctx == null or v.bits != bits or v.group_size != gs or v.kv_cap <= 0) return null;
        if (sym_i8) {
            arrays[i] = .{ t.k_q, t.k_scales, t.k_scales, t.v_q, t.v_scales, t.v_scales };
        } else {
            if (t.k_biases.ctx == null or t.v_biases.ctx == null) return null;
            arrays[i] = t.asArray();
        }
        caps[i] = v.kv_cap;
    }
    const out = (try attn_kernels.splitKAttnBatchedDispatch(s, q_rope, blocks, arrays[0..n], caps[0..n], attn_scale, key)) orelse return null;
    if (qsa_attn_engaged_bits.take(8)) {
        log.info("[qsa-attn] engaged (slots={d} S={d} gqa={d} bk={d} nsplit={d})\n", .{ n, ql, geometry.gqa, key.bk, key.nsplit });
    }
    if (@import("build_options").test_seams) qsa_batched_slots_dispatches += 1;
    return out;
}

/// Leave a pair for the last launch instead of dispatching a singleton.
pub fn slotsChunk(remaining: usize) usize {
    return slotsChunkFor(remaining, true);
}

pub fn slotsChunkFor(remaining: usize, quant: bool) usize {
    const limit = if (quant) attn_kernels.QSA_ATTN_SLOTS_MAX else attn_kernels.QSA_BF16_SLOTS_MAX;
    return if (remaining == limit + 1) limit - 1 else @min(remaining, limit);
}

test "slotsChunk partitions 2 through 16 slots without singletons" {
    const expected = [_][]const usize{
        &.{2},            &.{3},            &.{4},
        &.{ 3, 2 },       &.{ 4, 2 },       &.{ 4, 3 },
        &.{ 4, 4 },       &.{ 4, 3, 2 },    &.{ 4, 4, 2 },
        &.{ 4, 4, 3 },    &.{ 4, 4, 4 },    &.{ 4, 4, 3, 2 },
        &.{ 4, 4, 4, 2 }, &.{ 4, 4, 4, 3 }, &.{ 4, 4, 4, 4 },
    };
    for (expected, 2..) |chunks, n| {
        var total: usize = 0;
        for (chunks) |want| {
            const size = slotsChunk(n - total);
            try std.testing.expect(size >= 2 and size <= 4);
            try std.testing.expectEqual(want, size);
            total += size;
        }
        try std.testing.expectEqual(n, total);
    }
}

pub fn qsaBatchedGatherAttn(
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array,
    views: []DenseKVView,
    blocks: []const mlx.mlx_array,
    masks: []const mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    out_arms: []QsaArm,
    budget: c_int,
) !mlx.mlx_array {
    return qsaBatchedGatherAttnWith(allocator, s, q_rope, views, blocks, masks, ratio, attn_scale, out_arms, budget, false, true);
}

pub fn qsaBatchedGatherAttnWith(
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    q_rope: mlx.mlx_array,
    views: []DenseKVView,
    blocks: []const mlx.mlx_array,
    masks: []const mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    out_arms: []QsaArm,
    budget: c_int,
    adaptive_nsplit: bool,
    allow_bf16_slots: bool,
) !mlx.mlx_array {
    const qs = mlx.getShape(q_rope);
    const n: usize = @intCast(qs[0]);
    const seq_len: c_int = qs[2];
    const h_count: c_int = qs[1];
    const hd: c_int = qs[3];
    if (views.len != n or blocks.len != n) return error.QsaBatchedGatherLen;
    if (masks.len != 0 and masks.len != n) return error.QsaBatchedGatherLen;
    if (out_arms.len != 0 and out_arms.len != n) return error.QsaBatchedGatherLen;
    const standin_sdpa = qwen4Standin().attn_sdpa;
    // Only homogeneous chunks share a launch. Crossing or mixed groups keep
    // each slot's own attention arm below.
    const all_blocks = for (blocks, 0..) |b, i| {
        if (b.ctx == null or (i < masks.len and masks[i].ctx != null)) break false;
    } else true;
    const all_past_budget = for (views) |*v| {
        if (budget > 0 and v.kShape()[2] - seq_len < budget + ratio - 1) break false;
    } else true;
    const all_dense = for (blocks, 0..) |b, i| {
        if (b.ctx != null or (i < masks.len and masks[i].ctx != null)) break false;
    } else seq_len < FUSED256_MIN_Q_LEN;
    const batchable = n >= 2 and (views[0].hasQuantTriple() or allow_bf16_slots) and qsaSparseAttnServes(views[0].hasQuantTriple(), seq_len) and (all_dense or (all_blocks and all_past_budget)) and !standin_sdpa and qsaBatchedSlotsEnabled();
    var local: [16]mlx.mlx_array = undefined;
    const outs = if (n <= local.len) local[0..n] else try allocator.alloc(mlx.mlx_array, n);
    defer if (n > local.len) allocator.free(outs);
    var built: usize = 0;
    errdefer for (outs[0..built]) |out| {
        _ = mlx.mlx_array_free(out);
    };
    var first: usize = 0;
    while (batchable and n - first >= 2) {
        const end = first + slotsChunkFor(n - first, views[first].hasQuantTriple());
        var chunk: mlx.mlx_array = .{};
        defer if (chunk.ctx != null) {
            _ = mlx.mlx_array_free(chunk);
        };
        if (end != n or first != 0) {
            chunk = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&chunk, q_rope, &.{ @intCast(first), 0, 0, 0 }, 4, &.{ @intCast(end), h_count, seq_len, hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        }
        const q = if (first == 0 and end == n) q_rope else chunk;
        const result = if (all_dense)
            try qsaDenseAttnBatchedWith(s, q, views[first..end], attn_scale, adaptive_nsplit)
        else
            try qsaBatchedSlotsAttn(s, q, views[first..end], blocks[first..end], ratio, attn_scale, adaptive_nsplit);
        const out = result orelse break;
        if (out_arms.len == n) @memset(out_arms[first..end], if (all_dense) .mask else switch (qsaWidthBucket(seq_len)) {
            0 => .decode_gather,
            1 => .verify_gather,
            else => .prefill_gather,
        });
        if (end == n and first == 0) return out;
        outs[built] = out;
        built += 1;
        first = end;
    }
    for (views[first..], blocks[first..], first..) |*kv_view, blk, i| {
        const oi = built;
        const slot_mask: mlx.mlx_array = if (i < masks.len) masks[i] else .{ .ctx = null };
        const i_c: c_int = @intCast(i);
        var q_slot = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_slot);
        try mlx.check(mlx.mlx_slice(
            &q_slot,
            q_rope,
            &[_]c_int{ i_c, 0, 0, 0 },
            4,
            &[_]c_int{ i_c + 1, h_count, seq_len, hd },
            4,
            &[_]c_int{ 1, 1, 1, 1 },
            4,
            s,
        ));
        var gathered: ?mlx.mlx_array = null;
        if (blk.ctx == null and slot_mask.ctx == null and seq_len < FUSED256_MIN_Q_LEN and (kv_view.hasQuantTriple() or allow_bf16_slots)) {
            if (try qsaDenseAttnWith(s, q_slot, kv_view, attn_scale, adaptive_nsplit)) |out| {
                outs[oi] = out;
                built += 1;
                if (out_arms.len == n) out_arms[i] = .mask;
                continue;
            }
        }
        const qsa_ok = blk.ctx != null and slot_mask.ctx == null and !standin_sdpa;
        if (qsa_ok and qsaSparseAttnServes(kv_view.hasQuantTriple(), seq_len)) {
            gathered = try qsaAlignedSparseAttnWith(s, q_slot, kv_view, blk, ratio, attn_scale, budget, adaptive_nsplit);
        }
        if (gathered == null and qsa_ok and seq_len == 1) {
            gathered = try qsaDecodeGatherAttn(s, q_slot, kv_view, blk, ratio, attn_scale);
        }
        if (gathered == null and qsa_ok and seq_len >= 2 and seq_len < FUSED256_MIN_Q_LEN) {
            gathered = try qsaVerifyGatherAttn(s, q_slot, kv_view, blk, ratio, attn_scale);
        }
        if (gathered == null and qsa_ok and seq_len >= FUSED256_MIN_Q_LEN and kv_view.hasQuantTriple()) {
            const h_kv = kv_view.kShape()[1];
            const gqa: c_int = if (h_kv > 0) @divTrunc(mlx.getShape(q_slot)[1], h_kv) else 0;
            gathered = if (qsaPackedGatherServesView(kv_view, gqa, seq_len, kv_view.kShape()[2], mlx.getShape(blk)[2], ratio))
                try gatherQsa256Packed(s, q_slot, kv_view, attn_scale, blk, ratio)
            else blk: {
                try kv_view.dense(s);
                break :blk try gatherQsa256(s, q_slot, kv_view.kArr(), kv_view.vArr(), attn_scale, blk, ratio);
            };
        }
        if (gathered) |g| {
            outs[oi] = g;
            built += 1;
            if (out_arms.len == n) out_arms[i] = switch (qsaWidthBucket(seq_len)) {
                0 => .decode_gather,
                1 => .verify_gather,
                else => .prefill_gather,
            };
            continue;
        }
        // The mask and causal arms read the whole dense range.
        try kv_view.dense(s);
        var mask_tmp: mlx.mlx_array = .{ .ctx = null };
        defer if (mask_tmp.ctx != null) {
            _ = mlx.mlx_array_free(mask_tmp);
        };
        const mask: mlx.mlx_array = if (slot_mask.ctx != null) slot_mask else if (blk.ctx != null) blk: {
            mask_tmp = try qsaMaskFromBlocks(s, blk, mlx.getShape(kv_view.kArr())[2], ratio);
            break :blk mask_tmp;
        } else .{ .ctx = null };
        outs[oi] = mlx.mlx_array_new();
        built += 1;
        if (out_arms.len == n) out_arms[i] = .mask;
        if (mask.ctx != null) {
            if (try fusedSdpa256Masked(s, q_slot, kv_view.kArr(), kv_view.vArr(), attn_scale, mask)) |fused| {
                _ = mlx.mlx_array_free(outs[oi]);
                outs[oi] = fused;
            } else if (try splitMaskedSdpa256(s, q_slot, kv_view.kArr(), kv_view.vArr(), attn_scale, mask)) |split_out| {
                _ = mlx.mlx_array_free(outs[oi]);
                outs[oi] = split_out;
            } else {
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&outs[oi], q_slot, kv_view.kArr(), kv_view.vArr(), attn_scale, "array", mask, .{ .ctx = null }, false, s));
            }
        } else {
            if (try splitCausalSdpa(s, q_slot, kv_view.kArr(), kv_view.vArr(), attn_scale)) |split_out| {
                _ = mlx.mlx_array_free(outs[oi]);
                outs[oi] = split_out;
            } else {
                const none = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(none);
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&outs[oi], q_slot, kv_view.kArr(), kv_view.vArr(), attn_scale, "causal", none, .{ .ctx = null }, sdpaForceFused(q_slot, kv_view.kArr()), s));
            }
        }
    }
    const vec = mlx.mlx_vector_array_new_data(outs.ptr, built);
    defer _ = mlx.mlx_vector_array_free(vec);
    var stacked = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(stacked);
    try mlx.check(mlx.mlx_concatenate_axis(&stacked, vec, 0, s));
    var fi: usize = 0;
    while (fi < built) : (fi += 1) _ = mlx.mlx_array_free(outs[fi]);
    return stacked;
}

/// Two bf16 ulps at the reference's own scale.
pub fn attn256UlpBar(ref: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    const m = try attn256MaxAbs(ref, s);
    return 2.0 * m * 0.00390625 + 1.0e-6;
}

/// Cosine of two attention outputs. A max-abs bar alone cannot see a uniform
/// scale error (a dropped or double-counted key shifts every row a little),
/// so the gather parity tests assert BOTH.
pub fn attn256Cosine(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    var a_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_c);
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&a_c, a, false, s));
    try mlx.check(mlx.mlx_contiguous(&b_c, b, false, s));
    var a32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a32);
    var b32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b32);
    try mlx.check(mlx.mlx_astype(&a32, a_c, .float32, s));
    try mlx.check(mlx.mlx_astype(&b32, b_c, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a32));
    try mlx.check(mlx.mlx_array_eval(b32));
    const ad = mlx.mlx_array_data_float32(a32) orelse return error.InvalidDtype;
    const bd = mlx.mlx_array_data_float32(b32) orelse return error.InvalidDtype;
    const n = mlx.mlx_array_size(a32);
    if (n != mlx.mlx_array_size(b32)) return error.ShapeMismatch;
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (0..n) |i| {
        dot += @as(f64, ad[i]) * @as(f64, bd[i]);
        na += @as(f64, ad[i]) * @as(f64, ad[i]);
        nb += @as(f64, bd[i]) * @as(f64, bd[i]);
    }
    if (na == 0 or nb == 0) return error.ZeroNorm;
    return @floatCast(dot / (@sqrt(na) * @sqrt(nb)));
}

pub fn qsaBoostLastTileK(
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    blocks: mlx.mlx_array,
    ratio: c_int,
    stream: mlx.mlx_stream,
) !mlx.mlx_array {
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const bs = mlx.getShape(blocks);
    const Hq = qs[1];
    const qL = qs[2];
    const hd = qs[3];
    const Hk = ks[1];
    const kL = ks[2];
    const kb = bs[2];
    const gqa: c_int = @divTrunc(Hq, Hk);
    var qc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qc);
    var kc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kc);
    try mlx.check(mlx.mlx_contiguous(&qc, q, false, stream));
    try mlx.check(mlx.mlx_contiguous(&kc, k, false, stream));
    var q32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q32);
    var k32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k32);
    try mlx.check(mlx.mlx_astype(&q32, qc, .float32, stream));
    try mlx.check(mlx.mlx_astype(&k32, kc, .float32, stream));
    try mlx.check(mlx.mlx_array_eval(q32));
    try mlx.check(mlx.mlx_array_eval(k32));
    try mlx.check(mlx.mlx_array_eval(blocks));
    const qp = mlx.mlx_array_data_float32(q32) orelse return error.InvalidDtype;
    const kp = mlx.mlx_array_data_float32(k32) orelse return error.InvalidDtype;
    const bp = mlx.mlx_array_data_int32(blocks) orelse return error.InvalidDtype;
    const nq: usize = @intCast(qL);
    const nkv: usize = @intCast(kL);
    const nd: usize = @intCast(hd);
    const nkb: usize = @intCast(kb);
    const nhk: usize = @intCast(Hk);
    const buf = try std.testing.allocator.alloc(f32, nhk * nkv * nd);
    defer std.testing.allocator.free(buf);
    @memcpy(buf, kp[0 .. nhk * nkv * nd]);
    const bk_tile: c_int = 32;
    for (0..nq) |si| {
        const p: c_int = kL - qL + @as(c_int, @intCast(si));
        const L = qsaGatherRowL(p, kb, ratio);
        const t0: c_int = L - @min(bk_tile, L);
        const row = bp[si * nkb .. si * nkb + nkb];
        var hk: usize = 0;
        while (hk < nhk) : (hk += 1) {
            const h: usize = hk * @as(usize, @intCast(gqa));
            const qbase = (h * nq + si) * nd;
            var vi: c_int = t0;
            while (vi < L) : (vi += 1) {
                const pos: usize = @intCast(qsaGatherRowPos(row, vi, p, kb, ratio));
                const kbase = (hk * nkv + pos) * nd;
                for (0..nd) |d| buf[kbase + d] += 40.0 * qp[qbase + d];
            }
        }
    }
    const kshape = [_]c_int{ 1, Hk, kL, hd };
    const k_host = try mlx.newData(buf.ptr, &kshape, .float32);
    defer _ = mlx.mlx_array_free(k_host);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, k_host, .bfloat16, stream));
    return out;
}

/// Host `[S, kb]` block selection in the shape `qsaSelectBlocks` hands the
/// gatherer: ascending VISIBLE block ids per row, `INT_MAX` past the count.
pub fn qsaVerifyBlocksHost(alloc: std.mem.Allocator, rnd: std.Random, seq_len: c_int, kv: c_int, kb: c_int, ratio: c_int) ![]i32 {
    const su: usize = @intCast(seq_len);
    const kbu: usize = @intCast(kb);
    const nb: c_int = @divTrunc(kv, ratio);
    const out = try alloc.alloc(i32, su * kbu);
    errdefer alloc.free(out);
    const picked = try alloc.alloc(bool, @intCast(nb + 1));
    defer alloc.free(picked);
    for (0..su) |i| {
        const p: c_int = kv - seq_len + @as(c_int, @intCast(i));
        const complete: c_int = @min(@divTrunc(p + 1, ratio), nb);
        const count: c_int = @min(complete, kb);
        @memset(picked, false);
        var n: c_int = 0;
        while (n < count) {
            const b = rnd.uintLessThan(usize, @intCast(complete));
            if (picked[b]) continue;
            picked[b] = true;
            n += 1;
        }
        var w: usize = 0;
        for (0..@intCast(complete)) |b| if (picked[b]) {
            out[i * kbu + w] = @intCast(b);
            w += 1;
        };
        while (w < kbu) : (w += 1) out[i * kbu + w] = std.math.maxInt(i32);
    }
    return out;
}

/// Brute-force `[S, kv]` visibility — the contract `qsaMaskFromBlockSel`
/// implements: the row's selected blocks' tokens ∪ its own incomplete tail
/// (tokens at/after `ratio * floor((p+1)/ratio)`), ∧ causal.
fn qsaVerifyDenseHost(alloc: std.mem.Allocator, blocks: []const i32, seq_len: c_int, kb: c_int, kv: c_int, ratio: c_int) ![]bool {
    const su: usize = @intCast(seq_len);
    const kvu: usize = @intCast(kv);
    const kbu: usize = @intCast(kb);
    const nb: c_int = @divTrunc(kv, ratio);
    const out = try alloc.alloc(bool, su * kvu);
    errdefer alloc.free(out);
    @memset(out, false);
    for (0..su) |i| {
        const p: c_int = kv - seq_len + @as(c_int, @intCast(i));
        const ts: c_int = @divTrunc(p + 1, ratio) * ratio;
        for (0..kvu) |t| {
            const ti: c_int = @intCast(t);
            if (ti > p) continue;
            if (ti >= ts) {
                out[i * kvu + t] = true;
                continue;
            }
            if (ti >= nb * ratio) continue;
            const b: i32 = @intCast(@divTrunc(ti, ratio));
            for (0..kbu) |c| {
                if (blocks[i * kbu + c] == b) {
                    out[i * kvu + t] = true;
                    break;
                }
            }
        }
    }
    return out;
}

/// Build a KVCache whose view is a strided slice of a larger capacity buffer (the shape the serving path hands the kernel).
pub fn qsaAttnCacheFixture(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    k_dense: mlx.mlx_array,
    v_dense: mlx.mlx_array,
    kv: c_int,
    split: c_int,
    cfg: kv_quant.KVQuantConfig,
    cache: *KVCache,
) !DenseKVView {
    _ = alloc;
    // The fixture is a request whose last row is the `kv`-th.
    cache.bound(@intCast(kv));
    const st = [_]c_int{ 1, 1, 1, 1 };
    var k0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k0);
    var v0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v0);
    const ks = mlx.getShape(k_dense);
    try mlx.check(mlx.mlx_slice(&k0, k_dense, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ ks[0], ks[1], split, ks[3] }, 4, &st, 4, s));
    try mlx.check(mlx.mlx_slice(&v0, v_dense, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ ks[0], ks[1], split, ks[3] }, 4, &st, 4, s));
    var first = try cache.update(0, k0, v0, s, 0);
    first.deinit();
    var k1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k1);
    var v1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v1);
    try mlx.check(mlx.mlx_slice(&k1, k_dense, &[_]c_int{ 0, 0, split, 0 }, 4, &[_]c_int{ ks[0], ks[1], kv, ks[3] }, 4, &st, 4, s));
    try mlx.check(mlx.mlx_slice(&v1, v_dense, &[_]c_int{ 0, 0, split, 0 }, 4, &[_]c_int{ ks[0], ks[1], kv, ks[3] }, 4, &st, 4, s));
    _ = cfg;
    return try cache.update(0, k1, v1, s, 0);
}

fn qsaIdentityServingArm(s: mlx.mlx_stream, q: mlx.mlx_array, view: *const DenseKVView, blocks: mlx.mlx_array) !mlx.mlx_array {
    if (try qsaSparseAttn(s, q, view, blocks, 4, 1.0 / 16.0)) |out| return out;
    if (mlx.getShape(q)[2] == 1) return (try qsaDecodeGatherAttn(s, q, view, blocks, 4, 1.0 / 16.0)) orelse error.QsaTickDeclined;
    return (try qsaVerifyGatherAttn(s, q, view, blocks, 4, 1.0 / 16.0)) orelse error.QsaVerifyDeclined;
}

test "qsa verify gather floor: dense KV 32768, quantized 16384, override wins" {
    const prev_o = qsa_verify_gather_min_kv_override;
    defer qsa_verify_gather_min_kv_override = prev_o;
    qsa_verify_gather_min_kv_override = null;
    try std.testing.expectEqual(@as(c_int, 32768), qsaVerifyGatherMinKvFor(false));
    try std.testing.expectEqual(@as(c_int, 16384), qsaVerifyGatherMinKvFor(true));
    qsa_verify_gather_min_kv_override = 4096;
    try std.testing.expectEqual(@as(c_int, 4096), qsaVerifyGatherMinKvFor(false));
    try std.testing.expectEqual(@as(c_int, 4096), qsaVerifyGatherMinKvFor(true));
}

test "qsa decode gather: take-then-dequantize equals dequantize-then-take" {
    // The subset-dequant primitive the decode gatherer is built on: per-token
    // groups along D make the T axis independent, so gathering rows before or
    // after dequantization must agree bitwise. Production-like sizes (T=256,
    // take 64 scattered rows).
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xdec0de);
    const rnd = prng.random();
    const dense = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, 256, 64 }, s);
    defer _ = mlx.mlx_array_free(dense);
    var qq = try kv_quant.quantizeAffine(s, dense, 32, 4);
    defer qq.deinit();
    const n_take = 64;
    const idx_host = blk: {
        var tmp: [n_take]i32 = undefined;
        var i: usize = 0;
        while (i < n_take) : (i += 1) tmp[i] = @intCast((i * 37 + 11) % 256);
        break :blk tmp;
    };
    const idx_sh = [_]c_int{n_take};
    const idx_i32 = mlx.mlx_array_new_data(&idx_host, &idx_sh, 1, .int32);
    defer _ = mlx.mlx_array_free(idx_i32);
    // take_axis wants unsigned indices; every id is >= 0 by construction.
    var idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx);
    try mlx.check(mlx.mlx_astype(&idx, idx_i32, .uint32, s));
    // take-then-dequantize, through the same contiguous helper the decode
    // gatherer uses (dequantize misreads strided take views).
    const tq = try takeContig(s, qq.q, idx, 2);
    defer _ = mlx.mlx_array_free(tq);
    const ts = try takeContig(s, qq.scales, idx, 2);
    defer _ = mlx.mlx_array_free(ts);
    const tb = try takeContig(s, qq.biases, idx, 2);
    defer _ = mlx.mlx_array_free(tb);
    // Exact check of the taken packed words against the source rows they
    // name (u32 — float32 cannot distinguish large packed words; raw pointer
    // walks go through mlx_contiguous first since a take result need not lay
    // out densely). This pins the +0-materializer footgun below: an add of a
    // strided take view reads back wrong, so takeContig uses mlx_contiguous.
    {
        var takenc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(takenc);
        try mlx.check(mlx.mlx_contiguous(&takenc, tq, false, s));
        const evx = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(evx);
        _ = mlx.mlx_vector_array_append_value(evx, takenc);
        _ = mlx.mlx_vector_array_append_value(evx, qq.q);
        try mlx.check(mlx.mlx_eval(evx));
        const td = mlx.mlx_array_data_uint32(takenc) orelse return error.TestUnexpectedNullData;
        const qd = mlx.mlx_array_data_uint32(qq.q) orelse return error.TestUnexpectedNullData;
        var bad: usize = 0;
        for (0..2) |h| {
            for (0..n_take) |i| {
                const src_row: usize = @intCast(idx_host[i]);
                for (0..8) |w| {
                    if (td[(h * n_take + i) * 8 + w] != qd[(h * 256 + src_row) * 8 + w]) bad += 1;
                }
            }
        }
        try std.testing.expectEqual(@as(usize, 0), bad);
    }
    const sub = try kv_quant.dequantizeAffine(s, tq, ts, tb, 32, 4);
    defer _ = mlx.mlx_array_free(sub);
    const full = try kv_quant.dequantizeAffine(s, qq.q, qq.scales, qq.biases, 32, 4);
    defer _ = mlx.mlx_array_free(full);
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_take_axis(&want, full, idx, 2, s));
    // Compare through explicit contiguous copies on BOTH sides: the shared
    // comparator's +0 materializer may itself misread the strided take view.
    var subc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(subc);
    try mlx.check(mlx.mlx_contiguous(&subc, sub, false, s));
    var wantc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wantc);
    try mlx.check(mlx.mlx_contiguous(&wantc, want, false, s));
    const diff = try maxAbsDiffF32(subc, wantc, s);
    errdefer std.debug.print("[qsa-take-dequant] max abs diff {d}\n", .{diff});
    try std.testing.expectEqual(@as(f32, 0), diff);
}

test "qsa decode gather: subset SDPA matches masked full SDPA at decode width" {
    // End-to-end parity for `qsaDecodeGatherAttn` on synthetic geometry:
    // same selection + tail, ascending order, causal-visible by construction.
    // Remaining deltas are kernel tiling order only.
    const s = mlx.gpuStream();
    qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = null;
    var prng = std.Random.DefaultPrng.init(0x60d31);
    const rnd = prng.random();
    const kL: c_int = 50;
    const kb: c_int = 3;
    const ratio: c_int = 4;
    const q_shape = [_]c_int{ 1, 4, 1, 64 };
    const kv_shape = [_]c_int{ 1, 2, kL, 64 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const k_dense = try testRandWeightBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(k_dense);
    const v_dense = try testRandWeightBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(v_dense);
    var fx = try QsaBlockFixture.build(rnd, 1, kL, kb, ratio);
    defer fx.deinit();
    const scale: f32 = 1.0 / 8.0;

    // Quant path: the view carries affine 4-bit triples AND dense arrays.
    var kq = try kv_quant.quantizeAffine(s, k_dense, 32, 4);
    defer kq.deinit();
    var vq = try kv_quant.quantizeAffine(s, v_dense, 32, 4);
    defer vq.deinit();
    var view = DenseKVView{
        .storage = .{ .deferred_affine = .{
            .triples = .{
                .k_q = kq.q,
                .k_scales = kq.scales,
                .k_biases = kq.biases,
                .v_q = vq.q,
                .v_scales = vq.scales,
                .v_biases = vq.biases,
            },
            .dense = .{ .k = k_dense, .v = v_dense },
            .owns_dense = false,
        } },
        .scheme = .affine,
        .bits = 4,
        .group_size = 32,
    };
    const got = (try qsaDecodeGatherAttn(s, q, &view, fx.blocks, ratio, scale)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(got);
    // Reference: masked SDPA over the dense dequantized full KV (what the
    // mask arm computes, up to its own kernel tiling).
    const dk_full = try kv_quant.dequantizeAffine(s, kq.q, kq.scales, kq.biases, 32, 4);
    defer _ = mlx.mlx_array_free(dk_full);
    const dv_full = try kv_quant.dequantizeAffine(s, vq.q, vq.scales, vq.biases, 32, 4);
    defer _ = mlx.mlx_array_free(dv_full);
    const ref = try attn256Reference(q, dk_full, dv_full, scale, "array", fx.mask, s);
    defer _ = mlx.mlx_array_free(ref);
    const diff = try attn256MaxDiff(got, ref, s);
    errdefer std.debug.print("[qsa-decode-gather] quant path max diff {d:.6}\n", .{diff});
    try std.testing.expect(diff < 0.01);

    // Dense path (no triple): same answer off the dense rows.
    var dview = DenseKVView.borrowed(k_dense, v_dense);
    const got_dense = (try qsaDecodeGatherAttn(s, q, &dview, fx.blocks, ratio, scale)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(got_dense);
    const ref_dense = try attn256Reference(q, k_dense, v_dense, scale, "array", fx.mask, s);
    defer _ = mlx.mlx_array_free(ref_dense);
    const diff_dense = try attn256MaxDiff(got_dense, ref_dense, s);
    errdefer std.debug.print("[qsa-decode-gather] dense path max diff {d:.6}\n", .{diff_dense});
    try std.testing.expect(diff_dense < 0.01);

    // Kill switch + wrong-dtype blocks decline to the mask arm.
    qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = false;
    try std.testing.expect((try qsaDecodeGatherAttn(s, q, &view, fx.blocks, ratio, scale)) == null);
}

test "qsa batched gather S=2 and S=4: N=1 is byte-identical to solo verify, N=2 matches per-slot solos" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    qsaVerifyGatherOverridePtr().* = true;
    defer qsaVerifyGatherOverridePtr().* = null;
    qsa_verify_gather_min_kv_override = 16;
    defer qsa_verify_gather_min_kv_override = null;
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = null;
    var prng = std.Random.DefaultPrng.init(0xc0de);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const kb: c_int = 3;
    const hq: c_int = 4;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const scale: f32 = 1.0 / 16.0;
    const kL0: c_int = 96;
    const kL1: c_int = 80;
    for ([_]c_int{ 2, 4 }) |seq| {
        const q0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, seq, hd }, s);
        defer _ = mlx.mlx_array_free(q0);
        const q1 = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, seq, hd }, s);
        defer _ = mlx.mlx_array_free(q1);
        const k0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL0, hd }, s);
        defer _ = mlx.mlx_array_free(k0);
        const v0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL0, hd }, s);
        defer _ = mlx.mlx_array_free(v0);
        const k1 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL1, hd }, s);
        defer _ = mlx.mlx_array_free(k1);
        const v1 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kL1, hd }, s);
        defer _ = mlx.mlx_array_free(v1);
        var fx0 = try QsaBlockFixture.build(rnd, seq, kL0, kb, ratio);
        defer fx0.deinit();
        var fx1 = try QsaBlockFixture.build(rnd, seq, kL1, kb, ratio);
        defer fx1.deinit();
        const view0 = DenseKVView.borrowed(k0, v0);
        const view1 = DenseKVView.borrowed(k1, v1);
        const solo0 = (try qsaSparseAttn(s, q0, &view0, fx0.blocks, ratio, scale)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(solo0);
        var one_view = [_]DenseKVView{view0};
        const bat1 = try qsaBatchedGatherAttn(ta, s, q0, &one_view, &.{fx0.blocks}, &.{}, ratio, scale, &.{}, 0);
        defer _ = mlx.mlx_array_free(bat1);
        try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(bat1, solo0, s));

        var q_n2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_n2);
        const qparts = [_]mlx.mlx_array{ q0, q1 };
        const qvec = mlx.mlx_vector_array_new_data(&qparts, 2);
        defer _ = mlx.mlx_vector_array_free(qvec);
        try mlx.check(mlx.mlx_concatenate_axis(&q_n2, qvec, 0, s));
        var views = [_]DenseKVView{ view0, view1 };
        const blks = [_]mlx.mlx_array{ fx0.blocks, fx1.blocks };
        const bat2 = try qsaBatchedGatherAttn(ta, s, q_n2, &views, &blks, &.{}, ratio, scale, &.{}, 0);
        defer _ = mlx.mlx_array_free(bat2);
        const solo1 = (try qsaSparseAttn(s, q1, &view1, fx1.blocks, ratio, scale)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(solo1);
        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        const wparts = [_]mlx.mlx_array{ solo0, solo1 };
        const wvec = mlx.mlx_vector_array_new_data(&wparts, 2);
        defer _ = mlx.mlx_vector_array_free(wvec);
        try mlx.check(mlx.mlx_concatenate_axis(&want, wvec, 0, s));
        try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(bat2, want, s));
    }
}

test "qsa batched slots S=1: one slots launch is byte-identical to per-slot sparse solos (gqa 8 and 12)" {
    // The multi-slot split-K launch (#1677): 2 slots at S=1 over quantized caches
    // with DIFFERENT kv lengths and buffer capacities (capacity > length exercises
    // the `meta` stride derivation). Each slot's rows run the same tiles/splits as
    // its solo dispatch, so the batched output must equal the stacked solos bit for
    // bit — at both production geometries (qwen4_moe gqa=8: 16 q / 2 kv heads;
    // qwen4_exp gqa=12: 24 q / 2 kv heads).
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    qsa_batched_slots_override = true;
    defer qsa_batched_slots_override = null;
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = null;
    var prng = std.Random.DefaultPrng.init(0x51a75);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const kb: c_int = 5;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const scale: f32 = 1.0 / 16.0;
    const geoms = [_]struct { hq: c_int, n: usize, bits: u8, eval_slices: bool, label: []const u8 }{
        .{ .hq = 16, .n = 2, .bits = 8, .eval_slices = true, .label = "qwen4_moe gqa=8 n=2 8b" },
        .{ .hq = 24, .n = 2, .bits = 8, .eval_slices = true, .label = "qwen4_exp gqa=12 n=2 8b" },
        .{ .hq = 16, .n = 3, .bits = 6, .eval_slices = false, .label = "qwen4_moe gqa=8 n=3 6b lazy" },
        .{ .hq = 24, .n = 4, .bits = 4, .eval_slices = true, .label = "qwen4_exp gqa=12 n=4 4b" },
    };
    const all_caps = [_]c_int{ 384, 320, 448, 352 };
    const all_kvs = [_]c_int{ 300, 257, 333, 289 };
    for (geoms) |g| {
        const hq = g.hq;
        const n = g.n;
        var qs: [4]mlx.mlx_array = undefined;
        var views: [4]DenseKVView = undefined;
        var quants: [4]struct { kq: kv_quant.QuantizedKV, vq: kv_quant.QuantizedKV } = undefined;
        var fxs: [4]QsaBlockFixture = undefined;
        var dense_kv: [4]struct { k: mlx.mlx_array, v: mlx.mlx_array } = undefined;
        for (0..n) |i| {
            qs[i] = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, 1, hd }, s);
            const kfull = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, all_caps[i], hd }, s);
            defer _ = mlx.mlx_array_free(kfull);
            const vfull = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, all_caps[i], hd }, s);
            defer _ = mlx.mlx_array_free(vfull);
            var kslice = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&kslice, kfull, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, all_kvs[i], hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            var vslice = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&vslice, vfull, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, all_kvs[i], hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            // Quantize and materialize the full-capacity buffer before slicing to the
            // live length so the slice preserves the true pre-allocated capacity stride
            // (matching production KVCache buffers).
            var kq_full = try kv_quant.quantizeAffine(s, kfull, 64, g.bits);
            defer kq_full.deinit();
            var vq_full = try kv_quant.quantizeAffine(s, vfull, 64, g.bits);
            defer vq_full.deinit();
            for ([_]mlx.mlx_array{ kq_full.q, kq_full.scales, kq_full.biases, vq_full.q, vq_full.scales, vq_full.biases }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
            quants[i].kq = .{
                .q = try sliceKv(s, kq_full.q, all_kvs[i]),
                .scales = try sliceKv(s, kq_full.scales, all_kvs[i]),
                .biases = try sliceKv(s, kq_full.biases, all_kvs[i]),
            };
            quants[i].vq = .{
                .q = try sliceKv(s, vq_full.q, all_kvs[i]),
                .scales = try sliceKv(s, vq_full.scales, all_kvs[i]),
                .biases = try sliceKv(s, vq_full.biases, all_kvs[i]),
            };
            if (g.eval_slices) {
                for ([_]mlx.mlx_array{ quants[i].kq.q, quants[i].kq.scales, quants[i].kq.biases, quants[i].vq.q, quants[i].vq.scales, quants[i].vq.biases }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
            }
            dense_kv[i].k = kslice;
            dense_kv[i].v = vslice;
        }
        defer for (0..n) |i| {
            _ = mlx.mlx_array_free(qs[i]);
            quants[i].kq.deinit();
            quants[i].vq.deinit();
            _ = mlx.mlx_array_free(dense_kv[i].k);
            _ = mlx.mlx_array_free(dense_kv[i].v);
        };
        for (0..n) |i| {
            fxs[i] = try QsaBlockFixture.build(rnd, 1, all_kvs[i], kb, ratio);
            views[i] = .{
                .storage = .{ .deferred_affine = .{
                    .triples = .{
                        .k_q = quants[i].kq.q,
                        .k_scales = quants[i].kq.scales,
                        .k_biases = quants[i].kq.biases,
                        .v_q = quants[i].vq.q,
                        .v_scales = quants[i].vq.scales,
                        .v_biases = quants[i].vq.biases,
                    },
                    .dense = .{ .k = dense_kv[i].k, .v = dense_kv[i].v },
                    .owns_dense = false,
                } },
                .kv_cap = all_caps[i],
                .scheme = .affine,
                .bits = g.bits,
                .group_size = 64,
            };
        }
        defer for (0..n) |i| fxs[i].deinit();

        // One batched step BEFORE solo eval (so the lazy case exercises unevaluated slices).
        var q_bat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_bat);
        const qvec = mlx.mlx_vector_array_new_data(&qs, n);
        defer _ = mlx.mlx_vector_array_free(qvec);
        try mlx.check(mlx.mlx_concatenate_axis(&q_bat, qvec, 0, s));
        var blks: [4]mlx.mlx_array = undefined;
        for (0..n) |i| blks[i] = fxs[i].blocks;
        // Call `qsaBatchedSlotsAttn` directly so a silent fallback to per-slot solo can never mask a failure.
        const bat = (try qsaBatchedSlotsAttn(s, q_bat, views[0..n], blks[0..n], ratio, scale, false)) orelse return error.SlotsDeclined;
        defer _ = mlx.mlx_array_free(bat);
        try mlx.check(mlx.mlx_array_eval(bat));
        if (n == 2) {
            var arms: [2]QsaArm = undefined;
            const via_gather = try qsaBatchedGatherAttn(ta, s, q_bat, views[0..2], blks[0..2], &.{}, ratio, scale, &arms, 0);
            defer _ = mlx.mlx_array_free(via_gather);
            try std.testing.expectEqual(QsaArm.decode_gather, arms[0]);
            try std.testing.expectEqual(QsaArm.decode_gather, arms[1]);
            try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(via_gather, bat, s));
        }

        // Solo reference per slot (the fused sparse arm over its own triples).
        var solos: [4]mlx.mlx_array = undefined;
        for (0..n) |i| {
            solos[i] = (try qsaSparseAttn(s, qs[i], &views[i], fxs[i].blocks, ratio, scale)) orelse return error.SlotsDeclined;
        }
        defer for (solos[0..n]) |a| {
            _ = mlx.mlx_array_free(a);
        };

        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        const wvec = mlx.mlx_vector_array_new_data(&solos, n);
        defer _ = mlx.mlx_vector_array_free(wvec);
        try mlx.check(mlx.mlx_concatenate_axis(&want, wvec, 0, s));
        const diff = try attn256MaxDiff(bat, want, s);
        errdefer std.debug.print("[qsa-batched-slots] {s} max diff {d}\n", .{ g.label, diff });
        try std.testing.expectEqual(@as(f32, 0), diff);
    }
}

test "qsa batched slots verify qL=2..4: one slots launch is byte-identical to per-slot sparse solos" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    qsa_batched_slots_override = true;
    defer qsa_batched_slots_override = null;
    qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = true;
    defer qwen4_qsa_gather.qsaBatchedGatherOverridePtr().* = null;
    var prng = std.Random.DefaultPrng.init(0x51a76);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const kb: c_int = 5;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const scale: f32 = 1.0 / 16.0;
    const geoms = [_]struct { hq: c_int, n: usize, ql: c_int, bits: u8, eval_slices: bool, label: []const u8 }{
        .{ .hq = 16, .n = 2, .ql = 2, .bits = 8, .eval_slices = true, .label = "qwen4_moe gqa=8 n=2 qL=2 8b" },
        .{ .hq = 16, .n = 4, .ql = 3, .bits = 8, .eval_slices = true, .label = "qwen4_moe gqa=8 n=4 qL=3 8b" },
        .{ .hq = 24, .n = 3, .ql = 4, .bits = 6, .eval_slices = false, .label = "qwen4_exp gqa=12 n=3 qL=4 6b lazy" },
        .{ .hq = 24, .n = 4, .ql = 4, .bits = 4, .eval_slices = true, .label = "qwen4_exp gqa=12 n=4 qL=4 4b" },
    };
    const all_caps = [_]c_int{ 384, 320, 448, 352 };
    const all_kvs = [_]c_int{ 300, 257, 333, 289 };
    for (geoms) |g| {
        const hq = g.hq;
        const n = g.n;
        const ql = g.ql;
        var qs: [4]mlx.mlx_array = undefined;
        var views: [4]DenseKVView = undefined;
        var quants: [4]struct { kq: kv_quant.QuantizedKV, vq: kv_quant.QuantizedKV } = undefined;
        var fxs: [4]QsaBlockFixture = undefined;
        var dense_kv: [4]struct { k: mlx.mlx_array, v: mlx.mlx_array } = undefined;
        for (0..n) |i| {
            qs[i] = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, ql, hd }, s);
            const kfull = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, all_caps[i], hd }, s);
            defer _ = mlx.mlx_array_free(kfull);
            const vfull = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, all_caps[i], hd }, s);
            defer _ = mlx.mlx_array_free(vfull);
            var kslice = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&kslice, kfull, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, all_kvs[i], hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            var vslice = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&vslice, vfull, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, hkv, all_kvs[i], hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            var kq_full = try kv_quant.quantizeAffine(s, kfull, 64, g.bits);
            defer kq_full.deinit();
            var vq_full = try kv_quant.quantizeAffine(s, vfull, 64, g.bits);
            defer vq_full.deinit();
            for ([_]mlx.mlx_array{ kq_full.q, kq_full.scales, kq_full.biases, vq_full.q, vq_full.scales, vq_full.biases }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
            quants[i].kq = .{
                .q = try sliceKv(s, kq_full.q, all_kvs[i]),
                .scales = try sliceKv(s, kq_full.scales, all_kvs[i]),
                .biases = try sliceKv(s, kq_full.biases, all_kvs[i]),
            };
            quants[i].vq = .{
                .q = try sliceKv(s, vq_full.q, all_kvs[i]),
                .scales = try sliceKv(s, vq_full.scales, all_kvs[i]),
                .biases = try sliceKv(s, vq_full.biases, all_kvs[i]),
            };
            if (g.eval_slices) {
                for ([_]mlx.mlx_array{ quants[i].kq.q, quants[i].kq.scales, quants[i].kq.biases, quants[i].vq.q, quants[i].vq.scales, quants[i].vq.biases }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
            }
            dense_kv[i].k = kslice;
            dense_kv[i].v = vslice;
        }
        defer for (0..n) |i| {
            _ = mlx.mlx_array_free(qs[i]);
            quants[i].kq.deinit();
            quants[i].vq.deinit();
            _ = mlx.mlx_array_free(dense_kv[i].k);
            _ = mlx.mlx_array_free(dense_kv[i].v);
        };
        for (0..n) |i| {
            fxs[i] = try QsaBlockFixture.build(rnd, ql, all_kvs[i], kb, ratio);
            views[i] = .{
                .storage = .{ .deferred_affine = .{
                    .triples = .{
                        .k_q = quants[i].kq.q,
                        .k_scales = quants[i].kq.scales,
                        .k_biases = quants[i].kq.biases,
                        .v_q = quants[i].vq.q,
                        .v_scales = quants[i].vq.scales,
                        .v_biases = quants[i].vq.biases,
                    },
                    .dense = .{ .k = dense_kv[i].k, .v = dense_kv[i].v },
                    .owns_dense = false,
                } },
                .kv_cap = all_caps[i],
                .scheme = .affine,
                .bits = g.bits,
                .group_size = 64,
            };
        }
        defer for (0..n) |i| fxs[i].deinit();

        var q_bat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_bat);
        const qvec = mlx.mlx_vector_array_new_data(&qs, n);
        defer _ = mlx.mlx_vector_array_free(qvec);
        try mlx.check(mlx.mlx_concatenate_axis(&q_bat, qvec, 0, s));
        var blks: [4]mlx.mlx_array = undefined;
        for (0..n) |i| blks[i] = fxs[i].blocks;
        const bat = (try qsaBatchedSlotsAttn(s, q_bat, views[0..n], blks[0..n], ratio, scale, false)) orelse return error.SlotsDeclined;
        defer _ = mlx.mlx_array_free(bat);
        try mlx.check(mlx.mlx_array_eval(bat));
        {
            var arms: [4]QsaArm = undefined;
            const via_gather = try qsaBatchedGatherAttn(ta, s, q_bat, views[0..n], blks[0..n], &.{}, ratio, scale, arms[0..n], 0);
            defer _ = mlx.mlx_array_free(via_gather);
            for (arms[0..n]) |arm| try std.testing.expectEqual(QsaArm.verify_gather, arm);
            try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(via_gather, bat, s));
        }

        var solos: [4]mlx.mlx_array = undefined;
        for (0..n) |i| {
            solos[i] = (try qsaSparseAttn(s, qs[i], &views[i], fxs[i].blocks, ratio, scale)) orelse return error.SlotsDeclined;
        }
        defer for (solos[0..n]) |a| {
            _ = mlx.mlx_array_free(a);
        };

        // Reorder the same four fixtures so replaying the first chunk cannot pass.
        const WideCase = struct { order: []const usize, decline: bool = false };
        if (n == 4) for ([_]WideCase{
            .{ .order = &.{ 0, 1, 2, 3, 3, 2, 1, 0 } },
            .{ .order = &.{ 0, 1, 2, 3, 1 } },
            .{ .order = &.{ 0, 1, 2, 3, 1, 0 }, .decline = true },
        }) |tc| {
            const len = tc.order.len;
            var wide_views: [8]DenseKVView = undefined;
            var wide_blocks: [8]mlx.mlx_array = undefined;
            var wide_qs: [8]mlx.mlx_array = undefined;
            var wide_solos: [8]mlx.mlx_array = undefined;
            var arms: [8]QsaArm = undefined;
            for (tc.order, 0..) |idx, i| {
                wide_views[i] = views[idx];
                wide_blocks[i] = blks[idx];
                wide_qs[i] = qs[idx];
                wide_solos[i] = solos[idx];
            }
            // The original dense KV differs from the quantized solo.
            if (tc.decline) {
                const dense_pair = wide_views[4].densePair();
                wide_views[4].storage = .{ .borrowed = dense_pair };
                wide_solos[4] = (try qsaSparseAttn(s, wide_qs[4], &wide_views[4], wide_blocks[4], ratio, scale)) orelse return error.SlotsDeclined;
            }
            defer if (tc.decline) {
                _ = mlx.mlx_array_free(wide_solos[4]);
            };
            const queries = mlx.mlx_vector_array_new_data(&wide_qs, len);
            defer _ = mlx.mlx_vector_array_free(queries);
            var wide_q = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wide_q);
            try mlx.check(mlx.mlx_concatenate_axis(&wide_q, queries, 0, s));
            const before = qsa_batched_slots_dispatches;
            const wide = try qsaBatchedGatherAttn(ta, s, wide_q, wide_views[0..len], wide_blocks[0..len], &.{}, ratio, scale, arms[0..len], 0);
            defer _ = mlx.mlx_array_free(wide);
            const launches: u64 = if (tc.decline) 1 else 2;
            try std.testing.expectEqual(before + launches, qsa_batched_slots_dispatches);
            for (arms[0..len]) |arm| try std.testing.expectEqual(QsaArm.verify_gather, arm);
            const refs = mlx.mlx_vector_array_new_data(&wide_solos, len);
            defer _ = mlx.mlx_vector_array_free(refs);
            var expected = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(expected);
            try mlx.check(mlx.mlx_concatenate_axis(&expected, refs, 0, s));
            try std.testing.expectEqual(@as(f32, 0), try attn256MaxDiff(wide, expected, s));
        };

        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        const wvec = mlx.mlx_vector_array_new_data(&solos, n);
        defer _ = mlx.mlx_vector_array_free(wvec);
        try mlx.check(mlx.mlx_concatenate_axis(&want, wvec, 0, s));
        const diff = try attn256MaxDiff(bat, want, s);
        errdefer std.debug.print("[qsa-batched-slots-verify] {s} max diff {d}\n", .{ g.label, diff });
        try std.testing.expectEqual(@as(f32, 0), diff);
    }
}

test "qsa batched slots Cooler parity, KVCache.updatePacked kv_cap, and sealed zero-late-pipelines across NSGT rungs" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const es = mlx.engine.stream();
    qsa_batched_slots_override = true;
    defer qsa_batched_slots_override = null;

    var cfg: model_mod.ModelConfig = .{};
    cfg.head_dim = 256;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 2;
    cfg.indexer_compress_ratio = 4;
    const kv_cfg: KVQuantConfig = .{ .scheme = .affine, .bits = 8, .group_size = 64 };
    attn_kernels.forgetQsaGrants();
    try settleQsaAttnWidth(es, &cfg, kv_cfg);

    const core = @import("../tensor/core.zig");
    const was_sealed = core.testPtrs().sealed.*;
    defer core.testPtrs().sealed.* = was_sealed;

    var prng = std.Random.DefaultPrng.init(0x51a77);
    const rnd = prng.random();
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const kb: c_int = 5;
    const scale: f32 = 1.0 / 16.0;

    // Exercise KVCache.updatePacked on Cooler -> verifies finishAffineMode sets kv_cap > 0
    // and drives sushi_attn_qsa256_qsplit_slots across n in {2, 3, 4}, qL in {1, 2, 3, 4}, static & adaptive nsplit.
    for ([_]struct { n: usize, ql: c_int, adaptive: bool, dense_heads: c_int = 0 }{
        .{ .n = 2, .ql = 1, .adaptive = false },
        .{ .n = 2, .ql = 2, .adaptive = false },
        .{ .n = 4, .ql = 1, .adaptive = true },
        .{ .n = 3, .ql = 3, .adaptive = false },
        .{ .n = 4, .ql = 4, .adaptive = false },
        .{ .n = 8, .ql = 8, .adaptive = false, .dense_heads = 24 },
        .{ .n = 5, .ql = 1, .adaptive = true, .dense_heads = 16 },
    }) |tc| {
        core.testPtrs().sealed.* = false;
        const dense = tc.dense_heads != 0;
        const hq: c_int = if (dense) tc.dense_heads else 16;
        const cache_cfg = if (dense) KVQuantConfig.dense else kv_cfg;
        if (dense) {
            cfg.num_attention_heads = @intCast(hq);
            try settleQsaAttnWidth(es, &cfg, cache_cfg);
        }
        const kv_cache = @import("../kv_cache.zig");
        var caches: [8]kv_cache.KVCache = undefined;
        var inited: usize = 0;
        defer for (caches[0..inited]) |*c| c.deinit();
        var views: [8]DenseKVView = undefined;
        var v_inited: usize = 0;
        defer for (views[0..v_inited]) |*v| v.deinit();
        var qs_m: [8]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (qs_m[0..tc.n]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        var qs_e: [8]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (qs_e[0..tc.n]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        var fxs: [8]QsaBlockFixture = undefined;
        var fx_inited: usize = 0;
        defer for (fxs[0..fx_inited]) |*f| f.deinit();
        var blks_e: [8]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (blks_e[0..tc.n]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        const kvs = [_]c_int{ 64, 80, 96, 72, 73, 85, 99, 107 };
        for (0..tc.n) |i| {
            caches[i] = try kv_cache.KVCache.initWithConfig(std.testing.allocator, 1, cache_cfg);
            caches[i].bound(test_request_end);
            inited = i + 1;
            const km = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kvs[i], hd }, s);
            defer _ = mlx.mlx_array_free(km);
            const vm = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kvs[i], hd }, s);
            defer _ = mlx.mlx_array_free(vm);
            qs_m[i] = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, tc.ql, hd }, s);
            try mlx.check(mlx.mlx_array_eval(km));
            try mlx.check(mlx.mlx_array_eval(vm));
            try mlx.check(mlx.mlx_array_eval(qs_m[i]));
            fxs[i] = try QsaBlockFixture.build(rnd, tc.ql, kvs[i], kb, ratio);
            fx_inited = i + 1;
            try mlx.check(mlx.mlx_array_eval(fxs[i].blocks));

            const host = mlx.engine.enter(es);
            defer host.end();
            const ke = try mlx.newData(mlx.mlx_array_data_bfloat16(km), mlx.getShape(km), .bfloat16);
            defer _ = mlx.mlx_array_free(ke);
            const ve = try mlx.newData(mlx.mlx_array_data_bfloat16(vm), mlx.getShape(vm), .bfloat16);
            defer _ = mlx.mlx_array_free(ve);
            views[i] = try caches[i].updatePacked(0, ke, ve, es, 0);
            v_inited = i + 1;
            if (!dense) try std.testing.expect(views[i].kv_cap >= kvs[i]);
            qs_e[i] = try mlx.newData(mlx.mlx_array_data_bfloat16(qs_m[i]), mlx.getShape(qs_m[i]), .bfloat16);
            blks_e[i] = try mlx.newData(mlx.mlx_array_data_int32(fxs[i].blocks), mlx.getShape(fxs[i].blocks), .int32);
        }

        const host = mlx.engine.enter(es);
        defer host.end();
        // Run solo reference first (warms qsa256_qmerge + concat) before sealing for the slots call.
        var solos: [8]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (solos[0..tc.n]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        for (0..tc.n) |i| {
            solos[i] = (try qsaSparseAttnWith(es, qs_e[i], &views[i], blks_e[i], ratio, scale, tc.adaptive)) orelse return error.SlotsDeclined;
        }
        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        const wvec = mlx.mlx_vector_array_new_data(&solos, tc.n);
        defer _ = mlx.mlx_vector_array_free(wvec);
        try mlx.check(mlx.mlx_concatenate_axis(&want, wvec, 0, es));
        try mlx.check(mlx.mlx_array_eval(want));

        var q_bat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_bat);
        const qvec = mlx.mlx_vector_array_new_data(&qs_e, tc.n);
        defer _ = mlx.mlx_vector_array_free(qvec);
        try mlx.check(mlx.mlx_concatenate_axis(&q_bat, qvec, 0, es));
        try mlx.check(mlx.mlx_array_eval(q_bat));
        // Warm blocks concat dtype/rank before sealing so only sushi_attn_qsa256_qsplit_slots is under seal.
        var b_warm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b_warm);
        const bvec = mlx.mlx_vector_array_new_data(&blks_e, tc.n);
        defer _ = mlx.mlx_vector_array_free(bvec);
        try mlx.check(mlx.mlx_concatenate_axis(&b_warm, bvec, 0, es));
        try mlx.check(mlx.mlx_array_eval(b_warm));

        core.testPtrs().sealed.* = true;
        const late_before = mlx.engine.latePipelines();
        const bat = (try qsaBatchedSlotsAttn(es, q_bat, views[0..tc.n], blks_e[0..tc.n], ratio, scale, tc.adaptive)) orelse return error.SlotsDeclined;
        defer _ = mlx.mlx_array_free(bat);
        try mlx.check(mlx.mlx_array_eval(bat));
        try std.testing.expectEqual(late_before, mlx.engine.latePipelines());

        const n_out: usize = tc.n * @as(usize, @intCast(hq * tc.ql * hd));
        try std.testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(want).?[0..n_out], mlx.mlx_array_data_bfloat16(bat).?[0..n_out]);
    }
}

test "qsa verify gather plan: gathered rows carry exactly the dense [S, kv] mask, no duplicates" {
    // (a) The pure planner is the executable spec of the MLX gatherer: the
    // fixed-size union of the S rows' selections (dedup'd; padded with
    // non-union blocks that every row masks out) plus the union tail. Every
    // (row, token) the dense mask shows must be reachable through EXACTLY
    // one gathered slot, and nothing else may be — a token gathered twice and
    // visible twice would be double-counted under the softmax.
    const ta = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xbe1f7);
    const rnd = prng.random();
    const cases = [_]struct { s: c_int, kv: c_int, kb: c_int, ratio: c_int }{
        .{ .s = 2, .kv = 4096, .kb = 32, .ratio = 4 },
        .{ .s = 5, .kv = 4096, .kb = 64, .ratio = 4 },
        .{ .s = 7, .kv = 20000, .kb = 128, .ratio = 4 },
        .{ .s = 15, .kv = 20000, .kb = 128, .ratio = 4 },
        .{ .s = 3, .kv = 61, .kb = 3, .ratio = 4 }, // ragged tail (kv % ratio != 0)
        .{ .s = 4, .kv = 64, .kb = 2, .ratio = 4 }, // kv divisible by ratio
        .{ .s = 8, .kv = 257, .kb = 5, .ratio = 8 }, // ratio != 4
    };
    for (cases) |c| {
        const blocks = try qsaVerifyBlocksHost(ta, rnd, c.s, c.kv, c.kb, c.ratio);
        defer ta.free(blocks);
        const dense = try qsaVerifyDenseHost(ta, blocks, c.s, c.kb, c.kv, c.ratio);
        defer ta.free(dense);
        var plan = try qsaVerifyPlanHost(ta, blocks, c.s, c.kb, c.kv, c.ratio);
        defer plan.deinit(ta);

        for (1..plan.rows.len) |r| try std.testing.expect(plan.rows[r] > plan.rows[r - 1]);
        for (plan.rows) |t| try std.testing.expect(t >= 0 and t < c.kv);

        const su: usize = @intCast(c.s);
        const kvu: usize = @intCast(c.kv);
        const slot_of = try ta.alloc(isize, kvu);
        defer ta.free(slot_of);
        @memset(slot_of, -1);
        for (plan.rows, 0..) |t, r| slot_of[@intCast(t)] = @intCast(r);
        for (0..su) |i| {
            for (0..kvu) |t| {
                const want = dense[i * kvu + t];
                const sl = slot_of[t];
                const got = sl >= 0 and plan.mask[i * plan.rows.len + @as(usize, @intCast(sl))];
                if (want != got) {
                    std.debug.print("[qsa-verify-plan] S={d} kv={d} row {d} token {d}: dense={} gathered={}\n", .{ c.s, c.kv, i, t, want, got });
                    return error.VerifyPlanMismatch;
                }
            }
        }
    }
}

test "qsa batched gather plan: per-slot rows match the solo planner at S=1 and S=2..8" {
    const ta = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xa11c3);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const kb: c_int = 32;
    const kvs = [_]c_int{ 4096, 20000 };
    for (kvs) |kv_a| {
        const kv_b: c_int = @divTrunc(kv_a, 2) + 17;
        {
            const s: c_int = 1;
            const ba = try qsaVerifyBlocksHost(ta, rnd, s, kv_a, kb, ratio);
            defer ta.free(ba);
            const bb = try qsaVerifyBlocksHost(ta, rnd, s, kv_b, kb, ratio);
            defer ta.free(bb);
            const slot_blocks = [_][]const i32{ ba, bb };
            const kv_lens = [_]c_int{ kv_a, kv_b };
            var plans = try qsaBatchedPlanHost(ta, &slot_blocks, s, kb, &kv_lens, ratio);
            defer {
                var pi: usize = 0;
                while (pi < plans.len) : (pi += 1) plans[pi].deinit(ta);
                ta.free(plans);
            }
            try std.testing.expectEqual(@as(usize, 2), plans.len);
            const ea = try qsaDecodeGatherIdsHost(ta, ba, kb, kv_a, ratio);
            defer ta.free(ea);
            const eb = try qsaDecodeGatherIdsHost(ta, bb, kb, kv_b, ratio);
            defer ta.free(eb);
            try std.testing.expectEqualSlices(i32, ea, plans[0].rows);
            try std.testing.expectEqualSlices(i32, eb, plans[1].rows);
        }
        for ([_]c_int{ 2, 4, 5, 8 }) |s| {
            const ba = try qsaVerifyBlocksHost(ta, rnd, s, kv_a, kb, ratio);
            defer ta.free(ba);
            const bb = try qsaVerifyBlocksHost(ta, rnd, s, kv_b, kb, ratio);
            defer ta.free(bb);
            const slot_blocks = [_][]const i32{ ba, bb };
            const kv_lens = [_]c_int{ kv_a, kv_b };
            var plans = try qsaBatchedPlanHost(ta, &slot_blocks, s, kb, &kv_lens, ratio);
            defer {
                var pi: usize = 0;
                while (pi < plans.len) : (pi += 1) plans[pi].deinit(ta);
                ta.free(plans);
            }
            var pa = try qsaVerifyPlanHost(ta, ba, s, kb, kv_a, ratio);
            defer pa.deinit(ta);
            var pb = try qsaVerifyPlanHost(ta, bb, s, kb, kv_b, ratio);
            defer pb.deinit(ta);
            try std.testing.expectEqualSlices(i32, pa.rows, plans[0].rows);
            try std.testing.expectEqualSlices(bool, pa.mask, plans[0].mask);
            try std.testing.expectEqualSlices(i32, pb.rows, plans[1].rows);
            try std.testing.expectEqualSlices(bool, pb.mask, plans[1].mask);
        }
    }
}

test "qsa arm meters: one-shot bits, width buckets, and the per-request tally" {
    // The meters exist because a process-global `engaged` bool cannot answer
    // "which arm served THIS request at THIS context length". Each property
    // it needs is pinned here: a bit fires once, decode/verify/prefill get
    // SEPARATE engagement bits (so a 16k decode engagement cannot vouch for a
    // 62k verify call), and an empty tally reports nothing rather than a
    // misleading `qsa=mask`.
    var bits: OneShotBits = .{};
    try std.testing.expect(bits.take(3));
    try std.testing.expect(!bits.take(3));
    try std.testing.expect(bits.take(4));
    try std.testing.expect(!bits.take(4));
    bits.reset();
    try std.testing.expect(bits.take(3));

    try std.testing.expectEqual(@as(u2, 0), qsaWidthBucket(1));
    try std.testing.expectEqual(@as(u2, 1), qsaWidthBucket(2));
    try std.testing.expectEqual(@as(u2, 1), qsaWidthBucket(FUSED256_MIN_Q_LEN - 1));
    try std.testing.expectEqual(@as(u2, 2), qsaWidthBucket(FUSED256_MIN_Q_LEN));
    try std.testing.expectEqual(@as(u2, 2), qsaWidthBucket(4096));

    // Every (arm, bucket) pair owns a distinct bit — a collision would let one
    // arm's engagement silence another's.
    var seen = std.AutoHashMap(u5, void).init(std.testing.allocator);
    defer seen.deinit();
    for ([_]QsaArm{ .mask, .decode_gather, .verify_gather, .prefill_gather }) |arm| {
        for ([_]c_int{ 1, 5, 64 }) |s| {
            const bit = qsaEngagedBit(arm, s);
            try std.testing.expect(!seen.contains(bit));
            try seen.put(bit, {});
        }
    }

    var counts: QsaArmCounts = .{};
    try std.testing.expect(counts.majority() == null);
    try std.testing.expectEqual(@as(u32, 0), counts.total());
    counts.note(.mask);
    counts.note(.mask);
    counts.note(.decode_gather);
    try std.testing.expectEqual(@as(u32, 3), counts.total());
    try std.testing.expectEqual(QsaArm.mask, counts.majority().?);
    counts.note(.decode_gather);
    // Tie breaks toward the gather: a tie must never read as "the mask is fine".
    try std.testing.expectEqual(QsaArm.decode_gather, counts.majority().?);
    counts.reset();
    try std.testing.expectEqual(@as(u32, 0), counts.total());

    // Every reason carries distinct, non-empty text (the log's whole value).
    var texts = std.StringHashMap(void).init(std.testing.allocator);
    defer texts.deinit();
    inline for (@typeInfo(QsaDeclineReason).@"enum".field_values) |v| {
        const t = (@as(QsaDeclineReason, @fromBackingInt(@intCast(v)))).text();
        try std.testing.expect(t.len > 0);
        try std.testing.expect(!texts.contains(t));
        try texts.put(t, {});
        // Reasons index OneShotBits directly — they must fit its 32 bits.
        try std.testing.expect(v < 32);
    }
}

test "qsa arm tally is owned by the request: two ForwardCtx owners never mix" {
    // The `[qsa-arms]` line is a PER-REQUEST meter, so its tally belongs to
    // the seam that logs it (the Generator's own ForwardCtx), never to the
    // shared Trunk. qwen4 text slots batch-decode on ONE Trunk
    // (`forwardMoeBatchedDecode`) and a cold prefill interleaves with other
    // slots' decode ticks (`scheduler.decodeTick`), so a
    // Trunk-level counter printed the union of every concurrent slot
    // since the last reset and left the next finisher a near-empty tally — a
    // short chat claimed `qsa=verify_gather` while the 40k chat later logged
    // `qsa=mask`. Two owners here stand in for two concurrent slots.
    //
    // `cache` / `moe_seq_offset` are never read on this path — the tally is
    // pure bookkeeping on the ctx — so the ctxs are built as shells.
    var cache_a: KVCache = undefined;
    var cache_b: KVCache = undefined;
    var off_a: usize = 0;
    var off_b: usize = 0;
    var a: ForwardCtx = .{ .cache = &cache_a, .moe_seq_offset = &off_a, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var b: ForwardCtx = .{ .cache = &cache_b, .moe_seq_offset = &off_b, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };

    // A serves a decode-width gather and a prefill-width gather; B serves the
    // dense mask arm in between (the interleave the shared counter merged).
    qwen4_state.ctxOf(&a).qsa_arms.noteGather(1);
    qwen4_state.ctxOf(&b).qsa_arms.note(.mask);
    qwen4_state.ctxOf(&a).qsa_arms.noteGather(FUSED256_MIN_Q_LEN);
    qwen4_state.ctxOf(&b).qsa_arms.note(.mask);
    qwen4_state.ctxOf(&a).qsa_arms.noteGather(4);

    try std.testing.expectEqual(@as(u32, 3), qwen4_state.ctxOfConst(&a).qsa_arms.total());
    try std.testing.expectEqual(@as(u32, 0), qwen4_state.ctxOfConst(&a).qsa_arms.mask);
    try std.testing.expectEqual(@as(u32, 1), qwen4_state.ctxOfConst(&a).qsa_arms.decode);
    try std.testing.expectEqual(@as(u32, 1), qwen4_state.ctxOfConst(&a).qsa_arms.verify);
    try std.testing.expectEqual(@as(u32, 1), qwen4_state.ctxOfConst(&a).qsa_arms.prefill);
    try std.testing.expectEqual(@as(u32, 2), qwen4_state.ctxOfConst(&b).qsa_arms.total());
    try std.testing.expectEqual(@as(u32, 2), qwen4_state.ctxOfConst(&b).qsa_arms.mask);

    // A finishing request takes its OWN tally; B's survives untouched (the
    // shared field reset whichever slot finished first).
    const taken = qwen4_state.ctxOf(&a).qsa_arms.take().?;
    try std.testing.expectEqual(@as(u32, 3), taken.total());
    try std.testing.expect(qwen4_state.ctxOf(&a).qsa_arms.take() == null);
    try std.testing.expectEqual(@as(u32, 2), qwen4_state.ctxOfConst(&b).qsa_arms.total());
    try std.testing.expectEqual(QsaArm.mask, qwen4_state.ctxOf(&b).qsa_arms.take().?.majority().?);

    // One batched call serves the whole group with the SAME arm: it counts
    // once on every participating slot, not once on a shared counter.
    const slots = [_]*ForwardCtx{ &a, &b };
    noteQsaArmForSlots(&slots, .mask);
    try std.testing.expectEqual(@as(u32, 1), qwen4_state.ctxOfConst(&a).qsa_arms.mask);
    try std.testing.expectEqual(@as(u32, 1), qwen4_state.ctxOfConst(&b).qsa_arms.mask);
}

test "qsa verify gather geometry: rows, the union tail, and the no-win decline" {
    // The ONE owner of R. Production budget is 512 blocks of 4: at S=7 the
    // union is 14336 rows + tail, so the arm needs kv well past that; at
    // S=15 it is 30720 and only pays past ~31k.
    const g7 = QsaVerifyGeom.compute(7, 65536, 4, 512).?;
    try std.testing.expectEqual(@as(c_int, 3584), g7.k_blocks);
    try std.testing.expectEqual(@as(c_int, 65528), g7.tail_start); // ratio*floor((65529+1)/4)
    try std.testing.expectEqual(@as(c_int, 8), g7.tail_len);
    try std.testing.expectEqual(@as(c_int, 14344), g7.rows);
    try std.testing.expectEqual(@as(c_int, 30736), QsaVerifyGeom.compute(15, 65536, 4, 512).?.rows);
    // 20k at the production budget: S=7 wins, S=15 gathers the whole cache.
    try std.testing.expect(QsaVerifyGeom.compute(7, 20000, 4, 512).?.rows < 20000);
    try std.testing.expectEqual(@as(c_int, 20000), QsaVerifyGeom.compute(15, 20000, 4, 512).?.rows);
    // Decode and prefill widths are not this arm's business.
    try std.testing.expect(QsaVerifyGeom.compute(1, 65536, 4, 512) == null);
    try std.testing.expect(QsaVerifyGeom.compute(FUSED256_MIN_Q_LEN, 65536, 4, 512) == null);
}

test "qsa verify gather: subset SDPA matches masked full SDPA at verify widths (dense + affine-8 cache)" {
    // (b) End-to-end parity of `qsaVerifyGatherAttn` against the arm it
    // replaces: the production dense [S, kv] expansion (`qsaMaskFromBlocks`)
    // over the FULL cache. The quant arm reads a real affine-8 `KVCache`
    // (strided views, capacity > logical) so the subset dequant sees the live
    // layout, and its reference is the same cache's FULL dense view.
    const s = mlx.gpuStream();
    qsaVerifyGatherOverridePtr().* = true;
    qsa_verify_gather_min_kv_override = 1024;
    defer qsaVerifyGatherOverridePtr().* = null;
    defer qsa_verify_gather_min_kv_override = null;
    var prng = std.Random.DefaultPrng.init(0x7e21f);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const cases = [_]struct { s: c_int, kv: c_int, kb: c_int }{
        .{ .s = 2, .kv = 4096, .kb = 32 },
        .{ .s = 5, .kv = 4096, .kb = 32 },
        .{ .s = 7, .kv = 20000, .kb = 128 },
        .{ .s = 15, .kv = 20000, .kb = 128 },
    };
    for (cases) |c| {
        const q_shape = [_]c_int{ 1, 24, c.s, 256 }; // gqa 12, hd 256
        const kv_shape = [_]c_int{ 1, 2, c.kv, 256 };
        const q = try attn256RandBf16(rnd, &q_shape, s);
        defer _ = mlx.mlx_array_free(q);
        const k_dense = try testRandWeightBf16(rnd, &kv_shape, s);
        defer _ = mlx.mlx_array_free(k_dense);
        const v_dense = try testRandWeightBf16(rnd, &kv_shape, s);
        defer _ = mlx.mlx_array_free(v_dense);

        const blocks_host = try qsaVerifyBlocksHost(std.testing.allocator, rnd, c.s, c.kv, c.kb, ratio);
        defer std.testing.allocator.free(blocks_host);
        const bshape = [_]c_int{ 1, c.s, c.kb };
        const blocks = mlx.mlx_array_new_data(blocks_host.ptr, &bshape, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        const mask = try qsaMaskFromBlocks(s, blocks, c.kv, ratio);
        defer _ = mlx.mlx_array_free(mask);
        const scale: f32 = 1.0 / 16.0;

        var dview = DenseKVView.borrowed(k_dense, v_dense);
        const got = (try qsaVerifyGatherAttn(s, q, &dview, blocks, ratio, scale)) orelse return error.VerifyGatherDeclined;
        defer _ = mlx.mlx_array_free(got);
        const ref = try attn256Reference(q, k_dense, v_dense, scale, "array", mask, s);
        defer _ = mlx.mlx_array_free(ref);
        const d_diff = try attn256MaxDiff(got, ref, s);
        const d_cos = try attn256Cosine(got, ref, s);
        errdefer std.debug.print("[qsa-verify-gather] S={d} kv={d} dense: max diff {d:.6} cos {d:.7}\n", .{ c.s, c.kv, d_diff, d_cos });
        try std.testing.expect(d_diff < 0.005);
        try std.testing.expect(d_cos > 0.9999);

        var cache = try KVCache.initWithConfig(std.testing.allocator, 1, kv_quant.KVQuantConfig.affine(8));
        defer cache.deinit();
        cache.bound(test_request_end);
        var view = try cache.update(0, k_dense, v_dense, s, 0);
        defer view.deinit();
        try std.testing.expect(view.hasQuantTriple());
        const gotq = (try qsaVerifyGatherAttn(s, q, &view, blocks, ratio, scale)) orelse return error.VerifyGatherDeclined;
        defer _ = mlx.mlx_array_free(gotq);
        const refq = try attn256Reference(q, view.kArr(), view.vArr(), scale, "array", mask, s);
        defer _ = mlx.mlx_array_free(refq);
        const q_diff = try attn256MaxDiff(gotq, refq, s);
        const q_cos = try attn256Cosine(gotq, refq, s);
        errdefer std.debug.print("[qsa-verify-gather] S={d} kv={d} affine-8: max diff {d:.6} cos {d:.7}\n", .{ c.s, c.kv, q_diff, q_cos });
        try std.testing.expect(q_diff < 0.01);
        try std.testing.expect(q_cos > 0.9999);
    }

    // Kill switch and the kv floor both decline back to the dense mask arm.
    const q_shape = [_]c_int{ 1, 24, 5, 256 };
    const kv_shape = [_]c_int{ 1, 2, 4096, 256 };
    const q = try attn256RandBf16(rnd, &q_shape, s);
    defer _ = mlx.mlx_array_free(q);
    const kd = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try attn256RandBf16(rnd, &kv_shape, s);
    defer _ = mlx.mlx_array_free(vd);
    const bh = try qsaVerifyBlocksHost(std.testing.allocator, rnd, 5, 4096, 32, ratio);
    defer std.testing.allocator.free(bh);
    const bsh = [_]c_int{ 1, 5, 32 };
    const bl = mlx.mlx_array_new_data(bh.ptr, &bsh, 3, .int32);
    defer _ = mlx.mlx_array_free(bl);
    var dv2 = DenseKVView.borrowed(kd, vd);
    qsaVerifyGatherOverridePtr().* = false;
    try std.testing.expect((try qsaVerifyGatherAttn(s, q, &dv2, bl, ratio, 1.0)) == null);
    qsaVerifyGatherOverridePtr().* = true;
    qsa_verify_gather_min_kv_override = 16384;
    try std.testing.expect((try qsaVerifyGatherAttn(s, q, &dv2, bl, ratio, 1.0)) == null);
}

fn qsaTestToF32Contig(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    var ac = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ac);
    try mlx.check(mlx.mlx_contiguous(&ac, a, false, s));
    var a32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a32);
    try mlx.check(mlx.mlx_astype(&a32, ac, .float32, s));
    return a32;
}

fn qsaTestSliceKv(s: mlx.mlx_stream, src: mlx.mlx_array, hkv: c_int, kv: c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, src, &.{ 0, 0, 0, 0 }, 4, &.{ 1, hkv, kv, 256 }, 4, &.{ 1, 1, 1, 1 }, 4, s));
    return out;
}

fn qsaTestSliceMetrics(a32: mlx.mlx_array, b32: mlx.mlx_array) !struct { max_diff: f32, cosine: f32, ref_bar: f32 } {
    const ad = mlx.mlx_array_data_float32(a32) orelse return error.InvalidDtype;
    const bd = mlx.mlx_array_data_float32(b32) orelse return error.InvalidDtype;
    const n = mlx.mlx_array_size(a32);
    if (n != mlx.mlx_array_size(b32)) return error.ShapeMismatch;
    var max_d: f32 = 0;
    var max_ref: f32 = 0;
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (0..n) |i| {
        const av = ad[i];
        const bv = bd[i];
        if (std.math.isNan(av) or std.math.isNan(bv)) return .{ .max_diff = std.math.nan(f32), .cosine = std.math.nan(f32), .ref_bar = 0 };
        max_d = @max(max_d, @abs(av - bv));
        max_ref = @max(max_ref, @abs(bv));
        dot += @as(f64, av) * @as(f64, bv);
        na += @as(f64, av) * @as(f64, av);
        nb += @as(f64, bv) * @as(f64, bv);
    }
    if (na == 0 or nb == 0) return error.ZeroNorm;
    return .{
        .max_diff = max_d,
        .cosine = @floatCast(dot / (@sqrt(na) * @sqrt(nb))),
        .ref_bar = 2.0 * max_ref * 0.00390625 + 1.0e-6,
    };
}

fn qsaTestBitEqualFlag(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    try std.testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    const dt = mlx.mlx_array_dtype(a);
    try std.testing.expectEqual(dt, mlx.mlx_array_dtype(b));
    const view_dt: mlx.mlx_dtype = switch (dt) {
        .float32 => .uint32,
        .bfloat16, .float16 => .uint16,
        else => return error.UnsupportedDtype,
    };
    var ac = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ac);
    var bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bc);
    try mlx.check(mlx.mlx_contiguous(&ac, a, false, s));
    try mlx.check(mlx.mlx_contiguous(&bc, b, false, s));
    var av = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(av);
    var bv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bv);
    try mlx.check(mlx.mlx_view(&av, ac, view_dt, s));
    try mlx.check(mlx.mlx_view(&bv, bc, view_dt, s));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, av, bv, false, s));
    var fa = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fa);
    var fb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fb);
    try mlx.check(mlx.mlx_isfinite(&fa, ac, s));
    try mlx.check(mlx.mlx_isfinite(&fb, bc, s));
    var fin_ab = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fin_ab);
    try mlx.check(mlx.mlx_logical_and(&fin_ab, fa, fb, s));
    var all_fin = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all_fin);
    try mlx.check(mlx.mlx_all(&all_fin, fin_ab, false, s));
    var ok = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ok);
    try mlx.check(mlx.mlx_logical_and(&ok, eq, all_fin, s));
    return ok;
}

test "qsa sparse attn: dense and affine strided caches retain the reference error bar" {
    // The bar is two bf16 ulps at the reference's own scale (an ulp is relative, so a constant
    // bar only works at one output scale), plus cosine against a wrong key set.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    var prng = std.Random.DefaultPrng.init(0x5A17_C0DE);
    const rnd = prng.random();

    const cases = [_]struct { s: c_int, kv: c_int, kb: c_int, hq: c_int, hkv: c_int, bits: u8 = 8 }{
        // Decode width: NSPLIT hits the ceiling, most splits are empty.
        .{ .s = 1, .kv = 4096, .kb = 64, .hq = 24, .hkv = 2 },
        .{ .s = 1, .kv = 70000, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 3, .kv = 62000, .kb = 512, .hq = 24, .hkv = 2 },
        // Tile count far below NSPLIT.
        .{ .s = 2, .kv = 1024, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 15, .kv = 70000, .kb = 512, .hq = 24, .hkv = 2 },
        .{ .s = 2, .kv = 4096, .kb = 64, .hq = 24, .hkv = 2 },
        .{ .s = 6, .kv = 4096, .kb = 64, .hq = 24, .hkv = 2 },
        .{ .s = 15, .kv = 4096, .kb = 64, .hq = 24, .hkv = 2 },
        .{ .s = 6, .kv = 20000, .kb = 128, .hq = 24, .hkv = 2 },
        .{ .s = 15, .kv = 20000, .kb = 128, .hq = 12, .hkv = 1 },
        // Fewer visible blocks than the budget: the INT_MAX pads must never be read.
        .{ .s = 6, .kv = 4096, .kb = 2048, .hq = 24, .hkv = 2 },
        .{ .s = 1, .kv = 70000, .kb = 512, .hq = 24, .hkv = 2, .bits = 6 },
        .{ .s = 6, .kv = 20000, .kb = 128, .hq = 24, .hkv = 2, .bits = 6 },
        .{ .s = 15, .kv = 20001, .kb = 128, .hq = 12, .hkv = 1, .bits = 6 },
        .{ .s = 6, .kv = 4096, .kb = 2048, .hq = 24, .hkv = 2, .bits = 6 },
    };

    // Share one GPU-generated K/V pool and 4 strided quantized KVCaches (one per (hkv, bits))
    // sliced via KvPrefixView to each case's exact kv length.
    const k_pool = try testRandWeightBf16(rnd, &.{ 1, 2, 70000, 256 }, s);
    defer _ = mlx.mlx_array_free(k_pool);
    const v_pool = try testRandWeightBf16(rnd, &.{ 1, 2, 70000, 256 }, s);
    defer _ = mlx.mlx_array_free(v_pool);
    const k1_pool = try qsaTestSliceKv(s, k_pool, 1, 20001);
    defer _ = mlx.mlx_array_free(k1_pool);
    const v1_pool = try qsaTestSliceKv(s, v_pool, 1, 20001);
    defer _ = mlx.mlx_array_free(v1_pool);

    const PoolSpec = struct { hkv: c_int, bits: u8, max_kv: c_int };
    const pool_specs = [_]PoolSpec{
        .{ .hkv = 2, .bits = 8, .max_kv = 70000 },
        .{ .hkv = 1, .bits = 8, .max_kv = 20000 },
        .{ .hkv = 2, .bits = 6, .max_kv = 70000 },
        .{ .hkv = 1, .bits = 6, .max_kv = 20001 },
    };
    var caches: [pool_specs.len]KVCache = undefined;
    var views: [pool_specs.len]DenseKVView = undefined;
    var caches_made: usize = 0;
    var views_made: usize = 0;
    defer {
        for (views[0..views_made]) |*v| v.deinit();
        for (caches[0..caches_made]) |*cc| cc.deinit();
    }
    for (pool_specs, 0..) |ps, pi| {
        caches[pi] = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(ps.bits));
        caches_made += 1;
        caches[pi].bound(test_request_end);
        const ks = if (ps.hkv == 2) k_pool else k1_pool;
        const vs = if (ps.hkv == 2) v_pool else v1_pool;
        views[pi] = try qsaAttnCacheFixture(ta, s, ks, vs, ps.max_kv, @divTrunc(ps.max_kv, 2), kv_quant.KVQuantConfig.affine(ps.bits), &caches[pi]);
        views_made += 1;
    }

    for (cases) |c| {
        const q_shape = [_]c_int{ 1, c.hq, c.s, 256 };
        const q = try testRandWeightBf16(rnd, &q_shape, s);
        defer _ = mlx.mlx_array_free(q);
        const k_dense = try qsaTestSliceKv(s, k_pool, c.hkv, c.kv);
        defer _ = mlx.mlx_array_free(k_dense);
        const v_dense = try qsaTestSliceKv(s, v_pool, c.hkv, c.kv);
        defer _ = mlx.mlx_array_free(v_dense);

        const blocks_host = try qsaVerifyBlocksHost(ta, rnd, c.s, c.kv, c.kb, ratio);
        defer ta.free(blocks_host);
        const bshape = [_]c_int{ 1, c.s, c.kb };
        const blocks = mlx.mlx_array_new_data(blocks_host.ptr, &bshape, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        const mask = try qsaMaskFromBlocks(s, blocks, c.kv, ratio);
        defer _ = mlx.mlx_array_free(mask);
        const scale: f32 = 1.0 / 16.0;

        var dview = DenseKVView.borrowed(k_dense, v_dense);
        const sparse_dense = (try qsaSparseAttn(s, q, &dview, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
        defer _ = mlx.mlx_array_free(sparse_dense);
        const ref_d = try attn256Reference(q, k_dense, v_dense, scale, "array", mask, s);
        defer _ = mlx.mlx_array_free(ref_d);
        const got_d_opt = try qsaVerifyGatherAttn(s, q, &dview, blocks, ratio, scale);
        defer if (got_d_opt) |g| {
            _ = mlx.mlx_array_free(g);
        };

        // Packed arm: prefix slice of a real strided affine cache.
        const pool_idx: usize = (@as(usize, if (c.bits == 6) 2 else 0)) + (@as(usize, if (c.hkv == 1) 1 else 0));
        var prefix = try KvPrefixView.init(s, views[pool_idx], c.kv);
        defer prefix.deinit();
        const view = &prefix.view;
        try std.testing.expect(view.hasQuantTriple());
        try std.testing.expectEqual(c.kv, mlx.getShape(view.kArr())[2]);

        const got_q = (try qsaSparseAttn(s, q, view, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
        defer _ = mlx.mlx_array_free(got_q);
        // Reference reads the cache's own dequantized rows.
        const ref_q = try attn256Reference(q, view.kArr(), view.vArr(), scale, "array", mask, s);
        defer _ = mlx.mlx_array_free(ref_q);
        const gather_opt = qsaVerifyGatherAttn(s, q, view, blocks, ratio, scale) catch null;
        defer if (gather_opt) |g| {
            _ = mlx.mlx_array_free(g);
        };

        // Evaluate all outputs for this case in a single GPU batch.
        const sd32 = try qsaTestToF32Contig(s, sparse_dense);
        defer _ = mlx.mlx_array_free(sd32);
        const rd32 = try qsaTestToF32Contig(s, ref_d);
        defer _ = mlx.mlx_array_free(rd32);
        const gd32: ?mlx.mlx_array = if (got_d_opt) |g| try qsaTestToF32Contig(s, g) else null;
        defer if (gd32) |g| {
            _ = mlx.mlx_array_free(g);
        };
        const gq32 = try qsaTestToF32Contig(s, got_q);
        defer _ = mlx.mlx_array_free(gq32);
        const rq32 = try qsaTestToF32Contig(s, ref_q);
        defer _ = mlx.mlx_array_free(rq32);
        const ga32: ?mlx.mlx_array = if (gather_opt) |g| try qsaTestToF32Contig(s, g) else null;
        defer if (ga32) |g| {
            _ = mlx.mlx_array_free(g);
        };
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, sd32);
        _ = mlx.mlx_vector_array_append_value(ev, rd32);
        if (gd32) |g| _ = mlx.mlx_vector_array_append_value(ev, g);
        _ = mlx.mlx_vector_array_append_value(ev, gq32);
        _ = mlx.mlx_vector_array_append_value(ev, rq32);
        if (ga32) |g| _ = mlx.mlx_vector_array_append_value(ev, g);
        try mlx.check(mlx.mlx_eval(ev));

        const sm = try qsaTestSliceMetrics(sd32, rd32);
        try std.testing.expect(sm.cosine > 0.99999);
        try std.testing.expect(sm.max_diff <= sm.ref_bar);
        if (gd32) |g| {
            const dm = try qsaTestSliceMetrics(g, rd32);
            errdefer std.debug.print("[qsa-attn] S={d} kv={d} kb={d} gqa={d} dense->union gather: max diff {d:.6} cos {d:.7} (bar {d:.6})\n", .{ c.s, c.kv, c.kb, @divExact(c.hq, c.hkv), dm.max_diff, dm.cosine, dm.ref_bar });
            try std.testing.expect(dm.cosine > 0.99999);
            try std.testing.expect(dm.max_diff <= dm.ref_bar);
        }
        const qm = try qsaTestSliceMetrics(gq32, rq32);
        errdefer std.debug.print("[qsa-attn] S={d} kv={d} kb={d} gqa={d} affine-{d}: max diff {d:.6} cos {d:.7} (bar {d:.6})\n", .{ c.s, c.kv, c.kb, @divExact(c.hq, c.hkv), c.bits, qm.max_diff, qm.cosine, qm.ref_bar });
        try std.testing.expect(qm.cosine > 0.99999);
        try std.testing.expect(qm.max_diff <= qm.ref_bar);
        if (ga32) |g| {
            const am = try qsaTestSliceMetrics(gq32, g);
            try std.testing.expect(am.cosine > 0.99999);
        }
    }
}

test "qsa sparse attn: packed caches serve widths past 15 within the error bar of today's dense-rebuild route" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    var prng = std.Random.DefaultPrng.init(0x5A17_0016);
    const rnd = prng.random();
    defer qsa_attn_nsplit_override = null;

    const cases = [_]struct { s: c_int, kv: c_int, kb: c_int, bits: u8, nsplit: ?c_int = null }{
        .{ .s = 16, .kv = 70001, .kb = 512, .bits = 8 },
        .{ .s = 24, .kv = 20002, .kb = 128, .bits = 8 },
        .{ .s = 32, .kv = 62003, .kb = 512, .bits = 4 },
        .{ .s = QSA_ATTN_PACKED_MAX_S, .kv = 70000, .kb = 512, .bits = 8 },
        .{ .s = QSA_ATTN_PACKED_MAX_S, .kv = 33333, .kb = 512, .bits = 4 },
        .{ .s = 24, .kv = 62003, .kb = 512, .bits = 6 },
        .{ .s = QSA_ATTN_PACKED_MAX_S, .kv = 33335, .kb = 512, .bits = 6, .nsplit = 64 },
        // Fewer visible blocks than the budget: the INT_MAX pads must never be read.
        .{ .s = 32, .kv = 4097, .kb = 2048, .bits = 8 },
        .{ .s = 16, .kv = 70002, .kb = 512, .bits = 8, .nsplit = 64 },
        .{ .s = QSA_ATTN_PACKED_MAX_S, .kv = 20001, .kb = 512, .bits = 4, .nsplit = 64 },
    };
    const k_pool = try testRandWeightBf16(rnd, &.{ 1, 2, 70002, 256 }, s);
    defer _ = mlx.mlx_array_free(k_pool);
    const v_pool = try testRandWeightBf16(rnd, &.{ 1, 2, 70002, 256 }, s);
    defer _ = mlx.mlx_array_free(v_pool);
    const bit_specs = [_]struct { bits: u8, max_kv: c_int }{
        .{ .bits = 8, .max_kv = 70002 },
        .{ .bits = 6, .max_kv = 62003 },
        .{ .bits = 4, .max_kv = 62003 },
    };
    var caches: [bit_specs.len]KVCache = undefined;
    var views: [bit_specs.len]DenseKVView = undefined;
    var caches_made: usize = 0;
    var views_made: usize = 0;
    defer {
        for (views[0..views_made]) |*v| v.deinit();
        for (caches[0..caches_made]) |*cc| cc.deinit();
    }
    for (bit_specs, 0..) |bs, bi| {
        caches[bi] = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(bs.bits));
        caches_made += 1;
        caches[bi].bound(test_request_end);
        views[bi] = try qsaAttnCacheFixture(ta, s, k_pool, v_pool, bs.max_kv, @divTrunc(bs.max_kv, 2), kv_quant.KVQuantConfig.affine(bs.bits), &caches[bi]);
        views_made += 1;
    }

    for (cases) |c| {
        qsa_attn_nsplit_override = c.nsplit;
        const q = try testRandWeightBf16(rnd, &[_]c_int{ 1, 24, c.s, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const blocks_host = try qsaVerifyBlocksHost(ta, rnd, c.s, c.kv, c.kb, ratio);
        defer ta.free(blocks_host);
        const blocks = mlx.mlx_array_new_data(blocks_host.ptr, &[_]c_int{ 1, c.s, c.kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        const mask = try qsaMaskFromBlocks(s, blocks, c.kv, ratio);
        defer _ = mlx.mlx_array_free(mask);
        const bi: usize = switch (c.bits) {
            8 => 0,
            6 => 1,
            4 => 2,
            else => unreachable,
        };
        var prefix = try KvPrefixView.init(s, views[bi], c.kv);
        defer prefix.deinit();
        const view = &prefix.view;
        const scale: f32 = 1.0 / 16.0;

        const ref = try attn256Reference(q, view.kArr(), view.vArr(), scale, "array", mask, s);
        defer _ = mlx.mlx_array_free(ref);
        // Today's route at these widths: the prefill gather over the dense rebuild.
        const old = (try gatherQsa256(s, q, view.kArr(), view.vArr(), scale, blocks, ratio)) orelse return error.GatherDeclined;
        defer _ = mlx.mlx_array_free(old);
        const got = (try qsaSparseAttn(s, q, view, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
        defer _ = mlx.mlx_array_free(got);

        const ref32 = try qsaTestToF32Contig(s, ref);
        defer _ = mlx.mlx_array_free(ref32);
        const old32 = try qsaTestToF32Contig(s, old);
        defer _ = mlx.mlx_array_free(old32);
        const got32 = try qsaTestToF32Contig(s, got);
        defer _ = mlx.mlx_array_free(got32);
        const ev = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ ref32, old32, got32 }, 3);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const om = try qsaTestSliceMetrics(old32, ref32);
        try std.testing.expect(om.max_diff <= om.ref_bar);
        const gm = try qsaTestSliceMetrics(got32, ref32);
        errdefer std.debug.print("[qsa-attn] S={d} kv={d} kb={d} bits={d}: max diff {d:.6} cos {d:.7} (bar {d:.6})\n", .{ c.s, c.kv, c.kb, c.bits, gm.max_diff, gm.cosine, gm.ref_bar });
        try std.testing.expect(gm.cosine > 0.99999);
        try std.testing.expect(gm.max_diff <= gm.ref_bar);
    }
}

test "qsa sparse attn: the split-K merge is invariant in the split count (1, 8, 64)" {
    // Splitting a row's key range and recombining the per-split online-softmax states must be
    // exact: a wrong merge would move the answer with NSPLIT. NSPLIT = 1 is the control.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    var prng = std.Random.DefaultPrng.init(0x5B17_C0DE);
    const rnd = prng.random();

    const seq: c_int = 6;
    const kv: c_int = 20000;
    const kb: c_int = 128;
    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, seq, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(k_dense);
    const v_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(v_dense);
    const blocks_host = try qsaVerifyBlocksHost(ta, rnd, seq, kv, kb, ratio);
    defer ta.free(blocks_host);
    const blocks = mlx.mlx_array_new_data(blocks_host.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const mask = try qsaMaskFromBlocks(s, blocks, kv, ratio);
    defer _ = mlx.mlx_array_free(mask);
    const scale: f32 = 1.0 / 16.0;

    var cache = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.bound(test_request_end);
    var view = try qsaAttnCacheFixture(ta, s, k_dense, v_dense, kv, @divTrunc(kv, 2), kv_quant.KVQuantConfig.affine(8), &cache);
    defer view.deinit();
    const ref = try attn256Reference(q, view.kArr(), view.vArr(), scale, "array", mask, s);
    defer _ = mlx.mlx_array_free(ref);
    const bar = try attn256UlpBar(ref, s);

    defer qsa_attn_nsplit_override = null;
    var base: ?mlx.mlx_array = null;
    defer if (base) |b| {
        _ = mlx.mlx_array_free(b);
    };
    for ([_]c_int{ 1, 8, 64 }) |ns| {
        qsa_attn_nsplit_override = ns;
        try std.testing.expectEqual(ns, qsaAttnNSplit());
        const got = (try qsaSparseAttn(s, q, &view, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
        defer _ = mlx.mlx_array_free(got);
        const d = try attn256MaxDiff(got, ref, s);
        const c = try attn256Cosine(got, ref, s);
        errdefer std.debug.print("[qsa-attn] nsplit={d}: max diff {d:.6} cos {d:.7} (bar {d:.6})\n", .{ ns, d, c, bar });
        try std.testing.expect(c > 0.99999);
        try std.testing.expect(d <= bar);
        if (base) |b| {
            const cc = try attn256Cosine(got, b, s);
            try std.testing.expect(cc > 0.99999);
        } else {
            var keep = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&keep, got));
            base = keep;
        }
    }
}

test "qsa sparse attn: adaptive NSPLIT scales with gpu_cores and seq_len, override wins, and BK binds the DISPATCH" {
    defer qsa_attn_nsplit_override = null;
    const host_prof = device.current();

    qsa_attn_nsplit_override = null;
    try std.testing.expectEqual(QSA_ATTN_NSPLIT_DEFAULT, qsaAttnNSplit());
    try std.testing.expectEqual(@as(c_int, 16), QSA_ATTN_NSPLIT_DEFAULT);

    // Base/Pro (< 32 cores: 0, 10, 16, 20, 24) stay at 16 across all widths.
    for ([_]u32{ 0, 10, 16, 20, 24 }) |c| {
        var prof = host_prof;
        prof.gpu_cores = c;
        const dev_scope = device.withProfile(prof);
        defer dev_scope.end();
        for ([_]c_int{ 1, 2, 4, 6 }) |seq| try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(seq, 2));
    }
    // Max (32..40 cores: 32c M1/M2 Max, 40c M3/M4/M5 Max):
    // target 128 TGs -> 64 at S=1, 32 at S=2, 16 at S>=3.
    for ([_]u32{ 32, 40 }) |c| {
        var prof = host_prof;
        prof.gpu_cores = c;
        const dev_scope = device.withProfile(prof);
        defer dev_scope.end();
        try std.testing.expectEqual(@as(c_int, 64), qsaAttnNSplitFor(1, 2));
        try std.testing.expectEqual(@as(c_int, 32), qsaAttnNSplitFor(2, 2));
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(3, 2));
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(4, 2));
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(6, 2));
        // Overflow / extreme boundary inputs must never wrap or panic.
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(std.math.maxInt(c_int), 2));
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(2, std.math.maxInt(c_int)));
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(std.math.maxInt(c_int), std.math.maxInt(c_int)));
        try std.testing.expectEqual(@as(c_int, 64), qsaAttnNSplitFor(std.math.minInt(c_int), 2));
        try std.testing.expectEqual(@as(c_int, 64), qsaAttnNSplitFor(1, std.math.minInt(c_int)));
    }
    // Ultra / Class.d (60+ cores: 60-80c Ultra):
    // target 256 TGs (4 TGs/core on 64-core Ultra) -> 64 at S=1..2, 32 at S=3..4, 16 at S>=5.
    for ([_]u32{ 60, 64, 76, 80 }) |c| {
        var prof = host_prof;
        prof.gpu_cores = c;
        const dev_scope = device.withProfile(prof);
        defer dev_scope.end();
        try std.testing.expectEqual(@as(c_int, 64), qsaAttnNSplitFor(1, 2));
        try std.testing.expectEqual(@as(c_int, 64), qsaAttnNSplitFor(2, 2));
        try std.testing.expectEqual(@as(c_int, 32), qsaAttnNSplitFor(3, 2));
        try std.testing.expectEqual(@as(c_int, 32), qsaAttnNSplitFor(4, 2));
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(5, 2));
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(6, 2));
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(std.math.maxInt(c_int), 2));
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnNSplitFor(2, std.math.maxInt(c_int)));
        try std.testing.expectEqual(@as(c_int, 64), qsaAttnNSplitFor(std.math.minInt(c_int), 2));
    }

    qsa_attn_nsplit_override = 8;
    try std.testing.expectEqual(@as(c_int, 8), qsaAttnNSplit());
    try std.testing.expectEqual(@as(c_int, 8), qsaAttnNSplitFor(1, 2));
    qsa_attn_nsplit_override = 5;
    try std.testing.expectEqual(@as(c_int, 8), qsaAttnNSplit());
    qsa_attn_nsplit_override = 1000;
    try std.testing.expectEqual(QSA_ATTN_MAX_NSPLIT, qsaAttnNSplit());
    try std.testing.expectEqual(QSA_ATTN_MAX_NSPLIT, qsaAttnNSplitFor(1, 2));
    qsa_attn_nsplit_override = null;

    defer qsa_attn_bk_override = null;
    try std.testing.expectEqual(QSA_ATTN_BK, qsaAttnBk());
    // BK must be a multiple of 8; 12 is rejected back to the default.
    qsa_attn_bk_override = 12;
    try std.testing.expectEqual(QSA_ATTN_BK, qsaAttnBk());
    qsa_attn_bk_override = 0;
    try std.testing.expectEqual(QSA_ATTN_BK, qsaAttnBk());
    qsa_attn_bk_override = 64;
    try std.testing.expectEqual(QSA_ATTN_BK, qsaAttnBk());
    qsa_attn_bk_override = 8;
    try std.testing.expectEqual(@as(c_int, 8), qsaAttnBk());
    try std.testing.expect(256 * (8 + 8) * 2 <= 10 * 1024);
    qsa_attn_bk_override = null;
}

test "qsa dispatch: dense and quantized decode and verify share the same row body" {
    for ([_]bool{ false, true }) |quant| {
        for (1..16) |width| try std.testing.expect(qsaSparseAttnServes(quant, @intCast(width)));
        try std.testing.expect(!qsaSparseAttnServes(quant, 0));
        try std.testing.expectEqual(quant, qsaSparseAttnServes(quant, FUSED256_MIN_Q_LEN));
        try std.testing.expectEqual(quant, qsaSparseAttnServes(quant, QSA_ATTN_PACKED_MAX_S));
        try std.testing.expect(!qsaSparseAttnServes(quant, QSA_ATTN_PACKED_MAX_S + 1));
    }
}

test "qsa sparse attn: gqa tile reuse is invariant — one kv head serving 12 q heads equals 12 serving one each" {
    // The kernel dequantizes each K/V element once per threadgroup and feeds it to all `gqa`
    // rows: gqa 12 (tile reuse) vs gqa 1 (12 identical kv heads) must agree exactly.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    const kv: c_int = 4096;
    const seq: c_int = 6;
    const kb: c_int = 64;
    var prng = std.Random.DefaultPrng.init(0x7EA_1EAF);
    const rnd = prng.random();

    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 12, seq, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const k1 = try attn256RandBf16(rnd, &[_]c_int{ 1, 1, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(k1);
    const v1 = try attn256RandBf16(rnd, &[_]c_int{ 1, 1, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(v1);
    var k12 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k12);
    var v12 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v12);
    try mlx.check(mlx.mlx_broadcast_to(&k12, k1, &[_]c_int{ 1, 12, kv, 256 }, 4, s));
    try mlx.check(mlx.mlx_broadcast_to(&v12, v1, &[_]c_int{ 1, 12, kv, 256 }, 4, s));
    var k12c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k12c);
    var v12c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v12c);
    try mlx.check(mlx.mlx_contiguous(&k12c, k12, false, s));
    try mlx.check(mlx.mlx_contiguous(&v12c, v12, false, s));

    const bh = try qsaVerifyBlocksHost(ta, rnd, seq, kv, kb, ratio);
    defer ta.free(bh);
    const blocks = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const scale: f32 = 1.0 / 16.0;

    // Both fixtures must be real quantized caches (a dense view declines).
    const qcfg = kv_quant.KVQuantConfig.affine(8);
    var cache_r = try KVCache.initWithConfig(ta, 1, qcfg);
    defer cache_r.deinit();
    cache_r.bound(test_request_end);
    var v_reuse = try qsaAttnCacheFixture(ta, s, k1, v1, kv, @divTrunc(kv, 2), qcfg, &cache_r); // gqa 12
    defer v_reuse.deinit();
    try std.testing.expect(v_reuse.hasQuantTriple());
    var cache_n = try KVCache.initWithConfig(ta, 1, qcfg);
    defer cache_n.deinit();
    cache_n.bound(test_request_end);
    var v_noreuse = try qsaAttnCacheFixture(ta, s, k12c, v12c, kv, @divTrunc(kv, 2), qcfg, &cache_n); // gqa 1
    defer v_noreuse.deinit();
    const a = (try qsaSparseAttn(s, q, &v_reuse, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
    defer _ = mlx.mlx_array_free(a);
    const b = (try qsaSparseAttn(s, q, &v_noreuse, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
    defer _ = mlx.mlx_array_free(b);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(a, b, s));
}

test "qsa sparse attn: loader simdgroups leave every output bit unchanged" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    var prng = std.Random.DefaultPrng.init(0x10AD_5165);
    const rnd = prng.random();
    defer qsa_attn_simdgroups_override = null;

    const cases = [_]struct { s: c_int, kv: c_int, kb: c_int, bits: u8 }{
        .{ .s = 1, .kv = 4096, .kb = 512, .bits = 8 },
        .{ .s = 1, .kv = 70001, .kb = 512, .bits = 8 },
        .{ .s = 1, .kv = 9000, .kb = 512, .bits = 4 },
        .{ .s = 3, .kv = 20002, .kb = 512, .bits = 8 },
        .{ .s = 8, .kv = 4097, .kb = 2048, .bits = 8 },
    };
    const k_pool = try testRandWeightBf16(rnd, &.{ 1, 2, 70001, 256 }, s);
    defer _ = mlx.mlx_array_free(k_pool);
    const v_pool = try testRandWeightBf16(rnd, &.{ 1, 2, 70001, 256 }, s);
    defer _ = mlx.mlx_array_free(v_pool);
    var cache8 = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(8));
    defer cache8.deinit();
    cache8.bound(test_request_end);
    var view8 = try qsaAttnCacheFixture(ta, s, k_pool, v_pool, 70001, 35000, kv_quant.KVQuantConfig.affine(8), &cache8);
    defer view8.deinit();
    var cache4 = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(4));
    defer cache4.deinit();
    cache4.bound(test_request_end);
    var view4 = try qsaAttnCacheFixture(ta, s, k_pool, v_pool, 9000, 4500, kv_quant.KVQuantConfig.affine(4), &cache4);
    defer view4.deinit();

    for (cases) |c| {
        const q = try testRandWeightBf16(rnd, &[_]c_int{ 1, 24, c.s, 256 }, s);
        defer _ = mlx.mlx_array_free(q);
        const blocks_host = try qsaVerifyBlocksHost(ta, rnd, c.s, c.kv, c.kb, ratio);
        defer ta.free(blocks_host);
        const blocks = mlx.mlx_array_new_data(blocks_host.ptr, &[_]c_int{ 1, c.s, c.kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        var prefix = try KvPrefixView.init(s, if (c.bits == 8) view8 else view4, c.kv);
        defer prefix.deinit();

        qsa_attn_simdgroups_override = 2;
        const base = (try qsaSparseAttn(s, q, &prefix.view, blocks, ratio, 1.0 / 16.0)) orelse return error.SparseAttnDeclined;
        defer _ = mlx.mlx_array_free(base);
        var flags: [3]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (flags) |f| {
            if (f.ctx != null) _ = mlx.mlx_array_free(f);
        };
        for ([_]c_int{ 4, 8, 16 }, 0..) |sgs, si| {
            qsa_attn_simdgroups_override = sgs;
            const got = (try qsaSparseAttn(s, q, &prefix.view, blocks, ratio, 1.0 / 16.0)) orelse return error.SparseAttnDeclined;
            defer _ = mlx.mlx_array_free(got);
            flags[si] = try qsaTestBitEqualFlag(s, got, base);
        }
        const fvec = mlx.mlx_vector_array_new_data(&flags, flags.len);
        defer _ = mlx.mlx_vector_array_free(fvec);
        try mlx.check(mlx.mlx_eval(fvec));
        for (flags) |f| {
            var ok = false;
            try mlx.check(mlx.mlx_array_item_bool(&ok, f));
            try std.testing.expect(ok);
        }
    }
    // The decode grid (2 kv heads x 16 splits) is too small to hide the tile loads alone.
    qsa_attn_simdgroups_override = null;
    try std.testing.expect(qsaAttnSimdgroups(1, 2, 2, QSA_ATTN_NSPLIT_DEFAULT) > 2);
}

test "qsa sparse attn: one fused dispatch replaces the arm's op chain (>= 100 ops over 12 layers)" {
    // A dispatch-count bar: twelve calls stand in for qwen4's twelve full-attention layers.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    const kv: c_int = 20000;
    const seq: c_int = 6;
    const kb: c_int = 128;
    var prng = std.Random.DefaultPrng.init(0x0F5_C0DE);
    const rnd = prng.random();

    const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, seq, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const kd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(vd);
    const bh = try qsaVerifyBlocksHost(ta, rnd, seq, kv, kb, ratio);
    defer ta.free(bh);
    const blocks = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    const scale: f32 = 1.0 / 16.0;

    var cache = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.bound(test_request_end);
    var view = try qsaAttnCacheFixture(ta, s, kd, vd, kv, @divTrunc(kv, 2), kv_quant.KVQuantConfig.affine(8), &cache);
    defer view.deinit();

    // Warm both arms first: the first call builds its cached config.
    if (try qsaSparseAttn(s, q, &view, blocks, ratio, scale)) |w| _ = mlx.mlx_array_free(w);
    if (qsaVerifyGatherAttn(s, q, &view, blocks, ratio, scale) catch null) |w| _ = mlx.mlx_array_free(w);

    const before_k = mlx.op_count.load(.monotonic);
    for (0..12) |_| {
        const o = (try qsaSparseAttn(s, q, &view, blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
        _ = mlx.mlx_array_free(o);
    }
    const kernel_ops = mlx.op_count.load(.monotonic) - before_k;

    const before_g = mlx.op_count.load(.monotonic);
    for (0..12) |_| {
        const o = (qsaVerifyGatherAttn(s, q, &view, blocks, ratio, scale) catch null) orelse return error.VerifyGatherDeclined;
        _ = mlx.mlx_array_free(o);
    }
    const gather_ops = mlx.op_count.load(.monotonic) - before_g;

    errdefer std.debug.print("[qsa-attn] 12 layers S={d} kv={d}: kernel {d} ops, union gather {d} ops (saved {d})\n", .{ seq, kv, kernel_ops, gather_ops, gather_ops -| kernel_ops });
    try std.testing.expect(gather_ops > kernel_ops);
    try std.testing.expect(gather_ops - kernel_ops >= 100);
}

test "qsa sparse attn: the width gate, the kill switch and the quant preconditions all decline cleanly" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    const kv: c_int = 4096;
    var prng = std.Random.DefaultPrng.init(0xDEC_11E);
    const rnd = prng.random();
    const kd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, kv, 256 }, s);
    defer _ = mlx.mlx_array_free(vd);
    // The width gate and the kill switch are only observable on a cache the kernel would serve.
    const qcfg = kv_quant.KVQuantConfig.affine(8);
    var qcache = try KVCache.initWithConfig(ta, 1, qcfg);
    defer qcache.deinit();
    qcache.bound(test_request_end);
    var dv = try qsaAttnCacheFixture(ta, s, kd, vd, kv, @divTrunc(kv, 2), qcfg, &qcache);
    defer dv.deinit();
    try std.testing.expect(dv.hasQuantTriple());

    const H = struct {
        fn blocksFor(alloc: std.mem.Allocator, r: std.Random, seq: c_int, kvv: c_int, kb: c_int, rat: c_int) ![]i32 {
            return qsaVerifyBlocksHost(alloc, r, seq, kvv, kb, rat);
        }
    };

    {
        const q1 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 1, 256 }, s);
        defer _ = mlx.mlx_array_free(q1);
        const b1 = try H.blocksFor(ta, rnd, 1, kv, 64, ratio);
        defer ta.free(b1);
        const bl1 = mlx.mlx_array_new_data(b1.ptr, &[_]c_int{ 1, 1, 64 }, 3, .int32);
        defer _ = mlx.mlx_array_free(bl1);
        const one_row = (try qsaSparseAttn(s, q1, &dv, bl1, ratio, 1.0)) orelse return error.SparseAttnDeclined;
        _ = mlx.mlx_array_free(one_row);
    }
    {
        const q16 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, FUSED256_MIN_Q_LEN, 256 }, s);
        defer _ = mlx.mlx_array_free(q16);
        const b16 = try H.blocksFor(ta, rnd, FUSED256_MIN_Q_LEN, kv, 64, ratio);
        defer ta.free(b16);
        const bl16 = mlx.mlx_array_new_data(b16.ptr, &[_]c_int{ 1, FUSED256_MIN_Q_LEN, 64 }, 3, .int32);
        defer _ = mlx.mlx_array_free(bl16);
        var dense_view = DenseKVView.borrowed(kd, vd);
        try std.testing.expect((try qsaSparseAttn(s, q16, &dense_view, bl16, ratio, 1.0)) == null);

        const wide: c_int = QSA_ATTN_PACKED_MAX_S + 1;
        const qw = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, wide, 256 }, s);
        defer _ = mlx.mlx_array_free(qw);
        const bw = try H.blocksFor(ta, rnd, wide, kv, 64, ratio);
        defer ta.free(bw);
        const blw = mlx.mlx_array_new_data(bw.ptr, &[_]c_int{ 1, wide, 64 }, 3, .int32);
        defer _ = mlx.mlx_array_free(blw);
        try std.testing.expect((try qsaSparseAttn(s, qw, &dv, blw, ratio, 1.0)) == null);
    }
    {
        const q6 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 6, 256 }, s);
        defer _ = mlx.mlx_array_free(q6);
        const b6 = try H.blocksFor(ta, rnd, 6, kv, 64, ratio);
        defer ta.free(b6);
        const bl6 = mlx.mlx_array_new_data(b6.ptr, &[_]c_int{ 1, 6, 64 }, 3, .int32);
        defer _ = mlx.mlx_array_free(bl6);
        const ok = (try qsaSparseAttn(s, q6, &dv, bl6, ratio, 1.0)) orelse return error.SparseAttnDeclined;
        _ = mlx.mlx_array_free(ok);
        {
            qwen4_qsa_state.shared().qsa_attn_kernel_override = false;
            defer qwen4_qsa_state.shared().qsa_attn_kernel_override = null;
            try std.testing.expect((try qsaSparseAttn(s, q6, &dv, bl6, ratio, 1.0)) == null);
        }
        var dense_view = DenseKVView.borrowed(kd, vd);
        try std.testing.expect(!dense_view.hasQuantTriple());
        const dense_out = (try qsaSparseAttn(s, q6, &dense_view, bl6, ratio, 1.0)) orelse return error.SparseAttnDeclined;
        _ = mlx.mlx_array_free(dense_out);
    }
    {
        const big_kv: c_int = QSA_VERIFY_GATHER_MIN_KV_DENSE + 4000;
        const kbig = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, big_kv, 256 }, s);
        defer _ = mlx.mlx_array_free(kbig);
        const vbig = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, big_kv, 256 }, s);
        defer _ = mlx.mlx_array_free(vbig);
        const q4 = try attn256RandBf16(rnd, &[_]c_int{ 1, 24, 4, 256 }, s);
        defer _ = mlx.mlx_array_free(q4);
        const b4 = try H.blocksFor(ta, rnd, 4, big_kv, 128, ratio);
        defer ta.free(b4);
        const bl4 = mlx.mlx_array_new_data(b4.ptr, &[_]c_int{ 1, 4, 128 }, 3, .int32);
        defer _ = mlx.mlx_array_free(bl4);
        var big_dense = DenseKVView.borrowed(kbig, vbig);
        const sparse_out = (try qsaSparseAttn(s, q4, &big_dense, bl4, ratio, 1.0)) orelse return error.SparseAttnDeclined;
        _ = mlx.mlx_array_free(sparse_out);
        const via_gather = (try qsaVerifyGatherAttn(s, q4, &big_dense, bl4, ratio, 1.0)) orelse return error.VerifyGatherDeclined;
        _ = mlx.mlx_array_free(via_gather);
    }
}

test "qsa sparse attn: the config key is kv- and kb-INDEPENDENT (one build per width)" {
    // Nothing in the config reads kv or kb (the kernel takes them at runtime), and kv grows
    // every decode round: same width, any kv, any kb => exactly one build.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    const ratio: c_int = 4;
    var prng = std.Random.DefaultPrng.init(0xC0F_9E15);
    const rnd = prng.random();

    const k_pool = try testRandWeightBf16(rnd, &[_]c_int{ 1, 2, 20000, 256 }, s);
    defer _ = mlx.mlx_array_free(k_pool);
    const v_pool = try testRandWeightBf16(rnd, &[_]c_int{ 1, 2, 20000, 256 }, s);
    defer _ = mlx.mlx_array_free(v_pool);
    var cache = try KVCache.initWithConfig(ta, 1, kv_quant.KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.bound(test_request_end);
    var full_view = try qsaAttnCacheFixture(ta, s, k_pool, v_pool, 20000, 10000, kv_quant.KVQuantConfig.affine(8), &cache);
    defer full_view.deinit();

    const Run = struct {
        fn once(st: mlx.mlx_stream, alloc: std.mem.Allocator, r: std.Random, src_view: DenseKVView, seq: c_int, kv: c_int, kb: c_int) !void {
            const q = try testRandWeightBf16(r, &[_]c_int{ 1, 24, seq, 256 }, st);
            defer _ = mlx.mlx_array_free(q);
            const bh = try qsaVerifyBlocksHost(alloc, r, seq, kv, kb, 4);
            defer alloc.free(bh);
            const bl = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, seq, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(bl);
            var prefix = try KvPrefixView.init(st, src_view, kv);
            defer prefix.deinit();
            const o = (try qsaSparseAttn(st, q, &prefix.view, bl, 4, 1.0)) orelse return error.SparseAttnDeclined;
            defer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_array_eval(o));
        }
    };
    _ = ratio;

    // Normalize first: one global cache shared with every other test in the file.
    try Run.once(s, ta, rnd, full_view, 6, 4096, 64);
    const base = qsaAttnCfgBuilds();
    for (0..3) |_| try Run.once(s, ta, rnd, full_view, 6, 4096, 64);
    try std.testing.expectEqual(base, qsaAttnCfgBuilds());
    // A growing kv at a fixed width is the served decode round.
    try Run.once(s, ta, rnd, full_view, 6, 8192, 64);
    try Run.once(s, ta, rnd, full_view, 6, 12288, 64);
    try Run.once(s, ta, rnd, full_view, 6, 20000, 64);
    try std.testing.expectEqual(base, qsaAttnCfgBuilds());
    try Run.once(s, ta, rnd, full_view, 6, 20000, 128);
    try std.testing.expectEqual(base, qsaAttnCfgBuilds());
    // A new width is a new grid, new output shapes and a new NSPLIT.
    try Run.once(s, ta, rnd, full_view, 7, 4096, 64);
    try std.testing.expectEqual(base + 1, qsaAttnCfgBuilds());
    // Coming back to a width already built is free (the LRU).
    try Run.once(s, ta, rnd, full_view, 6, 4096, 64);
    try std.testing.expectEqual(base + 1, qsaAttnCfgBuilds());
    try Run.once(s, ta, rnd, full_view, 3, 4096, 64);
    const after_three = qsaAttnCfgBuilds();
    for (0..3) |_| {
        try Run.once(s, ta, rnd, full_view, 6, 4096, 64);
        try Run.once(s, ta, rnd, full_view, 7, 4096, 64);
        try Run.once(s, ta, rnd, full_view, 3, 4096, 64);
    }
    try std.testing.expectEqual(after_three, qsaAttnCfgBuilds());
    // Past SLOTS distinct widths the LRU evicts.
    try std.testing.expect(@TypeOf(attn_kernels.qsa_attn_cfgs).SLOTS == 4);
}

test "takeContig releases `view` exactly once on every faulted op (CPU stream, no GPU)" {
    // Driven with the fault injector at `mlx.check`: `arm(k)` fails the k-th checked call, so
    // the sweep walks every error path. On the pre-fix shape k = 2 double-frees and aborts.
    const s = mlx.engine.stream();
    const rows = 8;
    const cols = 4;
    var host: [rows * cols]f32 = undefined;
    for (&host, 0..) |*v, n| v.* = @floatFromInt(n);
    const shape = [_]c_int{ rows, cols };
    const srcarr = mlx.mlx_array_new_data(&host, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(srcarr);
    var idx_host = [_]u32{ 5, 0, 3, 3 };
    const ish = [_]c_int{idx_host.len};
    const idx = mlx.mlx_array_new_data(&idx_host, &ish, 1, .uint32);
    defer _ = mlx.mlx_array_free(idx);

    const c0 = mlx.op_count.load(.monotonic);
    const warm = try takeContig(s, srcarr, idx, 0);
    const n_ops = mlx.op_count.load(.monotonic) - c0;
    try mlx.check(mlx.mlx_array_eval(warm));
    try testing.expectEqual(@as(c_int, idx_host.len), mlx.getShape(warm)[0]);
    _ = mlx.mlx_array_free(warm);
    try testing.expectEqual(@as(u64, 2), n_ops);

    var fired: usize = 0;
    var k: u64 = 1;
    while (k <= n_ops) : (k += 1) {
        mlx.fault.arm(k);
        const r = takeContig(s, srcarr, idx, 0);
        const did = mlx.fault.didFire();
        mlx.fault.disarm();
        if (r) |ok| {
            _ = mlx.mlx_array_free(ok);
        } else |err| {
            try testing.expectEqual(error.TensorError, err);
            try testing.expect(did);
            fired += 1;
        }
    }
    try testing.expectEqual(@as(usize, 2), fired);
}

test "qsa score sheet budget: the env parser, and the row chunk it buys at nb 95k" {
    const t = std.testing;
    qwen4_qsa_select.qsa_score_fused_override = false;
    defer qwen4_qsa_select.qsa_score_fused_override = null;
    try t.expectEqual(QSA_SCORE_SHEET_BUDGET_MB_DEFAULT, qsaScoreSheetMbFrom(null));
    try t.expectEqual(QSA_SCORE_SHEET_BUDGET_MB_DEFAULT, qsaScoreSheetMbFrom(""));
    try t.expectEqual(QSA_SCORE_SHEET_BUDGET_MB_DEFAULT, qsaScoreSheetMbFrom("wide"));
    try t.expectEqual(QSA_SCORE_SHEET_BUDGET_MB_DEFAULT, qsaScoreSheetMbFrom("0"));
    try t.expectEqual(@as(u64, 1024), qsaScoreSheetMbFrom("1024"));
    try t.expectEqual(QSA_SCORE_SHEET_BUDGET_MB_MAX, qsaScoreSheetMbFrom("999999"));

    // Flash-Next at the 374k rung: nb 95801, n_idx 4, chunk 4096. At 256 MB the sheet fits
    // ~175 rows, so one chunk is 24 indexer passes; at 1024 MB it is 6.
    const n_idx: u64 = 4;
    const nb: u64 = 383205 / 4;
    const chunk: u64 = 4096;
    const prev = qwen4_qsa_select.qsa_score_sheet_mb_override;
    defer qwen4_qsa_select.qsa_score_sheet_mb_override = prev;

    qwen4_qsa_select.qsa_score_sheet_mb_override = 256;
    const rows_256 = qsaScoreRowsPerChunk(n_idx, nb, chunk, 128);
    qwen4_qsa_select.qsa_score_sheet_mb_override = 1024;
    const rows_1024 = qsaScoreRowsPerChunk(n_idx, nb, chunk, 128);

    try t.expectEqual(@as(u64, (256 << 20) / (4 * nb * 4)), rows_256);
    try t.expectEqual(rows_256 * 4, rows_1024);
    try t.expect(rows_256 < chunk and rows_1024 < chunk); // both still row-chunked
    const passes = struct {
        fn f(rows: u64, c: u64) u64 {
            return (c + rows - 1) / rows;
        }
    }.f;
    try t.expectEqual(@as(u64, 24), passes(rows_256, chunk));
    try t.expectEqual(@as(u64, 6), passes(rows_1024, chunk));

    // A wider sheet must be billed: the admission guard reads the same budget, at the cells it buys.
    qwen4_qsa_select.qsa_score_sheet_mb_override = 256;
    const bill_256 = qsaPrefillTransientBytes(n_idx, chunk, 383205, 4, 128);
    qwen4_qsa_select.qsa_score_sheet_mb_override = 1024;
    const bill_1024 = qsaPrefillTransientBytes(n_idx, chunk, 383205, 4, 128);
    try t.expect(bill_1024 > bill_256);
    try t.expectEqual(((1024 << 20) / (n_idx * 4) - (256 << 20) / (n_idx * 4)) * 4 * (n_idx * 2 + 4), bill_1024 - bill_256);

    qwen4_qsa_select.qsa_score_sheet_mb_override = 4096;
    try t.expectEqual(@as(u64, 64), qsaScoreRowsPerChunk(n_idx, 1024, 64, 128));
    try t.expectEqual(@as(u64, 16), qsaScoreRowsPerChunk(n_idx, 1 << 30, 4096, 128));
}

test "qsa score fused: unsupported indexer geometry falls back to the composed chain" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var xfm = testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.allocator = testing.allocator;
    qwen4_state.of(&xfm).qsa_score_bank_builds = 0;
    const saved_fused = qwen4_qsa_select.qsa_score_fused_override;
    const saved_sheet = qwen4_qsa_select.qsa_score_sheet_mb_override;
    const matrix = @import("sushi_trellis").device.forceMatrix(null);
    defer {
        qwen4_qsa_select.qsa_score_fused_override = saved_fused;
        matrix.end();
        qwen4_qsa_select.qsa_score_sheet_mb_override = saved_sheet;
    }
    qwen4_qsa_select.qsa_score_sheet_mb_override = QSA_SCORE_SHEET_BUDGET_MB_DEFAULT;
    qwen4_qsa_select.qsa_score_fused_override = true;

    const fwd: u64 = 4096;
    const kv: u64 = 262144 * 4;
    const ratio: u64 = 4;
    qwen4_qsa_select.qsa_score_fused_override = false;
    const composed_n2 = qsaPrefillTransientBytes(2, fwd, kv, ratio, 128);
    const composed_hd64 = qsaPrefillTransientBytes(4, fwd, kv, ratio, 64);
    const composed_rows_n2 = qsaScoreRowsPerChunk(2, kv / ratio, fwd, 128);
    const composed_rows_hd64 = qsaScoreRowsPerChunk(4, kv / ratio, fwd, 64);
    qwen4_qsa_select.qsa_score_fused_override = true;
    try testing.expect(!qsaScoreFusedActiveFor(1, 2, 128));
    try testing.expect(!qsaScoreFusedActiveFor(1, 4, 64));
    try testing.expectEqual(composed_n2, qsaPrefillTransientBytes(2, fwd, kv, ratio, 128));
    try testing.expectEqual(composed_hd64, qsaPrefillTransientBytes(4, fwd, kv, ratio, 64));
    try testing.expectEqual(composed_rows_n2, qsaScoreRowsPerChunk(2, kv / ratio, fwd, 128));
    try testing.expectEqual(composed_rows_hd64, qsaScoreRowsPerChunk(4, kv / ratio, fwd, 64));

    var cfg2 = model_mod.ModelConfig{};
    cfg2.num_hidden_layers = 48;
    cfg2.full_attention_interval = 4;
    cfg2.indexer_budget = 2048;
    cfg2.indexer_n_heads = 2;
    cfg2.indexer_head_dim = 128;
    cfg2.indexer_compress_ratio = 4;
    const bank2 = cfg2.qsaScoreBankBytesPerToken();
    try testing.expect(bank2 > 0);
    var cfg64 = cfg2;
    cfg64.indexer_n_heads = 4;
    cfg64.indexer_head_dim = 64;
    try testing.expect(cfg64.qsaScoreBankBytesPerToken() > 0);

    var prng = std.Random.DefaultPrng.init(0x6E01);
    const rnd = prng.random();
    const nb: c_int = 32;
    const rows: c_int = 4;
    {
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = test_request_end, .reserve_rows = 256 }) };
        defer ssmFreeQsaState(&entry);
        entry.qsa_ratio = 4;
        const pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, 128 }, s);
        defer _ = mlx.mlx_array_free(pooled);
        try qwen4_qsa_state.qsaAppendPooled(&xfm, &entry, pooled, 0);
        const fused = qsaScoreFusedActiveFor(1, 2, 128);
        try testing.expect(!fused);
        _ = try qwen4_qsa_state.qsaScoreOperand(&xfm, &entry, 1, nb, 128, fused);
        const bank = qwen4_qsa_state.qsaAccelConst(&entry).score_bank;
        try testing.expect(bank.ctx != null);
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 2, rows, 128 }, s);
        defer _ = mlx.mlx_array_free(q);
        const sheet = try qsaScoreSheet(s, q, pooled, bank, fused);
        defer _ = mlx.mlx_array_free(sheet);
        const want = try qsaScoreSheetComposed(s, q, bank);
        defer _ = mlx.mlx_array_free(want);
        try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(sheet, want, s));
    }
    {
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = test_request_end, .reserve_rows = 256 }) };
        defer ssmFreeQsaState(&entry);
        entry.qsa_ratio = 4;
        const pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, 64 }, s);
        defer _ = mlx.mlx_array_free(pooled);
        try qwen4_qsa_state.qsaAppendPooled(&xfm, &entry, pooled, 0);
        const fused = qsaScoreFusedActiveFor(1, 4, 64);
        try testing.expect(!fused);
        _ = try qwen4_qsa_state.qsaScoreOperand(&xfm, &entry, 1, nb, 64, fused);
        const bank = qwen4_qsa_state.qsaAccelConst(&entry).score_bank;
        try testing.expect(bank.ctx != null);
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, 64 }, s);
        defer _ = mlx.mlx_array_free(q);
        const sheet = try qsaScoreSheet(s, q, pooled, bank, fused);
        defer _ = mlx.mlx_array_free(sheet);
        const want = try qsaScoreSheetComposed(s, q, bank);
        defer _ = mlx.mlx_array_free(want);
        try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(sheet, want, s));
    }
    {
        var entry: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_ext = qwen4_qsa_state.qsaAccelSlot(.{ .end_rows = test_request_end, .reserve_rows = 256 }) };
        defer ssmFreeQsaState(&entry);
        entry.qsa_ratio = 4;
        const pooled = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, 128 }, s);
        defer _ = mlx.mlx_array_free(pooled);
        try qwen4_qsa_state.qsaAppendPooled(&xfm, &entry, pooled, 0);
        try mlx.check(mlx.mlx_array_eval(pooled));
        const q_bf = try attn256RandBf16(rnd, &[_]c_int{ 1, 4, rows, 128 }, s);
        defer _ = mlx.mlx_array_free(q_bf);
        var q32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q32);
        try mlx.check(mlx.mlx_astype(&q32, q_bf, .float32, s));
        const fused = qsaScoreFusedEligibleFrom(q32, entry.qsa_pooled) and
            qsaPooledRowContiguous(entry.qsa_pooled) and mlx.streamIsGpu(s);
        try testing.expect(!fused);
        _ = try qwen4_qsa_state.qsaScoreOperand(&xfm, &entry, 1, nb, 128, fused);
        const bank = qwen4_qsa_state.qsaAccelConst(&entry).score_bank;
        try testing.expect(bank.ctx != null);
        const sheet = try qsaScoreSheet(s, q32, pooled, bank, fused);
        defer _ = mlx.mlx_array_free(sheet);
        const want = try qsaScoreSheetComposed(s, q32, bank);
        defer _ = mlx.mlx_array_free(want);
        try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(sheet, want, s));
    }
}

test "QSA verify rows are bit-identical to decode at both KV tile sizes" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const a = testing.allocator;
    const old_kernel = qwen4_qsa_state.shared().qsa_attn_kernel_override;
    const old_decode = qwen4_qsa_gather.qsaDecodeGatherOverridePtr().*;
    const old_verify = qsaVerifyGatherOverridePtr().*;
    const old_bk = qsa_attn_bk_override;
    const old_split = qsa_attn_nsplit_override;
    qwen4_qsa_state.shared().qsa_attn_kernel_override = true;
    qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = true;
    qsaVerifyGatherOverridePtr().* = true;
    qsa_attn_nsplit_override = 16;
    defer qwen4_qsa_state.shared().qsa_attn_kernel_override = old_kernel;
    defer qwen4_qsa_gather.qsaDecodeGatherOverridePtr().* = old_decode;
    defer qsaVerifyGatherOverridePtr().* = old_verify;
    defer qsa_attn_bk_override = old_bk;
    defer qsa_attn_nsplit_override = old_split;
    const length: c_int = 40003;
    const kb: c_int = 512;
    const kd = try qkvIdentityArray(s, 2, length, 256, 0.1, .bfloat16);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try qkvIdentityArray(s, 2, length, 256, 3.7, .bfloat16);
    defer _ = mlx.mlx_array_free(vd);
    var random = std.Random.DefaultPrng.init(0x05a51);
    var qs: [7]mlx.mlx_array = @splat(.{ .ctx = null });
    var blks: [7]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (0..7) |wi| {
        if (qs[wi].ctx != null) _ = mlx.mlx_array_free(qs[wi]);
        if (blks[wi].ctx != null) _ = mlx.mlx_array_free(blks[wi]);
    };
    for (2..9, 0..) |wi, idx| {
        const width: c_int = @intCast(wi);
        qs[idx] = try qkvIdentityArray(s, 24, width, 256, 1.3, .bfloat16);
        const block_ids = try qsaVerifyBlocksHost(a, random.random(), width, length, kb, 4);
        defer a.free(block_ids);
        blks[idx] = mlx.mlx_array_new_data(block_ids.ptr, &[_]c_int{ 1, width, kb }, 3, .int32);
    }
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8), .{ .scheme = .affine, .bits = 8, .group_size = 32 } }) |config| {
        var cache = try KVCache.initWithConfig(a, 1, config);
        defer cache.deinit();
        cache.bound(test_request_end);
        var view = try qsaAttnCacheFixture(a, s, kd, vd, length, 20000, config, &cache);
        defer view.deinit();
        for ([_]c_int{ 16, 32 }) |bk| {
            qsa_attn_bk_override = bk;
            var flags: [35]mlx.mlx_array = @splat(.{ .ctx = null });
            var metas: [35]struct { width: c_int, row: c_int } = undefined;
            var n_flags: usize = 0;
            defer for (flags[0..n_flags]) |f| {
                _ = mlx.mlx_array_free(f);
            };
            for (2..9, 0..) |wi, idx| {
                const width: c_int = @intCast(wi);
                const q = qs[idx];
                const blocks = blks[idx];
                const together = try qsaIdentityServingArm(s, q, &view, blocks);
                defer _ = mlx.mlx_array_free(together);
                for (0..wi) |ri| {
                    const row: c_int = @intCast(ri);
                    var prefix = try KvPrefixView.init(s, view, length - width + row + 1);
                    defer prefix.deinit();
                    const qr = try sliceAttentionSeq(s, q, row, row + 1);
                    defer _ = mlx.mlx_array_free(qr);
                    var br = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(br);
                    try mlx.check(mlx.mlx_slice(&br, blocks, &[_]c_int{ 0, row, 0 }, 3, &[_]c_int{ 1, row + 1, kb }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                    const serial = try qsaIdentityServingArm(s, qr, &prefix.view, br);
                    defer _ = mlx.mlx_array_free(serial);
                    const actual = try sliceAttentionSeq(s, together, row, row + 1);
                    defer _ = mlx.mlx_array_free(actual);
                    flags[n_flags] = try qsaTestBitEqualFlag(s, serial, actual);
                    metas[n_flags] = .{ .width = width, .row = row };
                    n_flags += 1;
                }
            }
            const fvec = mlx.mlx_vector_array_new_data(&flags, n_flags);
            defer _ = mlx.mlx_vector_array_free(fvec);
            try mlx.check(mlx.mlx_eval(fvec));
            for (flags[0..n_flags], metas[0..n_flags]) |f, m| {
                var ok = false;
                try mlx.check(mlx.mlx_array_item_bool(&ok, f));
                if (!ok) {
                    std.debug.print("QSA kv={d} gs={d} BK={d} width={d} row={d}\n", .{ config.bits, config.group_size, bk, m.width, m.row });
                    return error.RowNotBitIdentical;
                }
            }
        }
    }
}

test "QSA aligned sparse attention past the budget reads only the quant triples: a deferred view stays deferred, same bytes" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const a = testing.allocator;
    const budget: c_int = 64;
    const ratio: c_int = 4;
    const length: c_int = 300;
    var random = std.Random.DefaultPrng.init(0x5eed);
    const kd = try qkvIdentityArray(s, 2, length, 256, 0.7, .bfloat16);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try qkvIdentityArray(s, 2, length, 256, 1.7, .bfloat16);
    defer _ = mlx.mlx_array_free(vd);
    for ([_]c_int{ 1, 8 }) |width| {
        var built_cache = try KVCache.initWithConfig(a, 1, KVQuantConfig.affine(8));
        defer built_cache.deinit();
        built_cache.bound(test_request_end);
        var built = try built_cache.update(0, kd, vd, s, 0);
        defer built.deinit();
        var packed_cache = try KVCache.initWithConfig(a, 1, KVQuantConfig.affine(8));
        defer packed_cache.deinit();
        packed_cache.bound(test_request_end);
        var deferred = try packed_cache.updatePacked(0, kd, vd, s, 0);
        defer deferred.deinit();
        const q = try qkvIdentityArray(s, 24, width, 256, 0.31, .bfloat16);
        defer _ = mlx.mlx_array_free(q);
        const bh = try qsaVerifyBlocksHost(a, random.random(), width, length, budget / ratio, ratio);
        defer a.free(bh);
        const blocks = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, width, budget / ratio }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        const want = (try qsaAlignedSparseAttn(s, q, &built, blocks, ratio, 1.0 / 16.0, budget)) orelse return error.QsaDeclined;
        defer _ = mlx.mlx_array_free(want);
        const got = (try qsaAlignedSparseAttn(s, q, &deferred, blocks, ratio, 1.0 / 16.0, budget)) orelse return error.QsaDeclined;
        defer _ = mlx.mlx_array_free(got);
        try testing.expect(deferred.isDeferred());
        try qkvExpectBitsEqual(s, want, got);
    }
}

test "QSA verify preserves serial arithmetic across the sparse budget boundary" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const a = testing.allocator;
    const budget: c_int = 64;
    const ratio: c_int = 4;
    const width: c_int = 8;
    const length: c_int = 71;
    var random = std.Random.DefaultPrng.init(0xb0d9e7);
    for ([_]KVQuantConfig{ KVQuantConfig.dense, KVQuantConfig.affine(8), KVQuantConfig.dense }, [_]c_int{ 24, 24, 8 }) |config, heads| {
        var cache = try KVCache.initWithConfig(a, 1, config);
        defer cache.deinit();
        cache.bound(test_request_end);
        const kd = try qkvIdentityArray(s, 2, length, 256, 0.7, .bfloat16);
        defer _ = mlx.mlx_array_free(kd);
        const vd = try qkvIdentityArray(s, 2, length, 256, 1.7, .bfloat16);
        defer _ = mlx.mlx_array_free(vd);
        var view = try qsaAttnCacheFixture(a, s, kd, vd, length, 32, config, &cache);
        defer view.deinit();
        const q = try qkvIdentityArray(s, heads, width, 256, 0.31, .bfloat16);
        defer _ = mlx.mlx_array_free(q);
        const bh = try qsaVerifyBlocksHost(a, random.random(), width, length, budget / ratio, ratio);
        defer a.free(bh);
        const blocks = mlx.mlx_array_new_data(bh.ptr, &[_]c_int{ 1, width, budget / ratio }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        const together = (try qsaAlignedSparseAttn(s, q, &view, blocks, ratio, 1.0 / 16.0, budget)) orelse return error.QsaVerifyDeclined;
        defer _ = mlx.mlx_array_free(together);
        for (0..@intCast(width)) |ri| {
            const row: c_int = @intCast(ri);
            const length_r = length - width + row + 1;
            var prefix = try KvPrefixView.init(s, view, length_r);
            defer prefix.deinit();
            const qr = try sliceAttentionSeq(s, q, row, row + 1);
            defer _ = mlx.mlx_array_free(qr);
            var br = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(br);
            try mlx.check(mlx.mlx_slice(&br, blocks, &[_]c_int{ 0, row, 0 }, 3, &[_]c_int{ 1, row + 1, budget / ratio }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var serial = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(serial);
            if (length_r <= budget + ratio - 1 and (prefix.view.hasQuantTriple() or heads == 24)) {
                _ = mlx.mlx_array_free(serial);
                serial = (try qsaDenseAttnWith(s, qr, &prefix.view, 1.0 / 16.0, false)) orelse return error.SplitKDeclined;
            } else if (length_r <= budget + ratio - 1) {
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&serial, qr, prefix.view.kArr(), prefix.view.vArr(), 1.0 / 16.0, "", .{ .ctx = null }, .{ .ctx = null }, false, s));
            } else {
                const result = try qsaIdentityServingArm(s, qr, &prefix.view, br);
                _ = mlx.mlx_array_free(serial);
                serial = result;
            }
            const actual = try sliceAttentionSeq(s, together, row, row + 1);
            defer _ = mlx.mlx_array_free(actual);
            try qkvExpectBitsEqual(s, serial, actual);
        }
    }
}

/// A unit test's cache stands for one request whose end lies past every row the test writes: the +25% policy alone
/// sizes its grows (`KVCache.heldRows`).
const test_request_end: usize = 1 << 20;

test "qsa sparse attn: loader simdgroup ladder scales inversely with grid size and stays bit-exact" {
    defer qsa_attn_simdgroups_override = null;
    qsa_attn_simdgroups_override = null;
    const host_prof = device.current();

    // Unknown / Base / Pro / 32c Max (0, 8, 14, 32 -> floored at 32 cores: tiers at 32, 96, 192 TGs).
    for ([_]u32{ 0, 8, 14, 32 }) |c| {
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnSimdgroupsForCores(1, 2, 2, 16, c));
        try std.testing.expectEqual(@as(c_int, 4), qsaAttnSimdgroupsForCores(2, 2, 2, 16, c));
        try std.testing.expectEqual(@as(c_int, 4), qsaAttnSimdgroupsForCores(3, 2, 2, 16, c));
        try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(4, 2, 1, 16, c));
        try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(6, 2, 1, 16, c));
        try std.testing.expectEqual(@as(c_int, 1), qsaAttnSimdgroupsForCores(7, 2, 1, 16, c));
        try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(8, 2, 2, 16, c));
    }
    // 38c M2 Max / 40c M5 Max (tiers at 38..40, 114..120, 228..240 TGs):
    for ([_]u32{ 38, 40 }) |c| {
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnSimdgroupsForCores(1, 2, 2, 16, c));
        try std.testing.expectEqual(@as(c_int, 4), qsaAttnSimdgroupsForCores(2, 2, 2, 16, c));
        try std.testing.expectEqual(@as(c_int, 4), qsaAttnSimdgroupsForCores(3, 2, 2, 16, c));
        try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(4, 2, 1, 16, c));
        try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(7, 2, 1, 16, c));
        try std.testing.expectEqual(@as(c_int, 1), qsaAttnSimdgroupsForCores(8, 2, 1, 16, c));
    }
    // 64c M1/M5 Ultra (tiers at 64, 192, 384 TGs):
    try std.testing.expectEqual(@as(c_int, 16), qsaAttnSimdgroupsForCores(2, 2, 1, 16, 64));
    try std.testing.expectEqual(@as(c_int, 4), qsaAttnSimdgroupsForCores(3, 2, 1, 16, 64));
    try std.testing.expectEqual(@as(c_int, 4), qsaAttnSimdgroupsForCores(6, 2, 1, 16, 64));
    try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(7, 2, 1, 16, 64));
    try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(12, 2, 1, 16, 64));
    try std.testing.expectEqual(@as(c_int, 1), qsaAttnSimdgroupsForCores(13, 2, 1, 16, 64));
    // 76c M2 Ultra & 80c M3/M4/M5 Ultra (tiers at 76..80, 228..240, 456..480 TGs):
    for ([_]u32{ 76, 80 }) |c| {
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnSimdgroupsForCores(2, 2, 1, 16, c));
        try std.testing.expectEqual(@as(c_int, 4), qsaAttnSimdgroupsForCores(3, 2, 1, 16, c));
        try std.testing.expectEqual(@as(c_int, 4), qsaAttnSimdgroupsForCores(7, 2, 1, 16, c));
        try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(8, 2, 1, 16, c));
        try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(14, 2, 1, 16, c));
        try std.testing.expectEqual(@as(c_int, 1), qsaAttnSimdgroupsForCores(16, 2, 1, 16, c));
    }
    // >256-core cap (512 -> capped at 256 cores: 256, 768, 1536 TGs):
    try std.testing.expectEqual(@as(c_int, 16), qsaAttnSimdgroupsForCores(8, 2, 1, 16, 512));
    try std.testing.expectEqual(@as(c_int, 4), qsaAttnSimdgroupsForCores(9, 2, 1, 16, 512));
    try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(25, 2, 1, 16, 512));
    try std.testing.expectEqual(@as(c_int, 1), qsaAttnSimdgroupsForCores(49, 2, 1, 16, 512));

    // Deterministic device.withProfile routing for qsaAttnSimdgroups:
    {
        var prof80 = host_prof;
        prof80.gpu_cores = 80;
        const s80 = device.withProfile(prof80);
        defer s80.end();
        try std.testing.expectEqual(@as(c_int, 16), qsaAttnSimdgroups(2, 2, 1, 16));
        try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroups(2, 2, 1, qsaAttnNSplitFor(2, 2)));
    }

    // Overflow, non-positive, nsg floor/ceiling, and override clamping:
    try std.testing.expectEqual(@as(c_int, 6), qsaAttnSimdgroupsForCores(4, 2, 6, 16, 38));
    try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(std.math.maxInt(c_int), 2, 2, 16, 40));
    try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(65536, 1024, 2, 64, 80));
    try std.testing.expectEqual(@as(c_int, 16), qsaAttnSimdgroupsForCores(std.math.minInt(c_int), -1, 2, 1, 40));
    try std.testing.expectEqual(@as(c_int, 16), qsaAttnSimdgroupsForCores(0, 0, 0, 0, 0));
    try std.testing.expectEqual(@as(c_int, 1), qsaAttnSimdgroupsForCores(100, 2, -3, 16, 40));
    try std.testing.expectEqual(@as(c_int, 32), qsaAttnSimdgroupsForCores(100, 2, 64, 16, 40));
    qsa_attn_simdgroups_override = 1;
    try std.testing.expectEqual(@as(c_int, 4), qsaAttnSimdgroupsForCores(1, 2, 4, 16, 40));
    qsa_attn_simdgroups_override = -5;
    try std.testing.expectEqual(@as(c_int, 2), qsaAttnSimdgroupsForCores(1, 2, 2, 16, 40));
    qsa_attn_simdgroups_override = 64;
    try std.testing.expectEqual(@as(c_int, 32), qsaAttnSimdgroupsForCores(1, 2, 2, 16, 40));
    qsa_attn_simdgroups_override = null;

    // GPU parity across NSGT in {16, 8, 4, 2} on affine(8), plus non-vacuous zero-late-compiles seal check on untouched affine(4).
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const a = testing.allocator;
    const budget: c_int = 128;
    const ratio: c_int = 4;
    const length: c_int = 256;
    const width: c_int = 4;
    var random = std.Random.DefaultPrng.init(0x5A17_9567);
    const kd = try qkvIdentityArray(s, 2, length, 256, 0.7, .bfloat16);
    defer _ = mlx.mlx_array_free(kd);
    const vd = try qkvIdentityArray(s, 2, length, 256, 1.7, .bfloat16);
    defer _ = mlx.mlx_array_free(vd);
    var cache = try KVCache.initWithConfig(a, 1, KVQuantConfig.affine(8));
    defer cache.deinit();
    cache.bound(test_request_end);
    var view = try cache.updatePacked(0, kd, vd, s, 0);
    defer view.deinit();
    const q = try qkvIdentityArray(s, 24, width, 256, 0.31, .bfloat16);
    defer _ = mlx.mlx_array_free(q);
    const bh = try qsaVerifyBlocksHost(a, random.random(), width, length, budget / ratio, ratio);
    defer a.free(bh);
    const blocks = try mlx.newData(bh.ptr, &[_]c_int{ 1, width, budget / ratio }, .int32);
    defer _ = mlx.mlx_array_free(blocks);

    qsa_attn_simdgroups_override = 2;
    const ref = (try qsaAlignedSparseAttn(s, q, &view, blocks, ratio, 1.0 / 16.0, budget)) orelse return error.QsaDeclined;
    defer _ = mlx.mlx_array_free(ref);
    for ([_]c_int{ 4, 8, 16 }) |nsgt| {
        qsa_attn_simdgroups_override = nsgt;
        const got = (try qsaAlignedSparseAttn(s, q, &view, blocks, ratio, 1.0 / 16.0, budget)) orelse return error.QsaDeclined;
        defer _ = mlx.mlx_array_free(got);
        try qkvExpectBitsEqual(s, ref, got);
    }
    qsa_attn_simdgroups_override = null;

    // Non-vacuous D97 seal check on untouched KVQuantConfig.affine(4) (NSG=1 so all 4 ladder rungs {12/16, 4, 2, 1}
    // are exercised under grant_cap = 384 -> granted = 12 across simulated 0..80-core profiles & adaptive/static nsplit).
    var cache4 = try KVCache.initWithConfig(a, 1, KVQuantConfig.affine(4));
    defer cache4.deinit();
    cache4.bound(test_request_end);
    var view4 = try cache4.updatePacked(0, kd, vd, s, 0);
    defer view4.deinit();

    attn_kernels.forgetQsaGrants();
    defer attn_kernels.forgetQsaGrants();
    defer {
        mlx.engine.kernel.testPtrs().grant_cap.* = std.math.maxInt(usize);
        mlx.engine.kernel.testPtrs().grant_cap_name.* = "";
    }
    mlx.engine.kernel.testPtrs().grant_cap.* = 384;
    mlx.engine.kernel.testPtrs().grant_cap_name.* = "sushi_attn_qsa256_qsplit";
    var cfg: model_mod.ModelConfig = .{};
    cfg.head_dim = 256;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 2;
    cfg.indexer_compress_ratio = 4;
    // Degenerate gqa > 64 must return cleanly without panicking or warming unserved variants.
    var bad_cfg = cfg;
    bad_cfg.num_attention_heads = 1024;
    try settleQsaAttnWidth(s, &bad_cfg, KVQuantConfig.affine(4));

    try settleQsaAttnWidth(s, &cfg, KVQuantConfig.affine(4));

    const test_widths = [_]c_int{ 1, 2, 3, 4, 7, 8, 13, 16 };
    var qws: [test_widths.len]mlx.mlx_array = undefined;
    var bws: [test_widths.len]mlx.mlx_array = undefined;
    var built_w: usize = 0;
    defer for (0..built_w) |i| {
        _ = mlx.mlx_array_free(qws[i]);
        _ = mlx.mlx_array_free(bws[i]);
    };
    for (test_widths, 0..) |w, i| {
        qws[i] = try qkvIdentityArray(s, 16, w, 256, 0.31, .bfloat16);
        errdefer _ = mlx.mlx_array_free(qws[i]);
        const bhw = try qsaVerifyBlocksHost(a, random.random(), w, length, budget / ratio, ratio);
        defer a.free(bhw);
        bws[i] = try mlx.newData(bhw.ptr, &[_]c_int{ 1, w, budget / ratio }, .int32);
        built_w += 1;
    }

    var stacked: [test_widths.len]mlx.mlx_array = @splat(.{});
    defer for (stacked) |q2| {
        if (q2.ctx != null) _ = mlx.mlx_array_free(q2);
    };
    for (test_widths, 0..) |w, i| {
        if (w < FUSED256_MIN_Q_LEN) stacked[i] = try trunk_mod.Trunk.concatAxis0(s, &.{ qws[i], qws[i] });
    }
    var views4 = [_]DenseKVView{ view4, view4 };
    const was_sealed = core.testPtrs().sealed.*;
    core.testPtrs().sealed.* = true;
    defer {
        core.testPtrs().sealed.* = was_sealed;
        mlx.engine.late_names.clear();
    }
    const late0 = mlx.engine.latePipelines();
    for ([_]u32{ 0, 14, 40, 64, 76, 80 }) |sim_cores| {
        var sim_prof = host_prof;
        sim_prof.gpu_cores = sim_cores;
        const sim_scope = device.withProfile(sim_prof);
        defer sim_scope.end();
        for ([_]bool{ false, true }) |adaptive| {
            for (0..test_widths.len) |i| {
                const out = (try qsaAlignedSparseAttnWith(s, qws[i], &view4, bws[i], ratio, 1.0 / 16.0, budget, adaptive)) orelse return error.QsaDeclined;
                defer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_array_eval(out));
                if (test_widths[i] >= FUSED256_MIN_Q_LEN) continue;
                const dense = (try qsaDenseAttnWith(s, qws[i], &view4, 1.0 / 16.0, adaptive)) orelse return error.QsaDeclined;
                defer _ = mlx.mlx_array_free(dense);
                try mlx.check(mlx.mlx_array_eval(dense));
                const batch = (try qsaDenseAttnBatchedWith(s, stacked[i], &views4, 1.0 / 16.0, adaptive)) orelse return error.SlotsDeclined;
                defer _ = mlx.mlx_array_free(batch);
                try mlx.check(mlx.mlx_array_eval(batch));
            }
        }
    }
    try testing.expectEqual(late0, mlx.engine.latePipelines());
}

test "qsaBatchedSlotsAttn and gather arms decline missing dense buffers, null-triple, malformed, and CPU inputs cleanly" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const prev_override = qsa_batched_slots_override;
    qsa_batched_slots_override = true;
    defer qsa_batched_slots_override = prev_override;

    var prng = std.Random.DefaultPrng.init(0x51a76);
    const rnd = prng.random();
    const q = try attn256RandBf16(rnd, &[_]c_int{ 2, 16, 1, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    var fx = try QsaBlockFixture.build(rnd, 1, 300, 5, 4);
    defer fx.deinit();
    const blks = [_]mlx.mlx_array{ fx.blocks, fx.blocks };

    // Dense view with kv_cap > 0 and null handles declines without OOB shape indexing.
    var dense_views = [_]DenseKVView{
        .{ .storage = .{ .borrowed = .{} }, .kv_cap = 384, .bits = 8, .group_size = 64 },
        .{ .storage = .{ .borrowed = .{} }, .kv_cap = 384, .bits = 8, .group_size = 64 },
    };
    try std.testing.expect((try qsaBatchedSlotsAttn(s, q, &dense_views, &blks, 4, 1.0 / 16.0, false)) == null);

    // Claimed quant view with null or non-4D k_q also declines cleanly.
    var null_triple_views = [_]DenseKVView{
        .{ .storage = .{ .deferred_affine = .{ .triples = .{} } }, .kv_cap = 384, .scheme = .affine, .bits = 8, .group_size = 64 },
        .{ .storage = .{ .deferred_affine = .{ .triples = .{} } }, .kv_cap = 384, .scheme = .affine, .bits = 8, .group_size = 64 },
    };
    try std.testing.expect((try qsaBatchedSlotsAttn(s, q, &null_triple_views, &blks, 4, 1.0 / 16.0, false)) == null);

    var bad_rank_views = [_]DenseKVView{
        .{ .storage = .{ .deferred_affine = .{ .triples = .{ .k_q = fx.blocks } } }, .kv_cap = 384, .scheme = .affine, .bits = 8, .group_size = 64 },
        .{ .storage = .{ .deferred_affine = .{ .triples = .{ .k_q = fx.blocks } } }, .kv_cap = 384, .scheme = .affine, .bits = 8, .group_size = 64 },
    };
    try std.testing.expect((try qsaBatchedSlotsAttn(s, q, &bad_rank_views, &blks, 4, 1.0 / 16.0, false)) == null);

    // Mixed slots (slot 0 4D k_q, slot 1 dense) decline cleanly.
    var mixed_views = [_]DenseKVView{
        .{ .storage = .{ .deferred_affine = .{ .triples = .{ .k_q = q } } }, .kv_cap = 384, .scheme = .affine, .bits = 8, .group_size = 64 },
        .{ .storage = .{ .borrowed = .{} }, .kv_cap = 384, .bits = 8, .group_size = 64 },
    };
    try std.testing.expect((try qsaBatchedSlotsAttn(s, q, &mixed_views, &blks, 4, 1.0 / 16.0, false)) == null);

    // Null/non-4D q_rope and CPU streams decline cleanly.
    try std.testing.expect((try qsaBatchedSlotsAttn(s, .{ .ctx = null }, &dense_views, &blks, 4, 1.0 / 16.0, false)) == null);
    try std.testing.expect((try qsaBatchedSlotsAttn(s, fx.blocks, &dense_views, &blks, 4, 1.0 / 16.0, false)) == null);
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    try std.testing.expect((try qsaBatchedSlotsAttn(cpu, q, &dense_views, &blks, 4, 1.0 / 16.0, false)) == null);

    // Sibling decode/verify gather arms also decline deferred/null-triple views cleanly.
    const q1 = try attn256RandBf16(rnd, &[_]c_int{ 1, 16, 1, 256 }, s);
    defer _ = mlx.mlx_array_free(q1);
    const q2 = try attn256RandBf16(rnd, &[_]c_int{ 1, 16, 2, 256 }, s);
    defer _ = mlx.mlx_array_free(q2);
    var fx2 = try QsaBlockFixture.build(rnd, 2, 300, 5, 4);
    defer fx2.deinit();
    const deferred_empty: DenseKVView = .{
        .storage = .{ .deferred_affine = .{ .triples = .{} } },
        .bits = 0,
        .group_size = 64,
    };
    try std.testing.expect((try qsaDecodeGatherAttn(s, q1, &deferred_empty, fx.blocks, 4, 1.0 / 16.0)) == null);
    try std.testing.expect((try qsaVerifyGatherAttn(s, q2, &deferred_empty, fx2.blocks, 4, 1.0 / 16.0)) == null);
    try std.testing.expect((try qsaSparseAttn(s, .{ .ctx = null }, &deferred_empty, fx.blocks, 4, 1.0 / 16.0)) == null);
}

test "sym_i8 gs=16: qwen4_moe (gqa=8) and qwen4_exp (gqa=12) parity across decode, verify, prefill, and odd tails" {
    try mlx.requireGpu();
    const prev_floor = qsa_verify_gather_min_kv_override;
    defer qsa_verify_gather_min_kv_override = prev_floor;
    qsa_verify_gather_min_kv_override = 0;
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5180_3200);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const scale: f32 = 1.0 / 16.0;
    const cfg = KVQuantConfig.symI8();

    const Geoms = struct { hq: c_int, kv: c_int, kb: c_int, qs: []const c_int };
    const geoms = [_]Geoms{
        .{ .hq = 16, .kv = 333, .kb = 8, .qs = &.{ 1, 2, 4, 8, 32, 256 } }, // qwen4_moe gqa=8, odd tail
        .{ .hq = 24, .kv = 333, .kb = 8, .qs = &.{ 1, 2, 4, 8, 32, 256 } }, // qwen4_exp gqa=12, odd tail
        .{ .hq = 16, .kv = 2112, .kb = 16, .qs = &.{2048} }, // qwen4_moe T=2048
        .{ .hq = 24, .kv = 2112, .kb = 16, .qs = &.{2048} }, // qwen4_exp T=2048
    };

    for (geoms) |g| {
        const k_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, g.kv, hd }, s);
        defer _ = mlx.mlx_array_free(k_dense);
        const v_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, g.kv, hd }, s);
        defer _ = mlx.mlx_array_free(v_dense);

        var cache = try KVCache.initWithConfig(ta, 1, cfg);
        defer cache.deinit();
        cache.bound(@intCast(g.kv));
        try cache.preallocateGlobalLayer(0, 1, hkv, hd, hd, .bfloat16, s);
        var view = try cache.updatePacked(0, k_dense, v_dense, s, 0);
        defer view.deinit();
        const t = view.quantTriples() orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(kv_quant.Scheme.sym_i8, view.scheme);
        try std.testing.expectEqual(@as(u8, 8), view.bits);
        try std.testing.expectEqual(@as(u32, 16), view.group_size);
        try std.testing.expect(t.k_biases.ctx == null);
        try std.testing.expect(t.v_biases.ctx == null);

        for (g.qs) |ql| {
            const q = try attn256RandBf16(rnd, &[_]c_int{ 1, g.hq, ql, hd }, s);
            defer _ = mlx.mlx_array_free(q);
            var fx = try QsaBlockFixture.build(rnd, ql, g.kv, g.kb, ratio);
            defer fx.deinit();

            const got_opt: ?mlx.mlx_array = if (ql == 1)
                try qsaDecodeGatherAttn(s, q, &view, fx.blocks, ratio, scale)
            else if (ql < FUSED256_MIN_Q_LEN)
                try qsaVerifyGatherAttn(s, q, &view, fx.blocks, ratio, scale)
            else
                try gatherQsa256Packed(s, q, &view, scale, fx.blocks, ratio);
            {
                const got = got_opt orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(got);
                const sh = mlx.getShape(got);
                try std.testing.expectEqual(@as(c_int, 1), sh[0]);
                try std.testing.expectEqual(g.hq, sh[1]);
                try std.testing.expectEqual(ql, sh[2]);
                try std.testing.expectEqual(hd, sh[3]);
                try mlx.check(mlx.mlx_array_eval(got));
                // Compare decode/verify/small-prefill against dense dequantized reference.
                if (ql <= 256) {
                    const kd = try kv_quant.dequantizeSymI8(s, t.k_q, t.k_scales, cfg.group_size, .bfloat16);
                    defer _ = mlx.mlx_array_free(kd);
                    const vd = try kv_quant.dequantizeSymI8(s, t.v_q, t.v_scales, cfg.group_size, .bfloat16);
                    defer _ = mlx.mlx_array_free(vd);
                    const ref = if (ql >= FUSED256_MIN_Q_LEN)
                        (try gatherQsa256(s, q, kd, vd, scale, fx.blocks, ratio)) orelse return error.TestUnexpectedResult
                    else blk: {
                        const mask = try qsaMaskFromBlocks(s, fx.blocks, g.kv, ratio);
                        defer _ = mlx.mlx_array_free(mask);
                        var out = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(out);
                        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, kd, vd, scale, "array", mask, .{ .ctx = null }, false, s));
                        break :blk out;
                    };
                    defer _ = mlx.mlx_array_free(ref);
                    const max_diff = try attn256MaxDiff(got, ref, s);
                    try std.testing.expect(std.math.isFinite(max_diff) and max_diff < 0.08);
                }
            }
        }
    }
}

test "sym_i8 QSAFE restores per-head logits above half range across a partial tail" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    // One selected block, one sentinel and three tail keys. Only key zero contributes a logit and value.
    var keys: [11 * 256]u16 = @splat(0);
    var vals: [11 * 256]u16 = @splat(0);
    var queries: [12 * 256]u16 = @splat(0);
    keys[0] = 0x3900; // 2^-13
    vals[0] = 0x3f80; // 1
    queries[11 * 256] = 0x4800; // 2^17
    queries[7 * 256] = 0xc800;
    const k = try mlx.newData(&keys, &.{ 1, 1, 11, 256 }, .bfloat16);
    defer _ = mlx.mlx_array_free(k);
    const v = try mlx.newData(&vals, &.{ 1, 1, 11, 256 }, .bfloat16);
    defer _ = mlx.mlx_array_free(v);
    const q = try mlx.newData(&queries, &.{ 1, 12, 1, 256 }, .bfloat16);
    defer _ = mlx.mlx_array_free(q);
    const blocks = try mlx.newData(&[_]i32{ 0, std.math.maxInt(i32) }, &.{ 1, 1, 2 }, .int32);
    defer _ = mlx.mlx_array_free(blocks);
    var cache = try KVCache.initWithConfig(testing.allocator, 1, .engine_default);
    defer cache.deinit();
    cache.bound(11);
    var view = try cache.updatePacked(0, k, v, s, 0);
    defer view.deinit();
    const saved = qwen4_qsa_gather.qsa_nax_override;
    defer qwen4_qsa_gather.qsa_nax_override = saved;
    for ([_]bool{ false, true }) |nax| {
        if (nax and !trunk_mod.verifyQmmNaxAvailable()) continue;
        qwen4_qsa_gather.qsa_nax_override = nax;
        const out = (try gatherQsa256Packed(s, q, &view, 1.0 / 16.0, blocks, 4)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(out);
        try testing.expectEqual(nax, qwen4_qsa_gather.qsa_gather_used_nax);
        var data: [12 * 256]f32 = undefined;
        try test_support.testReadF32(out, &data, s);
        for (0..12) |h| {
            const score: f32 = if (h == 11) 127.0 / 128.0 else if (h == 7) -127.0 / 128.0 else 0;
            try testing.expectApproxEqAbs(@exp(score) / (6 + @exp(score)), data[h * 256], 0.003);
        }
    }
}

test "sym_i8 gs=16: fused split-K solo, dense, crossing aligned, and batched slots match dequantized reference" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const ta = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5180_9911);
    const rnd = prng.random();
    const ratio: c_int = 4;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const scale: f32 = 1.0 / 16.0;
    const cfg = KVQuantConfig.symI8();

    for ([_]c_int{ 16, 24 }) |hq| {
        const kv: c_int = 333;
        const kb: c_int = 8;
        const k_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kv, hd }, s);
        defer _ = mlx.mlx_array_free(k_dense);
        const v_dense = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, kv, hd }, s);
        defer _ = mlx.mlx_array_free(v_dense);
        var cache = try KVCache.initWithConfig(ta, 1, cfg);
        defer cache.deinit();
        cache.bound(@intCast(kv));
        try cache.preallocateGlobalLayer(0, 1, hkv, hd, hd, .bfloat16, s);
        var view = try cache.updatePacked(0, k_dense, v_dense, s, 0);
        defer view.deinit();

        const t = view.quantTriples() orelse return error.TestUnexpectedResult;
        const kd = try kv_quant.dequantizeSymI8(s, t.k_q, t.k_scales, cfg.group_size, .bfloat16);
        defer _ = mlx.mlx_array_free(kd);
        const vd = try kv_quant.dequantizeSymI8(s, t.v_q, t.v_scales, cfg.group_size, .bfloat16);
        defer _ = mlx.mlx_array_free(vd);
        const dview = DenseKVView.borrowed(kd, vd);

        for ([_]c_int{ 1, 4, 8 }) |ql| {
            const q = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, ql, hd }, s);
            defer _ = mlx.mlx_array_free(q);
            var fx = try QsaBlockFixture.build(rnd, ql, kv, kb, ratio);
            defer fx.deinit();

            // 1. Solo sparse split-K (`QUANT=2, SPARSE=1`) must engage and match dense split-K.
            const got_sparse = (try qsaSparseAttn(s, q, &view, fx.blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
            defer _ = mlx.mlx_array_free(got_sparse);
            const ref_sparse = (try qsaSparseAttn(s, q, &dview, fx.blocks, ratio, scale)) orelse return error.SparseAttnDeclined;
            defer _ = mlx.mlx_array_free(ref_sparse);
            try std.testing.expect((try attn256MaxDiff(got_sparse, ref_sparse, s)) < 0.02);

            // 2. Solo dense split-K (`QUANT=2, SPARSE=0`) must engage and match dense SDPA.
            const got_dense = (try qsaDenseAttnWith(s, q, &view, scale, false)) orelse return error.DenseAttnDeclined;
            defer _ = mlx.mlx_array_free(got_dense);
            const ref_dense = (try qsaDenseAttnWith(s, q, &dview, scale, false)) orelse return error.DenseAttnDeclined;
            defer _ = mlx.mlx_array_free(ref_dense);
            try std.testing.expect((try attn256MaxDiff(got_dense, ref_dense, s)) < 0.02);

            // 3. Crossing verify block (`qsaAlignedSparseAttnWith`, budget straddling the block).
            if (ql == 4) {
                const aligned = (try qsaAlignedSparseAttnWith(s, q, &view, fx.blocks, ratio, scale, 328, false)) orelse return error.AlignedAttnDeclined;
                defer _ = mlx.mlx_array_free(aligned);
                // Positions 329..330 are dense. Position 331 completes the next block.
                for ([_]mlx.mlx_array{ ref_dense, ref_sparse }, [_]c_int{ 0, 2 }) |reference, start| {
                    const want = try sliceAttentionSeq(s, reference, start, start + 2);
                    defer _ = mlx.mlx_array_free(want);
                    const got = try sliceAttentionSeq(s, aligned, start, start + 2);
                    defer _ = mlx.mlx_array_free(got);
                    try std.testing.expect((try attn256MaxDiff(got, want, s)) < 0.02);
                }
            }
        }

        // 4. Batched multi-slot split-K (`sushi_attn_qsa256_qsplit_slots`, `QUANT=2`) must match solo bit-for-bit.
        var cache2 = try KVCache.initWithConfig(ta, 1, cfg);
        defer cache2.deinit();
        cache2.bound(299);
        try cache2.preallocateGlobalLayer(0, 1, hkv, hd, hd, .bfloat16, s);
        const k2 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, 299, hd }, s);
        defer _ = mlx.mlx_array_free(k2);
        const v2 = try attn256RandBf16(rnd, &[_]c_int{ 1, hkv, 299, hd }, s);
        defer _ = mlx.mlx_array_free(v2);
        var view2 = try cache2.updatePacked(0, k2, v2, s, 0);
        defer view2.deinit();

        const ql: c_int = 4;
        const q0 = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, ql, hd }, s);
        defer _ = mlx.mlx_array_free(q0);
        const q1 = try attn256RandBf16(rnd, &[_]c_int{ 1, hq, ql, hd }, s);
        defer _ = mlx.mlx_array_free(q1);
        var fx0 = try QsaBlockFixture.build(rnd, ql, kv, kb, ratio);
        defer fx0.deinit();
        var fx1 = try QsaBlockFixture.build(rnd, ql, 299, kb, ratio);
        defer fx1.deinit();
        const solo0 = (try qsaSparseAttn(s, q0, &view, fx0.blocks, ratio, scale)) orelse return error.SlotsDeclined;
        defer _ = mlx.mlx_array_free(solo0);
        const solo1 = (try qsaSparseAttn(s, q1, &view2, fx1.blocks, ratio, scale)) orelse return error.SlotsDeclined;
        defer _ = mlx.mlx_array_free(solo1);
        const q_bat = try trunk_mod.Trunk.concatAxis0(s, &.{ q0, q1 });
        defer _ = mlx.mlx_array_free(q_bat);
        var views = [_]DenseKVView{ view, view2 };
        const blks = [_]mlx.mlx_array{ fx0.blocks, fx1.blocks };
        const bat = (try qsaBatchedSlotsAttn(s, q_bat, &views, &blks, ratio, scale, false)) orelse return error.SlotsDeclined;
        defer _ = mlx.mlx_array_free(bat);
        const ref_bat = try trunk_mod.Trunk.concatAxis0(s, &.{ solo0, solo1 });
        defer _ = mlx.mlx_array_free(ref_bat);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(bat, ref_bat, s));
    }
}

test "sym_i8 packed prefill respects the QSA NAX gate, gqa > 8 paired boundary, and cache bounds" {
    const view = DenseKVView{ .storage = .{ .deferred_affine = .{ .triples = .{} } }, .scheme = .sym_i8, .bits = 8, .group_size = 16 };
    const saved = qwen4_qsa_gather.qsa_nax_override;
    defer qwen4_qsa_gather.qsa_nax_override = saved;
    qwen4_qsa_gather.qsa_nax_override = false;
    try std.testing.expect(!qsaPackedGatherServesView(&view, 12, 4096, 65536, 512, 4));
    try std.testing.expect(qsaPackedGatherServesView(&view, 12, 4096, 65537, 512, 4));
    try std.testing.expect(!qsaPackedGatherServesView(&view, 8, 4096, 65536, 512, 4));
    try std.testing.expect(qsaPackedGatherServesView(&view, 8, 4096, 65537, 512, 4));
    qwen4_qsa_gather.qsa_nax_override = true;
    try std.testing.expect(!qsaPackedGatherServesView(&view, 12, 4096, 4095, 512, 4));
    // GQA 8 keeps paired BF16 NAX (`sushi_qsa_nax_precise`) at <= 64k and takes direct sym_i8 NAX past 64k.
    try std.testing.expect(!qsaPackedGatherServesView(&view, 8, 4096, 65536, 512, 4));
    try std.testing.expect(qsaPackedGatherServesView(&view, 8, 4096, 65537, 512, 4));
    // GQA 12 (unpaired BF16) takes direct sym_i8 NAX at <= 64k when sym_i8 NAX is available.
    try std.testing.expectEqual(
        trunk_mod.verifyQmmNaxAvailable() and trunk_mod.qsaNaxOsOk() and qwen4_qsa_gather.qsaNaxSymI8Enabled(),
        qsaPackedGatherServesView(&view, 12, 4096, 65536, 512, 4),
    );
    // Flipping sym_i8 NAX probe off disables sym_i8 packed gather without disabling affine/BF16 qsaNaxEnabled().
    if (trunk_mod.verifyQmmNaxAvailable() and trunk_mod.qsaNaxOsOk()) {
        const saved_fail = qwen4_qsa_gather.qsa_nax_probe_fail_override;
        const saved_flip = qwen4_qsa_gather.qsa_nax_probe_flip_sym_i8;
        defer {
            qwen4_qsa_gather.qsa_nax_probe_fail_override = saved_fail;
            qwen4_qsa_gather.qsa_nax_probe_flip_sym_i8 = saved_flip;
            qwen4_qsa_gather.qsaNaxProbeReset();
        }
        qwen4_qsa_gather.qsa_nax_probe_fail_override = false;
        qwen4_qsa_gather.qsa_nax_probe_flip_sym_i8 = true;
        qwen4_qsa_gather.qsaNaxProbeReset();
        try qwen4_qsa_gather.qsaNaxArm(mlx.gpuStream());
        try std.testing.expect(qwen4_qsa_gather.qsaNaxEnabled());
        try std.testing.expect(!qwen4_qsa_gather.qsaNaxSymI8Enabled());
        try std.testing.expect(!qsaPackedGatherServesView(&view, 12, 4096, 65536, 512, 4));
    }
    // Beyond sym_i8 NAX gqa cap (> 16), keep <= 64k on dense rebuild.
    try std.testing.expect(!qsaPackedGatherServesView(&view, 24, 4096, 65536, 512, 4));
}

test "splitAttnWith declines sym_i8 with group_size != 16" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var q_h: [1 * 8 * 1 * 256]u16 = @splat(0);
    const q = try mlx.newData(&q_h, &[_]c_int{ 1, 8, 1, 256 }, .bfloat16);
    defer _ = mlx.mlx_array_free(q);
    var kq_h: [1 * 2 * 4 * 64]u32 = @splat(0);
    const kq = try mlx.newData(&kq_h, &[_]c_int{ 1, 2, 4, 64 }, .uint32);
    defer _ = mlx.mlx_array_free(kq);
    var ks_h: [1 * 2 * 4 * 8]u16 = @splat(0x3c00);
    const ks = try mlx.newData(&ks_h, &[_]c_int{ 1, 2, 4, 8 }, .float16);
    defer _ = mlx.mlx_array_free(ks);
    const view = DenseKVView{
        .storage = .{ .deferred_affine = .{ .triples = .{
            .k_q = kq,
            .k_scales = ks,
            .v_q = kq,
            .v_scales = ks,
        } } },
        .scheme = .sym_i8,
        .bits = 8,
        .group_size = 32,
    };
    const out = try splitAttnWith(s, q, &view, .{}, 0, 1.0 / 16.0, false);
    defer if (out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try std.testing.expect(out == null);
}
