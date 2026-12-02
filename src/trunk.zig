const std = @import("std");
const expert_stream_mod = @import("expert_stream.zig");
const expert_usage = @import("expert_usage.zig");
const imatrix_capture = @import("imatrix.zig");
const fp8_block = @import("fp8_block.zig");
const trunk_stq = @import("trunk_stq.zig");
// The qwen4_exp MTP head shares the sidecar head's draft-rerank scheme
// (`mtp.rerankSelect` + `QLinear`), which reads only the TARGET's lm_head and
// so has no head-shaped state of its own. mtp.zig imports this file back for
// `Trunk`; neither type closes a comptime loop.
pub const mtp_mod = @import("mtp.zig");
const mlx = @import("mlx.zig");
const kv_quant = @import("kv_quant.zig");

const kv_cache = @import("kv_cache.zig");
const model_handle = @import("model_handle.zig");
pub const CaptureLayers = model_handle.CaptureLayers;
pub const ForwardCtx = model_handle.ForwardCtx;
const mlx_util = @import("mlx_util.zig");
pub const slidingDecodeMask = mlx_util.slidingDecodeMask;
pub const ssm_cache = @import("ssm_cache.zig");
const prefix_arch = @import("arch/prefix.zig");
const nax_gate = @import("nax_gate.zig");
const attn_kernels = @import("attn_kernels.zig");
const verify_qmm = @import("verify_qmm.zig");
const verify_moe = @import("verify_moe.zig");
const moe_router = @import("moe_router.zig");
const moe_gqmv = @import("moe_gqmv.zig");
const moe_stream_compute = @import("moe_stream_compute.zig");
const layer_weights = @import("layer_weights.zig");
const linear_mod = @import("linear.zig");
const Linear = linear_mod.Linear;
const forward_diag = @import("forward_diag.zig");
const arch_life = @import("arch/life.zig");
const arch_admission = @import("arch/admission.zig");
const arch_registry = @import("arch/registry.zig");
const arch_state_mod = @import("arch/arch_state.zig");
pub const DenseKVView = kv_cache.DenseKVView;
pub const KVCache = kv_cache.KVCache;
pub const Hold = kv_cache.Hold;
pub const Room = kv_cache.Room;
pub const KVCacheEntry = kv_cache.KVCacheEntry;
pub const KVCacheSnapshot = kv_cache.KVCacheSnapshot;
pub const KvPrefixView = kv_cache.KvPrefixView;
pub const MAX_BATCH_ROWS = kv_cache.MAX_BATCH_ROWS;
pub const ATTN_QSA256_KERNEL_HEADER = attn_kernels.ATTN_QSA256_KERNEL_HEADER;
pub const AttnPdArm = attn_kernels.AttnPdArm;
pub const FUSED256_MIN_Q_LEN = attn_kernels.FUSED256_MIN_Q_LEN;
pub const KV_UNPACK_HEADER = attn_kernels.KV_UNPACK_HEADER;
const BitsCache = layer_weights.BitsCache;
pub const DenseMlpWeights = layer_weights.DenseMlpWeights;
pub const FullAttnWeights = layer_weights.FullAttnWeights;
pub const HcWeights = layer_weights.HcWeights;
pub const LinearAttnWeights = layer_weights.LinearAttnWeights;
const DtypeCastCache = forward_diag.DtypeCastCache;
pub const MoeDecodeDispatchArm = moe_gqmv.MoeDecodeDispatchArm;
pub const MoeLayerWeights = layer_weights.MoeLayerWeights;
pub const MoeMlpWeights = layer_weights.MoeMlpWeights;
pub const PersistentSsmGroup = ssm_cache.PersistentSsmGroup;
pub const QsaHeadMark = prefix_arch.aux.QsaHeadMark;
pub const QsaHeadMarkSet = prefix_arch.aux.QsaHeadMarkSet;
pub const nextSsmMemberGen = ssm_cache.nextSsmMemberGen;
pub const ssmDetachFromGroup = ssm_cache.ssmDetachFromGroup;
pub const PACKED_KV_SLICE_MAX = attn_kernels.PACKED_KV_SLICE_MAX;
pub const QSA_ATTN_BK = attn_kernels.QSA_ATTN_BK;
pub const PREFILL_DQ_GEMM_MIN_M = verify_moe.PREFILL_DQ_GEMM_MIN_M;
pub const PleWeights = layer_weights.PleWeights;
pub const ProfClock = forward_diag.ProfClock;
pub const QSA_MAX_COMPRESS_RATIO = prefix_arch.aux.QSA_MAX_COMPRESS_RATIO;
pub const QSA_RING_ROWS = prefix_arch.aux.QSA_RING_ROWS;
pub const PLE_PREV_MAX = ssm_cache.PLE_PREV_MAX;
pub const QSA_SCORE_KERNEL_HEADER = attn_kernels.QSA_SCORE_KERNEL_HEADER;
pub const QsaAttnCfgKey = attn_kernels.QsaAttnCfgKey;
pub const QsaCfgCache = attn_kernels.QsaCfgCache;
pub const QuantParams = layer_weights.QuantParams;
pub const SLIDING_TRIM_UNBOUNDED = kv_cache.SLIDING_TRIM_UNBOUNDED;
pub const SSMCacheEntry = ssm_cache.SSMCacheEntry;
pub const SSMCacheEntrySnapshot = ssm_cache.SSMCacheEntrySnapshot;
pub const SSMCheckpoint = ssm_cache.SSMCheckpoint;
pub const SSM_RESIDENT_MAX = ssm_cache.SSM_RESIDENT_MAX;
pub const SsmMergeKind = ssm_cache.SsmMergeKind;
pub const ThinPolicy = ssm_cache.ThinPolicy;
pub const VqmmLane = verify_qmm.VqmmLane;
pub const VerifyProjectionKind = verify_moe.VerifyProjectionKind;
pub const ShapeKey = moe_router.ShapeKey;
const addOne = mlx_util.addOne;
pub const affineParamsFromGeometry = layer_weights.affineParamsFromGeometry;
pub const appendFullAttnWeights = layer_weights.appendFullAttnWeights;
pub const appendHybridMlpWeights = layer_weights.appendHybridMlpWeights;
pub const appendLinearAttnWeights = layer_weights.appendLinearAttnWeights;
pub const appendStructArrays = layer_weights.appendStructArrays;
pub const arrayBytes = ssm_cache.arrayBytes;
pub const capBufAppend = prefix_arch.aux.capBufAppend;
pub const capturePrefillHidden = ssm_cache.capturePrefillHidden;
pub const capturePrefillHiddenLast = ssm_cache.capturePrefillHiddenLast;
pub fn captureSsmCheckpoint(allocator: std.mem.Allocator, ssm_entries: []const SSMCacheEntry, pos: usize, s: mlx.mlx_stream) !SSMCheckpoint {
    return ssm_cache.captureSsmCheckpointWith(allocator, ssm_entries, pos, s, prefix_arch.aux.ssm_hooks);
}
pub fn handOverSsmCheckpoint(allocator: std.mem.Allocator, ssm_entries: []SSMCacheEntry, pos: usize, s: mlx.mlx_stream) !SSMCheckpoint {
    return ssm_cache.handOverSsmCheckpointWith(allocator, ssm_entries, pos, s, prefix_arch.aux.ssm_hooks);
}
pub const attn256Base16Aligned = attn_kernels.attn256Base16Aligned;
pub const bf16Scalar = mlx_util.bf16Scalar;

pub const compactConvStateEnabled = ssm_cache.compactConvStateEnabled;
pub const computeQuantParams = layer_weights.computeQuantParams;
pub const decodeRowsProjection = verify_moe.decodeRowsProjection;
pub const constTableAs = forward_diag.constTableAs;
pub const decodeProfileEnabled = forward_diag.decodeProfileEnabled;
pub const decodeProfileRows = forward_diag.decodeProfileRows;
pub const decodeProfileSession = forward_diag.decodeProfileSession;
pub const diagEnvValueOn = forward_diag.diagEnvValueOn;
pub const fused256CausalMode = attn_kernels.fused256CausalMode;
pub const fused256Enabled = attn_kernels.fused256Enabled;
const floatDtypeTable = layer_weights.floatDtypeTable;
pub const fusedSdpaPrefill = attn_kernels.fusedSdpaPrefill;
pub const fusedSdpaPrefillImpl = attn_kernels.fusedSdpaPrefillImpl;
pub const fusedSdpaPrefillKv = attn_kernels.fusedSdpaPrefillKv;
pub const gatherQmvGateUp = moe_gqmv.gatherQmvGateUp;
pub const gatherExpertMm = moe_stream_compute.gatherExpertMm;
const getNamedWeight = layer_weights.getNamedWeight;
const getWeightFmt = layer_weights.getWeightFmt;
const getWeightFmtOpt = layer_weights.getWeightFmtOpt;
pub const kvEntriesBytes = ssm_cache.kvEntriesBytes;
pub const materializedOwnedCopy = mlx_util.materializedOwnedCopy;
pub const macosProductVersion = nax_gate.macosProductVersion;
pub const loadHcWeights = layer_weights.loadHcWeights;
pub const layerCap = forward_diag.layerCap;
pub const newEmptyKVEntry = kv_cache.newEmptyKVEntry;
pub const positionDropIndex = ssm_cache.positionDropIndex;
pub const positionDropIndexUsize = ssm_cache.positionDropIndexUsize;
pub const naxSdpaPreferred = nax_gate.naxSdpaPreferred;
pub const naxStatus = nax_gate.naxStatus;
pub const prefillHeadDimFused = attn_kernels.prefillHeadDimFused;
pub const mtpCoarsePairs = verify_moe.mtpCoarsePairs;
pub const prefillDqGemmEnabled = verify_moe.prefillDqGemmEnabled;
pub const qmatmulBits = verify_moe.qmatmulBits;
pub const moeRouterFusedEnabled = moe_router.moeRouterFusedEnabled;
pub const moeRouterTopK = moe_router.moeRouterTopK;
pub const moeDecodeDispatchArm = moe_gqmv.moeDecodeDispatchArm;
pub const msvQmvRows = moe_gqmv.msvQmvRows;
pub const moeDumpBeginForward = forward_diag.moeDumpBeginForward;
pub const moeDumpForwardDone = forward_diag.moeDumpForwardDone;
pub const moeDumpTensor = forward_diag.moeDumpTensor;
pub const qsaNaxOsOk = nax_gate.qsaNaxOsOk;
pub const qsaNaxOsSupported = nax_gate.qsaNaxOsSupported;
pub const qsaProbeAllFinite = nax_gate.qsaProbeAllFinite;
pub const qsaProbeCorruptFirst = nax_gate.qsaProbeCorruptFirst;
pub const qsaProbeLcgBf16 = nax_gate.qsaProbeLcgBf16;
pub const qsaProbeMaxAbsDiff = nax_gate.qsaProbeMaxAbsDiff;
pub const resetKVEntry = kv_cache.resetKVEntry;
pub fn restoreSsmCheckpoint(ssm_entries: []SSMCacheEntry, cp: *const SSMCheckpoint, s: mlx.mlx_stream) !void {
    return ssm_cache.restoreSsmCheckpointWith(ssm_entries, cp, s, prefix_arch.aux.ssm_hooks);
}
pub const seedCapBuf = prefix_arch.aux.seedCapBuf;
pub const shareSsmCheckpoint = ssm_cache.shareSsmCheckpoint;
pub const sliceAttentionSeq = mlx_util.sliceAttentionSeq;
pub const scalarOf = mlx_util.scalarOf;
pub const slidingTailSpan = kv_cache.slidingTailSpan;
pub const slidingViewFor = kv_cache.slidingViewFor;
pub const slidingPrefillAttn = attn_kernels.slidingPrefillAttn;
pub const slidingPrefillFused = attn_kernels.slidingPrefillFused;
pub const spanPreservingDropIndex = ssm_cache.spanPreservingDropIndex;
pub const splitSpecCaptures = ssm_cache.splitSpecCaptures;
pub const ssmCheckpointBytes = ssm_cache.ssmCheckpointBytes;
pub const ssmCheckpointDropIndex = ssm_cache.ssmCheckpointDropIndex;
pub fn ssmEntryBytes(e: *const SSMCacheEntry) u64 {
    return ssm_cache.ssmEntryBytesWith(e, prefix_arch.aux.ssm_hooks);
}
pub const ssmEvalHandles = ssm_cache.ssmEvalHandles;
pub const ssmFreeMergedLayer = ssm_cache.ssmFreeMergedLayer;
pub const splitKAttnDispatch = attn_kernels.splitKAttnDispatch;
pub const ssmFreeSpecCapture = ssm_cache.ssmFreeSpecCapture;
pub const ssmHasSpecCapture = ssm_cache.ssmHasSpecCapture;
pub const ssmLiveAux = ssm_cache.ssmLiveAux;
pub const ssmMaterializeLive = ssm_cache.ssmMaterializeLive;
pub fn ssmRestore(dst: *SSMCacheEntry, snap: *const SSMCacheEntrySnapshot, s: mlx.mlx_stream) !void {
    return ssm_cache.ssmRestoreWith(dst, snap, s, prefix_arch.aux.ssm_hooks);
}
pub fn ssmRollbackFromCapture(entry: *SSMCacheEntry, accepted: u32, verify_len: u32, s: mlx.mlx_stream) !void {
    return ssm_cache.ssmRollbackFromCaptureWith(entry, accepted, verify_len, s, prefix_arch.aux.ssm_hooks);
}
pub const ssmRowView = ssm_cache.ssmRowView;
pub fn ssmSnapshot(src: *const SSMCacheEntry, s: mlx.mlx_stream) SSMCacheEntrySnapshot {
    return ssm_cache.ssmSnapshotWith(src, s, prefix_arch.aux.ssm_hooks);
}
pub const ssmSnapshotDeinit = ssm_cache.ssmSnapshotDeinit;
pub const ssmUnbindAll = ssm_cache.ssmUnbindAll;
pub const ssmUnbindEntries = ssm_cache.ssmUnbindEntries;
pub const truncatePooled = prefix_arch.aux.truncatePooled;
pub const keptPooledBlocks = prefix_arch.aux.keptPooledBlocks;
pub const verifyQmmNaxAvailable = nax_gate.verifyQmmNaxAvailable;
pub const verifyQmmEnabled = verify_qmm.verifyQmmEnabled;
pub const vqmmLaneFor = verify_qmm.vqmmLaneFor;
pub const verifyJoinedProjection = verify_moe.verifyJoinedProjection;
pub const verifySharedHardware = verify_moe.verifySharedHardware;
pub const transposeBf16Weight = mlx_util.transposeBf16Weight;
pub const standinOnes = forward_diag.standinOnes;
pub const standinRef = forward_diag.standinRef;
pub const weightTriple = layer_weights.weightTriple;

pub const KVQuantConfig = kv_quant.KVQuantConfig;
pub const KvCacheChoice = kv_quant.KvCacheChoice;

const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
pub const log = @import("log.zig");
const round_cost_mod = @import("round_cost.zig");
const group_cost_mod = @import("mtp_group_cost.zig");

pub const ModelConfig = model_mod.ModelConfig;
pub const Weights = model_weights.Weights;

/// The trunk's scalar constants, made together: a refused one frees those made before it.
pub const ScalarConsts = struct {
    gelu_coeff: ?mlx.mlx_array = null,
    gelu_inner: ?mlx.mlx_array = null,
    three: ?mlx.mlx_array = null,
    neg_one: ?mlx.mlx_array = null,
    half: mlx.mlx_array = .{},
    one: mlx.mlx_array = .{},
    rms_eps_arr: mlx.mlx_array = .{},

    pub fn make(s: mlx.mlx_stream, eps: f32, gelu: bool, silu: bool) !ScalarConsts {
        var c: ScalarConsts = .{};
        errdefer c.free();
        if (gelu) {
            c.gelu_coeff = try bf16Scalar(0.7978845608028654, s);
            c.gelu_inner = try bf16Scalar(0.044715, s);
            c.three = try bf16Scalar(3.0, s);
        }
        if (silu) c.neg_one = try bf16Scalar(-1.0, s);
        c.half = try bf16Scalar(0.5, s);
        c.one = try bf16Scalar(1.0, s);
        c.rms_eps_arr = try mlx_util.f32Scalar(eps);
        return c;
    }

    pub fn free(c: *const ScalarConsts) void {
        inline for (.{ c.gelu_coeff, c.gelu_inner, c.three, c.neg_one }) |o| if (o) |a| {
            _ = mlx.mlx_array_free(a);
        };
        inline for (.{ c.half, c.one, c.rms_eps_arr }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
    }
};

const trunk_kernels = @import("trunk_kernels.zig");
const trunk_ops = @import("trunk_ops.zig");
const trunk_moe = @import("trunk_moe.zig");

pub const SingleVerifyFeature = trunk_kernels.SingleVerifyFeature;
pub const SINGLE_VERIFY_ROWS_MAX = trunk_kernels.SINGLE_VERIFY_ROWS_MAX;
pub var single_verify_test_features: [3]bool = @splat(true);
pub var mtp_coarse_pair_dispatches: u64 = 0;
pub var mtp_verify_indexed_input_calls: u64 = 0;
pub var mtp_verify_expert_reduce_calls: u64 = 0;
pub var mtp_verify_expert_pairs_calls: u64 = 0;
pub var mtp_verify_expert_rows_calls: u64 = 0;
pub var mtp_verify_kernel_calls: [3]u64 = @splat(0);
pub var linear_tap: ?LinearTap = null;
pub const LinearTap = trunk_kernels.LinearTap;
const QkAngleSlot = trunk_kernels.QkAngleSlot;

pub const TrunkConsts = struct {
    mask_zero: ?mlx.mlx_array = null,
    mask_neg_inf: ?mlx.mlx_array = null,
    /// 1/sqrt(2) in bf16, f16 and f32.
    inv_sqrt2: [3]?mlx.mlx_array = @splat(null),
    /// The non-YaRN rope spectra by (dims, theta).
    rope_inv: [4]?struct { dims: c_int, theta: f32, arr: mlx.mlx_array } = @splat(null),

    fn deinit(self: *TrunkConsts) void {
        for ([_]?mlx.mlx_array{ self.mask_zero, self.mask_neg_inf }) |a| if (a) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        for (self.inv_sqrt2) |a| if (a) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        for (self.rope_inv) |e| if (e) |entry| {
            _ = mlx.mlx_array_free(entry.arr);
        };
        self.* = .{};
    }
};

/// YaRN RoPE scaling tables built once at load: `freqs` is the per-dim RoPE denominator array handed to
/// `mlx_fast_rope` (`angle = pos / freqs`), `mscale` the `[head_dim]` attention_factor vector, and `inv_freq` the
/// host inverse frequencies filled into M-RoPE and QSA tables (`angle = pos * inv_freq`).
pub const YarnTables = struct {
    freqs: ?mlx.mlx_array = null,
    mscale: ?mlx.mlx_array = null,
    inv_freq: ?[]const f64 = null,
    // `mscale` narrowed to the activation dtype, built on first use (`constTableAs`).
    mscale_cast: DtypeCastCache = .{},

    pub fn deinit(self: *YarnTables, allocator: std.mem.Allocator) void {
        if (self.freqs) |f| _ = mlx.mlx_array_free(f);
        if (self.mscale) |m| _ = mlx.mlx_array_free(m);
        if (self.inv_freq) |f| allocator.free(f);
        self.mscale_cast.deinit();
        self.* = .{};
    }
};

/// What a first use fills or a readout retires, behind pointers the trunk owns: a lookup holds `*const Trunk`, which the
/// compiler may assume is never written, and a pointee is not const. Per trunk, never a module global: several trunks
/// live at once (a drafter beside its target, resident models). A hand-built trunk has none (null cells): every call
/// resolves directly and nothing is cached or retired.
pub const TrunkCells = struct {
    bits_cache: ?*BitsCache = null,
    consts: ?*TrunkConsts = null,

    pub fn create(allocator: std.mem.Allocator) !TrunkCells {
        const bits_cache = try allocator.create(BitsCache);
        errdefer allocator.destroy(bits_cache);
        const consts = try allocator.create(TrunkConsts);
        bits_cache.* = .{};
        consts.* = .{};
        return .{ .bits_cache = bits_cache, .consts = consts };
    }

    pub fn destroy(self: *TrunkCells, allocator: std.mem.Allocator) void {
        if (self.consts) |c| {
            c.deinit();
            allocator.destroy(c);
            self.consts = null;
        }
        if (self.bits_cache) |b| {
            allocator.destroy(b);
            self.bits_cache = null;
        }
    }
};


pub var mtp_verify_shared_rows_calls: u64 = 0;
pub var mtp_verify_shared_gate_rows_calls: u64 = 0;
pub var head_rows_for_test: u64 = 0;
pub const yarnSpec = trunk_kernels.yarnSpec;
pub const computeYarnFreqs = trunk_kernels.computeYarnFreqs;
pub const gdnKernelSource = trunk_kernels.gdnKernelSource;
pub const getGdnKernelFor = trunk_kernels.getGdnKernelFor;
pub const getGdnKernel = trunk_kernels.getGdnKernel;
pub const diagEnvOn = trunk_kernels.diagEnvOn;
pub const diagEnvOnCached = trunk_kernels.diagEnvOnCached;
pub const ropeAngleRows = trunk_kernels.ropeAngleRows;
pub const GDN_KERNEL_HEADER = trunk_kernels.GDN_KERNEL_HEADER;
pub const SWIGLU_SOURCE = trunk_kernels.SWIGLU_SOURCE;
pub const swigluSigTable = trunk_kernels.swigluSigTable;
pub var swiglu_fused_override: ?bool = null;
pub const fusedSwiGLU = trunk_kernels.fusedSwiGLU;
pub const decodeProfReport = trunk_kernels.decodeProfReport;
pub const initMoeLayers = trunk_moe.initMoeLayers;

/// Compiled JIT closures (fuse ops into single kernels, matching mlx-lm's @mx.compile).
pub const CompiledClosures = struct {
    gelu: ?mlx.mlx_closure = null,
    geglu: ?mlx.mlx_closure = null, // gelu(gate) * up → 1 kernel
    moe_routing: ?mlx.mlx_closure = null, // negate→argpartition→slice→softmax→take→sum→expand→divide → 1 kernel

    pub fn deinit(self: *CompiledClosures) void {
        self.clear();
    }

    pub fn clear(self: *CompiledClosures) void {
        if (self.gelu) |c| {
            _ = mlx.mlx_closure_free(c);
            self.gelu = null;
        }
        if (self.geglu) |c| {
            _ = mlx.mlx_closure_free(c);
            self.geglu = null;
        }
        if (self.moe_routing) |c| {
            _ = mlx.mlx_closure_free(c);
            self.moe_routing = null;
        }
    }
};

/// Persistence key of `round_cost` (empty = not persisted).
pub const RoundCostKey = struct {
    buf: [64]u8 = undefined,
    len: u8 = 0,

    pub fn slice(self: *const RoundCostKey) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn set(self: *RoundCostKey, key: []const u8) void {
        std.debug.assert(key.len <= self.buf.len);
        @memcpy(self.buf[0..key.len], key);
        self.len = @intCast(key.len);
    }
};

/// Per-forward dispatch arm bitmasks collected while measuring a batched-verify row cost.
pub const CostTrace = struct {
    active: bool = false,
    attention: u8 = 0,
    moe: u8 = 0,
};

/// Token embedding weight triple and optional `sqrt(hidden_size)` scale.
pub const EmbedWeights = struct {
    w: mlx.mlx_array = .{ .ctx = null },
    s: mlx.mlx_array = .{ .ctx = null },
    b: mlx.mlx_array = .{ .ctx = null },
    scale: ?mlx.mlx_array = null,
};

/// Language-model head weight triple, bound `Linear` projection, and transposed dense view.
pub const LmHeadWeights = struct {
    w: mlx.mlx_array = .{ .ctx = null },
    s: mlx.mlx_array = .{ .ctx = null },
    b: mlx.mlx_array = .{ .ctx = null },
    /// The head as the kind it is stored in; absent for a dense head, which `lmHeadProject` reads through `wt`.
    linear: Linear = .absent,
    /// `[hidden, vocab]` view of a dense bf16 head, built at load; null-ctx for a head stored quantized.
    wt: mlx.mlx_array = .{ .ctx = null },
};

/// Model-lifetime speculative-decoding cost tables, verify trace/laps, and depth cap.
pub const SpecState = struct {
    /// Measured spec round-cost table (`round_cost.Table`): per draft
    /// width, per KV bucket, fed by every MTP/DFlash round on this model and
    /// read by the EV plan in place of the fitted surface once a bucket has
    /// two measured widths. Lives on the model, not the request — a request
    /// spans only its own max_tokens. Inference thread only.
    round_cost: round_cost_mod.Table = .{},
    mtp_group_cost: group_cost_mod.Table = .{},
    cost_trace: CostTrace = .{},
    verify_laps: Trunk.VerifyLaps = .{},
    /// The joined `[1, Σ(1+m_i), V]` logits of the last row-axis verify whose
    /// lm_head ran once for the whole group, so the accept side can filter the
    /// block once instead of one slice per row. Null whenever the projection
    /// ran per row; the next verify releases it.
    verify_joined_logits: mlx.mlx_array = .{ .ctx = null },
    /// Persistence key of `round_cost` (empty = not persisted).
    round_cost_key: RoundCostKey = .{},
    /// MTP depth cap WITHOUT the per-silicon row (explicit --mtp-max-depth, else
    /// the adaptive default), set at load. The row-resolved cap travels as
    /// `mtp_depth` through server -> slot -> Generator and reads there like
    /// an explicit flag, so the row-less value needs its own carrier.
    mtp_depth_free: u32 = 0,
};

pub const Trunk = struct {
    /// The arch this model was loaded as, stamped once by `life.init`; every dispatch reads it.
    arch: arch_registry.Tag = undefined,
    /// The arch's own model-lifetime state (`arch/arch_state.zig`): a field per enabled arch.
    arch_state: arch_state_mod.State = .{},
    /// The seal its Cooler build lifted (`arch_cooler.LoadScope.build`): its warm's end takes it (`warmEnded`), and a
    /// model torn down before then ends it, so a failed load leaves the engine as it found it.
    warm_seal: ?mlx.engine.Seal = null,
    /// Tests: the load sealed with no warm (`ModelConfig.test_skip_warm`), which its unload gives back
    /// (`engine.warmSkippedEnd`).
    warm_skipped: bool = false,
    config: ModelConfig = .{},
    cache: KVCache,
    s: mlx.mlx_stream = .{ .ctx = null },
    /// On Sushi Cooler, the engine's budget this model last installed; a turn to it installs it again.
    cooler_budget: mlx.engine.BudgetSlot = .{},
    allocator: std.mem.Allocator,

    emb: EmbedWeights = .{},
    final_norm: mlx.mlx_array = .{ .ctx = null },
    head: LmHeadWeights = .{},

    owns_norms: bool = false,

    /// Layer stride for the decode async-eval ladder (0 = off). Resolved once
    /// at construction from `SUSHI_DECODE_ASYNC_LADDER` — a per-layer
    /// getenv would cost more than the overlap it buys.
    decode_async_ladder: u32 = 0,
    /// Recurrent-depth loop visit state (0/off for a plain pass), read by `loopLoraOwn`.
    loop_pass: u32 = 0,
    loop_coda: bool = false,
    loop_layer: u32 = 0,

    scalars: ScalarConsts = .{},
    /// Reserved-token suppression mask (`[vocab]` bool, true = never
    /// sample), built once at load by `server`'s install step from the
    /// tokenizer's `special: true` set minus template-emitted markers and
    /// EOS ids (`Tokenizer.bindTemplate`). Owned here, freed in deinit;
    /// samplers reference it non-owning via `SamplingParams.suppress_mask`.
    /// Null = suppression off (kill switch, no chat template).
    suppress_mask: ?mlx.mlx_array = null,
    spec: SpecState = .{},
    /// Per-token cos|sin rows for the fused QK-norm+RoPE kernel, one slot per
    /// rope family (0 = default/sliding base, 1 = YaRN freqs). Keyed by
    /// offset: every layer of one decode step shares the row, the next token
    /// replaces it.
    qk_angle_cache: [2]QkAngleSlot = .{ .{}, .{} },

    yarn: YarnTables = .{},

    /// Bumped by every forward entry that can reach QSA; keys the per-forward QSA scratch.
    fwd_gen: u64 = 0,
    expert_stream: ?*expert_stream_mod.Engine = null,
    expert_bf16_kernels: bool = true,
    imatrix: ?*imatrix_capture.Collector = null,

    // MoE-specific (null/empty for standard models)
    moe_layers: ?[]MoeLayerWeights = null,
    ssm_entries: ?[]SSMCacheEntry = null,
    moe_seq_offset: usize = 0,
    // Pre-transposed plain-bf16 linear_attn weights owned by the Trunk
    // (Unsloth Dynamic checkpoints — null for the common all-quantized case).
    moe_owned_bf16: ?[]mlx.mlx_array = null,

    // Vision: set before prefill when images are present, cleared after.
    // Shape: [B, num_image_tokens, hidden_size]. Spliced at image_token_id positions.
    vision_embeddings: ?mlx.mlx_array = null,

    // Compiled closures (fuse ops into single kernels, matching mlx-lm's @mx.compile)
    closures: CompiledClosures = .{},

    /// PLD spec-decode: mirrors `ForwardCtx.capture_ssm_seq` for the current
    /// forward so `gatedDeltaNet`/`conv1dWithCache` (which don't take the ctx)
    /// can capture per-position state. Set+reset only inside `forwardMoeWith`.
    spec_capture_ssm: bool = false,
    /// Set during multi-slot plain decode or batched MTP head ticks so STQ
    /// exact trunk projections keep the NAX arm up to 16 rows alongside verify.
    wide_rows: bool = false,

    /// Lazily-filled per-trunk caches (`bits_cache`, `consts`) behind heap pointers so `*const Trunk`
    /// lookups can populate them. Null on hand-built trunks (resolves directly without caching).
    cells: TrunkCells = .{},

    pub inline fn wideRows(self: *const Trunk) bool {
        return self.spec_capture_ssm or self.wide_rows;
    }

    // The loaded-model operations live in model_handle.zig; they keep their method names.
    pub const defaultCtx = model_handle.defaultCtx;
    pub const outStream = model_handle.outStream;
    pub const ownsModuleDecodeState = model_handle.ownsModuleDecodeState;
    pub const sharesModuleReadonlyState = model_handle.sharesModuleReadonlyState;
    pub const moduleSpecWiring = model_handle.moduleSpecWiring;
    pub const moduleStateSpecRollback = model_handle.moduleStateSpecRollback;
    pub const nativeMoeMtpHeadMeasured = model_handle.nativeMoeMtpHeadMeasured;
    pub const forward = model_handle.forward;
    pub const forwardWith = model_handle.forwardWith;
    pub const lmHeadForDraft = model_handle.lmHeadForDraft;
    pub const deinit = model_handle.deinit;
    pub const resetCache = model_handle.resetCache;
    pub const warmup = model_handle.warmup;

    /// The loop adapter's LoRA delta for `subkey` at the current visit; null on a plain pack or pass 0.
    pub fn loopLoraDelta(self: *Trunk, layer: u32, subkey: []const u8, x: mlx.mlx_array) !?mlx.mlx_array {
        return arch_state_mod.loopLoraDelta(self, self.loop_pass, self.loop_coda, layer, subkey, x);
    }

    /// Adds the loop adapter's LoRA delta for `subkey` to `y` (frees and replaces it when a delta exists).
    pub fn loopLoraOwn(self: *Trunk, layer: u32, subkey: []const u8, x: mlx.mlx_array, y: mlx.mlx_array) !mlx.mlx_array {
        if (self.loop_pass == 0 and !self.loop_coda) return y;
        const d = (try self.loopLoraDelta(layer, subkey, x)) orelse return y;
        defer _ = mlx.mlx_array_free(d);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_add(&out, y, d, self.s));
        _ = mlx.mlx_array_free(y);
        return out;
    }

    pub fn init(io: std.Io, allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights) !Trunk {
        // The thread's default GPU stream, not a dedicated one: mlx streams are thread-local.
        const s = arch_life.ownStream(&config) orelse mlx.gpuStream();
        fp8_block.tile_nax = verifyQmmNaxAvailable();
        return arch_life.init(io, allocator, config, weights, s);
    }

    /// Minimal host handle for module-owned archs (`dsv41`, `hy4flash`, `glm5`) that hold their own weights and run
    /// their own kernels: zero GPU scalar allocations and no `TrunkCells`.
    pub fn initHost(allocator: std.mem.Allocator, config: ModelConfig, s: mlx.mlx_stream) !Trunk {
        const cache = try KVCache.init(allocator, 0);
        return .{
            // A warm inside the arch's own init dispatches on the handle: it names its arch from birth.
            .arch = arch_registry.ofModelType(config.model_type) orelse {
                var c = cache;
                c.deinit();
                return error.ArchitectureUnsupported;
            },
            .config = config,
            .cache = cache,
            .s = s,
            .allocator = allocator,
        };
    }

    /// The generic MoE trunk's construction, which qwen4 and mimo2 share.
    pub fn initTrunk(io: std.Io, allocator: std.mem.Allocator, config_in: ModelConfig, weights: *Weights, s: mlx.mlx_stream) !Trunk {
        var config = config_in;
        const prefix = config.weight_prefix;

        var name_buf: [256]u8 = undefined;

        const emb_base: []const u8 = "embed_tokens";
        const emb_w = getNamedWeight(weights, &name_buf, prefix, emb_base, "weight") orelse {
            log.err("MISSING WEIGHT: {s}.{s}.weight\n", .{ prefix, emb_base });
            return error.MissingWeight;
        };
        // Dense bf16 (quant_bits==0): no scales/biases exist → null-ctx arrays
        // signal "plain bf16" to embedding()/dequantTake().
        // Bias-less quant modes (mxfp4/mxfp8): scales exist, biases are
        // OPTIONAL — absent on fp8 tensors, present on affine-override tensors
        // in mixed QAT checkpoints. A mandatory fetch would be a spurious
        // MISSING WEIGHT crash (issue #24).
        // Mixed checkpoints can also leave the WHOLE embedding table dense
        // beside quantized layers (a 2-bit pack can ship a bf16 embed_tokens) —
        // scales-presence is decided by the TABLE's dtype (float ⇒ dense),
        // never by the config's global bits. A packed (uint32) table missing
        // its scales still crashes honestly.
        const bias_mandatory = config.quant_bits > 0 and config.quant_mode.hasBiases();
        const emb_dense = floatDtypeTable(mlx.mlx_array_dtype(emb_w));
        const emb_s_arr = if (emb_dense)
            mlx.mlx_array_new()
        else
            getNamedWeight(weights, &name_buf, prefix, emb_base, "scales") orelse {
                log.err("MISSING WEIGHT: {s}.{s}.scales\n", .{ prefix, emb_base });
                return error.MissingWeight;
            };
        const emb_b_arr = if (emb_dense)
            mlx.mlx_array_new()
        else
            getNamedWeight(weights, &name_buf, prefix, emb_base, "biases") orelse blk: {
                if (bias_mandatory) {
                    log.err("MISSING WEIGHT: {s}.{s}.biases\n", .{ prefix, emb_base });
                    return error.MissingWeight;
                }
                break :blk mlx.mlx_array_new();
            };

        const emb_scale: ?mlx.mlx_array = if (config.scale_embeddings)
            try bf16Scalar(@sqrt(@as(f32, @floatFromInt(config.hidden_size))), s)
        else
            null;
        errdefer if (emb_scale) |es| {
            _ = mlx.mlx_array_free(es);
        };

        const owns_norms = config.has_final_norm and config.norm_has_offset;
        var final_norm: mlx.mlx_array = .{ .ctx = null };
        errdefer if (owns_norms and final_norm.ctx != null) {
            _ = mlx.mlx_array_free(final_norm);
        };
        if (config.has_final_norm) {
            const final_norm_raw = try getWeightFmt(weights, &name_buf, "{s}.norm.weight", prefix);
            if (config.norm_has_offset) {
                final_norm = try addOne(final_norm_raw, s);
                try mlx.check(mlx.mlx_array_eval(final_norm));
                weights.drop(std.fmt.bufPrint(&name_buf, "{s}.norm.weight", .{prefix}) catch unreachable);
            } else {
                final_norm = final_norm_raw;
            }
        }

        var lm_head_w: mlx.mlx_array = undefined;
        var lm_head_s: mlx.mlx_array = undefined;
        var lm_head_b: mlx.mlx_array = undefined;
        // The views of a trellis head; they join `moe_owned_bf16` once the layers have loaded.
        var head_views: std.ArrayList(mlx.mlx_array) = .empty;
        defer head_views.deinit(allocator);
        errdefer for (head_views.items) |a| {
            _ = mlx.mlx_array_free(a);
        };

        {
            // lm_head prefix: "language_model.model" -> "language_model", "model" -> try root, else -> prefix
            const lm_prefix = if (std.mem.eql(u8, prefix, "language_model.model")) "language_model" else prefix;
            var head_name: [96]u8 = undefined;
            const head_base = std.fmt.bufPrint(&head_name, "{s}.lm_head", .{lm_prefix}) catch unreachable;
            const maybe_lm_w = getWeightFmtOpt(weights, &name_buf, "{s}.lm_head.weight", lm_prefix);
            if (try trunk_stq.load(weights, head_base, config.trunk_quant, &head_views, allocator, s)) |head| {
                lm_head_w = head.w;
                lm_head_s = head.s;
                lm_head_b = head.b;
            } else if (maybe_lm_w) |w| {
                lm_head_w = w;
                // Dense bf16: no scales/biases → null-ctx; lmHeadProject() then
                // projects via a transposed view of the [vocab, hidden] weight.
                // Per-TENSOR dense detection (float dtype), same as embed_tokens
                // above — mixed checkpoints may quantize layers but not the head.
                const head_dense = config.quant_bits == 0 or floatDtypeTable(mlx.mlx_array_dtype(w));
                lm_head_s = if (head_dense)
                    mlx.mlx_array_new()
                else
                    try getWeightFmt(weights, &name_buf, "{s}.lm_head.scales", lm_prefix);
                lm_head_b = if (head_dense)
                    mlx.mlx_array_new()
                else if (bias_mandatory)
                    try getWeightFmt(weights, &name_buf, "{s}.lm_head.biases", lm_prefix)
                else
                    getWeightFmtOpt(weights, &name_buf, "{s}.lm_head.biases", lm_prefix) orelse mlx.mlx_array_new();
            } else if (weights.get("lm_head.weight")) |w| {
                lm_head_w = w;
                // A float head is dense even beside a packed embedding.
                const head_dense = floatDtypeTable(mlx.mlx_array_dtype(w));
                lm_head_s = if (head_dense) mlx.mlx_array_new() else weights.get("lm_head.scales") orelse emb_s_arr;
                lm_head_b = if (head_dense) mlx.mlx_array_new() else weights.get("lm_head.biases") orelse emb_b_arr;
            } else if (config.tie_word_embeddings) {
                lm_head_w = emb_w;
                lm_head_s = emb_s_arr;
                lm_head_b = emb_b_arr;
            } else {
                log.err("MISSING WEIGHT: lm_head.weight\n", .{});
                return error.MissingWeight;
            }
        }

        // Cache for KV (standard models use all entries, MoE only uses full-attn layers)
        var cache = try KVCache.init(allocator, config.num_hidden_layers + config.loop_extra_layers);
        errdefer cache.deinit();
        if (config.swaRingTokens() > 0) cache.setSwaRing(config.sliding_window);

        const need_gelu = config.hidden_act == .gelu_approx;
        const need_silu = config.hidden_act == .silu;
        // Made before the weights and state: nothing after them can fail, so a refused one leaves nothing.
        const consts = try ScalarConsts.make(s, config.rms_norm_eps, need_gelu, need_silu);
        errdefer consts.free();

        const loaded = try initMoeLayers(allocator, config, weights, &name_buf, s);
        const moe_layers: ?[]MoeLayerWeights = loaded.moe_layers;
        var moe_owned_bf16: ?[]mlx.mlx_array = loaded.owned_bf16;
        var ssm_entries: ?[]SSMCacheEntry = loaded.ssm_entries;
        // Armed immediately on `loaded`: a failure in `concat` or anything after frees what the layers loaded, as `deinitTrunk` does.
        errdefer {
            if (ssm_entries) |entries| {
                for (entries) |*e| {
                    _ = mlx.mlx_array_free(e.conv_state);
                    _ = mlx.mlx_array_free(e.ssm_state);
                    prefix_arch.aux.ssmFreeQsaState(e);
                }
                allocator.free(entries);
            }
            allocator.free(loaded.moe_layers);
            if (moe_owned_bf16) |arrs| {
                for (arrs) |a| _ = mlx.mlx_array_free(a);
                allocator.free(arrs);
            }
        }
        if (config.trunk_quant) |dec| {
            const counts = layer_weights.TrunkCounts.of(loaded.moe_layers);
            log.info("[trunk-stq] {d} trellis projections ({d} stacked), lm_head {s}; {s} window {d}\n", .{
                counts.banks, counts.stacks, if (trunk_stq.isStq(lm_head_w)) "trellis" else "affine", @tagName(dec.codebook), dec.window.bits(),
            });
        }
        if (head_views.items.len > 0) {
            const merged = try std.mem.concat(allocator, mlx.mlx_array, &.{ head_views.items, loaded.owned_bf16 });
            allocator.free(loaded.owned_bf16);
            moe_owned_bf16 = merged;
            head_views.clearRetainingCapacity();
        }
        // Only a family with linear-attention (GDN) layers carries ssm_entries: a
        // pure-attention model carrying them makes the hot prefix cache classify
        // it as hybrid and force a cold prefill on every request.
        if (!config.needsSsmEntries()) {
            for (loaded.ssm_entries) |*e| {
                _ = mlx.mlx_array_free(e.conv_state);
                _ = mlx.mlx_array_free(e.ssm_state);
                prefix_arch.aux.ssmFreeQsaState(e);
            }
            allocator.free(loaded.ssm_entries);
            ssm_entries = null;
        }

        var cells = try TrunkCells.create(allocator);
        errdefer cells.destroy(allocator);

        // YaRN (qwen4_exp: the trunk's one rope). Precompute the mlx_fast_rope denominator array, the mscale
        // vector (attention_factor on the rotated dims, 1.0 on the pass-through
        // tail) and the HOST inverse frequencies the M-RoPE tables and the QSA
        // pooled-key ladder are filled from. Sliding layers use default RoPE.
        var rope_freqs_yarn: ?mlx.mlx_array = null;
        var yarn_mscale: ?mlx.mlx_array = null;
        var yarn_inv_freq: ?[]const f64 = null;
        errdefer {
            if (rope_freqs_yarn) |a| _ = mlx.mlx_array_free(a);
            if (yarn_mscale) |a| _ = mlx.mlx_array_free(a);
            if (yarn_inv_freq) |f| allocator.free(f);
        }
        if (config.rope_yarn) {
            const spec = trunk_kernels.yarnSpec(&config);
            const rotary_dim: u32 = config.yarnRotaryDim();
            const half: usize = rotary_dim / 2;
            const freqs_f64 = try allocator.alloc(f64, half);
            defer allocator.free(freqs_f64);
            trunk_kernels.computeYarnFreqs(
                freqs_f64,
                config.head_dim,
                config.yarnPartial(),
                config.rope_theta,
                config.yarn_factor,
                config.yarn_beta_fast,
                config.yarn_beta_slow,
                config.yarn_orig_max_pos,
                config.yarn_truncate,
            );
            // The same table without the reciprocal: `fillCosSin` and
            // `ropeAtPositions` multiply positions by inv_freq (host f64), while
            // mlx_fast_rope divides by freqs — two spellings, one spectrum.
            const inv_f64 = try allocator.alloc(f64, half);
            yarn_inv_freq = inv_f64;
            spec.invFreq(inv_f64);
            const freqs_f32 = try allocator.alloc(f32, half);
            defer allocator.free(freqs_f32);
            for (freqs_f64, 0..) |v, i| freqs_f32[i] = @floatCast(v);
            const fshape = [_]c_int{@intCast(half)};
            rope_freqs_yarn = try mlx.newData(freqs_f32.ptr, &fshape, .float32);
            // mscale vector [head_dim]: af on rotary dims, 1.0 on the tail.
            // Multiplying the post-rope q/k by this is exactly the reference's
            // cos/sin *= attention_factor (rotated dims only, pass dims untouched).
            const mscale_f32 = try allocator.alloc(f32, config.head_dim);
            defer allocator.free(mscale_f32);
            for (mscale_f32, 0..) |*m, i| m.* = if (i < rotary_dim) config.yarn_attention_factor else 1.0;
            const mshape = [_]c_int{@intCast(config.head_dim)};
            yarn_mscale = try mlx.newData(mscale_f32.ptr, &mshape, .float32);
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            _ = mlx.mlx_vector_array_append_value(eval_vec, rope_freqs_yarn.?);
            _ = mlx.mlx_vector_array_append_value(eval_vec, yarn_mscale.?);
            try mlx.check(mlx.mlx_eval(eval_vec));
            const cr = spec.correctionRange();
            log.info("[rope] YaRN: factor {d:.4} (window {d} -> {d}), rotary {d} dims, ramp [{d:.0}, {d:.0}], mscale {d:.6}\n", .{
                config.yarn_factor,
                config.yarn_orig_max_pos,
                config.contextCap(),
                rotary_dim,
                cr.low,
                cr.high,
                config.yarn_attention_factor,
            });
        }

        const lm_head_wt: mlx.mlx_array = if (lm_head_s.ctx == null and lm_head_w.ctx != null) try transposeBf16Weight(lm_head_w, s) else .{ .ctx = null };
        errdefer if (lm_head_wt.ctx != null) {
            _ = mlx.mlx_array_free(lm_head_wt);
        };
        const lm_head: Linear = if (lm_head_s.ctx == null) .absent else try Linear.bind(&config, lm_head_w, lm_head_s, lm_head_b);

        // Batch eval all weights
        {
            const eval_start = std.Io.Timestamp.now(io, .awake);
            const all_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(all_vec);

            trunk_moe.appendWeightArrays(all_vec, .{ emb_w, emb_s_arr, emb_b_arr, lm_head_w, lm_head_s, lm_head_b }, moe_layers);

            try mlx.check(mlx.mlx_eval(all_vec));
            const eval_ms: i64 = @intCast(@divTrunc(eval_start.untilNow(io, .awake).nanoseconds, std.time.ns_per_ms));
            log.info("Batch eval all weights: {d}ms\n", .{eval_ms});
        }

        // The arch's own state loads after the trunk's weights.
        var state: arch_state_mod.State = .{};
        const stream_parts = try arch_state_mod.initState(&state, .{
            .allocator = allocator,
            .config = &config,
            .weights = weights,
            .prefix = prefix,
            .name_buf = &name_buf,
            .s = s,
            .owned_bf16 = &moe_owned_bf16,
        });

        try scanAffinePrefillProfile(&config, &lm_head, moe_layers orelse &.{}, &state);

        return .{
            .arch_state = state,
            .config = config,
            .cache = cache,
            .s = s,
            .allocator = allocator,
            .emb = .{
                .w = emb_w,
                .s = emb_s_arr,
                .b = emb_b_arr,
                .scale = emb_scale,
            },
            .final_norm = final_norm,
            .expert_stream = if (stream_parts) |p| p.engine else null,
            .imatrix = if (stream_parts) |p| p.imatrix else null,
            .head = .{
                .w = lm_head_w,
                .s = lm_head_s,
                .b = lm_head_b,
                .linear = lm_head,
                .wt = lm_head_wt,
            },
            .owns_norms = owns_norms,
            .decode_async_ladder = decodeAsyncLadderStride(
                if (std.c.getenv("SUSHI_DECODE_ASYNC_LADDER")) |v| std.mem.span(v) else null,
            ),
            .scalars = consts,
            .yarn = .{
                .freqs = rope_freqs_yarn,
                .mscale = yarn_mscale,
                .inv_freq = yarn_inv_freq,
            },
            .moe_layers = moe_layers,
            .ssm_entries = ssm_entries,
            .moe_seq_offset = 0,
            .moe_owned_bf16 = moe_owned_bf16,
            .cells = cells,
        };
    }

fn dimHint(v: u32) ?u32 {
    return if (v > 0) v else null;
}

fn recordAffineLinear(config: *ModelConfig, lin: *const Linear, in_hint: ?u32) !void {
    const info = lin.affinePrefillInfo(config, in_hint);
    if (info.shared_int8_eligible) {
        config.affine_prefill.has_int8_dense = true;
        config.affine_prefill.recordDenseSpec(info.is_f16, info.bits, info.group_size, info.out_dim % 64 == 0);
        config.affine_prefill.recordDenseGs(info.group_size);
        config.affine_prefill.max_int8_dense_in = @max(config.affine_prefill.max_int8_dense_in, info.in_dim);
    }
    switch (info.kind) {
        .none, .int8_nax => {},
        .dq_fallback => {
            config.affine_prefill.has_dq_fallback = true;
            config.affine_prefill.max_dq_weight_bytes = @max(
                config.affine_prefill.max_dq_weight_bytes,
                info.out_dim *| info.in_dim *| 2,
            );
        },
    }
}

fn recordAffineSwitch(
    config: *ModelConfig,
    w: mlx.mlx_array,
    s: mlx.mlx_array,
    b: mlx.mlx_array,
    qp: layer_weights.QuantParams,
    in_hint: ?u32,
) void {
    if (w.ctx == null or s.ctx == null or b.ctx == null or qp.mode != .affine or qp.bits == 0) return;
    if (trunk_stq.isStq(w)) return;
    const wsh = mlx.getShape(w);
    const in_dim: u64 = if (wsh.len >= 2) blk: {
        const w_cols = std.math.cast(u64, wsh[wsh.len - 1]) orelse break :blk @as(u64, in_hint orelse 0);
        break :blk (w_cols *| 32) / qp.bits;
    } else @as(u64, in_hint orelse 0);
    const s_dt = mlx.mlx_array_dtype(s);
    const dt_ok = s_dt == .bfloat16 or s_dt == .float16;
    if (dt_ok and @import("affine_int8_nax.zig").covers(qp.bits, qp.group_size) and in_dim > 0 and in_dim % qp.group_size == 0) {
        config.affine_prefill.has_int8_moe = true;
        config.affine_prefill.max_int8_moe_in = @max(config.affine_prefill.max_int8_moe_in, in_dim);
        config.affine_prefill.recordMoeGs(qp.group_size);
        const aligned_n = if (wsh.len == 3 and wsh[1] > 0) @mod(wsh[1], 64) == 0 else true;
        config.affine_prefill.recordGatherSpec(s_dt == .float16, qp.bits, qp.group_size, aligned_n);
    } else {
        config.affine_prefill.has_dq_fallback = true;
    }
}

fn scanHcLinears(config: *ModelConfig, hc: *const layer_weights.HcWeights) !void {
    const hc_in: ?u32 = if (config.hc_count > 0 and config.hidden_size > 0) config.hc_count *| config.hidden_size else null;
    const down_sh = mlx.getShape(hc.down_w);
    const up_in: ?u32 = if (down_sh.len >= 2 and down_sh[0] > 0) std.math.cast(u32, down_sh[0]) else null;
    try recordAffineLinear(config, &hc.down, hc_in);
    try recordAffineLinear(config, &hc.up, up_in);
    try recordAffineLinear(config, &hc.inject, hc_in);
}

fn scanLayerLinears(config: *ModelConfig, lw: *const layer_weights.MoeLayerWeights, layer_idx: u32) !void {
    const hidden = dimHint(config.hidden_size);
    if (lw.hc_attn) |*hc| try scanHcLinears(config, hc);
    if (lw.hc_mlp) |*hc| try scanHcLinears(config, hc);
    if (lw.ple) |*ple| {
        try recordAffineLinear(config, &ple.key, hidden);
        try recordAffineLinear(config, &ple.value, hidden);
    }
    switch (lw.attn) {
        .full => |*fa| {
            const o_width: u32 = if (config.isMla() and config.mla_v_head_dim > 0)
                config.num_attention_heads *| config.mla_v_head_dim
            else
                config.layerNumHeads(layer_idx) *| config.layerVHeadDim(layer_idx);
            try recordAffineLinear(config, &fa.q, hidden);
            try recordAffineLinear(config, &fa.k, hidden);
            try recordAffineLinear(config, &fa.v, hidden);
            try recordAffineLinear(config, &fa.o, dimHint(o_width));
            try recordAffineLinear(config, &fa.idx_qk, hidden);
        },
        .linear => |*la| {
            const out_in = dimHint(config.linear_num_value_heads *| config.linear_value_head_dim);
            try recordAffineLinear(config, &la.qkv, hidden);
            try recordAffineLinear(config, &la.z, hidden);
            try recordAffineLinear(config, &la.a, hidden);
            try recordAffineLinear(config, &la.b, hidden);
            try recordAffineLinear(config, &la.ab, hidden);
            try recordAffineLinear(config, &la.out, out_in);
        },
    }
    switch (lw.mlp) {
        .dense => |*dw| {
            try recordAffineLinear(config, &dw.gate, hidden);
            try recordAffineLinear(config, &dw.up, hidden);
            try recordAffineLinear(config, &dw.down, dimHint(config.intermediate_size));
        },
        .moe => |*mw| {
            try recordAffineLinear(config, &mw.router, hidden);
            try recordAffineLinear(config, &mw.shared_expert_gate, hidden);
            try recordAffineLinear(config, &mw.shared_gate, hidden);
            try recordAffineLinear(config, &mw.shared_up, hidden);
            try recordAffineLinear(config, &mw.shared_down, dimHint(config.shared_expert_intermediate_size));
            if (config.expert_layout != .exl3_k4) {
                if (mw.switch_qp) |qps| {
                    const expert_in = dimHint(if (config.expert_hidden != 0) config.expert_hidden else config.hidden_size);
                    const inter_in = dimHint(config.moe_intermediate_size);
                    recordAffineSwitch(config, mw.switch_gate_w, mw.switch_gate_s, mw.switch_gate_b, qps[0], expert_in);
                    recordAffineSwitch(config, mw.switch_up_w, mw.switch_up_s, mw.switch_up_b, qps[1], expert_in);
                    recordAffineSwitch(config, mw.switch_down_w, mw.switch_down_s, mw.switch_down_b, qps[2], inter_in);
                }
            }
        },
    }
}

/// Scans every bound linear bank and non-trellis MoE switch bank on a constructed trunk to
/// stamp exact INT8 NAX coverage, maximum projection widths, and fallback DQ weight size.
fn scanAffinePrefillProfile(
    config: *ModelConfig,
    lm_head: *const Linear,
    moe_layers: []const layer_weights.MoeLayerWeights,
    state: *const arch_state_mod.State,
) !void {
    config.affine_prefill = .{ .scanned = true };
    const hidden = dimHint(config.hidden_size);
    try recordAffineLinear(config, lm_head, hidden);
    for (moe_layers, 0..) |*lw, i| {
        try scanLayerLinears(config, lw, @intCast(i));
    }
    if (comptime @hasField(arch_state_mod.State, "qwen4")) {
        const q4 = &state.qwen4;
        if (comptime @TypeOf(q4.*) != void) {
            if (@hasField(@TypeOf(q4.*), "mixer")) {
                if (q4.mixer) |*mx| try scanHcLinears(config, mx);
            }
            if (@hasField(@TypeOf(q4.*), "mtp")) {
                if (q4.mtp) |*mtp| {
                    try recordAffineLinear(config, &mtp.fc_emb, hidden);
                    try recordAffineLinear(config, &mtp.fc_hid, hidden);
                    try scanHcLinears(config, &mtp.mixer);
                    try scanLayerLinears(config, &mtp.layer, config.num_hidden_layers);
                }
            }
        }
    }
}

    /// The arch-neutral part of `resetCache`: KV cache and SSM entries back to empty.
    pub fn resetTrunk(self: *Trunk) !void {
        const prev_config = self.cache.config;
        try self.cache.reinit(self.config.num_hidden_layers + self.config.loop_extra_layers, prev_config);
        if (self.ssm_entries) |entries| {
            for (entries) |*e| {
                ssmFreeSpecCapture(e);
                ssm_cache.ssmFreeFixed(e);
                _ = mlx.mlx_array_free(e.conv_state);
                _ = mlx.mlx_array_free(e.ssm_state);
                prefix_arch.aux.ssmFreeQsaState(e);
                e.conv_state = mlx.mlx_array_new();
                e.ssm_state = mlx.mlx_array_new();
                e.ple_prev_valid = false;
                e.initialized = false;
            }
        }
        self.moe_seq_offset = 0;
    }

    /// Write the activation capture out and drop it. Idempotent, and MUST run on
    /// the inference thread: the accumulators' stream is bound to it, while
    /// `Scheduler.deinit` tears models down on the caller's thread.
    pub fn flushImatrix(self: *Trunk) void {
        const c = self.imatrix orelse return;
        self.imatrix = null;
        _ = c.flush() catch |e| log.warn("[imatrix] flush failed: {s}\n", .{@errorName(e)});
        c.deinit();
    }

    /// Gives the trunk its cells, as `initTrunk` does; for a hand-built trunk that needs the lookups cached.
    pub fn attachCells(self: *Trunk) !void {
        std.debug.assert(self.cells.bits_cache == null and self.cells.consts == null);
        self.cells = try TrunkCells.create(self.allocator);
    }

    pub fn releaseCells(self: *Trunk) void {
        self.cells.destroy(self.allocator);
    }

    /// The weights the load evaluated (`appendWeightArrays`), appended to `vec`.
    pub fn appendWeights(self: *const Trunk, vec: mlx.mlx_vector_array) !void {
        trunk_moe.appendWeightArrays(vec, .{ self.emb.w, self.emb.s, self.emb.b, self.head.w, self.head.s, self.head.b }, self.moe_layers);
    }

    /// The arch-neutral part of `deinit`; the arch frees its own state first (`life.deinit`).
    pub fn deinitTrunk(self: *Trunk) void {
        // A model that goes, by whatever path, leaves no turn or cap in force on its budget slot.
        mlx.engine.forgetSlot(&self.cooler_budget);
        self.flushImatrix(); // `/v1/unload-model` reaches here on the inference thread
        self.releaseCells();
        self.releaseJoinedVerifyLogits();
        self.closures.deinit();
        self.yarn.deinit(self.allocator);
        if (self.suppress_mask) |m| _ = mlx.mlx_array_free(m);
        self.cache.deinit();
        if (self.head.wt.ctx != null) _ = mlx.mlx_array_free(self.head.wt);
        if (self.emb.scale) |es| _ = mlx.mlx_array_free(es);
        if (self.owns_norms) _ = mlx.mlx_array_free(self.final_norm);
        self.scalars.free();
        for (&self.qk_angle_cache) |*slot| {
            if (slot.arr.ctx != null) _ = mlx.mlx_array_free(slot.arr);
        }
        if (self.ssm_entries) |entries| {
            for (entries) |*e| {
                ssmFreeSpecCapture(e);
                ssm_cache.ssmFreeFixed(e);
                _ = mlx.mlx_array_free(e.conv_state);
                _ = mlx.mlx_array_free(e.ssm_state);
                prefix_arch.aux.ssmFreeQsaState(e);
            }
            self.allocator.free(entries);
        }
        if (self.moe_layers) |ml| self.allocator.free(ml);
        if (self.expert_stream) |engine| {
            engine.deinit();
            self.allocator.destroy(engine);
            self.expert_stream = null;
        }
        if (self.moe_owned_bf16) |arrs| {
            for (arrs) |a| _ = mlx.mlx_array_free(a);
            self.allocator.free(arrs);
        }
        // self.s is the thread's default GPU stream (not owned by us) — don't free it.
        _ = mlx.mlx_stream_free(self.s);
        // The free above is a no-op on the default stream's wrapper but we keep it for symmetry
        // with the Zig copy of the mlx_stream struct that init handed us.
    }

    pub const ExpertStreamParts = struct { engine: *expert_stream_mod.Engine, imatrix: ?*imatrix_capture.Collector };
    pub const ExpertEngineOpts = struct {
        defer_resident_load: bool = false,
        catalog: ?*const @import("checkpoint_catalog.zig").CheckpointCatalog = null,
    };

    /// The ONE streamed expert engine of a load, keyed by the config's layout.
    pub fn newExpertEngine(allocator: std.mem.Allocator, config: *const ModelConfig, s: mlx.mlx_stream) !*expert_stream_mod.Engine {
        return newExpertEngineWithOptions(allocator, config, s, .{});
    }

    pub fn newExpertEngineWithOptions(allocator: std.mem.Allocator, config: *const ModelConfig, s: mlx.mlx_stream, engine_opts: ExpertEngineOpts) !*expert_stream_mod.Engine {
        const engine = try allocator.create(expert_stream_mod.Engine);
        errdefer allocator.destroy(engine);
        const dir = config.expert_source_dir orelse return error.MissingExpertSourceDir;
        const catalog_mod = @import("checkpoint_catalog.zig");
        const cat = engine_opts.catalog orelse catalog_mod.CheckpointCatalog.currentFor(dir);
        // The engine owns the drop for its life; nothing else lets go of it.
        const traits = arch_admission.expertStream(config);
        const drop: ?*expert_usage.Drop = if (config.drop_expert == 0) null else blk: {
            if (!traits.drop_expert) return error.LaunchFlagUnsupported;
            const d = try allocator.create(expert_usage.Drop);
            errdefer allocator.destroy(d);
            d.* = if (cat) |c|
                try @import("expert_store.zig").loadDropFromCatalog(allocator, c, config.expertGeometry(), config.expert_layout, config.expertDropRequest())
            else
                try expert_stream_mod.quant.loadDrop(allocator, dir, config.expertGeometry(), config.expert_layout, config.expertDropRequest());
            break :blk d;
        };
        errdefer if (drop) |d| {
            d.deinit();
            allocator.destroy(d);
        };
        var geometry = config.expertGeometry();
        geometry.drop = drop;
        engine.* = try expert_stream_mod.Engine.initWithOptions(allocator, dir, geometry, config.expert_cache_bytes, s, .{ .layout = config.expert_layout, .drop_owned = drop, .tile_major = traits.tile_major, .cache_bias = if (traits.cache_bias) config.expertCacheBias() else 0, .defer_resident_load = engine_opts.defer_resident_load, .catalog = cat });
        return engine;
    }

    /// The streamed expert engine and the imatrix collector that rides it. Once built, the engine
    /// is deinit'd on failure: its I/O workers run until `deinit` joins them.
    pub fn initExpertStream(allocator: std.mem.Allocator, config: *const ModelConfig, s: mlx.mlx_stream) !ExpertStreamParts {
        return initExpertStreamWithOptions(allocator, config, s, .{});
    }

    pub fn initExpertStreamWithOptions(allocator: std.mem.Allocator, config: *const ModelConfig, s: mlx.mlx_stream, engine_opts: ExpertEngineOpts) !ExpertStreamParts {
        const engine = try newExpertEngineWithOptions(allocator, config, s, engine_opts);
        errdefer {
            engine.deinit();
            allocator.destroy(engine);
        }
        const im = try imatrix_capture.Collector.forModel(allocator, s, config.model_type, config.num_hidden_layers, @intCast(config.num_experts));
        return .{ .engine = engine, .imatrix = im };
    }

    /// `--mtp-head-kv-quant` opts the qwen4 MTP head's KV into `--kv-quant`; the default
    /// stays dense bf16 (the head is a lossy draft and short prompts dequantize under the
    /// fused-kernel floor). Set once at parse; the override is a test seam.
    pub var mtp_head_kv_quant_override: ?bool = null;
    pub var mtp_head_kv_quant_flag: bool = false;
    // ── Forward ops delegations (trunk_ops.zig) ──
    pub const compileGelu = trunk_ops.compileGelu;
    pub const compileGeglu = trunk_ops.compileGeglu;
    pub const linearCtx = trunk_ops.linearCtx;
    pub const qmatmul = trunk_ops.qmatmul;
    pub const qmatmulJoinedTrellis = trunk_ops.qmatmulJoinedTrellis;
    pub const qmatmulShared = trunk_ops.qmatmulShared;
    pub const lmHeadProject = trunk_ops.lmHeadProject;
    pub const lmHeadLogits = trunk_ops.lmHeadLogits;
    pub const lmHeadRows = trunk_ops.lmHeadRows;
    pub const quantParamsFor = trunk_ops.quantParamsFor;
    pub const quantParamsHinted = trunk_ops.quantParamsHinted;
    pub const rmsNorm = trunk_ops.rmsNorm;
    pub const rawEmbedding = trunk_ops.rawEmbedding;
    pub const embedding = trunk_ops.embedding;
    pub const spliceVisionEmbeddings = trunk_ops.spliceVisionEmbeddings;
    pub const spliceVisionRows = trunk_ops.spliceVisionRows;
    pub const applyVisionEmbeddingsWith = trunk_ops.applyVisionEmbeddingsWith;
    pub const silu = trunk_ops.silu;
    pub const swiglu = trunk_ops.swiglu;
    pub const PREFILL_EVAL_CADENCE_DEFAULT = trunk_ops.PREFILL_EVAL_CADENCE_DEFAULT;
    pub const MOE_EVAL_EVERY_N_LAYERS = trunk_ops.MOE_EVAL_EVERY_N_LAYERS;
    pub const PREFILL_EVAL_MIN_SEQ = trunk_ops.PREFILL_EVAL_MIN_SEQ;
    pub const prefillEvalCadenceApplies = trunk_ops.prefillEvalCadenceApplies;
    pub const evalCadencePoint = trunk_ops.evalCadencePoint;
    pub const decodeAsyncLadderStride = trunk_ops.decodeAsyncLadderStride;
    pub const ladderStep = trunk_ops.ladderStep;
    pub const ladderStepMulti = trunk_ops.ladderStepMulti;
    pub const prefillEvalCadence = trunk_ops.prefillEvalCadence;
    pub const clearCompiledClosures = trunk_ops.clearCompiledClosures;
    pub const bindOwnRows = trunk_ops.bindOwnRows;
    pub const warmupTrunk = trunk_ops.warmupTrunk;
    pub const SpecWarmSlot = trunk_ops.SpecWarmSlot;
    pub const specWarmIds = trunk_ops.specWarmIds;
    pub const specWarmEvalFree = trunk_ops.specWarmEvalFree;
    pub const forwardWithCapture = trunk_ops.forwardWithCapture;
    pub const forwardWithCaptureAll = trunk_ops.forwardWithCaptureAll;
    pub const VerifyLaps = trunk_ops.VerifyLaps;
    pub const VerifyRollback = trunk_ops.VerifyRollback;
    pub const forwardRowAxisVerify = trunk_ops.forwardRowAxisVerify;
    pub const releaseJoinedVerifyLogits = trunk_ops.releaseJoinedVerifyLogits;
    pub const takeJoinedVerifyLogits = trunk_ops.takeJoinedVerifyLogits;
    pub const sliceBatchRows = trunk_ops.sliceBatchRows;
    pub const concatAxis0 = trunk_ops.concatAxis0;
    pub const padAndStackBatchedKV = trunk_ops.padAndStackBatchedKV;
    pub const buildBatchedDecodeMask = trunk_ops.buildBatchedDecodeMask;
    pub const verifyFeatureEnabled = trunk_ops.verifyFeatureEnabled;
    pub const ropeInvFreq = trunk_ops.ropeInvFreq;
    pub const ropeAtPositions = trunk_ops.ropeAtPositions;
    pub const ropeCosSinFromFreqs = trunk_ops.ropeCosSinFromFreqs;
    pub const ropeApplyCosSin = trunk_ops.ropeApplyCosSin;
    pub const mtpProjectionRows = trunk_ops.mtpProjectionRows;
    pub const buildMropeCosSin = trunk_ops.buildMropeCosSin;
    pub const MropeCosSin = trunk_ops.MropeCosSin;
    pub const mropeCosSinAt = trunk_ops.mropeCosSinAt;
    pub const yarnActive = trunk_ops.yarnActive;
    pub const applyMrope = trunk_ops.applyMrope;
    pub const qkAngleRowsFor = trunk_ops.qkAngleRowsFor;
    pub const clearQkAngleCache = trunk_ops.clearQkAngleCache;
    pub const prepareSharedConsts = trunk_ops.prepareSharedConsts;
    pub const GdnVerifyInputs = trunk_ops.GdnVerifyInputs;
    pub const denseMLP = trunk_ops.denseMLP;
    pub const stackedPair = trunk_ops.stackedPair;
    pub const GdnProj = trunk_ops.GdnProj;
    pub const createSlidingWindowDecodeMask = trunk_ops.createSlidingWindowDecodeMask;
    pub const createSlidingWindowMask = trunk_ops.createSlidingWindowMask;
    // ── MoE delegations (trunk_moe.zig) ──
    pub const compileMoeRouting = trunk_moe.compileMoeRouting;
    pub const MoeRouting = trunk_moe.MoeRouting;
    pub const moeRoutingUncompiled = trunk_moe.moeRoutingUncompiled;
    pub const moeSharedDown = trunk_moe.moeSharedDown;
    pub const moeSharedGateTail = trunk_moe.moeSharedGateTail;
    pub const moeSharedGateLogit = trunk_moe.moeSharedGateLogit;
    pub const moeVerifyRows = trunk_moe.moeVerifyRows;
    pub const moeMLP = trunk_moe.moeMLP;
    pub const moeMLPStreamed = trunk_moe.moeMLPStreamed;
    pub const StreamMoe = trunk_moe.StreamMoe;
    pub const finishStreamedMoe = trunk_moe.finishStreamedMoe;
    pub const moeMLP2 = trunk_moe.moeMLP2;
    pub const moeMLP2WithRouter = trunk_moe.moeMLP2WithRouter;
};
