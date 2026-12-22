//! Lightweight cross-unit types and constants for `bento_qwen4.o`.
//!
//! Deliberately imports ONLY `core/`, `codecs/types.zig`, and `pipeline/rate_plan.zig` —
//! never `qwen4.zig`, `qwen4_capture.zig`, `qwen4_trunk.zig`, `qwen4_trunk_stq.zig`, or
//! `qwen4_loop_fold.zig` — so `bento.o` parses CLI flags without pulling Qwen4 codegen.
const api = @import("sushi_trellis");
const format = api.format;
const codebook_tables = api.codebook_tables;
const codecs_types = @import("../codecs/types.zig");
const encode = codecs_types.encode;
const gpu_factor = codecs_types.gpu_factor;
const pair_search = codecs_types.pair_search;
const fisher = @import("../core/fisher.zig");
const sink_mod = @import("../core/sink.zig");
const rate_plan = @import("../pipeline/rate_plan.zig");

pub const Sink = sink_mod.Sink;
pub const CabiSink = sink_mod.CabiSink;

/// How the trunk is made: re-rounded by GPTQ along the quantized path over a base trunk (the `--trunk-from` pack's
/// layout, else round-to-nearest at the trunk bits), taken as stored from `--trunk-from`, or round-to-nearest.
/// `stq` rounds the trunk of the `--trunk-from` pack onto the trellis and keeps its experts (`qwen4_trunk_stq.zig`).
pub const TrunkMode = enum { gptq, stored, rtn, stq };

/// The STQ trunk recipe: SPEC1 w15 banks at `rate`, the head at `head_rate`. A linear off the 128 grid on either
/// side, the hyper-connection mixes and the PLE pair (which the engine reads affine) stay in the pack's affine format.
pub const Stq = struct {
    rate: format.Rate = .{ .n = 64 },
    head_rate: format.Rate = .{ .n = 96 },
    pin_pass: u32 = encode.default_pin_pass,
    decode: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") },

    pub fn dec(self: Stq) format.Decode {
        return self.decode;
    }
};

pub const Options = struct {
    model_dir: []const u8,
    out_dir: []const u8,
    rate: format.Rate,
    dec: format.Decode,
    trunk_bits: ?u32 = null,
    trunk_group: ?u32 = null,
    calib_sha256: []const u8 = "none",
    calib_tokens: usize = 0,
    resuming: bool = false,
    version: []const u8,
    min_rows: u64 = 64,
    batch: usize = 16,
    factor_precision: gpu_factor.Precision = .f64,
    pair1_i8_aware: ?pair_search.Pair1I8Aware = null,
    pin_pass: u32 = encode.default_pin_pass,
    plan: ?*const rate_plan.Plan = null,
    /// A pack of the same model whose non-expert tensors are taken as stored.
    trunk_from: ?[]const u8 = null,
    /// A directory of per-layer output Fishers (`fisher-LL.npz`); routed experts then take Fisher-weighted output
    /// scales.
    fisher_dir: ?[]const u8 = null,
    fisher_config: fisher.ScaleConfig = .{},
    /// See `Info.target_boundaries` and `Info.target_in_run`; at most one is set.
    target_boundaries: ?[]const u8 = null,
    target_in_run: bool = false,
    trunk: TrunkMode = .gptq,
    /// Seconds of idle after each written layer; not part of the resume policy key.
    layer_cooldown: u32 = 0,
};

pub const Summary = struct {
    layers_written: usize = 0,
    layers_reused: usize = 0,
    mtp_written: bool = false,
    gate_up_identity: usize = 0,
    down_identity: usize = 0,
};

pub const TrunkStqOptions = struct {
    /// The BF16 checkpoint the trunk is rounded from.
    model_dir: []const u8,
    /// The pack whose experts and every other tensor stay; its trunk is the GPTQ-rounded affine one (`trunk-LNN`).
    base_dir: []const u8,
    out_dir: []const u8,
    stq: Stq = .{},
    calib_sha256: []const u8 = "none",
    calib_tokens: usize = 0,
    resuming: bool = false,
    version: []const u8,
    /// Round only the first `n` layers and stop: no head, no config (a timing or test run).
    only_layers: ?u32 = null,
};

pub const TrunkStqSummary = struct {
    layers_written: usize = 0,
    layers_resumed: usize = 0,
    banks: usize = 0,
    head_written: bool = false,
};

/// Mirrors `qwen4_loop.folded_default_rate_n` (comptime-asserted in `qwen4_loop_fold.zig`).
pub const default_folded_rate_n: u32 = 96;

pub const LoopFoldOptions = struct {
    pack_dir: []const u8,
    loop_dir: ?[]const u8 = null,
    out_path: ?[]const u8 = null,
    /// Target STQ packed rate `n` (default 96 = 6.0 bpw, matching the pack trunk).
    rate: format.Rate = .{ .n = default_folded_rate_n },
    pin_pass: u32 = encode.default_pin_pass,
    /// Calibration text path; kept for CLI parity / provenance.
    calib_path: ?[]const u8 = null,
    version: []const u8 = "sushi-encoder-1",
};

pub const LoopFoldSummary = struct {
    core_layers: usize = 0,
    coda_layers: usize = 0,
    matrices_folded: usize = 0,
    stq_banks: usize = 0,
    affine_banks: usize = 0,
    bf16_banks: usize = 0,
    passes_folded: usize = 0,
    rate_n: u32 = 0,
    out_bytes: usize = 0,
};
