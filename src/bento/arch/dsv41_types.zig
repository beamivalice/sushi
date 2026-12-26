//! Lightweight cross-unit types and constants for `bento_dsv41.o`.
//!
//! Deliberately imports ONLY `core/`, `codecs/types.zig`, and `pipeline/rate_plan.zig` —
//! never `dsv41.zig`, `dsv41_loop_fold.zig`, `dsv41_dspark_fold.zig`, or `host.dsv41_model` —
//! so `bento.o` parses CLI flags without pulling DeepSeek-V4.1 codegen.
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

/// The recipe every DeepSeek-V4.1 STQ pack of this converter follows, unless `Options` says another rate.
pub const default_trunk_rate = format.Rate{ .n = 64 };
pub const head_rate = format.Rate{ .n = 96 };
pub const default_stage_rate = format.Rate{ .n = 32 };
pub const default_embed_bits: u32 = 4;
pub const embed_group: u32 = 64;
pub const trunk_dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
pub const expert_dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = codebook_tables.indexOf("pair1-w16-v1") };

/// Mirrors `dsv41_loop.{folded_default_rate_n, folded_dspark_default_rate_n, folded_dspark_max_block}`
/// (comptime-asserted in `dsv41_loop_fold.zig` and `dsv41_dspark_fold.zig`).
pub const default_folded_rate_n: u32 = 80;
pub const default_folded_dspark_rate_n: u32 = 80;
pub const max_dspark_block: u32 = 15;

pub const Options = struct {
    expert_window: format.Window = .w16,
    expert_table: u8 = expert_dec.table.?,

    model_dir: []const u8,
    out_dir: []const u8,
    /// The capture's `calib/` directory.
    capture_dir: []const u8,
    /// The routed experts' rate where the plan names none.
    rate: format.Rate,
    plan: ?*const rate_plan.Plan = null,
    fisher_dir: ?[]const u8 = null,
    fisher_config: fisher.ScaleConfig = .{},
    fisher_swiglu: bool = false,
    embed_bits: u32 = default_embed_bits,
    pin_pass: u32 = encode.default_pin_pass,
    factor_precision: gpu_factor.Precision = .f64,
    pair1_i8_aware: ?pair_search.Pair1I8Aware = null,
    batch: usize = 16,
    min_rows: u64 = 64,
    resuming: bool = false,
    /// Double-buffer trunk CPU prep alongside expert quantization and write shards asynchronously.
    double_buffer: bool = true,
    version: []const u8,
    /// Only these backbone layers and nothing else (a timing run); the pack is left without `config.json`.
    only_layers: ?[]const u32 = null,
    /// Every `anchor_stride`-th position of a window drafts a DSpark block in the stages' calibration.
    anchor_stride: usize = 8,
    /// Anchors per DSpark calibration forward.
    anchor_batch: usize = 128,
    /// The rate of every block's trunk banks; the head stays `head_rate`.
    trunk_rate: format.Rate = default_trunk_rate,
    /// The DSpark stages' trunk banks' rate; null: `trunk_rate`.
    drafter_rate: ?format.Rate = null,
    /// The DSpark stages' routed experts' rate (PAIR1).
    drafter_experts_rate: format.Rate = default_stage_rate,

    pub fn drafterTrunkRate(self: *const Options) format.Rate {
        return self.drafter_rate orelse self.trunk_rate;
    }

    pub fn expertDecode(self: *const Options) format.Decode {
        return .{ .codebook = .pair1, .window = self.expert_window, .table = self.expert_table };
    }
};

pub const Summary = struct {
    layers_written: usize = 0,
    layers_reused: usize = 0,
    stages_written: usize = 0,
    gate_up_identity: usize = 0,
    down_identity: usize = 0,
    trunk_identity: usize = 0,
};

pub const LoopFoldOptions = struct {
    pack_dir: []const u8,
    /// Optional explicit loop export directory (defaults to `<pack_dir>/loop`).
    loop_dir: ?[]const u8 = null,
    /// Optional unquantized base checkpoint directory for zero double-quantization error.
    base_model_dir: ?[]const u8 = null,
    /// Optional calibration text file or `.bin`/`.u32` token file.
    calib_path: ?[]const u8 = null,
    /// Optional explicit pre-tokenized calibration windows (programmatic/test caller).
    calib_windows: ?[]const []const u32 = null,
    /// Output safetensors file path (defaults to `<loop_dir>/folded_trunk.safetensors`).
    out_path: ?[]const u8 = null,
    /// Target STQ packed rate `n` (default `80` = 5.0 bpw).
    rate: format.Rate = .{ .n = default_folded_rate_n },
    /// Maximum calibration tokens when tokenizing text or generating fallback windows.
    max_tokens: u32 = 4096,
    /// Maximum tokens per calibration forward window (clamped to `cfg.max_pos`).
    window_len: u32 = 512,
    /// Trellis search pin_pass width.
    pin_pass: u32 = encode.default_pin_pass,
    /// Minimum captured activation rows before using the calibrated Gram instead of identity fallback (matches `dsv41.Options.min_rows`).
    min_rows: u64 = 64,
    /// Expert cache budget for the calibration forward (16 GiB fits mixed-rate >=2.7bpw packs).
    expert_cache_bytes: u64 = 16 << 30,
    version: []const u8 = "sushi-encoder-1",
};

pub const LoopFoldSummary = struct {
    core_layers: usize = 0,
    coda_layers: usize = 0,
    matrices_quantized: usize = 0,
    calib_windows: usize = 0,
    calib_tokens: u64 = 0,
    calib_rows: u64 = 0,
    identity_grams: usize = 0,
    used_base_model: bool = false,
    rate_n: u32 = 0,
    out_bytes: usize = 0,
};

pub const DsparkFoldOptions = struct {
    pack_dir: []const u8,
    /// Directory containing `dspark_lora.safetensors` and optional `dspark_markov.safetensors` / `dspark_extras.safetensors`.
    adapter_dir: []const u8,
    /// Optional explicit loop directory (defaults to `<pack_dir>/loop`).
    loop_dir: ?[]const u8 = null,
    /// Optional unquantized base checkpoint directory for zero double-quantization error.
    base_model_dir: ?[]const u8 = null,
    /// Optional precomputed Loop3 DSpark activation Grams safetensors (F64 or F32).
    grams_path: ?[]const u8 = null,
    /// Output safetensors file path (defaults to `<loop_dir>/folded_dspark.safetensors`).
    out_path: ?[]const u8 = null,
    /// Target STQ packed rate `n` (default `80` = 5.0 bpw).
    rate: format.Rate = .{ .n = default_folded_dspark_rate_n },
    /// Optional active DSpark block size override (`0` = inherit base pack, `1..=15`).
    block_size: u32 = 0,
    /// Trellis search pin_pass width.
    pin_pass: u32 = encode.default_pin_pass,
    version: []const u8 = "sushi-encoder-1",
};

pub const DsparkFoldSummary = struct {
    n_mtp: usize = 0,
    matrices_quantized: usize = 0,
    lora_pairs_applied: usize = 0,
    has_markov: bool = false,
    has_extras: bool = false,
    extras_tensors: usize = 0,
    block_size: u32 = 0,
    used_grams: bool = false,
    identity_grams: usize = 0,
    used_base_model: bool = false,
    rate_n: u32 = 0,
    out_bytes: usize = 0,
};
