//! Lightweight cross-unit types and constants for `bento_hy4.o`.
//!
//! Deliberately imports ONLY `sushi_trellis`, `core/`, `codecs/types.zig`, and `pipeline/rate_plan.zig` —
//! never `hy4.zig` or `tensor_host.hy4_config` — so `bento.o` parses CLI flags without pulling Hy4.1 codegen.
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

pub const VisionCodec = enum { fast8, bf16 };
pub const EngramCodec = enum { sym_i8, bf16 };

pub const Codes = enum {
    synthetic,
    identity_hessian,
    capture,

    pub fn hessian(self: Codes) []const u8 {
        return switch (self) {
            .synthetic => "none",
            .identity_hessian => "identity",
            .capture => "capture",
        };
    }
};

/// Default rates supporting both target release recipes:
/// - 4bpw uniform: `--trunk-k 6 --expert-codebook pair1 --experts-k 4 --drafter-k 4`
/// - 2.25bpw 3-group Robust Fisher: `--trunk-k 5 --expert-codebook pair1 --experts-k 2.25 --rate-plan <file> --drafter-k 4`
pub const default_trunk_rate = format.Rate{ .n = 96 }; // SPEC1 K6
pub const default_expert_rate = format.Rate{ .n = 64 }; // PAIR1 K4
pub const default_drafter_rate = format.Rate{ .n = 64 }; // SPEC1 K4
pub const dfly_out_proj_rate = format.Rate{ .n = 96 }; // SPEC1 K6 for `logit_correction.out_proj` [120832, 128]
pub const default_min_rows: u64 = 64;
pub const trunk_dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
pub const default_expert_dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = codebook_tables.indexOf("pair1-w16-v1") };

pub const globals_file = "model-globals.safetensors";
pub const dfly_file = "model-dfly.safetensors";

/// Three-group PAIR1 rates (widest first) for the 2.25bpw Robust Fisher default split: k = 2.5 / 2.25 / 2.0.
pub const fisher_3group_rates = [3]format.Rate{ .{ .n = 40 }, .{ .n = 36 }, .{ .n = 32 } };

pub const Options = struct {
    model_dir: []const u8,
    out_dir: []const u8,
    /// Routed experts' rate where `plan` names none (e.g. K4 uniform or K2.25 fallback).
    rate: format.Rate = default_expert_rate,
    plan: ?*const rate_plan.Plan = null,
    /// When `plan == null` and true, partition each MoE layer into the 3-group PAIR1 split (`2.5 / 2.25 / 2.0`).
    use_default_3group: bool = false,
    /// Routed experts' codec: PAIR1 (`pair1-w16-v1`) or SPEC1 (`spec1-w15`).
    expert_dec: format.Decode = default_expert_dec,
    /// Trunk, embedding, and lm_head bank rate (`K6` for 4bpw uniform, `K5` for 2.25bpw).
    trunk_rate: format.Rate = default_trunk_rate,
    /// DFly2.1 drafter linear bank rate (`K4` default); null inherits `trunk_rate`.
    drafter_rate: ?format.Rate = default_drafter_rate,
    /// Rate for `logit_correction.out_proj` (`[120832, 128]`), kept at K6 to protect draft acceptance.
    drafter_out_proj_rate: format.Rate = dfly_out_proj_rate,
    /// ViT linear projection storage codec: `.fast8` (`I8-H128-B128H`, default) or `.bf16`.
    vision_codec: VisionCodec = .fast8,
    /// Engram table storage codec: `.sym_i8` (`U8 [rows, head_dim + 2]`, default) or `.bf16` (APFS clone).
    engram_codec: EngramCodec = .sym_i8,
    /// Distributed selection, excluded from the revision. A partial run skips DFly, globals, index, and config.
    only_layers: ?[]const u32 = null,
    codes: Codes = .capture,
    /// Capture `calib/` directory when `codes == .capture`.
    capture_dir: []const u8 = "",
    fisher_dir: ?[]const u8 = null,
    fisher_config: fisher.ScaleConfig = .{},
    /// Fewer routed/summed rows than this round against the identity Hessian.
    min_rows: u64 = default_min_rows,
    batch: usize = 16,
    factor_precision: gpu_factor.Precision = .f64,
    pin_pass: u32 = encode.default_pin_pass,
    pair1_i8_aware: ?pair_search.Pair1I8Aware = null,
    resuming: bool = false,
    seed: u64 = 0x4879_3431_5359_4e54,
    version: []const u8 = "sushi-encoder-1",

    pub fn drafterRate(self: *const Options) format.Rate {
        return self.drafter_rate orelse self.trunk_rate;
    }
};

pub const Summary = struct {
    expert_layers: usize = 0,
    expert_groups: usize = 0,
    trunk_banks: usize = 0,
    vision_fast8_banks: usize = 0,
    stored: usize = 0,
    engram_tables: usize = 0,
    untapped_banks: usize = 0,
    short_banks: usize = 0,
    bytes_written: u64 = 0,
    experts_resumed: usize = 0,
    units_resumed: usize = 0,
    pack_revision: [64]u8 = undefined,
    pack_revision_len: usize = 0,

    pub fn revision(self: *const Summary) []const u8 {
        return self.pack_revision[0..self.pack_revision_len];
    }
};
