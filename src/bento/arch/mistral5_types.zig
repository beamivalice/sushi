//! Lightweight cross-unit types and constants for `bento_mistral5.o`.
//!
//! Deliberately imports ONLY `codecs/types.zig` and `mistral5_stq_plan.zig` — never
//! `mistral5_lossless_pack.zig`, `mistral5_stq_pack.zig`, or `mistral5_stq_probe.zig` —
//! so `bento.o` parses CLI flags cleanly even when `src/mistral5/` is dropped or excluded.
const codecs_types = @import("../codecs/types.zig");
const plan = @import("mistral5_stq_plan.zig");

pub const PruneMode = enum { per_expert, per_layer };
pub const DenseCodec = codecs_types.fast_dense.DenseCodec;
pub const OutputCodec = codecs_types.fast_dense.OutputCodec;
pub const Accuracy = codecs_types.fast_dense.Accuracy;
pub const PlanOptions = plan.Options;
pub const ScrubFloor = plan.ScrubFloor;

pub const Options = struct {
    prune_mode: PruneMode = .per_expert,
    block32_only: bool = false,
    trunk_codec: DenseCodec = .fast6_g1,
    vision_codec: OutputCodec = .fast8,
    embed_codec: DenseCodec = .fast8,
    output_codec: OutputCodec = .fast8,
    dry_run: bool = false,
    workers: usize = 4,
    escape_cap: usize = 65536,
};

pub const Stats = struct {
    input_bytes: usize = 0,
    output_bytes: usize = 0,
    shards: usize = 0,
    layers: usize = 0,
    experts: usize = 0,
    neurons: usize = 0,
    dead: usize = 0,
    stored: usize = 0,
    fast6_matrices: usize = 0,
    fast8_matrices: usize = 0,
    applied_qscales: usize = 0,
    scale_modes: [3]usize = @splat(0),
    scale_bytes: usize = 0,
    encoded_scale_bytes: usize = 0,
    w2: Accuracy = .{},
};

pub const RepackVisionStats = struct {
    shards_rewritten: usize = 0,
    vision_matrices_quantized: usize = 0,
    bytes_before: usize = 0,
    bytes_after: usize = 0,
};

/// 1-based inclusive layer range matching the printed `layer i/N` indices.
pub const LayerRange = struct {
    start: usize,
    end: usize,
};

pub const ProbeOptions = struct {
    partial: []const u8 = "",
    base_dir: []const u8 = "",
    ref: []const u8 = "",
    capture: ?[]const u8 = null,
    sushi: ?[]const u8 = null,
    baseline: f64 = 0.0052,
    ctx: u32 = 2048,
    out_json: ?[]const u8 = null,
    keep: bool = false,
};
