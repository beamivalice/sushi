//! Lightweight cross-unit types and constants for `bento_step5.o`.
//!
//! Deliberately imports ONLY `core/`, `codecs/types.zig`, and `pipeline/rate_plan.zig` —
//! never `step5.zig` or `host.step5_*` — so `bento.o` compiles cleanly even when `src/step5/`
//! is dropped or excluded from `-Darchs`.
const api = @import("sushi_trellis");
const format = api.format;
const codebook_tables = api.codebook_tables;
const codecs_types = @import("../codecs/types.zig");
const encode = codecs_types.encode;
const pair_search = codecs_types.pair_search;
const sink_mod = @import("../core/sink.zig");
const rate_plan = @import("../pipeline/rate_plan.zig");

pub const default_trunk_rate = format.Rate{ .n = 96 };
pub const default_head_rate = format.Rate{ .n = 96 };
pub const default_min_rows: u64 = 64;
pub const trunk_dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
pub const default_expert_dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = codebook_tables.indexOf("pair1-w16-v1") };
pub const Codes = sink_mod.Codes;
pub const Sink = sink_mod.Sink;
pub const CabiSink = sink_mod.CabiSink;

pub const Options = struct {
    model_dir: []const u8,
    out_dir: []const u8,
    /// Routed-expert rate where `plan` names none.
    rate: format.Rate,
    plan: ?*const rate_plan.Plan = null,
    /// Routed-expert codec: PAIR1 (K1.5..K4) or SPEC1 `spec1-w15` (any K in the table).
    expert_dec: format.Decode = default_expert_dec,
    /// Trunk bank rate (`q_proj`, `o_proj`, dense `mlp`, `share_expert`; default K6, e.g. K5 via `--trunk-k 5`).
    trunk_rate: format.Rate = default_trunk_rate,
    /// `lm_head` and `model.embed_tokens` bank rate (always K6 by default even when `trunk_rate` is K5).
    head_rate: format.Rate = default_head_rate,
    /// Optional subset of layers to convert (timing runs): writes no globals, index or config.
    only_layers: ?[]const u32 = null,
    codes: Codes,
    /// Layer-major capture's `calib/` directory when `codes == .capture`.
    capture_dir: []const u8 = "",
    /// Fewer routed or summed rows than this fall back to the identity Hessian.
    min_rows: u64 = default_min_rows,
    /// Experts quantized together per search batch.
    batch: usize = 16,
    pin_pass: u32 = encode.default_pin_pass,
    pair1_i8_aware: ?pair_search.Pair1I8Aware = null,
    /// Continue an interrupted conversion in `out_dir`; keeps shards carrying this run's `pack_revision`.
    resuming: bool = false,
    /// Quantize and include trailing MTP layers (`num_hidden_layers .. num_hidden_layers + num_nextn_predict_layers`)
    /// when present in the source checkpoint.
    include_mtp: bool = true,
    /// Deterministic seed for `.synthetic` trellis codes.
    seed: u64 = 0x5374_6570_3553_594e,
    version: []const u8,
};

pub const Summary = struct {
    expert_layers: usize = 0,
    expert_groups: usize = 0,
    trunk_banks: usize = 0,
    stored: usize = 0,
    mtp_layers: usize = 0,
    skipped_mtp: usize = 0,
    /// With a capture, banks rounded against identity because the capture taps no input (`model.embed_tokens`).
    untapped_banks: usize = 0,
    /// With a capture, banks rounded against identity because their routed/summed rows fell under `min_rows`.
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
