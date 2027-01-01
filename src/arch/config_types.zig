//! Arch-agnostic data contracts shared across `arch/vtable.zig`, `arch/config.zig`,
//! `arch/flags.zig`, `arch/chat.zig`, `arch/media.zig`, and `arch/memory_bill.zig`.
//!
//! Pure types only — NEVER imports `arch/registry.zig`, `scheduler.zig`, `model_registry.zig`,
//! or any concrete `src/<arch>/`.
const std = @import("std");
const meta = @import("meta.zig");
const chat_vtable = @import("chat_vtable.zig");
const loop_spec = @import("../loop_spec.zig");
const lora_spec = @import("../lora_spec.zig");
const model = @import("../model.zig");
const round_cost = @import("../round_cost.zig");
const engram_store = @import("../engram_store_types.zig");
const err_name = @import("../err_name.zig");

pub const Tag = meta.Tag;
pub const CostLayout = round_cost.Layout;
pub const CacheGeometry = engram_store.CacheGeometry;

/// The arch of a config, resolved once by the parse.
pub const ArchSpec = struct {
    tag: ?Tag = null,
};

/// How a pack stores the routed experts the streamed loader reads.
pub const ExpertSource = meta.ExpertSource;

/// Constants an arch states about its config; the defaults are what an arch with nothing special says.
pub const Facts = struct {
    thinks_by_default: bool = false,
    reads_pair_major: bool = false,
    reads_pack_order: bool = true,
    stub_first_moe: u16 = 0,
    ssd_tables: []const []const u8 = &.{},
    dense_prefix_in_layer_freq: bool = false,
    serves_video: bool = true,
    renders_own_chat_template: bool = false,
    hyper_connected: bool = false,
    residual_from_embedding: bool = false,
    moe_scores_f32: bool = false,
    expert_source: ExpertSource = .none,
    streams_rate_groups: bool = false,
    prefill_start_width: u32 = 0,
    prefill_start_width_of: ?*const fn (chip: []const u8) u32 = null,
    prefill_chunk_ceiling: u32 = 0,
    static_chunk_max: u32 = 0,
    static_chunk_default: u32 = 0,
    expert_pool_bytes: u64 = 0,
    streams_experts: bool = false,
    resident_bf16: bool = false,
    mtp_draft_temp: ?f32 = null,
    mtp_adaptive_calibrated: bool = false,
    mtp_head_markers: []const []const u8 = &.{},
    mtp_adaptive_min_kv: u32 = 0,
    cost_layout: CostLayout = .legacy,
    state_beside_kv: bool = false,
    no_mtp_head: bool = false,
    mtp_unserved: bool = false,
    vision_on_streamed: bool = false,
    /// Default to dynamic on-demand vision tower loading when vision is enabled (opt-in across all arches).
    vision_dynamic_default: bool = false,
    latent_kv: bool = false,
    kda_state: bool = false,
    sliding_ring: bool = false,
    long_ctx_gated: bool = false,
    evicts_hot_cache: bool = false,
    sushi_quant_memory_bill: bool = false,
    thinking_off_checkpoint: bool = false,
    skips_mtp_weights_when_off: bool = false,
    own_kv_state: bool = false,
    scores_picked_keys: bool = false,
    fills_slabs_in_place: bool = false,
    reads_own_source: bool = false,
    exclusive_decode: bool = false,
    exclusive_decode_of: ?*const fn (*const model.ModelConfig) bool = null,
    reads_yarn: bool = false,
    ssd_first_capable: bool = false,
    interleave_chunk: u32 = 0,
    /// Under tensor parallelism, only rank 0 loads the vision tower and broadcasts projected vision rows.
    tp_vision_rank0_only: bool = false,
    tp_vision_unsupported: bool = false,
    tp_prefix_cache_unsupported: bool = false,
    /// Architecture enforces a per-layer `trimFreeAbove` working-set cap inside wide prefill
    /// forwards (`chunk_rows >= 64`), allowing `PrefillJob` to skip the narrow inter-chunk
    /// off-ledger pool wipe between consecutive wide chunks.
    trims_pool_per_layer_wide: bool = false,
    /// When RAM prefix retention is byte-budgeted (`--prefix-cache-mem > 0`) on single-node
    /// multi-slot loads, decouple the LRU parked-seat pool size from `max_concurrent`.
    decouples_lru_seats: bool = false,
};

/// What `sushi repack` needs of an arch whose STQ packs can be pair-major.
pub const Repack = struct {
    routed_marker: []const u8 = ".mlp.switch_mlp.",
    hidden_key: []const u8 = "hidden_size",
};

/// Concrete special-token lookup interface used by `snapshotBackoff`.
pub const TokenLookup = struct {
    ctx: *const anyopaque,
    special_token_id: *const fn (*const anyopaque, []const u8) ?u32,

    pub fn specialTokenId(self: TokenLookup, name: []const u8) ?u32 {
        return self.special_token_id(self.ctx, name);
    }

    pub fn from(comptime T: type, tok: *const T) TokenLookup {
        const Adapter = struct {
            fn call(ctx: *const anyopaque, name: []const u8) ?u32 {
                const ptr: *const T = @ptrCast(@alignCast(ctx));
                return ptr.specialTokenId(name);
            }
        };
        return .{ .ctx = @ptrCast(tok), .special_token_id = Adapter.call };
    }
};

/// Where a pack's routed experts sit and what its preflight checks.
pub const PackLayout = struct {
    prefix: []const u8 = "language_model.model",
    router_suffix: []const u8 = "mlp.gate.weight",
    stamped: bool = false,
    head: union(enum) { none, layer: []const u8, trailing } = .{ .layer = "language_model.mtp.layers.0" },
    streams_groups: bool = false,
    refuses_rate_groups: bool = false,
};

pub const Alias = struct {
    name: []const u8,
    tag: []const u8,
    repo: []const u8,
    is_default: bool = false,
    tier_gb: u32,
    recommend_gb: u32 = 0,
    streams_experts: bool = false,
    serve_flags: []const u8 = "",
};

pub const ExpertStreamTraits = struct {
    drop_expert: bool = false,
    prefetch: bool = false,
    tile_major: bool = false,
    stq_experts: bool = false,
    cache_bias: bool = false,
    resident_only: bool = false,
};

pub const ChatPin = chat_vtable.ChatPin;
pub const ModelEffort = chat_vtable.ModelEffort;

/// The launch flags a load can be refused for, as the process was started.
pub const LaunchFlagUse = struct {
    kv_quant: bool = false,
    kv_quant_config: @import("../kv_quant_config.zig").KVQuantConfig = .engine_default,
    kv_offload: bool = false,
    qwen_gdn_16: bool = false,
    mtp_head_kv_quant: bool = false,
    drop_expert: bool = false,
    ssd_prefetch: bool = false,
    mtp_min_depth: u32 = 0,
    mtp_max_depth: u32 = 0,
    loop: loop_spec.LoopSpec = .{},
    lora: lora_spec.LoraSpec = .{},
    mtp_lora: lora_spec.LoraSpec = .{},
};

/// `--help` text for one arch-only flag.
pub const HelpChunk = struct { before: []const u8, text: []const u8 };

pub const FlagOption = struct {
    name: []const u8,
    takes_value: bool,
    apply: *const fn (value: []const u8) bool,
    expected: []const u8 = "",
    boot_line: ?*const fn (config: *const model.ModelConfig, use: LaunchFlagUse) ?[]const u8 = null,
};

pub const FlagCommand = struct {
    name: []const u8,
    runs_gpu: bool,
};

pub const FlagCommandEntry = struct {
    name: []const u8,
    runs_gpu: bool,
    run: *const fn (std.mem.Allocator, std.Io, []const []const u8) err_name.Result(void),
};

/// Draft depth ceiling returned by an arch's optional `mtpDepthCap(config)` hook.
pub const MtpDepthCap = struct {
    max_depth: u32,
    label: []const u8,
};

pub const EngramKind = enum { none, rows, scaled };

pub const FlagParseError = struct {
    code: enum { missing_value, bad_value },
    flag: []const u8,
    detail: []const u8,
};

pub const FlagParseResult = union(enum) {
    consumed,
    err: FlagParseError,
};

pub const CompileSet = enum { gates, all };

/// Size a processor resizes an image to and the patch grid it lands on.
pub const ImagePlan = struct { width: u32, height: u32, grid_h: u32, grid_w: u32 };

/// M-RoPE position ids of a prompt.
pub const Mrope = struct {
    pos: ?[]const i32 = null,
    total: usize = 0,
    delta: i32 = 0,
};
