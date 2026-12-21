//! Explicit, compile-time checked architecture trait contracts (`BillingTraits`, `RuntimeTraits`,
//! `PrefixTraits`, `SpecTraits`, `SpecRoundTraits`, `KernelTraits`).
//!
//! Each architecture initializes these structs in `src/<arch>/arch.zig` via `traits.make(Contract, .{ ... })`,
//! turning mistyped hook names or mismatched parameter/return signatures into immediate compile errors
//! instead of silent `null` fallbacks.
const std = @import("std");
const ablation = @import("../ablation.zig");
const bills_policy = @import("../billing/policy.zig");
const cache_transfer = @import("../cache_transfer.zig");
const dflash_mod = @import("../dflash.zig");
const dflash_policy = @import("../dflash_policy.zig");
const drafter_rows = @import("../drafter_rows.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const kv_quant_config = @import("../kv_quant_config.zig");
const ledger = @import("../billing/ledger.zig");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const model_registry = @import("../model_registry.zig");
const model_weights = @import("../model_weights.zig");
const mtp_mod = @import("../mtp.zig");
const pc = @import("../prefix_cache.zig");
const sampler = @import("../sampler.zig");
const spec_kind = @import("../spec_kind.zig");
const spec_types = @import("../spec_types.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const trunk = @import("../trunk.zig");
const registry = @import("registry.zig");
const expectError = @import("../test_expect.zig").expectError;

const ModelConfig = model.ModelConfig;
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;
const KVCache = trunk.KVCache;
const KVQuantConfig = kv_quant_config.KVQuantConfig;

/// The MoE blocks a diagnostic stand-in replaces with a free one, process-wide.
pub const MoeStandin = struct {
    moe_shared: bool = false,
    moe_router: bool = false,
    moe_gateup: bool = false,
    moe_down: bool = false,
};

/// What a load's arch log lines may read (`RuntimeTraits.serve_load_lines`).
pub const LoadLog = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    /// Where the MTP choice came from (`mtp.sourceName()`).
    mtp_source: []const u8,
};

/// Concrete checkpoint parameters forwarded to `RuntimeTraits.load_log_load`.
pub const LoadLogInfo = struct {
    ssm_checkpoint_stride: u32,
    ssm_checkpoint_max: u32,
};

/// A drafter the load binds in place of the one it found: `path` is owned, `resident_bytes` the bill with it.
pub const PreparedDrafter = struct {
    path: []u8,
    resident_bytes: ?u64,
};

/// Typed load-refusal overrides an arch may provide for shared HTTP refusal messages.
pub const LoadRefusals = struct {
    expert_streaming_unsupported_layout: ?[]const u8 = null,
    exl3_rate_groups_unsupported: ?[]const u8 = null,
    ssd_budget_below_vision: ?[]const u8 = null,
};

pub const RefusalKind = enum {
    expert_streaming_unsupported_layout,
    exl3_rate_groups_unsupported,
    ssd_budget_below_vision,
};

/// How a loaded model's RAM prefix tier holds reusable state.
pub const RamBacking = enum { snapshots, seats };

/// A record an arch keeps beside the hot prefix cache's entries (a live state's).
pub const LiveRecord = struct {
    tokens: []const u32,
    has_tools: bool,
    quant: KVQuantConfig = .dense,
    vision_key: u64 = 0,
    media_start: ?usize = null,
    ready: bool = true,
};

/// Compile-time checked billing hook table for an architecture (`Mod(t).billing_traits`).
/// Every optional hook defaults to `null`; any typo or signature mismatch fails compilation.
pub const BillingTraits = struct {
    ablation_workspace: ?*const fn (*const ModelConfig, usize, u32) ?u64 = null,
    billed_parked_bytes: ?*const fn (*const ModelConfig) ?u64 = null,
    cache_reserve: ?*const fn (*const ModelConfig) ?u64 = null,
    ced_capture_stride: ?*const fn (*const ModelConfig) ?usize = null,
    checkpoint_reserve: ?*const fn (*const ModelConfig, u64, u64) ?u64 = null,
    checkpoints_required: ?*const fn (*const ModelConfig) bool = null,
    chunk_growth_bytes: ?*const fn (*const ModelConfig, u64, u64, u64, trunk.Room) ?u64 = null,
    chunk_transient_at: ?*const fn (*const ModelConfig, u64, u64, u64) ?u64 = null,
    chunk_transient_floor: ?*const fn (*const ModelConfig) ?u64 = null,
    coarse_head: ?*const fn (*const ModelConfig) ?u64 = null,
    commit_bytes: ?*const fn (*const ModelConfig, usize, u32, u64, u64, bool, *const fn (*const ModelConfig) u32) ?u64 = null,
    cooler_pipeline_scope: ?*const fn (*const ModelConfig) [16]u8 = null,
    decode_rows: ?*const fn (*const ModelConfig) ?u64 = null,
    dense_rebuild_rows: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    disk_token_bytes: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    fp8_scratch: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    gathered_mask_bytes: ?*const fn (*const ModelConfig, u64, u64) ?u64 = null,
    head_kv_bits: ?*const fn (*const ModelConfig) ?u64 = null,
    head_kv_per_token: ?*const fn (*const ModelConfig) ?u64 = null,
    head_qsa_ring: ?*const fn (*const ModelConfig) ?u64 = null,
    head_rings: ?*const fn (*const ModelConfig) ?u64 = null,
    head_state_per_token: ?*const fn (*const ModelConfig) ?u64 = null,
    holds_off_grid_points: bool = false,
    ledger_terms: ?*const fn (*const ModelConfig, u64, u64) ?ledger.RequestTerms = null,
    ledger_wide_chunk_max: ?*const fn (*const ModelConfig) ?u32 = null,
    load_fused_stream_folds_norm: ?*const fn ([]const u8) bool = null,
    load_fused_stream_key: ?*const fn ([]u8, []const u8) ?[]const u8 = null,
    load_ships_head: ?*const fn (std.Io, std.mem.Allocator, []const u8) bool = null,
    load_warmup: ?*const fn (*const ModelConfig, bool) ?u64 = null,
    memory_context: ?*const fn (*const ModelConfig, u64, u64, u64, u64) ?u32 = null,
    neutral_chunk_width: ?*const fn (*const ModelConfig) ?u32 = null,
    page_cache_claim: ?*const fn () u64 = null,
    parked_bytes: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    prefill_chunk_cap: ?*const fn (*const ModelConfig, u64, u64, u64, u64) ?u64 = null,
    prefill_chunk_load_line: ?*const fn (*const ModelConfig, []u8, u32, usize) ?[]const u8 = null,
    request_bill: ?*const fn (*const ModelConfig, u64, u32, u64, u64, bills_policy.WarmPrefix) ?u64 = null,
    request_bill_context_upper: ?*const fn (*const ModelConfig) ?u32 = null,
    resident_checkpoint_cap: ?*const fn (*const ModelConfig) ?u64 = null,
    retained_checkpoints: ?*const fn (*const ModelConfig, u64, u64) ?u64 = null,
    reusable_under_cap: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    room_after: ?*const fn (*const ModelConfig, u64, u64, trunk.Room) ?trunk.Room = null,
    serve_planned_borrow_bytes: ?*const fn (*const ModelConfig, bool, u64) u64 = null,
    session_bytes: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    slot_ring: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    state_billed: ?*const fn (*const ModelConfig) ?u64 = null,
    supports_adaptive: bool = false,
    thought_point: ?*const fn (*const ModelConfig, bills_policy.WarmPrefix) ?u64 = null,
    transient_reserve: ?*const fn (*const ModelConfig, u64, u64, u64) ?u64 = null,
    transient_reserve_credit: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    unnamed_cache_ask: ?*const fn (*const ModelConfig, u64, bool) ?u64 = null,
};

/// Compile-time checked MLX-free kernel-sizing / diagnostic hooks (`Mod(t).kernel_traits`).
pub const KernelTraits = struct {
    batched_gather_on: ?*const fn (c_int) bool = null,
    batched_gather_floor: ?*const fn (c_int, bool) c_int = null,
    score_fused_for: ?*const fn (c_int, c_int, c_int) bool = null,
    moe_standin: ?*const fn () MoeStandin = null,
    shared_fold_engaged: ?*const fn () void = null,
    diag_armed: ?*const fn () bool = null,
    warm_env_caches: ?*const fn () void = null,
};

/// Compile-time checked runtime, lifecycle, Cooler, load, serve, MoE, and adaptive hooks (`Mod(t).runtime_traits`).
pub const RuntimeTraits = struct {
    // Required model lifecycle & forward operations (every architecture must provide these).
    init: *const fn (std.Io, std.mem.Allocator, ModelConfig, *model_weights.Weights, mlx.mlx_stream) anyerror!Trunk,
    deinit: *const fn (*Trunk) void,
    reset_cache: *const fn (*Trunk) anyerror!void,
    warmup: *const fn (*Trunk) anyerror!void,
    forward: *const fn (*Trunk, *ForwardCtx, mlx.mlx_array) anyerror!mlx.mlx_array,
    lm_head_for_draft: *const fn (*Trunk, mlx.mlx_array) anyerror!mlx.mlx_array,
    owns_module_decode_state: *const fn (*Trunk) bool,

    // Optional handle / host / TP / Cooler plan & sample hooks.
    host: ?*const fn (*Trunk) *Trunk = null,
    drop_host_arrays: ?*const fn (u1) void = null,
    follow_loop: ?*const fn (*Trunk) anyerror!void = null,
    warm_packed_gather: ?*const fn (*Trunk) anyerror!void = null,
    warm_dry_pipelines: ?*const fn (*Trunk, u32, u32) anyerror!bool = null,
    warm_logits_dtypes: ?[]const mlx.mlx_dtype = null,
    plan_record: ?*const fn (*Trunk, ?*@import("media.zig").Tower) anyerror!void = null,
    plan_arena: ?*const fn (*Trunk, u32) anyerror!?u64 = null,
    plan_build: ?*const fn (*Trunk) anyerror!void = null,
    sample_begin: ?*const fn (*Trunk, sampler.Mix) anyerror!bool = null,
    sample_token: ?*const fn (*Trunk, mlx.mlx_array) anyerror!mlx.mlx_array = null,
    sample_forced: ?*const fn (*Trunk, u32) anyerror!?mlx.mlx_array = null,
    sample_end: ?*const fn (*Trunk) anyerror!void = null,
    sample_fail: ?*const fn (*Trunk) void = null,
    forward_ids: ?*const fn (*Trunk, []const i32) anyerror!?mlx.mlx_array = null,
    macro_prefill_chunk_max: ?*const fn (*Trunk, *const ForwardCtx, usize) usize = null,
    forward_macro_prefill_ids: ?*const fn (*Trunk, *ForwardCtx, []const i32) anyerror!mlx.mlx_array = null,
    glue_begin: ?*const fn (*Trunk) anyerror!bool = null,
    glue_keep: ?*const fn (*Trunk, *mlx.mlx_array) anyerror!void = null,
    glue_end: ?*const fn (*Trunk) anyerror!void = null,
    glue_abort: ?*const fn (*Trunk) void = null,

    // Optional serve / warm hooks.
    serve_install: ?*const fn (u64) void = null,
    serve_uninstall: ?*const fn () void = null,
    serve_pool_capped: ?*const fn (u64) void = null,
    serve_unload_model: ?*const fn (*const ModelConfig) void = null,
    serve_enter_vision: ?*const fn (u64, *const ModelConfig) void = null,
    serve_leave_vision: ?*const fn (*const ModelConfig) void = null,
    serve_load_lines: ?*const fn (*const ModelConfig, LoadLog) void = null,
    warm_bytes: ?*const fn (std.builtin.AtomicOrder) u64 = null,
    warm_total: ?*const fn (std.builtin.AtomicOrder) u64 = null,

    // Optional model-load & ubench hooks.
    load_weights: ?*const fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, bool) anyerror!?model_weights.Weights = null,
    load_individual_expert_weights: ?*const fn (std.Io, std.mem.Allocator, []const u8, bool) anyerror!?model_weights.Weights = null,
    load_resident_bytes: ?*const fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, bool, bool) anyerror!?u64 = null,
    load_warm_verify: ?*const fn (*const ModelConfig, *Trunk, u32, KVQuantConfig) anyerror!void = null,
    load_check_ple_placement: ?*const fn (*const ModelConfig, []const bool) anyerror!void = null,
    load_head: ?*const fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, *Trunk, bool) ?*anyopaque = null,
    load_free_head: ?*const fn (std.mem.Allocator, *anyopaque) void = null,
    load_head_depth_cap: ?*const fn (*const ModelConfig, *anyopaque) u32 = null,
    load_prepare: ?*const fn (*const ModelConfig, *Trunk) void = null,
    load_warm_spec: ?*const fn (std.Io, *const ModelConfig, *Trunk, ?*anyopaque, KVQuantConfig) void = null,
    load_follow_until_warm_done: ?*const fn (*Trunk) anyerror!void = null,
    load_drafter_off: ?*const fn (*const ModelConfig, []const u8) anyerror!bool = null,
    load_stage_drafter: ?*const fn (std.Io, std.mem.Allocator, *ModelConfig, []const u8, []const u8, bool) anyerror!?u64 = null,
    load_prepare_drafter: ?*const fn (std.Io, std.mem.Allocator, *const ModelConfig, []const u8, []const u8, ?u64) anyerror!?PreparedDrafter = null,
    load_refusals: LoadRefusals = .{},
    load_drafter_chosen: ?*const fn (std.Io, std.mem.Allocator, *ModelConfig, []const u8, bool, bool) anyerror!void = null,
    load_dflash: ?*const fn (std.Io, std.mem.Allocator, *Trunk, []const u8) anyerror!dflash_mod.DflashModel = null,
    load_bind_dflash: ?*const fn (std.mem.Allocator, *Trunk, *dflash_mod.DflashModel, KVQuantConfig, *tokenizer_mod.Tokenizer) anyerror!bool = null,
    load_dflash_row_bounds: ?*const fn (?u32, ?u32, u32) anyerror!?u32 = null,
    load_log_load: ?*const fn (*const ModelConfig, KVQuantConfig, bool, LoadLogInfo) void = null,
    load_log_dflash_ready: ?*const fn (u32) void = null,
    load_warm_ubench: ?*const fn (std.mem.Allocator, *Trunk, KVQuantConfig, *tokenizer_mod.Tokenizer) void = null,
    load_ubench_mark: ?*const fn (*Trunk) anyerror!bool = null,
    load_ubench_rollback: ?*const fn (*Trunk, *ForwardCtx) anyerror!void = null,
    load_ubench_drop_mark: ?*const fn (*Trunk) void = null,

    // Optional MoE routing hooks.
    moe_router_logits: ?*const fn (*Trunk, mlx.mlx_array, *const trunk.MoeMlpWeights) anyerror!?mlx.mlx_array = null,
    /// Optional live cache-bias hot-update hook for archs whose stream engine does not live on `Trunk.expert_stream`.
    /// After `label`: `auto` (per-layer calibration), `adaptive` (live target-mean controller), the caller-resolved
    /// prefix-cache layout key, and whether a disk prefix cache forbids layout changes.
    apply_cache_bias: ?*const fn (*Trunk, f32, ?[]const u8, bool, bool, f32, bool) bool = null,
    moe_bias_routing: ?*const fn (*const Trunk, mlx.mlx_array, mlx.mlx_array) anyerror!Trunk.MoeRouting = null,
    moe_widens_router: ?*const fn (*const ModelConfig) bool = null,

    // Optional adaptive-serving hooks.
    adaptive_enabled: ?*const fn (*Trunk) bool = null,
    adaptive_attach_profiles: ?*const fn (*Trunk, ?*const ablation.Registry) void = null,
    adaptive_rebind: ?*const fn (*Trunk, u32, u32) anyerror!void = null,
    adaptive_follow: ?*const fn (*Trunk) anyerror!void = null,
    adaptive_stamp_identity: ?*const fn (*ModelConfig, *Trunk, KVQuantConfig) void = null,
    adaptive_capture: ?*const fn (*model_registry.LoadedModel, std.mem.Allocator, []const u8, cache_transfer.Budget) anyerror!cache_transfer.Snapshot = null,
    adaptive_park_all: ?*const fn (*model_registry.LoadedModel, std.mem.Allocator, std.Io, *cache_transfer.ParkedExportStore, cache_transfer.Budget) usize = null,
    adaptive_attach: ?*const fn (*model_registry.LoadedModel, []const u8, cache_transfer.Decoded, cache_transfer.Budget, ?*const ablation.Registry) anyerror!void = null,

    // Optional live hot-reconfig hooks (zero-reload parameter updates on an idle ready model).
    reconfig_seats: ?*const fn (*Trunk, u32) bool = null,
    reconfig_loop_params: ?*const fn (std.mem.Allocator, *Trunk, *ModelConfig, ?u32, ?f64, ?@import("../loop_spec.zig").CdRef, ?f64) bool = null,
    prefetch_lead_rows: u8 = 0,
};

/// Compile-time checked prefix-cache contract parameterized by the arch's associated types (`Mod(t).prefix_traits`).
pub fn PrefixTraits(comptime StateT: type, comptime RowsT: type, comptime CacheStateT: type) type {
    return struct {
        pub const State = StateT;
        pub const Rows = RowsT;
        pub const CacheState = CacheStateT;

        restore_point_model: ?*const fn (*Trunk) bool = null,
        ram_backing: ?*const fn (*Trunk) RamBacking = null,
        parked_seat_bytes: ?*const fn (*Trunk, usize) ?u64 = null,
        capture_checkpoint: ?*const fn (std.mem.Allocator, *Trunk, *const ForwardCtx, usize, bool) anyerror!?trunk.SSMCheckpoint = null,
        row_caps: ?*const fn (*Trunk, *const ForwardCtx, *@FieldType(trunk.Room, "rows")) anyerror!void = null,
        bind_rows: ?*const fn (*Trunk, *const ForwardCtx, usize) anyerror!void = null,
        checkpoint_max: ?*const fn (u32) u32 = null,
        /// Checkpoints one RAM entry keeps when it differs from `checkpoint_max` (which then caps a prefill alone).
        entry_checkpoint_max: ?*const fn (u32) u32 = null,
        /// Strips the growing rows off every checkpoint of an ascending list below its newest row holder,
        /// marking each `lean`: the list then holds those rows once.
        lean_points: ?*const fn ([]trunk.SSMCheckpoint) void = null,
        disk_checkpoint_cap: ?u32 = null,
        set_disk_grown_spec: ?*const fn (std.mem.Allocator, *const ModelConfig, *kv_disk_cache.DiskTier) anyerror!void = null,
        disk_layout_key: ?*const fn (std.mem.Allocator, *const ModelConfig, []const u8, *Trunk) anyerror!?[]u8 = null,
        adopt_spec_head: ?*const fn (*Trunk, pc.SpecAdopt, *const pc.DflashSnap, *usize) ?usize = null,
        head_digest: ?*const fn (*Trunk, *std.crypto.hash.sha2.Sha256, mlx.mlx_stream) anyerror!void = null,

        // State-typed hooks (non-null when StateT != void as required).
        reset: ?*const fn (StateT) void = null,
        state_digest: ?*const fn (StateT, *std.crypto.hash.sha2.Sha256, mlx.mlx_stream) anyerror!void = null,
        live_variant: ?*const fn (StateT) bool = null,
        check_lent: ?*const fn (StateT) anyerror!void = null,
        handover: ?*const fn (*pc.HotPrefixCache, StateT, mlx.mlx_stream) void = null,
        rollback_live: ?*const fn (*pc.HotPrefixCache, StateT, *KVCache, *usize, mlx.mlx_stream, []const u32, bool, kv_disk_cache.MediaLimits, ?pc.RamMatch) ?pc.LookupResult = null,
        plan_disk_restore: ?*const fn (*pc.HotPrefixCache, *kv_disk_cache.DiskTier, StateT, *KVCache, usize, []const u32, bool, kv_disk_cache.MediaLimits) ?pc.LookupResult = null,
        restore_disk: ?*const fn (*pc.HotPrefixCache, *kv_disk_cache.DiskTier, StateT, *KVCache, usize, []const u32, bool, kv_disk_cache.MediaLimits, ?pc.DflashTarget, mlx.mlx_stream) ?pc.LookupResult = null,
        restore_entry: ?*const fn (*pc.HotPrefixCache, StateT, *pc.Entry, usize, []const u32) anyerror!usize = null,

        // CacheState-typed hooks.
        live_record: ?*const fn (*const CacheStateT, usize) ?LiveRecord = null,

        // Rows-typed hooks.
        keep_through: ?*const fn (std.mem.Allocator, []trunk.SSMCheckpoint, usize) []trunk.SSMCheckpoint = null,
        persist_rows: ?*const fn (*kv_disk_cache.DiskTier, *const RowsT, []const u32, bool, pc.MediaStamp, ?[]trunk.SSMCheckpoint, ?kv_disk_cache.SpecCommit, bool, mlx.mlx_stream) anyerror!kv_disk_cache.PersistOutcome = null,

        // Slot-request prefill hooks.
        capture_request: ?*const fn (std.mem.Allocator, StateT, usize, mlx.mlx_stream) anyerror!trunk.SSMCheckpoint = null,
        restorable_at: ?*const fn (usize) bool = null,
        request_checkpoint_stride: ?*const fn () usize = null,
        request_capture_stride: ?*const fn () usize = null,
        request_capture_backoff: ?*const fn (u32, usize, usize) usize = null,
        request_chunk_end: ?*const fn (usize, usize, usize, usize, usize, bool) usize = null,
    };
}

/// Compile-time checked speculative-drafter contract parameterized by `HeadT` and `CacheT` (`Mod(t).spec_traits`).
/// Kept independent of `generate.zig` so `arch/drafter.zig` stays cycle-free under `generate-layer-import`.
pub fn SpecTraits(comptime HeadT: type, comptime CacheT: type) type {
    return struct {
        pub const Head = HeadT;
        pub const Cache = CacheT;

        kinds: []const spec_types.Kind,
        head_kind: ?spec_types.Kind = null,
        uses_drafter_rounds: bool = false,
        batches_head_rows: bool = false,
        dflash_adaptive_rows: bool = false,
        dflash_cost_ladder: dflash_policy.CostLadder = dflash_policy.CostLadder.neutral,
        shipped_subdir: ?[]const u8 = null,

        // Head-typed hooks.
        head_of: ?*const fn (*Trunk, bool, ?*anyopaque) ?HeadT = null,
        lookup_only: ?*const fn (HeadT) bool = null,
        module_owned: ?*const fn (HeadT) bool = null,
        destroy_head: ?*const fn (HeadT, std.mem.Allocator) void = null,
        make_cache: ?*const fn (HeadT, std.mem.Allocator) anyerror!CacheT = null,
        forward: ?*const fn (HeadT, *Trunk, *CacheT, mlx.mlx_array, mlx.mlx_array, c_int, mtp_mod.StepWant, ?mtp_mod.MropeContext, ?[]const u32) anyerror!mtp_mod.StepOut = null,
        append_history: ?*const fn (HeadT, *Trunk, *CacheT, []const u32, mlx.mlx_array, c_int, ?mtp_mod.MropeContext, std.mem.Allocator) anyerror!void = null,
        forward_batched_step: ?*const fn (HeadT, *Trunk, []const *const CacheT, []const spec_types.MtpBatchRowView, u32, u32, mtp_mod.StepWant, []mtp_mod.StepOut) anyerror!void = null,
        draft_select_batched: ?*const fn (HeadT, *Trunk, mlx.mlx_array, ?mlx.mlx_array) anyerror!mlx.mlx_array = null,
        can_rerank_drafts: ?*const fn (HeadT) bool = null,
        draft_select: ?*const fn (HeadT, *Trunk, mlx.mlx_array, ?mlx.mlx_array) anyerror!mlx.mlx_array = null,
        draft_shortlist: ?*const fn (HeadT, *Trunk, mlx.mlx_array, ?mlx.mlx_array) anyerror!?mtp_mod.Shortlist = null,
        cost_surface: ?*const fn (HeadT, *const Trunk, KVQuantConfig) spec_kind.MtpCostSurface = null,
        ev_seed: ?*const fn (HeadT) ?spec_types.EvSeed = null,
        set_ev_seed: ?*const fn (HeadT, [mtp_mod.MAX_DEPTH]f32, u32) void = null,
        local_history_window: ?*const fn (HeadT, *const Trunk) ?spec_types.LocalHistoryWindow = null,

        // Arch-level speculation & DFlash2 hooks.
        drafter_diag: ?*const fn () drafter_rows.Diag = null,
        stage_block: ?*const fn (*const Trunk) u32 = null,
        solo_cost_priors: ?*const fn (*const Trunk) ?drafter_rows.CostPriors = null,
        native_eligible: ?*const fn (*const Trunk, sampler.SamplingParams) bool = null,
        reserve_native: ?*const fn (*const ModelConfig, ForwardCtx, *const KVCache, u32, mlx.mlx_stream) anyerror!void = null,
        in_dir_cache_valid: ?*const fn (std.Io, std.mem.Allocator, []const u8, []const u8) bool = null,
    };
}

/// Rank-6 speculation round dispatch hooks (`Mod(t).spec_round_traits`), kept separate from `SpecTraits`
/// so `arch/drafter.zig` never references `generate.Generator`.
pub const SpecRoundTraits = struct {
    const Generator = @import("../generate.zig").Generator;

    next_drafter_round: ?*const fn (*Generator, std.mem.Allocator) anyerror!?Generator.DrafterStepResult = null,
    drafter_resume_after_forced: ?*const fn (*Generator, std.mem.Allocator) anyerror!drafter_rows.Resume = null,
    next_dflash: ?*const fn (*Generator, std.mem.Allocator) anyerror!?Generator.DrafterStepResult = null,
    log_native_round_stats: ?*const fn (*const Generator, u64) void = null,
};

/// Constructs a strongly typed trait contract `T` from an anonymous struct literal `spec`.
/// - Rejects unknown/typo field names at comptime.
/// - Rejects missing required (non-defaulted) fields at comptime.
/// - Adapts comptime-known functions with narrower inferred error sets (`!R` -> `anyerror!R`) or
///   non-optional payloads (`R` -> `?R`) into the exact function-pointer field type of `T`,
///   while compile-checking every parameter count, parameter type, and return type.
pub fn make(comptime T: type, comptime spec: anytype) T {
    return comptime blk: {
        const S = @TypeOf(spec);
        for (@typeInfo(S).@"struct".field_names) |fname| {
            if (!@hasField(T, fname)) {
                @compileError(@typeName(T) ++ " has no field named '" ++ fname ++ "'");
            }
        }
        const t_info = @typeInfo(T).@"struct";
        var out: T = undefined;
        for (t_info.field_names, t_info.field_types, t_info.field_attrs) |fname, FType, fattrs| {
            if (@hasField(S, fname)) {
                @field(out, fname) = coerceField(FType, @field(spec, fname));
            } else if (fattrs.defaultValue(FType)) |default_val| {
                @field(out, fname) = default_val;
            } else {
                @compileError(@typeName(T) ++ " requires field '" ++ fname ++ "'");
            }
        }
        break :blk out;
    };
}

fn isFnPtrType(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.size == .one and p.attrs.@"const" and @typeInfo(p.child) == .@"fn",
        else => false,
    };
}

fn coerceField(comptime Dst: type, comptime val: anytype) Dst {
    const V = @TypeOf(val);
    if (V == @TypeOf(null)) return null;
    if (comptime @typeInfo(Dst) == .optional) {
        const Child = @typeInfo(Dst).optional.child;
        if (comptime isFnPtrType(Child) and (@typeInfo(V) == .@"fn" or isFnPtrType(V))) {
            return adaptFn(Child, val);
        }
        return val;
    }
    if (comptime isFnPtrType(Dst) and (@typeInfo(V) == .@"fn" or isFnPtrType(V))) {
        return adaptFn(Dst, val);
    }
    if (comptime Dst != V and @typeInfo(Dst) == .@"struct" and @typeInfo(V) == .@"struct") {
        return make(Dst, val);
    }
    return val;
}

fn adaptFn(comptime FnPtr: type, comptime f_in: anytype) FnPtr {
    const f = if (@typeInfo(@TypeOf(f_in)) == .pointer) f_in.* else f_in;
    const dst_fn = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn";
    const src_fn = @typeInfo(@TypeOf(f)).@"fn";
    if (src_fn.param_types.len != dst_fn.param_types.len) {
        @compileError(std.fmt.comptimePrint(
            "trait hook arity mismatch: expected {d} args for {s}, got {d}",
            .{ dst_fn.param_types.len, @typeName(FnPtr), src_fn.param_types.len },
        ));
    }
    // Direct zero-wrapper coercion when the function already has the exact target signature.
    if (@TypeOf(&f) == FnPtr) return &f;

    const Ret = dst_fn.return_type.?;
    const ret_is_err = @typeInfo(Ret) == .error_union;
    const Payload = if (ret_is_err) @typeInfo(Ret).error_union.payload else Ret;
    const ret_is_opt = @typeInfo(Payload) == .optional;
    const src_is_err = @typeInfo(src_fn.return_type.?) == .error_union;
    if (src_is_err and !ret_is_err) {
        @compileError("fallible function cannot satisfy non-error trait hook " ++ @typeName(FnPtr));
    }
    const p = dst_fn.param_types;

    const callWrap = struct {
        inline fn invoke(args: anytype) Ret {
            const raw = if (src_is_err) try @call(.auto, f, args) else @call(.auto, f, args);
            return if (ret_is_opt and @typeInfo(@TypeOf(raw)) != .optional) @as(Payload, raw) else raw;
        }
    }.invoke;

    return switch (p.len) {
        0 => &struct {
            fn call() Ret {
                return callWrap(.{});
            }
        }.call,
        1 => &struct {
            fn call(a0: p[0].?) Ret {
                return callWrap(.{a0});
            }
        }.call,
        2 => &struct {
            fn call(a0: p[0].?, a1: p[1].?) Ret {
                return callWrap(.{ a0, a1 });
            }
        }.call,
        3 => &struct {
            fn call(a0: p[0].?, a1: p[1].?, a2: p[2].?) Ret {
                return callWrap(.{ a0, a1, a2 });
            }
        }.call,
        4 => &struct {
            fn call(a0: p[0].?, a1: p[1].?, a2: p[2].?, a3: p[3].?) Ret {
                return callWrap(.{ a0, a1, a2, a3 });
            }
        }.call,
        5 => &struct {
            fn call(a0: p[0].?, a1: p[1].?, a2: p[2].?, a3: p[3].?, a4: p[4].?) Ret {
                return callWrap(.{ a0, a1, a2, a3, a4 });
            }
        }.call,
        6 => &struct {
            fn call(a0: p[0].?, a1: p[1].?, a2: p[2].?, a3: p[3].?, a4: p[4].?, a5: p[5].?) Ret {
                return callWrap(.{ a0, a1, a2, a3, a4, a5 });
            }
        }.call,
        7 => &struct {
            fn call(a0: p[0].?, a1: p[1].?, a2: p[2].?, a3: p[3].?, a4: p[4].?, a5: p[5].?, a6: p[6].?) Ret {
                return callWrap(.{ a0, a1, a2, a3, a4, a5, a6 });
            }
        }.call,
        8 => &struct {
            fn call(a0: p[0].?, a1: p[1].?, a2: p[2].?, a3: p[3].?, a4: p[4].?, a5: p[5].?, a6: p[6].?, a7: p[7].?) Ret {
                return callWrap(.{ a0, a1, a2, a3, a4, a5, a6, a7 });
            }
        }.call,
        9 => &struct {
            fn call(a0: p[0].?, a1: p[1].?, a2: p[2].?, a3: p[3].?, a4: p[4].?, a5: p[5].?, a6: p[6].?, a7: p[7].?, a8: p[8].?) Ret {
                return callWrap(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8 });
            }
        }.call,
        10 => &struct {
            fn call(a0: p[0].?, a1: p[1].?, a2: p[2].?, a3: p[3].?, a4: p[4].?, a5: p[5].?, a6: p[6].?, a7: p[7].?, a8: p[8].?, a9: p[9].?) Ret {
                return callWrap(.{ a0, a1, a2, a3, a4, a5, a6, a7, a8, a9 });
            }
        }.call,
        else => @compileError("traits.adaptFn: unsupported arity"),
    };
}

/// Returns the typed `BillingTraits` contract for `config`'s architecture, or an all-null default when unclaimed.
pub fn billingFor(config: *const ModelConfig) BillingTraits {
    const tag = @import("config.zig").tagOf(config) orelse return .{};
    return switch (tag) {
        inline else => |t| registry.Mod(t).billing_traits,
    };
}

/// Returns the typed `KernelTraits` contract for `config`'s architecture, or an all-null default when unclaimed.
pub fn kernelsFor(config: *const ModelConfig) KernelTraits {
    const tag = @import("config.zig").tagOf(config) orelse return .{};
    return switch (tag) {
        inline else => |t| registry.Mod(t).kernel_traits,
    };
}

test "traits: every enabled architecture exposes MLX-free BillingTraits and KernelTraits" {
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        const M = registry.Mod(t);
        const bt: BillingTraits = M.billing_traits;
        const kt: KernelTraits = M.kernel_traits;
        _ = .{ bt, kt };
    }
}

test "traits: make validates defaults, exact pass-through, widens non-optional returns and narrower error sets" {
    const testing = std.testing;
    const S = struct {
        fn plain(_: *const ModelConfig) u64 {
            return 42;
        }
        fn exact(_: *const ModelConfig) ?u64 {
            return 99;
        }
        fn fallible(_: *Trunk) error{Boom}!void {
            return error.Boom;
        }
        fn fallibleVal(_: *const ModelConfig) error{Boom}!u64 {
            return 7;
        }
    };
    const bt = make(BillingTraits, .{
        .billed_parked_bytes = S.plain,
        .head_kv_bits = S.exact,
    });
    const cfg: ModelConfig = .{ .model_type = "unclaimed" };
    try testing.expectEqual(@as(?u64, 42), bt.billed_parked_bytes.?(&cfg));
    try testing.expectEqual(@as(?*const fn (*const ModelConfig) ?u64, &S.exact), bt.head_kv_bits);
    try testing.expectEqual(@as(?u64, 99), bt.head_kv_bits.?(&cfg));
    try testing.expectEqual(@as(?*const fn (*const ModelConfig) ?u64, null), bt.cache_reserve);

    const Dummy = struct {
        f: ?*const fn (*Trunk) anyerror!void = null,
        g: ?*const fn (*const ModelConfig) anyerror!?u64 = null,
        refs: LoadRefusals = .{},
    };
    const d = make(Dummy, .{
        .f = S.fallible,
        .g = S.fallibleVal,
        .refs = .{ .ssd_budget_below_vision = "low budget" },
    });
    var t: Trunk = undefined;
    try expectError(error.Boom, d.f.?(&t));
    try testing.expectEqual(@as(?u64, 7), try d.g.?(&cfg));
    try testing.expectEqualStrings("low budget", d.refs.ssd_budget_below_vision.?);
    try testing.expectEqual(@as(?[]const u8, null), d.refs.exl3_rate_groups_unsupported);
}
