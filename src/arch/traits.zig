//! Explicit, compile-time checked architecture trait contracts (`BillingTraits`, `RuntimeTraits`,
//! `PrefixTraits`, `SpecTraits`, `SpecRoundTraits`, `KernelTraits`).
//!
//! Each architecture initializes these structs in `src/<arch>/arch.zig` via `traits.make(Contract, .{ ... })`,
//! turning mistyped hook names or mismatched parameter/return signatures into immediate compile errors
//! instead of silent `null` fallbacks.
const std = @import("std");
const ablation = @import("../ablation.zig");
const cache_transfer = @import("../cache_transfer.zig");
const err_name = @import("../err_name.zig");
const expert_bias_ctrl = @import("../expert_bias/controller.zig");
const generate_types = @import("../generate_types.zig");
const io_util = @import("../io_util.zig");
const kv_disk_types = @import("../kv_disk_types.zig");
const kv_quant_config = @import("../kv_quant_config.zig");
const ledger = @import("../billing/ledger.zig");
const loop_spec = @import("../loop_spec.zig");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const model_weights_types = @import("../model_weights_types.zig");
const mtp_types = @import("../mtp_types.zig");
const prefix_cache_abi = @import("../prefix_cache_abi.zig");
const sampler_types = @import("../sampler_types.zig");
const spec_cost = @import("../spec/cost_model.zig");
const spec_kind = @import("../spec_kind.zig");
const spec_leaf = @import("../spec/types.zig");
const spec_types = @import("../spec_types.zig");
const tokenizer_types = @import("../text/tokenizer_types.zig");
const trunk_types = @import("../trunk_types.zig");
const expectError = @import("../test_expect.zig").expectError;
const handles = @import("handles.zig");
const sched_abi = @import("sched_abi.zig");

const ModelConfig = model.ModelConfig;
const TrunkOpaque = trunk_types.TrunkOpaque;
const ForwardCtx = trunk_types.ForwardCtx;
const KVCache = trunk_types.KVCache;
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

/// Typed load-refusal overrides an arch may provide for shared HTTP refusal messages.
pub const LoadRefusals = struct {
    expert_streaming_unsupported_layout: ?[]const u8 = null,
    trellis_rate_groups_unsupported: ?[]const u8 = null,
    ssd_budget_below_vision: ?[]const u8 = null,
};

pub const RefusalKind = enum {
    expert_streaming_unsupported_layout,
    trellis_rate_groups_unsupported,
    ssd_budget_below_vision,
};

/// How a loaded model's RAM prefix tier holds reusable state.
pub const RamBacking = enum { snapshots, seats };

/// A record an arch keeps beside the hot prefix cache's entries (a live state's).
pub const LiveRecord = @import("prefix_vtable.zig").LiveRecord;

/// Compile-time checked billing hook table for an architecture (`Mod(t).billing_traits`).
/// Every optional hook defaults to `null`; any typo or signature mismatch fails compilation.
pub const BillingTraits = struct {
    ablation_workspace: ?*const fn (*const ModelConfig, usize, u32) ?u64 = null,
    billed_parked_bytes: ?*const fn (*const ModelConfig) ?u64 = null,
    cache_reserve: ?*const fn (*const ModelConfig) ?u64 = null,
    ced_capture_stride: ?*const fn (*const ModelConfig) ?usize = null,
    checkpoint_reserve: ?*const fn (*const ModelConfig, u64, u64) ?u64 = null,
    checkpoints_required: ?*const fn (*const ModelConfig) bool = null,
    chunk_block_bytes: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    chunk_growth_bytes: ?*const fn (*const ModelConfig, u64, u64, u64, trunk_types.Room) ?u64 = null,
    chunk_transient_at: ?*const fn (*const ModelConfig, u64, u64, u64) ?u64 = null,
    chunk_transient_floor: ?*const fn (*const ModelConfig) ?u64 = null,
    coarse_head: ?*const fn (*const ModelConfig) ?u64 = null,
    commit_bytes: ?*const fn (*const ModelConfig, usize, u32, u64, u64, bool, *const fn (*const ModelConfig) u32) ?u64 = null,
    cooler_pipeline_scope: ?*const fn (*const ModelConfig) [16]u8 = null,
    decode_rows: ?*const fn (*const ModelConfig) ?u64 = null,
    dense_rebuild_rows: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    disk_token_bytes: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    engram_host_bytes: ?*const fn (*const ModelConfig) u64 = null,
    fp8_scratch: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    gathered_mask_bytes: ?*const fn (*const ModelConfig, u64, u64) ?u64 = null,
    head_kv_bits: ?*const fn (*const ModelConfig) ?u64 = null,
    head_kv_per_token: ?*const fn (*const ModelConfig) ?u64 = null,
    head_qsa_ring: ?*const fn (*const ModelConfig) ?u64 = null,
    head_rings: ?*const fn (*const ModelConfig) ?u64 = null,
    head_state_per_token: ?*const fn (*const ModelConfig) ?u64 = null,
    holds_off_grid_points: bool = false,
    ledger_terms: ?*const fn (*const ModelConfig, u64, u64) ?ledger.RequestTerms = null,
    ledger_terms_env: ?*const fn (*const ModelConfig, u64, u64, ledger.TermsEnv) ?ledger.RequestTerms = null,
    ledger_wide_chunk_max: ?*const fn (*const ModelConfig) ?u32 = null,
    load_fused_stream_folds_norm: ?*const fn ([]const u8) bool = null,
    load_fused_stream_key: ?*const fn ([]u8, []const u8) ?[]const u8 = null,
    load_ships_head: ?*const fn (std.Io, std.mem.Allocator, []const u8) bool = null,
    load_warmup: ?*const fn (*const ModelConfig, bool) ?u64 = null,
    memory_context: ?*const fn (*const ModelConfig, u64, u64, u64, u64) ?u32 = null,
    neutral_chunk_width: ?*const fn (*const ModelConfig) ?u32 = null,
    neutral_chunk_width_env: ?*const fn (*const ModelConfig, ?u32, ?u32) ?u32 = null,
    page_cache_claim: ?*const fn () u64 = null,
    parked_bytes: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    prefill_chunk_cap: ?*const fn (*const ModelConfig, u64, u64, u64, u64) ?u64 = null,
    prefill_chunk_load_line: ?*const fn (*const ModelConfig, []u8, u32, usize) ?[]const u8 = null,
    request_bill: ?*const fn (*const ModelConfig, u64, u32, u64, u64, ledger.WarmPrefix) ?u64 = null,
    request_bill_context_upper: ?*const fn (*const ModelConfig) ?u32 = null,
    resident_checkpoint_cap: ?*const fn (*const ModelConfig) ?u64 = null,
    retained_checkpoints: ?*const fn (*const ModelConfig, u64, u64) ?u64 = null,
    reusable_under_cap: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    room_after: ?*const fn (*const ModelConfig, u64, u64, trunk_types.Room) ?trunk_types.Room = null,
    serve_planned_borrow_bytes: ?*const fn (*const ModelConfig, bool, u64) u64 = null,
    session_bytes: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    slot_ring: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    state_billed: ?*const fn (*const ModelConfig) ?u64 = null,
    supports_adaptive: bool = false,
    thought_point: ?*const fn (*const ModelConfig, ledger.WarmPrefix) ?u64 = null,
    transient_reserve: ?*const fn (*const ModelConfig, u64, u64, u64) ?u64 = null,
    transient_reserve_credit: ?*const fn (*const ModelConfig, u64) ?u64 = null,
    transient_reserve_env: ?*const fn (*const ModelConfig, u64, u64, u64, ledger.TermsEnv) ?u64 = null,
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
    init: *const fn (std.Io, std.mem.Allocator, ModelConfig, *model_weights_types.WeightsOpaque, mlx.mlx_stream, *TrunkOpaque) err_name.Result(void),
    deinit: *const fn (*TrunkOpaque) void,
    reset_cache: *const fn (*TrunkOpaque) err_name.Result(void),
    warmup: *const fn (*TrunkOpaque) err_name.Result(void),
    forward: *const fn (*TrunkOpaque, *ForwardCtx, mlx.mlx_array) err_name.Result(mlx.mlx_array),
    lm_head_for_draft: *const fn (*TrunkOpaque, mlx.mlx_array) err_name.Result(mlx.mlx_array),
    owns_module_decode_state: *const fn (*TrunkOpaque) bool,

    // Optional handle / host / TP / Cooler plan & sample hooks.
    host: ?*const fn (*TrunkOpaque) *TrunkOpaque = null,
    drop_host_arrays: ?*const fn (u1) void = null,
    follow_loop: ?*const fn (*TrunkOpaque) err_name.Result(void) = null,
    warm_packed_gather: ?*const fn (*TrunkOpaque) err_name.Result(void) = null,
    warm_dry_pipelines: ?*const fn (*TrunkOpaque, u32, u32) err_name.Result(bool) = null,
    warm_logits_dtypes: ?[]const mlx.mlx_dtype = null,
    plan_record: ?*const fn (*TrunkOpaque, ?*handles.MediaTowerOpaque) err_name.Result(void) = null,
    plan_arena: ?*const fn (*TrunkOpaque, u32) err_name.Result(?u64) = null,
    plan_build: ?*const fn (*TrunkOpaque) err_name.Result(void) = null,
    sample_begin: ?*const fn (*TrunkOpaque, sampler_types.Mix) err_name.Result(bool) = null,
    sample_token: ?*const fn (*TrunkOpaque, mlx.mlx_array) err_name.Result(mlx.mlx_array) = null,
    sample_forced: ?*const fn (*TrunkOpaque, u32) err_name.Result(?mlx.mlx_array) = null,
    sample_end: ?*const fn (*TrunkOpaque) err_name.Result(void) = null,
    sample_fail: ?*const fn (*TrunkOpaque) void = null,
    forward_ids: ?*const fn (*TrunkOpaque, []const i32) err_name.Result(?mlx.mlx_array) = null,
    macro_prefill_chunk_max: ?*const fn (*TrunkOpaque, *const ForwardCtx, usize) usize = null,
    forward_macro_prefill_ids: ?*const fn (*TrunkOpaque, *ForwardCtx, []const i32) err_name.Result(mlx.mlx_array) = null,
    /// The macro forward fills `ctx.macro_capture`: a draft head's prompt history and the restore points inside a
    /// group ride it, so neither narrows the group.
    macro_prefill_captures: bool = false,
    /// The macro forward has no sliding-window path, whatever the config's window says: a grouped step keeps a short tail.
    macro_prefill_windowless: bool = false,
    glue_begin: ?*const fn (*TrunkOpaque) err_name.Result(bool) = null,
    glue_keep: ?*const fn (*TrunkOpaque, *mlx.mlx_array) err_name.Result(void) = null,
    glue_end: ?*const fn (*TrunkOpaque) err_name.Result(void) = null,
    glue_abort: ?*const fn (*TrunkOpaque) void = null,

    // Optional serve / warm hooks.
    serve_install: ?*const fn (u64) void = null,
    serve_uninstall: ?*const fn () void = null,
    serve_unload_model: ?*const fn (*const ModelConfig) void = null,
    serve_enter_vision: ?*const fn (u64, *const ModelConfig) void = null,
    serve_leave_vision: ?*const fn (*const ModelConfig) void = null,
    serve_load_lines: ?*const fn (*const ModelConfig, LoadLog) void = null,
    warm_bytes: ?*const fn (std.builtin.AtomicOrder) u64 = null,
    warm_total: ?*const fn (std.builtin.AtomicOrder) u64 = null,

    // Optional model-load & ubench hooks.
    load_weights: ?*const fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, bool, *model_weights_types.WeightsOpaque) err_name.Result(bool) = null,
    load_individual_expert_weights: ?*const fn (std.Io, std.mem.Allocator, []const u8, bool, *model_weights_types.WeightsOpaque) err_name.Result(bool) = null,
    load_resident_bytes: ?*const fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, bool, bool) err_name.Result(?u64) = null,
    load_warm_verify: ?*const fn (*const ModelConfig, *TrunkOpaque, u32, KVQuantConfig) err_name.Result(void) = null,
    load_check_ple_placement: ?*const fn (*const ModelConfig, []const bool) err_name.Result(void) = null,
    load_head: ?*const fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, *TrunkOpaque, bool) ?*anyopaque = null,
    load_free_head: ?*const fn (std.mem.Allocator, *anyopaque) void = null,
    load_head_depth_cap: ?*const fn (*const ModelConfig, *anyopaque) u32 = null,
    load_prepare: ?*const fn (*const ModelConfig, *TrunkOpaque) void = null,
    load_warm_spec: ?*const fn (std.Io, *const ModelConfig, *TrunkOpaque, ?*anyopaque, KVQuantConfig) void = null,
    load_follow_until_warm_done: ?*const fn (*TrunkOpaque) err_name.Result(void) = null,
    load_refusals: LoadRefusals = .{},
    load_log_load: ?*const fn (*const ModelConfig, KVQuantConfig, bool, LoadLogInfo) void = null,
    load_warm_ubench: ?*const fn (std.mem.Allocator, *TrunkOpaque, KVQuantConfig, *tokenizer_types.TokenizerOpaque) void = null,
    load_ubench_mark: ?*const fn (*TrunkOpaque) err_name.Result(bool) = null,
    load_ubench_rollback: ?*const fn (*TrunkOpaque, *ForwardCtx) err_name.Result(void) = null,
    load_ubench_drop_mark: ?*const fn (*TrunkOpaque) void = null,

    /// Optional live cache-bias hot-update hook for archs whose stream engine does not live on `Trunk.expert_stream`.
    /// After `label`: `auto` (per-layer calibration), `adaptive` (live target-mean controller), the caller-resolved
    /// prefix-cache layout key, and whether a disk prefix cache forbids layout changes.
    apply_cache_bias: ?*const fn (*TrunkOpaque, f32, ?[]const u8, bool, bool, f32, bool) bool = null,
    /// The cache bias of such an engine; null where it is off.
    cache_bias_ctrl: ?*const fn (*TrunkOpaque) ?*expert_bias_ctrl.BiasController = null,

    // Optional adaptive-serving hooks.
    adaptive_enabled: ?*const fn (*TrunkOpaque) bool = null,
    adaptive_attach_profiles: ?*const fn (*TrunkOpaque, ?*const ablation.Registry) void = null,
    adaptive_rebind: ?*const fn (*TrunkOpaque, u32, u32) err_name.Result(void) = null,
    adaptive_follow: ?*const fn (*TrunkOpaque) err_name.Result(void) = null,
    adaptive_stamp_identity: ?*const fn (*ModelConfig, *TrunkOpaque, KVQuantConfig) void = null,
    adaptive_capture: ?*const fn (*const sched_abi.LoadedViewOpaque, std.mem.Allocator, []const u8, cache_transfer.Budget) err_name.Result(cache_transfer.Snapshot) = null,
    adaptive_park_all: ?*const fn (*const sched_abi.LoadedViewOpaque, std.mem.Allocator, std.Io, *cache_transfer.ParkedExportStore, cache_transfer.Budget) usize = null,
    adaptive_attach: ?*const fn (*const sched_abi.LoadedViewOpaque, []const u8, cache_transfer.Decoded, cache_transfer.Budget, ?*const ablation.Registry) err_name.Result(void) = null,

    // Optional live hot-reconfig hooks (zero-reload parameter updates on an idle ready model).
    reconfig_seats: ?*const fn (*TrunkOpaque, u32) bool = null,
    reconfig_loop_params: ?*const fn (std.mem.Allocator, *TrunkOpaque, *ModelConfig, ?u32, ?f64, ?loop_spec.CdRef, ?f64) bool = null,
    prefetch_lead_rows: u8 = 0,
};

/// Compile-time checked prefix-cache contract parameterized by the arch's associated types (`Mod(t).prefix_traits`).
pub fn PrefixTraits(comptime StateT: type, comptime CacheStateT: type) type {
    return struct {
        pub const State = StateT;
        pub const CacheState = CacheStateT;

        restore_point_model: ?*const fn (*TrunkOpaque) bool = null,
        ram_backing: ?*const fn (*TrunkOpaque) RamBacking = null,
        parked_seat_bytes: ?*const fn (*TrunkOpaque, usize) ?u64 = null,
        capture_checkpoint: ?*const fn (std.mem.Allocator, *TrunkOpaque, *const ForwardCtx, usize, bool) err_name.Result(?trunk_types.SSMCheckpoint) = null,
        /// Lends missing rows of a lean or seat-backed point for a single sibling lookup.
        borrow_checkpoint: ?*const fn (std.mem.Allocator, *TrunkOpaque, *const ForwardCtx, *const trunk_types.SSMCheckpoint) err_name.Result(?trunk_types.SSMCheckpoint) = null,
        row_caps: ?*const fn (*TrunkOpaque, *const ForwardCtx, *@FieldType(trunk_types.Room, "rows")) err_name.Result(void) = null,
        bind_rows: ?*const fn (*TrunkOpaque, *const ForwardCtx, usize) err_name.Result(void) = null,
        checkpoint_max: ?*const fn (u32) u32 = null,
        /// Checkpoints one RAM entry keeps when it differs from `checkpoint_max` (which then caps a prefill alone).
        entry_checkpoint_max: ?*const fn (u32) u32 = null,
        /// Strips the growing rows off every checkpoint of an ascending list below its newest row holder,
        /// marking each `lean`: the list then holds those rows once.
        lean_points: ?*const fn ([]trunk_types.SSMCheckpoint) void = null,
        disk_checkpoint_cap: ?u32 = null,
        set_disk_grown_spec: ?*const fn (std.mem.Allocator, *const ModelConfig, *kv_disk_types.DiskTierOpaque) err_name.Result(void) = null,
        disk_layout_key: ?*const fn (std.mem.Allocator, *const ModelConfig, []const u8, *TrunkOpaque) err_name.Result(?[]u8) = null,
        adopt_spec_head: ?*const fn (*TrunkOpaque, prefix_cache_abi.SpecAdopt, *const prefix_cache_abi.SpecSnapOpaque, *usize) ?usize = null,
        head_digest: ?*const fn (*TrunkOpaque, *std.crypto.hash.sha2.Sha256, mlx.mlx_stream) err_name.Result(void) = null,

        // State-typed hooks (non-null when StateT != void as required).
        reset: ?*const fn (StateT) void = null,
        state_digest: ?*const fn (StateT, *std.crypto.hash.sha2.Sha256, mlx.mlx_stream) err_name.Result(void) = null,
        live_variant: ?*const fn (StateT) bool = null,
        check_lent: ?*const fn (StateT) err_name.Result(void) = null,
        handover: ?*const fn (*prefix_cache_abi.HotPrefixCacheOpaque, StateT, mlx.mlx_stream) void = null,
        rollback_live: ?*const fn (*prefix_cache_abi.HotPrefixCacheOpaque, StateT, *KVCache, *usize, mlx.mlx_stream, []const u32, bool, kv_disk_types.MediaLimits, ?prefix_cache_abi.RamMatch) ?prefix_cache_abi.LookupResult = null,
        plan_disk_restore: ?*const fn (*prefix_cache_abi.HotPrefixCacheOpaque, *kv_disk_types.DiskTierOpaque, StateT, *KVCache, usize, []const u32, bool, kv_disk_types.MediaLimits) ?prefix_cache_abi.LookupResult = null,
        restore_disk: ?*const fn (*prefix_cache_abi.HotPrefixCacheOpaque, *kv_disk_types.DiskTierOpaque, StateT, *KVCache, usize, []const u32, bool, kv_disk_types.MediaLimits, mlx.mlx_stream) ?prefix_cache_abi.LookupResult = null,
        restore_entry: ?*const fn (*prefix_cache_abi.HotPrefixCacheOpaque, StateT, *prefix_cache_abi.EntryOpaque, usize, []const u32) err_name.Result(usize) = null,

        // CacheState-typed hooks.
        live_record: ?*const fn (*const CacheStateT, usize) ?LiveRecord = null,

        // Slot-request prefill hooks.
        capture_request: ?*const fn (std.mem.Allocator, StateT, usize, mlx.mlx_stream) err_name.Result(trunk_types.SSMCheckpoint) = null,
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

        // Head-typed hooks.
        head_of: ?*const fn (*TrunkOpaque, bool, ?*anyopaque) ?HeadT = null,
        lookup_only: ?*const fn (HeadT) bool = null,
        module_owned: ?*const fn (HeadT) bool = null,
        destroy_head: ?*const fn (HeadT, std.mem.Allocator) void = null,
        make_cache: ?*const fn (HeadT, std.mem.Allocator) err_name.Result(CacheT) = null,
        forward: ?*const fn (HeadT, *TrunkOpaque, *CacheT, mlx.mlx_array, mlx.mlx_array, c_int, mtp_types.StepWant, ?mtp_types.MropeContext, ?[]const u32) err_name.Result(mtp_types.StepOut) = null,
        append_history: ?*const fn (HeadT, *TrunkOpaque, *CacheT, []const u32, mlx.mlx_array, c_int, ?mtp_types.MropeContext, std.mem.Allocator) err_name.Result(void) = null,
        forward_batched_step: ?*const fn (HeadT, *TrunkOpaque, []const *const CacheT, []const spec_types.MtpBatchRowView, u32, u32, mtp_types.StepWant, []mtp_types.StepOut) err_name.Result(void) = null,
        draft_select_batched: ?*const fn (HeadT, *TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array) err_name.Result(mlx.mlx_array) = null,
        can_rerank_drafts: ?*const fn (HeadT) bool = null,
        draft_select: ?*const fn (HeadT, *TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array) err_name.Result(mlx.mlx_array) = null,
        draft_shortlist: ?*const fn (HeadT, *TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array) err_name.Result(?mtp_types.Shortlist) = null,
        cost_surface: ?*const fn (HeadT, *const TrunkOpaque, KVQuantConfig) spec_kind.MtpCostSurface = null,
        ev_seed: ?*const fn (HeadT) ?spec_types.EvSeed = null,
        set_ev_seed: ?*const fn (HeadT, [mtp_types.MAX_DEPTH]f32, u32) void = null,
        local_history_window: ?*const fn (HeadT, *const TrunkOpaque) ?spec_types.LocalHistoryWindow = null,

        // Arch-level speculation hooks.
        drafter_diag: ?*const fn () spec_leaf.Diag = null,
        stage_block: ?*const fn (*const TrunkOpaque) u32 = null,
        solo_cost_priors: ?*const fn (*const TrunkOpaque) ?spec_cost.SoloCostPriors = null,
    };
}

/// Rank-6 speculation round dispatch hooks (`Mod(t).spec_round_traits`), kept separate from `SpecTraits`
/// so `arch/drafter.zig` never references `generate.Generator`.
pub const SpecRoundTraits = struct {
    next_drafter_round: ?*const fn (*generate_types.GeneratorOpaque, std.mem.Allocator) err_name.Result(?generate_types.DrafterStepResult) = null,
    drafter_resume_after_forced: ?*const fn (*generate_types.GeneratorOpaque, std.mem.Allocator) err_name.Result(spec_leaf.Resume) = null,
};

/// Constructs a strongly typed trait contract `T` from an anonymous struct literal `spec`.
/// - Rejects unknown/typo field names at comptime.
/// - Rejects missing required (non-defaulted) fields at comptime.
/// - Adapts comptime-known functions with narrower inferred error sets (`!R` -> `anyerror!R`),
///   non-optional payloads (`R` -> `?R`), or typed opaque ABI handles (`*Opaque` <-> `*Concrete`)
///   into the exact function-pointer field type of `T`, while compile-checking every parameter
///   count, parameter type, and return type.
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

fn opaqueMatchesMut(comptime OpaqueT: type, comptime ConcreteT: type) bool {
    if (OpaqueT == anyopaque) return false;
    if (@typeInfo(OpaqueT) != .@"opaque") return false;
    const ti = @typeInfo(ConcreteT);
    if (ti != .@"struct" and ti != .@"union" and ti != .@"enum") return false;
    // Mutable coercion requires a pointer-returning `fromOpaque(*OpaqueT) *ConcreteT` proving
    // layout identity and mutable ownership (read-only views declaring only `fromOpaqueConst`
    // and boxed handle wrappers must NOT be cast to `*ConcreteT`).
    if (@hasDecl(ConcreteT, "fromOpaque")) {
        const FnT = @TypeOf(ConcreteT.fromOpaque);
        if (@typeInfo(FnT) == .@"fn") {
            const f = @typeInfo(FnT).@"fn";
            if (f.param_types.len == 1 and f.param_types[0] == *OpaqueT and f.return_type == *ConcreteT) return true;
        }
    }
    return false;
}

fn opaqueMatchesConst(comptime OpaqueT: type, comptime ConcreteT: type) bool {
    if (opaqueMatchesMut(OpaqueT, ConcreteT)) return true;
    if (OpaqueT == anyopaque) return false;
    if (@typeInfo(OpaqueT) != .@"opaque") return false;
    const ti = @typeInfo(ConcreteT);
    if (ti != .@"struct" and ti != .@"union" and ti != .@"enum") return false;
    if (@hasDecl(ConcreteT, "fromOpaqueConst")) {
        const FnT = @TypeOf(ConcreteT.fromOpaqueConst);
        if (@typeInfo(FnT) == .@"fn") {
            const f = @typeInfo(FnT).@"fn";
            if (f.param_types.len == 1 and f.param_types[0] == *const OpaqueT and f.return_type == *const ConcreteT) return true;
        }
    }
    return false;
}

fn isOpaquePtr(comptime T: type, comptime want_const: bool) bool {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.size == .one and p.attrs.@"const" == want_const and p.child != anyopaque and @typeInfo(p.child) == .@"opaque",
        else => false,
    };
}

fn isSinglePtr(comptime T: type, comptime want_const: bool) bool {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.size == .one and p.attrs.@"const" == want_const,
        else => false,
    };
}

fn isConstSliceOfOpaquePtr(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.size == .slice and p.attrs.@"const" and (isOpaquePtr(p.child, false) or isOpaquePtr(p.child, true)),
        else => false,
    };
}

fn isConstSliceOfSinglePtr(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.size == .slice and p.attrs.@"const" and (isSinglePtr(p.child, false) or isSinglePtr(p.child, true)),
        else => false,
    };
}

fn isPtrToMutSliceOfOpaquePtr(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.size == .one and !p.attrs.@"const" and switch (@typeInfo(p.child)) {
            .pointer => |s| s.size == .slice and !s.attrs.@"const" and isOpaquePtr(s.child, false),
            else => false,
        },
        else => false,
    };
}

fn isPtrToMutSliceOfSinglePtr(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.size == .one and !p.attrs.@"const" and switch (@typeInfo(p.child)) {
            .pointer => |s| s.size == .slice and !s.attrs.@"const" and isSinglePtr(s.child, false),
            else => false,
        },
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

fn paramHasIo(comptime T: type) bool {
    return comptime blk: {
        if (T == std.Io or T == ?std.Io) break :blk true;
        if (@typeInfo(T) == .@"struct") {
            for (@typeInfo(T).@"struct".field_types) |ft| {
                if (ft == std.Io or ft == ?std.Io) break :blk true;
            }
        }
        break :blk false;
    };
}

fn hasIoParams(comptime params: []const ?type) bool {
    for (params) |pt_opt| {
        if (pt_opt) |pt| if (paramHasIo(pt)) return true;
    }
    return false;
}

inline fn rebindIoArgIf(comptime enabled: bool, arg: anytype) @TypeOf(arg) {
    const T = @TypeOf(arg);
    if (comptime T == std.Io) return io_util.localIf(enabled, arg);
    if (comptime T == ?std.Io) return if (arg) |io| io_util.localIf(enabled, io) else null;
    if (comptime paramHasIo(T)) {
        const s = @typeInfo(T).@"struct";
        var copy = arg;
        inline for (s.field_names, s.field_types) |fname, ftype| {
            if (comptime ftype == std.Io) {
                @field(copy, fname) = io_util.localIf(enabled, @field(copy, fname));
            } else if (comptime ftype == ?std.Io) {
                @field(copy, fname) = if (@field(copy, fname)) |io| io_util.localIf(enabled, io) else null;
            }
        }
        return copy;
    }
    return arg;
}

inline fn rebindIoArg(arg: anytype) @TypeOf(arg) {
    return rebindIoArgIf(comptime io_util.unitsEnabled(), arg);
}

inline fn coerceArg(comptime SrcT: type, arg: anytype) SrcT {
    const DstT = @TypeOf(arg);
    if (comptime DstT == SrcT) return rebindIoArg(arg);
    if (comptime isOpaquePtr(DstT, false) and isSinglePtr(SrcT, false) and
        opaqueMatchesMut(@typeInfo(DstT).pointer.child, @typeInfo(SrcT).pointer.child))
    {
        return @ptrCast(@alignCast(arg));
    }
    if (comptime (isOpaquePtr(DstT, false) or isOpaquePtr(DstT, true)) and isSinglePtr(SrcT, true) and
        opaqueMatchesConst(@typeInfo(DstT).pointer.child, @typeInfo(SrcT).pointer.child))
    {
        return @ptrCast(@alignCast(arg));
    }
    if (comptime isOpaquePtr(DstT, true) and @typeInfo(SrcT) == .@"struct" and
        opaqueMatchesConst(@typeInfo(DstT).pointer.child, SrcT))
    {
        const ptr: *const SrcT = @ptrCast(@alignCast(arg));
        return rebindIoArg(ptr.*);
    }
    if (comptime @typeInfo(DstT) == .optional and @typeInfo(SrcT) == .optional) {
        const SrcChild = @typeInfo(SrcT).optional.child;
        return if (arg) |p| coerceArg(SrcChild, p) else null;
    }
    if (comptime isConstSliceOfOpaquePtr(DstT) and isConstSliceOfSinglePtr(SrcT)) {
        const DstElem = @typeInfo(DstT).pointer.child;
        const SrcElem = @typeInfo(SrcT).pointer.child;
        const dst_elem_const = @typeInfo(DstElem).pointer.attrs.@"const";
        const src_elem_const = @typeInfo(SrcElem).pointer.attrs.@"const";
        const matched = comptime if (src_elem_const)
            opaqueMatchesConst(@typeInfo(DstElem).pointer.child, @typeInfo(SrcElem).pointer.child)
        else
            opaqueMatchesMut(@typeInfo(DstElem).pointer.child, @typeInfo(SrcElem).pointer.child);
        if (comptime (!dst_elem_const or src_elem_const) and matched) {
            return @as([*]const SrcElem, @ptrCast(arg.ptr))[0..arg.len];
        }
    }
    if (comptime isPtrToMutSliceOfOpaquePtr(DstT) and isPtrToMutSliceOfSinglePtr(SrcT)) {
        const DstElem = @typeInfo(@typeInfo(DstT).pointer.child).pointer.child;
        const SrcElem = @typeInfo(@typeInfo(SrcT).pointer.child).pointer.child;
        if (comptime opaqueMatchesMut(@typeInfo(DstElem).pointer.child, @typeInfo(SrcElem).pointer.child)) {
            return @ptrCast(arg);
        }
    }
    @compileError("traits.adaptFn: cannot coerce argument " ++ @typeName(DstT) ++ " to " ++ @typeName(SrcT));
}

inline fn coerceRet(comptime DstPayload: type, raw: anytype) DstPayload {
    const SrcRet = @TypeOf(raw);
    if (comptime DstPayload == SrcRet) return raw;
    if (comptime @typeInfo(DstPayload) == .optional) {
        const DstChild = @typeInfo(DstPayload).optional.child;
        if (comptime @typeInfo(SrcRet) == .optional) {
            return if (raw) |v| coerceRet(DstChild, v) else null;
        }
        return @as(DstPayload, coerceRet(DstChild, raw));
    }
    if (comptime isOpaquePtr(DstPayload, false) and isSinglePtr(SrcRet, false) and
        opaqueMatchesMut(@typeInfo(DstPayload).pointer.child, @typeInfo(SrcRet).pointer.child))
    {
        return @ptrCast(raw);
    }
    if (comptime isOpaquePtr(DstPayload, true) and (isSinglePtr(SrcRet, true) or isSinglePtr(SrcRet, false)) and
        opaqueMatchesConst(@typeInfo(DstPayload).pointer.child, @typeInfo(SrcRet).pointer.child))
    {
        return @ptrCast(raw);
    }
    @compileError("traits.adaptFn: cannot coerce return " ++ @typeName(SrcRet) ++ " to " ++ @typeName(DstPayload));
}

pub fn adaptFn(comptime FnPtr: type, comptime f_in: anytype) FnPtr {
    const f = if (@typeInfo(@TypeOf(f_in)) == .pointer) f_in.* else f_in;
    const dst_fn = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn";
    const src_fn = @typeInfo(@TypeOf(f)).@"fn";
    const out_ptr_mode = dst_fn.param_types.len == src_fn.param_types.len + 1 and
        isOpaquePtr(dst_fn.param_types[dst_fn.param_types.len - 1].?, false);
    if (!out_ptr_mode and src_fn.param_types.len != dst_fn.param_types.len) {
        @compileError(std.fmt.comptimePrint(
            "trait hook arity mismatch: expected {d} args for {s}, got {d}",
            .{ dst_fn.param_types.len, @typeName(FnPtr), src_fn.param_types.len },
        ));
    }
    const p = dst_fn.param_types;
    // Direct zero-wrapper coercion only when signature already matches AND no `std.Io` param needs rebinding.
    if (@TypeOf(&f) == FnPtr and !hasIoParams(p)) return &f;

    const Ret = dst_fn.return_type.?;
    const ret_is_result = err_name.isResultType(Ret);
    const ret_is_err = @typeInfo(Ret) == .error_union;
    const Payload = if (ret_is_result) Ret.Payload else if (ret_is_err) @typeInfo(Ret).error_union.payload else Ret;
    const src_is_err = @typeInfo(src_fn.return_type.?) == .error_union;
    const src_is_result = err_name.isResultType(src_fn.return_type.?);
    if ((src_is_err or src_is_result) and !ret_is_err and !ret_is_result) {
        @compileError("fallible function cannot satisfy non-error trait hook " ++ @typeName(FnPtr));
    }

    const callWrap = struct {
        inline fn invoke(args_in: anytype) Ret {
            var call_args: std.meta.ArgsTuple(@TypeOf(f)) = undefined;
            inline for (0..src_fn.param_types.len) |i| {
                call_args[i] = coerceArg(src_fn.param_types[i].?, args_in[i]);
            }
            if (comptime out_ptr_mode) {
                const out_ptr = args_in[src_fn.param_types.len];
                if (comptime ret_is_result) {
                    const raw = if (comptime src_is_err)
                        (@call(.auto, f, call_args) catch |e| return Ret.fail(e))
                    else if (comptime src_is_result) blk: {
                        const r = @call(.auto, f, call_args);
                        if (!r.ok) return .{ .ok = false, .err_ptr = r.err_ptr, .err_len = r.err_len };
                        break :blk r.value;
                    } else @call(.auto, f, call_args);
                    const OutOpaqueT = @typeInfo(@TypeOf(out_ptr)).pointer.child;
                    if (comptime Payload == void) {
                        if (comptime !opaqueMatchesMut(OutOpaqueT, @TypeOf(raw))) {
                            @compileError("traits.adaptFn: out-ptr mismatch " ++ @typeName(@TypeOf(raw)) ++ " -> *" ++ @typeName(OutOpaqueT));
                        }
                        const dst: *@TypeOf(raw) = @ptrCast(@alignCast(out_ptr));
                        dst.* = raw;
                        return Ret.of({});
                    } else if (comptime Payload == bool) {
                        if (comptime @typeInfo(@TypeOf(raw)) == .optional) {
                            const ValT = @typeInfo(@TypeOf(raw)).optional.child;
                            if (comptime !opaqueMatchesMut(OutOpaqueT, ValT)) {
                                @compileError("traits.adaptFn: out-ptr mismatch " ++ @typeName(ValT) ++ " -> *" ++ @typeName(OutOpaqueT));
                            }
                            if (raw) |v| {
                                const dst: *ValT = @ptrCast(@alignCast(out_ptr));
                                dst.* = v;
                                return Ret.of(true);
                            }
                            return Ret.of(false);
                        } else {
                            if (comptime !opaqueMatchesMut(OutOpaqueT, @TypeOf(raw))) {
                                @compileError("traits.adaptFn: out-ptr mismatch " ++ @typeName(@TypeOf(raw)) ++ " -> *" ++ @typeName(OutOpaqueT));
                            }
                            const dst: *@TypeOf(raw) = @ptrCast(@alignCast(out_ptr));
                            dst.* = raw;
                            return Ret.of(true);
                        }
                    } else {
                        @compileError("traits.adaptFn: out-ptr mode requires Result(void) or Result(bool)");
                    }
                } else {
                    @compileError("traits.adaptFn: out-ptr mode requires err_name.Result return");
                }
            }
            if (comptime ret_is_result) {
                if (comptime src_is_result) {
                    const r = @call(.auto, f, call_args);
                    if (!r.ok) return .{ .ok = false, .err_ptr = r.err_ptr, .err_len = r.err_len };
                    return Ret.of(coerceRet(Payload, r.value));
                } else if (comptime src_is_err) {
                    const raw = @call(.auto, f, call_args) catch |e| return Ret.fail(e);
                    return Ret.of(coerceRet(Payload, raw));
                } else {
                    const raw = @call(.auto, f, call_args);
                    return Ret.of(coerceRet(Payload, raw));
                }
            }
            const raw = if (comptime src_is_err)
                try @call(.auto, f, call_args)
            else if (comptime src_is_result)
                try @call(.auto, f, call_args).unwrap()
            else
                @call(.auto, f, call_args);
            return coerceRet(Payload, raw);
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

test "traits: make validates defaults, exact pass-through, widens non-optional returns and narrower error sets" {
    const testing = std.testing;
    const S = struct {
        fn plain(_: *const ModelConfig) u64 {
            return 42;
        }
        fn exact(_: *const ModelConfig) ?u64 {
            return 99;
        }
        fn fallible(_: *TrunkOpaque) error{Boom}!void {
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
        f: ?*const fn (*TrunkOpaque) anyerror!void = null,
        g: ?*const fn (*const ModelConfig) anyerror!?u64 = null,
        refs: LoadRefusals = .{},
    };
    const d = make(Dummy, .{
        .f = S.fallible,
        .g = S.fallibleVal,
        .refs = .{ .ssd_budget_below_vision = "low budget" },
    });
    var t_raw: u8 = 0;
    const t: *TrunkOpaque = @ptrCast(&t_raw);
    try expectError(error.Boom, d.f.?(t));
    try testing.expectEqual(@as(?u64, 7), try d.g.?(&cfg));
    try testing.expectEqualStrings("low budget", d.refs.ssd_budget_below_vision.?);
    try testing.expectEqual(@as(?[]const u8, null), d.refs.trellis_rate_groups_unsupported);
}

test "traits: paramHasIo detects optional std.Io and structs carrying std.Io fields, and opaqueMatches enforces constness" {
    const WithOptIo = struct { io: ?std.Io = null, x: u32 = 0 };
    const WithNamedIo = struct { clock_io: std.Io, x: u32 = 0 };
    try std.testing.expect(paramHasIo(std.Io));
    try std.testing.expect(paramHasIo(?std.Io));
    try std.testing.expect(paramHasIo(WithOptIo));
    try std.testing.expect(paramHasIo(WithNamedIo));
    try std.testing.expect(!paramHasIo(u32));

    const io = std.testing.io;
    var foreign_vt: std.Io.VTable = io.vtable.*;
    const foreign_io: std.Io = .{ .userdata = io.userdata, .vtable = &foreign_vt };
    const opt_rebound = rebindIoArgIf(true, @as(?std.Io, foreign_io));
    try std.testing.expectEqual(io.vtable, opt_rebound.?.vtable);
    const named_rebound = rebindIoArgIf(true, WithNamedIo{ .clock_io = foreign_io, .x = 5 });
    try std.testing.expectEqual(io.vtable, named_rebound.clock_io.vtable);
    try std.testing.expectEqual(@as(u32, 5), named_rebound.x);

    const ViewOpaque = opaque {};
    const ReadOnlyView = struct {
        v: u32 = 0,
        pub fn fromOpaqueConst(p: *const ViewOpaque) *const @This() {
            return @ptrCast(@alignCast(p));
        }
    };
    const BoxedHandle = struct {
        ptr: *ViewOpaque,
        pub fn fromOpaqueHandle(p: *ViewOpaque) @This() {
            return .{ .ptr = p };
        }
    };
    try std.testing.expect(comptime opaqueMatchesConst(ViewOpaque, ReadOnlyView));
    try std.testing.expect(comptime !opaqueMatchesMut(ViewOpaque, ReadOnlyView));
    try std.testing.expect(comptime !opaqueMatchesConst(ViewOpaque, BoxedHandle));
    try std.testing.expect(comptime !opaqueMatchesMut(ViewOpaque, BoxedHandle));
}
