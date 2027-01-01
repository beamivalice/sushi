//! Runtime architecture dispatch table (`ArchVTable`) and process-wide registry cell.
//!
//! Replaces static comptime `registry.Mod(t)` / `registry.Chat(t)` switches across all shared
//! `src/arch/*.zig`, `src/model.zig`, `src/trunk.zig`, and `src/scheduler.zig` code so NO
//! architecture unit or engine file ever statically imports `src/arch/registry.zig` or any
//! other architecture's folder.
//!
//! Registration:
//! - Link roots (`main.zig`, `host_unit.zig`, `tool_root.zig`, `engine_dylib.zig`,
//!   `bento_main.zig`, `ubench_main.zig`, and `tests*.zig`) export `sushi_arch_register_all`
//!   via `arch/registry.zig` (`exportRoot` / `exportAlways`).
//! - On first lookup (`get`, `all`, `aliases`, etc.), `ensureRegistered()` invokes
//!   `sushi_arch_register_all()` once (guarded by an atomic state inside `Shared(Table, ...)`),
//!   making registration transparent across `-Dunits=false`, `-Dunits=true`, `engine-dylib`,
//!   and every `zig build test-*` binary with zero per-test boilerplate.
const std = @import("std");
const err_name = @import("../err_name.zig");
const shared_cell = @import("../shared_cell.zig");
const unit_split = @import("../unit_split.zig");
const meta = @import("meta.zig");
const handles = @import("handles.zig");
const config_types = @import("config_types.zig");
const sched_abi = @import("sched_abi.zig");
const traits = @import("traits.zig");
const vtable_cell = @import("vtable_cell.zig");
const prefix_vtable = @import("prefix_vtable.zig");

const ablation = @import("../ablation.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const chat = @import("../chat_types.zig");
const engram_store = @import("../engram_store_types.zig");
const expert_bias_contract = @import("../expert_bias/contract.zig");
const expert_geometry = @import("../expert_geometry.zig");
const generate_types = @import("../generate_types.zig");
const hidden_capture = @import("../hidden_capture.zig");
const imatrix = @import("../imatrix_types.zig");
const kld_abi = @import("../kld_abi.zig");
const kv_disk_types = @import("../kv_disk_types.zig");
const kv_offload_types = @import("../kv_offload/types.zig");
const kv_quant_config = @import("../kv_quant_config.zig");
const loop_spec = @import("../loop_spec.zig");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const model_settings = @import("../model_settings.zig");
const model_weights_types = @import("../model_weights_types.zig");
const mrope = @import("../mrope.zig");
const mtp_types = @import("../mtp_types.zig");
const pc_abi = @import("../prefix_cache_abi.zig");
const sampler_types = @import("../sampler_types.zig");
const spec_cost = @import("../spec/cost_model.zig");
const spec_kind = @import("../spec_kind.zig");
const spec_leaf = @import("../spec/types.zig");
const spec_types = @import("../spec_types.zig");
const tokenizer_types = @import("../text/tokenizer_types.zig");
const tp_contract = @import("../tp/contract.zig");
const tp_shard = @import("../tp/shard_spec.zig");
const tp_slice = @import("../tp/slice_plan.zig");
const trunk_types = @import("../trunk_types.zig");
const vision_common = @import("../vision_common_types.zig");

pub const Tag = meta.Tag;
pub const TrunkOpaque = trunk_types.TrunkOpaque;
pub const ForwardCtx = trunk_types.ForwardCtx;
pub const ModelConfig = model.ModelConfig;
pub const KVCache = trunk_types.KVCache;
pub const KVQuantConfig = kv_quant_config.KVQuantConfig;

/// Arguments passed to `StateVTable.init_state` (opaque-weights ABI counterpart of `arch/handle.InitArgs`).
pub const InitArgs = struct {
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    weights: *model_weights_types.WeightsOpaque,
    prefix: []const u8,
    name_buf: *[256]u8,
    s: mlx.mlx_stream,
    owned_bf16: *?[]mlx.mlx_array,
};

pub const ConfigVTable = struct {
    facts: config_types.Facts = .{},
    aliases: []const config_types.Alias = &.{},
    pack_layout: config_types.PackLayout = .{},
    repack: ?config_types.Repack = null,
    per_layer_rope_theta: bool = false,
    has_draft_rerank: bool = false,
    has_cooler_gap: bool = false,
    cache_bias_scale: ?model_settings.CacheBiasScale = null,
    expert_bias_token: ?expert_bias_contract.ExpertBiasToken = null,
    router_score_kind: ?*const fn (*const ModelConfig) ?expert_bias_contract.RouterScoreKind = null,
    serve_defaults: model.ServeDefaults = .{},
    release_config: ?[]const u8 = null,
    cooler_gap: ?*const fn (*const ModelConfig) ?[]const u8 = null,
    expert_pool_bytes: ?*const fn (*const ModelConfig) u64 = null,
    expert_keeps_scales: ?*const fn (*const ModelConfig) bool = null,
    snapshot_backoff: ?*const fn (config_types.TokenLookup, []const u32) ?usize = null,
    parse_config: *const fn (*ModelConfig, std.json.ObjectMap, std.json.ObjectMap) err_name.Result(void),
    parse_dir: ?*const fn (*ModelConfig, std.mem.Allocator, []const u8) err_name.Result(void) = null,
    adopt_layout: ?*const fn (*ModelConfig) void = null,
    adopt_plan: ?*const fn (*ModelConfig) void = null,
    adopt_loaded: ?*const fn (*ModelConfig, *const ModelConfig) void = null,
    sampling_defaults: ?*const fn (*ModelConfig) void = null,
    cache_layout_namespace: ?*const fn (*const ModelConfig) ?[]const u8 = null,
    kv_bytes_per_token: ?*const fn (*const ModelConfig) ?u64 = null,
    drafter_on: ?*const fn (*const ModelConfig) bool = null,
    streamed_resident_split: ?*const fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig) err_name.Result(?model_weights_types.ResidentSplit) = null,
    trailing_pack_layers: ?*const fn (*const ModelConfig) u32 = null,
    resident_extra: ?*const fn (*const ModelConfig) u64 = null,
    streamed_mtp_supported: ?*const fn (expert_geometry.Layout) bool = null,
    expert_stream: *const fn (*const ModelConfig) config_types.ExpertStreamTraits,
    tp_arch_token: ?tp_contract.TpArchToken = null,
    tp_shard_spec: ?*const fn (*const ModelConfig, u32, u32) err_name.Result(?tp_shard.TpShardSpec) = null,
    tp_slice_plan: ?*const fn (*const ModelConfig, u32, u32) err_name.Result(?tp_slice.SlicePlan) = null,
    tp_config_digest: ?*const fn (*const ModelConfig, *std.crypto.hash.sha2.Sha256, ?*const model.ModelConfig.TpDigestEnvForTest) void = null,
    release_own: ?*const fn (*handles.OwnConfigBox) err_name.Result(void) = null,
    release_stq_for_test: ?*const fn (*handles.OwnConfigBox) err_name.Result(void) = null,
};

pub const FlagsVTable = struct {
    options: []const config_types.FlagOption = &.{},
    help: []const config_types.HelpChunk = &.{},
    think_rank: ?u8 = null,
    think_help: ?[]const u8 = null,
    think_refusal: ?[]const u8 = null,
    supports_loop: bool = false,
    supports_loop_exit: bool = false,
    default_loop_depth: u32 = 0,
    default_loop_cd_omega: f32 = 0,
    probe_loop: ?*const fn (std.Io, *ModelConfig, []const u8, bool) void = null,
    supports_lora: bool = false,
    supports_mtp_lora: bool = false,
    probe_lora: ?*const fn (std.Io, *ModelConfig, []const u8, bool) void = null,
    cache_geometry: ?*const fn (*const ModelConfig) engram_store.CacheGeometry = null,
    engram_kind: ?*const fn (*const ModelConfig) config_types.EngramKind = null,
    refusal: ?*const fn (*const ModelConfig, config_types.LaunchFlagUse) ?[]const u8 = null,
    mtp_depth_cap: ?*const fn (*const ModelConfig) ?config_types.MtpDepthCap = null,
    kv_format: ?*const fn (*const ModelConfig) ?[]const u8 = null,
    configure_kv: ?*const fn (*ModelConfig, ?KVQuantConfig) void = null,
    kv_quant_choices: []const []const u8 = &.{},
    settings_kv_quant_ignored: ?[]const u8 = null,
    mtp_off_line: ?[]const u8 = null,
    kv_quant_request_refusal: ?*const fn (KVQuantConfig) ?[]const u8 = null,
    command: ?config_types.FlagCommandEntry = null,
};

pub const SlotRequestOps = struct {
    init_request: ?*const fn (std.mem.Allocator, *const ModelConfig) err_name.Result(?handles.SlotRequest) = null,
    ctx_for_slot: *const fn (*handles.SlotRequest) handles.CtxBox,
    request_of_ctx: *const fn (*const handles.CtxBox) ?handles.RequestRef,
    request_ablated: ?*const fn (*const handles.SlotRequestOpaque) bool = null,
    stamp_request: ?*const fn (*handles.SlotRequestOpaque, ?ablation.Active, [32]u8) void = null,
};

pub const StateVTable = struct {
    ctx_of: ?*const fn (*handles.StateBox) handles.CtxBox = null,
    runs_own_model: ?*const fn (*const handles.StateBox) bool = null,
    served_warm_begin: ?*const fn (*handles.StateBox) void = null,
    served_warm_end: ?*const fn (*handles.StateBox) void = null,
    shares_readonly: ?*const fn (*const handles.StateBox) bool = null,
    compile: ?*const fn (*TrunkOpaque, config_types.CompileSet) void = null,
    apply_head_kv_quant: ?*const fn (*TrunkOpaque, KVQuantConfig) err_name.Result(void) = null,
    build_draft_rerank: ?*const fn (*TrunkOpaque) err_name.Result(bool) = null,
    draft_shortlists: ?*const fn (*TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array, []mtp_types.Shortlist) err_name.Result(bool) = null,
    mark_head_checkpoint: ?*const fn (*TrunkOpaque, usize) err_name.Result(void) = null,
    log_head_checkpoint_failure: ?*const fn ([]const u8) void = null,
    mark_tables_stale: ?*const fn (*TrunkOpaque) void = null,
    reset_tables: ?*const fn (*TrunkOpaque) void = null,
    release_group: ?*const fn (*TrunkOpaque, *ForwardCtx) err_name.Result(void) = null,
    drop_group: ?*const fn (*TrunkOpaque, []trunk_types.SSMCacheEntry) err_name.Result(void) = null,
    flush_deferred: ?*const fn (*TrunkOpaque, *ForwardCtx) err_name.Result(void) = null,
    flush_deferred_group: ?*const fn (*TrunkOpaque, []const *ForwardCtx) err_name.Result(void) = null,
    discard_deferred: ?*const fn (*TrunkOpaque, *ForwardCtx) void = null,
    scan_affine_prefill: ?*const fn (*const handles.StateBox, *ModelConfig) err_name.Result(void) = null,
    out_stream: ?*const fn (*const handles.StateBox, mlx.mlx_stream) mlx.mlx_stream = null,
    mrope_of: ?*const fn (*const handles.CtxBox) ?mrope.PositionContext = null,
    set_layer_capture: ?*const fn (*handles.CtxBox, ?mlx.mlx_array, bool) void = null,
    set_mrope: ?*const fn (*handles.CtxBox, ?[]const i32, usize, i32) void = null,
    set_verify_rows: ?*const fn (*handles.CtxBox, bool) void = null,
    verify_rows_max: ?*const fn (*const ModelConfig) ?usize = null,
    log_meters: ?*const fn (*handles.CtxBox) void = null,
    spec_rolls_back: ?*const fn (*const handles.StateBox) bool = null,
    row_verify: ?*const fn (*const handles.StateBox) bool = null,
    head_cache: ?*const fn (*const handles.StateBox) ?*const KVCache = null,
    head_entry: ?*const fn (*handles.StateBox) ?*trunk_types.SSMCacheEntry = null,
    verify_rows_grouped: ?*const fn (*TrunkOpaque, []const mlx.mlx_array, []const *ForwardCtx) bool = null,
    forward_verify_rows_grouped: ?*const fn (*TrunkOpaque, []const mlx.mlx_array, []const *ForwardCtx, []mlx.mlx_array, []mlx.mlx_array, []mlx.mlx_array) err_name.Result(void) = null,
    warm_draft_tokens: ?*const fn (*TrunkOpaque, []const *ForwardCtx, []const []const u32) void = null,
    raw_embedding: ?*const fn (*const handles.StateBox, mlx.mlx_array) err_name.Result(?mlx.mlx_array) = null,
    init_state: ?*const fn (*handles.StateBox, InitArgs) err_name.Result(?trunk_types.ExpertStreamPartsOpaque) = null,
    head_shortlist: ?*const fn (*const TrunkOpaque, mlx.mlx_array) err_name.Result(?mlx.mlx_array) = null,
    consume_kv_offload_cold_round: ?*const fn (*handles.StateBox) bool = null,
    slot_request: ?SlotRequestOps = null,

    pub fn keepsRequest(self: StateVTable) bool {
        return self.slot_request != null;
    }
};

pub const QsaKeyAppendPlan = prefix_vtable.QsaKeyAppendPlan;
pub const PrefixAuxVTable = prefix_vtable.PrefixAuxVTable;
pub const PrefixDiskVTable = prefix_vtable.PrefixDiskVTable;

/// Non-null capability bundle for architectures owning live prefix restore state (`PrefixTypes.State != void`).
pub const PrefixStateOps = struct {
    reset: *const fn (*handles.PrefixStateOpaque) void,
    state_digest: *const fn (*handles.PrefixStateOpaque, *std.crypto.hash.sha2.Sha256, mlx.mlx_stream) err_name.Result(void),
    live_variant: ?*const fn (*handles.PrefixStateOpaque) bool = null,
    check_lent: ?*const fn (*handles.PrefixStateOpaque) err_name.Result(void) = null,
    handover: ?*const fn (*pc_abi.HotPrefixCacheOpaque, *handles.PrefixStateOpaque, mlx.mlx_stream) void = null,
    rollback_live: ?*const fn (*pc_abi.HotPrefixCacheOpaque, *handles.PrefixStateOpaque, *KVCache, *usize, mlx.mlx_stream, []const u32, bool, kv_disk_types.MediaLimits, ?pc_abi.RamMatch) ?pc_abi.LookupResult = null,
    plan_disk_restore: ?*const fn (*pc_abi.HotPrefixCacheOpaque, *kv_disk_types.DiskTierOpaque, *handles.PrefixStateOpaque, *KVCache, usize, []const u32, bool, kv_disk_types.MediaLimits) ?pc_abi.LookupResult = null,
    restore_disk: *const fn (*pc_abi.HotPrefixCacheOpaque, *kv_disk_types.DiskTierOpaque, *handles.PrefixStateOpaque, *KVCache, usize, []const u32, bool, kv_disk_types.MediaLimits, mlx.mlx_stream) ?pc_abi.LookupResult,
    restore_entry: *const fn (*pc_abi.HotPrefixCacheOpaque, *handles.PrefixStateOpaque, *pc_abi.EntryOpaque, usize, []const u32) err_name.Result(usize),
};

pub const PrefixVTable = struct {
    has_cache_state: bool = false,
    restore_point_model: ?*const fn (*TrunkOpaque) bool = null,
    ram_backing: ?*const fn (*TrunkOpaque) traits.RamBacking = null,
    parked_seat_bytes: ?*const fn (*TrunkOpaque, usize) ?u64 = null,
    capture_checkpoint: ?*const fn (std.mem.Allocator, *TrunkOpaque, *const ForwardCtx, usize, bool) err_name.Result(?trunk_types.SSMCheckpoint) = null,
    borrow_checkpoint: ?*const fn (std.mem.Allocator, *TrunkOpaque, *const ForwardCtx, *const trunk_types.SSMCheckpoint) err_name.Result(?trunk_types.SSMCheckpoint) = null,
    row_caps: ?*const fn (*TrunkOpaque, *const ForwardCtx, *@FieldType(trunk_types.Room, "rows")) err_name.Result(void) = null,
    bind_rows: ?*const fn (*TrunkOpaque, *const ForwardCtx, usize) err_name.Result(void) = null,
    checkpoint_max: ?*const fn (u32) u32 = null,
    entry_checkpoint_max: ?*const fn (u32) u32 = null,
    lean_points: ?*const fn ([]trunk_types.SSMCheckpoint) void = null,
    disk_checkpoint_cap: ?u32 = null,
    set_disk_grown_spec: ?*const fn (std.mem.Allocator, *const ModelConfig, *kv_disk_types.DiskTierOpaque) err_name.Result(void) = null,
    disk_layout_key: ?*const fn (std.mem.Allocator, *const ModelConfig, []const u8, *TrunkOpaque) err_name.Result(?[]u8) = null,
    adopt_spec_head: ?*const fn (*TrunkOpaque, pc_abi.SpecAdopt, *const pc_abi.SpecSnapOpaque, *usize) ?usize = null,
    head_digest: ?*const fn (*TrunkOpaque, *std.crypto.hash.sha2.Sha256, mlx.mlx_stream) err_name.Result(void) = null,
    commit_kv_offload_sidecar: ?*const fn (*TrunkOpaque, *KVCache, ?*const KVCache, usize, *kv_disk_types.DiskTierOpaque, u64, usize, mlx.mlx_stream) void = null,
    restore_kv_offload_sidecar: ?*const fn (*TrunkOpaque, *KVCache, ?[]trunk_types.SSMCacheEntry, ?*KVCache, *kv_disk_types.DiskTierOpaque, u64, usize, usize, mlx.mlx_stream) err_name.Result(bool) = null,

    // Type-erased State capability bundle (`*handles.PrefixStateOpaque` -> arch's `PrefixTypes.State`).
    state: ?PrefixStateOps = null,

    // Type-erased CacheState hook.
    live_record: ?*const fn (*const anyopaque, usize) ?traits.LiveRecord = null,

    // Slot-request prefill hooks.
    capture_request: ?*const fn (std.mem.Allocator, *anyopaque, usize, mlx.mlx_stream) err_name.Result(trunk_types.SSMCheckpoint) = null,
    restorable_at: ?*const fn (usize) bool = null,
    request_checkpoint_stride: ?*const fn () usize = null,
    request_capture_stride: ?*const fn () usize = null,
    request_capture_backoff: ?*const fn (u32, usize, usize) usize = null,
    request_chunk_end: ?*const fn (usize, usize, usize, usize, usize, bool) usize = null,

    aux: ?*const PrefixAuxVTable = null,
    disk: ?*const PrefixDiskVTable = null,

    pub fn ownsState(self: PrefixVTable) bool {
        return self.state != null;
    }
};

pub const DraftHeadOps = struct {
    head_of: *const fn (*TrunkOpaque, bool, ?*anyopaque) ?*TrunkOpaque,
    lookup_only: ?*const fn (*TrunkOpaque) bool = null,
    module_owned: ?*const fn (*TrunkOpaque) bool = null,
    destroy_head: ?*const fn (*TrunkOpaque, std.mem.Allocator) void = null,
    make_cache: ?*const fn (*TrunkOpaque, std.mem.Allocator) err_name.Result(handles.DraftCacheHandle) = null,
    forward: ?*const fn (*TrunkOpaque, *TrunkOpaque, *handles.DraftCacheHandle, mlx.mlx_array, mlx.mlx_array, c_int, mtp_types.StepWant, ?mtp_types.MropeContext, ?[]const u32) err_name.Result(mtp_types.StepOut) = null,
    append_history: ?*const fn (*TrunkOpaque, *TrunkOpaque, *handles.DraftCacheHandle, []const u32, mlx.mlx_array, c_int, ?mtp_types.MropeContext, std.mem.Allocator) err_name.Result(void) = null,
    forward_batched_step: ?*const fn (*TrunkOpaque, *TrunkOpaque, []const *const handles.DraftCacheHandle, []const spec_types.MtpBatchRowView, u32, u32, mtp_types.StepWant, []mtp_types.StepOut) err_name.Result(void) = null,
    draft_select_batched: ?*const fn (*TrunkOpaque, *TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array) err_name.Result(mlx.mlx_array) = null,
    can_rerank_drafts: ?*const fn (*TrunkOpaque) bool = null,
    draft_select: ?*const fn (*TrunkOpaque, *TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array) err_name.Result(mlx.mlx_array) = null,
    draft_shortlist: ?*const fn (*TrunkOpaque, *TrunkOpaque, mlx.mlx_array, ?mlx.mlx_array) err_name.Result(?mtp_types.Shortlist) = null,
    cost_surface: ?*const fn (*TrunkOpaque, *const TrunkOpaque, KVQuantConfig) spec_kind.MtpCostSurface = null,
    ev_seed: ?*const fn (*TrunkOpaque) ?spec_types.EvSeed = null,
    set_ev_seed: ?*const fn (*TrunkOpaque, [mtp_types.MAX_DEPTH]f32, u32) void = null,
    local_history_window: ?*const fn (*TrunkOpaque, *const TrunkOpaque) ?spec_types.LocalHistoryWindow = null,
};

pub const DraftCacheOps = struct {
    activate: *const fn (*const handles.DraftCacheHandle) void,
    step: *const fn (*const handles.DraftCacheHandle) usize,
    kv: *const fn (*const handles.DraftCacheHandle) ?*KVCache,
    head: ?*const fn (*const handles.DraftCacheHandle) ?*TrunkOpaque = null,
    truncate: *const fn (*handles.DraftCacheHandle, usize, mlx.mlx_stream) err_name.Result(void),
    deinit: *const fn (*handles.DraftCacheHandle) void,
    append_eval_arrays: *const fn (*const handles.DraftCacheHandle, mlx.mlx_vector_array) void,
    rebuilt_from_tail: bool = false,
    position_drift: ?*const fn (*const handles.DraftCacheHandle, usize) i64 = null,
    reserve: *const fn (*const handles.DraftCacheHandle, trunk_types.Hold, mlx.mlx_stream) err_name.Result(void),
    reseed_after_forced_commit: ?*const fn (*const handles.DraftCacheHandle) err_name.Result(bool) = null,
};

pub const DrafterVTable = struct {
    kinds: []const spec_types.Kind = &.{},
    head_kind: ?spec_types.Kind = null,
    uses_drafter_rounds: bool = false,
    batches_head_rows: bool = false,
    head: ?DraftHeadOps = null,
    cache: ?DraftCacheOps = null,
    drafter_diag: ?*const fn () spec_leaf.Diag = null,
    stage_block: ?*const fn (*const TrunkOpaque) u32 = null,
    solo_cost_priors: ?*const fn (*const TrunkOpaque) ?spec_cost.SoloCostPriors = null,
    test_loop_cost_priors: ?*const fn () err_name.Result(void) = null,

    pub fn hasHead(self: DrafterVTable) bool {
        return self.head != null;
    }

    pub fn hasCache(self: DrafterVTable) bool {
        return self.cache != null;
    }
};

/// Dynamic on-demand vision capability bundle (`has_vision_weights` + `vision_attach_bytes` + attach/dry-plan hooks).
pub const DynamicVisionOps = struct {
    /// Zero-I/O check against the open `CheckpointCatalog` for whether the pack ships vision weights.
    has_vision_weights: *const fn (*const catalog_mod.CheckpointCatalog, *const ModelConfig) bool,
    /// Peak attach bytes `B_attach` (weights + BF16 upcast / attach scratch) for dynamic vision mode.
    vision_attach_bytes: *const fn (*const catalog_mod.CheckpointCatalog, *const ModelConfig, bool) ?u64,
    /// Dynamic on-demand tower attach (null in CPU-only `buildHost` tables; non-null in full arch builds).
    attach_tower: ?*const fn (std.Io, std.mem.Allocator, []const u8, ModelConfig) err_name.Result(*anyopaque) = null,
    /// Zero-weight dry tower for load-time Cooler encode-plan recording when dynamic vision is detached.
    init_dry_tower_for_plan: ?*const fn (std.mem.Allocator, ModelConfig) err_name.Result(*anyopaque) = null,
};

pub const MediaVTable = struct {
    mode: meta.Mode,
    claims: *const fn (*const ModelConfig) bool,
    preproc: *const fn (*const ModelConfig) chat.VisionPreproc,
    init_tower: *const fn (std.mem.Allocator, ModelConfig, *model_weights_types.WeightsOpaque) err_name.Result(*anyopaque),
    deinit_tower: *const fn (*anyopaque, std.mem.Allocator) void,
    dynamic_vision: ?DynamicVisionOps = null,
    tower_own_stream: ?*const fn (*const anyopaque) ?mlx.mlx_stream = null,
    tower_forward: *const fn (*anyopaque, mlx.mlx_array, u32, u32) err_name.Result(mlx.mlx_array),
    tower_writes_media: ?*const fn (*const anyopaque) bool = null,
    tower_make_media: ?*const fn (*anyopaque, usize) err_name.Result(mlx.mlx_array) = null,
    tower_encode_into: ?*const fn (*anyopaque, *TrunkOpaque, *mlx.mlx_array, usize, []const u8, u32, u32) err_name.Result(void) = null,
    tower_forward_video: ?*const fn (*anyopaque, mlx.mlx_array, u32, u32, u32) err_name.Result(mlx.mlx_array) = null,
    scratch_bytes: *const fn (*const ModelConfig, u64) u64,
    media_bill: ?*const fn (*const ModelConfig, u64, u64, usize) ?u64 = null,
    planned_image_rows: ?*const fn (chat.VisionPreproc, chat.ImageData) usize = null,
    max_image_patches: ?*const fn (chat.VisionPreproc) u64 = null,
    max_image_rows: ?*const fn (chat.VisionPreproc) usize = null,
    image_rows: ?*const fn (u32, u32, u32) usize = null,
    expand_video: ?*const fn (std.mem.Allocator, *std.ArrayList(u32), *const ModelConfig, ?*const tokenizer_types.TokenizerOpaque, chat.VideoData, usize) err_name.Result(void) = null,
    mrope_positions: ?*const fn (std.mem.Allocator, []const u32, []const chat.ImageData, []const chat.VideoData, *const ModelConfig) err_name.Result(config_types.Mrope) = null,
    plan_image: ?*const fn (chat.VisionPreproc, u32, u32) ?config_types.ImagePlan = null,
    resize: ?*const fn (chat.VisionPreproc, u32, u32, u32) vision_common.Resized = null,
    decode_image: ?*const fn (std.mem.Allocator, []const u8, u32, u32, chat.VisionPreproc) ?chat.ImageData = null,
    normalize_chw: ?*const fn (std.mem.Allocator, chat.VisionPreproc, []f32, []const u8, u32, u32, u32, u32, u32) err_name.Result(void) = null,
    video_resize: ?*const fn (chat.VisionPreproc, u32, u32, u32, u32) ?vision_common.Resized = null,
    test_config: ?*const fn () ModelConfig = null,
    quant_group_at_load: ?*const fn ([]const u8, bool, []const u64) ?u32 = null,
    expand_image: ?*const fn (std.mem.Allocator, *std.ArrayList(u32), *std.ArrayList(chat.PlacedMedia), *const ModelConfig, ?*const tokenizer_types.TokenizerOpaque, chat.ImageData, u32) err_name.Result(usize) = null,
    decode_tile_payload: ?*const fn (std.mem.Allocator, []const u8, chat.VisionPreproc) ?chat.ImageData = null,
    needs_tile_expansion: ?*const fn (chat.VisionPreproc, chat.ImageData) bool = null,
    expand_rgb_to_tile_images: ?*const fn (std.mem.Allocator, []const u8, u32, u32, chat.VisionPreproc, *std.ArrayList(chat.ImageData), *std.ArrayList([]u8)) err_name.Result(usize) = null,
};

pub const SchedVTable = struct {
    packed_prefill_eligible: ?*const fn (*const sched_abi.SlotConstViewOpaque) bool = null,
    packed_max_tokens: ?*const fn (*const TrunkOpaque) usize = null,
    forward_prefill_rows: ?*const fn (*TrunkOpaque, []const mlx.mlx_array, []const *ForwardCtx, []const *trunk_types.PrefilledRow) err_name.Result(void) = null,
    facts: ?*const fn (*const ModelConfig) sched_abi.Facts = null,
    row_cap_override: ?sched_abi.RowCapOverride = null,
    max_concurrent_slots: ?usize = null,
    has_cooler_rows: bool = false,
    cooler_rows: ?*const fn (*const ModelConfig) sched_abi.CoolerRows = null,
    single_request_streamed_one_row: bool = false,
    batches: ?*const fn (*const ModelConfig) bool = null,
    row_cap: ?*const fn (*const ModelConfig) ?usize = null,
    model_batches: ?*const fn (*const TrunkOpaque) bool = null,
    ready_to_batch: ?*const fn (*const TrunkOpaque, *ForwardCtx) bool = null,
    pads_batch: ?*const fn (*const ModelConfig) bool = null,
    batch_arm: ?*const fn (*TrunkOpaque, []const *ForwardCtx) ?sched_abi.BatchArm = null,
    batched_forward: ?*const fn (*const sched_abi.BatchCtxOpaque, std.mem.Allocator, *TrunkOpaque, *[]*sched_abi.SlotViewOpaque, []const u32, []const *ForwardCtx, []const u32, sched_abi.BatchArm, ?*?[]mlx.mlx_array) err_name.Result([]mlx.mlx_array) = null,
    sample_joined_rows: ?*const fn (*TrunkOpaque, []const *generate_types.GeneratorOpaque, []const mlx.mlx_array, []sampler_types.SamplingParams, []i32) err_name.Result(bool) = null,
    observe_batched_tick: ?*const fn (*TrunkOpaque, u64) void = null,
    has_rows_forward: bool = false,
    rows_forward: ?*const fn (*TrunkOpaque, []const u32, []const *ForwardCtx, []const u32, sched_abi.BatchArm, ?*?[]mlx.mlx_array) err_name.Result([]mlx.mlx_array) = null,
    planner_observes_plain_rows: ?*const fn (*const TrunkOpaque) bool = null,
    tick_class: ?*const fn (*const sched_abi.SlotConstViewOpaque) sched_abi.TickClass = null,
    mtp_groupable: ?*const fn (*const sched_abi.SlotConstViewOpaque) bool = null,
    allows_hosted_narrow: ?*const fn (*const sched_abi.SlotConstViewOpaque) bool = null,
    rows_company_min: usize = 2,
    joined_rows_min: usize = 1,
    check_kv_quant: ?*const fn (*const ModelConfig, KVQuantConfig) err_name.Result(void) = null,
    cold_load_bill: ?*const fn (sched_abi.ColdLoad) err_name.Result(?u64) = null,
    model_state_bytes: ?*const fn (*const sched_abi.SlotConstViewOpaque) u64 = null,
    parked_state_bytes: ?*const fn (*const sched_abi.LoadedViewOpaque) u64 = null,
    release_parked: ?*const fn (*const sched_abi.LoadedViewOpaque, sched_abi.ParkedAsk) void = null,
    parked_beside_live: ?*const fn (*const sched_abi.LoadedViewOpaque) u64 = null,
    park_state: ?*const fn (*sched_abi.SlotViewOpaque) void = null,
    commits_at_cull: ?*const fn (*const sched_abi.SlotConstViewOpaque) bool = null,
    prepare_commit: ?*const fn (*sched_abi.SlotViewOpaque) err_name.Result(void) = null,
    publish_live: ?*const fn (sched_abi.PublishCtx, *sched_abi.SlotViewOpaque, *pc_abi.HotPrefixCacheOpaque, []const u32) void = null,
    commit_own: ?*const fn (*pc_abi.HotPrefixCacheOpaque, *sched_abi.SlotViewOpaque, ?*generate_types.GeneratorOpaque, []const u32, ?[]trunk_types.SSMCheckpoint, usize) bool = null,
    cancelled_needs_checkpoints: ?*const fn () bool = null,
    prepare_commit_label: ?[]const u8 = null,
    cancelled_entry_label: ?[]const u8 = null,
    log_checkpoints_kept: ?*const fn (u32, u32, usize) void = null,
    handoff_history: ?*const fn (*sched_abi.SlotViewOpaque, []trunk_types.SSMCheckpoint) void = null,
    mtp_head_commit: ?*const fn (*TrunkOpaque, bool) ?sched_abi.HeadParts = null,
    restore_target: ?*const fn (*sched_abi.SlotViewOpaque, *TrunkOpaque) ?sched_abi.RestoreTarget = null,
    restore_end: ?*const fn (*sched_abi.SlotViewOpaque, *TrunkOpaque) void = null,
    restore_pause: ?*const fn (*sched_abi.SlotViewOpaque, *TrunkOpaque) void = null,
    restore_resume: ?*const fn (*sched_abi.SlotViewOpaque, *TrunkOpaque) void = null,
    write_through: ?*const fn (*pc_abi.HotPrefixCacheOpaque, *sched_abi.SlotViewOpaque, *?u64, []const u32, pc_abi.MediaStamp, []trunk_types.SSMCheckpoint, bool, mlx.mlx_stream) bool = null,
    thought_grid: ?*const fn (*const generate_types.GeneratorOpaque) ?u32 = null,
    arm_thought_point: ?*const fn (*sched_abi.SlotViewOpaque, *generate_types.GeneratorOpaque, bool) void = null,
    arm_decode_end_point: ?*const fn (*sched_abi.SlotViewOpaque, *generate_types.GeneratorOpaque, bool) void = null,
    take_decode_end_point: ?*const fn (*sched_abi.SlotViewOpaque, *pc_abi.HotPrefixCacheOpaque, *generate_types.GeneratorOpaque) ?generate_types.EndPoint = null,
    after_spec_block: ?*const fn (*sched_abi.SlotViewOpaque, *generate_types.GeneratorOpaque, []const u32) void = null,
    end_request: ?*const fn (*const ModelConfig) void = null,
    reset_for_retry: ?*const fn (*const sched_abi.SlotConstViewOpaque, *TrunkOpaque) void = null,
    flush_resident: ?*const fn (*const sched_abi.LoadedViewOpaque, []const u8) void = null,
};

pub const KvOffloadVTable = struct {
    declared: bool = false,
    policy: kv_offload_types.Policy = .host_predictive_exact,
    page_geometry: ?*const fn (*const ModelConfig, u8) kv_offload_types.PageGeometry = null,
    spill_bytes_per_request: ?*const fn (*const ModelConfig, u8, u64) u64 = null,
};

pub const MemoryBillVTable = struct {
    envelope_arch: ?[]const u8 = null,
    has_mtp_tensors_for_config: ?*const fn (*const ModelConfig, *const catalog_mod.CheckpointCatalog) bool = null,
    has_mtp_tensors: ?*const fn (*const catalog_mod.CheckpointCatalog) bool = null,
    disable_drafter: ?*const fn (*ModelConfig) void = null,
    catalog_resident_split: ?*const fn (std.mem.Allocator, *const catalog_mod.CheckpointCatalog, *const ModelConfig, bool, bool, bool, bool, bool) err_name.Result(?model_weights_types.ResidentSplit) = null,
    parse_flag: ?*const fn (*handles.OptionStateBox, []const []const u8, *usize) ?config_types.FlagParseResult = null,
    fill_flag_use: ?*const fn (*const handles.OptionStateBox, *config_types.LaunchFlagUse) void = null,
    apply_config: ?*const fn (*const handles.OptionStateBox, *ModelConfig) void = null,
};

pub const OfflineVTable = struct {
    hidden_capture_width: ?*const fn (*const ModelConfig) usize = null,
    refuse: ?*const fn (*const ModelConfig, kld_abi.Options) err_name.Result(void) = null,
    before_load: ?*const fn (*ModelConfig, kld_abi.Options) err_name.Result(void) = null,
    after_unload: ?*const fn (*const ModelConfig) void = null,
    try_run: ?*const fn (std.mem.Allocator, std.Io, kld_abi.Options, *kld_abi.Out) err_name.Result(bool) = null,
    after_load: ?*const fn (*TrunkOpaque, ModelConfig, KVQuantConfig) err_name.Result(void) = null,
    set_loop_arm: ?*const fn (std.mem.Allocator, *TrunkOpaque, *ModelConfig, loop_spec.SweepArm) err_name.Result(void) = null,
    capture_prompt_chunks: ?*const fn (std.mem.Allocator, *kld_abi.LoadedOpaque, *ForwardCtx, []const u32, *hidden_capture.Writer, usize) err_name.Result(?mlx.mlx_array) = null,
    imatrix_naming: ?imatrix.Naming = null,
};

/// Complete runtime dispatch table for one architecture.
pub const ArchVTable = struct {
    tag: Tag,
    name: [:0]const u8,
    model_types: []const []const u8,
    config_types: []const []const u8,
    discovery_types: []const []const u8,
    host_sized_plan: bool = false,
    loop_catalog: []const loop_spec.CatalogEntry = &.{},
    config: ConfigVTable,
    flags: FlagsVTable,
    billing: traits.BillingTraits,
    kernels: traits.KernelTraits,
    runtime: traits.RuntimeTraits,
    state: StateVTable,
    prefix: PrefixVTable,
    drafter: DrafterVTable,
    spec_rounds: traits.SpecRoundTraits,
    media: MediaVTable,
    sched: SchedVTable,
    kv_offload: KvOffloadVTable,
    memory_bill: MemoryBillVTable,
    offline: OfflineVTable,
};

comptime {
    if (@import("builtin").is_test or !unit_split.units_enabled or shared_cell.isUnitOwner(.host)) {
        err_name.assertNoRawErrors(ArchVTable);
    }
}

pub const max_aliases: usize = 64;
pub const max_flag_options: usize = 64;
pub const max_flag_commands: usize = 16;
pub const max_mtp_markers: usize = 32;
pub const max_loop_catalog: usize = 64;

pub fn prefixEntryOf(vt: *const ArchVTable) prefix_vtable.PrefixEntry {
    const st = vt.prefix.state;
    return .{
        .tag = vt.tag,
        .adopt_spec_head = vt.prefix.adopt_spec_head,
        .reset = if (st) |s| s.reset else null,
        .live_variant = if (st) |s| s.live_variant else null,
        .check_lent = if (st) |s| s.check_lent else null,
        .handover = if (st) |s| s.handover else null,
        .rollback_live = if (st) |s| s.rollback_live else null,
        .plan_disk_restore = if (st) |s| s.plan_disk_restore else null,
        .restore_disk = if (st) |s| s.restore_disk else null,
        .restore_entry = if (st) |s| s.restore_entry else null,
        .live_record = vt.prefix.live_record,
        .aux = vt.prefix.aux,
        .disk = vt.prefix.disk,
    };
}

pub const Table = struct {
    entries: [meta.enabled.len]?*const ArchVTable = @splat(null),
    ordered: [meta.enabled.len]*const ArchVTable = undefined,
    prefix_entries: [meta.enabled.len]prefix_vtable.PrefixEntry = undefined,
    count: usize = 0,
    aliases: [max_aliases]config_types.Alias = undefined,
    aliases_len: usize = 0,
    mtp_markers: [max_mtp_markers][]const u8 = undefined,
    mtp_markers_len: usize = 0,
    loop_catalog: [max_loop_catalog]loop_spec.CatalogEntry = undefined,
    loop_catalog_len: usize = 0,
    prefix_aux: ?*const PrefixAuxVTable = null,
    prefix_disk: ?*const PrefixDiskVTable = null,
};

/// Process-wide shared arch vtable registry cell (owned by `shared_cells.o` under `-Dunits`).
pub const table_cell = vtable_cell.arch_table_ptr_cell;

/// Link-root provider symbol exported by `src/arch/registry.zig` (`exportRoot` / `exportAlways`).
extern fn sushi_arch_register_all() callconv(.c) void;

fn ensurePrefixRegistered(tbl: *const Table) void {
    var pe_ptrs: [meta.enabled.len]*const prefix_vtable.PrefixEntry = undefined;
    for (0..tbl.count) |i| pe_ptrs[i] = &tbl.prefix_entries[i];
    prefix_vtable.registerAll(pe_ptrs[0..tbl.count]);
}

/// Registers the full slice of enabled architecture vtables into the process-wide table.
/// Idempotent and thread-safe when invoked through `ensureRegistered()`.
pub fn registerAll(vts: []const *const ArchVTable) void {
    const slot = table_cell.get();
    if (slot.load(.acquire)) |existing| {
        ensurePrefixRegistered(@ptrCast(@alignCast(existing)));
        return;
    }

    const tbl = std.heap.c_allocator.create(Table) catch @panic("OOM");
    tbl.* = .{};

    for (vts) |vt| {
        const declares_tp = vt.config.tp_shard_spec != null or
            vt.config.tp_slice_plan != null or
            vt.config.tp_config_digest != null or
            vt.runtime.follow_loop != null or
            vt.runtime.load_follow_until_warm_done != null;
        if (declares_tp) {
            if (vt.config.tp_shard_spec == null) @panic("TP arch registered without tp_shard_spec");
            if (vt.config.tp_config_digest == null) @panic("TP arch registered without tp_config_digest");
            const tok = vt.config.tp_arch_token orelse @panic("TP arch registered without sealed TpArchToken");
            if (!tok.isValid()) @panic("TP arch registered with invalid TpArchToken");
        } else if (vt.config.tp_arch_token) |tok| {
            if (!tok.isValid()) @panic("arch registered with invalid TpArchToken");
        }
        const idx: usize = @backingInt(vt.tag);
        tbl.entries[idx] = vt;
        if (tbl.prefix_aux == null and vt.prefix.aux != null) tbl.prefix_aux = vt.prefix.aux;
        if (tbl.prefix_disk == null and vt.prefix.disk != null) tbl.prefix_disk = vt.prefix.disk;
    }

    // Build deterministic enum-order slice + aggregated tables.
    inline for (comptime std.meta.tags(Tag)) |t| {
        if (tbl.entries[@backingInt(t)]) |vt| {
            tbl.ordered[tbl.count] = vt;
            tbl.prefix_entries[tbl.count] = prefixEntryOf(vt);
            tbl.count += 1;
            for (vt.config.facts.mtp_head_markers) |m| {
                if (m.len != 0 and tbl.mtp_markers_len < max_mtp_markers) {
                    tbl.mtp_markers[tbl.mtp_markers_len] = m;
                    tbl.mtp_markers_len += 1;
                }
            }
            for (vt.loop_catalog) |entry| {
                if (tbl.loop_catalog_len < max_loop_catalog) {
                    tbl.loop_catalog[tbl.loop_catalog_len] = entry;
                    tbl.loop_catalog_len += 1;
                }
            }
        }
    }

    // Aliases follow `meta.gate_order` to preserve `sushi list` / `--help` ordering.
    inline for (comptime meta.gate_order) |t| {
        if (tbl.entries[@backingInt(t)]) |vt| {
            for (vt.config.aliases) |al| {
                if (tbl.aliases_len < max_aliases) {
                    tbl.aliases[tbl.aliases_len] = al;
                    tbl.aliases_len += 1;
                }
            }
        }
    }

    if (slot.cmpxchgStrong(null, @ptrCast(tbl), .acq_rel, .acquire)) |existing| {
        std.heap.c_allocator.destroy(tbl);
        ensurePrefixRegistered(@ptrCast(@alignCast(existing)));
        return;
    }
    ensurePrefixRegistered(tbl);
}

pub fn keepRegisterRaw() void {
    vtable_cell.keepRegisterRaw();
}

inline fn tablePtr() *const Table {
    if (table_cell.get().load(.acquire)) |p| return @ptrCast(@alignCast(p));
    return ensureRegisteredSlow();
}

/// Ensures the link-root arch vtable table has been populated at least once.
pub inline fn ensureRegistered() void {
    _ = tablePtr();
}

fn ensureRegisteredSlow() *const Table {
    const slot = table_cell.get();
    if (slot.load(.acquire)) |p| return @ptrCast(@alignCast(p));
    const raw = vtable_cell.arch_raw_cell.get();
    if (raw.state.load(.acquire) != 2) {
        sushi_arch_register_all();
        if (slot.load(.acquire)) |p| return @ptrCast(@alignCast(p));
    }
    if (raw.state.load(.acquire) == 2) {
        var buf: [meta.enabled.len]*const ArchVTable = undefined;
        const n = @min(raw.len, buf.len);
        for (0..n) |i| buf[i] = @ptrCast(@alignCast(raw.ptrs[i]));
        registerAll(buf[0..n]);
    }
    return @ptrCast(@alignCast(slot.load(.acquire).?));
}

/// Returns the registered `ArchVTable` for `tag`.
pub fn get(tag: Tag) *const ArchVTable {
    return tablePtr().entries[@backingInt(tag)] orelse @panic("unregistered arch vtable");
}

/// Returns the registered `ArchVTable` for `tag`, or null if not registered.
pub fn getOpt(tag: Tag) ?*const ArchVTable {
    return tablePtr().entries[@backingInt(tag)];
}

/// Returns every registered `ArchVTable` in `meta.Tag` order.
pub fn all() []const *const ArchVTable {
    const tbl = tablePtr();
    return tbl.ordered[0..tbl.count];
}

/// Returns all registered pack aliases in `meta.gate_order`.
pub fn allAliases() []const config_types.Alias {
    const tbl = tablePtr();
    return tbl.aliases[0..tbl.aliases_len];
}

/// Returns all registered MTP head index markers.
pub fn allMtpHeadMarkers() []const []const u8 {
    const tbl = tablePtr();
    return tbl.mtp_markers[0..tbl.mtp_markers_len];
}

/// Returns all registered official loop adapter catalog entries.
pub fn allLoopCatalog() []const loop_spec.CatalogEntry {
    const tbl = tablePtr();
    return tbl.loop_catalog[0..tbl.loop_catalog_len];
}

/// Returns the registered prefix `aux` vtable (QSA history), or null if no enabled arch provides one.
pub fn prefixAux() ?*const PrefixAuxVTable {
    return tablePtr().prefix_aux;
}

/// Returns the registered prefix `disk` vtable (QSA SSD sidecar), or null if no enabled arch provides one.
pub fn prefixDisk() ?*const PrefixDiskVTable {
    return tablePtr().prefix_disk;
}

/// Looks up an arch vtable by `model_type` (served or config twin).
pub fn findByModelType(model_type: []const u8) ?*const ArchVTable {
    const tag = meta.ofModelType(model_type) orelse meta.ofConfigType(model_type) orelse return null;
    return getOpt(tag);
}

pub const ofModelType = findByModelType;
