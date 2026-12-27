//! Hot-cache, SSD-first, auto-context, launch-setting, per-token geometry, and load-sizing
//! policy (MLX-free, host tier). Rank 3 leaf in the bills DAG: imports only `machine.zig`
//! and `refusal.zig` (never `ledger_plan.zig`, `budget.zig`, or `root.zig`).
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const arch_traits = @import("../arch/traits.zig");
const arch_vtable = @import("../arch/vtable.zig");
const settings_resolve = @import("../settings_resolve.zig");
const sushi_trellis = @import("sushi_trellis");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const model_settings = @import("../model_settings.zig");
const log = @import("../log.zig");
const prefix_policy = @import("../prefix_policy.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const expert_plan = @import("../expert_plan_types.zig");
const mtp_depth_bounds = @import("../mtp_depth_bounds.zig");
const prefill_plan = @import("../prefill_plan.zig");
const gpu_mem = @import("../gpu_mem.zig");
const pool_class = @import("../tensor/pool_class.zig");
const launch_state = @import("../runtime_state.zig");
const bills_machine = @import("machine.zig");
const ledger_mod = @import("ledger.zig");

/// Explicit per-evaluation billing environment eliminating process-global mutation
/// (`ScopedGlobals`) in offline evaluators (`memory_bill`, `recommend`, host tests).
pub const BillingEnv = struct {
    ctx_size: u32 = 0,
    kv_quant_flag: ?trunk.KVQuantConfig = null,
    mtp_flag: ?bool = null,
    mtp_head_kv_quant: bool = false,
    vision_bf16: bool = false,
    margin_bytes: u64 = bills_machine.DEFAULT_BILL_MARGIN_BYTES,
    resolve_env: settings_resolve.ResolveEnv = .{},
    /// The launch's raw `--ssm-checkpoint-stride` (before the tier gate, `launchCheckpointStrideEnv`).
    ssm_checkpoint_stride: u32 = launch_state.SSM_CHECKPOINT_STRIDE_DEFAULT,

    pub fn termsEnv(self: BillingEnv) ledger_mod.TermsEnv {
        return .{
            .ctx_size = self.ctx_size,
            .mtp_flag = self.mtp_flag,
            .mtp_head_kv_quant = self.mtp_head_kv_quant,
            .disk_writer_permit_bytes = prefix_policy.permitForRam(self.resolve_env.total_mem_bytes orelse 0),
        };
    }

    /// Snapshot the current live process/launch globals into an explicit `BillingEnv`.
    pub fn fromProcess() BillingEnv {
        const launch_mtp: ?bool = if (launch_state.liveSchedulerLaunch()) |sch|
            sch.mtp
        else
            launch_state.shared().configured_mtp orelse (if (launch_state.shared().server_config.default_force_mtp) @as(?bool, true) else null);
        const launch_kv: ?trunk.KVQuantConfig = if (launch_state.liveSchedulerLaunch()) |sch|
            sch.kv_quant
        else
            launch_state.shared().configured_kv_quant;
        return .{
            .ctx_size = launch_state.shared().server_config.max_context_size,
            .kv_quant_flag = launch_kv,
            .mtp_flag = launch_mtp,
            .mtp_head_kv_quant = trunk.Trunk.mtpHeadKvQuantFlag().*,
            .vision_bf16 = @import("../vision_common_types.zig").shared().vision_bf16,
            .margin_bytes = bills_machine.billMarginBytes(),
            .resolve_env = settings_resolve.ResolveEnv.fromProcess(),
            .ssm_checkpoint_stride = launch_state.shared().ssm_checkpoint_stride,
        };
    }
};

/// Optional cap on the concurrency used for *memory-bill planning* only, from
/// `SUSHI_BILL_CONCURRENT`. The scheduler still admits up to `config.max_concurrent`
/// requests; admission (`static_bill.check`) gates the extra slots on real headroom.
/// 0 or unset (default) keeps the exact stock behavior.
var bill_concurrent_cap: std.atomic.Value(u32) = .init(0);
pub fn billedConcurrency(config: *const model_mod.ModelConfig) u64 {
    const real: u64 = @max(1, config.max_concurrent);
    var cap = bill_concurrent_cap.load(.acquire);
    if (cap == 0) {
        cap = std.math.maxInt(u32);
        if (std.c.getenv("SUSHI_BILL_CONCURRENT")) |raw| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0;
            if (parsed > 0) cap = parsed;
        }
        bill_concurrent_cap.store(cap, .release);
    }
    return if (cap == std.math.maxInt(u32)) real else @min(real, cap);
}

/// Typed compile-time billing hook table for `config`'s architecture (`arch/traits.zig`).
pub fn billingOf(config: *const model_mod.ModelConfig) arch_traits.BillingTraits {
    return arch_config.billingFor(config);
}

/// Per-token KV bit width for `config`'s MTP head, falling back to `defaultKvBits(config)`.
pub fn headKvBitsOrDefault(config: *const model_mod.ModelConfig) u64 {
    if (billingOf(config).head_kv_bits) |f| if (f(config)) |bits| return bits;
    return defaultKvBits(config);
}

/// Pure `BillingEnv` variant of `headKvBitsOrDefault`.
pub fn headKvBitsOrDefaultEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u64 {
    if (billingOf(config).head_kv_bits != null) {
        return if (env.mtp_head_kv_quant) defaultKvBitsEnv(config, env) else 16;
    }
    return defaultKvBitsEnv(config, env);
}

/// GPU memory the built archs' own mapped tables hold outside any bill, whichever model asks.
pub fn pageCacheClaims() u64 {
    var total: u64 = 0;
    for (arch_vtable.all()) |vt| {
        if (vt.billing.page_cache_claim) |f| total +|= f();
    }
    return total;
}

/// `--mtp` process-wide, or the model's own `"mtp": true` in `model-settings.json` when unflagged.
pub fn forceMtpFor(config: *const model_mod.ModelConfig) bool {
    return mtpChoiceFor(config).forced();
}

/// Pure `BillingEnv` variant of `forceMtpFor`.
pub fn forceMtpForEnv(config: *const model_mod.ModelConfig, env: BillingEnv) bool {
    return mtpChoiceForEnv(config, env).forced();
}

/// Will a request that omits `enable_mtp` run the head on this model? The load-time bills
/// (`sessionBytesPerToken`) price its KV whenever it does, the request-time bill per request.
pub fn mtpHeadDefaultOn(config: *const model_mod.ModelConfig) bool {
    if (arch_config.fact(config, "no_mtp_head")) return false;
    const choice = mtpChoiceFor(config);
    if (choice.forced()) return true;
    return choice.on and model_mod.isServedArch(config.model_type) and (!config.expert_streaming or config.stream_mtp_head);
}

/// Pure `BillingEnv` variant of `mtpHeadDefaultOn`.
pub fn mtpHeadDefaultOnEnv(config: *const model_mod.ModelConfig, env: BillingEnv) bool {
    if (arch_config.fact(config, "no_mtp_head")) return false;
    const choice = mtpChoiceForEnv(config, env);
    if (choice.forced()) return true;
    return choice.on and model_mod.isServedArch(config.model_type) and (!config.expert_streaming or config.stream_mtp_head);
}

/// THIS model's MTP decision and its source, the answer the load log and `/props` read.
pub fn mtpChoiceFor(config: *const model_mod.ModelConfig) model_settings.MtpChoice {
    if (launch_state.liveSchedulerLaunch()) |sch| return model_settings.MtpChoice.resolve(sch.mtp, config.overrides.mtp, model_settings.default_mtp);
    const flag: ?bool = launch_state.shared().configured_mtp orelse (if (launch_state.shared().server_config.default_force_mtp) @as(?bool, true) else null);
    return model_settings.MtpChoice.resolve(flag, config.overrides.mtp, model_settings.default_mtp);
}

/// Pure `BillingEnv` variant of `mtpChoiceFor`.
pub fn mtpChoiceForEnv(config: *const model_mod.ModelConfig, env: BillingEnv) model_settings.MtpChoice {
    return model_settings.MtpChoice.resolve(env.mtp_flag, config.overrides.mtp, model_settings.default_mtp);
}

/// THIS model's KV scheme and its source, the one answer the load log, `/props` and every bill read.
pub fn kvCacheFor(config: *const model_mod.ModelConfig) trunk.KvCacheChoice {
    if (launch_state.liveSchedulerLaunch()) |sch| return kvCacheForLaunch(config, sch.kv_quant);
    return kvCacheForLaunch(config, launch_state.shared().configured_kv_quant);
}

/// Pure `BillingEnv` variant of `kvCacheFor`.
pub fn kvCacheForEnv(config: *const model_mod.ModelConfig, env: BillingEnv) trunk.KvCacheChoice {
    return kvCacheForLaunch(config, env.kv_quant_flag);
}

/// `kvCacheFor` under a given launch choice. An arch with its own storage opts in only on an explicit choice.
pub fn kvCacheForLaunch(config: *const model_mod.ModelConfig, flag: ?trunk.KVQuantConfig) trunk.KvCacheChoice {
    if (flag == null and config.overrides.kv_quant == null and arch_config.fact(config, "own_kv_state")) return .{ .config = .dense, .source = .default };
    return trunk.KvCacheChoice.resolve(flag, config.overrides.kv_quant);
}

pub fn configuredKvQuantFor(config: *const model_mod.ModelConfig) trunk.KVQuantConfig {
    return kvCacheFor(config).config;
}

/// Pure `BillingEnv` variant of `configuredKvQuantFor`.
pub fn configuredKvQuantForEnv(config: *const model_mod.ModelConfig, env: BillingEnv) trunk.KVQuantConfig {
    return kvCacheForEnv(config, env).config;
}

/// The explicit context for THIS model: `--ctx-size`, else its `model-settings.json` `ctx_size`.
/// 0 = auto. Every reader of the manual context goes through here, never `server_config.max_context_size`.
pub fn manualContext(config: *const model_mod.ModelConfig) u32 {
    return model_settings.contextPick(launch_state.shared().server_config.max_context_size, config.overrides.ctx).value;
}

/// Pure `BillingEnv` variant of `manualContext`.
pub fn manualContextEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u32 {
    return model_settings.contextPick(env.ctx_size, config.overrides.ctx).value;
}

pub const DiskAsk = prefix_policy.DiskCacheAsk;
pub const RamAsk = prefix_policy.RamCacheAsk;

/// Server-scope SSD prefix-cache ask (for UI/settings views when no specific model is selected).
pub fn serverDiskAsk() DiskAsk {
    return settings_resolve.serverDiskAsk();
}

/// Server-scope RAM prefix-cache ask (for UI/settings views when no specific model is selected).
pub fn serverRamAsk() RamAsk {
    return settings_resolve.serverRamAsk();
}

/// THIS model's resolved SSD prefix-cache ask: once stamped onto `config.prefix_cache` at load it
/// stays isolated from later server-wide edits; an unstamped test config resolves live.
pub fn diskAskFor(config: *const model_mod.ModelConfig) DiskAsk {
    return if (config.prefix_cache.stamped) config.prefix_cache.diskAsk() else settings_resolve.diskCacheAsk(config);
}

/// Pure `BillingEnv` variant of `diskAskFor`.
pub fn diskAskForEnv(config: *const model_mod.ModelConfig, env: BillingEnv) DiskAsk {
    return if (config.prefix_cache.stamped) config.prefix_cache.diskAsk() else settings_resolve.diskCacheAskWith(config, env.resolve_env);
}

/// THIS model's resolved RAM prefix-cache ask: once stamped onto `config.prefix_cache` at load it
/// stays isolated from later server-wide edits; an unstamped test config resolves live.
pub fn ramAskFor(config: *const model_mod.ModelConfig) RamAsk {
    return if (config.prefix_cache.stamped) config.prefix_cache.plan.ram else settings_resolve.ramCacheAsk(config);
}

/// Pure `BillingEnv` variant of `ramAskFor`.
pub fn ramAskForEnv(config: *const model_mod.ModelConfig, env: BillingEnv) RamAsk {
    return if (config.prefix_cache.stamped) config.prefix_cache.plan.ram else settings_resolve.ramCacheAskWith(config, env.resolve_env);
}

/// Does THIS model run with an SSD tier? The model's plan asked for one and its load did not
/// decline it (`ModelConfig.prefix_cache.disk_declined`); every bill, budget and checkpoint policy reads this.
pub fn diskTierOn(config: *const model_mod.ModelConfig) bool {
    return diskAskFor(config).enabled() and !config.prefix_cache.diskDeclined();
}

/// Pure `BillingEnv` variant of `diskTierOn`.
pub fn diskTierOnEnv(config: *const model_mod.ModelConfig, env: BillingEnv) bool {
    return diskAskForEnv(config, env).enabled() and !config.prefix_cache.diskDeclined();
}

/// Does THIS model enable the RAM prefix-cache tier?
pub fn ramTierOn(config: *const model_mod.ModelConfig) bool {
    return ramAskFor(config).enabled;
}

/// Pure `BillingEnv` variant of `ramTierOn`.
pub fn ramTierOnEnv(config: *const model_mod.ModelConfig, env: BillingEnv) bool {
    return ramAskForEnv(config, env).enabled;
}

/// Requested RAM prefix-cache byte budget for THIS model (0 when RAM tier is off).
pub fn ramAskBytesFor(config: *const model_mod.ModelConfig) u64 {
    const ask = ramAskFor(config);
    return if (ask.enabled) ask.bytes else 0;
}

/// Pure `BillingEnv` variant of `ramAskBytesFor`.
pub fn ramAskBytesForEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u64 {
    const ask = ramAskForEnv(config, env);
    return if (ask.enabled) ask.bytes else 0;
}

/// Post-clamp hot-cache byte budget billed for THIS model: the clamp's answer once resolved, the
/// model's raw RAM ask before load, and 0 when RAM retention is off for this model.
pub fn resolvedPrefixCacheMemFor(config: *const model_mod.ModelConfig) u64 {
    const ask = ramAskFor(config);
    if (!ask.enabled) return 0;
    if (config.prefix_cache.hasResolvedRamBytes()) return config.prefix_cache.resolvedRamBytes();
    return ask.bytes;
}

/// SSD-first predicate for a `ModelConfig`: arch capability / KV-offload / no-RAM + runtime override + disk tier.
pub fn ssdFirstActive(config: *const model_mod.ModelConfig, has_disk: bool, ram_enabled: bool) bool {
    return prefix_cache_mod.ssdFirstActive(config.ssdFirstCapable(), config.kv_offload_active, has_disk, ram_enabled);
}

/// Whether `HotPrefixCache` may be armed for `config` given `enable_ssm_checkpoints`.
pub fn shouldUseHotPrefix(config: *const model_mod.ModelConfig, enable_ssm_checkpoints: bool) bool {
    const cp_req = if (billingOf(config).checkpoints_required) |f| f(config) else false;
    return prefix_cache_mod.HotPrefixCache.shouldUse(cp_req, config.full_attention_interval > 0, enable_ssm_checkpoints);
}

/// Resolved idle RAM allowance (`HotPrefixCache.ssd_idle_mem`) for a static-ledger load: under
/// SSD-first, the requested `--prefix-cache-mem` stands as the idle allowance handed to
/// `spillIdleEntries` and the startup `Allocating` line; off SSD-first (disk off/declined or a
/// RAM-first arch) it is 0.
pub fn staticLedgerSsdIdleMem(config: *const model_mod.ModelConfig, requested: u64) u64 {
    if (!ssdFirstActive(config, diskTierOn(config), ramTierOn(config) or requested > 0)) return 0;
    return requested;
}

/// The most one held restore point's file takes on a load whose tier holds its points off the grid in RAM: the
/// recurrent state of every linear layer, the n-gram layer's convolution window, the newest point's QSA leftover,
/// each layer's token history (`l{d}.ple`, nine u32) and the file's headers.
pub fn heldPointBytes(config: *const model_mod.ModelConfig) u64 {
    const layers: u64 = config.num_hidden_layers;
    return config.ssmCheckpointBytes() +| config.pleCheckpointBytes() +| config.qsaRingBytes() +| kv_disk_cache.FILE_OVERHEAD_BYTES +|
        layers *| (5 *| kv_disk_cache.TENSOR_OVERHEAD_BYTES +| 36);
}

/// The host RAM a load's SSD tier may hold as restore points off its grid (`DiskTier.held_cap`), fixed at load and
/// on the ledger's host line: `HELD_POINTS_PER_REQUEST` points of the pack's own size for every request the load
/// serves at once, so one conversation's points never push another's out to the SSD. 0 where the arch writes its
/// points through, or the launch keeps no SSD-first tier.
pub fn heldPointsBudget(config: *const model_mod.ModelConfig) u64 {
    if (!billingOf(config).holds_off_grid_points or launchCheckpointStride(config) == 0) return 0;
    if (!ssdFirstActive(config, diskTierOn(config), ramTierOn(config))) return 0;
    return billedConcurrency(config) *| kv_disk_cache.HELD_POINTS_PER_REQUEST *| heldPointBytes(config);
}

/// The most the held points take at any instant, the ledger's host line: the budget, and the one point a commit
/// holds beside it until the commit is in the index and the budget is fitted (`DiskTier.held_slack`, `settleHeld`).
pub fn heldPointsBill(config: *const model_mod.ModelConfig) u64 {
    const budget = heldPointsBudget(config);
    return if (budget == 0) 0 else budget +| heldPointBytes(config);
}

/// Pure `BillingEnv` variant of `heldPointsBudget`.
pub fn heldPointsBudgetEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u64 {
    if (!billingOf(config).holds_off_grid_points or launchCheckpointStrideEnv(config, env) == 0) return 0;
    if (!ssdFirstActive(config, diskTierOnEnv(config, env), ramTierOnEnv(config, env))) return 0;
    return billedConcurrency(config) *| kv_disk_cache.HELD_POINTS_PER_REQUEST *| heldPointBytes(config);
}

/// Pure `BillingEnv` variant of `heldPointsBill`.
pub fn heldPointsBillEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u64 {
    const budget = heldPointsBudgetEnv(config, env);
    return if (budget == 0) 0 else budget +| heldPointBytes(config);
}

/// Deterministic baseline host-RAM overhead for a static-ledger model (plan envelopes, tokenizer/BPE tables,
/// runtime metadata, ObjC/Metal host structs; plus expert-stream index/LRU host metadata when streaming).
/// Priced identically in both pre-load (`ledgerBesideLoadBytesFor`) and post-load (`modelHostBill`) so
/// `budget.zig` and `static_bill.open`/`seal` stay strictly 1:1.
pub const HOST_OVERHEAD_BASE_BYTES: u64 = 256 << 20;
pub const HOST_OVERHEAD_STREAMING_BYTES: u64 = 256 << 20;

pub fn hostOverheadBytes(config: *const model_mod.ModelConfig) u64 {
    return HOST_OVERHEAD_BASE_BYTES +| (if (config.expert_streaming) HOST_OVERHEAD_STREAMING_BYTES else 0);
}

/// Pure CPU host-RAM bytes held by Engram / N-gram tables: actual allocated bytes once stamped at load
/// (`config.engram_host_bytes`, 0 when mmap-only or disabled), falling back to the arch's planned estimate
/// (`arch_config.engramHostBytes`) before load.
pub fn actualOrPlannedEngramHostBytes(config: *const model_mod.ModelConfig) u64 {
    return config.engram_host_bytes orelse arch_config.engramHostBytes(config);
}

/// Complete host-RAM line (`Line.host`) committed on a static-ledger load: SSD off-grid restore points
/// (`heldPointsBill`) + CPU Engram/N-gram host tables (`actualOrPlannedEngramHostBytes`) + deterministic
/// host runtime overhead (`hostOverheadBytes`).
pub fn modelHostBill(config: *const model_mod.ModelConfig) u64 {
    return heldPointsBill(config) +| actualOrPlannedEngramHostBytes(config) +| hostOverheadBytes(config);
}

/// PURE: the boot line for a requested hot prefix cache that did not engage, naming the cause that applies.
pub fn hotCacheDisabledLine(buf: []u8, ram_enabled: bool, disk_on: bool, full_attention: bool) []const u8 {
    const text = if (!ram_enabled and !disk_on)
        std.fmt.bufPrint(buf, "Prefix cache: OFF, no prompt-prefix reuse (RAM retention is off and the SSD tier is off; --prefix-cache-mem <n> turns on RAM retention)", .{})
    else if (full_attention)
        std.fmt.bufPrint(buf, "Hot prefix cache: requested but the model uses full-attention-interval — disabled", .{})
    else
        std.fmt.bufPrint(buf, "Hot prefix cache: requested but disabled by scheduler", .{});
    return text catch "Hot prefix cache: disabled";
}

/// The disk bytes the SSD-tier-dependent policies read: this model's ask, or 0 when its tier is off.
pub fn diskBytesFor(config: *const model_mod.ModelConfig) u64 {
    return if (diskTierOn(config)) diskAskFor(config).bytes else 0;
}

/// Pure `BillingEnv` variant of `diskBytesFor`.
pub fn diskBytesForEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u64 {
    return if (diskTierOnEnv(config, env)) diskAskForEnv(config, env).bytes else 0;
}

/// SSM checkpoints feed reusable prefix tiers; 0 when both tiers are off.
pub fn effectiveSsmCheckpointStride(stride: u32, ram_enabled: bool, disk_bytes: u64) u32 {
    if (!ram_enabled and disk_bytes == 0) return 0;
    return stride;
}

/// The SSM checkpoint stride a model's prefill walks at under its resolved tiers, 0 when it takes none: the one
/// reading every bill of a checkpoint (a prefill's, a thought point's, a restore point's) asks, so a bill holds
/// checkpoints only where the walk takes them.
pub fn launchCheckpointStride(config: *const model_mod.ModelConfig) u32 {
    return effectiveSsmCheckpointStride(launch_state.shared().ssm_checkpoint_stride, ramTierOn(config), diskBytesFor(config));
}

/// Pure `BillingEnv` variant of `launchCheckpointStride`.
pub fn launchCheckpointStrideEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u32 {
    return effectiveSsmCheckpointStride(env.ssm_checkpoint_stride, ramTierOnEnv(config, env), diskBytesForEnv(config, env));
}

/// Percentage of the memory-derived ceiling we actually admit as context when
/// `--ctx-size` is absent.
///
/// `computeMaxSafeContext` returns the largest context that FITS right now.
/// Serving at exactly that leaves nothing for the prefix cache to grow into, a
/// second model to load beside this one, or another app to take RAM — and the
/// Metal OOM it would eventually hit is uncatchable (see the auto-context
/// gotcha). Reserve headroom instead.
pub const auto_ctx_safety_pct: u32 = 93;

/// PURE: apply the safety margin and round down to a 1024 boundary so the
/// number reads sanely in logs and client configs. Never returns 0.
///
/// Takes the MEMORY-derived ceiling only. The model's own `max_position_embeddings`
/// is applied afterwards, un-margined: when the checkpoint's max is the binding
/// constraint there is nothing to reserve memory headroom against, and shaving
/// the margin off a 131,072-token model that comfortably fits in RAM just throws
/// context away.
pub fn safeAutoContext(raw: u32) u32 {
    const scaled: u64 = (@as(u64, raw) * auto_ctx_safety_pct) / 100;
    const rounded: u64 = (scaled / 1024) * 1024;
    if (rounded == 0) return @intCast(@max(scaled, 1));
    return @intCast(rounded);
}

/// This model's auto-context: memory ceiling with headroom, then capped by what
/// the checkpoint actually supports. `contextCap` is the rope-derived window:
/// `max_position_embeddings`, or `original_max_position_embeddings × factor` for
/// a YaRN-scaled checkpoint — the same derivation vLLM applies to
/// `max_model_len`, because a position past the scaled window aliases back
/// inside the ramp rather than reading as a longer distance.
/// The context the server advertises, from the largest context memory alone allows (93%
/// margin on the memory number, checkpoint cap afterwards). Shared by the load-time session
/// bill and the boot-time sizer so the two cannot spell the relation two ways.
pub fn autoContextFrom(memory_ctx: u32, ctx_cap: u32, ctx_default: u32) u32 {
    const with_headroom = safeAutoContext(memory_ctx);
    // The default is served only where the margined memory context reaches it: the headroom stays.
    if (ctx_default > 0 and with_headroom >= ctx_default) return ctx_default;
    return if (ctx_cap > 0) @min(with_headroom, ctx_cap) else with_headroom;
}

/// An auto context below this is a memory shortfall, not a choice.
pub const MIN_USEFUL_AUTO_CONTEXT: u32 = 1024;

/// The model's `max_kv_tokens` when it is what holds the context (below the model's own window, and no smaller manual or
/// memory-sized context), else 0: a context refusal names it then, since raising it is the remedy.
pub fn contextKvHold(config: *const model_mod.ModelConfig) u64 {
    if (config.max_kv_tokens == 0 or manualContext(config) > 0) return 0;
    if (config.contextWindow() <= config.max_kv_tokens) return 0;
    // Unpinned, the auto context is sized under the cap, so the cap is what holds it; a pin at the cap's own safety
    // margin (`safeAutoContext`) was sized from the cap too.
    const cap: u32 = @intCast(@min(config.max_kv_tokens, std.math.maxInt(u32)));
    const pinned = config.pinned_context;
    return if (pinned == 0 or pinned >= cap or pinned >= safeAutoContext(cap)) config.max_kv_tokens else 0;
}

/// PURE budget math (no MLX/Metal calls — unit-testable): the largest context
/// length whose KV cache + per-token working set fits under the GPU
/// working-set ceiling, after subtracting what's already resident
/// (`active_mem` — model weights + any resident hot-cache KV) AND the hot
/// prefix cache's FULL byte budget (`hot_cache_reserve`).
///
/// Reserving the whole cache budget — not just its current residency — budgets
/// for STEADY STATE. Over an agentic session the hot cache fills to its cap, so
/// an auto-context computed against an empty cache (24k tokens on a 16 GB Mac)
/// later collides with the filled 2 GB cache plus a
/// large cold MoE prefill and the command buffer OOMs. Subtracting it up front
/// keeps the reported context stable across the session and within the ceiling
/// once the cache is full. The 0.64 factor (two ×4/5 margins) absorbs the
/// prefill compute spike that lands on top of `active_mem`.
/// PURE: the raw largest context the budget fits — no 1024 floor, no
/// `max_pos` clamp. Split out of `safeContextForBudget` because
/// `resolvePrefillChunk` compares rungs against each other and the floor makes
/// a rung that fits NOTHING look identical to one that fits 1024 tokens.
/// The 0.64 factor is the same two x4/5 margins documented below.
pub fn contextForBudget(working_set_limit: u64, active_mem: u64, hot_cache_reserve: u64, per_tok: u64) u64 {
    if (per_tok == 0) return 0;
    const spoken_for: u64 = active_mem +| hot_cache_reserve;
    const usable: u64 = if (working_set_limit > spoken_for) working_set_limit - spoken_for else 0;
    const margined: u128 = ((@as(u128, usable) * 4 / 5) * 4 / 5) / @as(u128, per_tok);
    return @intCast(margined);
}

pub fn safeContextForBudget(
    working_set_limit: u64,
    active_mem: u64,
    hot_cache_reserve: u64,
    per_tok: u64,
    max_pos: u32,
) u32 {
    if (per_tok == 0) return 1024;
    const max_seq: u64 = contextForBudget(working_set_limit, active_mem, hot_cache_reserve, per_tok);
    if (max_seq < 1024) return 1024;

    var result: u32 = if (max_seq > std.math.maxInt(u32)) std.math.maxInt(u32) else @intCast(max_seq);
    // Cap at model's max position embeddings.
    if (max_pos > 0) result = @min(result, max_pos);
    return result;
}

/// The process-wide KV width a request gets when it names none — the same
/// expression `checkAttentionMemory` falls back to, so the sizer and the
/// admission guard read one answer.
///
/// Through `configuredKvQuant`, so a load-time bill gets the boot's `--kv-quant`, not the dense fallback.
pub fn defaultKvBits(config: *const model_mod.ModelConfig) u64 {
    const cfg: trunk.KVQuantConfig = configuredKvQuantFor(config);
    return if (cfg.scheme == .off) 16 else cfg.bits;
}

/// Pure `BillingEnv` variant of `defaultKvBits`.
pub fn defaultKvBitsEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u64 {
    const cfg: trunk.KVQuantConfig = configuredKvQuantForEnv(config, env);
    return if (cfg.scheme == .off) 16 else cfg.bits;
}

/// Widths `resolvePrefillChunk` will step down through. Descending, floored at
/// `prefill_plan.PREFILL_CHUNK_FLOOR` — below that the score-budget path refuses to
/// go either, and a 256-token forward stops amortizing the per-chunk sweeps.
pub const PREFILL_CHUNK_LADDER = [_]u32{ 16384, 8192, 4096, 2048, 1024, 512 };

/// The hot prefix cache's smallest useful budget: a prefill chunk that would price the cache
/// under this steps down instead. Stops `requested == 0` from resolving to the 1-byte floor.
pub const HOT_CACHE_FLOOR_BYTES: u64 = 1024 * 1024 * 1024;

/// The smallest memory context whose margined value (`safeAutoContext`) reaches `target`.
pub fn memoryContextForMargined(target: u32) u32 {
    const want: u64 = if (target >= 1024) std.mem.alignForward(u64, target, 1024) else target;
    const wide: u64 = std.math.divCeil(u64, want * 100, auto_ctx_safety_pct) catch unreachable;
    return @intCast(@min(wide, std.math.maxInt(u32)));
}

/// `bytes` in MB rounded up: a refusal names a need in it, so a need over what is free never reads as the same MB.
pub fn mbUp(bytes: u64) u64 {
    return (bytes +| ((1 << 20) - 1)) >> 20;
}

/// PURE: clamp the hot prefix cache's byte budget to what the loaded weights
/// leave under the GPU ceiling after the serving context's KV and the prefill
/// transient reserve. A 40 GB `--prefix-cache-mem` beside a ~70 GB pack was
/// never validated against this headroom: the cache filled toward its cap and
/// a 143k prefill died in an uncatchable Metal OOM (2026-08-30, Flash-Next on
/// 128 GB). `requested == 0` (byte cap disabled) is bounded too — an uncapped
/// cache beside a large model is exactly that crash. Never returns 0:
/// `initWithMem` reads 0 as "no byte cap", the opposite of no headroom.
pub fn clampedPrefixCacheMem(
    requested: u64,
    gpu_ceiling: u64,
    active_weights: u64,
    ctx_kv_bytes: u64,
    transient_reserve: u64,
) u64 {
    const headroom = @max(gpu_ceiling -| (active_weights +| ctx_kv_bytes +| transient_reserve), 1);
    if (requested == 0) return headroom;
    return @min(requested, headroom);
}

/// What the hot cache gets and what it was charged for getting it.
pub const HotCachePlan = struct {
    /// The width the sizer pinned.
    chunk: u32,
    /// The width the clamp reserved for; not `chunk` on an arch that re-bills per request (`clampReserveWidth`).
    reserve_chunk: u32,
    reserve: u64,
    ctx_kv: u64,
    /// The clamped byte budget handed to `initWithMem`.
    budget: u64,
};

/// SSD-first budget semantics. The RAM-first formula treats the hot cache as what is left
/// after the live session's reserve, which double-counts (the resident entry's arrays are
/// shared with the live KV). Here the budget floors at one entry at the working context and
/// `--prefix-cache-mem` is the RAM allowance for idle entries on top (0 = none idle).
pub fn ssdFirstPrefixCacheMem(
    idle_requested: u64,
    gpu_ceiling: u64,
    active_weights: u64,
    ctx_kv_bytes: u64,
    transient_reserve: u64,
) u64 {
    const headroom = gpu_ceiling -| (active_weights +| ctx_kv_bytes +| transient_reserve);
    const idle = @min(idle_requested, headroom);
    // Never 0: `initWithMem` reads 0 as "no byte cap".
    return @max(ctx_kv_bytes +| idle, 1);
}

/// The context a load-time bill must use, before `pinAutoContext` has run: on an auto boot
/// `getEffectiveContextLength` re-derives through `computeMemoryContext`, which reserves the
/// very ask being resolved and answered a 1024-token placeholder. `cache_reserve` is
/// `CTX_SIZING_CACHE_RESERVE` on both arms so the billed session is the advertised one; it
/// must never be the ask or anything derived from it. Runs `autoContextFrom`, the same helper
/// `autoContextFor` runs.
pub fn resolvedContextForLoad(
    explicit_ctx: u32,
    pinned_ctx: u32,
    ceiling: u64,
    active_mem: u64,
    cache_reserve: u64,
    transient_reserve: u64,
    per_tok: u64,
    ctx_cap: u32,
    ctx_default: u32,
) u32 {
    if (explicit_ctx > 0) return explicit_ctx;
    if (pinned_ctx > 0) return pinned_ctx;
    return autoContextFrom(safeContextForBudget(
        ceiling,
        active_mem,
        cache_reserve +| transient_reserve,
        per_tok,
        0,
    ), ctx_cap, ctx_default);
}

/// Impure wrapper for the model-load site (`model_load.doLoadOnInferenceThread`,
/// reached through the LoadParams/LoadRequest resolver pointer — the scheduler
/// deliberately has no server.zig import): the weights are resident there, so
/// `mlx_get_active_memory` is honest. Logs one line when the clamp bites, and publishes the
/// answer so the auto-context sizer stops reserving a budget the cache never got.
/// The hot-cache reserve the context is sized against at load time on the RAM-first arm: a
/// constant (the server's own `--prefix-cache-mem` default), never the ask. Reading the ask
/// let a 60GB ask collapse the advertised context to 870 tokens; context is the primary
/// claimant and the cache the residual.
pub const CTX_SIZING_CACHE_RESERVE: u64 = 2 * 1024 * 1024 * 1024;

/// The previous context-sizing cache reserve: the raw `--prefix-cache-mem` ask. Kept for
/// ungated archs so their advertised `context_length` does not move. None when RAM retention
/// is off or the model's hot cache never loads.
pub fn legacyPrefixCacheAsk(config: *const model_mod.ModelConfig) u64 {
    if (!ramTierOn(config)) return 0;
    if (!shouldUseHotPrefix(config, launchCheckpointStride(config) > 0)) return 0;
    return ramAskBytesFor(config); // legacy_ask_read
}

/// Pure `BillingEnv` variant of `legacyPrefixCacheAsk`.
pub fn legacyPrefixCacheAskEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u64 {
    if (!ramTierOnEnv(config, env)) return 0;
    const disk_bytes = if (diskTierOnEnv(config, env)) diskAskForEnv(config, env).bytes else 0;
    const stride = effectiveSsmCheckpointStride(env.ssm_checkpoint_stride, true, disk_bytes);
    if (!shouldUseHotPrefix(config, stride > 0)) return 0;
    return ramAskBytesForEnv(config, env);
}

/// An arch whose auto context is the largest one its request bill admits, and that has none pinned yet.
/// Flash-Next's advertised context from the largest one its bill admits: within the measured range the bill
/// (at least 1.1x the live peak) is the one reserve, so no margin goes on top; past it the margin stays.
pub fn billedAdvertisedContext(config: *const model_mod.ModelConfig, memory_ctx: u32) u32 {
    const measured: u32 = @intCast(@min(memory_ctx, MEASURED_NET_MAX_TOKENS) / 1024 * 1024);
    const ctx = @max(safeAutoContext(memory_ctx), measured);
    return if (config.contextCap() > 0) @min(ctx, config.contextCap()) else ctx;
}

pub fn billedAutoContext(config: *const model_mod.ModelConfig) bool {
    return config.longCtxGated() and manualContext(config) == 0 and config.pinned_context == 0;
}

/// The hot-cache ask when nobody named one: `session` (`OneSession.ask`), never under 2 GB. Below
/// one session the cache keeps only a prefix of the longest conversations, the ones whose reuse
/// saves the most prefill. Any other ask (an operator's, even one equal to the default) stands.
pub fn defaultPrefixCacheAsk(requested: u64, explicit: bool, session: u64) u64 {
    if (explicit or requested != launch_state.PREFIX_CACHE_MEM_DEFAULT) return requested;
    return @max(requested, session);
}

/// `defaultPrefixCacheAsk`, unless the arch pins its own unnamed ask (`unnamedCacheAsk`).
pub fn defaultPrefixCacheAskFor(config: *const model_mod.ModelConfig, requested: u64, explicit: bool, session: u64) u64 {
    if (billingOf(config).unnamed_cache_ask) |f| if (f(config, requested, explicit)) |ask| return ask;
    return defaultPrefixCacheAsk(requested, explicit, session);
}

/// What an unnamed hot-cache budget grows toward, and the room the machine leaves it.
pub const OneSession = struct {
    /// One cached session at the working context (`oneSessionEntryBytes`).
    session: u64,
    /// The ceiling less the weights, `claim` and `bill`.
    room: u64,
    /// Admission's bill for a cold prompt that fills the working context.
    bill: u64,
    /// Page cache that must stay resident beside the weights.
    claim: u64,

    /// The session when the room holds it. Else the room, at most half the bill: a session that
    /// outgrows the cache is trimmed by a real copy beside the entry it replaces and its live KV.
    pub fn ask(self: OneSession) u64 {
        if (self.session <= self.room) return self.session;
        return @min(self.room, self.bill / 2);
    }
};

pub fn logOneSessionAsk(ask: u64, ctx_tokens: u64, one: OneSession) void {
    log.info("[hot-cache] budget {d} MB for one session at the working context ({d} tokens, {d} MB; room {d} MB beside the weights, {d} MB of n-gram page cache and a full-context prompt's {d} MB) — --prefix-cache-mem overrides\n", .{
        ask >> 20, ctx_tokens, one.session >> 20, one.room >> 20, one.claim >> 20, one.bill >> 20,
    });
}

/// The SSD bytes one cached token costs this model at these settings, from the serialized geometry:
/// the KV rows at the served width, the one pooled QSA history the entry writes, and the MTP head's KV
/// and history where the head is on. Execution state (the QSA score bank) is
/// RAM-only and never enters it. A recurrent state is kept on every `POINT_GRID` tokens, so its share per token
/// is billed; fixed per-entry sidecars are excluded.
pub fn diskBytesPerToken(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (billingOf(config).disk_token_bytes) |f| if (f(config, kv_bits)) |bytes| return bytes;
    const points = (config.ssmCheckpointBytes() +| kv_disk_cache.POINT_GRID - 1) / kv_disk_cache.POINT_GRID;
    const rows = kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| config.qsaHistoryBytesPerToken() +| points;
    if (arch_config.fact(config, "kda_state") or !config.longCtxGated() or !mtpHeadDefaultOn(config)) return rows;
    const layers = config.attnCacheLayerCount();
    if (layers == 0) return rows;
    return rows +| mtpHeadKvBytesPerToken(config) +| config.qsaHistoryBytesPerToken() / layers;
}

/// The SSD budget the model gets at load, in bytes (0 = tier off); logs the `Allocating` line, or why
/// there is none (`quiet`: neither). Runs on the inference thread beside `prefixCacheMemForLoad`.
/// `held` is what this model's tier already occupies under `dir`: it counts as available, or a restart on a
/// nearly full volume would evict what the last boot stored.
/// The SSD tier's default ask sizes for this many remembered conversations when no byte budget is given. It is a
/// sizing term of the formula, not a retention limit: the cache keeps what its byte budget holds.
pub const default_disk_sizing_entries: u32 = 32;

/// The share of the room `reserve` may claim: the context is the primary claimant, so the cache never takes more than half.
pub fn ctxCacheShare(ceiling: u64, active_mem: u64, reserve: u64) u64 {
    return @min(reserve, admissionAvailable(ceiling, active_mem) / 2);
}

/// The cache reserve the context sizer bills. Gated: the ask-independent constant. Ungated:
/// the raw `--prefix-cache-mem`. Both load-time wrappers must pass the same value.
pub fn ctxSizingCacheReserve(config: *const model_mod.ModelConfig) u64 {
    if (billingOf(config).cache_reserve) |f| if (f(config)) |reserve| return reserve;
    if (!ramTierOn(config)) return 0;
    return if (config.longCtxGated()) CTX_SIZING_CACHE_RESERVE else legacyPrefixCacheAsk(config);
}

/// Pure `BillingEnv` variant of `ctxSizingCacheReserve`.
pub fn ctxSizingCacheReserveEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u64 {
    if (billingOf(config).cache_reserve) |f| if (f(config)) |reserve| return reserve;
    if (!ramTierOnEnv(config, env)) return 0;
    return if (config.longCtxGated()) CTX_SIZING_CACHE_RESERVE else legacyPrefixCacheAskEnv(config, env);
}

/// Pure memory model behind checkAttentionMemory. All quantities in bytes,
/// 25% safety margin included. `chunk` must be the SAME prefill chunk
/// generate.zig will pick (prefill_plan.effectivePrefillChunk) so the
/// admission guard and the real prefill cannot drift. Terms:
///   - kv: persistent for the request; billed at the ACTIVE kv-quant width
///     (+0.5 bit/elem group scale/bias overhead when quantized), not a
///     hardcoded fp16.
///   - scores: the composed-SDPA scratch [heads, chunk, seq] — materialized
///     only for head_dims no fused kernel covers (transformer.
///     prefillHeadDimFused: <= 128 via MLX, 256 via sushi_attn_p256 — unfused
///     only for an exotic dim).
///     Bounded to ~one layer by the adaptive eval cadence
///     (transformer.prefillEvalCadence).
///   - dequant: dense-fp16 rebuild of the FULL quantized cache each layer
///     (KVCache.denseView under --kv-quant).
///   - mlp: QKV/MLP transient envelope; ~3 layers coexist between eval
///     points, and it is CHUNK-bounded, never seq-scaled — the old
///     8×seq×ffn envelope over-billed a 255K prompt by ~60 GB and rejected
///     requests that fit comfortably (PR #69).
///
/// `attn_keys` is how many keys one query actually reads (config.
/// prefillAttnKeys): `seq` for dense causal attention, a much smaller bound for
/// a sparse arch. It scales the SCORE term only — KV/dequant are storage, and
/// a sparse reader still stores every latent it might later attend to.
/// `kv_per_tok` is the whole-model DENSE (f16) KV bytes for one token —
/// `ModelConfig.kvBytesPerToken()`. It replaced a `layers` parameter because
/// neither the layer count nor the per-head width is uniform once an arch
/// interleaves linear-attention layers or stores keys wider than values.
///
/// `hdim` and `score_hdim` are two DIFFERENT widths and only coincide on a
/// symmetric arch. `hdim` is the STORED width the quantized-KV dequant
/// transient is read at; `score_hdim` is the width the score is contracted at
/// (`ModelConfig.prefillScoreHeadDim`), which is what decides whether a fused
/// kernel exists — MLA scores over 192 while storing values at 128, and billing
/// the score term against `head_dim` 128 declared it fused and billed ZERO for
/// a composed path that really does materialize [heads, chunk, seq].
/// KV bytes for ONE token at the width the cache actually STORES. `dense` is
/// `ModelConfig.kvBytesPerToken()` — the arch's own caching-layer count and its
/// own K and V widths, at fp16. `kv_bits == 8` stores symmetric INT8 at `gs=16`
/// with FP16 scales (`9/16 * dense`, 576 B/tok at `D=256`); affine `kv4`/`kv6`
/// store `kv_bits` per element plus a group-64 scale/bias pair (`(2·bits + 1)/32`).
///
/// Both the auto-context sizer and the prefill admission guard bill through
/// here. The sizer used to bill fp16 unconditionally, so a `--kv-quant 4`
/// server reported — and served — under a third of the context it can hold.
pub fn kvBytesPerTokenAtBits(dense: u64, kv_bits: u64) u64 {
    if (kv_bits >= 16) return dense;
    if (kv_bits == 8) return @intCast((@as(u128, dense) * 9) / 16);
    return @intCast((@as(u128, dense) * (2 * kv_bits + 1)) / 32);
}

/// Exact KV bytes per token for a full `KVQuantConfig`: distinguishes `sym_i8`
/// (`(gs + 2) / (2 * gs)` = `9/16` at gs=16) from affine (`(bits * gs + 32) / (16 * gs)` =
/// `17/32` for affine(8) gs=64).
pub fn kvBytesPerTokenForConfig(dense: u64, cfg: trunk.KVQuantConfig) u64 {
    return switch (cfg.scheme) {
        .off => dense,
        .sym_i8 => blk: {
            if (cfg.bits >= 16) return dense;
            const gs: u128 = @max(cfg.group_size, 1);
            break :blk @intCast(@min((@as(u128, dense) * (gs + 2)) / (2 * gs), std.math.maxInt(u64)));
        },
        .affine => blk: {
            if (cfg.bits >= 16) return dense;
            const gs: u128 = @max(cfg.group_size, 1);
            const bits: u128 = cfg.bits;
            break :blk @intCast(@min((@as(u128, dense) * (bits * gs + 32)) / (16 * gs), std.math.maxInt(u64)));
        },
    };
}

/// Context-INDEPENDENT bytes one live slot holds beside its per-token KV: the
/// qwen4 QSA raw-key ring (not kv-quantized) and a ringed sliding layer's
/// retained window plus every checkpoint a slot holds (`SLOT_RING_CHECKPOINTS`;
/// stored like any other cache row, so they follow `kv_bits`).
/// Every sizer that used to add `qsaRingBytes` adds this instead — a second
/// per-slot constant billed at only some of them is the under-bill class.
pub fn slotRingBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (billingOf(config).slot_ring) |f| if (f(config, kv_bits)) |bytes| return bytes;
    const swa = config.swaRingBytes() +| prefix_cache_mod.SLOT_RING_CHECKPOINTS *| config.swaRingCheckpointBytes();
    return config.qsaRingBytes() +| kvBytesPerTokenAtBits(swa, kv_bits) +| batchedDecodeRowsBytes(config);
}

/// What the other rows of a batched decode hold beside this slot's tick; zero where decode does not batch.
pub fn batchedDecodeRowsBytes(config: *const model_mod.ModelConfig) u64 {
    return if (billingOf(config).decode_rows) |f| (f(config) orelse 0) else 0;
}

/// Prompt length up to which Flash-Next's summed terms stand without a net: measured at least a tenth over
/// the live peak (engine-memory-admission.md#bill-net). Past it the bill keeps the quarter its terms were fitted under.
pub const MEASURED_NET_MAX_TOKENS: u64 = 86_016;

/// Estimate peak GPU memory for prefill and reject if it would exceed the Metal
/// working-set ceiling. Exceeding it throws an uncatchable C++ exception on a
/// Metal completion-handler thread and kills the process, so PREVENTION is the
/// only lever — this guard must track what the prefill actually allocates
/// (prefillMemoryNeeded above; chunk choice from prefill_plan.effectivePrefillChunk).
/// `kv_override` is the per-request `kv_quant` body field where the surface
/// parses one (chat/messages/responses); null falls back to the process default.
/// Per-token bytes of the arch's out-of-cache request state as billed: the QSA indexer history
/// at the one copy a live slot holds, plus the f32 block-score bank. One helper because the
/// auto-context sizer and the admission guard must agree.
pub fn statePerTokenBilled(config: *const model_mod.ModelConfig) u64 {
    if (billingOf(config).state_billed) |f| if (f(config)) |bytes| return bytes;
    const one = config.qsaHistoryBytesPerToken();
    if (one == 0) return 0;
    return one + config.qsaScoreBankBytesPerToken();
}

/// Per-token bytes of the MTP head's own KV, billed once per request when MTP is on (the arch that has a head says).
pub fn mtpHeadKvBytesPerToken(config: *const model_mod.ModelConfig) u64 {
    return if (billingOf(config).head_kv_per_token) |f| (f(config) orelse 0) else 0;
}

/// Pure `BillingEnv` variant of `mtpHeadKvBytesPerToken`.
pub fn mtpHeadKvBytesPerTokenEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u64 {
    if (billingOf(config).head_kv_per_token == null) return 0;
    if (billingOf(config).head_kv_bits != null) {
        const n = config.attnCacheLayerCount();
        if (n == 0) return 0;
        return kvBytesPerTokenAtBits(config.kvBytesPerToken() / n, headKvBitsOrDefaultEnv(config, env));
    }
    return mtpHeadKvBytesPerToken(config);
}

pub fn mtpHeadQsaRingBytes(config: *const model_mod.ModelConfig) u64 {
    return if (billingOf(config).head_qsa_ring) |f| (f(config) orelse 0) else 0;
}

/// The fixed rings and catch-up rows of the arch's MTP head, billed once per request.
pub fn mtpHeadRingBytes(config: *const model_mod.ModelConfig) u64 {
    return if (billingOf(config).head_rings) |f| (f(config) orelse 0) else 0;
}

pub fn mtpHeadStateBytesPerToken(config: *const model_mod.ModelConfig) u64 {
    return if (billingOf(config).head_state_per_token) |f| (f(config) orelse 0) else 0;
}

pub fn sessionBytesPerToken(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (billingOf(config).session_bytes) |f| if (f(config, kv_bits)) |bytes| return bytes;
    const head: u64 = if (mtpHeadDefaultOn(config)) mtpHeadKvBytesPerToken(config) +| mtpHeadStateBytesPerToken(config) else 0;
    return kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(config) +| head;
}

/// Pure `BillingEnv` variant of `sessionBytesPerToken`.
pub fn sessionBytesPerTokenEnv(config: *const model_mod.ModelConfig, kv_bits: u64, env: BillingEnv) u64 {
    if (billingOf(config).session_bytes) |f| if (f(config, kv_bits)) |bytes| return bytes;
    const head: u64 = if (mtpHeadDefaultOnEnv(config, env)) mtpHeadKvBytesPerTokenEnv(config, env) +| mtpHeadStateBytesPerToken(config) else 0;
    return kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(config) +| head;
}

/// The served warm's longest prompt at `chunk`-row chunks (`cooler_warm.warmServed`): past a sparse indexer's budget, and
/// past one chunk.
pub fn warmLongestPrompt(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    const past_budget: u64 = if (config.indexer_budget > 0) @as(u64, config.indexer_budget) + 300 else 0;
    return @max(past_budget, chunk + 1);
}

/// What a request may allocate: the ceiling less MLX's allocations. The SSD writers' host bytes are
/// pageable memory outside the wired limit, so the ceiling's margin under it is the only reserve.
pub fn admissionAvailable(total_limit: u64, active_mem: u64) u64 {
    return total_limit -| active_mem;
}

/// FP8 experts compute from bf16 copies of a layer's routed slots: at most
/// every expert, plus the gathered codes when the routed slots of a cache slab are not contiguous.
pub fn fp8ExpertScratchBytes(layout: expert_plan.quant.Layout, geometry: expert_plan.Geometry) u64 {
    if (layout != .fp8_individual) return 0;
    const codes = 3 *| @as(u64, geometry.hidden) *| geometry.intermediate;
    return @as(u64, geometry.experts) *| codes *| (2 + 1);
}

/// The expert fill peak a streamed load and its requests bill. Flash-Next's streamed prefill peaked no higher than
/// its resident one, the union workspace and bounce already inside the budget (engine-expert-streaming.md#budget).
/// Architectures with `fills_slabs_in_place` (DeepSeek, Mistral 5) fill preallocated slabs in place: their fill stages
/// nothing beyond the workspace and bounce the budget holds.
pub fn billedFillPeakBytes(config: *const model_mod.ModelConfig, prefill_peak_bytes: u64) u64 {
    return if (config.longCtxGated() or arch_config.fact(config, "fills_slabs_in_place")) 0 else prefill_peak_bytes;
}

/// What a streamed load holds beside its cache and bounce buffers while it fills. A request bill never carries the
/// workspace: it is allocated at boot and already counted in the active memory a request reads.
pub fn loadStagingBytes(config: *const model_mod.ModelConfig, billed_fill_peak_bytes: u64, workspace_bytes: u64) u64 {
    return billed_fill_peak_bytes +| (if (arch_config.fact(config, "fills_slabs_in_place")) workspace_bytes else 0) +| config.expertPoolBytes();
}

/// The 2-bit lm_head copy a MiMo source trunk keeps, resident or streamed: the heads draft on it
/// and a greedy readout shortlists on it.
pub fn coarseHeadBytes(config: *const model_mod.ModelConfig) u64 {
    return if (billingOf(config).coarse_head) |f| (f(config) orelse 0) else 0;
}

/// The post-load residency bill the eviction gate reserves, in bytes: the
/// weights plus 10% headroom for KV / vision / drafter overhead.
pub fn gateEstimateBytes(bytes_on_disk: ?u64, num_hidden_layers: u32, hidden_size: u32) u64 {
    const base: u64 = if (bytes_on_disk) |b|
        b
    else
        @as(u64, num_hidden_layers) * @as(u64, hidden_size) * 4 * 4;
    return base + base / 10;
}

/// A boot `--model` entry carries no discovery `bytes_on_disk`, so the measured shard sum is
/// the answer before the layers x hidden guess (which read 1966080 for a ~64 GiB pack).
pub fn residentWeightBytes(billed: ?u64, bytes_on_disk: ?u64, measured_disk: u64, num_hidden_layers: u32, hidden_size: u32) u64 {
    if (billed) |b| return b;
    if (bytes_on_disk) |b| return b;
    if (measured_disk > 0) return measured_disk;
    return @as(u64, num_hidden_layers) * @as(u64, hidden_size) * 4 * 4;
}

pub fn expertStreamingGateBytes(resident_bytes: u64, cache_bytes: u64, fill_peak_bytes: u64, bounce_bytes: u64) u64 {
    return resident_bytes +| cache_bytes +| fill_peak_bytes +| bounce_bytes;
}

/// The draft head's coarse lm_head copy: built with MTP on for affine/MXFP, dense BF16, and 4D STQ trellis heads.
/// On a Cooler load each of its three buffers (packed rows, scales, biases) is billed at the pool size class that holds it.
pub fn rerankCoarseBill(split: model_weights.ResidentSplit, config: *const model_mod.ModelConfig, mtp_on: bool, coarse_bits: u32) u64 {
    if (!mtp_on or split.mtp == 0 or coarse_bits == 0) return 0;
    const rows: u64 = config.vocab_size;
    const hidden: u64 = config.hidden_size;
    if (rows == 0 or hidden < 64) return 0;
    return pool_class.poolBytes(rows * hidden * coarse_bits / 8) + 2 * pool_class.poolBytes(rows * (hidden / 64) * 2);
}

/// Coarse draft-rerank `lm_head` resident bill for a streamed load whose arch builds `State.buildDraftRerank`
/// and keeps its MTP head resident (`config.stream_mtp_head`); 0 for every other arch or when MTP is off.
pub fn streamedRerankCoarseBill(split: model_weights.ResidentSplit, config: *const model_mod.ModelConfig) u64 {
    if (!arch_config.hasDraftRerank(config) or !config.stream_mtp_head) return 0;
    return rerankCoarseBill(split, config, true, mtp_depth_bounds.rerankCoarseBits());
}

/// What a load's warmup allocates above its billed weights: the measured peak over the billed bytes at
/// each architecture's worst setting, rounded up (engine-memory-admission.md#load-warmup).
pub fn loadWarmupBytes(config: *const model_mod.ModelConfig, mtp_on: bool) u64 {
    const gib: u64 = 1 << 30;
    if (billingOf(config).load_warmup) |f| if (f(config, mtp_on)) |bytes| return bytes;
    // Flash-Next: reading the MTP head peaks about a GiB above its resident bytes.
    return gib / 8 +| (if (mtp_on) gib * 9 / 8 else 0);
}

/// The reply of the served warm's longest request (`cooler_warm.warmServed`).
pub const WARM_REPLY_TOKENS: u32 = 96;

/// The tokens the served warm's longest request reaches at `chunk`-row chunks: its prompt and its reply.
pub fn warmReach(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    return warmLongestPrompt(config, chunk) +| WARM_REPLY_TOKENS;
}

/// A streamed load holds the cache, the whole-layer fill union and the bounce buffers beside the resident trunk; then its
/// served warm needs `warm_need_bytes` (`warmNeedBytes`) free.
pub fn streamedLoadRequirementBytes(resident_bytes: u64, cache_bytes: u64, fill_peak_bytes: u64, bounce_bytes: u64, warm_need_bytes: u64) u64 {
    return expertStreamingGateBytes(resident_bytes, cache_bytes, fill_peak_bytes, bounce_bytes) +| warm_need_bytes;
}

/// The one safety margin a Sushi Cooler bill carries, added once to its exact bytes: allocator granularity and the
/// small tensors no term names. Fixed, since none of that scales with the context.
pub const BILL_MARGIN_BYTES: u64 = bills_machine.DEFAULT_BILL_MARGIN_BYTES;

/// The margin a request's or a chunk's bill adds: Cooler's one named margin.
pub fn billMargin(_: *const model_mod.ModelConfig) u64 {
    return BILL_MARGIN_BYTES;
}

/// The net the bill adds over its summed terms, in sixteenths (16 = none). Sushi Cooler owns its
/// memory, so its bill is the exact bytes plus `BILL_MARGIN_BYTES`, never a net.
pub fn billUplift16ths(_: *const model_mod.ModelConfig, _: u64) u64 {
    return 16;
}

/// The bf16 copy a source FP8 linear dequantizes into when a forward is wider than its GEMV.
pub fn fp8DequantScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    return if (billingOf(config).fp8_scratch) |f| (f(config, fwd) orelse 0) else 0;
}

/// Bytes per (query, key) the QSA prefill holds for ONE live layer past the
/// indexer budget: the `[S, kv]` bool mask, its additive copy for the sdpa
/// arm, and the f32 indexer scores over kv/4 blocks (4 bytes/block = 1/key).
const QSA_MASK_BYTES_PER_KEY: u64 = 4;

/// qwen4_exp sparse attention materializes a `[S, kv]` mask per layer that
/// no envelope term models: 4096 x 25k keys = 410 MB, and a tight box met it
/// as a Metal OOM at 25k+. Zero for every arch without an indexer. The sizer
/// bills it at kv = chunk (no prompt yet); the admission guard at the real
/// prompt length.
pub fn qsaMaskBytes(config: *const model_mod.ModelConfig, fwd: u64, kv: u64) u64 {
    if (config.indexer_budget == 0) return 0;
    // Prefill widths gather by block index (row-chunked score sheet, no
    // [S, kv] mask); decode/verify widths still build the dense mask.
    if (billingOf(config).gathered_mask_bytes) |f| if (f(config, fwd, kv)) |bytes| return bytes;
    return QSA_MASK_BYTES_PER_KEY * fwd * kv;
}

fn rateGroupedRoutedI8(config: *const model_mod.ModelConfig, rows: u64) bool {
    if (!sushi_trellis.kernels.int8MoeActive()) return false;
    const h: u64 = config.hidden_size;
    const i: u64 = config.moe_intermediate_size;
    if (@rem(h, 128) != 0 or @rem(i, 128) != 0) return false;
    const rows_c: c_int = std.math.cast(c_int, rows) orelse std.math.maxInt(c_int);
    const topk_c: c_int = std.math.cast(c_int, config.num_experts_per_tok) orelse std.math.maxInt(c_int);
    return sushi_trellis.policy.routedInt8PrefillOn(
        sushi_trellis.device.current().class,
        config.expert_tile_order == .pair_major,
        rows_c,
        config.num_experts,
        topk_c,
        sushi_trellis.kernels.int8MoeOverride(),
    );
}

/// Widest lossless F16/bf16 prefill width (`floor - 1`) strictly below `rows` when `rows` crosses
/// `Class.s` pack-order's `32 * E` routed INT8 gate (`0` when unused). Because F16 uses more transient
/// bytes per row than INT8, a multi-chunk tail or `seq - 1` forward below the gate can peak higher than `rows`.
pub fn routedInt8GateBelow(config: *const model_mod.ModelConfig, rows: u64) u64 {
    if (config.expert_layout != .trellis_k4 or !sushi_trellis.kernels.int8MoeActive()) return 0;
    const h: u64 = config.hidden_size;
    const i: u64 = config.moe_intermediate_size;
    if (@rem(h, 128) != 0 or @rem(i, 128) != 0) return 0;
    const rows_u: usize = @intCast(@min(rows, std.math.maxInt(usize)));
    const topk_c: c_int = std.math.cast(c_int, config.num_experts_per_tok) orelse return 0;
    return sushi_trellis.policy.routedInt8GateWarmRowsFor(
        rows_u,
        config.num_experts,
        topk_c,
        sushi_trellis.device.current().class,
        config.expert_tile_order == .pair_major,
        sushi_trellis.kernels.int8MoeOverride(),
    )[0];
}

/// Bytes per prefill row an EXL3 MoE layer holds at its down projection (`rate_groups.moePrefill`), f16 over every
/// sorted row: the gate and up inputs, the gate, up and SwiGLU planes, and the down plane, each as tall as every
/// sorted row. MLX, or a streamed bank, holds a down plane per pool and their combine where there is more than one;
/// a streamed bank serves a group as two pools. `rows` is the actual prefill forward width: the routed INT8 gate
/// depends on occupancy (`nslots >= 32 * E`), tile order, hardware class, and the explicit override.
pub fn rateGroupedPrefillBytesPerRow(config: *const model_mod.ModelConfig, rows: u64) u64 {
    if (config.expert_layout != .trellis_k4) return 0;
    const groups: u64 = config.expert_rate_groups;
    const pools: u64 = if (config.expert_streaming) @min(2 * groups, sushi_trellis.group_layout.max_groups) else groups;
    // On the engine a resident bank's groups write one plane (`rate_groups.groupedGemm`); a streamed bank's are planes.
    const one_plane = !config.expert_streaming;
    const down: u64 = if (one_plane or pools == 1) 1 else pools + 1;
    const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
    const h: u64 = config.hidden_size;
    const i: u64 = config.moe_intermediate_size;
    if (rateGroupedRoutedI8(config, rows)) {
        return top_k * (2 * (h + h / 32) + down * h * 2 + 2 * i * 2 + (i + i / 32));
    }
    return top_k * 2 * (h * (2 + down) + 3 * i);
}

pub fn prefillFfnWidth(config: *const model_mod.ModelConfig) u64 {
    const per_tok: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
    const moe_w: u64 = @as(u64, config.moe_intermediate_size) * per_tok +
        config.shared_expert_intermediate_size;
    const dense_w: u64 = if (config.intermediate_size_declared) config.intermediate_size else 0;
    const w = @max(dense_w, moe_w);
    return if (w > 0) w else config.intermediate_size;
}

/// Whether `affine_int8_nax` is enabled and supported on the active hardware.
pub fn affineInt8NaxAvailable() bool {
    return @import("../affine_int8_nax.zig").enabled() and @import("../nax_gate.zig").verifyQmmNaxAvailable();
}

/// Widest input dimension of any dense affine projection that may enter `affine_int8_nax`.
pub fn maxDenseAffineInDim(config: *const model_mod.ModelConfig) u64 {
    if (config.affine_prefill.scanned) return config.affine_prefill.max_int8_dense_in;
    const hidden: u64 = config.hidden_size;
    const hc_dim: u64 = if (config.hc_count > 1) @as(u64, config.hc_count) *| hidden else 0;
    const gdn_out_dim: u64 = @as(u64, config.linear_num_value_heads) *| @as(u64, config.linear_value_head_dim);
    const heads: u64 = config.num_attention_heads;
    const attn_o_dim: u64 = heads *| @as(u64, config.head_dim);
    const attn_v_dim: u64 = heads *| @as(u64, config.v_head_dim);
    const attn_gv_dim: u64 = heads *| @as(u64, config.global_v_head_dim);
    return @max(
        @max(hidden, prefillFfnWidth(config)),
        @max(@max(hc_dim, gdn_out_dim), @max(attn_o_dim, @max(attn_v_dim, attn_gv_dim))),
    );
}

/// Whether `affine_int8_nax` handles every affine projection of this model on the active machine,
/// unpacking weights in threadgroup SRAM with zero decoded BF16 weight matrix.
pub fn affineInt8NaxCoversConfig(config: *const model_mod.ModelConfig) bool {
    const affine_int8 = @import("../affine_int8_nax.zig");
    if (!affineInt8NaxAvailable() or config.affine_prefill.has_dq_fallback) return false;
    if (config.affine_prefill.scanned) return config.affine_prefill.has_int8_dense;
    return config.quant_mode == .affine and affine_int8.covers(config.quant_bits, config.quant_group_size);
}

/// Quantized activation scratch (`xq` + `xs`, plus grouped MoE `offsets`) held by
/// `affine_int8_nax` on NAX-eligible prefill forwards (`fwd >= MIN_M`).
pub fn affineInt8ScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    const affine_int8 = @import("../affine_int8_nax.zig");
    if (!affineInt8NaxAvailable()) return 0;

    var dense_possible = false;
    var moe_possible = false;
    var dense_in: u64 = 0;
    var moe_in: u64 = 0;

    if (config.affine_prefill.scanned) {
        dense_possible = config.affine_prefill.has_int8_dense;
        moe_possible = config.affine_prefill.has_int8_moe;
        dense_in = config.affine_prefill.max_int8_dense_in;
        moe_in = config.affine_prefill.max_int8_moe_in;
    } else {
        const base_int8 = (config.quant_mode == .affine and affine_int8.covers(config.quant_bits, config.quant_group_size)) or config.affine_prefill.has_int8_dense;
        dense_possible = base_int8;
        moe_possible = base_int8 and config.isMoe() and !config.expert_streaming and config.expert_layout != .trellis_k4;
        if (dense_possible) dense_in = maxDenseAffineInDim(config);
        if (moe_possible) moe_in = @max(@max(@as(u64, config.hidden_size), @as(u64, config.expert_hidden)), @as(u64, config.moe_intermediate_size));
    }

    const dense_gs: u32 = if (config.affine_prefill.scanned)
        (if (config.affine_prefill.min_int8_dense_gs != 0) config.affine_prefill.min_int8_dense_gs else 64)
    else if (config.quant_mode == .affine and config.quant_group_size == 128 and !config.affine_prefill.has_int8_gs64)
        128
    else
        64;
    const moe_gs: u32 = if (config.affine_prefill.scanned)
        (if (config.affine_prefill.min_int8_moe_gs != 0) config.affine_prefill.min_int8_moe_gs else 64)
    else if (config.quant_mode == .affine and config.quant_group_size == 128 and !config.affine_prefill.has_int8_gs64)
        128
    else
        64;

    var bytes: u64 = 0;
    if (dense_possible and fwd >= affine_int8.MIN_M and dense_in >= dense_gs) {
        bytes +|= affine_int8.scratchBytesForGroup(fwd, dense_in, dense_gs);
    }
    if (moe_possible and config.num_experts > 0 and moe_in >= moe_gs) {
        const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
        const sorted_rows = fwd *| top_k;
        if (sorted_rows >= 64 and sorted_rows / @as(u64, config.num_experts) >= affine_int8.GATHER_MIN_AVG_ROWS) {
            bytes +|= affine_int8.groupedScratchBytesForGroup(sorted_rows, moe_in, config.num_experts, moe_gs);
        }
    }
    return bytes;
}

/// What a warm turn already holds. A RAM hot-cache restore hands the slot the entry's KV
/// buffers without allocating another copy, so `available` is already net of them and
/// billing them again refused a 786k warm turn whose own entry was resident. KV only: the
/// QSA history is privatised on restore. Credited only while the prefix fits the destination
/// capacity (a grow allocates a fresh buffer beside the protected entry).
pub const WarmPrefix = ledger_mod.WarmPrefix;

/// Whether a request's bill holds the MTP head's cache: it runs MTP, or MTP is forced.
pub fn headBilled(config: *const model_mod.ModelConfig, warm: WarmPrefix) bool {
    return warm.mtp_on or forceMtpFor(config);
}

/// Rows a speculative round writes past the reply's last row: the drafts of its widest verify.
/// The trunk's cache, its history and the head's grow to them.
pub fn speculativeRowsPastEnd(config: *const model_mod.ModelConfig, warm: WarmPrefix) u64 {
    if (headBilled(config, warm)) return mtp_depth_bounds.MAX_DEPTH;
    return 0;
}

/// The checkpoint state a thinking request holds past its prefill's, for the arch that takes one.
pub fn thoughtPointBytes(config: *const model_mod.ModelConfig, warm: WarmPrefix) u64 {
    return if (billingOf(config).thought_point) |f| (f(config, warm) orelse 0) else 0;
}

/// The most checkpoint states a request holds at once when its arch runs an SSD tier; null = every one stays in RAM.
pub fn ssmResidentCap(config: *const model_mod.ModelConfig) ?u64 {
    return if (billingOf(config).resident_checkpoint_cap) |f| f(config) else null;
}

/// Each cache buffer is held at its pool size class: at least a 16 KiB page for small buffers
/// (`pool_class.poolBytes`) and at most a sixteenth over its bytes for multi-buffer sums or large buffers.
pub fn pooledCacheBytes(_: *const model_mod.ModelConfig, bytes: u64) u64 {
    const class_bytes: u64 = if (std.math.cast(usize, bytes)) |n|
        pool_class.poolBytes(n)
    else
        bytes;
    return @max(bytes +| bytes / 16, class_bytes);
}

/// Tokens of cache capacity a request reserves at admission (prompt + generation + one chunk
/// of slack); `KVCache.reserve_tokens` allocates it on the first grow so the prefill never
/// runs a second grow. The guard and the allocator are the same number by construction.
pub fn reservedCacheTokens(seq: u64, max_tokens: u64, chunk: u64, ctx: u64) u64 {
    return trunk.KVCache.reservedTokens(seq, max_tokens, chunk, ctx);
}

/// What the request asks of its cache's growth: its reservation and its last row. On Sushi Cooler the reservation is the
/// last row (`prefill_plan.reservedPrefillTokens`), whatever the prompt.
pub fn requestHold(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, _: u64, ctx: u64, past_end: u64) trunk.Hold {
    const reserves = config.reservesKvCapacity();
    // An empty request still runs a one-row forward, and every hold names an end (`trunk.Hold`).
    const end = @max(trunk.KVCache.requestEnd(seq, max_tokens, ctx, past_end), seq, 1);
    return .{
        .reserve = if (reserves) end else 0,
        .end = end,
    };
}

/// The bytes one row takes in each buffer of attention layer `li`'s cache, at `kv_bits`: K and V (codes), then the
/// metadata planes (FP16 scales for GS16, BF16 scales and biases for GS64) (`kvBytesPerTokenAtBits`).
pub fn layerBufferRowBytes(config: *const model_mod.ModelConfig, li: u32, kv_bits: u64) [4]u64 {
    const k: u64 = @as(u64, config.layerKVHeads(li)) * config.layerHeadDim(li) * 2;
    const v: u64 = @as(u64, config.layerKVHeads(li)) * config.layerVHeadDim(li) * 2;
    if (kv_bits == 8) return .{ k / 2, v / 2, k / 16, v / 16 };
    return if (kv_bits >= 16) .{ k, v, 0, 0 } else .{ k * kv_bits / 16, v * kv_bits / 16, k / 64, v / 64 };
}

/// Tokens of capacity a request's cache holds by its last row (`KVCache.heldRows` at the request's end, the bound every
/// grow lands under from any start, restored or cold): its reservation (a long prompt's prompt, reply and a chunk; a
/// shorter one of several chunks its own length, `prefill_plan.reservedPrefillTokens`), else the prompt, its reply and
/// the `past_end` rows a speculative round writes past the reply's last (`speculativeRowsPastEnd`). Null `paged_bits`:
/// the QSA history, which grows on the policy alone in pooled rows. What the bill and the commit count.
pub fn cacheCapacityTokens(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, chunk: u64, ctx: u64, past_end: u64, paged_bits: ?u64) u64 {
    return cacheCapacityTokensForHold(config, requestHold(config, seq, max_tokens, chunk, ctx, past_end), paged_bits);
}

pub fn cacheCapacityTokensForHold(config: *const model_mod.ModelConfig, hold: trunk.Hold, paged_bits: ?u64) u64 {
    const KV = trunk.KVCache;
    // The QSA history grows in pooled rows of `indexer_compress_ratio` tokens (`qsaKeyAppendPlan`).
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    _ = paged_bits orelse return KV.heldRows(0, (hold.end +| ratio - 1) / ratio, hold.per(ratio), &.{}) *| ratio;
    return KV.heldRows(0, hold.end, hold, &.{});
}

/// A buffer of `row` bytes a row that must still grow after the prompt's prefill rebuilds, at its last regrow, a buffer of its
/// final capacity from its old rows and a zero tail; none where the prompt's capacity holds the request's last row. `grid`:
/// the page grid its rows land on (none: any rows).
pub fn lastRegrowBytes(config: *const model_mod.ModelConfig, start: u64, seq: u64, hold: trunk.Hold, grid: []const u64, row: u64) u64 {
    const KV = trunk.KVCache;
    if (KV.heldRows(start, seq, hold, grid) >= hold.end) return 0;
    return pooledCacheBytes(config, KV.heldRows(0, hold.end, hold, grid) *| row);
}

/// What a decode step that passes the cap of a ringed arch's sliding layers holds beside their live rings: every layer's ring
/// grows past its cap by the cache's rule, then compacts into a fresh ring of its cap that the kept rows are copied into, in
/// the one graph of the forward, so the old ring, the grown buffer, the fresh ring, the kept rows and the row the step appends
/// are alive at once, less the live ring they settle to. The most MLX can hold: it frees a layer's old rings as its command buffers complete. Each
/// step passes the cap again, so a ringed arch bills it at every prompt; zero for an arch that rings nothing.
pub fn ringCompactionBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    const rows = config.swaRingTokens();
    if (rows == 0) return 0;
    const KV = trunk.KVCache;
    // The old ring, the grown buffer (the row the step appends is in it), the fresh ring and the kept rows, and the appended row's own rows.
    const alive = rows +| KV.nextCapacityPolicy(@intCast(rows), @intCast(rows + 1)) +| KV.ringKeep(config.sliding_window) +| 1;
    return kvBytesPerTokenAtBits(config.swaRingBytes(), kv_bits) / rows *| alive;
}

/// What a decode step's regrow holds past the grown cache the request's storage prices at its last row (`cacheStorageAt`),
/// given the request's effective context `ctx`.
pub fn decodeRegrowBytesAt(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, ctx: u64, warm: WarmPrefix) u64 {
    if (!config.reservesKvCapacity()) return 0;
    const hold = requestHold(config, seq, max_tokens, chunk, ctx, speculativeRowsPastEnd(config, warm));
    const head = headBilled(config, warm);
    const head_bits = if (head) headKvBitsOrDefault(config) else 0;
    return decodeRegrowBytesForHold(config, seq, kv_bits, warm, hold, head, head_bits);
}

pub fn decodeRegrowBytesForHold(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, _: u64) u64 {
    return decodeRegrowBytesForHoldWithHead(config, seq, kv_bits, warm, hold, if (head) mtpHeadKvBytesPerToken(config) else 0);
}

pub fn decodeRegrowBytesForHoldEnv(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, env: BillingEnv) u64 {
    return decodeRegrowBytesForHoldWithHead(config, seq, kv_bits, warm, hold, if (head) mtpHeadKvBytesPerTokenEnv(config, env) else 0);
}

fn decodeRegrowBytesForHoldWithHead(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head_row_init: u64) u64 {
    if (!config.reservesKvCapacity()) return 0;
    const start = if (warm.matched_tokens > 0) warm.capacity_tokens else 0;
    var most: u64 = ringCompactionBytes(config, kv_bits);
    if (hold.end > 0 and trunk.KVCache.heldRows(start, seq, hold, &.{}) >= hold.end) return most;
    var head_row: u64 = head_row_init;
    var last: ?[4]u64 = null;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (!config.isKvPerTokenLayer(li)) continue;
        const parts = layerBufferRowBytes(config, li, kv_bits);
        if (head_row > 0) {
            most = @max(most, lastRegrowBytes(config, start, seq, hold, &.{}, head_row));
            head_row = 0;
        }
        if (last) |p| if (std.mem.eql(u64, &p, &parts)) continue;
        last = parts;
        most = @max(most, lastRegrowBytes(config, start, seq, hold, &.{}, std.mem.max(u64, &parts)));
    }
    return most;
}

/// The pooled QSA banks a commit copies into its checkpoint for a history of `keep_rows` rows (the blocks
/// `ssm_cache.truncatePooled` keeps), a bank per layer, each at the pool's size class. Zero where the arch keeps no such history.
pub fn commitQsaCopyBytes(config: *const model_mod.ModelConfig, keep_rows: u64) u64 {
    return commitQsaCopyBytesFor(config, keep_rows, false);
}

pub fn commitQsaCopyBytesFor(config: *const model_mod.ModelConfig, keep_rows: u64, with_head: bool) u64 {
    const trunk_banks: u64 = if (config.qsaHistoryBytesPerToken() > 0) config.attnCacheLayerCount() else 0;
    const head_banks: u64 = if (with_head and config.indexer_head_dim > 0) 1 else 0;
    const banks: u64 = @max(trunk_banks, head_banks);
    if (banks == 0) return 0;
    // `keptPooledBlocks` in u64: the max-context search asks rows past a c_int.
    const blocks: u64 = keep_rows / @max(config.indexer_compress_ratio, 1);
    return banks *| pooledCacheBytes(config, blocks *| config.qsaPooledRowBytes());
}

/// What a Sushi Cooler request's commit holds past the state it has, at its dearest copy, given effective context `ctx`.
pub fn commitTrimBytesAt(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, ctx: u64, warm: WarmPrefix) u64 {
    if (!config.reservesKvCapacity()) return 0;
    const hold = requestHold(config, seq, max_tokens, chunk, ctx, speculativeRowsPastEnd(config, warm));
    const head = headBilled(config, warm);
    const head_bits = if (head) headKvBitsOrDefault(config) else 0;
    return commitTrimBytesForHold(config, kv_bits, hold, head, head_bits);
}

pub fn commitTrimBytesForHold(config: *const model_mod.ModelConfig, kv_bits: u64, hold: trunk.Hold, head_init: bool, head_bits: u64) u64 {
    if (!config.reservesKvCapacity()) return 0;
    const rows = trunk.KVCache.heldRows(0, hold.end, hold, &.{}) -| 1;
    var head = head_init;
    var widest: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (!config.isKvPerTokenLayer(li)) continue;
        widest = @max(widest, std.mem.max(u64, &layerBufferRowBytes(config, li, kv_bits)));
        if (head) {
            widest = @max(widest, std.mem.max(u64, &layerBufferRowBytes(config, li, head_bits)));
            head = false;
        }
    }
    const qsa_head = head_init and mtpHeadQsaRingBytes(config) > 0;
    return @max(pooledCacheBytes(config, rows *| widest), commitQsaCopyBytesFor(config, hold.end, qsa_head));
}

/// The per-token storage of a request's cache at the rows it holds by its last (`cacheCapacityTokens`), each buffer at
/// the pool's size class: what the bill prices and what admission commits (`cacheCommitBytesAt`) are these terms.
pub const CacheStorage = struct {
    rows: u64,
    kv: u64,
    /// The out-of-cache history (`statePerTokenBilled`) and, where the head is billed, the head's.
    state: u64,
    head_kv: u64,
    /// What a decode regrow of the KV holds past the cache at its last row (`decodeRegrowBytesAt`).
    regrow: u64,
};

pub fn cacheStorageAt(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, ctx: u64, warm: WarmPrefix) CacheStorage {
    const past = speculativeRowsPastEnd(config, warm);
    const hold = requestHold(config, seq, max_tokens, chunk, ctx, past);
    const head = headBilled(config, warm);
    const head_bits = if (head) headKvBitsOrDefault(config) else 0;
    const kv_per_tok = kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    return cacheStorageForHold(config, seq, kv_bits, warm, hold, head, head_bits, kv_per_tok);
}

pub fn cacheStorageForHold(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, head_bits: u64, kv_per_tok: u64) CacheStorage {
    return cacheStorageForHoldWithHead(config, seq, kv_bits, warm, hold, head, head_bits, kv_per_tok, if (head) mtpHeadKvBytesPerToken(config) else 0);
}

pub fn cacheStorageForHoldEnv(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, head_bits: u64, kv_per_tok: u64, env: BillingEnv) CacheStorage {
    return cacheStorageForHoldWithHead(config, seq, kv_bits, warm, hold, head, head_bits, kv_per_tok, if (head) mtpHeadKvBytesPerTokenEnv(config, env) else 0);
}

fn cacheStorageForHoldWithHead(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, head_bits: u64, kv_per_tok: u64, head_kv_per_tok: u64) CacheStorage {
    // Each buffer grows on its own steps: the KV and the head's on MLX's page grid at their bits, the history on the policy.
    const rows = @max(cacheCapacityTokensForHold(config, hold, kv_bits), seq);
    const head_state: u64 = if (head) mtpHeadStateBytesPerToken(config) else 0;
    const state_per_tok = statePerTokenBilled(config) +| head_state;
    const state_rows = if (state_per_tok > 0) @max(cacheCapacityTokensForHold(config, hold, null), seq) else 0;
    const head_rows = if (head_kv_per_tok > 0)
        (if (head_bits == kv_bits) rows else @max(cacheCapacityTokensForHold(config, hold, head_bits), seq))
    else
        0;
    return .{
        .rows = rows,
        .kv = pooledCacheBytes(config, rows *| kv_per_tok),
        .state = if (state_per_tok > 0) pooledCacheBytes(config, state_rows *| state_per_tok) else 0,
        .head_kv = if (head_kv_per_tok > 0) pooledCacheBytes(config, head_rows *| head_kv_per_tok) else 0,
        .regrow = decodeRegrowBytesForHoldWithHead(config, seq, kv_bits, warm, hold, head_kv_per_tok),
    };
}

/// What a request commits at admission where its arch's bill opts in (`commitsCache`), given effective context `ctx`:
/// its cache's storage as its bill prices it (`cacheStorageAt`), the MTP head's where the request runs it.
pub fn cacheCommitBytesAt(config: *const model_mod.ModelConfig, prompt_len: u64, max_tokens: u64, kv_bits: u64, chunk: u64, ctx: u64, mtp_on: bool) u64 {
    const st = cacheStorageAt(config, prompt_len, max_tokens, kv_bits, chunk, ctx, .{ .mtp_on = mtp_on });
    return st.kv +| st.state +| st.head_kv;
}

/// The rows each cache buffer is regrown to when a chunk of `width` rows at `kv_len` passes what the cache holds (`room`):
/// the allocators' own growth rule (`KVCache.heldRows`), the KV's in tokens and the history's in rows of
/// `indexer_compress_ratio` tokens, as tokens. 0 where the buffer has the rows already, or where the request's commit holds them.
const ChunkGrowth = struct { kv_rows: u64, state_rows: u64 };

fn chunkGrowth(config: *const model_mod.ModelConfig, width: u64, kv_len: u64, room: trunk.Room) ChunkGrowth {
    const KV = trunk.KVCache;
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    const end = kv_len +| width;
    const kv_cap = kv_len +| room.kv_free;
    const state_cap = (kv_len +| ratio - 1) / ratio +| room.state_free;
    const state_need = (end +| ratio - 1) / ratio;
    const state_hold = room.hold.per(ratio);
    // A reserved request's admission commit (`cacheCommitBytesAt`) already holds the rows its reservation grows the cache
    // to: only a regrow past them is the chunk's.
    const kv_commit: u64 = if (room.hold.reserve > 0) KV.heldRows(0, room.hold.reserve, room.hold, &.{}) else 0;
    const state_commit: u64 = if (room.hold.reserve > 0) KV.heldRows(0, state_hold.reserve, state_hold, &.{}) else 0;
    const kv_rows = if (end <= kv_cap) 0 else KV.heldRows(kv_cap, end, room.hold, &.{});
    const state_rows = if (state_need <= state_cap) 0 else KV.heldRows(state_cap, state_need, state_hold, &.{});
    return .{
        .kv_rows = if (kv_rows <= kv_commit) 0 else kv_rows,
        .state_rows = if (state_rows <= state_commit) 0 else state_rows *| ratio,
    };
}

/// What a chunk's rows add to the cache. On a Cooler load a buffer that outgrows its capacity is replaced by one of the
/// rows the allocators' growth rule makes of it from the capacity it holds now (`room`), held at its pool size class
/// (`pooledCacheBytes`) beside the old one, which the pool's in-use reading already counts: the whole new buffer is
/// what the chunk takes. A cache with the rows to spare grows nothing.
pub fn chunkGrowthBytes(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: trunk.Room) u64 {
    // An arch whose rows are not the KV cache's grows them by its own rule, from the capacity it holds.
    if (billingOf(config).chunk_growth_bytes) |f| if (f(config, kv_bits, width, kv_len, room)) |bytes| return bytes;
    const kv_tok = kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    const state_tok = statePerTokenBilled(config);
    const grown = chunkGrowth(config, width, kv_len, room);
    return pooledCacheBytes(config, grown.kv_rows *| kv_tok) +| pooledCacheBytes(config, grown.state_rows *| state_tok);
}

/// The room a cache gives the chunk after the one `chunkGrowth` priced, which grew it to those rows: a cold cache's, which the
/// policy alone grows (a reservation's rows are its commit's, which this does not walk).
pub fn roomAfter(config: *const model_mod.ModelConfig, width: u64, kv_len: u64, room: trunk.Room) trunk.Room {
    if (billingOf(config).room_after) |f| if (f(config, width, kv_len, room)) |after| return after;
    const ratio: u64 = @max(config.indexer_compress_ratio, 1);
    const grown = chunkGrowth(config, width, kv_len, room);
    const end = kv_len +| width;
    const kv_cap = if (grown.kv_rows > 0) grown.kv_rows else kv_len +| room.kv_free;
    const state_cap = if (grown.state_rows > 0) grown.state_rows / ratio else (kv_len +| ratio - 1) / ratio +| room.state_free;
    return .{ .kv_free = kv_cap -| end, .state_free = state_cap -| (end +| ratio - 1) / ratio, .hold = room.hold };
}

/// The decoder pools a prefill may still release for its working set (`ModelConfig.expert_borrow_bytes`); 0 where the arch lends none.
pub fn borrowableBytes(config: *const model_mod.ModelConfig) u64 {
    return @atomicLoad(u64, &config.expert_borrow_bytes, .monotonic);
}

/// What this model's next prefill takes its working set from: the pools it may still release and those already lent out
/// of it, whose lessee it becomes (`leaseHolderHeadroomNow` counts them free). A request bill and a chunk's width cost
/// net this out, and the live reading they are compared with holds the lent pools off (`promisedActive`): each pool is
/// moved once.
pub fn lendableBytes(config: *const model_mod.ModelConfig) u64 {
    return borrowableBytes(config) +| @atomicLoad(u64, &config.expert_lent_bytes, .monotonic);
}

/// What an arch keeps parked beside its active bytes that no forward of it may take (DeepSeek's decode pool and the
/// engine's free buffers); 0 elsewhere.
fn parkedBytes(config: *const model_mod.ModelConfig, engine_free: u64) u64 {
    return if (billingOf(config).parked_bytes) |f| (f(config, engine_free) orelse 0) else 0;
}

/// One reading of the memory a forward, an encode or a pool's read-back may take now. `live` is the ceiling less the
/// bytes in use, staged and parked; `reusable` the engine's free buffers `live` counted out as parked, which a forward
/// or an encode under its own cap on the engine reuses before it asks for more (`reusableUnderCap`).
pub const Headroom = struct {
    live: u64,
    reusable: u64 = 0,

    /// What a forward or an encode of `need` bytes may take.
    pub fn forNeed(self: Headroom, need: u64) u64 {
        return self.live +| @min(self.reusable, need);
    }

    /// The bound a need is compared against: a need fits exactly when it is at most this (`forNeed`'s fixed point).
    pub fn bound(self: Headroom) u64 {
        return self.live +| self.reusable;
    }
};

/// The ceiling less what is in use and staged, before an arch's parked bytes (`liveHeadroomFrom`).
pub fn prefillHeadroomFrom(ceiling: u64, active: u64, staged_host: u64) u64 {
    return ceiling -| active -| staged_host;
}

/// PURE half of `prefillHeadroomNow`.
pub fn liveHeadroomFrom(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, staged_host: u64, engine_free: u64) u64 {
    return prefillHeadroomFrom(ceiling, active, staged_host) -| parkedBytes(config, engine_free);
}

/// PURE: the one `Headroom` every live check reads, over the readings.
pub fn headroomFrom(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, staged_host: u64, engine_free: u64) Headroom {
    return .{
        .live = liveHeadroomFrom(config, ceiling, active, staged_host, engine_free),
        .reusable = if (billingOf(config).reusable_under_cap) |f| (f(config, engine_free) orelse 0) else 0,
    };
}

/// Effective GPU memory ceiling for `config`, capping off-ledger models (`static_ledger == null`)
/// loaded under `--memory-budget-gb` / `memory_budget_gb` at `other_models_promised +| M` so a
/// single model's per-model budget never collapses to zero headroom beside co-resident siblings.
/// Static-ledger models enforce their budget per-model via `static_bill.open` / `Ledger.budget`,
/// so their process-wide `machine_ceiling` is returned untouched.
pub fn effectiveCeilingForConfigWithOthers(config: *const model_mod.ModelConfig, machine_ceiling: u64, other_models_promised: u64) u64 {
    if (config.static_ledger != null or config.expert_memory_budget_tenths == 0) return machine_ceiling;
    const budget_bytes = (@as(u64, config.expert_memory_budget_tenths) * (1 << 30)) / 10;
    return @min(machine_ceiling, other_models_promised +| budget_bytes);
}

/// Lock-free promised GPU bytes held by models other than `config`: all live static-ledger
/// budgets (`ledger.heldBudgetBeside`) plus ready off-ledger resident bytes in `global_registry`
/// minus `config`'s own tracked off-ledger residency.
pub fn otherModelsPromised(config: *const model_mod.ModelConfig) u64 {
    const ledger_others = ledger_mod.heldBudgetBeside(config.static_ledger);
    const total = launch_state.offLedgerResidentBytes();
    const own = @atomicLoad(u64, &config.off_ledger_resident_bytes, .acquire);
    const off_ledger_others: u64 = total -| own;
    return ledger_others +| off_ledger_others;
}

/// Effective GPU memory ceiling capped by `--memory-budget-gb` / `memory_budget_gb` for off-ledger
/// models while preserving co-resident sibling headroom (`otherModelsPromised`).
pub fn effectiveCeilingForConfig(config: *const model_mod.ModelConfig, machine_ceiling: u64) u64 {
    if (config.static_ledger != null or config.expert_memory_budget_tenths == 0) return machine_ceiling;
    return effectiveCeilingForConfigWithOthers(config, machine_ceiling, otherModelsPromised(config));
}

/// The ceiling `config`'s live checks and its forwards' pool cap both read. Off the ledger the working set also gives up
/// what other processes hold of it (`Ceiling.unheld`), so a chunk's width is priced against the room its cap leaves.
pub fn liveCeiling(config: *const model_mod.ModelConfig, active: u64) u64 {
    const machine_ceiling = bills_machine.currentGpuMemoryCeiling(active);
    if (billingOf(config).ledger_terms != null) return effectiveCeilingForConfig(config, machine_ceiling);
    const c = bills_machine.ceilingNow();
    return effectiveCeilingForConfig(config, @min(machine_ceiling, c.planning() -| c.unheld()));
}

/// `headroomFrom` over the live readings, the lent decoder pools held off (`promisedActive`).
pub const transferBytes = bills_machine.transferBytes;

pub fn headroomNow(config: *const model_mod.ModelConfig, staged_host: u64) Headroom {
    const active_mem: usize = gpu_mem.activeBytes();
    return headroomFrom(config, liveCeiling(config, active_mem), bills_machine.promisedActive(active_mem, config), staged_host +| transferBytes().load(.acquire), gpu_mem.engineFree());
}

/// Live headroom respecting every resident static ledger's unseen reservation (including `config`'s own, via
/// `reader = null`), for global reservations outside `config`'s ledger such as cache-transfer staging.
/// Uses the global machine ceiling (never capped by a single model's `expert_memory_budget_tenths`).
pub fn transferHeadroomNow(config: *const model_mod.ModelConfig, staged_host: u64) Headroom {
    const active_mem: usize = gpu_mem.activeBytes();
    return headroomFrom(config, bills_machine.currentGpuMemoryCeiling(active_mem), bills_machine.promisedActive(active_mem, null), staged_host +| transferBytes().load(.acquire), gpu_mem.engineFree());
}

/// The one reading that counts lent decoder pools free: their lessee's (DeepSeek's borrow, for its prefill's releases
/// and its read-back), and only its OWN (`ModelConfig.expert_lent_bytes`), whose own forwards take them back. Another
/// model's stay in use, as for every promise.
pub fn leaseHolderHeadroomNow(config: *const model_mod.ModelConfig) Headroom {
    const active_mem: usize = gpu_mem.activeBytes();
    const own = @atomicLoad(u64, &config.expert_lent_bytes, .monotonic);
    return headroomFrom(config, liveCeiling(config, active_mem), bills_machine.promisedActive(active_mem, config) -| own, transferBytes().load(.acquire), gpu_mem.engineFree());
}

/// What admission compares a request's bill against: the live headroom, plus the parked bytes the bill holds itself
/// (an arch's `billedParkedBytes`: DeepSeek's decode pool on MLX, none on Cooler) and the engine's free buffers its
/// forwards reuse under their caps (`Headroom.bound`), so admission and every live check read one number.
pub fn admissionAvailableFor(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, engine_free: u64) u64 {
    const billed = if (billingOf(config).billed_parked_bytes) |f| (f(config) orelse 0) else 0;
    const reusable = if (billingOf(config).reusable_under_cap) |f| (f(config, engine_free) orelse 0) else 0;
    return admissionAvailable(ceiling, active) -| transferBytes().load(.acquire) -| (parkedBytes(config, engine_free) -| billed -| reusable);
}

/// What a context is priced against at a reading (`memoryContextAtChunk`, an arch's `requestBillContextUpper`): admission's
/// own available with no engine buffer free, the least it reads at that ceiling, less the cache's share.
pub fn contextBudget(config: *const model_mod.ModelConfig, ceiling: u64, active: u64) u64 {
    return admissionAvailableFor(config, ceiling, active, 0) -| ctxCacheShare(ceiling, active, ctxSizingCacheReserve(config));
}

/// Pure `BillingEnv` variant of `contextBudget`.
pub fn contextBudgetEnv(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, env: BillingEnv) u64 {
    return admissionAvailableFor(config, ceiling, active, 0) -| ctxCacheShare(ceiling, active, ctxSizingCacheReserveEnv(config, env));
}

// ── Prefill / Forward Transient Scratch, Envelope, and Warm Peak Policy ──

/// The chunk-independent floor every prefill pays: runtime scratch, KV capacity growth
/// coexistence, and graph live-set intercept.
pub const PREFILL_RUNTIME_FLOOR_BYTES: u64 = 512 * 1024 * 1024;

/// How many MoE layers' gather-sort expansions coexist between eval points.
pub const MOE_PREFILL_COEXIST: u64 = trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT;

/// The most keys a decode tick rebuilds dense, below the packed decode arms' floor.
pub const DECODE_REBUILD_KEYS_MAX: u64 = 4095;

/// How much of the post-weights serving budget a one-off prefill transient may claim before the
/// chunk steps down.
pub const PREFILL_RESERVE_BUDGET_SHARE: u64 = 4;

/// Headroom a rung must clear beyond its own bill when the long-context gate is what widened it.
pub const PREFILL_WIDE_RUNG_MARGIN_PCT: u64 = 22;

/// Consecutive supporting probes a widening needs before stepping up a rung.
pub const PREFILL_WIDEN_PROBES: u8 = 2;

/// The composed score sheet a ringed arch's sliding layers build where `sushi_attn_pd` does not
/// serve their band + sink attention.
pub fn slidingBandScoreBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    if (config.swaRingTokens() == 0) return 0;
    const rows: u64 = if (trunk.slidingPrefillFused(config, fwd)) @as(u64, @intCast(trunk.FUSED256_MIN_Q_LEN)) - 1 else fwd;
    const keys: u64 = @as(u64, config.sliding_window) +| rows -| 1;
    return MOE_PREFILL_COEXIST *| @as(u64, config.num_attention_heads) *| rows *| keys *| 2;
}

/// Whether zero-middleman INT8 NAX prefill serves every trellis trunk linear in `config`,
/// eliminating the decoded f16 weight scratch (`DECODED_SCRATCH_BYTES`).
fn trunkInt8ServesConfig(config: *const model_mod.ModelConfig) bool {
    const dec = config.trunk_quant orelse return false;
    if (!sushi_trellis.kernels.int8PrefillActive()) return false;
    const rate: sushi_trellis.format.Rate = config.trunk_quant_rate orelse blk: {
        if (dec.table) |ti| if (ti < sushi_trellis.codebook_tables.tables.len) break :blk sushi_trellis.codebook_tables.tables[ti].rateOf(0);
        break :blk .{ .n = 64 };
    };
    if (sushi_trellis.format.int8WeightScale(dec, rate) == null) return false;
    const h: u64 = config.hidden_size;
    if (h == 0 or @rem(h, 128) != 0) return false;
    const v_hd: u64 = if (config.v_head_dim != 0) config.v_head_dim else config.head_dim;
    const g_hd: u64 = if (config.global_head_dim != 0) config.global_head_dim else config.head_dim;
    const g_vhd: u64 = if (config.global_v_head_dim != 0) config.global_v_head_dim else if (config.global_head_dim != 0) config.global_head_dim else v_hd;
    const dims = [_]u64{
        h,
        @as(u64, config.num_attention_heads) * config.head_dim,
        @as(u64, config.num_key_value_heads) * config.head_dim,
        @as(u64, config.num_key_value_heads) * v_hd,
        @as(u64, config.num_global_key_value_heads) * g_hd,
        @as(u64, config.num_global_key_value_heads) * g_vhd,
        if (config.intermediate_size_declared) @as(u64, config.intermediate_size) else 0,
        config.shared_expert_intermediate_size,
        @as(u64, config.linear_num_key_heads) * config.linear_key_head_dim,
        @as(u64, config.linear_num_value_heads) * config.linear_value_head_dim,
    };
    for (dims) |d| {
        if (d == 0) continue;
        const dc = std.math.cast(c_int, d) orelse return false;
        if (!sushi_trellis.kernels.int8NaxServes(dec, rate, dc)) return false;
    }
    return true;
}

/// The decoded weight scratch a trellis trunk linear allocates when a forward is wide enough.
pub fn trunkDecodeScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    if (config.trunk_quant == null) return 0;
    if (trunkInt8ServesConfig(config)) {
        if (!sushi_trellis.kernels.denseI8FastEnabled()) return 0;
        if (fwd < @as(u64, @intCast(sushi_trellis.kernels.DENSE_I8_FAST_MIN_ROWS))) return 0;
        return sushi_trellis.trunk_gemm.DECODED_SCRATCH_BYTES;
    }
    if (sushi_trellis.kernels.int8PrefillActive() and sushi_trellis.kernels.denseI8FastEnabled() and
        fwd >= @as(u64, @intCast(sushi_trellis.kernels.DENSE_I8_FAST_MIN_ROWS)) and
        config.hidden_size != 0 and @rem(config.hidden_size, 128) == 0)
    {
        return sushi_trellis.trunk_gemm.DECODED_SCRATCH_BYTES;
    }
    if (fwd < @as(u64, @intCast(sushi_trellis.trunk_gemm.DECODED_MIN_ROWS))) return 0;
    if (!sushi_trellis.trunk_gemm.decodedCanServe()) return 0;
    return sushi_trellis.trunk_gemm.DECODED_SCRATCH_BYTES;
}

/// Dense bytes one layer's `KVCache.denseView` rebuild costs at this prompt length.
pub fn kvDequantScratchBytes(config: *const model_mod.ModelConfig, seq: u64, fwd: u64) u64 {
    if (kvRebuildRowsCap(config, fwd) == null) return 0;
    return kvRebuildDenseBytes(config, seq, fwd);
}

/// The dense KV one layer rebuilds at a forward of `fwd` rows.
pub fn kvRebuildDenseBytes(config: *const model_mod.ModelConfig, seq: u64, fwd: u64) u64 {
    const seq_rows = kvRebuildRowsCap(config, fwd) orelse std.math.maxInt(u64);
    var widest: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) widest = @max(widest, kvRebuildRows(config, seq, seq_rows, li) *| config.layerKvBytes(li));
    return widest;
}

fn kvRebuildRowsCap(config: *const model_mod.ModelConfig, fwd: u64) ?u64 {
    const qsa_rows: ?u64 = if (billingOf(config).dense_rebuild_rows) |f| f(config, fwd) else null;
    if (config.swaRingTokens() == 0 and qsa_rows == null) return null;
    return if (qsa_rows) |rows| rows else if (trunk.prefillHeadDimFused(config.prefillScoreHeadDim()))
        @max(MOE_PREFILL_COEXIST *| @as(u64, @intCast(trunk.PACKED_KV_SLICE_MAX)), DECODE_REBUILD_KEYS_MAX)
    else
        std.math.maxInt(u64);
}

fn kvRebuildRows(config: *const model_mod.ModelConfig, seq: u64, seq_rows: u64, li: u32) u64 {
    return if (config.isKvPerTokenLayer(li)) @min(seq, seq_rows) else @min(seq, config.swaRingTokens());
}

/// PURE: the most KV-caching layers that fall inside one window of `window` consecutive layers.
pub fn attnLayersPerEvalWindow(config: *const model_mod.ModelConfig, window: u32) u32 {
    const n: u64 = config.num_hidden_layers;
    const w: u64 = window;
    if (w == 0 or n == 0) return 0;
    const total = config.kvPerTokenLayerCount();
    if (total == 0) return 0;
    if (w >= n) return total;
    if (config.swaRingTokens() == 0) {
        const p: u64 = config.full_attention_interval;
        if (p == 0) return @intCast(@min(w, total));
        const max_in_window: u64 = (w - 1) / p + 1;
        return @intCast(@min(max_in_window, total));
    }
    if (!config.has_sliding_window or config.sliding_window_pattern == 0) {
        return @intCast(@min(w, total));
    }
    const pat: u64 = config.sliding_window_pattern;
    if (!config.has_explicit_layer_types) {
        const max_in_window: u64 = (w - 1) / pat + 1;
        return @intCast(@min(max_in_window, total));
    }
    var best: u32 = 0;
    const scan_limit: u64 = @min(n - w + 1, 128);
    var start: u64 = 0;
    while (start < scan_limit) : (start += 1) {
        const end: u64 = start + w;
        const explicit_end: u64 = @min(end, 128);
        var count: u64 = 0;
        var i: u64 = start;
        while (i < explicit_end) : (i += 1) {
            if (config.layer_is_global[@intCast(i)]) count += 1;
        }
        if (end > 128) {
            count += end / pat - 128 / pat;
        }
        const capped: u32 = @intCast(@min(count, total));
        if (capped > best) best = capped;
    }
    if (n > 128 and n - 128 >= w) {
        const tail_hits = n / pat - 128 / pat;
        const tail_best: u32 = @intCast(@min((w - 1) / pat + 1, tail_hits));
        if (tail_best > best) best = tail_best;
    }
    return @min(best, total);
}

/// PURE: bytes of old KV buffer alive beside the new ones while a warm append grows the cache.
pub fn growCoexistBytes(config: *const model_mod.ModelConfig, warm: WarmPrefix, seq: u64, reserved: u64, kv_per_tok: u64) u64 {
    if (warm.grows(seq)) return oldBuffersInEvalWindow(config, warm.capacity_tokens, seq -| warm.matched_tokens, kv_per_tok);
    if (warm.decodeOutgrows(seq, reserved)) {
        return if (warm.will_donate) oldBuffersInEvalWindow(config, warm.capacity_tokens, 1 << 20, kv_per_tok) else 0;
    }
    if (diskTierOn(config) and config.swaRingTokens() > 0 and !config.longCtxGated())
        return oldBuffersInEvalWindow(config, seq, seq, kv_per_tok);
    return 0;
}

/// Bytes of `tokens`-row old buffers alive beside their grown copies.
pub fn oldBuffersInEvalWindow(config: *const model_mod.ModelConfig, tokens: u64, span: u64, kv_per_tok: u64) u64 {
    const attn = config.kvPerTokenLayerCount();
    if (attn == 0) return 0;
    const window: u32 = if (trunk.Trunk.prefillEvalCadenceApplies(@intCast(@min(span, 1 << 20))))
        attnLayersPerEvalWindow(config, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS)
    else
        attn;
    if (window == 0) return 0;
    return tokens *| kv_per_tok / attn *| window;
}

/// Per-request bytes that scale with the prompt rather than the chunk.
pub const PrefillRequestTerms = struct {
    reserved_kv_bytes: u64 = 0,
    state_bytes: u64 = 0,
    checkpoint_bytes: u64 = 0,
    shared_resident_bytes: u64 = 0,
    grow_coexist_bytes: u64 = 0,
    decode_regrow_bytes: u64 = 0,
    commit_trim_bytes: u64 = 0,
    qsa_ring_bytes: u64 = 0,
    mtp_head_kv_bytes: u64 = 0,
    uplift_16ths: u64 = 20,
    dequant_scratch_bytes: u64 = 0,
    decode_keys: u64 = 0,
    decode_dequant_scratch_bytes: u64 = 0,
};

/// What a request holds at the peak of each of its two phases, each phase's bytes whole.
pub const RequestPhases = struct {
    prefill: u64,
    decode: u64,

    pub fn peak(self: RequestPhases) u64 {
        return @max(self.prefill, self.decode);
    }

    pub fn decodeWins(self: RequestPhases) bool {
        return self.decode > self.prefill;
    }
};

/// Bytes added to a request's phases after the net (`PrefillRequestTerms.uplift_16ths`).
pub const PhaseExtras = struct {
    prefill: u64 = 0,
    decode: u64 = 0,
    both: u64 = 0,
};

/// The request's bill by phase, the one owner of the split.
pub fn requestPhases(seq: u64, heads: u64, kv_heads: u64, kv_per_tok: u64, hdim: u64, score_hdim: u64, hidden: u64, ffn: u64, kv_bits: u64, chunk: u64, attn_keys: u64, stream_per_tok: u64, dequant_weights: u64, req: PrefillRequestTerms, extra: PhaseExtras) RequestPhases {
    const fwd: u64 = @min(chunk, @max(seq, 1));
    const kv_bytes: u64 = seq * kvBytesPerTokenAtBits(kv_per_tok, kv_bits);
    const scores: u64 = if (!trunk.prefillHeadDimFused(@intCast(score_hdim))) heads * fwd * @min(attn_keys, seq) * 2 else 0;
    const dequant: u64 = if (kv_bits >= 16) 0 else if (req.dequant_scratch_bytes > 0)
        req.dequant_scratch_bytes
    else
        2 * seq * kv_heads * hdim * 2;
    const mlp_row: u64 = 8 * @max(hidden, ffn) * 2;
    const mlp: u64 = fwd * mlp_row;
    const envelope: u64 = @max(3 * mlp, mlp + fwd * stream_per_tok);
    const runtime_floor: u64 = PREFILL_RUNTIME_FLOOR_BYTES;
    const dq_weights: u64 = if (fwd >= trunk.PREFILL_DQ_GEMM_MIN_M) dequant_weights else 0;
    const decode_envelope: u64 = @max(3 * mlp_row, mlp_row + stream_per_tok);
    const common: u64 = kv_bytes + req.reserved_kv_bytes + req.state_bytes + req.checkpoint_bytes +
        req.qsa_ring_bytes + req.mtp_head_kv_bytes + runtime_floor;
    const chunk_transient: u64 = req.grow_coexist_bytes + scores + dequant + envelope + dq_weights;
    const decode_dequant: u64 = if (kv_bits >= 16) 0 else if (req.decode_dequant_scratch_bytes > 0)
        req.decode_dequant_scratch_bytes
    else
        2 * @as(u64, @min(req.decode_keys, DECODE_REBUILD_KEYS_MAX)) * kv_heads * hdim * 2;
    const decode_forward: u64 = decode_envelope + decode_dequant;
    const phases: RequestPhases = .{
        .prefill = (common + chunk_transient -| req.shared_resident_bytes) * req.uplift_16ths / 16 + extra.prefill + extra.both,
        .decode = @max(
            (common + @max(req.decode_regrow_bytes, req.commit_trim_bytes) -| req.shared_resident_bytes) * req.uplift_16ths / 16,
            (common + decode_forward -| req.shared_resident_bytes) * req.uplift_16ths / 16 + extra.decode,
        ) + extra.both,
    };
    if (log.enabled(.debug)) log.debug("[bill] prefill seq={d} fwd={d} kv={d} reserved={d} state={d} ckpt={d} coexist={d} regrow={d} trim={d} ring={d} mtpkv={d} scores={d} dequant={d} envelope={d} dq={d} floor={d} shared={d} extra={d}/{d}+{d} | prefill phase={d} decode phase={d} won={s}\n", .{
        seq,                    fwd,                     kv_bytes,              req.reserved_kv_bytes, req.state_bytes,                                  req.checkpoint_bytes,
        req.grow_coexist_bytes, req.decode_regrow_bytes, req.commit_trim_bytes, req.qsa_ring_bytes,    req.mtp_head_kv_bytes,                            scores,
        dequant,                envelope,                dq_weights,            runtime_floor,         req.shared_resident_bytes,                        extra.prefill,
        extra.decode,           extra.both,              phases.prefill,        phases.decode,         if (phases.decodeWins()) "decode" else "prefill",
    });
    return phases;
}

/// A request's bill: the larger of its two phases (`requestPhases`).
pub fn prefillMemoryNeeded(seq: u64, heads: u64, kv_heads: u64, kv_per_tok: u64, hdim: u64, score_hdim: u64, hidden: u64, ffn: u64, kv_bits: u64, chunk: u64, attn_keys: u64, stream_per_tok: u64, dequant_weights: u64, req: PrefillRequestTerms) u64 {
    return requestPhases(seq, heads, kv_heads, kv_per_tok, hdim, score_hdim, hidden, ffn, kv_bits, chunk, attn_keys, stream_per_tok, dequant_weights, req, .{}).peak();
}

/// Per-token bytes of prefill working set outside the MLP envelope (linear-attention streams,
/// MoE gather-sort / rate-grouped planes, and ringed sliding staging) at the actual forward width `rows`.
pub fn prefillStreamBytesPerToken(config: *const model_mod.ModelConfig, rows: u64) u64 {
    var per_tok: u64 = 0;
    const linear_layers: u64 = @as(u64, config.num_hidden_layers) -| config.attnCacheLayerCount();
    if (config.linear_num_value_heads > 0 and linear_layers > 0) {
        const qkv: u64 = 2 * @as(u64, config.linear_num_key_heads) * config.linear_key_head_dim +
            @as(u64, config.linear_num_value_heads) * config.linear_value_head_dim;
        const cadence_window: u64 = @as(u64, trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT) + 1;
        per_tok += @min(linear_layers, cadence_window) * qkv * 2;
    }
    if (config.isMoe()) {
        const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
        const expansion = MOE_PREFILL_COEXIST * top_k * 2 *
            (@as(u64, config.hidden_size) + config.moe_intermediate_size) * 2;
        per_tok += @max(expansion, rateGroupedPrefillBytesPerRow(config, rows));
    }
    per_tok += config.swaStreamBytesPerToken(
        @as(u64, trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT) + 1,
    );
    return per_tok;
}

/// What the adaptive sizer asks the headroom for a chunk of `cost`: the quarter the fitted terms
/// were measured under.
pub fn chunkAsk(_: *const model_mod.ModelConfig, cost: u64) u64 {
    return cost *| 5 / 4;
}

/// The dequantized-weight working set `verify_moe.prefillDqGemm` materializes.
pub fn prefillDequantWeightBytes(config: *const model_mod.ModelConfig) u64 {
    if (!trunk.prefillDqGemmEnabled()) return 0;
    const affine_int8 = @import("../affine_int8_nax.zig");
    const fallback = 3 * prefillFfnWidth(config) * @as(u64, config.hidden_size) * 2;
    if (config.affine_prefill.scanned) {
        if (affineInt8NaxAvailable()) {
            if (!config.affine_prefill.has_dq_fallback) return 0;
            return if (config.affine_prefill.max_dq_weight_bytes > 0) 3 *| config.affine_prefill.max_dq_weight_bytes else fallback;
        }
        return if (config.affine_prefill.has_int8_dense or config.affine_prefill.has_dq_fallback) fallback else 0;
    }
    const has_any_affine = (config.quant_bits > 0 and config.quant_mode == .affine) or
        config.affine_prefill.has_int8_dense or
        config.affine_prefill.has_dq_fallback;
    if (!has_any_affine) return 0;
    if (affineInt8NaxAvailable() and !config.affine_prefill.has_dq_fallback) {
        if (config.quant_mode != .affine or affine_int8.covers(config.quant_bits, config.quant_group_size)) return 0;
    }
    return fallback;
}

/// What a forward of `fwd` rows over `keys` holds past `prefillMemoryNeeded`'s terms.
pub fn forwardWidthBytes(config: *const model_mod.ModelConfig, _: u64, fwd: u64, keys: u64, _: bool) u64 {
    return qsaMaskBytes(config, fwd, keys) +
        slidingBandScoreBytes(config, fwd) +
        fp8DequantScratchBytes(config, fwd) +
        trunkDecodeScratchBytes(config, fwd) +
        affineInt8ScratchBytes(config, fwd);
}

/// The prefill working set that is not the KV cache, bounded by the prefill chunk.
/// On `Class.s` pack-order STQ banks, crossing `32 * E` lowers per-row MoE scratch, so also bound
/// by `floor - 1` right below the gate to keep chunk-ladder reservations monotonic with D97 arenas.
pub fn prefillTransientReserve(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) u64 {
    const base = prefillTransientReserveAtKv(config, kv_bits, chunk, chunk);
    const below = routedInt8GateBelow(config, chunk);
    return if (below > 0) @max(base, prefillTransientReserveAtKv(config, kv_bits, below, chunk)) else base;
}

/// Pure `BillingEnv` variant of `prefillTransientReserve`.
pub fn prefillTransientReserveEnv(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, env: BillingEnv) u64 {
    const base = prefillTransientReserveAtKvEnv(config, kv_bits, chunk, chunk, env);
    const below = routedInt8GateBelow(config, chunk);
    return if (below > 0) @max(base, prefillTransientReserveAtKvEnv(config, kv_bits, below, chunk, env)) else base;
}

/// `prefillTransientReserve` with the KV length made explicit.
pub fn prefillTransientReserveAtKv(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    chunk: u64,
    kv_len: u64,
) u64 {
    return prefillTransientReserveAtKvWithMtp(config, kv_bits, chunk, kv_len, mtpHeadDefaultOn(config));
}

/// Pure `BillingEnv` variant of `prefillTransientReserveAtKv`.
pub fn prefillTransientReserveAtKvEnv(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    chunk: u64,
    kv_len: u64,
    env: BillingEnv,
) u64 {
    return prefillTransientReserveAtKvWithMtp(config, kv_bits, chunk, kv_len, mtpHeadDefaultOnEnv(config, env));
}

fn prefillTransientReserveAtKvWithMtp(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    chunk: u64,
    kv_len: u64,
    mtp_default_on: bool,
) u64 {
    const seq: u64 = @max(kv_len, chunk);
    if (billingOf(config).transient_reserve) |f| if (f(config, kv_bits, chunk, seq)) |reserve| return reserve;
    const fwd: u64 = @min(chunk, @max(seq, 1));
    const credit: u64 = if (billingOf(config).transient_reserve_credit) |f| (f(config, fwd) orelse 0) else 0;
    return prefillMemoryNeeded(
        seq,
        config.num_attention_heads,
        config.num_key_value_heads,
        0,
        config.head_dim,
        config.prefillScoreHeadDim(),
        config.hidden_size,
        prefillFfnWidth(config),
        kv_bits,
        chunk,
        config.prefillAttnKeys(seq),
        prefillStreamBytesPerToken(config, fwd),
        prefillDequantWeightBytes(config),
        .{
            .state_bytes = if (mtp_default_on) mtpHeadRingBytes(config) else 0,
            .qsa_ring_bytes = slotRingBytes(config, kv_bits),
            .dequant_scratch_bytes = kvDequantScratchBytes(config, seq, @min(chunk, seq)),
            .uplift_16ths = billUplift16ths(config, seq),
        },
    ) + (forwardWidthBytes(config, kv_bits, fwd, seq, false) -| credit) +
        (if (config.expert_streaming) config.expert_fill_peak_bytes else 0);
}

/// The byte cap one prefill forward's transient may claim before stepping the chunk down.
pub fn prefillChunkCap(
    config: *const model_mod.ModelConfig,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
) u64 {
    if (billingOf(config).prefill_chunk_cap) |f| if (f(config, ceiling, active_mem, ctx_kv_bytes, hot_cache_ask)) |cap| return cap;
    if (!config.longCtxGated()) {
        const spoken_for: u64 = active_mem +| hot_cache_ask;
        return (ceiling -| spoken_for) / PREFILL_RESERVE_BUDGET_SHARE;
    }
    const serving_budget: u64 = ceiling -| active_mem;
    const share_bar: u64 = serving_budget / PREFILL_RESERVE_BUDGET_SHARE;
    const ctx_bar: u64 = (serving_budget -| ctx_kv_bytes) -| HOT_CACHE_FLOOR_BYTES;
    return @min(share_bar, ctx_bar);
}

/// What one chunk of `width` costs beyond what is already resident: its transient envelope
/// plus the per-token state the chunk is about to write.
pub fn prefillChunkCost(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    width: u64,
    kv_len: u64,
    room: trunk.Room,
) u64 {
    return chunkCostLending(config, kv_bits, width, kv_len, room, lendableBytes(config));
}

fn chunkCostLending(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: trunk.Room, lent: u64) u64 {
    const base = (if (billingOf(config).chunk_transient_at) |f| f(config, kv_bits, width, kv_len) else null) orelse prefillTransientReserveAtKv(config, kv_bits, width, kv_len);
    const floor = if (billingOf(config).chunk_transient_floor) |f| (f(config) orelse 0) else 0;
    const transient = @max(base, floor);
    return (transient -| lent) +| chunkGrowthBytes(config, kv_bits, width, kv_len, room);
}

fn chunkCostLendingEnv(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: trunk.Room, lent: u64, env: BillingEnv) u64 {
    const base = (if (billingOf(config).chunk_transient_at) |f| f(config, kv_bits, width, kv_len) else null) orelse prefillTransientReserveAtKvEnv(config, kv_bits, width, kv_len, env);
    const floor = if (billingOf(config).chunk_transient_floor) |f| (f(config) orelse 0) else 0;
    const transient = @max(base, floor);
    return (transient -| lent) +| chunkGrowthBytes(config, kv_bits, width, kv_len, room);
}

/// The widest ladder width, at most `top`, whose first chunk fits `headroom` with no decoder pool borrowed.
pub fn widestChunkAdmitted(config: *const model_mod.ModelConfig, kv_bits: u64, top: u64, headroom: u64) u32 {
    for (PREFILL_CHUNK_LADDER) |w| {
        if (w <= top and chunkCostLending(config, kv_bits, w, 0, .{}, 0) <= headroom) return w;
    }
    return 0;
}

/// The dearest forward of the served warm's longest prompt at `chunk`-row chunks, lending no decoder pool.
pub fn warmChunkPeakBytes(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) u64 {
    const prefix_len: usize = @intCast(warmLongestPrompt(config, chunk) - 1);
    var peak: u64 = 0;
    for ([_]usize{ 0, launch_state.shared().ssm_checkpoint_stride }) |stride| {
        var walk = prefill_plan.ForwardWalk.init(prefix_len, @intCast(chunk), stride, false);
        var room: trunk.Room = .{};
        while (walk.next()) |f| {
            peak = @max(peak, chunkCostLending(config, kv_bits, f.end - f.pos, f.pos, room, 0));
            room = roomAfter(config, f.end - f.pos, f.pos, room);
        }
    }
    return peak;
}

/// Pure `BillingEnv` variant of `warmChunkPeakBytes`.
pub fn warmChunkPeakBytesEnv(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, env: BillingEnv) u64 {
    const prefix_len: usize = @intCast(warmLongestPrompt(config, chunk) - 1);
    var peak: u64 = 0;
    for ([_]usize{ 0, env.ssm_checkpoint_stride }) |stride| {
        var walk = prefill_plan.ForwardWalk.init(prefix_len, @intCast(chunk), stride, false);
        var room: trunk.Room = .{};
        while (walk.next()) |f| {
            peak = @max(peak, chunkCostLendingEnv(config, kv_bits, f.end - f.pos, f.pos, room, 0, env));
            room = roomAfter(config, f.end - f.pos, f.pos, room);
        }
    }
    return peak;
}

/// The widest rung up to `top` whose served warm fits `headroom` (`warmChunkPeakBytes`); 0 when none does.
pub fn warmChunkAdmitted(config: *const model_mod.ModelConfig, kv_bits: u64, top: u64, headroom: u64) u32 {
    const budget: u64 = if (billingOf(config).prefill_chunk_cap) |cap|
        cap(config, headroom, 0, 0, 0) orelse headroom
    else
        headroom;
    for (PREFILL_CHUNK_LADDER) |w| {
        if (w <= top and warmChunkPeakBytes(config, kv_bits, w) <= budget) return w;
    }
    return 0;
}

/// What a load's served warm needs free beside the load at its narrowest admissible chunk.
pub fn warmFloorChunkBytes(config: *const model_mod.ModelConfig) u64 {
    const min_chunk: u64 = switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| b.min,
        .refused => PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1],
    };
    return warmChunkPeakBytes(config, defaultKvBits(config), min_chunk);
}

/// Pure `BillingEnv` variant of `warmFloorChunkBytes`.
pub fn warmFloorChunkBytesEnv(config: *const model_mod.ModelConfig, env: BillingEnv) u64 {
    const min_chunk: u64 = switch (settings_resolve.chunkBoundsWith(config, env.resolve_env)) {
        .bounds => |b| b.min,
        .refused => PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1],
    };
    return warmChunkPeakBytesEnv(config, defaultKvBitsEnv(config, env), min_chunk, env);
}

/// `prefillChunkCost` of the forward a chunk of `width` at `kv_len` runs, including any tail absorbed
/// at `loop_end` (`prefill_plan.adaptiveForwardRows`).
pub fn adaptiveChunkCost(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: trunk.Room, loop_end: ?usize) u64 {
    const rows: u64 = if (loop_end) |e| prefill_plan.adaptiveForwardRows(@intCast(kv_len), e, @intCast(width)) else width;
    return prefillChunkCost(config, kv_bits, rows, kv_len, room);
}
