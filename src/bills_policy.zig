//! Hot-cache, SSD-first, auto-context, launch-setting, per-token geometry, and load-sizing
//! policy (MLX-free, host tier). Rank 2 leaf in the bills DAG: imports only `bills_machine.zig`
//! and `bills_refusal.zig` (never `bills_ledger.zig`, `bills_mlx.zig`, `streaming_budget.zig`,
//! or `bills.zig`).
const std = @import("std");
const test_note = @import("test_note.zig");
const arch_config = @import("arch/config.zig");
const arch_spec = @import("arch/spec.zig");
const arch_registry = @import("arch/registry.zig");
const settings_resolve = @import("settings_resolve.zig");
const cooler_side = @import("cooler_side.zig");
const sushi_exl3 = @import("sushi_exl3");
const trunk = @import("trunk.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const model_settings = @import("model_settings.zig");
const log = @import("log.zig");
const prefix_policy = @import("prefix_policy.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const disk_placement = @import("disk_placement.zig");
const expert_plan = @import("expert_plan.zig");
const mtp_mod = @import("mtp.zig");
const gpu_mem = @import("gpu_mem.zig");
const pool_class = @import("tensor/pool_class.zig");
const launch_state = @import("server_state.zig");
const bills_machine = @import("bills_machine.zig");
const testing = std.testing;

/// An arch's own bill terms live in its `bill` module (`src/<arch>/<arch>_bill.zig`, declared in its `arch.zig`). Each hook
/// takes the config first and may return null; one the arch omits leaves the generic term.
pub fn archHook(comptime name: []const u8, comptime T: type, config: *const model_mod.ModelConfig, args: anytype) ?T {
    const claimed = arch_spec.of(config) orelse return null;
    switch (claimed) {
        inline else => |_, tag| {
            const Bill = arch_registry.Mod(tag).bill;
            if (!@hasDecl(Bill, name)) return null;
            const out = @call(.auto, @field(Bill, name), .{config} ++ args);
            return if (@typeInfo(@TypeOf(out)) == .optional) out else @as(?T, out);
        },
    }
}

/// GPU memory the built archs' own mapped tables hold outside any bill, whichever model asks.
pub fn pageCacheClaims() u64 {
    var total: u64 = 0;
    inline for (comptime std.enums.values(arch_registry.Tag)) |tag| {
        const Bill = arch_registry.Mod(tag).bill;
        if (@hasDecl(Bill, "pageCacheClaim")) total +|= Bill.pageCacheClaim();
    }
    return total;
}

/// `--mtp` process-wide, or the model's own `"mtp": true` in `model-settings.json` when unflagged.
pub fn forceMtpFor(config: *const model_mod.ModelConfig) bool {
    return mtpChoiceFor(config).forced();
}

/// Will a request that omits `enable_mtp` run the head on this model? The load-time bills
/// (`sessionBytesPerToken`) price its KV whenever it does, the request-time bill per request.
pub fn mtpHeadDefaultOn(config: *const model_mod.ModelConfig) bool {
    if (arch_config.fact(config, "no_mtp_head")) return false;
    // A loaded DFlash2 drafter outranks the head: the default round never builds its cache.
    if (config.dflash.loaded) return false;
    const choice = mtpChoiceFor(config);
    if (choice.forced()) return true;
    return choice.on and model_mod.isServedArch(config.model_type) and (!config.expert_streaming or config.stream_mtp_head);
}

/// THIS model's MTP decision and its source, the answer the load log and `/props` read.
pub fn mtpChoiceFor(config: *const model_mod.ModelConfig) model_settings.MtpChoice {
    if (launch_state.global_scheduler) |sch| return model_settings.MtpChoice.resolve(sch.mtp, config.overrides.mtp, model_settings.default_mtp);
    const flag: ?bool = launch_state.configured_mtp orelse (if (launch_state.server_config.default_force_mtp) @as(?bool, true) else null);
    return model_settings.MtpChoice.resolve(flag, config.overrides.mtp, model_settings.default_mtp);
}

/// THIS model's KV scheme and its source, the one answer the load log, `/props` and every bill read.
pub fn kvCacheFor(config: *const model_mod.ModelConfig) trunk.KvCacheChoice {
    if (launch_state.global_scheduler) |sch| return kvCacheForLaunch(config, sch.kv_quant);
    return kvCacheForLaunch(config, launch_state.configured_kv_quant);
}

/// `kvCacheFor` under a given launch choice. deepseek_v41 keeps its own compressed state; `--kv-quant` has nothing to quantize.
pub fn kvCacheForLaunch(config: *const model_mod.ModelConfig, flag: ?trunk.KVQuantConfig) trunk.KvCacheChoice {
    if (arch_config.fact(config, "own_kv_state")) return .{ .config = .dense, .source = .default };
    return trunk.KvCacheChoice.resolve(flag, config.overrides.kv_quant);
}

pub fn configuredKvQuantFor(config: *const model_mod.ModelConfig) trunk.KVQuantConfig {
    return kvCacheFor(config).config;
}

/// The explicit context for THIS model: `--ctx-size`, else its `model-settings.json` `ctx_size`.
/// 0 = auto. Every reader of the manual context goes through here, never `server_config.max_context_size`.
pub fn manualContext(config: *const model_mod.ModelConfig) u32 {
    return model_settings.contextPick(launch_state.server_config.max_context_size, config.overrides.ctx).value;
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

/// THIS model's resolved RAM prefix-cache ask: once stamped onto `config.prefix_cache` at load it
/// stays isolated from later server-wide edits; an unstamped test config resolves live.
pub fn ramAskFor(config: *const model_mod.ModelConfig) RamAsk {
    return if (config.prefix_cache.stamped) config.prefix_cache.plan.ram else settings_resolve.ramCacheAsk(config);
}

/// Does THIS model run with an SSD tier? The model's plan asked for one and its load did not
/// decline it (`ModelConfig.prefix_cache.disk_declined`); every bill, budget and checkpoint policy reads this.
pub fn diskTierOn(config: *const model_mod.ModelConfig) bool {
    return diskAskFor(config).enabled() and !config.prefix_cache.diskDeclined();
}

/// Does THIS model enable the RAM prefix-cache tier?
pub fn ramTierOn(config: *const model_mod.ModelConfig) bool {
    return ramAskFor(config).enabled;
}

/// Requested RAM prefix-cache byte budget for THIS model (0 when RAM tier is off).
pub fn ramAskBytesFor(config: *const model_mod.ModelConfig) u64 {
    const ask = ramAskFor(config);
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

/// Resolved idle RAM allowance (`HotPrefixCache.ssd_idle_mem`) for a static-ledger load: under
/// SSD-first, the requested `--prefix-cache-mem` stands as the idle allowance handed to
/// `spillIdleEntries` and the startup `Allocating` line; off SSD-first (disk off/declined or a
/// RAM-first arch) it is 0.
pub fn staticLedgerSsdIdleMem(config: *const model_mod.ModelConfig, requested: u64) u64 {
    if (!prefix_cache_mod.ssdFirstActive(config, diskTierOn(config), ramTierOn(config) or requested > 0)) return 0;
    return requested;
}

/// The most one held restore point's file takes on a load whose tier holds its points off the grid in RAM: the
/// recurrent state of every linear layer, the n-gram layer's convolution window, the newest point's QSA leftover,
/// each layer's token history (`l{d}.ple`, nine u32) and the file's headers.
pub fn heldPointBytes(config: *const model_mod.ModelConfig) u64 {
    const layers: u64 = config.num_hidden_layers;
    const ple_window: u64 = if (config.ple_layer_idx >= 0)
        (@as(u64, config.ple_conv_kernel) -| 1) *| config.ngram_size *| config.hc_count *| config.hidden_size *| 2
    else
        0;
    return config.ssmCheckpointBytes() +| ple_window +| config.qsaRingBytes() +| kv_disk_cache.FILE_OVERHEAD_BYTES +|
        layers *| (5 *| kv_disk_cache.TENSOR_OVERHEAD_BYTES +| 36);
}

/// The host RAM a load's SSD tier may hold as restore points off its grid (`DiskTier.held_cap`), fixed at load and
/// on the ledger's host line: `HELD_POINTS_PER_REQUEST` points of the pack's own size for every request the load
/// serves at once, so one conversation's points never push another's out to the SSD. 0 where the arch writes its
/// points through, or the launch keeps no SSD-first tier.
pub fn heldPointsBudget(config: *const model_mod.ModelConfig) u64 {
    if (!@import("arch/prefix.zig").holdsOffGridPoints(config) or launchCheckpointStride(config) == 0) return 0;
    if (!prefix_cache_mod.ssdFirstActive(config, diskTierOn(config), ramTierOn(config))) return 0;
    return @as(u64, @max(1, config.max_concurrent)) *| kv_disk_cache.HELD_POINTS_PER_REQUEST *| heldPointBytes(config);
}

/// The most the held points take at any instant, the ledger's host line: the budget, and the one point a commit
/// holds beside it until the commit is in the index and the budget is fitted (`DiskTier.held_slack`, `settleHeld`).
pub fn heldPointsBill(config: *const model_mod.ModelConfig) u64 {
    const budget = heldPointsBudget(config);
    return if (budget == 0) 0 else budget +| heldPointBytes(config);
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

/// SSM checkpoints feed reusable prefix tiers; 0 when both tiers are off.
pub fn effectiveSsmCheckpointStride(stride: u32, ram_enabled: bool, disk_bytes: u64) u32 {
    if (!ram_enabled and disk_bytes == 0) return 0;
    return stride;
}

/// The SSM checkpoint stride a model's prefill walks at under its resolved tiers, 0 when it takes none: the one
/// reading every bill of a checkpoint (a prefill's, a thought point's, a restore point's) asks, so a bill holds
/// checkpoints only where the walk takes them.
pub fn launchCheckpointStride(config: *const model_mod.ModelConfig) u32 {
    return effectiveSsmCheckpointStride(launch_state.ssm_checkpoint_stride, ramTierOn(config), diskBytesFor(config));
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

/// Widths `resolvePrefillChunk` will step down through. Descending, floored at
/// `prefill_plan.PREFILL_CHUNK_FLOOR` — below that the score-budget path refuses to
/// go either, and a 256-token forward stops amortizing the per-chunk sweeps.
pub const PREFILL_CHUNK_LADDER = [_]u32{ 8192, 4096, 2048, 1024, 512 };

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
    if (!prefix_cache_mod.HotPrefixCache.shouldUse(config, launchCheckpointStride(config) > 0)) return 0;
    return ramAskBytesFor(config); // legacy_ask_read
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
    if (archHook("unnamedCacheAsk", u64, config, .{ requested, explicit })) |ask| return ask;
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
/// is billed; DFlash2's window and MiMo's rings are fixed per entry.
pub fn diskBytesPerToken(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (archHook("diskTokenBytes", u64, config, .{kv_bits})) |bytes| return bytes;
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
    if (archHook("cacheReserve", u64, config, .{})) |reserve| return reserve;
    if (!ramTierOn(config)) return 0;
    return if (config.longCtxGated()) CTX_SIZING_CACHE_RESERVE else legacyPrefixCacheAsk(config);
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
/// own K and V widths, at fp16. A quantized cache stores `kv_bits` per element
/// plus the group scale/bias pair, which is the `+1` in `(2·bits + 1)/32`
/// (~0.5 bit/elem at group 64 with bf16 params).
///
/// Both the auto-context sizer and the prefill admission guard bill through
/// here. The sizer used to bill fp16 unconditionally, so a `--kv-quant 4`
/// server reported — and served — under a third of the context it can hold.
pub fn kvBytesPerTokenAtBits(dense: u64, kv_bits: u64) u64 {
    if (kv_bits >= 16) return dense;
    return dense * (2 * kv_bits + 1) / 32;
}

/// Context-INDEPENDENT bytes one live slot holds beside its per-token KV: the
/// qwen4 QSA raw-key ring (not kv-quantized) and a ringed sliding layer's
/// retained window plus every checkpoint a slot holds (`SLOT_RING_CHECKPOINTS`;
/// stored like any other cache row, so they follow `kv_bits`).
/// Every sizer that used to add `qsaRingBytes` adds this instead — a second
/// per-slot constant billed at only some of them is the under-bill class.
pub fn slotRingBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (archHook("slotRing", u64, config, .{kv_bits})) |bytes| return bytes;
    const swa = config.swaRingBytes() +| prefix_cache_mod.SLOT_RING_CHECKPOINTS *| config.swaRingCheckpointBytes();
    return config.qsaRingBytes() +| kvBytesPerTokenAtBits(swa, kv_bits) +| batchedDecodeRowsBytes(config) +|
        ringAppendCopyBytes(config, kv_bits);
}

/// What a decode copies of a kv-quantized ring on MLX: a sliding layer's ring keeps its rows, so its scale and bias
/// buffers can sit off MLX's page grid in a buffer MLX never donates, and each append copies them; a forward's old
/// buffers live until its command buffer completes, so every sliding layer's at once (`mlx_pages.offGridCopyBytes`).
pub fn ringAppendCopyBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    const rows = config.swaRingTokens();
    if (rows == 0 or kv_bits >= 16 or cooler_side.onEngine(config)) return 0;
    var total: u64 = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (config.isGlobalLayer(li)) continue;
        const k: u64 = @as(u64, config.layerKVHeads(li)) * config.layerHeadDim(li) * 2;
        const v: u64 = @as(u64, config.layerKVHeads(li)) * config.layerVHeadDim(li) * 2;
        total +|= ringLayerCopyBytes(rows, k, v, kv_bits);
    }
    return total;
}

/// PURE: one sliding layer's `ringAppendCopyBytes`, its `rows` of keys `k` and values `v` dense bytes a row: the codes,
/// then the BF16 scales and biases of each group of 64 (`kvBytesPerTokenAtBits`).
pub fn ringLayerCopyBytes(rows: u64, k: u64, v: u64, kv_bits: u64) u64 {
    const pages = @import("mlx_pages.zig");
    var total: u64 = 0;
    for ([_]u64{ k * kv_bits / 16, v * kv_bits / 16, k / 64, k / 64, v / 64, v / 64 }) |part| total +|= pages.offGridCopyBytes(rows *| part);
    return total;
}

/// What the other rows of a batched decode hold beside this slot's tick; zero where decode does not batch.
pub fn batchedDecodeRowsBytes(config: *const model_mod.ModelConfig) u64 {
    return archHook("decodeRows", u64, config, .{}) orelse 0;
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
    if (archHook("stateBilled", u64, config, .{})) |bytes| return bytes;
    const one = config.qsaHistoryBytesPerToken();
    if (one == 0) return 0;
    return one + config.qsaScoreBankBytesPerToken();
}

/// Per-token bytes of the MTP head's own KV, billed once per request when MTP is on (the arch that has a head says).
pub fn mtpHeadKvBytesPerToken(config: *const model_mod.ModelConfig) u64 {
    return archHook("headKvPerToken", u64, config, .{}) orelse 0;
}

pub fn mtpHeadQsaRingBytes(config: *const model_mod.ModelConfig) u64 {
    return archHook("headQsaRing", u64, config, .{}) orelse 0;
}

/// The fixed rings and catch-up rows of the arch's MTP head, billed once per request.
pub fn mtpHeadRingBytes(config: *const model_mod.ModelConfig) u64 {
    return archHook("headRings", u64, config, .{}) orelse 0;
}

pub fn mtpHeadStateBytesPerToken(config: *const model_mod.ModelConfig) u64 {
    return archHook("headStatePerToken", u64, config, .{}) orelse 0;
}

pub fn sessionBytesPerToken(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (archHook("sessionBytes", u64, config, .{kv_bits})) |bytes| return bytes;
    const head: u64 = if (mtpHeadDefaultOn(config)) mtpHeadKvBytesPerToken(config) +| mtpHeadStateBytesPerToken(config) else 0;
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

/// FP8 experts compute from bf16 copies of a layer's routed slots (`glm5_stream.fp8Routed`): at most
/// every expert, plus the gathered codes when the routed slots of a cache slab are not contiguous.
pub fn fp8ExpertScratchBytes(layout: expert_plan.quant.Layout, geometry: expert_plan.Geometry) u64 {
    if (layout != .fp8_individual) return 0;
    const codes = 3 *| @as(u64, geometry.hidden) *| geometry.intermediate;
    return @as(u64, geometry.experts) *| codes *| (2 + 1);
}

/// The expert fill peak a streamed load and its requests bill. Flash-Next's streamed prefill peaked no higher than
/// its resident one, the union workspace and bounce already inside the budget (engine-expert-streaming.md#budget).
/// Architectures with `fills_slabs_in_place` (DeepSeek, Hy4-Flash, Step-5) fill preallocated slabs in place: their fill stages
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
    return archHook("coarseHead", u64, config, .{}) orelse 0;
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
    if (!cooler_side.onEngine(config))
        return mtp_mod.rerankCoarseBytes(@intCast(config.vocab_size), @intCast(config.hidden_size), coarse_bits);
    return pool_class.poolBytes(rows * hidden * coarse_bits / 8) + 2 * pool_class.poolBytes(rows * (hidden / 64) * 2);
}

/// Coarse draft-rerank `lm_head` resident bill for a streamed load whose arch builds `State.buildDraftRerank`
/// and keeps its MTP head resident (`config.stream_mtp_head`); 0 for every other arch or when MTP is off.
pub fn streamedRerankCoarseBill(split: model_weights.ResidentSplit, config: *const model_mod.ModelConfig) u64 {
    if (!arch_config.hasDraftRerank(config) or !config.stream_mtp_head) return 0;
    return rerankCoarseBill(split, config, true, mtp_mod.rerankCoarseBits());
}

/// What a load's warmup allocates above its billed weights: the measured peak over the billed bytes at
/// each architecture's worst setting, rounded up (engine-memory-admission.md#load-warmup).
pub fn loadWarmupBytes(config: *const model_mod.ModelConfig, mtp_on: bool) u64 {
    const gib: u64 = 1 << 30;
    if (archHook("loadWarmup", u64, config, .{mtp_on})) |bytes| return bytes;
    // Flash-Next: reading the MTP head peaks about a GiB above its resident bytes, and quantizing the
    // drafter holds its dense linears beside the quantized ones until the load ends.
    return gib / 8 +| (if (mtp_on) gib * 9 / 8 else 0) +| config.dflash.load_transient_bytes;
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

/// The margin a request's or a chunk's bill adds: Cooler's one named margin; an MLX bill's net is inside its terms.
pub fn billMargin(config: *const model_mod.ModelConfig) u64 {
    return if (cooler_side.onEngine(config)) BILL_MARGIN_BYTES else 0;
}

/// The net the bill adds over its summed terms, in sixteenths (16 = none, 20 = the quarter). Sushi Cooler owns its
/// memory, so its bill is the exact bytes plus `BILL_MARGIN_BYTES`, never a net.
pub fn billUplift16ths(config: *const model_mod.ModelConfig, seq: u64) u64 {
    if (cooler_side.onEngine(config)) return 16;
    return fittedNet16ths(config, seq);
}

/// The net the fitted transient terms were measured under; a chunk's cost keeps it until those terms are exact.
pub fn fittedNet16ths(config: *const model_mod.ModelConfig, seq: u64) u64 {
    return if (config.longCtxGated() and seq <= MEASURED_NET_MAX_TOKENS) 16 else 20;
}

/// The bf16 copy a source FP8 linear dequantizes into when a forward is wider than its GEMV.
pub fn fp8DequantScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    return archHook("fp8Scratch", u64, config, .{fwd}) orelse 0;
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
    if (archHook("gatheredMaskBytes", u64, config, .{ fwd, kv })) |bytes| return bytes;
    const mask = QSA_MASK_BYTES_PER_KEY * fwd * kv;
    return if (cooler_side.onEngine(config)) mask else mask * 5 / 4;
}

/// Bytes per prefill row an EXL3 MoE layer holds at its down projection (`rate_groups.moePrefill`), f16 over every
/// sorted row: the gate and up inputs, the gate, up and SwiGLU planes, and the down plane, each as tall as every
/// sorted row. MLX, or a streamed bank, holds a down plane per pool and their combine where there is more than one;
/// a streamed bank serves a group as two pools.
pub fn rateGroupedPrefillBytesPerRow(config: *const model_mod.ModelConfig) u64 {
    if (config.expert_layout != .exl3_k4) return 0;
    const groups: u64 = config.expert_rate_groups;
    const pools: u64 = if (config.expert_streaming) @min(2 * groups, sushi_exl3.group_layout.max_groups) else groups;
    // On the engine a resident bank's groups write one plane (`rate_groups.groupedGemm`); a streamed bank's are planes.
    const one_plane = cooler_side.onEngine(config) and !config.expert_streaming;
    const down: u64 = if (one_plane or pools == 1) 1 else pools + 1;
    const top_k: u64 = @max(@as(u64, config.num_experts_per_tok), 1);
    const h: u64 = config.hidden_size;
    const i: u64 = config.moe_intermediate_size;
    if (sushi_exl3.kernels.int8MoeActive() and @rem(h, 128) == 0 and @rem(i, 128) == 0) {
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
    return @import("affine_int8_nax.zig").enabled() and @import("nax_gate.zig").verifyQmmNaxAvailable();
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
    const affine_int8 = @import("affine_int8_nax.zig");
    if (!affineInt8NaxAvailable() or config.affine_prefill.has_dq_fallback) return false;
    if (config.affine_prefill.scanned) return config.affine_prefill.has_int8_dense;
    return config.quant_mode == .affine and affine_int8.covers(config.quant_bits, config.quant_group_size);
}

/// Quantized activation scratch (`xq` + `xs`, plus grouped MoE `offsets`) held by
/// `affine_int8_nax` on NAX-eligible prefill forwards (`fwd >= MIN_M`).
pub fn affineInt8ScratchBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    const affine_int8 = @import("affine_int8_nax.zig");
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
        moe_possible = base_int8 and config.isMoe() and !config.expert_streaming and config.expert_layout != .exl3_k4;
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

pub threadlocal var pricing_ablation: bool = false;

/// Admission hooks run synchronously for one slot. Restore the previous selection
/// after sibling pricing or a nested inference tick.
pub fn priceAblation(active: bool) bool {
    const previous = pricing_ablation;
    pricing_ablation = active;
    return previous;
}

/// What a warm turn already holds. A RAM hot-cache restore hands the slot the entry's KV
/// buffers without allocating another copy, so `available` is already net of them and
/// billing them again refused a 786k warm turn whose own entry was resident. KV only: the
/// QSA history is privatised on restore. Credited only while the prefix fits the destination
/// capacity (a grow allocates a fresh buffer beside the protected entry).
pub const WarmPrefix = struct {
    ablated: bool = false,
    /// Prompt rows the hot cache restored. 0 = cold.
    matched_tokens: u64 = 0,
    /// Tokens of capacity the restored buffers hold (`KVCache.residentCapacityTokens`). The
    /// connection thread passes 0 and defers the warm decision to the inference thread.
    capacity_tokens: u64 = 0,
    /// Did the restore check out its entry (`prefix_cache.upFrontTakeEligible`, or `checkoutRestored`)? A shared restore
    /// is copied whole by the first append, so crediting it is an under-bill.
    will_donate: bool = false,
    mtp_on: bool = false,
    /// KDA checkpoints a GLM request keeps for the prefix cache. Only the inference thread's
    /// admission pass bills them, and it keeps fewer rather than refuse.
    checkpoints: u32 = 0,
    /// The prefill moves each checkpoint to SSD as it is produced and frees the RAM copy, so at most
    /// `glm5_prefix.checkpoint_ram_held` states are in RAM at once.
    released: bool = false,
    /// The request takes a thought point mid-decode: one more checkpoint state, held to its commit.
    thought: bool = false,

    /// Rows of KV this request will not allocate: the capacity of the buffers it takes over, which it writes in place
    /// past the rows it shares (a partial take's too: the record drops the rows past its keep, the slot keeps the
    /// buffers), up to its reservation. The cache bills those buffers until the slot ends. The grow's own cost is
    /// `reserved - credited` plus `PrefillRequestTerms.grow_coexist_bytes`. `will_donate` gates the whole credit.
    pub fn creditedRows(self: WarmPrefix, reserved: u64) u64 {
        if (!self.will_donate) return 0;
        if (self.matched_tokens == 0) return 0;
        return @min(self.capacity_tokens, reserved);
    }

    /// Does this append grow the buffers at all? The per-layer grow fires on `offset + new_len
    /// > capacity`; a reservation above the prompt allocates nothing by itself.
    pub fn grows(self: WarmPrefix, seq: u64) bool {
        if (!self.will_donate or self.matched_tokens == 0) return false;
        return seq > self.capacity_tokens;
    }

    /// Does the reservation outgrow restored buffers that hold the whole prompt? Then no append
    /// in the prefill grows them; `KVCache.growToReservation` does, before the first chunk.
    pub fn decodeOutgrows(self: WarmPrefix, seq: u64, reserved: u64) bool {
        if (self.matched_tokens == 0) return false;
        return seq <= self.capacity_tokens and reserved > self.capacity_tokens;
    }
};

/// Whether a request's bill holds the MTP head's cache: it runs MTP, or MTP is forced and no DFlash2 drafter outranks it.
pub fn headBilled(config: *const model_mod.ModelConfig, warm: WarmPrefix) bool {
    return warm.mtp_on or (forceMtpFor(config) and !config.dflash.loaded);
}

/// Rows a speculative round writes past the reply's last row: the drafts of its widest verify, the MTP head's depth or
/// a block drafter's block less its anchor. The trunk's cache, its history and the head's grow to them.
pub fn speculativeRowsPastEnd(config: *const model_mod.ModelConfig, warm: WarmPrefix) u64 {
    if (headBilled(config, warm)) return mtp_mod.MAX_DEPTH;
    if (config.dflash.loaded and !arch_config.fact(config, "own_dflash_bill")) return @import("sampler_draw.zig").max_rows - 1;
    return 0;
}

/// The checkpoint state a thinking request holds past its prefill's, for the arch that takes one.
pub fn thoughtPointBytes(config: *const model_mod.ModelConfig, warm: WarmPrefix) u64 {
    return archHook("thoughtPoint", u64, config, .{warm}) orelse 0;
}

/// The most checkpoint states a request holds at once when its arch runs an SSD tier; null = every one stays in RAM.
pub fn ssmResidentCap(config: *const model_mod.ModelConfig) ?u64 {
    return archHook("residentCheckpointCap", u64, config, .{});
}

/// The recurrent states a speculative round's capture keeps past the new state, by the arch's rule.
pub fn roundCaptureBytes(config: *const model_mod.ModelConfig) u64 {
    return (archHook("roundCaptureStates", u64, config, .{}) orelse 0) *| config.ssmCheckpointBytes();
}

/// On a Cooler load each cache buffer is held at its pool size class: at least a 16 KiB page for small buffers
/// (`pool_class.poolBytes`) and at most a sixteenth over its bytes for multi-buffer sums or large buffers.
pub fn pooledCacheBytes(config: *const model_mod.ModelConfig, bytes: u64) u64 {
    if (!cooler_side.onEngine(config)) return bytes;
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
/// last row (`prefill_plan.reservedPrefillTokens`), whatever the prompt; on MLX a long prompt's prompt, reply and a chunk,
/// a shorter one of several chunks its own length. The one hold `cacheCapacityTokens` and `decodeRegrowBytesAt` price.
pub fn requestHold(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, chunk: u64, ctx: u64, past_end: u64) trunk.Hold {
    const reserves = config.reservesKvCapacity();
    // An empty request still runs a one-row forward, and every hold names an end (`trunk.Hold`).
    const end = @max(trunk.KVCache.requestEnd(seq, max_tokens, ctx, past_end), seq, 1);
    if (reserves and cooler_side.onEngine(config)) return .{ .reserve = end, .end = end };
    const long = if (reserves) reservedCacheTokens(seq, max_tokens, chunk, ctx) else 0;
    return .{
        .reserve = if (long > 0) long else if (reserves and seq > chunk) seq else 0,
        .end = end,
    };
}

/// The bytes one row takes in each buffer of attention layer `li`'s cache, at `kv_bits`: K and V (codes), then the BF16
/// scales and biases of each group of 64 (`kvBytesPerTokenAtBits`).
pub fn layerBufferRowBytes(config: *const model_mod.ModelConfig, li: u32, kv_bits: u64) [4]u64 {
    const k: u64 = @as(u64, config.layerKVHeads(li)) * config.layerHeadDim(li) * 2;
    const v: u64 = @as(u64, config.layerKVHeads(li)) * config.layerVHeadDim(li) * 2;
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
    const kv_bits = paged_bits orelse return KV.heldRows(0, (hold.end +| ratio - 1) / ratio, hold.per(ratio), &.{}) *| ratio;
    if (cooler_side.onEngine(config)) return KV.heldRows(0, hold.end, hold, &.{});
    var most: u64 = KV.heldRows(0, hold.end, hold, &.{});
    var seen: [4][4]u64 = undefined;
    var n_seen: usize = 0;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (!config.isGlobalLayer(li)) continue;
        const parts = layerBufferRowBytes(config, li, kv_bits);
        var dup = false;
        for (seen[0..n_seen]) |p| if (std.mem.eql(u64, &p, &parts)) {
            dup = true;
            break;
        };
        if (dup) continue;
        if (n_seen < seen.len) {
            seen[n_seen] = parts;
            n_seen += 1;
        }
        most = @max(most, KV.heldRows(0, hold.end, hold, &parts));
    }
    return most;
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
    const head_bits = if (head) archHook("headKvBits", u64, config, .{}) orelse defaultKvBits(config) else 0;
    return decodeRegrowBytesForHold(config, seq, kv_bits, warm, hold, head, head_bits);
}

pub fn decodeRegrowBytesForHold(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, head_bits: u64) u64 {
    if (!config.reservesKvCapacity()) return 0;
    const start = if (warm.matched_tokens > 0) warm.capacity_tokens else 0;
    var most: u64 = ringCompactionBytes(config, kv_bits);
    // `pagedRows(rows, grid) >= rows`, so once the unpaged policy already holds `hold.end`, every buffer's regrow is 0.
    if (hold.end > 0 and trunk.KVCache.heldRows(start, seq, hold, &.{}) >= hold.end) return most;
    // The head's cache grows inside its forward's graph, which keeps every buffer's old copy and tail beside the new; it holds
    // the shape of the trunk's first attention layer. The two never coexist: the trunk's grows ahead of its forward.
    var head_row: u64 = if (head) mtpHeadKvBytesPerToken(config) else 0;
    const on_engine = cooler_side.onEngine(config);
    var last: ?[4]u64 = null;
    var li: u32 = 0;
    while (li < config.num_hidden_layers) : (li += 1) {
        if (!config.isKvPerTokenLayer(li)) continue;
        const parts = layerBufferRowBytes(config, li, kv_bits);
        if (head_row > 0) {
            const head_parts = layerBufferRowBytes(config, li, head_bits);
            most = @max(most, lastRegrowBytes(config, start, seq, hold, if (on_engine) &.{} else &head_parts, head_row));
            head_row = 0;
        }
        if (last) |p| if (std.mem.eql(u64, &p, &parts)) continue;
        last = parts;
        most = @max(most, lastRegrowBytes(config, start, seq, hold, if (on_engine) &.{} else &parts, std.mem.max(u64, &parts)));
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
/// Nothing on MLX, which commits the capacity it holds.
pub fn commitTrimBytesAt(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, ctx: u64, warm: WarmPrefix) u64 {
    if (!config.reservesKvCapacity() or !cooler_side.onEngine(config)) return 0;
    const hold = requestHold(config, seq, max_tokens, chunk, ctx, speculativeRowsPastEnd(config, warm));
    const head = headBilled(config, warm);
    const head_bits = if (head) archHook("headKvBits", u64, config, .{}) orelse defaultKvBits(config) else 0;
    return commitTrimBytesForHold(config, kv_bits, hold, head, head_bits);
}

pub fn commitTrimBytesForHold(config: *const model_mod.ModelConfig, kv_bits: u64, hold: trunk.Hold, head_init: bool, head_bits: u64) u64 {
    if (!config.reservesKvCapacity() or !cooler_side.onEngine(config)) return 0;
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
    const head_bits = if (head) archHook("headKvBits", u64, config, .{}) orelse defaultKvBits(config) else 0;
    const kv_per_tok = kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    return cacheStorageForHold(config, seq, kv_bits, warm, hold, head, head_bits, kv_per_tok);
}

pub fn cacheStorageForHold(config: *const model_mod.ModelConfig, seq: u64, kv_bits: u64, warm: WarmPrefix, hold: trunk.Hold, head: bool, head_bits: u64, kv_per_tok: u64) CacheStorage {
    // Each buffer grows on its own steps: the KV and the head's on MLX's page grid at their bits, the history on the policy.
    const rows = @max(cacheCapacityTokensForHold(config, hold, kv_bits), seq);
    const head_state: u64 = if (head) mtpHeadStateBytesPerToken(config) else 0;
    const state_per_tok = statePerTokenBilled(config) +| head_state;
    const state_rows = if (state_per_tok > 0) @max(cacheCapacityTokensForHold(config, hold, null), seq) else 0;
    const head_kv_per_tok: u64 = if (head) mtpHeadKvBytesPerToken(config) else 0;
    const head_rows = if (head_kv_per_tok > 0)
        (if (head_bits == kv_bits) rows else @max(cacheCapacityTokensForHold(config, hold, head_bits), seq))
    else
        0;
    return .{
        .rows = rows,
        .kv = pooledCacheBytes(config, rows *| kv_per_tok),
        .state = if (state_per_tok > 0) pooledCacheBytes(config, state_rows *| state_per_tok) else 0,
        .head_kv = if (head_kv_per_tok > 0) pooledCacheBytes(config, head_rows *| head_kv_per_tok) else 0,
        .regrow = decodeRegrowBytesForHold(config, seq, kv_bits, warm, hold, head, head_bits),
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
    if (archHook("chunkGrowthBytes", u64, config, .{ kv_bits, width, kv_len, room })) |bytes| return bytes;
    const kv_tok = kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits);
    const state_tok = statePerTokenBilled(config);
    if (!cooler_side.onEngine(config)) return width *| (kv_tok +| state_tok);
    const grown = chunkGrowth(config, width, kv_len, room);
    return pooledCacheBytes(config, grown.kv_rows *| kv_tok) +| pooledCacheBytes(config, grown.state_rows *| state_tok);
}

/// The room a cache gives the chunk after the one `chunkGrowth` priced, which grew it to those rows: a cold cache's, which the
/// policy alone grows (a reservation's rows are its commit's, which this does not walk).
pub fn roomAfter(config: *const model_mod.ModelConfig, width: u64, kv_len: u64, room: trunk.Room) trunk.Room {
    if (archHook("roomAfter", trunk.Room, config, .{ width, kv_len, room })) |after| return after;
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
    return archHook("parkedBytes", u64, config, .{engine_free}) orelse 0;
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
        .reusable = archHook("reusableUnderCap", u64, config, .{engine_free}) orelse 0,
    };
}

/// `headroomFrom` over the live readings, the lent decoder pools held off (`promisedActive`).
pub var transfer_bytes: std.atomic.Value(u64) = .init(0);

pub fn headroomNow(config: *const model_mod.ModelConfig, staged_host: u64) Headroom {
    const active_mem: usize = gpu_mem.activeBytes();
    return headroomFrom(config, bills_machine.currentGpuMemoryCeiling(active_mem), bills_machine.promisedActive(active_mem, config), staged_host +| transfer_bytes.load(.acquire), gpu_mem.engineFree());
}

/// The one reading that counts lent decoder pools free: their lessee's (DeepSeek's borrow, for its prefill's releases
/// and its read-back), and only its OWN (`ModelConfig.expert_lent_bytes`), whose own forwards take them back. Another
/// model's stay in use, as for every promise.
pub fn leaseHolderHeadroomNow(config: *const model_mod.ModelConfig) Headroom {
    const active_mem: usize = gpu_mem.activeBytes();
    const own = @atomicLoad(u64, &config.expert_lent_bytes, .monotonic);
    return headroomFrom(config, bills_machine.currentGpuMemoryCeiling(active_mem), bills_machine.promisedActive(active_mem, config) -| own, transfer_bytes.load(.acquire), gpu_mem.engineFree());
}

/// What admission compares a request's bill against: the live headroom, plus the parked bytes the bill holds itself
/// (an arch's `billedParkedBytes`: DeepSeek's decode pool on MLX, none on Cooler) and the engine's free buffers its
/// forwards reuse under their caps (`Headroom.bound`), so admission and every live check read one number.
pub fn admissionAvailableFor(config: *const model_mod.ModelConfig, ceiling: u64, active: u64, engine_free: u64) u64 {
    const billed = archHook("billedParkedBytes", u64, config, .{}) orelse 0;
    const reusable = archHook("reusableUnderCap", u64, config, .{engine_free}) orelse 0;
    return admissionAvailable(ceiling, active) -| transfer_bytes.load(.acquire) -| (parkedBytes(config, engine_free) -| billed -| reusable);
}

/// What a context is priced against at a reading (`memoryContextAtChunk`, an arch's `requestBillContextUpper`): admission's
/// own available with no engine buffer free, the least it reads at that ceiling, less the cache's share.
pub fn contextBudget(config: *const model_mod.ModelConfig, ceiling: u64, active: u64) u64 {
    return admissionAvailableFor(config, ceiling, active, 0) -| ctxCacheShare(ceiling, active, ctxSizingCacheReserve(config));
}

test "effectiveSsmCheckpointStride: either tier preserves stride, both tiers off disables checkpoints" {
    try std.testing.expectEqual(@as(u32, 256), effectiveSsmCheckpointStride(256, true, 4 << 30));
    try std.testing.expectEqual(@as(u32, 256), effectiveSsmCheckpointStride(256, true, 0));
    try std.testing.expectEqual(@as(u32, 256), effectiveSsmCheckpointStride(256, false, 4 << 30));
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(256, false, 0));
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(0, true, 0));
}

test "the hot-cache boot line names RAM retention and the SSD tier before the attention layout" {
    const t = std.testing;
    var buf: [192]u8 = undefined;
    try t.expect(std.mem.startsWith(u8, hotCacheDisabledLine(&buf, false, false, true), "Prefix cache: OFF"));
    try t.expect(std.mem.indexOf(u8, hotCacheDisabledLine(&buf, true, false, true), "full-attention-interval") != null);
    try t.expect(std.mem.indexOf(u8, hotCacheDisabledLine(&buf, false, true, false), "disabled by scheduler") != null);
}

test "admission's headroom is the ceiling less MLX's bytes, and never wraps" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    try t.expectEqual(@as(u64, 21 * gib), admissionAvailable(100 * gib, 79 * gib));
    try t.expectEqual(@as(u64, 0), admissionAvailable(100 * gib, 101 * gib));
}

test "defaultPrefixCacheAsk: an unnamed budget holds one session at the working context, never under 2 GB" {
    const t = std.testing;
    const gb: u64 = 1024 * 1024 * 1024;
    const session: u64 = 262144 * 24576; // 262k-token qwen4_exp session, ~6 GB
    try t.expectEqual(session, defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, session));
    // A short working context keeps the old floor.
    try t.expectEqual(launch_state.PREFIX_CACHE_MEM_DEFAULT, defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, gb));
    // An operator's number stands, even one equal to the default.
    try t.expectEqual(launch_state.PREFIX_CACHE_MEM_DEFAULT, defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, true, session));
    try t.expectEqual(32 * gb, defaultPrefixCacheAsk(32 * gb, true, session));
    try t.expectEqual(@as(u64, 0), defaultPrefixCacheAsk(0, true, session));
    // Any other ask is someone's choice and stands.
    try t.expectEqual(256 * 1024 * 1024, defaultPrefixCacheAsk(256 * 1024 * 1024, false, session));
}

test "defaultPrefixCacheAsk: the machine's headroom still caps the defaulted ask" {
    const t = std.testing;
    const gb: u64 = 1024 * 1024 * 1024;
    const session: u64 = 262144 * 24576;
    const ask = defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, session);
    // 16 GB ceiling, 11 GB weights, 1 GB live context, 1.5 GB prefill reserve: 2.5 GB left.
    try t.expectEqual(gb * 5 / 2, clampedPrefixCacheMem(ask, 16 * gb, 11 * gb, gb, gb * 3 / 2));
    // A big machine gets the whole session.
    try t.expectEqual(session, clampedPrefixCacheMem(ask, 200 * gb, 80 * gb, gb, 2 * gb));
}

test "clampedPrefixCacheMem: the budget never exceeds what the weights leave under the ceiling" {
    const t = std.testing;
    const GB: u64 = 1 << 30;
    // The crash's numbers: 96 GB ceiling, ~70 GB weights, ~6.4 GB of 262k-ctx
    // KV, ~4 GB prefill reserve, --prefix-cache-mem 40 GB → ~15.6 GB budget.
    const crash = clampedPrefixCacheMem(40 * GB, 96 * GB, 70 * GB, 6 * GB + (400 << 20), 4 * GB);
    try t.expect(crash >= 10 * GB and crash < 16 * GB);
    // Small model with plenty of headroom: the request is untouched.
    try t.expectEqual(8 * GB, clampedPrefixCacheMem(8 * GB, 96 * GB, 20 * GB, 2 * GB, 2 * GB));
    // requested == 0 (byte cap disabled today): headroom still bounds it.
    try t.expectEqual(96 * GB - 80 * GB, clampedPrefixCacheMem(0, 96 * GB, 70 * GB, 6 * GB, 4 * GB));
    // No headroom at all: never 0 — initWithMem reads 0 as "no byte cap".
    try t.expectEqual(@as(u64, 1), clampedPrefixCacheMem(40 * GB, 64 * GB, 70 * GB, 6 * GB, 4 * GB));
}

test "a default context is served when the margined bill admits it, else the margined memory ceiling" {
    const t = std.testing;
    const dflt: u32 = 1_000_000;
    // The margined memory context reaches the default: it is served whole.
    const reach = memoryContextForMargined(dflt);
    try t.expect(safeAutoContext(reach) >= dflt);
    try t.expectEqual(dflt, autoContextFrom(reach, 1_048_576, dflt));
    try t.expectEqual(dflt, autoContextFrom(4_000_000, 1_048_576, dflt));
    // Just below it, and at the checkpoint's window, the margined memory value stands, never the default.
    const below = reach - 6 * 1024;
    try t.expect(safeAutoContext(below) < dflt);
    try t.expectEqual(safeAutoContext(below), autoContextFrom(below, 1_048_576, dflt));
    try t.expectEqual(@as(u32, 974_848), autoContextFrom(1_048_576, 1_048_576, dflt));
    try t.expectEqual(safeAutoContext(390_144), autoContextFrom(390_144, 1_048_576, dflt));
    // Another architecture has no default: the margin applies as before.
    try t.expectEqual(@as(u32, 974_848), autoContextFrom(1_048_576, 1_048_576, 0));
    // The same relation on the load-time bill, so the bill covers what is advertised.
    const MiB: u64 = 1 << 20;
    const roomy = resolvedContextForLoad(0, 0, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, dflt);
    try t.expectEqual(dflt, roomy);
    try t.expectEqual(@as(u32, 1_048_576), resolvedContextForLoad(0, 0, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, 0));
    // An explicit context, from the flag or the pin, outranks it.
    try t.expectEqual(@as(u32, 250_000), resolvedContextForLoad(250_000, 0, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, dflt));
    try t.expectEqual(@as(u32, 300_000), resolvedContextForLoad(0, 300_000, 4_000_000 * MiB, 0, 0, 0, 890, 1_048_576, dflt));
}

test "the clamp's live inversion, as arithmetic" {
    // The reported boot reduced to `clampedPrefixCacheMem`: ceiling - weights = 28,909 MiB, ctx KV 20,736 MiB.
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const serving: u64 = 28_909 * MiB;
    const ctx_kv: u64 = 20_736 * MiB;
    const reserve_1024: u64 = 4_300 * MiB;
    const reserve_512: u64 = 2_470 * MiB;

    const ask10 = clampedPrefixCacheMem(10 * GiB, serving, 0, ctx_kv, reserve_1024);
    const ask24 = clampedPrefixCacheMem(24 * GiB, serving, 0, ctx_kv, reserve_512);
    try t.expectEqual(3_873 * MiB, ask10);
    try t.expectEqual(5_703 * MiB, ask24);
    try t.expect(ask10 < ask24); // the inversion, in the numbers that shipped

    // One ask-independent reserve: the clamp is `@min(ask, headroom)` over a headroom no ask can move.
    var prev: u64 = 0;
    var ask: u64 = GiB;
    while (ask <= 64 * GiB) : (ask += GiB) {
        const got = clampedPrefixCacheMem(ask, serving, 0, ctx_kv, reserve_1024);
        try t.expect(got >= prev);
        try t.expect(got <= @max((serving -| ctx_kv) -| reserve_1024, 1));
        prev = got;
    }
    try t.expectEqual(3_873 * MiB, clampedPrefixCacheMem(0, serving, 0, ctx_kv, reserve_1024));
}

test "manualContext: an explicit --ctx-size outranks the model's ctx_size, which outranks auto" {
    const t = std.testing;
    const original = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = original;
    var cfg = model_mod.ModelConfig{};
    cfg.overrides.ctx = 4096;
    launch_state.server_config.max_context_size = 16384;
    try t.expectEqual(@as(u32, 16384), manualContext(&cfg));
    launch_state.server_config.max_context_size = 0;
    try t.expectEqual(@as(u32, 4096), manualContext(&cfg));
    cfg.overrides.ctx = 0;
    try t.expectEqual(@as(u32, 0), manualContext(&cfg));
}

test "contextKvHold names max_kv_tokens only when it holds the model's window" {
    var cfg: model_mod.ModelConfig = .{};
    cfg.max_position_embeddings = 4096;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
    cfg.max_kv_tokens = 64;
    try testing.expectEqual(@as(u64, 64), contextKvHold(&cfg));
    cfg.max_kv_tokens = 8192;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
}

test "an explicit --ctx-size keeps the load-time context byte-identical" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const per_tok: u64 = 20_736;
    try t.expectEqual(@as(u32, 1_048_576), resolvedContextForLoad(1_048_576, 0, 0, 0, 99_000 * MiB, 99_000 * MiB, per_tok, 262_144, 0));
    try t.expectEqual(@as(u32, 262_144), resolvedContextForLoad(0, 262_144, 0, 0, 99_000 * MiB, 0, per_tok, 1_048_576, 0));
}

test "safeAutoContext leaves headroom below the memory ceiling and rounds to 1024" {
    // The raw ceiling is the largest context that FITS. Running at exactly that
    // leaves nothing for the prefix cache to grow into, a second model, or
    // another app — so admit only `auto_ctx_safety_pct` of it.
    try testing.expectEqual(@as(u32, 88064), safeAutoContext(94729)); // 93% = 88098 -> 1024-floor
    try testing.expectEqual(@as(u32, 29696), safeAutoContext(32768)); // 93% = 30474 -> 1024-floor
    // Never rounds down to zero on a tiny ceiling.
    try testing.expect(safeAutoContext(1000) > 0);
    try testing.expect(safeAutoContext(1) > 0);
    // Monotonic, and always strictly inside the ceiling for real-sized contexts.
    var prev: u32 = 0;
    for ([_]u32{ 4096, 8192, 16384, 32768, 65536, 94729, 262144 }) |raw| {
        const got = safeAutoContext(raw);
        try testing.expect(got <= raw);
        try testing.expect(got >= prev);
        prev = got;
    }
}

test "safeContextForBudget reserves the hot-cache budget (2026-06-19 OOM regression)" {
    const GB: u64 = 1 << 30;
    // A footprint that OOM'd a 16 GB Mac: 32 layers, 4 kv heads, head_dim 256.
    const kv_per_tok: u64 = 32 * 2 * 4 * 256 * 2; // 131072
    const work_per_tok: u64 = 8 * 9216 * 2; //        147456
    const per_tok: u64 = kv_per_tok + work_per_tok;

    // Mid-session: ~6 GB resident (model + a partly-filled hot cache), 2 GB cache cap.
    const ws: u64 = 12 * GB; // ~Metal recommended working set on a 16 GB Mac
    const active: u64 = 6 * GB;
    const cache: u64 = 2 * GB;

    const with_reserve = safeContextForBudget(ws, active, cache, per_tok, 0);
    const without_reserve = safeContextForBudget(ws, active, 0, per_tok, 0);

    // The whole point of the fix: subtracting the hot-cache budget shrinks the
    // reported context so it still fits once the cache fills (it didn't before
    // — auto-ctx was computed against an empty cache and later collided with it).
    try testing.expect(with_reserve < without_reserve);
    // Still usable, never floored to nothing.
    try testing.expect(with_reserve > 1024);
}

test "auto-context tightens under external memory pressure vs the pre-fix static ceiling (#64)" {
    const GB: u64 = 1 << 30;
    // A 35B-A3B MoE footprint (per-token KV + working envelope).
    const per_tok: u64 = 328 * 1024;
    const static_max: u64 = 115 * GB;
    const active: u64 = 26 * GB;
    const mlx_cache: u64 = 4 * GB;
    const hot_cache_reserve: u64 = 2 * GB;
    const max_pos: u32 = 262144;

    // Pre-fix behaviour: budget straight against the static device max, blind to
    // free RAM — the exact code path that OOM'd #64.
    const prefix_ctx = safeContextForBudget(static_max, active, hot_cache_reserve, per_tok, max_pos);

    // Post-fix, idle (~84 GB free): ceiling ≈ static max ⇒ context essentially unchanged.
    const idle_ceiling = bills_machine.physicalMemoryCeiling(static_max, active + mlx_cache, 84 * GB);
    const idle_ctx = safeContextForBudget(idle_ceiling, active, hot_cache_reserve, per_tok, max_pos);
    try testing.expect(idle_ctx >= prefix_ctx * 9 / 10); // within 10% of the old generous value

    // Post-fix, docker holds ~45 GB (~35 GB free): ceiling collapses, so the safe
    // context is far smaller than the pre-fix static-max computation would allow.
    const busy_ceiling = bills_machine.physicalMemoryCeiling(static_max, active + mlx_cache, 35 * GB);
    const busy_ctx = safeContextForBudget(busy_ceiling, active, hot_cache_reserve, per_tok, max_pos);
    try testing.expect(busy_ctx < prefix_ctx / 2);
    try testing.expect(busy_ctx > 1024); // still usable, never floored to nothing
}

test "safeContextForBudget floors when memory is exhausted and caps at max_pos" {
    const GB: u64 = 1 << 30;
    const per_tok: u64 = 278528;
    // working set already below what's resident → no room → minimum floor.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(4 * GB, 5 * GB, 0, per_tok, 0));
    // active + reserve exceeds the ceiling → floor.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(8 * GB, 6 * GB, 4 * GB, per_tok, 0));
    // Plenty of memory, but capped at the model's max position embeddings.
    try testing.expectEqual(@as(u32, 4096), safeContextForBudget(256 * GB, 0, 0, per_tok, 4096));
    // Degenerate per_tok never divides by zero.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(8 * GB, 0, 0, 0, 0));
}

test "kvBytesPerTokenAtBits: the KV bill follows the CONFIGURED quant width" {
    const t = std.testing;
    // Dense: 16 caching layers x 4 kv heads x 256 head_dim x (K+V) x 2 B.
    const dense: u64 = 16 * 4 * 256 * 2 * 2; // 65536

    // Dense/off bills fp16 verbatim — no change for anyone not using --kv-quant.
    try t.expectEqual(dense, kvBytesPerTokenAtBits(dense, 16));
    try t.expectEqual(dense, kvBytesPerTokenAtBits(dense, 32));

    // Quantized widths carry the group scale/bias overhead (+0.5 bit/elem), the
    // SAME expression prefillMemoryNeeded bills — the sizer and the admission
    // guard must not disagree about what one token costs.
    try t.expectEqual(dense * 9 / 32, kvBytesPerTokenAtBits(dense, 4)); // 18432
    try t.expectEqual(dense * 13 / 32, kvBytesPerTokenAtBits(dense, 6));
    try t.expectEqual(dense * 17 / 32, kvBytesPerTokenAtBits(dense, 8));
    // The bill is what the cache stores: `bits` per element plus a bf16 scale and bias per group of 64.
    for ([_]u64{ 4, 6, 8 }) |bits| {
        const elems = dense / 2;
        try t.expectEqual(elems * bits / 8 + elems / 64 * 4, kvBytesPerTokenAtBits(dense, bits));
    }
    // 4-bit is what makes the 16 GB tier reachable: under a third of dense.
    try t.expect(kvBytesPerTokenAtBits(dense, 4) * 3 < dense);
}

test "prefix cache defaults: no RAM retention, an unnamed SSD tier on" {
    const cfg = model_mod.ModelConfig{};
    try testing.expect(!ramTierOn(&cfg));
    try testing.expectEqual(@as(u64, 0), resolvedPrefixCacheMemFor(&cfg));
    try testing.expect(ramAskFor(&cfg).source == .default and diskAskFor(&cfg).source == .default);
    try testing.expectEqual(disk_placement.DEFAULT_DISK_CAP, diskAskFor(&cfg).bytes);
}

test "ssdFirstPrefixCacheMem: the active session's KV is billed ONCE and is the floor" {
    const t = std.testing;
    const GB: u64 = 1 << 30;
    // The 1M qwen4 case: 107.5 GB ceiling, ~70 GB weights, ~24 GB of 1M-ctx KV, ~3 GB reserve.
    const ceiling: u64 = 107 * GB;
    const weights: u64 = 70 * GB;
    const ctx_kv: u64 = 24 * GB;
    const transient: u64 = 3 * GB;

    // RAM-first clamps the cache to the leftover: less than half an entry.
    const ram_first = clampedPrefixCacheMem(0, ceiling, weights, ctx_kv, transient);
    try t.expect(ram_first < ctx_kv);

    // SSD-first floors at one entry and hands `--prefix-cache-mem` to idle entries on top.
    try t.expectEqual(ctx_kv, ssdFirstPrefixCacheMem(0, ceiling, weights, ctx_kv, transient));
    try t.expectEqual(ctx_kv + 4 * GB, ssdFirstPrefixCacheMem(4 * GB, ceiling, weights, ctx_kv, transient));
    const huge = ssdFirstPrefixCacheMem(500 * GB, ceiling, weights, ctx_kv, transient);
    try t.expectEqual(ctx_kv + (ceiling - weights - ctx_kv - transient), huge);
    try t.expectEqual(ctx_kv, ssdFirstPrefixCacheMem(8 * GB, 80 * GB, weights, ctx_kv, transient));
    try t.expect(ssdFirstPrefixCacheMem(0, 0, 0, 0, 0) >= 1);
}

test "resolvedContextForLoad: an auto boot bills the session it will serve, not the placeholder" {
    // On an auto boot the effective-context accessor answered a 1024-token placeholder during the load.
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    // This box: ~28,909 MiB after the weights, 20,736 B/token at 1M/kv8, ~3 GiB transient.
    const per_tok: u64 = 20_736;
    const active: u64 = 70_000 * MiB;
    const ceiling: u64 = active + 28_909 * MiB;
    const transient: u64 = 3 * 1024 * MiB;
    const cap: u32 = 1_048_576;

    // Auto boot, nothing pinned: the session is what the machine can serve. `cache_reserve = 0`
    // is a test isolation.
    const auto = resolvedContextForLoad(0, 0, ceiling, active, 0, transient, per_tok, cap, 0);
    try t.expect(auto > 100_000);
    try t.expect(auto <= cap);

    // The placeholder bills ~26 MB of session and hands the idle allowance almost the whole machine.
    const placeholder_kv: u64 = per_tok * 1024;
    const real_kv: u64 = per_tok * auto;
    try t.expect(placeholder_kv < 30 * MiB);
    try t.expect(real_kv > 100 * placeholder_kv);
    const ask: u64 = 24 * 1024 * MiB;
    const bogus = ssdFirstPrefixCacheMem(ask, ceiling, active, placeholder_kv, transient);
    const fixed = ssdFirstPrefixCacheMem(ask, ceiling, active, real_kv, transient);
    try t.expect(bogus -| placeholder_kv == ask);
    // Under the real session bill the same ask is clamped to what is left after the weights, one
    // session and the transient (the helper's own contract, not a hand-picked byte count).
    const idle_headroom: u64 = ceiling - (active + real_kv + transient);
    try t.expectEqual(real_kv + idle_headroom, fixed);
    try t.expect(fixed -| real_kv < ask);
    try t.expect(fixed -| real_kv < (bogus -| placeholder_kv) / 2);

    // An explicit --ctx-size wins outright, and a pinned context is used as-is.
    try t.expectEqual(@as(u32, 262_144), resolvedContextForLoad(262_144, 0, ceiling, active, 0, transient, per_tok, cap, 0));
    try t.expectEqual(@as(u32, 131_072), resolvedContextForLoad(0, 131_072, ceiling, active, 0, transient, per_tok, cap, 0));
    try t.expectEqual(cap, resolvedContextForLoad(0, 0, active + 900_000 * MiB, active, 0, transient, per_tok, cap, 0));
}

test "resolvedPrefixCacheMemFor: RAM-off bills zero despite a configured disk tier" {
    var cfg = model_mod.ModelConfig{};
    cfg.prefix_cache.stamped = true;
    cfg.prefix_cache.plan = .{
        .disk = .{ .mode = .cap, .bytes = 20 << 30, .source = .model_key },
        .ram = .{ .enabled = false, .bytes = 0, .source = .default },
    };
    try testing.expectEqual(@as(u64, 0), resolvedPrefixCacheMemFor(&cfg));
    cfg.prefix_cache.plan.ram = .{ .enabled = true, .bytes = 4 << 30, .source = .model_key };
    try testing.expectEqual(@as(u64, 4 << 30), resolvedPrefixCacheMemFor(&cfg));
    cfg.prefix_cache.setResolvedRamBytes(2 << 30);
    try testing.expectEqual(@as(u64, 2 << 30), resolvedPrefixCacheMemFor(&cfg));
}

test "auto context on a room of about 1.8 GB neither advertises a few tokens nor lets the cache reserve eat it" {
    const GiB: u64 = 1 << 30;
    const per_tok: u64 = 278528;
    const room: u64 = GiB * 18 / 10;
    // The 2 GiB cache reserve alone exceeds the room: the context, not the cache, gets the half.
    const share = ctxCacheShare(room + 5 * GiB, 5 * GiB, 2 * GiB);
    try testing.expectEqual(room / 2, share);
    try testing.expectEqual(@as(u64, GiB), ctxCacheShare(64 * GiB, 5 * GiB, GiB));
    const auto = resolvedContextForLoad(0, 0, room + 5 * GiB, 5 * GiB, share, 0, per_tok, 0, 0);
    try testing.expectEqual(@as(u32, 2048), auto);
    // A room that fits a few tokens past the reserve floors at 1024 instead of advertising them.
    try testing.expectEqual(@as(u32, 1024), safeContextForBudget(2 * GiB + 100 * (1 << 20), 0, 2 * GiB, per_tok, 0));
}

test "residentWeightBytes: a boot entry without a disk hint reports its measured shards" {
    const gib: u64 = 1 << 30;
    try testing.expectEqual(64 * gib, residentWeightBytes(null, null, 64 * gib, 48, 2560));
    try testing.expectEqual(@as(u64, 97) * gib, residentWeightBytes(97 * gib, 64 * gib, 64 * gib, 48, 2560));
    try testing.expectEqual(@as(u64, 5), residentWeightBytes(null, 5, 64 * gib, 48, 2560));
    try testing.expectEqual(@as(u64, 48 * 2560 * 16), residentWeightBytes(null, null, 0, 48, 2560));
}

test "bf16 streaming registry gate uses resident plan not checkpoint disk size" {
    try testing.expectEqual(@as(u64, 81), expertStreamingGateBytes(10, 60, 5, 6));
    try testing.expect(expertStreamingGateBytes(15_000_000_000, 60_000_000_000, 5_033_164_800, 536_870_912) < 360_000_000_000);
}

test "the eviction gate bills weights plus 10% headroom" {
    try testing.expectEqual(@as(u64, 1100), gateEstimateBytes(1000, 0, 0));
    try testing.expectEqual(@as(u64, 0), gateEstimateBytes(0, 0, 0));
    // No bytes_on_disk → the layers × hidden × 16 fallback.
    const fallback: u64 = 32 * 4096 * 16;
    try testing.expectEqual(fallback + fallback / 10, gateEstimateBytes(null, 32, 4096));
}

test "contextKvHold names max_kv_tokens when the context is the cap with its auto-context safety margin" {
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 4096 };
    cfg.max_kv_tokens = 64;
    cfg.pinned_context = safeAutoContext(64);
    try testing.expect(cfg.pinned_context < 64);
    try testing.expectEqual(@as(u64, 64), contextKvHold(&cfg));
    cfg.max_kv_tokens = 100_000;
    cfg.max_position_embeddings = 1_048_576;
    cfg.pinned_context = safeAutoContext(100_000);
    try testing.expectEqual(@as(u64, 100_000), contextKvHold(&cfg));
}

test "contextKvHold names max_kv_tokens only when the cap holds the context" {
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 1_048_576 };
    cfg.max_kv_tokens = 4096;
    cfg.pinned_context = 4096;
    try testing.expectEqual(@as(u64, 4096), contextKvHold(&cfg));
    // Memory admitted less than the cap: raising the cap cannot help.
    cfg.pinned_context = 2048;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
    // A cap at the model's own window holds nothing below it.
    cfg.max_kv_tokens = 1_048_576;
    cfg.pinned_context = 1_048_576;
    try testing.expectEqual(@as(u64, 0), contextKvHold(&cfg));
}

test "a streamed Flash-Next load bills no expert fill peak; MiMo and GLM keep theirs" {
    try test_note.needArchs(&.{"qwen4"});
    const fill: u64 = 1_848_000_000;
    const qwen = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    const mimo = model_mod.ModelConfig{ .model_type = "mimo_v2", .expert_streaming = true };
    const glm = model_mod.ModelConfig{ .model_type = "glm5_next", .expert_streaming = true };
    try testing.expectEqual(@as(u64, 0), billedFillPeakBytes(&qwen, fill));
    try testing.expectEqual(fill, billedFillPeakBytes(&mimo, fill));
    try testing.expectEqual(fill, billedFillPeakBytes(&glm, fill));
}

test "a streamed Hy4-Flash load fills preallocated slabs in place: zero fill peak, loadStagingBytes bills workspace only" {
    try test_note.needArchs(&.{"hy4flash"});
    const fill: u64 = 3_500_000_000;
    const workspace: u64 = 1_821_392_896;
    const hy4 = model_mod.ModelConfig{ .model_type = "hy_v4_flash", .expert_streaming = true };
    try testing.expectEqual(@as(u64, 0), billedFillPeakBytes(&hy4, fill));
    // Served Hy4 routes within its cache (no union workspace -> 0 or tiny union_meta_bytes);
    // offline layer-major capture disables union_within_cache and bills its union workspace once.
    try testing.expectEqual(@as(u64, 0), loadStagingBytes(&hy4, billedFillPeakBytes(&hy4, fill), 0));
    try testing.expectEqual(workspace, loadStagingBytes(&hy4, billedFillPeakBytes(&hy4, fill), workspace));
    // Non-in-place archs keep their fill peak unchanged.
    const mimo = model_mod.ModelConfig{ .model_type = "mimo_v2", .expert_streaming = true };
    const glm = model_mod.ModelConfig{ .model_type = "glm5_next", .expert_streaming = true };
    try testing.expectEqual(fill, billedFillPeakBytes(&mimo, fill));
    try testing.expectEqual(fill, loadStagingBytes(&mimo, billedFillPeakBytes(&mimo, fill), workspace));
    try testing.expectEqual(fill, billedFillPeakBytes(&glm, fill));
    try testing.expectEqual(fill, loadStagingBytes(&glm, billedFillPeakBytes(&glm, fill), workspace));
}

test "a streamed Step-5 load fills preallocated slabs in place: zero fill peak, loadStagingBytes bills workspace only" {
    try test_note.needArchs(&.{"step5"});
    const fill: u64 = 3_500_000_000;
    const workspace: u64 = 1_821_392_896;
    const step5 = model_mod.ModelConfig{ .model_type = "step5_vl", .expert_streaming = true };
    try testing.expect(arch_config.fact(&step5, "fills_slabs_in_place"));
    try testing.expectEqual(@as(u64, 0), billedFillPeakBytes(&step5, fill));
    try testing.expectEqual(@as(u64, 0), loadStagingBytes(&step5, billedFillPeakBytes(&step5, fill), 0));
    try testing.expectEqual(workspace, loadStagingBytes(&step5, billedFillPeakBytes(&step5, fill), workspace));
}

test "settings precedence: a prefix-cache number the operator named is used as given" {
    const config = model_mod.ModelConfig{};
    const default = launch_state.PREFIX_CACHE_MEM_DEFAULT;
    try testing.expectEqual(default * 4, defaultPrefixCacheAsk(default, false, default * 4));
    try testing.expectEqual(default, defaultPrefixCacheAsk(default, true, default * 4));
    try testing.expectEqual(default * 2, defaultPrefixCacheAsk(default * 2, false, default * 4));
    try testing.expectEqual(default, defaultPrefixCacheAskFor(&config, default, true, default * 4));
}

test "settings precedence: the SSD ask names who set it" {
    const saved_flag = launch_state.prefix_cache_disk_flag;
    const saved_srv = launch_state.serverDiskCacheGb();
    defer {
        launch_state.prefix_cache_disk_flag = saved_flag;
        launch_state.setServerDiskCacheGb(saved_srv);
    }
    launch_state.prefix_cache_disk_flag = null;
    launch_state.setServerDiskCacheGb(null);
    const bare = model_mod.ModelConfig{};
    const def = diskAskFor(&bare);
    try testing.expectEqual(disk_placement.DEFAULT_DISK_CAP, def.bytes);
    try testing.expect(!def.explicit());
    try testing.expectEqualStrings("default", def.sourceName());

    launch_state.setServerDiskCacheGb(40);
    const srv = diskAskFor(&bare);
    try testing.expectEqual(@as(u64, 40) << 30, srv.bytes);
    try testing.expect(srv.explicit());
    try testing.expectEqualStrings("model-settings.json", srv.sourceName());

    const per_model = model_mod.ModelConfig{ .overrides = .{ .prefix_cache_disk_gb = 12 } };
    const mk = diskAskFor(&per_model);
    try testing.expectEqual(@as(u64, 12) << 30, mk.bytes);
    try testing.expect(mk.explicit());
    try testing.expectEqualStrings("model-settings.json", mk.sourceName());

    launch_state.prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 40 << 30, .source = .flag };
    const fl = diskAskFor(&per_model);
    try testing.expectEqual(@as(u64, 40) << 30, fl.bytes);
    try testing.expect(fl.explicit());
    try testing.expectEqualStrings("--prefix-cache-disk", fl.sourceName());
}

test "prefillFfnWidth: a declared MoE width beats the struct default, which is only a fallback" {
    const t = std.testing;
    // DSV4's config ships NO intermediate_size at all, so the struct default
    // (15360) was billed as though declared. The width the config DOES state is
    // top_k(6) x moe_intermediate(2048) — a chunk gathers that many expert rows
    // per token, so billing the bare 2048 would UNDER-bill 3x, and under-
    // billing ends in an uncatchable Metal OOM rather than a 400.
    var moe = model_mod.ModelConfig{};
    moe.intermediate_size = 15360; // struct default, never seen in the JSON
    moe.intermediate_size_declared = false;
    moe.moe_intermediate_size = 2048;
    moe.num_experts_per_tok = 6;
    moe.shared_expert_intermediate_size = 0;
    try t.expectEqual(@as(u64, 12288), prefillFfnWidth(&moe));

    // The shared expert runs on every token too, so it adds rather than maxes.
    var shared = moe;
    shared.shared_expert_intermediate_size = 1024;
    try t.expectEqual(@as(u64, 13312), prefillFfnWidth(&shared));

    // A dense checkpoint is unaffected: no MoE width, declared ffn wins.
    var dense = model_mod.ModelConfig{};
    dense.intermediate_size = 13312;
    dense.intermediate_size_declared = true;
    dense.moe_intermediate_size = 0;
    dense.num_experts_per_tok = 0;
    try t.expectEqual(@as(u64, 13312), prefillFfnWidth(&dense));

    // A checkpoint that DECLARES a dense ffn keeps the conservative @max — a
    // hybrid with dense layers really does run the wider one.
    var declared = moe;
    declared.intermediate_size_declared = true;
    try t.expectEqual(@as(u64, 15360), prefillFfnWidth(&declared));

    // Declares nothing: the struct default is all we have, so it still wins.
    var bare = model_mod.ModelConfig{};
    bare.intermediate_size = 15360;
    bare.intermediate_size_declared = false;
    bare.moe_intermediate_size = 0;
    bare.shared_expert_intermediate_size = 0;
    try t.expectEqual(@as(u64, 15360), prefillFfnWidth(&bare));
}

test "a takeover's warm credit is the capacity it writes in place, up to the reservation, and a share's is none" {
    const t = std.testing;
    // The taken buffers hold the last turn's reservation past the rows this prompt shares: none of it is asked again.
    const taken = WarmPrefix{ .matched_tokens = 2_985, .capacity_tokens = 3_840, .will_donate = true };
    try t.expectEqual(@as(u64, 3_840), taken.creditedRows(4_096));
    // A reservation inside the buffers is the whole credit.
    try t.expectEqual(@as(u64, 3_500), taken.creditedRows(3_500));
    const shared = WarmPrefix{ .matched_tokens = 2_985, .capacity_tokens = 3_840, .will_donate = false };
    try t.expectEqual(@as(u64, 0), shared.creditedRows(4_096));
    const cold = WarmPrefix{ .matched_tokens = 0, .capacity_tokens = 3_840, .will_donate = true };
    try t.expectEqual(@as(u64, 0), cold.creditedRows(4_096));
}

test "BILL_MARGIN_BYTES stays unified with bills_machine.DEFAULT_BILL_MARGIN_BYTES and pooledCacheBytes covers pool size classes" {
    try testing.expectEqual(bills_machine.DEFAULT_BILL_MARGIN_BYTES, BILL_MARGIN_BYTES);

    var cooler_cfg = model_mod.ModelConfig{ .model_type = "hy_v4_flash" };
    cooler_side.forTest(&cooler_cfg, true);
    var mlx_cfg = model_mod.ModelConfig{ .model_type = "qwen3_moe" };
    cooler_side.forTest(&mlx_cfg, false);

    try testing.expectEqual(@as(u64, 0), pooledCacheBytes(&cooler_cfg, 0));
    try testing.expectEqual(@as(u64, 0), pooledCacheBytes(&mlx_cfg, 0));

    // Sub-256 KiB Cooler buffers must never under-bill their actual 16 KiB-paged pool size class, while
    // large/multi-buffer totals retain their +1/16 headroom and MLX bills remain exact.
    const samples = [_]u64{
        1,
        1024,
        15_419,
        15_420,
        16_383,
        16_384,
        16_385,
        66_560,
        131_072,
        131_073,
        262_143,
        262_144,
        262_145,
        1 << 20,
        32 << 20,
    };
    var prev: u64 = 0;
    for (samples) |bytes| {
        const billed = pooledCacheBytes(&cooler_cfg, bytes);
        const class_bytes: u64 = pool_class.poolBytes(@intCast(bytes));
        try testing.expect(billed >= class_bytes);
        try testing.expect(billed >= bytes +| bytes / 16);
        try testing.expect(billed >= prev);
        prev = billed;
        try testing.expectEqual(bytes, pooledCacheBytes(&mlx_cfg, bytes));
    }
    try testing.expectEqual(@as(u64, 16_384), pooledCacheBytes(&cooler_cfg, 1));
    try testing.expectEqual(@as(u64, 81_920), pooledCacheBytes(&cooler_cfg, 66_560));
    try testing.expectEqual(@as(u64, (32 << 20) + ((32 << 20) / 16)), pooledCacheBytes(&cooler_cfg, 32 << 20));
    try testing.expectEqual(std.math.maxInt(u64), pooledCacheBytes(&cooler_cfg, std.math.maxInt(u64)));
}

test "R4M-11a/b: memoryContextForMargined clamps to maxInt(u32) and contextForBudget avoids u64 overflow" {
    try testing.expectEqual(std.math.maxInt(u32), memoryContextForMargined(4_000_000_000));
    try testing.expectEqual(std.math.maxInt(u32), memoryContextForMargined(std.math.maxInt(u32)));

    const ctx = contextForBudget(std.math.maxInt(u64), 1024, 0, 16);
    const expected: u64 = @intCast(((@as(u128, std.math.maxInt(u64) - 1024) * 4 / 5) * 4 / 5) / 16);
    try testing.expectEqual(expected, ctx);
    try testing.expect(ctx > 0);
}

test "R5B-06: memoryContextForMargined satisfies safeAutoContext(memoryContextForMargined(target)) >= target" {
    const targets = [_]u32{ 0, 1, 512, 1023, 1024, 1025, 2049, 4097, 65_537, 131_073, 262_145, 1_000_000 };
    for (targets) |target| {
        const raw = memoryContextForMargined(target);
        const margined = safeAutoContext(raw);
        try testing.expect(margined >= target);
        if (target > 1 and raw > 0) {
            try testing.expect(safeAutoContext(raw - 1) < target);
        }
    }
}

test "bills policy: staticLedgerSsdIdleMem honors requested RAM under SSD-first and zeroes when disk is off or RAM-first" {
    try test_note.needArchs(&.{"qwen4"});
    const saved_over = prefix_cache_mod.ssd_first_override;
    defer prefix_cache_mod.ssd_first_override = saved_over;
    prefix_cache_mod.ssd_first_override = true;

    const ask: u64 = 4 * 1024 * 1024 * 1024;
    const disk_on: DiskAsk = .{ .mode = .cap, .bytes = 20 * 1024 * 1024 * 1024, .source = .flag };
    const disk_off: DiskAsk = .{ .mode = .off, .bytes = 0, .source = .flag };
    const ram_on: RamAsk = .{ .enabled = true, .bytes = ask, .source = .flag };
    const ram_off: RamAsk = .{ .enabled = false, .bytes = 0, .source = .default };

    // SSD-first capable arch (qwen4_exp) with disk on + RAM on -> idle allowance equals requested.
    var qwen = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    qwen.prefix_cache.stamped = true;
    qwen.prefix_cache.plan = .{ .disk = disk_on, .ram = ram_on };
    qwen.prefix_cache.setDiskAsk(disk_on);
    try testing.expectEqual(ask, staticLedgerSsdIdleMem(&qwen, ask));

    // Disk declined -> 0 until re-armed.
    qwen.prefix_cache.setDiskDeclined(true);
    try testing.expectEqual(@as(u64, 0), staticLedgerSsdIdleMem(&qwen, ask));
    qwen.prefix_cache.setDiskDeclined(false);
    try testing.expectEqual(ask, staticLedgerSsdIdleMem(&qwen, ask));

    // Disk explicitly off -> 0.
    qwen.prefix_cache.plan.disk = disk_off;
    qwen.prefix_cache.setDiskAsk(disk_off);
    try testing.expectEqual(@as(u64, 0), staticLedgerSsdIdleMem(&qwen, ask));

    // RAM explicitly off (SSD-only, requested == 0) -> 0.
    qwen.prefix_cache.plan = .{ .disk = disk_on, .ram = ram_off };
    qwen.prefix_cache.setDiskAsk(disk_on);
    try testing.expectEqual(@as(u64, 0), staticLedgerSsdIdleMem(&qwen, 0));

    // Non-SSD-first arch (RAM-first) with disk on + RAM on -> 0.
    var dense = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    dense.prefix_cache.stamped = true;
    dense.prefix_cache.plan = .{ .disk = disk_on, .ram = ram_on };
    dense.prefix_cache.setDiskAsk(disk_on);
    try testing.expectEqual(@as(u64, 0), staticLedgerSsdIdleMem(&dense, ask));

    // Global SSD-first kill switch off -> 0 even on qwen4_exp.
    prefix_cache_mod.ssd_first_override = false;
    qwen.prefix_cache.plan = .{ .disk = disk_on, .ram = ram_on };
    try testing.expectEqual(@as(u64, 0), staticLedgerSsdIdleMem(&qwen, ask));
}
