//! Top-level billing, request admission, and load-preflight orchestration surface (host tier).
//! Delegates pure policy and static-bill ledger / context / request planning downward into
//! acyclic leaves:
//!   Rank 0: `ledger.zig`, `residency.zig` (pure std-only leaves)
//!   Rank 1: `machine.zig`  (machine ceilings, readings, settle waits)
//!   Rank 2: `refusal.zig`  (memory formatting & refusal texts)
//!   Rank 3: `policy.zig`   (hot-cache, SSD-first, transient/warm & load-sizing policy)
//!   Rank 4: `ledger_plan.zig` (static-bill ledger sizing, context resolution, request bills & chunk planner)
const std = @import("std");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const disk_placement = @import("../disk_placement_client.zig");
const services_mod = @import("../scheduler/services.zig");
const control_plane = @import("../scheduler/control_plane.zig");
const model_registry_mod = @import("../model_registry.zig");
const mtp_plan = @import("../mtp_plan.zig");
const prefill_plan = @import("../prefill_plan.zig");
const gpu_mem = @import("../gpu_mem.zig");
const launch_state = @import("../runtime_state.zig");
const bills_machine = @import("machine.zig");
const bills_refusal = @import("refusal.zig");
const bills_policy = @import("policy.zig");
const bills_ledger = @import("ledger_plan.zig");
const bills_warm = @import("warm.zig");
const ledger_mod = @import("ledger.zig");
const billing_types = @import("types.zig");
const split = @import("../unit_split.zig");
const engine_call = @import("engine_call.zig");

pub const warmRequestBill = bills_warm.warmRequestBill;
pub const WarmChunkPick = bills_warm.WarmChunkPick;
pub const resolveWarmChunk = bills_warm.resolveWarmChunk;

/// Freeze this model's auto-context at load time. Idempotent; a no-op (and
/// never a write) when `--ctx-size` pinned it explicitly. Returns the value
/// `getEffectiveContextLength` will report from now on.
///
/// Called once per model, at startup for the `--model` primary and right after
/// an on-demand load. The advertised context must not drift: agent CLIs read it
/// once (pi/opencode never re-read `/v1/models`) and budget their own
/// `max_tokens` against it for the rest of the session.
pub fn pinAutoContext(config: *model_mod.ModelConfig) u32 {
    if (comptime split.call_model_load_billing_extern) return engine_call.billingPinAutoContext(config);
    return pinAutoContextImpl(config);
}

pub fn pinAutoContextImpl(config: *model_mod.ModelConfig) u32 {
    // Order is load-bearing: the sizer bills THIS chunk's transient reserve and
    // the admission guard bills the same frozen value, so the width has to be
    // resolved before any context is computed from it. Pinned even under an
    // explicit `--ctx-size`, because the guard reads it on every request.
    _ = bills_ledger.pinPrefillChunk(config);
    if (bills_policy.manualContext(config) > 0) return bills_policy.manualContext(config);
    if (config.pinned_context == 0) {
        config.pinned_context = bills_ledger.autoContextFor(config);
        const want = config.defaultContext();
        if (want > 0 and config.pinned_context < want)
            log.warn("[context] this Mac's memory bill admits {d} tokens, below the {d} the model defaults to; serving {d}\n", .{ bills_ledger.computeMemoryContext(config), want, config.pinned_context })
        else if (config.pinned_context < bills_policy.MIN_USEFUL_AUTO_CONTEXT)
            log.warn("[context] this Mac's memory bill admits only {d} tokens; serving {d}. Free GPU memory or check iogpu.wired_limit_mb\n", .{ bills_ledger.computeMemoryContext(config), config.pinned_context });
    }
    return config.pinned_context;
}

/// What a request at the model's default context bills beside the ssd budget with its prefill borrowed from the decoder
/// pools (`dsv41-memory`): the state, the restore points in flight and a decode block's working set.
pub fn defaultRequestBill(config: *const model_mod.ModelConfig) u64 {
    if (bills_ledger.ledgerRequestBeforeLoad(config, config.defaultContext())) |bill| return bill;
    var probe = config.*;
    probe.expert_streaming = false;
    probe.expert_borrow_bytes = std.math.maxInt(u64) / 2;
    return bills_ledger.prefillNeededAtChunk(&probe, config.defaultContext(), 0, 16, bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1], .{});
}

/// Whether a refusal can name the max_tokens and the context that fit: the resident Sushi EXL3 bill, or an arch's own
/// request bill (`requestBill`), each priced by `prefillNeededAtChunk` at any prompt and reply.
fn refusalNamesFigures(config: *const model_mod.ModelConfig) bool {
    return model_weights.usesSushiQuantMemoryBill(config) or archBillsRequest(config);
}

/// Whether the arch prices its own request (`requestBill`): its bill is not the generic one's two phases (`requestPhasesFor`).
pub fn archBillsRequest(config: *const model_mod.ModelConfig) bool {
    return bills_policy.billingOf(config).request_bill != null;
}

pub fn requestContextRefusal(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv: trunk.KVQuantConfig, bill: AdmissionBill, warm: bills_policy.WarmPrefix) ?model_registry_mod.MemoryContextRefusal {
    if (comptime split.call_model_load_billing_extern) return engine_call.billingRequestContextRefusal(config, prompt_len, max_tokens, kv, bill, warm);
    return requestContextRefusalImpl(config, prompt_len, max_tokens, kv, bill, warm);
}

pub fn requestContextRefusalImpl(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv: trunk.KVQuantConfig, bill: AdmissionBill, warm: bills_policy.WarmPrefix) ?model_registry_mod.MemoryContextRefusal {
    if (!refusalNamesFigures(config)) return null;
    const bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    const budget = bill.available +| bill.evictionCredit();
    const ctx = bills_ledger.getEffectiveContextLength(config);
    const room: u32 = @intCast(@min(ctx -| @as(u64, @intCast(prompt_len)), std.math.maxInt(u32)));
    // With this prompt the maximum context is the prompt and the longest reply that fits, priced as the request it
    // names; a prompt that does not fit alone is told the longest prompt that does.
    const prompt_fits = bills_ledger.prefillNeededAtChunk(config, prompt_len, 0, bits, bill.chunk, warm) <= budget;
    const reply = fittingMaxTokens(config, prompt_len, room, bits, bill.chunk, warm, budget);
    return .{
        .requested = @as(u64, @intCast(prompt_len)) +| @min(max_tokens, room),
        .maximum = if (prompt_fits) @intCast(prompt_len + reply) else bills_ledger.maxSushiContextAtWidth(config, bits, budget, bill.chunk, warm),
        .needed = bill.needed,
        .available = budget,
        .kv_bits = bits,
        .chunk = bill.chunk,
        .asked_max_tokens = max_tokens,
        .fitting_max_tokens = @min(reply, max_tokens),
        .smaller_pack = config.smaller_pack,
    };
}

/// The largest max_tokens up to `asked` whose bill fits `budget`; 0 when the prompt alone does not.
fn fittingMaxTokens(config: *const model_mod.ModelConfig, prompt_len: usize, asked: u32, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix, budget: u64) u32 {
    const Need = struct {
        config: *const model_mod.ModelConfig,
        prompt_len: usize,
        kv_bits: u64,
        chunk: u64,
        warm: bills_policy.WarmPrefix,
        pub fn at(n: @This(), max_tokens: u32) u64 {
            return bills_ledger.prefillNeededAtChunk(n.config, n.prompt_len, max_tokens, n.kv_bits, n.chunk, n.warm);
        }
    };
    return fittingMaxTokensBy(asked, budget, Need{ .config = config, .prompt_len = prompt_len, .kv_bits = kv_bits, .chunk = chunk, .warm = warm });
}

/// The refusal's text, whole: the caller frees it.
pub fn memoryContextRefusalMessage(allocator: std.mem.Allocator, refusal: model_registry_mod.MemoryContextRefusal) anyerror![]u8 {
    if (comptime split.call_model_load_billing_extern) return engine_call.billingMemoryContextRefusalMessage(allocator, refusal);
    return memoryContextRefusalMessageImpl(allocator, refusal);
}

pub fn memoryContextRefusalMessageImpl(allocator: std.mem.Allocator, refusal: model_registry_mod.MemoryContextRefusal) anyerror![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    try writeMemoryContextRefusal(&out.writer, refusal);
    return out.toOwnedSlice();
}

pub fn writeMemoryContextRefusal(w: *std.Io.Writer, refusal: model_registry_mod.MemoryContextRefusal) std.Io.Writer.Error!void {
    const u = bills_refusal.Mem.unitOf(refusal.needed, refusal.available);
    try w.print("Context {d} does not fit in GPU memory: the request needs {f} and {f} is available", .{ refusal.requested, bills_refusal.Mem.need(refusal.needed, u), bills_refusal.Mem.have(refusal.available, u) });
    if (refusal.fitting_max_tokens > 0) {
        try w.print(". max_tokens {d} fits (asked {d}); maximum context: {d} tokens.\nTo serve it:\n- Lower max_tokens to {d} or less.\n- Shorten the prompt.\n", .{ refusal.fitting_max_tokens, refusal.asked_max_tokens, refusal.maximum, refusal.fitting_max_tokens });
    } else {
        try w.print(", and the prompt alone does not fit.", .{});
        // A zero maximum is no advice: nothing this request can shed fits.
        if (refusal.maximum > 0) try w.print(" Maximum context: {d} tokens.\nTo serve it:\n- Shorten the prompt so that it and its reply fit in {d} tokens.\n", .{ refusal.maximum, refusal.maximum }) else try w.print("\nTo serve it:\n", .{});
    }
    try w.print("- Quit other apps or unload another model on the Models page, then retry.", .{});
    if (refusal.smaller_pack) try w.print("\n- Use a smaller pack of this model.", .{});
}

/// A load refuses by name when a GIVEN min is above what its memory sizes the chunk to: every request would price the
/// min's width and be refused, so the load would serve nothing. A static-bill load refuses at its own chunk fix.
pub fn refuseLoadChunkBelowMin(config: *const model_mod.ModelConfig) anyerror!void {
    if (config.static_prefill_chunk != 0) return;
    const b = bills_ledger.chunkBoundsOf(config);
    if (!b.min_given) return;
    const pick = bills_ledger.loadChunkWithin(b, bills_ledger.sizerPrefillChunkNow(config));
    switch (pick) {
        .chunk => {},
        .refused => |r| {
            var buf: [256]u8 = undefined;
            log.err("{s}\n", .{bills_ledger.chunkBelowMinLine(&buf, r.fits, r.min, b.min_from_file)});
            return error.PrefillChunkDoesNotFit;
        },
    }
}

pub const ArenaAt = bills_warm.ArenaAt;
pub const LedgerChoice = bills_warm.LedgerChoice;
pub const refuseStaticChunkBeforePlans = bills_warm.refuseStaticChunkBeforePlans;
pub const staticPrefillChunkLoadLine = bills_warm.staticPrefillChunkLoadLine;
pub const fixStaticPrefillChunk = bills_warm.fixStaticPrefillChunk;

/// `budget`: the room a request has beside the weights once they are resident (`model_load.preflightServing`).
pub fn loadServingBill(config: *const model_mod.ModelConfig, budget: u64) ?services_mod.LoadServingBill {
    if (!model_weights.usesSushiQuantMemoryBill(config)) return null;
    const context = bills_policy.manualContext(config);
    if (context == 0) return null;
    const bits = bills_policy.defaultKvBits(config);
    if (config.kv_offload_active) {
        const chunk = bills_ledger.sushiContextWidth(config, context);
        if (bills_ledger.ledgerTermsAt(config, bits, chunk)) |terms| {
            const fixed_beside = config.kv_offload_slab_bytes +| bills_policy.billMargin(config);
            const needed = fixed_beside +| terms.at(context);
            const room = budget -| fixed_beside;
            const cap = if (config.contextCap() > 0) config.contextCap() else std.math.maxInt(u32);
            const max_context: u32 = if (terms.per_token > 0)
                ledger_mod.contextFor(room, terms, cap)
            else if (room >= terms.at(context))
                cap
            else
                0;
            return .{
                .requested_context = context,
                .needed = needed,
                .max_context = max_context,
                .kv_bits = bits,
                .chunk = chunk,
            };
        }
    }
    const full = bills_ledger.sushiContextBytesAt(config, context, bits);
    return .{
        .requested_context = context,
        .needed = full.bytes,
        .max_context = bills_ledger.maxSushiContextForBudget(config, bits, budget),
        .kv_bits = bits,
        .chunk = full.chunk,
    };
}

/// The SSD-first arm of `prefixCacheMemForLoad`, gate and log included. Null when the arch
/// gate is off; the caller falls through to `clampedPrefixCacheMem`.
pub fn ssdFirstBudgetForLoad(
    config: *model_mod.ModelConfig,
    requested: u64,
    ceiling: u64,
    active_mem: usize,
    ctx_kv: u64,
    transient_reserve: u64,
    idle_out: *u64,
    quiet: bool,
) ?u64 {
    // The predicate, shared with the spill site: without a disk tier the mode's floor would be RAM the server cannot use.
    if (!bills_policy.ssdFirstActive(config, bills_policy.diskTierOn(config), bills_policy.ramTierOn(config))) return null;
    const budget = bills_policy.ssdFirstPrefixCacheMem(
        requested,
        ceiling,
        active_mem,
        ctx_kv,
        transient_reserve,
    );
    // Publish the cache's cost BEYOND the live session, not the whole budget: `budget` includes
    // `ctx_kv`, and `computeMemoryContext` subtracts the published figure, so publishing the
    // whole would bill the session twice and halve the auto-context.
    config.prefix_cache.setResolvedRamBytes(budget -| ctx_kv);
    // The idle allowance, handed to the cache for `spillIdleEntries` to enforce.
    idle_out.* = budget -| ctx_kv;
    // On this arch `--prefix-cache-mem` is the idle allowance, not the whole cache; say so once.
    if (quiet) return budget;
    log.info("[hot-cache] SSD-first budget {d} MB = one session at the working context ({d} MB) + {d} MB idle (--prefix-cache-mem {d} MB = the IDLE allowance on this arch; 0 = no idle entries)\n", .{
        budget >> 20,
        ctx_kv >> 20,
        (budget -| ctx_kv) >> 20,
        requested >> 20,
    });
    return budget;
}

/// `revise` marks a post-load re-clamp (#364): the cache's own resident bytes come off the
/// machine read so it never bills itself, and the budget lines stay quiet.
pub fn prefixCacheMemForLoad(config: *model_mod.ModelConfig, requested: u64, revise: control_plane.BudgetRevise, idle_out: *u64) u64 {
    // RAM-first default: no idle allowance. Written first so every early return carries it.
    idle_out.* = 0;
    var active_mem: usize = bills_machine.promisedActive(gpu_mem.activeBytes(), config);
    active_mem -|= @as(usize, @intCast(@min(revise.exclude_bytes, std.math.maxInt(usize))));
    const kv_bits: u64 = bills_policy.defaultKvBits(config);
    // A load on the ledger: what its RAM tier keeps is what the model parks on the ledger's lines, which admission
    // releases before a request that does not fit beside it (`static_bill.admit`); the ask stands as given.
    if (config.static_ledger != null) {
        idle_out.* = bills_policy.staticLedgerSsdIdleMem(config, requested);
        config.prefix_cache.setResolvedRamBytes(requested);
        return requested;
    }
    // Arch gate: the budget resolver changed three inputs at once (static ceiling, the
    // load-time context resolver, the floor-width reserve), all measured on qwen4_exp alone.
    // Ungated is the previous `prefixCacheMemForLoad`.
    if (!config.longCtxGated()) {
        const chunk: u64 = bills_ledger.pinPrefillChunk(config);
        const ctx_tokens: u64 = bills_ledger.getEffectiveContextLength(config);
        const ceiling = bills_policy.liveCeiling(config, active_mem);
        // `statePerTokenBilled` is 0 off qwen4_exp.
        const ctx_kv: u64 = (bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| bills_policy.statePerTokenBilled(config)) *|
            ctx_tokens +| bills_policy.slotRingBytes(config, kv_bits);
        // Context sizing and the chunk pin read the raw ask, so neither moves with this one.
        const one = bills_ledger.oneSessionFor(config, kv_bits, ceiling, active_mem, bills_policy.pageCacheClaims(), ctx_tokens, chunk);
        const ask = bills_policy.defaultPrefixCacheAskFor(config, requested, bills_policy.ramAskFor(config).explicit(), one.ask());
        const clamped = bills_policy.clampedPrefixCacheMem(
            ask,
            ceiling,
            active_mem,
            ctx_kv,
            bills_policy.prefillTransientReserve(config, kv_bits, chunk),
        );
        config.prefix_cache.setResolvedRamBytes(clamped);
        if (revise.quiet) return clamped;
        if (ask != requested) bills_policy.logOneSessionAsk(ask, ctx_tokens, one);
        if (ask > 0 and clamped < ask) {
            log.info("[hot-cache] budget clamped {d} -> {d} MB (weights + ctx KV + prefill reserve vs GPU ceiling)\n", .{ ask >> 20, clamped >> 20 });
        } else if (requested == 0) {
            log.info("[hot-cache] budget capped at {d} MB (no --prefix-cache-mem; weights + ctx KV + prefill reserve vs GPU ceiling)\n", .{clamped >> 20});
        }
        return clamped;
    }
    // SSD-first takes the budget before the RAM-first plan: its resident entry IS the live KV.
    const ssd_chunk: u64 = bills_ledger.pinPrefillChunk(config);
    const planning = bills_policy.effectiveCeilingForConfig(config, bills_machine.ceilingNow().planning());
    // Not `getEffectiveContextLength`: on an auto boot it is still unpinned here.
    const ssd_ctx_kv: u64 = bills_ledger.ssdFirstSessionKvBytes(config, kv_bits, planning, active_mem, @intCast(ssd_chunk));
    // Static ceiling on both arms (the budget is a property of the machine), and the clamp
    // reserve at the same width `planHotCache` reserves for: the ladder floor on an arch that
    // re-bills per request. The session is billed at the pinned width, the budget at the floor.
    const ssd_clamp_reserve: u64 = bills_policy.prefillTransientReserve(config, kv_bits, bills_ledger.clampReserveWidth(config, @intCast(ssd_chunk)));
    if (ssdFirstBudgetForLoad(config, requested, planning, active_mem, ssd_ctx_kv, ssd_clamp_reserve, idle_out, revise.quiet)) |b| return b;
    // Pin first, then hand the pinned width in as the override.
    const pinned: u32 = bills_ledger.pinPrefillChunk(config);
    // Not `getEffectiveContextLength`: still a placeholder on an auto boot.
    const ctx_tokens = bills_ledger.ramFirstContextForLoad(config, kv_bits, active_mem, pinned);
    // Static ceiling, not the live one: the budget must be reproducible boot to boot.
    const one = bills_ledger.oneSessionFor(config, kv_bits, planning, active_mem, bills_policy.pageCacheClaims(), ctx_tokens, bills_ledger.clampReserveWidth(config, pinned));
    const ask = bills_policy.defaultPrefixCacheAskFor(config, requested, bills_policy.ramAskFor(config).explicit(), one.ask());
    const plan = bills_ledger.planHotCache(
        config,
        kv_bits,
        planning,
        active_mem,
        ctx_tokens,
        bills_ledger.sizerCtxKvBytes(config, kv_bits),
        ask,
        pinned,
    );
    config.prefix_cache.setResolvedRamBytes(plan.budget);
    if (revise.quiet) return plan.budget;
    // With no declared limit, say so when free RAM binds below the working set right now, but do not shrink the budget.
    const runtime: u64 = bills_policy.liveCeiling(config, active_mem);
    if (runtime < planning) {
        const free_gb = @as(f64, @floatFromInt(runtime -| active_mem)) / (1024.0 * 1024.0 * 1024.0);
        log.info("[hot-cache] budget {d} MB (the working set); free at load {d:.1} GB — admission will evict as needed\n", .{ plan.budget >> 20, free_gb });
    }
    if (ask != requested) bills_policy.logOneSessionAsk(ask, ctx_tokens, one);
    if (ask > 0 and plan.budget < ask) {
        log.info("[hot-cache] budget clamped {d} -> {d} MB (chunk {d}, reserve at width {d} = {d} MB, ctx KV {d} MB)\n", .{ ask >> 20, plan.budget >> 20, plan.chunk, plan.reserve_chunk, plan.reserve >> 20, plan.ctx_kv >> 20 });
    } else if (requested == 0) {
        log.info("[hot-cache] budget capped at {d} MB (no --prefix-cache-mem; chunk {d}, reserve at width {d} = {d} MB, ctx KV {d} MB)\n", .{ plan.budget >> 20, plan.chunk, plan.reserve_chunk, plan.reserve >> 20, plan.ctx_kv >> 20 });
    }
    return plan.budget;
}

/// The context the SSD budget is sized for: the model's pinned served context (`pinAutoContext`, idempotent
/// and the one startup and `/v1/load-model` run anyway), so the Allocating line, `/props` and `/v1/models`
/// name the same number. The weights are resident at this point, so the memory read is the one they would take.
pub fn diskContextForLoad(config: *model_mod.ModelConfig) u64 {
    return pinAutoContext(config);
}

pub fn prefixCacheDiskForLoad(config: *model_mod.ModelConfig, dir: []const u8, held: u64, quiet: bool) ?disk_placement.DefaultDiskBudget {
    const kv_bits = bills_policy.defaultKvBits(config);
    const bpt = bills_policy.diskBytesPerToken(config, kv_bits);
    const ask = bills_policy.diskAskFor(config);
    const ctx = if (ask.explicit()) 0 else diskContextForLoad(config);
    // An unreadable volume is no reason to refuse: the tier re-checks before every store.
    const free: u64 = if (disk_placement.volumeSpaceNear(dir)) |v| v.free else std.math.maxInt(u64);
    var buf: [384]u8 = undefined;
    const sizing_entries = if (ask.explicit()) 0 else bills_policy.default_disk_sizing_entries;
    const plan = disk_placement.resolveDiskBudget(ask.explicit(), ask.bytes, sizing_entries, ctx, bpt, free, held) orelse {
        if (!quiet) log.info("{s}\n", .{disk_placement.diskOffLine(&buf, free, dir, if (ask.explicit() and ask.bytes == 0) ask.sourceName() else null)});
        return null;
    };
    if (!quiet) log.info("{s}\n", .{disk_placement.allocatingDiskLine(&buf, plan, sizing_entries, ctx, bpt, dir, ask.sourceName())});
    return plan;
}

/// The restore points a request's prefill holds in RAM, for the arch that keeps them.
pub fn checkpointReserve(config: *const model_mod.ModelConfig, seq: u64, chunk: u64) u64 {
    return if (bills_policy.billingOf(config).checkpoint_reserve) |f| (f(config, seq, chunk) orelse 0) else 0;
}

/// The per-request terms of the admission bill, in one place.
pub fn prefillRequestTerms(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) bills_policy.PrefillRequestTerms {
    if (!config.reservesKvCapacity()) return .{};
    const fwd = bills_ledger.requestForwardRows(config, seq, chunk, warm.matched_tokens);
    const past = bills_policy.speculativeRowsPastEnd(config, warm);
    const mtp_on = bills_policy.headBilled(config, warm);
    return bills_ledger.prefillRequestTermsWith(config, seq, max_tokens, kv_bits, chunk, warm, fwd, past, mtp_on, config.kvBytesPerToken());
}

/// The body of the pre-flight memory 400 where `requestContextRefusal` names no figures (a bill that is not a Sushi
/// pack's): the need, what is available (with the prefix cache's credit where the arch evicts it for admission) and the
/// max_tokens that fits (`fitting_max_tokens`, 0 when the prompt alone does not). Caller owns the returned bytes.
pub fn memoryRefusalMessage(
    allocator: std.mem.Allocator,
    prompt_len: usize,
    max_tokens: u32,
    fitting_max_tokens: u32,
    bill: AdmissionBill,
    carries_cache: bool,
) anyerror![]u8 {
    if (comptime split.call_model_load_billing_extern) return engine_call.billingMemoryRefusalMessage(allocator, prompt_len, max_tokens, fitting_max_tokens, bill, carries_cache);
    return memoryRefusalMessageImpl(allocator, prompt_len, max_tokens, fitting_max_tokens, bill, carries_cache);
}

pub fn memoryRefusalMessageImpl(
    allocator: std.mem.Allocator,
    prompt_len: usize,
    max_tokens: u32,
    fitting_max_tokens: u32,
    bill: AdmissionBill,
    carries_cache: bool,
) anyerror![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    const have = if (carries_cache) bill.available +| bill.evictionCredit() else bill.available;
    const u = bills_refusal.Mem.unitOf(bill.needed, have);
    try w.print("Not enough GPU memory for this request: with a {d}-token prompt and max_tokens {d} it needs {f}, and {f} is available", .{ prompt_len, max_tokens, bills_refusal.Mem.need(bill.needed, u), bills_refusal.Mem.have(have, u) });
    const credit = bills_refusal.Mem.have(bill.evictionCredit(), u);
    if (carries_cache and credit.units > 0) try w.print(", counting the {f} the prefix cache can give back", .{credit});
    if (fitting_max_tokens > 0)
        try w.print(".\nmax_tokens {d} fits: lower max_tokens to {d} or less, shorten the prompt, or free memory (quit other apps or unload another model).", .{ fitting_max_tokens, fitting_max_tokens })
    else
        try w.print(".\nThe prompt alone does not fit: shorten it, free memory (quit other apps or unload another model){s}.", .{if (bill.smaller_pack) ", or use a smaller pack of this model" else ""});
    return out.toOwnedSlice();
}

/// The largest max_tokens up to `asked` whose need (`need_at.at(max_tokens)`) fits `budget`; 0 when the prompt alone does
/// not.
pub fn fittingMaxTokensBy(asked: u32, budget: u64, need_at: anytype) u32 {
    if (need_at.at(0) > budget) return 0;
    var low: u32 = 0;
    var high: u32 = asked;
    while (low < high) {
        const mid: u32 = @intCast(@as(u64, low) + (@as(u64, high) - @as(u64, low) + 1) / 2);
        if (need_at.at(mid) <= budget) low = mid else high = mid - 1;
    }
    return low;
}

pub const AdmissionBill = billing_types.AdmissionBill;

/// Unloads idle resident models, least recently used first, until `bill` fits after its eviction (`unloadOne` bills
/// it again after each); false when nothing idle is left. An idle model is memory its next request reloads.
pub fn fitAfterUnloadingIdle(bill: *const AdmissionBill, ctx: anytype, unloadOne: fn (@TypeOf(ctx)) bool) bool {
    while (!bill.fitsAfterEviction()) if (!unloadOne(ctx)) return false;
    return true;
}

/// Impure wrapper the scheduler reaches through `services.admission.request_chunk`, mirroring
/// `prefillFitsNow`'s inputs. Reads live memory, so it must run after the eviction pass.
pub fn requestPrefillChunkNow(
    config: *const model_mod.ModelConfig,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: trunk.KVQuantConfig,
    unchunked_prefill: bool,
    warm_matched: u64,
    warm_capacity: u64,
    warm_will_donate: bool,
    enable_mtp: bool,
    ablated: bool,
) u32 {
    const pin: u32 = config.pinned_prefill_chunk;
    const seq: u64 = @intCast(prompt_len);
    const kv_bits: u64 = if (kv_cfg.scheme == .off) 16 else kv_cfg.bits;
    const available = admissionAvailableNow(config);
    const warm = bills_policy.WarmPrefix{ .ablated = ablated, .matched_tokens = warm_matched, .capacity_tokens = warm_capacity, .will_donate = warm_will_donate, .mtp_on = enable_mtp };
    const chosen = bills_ledger.requestPrefillPick(config, seq, max_tokens, kv_bits, available, unchunked_prefill, warm);
    if (chosen != pin and !unchunked_prefill and bills_ledger.perRequestPrefillChunkEnabled(config)) {
        const width: u64 = chosen;
        const terms = prefillRequestTerms(config, seq, max_tokens, kv_bits, width, warm);
        const kv_bytes: u64 = seq *| bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| terms.reserved_kv_bytes;
        log.debug("[prefill] chunk {d} for this request (reserve {d} MB beside KV {d} MB)\n", .{ width, bills_policy.prefillTransientReserve(config, kv_bits, width) >> 20, kv_bytes >> 20 });
    }
    return chosen;
}

/// The one live headroom of a forward: what a prefill chunk's width, the served warm, an image encode and DeepSeek's
/// borrow all fit their working set in, and what admission compares against (`admissionAvailableFor`). Read once per
/// chunk boundary after its `mlx_clear_cache`.
pub fn prefillHeadroomNow(config: *const model_mod.ModelConfig, staged_host: u64) u64 {
    // The SSD write-through stages chunk blobs as host bytes behind a ~1 GiB permit that
    // `mlx_get_active_memory` does not count; on unified memory they are the same pool. Read at
    // the hook site (inference thread) and passed in. A chunk's forward runs under its cap: compared at the bound.
    return bills_policy.headroomNow(config, staged_host).bound();
}

/// What `services.vision.encode_available` reads on the inference thread, right before an encode.
pub fn visionEncodeAvailable(config: *const model_mod.ModelConfig) u64 {
    return prefillHeadroomNow(config, 0);
}

/// What admission reads now (`admissionAvailableFor` over the live readings): the bill's width and the width the
/// scheduler runs the request at (`requestPrefillChunkNow`) read this one number.
pub fn admissionAvailableNow(config: *const model_mod.ModelConfig) u64 {
    const active_mem: usize = gpu_mem.activeBytes();
    return bills_policy.admissionAvailableFor(config, bills_policy.liveCeiling(config, active_mem), bills_machine.promisedActive(active_mem, config), gpu_mem.engineFree());
}

/// Does a widen the pre-tick probe chose still fit after the interleave tick allocated for
/// co-tenant slots? Same 1.25 bar, same estimator, same live KV.
pub fn adaptivePrefillWidenStillFits(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    pos: usize,
    want: u32,
    loop_end: ?usize,
    room: trunk.Room,
    staged_host: u64,
) bool {
    if (!bills_ledger.adaptivePrefillChunkEnabled(config)) return false;
    const headroom = prefillHeadroomNow(config, staged_host);
    const asked: u64 = bills_policy.chunkAsk(config, bills_policy.adaptiveChunkCost(config, kv_bits, want, pos, room, loop_end));
    const over_cap = bills_ledger.adaptiveScratchOverCap(config, kv_bits, want, pos, headroom, loop_end);
    if (asked <= headroom and !over_cap) return true;
    log.info("[prefill] widen to {d} withdrawn at pos {d} (headroom {d} MB after the decode tick, cost {d} MB, over_cap={})\n", .{
        want,
        pos,
        headroom >> 20,
        asked >> 20,
        over_cap,
    });
    return false;
}

/// Impure wrapper the prefill loop reaches through `services.admission.adapt`. Logs one
/// line per change, never per boundary (the bench harness greps it).
pub fn adaptivePrefillWidthNow(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    pos: usize,
    current: u32,
    cap: u32,
    st: *mtp_plan.AdaptiveWidthState,
    staged_host: u64,
) u32 {
    if (!bills_ledger.adaptivePrefillChunkEnabled(config)) return current;
    const headroom = prefillHeadroomNow(config, staged_host);
    // `pos` is the live KV this chunk will attend to (see `prefillTransientReserveAtKv`).
    const next = bills_ledger.adaptivePrefillWidth(config, kv_bits, pos, headroom, current, cap, st);
    if (next != current) {
        // Quote the number it compared: `prefillChunkCost` at this KV.
        log.info("[prefill] width {d} -> {d} at pos {d} (headroom {d} MB, cost {d} MB)\n", .{
            current,
            next,
            pos,
            headroom >> 20,
            bills_policy.adaptiveChunkCost(config, kv_bits, next, pos, st.room, st.loop_end) >> 20,
        });
    }
    return next;
}

/// The hot cache is read once, as the published evictable atomic, never billed on top.
/// `model` is the requested model, whose own hot cache alone is credited; null credits none.
pub fn prefillAdmissionBill(config: *const model_mod.ModelConfig, model: ?*model_registry_mod.LoadedModel, prompt_len: usize, max_tokens: u32, kv_override: ?trunk.KVQuantConfig, unchunked_prefill: bool, prompt_tokens: ?[]const u32, warm: bills_policy.WarmPrefix) AdmissionBill {
    if (comptime split.call_model_load_billing_extern) return engine_call.billingPrefillAdmissionBill(config, model, prompt_len, max_tokens, kv_override, unchunked_prefill, prompt_tokens, warm);
    return prefillAdmissionBillImpl(config, model, prompt_len, max_tokens, kv_override, unchunked_prefill, prompt_tokens, warm);
}

pub fn prefillAdmissionBillImpl(config: *const model_mod.ModelConfig, model: ?*model_registry_mod.LoadedModel, prompt_len: usize, max_tokens: u32, kv_override: ?trunk.KVQuantConfig, unchunked_prefill: bool, prompt_tokens: ?[]const u32, warm: bills_policy.WarmPrefix) AdmissionBill {
    // A load on the ledger prices a request by `static_bill.reservation`, never here.
    std.debug.assert(config.static_ledger == null);
    const heads = config.num_attention_heads;
    if (heads == 0) return .{ .needed = 0, .available = std.math.maxInt(u64) };
    const seq: u64 = @intCast(prompt_len);

    const kv_cfg: trunk.KVQuantConfig = kv_override orelse bills_policy.configuredKvQuantFor(config);
    const kv_bits: u64 = if (kv_cfg.scheme == .off) 16 else kv_cfg.bits;
    // Available = the lesser of Metal's static working-set max and what is physically reachable
    // now (#64). Read before the width is chosen: on a per-request arch the width is a function of it.
    const available = admissionAvailableNow(config);

    // A vision prefill chunks like text since issue #197 (the splice resumes
    // its row index across chunks), so it bills the chunk-bounded envelope —
    // UNLESS the SUSHI_VISION_CHUNKED=0 kill switch restored the
    // whole-prompt forward, in which case `unchunked_prefill` bills the real
    // width. Call sites pass prefill_plan.visionPrefillUnchunked(has_vision)
    // so the guard and the prefill loop cannot disagree.
    //
    // Otherwise the width comes from `requestPrefillPick`, the same rule the scheduler pins with.
    const chosen: u32 = if (unchunked_prefill) 0 else bills_ledger.requestPrefillPick(config, seq, max_tokens, kv_bits, available, false, warm);
    const chunk: u64 = if (unchunked_prefill)
        @max(seq, 1)
    else
        @intCast(prefill_plan.prefillWidth(config, prompt_len, chosen));
    // RAM hot-cache restores rebind MLX array handles by refcount; they do not
    // allocate another copy of the cached buffers. `active_mem` above already
    // includes the resident entry, while `prefillMemoryNeeded` bills the full
    // destination KV capacity that may be allocated when the restored cache
    // grows. Adding the resident entry here again would invent a third copy
    // and reject long warm prompts (and even cache misses) spuriously.
    const needed: u64 = bills_ledger.prefillNeededAtChunk(config, seq, max_tokens, kv_bits, chunk, warm);
    // The requested model's published gauge, never the cache: that is inference-thread state. Stale by at most one
    // entry, which is all a hint has to be. A prefill evicts only its own model's cache, so no other is credited.
    const sch_live = launch_state.liveSchedulerLaunch();
    const gauge: ?*prefix_cache_mod.HotCacheGauge = if (sch_live == null) null else if (model) |m| &m.hot_gauge else null;
    const evictable: u64 = if (gauge) |g| g.resident.load(.monotonic) else 0;
    // Prompt-aware when the caller has the ids: an entry this prompt could not restore from is
    // genuinely evictable.
    const reclaimable: u64 = if (gauge) |g|
        if (prompt_tokens) |toks| g.reclaimableFor(sch_live.?.io, toks) else g.reclaimable.load(.monotonic)
    else
        0;
    return creditedAdmissionBill(config, needed, available, evictable, reclaimable, chunk);
}

/// PURE: the bill with the hot-cache credits on an arch that evicts to admit
/// (`admissionEvictsHotCache`). Elsewhere both credits are zero, so both admit arms go dead and
/// the single `needed > available` refusal stands. The publishers stay on every arch.
pub fn creditedAdmissionBill(config: *const model_mod.ModelConfig, needed: u64, available: u64, evictable: u64, reclaimable: u64, chunk: u64) AdmissionBill {
    if (!config.admissionEvictsHotCache()) {
        return .{ .needed = needed, .available = available, .chunk = chunk, .smaller_pack = config.smaller_pack, .lendable = bills_policy.lendableBytes(config) };
    }
    return .{ .needed = needed, .available = available, .evictable = evictable, .reclaimable = reclaimable, .chunk = chunk, .smaller_pack = config.smaller_pack, .lendable = bills_policy.lendableBytes(config) };
}

/// Bytes of the resident hot cache this prompt pins: residency less what an eviction can prove
/// it will return. Non-zero means an entry this prompt would restore from is holding memory
/// that neither goes back nor has to be allocated again; the connection thread cannot price
/// how much, so it defers to the inference thread's `WarmPrefix` bill.
pub fn pinnedResidentBytes(bill: AdmissionBill) u64 {
    return bill.evictable -| bill.evictionCredit();
}

/// What the admission guard decided, from one bill so the log line and the arm agree: fits
/// outright, fits once the hot cache gives back what it provably can, or does not fit.
pub const AdmissionVerdict = enum {
    admit,
    evict,
    refuse,

    pub fn name(self: AdmissionVerdict) []const u8 {
        return switch (self) {
            .admit => "admit",
            .evict => "evict",
            .refuse => "refuse",
        };
    }
};

pub fn admissionVerdict(bill: AdmissionBill) AdmissionVerdict {
    if (bill.fits()) return .admit;
    if (bill.fitsAfterEviction()) return .evict;
    return .refuse;
}

/// The generation of `markReadyLocked` the last info-level admission line was emitted for.
var admission_logged_generation = std.atomic.Value(u64).init(std.math.maxInt(u64));

/// Has a model become resident since the last time this returned true? Consuming, so N racing connection threads produce one line.
fn firstRequestAfterLoad() bool {
    const gen = model_registry_mod.loadGeneration().load(.monotonic);
    const last = admission_logged_generation.load(.monotonic);
    if (gen == last) return false;
    return admission_logged_generation.cmpxchgStrong(last, gen, .monotonic, .monotonic) == null;
}

/// The level one admission line is emitted at: info on the first request after a load and
/// whenever the bill is within 10% of what is available; debug otherwise.
pub fn admissionLogLevel(needed: u64, available: u64, first_after_load: bool) log.Level {
    if (first_after_load) return .info;
    // `needed > 0.9 * available` without floating point or overflow.
    if (needed *| 10 > available *| 9) return .info;
    return .debug;
}

/// One line per request at the admission decision, on admitted requests too. Every field comes
/// off the same `bill` the arms act on. The level check runs first.
pub fn logAdmissionDecision(bill: AdmissionBill) void {
    if (comptime split.call_model_load_billing_extern) return engine_call.billingLogAdmissionDecision(bill);
    return logAdmissionDecisionImpl(bill);
}

pub fn logAdmissionDecisionImpl(bill: AdmissionBill) void {
    // `info` is the loudest level this line is emitted at, and `firstRequestAfterLoad` consumes its token.
    if (!log.enabled(.info)) return;
    const level = admissionLogLevel(bill.needed, bill.available, firstRequestAfterLoad());
    if (!log.enabled(level)) return;
    const mb = 1024 * 1024;
    log.atLevel(level, "[admission] needed={d} MB lendable={d} MB available={d} MB reclaimable={d} MB width={d} verdict={s}\n", .{
        bill.needed / mb,
        bill.lendable / mb,
        bill.available / mb,
        bill.evictionCredit() / mb,
        bill.chunk,
        admissionVerdict(bill).name(),
    });
}

/// Inference-thread predicate behind the scheduler's admission hook: does this request fit
/// right now, with live memory re-read? Every input is forwarded, none defaulted (a hardcoded
/// `kv_override = null` priced a `kv_quant: 4` request at fp16 and evicted a cache for nothing).
pub fn prefillFitsNow(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: trunk.KVQuantConfig, unchunked_prefill: bool, warm_matched: u64, warm_capacity: u64, warm_will_donate: bool, enable_mtp: bool, checkpoints: services_mod.CheckpointPlan) bool {
    if (config.static_ledger != null) return true;
    // `fits` reads no hot-cache credit: the pass that calls this evicts and asks again.
    return prefillAdmissionBill(config, null, prompt_len, max_tokens, kv_cfg, unchunked_prefill, null, .{
        .ablated = checkpoints.ablated,
        .matched_tokens = warm_matched,
        .capacity_tokens = warm_capacity,
        .will_donate = warm_will_donate,
        .mtp_on = enable_mtp,
        .checkpoints = checkpoints.keep,
        .released = checkpoints.released,
        .thought = checkpoints.thought,
    }).fits();
}

/// The cold bill, live memory re-read, for the scheduler's sibling hold.
pub fn prefillBillNumbersNow(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: trunk.KVQuantConfig, unchunked_prefill: bool, enable_mtp: bool, ablated: bool) services_mod.MemoryBill {
    const warm: bills_policy.WarmPrefix = .{ .ablated = ablated, .mtp_on = enable_mtp };
    const bill = prefillAdmissionBill(config, null, prompt_len, max_tokens, kv_cfg, unchunked_prefill, null, warm);
    const kv_bits: u64 = if (kv_cfg.scheme == .off) 16 else kv_cfg.bits;
    return .{ .needed = bill.needed, .available = bill.available, .commit = bills_ledger.admissionCommitBytes(config, prompt_len, max_tokens, kv_bits, bill.chunk, warm), .held = bill.needed -| bills_policy.billMargin(config) };
}

/// The inference thread's refusal, quoting the numbers it compared.
pub fn logPrefillRefusal(config: *const model_mod.ModelConfig, model: ?*model_registry_mod.LoadedModel, prompt_len: usize, max_tokens: u32, kv_cfg: trunk.KVQuantConfig, unchunked_prefill: bool, warm_matched: u64, warm_capacity: u64, warm_will_donate: bool, enable_mtp: bool, checkpoints: services_mod.CheckpointPlan) ?model_registry_mod.MemoryContextRefusal {
    if (config.static_ledger != null) return null;
    // The same warm inputs the probe was refused on, the checkout decision included.
    const warm = bills_policy.WarmPrefix{
        .ablated = checkpoints.ablated,
        .matched_tokens = warm_matched,
        .capacity_tokens = warm_capacity,
        .will_donate = warm_will_donate,
        .mtp_on = enable_mtp,
        .checkpoints = checkpoints.keep,
        .released = checkpoints.released,
        .thought = checkpoints.thought,
    };
    const bill = prefillAdmissionBill(config, model, prompt_len, max_tokens, kv_cfg, unchunked_prefill, null, warm);
    // "Narrowest width tried" is only true where the ladder was walked.
    const width_note: []const u8 = if (bills_ledger.perRequestPrefillChunkEnabled(config)) "the narrowest width tried" else "the pinned width";
    // The comparison first (`fitsAfterEviction` spelled out), then the residency as context, with
    // the part eviction cannot take named.
    const u = bills_refusal.Mem.unitOf(bill.needed, bill.available +| bill.evictable);
    log.warn("  prompt {d} tokens needs {f} at prefill chunk {d} ({s}), {f} available + {f} the hot cache can give back ({f} resident, {f} of it pinned by this request's own prefix) — refused before prefill\n", .{
        prompt_len,
        bills_refusal.Mem.need(bill.needed, u),
        bill.chunk,
        width_note,
        bills_refusal.Mem.have(bill.available, u),
        bills_refusal.Mem.have(bill.evictionCredit(), u),
        bills_refusal.Mem.have(bill.evictable, u),
        bills_refusal.Mem.have(pinnedResidentBytes(bill), u),
    });
    const context = requestContextRefusal(config, prompt_len, max_tokens, kv_cfg, bill, warm);
    if (context) |r| log.warn("  maximum context at KV{d}, prefill chunk {d}: {d} tokens\n", .{ r.kv_bits, r.chunk, r.maximum });
    return context;
}
