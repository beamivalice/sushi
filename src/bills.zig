//! Top-level billing, request admission, and load-preflight orchestration surface (host tier).
//! Delegates pure policy, static-bill ledger planning, and legacy dynamic MLX estimation downward
//! into acyclic leaves:
//!   Rank 0: `bills_machine.zig`  (machine ceilings, readings, settle waits)
//!   Rank 1: `bills_refusal.zig`  (memory formatting & refusal texts)
//!   Rank 2: `bills_policy.zig`   (hot-cache, SSD-first, auto-context & load-sizing policy)
//!   Rank 3: `bills_ledger.zig`   (static-bill ledger sizing & chunk planner; MLX-free)
//!   Rank 4: `bills_mlx.zig`      (isolated legacy dynamic / off-ledger MLX estimator)
const std = @import("std");
const test_note = @import("test_note.zig");
const arch_config = @import("arch/config.zig");
const settings_resolve = @import("settings_resolve.zig");
const cooler_side = @import("cooler_side.zig");
const sushi_exl3 = @import("sushi_exl3");
const trunk = @import("trunk.zig");
const model_mod = @import("model.zig");
const log = @import("log.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const disk_placement = @import("disk_placement.zig");
const services_mod = @import("scheduler/services.zig");
const control_plane = @import("scheduler/control_plane.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const mtp_plan = @import("mtp_plan.zig");
const prefill_plan = @import("prefill_plan.zig");
const expert_plan = @import("expert_plan.zig");
const mtp_mod = @import("mtp.zig");
const testing = std.testing;
const gpu_mem = @import("gpu_mem.zig");
const ledger_mod = @import("ledger.zig");
const fixtures = @import("bills_fixtures_test.zig");
const arch_spec = @import("arch/spec.zig");
const arch_registry = @import("arch/registry.zig");
pub const launch_state = @import("server_state.zig");
const bills_machine = @import("bills_machine.zig");
const bills_refusal = @import("bills_refusal.zig");
const bills_policy = @import("bills_policy.zig");
const bills_ledger = @import("bills_ledger.zig");
const bills_mlx = @import("bills_mlx.zig");

/// Nominal type shared with frozen `src/glm5/glm5_bill.zig` (`bills.WarmPrefix`).
pub const WarmPrefix = bills_mlx.WarmPrefix;

/// Scalar constants imported directly by frozen callers (`server.zig`, `dsv41_model.zig`,
/// `hy4_model.zig`, `mimo_bill.zig`, `glm5_bill.zig`).
pub const auto_ctx_safety_pct: u32 = bills_policy.auto_ctx_safety_pct;
pub const PREFILL_CHUNK_LADDER = bills_policy.PREFILL_CHUNK_LADDER;
pub const DECODE_REBUILD_KEYS_MAX: u64 = bills_mlx.DECODE_REBUILD_KEYS_MAX;
pub const PREFILL_RUNTIME_FLOOR_BYTES: u64 = bills_mlx.PREFILL_RUNTIME_FLOOR_BYTES;

// ---------------------------------------------------------------------------
// Top-level coordinator entrypoints for frozen callers (`model_load.zig`,
// `server.zig`, `glm5_bill.zig`) delegating downward into acyclic leaves.
// ---------------------------------------------------------------------------

pub fn forceMtpFor(config: *const model_mod.ModelConfig) bool {
    return bills_policy.forceMtpFor(config);
}

pub fn mtpChoiceFor(config: *const model_mod.ModelConfig) model_settings.MtpChoice {
    return bills_policy.mtpChoiceFor(config);
}

pub fn kvCacheFor(config: *const model_mod.ModelConfig) trunk.KvCacheChoice {
    return bills_policy.kvCacheFor(config);
}

pub fn kvCacheForLaunch(config: *const model_mod.ModelConfig, flag: ?trunk.KVQuantConfig) trunk.KvCacheChoice {
    return bills_policy.kvCacheForLaunch(config, flag);
}

pub fn configuredKvQuantFor(config: *const model_mod.ModelConfig) trunk.KVQuantConfig {
    return bills_policy.configuredKvQuantFor(config);
}

pub fn defaultKvBits(config: *const model_mod.ModelConfig) u64 {
    return bills_policy.defaultKvBits(config);
}

pub fn manualContext(config: *const model_mod.ModelConfig) u32 {
    return bills_policy.manualContext(config);
}

pub fn resolvedPrefixCacheMem() u64 {
    return bills_policy.resolvedPrefixCacheMem();
}

pub fn clearResolvedPrefixCacheMem() void {
    bills_policy.clearResolvedPrefixCacheMem();
}

pub fn diskAsk() bills_policy.DiskAsk {
    return bills_policy.diskAsk();
}

pub fn diskTierOn(config: *const model_mod.ModelConfig) bool {
    return bills_policy.diskTierOn(config);
}

pub fn heldPointBytes(config: *const model_mod.ModelConfig) u64 {
    return bills_policy.heldPointBytes(config);
}

pub fn heldPointsBudget(config: *const model_mod.ModelConfig) u64 {
    return bills_policy.heldPointsBudget(config);
}

pub fn hotCacheDisabledLine(buf: []u8, ram_enabled: bool, disk_on: bool, full_attention: bool) []const u8 {
    return bills_policy.hotCacheDisabledLine(buf, ram_enabled, disk_on, full_attention);
}

pub fn effectiveSsmCheckpointStride(stride: u32, cache_capacity: u32, ram_enabled: bool, disk_bytes: u64) u32 {
    return bills_policy.effectiveSsmCheckpointStride(stride, cache_capacity, ram_enabled, disk_bytes);
}

pub fn launchCheckpointStride(config: *const model_mod.ModelConfig) u32 {
    return bills_policy.launchCheckpointStride(config);
}

pub fn safeAutoContext(raw: u32) u32 {
    return bills_policy.safeAutoContext(raw);
}

pub fn contextKvHold(config: *const model_mod.ModelConfig) u64 {
    return bills_policy.contextKvHold(config);
}

pub fn defaultPrefixCacheAskFor(config: *const model_mod.ModelConfig, requested: u64, explicit: bool, session: u64) u64 {
    return bills_policy.defaultPrefixCacheAskFor(config, requested, explicit, session);
}

pub fn ctxSizingCacheReserve(config: *const model_mod.ModelConfig) u64 {
    return bills_policy.ctxSizingCacheReserve(config);
}

pub fn kvBytesPerTokenAtBits(dense: u64, kv_bits: u64) u64 {
    return bills_policy.kvBytesPerTokenAtBits(dense, kv_bits);
}

pub fn slotRingBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    return bills_policy.slotRingBytes(config, kv_bits);
}

pub fn sessionBytesPerToken(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    return bills_policy.sessionBytesPerToken(config, kv_bits);
}

pub fn billedFillPeakBytes(config: *const model_mod.ModelConfig, prefill_peak_bytes: u64) u64 {
    return bills_policy.billedFillPeakBytes(config, prefill_peak_bytes);
}

pub fn loadStagingBytes(config: *const model_mod.ModelConfig, billed_fill_peak_bytes: u64, workspace_bytes: u64) u64 {
    return bills_policy.loadStagingBytes(config, billed_fill_peak_bytes, workspace_bytes);
}

pub fn coarseHeadBytes(config: *const model_mod.ModelConfig) u64 {
    return bills_policy.coarseHeadBytes(config);
}

pub fn gateEstimateBytes(bytes_on_disk: ?u64, num_hidden_layers: u32, hidden_size: u32) u64 {
    return bills_policy.gateEstimateBytes(bytes_on_disk, num_hidden_layers, hidden_size);
}

pub fn residentWeightBytes(billed: ?u64, bytes_on_disk: ?u64, measured_disk: u64, num_hidden_layers: u32, hidden_size: u32) u64 {
    return bills_policy.residentWeightBytes(billed, bytes_on_disk, measured_disk, num_hidden_layers, hidden_size);
}

pub fn expertStreamingGateBytes(resident_bytes: u64, cache_bytes: u64, fill_peak_bytes: u64, bounce_bytes: u64) u64 {
    return bills_policy.expertStreamingGateBytes(resident_bytes, cache_bytes, fill_peak_bytes, bounce_bytes);
}

pub fn rerankCoarseBill(split: model_mod.ResidentSplit, config: *const model_mod.ModelConfig, mtp_on: bool, coarse_bits: u32) u64 {
    return bills_policy.rerankCoarseBill(split, config, mtp_on, coarse_bits);
}

pub fn prefillChunkBounds(buf: []u8, config: *const model_mod.ModelConfig) bills_ledger.ChunkBoundsPick {
    return bills_ledger.prefillChunkBounds(buf, config);
}

pub fn checkpointStrideBase(config: *const model_mod.ModelConfig) u32 {
    return bills_ledger.checkpointStrideBase(config);
}

pub fn ledgerArch(config: *const model_mod.ModelConfig) bool {
    return bills_ledger.ledgerArch(config);
}

pub fn ledgerTermsAt(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?ledger_mod.RequestTerms {
    return bills_ledger.ledgerTermsAt(config, kv_bits, chunk);
}

pub fn ledgerWindowRefusal(buf: []u8, config: *const model_mod.ModelConfig, ctx_flag: u32) ?[]const u8 {
    return bills_ledger.ledgerWindowRefusal(buf, config, ctx_flag);
}

pub fn getEffectiveContextLength(config: *const model_mod.ModelConfig) u32 {
    return bills_mlx.getEffectiveContextLength(config);
}

pub fn expertStreamingPlannedKvBytes(config: *const model_mod.ModelConfig) u64 {
    return bills_mlx.expertStreamingPlannedKvBytes(config);
}

pub fn expertStreamingServingBytes(config: *const model_mod.ModelConfig) u64 {
    return bills_mlx.expertStreamingServingBytes(config);
}

pub fn ledgerBesideLoadBytes(config: *const model_mod.ModelConfig) u64 {
    return bills_mlx.ledgerBesideLoadBytes(config);
}

pub fn ledgerDesiredBudget(config: *const model_mod.ModelConfig, held_bytes: u64) u64 {
    return bills_mlx.ledgerDesiredBudget(config, held_bytes);
}

pub fn prefillTransientReserve(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) u64 {
    return bills_mlx.prefillTransientReserve(config, kv_bits, chunk);
}

pub fn walkStrideBase(config: *const model_mod.ModelConfig, chunk: usize, widens: bool) usize {
    return bills_mlx.walkStrideBase(config, chunk, widens);
}

pub fn computeMemoryContext(config: *const model_mod.ModelConfig) u32 {
    return bills_mlx.computeMemoryContext(config);
}

pub fn retainedSsmCheckpointBytes(config: *const model_mod.ModelConfig, seq: u64, matched: u64, chunk: u64) u64 {
    return bills_mlx.retainedSsmCheckpointBytes(config, seq, matched, chunk);
}

pub fn thoughtPointBytes(config: *const model_mod.ModelConfig, warm: WarmPrefix) u64 {
    return bills_mlx.thoughtPointBytes(config, warm);
}

pub fn ssmResidentCap(config: *const model_mod.ModelConfig) ?u64 {
    return bills_mlx.ssmResidentCap(config);
}

pub fn dflashRequestBytes(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    return bills_mlx.dflashRequestBytes(config, chunk);
}

pub fn prefillNeededAtChunk(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    return bills_mlx.prefillNeededAtChunk(config, seq, max_tokens, kv_bits, chunk, warm);
}

pub fn requestForwardRows(config: *const model_mod.ModelConfig, seq: u64, chunk: u64, matched: u64) u64 {
    return bills_mlx.requestForwardRows(config, seq, chunk, matched);
}

pub fn adaptivePrefillChunkEnabled(config: *const model_mod.ModelConfig) bool {
    return bills_mlx.adaptivePrefillChunkEnabled(config);
}

pub fn loadRequirementBytes(config: *const model_mod.ModelConfig, weights_bytes: u64, mtp_on: bool, context_bill: u64) u64 {
    return bills_mlx.loadRequirementBytes(config, weights_bytes, mtp_on, context_bill);
}

/// Freeze this model's auto-context at load time. Idempotent; a no-op (and
/// never a write) when `--ctx-size` pinned it explicitly. Returns the value
/// `getEffectiveContextLength` will report from now on.
///
/// Called once per model, at startup for the `--model` primary and right after
/// an on-demand load. The advertised context must not drift: agent CLIs read it
/// once (pi/opencode never re-read `/v1/models`) and budget their own
/// `max_tokens` against it for the rest of the session.
pub fn pinAutoContext(config: *model_mod.ModelConfig) u32 {
    // Order is load-bearing: the sizer bills THIS chunk's transient reserve and
    // the admission guard bills the same frozen value, so the width has to be
    // resolved before any context is computed from it. Pinned even under an
    // explicit `--ctx-size`, because the guard reads it on every request.
    _ = bills_mlx.pinPrefillChunk(config);
    if (bills_policy.manualContext(config) > 0) return bills_policy.manualContext(config);
    if (config.pinned_context == 0) {
        config.pinned_context = bills_mlx.autoContextFor(config);
        const want = config.defaultContext();
        if (want > 0 and config.pinned_context < want)
            log.warn("[context] this Mac's memory bill admits {d} tokens, below the {d} the model defaults to; serving {d}\n", .{ bills_mlx.computeMemoryContext(config), want, config.pinned_context })
        else if (config.pinned_context < bills_policy.MIN_USEFUL_AUTO_CONTEXT)
            log.warn("[context] this Mac's memory bill admits only {d} tokens; serving {d}. Free GPU memory or check iogpu.wired_limit_mb\n", .{ bills_mlx.computeMemoryContext(config), config.pinned_context });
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
    return bills_mlx.prefillNeededAtChunk(&probe, config.defaultContext(), 0, 16, bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1], .{});
}


/// Whether a refusal can name the max_tokens and the context that fit: the resident Sushi EXL3 bill, or an arch's own
/// request bill (`requestBill`), each priced by `prefillNeededAtChunk` at any prompt and reply.
fn refusalNamesFigures(config: *const model_mod.ModelConfig) bool {
    return model_mod.usesSushiQuantMemoryBill(config) or archBillsRequest(config);
}


/// Whether the arch prices its own request (`requestBill`): its bill is not the generic one's two phases (`requestPhasesFor`).
pub fn archBillsRequest(config: *const model_mod.ModelConfig) bool {
    const claimed = arch_spec.of(config) orelse return false;
    return switch (claimed) {
        inline else => |_, tag| @hasDecl(arch_registry.Mod(tag).bill, "requestBill"),
    };
}


pub fn requestContextRefusal(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv: trunk.KVQuantConfig, bill: AdmissionBill, warm: bills_mlx.WarmPrefix) ?model_registry_mod.MemoryContextRefusal {
    if (!refusalNamesFigures(config)) return null;
    const bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    const budget = bill.available +| bill.evictionCredit();
    const ctx = bills_mlx.getEffectiveContextLength(config);
    const room: u32 = @intCast(@min(ctx -| @as(u64, @intCast(prompt_len)), std.math.maxInt(u32)));
    // With this prompt the maximum context is the prompt and the longest reply that fits, priced as the request it
    // names; a prompt that does not fit alone is told the longest prompt that does.
    const prompt_fits = bills_mlx.prefillNeededAtChunk(config, prompt_len, 0, bits, bill.chunk, warm) <= budget;
    const reply = fittingMaxTokens(config, prompt_len, room, bits, bill.chunk, warm, budget);
    return .{
        .requested = @as(u64, @intCast(prompt_len)) +| @min(max_tokens, room),
        .maximum = if (prompt_fits) @intCast(prompt_len + reply) else bills_mlx.maxSushiContextAtWidth(config, bits, budget, bill.chunk, warm),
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
fn fittingMaxTokens(config: *const model_mod.ModelConfig, prompt_len: usize, asked: u32, kv_bits: u64, chunk: u64, warm: bills_mlx.WarmPrefix, budget: u64) u32 {
    const Need = struct {
        config: *const model_mod.ModelConfig,
        prompt_len: usize,
        kv_bits: u64,
        chunk: u64,
        warm: bills_mlx.WarmPrefix,
        pub fn at(n: @This(), max_tokens: u32) u64 {
            return bills_mlx.prefillNeededAtChunk(n.config, n.prompt_len, max_tokens, n.kv_bits, n.chunk, n.warm);
        }
    };
    return fittingMaxTokensBy(asked, budget, Need{ .config = config, .prompt_len = prompt_len, .kv_bits = kv_bits, .chunk = chunk, .warm = warm });
}


/// The refusal's text, whole: the caller frees it.
pub fn memoryContextRefusalMessage(allocator: std.mem.Allocator, refusal: model_registry_mod.MemoryContextRefusal) ![]u8 {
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
    const pick = bills_ledger.loadChunkWithin(b, bills_mlx.sizerPrefillChunkNow(config));
    switch (pick) {
        .chunk => {},
        .refused => |r| {
            var buf: [256]u8 = undefined;
            log.err("{s}\n", .{bills_ledger.chunkBelowMinLine(&buf, r.fits, r.min, b.min_from_file)});
            return error.PrefillChunkDoesNotFit;
        },
    }
}


/// The arena a load on the ledger holds with prefill chunks of a candidate's rows, measured from its recorded plans and
/// the region the chunk asks (D98, `arch/cooler.zig` `planArena`).
pub const ArenaAt = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, chunk: u32) anyerror!u64,

    pub fn of(a: ArenaAt, chunk: u32) anyerror!u64 {
        return a.at(a.ctx, chunk);
    }
};


/// A load on the ledger's choice: the room it is made in (`static_bill.open`) and its arena at each candidate.
pub const LedgerChoice = struct { room: u64, arena: ArenaAt };


/// A static-bill load whose room holds no chunk even with no arena is refused by name before it records its plans
/// (`refusedBeforePlans`); any other load goes on to record them.
pub fn refuseStaticChunkBeforePlans(config: *const model_mod.ModelConfig, room: u64) anyerror!void {
    var buf: [256]u8 = undefined;
    const b = switch (bills_ledger.prefillChunkBounds(&buf, config)) {
        .bounds => |b| b,
        .refused => return,
    };
    const r = try bills_ledger.refusedBeforePlans(config, b, room) orelse return;
    log.err("{s}\n", .{bills_ledger.staticChunkRefusalLine(&buf, r.min, r.needed, r.free, r.context, .at_least)});
    return error.PrefillChunkDoesNotFit;
}


/// Fixes a static-bill load's prefill chunk once, before its warm (D4): every prefill then runs chunks of it, and
/// nothing re-sizes it. `ledger` is the load's (`static_bill.open`): the chunk is chosen on it, and a static-bill load
/// with none (it does not warm) is refused by name. 0 for a load off the static bill.
pub fn fixStaticPrefillChunk(config: *model_mod.ModelConfig, ledger: ?LedgerChoice) anyerror!u32 {
    if (!bills_ledger.ledgerArch(config) or arch_config.staticChunkMax(config) == 0) return 0;
    var buf: [256]u8 = undefined;
    const b = switch (bills_ledger.prefillChunkBounds(&buf, config)) {
        .refused => |line| {
            log.err("{s}\n", .{line});
            return error.LaunchFlagUnsupported;
        },
        .bounds => |b| b,
    };
    // The ledger a load joins at its warm prices the chunk: a load that does not warm has none to fix it on.
    const l = ledger orelse {
        log.err("[prefill] this model fixes its prefill chunk on the ledger a load joins at its warm, and this load does not warm\n", .{});
        return error.StaticBillLoadDoesNotWarm;
    };
    const choice = try bills_ledger.chooseLedgerPrefillChunk(config, b, l);
    switch (choice) {
        .chunk => |c| {
            config.static_prefill_chunk = c;
            config.pinned_prefill_chunk = c;
            const beside = bills_ledger.fixInterleaveChunk(config, c);
            const max_note = if (!b.max_given) ", the default; --prefill-chunk-max sets it" else "";
            if (beside != 0 and beside < c)
                log.info("[prefill] chunk {d} fixed at load (min {d}, max {d}{s}), {d} beside a decoding request\n", .{ c, b.min, b.max, max_note, beside })
            else
                log.info("[prefill] chunk {d} fixed at load (min {d}, max {d}{s})\n", .{ c, b.min, b.max, max_note });
            return c;
        },
        .refused => |r| {
            log.err("{s}\n", .{bills_ledger.staticChunkRefusalLine(&buf, r.min, r.needed, r.free, r.context, .measured)});
            return error.PrefillChunkDoesNotFit;
        },
    }
}


/// `budget`: the room a request has beside the weights once they are resident (`model_load.preflightServing`).
pub fn loadServingBill(config: *const model_mod.ModelConfig, budget: u64) ?services_mod.LoadServingBill {
    if (!model_mod.usesSushiQuantMemoryBill(config)) return null;
    const context = bills_policy.manualContext(config);
    if (context == 0) return null;
    const bits = bills_policy.defaultKvBits(config);
    const full = bills_mlx.sushiContextBytesAt(config, context, bits);
    return .{
        .requested_context = context,
        .needed = full.bytes,
        .max_context = bills_mlx.maxSushiContextForBudget(config, bits, budget),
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
    if (launch_state.prefix_cache_capacity == 0 or !prefix_cache_mod.ssdFirstActive(config, bills_policy.diskTierOn(config), launch_state.prefix_cache_ram_enabled)) return null;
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
    bills_policy.publishResolvedPrefixCacheMem(budget -| ctx_kv);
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
        bills_policy.publishResolvedPrefixCacheMem(requested);
        return requested;
    }
    // Arch gate: the budget resolver changed three inputs at once (static ceiling, the
    // load-time context resolver, the floor-width reserve), all measured on qwen4_exp alone.
    // Ungated is the previous `prefixCacheMemForLoad`.
    if (!config.longCtxGated()) {
        const chunk: u64 = bills_mlx.pinPrefillChunk(config);
        const ctx_tokens: u64 = bills_mlx.getEffectiveContextLength(config);
        const ceiling = bills_machine.currentGpuMemoryCeiling(active_mem);
        // `statePerTokenBilled` is 0 off qwen4_exp.
        const ctx_kv: u64 = (bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| bills_policy.statePerTokenBilled(config)) *|
            ctx_tokens +| bills_policy.slotRingBytes(config, kv_bits);
        // Context sizing and the chunk pin read the raw ask, so neither moves with this one.
        const one = bills_mlx.oneSessionFor(config, kv_bits, ceiling, active_mem, bills_policy.pageCacheClaims(), ctx_tokens, chunk);
        const ask = bills_policy.defaultPrefixCacheAskFor(config, requested, launch_state.prefix_cache_mem_source != .default, one.ask());
        const clamped = bills_policy.clampedPrefixCacheMem(
            ask,
            ceiling,
            active_mem,
            ctx_kv,
            bills_mlx.prefillTransientReserve(config, kv_bits, chunk),
        );
        bills_policy.publishResolvedPrefixCacheMem(clamped);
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
    const ssd_chunk: u64 = bills_mlx.pinPrefillChunk(config);
    const planning = bills_machine.ceilingNow().planning();
    // Not `getEffectiveContextLength`: on an auto boot it is still unpinned here.
    const ssd_ctx_kv: u64 = bills_mlx.ssdFirstSessionKvBytes(config, kv_bits, planning, active_mem, @intCast(ssd_chunk));
    // Static ceiling on both arms (the budget is a property of the machine), and the clamp
    // reserve at the same width `planHotCache` reserves for: the ladder floor on an arch that
    // re-bills per request. The session is billed at the pinned width, the budget at the floor.
    const ssd_clamp_reserve: u64 = bills_mlx.prefillTransientReserve(config, kv_bits, bills_mlx.clampReserveWidth(config, @intCast(ssd_chunk)));
    if (ssdFirstBudgetForLoad(config, requested, planning, active_mem, ssd_ctx_kv, ssd_clamp_reserve, idle_out, revise.quiet)) |b| return b;
    // Pin first, then hand the pinned width in as the override.
    const pinned: u32 = bills_mlx.pinPrefillChunk(config);
    // Not `getEffectiveContextLength`: still a placeholder on an auto boot.
    const ctx_tokens = bills_mlx.ramFirstContextForLoad(config, kv_bits, active_mem, pinned);
    // Static ceiling, not the live one: the budget must be reproducible boot to boot.
    const one = bills_mlx.oneSessionFor(config, kv_bits, planning, active_mem, bills_policy.pageCacheClaims(), ctx_tokens, bills_mlx.clampReserveWidth(config, pinned));
    const ask = bills_policy.defaultPrefixCacheAskFor(config, requested, launch_state.prefix_cache_mem_source != .default, one.ask());
    const plan = bills_mlx.planHotCache(
        config,
        kv_bits,
        planning,
        active_mem,
        ctx_tokens,
        bills_mlx.sizerCtxKvBytes(config, kv_bits),
        ask,
        pinned,
    );
    bills_policy.publishResolvedPrefixCacheMem(plan.budget);
    if (revise.quiet) return plan.budget;
    // With no declared limit, say so when free RAM binds below the working set right now, but do not shrink the budget.
    const runtime: u64 = bills_machine.currentGpuMemoryCeiling(active_mem);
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
    const ask = bills_policy.diskAsk();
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
    return bills_policy.archHook("checkpointReserve", u64, config, .{ seq, chunk }) orelse 0;
}


/// The per-request terms of the admission bill, in one place.
pub fn prefillRequestTerms(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_mlx.WarmPrefix) bills_mlx.PrefillRequestTerms {
    if (!config.reservesKvCapacity()) return .{};
    const fwd = bills_mlx.requestForwardRows(config, seq, chunk, warm.matched_tokens);
    const past = bills_mlx.speculativeRowsPastEnd(config, warm);
    const mtp_on = bills_mlx.headBilled(config, warm);
    return bills_mlx.prefillRequestTermsWith(config, seq, max_tokens, kv_bits, chunk, warm, fwd, past, mtp_on, config.kvBytesPerToken());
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
) ![]u8 {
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
        const mid = low + (high - low + 1) / 2;
        if (need_at.at(mid) <= budget) low = mid else high = mid - 1;
    }
    return low;
}


/// The admission bill and the headroom it is compared against, so the connection thread's
/// guard and the inference thread's evict-or-refuse decision cannot compute them differently.
pub const AdmissionBill = struct {
    needed: u64 = 0,
    available: u64 = 0,
    /// Bytes the hot prefix cache is holding. Reported in a refusal, never credited (see `reclaimable`).
    evictable: u64 = 0,
    /// The part of `evictable` an eviction can prove it will return: residency minus the
    /// largest entry (a restore pins at most one).
    reclaimable: u64 = 0,
    /// The prefill width this bill was taken at, so a refusal can name it.
    chunk: u64 = 0,
    /// A published pack of the model is smaller (`ModelConfig.smaller_pack`), which a refusal may offer.
    smaller_pack: bool = false,
    /// What `needed` nets out because the prefill takes it from the decoder pools (`lendableBytes`): a resident prefill
    /// holds up to `needed + lendable`, which the admission line names beside `needed`.
    lendable: u64 = 0,

    pub fn fits(self: AdmissionBill) bool {
        return self.needed <= self.available;
    }

    /// The one credit the decision and both sentences read: `reclaimable`, never `evictable`
    /// (a refusal once quoted the slot's own checked-out prefix as "evicted").
    pub fn evictionCredit(self: AdmissionBill) u64 {
        return self.reclaimable;
    }

    /// Fits once the cache has given back what it provably can. Credits `reclaimable`, not
    /// `evictable`: a 383k prompt was admitted on one entry it then restored from and refused
    /// after the eviction pass returned nothing.
    pub fn fitsAfterEviction(self: AdmissionBill) bool {
        return self.needed <= self.available +| self.evictionCredit();
    }

    /// Fits once the running requests are gone too: `live_held` is what their bills priced them to hold.
    pub fn fitsOnceAlone(self: AdmissionBill, live_held: u64) bool {
        return self.needed <= self.available +| self.evictionCredit() +| live_held;
    }
};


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
) u32 {
    const pin: u32 = config.pinned_prefill_chunk;
    const seq: u64 = @intCast(prompt_len);
    const kv_bits: u64 = if (kv_cfg.scheme == .off) 16 else kv_cfg.bits;
    const available = admissionAvailableNow(config);
    const warm = bills_mlx.WarmPrefix{ .matched_tokens = warm_matched, .capacity_tokens = warm_capacity, .will_donate = warm_will_donate, .mtp_on = enable_mtp };
    const chosen = bills_mlx.requestPrefillPick(config, seq, max_tokens, kv_bits, available, unchunked_prefill, warm);
    if (chosen != pin and !unchunked_prefill and bills_mlx.perRequestPrefillChunkEnabled(config)) {
        const width: u64 = chosen;
        const terms = prefillRequestTerms(config, seq, max_tokens, kv_bits, width, warm);
        const kv_bytes: u64 = seq *| bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| terms.reserved_kv_bytes;
        log.debug("[prefill] chunk {d} for this request (reserve {d} MB beside KV {d} MB)\n", .{ width, bills_mlx.prefillTransientReserve(config, kv_bits, width) >> 20, kv_bytes >> 20 });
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
    return bills_mlx.headroomNow(config, staged_host).bound();
}


/// What admission reads now (`admissionAvailableFor` over the live readings): the bill's width and the width the
/// scheduler runs the request at (`requestPrefillChunkNow`) read this one number.
pub fn admissionAvailableNow(config: *const model_mod.ModelConfig) u64 {
    const active_mem: usize = gpu_mem.activeBytes();
    return bills_mlx.admissionAvailableFor(config, bills_machine.currentGpuMemoryCeiling(active_mem), bills_machine.promisedActive(active_mem, config), gpu_mem.engineFree());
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
    if (!bills_mlx.adaptivePrefillChunkEnabled(config)) return false;
    const headroom = prefillHeadroomNow(config, staged_host);
    const asked: u64 = bills_mlx.chunkAsk(config, bills_mlx.adaptiveChunkCost(config, kv_bits, want, pos, room, loop_end));
    if (asked <= headroom) return true;
    log.info("[prefill] widen to {d} withdrawn at pos {d} (headroom {d} MB after the decode tick, cost {d} MB)\n", .{
        want,
        pos,
        headroom >> 20,
        asked >> 20,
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
    if (!bills_mlx.adaptivePrefillChunkEnabled(config)) return current;
    const headroom = prefillHeadroomNow(config, staged_host);
    // `pos` is the live KV this chunk will attend to (see `prefillTransientReserveAtKv`).
    const next = bills_mlx.adaptivePrefillWidth(config, kv_bits, pos, headroom, current, cap, st);
    if (next != current) {
        // Quote the number it compared: `prefillChunkCost` at this KV.
        log.info("[prefill] width {d} -> {d} at pos {d} (headroom {d} MB, cost {d} MB)\n", .{
            current,
            next,
            pos,
            headroom >> 20,
            bills_mlx.adaptiveChunkCost(config, kv_bits, next, pos, st.room, st.loop_end) >> 20,
        });
    }
    return next;
}


/// The hot cache is read once, as the published evictable atomic, never billed on top.
/// `model` is the requested model, whose own hot cache alone is credited; null credits none.
pub fn prefillAdmissionBill(config: *const model_mod.ModelConfig, model: ?*model_registry_mod.LoadedModel, prompt_len: usize, max_tokens: u32, kv_override: ?trunk.KVQuantConfig, unchunked_prefill: bool, prompt_tokens: ?[]const u32, warm: bills_mlx.WarmPrefix) AdmissionBill {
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
    const chosen: u32 = if (unchunked_prefill) 0 else bills_mlx.requestPrefillPick(config, seq, max_tokens, kv_bits, available, false, warm);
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
    const needed: u64 = bills_mlx.prefillNeededAtChunk(config, seq, max_tokens, kv_bits, chunk, warm);
    // The requested model's published gauge, never the cache: that is inference-thread state. Stale by at most one
    // entry, which is all a hint has to be. A prefill evicts only its own model's cache, so no other is credited.
    const sch = launch_state.global_scheduler;
    const gauge: ?*prefix_cache_mod.HotCacheGauge = if (sch == null) null else if (model) |m| &m.hot_gauge else null;
    const evictable: u64 = if (gauge) |g| g.resident.load(.monotonic) else 0;
    // Prompt-aware when the caller has the ids: an entry this prompt could not restore from is
    // genuinely evictable.
    const reclaimable: u64 = if (gauge) |g|
        if (prompt_tokens) |toks| g.reclaimableFor(sch.?.io, toks) else g.reclaimable.load(.monotonic)
    else
        0;
    return creditedAdmissionBill(config, needed, available, evictable, reclaimable, chunk);
}


/// PURE: the bill with the hot-cache credits on an arch that evicts to admit
/// (`admissionEvictsHotCache`). Elsewhere both credits are zero, so both admit arms go dead and
/// the single `needed > available` refusal stands. The publishers stay on every arch.
pub fn creditedAdmissionBill(config: *const model_mod.ModelConfig, needed: u64, available: u64, evictable: u64, reclaimable: u64, chunk: u64) AdmissionBill {
    if (!config.admissionEvictsHotCache()) {
        return .{ .needed = needed, .available = available, .chunk = chunk, .smaller_pack = config.smaller_pack, .lendable = bills_mlx.lendableBytes(config) };
    }
    return .{ .needed = needed, .available = available, .evictable = evictable, .reclaimable = reclaimable, .chunk = chunk, .smaller_pack = config.smaller_pack, .lendable = bills_mlx.lendableBytes(config) };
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
    const gen = model_registry_mod.load_generation.load(.monotonic);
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
pub fn prefillBillNumbersNow(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: trunk.KVQuantConfig, unchunked_prefill: bool, enable_mtp: bool) services_mod.MemoryBill {
    const bill = prefillAdmissionBill(config, null, prompt_len, max_tokens, kv_cfg, unchunked_prefill, null, .{ .mtp_on = enable_mtp });
    const kv_bits: u64 = if (kv_cfg.scheme == .off) 16 else kv_cfg.bits;
    return .{ .needed = bill.needed, .available = bill.available, .commit = bills_mlx.admissionCommitBytes(config, prompt_len, max_tokens, kv_bits, bill.chunk, .{ .mtp_on = enable_mtp }), .held = bill.needed -| bills_mlx.billMargin(config) };
}


/// The inference thread's refusal, quoting the numbers it compared.
pub fn logPrefillRefusal(config: *const model_mod.ModelConfig, model: ?*model_registry_mod.LoadedModel, prompt_len: usize, max_tokens: u32, kv_cfg: trunk.KVQuantConfig, unchunked_prefill: bool, warm_matched: u64, warm_capacity: u64, warm_will_donate: bool, enable_mtp: bool, checkpoints: services_mod.CheckpointPlan) ?model_registry_mod.MemoryContextRefusal {
    if (config.static_ledger != null) return null;
    // The same warm inputs the probe was refused on, the checkout decision included.
    const warm = bills_mlx.WarmPrefix{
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
    const width_note: []const u8 = if (bills_mlx.perRequestPrefillChunkEnabled(config)) "the narrowest width tried" else "the pinned width";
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


fn refusedPick(pick: bills_ledger.ChunkBoundsPick) ![]const u8 {
    return switch (pick) {
        .refused => |line| line,
        else => error.TestExpectedRefusal,
    };
}


test "every enabled arch's bill is part of the build" {
    inline for (std.enums.values(arch_registry.Tag)) |tag| _ = arch_registry.Mod(tag).bill;
}


test "a load that fixed a chunk narrower than the SSD tier's hold grid walks and checkpoints at the grid, as an adaptive one does" {
    const model_load = @import("model_load.zig");
    for ([_]u32{ 512, 2048, 4096, 8192 }) |chunk| {
        var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .static_prefill_chunk = chunk };
        // No point is taken off the grid the tier holds its points on, and a chunk splits only on that grid.
        try std.testing.expectEqual(@as(u64, model_load.ssdHoldStride(&cfg, 256)), bills_mlx.walkStride(&cfg, 256, chunk));
        try std.testing.expectEqual(@as(usize, 8192), bills_mlx.walkStrideBase(&cfg, chunk, false));
        // A named max is the grid the owner asked for.
        cfg.overrides.prefill_chunk_max = 2048;
        try std.testing.expectEqual(@as(u64, model_load.ssdHoldStride(&cfg, 256)), bills_mlx.walkStride(&cfg, 256, @min(chunk, 2048)));
        try std.testing.expectEqual(@as(u64, 0), bills_mlx.walkStride(&cfg, 0, chunk));
    }
}


test "Sushi quant memory production context CPU audit" {
    const raw = std.c.getenv("SUSHI_MEMORY_AUDIT_MODEL") orelse return error.SkipZigTest;
    const path = std.mem.span(raw);
    var cfg = try model_mod.parseConfig(std.testing.io, std.testing.allocator, path);
    defer cfg.deinit(std.testing.allocator);
    const saved_ctx = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved_ctx;
    const saved_width = settings_resolve.launch;
    defer settings_resolve.launch = saved_width;
    launch_state.server_config.max_context_size = 500000;
    settings_resolve.launch = .{ .prefill_chunk_max = 2048, .prefill_chunk_min = 2048 };
    const budget: u64 = 16 << 30;
    const bill = loadServingBill(&cfg, budget).?;
    try std.testing.expectEqual(@as(u64, 8), bill.kv_bits);
    try std.testing.expect(bills_mlx.sushiContextBytesAt(&cfg, bill.max_context, 8).bytes <= budget);
    if (bill.max_context < cfg.contextCap()) try std.testing.expect(bills_mlx.sushiContextBytesAt(&cfg, bill.max_context + 1, 8).bytes > budget);
}


test "Sushi quant memory rejects an oversized context with an exact maximum at KV8" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const saved_ctx = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved_ctx;
    const saved_mtp = launch_state.configured_mtp;
    defer launch_state.configured_mtp = saved_mtp;
    const saved_kv = launch_state.configured_kv_quant;
    defer launch_state.configured_kv_quant = saved_kv;
    const saved_width = settings_resolve.launch;
    defer settings_resolve.launch = saved_width;
    launch_state.server_config.max_context_size = 500000;
    launch_state.configured_kv_quant = null;
    launch_state.configured_mtp = false;
    settings_resolve.launch = .{ .prefill_chunk_max = 2048, .prefill_chunk_min = 2048 };
    var cfg = fixtures.qwen4RequestTestConfig();
    cfg.expert_layout = .exl3_k4;
    const budget = bills_mlx.sushiContextBytesAt(&cfg, 128000, 8).bytes;
    const bill = loadServingBill(&cfg, budget).?;
    try std.testing.expectEqual(@as(u64, 8), bill.kv_bits);
    try std.testing.expectEqual(@as(u32, 500000), bill.requested_context);
    try std.testing.expect(bill.needed > budget);
    try std.testing.expectEqual(@as(u32, 128000), bill.max_context);
    try std.testing.expect(bills_mlx.sushiContextBytesAt(&cfg, bill.max_context, 8).bytes <= budget);
    try std.testing.expect(bills_mlx.sushiContextBytesAt(&cfg, bill.max_context + 1, 8).bytes > budget);
    try std.testing.expectEqual(@as(u64, 2048), bills_mlx.sushiContextBytesAt(&cfg, 128000, 8).chunk);
    try std.testing.expect(bills_mlx.maxSushiContextForBudget(&cfg, 4, budget) > bill.max_context);
    try std.testing.expectEqual(@as(u32, 0), bills_mlx.maxSushiContextForBudget(&cfg, 8, 0));
    launch_state.configured_mtp = true;
    try std.testing.expect(loadServingBill(&cfg, budget).?.max_context < bill.max_context);
    var mimo = try model_mod.parseConfigFromJson(std.testing.allocator, arch_config.fixtureConfig("mimo2") orelse return error.SkipZigTest);
    defer mimo.deinit(std.testing.allocator);
    mimo.expert_layout = .exl3_k4;
    const mimo_budget = bills_mlx.sushiContextBytesAt(&mimo, 64000, 8).bytes;
    const mimo_bill = loadServingBill(&mimo, mimo_budget).?;
    try std.testing.expectEqual(@as(u32, 64000), mimo_bill.max_context);
    launch_state.server_config.max_context_size = 0;
    cfg.overrides.ctx = 4096;
    cfg.overrides.kv_quant = trunk.KVQuantConfig.affine(4);
    const settings = loadServingBill(&cfg, budget).?;
    try std.testing.expectEqual(@as(u32, 4096), settings.requested_context);
    try std.testing.expectEqual(@as(u64, 4), settings.kv_bits);
    launch_state.server_config.max_context_size = 8192;
    launch_state.configured_kv_quant = trunk.KVQuantConfig.affine(8);
    try std.testing.expectEqual(@as(u32, 8192), loadServingBill(&cfg, budget).?.requested_context);
    try std.testing.expectEqual(@as(u64, 8), loadServingBill(&cfg, budget).?.kv_bits);
    cfg.expert_layout = .mxfp4_individual;
    try std.testing.expectEqual(@as(?@import("scheduler/services.zig").LoadServingBill, null), loadServingBill(&cfg, budget));
    cfg.expert_layout = .exl3_k4;
    cfg.expert_streaming = true;
    try std.testing.expectEqual(@as(?@import("scheduler/services.zig").LoadServingBill, null), loadServingBill(&cfg, budget));
}


test "oneSessionEntryBytes: a ringed session is billed with its ring and every checkpoint an entry keeps" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = fixtures.mimoV2FlashBillConfig();
    const ctx: u64 = 454_656;
    cfg.pinned_context = @intCast(ctx);
    const ring = cfg.swaRingBytes() + prefix_cache_mod.RING_CHECKPOINT_MAX * cfg.swaRingCheckpointBytes();
    try t.expect(ring > 0);
    const entry = bills_mlx.oneSessionEntryBytes(&cfg, 8, ctx, 2048);
    try t.expectEqual(bills_policy.sessionBytesPerToken(&cfg, 8) * (ctx + bills_policy.PREFILL_CHUNK_LADDER[0]) + bills_policy.kvBytesPerTokenAtBits(ring, 8), entry);
    // Past the 2 GB default at kv8: the sessions that cold-prefilled every turn.
    try t.expect(entry > launch_state.PREFIX_CACHE_MEM_DEFAULT);
}


test "oneSessionFor: a full MiMo cache leaves a cold full-context prompt its bill at the pinned width" {
    const attn_kernels = @import("attn_kernels.zig");
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const GiB: u64 = 1 << 30;
    var cfg = fixtures.mimoV2FlashBillConfig();
    const ctx: u64 = 454_656;
    cfg.pinned_context = @intCast(ctx);
    const chunk: u64 = 2048;
    const weights: u64 = 97 * GiB;
    const ceiling: u64 = weights + 14 * GiB;
    const saved = launch_state.server_config.default_force_mtp;
    defer launch_state.server_config.default_force_mtp = saved;
    launch_state.server_config.default_force_mtp = false;
    // Off, then the served default: the heads on for every request that leaves MTP out.
    for ([_]?bool{ false, null }) |mtp| {
        cfg.overrides.mtp = mtp;
        const ask = bills_policy.defaultPrefixCacheAsk(launch_state.PREFIX_CACHE_MEM_DEFAULT, false, bills_mlx.oneSessionFor(&cfg, 8, ceiling, weights, 0, ctx, chunk).ask());
        try t.expect(ask > launch_state.PREFIX_CACHE_MEM_DEFAULT);
        // The ungated arch refuses rather than evicts to admit, so the cache must not take that bill.
        try t.expect(bills_mlx.prefillNeededAtChunk(&cfg, ctx, 0, 8, chunk, .{ .mtp_on = mtp == null }) <= ceiling - weights - ask);
    }
    try t.expect(bills_mlx.oneSessionFor(&cfg, 8, ceiling, weights, 0, ctx, chunk).bill > bills_mlx.prefillNeededAtChunk(&cfg, ctx, 0, 8, chunk, .{}));
}


test "a load's served warm prefills at most the widest ladder chunk the headroom holds with nothing borrowed, stepping down as it shrinks" {
    const t = std.testing;
    var cfg = fixtures.qwen4ExpLive364kConfig();
    cfg.expert_borrow_bytes = 4 << 30;
    const kv_bits: u64 = 8;
    const unborrowed = struct {
        fn cost(c: *const model_mod.ModelConfig, w: u64) u64 {
            var own = c.*;
            own.expert_borrow_bytes = 0;
            return bills_mlx.prefillChunkCost(&own, 8, w, 0, .{});
        }
    }.cost;
    try t.expectEqual(@as(u32, 8192), bills_mlx.widestChunkAdmitted(&cfg, kv_bits, 8192, std.math.maxInt(u64)));
    try t.expectEqual(@as(u32, 4096), bills_mlx.widestChunkAdmitted(&cfg, kv_bits, 8192, unborrowed(&cfg, 8192) - 1));
    try t.expectEqual(@as(u32, 4096), bills_mlx.widestChunkAdmitted(&cfg, kv_bits, 8192, unborrowed(&cfg, 4096)));
    try t.expectEqual(@as(u32, 2048), bills_mlx.widestChunkAdmitted(&cfg, kv_bits, 2048, std.math.maxInt(u64)));
    try t.expectEqual(@as(u32, 0), bills_mlx.widestChunkAdmitted(&cfg, kv_bits, 8192, unborrowed(&cfg, 512) - 1));
}


test "planHotCache: the budget is MONOTONE in the ask" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // The defect: a bigger ask stepped the chunk down, shrank the reserve and bought MORE cache
    // (10GB -> 3873 MB, 24GB -> 5703 MB, same box).
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const cfg = fixtures.longCtxTestConfig();
    const kv_bits: u64 = 8;
    const ctx_tokens: u64 = 262144;
    const weights: u64 = 69 * GiB;
    const ceiling: u64 = weights + 28_909 * (1 << 20);

    var prev: u64 = 0;
    var ask: u64 = GiB;
    while (ask <= 64 * GiB) : (ask += GiB) {
        const plan = bills_mlx.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, 0, ask, 0);
        try t.expect(plan.budget >= prev);
        try t.expect(plan.budget <= @max((ceiling -| weights) -| plan.ctx_kv -| plan.reserve, 1));
        prev = plan.budget;
    }

    // The two live asks now agree: the sizer no longer sees the ask.
    const at10 = bills_mlx.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, 0, 10 * GiB, 0);
    const at24 = bills_mlx.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, 0, 24 * GiB, 0);
    try t.expect(at24.budget >= at10.budget);
    try t.expectEqual(at10.chunk, at24.chunk);
}


test "planHotCache: an out-of-the-box boot gets the whole remaining headroom, never the 1-byte floor" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // One boot with no flags: `requested == 0` used to hand the sizer a zero reserve, so it took
    // a wide rung and the clamp returned its 1-byte floor.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const cfg = fixtures.longCtxTestConfig();
    const kv_bits: u64 = 8;
    const weights: u64 = 69 * GiB;
    const ceiling: u64 = weights + 28_909 * (1 << 20);
    const ctx_tokens: u64 = 262144;
    const per_tok: u64 = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) + bills_policy.statePerTokenBilled(&cfg);
    const sizer_ctx_kv: u64 = per_tok * ctx_tokens + cfg.qsaRingBytes();

    const boot = bills_mlx.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, sizer_ctx_kv, 0, 0);
    // Everything left over: the cache is the residual claimant.
    try t.expectEqual(@max((ceiling -| weights) -| boot.ctx_kv -| boot.reserve, 1), boot.budget);
    // A cache worth having, or the ladder bottomed out and the box is too small.
    try t.expect(boot.budget >= bills_policy.HOT_CACHE_FLOOR_BYTES or
        boot.chunk == bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1]);

    // The rung is the widest that clears both ask-independent bars.
    const serving: u64 = ceiling - weights;
    const cap: u64 = @min(serving / bills_mlx.PREFILL_RESERVE_BUDGET_SHARE, (serving -| sizer_ctx_kv) -| bills_policy.HOT_CACHE_FLOOR_BYTES);
    for (bills_policy.PREFILL_CHUNK_LADDER) |c| {
        if (c <= boot.chunk) break;
        try t.expect(bills_mlx.prefillTransientReserve(&cfg, kv_bits, c) > cap);
    }

    // An explicit ask can only take a slice of the same headroom.
    const huge = bills_mlx.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, sizer_ctx_kv, 1024 * GiB, 0);
    try t.expectEqual(boot.budget, huge.budget);
    try t.expect(bills_mlx.planHotCache(&cfg, kv_bits, ceiling, weights, ctx_tokens, sizer_ctx_kv, 4 * GiB, 0).budget <= boot.budget);
}


test "a given --prefill-chunk-max is the widest chunk a request may run, not a pin" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    var cfg = fixtures.longCtxTestConfig();
    cfg.head_dim = 128; // fused dim: boundedPrefillChunk returns its base untouched
    const kv_bits: u64 = 8;
    const weights: u64 = 69 * GiB;
    // Squeezed so the machine sizer would step below the flag.
    const ceiling: u64 = weights + 6 * GiB;

    const launch_was = settings_resolve.launch;
    defer settings_resolve.launch = launch_was;
    settings_resolve.launch = .{ .prefill_chunk_max = 4096 };
    try t.expectEqual(@as(u32, 4096), bills_ledger.chunkBoundsOf(&cfg).max);
    const sized = bills_mlx.resolvePrefillChunk(&cfg, kv_bits, ceiling, weights, 0, 0);
    try t.expect(sized < 4096); // the machine would have narrowed it

    // The sizer's width inside the bounds is what the load pins: a squeezed box still sizes down.
    try t.expectEqual(sized, switch (bills_ledger.loadChunkWithin(bills_ledger.chunkBoundsOf(&cfg), sized)) {
        .chunk => |c| c,
        .refused => unreachable,
    });
    // A bill given the named max uses it: the load's override is the width, not the sizer's.
    try t.expectEqual(@as(u32, 4096), bills_mlx.billedPrefillChunk(&cfg, kv_bits, ceiling, weights, 0, 0, 4096));

    // The other reader agrees the forward's width is the rung, never wider than the max.
    try t.expectEqual(@as(usize, 4096), prefill_plan.effectivePrefillChunk(
        cfg.prefillScoreHeadDim(),
        cfg.num_attention_heads,
        40_000,
        cfg.has_sliding_window,
        cfg.isMoe(),
        cfg.longCtxGated(),
        4096,
        bills_ledger.checkpointStrideBase(&cfg),
        bills_ledger.chunkBoundsOf(&cfg).max_given,
    ));

    // With the per-request ladder off the pin is the width, and the clamp reserves it; on the ladder it
    // only caps a width every request re-bills (`clampReserveWidth`).
    bills_mlx.per_request_chunk_override = false;
    defer bills_mlx.per_request_chunk_override = null;
    const plan = bills_mlx.planHotCache(&cfg, kv_bits, ceiling, weights, 8192, 0, 2 * GiB, 4096);
    try t.expectEqual(@as(u32, 4096), plan.chunk);
    try t.expectEqual(bills_mlx.prefillTransientReserve(&cfg, kv_bits, 4096), plan.reserve);
    try t.expect(plan.reserve > bills_mlx.prefillTransientReserve(&cfg, kv_bits, sized));
}


test "an auto context never passes the model's max_kv_tokens: the model's window is held to it, and an unset cap leaves it" {
    const t = std.testing;
    var cfg = model_mod.ModelConfig{ .max_position_embeddings = 1 << 20 };
    cfg.max_kv_tokens = 4096;
    try t.expectEqual(@as(u32, 4096), cfg.contextCap());
    cfg.max_kv_tokens = 1 << 30;
    try t.expectEqual(@as(u32, 1 << 20), cfg.contextCap());
    cfg.max_kv_tokens = 0;
    try t.expectEqual(@as(u32, 1 << 20), cfg.contextCap());
}


test "prefillMemoryNeeded: the wider chunk bills every chunk-scaled term at the wider width" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.qwen4RequestTestConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 300_000;
    const ffn: u64 = bills_mlx.prefillFfnWidth(&cfg);
    const stream: u64 = bills_mlx.prefillStreamBytesPerToken(&cfg);
    const dq: u64 = bills_mlx.prefillDequantWeightBytes(&cfg);
    const keys: u64 = cfg.prefillAttnKeys(seq);

    const narrow = bills_mlx.prefillMemoryNeeded(seq, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.kvBytesPerToken(), cfg.head_dim, cfg.prefillScoreHeadDim(), cfg.hidden_size, ffn, kv_bits, 4096, keys, stream, dq, .{});
    const wide = bills_mlx.prefillMemoryNeeded(seq, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.kvBytesPerToken(), cfg.head_dim, cfg.prefillScoreHeadDim(), cfg.hidden_size, ffn, kv_bits, 8192, keys, stream, dq, .{});

    const mlp_step: u64 = 8 * 4096 * @max(@as(u64, cfg.hidden_size), ffn) * 2;
    const envelope_step: u64 = @max(3 * mlp_step, mlp_step + 4096 * stream);
    try t.expect(wide >= narrow + envelope_step * 5 / 4);
    try t.expect(bills_mlx.qsaMaskBytes(&cfg, 8192, seq) > bills_mlx.qsaMaskBytes(&cfg, 4096, seq));
}


test "a given --prefill-chunk-max is the widest width a request may run, not a pin (MiMo)" {
    const attn_kernels = @import("attn_kernels.zig");
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const launch_was = settings_resolve.launch;
    defer settings_resolve.launch = launch_was;
    // The live shape: MiMo, `--prefill-chunk-max 4096`, a 139,717-token turn.
    const cfg = fixtures.mimoV2FlashBillConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 139_717;
    const pin: u32 = 2048;
    settings_resolve.launch = .{ .prefill_chunk_max = 4096 };
    const at_n = bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 4096, .{});
    const at_2048 = bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 2048, .{});
    const at_floor = bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 512, .{});
    try t.expect(at_2048 < at_n);

    // N when it fits, however roomy: never wider.
    try t.expectEqual(@as(u32, 4096), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, at_n, pin, .{}));
    try t.expectEqual(@as(u32, 4096), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, 200 << 30, pin, .{}));
    // Memory that fits only 2048 runs 2048 instead of refusing.
    try t.expectEqual(@as(u32, 2048), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, at_n - 1, pin, .{}));
    try t.expectEqual(@as(u32, 2048), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, at_2048, pin, .{}));
    // Nothing fits: the floor, whose bill the guard then refuses.
    const floor_w = bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, at_floor - 1, pin, .{});
    try t.expectEqual(@as(u32, 512), floor_w);
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(.{ .needed = bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, floor_w, .{}), .available = at_floor - 1 }));

    // The bill and the forward run the one width the pick names.
    const pick = bills_mlx.requestPrefillPick(&cfg, seq, 2048, kv_bits, at_2048, false, .{});
    try t.expectEqual(@as(u32, 2048), pick);
    try t.expectEqual(@as(usize, pick), prefill_plan.requestPrefillChunk(cfg.prefillScoreHeadDim(), cfg.num_attention_heads, seq, cfg.has_sliding_window, cfg.isMoe(), cfg.longCtxGated(), pick, bills_ledger.chunkBoundsOf(&cfg).max, true));

    // A narrower max is the cap for every rung; a min raises the floor every rung steps down to.
    settings_resolve.launch = .{ .prefill_chunk_max = 2048 };
    try t.expectEqual(@as(u32, 2048), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, 200 << 30, pin, .{}));
    settings_resolve.launch = .{ .prefill_chunk_max = 4096, .prefill_chunk_min = 1024 };
    try t.expectEqual(@as(u32, 1024), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, 0, pin, .{}));

    // Per-request picking off: the load-time pin is the width, inside the bounds; unpinned, the max.
    settings_resolve.launch = .{ .prefill_chunk_max = 4096 };
    bills_mlx.per_request_chunk_override = false;
    defer bills_mlx.per_request_chunk_override = null;
    const off = bills_mlx.requestPrefillPick(&cfg, seq, 2048, kv_bits, 0, false, .{});
    try t.expectEqual(@as(u32, 4096), off);
    try t.expectEqual(@as(usize, 4096), prefill_plan.requestPrefillChunk(cfg.prefillScoreHeadDim(), cfg.num_attention_heads, seq, cfg.has_sliding_window, cfg.isMoe(), cfg.longCtxGated(), off, bills_ledger.chunkBoundsOf(&cfg).max, true));
}


test "admissionLogLevel: free on the first request after a load and at the edge, quiet in the middle" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;

    // A fresh load is always free.
    try t.expectEqual(log.Level.info, admissionLogLevel(1 * GiB, 100 * GiB, true));

    // Inside 10% of what is available.
    try t.expectEqual(log.Level.info, admissionLogLevel(95 * GiB, 100 * GiB, false));
    try t.expectEqual(log.Level.info, admissionLogLevel(120 * GiB, 100 * GiB, false)); // already over
    // The boundary itself: exactly 0.9 is quiet.
    try t.expectEqual(log.Level.debug, admissionLogLevel(90 * GiB, 100 * GiB, false));
    try t.expectEqual(log.Level.info, admissionLogLevel(90 * GiB + 1, 100 * GiB, false));

    try t.expectEqual(log.Level.debug, admissionLogLevel(1 * GiB, 100 * GiB, false));

    try t.expectEqual(log.Level.info, admissionLogLevel(1 * GiB, 0, false));

    try t.expectEqual(log.Level.info, admissionLogLevel(std.math.maxInt(u64), 1, false));
    try t.expectEqual(log.Level.debug, admissionLogLevel(1, std.math.maxInt(u64), false));
}


test "admissionVerdict names the same three arms the guard acts on" {
    const t = std.testing;
    try t.expectEqual(AdmissionVerdict.admit, admissionVerdict(.{ .needed = 10, .available = 20 }));
    try t.expectEqual(AdmissionVerdict.admit, admissionVerdict(.{ .needed = 20, .available = 20 }));
    // Fits once the cache gives back what it can prove: `reclaimable`, never `evictable`.
    try t.expectEqual(AdmissionVerdict.evict, admissionVerdict(.{ .needed = 30, .available = 20, .reclaimable = 10 }));
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(.{ .needed = 30, .available = 20, .evictable = 1000, .reclaimable = 0 }));
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(.{ .needed = 100, .available = 20, .reclaimable = 10 }));

    try t.expectEqualStrings("admit", AdmissionVerdict.admit.name());
    try t.expectEqualStrings("evict", AdmissionVerdict.evict.name());
    try t.expectEqualStrings("refuse", AdmissionVerdict.refuse.name());
}


test "a prompt that does not fit unloads idle models, oldest first, until it fits" {
    const t = std.testing;
    const Fake = struct {
        bill: AdmissionBill,
        idle: []const u64, // resident bytes, least recently used first
        unloaded: usize = 0,
        fn unloadOne(f: *@This()) bool {
            if (f.unloaded == f.idle.len) return false;
            f.bill.available += f.idle[f.unloaded];
            f.unloaded += 1;
            return true;
        }
    };
    // Already fits: nothing is unloaded.
    var a = Fake{ .bill = .{ .needed = 5, .available = 9 }, .idle = &.{ 15, 3 } };
    try t.expect(fitAfterUnloadingIdle(&a.bill, &a, Fake.unloadOne));
    try t.expectEqual(@as(usize, 0), a.unloaded);
    // One idle model is enough: the second stays resident.
    var b = Fake{ .bill = .{ .needed = 10_558, .available = 9_466 }, .idle = &.{ 14_730, 8_000 } };
    try t.expect(fitAfterUnloadingIdle(&b.bill, &b, Fake.unloadOne));
    try t.expectEqual(@as(usize, 1), b.unloaded);
    // Every idle model goes and it still does not fit: refused.
    var c = Fake{ .bill = .{ .needed = 50, .available = 9 }, .idle = &.{ 15, 3 } };
    try t.expect(!fitAfterUnloadingIdle(&c.bill, &c, Fake.unloadOne));
    try t.expectEqual(@as(usize, 2), c.unloaded);
}


test "a refusal names the credit it COMPARED, never the residency it cannot take" {
    const t = std.testing;
    const mb: u64 = 1024 * 1024;

    // The live shape: the whole residency is the checked-out entry.
    const pinned_only = AdmissionBill{
        .needed = 13_664 * mb,
        .available = 13_374 * mb,
        .evictable = 7_802 * mb,
        .reclaimable = 0,
        .chunk = 512,
    };
    try t.expectEqual(@as(u64, 0), pinned_only.evictionCredit());
    try t.expectEqual(7_802 * mb, pinnedResidentBytes(pinned_only));
    try t.expect(!pinned_only.fits());
    try t.expect(!pinned_only.fitsAfterEviction());
    try t.expectEqual(
        pinned_only.needed <= pinned_only.available +| pinned_only.evictionCredit(),
        pinned_only.fitsAfterEviction(),
    );

    // The same residency, genuinely reclaimable: the credit is real and the request is admitted to evict.
    var reclaimable = pinned_only;
    reclaimable.reclaimable = 7_802 * mb;
    try t.expectEqual(7_802 * mb, reclaimable.evictionCredit());
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(reclaimable));
    try t.expect(reclaimable.fitsAfterEviction());
}


test "every served model advertises 93% of the memory ceiling, capped at its own maximum" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2") or !fixtures.archBuilt("glm5")) return error.SkipZigTest;
    const t = testing;
    var qwen = try model_mod.parseConfigFromJson(t.allocator, @embedFile("fixtures/model-configs/qwen4_exp.json"));
    defer qwen.deinit(t.allocator);
    var mimo = try model_mod.parseConfigFromJson(t.allocator, arch_config.fixtureConfig("mimo2") orelse return error.SkipZigTest);
    defer mimo.deinit(t.allocator);
    var glm = try model_mod.parseConfigFromJson(t.allocator, @embedFile("fixtures/glm5_config.json"));
    defer glm.deinit(t.allocator);
    for ([_]*const model_mod.ModelConfig{ &qwen, &mimo, &glm }) |cfg| {
        try t.expectEqual(@as(u32, 1_048_576), cfg.contextCap());
        try t.expectEqual(@as(u32, 88064), bills_policy.autoContextFrom(94729, cfg.contextCap(), 0));
        try t.expectEqual(cfg.contextCap(), bills_policy.autoContextFrom(4_000_000, cfg.contextCap(), 0));
        try t.expectEqual(@as(u32, 974_848), bills_policy.autoContextFrom(1_048_576, cfg.contextCap(), 0));
    }
}


test "expertPoolBytes: only DeepSeek-V4.1 takes a ledger pool, within the RAM-wide cap" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2") or !fixtures.archBuilt("glm5") or !fixtures.archBuilt("dsv41")) return error.SkipZigTest;
    const ds = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
    try testing.expect(ds.expertPoolBytes() > 0);
    try testing.expect(ds.expertPoolBytes() <= bills_machine.mlxCacheLimitBytes(128 << 30));
    for ([_][]const u8{ "qwen4_exp", "mimo_v2", "glm5_next" }) |arch| {
        const c = model_mod.ModelConfig{ .model_type = arch };
        try testing.expectEqual(@as(u64, 0), c.expertPoolBytes());
    }
}


test "kvBytesPerToken bills only the CACHING layers, at the arch's own K and V widths" {
    const t = std.testing;
    // Uniform arch: every layer caches, K and V are both head_dim wide.
    var dense = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    dense.num_hidden_layers = 24;
    dense.num_key_value_heads = 8;
    dense.head_dim = 128;
    try t.expectEqual(@as(u32, 24), dense.attnCacheLayerCount());
    try t.expectEqual(@as(u64, 24 * 8 * 256 * 2), dense.kvBytesPerToken());

    // A hybrid with 6 of 24 layers attention, whose MLA stores
    // a 192-wide key against a 128-wide value. Billing it as a uniform arch
    // charged 196608 B/token against a real 61440 — a 3.2x over-bill that
    // pinned auto-context to under a third of what fits.
    var ling = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    ling.num_hidden_layers = 24;
    ling.num_attention_heads = 16;
    ling.num_key_value_heads = 16;
    ling.head_dim = 128;
    ling.full_attention_interval = 4;
    ling.mla_kv_lora_rank = 512;
    ling.mla_qk_nope_head_dim = 128;
    ling.mla_qk_rope_head_dim = 64;
    ling.mla_v_head_dim = 128;
    try t.expectEqual(@as(u32, 6), ling.attnCacheLayerCount());
    try t.expectEqual(@as(u64, 6 * 16 * (192 + 128) * 2), ling.kvBytesPerToken());
    try t.expect(ling.kvBytesPerToken() * 3 < 24 * 2 * 16 * 128 * 2);

    // MLA caches per ATTENTION head — it decompresses the latent to all of
    // them, so there is no grouping to bill against. Ling 3.0 ships 16/16, so
    // only an asymmetric config can tell the two spellings apart, and reading
    // `num_key_value_heads` here UNDER-bills (2 of 16 heads = 8x light) —
    // which surfaces as an uncatchable Metal OOM, not a refusal.
    var mla_grouped = ling;
    mla_grouped.num_key_value_heads = 2;
    try t.expectEqual(@as(u64, 6 * 16 * (192 + 128) * 2), mla_grouped.kvBytesPerToken());
    // ...while a NON-MLA arch still bills its KV heads, grouping and all.
    var gqa = dense;
    gqa.num_attention_heads = 32;
    gqa.num_key_value_heads = 8;
    try t.expectEqual(@as(u64, 24 * 8 * 256 * 2), gqa.kvBytesPerToken());

    // A hybrid WITHOUT MLA still drops its linear layers from the bill.
    var gdn = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    gdn.num_hidden_layers = 40;
    gdn.num_key_value_heads = 2;
    gdn.head_dim = 256;
    gdn.full_attention_interval = 4;
    try t.expectEqual(@as(u32, 10), gdn.attnCacheLayerCount());
    try t.expectEqual(@as(u64, 10 * 2 * 512 * 2), gdn.kvBytesPerToken());
}


test "prefillMemoryNeeded: quantized KV is billed at its real width, not fp16" {
    const attn_kernels = @import("attn_kernels.zig");
    const t = std.testing;
    attn_kernels.fused256_override = false;
    defer attn_kernels.fused256_override = null;
    // 26B-A4B shape at 100K ctx, chunk 512 (what the bounded chunk picks there).
    // fp16: kv 30x2x100000x8x256x2 = 24.576 GB; scores 16x512x100000x2 = 1.6384 GB;
    //       mlp 3x8x512x2816x2 = 69.2 MB; x1.25 margin.
    try t.expectEqual(
        @as(u64, 32_854_507_520 + 671_088_640),
        bills_mlx.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{}),
    );
    // 4-bit: kv billed at (2*4+1)/16 bytes/elem (payload + group scale/bias)
    // = 6.912 GB, plus the 0.8192 GB per-layer dense dequant transient.
    try t.expectEqual(
        @as(u64, 11_798_507_520 + 671_088_640),
        bills_mlx.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 4, 512, 100_000, 0, 0, .{}),
    );
    // Direction: quantized admission must be under half the fp16 bill.
    try t.expect(bills_mlx.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 4, 512, 100_000, 0, 0, .{}) * 2 <
        bills_mlx.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{}));
}


test "prefillMemoryNeeded: working set is chunk-bounded — the 255K MoE prompt is admittable" {
    const attn_kernels = @import("attn_kernels.zig");
    const t = std.testing;
    attn_kernels.fused256_override = false;
    defer attn_kernels.fused256_override = null;
    // The PR-#69 failure case: Qwen3.6-35B-A3B shape (whose checkpoint OMITS
    // intermediate_size, so the struct default 15360 leaks into ffn) at 262144
    // tokens with 4-bit KV. kv 6.04 GB + scores 4.29 GB + dequant 0.54 GB +
    // mlp 0.377 GB, x1.25 = ~13.1 GiB — admittable on a big Mac.
    const needed = bills_mlx.prefillMemoryNeeded(262_144, 16, 2, 81920, 256, 256, 2048, 15360, 4, 512, 262_144, 0, 0, .{});
    try t.expectEqual(@as(u64, 14_061_404_160 + 671_088_640), needed);
    try t.expect(needed < 16 << 30);
    // A seq-scaled envelope (8 x seq x ffn x 2 working bytes, ~64 GB, on top
    // of fp16 KV, ~21.5 GB) would refuse this prompt with a spurious 400.
    const old_estimate: u64 = (40 * 2 * 262_144 * 2 * 256 * 2 + 8 * 262_144 * 15360 * 2) * 5 / 4;
    try t.expect(needed < old_estimate / 7);
}


test "prefillMemoryNeeded: unfused head dims bill the materialized score scratch" {
    const attn_kernels = @import("attn_kernels.zig");
    const t = std.testing;
    attn_kernels.fused256_override = false;
    defer attn_kernels.fused256_override = null;
    // Same shape, head_dim 128 vs 256 (kv scaled by hdim too, so compare the
    // full bills computed by hand): hd=128 fp16 -> kv 12.288 GB + 0 scores +
    // mlp 69.2 MB, x1.25.
    try t.expectEqual(
        @as(u64, 15_446_507_520 + 671_088_640),
        bills_mlx.prefillMemoryNeeded(100_000, 16, 8, 122880, 128, 128, 2816, 2112, 16, 512, 100_000, 0, 0, .{}),
    );
    // hd=256 adds the [heads, chunk, seq] score tensor (the guard must see
    // what the composed SDPA path actually allocates). Decomposition: the
    // hd-128 bill + the KV doubling from 128->256 (12.288 GB x1.25) + the
    // score tensor (16x512x100000x2 = 1.6384 GB x1.25).
    const with_scores = bills_mlx.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{});
    try t.expectEqual(@as(u64, 15_446_507_520 + 671_088_640 + 15_360_000_000 + 2_048_000_000), with_scores);
}


test "prefillMemoryNeeded: the SCORE width decides the score term, not the stored width" {
    const attn_kernels = @import("attn_kernels.zig");
    // MLA contracts scores over qk_head_dim 192 while storing
    // values at v_head_dim 128 and declaring head_dim 128. mlx has a fused
    // vector kernel for that pair at DECODE and falls back to the composed
    // path at prefill widths, so the [heads, chunk, seq] score tensor is real —
    // but `prefillHeadDimFused(128)` is true, so passing the stored width for
    // both billed it at ZERO. Under-billing ends in an uncatchable Metal OOM
    // instead of a 400, which is the whole reason this guard exists.
    const t = std.testing;
    const kv_per_tok: u64 = 6 * 16 * (192 + 128) * 2; // 6 caching layers of 24
    const stored: u64 = 128;
    const scored: u64 = 192;
    // `sushi_attn_pd` serves qk 192 now, so the composed sheet survives only
    // under the kill switch — which is precisely where confusing the two
    // widths would zero a sheet that is really there.
    attn_kernels.fused256_override = false;
    defer attn_kernels.fused256_override = null;
    const honest = bills_mlx.prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, stored, scored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{});
    const blind = bills_mlx.prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, stored, stored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{});
    // The difference is exactly the score tensor: heads x chunk x seq x 2, x1.25.
    const score_bytes: u64 = 16 * 4096 * 32_768 * 2;
    try t.expectEqual(honest - blind, score_bytes * 5 / 4);
    try t.expect(honest > 2 * blind);
    // The two widths are independent: at fp16 (no dequant transient) the
    // stored width touches nothing the score term reads.
    try t.expectEqual(
        honest,
        bills_mlx.prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, scored, scored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{}),
    );
    // With the kernel serving the width there is no sheet to attribute, so the
    // two widths agree — at zero, not by accident.
    attn_kernels.fused256_override = true;
    try t.expectEqual(
        blind,
        bills_mlx.prefillMemoryNeeded(32_768, 16, 16, kv_per_tok, stored, scored, 1536, 4608, 16, 4096, 32_768, 0, 0, .{}),
    );
}


test "prefillMemoryNeeded: fused hd-256 kernel drops the score bill, keeps KV + dequant" {
    const attn_kernels = @import("attn_kernels.zig");
    const t = std.testing;
    // Default (sushi_attn_p256 active): the composed score scratch never exists,
    // so hd 256 bills exactly the hd-256 KV + mlp — the unfused bill minus the
    // 1.6384 GB x1.25 score term from the test above.
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    try t.expectEqual(
        @as(u64, 32_854_507_520 + 671_088_640 - 2_048_000_000),
        bills_mlx.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 16, 512, 100_000, 0, 0, .{}),
    );
    // The quantized-KV dequant transient is a denseView property, NOT a score
    // property — it must survive the fused kernel (fires on every kv-quant
    // request regardless of head_dim).
    try t.expectEqual(
        @as(u64, 11_798_507_520 + 671_088_640 - 2_048_000_000),
        bills_mlx.prefillMemoryNeeded(100_000, 16, 8, 245760, 256, 256, 2816, 2112, 4, 512, 100_000, 0, 0, .{}),
    );
}


test "prefillMemoryNeeded: a GDN trunk's prefill peaks stay covered" {
    const attn_kernels = @import("attn_kernels.zig");
    // Peak GPU bytes above steady state for ONE request on a clean boot
    // (prefix cache off, `--no-mtp --no-drafter`, /props
    // peak_bytes minus active_bytes, M4 Max) — byte-identical across repeat
    // boots, so these are exact figures, not samples. An estimate BELOW a peak
    // we have actually seen ends in an uncatchable Metal OOM instead of a 400.
    // The rows are the measured peaks minus the exact conv_state pin the
    // compaction removed ((linear_layers - 5) x chunk x qkv x 2).
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;

    // Hidden 5120, ffn 17408, 64 layers / 16 caching, hd 256,
    // 48 GatedDeltaNet layers x (2x16x128 + 48x128) elems x 2 B of stream.
    const q27_stream: u64 = 5 * (2 * 16 * 128 + 48 * 128) * 2;
    const q27_dq: u64 = 3 * 17408 * 5120 * 2;
    try t.expect(bills_mlx.prefillMemoryNeeded(9320, 24, 4, 65536, 256, 256, 5120, 17408, 16, 2048, 9320, q27_stream, q27_dq, .{}) >= 2_174_449_280);
    try t.expect(bills_mlx.prefillMemoryNeeded(9270, 24, 4, 65536, 256, 256, 5120, 17408, 16, 8192, 9270, q27_stream, q27_dq, .{}) >= 3_623_797_120);
    // Hidden 2560, ffn 9216, 32 layers / 8 caching, 24 GDN layers.
    const q4_stream: u64 = 5 * (2 * 16 * 128 + 32 * 128) * 2;
    const q4_dq: u64 = 3 * 9216 * 2560 * 2;
    try t.expect(bills_mlx.prefillMemoryNeeded(9340, 16, 4, 32768, 256, 256, 2560, 9216, 16, 1024, 9340, q4_stream, q4_dq, .{}) >= 1_329_232_896);
    try t.expect(bills_mlx.prefillMemoryNeeded(9270, 16, 4, 32768, 256, 256, 2560, 9216, 16, 8192, 9270, q4_stream, q4_dq, .{}) >= 2_559_863_168);
    // A MoE trunk: hidden 2816, top_k 8 x moe 704.
    const g4_stream: u64 = 4 * 8 * 2 * (2816 + 704) * 2;
    const g4_dq: u64 = 3 * 5632 * 2816 * 2;
    try t.expect(bills_mlx.prefillMemoryNeeded(8204, 16, 8, 245760, 256, 256, 2816, 5632, 16, 4096, 8204, g4_stream, g4_dq, .{}) >= 3_960_000_000);
}


test "prefillMemoryNeeded: the new terms fire only where the measurement put them" {
    const attn_kernels = @import("attn_kernels.zig");
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const q27 = .{ .seq = 9320, .h = 24, .kvh = 4, .kvpt = 65536, .hd = 256, .hidden = 5120, .ffn = 17408 };
    const stream: u64 = 48 * (2 * 16 * 128 + 48 * 128) * 2;
    const dq: u64 = 3 * 17408 * 5120 * 2;

    // The stream term is per CHUNK-TOKEN: it scales with the forward width and
    // not with the prompt, which is what the whole chunk-bounded model says.
    const at2k = bills_mlx.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, stream, 0, .{});
    const at8k = bills_mlx.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 8192, q27.seq, stream, 0, .{});
    const flat2k = bills_mlx.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, 0, 0, .{});
    const mlp2k: u64 = 8 * 2048 * q27.ffn * 2;
    const floor: u64 = 512 * 1024 * 1024;
    // The stream arm wins on this arch — that IS the fix — so the bill is one
    // MLP envelope plus the streams, not the three-envelope floor.
    try t.expectEqual(@as(u64, (q27.seq * q27.kvpt + mlp2k + 2048 * stream + floor) * 5 / 4), at2k);
    try t.expectEqual(@as(u64, (q27.seq * q27.kvpt + 3 * mlp2k + floor) * 5 / 4), flat2k);
    try t.expect(at2k > flat2k);
    try t.expect(at8k > at2k);

    // A longer prompt at the same chunk adds KV only — the stream term does
    // not move, or it would be the per-token multiplier this class is about.
    const long = bills_mlx.prefillMemoryNeeded(4 * q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, 4 * q27.seq, stream, 0, .{});
    try t.expectEqual(long - at2k, 3 * q27.seq * q27.kvpt * 5 / 4);

    // The dequant-weight term is chunk-INDEPENDENT (it is weights) but only
    // bills where the route can fire: at or above PREFILL_DQ_GEMM_MIN_M.
    const dq_wide = bills_mlx.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, 0, dq, .{});
    try t.expectEqual(dq_wide - flat2k, dq * 5 / 4);
    const narrow_with = bills_mlx.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 1024, q27.seq, 0, dq, .{});
    const narrow_without = bills_mlx.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 1024, q27.seq, 0, 0, .{});
    try t.expectEqual(narrow_with, narrow_without);
    // A dense checkpoint passes 0 and is billed nothing for it.
    try t.expectEqual(flat2k, bills_mlx.prefillMemoryNeeded(q27.seq, q27.h, q27.kvh, q27.kvpt, q27.hd, q27.hd, q27.hidden, q27.ffn, 16, 2048, q27.seq, 0, 0, .{}));

    // An arch with neither keeps the 3-envelope bill it had, plus the floor —
    // no plain-attention arch's admission tightens by more than the floor.
    const dense_only = bills_mlx.prefillMemoryNeeded(9827, 32, 2, 53248, 128, 128, 6656, 19968, 16, 2048, 9827, 0, 0, .{});
    const pre_fix: u64 = (9827 * 53248 + 3 * 8 * 2048 * 19968 * 2) * 5 / 4;
    try t.expectEqual(dense_only - pre_fix, 512 * 1024 * 1024 * 5 / 4);
}


test "prefillDequantWeightBytes: affine-quantized weights only, and it reads the route's kill switch" {
    const verify_moe = @import("verify_moe.zig");
    const t = std.testing;
    var cfg = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    cfg.hidden_size = 6656;
    cfg.intermediate_size = 19968;
    cfg.intermediate_size_declared = true;
    cfg.quant_bits = 4;
    cfg.quant_mode = .affine;
    try t.expectEqual(@as(u64, 3 * 19968 * 6656 * 2), bills_mlx.prefillDequantWeightBytes(&cfg));

    // Dense bf16: the route never runs, and the measurement agrees — a bf16
    // checkpoint's prefill peak sits below the quantized one by this term.
    var dense = cfg;
    dense.quant_bits = 0;
    try t.expectEqual(@as(u64, 0), bills_mlx.prefillDequantWeightBytes(&dense));

    // Non-affine (mxfp4/mxfp8) stays in mlx_quantized_matmul — no dequantized
    // copy exists to bill.
    var mxfp8 = cfg;
    mxfp8.quant_mode = .mxfp8;
    try t.expectEqual(@as(u64, 0), bills_mlx.prefillDequantWeightBytes(&mxfp8));

    // The estimator must not bill an allocation the kill switch removed.
    verify_moe.prefill_dq_gemm_override = false;
    defer verify_moe.prefill_dq_gemm_override = null;
    try t.expectEqual(@as(u64, 0), bills_mlx.prefillDequantWeightBytes(&cfg));
}


test "prefillMemoryNeeded: a sparse-attention arch bills its KEY BOUND, not the whole prompt" {
    const attn_kernels = @import("attn_kernels.zig");
    const t = std.testing;
    // DeepSeek-V4-Flash shape (live 2026-07-31): 64 heads, ONE latent kv head,
    // 43 layers, head_dim 512 — outside every fused kernel, so the score term
    // fires. But DSV4 attends to sliding_window(128) + index_topk(512) + sink
    // keys per query, NEVER the whole prompt (`tk = wk + n_sel`). Billing a dense 5806-wide key axis put a 5806-token prompt at
    // ~10.3 GB and 400-rejected it on a 1M-context model with 8.6 GB free.
    // The live request verbatim: 5806 tokens at kv-quant 8, chunk 5632, with
    // 8629 MB free. Pre-fix it billed 10277 MB — a dense 5806-wide key axis
    // PLUS the 15360 intermediate_size struct default — and 400'd.
    const available: u64 = 8629 * 1024 * 1024;
    const before = bills_mlx.prefillMemoryNeeded(5806, 64, 1, 88064, 512, 512, 4096, 15360, 8, 5632, 5806, 0, 0, .{});
    try t.expectEqual(@as(u64, 10277 + 640), before / (1024 * 1024));
    try t.expect(before > available);
    // Fixed: 641 keys (window 128 + top-512 + sink) and the width the config
    // actually states (top_k 6 x moe_intermediate 2048 = 12288, what
    // prefillFfnWidth resolves for this checkpoint) — 4848 MB, admitted.
    const after = bills_mlx.prefillMemoryNeeded(5806, 64, 1, 88064, 512, 512, 4096, 12288, 8, 5632, 641, 0, 0, .{});
    try t.expectEqual(@as(u64, 4848 + 640), after / (1024 * 1024));
    try t.expect(after < available);
    // The score term is the ONLY one the key bound may touch: same call with a
    // fused head_dim has no score scratch, so the bound changes nothing.
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    try t.expectEqual(
        bills_mlx.prefillMemoryNeeded(5806, 64, 1, 44032, 256, 256, 4096, 2048, 8, 5632, 5806, 0, 0, .{}),
        bills_mlx.prefillMemoryNeeded(5806, 64, 1, 44032, 256, 256, 4096, 2048, 8, 5632, 641, 0, 0, .{}),
    );
}


test "the load-time bill prices the MTP head a served pack runs by default" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const saved_force = launch_state.server_config.default_force_mtp;
    defer launch_state.server_config.default_force_mtp = saved_force;
    launch_state.server_config.default_force_mtp = false;
    var cfg = fixtures.qwen4ExpOomConfig();
    cfg.overrides.mtp = null;
    const head = bills_policy.mtpHeadKvBytesPerToken(&cfg) + bills_policy.mtpHeadStateBytesPerToken(&cfg);
    try t.expect(head > 0);
    try t.expect(bills_policy.mtpHeadDefaultOn(&cfg));
    var off = cfg;
    off.overrides.mtp = false;
    try t.expect(!bills_policy.mtpHeadDefaultOn(&off));
    try t.expectEqual(bills_policy.sessionBytesPerToken(&off, 8) + head, bills_policy.sessionBytesPerToken(&cfg, 8));
    var streamed = cfg;
    streamed.expert_streaming = true;
    try t.expect(!bills_policy.mtpHeadDefaultOn(&streamed));
    // A streamed load that kept its head bills it like a resident one.
    streamed.stream_mtp_head = true;
    try t.expect(bills_policy.mtpHeadDefaultOn(&streamed));
    try t.expectEqual(bills_policy.sessionBytesPerToken(&off, 8) + head, bills_policy.sessionBytesPerToken(&streamed, 8));
}


test "the load-time bill drops the MTP head when Qwen's default round is DFlash2" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const saved_force = launch_state.server_config.default_force_mtp;
    defer launch_state.server_config.default_force_mtp = saved_force;
    launch_state.server_config.default_force_mtp = false;
    var cfg = fixtures.qwen4ExpOomConfig();
    cfg.overrides.mtp = null;
    const head = bills_policy.mtpHeadKvBytesPerToken(&cfg) + bills_policy.mtpHeadStateBytesPerToken(&cfg);
    const with_head = bills_policy.sessionBytesPerToken(&cfg, 8);
    var dflash = cfg;
    dflash.dflash.loaded = true;
    try t.expect(!bills_policy.mtpHeadDefaultOn(&dflash));
    try t.expectEqual(with_head - head, bills_policy.sessionBytesPerToken(&dflash, 8));
    // The auto-context bill reads the same default: no head terms at the rung it prices.
    const a = bills_mlx.sushiContextBytesAt(&cfg, 100_000, 8).bytes;
    const b = bills_mlx.sushiContextBytesAt(&dflash, 100_000, 8).bytes;
    try t.expect(b + 100_000 * head <= a + bills_mlx.dflashRequestBytes(&dflash, 4096));
    try t.expect(b < a + bills_mlx.dflashRequestBytes(&dflash, 8192));
    // A forced head still yields to the drafter by default, and `enable_drafter:false` bills it again.
    launch_state.server_config.default_force_mtp = true;
    try t.expectEqual(@as(u64, 0), prefillRequestTerms(&dflash, 100_000, 4096, 8, 4096, .{}).mtp_head_kv_bytes);
    try t.expect(prefillRequestTerms(&dflash, 100_000, 4096, 8, 4096, .{ .mtp_on = true }).mtp_head_kv_bytes > 0);
    try t.expect(prefillRequestTerms(&cfg, 100_000, 4096, 8, 4096, .{}).mtp_head_kv_bytes > 0);
}


test "the guard credits only PROVABLY reclaimable cache bytes, never the entry a restore will pin" {
    const t = std.testing;
    // The guard admitted on `available + evictable >= needed`, but the evictable 1,564 MB was
    // the one entry this prompt then restored from; the provable credit is residency minus the largest entry.
    const MB: u64 = 1024 * 1024;
    var bill = AdmissionBill{ .needed = 37_394 * MB, .available = 37_130 * MB, .evictable = 1_564 * MB, .reclaimable = 0 };
    try t.expect(!bill.fits());
    try t.expect(!bill.fitsAfterEviction()); // it DID, before this fix
    bill.reclaimable = 1_564 * MB;
    try t.expect(bill.fitsAfterEviction());
}


test "prefillHeadroomNow subtracts the SSD writer's staged HOST bytes" {
    // Staged host bytes come out of the same unified pool the widen bar reads.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(90 * GiB, bills_mlx.prefillHeadroomFrom(120 * GiB, 30 * GiB, 0));
    try t.expectEqual(89 * GiB, bills_mlx.prefillHeadroomFrom(120 * GiB, 30 * GiB, GiB));
    // Saturating: a permit larger than the headroom refuses every widen.
    try t.expectEqual(@as(u64, 0), bills_mlx.prefillHeadroomFrom(120 * GiB, 119 * GiB, 8 * GiB));
}


test "the published hot-cache budget is retired when the cache is dropped" {
    // The budget is per model, the global is process-wide.
    const t = std.testing;
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();
    bills_policy.publishResolvedPrefixCacheMem(4096);
    try t.expectEqual(@as(u64, 4096), bills_policy.resolvedPrefixCacheMem());
    bills_policy.clearResolvedPrefixCacheMem();
    // Back to the ask, the honest pre-load answer.
    try t.expectEqual(launch_state.prefix_cache_mem_bytes, bills_policy.resolvedPrefixCacheMem());

    // A resolved zero is a real budget (`--prefix-cache-mem 0` under SSD-first); the sentinel is maxInt.
    bills_policy.publishResolvedPrefixCacheMem(0);
    try t.expectEqual(@as(u64, 0), bills_policy.resolvedPrefixCacheMem());
    bills_policy.clearResolvedPrefixCacheMem();
    try t.expectEqual(launch_state.prefix_cache_mem_bytes, bills_policy.resolvedPrefixCacheMem());
}


test "pinnedResidentBytes names the entry a restore would share, and only that" {
    const t = std.testing;
    // Residency the eviction pass cannot return: the connection thread's one signal that this prompt is warm.
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(.{ .evictable = 0, .reclaimable = 0 }));
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(.{ .evictable = 4096, .reclaimable = 4096 }));
    // The live 768k reading: 24,826 MB resident, 10,294 MB reclaimable.
    const mb: u64 = 1024 * 1024;
    try t.expectEqual(@as(u64, 14_532 * mb), pinnedResidentBytes(.{ .evictable = 24_826 * mb, .reclaimable = 10_294 * mb }));
    // Saturating: the two numbers are published from different sites.
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(.{ .evictable = 1, .reclaimable = 2 }));
}


test "prefillChunkCap: the chunk sizer's two long-context changes are qwen4_exp-only" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("glm5")) return error.SkipZigTest;
    // Both sizer changes (dropping the ask, the ctx bar) moved the prefill width on every arch;
    // the ungated arithmetic is the previous `resolvePrefillChunk`.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const ceiling: u64 = 120 * GiB;
    const weights: u64 = 69 * GiB;
    const ask: u64 = 10 * GiB;
    const ctx_kv: u64 = 20 * GiB;

    // Every other arch: the ask is spoken for, the context is not, no HOT_CACHE_FLOOR.
    for ([_][]const u8{ "glm5_next", "not_a_served_arch" }) |mt| {
        var cfg = fixtures.longCtxTestConfig();
        cfg.model_type = mt;
        const baseline: u64 = (ceiling - (weights + ask)) / bills_mlx.PREFILL_RESERVE_BUDGET_SHARE;
        try t.expectEqual(baseline, bills_mlx.prefillChunkCap(&cfg, ceiling, weights, ctx_kv, ask));
        try t.expectEqual(baseline, bills_mlx.prefillChunkCap(&cfg, ceiling, weights, 48 * GiB, ask));
        try t.expect(bills_mlx.prefillChunkCap(&cfg, ceiling, weights, ctx_kv, 0) > baseline);
    }

    // qwen4_exp: the ask is ignored, and the ctx bar binds.
    var q4 = fixtures.longCtxTestConfig();
    q4.model_type = "qwen4_exp";
    const serving: u64 = ceiling - weights;
    const share_bar: u64 = serving / bills_mlx.PREFILL_RESERVE_BUDGET_SHARE;
    const want: u64 = @min(share_bar, (serving - ctx_kv) -| bills_policy.HOT_CACHE_FLOOR_BYTES);
    try t.expectEqual(want, bills_mlx.prefillChunkCap(&q4, ceiling, weights, ctx_kv, ask));
    try t.expectEqual(
        bills_mlx.prefillChunkCap(&q4, ceiling, weights, ctx_kv, 0),
        bills_mlx.prefillChunkCap(&q4, ceiling, weights, ctx_kv, 24 * GiB),
    );
    try t.expect(bills_mlx.prefillChunkCap(&q4, ceiling, weights, 48 * GiB, ask) < share_bar);
}


test "prefillRequestTerms: a loaded DFlash2 assistant bills its window and chunk rows on qwen4 only" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = fixtures.qwen4ExpOomConfig();
    const seq: u64 = 200_000;
    const chunk: u64 = 2048;
    const before = prefillRequestTerms(&cfg, seq, 8192, 8, chunk, .{});
    try t.expectEqual(@as(u64, 0), before.dflash_bytes);
    cfg.dflash.loaded = true;
    cfg.dflash.window_bytes = 5 * 8 * 128 * 4 * 2304;
    cfg.dflash.capture_bytes_per_token = (5 * 2560 + 2 * 2560) * 2 + 5 * 8 * 128 * 4;
    const on = prefillRequestTerms(&cfg, seq, 8192, 8, chunk, .{});
    try t.expectEqual(cfg.dflash.window_bytes * 4 + cfg.dflash.capture_bytes_per_token * bills_mlx.requestForwardRows(&cfg, seq, chunk, 0) + 64 * 1024 * 1024, on.dflash_bytes);
    const short = prefillRequestTerms(&cfg, 100, 8192, 8, chunk, .{});
    try t.expectEqual(cfg.dflash.window_bytes * 4 + cfg.dflash.capture_bytes_per_token * 100 + 64 * 1024 * 1024, short.dflash_bytes);
    var other = cfg;
    other.model_type = "not_a_served_arch";
    try t.expectEqual(@as(u64, 0), prefillRequestTerms(&other, seq, 8192, 8, chunk, .{}).dflash_bytes);
}


test "the 64 GB Sushi-STQ-2.75bpw recipe's bills at both GDN widths: 250000 context, kv8, MTP, 32000 new tokens" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const mb: u64 = 1024 * 1024;
    var cfg = try model_mod.parseConfigFromJson(t.allocator, @embedFile("fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(t.allocator);
    cfg.expert_layout = .exl3_k4;
    const saved_head = trunk.Trunk.mtp_head_kv_quant_flag;
    defer trunk.Trunk.mtp_head_kv_quant_flag = saved_head;
    trunk.Trunk.mtp_head_kv_quant_flag = true;
    const saved_ctx = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved_ctx;
    launch_state.server_config.max_context_size = 250_000;
    const saved_kv = launch_state.configured_kv_quant;
    defer launch_state.configured_kv_quant = saved_kv;
    launch_state.configured_kv_quant = trunk.KVQuantConfig.affine(8);
    const saved_mtp = launch_state.configured_mtp;
    defer launch_state.configured_mtp = saved_mtp;
    launch_state.configured_mtp = true;
    const warm = bills_mlx.WarmPrefix{ .mtp_on = true };
    // The load bill's context term is the narrowest rung; at this pack's weights the 59,000 MB ceiling admits
    // the 2048 rung. With the SSD tier up (the default) the prefill holds 3 checkpoints, not the 16 it captures.
    try t.expectEqual(@as(u64, 7_907), bills_mlx.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 512, warm) / mb);
    try t.expectEqual(@as(u64, 9_577), bills_mlx.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 2048, warm) / mb);
    try t.expectEqual(@as(u64, 11_619), bills_mlx.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 4096, warm) / mb);
    cfg.gdn_state_f32 = false;
    try t.expectEqual(@as(u64, 7_704), bills_mlx.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 512, warm) / mb);
    try t.expectEqual(@as(u64, 9_375), bills_mlx.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 2048, warm) / mb);
    try t.expectEqual(@as(u64, 11_417), bills_mlx.prefillNeededAtChunk(&cfg, 250_000, 32_000, 8, 4096, warm) / mb);
}


test "an SSD tier bounds the checkpoints a Qwen prefill holds, at both GDN widths" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = try model_mod.parseConfigFromJson(t.allocator, @embedFile("fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(t.allocator);
    const saved = .{ launch_state.ssm_checkpoint_stride, launch_state.ssm_checkpoint_max };
    defer {
        launch_state.ssm_checkpoint_stride = saved[0];
        launch_state.ssm_checkpoint_max = saved[1];
    }
    launch_state.ssm_checkpoint_stride = 256;
    launch_state.ssm_checkpoint_max = 16;
    const seq: u64 = 250_000;
    for ([_]bool{ true, false }) |f32_state| {
        cfg.gdn_state_f32 = f32_state;
        const per_cp = cfg.ssmCheckpointBytes();
        try t.expectEqual(if (f32_state) @as(u64, 115_458_048) else 58_834_944, per_cp);

        const no_tier = fixtures.TierGuard.pin(true, 0);
        try t.expectEqual(@as(u64, 16) * per_cp, bills_mlx.retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        no_tier.restore();

        // A write-through prefill holds two states; one it cannot serve is thinned to two and holds a third
        // while one is captured: the bill covers the larger.
        const ssd_only = fixtures.TierGuard.pin(false, 20 << 30);
        try t.expectEqual(@as(u64, 3) * per_cp, bills_mlx.retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        // A prompt under one stride captures its prompt-end snapshot alone and bills just that.
        try t.expectEqual(per_cp, bills_mlx.retainedSsmCheckpointBytes(&cfg, 300, 0, 512));
        // A tier that did not come up bills as without one: with RAM retention off no cache attaches, so no checkpoint
        // is taken, and with it on every one stays in RAM.
        cfg.prefix_cache_disk_declined = true;
        try t.expectEqual(@as(u64, 0), bills_mlx.retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        const declined_with_ram = fixtures.TierGuard.pin(true, 20 << 30);
        try t.expectEqual(@as(u64, 16) * per_cp, bills_mlx.retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        declined_with_ram.restore();
        cfg.prefix_cache_disk_declined = false;
        ssd_only.restore();

        // A RAM tier beside the SSD one keeps its entry's newest two out of the same states.
        const both = fixtures.TierGuard.pin(true, 20 << 30);
        try t.expectEqual(@as(u64, 3) * per_cp, bills_mlx.retainedSsmCheckpointBytes(&cfg, seq, 0, 512));
        both.restore();
    }
}


test "ctxSizingCacheReserve: the advertised context is unchanged on every other arch" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // The constant changes the advertised `context_length` at every ask except the 2 GiB default,
    // and an agent CLI budgets against that number for a whole session.
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const saved = launch_state.prefix_cache_mem_bytes;
    defer launch_state.prefix_cache_mem_bytes = saved;
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();

    var q4 = fixtures.longCtxTestConfig(); // declares qwen4_exp
    var other = fixtures.longCtxTestConfig();
    other.model_type = "not_a_served_arch";

    for ([_]u64{ 0, 2 * GiB, 10 * GiB, 60 * GiB }) |ask| {
        launch_state.prefix_cache_mem_bytes = ask;
        try t.expectEqual(bills_policy.CTX_SIZING_CACHE_RESERVE, bills_policy.ctxSizingCacheReserve(&q4));
        try t.expectEqual(ask, bills_policy.ctxSizingCacheReserve(&other));
    }

    // At the default ask the two agree: a default boot is unchanged on every arch.
    launch_state.prefix_cache_mem_bytes = bills_policy.CTX_SIZING_CACHE_RESERVE;
    try t.expectEqual(bills_policy.ctxSizingCacheReserve(&q4), bills_policy.ctxSizingCacheReserve(&other));

    // The reserve really moves the advertised context on the ungated arch.
    const kv_bits: u64 = 8;
    const per_tok = bills_policy.kvBytesPerTokenAtBits(other.kvBytesPerToken(), kv_bits) +| bills_policy.statePerTokenBilled(&other);
    const ceiling: u64 = 120 * GiB;
    const active: u64 = 69 * GiB;
    const transient = bills_mlx.prefillTransientReserve(&other, kv_bits, 4096);
    const small = bills_policy.safeContextForBudget(ceiling, active, 2 * GiB +| transient, per_tok, 0);
    const big = bills_policy.safeContextForBudget(ceiling, active, 40 * GiB +| transient, per_tok, 0);
    try t.expect(big < small);
}


test "prefillAdmissionBill: the evict-to-admit arms are driven by the two credits alone" {
    // Both admit arms are driven entirely by the two credits, so zeroing them restores the
    // previous single `needed > available` refusal.
    const t = std.testing;
    const MB: u64 = 1024 * 1024;

    const gated = AdmissionBill{ .needed = 30 * MB, .available = 20 * MB, .evictable = 15 * MB, .reclaimable = 15 * MB };
    try t.expect(!gated.fits());
    try t.expect(gated.fitsAfterEviction()); // evict-and-admit
    try t.expectEqual(AdmissionVerdict.evict, admissionVerdict(gated));

    const deferral = AdmissionBill{ .needed = 30 * MB, .available = 20 * MB, .evictable = 15 * MB, .reclaimable = 0 };
    try t.expect(!deferral.fitsAfterEviction());
    try t.expect(pinnedResidentBytes(deferral) > 0); // warm deferral

    // Where the arch does not evict, the bill carries neither credit, and both arms go dead.
    const ungated = AdmissionBill{ .needed = 30 * MB, .available = 20 * MB };
    try t.expectEqual(ungated.fits(), ungated.fitsAfterEviction());
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(ungated));
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(ungated));
    // A bill that fits still admits on both arms.
    const roomy = AdmissionBill{ .needed = 10 * MB, .available = 20 * MB };
    try t.expectEqual(AdmissionVerdict.admit, admissionVerdict(roomy));
}


test "a MiMo slot bills the decode rebuilds the other rows of its batched decode hold" {
    const slot_admission = @import("slot_admission.zig");
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = fixtures.mimoV2BillConfig();
    // One global layer's dense K/V below the packed arms' floor, for every other row of a full group.
    const rebuild = bills_mlx.DECODE_REBUILD_KEYS_MAX * cfg.layerKvBytes(0);
    try t.expect(rebuild > 0);
    try t.expectEqual(@as(u64, @intCast(slot_admission.batchGroupCap(&cfg) - 1)) * rebuild, bills_policy.batchedDecodeRowsBytes(&cfg));
    try t.expectEqual(@as(usize, 4), slot_admission.batchGroupCap(&cfg));
    // A streamed load decodes serial and bills nothing for it.
    cfg.expert_streaming = true;
    try t.expectEqual(@as(u64, 0), bills_policy.batchedDecodeRowsBytes(&cfg));
    var plain = fixtures.mimoV2BillConfig();
    plain.model_type = "not_a_served_arch";
    try t.expectEqual(@as(u64, 0), bills_policy.batchedDecodeRowsBytes(&plain));
}


test "the sliding ring is billed once per slot and staged per chunk token" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.mimoV2BillConfig();
    // Once per slot, at the width the cache stores — the twin of the QSA ring,
    // which this arch does not have.
    try t.expectEqual(@as(u64, 0), cfg.qsaRingBytes());
    // The slot also holds its ring checkpoints until the commit takes them: where it restored
    // to, the message starts its prefill crossed, and its prompt end.
    const ring_and_cp = cfg.swaRingBytes() + prefix_cache_mod.SLOT_RING_CHECKPOINTS * cfg.swaRingCheckpointBytes();
    const rows = bills_policy.batchedDecodeRowsBytes(&cfg);
    try t.expectEqual(ring_and_cp + rows, bills_policy.slotRingBytes(&cfg, 16));
    // On MLX a kv-quantized ring's append also copies its parts off the page grid: here 640 kv8 key rows of 576 B.
    try t.expectEqual(@as(u64, 0), bills_policy.ringAppendCopyBytes(&cfg, 16));
    try t.expectEqual(@as(u64, 2 * 24 * 16384), bills_policy.ringAppendCopyBytes(&cfg, 8));
    try t.expectEqual(bills_policy.kvBytesPerTokenAtBits(ring_and_cp, 8) + rows + bills_policy.ringAppendCopyBytes(&cfg, 8), bills_policy.slotRingBytes(&cfg, 8));
    try t.expect(bills_policy.slotRingBytes(&cfg, 8) < bills_policy.slotRingBytes(&cfg, 16));
    // Per token of context only the two global layers count.
    try t.expectEqual(@as(u64, 2 * 2 * (192 + 128) * 2), bills_policy.sessionBytesPerToken(&cfg, 16));
    // The chunk the ring has not compacted yet rides the prefill envelope.
    try t.expect(bills_mlx.prefillStreamBytesPerToken(&cfg) >= cfg.swaStreamBytesPerToken(5));
    // At a 48-layer geometry the cadence window is the bound: five sliding
    // layers stage a chunk at once, not forty.
    var full = cfg;
    full.num_hidden_layers = 48;
    var li: u32 = 0;
    while (li < 48) : (li += 1) full.layer_is_global[li] = (li % 6) == 0;
    try t.expectEqual(
        @as(u64, 5 * 3 * (192 + 128) * 2),
        full.swaStreamBytesPerToken(@as(u64, trunk.Trunk.PREFILL_EVAL_CADENCE_DEFAULT) + 1),
    );
    // The ring itself still holds every sliding layer.
    try t.expectEqual(full.swaRingTokens() * 40 * 3 * (192 + 128) * 2, full.swaRingBytes());
    // An arch that stores every layer full-length keeps a zero ring.
    var plain = cfg;
    plain.model_type = "not_a_served_arch";
    try t.expectEqual(@as(u64, 0), bills_policy.slotRingBytes(&plain, 16));
    try t.expectEqual(@as(u64, 0), bills_mlx.prefillStreamBytesPerToken(&plain));
}


test "a ringed arch's kv-quant dequant scratch is one layer's rebuild, not the model's" {
    const attn_kernels = @import("attn_kernels.zig");
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.mimoV2BillConfig();
    const seq: u64 = 512 * 1024;

    // Composed: the widest rebuild is a GLOBAL layer at the prompt length,
    // 2 kv heads of qk 192 + v 128. The sliding layers rebuild their ring.
    attn_kernels.fused256_override = false;
    defer attn_kernels.fused256_override = null;
    try t.expectEqual(seq * 2 * (192 + 128) * 2, bills_mlx.kvDequantScratchBytes(&cfg, seq, 1024));
    // The generic expression this replaces reads the SLIDING head count and
    // doubles the qk width: 1.8x here, 2.4x at the shipped 4/8-head geometry.
    const generic: u64 = 2 * seq * cfg.num_key_value_heads * cfg.head_dim * 2;
    try t.expect(generic > bills_mlx.kvDequantScratchBytes(&cfg, seq, 1024));

    // Fused: the global layers read the packed cache per dispatch, so their
    // rebuild stops scaling with the prompt at all.
    attn_kernels.fused256_override = true;
    const fused = bills_mlx.kvDequantScratchBytes(&cfg, seq, 1024);
    try t.expectEqual(
        bills_mlx.MOE_PREFILL_COEXIST * @as(u64, @intCast(trunk.PACKED_KV_SLICE_MAX)) * 2 * (192 + 128) * 2,
        fused,
    );
    try t.expectEqual(fused, bills_mlx.kvDequantScratchBytes(&cfg, 2 * seq, 1024));
    attn_kernels.fused256_override = false;

    // A decode forward bills whatever the global-layer decode rebuilds whole: a floor's worth of keys.
    attn_kernels.fused256_override = true;
    try t.expectEqual(fused, bills_mlx.kvDequantScratchBytes(&cfg, seq, 1));
    attn_kernels.fused256_override = false;

    // A short prompt never rebuilds more than it stores, and below the ring the
    // widest layer is a SLIDING one: it carries more KV heads than a global.
    try t.expectEqual(@as(u64, 256) * 3 * (192 + 128) * 2, bills_mlx.kvDequantScratchBytes(&cfg, 256, 1024));

    // Every arch whose caching layers share one geometry keeps the generic term.
    var plain = cfg;
    plain.model_type = "not_a_served_arch";
    try t.expectEqual(@as(u64, 0), bills_mlx.kvDequantScratchBytes(&plain, seq, 1024));

    // fp16 KV never rebuilds anything, whatever the arch.
    const dense_kv = bills_mlx.prefillMemoryNeeded(seq, 4, 3, cfg.kvBytesPerToken(), 192, 192, 384, 1024, 16, 1024, seq, 0, 0, .{ .dequant_scratch_bytes = 1 << 30 });
    try t.expectEqual(
        dense_kv,
        bills_mlx.prefillMemoryNeeded(seq, 4, 3, cfg.kvBytesPerToken(), 192, 192, 384, 1024, 16, 1024, seq, 0, 0, .{}),
    );
}


test "a ringed arch reserves its KV capacity once and bills the ring it holds" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();
    const cfg = fixtures.mimoV2BillConfig();
    const seq: u64 = 512 * 1024;
    const chunk: u64 = 1024;

    // The allocator side: the prefill loop asks for the whole request's capacity
    // before the first chunk writes, so no buffer grows mid-prefill.
    try t.expect(prefill_plan.reservedPrefillTokens(&cfg, seq, 2048, chunk, 0) > seq);
    try t.expectEqual(@as(u64, 0), prefill_plan.reservedPrefillTokens(&cfg, 1024, 2048, chunk, 0));

    // The bill side: headroom and the per-slot ring, nothing else acquired.
    const terms = prefillRequestTerms(&cfg, seq, 2048, 8, chunk, .{});
    try t.expect(terms.reserved_kv_bytes > 0);
    try t.expectEqual(bills_policy.slotRingBytes(&cfg, 8), terms.qsa_ring_bytes);
    try t.expect(terms.qsa_ring_bytes > 0);
    try t.expectEqual(@as(u64, 0), terms.state_bytes);
    try t.expectEqual(@as(u64, 0), terms.checkpoint_bytes);
    try t.expectEqual(@as(u64, 0), terms.mtp_head_kv_bytes);
    // A cold prefill reserves; nothing coexists because nothing grows.
    try t.expectEqual(@as(u64, 0), terms.grow_coexist_bytes);

    // A warm append that outruns its restored capacity DOES grow, and the old
    // buffer it carries is spread over the layers that store the sequence —
    // nine of forty-eight here, not all of them.
    try t.expectEqual(@as(u32, 2), cfg.kvPerTokenLayerCount());
    try t.expectEqual(cfg.num_hidden_layers, cfg.attnCacheLayerCount());
    const warm = bills_mlx.WarmPrefix{ .matched_tokens = seq / 2, .capacity_tokens = seq / 2, .will_donate = true };
    const grown = prefillRequestTerms(&cfg, seq, 2048, 8, chunk, warm);
    try t.expect(grown.grow_coexist_bytes > 0);
    const kv_per_tok = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8);
    try t.expectEqual(
        (seq / 2) * kv_per_tok / cfg.kvPerTokenLayerCount() * bills_mlx.attnLayersPerEvalWindow(&cfg, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS),
        grown.grow_coexist_bytes,
    );

    // Every arch outside the gate keeps exactly the terms it had.
    var plain = cfg;
    plain.model_type = "not_a_served_arch";
    try t.expect(!plain.reservesKvCapacity());
    try t.expectEqual(bills_mlx.PrefillRequestTerms{}, prefillRequestTerms(&plain, seq, 2048, 8, chunk, .{}));
    try t.expectEqual(@as(u64, 0), prefill_plan.reservedPrefillTokens(&plain, seq, 2048, chunk, 0));
}


test "a prompt of several chunks under the long-prompt threshold reserves its own length (one grow, as a reserved cache takes), and is billed the cache its reply grows it to" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.qwen4ExpOomConfig();
    try t.expect(cfg.reservesKvCapacity());
    const chunk: u64 = 1024;
    for ([_]u64{ 1025, 5000, 32767 }) |seq| {
        try t.expectEqual(seq, prefill_plan.reservedPrefillTokens(&cfg, seq, 2048, chunk, 0));
        // The reply grows the cache past the prompt by the +25% policy, each grow billed.
        const cap = bills_mlx.cacheCapacityTokens(&cfg, seq, 2048, chunk, bills_mlx.getEffectiveContextLength(&cfg), 0, 8);
        try t.expect(cap >= seq + 2048);
        try t.expectEqual((cap - seq) * bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8), prefillRequestTerms(&cfg, seq, 2048, 8, chunk, .{}).reserved_kv_bytes);
    }
    // One chunk grows once either way: nothing reserved.
    try t.expectEqual(@as(u64, 0), prefill_plan.reservedPrefillTokens(&cfg, chunk, 2048, chunk, 0));
}


test "mimo_v2 prefill bill: fusing qk 192 drops the global and the band score sheets" {
    const attn_kernels = @import("attn_kernels.zig");
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const tiers = fixtures.TierGuard.pin(true, 0);
    defer tiers.restore();
    const cfg = fixtures.mimoV2BillConfig();
    const seq: u64 = 512 * 1024;
    const chunk: u64 = 1024;
    // Pin the arm, not the host: the guard and the dispatch read one switch.
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;

    // One global layer's composed sheet at this prompt, the term the kernel removes.
    const global_sheet: u64 = @as(u64, cfg.num_attention_heads) * chunk * seq * 2;
    const fused_bill = bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, 8, chunk, .{});
    try t.expect(fused_bill < global_sheet);

    // The sliding layers' band + sink attention runs in the same kernel: only the sheet of the widest composed width,
    // 15 rows, which a prompt one row short of the kernel's floor builds.
    try t.expectEqual(bills_mlx.MOE_PREFILL_COEXIST * @as(u64, cfg.num_attention_heads) * 15 * (128 + 14) * 2, bills_mlx.slidingBandScoreBytes(&cfg, chunk));

    // Kill switch: composed attention restores both sheets, and the bill with them. The
    // band sheet is prompt-length independent, `window + fwd - 1` keys wide, at the same
    // coexistence the other per-layer prefill transients are billed at.
    attn_kernels.fused256_override = false;
    try t.expectEqual(bills_mlx.MOE_PREFILL_COEXIST * @as(u64, cfg.num_attention_heads) * chunk * (128 + chunk - 1) * 2, bills_mlx.slidingBandScoreBytes(&cfg, chunk));
    try t.expect(bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, 8, chunk, .{}) > fused_bill +| global_sheet);

    // An arch with no ring never acquires the band term.
    var plain = cfg;
    plain.model_type = "not_a_served_arch";
    attn_kernels.fused256_override = true;
    try t.expectEqual(@as(u64, 0), bills_mlx.slidingBandScoreBytes(&plain, chunk));
}


test "a trellis trunk's prefill bill carries one decoded bank pair from the decoded path's width, where the GPU serves it" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    var plain = fixtures.mimoV2BillConfig();
    var stq = plain;
    stq.trunk_quant = sushi_exl3.format.Decode.tabled(.spec1, .w15);
    const min: u64 = @intCast(sushi_exl3.trunk_gemm.DECODED_MIN_ROWS);
    defer sushi_exl3.trunk_gemm.can_serve_for_test = null;
    const was_i8 = sushi_exl3.kernels.int8_prefill_force;
    defer sushi_exl3.kernels.int8_prefill_force = was_i8;
    // Non-128-aligned trunk (`num_key_value_heads = 3, head_dim = 192 -> 576`) keeps decoded scratch even with NAX INT8 on.
    {
        const nax = sushi_exl3.device.forceMatrix(true);
        defer nax.end();
        sushi_exl3.trunk_gemm.can_serve_for_test = true;
        sushi_exl3.kernels.int8_prefill_force = true;
        try t.expectEqual(sushi_exl3.trunk_gemm.DECODED_SCRATCH_BYTES, bills_mlx.trunkDecodeScratchBytes(&stq, 4096));
        // A 128-aligned trunk drops decoded scratch when NAX + INT8 are active.
        var aligned = fixtures.mimoV2FlashBillConfig();
        aligned.trunk_quant = sushi_exl3.format.Decode.tabled(.spec1, .w15);
        try t.expectEqual(@as(u64, 0), bills_mlx.trunkDecodeScratchBytes(&aligned, 4096));
        // Without NAX matrix units, even a 128-aligned trunk keeps its FP16 decoded scratch bill.
        const no_nax = sushi_exl3.device.forceMatrix(false);
        defer no_nax.end();
        try t.expectEqual(sushi_exl3.trunk_gemm.DECODED_SCRATCH_BYTES, bills_mlx.trunkDecodeScratchBytes(&aligned, 4096));
    }
    sushi_exl3.kernels.int8_prefill_force = false;
    // A GPU without the NAX GEMM never decodes the weight, so its bill holds none.
    sushi_exl3.trunk_gemm.can_serve_for_test = false;
    try t.expectEqual(@as(u64, 0), bills_mlx.trunkDecodeScratchBytes(&stq, 4096));
    sushi_exl3.trunk_gemm.can_serve_for_test = true;
    try t.expectEqual(sushi_exl3.trunk_gemm.DECODED_SCRATCH_BYTES, bills_mlx.prefillTransientReserve(&stq, 8, 4096) - bills_mlx.prefillTransientReserve(&plain, 8, 4096));
    try t.expectEqual(sushi_exl3.trunk_gemm.DECODED_SCRATCH_BYTES, bills_mlx.trunkDecodeScratchBytes(&stq, min));
    try t.expectEqual(@as(u64, 0), bills_mlx.trunkDecodeScratchBytes(&stq, min - 1));
    try t.expectEqual(@as(u64, 0), bills_mlx.trunkDecodeScratchBytes(&plain, 4096));
}


test "mimo_v2 prefill bill carries the FP8 trunk's dequant scratch past the GEMV width" {
    const fp8_block = @import("fp8_block.zig");
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    var cfg = fixtures.mimoV2BillConfig();
    cfg.intermediate_size = 1536;
    cfg.expert_layout = .exl3_k4;
    try t.expect(model_mod.usesSushiQuantMemoryBill(&cfg));
    // The widest source FP8 linear is a sliding layer's QKV: 4*192 + 3*192 + 3*128 rows.
    const scratch: u64 = 2 * 1728 * 384 * 2;
    try t.expectEqual(scratch, bills_mlx.fp8DequantScratchBytes(&cfg, 512));
    try t.expectEqual(@as(u64, 0), bills_mlx.fp8DequantScratchBytes(&cfg, @intCast(fp8_block.gemv_max_rows)));
    // Both admission paths carry it, and a trunk with no FP8 linears does not.
    var dense = cfg;
    dense.expert_layout = .bf16_fused;
    try t.expectEqual(@as(u64, 0), bills_mlx.fp8DequantScratchBytes(&dense, 512));
    try t.expectEqual(scratch, bills_mlx.prefillNeededAtChunk(&cfg, 4096, 256, 8, 512, .{}) - bills_mlx.prefillNeededAtChunk(&dense, 4096, 256, 8, 512, .{}));
    try t.expectEqual(scratch, bills_mlx.prefillTransientReserveAtKv(&cfg, 8, 512, 4096) - bills_mlx.prefillTransientReserveAtKv(&dense, 8, 512, 4096));
}


test "mimo_v2 with an SSD tier bills a restored global layer beside its first grow" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    // An SSD restore installs each global layer at exactly the restored rows, and the first
    // append grows it while the restored buffer is still alive. MiMo's admission never sees
    // the restore, so with a disk tier it bills one eval window of that coexistence.
    const t = std.testing;
    const cfg = fixtures.mimoV2FlashBillConfig();
    const saved = launch_state.prefix_cache_disk_bytes;
    defer launch_state.prefix_cache_disk_bytes = saved;
    const seq: u64 = 400_000;
    const kv_bits: u64 = 8;
    const kv_per_tok = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    const one_layer = seq * kv_per_tok / cfg.kvPerTokenLayerCount();
    launch_state.prefix_cache_disk_bytes = 0;
    try t.expectEqual(@as(u64, 0), prefillRequestTerms(&cfg, seq, 8192, kv_bits, 2048, .{}).grow_coexist_bytes);
    launch_state.prefix_cache_disk_bytes = 20 << 30;
    const window = bills_mlx.attnLayersPerEvalWindow(&cfg, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS);
    try t.expect(window >= 1);
    try t.expectEqual(one_layer * window, prefillRequestTerms(&cfg, seq, 8192, kv_bits, 2048, .{}).grow_coexist_bytes);
}


test "mimo_v2 prefills at the widest width its request bill admits, not at the load-time pin" {
    const attn_kernels = @import("attn_kernels.zig");
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const cfg = fixtures.mimoV2FlashBillConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 500_000;
    // What load-time sizing pins beside the default hot-cache ask.
    const pin: u32 = 512;
    const roomy: u64 = 200 << 30;

    try t.expect(cfg.perRequestPrefillChunk());
    try t.expectEqual(@as(u32, 2048), bills_mlx.chooseRequestPrefillChunk(&cfg, 4096, 256, kv_bits, roomy, pin, .{}));
    try t.expectEqual(@as(u32, 2048), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, roomy, pin, .{}));

    // Admitted at its exact bill; a byte under steps down the ladder, not back to the pin.
    const need = bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 2048, .{});
    try t.expectEqual(@as(u32, 2048), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, need, pin, .{}));
    try t.expectEqual(@as(u32, 1024), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, need - 1, pin, .{}));

    // The forward starts at 2048 and steps down per chunk only where a chunk stops fitting.
    try t.expectEqual(@as(usize, 2048), prefill_plan.effectivePrefillChunk(cfg.prefillScoreHeadDim(), cfg.num_attention_heads, seq, cfg.has_sliding_window, cfg.isMoe(), cfg.longCtxGated(), 0, bills_ledger.chunkBoundsOf(&cfg).max, false));
    try t.expect(bills_mlx.adaptivePrefillChunkEnabled(&cfg));

    // 2048 is a default: a given max raises the ladder's top rung, billed at that width.
    const launch_was = settings_resolve.launch;
    defer settings_resolve.launch = launch_was;
    settings_resolve.launch = .{ .prefill_chunk_max = 4096 };
    try t.expectEqual(@as(u32, 4096), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, roomy, pin, .{}));
    const need4096 = bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, kv_bits, 4096, .{});
    try t.expectEqual(@as(u32, 2048), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, need4096 - 1, pin, .{}));
    // A min == max pins the width and turns the per-chunk widening off.
    try t.expect(bills_mlx.adaptivePrefillChunkEnabled(&cfg));
    settings_resolve.launch = .{ .prefill_chunk_max = 2048, .prefill_chunk_min = 2048 };
    try t.expect(!bills_mlx.adaptivePrefillChunkEnabled(&cfg));
}


test "mimo_v2: a 64k prompt keeps 2048 rows at every chunk where its box has room" {
    const attn_kernels = @import("attn_kernels.zig");
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    // The per-chunk estimator once stepped a 64k MiMo prompt down to 512 on a box that had room.
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const cfg = fixtures.mimoV2FlashBillConfig();
    const kv_bits: u64 = 8;
    const GiB: u64 = 1 << 30;
    // A 93 GiB resident MiMo under the 120,000 MB wired floor, beside its 64k request's reserved
    // KV, ring and MTP state: the live headroom each chunk boundary reads.
    const ceiling: u64 = 115_904 * 1024 * 1024;
    const resident: u64 = 93 * GiB;
    const seq: u64 = 65_536;
    try t.expectEqual(@as(u32, 2048), bills_mlx.chooseRequestPrefillChunk(&cfg, seq, 2048, kv_bits, ceiling - resident, 2048, .{}));
    const terms = prefillRequestTerms(&cfg, seq, 2048, kv_bits, 2048, .{});
    const held = seq * bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) + terms.reserved_kv_bytes + terms.state_bytes + terms.qsa_ring_bytes;
    const headroom = ceiling - resident - held;
    var st: mtp_plan.AdaptiveWidthState = .{};
    var pos: u64 = 0;
    while (pos < seq) : (pos += 2048) try t.expectEqual(@as(u32, 2048), bills_mlx.adaptivePrefillWidth(&cfg, kv_bits, pos, headroom, 2048, 2048, &st));
}


test "the load line calls a per-request arch's pin the fallback, not the width it prefills at" {
    const attn_kernels = @import("attn_kernels.zig");
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    const saved = bills_mlx.per_request_chunk_override;
    defer bills_mlx.per_request_chunk_override = saved;
    const cfg = fixtures.mimoV2FlashBillConfig();
    var buf: [256]u8 = undefined;

    bills_mlx.per_request_chunk_override = true;
    const line = bills_mlx.prefillChunkLoadLine(&buf, &cfg, 1024, 8192).?;
    try t.expect(std.mem.indexOf(u8, line, "per request, up to 2048 at a short prompt") != null);
    try t.expect(std.mem.indexOf(u8, line, "fallback 1024") != null);

    // With the ladder off the pin is the width every request runs.
    bills_mlx.per_request_chunk_override = false;
    try t.expectEqualStrings("Prefill chunk: 1024 tokens (memory-sized down from 8192; --prefill-chunk-max sets the most)\n", bills_mlx.prefillChunkLoadLine(&buf, &cfg, 1024, 8192).?);
    try t.expectEqual(@as(?[]const u8, null), bills_mlx.prefillChunkLoadLine(&buf, &cfg, 8192, 8192));
}


test "mimo_v2 admission credits the hot cache: a gap the cache covers is an evict, not a refusal" {
    const slot_admission = @import("slot_admission.zig");
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const MB: u64 = 1024 * 1024;
    const cfg = fixtures.mimoV2FlashBillConfig();
    // The live refusal: 8924 MB needed, 8027 MB available, 1995 MB of hot cache this prompt does not pin.
    const bill = creditedAdmissionBill(&cfg, 8924 * MB, 8027 * MB, 1995 * MB, 1995 * MB, 4096);
    try t.expectEqual(1995 * MB, bill.evictionCredit());
    try t.expectEqual(AdmissionVerdict.evict, admissionVerdict(bill));
    // A credit short of the gap is still a refusal.
    const short = creditedAdmissionBill(&cfg, 8924 * MB, 8027 * MB, 1995 * MB, 800 * MB, 4096);
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(short));

    // Both halves read one predicate: the credits ride exactly where the inference thread evicts.
    var other = cfg;
    other.model_type = "not_a_served_arch";
    const q4 = fixtures.qwen4RequestTestConfig();
    for ([_]*const model_mod.ModelConfig{ &cfg, &other, &q4 }) |c| {
        const b = creditedAdmissionBill(c, 8924 * MB, 8027 * MB, 1995 * MB, 1995 * MB, 4096);
        try t.expectEqual(slot_admission.admissionPassArmed(c), b.evictionCredit() > 0);
    }
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(creditedAdmissionBill(&other, 8924 * MB, 8027 * MB, 1995 * MB, 1995 * MB, 4096)));
}


test "mimo_v2 warm bill credits only the restored global rows, never the ring" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.mimoV2FlashBillConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 140_000;
    const matched: u64 = 120_000;
    const chunk: u64 = 4096;
    const kv_per_tok = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
    // `kvBytesPerToken` is the nine global layers; `residentCapacityTokens` skips the ringed ones.
    try t.expectEqual(@as(u32, 9), cfg.kvPerTokenLayerCount());

    const cold = prefillRequestTerms(&cfg, seq, 32_000, kv_bits, chunk, .{});
    const donated = prefillRequestTerms(&cfg, seq, 32_000, kv_bits, chunk, .{ .matched_tokens = matched, .capacity_tokens = matched, .will_donate = true });
    try t.expectEqual(matched * kv_per_tok, donated.shared_resident_bytes);
    // The restored ring holds only its retained rows; the first append regrows it, so the ring
    // and both checkpoint copies are billed whole on a warm turn too.
    try t.expect(donated.qsa_ring_bytes > 0);
    try t.expectEqual(cold.qsa_ring_bytes, donated.qsa_ring_bytes);
    // A share is copied by its first append: nothing credited.
    const shared = prefillRequestTerms(&cfg, seq, 32_000, kv_bits, chunk, .{ .matched_tokens = matched, .capacity_tokens = matched, .will_donate = false });
    try t.expectEqual(@as(u64, 0), shared.shared_resident_bytes);
}


test "mimo_v2 at 500k, kv8, chunk 2048: the fused sliding arm drops the band sheet but the widest composed width's" {
    const attn_kernels = @import("attn_kernels.zig");
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const cfg = fixtures.mimoV2FlashBillConfig();
    const seq: u64 = 500_000;
    const chunk: u64 = 2048;
    attn_kernels.fused256_override = true;
    defer attn_kernels.fused256_override = null;
    defer attn_kernels.sliding_prefill_fused_override = null;

    attn_kernels.sliding_prefill_fused_override = false;
    const band = bills_mlx.slidingBandScoreBytes(&cfg, chunk);
    try t.expectEqual(bills_mlx.MOE_PREFILL_COEXIST * 64 * chunk * (128 + chunk - 1) * 2, band);
    const composed = bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, 8, chunk, .{});
    attn_kernels.sliding_prefill_fused_override = null;
    // The bill's band is its widest forward's, a tail the loop absorbs included.
    const widest = bills_mlx.requestForwardRows(&cfg, seq, chunk, 0);
    attn_kernels.sliding_prefill_fused_override = false;
    const fwd_band = bills_mlx.slidingBandScoreBytes(&cfg, widest);
    attn_kernels.sliding_prefill_fused_override = null;
    const band_15 = bills_mlx.MOE_PREFILL_COEXIST * 64 * 15 * (128 + 14) * 2;
    try t.expectEqual(composed - fwd_band + band_15, bills_mlx.prefillNeededAtChunk(&cfg, seq, 2048, 8, chunk, .{}));

    // One predicate decides the dispatch and the bill, at every width and switch state: a composed width bills its own
    // sheet, a fused one the widest composed width's, so the band never falls as the forward widens.
    for ([_]?bool{ null, false }) |ov| {
        attn_kernels.sliding_prefill_fused_override = ov;
        var prev: u64 = 0;
        for ([_]u64{ 1, 8, 15, 16, 512, 2048, 4096 }) |fwd| {
            const rows = if (trunk.slidingPrefillFused(&cfg, fwd)) 15 else fwd;
            try t.expectEqual(bills_mlx.MOE_PREFILL_COEXIST * 64 * rows * (128 + rows - 1) * 2, bills_mlx.slidingBandScoreBytes(&cfg, fwd));
            try t.expect(bills_mlx.slidingBandScoreBytes(&cfg, fwd) >= prev);
            prev = bills_mlx.slidingBandScoreBytes(&cfg, fwd);
        }
    }
}


test "MiMo MTP state bill is constant and follows retained storage" {
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const t = std.testing;
    const saved = launch_state.server_config.default_force_mtp;
    defer launch_state.server_config.default_force_mtp = saved;
    launch_state.server_config.default_force_mtp = false;
    var cfg = fixtures.mimoV2BillConfig();
    cfg.hidden_size = 4096;
    cfg.num_key_value_heads = 8;
    cfg.overrides.mtp = false;
    const kv_row: u64 = 8 * (192 + 128) * 2;
    const kv: u64 = 3 * (2 * 128 - 1) * kv_row;
    const hiddens: u64 = 256 * 4096 * 2;
    const catchup: u64 = 3 * 128 * 4096 * 2;
    const expected: u64 = 2 * (kv + hiddens) + catchup;
    for ([_]u64{ 1024, 131072 }) |seq| {
        const off = prefillRequestTerms(&cfg, seq, 2048, 8, 512, .{});
        const on = prefillRequestTerms(&cfg, seq, 2048, 8, 512, .{ .mtp_on = true });
        try t.expectEqual(@as(u64, 0), off.state_bytes);
        try t.expectEqual(expected, on.state_bytes);
        try t.expectEqual(@as(u64, 0), on.mtp_head_kv_bytes);
    }
    const off_reserve = bills_mlx.prefillTransientReserve(&cfg, 8, 512);
    const off_per_token = bills_policy.sessionBytesPerToken(&cfg, 8);
    cfg.overrides.mtp = true;
    try t.expectEqual(expected * 5 / 4, bills_mlx.prefillTransientReserve(&cfg, 8, 512) - off_reserve);
    try t.expectEqual(off_per_token, bills_policy.sessionBytesPerToken(&cfg, 8));
    cfg.hidden_size = 2048;
    cfg.num_key_value_heads = 4;
    cfg.sliding_window = 64;
    const smaller: u64 = 2 * (3 * (2 * 64 - 1) * 4 * (192 + 128) * 2 + 256 * 2048 * 2) + 3 * 64 * 2048 * 2;
    try t.expectEqual(smaller, prefillRequestTerms(&cfg, 1024, 2048, 4, 512, .{}).state_bytes);
}


test "disabled prefix cache: sizing releases the cache reserve on every arch" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const saved_capacity = launch_state.prefix_cache_capacity;
    const saved_ask = launch_state.prefix_cache_mem_bytes;
    defer launch_state.prefix_cache_capacity = saved_capacity;
    defer launch_state.prefix_cache_mem_bytes = saved_ask;
    const saved_ram = launch_state.prefix_cache_ram_enabled;
    defer launch_state.prefix_cache_ram_enabled = saved_ram;
    var gated = fixtures.longCtxTestConfig();
    var other = fixtures.longCtxTestConfig();
    other.model_type = "not_a_served_arch";
    const configs = [_]*model_mod.ModelConfig{ &gated, &other };
    for ([_]u64{ 0, 2 << 30, 60 << 30 }) |ask| {
        launch_state.prefix_cache_mem_bytes = ask;
        launch_state.prefix_cache_capacity = 0;
        for (configs) |cfg| {
            try testing.expectEqual(@as(u64, 0), bills_policy.ctxSizingCacheReserve(cfg));
        }
        try testing.expectEqual(@as(u64, 0), bills_policy.legacyPrefixCacheAsk(&other));
        launch_state.prefix_cache_capacity = 32;
        launch_state.prefix_cache_ram_enabled = false;
        for (configs) |cfg| {
            try testing.expectEqual(@as(u64, 0), bills_policy.ctxSizingCacheReserve(cfg));
        }
        try testing.expectEqual(@as(u64, 0), bills_policy.legacyPrefixCacheAsk(&other));
        launch_state.prefix_cache_ram_enabled = true;
    }
    launch_state.prefix_cache_capacity = 32;
    launch_state.prefix_cache_ram_enabled = true;
    launch_state.prefix_cache_mem_bytes = 10 << 30;
    try testing.expectEqual(bills_policy.CTX_SIZING_CACHE_RESERVE, bills_policy.ctxSizingCacheReserve(&gated));
    try testing.expectEqual(launch_state.prefix_cache_mem_bytes, bills_policy.ctxSizingCacheReserve(&other));
    try testing.expectEqual(launch_state.prefix_cache_mem_bytes, bills_policy.legacyPrefixCacheAsk(&other));
    try testing.expectEqual(@as(u64, 8 << 30), bills_policy.defaultPrefixCacheAskFor(&other, launch_state.PREFIX_CACHE_MEM_DEFAULT, false, 8 << 30));
    // `--prefix-cache-mem off --prefix-cache-disk 12GB` keeps no idle RAM.
    const saved_disk = launch_state.prefix_cache_disk_bytes;
    defer launch_state.prefix_cache_disk_bytes = saved_disk;
    launch_state.prefix_cache_disk_bytes = 12 << 30;
    launch_state.prefix_cache_ram_enabled = false;
    try testing.expectEqual(@as(u64, 0), bills_policy.legacyPrefixCacheAsk(&other));
}


test "a Qwen request commits its whole cache at admission, as admission counts what it is still to grow; MiMo commits none" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const cfg = fixtures.qwen4ExpOomConfig();
    const ctx = bills_mlx.getEffectiveContextLength(&cfg);
    const chunk = bills_ledger.chunkBoundsOf(&cfg).max;
    // A long prompt reserves the prompt, the reply and a chunk; a short one grows to its reply by the cache's steps.
    for ([_]u64{ 40_000, 1_000 }) |seq| {
        // The KV grows on MLX's page grid, the history on the policy alone.
        const cap = bills_mlx.cacheCapacityTokens(&cfg, seq, 4096, chunk, ctx, 0, 8);
        const history = bills_mlx.cacheCapacityTokens(&cfg, seq, 4096, chunk, ctx, 0, null);
        try std.testing.expect(cap >= seq + 4096);
        // Beside it the old copy and tail of the dearest decode regrow, which the request allocates after admission too.
        try std.testing.expectEqual(cap * bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8) + history * bills_policy.statePerTokenBilled(&cfg) + bills_mlx.decodeRegrowBytes(&cfg, seq, 4096, 8, chunk, .{}), bills_mlx.admissionCommitBytes(&cfg, seq, 4096, 8, chunk, .{}));
    }
    const mimo = model_mod.ModelConfig{ .model_type = "mimo_v2" };
    try std.testing.expectEqual(@as(u64, 0), bills_mlx.admissionCommitBytes(&mimo, 40_000, 4096, 8, chunk, .{}));
}


test "GLM release defaults advertise the full context at the widest prefill chunk that keeps it" {
    if (!fixtures.archBuilt("glm5")) return error.SkipZigTest;
    var cfg = try fixtures.glmAssistantFixture();
    cfg.pinned_prefill_chunk = 0;
    const kv_bits: u64 = 8;
    const cap = cfg.contextCap();
    // Sushi-2.5bpw with vision and the A4 assistant, as its boot measured: 104.35 GB active, 115.9 GB ceiling.
    const ceiling: u64 = 115_904 * 1024 * 1024;
    const active: u64 = 104_350_000_000;
    try std.testing.expectEqual(@as(u32, 2048), bills_mlx.resolvePrefillChunk(&cfg, kv_bits, ceiling, active, 0, 0));
    try std.testing.expectEqual(cap, bills_mlx.advertisedContextAt(&cfg, kv_bits, ceiling, active, 2048));
    // A 1 GiB idle cache reserve takes the same bytes as a 1 GiB lower ceiling: 2048 rows would cost
    // advertised context there, 1024 keeps all of it.
    const reserved = ceiling - 1024 * 1024 * 1024;
    try std.testing.expect(bills_mlx.advertisedContextAt(&cfg, kv_bits, reserved, active, 2048) < cap);
    try std.testing.expectEqual(@as(u32, 1024), bills_mlx.resolvePrefillChunk(&cfg, kv_bits, reserved, active, 0, 0));
    try std.testing.expectEqual(cap, bills_mlx.advertisedContextAt(&cfg, kv_bits, reserved, active, 1024));
    // The least free memory at which 1024 rows still advertise the position cap keeps 1024.
    var low: u64 = 0;
    var high: u64 = ceiling - active;
    while (low < high) {
        const mid = low + (high - low) / 2;
        if (bills_mlx.advertisedContextAt(&cfg, kv_bits, active + mid, active, 1024) >= cap) high = mid else low = mid + 1;
    }
    try std.testing.expect(bills_mlx.advertisedContextAt(&cfg, kv_bits, active + low, active, 2048) < cap);
    try std.testing.expectEqual(@as(u32, 1024), bills_mlx.resolvePrefillChunk(&cfg, kv_bits, active + low, active, 0, 0));
    // Far less memory: every widening costs advertised context.
    try std.testing.expectEqual(@as(u32, 512), bills_mlx.resolvePrefillChunk(&cfg, kv_bits, active + 8 * 1024 * 1024 * 1024, active, 0, 0));
}


test "GLM prefill chunk never widens past the width its numerics are built for" {
    if (!fixtures.archBuilt("glm5")) return error.SkipZigTest;
    var cfg = try model_mod.parseConfigFromJson(std.testing.allocator, @embedFile("fixtures/glm5_config.json"));
    const roomy: u64 = 1 << 40;
    for ([_]bool{ false, true }) |assistant| {
        cfg.dflash.loaded = assistant;
        for ([_]u64{ 16, 8 }) |kv_bits| try std.testing.expectEqual(@as(u32, 2048), bills_mlx.resolvePrefillChunk(&cfg, kv_bits, roomy, 0, 0, 0));
    }
}


test "GLM admission credits the hot cache, so an eviction lets a long prefill in" {
    if (!fixtures.archBuilt("glm5")) return error.SkipZigTest;
    const cfg = try model_mod.parseConfigFromJson(std.testing.allocator, @embedFile("fixtures/glm5_config.json"));
    const gb: u64 = 1 << 30;
    const bill = creditedAdmissionBill(&cfg, 20 * gb, 19 * gb, 3 * gb / 2, 3 * gb / 2, 2048);
    try std.testing.expectEqual(AdmissionVerdict.evict, admissionVerdict(bill));
    try std.testing.expectEqual(AdmissionVerdict.refuse, admissionVerdict(creditedAdmissionBill(&cfg, 21 * gb, 19 * gb, 3 * gb / 2, 3 * gb / 2, 2048)));
}


test "bill pin: kvBytesPerTokenAtBits" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 1, 98_304, 12_345_678 }) |dense| for ([_]u64{ 4, 6, 8, 16 }) |bits| got.add(bills_policy.kvBytesPerTokenAtBits(dense, bits));
    try fixtures.pinEq("kvBytesPerTokenAtBits", &.{
        0,       0,       0,       1,        27648, 39936, 52224, 98304,
        3472221, 5015431, 6558641, 12345678,
    }, got.slice());
}


test "bill pin: slotRingBytes" {
    try fixtures.pinConfigs("slotRingBytes", &.{ 98304, 98304, 207572352, 348541440, 147636736, 147636736, 6303744, 6303744 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(bills_policy.slotRingBytes(c, b));
        }
    }.run);
}


test "bill pin: batchedDecodeRowsBytes" {
    try fixtures.pinConfigs("batchedDecodeRowsBytes", &.{ 0, 31449600, 0, 0 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.batchedDecodeRowsBytes(c));
        }
    }.run);
}


test "bill pin: statePerTokenBilled" {
    try fixtures.pinConfigs("statePerTokenBilled", &.{ 2304, 0, 704, 0 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.statePerTokenBilled(c));
        }
    }.run);
}


test "bill pin: sessionBytesPerToken" {
    try fixtures.pinConfigs("sessionBytesPerToken", &.{ 17600, 29120, 12240, 23040, 6688, 11968, 890, 890 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(bills_policy.sessionBytesPerToken(c, b));
        }
    }.run);
}


test "bill pin: the MTP head terms" {
    try fixtures.pinConfigs("mtpHead", &.{
        2048, 8192, 192, 1, 0, 0, 0, 1,
        0,    0,    0,   0, 0, 0, 0, 0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.mtpHeadKvBytesPerToken(c));
            g.add(bills_policy.mtpHeadQsaRingBytes(c));
            g.add(bills_policy.mtpHeadStateBytesPerToken(c));
            g.add(bills_policy.mtpHeadDefaultOn(c));
        }
    }.run);
}


test "bill pin: prefillFfnWidth prefillStreamBytesPerToken prefillDequantWeightBytes" {
    try fixtures.pinConfigs("prefillWidths", &.{
        7040, 614400, 108134400, 16384, 812032, 0, 18432, 1032192,
        0,    15360,  0,         0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_mlx.prefillFfnWidth(c));
            g.add(bills_mlx.prefillStreamBytesPerToken(c));
            g.add(bills_mlx.prefillDequantWeightBytes(c));
        }
    }.run);
}


test "bill pin: prefillMemoryNeeded" {
    try fixtures.pinConfigs("prefillMemoryNeeded", &.{
        1155274240, 945764388,  1167114240, 939458596,  1598768640, 1300559908, 1610608640, 1294254116,
        2457994240, 1846628388, 3286794240, 2635202596, 3989079040, 3071496228, 4817879040, 3860070436,
        1381541280, 1122682020, 1387361280, 1115656228, 2036788640, 1646879908, 2042608640, 1639854116,
        2967161280, 1967242020, 3374561280, 2705416228, 5029579200, 3617176356, 5436979200, 4355350564,
        1530475200, 1245925156, 1534515200, 1233379364, 2340008640, 1893551908, 2344048640, 1881006116,
        2223235200, 1658821156, 2506035200, 2010595364, 4771274880, 3697252900, 5054074880, 4049027108,
        1153777840, 938423268,  1144060340, 921015476,  1603518640, 1298215908, 1593801140, 1280808116,
        1901047840, 970991268,  1220822840, 982425476,  3316625440, 2103453348, 2636400440, 2114887556,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            const terms = bills_mlx.PrefillRequestTerms{ .reserved_kv_bytes = 1 << 20, .state_bytes = 2 << 20, .checkpoint_bytes = 3 << 20, .shared_resident_bytes = 1 << 19, .grow_coexist_bytes = 5, .qsa_ring_bytes = 7, .mtp_head_kv_bytes = 11, .dflash_bytes = 13, .uplift_16ths = 16, .dequant_scratch_bytes = 17 << 20 };
            for ([_]u64{ 1000, 70_000 }) |seq| for ([_]u64{ 512, 2048 }) |chunk| for (fixtures.pin_bits) |b| {
                for ([_]bills_mlx.PrefillRequestTerms{ .{}, terms }) |t|
                    g.add(bills_mlx.prefillMemoryNeeded(seq, c.num_attention_heads, c.num_key_value_heads, c.kvBytesPerToken(), c.head_dim, c.prefillScoreHeadDim(), c.hidden_size, bills_mlx.prefillFfnWidth(c), b, chunk, c.prefillAttnKeys(seq), bills_mlx.prefillStreamBytesPerToken(c), bills_mlx.prefillDequantWeightBytes(c), t));
            };
        }
    }.run);
}


test "bill pin: prefillTransientReserve and prefillTransientReserveAtKv" {
    try fixtures.pinConfigs("prefillTransientReserve", &.{
        913670144,  2007965696, 3841163264,  5598519296,  912621568,  1751965696, 3832774656,  5342519296,
        1641361120, 1847799520, 6463500000,  6660108000,  1814295680, 1814295680, 6626604160,  6626604160,
        1637207552, 1701999104, 5399432704,  5462045184,  1635074560, 1747620352, 5397070336,  5505716736,
        1657405440, 1657405440, 10465443840, 10465443840, 1657405440, 1657405440, 10465443840, 10465443840,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| for ([_]u64{ 512, 4096 }) |chunk| {
                g.add(bills_mlx.prefillTransientReserve(c, b, chunk));
                g.add(bills_mlx.prefillTransientReserveAtKv(c, b, chunk, 100_000));
            };
        }
    }.run);
}


test "bill pin: the per-forward scratch terms" {
    try fixtures.pinConfigs("scratchTerms", &.{
        0,         0,         0,         4231168, 350000,     0,         0,         0,
        143360000, 431128576, 0,         0,       0,          143360000, 813694976, 65536,
        0,         0,         167772160, 0,       1090560,    0,         0,         167772160,
        0,         1090560,   0,         0,       167772160,  0,         0,         0,
        0,         0,         350000,    0,       0,          0,         0,         179200000,
        0,         0,         0,         0,       1433600000, 0,         0,         0,
        0,         0,         0,         0,       0,          0,         0,         0,
        0,         0,         0,         0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1, 512, 4096 }) |fwd| {
                g.add(bills_mlx.slidingBandScoreBytes(c, fwd));
                g.add(bills_mlx.fp8DequantScratchBytes(c, fwd));
                g.add(bills_mlx.trunkDecodeScratchBytes(c, fwd));
                g.add(bills_mlx.kvDequantScratchBytes(c, 70_000, fwd));
                g.add(bills_mlx.qsaMaskBytes(c, fwd, 70_000));
            }
        }
    }.run);
}


test "bill pin: prefillChunkCap" {
    try fixtures.pinConfigs("prefillChunkCap", &.{
        10737418240, 10737418240, 3221225472, 3221225472, 10737418240, 9663676416, 3221225472, 2147483648,
        10737418240, 9663676416,  3221225472, 2147483648, 10737418240, 9663676416, 3221225472, 2147483648,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 100 * fixtures.pin_gib, 60 * fixtures.pin_gib }, .{ 32 * fixtures.pin_gib, 20 * fixtures.pin_gib } }) |m| for ([_]u64{ 0, 4 * fixtures.pin_gib }) |ask|
                g.add(bills_mlx.prefillChunkCap(c, m[0], m[1], 2 * fixtures.pin_gib, ask));
        }
    }.run);
}


test "bill pin: resolvePrefillChunk and billedPrefillChunk" {
    try fixtures.pinConfigs("resolvePrefillChunk", &.{
        8192, 8192, 1024, 8192, 8192, 1024, 2048, 2048,
        1024, 2048, 2048, 1024, 4096, 4096, 1024, 4096,
        4096, 1024, 1024, 1024, 1024, 1024, 1024, 1024,
        2048, 2048, 1024, 2048, 2048, 1024, 512,  512,
        1024, 512,  512,  1024, 8192, 8192, 1024, 8192,
        8192, 1024, 2048, 2048, 1024, 2048, 2048, 1024,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 100 * fixtures.pin_gib, 60 * fixtures.pin_gib }, .{ 32 * fixtures.pin_gib, 20 * fixtures.pin_gib } }) |m| for (fixtures.pin_bits) |b| {
                g.add(bills_mlx.resolvePrefillChunk(c, b, m[0], m[1], 0, 2 * fixtures.pin_gib));
                g.add(bills_mlx.billedPrefillChunk(c, b, m[0], m[1], 0, 2 * fixtures.pin_gib, 0));
                g.add(bills_mlx.billedPrefillChunk(c, b, m[0], m[1], 0, 2 * fixtures.pin_gib, 1024));
            };
        }
    }.run);
}


test "bill pin: contextNeutralChunk and advertisedContextAt" {
    try fixtures.pinConfigs("advertisedContextAt", &.{
        974848,  2048, 974848,  2048, 1048576, 2048, 1048576, 2048,
        1048576, 2048, 1048576, 2048, 1000000, 2048, 1000000, 2048,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 512, 2048 }) |chunk| {
                g.add(bills_mlx.advertisedContextAt(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, chunk));
                g.add(bills_mlx.contextNeutralChunk(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 2048));
            }
        }
    }.run);
}


test "bill pin: sizerCtxKvBytes" {
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    launch_state.server_config.max_context_size = 100_000;
    try fixtures.pinConfigs("sizerCtxKvBytes", &.{ 1760098304, 2912098304, 1431572352, 2652541440, 816436736, 1344436736, 95303744, 95303744 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(bills_mlx.sizerCtxKvBytes(c, b));
        }
    }.run);
}


test "bill pin: sushiContextBytesAt and the max-context search" {
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    launch_state.server_config.max_context_size = 100_000;
    try fixtures.pinConfigs("maxSushiContext", &.{
        4802232960, 512,     1048576,    1048576, 200000,  3669110880, 512,    1048576,
        1048576,    200000,  3049059800, 512,     1048576, 1048576,    200000, 3195170789,
        512,        1048576, 1048576,    200000,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            const at = bills_mlx.sushiContextBytesAt(c, 100_000, 8);
            g.add(at.bytes);
            g.add(at.chunk);
            g.add(bills_mlx.maxSushiContextForBudget(c, 8, 40 * fixtures.pin_gib));
            g.add(bills_mlx.maxSushiContextAtWidth(c, 8, 40 * fixtures.pin_gib, 1024, .{}));
            g.add(bills_mlx.maxSushiContextUpTo(c, 200_000, 16, 40 * fixtures.pin_gib, null, .{ .mtp_on = true }));
        }
    }.run);
}


test "bill pin: loadServingBill" {
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    launch_state.server_config.max_context_size = 100_000;
    try fixtures.pinConfigsRagged("loadServingBill", &.{
        0, 1,      100000,     4802232960, 1048576, 8,   512, 0,
        1, 100000, 3937546336, 1048576,    8,       512, 0,   0,
        0, 0,
    }, .{ 7, 7, 2, 2 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            var exl3 = c.*;
            exl3.expert_layout = .exl3_k4;
            for ([_]*const fixtures.PinCfg{ c, &exl3 }) |cfg| {
                const bill = loadServingBill(cfg, 40 * fixtures.pin_gib);
                g.add(bill != null);
                if (bill) |b| {
                    g.add(b.requested_context);
                    g.add(b.needed);
                    g.add(b.max_context);
                    g.add(b.kv_bits);
                    g.add(b.chunk);
                }
            }
        }
    }.run);
}


test "bill pin: memoryContextAt and memoryContextAtChunk" {
    try fixtures.pinConfigs("memoryContextAt", &.{
        1048576, 1048576, 439808, 439808,  2051901, 2159911, 479887,  587897,
        3799051, 3953345, 922039, 1076334, 1076224, 1076224, 1076224, 1076224,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 100 * fixtures.pin_gib, 60 * fixtures.pin_gib }, .{ 32 * fixtures.pin_gib, 20 * fixtures.pin_gib } }) |m| {
                g.add(bills_mlx.memoryContextAt(c, m[0], m[1]));
                g.add(bills_mlx.memoryContextAtChunk(c, 8, m[0], m[1], 512));
            }
        }
    }.run);
}


test "bill pin: the cache reserve and the context margins" {
    try fixtures.pinConfigs("ctxReserve", &.{
        0,         2147483648, 536870912, 0,          930,       930,        930,       185344,
        185344,    185344,     1048576,   2789376,    1048576,   1024,       0,         2147483648,
        536870912, 0,          930,       930,        930,       185344,     185344,    185344,
        1048576,   2789376,    1048576,   1024,       0,         2147483648, 536870912, 0,
        930,       930,        930,       185344,     185344,    185344,     1048576,   2789376,
        1048576,   1024,       0,         2147483648, 536870912, 0,          930,       930,
        930,       185344,     185344,    185344,     1048576,   2789376,    1000000,   1076224,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.ctxSizingCacheReserve(c));
            g.add(bills_policy.ctxCacheShare(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 2 * fixtures.pin_gib));
            g.add(bills_policy.ctxCacheShare(100 * fixtures.pin_gib, 99 * fixtures.pin_gib, 2 * fixtures.pin_gib));
            g.add(bills_policy.billedAutoContext(c));
            for ([_]u32{ 1000, 200_000, 3_000_000 }) |m| {
                g.add(bills_policy.billedAdvertisedContext(c, m));
                g.add(bills_policy.safeAutoContext(m));
                g.add(bills_policy.autoContextFrom(m, c.contextCap(), c.defaultContext()));
            }
            g.add(bills_policy.memoryContextForMargined(c.defaultContext()));
        }
    }.run);
}


test "bill pin: contextForBudget and safeContextForBudget" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 0, 1 << 20 }) |per_tok| for ([_]u64{ 0, 2 * fixtures.pin_gib }) |reserve| {
        got.add(bills_policy.contextForBudget(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, reserve, per_tok));
        got.add(bills_policy.safeContextForBudget(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, reserve, per_tok, 131_072));
        got.add(bills_policy.safeContextForBudget(100 * fixtures.pin_gib, 99 * fixtures.pin_gib, reserve, per_tok, 0));
    };
    try fixtures.pinEq("safeContextForBudget", &.{
        0,    1024,  1024,  0,    1024, 1024, 26214, 26214,
        1024, 24903, 24903, 1024,
    }, got.slice());
}


test "bill pin: clampedPrefixCacheMem and ssdFirstPrefixCacheMem" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 0, 2 * fixtures.pin_gib, 80 * fixtures.pin_gib }) |req| {
        got.add(bills_policy.clampedPrefixCacheMem(req, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
        got.add(bills_policy.clampedPrefixCacheMem(req, 60 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
        got.add(bills_policy.ssdFirstPrefixCacheMem(req, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
        got.add(bills_policy.ssdFirstPrefixCacheMem(req, 60 * fixtures.pin_gib, 60 * fixtures.pin_gib, 4 * fixtures.pin_gib, fixtures.pin_gib));
    }
    try fixtures.pinEq("clampedPrefixCacheMem", &.{
        37580963840, 1, 4294967296,  4294967296, 2147483648, 1, 6442450944, 4294967296,
        37580963840, 1, 41875931136, 4294967296,
    }, got.slice());
}


test "bill pin: planHotCache" {
    try fixtures.pinConfigs("planHotCache", &.{
        8192,        512,         913670144,  1760098304, 40275904512, 1024,        512,        913670144,
        1760098304,  40275904512, 8192,       512,        913670144,   1760098304,  2147483648, 1024,
        512,         913670144,   1760098304, 2147483648, 4096,        512,         1641361120, 1431572352,
        39876739488, 1024,        512,        1641361120, 1431572352,  39876739488, 4096,       512,
        1641361120,  1431572352,  2147483648, 1024,       512,         1641361120,  1431572352, 2147483648,
        2048,        512,         1637207552, 816436736,  40496028672, 1024,        512,        1637207552,
        816436736,   40496028672, 2048,       512,        1637207552,  816436736,   2147483648, 1024,
        512,         1637207552,  816436736,  2147483648, 8192,        512,         1657405440, 95303744,
        41196963776, 1024,        512,        1657405440, 95303744,    41196963776, 8192,       512,
        1657405440,  95303744,    2147483648, 1024,       512,         1657405440,  95303744,   2147483648,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 0, 2 * fixtures.pin_gib }) |req| for ([_]u32{ 0, 1024 }) |over| {
                const p = bills_mlx.planHotCache(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, 100_000, 0, req, over);
                g.add(p.chunk);
                g.add(p.reserve_chunk);
                g.add(p.reserve);
                g.add(p.ctx_kv);
                g.add(p.budget);
            };
        }
    }.run);
}


test "bill pin: resolvedContextForLoad" {
    var got = fixtures.PinGot{};
    got.add(bills_policy.resolvedContextForLoad(50_000, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 262_144, 0));
    got.add(bills_policy.resolvedContextForLoad(0, 40_000, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 262_144, 0));
    got.add(bills_policy.resolvedContextForLoad(0, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 262_144, 0));
    got.add(bills_policy.resolvedContextForLoad(0, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 1 << 20, 16_000, 20_000));
    got.add(bills_policy.resolvedContextForLoad(0, 0, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 0, 262_144, 0));
    try fixtures.pinEq("resolvedContextForLoad", &.{ 50000, 40000, 22528, 20000, 952 }, got.slice());
}


test "bill pin: clampReserveWidth and perRequestFloorWidth" {
    try fixtures.pinConfigs("clampReserveWidth", &.{
        512, 512, 4096, 512,
        512, 512, 2048, 512,
        512, 512, 2048, 512,
        512, 512, 8192, 512,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_mlx.clampReserveWidth(c, 2048));
            g.add(bills_mlx.perRequestFloorWidth(c));
            g.add(bills_mlx.ladderTop(c));
            g.add(bills_ledger.chunkBoundsOf(c).min);
        }
    }.run);
}


test "bill pin: the unnamed hot-cache ask" {
    try fixtures.pinConfigs("defaultPrefixCacheAsk", &.{
        0,          0,          0,          0,          3221225472, 3221225472, 2147483648, 2147483648,
        5368709120, 5368709120, 5368709120, 5368709120, 0,          0,          0,          0,
        3221225472, 3221225472, 2147483648, 2147483648, 5368709120, 5368709120, 5368709120, 5368709120,
        0,          0,          0,          0,          3221225472, 1073741824, 2147483648, 2147483648,
        5368709120, 5368709120, 5368709120, 5368709120, 0,          0,          0,          0,
        3221225472, 3221225472, 2147483648, 2147483648, 5368709120, 5368709120, 5368709120, 5368709120,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 0, launch_state.PREFIX_CACHE_MEM_DEFAULT, 5 * fixtures.pin_gib }) |req| for ([_]bool{ false, true }) |explicit| {
                g.add(bills_policy.defaultPrefixCacheAsk(req, explicit, 3 * fixtures.pin_gib));
                g.add(bills_policy.defaultPrefixCacheAskFor(c, req, explicit, 3 * fixtures.pin_gib));
            };
        }
    }.run);
}


test "bill pin: oneSessionEntryBytes and oneSessionFor" {
    try fixtures.pinConfigs("oneSession", &.{
        2250651648,  2250651648, 36432432640, 5443498496, 1073741824,  2250651648, 1526246400,  1526246400,
        37433413536, 4442517600, 1073741824,  1526246400, 2052183552,  2052183552, 38071504936, 3804426200,
        1073741824,  2052183552, 96290880,    96290880,   37265182747, 4610748389, 1073741824,  96290880,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_mlx.oneSessionEntryBytes(c, 8, 100_000, 1024));
            const one = bills_mlx.oneSessionFor(c, 8, 100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, 100_000, 1024);
            g.add(one.session);
            g.add(one.room);
            g.add(one.bill);
            g.add(one.claim);
            g.add(one.ask());
        }
    }.run);
}


test "bill pin: diskBytesPerToken" {
    try fixtures.pinConfigs("diskBytesPerToken", &.{ 30030, 41550, 12240, 23040, 24708, 29988, 1660, 1660 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pin_bits) |b| g.add(bills_policy.diskBytesPerToken(c, b));
        }
    }.run);
}


test "bill pin: reservedCacheTokens" {
    var got = fixtures.PinGot{};
    for ([_]u64{ 100, 5000, 200_000 }) |seq| for ([_]u64{ 0, 4096 }) |max| got.add(bills_mlx.reservedCacheTokens(seq, max, 2048, 262_144));
    try fixtures.pinEq("reservedCacheTokens", &.{ 0, 0, 0, 0, 202048, 206144 }, got.slice());
}


test "bill pin: prefillRequestTerms" {
    try fixtures.pinConfigs("prefillRequestTerms", &.{
        53790720,  11796480,  115458048, 0,         0,         98304,     0,         0,
        16,        2048000,   53790720,  12779520,  115458048, 0,         0,         106496,
        10485760,  0,         16,        2048000,   53790720,  11796480,  0,         66846720,
        0,         98304,     0,         0,         16,        2048000,   53790720,  12779520,
        230916096, 0,         0,         106496,    10485760,  0,         16,        2048000,
        101253120, 11796480,  115458048, 0,         0,         98304,     0,         0,
        16,        2048000,   101253120, 12779520,  115458048, 0,         0,         106496,
        10485760,  0,         16,        2048000,   101253120, 11796480,  0,         125829120,
        0,         98304,     0,         0,         16,        2048000,   101253120, 12779520,
        230916096, 0,         0,         106496,    10485760,  0,         16,        2048000,
        84811776,  245366784, 346374144, 0,         0,         98304,     0,         0,
        20,        204800000, 84811776,  265814016, 346374144, 0,         0,         106496,
        217579520, 0,         20,        204800000, 84811776,  245366784, 346374144, 783360000,
        65280000,  98304,     0,         0,         20,        204800000, 84811776,  265814016,
        461832192, 0,         0,         106496,    217579520, 0,         20,        204800000,
        153354240, 245366784, 346374144, 0,         0,         98304,     0,         0,
        20,        204800000, 153354240, 265814016, 346374144, 0,         0,         106496,
        217579520, 0,         20,        204800000, 153354240, 245366784, 346374144, 1474560000,
        122880000, 98304,     0,         0,         20,        204800000, 153354240, 265814016,
        461832192, 0,         0,         106496,    217579520, 0,         20,        204800000,
        62962560,  0,         0,         0,         1360000,   207572352, 0,         0,
        20,        3276800,   62962560,  15173632,  0,         0,         1360000,   207572352,
        0,         0,         20,        3276800,   62962560,  0,         0,         75202560,
        1360000,   207572352, 0,         0,         20,        3276800,   62962560,  15173632,
        0,         0,         1360000,   207572352, 0,         0,         20,        3276800,
        94924800,  0,         0,         0,         2560000,   348541440, 0,         0,
        20,        3276800,   94924800,  15173632,  0,         0,         2560000,   348541440,
        0,         0,         20,        3276800,   94924800,  0,         0,         117964800,
        2560000,   348541440, 0,         0,         20,        3276800,   94924800,  15173632,
        0,         0,         2560000,   348541440, 0,         0,         20,        3276800,
        79511040,  0,         0,         0,         136000000, 207572352, 0,         0,
        20,        167772160, 79511040,  15173632,  0,         0,         136000000, 207572352,
        0,         0,         20,        167772160, 79511040,  0,         0,         734400000,
        81600000,  207572352, 0,         0,         20,        167772160, 79511040,  15173632,
        0,         0,         136000000, 207572352, 0,         0,         20,        167772160,
        143769600, 0,         0,         0,         256000000, 348541440, 0,         0,
        20,        167772160, 143769600, 15173632,  0,         0,         256000000, 348541440,
        0,         0,         20,        167772160, 143769600, 0,         0,         1382400000,
        153600000, 348541440, 0,         0,         20,        167772160, 143769600, 15173632,
        0,         0,         256000000, 348541440, 0,         0,         20,        167772160,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
        0,         0,         0,         0,         0,         0,         0,         0,
        20,        0,         0,         0,         0,         0,         0,         0,
        0,         0,         20,        0,         0,         0,         0,         0,
        0,         0,         0,         0,         20,        0,         0,         0,
        0,         0,         0,         0,         0,         0,         20,        0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1000, 100_000 }) |seq| for (fixtures.pin_bits) |b| for (fixtures.pinWarms()) |w| {
                const t = prefillRequestTerms(c, seq, 4096, b, 2048, w);
                g.add(t.reserved_kv_bytes);
                g.add(t.state_bytes);
                g.add(t.checkpoint_bytes);
                g.add(t.shared_resident_bytes);
                g.add(t.grow_coexist_bytes);
                g.add(t.qsa_ring_bytes);
                g.add(t.mtp_head_kv_bytes);
                g.add(t.dflash_bytes);
                g.add(t.uplift_16ths);
                g.add(t.dequant_scratch_bytes);
            };
        }
    }.run);
}


test "bill pin: growCoexistBytes and the eval-window terms" {
    try fixtures.pinConfigs("growCoexist", &.{
        0,          0,          491520000,  0,         409600000,  4915200000, 1,          16,
        20,         1092266666, 1092266666, 655360000, 1092266666, 546133333,  4915199997, 1,
        20,         20,         0,          0,         536203636,  0,          446836363,  4915199993,
        1,          20,         20,         0,         0,          491520000,  0,          409600000,
        4915200000, 4,          20,         20,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (fixtures.pinWarms()) |w| g.add(bills_mlx.growCoexistBytes(c, w, 100_000, 120_000, 98_304));
            g.add(bills_mlx.oldBuffersInEvalWindow(c, 50_000, 2048, 98_304));
            g.add(bills_mlx.oldBuffersInEvalWindow(c, 50_000, 1, 98_304));
            g.add(bills_mlx.attnLayersPerEvalWindow(c, 4));
            g.add(bills_mlx.billUplift16ths(c, 1000));
            g.add(bills_mlx.billUplift16ths(c, 200_000));
        }
    }.run);
}


test "bill pin: prefillNeededAtChunk" {
    try fixtures.pinConfigs("prefillNeededAtChunk", &.{
        1158641464, 1170118456, 929714176,  1285576504, 1473158464, 1484635456, 1290853696, 1600093504,
        1215575864, 1227052856, 927666176,  1342510904, 1530092864, 1541569856, 1288805696, 1657027904,
        4598979200, 4892344960, 3701379200, 5036667520, 6443059712, 6740603392, 5545459712, 6884925952,
        5838183040, 6131548800, 4148583040, 6275871360, 7712737792, 8010281472, 6023137792, 8154604032,
        1803507840, 1822474880, 1624913280, 1822474880, 2374163840, 2393130880, 2280160640, 2393130880,
        2030576000, 2049543040, 1798528640, 2049543040, 2601232000, 2620199040, 2453776000, 2620199040,
        3712812640, 3731779680, 2726812640, 3731779680, 6033032800, 6051999840, 5047032800, 6051999840,
        5215395200, 5234362240, 3359395200, 5234362240, 7579852160, 7598819200, 5723852160, 7598819200,
        2172301720, 2172301720, 2089683520, 2356826520, 2729646720, 2729646720, 2729646720, 2914171520,
        2203677440, 2203677440, 2121102080, 2388202240, 2760733440, 2760733440, 2760733440, 2945258240,
        3083302360, 3083302360, 3083302360, 3452351960, 5349401560, 5349401560, 5349401560, 5718451160,
        3829642880, 3829642880, 3829642880, 4198692480, 6094567040, 6094567040, 6094567040, 6463616640,
        2979452589, 2979452589, 2824623789, 2979452589, 4023932589, 4023932589, 4023932589, 4023932589,
        2979452589, 2979452589, 2824623789, 2979452589, 4023932589, 4023932589, 4023932589, 4023932589,
        3199727589, 3199727589, 3199727589, 3199727589, 7446460389, 7446460389, 7446460389, 7446460389,
        3199727589, 3199727589, 3199727589, 3199727589, 7446460389, 7446460389, 7446460389, 7446460389,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1000, 100_000 }) |seq| for (fixtures.pin_bits) |b| for ([_]u64{ 512, 2048 }) |chunk| for (fixtures.pinWarms()) |w|
                g.add(bills_mlx.prefillNeededAtChunk(c, seq, 4096, b, chunk, w));
        }
    }.run);
}


test "bill pin: defaultRequestBill" {
    try fixtures.pinConfigs("defaultRequestBill", &.{ 546347013, 1625568640, 1037824640, 3974850117 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(defaultRequestBill(c));
        }
    }.run);
}


test "bill: an empty request holds the one row its forward runs, so a config with no default context bills its default request" {
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    for (fx.all()) |c| {
        const hold = bills_mlx.requestHold(c, 0, 0, 2048, bills_mlx.getEffectiveContextLength(c), 0);
        try testing.expectEqual(@as(u64, 1), hold.end);
        try testing.expect(defaultRequestBill(c) > 0);
    }
}


test "bill: a checkpoint's pooled-bank copy is priced at any row count the max-context search asks, past a c_int too" {
    try test_note.needArchs(&.{"qwen4"});
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    const c = &fx.qwen;
    try testing.expect(c.qsaHistoryBytesPerToken() > 0);
    const ratio: u64 = @max(c.indexer_compress_ratio, 1);
    for ([_]u64{ 4096, 1 << 31, 1 << 32, std.math.maxInt(u32) }) |rows| {
        const want = @as(u64, c.attnCacheLayerCount()) * bills_mlx.pooledCacheBytes(c, rows / ratio * c.qsaPooledRowBytes());
        try testing.expectEqual(want, bills_mlx.commitQsaCopyBytes(c, rows));
    }
}


test "bill: commitTrimBytesForHold prices MTP head QSA serially with trunk QSA handoff" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    var cfg = fixtures.qwen4ExpLive364kConfig();
    cooler_side.forTest(&cfg, true);
    cfg.expert_layout = .exl3_k4;
    cfg.expert_quant_codebook = .spec1;
    cfg.trunk_quant = null;
    cfg.quant_bits = 0;
    try testing.expect(cooler_side.onEngine(&cfg));
    const ratio: u64 = @max(cfg.indexer_compress_ratio, 1);
    const hold: trunk.Hold = .{ .reserve = 4096, .end = 4096 };
    const blocks: u64 = hold.end / ratio;
    const one_bank = bills_mlx.pooledCacheBytes(&cfg, blocks *| cfg.qsaPooledRowBytes());
    try testing.expect(one_bank > 0);
    // Under --mtp-head-kv-quant (kv_bits=8, head_bits=8), the widest KV buffer cut (544 B/tok)
    // is smaller than the trunk QSA pooled-bank handoff (816 B/tok). Because the MTP head's KV
    // and QSA bank shrink and settle BEFORE `handoffHistory`, they never overlap the trunk banks.
    const trunk_only = bills_mlx.commitTrimBytesForHold(&cfg, 8, hold, false, 8);
    const with_head = bills_mlx.commitTrimBytesForHold(&cfg, 8, hold, true, 8);
    try testing.expectEqual(@as(u64, cfg.attnCacheLayerCount()) * one_bank, trunk_only);
    try testing.expectEqual(trunk_only, with_head);

    // When a trunk has no QSA banks of its own, a QSA MTP head still bills its 1 bank.
    var head_only_cfg = cfg;
    head_only_cfg.indexer_budget = 0;
    try testing.expectEqual(@as(u64, 0), bills_mlx.commitQsaCopyBytesFor(&head_only_cfg, hold.end, false));
    try testing.expectEqual(one_bank, bills_mlx.commitQsaCopyBytesFor(&head_only_cfg, hold.end, true));

    // Public commitTrimBytes path under --mtp-head-kv-quant + kv8 prices the trunk's attn banks
    // at `mtp_hold.end` (larger than trunk-only only by MTP's speculative rows past end).
    const saved_head = trunk.Trunk.mtp_head_kv_quant_override;
    const saved_kv = launch_state.configured_kv_quant;
    defer {
        trunk.Trunk.mtp_head_kv_quant_override = saved_head;
        launch_state.configured_kv_quant = saved_kv;
    }
    trunk.Trunk.mtp_head_kv_quant_override = true;
    launch_state.configured_kv_quant = trunk.KVQuantConfig.affine(8);
    const mtp_hold = bills_mlx.requestHold(&cfg, 4000, 96, cfg.prefillStartWidth(), bills_mlx.getEffectiveContextLength(&cfg), bills_mlx.speculativeRowsPastEnd(&cfg, .{ .mtp_on = true }));
    const mtp_one_bank = bills_mlx.pooledCacheBytes(&cfg, (mtp_hold.end / ratio) *| cfg.qsaPooledRowBytes());
    try testing.expectEqual(
        @as(u64, cfg.attnCacheLayerCount()) * mtp_one_bank,
        bills_mlx.commitTrimBytes(&cfg, 4000, 96, 8, cfg.prefillStartWidth(), .{ .mtp_on = true }),
    );

    // An arch with trunk QSA history (`qsaHistoryBytesPerToken() > 0`) but no MTP head QSA
    // must not bill a phantom head QSA bank even when `head_init` is true.
    if (fixtures.archBuilt("glm5")) {
        var fx = try fixtures.PinFx.init();
        defer fx.deinit();
        var glm = fx.glm;
        cooler_side.forTest(&glm, true);
        try testing.expect(glm.qsaHistoryBytesPerToken() > 0);
        try testing.expectEqual(@as(u64, 0), bills_policy.mtpHeadQsaRingBytes(&glm));
        try testing.expectEqual(
            bills_mlx.commitTrimBytesForHold(&glm, 8, hold, false, 8),
            bills_mlx.commitTrimBytesForHold(&glm, 8, hold, true, 8),
        );
    }
}


test "bill pin: chooseRequestPrefillChunk and requestPrefillPick" {
    try fixtures.pinConfigs("chooseRequestPrefillChunk", &.{
        4096, 4096, 4096, 2048,
        4096, 4096, 4096, 2048,
        1024, 1024, 1024, 2048,
        4096, 4096, 4096, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        2048, 2048, 2048, 2048,
        8192, 8192, 8192, 2048,
        8192, 8192, 8192, 2048,
        1024, 1024, 1024, 2048,
        8192, 8192, 8192, 2048,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 1000, 100_000 }) |seq| for ([_]u64{ 6 * fixtures.pin_gib, 40 * fixtures.pin_gib }) |avail| {
                g.add(bills_mlx.chooseRequestPrefillChunk(c, seq, 4096, 8, avail, 2048, .{}));
                g.add(bills_mlx.chooseRequestPrefillChunk(c, seq, 4096, 8, avail, 2048, .{ .mtp_on = true }));
                g.add(bills_mlx.requestPrefillPick(c, seq, 4096, 8, avail, false, .{}));
                g.add(bills_mlx.requestPrefillPick(c, seq, 4096, 8, avail, true, .{}));
            };
        }
    }.run);
}


test "bill pin: rungWidth" {
    try fixtures.pinConfigs("rungWidth", &.{
        4096, 4096, 512,
        8192, 4096, 512,
        4096, 4096, 512,
        4096, 4096, 512,
        2048, 4096, 512,
        2048, 4096, 512,
        1024, 4096, 512,
        1024, 4096, 512,
        512,  4096, 512,
        512,  4096, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        1024, 2048, 512,
        1024, 2048, 512,
        512,  2048, 512,
        512,  2048, 512,
        4096, 2048, 512,
        8192, 2048, 512,
        4096, 2048, 512,
        4096, 2048, 512,
        2048, 2048, 512,
        2048, 2048, 512,
        1024, 2048, 512,
        1024, 2048, 512,
        512,  2048, 512,
        512,  2048, 512,
        8192, 8192, 512,
        8192, 8192, 512,
        4096, 8192, 512,
        4096, 8192, 512,
        2048, 8192, 512,
        2048, 8192, 512,
        1024, 8192, 512,
        1024, 8192, 512,
        512,  8192, 512,
        512,  8192, 512,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for (bills_policy.PREFILL_CHUNK_LADDER) |rung| for ([_]bool{ false, true }) |gated| {
                g.add(bills_mlx.rungWidth(c, 100_000, rung, gated));
                g.add(bills_ledger.chunkBoundsOf(c).max);
                g.add(bills_ledger.chunkBoundsOf(c).min);
            };
        }
    }.run);
}


test "bill pin: prefillChunkCost and the adaptive width" {
    try fixtures.pinConfigs("adaptivePrefillWidth", &.{
        2015830016, 5661433856, 512,  512,  0,          1,           512,  512,
        0,          1,          512,  1024, 0,          0,           2048, 2048,
        0,          0,          512,  1024, 0,          0,           2048, 4096,
        0,          0,          1,    1,    1854066400, 6710243040,  512,  512,
        0,          1,          512,  512,  0,          1,           512,  1024,
        0,          0,          2048, 2048, 0,          0,           512,  1024,
        0,          0,          2048, 4096, 0,          0,           1,    1,
        1705423360, 5489439232, 512,  512,  0,          1,           512,  512,
        0,          1,          512,  1024, 0,          0,           2048, 2048,
        0,          0,          512,  1024, 0,          0,           2048, 4096,
        0,          0,          1,    1,    1657647104, 10467377152, 512,  512,
        0,          1,          512,  512,  0,          1,           512,  1024,
        0,          0,          2048, 2048, 0,          0,           512,  1024,
        0,          0,          2048, 4096, 0,          0,           1,    1,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_]u64{ 512, 4096 }) |width| g.add(bills_mlx.prefillChunkCost(c, 8, width, 100_000, .{}));
            for ([_]u64{ fixtures.pin_gib, 6 * fixtures.pin_gib, 40 * fixtures.pin_gib }) |headroom| for ([_]u32{ 512, 2048 }) |current| {
                var st = mtp_plan.AdaptiveWidthState{};
                g.add(bills_mlx.adaptivePrefillWidth(c, 8, 100_000, headroom, current, 8192, &st));
                g.add(bills_mlx.adaptivePrefillWidth(c, 8, 100_000, headroom, current, 8192, &st));
                g.add(st.supporting);
                g.add(st.ratcheted);
            };
            g.add(bills_mlx.adaptivePrefillChunkEnabled(c));
            g.add(bills_mlx.perRequestPrefillChunkEnabled(c));
        }
    }.run);
}


test "bill pin: admissionAvailable and prefillHeadroomFrom" {
    var got = fixtures.PinGot{};
    got.add(bills_policy.admissionAvailable(100 * fixtures.pin_gib, 60 * fixtures.pin_gib));
    got.add(bills_policy.admissionAvailable(60 * fixtures.pin_gib, 100 * fixtures.pin_gib));
    got.add(bills_mlx.prefillHeadroomFrom(100 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib));
    got.add(bills_mlx.prefillHeadroomFrom(60 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib));
    try fixtures.pinEq("admissionAvailable", &.{ 42949672960, 0, 41875931136, 0 }, got.slice());
}


test "bill pin: creditedAdmissionBill and its verdict" {
    try fixtures.pinConfigs("creditedAdmissionBill", &.{
        10737418240, 12884901888, 5368709120,  3221225472,  1024,        1,           1,           0,
        2147483648,  12884901888, 10737418240, 5368709120,  3221225472,  1024,        0,           1,
        1,           2147483648,  12884901888, 11811160064, 5368709120,  3221225472,  1024,        0,
        1,           1,           2147483648,  146276352,   10737418240, 12884901888, 5368709120,  3221225472,
        1024,        1,           1,           0,           2147483648,  12884901888, 10737418240, 5368709120,
        3221225472,  1024,        0,           1,           1,           2147483648,  12884901888, 11811160064,
        5368709120,  3221225472,  1024,        0,           1,           1,           2147483648,  0,
        10737418240, 12884901888, 5368709120,  3221225472,  1024,        1,           1,           0,
        2147483648,  12884901888, 10737418240, 5368709120,  3221225472,  1024,        0,           1,
        1,           2147483648,  12884901888, 11811160064, 5368709120,  3221225472,  1024,        0,
        1,           1,           2147483648,  209273344,   10737418240, 12884901888, 0,           0,
        1024,        1,           1,           0,           0,           12884901888, 10737418240, 0,
        0,           1024,        0,           0,           2,           0,           12884901888, 11811160064,
        0,           0,           1024,        0,           0,           2,           0,           0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            for ([_][2]u64{ .{ 10 * fixtures.pin_gib, 12 * fixtures.pin_gib }, .{ 12 * fixtures.pin_gib, 10 * fixtures.pin_gib }, .{ 12 * fixtures.pin_gib, 11 * fixtures.pin_gib } }) |m| {
                const bill = creditedAdmissionBill(c, m[0], m[1], 5 * fixtures.pin_gib, 3 * fixtures.pin_gib, 1024);
                g.add(bill.needed);
                g.add(bill.available);
                g.add(bill.evictable);
                g.add(bill.reclaimable);
                g.add(bill.chunk);
                g.add(bill.fits());
                g.add(bill.fitsAfterEviction());
                g.add(admissionVerdict(bill));
                g.add(pinnedResidentBytes(bill));
            }
            g.add(bills_mlx.admissionCommitBytes(c, 5000, 4096, 8, bills_ledger.chunkBoundsOf(c).max, .{}));
        }
    }.run);
}


test "bill pin: admissionLogLevel" {
    var got = fixtures.PinGot{};
    for ([_]bool{ false, true }) |first| for ([_]u64{ 5, 9, 10 }) |needed| got.add(admissionLogLevel(needed, 10, first));
    try fixtures.pinEq("admissionLogLevel", &.{ 3, 3, 2, 2, 2, 2 }, got.slice());
}


test "bill pin: the refusal sentences" {
    const a = std.testing.allocator;
    const bill = AdmissionBill{ .needed = 13_664 << 20, .available = 13_374 << 20, .evictable = 7_802 << 20, .reclaimable = 2_000 << 20, .chunk = 512 };
    const plain = try memoryRefusalMessage(a, 5000, 4096, 1200, bill, false);
    defer a.free(plain);
    try std.testing.expectEqualStrings("Not enough GPU memory for this request: with a 5000-token prompt and max_tokens 4096 it needs 13.4 GB, and 13.0 GB is available.\nmax_tokens 1200 fits: lower max_tokens to 1200 or less, shorten the prompt, or free memory (quit other apps or unload another model).", plain);
    var tight = bill;
    tight.reclaimable = 200 << 20;
    tight.smaller_pack = true;
    const cached = try memoryRefusalMessage(a, 5000, 4096, 0, tight, true);
    defer a.free(cached);
    try std.testing.expectEqualStrings("Not enough GPU memory for this request: with a 5000-token prompt and max_tokens 4096 it needs 13.4 GB, and 13.2 GB is available, counting the 0.1 GB the prefix cache can give back.\nThe prompt alone does not fit: shorten it, free memory (quit other apps or unload another model), or use a smaller pack of this model.", cached);
    const fits = try memoryContextRefusalMessage(a, .{ .requested = 160_000, .maximum = 64_000, .needed = 9000 << 20, .available = 7000 << 20, .kv_bits = 4, .chunk = 1024, .asked_max_tokens = 96_000, .fitting_max_tokens = 2000, .smaller_pack = true });
    defer a.free(fits);
    try std.testing.expectEqualStrings("Context 160000 does not fit in GPU memory: the request needs 8.8 GB and 6.8 GB is available. max_tokens 2000 fits (asked 96000); maximum context: 64000 tokens.\nTo serve it:\n- Lower max_tokens to 2000 or less.\n- Shorten the prompt.\n- Quit other apps or unload another model on the Models page, then retry.\n- Use a smaller pack of this model.", fits);
    const alone = try memoryContextRefusalMessage(a, .{ .requested = 160_000, .maximum = 64_000, .needed = 9000 << 20, .available = 7000 << 20, .kv_bits = 4, .chunk = 1024 });
    defer a.free(alone);
    try std.testing.expectEqualStrings("Context 160000 does not fit in GPU memory: the request needs 8.8 GB and 6.8 GB is available, and the prompt alone does not fit. Maximum context: 64000 tokens.\nTo serve it:\n- Shorten the prompt so that it and its reply fit in 64000 tokens.\n- Quit other apps or unload another model on the Models page, then retry.", alone);
}


test "a memory refusal names a max_tokens and a maximum context its own request admits, on every served pack's bill" {
    try test_note.needArchs(&.{ "qwen4", "mimo2", "glm5", "dsv41" });
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    launch_state.server_config.max_context_size = 100_000;
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var named: usize = 0;
    for (fx.all()) |cfg| {
        var c = cfg.*;
        c.expert_layout = .exl3_k4;
        const seq: u64 = 64;
        const asked: u32 = 90_000;
        const needed = bills_mlx.prefillNeededAtChunk(&c, seq, asked, 8, 1024, .{});
        const alone = bills_mlx.prefillNeededAtChunk(&c, seq, 1, 8, 1024, .{});
        const available = alone + (needed - alone) / 2;
        const r = requestContextRefusal(&c, seq, asked, trunk.KVQuantConfig.affine(8), .{ .needed = needed, .available = available, .chunk = 1024 }, .{}) orelse return error.TestExpectedRefusalFigures;
        errdefer std.debug.print("{s}: max_tokens {d} and maximum context {d} named against {d} MB\n", .{ c.model_type, r.fitting_max_tokens, r.maximum, available >> 20 });
        try std.testing.expect(r.fitting_max_tokens > 0 and r.fitting_max_tokens < asked);
        try std.testing.expect(bills_mlx.prefillNeededAtChunk(&c, seq, r.fitting_max_tokens, 8, 1024, .{}) <= available);
        try std.testing.expect(bills_mlx.prefillNeededAtChunk(&c, seq, @intCast(r.maximum - seq), 8, 1024, .{}) <= available);
        named += 1;
    }
    try std.testing.expectEqual(fx.all().len, named);
}


test "bill pin: requestContextRefusal" {
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    launch_state.server_config.max_context_size = 100_000;
    try fixtures.pinConfigsRagged("requestContextRefusal", &.{
        1,           94096,       100000,      32212254720, 22548578304, 8,    1024,  1,
        94096,       100000,      32212254720, 22548578304, 8,           1024, 1,     94096,
        100000,      32212254720, 22548578304, 8,           1024,        1,    94096, 100000,
        32212254720, 22548578304, 8,           1024,
    }, .{ 7, 7, 7, 7 }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            var exl3 = c.*;
            exl3.expert_layout = .exl3_k4;
            const bill = AdmissionBill{ .needed = 30 * fixtures.pin_gib, .available = 20 * fixtures.pin_gib, .reclaimable = fixtures.pin_gib, .chunk = 1024 };
            const r = requestContextRefusal(&exl3, 90_000, 4096, trunk.KVQuantConfig.affine(8), bill, .{});
            g.add(r != null);
            if (r) |x| {
                g.add(x.requested);
                g.add(x.maximum);
                g.add(x.needed);
                g.add(x.available);
                g.add(x.kv_bits);
                g.add(x.chunk);
            }
        }
    }.run);
}


test "bill pin: the SSD ask and tier" {
    try fixtures.pinConfigs("diskAsk", &.{
        21474836480, 0, 0,           1, 21474836480, 0, 21474836480, 0,
        0,           1, 21474836480, 0, 21474836480, 0, 0,           1,
        21474836480, 0, 21474836480, 0, 0,           1, 21474836480, 0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            const ask = bills_policy.diskAsk();
            g.add(ask.bytes);
            g.add(ask.explicit());
            g.add(ask.source == .model_settings);
            g.add(bills_policy.diskTierOn(c));
            g.add(bills_policy.diskBytesFor(c));
            g.add(bills_policy.resolvedPrefixCacheMem());
        }
    }.run);
}


test "a warm restore whose buffers hold the prompt but not the reservation bills one window of old rows" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    // seq <= C < R: the prefill grows each KV layer to R before it writes, one eval at a time
    // (`KVCache.growToReservation`), so only one window's C-row buffers are alive beside the new.
    const t = std.testing;
    const saved_disk = launch_state.prefix_cache_disk_bytes;
    defer launch_state.prefix_cache_disk_bytes = saved_disk;
    launch_state.prefix_cache_disk_bytes = 0;
    var q4 = fixtures.qwen4RequestTestConfig();
    q4.pinned_context = 1 << 20;
    const mimo = fixtures.mimoV2FlashBillConfig();
    const kv_bits: u64 = 8;
    const seq: u64 = 130_000;
    const matched: u64 = 125_000;
    const capacity: u64 = 131_072;
    const chunk: u64 = 2048;
    for ([_]*const model_mod.ModelConfig{ &q4, &mimo }) |cfg| {
        const kv = bills_policy.kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits);
        const reserved = bills_mlx.cacheCapacityTokens(cfg, seq, 32_000, chunk, bills_mlx.getEffectiveContextLength(cfg), 0, kv_bits);
        try t.expect(seq <= capacity and capacity < reserved);
        const window = capacity * kv / cfg.kvPerTokenLayerCount() * bills_mlx.attnLayersPerEvalWindow(cfg, trunk.Trunk.MOE_EVAL_EVERY_N_LAYERS);
        try t.expect(window > 0 and window < capacity * kv);
        for ([_]bool{ true, false }) |donate| {
            const warm = bills_mlx.WarmPrefix{ .matched_tokens = matched, .capacity_tokens = capacity, .will_donate = donate };
            const terms = prefillRequestTerms(cfg, seq, 32_000, kv_bits, chunk, warm);
            const kv_bill = seq * kv + terms.reserved_kv_bytes + terms.grow_coexist_bytes - terms.shared_resident_bytes;
            // A donated grow frees each old buffer after its window; a share's stay with the entry.
            const peak = if (donate) reserved * kv - capacity * kv + window else reserved * kv;
            try t.expect(kv_bill >= peak);
            try t.expectEqual(if (donate) window else 0, terms.grow_coexist_bytes);
        }
        // Nothing grows for a restore that already holds the reservation.
        const roomy = prefillRequestTerms(cfg, seq, 32_000, kv_bits, chunk, .{ .matched_tokens = matched, .capacity_tokens = reserved, .will_donate = true });
        try t.expectEqual(@as(u64, 0), roomy.grow_coexist_bytes);
    }
}


test "bill pin: the manual context and the KV scheme" {
    const saved = launch_state.server_config.max_context_size;
    defer launch_state.server_config.max_context_size = saved;
    try fixtures.pinConfigs("manualContext", &.{
        0,  8,      8, 1,      262144, 0, 8,      8,
        1,  262144, 0, 8,      8,      1, 262144, 0,
        16, 0,      0, 262144,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            g.add(bills_policy.manualContext(c));
            g.add(bills_policy.defaultKvBits(c));
            const kv = bills_policy.kvCacheFor(c);
            g.add(kv.config.bits);
            g.add(kv.config.scheme);
            g.add(bills_mlx.getEffectiveContextLength(c));
        }
    }.run);
}


test "the Sushi resident bill leaves out the coarse rerank copy of a trellis head" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    var config = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    config.vocab_size = 128;
    config.hidden_size = 64;
    const affine: model_mod.ResidentSplit = .{ .trunk = 1000, .mtp = 100 };
    const trellis: model_mod.ResidentSplit = .{ .trunk = 1000, .mtp = 100, .stq_head = true };
    const coarse = mtp_mod.rerankCoarseBytes(128, 64, 3);
    try testing.expect(coarse > 0);
    try testing.expectEqual(coarse, bills_policy.rerankCoarseBill(affine, &config, true, 3));
    try testing.expectEqual(@as(u64, 0), bills_policy.rerankCoarseBill(trellis, &config, true, 3));
    try testing.expectEqual(@as(u64, 0), bills_policy.rerankCoarseBill(affine, &config, false, 3));
}


test "on a Cooler load the coarse rerank head is billed as the pool holds it, each buffer at its size class" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    // The Qwen STQ 2.75 cut's head: its 227 MiB of packed rows take a 232 MiB class.
    var config = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    config.vocab_size = 248320;
    config.hidden_size = 2560;
    const affine: model_mod.ResidentSplit = .{ .trunk = 1000, .mtp = 100 };
    const rows: u64 = 248320;
    const packed_bytes = rows * 2560 * 3 / 8;
    const side = rows * (2560 / 64) * 2;
    @import("cooler_side.zig").forTest(&config, true);
    const pool_class = @import("tensor/pool_class.zig");
    const held = pool_class.poolBytes(packed_bytes) + 2 * pool_class.poolBytes(side);
    try testing.expect(held > mtp_mod.rerankCoarseBytes(248320, 2560, 3));
    try testing.expectEqual(held, bills_policy.rerankCoarseBill(affine, &config, true, 3));
    // On MLX it is the bytes MLX allocates.
    @import("cooler_side.zig").forTest(&config, false);
    try testing.expectEqual(mtp_mod.rerankCoarseBytes(248320, 2560, 3), bills_policy.rerankCoarseBill(affine, &config, true, 3));
}


test "a streamed load bills its trunk, expert cache, fill union and bounce buffers, and its warm's narrowest chunk" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const gib: u64 = 1 << 30;
    const cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true, .expert_cache_bytes = 12 * gib, .expert_fill_peak_bytes = 2 * gib, .expert_bounce_bytes = gib / 2 };
    const warm = bills_mlx.warmFloorChunkBytes(&cfg);
    try testing.expect(warm > 0);
    try testing.expectEqual(warm, bills_mlx.warmNeedBytes(&cfg));
    try testing.expectEqual(6 * gib + 12 * gib + 2 * gib + gib / 2 + warm, bills_mlx.loadRequirementBytes(&cfg, 6 * gib, true, 0));
    try testing.expectEqual(bills_mlx.loadRequirementBytes(&cfg, 6 * gib, true, 0), bills_policy.streamedLoadRequirementBytes(6 * gib, 12 * gib, 2 * gib, gib / 2, bills_mlx.warmNeedBytes(&cfg)));
}


test "the exact load bill admits a MiMo load the flat 7 GiB headroom refused" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("glm5")) return error.SkipZigTest;
    if (!fixtures.archBuilt("mimo2")) return error.SkipZigTest;
    const gib: u64 = 1 << 30;
    var f = try fixtures.LoadBillFixtures.init();
    defer f.deinit();
    const weights = 90 * gib;
    const available = 92 * gib;
    // The retired headroom demanded weights + min(weights / 8, 6 GiB) + 1 GiB.
    try testing.expect(bills_machine.memInsufficientForLoad(weights, available, weights + 7 * gib));
    const exact = bills_mlx.loadRequirementBytes(&f.mimo, weights, true, 0);
    try testing.expect(!bills_machine.memInsufficientForLoad(weights, available, exact));
    try testing.expect(!bills_machine.memInsufficientForLoad(weights, exact, exact));
    try testing.expect(bills_machine.memInsufficientForLoad(weights, exact - 1, exact));
    // Unknown figures (a failed memory query, an unmeasurable size) never block a load; a bound read as exhausted does.
    try testing.expect(!bills_machine.memInsufficientForLoad(0, available, exact));
    try testing.expect(!bills_machine.memInsufficientForLoad(weights, null, exact));
    try testing.expect(bills_machine.memInsufficientForLoad(weights, 0, exact));
}


test "bill pin: billedFillPeakBytes and loadStagingBytes" {
    try fixtures.pinLoadConfigs("fillPeak", &.{ 0, 3221225472, 3221225472, 3221225472, 3221225472, 3221225472, 0, 6442450944 }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            g.add(bills_policy.billedFillPeakBytes(c, 3 << 30));
            g.add(bills_policy.loadStagingBytes(c, 3 << 30, 2 << 30));
        }
    }.run);
}


test "bill pin: loadWarmupBytes" {
    try fixtures.pinLoadConfigs("loadWarmupBytes", &.{ 134217728, 1342177280, 268435456, 268435456, 562545152, 562545152, 134217728, 1342177280 }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            g.add(bills_policy.loadWarmupBytes(c, false));
            g.add(bills_policy.loadWarmupBytes(c, true));
        }
    }.run);
}


test "bill pin: loadRequirementBytes" {
    try fixtures.pinLoadConfigs("loadRequirementBytes", &.{
        64558727168, 85899345920, 65766686720, 85899345920, 77394064896, 77394064896, 77394064896, 77394064896,
        64692944896, 85899345920, 64692944896, 85899345920, 77825018464, 77825018464, 77825018464, 77825018464,
        64987054592, 85899345920, 64987054592, 85899345920, 78192610496, 78192610496, 78192610496, 78192610496,
        67156112384, 67156112384, 67156112384, 67156112384, 80041014272, 80041014272, 80041014272, 80041014272,
    }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            var streamed = c.*;
            streamed.expert_streaming = true;
            streamed.expert_cache_bytes = 10 << 30;
            streamed.expert_bounce_bytes = 1 << 30;
            streamed.expert_workspace_bytes = 1 << 30;
            for ([_]*const model_mod.ModelConfig{ c, &streamed }) |cfg| for ([_]bool{ false, true }) |mtp| for ([_]u64{ 0, 20 << 30 }) |context|
                g.add(bills_mlx.loadRequirementBytes(cfg, 60 << 30, mtp, context));
        }
    }.run);
}


test "bill pin: streamedLoadRequirementBytes and expertStreamingGateBytes" {
    var got = fixtures.PinGot{};
    got.add(bills_policy.streamedLoadRequirementBytes(5 << 30, 10 << 30, 2 << 30, 1 << 30, 1 << 30));
    got.add(bills_policy.expertStreamingGateBytes(5 << 30, 10 << 30, 2 << 30, 1 << 30));
    got.add(bills_policy.expertStreamingGateBytes(std.math.maxInt(u64), 1, 1, 1));
    try fixtures.pinEq("streamedLoadRequirementBytes", &.{ 20401094656, 19327352832, 18446744073709551615 }, got.slice());
}


test "bill pin: rerankCoarseBill and the coarse head bytes" {
    try fixtures.pinLoadConfigs("rerankCoarseBill", &.{
        0,         0,         0, 0, 0, 0, 278118400, 0,
        0,         0,         0, 0, 0, 0, 0,         273416192,
        0,         0,         0, 0, 0, 0, 0,         0,
        277544960, 0,         0, 0, 0, 0, 0,         0,
        0,         440509440, 0, 0,
    }, struct {
        fn run(c: *const model_mod.ModelConfig, g: *fixtures.PinGot) void {
            const affine: model_mod.ResidentSplit = .{ .trunk = 1000, .mtp = 100 };
            const trellis: model_mod.ResidentSplit = .{ .trunk = 1000, .mtp = 100, .stq_head = true };
            for ([_]bool{ false, true }) |mtp| for ([_]u32{ 0, 3 }) |bits| {
                g.add(bills_policy.rerankCoarseBill(affine, c, mtp, bits));
                g.add(bills_policy.rerankCoarseBill(trellis, c, mtp, bits));
            };
            g.add(bills_policy.coarseHeadBytes(c));
        }
    }.run);
}


test "bill pin: the registry gate estimates" {
    var got = fixtures.PinGot{};
    got.add(bills_policy.gateEstimateBytes(null, 48, 2560));
    got.add(bills_policy.gateEstimateBytes(64 << 30, 48, 2560));
    got.add(bills_policy.residentWeightBytes(null, null, 64 << 30, 48, 2560));
    got.add(bills_policy.residentWeightBytes(97 << 30, 64 << 30, 64 << 30, 48, 2560));
    got.add(bills_policy.residentWeightBytes(null, null, 0, 48, 2560));
    try fixtures.pinEq("gateEstimateBytes", &.{ 2162688, 75591424409, 68719476736, 104152956928, 1966080 }, got.slice());
}


test "bill pin: the preflight's available figures" {
    var got = fixtures.PinGot{};
    const gib: u64 = 1 << 30;
    got.add(bills_machine.effectiveAvailableBytes(98 * gib, 0, 36 * gib));
    got.add(bills_machine.effectiveAvailableBytes(4 * gib, 6 * gib, 0));
    got.add(bills_machine.effectiveSushiAvailableBytes(88 * gib, 0, 94 * gib, 40 * gib, null));
    got.add(bills_machine.effectiveSushiAvailableBytes(25 * gib, 0, 29 * gib, 0, 28 * gib));
    got.add(bills_machine.memInsufficientForLoad(70 * gib, 36 * gib, 71 * gib));
    got.add(bills_machine.memInsufficientForLoad(0, 36 * gib, 71 * gib));
    try fixtures.pinEq("effectiveAvailableBytes", &.{ 38654705664, 6442450944, 57982058496, 26843545600, 1, 0 }, got.slice());
}


test "bill pin: fp8ExpertScratchBytes" {
    var got = fixtures.PinGot{};
    const geometry = expert_plan.Geometry{ .layers = 4, .first_moe_layer = 1, .experts = 16, .hidden = 128, .intermediate = 64 };
    got.add(bills_policy.fp8ExpertScratchBytes(.fp8_individual, geometry));
    got.add(bills_policy.fp8ExpertScratchBytes(.mxfp4_individual, geometry));
    try fixtures.pinEq("fp8ExpertScratchBytes", &.{ 1179648, 0 }, got.slice());
}


test "a long cold prompt admitted at the edge runs its first chunk at a width whose bill fits the memory admission read, on every arch's geometry" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const bits: u64 = 8;
    inline for (.{ "qwen4", "mimo2", "glm5" }) |arch| if (fixtures.archBuilt(arch)) {
        const json: []const u8 = if (comptime std.mem.eql(u8, arch, "qwen4"))
            @embedFile("fixtures/model-configs/qwen4_exp.json")
        else if (comptime std.mem.eql(u8, arch, "glm5"))
            @embedFile("fixtures/glm5_config.json")
        else
            arch_config.fixtureConfig("mimo2") orelse return error.SkipZigTest;
        var config = try model_mod.parseConfigFromJson(t.allocator, json);
        defer config.deinit(t.allocator);
        config.pinned_context = 1_048_576;
        const reserves = config.reservesKvCapacity();
        for ([_]u64{ 65_536, 200_000 }) |seq| for ([_]bool{ false, true }) |mtp| {
            const warm: bills_mlx.WarmPrefix = .{ .mtp_on = mtp };
            const max_tokens: u32 = 32_768;
            // The least memory admission takes this prompt at, at the widest rung it picks with room.
            const least: u64 = blk: {
                const w = bills_mlx.chooseRequestPrefillChunk(&config, seq, max_tokens, bits, std.math.maxInt(u64) / 4, 0, warm);
                break :blk bills_mlx.prefillNeededAtChunk(&config, seq, max_tokens, bits, w, warm);
            };
            const cap: u32 = @intCast(@min(prefill_plan.effectivePrefillChunk(config.prefillScoreHeadDim(), config.num_attention_heads, seq, config.has_sliding_window, config.isMoe(), config.longCtxGated(), 0, bills_ledger.chunkBoundsOf(&config).max, bills_ledger.chunkBoundsOf(&config).max_given), bills_ledger.chunkBoundsOf(&config).max));
            var avail = least;
            while (avail < least + 4096 * MiB) : (avail += 64 * MiB) {
                const billed = bills_mlx.chooseRequestPrefillChunk(&config, seq, max_tokens, bits, avail, 0, warm);
                if (bills_mlx.prefillNeededAtChunk(&config, seq, max_tokens, bits, billed, warm) > avail) continue;
                // As the chunk loop picks it: a reserving cache starts at the billed width; one that grows row by row
                // starts wide and takes the hook's word on it at a cold start.
                var st: mtp_plan.AdaptiveWidthState = .{ .width_min = billed, .width_max = billed };
                const start: u32 = @intCast(prefill_plan.firstChunkWidth(&config, billed, cap, true));
                if (reserves) try t.expectEqual(billed, start) else try t.expectEqual(@max(billed, cap), start);
                var width = start;
                if (!reserves) {
                    const hooked = bills_mlx.adaptivePrefillWidth(&config, bits, 0, bills_mlx.liveHeadroomFrom(&config, avail, 0, 0, 0), start, cap, &st);
                    if (hooked != 0) width = hooked;
                }
                // A cache that reserves grows its whole reservation inside the first chunk, which holds the request's
                // stored terms beside its own transient; one that grows row by row holds the rows the hook priced.
                const peak = if (reserves)
                    bills_mlx.prefillNeededAtChunk(&config, seq, max_tokens, bits, width, warm) - bills_mlx.prefillTransientReserveAtKv(&config, bits, width, seq) + bills_mlx.prefillTransientReserveAtKv(&config, bits, width, width)
                else
                    bills_mlx.prefillChunkCost(&config, bits, width, 0, .{});
                if (peak > avail) {
                    std.debug.print("{s}: {d} tokens, MTP {}, admitted with {d} MB at width {d}: the first chunk runs {d} rows and holds about {d} MB\n", .{ arch, seq, mtp, avail / MiB, billed, width, peak / MiB });
                    return error.TestUnexpectedResult;
                }
            }
        };
    };
}


test "a refused request's message never shows its need equal to what is available" {
    const mb: u64 = 1 << 20;
    for ([_]u32{ 0, 2048 }) |fitting| {
        const msg = try memoryContextRefusalMessage(testing.allocator, .{ .requested = 70000, .maximum = 65536, .needed = 5000 * mb + 1, .available = 5000 * mb + mb - 1, .kv_bits = 8, .chunk = 2048, .asked_max_tokens = 4096, .fitting_max_tokens = fitting });
        defer testing.allocator.free(msg);
        errdefer std.debug.print("{s}\n", .{msg});
        try testing.expect(std.mem.indexOf(u8, msg, "needs 4.9 GB and 4.8 GB is available") != null);
    }
}


test "a request a non-Sushi bill refuses shows its need above what is available and names the max_tokens that fits" {
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    const bill = AdmissionBill{ .needed = 635 * mib + 600 * 1024, .available = 635 * mib + 100 * 1024, .chunk = 512 };
    const text = try memoryRefusalMessage(a, 98, 100, 40, bill, false);
    defer a.free(text);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "needs 636 MB, and 635 MB is available") != null);
    try testing.expect(std.mem.indexOf(u8, text, "max_tokens 40 fits") != null);
}


test "a context refusal whose prompt alone does not fit names no zero maximum, and says what can help" {
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    const text = try memoryContextRefusalMessage(a, .{ .requested = 14, .maximum = 0, .needed = 276 * mib + 1, .available = 274 * mib + mib / 2, .kv_bits = 8, .chunk = 512 });
    defer a.free(text);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "Maximum context: 0") == null);
    try testing.expect(std.mem.indexOf(u8, text, "the request needs 277 MB and 274 MB is available, and the prompt alone does not fit.") != null);
    try testing.expect(std.mem.indexOf(u8, text, "\n- Quit other apps or unload another model on the Models page, then retry.") != null);
}


test "a request refusal offers a smaller pack only when the load found one, and one built without that fact offers none" {
    try test_note.needArchs(&.{"qwen4"});
    const a = testing.allocator;
    const mib: u64 = 1 << 20;
    // Built without the fact: the default names none.
    const context = try memoryContextRefusalMessage(a, .{ .requested = 14, .maximum = 0, .needed = 276 * mib, .available = 274 * mib, .kv_bits = 8, .chunk = 512 });
    defer a.free(context);
    const plain = try memoryRefusalMessage(a, 98, 100, 0, .{ .needed = 636 * mib, .available = 635 * mib, .chunk = 512 }, false);
    defer a.free(plain);
    for ([_][]const u8{ context, plain }) |text| {
        errdefer std.debug.print("{s}\n", .{text});
        try testing.expect(std.mem.indexOf(u8, text, "smaller") == null);
    }
    // The load's stamp reaches both texts through the bill and the context refusal built from its config.
    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var c = fx.all()[0].*;
    c.expert_layout = .exl3_k4;
    for ([_]bool{ false, true }) |smaller| {
        c.smaller_pack = smaller;
        const bill = creditedAdmissionBill(&c, 636 * mib, 635 * mib, 0, 0, 1024);
        try testing.expectEqual(smaller, bill.smaller_pack);
        const r = requestContextRefusal(&c, 64, 90_000, trunk.KVQuantConfig.affine(8), bill, .{}) orelse return error.TestExpectedRefusalFigures;
        const named = try memoryContextRefusalMessage(a, r);
        defer a.free(named);
        const fixed = try memoryRefusalMessage(a, 98, 100, 0, bill, false);
        defer a.free(fixed);
        for ([_][]const u8{ named, fixed }) |text| {
            errdefer std.debug.print("{s}\n", .{text});
            try testing.expectEqual(smaller, std.mem.indexOf(u8, text, "smaller pack of this model") != null);
        }
    }
}


test "a request whose prompt does not fill the context holds no more cache than one that fills it" {
    const t = std.testing;
    var cfg = fixtures.qwen4ExpOomConfig();
    var over: usize = 0;
    // The advertised context is sized with the prompt filling it (`maxSushiContextUpTo`): a shorter prompt and the
    // reply the context leaves it must be billed under that, at every speculative depth.
    for ([_]u32{ 4100, 9000, 70_000 }) |ctx| for ([_]u64{ 0, mtp_mod.MAX_DEPTH }) |past| for ([_]?u64{ 8, null }) |bits| {
        cfg.pinned_context = ctx;
        const full = bills_mlx.cacheCapacityTokens(&cfg, ctx, 0, 2048, ctx, past, bits);
        var seq: u64 = 1;
        while (seq < ctx) : (seq += 97) {
            if (bills_mlx.cacheCapacityTokens(&cfg, seq, ctx - seq, 2048, ctx, past, bits) > full) over += 1;
        }
    };
    try t.expectEqual(@as(usize, 0), over);
}


test "no flag: every arch family's chunk bounds are the ones it ran with before (max = its ladder top, min = 512)" {
    if (!fixtures.archBuilt("qwen4") or !fixtures.archBuilt("mimo2") or !fixtures.archBuilt("glm5") or !fixtures.archBuilt("dsv41") or !fixtures.archBuilt("hy4flash")) return error.SkipZigTest;
    const t = std.testing;
    const saved = settings_resolve.launch;
    defer settings_resolve.launch = saved;
    settings_resolve.launch = .{};
    const cases = [_]struct { config: model_mod.ModelConfig, max: u32 }{
        .{ .config = fixtures.qwen4RequestTestConfig(), .max = 4096 },
        .{ .config = fixtures.mimoV2FlashBillConfig(), .max = 2048 },
        .{ .config = try fixtures.glmAssistantFixture(), .max = 2048 },
        .{ .config = model_mod.ModelConfig{ .model_type = "deepseek_v41" }, .max = 8192 },
        .{ .config = model_mod.ModelConfig{ .model_type = "hy_v4_flash" }, .max = 4096 },
    };
    for (cases) |c| {
        const b = bills_ledger.chunkBoundsOf(&c.config);
        try t.expectEqual(c.max, b.max);
        try t.expectEqual(@as(u32, 512), b.min);
        try t.expect(!b.max_given and !b.min_given);
        // The model's own start width is the ladder top, so a request takes the width it always did.
        try t.expectEqual(c.max, bills_mlx.ladderTop(&c.config));
        try t.expectEqual(@as(u32, c.max), c.config.prefillStartWidth());
    }
}


test "prefill chunk bounds: every served model takes both flags and both keys, and refuses any other value by name" {
    const saved = settings_resolve.launch;
    defer settings_resolve.launch = saved;
    var buf: [256]u8 = undefined;
    const served = [_][]const u8{ "qwen4_exp", "mimo_v2", "glm5_next", "deepseek_v41", "hy_v4_flash" };
    var seen: usize = 0;
    for (served) |model_type| {
        if (arch_registry.ofModelType(model_type) == null) continue;
        seen += 1;
        var config = model_mod.ModelConfig{ .model_type = model_type };
        // No flag, no key: the model's own default max and the 512 floor.
        settings_resolve.launch = .{};
        const quiet = bills_ledger.chunkBoundsOf(&config);
        try testing.expectEqual(settings_resolve.defaultChunkMax(&config), quiet.max);
        try testing.expectEqual(@as(u32, 512), quiet.min);
        try testing.expect(!quiet.max_given and !quiet.min_given);
        // The flag names both, widest and narrowest.
        settings_resolve.launch = .{ .prefill_chunk_max = 4096, .prefill_chunk_min = 1024 };
        const flagged = bills_ledger.chunkBoundsOf(&config);
        try testing.expectEqual(@as(u32, 4096), flagged.max);
        try testing.expectEqual(@as(u32, 1024), flagged.min);
        try testing.expect(flagged.max_given and flagged.min_given);
        // The model's own keys as well, the flag outranking them.
        settings_resolve.launch = .{};
        config.overrides.prefill_chunk_max = 2048;
        config.overrides.prefill_chunk_min = 512;
        try testing.expectEqual(@as(u32, 2048), bills_ledger.chunkBoundsOf(&config).max);
        try testing.expect(bills_ledger.chunkBoundsOf(&config).max_given);
        // A value that is not a rung, from either source, is refused by name.
        settings_resolve.launch = .{ .prefill_chunk_max = 3000 };
        try testing.expectEqualStrings("--prefill-chunk-max 3000 is not a prefill chunk this model runs: " ++ settings_resolve.static_chunk_rungs_text, try refusedPick(bills_ledger.prefillChunkBounds(&buf, &config)));
        settings_resolve.launch = .{};
        config.overrides.prefill_chunk_min = 1000;
        try testing.expectEqualStrings("model-settings.json prefill_chunk_min 1000 is not a prefill chunk this model runs: " ++ settings_resolve.static_chunk_rungs_text, try refusedPick(bills_ledger.prefillChunkBounds(&buf, &config)));
        // A min above the max is refused by name.
        config.overrides.prefill_chunk_min = 4096;
        config.overrides.prefill_chunk_max = 1024;
        try testing.expectEqualStrings("model-settings.json prefill_chunk_min 4096 is above model-settings.json prefill_chunk_max 1024", try refusedPick(bills_ledger.prefillChunkBounds(&buf, &config)));
    }
    try testing.expect(seen > 0);
}


test "prefill chunk bounds: a named min above the arch's widest width is refused by name" {
    const t = std.testing;
    const saved = settings_resolve.launch;
    defer settings_resolve.launch = saved;
    var buf: [256]u8 = undefined;
    var cfg = fixtures.mimoV2BillConfig();
    // A flag-only min raises the resolver's max to 8192, but the arch holds the width at 4096.
    settings_resolve.launch = .{ .prefill_chunk_min = 8192 };
    try t.expectEqualStrings("--prefill-chunk-min 8192 is above the 4096 rows this model's prefill width can reach; lower --prefill-chunk-min", try refusedPick(bills_ledger.prefillChunkBounds(&buf, &cfg)));
    // The same min from the model key names its source.
    settings_resolve.launch = .{};
    cfg.overrides.prefill_chunk_min = 8192;
    try t.expectEqualStrings("model-settings.json prefill_chunk_min 8192 is above the 4096 rows this model's prefill width can reach; lower model-settings.json prefill_chunk_min", try refusedPick(bills_ledger.prefillChunkBounds(&buf, &cfg)));
    // A min at the ceiling still runs.
    cfg.overrides.prefill_chunk_min = 4096;
    try t.expectEqual(@as(u32, 4096), bills_ledger.chunkBoundsOf(&cfg).min);
}


test "prefill chunk bounds: a settings save that leaves a min above the arch's widest width is refused by name, as the load would" {
    const t = std.testing;
    var cfg = fixtures.mimoV2BillConfig();
    const fit = @import("arch/flags.zig").settingsFit(&cfg);
    var buf: [256]u8 = undefined;
    const min = struct {
        fn edit(v: ?std.json.Value) [1]model_settings.Edit {
            return .{.{ .key = "prefill_chunk_min", .value = v }};
        }
    };
    const refused = model_settings.refuseEdits(fit, null, &min.edit(.{ .integer = 8192 }), &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("prefill_chunk_min", refused.key);
    try t.expectEqualStrings("prefill_chunk_min 8192 is above the 4096 rows this model's prefill width can reach; lower prefill_chunk_min", refused.why);
    try t.expect(model_settings.refuseEdits(fit, null, &min.edit(.{ .string = "8192" }), &buf) != null);
    try t.expect(model_settings.refuseEdits(fit, null, &min.edit(.{ .integer = 4096 }), &buf) == null);
    try t.expectEqual(@as(u32, 4096), model_settings.limit("prefill_chunk_min", fit).max);
    // A save that only removes the max still leaves the saved 8192 min the load refuses.
    var existing: std.json.ObjectMap = .empty;
    defer existing.deinit(t.allocator);
    try existing.put(t.allocator, "prefill_chunk_min", .{ .integer = 8192 });
    try existing.put(t.allocator, "prefill_chunk_max", .{ .integer = 8192 });
    try t.expect(model_settings.refuseEdits(fit, existing, &.{.{ .key = "prefill_chunk_max", .value = null }}, &buf) != null);
}


test "a reload that lowers max_kv_tokens holds the frozen auto context under the cap" {
    const model_load = @import("model_load.zig");
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262_144 };
    cfg.pinned_context = 200_000;
    model_load.applyModelSettings(&cfg, .{ .max_kv_tokens = 4096 });
    try testing.expectEqual(@as(u32, 4096), cfg.contextCap());
    try testing.expectEqual(@as(u32, 4096), bills_mlx.getEffectiveContextLength(&cfg));
    // Raising the cap again never grows the frozen context.
    model_load.applyModelSettings(&cfg, .{ .max_kv_tokens = 100_000 });
    try testing.expectEqual(@as(u32, 4096), bills_mlx.getEffectiveContextLength(&cfg));
}


test "bill hot-path dedup, regrow early-out, and shared hold/terms match the naive per-layer reference" {
    const t = std.testing;
    const Naive = struct {
        fn capacity(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, chunk: u64, ctx: u64, past_end: u64, paged_bits: ?u64) u64 {
            const KV = trunk.KVCache;
            const hold = bills_mlx.requestHold(config, seq, max_tokens, chunk, ctx, past_end);
            const ratio: u64 = @max(config.indexer_compress_ratio, 1);
            const kv_bits = paged_bits orelse return KV.heldRows(0, (hold.end +| ratio - 1) / ratio, hold.per(ratio), &.{}) *| ratio;
            if (cooler_side.onEngine(config)) return KV.heldRows(0, hold.end, hold, &.{});
            var most: u64 = KV.heldRows(0, hold.end, hold, &.{});
            var li: u32 = 0;
            while (li < config.num_hidden_layers) : (li += 1) {
                if (!config.isGlobalLayer(li)) continue;
                most = @max(most, KV.heldRows(0, hold.end, hold, &bills_mlx.layerBufferRowBytes(config, li, kv_bits)));
            }
            return most;
        }

        fn regrow(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_mlx.WarmPrefix) u64 {
            if (!config.reservesKvCapacity()) return 0;
            const hold = bills_mlx.requestHold(config, seq, max_tokens, chunk, bills_mlx.getEffectiveContextLength(config), bills_mlx.speculativeRowsPastEnd(config, warm));
            const start = if (warm.matched_tokens > 0) warm.capacity_tokens else 0;
            var head_row: u64 = if (bills_mlx.headBilled(config, warm)) bills_policy.mtpHeadKvBytesPerToken(config) else 0;
            const head_bits = bills_policy.archHook("headKvBits", u64, config, .{}) orelse bills_policy.defaultKvBits(config);
            const on_engine = cooler_side.onEngine(config);
            var most: u64 = bills_mlx.ringCompactionBytes(config, kv_bits);
            var li: u32 = 0;
            while (li < config.num_hidden_layers) : (li += 1) {
                if (!config.isKvPerTokenLayer(li)) continue;
                const parts = bills_mlx.layerBufferRowBytes(config, li, kv_bits);
                if (head_row > 0) {
                    const head_parts = bills_mlx.layerBufferRowBytes(config, li, head_bits);
                    most = @max(most, bills_mlx.lastRegrowBytes(config, start, seq, hold, if (on_engine) &.{} else &head_parts, head_row));
                    head_row = 0;
                }
                most = @max(most, bills_mlx.lastRegrowBytes(config, start, seq, hold, if (on_engine) &.{} else &parts, std.mem.max(u64, &parts)));
            }
            return most;
        }

        fn trim(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_mlx.WarmPrefix) u64 {
            if (!config.reservesKvCapacity() or !cooler_side.onEngine(config)) return 0;
            const hold = bills_mlx.requestHold(config, seq, max_tokens, chunk, bills_mlx.getEffectiveContextLength(config), bills_mlx.speculativeRowsPastEnd(config, warm));
            const rows = trunk.KVCache.heldRows(0, hold.end, hold, &.{}) -| 1;
            const head_bits = bills_policy.archHook("headKvBits", u64, config, .{}) orelse bills_policy.defaultKvBits(config);
            const head_init = bills_mlx.headBilled(config, warm);
            var head = head_init;
            var widest: u64 = 0;
            var li: u32 = 0;
            while (li < config.num_hidden_layers) : (li += 1) {
                if (!config.isKvPerTokenLayer(li)) continue;
                widest = @max(widest, std.mem.max(u64, &bills_mlx.layerBufferRowBytes(config, li, kv_bits)));
                if (head) {
                    widest = @max(widest, std.mem.max(u64, &bills_mlx.layerBufferRowBytes(config, li, head_bits)));
                    head = false;
                }
            }
            const qsa_head = head_init and bills_policy.mtpHeadQsaRingBytes(config) > 0;
            return @max(bills_mlx.pooledCacheBytes(config, rows *| widest), bills_mlx.commitQsaCopyBytesFor(config, hold.end, qsa_head));
        }

        fn storage(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_mlx.WarmPrefix) bills_mlx.CacheStorage {
            const ctx = bills_mlx.getEffectiveContextLength(config);
            const past = bills_mlx.speculativeRowsPastEnd(config, warm);
            const rows = @max(capacity(config, seq, max_tokens, chunk, ctx, past, kv_bits), seq);
            const state_rows = @max(capacity(config, seq, max_tokens, chunk, ctx, past, null), seq);
            const head = bills_mlx.headBilled(config, warm);
            const head_state: u64 = if (head) bills_policy.mtpHeadStateBytesPerToken(config) else 0;
            const head_bits = bills_policy.archHook("headKvBits", u64, config, .{}) orelse bills_policy.defaultKvBits(config);
            const head_rows = if (head) @max(capacity(config, seq, max_tokens, chunk, ctx, past, head_bits), seq) else 0;
            return .{
                .rows = rows,
                .kv = bills_mlx.pooledCacheBytes(config, rows *| bills_policy.kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits)),
                .state = bills_mlx.pooledCacheBytes(config, state_rows *| (bills_policy.statePerTokenBilled(config) +| head_state)),
                .head_kv = if (head) bills_mlx.pooledCacheBytes(config, head_rows *| bills_policy.mtpHeadKvBytesPerToken(config)) else 0,
                .regrow = regrow(config, seq, max_tokens, kv_bits, chunk, warm),
            };
        }
    };

    var fx = try fixtures.PinFx.init();
    defer fx.deinit();
    var prng = std.Random.DefaultPrng.init(0xb1115);
    const rnd = prng.random();
    const edge = trunk.KVCache.RESERVE_MIN_TOKENS;
    const seqs = [_]u64{ 1, 16, 257, 2048, edge - 1, edge, edge + 1, 65_536 };
    const ctx: u32 = 131_072;

    for (fx.all()) |base| {
        for ([_]bool{ false, true }) |on_engine| {
            var cfg = base.*;
            cfg.pinned_context = ctx;
            cooler_side.forTest(&cfg, on_engine);
            for ([_]u64{ 0, 4, 8, 16 }) |kv_bits| {
                for ([_]u64{ 0, 512, 2048 }) |chunk| {
                    for (seqs) |seq| {
                        const max_toks: u32 = @intCast(@min(@as(u64, ctx) - seq, @as(u64, 4096)));
                        const warms = [_]bills_mlx.WarmPrefix{
                            .{},
                            .{ .mtp_on = true },
                            .{ .matched_tokens = @min(seq, 256), .capacity_tokens = 256, .will_donate = true },
                            .{ .matched_tokens = @min(seq, 1024), .capacity_tokens = seq + 1024, .mtp_on = true, .thought = true },
                        };
                        for (warms) |warm| {
                            const past = bills_mlx.speculativeRowsPastEnd(&cfg, warm);
                            try t.expectEqual(
                                Naive.capacity(&cfg, seq, max_toks, chunk, ctx, past, kv_bits),
                                bills_mlx.cacheCapacityTokens(&cfg, seq, max_toks, chunk, ctx, past, kv_bits),
                            );
                            try t.expectEqual(
                                Naive.capacity(&cfg, seq, max_toks, chunk, ctx, past, null),
                                bills_mlx.cacheCapacityTokens(&cfg, seq, max_toks, chunk, ctx, past, null),
                            );
                            try t.expectEqual(
                                Naive.regrow(&cfg, seq, max_toks, kv_bits, chunk, warm),
                                bills_mlx.decodeRegrowBytes(&cfg, seq, max_toks, kv_bits, chunk, warm),
                            );
                            try t.expectEqual(
                                Naive.trim(&cfg, seq, max_toks, kv_bits, chunk, warm),
                                bills_mlx.commitTrimBytes(&cfg, seq, max_toks, kv_bits, chunk, warm),
                            );
                            try t.expectEqual(
                                Naive.storage(&cfg, seq, max_toks, kv_bits, chunk, warm),
                                bills_mlx.cacheStorage(&cfg, seq, max_toks, kv_bits, chunk, warm),
                            );
                            const terms = prefillRequestTerms(&cfg, seq, max_toks, kv_bits, chunk, warm);
                            try t.expectEqual(
                                bills_mlx.requestPhasesFor(&cfg, seq, max_toks, kv_bits, chunk, warm),
                                bills_mlx.requestPhasesForTerms(&cfg, seq, kv_bits, chunk, warm, terms),
                            );
                        }
                    }
                }
            }
            // Randomized fuzz sweep across arbitrary prompt, reply, chunk, kv_bits, and restored capacities.
            for (0..40) |_| {
                const seq: u64 = 1 + rnd.uintLessThan(u64, ctx);
                const max_toks: u32 = @intCast(rnd.uintLessThan(u64, @as(u64, ctx) - seq + 1));
                const bits_choices = [_]u64{ 0, 4, 8, 16 };
                const kv_bits = bits_choices[rnd.uintLessThan(usize, bits_choices.len)];
                const chunk = rnd.uintLessThan(u64, 4097);
                const matched = if (rnd.boolean()) rnd.uintLessThan(u64, seq + 1) else 0;
                const warm: bills_mlx.WarmPrefix = .{
                    .matched_tokens = matched,
                    .capacity_tokens = if (matched > 0) rnd.uintLessThan(u64, ctx + 4096) else 0,
                    .will_donate = rnd.boolean(),
                    .mtp_on = rnd.boolean(),
                    .thought = rnd.boolean(),
                };
                try t.expectEqual(
                    Naive.storage(&cfg, seq, max_toks, kv_bits, chunk, warm),
                    bills_mlx.cacheStorage(&cfg, seq, max_toks, kv_bits, chunk, warm),
                );
                try t.expectEqual(
                    Naive.trim(&cfg, seq, max_toks, kv_bits, chunk, warm),
                    bills_mlx.commitTrimBytes(&cfg, seq, max_toks, kv_bits, chunk, warm),
                );
                const terms = prefillRequestTerms(&cfg, seq, max_toks, kv_bits, chunk, warm);
                try t.expectEqual(
                    bills_mlx.requestPhasesFor(&cfg, seq, max_toks, kv_bits, chunk, warm),
                    bills_mlx.requestPhasesForTerms(&cfg, seq, kv_bits, chunk, warm, terms),
                );
            }
        }
    }
}


test "a load bills weights, then the larger of the measured warmup and the context bill" {
    try test_note.needArchs(&.{ "mimo2", "glm5" });
    const gib: u64 = 1 << 30;
    var f = try fixtures.LoadBillFixtures.init();
    defer f.deinit();
    // Flash-Next's MTP head load peaks above its resident bytes, so only an MTP-on load pays for it.
    try testing.expectEqual(44 * gib + gib / 8, bills_mlx.loadRequirementBytes(&f.qwen, 44 * gib, false, 0));
    try testing.expectEqual(44 * gib + gib * 5 / 4, bills_mlx.loadRequirementBytes(&f.qwen, 44 * gib, true, 0));
    try testing.expectEqual(90 * gib + gib / 4, bills_mlx.loadRequirementBytes(&f.mimo, 90 * gib, true, 0));
    const glm_state = f.glm.ssmCheckpointBytes() + f.glm.qsaRingBytes() + (f.glm.kvBytesPerToken() + f.glm.qsaHistoryBytesPerToken()) * 1024;
    try testing.expect(glm_state > 0);
    try testing.expectEqual(90 * gib + glm_state + gib * 3 / 8, bills_mlx.loadRequirementBytes(&f.glm, 90 * gib, false, 0));
    // A requested context's admission bill replaces the warmup once it is the larger: no request has allocated
    // during the warmup, and request admission bills that context again.
    try testing.expectEqual(44 * gib + 6 * gib, bills_mlx.loadRequirementBytes(&f.qwen, 44 * gib, true, 6 * gib));
    try testing.expectEqual(44 * gib + gib * 5 / 4, bills_mlx.loadRequirementBytes(&f.qwen, 44 * gib, true, gib));
    try testing.expectEqual(44 * gib + gib * 9 / 4, bills_mlx.loadRequirementBytes(&f.qwen, 44 * gib, true, gib * 9 / 4));
}
