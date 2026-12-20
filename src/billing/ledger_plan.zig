//! Static-bill / ledger load sizing and chunk planner (MLX-free, host tier). Rank 3 leaf in
//! the bills DAG: imports only `bills_machine.zig` and `bills_policy.zig` (never `bills_mlx.zig`,
//! `streaming_budget.zig`, or `bills.zig`) so dropping legacy MLX in 2.0 leaves the static-bill
//! ledger planner untouched.
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const settings_resolve = @import("../settings_resolve.zig");
const cooler_side = @import("../cooler_side.zig");
const model_mod = @import("../model.zig");
const model_settings = @import("../model_settings.zig");
const ledger_mod = @import("ledger.zig");
const prefill_plan = @import("../prefill_plan.zig");
const launch_state = @import("../server_state.zig");
const gpu_mem = @import("../gpu_mem.zig");
const bills_machine = @import("machine.zig");
const bills_policy = @import("policy.zig");

/// The context a load plans its forwards to: a manual context, which caps every request, else the load's ledger
/// window (`ledgerWindow`: the serve default when unpinned, else the model's cap). A manual context narrower than
/// the load's own served warm or a two-chunk prefill probe (`2 * chunk_cap + 128`) is planned to that floor, always
/// capped at `config.contextCap()` so small-context fixtures never overshoot `max_pos`.
pub fn planReach(config: *const model_mod.ModelConfig) u32 {
    const cap = config.contextCap();
    const manual = bills_policy.manualContext(config);
    if (manual == 0) return ledgerWindow(config);
    if (manual >= cap) return cap;
    const chunk_cap: u64 = if (ledgerArch(config)) switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| effectiveLedgerChunkMax(config, b),
        .refused => @min(arch_config.staticChunkMax(config), settings_resolve.chunk_rung_top),
    } else 0;
    const warm: u64 = bills_policy.warmReach(config, chunk_cap) +| @import("../mtp_policy.zig").mtpVerifyDraftsMax(config) +| 1;
    const two_chunks: u64 = if (chunk_cap > 0) 2 *| chunk_cap +| 128 else 0;
    return @intCast(@min(@as(u64, cap), @max(@as(u64, manual), @max(warm, two_chunks))));
}

/// Effective recording reach for Cooler `planRecord` implementations: guarantees room for
/// `planReach(config)`, the load's served warm (`warmLongestPrompt + WARM_REPLY_TOKENS`), and a
/// two-chunk prefill (`2 * chunk_cap + 128`) even on small-context fixtures whose `max_pos` is smaller.
pub fn recordReach(config: *const model_mod.ModelConfig) usize {
    const chunk_cap: usize = @intCast(effectiveLedgerChunkMax(config, chunkBoundsOf(config)));
    const warm_reach: usize = @intCast(bills_policy.warmLongestPrompt(config, chunk_cap) +| bills_policy.WARM_REPLY_TOKENS);
    return @max(@as(usize, planReach(config)), @max(warm_reach, 2 * chunk_cap + 128));
}

/// Explicit or session-pinned context for a resident-budgeted load:
/// `--ctx-size`, else `model-settings.json` `ctx_size`, else `pinned_context` (D89). 0 when unpinned.
pub fn expertStreamingPinnedContext(config: *const model_mod.ModelConfig) u32 {
    const manual = bills_policy.manualContext(config);
    if (manual > 0) return manual;
    return config.pinned_context;
}

pub fn expertStreamingPlannedSeq(config: *const model_mod.ModelConfig) u64 {
    const pinned = expertStreamingPinnedContext(config);
    if (pinned > 0) return pinned;
    if (config.expert_resident) {
        // Unpinned resident pack under `--memory-budget-gb`: price at one request of the narrowest chunk so
        // weights + minimal serving stay resident, letting `static_bill.seal` (`ledger.contextFor`) fix the exact
        // context the remaining room holds (preferring resident-at-smaller-context over streamed-at-full-context).
        const min_chunk: u32 = switch (settings_resolve.chunkBounds(config)) {
            .bounds => |b| b.min,
            .refused => bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1],
        };
        return @min(config.contextCap(), min_chunk);
    }
    return @min(config.contextCap(), 65_536);
}

/// The rows a model's prefill chunk is chosen within (`settings_resolve.ChunkBounds`). `max_given` / `min_given`: a flag
/// or a model-settings key named it; else it is the model's default.
pub const ChunkBounds = settings_resolve.ChunkBounds;

pub const ChunkBoundsPick = union(enum) {
    bounds: ChunkBounds,
    /// The line the launch refuses with.
    refused: []const u8,
};

/// Effective upper chunk bound for a static-bill ledger load: preserves an explicit `--prefill-chunk-max` /
/// `prefill_chunk_max`, and lets an arch hook widen the unpinned default up to `staticChunkMax` (never above
/// 8,192) so high-memory hosts start at 8,192 while smaller hosts step down along the rung ladder.
pub fn effectiveLedgerChunkMax(config: *const model_mod.ModelConfig, b: ChunkBounds) u32 {
    if ((b.max_given and !b.raised_by_min) or !ledgerArch(config)) return b.max;
    const arch_cap = arch_config.staticChunkMax(config);
    if (arch_cap == 0) return b.max;
    const wide = (if (bills_policy.billingOf(config).ledger_wide_chunk_max) |f| f(config) else null) orelse return b.max;
    return @max(b.max, @min(wide, arch_cap));
}

/// The refusal line of `settings_resolve.chunkBounds`, the ONE decision: any value not on a rung, or a min above a GIVEN
/// max, is refused by name. `buf` holds the line.
pub fn prefillChunkBounds(buf: []u8, config: *const model_mod.ModelConfig) ChunkBoundsPick {
    return switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| blk: {
            var out = b;
            out.max = effectiveLedgerChunkMax(config, b);
            break :blk .{ .bounds = out };
        },
        .refused => |r| .{ .refused = switch (r) {
            .not_a_rung => |g| std.fmt.bufPrint(buf, "{s} {d} is not a prefill chunk this model runs: " ++ settings_resolve.static_chunk_rungs_text, .{ g.name, g.rows }) catch g.name,
            .min_above_given_max => |m| std.fmt.bufPrint(buf, "{s} {d} is above {s} {d}", .{ m.min_name, m.min, m.max_name, m.max }) catch m.min_name,
            .min_above_arch_ceiling => |m| std.fmt.bufPrint(buf, "{s} {d} is above the {d} rows this model's prefill width can reach; lower {s}", .{ m.min_name, m.min, m.ceiling, m.min_name }) catch m.min_name,
        } },
    };
}

/// `settings_resolve.chunkBounds`'s bounds for the bill's hot paths. A refusal never reaches them: the launch checks the
/// flags and the load checks the file (`model_load.loadRefusal`) before any bill runs, so one here is a defect.
pub fn chunkBoundsOf(config: *const model_mod.ModelConfig) ChunkBounds {
    return switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| b,
        .refused => @panic("a prefill chunk bound was refused before the load checked it"),
    };
}

/// The widest chunk a no-flag run had, and the stride it must cover: the model's max where a bound named it, else the
/// widest rung (8192, the old global default), so a bound-free load keeps every figure it had at 42dea73af.
pub fn checkpointStrideBase(config: *const model_mod.ModelConfig) u32 {
    const b = chunkBoundsOf(config);
    if (b.max_given and !b.raised_by_min) return b.max;
    if (b.raised_by_min) return effectiveLedgerChunkMax(config, b);
    return settings_resolve.chunk_rung_top;
}

/// An omitted `--prefill-chunk-min`: the narrowest rung, never above the max.
pub fn defaultChunkMin(max: u32) u32 {
    return settings_resolve.defaultChunkMin(max);
}

/// A load's width inside its bounds. `refused`: a GIVEN min is above what the load's memory sizes its chunk to; the
/// width that fits and the min are named rather than clamping up, which would bill under a width the sizer refused.
pub const LoadChunkPick = union(enum) {
    chunk: u32,
    refused: struct { fits: u32, min: u32 },
};

pub fn loadChunkWithin(b: ChunkBounds, sizer: u32) LoadChunkPick {
    // No bound named: the sizer's width is the width it always was (the old global default capped nothing).
    if (!b.max_given and !b.min_given) return .{ .chunk = sizer };
    const fits = if (b.max_given) @min(sizer, b.max) else sizer;
    if (b.min_given and fits < b.min) return .{ .refused = .{ .fits = fits, .min = b.min } };
    return .{ .chunk = std.math.clamp(fits, if (b.min_given) b.min else 0, if (b.max_given) b.max else std.math.maxInt(u32)) };
}

pub fn chunkBelowMinLine(buf: []u8, fits: u32, min: u32, from_file: bool) []const u8 {
    const given = if (from_file) "model-settings.json prefill_chunk_min" else "--prefill-chunk-min";
    const remedy = if (from_file) "the model's prefill_chunk_min" else "--prefill-chunk-min";
    return std.fmt.bufPrint(buf, "[prefill] {s} {d} is above the {d} rows this load's memory sizes its prefill chunk to; lower {s} to at most {d}, or remove it", .{ given, min, fits, remedy, fits }) catch "[prefill] this load cannot hold its narrowest prefill chunk";
}

/// The widths a static-bill load tries, widest first: every rung from the max down to the min.
pub fn staticChunkCandidates(b: ChunkBounds, out: *[settings_resolve.static_chunk_rungs.len]u32) []const u32 {
    var n: usize = 0;
    for (settings_resolve.static_chunk_rungs) |r| if (r <= b.max and r >= b.min) {
        out[n] = r;
        n += 1;
    };
    return out[0..n];
}

pub const StaticChunkChoice = union(enum) {
    chunk: u32,
    /// Not even `min` fits: what it and the context need beside the load, and the room there is.
    refused: Refusal,

    pub const Refusal = struct { min: u32, needed: u64, free: u64, context: ContextSource };
};

pub const StaticChunkDecision = struct {
    choice: StaticChunkChoice,
    /// True iff `choice.chunk` required wide-arena tail-aliasing credit to fit in `room`; false whenever the
    /// unaliased wide arena fit cleanly (so `planBuild` skips aliasing and avoids decoder-layer eviction, #1345).
    tail_alias: bool = false,
};

/// Whether `config`'s arch bills only on its ledger (its bill answers `ledgerTerms`, and on dual-engine archs it is
/// running on Sushi Cooler). A load of it that warms is on the ledger (`static_bill.onLedger`), whose arena its forwards
/// run in under no pool cap; before its load a request is priced by the closed-form terms (D105); a load of it that
/// serves no request (`sushi kld`) runs uncapped.
pub fn ledgerArch(config: *const model_mod.ModelConfig) bool {
    return arch_config.hasLedgerTerms(config) and cooler_side.onEngine(config);
}

/// A load on the ledger: what its requests hold at `chunk` (the arch's `ledgerTerms`); null for any other.
pub fn ledgerTermsAt(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?ledger_mod.RequestTerms {
    if (!ledgerArch(config)) return null;
    return if (bills_policy.billingOf(config).ledger_terms) |f| f(config, kv_bits, chunk) else null;
}

/// What a request reaching `reach` tokens bills before its load, for an arch on the ledger (D105): its closed-form terms
/// at the chunk the load fixed, else the widest it may fix (`staticChunkMax`), and at the load's KV width (D103). Every
/// pre-load estimate of such an arch returns from this one price: its forwards run in the arena its ledger sizes with
/// the chunk, which narrows the chunk or refuses the load by name where none fits. Null for an arch off the ledger.
pub fn ledgerRequestBeforeLoad(config: *const model_mod.ModelConfig, reach: u64) ?u64 {
    return (ledgerTermsAt(config, bills_policy.defaultKvBits(config), chunkBeforeLoad(config)) orelse return null).at(reach);
}

pub fn chunkBeforeLoad(config: *const model_mod.ModelConfig) u64 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    const arch_max = arch_config.staticChunkMax(config);
    switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| {
            if (config.expert_resident and expertStreamingPinnedContext(config) == 0) return b.min;
            if (b.max_given and !b.raised_by_min) return if (arch_max > 0) @min(b.max, arch_max) else 0;
            if (b.raised_by_min) {
                const eff_max = effectiveLedgerChunkMax(config, b);
                return if (arch_max > 0) @min(eff_max, arch_max) else 0;
            }
        },
        .refused => {},
    }
    return @min(arch_max, settings_resolve.chunk_rung_top);
}

/// The default context ceiling for an auto-sized load on the ledger: the model's serve default where it has one
/// (`serve_defaults.context`, clamped to `contextCap`), else its window (`contextCap`).
pub fn ledgerAutoWindow(config: *const model_mod.ModelConfig) u32 {
    return if (config.defaultContext() > 0) config.defaultContext() else config.contextCap();
}

/// The context ceiling a load on the ledger serves up to: when an explicit `--ctx-size`, `model-settings.json`
/// `ctx_size`, or session-pinned context asks above the serve default, honors it up to the model's window
/// (`contextCap`); otherwise keeps `ledgerAutoWindow(config)`.
pub fn ledgerWindow(config: *const model_mod.ModelConfig) u32 {
    const cap = config.contextCap();
    const auto = ledgerAutoWindow(config);
    const fixed = expertStreamingPinnedContext(config);
    if (fixed > auto) return if (cap > 0) @min(cap, fixed) else fixed;
    return auto;
}

pub const LedgerContext = struct { tokens: u32, source: ContextSource };

/// The context a load on the ledger serves, beside lines that hold `fits` tokens (`ledger.contextFor` over the room its
/// model bill leaves, computed once by the caller): `--ctx-size`, else the model's `ctx_size` setting, else the context a
/// session pinned, else `fits`.
pub fn ledgerContext(config: *const model_mod.ModelConfig, fits: u32) LedgerContext {
    const manual = model_settings.contextPick(launch_state.server_config.max_context_size, config.overrides.ctx);
    if (manual.value > 0) return .{ .tokens = manual.value, .source = if (manual.source == .flag) .flag else .setting };
    if (config.pinned_context > 0) return .{ .tokens = config.pinned_context, .source = .pinned };
    return .{ .tokens = fits, .source = .auto };
}

/// Minimum per-slot context (matching `expertStreamingPlannedSeq` for unpinned streamed loads) that an
/// auto-context static-bill load preserves across all `max_concurrent` slots before widening its prefill arena.
pub const AUTO_CONC_FLOOR_TOKENS: u64 = 65_536;

/// Widest prefill chunk rung a streamed static-bill load prefers over marginal expert cache slots (or over
/// auto-context above `AUTO_CONC_FLOOR_TOKENS`) when `--prefill-chunk-min` does not ask higher (#1156).
/// Wider rungs above this still win automatically whenever full context headroom fits.
pub const STREAMED_PREFERRED_CHUNK_MAX: u32 = 4096;

/// Minimum ratio of kept expert cache bytes to extra arena bytes (`arena(c) - arena(b.min)`) required before
/// a streamed static-bill load reserves chunk rung `c <= 2048` ahead of marginal expert slots.
/// Because this compares `cache_bytes` directly against a fixed constant per rung (independent of `s(b.min)`),
/// both the reserved chunk and `total_need(s)` stay strictly monotonic as weights shrink or budget grows (#1156).
pub const STREAMED_ARENA_CACHE_RATIO: u64 = 8;

/// Stricter cache-to-arena ratio required for wide rungs `c > 2048` (e.g. `4096`):
/// reserving `4096` costs ~2.4–2.7 GB over `b.min` (5 expert slots/layer on 48 GB Macs) for diminishing
/// prefill speedup over `2048`. Requiring 12x cache (~30+ GB) keeps 40–48 GB streamed budgets at `2048`
/// (+3 expert slots/layer vs 4096) while 64 GB+ budgets still reserve `4096` monotonically (#1147, #1156).
pub const STREAMED_WIDE_ARENA_CACHE_RATIO: u64 = 12;

/// Cache-to-arena ratio required to reserve streamed chunk rung `c` ahead of marginal expert slots.
pub fn streamedArenaCacheRatio(chunk: u32) u64 {
    return if (chunk > 2048) STREAMED_WIDE_ARENA_CACHE_RATIO else STREAMED_ARENA_CACHE_RATIO;
}

fn choiceSlab(choice: anytype) u64 {
    const C = @TypeOf(choice);
    const T = if (@typeInfo(C) == .pointer) std.meta.Child(C) else C;
    return if (comptime @hasField(T, "kv_slab")) choice.kv_slab else 0;
}

/// `choice.room` less the SSD KV-offload slab pool the load will hold (`choice.kv_slab`; absent = 0). One constant
/// deduction shared by the `b.max`-first probe and every `b.min` / rung probe, so the pick stays monotonic in `room`:
/// `choose(room, slab)` is exactly `choose(room - slab, 0)`.
fn choiceRoom(choice: anytype) u64 {
    return choice.room -| choiceSlab(choice);
}

/// True when `config` streams routed experts from SSD (not resident).
pub fn isStreamedExperts(config: *const model_mod.ModelConfig) bool {
    return config.expert_streaming and !config.expert_resident;
}

/// Whether a streamed static-bill Cooler load will tail-alias its wide arena over borrowable decoder expert slabs
/// (`ArenaHost.mount(..., .within_wide)`): on the static ledger (`ledgerArch`), streaming routed experts
/// (`isStreamedExperts`), with positive borrowable decoder cache (`expert_borrow_bytes > 0`, e.g. DSv4.1 STQ
/// with CED split) and active cache layers (`expert_cache_bytes > 0`, `expertLayerCount() > 0`).
/// Returns false for resident loads, non-aliasing archs (Qwen4, Hy4-Flash, Step5, FP4 DSv4.1), and zero-borrow configs.
pub fn tailAliasesWideArena(config: *const model_mod.ModelConfig) bool {
    return ledgerArch(config) and
        isStreamedExperts(config) and
        config.expert_borrow_bytes > 0 and
        config.expert_cache_bytes > 0 and
        config.expertLayerCount() > 0;
}

/// Conservative steady-state net Metal arena bytes added to `bill.sum()` after `ArenaHost.mount(..., .within_wide)`
/// aliases whole borrowable decoder layers (`borrow_from..`, `expert_borrow_bytes`) into the wide arena tail and
/// destroys their replaced `PageSlab`s (`slab_bytes -= aliased_bytes`).
///
/// Parameters:
/// - `unaliased_arena`: full Metal arena bytes `A(c)` for candidate chunk `c`.
/// - `base_arena`: arena bytes at the narrowest rung (512), clamping `net >= base_arena` when `A(c) >= base_arena`
///   so widening a chunk never appears cheaper than `base_arena` and `c == 512` stays exact (`min_tenths` unchanged).
/// - `unaliased_prefix`: conservative upper bound on the non-aliasable prefix (`narrow_arena + Layout.keep + 2 * h_wide`):
///   pre-load (`warmChunkPeakBytes(512)`) passes `base_arena`; open-time (`planArena(512) = narrow_arena + wide_512`)
///   passes `(base_arena * 5) / 8`, keeping `actual_seal_net <= open_time_bound <= pre_load_reservation`.
///
/// Invariants:
/// - Unchanged (`unaliased_arena`) whenever `!tailAliasesWideArena(config)`.
/// - Never credits more than `7/8 * expert_borrow_bytes` (covering mixed-rate bpw skew between encoder and decoder).
/// - Always reserves at least `max(base_arena, unaliased_prefix + 1.25 * avg_layer)` for `aliasPlan`'s whole-layer
///   remainder and page rounding, clamped to `<= unaliased_arena`.
/// - Smooth and non-sawtooth in `expert_cache_bytes`, keeping `W(s) + net(s)` strictly increasing in slot count `s`.
pub fn tailAliasedArenaBytes(
    config: *const model_mod.ModelConfig,
    unaliased_arena: u64,
    base_arena: u64,
    unaliased_prefix: u64,
) u64 {
    if (!tailAliasesWideArena(config)) return unaliased_arena;
    const layers: u64 = @intCast(config.expertLayerCount());
    const avg_layer: u64 = config.expert_cache_bytes / layers;
    const layer_slack: u64 = avg_layer +| (avg_layer + 3) / 4;
    const borrow_cap: u64 = (config.expert_borrow_bytes *| 7) / 8;
    const floor_plus_slack = @max(base_arena, unaliased_prefix +| layer_slack);
    return @min(unaliased_arena, @max(floor_plus_slack, unaliased_arena -| borrow_cap));
}

/// Open-time tail-aliased arena bound for a measured `planArena(c)` (`narrow_arena + wide_arena(c)`), given
/// measured `base_arena = planArena(512)`: `5/8 * base_arena` covers `narrow_arena + Layout.keep + 2 * h_wide`
/// while staying `<=` pre-load `warmChunkPeakBytes(512)` on both NAX and non-NAX GPUs (#1207).
pub fn tailAliasedMeasuredArenaBytes(
    config: *const model_mod.ModelConfig,
    unaliased_arena: u64,
    base_arena: u64,
) u64 {
    return tailAliasedArenaBytes(config, unaliased_arena, base_arena, (base_arena *| 5) / 8);
}

/// Widest preferred prefill chunk rung for a streamed static-bill load inside `b`.
pub fn streamedPreferredChunkCap(b: ChunkBounds) u32 {
    return @min(b.max, @max(b.min, STREAMED_PREFERRED_CHUNK_MAX));
}

/// Widest preferred prefill chunk rung for `config` inside `b`: caps auto-selected streamed loads at
/// `STREAMED_PREFERRED_CHUNK_MAX` (4096) — unless `--prefill-chunk-min` asks higher — so tail-aliasing
/// never trades warm decoder expert layers for an 8192-row arena (#1345). An unaliased 8192-row arena
/// still wins automatically whenever it fits in budget without tail-aliasing credit.
pub fn streamedPreferredChunkCapFor(_: *const model_mod.ModelConfig, b: ChunkBounds) u32 {
    return streamedPreferredChunkCap(b);
}

/// Whether candidate chunk `c` may claim tail-aliasing credit: requires sole-owner aliasing eligibility,
/// `c <= pref_cap` (never borrowing warm decoder slabs just to widen past 4096 unless `--prefill-chunk-min`
/// explicitly asked higher, #1345), and transient mount headroom (`unaliased_arena <= mount_room`).
fn canTailAliasChunk(can_alias: bool, c: u32, pref_cap: u32, mount_room: ?u64, unaliased_arena: u64) bool {
    return can_alias and c <= pref_cap and (mount_room == null or unaliased_arena <= mount_room.?);
}

/// True when another model already owns the shared Cooler wide arena or has a live static ledger:
/// - checks `ledger_mod.unseenBeside(config.static_ledger) != 0` for any other static ledger holding unseen bytes;
/// - on GPU builds before `static_bill.open` attaches `config.static_ledger`, checks `gpu_mem.engineHeld().arena != 0`
///   (matching `static_bill.open`'s `b.held.arena == 0` and `ArenaHost.mount`'s `wide_baseline == null` gate);
/// - scans `launch_state.global_registry` (when present) for any sibling `.ready` entry on a static ledger
///   (catching `unseen == 0` siblings) or on Cooler (`cooler_side.onEngine`), using `tryLock` so a contended
///   caller never deadlocks.
fn otherModelHoldsSharedArena(config: *const model_mod.ModelConfig) bool {
    if (ledger_mod.unseenBeside(config.static_ledger) != 0) return true;
    if (config.static_ledger == null) {
        if (comptime !@import("build_options").host_tier) {
            if (gpu_mem.engineHeld().arena != 0) return true;
        }
    }
    if (launch_state.global_registry) |reg| {
        if (reg.mutex.tryLock()) {
            defer reg.mutex.unlock(reg.io);
            var it = reg.entries.valueIterator();
            while (it.next()) |ep| {
                const e = ep.*;
                if (e.state != .ready) continue;
                const ec = e.config orelse continue;
                if (ec == config) continue;
                if (config.static_ledger != null and ec.static_ledger == config.static_ledger) continue;
                if (ec.static_ledger != null or cooler_side.onEngine(ec)) return true;
            }
        } else {
            return true;
        }
    }
    return false;
}

/// Whether `chooseLedgerPrefillChunk` / `streamedWiderChunkHint` may credit tail-aliasing for this load:
/// requires `tailAliasesWideArena(config)`, sole ownership of the shared wide arena (`choice.can_tail_alias` when
/// provided, else `l.open_sole_arena` on an open `static_ledger`), and no sibling static ledger or Cooler model
/// already holding the shared wide arena.
fn choiceCanTailAlias(config: *const model_mod.ModelConfig, choice: anytype) bool {
    if (!tailAliasesWideArena(config)) return false;
    const C = @TypeOf(choice);
    const T = if (@typeInfo(C) == .pointer) std.meta.Child(C) else C;
    if (comptime @hasField(T, "can_tail_alias")) {
        if (!choice.can_tail_alias) return false;
    } else if (config.static_ledger) |l| {
        if (!l.open_sole_arena) return false;
    }
    return !otherModelHoldsSharedArena(config);
}

/// Whether tail-aliasing credit is currently legal for `config`: requires `tailAliasesWideArena(config)`,
/// sole wide-arena ownership (`open_sole_arena` on an open ledger), and no other active static ledger.
pub fn canTailAliasNow(config: *const model_mod.ModelConfig) bool {
    return choiceCanTailAlias(config, .{});
}

/// Transient GPU room available for `ArenaHost.mount`'s `Core.arenaFor` allocation before `installAliasedLayers`
/// frees replaced decoder slabs, less `choice.kv_slab`; null when no separate machine mount ceiling is provided.
fn choiceMountRoom(config: *const model_mod.ModelConfig, choice: anytype) ?u64 {
    const C = @TypeOf(choice);
    const T = if (@typeInfo(C) == .pointer) std.meta.Child(C) else C;
    const raw: ?u64 = if (comptime @hasField(T, "mount_room"))
        choice.mount_room
    else if (config.static_ledger) |l|
        l.open_mount_room
    else
        null;
    const r = raw orelse return null;
    return r -| choiceSlab(choice);
}

pub fn tailAliasBaseChunk(b: ChunkBounds) u32 {
    const ladder_min: u32 = settings_resolve.static_chunk_rungs[settings_resolve.static_chunk_rungs.len - 1];
    return @min(b.min, ladder_min);
}

/// Request byte commitment priced beside candidate chunk `c` for an auto-context ledger load.
/// - Resident loads preserve `auto_window` (and `conc * auto_conc_floor` when `conc > 1`).
/// - Streamed loads (`isStreamedExperts`) preserve `conc * auto_conc_floor` for preferred rungs
///   `b.min < c <= pref_cap` so a wider chunk that eliminates extra SSD prefill forwards
///   is never dropped to `b.min` just to keep auto-context above `AUTO_CONC_FLOOR_TOKENS` (#1156).
pub fn autoChunkReqNeed(
    streamed: bool,
    b: ChunkBounds,
    pref_cap: u32,
    c: u32,
    t: ledger_mod.RequestTerms,
    conc: u64,
    auto_window: u32,
    auto_conc_floor: u64,
    fallback_tokens: u64,
) u64 {
    if (streamed and !b.min_given and c > b.min and c <= pref_cap and auto_conc_floor > 0) {
        return conc *| t.at(auto_conc_floor);
    }
    if (conc > 1) return @max(t.at(auto_window), conc *| t.at(auto_conc_floor));
    return conc *| t.at(fallback_tokens);
}

/// The chunk a load on the ledger fixes (D4, docs/bill_redesign.md part 9): the context first, at the narrowest
/// candidate's terms (`ledgerContext` over the room its arena leaves), then the widest candidate whose arena fits
/// `room`, the load's budget less what it holds now and its margin:
/// - for an explicit/setting/pinned context (`ctx.source != .auto`), beside `max(1, max_concurrent)` requests at
///   that context (staying at `b.min` when `room` holds a single request but fewer than `max_concurrent`);
/// - for a resident auto context (`ctx.source == .auto`) with `conc == 1`, beside one request at `ctx.tokens`;
/// - for a resident auto context (`ctx.source == .auto`) with `conc > 1`, beside both one full auto-window request and
///   `conc` concurrent requests at `min(auto_window, AUTO_CONC_FLOOR_TOKENS)` (keeping the choice unconditionally
///   monotonic in `room`, protecting concurrent KV room on tight boxes, and letting roomy hosts widen to `b.max`
///   rather than demanding `conc` simultaneous full-window requests that exceed physical RAM);
/// - for a streamed auto context (`isStreamedExperts`), rungs up to `streamedPreferredChunkCapFor(config, b)` price
///   beside `conc * min(auto_window, AUTO_CONC_FLOOR_TOKENS)` so prefill chunks do not collapse to `b.min` below full
///   `auto_window` when `solveMemoryBudgetForPack` reserved the wider arena (#1156);
/// - for a sole-owner tail-aliasing streamed load (`tailAliasesWideArena(config)`), steady-state fit uses
///   `tailAliasedArenaBytes` while guarding `ArenaHost.mount`'s transient wide-arena allocation against `mount_room`
///   (`budgetFor(before) -| held`), preventing OOM while eliminating phantom wide-arena double-billing (#1207).
/// An auto context of no token refuses as a min that does not fit.
pub fn chooseLedgerPrefillChunk(config: *const model_mod.ModelConfig, b: ChunkBounds, choice: anytype) anyerror!StaticChunkChoice {
    return (try chooseLedgerPrefillChunkDetailed(config, b, choice)).choice;
}

/// Like `chooseLedgerPrefillChunk`, also reporting whether the winning chunk required tail-aliasing credit
/// (`tail_alias == true`) or fit cleanly with an unaliased wide arena (`tail_alias == false`, #1345).
pub fn chooseLedgerPrefillChunkDetailed(config: *const model_mod.ModelConfig, b: ChunkBounds, choice: anytype) anyerror!StaticChunkDecision {
    const kv = bills_policy.defaultKvBits(config);
    const room = choiceRoom(choice);
    const conc: u64 = @max(1, config.max_concurrent);
    const narrow = ledgerTermsAt(config, kv, b.min).?;
    const auto_window = ledgerAutoWindow(config);
    const fixed_ctx = ledgerContext(config, 0);
    const auto_conc_floor: u64 = @min(@as(u64, auto_window), AUTO_CONC_FLOOR_TOKENS);
    const streamed = isStreamedExperts(config);
    const pref_cap = streamedPreferredChunkCapFor(config, b);
    const can_alias = choiceCanTailAlias(config, choice);
    const mount_room = choiceMountRoom(config, choice);
    const base_chunk = tailAliasBaseChunk(b);
    var probed_base: ?u64 = null;

    var buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    const cands = staticChunkCandidates(b, &buf);

    // Probe the widest candidate first when it differs from `b.min`: when `b.max` already fits at
    // full context ceiling (explicit/pinned `ctx`, or full `auto_window` + concurrent floor), return
    // it immediately without paying for a redundant `b.min` arena dry-probe.
    // Note: for auto context, `contextFor(room -| eff_top_arena, narrow, auto_window) > 0` guarantees
    // `contextFor(room -| eff_narrow_arena, narrow, auto_window) > 0` under the monotonic arena
    // invariant `arena.of(b.min) <= arena.of(c_top)` (a narrower chunk never needs a larger arena
    // than a wider one). Gating the probe on `auto_window > 0 and contextFor(room, narrow, auto_window) > 0`
    // avoids probing `c_top` when zero context fits even without an arena.
    var probed_top: ?struct { chunk: u32, arena: u64 } = null;
    if (cands.len > 0 and cands[0] != b.min and
        (fixed_ctx.source != .auto or (auto_window > 0 and ledger_mod.contextFor(room, narrow, auto_window) > 0)))
    {
        const c_top = cands[0];
        const t_top = ledgerTermsAt(config, kv, c_top).?;
        const top_arena = try choice.arena.of(c_top);
        probed_top = .{ .chunk = c_top, .arena = top_arena };
        if (fixed_ctx.source != .auto) {
            const tokens: u64 = @max(fixed_ctx.tokens, 1);
            const req_top = conc *| t_top.at(tokens);
            if (top_arena +| req_top <= room) return .{ .choice = .{ .chunk = c_top }, .tail_alias = false };
            if (canTailAliasChunk(can_alias, c_top, pref_cap, mount_room, top_arena)) {
                const base_a = probed_base orelse blk: {
                    const v = try choice.arena.of(base_chunk);
                    probed_base = v;
                    break :blk v;
                };
                if (tailAliasedMeasuredArenaBytes(config, top_arena, base_a) +| req_top <= room) {
                    return .{ .choice = .{ .chunk = c_top }, .tail_alias = true };
                }
            }
        } else if (auto_window > 0) {
            const req_need_top = autoChunkReqNeed(streamed, b, pref_cap, c_top, t_top, conc, auto_window, auto_conc_floor, auto_window);
            if (top_arena +| req_need_top <= room and
                ledger_mod.contextFor(room -| top_arena, narrow, auto_window) > 0)
            {
                return .{ .choice = .{ .chunk = c_top }, .tail_alias = false };
            }
            if (canTailAliasChunk(can_alias, c_top, pref_cap, mount_room, top_arena)) {
                const base_a = probed_base orelse blk: {
                    const v = try choice.arena.of(base_chunk);
                    probed_base = v;
                    break :blk v;
                };
                const eff_top = tailAliasedMeasuredArenaBytes(config, top_arena, base_a);
                if (eff_top +| req_need_top <= room and
                    ledger_mod.contextFor(room -| eff_top, narrow, auto_window) > 0)
                {
                    return .{ .choice = .{ .chunk = c_top }, .tail_alias = true };
                }
            }
        }
    }

    // For explicit/setting/pinned contexts, `ctx.tokens` is independent of `narrow_arena`, so walk
    // remaining descending rungs before probing `b.min`.
    if (fixed_ctx.source != .auto) {
        const tokens: u64 = @max(fixed_ctx.tokens, 1);
        var narrow_arena: ?u64 = if (b.min == base_chunk) probed_base else null;
        for (cands) |c| {
            if (probed_top != null and c == probed_top.?.chunk) continue;
            const a = if (c == base_chunk and probed_base != null)
                probed_base.?
            else
                try choice.arena.of(c);
            if (c == base_chunk and probed_base == null) probed_base = a;
            if (c == b.min) narrow_arena = a;
            const t = if (c == b.min) narrow else ledgerTermsAt(config, kv, c).?;
            const req_need = conc *| t.at(tokens);
            if (a +| req_need <= room) return .{ .choice = .{ .chunk = c }, .tail_alias = false };
            if (canTailAliasChunk(can_alias, c, pref_cap, mount_room, a)) {
                const base_a = probed_base orelse blk: {
                    const v = try choice.arena.of(base_chunk);
                    probed_base = v;
                    break :blk v;
                };
                if (tailAliasedMeasuredArenaBytes(config, a, base_a) +| req_need <= room) {
                    return .{ .choice = .{ .chunk = c }, .tail_alias = true };
                }
            }
        }
        const na = narrow_arena orelse try choice.arena.of(b.min);
        if (b.min == base_chunk and probed_base == null) probed_base = na;
        const eff_na = if (canTailAliasChunk(can_alias, b.min, pref_cap, mount_room, na)) blk: {
            const base_a = probed_base orelse b2: {
                const v = try choice.arena.of(base_chunk);
                probed_base = v;
                break :b2 v;
            };
            break :blk tailAliasedMeasuredArenaBytes(config, na, base_a);
        } else na;
        if (conc > 1 and cands.len > 0 and eff_na +| narrow.at(tokens) <= room) {
            return .{ .choice = .{ .chunk = b.min }, .tail_alias = na +| narrow.at(tokens) > room };
        }
        return .{ .choice = .{ .refused = .{ .min = b.min, .needed = eff_na +| narrow.at(tokens), .free = room, .context = fixed_ctx.source } } };
    }

    const narrow_arena = if (b.min == base_chunk and probed_base != null)
        probed_base.?
    else
        try choice.arena.of(b.min);
    if (b.min == base_chunk and probed_base == null) probed_base = narrow_arena;
    const eff_narrow = if (canTailAliasChunk(can_alias, b.min, pref_cap, mount_room, narrow_arena)) blk: {
        const base_a = probed_base orelse b2: {
            const v = try choice.arena.of(base_chunk);
            probed_base = v;
            break :b2 v;
        };
        break :blk tailAliasedMeasuredArenaBytes(config, narrow_arena, base_a);
    } else narrow_arena;
    const ctx = ledgerContext(config, ledger_mod.contextFor(room -| eff_narrow, narrow, auto_window));
    const tokens: u64 = @max(ctx.tokens, 1);
    if (ctx.tokens > 0) {
        for (cands) |c| {
            const a = if (c == b.min)
                narrow_arena
            else if (probed_top != null and c == probed_top.?.chunk)
                probed_top.?.arena
            else if (c == base_chunk and probed_base != null)
                probed_base.?
            else
                try choice.arena.of(c);
            if (c == base_chunk and probed_base == null) probed_base = a;
            const t = if (c == b.min) narrow else ledgerTermsAt(config, kv, c).?;
            const req_need = autoChunkReqNeed(streamed, b, pref_cap, c, t, conc, auto_window, auto_conc_floor, tokens);
            if (a +| req_need <= room) return .{ .choice = .{ .chunk = c }, .tail_alias = false };
            if (canTailAliasChunk(can_alias, c, pref_cap, mount_room, a)) {
                const base_a = probed_base orelse blk: {
                    const v = try choice.arena.of(base_chunk);
                    probed_base = v;
                    break :blk v;
                };
                if (tailAliasedMeasuredArenaBytes(config, a, base_a) +| req_need <= room) {
                    return .{ .choice = .{ .chunk = c }, .tail_alias = true };
                }
            }
        }
        if (conc > 1 and cands.len > 0 and eff_narrow +| narrow.at(tokens) <= room) {
            return .{ .choice = .{ .chunk = b.min }, .tail_alias = narrow_arena +| narrow.at(tokens) > room };
        }
    }
    return .{ .choice = .{ .refused = .{ .min = b.min, .needed = eff_narrow +| narrow.at(tokens), .free = room, .context = ctx.source } } };
}

/// Diagnostic hint for a streamed static-bill load that landed on a chunk narrower than `b.max`:
/// names the next wider chunk rung and the reduced expert slots/layer that would make it fit (#1156).
pub const StreamedWiderHint = struct {
    wider_chunk: u32,
    fits_slots: u16,
};

/// PURE: when a streamed static-bill load chose `chosen < b.max`, computes how many expert slots/layer
/// would fit the next wider rung in `b`. Returns null for resident loads, pinned loads (`chosen >= b.max`),
/// or when no valid slot count (`>= 2`) would make the next wider rung fit.
pub fn streamedWiderChunkHint(
    config: *const model_mod.ModelConfig,
    b: ChunkBounds,
    chosen: u32,
    choice: anytype,
) anyerror!?StreamedWiderHint {
    if (!isStreamedExperts(config)) return null;
    if (config.expert_cache_slots <= 2 or config.expert_cache_bytes == 0) return null;
    var buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    const cands = staticChunkCandidates(b, &buf);
    var next_wider: ?u32 = null;
    for (cands) |c| {
        if (c > chosen) next_wider = c else break;
    }
    const wider = next_wider orelse return null;
    const kv = bills_policy.defaultKvBits(config);
    const room = choiceRoom(choice);
    const conc: u64 = @max(1, config.max_concurrent);
    const auto_window = ledgerAutoWindow(config);
    const fixed_ctx = ledgerContext(config, 0);
    const auto_conc_floor: u64 = @min(@as(u64, auto_window), AUTO_CONC_FLOOR_TOKENS);
    const pref_cap = streamedPreferredChunkCapFor(config, b);
    const can_alias = choiceCanTailAlias(config, choice);
    const mount_room = choiceMountRoom(config, choice);
    const t = ledgerTermsAt(config, kv, wider) orelse return null;
    const a = try choice.arena.of(wider);
    const req_need: u64 = if (fixed_ctx.source != .auto)
        conc *| t.at(@max(fixed_ctx.tokens, 1))
    else
        autoChunkReqNeed(true, b, pref_cap, wider, t, conc, auto_window, auto_conc_floor, auto_window);
    const alias_wider = can_alias and wider <= pref_cap;
    const eff_a = if (alias_wider)
        tailAliasedMeasuredArenaBytes(config, a, try choice.arena.of(tailAliasBaseChunk(b)))
    else
        a;
    const steady_shortfall = (eff_a +| req_need) -| room;
    const mount_shortfall: u64 = if (alias_wider) (if (mount_room) |mr| a -| mr else 0) else 0;
    const shortfall = @max(steady_shortfall, mount_shortfall);
    if (shortfall == 0) return null;
    const per_slot = config.expert_cache_bytes / config.expert_cache_slots;
    if (per_slot == 0) return null;
    const drop = std.math.divCeil(u64, shortfall, per_slot) catch return null;
    if (drop == 0 or drop >= config.expert_cache_slots) return null;
    const fits_slots: u64 = config.expert_cache_slots - drop;
    if (fits_slots < 2) return null;
    if (config.expert_shape.layer_floor_bytes > 0) {
        const layers: u64 = @intCast(config.expertLayerCount());
        if (fits_slots *| per_slot < layers *| config.expert_shape.layer_floor_bytes) return null;
    }
    return .{ .wider_chunk = wider, .fits_slots = @intCast(fits_slots) };
}

/// The refusal a load on the ledger gives before it records its plans: its choice's with no arena at any chunk, a lower
/// bound, as an arena only adds to a chunk's need. An auto context gives it only where not one token fits: with an arena
/// it holds fewer tokens, and a chunk may then fit. Null where the plans decide.
pub fn refusedBeforePlans(config: *const model_mod.ModelConfig, b: ChunkBounds, room: u64) anyerror!?StaticChunkChoice.Refusal {
    const kv = bills_policy.defaultKvBits(config);
    const narrow = ledgerTermsAt(config, kv, b.min).?;
    const ctx = ledgerContext(config, ledger_mod.contextFor(room, narrow, ledgerAutoWindow(config)));
    const tokens: u64 = @max(ctx.tokens, 1);
    const refused: StaticChunkChoice.Refusal = .{ .min = b.min, .needed = narrow.at(tokens), .free = room, .context = ctx.source };
    if (ctx.tokens == 0) return refused;
    if (ctx.source == .auto) return null;
    var buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    for (staticChunkCandidates(b, &buf)) |c| if (ledgerTermsAt(config, kv, c).?.at(tokens) <= room) return null;
    return refused;
}

/// Fixes, with the load's chunk, the widest chunk a prefill runs beside a decoding request
/// (`sched_policy.interleaveChunkAt`): within `chunk`, so the chunk's bill and its warm cover it.
pub fn fixInterleaveChunk(config: *model_mod.ModelConfig, chunk: u32) u32 {
    config.interleave_prefill_chunk = @import("../sched_policy.zig").interleaveChunkAt(arch_config.interleaveChunk(config), cooler_side.onEngine(config), chunk);
    return config.interleave_prefill_chunk;
}

/// Where the context a chunk is priced beside came from, which decides what the refusal can tell the user to lower.
pub const ContextSource = enum {
    flag,
    /// The model's `ctx_size` in model-settings.json.
    setting,
    pinned,
    auto,

    /// What names the source in a refusal.
    pub fn label(source: ContextSource) []const u8 {
        return switch (source) {
            .flag => "--ctx-size",
            .setting => "the model's ctx_size setting",
            .pinned => "the context this session advertised",
            .auto => "the auto context",
        };
    }
};

/// What a refusal's need counts: the arena the plans measure, or none, before the plans are recorded (a lower bound).
pub const RefusalNeed = enum { measured, at_least };

pub fn staticChunkRefusalLine(buf: []u8, min: u32, needed: u64, free: u64, context: ContextSource, need: RefusalNeed) []const u8 {
    const remedy = switch (context) {
        .flag => "lower --prefill-chunk-min or --ctx-size",
        .setting => "lower --prefill-chunk-min or the model's ctx_size setting",
        .auto => "lower --prefill-chunk-min",
        // The context a session advertised stays across its reloads: clients budget against it.
        .pinned => "the session keeps the context it advertised: free memory, or restart the server",
    };
    const at_least = if (need == .at_least) "at least " else "";
    return std.fmt.bufPrint(buf, "[prefill] the load cannot hold its narrowest prefill chunk: {d} rows need {s}{d} MB beside the context, and {d} MB is free; {s}", .{ min, at_least, bills_policy.mbUp(needed), free >> 20, remedy }) catch "[prefill] the load cannot hold its narrowest prefill chunk";
}

/// The widest chunk below `chosen`, down to the load's min, whose arena and request of `tokens` fit `budget` beside `held`
/// (the model bill less its arena): the rung that holds a context the seal's lines no longer hold at the chosen chunk.
/// Null when none does.
pub fn chunkHoldingContext(config: *const model_mod.ModelConfig, b: ChunkBounds, chosen: u32, tokens: u64, held: u64, budget: u64, arena: anytype) anyerror!?u32 {
    const kv = bills_policy.defaultKvBits(config);
    const can_alias = canTailAliasNow(config);
    const pref_cap = streamedPreferredChunkCapFor(config, b);
    const mount_room: ?u64 = if (config.static_ledger) |l| blk: {
        const r = l.open_mount_room orelse break :blk null;
        break :blk r -| config.kv_offload_slab_bytes;
    } else null;
    const base_chunk = tailAliasBaseChunk(b);
    var probed_base: ?u64 = null;
    var buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    for (staticChunkCandidates(b, &buf)) |c| {
        if (c >= chosen) continue;
        const a = if (c == base_chunk and probed_base != null)
            probed_base.?
        else
            try arena.of(c);
        if (c == base_chunk and probed_base == null) probed_base = a;
        const eff_a = if (canTailAliasChunk(can_alias, c, pref_cap, mount_room, a)) blk: {
            const base_a = probed_base orelse b2: {
                const v = try arena.of(base_chunk);
                probed_base = v;
                break :b2 v;
            };
            break :blk tailAliasedMeasuredArenaBytes(config, a, base_a);
        } else a;
        const t = ledgerTermsAt(config, kv, c).?;
        if (held +| eff_a +| t.at(tokens) <= budget) return c;
    }
    return null;
}

/// Pure static-bill ledger beside-load commitment given a pre-computed `arena_floor_bytes`
/// lower bound: bill margin + fixed held-restore-points host line + arena floor; 0 off the ledger.
pub fn ledgerBesideLoadBytesFor(config: *const model_mod.ModelConfig, arena_floor_bytes: u64) u64 {
    return if (ledgerArch(config)) bills_machine.billMarginBytes() +| bills_policy.heldPointsBill(config) +| arena_floor_bytes else 0;
}

/// Pure static-bill desired budget for an unbudgeted ledger load opening beside ready ledger donors,
/// given a pre-computed `arena_floor_bytes` lower bound.
pub fn ledgerDesiredBudgetFor(config: *const model_mod.ModelConfig, held_bytes: u64, arena_floor_bytes: u64) u64 {
    const fixed = expertStreamingPinnedContext(config);
    const ctx_tokens: u64 = if (fixed > 0) fixed else ledgerAutoWindow(config);
    const per_req = ledgerRequestBeforeLoad(config, ctx_tokens) orelse 0;
    return held_bytes +| ledgerBesideLoadBytesFor(config, arena_floor_bytes) +|
        @as(u64, @max(1, config.max_concurrent)) *| per_req;
}

/// Static-bill ledger warm request bill at `chunk`-row chunks; null for loads off the ledger.
pub fn ledgerWarmRequestBill(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?u64 {
    const t = ledgerTermsAt(config, kv_bits, chunk) orelse return null;
    return t.at(bills_policy.warmReach(config, chunk));
}

/// Test seam: false makes the load-time pin the width again.
pub var per_request_chunk_override: ?bool = null;

pub fn perRequestPrefillChunkEnabled(config: *const model_mod.ModelConfig) bool {
    if (!config.perRequestPrefillChunk()) return false;
    return per_request_chunk_override orelse true;
}

/// Test seam: false turns the per-chunk adaptive width off.
pub var adaptive_chunk_override: ?bool = null;

/// The per-chunk adaptive width: subordinate to the per-request gate, and only where the bounds leave the width a
/// choice: min == max pins it and turns widening off.
pub fn adaptivePrefillChunkEnabled(config: *const model_mod.ModelConfig) bool {
    // Arch first: the cheapest and most selective, and this runs once per chunk boundary.
    if (!config.perRequestPrefillChunk()) return false;
    if (!perRequestPrefillChunkEnabled(config)) return false;
    const b = chunkBoundsOf(config);
    if (b.min >= b.max) return false;
    return adaptive_chunk_override orelse true;
}

/// The narrowest width a request can step down to on the per-request ladder: its floor. Null where the width is pinned
/// (no ladder).
pub fn perRequestFloorWidth(config: *const model_mod.ModelConfig) ?u32 {
    if (!perRequestPrefillChunkEnabled(config)) return null;
    return chunkBoundsOf(config).min;
}

/// The prefill width the load-time clamp reserves for: the ladder floor on an arch that
/// re-bills its width per request (the load-time reserve is a promise to the first request
/// only). A given min raises that floor; ungated archs keep the sizer's rung.
pub fn clampReserveWidth(config: *const model_mod.ModelConfig, pinned_width: u32) u32 {
    return perRequestFloorWidth(config) orelse pinned_width;
}

/// The widest rung a request may take.
pub fn ladderTop(config: *const model_mod.ModelConfig) u32 {
    return chunkBoundsOf(config).max;
}

/// The width one ladder rung forwards at. `long_ctx_gated = false` asks what the rung would be
/// without the long-context gate, i.e. the width the load-time machine cap still bounds.
pub fn rungWidth(config: *const model_mod.ModelConfig, seq: u64, rung: u32, long_ctx_gated: bool) u64 {
    const b = chunkBoundsOf(config);
    return @min(
        @as(u64, prefill_plan.requestPrefillChunk(
            config.prefillScoreHeadDim(),
            config.num_attention_heads,
            @intCast(seq),
            config.has_sliding_window,
            config.isMoe(),
            long_ctx_gated,
            rung,
            checkpointStrideBase(config),
            b.max_given,
        )),
        @as(u64, std.math.maxInt(u32)),
    );
}

/// The width a ladder rung actually forwards at for this prompt.
pub fn widthForRung(cfg: *const model_mod.ModelConfig, seq: u64, rung: u32) u32 {
    return @intCast(rungWidth(cfg, seq, rung, cfg.longCtxGated()));
}

/// The widest width a served request's ladder forwards at a short prompt: the model's max, bounded as a request's rung
/// is. A load's served warm takes this width, not the global default.
pub fn widestServedRung(config: *const model_mod.ModelConfig) u32 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    return @intCast(rungWidth(config, 1, chunkBoundsOf(config).max, config.longCtxGated()));
}

/// The width the max-context search prices a context at: the per-request floor, else the load's pin, else the max.
pub fn sushiContextWidth(config: *const model_mod.ModelConfig, context: u32) u64 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    const b = chunkBoundsOf(config);
    const rung: u32 = perRequestFloorWidth(config) orelse
        (if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else b.max);
    return rungWidth(config, context, rung, config.longCtxGated());
}

/// The widest forward a request of `seq` tokens, `matched` of them restored, runs at `chunk` (`prefill_plan.widestForward`:
/// the chunk loop's own cut, a tail it absorbs included), never under the chunk: the rows every forward-width term of
/// its bill prices.
pub fn requestForwardRows(config: *const model_mod.ModelConfig, seq: u64, chunk: u64, matched: u64) u64 {
    // A fixed chunk merges no tail (`prefill_plan.chunkEndFor`).
    if (config.static_prefill_chunk != 0) return @min(chunk, @max(seq, 1));
    const widest = prefill_plan.widestForward(@intCast(seq -| matched -| 1), @intCast(@max(chunk, 1)), adaptivePrefillChunkEnabled(config));
    return @max(@min(chunk, @max(seq, 1)), widest);
}

/// What a prefill's checkpoint stride covers at `chunk`: the chunk and the load's hold grid (`checkpointStrideBase`,
/// `model_load.ssdHoldStride`), so a chunk narrower than the grid neither splits on its own boundaries nor takes a
/// point the SSD tier would hold off its grid. Only a per-request loop that cannot widen (`widens` false) strides at
/// its chunk alone.
pub fn walkStrideBase(config: *const model_mod.ModelConfig, chunk: usize, widens: bool) usize {
    if (perRequestPrefillChunkEnabled(config) and !widens) return chunk;
    return @max(chunk, checkpointStrideBase(config));
}

/// The stride a prefill at `chunk` walks and checkpoints at from the launch's `stride` (`Generator.PrefillJob`), which
/// every bill of its checkpoints mirrors; 0 when it takes none.
pub fn walkStride(config: *const model_mod.ModelConfig, stride: usize, chunk: u64) u64 {
    return prefill_plan.effectiveSsmCheckpointStride(stride, walkStrideBase(config, @intCast(chunk), adaptivePrefillChunkEnabled(config)));
}

/// Bytes of SSM checkpoints a prefill is still holding at its last chunk (~1.9 GB on a 36-layer
/// GDN trunk, billed at zero before #353). Mirrors the prefill loop's stride. `matched` is the
/// restored prefix: a warm prefill captures only over `seq - matched` (the entry's own
/// checkpoints are already resident and merged, never re-allocated).
pub fn retainedSsmCheckpointBytes(config: *const model_mod.ModelConfig, seq: u64, matched: u64, chunk: u64) u64 {
    const per_cp = config.ssmCheckpointBytes() +| config.pleCheckpointBytes();
    const launch_stride = bills_policy.launchCheckpointStride(config);
    if (per_cp == 0 or launch_stride == 0) return 0;
    if (bills_policy.billingOf(config).retained_checkpoints) |f| if (f(config, seq, matched)) |bytes| return bytes;
    const stride: u64 = walkStride(config, launch_stride, chunk);
    if (stride == 0) return 0;
    // Stride-aligned capture positions in `(matched, seq]` plus the always-on end-of-prompt
    // snapshot, the only capture a warm append shorter than one stride makes.
    const span: u64 = seq -| @min(matched, seq);
    var n: u64 = seq / stride -| @min(matched, seq) / stride;
    if (prefill_plan.endSnapshotTaken(@intCast(span), matched > 0, prefill_plan.SSM_SNAPSHOT_BACKOFF)) n += 1;
    if (launch_state.ssm_checkpoint_max > 0) n = @min(n, launch_state.ssm_checkpoint_max);
    if (bills_policy.ssmResidentCap(config)) |cap| n = @min(n, cap);
    return n *| per_cp;
}
