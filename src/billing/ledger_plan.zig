//! Static-bill / ledger load sizing, context resolution, request billing, and chunk planner
//! (MLX-free, host tier). Rank 4 leaf in the bills DAG: imports only `ledger.zig`, `machine.zig`,
//! and `policy.zig` (never `budget.zig`, `static_bill.zig`, or `root.zig`).
const std = @import("std");
const runtime_cells = @import("../runtime_cells.zig");
const arch_config = @import("../arch/config.zig");
const settings_resolve = @import("../settings_resolve.zig");
const cooler_side = @import("../cooler_side.zig");
const model_mod = @import("../model.zig");
const model_settings = @import("../model_settings.zig");
const log = @import("../log.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const metrics = @import("../status.zig");
const mtp_plan = @import("../mtp_plan.zig");
const ledger_mod = @import("ledger.zig");
const prefill_plan = @import("../prefill_plan.zig");
const launch_state = @import("../runtime_state.zig");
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
    const verify_drafts: u64 = if (@import("../arch/handle.zig").verifyRowsMax(config)) |rows| @as(u64, rows - 1) else @import("../mtp_depth_bounds.zig").MAX_DEPTH;
    const warm: u64 = bills_policy.warmReach(config, chunk_cap) +| verify_drafts +| 1;
    const two_chunks: u64 = if (chunk_cap > 0) 2 *| chunk_cap +| 128 else 0;
    return @intCast(@min(@as(u64, cap), @max(@as(u64, manual), @max(warm, two_chunks))));
}

/// Coarse power-of-2 buckets for budget-bounded `planReachForRoom` to keep disk plan-envelope cache hit rates high.
pub const plan_reach_buckets = [_]u64{ 64 << 10, 128 << 10, 256 << 10, 512 << 10, 1 << 20 };

/// Open-time ledger room stamped by `openLedger` before `planRecord`; null outside `openLedger` or in unit tests.
pub fn openLedgerRoom(config: *const model_mod.ModelConfig) ?u64 {
    const l = config.static_ledger orelse return null;
    return l.openRoom();
}

/// Budget-bounded, coarse-bucketed plan reach when `openLedger` knows `room` before `planRecord`:
/// - Leaves manual `--ctx-size`, `model-settings.json ctx_size`, session-pinned `pinned_context`, off-ledger loads,
///   and `room == null` 100% unchanged (`planReach(config)`).
/// - Otherwise computes the exact mathematical upper bound on sealed context `max_ctx = contextFor(room, terms, window)`
///   (taking the max over `b.min` and `chunk_cap`), clamps to `[max(warm_reach, 2 * chunk_cap + 128), window]`, and
///   rounds UP to coarse buckets (`64K, 128K, 256K, 512K, 1M`), capped at `window`.
/// - Guarantees zero `WideFull` because `sealed_fits = contextFor(room - arena, chosen_terms, window) <= max_ctx <= reach`,
///   while leaving 256 GB+ 1M loads 100% unchanged and reclaiming 1M-only scratch on tight budgets.
pub fn planReachForRoom(config: *const model_mod.ModelConfig, room: ?u64) u32 {
    const base = planReach(config);
    const r = room orelse return base;
    if (!ledgerArch(config)) return base;
    if (bills_policy.manualContext(config) > 0 or config.pinned_context > 0) return base;
    const window = ledgerWindow(config);
    if (window == 0) return base;
    const b = switch (settings_resolve.chunkBounds(config)) {
        .bounds => |bounds| bounds,
        .refused => return base,
    };
    const chunk_cap: u64 = effectiveLedgerChunkMax(config, b);
    const kv = bills_policy.defaultKvBits(config);
    const narrow_terms = ledgerTermsAt(config, kv, b.min) orelse return base;
    const wide_terms = ledgerTermsAt(config, kv, chunk_cap) orelse narrow_terms;
    const max_ctx: u64 = @max(
        ledger_mod.contextFor(r, narrow_terms, window),
        ledger_mod.contextFor(r, wide_terms, window),
    );
    const verify_drafts: u64 = if (@import("../arch/handle.zig").verifyRowsMax(config)) |rows| @as(u64, rows - 1) else @import("../mtp_depth_bounds.zig").MAX_DEPTH;
    const warm_floor: u64 = @max(
        bills_policy.warmReach(config, chunk_cap) +| verify_drafts +| 1,
        bills_policy.warmLongestPrompt(config, chunk_cap) +| bills_policy.WARM_REPLY_TOKENS,
    );
    const two_chunks: u64 = if (chunk_cap > 0) 2 *| chunk_cap +| 128 else 0;
    const floor: u64 = @max(warm_floor, two_chunks);
    const need: u64 = @min(@as(u64, window), @max(max_ctx, floor));
    var bucketed: u64 = window;
    for (plan_reach_buckets) |bk| {
        if (need <= bk) {
            bucketed = @min(bk, @as(u64, window));
            break;
        }
    }
    return @intCast(bucketed);
}

/// Effective recording reach for Cooler `planRecord` implementations: guarantees room for
/// `planReachForRoom(config, room)`, the load's served warm (`warmLongestPrompt + WARM_REPLY_TOKENS`), and a
/// two-chunk prefill (`2 * chunk_cap + 128`) even on small-context fixtures whose `max_pos` is smaller.
pub fn recordReachForRoom(config: *const model_mod.ModelConfig, room: ?u64) usize {
    const chunk_cap: usize = @intCast(effectiveLedgerChunkMax(config, chunkBoundsOf(config)));
    const warm_reach: usize = @intCast(bills_policy.warmLongestPrompt(config, chunk_cap) +| bills_policy.WARM_REPLY_TOKENS);
    return @max(@as(usize, planReachForRoom(config, room)), @max(warm_reach, 2 * chunk_cap + 128));
}

/// Effective recording reach for Cooler `planRecord` implementations without an open-ledger room bound.
pub fn recordReach(config: *const model_mod.ModelConfig) usize {
    return recordReachForRoom(config, null);
}

/// Explicit or session-pinned context for a resident-budgeted load:
/// `--ctx-size`, else `model-settings.json` `ctx_size`, else `pinned_context` (D89). 0 when unpinned.
pub fn expertStreamingPinnedContext(config: *const model_mod.ModelConfig) u32 {
    const manual = bills_policy.manualContext(config);
    if (manual > 0) return manual;
    return config.pinned_context;
}

/// Pure `BillingEnv` variant of `expertStreamingPinnedContext`.
pub fn expertStreamingPinnedContextEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u32 {
    const manual = bills_policy.manualContextEnv(config, env);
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

/// Pure `BillingEnv` variant of `expertStreamingPlannedSeq`.
pub fn expertStreamingPlannedSeqEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u64 {
    const pinned = expertStreamingPinnedContextEnv(config, env);
    if (pinned > 0) return pinned;
    if (config.expert_resident) {
        const min_chunk: u32 = switch (settings_resolve.chunkBoundsWith(config, env.resolve_env)) {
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
    return formatChunkBoundsPick(buf, config, settings_resolve.chunkBounds(config));
}

/// Pure `BillingEnv` variant of `prefillChunkBounds`.
pub fn prefillChunkBoundsEnv(buf: []u8, config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) ChunkBoundsPick {
    return formatChunkBoundsPick(buf, config, settings_resolve.chunkBoundsWith(config, env.resolve_env));
}

fn formatChunkBoundsPick(buf: []u8, config: *const model_mod.ModelConfig, pick: settings_resolve.BoundsPick) ChunkBoundsPick {
    return switch (pick) {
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

/// Pure `BillingEnv` variant of `chunkBoundsOf`.
pub fn chunkBoundsOfEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) ChunkBounds {
    return switch (settings_resolve.chunkBoundsWith(config, env.resolve_env)) {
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

/// Pure `BillingEnv` variant of `checkpointStrideBase`.
pub fn checkpointStrideBaseEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u32 {
    const b = chunkBoundsOfEnv(config, env);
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

/// Whether `config`'s arch bills only on its ledger (its bill answers `ledgerTerms` and this checkpoint format has no
/// Cooler gap). A load of it that warms is on the ledger (`static_bill.onLedger`), whose arena its forwards run in
/// under no pool cap; before its load a request is priced by the closed-form terms (D105); a load of it that serves
/// no request (`sushi kld`) runs uncapped.
pub fn ledgerArch(config: *const model_mod.ModelConfig) bool {
    return arch_config.hasLedgerTerms(config) and cooler_side.formatGap(config) == null;
}

/// A load on the ledger: what its requests hold at `chunk` (the arch's `ledgerTerms`); null for any other.
pub fn ledgerTermsAt(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?ledger_mod.RequestTerms {
    if (!ledgerArch(config)) return null;
    return if (bills_policy.billingOf(config).ledger_terms) |f| f(config, kv_bits, chunk) else null;
}

/// Pure `BillingEnv` variant of `ledgerTermsAt` (zero process-global reads).
pub fn ledgerTermsAtEnv(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, env: bills_policy.BillingEnv) ?ledger_mod.RequestTerms {
    if (!ledgerArch(config)) return null;
    const bt = bills_policy.billingOf(config);
    if (bt.ledger_terms_env) |f| return f(config, kv_bits, chunk, env.termsEnv());
    return if (bt.ledger_terms) |f| f(config, kv_bits, chunk) else null;
}

/// What a request reaching `reach` tokens bills before its load, for an arch on the ledger (D105): its closed-form terms
/// at the chunk the load fixed, else the widest it may fix (`staticChunkMax`), and at the load's KV width (D103). Every
/// pre-load estimate of such an arch returns from this one price: its forwards run in the arena its ledger sizes with
/// the chunk, which narrows the chunk or refuses the load by name where none fits. Null for an arch off the ledger.
pub fn ledgerRequestBeforeLoad(config: *const model_mod.ModelConfig, reach: u64) ?u64 {
    return (ledgerTermsAt(config, bills_policy.defaultKvBits(config), chunkBeforeLoad(config)) orelse return null).at(reach);
}

/// Pure `BillingEnv` variant of `ledgerRequestBeforeLoad`.
pub fn ledgerRequestBeforeLoadEnv(config: *const model_mod.ModelConfig, reach: u64, env: bills_policy.BillingEnv) ?u64 {
    return (ledgerTermsAtEnv(config, bills_policy.defaultKvBitsEnv(config, env), chunkBeforeLoadEnv(config, env), env) orelse return null).at(reach);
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

/// Pure `BillingEnv` variant of `chunkBeforeLoad`.
pub fn chunkBeforeLoadEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u64 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    const arch_max = arch_config.staticChunkMax(config);
    switch (settings_resolve.chunkBoundsWith(config, env.resolve_env)) {
        .bounds => |b| {
            if (config.expert_resident and expertStreamingPinnedContextEnv(config, env) == 0) return b.min;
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

/// Pure `BillingEnv` variant of `ledgerWindow`.
pub fn ledgerWindowEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u32 {
    const cap = config.contextCap();
    const auto = ledgerAutoWindow(config);
    const fixed = expertStreamingPinnedContextEnv(config, env);
    if (fixed > auto) return if (cap > 0) @min(cap, fixed) else fixed;
    return auto;
}

pub const LedgerContext = struct { tokens: u32, source: ContextSource };

/// The context a load on the ledger serves, beside lines that hold `fits` tokens (`ledger.contextFor` over the room its
/// model bill leaves, computed once by the caller): `--ctx-size`, else the model's `ctx_size` setting, else the context a
/// session pinned, else `fits`.
pub fn ledgerContext(config: *const model_mod.ModelConfig, fits: u32) LedgerContext {
    const manual = model_settings.contextPick(launch_state.shared().server_config.max_context_size, config.overrides.ctx);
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
/// Returns false for resident loads, non-aliasing archs (Qwen4, FP4 DSv4.1), and zero-borrow configs.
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
///   (catching `unseen == 0` siblings) or another ready Cooler model, using `tryLock` so a contended
///   caller never deadlocks.
fn otherModelHoldsSharedArena(config: *const model_mod.ModelConfig) bool {
    if (ledger_mod.unseenBeside(config.static_ledger) != 0) return true;
    if (config.static_ledger == null) {
        if (comptime !@import("build_options").host_tier) {
            if (gpu_mem.engineHeld().arena != 0) return true;
        }
    }
    if (launch_state.otherReadyArenaHoldsShared(config)) return true;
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
        if (!l.openSoleArena()) return false;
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
        l.openMountRoom()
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
    config.interleave_prefill_chunk = @import("../sched_policy.zig").interleaveChunkAt(arch_config.interleaveChunk(config), true, chunk);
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
        const r = l.openMountRoom() orelse break :blk null;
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
/// lower bound: bill margin + fixed held-restore-points host line + deterministic host runtime overhead +
/// arena floor; 0 off the ledger. Engram host RAM is already included in `W` (`packFromGeometry` via
/// `admission.residentExtra`) so it is NOT added again here.
pub fn ledgerBesideLoadBytesFor(config: *const model_mod.ModelConfig, arena_floor_bytes: u64) u64 {
    return if (ledgerArch(config))
        bills_machine.billMarginBytes() +| bills_policy.heldPointsBill(config) +| bills_policy.hostOverheadBytes(config) +| arena_floor_bytes
    else
        0;
}

/// Pure `BillingEnv` variant of `ledgerBesideLoadBytesFor` (reads `env.margin_bytes` instead of process globals).
pub fn ledgerBesideLoadBytesForEnv(config: *const model_mod.ModelConfig, arena_floor_bytes: u64, env: bills_policy.BillingEnv) u64 {
    return if (ledgerArch(config))
        env.margin_bytes +| bills_policy.heldPointsBillEnv(config, env) +| bills_policy.hostOverheadBytes(config) +| arena_floor_bytes
    else
        0;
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

pub const SharedState = runtime_cells.BillingLedgerPlanState;
pub const state_cell = runtime_cells.billing_ledger_plan_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn perRequestPrefillChunkEnabled(config: *const model_mod.ModelConfig) bool {
    if (!config.perRequestPrefillChunk()) return false;
    return shared().per_request_chunk_override orelse true;
}

/// The per-chunk adaptive width: subordinate to the per-request gate, and only where the bounds leave the width a
/// choice: min == max pins it and turns widening off.
pub fn adaptivePrefillChunkEnabled(config: *const model_mod.ModelConfig) bool {
    // Arch first: the cheapest and most selective, and this runs once per chunk boundary.
    if (!config.perRequestPrefillChunk()) return false;
    if (!perRequestPrefillChunkEnabled(config)) return false;
    const b = chunkBoundsOf(config);
    if (b.min >= b.max) return false;
    return shared().adaptive_chunk_override orelse true;
}

/// Pure `BillingEnv` variant of `adaptivePrefillChunkEnabled`.
fn adaptivePrefillChunkEnabledEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) bool {
    if (!config.perRequestPrefillChunk()) return false;
    if (!perRequestPrefillChunkEnabled(config)) return false;
    const b = chunkBoundsOfEnv(config, env);
    if (b.min >= b.max) return false;
    return shared().adaptive_chunk_override orelse true;
}

/// The narrowest width a request can step down to on the per-request ladder: its floor. Null where the width is pinned
/// (no ladder).
pub fn perRequestFloorWidth(config: *const model_mod.ModelConfig) ?u32 {
    if (!perRequestPrefillChunkEnabled(config)) return null;
    return chunkBoundsOf(config).min;
}

/// Pure `BillingEnv` variant of `perRequestFloorWidth`.
pub fn perRequestFloorWidthEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) ?u32 {
    if (!perRequestPrefillChunkEnabled(config)) return null;
    return chunkBoundsOfEnv(config, env).min;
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

fn rungWidthEnv(config: *const model_mod.ModelConfig, seq: u64, rung: u32, long_ctx_gated: bool, env: bills_policy.BillingEnv) u64 {
    const b = chunkBoundsOfEnv(config, env);
    return @min(
        @as(u64, prefill_plan.requestPrefillChunk(
            config.prefillScoreHeadDim(),
            config.num_attention_heads,
            @intCast(seq),
            config.has_sliding_window,
            config.isMoe(),
            long_ctx_gated,
            rung,
            checkpointStrideBaseEnv(config, env),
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

fn sushiContextWidthEnv(config: *const model_mod.ModelConfig, context: u32, env: bills_policy.BillingEnv) u64 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    const b = chunkBoundsOfEnv(config, env);
    const rung: u32 = perRequestFloorWidthEnv(config, env) orelse
        (if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else b.max);
    return rungWidthEnv(config, context, rung, config.longCtxGated(), env);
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

fn requestForwardRowsEnv(config: *const model_mod.ModelConfig, seq: u64, chunk: u64, matched: u64, env: bills_policy.BillingEnv) u64 {
    if (config.static_prefill_chunk != 0) return @min(chunk, @max(seq, 1));
    const widest = prefill_plan.widestForward(@intCast(seq -| matched -| 1), @intCast(@max(chunk, 1)), adaptivePrefillChunkEnabledEnv(config, env));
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
    if (launch_state.shared().ssm_checkpoint_max > 0) n = @min(n, launch_state.shared().ssm_checkpoint_max);
    if (bills_policy.ssmResidentCap(config)) |cap| n = @min(n, cap);
    return n *| per_cp;
}

// ── Context Resolution & Memory-Sized Context ──

pub fn autoContextFor(config: *const model_mod.ModelConfig) u32 {
    if (bills_policy.billedAutoContext(config)) return bills_policy.billedAdvertisedContext(config, computeMemoryContext(config));
    return bills_policy.autoContextFrom(computeMemoryContext(config), config.contextCap(), config.defaultContext());
}

pub fn getEffectiveContextLength(config: *const model_mod.ModelConfig) u32 {
    if (bills_policy.manualContext(config) > 0) return bills_policy.manualContext(config);
    if (config.pinned_context > 0) return config.pinned_context;
    return autoContextFor(config);
}

fn getEffectiveContextLengthEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u32 {
    const manual = bills_policy.manualContextEnv(config, env);
    if (manual > 0) return manual;
    if (config.pinned_context > 0) return config.pinned_context;
    return if (config.defaultContext() > 0) config.defaultContext() else config.contextCap();
}

/// The largest context this model's per-token footprint fits under the ceiling now, ignoring the
/// checkpoint's own maximum.
pub fn computeMemoryContext(config: *const model_mod.ModelConfig) u32 {
    const active_mem: usize = gpu_mem.activeBytes();
    return memoryContextAt(config, bills_policy.liveCeiling(config, active_mem), bills_machine.promisedActive(active_mem, config));
}

/// `computeMemoryContext` at one reading of the ceiling and active memory.
pub fn memoryContextAt(config: *const model_mod.ModelConfig, ceiling: u64, active_mem: u64) u32 {
    const chunk: u64 = if (config.static_prefill_chunk != 0) config.static_prefill_chunk else blk: {
        const b = chunkBoundsOf(config);
        break :blk @intCast(prefill_plan.effectivePrefillChunk(
            config.prefillScoreHeadDim(),
            config.num_attention_heads,
            0,
            config.has_sliding_window,
            config.isMoe(),
            config.longCtxGated(),
            config.pinned_prefill_chunk,
            checkpointStrideBase(config),
            b.max_given,
        ));
    };
    return memoryContextAtChunk(config, bills_policy.defaultKvBits(config), ceiling, active_mem, chunk);
}

/// `memoryContextAt` for a given prefill width, before the checkpoint's position cap.
pub fn memoryContextAtChunk(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u64) u32 {
    if (config.num_attention_heads == 0) return 16384;
    if (config.static_ledger) |l| if (ledgerArch(config)) return l.context.load(.acquire);
    if (config.longCtxGated()) {
        return maxSushiContextAtWidth(config, kv_bits, bills_policy.contextBudget(config, ceiling, active_mem), null, .{ .mtp_on = bills_policy.mtpHeadDefaultOn(config) });
    }
    if (bills_policy.billingOf(config).request_bill_context_upper) |f| if (f(config)) |upper| {
        return maxSushiContextUpTo(config, upper, kv_bits, bills_policy.contextBudget(config, ceiling, active_mem), chunk, .{});
    };
    if (bills_policy.billingOf(config).memory_context) |f| if (f(config, kv_bits, ceiling, active_mem, chunk)) |ctx| return ctx;
    const per_tok: u64 = bills_policy.sessionBytesPerToken(config, kv_bits);
    return bills_policy.safeContextForBudget(
        ceiling,
        active_mem,
        bills_policy.ctxCacheShare(ceiling, active_mem, bills_policy.ctxSizingCacheReserve(config)) +| bills_policy.prefillTransientReserve(config, kv_bits, chunk),
        per_tok,
        0,
    );
}

/// Pure `BillingEnv` variant of `memoryContextAtChunk`.
pub fn memoryContextAtChunkEnv(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u64, env: bills_policy.BillingEnv) u32 {
    if (config.num_attention_heads == 0) return 16384;
    if (config.static_ledger) |l| if (ledgerArch(config)) return l.context.load(.acquire);
    if (config.longCtxGated()) {
        return maxSushiContextAtWidthEnv(config, kv_bits, bills_policy.contextBudgetEnv(config, ceiling, active_mem, env), null, .{ .mtp_on = bills_policy.mtpHeadDefaultOnEnv(config, env) }, env);
    }
    if (bills_policy.billingOf(config).request_bill_context_upper) |f| if (f(config)) |upper| {
        return maxSushiContextUpToEnv(config, upper, kv_bits, bills_policy.contextBudgetEnv(config, ceiling, active_mem, env), chunk, .{}, env);
    };
    if (bills_policy.billingOf(config).memory_context) |f| if (f(config, kv_bits, ceiling, active_mem, chunk)) |ctx| return ctx;
    const per_tok: u64 = bills_policy.sessionBytesPerTokenEnv(config, kv_bits, env);
    return bills_policy.safeContextForBudget(
        ceiling,
        active_mem,
        bills_policy.ctxCacheShare(ceiling, active_mem, bills_policy.ctxSizingCacheReserveEnv(config, env)) +| bills_policy.prefillTransientReserveEnv(config, kv_bits, chunk, env),
        per_tok,
        0,
    );
}

pub fn advertisedContextAt(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u64) u32 {
    return bills_policy.autoContextFrom(memoryContextAtChunk(config, kv_bits, ceiling, active_mem, chunk), config.contextCap(), config.defaultContext());
}

/// Pure `BillingEnv` variant of `advertisedContextAt`.
pub fn advertisedContextAtEnv(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u64, env: bills_policy.BillingEnv) u32 {
    return bills_policy.autoContextFrom(memoryContextAtChunkEnv(config, kv_bits, ceiling, active_mem, chunk, env), config.contextCap(), config.defaultContext());
}

/// The widest rung, at most `width`, that advertises the same auto context as the narrowest.
pub fn contextNeutralChunk(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, width: u32) u32 {
    const narrowest = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    const floor = advertisedContextAt(config, kv_bits, ceiling, active_mem, narrowest);
    for (bills_policy.PREFILL_CHUNK_LADDER) |chunk| {
        if (chunk > width) continue;
        if (advertisedContextAt(config, kv_bits, ceiling, active_mem, chunk) >= floor) return chunk;
    }
    return narrowest;
}

/// Pure `BillingEnv` variant of `contextNeutralChunk`.
pub fn contextNeutralChunkEnv(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, width: u32, env: bills_policy.BillingEnv) u32 {
    const narrowest = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    const floor = advertisedContextAtEnv(config, kv_bits, ceiling, active_mem, narrowest, env);
    for (bills_policy.PREFILL_CHUNK_LADDER) |chunk| {
        if (chunk > width) continue;
        if (advertisedContextAtEnv(config, kv_bits, ceiling, active_mem, chunk, env) >= floor) return chunk;
    }
    return narrowest;
}

/// PURE: the widest prefill chunk this machine can afford for this model.
pub fn resolvePrefillChunk(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
) u32 {
    if (bills_policy.billingOf(config).neutral_chunk_width) |f| if (f(config)) |width| return contextNeutralChunk(config, kv_bits, ceiling, active_mem, width);
    const top: u32 = switch (settings_resolve.chunkBounds(config)) {
        .bounds => |b| if (b.max_given) b.max else settings_resolve.chunk_rung_top,
        .refused => settings_resolve.chunk_rung_top,
    };
    const cap: u64 = bills_policy.prefillChunkCap(config, ceiling, active_mem, ctx_kv_bytes, hot_cache_ask);
    for (bills_policy.PREFILL_CHUNK_LADDER) |chunk| {
        if (chunk > top) continue;
        if (bills_policy.prefillTransientReserve(config, kv_bits, chunk) <= cap) return chunk;
    }
    return bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
}

/// Pure `BillingEnv` variant of `resolvePrefillChunk`.
pub fn resolvePrefillChunkEnv(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
    env: bills_policy.BillingEnv,
) u32 {
    const bt = bills_policy.billingOf(config);
    if (bt.neutral_chunk_width_env) |f| {
        if (f(config, env.resolve_env.prefill_chunk_max, env.resolve_env.prefill_chunk_min)) |width|
            return contextNeutralChunkEnv(config, kv_bits, ceiling, active_mem, width, env);
    } else if (bt.neutral_chunk_width) |f| {
        if (f(config)) |width| return contextNeutralChunkEnv(config, kv_bits, ceiling, active_mem, width, env);
    }
    const top: u32 = switch (settings_resolve.chunkBoundsWith(config, env.resolve_env)) {
        .bounds => |b| if (b.max_given) b.max else settings_resolve.chunk_rung_top,
        .refused => settings_resolve.chunk_rung_top,
    };
    const cap: u64 = bills_policy.prefillChunkCap(config, ceiling, active_mem, ctx_kv_bytes, hot_cache_ask);
    for (bills_policy.PREFILL_CHUNK_LADDER) |chunk| {
        if (chunk > top) continue;
        if (bills_policy.prefillTransientReserveEnv(config, kv_bits, chunk, env) <= cap) return chunk;
    }
    return bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
}

/// The chunk this model is billed at, and therefore runs at (`chunk_override` 0 = none).
pub fn billedPrefillChunk(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
    chunk_override: u32,
) u32 {
    if (chunk_override > 0) return chunk_override;
    return resolvePrefillChunk(config, kv_bits, ceiling, active_mem, ctx_kv_bytes, hot_cache_ask);
}

/// Pure `BillingEnv` variant of `billedPrefillChunk`.
pub fn billedPrefillChunkEnv(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
    chunk_override: u32,
    env: bills_policy.BillingEnv,
) u32 {
    if (chunk_override > 0) return chunk_override;
    return resolvePrefillChunkEnv(config, kv_bits, ceiling, active_mem, ctx_kv_bytes, hot_cache_ask, env);
}

/// The context KV the chunk sizer must leave standing under an explicit `--ctx-size` (0 while auto).
pub fn sizerCtxKvBytes(config: *const model_mod.ModelConfig, kv_bits: u64) u64 {
    if (bills_policy.manualContext(config) == 0) return 0;
    return bills_policy.sessionBytesPerToken(config, kv_bits) *| bills_policy.manualContext(config) +| bills_policy.slotRingBytes(config, kv_bits);
}

/// Pure `BillingEnv` variant of `sizerCtxKvBytes`.
pub fn sizerCtxKvBytesEnv(config: *const model_mod.ModelConfig, kv_bits: u64, env: bills_policy.BillingEnv) u64 {
    const manual = bills_policy.manualContextEnv(config, env);
    if (manual == 0) return 0;
    return bills_policy.sessionBytesPerTokenEnv(config, kv_bits, env) *| manual +| bills_policy.slotRingBytes(config, kv_bits);
}

/// The sizer's width for this model right now, without pinning it.
pub fn sizerPrefillChunkNow(config: *const model_mod.ModelConfig) u32 {
    const active_now: usize = gpu_mem.activeBytes();
    const ceiling = bills_policy.liveCeiling(config, active_now);
    const active_mem: usize = bills_machine.promisedActive(active_now, config);
    const kv_bits: u64 = bills_policy.defaultKvBits(config);
    const hot_cache_ask = if (config.longCtxGated()) bills_policy.resolvedPrefixCacheMemFor(config) else bills_policy.legacyPrefixCacheAsk(config);
    return billedPrefillChunk(config, kv_bits, ceiling, active_mem, sizerCtxKvBytes(config, kv_bits), hot_cache_ask, 0);
}

/// Freeze this model's prefill chunk at load, from live memory. Idempotent.
pub fn pinPrefillChunk(config: *model_mod.ModelConfig) u32 {
    if (config.pinned_prefill_chunk == 0) {
        const active_now: usize = gpu_mem.activeBytes();
        const ceiling = bills_policy.liveCeiling(config, active_now);
        const active_mem: usize = bills_machine.promisedActive(active_now, config);
        const kv_bits: u64 = bills_policy.defaultKvBits(config);
        const hot_cache_ask = if (config.longCtxGated()) bills_policy.resolvedPrefixCacheMemFor(config) else bills_policy.legacyPrefixCacheAsk(config);
        const b = chunkBoundsOf(config);
        const sized = billedPrefillChunk(
            config,
            kv_bits,
            ceiling,
            active_mem,
            sizerCtxKvBytes(config, kv_bits),
            hot_cache_ask,
            0,
        );
        config.pinned_prefill_chunk = switch (loadChunkWithin(b, sized)) {
            .chunk => |c| c,
            .refused => |r| r.min,
        };
        {
            const cache_mem: usize = gpu_mem.cacheBytes();
            log.debug("[prefill] pinned {d}: ceiling {d} MB, active {d} MB, cache {d} MB, system available {d} MB, working set {d} MB\n", .{
                config.pinned_prefill_chunk,
                ceiling >> 20,
                active_mem >> 20,
                cache_mem >> 20,
                metrics.getAvailableMemBytes() >> 20,
                bills_machine.ceilingNow().working_set >> 20,
            });
        }
        if (config.longCtxGated() and !b.max_given) {
            const share_only = resolvePrefillChunk(config, kv_bits, ceiling, active_mem, 0, hot_cache_ask);
            if (share_only > config.pinned_prefill_chunk) {
                log.info("[prefill] chunk {d} (ctx bar: the --ctx-size KV bill; share-only would allow {d})\n", .{ config.pinned_prefill_chunk, share_only });
            }
        }
        if (b.raised_by_min) log.info("[prefill] the given prefill chunk min {d} is above the model's default max {d}: the max is {d}\n", .{ b.min, settings_resolve.defaultChunkMax(config), b.max });
        var buf: [256]u8 = undefined;
        if (prefillChunkLoadLine(&buf, config, config.pinned_prefill_chunk, b.max)) |line| log.info("{s}", .{line});
        const beside = fixInterleaveChunk(config, config.pinned_prefill_chunk);
        if (beside != 0 and beside < config.pinned_prefill_chunk) log.info("[prefill] a chunk beside a decoding request runs {d} rows\n", .{beside});
    }
    return config.pinned_prefill_chunk;
}

/// The load line for the frozen width, null when there is nothing to say.
pub fn prefillChunkLoadLine(buf: []u8, config: *const model_mod.ModelConfig, pinned: u32, max: u32) ?[]const u8 {
    if (perRequestPrefillChunkEnabled(config)) {
        const widest = widestServedRung(config);
        return std.fmt.bufPrint(buf, "Prefill chunk: per request, up to {d} at a short prompt (the widest rung each request's bill admits); load-time fallback {d}\n", .{ widest, pinned }) catch null;
    }
    if (bills_policy.billingOf(config).prefill_chunk_load_line) |f| if (f(config, buf, pinned, @as(usize, max))) |line| return line;
    if (pinned >= max) return null;
    return std.fmt.bufPrint(buf, "Prefill chunk: {d} tokens (memory-sized down from {d}; --prefill-chunk-max sets the most)\n", .{ pinned, max }) catch null;
}

pub fn planHotCache(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_weights: u64,
    ctx_tokens: u64,
    sizer_ctx_kv: u64,
    requested: u64,
    chunk_override: u32,
) bills_policy.HotCachePlan {
    const chunk = billedPrefillChunk(config, kv_bits, ceiling, active_weights, sizer_ctx_kv, requested, chunk_override);
    const reserve_chunk = clampReserveWidth(config, chunk);
    const reserve = bills_policy.prefillTransientReserve(config, kv_bits, reserve_chunk);
    const ctx_kv: u64 = bills_policy.sessionBytesPerToken(config, kv_bits) *| ctx_tokens +| bills_policy.slotRingBytes(config, kv_bits);
    return .{
        .chunk = chunk,
        .reserve_chunk = reserve_chunk,
        .reserve = reserve,
        .ctx_kv = ctx_kv,
        .budget = bills_policy.clampedPrefixCacheMem(requested, ceiling, active_weights, ctx_kv, reserve),
    };
}

pub fn ssdFirstSessionTokensNow(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u32) u32 {
    if (bills_policy.billedAutoContext(config)) return bills_policy.billedAdvertisedContext(config, memoryContextAtChunk(config, kv_bits, ceiling, active_mem, chunk));
    return bills_policy.resolvedContextForLoad(
        bills_policy.manualContext(config),
        config.pinned_context,
        ceiling,
        active_mem,
        bills_policy.ctxCacheShare(ceiling, active_mem, bills_policy.ctxSizingCacheReserve(config)),
        bills_policy.prefillTransientReserve(config, kv_bits, chunk),
        bills_policy.sessionBytesPerToken(config, kv_bits),
        config.contextCap(),
        config.defaultContext(),
    );
}

pub fn ssdFirstSessionKvBytes(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u32) u64 {
    return bills_policy.sessionBytesPerToken(config, kv_bits) *|
        ssdFirstSessionTokensNow(config, kv_bits, ceiling, active_mem, chunk) +| bills_policy.slotRingBytes(config, kv_bits);
}

pub fn ramFirstContextForLoad(config: *const model_mod.ModelConfig, kv_bits: u64, active_mem: u64, chunk: u32) u32 {
    const ceiling = bills_policy.liveCeiling(config, active_mem);
    if (bills_policy.billedAutoContext(config)) return bills_policy.billedAdvertisedContext(config, memoryContextAtChunk(config, kv_bits, ceiling, active_mem, chunk));
    return bills_policy.resolvedContextForLoad(
        bills_policy.manualContext(config),
        config.pinned_context,
        ceiling,
        active_mem,
        bills_policy.ctxCacheShare(ceiling, active_mem, bills_policy.ctxSizingCacheReserve(config)),
        bills_policy.prefillTransientReserve(config, kv_bits, chunk),
        bills_policy.sessionBytesPerToken(config, kv_bits),
        config.contextCap(),
        config.defaultContext(),
    );
}

/// Bytes one cached session at `ctx_tokens` holds.
pub fn oneSessionEntryBytes(config: *const model_mod.ModelConfig, kv_bits: u64, ctx_tokens: u64, chunk: u64) u64 {
    const ring = config.swaRingBytes() +| @as(u64, prefix_cache_mod.RING_CHECKPOINT_MAX) *| config.swaRingCheckpointBytes();
    return bills_policy.sessionBytesPerToken(config, kv_bits) *| (ctx_tokens +| @max(chunk, @as(u64, settings_resolve.chunk_rung_top))) +|
        config.qsaRingBytes() +| bills_policy.kvBytesPerTokenAtBits(ring, kv_bits) +| retainedSsmCheckpointBytes(config, ctx_tokens, 0, chunk);
}

pub fn oneSessionFor(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, claim: u64, ctx_tokens: u64, chunk: u64) bills_policy.OneSession {
    const bill = prefillNeededAtChunk(config, ctx_tokens, 0, kv_bits, chunk, .{ .mtp_on = bills_policy.mtpHeadDefaultOn(config) });
    return .{
        .session = oneSessionEntryBytes(config, kv_bits, ctx_tokens, chunk),
        .room = ceiling -| (active_mem +| claim +| bill),
        .bill = bill,
        .claim = claim,
    };
}

// ── Streamed / Ledger Arena & Load Requirement Sizing ──

/// The KV a streamed load plans to hold across `max(1, config.max_concurrent)` concurrent requests.
pub fn expertStreamingPlannedKvBytes(config: *const model_mod.ModelConfig) u64 {
    const conc: u64 = @max(1, config.max_concurrent);
    const seq: u64 = expertStreamingPlannedSeq(config);
    if (ledgerRequestBeforeLoad(config, seq)) |bill| return conc *| bill;
    const kv_bits = bills_policy.defaultKvBits(config);
    const one_slot = bills_policy.sessionBytesPerToken(config, kv_bits) *| seq +| bills_policy.slotRingBytes(config, kv_bits);
    return conc *| one_slot;
}

/// Pure `BillingEnv` variant of `expertStreamingPlannedKvBytes`.
pub fn expertStreamingPlannedKvBytesEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u64 {
    const conc: u64 = @max(1, config.max_concurrent);
    const seq: u64 = expertStreamingPlannedSeqEnv(config, env);
    if (ledgerRequestBeforeLoadEnv(config, seq, env)) |bill| return conc *| bill;
    const kv_bits = bills_policy.defaultKvBitsEnv(config, env);
    const one_slot = bills_policy.sessionBytesPerTokenEnv(config, kv_bits, env) *| seq +| bills_policy.slotRingBytes(config, kv_bits);
    return conc *| one_slot;
}

pub fn expertStreamingServingBytes(config: *const model_mod.ModelConfig) u64 {
    const conc: u64 = @max(1, config.max_concurrent);
    const seq: u64 = expertStreamingPlannedSeq(config);
    if (ledgerRequestBeforeLoad(config, seq)) |bill| return conc *| bill;
    const b = chunkBoundsOf(config);
    const chunk: u64 = if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else perRequestFloorWidth(config) orelse
        (if (b.max_given) b.max else b.min);
    const kv_bits = bills_policy.defaultKvBits(config);
    const one_prefill = prefillNeededAtChunk(config, @max(seq, chunk), 2048, kv_bits, chunk, .{}) -| config.expert_fill_peak_bytes -| config.expertPoolBytes();
    const extra_slots = (conc -| 1) *| (bills_policy.sessionBytesPerToken(config, kv_bits) *| seq +| bills_policy.slotRingBytes(config, kv_bits));
    return one_prefill +| extra_slots;
}

/// Pure `BillingEnv` variant of `expertStreamingServingBytes`.
pub fn expertStreamingServingBytesEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u64 {
    const conc: u64 = @max(1, config.max_concurrent);
    const seq: u64 = expertStreamingPlannedSeqEnv(config, env);
    if (ledgerRequestBeforeLoadEnv(config, seq, env)) |bill| return conc *| bill;
    const b = chunkBoundsOfEnv(config, env);
    const chunk: u64 = if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else perRequestFloorWidthEnv(config, env) orelse
        (if (b.max_given) b.max else b.min);
    const kv_bits = bills_policy.defaultKvBitsEnv(config, env);
    const one_prefill = prefillNeededAtChunkEnv(config, @max(seq, chunk), 2048, kv_bits, chunk, .{}, env) -| config.expert_fill_peak_bytes -| config.expertPoolBytes();
    const extra_slots = (conc -| 1) *| (bills_policy.sessionBytesPerTokenEnv(config, kv_bits, env) *| seq +| bills_policy.slotRingBytes(config, kv_bits));
    return one_prefill +| extra_slots;
}

/// Preferred prefill chunk rung reserved by a static-bill ledger load before filling marginal
/// expert cache slots (#1156).
pub fn streamedLedgerArenaChunk(config: *const model_mod.ModelConfig) u32 {
    return streamedLedgerArenaChunkImpl(config, null);
}

/// Pure `BillingEnv` variant of `streamedLedgerArenaChunk`.
pub fn streamedLedgerArenaChunkEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u32 {
    return streamedLedgerArenaChunkImpl(config, env);
}

fn streamedLedgerArenaChunkImpl(config: *const model_mod.ModelConfig, env_opt: ?bills_policy.BillingEnv) u32 {
    var bbuf: [256]u8 = undefined;
    const b: ChunkBounds = switch (if (env_opt) |env| prefillChunkBoundsEnv(&bbuf, config, env) else prefillChunkBounds(&bbuf, config)) {
        .bounds => |bounds| bounds,
        .refused => return bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1],
    };
    if (!ledgerArch(config) or !isStreamedExperts(config)) return b.min;
    if (b.min_given or b.min >= b.max or config.expert_cache_bytes == 0 or config.expert_cache_slots <= 2) return b.min;
    const per_slot = config.expert_cache_bytes / config.expert_cache_slots;
    if (config.expert_shape.layer_floor_bytes > 0) {
        const layers: u64 = @intCast(config.expertLayerCount());
        if (config.expert_cache_bytes -| per_slot < layers *| config.expert_shape.layer_floor_bytes) return b.min;
    }
    const can_alias = canTailAliasNow(config);
    const kv = if (env_opt) |env| bills_policy.defaultKvBitsEnv(config, env) else bills_policy.defaultKvBits(config);
    const ladder_min: u32 = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    const base_chunk: u32 = @min(b.min, ladder_min);
    const base_floor = if (env_opt) |env| bills_policy.warmChunkPeakBytesEnv(config, kv, base_chunk, env) else bills_policy.warmChunkPeakBytes(config, kv, base_chunk);
    const raw_floor = if (b.min == base_chunk)
        base_floor
    else if (env_opt) |env|
        bills_policy.warmChunkPeakBytesEnv(config, kv, b.min, env)
    else
        bills_policy.warmChunkPeakBytes(config, kv, b.min);
    const floor_arena = if (can_alias)
        tailAliasedArenaBytes(config, raw_floor, base_floor, base_floor)
    else
        raw_floor;
    const cap = if (can_alias) streamedPreferredChunkCapFor(config, b) else streamedPreferredChunkCap(b);
    return ascendStreamedArenaChunk(config, b, cap, can_alias, floor_arena, base_floor, kv, per_slot, env_opt);
}

fn ascendStreamedArenaChunk(
    config: *const model_mod.ModelConfig,
    b: ChunkBounds,
    cap: u32,
    can_alias: bool,
    floor_arena: u64,
    base_floor: u64,
    kv: u64,
    per_slot: u64,
    env_opt: ?bills_policy.BillingEnv,
) u32 {
    var cands_buf: [settings_resolve.static_chunk_rungs.len]u32 = undefined;
    const cands = staticChunkCandidates(b, &cands_buf);
    var reserved: u32 = b.min;
    var prev_net: u64 = floor_arena;
    var i: usize = cands.len;
    while (i > 0) {
        i -= 1;
        const c = cands[i];
        if (c <= b.min) continue;
        if (c > cap) break;
        const raw_c = if (env_opt) |env| bills_policy.warmChunkPeakBytesEnv(config, kv, c, env) else bills_policy.warmChunkPeakBytes(config, kv, c);
        const net = if (can_alias)
            tailAliasedArenaBytes(config, raw_c, base_floor, base_floor)
        else
            raw_c;
        const step_delta = net -| prev_net;
        const total_delta = net -| floor_arena;
        if (config.expert_cache_bytes >= streamedArenaCacheRatio(c) *| total_delta or step_delta <= per_slot) {
            reserved = c;
            prev_net = net;
        } else {
            break;
        }
    }
    return reserved;
}

/// Preferred prefill chunk rung reserved by an off-ledger streamed load (e.g. Mistral 5)
/// using the same ascending incremental walk as `streamedLedgerArenaChunk`.
pub fn streamedOffLedgerArenaChunk(config: *const model_mod.ModelConfig) u32 {
    return streamedOffLedgerArenaChunkImpl(config, null);
}

/// Pure `BillingEnv` variant of `streamedOffLedgerArenaChunk`.
pub fn streamedOffLedgerArenaChunkEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u32 {
    return streamedOffLedgerArenaChunkImpl(config, env);
}

fn streamedOffLedgerArenaChunkImpl(config: *const model_mod.ModelConfig, env_opt: ?bills_policy.BillingEnv) u32 {
    var bbuf: [256]u8 = undefined;
    const b: ChunkBounds = switch (if (env_opt) |env| prefillChunkBoundsEnv(&bbuf, config, env) else prefillChunkBounds(&bbuf, config)) {
        .bounds => |bounds| bounds,
        .refused => return bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1],
    };
    if (ledgerArch(config) or !isStreamedExperts(config)) return b.min;
    if (b.min_given or b.min >= b.max or config.expert_cache_bytes == 0 or config.expert_cache_slots <= 2) return b.min;
    const per_slot = config.expert_cache_bytes / config.expert_cache_slots;
    if (config.expert_shape.layer_floor_bytes > 0) {
        const layers: u64 = @intCast(config.expertLayerCount());
        if (config.expert_cache_bytes -| per_slot < layers *| config.expert_shape.layer_floor_bytes) return b.min;
    }
    const kv = if (env_opt) |env| bills_policy.defaultKvBitsEnv(config, env) else bills_policy.defaultKvBits(config);
    const floor_arena = if (env_opt) |env| bills_policy.warmChunkPeakBytesEnv(config, kv, b.min, env) else bills_policy.warmChunkPeakBytes(config, kv, b.min);
    const cap = streamedPreferredChunkCap(b);
    return ascendStreamedArenaChunk(config, b, cap, false, floor_arena, floor_arena, kv, per_slot, env_opt);
}

/// Arena bytes reserved beside a static-bill ledger load for a precomputed `chunk` rung.
pub fn ledgerArenaFloorBytesForChunk(config: *const model_mod.ModelConfig, chunk: u32) u64 {
    return ledgerArenaFloorBytesForChunkImpl(config, chunk, null);
}

/// Pure `BillingEnv` variant of `ledgerArenaFloorBytesForChunk`.
pub fn ledgerArenaFloorBytesForChunkEnv(config: *const model_mod.ModelConfig, chunk: u32, env: bills_policy.BillingEnv) u64 {
    return ledgerArenaFloorBytesForChunkImpl(config, chunk, env);
}

fn ledgerArenaFloorBytesForChunkImpl(config: *const model_mod.ModelConfig, chunk: u32, env_opt: ?bills_policy.BillingEnv) u64 {
    const kv = if (env_opt) |env| bills_policy.defaultKvBitsEnv(config, env) else bills_policy.defaultKvBits(config);
    const unaliased = if (env_opt) |env| bills_policy.warmChunkPeakBytesEnv(config, kv, chunk, env) else bills_policy.warmChunkPeakBytes(config, kv, chunk);
    if (!canTailAliasNow(config)) return unaliased;
    var bbuf: [256]u8 = undefined;
    const base_chunk: u32 = switch (if (env_opt) |env| prefillChunkBoundsEnv(&bbuf, config, env) else prefillChunkBounds(&bbuf, config)) {
        .bounds => |b| blk: {
            if (chunk > streamedPreferredChunkCapFor(config, b)) return unaliased;
            break :blk tailAliasBaseChunk(b);
        },
        .refused => @min(chunk, bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1]),
    };
    const base_floor = if (chunk == base_chunk)
        unaliased
    else if (env_opt) |env|
        bills_policy.warmChunkPeakBytesEnv(config, kv, base_chunk, env)
    else
        bills_policy.warmChunkPeakBytes(config, kv, base_chunk);
    return tailAliasedArenaBytes(config, unaliased, base_floor, base_floor);
}

/// Arena bytes reserved beside a static-bill ledger load before load-time plan recording.
pub fn ledgerArenaFloorBytes(config: *const model_mod.ModelConfig) u64 {
    return ledgerArenaFloorBytesForChunk(config, streamedLedgerArenaChunk(config));
}

/// What a load on the ledger commits beside its weights and slots that is known before it loads.
pub fn ledgerBesideLoadBytes(config: *const model_mod.ModelConfig) u64 {
    return ledgerBesideLoadBytesFor(config, ledgerArenaFloorBytes(config));
}

/// Budget an unbudgeted ledger load desires when opening beside ready ledger donors.
pub fn ledgerDesiredBudget(config: *const model_mod.ModelConfig, held_bytes: u64) u64 {
    return ledgerDesiredBudgetFor(config, held_bytes, ledgerArenaFloorBytes(config));
}

/// Off-ledger dynamic warm request bill at `chunk`-row chunks, lending no decoder pool.
pub fn offLedgerWarmRequestBill(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, mtp_on: bool) u64 {
    const longest = bills_policy.warmLongestPrompt(config, chunk);
    var probe = config.*;
    if (bills_policy.manualContext(config) == 0 and config.pinned_context == 0) probe.pinned_context = @intCast(longest + bills_policy.WARM_REPLY_TOKENS);
    return prefillNeededAtChunkUnlent(&probe, longest, bills_policy.WARM_REPLY_TOKENS, kv_bits, chunk, .{ .mtp_on = mtp_on });
}

/// Pure `BillingEnv` variant of `offLedgerWarmRequestBill`.
pub fn offLedgerWarmRequestBillEnv(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, mtp_on: bool, env: bills_policy.BillingEnv) u64 {
    const longest = bills_policy.warmLongestPrompt(config, chunk);
    var probe = config.*;
    if (bills_policy.manualContextEnv(config, env) == 0 and config.pinned_context == 0) probe.pinned_context = @intCast(longest + bills_policy.WARM_REPLY_TOKENS);
    return prefillNeededAtChunkUnlentEnv(&probe, longest, bills_policy.WARM_REPLY_TOKENS, kv_bits, chunk, .{ .mtp_on = mtp_on }, env);
}

/// What a load's served warm needs free past what the load holds.
pub fn warmNeedBytes(config: *const model_mod.ModelConfig) u64 {
    if (ledgerRequestBeforeLoad(config, bills_policy.warmReach(config, chunkBeforeLoad(config)))) |bill| return bill;
    const floor: u64 = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    const request = offLedgerWarmRequestBill(config, bills_policy.defaultKvBits(config), floor, bills_policy.mtpHeadDefaultOn(config) or config.drafterOn());
    return @max(bills_policy.warmFloorChunkBytes(config), request);
}

/// Pure `BillingEnv` variant of `warmNeedBytes`.
pub fn warmNeedBytesEnv(config: *const model_mod.ModelConfig, env: bills_policy.BillingEnv) u64 {
    if (ledgerRequestBeforeLoadEnv(config, bills_policy.warmReach(config, chunkBeforeLoadEnv(config, env)), env)) |bill| return bill;
    const floor: u64 = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    const request = offLedgerWarmRequestBillEnv(config, bills_policy.defaultKvBitsEnv(config, env), floor, bills_policy.mtpHeadDefaultOnEnv(config, env) or config.drafterOn(), env);
    return @max(bills_policy.warmFloorChunkBytesEnv(config, env), request);
}

/// Free memory a load demands: its billed weights, then the larger of the warmup transient and
/// the requested context's admission bill.
pub fn loadRequirementBytes(config: *const model_mod.ModelConfig, weights_bytes: u64, mtp_on: bool, context_bill: u64) u64 {
    const held = weights_bytes;
    if (config.expert_streaming) return bills_policy.streamedLoadRequirementBytes(
        held,
        config.expert_cache_bytes,
        bills_policy.loadStagingBytes(config, config.expert_fill_peak_bytes, config.expert_workspace_bytes),
        config.expert_bounce_bytes,
        warmNeedBytes(config) +| config.kv_offload_slab_bytes,
    );
    const warm = warmNeedBytes(config) +| config.kv_offload_slab_bytes;
    return held +| @max(@max(bills_policy.loadWarmupBytes(config, mtp_on), context_bill), warm);
}

/// Pure `BillingEnv` variant of `loadRequirementBytes`.
pub fn loadRequirementBytesEnv(config: *const model_mod.ModelConfig, weights_bytes: u64, mtp_on: bool, context_bill: u64, env: bills_policy.BillingEnv) u64 {
    const held = weights_bytes;
    const warm = warmNeedBytesEnv(config, env) +| config.kv_offload_slab_bytes;
    if (config.expert_streaming) return bills_policy.streamedLoadRequirementBytes(
        held,
        config.expert_cache_bytes,
        bills_policy.loadStagingBytes(config, config.expert_fill_peak_bytes, config.expert_workspace_bytes),
        config.expert_bounce_bytes,
        warm,
    );
    return held +| @max(@max(bills_policy.loadWarmupBytes(config, mtp_on), context_bill), warm);
}

// ── Request Bill, Context Search & Adaptive Chunk Selection ──

/// Convenience wrapper resolving `getEffectiveContextLength(config)` for `bills_policy.decodeRegrowBytesAt`.
pub fn decodeRegrowBytes(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) u64 {
    if (!config.reservesKvCapacity()) return 0;
    return bills_policy.decodeRegrowBytesAt(config, seq, max_tokens, kv_bits, chunk, getEffectiveContextLength(config), warm);
}

/// Convenience wrapper resolving `getEffectiveContextLength(config)` for `bills_policy.commitTrimBytesAt`.
pub fn commitTrimBytes(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) u64 {
    if (!config.reservesKvCapacity()) return 0;
    return bills_policy.commitTrimBytesAt(config, seq, max_tokens, kv_bits, chunk, getEffectiveContextLength(config), warm);
}

/// Convenience wrapper resolving `getEffectiveContextLength(config)` for `bills_policy.cacheStorageAt`.
pub fn cacheStorage(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) bills_policy.CacheStorage {
    return bills_policy.cacheStorageAt(config, seq, max_tokens, kv_bits, chunk, getEffectiveContextLength(config), warm);
}

/// Convenience wrapper resolving `getEffectiveContextLength(config)` for `bills_policy.cacheCommitBytesAt`.
pub fn cacheCommitBytes(config: *const model_mod.ModelConfig, prompt_len: u64, max_tokens: u64, kv_bits: u64, chunk: u64, mtp_on: bool) u64 {
    return bills_policy.cacheCommitBytesAt(config, prompt_len, max_tokens, kv_bits, chunk, getEffectiveContextLength(config), mtp_on);
}

/// Rows a speculative round's verify forward is billed at.
/// Cross-tier invariant: must mirror `src/sampler_draw.zig:max_rows` (host-tier leaf cannot import `sampler_draw`).
const ROUND_ROWS: u64 = 16;

fn decodeForwardRows(past: u64) u64 {
    return if (past > 0) ROUND_ROWS else 1;
}

pub fn prefillRequestTermsWith(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u64,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
    fwd: u64,
    past: u64,
    mtp_on: bool,
    kv_dense_per_tok: u64,
) bills_policy.PrefillRequestTerms {
    if (!config.reservesKvCapacity()) return .{};
    const kv_per_tok = bills_policy.kvBytesPerTokenAtBits(kv_dense_per_tok, kv_bits);
    const hold = bills_policy.requestHold(config, seq, max_tokens, chunk, getEffectiveContextLength(config), past);
    const head_bits = if (mtp_on) bills_policy.headKvBitsOrDefault(config) else 0;
    const storage = bills_policy.cacheStorageForHold(config, seq, kv_bits, warm, hold, mtp_on, head_bits, kv_per_tok);
    const reserved = storage.rows;
    const head_qsa_ring: u64 = if (mtp_on) bills_policy.mtpHeadQsaRingBytes(config) else 0;
    const credited = warm.creditedRows(reserved);
    const decode_keys = hold.end;
    const decode_rows = decodeForwardRows(past);
    return .{
        .reserved_kv_bytes = storage.kv -| seq * kv_per_tok,
        .state_bytes = storage.state +| (if (mtp_on) bills_policy.mtpHeadRingBytes(config) else 0),
        .checkpoint_bytes = retainedSsmCheckpointBytes(config, seq, warm.matched_tokens, chunk) +| bills_policy.thoughtPointBytes(config, warm),
        .shared_resident_bytes = credited *| kv_per_tok,
        .grow_coexist_bytes = bills_policy.growCoexistBytes(config, warm, seq, reserved, kv_per_tok),
        .decode_regrow_bytes = storage.regrow,
        .commit_trim_bytes = bills_policy.commitTrimBytesForHold(config, kv_bits, hold, mtp_on, head_bits),
        .qsa_ring_bytes = bills_policy.slotRingBytes(config, kv_bits) +| head_qsa_ring,
        .mtp_head_kv_bytes = storage.head_kv,
        .dequant_scratch_bytes = bills_policy.kvDequantScratchBytes(config, seq, @min(fwd, seq)),
        .uplift_16ths = bills_policy.billUplift16ths(config, seq),
        .decode_keys = decode_keys,
        .decode_dequant_scratch_bytes = bills_policy.kvDequantScratchBytes(config, decode_keys, decode_rows),
    };
}

fn prefillRequestTermsWithEnv(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u64,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
    fwd: u64,
    past: u64,
    mtp_on: bool,
    kv_dense_per_tok: u64,
    env: bills_policy.BillingEnv,
) bills_policy.PrefillRequestTerms {
    if (!config.reservesKvCapacity()) return .{};
    const kv_per_tok = bills_policy.kvBytesPerTokenAtBits(kv_dense_per_tok, kv_bits);
    const hold = bills_policy.requestHold(config, seq, max_tokens, chunk, getEffectiveContextLengthEnv(config, env), past);
    const head_bits = if (mtp_on) bills_policy.headKvBitsOrDefaultEnv(config, env) else 0;
    const storage = bills_policy.cacheStorageForHoldEnv(config, seq, kv_bits, warm, hold, mtp_on, head_bits, kv_per_tok, env);
    const reserved = storage.rows;
    const head_qsa_ring: u64 = if (mtp_on) bills_policy.mtpHeadQsaRingBytes(config) else 0;
    const credited = warm.creditedRows(reserved);
    const decode_keys = hold.end;
    const decode_rows = decodeForwardRows(past);
    return .{
        .reserved_kv_bytes = storage.kv -| seq * kv_per_tok,
        .state_bytes = storage.state +| (if (mtp_on) bills_policy.mtpHeadRingBytes(config) else 0),
        .checkpoint_bytes = retainedSsmCheckpointBytes(config, seq, warm.matched_tokens, chunk) +| bills_policy.thoughtPointBytes(config, warm),
        .shared_resident_bytes = credited *| kv_per_tok,
        .grow_coexist_bytes = bills_policy.growCoexistBytes(config, warm, seq, reserved, kv_per_tok),
        .decode_regrow_bytes = storage.regrow,
        .commit_trim_bytes = bills_policy.commitTrimBytesForHold(config, kv_bits, hold, mtp_on, head_bits),
        .qsa_ring_bytes = bills_policy.slotRingBytes(config, kv_bits) +| head_qsa_ring,
        .mtp_head_kv_bytes = storage.head_kv,
        .dequant_scratch_bytes = bills_policy.kvDequantScratchBytes(config, seq, @min(fwd, seq)),
        .uplift_16ths = bills_policy.billUplift16ths(config, seq),
        .decode_keys = decode_keys,
        .decode_dequant_scratch_bytes = bills_policy.kvDequantScratchBytes(config, decode_keys, decode_rows),
    };
}

/// Everything the admission guard bills for one request at one prefill width.
pub fn prefillNeededAtChunk(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
) u64 {
    return requestHeldBytes(config, seq, max_tokens, kv_bits, chunk, warm) +| bills_policy.billMargin(config);
}

/// Pure `BillingEnv` variant of `prefillNeededAtChunk`.
pub fn prefillNeededAtChunkEnv(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
    env: bills_policy.BillingEnv,
) u64 {
    return requestHeldBytesEnv(config, seq, max_tokens, kv_bits, chunk, warm, env) +| env.margin_bytes;
}

/// The bill with no decoder pool lent (`borrowableBytes` 0).
pub fn prefillNeededAtChunkUnlent(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
) u64 {
    var own = config.*;
    own.expert_borrow_bytes = 0;
    own.expert_lent_bytes = 0;
    return prefillNeededAtChunk(&own, seq, max_tokens, kv_bits, chunk, warm);
}

fn prefillNeededAtChunkUnlentEnv(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
    env: bills_policy.BillingEnv,
) u64 {
    var own = config.*;
    own.expert_borrow_bytes = 0;
    own.expert_lent_bytes = 0;
    return prefillNeededAtChunkEnv(&own, seq, max_tokens, kv_bits, chunk, warm, env);
}

/// What a request holds at its peak, its storage and its widest forward's transients.
pub fn requestHeldBytes(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
) u64 {
    if (bills_policy.billingOf(config).request_bill) |f| if (f(config, seq, max_tokens, kv_bits, chunk, warm)) |bill| return bill;
    return requestPhasesFor(config, seq, max_tokens, kv_bits, chunk, warm).peak();
}

fn requestHeldBytesEnv(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
    env: bills_policy.BillingEnv,
) u64 {
    if (bills_policy.billingOf(config).request_bill) |f| if (f(config, seq, max_tokens, kv_bits, chunk, warm)) |bill| return bill;
    return requestPhasesForEnv(config, seq, max_tokens, kv_bits, chunk, warm, env).peak();
}

/// The generic request bill by phase (`bills_policy.requestPhases`).
pub fn requestPhasesFor(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
) bills_policy.RequestPhases {
    const fwd = requestForwardRows(config, seq, chunk, warm.matched_tokens);
    const past = bills_policy.speculativeRowsPastEnd(config, warm);
    const head = bills_policy.headBilled(config, warm);
    const kv_dense = config.kvBytesPerToken();
    const terms = prefillRequestTermsWith(config, seq, max_tokens, kv_bits, chunk, warm, fwd, past, head, kv_dense);
    return requestPhasesWith(config, seq, kv_bits, fwd, terms, past, head, kv_dense);
}

fn requestPhasesForEnv(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
    env: bills_policy.BillingEnv,
) bills_policy.RequestPhases {
    const fwd = requestForwardRowsEnv(config, seq, chunk, warm.matched_tokens, env);
    const past = bills_policy.speculativeRowsPastEnd(config, warm);
    const head = bills_policy.headBilled(config, warm);
    const kv_dense = config.kvBytesPerToken();
    const terms = prefillRequestTermsWithEnv(config, seq, max_tokens, kv_bits, chunk, warm, fwd, past, head, kv_dense, env);
    return requestPhasesWith(config, seq, kv_bits, fwd, terms, past, head, kv_dense);
}

/// `requestPhasesFor` reusing already-computed `terms`.
pub fn requestPhasesForTerms(
    config: *const model_mod.ModelConfig,
    seq: u64,
    kv_bits: u64,
    chunk: u64,
    warm: bills_policy.WarmPrefix,
    terms: bills_policy.PrefillRequestTerms,
) bills_policy.RequestPhases {
    const fwd = requestForwardRows(config, seq, chunk, warm.matched_tokens);
    const past = bills_policy.speculativeRowsPastEnd(config, warm);
    const head = bills_policy.headBilled(config, warm);
    return requestPhasesWith(config, seq, kv_bits, fwd, terms, past, head, config.kvBytesPerToken());
}

fn requestPhasesWith(
    config: *const model_mod.ModelConfig,
    seq: u64,
    kv_bits: u64,
    fwd: u64,
    terms: bills_policy.PrefillRequestTerms,
    past: u64,
    head: bool,
    kv_dense: u64,
) bills_policy.RequestPhases {
    const heads: u64 = config.num_attention_heads;
    const kv_heads: u64 = config.num_key_value_heads;
    const hdim: u64 = config.head_dim;
    const hidden: u64 = config.hidden_size;
    const ffn: u64 = bills_policy.prefillFfnWidth(config);
    const rows = decodeForwardRows(past);
    const decode_extra = bills_policy.forwardWidthBytes(config, kv_bits, rows, terms.decode_keys, head);
    const both_extra = if (config.expert_streaming) config.expert_fill_peak_bytes else 0;
    const dq = bills_policy.prefillDequantWeightBytes(config);
    const attn_keys = config.prefillAttnKeys(seq);
    const base = bills_policy.requestPhases(seq, heads, kv_heads, kv_dense, hdim, config.prefillScoreHeadDim(), hidden, ffn, kv_bits, fwd, attn_keys, bills_policy.prefillStreamBytesPerToken(config, fwd), dq, terms, .{
        .prefill = bills_policy.forwardWidthBytes(config, kv_bits, fwd, seq, head),
        .decode = decode_extra,
        .both = both_extra,
    });
    // On Class.s pack-order STQ banks, crossing the 32*E routed INT8 gate lowers per-row MoE scratch:
    // keep the request bill monotonic and cover a `seq - 1` or trailing chunk right below the gate.
    const gate_below = bills_policy.routedInt8GateBelow(config, fwd);
    if (gate_below == 0) return base;
    const below = bills_policy.requestPhases(seq, heads, kv_heads, kv_dense, hdim, config.prefillScoreHeadDim(), hidden, ffn, kv_bits, gate_below, attn_keys, bills_policy.prefillStreamBytesPerToken(config, gate_below), dq, terms, .{
        .prefill = bills_policy.forwardWidthBytes(config, kv_bits, gate_below, seq, head),
        .decode = decode_extra,
        .both = both_extra,
    });
    return .{
        .prefill = @max(base.prefill, below.prefill),
        .decode = @max(base.decode, below.decode),
    };
}

/// The full-context admission bill at the width a requested launch can run.
pub fn sushiContextBytesAt(config: *const model_mod.ModelConfig, context: u32, kv_bits: u64) struct { bytes: u64, chunk: u64 } {
    const chunk = sushiContextWidth(config, context);
    return .{
        .bytes = contextNeed(config, context, kv_bits, chunk, .{ .mtp_on = bills_policy.mtpHeadDefaultOn(config) }),
        .chunk = chunk,
    };
}

/// The dearest request a context of `ctx` tokens can be asked for: on Sushi Cooler every request reserves its
/// last row, so the full-prompt split bounds every prompt/reply split.
pub fn contextNeed(config: *const model_mod.ModelConfig, ctx: u64, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) u64 {
    return splitNeed(config, ctx, ctx, kv_bits, chunk, warm);
}

fn splitNeed(config: *const model_mod.ModelConfig, ctx: u64, prompt: u64, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) u64 {
    _ = shared().context_bills_priced.fetchAdd(1, .monotonic);
    return prefillNeededAtChunk(config, prompt, @intCast(ctx - prompt), kv_bits, chunk, warm);
}

/// PURE with respect to memory: solve the same admission bill used to check the requested context.
pub fn maxSushiContextForBudget(config: *const model_mod.ModelConfig, kv_bits: u64, budget: u64) u32 {
    return maxSushiContextAtWidth(config, kv_bits, budget, null, .{ .mtp_on = bills_policy.mtpHeadDefaultOn(config) });
}

pub fn maxSushiContextAtWidth(config: *const model_mod.ModelConfig, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: bills_policy.WarmPrefix) u32 {
    return maxSushiContextUpTo(config, if (config.contextCap() > 0) config.contextCap() else std.math.maxInt(u32), kv_bits, budget, fixed_chunk, warm);
}

pub fn maxSushiContextUpTo(config: *const model_mod.ModelConfig, upper: u32, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: bills_policy.WarmPrefix) u32 {
    var low: u32 = 0;
    var high: u32 = upper;
    while (low < high) {
        const mid = low + @as(u32, @intCast((@as(u64, high) - low + 1) / 2));
        if (contextFits(config, mid, kv_bits, budget, fixed_chunk, warm)) low = mid else high = mid - 1;
    }
    return low;
}

fn contextFits(config: *const model_mod.ModelConfig, ctx: u32, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: bills_policy.WarmPrefix) bool {
    var probe = config.snapshot();
    if (bills_policy.manualContext(config) == 0 and config.pinned_context == 0) probe.pinned_context = ctx;
    const chunk = fixed_chunk orelse sushiContextWidth(&probe, ctx);
    return contextNeed(&probe, ctx, kv_bits, chunk, warm) <= budget;
}

fn maxSushiContextAtWidthEnv(config: *const model_mod.ModelConfig, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: bills_policy.WarmPrefix, env: bills_policy.BillingEnv) u32 {
    return maxSushiContextUpToEnv(config, if (config.contextCap() > 0) config.contextCap() else std.math.maxInt(u32), kv_bits, budget, fixed_chunk, warm, env);
}

fn maxSushiContextUpToEnv(config: *const model_mod.ModelConfig, upper: u32, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: bills_policy.WarmPrefix, env: bills_policy.BillingEnv) u32 {
    var low: u32 = 0;
    var high: u32 = upper;
    while (low < high) {
        const mid = low + @as(u32, @intCast((@as(u64, high) - low + 1) / 2));
        if (contextFitsEnv(config, mid, kv_bits, budget, fixed_chunk, warm, env)) low = mid else high = mid - 1;
    }
    return low;
}

fn contextFitsEnv(config: *const model_mod.ModelConfig, ctx: u32, kv_bits: u64, budget: u64, fixed_chunk: ?u64, warm: bills_policy.WarmPrefix, env: bills_policy.BillingEnv) bool {
    var probe = config.snapshot();
    if (bills_policy.manualContextEnv(config, env) == 0 and config.pinned_context == 0) probe.pinned_context = ctx;
    const chunk = fixed_chunk orelse sushiContextWidthEnv(&probe, ctx, env);
    _ = shared().context_bills_priced.fetchAdd(1, .monotonic);
    return prefillNeededAtChunkEnv(&probe, ctx, 0, kv_bits, chunk, warm, env) <= budget;
}

/// The widest ladder rung this request can afford, priced by the same estimator that admits it.
pub fn chooseRequestPrefillChunk(
    config: *const model_mod.ModelConfig,
    seq: u64,
    max_tokens: u32,
    kv_bits: u64,
    available: u64,
    load_time_pin: u32,
    warm: bills_policy.WarmPrefix,
) u32 {
    if (!perRequestPrefillChunkEnabled(config)) return load_time_pin;
    const b = chunkBoundsOf(config);
    const scratch_cap: ?u64 = if (bills_policy.billingOf(config).prefill_chunk_cap) |cap_fn| cap_fn(config, available, 0, 0, 0) else null;
    var rung_warm = warm;
    rung_warm.checkpoints = 0;
    for (bills_policy.PREFILL_CHUNK_LADDER) |r| {
        if (r > b.max or r < b.min) continue;
        const width: u64 = rungWidth(config, seq, r, config.longCtxGated());
        if (scratch_cap) |cap| if (bills_policy.prefillTransientReserve(config, kv_bits, width) > cap) continue;
        const bill = prefillNeededAtChunk(config, seq, max_tokens, kv_bits, width, rung_warm);
        const needed = if (width > rungWidth(config, seq, r, false))
            bill *| (100 + bills_policy.PREFILL_WIDE_RUNG_MARGIN_PCT) / 100
        else
            bill;
        if (needed <= available) return @intCast(width);
    }
    return @intCast(rungWidth(config, seq, b.min, config.longCtxGated()));
}

/// The width handed to the forward (`Generator.pinned_prefill_chunk`).
pub fn requestPrefillPick(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, available: u64, unchunked_prefill: bool, warm: bills_policy.WarmPrefix) u32 {
    if (config.static_prefill_chunk != 0) return config.static_prefill_chunk;
    if (unchunked_prefill or !perRequestPrefillChunkEnabled(config)) {
        const b = chunkBoundsOf(config);
        const width = if (config.pinned_prefill_chunk > 0) config.pinned_prefill_chunk else checkpointStrideBase(config);
        if (!b.max_given and !b.min_given) return width;
        return std.math.clamp(width, if (b.min_given) b.min else 0, if (b.max_given) b.max else std.math.maxInt(u32));
    }
    return chooseRequestPrefillChunk(config, seq, max_tokens, kv_bits, available, config.pinned_prefill_chunk, warm);
}

/// Whether a chunk of `width` at `kv_len` (including any absorbed tail at `loop_end`) exceeds the
/// arch's `prefill_chunk_cap` at `headroom`.
pub fn adaptiveScratchOverCap(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    width: u64,
    kv_len: u64,
    headroom: u64,
    loop_end: ?usize,
) bool {
    const cap_fn = bills_policy.billingOf(config).prefill_chunk_cap orelse return false;
    const cap = cap_fn(config, headroom, 0, 0, 0) orelse return false;
    const rows: u64 = if (loop_end) |e| prefill_plan.adaptiveForwardRows(@intCast(kv_len), e, @intCast(width)) else width;
    return bills_policy.prefillTransientReserve(config, kv_bits, rows) > cap;
}

/// The width the next chunk runs at under adaptive chunk sizing.
pub fn adaptivePrefillWidth(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    kv_len: u64,
    headroom: u64,
    current: u32,
    cap: u32,
    st: *mtp_plan.AdaptiveWidthState,
) u32 {
    if (cap == 0 or current == 0) return current;
    const floor: u32 = @min(cap, chunkBoundsOf(config).min);

    const cur_over_cap = current > floor and adaptiveScratchOverCap(config, kv_bits, current, kv_len, headroom, st.loop_end);
    if (cur_over_cap or bills_policy.adaptiveChunkCost(config, kv_bits, current, kv_len, st.room, st.loop_end) > headroom) {
        st.supporting = 0;
        st.ratcheted = true;
        var best: u32 = floor;
        for (bills_policy.PREFILL_CHUNK_LADDER) |rung| {
            const w: u32 = @min(rung, cap);
            if (w >= current or w < floor) continue;
            const w_over_cap = w > floor and adaptiveScratchOverCap(config, kv_bits, w, kv_len, headroom, st.loop_end);
            if (!w_over_cap and bills_policy.adaptiveChunkCost(config, kv_bits, w, kv_len, st.room, st.loop_end) <= headroom) {
                best = w;
                break;
            }
        }
        return @min(best, current);
    }

    var next: u32 = 0;
    for (bills_policy.PREFILL_CHUNK_LADDER) |rung| {
        const w: u32 = @min(rung, cap);
        if (w > current and w >= floor and (next == 0 or w < next)) next = w;
    }
    if (next == 0 or st.ratcheted) {
        st.supporting = 0;
        return current;
    }
    const asked: u64 = bills_policy.chunkAsk(config, bills_policy.adaptiveChunkCost(config, kv_bits, next, kv_len, st.room, st.loop_end));
    const next_over_cap = adaptiveScratchOverCap(config, kv_bits, next, kv_len, headroom, st.loop_end);
    if (asked > headroom or next_over_cap) {
        st.supporting = 0;
        return current;
    }
    st.supporting +|= 1;
    if (st.supporting < bills_policy.PREFILL_WIDEN_PROBES) return current;
    st.supporting = 0;
    return next;
}

/// Bytes the bill prices for a request's cache that it allocates after admission.
pub fn admissionCommitBytes(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) u64 {
    const stored = (if (bills_policy.billingOf(config).commit_bytes) |f| f(config, prompt_len, max_tokens, kv_bits, chunk, warm.mtp_on, &getEffectiveContextLength) else null) orelse return 0;
    return stored +| @max(decodeRegrowBytes(config, prompt_len, max_tokens, kv_bits, chunk, warm), commitTrimBytes(config, prompt_len, max_tokens, kv_bits, chunk, warm));
}
