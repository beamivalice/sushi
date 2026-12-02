//! Rank 6 thin speculation lifecycle dispatch seam (replaces `src/arch/drafter_rounds.zig`,
//! strictly zero `anytype`, strictly keeping autoregressive MTP, parallel block drafters, and
//! legacy 1.x DFlash2 separate behind `SpecParadigm` and comptime `inline else` per-arch hooks).
//!
//! Never imported by `generate.zig` (Rank 3) or `src/scheduler/` leaves.
const std = @import("std");
const drafter_rows = @import("../drafter_rows.zig");
const generate = @import("../generate.zig");
const mtp_plan = @import("../mtp_plan.zig");
const mtp_policy = @import("../mtp_policy.zig");
const mtp_round = @import("../mtp_round.zig");
const registry = @import("registry.zig");
const sched_policy = @import("../sched_policy.zig");
const spec_kind = @import("../spec_kind.zig");
const spec_stats = @import("../spec_stats.zig");
const spec_types = @import("../spec_types.zig");

const Generator = generate.Generator;

pub const ResumeOutcome = spec_kind.ResumeOutcome;

pub const FinishSummary = struct {
    mode: spec_stats.Mode,
    totals: spec_stats.Totals,
    rows: []const u32,
};

fn hasSpecRounds(comptime t: registry.Tag, comptime decl: []const u8) bool {
    const M = registry.Mod(t);
    return @hasDecl(M, "spec_rounds") and @hasDecl(M.spec_rounds, decl);
}

fn modUsesDrafterRounds(comptime Dmod: type) bool {
    if (!@hasDecl(Dmod, "head_kind")) return false;
    return Dmod.head_kind.blockDrafter() or (@hasDecl(Dmod, "uses_drafter_rounds") and Dmod.uses_drafter_rounds);
}

fn verifyDrafterRoundsKind(comptime t: registry.Tag) void {
    const M = registry.Mod(t);
    if (!@hasDecl(M, "drafter") or !modUsesDrafterRounds(M.drafter)) {
        @compileError(@tagName(t) ++ "'s spec_rounds declares drafter rounds but drafter does not opt in via blockDrafter() or uses_drafter_rounds");
    }
    comptime for (M.drafter.kinds) |k| {
        if (k.blockDrafter() or k == .mtp) break;
    } else @compileError(@tagName(t) ++ "'s spec_rounds declares drafter rounds with neither block-drafter nor mtp kind");
}

/// One `drafter_round.Rounds` step (DSpark / DFly2 / Step-5 MTP-3), dispatched at comptime over the loaded arch.
pub fn nextDrafterRound(gen: *Generator, allocator: std.mem.Allocator) !?Generator.DrafterStepResult {
    return switch (gen.xfm.arch) {
        inline else => |t| if (comptime hasSpecRounds(t, "nextDrafterRound")) blk: {
            comptime verifyDrafterRoundsKind(t);
            break :blk registry.Mod(t).spec_rounds.nextDrafterRound(gen, allocator);
        } else error.SpecDecodeUnsupported,
    };
}

/// Resumes a `drafter_round.Rounds` slot after a forced commit (e.g. think-bound closer).
pub fn drafterResumeAfterForced(gen: *Generator, allocator: std.mem.Allocator) !drafter_rows.Resume {
    return switch (gen.xfm.arch) {
        inline else => |t| if (comptime hasSpecRounds(t, "drafterResumeAfterForced")) blk: {
            comptime verifyDrafterRoundsKind(t);
            break :blk registry.Mod(t).spec_rounds.drafterResumeAfterForced(gen, allocator);
        } else .refused,
    };
}

/// One legacy 1.x DFlash2 round (generic or native), dispatched at comptime over the loaded arch.
pub fn nextDflash(gen: *Generator, allocator: std.mem.Allocator) !?Generator.DrafterStepResult {
    return switch (gen.xfm.arch) {
        inline else => |t| if (comptime hasSpecRounds(t, "nextDflash"))
            registry.Mod(t).spec_rounds.nextDflash(gen, allocator)
        else
            error.DrafterUnsupported,
    };
}

/// One autoregressive MTP round.
pub fn nextMtp(gen: *Generator, allocator: std.mem.Allocator) !?Generator.DrafterStepResult {
    return mtp_round.nextMtp(gen, allocator);
}

/// Builds batched autoregressive MTP draft chains across multiple requests.
pub fn buildBatchedChains(gens: []const *Generator, chains: []spec_types.MtpPreDraft, from: u32, to: u32) !void {
    return mtp_round.mtpChainBuildBatched(gens, chains, from, to);
}

/// Emits the `[spec-stats]` breakdown line for native DFlash2 rounds when the arch provides one.
pub fn logNativeRoundStats(gen: *const Generator, req: u64) void {
    switch (gen.xfm.arch) {
        inline else => |t| if (comptime hasSpecRounds(t, "logNativeRoundStats"))
            registry.Mod(t).spec_rounds.logNativeRoundStats(gen, req),
    }
}

/// Logs `[spec-stats]` (including any native DFlash2 round-phase line).
pub fn logSpecStats(gen: *const Generator, req: u64) void {
    gen.logSpecStats(req);
    if (gen.specMode() == .dflash and gen.native_dflash) logNativeRoundStats(gen, req);
}

pub fn thinkBoundFired(gen: *const Generator) bool {
    if (gen.think_closed_by_loop) return true;
    const tb = gen.sampling.think_bound orelse return false;
    return tb.fired;
}

/// A fired thinking bound forces plain decode unless an MTP head or block drafter resumed behind it
/// (legacy DFlash2 always decodes plain once the bound has fired, never before).
pub fn thinkBoundForcesPlain(gen: *const Generator) bool {
    if (!thinkBoundFired(gen)) return false;
    if (gen.spec_disable_reason == .think_bound) return true;
    return gen.mtp == null and !gen.drafter_on;
}

/// Drafts a thinking bound lets the slot's next MTP round carry, so it accepts no further than serial decode
/// closes the thought: null = unbounded, 0 = the room's last token runs plain. `observe` first.
pub fn thinkBoundDraftLimit(gen: *const Generator) ?u32 {
    const room = (gen.sampling.think_bound orelse return null).room() orelse return null;
    return mtp_plan.mtpDraftCapForRoom(room) orelse 0;
}

/// Caps a solo or grouped MTP round to the remaining thought room, or runs the last room token serial.
pub fn capMtpRoundToThinkBound(gen: *Generator) void {
    const limit = thinkBoundDraftLimit(gen) orelse return;
    if (limit == 0) {
        gen.mtp_serial_left = 1;
    } else gen.mtp_group_cap = if (gen.mtp_group_cap > 0) @min(gen.mtp_group_cap, limit) else limit;
}

/// Authoritative solo-tick speculation paradigm for `slot`/`gen`. Does NOT short-circuit on
/// `gen.spec_disabled_runtime` — each paradigm runner handles its runtime-disabled fallback internally.
pub fn tickParadigm(
    slot_enable_mtp: bool,
    slot_enable_drafter: bool,
    gen: *const Generator,
    planner_force_plain: bool,
) spec_kind.SpecParadigm {
    if (planner_force_plain or thinkBoundForcesPlain(gen)) return .none;
    return sched_policy.specParadigm(
        slot_enable_mtp,
        gen.mtp != null,
        gen.drafter_on,
        slot_enable_drafter,
        gen.dflash != null,
    );
}

/// Hot solo decode step dispatched strictly by `SpecParadigm` (comptime `inline else` per arch;
/// zero indirect calls). Does NOT short-circuit on `gen.spec_disabled_runtime` so each paradigm's
/// internal disabled fallback (e.g. `--max-mtp-ctx` or cost-gate disable) runs cleanly.
pub fn soloStep(paradigm: spec_kind.SpecParadigm, gen: *Generator, allocator: std.mem.Allocator) !?Generator.DrafterStepResult {
    return switch (paradigm) {
        .autoregressive_mtp => {
            gen.mtp_group_cap = 0;
            capMtpRoundToThinkBound(gen);
            return mtp_round.nextMtp(gen, allocator);
        },
        .parallel_block => nextDrafterRound(gen, allocator),
        .legacy_dflash => nextDflash(gen, allocator),
        .none => error.SpecDisabled,
    };
}

/// Cold forced-thought-close resume (called via `services.SpecHooks` from `scheduler/token_sink.zig`).
pub fn resumeAfterForced(gen: *Generator, allocator: std.mem.Allocator) !ResumeOutcome {
    return switch (gen.specParadigm()) {
        .parallel_block => switch (try drafterResumeAfterForced(gen, allocator)) {
            .resumed => |closer| .{ .resumed = closer },
            .stopped => .stopped,
            .refused => .refused,
        },
        .autoregressive_mtp => if (try mtp_round.mtpResumeAfterForced(gen, allocator)) .{ .resumed = null } else .refused,
        .legacy_dflash, .none => .refused,
    };
}

/// Observes a plain serial decode tick for the round-cost table when MTP is armed on the model/request.
pub fn observePlainTick(gen: *Generator) void {
    if (gen.specParadigm() == .autoregressive_mtp or gen.model_has_mtp) mtp_policy.observeSerialTick(gen);
}

/// True when an autoregressive MTP slot owes a module-head release at a serial block boundary.
pub fn releasePending(gen: *const Generator) bool {
    return switch (gen.specParadigm()) {
        .autoregressive_mtp => mtp_policy.mtpReleasePending(gen),
        .parallel_block, .legacy_dflash, .none => false,
    };
}

/// Detaches an autoregressive MTP head before joining a plain batched decode tick.
pub fn detachForPlainBatch(gen: *Generator, allocator: std.mem.Allocator, keep_resumable: bool) !void {
    if (gen.specParadigm() == .autoregressive_mtp) try mtp_round.mtpDetachHead(gen, allocator, keep_resumable);
}

/// Finalizes slot-level speculation stats, arch meters, and round-cost table persistence.
pub fn finishSlot(gen: *Generator, request_id: u64) FinishSummary {
    const mode = gen.specMode();
    const totals = gen.specTotals();
    const rows = gen.specRows();
    logSpecStats(gen, request_id);
    gen.logArchMeters();
    mtp_policy.persistRoundCost(gen);
    return .{ .mode = mode, .totals = totals, .rows = rows };
}

/// Runs only arch meters + round-cost persistence when `logSpecStats` was already recorded earlier.
pub fn finishSlotMetersOnly(gen: *Generator) void {
    gen.logArchMeters();
    mtp_policy.persistRoundCost(gen);
}

const testing = std.testing;

test "spec_dispatch: every registered arch's spec_rounds matches its drafter kinds" {
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        const M = registry.Mod(t);
        const has_dflash = comptime blk: {
            for (M.drafter.kinds) |k| if (k == .dflash2) break :blk true;
            break :blk false;
        };
        const has_rounds = comptime @hasDecl(M, "drafter") and modUsesDrafterRounds(M.drafter);
        try testing.expectEqual(has_dflash, hasSpecRounds(t, "nextDflash"));
        try testing.expectEqual(has_rounds, hasSpecRounds(t, "nextDrafterRound"));
        try testing.expectEqual(has_rounds, hasSpecRounds(t, "drafterResumeAfterForced"));
    }
}

test "spec_dispatch: thinkBoundForcesPlain never forces unfired legacy_dflash and honors think_bound disable" {
    const decode_constraints = @import("../text/decode_constraints.zig");
    const dflash_mod = @import("../dflash.zig");
    var forced = [_]u32{7};
    var tb = decode_constraints.ThinkBound{
        .budget = 4,
        .opener_id = null,
        .closer_id = 7,
        .forced = &forced,
        .in_think = true,
        .fired = false,
    };
    var dummy_dflash: dflash_mod.DflashModel = undefined;
    var gen: Generator = undefined;
    gen.sampling = .{ .think_bound = &tb };
    gen.think_closed_by_loop = false;
    gen.mtp = null;
    gen.drafter_on = false;
    gen.dflash = &dummy_dflash;
    gen.spec_disabled_runtime = false;
    gen.spec_disable_reason = .none;

    // Unfired think_bound MUST NOT force legacy_dflash to plain.
    try testing.expect(!thinkBoundForcesPlain(&gen));
    try testing.expectEqual(spec_kind.SpecParadigm.legacy_dflash, tickParadigm(false, true, &gen, false));

    // Once think_bound fires, legacy_dflash switches to plain.
    tb.fired = true;
    try testing.expect(thinkBoundForcesPlain(&gen));
    try testing.expectEqual(spec_kind.SpecParadigm.none, tickParadigm(false, true, &gen, false));

    // Block drafter stays parallel_block after fired bound unless disable_reason == .think_bound.
    gen.dflash = null;
    gen.drafter_on = true;
    try testing.expect(!thinkBoundForcesPlain(&gen));
    try testing.expectEqual(spec_kind.SpecParadigm.parallel_block, tickParadigm(true, false, &gen, false));
    gen.spec_disable_reason = .think_bound;
    try testing.expect(thinkBoundForcesPlain(&gen));
    try testing.expectEqual(spec_kind.SpecParadigm.none, tickParadigm(true, false, &gen, false));
}

test "spec_dispatch: soloStep does not reject spec_disabled_runtime with error.SpecDisabled" {
    // Regression guard: runtime-disabled block/MTP/DFlash requests must route into their runner's
    // internal disabled fallback rather than failing with error.SpecDisabled.
    const io_util = @import("../io_util.zig");
    var gen: Generator = undefined;
    gen.done = true;
    gen.sampling = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.generated_ids = .empty;
    gen.dflash_attempted = 0;
    gen.dflash_round_width = 0;
    gen.spec_disabled_runtime = true;
    gen.spec_disable_reason = .max_ctx;
    gen.drafter_on = true;
    gen.mtp = null;
    gen.dflash = null;
    gen.mtp_group_cap = 0;
    gen.mtp_serial_left = 0;
    var xfm: @import("../trunk.zig").Trunk = undefined;
    xfm.spec = .{};
    if (registry.ofModelType("deepseek_v41")) |tag| {
        xfm.arch = tag;
        gen.xfm = &xfm;
        try testing.expectEqual(@as(?Generator.DrafterStepResult, null), try soloStep(.parallel_block, &gen, testing.allocator));
    }
    if (registry.ofModelType("qwen4_exp")) |tag| {
        xfm.arch = tag;
        gen.xfm = &xfm;
        try testing.expectEqual(@as(?Generator.DrafterStepResult, null), try soloStep(.autoregressive_mtp, &gen, testing.allocator));
        try testing.expectEqual(@as(?Generator.DrafterStepResult, null), try soloStep(.legacy_dflash, &gen, testing.allocator));
    }
}
