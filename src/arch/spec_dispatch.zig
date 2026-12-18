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
const meta = @import("meta.zig");
const vtable = @import("vtable.zig");
const sched_policy = @import("../sched_policy.zig");
const spec_kind = @import("../spec_kind.zig");
const spec_stats = @import("../spec_stats.zig");

const Generator = generate.Generator;

pub const ResumeOutcome = spec_kind.ResumeOutcome;

pub const FinishSummary = struct {
    mode: spec_stats.Mode,
    totals: spec_stats.Totals,
    rows: []const u32,
};

fn vtUsesDrafterRounds(vt: *const vtable.ArchVTable) bool {
    const hk = vt.drafter.head_kind orelse return false;
    return hk.blockDrafter() or vt.drafter.uses_drafter_rounds;
}

/// One `drafter_round.Rounds` step (DSpark / Step-5 MTP-3), dispatched via `ArchVTable`.
pub fn nextDrafterRound(gen: *Generator, allocator: std.mem.Allocator) !?Generator.DrafterStepResult {
    const f = vtable.get(gen.xfm.arch).spec_rounds.next_drafter_round orelse return error.SpecDecodeUnsupported;
    return f(gen, allocator).unwrap();
}

/// Resumes a `drafter_round.Rounds` slot after a forced commit (e.g. think-bound closer).
pub fn drafterResumeAfterForced(gen: *Generator, allocator: std.mem.Allocator) !drafter_rows.Resume {
    const f = vtable.get(gen.xfm.arch).spec_rounds.drafter_resume_after_forced orelse return .refused;
    return f(gen, allocator).unwrap();
}

/// One autoregressive MTP round.
pub fn nextMtp(gen: *Generator, allocator: std.mem.Allocator) !?Generator.DrafterStepResult {
    return mtp_round.nextMtp(gen, allocator);
}

/// Logs `[spec-stats]`.
pub fn logSpecStats(gen: *const Generator, req: u64) void {
    gen.logSpecStats(req);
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
    gen: *const Generator,
    planner_force_plain: bool,
) spec_kind.SpecParadigm {
    if (planner_force_plain or thinkBoundForcesPlain(gen)) return .none;
    return sched_policy.specParadigm(
        slot_enable_mtp,
        gen.mtp != null,
        gen.drafter_on,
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
        .none => .refused,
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
        .parallel_block, .none => false,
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

test "spec_dispatch: every registered arch's spec_round_traits matches its spec_traits kinds" {
    for (vtable.all()) |vt| {
        const has_rounds = vtUsesDrafterRounds(vt);
        try testing.expectEqual(has_rounds, vt.spec_rounds.next_drafter_round != null);
        try testing.expectEqual(has_rounds, vt.spec_rounds.drafter_resume_after_forced != null);
    }
}

test "spec_dispatch: thinkBoundForcesPlain honors think_bound disable for block drafters" {
    const decode_constraints = @import("../text/decode_constraints.zig");
    var forced = [_]u32{7};
    var tb = decode_constraints.ThinkBound{
        .budget = 4,
        .opener_id = null,
        .closer_id = 7,
        .forced = &forced,
        .in_think = true,
        .fired = false,
    };
    var gen: Generator = undefined;
    gen.sampling = .{ .think_bound = &tb };
    gen.think_closed_by_loop = false;
    gen.mtp = null;
    gen.drafter_on = true;
    gen.spec_disabled_runtime = false;
    gen.spec_disable_reason = .none;

    try testing.expect(!thinkBoundForcesPlain(&gen));
    try testing.expectEqual(spec_kind.SpecParadigm.parallel_block, tickParadigm(true, &gen, false));

    tb.fired = true;
    // Block drafter stays parallel_block after fired bound unless disable_reason == .think_bound.
    try testing.expect(!thinkBoundForcesPlain(&gen));
    try testing.expectEqual(spec_kind.SpecParadigm.parallel_block, tickParadigm(true, &gen, false));
    gen.spec_disable_reason = .think_bound;
    try testing.expect(thinkBoundForcesPlain(&gen));
    try testing.expectEqual(spec_kind.SpecParadigm.none, tickParadigm(true, &gen, false));
}

test "spec_dispatch: soloStep does not reject spec_disabled_runtime with error.SpecDisabled" {
    // Regression guard: runtime-disabled block/MTP requests must route into their runner's
    // internal disabled fallback rather than failing with error.SpecDisabled.
    const io_util = @import("../io_util.zig");
    var gen: Generator = undefined;
    gen.done = true;
    gen.sampling = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.generated_ids = .empty;
    gen.spec_disabled_runtime = true;
    gen.spec_disable_reason = .max_ctx;
    gen.drafter_on = true;
    gen.mtp = null;
    gen.mtp_group_cap = 0;
    gen.mtp_serial_left = 0;
    var xfm: @import("../trunk.zig").Trunk = undefined;
    xfm.spec = .{};
    if (meta.ofModelType("deepseek_v41")) |tag| {
        xfm.arch = tag;
        gen.xfm = &xfm;
        try testing.expectEqual(@as(?Generator.DrafterStepResult, null), try soloStep(.parallel_block, &gen, testing.allocator));
    }
    if (meta.ofModelType("qwen4_exp")) |tag| {
        xfm.arch = tag;
        gen.xfm = &xfm;
        try testing.expectEqual(@as(?Generator.DrafterStepResult, null), try soloStep(.autoregressive_mtp, &gen, testing.allocator));
    }
}
