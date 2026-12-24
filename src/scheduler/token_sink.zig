//! Acyclic leaf for decode-time token emission, stop checks, and per-tick repetition/thinking guards.
//! Consumes generator outputs through a narrow `Target` and returns `EmitOutcome` / `GuardOutcome` values
//! (`FinishDecision`) without importing `scheduler.zig`, `server.zig`, `slot_outcome.zig`, or `control_plane.zig`.

const std = @import("std");
const build_options = @import("build_options");
const degenerate = @import("../degenerate.zig");
const decode_constraints = @import("../text_chat.zig").decode_constraints;
const generate_mod = @import("../generate.zig");
const spec_kind = @import("../spec_kind.zig");
const spec_types = @import("../spec_types.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const model_registry_mod = @import("../model_registry.zig");
const Planner = @import("../mtp_group_planner.zig");
const mtp_plan = @import("../mtp_plan.zig");
const rp_mod = @import("../text_chat.zig").reasoning_protocol;
const services_mod = @import("services.zig");

const Generator = generate_mod.Generator;

/// Pure decision + trim point for the degenerate-tail loop guard.
/// `finish_reason` stays `"stop"` so clients do not treat a loop cut as context exhaustion;
/// `finish_details` carries the specific cause (`"repetition_loop"`).
pub const LoopStop = struct {
    finish_reason: []const u8 = "stop",
    finish_details: []const u8 = "repetition_loop",
    tier: degenerate.DegenerateTail.Tier,
    trim_start: usize,
};

pub const LoopAction = enum { cut, close_thought };

/// Pure loop-stop reason; null while generation is healthy.
pub fn loopStopReason(generated_ids: []const u32) ?[]const u8 {
    const d = loopStopDecision(generated_ids) orelse return null;
    return d.finish_reason;
}

/// Pure decision + trim point over the whole generated tail.
pub fn loopStopDecision(generated_ids: []const u32) ?LoopStop {
    return loopStopOf(degenerate.degenerateTail(generated_ids));
}

/// Incremental `loopStopDecision` over `generated_ids[start..]` for the decode loop.
pub fn loopStopDecisionTracked(guard: *degenerate.TailGuard, generated_ids: []const u32, start: usize) ?LoopStop {
    return loopStopOf(guard.degenerateTail(generated_ids, start));
}

fn loopStopOf(tail: ?degenerate.DegenerateTail) ?LoopStop {
    const d = tail orelse return null;
    return .{ .tier = d.tier, .trim_start = d.start };
}

var loop_trim_env: std.atomic.Value(u8) = .init(0);

/// `SUSHI_LOOP_TRIM=0` keeps the whole degenerate tail in the response (diagnostic escape hatch).
pub fn loopTrimEnabled() bool {
    const cached = loop_trim_env.load(.acquire);
    if (cached != 0) return cached == 2;
    const raw = std.c.getenv("SUSHI_LOOP_TRIM");
    const enabled = raw == null or !std.mem.eql(u8, std.mem.sliceTo(raw.?, 0), "0");
    loop_trim_env.store(if (enabled) 2 else 1, .release);
    return enabled;
}

fn swapLoopTrimForTest(next: ?bool) ?bool {
    const encoded: u8 = if (next) |on| (if (on) 2 else 1) else 0;
    const prev = loop_trim_env.swap(encoded, .acq_rel);
    return switch (prev) {
        0 => null,
        1 => false,
        else => true,
    };
}

/// A loop convicted INSIDE an open think block is recoverable once per request: the
/// bound's early-stop line and closer are committed and the model answers. Anything else
/// (answer-side loop, a second loop, no room before `max_tokens`) keeps the ordinary cut.
pub fn loopRecoveryAction(tb: *decode_constraints.ThinkBound, ids: []const u32, completion_tokens: u32, max_tokens: u32, recovered: bool) LoopAction {
    tb.observe(ids);
    if (recovered or tb.fired or !tb.in_think) return .cut;
    if (!decode_constraints.forcedBoundaryCanContinue(completion_tokens, max_tokens, tb.forced.len + 1)) return .cut;
    return .close_thought;
}

/// Terminal finish verdict returned by `token_sink` for the caller to settle via `slot_outcome.finishSlot`.
pub const FinishDecision = struct {
    reason: []const u8,
    details: ?[]const u8 = null,
    trim_start: ?usize = null,
    stop_path: []const u8 = "",
};

/// Result of a token-emission / stop-check step.
pub const EmitOutcome = union(enum) {
    continue_gen,
    finish: FinishDecision,
};

/// Result of pre-tick repetition-loop and thinking-budget guards.
pub const GuardOutcome = union(enum) {
    proceed,
    spent,
    finish: FinishDecision,
};

/// Narrow slot interface consumed by `token_sink` without depending on `Scheduler` or `Slot`.
pub const Target = struct {
    ctx: *anyopaque,
    push_token: *const fn (ctx: *anyopaque, token: u32) void,
    push_token_logprob: ?*const fn (ctx: *anyopaque, token: u32, lp: ?generate_mod.TokenLogprob) void = null,
    publish_constraint_span: *const fn (ctx: *anyopaque, token_index: u32, byte_offset: u32) void,

    allocator: std.mem.Allocator,
    request_id: u64,
    model: ?*model_registry_mod.LoadedModel = null,
    full_prompt: []const u32 = &.{},
    enable_thinking: bool = false,
    eos_token_ids: []const u32 = &.{},
    max_tokens: u32,
    end_turn_at_cap_for_test: bool = false,
    cancelled: *const std.atomic.Value(bool),
    decode_ns: *const u64,
    mtp_publish_decode_ns: *u64,
    completion_tokens: *u32,
    was_pad_only: *bool,
    handover_token: *?u32,
    hosted_needs_toplevel: *bool,

    /// Emits `t` to the downstream output channel unless it duplicates a pre-streamed MTP handover token.
    pub fn pushToken(self: *Target, t: u32) void {
        self.pushTokenWithLogprob(t, null);
    }

    /// Emits `t` and optional aligned logprob to the downstream output channel, freeing `lp_opt` if skipped or unhandled.
    pub fn pushTokenWithLogprob(self: *Target, t: u32, lp_opt: ?generate_mod.TokenLogprob) void {
        if (takeHandoverEcho(self.handover_token, t)) {
            if (lp_opt) |lp| lp.deinit(self.allocator);
            return;
        }
        if (self.push_token_logprob) |cb| {
            cb(self.ctx, t, lp_opt);
        } else {
            if (lp_opt) |lp| lp.deinit(self.allocator);
            self.push_token(self.ctx, t);
        }
    }

    pub fn publishConstraintSpan(self: *Target, span: rp_mod.ConstraintSpan) void {
        self.publish_constraint_span(self.ctx, span.token_index, span.byte_offset);
    }

    pub fn completionTokens(self: *const Target) u32 {
        return @atomicLoad(u32, self.completion_tokens, .monotonic);
    }

    pub fn setCompletionTokens(self: *Target, n: u32) void {
        @atomicStore(u32, self.completion_tokens, n, .monotonic);
    }

    pub fn incCompletionTokens(self: *Target) void {
        const cur = @atomicLoad(u32, self.completion_tokens, .monotonic);
        @atomicStore(u32, self.completion_tokens, cur + 1, .monotonic);
    }
};

/// t1 is on the host once an MTP prefill ends; the first round would only stream it after its
/// verify. An EOS t1 stays with the round, which ends the answer the usual way.
pub fn handoverToken(mtp: bool, completion_tokens: u32, done: bool, t1: u32, eos: []const u32) ?u32 {
    if (!mtp or completion_tokens != 0 or done or spec_types.isEosId(t1, eos)) return null;
    return t1;
}

/// True once, for the first token published after the handover when it is t1 again.
pub fn takeHandoverEcho(handover_token: *?u32, t: u32) bool {
    const h = handover_token.* orelse return false;
    handover_token.* = null;
    if (h == t) return true;
    log.err("[mtp] handover streamed {d} but the first committed token is {d}\n", .{ h, t });
    return false;
}

/// Streams the initial MTP t1 handover token ahead of the first verify round and arms echo deduplication.
pub fn publishHandover(target: *Target, gen: *const Generator) void {
    const t1 = handoverToken(gen.specParadigm() == .autoregressive_mtp, gen.completion_tokens, gen.done, gen.next_token_id, target.eos_token_ids) orelse return;
    target.pushToken(t1);
    target.handover_token.* = t1;
}

/// The decode time charged to the slot between two of its publishes (`decode_ns` moves when a tick it sat in ends),
/// for the planner's stats line: what the loop ran between its ticks (a prefill chunk, a restore) is not in it.
pub fn plannerOutputClock(target: *Target, gen: *Generator) void {
    const decode_ns = @atomicLoad(u64, target.decode_ns, .monotonic);
    const gap_ns = decode_ns -| target.mtp_publish_decode_ns.*;
    target.mtp_publish_decode_ns.* = decode_ns;
    if (!Planner.enabled() or !gen.mtp_planner_owned) return;
    gen.mtp_planner_max_gap_ms = @max(gen.mtp_planner_max_gap_ms, @as(f32, @floatFromInt(gap_ns)) / std.time.ns_per_ms);
}

/// Test-only cap override: turns `"length"` into `"stop"` and stamps `eos_token_ids[0]` as `stop_token`.
pub fn resolveCapReason(end_turn_at_cap_for_test: bool, eos_token_ids: []const u32, gen: ?*Generator, cap_reason: []const u8) []const u8 {
    if (comptime !build_options.test_seams) return cap_reason;
    if (!end_turn_at_cap_for_test or !std.mem.eql(u8, cap_reason, "length") or eos_token_ids.len == 0) return cap_reason;
    if (gen) |g| _ = g.rowStop(eos_token_ids[0]);
    return "stop";
}

fn finishFromGen(target: *const Target, gen: *Generator, stop_path: []const u8) FinishDecision {
    return .{
        .reason = resolveCapReason(target.end_turn_at_cap_for_test, target.eos_token_ids, gen, gen.finish_reason),
        .details = gen.finish_details,
        .stop_path = stop_path,
    };
}

fn finishFromCap(target: *const Target, gen: *Generator, cap_reason: []const u8, stop_path: []const u8) FinishDecision {
    return .{
        .reason = resolveCapReason(target.end_turn_at_cap_for_test, target.eos_token_ids, gen, cap_reason),
        .stop_path = stop_path,
    };
}

fn emitConstraintBeforeToken(target: *Target, gen: *Generator) void {
    // Publish the reasoning->payload boundary BEFORE the token carrying it so a reader handed token i already sees its span.
    if (gen.takeConstraintSpan()) |span| target.publishConstraintSpan(span);
}

fn checkRowLookaheadStop(target: *const Target, gen: *Generator, stop_path: []const u8) EmitOutcome {
    if (gen.rowStop(gen.next_token_id)) {
        return .{ .finish = .{ .reason = "stop", .stop_path = stop_path } };
    }
    if (target.completionTokens() >= target.max_tokens) {
        return .{ .finish = finishFromCap(target, gen, "length", "") };
    }
    return .continue_gen;
}

/// Emits one forced token (from constraint recovery or forced thought close) and advances completion accounting.
pub fn pushForcedToken(target: *Target, t: u32) void {
    target.pushToken(t);
    target.incCompletionTokens();
    if (t != 0) target.was_pad_only.* = false;
}

/// Publishes a committed speculative / block token slice incrementally, checking cancel, `rowStop`, and `max_tokens`.
pub fn emitBlock(target: *Target, gen: *Generator, tokens: []const u32) EmitOutcome {
    emitConstraintBeforeToken(target, gen);
    if (gen.mtp != null and tokens.len > 0) plannerOutputClock(target, gen);
    for (tokens, 0..) |t, i| {
        if (target.cancelled.load(.acquire)) {
            if (gen.mtp != null) log.debug("[mtp-publish] cancelled after round: discarded={d}\n", .{tokens.len - i});
            return .continue_gen;
        }
        if (gen.rowStop(t)) {
            return .{ .finish = .{ .reason = "stop", .stop_path = "spec" } };
        }
        target.pushToken(t);
        target.incCompletionTokens();
        if (t != 0) target.was_pad_only.* = false;
        if (target.completionTokens() >= target.max_tokens) {
            return .{ .finish = finishFromCap(target, gen, "length", "") };
        }
    }
    std.debug.assert(target.completionTokens() == gen.completion_tokens);
    return .continue_gen;
}

/// Emits a speculative round result (`null` finishes with `gen.finish_reason`; non-null delegates to `emitBlock`).
pub fn emitSpeculativeResult(target: *Target, gen: *Generator, result: ?Generator.DrafterStepResult) EmitOutcome {
    const r = result orelse return .{ .finish = finishFromGen(target, gen, "") };
    return emitBlock(target, gen, r.tokens);
}

/// Emits the single token produced by `Generator.next()`, or finishes when `tok_opt == null`.
pub fn emitSerialToken(target: *Target, gen: *Generator, tok_opt: ?u32, planner_force_plain: bool, spec: services_mod.SpecHooks) EmitOutcome {
    const t = tok_opt orelse {
        if (gen.takeLastLogprob()) |lp| lp.deinit(target.allocator);
        return .{ .finish = finishFromGen(target, gen, "") };
    };
    const lp = gen.takeLastLogprob();
    spec.observePlainTick(gen);
    if (Planner.enabled()) {
        if (planner_force_plain) gen.mtp_planner_plain_ticks += 1;
        plannerOutputClock(target, gen);
    }
    emitConstraintBeforeToken(target, gen);
    target.pushTokenWithLogprob(t, lp);
    if (t != 0) target.was_pad_only.* = false;
    target.setCompletionTokens(gen.completion_tokens);
    return .continue_gen;
}

/// Settles the token (or stop) drained from a pipelined `Generator` ahead of batched execution.
pub fn emitPipelineDrain(target: *Target, gen: *Generator, emitted: ?u32) EmitOutcome {
    const tok = emitted orelse {
        target.setCompletionTokens(gen.completion_tokens);
        return .{ .finish = finishFromGen(target, gen, "batch") };
    };
    emitConstraintBeforeToken(target, gen);
    target.pushToken(tok);
    if (Planner.enabled() and gen.mtp_planner_owned) {
        gen.mtp_planner_plain_ticks += 1;
        plannerOutputClock(target, gen);
    }
    if (tok != 0) target.was_pad_only.* = false;
    target.setCompletionTokens(gen.completion_tokens);
    return checkRowLookaheadStop(target, gen, "batch");
}

/// Checks `Generator.checkStop()` on batch entry and returns `.finish` if a pending token stops the row.
pub fn checkBatchEntryStop(target: *Target, gen: *Generator) !EmitOutcome {
    if (try gen.checkStop()) {
        target.setCompletionTokens(gen.completion_tokens);
        return .{ .finish = finishFromGen(target, gen, "batch") };
    }
    return .continue_gen;
}

/// Checks `Generator.checkDispatchStop()` for planner rows and returns `.finish` if a pending token stops the row.
pub fn checkDispatchStop(target: *Target, gen: *Generator) !EmitOutcome {
    if (try gen.checkDispatchStop()) {
        target.setCompletionTokens(gen.completion_tokens);
        return .{ .finish = finishFromGen(target, gen, "batch") };
    }
    return .continue_gen;
}

/// Emits a batched forward's committed `emit` token and updates `next_token_id` from `sampled` (null when cancelled).
pub fn emitBatchedRow(target: *Target, gen: *Generator, emit: u32, sampled: ?i32) EmitOutcome {
    if (emit != 0) target.was_pad_only.* = false;
    const val = sampled orelse return .continue_gen;
    gen.next_token_id = @intCast(val);
    if (Planner.enabled()) plannerOutputClock(target, gen);
    emitConstraintBeforeToken(target, gen);
    target.pushToken(emit);
    target.setCompletionTokens(gen.completion_tokens);
    return checkRowLookaheadStop(target, gen, "batch");
}

const GuardOps = struct {
    ctx: ?*anyopaque = null,
    spec: services_mod.SpecHooks = .{},
    force_constraint_transition: *const fn (?*anyopaque, *Generator, std.mem.Allocator) anyerror!Generator.ConstraintRecovery = defaultForceConstraintTransition,
    commit_forced_tokens: *const fn (?*anyopaque, *Generator, std.mem.Allocator, []const u32) anyerror!Generator.ForcedCommit = defaultCommitForcedTokens,
    resume_after_forced: *const fn (?*anyopaque, services_mod.SpecHooks, *Generator, std.mem.Allocator) anyerror!spec_kind.ResumeOutcome = defaultResumeAfterForced,

    fn defaultForceConstraintTransition(_: ?*anyopaque, gen: *Generator, allocator: std.mem.Allocator) anyerror!Generator.ConstraintRecovery {
        return gen.forceConstraintTransition(allocator);
    }
    fn defaultCommitForcedTokens(_: ?*anyopaque, gen: *Generator, allocator: std.mem.Allocator, forced: []const u32) anyerror!Generator.ForcedCommit {
        return gen.commitForcedTokens(allocator, forced);
    }
    fn defaultResumeAfterForced(_: ?*anyopaque, spec: services_mod.SpecHooks, gen: *Generator, allocator: std.mem.Allocator) anyerror!spec_kind.ResumeOutcome {
        return spec.resumeAfterForced(gen, allocator);
    }

    fn forceConstraintTransition(self: GuardOps, gen: *Generator, allocator: std.mem.Allocator) !Generator.ConstraintRecovery {
        return self.force_constraint_transition(self.ctx, gen, allocator);
    }
    fn commitForcedTokens(self: GuardOps, gen: *Generator, allocator: std.mem.Allocator, forced: []const u32) !Generator.ForcedCommit {
        return self.commit_forced_tokens(self.ctx, gen, allocator, forced);
    }
    fn resumeAfterForced(self: GuardOps, gen: *Generator, allocator: std.mem.Allocator) !spec_kind.ResumeOutcome {
        return self.resume_after_forced(self.ctx, self.spec, gen, allocator);
    }
};

/// Runs the per-tick repetition-loop guard and thinking-budget guard.
/// Clears `hosted_needs_toplevel` on top-level ticks; during hosted ticks defers forced-token injection.
pub fn runLoopGuards(
    target: *Target,
    gen: *Generator,
    in_hosted_tick: bool,
    thinking: services_mod.ThinkingHooks,
    spec: services_mod.SpecHooks,
) !GuardOutcome {
    return runLoopGuardsWith(target, gen, in_hosted_tick, thinking, .{ .spec = spec });
}

fn runLoopGuardsWith(
    target: *Target,
    gen: *Generator,
    in_hosted_tick: bool,
    thinking: services_mod.ThinkingHooks,
    ops: GuardOps,
) !GuardOutcome {
    if (!in_hosted_tick) target.hosted_needs_toplevel.* = false;
    const loop_guard_start = gen.loopGuardStart();
    if (loopStopDecisionTracked(&gen.loop_guard, gen.generated_ids.items, loop_guard_start)) |relative_stop| {
        if (gen.hasPrePayloadConstraint()) {
            switch (try ops.forceConstraintTransition(gen, target.allocator)) {
                .committed => |boundary| {
                    pushForcedToken(target, boundary);
                    std.debug.assert(target.completionTokens() == gen.completion_tokens);
                    log.warn("[grammar] reasoning boundary forced after repetition loop at {d} generated tokens req={d}\n", .{ gen.generated_ids.items.len - 1, target.request_id });
                    return .spent;
                },
                .activated => return .spent,
                .refused => {},
            }
        }
        if (try closeThoughtOnLoopWith(target, gen, in_hosted_tick, thinking, ops)) |outcome| return outcome;
        var stop = relative_stop;
        stop.trim_start += loop_guard_start;
        // Never cut silently: log tier and trim point alongside the request id.
        log.warn("[loop-stop] degenerate tail loop cut after {d} generated tokens (finish_reason={s} details={s} tier={s} trim_start={d}) req={d}\n", .{
            gen.generated_ids.items.len, stop.finish_reason, stop.finish_details,
            @tagName(stop.tier),         stop.trim_start,    target.request_id,
        });
        return .{ .finish = .{
            .reason = resolveCapReason(target.end_turn_at_cap_for_test, target.eos_token_ids, gen, stop.finish_reason),
            .details = stop.finish_details,
            .trim_start = if (loopTrimEnabled()) stop.trim_start else null,
        } };
    }
    return thinkBoundTickWith(target, gen, in_hosted_tick, ops);
}

fn closeThoughtOnLoopWith(
    target: *Target,
    gen: *Generator,
    in_hosted_tick: bool,
    thinking: services_mod.ThinkingHooks,
    ops: GuardOps,
) !?GuardOutcome {
    var lazy: ?decode_constraints.ThinkBound = null;
    defer if (lazy) |b| target.allocator.free(b.forced);
    const tb: *decode_constraints.ThinkBound = gen.sampling.think_bound orelse blk: {
        const model = target.model orelse return null;
        const tok = model.tokenizer orelse return null;
        lazy = thinking.closeBound(target.allocator, model, tok, target.full_prompt, target.enable_thinking) orelse return null;
        break :blk &lazy.?;
    };
    if (loopRecoveryAction(tb, gen.generated_ids.items, gen.completion_tokens, gen.max_tokens, gen.think_closed_by_loop) == .cut) return null;
    if (in_hosted_tick) {
        // Defer forced-token thought close to the next top-level tick so `commitForcedTokens` never enters
        // `beginWide()` while another execution is suspended.
        target.hosted_needs_toplevel.* = true;
        return .spent;
    }
    log.warn("[loop-recover] repetition loop inside the thought at {d} generated tokens; closing it req={d}\n", .{ gen.generated_ids.items.len, target.request_id });
    tb.fired = true;
    gen.think_closed_by_loop = true;
    return try commitThoughtCloseWith(target, gen, tb.forced, ops);
}

fn thinkBoundTickWith(
    target: *Target,
    gen: *Generator,
    in_hosted_tick: bool,
    ops: GuardOps,
) !GuardOutcome {
    const tb = gen.sampling.think_bound orelse return .proceed;
    tb.observe(gen.generated_ids.items);
    if (!tb.due()) return .proceed;
    if (in_hosted_tick) {
        target.hosted_needs_toplevel.* = true;
        return .spent;
    }
    tb.fired = true;
    if (!decode_constraints.forcedBoundaryCanContinue(gen.completion_tokens, gen.max_tokens, tb.forced.len + 1)) {
        log.warn("[think-bound] budget {d} reached with no room to close the thought (max_tokens {d}) req={d}\n", .{ tb.budget, gen.max_tokens, target.request_id });
        return .proceed;
    }
    // A resumed drafter publishes the last forced token immediately,
    // while serial decoding leaves it pending.
    const triggered_at = tb.cursor;
    const outcome = try commitThoughtCloseWith(target, gen, tb.forced, ops);
    if (outcome == .spent) {
        log.info("[think-bound] reasoning budget {d} reached at {d} generated tokens; thought closed req={d}\n", .{ tb.budget, triggered_at, target.request_id });
    }
    return outcome;
}

/// Commits `forced` (early-stop line, closer, separator) through the model and resumes MTP/drafter or decodes regular.
fn commitThoughtCloseWith(
    target: *Target,
    gen: *Generator,
    forced: []const u32,
    ops: GuardOps,
) !GuardOutcome {
    const r = try ops.commitForcedTokens(gen, target.allocator, forced);
    defer target.allocator.free(r.emitted);
    for (r.emitted) |t| pushForcedToken(target, t);
    std.debug.assert(target.completionTokens() == gen.completion_tokens);
    if (r.stopped) return .{ .finish = finishFromGen(target, gen, "") };
    switch (try ops.resumeAfterForced(gen, target.allocator)) {
        .resumed => |closer_opt| {
            if (closer_opt) |closer| {
                pushForcedToken(target, closer);
                std.debug.assert(target.completionTokens() == gen.completion_tokens);
            }
            return .spent;
        },
        .stopped => return .{ .finish = finishFromGen(target, gen, "") },
        .refused => {},
    }
    gen.spec_disabled_runtime = true;
    gen.spec_disable_reason = .think_bound;
    return .spent;
}

// ── Tests ──

const testing = std.testing;

const SinkFixture = struct {
    allocator: std.mem.Allocator,
    tokens: std.ArrayList(u32) = .empty,
    events: std.ArrayList(Event) = .empty,
    cancelled: std.atomic.Value(bool) = .init(false),
    decode_ns: u64 = 0,
    mtp_publish_decode_ns: u64 = 0,
    completion_tokens: u32 = 0,
    was_pad_only: bool = true,
    handover_token: ?u32 = null,
    hosted_needs_toplevel: bool = false,
    eos: []const u32 = &.{},
    max_tokens: u32 = 100,
    end_turn_at_cap_for_test: bool = false,
    model: ?*model_registry_mod.LoadedModel = null,
    full_prompt: []const u32 = &.{},
    enable_thinking: bool = false,

    const Event = union(enum) {
        span: rp_mod.ConstraintSpan,
        token: u32,
    };

    fn deinit(self: *SinkFixture) void {
        self.tokens.deinit(self.allocator);
        self.events.deinit(self.allocator);
    }

    fn target(self: *SinkFixture) Target {
        return .{
            .ctx = self,
            .push_token = pushTokenCb,
            .publish_constraint_span = publishSpanCb,
            .allocator = self.allocator,
            .request_id = 42,
            .model = self.model,
            .full_prompt = self.full_prompt,
            .enable_thinking = self.enable_thinking,
            .eos_token_ids = self.eos,
            .max_tokens = self.max_tokens,
            .end_turn_at_cap_for_test = self.end_turn_at_cap_for_test,
            .cancelled = &self.cancelled,
            .decode_ns = &self.decode_ns,
            .mtp_publish_decode_ns = &self.mtp_publish_decode_ns,
            .completion_tokens = &self.completion_tokens,
            .was_pad_only = &self.was_pad_only,
            .handover_token = &self.handover_token,
            .hosted_needs_toplevel = &self.hosted_needs_toplevel,
        };
    }

    fn pushTokenCb(ctx: *anyopaque, t: u32) void {
        const self: *SinkFixture = @ptrCast(@alignCast(ctx));
        self.tokens.append(self.allocator, t) catch unreachable;
        self.events.append(self.allocator, .{ .token = t }) catch unreachable;
    }

    fn publishSpanCb(ctx: *anyopaque, token_index: u32, byte_offset: u32) void {
        const self: *SinkFixture = @ptrCast(@alignCast(ctx));
        self.events.append(self.allocator, .{ .span = .{ .token_index = token_index, .byte_offset = byte_offset } }) catch unreachable;
    }
};

fn testGen(eos: []const u32) Generator {
    return .{
        .xfm = undefined,
        .ctx = undefined,
        .tok = undefined,
        .next_token_id = 0,
        .step = 0,
        .max_tokens = 100,
        .sampling = .{},
        .prompt_tokens = 0,
        .completion_tokens = 0,
        .finish_reason = "length",
        .done = false,
        .eos_token_ids = eos,
        .generated_ids = .empty,
        .timeout_ns = 0,
        .timer = io_util.Stopwatch.init(testing.io),
        .opts = .{},
    };
}

test "token_sink: emitBlock handles EOS via rowStop, leaves it out of count, and reports stop_path=spec" {
    var eos = [_]u32{ 248046, 248044 };
    var gen = testGen(&eos);
    var fix = SinkFixture{ .allocator = testing.allocator, .eos = &eos, .max_tokens = 100 };
    defer fix.deinit();
    var target = fix.target();

    switch (emitBlock(&target, &gen, &.{ 1510, 248046 })) {
        .finish => |d| {
            try testing.expectEqualStrings("stop", d.reason);
            try testing.expectEqualStrings("spec", d.stop_path);
        },
        .continue_gen => return error.TestExpectedFinish,
    }
    try testing.expectEqual(@as(?u32, 248046), gen.stop_token);
    try testing.expectEqual(@as(u32, 1), fix.completion_tokens);
    try testing.expect(!fix.was_pad_only);
    try testing.expectEqualSlices(u32, &.{1510}, fix.tokens.items);

    gen.stop_token = null;
    fix.completion_tokens = 1;
    gen.completion_tokens = 3;
    try testing.expectEqual(EmitOutcome.continue_gen, emitBlock(&target, &gen, &.{ 5, 6 }));
    try testing.expectEqual(@as(?u32, null), gen.stop_token);
    try testing.expectEqual(@as(u32, 3), fix.completion_tokens);
}

test "token_sink: max_tokens and end_turn_at_cap_for_test across block, serial, drain, and batch paths" {
    var eos = [_]u32{999};

    // 1. Plain max_tokens without test override -> "length", no stop_token.
    {
        var gen = testGen(&eos);
        var fix = SinkFixture{ .allocator = testing.allocator, .eos = &eos, .max_tokens = 2 };
        defer fix.deinit();
        var target = fix.target();
        gen.completion_tokens = 2;
        switch (emitBlock(&target, &gen, &.{ 10, 20 })) {
            .finish => |d| {
                try testing.expectEqualStrings("length", d.reason);
                try testing.expectEqualStrings("", d.stop_path);
            },
            .continue_gen => return error.TestExpectedFinish,
        }
        try testing.expectEqual(@as(?u32, null), gen.stop_token);
    }

    // 2. end_turn_at_cap_for_test rewrites "length" -> "stop" and stamps eos_token_ids[0] across emitters.
    {
        var gen = testGen(&eos);
        var fix = SinkFixture{ .allocator = testing.allocator, .eos = &eos, .max_tokens = 2, .end_turn_at_cap_for_test = true };
        defer fix.deinit();
        var target = fix.target();
        switch (emitBlock(&target, &gen, &.{ 10, 20 })) {
            .finish => |d| try testing.expectEqualStrings("stop", d.reason),
            .continue_gen => return error.TestExpectedFinish,
        }
        try testing.expectEqual(@as(?u32, 999), gen.stop_token);
    }

    // 3. emitSerialToken(null) and emitPipelineDrain(null) and emitBatchedRow at cap.
    {
        var gen = testGen(&eos);
        gen.finish_reason = "length";
        var fix = SinkFixture{ .allocator = testing.allocator, .eos = &eos, .max_tokens = 1, .end_turn_at_cap_for_test = true };
        defer fix.deinit();
        var target = fix.target();
        switch (emitSerialToken(&target, &gen, null, false, .{})) {
            .finish => |d| try testing.expectEqualStrings("stop", d.reason),
            .continue_gen => return error.TestExpectedFinish,
        }
        try testing.expectEqual(@as(?u32, 999), gen.stop_token);

        gen.stop_token = null;
        gen.completion_tokens = 1;
        switch (emitBatchedRow(&target, &gen, 55, 77)) {
            .finish => |d| try testing.expectEqualStrings("stop", d.reason),
            .continue_gen => return error.TestExpectedFinish,
        }
        try testing.expectEqual(@as(?u32, 999), gen.stop_token);
        try testing.expectEqualSlices(u32, &.{55}, fix.tokens.items);

        gen.stop_token = null;
        switch (emitPipelineDrain(&target, &gen, null)) {
            .finish => |d| {
                try testing.expectEqualStrings("stop", d.reason);
                try testing.expectEqualStrings("batch", d.stop_path);
            },
            .continue_gen => return error.TestExpectedFinish,
        }
        try testing.expectEqual(@as(?u32, 999), gen.stop_token);
    }
}

test "token_sink: rowStop and was_pad_only preserve pad-only flag until a non-zero token commits" {
    var eos = [_]u32{2};
    var gen = testGen(&eos);
    var fix = SinkFixture{ .allocator = testing.allocator, .eos = &eos, .max_tokens = 10 };
    defer fix.deinit();
    var target = fix.target();

    try testing.expect(!gen.rowStop(0));
    gen.completion_tokens = 2;
    try testing.expectEqual(EmitOutcome.continue_gen, emitBlock(&target, &gen, &.{ 0, 0 }));
    try testing.expect(fix.was_pad_only);

    // Cancelled batched row still clears was_pad_only on non-zero emit.
    try testing.expectEqual(EmitOutcome.continue_gen, emitBatchedRow(&target, &gen, 11, null));
    try testing.expect(!fix.was_pad_only);
    try testing.expectEqual(@as(usize, 2), fix.tokens.items.len);

    // Non-EOS lookahead stays continue_gen, EOS lookahead finishes with stop_path="batch".
    gen.completion_tokens = 3;
    try testing.expectEqual(EmitOutcome.continue_gen, emitPipelineDrain(&target, &gen, 0));
    try testing.expectEqual(@as(u32, 3), fix.completion_tokens);
    gen.next_token_id = 2;
    gen.completion_tokens = 4;
    switch (emitPipelineDrain(&target, &gen, 12)) {
        .finish => |d| {
            try testing.expectEqualStrings("stop", d.reason);
            try testing.expectEqualStrings("batch", d.stop_path);
        },
        .continue_gen => return error.TestExpectedFinish,
    }
    try testing.expectEqual(@as(?u32, 2), gen.stop_token);
}

test "token_sink: constraintPayloadStart span is published strictly before pushToken" {
    var xfm = @import("../test_support.zig").testTrunk("qwen3");
    var gen = testGen(&.{});
    gen.xfm = &xfm;
    var constraint: decode_constraints.Constraint = .{
        .grammar = undefined,
        .token_bytes = undefined,
        .mask_buf = &.{},
        .proto = null,
        .pstate = .{ .phase = .json_body },
        .pending_span = .{ .token_index = 0, .byte_offset = 3 },
    };
    gen.sampling = .{ .constraint = &constraint };
    gen.completion_tokens = 1;

    var fix = SinkFixture{ .allocator = testing.allocator };
    defer fix.deinit();
    var target = fix.target();

    try testing.expectEqual(EmitOutcome.continue_gen, emitSerialToken(&target, &gen, 88, false, .{}));
    try testing.expectEqual(@as(?rp_mod.ConstraintSpan, null), constraint.pending_span);
    try testing.expectEqual(@as(usize, 2), fix.events.items.len);
    try testing.expectEqual(SinkFixture.Event{ .span = .{ .token_index = 0, .byte_offset = 3 } }, fix.events.items[0]);
    try testing.expectEqual(SinkFixture.Event{ .token = 88 }, fix.events.items[1]);

    // Same ordering invariant on emitBlock.
    constraint.pending_span = .{ .token_index = 1, .byte_offset = 0 };
    gen.completion_tokens = 2;
    try testing.expectEqual(EmitOutcome.continue_gen, emitBlock(&target, &gen, &.{89}));
    try testing.expectEqual(@as(usize, 4), fix.events.items.len);
    try testing.expectEqual(SinkFixture.Event{ .span = .{ .token_index = 1, .byte_offset = 0 } }, fix.events.items[2]);
    try testing.expectEqual(SinkFixture.Event{ .token = 89 }, fix.events.items[3]);
}

test "token_sink: handoverToken and takeHandoverEcho deduplicate pre-streamed t1 once" {
    const eos = [_]u32{ 2, 7 };
    try testing.expectEqual(@as(?u32, 42), handoverToken(true, 0, false, 42, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(true, 0, false, 7, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(false, 0, false, 42, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(true, 1, false, 42, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(true, 0, true, 42, &eos));

    var fix = SinkFixture{ .allocator = testing.allocator, .eos = &eos };
    defer fix.deinit();
    var target = fix.target();
    var gen = testGen(&eos);
    if (comptime @import("../arch/drafter.zig").Drafter.has("qwen4")) {
        var dummy_trunk = @import("../test_support.zig").testTrunk("qwen4_exp");
        gen.mtp = generate_mod.MtpHeadRef.of(@field(@import("../arch/meta.zig").Tag, "qwen4"), &dummy_trunk);
        gen.next_token_id = 42;
        publishHandover(&target, &gen);
        try testing.expectEqual(@as(?u32, 42), fix.handover_token);
        try testing.expectEqualSlices(u32, &.{42}, fix.tokens.items);

        // First block echoes 42 then emits 43; 42 is swallowed from out_buf, but both count.
        gen.completion_tokens = 2;
        try testing.expectEqual(EmitOutcome.continue_gen, emitBlock(&target, &gen, &.{ 42, 43 }));
        try testing.expectEqual(@as(?u32, null), fix.handover_token);
        try testing.expectEqualSlices(u32, &.{ 42, 43 }, fix.tokens.items);
        try testing.expectEqual(@as(u32, 2), fix.completion_tokens);
    }

    var ht: ?u32 = 42;
    try testing.expect(takeHandoverEcho(&ht, 42));
    try testing.expectEqual(@as(?u32, null), ht);
    try testing.expect(!takeHandoverEcho(&ht, 42));
    ht = 42;
    try testing.expect(!takeHandoverEcho(&ht, 43));
    try testing.expectEqual(@as(?u32, null), ht);
}

test "token_sink: plannerOutputClock tracks decode gap between publishes" {
    var gen = testGen(&.{});
    gen.mtp_planner_owned = true;
    gen.mtp_planner_max_gap_ms = 0;

    var fix = SinkFixture{ .allocator = testing.allocator };
    defer fix.deinit();
    var target = fix.target();

    plannerOutputClock(&target, &gen);
    fix.decode_ns += 40 * std.time.ns_per_ms;
    plannerOutputClock(&target, &gen);
    try testing.expectEqual(@as(f32, 40), gen.mtp_planner_max_gap_ms);
    plannerOutputClock(&target, &gen);
    fix.decode_ns += 10 * std.time.ns_per_ms;
    plannerOutputClock(&target, &gen);
    try testing.expectEqual(@as(f32, 40), gen.mtp_planner_max_gap_ms);
}

const TestGuardOps = struct {
    commit_calls: u32 = 0,
    commit_stopped: bool = false,
    commit_emitted: []const u32 = &.{},
    drafter_resumed: ?u32 = null,
    drafter_stopped: bool = false,
    mtp_resumed: bool = false,
    constraint_recovery: Generator.ConstraintRecovery = .refused,

    fn forceConstraintTransition(self: *@This(), gen: *Generator, allocator: std.mem.Allocator) !Generator.ConstraintRecovery {
        if (self.constraint_recovery == .committed) {
            const tok = self.constraint_recovery.committed;
            try gen.generated_ids.append(allocator, tok);
            gen.completion_tokens += 1;
            return self.constraint_recovery;
        }
        return gen.forceConstraintTransition(allocator);
    }

    fn commitForcedTokens(self: *@This(), gen: *Generator, allocator: std.mem.Allocator, _: []const u32) !Generator.ForcedCommit {
        self.commit_calls += 1;
        for (self.commit_emitted) |t| {
            try gen.generated_ids.append(allocator, t);
            gen.completion_tokens += 1;
        }
        const copy = try allocator.dupe(u32, self.commit_emitted);
        return .{ .emitted = copy, .stopped = self.commit_stopped };
    }

    fn resumeAfterForced(
        self: *@This(),
        gen: *Generator,
        allocator: std.mem.Allocator,
    ) !spec_kind.ResumeOutcome {
        if (gen.drafter_on) {
            if (self.drafter_stopped) return .stopped;
            if (self.drafter_resumed) |closer| {
                try gen.generated_ids.append(allocator, closer);
                gen.completion_tokens += 1;
                return .{ .resumed = closer };
            }
            return .refused;
        }
        return if (self.mtp_resumed) .{ .resumed = null } else .refused;
    }

    fn guardOps(self: *@This()) GuardOps {
        const Wrap = struct {
            fn force(ctx: ?*anyopaque, gen: *Generator, allocator: std.mem.Allocator) anyerror!Generator.ConstraintRecovery {
                const s: *TestGuardOps = @ptrCast(@alignCast(ctx.?));
                return s.forceConstraintTransition(gen, allocator);
            }
            fn commit(ctx: ?*anyopaque, gen: *Generator, allocator: std.mem.Allocator, forced: []const u32) anyerror!Generator.ForcedCommit {
                const s: *TestGuardOps = @ptrCast(@alignCast(ctx.?));
                return s.commitForcedTokens(gen, allocator, forced);
            }
            fn res(ctx: ?*anyopaque, _: services_mod.SpecHooks, gen: *Generator, allocator: std.mem.Allocator) anyerror!spec_kind.ResumeOutcome {
                const s: *TestGuardOps = @ptrCast(@alignCast(ctx.?));
                return s.resumeAfterForced(gen, allocator);
            }
        };
        return .{
            .ctx = self,
            .force_constraint_transition = Wrap.force,
            .commit_forced_tokens = Wrap.commit,
            .resume_after_forced = Wrap.res,
        };
    }
};

test "token_sink: loop guard recovery vs cut, constraint activation, and think-bound close" {
    const FakeOps = TestGuardOps;

    // 1. Answer-side loop (not in think) -> loop cut with trim_start and repetition_loop details.
    {
        var gen = testGen(&.{});
        defer gen.generated_ids.deinit(testing.allocator);
        for (0..50) |_| try gen.generated_ids.appendSlice(testing.allocator, &.{ 7, 8, 9 });
        gen.completion_tokens = @intCast(gen.generated_ids.items.len);
        gen.max_tokens = 512;
        var fix = SinkFixture{ .allocator = testing.allocator, .max_tokens = 512 };
        defer fix.deinit();
        var target = fix.target();
        var ops = FakeOps{};
        switch (try runLoopGuardsWith(&target, &gen, false, .{}, ops.guardOps())) {
            .finish => |d| {
                try testing.expectEqualStrings("stop", d.reason);
                try testing.expectEqualStrings("repetition_loop", d.details.?);
                try testing.expect(d.trim_start != null);
            },
            else => return error.TestExpectedFinish,
        }
        try testing.expectEqual(@as(u32, 0), ops.commit_calls);
    }

    // 2. Loop inside open think block recovers via closeThoughtOnLoop when non-hosted.
    {
        const forced = [_]u32{ 99, 100 };
        var tb: decode_constraints.ThinkBound = .{ .budget = 1000, .opener_id = 10, .closer_id = 100, .forced = &forced, .in_think = true };
        var gen = testGen(&.{});
        defer gen.generated_ids.deinit(testing.allocator);
        gen.sampling = .{ .think_bound = &tb };
        gen.max_tokens = 512;
        for (0..50) |_| try gen.generated_ids.appendSlice(testing.allocator, &.{ 7, 8, 9 });
        gen.completion_tokens = @intCast(gen.generated_ids.items.len);

        var fix = SinkFixture{ .allocator = testing.allocator, .max_tokens = 512, .completion_tokens = gen.completion_tokens };
        defer fix.deinit();
        var target = fix.target();
        var ops = FakeOps{ .commit_emitted = &.{ 99, 100 } };

        try testing.expectEqual(GuardOutcome.spent, try runLoopGuardsWith(&target, &gen, false, .{}, ops.guardOps()));
        try testing.expectEqual(@as(u32, 1), ops.commit_calls);
        try testing.expect(tb.fired);
        try testing.expect(gen.think_closed_by_loop);
        try testing.expect(gen.spec_disabled_runtime);
        try testing.expectEqual(mtp_plan.SpecDisableReason.think_bound, gen.spec_disable_reason);
        try testing.expectEqualSlices(u32, &.{ 99, 100 }, fix.tokens.items);
        try testing.expect(!fix.was_pad_only);
    }

    // 3. Hosted tick defers both think-bound close and loop-inside-think recovery without committing forced tokens.
    {
        const forced = [_]u32{ 99, 100 };
        var tb: decode_constraints.ThinkBound = .{ .budget = 4, .opener_id = 10, .closer_id = 100, .forced = &forced, .in_think = true };
        var gen = testGen(&.{});
        defer gen.generated_ids.deinit(testing.allocator);
        gen.sampling = .{ .think_bound = &tb };
        gen.max_tokens = 64;
        try gen.generated_ids.appendSlice(testing.allocator, &.{ 1, 2, 3, 4 });
        gen.completion_tokens = 4;

        var fix = SinkFixture{ .allocator = testing.allocator, .max_tokens = 64, .completion_tokens = 4 };
        defer fix.deinit();
        var target = fix.target();
        var ops = FakeOps{};

        try testing.expectEqual(GuardOutcome.spent, try runLoopGuardsWith(&target, &gen, true, .{}, ops.guardOps()));
        try testing.expect(fix.hosted_needs_toplevel);
        try testing.expect(!tb.fired);
        try testing.expectEqual(@as(u32, 0), ops.commit_calls);

        // Next top-level tick clears hosted_needs_toplevel and fires thinkBoundTick -> drafter resumes with closer.
        gen.drafter_on = true;
        ops.commit_emitted = &.{99};
        ops.drafter_resumed = 100;
        try testing.expectEqual(GuardOutcome.spent, try runLoopGuardsWith(&target, &gen, false, .{}, ops.guardOps()));
        try testing.expect(!fix.hosted_needs_toplevel);
        try testing.expect(tb.fired);
        try testing.expect(!gen.spec_disabled_runtime);
        try testing.expectEqualSlices(u32, &.{ 99, 100 }, fix.tokens.items);
    }

    // 4. Pre-payload constraint recovery on loop: `.committed` emits forced boundary token and spends tick.
    {
        var gen = testGen(&.{});
        defer gen.generated_ids.deinit(testing.allocator);
        for (0..50) |_| try gen.generated_ids.appendSlice(testing.allocator, &.{ 7, 8, 9 });
        gen.completion_tokens = @intCast(gen.generated_ids.items.len);
        gen.max_tokens = 512;
        var proto = rp_mod.Protocol{};
        var constraint: decode_constraints.Constraint = .{
            .grammar = undefined,
            .token_bytes = undefined,
            .mask_buf = &.{},
            .proto = &proto,
            .pstate = .{ .phase = .choice },
        };
        gen.sampling = .{ .constraint = &constraint };

        var fix = SinkFixture{ .allocator = testing.allocator, .max_tokens = 512, .completion_tokens = gen.completion_tokens };
        defer fix.deinit();
        var target = fix.target();
        var ops = FakeOps{ .constraint_recovery = .{ .committed = 777 } };
        try testing.expectEqual(GuardOutcome.spent, try runLoopGuardsWith(&target, &gen, false, .{}, ops.guardOps()));
        try testing.expectEqualSlices(u32, &.{777}, fix.tokens.items);
        try testing.expectEqual(gen.completion_tokens, fix.completion_tokens);
    }

    // 5. Real `forceConstraintTransition` `.activated` when `open_cursor == 0` in `.choice` phase.
    {
        var gen = testGen(&.{});
        defer gen.generated_ids.deinit(testing.allocator);
        for (0..50) |_| try gen.generated_ids.appendSlice(testing.allocator, &.{ 7, 8, 9 });
        gen.completion_tokens = @intCast(gen.generated_ids.items.len);
        gen.max_tokens = 512;
        var proto = rp_mod.Protocol{};
        var constraint: decode_constraints.Constraint = .{
            .grammar = undefined,
            .token_bytes = undefined,
            .mask_buf = &.{},
            .proto = &proto,
            .pstate = .{ .phase = .choice, .open_cursor = 0 },
        };
        gen.sampling = .{ .constraint = &constraint };

        var fix = SinkFixture{ .allocator = testing.allocator, .max_tokens = 512, .completion_tokens = gen.completion_tokens };
        defer fix.deinit();
        var target = fix.target();
        try testing.expectEqual(GuardOutcome.spent, try runLoopGuards(&target, &gen, false, .{}, .{}));
        try testing.expectEqual(rp_mod.Phase.json_body, constraint.pstate.phase);
        try testing.expect(constraint.pending_span != null);
    }

    // 6. Think-bound with insufficient room returns `.proceed` and marks `tb.fired` without closing.
    {
        const forced = [_]u32{ 99, 100 };
        var tb: decode_constraints.ThinkBound = .{ .budget = 4, .opener_id = 10, .closer_id = 100, .forced = &forced, .in_think = true };
        var gen = testGen(&.{});
        defer gen.generated_ids.deinit(testing.allocator);
        gen.sampling = .{ .think_bound = &tb };
        gen.max_tokens = 6;
        try gen.generated_ids.appendSlice(testing.allocator, &.{ 1, 2, 3, 4 });
        gen.completion_tokens = 4;

        var fix = SinkFixture{ .allocator = testing.allocator, .max_tokens = 6, .completion_tokens = 4 };
        defer fix.deinit();
        var target = fix.target();
        var ops = FakeOps{};
        try testing.expectEqual(GuardOutcome.proceed, try runLoopGuardsWith(&target, &gen, false, .{}, ops.guardOps()));
        try testing.expect(tb.fired);
        try testing.expectEqual(@as(u32, 0), ops.commit_calls);
    }
}

test "token_sink: closeThoughtOnLoopWith lazily initializes think_bound via ThinkingHooks when null" {
    const tokenizer_mod = @import("../text_chat.zig").tokenizer;
    var reg = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("lazy-tb", "/lazy-tb", 1);
    var tok = tokenizer_mod.Tokenizer.initEmpty(testing.allocator);
    defer tok.deinit();
    entry.tokenizer = &tok;
    defer entry.tokenizer = null;

    const prompt = [_]u32{ 11, 12 };
    const Hook = struct {
        var calls: u32 = 0;
        var expected_model: ?*model_registry_mod.LoadedModel = null;
        var expected_tok: ?*const tokenizer_mod.Tokenizer = null;
        var expected_prompt: []const u32 = &.{};

        fn closeBound(
            alloc: std.mem.Allocator,
            model: *model_registry_mod.LoadedModel,
            t: *const tokenizer_mod.Tokenizer,
            p: []const u32,
            enable_thinking: bool,
        ) ?decode_constraints.ThinkBound {
            if (model != expected_model.? or t != expected_tok.?) return null;
            if (!std.mem.eql(u32, p, expected_prompt) or !enable_thinking) return null;
            calls += 1;
            const forced = alloc.dupe(u32, &.{ 99, 100 }) catch return null;
            return .{ .budget = 1000, .opener_id = 10, .closer_id = 100, .forced = forced, .in_think = true };
        }
    };
    Hook.calls = 0;
    Hook.expected_model = entry;
    Hook.expected_tok = &tok;
    Hook.expected_prompt = &prompt;

    var gen = testGen(&.{});
    defer gen.generated_ids.deinit(testing.allocator);
    gen.max_tokens = 512;
    for (0..50) |_| try gen.generated_ids.appendSlice(testing.allocator, &.{ 7, 8, 9 });
    gen.completion_tokens = @intCast(gen.generated_ids.items.len);
    try testing.expectEqual(@as(?*decode_constraints.ThinkBound, null), gen.sampling.think_bound);

    var fix = SinkFixture{
        .allocator = testing.allocator,
        .max_tokens = 512,
        .completion_tokens = gen.completion_tokens,
        .model = entry,
        .full_prompt = &prompt,
        .enable_thinking = true,
    };
    defer fix.deinit();
    var target = fix.target();
    var ops = TestGuardOps{ .commit_emitted = &.{ 99, 100 } };
    const thinking: services_mod.ThinkingHooks = .{ .loop_close_bound = services_mod.ThinkingHooks.wrapLoopCloseBound(Hook.closeBound) };

    try testing.expectEqual(GuardOutcome.spent, try runLoopGuardsWith(&target, &gen, false, thinking, ops.guardOps()));
    try testing.expectEqual(@as(u32, 1), Hook.calls);
    try testing.expectEqual(@as(u32, 1), ops.commit_calls);
    try testing.expect(gen.think_closed_by_loop);
    try testing.expect(gen.spec_disabled_runtime);
    try testing.expectEqual(mtp_plan.SpecDisableReason.think_bound, gen.spec_disable_reason);
    try testing.expectEqualSlices(u32, &.{ 99, 100 }, fix.tokens.items);
    try testing.expect(!fix.was_pad_only);
    try testing.expectEqual(@as(?*decode_constraints.ThinkBound, null), gen.sampling.think_bound);
}

test "token_sink: loopTrimEnabled initializes atomically across concurrent callers" {
    const saved = swapLoopTrimForTest(null);
    defer _ = swapLoopTrimForTest(saved);

    const Runner = struct {
        var mismatches: std.atomic.Value(u32) = .init(0);
        fn run(expected: bool) void {
            for (0..200) |_| {
                if (loopTrimEnabled() != expected) _ = mismatches.fetchAdd(1, .monotonic);
            }
        }
    };
    Runner.mismatches.store(0, .release);
    const expected = loopTrimEnabled();
    _ = swapLoopTrimForTest(null);

    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Runner.run, .{expected});
    for (&threads) |t| t.join();
    try testing.expectEqual(@as(u32, 0), Runner.mismatches.load(.acquire));
}

test "L-84: token_sink propagates stall timeout finish_reason=length and finish_details=timeout" {
    var gen: Generator = undefined;
    gen.step = 0;
    gen.max_tokens = 64;
    gen.completion_tokens = 0;
    gen.done = false;
    gen.finish_reason = "stop";
    gen.finish_details = null;
    gen.next_token_id = 1;
    gen.eos_token_ids = &.{2};
    gen.generated_ids = .empty;
    gen.timeout_ns = 1;
    gen.stall = .{ .last_progress_ns = 0, .last_progress_count = 0 };
    gen.timer = io_util.Stopwatch.init(testing.io);
    while (gen.timer.read() == 0) {}

    var fix = SinkFixture{ .allocator = testing.allocator, .max_tokens = 64 };
    defer fix.deinit();
    var target = fix.target();
    const out = try checkDispatchStop(&target, &gen);
    switch (out) {
        .finish => |d| {
            try testing.expectEqualStrings("length", d.reason);
            try testing.expectEqualStrings("timeout", d.details.?);
        },
        .continue_gen => return error.TestUnexpectedResult,
    }
}

test "token_sink: thinkBoundTickWith logs pre-close trigger position for serial and resumed drafter, and skips log on stopped close" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;

    const prev_level = log.getLevel();
    defer log.setLevel(prev_level);
    log.setLevel(.info);
    defer log.closeFile();

    const forced = [_]u32{ 98, 99, 100 };

    // 1. Serial decoding: commitForcedTokens emits forced[0..2] (last forced token pending),
    //    yet the log reports the pre-close trigger position (4, not 6).
    {
        const p = try std.fmt.bufPrint(&path_buf, "{s}/serial.log", .{dir});
        try log.openFile(p, 0);
        var tb: decode_constraints.ThinkBound = .{ .budget = 4, .opener_id = 10, .closer_id = 100, .forced = &forced, .in_think = true };
        var gen = testGen(&.{});
        defer gen.generated_ids.deinit(testing.allocator);
        gen.sampling = .{ .think_bound = &tb };
        gen.max_tokens = 64;
        try gen.generated_ids.appendSlice(testing.allocator, &.{ 1, 2, 3, 4 });
        gen.completion_tokens = 4;

        var fix = SinkFixture{ .allocator = testing.allocator, .max_tokens = 64, .completion_tokens = 4 };
        defer fix.deinit();
        var target = fix.target();
        var ops = TestGuardOps{ .commit_emitted = &.{ 98, 99 } };

        try testing.expectEqual(GuardOutcome.spent, try thinkBoundTickWith(&target, &gen, false, ops.guardOps()));
        try testing.expectEqual(@as(usize, 6), gen.generated_ids.items.len);
        log.closeFile();

        const got = try tmp.dir.readFileAlloc(testing.io, "serial.log", testing.allocator, .limited(4096));
        defer testing.allocator.free(got);
        try testing.expect(std.mem.indexOf(u8, got, "[think-bound] reasoning budget 4 reached at 4 generated tokens; thought closed req=42") != null);
    }

    // 2. Resumed drafter: publishes the last forced closer immediately (7 generated_ids total),
    //    yet the log still reports the exact same pre-close trigger position (4, not 7).
    {
        const p = try std.fmt.bufPrint(&path_buf, "{s}/drafter.log", .{dir});
        try log.openFile(p, 0);
        var tb: decode_constraints.ThinkBound = .{ .budget = 4, .opener_id = 10, .closer_id = 100, .forced = &forced, .in_think = true };
        var gen = testGen(&.{});
        defer gen.generated_ids.deinit(testing.allocator);
        gen.sampling = .{ .think_bound = &tb };
        gen.drafter_on = true;
        gen.max_tokens = 64;
        try gen.generated_ids.appendSlice(testing.allocator, &.{ 1, 2, 3, 4 });
        gen.completion_tokens = 4;

        var fix = SinkFixture{ .allocator = testing.allocator, .max_tokens = 64, .completion_tokens = 4 };
        defer fix.deinit();
        var target = fix.target();
        var ops = TestGuardOps{ .commit_emitted = &.{ 98, 99 }, .drafter_resumed = 100 };

        try testing.expectEqual(GuardOutcome.spent, try thinkBoundTickWith(&target, &gen, false, ops.guardOps()));
        try testing.expectEqual(@as(usize, 7), gen.generated_ids.items.len);
        log.closeFile();

        const got = try tmp.dir.readFileAlloc(testing.io, "drafter.log", testing.allocator, .limited(4096));
        defer testing.allocator.free(got);
        try testing.expect(std.mem.indexOf(u8, got, "[think-bound] reasoning budget 4 reached at 4 generated tokens; thought closed req=42") != null);
    }

    // 3. Stopped close: when commitThoughtCloseWith finishes early, no "thought closed" line is logged.
    {
        const p = try std.fmt.bufPrint(&path_buf, "{s}/stopped.log", .{dir});
        try log.openFile(p, 0);
        var tb: decode_constraints.ThinkBound = .{ .budget = 4, .opener_id = 10, .closer_id = 100, .forced = &forced, .in_think = true };
        var gen = testGen(&.{});
        defer gen.generated_ids.deinit(testing.allocator);
        gen.sampling = .{ .think_bound = &tb };
        gen.max_tokens = 64;
        try gen.generated_ids.appendSlice(testing.allocator, &.{ 1, 2, 3, 4 });
        gen.completion_tokens = 4;

        var fix = SinkFixture{ .allocator = testing.allocator, .max_tokens = 64, .completion_tokens = 4 };
        defer fix.deinit();
        var target = fix.target();
        var ops = TestGuardOps{ .commit_emitted = &.{98}, .commit_stopped = true };

        switch (try thinkBoundTickWith(&target, &gen, false, ops.guardOps())) {
            .finish => {},
            else => return error.TestExpectedFinish,
        }
        log.closeFile();

        const got = try tmp.dir.readFileAlloc(testing.io, "stopped.log", testing.allocator, .limited(4096));
        defer testing.allocator.free(got);
        try testing.expect(std.mem.indexOf(u8, got, "thought closed") == null);
    }
}
