const std = @import("std");
const arch_handle = @import("arch/handle.zig");
const sched_policy = @import("sched_policy.zig");
const mlx = @import("tensor.zig");
const generate_mod = @import("generate.zig");
const spec_types = @import("spec_types.zig");
const spec_dispatch = @import("arch/spec_dispatch.zig");
const prefix_cache_mod = @import("prefix_cache_client.zig");
const metrics_mod = @import("metrics.zig");
const request_log = @import("request_log.zig");
const spec_stats = @import("spec_stats.zig");
const io_util = @import("io_util.zig");
const disk_placement = @import("disk_placement_client.zig");
const model_registry_mod = @import("model_registry.zig");
const log = @import("log.zig");
const timeline = @import("timeline_trace.zig");
const cache_stats = @import("cache_stats.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const restore_tape_emit = @import("restore_tape_emit.zig");
const Generator = generate_mod.Generator;
const LoadedModel = model_registry_mod.LoadedModel;
const degenerate = @import("degenerate.zig");
const testing = std.testing;
const scheduler_state = @import("scheduler/state.zig");
const split = @import("unit_split.zig");
const scheduler_mod = if (split.call_scheduler_extern) struct {} else @import("module_root").scheduler_backend.scheduler;
const billing_call = @import("billing/engine_call.zig");
const token_sink = @import("scheduler/token_sink.zig");
const Scheduler = scheduler_state.Scheduler;
const Slot = scheduler_state.Slot;
const expectOutcomes = if (split.call_scheduler_extern) void else scheduler_mod.expectOutcomes;
const publishHotCacheResidency = if (split.call_scheduler_extern) void else scheduler_mod.publishHotCacheResidency;
const specParadigm = sched_policy.specParadigm;

/// Phase A6: finalize a slot. Commits to hot prefix cache (if applicable)
/// before signaling completion. The order matters: commit first while the
/// slot is alive, then markFinished — the conn thread's waitNext might
/// return immediately after the broadcast and call complete()→deinit, so
/// we cannot reach into the slot afterwards.
/// Pure decision for the degenerate-tail-loop guard: when the generated tail
/// has collapsed into a short repeating cycle, returns the finish reason to
/// cut the request with; null while generation is healthy.
///
/// The reason is "stop", not "length": this guard fired far below the requested
/// output cap, and clients such as pi treat "length" as context-overflow recovery
/// and compact unnecessarily. The server separately suppresses tool-call parsing
/// for this cause, so a cut fragment cannot be promoted to a completed call.
pub const loopStopReason = token_sink.loopStopReason;
pub const LoopStop = token_sink.LoopStop;
pub const loopStopDecision = token_sink.loopStopDecision;
pub const loopStopDecisionTracked = token_sink.loopStopDecisionTracked;
pub const loopTrimEnabled = token_sink.loopTrimEnabled;

const TerminatorSink = struct {
    ctx: *anyopaque,
    mark_error: *const fn (*anyopaque, []const u8) void,
    mark_finished: *const fn (*anyopaque, []const u8) void,

    fn fromSlot(slot: *Slot) TerminatorSink {
        return .{
            .ctx = @ptrCast(slot),
            .mark_error = slotMarkError,
            .mark_finished = slotMarkFinished,
        };
    }

    fn slotMarkError(ctx: *anyopaque, name: []const u8) void {
        const slot: *Slot = @ptrCast(@alignCast(ctx));
        slot.markError(name);
    }

    fn slotMarkFinished(ctx: *anyopaque, reason: []const u8) void {
        const slot: *Slot = @ptrCast(@alignCast(ctx));
        slot.markFinished(reason);
    }
};

/// The terminator a finishing slot publishes, and the only caller of `Slot.markFinished`.
/// `latched` is a peek (`mlx.peekErrorName`): a decode forward that failed can still hand
/// back a plausible EOS, and the request must not finish 200 on it. The tick wrapper still
/// owns the latch and fails the rest of a batched group with it.
fn publishSlotTerminator(slot: TerminatorSink, reason: []const u8, latched: ?[]const u8) void {
    if (latched) |name| {
        slot.mark_error(slot.ctx, name);
        return;
    }
    slot.mark_finished(slot.ctx, reason);
}

/// Decoded bytes of the answer that ride the `[short-gen]` line.
const SHORT_GEN_TEXT_CAP = 200;

/// `emitted` (what the client got) and `realized` (what the generator appended) diverge only on a block path.
fn formatShortGen(
    out: []u8,
    reason: []const u8,
    emitted: u32,
    ids: []const u32,
    text: []const u8,
    path: []const u8,
) []const u8 {
    var n: usize = 0;
    n += (std.fmt.bufPrint(out[n..], "[short-gen] reason={s} emitted={d} realized={d} ids=[", .{ reason, emitted, ids.len }) catch return out[0..n]).len;
    for (ids, 0..) |id, i| {
        const sep: []const u8 = if (i == 0) "" else ",";
        n += (std.fmt.bufPrint(out[n..], "{s}{d}", .{ sep, id }) catch break).len;
    }
    n += (std.fmt.bufPrint(out[n..], "] bytes=", .{}) catch return out[0..n]).len;
    n = log.appendQuoted(out, n, text, SHORT_GEN_TEXT_CAP);
    n += (std.fmt.bufPrint(out[n..], " path={s}", .{path}) catch return out[0..n]).len;
    return out[0..n];
}

/// Decoded bytes of a token that ride the `[stop]` line.
const STOP_TEXT_CAP = 48;

const StopLine = struct {
    kind: []const u8,
    token: u32,
    token_text: []const u8,
    after: ?u32,
    after_text: []const u8,
    completion: u32,
    path: []const u8,
    request: u64,
};

/// Which token ended a turn that finished "stop": the logs otherwise cannot tell an EOS from a pad run or a stop sequence.
fn formatStop(out: []u8, line: StopLine) []const u8 {
    var n: usize = 0;
    n += (std.fmt.bufPrint(out[n..], "[stop] reason={s} token={d} ", .{ line.kind, line.token }) catch return out[0..n]).len;
    n = log.appendQuoted(out, n, line.token_text, STOP_TEXT_CAP);
    if (line.after) |id| {
        n += (std.fmt.bufPrint(out[n..], " after={d} ", .{id}) catch return out[0..n]).len;
    } else {
        n += (std.fmt.bufPrint(out[n..], " after=none ", .{}) catch return out[0..n]).len;
    }
    n = log.appendQuoted(out, n, line.after_text, STOP_TEXT_CAP);
    n += (std.fmt.bufPrint(out[n..], " completion={d} path={s} req={d}", .{ line.completion, line.path, line.request }) catch return out[0..n]).len;
    return out[0..n];
}

/// An EOS ends the turn by itself; a `tool_choice: "none"` call opener joins `eos` outside the
/// model's own EOS set; token 0 ends the turn only as the third pad in a row.
fn stopKind(token: u32, eos: []const u32, model_eos: ?[]const u32) []const u8 {
    if (!spec_types.isEosId(token, eos)) return "pad-run";
    if (model_eos) |meos| {
        if (!spec_types.isEosId(token, meos)) return "tool-choice-none";
    }
    return "eos";
}

/// Names the token that ended a turn finishing "stop" on an EOS, a `tool_choice: "none"` opener,
/// or a pad run. Decodes into stack scratch: a log line never allocates and never fails the request.
fn logStop(slot: *Slot, reason: []const u8) void {
    if (!std.mem.eql(u8, reason, "stop")) return;
    const gen: ?*Generator = if (slot.legacy_gen) |*g| g else null;
    const token = slot.stopToken() orelse return;
    const after: ?u32 = blk: {
        slot.out_mu.lockUncancelable(slot.io);
        defer slot.out_mu.unlock(slot.io);
        break :blk slot.out_buf.getLastOrNull();
    };
    var scratch: [512]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&scratch);
    const tok = slot.model.tokenizer;
    const token_text: []const u8 = if (tok) |t| (t.decode(fba.allocator(), &.{token}) catch "") else "";
    const after_text: []const u8 = if (tok != null and after != null) (tok.?.decode(fba.allocator(), &.{after.?}) catch "") else "";
    var path = slot.stopPath();
    if (path.len == 0) {
        path = if (gen) |g| (if (specParadigm(slot.enable_mtp, g.mtp != null, g.drafter_on) == .none) "serial" else "spec") else "serial";
    }
    const model_eos: ?[]const u32 = if (slot.model.config) |c| c.eosTokenSlice() else null;
    var buf: [384]u8 = undefined;
    log.info("{s}\n", .{formatStop(&buf, .{
        .kind = stopKind(token, slot.eos_token_ids, model_eos),
        .token = token,
        .token_text = token_text,
        .after = after,
        .after_text = after_text,
        .completion = slot.completion_tokens,
        .path = path,
        .request = slot.request_id,
    })});
}

/// A one-word answer and a block-path handling bug look identical until the ids are named.
fn logShortGen(slot: *Slot, reason: []const u8) void {
    const gen = if (slot.legacy_gen) |*g| g else return;
    const paradigm = specParadigm(
        slot.enable_mtp,
        gen.mtp != null,
        gen.drafter_on,
    );
    const ids = gen.generated_ids.items;
    const decoded: ?[]u8 = if (slot.model.tokenizer) |tok|
        (tok.decode(slot.allocator, ids) catch null)
    else
        null;
    defer if (decoded) |d| slot.allocator.free(d);
    var buf: [1024]u8 = undefined;
    log.info("{s} req={d}\n", .{ formatShortGen(
        &buf,
        reason,
        slot.completion_tokens,
        ids,
        decoded orelse "",
        paradigm.logPath(),
    ), slot.request_id });
}

/// Outcome of a slot that reached `finishSlot`. A latched MLX failure turns the finish into an error.
fn finishOutcome(reason: []const u8, latched: ?[]const u8) metrics_mod.Outcome {
    if (latched != null) return .failed;
    if (std.mem.eql(u8, reason, "cancelled")) return .cancelled;
    return .success;
}

const OutcomeView = struct {
    io: std.Io,
    request_id: u64,
    model_id: []const u8,
    finished: bool,
    error_code: ?[]const u8,
    finish_reason: []const u8,
    cancel_reason: scheduler_state.CancelReason,
    metrics_recorded: *bool,
    first_token_ns: u64,
    prefill_ns: u64,
    decode_ns: u64,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
    spec_mode: spec_stats.Mode,
    spec_totals: spec_stats.Totals,
    prefill_computed: u32,
    may_continue: bool,
    record_held: *bool,
    continuation_of: ?Head,

    fn fromSlot(slot: *Slot) OutcomeView {
        return .{
            .io = slot.io,
            .request_id = slot.request_id,
            .model_id = slot.model.id,
            .finished = slot.finished,
            .error_code = slot.error_code,
            .finish_reason = slot.finish_reason,
            .cancel_reason = slot.cancelReason(),
            .metrics_recorded = &slot.metrics_recorded,
            .first_token_ns = slot.first_token_ns,
            .prefill_ns = slot.prefill_ns,
            .decode_ns = slot.decode_ns,
            .prompt_tokens = slot.prompt_tokens,
            .completion_tokens = slot.completion_tokens,
            .cached_tokens = slot.cached_tokens,
            .spec_mode = slot.spec_mode,
            .spec_totals = slot.spec_totals,
            .prefill_computed = slot.prefill_computed,
            .may_continue = slot.may_continue,
            .record_held = &slot.record_held,
            .continuation_of = slot.continuation_of,
        };
    }

    fn fromStub(slot: *OutcomeStub) OutcomeView {
        return .{
            .io = slot.io,
            .request_id = slot.request_id,
            .model_id = slot.model.id,
            .finished = slot.finished,
            .error_code = slot.error_code,
            .finish_reason = slot.finish_reason,
            .cancel_reason = slot.cancelReason(),
            .metrics_recorded = &slot.metrics_recorded,
            .first_token_ns = slot.first_token_ns,
            .prefill_ns = slot.prefill_ns,
            .decode_ns = slot.decode_ns,
            .prompt_tokens = slot.prompt_tokens,
            .completion_tokens = slot.completion_tokens,
            .cached_tokens = slot.cached_tokens,
            .spec_mode = slot.spec_mode,
            .spec_totals = slot.spec_totals,
            .prefill_computed = slot.prefill_computed,
            .may_continue = slot.may_continue,
            .record_held = &slot.record_held,
            .continuation_of = slot.continuation_of,
        };
    }
};

/// Outcome of a slot the cleanup drain sees without `finishSlot` having recorded it. Checks
/// `error_code` and `finished` first, then switches on `slot.cancel_reason`: `Scheduler.complete`
/// sets `detached` (leaving `cancelled = false` / `cancelReason() == .none`) on normal or errored
/// completions, while true cancellations and unfinished detaches record a `CancelReason`.
fn cleanupOutcome(slot: OutcomeView) metrics_mod.Outcome {
    if (slot.error_code != null) return .failed;
    if (slot.finished) return finishOutcome(slot.finish_reason, null);
    return switch (slot.cancel_reason) {
        .stop_sequence => .success,
        .client_cancel, .shutdown, .none => .cancelled,
    };
}

fn settledCachedTokensOf(prompt_tokens: u32, cached_tokens: u32) u32 {
    return if (prompt_tokens > 0) cached_tokens else 0;
}

/// Restored prompt tokens of a settled slot: `slot.cached_tokens` is published at restore before chunk 0, while
/// `slot.prompt_tokens` is set only once prefill completes, so a slot ending mid-prefill reports zero cached tokens.
pub fn settledCachedTokens(slot: *const Slot) u32 {
    return settledCachedTokensOf(slot.prompt_tokens, slot.cached_tokens);
}

/// What the first part of a reply reports once a continuation (`generation_stream.continueAfterThought`) carries it
/// on: that part is not a request of its own, so the continuation's slot counts and logs for both.
pub const Head = struct {
    request_id: u64,
    first_token_ns: u64,
    prefill_ns: u64,
    decode_ns: u64,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    /// How long the reply had run when the continuation was submitted.
    age_ns: u64,
    spec_mode: spec_stats.Mode,
    spec_totals: spec_stats.Totals,

    pub fn of(slot: *const Slot, age_ns: u64) Head {
        return .{
            .request_id = slot.request_id,
            .first_token_ns = slot.first_token_ns,
            .prefill_ns = slot.prefill_ns,
            .decode_ns = slot.decode_ns,
            .prompt_tokens = slot.prompt_tokens,
            .cached_tokens = settledCachedTokens(slot),
            .completion_tokens = slot.completion_tokens,
            .age_ns = age_ns,
            .spec_mode = slot.spec_mode,
            .spec_totals = slot.spec_totals,
        };
    }

    fn ofStub(slot: *const OutcomeStub, age_ns: u64) Head {
        return .{
            .request_id = slot.request_id,
            .first_token_ns = slot.first_token_ns,
            .prefill_ns = slot.prefill_ns,
            .decode_ns = slot.decode_ns,
            .prompt_tokens = slot.prompt_tokens,
            .cached_tokens = settledCachedTokensOf(slot.prompt_tokens, slot.cached_tokens),
            .completion_tokens = slot.completion_tokens,
            .age_ns = age_ns,
            .spec_mode = slot.spec_mode,
            .spec_totals = slot.spec_totals,
        };
    }
};

fn clampU32(n: u64) u32 {
    return @intCast(@min(n, std.math.maxInt(u32)));
}

/// The `/metrics.json` request-log row of a slot that ended, read before the connection thread can free it.
/// A continuation's row is its reply's: the head's id and prompt, both parts' tokens and times.
fn logFinished(m: *metrics_mod.Metrics, slot: OutcomeView, end: request_log.End) void {
    // `prompt_tokens` is set when the prefill completes. A request that ended inside it forwarded
    // `prefill_computed` tokens and kept no restore.
    const cached = settledCachedTokensOf(slot.prompt_tokens, slot.cached_tokens);
    var e: request_log.Entry = .{
        .request_id = slot.request_id,
        .t_ms = io_util.nowMs(slot.io),
        .prompt_tokens = if (slot.prompt_tokens > 0) slot.prompt_tokens -| cached else slot.prefill_computed,
        .cached_tokens = cached,
        .generated_tokens = slot.completion_tokens,
        .prefill_ns = slot.prefill_ns,
        .decode_ns = slot.decode_ns,
        .end = end,
        .spec_mode = slot.spec_mode,
        .spec_rounds = clampU32(slot.spec_totals.rounds),
        .spec_drafted = clampU32(slot.spec_totals.drafted),
        .spec_accepted = clampU32(slot.spec_totals.accepted),
    };
    if (slot.continuation_of) |h| {
        e.request_id = h.request_id;
        e.prompt_tokens = h.prompt_tokens -| h.cached_tokens;
        e.cached_tokens = h.cached_tokens;
        e.generated_tokens += h.completion_tokens;
        e.prefill_ns += h.prefill_ns;
        e.decode_ns += h.decode_ns;
        if (e.spec_mode == .none) e.spec_mode = h.spec_mode;
        e.spec_rounds +|= clampU32(h.spec_totals.rounds);
        e.spec_drafted +|= clampU32(h.spec_totals.drafted);
        e.spec_accepted +|= clampU32(h.spec_totals.accepted);
    }
    e.setModel(slot.model_id);
    m.finished.push(slot.io, e);
}

/// Count a slot's outcome once; the first path to reach the slot wins.
fn recordSlotEnd(metrics: ?*metrics_mod.Metrics, slot: OutcomeView, outcome: metrics_mod.Outcome) void {
    const m = metrics orelse return;
    if (slot.metrics_recorded.*) return;
    slot.metrics_recorded.* = true;
    logFinished(m, slot, switch (outcome) {
        .success => .ok,
        .cancelled => .cancelled,
        .failed => .@"error",
    });
    const h = slot.continuation_of;
    m.recordRequest(
        outcome,
        if (h) |x| x.first_token_ns else slot.first_token_ns,
        slot.prefill_ns + if (h) |x| x.prefill_ns else 0,
        slot.decode_ns + if (h) |x| x.decode_ns else 0,
        if (h) |x| x.prompt_tokens else slot.prompt_tokens,
        slot.completion_tokens + if (h) |x| x.completion_tokens else 0,
        if (h) |x| x.cached_tokens else settledCachedTokensOf(slot.prompt_tokens, slot.cached_tokens),
    );
}

/// `finishSlot`'s count. A slot whose turn may continue after its thought (`Slot.may_continue`) ends as a request only
/// when its connection thread has judged the turn (`settleHeld`): a continuation then ends it for the reply.
fn recordFinish(metrics: ?*metrics_mod.Metrics, slot: OutcomeView, reason: []const u8, outcome: metrics_mod.Outcome) void {
    if (slot.may_continue and outcome == .success and std.mem.eql(u8, reason, "stop")) {
        slot.record_held.* = true;
        return;
    }
    recordSlotEnd(metrics, slot, outcome);
}

fn handOverView(slot: OutcomeView) void {
    slot.record_held.* = false;
    slot.metrics_recorded.* = true;
}

/// The connection thread submitted a continuation for a held head: the continuation's slot counts the reply, so the
/// head never does.
pub fn handOver(slot: *Slot) void {
    handOverView(OutcomeView.fromSlot(slot));
}

fn settleHeldView(metrics: ?*metrics_mod.Metrics, slot: OutcomeView) void {
    if (!slot.record_held.*) return;
    slot.record_held.* = false;
    recordSlotEnd(metrics, slot, finishOutcome(slot.finish_reason, null));
}

/// The connection thread judged a turn that was not continued: the slot ends as a request of its own, once.
pub fn settleHeld(metrics: ?*metrics_mod.Metrics, slot: *Slot) void {
    settleHeldView(metrics, OutcomeView.fromSlot(slot));
}

fn recordSlotCleanupView(metrics: ?*metrics_mod.Metrics, slot: OutcomeView) void {
    const m = metrics orelse return;
    if (slot.metrics_recorded.*) return;
    if (slot.error_code) |name| if (std.mem.eql(u8, name, "PrefillDoesNotFit") or std.mem.eql(u8, name, "MediaRefused")) {
        slot.metrics_recorded.* = true;
        m.recordRejected();
        logFinished(m, slot, .rejected);
        return;
    };
    recordSlotEnd(m, slot, cleanupOutcome(slot));
}

/// The cleanup drain's count: a slot refused before its first forward is a rejection; anything
/// `finishSlot` already counted is skipped.
pub fn recordSlotCleanup(metrics: ?*metrics_mod.Metrics, slot: *Slot) void {
    recordSlotCleanupView(metrics, OutcomeView.fromSlot(slot));
}

const SpecSlotView = struct {
    request_id: u64,
    spec_recorded: *bool,
    spec_mode: *spec_stats.Mode,
    spec_totals: *spec_stats.Totals,

    fn fromSlot(slot: *Slot) SpecSlotView {
        return .{
            .request_id = slot.request_id,
            .spec_recorded = &slot.spec_recorded,
            .spec_mode = &slot.spec_mode,
            .spec_totals = &slot.spec_totals,
        };
    }

    fn fromStub(slot: *OutcomeStub) SpecSlotView {
        return .{
            .request_id = slot.request_id,
            .spec_recorded = &slot.spec_recorded,
            .spec_mode = &slot.spec_mode,
            .spec_totals = &slot.spec_totals,
        };
    }
};

const SpecGenView = struct {
    ctx: *anyopaque,
    spec_mode: *const fn (*anyopaque) spec_stats.Mode,
    spec_totals: *const fn (*anyopaque) spec_stats.Totals,
    spec_rows: *const fn (*anyopaque) []const u32,
    log_stats: *const fn (*anyopaque, u64) void,

    fn fromGenerator(g: *Generator) SpecGenView {
        return .{
            .ctx = @ptrCast(g),
            .spec_mode = genSpecMode,
            .spec_totals = genSpecTotals,
            .spec_rows = genSpecRows,
            .log_stats = genLogStats,
        };
    }

    fn genSpecMode(ctx: *anyopaque) spec_stats.Mode {
        const g: *Generator = @ptrCast(@alignCast(ctx));
        return g.specMode();
    }

    fn genSpecTotals(ctx: *anyopaque) spec_stats.Totals {
        const g: *Generator = @ptrCast(@alignCast(ctx));
        return g.specTotals();
    }

    fn genSpecRows(ctx: *anyopaque) []const u32 {
        const g: *Generator = @ptrCast(@alignCast(ctx));
        return g.specRows();
    }

    fn genLogStats(ctx: *anyopaque, request_id: u64) void {
        const g: *Generator = @ptrCast(@alignCast(ctx));
        spec_dispatch.logSpecStats(g, request_id);
    }
};

fn finishSpecView(slot: SpecSlotView, g: SpecGenView) void {
    if (slot.spec_recorded.*) return;
    slot.spec_recorded.* = true;
    slot.spec_mode.* = g.spec_mode(g.ctx);
    slot.spec_totals.* = g.spec_totals(g.ctx);
    g.log_stats(g.ctx, slot.request_id);
    spec_stats.shared().process.record(slot.spec_mode.*, slot.spec_totals.*, g.spec_rows(g.ctx));
}

/// Logs `[spec-stats]` and keeps what speculation did: on the slot for its request-log entry, and in the server's totals.
pub fn finishSpec(slot: *Slot, g: *Generator) void {
    finishSpecView(SpecSlotView.fromSlot(slot), SpecGenView.fromGenerator(g));
}

fn endTurnAtCapForTest(slot: *Slot, reason: []const u8) []const u8 {
    return token_sink.resolveCapReason(slot.end_turn_at_cap_for_test, slot.eos_token_ids, if (slot.legacy_gen) |*g| g else null, reason);
}

/// A slot that errored in a tick never reaches `finishSlot`; the cleanup drain keeps its speculation here, before the
/// request-log row reads it.
pub fn finishSpecAtCleanup(slot: *Slot) void {
    if (slot.error_code == null) return;
    if (slot.legacy_gen) |*g| finishSpec(slot, g);
}

pub fn finishSlot(sch: *Scheduler, slot: *Slot, cap_reason: []const u8) void {
    const reason = if (comptime @import("build_options").test_seams) endTurnAtCapForTest(slot, cap_reason) else cap_reason;
    // Hosted narrow ticks inside another model's fill wait must never run prefix commit, native-state release,
    // parked eviction, SSD disk flush, or mlx_clear_cache. Mark the slot deferred so it stops joining further
    // hosted ticks and is finalized cleanly by `cullDecodingWith` in the top-level inference loop.
    if (sch.in_hosted_tick) {
        // Peek only — never clear the global MLX error latch here, so sibling slots in the same hosted tick
        // still see the error via `runHostedNarrowTick`'s `mlx.checkLatch()` / `mlx.dropLatchedErrorUnless`.
        slot.deferFinish(reason, mlx.peekErrorName());
        return;
    }
    if (restore_tape_emit.tapeOn()) restore_tape_emit.tapeGen(slot.request_id, if (slot.legacy_gen) |*g| g.generated_ids.items else &.{}, reason);
    // Emit the `[spec-stats]` summary (no-op for non-speculative slots).
    // The legacy generate() path logs this itself; scheduler-driven slots
    // finalize here instead.
    if (slot.legacy_gen) |*g| {
        if (!slot.spec_recorded) {
            slot.spec_recorded = true;
            const summary = spec_dispatch.finishSlot(g, slot.request_id);
            slot.spec_mode = summary.mode;
            slot.spec_totals = summary.totals;
            spec_stats.shared().process.record(slot.spec_mode, slot.spec_totals, summary.rows);
        } else {
            spec_dispatch.finishSlotMetersOnly(g);
        }
    }
    const latched: ?[]const u8 = mlx.peekErrorName();
    if (latched) |name| {
        log.err("[scheduler] finish suppressed: the last forward failed ({s}) but produced a \"{s}\" — failing this request rather than answering 200 with what Metal never wrote req={d}\n", .{ name, reason, slot.request_id });
    }
    if (slot.completion_tokens <= 2) logShortGen(slot, reason);
    if (latched == null) logStop(slot, reason);
    if (comptime split.call_scheduler_extern) {
        if (comptime @import("build_options").test_seams) {
            @import("scheduler_call.zig").testFinalizeSlotOnce(sch, slot, .{ .commit = true, .release = true, .release_reason = reason });
        } else {
            unreachable;
        }
    } else {
        scheduler_mod.finalizeSlotOnce(sch, slot, .{ .commit = true, .release = true, .release_reason = reason });
    }
    // SSD flush runs AFTER markFinished so the client never waits on the
    // chunk-append — but everything it needs must be captured BEFORE the
    // broadcast: the conn thread may complete()+free the slot immediately.
    // The prefix cache and stream live on the registry-owned LoadedModel,
    // which outlives the slot (unload also runs on this thread).
    const model_ref = slot.model;
    const hc_opt: ?*prefix_cache_mod.HotPrefixCache =
        if (model_ref.prefix_cache) |*p| p else null;
    const stream_opt: ?mlx.mlx_stream =
        if (model_ref.handle) |h| arch_handle.stream(h) else null;
    const model_cfg = model_ref.config;
    const finished_slot_ptr: usize = @intFromPtr(slot);
    const ssd_evicts_before: u64 = if (timeline.enabled())
        cache_stats.shared().process.evictions[@backingInt(cache_stats.Tier.ssd)].load(.monotonic)
    else
        0;
    // Record per-request metrics while slot fields are still live (before markFinished broadcasts:
    // the conn thread may complete()+free the slot immediately after). real_ttft = first_token_ns
    // (queue+prefill, captured at prefill completion); recordRequest derives e2e = first_token_ns + decode_ns.
    recordFinish(sch.metrics, OutcomeView.fromSlot(slot), reason, finishOutcome(reason, latched));
    publishSlotTerminator(TerminatorSink.fromSlot(slot), reason, latched);
    if (hc_opt) |hc| {
        if (stream_opt) |s| {
            hc.flushPendingDisk(s);
            if (restore_tape_emit.tapeOn()) restore_tape_emit.tapeTier(hc, slot.request_id);
            // After the flush, so this turn's entry is the MRU one and any entry spilled
            // already has a complete copy to spill into.
            hc.spillIdleEntries(s);
            if (hc.hasDirtyEntries()) sch.live_unflushed.store(true, .release);
            if (comptime split.call_model_load_billing_extern) {
                billing_call.staticBillSyncParked(slot.model);
            } else {
                @import("module_root").model_load_billing_backend.static_bill.syncParked(slot.model);
            }
            if (comptime !split.call_scheduler_extern) publishHotCacheResidency(sch);
            logDiskUsage(slot.model);
        }
    }
    if (latched == null) mlx.settleHandled("[disk-cache] a finished request's flush");
    // Return this turn's transients to the OS (Cooler pool on engine streams, MLX cache otherwise)
    // so freed flush/spill buffers never ratchet process Metal footprint across turns.
    if (stream_opt) |s| {
        if (mlx.engine.isStream(s)) mlx.engine.trim() else _ = mlx.mlx_clear_cache();
    } else {
        _ = mlx.mlx_clear_cache();
    }
    if (timeline.enabled()) {
        const active_reqs: u32 = blk: {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            var n: u32 = 0;
            for (sch.decoding.items) |s| {
                if (@intFromPtr(s) != finished_slot_ptr and s.joinsTick()) n +|= 1;
            }
            for (sch.prefilling.items) |p| {
                if (@intFromPtr(p) != finished_slot_ptr and !p.cancelled.load(.acquire)) n +|= 1;
            }
            break :blk n;
        };
        var extra: timeline.MemSnapshotExtra = .{ .active_reqs = active_reqs };
        var has_ledger = false;
        if (model_cfg) |cfg| {
            if (cfg.static_ledger) |l| {
                const snap = l.snapshot();
                extra.ledger_committed = snap.committed;
                extra.ledger_budget = snap.budget;
                extra.kv_bytes = snap.of(.state) +| snap.of(.kv_slab);
                extra.parked_bytes = snap.classBytes(.parked);
                extra.vision_attach = snap.of(.vision_attach);
                has_ledger = true;
            }
        }
        if (!has_ledger) {
            extra.kv_bytes = sch.resident_live_kv_bytes.load(.monotonic) +| kv_offload_types.slab_bytes.load(.monotonic);
            if (hc_opt) |hc| {
                var hot_parked: u64 = 0;
                for (hc.entries.items) |*e| {
                    if (e.checkout == null) hot_parked +|= e.kv_bytes;
                }
                extra.parked_bytes = hot_parked;
            }
            if (model_ref.vision_encoder) |v| {
                if (v.isAttached()) extra.vision_attach = v.attachBytes();
            }
        }
        const ssd_evicts_after = cache_stats.shared().process.evictions[@backingInt(cache_stats.Tier.ssd)].load(.monotonic);
        if (ssd_evicts_after > ssd_evicts_before) {
            timeline.recordMemSnapshotFull("prefix_compact", extra);
        }
        timeline.recordMemSnapshotFull("request_end", extra);
    }
}

/// One `[disk-cache] usage` line per finished turn, from the finishing model's own tier.
fn logDiskUsage(model: *const LoadedModel) void {
    const snap = model.disk_stats.snapshot();
    if (snap.budget == 0) return;
    var buf: [128]u8 = undefined;
    log.info("{s}\n", .{disk_placement.diskUsageLine(&buf, snap.used, snap.budget, snap.entries)});
}

test "a finish over a latched MLX failure ends the request as an ERROR, never a 200" {
    const Stub = struct {
        finished: ?[]const u8 = null,
        errored: ?[]const u8 = null,
        fn markFinished(ctx: *anyopaque, reason: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.finished = reason;
        }
        fn markError(ctx: *anyopaque, name: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.errored = name;
        }
        fn sink(self: *@This()) TerminatorSink {
            return .{ .ctx = @ptrCast(self), .mark_error = markError, .mark_finished = markFinished };
        }
    };

    var clean = Stub{};
    publishSlotTerminator(clean.sink(), "stop", null);
    try testing.expectEqualStrings("stop", clean.finished.?);
    try testing.expect(clean.errored == null);

    // Latched: no "stop" is published at all.
    var poisoned = Stub{};
    publishSlotTerminator(poisoned.sink(), "stop", "OutOfMemory");
    try testing.expect(poisoned.finished == null);
    try testing.expectEqualStrings("OutOfMemory", poisoned.errored.?);
    try testing.expect(Slot.errorNameIsMemory(poisoned.errored.?));

    var shape = Stub{};
    publishSlotTerminator(shape.sink(), "length", "TensorFailure");
    try testing.expect(shape.finished == null);
    try testing.expectEqualStrings("TensorFailure", shape.errored.?);
    try testing.expect(!Slot.errorNameIsMemory(shape.errored.?));
}

/// The Generator surface `finishSpec` reads.
const SpecGenStub = struct {
    totals: spec_stats.Totals,
    logged: u32 = 0,

    fn asView(self: *SpecGenStub) SpecGenView {
        return .{
            .ctx = @ptrCast(self),
            .spec_mode = stubSpecMode,
            .spec_totals = stubSpecTotals,
            .spec_rows = stubSpecRows,
            .log_stats = stubLogStats,
        };
    }
    fn stubSpecMode(_: *anyopaque) spec_stats.Mode {
        return .mtp;
    }
    fn stubSpecTotals(ctx: *anyopaque) spec_stats.Totals {
        const self: *const SpecGenStub = @ptrCast(@alignCast(ctx));
        return self.totals;
    }
    fn stubSpecRows(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn stubLogStats(ctx: *anyopaque, _: u64) void {
        const self: *SpecGenStub = @ptrCast(@alignCast(ctx));
        self.logged += 1;
    }
};

fn finishSpecAtCleanupStub(slot: *OutcomeStub) void {
    if (slot.error_code == null) return;
    if (slot.legacy_gen) |*g| finishSpecView(SpecSlotView.fromStub(slot), g.asView());
}

fn recordStubCleanup(metrics: ?*metrics_mod.Metrics, slot: *OutcomeStub) void {
    recordSlotCleanupView(metrics, OutcomeView.fromStub(slot));
}

fn handOverStub(slot: *OutcomeStub) void {
    handOverView(OutcomeView.fromStub(slot));
}

fn settleHeldStub(metrics: ?*metrics_mod.Metrics, slot: *OutcomeStub) void {
    settleHeldView(metrics, OutcomeView.fromStub(slot));
}

pub const OutcomeStub = struct {
    io: std.Io = testing.io,
    request_id: u64 = 7,
    model: struct { id: []const u8 = "org/m" } = .{},
    finished: bool = false,
    error_code: ?[]const u8 = null,
    finish_reason: []const u8 = "",
    cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    detached: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    cancel_reason: scheduler_state.CancelReason = .none,
    stop_hit: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    metrics_recorded: bool = false,
    first_token_ns: u64 = 5_000_000,
    prefill_ns: u64 = 4_000_000,
    decode_ns: u64 = 20_000_000,
    prompt_tokens: u32 = 100,
    completion_tokens: u32 = 10,
    cached_tokens: u32 = 0,
    spec_mode: spec_stats.Mode = .none,
    spec_totals: spec_stats.Totals = .{},
    spec_recorded: bool = false,
    legacy_gen: ?SpecGenStub = null,
    prefill_computed: u32 = 0,
    may_continue: bool = false,
    record_held: bool = false,
    continuation_of: ?Head = null,
    live_published: u32 = 0,

    /// `finishSlot` on the inference thread, which holds a slot that may continue after its thought.
    fn finishHolding(self: *OutcomeStub, m: ?*metrics_mod.Metrics, reason: []const u8) void {
        recordFinish(m, OutcomeView.fromStub(self), reason, finishOutcome(reason, null));
        self.finished = true;
        self.finish_reason = reason;
    }
    /// `finishSlot` on the inference thread: records, then publishes the terminator.
    fn finish(self: *OutcomeStub, m: ?*metrics_mod.Metrics, reason: []const u8) void {
        recordSlotEnd(m, OutcomeView.fromStub(self), finishOutcome(reason, null));
        self.finished = true;
        self.finish_reason = reason;
    }
    /// `Slot.markError` mid-decode: no finishSlot follows.
    fn fail(self: *OutcomeStub, name: []const u8) void {
        if (self.error_code != null or self.finished) return;
        self.error_code = name;
    }
    pub fn cancelReason(self: *const OutcomeStub) scheduler_state.CancelReason {
        if (self.cancel_reason != .none) return self.cancel_reason;
        if (self.stop_hit.load(.acquire) and self.cancelled.load(.acquire)) return .stop_sequence;
        if (self.cancelled.load(.acquire)) return .client_cancel;
        return .none;
    }
    /// The connection thread's `Scheduler.complete`: sets `detached`, and only marks cancelled if unfinished.
    pub fn complete(self: *OutcomeStub) void {
        const ended_cleanly = self.finished or self.error_code != null;
        self.detached.store(true, .release);
        if (!ended_cleanly) {
            if (self.cancel_reason == .none) {
                self.cancel_reason = if (self.stop_hit.load(.acquire)) .stop_sequence else .client_cancel;
            }
            self.cancelled.store(true, .release);
        }
    }
};

test "outcome: a disconnect while the request waits in pending counts cancelled once" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.complete();
    recordStubCleanup(&m, &s);
    try expectOutcomes(&m, 0, 1, 0, 0);
}

test "outcome: a disconnect during prefill is counted once, not again by the drain" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.complete();
    s.finish(&m, "cancelled");
    recordStubCleanup(&m, &s);
    try expectOutcomes(&m, 0, 1, 0, 0);
}

test "outcome: a disconnect during decode never reaches finishSlot and the drain counts it" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.completion_tokens = 7;
    s.complete();
    recordStubCleanup(&m, &s);
    try expectOutcomes(&m, 0, 1, 0, 0);
    try testing.expectEqual(@as(u64, 0), m.ttft_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
}

test "outcome: a normal completion is success once while complete() sets detached and leaves cancelled false, with its totals" {
    var m = metrics_mod.Metrics.init();
    for ([_][]const u8{ "stop", "length" }) |reason| {
        var s = OutcomeStub{};
        s.finish(&m, reason);
        s.complete();
        recordStubCleanup(&m, &s);
    }
    try expectOutcomes(&m, 2, 0, 0, 0);
    try testing.expectEqual(@as(u64, 20), m.generation_tokens_total.load());
    try testing.expectEqual(@as(u64, 200), m.prompt_tokens_total.load());
    try testing.expectEqual(@as(u64, 2), m.e2e_latency_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 50_000_000), m.e2e_latency_ns.sum.load(.monotonic));
}

test "outcome: a mid-decode generation error counts failed and leaves the histograms alone" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.fail("TensorFailure");
    s.complete();
    recordStubCleanup(&m, &s);
    try expectOutcomes(&m, 0, 0, 1, 0);
    try testing.expectEqual(@as(u64, 0), m.ttft_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.e2e_latency_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
}

test "outcome: a finish over a latched MLX failure counts failed, not success" {
    try testing.expectEqual(metrics_mod.Outcome.failed, finishOutcome("stop", "OutOfMemory"));
    try testing.expectEqual(metrics_mod.Outcome.success, finishOutcome("stop", null));
    try testing.expectEqual(metrics_mod.Outcome.cancelled, finishOutcome("cancelled", null));
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    recordSlotEnd(&m, OutcomeView.fromStub(&s), finishOutcome("stop", "OutOfMemory"));
    s.fail("OutOfMemory");
    s.complete();
    recordStubCleanup(&m, &s);
    try expectOutcomes(&m, 0, 0, 1, 0);
}

test "outcome: an error followed by a client disconnect is one failure, never two outcomes" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.fail("TensorFailure");
    recordStubCleanup(&m, &s);
    s.complete();
    recordStubCleanup(&m, &s);
    try expectOutcomes(&m, 0, 0, 1, 0);
}

test "outcome: a slot refused by admission before its first forward is a rejection, not a failure" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.fail("PrefillDoesNotFit");
    s.complete();
    recordStubCleanup(&m, &s);
    try expectOutcomes(&m, 0, 0, 0, 1);
}

test "outcome: metrics off does no work and leaves the slot untouched" {
    var s = OutcomeStub{};
    s.complete();
    recordStubCleanup(null, &s);
    s.finish(null, "stop");
    try testing.expect(!s.metrics_recorded);
}

test "outcome: a request ended by its own stop sequence is a success, a disconnect stays cancelled" {
    var m = metrics_mod.Metrics.init();
    var stopped = OutcomeStub{};
    stopped.stop_hit.store(true, .release);
    stopped.complete();
    recordStubCleanup(&m, &stopped);
    try expectOutcomes(&m, 1, 0, 0, 0);
    try testing.expectEqual(@as(u64, 10), m.generation_tokens_total.load());

    var gone = OutcomeStub{};
    gone.complete();
    recordStubCleanup(&m, &gone);
    try expectOutcomes(&m, 1, 1, 0, 0);

    var stop_then_error = OutcomeStub{};
    stop_then_error.stop_hit.store(true, .release);
    stop_then_error.fail("TensorFailure");
    recordStubCleanup(&m, &stop_then_error);
    try expectOutcomes(&m, 1, 1, 1, 0);
}

fn expectLogged(m: *metrics_mod.Metrics, expected: []const struct { request_id: u64, outcome: []const u8 }) !void {
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try out.writer.writeAll("{");
    try m.finished.writeSince(testing.io, 0, &out.writer);
    try out.writer.writeAll("}");
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.written(), .{});
    defer parsed.deinit();
    const rows = parsed.value.object.get("requests").?.array.items;
    try testing.expectEqual(expected.len, rows.len);
    for (expected, rows) |want, row| {
        try testing.expectEqual(@as(i64, @intCast(want.request_id)), row.object.get("request_id").?.integer);
        try testing.expectEqualStrings(want.outcome, row.object.get("outcome").?.string);
    }
}

fn firstRow(m: *metrics_mod.Metrics, rows: *?std.json.Parsed(std.json.Value)) !std.json.ObjectMap {
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try out.writer.writeAll("{");
    try m.finished.writeSince(testing.io, 0, &out.writer);
    try out.writer.writeAll("}");
    rows.* = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.written(), .{});
    const list = rows.*.?.value.object.get("requests").?.array.items;
    try testing.expectEqual(@as(usize, 1), list.len);
    return list[0].object;
}

test "outcome: a reply continued after its thought is one request, counted and logged by its continuation with the head's id and prompt" {
    var m = metrics_mod.Metrics.init();
    var head = OutcomeStub{ .request_id = 3, .may_continue = true, .prompt_tokens = 112, .cached_tokens = 12, .completion_tokens = 4, .spec_mode = .mtp, .spec_totals = .{ .rounds = 2, .drafted = 4, .accepted = 3 } };
    head.finishHolding(&m, "stop");
    try expectOutcomes(&m, 0, 0, 0, 0);
    var cont = OutcomeStub{
        .request_id = 4,
        .prompt_tokens = 117,
        .cached_tokens = 116,
        .completion_tokens = 11,
        .first_token_ns = 1_000_000,
        .prefill_ns = 1_000_000,
        .decode_ns = 30_000_000,
        .continuation_of = Head.ofStub(&head, 0),
    };
    handOverStub(&head);
    cont.finishHolding(&m, "stop");
    head.complete();
    recordStubCleanup(&m, &head);
    cont.complete();
    recordStubCleanup(&m, &cont);
    try expectOutcomes(&m, 1, 0, 0, 0);
    try testing.expectEqual(@as(u64, 112), m.prompt_tokens_total.load());
    try testing.expectEqual(@as(u64, 15), m.generation_tokens_total.load());
    try testing.expectEqual(@as(u64, 100), m.prefill_tokens_total.load());
    try testing.expectEqual(@as(u64, 12), m.prefix_cache_tokens_total.load());
    try testing.expectEqual(@as(u64, 5_000_000 + 50_000_000), m.e2e_latency_ns.sum.load(.monotonic));
    var parsed: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed) |*p| p.deinit();
    const row = try firstRow(&m, &parsed);
    try testing.expectEqual(@as(i64, 3), row.get("request_id").?.integer);
    try testing.expectEqual(@as(i64, 100), row.get("prompt_tokens").?.integer);
    try testing.expectEqual(@as(i64, 12), row.get("cached_tokens").?.integer);
    try testing.expectEqual(@as(i64, 15), row.get("generated_tokens").?.integer);
    try testing.expectEqual(@as(f64, 0.005), row.get("prefill_seconds").?.float);
    try testing.expectEqual(@as(f64, 0.05), row.get("decode_seconds").?.float);
    const spec = row.get("spec").?.object;
    try testing.expectEqualStrings("mtp", spec.get("mode").?.string);
    try testing.expectEqual(@as(i64, 2), spec.get("rounds").?.integer);
}

test "outcome: a continuation that fails fails the one request its head began" {
    var m = metrics_mod.Metrics.init();
    var head = OutcomeStub{ .may_continue = true };
    head.finishHolding(&m, "stop");
    var cont = OutcomeStub{ .request_id = 8, .continuation_of = Head.ofStub(&head, 0) };
    handOverStub(&head);
    cont.fail("TensorFailure");
    cont.complete();
    recordStubCleanup(&m, &cont);
    head.complete();
    recordStubCleanup(&m, &head);
    try expectOutcomes(&m, 0, 0, 1, 0);
    var parsed: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed) |*p| p.deinit();
    const row = try firstRow(&m, &parsed);
    try testing.expectEqual(@as(i64, 7), row.get("request_id").?.integer);
    try testing.expectEqualStrings("error", row.get("outcome").?.string);
}

test "outcome: a held head its connection thread settles is counted once, and the drain after adds nothing" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{ .may_continue = true };
    s.finishHolding(&m, "stop");
    try testing.expect(s.record_held);
    try expectOutcomes(&m, 0, 0, 0, 0);
    settleHeldStub(&m, &s);
    settleHeldStub(&m, &s);
    s.complete();
    recordStubCleanup(&m, &s);
    try expectOutcomes(&m, 1, 0, 0, 0);
    try testing.expectEqual(@as(u64, 10), m.generation_tokens_total.load());
}

test "outcome: a held head its connection thread never settles is counted by the drain" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{ .may_continue = true };
    s.finishHolding(&m, "stop");
    s.complete();
    recordStubCleanup(&m, &s);
    try expectOutcomes(&m, 1, 0, 0, 0);
}

test "outcome: a slot that may continue is held only when its turn ended on a stop" {
    var m = metrics_mod.Metrics.init();
    var cut = OutcomeStub{ .may_continue = true };
    cut.finishHolding(&m, "length");
    var cancelled = OutcomeStub{ .may_continue = true };
    cancelled.finishHolding(&m, "cancelled");
    try testing.expect(!cut.record_held and !cancelled.record_held);
    try expectOutcomes(&m, 1, 1, 0, 0);
}

/// Reads the live gauge after each step of a request's end and fails on the first move that is not a rise by exactly
/// what was generated since the last read.
const LiveGauge = struct {
    m: *metrics_mod.Metrics,
    seen: u64 = 0,

    fn publish(self: *LiveGauge, slots: []const *OutcomeStub, generated_since: u64) !void {
        scheduler_mod.publishLiveTokens(self.m, slots);
        try self.expect(generated_since);
    }
    fn expect(self: *LiveGauge, generated_since: u64) !void {
        const now = self.m.generation_tokens_live.load();
        try testing.expectEqual(self.seen + generated_since, now);
        self.seen = now;
    }
};

test "outcome: the live gauge holds a head's tokens once whether its connection thread has judged it yet or not" {
    var m = metrics_mod.Metrics.init();
    var g = LiveGauge{ .m = &m };
    var head = OutcomeStub{ .may_continue = true, .completion_tokens = 40 };
    const active = [_]*OutcomeStub{&head};
    try g.publish(active[0..], 40);
    head.finishHolding(&m, "stop");
    try g.publish(active[0..], 0);
    settleHeldStub(&m, &head);
    try g.expect(0);
    try g.publish(active[0..], 0);
    head.complete();
    recordStubCleanup(&m, &head);
    try g.publish(active[0..], 0);
    try testing.expectEqual(m.generation_tokens_total.load(), g.seen);
}

test "outcome: the live gauge counts a continued reply's head once, through the continuation and past its end" {
    var m = metrics_mod.Metrics.init();
    var g = LiveGauge{ .m = &m };
    var head = OutcomeStub{ .may_continue = true, .completion_tokens = 40 };
    var heads = [_]*OutcomeStub{&head};
    try g.publish(heads[0..], 40);
    head.finishHolding(&m, "stop");
    var cont = OutcomeStub{ .completion_tokens = 0, .continuation_of = Head.ofStub(&head, 0) };
    handOverStub(&head);
    var both = [_]*OutcomeStub{ &head, &cont };
    try g.publish(both[0..], 0);
    cont.completion_tokens = 25;
    try g.publish(both[0..], 25);
    cont.finishHolding(&m, "stop");
    try g.publish(both[0..], 0);
    head.complete();
    cont.complete();
    recordStubCleanup(&m, &head);
    recordStubCleanup(&m, &cont);
    try g.publish(both[0..], 0);
    try testing.expectEqual(m.generation_tokens_total.load(), g.seen);
}

test "outcome: the live gauge counts an EOS finish and an errored one once, each at its own end" {
    var m = metrics_mod.Metrics.init();
    var g = LiveGauge{ .m = &m };
    var done = OutcomeStub{ .completion_tokens = 30 };
    var broke = OutcomeStub{ .completion_tokens = 12 };
    const active = [_]*OutcomeStub{ &done, &broke };
    try g.publish(active[0..], 42);
    done.finish(&m, "stop");
    broke.fail("TensorFailure");
    try g.publish(active[0..], 0);
    done.complete();
    broke.complete();
    recordStubCleanup(&m, &done);
    recordStubCleanup(&m, &broke);
    try g.publish(active[0..], 0);
    try testing.expectEqual(m.generation_tokens_total.load() + m.generation_tokens_unfinished_total.load(), g.seen);
}

test "request log: a finished request is logged once with its split of computed and restored prompt tokens" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{ .cached_tokens = 30 };
    s.finish(&m, "stop");
    s.complete();
    recordStubCleanup(&m, &s);
    try expectLogged(&m, &.{.{ .request_id = 7, .outcome = "ok" }});
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try out.writer.writeAll("{");
    try m.finished.writeSince(testing.io, 0, &out.writer);
    try out.writer.writeAll("}");
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.written(), .{});
    defer parsed.deinit();
    const row = parsed.value.object.get("requests").?.array.items[0].object;
    try testing.expectEqualStrings("org/m", row.get("model").?.string);
    try testing.expectEqual(@as(i64, 70), row.get("prompt_tokens").?.integer);
    try testing.expectEqual(@as(i64, 30), row.get("cached_tokens").?.integer);
    try testing.expectEqual(@as(i64, 10), row.get("generated_tokens").?.integer);
    try testing.expectEqual(@as(f64, 0.004), row.get("prefill_seconds").?.float);
    try testing.expectEqual(@as(f64, 0.02), row.get("decode_seconds").?.float);
}

test "spec totals: a slot that errors mid-decode keeps its rounds once, in the totals and in its log row" {
    var m = metrics_mod.Metrics.init();
    const before = spec_stats.shared().process.snapshot().modes[1];
    var s = OutcomeStub{ .legacy_gen = .{ .totals = .{ .rounds = 5, .drafted = 15, .accepted = 11 } } };
    s.fail("TensorFailure");
    s.complete();
    finishSpecAtCleanupStub(&s);
    recordStubCleanup(&m, &s);
    finishSpecAtCleanupStub(&s);
    const after = spec_stats.shared().process.snapshot().modes[1];
    try testing.expectEqual(before.requests + 1, after.requests);
    try testing.expectEqual(before.rounds + 5, after.rounds);
    try testing.expectEqual(@as(u32, 1), s.legacy_gen.?.logged);
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try out.writer.writeAll("{");
    try m.finished.writeSince(testing.io, 0, &out.writer);
    try out.writer.writeAll("}");
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.written(), .{});
    defer parsed.deinit();
    const spec = parsed.value.object.get("requests").?.array.items[0].object.get("spec").?.object;
    try testing.expectEqual(@as(i64, 5), spec.get("rounds").?.integer);
}

test "spec totals: a slot finishSlot already settled, or one that did not error, is not counted again by the drain" {
    const before = spec_stats.shared().process.snapshot().modes[1];
    var settled = OutcomeStub{ .legacy_gen = .{ .totals = .{ .rounds = 4, .drafted = 12, .accepted = 8 } } };
    finishSpecView(SpecSlotView.fromStub(&settled), settled.legacy_gen.?.asView());
    settled.fail("OutOfMemory");
    finishSpecAtCleanupStub(&settled);
    var cancelled = OutcomeStub{ .legacy_gen = .{ .totals = .{ .rounds = 9, .drafted = 9, .accepted = 9 } } };
    cancelled.complete();
    finishSpecAtCleanupStub(&cancelled);
    const after = spec_stats.shared().process.snapshot().modes[1];
    try testing.expectEqual(before.requests + 1, after.requests);
    try testing.expectEqual(before.rounds + 4, after.rounds);
    try testing.expectEqual(@as(u32, 1), settled.legacy_gen.?.logged);
    try testing.expectEqual(@as(u32, 0), cancelled.legacy_gen.?.logged);
}

test "request log: a request that ends during prefill logs the tokens it forwarded, none restored" {
    var m = metrics_mod.Metrics.init();
    var cancelled = OutcomeStub{ .request_id = 1, .prompt_tokens = 0, .cached_tokens = 700, .prefill_computed = 4096 };
    cancelled.finish(&m, "cancelled");
    var failed = OutcomeStub{ .request_id = 2, .prompt_tokens = 0, .prefill_computed = 8192 };
    failed.fail("TensorFailure");
    failed.complete();
    recordStubCleanup(&m, &failed);
    var refused = OutcomeStub{ .request_id = 3, .prompt_tokens = 0 };
    refused.fail("PrefillDoesNotFit");
    recordStubCleanup(&m, &refused);
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try out.writer.writeAll("{");
    try m.finished.writeSince(testing.io, 0, &out.writer);
    try out.writer.writeAll("}");
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.written(), .{});
    defer parsed.deinit();
    const rows = parsed.value.object.get("requests").?.array.items;
    for (rows, [_][2]i64{ .{ 4096, 0 }, .{ 8192, 0 }, .{ 0, 0 } }) |row, want| {
        try testing.expectEqual(want[0], row.object.get("prompt_tokens").?.integer);
        try testing.expectEqual(want[1], row.object.get("cached_tokens").?.integer);
    }
    try testing.expectEqual(@as(u64, 0), m.prefix_cache_hits_total.load());
}

test "request log: a finished request carries what speculation did for it" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{ .spec_mode = .mtp, .spec_totals = .{ .rounds = 5, .drafted = 15, .accepted = 11 } };
    s.finish(&m, "stop");
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try out.writer.writeAll("{");
    try m.finished.writeSince(testing.io, 0, &out.writer);
    try out.writer.writeAll("}");
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.written(), .{});
    defer parsed.deinit();
    const spec = parsed.value.object.get("requests").?.array.items[0].object.get("spec").?.object;
    try testing.expectEqualStrings("mtp", spec.get("mode").?.string);
    try testing.expectEqual(@as(i64, 5), spec.get("rounds").?.integer);
    try testing.expectEqual(@as(i64, 11), spec.get("accepted").?.integer);
}

test "request log: a disconnect, an error and a refusal each log once under their own outcome" {
    var m = metrics_mod.Metrics.init();
    var gone = OutcomeStub{ .request_id = 1 };
    gone.complete();
    recordStubCleanup(&m, &gone);
    var failed = OutcomeStub{ .request_id = 2 };
    failed.fail("TensorFailure");
    failed.complete();
    recordStubCleanup(&m, &failed);
    recordStubCleanup(&m, &failed);
    var refused = OutcomeStub{ .request_id = 3 };
    refused.fail("PrefillDoesNotFit");
    refused.complete();
    recordStubCleanup(&m, &refused);
    var latched = OutcomeStub{ .request_id = 4 };
    recordSlotEnd(&m, OutcomeView.fromStub(&latched), finishOutcome("stop", "OutOfMemory"));
    try expectLogged(&m, &.{
        .{ .request_id = 1, .outcome = "cancelled" },
        .{ .request_id = 2, .outcome = "error" },
        .{ .request_id = 3, .outcome = "rejected" },
        .{ .request_id = 4, .outcome = "error" },
    });
}

test "request log: a restored share larger than the prompt never wraps the computed count" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{ .prompt_tokens = 5, .cached_tokens = 9 };
    s.finish(&m, "stop");
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try out.writer.writeAll("{");
    try m.finished.writeSince(testing.io, 0, &out.writer);
    try out.writer.writeAll("}");
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.written(), .{});
    defer parsed.deinit();
    try testing.expectEqual(@as(i64, 0), parsed.value.object.get("requests").?.array.items[0].object.get("prompt_tokens").?.integer);
}

test "loopStopReason: a degenerate tail cut reports stop, a healthy tail is not cut" {
    // A loop guard is an intentional server stop, not exhaustion of the
    // requested output budget. Reporting "length" makes clients such as pi
    // run context-overflow recovery and compact a mostly-empty context. Tool
    // calls from this truncated buffer are suppressed separately at emission.
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(testing.allocator);

    // Healthy varied tail: never cut.
    for (0..40) |i| try ids.append(testing.allocator, @as(u32, @intCast(i * 7 + 3)));
    try testing.expect(loopStopReason(ids.items) == null);

    // Collapse into a short cycle (the php.html shape: "server-side scripting
    // language, " ≈ a 6-token cycle) past the guard's span threshold.
    for (0..degenerate.degenerate_loop_min_span / 6 + 1) |_| {
        for ([_]u32{ 101, 202, 303, 404, 505, 606 }) |t| {
            try ids.append(testing.allocator, t);
        }
    }
    const reason = loopStopReason(ids.items) orelse return error.TestExpectedLoopCut;
    try testing.expectEqualStrings("stop", reason);
}

test "loopStopReason: a LONG-period sentence loop is cut at the second tier" {
    // The 2026-08-02 shooter wrap-up failure: a two-sentence cycle ("The game
    // is complete. Let me do a final review... Let me verify main.js...") of
    // ~58 tokens repeated 26 times sailed through the 8-token-period tier and
    // was never cut. Tier 2 scans periods 9..64 and requires 10 exact
    // repetitions — verbatim-identical long cycles at that count are
    // degeneration, not content.
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(testing.allocator);
    for (0..30) |i| try ids.append(testing.allocator, @as(u32, @intCast(i * 3 + 11)));

    // 58-token cycle, one rep short of the tier's span bar: NOT cut.
    var cycle: [58]u32 = undefined;
    for (&cycle, 0..) |*v, i| v.* = @as(u32, @intCast(1000 + i));
    for (0..degenerate.degenerate_loop_long_min_span / cycle.len) |_| try ids.appendSlice(testing.allocator, &cycle);
    try testing.expect(loopStopReason(ids.items) == null);

    // The next repetition crosses it — cut as an intentional stop.
    try ids.appendSlice(testing.allocator, &cycle);
    const reason = loopStopReason(ids.items) orelse return error.TestExpectedLoopCut;
    try testing.expectEqualStrings("stop", reason);
}

test "loopStopDecision: the wire reason is stop and the CAUSE rides beside it" {
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(testing.allocator);
    try ids.appendSlice(testing.allocator, &[_]u32{ 5, 6, 7 });
    for (0..degenerate.degenerate_loop_min_span / 3 + 1) |_| {
        try ids.appendSlice(testing.allocator, &[_]u32{ 101, 102, 103 });
    }

    const stop = loopStopDecision(ids.items) orelse return error.TestExpectedLoopCut;
    try testing.expectEqualStrings("stop", stop.finish_reason);
    try testing.expectEqualStrings("repetition_loop", stop.finish_details);
    try testing.expectEqual(degenerate.DegenerateTail.Tier.exact_cycle, stop.tier);
    // Trimmed to the honest prefix plus one copy of the cycle.
    try testing.expectEqual(@as(usize, 6), stop.trim_start);

    // Once a deferred boundary has been committed, the old reasoning loop is
    // outside the guard window and cannot stop the very next answer tick.
    try ids.append(testing.allocator, 99);
    const answer_start = ids.items.len;
    try testing.expect(loopStopDecision(ids.items[answer_start..]) == null);

    // A new loop wholly inside the constrained answer retains the existing
    // stop/repetition result, with an absolute trim point for response code.
    for (0..degenerate.degenerate_loop_min_span / 3 + 1) |_| {
        try ids.appendSlice(testing.allocator, &[_]u32{ 7, 8, 9 });
    }
    const answer_loop = loopStopDecision(ids.items[answer_start..]) orelse return error.TestExpectedLoopCut;
    try testing.expectEqualStrings("stop", answer_loop.finish_reason);
    try testing.expect(answer_loop.trim_start + answer_start >= answer_start);

    // Healthy output decides nothing at all — no reason, and nothing to trim.
    var healthy: [512]u32 = undefined;
    for (&healthy, 0..) |*v, i| v.* = @intCast(i);
    try testing.expect(loopStopDecision(&healthy) == null);
    try testing.expect(loopStopReason(&healthy) == null);
}

test "loopStopReason: periods past the long tier stay uncut" {
    // A 70-token exact cycle (> long-tier max 64) repeated many times is
    // outside both tiers — the guard stays scoped rather than judging whole
    // repeated paragraphs.
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(testing.allocator);
    var cycle: [70]u32 = undefined;
    for (&cycle, 0..) |*v, i| v.* = @as(u32, @intCast(2000 + i));
    for (0..12) |_| try ids.appendSlice(testing.allocator, &cycle);
    try testing.expect(loopStopReason(ids.items) == null);
}

test "[short-gen] carries both token counts, the ids and what they decode to" {
    // Bar: the line carries emitted vs realized and survives quotes, newlines and a 300-byte answer.
    var buf: [1024]u8 = undefined;
    const ids = [_]u32{ 151645, 17 };
    try testing.expectEqualStrings(
        "[short-gen] reason=stop emitted=0 realized=2 ids=[151645,17] bytes=\"hi\" path=mtp",
        formatShortGen(&buf, "stop", 0, &ids, "hi", "mtp"),
    );

    const esc = formatShortGen(&buf, "length", 2, &.{}, "a\"b\nc", "serial");
    try testing.expectEqualStrings(
        "[short-gen] reason=length emitted=2 realized=0 ids=[] bytes=\"a\\\"b\\nc\" path=serial",
        esc,
    );

    var long: [300]u8 = undefined;
    @memset(&long, 'x');
    const capped = formatShortGen(&buf, "stop", 1, &.{}, &long, "pld");
    try testing.expectEqual(@as(usize, SHORT_GEN_TEXT_CAP), std.mem.count(u8, capped, "x"));
}

test "[stop] names the token that ended the turn" {
    // Bar: the line names the token and the one before it, escapes both, and has an honest "none".
    var buf: [256]u8 = undefined;
    try testing.expectEqualStrings(
        "[stop] reason=eos token=248046 \"<|im_end|>\" after=1510 \"Ġ`\" completion=2784 path=serial req=7",
        formatStop(&buf, .{ .kind = "eos", .token = 248046, .token_text = "<|im_end|>", .after = 1510, .after_text = "Ġ`", .completion = 2784, .path = "serial", .request = 7 }),
    );
    try testing.expectEqualStrings(
        "[stop] reason=pad-run token=0 \"\" after=none \"\" completion=0 path=batch req=8",
        formatStop(&buf, .{ .kind = "pad-run", .token = 0, .token_text = "", .after = null, .after_text = "", .completion = 0, .path = "batch", .request = 8 }),
    );
    try testing.expectEqualStrings(
        "[stop] reason=tool-choice-none token=151657 \"<tool_call>\" after=1510 \"ok\" completion=12 path=serial req=9",
        formatStop(&buf, .{ .kind = "tool-choice-none", .token = 151657, .token_text = "<tool_call>", .after = 1510, .after_text = "ok", .completion = 12, .path = "serial", .request = 9 }),
    );
    const esc = formatStop(&buf, .{ .kind = "eos", .token = 2, .token_text = "a\"\nb", .after = 7, .after_text = "x", .completion = 1, .path = "spec", .request = 1 });
    try testing.expectEqualStrings("[stop] reason=eos token=2 \"a\\\"\\nb\" after=7 \"x\" completion=1 path=spec req=1", esc);
    try testing.expectEqualStrings("eos", stopKind(248046, &.{ 248046, 248044 }, &.{ 248046, 248044 }));
    try testing.expectEqualStrings("eos", stopKind(248046, &.{ 248046, 248044 }, null));
    try testing.expectEqualStrings("tool-choice-none", stopKind(151657, &.{ 248046, 151657 }, &.{248046}));
    try testing.expectEqualStrings("pad-run", stopKind(0, &.{248046}, &.{248046}));
}

test "a finished slot's stop token is its generator's: a stop a round recorded on a later tick's check names the turn's end" {
    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    var xfm: @import("trunk.zig").Trunk = undefined;
    xfm.spec = .{};
    var model: LoadedModel = undefined;
    model.id = "test";
    model.path = "";
    model.config = null;
    model.handle = null;
    model.prefix_cache = null;
    model.tokenizer = null;
    var eos = [_]u32{248046};

    var gen = Generator.initForTest(&xfm, undefined, &eos, testing.io);

    var slot = Slot.initForTest(testing.io, testing.allocator, &model);
    slot.bindCtxForTest();
    slot.eos_token_ids = &eos;
    slot.completion_tokens = 4;
    gen.ctx = slot.ctx;
    gen.ctx.arch_ctx = .{};
    slot.legacy_gen = gen;
    try testing.expectEqual(@as(?u32, null), slot.stopToken());
    try testing.expect(!slot.legacy_gen.?.rowStop(7));
    try testing.expect(slot.legacy_gen.?.rowStop(248046));
    finishSlot(&sch, &slot, "stop");
    try testing.expectEqual(@as(?u32, 248046), slot.stopToken());
    try testing.expect(slot.finished);
    try testing.expectEqualStrings("stop", slot.finish_reason);
}

test "finishSlot with slot.ledger == null releases checkout and updates ledger.parked solely through releaseRequestState" {
    const ledger_mod = @import("billing/ledger.zig");
    const trunk = @import("trunk.zig");
    const model_mod = @import("model.zig");

    var led: ledger_mod.Ledger = .{};
    led.setBudget(1 << 30);
    _ = led.setLine(.parked, 0);

    var cfg: model_mod.ModelConfig = .{};
    cfg.static_ledger = &led;

    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    var model: LoadedModel = undefined;
    model.id = "test-checkout-finish";
    model.path = "";
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = null;
    model.tokenizer = null;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer model.prefix_cache.?.deinit();

    const hc = &model.prefix_cache.?;
    try hc.entries.append(testing.allocator, .{
        .tokens = try testing.allocator.dupe(u32, &.{ 1, 2, 3, 4 }),
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = trunk.KVQuantConfig.dense },
        .last_used = 1,
        .quant_config = trunk.KVQuantConfig.dense,
        .kv_bytes = 64 * 1024,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    var slot = Slot.initForTest(testing.io, testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.ledger = null;
    slot.request = null;
    slot.completion_tokens = 4;
    prefix_cache_mod.HotPrefixCache.beginCheckout(&hc.entries.items[0], @intFromPtr(&slot), .whole);

    finishSlot(&sch, &slot, "cancelled");
    try testing.expect(hc.entries.items[0].checkout == null);
    try testing.expectEqual(@as(u64, 64 * 1024), led.of(.parked));
}

test "outcome: normal finish or errored complete detaches without setting cancelled or cancel_reason" {
    var m = metrics_mod.Metrics.init();
    var ok = OutcomeStub{};
    ok.finish(&m, "stop");
    ok.complete();
    try testing.expect(ok.detached.load(.acquire));
    try testing.expect(!ok.cancelled.load(.acquire));
    try testing.expectEqual(scheduler_mod.CancelReason.none, ok.cancelReason());

    var err_slot = OutcomeStub{};
    err_slot.fail("OutOfMemory");
    err_slot.complete();
    try testing.expect(err_slot.detached.load(.acquire));
    try testing.expect(!err_slot.cancelled.load(.acquire));
    try testing.expectEqual(scheduler_mod.CancelReason.none, err_slot.cancelReason());
    recordStubCleanup(&m, &err_slot);
    try expectOutcomes(&m, 1, 0, 1, 0);

    var stopped = OutcomeStub{};
    stopped.stop_hit.store(true, .release);
    stopped.complete();
    try testing.expect(stopped.detached.load(.acquire));
    try testing.expect(stopped.cancelled.load(.acquire));
    try testing.expectEqual(scheduler_mod.CancelReason.stop_sequence, stopped.cancelReason());
    recordStubCleanup(&m, &stopped);
    try expectOutcomes(&m, 2, 0, 1, 0);
}

test "finishSlot trims Cooler pool free list on engine stream" {
    try mlx.requireGpu();
    const trunk = @import("trunk.zig");
    const mlx_pages = @import("tensor_pages.zig");

    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    var xfm: trunk.Trunk = undefined;
    xfm.s = s;
    xfm.config = .{};

    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    var model: LoadedModel = undefined;
    model.id = "test-cooler-finish-trim";
    model.path = "";
    model.config = &xfm.config;
    model.handle = arch_handle.fixtureHandle(&xfm);
    model.tokenizer = null;
    model.prefix_cache = null;

    var slot = Slot.initForTest(testing.io, testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.ledger = null;
    slot.request = null;
    slot.completion_tokens = 4;

    // Park a freed Cooler buffer in `pool.free` as a post-finish flush/spill would.
    mlx.engine.close();
    mlx.engine.trim();
    {
        var tmp_buf = try mlx_pages.inPlaceBuffer(&.{ 1, 256, 128 }, .bfloat16, s);
        try mlx.check(mlx.mlx_array_eval(tmp_buf.array));
        tmp_buf.deinit();
    }
    try testing.expect(mlx.engine.poolFree() > 0);

    finishSlot(&sch, &slot, "stop");
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolFree());
}
