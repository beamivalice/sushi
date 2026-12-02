//! Shared grouped-speculation runtime and seated-scheduler helpers for block-drafter architectures
//! (e.g., variable-width and uniform-width block drafters running joined decode rows).
//!
//! Pure arch-agnostic orchestration: never imports any architecture folder. Each architecture supplies
//! its concrete model/request/draft/verify hooks via `Runtime(Traits)` (mirroring `drafter_round.Rounds`)
//! and `restoreEnd(Hooks)`.
const std = @import("std");
const builtin = @import("builtin");
const arch_cooler = @import("arch/cooler.zig");
const arch_handle = @import("arch/handle.zig");
const bills_policy = @import("bills_policy.zig");
const generate = @import("generate.zig");
const group_policy = @import("group_spec_policy.zig");
const io_util = @import("io_util.zig");
const ledger_mod = @import("ledger.zig");
const log = @import("log.zig");
const mlx = @import("mlx.zig");
const model_registry = @import("model_registry.zig");
const sampler = @import("sampler.zig");
const sched = @import("arch/sched.zig");
const scheduler = @import("scheduler.zig");
const static_bill = @import("static_bill.zig");
const trunk_mod = @import("trunk.zig");

const Slot = scheduler.Slot;
const Scheduler = scheduler.Scheduler;
const Generator = generate.Generator;
const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;

pub const max_rows: usize = group_policy.max_rows;

/// Whether every slot in `batch` is unseeded and genuinely stochastic (non-greedy, non-degenerate
/// `top_k`, `top_p`, and `min_p`). NaN-safe for `temperature`, `top_p`, and `min_p`: any NaN or
/// non-finite temperature disqualifies the batch from NAX LM-head projection.
pub fn allSlotsUnseededNonGreedy(batch: []const *Slot) bool {
    if (batch.len == 0) return false;
    for (batch) |slot| {
        const sp = if (slot.legacy_gen) |*gen| gen.sampling else slot.sampling;
        if (!std.math.isFinite(sp.temperature) or sampler.isGreedyTemperature(sp.temperature) or sp.seed != null) return false;
        if (sp.top_k == 1 or !(sp.top_p > 0.0) or !(sp.min_p < 1.0)) return false;
    }
    return true;
}

/// Whether a joined forward of `total_rows` rows over `batch` may opt into NAX LM-head projection:
/// requires model eligibility, hardware NAX support, `total_rows > PROJECT_ROWS_MAX`, and every slot
/// in `batch` being unseeded non-greedy.
pub fn batchAllowsLmHeadNax(model_eligible: bool, batch: []const *Slot, total_rows: usize) bool {
    const exl3 = @import("sushi_exl3");
    if (!model_eligible or !exl3.kernels.gemmNaxOn()) return false;
    if (total_rows <= @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX))) return false;
    return allSlotsUnseededNonGreedy(batch);
}

/// True when any slot in `batch` moved work epoch on the current tick (suppressing cost/gate samples).
pub fn anyEpochMoved(batch: []const *Slot) bool {
    for (batch) |slot| {
        if (slot.legacy_gen) |*g| if (g.epoch_moved) return true;
    }
    return false;
}

/// Order-independent signature of the active contexts in a joined batch, used to clear stale `.plain`
/// gate cooldowns when batch membership changes.
pub fn batchSignature(ctxs: []const *ForwardCtx) u64 {
    var h: u64 = 0;
    for (ctxs) |ctx| {
        const id: u64 = if (ctx.ssm_member_gen != 0) ctx.ssm_member_gen else @intFromPtr(ctx);
        h ^= id *% 0x9e3779b97f4a7c15;
    }
    return h;
}

/// Slices row `i` of a 2D `[n, vocab]` logits array into `[1, 1, vocab]` arrays matching one-row decode outputs.
pub fn rowsOf(allocator: std.mem.Allocator, joined: mlx.mlx_array, n: usize, s: mlx.mlx_stream) ![]mlx.mlx_array {
    const out = try allocator.alloc(mlx.mlx_array, n);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |o| _ = mlx.mlx_array_free(o);
        allocator.free(out);
    }
    const vocab: c_int = mlx.getShape(joined)[1];
    for (0..n) |i| {
        const start = [2]c_int{ @intCast(i), 0 };
        const stop = [2]c_int{ @intCast(i + 1), vocab };
        const step = [2]c_int{ 1, 1 };
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, joined, &start, 2, &stop, 2, &step, 2, s));
        out[i] = mlx.mlx_array_new();
        made = i + 1;
        const shape = [3]c_int{ 1, 1, vocab };
        try mlx.check(mlx.mlx_reshape(&out[i], row, &shape, 3, s));
    }
    return out;
}

/// Bridges `Generator` policy/budget/diagnostic state to `group_spec_policy.slotWantsGroupDraft`.
pub fn slotWantsGroupDraft(gen: *const Generator, eligible: bool) bool {
    return group_policy.slotWantsGroupDraft(.{
        .eligible = eligible,
        .rem_tokens = gen.max_tokens -| gen.completion_tokens,
        .diag_rows = switch (gen.drafter_diag) {
            .rows => |r| r,
            else => null,
        },
        .diag_sweep = gen.drafter_diag == .sweep,
        .policy_max_rows = gen.drafter_policy.range.max_rows,
        .policy_draft_limit = gen.drafter_policy.draftLimit(),
    });
}

/// True when the slot's policy or diagnostic mode forces speculative verify width (> 1) over the cost gate.
pub fn slotForcesDraft(gen: *const Generator) bool {
    return gen.drafter_policy.range.min_rows > 1 or gen.drafter_diag == .rows or gen.drafter_diag == .sweep;
}

/// Minimum verify rows for a drafting slot under its diagnostic mode and per-slot `fair_budget`,
/// clamped into `[1, max_r]`.
pub fn minRowsForDiag(gen: *const Generator, max_r: usize, fair_budget: usize) usize {
    return switch (gen.drafter_diag) {
        .rows => |r| @min(max_r, @max(@as(usize, 1), @min(r, fair_budget))),
        .sweep => @min(max_r, fair_budget),
        .off, .log => @min(max_r, @max(@as(usize, 1), @min(gen.drafter_policy.range.min_rows, fair_budget))),
    };
}

/// Records one plain 1-row grouped tick and its reason in `gen.drafter_stats` (leaving `rows_hist` scoped to rounds).
pub fn recordGroupPlainSlot(gen: *Generator, plain_ns: u64, reason: group_policy.PlainReason) void {
    const st = &gen.drafter_stats;
    st.group_plain += 1;
    st.group_plain_ns += plain_ns;
    switch (reason) {
        .cap => st.group_plain_cap += 1,
        .gate => st.group_plain_gate += 1,
        .gain => st.group_plain_gain += 1,
        .ineligible => st.group_plain_inelig += 1,
        .none => {},
    }
}

/// Records plain-batch grouped census across all drafting-enabled slots in `batch`, classifying slots that
/// did not want drafting (per `slotEligibleFn`) as `.ineligible` and all others with `reason`.
pub fn recordGroupPlainBatch(
    batch: []const *Slot,
    plain_ns: u64,
    reason: group_policy.PlainReason,
    comptime slotEligibleFn: fn (*const Generator) bool,
) void {
    for (batch) |slot| {
        const gen = if (slot.legacy_gen) |*g| g else continue;
        if (!gen.drafter_on) continue;
        const slot_reason: group_policy.PlainReason = if (!slotWantsGroupDraft(gen, slotEligibleFn(gen))) .ineligible else reason;
        recordGroupPlainSlot(gen, plain_ns, slot_reason);
    }
}

/// Records counterfactual cap-refusal / template-narrowing census for one slot after width selection,
/// and records a plain grouped tick whenever `final_w_slot < 2`.
pub fn recordGroupSlotCensus(
    gen: *Generator,
    draft_idx: ?usize,
    slot_max_rows: usize,
    desired_w: usize,
    final_w_slot: usize,
    probs: []const f32,
    refused_drafts: u32,
    refused_exp_tok: f64,
    cap_blocked_first: bool,
    plain_ns: u64,
) void {
    if (!gen.drafter_on) return;
    var extra_drafts: u64 = refused_drafts;
    var extra_exp_tok: f64 = refused_exp_tok;
    if (final_w_slot < desired_w) {
        const start_j = final_w_slot -| 1;
        const end_j = @min(desired_w -| 1, probs.len);
        var surv: f64 = 1.0;
        for (0..end_j) |j| {
            surv *= group_policy.unitProb(@floatCast(probs[j]));
            if (j >= start_j and surv > 0.0) {
                extra_drafts += 1;
                extra_exp_tok += surv;
            }
        }
    }
    gen.drafter_stats.group_refused_drafts += extra_drafts;
    gen.drafter_stats.group_refused_exp_tok += extra_exp_tok;
    if (final_w_slot < 2) {
        const cap_blocked = cap_blocked_first or desired_w >= 2;
        recordGroupPlainSlot(gen, plain_ns, group_policy.classifyGroupPlain(draft_idx, slot_max_rows, cap_blocked));
    }
}

/// Records plain-fallback grouped census across `batch` after drafting when width allocation or template
/// selection fell back to a plain joined tick.
pub fn recordGroupPlainPostDraft(
    batch: []const *Slot,
    slot_draft_idx: []const ?usize,
    max_rows_slot: []const usize,
    desired_rows: []const usize,
    census: *const group_policy.AllocCensus,
    total_ns: u64,
    template_cap_blocked: bool,
) void {
    for (batch, 0..) |slot, i| {
        const gen = if (slot.legacy_gen) |*g| g else continue;
        if (!gen.drafter_on) continue;
        gen.drafter_stats.group_refused_drafts += census.refused_drafts[i];
        gen.drafter_stats.group_refused_exp_tok += census.refused_exp_tok[i];
        const cap_blocked = census.cap_blocked_first_draft[i] or (template_cap_blocked and desired_rows[i] >= 2);
        recordGroupPlainSlot(gen, total_ns, group_policy.classifyGroupPlain(slot_draft_idx[i], max_rows_slot[i], cap_blocked));
    }
}

/// Shared `tickClass` rule for block-drafter arches whose joined loads run grouped speculation in company.
pub fn drafterTickClass(slot: *const Slot, comptime modelBatchesFn: fn (*const Trunk) bool) sched.TickClass {
    const gen = if (slot.legacy_gen) |*g| g else return .none;
    if (!gen.drafter_on or gen.done) return .none;
    if (slot.sampling.constraint != null or sampler.penaltyActive(slot.sampling)) return .none;
    return if (modelBatchesFn(arch_handle.trunk(slot.model.handle orelse return .none))) .rows_company else .none;
}

/// Returns `rows` when a Cooler load joins multiple rows, else `null`.
pub fn rowCapFrom(rows: usize) ?usize {
    return if (rows > 1) rows else null;
}

/// Static ledger attached to a loaded model entry or its trunk config.
pub fn entryLedger(entry: *const model_registry.LoadedModel, xfm: *const Trunk) ?*const ledger_mod.Ledger {
    if (entry.config) |c| if (c.static_ledger) |l| return l;
    return xfm.config.static_ledger;
}

/// True when a single-row model's sole decode state is currently billed to an active request (`.state > 0`).
pub fn singleRowStateActive(entry: *const model_registry.LoadedModel, xfm: *const Trunk) bool {
    const l = entryLedger(entry, xfm) orelse return false;
    return l.of(.state) > 0;
}

/// Synchronizes and trims the engine pool after releasing parked or dropped request buffers.
pub fn syncAndTrim() void {
    mlx.engine.sync() catch {};
    mlx.engine.trim();
}

/// Speculative rows past `prompt + max_tokens` billed for `slot` on `xfm`.
pub fn slotPastEnd(slot: *const Slot, xfm: *const Trunk) u64 {
    return bills_policy.speculativeRowsPastEnd(&xfm.config, .{ .mtp_on = slot.enable_mtp and slot.mtp != null });
}

/// Reserved sequence length end for `slot` on `xfm` (including speculative tail).
pub fn slotEnd(slot: *const Slot, xfm: *const Trunk) usize {
    return @intCast(trunk_mod.KVCache.requestEnd(slot.full_prompt.len, slot.max_tokens, slot.full_prompt.len +| slot.max_tokens, slotPastEnd(slot, xfm)));
}

/// Shared seated/single-row `restoreEnd` lifecycle: preserves latched MLX errors, clears and resets on cold
/// miss (`slot.cache.step == 0`), shrinks or drops oversized parked reserves on hit when `onEngine`, trims
/// the engine pool, unbinds multi-row seat lend, and syncs static-ledger `.parked`.
pub fn restoreEnd(comptime H: type, slot: *Slot, xfm: *Trunk) void {
    const m = H.modelOf(xfm) orelse return;
    if (H.servesMulti(m)) H.assertBound(m, slot);
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    var dropped = false;
    const on_engine = H.onEngine(m);
    if (slot.cache.step == 0) {
        H.clearLiveAndReset(slot, m);
        dropped = true;
    } else if (on_engine) {
        H.reserveSlot(m, slot, xfm) catch |e| {
            log.warn("{s} the request's state keeps the reserve its seat parked ({t}): its first forward cuts it req={d}\n", .{ H.log_tag, e, slot.request_id });
            const bill = if (slot.ledger) |lg| lg.state() else 0;
            const held = H.heldBytes(m);
            if ((bill > 0 and held > bill) or H.storesExceed(m, slotEnd(slot, xfm))) {
                H.clearLiveAndReset(slot, m);
                slot.cache.step = 0;
                slot.moe_seq_offset = 0;
                dropped = true;
            }
        };
    }
    if (on_engine and (dropped or mlx.engine.poolFree() > 0)) syncAndTrim();
    if (H.servesMulti(m)) H.unbind(m);
    static_bill.syncParked(slot.model);
}

/// Return type of `Traits.forwardPlain`.
pub const PlainForwardRaw = struct {
    out: []mlx.mlx_array,
    eval_ns: u64 = 0,
};

/// Return type of `Runtime(Traits).plainBatchedForwardTimed`.
pub const PlainForwardResult = struct {
    out: []mlx.mlx_array,
    plain_ns: u64,
};

/// Decision returned by optional `Traits.finalizeWidths`: either proceed to verify forward or
/// fall back to a plain joined tick with post-draft census accounting.
pub const FinalizeWidthsDecision = union(enum) {
    proceed,
    plain_fallback: struct {
        allow_plain: bool,
        template_cap_blocked: bool,
    },
};

/// Comptime-parameterized grouped-speculation runtime shared across block-drafter architectures.
///
/// Required `Traits` declarations:
/// - Types & constants: `Model`, `Request`, `Rounds`, `DraftScope`, `cost_policy`, `joined_rows_min`,
///   `deferred_tick_obs`, `uniform_widths_in_test`, `NoModelErr`, `NoRequestErr`, `NoGeneratorErr`, `RowsWidthErr`.
/// - Model / state queries: `modelOf`, `groupSched`, `requestOf`, `hasDrafter`, `groupsAllowed`,
///   `joinedCap`, `plainRowsCap`, `draftBlockLen`, `groupFitsCap`, `groupEligible`, `slotReadyToDraft`,
///   `lmHeadNaxEligible`, `hasOpenVerify`, `requestPos`, `samplePlanned`, `verdictStream`.
/// - Execution & rollback hooks: `resetRequest`, `dropGroupVerify`, `forwardPlain`, `draftGroup`,
///   `fillSlotBounds`, `beginGroupVerify`, `forwardVerify`, `finishGroupVerify`.
///
/// Optional `Traits` declarations:
/// - `onPlainForwardEnter(gs, n)`
/// - `finalizeWidths(m, gs, n, cap, any_forced, min_rows, max_rows, probs, desired_rows, perm, final_rows) FinalizeWidthsDecision`
/// - `onVerifyForwardEnter(gs, n, n_verifying, total_rows, perm, final_rows)`
/// - `onPlainSlotAfterDraft(gen, draft_idx, probs)`
/// - `beforePublishVerifySlot(slot, req)`
/// - `afterPublishVerifySlot(gs, slot, gen, tokens, conf_slice, ids, verdict)`
pub fn Runtime(comptime Traits: type) type {
    return struct {
        /// Encodes all verifying slots' verdicts lazily inside at most ONE `arch_cooler.beginSample` scope,
        /// waits ONCE via `mlx_eval`, reads all verdicts, frees every `LazyVerdict` (releasing narrow-arena
        /// allocations) before `run.end()`, and aborts `run` cleanly after `LazyVerdict` teardown on any error.
        pub fn evalGroupVerdicts(
            xfm: *Trunk,
            batch: []const *Slot,
            verify_slot_idx: []const usize,
            verify_logits: []const mlx.mlx_array,
            verify_ids: []const []const u32,
            planned: bool,
            verdicts_out: []Traits.Rounds.Verdict,
            accepteds_out: ?[]usize,
        ) !void {
            const n_verifying = verify_slot_idx.len;
            if (n_verifying == 0) return;
            if (n_verifying > max_rows or verify_logits.len < n_verifying or verify_ids.len < n_verifying or verdicts_out.len < n_verifying) {
                return Traits.RowsWidthErr;
            }
            if (accepteds_out) |acc| if (acc.len < n_verifying) return Traits.RowsWidthErr;

            const run: arch_cooler.Sample = if (planned) blk: {
                var verifying_rows: usize = 0;
                var any_sampled = false;
                var any_suppress = false;
                for (verify_slot_idx, 0..) |si, vi| {
                    if (verify_ids[vi].len == 0) return Traits.RowsWidthErr;
                    const gen = &batch[si].legacy_gen.?;
                    verifying_rows += verify_ids[vi].len;
                    if (!sampler.isGreedyTemperature(gen.sampling.temperature)) any_sampled = true;
                    if (gen.sampling.suppress_mask != null) any_suppress = true;
                }
                break :blk try arch_cooler.beginSample(xfm, .{
                    .entry = .verdict,
                    .rows = @intCast(verifying_rows),
                    .suppress = any_suppress,
                    .greedy = !any_sampled,
                });
            } else .{ .xfm = xfm, .on = false };
            var run_done = !run.on;
            errdefer if (!run_done) run.fail();
            {
                var lvs: [max_rows]Traits.Rounds.LazyVerdict = @splat(.{});
                var lv_made: usize = 0;
                defer for (lvs[0..lv_made]) |*lv| lv.deinit();
                var lazy_arrs: [max_rows]mlx.mlx_array = undefined;
                for (verify_slot_idx, 0..) |si, vi| {
                    if (verify_ids[vi].len == 0) return Traits.RowsWidthErr;
                    const gen = &batch[si].legacy_gen.?;
                    lvs[vi] = try Traits.Rounds.verdictBegin(Traits.Rounds.verdictInFor(gen, verify_logits[vi], verify_ids[vi], null));
                    lv_made = vi + 1;
                    lazy_arrs[vi] = lvs[vi].lazy();
                }
                const eval_vec = mlx.mlx_vector_array_new_data(&lazy_arrs, n_verifying);
                defer _ = mlx.mlx_vector_array_free(eval_vec);
                try mlx.check(mlx.mlx_eval(eval_vec));
                for (0..n_verifying) |vi| {
                    verdicts_out[vi] = try lvs[vi].read(verify_ids[vi][1..]);
                    if (accepteds_out) |acc| acc[vi] = verdicts_out[vi].accepted;
                }
            }
            if (!run_done) {
                run_done = true;
                try run.end();
            }
        }

        /// Resets every request in a batch and zeroes `ctx.cache.step` after a forward error.
        pub fn resetAllSlotsOnError(
            m: Traits.Model,
            ctxs: []const *ForwardCtx,
            reqs: []const Traits.Request,
        ) void {
            for (ctxs, reqs) |ctx, req| {
                Traits.resetRequest(m, req);
                ctx.cache.step = 0;
            }
        }

        /// Drops every open verify snapshot/mark on `groupForward` failure; once forward has touched state
        /// (`rollback_reset`), resets plain slots unconditionally (even when `pos == ctx.cache.step`) and
        /// resets any verifying slot whose snapshot was already closed or whose state is desynced.
        pub fn unwindGroupForwardOnError(
            xfm: *Trunk,
            m: Traits.Model,
            ctxs: []const *ForwardCtx,
            reqs: []const Traits.Request,
            opened_ctxs: []const ?*ForwardCtx,
            rollback_reset: bool,
        ) void {
            for (ctxs, reqs, opened_ctxs) |ctx, req, maybe_ctx| {
                const had_verify = Traits.hasOpenVerify(req);
                if (maybe_ctx) |open_ctx| {
                    Traits.dropGroupVerify(xfm, open_ctx, rollback_reset);
                }
                if (rollback_reset) {
                    const pos = Traits.requestPos(req);
                    if (maybe_ctx == null or !had_verify or pos == null or pos.? != ctx.cache.step) {
                        Traits.resetRequest(m, req);
                        ctx.cache.step = 0;
                    }
                }
            }
        }

        /// Records plain-batch grouped census across `batch`, checking per-slot model readiness
        /// (`Traits.slotReadyToDraft`) when both `m_opt` and `ctxs_opt` are supplied, else delegating
        /// to `recordGroupPlainBatch` with `Traits.groupEligible`.
        pub fn recordPlainBatch(
            m_opt: ?Traits.Model,
            batch: []const *Slot,
            ctxs_opt: ?[]const *ForwardCtx,
            plain_ns: u64,
            reason: group_policy.PlainReason,
        ) void {
            if (m_opt) |m| if (ctxs_opt) |ctxs| {
                for (batch, ctxs) |slot, ctx| {
                    const gen = if (slot.legacy_gen) |*g| g else continue;
                    if (!gen.drafter_on) continue;
                    const ready = if (Traits.requestOf(ctx)) |req|
                        Traits.slotReadyToDraft(m, gen, ctx, req)
                    else
                        false;
                    const slot_reason: group_policy.PlainReason = if (!ready) .ineligible else reason;
                    recordGroupPlainSlot(gen, plain_ns, slot_reason);
                }
                return;
            };
            recordGroupPlainBatch(batch, plain_ns, reason, Traits.groupEligible);
        }

        fn anySlotGroupable(m: Traits.Model, batch: []const *Slot, ctxs: []const *ForwardCtx) bool {
            for (batch, ctxs) |slot, ctx| {
                const gen = if (slot.legacy_gen) |*g| g else continue;
                const req = Traits.requestOf(ctx) orelse continue;
                if (Traits.slotReadyToDraft(m, gen, ctx, req)) return true;
            }
            return false;
        }

        pub fn plainBatchedForwardTimed(
            sch: *Scheduler,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            batch: []const *Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
            observe_gate: bool,
            round_draft_ms: ?f64,
            epoch_moved: bool,
        ) !PlainForwardResult {
            const m = Traits.modelOf(xfm) orelse return Traits.NoModelErr;
            const n = ctxs.len;
            if (n == 0 or n > max_rows or n > Traits.plainRowsCap(m)) return Traits.RowsWidthErr;
            var reqs: [max_rows]Traits.Request = undefined;
            for (ctxs, 0..) |ctx, i| {
                reqs[i] = Traits.requestOf(ctx) orelse return Traits.NoRequestErr;
            }
            const gs = Traits.groupSched(xfm);
            gs.ensure(Traits.cost_policy, xfm.config.expert_resident);
            if (comptime @hasDecl(Traits, "onPlainForwardEnter")) {
                Traits.onPlainForwardEnter(gs, n);
            }
            const observe = observe_gate and !epoch_moved;
            var timer: io_util.Stopwatch = if (!Traits.deferred_tick_obs and observe) io_util.Stopwatch.init(sch.io) else undefined;
            var forwarded = false;
            errdefer if (forwarded) resetAllSlotsOnError(m, ctxs, reqs[0..n]);
            const nax_ok = batchAllowsLmHeadNax(Traits.lmHeadNaxEligible(m), batch, n);
            const raw = try Traits.forwardPlain(
                allocator,
                xfm,
                m,
                next_tokens,
                reqs[0..n],
                nax_ok,
                if (!Traits.deferred_tick_obs and observe) &timer else null,
                &forwarded,
            );
            var plain_ns: u64 = 0;
            if (comptime Traits.deferred_tick_obs) {
                plain_ns = gs.estimatedPlainNs(n);
                if (observe) {
                    if (comptime !builtin.is_test) {
                        gs.pending_tick_obs = .{ .plain = .{
                            .n = n,
                            .round_draft_ms = round_draft_ms,
                            .epoch_moved = epoch_moved or anyEpochMoved(batch),
                        } };
                    }
                }
            } else {
                if (observe) {
                    plain_ns = raw.eval_ns;
                    if (comptime !builtin.is_test) {
                        const ms: f64 = @as(f64, @floatFromInt(plain_ns)) / 1e6;
                        gs.observePlain(n, ms, round_draft_ms, epoch_moved or anyEpochMoved(batch));
                    }
                } else {
                    plain_ns = gs.estimatedPlainNs(n);
                }
            }
            for (ctxs, reqs[0..n]) |ctx, req| ctx.cache.step = Traits.requestPos(req).?;
            return .{ .out = raw.out, .plain_ns = plain_ns };
        }

        pub fn plainBatchedForward(
            sch: *Scheduler,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            batch: []const *Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
            observe_gate: bool,
            round_draft_ms: ?f64,
            epoch_moved: bool,
            reason: group_policy.PlainReason,
        ) ![]mlx.mlx_array {
            const res = try plainBatchedForwardTimed(sch, allocator, xfm, batch, next_tokens, ctxs, observe_gate, round_draft_ms, epoch_moved);
            if (Traits.hasDrafter(xfm) and reason != .none) {
                recordPlainBatch(Traits.modelOf(xfm), batch, ctxs, res.plain_ns, reason);
            }
            return res.out;
        }

        /// One grouped speculative decode tick over `batch`: checks capacity and cost gate, runs arch
        /// batched drafting, allocates verify rows via calibrated marginal-gain knapsack (with optional
        /// narrow template snapping), verifies all slots in one joined forward, evaluates all verifying
        /// verdicts in one batched `mlx_eval`, cuts back verifying slots, commits & publishes accepted
        /// blocks, and returns `[1, 1, vocab]` logits for remaining plain slots in compacted `batch.*`.
        pub fn groupForward(
            sch: *Scheduler,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            batch: *[]*Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
        ) ![]mlx.mlx_array {
            const m = Traits.modelOf(xfm) orelse return Traits.NoModelErr;
            const gs = Traits.groupSched(xfm);
            gs.ensure(Traits.cost_policy, xfm.config.expert_resident);
            const n = ctxs.len;
            if (n == 0 or n > max_rows) return Traits.RowsWidthErr;
            const cap = Traits.joinedCap(xfm, m);
            const epoch_moved = anyEpochMoved(batch.*);

            if (!Traits.groupFitsCap(m, cap, n)) {
                return plainBatchedForward(
                    sch,
                    allocator,
                    xfm,
                    batch.*,
                    next_tokens,
                    ctxs,
                    false,
                    null,
                    epoch_moved,
                    if (Traits.draftBlockLen(m) == 0) .ineligible else .cap,
                );
            }

            var reqs: [max_rows]Traits.Request = undefined;
            var wants_draft: [max_rows]bool = @splat(false);
            var n_elig: usize = 0;
            var any_forced = false;
            for (batch.*, ctxs, 0..) |slot, ctx, i| {
                reqs[i] = Traits.requestOf(ctx) orelse return Traits.NoRequestErr;
                const gen = if (slot.legacy_gen) |*g| g else continue;
                if (!Traits.slotReadyToDraft(m, gen, ctx, reqs[i])) continue;
                wants_draft[i] = true;
                n_elig += 1;
                if (slotForcesDraft(gen)) any_forced = true;
            }
            if (n_elig == 0) {
                return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, null, epoch_moved, .ineligible);
            }

            // Clear any stale `.plain` cooldown inherited from an earlier low-acceptance batch when batch
            // membership changes, while keeping the calibrated `serial_ms` baseline.
            gs.resetGateOnBatchChange(n, batchSignature(ctxs));
            if (!builtin.is_test and !any_forced and gs.gates[n].next() == .plain) {
                return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, true, null, epoch_moved, .gate);
            }

            var draft_scope: Traits.DraftScope = .{};
            defer draft_scope.deinit();
            if (try Traits.draftGroup(sch, xfm, m, gs, batch.*, ctxs, reqs[0..n], wants_draft[0..n], cap, &draft_scope)) |fallback_reason| {
                return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, null, epoch_moved, fallback_reason);
            }
            const draft_ns = draft_scope.draft_ns;
            const draft_ms: f64 = @as(f64, @floatFromInt(draft_ns)) / 1e6;

            // Allocate verify widths across all slots by calibrated confidence marginal gain (exact greedy knapsack).
            var min_rows_slot: [max_rows]usize = @splat(1);
            var max_rows_slot: [max_rows]usize = @splat(1);
            var prob_buf: [max_rows][max_rows]f32 = undefined;
            var prob_slices: [max_rows][]const f32 = @splat(&.{});
            var desired_rows: [max_rows]usize = @splat(1);
            Traits.fillSlotBounds(
                m,
                gs,
                batch.*,
                &draft_scope,
                cap,
                n,
                min_rows_slot[0..n],
                max_rows_slot[0..n],
                &prob_buf,
                prob_slices[0..n],
                desired_rows[0..n],
            );

            // Price marginal verify rows against true plain tick latency (`plainAt(n)`, excluding sunk `draft_ms`)
            // so we only spend extra verify rows whose marginal tokens/ms beat plain joined decode.
            var alloc_census: group_policy.AllocCensus = .{};
            if (comptime !(Traits.uniform_widths_in_test and builtin.is_test)) {
                group_policy.allocateGroupWidthsWithCensus(
                    n,
                    cap,
                    gs.cost.plainAt(n),
                    gs.cost.row_ms,
                    min_rows_slot[0..n],
                    max_rows_slot[0..n],
                    prob_slices[0..n],
                    desired_rows[0..n],
                    &alloc_census,
                );
            }

            var perm: [max_rows]usize = undefined;
            var final_rows: [max_rows]usize = @splat(1);
            for (0..n) |i| {
                perm[i] = i;
                final_rows[i] = desired_rows[i];
            }
            if (comptime @hasDecl(Traits, "finalizeWidths")) {
                switch (Traits.finalizeWidths(
                    m,
                    gs,
                    n,
                    cap,
                    any_forced,
                    min_rows_slot[0..n],
                    max_rows_slot[0..n],
                    prob_slices[0..n],
                    desired_rows[0..n],
                    perm[0..n],
                    final_rows[0..n],
                )) {
                    .proceed => {},
                    .plain_fallback => |fb| {
                        const res = try plainBatchedForwardTimed(
                            sch,
                            allocator,
                            xfm,
                            batch.*,
                            next_tokens,
                            ctxs,
                            fb.allow_plain,
                            draft_ms,
                            epoch_moved or anyEpochMoved(batch.*),
                        );
                        recordGroupPlainPostDraft(
                            batch.*,
                            draft_scope.slot_draft_idx[0..n],
                            max_rows_slot[0..n],
                            desired_rows[0..n],
                            &alloc_census,
                            draft_ns + res.plain_ns,
                            fb.template_cap_blocked,
                        );
                        return res.out;
                    },
                }
            }

            var plain_ids: [max_rows][1]u32 = undefined;
            var seg_ids: [max_rows][]const u32 = undefined;
            var opened_ctxs: [max_rows]?*ForwardCtx = @splat(null);
            var rollback_reset = false;
            errdefer unwindGroupForwardOnError(xfm, m, ctxs, reqs[0..n], opened_ctxs[0..n], rollback_reset);

            var total_rows: usize = 0;
            var n_verifying_pre: usize = 0;
            for (0..n) |k| {
                const orig = perm[k];
                const w_k = final_rows[orig];
                if (w_k >= 2) {
                    const d = draft_scope.slot_draft_idx[orig].?;
                    const ids = draft_scope.idsFor(d)[0..w_k];
                    try Traits.beginGroupVerify(xfm, ctxs[orig], ids);
                    opened_ctxs[orig] = ctxs[orig];
                    seg_ids[orig] = ids;
                    n_verifying_pre += 1;
                } else {
                    plain_ids[orig] = .{next_tokens[orig]};
                    seg_ids[orig] = &plain_ids[orig];
                }
                total_rows += w_k;
            }

            if (comptime @hasDecl(Traits, "onVerifyForwardEnter")) {
                Traits.onVerifyForwardEnter(gs, n, n_verifying_pre, total_rows, perm[0..n], final_rows[0..n]);
            }

            var verify_timer = io_util.Stopwatch.init(sch.io);
            var views: [max_rows]mlx.mlx_array = @splat(mlx.mlx_array_new());
            defer for (views[0..n]) |v| if (v.ctx != null) {
                _ = mlx.mlx_array_free(v);
            };
            const nax_ok = batchAllowsLmHeadNax(Traits.lmHeadNaxEligible(m), batch.*, total_rows);
            const fwd_anchor = try Traits.forwardVerify(
                xfm,
                m,
                reqs[0..n],
                perm[0..n],
                seg_ids[0..n],
                total_rows,
                nax_ok,
                &draft_scope,
                &rollback_reset,
                views[0..n],
            );
            defer _ = mlx.mlx_array_free(fwd_anchor);

            // If confidence pruning kept every slot at 1 row, evaluate once (for gate accounting) and return plain views.
            if (n_verifying_pre == 0) {
                const eval_target = if (fwd_anchor.ctx != null) fwd_anchor else views[0];
                try mlx.check(mlx.mlx_array_eval(eval_target));
                const verify_ns = verify_timer.read();
                const out = try allocator.alloc(mlx.mlx_array, n);
                if (comptime !builtin.is_test) {
                    const verify_ms: f64 = @as(f64, @floatFromInt(verify_ns)) / 1e6;
                    gs.observePlain(n, verify_ms, if (!any_forced) draft_ms else null, epoch_moved or anyEpochMoved(batch.*));
                }
                for (batch.*, ctxs, reqs[0..n], 0..) |slot, ctx, req, i| {
                    ctx.cache.step = Traits.requestPos(req).?;
                    out[i] = views[i];
                    views[i] = mlx.mlx_array_new();
                    if (slot.legacy_gen) |*gen| if (gen.drafter_on) {
                        if (comptime @hasDecl(Traits, "onPlainSlotAfterDraft")) {
                            Traits.onPlainSlotAfterDraft(gen, draft_scope.slot_draft_idx[i], prob_slices[i]);
                        }
                        gen.drafter_stats.group_refused_drafts += alloc_census.refused_drafts[i];
                        gen.drafter_stats.group_refused_exp_tok += alloc_census.refused_exp_tok[i];
                        recordGroupPlainSlot(gen, draft_ns + verify_ns, group_policy.classifyGroupPlain(draft_scope.slot_draft_idx[i], max_rows_slot[i], alloc_census.cap_blocked_first_draft[i]));
                    };
                }
                return out;
            }

            // Phase 1: evaluate ALL verifying slots' verdicts in one GPU wait before any state cutback.
            var verify_slot_idx: [max_rows]usize = undefined;
            var verify_reqs: [max_rows]Traits.Request = undefined;
            var verify_ctxs: [max_rows]*ForwardCtx = undefined;
            var slot_verify_idx: [max_rows]?usize = @splat(null);
            var verify_heads: [max_rows]mlx.mlx_array = @splat(mlx.mlx_array_new());
            defer for (verify_heads) |h| if (h.ctx != null) {
                _ = mlx.mlx_array_free(h);
            };
            var verify_logits: [max_rows]mlx.mlx_array = undefined;
            var verify_ids: [max_rows][]const u32 = undefined;
            var n_verifying: usize = 0;

            for (batch.*, 0..) |slot, orig| {
                const w = final_rows[orig];
                if (w < 2) continue;
                const gen = if (slot.legacy_gen) |*g| g else return Traits.NoGeneratorErr;
                const cut = Traits.Rounds.roundRows(gen, seg_ids[orig], w);
                if (cut < w) {
                    const vocab = mlx.getShape(views[orig])[2];
                    const verdict_s = Traits.verdictStream(xfm, xfm.outStream());
                    try mlx.check(mlx.mlx_slice(&verify_heads[n_verifying], views[orig], &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(cut), vocab }, 3, &[_]c_int{ 1, 1, 1 }, 3, verdict_s));
                    verify_logits[n_verifying] = verify_heads[n_verifying];
                } else {
                    verify_logits[n_verifying] = views[orig];
                }
                slot_verify_idx[orig] = n_verifying;
                verify_slot_idx[n_verifying] = orig;
                verify_reqs[n_verifying] = reqs[orig];
                verify_ctxs[n_verifying] = ctxs[orig];
                verify_ids[n_verifying] = seg_ids[orig][0..cut];
                n_verifying += 1;
            }

            var verdicts: [max_rows]Traits.Rounds.Verdict = undefined;
            var accepteds: [max_rows]usize = undefined;
            try evalGroupVerdicts(
                xfm,
                batch.*,
                verify_slot_idx[0..n_verifying],
                verify_logits[0..n_verifying],
                verify_ids[0..n_verifying],
                Traits.samplePlanned(m, &draft_scope),
                verdicts[0..n_verifying],
                accepteds[0..n_verifying],
            );
            const verify_eval_ns = verify_timer.read();

            // Pre-allocate exact plain logits output before Phase 2 cuts so OOM rolls back cleanly while marks are open.
            const plain_n = n - n_verifying;
            const out = try allocator.alloc(mlx.mlx_array, plain_n);
            errdefer allocator.free(out);

            // Phase 2: cut back and commit kept rows across verifying requests.
            try Traits.finishGroupVerify(
                xfm,
                verify_ctxs[0..n_verifying],
                verify_reqs[0..n_verifying],
                verify_slot_idx[0..n_verifying],
                accepteds[0..n_verifying],
                &draft_scope,
                opened_ctxs[0..n],
            );
            const finish_ns = verify_timer.read();
            // Snapshot epoch_moved AFTER timed forward/eval/finish and BEFORE compaction overwrites `batch.*`.
            const post_epoch_moved = epoch_moved or anyEpochMoved(batch.*);

            // Phase 3: complete all fallible verdict commits before any irreversible publish or `batch.*` compaction.
            var results: [max_rows]Generator.DrafterStepResult = undefined;
            var committed_confs: [max_rows][]const f32 = undefined;
            var committed: usize = 0;
            errdefer for (results[0..committed]) |r| allocator.free(r.tokens);
            for (0..n_verifying) |vi| {
                const orig = verify_slot_idx[vi];
                const slot = batch.*[orig];
                const gen = if (slot.legacy_gen) |*g| g else return Traits.NoGeneratorErr;
                const d = draft_scope.slot_draft_idx[orig].?;
                const ids = verify_ids[vi];
                const full_conf = draft_scope.confFor(d);
                const conf_slice = full_conf[0..@min(ids.len -| 1, full_conf.len)];
                committed_confs[vi] = conf_slice;
                results[vi] = try Traits.Rounds.commitVerdict(gen, allocator, ids, conf_slice, verdicts[vi], draft_ns, finish_ns);
                committed = vi + 1;
            }

            // All fallible work is done; publish accepted blocks and compact plain slots infallibly.
            var total_tokens: u32 = 0;
            var kept: usize = 0;
            for (batch.*, ctxs, reqs[0..n], 0..) |slot, ctx, req, orig| {
                const w = final_rows[orig];
                ctx.cache.step = Traits.requestPos(req).?;
                if (slot.legacy_gen) |*gen| {
                    recordGroupSlotCensus(
                        gen,
                        draft_scope.slot_draft_idx[orig],
                        max_rows_slot[orig],
                        desired_rows[orig],
                        w,
                        prob_slices[orig],
                        alloc_census.refused_drafts[orig],
                        alloc_census.refused_exp_tok[orig],
                        alloc_census.cap_blocked_first_draft[orig],
                        draft_ns + finish_ns,
                    );
                }
                if (slot_verify_idx[orig]) |vi| {
                    const gen = &slot.legacy_gen.?;
                    if (!sampler.isGreedyTemperature(gen.sampling.temperature)) gen.sampling.draw +%= verdicts[vi].accepted + 1;
                    const result = results[vi];
                    defer allocator.free(result.tokens);
                    total_tokens += @intCast(result.tokens.len);
                    if (comptime @hasDecl(Traits, "beforePublishVerifySlot")) {
                        Traits.beforePublishVerifySlot(slot, req);
                    }
                    scheduler.publishSpeculativeBlock(sch, slot, gen, result.tokens);
                    if (comptime @hasDecl(Traits, "afterPublishVerifySlot")) {
                        Traits.afterPublishVerifySlot(gs, slot, gen, result.tokens, committed_confs[vi], verify_ids[vi], verdicts[vi]);
                    }
                    _ = mlx.mlx_array_free(views[orig]);
                    views[orig] = mlx.mlx_array_new();
                } else {
                    if (comptime @hasDecl(Traits, "onPlainSlotAfterDraft")) {
                        if (slot.legacy_gen) |*gen| if (gen.drafter_on) {
                            Traits.onPlainSlotAfterDraft(gen, draft_scope.slot_draft_idx[orig], prob_slices[orig]);
                        };
                    }
                    out[kept] = views[orig];
                    views[orig] = mlx.mlx_array_new();
                    batch.*[kept] = slot;
                    kept += 1;
                    total_tokens += 1;
                }
            }
            if (comptime !builtin.is_test) {
                const verify_only_ms: f64 = @as(f64, @floatFromInt(verify_eval_ns)) / 1e6;
                const finish_overhead_ms: f64 = @max(0.0, @as(f64, @floatFromInt(finish_ns -| verify_eval_ns)) / 1e6);
                if (comptime Traits.deferred_tick_obs) {
                    if (kept == 0) {
                        gs.observeVerify(n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, total_tokens, any_forced, post_epoch_moved);
                    } else {
                        gs.pending_tick_obs = .{ .verify = .{
                            .n = n,
                            .total_rows = total_rows,
                            .draft_ms = draft_ms,
                            .verify_only_ms = verify_only_ms,
                            .finish_overhead_ms = finish_overhead_ms,
                            .pre_ns = draft_ns + finish_ns,
                            .total_tokens = total_tokens,
                            .any_forced = any_forced,
                            .epoch_moved = post_epoch_moved,
                        } };
                    }
                } else {
                    gs.observeVerify(n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, total_tokens, any_forced, post_epoch_moved);
                }
            }
            batch.* = batch.*[0..kept];
            return out;
        }

        /// Top-level `arch/sched.batchedForward` dispatch: runs grouped speculation (`groupForward`) when
        /// enabled, eligible, and within row capacity, else plain joined rows (`plainBatchedForward`).
        pub fn batchedForward(
            sch: *Scheduler,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            batch: *[]*Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
            rope_offsets: []const u32,
            arm: sched.BatchArm,
            hidden_rows: ?*?[]mlx.mlx_array,
        ) ![]mlx.mlx_array {
            _ = .{ rope_offsets, arm, hidden_rows };
            const m = Traits.modelOf(xfm) orelse return Traits.NoModelErr;
            const gs = Traits.groupSched(xfm);
            gs.ensure(Traits.cost_policy, xfm.config.expert_resident);
            gs.pending_tick_obs = null;
            const n = ctxs.len;
            if (n < Traits.joined_rows_min or n > max_rows) return Traits.RowsWidthErr;
            const epoch_moved = anyEpochMoved(batch.*);
            if (Traits.groupsAllowed(xfm)) {
                const cap = Traits.joinedCap(xfm, m);
                const any_elig = anySlotGroupable(m, batch.*, ctxs);
                if (any_elig and Traits.groupFitsCap(m, cap, n)) {
                    return groupForward(sch, allocator, xfm, batch, next_tokens, ctxs);
                }
                const fallback_reason: group_policy.PlainReason = if (!any_elig or Traits.draftBlockLen(m) == 0) .ineligible else .cap;
                return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, null, epoch_moved, fallback_reason);
            }
            return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, null, epoch_moved, .none);
        }

        /// Completes deferred post-sample tick observation on architectures with `deferred_tick_obs`.
        pub fn observeBatchedTick(xfm: *Trunk, tick_ns: u64) void {
            const gs = Traits.groupSched(xfm);
            if (comptime builtin.is_test) {
                gs.pending_tick_obs = null;
                return;
            }
            gs.completePendingTick(tick_ns);
        }
    };
}

const testing = std.testing;

test "group_sched: allSlotsUnseededNonGreedy rejects NaN top_p, min_p, temperature, greedy, seeded, and degenerate configs" {
    var s0 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var s1 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var g0: Generator = undefined;
    g0.sampling = .{ .temperature = 0.8, .top_p = 0.95, .min_p = 0.05, .top_k = 40, .seed = null };
    const g1 = g0;
    s0.legacy_gen = g0;
    s1.legacy_gen = g1;

    const batch = [_]*Slot{ &s0, &s1 };
    try testing.expect(!allSlotsUnseededNonGreedy(&.{}));
    try testing.expect(allSlotsUnseededNonGreedy(&batch));

    // NaN top_p, min_p, and temperature must all be rejected (fixes NaN comparison bypass).
    s0.legacy_gen.?.sampling = .{ .temperature = 0.8, .top_p = std.math.nan(f32), .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.legacy_gen.?.sampling = .{ .temperature = 0.8, .min_p = std.math.nan(f32), .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.legacy_gen.?.sampling = .{ .temperature = std.math.nan(f32), .top_p = 0.95, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.legacy_gen.?.sampling = .{ .temperature = std.math.inf(f32), .top_p = 0.95, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));

    // Greedy, seeded, and degenerate top_k/top_p/min_p boundaries.
    s0.legacy_gen.?.sampling = .{ .temperature = 0.0, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.legacy_gen.?.sampling = .{ .temperature = 0.8, .seed = 7 };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.legacy_gen.?.sampling = .{ .temperature = 0.8, .top_k = 1, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.legacy_gen.?.sampling = .{ .temperature = 0.8, .top_p = 0.0, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.legacy_gen.?.sampling = .{ .temperature = 0.8, .min_p = 1.0, .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));

    // Falls back to slot.sampling when legacy_gen is null.
    s0.legacy_gen = null;
    s0.sampling = .{ .temperature = 0.7, .top_p = 0.9, .min_p = 0.0, .seed = null };
    try testing.expect(allSlotsUnseededNonGreedy(&batch));
    s0.sampling.top_p = std.math.nan(f32);
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.sampling = .{ .temperature = 0.7, .min_p = std.math.nan(f32), .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
    s0.sampling = .{ .temperature = std.math.nan(f32), .seed = null };
    try testing.expect(!allSlotsUnseededNonGreedy(&batch));
}

test "group_sched: batchAllowsLmHeadNax gates on model eligibility, NAX profile, > PROJECT_ROWS_MAX, and unseeded non-greedy slots" {
    const exl3 = @import("sushi_exl3");
    const prof = exl3.device.withProfile(exl3.device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
    defer prof.end();

    var s0 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var s1 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    s0.sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = null };
    s1.sampling = .{ .temperature = 0.9, .top_p = 0.9, .seed = null };
    const batch = [_]*Slot{ &s0, &s1 };

    const thresh: usize = @intCast(exl3.project_rows.PROJECT_ROWS_MAX);
    try testing.expect(!batchAllowsLmHeadNax(true, &batch, thresh));
    try testing.expect(batchAllowsLmHeadNax(true, &batch, thresh + 1));
    try testing.expect(!batchAllowsLmHeadNax(false, &batch, thresh + 1));

    s1.sampling.top_p = std.math.nan(f32);
    try testing.expect(!batchAllowsLmHeadNax(true, &batch, thresh + 1));
}

test "group_sched: batchSignature is order-independent and distinguishes member generation changes" {
    var kv0 = try @import("kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    var kv1 = try @import("kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    var off0: usize = 0;
    var off1: usize = 0;
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .ssm_member_gen = 11 };
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &off1, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .ssm_member_gen = 22 };

    const sig_ab = batchSignature(&.{ &ctx0, &ctx1 });
    const sig_ba = batchSignature(&.{ &ctx1, &ctx0 });
    try testing.expectEqual(sig_ab, sig_ba);
    try testing.expect(sig_ab != 0);

    // Changing generation ID produces a different signature.
    ctx1.ssm_member_gen = 23;
    try testing.expect(batchSignature(&.{ &ctx0, &ctx1 }) != sig_ab);

    // Zero generation ID falls back to context pointer address.
    ctx0.ssm_member_gen = 0;
    ctx1.ssm_member_gen = 0;
    const ptr_ab = batchSignature(&.{ &ctx0, &ctx1 });
    try testing.expectEqual(ptr_ab, batchSignature(&.{ &ctx1, &ctx0 }));
    try testing.expect(ptr_ab != batchSignature(&.{&ctx0}));
}

test "group_sched: anyEpochMoved detects any slot whose generator moved work epoch" {
    var s0 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var s1 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    try testing.expect(!anyEpochMoved(&.{}));
    try testing.expect(!anyEpochMoved(&.{ &s0, &s1 }));

    var g0: Generator = undefined;
    g0.work_epoch = 1;
    g0.epoch_moved = false;
    g0.mtp_regime_clock = .{};
    g0.mtp_serial_clock = .{};
    g0.mtp_serial_warm = 0;
    g0.spec_round_prev_width = null;
    g0.spec_round_prev_width2 = null;
    s0.legacy_gen = g0;
    s1.legacy_gen = g0;
    try testing.expect(!anyEpochMoved(&.{ &s0, &s1 }));

    s1.legacy_gen.?.enterEpoch(2);
    try testing.expect(anyEpochMoved(&.{ &s0, &s1 }));
}

test "group_sched: rowsOf slices a 2D [n, vocab] logits array into n [1, 1, vocab] rows" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    const shape = [_]c_int{ 3, 2 };
    const joined = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(joined);

    const rows = try rowsOf(testing.allocator, joined, 3, s);
    defer {
        for (rows) |a| _ = mlx.mlx_array_free(a);
        testing.allocator.free(rows);
    }
    try testing.expectEqual(@as(usize, 3), rows.len);
    for (rows, 0..) |r, i| {
        try mlx.check(mlx.mlx_array_eval(r));
        const sh = mlx.getShape(r);
        try testing.expectEqualSlices(c_int, &.{ 1, 1, 2 }, sh);
        const ptr = mlx.mlx_array_data_float32(r).?;
        try testing.expectEqual(data[i * 2], ptr[0]);
        try testing.expectEqual(data[i * 2 + 1], ptr[1]);
    }
}

test "group_sched: slotWantsGroupDraft, recordGroupPlainBatch, and recordGroupSlotCensus classify plain reasons accurately" {
    var gen_a: Generator = undefined;
    gen_a.drafter_on = true;
    gen_a.max_tokens = 32;
    gen_a.completion_tokens = 0;
    gen_a.drafter_diag = .off;
    gen_a.drafter_policy = .{};
    gen_a.drafter_stats = .{};

    var gen_b = gen_a;
    gen_b.drafter_policy.range.max_rows = 1;

    try testing.expect(slotWantsGroupDraft(&gen_a, true));
    try testing.expect(!slotWantsGroupDraft(&gen_a, false));
    try testing.expect(!slotWantsGroupDraft(&gen_b, true));

    const alwaysEligible = struct {
        fn f(_: *const Generator) bool {
            return true;
        }
    }.f;
    var s_a = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var s_b = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    s_a.legacy_gen = gen_a;
    s_b.legacy_gen = gen_b;
    recordGroupPlainBatch(&.{ &s_a, &s_b }, 5_000_000, .gate, alwaysEligible);
    try testing.expectEqual(@as(u64, 1), s_a.legacy_gen.?.drafter_stats.group_plain_gate);
    try testing.expectEqual(@as(u64, 1), s_b.legacy_gen.?.drafter_stats.group_plain_inelig);
    try testing.expectEqual(@as(u32, 0), s_a.legacy_gen.?.drafter_stats.rows_hist[1]);

    // Narrowed slot credits refused drafts and classifies narrowed plain slot as .cap.
    const probs = [_]f32{ 0.9, 0.8 };
    recordGroupSlotCensus(&s_a.legacy_gen.?, 0, 3, 3, 1, &probs, 0, 0.0, false, 3_000_000);
    try testing.expectEqual(@as(u64, 2), s_a.legacy_gen.?.drafter_stats.group_refused_drafts);
    try testing.expectApproxEqAbs(@as(f64, 0.9 + 0.72), s_a.legacy_gen.?.drafter_stats.group_refused_exp_tok, 1e-6);
    try testing.expectEqual(@as(u64, 1), s_a.legacy_gen.?.drafter_stats.group_plain_cap);

    // Runtime.recordPlainBatch with non-null m_opt and null ctxs_opt falls back safely to recordGroupPlainBatch.
    const StubTraits = struct {
        pub const Model = u8;
        pub fn requestOf(_: *const ForwardCtx) ?u8 {
            return null;
        }
        pub fn slotReadyToDraft(_: Model, _: *const Generator, _: *const ForwardCtx, _: u8) bool {
            unreachable;
        }
        pub fn groupEligible(_: *const Generator) bool {
            return true;
        }
    };
    Runtime(StubTraits).recordPlainBatch(@as(u8, 1), &.{ &s_a, &s_b }, null, 2_000_000, .gain);
    try testing.expectEqual(@as(u64, 1), s_a.legacy_gen.?.drafter_stats.group_plain_gain);
    try testing.expectEqual(@as(u64, 2), s_b.legacy_gen.?.drafter_stats.group_plain_inelig);
}
