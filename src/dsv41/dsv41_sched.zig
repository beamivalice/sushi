//! DeepSeek-V4.1 as the scheduler sees it: a streamed load runs one request at a time over a decode state its slot
//! request holds while it runs and the model parks between requests; a fully resident load joins its slots' requests as
//! rows of one decode forward, each over a state of its own. Restore points always go to SSD, and a thought point is
//! written behind a DSpark round.
const std = @import("std");
const testTrunk = @import("../test_support.zig").testTrunk;
const arch_handle = @import("../arch/handle.zig");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const transformer = @import("../trunk.zig");
const prefix_cache = @import("../prefix_cache.zig");
const prefix_arch = @import("../arch/prefix.zig");
const model_registry = @import("../model_registry.zig");
const scheduler = @import("../scheduler.zig");
const generate = @import("../generate.zig");
const sched = @import("../arch/sched.zig");
const dsv41_prefix = @import("dsv41_prefix.zig");
const dsv41_borrow = @import("dsv41_borrow.zig");
const thought_point = @import("dsv41_thought_point.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_serving = @import("dsv41_serving.zig");
const log = @import("../log.zig");
const dsv41_plan = @import("dsv41_plan.zig");

const Slot = scheduler.Slot;
const Scheduler = scheduler.Scheduler;
const Trunk = transformer.Trunk;
const ForwardCtx = transformer.ForwardCtx;
const Generator = generate.Generator;
const ModelConfig = model.ModelConfig;

pub fn facts(config: *const ModelConfig) sched.Facts {
    _ = config;
    return .{ .always_write_through = true };
}

pub fn coolerRows(config: *const ModelConfig) sched.CoolerRows {
    if (!config.expert_resident) {
        const cap = if (config.dsv41) |c| dsv41_config.streamedRowsCap(c.experts, c.top_k, config.expert_cache_slots, joinedRowsMax()) else 1;
        if (cap <= 1) return .{ .rows = 1, .why = "its routed experts stream from SSD (the expert cache is one request's working set)" };
        if (!@import("../cooler_side.zig").onEngine(config)) return .{ .rows = 1, .why = "its decode runs on MLX" };
        if (config.dsv41) |c| if (!c.widthExactLayout()) return .{ .rows = 1, .why = "its FP8 trunk or FP4 experts give a row other bytes beside other rows" };
        return .{ .rows = cap, .note = "streamed expert cache holds >= 2 * top_k slots/layer; joined rows amortize dense trunk and coalesce SSD fills" };
    }
    // Rows are Sushi Cooler's: the user's opt-out to MLX keeps the one-request decode it had.
    if (!@import("../cooler_side.zig").onEngine(config)) return .{ .rows = 1, .why = "its decode runs on MLX" };
    if (config.dsv41) |c| if (!c.widthExactLayout()) return .{ .rows = 1, .why = "its FP8 trunk or FP4 experts give a row other bytes beside other rows" };
    return .{ .rows = joinedRowsMax(), .note = "steps run the exact arm (+~0.6 ms a step on NAX); a conversation's state stays live for its next turn" };
}

/// The rows a joined forward carries with each row its one-row step's bytes (`Model.maxJoinedRows`): 16 with matrix
/// units, 8 without.
fn joinedRowsMax() usize {
    return @intCast(@import("sushi_exl3").project_rows.rowsMax(.{ .exact = true, .wide = true }));
}

/// The rows the load joins; 1 for a streamed load.
fn joinedRows(config: *const ModelConfig) usize {
    return coolerRows(config).rows;
}

pub fn batches(config: *const ModelConfig) bool {
    return joinedRows(config) > 1;
}

pub fn allowsHostedNarrow(slot: *const Slot) bool {
    const h = slot.model.handle orelse return false;
    if (!arch_handle.onEngine(h, slot.model.config)) return true;
    const xfm = arch_handle.trunk(h);
    const m = xfm.arch_state.dsv41.model orelse return false;
    const p = m.plans orelse return false;
    if (p.host.narrow_arena == null) return false;
    if (slot.legacy_gen) |*g| {
        if (g.drafter_on) {
            if (!dsv41_plan.groupPlanned(m)) return false;
            const verify_max = dsv41_plan.groupVerifyMax(m);
            if (g.drafter_diag != .off) return false;
            if (g.drafter_copy_rows) |cr| if (cr > verify_max) return false;
        }
    }
    return true;
}

pub fn sampleJoinedRows(
    xfm: *Trunk,
    gens: []const *Generator,
    rows: []const mlx.mlx_array,
    params: []@import("../sampler.zig").SamplingParams,
    out: []i32,
) !bool {
    const m = xfm.arch_state.dsv41.model orelse return false;
    const p = m.plans orelse return false;
    if (!p.sample.planned) return false;
    std.debug.assert(gens.len == rows.len and rows.len == params.len and out.len == rows.len);
    const chunk_max = @import("dsv41_sample_plan.zig").token_slots / 2;
    var base: usize = 0;
    while (base < rows.len) {
        const count = @min(chunk_max, rows.len - base);
        var kept: [chunk_max]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (kept[0..made]) |k| {
            _ = mlx.mlx_array_free(k);
        };
        for (0..count) |j| {
            const i = base + j;
            const gen = gens[i];
            const step = gen.stepFor(rows[i]);
            const run = try @import("../arch/cooler.zig").beginSample(xfm, step.mix());
            const lazy = @import("../sampler.zig").sampleStep(std.heap.page_allocator, step, xfm.outStream()) catch |e| {
                run.fail();
                return e;
            };
            kept[j] = try run.token(lazy);
            made = j + 1;
        }
        const vec = mlx.mlx_vector_array_new_data(&kept, made);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        for (0..count) |j| {
            const i = base + j;
            var token: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&token, kept[j]));
            out[i] = token;
            params[i].draw +%= 1;
        }
        base += count;
    }
    return true;
}

pub fn rowCap(config: *const ModelConfig) ?usize {
    const n = joinedRows(config);
    return if (n > 1) n else null;
}

pub fn modelBatches(xfm: *const Trunk) bool {
    const m = xfm.arch_state.dsv41.model orelse return false;
    return m.serves_rows;
}

/// Each row's attention reads its own request's state: nothing pads.
pub fn padsBatch(config: *const ModelConfig) bool {
    return joinedRows(config) <= 1;
}

/// Two or more DeepSeek slots decoding together join into one tick: when DSpark is active, `groupForward` runs batched
/// DSpark drafting + joined multi-row verify across the group instead of serializing one slot at a time.
pub const rows_company_min: usize = 2;

/// A DSpark slot on a load that joins rows joins the group tick when in company (running grouped DSpark); alone it
/// runs solo DSpark.
pub fn tickClass(slot: *const Slot) sched.TickClass {
    const gen = if (slot.legacy_gen) |*g| g else return .none;
    if (!gen.drafter_on or gen.done) return .none;
    if (slot.sampling.constraint != null or @import("../sampler.zig").penaltyActive(slot.sampling)) return .none;
    return if (modelBatches(arch_handle.trunk(slot.model.handle orelse return .none))) .rows_company else .none;
}

/// A slot joins once its prefill made its request's state.
pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    const m = xfm.arch_state.dsv41.model orelse return true;
    if (!m.serves_rows) return true;
    const r = dsv41_state.requestOf(ctx) orelse return false;
    return r.state != null;
}

/// Rows are positioned by each request's state; the tick moves the slot's offset as a solo step would leave it.
pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    const m = xfm.arch_state.dsv41.model orelse return null;
    if (!m.serves_rows) return null;
    for (ctxs) |c| if (!readyToBatch(xfm, c)) return null;
    return .{ .moe_positions = false, .advances_offset = true };
}

/// Per-drafting-slot verify row budget (including `t1`) when `n_drafting` of `n_slots` slots draft inside `cap` total
/// joined rows: plain slots reserve 1 row each, and remaining rows divide evenly across drafting slots up to `block + 1`.
fn groupBudget(block: usize, cap: usize, n_slots: usize, n_drafting: usize) usize {
    if (n_drafting == 0 or n_slots > cap) return 1;
    const avail = cap -| (n_slots - n_drafting);
    return @min(block + 1, @max(1, avail / n_drafting));
}

fn clampGroupPrior(p: f32) f64 {
    return if (!std.math.isFinite(p)) 0.75 else std.math.clamp(@as(f64, p), 0.05, 0.98);
}

/// Confidence-weighted greedy draft width allocator across `n_drafting` slots (`sum(out_widths) <= cap`):
/// reserves at least `min_d[i]` (>= 1, clamped so remaining slots keep >= 1) per slot, then iteratively assigns +1
/// draft token to the slot maximizing marginal survival probability `prior^width`, breaking ties with `rr_offset`.
fn allocateDraftWidths(
    n_drafting: usize,
    cap: usize,
    min_d: []const usize,
    max_d: []const usize,
    priors: []const f32,
    rr_offset: usize,
    out_widths: []u32,
) void {
    if (n_drafting == 0 or n_drafting > max_rows or cap < n_drafting or min_d.len < n_drafting or max_d.len < n_drafting or priors.len < n_drafting or out_widths.len < n_drafting) {
        @memset(out_widths[0..@min(n_drafting, out_widths.len)], 0);
        return;
    }
    for (max_d[0..n_drafting]) |hi| if (hi == 0) {
        @memset(out_widths[0..n_drafting], 0);
        return;
    };
    var used: usize = 0;
    var surv: [max_rows]f64 = @splat(0.0);
    for (0..n_drafting) |i| {
        const rem_slots = n_drafting - 1 - i;
        const cap_here = @max(@as(usize, 1), cap -| used -| rem_slots);
        const lo = @max(@as(usize, 1), @min(@min(min_d[i], max_d[i]), cap_here));
        out_widths[i] = @intCast(lo);
        used += lo;
        const p = clampGroupPrior(priors[i]);
        surv[i] = std.math.pow(f64, p, @floatFromInt(lo));
    }
    while (used < cap) {
        var best_i: ?usize = null;
        var best_surv: f64 = -1.0;
        for (0..n_drafting) |k| {
            const idx = (rr_offset + k) % n_drafting;
            if (out_widths[idx] >= max_d[idx]) continue;
            if (surv[idx] > best_surv) {
                best_surv = surv[idx];
                best_i = idx;
            }
        }
        const bi = best_i orelse break;
        out_widths[bi] += 1;
        used += 1;
        surv[bi] *= clampGroupPrior(priors[bi]);
    }
}

/// Online linear batch row-cost model for grouped DSpark verify width allocation.
const GroupCost = struct {
    base_ms: f64 = 12.5,
    row_ms: f64 = 3.8,
    draft_ms: f64 = 4.0,
    finish_ms: f64 = 0,
    row_samples: u32 = 0,
    plain_ms: [max_rows + 1]f64 = @splat(0),

    fn forLoad(resident: bool) GroupCost {
        return if (resident) .{} else .{ .base_ms = 35.0, .row_ms = 14.0, .draft_ms = 5.0 };
    }

    fn observePlain(self: *GroupCost, n: usize, ms: f64) void {
        if (!std.math.isFinite(ms) or ms <= 0 or n == 0 or n > max_rows) return;
        self.plain_ms[n] = if (self.plain_ms[n] > 0) 0.8 * self.plain_ms[n] + 0.2 * ms else ms;
    }

    fn observeVerify(
        self: *GroupCost,
        n: usize,
        total_rows: usize,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        draft_ms: f64,
    ) void {
        if (std.math.isFinite(draft_ms) and draft_ms > 0) self.draft_ms = 0.8 * self.draft_ms + 0.2 * draft_ms;
        if (std.math.isFinite(finish_overhead_ms) and finish_overhead_ms >= 0) {
            self.finish_ms = if (self.finish_ms > 0) 0.8 * self.finish_ms + 0.2 * finish_overhead_ms else finish_overhead_ms;
        }
        if (!std.math.isFinite(verify_only_ms) or verify_only_ms <= 0 or total_rows <= n) return;
        const base_n = self.plainAt(n);
        const extra: f64 = @floatFromInt(total_rows - n);
        const sample = std.math.clamp((verify_only_ms - base_n) / extra, 0.05, 80.0);
        // Converge rapidly on the first few samples (especially streamed loads where SSD cost varies by cache size).
        self.row_samples +|= 1;
        const alpha: f64 = if (self.row_samples <= 4) 1.0 / @as(f64, @floatFromInt(self.row_samples)) else 0.15;
        self.row_ms = (1.0 - alpha) * self.row_ms + alpha * sample;
    }

    fn plainAt(self: *const GroupCost, n: usize) f64 {
        if (n <= max_rows and self.plain_ms[n] > 0) return self.plain_ms[n];
        return self.base_ms + self.row_ms * @as(f64, @floatFromInt(n));
    }
};

const AllocCensus = struct {
    refused_drafts: [max_rows]u32 = @splat(0),
    refused_exp_tok: [max_rows]f64 = @splat(0),
    cap_blocked_first_draft: [max_rows]bool = @splat(false),
};

const PlainReason = enum { none, gate, cap, gain, ineligible };

fn unitProb(x: f64) f64 {
    return if (std.math.isFinite(x)) std.math.clamp(x, 0.0, 1.0) else 0.0;
}

fn unitProbF32(x: f32) f32 {
    return if (std.math.isFinite(x)) std.math.clamp(x, 0.0, 1.0) else 0.0;
}

/// Exact greedy marginal-gain row allocator across `n` slots (`sum(out_rows) <= cap`):
/// Starts every slot at `min_rows[i]` (at least 1, clamped so remaining slots always keep at least 1 row inside `cap`),
/// then iteratively grants +1 verify row to the drafting slot with the highest calibrated prefix survival probability
/// `q`, stopping as soon as adding that row would reduce expected batch tokens/sec (`q * exp_ms <= exp_tok * row_ms`).
fn allocateGroupWidths(
    n: usize,
    cap: usize,
    base_ms: f64,
    row_ms: f64,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
) void {
    allocateGroupWidthsWithCensus(n, cap, base_ms, row_ms, min_rows, max_rows_slot, probs, out_rows, null);
}

/// Same greedy allocator as `allocateGroupWidths`, optionally recording counterfactual cap-refused gain-positive drafts
/// when `total_rows >= cap`.
fn allocateGroupWidthsWithCensus(
    n: usize,
    cap: usize,
    base_ms: f64,
    row_ms: f64,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    out_rows: []usize,
    census: ?*AllocCensus,
) void {
    if (census) |c| c.* = .{};
    if (n == 0 or n > max_rows) return;
    var total_rows: usize = 0;
    var exp_tok: f64 = 0;
    var surv: [max_rows]f64 = @splat(1.0);
    for (0..n) |i| {
        const rem_slots = n - 1 - i;
        const cap_here = @max(@as(usize, 1), cap -| total_rows -| rem_slots);
        const lo = @max(@as(usize, 1), @min(@min(min_rows[i], max_rows_slot[i]), cap_here));
        out_rows[i] = lo;
        total_rows += lo;
        exp_tok += 1.0;
        for (0..lo - 1) |j| {
            const pj: f64 = if (j < probs[i].len) unitProb(@floatCast(probs[i][j])) else 0.0;
            surv[i] *= pj;
            exp_tok += surv[i];
        }
    }
    if (!std.math.isFinite(row_ms) or row_ms <= 0) return;
    const safe_base = if (std.math.isFinite(base_ms) and base_ms > 0) base_ms else 1e-3;
    var exp_ms: f64 = safe_base + row_ms * @as(f64, @floatFromInt(total_rows -| n));
    while (total_rows < cap) {
        var best_i: ?usize = null;
        var best_q: f64 = 0;
        for (0..n) |i| {
            const next_j = out_rows[i] - 1;
            if (out_rows[i] >= max_rows_slot[i] or next_j >= probs[i].len) continue;
            const pj: f64 = unitProb(@floatCast(probs[i][next_j]));
            const q = surv[i] * pj;
            if (q > best_q) {
                best_q = q;
                best_i = i;
            }
        }
        const bi = best_i orelse break;
        if (best_q * exp_ms <= exp_tok * row_ms) break;
        surv[bi] = best_q;
        out_rows[bi] += 1;
        total_rows += 1;
        exp_tok += best_q;
        exp_ms += row_ms;
    }
    if (census) |c| if (total_rows >= cap) {
        var sim_rows: [max_rows]usize = undefined;
        @memcpy(sim_rows[0..n], out_rows[0..n]);
        while (true) {
            var best_i: ?usize = null;
            var best_q: f64 = 0;
            for (0..n) |i| {
                const next_j = sim_rows[i] - 1;
                if (sim_rows[i] >= max_rows_slot[i] or next_j >= probs[i].len) continue;
                const pj: f64 = unitProb(@floatCast(probs[i][next_j]));
                const q = surv[i] * pj;
                if (q > best_q) {
                    best_q = q;
                    best_i = i;
                }
            }
            const bi = best_i orelse break;
            if (best_q * exp_ms <= exp_tok * row_ms) break;
            if (out_rows[bi] == 1 and sim_rows[bi] == 1) {
                c.cap_blocked_first_draft[bi] = true;
            }
            c.refused_drafts[bi] += 1;
            c.refused_exp_tok[bi] += best_q;
            surv[bi] = best_q;
            sim_rows[bi] += 1;
            exp_tok += best_q;
            exp_ms += row_ms;
        }
    };
}

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn batchSignature(ctxs: []const *ForwardCtx) u64 {
    var h: u64 = 0;
    for (ctxs) |ctx| {
        const id: u64 = if (ctx.ssm_member_gen != 0) ctx.ssm_member_gen else @intFromPtr(ctx);
        h ^= id *% 0x9e3779b97f4a7c15;
    }
    return h;
}

fn resetAllSlotsOnError(
    m: *dsv41_model.Model,
    ctxs: []const *ForwardCtx,
    segs: []const dsv41_model.Seg,
) void {
    for (ctxs, segs) |ctx, sg| {
        if (sg.request.state != null) {
            const lent = dsv41_model.lend(m, sg.request);
            defer lent.end();
            dsv41_model.resetState(m);
        }
        ctx.cache.step = 0;
    }
}

/// Resets every plain (non-verifying) slot in a grouped verify batch on error, unconditionally (even when
/// `st.n == ctx.cache.step`, because `extendRows` can mutate layer state before `advancePass` updates `st.n`).
fn resetPlainSlotsOnError(
    m: *dsv41_model.Model,
    ctxs: []const *ForwardCtx,
    segs: []const dsv41_model.Seg,
    slot_verify_idx: []const ?usize,
) void {
    for (ctxs, segs, 0..) |ctx, sg, i| {
        if (slot_verify_idx[i] != null) continue;
        if (sg.request.state != null) {
            const lent = dsv41_model.lend(m, sg.request);
            defer lent.end();
            dsv41_model.resetState(m);
        }
        ctx.cache.step = 0;
    }
}

fn unwindGroupForwardOnError(
    xfm: *Trunk,
    m: *dsv41_model.Model,
    ctxs: []const *ForwardCtx,
    segs: []const dsv41_model.Seg,
    slot_verify_idx: []const ?usize,
    opened_ctxs: []const *ForwardCtx,
    forwarded: bool,
) void {
    for (opened_ctxs) |ctx| {
        const req = dsv41_state.requestOf(ctx);
        const had_verify = if (req) |r| (if (r.state) |st| st.verify != null else false) else false;
        dsv41_serving.dsv41DropGroupVerify(xfm, ctx);
        if (forwarded) {
            if (req) |r| {
                if (r.state) |st| {
                    // If `finishVerifyJoined` already committed and dropped `st.verify` before a late failure (e.g.
                    // `narrow.finish()`), `dsv41DropGroupVerify` could not roll back: reset any unrolled/desynced slot.
                    if (!had_verify or st.n != ctx.cache.step) {
                        const lent = dsv41_model.lend(m, r);
                        defer lent.end();
                        dsv41_model.resetState(m);
                        ctx.cache.step = 0;
                    }
                } else {
                    ctx.cache.step = 0;
                }
            }
        }
    }
    if (forwarded) {
        if (opened_ctxs.len == 0) {
            resetAllSlotsOnError(m, ctxs, segs);
        } else {
            resetPlainSlotsOnError(m, ctxs, segs, slot_verify_idx);
        }
    }
}

/// Grouped DSpark speculative tick across `batch`: drafts all eligible slots in ONE batched stage+LM-head pass,
/// allocates verify rows across slots by calibrated confidence marginal gain (`allocateGroupWidths`), verifies
/// all slots (drafting + pruned/plain slots) in ONE joined trunk forward, evaluates ALL verifying verdicts in ONE GPU
/// wait, cuts back & commits kept main rows in ONE joined `finishVerifyJoined`, and publishes each speculating slot's
/// accepted block. Plain and pruned 1-row slots stay in `batch.*` with their `[1, 1, vocab]` logits returned for sampling.
fn groupForward(
    sch: *Scheduler,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: *[]*Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
) ![]mlx.mlx_array {
    const dspark = @import("dsv41_dspark.zig");
    const sampler = @import("../sampler.zig");
    const io_util = @import("../io_util.zig");
    const m = xfm.arch_state.dsv41.model orelse return error.Dsv41NoModel;
    const n = ctxs.len;
    const cap = m.servedJoinedRows();
    const epoch_moved = anyEpochMoved(batch.*);

    // When a new set of requests enters concurrency `n`, clear any stale `.plain` cooldown inherited from an earlier
    // low-acceptance batch while keeping the calibrated `serial_ms` baseline.
    const sig = batchSignature(ctxs);
    if (sig != group_gate_sig[n]) {
        group_gate_sig[n] = sig;
        if (group_gates[n].mode == .plain) {
            group_gates[n].mode = .rounds;
            group_gates[n].window = 0;
            group_gates[n].ms = 0;
            group_gates[n].tokens = 0;
            group_gates[n].strike = false;
            group_gates[n].trial = false;
            group_gates[n].plain_tokens = 0;
        }
    }

    var any_forced = false;
    var wants_draft: [max_rows]bool = @splat(false);
    var n_drafting: usize = 0;
    for (batch.*, 0..) |slot, i| {
        const gen = if (slot.legacy_gen) |*g| g else continue;
        if (!slotWantsGroupDraft(gen)) continue;
        const diag = gen.drafter_diag;
        const forced = gen.drafter_policy.range.min_rows > 1 or diag == .rows or diag == .sweep;
        wants_draft[i] = true;
        n_drafting += 1;
        if (forced) any_forced = true;
    }
    if (n_drafting == 0 or n >= cap) {
        return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, epoch_moved, if (n_drafting > 0) .cap else .ineligible);
    }
    if (!@import("builtin").is_test and !any_forced and group_gates[n].next() == .plain) {
        return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, true, epoch_moved, .gate);
    }

    var draft_slot_idx: [max_rows]usize = undefined;
    var draft_reqs: [max_rows]*dsv41_model.Request = undefined;
    var draft_t1s: [max_rows]u32 = undefined;
    var draft_widths: [max_rows]u32 = undefined;
    var slot_min_d: [max_rows]usize = undefined;
    var slot_max_d: [max_rows]usize = undefined;
    var slot_priors: [max_rows]f32 = undefined;
    var draft_blocks: [max_rows]dsv41_model.Draft = undefined;
    var drafted_made: usize = 0;
    defer for (draft_blocks[0..drafted_made]) |*b| b.deinit();

    var di: usize = 0;
    for (batch.*, ctxs, 0..) |slot, ctx, i| {
        if (!wants_draft[i]) continue;
        const gen = &slot.legacy_gen.?;
        const req = dsv41_state.requestOf(ctx) orelse return error.Dsv41NoRequest;
        const rem = gen.max_tokens -| gen.completion_tokens;
        var max_d = @min(m.cfg.dspark.block, @min(cap - n, rem -| 1));
        var min_d: usize = 1;
        switch (gen.drafter_diag) {
            .rows => |r| {
                max_d = @min(max_d, r -| 1);
                min_d = @min(max_d, @max(@as(usize, 1), r -| 1));
            },
            .off, .log => {
                max_d = @min(max_d, gen.drafter_policy.range.max_rows -| 1);
                if (gen.drafter_policy.draftLimit()) |lim| max_d = @min(max_d, lim);
                min_d = @min(max_d, @max(@as(usize, 1), gen.drafter_policy.range.min_rows -| 1));
            },
            .sweep => {},
        }
        if (max_d == 0) {
            wants_draft[i] = false;
            continue;
        }
        draft_slot_idx[di] = i;
        draft_reqs[di] = req;
        draft_t1s[di] = gen.next_token_id;
        slot_min_d[di] = min_d;
        slot_max_d[di] = max_d;
        slot_priors[di] = gen.drafter_policy.group_accept_prior;
        di += 1;
    }
    n_drafting = di;
    if (n_drafting == 0) return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, epoch_moved, .ineligible);
    allocateDraftWidths(
        n_drafting,
        cap,
        slot_min_d[0..n_drafting],
        slot_max_d[0..n_drafting],
        slot_priors[0..n_drafting],
        group_draft_rr,
        draft_widths[0..n_drafting],
    );
    group_draft_rr +%= 1;

    // A load whose plans hold the tick runs its draft, its verify rows, each verdict and its finish as narrow
    // executions on the arena. Any other planned load takes the wide region for the tick, entered only once grouped
    // DSpark runs: `PoolGate.refuse` stays in force over `plainBatchedForward`.
    const planned = dsv41_plan.groupPlanned(m);
    const wide_opt: ?@import("../tensor/core.zig").Wide = if (m.plans != null and !planned) @import("../tensor/core.zig").widePhase() else null;
    defer if (wide_opt) |w| w.end();
    if (m.plans) |p| if (!planned) {
        if (@import("builtin").is_test) dsv41_plan.group_wide_ticks_for_test += 1;
        try p.releaseAliasLease();
    };

    var draft_timer = io_util.Stopwatch.init(sch.io);
    try dsv41_serving.dsv41DraftBatch(xfm, draft_reqs[0..n_drafting], draft_t1s[0..n_drafting], draft_widths[0..n_drafting], draft_blocks[0..n_drafting], planned);
    drafted_made = n_drafting;
    const draft_ns = draft_timer.read();
    const draft_ms: f64 = @as(f64, @floatFromInt(draft_ns)) / 1e6;

    // Allocate verify rows across all slots by calibrated confidence marginal gain (exact greedy knapsack).
    var slot_draft_idx: [max_rows]?usize = @splat(null);
    for (0..n_drafting) |d| slot_draft_idx[draft_slot_idx[d]] = d;
    var min_rows_slot: [max_rows]usize = @splat(1);
    var max_rows_slot: [max_rows]usize = @splat(1);
    var prob_buf: [max_rows][16]f32 = undefined;
    var prob_slices: [max_rows][]const f32 = @splat(&.{});
    var chosen_rows: [max_rows]usize = @splat(1);
    const fair_budget = groupBudget(m.cfg.dspark.block, cap, n, n_drafting);
    for (batch.*, 0..) |slot, i| {
        const d = slot_draft_idx[i] orelse continue;
        const gen = &slot.legacy_gen.?;
        const full_len = 1 + draft_widths[d];
        const cut = dspark.roundRows(gen, draft_blocks[d].ids[0..full_len], full_len);
        max_rows_slot[i] = cut;
        min_rows_slot[i] = switch (gen.drafter_diag) {
            .rows => |r| @min(cut, @max(@as(usize, 1), @min(r, fair_budget))),
            .sweep => @min(cut, fair_budget),
            .off, .log => @min(cut, @max(@as(usize, 1), @min(gen.drafter_policy.range.min_rows, fair_budget))),
        };
        const n_conf = @min(cut -| 1, draft_blocks[d].conf.len);
        for (0..n_conf) |j| {
            prob_buf[i][j] = gen.drafter_policy.calib.probability(unitProbF32(sigmoidF32(draft_blocks[d].conf[j])));
        }
        prob_slices[i] = prob_buf[i][0..n_conf];
    }
    // Price marginal verify rows against true plain tick latency (`plainAt(n)`, excluding sunk `draft_ms`) so we only
    // spend extra verify rows whose marginal tokens/ms beat plain joined decode.
    var alloc_census: AllocCensus = .{};
    allocateGroupWidthsWithCensus(
        n,
        cap,
        group_cost.plainAt(n),
        group_cost.row_ms,
        min_rows_slot[0..n],
        max_rows_slot[0..n],
        prob_slices[0..n],
        chosen_rows[0..n],
        &alloc_census,
    );

    var segs: [max_rows]dsv41_model.Seg = undefined;
    var plain_ids: [max_rows][1]u32 = undefined;
    var verify_slot_idx: [max_rows]usize = undefined;
    var verify_draft_idx: [max_rows]usize = undefined;
    var verify_reqs: [max_rows]*dsv41_model.Request = undefined;
    var slot_verify_idx: [max_rows]?usize = @splat(null);
    var n_verifying: usize = 0;
    var total_verify_rows: usize = 0;

    var opened_ctxs: [max_rows]*ForwardCtx = undefined;
    var opened: usize = 0;
    var forwarded = false;
    errdefer unwindGroupForwardOnError(xfm, m, ctxs, segs[0..n], slot_verify_idx[0..n], opened_ctxs[0..opened], forwarded);
    for (ctxs, 0..) |ctx, i| {
        const req = dsv41_state.requestOf(ctx) orelse return error.Dsv41NoRequest;
        if (slot_draft_idx[i]) |d| if (chosen_rows[i] >= 2) {
            const cut = chosen_rows[i];
            try dsv41_serving.dsv41BeginGroupVerify(xfm, ctx, cut);
            opened_ctxs[opened] = ctx;
            opened += 1;
            segs[i] = .{ .request = req, .ids = draft_blocks[d].ids[0..cut] };
            slot_verify_idx[i] = n_verifying;
            verify_slot_idx[n_verifying] = i;
            verify_draft_idx[n_verifying] = d;
            verify_reqs[n_verifying] = req;
            n_verifying += 1;
            total_verify_rows += cut;
            continue;
        };
        plain_ids[i] = .{next_tokens[i]};
        segs[i] = .{ .request = req, .ids = &plain_ids[i] };
        total_verify_rows += 1;
    }

    if (!group_dspark_logged and n_verifying > 0) {
        group_dspark_logged = true;
        log.info("[dsv41-dspark] grouped DSpark engaged: {d} slots ({d} verifying, {d} total rows)\n", .{ n, n_verifying, total_verify_rows });
    }

    var verify_timer = io_util.Stopwatch.init(sch.io);
    var views: [max_rows]mlx.mlx_array = @splat(mlx.mlx_array_new());
    defer for (views[0..n]) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    // On the plans each request's rows land in its own logits block (`[1, rows, vocab]`); in the wide region they
    // are views of the one joined array.
    if (planned and m.logits_fixed[0] != null) for (segs[0..n]) |sg| try m.makeRequestLogits(sg.request);
    forwarded = true;
    const joined = blk: {
        const push_nax = if (batchAllowsLmHeadNax(m, batch.*, total_verify_rows)) m.pushRowsLmHeadNax(true) else null;
        defer if (push_nax) |p| p.end();
        if (planned) {
            try dsv41_serving.forwardRowsViews(xfm, segs[0..n], true, views[0..n]);
            break :blk mlx.mlx_array_new();
        }
        break :blk try dsv41_serving.forwardRowsDeferred(xfm, segs[0..n]);
    };
    defer _ = mlx.mlx_array_free(joined);

    const vs = dsv41_serving.verdictStream(xfm, xfm.s);
    const vocab: c_int = if (planned) 0 else mlx.getShape(joined)[1];
    var row_off: usize = 0;
    if (!planned) for (segs[0..n], 0..) |sg, i| {
        const rows_i = sg.ids.len;
        const start = [2]c_int{ @intCast(row_off), 0 };
        const stop = [2]c_int{ @intCast(row_off + rows_i), vocab };
        const step = [2]c_int{ 1, 1 };
        var slice2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slice2);
        try mlx.check(mlx.mlx_slice(&slice2, joined, &start, 2, &stop, 2, &step, 2, vs));
        const shape3 = [3]c_int{ 1, @intCast(rows_i), vocab };
        try mlx.check(mlx.mlx_reshape(&views[i], slice2, &shape3, 3, vs));
        row_off += rows_i;
    };

    // If confidence pruning kept every slot at 1 row, evaluate once (for gate accounting) and return plain views.
    if (n_verifying == 0) {
        try mlx.check(mlx.mlx_array_eval(if (planned) views[0] else joined));
        const verify_ns = verify_timer.read();
        if (comptime !@import("builtin").is_test) {
            const verify_ms: f64 = @as(f64, @floatFromInt(verify_ns)) / 1e6;
            observeGroupPlain(&group_cost, &group_gates[n], n, verify_ms, if (!any_forced) draft_ms else null, epoch_moved or anyEpochMoved(batch.*));
        }
        const out = try allocator.alloc(mlx.mlx_array, n);
        for (batch.*, ctxs, segs[0..n], 0..) |slot, ctx, sg, i| {
            ctx.cache.step = sg.request.state.?.n;
            out[i] = views[i];
            views[i] = mlx.mlx_array_new();
            if (slot.legacy_gen) |*gen| if (gen.drafter_on) {
                if (slot_draft_idx[i] != null and prob_slices[i].len > 0) {
                    gen.drafter_policy.observeGroupPrior(prob_slices[i][0], 1.0);
                }
                gen.drafter_stats.group_refused_drafts += alloc_census.refused_drafts[i];
                gen.drafter_stats.group_refused_exp_tok += alloc_census.refused_exp_tok[i];
                recordGroupPlainSlot(gen, draft_ns + verify_ns, classifyGroupPlain(slot_draft_idx[i], max_rows_slot[i], alloc_census.cap_blocked_first_draft[i]));
            };
        }
        return out;
    }

    var verdicts: [max_rows]dspark.Verdict = undefined;
    var accepteds: [max_rows]usize = undefined;
    try evalGroupVerdicts(
        xfm,
        batch.*,
        views[0..n],
        segs[0..n],
        verify_slot_idx[0..n_verifying],
        planned,
        verdicts[0..n_verifying],
        accepteds[0..n_verifying],
    );
    const verify_eval_ns = verify_timer.read();

    // Allocate the exact output slice before committing verify state so OOM rolls back cleanly while snapshots are open.
    const plain_n = n - n_verifying;
    const out = try allocator.alloc(mlx.mlx_array, plain_n);
    errdefer allocator.free(out);

    // Cut back all verifying requests and commit kept main rows in ONE joined `ds.main_proj` pass.
    try dsv41_serving.dsv41FinishGroupVerify(xfm, verify_reqs[0..n_verifying], accepteds[0..n_verifying], planned);
    if (@import("builtin").is_test and planned) dsv41_plan.group_plan_ticks_for_test += 1;
    opened = 0;
    const finish_total_ns = verify_timer.read();
    if (comptime !@import("builtin").is_test) {
        const verify_only_ms: f64 = @as(f64, @floatFromInt(verify_eval_ns)) / 1e6;
        const finish_overhead_ms: f64 = @max(0.0, @as(f64, @floatFromInt(finish_total_ns -| verify_eval_ns)) / 1e6);
        var total_tokens: u32 = @intCast(plain_n);
        for (accepteds[0..n_verifying]) |acc| total_tokens += @intCast(1 + acc);
        observeGroupVerify(&group_cost, &group_gates[n], n, total_verify_rows, draft_ms, verify_only_ms, finish_overhead_ms, total_tokens, any_forced, epoch_moved or anyEpochMoved(batch.*));
    }

    // Complete all fallible verdict commits before any irreversible publish or `batch.*` compaction.
    var results: [max_rows]Generator.DrafterStepResult = undefined;
    var committed: usize = 0;
    errdefer for (results[0..committed]) |r| allocator.free(r.tokens);
    for (0..n_verifying) |vi| {
        const si = verify_slot_idx[vi];
        const slot = batch.*[si];
        const gen = &slot.legacy_gen.?;
        const d = verify_draft_idx[vi];
        const cut = segs[si].ids.len;
        const conf_slice = draft_blocks[d].conf[0..@min(cut -| 1, draft_blocks[d].conf.len)];
        results[vi] = try dspark.commitVerdict(gen, allocator, segs[si].ids, conf_slice, verdicts[vi], draft_ns, finish_total_ns);
        committed = vi + 1;
    }

    var kept: usize = 0;
    for (batch.*, ctxs, 0..) |slot, ctx, i| {
        const req = segs[i].request;
        ctx.cache.step = req.state.?.n;
        if (slot.legacy_gen) |*gen| if (gen.drafter_on) {
            gen.drafter_stats.group_refused_drafts += alloc_census.refused_drafts[i];
            gen.drafter_stats.group_refused_exp_tok += alloc_census.refused_exp_tok[i];
        };
        if (slot_verify_idx[i]) |vi| {
            const gen = &slot.legacy_gen.?;
            if (!sampler.isGreedyTemperature(gen.sampling.temperature)) gen.sampling.draw +%= verdicts[vi].accepted + 1;
            slot.moe_seq_offset = req.state.?.n;
            defer allocator.free(results[vi].tokens);
            @import("../scheduler.zig").publishSpeculativeBlock(sch, slot, gen, results[vi].tokens);
            afterSpecBlock(slot, gen, results[vi].tokens);
            const verified_drafts = segs[i].ids.len -| 1;
            if (verified_drafts > 0) {
                const trials = @min(verdicts[vi].accepted + 1, verified_drafts);
                gen.drafter_policy.observeGroupPrior(@floatFromInt(verdicts[vi].accepted), @floatFromInt(trials));
            }
        } else {
            if (slot.legacy_gen) |*gen| if (gen.drafter_on) {
                if (slot_draft_idx[i] != null and prob_slices[i].len > 0) {
                    gen.drafter_policy.observeGroupPrior(prob_slices[i][0], 1.0);
                }
                recordGroupPlainSlot(gen, draft_ns + finish_total_ns, classifyGroupPlain(slot_draft_idx[i], max_rows_slot[i], alloc_census.cap_blocked_first_draft[i]));
            };
            out[kept] = views[i];
            views[i] = mlx.mlx_array_new();
            batch.*[kept] = slot;
            kept += 1;
        }
    }
    batch.* = batch.*[0..kept];
    return out;
}

fn allSlotsUnseededNonGreedy(batch: []const *Slot) bool {
    const sampler = @import("../sampler.zig");
    if (batch.len == 0) return false;
    for (batch) |slot| {
        const sp = if (slot.legacy_gen) |*gen| gen.sampling else slot.sampling;
        if (sampler.isGreedyTemperature(sp.temperature) or sp.seed != null) return false;
        if (sp.top_k == 1 or sp.top_p <= 0.0 or sp.min_p >= 1.0) return false;
    }
    return true;
}

fn batchAllowsLmHeadNax(m: *const dsv41_model.Model, batch: []const *Slot, total_rows: usize) bool {
    const exl3 = @import("sushi_exl3");
    if (!m.dspark_exact or !exl3.kernels.gemmNaxOn()) return false;
    if (total_rows <= @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX))) return false;
    return allSlotsUnseededNonGreedy(batch);
}

/// Encodes all verifying slots' verdicts lazily inside at most ONE `cooler.beginSample` scope, waits ONCE via
/// `mlx_eval`, reads all verdicts, frees every `LazyVerdict` (releasing narrow-arena allocations) before `run.end()`,
/// and aborts `run` cleanly after `LazyVerdict` teardown on any error.
pub fn evalGroupVerdicts(
    xfm: *Trunk,
    batch: []const *Slot,
    views: []const mlx.mlx_array,
    segs: []const dsv41_model.Seg,
    verify_slot_idx: []const usize,
    planned: bool,
    verdicts_out: []@import("dsv41_dspark.zig").Verdict,
    accepteds_out: []usize,
) !void {
    const dspark = @import("dsv41_dspark.zig");
    const sampler = @import("../sampler.zig");
    const cooler = @import("../arch/cooler.zig");
    const n_verifying = verify_slot_idx.len;
    if (n_verifying == 0) return;
    if (n_verifying > max_rows or verdicts_out.len < n_verifying or accepteds_out.len < n_verifying) return error.Dsv41RowsWidth;

    const run: cooler.Sample = if (planned) blk: {
        var verifying_rows: usize = 0;
        var any_sampled = false;
        var any_suppress = false;
        for (verify_slot_idx) |si| {
            const gen = &batch[si].legacy_gen.?;
            verifying_rows += segs[si].ids.len;
            if (!sampler.isGreedyTemperature(gen.sampling.temperature)) any_sampled = true;
            if (gen.sampling.suppress_mask != null) any_suppress = true;
        }
        break :blk try cooler.beginSample(xfm, .{
            .entry = .verdict,
            .rows = @intCast(verifying_rows),
            .suppress = any_suppress,
            .greedy = !any_sampled,
        });
    } else .{ .xfm = xfm, .on = false };
    var run_done = !run.on;
    errdefer if (!run_done) run.fail();
    {
        var lvs: [max_rows]dspark.LazyVerdict = @splat(.{});
        var lv_made: usize = 0;
        defer for (lvs[0..lv_made]) |*lv| lv.deinit();
        var lazy_arrs: [max_rows]mlx.mlx_array = undefined;
        for (verify_slot_idx, 0..) |si, vi| {
            const gen = &batch[si].legacy_gen.?;
            lvs[vi] = try dspark.verdictBegin(dspark.verdictInFor(gen, views[si], segs[si].ids, null));
            lv_made = vi + 1;
            lazy_arrs[vi] = lvs[vi].lazy();
        }
        const eval_vec = mlx.mlx_vector_array_new_data(&lazy_arrs, n_verifying);
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        try mlx.check(mlx.mlx_eval(eval_vec));
        for (verify_slot_idx, 0..) |si, vi| {
            verdicts_out[vi] = try lvs[vi].read(segs[si].ids[1..]);
            accepteds_out[vi] = verdicts_out[vi].accepted;
        }
    }
    if (!run_done) {
        run_done = true;
        try run.end();
    }
}

fn classifyGroupPlain(draft_idx: ?usize, slot_max_rows: usize, cap_blocked: bool) PlainReason {
    if (draft_idx == null or slot_max_rows <= 1) return .ineligible;
    return if (cap_blocked) .cap else .gain;
}

fn slotWantsGroupDraft(gen: *const Generator) bool {
    const dspark = @import("dsv41_dspark.zig");
    if (!dspark.groupEligible(gen)) return false;
    const rem = gen.max_tokens -| gen.completion_tokens;
    if (rem <= 1) return false;
    return switch (gen.drafter_diag) {
        .rows => |r| r > 1,
        .sweep => true,
        .off, .log => gen.drafter_policy.range.max_rows > 1 and (gen.drafter_policy.draftLimit() orelse 1) > 0,
    };
}

fn recordGroupPlainSlot(gen: *Generator, plain_ns: u64, reason: PlainReason) void {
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

fn recordGroupPlainBatch(batch: []const *Slot, plain_ns: u64, reason: PlainReason) void {
    for (batch) |slot| {
        const gen = if (slot.legacy_gen) |*g| g else continue;
        if (!gen.drafter_on) continue;
        const slot_reason: PlainReason = if (!slotWantsGroupDraft(gen)) .ineligible else reason;
        recordGroupPlainSlot(gen, plain_ns, slot_reason);
    }
}

fn estimatedPlainNs(n: usize) u64 {
    const ms = group_cost.plainAt(n);
    return if (std.math.isFinite(ms) and ms > 0) @intFromFloat(ms * 1e6) else 0;
}

fn plainBatchedForward(
    sch: *Scheduler,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: []const *Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    observe_gate: bool,
    epoch_moved: bool,
    reason: PlainReason,
) ![]mlx.mlx_array {
    const io_util = @import("../io_util.zig");
    var segs: [max_rows]dsv41_model.Seg = undefined;
    var ids: [max_rows][1]u32 = undefined;
    if (ctxs.len == 0 or ctxs.len > max_rows) return error.Dsv41RowsWidth;
    for (ctxs, next_tokens, 0..) |ctx, t, i| {
        ids[i] = .{t};
        segs[i] = .{ .request = dsv41_state.requestOf(ctx) orelse return error.Dsv41NoRequest, .ids = &ids[i] };
    }
    if (!rows_logged) {
        rows_logged = true;
        log.info("[dsv41-rows] joined decode tick engaged: {d} rows\n", .{ctxs.len});
    }
    const observe = observe_gate and !epoch_moved;
    var timer = if (observe) io_util.Stopwatch.init(sch.io) else undefined;
    const m = xfm.arch_state.dsv41.model orelse return error.Dsv41NoModel;
    if (m.plans != null) {
        if (m.logits_fixed[0] != null) for (segs[0..ctxs.len]) |sg| try m.makeRequestLogits(sg.request);
        var forwarded = false;
        errdefer if (forwarded) resetAllSlotsOnError(m, ctxs, segs[0..ctxs.len]);
        var raw_views: [max_rows]mlx.mlx_array = @splat(.{ .ctx = null });
        var views_made: usize = 0;
        errdefer for (raw_views[0..ctxs.len]) |v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v);
        };
        forwarded = true;
        {
            const push_nax = if (batchAllowsLmHeadNax(m, batch, ctxs.len)) m.pushRowsLmHeadNax(true) else null;
            defer if (push_nax) |p| p.end();
            try dsv41_serving.forwardRowsViews(xfm, segs[0..ctxs.len], true, raw_views[0..ctxs.len]);
        }
        var plain_ns: u64 = 0;
        if (observe) {
            try mlx.check(mlx.mlx_array_eval(raw_views[0]));
            plain_ns = timer.read();
            if (comptime !@import("builtin").is_test) {
                const ms: f64 = @as(f64, @floatFromInt(plain_ns)) / 1e6;
                observeGroupPlain(&group_cost, &group_gates[ctxs.len], ctxs.len, ms, null, epoch_moved or anyEpochMoved(batch));
            }
        } else {
            plain_ns = estimatedPlainNs(ctxs.len);
        }
        const out = try allocator.alloc(mlx.mlx_array, ctxs.len);
        errdefer {
            for (out[0..views_made]) |o| _ = mlx.mlx_array_free(o);
            allocator.free(out);
        }
        for (ctxs, segs[0..ctxs.len], raw_views[0..ctxs.len], 0..) |ctx, sg, v, i| {
            ctx.cache.step = sg.request.state.?.n;
            out[i] = v;
            raw_views[i] = .{ .ctx = null };
            views_made = i + 1;
        }
        if (m.dspark != null and reason != .none) recordGroupPlainBatch(batch, plain_ns, reason);
        return out;
    }
    var forwarded = false;
    errdefer if (forwarded) resetAllSlotsOnError(m, ctxs, segs[0..ctxs.len]);
    forwarded = true;
    const joined = blk: {
        const push_nax = if (batchAllowsLmHeadNax(m, batch, ctxs.len)) m.pushRowsLmHeadNax(true) else null;
        defer if (push_nax) |p| p.end();
        break :blk try dsv41_serving.forwardRowsDeferred(xfm, segs[0..ctxs.len]);
    };
    defer _ = mlx.mlx_array_free(joined);
    var plain_ns: u64 = 0;
    if (observe) {
        try mlx.check(mlx.mlx_array_eval(joined));
        plain_ns = timer.read();
        if (comptime !@import("builtin").is_test) {
            const ms: f64 = @as(f64, @floatFromInt(plain_ns)) / 1e6;
            observeGroupPlain(&group_cost, &group_gates[ctxs.len], ctxs.len, ms, null, epoch_moved or anyEpochMoved(batch));
        }
    } else {
        plain_ns = estimatedPlainNs(ctxs.len);
    }
    const out = try rowsOf(allocator, joined, ctxs.len, dsv41_serving.verdictStream(xfm, xfm.s));
    for (ctxs, segs[0..ctxs.len]) |ctx, sg| ctx.cache.step = sg.request.state.?.n;
    if (m.dspark != null and reason != .none) recordGroupPlainBatch(batch, plain_ns, reason);
    return out;
}

/// One decode forward over the group's requests: runs grouped DSpark (`groupForward`) whenever any slot in the batch
/// is DSpark-eligible and fits in the joined row budget, else plain joined rows (`plainBatchedForward`).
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
    if (ctxs.len == 0 or ctxs.len > max_rows) return error.Dsv41RowsWidth;
    const m = xfm.arch_state.dsv41.model orelse return error.Dsv41NoModel;
    syncModelState(m, xfm.config.expert_resident);
    if (m.dspark != null and ctxs.len < m.servedJoinedRows()) {
        const dspark = @import("dsv41_dspark.zig");
        for (batch.*) |slot| {
            if (slot.legacy_gen) |*g| if (dspark.groupEligible(g)) {
                return groupForward(sch, allocator, xfm, batch, next_tokens, ctxs);
            };
        }
    }
    const fallback_reason: PlainReason = if (m.dspark == null)
        .none
    else if (ctxs.len >= m.servedJoinedRows())
        .cap
    else
        .ineligible;
    return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, anyEpochMoved(batch.*), fallback_reason);
}

const max_rows = 16;
var last_model_ptr: usize = 0;
var rows_logged = false;
var group_dspark_logged = false;
var group_gates: [max_rows + 1]@import("../spec_cost_gate.zig").Gate = initGroupGates();
var group_gate_sig: [max_rows + 1]u64 = @splat(0);
var group_cost: GroupCost = .{};
var group_draft_rr: usize = 0;

fn initGroupGates() [max_rows + 1]@import("../spec_cost_gate.zig").Gate {
    var gates: [max_rows + 1]@import("../spec_cost_gate.zig").Gate = @splat(.{});
    for (&gates, 0..) |*g, n| {
        g.reprobe_scale = @max(@as(u32, 1), @as(u32, @intCast(n)));
    }
    return gates;
}

fn anyEpochMoved(batch: []const *Slot) bool {
    for (batch) |slot| {
        if (slot.legacy_gen) |*g| if (g.epoch_moved) return true;
    }
    return false;
}

fn observeGroupVerify(
    cost: *GroupCost,
    gate: *@import("../spec_cost_gate.zig").Gate,
    n: usize,
    total_rows: usize,
    draft_ms: f64,
    verify_only_ms: f64,
    finish_overhead_ms: f64,
    total_tokens: u32,
    any_forced: bool,
    epoch_moved: bool,
) void {
    if (epoch_moved) return;
    cost.observeVerify(n, total_rows, verify_only_ms, finish_overhead_ms, draft_ms);
    if (!any_forced) {
        gate.observeRound(draft_ms + verify_only_ms + finish_overhead_ms, total_tokens);
    }
}

fn observeGroupPlain(
    cost: *GroupCost,
    gate: *@import("../spec_cost_gate.zig").Gate,
    n: usize,
    ms: f64,
    round_draft_ms: ?f64,
    epoch_moved: bool,
) void {
    if (epoch_moved) return;
    cost.observePlain(n, ms);
    if (round_draft_ms) |draft_ms| {
        gate.observeRound(draft_ms + ms, @intCast(n));
    } else {
        gate.observePlain(ms / @as(f64, @floatFromInt(n)));
    }
}

fn syncModelState(m: *const dsv41_model.Model, resident: bool) void {
    const ptr = @intFromPtr(m);
    if (ptr == last_model_ptr) return;
    last_model_ptr = ptr;
    rows_logged = false;
    group_dspark_logged = false;
    group_gates = initGroupGates();
    group_gate_sig = @splat(0);
    group_cost = GroupCost.forLoad(resident);
    group_draft_rr = 0;
}

/// Row `i` of `[n, vocab]` logits as the `[1, 1, vocab]` a one-row step returns, for each row.
fn rowsOf(allocator: std.mem.Allocator, joined: mlx.mlx_array, n: usize, s: mlx.mlx_stream) ![]mlx.mlx_array {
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

/// A slot's request holds the decode state while it runs; the model parks it between requests.
pub fn initRequest(allocator: std.mem.Allocator, config: *const ModelConfig) !?dsv41_model.Request {
    _ = config;
    return try dsv41_model.Request.init(allocator, 0);
}

pub fn modelStateBytes(slot: *const Slot) u64 {
    return thought_point.dsv41StateBytes(slot);
}

fn entryLedger(entry: *const model_registry.LoadedModel, xfm: *const Trunk) ?*const @import("../ledger.zig").Ledger {
    if (entry.config) |c| if (c.static_ledger) |l| return l;
    return xfm.config.static_ledger;
}

pub fn parkedStateBytes(entry: *model_registry.LoadedModel) u64 {
    const xfm = arch_handle.trunk(entry.handle orelse return 0);
    const m = xfm.arch_state.dsv41.model orelse return 0;
    if (!m.serves_rows) {
        if (entryLedger(entry, xfm)) |l| if (l.of(.state) > 0) return 0;
    }
    return thought_point.dsv41ModelStateBytes(entry);
}

/// Drops the parked state and unreleased live prefix points when admission reclaims them: a one-row load's one state,
/// a joined load's seats least recently used first until `ask.bytes` went (`dsv41_prefix.releaseSeats`).
pub fn releaseParked(entry: *model_registry.LoadedModel, ask: sched.ParkedAsk) void {
    const xfm = arch_handle.trunk(entry.handle orelse return);
    const m = xfm.arch_state.dsv41.model orelse return;
    if (m.serves_rows) {
        const hc = if (entry.prefix_cache) |*p| p else return;
        if (dsv41_prefix.releaseSeats(hc, m, ask.bytes, ask.prompt, ask.has_tools, ask.media_limits) > 0) {
            if (m.onEngine()) syncAndTrim();
        }
        return;
    }
    // Single-row load with an active request owning the sole state: never reset or release it as parked.
    if (entryLedger(entry, xfm)) |l| if (l.of(.state) > 0) return;
    if (entry.prefix_cache) |*hc| dsv41_prefix.releaseLive(hc, m, "admission");
    dsv41_model.resetState(m);
    if (m.onEngine()) syncAndTrim();
}

/// The next exclusive request is admitted as soon as the slot leaves `decoding` and takes the record over, so a
/// commit at the cleanup drain would publish onto its state.
pub fn commitsAtCull(slot: *const Slot) bool {
    const xfm = arch_handle.trunk(slot.model.handle orelse return false);
    return xfm.arch_state.dsv41.model != null;
}

pub const prepare_commit_label = "DeepSeek row marker";
pub const cancelled_entry_label = "a DeepSeek entry";

/// The cache holds a one-byte-a-token row marker for the model's rows when off Cooler (`!points_hold_state`).
pub fn prepareCommit(slot: *Slot) !void {
    const xfm = arch_handle.trunk(slot.model.handle orelse return);
    const dsv = xfm.arch_state.dsv41.model orelse return;
    if (dsv.onEngine()) return;
    try dsv41_prefix.markRows(&slot.cache, @import("dsv41_model.zig").stateStream(dsv));
}

pub fn publishLive(sch: *Scheduler, slot: *Slot, hc: *prefix_cache.HotPrefixCache, tokens: []const u32) void {
    thought_point.publishLive(sch, slot, hc, tokens);
}

/// A restore point is the whole state, so a cancelled prefill with none restores as a miss.
pub fn cancelledNeedsCheckpoints() bool {
    return true;
}

/// With joined rows the restore installs into the slot's own request, lent until `restoreEnd`: it first takes the seat
/// its prompt continues (`dsv41_prefix.seatRequest`), whose parked state the lookup then rolls back in place.
/// On Cooler, reserves the state to the request's end before lookup so a restore asks the pool for nothing.
pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const dsv = xfm.arch_state.dsv41.model orelse return null;
    if (dsv.serves_rows) {
        // Nothing is lent at a lookup, so `restoreEnd` ends this lend by clearing it.
        std.debug.assert(dsv.bound == null);
        if (slotRequest(slot)) |r| if (slot.model.prefix_cache) |*hc| {
            const rule: prefix_cache.MediaRule = .{ .vision_key = slot.vision_key, .media_start = slot.media_start, .chain = slot.media_chain };
            dsv41_prefix.seatRequest(hc, dsv, r, slot.full_prompt, slot.has_tools, rule.limits(), slot.request_id);
        };
        _ = dsv41_model.lendFor(dsv, slotRequest(slot));
    }
    if (dsv.onEngine()) {
        const had = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had);
        reserveSlot(dsv, slot, xfm) catch |e|
            log.warn("[dsv41-prefix] the request's state was not reserved before its lookup ({t}): its restore reserves it req={d}\n", .{ e, slot.request_id });
    }
    return .{ .rec = prefix_arch.recurrent("dsv41", dsv), .log_tag = "[dsv41-prefix]" };
}

fn slotEnd(slot: *const Slot, xfm: *const Trunk) usize {
    const past_end = @import("../bills.zig").speculativeRowsPastEnd(&xfm.config, .{ .mtp_on = slot.enable_mtp and slot.mtp != null });
    return @intCast(transformer.KVCache.requestEnd(slot.full_prompt.len, slot.max_tokens, slot.full_prompt.len +| slot.max_tokens, past_end));
}

/// The state the model runs reserved to `slot`'s request (`dsv41_prefix.reserveRequest`).
fn reserveSlot(dsv: *dsv41_model.Model, slot: *const Slot, xfm: *const Trunk) !void {
    const past_end = @import("../bills.zig").speculativeRowsPastEnd(&xfm.config, .{ .mtp_on = slot.enable_mtp and slot.mtp != null });
    try dsv41_prefix.reserveRequest(dsv, slot.full_prompt.len, slot.max_tokens, past_end);
}

/// What a load that joins rows parks beside its running requests: the other conversations' seats.
pub fn parkedBesideLive(entry: *model_registry.LoadedModel) u64 {
    const dsv = arch_handle.trunk(entry.handle orelse return 0).arch_state.dsv41.model orelse return 0;
    if (!dsv.serves_rows) return 0;
    return if (entry.prefix_cache) |*hc| dsv41_prefix.seatsBytes(hc, dsv) else 0;
}

fn syncAndTrim() void {
    mlx.engine.sync() catch {};
    mlx.engine.trim();
}

/// A joined request's end, before its state parks on its seat (`Request.reset`): empty, unpublished, errored, or
/// orphan states park nothing (freeing `r.state` and clearing `live`, including any orphan prefill points).
pub fn parkState(slot: *Slot) void {
    const r = slotRequest(slot) orelse return;
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    const seat = r.seat orelse {
        const m = r.model orelse return;
        if (!m.serves_rows) return;
        const on_engine = m.onEngine();
        const had_state = r.state != null;
        r.dropState();
        if (on_engine and (had_state or mlx.engine.poolFree() > 0)) syncAndTrim();
        return;
    };
    const hc = if (slot.model.prefix_cache) |*p| p else {
        const on_engine = if (r.model) |m| m.onEngine() else false;
        const had_state = r.state != null;
        r.dropState();
        if (on_engine and (had_state or mlx.engine.poolFree() > 0)) syncAndTrim();
        return;
    };
    const live = &hc.arch.dsv41.recs[seat];
    const reusable = blk: {
        if (slot.error_code != null) break :blk false;
        const st = &(r.state orelse break :blk false);
        if (st.n == 0 or !live.ready or live.state_id != st.id or live.tokens.len == 0) break :blk false;
        const bound = @min(live.tokens.len, st.n);
        for (live.points.items) |p| if (p.pos <= bound) break :blk true;
        break :blk false;
    };
    if (!reusable) {
        live.clear(hc.allocator);
        const on_engine = if (r.model) |m| m.onEngine() else false;
        const had_state = r.state != null;
        r.dropState();
        if (on_engine and (had_state or mlx.engine.poolFree() > 0)) syncAndTrim();
        return;
    }
    if (live.open) {
        live.dropPointsPast(hc.allocator, @min(live.tokens.len, r.state.?.n));
        live.open = false;
    }
}

/// The restore has reads left that call nothing of the model (`sched.restorePause`): the lend goes, the seat stays.
pub fn restorePause(slot: *Slot, xfm: *Trunk) void {
    const dsv = xfm.arch_state.dsv41.model orelse return;
    if (!dsv.serves_rows) return;
    std.debug.assert(dsv.bound == slotRequest(slot));
    dsv41_model.unbindRows(dsv, null);
}

pub fn restoreResume(slot: *Slot, xfm: *Trunk) void {
    const dsv = xfm.arch_state.dsv41.model orelse return;
    if (!dsv.serves_rows) return;
    std.debug.assert(dsv.bound == null);
    _ = dsv41_model.lendFor(dsv, slotRequest(slot));
}

/// The lookup runs off any forward, where nothing is lent: the lend `restoreTarget` opened is the only one to end.
/// On a cold miss (`slot.cache.step == 0`), any evicted seat state (or pre-lookup reserve) is reset and trimmed before
/// `syncParked` lets `.parked` drop it; on a hit (`slot.cache.step > 0`) on Cooler, shrinks or resizes the stores to the
/// incoming request's own bill, or drops an unshrinkable oversized state back to cold prefill.
pub fn restoreEnd(slot: *Slot, xfm: *Trunk) void {
    const dsv = xfm.arch_state.dsv41.model orelse return;
    if (dsv.serves_rows) std.debug.assert(dsv.bound == slotRequest(slot));
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    var dropped = false;
    if (slot.cache.step == 0) {
        if (slot.model.prefix_cache) |*hc| if (dsv41_prefix.liveFor(hc, dsv)) |live| live.clear(hc.allocator);
        dsv41_model.resetState(dsv);
        dropped = true;
    } else if (dsv.onEngine()) {
        // A seat's (or one-row model's) state that stood past this request's end was rolled back by the lookup:
        // cut its stores to this request's bill before `syncParked` lets go of them, or fall back to cold prefill.
        reserveSlot(dsv, slot, xfm) catch |e| {
            log.warn("[dsv41-prefix] the request's state keeps the reserve its seat parked ({t}): its first forward cuts it req={d}\n", .{ e, slot.request_id });
            const bill = if (slot.ledger) |lg| lg.state() else 0;
            const held = if (dsv41_model.currentState(dsv) catch null) |st|
                @import("dsv41_store.zig").heldBytes(st)
            else
                0;
            if ((bill > 0 and held > bill) or dsv41_model.storesExceed(dsv, slotEnd(slot, xfm))) {
                if (slot.model.prefix_cache) |*hc| if (dsv41_prefix.liveFor(hc, dsv)) |live| live.clear(hc.allocator);
                dsv41_model.resetState(dsv);
                slot.cache.step = 0;
                slot.moe_seq_offset = 0;
                dropped = true;
            }
        };
    }
    if (dsv.onEngine() and (dropped or mlx.engine.poolFree() > 0)) syncAndTrim();
    if (dsv.serves_rows) dsv41_model.unbindRows(dsv, null);
    @import("../static_bill.zig").syncParked(slot.model);
}

/// The slot's DeepSeek request; null when it holds none.
fn slotRequest(slot: *Slot) ?*dsv41_model.Request {
    return if (slot.request) |*r| r.as(.dsv41) else null;
}

/// With joined rows a hook reads the slot's own state, lent for its span (`dsv41_model.lendFor`).
fn lendSlot(slot: *Slot) ?dsv41_model.Lent {
    const xfm = arch_handle.trunk(slot.model.handle orelse return null);
    return dsv41_model.lendFor(xfm.arch_state.dsv41.model orelse return null, slotRequest(slot));
}

pub fn writeThrough(
    hc: *prefix_cache.HotPrefixCache,
    slot: *Slot,
    entry_id: *?u64,
    prompt: []const u32,
    media: prefix_cache.MediaStamp,
    cps: []transformer.SSMCheckpoint,
    prompt_end: bool,
    _: mlx.mlx_stream,
) bool {
    _ = entry_id;
    const dsv = arch_handle.trunk(slot.model.handle orelse return false).arch_state.dsv41.model orelse return false;
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    hc.commit_restored = slot.restored_disk;
    hc.commit_media_chain = slot.media_chain;
    dsv41_prefix.writeThroughDsv41(hc, dsv, &slot.cache, prompt, slot.has_tools, media, cps, if (prompt_end) .prompt_end else .chunk);
    return true;
}

pub fn armThoughtPoint(slot: *Slot, gen: *Generator, tier_takes_points: bool) void {
    thought_point.armDsv41ThoughtPoint(slot, gen, tier_takes_points);
}

pub fn afterSpecBlock(slot: *Slot, gen: *Generator, block: []const u32) void {
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    thought_point.writeDsv41ThoughtPoint(slot, gen, block);
}

pub fn endRequest(config: *const ModelConfig) void {
    if (!@import("../bills.zig").ledgerArch(config)) dsv41_borrow.endRequestMlx(config);
}

pub fn flushResident(entry: *model_registry.LoadedModel, why: []const u8) void {
    dsv41_prefix.flushResident(entry, why);
}

test "an arch whose request state lives in the model restores into it under its own log tag and needs checkpoints from a cancelled prefill" {
    var xfm = testTrunk("deepseek_v41");
    var lm: model_registry.LoadedModel = undefined;
    var slot = sched.testSlot(&xfm, &lm, .{ .model_type = "deepseek_v41" });
    // A model the hooks only name, and read only as a one-row load.
    const m = try std.testing.allocator.create(@import("dsv41_model.zig").Model);
    defer std.testing.allocator.destroy(m);
    m.serves_rows = false;
    xfm.arch_state.dsv41.model = m;
    const target = sched.restoreTarget(&slot, &xfm).?;
    try std.testing.expectEqualStrings("[dsv41-prefix]", target.log_tag);
    try std.testing.expect(!target.takes_dflash and !target.takes_mtp);
    try std.testing.expect(sched.cancelledNeedsCheckpoints(&slot));
    try std.testing.expect(sched.commitsAtCull(&slot));
    xfm.arch_state.dsv41.model = null;
    try std.testing.expect(sched.restoreTarget(&slot, &xfm) == null);
    try std.testing.expect(!sched.commitsAtCull(&slot));
}

test "a DeepSeek slot with no DSpark round ticks alone or joins as plain, and two drafting slots of the same model join for grouped DSpark" {
    const sched_policy = @import("../sched_policy.zig");
    var xfm = testTrunk("deepseek_v41");
    var lm: model_registry.LoadedModel = undefined;
    var other: model_registry.LoadedModel = undefined;
    var slots = [_]Slot{ sched.testSlot(&xfm, &lm, .{ .model_type = "deepseek_v41" }), sched.testSlot(&xfm, &lm, .{ .model_type = "deepseek_v41" }), sched.testSlot(&xfm, &lm, .{ .model_type = "deepseek_v41" }), sched.testSlot(&xfm, &other, .{ .model_type = "deepseek_v41" }) };
    // A slot with no generator drafting: no rows class.
    try std.testing.expectEqual(sched.TickClass.none, sched.tickClass(&slots[0]));
    try std.testing.expectEqual(sched_policy.TickBucket.serial, sched_policy.bucketOf(.spec_active, .none, .{}));
    try std.testing.expectEqual(sched_policy.TickBucket.batch, sched_policy.bucketOf(.ok, .none, .{}));
    // Two of the model's slots are company for grouped DSpark; a slot of another model never counts.
    try std.testing.expect(!sched.rowsInCompany(&slots[0], &.{&slots[0]}, &.{}));
    try std.testing.expect(!sched.rowsInCompany(&slots[0], &.{&slots[0]}, &.{&slots[3]}));
    try std.testing.expect(sched.rowsInCompany(&slots[0], &.{&slots[0]}, &.{&slots[1]}));
    try std.testing.expectEqual(@as(usize, 6), groupBudget(5, 16, 2, 2));
    try std.testing.expectEqual(@as(usize, 4), groupBudget(5, 16, 4, 4));
    try std.testing.expectEqual(@as(usize, 2), groupBudget(5, 16, 8, 8));
    try std.testing.expectEqual(@as(usize, 5), groupBudget(5, 16, 4, 3));
}

test "streamed DeepSeek coolerRows joins rows when the expert cache holds at least 2 * top_k slots per layer" {
    try std.testing.expectEqual(@as(usize, 1), dsv41_config.streamedRowsCap(384, 8, 0, 16));
    try std.testing.expectEqual(@as(usize, 1), dsv41_config.streamedRowsCap(384, 8, 15, 16));
    try std.testing.expectEqual(@as(usize, 2), dsv41_config.streamedRowsCap(384, 8, 16, 16));
    try std.testing.expectEqual(@as(usize, 8), dsv41_config.streamedRowsCap(384, 8, 64, 16));
    try std.testing.expectEqual(@as(usize, 16), dsv41_config.streamedRowsCap(384, 8, 128, 16));
    try std.testing.expectEqual(@as(usize, 16), dsv41_config.streamedRowsCap(384, 8, 262, 16));
    try std.testing.expectEqual(@as(usize, 2), dsv41_config.streamedRowsCap(8, 2, 4, 16));
    try std.testing.expectEqual(@as(usize, 3), dsv41_config.streamedRowsCap(8, 2, 6, 16));
    try std.testing.expectEqual(@as(usize, 1), dsv41_config.streamedRowsCap(8, 2, 3, 16));
    var cfg = ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .cooler = .{ .for_test = true }};
    cfg.dsv41 = try dsv41_config.releaseStqForTest();
    // Unset or tight streamed cache (< 2 * top_k; release top_k == 6) stays exclusive (1 row).
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&cfg).rows);
    cfg.expert_cache_slots = 11;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&cfg).rows);
    // >= 2 * top_k slots unlocks joined rows capped at min(joinedRowsMax, slots / top_k) on Cooler, still refused on MLX.
    cfg.expert_cache_slots = 48;
    try std.testing.expectEqual(@min(joinedRowsMax(), @as(usize, 8)), coolerRows(&cfg).rows);
    cfg.expert_cache_slots = 96;
    try std.testing.expectEqual(joinedRowsMax(), coolerRows(&cfg).rows);
    try std.testing.expect(batches(&cfg));
    cfg.cooler.for_test = false;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&cfg).rows);
}

test "allocateGroupWidths concentrates verify rows on high-confidence slots and prunes low-confidence slots to 1" {
    // N=8 mixed (4 code @ 0.92,0.88 + 4 prose @ 0.40,0.30), cap=16, base_ms=48, row_ms=3.8:
    // Code slots get 3 rows (2 drafts), prose slots prune to 1 row (0 wasted verify rows), total = 16!
    const code = [_]f32{ 0.92, 0.88 };
    const prose = [_]f32{ 0.40, 0.30 };
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(3);
    const probs = [_][]const f32{ &code, &code, &code, &code, &prose, &prose, &prose, &prose };
    var out: [8]usize = undefined;
    allocateGroupWidths(8, 16, 48.0, 3.8, &mins, &maxs, &probs, &out);
    try std.testing.expectEqual([8]usize{ 3, 3, 3, 3, 1, 1, 1, 1 }, out);

    // All low confidence at N=8 -> every slot prunes to 1 row.
    const low_probs: [8][]const f32 = @splat(&prose);
    allocateGroupWidths(8, 16, 48.0, 3.8, &mins, &maxs, &low_probs, &out);
    try std.testing.expectEqual([8]usize{ 1, 1, 1, 1, 1, 1, 1, 1 }, out);

    // N=2 (1 code + 1 prose), cap=16, base_ms=23, row_ms=3.8: code takes 5 rows, prose takes 2 rows.
    const c5 = [_]f32{ 0.95, 0.90, 0.85, 0.70, 0.45 };
    const p5 = [_]f32{ 0.65, 0.50, 0.35, 0.25, 0.20 };
    var out2: [2]usize = undefined;
    allocateGroupWidths(2, 16, 23.0, 3.8, &.{ 1, 1 }, &.{ 6, 6 }, &.{ &c5, &p5 }, &out2);
    try std.testing.expect(out2[0] >= 4 and out2[0] <= 5);
    try std.testing.expectEqual(@as(usize, 2), out2[1]);

    // Over-budget min_rows never exceeds cap and leaves every slot at least 1 row.
    const big_mins: [8]usize = @splat(4);
    const big_maxs: [8]usize = @splat(4);
    allocateGroupWidths(8, 16, 48.0, 3.8, &big_mins, &big_maxs, &low_probs, &out);
    var sum_out: usize = 0;
    for (out) |w| {
        try std.testing.expect(w >= 1);
        sum_out += w;
    }
    try std.testing.expect(sum_out <= 16);
}

test "allocateGroupWidths treats NaN probabilities as 0 and rejects non-finite row_ms" {
    const nan = std.math.nan(f32);
    const nan_p = [_]f32{ nan, nan };
    const code = [_]f32{ 0.92, 0.88 };
    var out: [2]usize = undefined;
    allocateGroupWidths(2, 16, 23.0, 3.8, &.{ 1, 1 }, &.{ 3, 3 }, &.{ &nan_p, &code }, &out);
    try std.testing.expectEqual([2]usize{ 1, 3 }, out);

    // Non-positive or NaN row_ms keeps min_rows without unbounded greedy expansion.
    allocateGroupWidths(2, 16, 23.0, std.math.nan(f64), &.{ 1, 1 }, &.{ 3, 3 }, &.{ &code, &code }, &out);
    try std.testing.expectEqual([2]usize{ 1, 1 }, out);

    // sigmoidF32 on NaN must not turn into 1.0 under unitProbF32.
    try std.testing.expectEqual(@as(f32, 0.0), unitProbF32(sigmoidF32(nan)));
}

test "dsv41 groupForward error unwind resets plain slots even when st.n still equals ctx.cache.step" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4 },
        .on_engine = false,
        .serves_rows = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();

    var req_plain: dsv41_model.Request = .{ .model = m };
    defer req_plain.deinit();
    req_plain.state = .{ .gpa = testing.allocator, .n = 5, .layers = try testing.allocator.alloc(@import("dsv41_store.zig").LState, 0) };
    var req_verify: dsv41_model.Request = .{ .model = m };
    defer req_verify.deinit();
    req_verify.state = .{ .gpa = testing.allocator, .n = 5, .layers = try testing.allocator.alloc(@import("dsv41_store.zig").LState, 0) };

    var kv0 = try @import("../kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    kv0.step = 5;
    var kv1 = try @import("../kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    kv1.step = 5;
    var off0: usize = 0;
    var off1: usize = 0;
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &off1, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    const id0 = [_]u32{1};
    const id1 = [_]u32{ 2, 3 };
    const segs = [_]dsv41_model.Seg{
        .{ .request = &req_plain, .ids = &id0 },
        .{ .request = &req_verify, .ids = &id1 },
    };
    const verify_map = [_]?usize{ null, 0 };

    // Simulate extendRows mutating layer state before advancePass updates st.n (so st.n == ctx.cache.step == 5).
    resetPlainSlotsOnError(m, &.{ &ctx0, &ctx1 }, &segs, &verify_map);
    try testing.expect(req_plain.state == null);
    try testing.expectEqual(@as(usize, 0), ctx0.cache.step);
    // Verifying slot is left for dsv41DropGroupVerify.
    try testing.expect(req_verify.state != null);
    try testing.expectEqual(@as(usize, 5), ctx1.cache.step);

    // resetAllSlotsOnError (used by plainBatchedForward and post-finish groupForward OOM) resets all slots.
    resetAllSlotsOnError(m, &.{ &ctx0, &ctx1 }, &segs);
    try testing.expect(req_verify.state == null);
    try testing.expectEqual(@as(usize, 0), ctx1.cache.step);
}

test "dsv41 groupForward error unwind resets verifying slots committed before a late finish failure" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4 },
        .on_engine = false,
        .serves_rows = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();

    var xfm = testTrunk("deepseek_v41");
    xfm.s = s;
    xfm.arch = .dsv41;
    xfm.arch_state.dsv41.model = m;
    defer xfm.arch_state.dsv41.model = null;

    var req_plain: dsv41_model.Request = .{ .model = m };
    defer req_plain.deinit();
    req_plain.state = .{ .gpa = testing.allocator, .n = 5, .layers = try testing.allocator.alloc(@import("dsv41_store.zig").LState, 0) };
    var req_verify: dsv41_model.Request = .{ .model = m };
    defer req_verify.deinit();
    req_verify.state = .{ .gpa = testing.allocator, .n = 5, .layers = try testing.allocator.alloc(@import("dsv41_store.zig").LState, 0) };

    var kv0 = try @import("../kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    kv0.step = 5;
    var kv1 = try @import("../kv_cache.zig").KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    kv1.step = 5;
    var off0: usize = 0;
    var off1: usize = 0;
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &off1, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    ctx0.arch_ctx.dsv41.request = &req_plain;
    ctx1.arch_ctx.dsv41.request = &req_verify;
    const id0 = [_]u32{1};
    const id1 = [_]u32{ 2, 3, 4 };
    const segs = [_]dsv41_model.Seg{
        .{ .request = &req_plain, .ids = &id0 },
        .{ .request = &req_verify, .ids = &id1 },
    };
    const verify_map = [_]?usize{ null, 0 };

    // Case 1: Error while snapshot is still open -> rolls verifying slot back to n0 == ctx.cache.step.
    try dsv41_model.beginVerifyReq(m, &req_verify, 3);
    req_verify.state.?.n = 8;
    unwindGroupForwardOnError(&xfm, m, &.{ &ctx0, &ctx1 }, &segs, &verify_map, &.{&ctx1}, true);
    try testing.expect(req_plain.state == null);
    try testing.expectEqual(@as(usize, 0), ctx0.cache.step);
    try testing.expect(req_verify.state != null);
    try testing.expect(req_verify.state.?.verify == null);
    try testing.expectEqual(@as(usize, 5), req_verify.state.?.n);
    try testing.expectEqual(@as(usize, 5), ctx1.cache.step);

    // Case 2: finishVerifyJoined already advanced st.n = 7 and dropped st.verify = null, then narrow.finish() failed
    // before `opened = 0`: verifying slot must be reset rather than left half-committed with st.n != ctx.cache.step.
    req_plain.state = .{ .gpa = testing.allocator, .n = 6, .layers = try testing.allocator.alloc(@import("dsv41_store.zig").LState, 0) };
    kv0.step = 5;
    req_verify.state.?.n = 7;
    kv1.step = 5;
    unwindGroupForwardOnError(&xfm, m, &.{ &ctx0, &ctx1 }, &segs, &verify_map, &.{&ctx1}, true);
    try testing.expect(req_plain.state == null);
    try testing.expectEqual(@as(usize, 0), ctx0.cache.step);
    try testing.expect(req_verify.state == null);
    try testing.expectEqual(@as(usize, 0), ctx1.cache.step);
}

test "dsv41 cleanupSlot parks exclusive request state before billing static ledger .parked" {
    const testing = std.testing;
    const ledger = @import("../ledger.zig");
    const store = @import("dsv41_store.zig");
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 1, .window = 4, .head_dim = 4 },
        .on_engine = false,
        .serves_rows = false,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();

    var l: ledger.Ledger = .{};
    l.setBudget(1 << 20);
    try l.reserve(.state, 4096, null);

    var cfg = model.ModelConfig{ .model_type = "deepseek_v41", .static_ledger = &l };
    var xfm = testTrunk("deepseek_v41");
    xfm.config = cfg;
    xfm.s = s;
    xfm.arch = .dsv41;
    xfm.arch_state.dsv41.model = m;
    defer xfm.arch_state.dsv41.model = null;

    var lm: model_registry.LoadedModel = undefined;
    lm.config = &cfg;
    lm.handle = arch_handle.handleOf(&xfm);
    lm.prefix_cache = null;
    lm.reserved_tokens = std.atomic.Value(u64).init(0);

    var sch = scheduler.submitTestScheduler(testing.allocator, 4);
    var slot = Slot.initForTest(testing.io, testing.allocator, &lm);
    slot.bindCtxForTest();
    slot.ledger = .{ .reach = 4096 };
    slot.request = sched.NativeRequest.of(.dsv41, .{ .model = m });
    defer slot.request.?.deinit();

    const layers = try testing.allocator.alloc(store.LState, 1);
    layers[0] = .{ .win = try store.Ring.init(4, 4, .float32, s) };
    slot.request.?.as(.dsv41).?.state = .{ .gpa = testing.allocator, .n = 2, .layers = layers };

    const want_bytes = slot.request.?.residentBytes();
    try testing.expect(want_bytes > 0);
    try testing.expectEqual(@as(u64, 0), l.of(.parked));

    scheduler.cleanupSlot(&sch, &slot);
    try testing.expect(slot.request.?.as(.dsv41).?.state == null);
    try testing.expect(m.dec_state != null);
    try testing.expectEqual(@as(u64, 0), l.of(.state));
    try testing.expectEqual(want_bytes, l.of(.parked));
}

test "dsv41 Request.deinit on a leased seated request clears m.lessee and seat.req.deinit never re-parks onto itself" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4 },
        .on_engine = false,
        .serves_rows = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();
    try dsv41_model.setSeats(m, 1);

    var req: dsv41_model.Request = .{};
    dsv41_model.takeSeat(m, &req, 0);
    m.lessee = &req;
    // Deinit directly (without reset) on a leased seated request must clear m.lessee and release seat.holder.
    req.deinit();
    try testing.expectEqual(@as(?*const dsv41_model.Request, null), m.lessee);
    try testing.expectEqual(@as(?*dsv41_model.Request, null), m.seats[0].holder);
    // Lending seat.req can leave seat.req.model set; m.deinit() -> seat.req.deinit() must not trip seat.holder == self.
    m.seats[0].req.model = m;
}

test "dsv41 Request.deinit trims pre-reserved slack rows before parking onto seat" {
    const testing = std.testing;
    const store = @import("dsv41_store.zig");
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 1, .window = 4 },
        .on_engine = false,
        .serves_rows = true,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();
    try dsv41_model.setSeats(m, 1);

    var req: dsv41_model.Request = .{};
    dsv41_model.takeSeat(m, &req, 0);

    const layers = try testing.allocator.alloc(store.LState, 1);
    var comp: store.Rows = .{ .width = 128, .dtype = .float32 };
    try comp.bind(4096, s);
    comp.used = 64;
    layers[0] = .{ .win = try store.Ring.init(4, 4, .float32, s), .comp = comp };
    req.state = .{ .gpa = testing.allocator, .n = 64, .reach = 4096, .layers = layers };
    const cap_before = req.state.?.layers[0].comp.?.cap;

    // Deinit directly (e.g. cleanup without reset) must trim reserved slack down before parking on seat 0.
    req.deinit();
    const parked = m.seats[0].req.state orelse return error.ExpectedParkedState;
    try testing.expect(parked.layers[0].comp.?.cap < cap_before);
}

test "epoch-move suppression: dsv41 grouped cost and gate skip samples when any batch slot moved epoch" {
    const testing = std.testing;
    const Gate = @import("../spec_cost_gate.zig").Gate;

    var slot0 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var slot1 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var g0: Generator = undefined;
    g0.work_epoch = 1;
    g0.epoch_moved = false;
    g0.mtp_regime_clock = .{};
    g0.mtp_serial_clock = .{};
    g0.mtp_serial_warm = 0;
    g0.spec_round_prev_width = null;
    g0.spec_round_prev_width2 = null;
    const g1 = g0;
    slot0.legacy_gen = g0;
    slot1.legacy_gen = g1;
    const batch = [_]*Slot{ &slot0, &slot1 };
    try testing.expect(!anyEpochMoved(&batch));

    var cost = GroupCost.forLoad(true);
    var gate = Gate{ .serial_ms = 10.0 };
    observeGroupVerify(&cost, &gate, 2, 6, 4.0, 20.0, 2.0, 5, false, anyEpochMoved(&batch));
    try testing.expectEqual(@as(u32, 1), cost.row_samples);
    try testing.expectEqual(@as(u32, 1), gate.window);
    const row_ms_before = cost.row_ms;
    const gate_ms_before = gate.ms;

    // One slot moves epoch: both group verify and group plain must skip updates.
    slot1.legacy_gen.?.enterEpoch(2);
    try testing.expect(anyEpochMoved(&batch));
    observeGroupVerify(&cost, &gate, 2, 6, 50.0, 500.0, 50.0, 5, false, anyEpochMoved(&batch));
    try testing.expectEqual(@as(u32, 1), cost.row_samples);
    try testing.expectEqual(row_ms_before, cost.row_ms);
    try testing.expectEqual(@as(u32, 1), gate.window);
    try testing.expectEqual(gate_ms_before, gate.ms);

    observeGroupPlain(&cost, &gate, 2, 500.0, null, anyEpochMoved(&batch));
    try testing.expectEqual(@as(f64, 0), cost.plain_ms[2]);
    try testing.expectEqual(@as(u32, 0), gate.plain_tokens);

    observeGroupPlain(&cost, &gate, 2, 500.0, 10.0, anyEpochMoved(&batch));
    try testing.expectEqual(@as(f64, 0), cost.plain_ms[2]);
    try testing.expectEqual(@as(u32, 1), gate.window);
}

test "dsv41 single-row active donor: cedeFromDonor never wipes live state or double-counts .parked while ceding idle headroom" {
    const testing = std.testing;
    const store = @import("dsv41_store.zig");
    const ledger_mod = @import("../ledger.zig");
    const static_bill = @import("../static_bill.zig");
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 1, .window = 4 },
        .on_engine = false,
        .serves_rows = false,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();

    const layers = try testing.allocator.alloc(store.LState, 1);
    var comp: store.Rows = .{ .width = 16, .dtype = .float32 };
    try comp.bind(32, s);
    comp.used = 16;
    layers[0] = .{ .win = try store.Ring.init(4, 4, .float32, s), .comp = comp };
    m.dec_state = .{ .gpa = testing.allocator, .n = 16, .reach = 32, .layers = layers };

    var l: ledger_mod.Ledger = .{};
    defer l.letGo();
    const terms: ledger_mod.RequestTerms = .{ .per_token = 1, .fixed = 10 };
    l.terms = terms;
    // Budget 100_000: weights 50_000, active request .state 15_000 (committed = 65_000), floor 60_000 -> idle cedable = 35_000.
    l.setBudget(100_000);
    try l.reserve(.weights, 50_000, null);
    l.context.store(ledger_mod.contextFor(50_000, terms, 100), .release);
    l.sealFloor(50_000, 100, 100, 60_000);
    l.holdWhole(50_000);
    try l.reserve(.state, 15_000, null);

    var cfg: ModelConfig = .{ .model_type = "deepseek_v41", .static_ledger = &l };
    var xfm = testTrunk("deepseek_v41");
    xfm.config = cfg;
    xfm.arch_state.dsv41.model = m;
    var lm: model_registry.LoadedModel = undefined;
    lm.id = "dsv41-single";
    lm.config = &cfg;
    lm.handle = arch_handle.fixtureHandle(&xfm);
    lm.prefix_cache = null;

    // While a single-row request owns `.state`, `parkedStateBytes` MUST return 0 and `releaseParked` MUST be a no-op.
    const live_bytes = thought_point.dsv41ModelStateBytes(&lm);
    try testing.expect(live_bytes > 0);
    try testing.expectEqual(@as(u64, 0), parkedStateBytes(&lm));
    releaseParked(&lm, .{});
    try testing.expect(m.dec_state != null and m.dec_state.?.n == 16);

    // `cedeFromDonor` asking 50_000 (> idle headroom 35_000) MUST NOT double-count live state on `.parked` or wipe
    // `m.dec_state`, while still ceding the exact 35_000 idle headroom above `@max(floor, committed)`.
    const res = static_bill.cedeFromDonor(&lm, 50_000, &.{});
    try testing.expectEqual(@as(u64, 35_000), res.given);
    try testing.expect(!res.flushed);
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expectEqual(@as(u64, 15_000), l.of(.state));
    try testing.expectEqual(@as(u64, 65_000), l.budget());
    try testing.expect(m.dec_state != null and m.dec_state.?.n == 16);

    // Once the sole request ends, `requestEnded` moves `.state -> .parked` with the actual newly-parked state bytes.
    var slot = Slot.initForTest(testing.io, testing.allocator, &lm);
    slot.ledger = .{ .reach = 15_000 };
    static_bill.requestEnded(&slot);
    try testing.expectEqual(@as(u64, 0), l.of(.state));
    try testing.expectEqual(live_bytes, l.of(.parked));
    try testing.expectEqual(live_bytes, parkedStateBytes(&lm));

    // Now idle (`l.of(.state) == 0`), `releaseParked` releases the parked state cleanly.
    releaseParked(&lm, .{});
    try testing.expectEqual(@as(u64, 0), parkedStateBytes(&lm));
}

test "allocateGroupWidthsWithCensus distinguishes cap-refused drafts from gain-pruned slots at N=8, cap=16" {
    const super_code = [_]f32{ 0.96, 0.94, 0.92 };
    const med_code = [_]f32{ 0.82, 0.40 };
    const prose = [_]f32{ 0.40, 0.30 };
    const mins: [8]usize = @splat(1);
    const maxs = [8]usize{ 4, 4, 4, 4, 3, 3, 3, 3 };
    const probs = [_][]const f32{ &super_code, &super_code, &super_code, &super_code, &med_code, &med_code, &prose, &prose };
    var out: [8]usize = undefined;
    var census: AllocCensus = .{};
    allocateGroupWidthsWithCensus(8, 16, 48.0, 3.8, &mins, &maxs, &probs, &out, &census);

    try std.testing.expectEqual([8]usize{ 3, 3, 3, 3, 1, 1, 1, 1 }, out);
    // Super-code slots hit cap at 3 rows and had their 3rd draft refused (q = 0.96 * 0.94 * 0.92).
    const q3 = @as(f64, @floatCast(super_code[0])) * @as(f64, @floatCast(super_code[1])) * @as(f64, @floatCast(super_code[2]));
    for (0..4) |i| {
        try std.testing.expect(!census.cap_blocked_first_draft[i]);
        try std.testing.expectEqual(@as(u32, 1), census.refused_drafts[i]);
        try std.testing.expectApproxEqAbs(q3, census.refused_exp_tok[i], 1e-6);
    }
    // Medium-code slots stayed at 1 row solely because cap ran out (cap_blocked_first_draft == true).
    for (4..6) |i| {
        try std.testing.expect(census.cap_blocked_first_draft[i]);
        try std.testing.expectEqual(@as(u32, 1), census.refused_drafts[i]);
        try std.testing.expectApproxEqAbs(@as(f64, @floatCast(med_code[0])), census.refused_exp_tok[i], 1e-6);
    }
    // Prose slots stayed at 1 row from marginal gain pruning, not cap.
    for (6..8) |i| {
        try std.testing.expect(!census.cap_blocked_first_draft[i]);
        try std.testing.expectEqual(@as(u32, 0), census.refused_drafts[i]);
        try std.testing.expectEqual(@as(f64, 0.0), census.refused_exp_tok[i]);
    }
}

test "GroupCost.observeVerify isolates finish_overhead_ms from row_ms while GroupGate sees end-to-end latency" {
    const Gate = @import("../spec_cost_gate.zig").Gate;
    var cost_no_overhead = GroupCost.forLoad(true);
    var cost_with_overhead = GroupCost.forLoad(true);
    var gate_with_overhead = Gate{ .serial_ms = 10.0 };

    cost_no_overhead.observeVerify(2, 6, 28.0, 0.0, 4.0);
    observeGroupVerify(&cost_with_overhead, &gate_with_overhead, 2, 6, 4.0, 28.0, 50.0, 5, false, false);

    try std.testing.expectApproxEqAbs(cost_no_overhead.row_ms, cost_with_overhead.row_ms, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), cost_no_overhead.finish_ms, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), cost_with_overhead.finish_ms, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 + 28.0 + 50.0), gate_with_overhead.ms, 1e-12);
    try std.testing.expectEqual(@as(u32, 5), gate_with_overhead.since_probe);
}

test "initGroupGates and syncModelState set group_gates[n].reprobe_scale to n" {
    const gates = initGroupGates();
    try std.testing.expectEqual(@as(u32, 1), gates[0].reprobe_scale);
    for (1..max_rows + 1) |n| {
        try std.testing.expectEqual(@as(u32, @intCast(n)), gates[n].reprobe_scale);
    }

    const saved_ptr = last_model_ptr;
    const saved_rows_logged = rows_logged;
    const saved_group_logged = group_dspark_logged;
    const saved_gates = group_gates;
    const saved_sig = group_gate_sig;
    const saved_cost = group_cost;
    const saved_rr = group_draft_rr;
    defer {
        last_model_ptr = saved_ptr;
        rows_logged = saved_rows_logged;
        group_dspark_logged = saved_group_logged;
        group_gates = saved_gates;
        group_gate_sig = saved_sig;
        group_cost = saved_cost;
        group_draft_rr = saved_rr;
    }

    last_model_ptr = 0;
    group_draft_rr = 7;
    var dummy: dsv41_model.Model = undefined;
    syncModelState(&dummy, true);
    try std.testing.expectEqual(@as(usize, 0), group_draft_rr);
    try std.testing.expectEqual(@as(u32, 1), group_gates[0].reprobe_scale);
    for (1..max_rows + 1) |n| {
        try std.testing.expectEqual(@as(u32, @intCast(n)), group_gates[n].reprobe_scale);
    }
}

test "grouped plain census leaves rows_hist scoped to rounds and classifies max_rows <= 1 as ineligible" {
    const testing = std.testing;
    try testing.expectEqual(PlainReason.ineligible, classifyGroupPlain(null, 3, false));
    try testing.expectEqual(PlainReason.ineligible, classifyGroupPlain(0, 1, false));
    try testing.expectEqual(PlainReason.ineligible, classifyGroupPlain(0, 1, true));
    try testing.expectEqual(PlainReason.cap, classifyGroupPlain(0, 3, true));
    try testing.expectEqual(PlainReason.gain, classifyGroupPlain(0, 3, false));

    var prompt_buf = [_]u32{ 1, 2 };
    var gen_elig: Generator = undefined;
    gen_elig.drafter_on = true;
    gen_elig.done = false;
    gen_elig.spec_disabled_runtime = false;
    gen_elig.sampling = .{};
    gen_elig.max_tokens = 32;
    gen_elig.completion_tokens = 0;
    gen_elig.opts = .{ .max_mtp_ctx = 4096 };
    gen_elig.prompt_ids_owned = &prompt_buf;
    gen_elig.generated_ids = .empty;
    gen_elig.drafter_diag = .off;
    gen_elig.drafter_policy = .{};
    gen_elig.drafter_stats = .{ .rounds = 2 };
    gen_elig.drafter_stats.rows_hist[3] = 2;

    var gen_max1 = gen_elig;
    gen_max1.drafter_policy.range.max_rows = 1;
    gen_max1.drafter_stats = .{};

    try testing.expect(slotWantsGroupDraft(&gen_elig));
    try testing.expect(!slotWantsGroupDraft(&gen_max1));

    var slot_elig = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var slot_max1 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    slot_elig.legacy_gen = gen_elig;
    slot_max1.legacy_gen = gen_max1;

    recordGroupPlainBatch(&.{ &slot_elig, &slot_max1 }, 12_000_000, .cap);

    const st_elig = slot_elig.legacy_gen.?.drafter_stats;
    try testing.expectEqual(@as(u64, 1), st_elig.group_plain);
    try testing.expectEqual(@as(u64, 12_000_000), st_elig.group_plain_ns);
    try testing.expectEqual(@as(u64, 1), st_elig.group_plain_cap);
    try testing.expectEqual(@as(u64, 0), st_elig.group_plain_inelig);
    try testing.expectEqual(@as(u32, 0), st_elig.rows_hist[1]);
    try testing.expectEqual(@as(u32, 2), st_elig.rows_hist[3]);

    const st_max1 = slot_max1.legacy_gen.?.drafter_stats;
    try testing.expectEqual(@as(u64, 1), st_max1.group_plain);
    try testing.expectEqual(@as(u64, 0), st_max1.group_plain_cap);
    try testing.expectEqual(@as(u64, 1), st_max1.group_plain_inelig);
    try testing.expectEqual(@as(u32, 0), st_max1.rows_hist[1]);
}

test "allocateDraftWidths cold-start uniform priors split evenly at N=8, cap=16" {
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(5);
    const priors: [8]f32 = @splat(0.75);
    var out: [8]u32 = undefined;
    allocateDraftWidths(8, 16, &mins, &maxs, &priors, 0, &out);
    try std.testing.expectEqual([8]u32{ 2, 2, 2, 2, 2, 2, 2, 2 }, out);
}

test "allocateDraftWidths non-divisible uniform priors rotate fairly with rr_offset" {
    const mins: [6]usize = @splat(1);
    const maxs: [6]usize = @splat(5);
    const priors: [6]f32 = @splat(0.75);
    var out0: [6]u32 = undefined;
    allocateDraftWidths(6, 16, &mins, &maxs, &priors, 0, &out0);
    try std.testing.expectEqual([6]u32{ 3, 3, 3, 3, 2, 2 }, out0);

    var out2: [6]u32 = undefined;
    allocateDraftWidths(6, 16, &mins, &maxs, &priors, 2, &out2);
    try std.testing.expectEqual([6]u32{ 2, 2, 3, 3, 3, 3 }, out2);

    var sum2: u32 = 0;
    for (out2) |w| sum2 += w;
    try std.testing.expectEqual(@as(u32, 16), sum2);
}

test "allocateDraftWidths concentrates widths on high-prior slots in heterogeneous mixed batches" {
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(5);
    const priors = [8]f32{ 0.95, 0.95, 0.95, 0.50, 0.50, 0.50, 0.50, 0.50 };
    var out: [8]u32 = undefined;
    allocateDraftWidths(8, 16, &mins, &maxs, &priors, 0, &out);

    var sum: u32 = 0;
    for (out) |w| sum += w;
    try std.testing.expectEqual(@as(u32, 16), sum);
    for (out[0..3]) |w| try std.testing.expect(w >= 3 and w <= 4);
    for (out[3..8]) |w| try std.testing.expectEqual(@as(u32, 1), w);
}

test "allocateDraftWidths spills excess rows past tight max_d without exceeding bounds" {
    const mins: [4]usize = @splat(1);
    const maxs = [4]usize{ 2, 2, 5, 5 };
    const priors = [4]f32{ 0.98, 0.98, 0.70, 0.70 };
    var out: [4]u32 = undefined;
    allocateDraftWidths(4, 14, &mins, &maxs, &priors, 0, &out);

    try std.testing.expectEqual([4]u32{ 2, 2, 5, 5 }, out);
    var sum: u32 = 0;
    for (out, maxs) |w, hi| {
        try std.testing.expect(w >= 1 and w <= hi);
        sum += w;
    }
    try std.testing.expect(sum <= 14);
}

test "allocateDraftWidths clamps forced min_d so every slot keeps >= 1 and sum <= cap" {
    const mins: [8]usize = @splat(4);
    const maxs: [8]usize = @splat(5);
    const priors: [8]f32 = @splat(0.75);
    var out: [8]u32 = undefined;
    allocateDraftWidths(8, 16, &mins, &maxs, &priors, 0, &out);

    var sum: u32 = 0;
    for (out) |w| {
        try std.testing.expect(w >= 1);
        sum += w;
    }
    try std.testing.expect(sum <= 16);
}

test "allocateDraftWidths handles non-finite and extreme priors and guard cases safely" {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const mins: [4]usize = @splat(1);
    const maxs: [4]usize = @splat(5);
    const priors = [4]f32{ nan, 0.0, 1.0, inf };
    var out: [4]u32 = undefined;
    allocateDraftWidths(4, 12, &mins, &maxs, &priors, 0, &out);

    var sum: u32 = 0;
    for (out, maxs) |w, hi| {
        try std.testing.expect(w >= 1 and w <= hi);
        sum += w;
    }
    try std.testing.expectEqual(@as(u32, 12), sum);

    // Guard paths: cap < n_drafting or any max_d[i] == 0 zeroes out_widths.
    var guarded: [4]u32 = @splat(99);
    allocateDraftWidths(4, 3, &mins, &maxs, &priors, 0, &guarded);
    try std.testing.expectEqual([4]u32{ 0, 0, 0, 0 }, guarded);

    guarded = @splat(99);
    const zero_maxs = [4]usize{ 3, 0, 3, 3 };
    allocateDraftWidths(4, 12, &mins, &zero_maxs, &priors, 0, &guarded);
    try std.testing.expectEqual([4]u32{ 0, 0, 0, 0 }, guarded);
}

test "dsv41 grouped .rows pushRowsLmHeadNax eligibility predicate requires unseeded non-greedy slots and > 8 rows" {
    const testing = std.testing;
    const exl3 = @import("sushi_exl3");
    const prof = exl3.device.withProfile(exl3.device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
    defer prof.end();

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(dsv41_model.Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4 },
        .on_engine = false,
        .serves_rows = true,
        .dspark_exact = true,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = mlx.mlx_array_new() },
        .head = .{ .w = mlx.mlx_array_new() },
        .norm = mlx.mlx_array_new(),
        .layers = &.{},
        .rope_plain = .{ .freqs = mlx.mlx_array_new() },
        .rope_yarn = .{ .freqs = mlx.mlx_array_new() },
    };
    defer m.deinit();

    var s_unseeded0 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var s_unseeded1 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var s_greedy = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var s_seeded = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var g_unseeded: Generator = undefined;
    g_unseeded.sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = null };
    var g_greedy = g_unseeded;
    g_greedy.sampling = .{ .temperature = 0.0, .seed = null };
    var g_seeded = g_unseeded;
    g_seeded.sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = 7 };
    s_unseeded0.legacy_gen = g_unseeded;
    s_unseeded1.legacy_gen = g_unseeded;
    s_greedy.legacy_gen = g_greedy;
    s_seeded.legacy_gen = g_seeded;

    const all_unseeded = [_]*Slot{ &s_unseeded0, &s_unseeded1 };
    const with_greedy = [_]*Slot{ &s_unseeded0, &s_greedy };
    const with_seeded = [_]*Slot{ &s_unseeded0, &s_seeded };

    try testing.expect(allSlotsUnseededNonGreedy(&all_unseeded));
    try testing.expect(!allSlotsUnseededNonGreedy(&with_greedy));
    try testing.expect(!allSlotsUnseededNonGreedy(&with_seeded));
    try testing.expect(!allSlotsUnseededNonGreedy(&.{}));

    // Enabled only when dspark_exact == true, > 8 total rows, and every slot is unseeded non-greedy.
    try testing.expect(batchAllowsLmHeadNax(m, &all_unseeded, 9));
    try testing.expect(batchAllowsLmHeadNax(m, &all_unseeded, 16));
    try testing.expect(!batchAllowsLmHeadNax(m, &all_unseeded, 8));
    try testing.expect(!batchAllowsLmHeadNax(m, &with_greedy, 16));
    try testing.expect(!batchAllowsLmHeadNax(m, &with_seeded, 16));

    // When dspark_exact == false, rowsOf(.rows).lm_head_nax is already true by default; override is unneeded.
    m.dspark_exact = false;
    try testing.expect(!batchAllowsLmHeadNax(m, &all_unseeded, 16));
    m.dspark_exact = true;

    // Also checks fallback to slot.sampling when legacy_gen is null and deterministic argmax configs.
    s_unseeded0.legacy_gen = null;
    s_unseeded0.sampling = .{ .temperature = 0.8, .seed = null };
    try testing.expect(batchAllowsLmHeadNax(m, &all_unseeded, 12));
    s_unseeded0.sampling.top_k = 1;
    try testing.expect(!batchAllowsLmHeadNax(m, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .top_p = 0.0, .seed = null };
    try testing.expect(!batchAllowsLmHeadNax(m, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .min_p = 1.0, .seed = null };
    try testing.expect(!batchAllowsLmHeadNax(m, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .seed = 42 };
    try testing.expect(!batchAllowsLmHeadNax(m, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.0, .seed = null };
    try testing.expect(!batchAllowsLmHeadNax(m, &all_unseeded, 12));
}

test "dsv41 evalGroupVerdicts batches multi-slot verdicts with greedy and seeded parity" {
    const testing = std.testing;
    const dspark = @import("dsv41_dspark.zig");
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var xfm = testTrunk("deepseek_v41");
    xfm.s = s;
    xfm.arch = .dsv41;

    const vocab: usize = 16;
    const n_slots: usize = 3;
    const id0 = [_]u32{ 1, 2, 3 };
    const id1 = [_]u32{ 4, 5 };
    const id2 = [_]u32{ 6, 7, 8, 9 };
    const ids_list = [n_slots][]const u32{ &id0, &id1, &id2 };

    var views: [n_slots]mlx.mlx_array = @splat(mlx.mlx_array_new());
    defer for (&views) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    for (ids_list, 0..) |ids, si| {
        var data: [4 * 16]f32 = @splat(-5.0);
        for (0..ids.len) |r| {
            const target: usize = if (r + 1 < ids.len) ids[r + 1] else (10 + si);
            data[r * vocab + target] = 12.0;
        }
        const shape = [_]c_int{ 1, @intCast(ids.len), @intCast(vocab) };
        const raw = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
        defer _ = mlx.mlx_array_free(raw);
        try mlx.check(mlx.mlx_astype(&views[si], raw, .float32, s));
    }

    var slots: [n_slots]Slot = undefined;
    for (&slots, 0..) |*sl, si| {
        sl.* = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
        var g: Generator = undefined;
        g.xfm = &xfm;
        g.generated_ids = .empty;
        g.sampling = switch (si) {
            0 => .{ .temperature = 0.0, .draw_root = 101 },
            1 => .{ .temperature = 0.7, .top_p = 0.95, .seed = 7, .draw_root = 202 },
            else => .{ .temperature = 0.0, .draw_root = 303 },
        };
        sl.legacy_gen = g;
    }
    const batch = [_]*Slot{ &slots[0], &slots[1], &slots[2] };
    const segs = [_]dsv41_model.Seg{
        .{ .request = undefined, .ids = &id0 },
        .{ .request = undefined, .ids = &id1 },
        .{ .request = undefined, .ids = &id2 },
    };
    const verify_idx = [_]usize{ 0, 1, 2 };

    var want: [n_slots]dspark.Verdict = undefined;
    for (0..n_slots) |si| {
        want[si] = try dspark.verdictOf(dspark.verdictInFor(&batch[si].legacy_gen.?, views[si], segs[si].ids, null));
    }

    var got: [n_slots]dspark.Verdict = undefined;
    var accepteds: [n_slots]usize = undefined;
    try evalGroupVerdicts(&xfm, &batch, &views, &segs, &verify_idx, false, &got, &accepteds);
    for (0..n_slots) |si| {
        try testing.expectEqual(want[si], got[si]);
        try testing.expectEqual(@as(usize, want[si].accepted), accepteds[si]);
    }
}
