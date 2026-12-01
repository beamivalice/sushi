//! Hy4-Flash as the scheduler sees it: one request at a time, as a streamed DeepSeek load. Restore points go to the SSD
//! tier as the prefill takes them, and the live record's reach it before its state is lost (`hy4_prefix`).
const std = @import("std");
const model = @import("../model.zig");
const mlx = @import("../mlx.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_prefix = @import("hy4_prefix.zig");
const Slot = @import("../scheduler.zig").Slot;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Trunk = @import("../trunk.zig").Trunk;
const ForwardCtx = @import("../model_handle.zig").ForwardCtx;
const sched = @import("../arch/sched.zig");
const arch_handle = @import("../arch/handle.zig");
const hy4_state = @import("hy4_state.zig");
const Generator = @import("../generate.zig").Generator;

pub fn initRequest(allocator: std.mem.Allocator, config: *const model.ModelConfig) !?hy4_model.Request {
    _ = config;
    return try hy4_model.Request.init(allocator, 0);
}

fn slotRequest(slot: *@import("../scheduler.zig").Slot) ?*hy4_model.Request {
    return if (slot.request) |*r| r.as(.hy4flash) else null;
}

fn lendSlot(slot: *@import("../scheduler.zig").Slot) ?hy4_model.Model.Lent {
    const xfm = @import("../arch/handle.zig").trunk(slot.model.handle orelse return null);
    const m = xfm.arch_state.hy4flash.model orelse return null;
    if (!m.serves_requests) return null;
    return m.lendFor(slotRequest(slot));
}

/// A stored point's rows are views of the state's, so every one goes to SSD before the next forward, however short the
/// new span (`hy4_prefix.writeThrough`).
pub fn facts(config: *const model.ModelConfig) @import("../arch/sched.zig").Facts {
    _ = config;
    return .{ .always_write_through = true };
}

pub fn writeThrough(
    hc: *@import("../prefix_cache.zig").HotPrefixCache,
    slot: *@import("../scheduler.zig").Slot,
    entry_id: *?u64,
    prompt: []const u32,
    media: @import("../prefix_cache.zig").MediaStamp,
    cps: []@import("../trunk.zig").SSMCheckpoint,
    prompt_end: bool,
    s: @import("../mlx.zig").mlx_stream,
) bool {
    _ = entry_id;
    const m = @import("../arch/handle.zig").trunk(slot.model.handle orelse return false).arch_state.hy4flash.model orelse return false;
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    hc.commit_media_chain = slot.media_chain;
    hy4_prefix.writeThrough(hc, m, &slot.cache, prompt, slot.has_tools, media, slot.restored_disk, cps, if (prompt_end) .prompt_end else .chunk, s);
    return true;
}

/// The live restore points of a resident model reach SSD (unload, idle, shutdown).
pub fn flushResident(entry: *@import("../model_registry.zig").LoadedModel, why: []const u8) void {
    const hc = if (entry.prefix_cache) |*p| p else return;
    const xfm = @import("../arch/handle.zig").trunk(entry.handle orelse return);
    const m = xfm.arch_state.hy4flash.model orelse return;
    if (m.serves_requests) return hy4_prefix.flushSeats(hc, m, why);
    hy4_prefix.flushLive(hc, m, why);
}

pub fn batches(config: *const model.ModelConfig) bool {
    return coolerRows(config).rows > 1;
}

pub fn allowsHostedNarrow(slot: *const Slot) bool {
    const h = slot.model.handle orelse return false;
    if (!arch_handle.onEngine(h, slot.model.config)) return true;
    const xfm = arch_handle.trunk(h);
    const m = xfm.arch_state.hy4flash.model orelse return false;
    const p = m.plans orelse return false;
    if (p.host.narrow_arena == null) return false;
    if (!std.meta.eql(slot.cache.config, p.kv)) return false;
    if (slot.legacy_gen) |*g| {
        if (g.drafter_on) {
            if (p.drafter == null) return false;
            const verify_max: usize = @intCast(@import("hy4_forward.zig").verify_rows_max);
            if (g.drafter_diag != .off) return false;
            if (g.drafter_copy_rows) |cr| if (cr > verify_max) return false;
        }
    }
    return true;
}

fn sampleRowsBatchable(gens: []const *const Generator, params: []const @import("../sampler.zig").SamplingParams) bool {
    const sampler = @import("../sampler.zig");
    if (gens.len == 0 or sampler.sampleRowsAnySeed(params) or !sampler.sampleRowsHomogeneous(params)) return false;
    for (gens, params) |gen, sp| {
        if (gen.sampling.constraint != null) return false;
        if (sampler.penaltyActive(sp) and gen.generated_ids.items.len > 0) return false;
    }
    return true;
}

/// A joined tick's draws on the planned narrow sample arena: batched homogeneous unseeded rows share one
/// `sampleRowsLazy` graph and one GPU eval; heterogeneous or penalized chunks still share one `beginSample` scope
/// and one GPU eval per chunk, avoiding per-slot replica-ring waits. False where the load plans no samples.
pub fn sampleJoinedRows(
    xfm: *Trunk,
    gens: []const *@import("../generate.zig").Generator,
    rows: []const mlx.mlx_array,
    params: []@import("../sampler.zig").SamplingParams,
    out: []i32,
) !bool {
    const sampler = @import("../sampler.zig");
    const cooler = @import("../arch/cooler.zig");
    const m = xfm.arch_state.hy4flash.model orelse return false;
    const p = m.plans orelse return false;
    if (!p.sample.planned) return false;
    std.debug.assert(gens.len == rows.len and rows.len == params.len and out.len == rows.len);
    if (rows.len == 0) return true;

    const s = xfm.outStream();
    const batch_cap: usize = if (p.sample.rows_max >= 2) p.sample.rows_max else if (m.logits_rows >= 2) p.joined else 0;
    if (rows.len <= @import("../sampler_draw.zig").max_rows and rows.len <= batch_cap and sampleRowsBatchable(gens, params)) {
        const use_verdict_root = p.sample.rows_max >= rows.len;
        const run = try cooler.beginSample(xfm, .{
            .entry = if (use_verdict_root) .verdict else .step,
            .rows = if (use_verdict_root) @intCast(rows.len) else 1,
            .suppress = params[0].suppress_mask != null,
            .greedy = sampler.isGreedyTemperature(params[0].temperature),
        });
        var run_done = !run.on;
        errdefer if (!run_done) run.fail();
        {
            const lazy = try sampler.sampleRowsLazy(rows, params, s);
            defer _ = mlx.mlx_array_free(lazy);
            for (params) |*sp| sp.draw +%= 1;
            try mlx.check(mlx.mlx_array_eval(lazy));
            if (rows.len == 1) {
                try mlx.check(mlx.mlx_array_item_int32(&out[0], lazy));
            } else {
                const data = mlx.mlx_array_data_uint32(lazy) orelse return error.MlxError;
                for (out, data[0..rows.len]) |*dst, v| dst.* = @intCast(v);
            }
        }
        if (!run_done) {
            run_done = true;
            try run.end();
        }
        return true;
    }

    const chunk_max = @import("hy4_sample_plan.zig").token_slots / 2;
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
            const step = gens[i].stepFor(rows[i]);
            const run = try cooler.beginSample(xfm, step.mix());
            const lazy = sampler.sampleStep(std.heap.page_allocator, step, s) catch |e| {
                run.fail();
                return e;
            };
            kept[j] = try run.token(lazy);
            made = j + 1;
        }
        for (0..count) |j| params[base + j].draw +%= 1;
        const vec = mlx.mlx_vector_array_new_data(&kept, made);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        for (0..count) |j| {
            const i = base + j;
            var token: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&token, kept[j]));
            out[i] = token;
        }
        base += count;
    }
    return true;
}

/// A resident Hy4-Flash Cooler load joins requests up to `hwJoinedRowsMax`; a streamed Cooler load joins up to
/// `min(hwJoinedRowsMax, slots / top_k)` rows when the expert cache holds at least `2 * top_k` slots per layer
/// (fitting one tick in a single route group without intra-tick eviction), else stays exclusive (1 row).
pub fn coolerRows(config: *const model.ModelConfig) sched.CoolerRows {
    const c = config.hy4flash;
    const exclusive_why = "its routed experts stream from SSD with fewer than 2 * top_k cached slots per layer, or its decode runs off Sushi Cooler";
    return sched.joinedCoolerRows(.{
        .expert_resident = config.expert_resident,
        .experts = if (c) |h| h.experts else 0,
        .top_k = if (c) |h| h.top_k else 0,
        .cache_slots = config.expert_cache_slots,
        .on_engine = @import("../cooler_side.zig").onEngine(config),
        .resident_note = "each row its own request's exact step; a next turn restores from the SSD tier",
        .streamed_note = "streamed expert cache holds >= 2 * top_k slots/layer; joined rows amortize dense trunk and coalesce SSD fills",
        .streamed_why = exclusive_why,
        .mlx_why = exclusive_why,
    });
}

pub fn rowCap(config: *const model.ModelConfig) ?usize {
    const rows = coolerRows(config).rows;
    return if (rows > 1) rows else null;
}

pub fn padsBatch(config: *const model.ModelConfig) bool {
    _ = config;
    return false;
}

pub const rows_company_min: usize = 2;

/// The plans record the joined tick from two rows (`hy4_plan.beginJoined`); one row is the serial forward's.
pub const joined_rows_min: usize = 2;

pub fn tickClass(slot: *const @import("../scheduler.zig").Slot) @import("../arch/sched.zig").TickClass {
    const gen = if (slot.legacy_gen) |*g| g else return .none;
    if (!gen.drafter_on or gen.done) return .none;
    if (slot.sampling.constraint != null or @import("../sampler.zig").penaltyActive(slot.sampling)) return .none;
    return if (modelBatches(arch_handle.trunk(slot.model.handle orelse return .none))) .rows_company else .none;
}

pub fn modelBatches(xfm: *const Trunk) bool {
    const m = xfm.arch_state.hy4flash.model orelse return false;
    return m.serves_requests;
}

pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    const m = xfm.arch_state.hy4flash.model orelse return true;
    if (!m.serves_requests) return true;
    const r = hy4_state.requestOf(ctx) orelse return false;
    return r.pos > 0;
}

pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    for (ctxs) |ctx| if (!readyToBatch(xfm, ctx)) return null;
    return .{ .moe_positions = false, .advances_offset = true };
}

const max_rows: usize = @intCast(@import("sushi_exl3").project_rows.NAX_ROWS_MAX);

fn groupable(m: *const hy4_model.Model, batch: []const *Slot, ctxs: []const *ForwardCtx) bool {
    if (!m.keep_hidden) return false;
    for (batch, ctxs) |slot, ctx| {
        const gen = if (slot.legacy_gen) |*g| g else continue;
        if (!slotWantsGroupDraft(gen)) continue;
        const req = hy4_state.requestOf(ctx) orelse continue;
        if (m.hasHandover(req)) return true;
    }
    return false;
}

const knobs = @import("hy4_sched_knobs.zig");

fn noteGroupsRefused(widths: []const u16) void {
    knobs.groups_refused_for_test += 1;
    if (@import("builtin").is_test) return;
    var buf: [256]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "[hy4-groups] a group tick of widths {any} has no planned root; it decodes as plain rows\n", .{widths}) catch return;
    @import("../log.zig").info("{s}", .{text});
}

fn groupBudget(drafts: usize, cap: usize, slots: usize) usize {
    return @import("hy4_forward.zig").groupRows(drafts, cap, slots);
}

/// Online linear batch row-cost model for grouped DFly2 verify width allocation.
const GroupCost = struct {
    base_ms: f64 = 12.4,
    row_ms: f64 = 2.5,
    prior_row_ms: f64 = 2.5,
    draft_ms: f64 = 4.5,
    finish_ms: f64 = 0,
    row_samples: u32 = 0,
    plain_ms: [max_rows + 1]f64 = @splat(0),

    fn forLoad(resident: bool) GroupCost {
        return if (resident) .{} else .{ .base_ms = 35.0, .row_ms = 14.0, .prior_row_ms = 14.0, .draft_ms = 5.0 };
    }

    fn observePlain(self: *GroupCost, n: usize, ms: f64) void {
        if (!std.math.isFinite(ms) or ms <= 0 or n == 0 or n > max_rows) return;
        self.plain_ms[n] = if (self.plain_ms[n] > 0) 0.8 * self.plain_ms[n] + 0.2 * ms else ms;
        // Gently drift `row_ms` toward its load prior during plain stretches so outlier verify batches never lock out
        // future speculative rounds indefinitely (mirroring `drafter_rows.Cost.tick`).
        const drift: f64 = 0.02;
        self.row_ms += drift * (self.prior_row_ms - self.row_ms);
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
        // Never fit `row_ms` against the synthetic fallback `plainAt(n)` before `plain_ms[n]` is measured, nor from
        // sparse verify rounds (`extra_rows < 0.75 * n`) whose fixed verify overhead overstates marginal `row_ms`.
        if (n <= max_rows and self.plain_ms[n] == 0) return;
        const extra_rows = total_rows - n;
        if (extra_rows < @max(@as(usize, 2), (n * 3) / 4)) return;
        const base_n = self.plainAt(n);
        const extra: f64 = @floatFromInt(extra_rows);
        const sample = std.math.clamp((verify_only_ms - base_n) / extra, 0.05, 80.0);
        self.row_samples +|= 1;
        const alpha: f64 = 1.0 / @as(f64, @floatFromInt(@min(self.row_samples + 3, 24)));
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

/// Exact greedy marginal-gain verify width allocator across `n` slots (`sum(out_rows) <= cap`):
/// starts every slot at `min_rows[i]` (>= 1, clamped so remaining slots always keep at least 1 row inside `cap`),
/// then iteratively adds +1 verify row to the drafting slot with the highest calibrated prefix survival probability
/// `q`, stopping once `q * exp_ms <= exp_tok * row_ms`.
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

/// Evaluates expected batch tokens/ms for candidate descending width `tpl` mapped onto `perm[0..n]`.
fn expectedTemplateRate(
    n: usize,
    tpl: []const u16,
    perm: []const usize,
    probs: []const []const f32,
    base_ms: f64,
    row_ms: f64,
) f64 {
    if (!std.math.isFinite(base_ms) or !std.math.isFinite(row_ms) or row_ms < 0) return 0.0;
    var total_rows: usize = 0;
    var exp_tok: f64 = 0;
    for (0..n) |k| {
        const w: usize = tpl[k];
        total_rows += w;
        exp_tok += 1.0;
        const orig = perm[k];
        var surv: f64 = 1.0;
        for (0..w -| 1) |j| {
            const pj: f64 = if (j < probs[orig].len) unitProb(@floatCast(probs[orig][j])) else 0.0;
            surv *= pj;
            exp_tok += surv;
        }
    }
    const exp_ms = base_ms + row_ms * @as(f64, @floatFromInt(total_rows -| n));
    return exp_tok / @max(exp_ms, 1e-3);
}

/// Picks the planned width template in `templates[0..n_tpl]` maximizing expected tokens/ms for the sorted slot order
/// `perm[0..n]`. Returns null if no eligible template beats plain `n / base_ms` (when `allow_plain`).
fn pickPlannedTemplate(
    n: usize,
    templates: []const [max_rows]u16,
    allowed: []const bool,
    perm: []const usize,
    min_rows: []const usize,
    max_rows_slot: []const usize,
    probs: []const []const f32,
    base_ms: f64,
    row_ms: f64,
    allow_plain: bool,
) ?usize {
    if (n == 0 or n > max_rows or !std.math.isFinite(base_ms) or !std.math.isFinite(row_ms) or row_ms < 0) return null;
    const plain_rate = @as(f64, @floatFromInt(n)) / @max(base_ms, 1e-3);
    const min_rate = if (allow_plain) plain_rate * 1.01 else 0.0;
    var best: ?usize = null;
    var best_rate: f64 = min_rate;
    for ([_]bool{ true, false }) |enforce_min| {
        for (templates, 0..) |tpl, ti| {
            if (!allowed[ti]) continue;
            var fits = true;
            for (0..n) |k| {
                const orig = perm[k];
                const w: usize = tpl[k];
                if (w == 0 or w > max_rows_slot[orig]) {
                    fits = false;
                    break;
                }
                if (enforce_min and w < min_rows[orig]) {
                    fits = false;
                    break;
                }
            }
            if (!fits) continue;
            const rate = expectedTemplateRate(n, tpl[0..n], perm, probs, base_ms, row_ms);
            if (rate > best_rate) {
                best_rate = rate;
                best = ti;
            }
        }
        if (best != null or !enforce_min) break;
    }
    return best;
}

fn batchSignature(ctxs: []const *ForwardCtx) u64 {
    var h: u64 = 0;
    for (ctxs) |ctx| {
        const id: u64 = if (ctx.ssm_member_gen != 0) ctx.ssm_member_gen else @intFromPtr(ctx);
        h ^= id *% 0x9e3779b97f4a7c15;
    }
    return h;
}

fn joinedCap(xfm: *const Trunk, m: *const hy4_model.Model) usize {
    if (m.plans) |p| return p.joined;
    const cfg_cap = coolerRows(&xfm.config).rows;
    if (cfg_cap > 1) return cfg_cap;
    return sched.hwJoinedRowsMax();
}

fn groupForward(
    sch: *Scheduler,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: *[]*Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
) ![]mlx.mlx_array {
    const hy4_drafter = @import("hy4_drafter.zig");
    const hy4_dfly = @import("hy4_dfly.zig");
    const hy4_plan = @import("hy4_plan.zig");
    const m = xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
    const gs = &xfm.arch_state.hy4flash.group_sched;
    gs.ensure(xfm.config.expert_resident);
    const n = ctxs.len;
    if (n == 0 or n > max_rows) return error.Hy4RowsWidth;
    const epoch_moved = anyEpochMoved(batch.*);
    const cap: usize = joinedCap(xfm, m);
    const budget: usize = groupBudget(@intCast(m.config.dfly.draft), cap, n);
    if (budget < 2) return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, null, epoch_moved, if (m.config.dfly.draft == 0) .ineligible else .cap);

    var reqs: [max_rows]*hy4_model.Request = undefined;
    var draft_ctxs: [max_rows]*ForwardCtx = undefined;
    var draft_t1s: [max_rows]u32 = undefined;
    var draft_slot_idx: [max_rows]usize = undefined;
    var slot_draft_idx: [max_rows]?usize = @splat(null);
    var slot_max_d: [max_rows]usize = @splat(0);
    var any_forced = false;
    var max_needed_d: usize = 0;
    var nd: usize = 0;
    for (batch.*, ctxs, 0..) |slot, ctx, i| {
        const req = hy4_state.requestOf(ctx) orelse return error.Hy4NoRequest;
        reqs[i] = req;
        const gen = if (slot.legacy_gen) |*g| g else continue;
        if (!slotWantsGroupDraft(gen) or !m.hasHandover(req)) continue;
        const max_d = slotMaxDrafts(gen, m.config.dfly.draft, cap, n);
        if (max_d == 0) continue;
        if (gen.drafter_policy.range.min_rows > 1 or gen.drafter_diag == .rows or gen.drafter_diag == .sweep) any_forced = true;
        slot_draft_idx[i] = nd;
        slot_max_d[i] = max_d;
        draft_ctxs[nd] = ctx;
        draft_t1s[nd] = gen.next_token_id;
        draft_slot_idx[nd] = i;
        max_needed_d = @max(max_needed_d, max_d);
        nd += 1;
    }
    if (nd == 0 or max_needed_d == 0) return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, null, epoch_moved, .ineligible);

    // Match the exact `n_use` recorded in `hy4_plan.record` for `nd` drafting slots (`groupDraftWidth`),
    // clamped before `draftBatch` so `--mtp-max-depth`, `drafter_diag`, `draftLimit()`, and `max_tokens` never run unverified DFly2 steps.
    const draft_w: usize = groupDraftPlanWidth(m.config.dfly.draft, cap, nd, max_needed_d);
    if (draft_w == 0) return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, null, epoch_moved, if (m.config.dfly.draft == 0) .ineligible else .cap);

    var draft_out: [max_rows]hy4_dfly.Drafter.Draft = undefined;
    var draft_made: usize = 0;
    defer for (draft_out[0..draft_made]) |*b| b.deinit();
    var draft_timer = @import("../io_util.zig").Stopwatch.init(sch.io);
    if (comptime @import("builtin").is_test) {
        knobs.last_draft_w_for_test = draft_w;
        knobs.draft_batch_calls_for_test += 1;
    }
    try hy4_drafter.draftBatch(xfm, draft_ctxs[0..nd], draft_t1s[0..nd], draft_w, draft_out[0..nd]);
    draft_made = nd;
    const batch_draft_ns = draft_timer.read();
    const draft_ms: f64 = @as(f64, @floatFromInt(batch_draft_ns)) / 1e6;

    if (comptime @import("builtin").is_test) if (knobs.copy_streams_for_test) |streams| {
        for (0..nd) |di| {
            const i = draft_slot_idx[di];
            const gen = &batch.*[i].legacy_gen.?;
            const req = reqs[i];
            for (streams) |cs| if (cs.request == req) {
                const at = gen.generated_ids.items.len;
                for (1..draft_out[di].ids.len) |j| {
                    if (at + j < cs.tokens.len) draft_out[di].ids[j] = cs.tokens[at + j];
                }
                break;
            };
        }
    };

    // Allocate desired verify widths per slot: uniform `budget` in tests (preserving tiny-fixture expectations),
    // calibrated marginal-gain confidence knapsack in production.
    var min_rows_slot: [max_rows]usize = @splat(1);
    var max_rows_slot: [max_rows]usize = @splat(1);
    var prob_buf: [max_rows][hy4_drafter.max_rows]f32 = undefined;
    var prob_slices: [max_rows][]const f32 = @splat(&.{});
    var desired_rows: [max_rows]usize = @splat(1);
    const use_narrow = m.plans != null;
    var narrow_templates: [hy4_plan.max_group_templates][max_rows]u16 = undefined;
    const n_narrow_tpl: usize = if (use_narrow) hy4_plan.groupWidthTemplates(@as(usize, m.config.dfly.draft), cap, n, &narrow_templates) else 0;
    const cap_w: usize = if (use_narrow and n_narrow_tpl > 0) blk: {
        var hi: usize = budget;
        for (narrow_templates[0..n_narrow_tpl]) |tpl| hi = @max(hi, tpl[0]);
        break :blk hi;
    } else budget;
    for (batch.*, 0..) |slot, i| {
        const di = slot_draft_idx[i] orelse continue;
        const gen = &slot.legacy_gen.?;
        const b = &draft_out[di];
        if (comptime @import("builtin").is_test) {
            const w = @min(b.ids.len, @min(budget, slot_max_d[i] + 1));
            min_rows_slot[i] = w;
            max_rows_slot[i] = w;
            desired_rows[i] = w;
        } else {
            const cut = hy4_drafter.rounds.roundRows(gen, b.ids, @min(b.ids.len, (cap -| n) + 1));
            var max_w = switch (gen.drafter_diag) {
                .rows => |r| @min(cut, @max(@as(usize, 1), r)),
                .off, .log => @min(cut, @max(@as(usize, 1), gen.drafter_policy.range.max_rows)),
                .sweep => cut,
            };
            max_w = @min(max_w, slot_max_d[i] + 1);
            if (use_narrow) max_w = @min(max_w, cap_w);
            max_rows_slot[i] = @max(@as(usize, 1), max_w);
            min_rows_slot[i] = switch (gen.drafter_diag) {
                .rows => |r| @min(max_rows_slot[i], @max(@as(usize, 1), @min(r, budget))),
                .sweep => @min(max_rows_slot[i], budget),
                .off, .log => @min(max_rows_slot[i], @max(@as(usize, 1), @min(gen.drafter_policy.range.min_rows, budget))),
            };
            const n_conf = @min(max_rows_slot[i] -| 1, b.conf.len);
            for (0..n_conf) |j| {
                // Hy4 DFly2 `b.conf` is already sigmoid probability in (0, 1); calibrate directly without double sigmoid.
                prob_buf[i][j] = gs.calib.probability(unitProbF32(b.conf[j]));
            }
            prob_slices[i] = prob_buf[i][0..n_conf];
        }
    }
    // Price marginal verify rows against true plain tick latency (`plainAt(n)`, excluding sunk `draft_ms`) so we only
    // spend extra verify rows whose marginal tokens/ms beat plain joined decode.
    const base_ms = gs.cost.plainAt(n);
    var alloc_census: AllocCensus = .{};
    if (comptime !@import("builtin").is_test) {
        allocateGroupWidthsWithCensus(
            n,
            cap,
            base_ms,
            gs.cost.row_ms,
            min_rows_slot[0..n],
            max_rows_slot[0..n],
            prob_slices[0..n],
            desired_rows[0..n],
            &alloc_census,
        );
    }

    // Order slots descending by `(desired_rows, first_draft_prob)` so `groups` matches the descending order recorded
    // in `hy4_plan.recordJoinedGroups`.
    var perm: [max_rows]usize = undefined;
    for (0..n) |i| perm[i] = i;
    var i_sort: usize = 1;
    while (i_sort < n) : (i_sort += 1) {
        const key = perm[i_sort];
        const key_w = desired_rows[key];
        const key_p: f32 = if (prob_slices[key].len > 0) prob_slices[key][0] else 0.0;
        var j_sort = i_sort;
        while (j_sort > 0) : (j_sort -= 1) {
            const prev = perm[j_sort - 1];
            const prev_w = desired_rows[prev];
            const prev_p: f32 = if (prob_slices[prev].len > 0) prob_slices[prev][0] else 0.0;
            if (prev_w > key_w or (prev_w == key_w and prev_p >= key_p)) break;
            perm[j_sort] = prev;
        }
        perm[j_sort] = key;
    }

    var sorted_reqs: [max_rows]*hy4_model.Request = undefined;
    var sorted_w: [max_rows]u16 = undefined;
    for (0..n) |k| {
        sorted_reqs[k] = reqs[perm[k]];
        sorted_w[k] = @intCast(desired_rows[perm[k]]);
    }

    // If confidence pruning kept every slot at 1 row, run a plain joined tick (no verify marks or rollbacks).
    if (sorted_w[0] < 2) {
        const res = try plainBatchedForwardTimed(sch, allocator, xfm, batch.*, next_tokens, ctxs, !@import("builtin").is_test and !any_forced, draft_ms, epoch_moved or anyEpochMoved(batch.*));
        recordGroupPlainPostDraft(batch.*, slot_draft_idx[0..n], max_rows_slot[0..n], desired_rows[0..n], &alloc_census, batch_draft_ns + res.plain_ns, false);
        return res.out;
    }

    var final_w: [max_rows]u16 = sorted_w;
    if (use_narrow) {
        var allowed: [hy4_plan.max_group_templates]bool = @splat(true);
        const allow_plain = !@import("builtin").is_test and !any_forced;
        if (pickPlannedTemplate(
            n,
            narrow_templates[0..n_narrow_tpl],
            allowed[0..n_narrow_tpl],
            perm[0..n],
            min_rows_slot[0..n],
            max_rows_slot[0..n],
            prob_slices[0..n],
            base_ms,
            gs.cost.row_ms,
            allow_plain,
        )) |best_ti| {
            @memcpy(final_w[0..n], narrow_templates[best_ti][0..n]);
        } else {
            if (any_forced or @import("builtin").is_test) noteGroupsRefused(sorted_w[0..n]);
            const no_template_fit = !allow_plain or pickPlannedTemplate(
                n,
                narrow_templates[0..n_narrow_tpl],
                allowed[0..n_narrow_tpl],
                perm[0..n],
                min_rows_slot[0..n],
                max_rows_slot[0..n],
                prob_slices[0..n],
                base_ms,
                gs.cost.row_ms,
                false,
            ) == null;
            const res = try plainBatchedForwardTimed(sch, allocator, xfm, batch.*, next_tokens, ctxs, allow_plain, draft_ms, epoch_moved or anyEpochMoved(batch.*));
            recordGroupPlainPostDraft(batch.*, slot_draft_idx[0..n], max_rows_slot[0..n], desired_rows[0..n], &alloc_census, batch_draft_ns + res.plain_ns, no_template_fit);
            return res.out;
        }
    }

    if (@import("builtin").is_test) {
        hy4_state.joined_ticks_for_test += 1;
        knobs.group_ticks_for_test += 1;
    }
    if (!@import("builtin").is_test and !gs.dfly_logged) {
        gs.dfly_logged = true;
        @import("../log.zig").info("[hy4-groups] grouped DFly2 engaged: {d} slots (widths {any})\n", .{ n, final_w[0..n] });
    }

    var ids_perm: [max_rows][hy4_drafter.max_rows]u32 = undefined;
    var groups: [max_rows]hy4_model.Model.Group = undefined;
    var opened_ctxs: [max_rows]?*ForwardCtx = @splat(null);
    var rollback_reset = false;
    errdefer unwindGroupForwardOnError(xfm, m, ctxs, reqs[0..n], opened_ctxs[0..n], rollback_reset);

    var total_rows: usize = 0;
    for (0..n) |k| {
        const orig = perm[k];
        const w_k: usize = final_w[k];
        if (w_k >= 2) {
            const di = slot_draft_idx[orig].?;
            @memcpy(ids_perm[k][0..w_k], draft_out[di].ids[0..w_k]);
            try hy4_drafter.beginGroupVerify(xfm, ctxs[orig], ids_perm[k][0..w_k]);
            opened_ctxs[orig] = ctxs[orig];
        } else {
            ids_perm[k][0] = next_tokens[orig];
        }
        groups[k] = .{ .request = reqs[orig], .ids = ids_perm[k][0..w_k] };
        total_rows += w_k;
    }

    const GemmScope = @import("sushi_exl3").linear.GemmScope;
    var timer = @import("../io_util.zig").Stopwatch.init(sch.io);
    var narrow: hy4_plan.ArenaHost.NarrowGuard = if (use_narrow) try hy4_plan.beginJoinedGroups(m, groups[0..n]) else .{};
    defer narrow.deinit();
    var views_perm: [max_rows]mlx.mlx_array = @splat(mlx.mlx_array_new());
    errdefer {
        for (views_perm[0..n]) |v| _ = mlx.mlx_array_free(v);
    }
    {
        const scope = try GemmScope.begin();
        defer scope.end();
        if (xfm.expert_stream) |engine| engine.beginForward();
        // Mark before `extendGroups` so a partial failure mid-forward still resets every touched request.
        rollback_reset = true;
        const joined = blk: {
            const push_nax = if (batchAllowsLmHeadNax(m, batch.*, total_rows)) m.pushRowsLmHeadNax(true) else null;
            defer if (push_nax) |p| p.end();
            defer if (xfm.expert_stream) |engine| engine.finishForward(total_rows);
            break :blk try m.extendGroups(groups[0..n]);
        };
        defer _ = mlx.mlx_array_free(joined);
        var start: usize = 0;
        for (groups[0..n], 0..) |g, k| {
            const w_k: usize = final_w[k];
            views_perm[k] = try hy4_model.writeGroupBlock(g.request, joined, @intCast(start), @intCast(start + w_k), m.logits_rows, xfm.s);
            start += w_k;
        }
    }
    if (use_narrow) try hy4_plan.endJoinedGroups(&narrow, groups[0..n]);

    // Map permuted slot outputs back to original slot indices so `batch.*` and `out` preserve slot order.
    var inv_perm: [max_rows]usize = undefined;
    for (0..n) |k| inv_perm[perm[k]] = k;

    // Phase 1: sample ALL verifying slots' verdicts in one GPU wait before running any `keepRows` GPU rollback, so
    // slot i+1's verdict never stalls behind slot i's rollback and a mid-group failure drops & resets every open mark
    // before publishing.
    var verify_orig: [max_rows]usize = undefined;
    var verify_k: [max_rows]usize = undefined;
    var verify_cut: [max_rows]usize = undefined;
    var verify_heads: [max_rows]mlx.mlx_array = @splat(mlx.mlx_array_new());
    defer for (verify_heads) |h| if (h.ctx != null) {
        _ = mlx.mlx_array_free(h);
    };
    var verify_logits: [max_rows]mlx.mlx_array = undefined;
    var verify_ids: [max_rows][]const u32 = undefined;
    var verify_verdicts: [max_rows]hy4_drafter.rounds.Verdict = undefined;
    var n_verifying: usize = 0;
    for (batch.*, 0..) |slot, orig| {
        const k = inv_perm[orig];
        const w_k: usize = final_w[k];
        if (w_k < 2) continue;
        const gen = if (slot.legacy_gen) |*g| g else return error.Hy4NoGenerator;
        // The think-room cut is the serial round's alone: `groupEligible` excludes a think bound and a forced call.
        const cut = hy4_drafter.rounds.roundRows(gen, ids_perm[k][0..w_k], w_k);
        if (cut < w_k) {
            const vocab = mlx.getShape(views_perm[k])[2];
            try mlx.check(mlx.mlx_slice(&verify_heads[n_verifying], views_perm[k], &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(cut), vocab }, 3, &[_]c_int{ 1, 1, 1 }, 3, xfm.s));
            verify_logits[n_verifying] = verify_heads[n_verifying];
        } else {
            verify_logits[n_verifying] = views_perm[k];
        }
        verify_orig[n_verifying] = orig;
        verify_k[n_verifying] = k;
        verify_cut[n_verifying] = cut;
        verify_ids[n_verifying] = ids_perm[k][0..cut];
        n_verifying += 1;
    }
    const planned = if (m.plans) |p| p.sample.planned else false;
    try evalGroupVerdicts(
        xfm,
        batch.*,
        verify_orig[0..n_verifying],
        verify_logits[0..n_verifying],
        verify_ids[0..n_verifying],
        planned,
        verify_verdicts[0..n_verifying],
    );
    const verify_ns: u64 = timer.read();

    // Pre-allocate plain logits array before Phase 2 cuts so OOM rolls back cleanly while verify marks are still open.
    const n_plain = n - n_verifying;
    const out = try allocator.alloc(mlx.mlx_array, n_plain);
    errdefer allocator.free(out);

    // Phase 2: cut back every verifying slot's state back-to-back so GPU pipelines all `keepRows` rollbacks together.
    for (0..n_verifying) |vi| {
        const orig = verify_orig[vi];
        try hy4_drafter.finishGroupVerify(xfm, ctxs[orig], verify_verdicts[vi].accepted);
        opened_ctxs[orig] = null;
    }
    const finish_ns: u64 = timer.read();
    // Snapshot epoch_moved AFTER the timed forward/eval and BEFORE the compaction loop below overwrites `batch.*`.
    const post_epoch_moved = epoch_moved or anyEpochMoved(batch.*);

    // Phase 3: commit all verifying verdicts before any irreversible publish or `batch.*` compaction,
    // so an OOM mid-loop never leaves half-published slots or duplicated batch pointers.

    var committed_results: [max_rows]@import("../generate.zig").Generator.DrafterStepResult = undefined;
    var committed_confs: [max_rows][]const f32 = undefined;
    var n_committed: usize = 0;
    errdefer for (committed_results[0..n_committed]) |r| allocator.free(r.tokens);
    for (0..n_verifying) |vi| {
        const orig = verify_orig[vi];
        const k = verify_k[vi];
        const cut = verify_cut[vi];
        const gen = if (batch.*[orig].legacy_gen) |*g| g else return error.Hy4NoGenerator;
        const di = slot_draft_idx[orig].?;
        const b = &draft_out[di];
        const conf_slice = b.conf[0..@min(cut -| 1, b.conf.len)];
        committed_confs[vi] = conf_slice;
        committed_results[vi] = try hy4_drafter.rounds.commitVerdict(gen, allocator, ids_perm[k][0..cut], conf_slice, verify_verdicts[vi], batch_draft_ns, finish_ns);
        n_committed = vi + 1;
    }

    // All fallible work is done; now publish accepted blocks and compact plain slots infallibly.
    var total_tokens: u32 = 0;
    var kept: usize = 0;
    var vi_cur: usize = 0;
    for (batch.*, 0..) |slot, orig| {
        const k = inv_perm[orig];
        const w_k: usize = final_w[k];
        const req = reqs[orig];
        if (slot.legacy_gen) |*gen| {
            recordGroupSlotCensus(
                gen,
                slot_draft_idx[orig],
                max_rows_slot[orig],
                desired_rows[orig],
                w_k,
                prob_slices[orig],
                alloc_census.refused_drafts[orig],
                alloc_census.refused_exp_tok[orig],
                alloc_census.cap_blocked_first_draft[orig],
                batch_draft_ns + finish_ns,
            );
        }
        if (w_k < 2) {
            out[kept] = views_perm[k];
            views_perm[k] = mlx.mlx_array_new();
            batch.*[kept] = slot;
            kept += 1;
            ctxs[orig].cache.step = req.pos;
            total_tokens += 1;
        } else {
            const gen = &slot.legacy_gen.?;
            if (!@import("../sampler.zig").isGreedyTemperature(gen.sampling.temperature)) gen.sampling.draw +%= verify_verdicts[vi_cur].accepted + 1;
            const result = committed_results[vi_cur];
            const conf_slice = committed_confs[vi_cur];
            vi_cur += 1;
            if (comptime !@import("builtin").is_test) if (conf_slice.len > 0) {
                gs.calib.observeRound(conf_slice, @intCast(conf_slice.len), @intCast(result.accepted_tokens));
            };
            total_tokens += @intCast(result.tokens.len);
            @import("../scheduler.zig").publishSpeculativeBlock(sch, slot, gen, result.tokens);
            allocator.free(result.tokens);
            _ = mlx.mlx_array_free(views_perm[k]);
            views_perm[k] = mlx.mlx_array_new();
        }
    }
    if (comptime !@import("builtin").is_test) {
        const verify_only_ms: f64 = @as(f64, @floatFromInt(verify_ns)) / 1e6;
        const finish_overhead_ms: f64 = @max(0.0, @as(f64, @floatFromInt(finish_ns -| verify_ns)) / 1e6);
        if (kept == 0) {
            observeGroupVerify(&gs.cost, &gs.gates[n], n, total_rows, draft_ms, verify_only_ms, finish_overhead_ms, total_tokens, any_forced, post_epoch_moved);
        } else {
            gs.pending_tick_obs = .{ .verify = .{
                .n = n,
                .total_rows = total_rows,
                .draft_ms = draft_ms,
                .verify_only_ms = verify_only_ms,
                .finish_overhead_ms = finish_overhead_ms,
                .pre_ns = batch_draft_ns + finish_ns,
                .total_tokens = total_tokens,
                .any_forced = any_forced,
                .epoch_moved = post_epoch_moved,
            } };
        }
    }
    batch.* = batch.*[0..kept];
    return out;
}

/// Encodes all verifying slots' verdicts lazily inside at most ONE `cooler.beginSample` scope, waits ONCE via
/// `mlx_eval`, reads all verdicts, frees every `LazyVerdict` (releasing narrow-arena allocations) before `run.end()`,
/// and aborts `run` cleanly after `LazyVerdict` teardown on any error.
pub fn evalGroupVerdicts(
    xfm: *Trunk,
    batch: []const *Slot,
    verify_slot_idx: []const usize,
    verify_logits: []const mlx.mlx_array,
    verify_ids: []const []const u32,
    planned: bool,
    verdicts_out: []@import("hy4_drafter.zig").rounds.Verdict,
) !void {
    const hy4_drafter = @import("hy4_drafter.zig");
    const sampler = @import("../sampler.zig");
    const cooler = @import("../arch/cooler.zig");
    const n_verifying = verify_slot_idx.len;
    if (n_verifying == 0) return;
    if (n_verifying > max_rows or verify_logits.len < n_verifying or verify_ids.len < n_verifying or verdicts_out.len < n_verifying) {
        return error.Hy4RowsWidth;
    }

    const run: cooler.Sample = if (planned) blk: {
        var verifying_rows: usize = 0;
        var any_sampled = false;
        var any_suppress = false;
        for (verify_slot_idx, 0..) |si, vi| {
            if (verify_ids[vi].len == 0) return error.Hy4RowsWidth;
            const gen = &batch[si].legacy_gen.?;
            verifying_rows += verify_ids[vi].len;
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
        var lvs: [max_rows]hy4_drafter.rounds.LazyVerdict = @splat(.{});
        var lv_made: usize = 0;
        defer for (lvs[0..lv_made]) |*lv| lv.deinit();
        var lazy_arrs: [max_rows]mlx.mlx_array = undefined;
        for (verify_slot_idx, 0..) |si, vi| {
            if (verify_ids[vi].len == 0) return error.Hy4RowsWidth;
            const gen = &batch[si].legacy_gen.?;
            lvs[vi] = try hy4_drafter.rounds.verdictBegin(hy4_drafter.rounds.verdictInFor(gen, verify_logits[vi], verify_ids[vi], null));
            lv_made = vi + 1;
            lazy_arrs[vi] = lvs[vi].lazy();
        }
        const eval_vec = mlx.mlx_vector_array_new_data(&lazy_arrs, n_verifying);
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        try mlx.check(mlx.mlx_eval(eval_vec));
        for (0..n_verifying) |vi| {
            verdicts_out[vi] = try lvs[vi].read(verify_ids[vi][1..]);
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

fn slotMaxDrafts(gen: *const Generator, block_drafts: u32, cap: usize, n: usize) usize {
    const verify_drafts_max: usize = @as(usize, @intCast(@import("hy4_forward.zig").verify_rows_max)) - 1;
    const rem = gen.max_tokens -| gen.completion_tokens;
    var max_d: usize = @min(@min(@as(usize, block_drafts), verify_drafts_max), @min(cap -| n, rem -| 1));
    switch (gen.drafter_diag) {
        .rows => |r| max_d = @min(max_d, r -| 1),
        .off, .log => {
            max_d = @min(max_d, gen.drafter_policy.range.max_rows -| 1);
            if (gen.drafter_policy.draftLimit()) |lim| max_d = @min(max_d, lim);
        },
        .sweep => {},
    }
    return max_d;
}

fn groupDraftPlanWidth(block_drafts: u32, cap: usize, nd: usize, max_needed_d: usize) usize {
    const hy4_plan = @import("hy4_plan.zig");
    const block: usize = @intCast(block_drafts);
    const plan_w: usize = if (nd >= 2) hy4_plan.groupDraftWidth(block, cap, nd) else block;
    return @min(plan_w, max_needed_d);
}

fn slotWantsGroupDraft(gen: *const Generator) bool {
    const hy4_drafter = @import("hy4_drafter.zig");
    if (!hy4_drafter.groupEligible(gen)) return false;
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
    recordGroupPlainBatchChecked(batch, null, null, plain_ns, reason);
}

fn recordGroupPlainBatchChecked(
    batch: []const *Slot,
    m_opt: ?*const hy4_model.Model,
    ctxs_opt: ?[]const *ForwardCtx,
    plain_ns: u64,
    reason: PlainReason,
) void {
    for (batch, 0..) |slot, i| {
        const gen = if (slot.legacy_gen) |*g| g else continue;
        if (!gen.drafter_on) continue;
        const has_handover = if (m_opt) |m| blk: {
            if (!m.keep_hidden) break :blk false;
            const req = hy4_state.requestOf(ctxs_opt.?[i]) orelse break :blk false;
            break :blk m.hasHandover(req);
        } else true;
        const slot_reason: PlainReason = if (!slotWantsGroupDraft(gen) or !has_handover) .ineligible else reason;
        recordGroupPlainSlot(gen, plain_ns, slot_reason);
    }
}

fn recordGroupSlotCensus(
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
            surv *= unitProb(@floatCast(probs[j]));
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
        recordGroupPlainSlot(gen, plain_ns, classifyGroupPlain(draft_idx, slot_max_rows, cap_blocked));
    }
}

fn recordGroupPlainPostDraft(
    batch: []const *Slot,
    slot_draft_idx: []const ?usize,
    max_rows_slot: []const usize,
    desired_rows: []const usize,
    census: *const AllocCensus,
    total_ns: u64,
    template_cap_blocked: bool,
) void {
    for (batch, 0..) |slot, i| {
        const gen = if (slot.legacy_gen) |*g| g else continue;
        if (!gen.drafter_on) continue;
        gen.drafter_stats.group_refused_drafts += census.refused_drafts[i];
        gen.drafter_stats.group_refused_exp_tok += census.refused_exp_tok[i];
        const cap_blocked = census.cap_blocked_first_draft[i] or (template_cap_blocked and desired_rows[i] >= 2);
        recordGroupPlainSlot(gen, total_ns, classifyGroupPlain(slot_draft_idx[i], max_rows_slot[i], cap_blocked));
    }
}

fn estimatedPlainNs(gs: *const GroupSched, n: usize) u64 {
    const ms = gs.cost.plainAt(n);
    return if (std.math.isFinite(ms) and ms > 0) @intFromFloat(ms * 1e6) else 0;
}

fn anyEpochMoved(batch: []const *Slot) bool {
    for (batch) |slot| {
        if (slot.legacy_gen) |*g| if (g.epoch_moved) return true;
    }
    return false;
}

fn allSlotsUnseededNonGreedy(batch: []const *Slot) bool {
    const sampler = @import("../sampler.zig");
    if (batch.len == 0) return false;
    for (batch) |slot| {
        const sp = if (slot.legacy_gen) |*gen| gen.sampling else slot.sampling;
        if (sampler.isGreedyTemperature(sp.temperature) or sp.seed != null) return false;
        if (sp.top_k == 1 or !(sp.top_p > 0.0) or !(sp.min_p < 1.0)) return false;
    }
    return true;
}

fn batchAllowsLmHeadNax(m: *const hy4_model.Model, batch: []const *Slot, total_rows: usize) bool {
    const exl3 = @import("sushi_exl3");
    if (m.lm_head_stq == null or !exl3.kernels.gemmNaxOn()) return false;
    if (total_rows <= @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX))) return false;
    return allSlotsUnseededNonGreedy(batch);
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
    if (!any_forced and total_tokens > 0) {
        gate.observeRound(draft_ms + verify_only_ms + finish_overhead_ms, total_tokens);
    }
}

fn observeGroupPlain(
    cost: *GroupCost,
    gate: *@import("../spec_cost_gate.zig").Gate,
    first_fresh: *f64,
    n: usize,
    ms: f64,
    round_draft_ms: ?f64,
    epoch_moved: bool,
) void {
    if (epoch_moved) return;
    cost.observePlain(n, ms);
    if (round_draft_ms) |draft_ms| {
        first_fresh.* = 0;
        gate.observeRound(draft_ms + ms, @intCast(n));
    } else {
        const was_plain = gate.mode == .plain;
        if (!was_plain) first_fresh.* = 0;
        const per_tok = ms / @as(f64, @floatFromInt(n));
        gate.observePlainBatch(per_tok, @intCast(n));
        // Mirror `drafter_rows.Policy.reprice`: skip tick 1 (follows a round), capture ticks 2 and 3, and cleanly
        // replace stale empty-KV `serial_ms` once per `.plain` episode instead of leaving an 0.8/0.2 stale EMA.
        if (was_plain and gate.mode == .plain and n > 0) {
            if (gate.plain_tokens == 2 * n) {
                first_fresh.* = per_tok;
            } else if (gate.plain_tokens == 3 * n and first_fresh.* > 0) {
                gate.reprice((first_fresh.* + per_tok) / 2.0);
                first_fresh.* = 0;
            }
        } else {
            first_fresh.* = 0;
        }
    }
}

const PendingTickObs = union(enum) {
    plain: struct {
        n: usize,
        round_draft_ms: ?f64,
        epoch_moved: bool,
    },
    verify: struct {
        n: usize,
        total_rows: usize,
        draft_ms: f64,
        verify_only_ms: f64,
        finish_overhead_ms: f64,
        pre_ns: u64,
        total_tokens: u32,
        any_forced: bool,
        epoch_moved: bool,
    },
};

pub const GroupSched = struct {
    inited: bool = false,
    gates: [max_rows + 1]@import("../spec_cost_gate.zig").Gate = initGroupGates(),
    gate_sig: [max_rows + 1]u64 = @splat(0),
    cost: GroupCost = .{},
    // Match `drafter_rows.identityCalibration`: 30 pseudo-counts per bin prevent 1-2 prose misses from pushing
    // calibrated confidence below the gain cutoff and starving a bin from recovering.
    calib: @import("../dflash_policy.zig").Calibration = .{ .identity_prior = true, .seen = @splat(30) },
    reprice_first: [max_rows + 1]f64 = @splat(0),
    dfly_logged: bool = false,
    pending_tick_obs: ?PendingTickObs = null,

    pub fn ensure(self: *GroupSched, resident: bool) void {
        if (self.inited) return;
        self.inited = true;
        self.gates = initGroupGates();
        self.gate_sig = @splat(0);
        self.cost = GroupCost.forLoad(resident);
        self.calib = .{ .identity_prior = true, .seen = @splat(30) };
        self.reprice_first = @splat(0);
        self.dfly_logged = false;
        self.pending_tick_obs = null;
    }
};

pub fn observeBatchedTick(xfm: *Trunk, tick_ns: u64) void {
    const gs = &xfm.arch_state.hy4flash.group_sched;
    const obs = gs.pending_tick_obs orelse return;
    gs.pending_tick_obs = null;
    if (comptime @import("builtin").is_test) return;
    switch (obs) {
        .plain => |p| {
            const ms_total: f64 = @as(f64, @floatFromInt(tick_ns)) / 1e6;
            const plain_only_ms: f64 = if (p.round_draft_ms) |d| @max(0.1, ms_total - d) else ms_total;
            observeGroupPlain(&gs.cost, &gs.gates[p.n], &gs.reprice_first[p.n], p.n, plain_only_ms, p.round_draft_ms, p.epoch_moved);
        },
        .verify => |v| {
            const post_ms: f64 = @max(0.0, @as(f64, @floatFromInt(tick_ns -| v.pre_ns)) / 1e6);
            observeGroupVerify(&gs.cost, &gs.gates[v.n], v.n, v.total_rows, v.draft_ms, v.verify_only_ms, v.finish_overhead_ms + post_ms, v.total_tokens, v.any_forced, v.epoch_moved);
        },
    }
}

fn initGroupGates() [max_rows + 1]@import("../spec_cost_gate.zig").Gate {
    var gates: [max_rows + 1]@import("../spec_cost_gate.zig").Gate = @splat(.{});
    for (&gates, 0..) |*g, n| {
        g.reprobe_scale = @max(@as(u32, 1), @as(u32, @intCast(n)));
    }
    return gates;
}

fn dropVerify(xfm: *Trunk, ctx: *ForwardCtx, reset: bool) void {
    const m = xfm.arch_state.hy4flash.model orelse return;
    const r = hy4_state.requestOf(ctx) orelse return;
    const lent = m.lend(r);
    defer lent.end();
    @import("hy4_state.zig").dropVerifyReq(m, r, reset);
    if (reset) ctx.cache.step = 0;
}

/// Drops every verify mark still open on `groupForward` failure and, once `extendGroups` has touched state
/// (`rollback_reset`), resets every slot in the batch uniformly (including verifying slots whose mark was already
/// closed by `finishGroupVerify` or whose state is desynced).
fn unwindGroupForwardOnError(
    xfm: *Trunk,
    m: *hy4_model.Model,
    ctxs: []const *ForwardCtx,
    reqs: []const *hy4_model.Request,
    opened_ctxs: []const ?*ForwardCtx,
    rollback_reset: bool,
) void {
    for (ctxs, reqs, opened_ctxs) |ctx, req, maybe_ctx| {
        const had_verify = req.verify != null;
        if (maybe_ctx) |open_ctx| dropVerify(xfm, open_ctx, rollback_reset);
        if (rollback_reset and (maybe_ctx == null or !had_verify or req.pos != ctx.cache.step)) {
            const lent = m.lend(req);
            defer lent.end();
            m.reset();
            ctx.cache.step = 0;
        }
    }
}

fn resetPlainBatchedOnError(m: *hy4_model.Model, ctxs: []const *ForwardCtx, segs: []const hy4_model.Model.Seg) void {
    for (ctxs, segs) |ctx, sg| {
        const lent = m.lend(sg.request);
        defer lent.end();
        m.reset();
        ctx.cache.step = 0;
    }
}

const PlainForwardResult = struct {
    out: []mlx.mlx_array,
    plain_ns: u64,
};

fn plainBatchedForwardTimed(
    sch: *Scheduler,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: []const *Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    observe_plain_gate: bool,
    round_draft_ms: ?f64,
    epoch_moved: bool,
) !PlainForwardResult {
    _ = sch;
    const m = xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
    var segs: [max_rows]hy4_model.Model.Seg = undefined;
    if (ctxs.len > @as(usize, @intCast(@import("hy4_forward.zig").joinedRowsMax()))) return error.Hy4RowsWidth;
    for (ctxs, next_tokens, 0..) |ctx, t, i| {
        segs[i] = .{ .request = hy4_state.requestOf(ctx) orelse return error.Hy4NoRequest, .id = t };
    }
    if (@import("builtin").is_test) hy4_state.joined_ticks_for_test += 1;
    const observe = observe_plain_gate and !epoch_moved;
    if (m.plans != null) {
        const hy4_plan = @import("hy4_plan.zig");
        const GemmScope = @import("sushi_exl3").linear.GemmScope;
        var extended = false;
        errdefer if (extended) resetPlainBatchedOnError(m, ctxs, segs[0..ctxs.len]);
        var narrow = try hy4_plan.beginJoined(m, segs[0..ctxs.len]);
        defer narrow.deinit();
        const out = blk: {
            const scope = try GemmScope.begin();
            defer scope.end();
            if (xfm.expert_stream) |engine| engine.beginForward();
            extended = true;
            const joined = blk_j: {
                const push_nax = if (batchAllowsLmHeadNax(m, batch, ctxs.len)) m.pushRowsLmHeadNax(true) else null;
                defer if (push_nax) |p| p.end();
                defer if (xfm.expert_stream) |engine| engine.finishForward(ctxs.len);
                break :blk_j try m.extendRows(segs[0..ctxs.len]);
            };
            defer _ = mlx.mlx_array_free(joined);
            break :blk try rowsIntoRequests(allocator, joined, segs[0..ctxs.len], m.logits_rows, xfm.s);
        };
        errdefer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            allocator.free(out);
        }
        try hy4_plan.endJoined(&narrow, segs[0..ctxs.len]);
        const gs = &xfm.arch_state.hy4flash.group_sched;
        const plain_ns = estimatedPlainNs(gs, ctxs.len);
        if (observe) {
            if (comptime !@import("builtin").is_test) {
                gs.pending_tick_obs = .{ .plain = .{
                    .n = ctxs.len,
                    .round_draft_ms = round_draft_ms,
                    .epoch_moved = epoch_moved or anyEpochMoved(batch),
                } };
            }
        }
        for (ctxs, segs[0..ctxs.len]) |ctx, sg| ctx.cache.step = sg.request.pos;
        return .{ .out = out, .plain_ns = plain_ns };
    }
    var extended = false;
    errdefer if (extended) resetPlainBatchedOnError(m, ctxs, segs[0..ctxs.len]);
    if (xfm.expert_stream) |engine| engine.beginForward();
    defer if (xfm.expert_stream) |engine| engine.finishForward(ctxs.len);
    extended = true;
    const joined = blk_j: {
        const push_nax = if (batchAllowsLmHeadNax(m, batch, ctxs.len)) m.pushRowsLmHeadNax(true) else null;
        defer if (push_nax) |p| p.end();
        break :blk_j try m.extendRows(segs[0..ctxs.len]);
    };
    defer _ = mlx.mlx_array_free(joined);
    const gs = &xfm.arch_state.hy4flash.group_sched;
    const plain_ns = estimatedPlainNs(gs, ctxs.len);
    if (observe) {
        if (comptime !@import("builtin").is_test) {
            gs.pending_tick_obs = .{ .plain = .{
                .n = ctxs.len,
                .round_draft_ms = round_draft_ms,
                .epoch_moved = epoch_moved or anyEpochMoved(batch),
            } };
        }
    }
    const out = try rowsOf(allocator, joined, ctxs.len, xfm.s);
    for (ctxs, segs[0..ctxs.len]) |ctx, sg| ctx.cache.step = sg.request.pos;
    return .{ .out = out, .plain_ns = plain_ns };
}

fn plainBatchedForward(
    sch: *Scheduler,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: []const *Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    observe_plain_gate: bool,
    round_draft_ms: ?f64,
    epoch_moved: bool,
    reason: PlainReason,
) ![]mlx.mlx_array {
    const res = try plainBatchedForwardTimed(sch, allocator, xfm, batch, next_tokens, ctxs, observe_plain_gate, round_draft_ms, epoch_moved);
    if (xfm.arch_state.hy4flash.drafter != null and reason != .none) {
        const m = xfm.arch_state.hy4flash.model;
        recordGroupPlainBatchChecked(batch, m, ctxs, res.plain_ns, reason);
    }
    return res.out;
}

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
    const m = xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
    const gs = &xfm.arch_state.hy4flash.group_sched;
    gs.ensure(xfm.config.expert_resident);
    gs.pending_tick_obs = null;
    const n = ctxs.len;
    if (n < joined_rows_min or n > max_rows) return error.Hy4RowsWidth;
    const epoch_moved = anyEpochMoved(batch.*);
    const groups_allowed = xfm.arch_state.hy4flash.drafter != null and (!@import("builtin").is_test or knobs.groups_on_for_test);
    if (groups_allowed and groupable(m, batch.*, ctxs)) {
        const cap: usize = joinedCap(xfm, m);
        const budget = groupBudget(@intCast(m.config.dfly.draft), cap, n);
        if (budget >= 2) {
            if (comptime !@import("builtin").is_test) {
                const sig = batchSignature(ctxs);
                if (sig != gs.gate_sig[n]) {
                    gs.gate_sig[n] = sig;
                    if (gs.gates[n].mode == .plain) {
                        gs.gates[n].mode = .rounds;
                        gs.gates[n].window = 0;
                        gs.gates[n].ms = 0;
                        gs.gates[n].tokens = 0;
                        gs.gates[n].strike = false;
                        gs.gates[n].trial = false;
                        gs.gates[n].plain_tokens = 0;
                        gs.reprice_first[n] = 0;
                    }
                }
            }
            var any_forced = false;
            for (batch.*, ctxs) |slot, ctx| {
                const g = if (slot.legacy_gen) |*gen| gen else continue;
                const req = hy4_state.requestOf(ctx) orelse continue;
                if (m.keep_hidden and m.hasHandover(req) and slotWantsGroupDraft(g) and
                    (g.drafter_policy.range.min_rows > 1 or g.drafter_diag == .rows or g.drafter_diag == .sweep))
                {
                    any_forced = true;
                    break;
                }
            }
            if (!@import("builtin").is_test and !any_forced and gs.gates[n].next() == .plain) {
                return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, true, null, epoch_moved, .gate);
            }
            return groupForward(sch, allocator, xfm, batch, next_tokens, ctxs);
        }
    }
    const fallback_reason: PlainReason = if (!groups_allowed)
        .none
    else if (!groupable(m, batch.*, ctxs) or m.config.dfly.draft == 0)
        .ineligible
    else
        .cap;
    return plainBatchedForward(sch, allocator, xfm, batch.*, next_tokens, ctxs, false, null, epoch_moved, fallback_reason);
}

fn rowsIntoRequests(allocator: std.mem.Allocator, joined: mlx.mlx_array, segs: []const hy4_model.Model.Seg, block_rows: c_int, s: mlx.mlx_stream) ![]mlx.mlx_array {
    const out = try allocator.alloc(mlx.mlx_array, segs.len);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |o| _ = mlx.mlx_array_free(o);
        allocator.free(out);
    }
    const vocab: c_int = mlx.getShape(joined)[1];
    for (segs, 0..) |sg, i| {
        const start = [2]c_int{ @intCast(i), 0 };
        const stop = [2]c_int{ @intCast(i + 1), vocab };
        const step = [2]c_int{ 1, 1 };
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_slice(&row, joined, &start, 2, &stop, 2, &step, 2, s));
        const turn = try hy4_model.pickSolePair(&sg.request.logits_fixed, &sg.request.logits_turn, s);
        const block = &sg.request.logits_fixed[turn];
        try hy4_model.writeFixed(block, row, &.{ block_rows, vocab }, s);
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, block.*.?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
        out[i] = mlx.mlx_array_new();
        made = i + 1;
        const shape = [3]c_int{ 1, 1, vocab };
        try mlx.check(mlx.mlx_reshape(&out[i], view, &shape, 3, s));
    }
    return out;
}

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

pub fn cancelledNeedsCheckpoints() bool {
    return true;
}

/// A lookup restores into the model's own request state (`hy4_prefix`), reserved first at the request's end
/// (`hy4_prefix.reserveRequest`), so a restore into it asks for no buffer. A served request first takes the seat its
/// prompt continues (`hy4_prefix.seatRequest`), whose parked state the lookup then rolls back in place.
pub fn restoreTarget(slot: *@import("../scheduler.zig").Slot, xfm: *@import("../trunk.zig").Trunk) ?@import("../arch/sched.zig").RestoreTarget {
    const m = xfm.arch_state.hy4flash.model orelse return null;
    if (m.serves_requests) {
        std.debug.assert(m.bound == null);
        if (slotRequest(slot)) |r| if (slot.model.prefix_cache) |*hc| {
            const rule: @import("../prefix_cache.zig").MediaRule = .{ .vision_key = slot.vision_key, .media_start = slot.media_start, .chain = slot.media_chain };
            hy4_prefix.seatRequest(hc, m, r, slot.cache.config, slot.full_prompt, slot.has_tools, rule.limits(), slot.request_id);
        };
        _ = m.lendFor(slotRequest(slot));
    }
    {
        const had = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had);
        reserveSlot(m, slot, xfm) catch |e|
            @import("../log.zig").warn("[hy4-prefix] the request's state was not reserved before its lookup ({t}): its restore reserves it req={d}\n", .{ e, slot.request_id });
    }
    return .{ .rec = @import("../arch/prefix.zig").recurrent("hy4flash", m), .log_tag = "[hy4-prefix]" };
}

fn slotEnd(slot: *const @import("../scheduler.zig").Slot, xfm: *const @import("../trunk.zig").Trunk) usize {
    const past_end = @import("../bills.zig").speculativeRowsPastEnd(&xfm.config, .{ .mtp_on = slot.enable_mtp and slot.mtp != null });
    return @intCast(@import("../trunk.zig").KVCache.requestEnd(slot.full_prompt.len, slot.max_tokens, slot.full_prompt.len +| slot.max_tokens, past_end));
}

/// The state the model runs reserved to `slot`'s request (`hy4_prefix.reserveRequest`).
fn reserveSlot(m: *hy4_model.Model, slot: *@import("../scheduler.zig").Slot, xfm: *@import("../trunk.zig").Trunk) !void {
    const past_end = @import("../bills.zig").speculativeRowsPastEnd(&xfm.config, .{ .mtp_on = slot.enable_mtp and slot.mtp != null });
    try hy4_prefix.reserveRequest(m, slot.full_prompt.len, slot.max_tokens, past_end);
}

fn syncAndTrim() void {
    mlx.engine.sync() catch {};
    mlx.engine.trim();
}

/// The restore has reads left that call nothing of the model (`sched.restorePause`): the lend goes, the seat stays.
pub fn restorePause(slot: *@import("../scheduler.zig").Slot, xfm: *@import("../trunk.zig").Trunk) void {
    const m = xfm.arch_state.hy4flash.model orelse return;
    if (!m.serves_requests) return;
    std.debug.assert(m.bound == slotRequest(slot));
    m.unbind(null);
}

pub fn restoreResume(slot: *@import("../scheduler.zig").Slot, xfm: *@import("../trunk.zig").Trunk) void {
    const m = xfm.arch_state.hy4flash.model orelse return;
    if (!m.serves_requests) return;
    std.debug.assert(m.bound == null);
    _ = m.lendFor(slotRequest(slot));
}

pub fn restoreEnd(slot: *@import("../scheduler.zig").Slot, xfm: *@import("../trunk.zig").Trunk) void {
    const m = xfm.arch_state.hy4flash.model orelse return;
    if (m.serves_requests) std.debug.assert(m.bound == slotRequest(slot));
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    var dropped = false;
    if (slot.cache.step == 0) {
        // Cold miss: drop any evicted seat state (or pre-lookup reserve) before `syncParked` lets `.parked` drop it,
        // so evicted multi-GB buffers never survive unbilled into media encode or early cancel.
        if (slot.model.prefix_cache) |*hc| if (hy4_prefix.liveFor(hc, m)) |live| live.clear(m);
        m.reset();
        dropped = true;
    } else {
        // A seat's (or one-row model's) state that stood past this request's end was left to the lookup, which rolled
        // it back: its stores are cut to the request's bill here, before the parked line lets go of them.
        reserveSlot(m, slot, xfm) catch |e| {
            @import("../log.zig").warn("[hy4-prefix] the request's state keeps the reserve its seat parked ({t}): its first forward cuts it\n", .{e});
            const bill = if (slot.ledger) |lg| lg.state() else 0;
            const held = if (m.liveReqConst() catch null) |r| hy4_prefix.requestHeldBytes(r) else 0;
            if ((bill > 0 and held > bill) or m.storesExceed(slotEnd(slot, xfm))) {
                if (slot.model.prefix_cache) |*hc| if (hy4_prefix.liveFor(hc, m)) |live| live.clear(m);
                m.reset();
                slot.cache.step = 0;
                slot.moe_seq_offset = 0;
                dropped = true;
            }
        };
    }
    if (dropped or mlx.engine.poolFree() > 0) syncAndTrim();
    if (m.serves_requests) m.unbind(null);
    // The seat the request took is its own now, so the ledger's parked line lets go of it.
    @import("../static_bill.zig").syncParked(slot.model);
}

/// What a served load parks beside its running requests: the other conversations' seats.
pub fn parkedBesideLive(entry: *@import("../model_registry.zig").LoadedModel) u64 {
    const xfm = @import("../arch/handle.zig").trunk(entry.handle orelse return 0);
    const m = xfm.arch_state.hy4flash.model orelse return 0;
    return if (m.serves_requests) hy4_prefix.parkedBytes(m, null) else 0;
}

/// A served request's end parks what it holds on its seat, before the slot's request is reset (`sched.releaseState`).
/// Unpublished, empty, errored, or open-verify states park nothing and clear any orphan live record.
pub fn parkState(slot: *@import("../scheduler.zig").Slot) void {
    const xfm = @import("../arch/handle.zig").trunk(slot.model.handle orelse return);
    const m = xfm.arch_state.hy4flash.model orelse return;
    const r = slotRequest(slot) orelse return;
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    const seat_idx = r.seat orelse {
        if (!m.serves_requests) return;
        const had_bytes = hy4_prefix.requestHeldBytes(r) > 0;
        r.reset();
        if (had_bytes or mlx.engine.poolFree() > 0) syncAndTrim();
        return;
    };
    const hc = if (slot.model.prefix_cache) |*p| p else {
        const had_bytes = hy4_prefix.requestHeldBytes(r) > 0;
        r.reset();
        m.parkSeat(r);
        if (had_bytes or mlx.engine.poolFree() > 0) syncAndTrim();
        return;
    };
    const live = &hc.arch.hy4flash.recs[seat_idx];
    const reusable = blk: {
        if (slot.error_code != null or r.verify != null or r.marked) break :blk false;
        if (r.pos == 0 or live.tokens.items.len == 0 or live.epoch != r.epoch) break :blk false;
        if (live.version == r.version and r.pos <= live.tokens.items.len) break :blk true;
        const bound = @min(live.tokens.items.len, r.pos);
        for (live.points.items) |*p| if (p.pos <= bound and r.holdsPoint(p)) break :blk true;
        break :blk false;
    };
    if (!reusable) {
        const had_bytes = hy4_prefix.requestHeldBytes(r) > 0;
        {
            const lent = m.lend(r);
            defer lent.end();
            live.clear(m);
            m.reset();
        }
        if (had_bytes or mlx.engine.poolFree() > 0) syncAndTrim();
    }
    m.parkSeat(r);
    const had_logits = r.logits_fixed[0] != null or r.logits_fixed[1] != null;
    if (had_logits) r.freeLogits();
    if (had_logits or mlx.engine.poolFree() > 0) syncAndTrim();
}

/// The request over the model's state finished with `tokens`: the live record's tokens and the tools and media they
/// were computed under, which the next prompt is matched against (`hy4_prefix.rollbackLive`).
pub fn publishLive(sch: *@import("../scheduler.zig").Scheduler, slot: *@import("../scheduler.zig").Slot, hc: *@import("../prefix_cache.zig").HotPrefixCache, tokens: []const u32) void {
    const xfm = @import("../arch/handle.zig").trunk(slot.model.handle orelse return);
    const m = xfm.arch_state.hy4flash.model orelse return;
    const media = @import("../prefix_cache.zig").MediaStamp.of(slot.vision_key, slot.media_start);
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    hc.commit_media_chain = slot.media_chain;
    // A served request with no seat keeps no record: the point behind its reply goes to the SSD tier.
    const live = hy4_prefix.liveFor(hc, m) orelse return hy4_prefix.writeEndPoint(hc, m, &slot.cache, tokens, slot.has_tools, media, slot.restored_disk);
    hy4_prefix.publishLive(hc, m, tokens, slot.has_tools, media);
    // A point only in RAM reaches SSD on the idle flush, if no other request takes the state first.
    if (live.unflushed(if (hc.disk) |*d| d else null)) sch.live_unflushed.store(true, .release);
}

fn entryLedger(entry: *const @import("../model_registry.zig").LoadedModel, xfm: *const Trunk) ?*const @import("../ledger.zig").Ledger {
    if (entry.config) |c| if (c.static_ledger) |l| return l;
    return xfm.config.static_ledger;
}

/// The state the model holds outside its hot cache's entries, which a running request's slot bills (the request's own
/// is the model's): the state, its running points and the live record's (`hy4_prefix.heldBytes`).
pub fn modelStateBytes(slot: *const @import("../scheduler.zig").Slot) u64 {
    const xfm = @import("../arch/handle.zig").trunk(slot.model.handle orelse return 0);
    const m = xfm.arch_state.hy4flash.model orelse return 0;
    // A served slot's request holds its own state (`sched.requestBytes`); the seats are other conversations'.
    if (m.serves_requests) return 0;
    return hy4_prefix.heldBytes(m, if (slot.model.prefix_cache) |*hc| hc else null);
}

/// Admission needs the room of the state the model parks: the live record's points reach SSD and go, and the state
/// is released; the next request starts over or restores from SSD. A served load releases its seats least recently
/// used first until `ask.bytes` went (`hy4_prefix.releaseSeats`).
pub fn releaseParked(entry: *@import("../model_registry.zig").LoadedModel, ask: sched.ParkedAsk) void {
    const xfm = @import("../arch/handle.zig").trunk(entry.handle orelse return);
    const m = xfm.arch_state.hy4flash.model orelse return;
    if (m.serves_requests) {
        const hc = if (entry.prefix_cache) |*p| p else return;
        if (hy4_prefix.releaseSeats(hc, m, ask.bytes, ask.prompt, ask.has_tools, ask.media_limits, ask.kv) > 0) syncAndTrim();
        return;
    }
    // Single-row load with an active request owning the sole state: never reset or release it as parked.
    if (entryLedger(entry, xfm)) |l| if (l.of(.state) > 0) return;
    if (entry.prefix_cache) |*hc| hy4_prefix.releaseLive(hc, m, "admission");
    m.reset();
    syncAndTrim();
}

/// The same with no request on it: what the model keeps for the next one.
pub fn parkedStateBytes(entry: *@import("../model_registry.zig").LoadedModel) u64 {
    const xfm = @import("../arch/handle.zig").trunk(entry.handle orelse return 0);
    const m = xfm.arch_state.hy4flash.model orelse return 0;
    if (!m.serves_requests) {
        if (entryLedger(entry, xfm)) |l| if (l.of(.state) > 0) return 0;
    }
    return hy4_prefix.parkedBytes(m, if (entry.prefix_cache) |*hc| hc else null);
}

test "hy4 rows: a group's rows are its drafts plus one, capped by the joined rows the tick shares" {
    try std.testing.expectEqual(@as(usize, 6), groupBudget(5, 16, 2));
    try std.testing.expectEqual(@as(usize, 5), groupBudget(5, 16, 3));
    try std.testing.expectEqual(@as(usize, 4), groupBudget(5, 16, 4));
    try std.testing.expectEqual(@as(usize, 3), groupBudget(5, 16, 5));
    try std.testing.expectEqual(@as(usize, 2), groupBudget(5, 16, 8));
    try std.testing.expectEqual(@as(usize, 1), groupBudget(5, 16, 16));
    try std.testing.expectEqual(@as(usize, 1), groupBudget(0, 16, 2));
    try std.testing.expectEqual(@as(usize, 1), groupBudget(5, 8, 16));
    try std.testing.expectEqual(@as(usize, 8), groupBudget(20, 64, 4));
    try std.testing.expectEqual(@as(usize, 0), groupBudget(5, 16, 0));
}

test "hy4 rows: a resident Cooler load declares the shared ops' joined rows, its cap and batching, a streamed load one row" {
    const testTrunk = @import("../test_support.zig").testTrunk;
    const want: usize = @intCast(@import("hy4_forward.zig").joinedRowsMax());
    try std.testing.expectEqual(if (@import("sushi_exl3").kernels.gemmNaxOn()) @as(usize, 16) else 8, want);
    var config = model.ModelConfig{ .model_type = "hy_v4_flash" };
    config.expert_resident = true;
    config.cooler.for_test = true;
    const resident = coolerRows(&config);
    try std.testing.expectEqual(want, resident.rows);
    try std.testing.expect(resident.note != null);
    try std.testing.expect(batches(&config));
    try std.testing.expectEqual(@as(?usize, want), rowCap(&config));
    try std.testing.expect(!padsBatch(&config));
    config.cooler.for_test = false;
    try std.testing.expectEqual(want, coolerRows(&config).rows);
    config.expert_resident = false;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&config).rows);
    try std.testing.expect(!batches(&config));
    try std.testing.expectEqual(@as(?usize, null), rowCap(&config));
    // Streamed Cooler load with >= 2 * top_k slots/layer joins min(hwJoinedRowsMax, slots / top_k) rows.
    try std.testing.expectEqual(@as(usize, 1), sched.streamedRowsCap(512, 16, 0, 16));
    try std.testing.expectEqual(@as(usize, 1), sched.streamedRowsCap(512, 16, 31, 16));
    try std.testing.expectEqual(@as(usize, 2), sched.streamedRowsCap(512, 16, 32, 16));
    try std.testing.expectEqual(@as(usize, 8), sched.streamedRowsCap(512, 16, 128, 16));
    try std.testing.expectEqual(@as(usize, 16), sched.streamedRowsCap(512, 16, 256, 16));
    try std.testing.expectEqual(@as(usize, 16), sched.streamedRowsCap(512, 16, 390, 16));
    try std.testing.expectEqual(@as(usize, 1), sched.streamedRowsCap(8, 2, 3, 16));
    try std.testing.expectEqual(@as(usize, 2), sched.streamedRowsCap(8, 2, 4, 16));
    try std.testing.expectEqual(@as(usize, 3), sched.streamedRowsCap(8, 2, 6, 16));
    config.hy4flash = try @import("hy4_config.zig").parseText(@import("hy4_config.zig").release_file);
    config.cooler.for_test = true;
    config.expert_cache_slots = 31;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&config).rows);
    try std.testing.expect(!batches(&config));
    config.expert_cache_slots = 128;
    try std.testing.expectEqual(@min(want, @as(usize, 8)), coolerRows(&config).rows);
    try std.testing.expect(batches(&config));
    try std.testing.expectEqual(@as(?usize, @min(want, @as(usize, 8))), rowCap(&config));
    config.expert_cache_slots = 390;
    try std.testing.expectEqual(want, coolerRows(&config).rows);
    try std.testing.expectEqual(@as(?usize, want), rowCap(&config));
    var xfm = testTrunk("hy_v4_flash");
    var lm: @import("../model_registry.zig").LoadedModel = undefined;
    var slot = sched.testSlot(&xfm, &lm, .{ .model_type = "hy_v4_flash" });
    try std.testing.expectEqual(sched.TickClass.none, sched.tickClass(&slot));
}

test "hy4 rows: without matrix units the joined rows stay 8, the SIMD arm's width, and with them 16" {
    var config = model.ModelConfig{ .model_type = "hy_v4_flash" };
    config.expert_resident = true;
    config.cooler.for_test = true;
    {
        const scope = @import("sushi_exl3").device.forceMatrix(false);
        defer scope.end();
        try std.testing.expectEqual(@as(usize, 8), @import("hy4_plan.zig").joinedRows(&config));
        try std.testing.expectEqual(@as(?usize, 8), rowCap(&config));
    }
    const scope = @import("sushi_exl3").device.forceMatrix(true);
    defer scope.end();
    try std.testing.expectEqual(@as(usize, 16), @import("hy4_plan.zig").joinedRows(&config));
    try std.testing.expectEqual(@as(?usize, 16), rowCap(&config));
}

test "hy4 rows: confidence knapsack concentrates verify rows on high-confidence code slots and prunes prose to 1" {
    const code_p = [_]f32{ 0.95, 0.93, 0.92 };
    const prose_p = [_]f32{ 0.15, 0.10, 0.10 };
    var out: [4]usize = undefined;
    allocateGroupWidths(
        4,
        16,
        33.5,
        4.65,
        &.{ 1, 1, 1, 1 },
        &.{ 4, 4, 4, 4 },
        &.{ &code_p, &prose_p, &code_p, &prose_p },
        &out,
    );
    try std.testing.expectEqualSlices(usize, &.{ 4, 1, 4, 1 }, &out);

    // All low-confidence prose prunes every slot to 1 plain row.
    allocateGroupWidths(
        4,
        16,
        33.5,
        4.65,
        &.{ 1, 1, 1, 1 },
        &.{ 4, 4, 4, 4 },
        &.{ &prose_p, &prose_p, &prose_p, &prose_p },
        &out,
    );
    try std.testing.expectEqualSlices(usize, &.{ 1, 1, 1, 1 }, &out);
}

test "hy4 rows: planned group templates are sorted descending within cap and pickPlannedTemplate favors mixed code+prose" {
    const hy4_plan = @import("hy4_plan.zig");
    var templates: [hy4_plan.max_group_templates][max_rows]u16 = undefined;
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |slots| {
        const cnt = hy4_plan.groupWidthTemplates(5, 16, slots, &templates);
        try std.testing.expect(cnt >= 2);
        for (0..cnt) |ti| {
            var sum: usize = 0;
            for (0..slots) |k| {
                try std.testing.expect(templates[ti][k] >= 1 and templates[ti][k] <= 6);
                if (k > 0) try std.testing.expect(templates[ti][k] <= templates[ti][k - 1]);
                sum += templates[ti][k];
            }
            try std.testing.expect(sum <= 16 and sum > slots);
        }
    }
    const cnt4 = hy4_plan.groupWidthTemplates(5, 16, 4, &templates);
    var allowed: [hy4_plan.max_group_templates]bool = @splat(true);
    const code_p = [_]f32{ 0.96, 0.94, 0.92 };
    const prose_p = [_]f32{ 0.12, 0.10, 0.10 };
    const probs: [4][]const f32 = .{ &prose_p, &code_p, &prose_p, &code_p };
    // Sorted descending order places the two code slots (1, 3) first, prose (0, 2) last.
    const perm = [_]usize{ 1, 3, 0, 2 };
    const picked = pickPlannedTemplate(4, templates[0..cnt4], allowed[0..cnt4], &perm, &.{ 1, 1, 1, 1 }, &.{ 4, 4, 4, 4 }, &probs, 33.5, 4.65, true).?;
    try std.testing.expectEqualSlices(u16, &.{ 4, 4, 1, 1 }, templates[picked][0..4]);

    // When all 4 slots are low-confidence prose, plain wins (null).
    const all_prose: [4][]const f32 = .{ &prose_p, &prose_p, &prose_p, &prose_p };
    try std.testing.expectEqual(@as(?usize, null), pickPlannedTemplate(4, templates[0..cnt4], allowed[0..cnt4], &perm, &.{ 1, 1, 1, 1 }, &.{ 4, 4, 4, 4 }, &all_prose, 33.5, 4.65, true));

    // `groupDraftWidth` caps batched draft depth to the per-slot uniform share `fwd.groupRows(drafts, joined, slots) - 1`
    // while `groupWidthTemplates` keeps asymmetric verify templates up to `max_w = 6` (`[5,5,1,1,1,1,1,1]`).
    try std.testing.expectEqual(@as(usize, 5), hy4_plan.groupDraftWidth(5, 16, 2));
    try std.testing.expectEqual(@as(usize, 4), hy4_plan.groupDraftWidth(5, 16, 3));
    try std.testing.expectEqual(@as(usize, 3), hy4_plan.groupDraftWidth(5, 16, 4));
    try std.testing.expectEqual(@as(usize, 2), hy4_plan.groupDraftWidth(5, 16, 5));
    try std.testing.expectEqual(@as(usize, 1), hy4_plan.groupDraftWidth(5, 16, 6));
    try std.testing.expectEqual(@as(usize, 1), hy4_plan.groupDraftWidth(5, 16, 7));
    try std.testing.expectEqual(@as(usize, 1), hy4_plan.groupDraftWidth(5, 16, 8));
    const cnt8 = hy4_plan.groupWidthTemplates(5, 16, 8, &templates);
    const probs8: [8][]const f32 = .{ &code_p, &code_p, &code_p, &code_p, &prose_p, &prose_p, &prose_p, &prose_p };
    const perm8 = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const picked8 = pickPlannedTemplate(8, templates[0..cnt8], allowed[0..cnt8], &perm8, &.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{ 2, 2, 2, 2, 2, 2, 2, 2 }, &probs8, 42.0, 3.2, true).?;
    try std.testing.expectEqualSlices(u16, &.{ 2, 2, 2, 2, 1, 1, 1, 1 }, templates[picked8][0..8]);

    const code5 = [_]f32{ 0.96, 0.95, 0.94, 0.93, 0.92 };
    const probs8_2hi: [8][]const f32 = .{ &code5, &code5, &prose_p, &prose_p, &prose_p, &prose_p, &prose_p, &prose_p };
    const picked8_2hi = pickPlannedTemplate(8, templates[0..cnt8], allowed[0..cnt8], &perm8, &.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{ 6, 6, 6, 6, 6, 6, 6, 6 }, &probs8_2hi, 32.4, 2.5, true).?;
    try std.testing.expectEqualSlices(u16, &.{ 5, 5, 1, 1, 1, 1, 1, 1 }, templates[picked8_2hi][0..8]);

    // Over-budget min_rows in `allocateGroupWidths` never exceeds cap.
    var out8: [8]usize = undefined;
    allocateGroupWidths(8, 16, 42.0, 3.2, &.{ 4, 4, 4, 4, 4, 4, 4, 4 }, &.{ 4, 4, 4, 4, 4, 4, 4, 4 }, &probs8, &out8);
    var sum8: usize = 0;
    for (out8) |w| {
        try std.testing.expect(w >= 1);
        sum8 += w;
    }
    try std.testing.expect(sum8 <= 16);
}

test "hy4 rows: allocateGroupWidths and pickPlannedTemplate treat NaN probabilities as 0 and reject non-finite costs" {
    const nan = std.math.nan(f32);
    const nan_p = [_]f32{ nan, nan, nan };
    const code_p = [_]f32{ 0.96, 0.94, 0.92 };
    var out: [2]usize = undefined;
    allocateGroupWidths(2, 16, 33.5, 4.65, &.{ 1, 1 }, &.{ 4, 4 }, &.{ &nan_p, &code_p }, &out);
    try std.testing.expectEqualSlices(usize, &.{ 1, 4 }, &out);

    // Non-positive or NaN row_ms must not greedily spend rows beyond min_rows.
    allocateGroupWidths(2, 16, 33.5, std.math.nan(f64), &.{ 1, 1 }, &.{ 4, 4 }, &.{ &code_p, &code_p }, &out);
    try std.testing.expectEqualSlices(usize, &.{ 1, 1 }, &out);

    // pickPlannedTemplate must not treat NaN probabilities as 100% survival.
    const hy4_plan = @import("hy4_plan.zig");
    var templates: [hy4_plan.max_group_templates][max_rows]u16 = undefined;
    const cnt2 = hy4_plan.groupWidthTemplates(5, 16, 2, &templates);
    var allowed: [hy4_plan.max_group_templates]bool = @splat(true);
    const all_nan: [2][]const f32 = .{ &nan_p, &nan_p };
    const perm2 = [_]usize{ 0, 1 };
    try std.testing.expectEqual(@as(?usize, null), pickPlannedTemplate(2, templates[0..cnt2], allowed[0..cnt2], &perm2, &.{ 1, 1 }, &.{ 4, 4 }, &all_nan, 33.5, 4.65, true));
}

test "hy4 plainBatchedForward error unwind resets every segment request and zeroes ctx.cache.step" {
    const testing = std.testing;
    const KVCache = @import("../kv_cache.zig").KVCache;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = mlx.mlx_array_new(),
        .lm_head = mlx.mlx_array_new(),
        .final_norm = mlx.mlx_array_new(),
        .head_mix = .{ .fn_ = mlx.mlx_array_new(), .base = mlx.mlx_array_new(), .scale = mlx.mlx_array_new() },
    };
    var req0: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 6 };
    defer req0.deinit();
    var req1: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 9 };
    defer req1.deinit();

    var kv0 = try KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    kv0.step = 5;
    var kv1 = try KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    kv1.step = 8;
    var off0: usize = 0;
    var off1: usize = 0;
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &off1, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    const segs = [_]hy4_model.Model.Seg{
        .{ .request = &req0, .id = 1 },
        .{ .request = &req1, .id = 2 },
    };

    resetPlainBatchedOnError(&m, &.{ &ctx0, &ctx1 }, &segs);
    try testing.expectEqual(@as(usize, 0), req0.pos);
    try testing.expectEqual(@as(usize, 0), req1.pos);
    try testing.expectEqual(@as(usize, 0), ctx0.cache.step);
    try testing.expectEqual(@as(usize, 0), ctx1.cache.step);
}

test "hy4 groupForward error unwind resets finished-verify, open-verify, and plain slots uniformly when rollback_reset is set" {
    const testing = std.testing;
    const KVCache = @import("../kv_cache.zig").KVCache;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = mlx.mlx_array_new(),
        .lm_head = mlx.mlx_array_new(),
        .final_norm = mlx.mlx_array_new(),
        .head_mix = .{ .fn_ = mlx.mlx_array_new(), .base = mlx.mlx_array_new(), .scale = mlx.mlx_array_new() },
    };
    var xfm = @import("../test_support.zig").testTrunk("hy_v4_flash");
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.arch_state.hy4flash.model = &m;
    defer xfm.arch_state.hy4flash.model = null;

    var req0: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 8 };
    defer req0.deinit();
    var req1: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 10 };
    defer req1.deinit();
    var req2: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 5 };
    defer req2.deinit();

    var kv0 = try KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    kv0.step = 8;
    var kv1 = try KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    kv1.step = 7;
    var kv2 = try KVCache.init(testing.allocator, 0);
    defer kv2.deinit();
    kv2.step = 4;

    var off0: usize = 0;
    var off1: usize = 0;
    var off2: usize = 0;
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .arch_ctx = .{} };
    ctx0.arch_ctx.hy4flash.request = &req0;
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &off1, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .arch_ctx = .{} };
    ctx1.arch_ctx.hy4flash.request = &req1;
    var ctx2 = ForwardCtx{ .cache = &kv2, .moe_seq_offset = &off2, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .arch_ctx = .{} };
    ctx2.arch_ctx.hy4flash.request = &req2;

    const ctxs = [_]*ForwardCtx{ &ctx0, &ctx1, &ctx2 };
    const reqs = [_]*hy4_model.Request{ &req0, &req1, &req2 };

    // Before extendGroups (`rollback_reset = false`): only open verify marks are dropped; state and step stay intact.
    {
        const lent = m.lend(&req1);
        defer lent.end();
        req1.verify = .{ .mark = try m.markSpan(2), .ids = .{ 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, .n = 2 };
    }
    const pre_opened = [_]?*ForwardCtx{ null, &ctx1, null };
    unwindGroupForwardOnError(&xfm, &m, &ctxs, &reqs, &pre_opened, false);
    try testing.expect(req1.verify == null);
    try testing.expect(!req1.marked);
    try testing.expectEqual(@as(usize, 8), req0.pos);
    try testing.expectEqual(@as(usize, 10), req1.pos);
    try testing.expectEqual(@as(usize, 5), req2.pos);
    try testing.expectEqual(@as(usize, 8), ctx0.cache.step);
    try testing.expectEqual(@as(usize, 7), ctx1.cache.step);
    try testing.expectEqual(@as(usize, 4), ctx2.cache.step);

    // After extendGroups (`rollback_reset = true`): finished-verify (ctx0, opened_ctxs[0] == null),
    // open-verify (ctx1), and plain (ctx2) slots are all reset uniformly.
    {
        const lent = m.lend(&req1);
        defer lent.end();
        req1.verify = .{ .mark = try m.markSpan(2), .ids = .{ 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, .n = 2 };
    }
    const mid_opened = [_]?*ForwardCtx{ null, &ctx1, null };
    unwindGroupForwardOnError(&xfm, &m, &ctxs, &reqs, &mid_opened, true);
    try testing.expect(req1.verify == null);
    try testing.expect(!req1.marked);
    try testing.expectEqual(@as(usize, 0), req0.pos);
    try testing.expectEqual(@as(usize, 0), req1.pos);
    try testing.expectEqual(@as(usize, 0), req2.pos);
    try testing.expectEqual(@as(usize, 0), ctx0.cache.step);
    try testing.expectEqual(@as(usize, 0), ctx1.cache.step);
    try testing.expectEqual(@as(usize, 0), ctx2.cache.step);
}

test "hy4 parkSeat drops open verify and mark and resets the request instead of parking unaccepted draft state" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = mlx.mlx_array_new(),
        .lm_head = mlx.mlx_array_new(),
        .final_norm = mlx.mlx_array_new(),
        .head_mix = .{ .fn_ = mlx.mlx_array_new(), .base = mlx.mlx_array_new(), .scale = mlx.mlx_array_new() },
        .serves_requests = true,
    };
    defer {
        for (m.seats) |*seat| seat.req.deinit();
        testing.allocator.free(m.seats);
    }
    try m.setSeats(1);

    // Case 1: open r.verify with mark set.
    var req0: hy4_model.Request = .{ .gpa = testing.allocator };
    defer req0.deinit();
    m.takeSeat(&req0, 0);
    m.seats[0].turn = .{ .asked = 12, .landed = 0 };
    req0.pos = 12;
    req0.marked = true;
    req0.verify = .{
        .mark = .{ .pos = 10, .epoch = req0.epoch, .hidden = false },
        .ids = @splat(1),
        .n = 2,
    };
    m.parkSeat(&req0);
    try testing.expect(m.seats[0].holder == null);
    try testing.expect(m.seats[0].req.verify == null);
    try testing.expect(!m.seats[0].req.marked);
    try testing.expectEqual(@as(usize, 0), m.seats[0].req.pos);
    try testing.expectEqual(@import("../arch/seats.zig").Turn{}, m.seats[0].turn);

    // Case 2: open r.marked without r.verify.
    var req1: hy4_model.Request = .{ .gpa = testing.allocator };
    defer req1.deinit();
    m.takeSeat(&req1, 0);
    m.seats[0].turn = .{ .asked = 8, .landed = 0 };
    req1.pos = 8;
    req1.marked = true;
    m.parkSeat(&req1);
    try testing.expect(m.seats[0].holder == null);
    try testing.expect(m.seats[0].req.verify == null);
    try testing.expect(!m.seats[0].req.marked);
    try testing.expectEqual(@as(usize, 0), m.seats[0].req.pos);
    try testing.expectEqual(@import("../arch/seats.zig").Turn{}, m.seats[0].turn);
}

test "epoch-move suppression: hy4 grouped cost and gate skip samples when any batch slot moved epoch" {
    const testing = std.testing;
    const Gate = @import("../spec_cost_gate.zig").Gate;

    var slot0 = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    var slot1 = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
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
    cost.observePlain(2, 18.0);
    var gate = Gate{ .serial_ms = 10.0 };
    var first_fresh: f64 = 0;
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

    const plain_2_before = cost.plain_ms[2];
    observeGroupPlain(&cost, &gate, &first_fresh, 2, 500.0, null, anyEpochMoved(&batch));
    try testing.expectEqual(plain_2_before, cost.plain_ms[2]);
    try testing.expectEqual(@as(u32, 0), gate.plain_tokens);

    observeGroupPlain(&cost, &gate, &first_fresh, 2, 500.0, 10.0, anyEpochMoved(&batch));
    try testing.expectEqual(plain_2_before, cost.plain_ms[2]);
    try testing.expectEqual(@as(u32, 1), gate.window);
}

test "hy4 single-row active donor: cedeFromDonor never wipes live state or double-counts .parked while ceding idle headroom" {
    const testing = std.testing;
    const ledger_mod = @import("../ledger.zig");
    const static_bill = @import("../static_bill.zig");
    const testTrunk = @import("../test_support.zig").testTrunk;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = mlx.mlx_array_new(),
        .lm_head = mlx.mlx_array_new(),
        .final_norm = mlx.mlx_array_new(),
        .head_mix = .{ .fn_ = mlx.mlx_array_new(), .base = mlx.mlx_array_new(), .scale = mlx.mlx_array_new() },
        .serves_requests = false,
        .own = .{ .gpa = testing.allocator, .pos = 42 },
    };
    defer m.own.deinit();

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

    var cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash", .static_ledger = &l };
    var xfm = testTrunk("hy_v4_flash");
    xfm.config = cfg;
    xfm.arch_state.hy4flash.model = &m;
    var lm: @import("../model_registry.zig").LoadedModel = undefined;
    lm.id = "hy4-single";
    lm.config = &cfg;
    lm.handle = arch_handle.fixtureHandle(&xfm);
    lm.prefix_cache = null;

    // While a single-row request owns `.state`, `parkedStateBytes` returns 0 and `releaseParked` is a no-op (`m.own.pos` preserved).
    try testing.expectEqual(@as(u64, 0), parkedStateBytes(&lm));
    releaseParked(&lm, .{});
    try testing.expectEqual(@as(usize, 42), m.own.pos);

    // `cedeFromDonor` asking 50_000 cedes only the 35_000 idle headroom, never wipes `m.own.pos`, and keeps `.parked == 0`.
    const res = static_bill.cedeFromDonor(&lm, 50_000, &.{});
    try testing.expectEqual(@as(u64, 35_000), res.given);
    try testing.expect(!res.flushed);
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expectEqual(@as(u64, 15_000), l.of(.state));
    try testing.expectEqual(@as(u64, 65_000), l.budget());
    try testing.expectEqual(@as(usize, 42), m.own.pos);

    // Once idle (`l.of(.state) == 0`), `releaseParked` resets the parked single-row state cleanly.
    l.release(.state, 15_000);
    releaseParked(&lm, .{});
    try testing.expectEqual(@as(usize, 0), m.own.pos);
}

test "hy4 allocateGroupWidthsWithCensus distinguishes cap-refused drafts from gain-pruned slots at N=8, cap=16" {
    const super_code = [_]f32{ 0.96, 0.94, 0.92 };
    const med_code = [_]f32{ 0.82, 0.40 };
    const prose = [_]f32{ 0.40, 0.30 };
    const mins: [8]usize = @splat(1);
    const maxs = [8]usize{ 4, 4, 4, 4, 3, 3, 3, 3 };
    const probs = [_][]const f32{ &super_code, &super_code, &super_code, &super_code, &med_code, &med_code, &prose, &prose };
    var out: [8]usize = undefined;
    var census: AllocCensus = .{};
    allocateGroupWidthsWithCensus(8, 16, 48.0, 3.2, &mins, &maxs, &probs, &out, &census);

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

test "hy4 GroupCost.observeVerify isolates finish_overhead_ms from row_ms while GroupGate sees end-to-end latency" {
    const Gate = @import("../spec_cost_gate.zig").Gate;
    var cost_no_overhead = GroupCost.forLoad(true);
    var cost_with_overhead = GroupCost.forLoad(true);
    cost_no_overhead.observePlain(2, 18.0);
    cost_with_overhead.observePlain(2, 18.0);
    var gate_with_overhead = Gate{ .serial_ms = 10.0 };

    cost_no_overhead.observeVerify(2, 6, 28.0, 0.0, 4.0);
    observeGroupVerify(&cost_with_overhead, &gate_with_overhead, 2, 6, 4.0, 28.0, 50.0, 5, false, false);

    try std.testing.expectApproxEqAbs(cost_no_overhead.row_ms, cost_with_overhead.row_ms, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), cost_no_overhead.finish_ms, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), cost_with_overhead.finish_ms, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 + 28.0 + 50.0), gate_with_overhead.ms, 1e-12);
    try std.testing.expectEqual(@as(u32, 5), gate_with_overhead.since_probe);
}

test "hy4 GroupSched isolates per-model gates, cost, calibration, and sets reprobe_scale to n" {
    const gates = initGroupGates();
    try std.testing.expectEqual(@as(u32, 1), gates[0].reprobe_scale);
    for (1..max_rows + 1) |n| {
        try std.testing.expectEqual(@as(u32, @intCast(n)), gates[n].reprobe_scale);
    }

    var gs_resident: GroupSched = .{};
    var gs_streamed: GroupSched = .{};
    gs_resident.ensure(true);
    gs_streamed.ensure(false);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), gs_resident.cost.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 14.0), gs_streamed.cost.row_ms, 1e-9);
    for (1..max_rows + 1) |n| {
        try std.testing.expectEqual(@as(u32, @intCast(n)), gs_resident.gates[n].reprobe_scale);
        try std.testing.expectEqual(@as(u32, @intCast(n)), gs_streamed.gates[n].reprobe_scale);
    }
    gs_resident.cost.observePlain(8, 40.0);
    gs_resident.gates[8].mode = .plain;
    try std.testing.expectEqual(@as(f64, 0), gs_streamed.cost.plain_ms[8]);
    try std.testing.expectEqual(@TypeOf(gs_streamed.gates[8].mode).rounds, gs_streamed.gates[8].mode);
}

test "hy4 grouped plain census leaves rows_hist scoped to rounds and classifies max_rows <= 1 as ineligible" {
    const testing = std.testing;
    const scheduler = @import("../scheduler.zig");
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

test "hy4 recordGroupSlotCensus credits template-narrowed drafts and classifies narrowed plain slots as cap" {
    const testing = std.testing;
    const probs = [_]f32{ 0.90, 0.80, 0.70 };
    var prompt_buf = [_]u32{ 1, 2 };

    // Case 1: verifying slot narrowed from desired=4 to final=2 credits drafts at j=1,2 and does not record plain.
    var gen_narrow_verify: Generator = undefined;
    gen_narrow_verify.drafter_on = true;
    gen_narrow_verify.done = false;
    gen_narrow_verify.spec_disabled_runtime = false;
    gen_narrow_verify.sampling = .{};
    gen_narrow_verify.max_tokens = 32;
    gen_narrow_verify.completion_tokens = 0;
    gen_narrow_verify.opts = .{ .max_mtp_ctx = 4096 };
    gen_narrow_verify.prompt_ids_owned = &prompt_buf;
    gen_narrow_verify.generated_ids = .empty;
    gen_narrow_verify.drafter_diag = .off;
    gen_narrow_verify.drafter_policy = .{};
    gen_narrow_verify.drafter_stats = .{};

    recordGroupSlotCensus(&gen_narrow_verify, 0, 4, 4, 2, &probs, 1, 0.45, false, 9_000_000);
    const q1 = @as(f64, @floatCast(probs[0])) * @as(f64, @floatCast(probs[1]));
    const q2 = q1 * @as(f64, @floatCast(probs[2]));
    try testing.expectEqual(@as(u64, 3), gen_narrow_verify.drafter_stats.group_refused_drafts);
    try testing.expectApproxEqAbs(0.45 + q1 + q2, gen_narrow_verify.drafter_stats.group_refused_exp_tok, 1e-6);
    try testing.expectEqual(@as(u64, 0), gen_narrow_verify.drafter_stats.group_plain);

    // Case 2: slot narrowed from desired=3 to plain final=1 classifies as .cap (not .gain) and credits drafts at j=0,1.
    var gen_narrow_plain = gen_narrow_verify;
    gen_narrow_plain.drafter_stats = .{};
    recordGroupSlotCensus(&gen_narrow_plain, 0, 4, 3, 1, &probs, 0, 0.0, false, 7_000_000);
    const q0 = @as(f64, @floatCast(probs[0]));
    try testing.expectEqual(@as(u64, 2), gen_narrow_plain.drafter_stats.group_refused_drafts);
    try testing.expectApproxEqAbs(q0 + q1, gen_narrow_plain.drafter_stats.group_refused_exp_tok, 1e-6);
    try testing.expectEqual(@as(u64, 1), gen_narrow_plain.drafter_stats.group_plain);
    try testing.expectEqual(@as(u64, 7_000_000), gen_narrow_plain.drafter_stats.group_plain_ns);
    try testing.expectEqual(@as(u64, 1), gen_narrow_plain.drafter_stats.group_plain_cap);
    try testing.expectEqual(@as(u64, 0), gen_narrow_plain.drafter_stats.group_plain_gain);

    // Case 3: non-narrowed slot at desired=1, final=1, cap_blocked_first=false still classifies as .gain.
    var gen_gain_plain = gen_narrow_verify;
    gen_gain_plain.drafter_stats = .{};
    recordGroupSlotCensus(&gen_gain_plain, 0, 4, 1, 1, &probs, 0, 0.0, false, 5_000_000);
    try testing.expectEqual(@as(u64, 0), gen_gain_plain.drafter_stats.group_refused_drafts);
    try testing.expectEqual(@as(u64, 1), gen_gain_plain.drafter_stats.group_plain);
    try testing.expectEqual(@as(u64, 0), gen_gain_plain.drafter_stats.group_plain_cap);
    try testing.expectEqual(@as(u64, 1), gen_gain_plain.drafter_stats.group_plain_gain);
}

test "hy4 evalGroupVerdicts batches multi-slot verdicts with greedy and seeded parity" {
    const testing = std.testing;
    const hy4_drafter = @import("hy4_drafter.zig");
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var xfm = @import("../test_support.zig").testTrunk("hy_v4_flash");
    xfm.s = s;
    xfm.arch = .hy4flash;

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
        sl.* = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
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
    const verify_idx = [_]usize{ 0, 1, 2 };

    var want: [n_slots]hy4_drafter.rounds.Verdict = undefined;
    for (0..n_slots) |si| {
        want[si] = try hy4_drafter.rounds.verdictOf(hy4_drafter.rounds.verdictInFor(&batch[si].legacy_gen.?, views[si], ids_list[si], null));
    }

    var got: [n_slots]hy4_drafter.rounds.Verdict = undefined;
    try evalGroupVerdicts(&xfm, &batch, &verify_idx, &views, &ids_list, false, &got);
    for (0..n_slots) |si| {
        try testing.expectEqual(want[si], got[si]);
    }
    // Empty verifying slice is a clean no-op even when planned=true.
    try evalGroupVerdicts(&xfm, &batch, &.{}, &.{}, &.{}, true, &got);
}

test "hy4 GroupCost.forLoad(true) admits healthy 65-79% coding drafts at N=8 while adapting quickly to slower curves" {
    var cost = GroupCost.forLoad(true);
    try std.testing.expectApproxEqAbs(@as(f64, 12.4), cost.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), cost.row_ms, 1e-9);

    const med_code = [_]f32{ 0.70, 0.68 };
    const prose = [_]f32{ 0.35, 0.25 };
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(3);
    const probs = [_][]const f32{ &med_code, &med_code, &med_code, &med_code, &prose, &prose, &prose, &prose };
    var out: [8]usize = undefined;
    allocateGroupWidths(8, 16, cost.plainAt(8), cost.row_ms, &mins, &maxs, &probs, &out);
    for (0..4) |i| try std.testing.expect(out[i] >= 2);
    for (4..8) |i| try std.testing.expectEqual(@as(usize, 1), out[i]);

    // Verify samples on a slower GPU (plain=50ms, verify=90ms across 8 extra rows -> 5.0ms/row) adapt boundedly
    // (`alpha <= 0.25`) while plain ticks drift `row_ms` gently back toward the load prior.
    cost.observePlain(8, 50.0);
    cost.observeVerify(8, 16, 90.0, 0.0, 5.0);
    try std.testing.expectEqual(@as(u32, 1), cost.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75 * 2.5 + 0.25 * 5.0), cost.row_ms, 1e-9);
    const high_row_ms = cost.row_ms;
    cost.observePlain(8, 50.0);
    try std.testing.expect(cost.row_ms < high_row_ms);
    try std.testing.expectApproxEqAbs(high_row_ms + 0.02 * (2.5 - high_row_ms), cost.row_ms, 1e-9);
}

test "hy4 GroupCost.observeVerify requires measured plain_ms[n] even at row_samples == 0, skips sparse rounds, and reprice replaces stale serial_ms" {
    var cost = GroupCost.forLoad(true);
    // Even at `row_samples == 0`, `plain_ms[8] == 0` must be a no-op for `row_ms` and `row_samples`.
    cost.observeVerify(8, 16, 80.0, 0.5, 4.0);
    try std.testing.expectEqual(@as(u32, 0), cost.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), cost.row_ms, 1e-9);

    // Once `plain_ms[8]` is measured, sparse (`rows=12`, `extra=4 < 6`) skips, while dense (`rows=16`) updates with `alpha = 0.25`.
    cost.observePlain(8, 40.0);
    cost.observeVerify(8, 12, 52.0, 0.5, 4.0);
    try std.testing.expectEqual(@as(u32, 0), cost.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), cost.row_ms, 1e-9);

    cost.observeVerify(8, 16, 56.0, 0.5, 4.0);
    try std.testing.expectEqual(@as(u32, 1), cost.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75 * 2.5 + 0.25 * 2.0), cost.row_ms, 1e-9);

    // `observeGroupPlain` reprices `.plain` with full replacement `(first_fresh + ms) / 2` across ticks 2 and 3.
    // With `ms/tok = 392/80 = 4.90`, `stale = 2.0`, and `fresh = 5.30`: EMA after 3 ticks would only reach `3.61`
    // (`roundLoses = true`), whereas clean replacement sets `serial_ms = 5.30` and ends `.plain`.
    const Gate = @import("../spec_cost_gate.zig").Gate;
    var gate = Gate{ .mode = .plain, .ms = 392.0, .tokens = 80.0, .serial_ms = 2.0, .retrial = 64, .reprobe_scale = 8 };
    var first_fresh: f64 = 0;
    observeGroupPlain(&cost, &gate, &first_fresh, 8, 42.4, null, false);
    try std.testing.expectEqual(@as(u32, 8), gate.plain_tokens);
    try std.testing.expect(gate.serial_ms.? < 3.0);
    observeGroupPlain(&cost, &gate, &first_fresh, 8, 42.4, null, false);
    try std.testing.expectEqual(@as(u32, 16), gate.plain_tokens);
    try std.testing.expect(gate.serial_ms.? < 3.5);
    observeGroupPlain(&cost, &gate, &first_fresh, 8, 42.4, null, false);
    try std.testing.expectApproxEqAbs(@as(f64, 5.30), gate.serial_ms.?, 1e-9);
    try std.testing.expectEqual(gate.retrial, gate.plain_tokens);
    try std.testing.expectEqual(@import("../spec_cost_gate.zig").Action.round, gate.next());
}

test "hy4 grouped .rows pushRowsLmHeadNax eligibility predicate requires STQ head, unseeded non-greedy slots, and > 8 rows" {
    const testing = std.testing;
    const exl3 = @import("sushi_exl3");
    const prof = exl3.device.withProfile(exl3.device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
    defer prof.end();

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m: hy4_model.Model = undefined;
    m.s = s;
    m.lm_head_stq = .{
        .w = mlx.mlx_array_new(),
        .suh = mlx.mlx_array_new(),
        .svh = mlx.mlx_array_new(),
        .dec = exl3.format.Decode.tabled(.spec1, .w15),
    };

    var s_unseeded0 = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    var s_unseeded1 = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    var s_greedy = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    var s_seeded = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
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

    try testing.expect(batchAllowsLmHeadNax(&m, &all_unseeded, 9));
    try testing.expect(batchAllowsLmHeadNax(&m, &all_unseeded, 16));
    try testing.expect(!batchAllowsLmHeadNax(&m, &all_unseeded, 8));
    try testing.expect(!batchAllowsLmHeadNax(&m, &with_greedy, 16));
    try testing.expect(!batchAllowsLmHeadNax(&m, &with_seeded, 16));

    s_unseeded0.legacy_gen = null;
    s_unseeded0.sampling = .{ .temperature = 0.8, .seed = null };
    try testing.expect(batchAllowsLmHeadNax(&m, &all_unseeded, 12));
    s_unseeded0.sampling.top_k = 1;
    try testing.expect(!batchAllowsLmHeadNax(&m, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .top_p = 0.0, .seed = null };
    try testing.expect(!batchAllowsLmHeadNax(&m, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .top_p = std.math.nan(f32), .seed = null };
    try testing.expect(!batchAllowsLmHeadNax(&m, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .min_p = 1.0, .seed = null };
    try testing.expect(!batchAllowsLmHeadNax(&m, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .min_p = std.math.nan(f32), .seed = null };
    try testing.expect(!batchAllowsLmHeadNax(&m, &all_unseeded, 12));

    m.lm_head_stq = null;
    try testing.expect(!batchAllowsLmHeadNax(&m, &all_unseeded, 16));
}

test "hy4_sched: slotMaxDrafts and groupDraftPlanWidth clamp pre-draftBatch widths" {
    const testing = std.testing;
    const depth_bounds = @import("../mtp_depth_bounds.zig");
    const Policy = @import("../drafter_rows.zig").Policy;
    const Range = @import("../drafter_rows.zig").Range;

    var gen: Generator = undefined;
    gen.drafter_on = true;
    gen.done = false;
    gen.spec_disabled_runtime = false;
    gen.max_tokens = 100;
    gen.completion_tokens = 0;
    gen.drafter_diag = .off;
    gen.drafter_policy = Policy.init(.{}, 5);

    // Default unbounded: capped at dfly.draft (5), verify_rows_max - 1 (7), and cap - n.
    try testing.expectEqual(@as(usize, 5), slotMaxDrafts(&gen, 5, 16, 2));
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 4, 2));
    try testing.expectEqual(@as(usize, 0), slotMaxDrafts(&gen, 5, 2, 2));
    gen.drafter_policy.range = Range.of(.{}, 10);
    try testing.expectEqual(@as(usize, 7), slotMaxDrafts(&gen, 10, 16, 2));
    gen.drafter_policy.range = Range.of(.{}, 5);

    // --mtp-max-depth 2 clamps via drafter_policy.range.max_rows (= 3 => 2 drafts).
    gen.drafter_policy.range = Range.of(depth_bounds.Bounds{ .max = 2 }, 5);
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 16, 2));

    // Range pinned to max_rows = 1 leaves 0 drafts.
    gen.drafter_policy.range.max_rows = 1;
    try testing.expectEqual(@as(usize, 0), slotMaxDrafts(&gen, 5, 16, 2));

    // Policy.draftLimit() (= 2 when low_stages == 3 and min_rows == 1) clamps pre-draftBatch too.
    gen.drafter_policy.range = Range.of(.{}, 5);
    gen.drafter_policy.low_stages = 3;
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 16, 2));
    gen.drafter_policy.low_stages = 0;

    // drafter_diag = .rows overrides policy and clamps to r -| 1.
    gen.drafter_diag = .{ .rows = 3 };
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 16, 2));
    gen.drafter_diag = .{ .rows = 1 };
    try testing.expectEqual(@as(usize, 0), slotMaxDrafts(&gen, 5, 16, 2));
    gen.drafter_diag = .off;

    // Remaining tokens (`max_tokens - completion_tokens`) clamps pre-draftBatch; rem <= 1 yields 0.
    gen.max_tokens = 10;
    gen.completion_tokens = 7;
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 16, 2));
    gen.completion_tokens = 8;
    try testing.expectEqual(@as(usize, 1), slotMaxDrafts(&gen, 5, 16, 2));
    gen.completion_tokens = 9;
    try testing.expectEqual(@as(usize, 0), slotMaxDrafts(&gen, 5, 16, 2));
    gen.completion_tokens = 10;
    try testing.expectEqual(@as(usize, 0), slotMaxDrafts(&gen, 5, 16, 2));

    // groupDraftPlanWidth respects `groupDraftWidth` for nd >= 2 and `block` for nd == 1, clamped by max_needed_d.
    try testing.expectEqual(@as(usize, 5), groupDraftPlanWidth(5, 16, 2, 5));
    try testing.expectEqual(@as(usize, 2), groupDraftPlanWidth(5, 16, 2, 2));
    try testing.expectEqual(@as(usize, 3), groupDraftPlanWidth(5, 16, 4, 5));
    try testing.expectEqual(@as(usize, 2), groupDraftPlanWidth(5, 16, 4, 2));
    try testing.expectEqual(@as(usize, 2), groupDraftPlanWidth(5, 16, 1, 2));
    try testing.expectEqual(@as(usize, 0), groupDraftPlanWidth(5, 16, 2, 0));
}

test "hy4_sched: groupForward clamps draft_w before draftBatch for max depth, drafter_diag, max_tokens, and skips rem <= 1" {
    const testing = std.testing;
    const KVCache = @import("../kv_cache.zig").KVCache;
    const hy4_dfly = @import("hy4_dfly.zig");
    const hy4_drafter = @import("hy4_drafter.zig");
    const depth_bounds = @import("../mtp_depth_bounds.zig");
    const Policy = @import("../drafter_rows.zig").Policy;
    const Range = @import("../drafter_rows.zig").Range;

    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const prev_calls = knobs.draft_batch_calls_for_test;
    const prev_w = knobs.last_draft_w_for_test;
    defer {
        knobs.draft_batch_calls_for_test = prev_calls;
        knobs.last_draft_w_for_test = prev_w;
    }

    const Ops = @import("../mlx_ops.zig").Ops;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const dim: c_int = 16;
    const hc_mult: c_int = 4;
    const vocab: c_int = 16;
    const ones_vd = try o.ones(&.{ vocab, dim }, .bfloat16);
    var lm_host: [16 * 16]f32 = @splat(0);
    @memset(lm_host[3 * 16 .. 4 * 16], 1.0);
    const lm_raw = try mlx.newData(&lm_host, &[_]c_int{ vocab, dim }, .float32);
    defer _ = mlx.mlx_array_free(lm_raw);
    const lm_vd = try o.cast(lm_raw, .bfloat16);
    const ones_d = try o.ones(&.{dim}, .float32);
    const zeros_1d = try o.zeros(&.{ 1, dim }, .float32);
    const zeros_hc_fn = try o.zeros(&.{ hc_mult, hc_mult * dim }, .float32);
    const zeros_hc_base = try o.zeros(&.{hc_mult}, .float32);
    const zeros_1 = try o.zeros(&.{1}, .float32);
    const zeros_d2d = try o.zeros(&.{ dim, 2 * dim }, .bfloat16);
    const zeros_dd = try o.zeros(&.{ dim, dim }, .bfloat16);
    const zeros_1d_proj = try o.zeros(&.{ 1, dim }, .bfloat16);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{
            .vocab = @intCast(vocab),
            .dim = @intCast(dim),
            .layers = 0,
            .hc_mult = @intCast(hc_mult),
            .hc_eps = 1e-4,
            .hc_magnitude = 1.0,
            .eps = 1e-5,
            .window = 4,
            .dfly = .{ .draft = 5, .mask_id = 1 },
        },
        .s = s,
        .embed = ones_vd,
        .lm_head = lm_vd,
        .final_norm = ones_d,
        .head_mix = .{ .fn_ = zeros_hc_fn, .base = zeros_hc_base, .scale = zeros_1 },
        .keep_hidden = true,
        .serves_requests = true,
    };
    const drafter = hy4_dfly.Drafter{
        .gpa = testing.allocator,
        .layers = &.{},
        .enorm = ones_d,
        .hnorm = ones_d,
        .eh_proj = .{ .w = zeros_d2d },
        .fusion_gate = zeros_1d,
        .embed_norm = ones_d,
        .hidden_norm = ones_d,
        .correction = .{
            .gate = .{ .w = zeros_d2d },
            .up = .{ .w = zeros_d2d },
            .down = .{ .w = zeros_dd },
        },
        .conf_w = zeros_1d_proj,
        .conf_b = zeros_1,
        .final_norm = ones_d,
    };

    var xfm = @import("../test_support.zig").testTrunk("hy_v4_flash");
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.config.vocab_size = @intCast(vocab);
    xfm.arch_state.hy4flash.model = &m;
    xfm.arch_state.hy4flash.drafter = drafter;
    defer {
        xfm.arch_state.hy4flash.model = null;
        xfm.arch_state.hy4flash.drafter = null;
    }

    var req0: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 1 };
    defer req0.deinit();
    var req1: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 1 };
    defer req1.deinit();
    var kv0 = try KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    kv0.step = 1;
    var kv1 = try KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    kv1.step = 1;
    var off0: usize = 0;
    var off1: usize = 0;

    var empty_tok = @import("../tokenizer.zig").Tokenizer.initEmpty(testing.allocator);
    defer empty_tok.deinit();

    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    defer sch.deinitCleanupQueueForTest();

    const slot0 = try testing.allocator.create(Slot);
    slot0.* = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    defer if (slot0.cleanup_next == null and sch.cleanup_tail != slot0) slot0.deinit();
    slot0.max_tokens = 64;
    const slot1 = try testing.allocator.create(Slot);
    slot1.* = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    defer if (slot1.cleanup_next == null and sch.cleanup_tail != slot1) slot1.deinit();
    slot1.max_tokens = 64;

    var prompt_buf = [_]u32{2};
    const g_base: Generator = .{
        .xfm = &xfm,
        .ctx = .{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .arch_ctx = .{} },
        .tok = &empty_tok,
        .next_token_id = 3,
        .step = 0,
        .max_tokens = 64,
        .sampling = .{ .temperature = 0 },
        .prompt_tokens = 1,
        .completion_tokens = 0,
        .finish_reason = "length",
        .done = false,
        .eos_token_ids = &.{},
        .generated_ids = .empty,
        .timeout_ns = 0,
        .timer = @import("../io_util.zig").Stopwatch.init(testing.io),
        .opts = .{ .max_mtp_ctx = 4096 },
        .prompt_ids_owned = &prompt_buf,
        .drafter_on = true,
        .drafter_copy = false,
        .drafter_policy = Policy.init(.{}, 5),
    };

    slot0.legacy_gen = g_base;
    slot0.legacy_gen.?.ctx.arch_ctx.hy4flash.request = &req0;
    slot1.legacy_gen = g_base;
    slot1.legacy_gen.?.ctx.cache = &kv1;
    slot1.legacy_gen.?.ctx.moe_seq_offset = &off1;
    slot1.legacy_gen.?.ctx.arch_ctx.hy4flash.request = &req1;

    const h0 = try o.result(try o.ones(&.{ 1, dim }, .float32));
    req0.last_hidden = h0;
    const h1 = try o.result(try o.ones(&.{ 1, dim }, .float32));
    req1.last_hidden = h1;
    try testing.expect(hy4_drafter.groupEligible(&slot0.legacy_gen.?));

    // 1. --mtp-max-depth 2 (`range.max_rows = 3`): draft_w clamped to 2 before draftBatch.
    slot0.legacy_gen.?.drafter_policy.range = Range.of(depth_bounds.Bounds{ .max = 2 }, 5);
    slot1.legacy_gen.?.drafter_policy.range = Range.of(depth_bounds.Bounds{ .max = 2 }, 5);
    knobs.draft_batch_calls_for_test = 0;
    knobs.last_draft_w_for_test = 0;
    {
        var batch_buf = [_]*Slot{ slot0, slot1 };
        var batch: []*Slot = &batch_buf;
        const next_toks = [_]u32{ 3, 3 };
        const ctxs = [_]*ForwardCtx{ &slot0.legacy_gen.?.ctx, &slot1.legacy_gen.?.ctx };
        const out = try groupForward(&sch, testing.allocator, &xfm, &batch, &next_toks, &ctxs);
        defer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            testing.allocator.free(out);
        }
        try testing.expectEqual(@as(u64, 1), knobs.draft_batch_calls_for_test);
        try testing.expectEqual(@as(usize, 2), knobs.last_draft_w_for_test);
    }

    // 2. Policy.draftLimit() (`low_stages == 3`, short_drafts = 2): draft_w clamped to 2 before draftBatch.
    slot0.legacy_gen.?.drafter_policy.range = Range.of(.{}, 5);
    slot1.legacy_gen.?.drafter_policy.range = Range.of(.{}, 5);
    slot0.legacy_gen.?.drafter_policy.low_stages = 3;
    slot1.legacy_gen.?.drafter_policy.low_stages = 3;
    {
        var batch_buf = [_]*Slot{ slot0, slot1 };
        var batch: []*Slot = &batch_buf;
        const next_toks = [_]u32{ 3, 3 };
        const ctxs = [_]*ForwardCtx{ &slot0.legacy_gen.?.ctx, &slot1.legacy_gen.?.ctx };
        const out = try groupForward(&sch, testing.allocator, &xfm, &batch, &next_toks, &ctxs);
        defer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            testing.allocator.free(out);
        }
        try testing.expectEqual(@as(u64, 2), knobs.draft_batch_calls_for_test);
        try testing.expectEqual(@as(usize, Policy.short_drafts), knobs.last_draft_w_for_test);
    }

    // 3. drafter_diag = .rows(2): draft_w clamped to 1 before draftBatch.
    slot0.legacy_gen.?.drafter_policy.low_stages = 0;
    slot1.legacy_gen.?.drafter_policy.low_stages = 0;
    slot0.legacy_gen.?.drafter_diag = .{ .rows = 2 };
    slot1.legacy_gen.?.drafter_diag = .{ .rows = 2 };
    {
        var batch_buf = [_]*Slot{ slot0, slot1 };
        var batch: []*Slot = &batch_buf;
        const next_toks = [_]u32{ 3, 3 };
        const ctxs = [_]*ForwardCtx{ &slot0.legacy_gen.?.ctx, &slot1.legacy_gen.?.ctx };
        const out = try groupForward(&sch, testing.allocator, &xfm, &batch, &next_toks, &ctxs);
        defer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            testing.allocator.free(out);
        }
        try testing.expectEqual(@as(u64, 3), knobs.draft_batch_calls_for_test);
        try testing.expectEqual(@as(usize, 1), knobs.last_draft_w_for_test);
    }

    // 4. Both slots with rem <= 1: skips draftBatch completely and falls back to plainBatchedForward.
    slot0.legacy_gen.?.drafter_diag = .off;
    slot1.legacy_gen.?.drafter_diag = .off;
    slot0.legacy_gen.?.max_tokens = slot0.legacy_gen.?.completion_tokens + 1;
    slot1.legacy_gen.?.max_tokens = slot1.legacy_gen.?.completion_tokens + 1;
    {
        var batch_buf = [_]*Slot{ slot0, slot1 };
        var batch: []*Slot = &batch_buf;
        const next_toks = [_]u32{ 3, 3 };
        const ctxs = [_]*ForwardCtx{ &slot0.legacy_gen.?.ctx, &slot1.legacy_gen.?.ctx };
        const out = try groupForward(&sch, testing.allocator, &xfm, &batch, &next_toks, &ctxs);
        defer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            testing.allocator.free(out);
        }
        try testing.expectEqual(@as(u64, 3), knobs.draft_batch_calls_for_test);
        try testing.expectEqual(@as(usize, 2), out.len);
    }

    // 5. max_tokens remaining: slot0 has rem = 2 (1 draft), slot1 has rem = 1 (excluded => nd = 1, draft_w = 1).
    slot0.legacy_gen.?.max_tokens = slot0.legacy_gen.?.completion_tokens + 2;
    slot1.legacy_gen.?.max_tokens = slot1.legacy_gen.?.completion_tokens + 1;
    {
        var batch_buf = [_]*Slot{ slot0, slot1 };
        var batch: []*Slot = &batch_buf;
        const next_toks = [_]u32{ 3, 3 };
        const ctxs = [_]*ForwardCtx{ &slot0.legacy_gen.?.ctx, &slot1.legacy_gen.?.ctx };
        const out = try groupForward(&sch, testing.allocator, &xfm, &batch, &next_toks, &ctxs);
        defer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            testing.allocator.free(out);
        }
        try testing.expectEqual(@as(u64, 4), knobs.draft_batch_calls_for_test);
        try testing.expectEqual(@as(usize, 1), knobs.last_draft_w_for_test);
        // slot1 was excluded from drafting and returned as a plain logit row.
        try testing.expectEqual(@as(usize, 1), out.len);
        try testing.expectEqual(@as(usize, 1), batch.len);
    }
}
