const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
const generate_mod = @import("generate.zig");
const spec_commit = @import("spec_commit.zig");
const spec_commit_core = @import("spec/commit.zig");
const spec_types = @import("spec_types.zig");
const mtp_policy = @import("mtp_policy.zig");
const group_planner = @import("mtp_group_planner.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const timeline = @import("timeline_trace.zig");
const mlx = @import("tensor.zig");
const api = @import("tensor/api.zig");
const plan_api = @import("tensor/plan/plan_api.zig");
const mtp_gate = @import("mtp_gate.zig");
const mtp_acceptance = @import("mtp_acceptance.zig");
const mtp_lookup = @import("mtp_lookup.zig");
const mtp_mod = @import("mtp.zig");
const mtp_plan = @import("mtp_plan.zig");
const round_cost = @import("round_cost.zig");
const sampler = @import("sampler.zig");
const model_handle = @import("model_handle.zig");
const trunk = @import("trunk.zig");
const CommittedArgmax = spec_types.CommittedArgmax;
const DrafterStepResult = Generator.DrafterStepResult;
const ForwardCtx = model_handle.ForwardCtx;
const Generator = generate_mod.Generator;
const MtpHeadRef = generate_mod.MtpHeadRef;
const MtpHistStash = spec_types.MtpHistStash;
const MtpPreDraft = spec_types.MtpPreDraft;
const MtpSerialExit = spec_types.MtpSerialExit;
const MTP_EV_WARMUP_ROUNDS = mtp_policy.MTP_EV_WARMUP_ROUNDS;
const MtpCostSource = mtp_policy.MtpCostSource;
const MtpRoundPlan = spec_types.MtpRoundPlan;
const SubLap = mtp_policy.SubLap;
const Trunk = trunk.Trunk;
const BiasController = @import("expert_bias/controller.zig").BiasController;
const arch_state = @import("arch/handle.zig");
const arch_cooler = @import("arch/handle.zig");
const expectError = @import("test_expect.zig").expectError;
const isEosId = spec_types.isEosId;
const mtpAdaptiveEnabled = spec_types.mtpAdaptiveEnabled;
const mtpAdaptiveSerialEnabled = mtp_policy.mtpAdaptiveSerialEnabled;
const mtpAdaptiveSerialTickFor = mtp_policy.mtpAdaptiveSerialTickFor;
const mtpCostTableEnabled = mtp_policy.mtpCostTableEnabled;
const mtpEmaMs = mtp_policy.mtpEmaMs;
const mtpPinnedDepth = spec_types.mtpPinnedDepth;
const mtpRoundOff0 = spec_types.mtpRoundOff0;
const mtpTraceEnabled = mtp_policy.mtpTraceEnabled;
const testing = std.testing;

comptime {
    std.debug.assert(mtp_lookup.MAX_DRAFT_STRONG <= mtp_mod.MAX_DEPTH);
}
const verifyArgmax = spec_types.verifyArgmax;
const verifyRows2d = spec_types.verifyRows2d;

var mtp_trace_sync_env: ?bool = null;

/// Lazy log-confidence of one MTP draft: `logits[draft] − logsumexp(logits)`
/// = log p_head(draft). Two vocab reductions on the head's own (draft-head)
/// logits — must be built BEFORE the caller frees the logits handle (lazy
/// graphs hold their inputs internally). Returns a `[1]`-shaped lazy array.
pub fn draftConfidenceGraph(logits: mlx.mlx_array, draft_id: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var lse = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lse);
    try mlx.check(mlx.mlx_logsumexp_axis(&lse, logits, -1, false, s));
    var taken = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken);
    try mlx.check(mlx.mlx_take_axis(&taken, logits, draft_id, -1, s));
    const flat = [_]c_int{1};
    var t_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t_flat);
    try mlx.check(mlx.mlx_reshape(&t_flat, taken, &flat, 1, s));
    var l_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(l_flat);
    try mlx.check(mlx.mlx_reshape(&l_flat, lse, &flat, 1, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_subtract(&out, t_flat, l_flat, s));
    return out;
}

/// `draftConfidenceGraph` of a draft off the rerank shortlist, over its candidates alone.
pub fn shortlistConfidenceGraph(sl: mtp_mod.Shortlist, draft_id: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var draft_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(draft_u32);
    try mlx.check(mlx.mlx_astype(&draft_u32, draft_id, .uint32, s));
    var is_draft = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(is_draft);
    try mlx.check(mlx.mlx_equal(&is_draft, sl.cands, draft_u32, s));
    var at = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(at);
    try mlx.check(mlx.mlx_argmax_axis(&at, is_draft, -1, true, s));
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_astype(&logits, sl.exact, .float32, s));
    return draftConfidenceGraph(logits, at, s);
}

var indirect_chain_env: ?bool = null;
var fallback_warned: bool = false;

/// Encodes Qwen4 (`qwen4_exp` + `qwen4_moe`) chunk-B drafting immediately after chunk A behind
/// `sushi_mtp_indirect_gate_chain` so there is zero mid-draft CPU round-trip between chunk A and chunk B.
/// Returns `null` to fall back to `readChainConfidence` when unavailable or disabled (`SUSHI_MTP_INDIRECT=0`).
pub fn extendChunkIndirect(
    self: *Generator,
    allocator: std.mem.Allocator,
    chain: *MtpPreDraft,
    m_lo: u32,
    m_max: u32,
    tau_ln: f32,
    s: mlx.mlx_stream,
) !?struct { extended: bool, sync_ns: u64 } {
    if (!mtp_gate.envEnabled(&indirect_chain_env, "SUSHI_MTP_INDIRECT")) return null;
    if (!mlx.engine.isActive() or !mlx.streamIsGpu(s) or plan_api.recording() or self.xfm.config.kv_offload_active) return null;
    if (chain.lookup or m_lo == 0 or m_max <= m_lo or chain.conf_arrs == null or chain.n_conf < m_lo) return null;
    if (m_max > mtp_mod.MAX_DEPTH or chain.n_drafted != m_lo) return error.MtpDepthRange;
    const mc = &(self.mtp_cache orelse return null);
    const banks = self.xfm.mtp_chain_buffers orelse return null;
    const gate_slots: u32 = mtp_gate.max_gate_slots * (m_max - m_lo);
    const total_words: usize = @as(usize, gate_slots) * 3;
    const full_cpu = try allocator.alloc(u32, total_words);
    defer allocator.free(full_cpu);
    @memset(full_cpu, 0);
    const cond_buf = banks.cond;
    const full_buf = banks.full;
    const count_out = banks.count;
    // Drain a previous failed round before reusing its CPU-written template.
    _ = try api.core_mod.hostBytes(try api.core_mod.ready(full_buf));
    const draw_snap = self.sampling.draw;
    try api.beginNoKick();
    defer api.endNoKick();
    {
        const glue = try arch_cooler.beginGlue(self.xfm);
        errdefer glue.abort();
        {
            const cat = try api.concat(chain.conf_arrs.?[0..m_lo], 0);
            defer api.free(cat);
            const conf_vec = try api.astype(cat, .float32);
            defer api.free(conf_vec);
            try mtp_gate.encodeChainGate(conf_vec, full_buf, cond_buf, count_out, m_lo, m_max, @intCast(total_words), tau_ln);
        }
        try glue.end();
    }

    const gate_open = try api.beginDispatchGate(cond_buf, 0, full_cpu, gate_slots);
    if (!gate_open) return null;
    errdefer {
        self.sampling.draw = draw_snap;
        mc.truncate(chain.off0 + m_lo, s) catch {};
    }
    var closed = false;
    defer if (!closed) {
        _ = api.endDispatchGate();
    };
    try mtpChainBuild(self, chain, m_lo, m_max);
    for (chain.draft_arrs[m_lo..m_max]) |arr| try mlx.engine.settleNow(arr);
    for (chain.conf_arrs.?[m_lo..chain.n_conf]) |arr| try mlx.engine.settleNow(arr);
    if (chain.q_probs) |qs| for (qs[m_lo..chain.n_qp]) |arr| try mlx.engine.settleNow(arr);
    const gate_res = api.endDispatchGate();
    closed = true;

    try api.writeSharedWords(full_buf, 0, full_cpu);

    if (gate_res.bad > 0 and !fallback_warned) {
        fallback_warned = true;
        log.warn("[mtp] indirect chain gate encountered {d} non-indirectable dispatch(es); using direct dispatch for this round\n", .{gate_res.bad});
    }

    var sync_watch = io_util.Stopwatch.init(self.timer.io);
    try api.evalAll(&.{count_out});
    const sync_ns = sync_watch.read();
    const got = (try api.hostResult(u32, count_out, null))[0];
    if (got != m_max and got != m_lo) return error.MtpDepthRange;
    const extended = got == m_max;

    if (extended) {
        chain.m = m_max;
        self.mtp_ext.rounds += 1;
        self.mtp_ext.dry_streak = 0;
    } else {
        chain.m = m_lo;
        self.mtp_ext.dry_streak +|= 1;
        self.sampling.draw = draw_snap;
        try mc.truncate(chain.off0 + m_lo, s);
        for (chain.draft_arrs[m_lo..chain.n_drafted]) |*slot| {
            if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
            slot.* = .{ .ctx = null };
        }
        chain.n_drafted = @min(chain.n_drafted, m_lo);
        for (chain.conf_arrs.?[m_lo..chain.n_conf]) |*slot| {
            if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
            slot.* = .{ .ctx = null };
        }
        chain.n_conf = m_lo;
        if (chain.q_probs) |slots| {
            for (slots[m_lo..chain.n_qp]) |*slot| {
                if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
                slot.* = .{ .ctx = null };
            }
            chain.n_qp = @min(chain.n_qp, m_lo);
        }
    }
    return .{ .extended = extended, .sync_ns = sync_ns };
}

/// ONE bounded GPU round-trip that realizes the first `out.len` draft ids
/// (needed on the CPU later anyway) plus their confidences
/// `ln p_head(draft_i)`: the chunk-A boundary sync, or a biased verify's.
fn readChainConfidence(xfm: *Trunk, draft_arrs: []const mlx.mlx_array, conf_arrs: []const mlx.mlx_array, s: mlx.mlx_stream, out: []f32) !void {
    const glue = try arch_cooler.beginGlue(xfm);
    errdefer glue.abort();
    var conf_vec = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(conf_vec);
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (conf_arrs) |arr| _ = mlx.mlx_vector_array_append_value(vec, arr);
        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
        try mlx.check(mlx.mlx_astype(&conf_vec, cat, .float32, s));
    }
    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        for (draft_arrs) |arr| _ = mlx.mlx_vector_array_append_value(eval_vec, arr);
        _ = mlx.mlx_vector_array_append_value(eval_vec, conf_vec);
        try mlx.check(mlx.mlx_async_eval(eval_vec));
    }
    try mlx.check(mlx.mlx_array_eval(conf_vec));
    const data = mlx.mlx_array_data_float32(conf_vec) orelse return error.TensorArrayDataNull;
    @memcpy(out, data[0..conf_arrs.len]);
    _ = mlx.mlx_array_free(conf_vec);
    conf_vec = .{ .ctx = null };
    try glue.end();
}

/// Allocate one request-local categorical draw index while the lazy MTP
/// graph is built. The same counter covers draft and correction samples,
/// including cross-round pre-drafts, so no two keyed draws reuse a key.
/// An argmax depth draws nothing.
pub fn mtpSamplingDraw(self: *Generator, params: sampler.SamplingParams) sampler.SamplingParams {
    return spec_commit.positionDraw(&self.sampling.draw, params);
}

/// The draft sampler's draw at chain depth `step`: by position (`mtp_policy.mtpDrawsAtPositions`), else the next request-local
/// index (`mtpSamplingDraw`).
pub fn mtpDraftDraw(self: *Generator, params: sampler.SamplingParams, step: u32) sampler.SamplingParams {
    if (!mtp_policy.mtpDrawsAtPositions(self)) return mtpSamplingDraw(self, params);
    return spec_commit.positionDrawAt(self.sampling.draw, params, step);
}

/// Allocate an empty draft chain for `plan` (nothing built yet).
pub fn mtpChainInit(self: *Generator, allocator: std.mem.Allocator, plan: MtpRoundPlan, t1: u32) !MtpPreDraft {
    if (plan.m_hi > mtp_mod.MAX_DEPTH) return error.MtpDepthRange;
    var eff_plan = plan;
    if (self.mtp) |head| if (head.localHistoryWindow(self.xfm)) |win| {
        const wmax: u32 = @intCast(@max(@min(win.max_tokens, mtp_mod.MAX_DEPTH), 1));
        eff_plan.m_hi = @min(eff_plan.m_hi, wmax);
        eff_plan.m_lo = @min(eff_plan.m_lo, eff_plan.m_hi);
    };
    _ = try self.mtpResetLocalWindowIfNeeded(eff_plan.m_hi);
    const consider_ext = eff_plan.m_hi > eff_plan.m_lo;
    const draft_sampling = mtp_policy.mtpDraftSampling(self);
    const sharp_drafts = !sampler.isGreedyTemperature(draft_sampling.temperature);
    const drafts = try allocator.alloc(u32, eff_plan.m_hi);
    errdefer allocator.free(drafts);
    // A biased verify reads every draft's confidence; a grouped one has no row shifts to take it.
    const n_conf = if (!self.mtp_batch_head and arch_cooler.cacheBiasCtrl(self.xfm) != null) eff_plan.m_hi else if (consider_ext) eff_plan.m_lo else 0;
    const conf_arrs: ?[]mlx.mlx_array = if (n_conf > 0) try allocator.alloc(mlx.mlx_array, n_conf) else null;
    errdefer if (conf_arrs) |slots| allocator.free(slots);
    const q_probs: ?[]mlx.mlx_array = if (mtp_policy.mtpKeepsDraftProbs(draft_sampling, mtp_policy.mtpDrawsAtPositions(self))) try allocator.alloc(mlx.mlx_array, eff_plan.m_hi) else null;
    errdefer if (q_probs) |slots| allocator.free(slots);
    const t1_i32: i32 = @intCast(t1);
    const t1_shape = [_]c_int{1};
    const glue = try arch_cooler.beginGlue(self.xfm);
    errdefer glue.abort();
    var t1_arr = try mlx.newData(&t1_i32, &t1_shape, .int32);
    errdefer _ = mlx.mlx_array_free(t1_arr);
    try glue.keep(&t1_arr);
    try glue.end();
    return .{
        .plan = eff_plan,
        .off0 = mtpRoundOff0(self.mtp_hist_stash, self.mtp_cache.?.step()),
        .head_input_rows = @intCast(1 + if (self.mtp_hist_stash) |stash| stash.n else @as(usize, 0)),
        .t1 = t1,
        .t1_arr = t1_arr,
        .drafts = drafts,
        .draft_arrs = undefined,
        .n_drafted = 0,
        .conf_arrs = conf_arrs,
        .n_conf = 0,
        .q_probs = q_probs,
        .n_qp = 0,
        .sampled = sharp_drafts,
        .h_chain = null,
        .m = eff_plan.m_lo,
    };
}

/// May a lookup stand in for this request's next solo MTP chain? Disabled when lookup is
/// off, there is no MTP head, or the request is mid-batched-head build (grouped rounds run
/// `mtpGroupLookupChain` directly in `mtp_tick.zig`). Returning to solo after planner
/// ownership re-enables lookup cleanly.
pub fn mtpLookupAllowed(self: *const Generator) bool {
    if (self.opts.lookup_disabled) return false;
    return self.mtp != null and !self.mtp_batch_head;
}

/// The width the lookup gate prices the MTP chain at: the one its rounds have been drafting,
/// inside this plan. A two-chunk plan's rounds extend past `m_lo`, and their acceptance with them.
pub fn mtpLookupPriceWidth(plan: MtpRoundPlan, drafted_ema: f32) u32 {
    const drafted: u32 = @intFromFloat(@round(std.math.clamp(drafted_ema, 0, @as(f32, @floatFromInt(mtp_mod.MAX_DEPTH)))));
    return std.math.clamp(drafted, plan.m_lo, @max(plan.m_lo, plan.m_hi));
}

/// Price a lookup round into the table's lookup row: the wall since the previous round
/// ended, the quantity the width grid stores. No sample before the regime clock runs.
pub fn mtpLookupObserve(self: *Generator, drafts: u32, tokens: u32) void {
    const ns = self.mtp_regime_clock.read(self.timer.read(), self.work_epoch) orelse return;
    const ms = @as(f32, @floatFromInt(ns)) / @as(f32, std.time.ns_per_ms);
    _ = self.xfm.spec.round_cost.observeLookup(drafts, self.mtpKvLen(), ms, @floatFromInt(tokens), self.spec_cost_solo);
}

/// Both rounds in the planner's EV cost units: the MTP chain at `width` as the planner
/// prices it, a lookup of k drafts from the measured lookup row, else as the MTP round
/// at k without its k head steps (the same k + 1 verify rows).
pub fn mtpLookupCostsFor(src: MtpCostSource, width: u32) mtp_lookup.Costs {
    var c = mtp_lookup.Costs{ .mtp = src.roundCost(width, false), .lookup = undefined };
    for (&c.lookup, 0..) |*x, ki| {
        const k: u32 = @intCast(ki);
        const measured: ?f32 = if (src.fromTable()) src.table.?.lookupMs(k, src.bucket) else null;
        x.* = if (measured) |ms| ms * src.scale else @max(@as(f32, 1.0), src.roundCost(k, false) - @as(f32, @floatFromInt(k)) * src.costs.draft);
    }
    return c;
}

/// Count a round's accepted drafts toward its kind and that kind's EMA.
pub fn mtpRoundAcceptObserve(self: *Generator, lookup: bool, drafted: u32, accepted: u32) void {
    if (lookup) {
        self.mtp_lookup.streak = accepted == drafted;
        self.mtp_lookup.accepted += accepted;
        self.mtp_lookup.ema = mtp_lookup.emaStep(self.mtp_lookup.ema, accepted);
    } else {
        self.mtp_accepted_tokens += accepted;
        self.mtp_lookup.round_ema = mtp_lookup.emaStep(self.mtp_lookup.round_ema, accepted);
        self.mtp_lookup.round_drafted_ema = mtp_lookup.emaStep(self.mtp_lookup.round_drafted_ema, drafted);
        self.mtp_lookup.ema = mtp_lookup.driftStep(self.mtp_lookup.ema);
    }
}

/// The committed-token index, synced to `generated_ids`.
pub fn mtpLookupIndex(self: *Generator, allocator: std.mem.Allocator) !*mtp_lookup.Index {
    return self.ensureLookupIndex(allocator);
}

/// Pure lookup-draft selection shared by solo and grouped MTP lookup chains: applies
/// `--mtp-lookup-max-depth` (wide cap for strong copies) vs `--mtp-max-depth` (weak cap for
/// shorter matches) *before* `mtp_lookup.gate` prices the round, then enforces `--mtp-min-depth`
/// against the hardware/group verify budget.
pub fn mtpSelectLookupDraft(
    match: ?mtp_lookup.Match,
    base_draft_cap: u32,
    bounds: depth_bounds.Bounds,
    group_max_width: ?u32,
    remaining: u32,
    lookup_ema: f32,
    round_ema: f32,
    streak: bool,
    costs: mtp_lookup.Costs,
) ?struct { k: u32, suffix: u32, draft: []const u32 } {
    if (remaining == 0) return null;
    const base_cap = depth_bounds.lookupCap(base_draft_cap, bounds);
    const lookup_cap = if (group_max_width) |w| @min(base_cap, w) else base_cap;
    if (lookup_cap == 0) return null;
    const weak_cap = if (bounds.max != 0) @min(base_draft_cap, bounds.max) else lookup_cap;
    const capped = mtp_lookup.capMatch(match, lookup_cap, weak_cap) orelse return null;
    const k = mtp_lookup.gate(capped, remaining, lookup_ema, round_ema, streak, costs);
    const floor_cap = if (group_max_width) |w| @min(base_draft_cap, w) else base_draft_cap;
    if (k == 0 or k < depth_bounds.floorFor(bounds, floor_cap)) return null;
    return .{ .k = k, .suffix = capped.suffix, .draft = capped.draft[0..k] };
}

fn mtpBuildLookupChain(self: *Generator, allocator: std.mem.Allocator, plan: MtpRoundPlan, t1: u32, group_max_width: ?u32) !?MtpPreDraft {
    const idx = try mtpLookupIndex(self, allocator);
    const remaining: u32 = @intCast(self.max_tokens -| self.completion_tokens -| 1);
    if (remaining == 0) return null;
    const bounds = depth_bounds.shared().active;
    const base_draft_cap = mtp_policy.mtpLookupDraftCap(&self.xfm.config);
    const base_cap = depth_bounds.lookupCap(base_draft_cap, bounds);
    const lookup_cap = if (group_max_width) |w| @min(base_cap, w) else base_cap;
    if (lookup_cap == 0) return null;
    const got = idx.matchBest(t1, lookup_cap) orelse return null;
    const kv = self.mtpKvLen();
    const src = MtpCostSource.init(self.mtp_ev_costs, kv, if (mtpCostTableEnabled()) &self.xfm.spec.round_cost else null);
    const price_width = if (group_max_width != null) plan.m_lo else mtpLookupPriceWidth(plan, self.mtp_lookup.round_drafted_ema);
    const sel = mtpSelectLookupDraft(
        got,
        base_draft_cap,
        bounds,
        group_max_width,
        remaining,
        self.mtp_lookup.ema,
        self.mtp_lookup.round_ema,
        self.mtp_lookup.streak,
        mtpLookupCostsFor(src, price_width),
    ) orelse return null;
    const k = sel.k;
    const Once = struct {
        var logged = false;
    };
    if (!Once.logged) {
        Once.logged = true;
        log.info("[mtp] prompt-lookup drafts engaged: k={d} suffix={d}\n", .{ k, sel.suffix });
    }
    // No MTP chain consumes the stash this round; left pending, it would grow
    // across lookup rounds into one oversized head forward.
    try self.mtpApplyStash();
    const drafts = try allocator.alloc(u32, k);
    errdefer allocator.free(drafts);
    @memcpy(drafts, sel.draft);
    var draft_arrs: [mtp_mod.MAX_DEPTH]mlx.mlx_array = undefined;
    var made: usize = 0;
    errdefer for (draft_arrs[0..made]) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    const glue = try arch_cooler.beginGlue(self.xfm);
    errdefer glue.abort();
    const one = [_]c_int{1};
    for (drafts, draft_arrs[0..k]) |d, *arr| {
        const v: i32 = @intCast(d);
        arr.* = try mlx.newData(&v, &one, .int32);
        made += 1;
        try glue.keep(arr);
    }
    const t1_i32: i32 = @intCast(t1);
    var t1_arr = try mlx.newData(&t1_i32, &one, .int32);
    errdefer _ = mlx.mlx_array_free(t1_arr);
    try glue.keep(&t1_arr);
    try glue.end();
    var lplan = plan;
    lplan.m_lo = k;
    lplan.m_hi = k;
    lplan.width_trial = false;
    return .{
        .plan = lplan,
        .off0 = mtpRoundOff0(self.mtp_hist_stash, self.mtp_cache.?.step()),
        .head_input_rows = 0,
        .t1 = t1,
        .t1_arr = t1_arr,
        .drafts = drafts,
        .draft_arrs = draft_arrs,
        .n_drafted = k,
        .conf_arrs = null,
        .n_conf = 0,
        .q_probs = null,
        .n_qp = 0,
        .h_chain = null,
        .m = k,
        .lookup = true,
    };
}

/// A chain of the context's continuation after `t1`, or null when the gate
/// prefers the MTP head.
pub fn mtpLookupChain(self: *Generator, allocator: std.mem.Allocator, plan: MtpRoundPlan, t1: u32) !?MtpPreDraft {
    if (!mtpLookupAllowed(self)) return null;
    return mtpBuildLookupChain(self, allocator, plan, t1, null);
}

/// Grouped prompt-lookup copy-drafting for one slot inside `runBatchedMtpHeadTick`:
/// fills up to `max_width` draft tokens directly from the committed prompt/output index
/// at zero MTP head cost, or returns null so the slot rides the batched MTP head step.
pub fn mtpGroupLookupChain(self: *Generator, allocator: std.mem.Allocator, plan: MtpRoundPlan, t1: u32, max_width: u32) !?MtpPreDraft {
    if (self.opts.lookup_disabled or self.mtp == null or max_width == 0) return null;
    return mtpBuildLookupChain(self, allocator, plan, t1, max_width);
}

/// Build draft steps [from..to) of `chain` — graph construction only, no
/// sync; the caller dispatches. Each step's sampled token ([1] lazy
/// array) feeds the next step's embedding lookup; the MTP post-norm
/// hidden chains as the next h_prev. Step 0 merges the deferred history
/// append (consumes `self.mtp_hist_stash`); a chunk-B call resumes from
/// `chain.h_chain`.
pub fn mtpChainBuild(self: *Generator, chain: *MtpPreDraft, from: u32, to: u32) !void {
    const late_was = mlx.engine.lateWhere("an MTP draft chain");
    defer _ = mlx.engine.lateWhere(late_was);
    const xfm = self.xfm;
    const s = xfm.s;
    const head = self.mtp.?;
    const mc = &self.mtp_cache.?;
    const mtp_mrope_ctx = self.mtpMropeContext();
    const rerank_drafts = head.canRerankDrafts();
    std.debug.assert(chain.n_drafted == from);
    var i: u32 = from;
    while (i < to) : (i += 1) {
        const draft_sampling = mtp_policy.mtpDraftSampling(self);
        const h_prev_arg: mlx.mlx_array = if (chain.h_chain) |h| h else self.last_hidden;
        const prev_tok_arr: mlx.mlx_array = if (i == 0) chain.t1_arr else chain.draft_arrs[i - 1];
        // Rerank drafts skip the head's own logits projection entirely:
        // the token comes off the coarse readout's re-scored shortlist,
        // greedily (argmax) or sampled from a q over those 32 rows.
        const path = mtpDraftStepPath(
            rerank_drafts,
            !sampler.isGreedyTemperature(draft_sampling.temperature),
            i < chain.plan.m_lo and chain.plan.m_lo < chain.plan.m_hi,
        );
        const use_rerank = path != .full_logits;
        // `want_logits: bool` could not tell a rerank draft from a history
        // append: both skip the vocab projection, but the draft still needs
        // the vector that projection would have consumed.
        const want: mtp_mod.StepWant = if (use_rerank) .mixed else .logits;
        var step_out = if (i == 0 and self.mtp_hist_stash != null) blk: {
            // Deferred history append (stashed at the END of the
            // previous round, Phase 5a) merged into this chain's first
            // draft: ONE (n+1)-row head forward appends the
            // committed-history entries AND the first draft entry,
            // replacing the old per-round appendHistory forward. RoPE
            // offsets and cache-append order are byte-identical to the
            // appendHistory-then-stepArr sequence (pinned by the merged-
            // forward equivalence test in mtp.zig).
            var st = self.mtp_hist_stash.?;
            self.mtp_hist_stash = null;
            defer st.deinit();
            // Drop the previous round's stale draft tail — the old
            // Phase 5a truncate, moved to consume time (offset-only).
            try mc.truncate(st.off0, s);
            const glue_cat = try arch_cooler.beginGlue(xfm);
            errdefer glue_cat.abort();
            var merged_ids = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(merged_ids);
            var merged_hidden = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(merged_hidden);
            {
                const idv = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(idv);
                _ = mlx.mlx_vector_array_append_value(idv, st.ids);
                _ = mlx.mlx_vector_array_append_value(idv, prev_tok_arr);
                try mlx.check(mlx.mlx_concatenate_axis(&merged_ids, idv, 0, s));
                const hv = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(hv);
                _ = mlx.mlx_vector_array_append_value(hv, st.hidden);
                _ = mlx.mlx_vector_array_append_value(hv, h_prev_arg);
                try mlx.check(mlx.mlx_concatenate_axis(&merged_hidden, hv, 1, s));
            }
            try glue_cat.keep(&merged_ids);
            try glue_cat.keep(&merged_hidden);
            try glue_cat.end();
            var merged_host: [mtp_mod.MAX_DEPTH + 2]u32 = undefined;
            @memcpy(merged_host[0..st.n], st.host_ids[0..st.n]);
            merged_host[st.n] = chain.t1;
            break :blk try head.forward(xfm, mc, merged_ids, merged_hidden, @intCast(st.off0), want, mtp_mrope_ctx, merged_host[0 .. st.n + 1]);
        } else try head.forward(xfm, mc, prev_tok_arr, h_prev_arg, @intCast(chain.off0 + i), want, mtp_mrope_ctx, if (i == 0) &[_]u32{chain.t1} else null);
        errdefer {
            if (step_out.logits.ctx != null) _ = mlx.mlx_array_free(step_out.logits);
            _ = mlx.mlx_array_free(step_out.hidden_next);
        }
        // A `.mixed` step that publishes `rerank_x` means `hidden_next` is
        // NOT what the lm_head consumes — on qwen4_exp it is the pre-mixer
        // `[B,S,hc*H]` stream and the mixer output is the rerank input.
        // Feeding the wrong one is a shape error, not a wrong answer.
        defer if (step_out.rerank_x.ctx != null) {
            _ = mlx.mlx_array_free(step_out.rerank_x);
        };
        if (use_rerank and (chain.sampled or chain.keepsConf(i))) {
            const rerank_x = if (step_out.rerank_x.ctx != null) step_out.rerank_x else step_out.hidden_next;
            if (try head.draftShortlist(xfm, rerank_x, draft_sampling.suppress_mask)) |shortlist| {
                var sl = shortlist;
                defer sl.deinit();
                const glue_sl = try arch_cooler.beginGlue(xfm);
                errdefer glue_sl.abort();
                const at = mtpDraftDraw(self, draft_sampling, i);
                if (chain.q_probs) |slots| {
                    const prop = try sampler.shortlistProposal(sl, at, s);
                    chain.draft_arrs[i] = prop.id;
                    chain.n_drafted = i + 1;
                    slots[i] = prop.q;
                    chain.n_qp = i + 1;
                    try glue_sl.keep(&slots[i]);
                } else {
                    chain.draft_arrs[i] = try sampler.shortlistDraw(sl, at, s);
                    chain.n_drafted = i + 1;
                }
                if (chain.keepsConf(i)) {
                    chain.conf_arrs.?[i] = try shortlistConfidenceGraph(sl, chain.draft_arrs[i], s);
                    chain.n_conf = i + 1;
                    try glue_sl.keep(&chain.conf_arrs.?[i]);
                }
                try glue_sl.keep(&chain.draft_arrs[i]);
                try glue_sl.end();
            } else {
                // The coarse head just retired: propose greedily and hand
                // the verify the one-hot q that proposal really has.
                const id = try head.draftSelect(xfm, rerank_x, draft_sampling.suppress_mask);
                try argmaxDraftIntoChain(xfm, id, chain, i, xfm.lmHeadRows(), s);
            }
        } else if (use_rerank) {
            const rerank_x = if (step_out.rerank_x.ctx != null) step_out.rerank_x else step_out.hidden_next;
            chain.draft_arrs[i] = try head.draftSelect(xfm, rerank_x, draft_sampling.suppress_mask);
        } else {
            const glue_step = try arch_cooler.beginGlue(xfm);
            errdefer glue_step.abort();
            if (chain.q_probs) |slots| {
                const prop = try sampler.logitsStepProposal(step_out.logits, mtpSamplingDraw(self, draft_sampling), s);
                try recordChainProposal(chain, slots, i, prop.id, prop.q, glue_step);
            } else {
                chain.draft_arrs[i] = try sampler.sampleTokenLazy(step_out.logits, mtpDraftDraw(self, draft_sampling, i), s);
                chain.n_drafted = i + 1;
            }
            if (chain.keepsConf(i)) {
                chain.conf_arrs.?[i] = try draftConfidenceGraph(step_out.logits, chain.draft_arrs[i], s);
                chain.n_conf = i + 1;
                try glue_step.keep(&chain.conf_arrs.?[i]);
            }
            try glue_step.keep(&chain.draft_arrs[i]);
            try glue_step.end();
        }
        chain.n_drafted = i + 1;
        if (step_out.logits.ctx != null) _ = mlx.mlx_array_free(step_out.logits);
        step_out.logits = .{ .ctx = null };
        if (chain.h_chain) |h_old| _ = mlx.mlx_array_free(h_old);
        chain.h_chain = step_out.hidden_next;
        step_out.hidden_next = .{ .ctx = null };
    }
}

/// Fire the chain's built graphs [from..to) at the GPU (async, no
/// sync) so the head chain computes while the CPU builds the round's
/// remaining graphs. Chunk-A dispatches (from == 0) on two-chunk plans
/// also carry the confidence graphs and the chain hidden, so a
/// consume-time extension decision reads materialized arrays (near-free
/// sync) and chunk B resumes from a realized buffer. Dispatch timing
/// only — lazy sampling ops bind their PRNG key at graph BUILD time, so
/// values are identical.
pub fn mtpChainDispatch(chain: *const MtpPreDraft, from: u32, to: u32) !void {
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    for (chain.draft_arrs[from..to]) |arr| _ = mlx.mlx_vector_array_append_value(ev, arr);
    if (chain.q_probs) |slots| {
        for (slots[from..to]) |arr| _ = mlx.mlx_vector_array_append_value(ev, arr);
    }
    if (from == 0) {
        if (chain.conf_arrs) |slots| {
            for (slots[0..chain.n_conf]) |arr| _ = mlx.mlx_vector_array_append_value(ev, arr);
            if (chain.h_chain) |h| _ = mlx.mlx_vector_array_append_value(ev, h);
        }
    }
    try mlx.check(mlx.mlx_async_eval(ev));
}

// One async eval over every row's built draft graphs so the chain runs while the CPU builds
// the verify; a lazy sampling op binds its PRNG key at graph build, so the drafts do not move.
pub fn mtpChainDispatchBatched(chains: []const MtpPreDraft) !void {
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    var any = false;
    for (chains) |chain| {
        const to = chain.n_drafted;
        if (chain.lookup or to == 0) continue;
        any = true;
        for (chain.draft_arrs[0..to]) |arr| _ = mlx.mlx_vector_array_append_value(ev, arr);
        if (chain.q_probs) |slots| {
            for (slots[0..@min(to, chain.n_qp)]) |arr| _ = mlx.mlx_vector_array_append_value(ev, arr);
        }
        if (chain.conf_arrs) |slots| {
            for (slots[0..chain.n_conf]) |arr| _ = mlx.mlx_vector_array_append_value(ev, arr);
            if (chain.h_chain) |h| _ = mlx.mlx_vector_array_append_value(ev, h);
        }
    }
    if (!any) return;
    try mlx.check(mlx.mlx_async_eval(ev));
}

pub fn mtpDraftActiveRows(chains: []const MtpPreDraft, step: u32, indices: []usize) usize {
    var n: usize = 0;
    for (chains, 0..) |chain, row| {
        if (chain.lookup or step < chain.n_drafted or step >= chain.m) continue;
        indices[n] = row;
        n += 1;
    }
    return n;
}

pub fn mtpDraftStepPath(can_rerank: bool, sampled: bool, conf_needed: bool) DraftStepPath {
    // The chunk-A extension gate wants ln p_head(draft) over the whole
    // head, which the shortlist cannot answer.
    if (conf_needed or !can_rerank) return .full_logits;
    return if (sampled) .rerank_sampled else .rerank_greedy;
}

/// Whether this row drafts through the rerank shortlist at `step`. Greedy and
/// sampled rerank rows share the group: same coarse readout, same
/// `.mixed_last_row` head forward, only the tail over the 32 candidates
/// differs — so a mixed sampled/greedy workload does not split the step into
/// two head forwards.
pub fn mtpRowRerankMode(g: *Generator, c: *const MtpPreDraft, step: u32) bool {
    const conf_needed = c.conf_arrs != null and step < c.plan.m_lo;
    return mtpDraftStepPath(g.mtp.?.canRerankDrafts(), c.sampled, conf_needed) != .full_logits;
}

pub fn mtpChainBuildBatched(gens: []const *Generator, chains: []MtpPreDraft, from: u32, to: u32) !void {
    if (gens.len != chains.len) return error.MtpBatchLengthMismatch;
    if (gens.len > trunk.MAX_BATCH_ROWS) return error.MtpBatchTooWide;
    var step = from;
    while (step < to) : (step += 1) {
        var indices: [trunk.MAX_BATCH_ROWS]usize = undefined;
        const n = mtpDraftActiveRows(chains, step, &indices);
        if (n == 0) break;
        var modes: [trunk.MAX_BATCH_ROWS]bool = undefined;
        for (indices[0..n], 0..) |row, i| {
            modes[i] = mtpRowRerankMode(gens[row], &chains[row], step);
        }
        for ([_]bool{ true, false }) |mode| {
            var active_gens: [trunk.MAX_BATCH_ROWS]*Generator = undefined;
            var active_chains: [trunk.MAX_BATCH_ROWS]MtpPreDraft = undefined;
            var row_map: [trunk.MAX_BATCH_ROWS]usize = undefined;
            var count: usize = 0;
            for (indices[0..n], 0..) |row, i| {
                if (modes[i] != mode) continue;
                active_gens[count] = gens[row];
                active_chains[count] = chains[row];
                row_map[count] = row;
                count += 1;
            }
            if (count == 0) continue;
            defer for (row_map[0..count], 0..) |row, i| {
                chains[row] = active_chains[i];
            };
            try mtpChainBuildBatchedActive(active_gens[0..count], active_chains[0..count], step, step + 1);
        }
    }
}

/// Record an argmax draft `id` into `chain` at `step`, taking ownership of `id`.
/// When `chain.q_probs` is present, converts `id` into `[1]` + one-hot `q` via
/// `sampler.argmaxStepProposal` (which consumes `id` itself — never freed twice).
pub fn argmaxDraftIntoChain(
    xfm: *Trunk,
    id: mlx.mlx_array,
    chain: *MtpPreDraft,
    step: u32,
    vocab: c_int,
    s: mlx.mlx_stream,
) !void {
    if (chain.q_probs) |slots| {
        var id_owned = true;
        errdefer if (id_owned) {
            _ = mlx.mlx_array_free(id);
        };
        const glue = try arch_cooler.beginGlue(xfm);
        errdefer glue.abort();
        id_owned = false; // `argmaxStepProposal` consumes `id`.
        const prop = try sampler.argmaxStepProposal(id, vocab, s);
        chain.draft_arrs[step] = prop.id;
        chain.n_drafted = step + 1;
        slots[step] = prop.q;
        chain.n_qp = step + 1;
        try glue.keep(&chain.draft_arrs[step]);
        try glue.keep(&slots[step]);
        try glue.end();
    } else {
        chain.draft_arrs[step] = id;
        chain.n_drafted = step + 1;
    }
}

/// One draft step for a group whose rerank rows include sampled chains:
/// per-row shortlists off ONE coarse readout, then one batched proposal
/// over the rows that sample this depth when they share a sampler and none
/// is seeded (the `sampleRowsLazy` gate), else one proposal per row. Every
/// other row takes its argmax.
pub fn mtpGroupSampledDrafts(
    gens: []const *Generator,
    chains: []MtpPreDraft,
    stacked_x: mlx.mlx_array,
    step: u32,
) !void {
    if (gens.len != chains.len) return error.MtpBatchLengthMismatch;
    if (gens.len > trunk.MAX_BATCH_ROWS) return error.MtpBatchTooWide;
    if (gens.len == 0) return;
    const xfm = gens[0].xfm;
    const s = xfm.s;
    const n = gens.len;
    var shortlists: [trunk.MAX_BATCH_ROWS]mtp_mod.Shortlist = undefined;
    const have = try arch_state.draftShortlists(xfm, stacked_x, gens[0].sampling.suppress_mask, shortlists[0..n]);
    if (!have) {
        // No coarse head: every row proposes greedily and hands the verify
        // the one-hot q that proposal really has.
        const vocab: c_int = xfm.lmHeadRows();
        for (gens, chains, 0..) |g, *c, k| {
            const k_c: c_int = @intCast(k);
            var xk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xk);
            const xsh = mlx.getShape(stacked_x);
            try mlx.check(mlx.mlx_slice(&xk, stacked_x, &[_]c_int{ k_c, 0, 0 }, 3, &[_]c_int{ k_c + 1, 1, xsh[xsh.len - 1] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            const id = try g.mtp.?.draftSelect(xfm, xk, g.sampling.suppress_mask);
            try argmaxDraftIntoChain(xfm, id, c, step, vocab, s);
        }
        return;
    }
    defer for (shortlists[0..n]) |*sl| sl.deinit();

    const glue_grp = try arch_cooler.beginGlue(xfm);
    errdefer glue_grp.abort();
    // Which rows sample, and whether one batched draw can serve them all. A row that draws by position draws alone.
    var sampled: [trunk.MAX_BATCH_ROWS]usize = undefined;
    var params: [trunk.MAX_BATCH_ROWS]sampler.SamplingParams = undefined;
    var samples: [trunk.MAX_BATCH_ROWS]bool = @splat(false);
    var k_sampled: usize = 0;
    for (gens, chains, 0..) |g, *c, row| {
        const row_params = mtp_policy.mtpDraftSampling(g);
        if (!c.sampled or sampler.isGreedyTemperature(row_params.temperature)) continue;
        samples[row] = true;
        if (c.q_probs == null) {
            c.draft_arrs[step] = try sampler.shortlistDraw(shortlists[row], mtpDraftDraw(g, row_params, step), s);
            c.n_drafted = step + 1;
            try glue_grp.keep(&c.draft_arrs[step]);
            continue;
        }
        sampled[k_sampled] = row;
        params[k_sampled] = row_params;
        k_sampled += 1;
    }
    const batched = k_sampled > 1 and
        sampler.sampleRowsHomogeneous(params[0..k_sampled]) and
        !sampler.sampleRowsAnySeed(params[0..k_sampled]);

    for (chains, 0..) |*c, row| {
        if (samples[row]) continue;
        c.draft_arrs[step] = try mtp_mod.shortlistArgmax(s, shortlists[row]);
        c.n_drafted = step + 1;
        try glue_grp.keep(&c.draft_arrs[step]);
    }
    if (!batched) {
        for (sampled[0..k_sampled], params[0..k_sampled]) |row, row_params| {
            const prop = try sampler.shortlistProposal(shortlists[row], mtpSamplingDraw(gens[row], row_params), s);
            chains[row].draft_arrs[step] = prop.id;
            chains[row].n_drafted = step + 1;
            chains[row].q_probs.?[step] = prop.q;
            chains[row].n_qp = step + 1;
            try glue_grp.keep(&chains[row].draft_arrs[step]);
            try glue_grp.keep(&chains[row].q_probs.?[step]);
        }
        try glue_grp.end();
        return;
    }
    var draws: [trunk.MAX_BATCH_ROWS]sampler.SamplingParams = undefined;
    for (sampled[0..k_sampled], params[0..k_sampled], draws[0..k_sampled]) |row, row_params, *d| d.* = mtpSamplingDraw(gens[row], row_params);
    const group = try sampler.shortlistProposalRows(shortlists[0..n], sampled[0..k_sampled], params[0], draws[0..k_sampled], s);
    // Transfer every returned handle to its chain before any `keep` can fail.
    for (sampled[0..k_sampled], 0..) |row, j| {
        chains[row].draft_arrs[step] = group.ids[j];
        chains[row].n_drafted = step + 1;
        chains[row].q_probs.?[step] = group.qs[j];
        chains[row].n_qp = step + 1;
    }
    for (sampled[0..k_sampled]) |row| {
        try glue_grp.keep(&chains[row].draft_arrs[step]);
        try glue_grp.keep(&chains[row].q_probs.?[step]);
    }
    try glue_grp.end();
}

pub fn mtpBatchHeadPosition(pos_base: c_int, seq_offset: usize) c_int {
    return if (seq_offset == 0 and pos_base == -1) 1 else pos_base + @as(c_int, @intCast(seq_offset));
}

pub fn mtpChainBuildBatchedActive(gens: []const *Generator, chains: []MtpPreDraft, from: u32, to: u32) !void {
    if (gens.len == 0) return;
    std.debug.assert(gens.len == chains.len);
    var any_mrope = false;
    var all_batched = true;
    for (gens) |g| {
        if (g.mtpMropeContext() != null) any_mrope = true;
        if (!g.mtp.?.batchesHeadRows()) all_batched = false;
    }
    if (!all_batched or any_mrope or gens.len == 1) {
        for (gens, chains) |g, *c| try mtpChainBuild(g, c, from, to);
        return;
    }
    const n = gens.len;
    if (n > trunk.MAX_BATCH_ROWS) return error.MtpBatchTooWide;
    const xfm = gens[0].xfm;
    const head = gens[0].mtp.?;
    var i: u32 = from;
    while (i < to) : (i += 1) {
        const use_rerank = mtpRowRerankMode(gens[0], &chains[0], i);
        const want: mtp_mod.StepWant = if (use_rerank) .mixed else .logits;
        var caches: [trunk.MAX_BATCH_ROWS]*const generate_mod.MtpCacheRef = undefined;
        var rows: [trunk.MAX_BATCH_ROWS]spec_types.MtpBatchRowView = undefined;
        for (gens, chains, 0..) |g, *c, k| {
            caches[k] = &g.mtp_cache.?;
            rows[k] = .{
                .h_prev = if (c.h_chain) |h| h else g.last_hidden,
                .prev_tok = if (i == 0) c.t1_arr else c.draft_arrs[i - 1],
                .hist_stash = &g.mtp_hist_stash,
            };
        }
        var outs: [trunk.MAX_BATCH_ROWS]mtp_mod.StepOut = @splat(.{
            .logits = .{ .ctx = null },
            .hidden_next = .{ .ctx = null },
            .rerank_x = .{ .ctx = null },
        });
        defer for (outs[0..n]) |out| {
            if (out.logits.ctx != null) _ = mlx.mlx_array_free(out.logits);
            if (out.hidden_next.ctx != null) _ = mlx.mlx_array_free(out.hidden_next);
            if (out.rerank_x.ctx != null) _ = mlx.mlx_array_free(out.rerank_x);
        };
        try head.forwardBatchedStep(xfm, caches[0..n], rows[0..n], i, to, want, outs[0..n]);
        if (use_rerank) {
            var mixed_parts: [trunk.MAX_BATCH_ROWS]mlx.mlx_array = undefined;
            const glue_stack = try arch_cooler.beginGlue(xfm);
            errdefer glue_stack.abort();
            for (outs[0..n], 0..) |o, k| mixed_parts[k] = o.rerank_x;
            const mvec = mlx.mlx_vector_array_new_data(mixed_parts[0..n].ptr, n);
            defer _ = mlx.mlx_vector_array_free(mvec);
            var stacked_x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(stacked_x);
            try mlx.check(mlx.mlx_concatenate_axis(&stacked_x, mvec, 0, xfm.s));
            try glue_stack.keep(&stacked_x);
            try glue_stack.end();
            var any_sampled = false;
            for (chains) |*c| {
                if (c.sampled) any_sampled = true;
            }
            if (any_sampled) {
                try mtpGroupSampledDrafts(gens, chains, stacked_x, i);
            } else {
                const ids = try head.draftSelectBatched(xfm, stacked_x, gens[0].sampling.suppress_mask);
                defer _ = mlx.mlx_array_free(ids);
                for (chains, 0..) |*c, k| {
                    const k_c: c_int = @intCast(k);
                    // The chain's deinit frees [0, n_drafted): counted before the call that can fail.
                    c.draft_arrs[i] = mlx.mlx_array_new();
                    c.n_drafted = i + 1;
                    try mlx.check(mlx.mlx_slice(&c.draft_arrs[i], ids, &[_]c_int{ k_c, 0 }, 2, &[_]c_int{ k_c + 1, 1 }, 2, &[_]c_int{ 1, 1 }, 2, xfm.s));
                }
            }
            for (chains, 0..) |*c, k| {
                c.n_drafted = i + 1;
                if (c.h_chain) |h_old| _ = mlx.mlx_array_free(h_old);
                c.h_chain = outs[k].hidden_next;
                outs[k].hidden_next = .{ .ctx = null };
            }
        } else {
            for (gens, chains, 0..) |g, *c, k| {
                const glue = try arch_cooler.beginGlue(xfm);
                errdefer glue.abort();
                const draft_sampling = mtp_policy.mtpDraftSampling(g);
                if (c.q_probs) |slots| {
                    const prop = try sampler.logitsStepProposal(outs[k].logits, mtpSamplingDraw(g, draft_sampling), xfm.s);
                    try recordChainProposal(c, slots, i, prop.id, prop.q, glue);
                } else {
                    c.draft_arrs[i] = try sampler.sampleTokenLazy(outs[k].logits, mtpDraftDraw(g, draft_sampling, i), xfm.s);
                    c.n_drafted = i + 1;
                }
                if (c.conf_arrs != null and i < c.plan.m_lo) {
                    c.conf_arrs.?[i] = try draftConfidenceGraph(outs[k].logits, c.draft_arrs[i], xfm.s);
                    c.n_conf = i + 1;
                    try glue.keep(&c.conf_arrs.?[i]);
                }
                try glue.keep(&c.draft_arrs[i]);
                try glue.end();
                if (c.h_chain) |h_old| _ = mlx.mlx_array_free(h_old);
                c.h_chain = outs[k].hidden_next;
                outs[k].hidden_next = .{ .ctx = null };
            }
        }
    }
}

pub fn mtpBatchedAcceptGraph(
    probs_all: mlx.mlx_array,
    draft_arrs: []const mlx.mlx_array,
    q_probs: ?[]const mlx.mlx_array,
    m: u32,
    sampling: sampler.SamplingParams,
    s: mlx.mlx_stream,
) !MtpBatchedGraph {
    const shape = mlx.getShape(probs_all); // [1, 1+m, V]
    const vocab = shape[2];
    const mi: c_int = @intCast(m);
    const strides2 = [_]c_int{ 1, 1 };

    const p2d = try verifyRows2d(probs_all, m, s);
    defer _ = mlx.mlx_array_free(p2d);

    var ids_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_2d);
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (draft_arrs[0..m]) |arr| _ = mlx.mlx_vector_array_append_value(vec, arr);
        var joined = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(joined);
        try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 0, s));
        // A round's drafts mix int32 and uint32 ids, which join as int64: one index dtype keeps one set of kernels.
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_astype(&flat, joined, .int32, s));
        const id2_shape = [_]c_int{ mi, 1 };
        try mlx.check(mlx.mlx_reshape(&ids_2d, flat, &id2_shape, 2, s));
    }

    // Draft-position rows [m, V] and the bonus row [1, V] (slice views).
    var p_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p_rows);
    var bonus = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bonus);
    {
        const r_start = [_]c_int{ 0, 0 };
        const r_stop = [_]c_int{ mi, vocab };
        try mlx.check(mlx.mlx_slice(&p_rows, p2d, &r_start, 2, &r_stop, 2, &strides2, 2, s));
        const b_start = [_]c_int{ mi, 0 };
        const b_stop = [_]c_int{ mi + 1, vocab };
        try mlx.check(mlx.mlx_slice(&bonus, p2d, &b_start, 2, &b_stop, 2, &strides2, 2, s));
    }

    // Proposal stack [m, V]: the full sharpened q rows under sharp
    // drafts (exact Leviathan residual), one-hot of the lazy draft ids
    // under greedy proposals.
    var proposal = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(proposal);
    if (q_probs) |qs| {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (qs[0..m]) |arr| _ = mlx.mlx_vector_array_append_value(vec, arr);
        try mlx.check(mlx.mlx_concatenate_axis(&proposal, vec, 0, s));
    } else {
        var indices = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(indices);
        try mlx.check(mlx.mlx_arange(&indices, 0, @as(f64, @floatFromInt(vocab)), 1, .int32, s));
        var onehot_b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(onehot_b);
        try mlx.check(mlx.mlx_equal(&onehot_b, indices, ids_2d, s));
        try mlx.check(mlx.mlx_astype(&proposal, onehot_b, mlx.mlx_array_dtype(p2d), s));
    }

    // residual = max(p − proposal, 0) rows (falling back to p on identically zero rows so
    // equal-row residuals never submit all `-inf` log-probs to categorical sampling), then
    // [residual; bonus] and ONE categorical over the whole stack.
    var corr_samples = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(corr_samples);
    {
        const residual = try sampler.safeResidualProbs(p_rows, proposal, s);
        defer _ = mlx.mlx_array_free(residual);
        var stack = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stack);
        {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_vector_array_append_value(vec, residual);
            _ = mlx.mlx_vector_array_append_value(vec, bonus);
            try mlx.check(mlx.mlx_concatenate_axis(&stack, vec, 0, s));
        }
        var log_stack = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(log_stack);
        try mlx.check(mlx.mlx_log(&log_stack, stack, s));
        const sampled = try sampler.drawRowsLogProbs(log_stack, sampling, s);
        defer _ = mlx.mlx_array_free(sampled);
        try mlx.check(mlx.mlx_astype(&corr_samples, sampled, .int32, s));
    }

    // accept_p[k] = p_rows[k][draft_k]; accept_q[k] = proposal density.
    var accept_p = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(accept_p);
    var accept_q: mlx.mlx_array = .{ .ctx = null };
    errdefer if (accept_q.ctx != null) {
        _ = mlx.mlx_array_free(accept_q);
    };
    {
        var taken = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(taken);
        try mlx.check(mlx.mlx_take_along_axis(&taken, p_rows, ids_2d, -1, s));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const m_shape = [_]c_int{mi};
        try mlx.check(mlx.mlx_reshape(&flat, taken, &m_shape, 1, s));
        try mlx.check(mlx.mlx_astype(&accept_p, flat, .float32, s));
    }
    if (q_probs != null) {
        var taken = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(taken);
        try mlx.check(mlx.mlx_take_along_axis(&taken, proposal, ids_2d, -1, s));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const m_shape = [_]c_int{mi};
        try mlx.check(mlx.mlx_reshape(&flat, taken, &m_shape, 1, s));
        accept_q = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&accept_q, flat, .float32, s));
    }

    return .{ .corr_samples = corr_samples, .accept_p = accept_p, .accept_q = accept_q };
}

/// A pre-draft chain is only worth its cost when a later round reads it: a request whose
/// budget is spent, or whose pending token ends it, keeps no reader.
pub fn mtpPreDraftOpenAllows(completion_tokens: u32, max_tokens: u32, pending_is_eos: bool) bool {
    return completion_tokens < max_tokens and !pending_is_eos;
}

pub const SharedState = struct {
    /// Test seam: `false` leaves a completed round's stash unconsumed by a successor pre-draft.
    mtp_predraft_enabled: bool = true,
};
pub const state_cell = shared_cell.SharedOwned(.scheduler, SharedState, "mtp_round_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// Cross-round pre-draft (round pipelining): at the round's tail — the
/// accept decision made, trunk committed/rolled back, EV updated,
/// last_hidden/next_token_id already pointing at the next round — build
/// the NEXT round's chunk-A draft chain (consuming the history stash
/// Phase 5a just created, exactly as the next round's Phase 1 would)
/// and fire it at the GPU. The CPU then returns to the scheduler for
/// emit/SSE work while the head chain runs; the next nextMtp call finds
/// its drafts already materialized. The plan is computed AFTER this
/// round's EV update, so it is byte-identical to the one the next
/// round's entry would compute.
pub fn mtpMaybePreDraft(self: *Generator, allocator: std.mem.Allocator) !void {
    const pending_stops = isEosId(self.next_token_id, self.eos_token_ids) or
        (self.next_token_id == 0 and self.consecutive_pad +| 1 >= spec_commit_core.CONSECUTIVE_PAD_LIMIT);
    if (!mtpPreDraftOpenAllows(self.completion_tokens, self.max_tokens, pending_stops)) return;
    if (!shared().mtp_predraft_enabled or self.spec_disabled_runtime or self.mtp_batch_head or self.mtp_planner_pending) return;
    std.debug.assert(self.mtp_pre_draft == null);
    const plan = mtp_policy.mtpRoundPlan(self);
    // The plan itself can end speculation or park the request on a serial probe.
    if (self.spec_disabled_runtime or self.mtp_serial_left > 0) return;
    if (try mtpLookupChain(self, allocator, plan, self.next_token_id)) |lc| {
        self.mtp_pre_draft = lc;
        return;
    }
    var chain = try mtpChainInit(self, allocator, plan, self.next_token_id);
    errdefer chain.deinit(allocator);
    try mtpChainBuild(self, &chain, 0, chain.m);
    try mtpChainDispatch(&chain, 0, chain.m);
    self.mtp_pre_draft = chain;
}

/// Will this serial block be left behind? Only then is applying the deferred history stash worth a head forward.
pub fn mtpSerialMayResume(self: *const Generator) bool {
    if (self.mtp_serial_left > 0 or self.mtp_serial_exit != .none) return true;
    return self.spec_disable_reason == .adaptive and mtp_policy.mtpAdaptiveHeadMayResume(self);
}

/// Leave the head cleanly for a serial block; `apply_stash` applies the deferred history
/// stash so the head history is complete up to the block. Idempotent.
pub fn mtpDetachHead(self: *Generator, allocator: std.mem.Allocator, apply_stash: bool) !void {
    if (self.mtp_pre_draft) |*pd| {
        if (self.mtp_planner_owned) try self.mtp_cache.?.truncate(self.mtpCommittedHistoryLen(), self.xfm.s);
        pd.deinit(allocator);
        self.mtp_pre_draft = null;
    }
    if (apply_stash) try self.mtpApplyStash();
}

/// Where an MTP slot re-enters after a forced commit: a planner-owned slot rejoins the planner, which drains
/// the commit's pending logits and primes a fresh hidden; a serial ramp would keep its whole group plain.
pub fn mtpSerialExitAfterForced(planner_owned: bool) MtpSerialExit {
    return if (planner_owned) .none else .drain;
}

/// A forced commit (`commitForcedTokens`) ran plain through the trunk, so the head's history has a
/// hole. Re-seed a qwen4 head (its positions refuse a gap) and take the serial exit ramp back to
/// MTP. False = not an MTP slot that may resume: the caller disables speculation.
pub fn mtpResumeAfterForced(self: *Generator, allocator: std.mem.Allocator) !bool {
    if (self.mtp == null or self.mtp_cache == null or !mtp_policy.mtpAdaptiveHeadMayResume(self)) return false;
    try mtpDetachHead(self, allocator, false);
    if (try self.mtp_cache.?.reseedAfterForcedCommit()) {
        if (self.mtp_hist_stash) |*st| st.deinit();
        self.mtp_hist_stash = null;
    }
    self.spec_disabled_runtime = false;
    self.spec_disable_reason = .none;
    self.mtp_serial_exit = mtpSerialExitAfterForced(group_planner.enabled() and self.mtp_planner_owned);
    return true;
}

pub fn mtpSerialOneToken(allocator: std.mem.Allocator, tok: u32) !DrafterStepResult {
    const tokens = try allocator.alloc(u32, 1);
    tokens[0] = tok;
    return DrafterStepResult{ .tokens = tokens, .accepted_tokens = 0 };
}

/// May `mtpSerialCaptureTick` run? It forwards the one pending token with capture, so
/// pipelined logits or a pipelined token would publish a hidden for an uncommitted row.
/// A runtime check: `std.debug.assert` compiles to nothing in ReleaseFast.
pub fn mtpSerialCaptureReady(pending: ?spec_types.Pending) bool {
    return pending == null;
}

/// Abandon the ramp back to MTP and finish this request on the serial arm. Logged once per request.
pub fn mtpSerialGiveUp(self: *Generator, allocator: std.mem.Allocator, why: []const u8) !?DrafterStepResult {
    if (!self.mtp_serial_giveup_logged) {
        self.mtp_serial_giveup_logged = true;
        log.info("  [mtp] adaptive: {s} at the serial exit -> serial for the rest of the request\n", .{why});
    }
    self.mtp_serial_exit = .none;
    self.mtp_serial_left = 0;
    self.spec_disabled_runtime = true;
    self.spec_disable_reason = .adaptive;
    const tok = try self.next(allocator) orelse return null;
    return try mtpSerialOneToken(allocator, tok);
}

/// One tick of a serial block. `.none` is the real serial arm; `.drain` and `.capture` are the exit ramp.
pub fn mtpSerialTick(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    const late_was = mlx.engine.lateWhere("a serial step of an MTP request");
    defer _ = mlx.engine.lateWhere(late_was);
    if (self.mtp_serial_exit == .capture) return try mtpSerialCaptureTick(self, allocator);
    if (self.mtp_serial_exit == .drain) {
        switch (try self.drainPipelineForSpec(allocator)) {
            .stopped => return null,
            .already_clean => {
                self.mtp_serial_exit = .capture;
                return try mtpSerialCaptureTick(self, allocator);
            },
            .drained => |tok| {
                self.mtp_serial_exit = .capture;
                return try mtpSerialOneToken(allocator, tok);
            },
        }
    }
    const tok = try self.next(allocator) orelse return null;
    mtp_policy.observeSerialTick(self);
    if (self.mtp_serial_left > 0) {
        self.mtp_serial_left -= 1;
        if (self.mtp_serial_left == 0) self.mtp_serial_exit = .drain;
    }
    return try mtpSerialOneToken(allocator, tok);
}

/// The one synchronous step that ends a serial block: forward the pending token with
/// capture and sample its successor without forwarding it (`nextMtp`'s entry invariant).
pub fn mtpSerialCaptureTick(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    const late_was = mlx.engine.lateWhere("a serial capture step of an MTP request");
    defer _ = mlx.engine.lateWhere(late_was);
    if (!mtpSerialCaptureReady(self.pending)) {
        return try mtpSerialGiveUp(self, allocator, "pipeline not drained");
    }
    if (try self.checkStop()) return null;
    const token = self.next_token_id;
    const tok_i32: i32 = @intCast(token);
    const tok_shape = [_]c_int{ 1, 1 };
    const tok_input = try arch_cooler.forwardIds(self.xfm, &.{tok_i32}) orelse try mlx.newData(&tok_i32, &tok_shape, .int32);
    defer _ = mlx.mlx_array_free(tok_input);

    var hidden = mlx.mlx_array_new();
    const logits = self.xfm.forwardWithCapture(&self.ctx, tok_input, &hidden) catch |e| {
        _ = mlx.mlx_array_free(hidden);
        return e;
    };
    defer _ = mlx.mlx_array_free(logits);
    if (self.has_last_hidden) _ = mlx.mlx_array_free(self.last_hidden);
    self.last_hidden = hidden;
    self.has_last_hidden = true;
    self.advanceStep(1);
    try self.generated_ids.append(allocator, token);

    // Both checks below return on a Metal abort instead of ending the process, so the
    // handle needs an owner on the error path; a scoped `defer`, not errdefer + manual free.
    const val: i32 = blk: {
        const lazy = try self.sampleLazy(logits);
        defer _ = mlx.mlx_array_free(lazy);
        try mlx.check(mlx.mlx_array_eval(lazy));
        var v: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&v, lazy));
        break :blk v;
    };
    self.next_token_id = @intCast(val);
    self.trunk_stands_at = self.ctx.moe_seq_offset.*;

    self.mtp_serial_exit = .none;
    self.mtp_serial_clock.stop();
    self.mtp_serial_warm = 0;
    self.mtp_regime_clock.stop();
    return try mtpSerialOneToken(allocator, token);
}

/// One row's greedy verdict. Takes the committed-argmax wrapper, so no raw
/// argmax can reach a commit; `mtpGreedyVerdict` is the pure core.
pub fn mtpAcceptRowGreedy(am: CommittedArgmax, len: u32, drafts: []const u32, completion: u32, max_tokens: u32) !MtpRowVerdict {
    return mtpGreedyVerdict(try am.ids(len), drafts, completion, max_tokens);
}

pub fn mtpGreedyVerdict(am: []const i32, drafts: []const u32, completion: u32, max_tokens: u32) MtpRowVerdict {
    var accepted: u32 = 0;
    while (accepted < drafts.len and @as(u32, @intCast(am[accepted])) == drafts[accepted]) accepted += 1;
    accepted = mtp_plan.capAcceptedForTokenBudget(accepted, completion, max_tokens);
    return .{ .accepted = accepted, .next_pending = @intCast(am[accepted]) };
}

/// The committed increment of a verified row: its pending token plus the drafts it
/// accepted. The group's `[N]` retained-position vector is these values.
pub fn mtpRetained(accepted: u32) u32 {
    return 1 + accepted;
}

/// Full accept keeps the state the verify forward left, so it needs every draft
/// accepted AND the row's own width; a padded row always takes the rollback arm.
pub fn mtpFullAccept(accepted: u32, m: u32, verify_len: u32) bool {
    return accepted == m and verify_len == 1 + m;
}

pub fn nextMtp(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    var st = switch (try mtpRoundBegin(self, allocator)) {
        .done => |r| return r,
        .verify => |v| v,
        .open => |o| try mtpRoundContinue(self, allocator, o),
    };
    defer st.deinit(allocator);
    try mtpRoundVerify(self, &st);
    return mtpRoundFinish(self, allocator, &st);
}

/// Phases 0–2: serial-block dispatch, the draft chain, rollback anchors, the verify input.
pub fn mtpRoundBegin(self: *Generator, allocator: std.mem.Allocator) !MtpRoundBegin {
    const late_was = mlx.engine.lateWhere("an MTP round's opening");
    defer _ = mlx.engine.lateWhere(late_was);
    if (self.done) return .{ .done = null };
    std.debug.assert(self.mtp != null);
    std.debug.assert(self.mtp_cache != null);
    std.debug.assert(self.has_last_hidden);
    if (group_planner.enabled() and self.mtp_planner_owned and self.mtp_hidden_stale) return error.MtpHiddenStale;
    // Release-enforced guard (issue #97): the MTP path cannot honor a
    // grammar constraint (compiled-out asserts before).
    if (mtp_plan.mtpUnsupported(self.sampling)) return error.SpecDecodeUnsupported;

    // `--max-mtp-ctx`, checked at the top of the round against prompt + generated. Sticky
    // (context only grows), routed through the same `spec_disabled_runtime` fallback.
    if (!self.spec_disabled_runtime and
        !mtp_mod.mtpCtxWithinLimit(self.opts.max_mtp_ctx, self.mtpKvLen()))
    {
        log.info(
            "  mtp=off (ctx {d} > --max-mtp-ctx {d})\n",
            .{ self.mtpKvLen(), self.opts.max_mtp_ctx },
        );
        self.spec_disabled_runtime = true;
        self.spec_disable_reason = .max_ctx;
    }

    // Adaptive serial re-entry: sticky, except when the request crossed into a different KV
    // bucket. `--max-mtp-ctx` (`.max_ctx`) never re-enters.
    if (self.spec_disabled_runtime and self.spec_disable_reason == .adaptive and
        mtpAdaptiveSerialEnabled() and mtp_policy.mtpAdaptiveHeadMayResume(self))
    {
        const prev_bucket = self.mtp_adaptive.bucket;
        const prev_arm = self.mtp_adaptive.arm;
        const action = mtpAdaptiveSerialTickFor(&self.mtp_adaptive, &self.xfm.spec.round_cost, self.mtpKvLen());
        mtp_policy.mtpAdaptiveSyncWindow(self, prev_bucket, prev_arm);
        // Re-entry only when the head can prove it is in sync (else `qwen4MtpForward` returns
        // `error.MtpPositionGap`). A decline latches: the drift cannot shrink on its own.
        var may_reenter = action == .to_mtp;
        if (may_reenter) {
            if (mtp_policy.mtpHeadDriftNow(self)) |drift| {
                if (drift != 0) {
                    log.info(
                        "  [mtp] adaptive: re-entry declined (head out of sync by {d}) -> serial for the rest of the request\n",
                        .{drift},
                    );
                    self.mtp_adaptive.declineReentry();
                    may_reenter = false;
                }
            }
        }
        if (may_reenter) {
            log.info(
                "  [mtp] adaptive: kv {d} crossed into bucket {s} -> mtp\n",
                .{ self.mtpKvLen(), round_cost.bucketName(self.xfm.spec.round_cost.layout, self.xfm.spec.round_cost.bucketOf(self.mtpKvLen())) },
            );
            self.spec_disabled_runtime = false;
            self.spec_disable_reason = .none;
            self.mtp_serial_exit = .drain;
        }
    }

    // A round's pending token is on the host and not forwarded: an end of turn stops here, where the decode-end
    // point stands, instead of the serial block forwarding it and its successor first.
    if (self.end_point_armed and self.trunk_stands_at == self.ctx.moe_seq_offset.* and (self.pending == null or self.pending.?.token == null) and
        isEosId(self.next_token_id, self.eos_token_ids) and try self.checkStop()) return .{ .done = null };

    // Serial block: the runtime-disabled fallback, the bounded probe, or the ramp back.
    if (self.spec_disabled_runtime or self.mtp_serial_left > 0 or self.mtp_serial_exit != .none) {
        try mtpDetachHead(self, allocator, mtpSerialMayResume(self));
        mtp_policy.mtpMaybeReleaseModuleHead(self);
        return .{ .done = try mtpSerialTick(self, allocator) };
    }

    if (try self.checkStop()) return .{ .done = null }; // t1 is this block's first emit: stop before drafting

    const head = self.mtp.?;
    // Cross-request EV seed: inherit the head's last healthy acceptance
    // surface so the controller plans from round 1 instead of re-warming
    // (~10 legacy rounds + a +1/round base climb — a third of a short
    // generation). Demotion stays instant (EMA decay + sticky disable are
    // per-request), so a workload change costs a few rounds, not the win.
    // A pinned depth (`--mtp-min-depth` == `--mtp-max-depth`) is a measurement
    // mode: every round drafts exactly n and the controller never plans, so a
    // seed must not be applied (nor, at deinit, published).
    if (self.mtp_ev_rounds == 0 and self.mtp_attempted == 0 and
        mtpAdaptiveEnabled() and mtpPinnedDepth() == null and
        (!group_planner.enabled() or !self.mtp_planner_owned))
    {
        if (head.evSeed()) |seed| {
            self.mtp_ev_accept = seed.accept;
            self.mtp_ev_m_lo_prev = @min(@max(seed.m_lo, 1), mtp_mod.MAX_DEPTH);
            self.mtp_ev_rounds = MTP_EV_WARMUP_ROUNDS;
        }
    }
    const tracing = mtpTraceEnabled();
    var ph: io_util.Stopwatch = undefined;
    if (tracing) {
        ph = io_util.Stopwatch.init(self.timer.io);
        // Close the scheduler gap opened at the previous round's return.
        if (self.mtp_gap_watch) |*gw| self.mtp_trace.add(.gap, gw.read());
        self.mtp_gap_watch = null;
    }
    // Always-on round wall-clock for the live-cost round EMA (the
    // denominator of the sync fraction). Read at both commit exits.
    const round_watch = io_util.Stopwatch.init(self.timer.io);

    // ── Phase 0/1: acquire this round's draft chain ──
    // Round plan: fixed mode (and EV warmup) is a single chunk at the
    // windowed adaptive depth; post-warmup EV mode plans a base chunk
    // m_lo plus a confidence-gated extension to m_hi (see the EV
    // controller section below). `chain.m` is the tokens actually
    // drafted this round — it grows from m_lo to m_hi iff the gate
    // clears at the chunk boundary below.
    //
    // Either the PREVIOUS round built + dispatched chunk A at its tail
    // (cross-round pipelining, `mtpMaybePreDraft` — the drafts are
    // already materializing on the GPU) or we build it here (round 1,
    // or a round with no successor state).
    //
    // No head-cache snapshot in either case: a snapshot refcount-shares
    // the head's KV buffer, which forces every draft append's
    // slice_update to copy-on-write the WHOLE history buffer (~268
    // MB/append at 64k). Rollback is truncate — offset-only — since
    // draft entries only ever append past chain.off0 (the committed
    // origin, resolved from the pending history stash when one exists).
    const chain: MtpPreDraft = if (self.mtp_pre_draft) |pd| blk: {
        self.mtp_pre_draft = null;
        // The pre-draft consumed the history stash when it was built.
        std.debug.assert(self.mtp_hist_stash == null);
        std.debug.assert(pd.t1 == self.next_token_id);
        break :blk pd;
    } else blk: {
        const plan_now = mtp_policy.mtpRoundPlan(self);
        if (try mtpLookupChain(self, allocator, plan_now, self.next_token_id)) |lc| break :blk lc;
        var c = try mtpChainInit(self, allocator, plan_now, self.next_token_id);
        errdefer c.deinit(allocator);
        if (self.mtp_batch_head) {
            return .{ .open = .{
                .chain = c,
                .tracing = tracing,
                .ph = ph,
                .round_watch = round_watch,
            } };
        }
        const chain_lap = SubLap.start(tracing, self.timer.io);
        try mtpChainBuild(self, &c, 0, c.m);
        try mtpChainDispatch(&c, 0, c.m);
        chain_lap.stop(&self.mtp_trace, .chain);
        break :blk c;
    };
    return .{ .verify = try mtpRoundAfterChain(self, allocator, chain, tracing, ph, round_watch) };
}

pub fn mtpRoundContinue(self: *Generator, allocator: std.mem.Allocator, open: MtpRoundOpen) !MtpRoundState {
    const late_was = mlx.engine.lateWhere("an MTP round after its verify");
    defer _ = mlx.engine.lateWhere(late_was);
    var chain = open.chain;
    if (chain.n_drafted < chain.m) {
        const chain_lap = SubLap.start(open.tracing, self.timer.io);
        mtpChainBuild(self, &chain, chain.n_drafted, chain.m) catch |err| {
            chain.deinit(allocator);
            return err;
        };
        chain_lap.stop(&self.mtp_trace, .chain);
    }
    return mtpRoundAfterChain(self, allocator, chain, open.tracing, open.ph, open.round_watch);
}

pub fn mtpRoundAfterChain(
    self: *Generator,
    allocator: std.mem.Allocator,
    chain_in: MtpPreDraft,
    tracing: bool,
    ph_in: io_util.Stopwatch,
    round_watch: io_util.Stopwatch,
) !MtpRoundState {
    var chain = chain_in;
    errdefer chain.deinit(allocator);
    var ph = ph_in;
    const s = self.xfm.s;
    const plan = chain.plan;
    // A chain pre-drafted before this slot joined a group may be wider than the
    // cap: use its first `cap` drafts (the head's tail past them is truncated at
    // the next consume, like any rejected draft).
    // A lookup chain was sized by its own gate.
    const cap: u32 = if (self.mtp_group_cap > 0) self.mtp_group_cap else if (chain.lookup) chain.m else mtp_mod.MAX_DEPTH;
    const m_lo: u32 = @min(plan.m_lo, cap);
    const m_max: u32 = @min(plan.m_hi, cap);
    chain.m = @min(chain.m, cap);
    if (tracing) {
        self.mtp_trace.add(.draft, ph.read());
        ph.reset();
    }

    // ── chunk-A boundary: extension decision (two-chunk EV plans) ──
    // Prefer single-CB GPU indirect-dispatch gating (zero mid-draft CPU round-trip
    // between chunk A and chunk B); fall back cleanly to `readChainConfidence`.
    if (m_max > m_lo) {
        if (try extendChunkIndirect(self, allocator, &chain, m_lo, m_max, plan.tau_ln, s)) |res| {
            self.mtp_ev_sync_ms = mtpEmaMs(self.mtp_ev_sync_ms, res.sync_ns);
            if (tracing) {
                self.mtp_trace.add(.sync, res.sync_ns);
                ph.reset();
            }
        } else {
            var sync_watch = io_util.Stopwatch.init(self.timer.io);
            try readChainConfidence(self.xfm, chain.draft_arrs[0..m_lo], chain.conf_arrs.?[0..m_lo], s, chain.conf_host[0..m_lo]);
            chain.n_conf_host = m_lo;
            const chain_ln = mtp_policy.mtpChainLogConf(chain.conf_host[0..m_lo]);
            const sync_ns = sync_watch.read();
            // Live sync-cost EMA: measured only on considered rounds, so it
            // holds the true per-sync cost (not the suppressed-round average).
            self.mtp_ev_sync_ms = mtpEmaMs(self.mtp_ev_sync_ms, sync_ns);
            if (tracing) {
                self.mtp_trace.add(.sync, sync_ns);
                ph.reset();
            }
            if (chain_ln >= plan.tau_ln) {
                chain.m = m_max;
                self.mtp_ext.rounds += 1;
                self.mtp_ext.dry_streak = 0;
                try mtpChainBuild(self, &chain, m_lo, m_max);
                try mtpChainDispatch(&chain, m_lo, m_max);
            } else {
                // Considered but the gate didn't clear — feeds the
                // dry-spell policy (mtpExtDryAllows).
                self.mtp_ext.dry_streak +|= 1;
            }
        }
        if (tracing) {
            self.mtp_trace.add(.ext, ph.read());
            ph.reset();
        }
    }
    const m: u32 = chain.m;
    if (m > mtp_mod.MAX_DEPTH) return error.MtpDepthRange;
    // Chain complete — release the chain hidden (only chunk B needed it).
    if (chain.h_chain) |h| {
        _ = mlx.mlx_array_free(h);
        chain.h_chain = null;
    }
    const draft_arrs = chain.draft_arrs;

    // ── Phase 2: record rollback anchors (NO snapshot on the GDN path) ──
    // A KVCache.snapshot() refcount-shares the KV buffers, which forces
    // verify's slice_update writes to COPY-on-write every full-attention
    // layer's WHOLE buffer — ~4.3 GB per round at 64k context, the
    // dominant round cost at long context. On a GDN trunk (every real MTP
    // target is a GDN hybrid) rollback needs only the pre-verify
    // LENGTH (KV truncate is offset-only; the stale tail past it is
    // unreachable) plus the verify pass's per-position SSM capture, so no
    // snapshot is taken at all. A hypothetical pure-attention target
    // (ssm_entries == null) keeps the proven snapshot + re-forward path.
    const kv_step_snap = self.ctx.cache.step;
    var kv_snap: ?trunk.KVCacheSnapshot = if (self.ctx.ssm_entries != null) null else try self.ctx.cache.snapshot();
    errdefer if (kv_snap) |*snap| snap.deinit();
    const moe_seq_offset_snap = self.ctx.moe_seq_offset.*;

    // ── Phase 3: verify input [t1, drafts...] as one [1, 1+m] tensor ──
    const glue_v = try arch_cooler.beginGlue(self.xfm);
    errdefer glue_v.abort();
    var verify_input = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(verify_input);
    {
        const reshape_2d = [_]c_int{ 1, 1 };
        var t1_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t1_2d);
        try mlx.check(mlx.mlx_reshape(&t1_2d, chain.t1_arr, &reshape_2d, 2, s));

        var drafts_2d_buf: [mtp_mod.MAX_DEPTH]mlx.mlx_array = undefined;
        const drafts_2d = drafts_2d_buf[0..m];
        var drafts_2d_n: usize = 0;
        defer for (drafts_2d[0..drafts_2d_n]) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        for (draft_arrs[0..m], drafts_2d) |dlazy, *out| {
            out.* = mlx.mlx_array_new();
            drafts_2d_n += 1;
            try mlx.check(mlx.mlx_reshape(out, dlazy, &reshape_2d, 2, s));
        }
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        _ = mlx.mlx_vector_array_append_value(vec, t1_2d);
        for (drafts_2d) |arr| _ = mlx.mlx_vector_array_append_value(vec, arr);
        try mlx.check(mlx.mlx_concatenate_axis(&verify_input, vec, 1, s));
    }
    try glue_v.keep(&verify_input);
    try glue_v.end();

    return .{
        .chain = chain,
        .tracing = tracing,
        .ph = ph,
        .round_watch = round_watch,
        .kv_step_snap = kv_step_snap,
        .kv_snap = kv_snap,
        .moe_seq_offset_snap = moe_seq_offset_snap,
        .verify_input = verify_input,
        .verify_len = 1 + m,
    };
}

/// Gives the verify's rows their cache-bias shifts from the head's own chance of each draft, a copied draft's from the
/// chance that the request's last copies held.
fn armRowBias(self: *Generator, st: *const MtpRoundState) !?*BiasController {
    const bias = arch_cooler.cacheBiasCtrl(self.xfm) orelse return null;
    const chain = &st.chain;
    var p: [mtp_mod.MAX_DEPTH]f32 = @splat(self.mtp_lookup.ema / (self.mtp_lookup.ema + 1));
    const known = p[0..if (chain.lookup) chain.m else @min(chain.n_conf, st.verify_len)];
    if (!chain.lookup and known.len > 0) {
        if (chain.n_conf_host >= known.len) {
            @memcpy(known, chain.conf_host[0..known.len]);
        } else {
            try readChainConfidence(self.xfm, chain.draft_arrs[0..known.len], chain.conf_arrs.?[0..known.len], self.xfm.s, known);
        }
        for (known) |*x| x.* = @exp(x.*);
    }
    bias.armRows(st.verify_len, known);
    return bias;
}

/// Phase 3 of a solo round: the trunk verify forward over `[t1, drafts…]`.
/// A batched group replaces this with one forward for every slot (`mtpGroupVerify`).
pub fn mtpRoundVerify(self: *Generator, st: *MtpRoundState) !void {
    const xfm = self.xfm;
    const tracing = st.tracing;
    const row_bias = try armRowBias(self, st);
    defer if (row_bias) |b| b.disarmRows();
    var new_hidden = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(new_hidden);
    var verify_hidden_all = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(verify_hidden_all);
    // Enable per-position SSM capture for the verify pass on a GDN trunk
    // so partial accept can roll back without re-forwarding the accepted
    // prefix (mirrors the serial path — the re-forward re-runs the 48-layer
    // sequential recurrence AND a full trunk weight read, and at depth > 1
    // MOST rounds are partial, so it dominated the round cost).
    self.ctx.capture_ssm_seq = self.ctx.ssm_entries != null;
    // Only the finish frees the capture on the request's entries: a round that fails before it frees it here.
    errdefer {
        self.ctx.capture_ssm_seq = false;
        if (self.ctx.ssm_entries) |entries| for (entries) |*entry| trunk.ssmFreeSpecCapture(entry);
    }
    // DIAGNOSTIC (SUSHI_MTP_TRACE_SYNC=1): drain the GPU before the
    // verify build so the `sync` lap shows the pending lazy work (draft
    // chain, rollback, commit) and `verify` the forward alone.
    if (tracing and trunk.diagEnvOnCached(&mtp_trace_sync_env, "SUSHI_MTP_TRACE_SYNC")) {
        var sync_watch = io_util.Stopwatch.init(self.timer.io);
        try mlx.check(mlx.mlx_array_eval(st.verify_input));
        self.mtp_trace.add(.sync, sync_watch.read());
        st.ph.reset();
    }
    // Captures the post-final-norm hidden at the LAST position (next
    // round's h_prev) AND all 1+m positions (history re-append).
    //
    // qwen4_exp: the n-gram PLE at trunk layer 1 is a HOST gather keyed on
    // these ids, and every id past t1 is still a lazy draft — gathering
    // eagerly parks the build of layers 2..N behind the whole draft chain
    // finishing on the GPU. Defer the leaf so the graph builds while the
    // chain runs, then sync ONCE (`flushDeferredPle`, below) before Phase
    // 4 evaluates anything. Other arches defer nothing.
    self.ctx.lazy_ids = true;
    arch_state.setVerifyRows(&xfm.config, &self.ctx.arch_ctx, true);
    defer arch_state.setVerifyRows(&xfm.config, &self.ctx.arch_ctx, false);
    const v_rows: u16 = @intCast(@min(st.verify_len, std.math.maxInt(u16)));
    const prev_pp = mlx.engine.setPassPhase(.{ .kind = .mtp_verify, .active_slots = 1, .total_rows = v_rows, .verify_rows = v_rows });
    defer _ = mlx.engine.setPassPhase(prev_pp);
    const verify_watch: ?io_util.Stopwatch = if (tracing or mtp_policy.verifyRowsEnabled(self)) io_util.Stopwatch.init(self.timer.io) else null;
    const tl_build_t0 = if (timeline.enabled()) timeline.nowNs() else 0;
    var verify_logits = xfm.forwardWithCaptureAll(&self.ctx, st.verify_input, &new_hidden, &verify_hidden_all) catch |e| {
        self.ctx.lazy_ids = false;
        self.ctx.capture_ssm_seq = false;
        arch_state.discardDeferred(xfm, &self.ctx);
        return e;
    };
    errdefer _ = mlx.mlx_array_free(verify_logits);
    self.ctx.lazy_ids = false;
    self.ctx.capture_ssm_seq = false;
    xfm.spec.verify_laps.ple_sync_ns = 0;
    const measured_ns = if (verify_watch) |watch| watch.read() else null;
    if (tl_build_t0 != 0) {
        const now = timeline.nowNs();
        if (now > tl_build_t0) timeline.recordCpuSpan("cpu.verify_build", now - tl_build_t0, -1);
    }
    if (tracing) {
        const build_ns = st.ph.read();
        self.mtp_trace.add(.verify, build_ns);
        self.mtp_trace.addSub(.build, build_ns);
        st.ph.reset();
    }
    const ple_lap = SubLap.start(tracing, self.timer.io);
    defer {
        if (xfm.spec.verify_laps.ple_sync_ns > 0) {
            timeline.recordCpuSpan("cpu.ple_sync", xfm.spec.verify_laps.ple_sync_ns, -1);
        }
        if (tracing) {
            ple_lap.stop(&self.mtp_trace, .ple);
            self.mtp_trace.addSub(.ple_sync, xfm.spec.verify_laps.ple_sync_ns);
        }
    }
    // Fill the deferred PLE leaf: the one host read of the verify ids, and
    // the point at which the entry's n-gram history + `spec_ple_tokens`
    // advance. Must precede BOTH the first eval of anything downstream of
    // the leaf (Phase 4) and `ssmRollbackFromCapture` (Phase 5).
    errdefer arch_state.discardDeferred(xfm, &self.ctx);
    try arch_state.flushDeferred(xfm, &self.ctx);
    _ = try self.penaltyShiftRows(&verify_logits, st.verify_input);
    st.verify_logits = verify_logits;
    st.new_hidden = new_hidden;
    st.verify_hidden_all = verify_hidden_all;
    if (measured_ns) |ns| self.verify_rows_hist.record(st.verify_len, ns);
}

fn recordVerifyBuild(hist: *spec_types.VerifyRowsHist, rows: usize, row: Trunk.VerifyLaps.Row) void {
    hist.record(rows, row.build_ns);
}

pub fn mtpGroupVerify(gens: []const *Generator, states: []const *MtpRoundState) !void {
    const n = gens.len;
    if (n != states.len) return error.MtpBatchLengthMismatch;
    if (n == 0 or n > MTP_GROUP_ROWS_MAX) return error.MtpBatchTooWide;
    const xfm = gens[0].xfm;
    for (gens[1..n]) |gen| {
        if (gen.xfm != xfm) return error.MtpGroupModelMismatch;
    }
    var rows: [MTP_GROUP_ROWS_MAX]mlx.mlx_array = undefined;
    var ctxs: [MTP_GROUP_ROWS_MAX]*ForwardCtx = undefined;
    var out_logits: [MTP_GROUP_ROWS_MAX]mlx.mlx_array = undefined;
    var out_last: [MTP_GROUP_ROWS_MAX]mlx.mlx_array = undefined;
    var out_all: [MTP_GROUP_ROWS_MAX]mlx.mlx_array = undefined;
    for (gens[0..n], states[0..n], 0..) |gen, st, i| {
        rows[i] = st.verify_input;
        ctxs[i] = &gen.ctx;
    }
    var rollback: [MTP_GROUP_ROWS_MAX]Trunk.VerifyRollback = undefined;
    const retain_rollback = n > 1 and arch_state.rowVerify(&xfm.arch_state);
    for (gens, states) |gen, st| st.verify_ctx = &gen.ctx;
    var row_ns: [MTP_GROUP_ROWS_MAX]Trunk.VerifyLaps.Row = undefined;
    var tracing_any = false;
    const record_rows = mtp_policy.verifyRowsEnabled(gens[0]);
    for (states[0..n]) |st| {
        if (st.tracing) tracing_any = true;
    }
    try xfm.forwardRowAxisVerify(rows[0..n], ctxs[0..n], out_logits[0..n], out_last[0..n], out_all[0..n], if (tracing_any or record_rows) row_ns[0..n] else null, if (retain_rollback) rollback[0..n] else null);
    // Every row owns its outputs before any shift may fail, so the round's unwind frees them all.
    for (states[0..n], 0..) |st, i| {
        if (retain_rollback) st.verify_rollback = rollback[i];
        st.verify_logits = out_logits[i];
        st.new_hidden = out_last[i];
        st.verify_hidden_all = out_all[i];
    }
    // Row 0 owns the joined block for the round when the lm_head ran once.
    states[0].group_logits = xfm.takeJoinedVerifyLogits();
    var shifted_any = false;
    for (gens[0..n], states[0..n], 0..) |gen, st, i| {
        if (try gen.penaltyShiftRows(&st.verify_logits, st.verify_input)) shifted_any = true;

        if (st.tracing) {
            gen.mtp_trace.add(.verify, row_ns[i].total());
            const laps = xfm.spec.verify_laps;
            gen.mtp_trace.addSub(.build, laps.build_ns);
            gen.mtp_trace.addSub(.ple, laps.ple_ns);
            gen.mtp_trace.addSub(.ple_sync, laps.ple_sync_ns);
            st.ph.reset();
        }
    }
    if (record_rows or tracing_any) {
        for (gens, states, row_ns[0..n]) |gen, st, row| {
            if (record_rows or st.tracing) recordVerifyBuild(&gen.verify_rows_hist, st.verify_len, row);
        }
    }
    // The joined block holds the lm_head's unshifted rows.
    if (shifted_any and states[0].group_logits.ctx != null) {
        _ = mlx.mlx_array_free(states[0].group_logits);
        states[0].group_logits = .{ .ctx = null };
    }
}

pub fn mtpGroupAccept(gens: []const *Generator, states: []const *MtpRoundState) !void {
    const n = gens.len;
    std.debug.assert(n == states.len);
    if (n == 0) return;
    var any_tracing = false;
    for (states[0..n]) |st| {
        if (st.tracing) any_tracing = true;
    }
    const dispatch_lap = SubLap.start(any_tracing, gens[0].timer.io);
    defer if (dispatch_lap.read()) |taken| {
        for (gens[0..n], states[0..n]) |gen, st| {
            if (st.tracing) gen.mtp_trace.addSub(.dispatch, taken);
        }
    };
    for (gens[1..n]) |gen| {
        if (gen.xfm != gens[0].xfm) return error.MtpGroupModelMismatch;
    }
    const s = gens[0].xfm.s;
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    errdefer for (states[0..n]) |st| {
        st.verify_argmax.deinit();
        st.releasePreparedAccept();
    };
    for (gens[0..n], states[0..n]) |gen, st| {
        if (st.plain_rider) {
            if (gen.mtp != null) _ = mlx.mlx_vector_array_append_value(eval_vec, st.new_hidden);
        } else {
            for (st.chain.draft_arrs[0..st.chain.m]) |arr| _ = mlx.mlx_vector_array_append_value(eval_vec, arr);
            _ = mlx.mlx_vector_array_append_value(eval_vec, st.new_hidden);
            _ = mlx.mlx_vector_array_append_value(eval_vec, st.verify_hidden_all);
        }
        if (!sampler.isGreedyTemperature(gen.sampling.temperature)) continue;
        const glue_a = try arch_cooler.beginGlue(gen.xfm);
        errdefer glue_a.abort();
        st.verify_argmax = try verifyArgmax(st.verify_logits, gen.sampling.suppress_mask, s);
        if (st.verify_argmax.present()) try glue_a.keep(&st.verify_argmax.arr);
        try glue_a.end();
        _ = mlx.mlx_vector_array_append_value(eval_vec, st.verify_argmax.lazy());
    }
    {
        const glue_sa = try arch_cooler.beginGlue(gens[0].xfm);
        errdefer glue_sa.abort();
        try mtpGroupSampledAccept(gens[0..n], states[0..n], eval_vec, s);
        for (states[0..n]) |st| {
            if (st.accept_p.ctx != null) try glue_sa.keep(&st.accept_p);
            if (st.accept_q.ctx != null) try glue_sa.keep(&st.accept_q);
            if (st.corr.ctx != null) try glue_sa.keep(&st.corr);
        }
        try glue_sa.end();
        for (states[0..n]) |st| {
            if (st.accept_p.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, st.accept_p);
            if (st.accept_q.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, st.accept_q);
            if (st.corr.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, st.corr);
        }
    }
    try mlx.check(mlx.mlx_async_eval(eval_vec));
}

/// Whether ONE filtered block can serve every sampled row of a group: the
/// filter is per REQUEST, and one categorical cannot carry a per-row key.
pub fn mtpGroupAcceptBatchable(params: []const sampler.SamplingParams) bool {
    if (params.len == 0) return false;
    return sampler.sampleRowsHomogeneous(params) and !sampler.sampleRowsAnySeed(params);
}

/// Phase 4 for the sampled rows of a group, built together: ONE
/// `probsAllPositions` over their joined verify logits — the block the
/// lm_head already projected in one go — and each row's accept graph on the
/// group's single async eval, instead of a build-wait-build staircase per
/// row. Declines (every row then builds its own in `mtpRoundFinish`) when
/// the rows do not share one sampler, any row is seeded, or a row was
/// padded past `1 + m`. A row that draws by position takes its own draws.
pub fn mtpGroupSampledAccept(
    gens: []const *Generator,
    states: []const *MtpRoundState,
    eval_vec: mlx.mlx_vector_array,
    s: mlx.mlx_stream,
) !void {
    _ = eval_vec;
    if (gens.len != states.len) return error.MtpBatchLengthMismatch;
    if (gens.len > MTP_GROUP_ROWS_MAX) return error.MtpBatchTooWide;
    var rows: [MTP_GROUP_ROWS_MAX]usize = undefined;
    var params: [MTP_GROUP_ROWS_MAX]sampler.SamplingParams = undefined;
    var k: usize = 0;
    for (gens, states, 0..) |gen, st, i| {
        if (sampler.isGreedyTemperature(gen.sampling.temperature)) continue;
        if (st.plain_rider) {
            if (mtp_policy.mtpDrawsAtPositions(gen)) {
                st.corr = try sampler.verifyDraws(st.verify_logits, 0, gen.sampling, s);
            } else {
                const drawn = try sampler.sampleTokenLazy(st.verify_logits, mtpSamplingDraw(gen, gen.sampling), s);
                defer _ = mlx.mlx_array_free(drawn);
                st.corr = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&st.corr, drawn, .int32, s));
            }
            continue;
        }
        if (mtp_policy.mtpDrawsAtPositions(gen)) {
            st.corr = try sampler.verifyDraws(st.verify_logits, st.chain.m, gen.sampling, s);
            continue;
        }
        if (st.chain.m == 0 or st.verify_len != 1 + st.chain.m) return;
        rows[k] = i;
        params[k] = gen.sampling;
        k += 1;
    }
    if (k == 0 or !mtpGroupAcceptBatchable(params[0..k])) return;

    // Offsets of each sampled row in the block, ascending: the projection's
    // own `offset += row.seq` walk, which is why the joined array can stand
    // in for the concatenation whenever every row of it is sampled.
    var offs: [MTP_GROUP_ROWS_MAX]c_int = undefined;
    var total: c_int = 0;
    for (rows[0..k], 0..) |i, j| {
        offs[j] = total;
        total += @intCast(states[i].verify_len);
    }

    const joined = states[0].group_logits;
    const use_joined = k == gens.len and joined.ctx != null and blk: {
        const joined_shape = mlx.getShape(joined);
        break :blk joined_shape.len == 3 and joined_shape[1] == total;
    };
    var block = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block);
    if (use_joined) {
        try mlx.check(mlx.mlx_array_set(&block, joined));
    } else {
        var parts: [MTP_GROUP_ROWS_MAX]mlx.mlx_array = undefined;
        for (rows[0..k], 0..) |i, j| parts[j] = states[i].verify_logits;
        const vec = mlx.mlx_vector_array_new_data(&parts, k);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&block, vec, 1, s));
    }

    const probs = try sampler.groupProbsBlock(block, params[0], s);
    defer _ = mlx.mlx_array_free(probs);
    for (rows[0..k], 0..) |i, j| {
        const st = states[i];
        const row_probs = try sampler.groupProbsRow(probs, offs[j], st.verify_len, s);
        defer _ = mlx.mlx_array_free(row_probs);
        // The row's OWN draw index: only the filter is shared, so a seeded row keeps its own key.
        const gen = gens[i];
        const bg = try mtpBatchedAcceptGraph(
            row_probs,
            st.chain.draft_arrs[0..st.chain.m],
            if (st.chain.q_probs) |qs| qs[0..st.chain.m] else null,
            st.chain.m,
            mtpSamplingDraw(gen, gen.sampling),
            s,
        );
        st.accept_p = bg.accept_p;
        st.accept_q = bg.accept_q;
        st.corr = bg.corr_samples;
    }
}

/// Phases 4–5 of a round: accept, stash the history, commit or roll back.
/// `st.verify_len` may exceed `1 + m` when a batched group padded the row;
/// then even a full accept takes the rollback arm (KV + SSM clamp to `1 + m`).
pub fn mtpStopPrefix(drafts: []const u32, accepted: u32, eos: []const u32, consecutive_pad: u32) spec_commit.StopPrefix {
    return spec_commit_core.stopPrefixWithPad(drafts, accepted, eos, consecutive_pad);
}

/// Builds a 1-token (`width = 0`) rider state so a plain slot shares the grouped verify
/// trunk forward instead of paying a second full trunk forward pass.
pub fn mtpPlainRiderInit(self: *Generator) !MtpRoundState {
    const t1 = self.next_token_id;
    const tok_i32: i32 = @intCast(t1);
    const shape = [_]c_int{ 1, 1 };
    const glue = try arch_cooler.beginGlue(self.xfm);
    errdefer glue.abort();
    var verify_input = try mlx.newData(&tok_i32, &shape, .int32);
    errdefer _ = mlx.mlx_array_free(verify_input);
    try glue.keep(&verify_input);
    try glue.end();
    const zero_plan = MtpRoundPlan{ .m_lo = 0, .m_hi = 0, .tau_ln = 0 };
    return .{
        .chain = .{
            .plan = zero_plan,
            .off0 = 0,
            .head_input_rows = 0,
            .t1 = t1,
            .t1_arr = .{ .ctx = null },
            .drafts = &.{},
            .draft_arrs = undefined,
            .n_drafted = 0,
            .conf_arrs = null,
            .n_conf = 0,
            .q_probs = null,
            .n_qp = 0,
            .h_chain = null,
            .m = 0,
        },
        .tracing = false,
        .ph = io_util.Stopwatch.init(self.timer.io),
        .round_watch = io_util.Stopwatch.init(self.timer.io),
        .kv_step_snap = self.ctx.cache.step,
        .kv_snap = null,
        .moe_seq_offset_snap = self.ctx.moe_seq_offset.*,
        .verify_input = verify_input,
        .verify_len = 1,
        .plain_rider = true,
    };
}

/// Finishes a width-0 plain rider that shared a grouped verify forward: samples its next token,
/// refreshes `last_hidden` for MTP-capable slots without touching head cache/stash or MTP stats,
/// frees transient SSM capture / rollback handles, and commits the 1 emitted token.
pub fn mtpPlainRiderFinish(self: *Generator, allocator: std.mem.Allocator, st: *MtpRoundState) !?DrafterStepResult {
    var failed = false;
    defer if (!failed) {
        if (st.verify_rollback) |*saved| saved.deinit();
        st.verify_rollback = null;
        st.verify_ctx = null;
    };
    errdefer failed = true;
    std.debug.assert(st.plain_rider);
    defer if (self.ctx.ssm_entries) |entries| {
        for (entries) |*entry| trunk.ssmFreeSpecCapture(entry);
    };

    const t1 = st.chain.t1;
    const stochastic = !sampler.isGreedyTemperature(self.sampling.temperature);
    const used_prepared_corr = stochastic and st.corr.ctx != null;
    const next_pending: u32 = blk: {
        if (stochastic) {
            if (st.corr.ctx != null) {
                try mlx.check(mlx.mlx_array_eval(st.corr));
                var v: i32 = 0;
                try mlx.check(mlx.mlx_array_item_int32(&v, st.corr));
                break :blk @intCast(v);
            }
            const lazy = try self.sampleLazy(st.verify_logits);
            defer _ = mlx.mlx_array_free(lazy);
            try mlx.check(mlx.mlx_array_eval(lazy));
            var v: i32 = 0;
            try mlx.check(mlx.mlx_array_item_int32(&v, lazy));
            break :blk @intCast(v);
        }
        var verify_argmax = st.verify_argmax;
        st.verify_argmax = .{};
        defer verify_argmax.deinit();
        if (!verify_argmax.present()) {
            const glue_arg = try arch_cooler.beginGlue(self.xfm);
            errdefer glue_arg.abort();
            verify_argmax = try verifyArgmax(st.verify_logits, self.sampling.suppress_mask, self.xfm.s);
            if (verify_argmax.present()) try glue_arg.keep(&verify_argmax.arr);
            try glue_arg.end();
        }
        try mlx.check(mlx.mlx_array_eval(verify_argmax.lazy()));
        const ids = try verify_argmax.ids(1);
        break :blk @intCast(ids[0]);
    };

    if (st.verify_logits.ctx != null) {
        _ = mlx.mlx_array_free(st.verify_logits);
        st.verify_logits = .{ .ctx = null };
    }
    if (st.verify_hidden_all.ctx != null) {
        _ = mlx.mlx_array_free(st.verify_hidden_all);
        st.verify_hidden_all = .{ .ctx = null };
    }
    // `sampleLazy` already advances `sampling.draw`; greedy and group-prepared `verifyDraws` do not.
    if (mtp_policy.mtpDrawsAtPositions(self) and (!stochastic or used_prepared_corr)) {
        self.sampling.draw +%= 1;
    }

    const tokens = try allocator.alloc(u32, 1);
    errdefer allocator.free(tokens);
    tokens[0] = t1;
    try self.generated_ids.append(allocator, t1);

    if (self.mtp != null and st.new_hidden.ctx != null) {
        if (self.has_last_hidden) _ = mlx.mlx_array_free(self.last_hidden);
        self.last_hidden = st.new_hidden;
        st.new_hidden = .{ .ctx = null };
        self.has_last_hidden = true;
        self.mtp_hidden_stale = false;
    } else if (st.new_hidden.ctx != null) {
        _ = mlx.mlx_array_free(st.new_hidden);
        st.new_hidden = .{ .ctx = null };
    }

    if (group_planner.enabled() and self.mtp_planner_owned) {
        self.mtp_planner_plain_ticks += 1;
    }
    self.next_token_id = next_pending;
    self.advanceStep(1);
    self.trunk_stands_at = self.ctx.moe_seq_offset.*;
    self.thoughtPointTake();
    st.retained = 1;
    st.releaseFinishedArrays();
    return DrafterStepResult{
        .tokens = tokens,
        .accepted_tokens = 0,
    };
}

// Cap accepted drafts with capAcceptedForTokenBudget before committing.
pub fn mtpRoundFinish(self: *Generator, allocator: std.mem.Allocator, st: *MtpRoundState) !?DrafterStepResult {
    var failed = false;
    defer if (!failed) {
        if (st.verify_rollback) |*saved| saved.deinit();
        st.verify_rollback = null;
        st.verify_ctx = null;
    };
    errdefer failed = true;
    const xfm = self.xfm;
    const s = xfm.s;
    const tracing = st.tracing;
    var ph = st.ph;
    var round_watch = st.round_watch;
    const chain = &st.chain;
    const plan = chain.plan;
    const m_lo: u32 = plan.m_lo;
    const m_max: u32 = plan.m_hi;
    const m: u32 = chain.m;
    if (m > mtp_mod.MAX_DEPTH) return error.MtpDepthRange;
    const observed_limit = @min(m, self.max_tokens -| self.completion_tokens -| 1);
    const t1: u32 = chain.t1;
    const mtp_off0: usize = chain.off0;
    const drafts = chain.drafts;
    const draft_arrs = chain.draft_arrs;
    const q_probs = chain.q_probs;
    const kv_step_snap = st.kv_step_snap;
    const moe_seq_offset_snap = st.moe_seq_offset_snap;
    var verify_logits = st.verify_logits;
    st.verify_logits = .{ .ctx = null };
    errdefer _ = mlx.mlx_array_free(verify_logits);
    var new_hidden = st.new_hidden;
    st.new_hidden = .{ .ctx = null };
    errdefer _ = mlx.mlx_array_free(new_hidden);
    const verify_hidden_all = st.verify_hidden_all;
    // Always free the transient capture buffers before returning, however
    // we exit this round (full accept, partial accept, or error).
    defer if (self.ctx.ssm_entries) |entries| {
        for (entries) |*entry| trunk.ssmFreeSpecCapture(entry);
    };
    // A lookup round is no MTP width sample, nor is the MTP round after one:
    // its first head step consumes a wider history stash than MTP makes.
    const times_round = !chain.lookup and !self.mtp_lookup.after_lookup;
    self.mtp_lookup.after_lookup = chain.lookup;
    if (chain.lookup) {
        self.mtp_lookup.rounds += 1;
        self.mtp_lookup.drafted += m;
    } else {
        self.mtp_attempted += 1;
        self.mtp_drafted_tokens += m;
    }

    // ── Phase 4: decide longest accepted prefix ──
    // Stochastic path is fully BATCHED: accept probabilities for every
    // draft AND a candidate correction token for every possible reject
    // position are built lazily (draft ids stay lazy arrays — never read
    // on the CPU inside a graph-building loop), then ONE async eval
    // realizes the whole round. The old per-draft probAt()/sampleResidual()
    // calls cost one GPU round-trip sync EACH — 3-5 syncs per round that
    // stalled the pipeline for milliseconds while the GPU sat idle.
    const stochastic = !sampler.isGreedyTemperature(self.sampling.temperature);
    // By position, a sampled row's verdict reads the target's draws as a greedy row's reads its argmax.
    const by_draws = stochastic and mtp_policy.mtpDrawsAtPositions(self);
    const leviathan = stochastic and !by_draws;
    const vl_shape = mlx.getShape(verify_logits);

    var accept_p_vec = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(accept_p_vec);
    var accept_q_vec: mlx.mlx_array = .{ .ctx = null };
    defer if (accept_q_vec.ctx != null) {
        _ = mlx.mlx_array_free(accept_q_vec);
    };
    // ONE [1+m] pre-sampled correction array, indexed at the realized accept.
    var corr_batch: mlx.mlx_array = .{ .ctx = null };
    defer if (corr_batch.ctx != null) {
        _ = mlx.mlx_array_free(corr_batch);
    };

    // The group already built and dispatched this row's Phase 4 with the rest
    // of the round (`mtpGroupSampledAccept`); nothing here but the handover.
    const prepared = stochastic and st.corr.ctx != null;
    if (prepared) {
        if (st.accept_p.ctx != null) {
            _ = mlx.mlx_array_free(accept_p_vec);
            accept_p_vec = st.accept_p;
        }
        accept_q_vec = st.accept_q;
        corr_batch = st.corr;
        st.accept_p = .{ .ctx = null };
        st.accept_q = .{ .ctx = null };
        st.corr = .{ .ctx = null };
    } else if (by_draws) {
        const glue_f = try arch_cooler.beginGlue(self.xfm);
        errdefer glue_f.abort();
        corr_batch = try sampler.verifyDraws(verify_logits, m, self.sampling, s);
        try glue_f.keep(&corr_batch);
        try glue_f.end();
    } else if (stochastic) {
        // A group-padded row filters only the 1+m positions it reads.
        const glue_f = try arch_cooler.beginGlue(self.xfm);
        errdefer glue_f.abort();
        {
            var live_logits = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(live_logits);
            try mlx.check(mlx.mlx_slice(&live_logits, verify_logits, &.{ 0, 0, 0 }, 3, &.{ vl_shape[0], @intCast(1 + m), vl_shape[2] }, 3, &.{ 1, 1, 1 }, 3, s));
            const probs_all = try sampler.probsAllPositions(live_logits, self.sampling, s);
            defer _ = mlx.mlx_array_free(probs_all);
            const bg = try mtpBatchedAcceptGraph(
                probs_all,
                draft_arrs[0..m],
                if (q_probs) |qs| qs[0..m] else null,
                m,
                mtpSamplingDraw(self, self.sampling),
                s,
            );
            corr_batch = bg.corr_samples;
            _ = mlx.mlx_array_free(accept_p_vec);
            accept_p_vec = bg.accept_p;
            accept_q_vec = bg.accept_q;
        }
        try glue_f.keep(&corr_batch);
        try glue_f.keep(&accept_p_vec);
        if (accept_q_vec.ctx != null) try glue_f.keep(&accept_q_vec);
        try glue_f.end();
    }

    const group_argmax = st.verify_argmax.present();
    var verify_argmax = st.verify_argmax;
    st.verify_argmax = .{};
    defer verify_argmax.deinit();
    if (!group_argmax and !stochastic) {
        const glue_arg = try arch_cooler.beginGlue(self.xfm);
        errdefer glue_arg.abort();
        verify_argmax = try verifyArgmax(verify_logits, self.sampling.suppress_mask, s);
        if (verify_argmax.present()) try glue_arg.keep(&verify_argmax.arr);
        try glue_arg.end();
    }
    _ = mlx.mlx_array_free(verify_logits);
    verify_logits = .{ .ctx = null };
    if (tracing) {
        self.mtp_trace.add(.corr, ph.read());
        ph.reset();
    }

    // ── Phase 4b: one batched async eval for the whole round ──
    // A prepared row rode the group's eval; everything here is already on it.
    const dispatch_lap = SubLap.start(tracing, self.timer.io);
    if (!prepared) {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        for (draft_arrs[0..m]) |arr| _ = mlx.mlx_vector_array_append_value(eval_vec, arr);
        if (stochastic) {
            if (leviathan) _ = mlx.mlx_vector_array_append_value(eval_vec, accept_p_vec);
            if (accept_q_vec.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, accept_q_vec);
            _ = mlx.mlx_vector_array_append_value(eval_vec, corr_batch);
        } else {
            _ = mlx.mlx_vector_array_append_value(eval_vec, verify_argmax.lazy());
        }
        _ = mlx.mlx_vector_array_append_value(eval_vec, new_hidden);
        _ = mlx.mlx_vector_array_append_value(eval_vec, verify_hidden_all);
        try mlx.check(mlx.mlx_async_eval(eval_vec));
    }
    dispatch_lap.stop(&self.mtp_trace, .dispatch);
    const wait_lap = SubLap.start(tracing, self.timer.io);
    for (draft_arrs[0..m], 0..) |arr, idx| {
        try mlx.check(mlx.mlx_array_eval(arr));
        var v: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&v, arr));
        drafts[idx] = @intCast(v);
    }
    if (!stochastic) {
        // Separate graph branch from the draft chain — force it before
        // bulk-reading (see the v26.5.6 0%-acceptance note in nextDrafter).
        try mlx.check(mlx.mlx_array_eval(verify_argmax.lazy()));
    }
    wait_lap.stop(&self.mtp_trace, .wait);

    var accepted_raw: u32 = 0;
    var accepted: u32 = 0;
    var greedy_next_pending: u32 = 0;
    if (by_draws) {
        try mlx.check(mlx.mlx_array_eval(corr_batch));
        const d = mlx.mlx_array_data_int32(corr_batch) orelse return error.TensorArrayDataNull;
        accepted = mtpGreedyVerdict(d[0 .. 1 + m], drafts[0..m], self.completion_tokens, self.max_tokens).accepted;
    } else if (stochastic) {
        // Sharp drafts: full Leviathan ratio min(1, p/q) against the
        // proposal's own density. Greedy-forced drafts keep the exact
        // one-hot rule min(1, target_p).
        try mlx.check(mlx.mlx_array_eval(accept_p_vec));
        const p_data = mlx.mlx_array_data_float32(accept_p_vec) orelse {
            return error.TensorArrayDataNull;
        };
        var q_data: ?[]const f32 = null;
        if (accept_q_vec.ctx != null) {
            try mlx.check(mlx.mlx_array_eval(accept_q_vec));
            const q_ptr = mlx.mlx_array_data_float32(accept_q_vec) orelse {
                return error.TensorArrayDataNull;
            };
            q_data = q_ptr[0..m];
        }
        accepted_raw = mtp_acceptance.exactPrefix(p_data[0..m], q_data, &self.prng);
        accepted = mtp_plan.capAcceptedForTokenBudget(
            accepted_raw,
            self.completion_tokens,
            self.max_tokens,
        );
    } else {
        const verdict = try mtpAcceptRowGreedy(verify_argmax, st.verify_len, drafts[0..m], self.completion_tokens, self.max_tokens);
        accepted = verdict.accepted;
        greedy_next_pending = verdict.next_pending;
    }

    const stop_prefix = mtpStopPrefix(drafts, accepted, self.eos_token_ids, self.consecutive_pad);
    if (stop_prefix.stop) |token| log.debug("[mtp-stop] accepted stop token={d} accepted={d}->{d}\n", .{ token, accepted, stop_prefix.accepted });
    accepted = stop_prefix.accepted;
    var next_pending: u32 = blk: {
        if (stop_prefix.stop) |stop| break :blk stop;
        if (leviathan and spec_commit_core.budgetCutTerminal(accepted_raw, stop_prefix, self.completion_tokens, self.max_tokens)) {
            break :blk drafts[accepted];
        }
        if (stochastic) {
            try mlx.check(mlx.mlx_array_eval(corr_batch));
            const d = mlx.mlx_array_data_int32(corr_batch) orelse {
                return error.TensorArrayDataNull;
            };
            break :blk @intCast(d[accepted]);
        } else {
            break :blk greedy_next_pending;
        }
    };
    // A round that carries the thought's closer ends on it, so the state stands where the restore point sits.
    if (self.thought_point != null and accepted < 64) {
        var path: [64]u32 = undefined;
        path[0] = t1;
        @memcpy(path[1 .. 1 + accepted], drafts[0..accepted]);
        if (self.thoughtRoundCut(path[0 .. 1 + accepted], moe_seq_offset_snap)) |keep| {
            const cut = mtp_plan.cutMtpRound(drafts, accepted, next_pending, keep);
            accepted = cut.accepted;
            next_pending = cut.pending;
        }
    }

    if (tracing) {
        self.mtp_trace.add(.eval, ph.read());
        ph.reset();
    }
    log.debug("  [mtp-round] off0={d} t1={d} m={d}/{d} drafts={any} accepted={d}\n", .{ mtp_off0, t1, m, m_max, drafts[0..m], accepted });
    // The pending token stands at the position after the kept drafts.
    if (mtp_policy.mtpDrawsAtPositions(self)) self.sampling.draw +%= accepted + 1;

    // ── Phase 5a: stash the committed history for a DEFERRED append ──
    // The old shape paid a second head forward (appendHistory) here every
    // round to rebuild history from true verify hiddens — then the next
    // round's first draft re-entered the head anyway. Instead, stash the
    // (tokens, hiddens) pair — tokens as [t1, drafts[0..accepted]], the
    // hiddens the SAME concat of h_prev + ORIGINAL verify hiddens the old
    // appendHistory received — and fold the append into that first draft
    // step (the i==0 merged branch above). The head cache keeps this
    // round's draft tail past mtp_off0 until the consume-time truncate;
    // nothing reads it in between. Rounds with no successor (EOS/length/
    // runtime disable) never pay for the append; deinit frees the stash.
    {
        std.debug.assert(self.mtp_hist_stash == null);
        const n_commit: usize = accepted;
        var ids_buf: [mtp_mod.MAX_DEPTH + 1]i32 = undefined;
        const ids_i32 = ids_buf[0 .. 1 + n_commit];
        ids_i32[0] = @intCast(t1);
        for (drafts[0..n_commit], 0..) |d, idx| ids_i32[1 + idx] = @intCast(d);
        const id_shape = [_]c_int{@intCast(1 + n_commit)};
        const glue_h = try arch_cooler.beginGlue(self.xfm);
        errdefer glue_h.abort();
        var stash_ids = try mlx.newData(ids_i32.ptr, &id_shape, .int32);
        errdefer _ = mlx.mlx_array_free(stash_ids);

        var hist_hidden = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(hist_hidden);
        if (n_commit == 0) {
            try mlx.check(mlx.mlx_array_set(&hist_hidden, self.last_hidden));
        } else {
            const vh_shape = mlx.getShape(verify_hidden_all);
            var vh_slice = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vh_slice);
            const start = [_]c_int{ 0, 0, 0 };
            const stop = [_]c_int{ 1, @intCast(n_commit), vh_shape[2] };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&vh_slice, verify_hidden_all, &start, 3, &stop, 3, &strides, 3, s));
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_vector_array_append_value(vec, self.last_hidden);
            _ = mlx.mlx_vector_array_append_value(vec, vh_slice);
            try mlx.check(mlx.mlx_concatenate_axis(&hist_hidden, vec, 1, s));
        }
        try glue_h.keep(&stash_ids);
        try glue_h.keep(&hist_hidden);
        try glue_h.end();
        self.mtp_hist_stash = .{
            .ids = stash_ids,
            .hidden = hist_hidden,
            .n = 1 + n_commit,
            .off0 = mtp_off0,
        };
        for (ids_i32, 0..) |id, idx| self.mtp_hist_stash.?.host_ids[idx] = @intCast(id);
    }
    if (tracing) {
        self.mtp_trace.add(.hist, ph.read());
        ph.reset();
    }

    // ── Phase 5b: commit / rollback the trunk ──
    st.retained = mtpRetained(accepted);
    if (mtpFullAccept(accepted, m, st.verify_len)) {
        const tokens = try allocator.alloc(u32, 1 + m);
        errdefer allocator.free(tokens);
        tokens[0] = t1;
        for (drafts[0..m], 0..) |d, idx| tokens[1 + idx] = d;

        try self.generated_ids.append(allocator, t1);
        for (drafts[0..m]) |d| try self.generated_ids.append(allocator, d);

        if (self.has_last_hidden) _ = mlx.mlx_array_free(self.last_hidden);
        self.last_hidden = new_hidden;
        self.has_last_hidden = true;
        new_hidden = .{ .ctx = null };

        mtpRoundAcceptObserve(self, chain.lookup, m, m);
        self.consecutive_pad = spec_commit_core.advanceConsecutivePad(self.consecutive_pad, drafts[0..m]);
        self.next_token_id = next_pending;
        self.advanceStep(1 + m);

        if (!chain.lookup) {
            mtp_policy.mtpPlannerObserve(self, observed_limit, m);
            if (!group_planner.enabled() or self.mtp_planner_width == null) {
                if (mtpAdaptiveEnabled()) mtp_policy.updateMtpEvRound(self, m, m) else mtp_policy.updateMtpDepth(self, m, m);
            }
        }
        if (tracing) {
            self.mtp_trace.add(.commit, ph.read());
            ph.reset();
        }
        // Release dead tensors from the completed round before pre-drafting the next round so
        // fixed-ring banks (`glue_f32_vocab`, `draft_tok_fixed`, `glue_i32`, `hidden_all_fixed`, etc.)
        // are never double-occupied by old+new chains simultaneously.
        verify_argmax.deinit();
        if (accept_p_vec.ctx != null) {
            _ = mlx.mlx_array_free(accept_p_vec);
            accept_p_vec = .{ .ctx = null };
        }
        if (accept_q_vec.ctx != null) {
            _ = mlx.mlx_array_free(accept_q_vec);
            accept_q_vec = .{ .ctx = null };
        }
        if (corr_batch.ctx != null) {
            _ = mlx.mlx_array_free(corr_batch);
            corr_batch = .{ .ctx = null };
        }
        st.releaseFinishedArrays();
        try mtpMaybePreDraft(self, allocator);
        if (tracing) {
            self.mtp_trace.add(.predraft, ph.read());
            self.mtp_gap_watch = io_util.Stopwatch.init(self.timer.io);
        }
        mtp_policy.mtpTraceRoundEnd(self, m, m, m_lo);
        if (times_round) {
            mtp_policy.mtpRoundEndObserve(self, m, m + 1, m_max > m_lo, m_lo, plan.width_trial, @as(f32, @floatFromInt(round_watch.read())) / @as(f32, std.time.ns_per_ms));
            self.mtp_ev_round_ms = mtpEmaMs(self.mtp_ev_round_ms, round_watch.read());
        } else {
            if (chain.lookup) mtpLookupObserve(self, m, m + 1);
            mtp_policy.mtpRoundUntimed(self);
        }
        self.trunk_stands_at = self.ctx.moe_seq_offset.*;
        self.thoughtPointTake();
        return DrafterStepResult{
            .tokens = tokens,
            .accepted_tokens = m,
        };
    }

    // Partial accept: roll back the trunk. On a GDN trunk the verify pass
    // captured per-position SSM/conv state, so roll back by truncating the
    // KV cache to the accepted length and slicing the capture — NO
    // re-forward of the accepted prefix (mirrors the serial fast path; the
    // re-forward is a full trunk weight read, and at depth > 1 most rounds
    // are partial, so it dominated the round cost). The next round's
    // h_prev is the TRUE verify hidden at the last committed position
    // (input index `accepted`), which forwardWithCaptureAll captured.
    // Non-GDN archs keep the proven restore + re-forward fallback.
    _ = mlx.mlx_array_free(new_hidden);
    new_hidden = .{ .ctx = null };

    const gdn_captured = if (self.ctx.ssm_entries) |entries|
        entries.len > 0 and trunk.ssmHasSpecCapture(&entries[0])
    else
        false;

    var re_new_hidden = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(re_new_hidden);
    if (gdn_captured) {
        const accepted_len: usize = 1 + @as(usize, accepted);
        // `truncate` overwrites cache.step with its length arg; on this
        // family cache.step is a stale counter the model never reads
        // (positioning is moe_seq_offset), so preserve the pre-verify
        // value — keeps prefix-cache kv_step bookkeeping identical to
        // the restore-based fallback (same rule as the serial path).
        try self.ctx.cache.truncate(moe_seq_offset_snap + accepted_len, s);
        self.ctx.cache.step = kv_step_snap;
        {
            const glue_rb = try arch_cooler.beginGlue(xfm);
            errdefer glue_rb.abort();
            try self.rollbackSsmFromCapture(self.ctx.ssm_entries.?, accepted, st.verify_len, s);
            try glue_rb.end();
        }
        self.ctx.moe_seq_offset.* = moe_seq_offset_snap + accepted_len;

        const vh_shape = mlx.getShape(verify_hidden_all);
        const start = [_]c_int{ 0, @intCast(accepted), 0 };
        const stop = [_]c_int{ 1, @as(c_int, @intCast(accepted)) + 1, vh_shape[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&re_new_hidden, verify_hidden_all, &start, 3, &stop, 3, &strides, 3, s));
    } else if (st.kv_snap) |*snap| {
        try self.ctx.cache.restore(snap);
        self.ctx.moe_seq_offset.* = moe_seq_offset_snap;

        const re_seq_len: c_int = @intCast(1 + accepted);
        var re_buf: [mtp_mod.MAX_DEPTH + 1]i32 = undefined;
        const re_input_buf = re_buf[0 .. 1 + accepted];
        re_input_buf[0] = @intCast(t1);
        for (drafts[0..accepted], 0..) |d, idx| re_input_buf[1 + idx] = @intCast(d);
        const re_shape = [_]c_int{ 1, re_seq_len };
        const re_input = try generate_mod.idsArray(xfm, @ptrCast(re_input_buf.ptr), &re_shape);
        defer _ = mlx.mlx_array_free(re_input);

        const re_logits = try xfm.forwardWithCapture(&self.ctx, re_input, &re_new_hidden);
        _ = mlx.mlx_array_free(re_logits);
    } else {
        // GDN trunk whose verify pass produced no capture — cannot roll
        // back safely. Unreachable on real targets (every
        // GDN layer populates the capture when capture_ssm_seq is set);
        // pinned by tests/test_mtp_equivalence.sh.
        _ = mlx.mlx_array_free(re_new_hidden);
        re_new_hidden = .{ .ctx = null };
        return error.MtpRollbackUnavailable;
    }

    const tokens = try allocator.alloc(u32, 1 + accepted);
    errdefer allocator.free(tokens);
    tokens[0] = t1;
    for (drafts[0..accepted], 0..) |d, idx| tokens[1 + idx] = d;

    try self.generated_ids.append(allocator, t1);
    for (drafts[0..accepted]) |d| try self.generated_ids.append(allocator, d);

    if (self.has_last_hidden) _ = mlx.mlx_array_free(self.last_hidden);
    self.last_hidden = re_new_hidden;
    self.has_last_hidden = true;
    re_new_hidden = .{ .ctx = null };

    mtpRoundAcceptObserve(self, chain.lookup, m, accepted);
    self.consecutive_pad = spec_commit_core.advanceConsecutivePad(self.consecutive_pad, drafts[0..accepted]);
    self.next_token_id = next_pending;
    self.advanceStep(1 + accepted);

    if (!chain.lookup) {
        mtp_policy.mtpPlannerObserve(self, if (stop_prefix.stop != null) accepted else observed_limit, accepted);
        if (!group_planner.enabled() or self.mtp_planner_width == null) {
            if (mtpAdaptiveEnabled()) mtp_policy.updateMtpEvRound(self, m, accepted) else mtp_policy.updateMtpDepth(self, m, accepted);
        }
    }
    if (tracing) {
        self.mtp_trace.add(.commit, ph.read());
        ph.reset();
    }
    // Release dead tensors from the completed round before pre-drafting the next round.
    verify_argmax.deinit();
    if (accept_p_vec.ctx != null) {
        _ = mlx.mlx_array_free(accept_p_vec);
        accept_p_vec = .{ .ctx = null };
    }
    if (accept_q_vec.ctx != null) {
        _ = mlx.mlx_array_free(accept_q_vec);
        accept_q_vec = .{ .ctx = null };
    }
    if (corr_batch.ctx != null) {
        _ = mlx.mlx_array_free(corr_batch);
        corr_batch = .{ .ctx = null };
    }
    st.releaseFinishedArrays();
    try mtpMaybePreDraft(self, allocator);
    if (tracing) {
        self.mtp_trace.add(.predraft, ph.read());
        self.mtp_gap_watch = io_util.Stopwatch.init(self.timer.io);
    }
    mtp_policy.mtpTraceRoundEnd(self, m, accepted, m_lo);
    if (times_round) {
        mtp_policy.mtpRoundEndObserve(self, m, accepted + 1, m_max > m_lo, m_lo, plan.width_trial, @as(f32, @floatFromInt(round_watch.read())) / @as(f32, std.time.ns_per_ms));
        self.mtp_ev_round_ms = mtpEmaMs(self.mtp_ev_round_ms, round_watch.read());
    } else {
        if (chain.lookup) mtpLookupObserve(self, m, accepted + 1);
        mtp_policy.mtpRoundUntimed(self);
    }
    self.trunk_stands_at = self.ctx.moe_seq_offset.*;
    self.thoughtPointTake();
    return DrafterStepResult{
        .tokens = tokens,
        .accepted_tokens = accepted,
    };
}

/// Full Leviathan acceptance ratio; q clamped so a sampled draft (q > 0
/// by construction) can never divide by an underflowed zero.
pub fn specAcceptProb(p: f32, q_draft: f32) f32 {
    return spec_commit.acceptProb(p, q_draft);
}

pub const LookupLines = spec_commit.LookupLines;

/// What one draft step reads. Both rerank paths skip the head's own vocab
/// projection (the token comes off the coarse readout's exactly re-scored
/// top-32); `full_logits` pays the whole lm_head because something
/// downstream needs a density over the vocabulary. A SAMPLED proposal does
/// not: q over the shortlist is the proposal's true density, zero off it,
/// and the verify's residual covers the rest.
pub const DraftStepPath = enum { rerank_greedy, rerank_sampled, full_logits };

/// Batched accept/correction graph for one stochastic round. Replaces
/// the per-position construction — m single-element gathers + concat
/// for accept_p (again for accept_q under sharp drafts) and 1+m
/// SEPARATE full-vocab log+categorical correction samplers — with
/// single batched kernels: one [m,1] take_along_axis per accept vector
/// and ONE [1+m, V] log+categorical covering every possible reject
/// position plus the full-accept bonus. Identical math and identical
/// output distributions; only the dispatch count (and the PRNG key
/// split pattern — one batched categorical draw instead of 1+m
/// sequential ones) changes.
pub const MtpBatchedGraph = struct {
    /// [1+m] int32 pre-sampled corrections (index a = residual sample
    /// for a reject at position a; index m = full-accept bonus).
    corr_samples: mlx.mlx_array,
    /// [m] f32 filtered target probability of each draft.
    accept_p: mlx.mlx_array,
    /// [m] f32 proposal density at each draft (sharp drafts only;
    /// null-ctx under greedy proposals).
    accept_q: mlx.mlx_array,

    pub fn deinit(self: *MtpBatchedGraph) void {
        _ = mlx.mlx_array_free(self.corr_samples);
        _ = mlx.mlx_array_free(self.accept_p);
        if (self.accept_q.ctx != null) _ = mlx.mlx_array_free(self.accept_q);
    }
};

/// A speculative round between its draft chain and its verdict. `mtpRoundBegin`
/// builds it, `mtpRoundVerify` (solo) or the scheduler's group verify fills the
/// three verify outputs, `mtpRoundFinish` consumes them.
pub const MtpRoundState = struct {
    chain: MtpPreDraft,
    tracing: bool,
    ph: io_util.Stopwatch,
    round_watch: io_util.Stopwatch,
    kv_step_snap: usize,
    kv_snap: ?trunk.KVCacheSnapshot,
    moe_seq_offset_snap: usize,
    /// `[1, 1+m]` int32.
    verify_input: mlx.mlx_array,
    /// Positions the verify forward ran; `1 + m` solo, the group's widest row batched.
    verify_len: u32,
    /// True when a width-0 plain slot rides the grouped verify forward (no MTP head or spec stats).
    plain_rider: bool = false,
    /// `c_n`: the positions this row committed, stamped by the finish.
    retained: u32 = 0,
    verify_rollback: ?Trunk.VerifyRollback = null,
    verify_ctx: ?*ForwardCtx = null,
    verify_argmax: CommittedArgmax = .{},
    verify_logits: mlx.mlx_array = .{ .ctx = null },
    new_hidden: mlx.mlx_array = .{ .ctx = null },
    verify_hidden_all: mlx.mlx_array = .{ .ctx = null },
    /// The group's joined `[1, Σ(1+m_i), V]` verify block, held by the FIRST
    /// row's state; the accept side filters it once for every sampled row.
    group_logits: mlx.mlx_array = .{ .ctx = null },
    /// Phase-4 terms the group prepared for this row (sampled rows only):
    /// the accept graph's own outputs, or only `corr` when the row draws by position.
    /// `corr` null-ctx = this row builds its own in the finish.
    accept_p: mlx.mlx_array = .{ .ctx = null },
    accept_q: mlx.mlx_array = .{ .ctx = null },
    corr: mlx.mlx_array = .{ .ctx = null },

    /// Frees all GPU array handles owned by this completed round (idempotent) while keeping host
    /// allocations, scalar metadata, and rollback anchors intact for `deinit`.
    pub fn releaseFinishedArrays(self: *MtpRoundState) void {
        self.chain.releaseArrays();
        if (self.verify_input.ctx != null) {
            _ = mlx.mlx_array_free(self.verify_input);
            self.verify_input = .{ .ctx = null };
        }
        self.verify_argmax.deinit();
        if (self.verify_logits.ctx != null) {
            _ = mlx.mlx_array_free(self.verify_logits);
            self.verify_logits = .{ .ctx = null };
        }
        if (self.group_logits.ctx != null) {
            _ = mlx.mlx_array_free(self.group_logits);
            self.group_logits = .{ .ctx = null };
        }
        self.releasePreparedAccept();
        if (self.new_hidden.ctx != null) {
            _ = mlx.mlx_array_free(self.new_hidden);
            self.new_hidden = .{ .ctx = null };
        }
        if (self.verify_hidden_all.ctx != null) {
            _ = mlx.mlx_array_free(self.verify_hidden_all);
            self.verify_hidden_all = .{ .ctx = null };
        }
    }

    pub fn deinit(self: *MtpRoundState, allocator: std.mem.Allocator) void {
        self.releaseFinishedArrays();
        self.chain.deinit(allocator);
        if (self.kv_snap) |*snap| snap.deinit();
        if (self.verify_ctx) |ctx| {
            if (ctx.ssm_entries) |entries| for (entries) |*entry| trunk.ssmFreeSpecCapture(entry);
        }
        if (self.verify_rollback) |*saved| {
            saved.restore();
            saved.deinit();
        }
    }

    /// Drop the group-prepared Phase-4 terms, so the row's finish builds its own.
    pub fn releasePreparedAccept(self: *MtpRoundState) void {
        inline for (.{ &self.accept_p, &self.accept_q, &self.corr }) |slot| {
            if (slot.ctx != null) {
                _ = mlx.mlx_array_free(slot.*);
                slot.* = .{ .ctx = null };
            }
        }
    }
};

pub const MtpRowVerdict = struct { accepted: u32, next_pending: u32 };

pub const MTP_GROUP_ROWS_MAX = trunk.MAX_BATCH_ROWS;

pub const MtpRoundOpen = struct {
    chain: MtpPreDraft,
    tracing: bool,
    ph: io_util.Stopwatch,
    round_watch: io_util.Stopwatch,
};

pub const MtpRoundBegin = union(enum) { done: ?DrafterStepResult, verify: MtpRoundState, open: MtpRoundOpen };

test "a planner-owned slot rejoins the planner after a forced commit, any other takes the serial ramp" {
    try testing.expectEqual(MtpSerialExit.none, mtpSerialExitAfterForced(true));
    try testing.expectEqual(MtpSerialExit.drain, mtpSerialExitAfterForced(false));
}

test "specAcceptProb: full Leviathan ratio, q-clamped" {
    // p <= q: accept with p/q.
    try testing.expect(@abs(specAcceptProb(0.2, 0.4) - 0.5) < 1e-6);
    // p > q: always accept.
    try testing.expectEqual(@as(f32, 1.0), specAcceptProb(0.4, 0.2));
    try testing.expectEqual(@as(f32, 1.0), specAcceptProb(0.4, 0.4));
    // Degenerate q underflow never divides by zero.
    try testing.expectEqual(@as(f32, 1.0), specAcceptProb(0.5, 0.0));
}

test "spec sampling exactness: draft-from-q + ratio-accept + residual reproduces target p (toy vocab)" {
    // Host-level simulation of the exact per-position algorithm the MTP
    // stochastic round runs: draft ~ q, accept with min(1, p/q), on reject
    // sample from normalize(max(p - q, 0)). The output distribution must
    // equal p (Leviathan/Chen) — this is the invariant the one-hot rule
    // broke for sampled proposals.
    const p = [_]f64{ 0.1, 0.2, 0.3, 0.4 };
    const q = [_]f64{ 0.4, 0.3, 0.2, 0.1 };
    var residual: [4]f64 = undefined;
    var res_sum: f64 = 0;
    for (0..4) |i| {
        residual[i] = @max(p[i] - q[i], 0);
        res_sum += residual[i];
    }
    for (&residual) |*r| r.* /= res_sum;

    var prng = std.Random.DefaultPrng.init(0x5A3E);
    const rnd = prng.random();
    var counts = [_]u64{ 0, 0, 0, 0 };
    const N: usize = 400_000;
    for (0..N) |_| {
        // draft ~ q
        var u = rnd.float(f64);
        var draft: usize = 0;
        var acc: f64 = 0;
        for (q, 0..) |qi, i| {
            acc += qi;
            if (u < acc) {
                draft = i;
                break;
            }
        }
        const a = specAcceptProb(@floatCast(p[draft]), @floatCast(q[draft]));
        if (rnd.float(f32) < a) {
            counts[draft] += 1;
        } else {
            u = rnd.float(f64);
            acc = 0;
            var res_tok: usize = 3;
            for (residual, 0..) |ri, i| {
                acc += ri;
                if (u < acc) {
                    res_tok = i;
                    break;
                }
            }
            counts[res_tok] += 1;
        }
    }
    for (0..4) |i| {
        const freq = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(N));
        try testing.expect(@abs(freq - p[i]) < 0.01);
    }
}

test "spec sampling exactness: a SHORTLIST proposal (q zero off the top-k) still reproduces target p" {
    // Bar: with q supported on a subset, the marginal is still p, and the
    // off-shortlist tokens arrive only through the residual.
    const p = [_]f64{ 0.30, 0.25, 0.20, 0.15, 0.10 };
    const q = [_]f64{ 0.50, 0.30, 0.20, 0.00, 0.00 }; // shortlist = {0, 1, 2}
    const off_shortlist = [_]usize{ 3, 4 };

    var residual: [5]f64 = undefined;
    var res_sum: f64 = 0;
    for (0..5) |i| {
        residual[i] = @max(p[i] - q[i], 0);
        res_sum += residual[i];
    }
    for (&residual) |*r| r.* /= res_sum;

    var prng = std.Random.DefaultPrng.init(0x51157);
    const rnd = prng.random();
    var counts = [_]u64{ 0, 0, 0, 0, 0 };
    const N: usize = 400_000;
    for (0..N) |_| {
        var u = rnd.float(f64);
        var draft: usize = 0;
        var acc: f64 = 0;
        for (q, 0..) |qi, i| {
            acc += qi;
            if (u < acc) {
                draft = i;
                break;
            }
        }
        // A draft is never drawn off the shortlist, so q[draft] > 0 always.
        try testing.expect(q[draft] > 0);
        if (rnd.float(f32) < specAcceptProb(@floatCast(p[draft]), @floatCast(q[draft]))) {
            counts[draft] += 1;
        } else {
            u = rnd.float(f64);
            acc = 0;
            var res_tok: usize = 4;
            for (residual, 0..) |ri, i| {
                acc += ri;
                if (u < acc) {
                    res_tok = i;
                    break;
                }
            }
            counts[res_tok] += 1;
        }
    }
    for (0..5) |i| {
        const freq = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(N));
        try testing.expect(@abs(freq - p[i]) < 0.01);
    }
    // The residual is the ONLY route to a token the shortlist missed.
    for (off_shortlist) |i| try testing.expect(counts[i] > 0);
}

test "batched corrections read only 1+m rows of a group-padded verify block" {
    const s = mlx.gpuStream();
    // The block above plus one pad row, m=2.
    const p_data = [_]f32{ 0.5, 0.5, 0, 0, 0, 0.25, 0.75, 0, 0, 0, 0, 1.0, 1.0, 0, 0, 0 };
    const p_shape = [_]c_int{ 1, 4, 4 };
    const probs_all = mlx.mlx_array_new_data(&p_data, &p_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(probs_all);
    const id_shape = [_]c_int{1};
    const d0_data: i32 = 0;
    const d1_data: i32 = 2;
    const d0 = mlx.mlx_array_new_data(&d0_data, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(d0);
    const d1 = mlx.mlx_array_new_data(&d1_data, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(d1);
    const drafts = [_]mlx.mlx_array{ d0, d1 };

    var g = try mtpBatchedAcceptGraph(probs_all, &drafts, null, 2, .{ .draw_root = 1 }, s);
    defer g.deinit();
    try mlx.check(mlx.mlx_array_eval(g.corr_samples));
    const corr = mlx.mlx_array_data_int32(g.corr_samples) orelse return error.InvalidDtype;
    try testing.expectEqual(@as(i32, 1), corr[0]);
    try testing.expectEqual(@as(i32, 1), corr[1]);
    try testing.expectEqual(@as(i32, 3), corr[2]);
}

test "mtpCommittedLen: speculative tails (pre-draft, stash) bound the committable history" {
    try testing.expectEqual(@as(usize, 42), Generator.mtpCommittedLen(42, null, null));
    // Pending stash: the cache past off0 is the producing round's stale draft tail.
    try testing.expectEqual(@as(usize, 40), Generator.mtpCommittedLen(46, null, 40));
    // Built pre-draft: next-round draft entries sit past ITS off0.
    try testing.expectEqual(@as(usize, 43), Generator.mtpCommittedLen(47, 43, null));
    // Both live: the min wins.
    try testing.expectEqual(@as(usize, 40), Generator.mtpCommittedLen(47, 43, 40));
}

test "mtpRoundOff0: a pending history stash overrides the stale cache length" {
    // No stash: the head cache is fully committed — its step IS the origin.
    try testing.expectEqual(@as(usize, 42), spec_types.mtpRoundOff0(null, 42));
    // Pending stash: the cache still carries the previous round's draft tail
    // (step is stale/uncommitted), so the origin is where the stash's entries
    // will END once the consume-time truncate + merged forward run. A round
    // that read mc.step here would draft at the WRONG RoPE offsets.
    const st = MtpHistStash{
        .ids = .{ .ctx = null },
        .hidden = .{ .ctx = null },
        .n = 3, // t1 + 2 accepted drafts
        .off0 = 40,
    };
    // cache_step (46 = 40 committed + 6 stale draft entries) must be ignored.
    try testing.expectEqual(@as(usize, 43), spec_types.mtpRoundOff0(st, 46));
}

test "mtpSerialCaptureReady: the capture step's entry invariant is a RUNTIME check, not an assert" {
    const none: mlx.mlx_array = .{ .ctx = null };
    try testing.expect(mtpSerialCaptureReady(null));
    try testing.expect(!mtpSerialCaptureReady(.{ .logits = none }));
    try testing.expect(!mtpSerialCaptureReady(.{ .logits = none, .token = none }));
}

test "group acceptance: every row's verdict comes from its OWN am, at any accept position" {
    const accept = mtpGreedyVerdict;
    {
        const am = [_]i32{ 11, 22, 33 };
        const drafts = [_]u32{ 11, 22 };
        const v = accept(&am, &drafts, 0, 400);
        try testing.expectEqual(@as(u32, 2), v.accepted);
        try testing.expectEqual(@as(u32, 33), v.next_pending);
    }
    {
        const am = [_]i32{ 11, 99, 33 };
        const drafts = [_]u32{ 11, 22 };
        const v = accept(&am, &drafts, 0, 400);
        try testing.expectEqual(@as(u32, 1), v.accepted);
        try testing.expectEqual(@as(u32, 99), v.next_pending);
    }
    {
        const am = [_]i32{ 7, 22, 33 };
        const drafts = [_]u32{ 11, 22 };
        const v = accept(&am, &drafts, 0, 400);
        try testing.expectEqual(@as(u32, 0), v.accepted);
        try testing.expectEqual(@as(u32, 7), v.next_pending);
    }
    {
        const am = [_]i32{ 11, 22, 33, 44, 55 };
        const drafts = [_]u32{ 11, 22 };
        const v = accept(&am, &drafts, 0, 400);
        try testing.expectEqual(@as(u32, 2), v.accepted);
        try testing.expectEqual(@as(u32, 33), v.next_pending);
    }
    {
        const am = [_]i32{ 11, 22, 33, 44 };
        const drafts = [_]u32{ 11, 22, 33 };
        const full = accept(&am, &drafts, 0, 400);
        try testing.expectEqual(@as(u32, 3), full.accepted);
        try testing.expectEqual(@as(u32, 44), full.next_pending);
        const clipped = accept(&am, &drafts, 397, 400);
        try testing.expectEqual(@as(u32, 2), clipped.accepted);
        try testing.expectEqual(@as(u32, 33), clipped.next_pending);
        const none = accept(&am, &drafts, 399, 400);
        try testing.expectEqual(@as(u32, 0), none.accepted);
        try testing.expectEqual(@as(u32, 11), none.next_pending);
    }
    {
        const am = [_]i32{42};
        const v = accept(&am, &.{}, 0, 400);
        try testing.expectEqual(@as(u32, 0), v.accepted);
        try testing.expectEqual(@as(u32, 42), v.next_pending);
    }
}

test "batched MTP draft rows stop at their own depth" {
    var chains: [3]MtpPreDraft = undefined;
    for (&chains) |*c| {
        c.lookup = false;
        c.n_drafted = 0;
    }
    chains[0].m = 4;
    chains[1].m = 1;
    chains[2].m = 3;
    var indices: [3]usize = undefined;
    const expected = [_][]const usize{ &.{ 0, 1, 2 }, &.{ 0, 2 }, &.{ 0, 2 }, &.{0}, &.{}, &.{} };
    for (expected, 0..) |want, step| {
        const n = mtpDraftActiveRows(&chains, @intCast(step), &indices);
        try testing.expectEqualSlices(usize, want, indices[0..n]);
        for (indices[0..n]) |row| try testing.expect(step < chains[row].draft_arrs.len);
    }
}

test "batched MTP draft rows stop without touching inactive generators" {
    var gens: [2]Generator = undefined;
    var ptrs = [_]*Generator{ &gens[0], &gens[1] };
    var chains: [2]MtpPreDraft = undefined;
    chains[0].lookup = false;
    chains[0].m = 4;
    chains[0].n_drafted = 4;
    chains[1].lookup = false;
    chains[1].m = 1;
    chains[1].n_drafted = 1;
    try mtpChainBuildBatched(&ptrs, &chains, 4, 9);
    try testing.expectEqual(@as(u32, 4), chains[0].n_drafted);
    try testing.expectEqual(@as(u32, 1), chains[1].n_drafted);
}

test "MTP commit stops before an accepted EOS and keeps EOS pending" {
    const drafts = [_]u32{ 11, 2, 12, 3 };
    const eos = [_]u32{ 2, 3 };
    const stop = mtpStopPrefix(&drafts, 4, &eos, 0);
    try testing.expectEqual(@as(u32, 1), stop.accepted);
    try testing.expectEqual(@as(?u32, 2), stop.stop);
    try testing.expectEqual(@as(u32, 1), mtpStopPrefix(&drafts, 2, &eos, 0).accepted);
    const rejected_eos = mtpStopPrefix(&drafts, 1, &eos, 0);
    try testing.expectEqual(@as(u32, 1), rejected_eos.accepted);
    try testing.expect(rejected_eos.stop == null);
    try testing.expectEqual(@as(u32, 0), mtpStopPrefix(&drafts, 0, &eos, 0).accepted);
    try testing.expectEqual(@as(u32, 4), mtpStopPrefix(&drafts, 4, &.{}, 0).accepted);
}

test "mtpRoundFinish cuts accepted EOS drafts even when mtp_planner_owned and end_point_armed are false" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "qwen4_exp" };
    xfm.arch = @import("arch/meta.zig").ofModelType("qwen4_exp").?;
    xfm.arch_state = .{};
    xfm.s = cpu;
    xfm.spec = .{};
    xfm.cooler_budget = .{};

    var kv = try trunk.KVCache.init(a, 0);
    defer kv.deinit();
    kv.step = 9;
    var off: usize = 9;

    const spec_ssm_data = [_]f32{ 10, 20, 30 };
    var ssm_entries = [_]trunk.SSMCacheEntry{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = true,
        .spec_state_seq = mlx.mlx_array_new_data(&spec_ssm_data, &[_]c_int{ 3, 1, 1, 1, 1 }, 5, .float32),
    }};
    defer {
        trunk.ssmFreeSpecCapture(&ssm_entries[0]);
        if (ssm_entries[0].ssm_state.ctx != null) _ = mlx.mlx_array_free(ssm_entries[0].ssm_state);
    }

    const eos = [_]u32{2};
    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.ctx = .{
        .cache = &kv,
        .moe_seq_offset = &off,
        .ssm_entries = &ssm_entries,
        .vision_embeddings = null,
        .capture_hidden = null,
        .arch_ctx = .{},
    };
    gen.sampling = .{ .temperature = 0 };
    gen.eos_token_ids = &eos;
    gen.prompt_ids_owned = &.{};
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(a);
    gen.completion_tokens = 0;
    gen.max_tokens = 20;
    gen.step = 0;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.finish_reason = "length";
    gen.stop_token = null;
    gen.mtp = null;
    gen.mtp_planner_owned = false;
    gen.end_point_armed = false;
    gen.thought_point = null;
    gen.mtp_attempted = 0;
    gen.mtp_drafted_tokens = 0;
    gen.mtp_accepted_tokens = 0;
    gen.mtp_lookup = .{ .ema = 0 };
    gen.mtp_hist_stash = null;
    defer if (gen.mtp_hist_stash) |*hs| hs.deinit();
    gen.mtp_pre_draft = null;
    defer if (gen.mtp_pre_draft) |*pd| pd.deinit(a);
    gen.mtp_planner_width = null;
    gen.mtp_depth = 3;
    gen.mtp_depth_current = 3;
    gen.mtp_depth_free = 3;
    gen.mtp_window = .{};
    gen.mtp_ext = .{};
    gen.mtp_ev_rounds = 0;
    gen.mtp_ev_round_ms = 0;
    gen.mtp_ev_accept = @splat(0);
    gen.mtp_ev_m_lo_prev = 1;
    gen.mtp_ev_sync_ms = 0;
    gen.mtp_regime = .{};
    gen.mtp_width_trial = .{};
    gen.mtp_round_log = .{};
    gen.mtp_price = .{};
    gen.mtp_adaptive = .{};
    gen.mtp_serial_left = 0;
    gen.mtp_serial_exit = .none;
    gen.mtp_batch_head = true;
    gen.mtp_planner_pending = false;
    gen.spec_disabled_runtime = false;
    gen.spec_round_prev_width = null;
    gen.spec_round_prev_width2 = null;
    gen.spec_cost_solo = true;
    gen.trunk_stands_at = 0;
    gen.partial_rounds = 0;
    gen.mtp_ext.rounds = 0;

    const h0_data = [_]f32{ 1, 2 };
    gen.last_hidden = mlx.mlx_array_new_data(&h0_data, &[_]c_int{ 1, 1, 2 }, 3, .float32);
    gen.has_last_hidden = true;
    defer if (gen.has_last_hidden) {
        _ = mlx.mlx_array_free(gen.last_hidden);
    };

    const drafts_buf = try a.alloc(u32, 3);
    @memcpy(drafts_buf, &[_]u32{ 11, 2, 12 });
    var draft_arrs: [mtp_mod.MAX_DEPTH]mlx.mlx_array = undefined;
    for ([_]i32{ 11, 2, 12 }, 0..) |tok, idx| {
        draft_arrs[idx] = mlx.mlx_array_new_int(tok);
    }
    const vl_data: [16]f32 = @splat(0);
    const vh_data = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const am_data = [_]i32{ 11, 2, 12, 99 };

    var st: MtpRoundState = .{
        .chain = .{
            .plan = .{ .m_lo = 3, .m_hi = 3, .tau_ln = 0 },
            .off0 = 5,
            .t1 = 10,
            .t1_arr = mlx.mlx_array_new_int(10),
            .drafts = drafts_buf,
            .draft_arrs = draft_arrs,
            .n_drafted = 3,
            .conf_arrs = null,
            .n_conf = 0,
            .q_probs = null,
            .n_qp = 0,
            .h_chain = null,
            .m = 3,
            .lookup = false,
        },
        .tracing = false,
        .ph = io_util.Stopwatch.init(testing.io),
        .round_watch = io_util.Stopwatch.init(testing.io),
        .kv_step_snap = 5,
        .moe_seq_offset_snap = 5,
        .kv_snap = null,
        .verify_input = mlx.mlx_array_new(),
        .verify_len = 4,
        .verify_logits = mlx.mlx_array_new_data(&vl_data, &[_]c_int{ 1, 4, 4 }, 3, .float32),
        .verify_hidden_all = mlx.mlx_array_new_data(&vh_data, &[_]c_int{ 1, 4, 2 }, 3, .float32),
        .new_hidden = mlx.mlx_array_new_data(&h0_data, &[_]c_int{ 1, 1, 2 }, 3, .float32),
        .verify_argmax = .{ .arr = mlx.mlx_array_new_data(&am_data, &[_]c_int{ 1, 4 }, 2, .int32) },
    };
    defer st.deinit(a);

    const res = (try mtpRoundFinish(&gen, a, &st)) orelse return error.TestExpectedTokens;
    defer a.free(res.tokens);

    try testing.expectEqualSlices(u32, &.{ 10, 11 }, res.tokens);
    try testing.expectEqual(@as(u32, 1), res.accepted_tokens);
    try testing.expectEqualSlices(u32, &.{ 10, 11 }, gen.generated_ids.items);
    try testing.expectEqual(@as(u64, 1), gen.mtp_accepted_tokens);
    try testing.expectEqual(@as(u32, 2), gen.completion_tokens);
    try testing.expectEqual(@as(usize, 7), off);
    try testing.expectEqual(@as(usize, 5), kv.step);
    try testing.expectEqual(@as(u32, 1), gen.partial_rounds);
    try testing.expect(ssm_entries[0].ssm_state.ctx != null);
    try testing.expectEqual(@as(u32, 2), gen.next_token_id);
    try testing.expect(gen.mtp_hist_stash != null);
    try testing.expectEqual(@as(usize, 2), gen.mtp_hist_stash.?.n);
    try testing.expect(!mtpPreDraftOpenAllows(gen.completion_tokens, gen.max_tokens, isEosId(gen.next_token_id, gen.eos_token_ids)));

    try testing.expect(try gen.checkStop());
    try testing.expect(gen.done);
    try testing.expectEqualStrings("stop", gen.finish_reason);
    try testing.expectEqual(@as(?u32, 2), gen.stop_token);
}

test "mtpPreDraftOpenAllows: a pre-draft needs a later round to read it" {
    try testing.expect(mtpPreDraftOpenAllows(9, 10, false));
    try testing.expect(!mtpPreDraftOpenAllows(10, 10, false));
    try testing.expect(!mtpPreDraftOpenAllows(11, 10, false));
    try testing.expect(!mtpPreDraftOpenAllows(5, 10, true));
}

test "cold grouped MTP head seeds the solo position and preserves valid origins" {
    try testing.expectEqual(@as(c_int, 1), mtpBatchHeadPosition(-1, 0));
    try testing.expectEqual(@as(c_int, 0), mtpBatchHeadPosition(0, 0));
    try testing.expectEqual(@as(c_int, 8), mtpBatchHeadPosition(8, 0));
    try testing.expectEqual(@as(c_int, 12), mtpBatchHeadPosition(8, 4));
    try testing.expectEqual(@as(c_int, 10), mtpBatchHeadPosition(1, 9));
}

test "mtpLookupAllowed: allows solo qwen4 head even after planner ownership, skips active batched head or disabled lookup" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const bounds_before = depth_bounds.shared().active;
    const planner = group_planner.shared().enabled_override;
    defer {
        depth_bounds.shared().active = bounds_before;
        group_planner.shared().enabled_override = planner;
    }
    depth_bounds.shared().active = .{};
    group_planner.shared().enabled_override = true;
    var g: Generator = undefined;
    g.opts = .{};
    g.mtp = MtpHeadRef.ofName("qwen4", undefined);
    g.mtp_batch_head = false;
    g.mtp_planner_owned = false;
    try testing.expect(mtpLookupAllowed(&g));

    g.mtp = null;
    try testing.expect(!mtpLookupAllowed(&g));
    g.mtp = MtpHeadRef.ofName("qwen4", undefined);

    depth_bounds.shared().active = .{ .min = 3, .max = 3 };
    try testing.expect(mtpLookupAllowed(&g));
    depth_bounds.shared().active = .{};

    g.mtp_batch_head = true;
    try testing.expect(!mtpLookupAllowed(&g));
    g.mtp_batch_head = false;

    // Returning to solo after planner ownership re-enables lookup cleanly.
    g.mtp_planner_owned = true;
    try testing.expect(mtpLookupAllowed(&g));
    group_planner.shared().enabled_override = false;
    try testing.expect(mtpLookupAllowed(&g));

    g.opts.lookup_disabled = true;
    try testing.expect(!mtpLookupAllowed(&g));
}

test "mtpDraftActiveRows skips lookup chains and already-drafted steps while keeping MTP head chains active" {
    const base_chain: MtpPreDraft = .{
        .plan = .{ .m_lo = 3, .m_hi = 3, .tau_ln = 0 },
        .off0 = 0,
        .t1 = 1,
        .t1_arr = .{ .ctx = null },
        .drafts = &.{},
        .draft_arrs = undefined,
        .n_drafted = 0,
        .conf_arrs = null,
        .n_conf = 0,
        .q_probs = null,
        .n_qp = 0,
        .h_chain = null,
        .m = 3,
        .lookup = false,
    };
    var chains: [4]MtpPreDraft = @splat(base_chain);
    // Row 0: lookup chain (5 drafts already filled); Row 1: MTP depth 3; Row 2: lookup (4 drafts); Row 3: MTP depth 2.
    chains[0].lookup = true;
    chains[0].m = 5;
    chains[0].n_drafted = 5;
    chains[2].lookup = true;
    chains[2].m = 4;
    chains[2].n_drafted = 4;
    chains[3].m = 2;

    var idx: [4]usize = undefined;
    try testing.expectEqual(@as(usize, 2), mtpDraftActiveRows(&chains, 0, &idx));
    try testing.expectEqualSlices(usize, &.{ 1, 3 }, idx[0..2]);
    try testing.expectEqual(@as(usize, 2), mtpDraftActiveRows(&chains, 1, &idx));
    try testing.expectEqualSlices(usize, &.{ 1, 3 }, idx[0..2]);
    try testing.expectEqual(@as(usize, 1), mtpDraftActiveRows(&chains, 2, &idx));
    try testing.expectEqualSlices(usize, &.{1}, idx[0..1]);
    try testing.expectEqual(@as(usize, 0), mtpDraftActiveRows(&chains, 3, &idx));
}

test "mtpPlainRiderFinish commits one token, refreshes hidden without touching MTP stats, and releases handles cleanly" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "qwen4_exp" };
    xfm.arch = @import("arch/meta.zig").ofModelType("qwen4_exp").?;
    xfm.arch_state = .{};
    xfm.s = cpu;
    xfm.spec = .{};
    xfm.cooler_budget = .{};

    var kv: trunk.KVCache = undefined;
    kv.step = 5;
    var off: usize = 6;
    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.ctx = .{
        .cache = &kv,
        .moe_seq_offset = &off,
        .ssm_entries = null,
        .vision_embeddings = null,
        .capture_hidden = null,
        .arch_ctx = .{},
    };
    gen.sampling = .{ .temperature = 0 };
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    gen.next_token_id = 42;
    gen.step = 0;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.completion_tokens = 0;
    gen.max_tokens = 32;
    gen.eos_token_ids = &.{2};
    gen.mtp = MtpHeadRef.ofName("qwen4", &xfm);
    gen.mtp_hist_stash = null;
    gen.mtp_attempted = 7;
    gen.mtp_drafted_tokens = 21;
    gen.mtp_accepted_tokens = 15;
    gen.mtp_planner_owned = true;
    gen.mtp_planner_plain_ticks = 3;
    gen.mtp_planner_spec_rounds = 4;
    gen.mtp_hidden_stale = true;
    gen.has_last_hidden = false;
    gen.last_hidden = .{ .ctx = null };
    gen.thought_point = null;
    gen.trunk_stands_at = 5;
    gen.end_point_armed = false;
    defer if (gen.has_last_hidden) {
        _ = mlx.mlx_array_free(gen.last_hidden);
    };

    var st = try mtpPlainRiderInit(&gen);
    defer st.deinit(testing.allocator);
    try testing.expect(st.plain_rider);
    try testing.expectEqual(@as(u32, 1), st.verify_len);
    try testing.expectEqual(@as(u32, 0), st.chain.m);

    // Logits [1, 1, 4] preferring token 3.
    const logits_data = [_]f32{ 0.1, 0.2, 0.3, 9.5 };
    const logits_shape = [_]c_int{ 1, 1, 4 };
    st.verify_logits = mlx.mlx_array_new_data(&logits_data, &logits_shape, 3, .float32);
    const hidden_data = [_]f32{ 1.0, 2.0 };
    const hidden_shape = [_]c_int{ 1, 1, 2 };
    st.new_hidden = mlx.mlx_array_new_data(&hidden_data, &hidden_shape, 3, .float32);
    st.verify_hidden_all = mlx.mlx_array_new_data(&hidden_data, &hidden_shape, 3, .float32);

    const res = (try mtpPlainRiderFinish(&gen, testing.allocator, &st)) orelse return error.TestUnexpectedNull;
    defer testing.allocator.free(res.tokens);
    try testing.expectEqualSlices(u32, &.{42}, res.tokens);
    try testing.expectEqual(@as(u32, 0), res.accepted_tokens);
    try testing.expectEqual(@as(u32, 3), gen.next_token_id);
    try testing.expectEqual(@as(u32, 1), gen.completion_tokens);
    try testing.expectEqual(@as(u32, 1), st.retained);
    try testing.expect(gen.has_last_hidden);
    try testing.expect(!gen.mtp_hidden_stale);
    // Plain rider increments plain ticks only — MTP spec counters and stash are untouched.
    try testing.expectEqual(@as(u32, 4), gen.mtp_planner_plain_ticks);
    try testing.expectEqual(@as(u32, 4), gen.mtp_planner_spec_rounds);
    try testing.expectEqual(@as(u64, 7), gen.mtp_attempted);
    try testing.expectEqual(@as(u64, 21), gen.mtp_drafted_tokens);
    try testing.expectEqual(@as(u64, 15), gen.mtp_accepted_tokens);
    try testing.expect(gen.mtp_hist_stash == null);

    // Position-drawn plain riders advance `sampling.draw` exactly once across greedy and prepared/fallback stochastic paths.
    gen.sampling = .{ .temperature = 0, .draw_root = 1234, .draw = 10 };
    var st_g = try mtpPlainRiderInit(&gen);
    defer st_g.deinit(testing.allocator);
    st_g.verify_logits = mlx.mlx_array_new_data(&logits_data, &logits_shape, 3, .float32);
    st_g.new_hidden = mlx.mlx_array_new_data(&hidden_data, &hidden_shape, 3, .float32);
    st_g.verify_hidden_all = mlx.mlx_array_new_data(&hidden_data, &hidden_shape, 3, .float32);
    const res_g = (try mtpPlainRiderFinish(&gen, testing.allocator, &st_g)) orelse return error.TestUnexpectedNull;
    defer testing.allocator.free(res_g.tokens);
    try testing.expectEqual(@as(u64, 11), gen.sampling.draw);

    gen.sampling = .{ .temperature = 0.8, .draw_root = 1234, .draw = 20 };
    var st_prep = try mtpPlainRiderInit(&gen);
    defer st_prep.deinit(testing.allocator);
    st_prep.verify_logits = mlx.mlx_array_new_data(&logits_data, &logits_shape, 3, .float32);
    const corr_tok: i32 = 1;
    st_prep.corr = mlx.mlx_array_new_data(&corr_tok, &[_]c_int{1}, 1, .int32);
    const res_prep = (try mtpPlainRiderFinish(&gen, testing.allocator, &st_prep)) orelse return error.TestUnexpectedNull;
    defer testing.allocator.free(res_prep.tokens);
    try testing.expectEqual(@as(u32, 1), gen.next_token_id);
    try testing.expectEqual(@as(u64, 21), gen.sampling.draw);

    // Fallback stochastic path (`st.corr.ctx == null`): `sampleLazy` already advances `draw`, must not double-increment.
    gen.sampling = .{ .temperature = 0.8, .seed = 7, .draw_root = 1234, .draw = 30 };
    var st_fb = try mtpPlainRiderInit(&gen);
    defer st_fb.deinit(testing.allocator);
    st_fb.verify_logits = mlx.mlx_array_new_data(&logits_data, &logits_shape, 3, .float32);
    const res_fb = (try mtpPlainRiderFinish(&gen, testing.allocator, &st_fb)) orelse return error.TestUnexpectedNull;
    defer testing.allocator.free(res_fb.tokens);
    try testing.expectEqual(@as(u64, 31), gen.sampling.draw);
}

test "mtpLookupCostsFor: a lookup is the MTP round at its draft count minus the head steps, until the lookup row is measured" {
    const costs = spec_types.MTP_EV_DEFAULT_COSTS;
    const prior = mtp_policy.MtpCostSource.init(costs, 1000, null);
    const c = mtpLookupCostsFor(prior, 3);
    try testing.expectApproxEqAbs(mtp_policy.mtpEvRoundCostAt(costs, 3, false, 1000), c.mtp, 1e-6);
    for (c.lookup, 0..) |x, ki| {
        const k: u32 = @intCast(ki);
        const want = mtp_policy.mtpEvRoundCostAt(costs, k, false, 1000) - @as(f32, @floatFromInt(k)) * costs.draft;
        try testing.expectApproxEqAbs(want, x, 1e-6);
    }

    var t = round_cost.Table{};
    for (0..round_cost.MIN_SAMPLES + 1) |_| _ = t.observe(2, 1000, 30.0, 2.5, true, false);
    _ = t.observeLookup(5, 1000, 500.0, 6.0, true);
    for (0..round_cost.MIN_SAMPLES) |_| _ = t.observeLookup(5, 1000, 40.0, 6.0, true);
    const live = mtp_policy.MtpCostSource.init(costs, 1000, &t);
    try testing.expect(live.fromTable());
    const m = mtpLookupCostsFor(live, 2);
    try testing.expectApproxEqAbs(30.0 * live.scale, m.mtp, 1e-4);
    try testing.expectApproxEqAbs(40.0 * live.scale, m.lookup[5], 1e-4);
    // An unmeasured draft count keeps the table-scaled MTP round minus its head steps.
    try testing.expectApproxEqAbs(live.roundCost(4, false) - 4 * costs.draft, m.lookup[4], 1e-4);
}

test "mtpRoundAcceptObserve: a lookup round feeds only the lookup counters, an MTP round only the head's" {
    var g: Generator = undefined;
    g.mtp_accepted_tokens = 0;
    g.mtp_lookup = .{};

    mtpRoundAcceptObserve(&g, true, 8, 8);
    try testing.expectEqual(@as(u64, 0), g.mtp_accepted_tokens);
    try testing.expectEqual(@as(u64, 8), g.mtp_lookup.accepted);
    try testing.expect(g.mtp_lookup.streak);
    try testing.expectApproxEqAbs(mtp_lookup.emaStep(@floatFromInt(mtp_lookup.MAX_DRAFT), 8), g.mtp_lookup.ema, 1e-6);
    try testing.expectEqual(@as(f32, 0), g.mtp_lookup.round_ema);

    mtpRoundAcceptObserve(&g, true, 8, 3);
    try testing.expect(!g.mtp_lookup.streak);

    const lookup_before = g.mtp_lookup.ema;
    mtpRoundAcceptObserve(&g, false, 4, 2);
    try testing.expectEqual(@as(u64, 2), g.mtp_accepted_tokens);
    try testing.expectEqual(@as(u64, 11), g.mtp_lookup.accepted);
    try testing.expectApproxEqAbs(mtp_lookup.emaStep(0, 2), g.mtp_lookup.round_ema, 1e-6);
    try testing.expectApproxEqAbs(mtp_lookup.emaStep(0, 4), g.mtp_lookup.round_drafted_ema, 1e-6);
    try testing.expectApproxEqAbs(mtp_lookup.driftStep(lookup_before), g.mtp_lookup.ema, 1e-6);
}

test "the lookup gate prices the MTP chain at the width its rounds draft, not the plan's base width" {
    // A two-chunk plan (m_lo 1, extending to 3) whose rounds accept ~2.7: priced at its base width, the
    // MTP side reads 3.7 tokens for a one-draft round and a copy's seven-draft lookup loses.
    const two_chunk = spec_types.MtpRoundPlan{ .m_lo = 1, .m_hi = 3, .tau_ln = 0 };
    try testing.expectEqual(@as(u32, 1), mtpLookupPriceWidth(two_chunk, 0));
    try testing.expectEqual(@as(u32, 3), mtpLookupPriceWidth(two_chunk, 2.9));
    try testing.expectEqual(@as(u32, 3), mtpLookupPriceWidth(two_chunk, 6));
    try testing.expectEqual(@as(u32, 3), mtpLookupPriceWidth(.{ .m_lo = 3, .m_hi = 3, .tau_ln = 0 }, 1));

    var t = round_cost.Table{};
    for (0..round_cost.MIN_SAMPLES + 1) |_| {
        _ = t.observe(1, 1000, 28.0, 1.9, true, false);
        _ = t.observe(3, 1000, 45.0, 3.0, true, false);
    }
    _ = t.observeLookup(7, 1000, 500.0, 8.0, true);
    for (0..round_cost.MIN_SAMPLES) |_| _ = t.observeLookup(7, 1000, 71.0, 7.5, true);
    const test_costs: spec_types.MtpEvCosts = .{ .draft = 0.04, .per_pos_lo = 0.44, .per_pos_hi = 0.44, .flat_max = 3, .sync = 0.02 };
    const src = mtp_policy.MtpCostSource.init(test_costs, 1000, &t);
    try testing.expect(src.fromTable());
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const copy = mtp_lookup.Match{ .draft = d[0..7], .suffix = mtp_lookup.STRONG_SUFFIX };
    try testing.expectEqual(@as(u32, 0), mtp_lookup.gate(copy, 1000, 6.5, 2.7, false, mtpLookupCostsFor(src, two_chunk.m_lo)));
    const width = mtpLookupPriceWidth(two_chunk, 2.9);
    try testing.expectEqual(@as(u32, 7), mtp_lookup.gate(copy, 1000, 6.5, 2.7, false, mtpLookupCostsFor(src, width)));
}

test "MTP depth bounds: a lookup draft is never wider than an explicit max" {
    var idx = mtp_lookup.Index.init(testing.allocator);
    defer idx.deinit();
    const Lines = struct {
        pub fn hasNewline(_: @This(), id: u32) bool {
            return id == 0;
        }
    };
    var text: [80]u32 = undefined;
    for (&text, 0..) |*t, i| t.* = @intCast(1 + i % 40);
    try idx.extend(&text, Lines{});
    const cap = depth_bounds.lookupCap(mtp_policy.mtpLookupDraftCap(&.{ .model_type = "lookup-cap-test" }), .{ .max = 3 });
    const got = idx.match(1, cap) orelse return error.NoMatch;
    try testing.expectEqual(@as(usize, 3), got.draft.len);
}

test "mtpSelectLookupDraft: lookup_max widens strong copies, prices weak matches at --mtp-max-depth, and enforces floors and group caps" {
    var d: [16]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(100 + i);
    const strong = mtp_lookup.Match{ .draft = d[0..8], .suffix = mtp_lookup.STRONG_SUFFIX, .crosses_line = true };
    const weak = mtp_lookup.Match{ .draft = d[0..8], .suffix = mtp_lookup.MIN_SUFFIX + 4, .crosses_line = true };

    var simd_costs = mtp_lookup.Costs{ .mtp = 1.0 + 2.0 * (0.44 + 0.04), .lookup = undefined };
    for (&simd_costs.lookup, 0..) |*x, k| x.* = 1.0 + @as(f32, @floatFromInt(k)) * 0.44;

    const wide_bounds: depth_bounds.Bounds = .{ .max = 2, .lookup_max = 7 };
    const narrow_bounds: depth_bounds.Bounds = .{ .max = 2 };

    // Strong match drafts up to lookup_max (7); SIMD hardware cap (base_draft_cap = 7) bounds lookup_max = 8 to 7.
    try testing.expectEqual(@as(u32, 7), mtpSelectLookupDraft(strong, 7, wide_bounds, null, 100, 7.0, 1.3, true, simd_costs).?.k);
    try testing.expectEqual(@as(u32, 7), mtpSelectLookupDraft(strong, 7, .{ .max = 2, .lookup_max = 8 }, null, 100, 7.0, 1.3, true, simd_costs).?.k);
    // Weak match stays at --mtp-max-depth (2).
    try testing.expectEqual(@as(u32, 2), mtpSelectLookupDraft(weak, 7, wide_bounds, null, 100, 7.0, 1.3, true, simd_costs).?.k);

    // Pricing parity (false-negative regression): when ema=1.5, gate at k=4 would lose to MTP (2.5/2.76 < 2.2/1.96),
    // but capping weak matches to 2 BEFORE gate prices k=2 (2.5/1.88 > 2.2/1.96), matching --mtp-max-depth 2 alone.
    const narrow_fn = mtpSelectLookupDraft(.{ .draft = d[0..2], .suffix = weak.suffix, .crosses_line = true }, 7, narrow_bounds, null, 100, 1.5, 1.2, false, simd_costs);
    const wide_fn = mtpSelectLookupDraft(weak, 7, wide_bounds, null, 100, 1.5, 1.2, false, simd_costs);
    try testing.expectEqual(@as(u32, 2), narrow_fn.?.k);
    try testing.expectEqual(@as(u32, 2), wide_fn.?.k);

    // Pricing parity (false-positive regression): when k=7 beats MTP (6.0/2.50 > 2.9/1.56) but k=2 loses (3.0/1.65 < 2.9/1.56),
    // capping weak matches BEFORE gate rejects the weak match, matching --mtp-max-depth 2 alone.
    var custom_costs = simd_costs;
    custom_costs.mtp = 1.56;
    custom_costs.lookup[2] = 1.65;
    custom_costs.lookup[7] = 2.50;
    try testing.expect(mtpSelectLookupDraft(.{ .draft = d[0..2], .suffix = weak.suffix, .crosses_line = true }, 7, narrow_bounds, null, 100, 5.0, 1.9, false, custom_costs) == null);
    try testing.expect(mtpSelectLookupDraft(weak, 7, wide_bounds, null, 100, 5.0, 1.9, false, custom_costs) == null);
    try testing.expectEqual(@as(u32, 7), mtpSelectLookupDraft(strong, 7, wide_bounds, null, 100, 5.0, 1.9, false, custom_costs).?.k);

    // Grouped width bounds strong matches without letting weak matches exceed --mtp-max-depth; tight group width caps both.
    try testing.expectEqual(@as(u32, 5), mtpSelectLookupDraft(strong, 7, wide_bounds, 5, 100, 7.0, 1.3, true, simd_costs).?.k);
    try testing.expectEqual(@as(u32, 2), mtpSelectLookupDraft(weak, 7, wide_bounds, 5, 100, 7.0, 1.3, true, simd_costs).?.k);
    try testing.expectEqual(@as(u32, 1), mtpSelectLookupDraft(strong, 7, wide_bounds, 1, 100, 7.0, 1.3, true, simd_costs).?.k);

    // Lowering lookup_max below --mtp-max-depth caps both strong and weak matches.
    try testing.expectEqual(@as(u32, 2), mtpSelectLookupDraft(strong, 7, .{ .max = 6, .lookup_max = 2 }, null, 100, 7.0, 1.3, true, simd_costs).?.k);
    try testing.expectEqual(@as(u32, 2), mtpSelectLookupDraft(weak, 7, .{ .max = 6, .lookup_max = 2 }, null, 100, 7.0, 1.3, true, simd_costs).?.k);

    // Floor interactions: pinned 2 + lookup_max 7 declines k=1 and accepts weak k=2 / strong k=7;
    // in-memory min > lookup_max is declined rather than bypassing min; group budget < min still honors group budget.
    const pinned_wide: depth_bounds.Bounds = .{ .min = 2, .max = 2, .lookup_max = 7 };
    try testing.expect(mtpSelectLookupDraft(weak, 7, pinned_wide, null, 1, 7.0, 1.3, true, simd_costs) == null);
    try testing.expectEqual(@as(u32, 2), mtpSelectLookupDraft(weak, 7, pinned_wide, null, 100, 7.0, 1.3, true, simd_costs).?.k);
    try testing.expectEqual(@as(u32, 7), mtpSelectLookupDraft(strong, 7, pinned_wide, null, 100, 7.0, 1.3, true, simd_costs).?.k);
    try testing.expect(mtpSelectLookupDraft(strong, 7, .{ .min = 4, .lookup_max = 2 }, null, 100, 7.0, 1.3, true, simd_costs) == null);
    try testing.expectEqual(@as(u32, 3), mtpSelectLookupDraft(strong, 7, .{ .min = 4, .max = 6, .lookup_max = 7 }, 3, 100, 7.0, 1.3, true, simd_costs).?.k);

    // Null match or exhausted remaining budget returns null.
    try testing.expect(mtpSelectLookupDraft(null, 7, wide_bounds, null, 100, 7.0, 1.3, true, simd_costs) == null);
    try testing.expect(mtpSelectLookupDraft(strong, 7, wide_bounds, null, 0, 7.0, 1.3, true, simd_costs) == null);
}

test "a round keeps its drafts' proposal probabilities only for sampled drafts not drawn at positions, and the planner's price key says the same" {
    const greedy: sampler.SamplingParams = .{ .temperature = 0 };
    const sharp: sampler.SamplingParams = .{ .temperature = 0.6 };
    try testing.expect(!mtp_policy.mtpKeepsDraftProbs(greedy, false));
    try testing.expect(!mtp_policy.mtpKeepsDraftProbs(greedy, true));
    try testing.expect(mtp_policy.mtpKeepsDraftProbs(sharp, false));
    // A served request draws at positions: its chain holds no probabilities, so its rounds record no proposal bit.
    try testing.expect(!mtp_policy.mtpKeepsDraftProbs(sharp, true));
    const group_cost = @import("mtp_group_cost.zig");
    for ([_]bool{ false, true }) |at| {
        const recorded = group_cost.GroupShape.samplingMode(false, false, mtp_policy.mtpKeepsDraftProbs(sharp, at), true);
        try testing.expectEqual(recorded, mtp_policy.plannerModeFor(false, sharp, at, true));
    }
}

test "mtpDraftStepPath: a sampled proposal keeps the rerank shortlist" {
    // Bar: a sampled proposal reads the rerank shortlist; only the chunk-A
    // confidence gate needs the full lm_head.
    const P = DraftStepPath;
    try testing.expectEqual(P.rerank_sampled, mtpDraftStepPath(true, true, false));
    try testing.expectEqual(P.rerank_greedy, mtpDraftStepPath(true, false, false));
    // The extension gate wants ln p_head over the whole vocabulary.
    try testing.expectEqual(P.full_logits, mtpDraftStepPath(true, true, true));
    try testing.expectEqual(P.full_logits, mtpDraftStepPath(true, false, true));
    // No coarse head: nothing to shortlist.
    try testing.expectEqual(P.full_logits, mtpDraftStepPath(false, true, false));
    try testing.expectEqual(P.full_logits, mtpDraftStepPath(false, false, false));
}

test "batched corrections: point-mass residuals sample deterministically, accept vec gathers draft probs" {
    const s = mlx.gpuStream();
    // V=4, m=2. Row residuals are POINT MASSES so the batched categorical
    // is deterministic end-to-end (no seed dependence):
    //   row0: p=[.5,.5,0,0], draft=0 → residual [0,.5,0,0] → corr 1
    //   row1: p=[0,.25,.75,0], draft=2 → residual [0,.25,0,0] → corr 1
    //   bonus: p=[0,0,0,1] → corr 3
    const p_data = [_]f32{ 0.5, 0.5, 0, 0, 0, 0.25, 0.75, 0, 0, 0, 0, 1.0 };
    const p_shape = [_]c_int{ 1, 3, 4 };
    const probs_all = mlx.mlx_array_new_data(&p_data, &p_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(probs_all);
    const id_shape = [_]c_int{1};
    const d0_data: i32 = 0;
    const d1_data: i32 = 2;
    const d0 = mlx.mlx_array_new_data(&d0_data, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(d0);
    const d1 = mlx.mlx_array_new_data(&d1_data, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(d1);
    const drafts = [_]mlx.mlx_array{ d0, d1 };

    // Greedy proposals (q == null): one-hot residuals.
    var g = try mtpBatchedAcceptGraph(probs_all, &drafts, null, 2, .{ .draw_root = 1 }, s);
    defer g.deinit();
    try mlx.check(mlx.mlx_array_eval(g.corr_samples));
    const corr = mlx.mlx_array_data_int32(g.corr_samples) orelse return error.InvalidDtype;
    try testing.expectEqual(@as(i32, 1), corr[0]);
    try testing.expectEqual(@as(i32, 1), corr[1]);
    try testing.expectEqual(@as(i32, 3), corr[2]);
    try mlx.check(mlx.mlx_array_eval(g.accept_p));
    const ap = mlx.mlx_array_data_float32(g.accept_p) orelse return error.InvalidDtype;
    try testing.expectApproxEqAbs(@as(f32, 0.5), ap[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.75), ap[1], 1e-6);
    try testing.expect(g.accept_q.ctx == null);

    // Sharp proposals: q rows equal to the one-hots reproduce the same
    // residuals, and accept_q gathers the proposal's own density.
    const q_data0 = [_]f32{ 1, 0, 0, 0 };
    const q_data1 = [_]f32{ 0, 0, 1, 0 };
    const q_shape = [_]c_int{ 1, 4 };
    const q0 = mlx.mlx_array_new_data(&q_data0, &q_shape, 2, .float32);
    defer _ = mlx.mlx_array_free(q0);
    const q1 = mlx.mlx_array_new_data(&q_data1, &q_shape, 2, .float32);
    defer _ = mlx.mlx_array_free(q1);
    const qs = [_]mlx.mlx_array{ q0, q1 };
    var gs = try mtpBatchedAcceptGraph(probs_all, &drafts, &qs, 2, .{ .draw_root = 1 }, s);
    defer gs.deinit();
    try mlx.check(mlx.mlx_array_eval(gs.corr_samples));
    const corr2 = mlx.mlx_array_data_int32(gs.corr_samples) orelse return error.InvalidDtype;
    try testing.expectEqual(@as(i32, 1), corr2[0]);
    try testing.expectEqual(@as(i32, 1), corr2[1]);
    try testing.expectEqual(@as(i32, 3), corr2[2]);
    try mlx.check(mlx.mlx_array_eval(gs.accept_q));
    const aq = mlx.mlx_array_data_float32(gs.accept_q) orelse return error.InvalidDtype;
    try testing.expectApproxEqAbs(@as(f32, 1.0), aq[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), aq[1], 1e-6);
}

test "seeded MTP draft and correction draws replay despite unrelated MLX random draws" {
    const s = mlx.gpuStream();
    const q_data = [_]f32{ 0.5, 0.5, 0.0, 0.0 };
    const q_shape = [_]c_int{ 1, 4 };
    const q = mlx.mlx_array_new_data(&q_data, &q_shape, 2, .float32);
    defer _ = mlx.mlx_array_free(q);
    const p_data = [_]f32{ 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0 };
    const p_shape = [_]c_int{ 1, 2, 4 };
    const p = mlx.mlx_array_new_data(&p_data, &p_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(p);
    const d_data: i32 = 3;
    const d_shape = [_]c_int{1};
    const d = mlx.mlx_array_new_data(&d_data, &d_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(d);
    const drafts = [_]mlx.mlx_array{d};

    var runs: [2][16][3]i32 = undefined;
    for (&runs) |*run| {
        for (run, 0..) |*out, index| {
            const draft_params = sampler.SamplingParams{ .seed = 0xC0FFEE, .draw_root = 0xC0FFEE, .draw = @as(u64, @intCast(index)) * 2 };
            const lazy_draft = try sampler.sampleFromProbsLazy(q, draft_params, s);
            defer _ = mlx.mlx_array_free(lazy_draft);
            try mlx.check(mlx.mlx_array_eval(lazy_draft));
            try mlx.check(mlx.mlx_array_item_int32(&out[0], lazy_draft));

            const correction_params = sampler.SamplingParams{ .seed = 0xC0FFEE, .draw_root = 0xC0FFEE, .draw = draft_params.draw + 1 };
            var graph = try mtpBatchedAcceptGraph(p, &drafts, null, 1, correction_params, s);
            defer graph.deinit();
            try mlx.check(mlx.mlx_array_eval(graph.corr_samples));
            const corrected = mlx.mlx_array_data_int32(graph.corr_samples) orelse return error.TensorArrayDataNull;
            out[1] = corrected[0];
            out[2] = corrected[1];
        }

        // A seeded replay must not depend on unrelated requests consuming the
        // process-global MLX RNG between runs.
        const unrelated = try sampler.sampleFromProbsLazy(q, sampler.SamplingParams{ .draw_root = 0xBEEF }, s);
        defer _ = mlx.mlx_array_free(unrelated);
        try mlx.check(mlx.mlx_array_eval(unrelated));
    }
    try testing.expectEqualSlices([3]i32, &runs[0], &runs[1]);
    var all_same = true;
    for (runs[0][1..]) |draw| all_same = all_same and std.mem.eql(i32, &draw, &runs[0][0]);
    try testing.expect(!all_same);
}

test "the group accept block declines a mixed sampler and any seeded row" {
    const a = sampler.SamplingParams{ .temperature = 1.0, .top_p = 0.95, .top_k = 20 };
    var b = a;
    b.top_k = 40;
    var seeded = a;
    seeded.seed = 7;
    try testing.expect(mtpGroupAcceptBatchable(&.{ a, a }));
    try testing.expect(!mtpGroupAcceptBatchable(&.{ a, b }));
    try testing.expect(!mtpGroupAcceptBatchable(&.{ a, seeded }));
    try testing.expect(!mtpGroupAcceptBatchable(&.{}));
}

test "argmaxDraftIntoChain consumes id once and populates one-hot q_probs without double-free" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const a = testing.allocator;
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "qwen4_exp" };
    xfm.arch = @import("arch/meta.zig").ofModelType("qwen4_exp").?;
    xfm.arch_state = .{};
    xfm.s = cpu;
    xfm.spec = .{};
    xfm.cooler_budget = .{};

    var chain: MtpPreDraft = .{
        .plan = .{ .m_lo = 1, .m_hi = 1, .tau_ln = 0 },
        .off0 = 0,
        .t1 = 0,
        .t1_arr = mlx.mlx_array_new_int(0),
        .drafts = try a.alloc(u32, 1),
        .draft_arrs = undefined,
        .n_drafted = 0,
        .conf_arrs = null,
        .n_conf = 0,
        .q_probs = try a.alloc(mlx.mlx_array, 1),
        .n_qp = 0,
        .h_chain = null,
        .m = 1,
    };
    defer chain.deinit(a);

    const id = mlx.mlx_array_new_int(2);
    try argmaxDraftIntoChain(&xfm, id, &chain, 0, 4, cpu);
    try testing.expectEqual(@as(u32, 1), chain.n_drafted);
    try testing.expectEqual(@as(u32, 1), chain.n_qp);

    try mlx.check(mlx.mlx_array_eval(chain.draft_arrs[0]));
    var drafted: i32 = -1;
    try mlx.check(mlx.mlx_array_item_int32(&drafted, chain.draft_arrs[0]));
    try testing.expectEqual(@as(i32, 2), drafted);

    const q = try sampler.proposalTestRead(a, chain.q_probs.?[0], 4, cpu);
    defer a.free(q);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 1, 0 }, q);
}

test "shortlistConfidenceGraph: a draft's chance among its shortlist's candidates" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    var sl: mtp_mod.Shortlist = .{
        .cands = try mlx.newData(&[_]u32{ 70, 30, 90 }, &.{3}, .uint32),
        .exact = try mlx.newData(&[_]f32{ 1, 3, 2 }, &.{ 1, 1, 3 }, .float32),
        .rows = 100,
    };
    defer sl.deinit();
    for ([_]i32{ 30, 90 }, [_]f32{ 3, 2 }) |id, logit| {
        const draft = try mlx.newData(&id, &.{1}, .int32);
        defer _ = mlx.mlx_array_free(draft);
        const conf = try shortlistConfidenceGraph(sl, draft, s);
        defer _ = mlx.mlx_array_free(conf);
        try mlx.check(mlx.mlx_array_eval(conf));
        const total = @exp(@as(f32, 1)) + @exp(@as(f32, 3)) + @exp(@as(f32, 2));
        try testing.expectApproxEqAbs(@exp(logit) / total, @exp(mlx.mlx_array_data_float32(conf).?[0]), 1e-5);
    }
}

test "armRowBias gives the verify's rows the head's chance of each draft or that of the last copies, and nothing without a bias" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    var xfm = @import("test_support.zig").testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.spec = .{};
    xfm.cooler_budget = .{};
    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.mtp_lookup = .{ .ema = 0.1 };

    const confs = try a.alloc(mlx.mlx_array, 2);
    for (confs, [_]f32{ 0.95, 0.05 }) |*c, p| c.* = try mlx.newData(&@log(p), &.{1}, .float32);
    var chain: MtpPreDraft = .{
        .plan = .{ .m_lo = 2, .m_hi = 2, .tau_ln = 0 },
        .off0 = 0,
        .t1 = 0,
        .t1_arr = mlx.mlx_array_new_int(0),
        .drafts = try a.alloc(u32, 2),
        .draft_arrs = undefined,
        .n_drafted = 2,
        .conf_arrs = confs,
        .n_conf = 2,
        .q_probs = null,
        .n_qp = 0,
        .h_chain = null,
        .m = 2,
    };
    for (chain.draft_arrs[0..2]) |*d| d.* = mlx.mlx_array_new_int(1);
    defer chain.deinit(a);
    var st: MtpRoundState = undefined;
    st.chain = chain;
    st.verify_len = 3;

    try testing.expectEqual(@as(?*BiasController, null), try armRowBias(&gen, &st));
    var engine = @import("test_support.zig").testBiasedEngine(0.4);
    xfm.expert_stream = &engine;
    const bias = (try armRowBias(&gen, &st)).?;
    var d: [3]f32 = undefined;
    bias.rowDeltas(0.4, &d);
    try testing.expect(d[0] > 0.4 and d[1] < 0.4 and d[2] > 0.4);

    bias.disarmRows();
    st.chain.lookup = false;
    // Cached chunk-A host confidences take precedence over re-reading `conf_arrs`.
    st.chain.conf_host[0] = @log(@as(f32, 0.05));
    st.chain.conf_host[1] = @log(@as(f32, 0.95));
    st.chain.n_conf_host = 2;
    _ = try armRowBias(&gen, &st);
    bias.rowDeltas(0.4, &d);
    try testing.expect(d[0] < 0.4 and d[1] > 0.4);

    bias.disarmRows();
    st.chain.lookup = true;
    _ = try armRowBias(&gen, &st);
    bias.rowDeltas(0.4, &d);
    try testing.expect(d[0] < 0.4);
}

test "retained position: a padded row can never take the full-accept arm" {
    // Unpadded full accept commits 1+m and keeps the trunk state the forward left.
    try testing.expect(mtpFullAccept(2, 2, 3));
    try testing.expectEqual(@as(u32, 3), mtpRetained(2));
    // Same accept count, row padded to a neighbour's width: rollback arm.
    try testing.expect(!mtpFullAccept(2, 2, 5));
    try testing.expectEqual(@as(u32, 3), mtpRetained(2));
    // Partial and zero accepts are rollback at any width.
    try testing.expect(!mtpFullAccept(1, 2, 3));
    try testing.expect(!mtpFullAccept(0, 2, 3));
    try testing.expectEqual(@as(u32, 1), mtpRetained(0));
}

test "MtpRoundState.releaseFinishedArrays frees all GPU handles idempotently before pre-drafting" {
    const a = testing.allocator;
    const drafts = try a.alloc(u32, 2);
    const confs = try a.alloc(mlx.mlx_array, 1);
    const qps = try a.alloc(mlx.mlx_array, 2);
    confs[0] = mlx.mlx_array_new_float(0.5);
    qps[0] = mlx.mlx_array_new_float(0.25);
    qps[1] = mlx.mlx_array_new_float(0.75);

    var chain = MtpPreDraft{
        .plan = .{ .m_lo = 1, .m_hi = 2, .tau_ln = -1.0, .width_trial = true },
        .off0 = 4,
        .t1 = 10,
        .t1_arr = mlx.mlx_array_new_int(10),
        .drafts = drafts,
        .draft_arrs = undefined,
        .n_drafted = 2,
        .conf_arrs = confs,
        .n_conf = 1,
        .q_probs = qps,
        .n_qp = 2,
        .h_chain = mlx.mlx_array_new_float(1.0),
        .m = 2,
        .lookup = true,
    };
    chain.draft_arrs[0] = mlx.mlx_array_new_int(11);
    chain.draft_arrs[1] = mlx.mlx_array_new_int(12);

    var st = MtpRoundState{
        .chain = chain,
        .tracing = false,
        .ph = undefined,
        .round_watch = undefined,
        .kv_step_snap = 0,
        .kv_snap = null,
        .moe_seq_offset_snap = 0,
        .verify_input = mlx.mlx_array_new_int(10),
        .verify_len = 3,
        .verify_argmax = .{ .arr = mlx.mlx_array_new_int(11) },
        .verify_logits = mlx.mlx_array_new_float(2.0),
        .new_hidden = mlx.mlx_array_new_float(3.0),
        .verify_hidden_all = mlx.mlx_array_new_float(4.0),
        .group_logits = mlx.mlx_array_new_float(5.0),
        .accept_p = mlx.mlx_array_new_float(0.9),
        .accept_q = mlx.mlx_array_new_float(0.8),
        .corr = mlx.mlx_array_new_int(12),
    };
    defer st.deinit(a);

    st.releaseFinishedArrays();
    try testing.expect(st.chain.t1_arr.ctx == null);
    try testing.expectEqual(@as(u32, 2), st.chain.n_drafted);
    try testing.expect(st.chain.draft_arrs[0].ctx == null);
    try testing.expect(st.chain.draft_arrs[1].ctx == null);
    try testing.expectEqual(@as(u32, 1), st.chain.n_conf);
    try testing.expect(st.chain.conf_arrs.?[0].ctx == null);
    try testing.expectEqual(@as(u32, 2), st.chain.n_qp);
    try testing.expect(st.chain.q_probs.?[0].ctx == null);
    try testing.expect(st.chain.q_probs.?[1].ctx == null);
    try testing.expect(st.chain.h_chain == null);
    try testing.expect(st.verify_input.ctx == null);
    try testing.expect(!st.verify_argmax.present());
    try testing.expect(st.verify_logits.ctx == null);
    try testing.expect(st.new_hidden.ctx == null);
    try testing.expect(st.verify_hidden_all.ctx == null);
    try testing.expect(st.group_logits.ctx == null);
    try testing.expect(st.accept_p.ctx == null);
    try testing.expect(st.accept_q.ctx == null);
    try testing.expect(st.corr.ctx == null);
    // Scalar metadata needed after pre-draft remains intact.
    try testing.expect(st.chain.lookup);
    try testing.expect(st.chain.plan.width_trial);
    try testing.expectEqual(@as(u32, 2), st.chain.m);

    // Calling releaseFinishedArrays a second time before deinit must be a safe no-op.
    st.releaseFinishedArrays();
}

test "mtpLookupCostsFor floors unmeasured lookup cost at 1.0 under clock drift" {
    const costs = spec_types.MtpEvCosts{ .draft = 0.15, .per_pos_lo = 0.05, .per_pos_hi = 0.05, .flat_max = 1, .sync = 0.02 };
    var tbl = round_cost.Table{};
    // Slow baseline at width 1 (e.g. thermally throttled), then faster measurement at width 8 (clock recovery).
    for (0..round_cost.MIN_SAMPLES + 1) |_| {
        _ = tbl.observe(1, 1000, 100.0, 1.5, true, false);
        _ = tbl.observe(8, 1000, 50.0, 4.0, true, false);
    }
    const src = mtp_policy.MtpCostSource.init(costs, 1000, &tbl);
    try testing.expect(src.fromTable());
    const c = mtpLookupCostsFor(src, 1);
    for (c.lookup) |v| {
        try testing.expect(std.math.isFinite(v));
        try testing.expect(v >= 1.0);
    }
}

test "mtpSerialCaptureTick updates trunk_stands_at so endPointStands holds on EOS" {
    try @import("test_note.zig").needArchs(&.{"qwen4"});
    const a = testing.allocator;
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    const model_weights = @import("model_weights.zig");
    const model_mod = @import("model.zig");

    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const put = struct {
        fn arr(w: *model_weights.Weights, name: []const u8, data: []const f32, shape: []const c_int, st: mlx.mlx_stream) !void {
            const raw = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(raw);
            var bf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, raw, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(bf));
            const key = try w.allocator.dupe(u8, name);
            errdefer w.allocator.free(key);
            try w.map.put(key, bf);
        }
    }.arr;
    // Vocab 4, hidden 4, hc 1: row 2 (EOS) has largest dot product with all-ones hidden -> argmax == 2.
    const emb_vals: [16]f32 = @splat(1.0);
    const norm_vals: [4]f32 = @splat(1.0);
    const mix_vals: [16]f32 = @splat(1.0);
    const head_vals = [_]f32{
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        5.0, 5.0, 5.0, 5.0,
        0.0, 0.0, 0.0, 0.0,
    };
    try put(&weights, "model.embed_tokens.weight", &emb_vals, &.{ 4, 4 }, cpu);
    try put(&weights, "model.norm.weight", &norm_vals, &.{4}, cpu);
    try put(&weights, "model.lm_head.weight", &head_vals, &.{ 4, 4 }, cpu);
    try put(&weights, "model.hyper_connection_mixer.hc_norm.weight", &norm_vals, &.{4}, cpu);
    try put(&weights, "model.hyper_connection_mixer.input_mix_weight_down.weight", &mix_vals, &.{ 4, 4 }, cpu);
    try put(&weights, "model.hyper_connection_mixer.input_mix_weight_up.weight", &mix_vals, &.{ 4, 4 }, cpu);

    const cfg: model_mod.ModelConfig = .{
        .model_type = "qwen4_moe",
        .weight_prefix = "model",
        .num_hidden_layers = 0,
        .hidden_size = 4,
        .vocab_size = 4,
        .quant_bits = 0,
        .has_final_norm = true,
        .hc_count = 1,
        .ple_layer_idx = -1,
        .indexer_budget = 0,
        .indexer_compress_ratio = 1,
    };
    var xfm = try Trunk.init(testing.io, a, cfg, &weights);
    defer xfm.deinit();

    var kv = try trunk.KVCache.init(a, 0);
    defer kv.deinit();
    var off: usize = 5;
    const eos = [_]u32{2};

    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.ctx = .{
        .cache = &kv,
        .moe_seq_offset = &off,
        .ssm_entries = &.{},
        .vision_embeddings = null,
        .capture_hidden = null,
        .arch_ctx = .{},
    };
    gen.sampling = .{ .temperature = 0 };
    gen.eos_token_ids = &eos;
    gen.prompt_ids_owned = &.{};
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(a);
    gen.next_token_id = 1;
    gen.pending = null;
    gen.done = false;
    gen.finish_reason = "length";
    gen.stop_token = null;
    gen.step = 0;
    gen.last_cache_clear_step = 0;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.completion_tokens = 0;
    gen.max_tokens = 16;
    gen.has_last_hidden = false;
    gen.last_hidden = .{ .ctx = null };
    defer if (gen.has_last_hidden) {
        _ = mlx.mlx_array_free(gen.last_hidden);
    };
    gen.end_point_armed = true;
    gen.trunk_stands_at = 4; // stale prior position before serial capture tick
    gen.mtp_serial_exit = .capture;
    gen.mtp_serial_clock = .{};
    gen.mtp_serial_warm = 0;
    gen.mtp_regime_clock = .{};
    gen.thought_point = null;

    const res = (try mtpSerialCaptureTick(&gen, a)) orelse return error.TestUnexpectedNull;
    defer a.free(res.tokens);
    try testing.expectEqual(@as(u32, 1), res.tokens[0]);
    try testing.expectEqual(@as(u32, 2), gen.next_token_id);
    // Trunk advanced off from 5 -> 6 and sampled EOS (2) without forwarding it, so trunk_stands_at must be 6.
    try testing.expectEqual(off, gen.trunk_stands_at.?);
    try testing.expect(mtp_plan.endPointStands(gen.trunk_stands_at, off, off));
}

fn recordChainProposal(
    chain: *MtpPreDraft,
    slots: []mlx.mlx_array,
    i: u32,
    prop_id: mlx.mlx_array,
    prop_q: mlx.mlx_array,
    glue: anytype,
) !void {
    chain.draft_arrs[i] = prop_id;
    chain.n_drafted = i + 1;
    slots[i] = prop_q;
    chain.n_qp = i + 1;
    try glue.keep(&slots[i]);
}

test "recordChainProposal tracks draft_arrs[i] before glue.keep error so deinit frees both prop.id and prop.q" {
    const a = testing.allocator;
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    const FailingGlue = struct {
        fn keep(_: @This(), _: *mlx.mlx_array) !void {
            return error.OutOfMemory;
        }
    };

    const drafts = try a.alloc(u32, 2);
    const q_probs = try a.alloc(mlx.mlx_array, 2);
    var chain: MtpPreDraft = .{
        .plan = .{ .m_lo = 2, .m_hi = 2, .tau_ln = 0 },
        .off0 = 0,
        .t1 = 1,
        .t1_arr = mlx.mlx_array_new(),
        .drafts = drafts,
        .draft_arrs = undefined,
        .n_drafted = 0,
        .conf_arrs = null,
        .n_conf = 0,
        .q_probs = q_probs,
        .n_qp = 0,
        .h_chain = null,
        .m = 2,
    };
    defer chain.deinit(a);

    var id_arr = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&id_arr, &[_]c_int{1}, 1, .int32, cpu));
    var q_arr = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&q_arr, &[_]c_int{4}, 1, .float32, cpu));

    try expectError(error.OutOfMemory, recordChainProposal(&chain, q_probs, 0, id_arr, q_arr, FailingGlue{}));
    try testing.expectEqual(@as(u32, 1), chain.n_drafted);
    try testing.expectEqual(@as(u32, 1), chain.n_qp);
    try testing.expect(chain.draft_arrs[0].ctx == id_arr.ctx);
    try testing.expect(q_probs[0].ctx == q_arr.ctx);
}

test "mtpChainBuildBatched and group batch helpers admit MAX_BATCH_ROWS and reject wider batches" {
    const N = trunk.MAX_BATCH_ROWS;
    try testing.expectEqual(N, MTP_GROUP_ROWS_MAX);
    var dummy_gen: Generator = undefined;
    dummy_gen.mtp = null;
    var dummy_gens: [N]*Generator = @splat(&dummy_gen);
    var chains: [N]MtpPreDraft = undefined;
    for (&chains) |*c| {
        c.* = undefined;
        c.m = 0;
        c.lookup = false;
        c.n_drafted = 0;
    }
    try mtpChainBuildBatched(&dummy_gens, &chains, 0, 1);

    var wide_gens: [N + 1]*Generator = @splat(&dummy_gen);
    var wide_chains: [N + 1]MtpPreDraft = undefined;
    try expectError(error.MtpBatchTooWide, mtpChainBuildBatched(&wide_gens, &wide_chains, 0, 1));
    try expectError(error.MtpBatchTooWide, mtpGroupSampledDrafts(&wide_gens, &wide_chains, .{ .ctx = null }, 0));

    var dummy_state: MtpRoundState = undefined;
    var wide_states: [N + 1]*MtpRoundState = @splat(&dummy_state);
    try expectError(error.MtpBatchTooWide, mtpGroupVerify(&wide_gens, &wide_states));
    try expectError(error.MtpBatchTooWide, mtpGroupSampledAccept(&wide_gens, &wide_states, .{ .ctx = null }, .{ .ctx = null }));
}

test "MTP proof-anchored: third_pad_bypassed, missing_reset, and safe zero-residual fallback" {
    const eos = [_]u32{2};

    // 1. proof/spec-commit/SpecCommitRollback.lean:third_pad_bypassed & missing_reset
    const pad_drafts = [_]u32{ 0, 0, 0, 9 };
    const cut_pad = mtpStopPrefix(&pad_drafts, 4, &eos, 0);
    try testing.expectEqual(@as(u32, 2), cut_pad.accepted);
    try testing.expectEqual(@as(?u32, 0), cut_pad.stop);
    var pads = spec_commit_core.advanceConsecutivePad(0, pad_drafts[0..cut_pad.accepted]);
    try testing.expectEqual(@as(u32, 2), pads);
    try testing.expect(generate_mod.tokenStops(cut_pad.stop.?, &eos, &pads));
    try testing.expectEqual(@as(u32, 3), pads);

    const reset_drafts = [_]u32{7};
    const cut_reset = mtpStopPrefix(&reset_drafts, 1, &eos, 2);
    try testing.expectEqual(@as(u32, 1), cut_reset.accepted);
    try testing.expectEqual(@as(?u32, null), cut_reset.stop);
    var pads_reset = spec_commit_core.advanceConsecutivePad(2, reset_drafts[0..cut_reset.accepted]);
    try testing.expectEqual(@as(u32, 0), pads_reset);
    try testing.expect(!generate_mod.tokenStops(0, &eos, &pads_reset));
    try testing.expectEqual(@as(u32, 1), pads_reset);

    // 2. proof/spec-commit/SpecCommitRollback.lean:budget_cut_terminal zero-residual safety
    // Row 0: P == Q == point mass at token 3 (all-zero residual) must fall back to P (token 3),
    // never submitting all `-inf` log-probs to categorical sampling.
    // Row 1: P = [0, 0.5, 0.5, 0], Q = one-hot(2) -> exact residual selects token 1.
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const p_data = [_]f32{
        0, 0, 0, 1, // row 0: matches draft=3 exactly -> zero residual
        0, 0.5, 0.5, 0, // row 1: draft=2 -> residual has mass only at token 1
        1, 0, 0, 0, // bonus row: token 0
    };
    const p_shape = [_]c_int{ 1, 3, 4 };
    const probs_all = mlx.mlx_array_new_data(&p_data, &p_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(probs_all);
    const id_shape = [_]c_int{1};
    const d0_v: i32 = 3;
    const d1_v: i32 = 2;
    const d0 = mlx.mlx_array_new_data(&d0_v, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(d0);
    const d1 = mlx.mlx_array_new_data(&d1_v, &id_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(d1);
    const drafts = [_]mlx.mlx_array{ d0, d1 };

    var g = try mtpBatchedAcceptGraph(probs_all, &drafts, null, 2, .{ .temperature = 1.0, .seed = 42, .draw_root = 42 }, s);
    defer g.deinit();
    try mlx.check(mlx.mlx_array_eval(g.corr_samples));
    const corr = mlx.mlx_array_data_int32(g.corr_samples) orelse return error.InvalidDtype;
    try testing.expectEqual(@as(i32, 3), corr[0]);
    try testing.expectEqual(@as(i32, 1), corr[1]);
    try testing.expectEqual(@as(i32, 0), corr[2]);

    // Direct sampler.sampleResidual on identical point-mass P == Q also falls back safely to P.
    const row_shape = [_]c_int{ 1, 4 };
    const pt = [_]f32{ 0, 0, 0, 1 };
    const p_arr = mlx.mlx_array_new_data(&pt, &row_shape, 2, .float32);
    defer _ = mlx.mlx_array_free(p_arr);
    const q_arr = mlx.mlx_array_new_data(&pt, &row_shape, 2, .float32);
    defer _ = mlx.mlx_array_free(q_arr);
    const tok = try sampler.sampleResidual(p_arr, q_arr, .{ .temperature = 1.0, .seed = 7, .draw_root = 7 }, s);
    try testing.expectEqual(@as(u32, 3), tok);
}

test "VerifyRowsHist: grouped MTP excludes snapshot and deferred costs from build" {
    const row: Trunk.VerifyLaps.Row = .{ .build_ns = 5_000_000, .overhead_ns = 3_000_000 };
    var hist: spec_types.VerifyRowsHist = .{};
    recordVerifyBuild(&hist, 3, row);
    try std.testing.expectEqual(5.0, hist.bucketStats(3).?.mean_ms);
    try std.testing.expectEqual(8_000_000, row.total());
}
