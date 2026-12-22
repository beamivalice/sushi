//! Packed text prefill, joined plain decode and variable-width grouped MTP with independent GDP and DSA caches.
const builtin = @import("builtin");
const group_sched = @import("../group_sched.zig");
const group_policy = @import("../group_spec_policy.zig");
const state = @import("mistral5_state.zig");
const mtp = @import("mistral5_mtp.zig");
const drafter = @import("mistral5_drafter.zig");
const generate = @import("../generate.zig");
const Generator = generate.Generator;
const Stopwatch = @import("../io_util.zig").Stopwatch;
const max_rows = group_policy.max_rows;
pub const max_concurrent_slots = model.max_batch;
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../mlx.zig");
const ForwardCtx = @import("../trunk.zig").ForwardCtx;
const model = @import("mistral5_model.zig");
const Config = @import("../model.zig").ModelConfig;
const M5Config = @import("mistral5_config.zig").Config;
const sched = @import("../arch/sched_types.zig");
const expectError = @import("../test_expect.zig").expectError;
const Slot = sched.SlotView;
const SlotConst = sched.SlotConstView;
const BatchCtx = sched.BatchCtx;
const Trunk = @import("../trunk.zig").Trunk;

pub fn initRequest(_: std.mem.Allocator, config: *const Config) !?model.Request {
    const c = M5Config.ofPtr(config) orelse return error.Mistral5ConfigMissing;
    return .{
        .spec = @import("mistral5_state.zig").Spec.fromConfig(c),
        .dim = c.dim,
        .limit = c.max_pos,
        .mtp_enabled = config.stream_mtp_head and c.mtp != null,
    };
}

pub fn checkKvQuant(_: *const Config, kv: @import("../kv_quant_config.zig").KVQuantConfig) !void {
    if (!@import("mistral5_flags.zig").storesKv(kv)) return error.Mistral5KvWidthUnsupported;
}

pub const row_cap_override: sched.RowCapOverride = .{
    .rows = 128,
    .why = "Mistral 5 schedules up to 64 slots in model-sized batches",
};
pub const joined_rows_min = GroupTraits.joined_rows_min;

pub fn coolerRows(config: *const Config) sched.CoolerRows {
    const resident = !@import("mistral5_load.zig").isStreamingActive(config);
    var result = sched.joinedCoolerRows(.{
        .expert_resident = resident,
        .experts = if (M5Config.ofPtr(config)) |c| c.moe.num_experts else 0,
        .top_k = if (M5Config.ofPtr(config)) |c| c.moe.top_k else 0,
        .cache_slots = config.expert_cache_slots,
        .on_engine = true,
        .override = row_cap_override,
        .streamed_why = "expert cache too small for joined decode",
        .mlx_why = "Mistral 5 requires Cooler",
    });
    if (resident and @import("sushi_trellis").kernels.gemmNaxOn()) result.rows = row_cap_override.rows;
    return result;
}

pub fn batches(config: *const Config) bool {
    return coolerRows(config).rows > 1;
}

pub fn modelBatches(xfm: *const Trunk) bool {
    return batches(&xfm.config) and (model.of(xfm) catch null) != null;
}

pub fn rowCap(config: *const Config) ?usize {
    return group_sched.rowCapFrom(@min(max_concurrent_slots, coolerRows(config).rows));
}

const PrefilledRow = @import("../model_handle.zig").PrefilledRow;
const fwd = @import("mistral5_forward.zig");

pub fn packedMaxTokens(xfm: *const Trunk) usize {
    const m = model.of(xfm) catch return 0;
    const cfg = &xfm.config;
    var limit: usize = model.max_group_rows;
    if (m.stream) |stream| {
        // Cache-biased routing depends on which earlier prompts populated the slots.
        if (stream.cache_bias != 0) return 0;
        limit = @min(limit, coolerRows(cfg).rows);
        if (limit < 2) return 0;
    }
    for ([_]u32{ cfg.static_prefill_chunk, cfg.pinned_prefill_chunk, cfg.interleave_prefill_chunk }) |cap| {
        if (cap != 0) limit = @min(limit, cap);
    }
    return limit;
}

pub fn packedPrefillEligible(slot: *const SlotConst) bool {
    const xfm = slot.model.trunk orelse return false;
    if (slot.full_prompt.len == 0 or slot.full_prompt.len > packedMaxTokens(xfm)) return false;
    if (slot.cancelled.load(.acquire) or slot.cached_tokens != 0 or slot.cache.step != 0) return false;
    if (slot.has_vision_embeddings or slot.has_deferred_media or slot.media_start != null or
        slot.media_chain.len != 0 or slot.mrope_pos != null or slot.top_logprobs != null) return false;
    if (slot.prefill_driver_started or slot.prefill_hot_matched) return false;
    const req = if (slot.request.*) |*r| r.asConst(.mistral5, model.Request) orelse return false else return false;
    return req.verify == null;
}

// A packed span is shorter than the prime window. Pair its first token only with
// this request's handover, never with the preceding prompt in the joined tensor.
fn primeSpan(m: *model.Model, r: *model.Request, emb: api.Arr, h: api.Arr, start: usize, end: usize, last: api.Arr) !void {
    const base = r.cache.pos;
    if (end == start + 1 and !(m.plain_keep_hidden and r.plain_keep_hidden)) {
        try r.cache.dsa[r.spec.dsa_count].clearRows(base -| 1, base);
        if (r.offload_rt) |rt| if (r.offload_slot) |slot| try rt.clearRows(slot, @intCast(r.spec.dsa_count), base -| 1, base);
        api.free(r.hidden);
        r.hidden = api.none;
        return;
    }
    const from_prev = base != 0 and r.hidden.ctx != null;
    const first = start + @as(usize, @intFromBool(!from_prev));
    const pos = if (from_prev) base - 1 else base;
    try r.cache.dsa[r.spec.dsa_count].clearRows(base -| 1, pos);
    if (r.offload_rt) |rt| if (r.offload_slot) |slot| try rt.clearRows(slot, @intCast(r.spec.dsa_count), base -| 1, pos);
    if (first < end) {
        const e = try model.rows(emb, first, end);
        defer api.free(e);
        const seq = if (end > start + 1) try model.rows(h, start, end - 1) else api.none;
        defer api.free(seq);
        const history = if (!from_prev)
            try api.retain(seq)
        else if (seq.ctx == null)
            try api.retain(r.hidden)
        else
            try api.concat(&.{ r.hidden, seq }, 0);
        defer api.free(history);
        api.free(try mtp.prime(m, r, pos, e, history));
    }
    const saved = try api.copyOwned(last);
    api.free(r.hidden);
    r.hidden = saved;
}

pub const PackedLayout = struct {
    groups: [model.max_batch]fwd.Group = undefined,
    count: usize = 0,
    total: usize = 0,
    limit: usize,

    pub fn append(self: *PackedLayout, r: *model.Request, step: usize, len: usize) !usize {
        if (len == 0 or self.count == self.groups.len or len > self.limit - self.total) return error.PackedPrefillUnsupported;
        for (self.groups[0..self.count]) |g| if (g.req == r) return error.InvalidMistral5Input;
        if (len > r.limit -| step) return error.Mistral5ContextExceeded;
        const start = self.total;
        self.groups[self.count] = .{ .req = r, .rows = len };
        self.total += len;
        self.count += 1;
        return start;
    }
};

pub fn forwardPrefillRows(xfm: *Trunk, tokens: []const mlx.mlx_array, ctxs: []const *ForwardCtx, rows: []const *PrefilledRow) !void {
    const n = tokens.len;
    const limit = packedMaxTokens(xfm);
    if (n == 0 or n > model.max_batch or n != ctxs.len or n != rows.len or limit == 0) return error.PackedPrefillUnsupported;
    const m = try model.of(xfm);
    const scope = api.enter(m.s);
    defer scope.end();
    var ids: [model.max_group_rows]u32 = undefined;
    var layout: PackedLayout = .{ .limit = limit };
    for (tokens, ctxs, rows, 0..) |a, ctx, row, i| {
        const shape = api.getShape(a);
        if (shape.len != 2 or shape[0] != 1 or shape[1] <= 0) return error.InvalidMistral5Input;
        const len: usize = @intCast(shape[1]);
        if (ctx.vision_embeddings != null or ctx.skip_lm_head != ctxs[0].skip_lm_head or
            row.n_spans >= row.spans.len) return error.PackedPrefillUnsupported;
        const r = @import("mistral5_state.zig").ctxOf(ctx).request orelse return error.Mistral5NoRequest;
        for (rows[0..i], ctxs[0..i]) |prev_row, prev_ctx| if (prev_row == row or prev_ctx.cache == ctx.cache) return error.InvalidMistral5Input;
        if (r.verify != null or r.mtp_enabled != m.mtp_enabled or
            (ctx.cache.step != 0 and r.cache.pos != ctx.cache.step)) return error.Mistral5CachePositionMismatch;
        const start = try layout.append(r, ctx.cache.step, len);
        // PackedGroup slices a flat int32 array. Negative ids fail embed's unsigned vocabulary check.
        if (api.dtype(a) != .int32 and api.dtype(a) != .uint32) return error.InvalidMistral5Input;
        @memcpy(ids[start..layout.total], try api.hostResult(u32, a, m.config.vocab_size));
    }

    const groups = layout.groups[0..n];
    const total = layout.total;
    const prev = mlx.engine.setPassPhase(.{ .kind = .prefill, .active_slots = @intCast(n), .total_rows = @intCast(total) });
    defer _ = mlx.engine.setPassPhase(prev);
    errdefer for (groups, ctxs) |g, ctx| {
        g.req.reset();
        ctx.cache.step = 0;
    };
    for (groups, ctxs) |g, ctx| {
        if (ctx.cache.step == 0) g.req.reset();
        try m.ensureOffload(g.req);
        try g.req.reserve(@max(ctx.cache.step + g.rows, @min(g.req.limit, ctx.cache.end_tokens)));
    }
    const emb = try m.embed(ids[0..total]);
    defer api.free(emb);
    const h = try fwd.forwardGroups(m, groups, emb);
    defer api.free(h);
    var start: usize = 0;
    for (groups, ctxs, rows) |g, ctx, row| {
        const end = start + g.rows;
        const last = try model.rows(h, end - 1, end);
        defer api.free(last);
        if (m.mtp_enabled) try primeSpan(m, g.req, emb, h, start, end, last);
        try g.req.cache.advance(g.rows);
        if (g.rows > 1) {
            if (g.req.offload_rt) |rt| if (g.req.offload_slot) |slot| rt.warmPrefillTail(slot, g.req.cache.pos, g.req.cache.pos -| 1);
        }
        ctx.cache.step = g.req.cache.pos;
        const span = &row.spans[row.n_spans];
        span.len = g.rows;
        if (!ctx.skip_lm_head) {
            const logits = try m.lmHead(last);
            defer api.free(logits);
            span.logits = try api.reshape(logits, &.{ 1, 1, @intCast(m.config.vocab_size) });
        }
        row.n_spans += 1;
        start = end;
    }
}

pub fn padsBatch(_: *const Config) bool {
    return false;
}

pub fn tickClass(slot: *const SlotConst) sched.TickClass {
    if (!slot.is_decoding or slot.top_logprobs != null) return .none;
    if (slot.sampling.call_force) |cf| if (cf.pending()) return .none;
    return group_sched.drafterTickClass(slot, modelBatches);
}

pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    if (state.ofConst(xfm).model == null) return false;
    const r = state.requestOf(ctx) orelse return false;
    return r.verify == null and r.cache.pos > 0 and r.cache.pos == ctx.cache.step;
}

pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    if (ctxs.len == 0 or ctxs.len > (rowCap(&xfm.config) orelse return null)) return null;
    for (ctxs) |ctx| if (!readyToBatch(xfm, ctx)) return null;
    return .{ .moe_positions = false, .advances_offset = false };
}

var groups_on_for_test = true;

fn draftBudget(rows: usize) usize {
    // Copy probes, greedy drafts and final widths must share the same verify budget.
    return @min(rows, 32);
}

fn sameSuppressMask(a: ?mlx.mlx_array, b: ?mlx.mlx_array) bool {
    if (a == null and b == null) return true;
    const x = a orelse return false;
    const y = b orelse return false;
    return x.ctx != null and x.ctx == y.ctx;
}

/// Pure eligibility gate for fused greedy plain decode across `batch`:
/// requires `1 <= batch.len <= 8`, `.fast6_g1` output mode with `greedyHeadSupported()`
/// (W6A16 `g1_dot`, verified bit-exact greedy SHA across Flash & Nano STQ `c=1/4/8`),
/// every slot strictly greedy (`temp < 0.01`, no penalties/grammar/call_force/think_bound/logprobs),
/// and a single shared `suppress_mask` handle across all slots in `batch`.
/// MXFP4 (`.fast8`) is intentionally excluded so it stays bit-exact on its W8A8 head.
fn plainGreedyBatchEligible(m: *const model.Model, batch: []const *Slot) ?struct { suppress: ?mlx.mlx_array } {
    if (batch.len == 0 or batch.len > 8) return null;
    if (m.weights.output.mode != .fast6_g1 or !m.greedyHeadSupported()) return null;
    const sampler_mod = @import("../sampler.zig");
    var common_suppress: ?mlx.mlx_array = null;
    for (batch, 0..) |slot, i| {
        if (slot.top_logprobs != null) return null;
        const gen = slot.decodeStateConst() orelse return null;
        if (gen.top_logprobs != null or gen.ctx.want_logprobs) return null;
        const sp = gen.sampling;
        if (!sampler_mod.isGreedyTemperature(sp.temperature)) return null;
        if (sampler_mod.penaltyActive(sp)) return null;
        if (sp.constraint != null or sp.call_force != null or sp.think_bound != null) return null;
        if (i == 0) {
            common_suppress = sp.suppress_mask;
        } else if (!sameSuppressMask(common_suppress, sp.suppress_mask)) {
            return null;
        }
    }
    return .{ .suppress = common_suppress };
}

/// Pure eligibility gate for fused greedy verify across `ids`:
/// requires `scope_greedy_ok` (computed via `plainGreedyBatchEligible` across the full batch),
/// `.fast6_g1` output mode with `greedyHeadSupported()`, `1 <= ids.len <= 8`, `2 <= total <= 8`
/// (the single-pass `sushi_fast6_g1_greedy_multi` envelope; larger batches stay on `lmHead`'s
/// single-pass W6A8 NAX `regnax16`/`regnax32`/`tgnax` kernels rather than re-reading `lm_head`
/// weights multiple times), and every slot strictly verifying (`seg.len >= 2`, so no plain 1-row
/// slot expects FP32 logits in `evalGroupVerdictsWithPlain` or `decode_tick`).
fn verifyGreedyBatchEligible(
    m: *const model.Model,
    scope_greedy_ok: bool,
    ids: []const []const u32,
    total: usize,
) bool {
    if (!scope_greedy_ok or m.weights.output.mode != .fast6_g1 or !m.greedyHeadSupported()) return false;
    if (ids.len == 0 or ids.len > 8 or total < 2 or total > 8) return false;
    var sum: usize = 0;
    for (ids) |seg| {
        if (seg.len < 2 or seg.len > 8 - sum) return false;
        sum += seg.len;
    }
    return sum == total;
}

pub fn slotCopyEligible(gen: *const Generator, stream_exact: bool, layout_exact: bool) bool {
    if (!layout_exact or !gen.drafter_copy or gen.opts.lookup_disabled) return false;
    if (gen.drafter_diag != .off and gen.drafter_diag != .log) return false;
    if (drafter.rounds.drafterFixedRows(gen.sampling, gen.drafter_policy.range, stream_exact, layout_exact) != null) return false;
    return gen.prompt_ids_owned.len + gen.generated_ids.items.len >= @import("../mtp_lookup.zig").NGRAM - 1;
}

/// Model- and hardware-aware grouped cost policy.
/// On G17 PAIR1 loads, `cliff_rows` matches `decodeTokensG17(expert_hidden_dim)`
/// (16 on Nano <=4096, 4 on Flash 7168) so crossing the FP32 -> INT8 NAX kernel
/// switch isolates its step jump in `cliff_ms` + `wide_row_ms` instead of spiking
/// narrow `row_ms` and causing `plain_gain` oscillations.
fn costPolicyFor(config: *const Config) group_policy.CostPolicy {
    const c = @import("mistral5_config.zig").Config.ofPtr(config) orelse return GroupTraits.cost_policy;
    const is_pair1 = @import("mistral5_bill.zig").isPair1(c);
    const has_g17 = @import("sushi_device").current().has(.matrix_g17);
    if (!is_pair1 or !has_g17) return GroupTraits.cost_policy;
    const cliff_rows: usize = @intCast(@max(0, @import("mistral5_pair1_moe.zig").decodeTokensG17(c.moe.expert_hidden_dim)));
    const resident: group_policy.CostPriors = if (c.moe.expert_hidden_dim <= 4096)
        .{ .base_ms = 7.2, .row_ms = 0.9, .draft_ms = 1.5, .cliff_rows = cliff_rows, .outlier_cap_mult = 1.5 }
    else
        .{ .base_ms = 15.0, .row_ms = 3.5, .draft_ms = 1.5, .cliff_rows = cliff_rows, .outlier_cap_mult = 1.5 };
    return .{
        .resident = resident,
        .streamed = GroupTraits.cost_policy.streamed,
        .plain_row_drift = GroupTraits.cost_policy.plain_row_drift,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .stale_plain_rounds = 16,
        .row_alpha = GroupTraits.cost_policy.row_alpha,
    };
}

/// When a batch sits strictly below a measured piecewise kernel cliff (`n < cliff_rows < cap`),
/// check whether crossing into the wide regime beats staying narrow under the slots' acceptance priors.
/// Returns `cliff_rows / n - 1` when staying narrow wins so `draftBatch` avoids wasted draft steps.
fn cliffAwareDraftWidth(
    cost: *const group_policy.GroupCost,
    n: usize,
    cap: usize,
    priors: []const f32,
    max_d: usize,
    any_forced: bool,
) usize {
    if (any_forced or max_d == 0 or n == 0 or n > max_rows or priors.len == 0) return max_d;
    const cliff = cost.cliff_rows;
    if (cliff == 0 or n >= cliff or cap <= cliff) return max_d;
    if (cost.wide_samples == 0 or !std.math.isFinite(cost.cliff_ms) or cost.cliff_ms <= 0.0) return max_d;
    const narrow_d = cliff / n -| 1;
    if (narrow_d == 0 or max_d <= narrow_d) return max_d;
    var synth_probs: [max_rows][mtp.depth]f32 = undefined;
    var synth_slices: [max_rows][]const f32 = undefined;
    const synth_min: [max_rows]usize = @splat(1);
    var synth_max: [max_rows]usize = undefined;
    var synth_out: [max_rows]usize = undefined;
    const d_clamped = @min(max_d, mtp.depth);
    for (0..n) |i| {
        if (i < priors.len) {
            const p = if (std.math.isFinite(priors[i])) std.math.clamp(priors[i], 0.05, 0.98) else 0.75;
            @memset(synth_probs[i][0..d_clamped], p);
            synth_slices[i] = synth_probs[i][0..d_clamped];
            synth_max[i] = 1 + d_clamped;
        } else {
            synth_slices[i] = &.{};
            synth_max[i] = 1;
        }
    }
    group_policy.allocateGroupWidthsPiecewise(cost, n, cap, synth_min[0..n], synth_max[0..n], synth_slices[0..n], synth_out[0..n]);
    var max_w: usize = 1;
    for (synth_out[0..n]) |w| max_w = @max(max_w, w);
    return if (max_w -| 1 > narrow_d) max_d else narrow_d;
}

/// Pre-draft profitability gate for batched MTP (applies to both resident and streamed loads)
/// with periodic exploration probes so regime shifts from prose -> code recover promptly.
fn shouldSkipPredraft(
    gs: *group_policy.GroupSchedState,
    n: usize,
    cap: usize,
    priors: []const f32,
    max_d: []const usize,
    any_forced: bool,
) bool {
    if (any_forced or n < 2 or n > max_rows or !gs.cost.plainReady(n) or !gs.cost.verifyReady()) {
        gs.predraft_skip_streak = 0;
        gs.predraft_probed = false;
        return false;
    }
    if (group_policy.predraftBatchProfitable(&gs.cost, n, cap, priors, max_d, group_policy.GroupSchedState.predraft_draft_margin)) {
        gs.predraft_skip_streak = 0;
        gs.predraft_probed = false;
        return false;
    }
    if (gs.gates[n].trial and gs.gates[n].window == 0) {
        gs.predraft_skip_streak = 0;
        gs.predraft_probed = true;
        return false;
    }
    gs.predraft_skip_streak +|= 1;
    if (gs.predraft_skip_streak >= group_policy.GroupSchedState.predraft_probe_interval) {
        gs.predraft_skip_streak = 0;
        gs.predraft_probed = true;
        return false;
    }
    gs.predraft_probed = false;
    return true;
}

const GroupTraits = struct {
    pub const Model = *model.Model;
    pub const Request = *model.Request;
    pub const Rounds = drafter.rounds;
    pub const joined_rows_min = 2;
    pub const deferred_tick_obs = true;
    pub const uniform_widths_in_test = false;
    pub const NoModelErr = error.Mistral5ModelMissing;
    pub const NoRequestErr = error.Mistral5NoRequest;
    pub const NoGeneratorErr = error.Mistral5NoGenerator;
    pub const RowsWidthErr = error.InvalidMistral5Input;
    pub const cost_policy: group_policy.CostPolicy = .{
        .resident = .{ .base_ms = 8.0, .row_ms = 1.8, .draft_ms = 1.5 },
        .streamed = .{ .base_ms = 30.0, .row_ms = 5.0, .draft_ms = 3.0 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    pub fn modelOf(xfm: *const Trunk) ?Model {
        return state.ofConst(xfm).model;
    }

    pub fn groupSched(xfm: *Trunk) *group_policy.GroupSchedState {
        return &state.of(xfm).group_sched;
    }

    pub fn requestOf(ctx: *const ForwardCtx) ?Request {
        return state.requestOf(ctx);
    }

    pub fn hasDrafter(xfm: *const Trunk) bool {
        return if (modelOf(xfm)) |m| m.mtp_enabled else false;
    }

    pub fn groupsOnForTest() bool {
        return groups_on_for_test;
    }

    pub fn groupsAllowed(xfm: *const Trunk) bool {
        return hasDrafter(xfm) and (!builtin.is_test or groupsOnForTest());
    }

    pub fn joinedCap(xfm: *const Trunk, _: Model) usize {
        return draftBudget(coolerRows(&xfm.config).rows);
    }

    pub fn plainRowsCap(_: Model) usize {
        return max_concurrent_slots;
    }

    pub fn draftBlockLen(_: Model) usize {
        return mtp.depth;
    }

    pub fn groupFitsCap(_: Model, cap: usize, n: usize) bool {
        return n <= model.max_batch and draftBudget(cap) >= 2 * n;
    }

    pub fn groupEligible(gen: *const Generator) bool {
        return gen.drafter_on and !gen.done and !gen.spec_disabled_runtime and !gen.samplesSync() and
            gen.sampling.constraint == null and gen.sampling.think_bound == null and gen.sampling.call_force == null and
            @import("../mtp.zig").mtpCtxWithinLimit(gen.opts.max_mtp_ctx, gen.mtpKvLen());
    }

    pub fn slotReadyToDraft(m: Model, gen: *const Generator, ctx: *const ForwardCtx, req: Request) bool {
        return m.plain_keep_hidden and req.plain_keep_hidden and req.mtp_enabled and req.hidden.ctx != null and
            req.cache.pos == ctx.cache.step and req.limit -| req.cache.pos > 1 and group_sched.slotWantsGroupDraft(gen, groupEligible(gen));
    }

    pub fn lmHeadNaxEligible(_: Model) bool {
        return false;
    }

    pub fn hasOpenVerify(req: Request) bool {
        return req.verify != null;
    }

    pub fn requestPos(req: Request) ?usize {
        return req.cache.pos;
    }

    pub fn samplePlanned(_: Model, _: *const DraftScope) bool {
        return false;
    }

    pub const verdictStream = drafter.Hooks.verdictStream;
    pub fn resetRequest(_: Model, req: Request) void {
        req.reset();
    }

    pub fn dropGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, _: bool) void {
        drafter.abortGroupVerify(xfm, ctx);
    }

    pub fn onPlainForwardEnter(_: *group_policy.GroupSchedState, _: usize) void {
        if (builtin.is_test) state.joined_ticks_for_test += 1;
    }

    pub fn forwardPlainSlots(
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        m: Model,
        batch: []const *Slot,
        ids: []const u32,
        reqs: []const Request,
        nax_ok: bool,
        sw: ?*Stopwatch,
        forwarded: *bool,
    ) !group_sched.PlainForwardRaw {
        if (plainGreedyBatchEligible(m, batch)) |g| {
            const n = reqs.len;
            const prev = mlx.engine.setPassPhase(.{ .kind = .decode, .active_slots = @intCast(n), .total_rows = @intCast(n) });
            defer _ = mlx.engine.setPassPhase(prev);
            forwarded.* = true;
            const keep = groupsAllowed(xfm) and groupFitsCap(m, joinedCap(xfm, m), n);
            const picked = try m.joinPlainGreedy(reqs, ids, keep, g.suppress);
            defer api.free(picked);
            const host_ids = try api.hostResult(u32, picked, m.config.vocab_size);
            if (host_ids.len != n) return error.InvalidMistral5Input;
            const out = try allocator.alloc(mlx.mlx_array, n);
            for (batch, host_ids, 0..) |slot, tok, i| {
                slot.setFusedSample(@intCast(tok));
                out[i] = mlx.mlx_array_new();
            }
            return .{ .out = out };
        }
        return forwardPlain(allocator, xfm, m, ids, reqs, nax_ok, sw, forwarded);
    }

    pub fn forwardPlain(
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        m: Model,
        ids: []const u32,
        reqs: []const Request,
        _: bool,
        _: ?*Stopwatch,
        forwarded: *bool,
    ) !group_sched.PlainForwardRaw {
        const n = reqs.len;
        const prev = mlx.engine.setPassPhase(.{ .kind = .decode, .active_slots = @intCast(n), .total_rows = @intCast(n) });
        defer _ = mlx.engine.setPassPhase(prev);
        forwarded.* = true;
        const keep = groupsAllowed(xfm) and groupFitsCap(m, joinedCap(xfm, m), n);
        const joined = try m.joinPlain(reqs, ids, keep);
        defer api.free(joined);
        const shaped = try api.reshape(joined, &.{ @intCast(n), 1, @intCast(m.config.vocab_size) });
        defer api.free(shaped);
        return .{ .out = try Trunk.sliceBatchRows(allocator, m.s, shaped, n) };
    }

    pub const DraftScope = struct {
        blocks: [model.max_batch]mtp.Draft = undefined,
        copies: [model.max_batch][mtp.max_rows]u32 = undefined,
        copy_len: [model.max_batch]usize = @splat(0),
        strong: [model.max_batch]bool = @splat(false),
        slot_draft_idx: [model.max_batch]?usize = @splat(null),
        predraft_gated_slots: [max_rows]bool = @splat(false),
        greedy_batch_ok: bool = false,
        greedy_suppress: ?mlx.mlx_array = null,
        n_drafting: usize = 0,
        draft_ns: u64 = 0,

        pub fn deinit(self: *DraftScope) void {
            for (0..self.n_drafting) |d| if (!self.isCopy(d)) {
                self.blocks[d].deinit();
            };
        }
        pub fn isCopy(self: *const DraftScope, d: usize) bool {
            return self.copy_len[d] != 0;
        }
        pub fn allCopy(self: *const DraftScope) bool {
            for (0..self.n_drafting) |d| if (!self.isCopy(d)) return false;
            return self.n_drafting > 0;
        }
        pub fn predraftGated(self: *const DraftScope, slot_idx: usize) bool {
            return slot_idx < max_rows and self.predraft_gated_slots[slot_idx];
        }
        pub fn idsFor(self: *const DraftScope, d: usize) []const u32 {
            return if (self.isCopy(d)) self.copies[d][0..self.copy_len[d]] else self.blocks[d].ids;
        }
        pub fn confFor(self: *const DraftScope, d: usize) []const f32 {
            return if (self.isCopy(d)) &.{} else self.blocks[d].conf;
        }
    };

    pub fn draftGroupWithCopy(
        sch: BatchCtx,
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        m: Model,
        gs: *group_policy.GroupSchedState,
        batch: []const *Slot,
        ctxs: []const *ForwardCtx,
        reqs: []const Request,
        wants: []const bool,
        cap: usize,
        copy_only: bool,
        scope: *DraftScope,
    ) !?group_policy.PlainReason {
        gs.cost.sunk_draft_ms = 0;
        if (plainGreedyBatchEligible(m, batch)) |g| {
            scope.greedy_batch_ok = true;
            scope.greedy_suppress = g.suppress;
        }
        const n = batch.len;
        const copy_arm = drafter.Hooks.copyArm(xfm);
        const layout_exact = copy_arm != null;
        const stream_exact = mlx.engine.isStream(m.s) and layout_exact;
        var greedy_slot_idx: [model.max_batch]usize = undefined;
        var greedy_reqs: [model.max_batch]*model.Request = undefined;
        var greedy_ids: [model.max_batch]u32 = undefined;
        var greedy_limits: [model.max_batch]usize = undefined;
        var greedy_priors: [model.max_batch]f32 = undefined;
        var greedy_n: usize = 0;
        var max_greedy_limit: usize = 0;
        var any_greedy_forced = false;

        for (batch, ctxs, reqs, wants, 0..) |slot, ctx, req, want, i| {
            if (!want) continue;
            const gen = slot.decodeState() orelse return NoGeneratorErr;
            const room = req.limit -| req.cache.pos;
            const limit = group_sched.slotMaxDrafts(gen, mtp.depth, @min(room, mtp.max_rows), cap, n);
            if (limit == 0) continue;
            const d = scope.n_drafting;
            if (slotCopyEligible(gen, stream_exact, layout_exact)) {
                const idx = try gen.ensureLookupIndex(allocator);
                const res = group_policy.probeGroupCopy(idx, gen.next_token_id, &gen.drafter_copy_backoff, .{
                    .verify_rows_cap = @min(room, mtp.max_rows, copy_arm.?.exact_rows, gen.drafter_copy_rows orelse mtp.max_rows, gen.drafter_policy.range.max_rows),
                    .rem_tokens = gen.max_tokens -| gen.completion_tokens,
                    .cap = cap,
                    .n = n,
                    .stage_max_d = limit,
                    .min_d = @max(1, gen.drafter_policy.range.min_rows -| 1),
                    .copy_narrow = drafter.Hooks.copy_narrow,
                    .max_drafts_cap = mtp.depth,
                    .copy_only = copy_only,
                }, scope.copies[d][1..]);
                if (res.len > 0) {
                    scope.copies[d][0] = gen.next_token_id;
                    scope.copy_len[d] = 1 + res.len;
                    scope.strong[d] = res.strong;
                    scope.slot_draft_idx[i] = d;
                    scope.n_drafting += 1;
                    continue;
                }
            }
            if (copy_only) continue;
            const width: u32 = @intCast(@min(limit, cap / n - 1));
            if (req.cache.pos != ctx.cache.step or req.verify != null) return error.Mistral5CachePositionMismatch;
            greedy_slot_idx[greedy_n] = i;
            greedy_reqs[greedy_n] = req;
            greedy_ids[greedy_n] = gen.next_token_id;
            greedy_limits[greedy_n] = width;
            greedy_priors[greedy_n] = gen.drafter_policy.group_accept_prior;
            max_greedy_limit = @max(max_greedy_limit, width);
            if (group_sched.slotForcesDraft(gen)) any_greedy_forced = true;
            greedy_n += 1;
        }
        if (greedy_n > 0) {
            const cliff_cap = cliffAwareDraftWidth(&gs.cost, n, cap, greedy_priors[0..greedy_n], max_greedy_limit, any_greedy_forced);
            for (greedy_limits[0..greedy_n]) |*lim| lim.* = @min(lim.*, cliff_cap);
            if (shouldSkipPredraft(gs, n, cap, greedy_priors[0..greedy_n], greedy_limits[0..greedy_n], any_greedy_forced)) {
                if (scope.n_drafting == 0) {
                    gs.tick_predraft_skip = true;
                    return .gain;
                }
                for (greedy_slot_idx[0..greedy_n]) |si| {
                    if (si < max_rows) scope.predraft_gated_slots[si] = true;
                }
                return null;
            }
            var timer = Stopwatch.init(sch.io);
            var out: [model.max_batch]mtp.Draft = undefined;
            const api_scope = api.enter(m.s);
            defer api_scope.end();
            const prev_pp = mlx.engine.setPassPhase(.{ .kind = .mtp_draft, .active_slots = @intCast(greedy_n), .total_rows = @intCast(greedy_n) });
            defer _ = mlx.engine.setPassPhase(prev_pp);
            var offset: usize = 0;
            while (offset < greedy_n) {
                const chunk = @min(@as(usize, 8), greedy_n - offset);
                try mtp.draftBatch(
                    m,
                    greedy_reqs[offset..][0..chunk],
                    greedy_ids[offset..][0..chunk],
                    greedy_limits[offset..][0..chunk],
                    out[offset..][0..chunk],
                );
                for (0..chunk) |j| {
                    const d = scope.n_drafting;
                    scope.blocks[d] = out[offset + j];
                    scope.slot_draft_idx[greedy_slot_idx[offset + j]] = d;
                    scope.n_drafting += 1;
                }
                offset += chunk;
            }
            scope.draft_ns += timer.read();
            gs.cost.sunk_draft_ms = @as(f64, @floatFromInt(scope.draft_ns)) / 1e6;
        }
        return if (scope.n_drafting == 0) .ineligible else null;
    }

    pub fn fillSlotBounds(
        _: Model,
        gs: *const group_policy.GroupSchedState,
        batch: []const *Slot,
        scope: *const DraftScope,
        cap: usize,
        n: usize,
        min_rows_slot: []usize,
        max_rows_slot: []usize,
        prob_buf: *[max_rows][max_rows]f32,
        prob_slices: [][]const f32,
        _: []usize,
    ) void {
        for (batch, 0..) |slot, i| {
            const d = scope.slot_draft_idx[i] orelse continue;
            const gen = slot.decodeStateConst().?;
            const ids = scope.idsFor(d);
            const cut = Rounds.roundRows(gen, ids, ids.len);
            const width = @import("../mtp_plan.zig").rowsThroughId(ids[0..cut], gen.drafter_round_ends_at);
            max_rows_slot[i] = width;
            min_rows_slot[i] = group_sched.minRowsForDiag(gen, width, cap / n);
            const probs = prob_buf[i][0..width -| 1];
            if (scope.isCopy(d)) {
                @memset(probs, gs.copy_accept.probability(scope.strong[d]));
            } else {
                for (probs, 0..) |*p, j| p.* = gs.calib.probability(group_policy.unitProbF32(group_policy.sigmoidF32(scope.confFor(d)[j])));
            }
            prob_slices[i] = probs;
        }
    }

    pub fn finalizeWidths(
        _: Model,
        gs: *group_policy.GroupSchedState,
        n: usize,
        cap: usize,
        any_forced: bool,
        min_rows_slot: []const usize,
        max_rows_slot: []const usize,
        prob_slices: []const []const f32,
        _: []const usize,
        perm: []usize,
        final_rows: []usize,
    ) group_sched.FinalizeWidthsDecision {
        // Both fallback and verify pay the completed draft. Keep the measured plain baseline intact.
        var allocation = gs.cost;
        const paid = std.math.isFinite(allocation.sunk_draft_ms) and allocation.sunk_draft_ms > 0;
        if (paid and n > 0 and n <= max_rows) allocation.plain_ms[n] = gs.cost.plainAt(n) + allocation.sunk_draft_ms;
        group_policy.allocateGroupWidthsPiecewise(
            &allocation,
            n,
            cap,
            min_rows_slot,
            max_rows_slot,
            prob_slices,
            final_rows,
        );
        var any_verify = false;
        for (final_rows[0..n]) |w| {
            if (w >= 2) {
                any_verify = true;
                break;
            }
        }
        if (any_verify) {
            group_policy.sortPermByDesired(n, final_rows, prob_slices, perm);
            gs.resetPlainGain();
            return .proceed;
        }
        if (comptime !builtin.is_test) {
            if (!any_forced and n > 0 and n <= max_rows and gs.gates[n].mode != .plain and
                gs.maybeProbePlainGain(n, cap, max_rows_slot, prob_slices, final_rows))
            {
                group_policy.sortPermByDesired(n, final_rows, prob_slices, perm);
                return .proceed;
            }
        }
        return .{ .plain_fallback = .{
            .allow_plain = !builtin.is_test and !any_forced,
            .template_cap_blocked = false,
        } };
    }

    pub const beginGroupVerify = drafter.beginGroupVerify;
    pub fn incGroupTicksForTest() void {
        state.group_ticks_for_test += 1;
    }

    pub fn onVerifyForwardEnter(
        gs: *group_policy.GroupSchedState,
        n: usize,
        _: usize,
        _: usize,
        perm: []const usize,
        final_rows: []const usize,
    ) void {
        if (builtin.is_test) {
            state.joined_ticks_for_test += 1;
            incGroupTicksForTest();
        }
        if (!builtin.is_test and !gs.group_logged) {
            gs.group_logged = true;
            var widths: [max_rows]u16 = undefined;
            for (0..n) |k| widths[k] = @intCast(final_rows[perm[k]]);
            @import("../log.zig").info("[mistral5-groups] grouped MTP engaged: {d} slots (widths {any})\n", .{ n, widths[0..n] });
        }
    }

    pub fn forwardVerify(
        _: *Trunk,
        m: Model,
        reqs: []const Request,
        perm: []const usize,
        ids: []const []const u32,
        total: usize,
        _: bool,
        scope: *const DraftScope,
        rollback_reset: *bool,
        views: []api.Arr,
    ) !api.Arr {
        var groups: [model.max_batch]model.GroupSpec = undefined;
        for (perm, 0..) |orig, k| groups[k] = .{ .req = reqs[orig], .ids = ids[orig] };
        const prev = mlx.engine.setPassPhase(.{ .kind = .mtp_verify, .active_slots = @intCast(reqs.len), .total_rows = @intCast(total), .verify_rows = @intCast(total) });
        defer _ = mlx.engine.setPassPhase(prev);
        rollback_reset.* = true;
        if (verifyGreedyBatchEligible(m, scope.greedy_batch_ok, ids, total)) {
            const picked = try m.forwardGroupsGreedy(groups[0..reqs.len], scope.greedy_suppress);
            errdefer api.free(picked);
            var off: usize = 0;
            for (perm) |orig| {
                const n = ids[orig].len;
                views[orig] = if (off == 0 and n == total)
                    try api.retain(picked)
                else
                    try api.slice(picked, &.{@intCast(off)}, &.{@intCast(off + n)}, &.{1});
                off += n;
            }
            return picked;
        }
        const joined = try m.forwardGroups(groups[0..reqs.len]);
        errdefer api.free(joined);
        var off: usize = 0;
        for (perm) |orig| {
            const n = ids[orig].len;
            const block = try model.rows(joined, off, off + n);
            defer api.free(block);
            views[orig] = try api.reshape(block, &.{ 1, @intCast(n), @intCast(m.config.vocab_size) });
            off += n;
        }
        return joined;
    }

    pub fn finishGroupVerify(
        xfm: *Trunk,
        verify_ctxs: []const *ForwardCtx,
        _: []const Request,
        verify_slot_idx: []const usize,
        accepteds: []const usize,
        _: *const DraftScope,
        opened_ctxs: []?*ForwardCtx,
    ) !void {
        for (0..verify_ctxs.len) |vi| {
            try drafter.finishGroupVerify(xfm, verify_ctxs[vi], accepteds[vi]);
            opened_ctxs[verify_slot_idx[vi]] = null;
        }
    }

    pub fn onPlainSlotAfterDraft(gen: *Generator, d: ?usize, probs: []const f32) void {
        if (d != null and probs.len > 0) gen.drafter_policy.observeGroupPrior(probs[0], 1);
    }

    pub fn afterPublishVerifySlot(
        gs: *group_policy.GroupSchedState,
        _: *Slot,
        gen: *Generator,
        _: []const u32,
        conf: []const f32,
        ids: []const u32,
        verdict: Rounds.Verdict,
    ) void {
        if (conf.len == 0) return gs.copy_accept.observe(ids.len -| 1, verdict.accepted);
        var probs: [mtp.depth]f32 = undefined;
        for (conf, 0..) |c, j| probs[j] = group_policy.unitProbF32(group_policy.sigmoidF32(c));
        gs.calib.observeRound(probs[0..conf.len], @intCast(conf.len), verdict.accepted);
        gen.drafter_policy.observeGroupPrior(@floatFromInt(verdict.accepted), @floatFromInt(@min(conf.len, verdict.accepted + 1)));
    }
};

const group_rt = group_sched.Runtime(GroupTraits);
pub const observeBatchedTick = group_rt.observeBatchedTick;

pub fn evalGroupVerdicts(
    xfm: *Trunk,
    batch: []const *Slot,
    verify_slot_idx: []const usize,
    verify_logits: []const mlx.mlx_array,
    verify_ids: []const []const u32,
    planned: bool,
    verdicts_out: []drafter.rounds.Verdict,
) !void {
    return group_rt.evalGroupVerdicts(xfm, batch, verify_slot_idx, verify_logits, verify_ids, planned, verdicts_out, null);
}

pub fn batchedForward(
    sch: BatchCtx,
    allocator: std.mem.Allocator,
    xfm: *Trunk,
    batch: *[]*Slot,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    arm: sched.BatchArm,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    if (hidden_rows) |out| out.* = null;
    if (ctxs.len != batch.len or ctxs.len != next_tokens.len or ctxs.len > max_concurrent_slots) return error.InvalidMistral5Input;
    const m = try model.of(xfm);
    const scope = api.enter(m.s);
    defer scope.end();
    GroupTraits.groupSched(xfm).ensure(costPolicyFor(&xfm.config), !@import("mistral5_load.zig").isStreamingActive(&xfm.config));
    return group_rt.batchedForward(sch, allocator, xfm, batch, next_tokens, ctxs, rope_offsets, arm, hidden_rows);
}

pub fn facts(_: *const Config) sched.Facts {
    return .{ .bills_checkpoints = true, .caps_ssm_checkpoints = true };
}

pub fn prepareCommit(slot: *Slot) !void {
    const xfm = slot.model.trunk orelse return;
    const m = model.of(xfm) catch return;
    const r = if (slot.request.*) |*req| req.as(.mistral5, model.Request) orelse &m.own else &m.own;
    m.bindSidecarSlot(@intFromPtr(slot.cache), r.offload_slot, r.cache.pos);
}

pub fn armDecodeEndPoint(slot: *Slot, gen: *Generator, checkpoints_on: bool) void {
    if (!checkpoints_on or slot.model.prefix_cache == null) return;
    gen.end_point_armed = true;
}

pub fn takeDecodeEndPoint(slot: *Slot, hc: *@import("../prefix_cache.zig").HotPrefixCache, gen: *Generator) ?@import("../mtp_plan.zig").EndPoint {
    if (!gen.end_point_armed) return null;
    const stop = gen.stop_token orelse return .not_eos;
    if (slot.cancelled.load(.acquire) or !@import("../spec_types.zig").isEosId(stop, slot.eos_token_ids)) return .not_eos;
    const generated = gen.generated_ids.items;
    if (generated.len == 0) return .not_eos;
    const tok = slot.model.tokenizer orelse return .edges;
    if (!@import("mistral5_chat.zig").replyEdgesSurvive(slot.allocator, tok, slot.full_prompt, generated, stop, slot.has_tools)) return .edges;
    const xfm = slot.model.trunk orelse return .failed;
    const a = gen.ssm_checkpoint_alloc orelse return .failed;
    const to_ssd = if (hc.disk) |*d| d.kvp_required else false;
    return @import("mistral5_prefix.zig").captureDecodeEndPoint(
        a,
        xfm,
        &gen.ctx,
        gen.trunk_stands_at,
        gen.pending != null,
        slot.full_prompt.len + generated.len,
        to_ssd,
        &gen.ssm_checkpoints,
    );
}

pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const m = model.of(xfm) catch return null;
    const r = if (slot.request.*) |*req| req.as(.mistral5, model.Request) orelse return null else &m.own;
    r.last_kvp_restored_entry = 0;
    m.bindRestore(@intFromPtr(slot.cache), r);
    return .{ .rec = @import("../arch/prefix.zig").recurrent("mistral5", r), .log_tag = "[mistral5-prefix]" };
}

pub fn restoreResume(slot: *Slot, xfm: *Trunk) void {
    const m = model.of(xfm) catch return;
    const r = if (slot.request.*) |*req| req.as(.mistral5, model.Request) orelse return else &m.own;
    m.bindRestore(@intFromPtr(slot.cache), r);
}

pub fn restoreEnd(slot: *Slot, xfm: *Trunk) void {
    const m = model.of(xfm) catch return;
    const r = if (slot.request.*) |*req| req.as(.mistral5, model.Request) orelse &m.own else &m.own;
    const key = @intFromPtr(slot.cache);
    if (m.restoreBinding(key)) |binding| {
        // The scheduler verifies the sidecar after ending the request's restore scope.
        const id = r.last_kvp_restored_entry;
        binding.* = if (id == 0) .{} else .{ .cache_key = key, .entry_id = id };
    }
    r.last_kvp_restored_entry = 0;
}

test "mistral5 joined decode resident and streamed row limits" {
    const fixtures = @import("mistral5_fixtures.zig");
    const matrix = @import("sushi_trellis").device.forceMatrix(true);
    defer matrix.end();
    for ([_][]const u8{ fixtures.config, fixtures.flash_config }, [_][]const u8{ "mistral5", "mistral_large5" }) |json, name| {
        const c = try M5Config.parseParamsJson(std.testing.allocator, json);
        var config: Config = .{ .model_type = name };
        M5Config.set(&config, c);
        try std.testing.expect(batches(&config));
        try std.testing.expectEqual(@as(usize, 64), max_concurrent_slots);
        try std.testing.expectEqual(@as(?usize, 64), rowCap(&config));
        try std.testing.expect(!padsBatch(&config));
        try std.testing.expectEqual(@as(usize, 128), coolerRows(&config).rows);
        config.expert_streaming = true;
        config.expert_cache_slots = 2;
        try std.testing.expectEqual(@as(usize, 1), coolerRows(&config).rows);
        config.expert_cache_slots = 128;
        try std.testing.expectEqual(sched.streamedRowsCap(c.moe.num_experts, c.moe.top_k, 128, sched.hwJoinedRowsMax()), coolerRows(&config).rows);
        config.expert_resident = true;
        try std.testing.expectEqual(@as(usize, 128), coolerRows(&config).rows);
        const simd = @import("sushi_trellis").device.forceMatrix(false);
        defer simd.end();
        try std.testing.expectEqual(@as(usize, 16), coolerRows(&config).rows);
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&config));
    }
}

test "mistral5 joined decode eligibility and per-slot cache positions" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.config = .{ .model_type = "mistral5" };
    M5Config.set(&xfm.config, try M5Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config));
    defer if (M5Config.ofMut(&xfm.config)) |c| c.deinit(std.testing.allocator);
    xfm.arch = .mistral5;
    var cache: @import("../trunk.zig").KVCache = .{ .entries = &.{}, .step = 0, .allocator = std.testing.allocator, .config = .dense };
    var moe_seq_offset: usize = 0;
    var req_slot: ?sched.NativeRequest = null;
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &moe_seq_offset,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    var legacy_gen: ?Generator = null;
    var err_code: ?[]const u8 = null;
    var cancelled = std.atomic.Value(bool).init(false);
    var slot: Slot = .{
        .raw = @ptrCast(&ctx),
        .model = .{ .config = &xfm.config, .trunk = &xfm },
        .cache = &cache,
        .moe_seq_offset = &moe_seq_offset,
        .request = &req_slot,
        .ctx = &ctx,
        .legacy_gen = &legacy_gen,
        .error_code = &err_code,
        .cancelled = &cancelled,
    };
    var r: model.Request = .{ .limit = 32 };
    state.ctxOf(&ctx).request = &r;
    const group = [_]*ForwardCtx{&ctx};
    try std.testing.expect(!modelBatches(&xfm));
    try std.testing.expect(batchArm(&xfm, &group) == null);
    var m: model.Model = undefined;
    state.of(&xfm).model = &m;
    for ([_]bool{ false, true }) |stream| {
        xfm.config.expert_streaming = stream;
        xfm.config.expert_cache_slots = 128;
        try std.testing.expect(modelBatches(&xfm));
        try std.testing.expect(!padsBatch(&xfm.config));
        try std.testing.expectEqual(@min(64, coolerRows(&xfm.config).rows), rowCap(&xfm.config).?);
        slot.is_decoding = true;
        legacy_gen = null;
        slot.enable_mtp = false;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot.asConst()));
        slot.enable_mtp = true;
        legacy_gen = Generator.initForTest(&xfm, ctx, &.{}, std.testing.io);
        legacy_gen.?.drafter_on = true;
        legacy_gen.?.done = true;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot.asConst()));
        legacy_gen.?.done = false;
        try std.testing.expectEqual(sched.TickClass.rows_company, tickClass(&slot.asConst()));
        const policy = @import("../sched_policy.zig");
        try std.testing.expectEqual(policy.TickBucket.rows, policy.bucketOf(.spec_active, tickClass(&slot.asConst()), .{}));
        try std.testing.expectEqual(policy.TickBucket.batch, policy.bucketOf(.ok, .none, .{}));
        slot.sampling.presence_penalty = 1;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot.asConst()));
        slot.sampling.presence_penalty = 0;
        slot.is_decoding = false;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot.asConst()));
        r.cache.pos = 0;
        cache.step = 0;
        try std.testing.expect(batchArm(&xfm, &group) == null);
        r.cache.pos = 5;
        try std.testing.expect(batchArm(&xfm, &group) == null);
        cache.step = 5;
        const arm = batchArm(&xfm, &group).?;
        try std.testing.expect(!arm.moe_positions and !arm.advances_offset);
        try r.beginVerify(&.{1});
        try std.testing.expect(batchArm(&xfm, &group) == null);
        r.abortVerify();
    }
    xfm.config.expert_cache_slots = 2;
    slot.is_decoding = true;
    try std.testing.expect(!batches(&xfm.config) and rowCap(&xfm.config) == null);
    try std.testing.expect(batchArm(&xfm, &.{}) == null);
    try std.testing.expect(batchArm(&xfm, &.{ &ctx, &ctx }) == null);
    try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot.asConst()));
}

test "mistral5 grouped costs and deferred observations belong to the loaded model" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    const st = state.of(&xfm);
    const gs = &st.group_sched;
    gs.ensure(GroupTraits.cost_policy, true);
    try std.testing.expectEqual(8.0, gs.cost.base_ms);
    gs.pending_tick_obs = .{ .plain = .{ .n = 2, .round_draft_ms = null, .epoch_moved = false } };
    observeBatchedTick(&xfm, 12_000_000);
    try std.testing.expect(gs.pending_tick_obs == null);
    st.deinit(std.testing.allocator);
    try std.testing.expect(!gs.inited);
    gs.ensure(GroupTraits.cost_policy, false);
    try std.testing.expectEqual(30.0, gs.cost.base_ms);
}

test "mistral5 packed dispatch rejects empty input" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.config = .{ .model_type = "mistral5" };
    try expectError(error.PackedPrefillUnsupported, @import("../arch/sched.zig").forwardPrefillRows(&xfm, &.{}, &.{}, &.{}));
}

test "mistral5 joined draft budget stays independent of plain slots" {
    var m: model.Model = undefined;
    const matrix = @import("sushi_trellis").device.forceMatrix(true);
    defer matrix.end();
    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "mistral5", .expert_resident = true };
    const cap = GroupTraits.joinedCap(&xfm, &m);
    try std.testing.expectEqual(32, cap);
    for ([_]usize{ 4, 8, 16, 17, 32, 64 }, [_]usize{ 7, 3, 1, 0, 0, 0 }) |n, depth| {
        try std.testing.expect(n <= GroupTraits.plainRowsCap(&m));
        try std.testing.expectEqual(depth, cap / n -| 1);
        try std.testing.expectEqual(depth != 0, GroupTraits.groupFitsCap(&m, cap, n));
    }
    try std.testing.expectEqual(12, draftBudget(12));
}

test "mistral5 plain tick rejects duplicate requests at the slot ceiling" {
    var m: model.Model = undefined;
    m.mtp_enabled = false;
    var requests: [model.max_batch]model.Request = @splat(.{});
    var reqs: [model.max_batch]*model.Request = undefined;
    for (&requests, 0..) |*r, i| reqs[i] = r;
    reqs[reqs.len - 1] = reqs[0];
    const ids: [reqs.len]u32 = @splat(1);
    try expectError(error.InvalidMistral5Input, m.joinPlain(&reqs, &ids, false));
}

test "mistral5 plainGreedyBatchEligible gates fast6_g1 only with strict greedy and suppress parity" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.config = .{ .model_type = "mistral5" };
    var loaded: @import("../model_registry.zig").LoadedModel = undefined;
    loaded.config = &xfm.config;
    xfm.arch = .mistral5;
    loaded.handle = @import("../arch/handle.zig").handleOf(&xfm);

    var m: model.Model = undefined;
    var cfg: @import("mistral5_config.zig").Config = undefined;
    cfg.vocab_size = 131072;
    var weights: @import("mistral5_weights.zig").ModelWeights = undefined;
    weights.output = .{ .weight = api.none, .mode = .fast6_g1 };
    m.greedy_head = true;
    m.mtp_enabled = true;
    m.config = cfg;
    m.weights = weights;

    const RealSlot = @import("../scheduler.zig").Slot;
    var slots: [9]RealSlot = undefined;
    var views: [9]Slot = undefined;
    var ptrs: [9]*Slot = undefined;
    for (&slots, &views, 0..) |*s, *v, i| {
        s.* = RealSlot.initForTest(std.testing.io, std.testing.allocator, &loaded);
        s.ctx.cache = &s.cache;
        s.legacy_gen = Generator.initForTest(&xfm, s.ctx, &.{}, std.testing.io);
        s.legacy_gen.?.sampling = .{ .temperature = 0.0 };
        v.* = @import("../arch/sched.zig").slotView(s, @intCast(i));
        ptrs[i] = v;
    }

    // Empty and > 8 batches rejected.
    try std.testing.expect(plainGreedyBatchEligible(&m, &.{}) == null);
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..9]) == null);

    // fast6_g1 eligible for 1..8 slots on both 131072 and 262144 vocabs (even with MTP enabled).
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..1]) != null);
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..8]) != null);
    m.config.vocab_size = 262144;
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..4]) != null);

    // fast8 (MXFP4) excluded for both 131072 and 262144 vocabs.
    m.weights.output.mode = .fast8;
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..4]) == null);
    m.config.vocab_size = 131072;
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..4]) == null);

    // Restore fast6_g1 131072.
    m.weights.output.mode = .fast6_g1;

    // Non-greedy temperature rejected.
    slots[1].legacy_gen.?.sampling.temperature = 0.7;
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[1].legacy_gen.?.sampling.temperature = 0.0;

    // Active penalty rejected.
    slots[0].legacy_gen.?.sampling.repeat_penalty = 1.1;
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[0].legacy_gen.?.sampling.repeat_penalty = 1.0;

    // top_logprobs / want_logprobs rejected.
    views[0].top_logprobs = 5;
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    views[0].top_logprobs = null;
    slots[1].legacy_gen.?.ctx.want_logprobs = true;
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[1].legacy_gen.?.ctx.want_logprobs = false;

    // Conflicting suppress_mask rejected; shared handle allowed.
    const fake_a: mlx.mlx_array = .{ .ctx = @ptrFromInt(0x1000) };
    const fake_b: mlx.mlx_array = .{ .ctx = @ptrFromInt(0x2000) };
    slots[0].legacy_gen.?.sampling.suppress_mask = fake_a;
    slots[1].legacy_gen.?.sampling.suppress_mask = null;
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[1].legacy_gen.?.sampling.suppress_mask = fake_b;
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[1].legacy_gen.?.sampling.suppress_mask = fake_a;
    const ok = plainGreedyBatchEligible(&m, ptrs[0..2]).?;
    try std.testing.expectEqual(fake_a.ctx, ok.suppress.?.ctx);
}

test "mistral5 costPolicyFor matches Nano and Flash G17 cliffs and falls back otherwise" {
    const device = @import("sushi_device");
    var m5_cfg = std.mem.zeroes(M5Config);
    m5_cfg.pack = .{ .expert_format = .pair1 };
    var cfg: Config = .{ .model_type = "mistral5" };
    M5Config.set(&cfg, m5_cfg);
    {
        const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
        defer nax.end();
        M5Config.ofMut(&cfg).?.moe.expert_hidden_dim = 4096;
        const nano = costPolicyFor(&cfg);
        try std.testing.expectEqual(@as(usize, 16), nano.resident.cliff_rows);
        try std.testing.expectApproxEqAbs(@as(f64, 7.2), nano.resident.base_ms, 1e-9);
        try std.testing.expectApproxEqAbs(@as(f64, 0.9), nano.resident.row_ms, 1e-9);
        try std.testing.expectApproxEqAbs(@as(f64, 1.5), nano.resident.outlier_cap_mult, 1e-9);
        try std.testing.expectEqual(@as(u8, 16), nano.stale_plain_rounds);

        M5Config.ofMut(&cfg).?.moe.expert_hidden_dim = 7168;
        const flash = costPolicyFor(&cfg);
        try std.testing.expectEqual(@as(usize, 4), flash.resident.cliff_rows);
        try std.testing.expectApproxEqAbs(@as(f64, 15.0), flash.resident.base_ms, 1e-9);
        try std.testing.expectApproxEqAbs(@as(f64, 3.5), flash.resident.row_ms, 1e-9);
        try std.testing.expectApproxEqAbs(@as(f64, 1.5), flash.resident.outlier_cap_mult, 1e-9);
    }
    {
        const simd = device.withProfile(device.simdOnly());
        defer simd.end();
        M5Config.ofMut(&cfg).?.moe.expert_hidden_dim = 4096;
        try std.testing.expectEqual(@as(usize, 0), costPolicyFor(&cfg).resident.cliff_rows);
    }
}

test "mistral5 cliffAwareDraftWidth avoids wasted wide draft steps below measured cliffs" {
    const device = @import("sushi_device");
    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();
    var m5_cfg = std.mem.zeroes(M5Config);
    m5_cfg.pack = .{ .expert_format = .pair1 };
    m5_cfg.moe.expert_hidden_dim = 4096;
    var cfg: Config = .{ .model_type = "mistral5" };
    M5Config.set(&cfg, m5_cfg);
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(costPolicyFor(&cfg), true);
    gs.cost.observePlain(8, 13.8);
    const p75: [8]f32 = @splat(0.75);

    // Before wide_samples > 0, never clamp so the model can measure the wide regime.
    try std.testing.expectEqual(@as(usize, 3), cliffAwareDraftWidth(&gs.cost, 8, 32, &p75, 3, false));

    // Once wide cliff is measured as costly, Nano c=8 clamps draft width to narrow_d = 16/8 - 1 = 1.
    gs.cost.wide_samples = 4;
    gs.cost.cliff_ms = 10.0;
    gs.cost.wide_row_ms = 1.1;
    try std.testing.expectEqual(@as(usize, 1), cliffAwareDraftWidth(&gs.cost, 8, 32, &p75, 3, false));
    // Forced runs never clamp.
    try std.testing.expectEqual(@as(usize, 3), cliffAwareDraftWidth(&gs.cost, 8, 32, &p75, 3, true));

    // High-acceptance batch with small cliff keeps full width = 3.
    const p95: [8]f32 = @splat(0.95);
    gs.cost.cliff_ms = 1.0;
    gs.cost.wide_row_ms = 0.6;
    try std.testing.expectEqual(@as(usize, 3), cliffAwareDraftWidth(&gs.cost, 8, 32, &p95, 3, false));

    // Flash (cliff_rows = 4) at c=4/c=8 sits at/above the cliff so never clamps.
    gs.cost.cliff_rows = 4;
    gs.cost.cliff_ms = 15.0;
    try std.testing.expectEqual(@as(usize, 7), cliffAwareDraftWidth(&gs.cost, 4, 32, p75[0..4], 7, false));
    try std.testing.expectEqual(@as(usize, 3), cliffAwareDraftWidth(&gs.cost, 8, 32, &p75, 3, false));
}

test "mistral5 shouldSkipPredraft and finalizeWidths prevent unprofitable draft overhead and sunk-draft aborts" {
    const device = @import("sushi_device");
    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();
    var m5_cfg = std.mem.zeroes(M5Config);
    m5_cfg.pack = .{ .expert_format = .pair1 };
    m5_cfg.moe.expert_hidden_dim = 4096;
    var nano_cfg: Config = .{ .model_type = "mistral5" };
    M5Config.set(&nano_cfg, m5_cfg);
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(costPolicyFor(&nano_cfg), true);
    gs.cost.observePlain(8, 13.8);
    gs.cost.row_samples = 4;
    gs.cost.draft_ms = 4.0;
    const max_d: [8]usize = @splat(3);
    const low_p: [8]f32 = @splat(0.45);
    const high_p: [8]f32 = @splat(0.90);

    // Unprofitable resident c=8 batch skips drafting except on periodic probe tick.
    try std.testing.expect(shouldSkipPredraft(&gs, 8, 32, &low_p, &max_d, false));
    // Forced runs never skip.
    try std.testing.expect(!shouldSkipPredraft(&gs, 8, 32, &low_p, &max_d, true));
    // High-confidence batch proceeds and resets skip streak.
    try std.testing.expect(!shouldSkipPredraft(&gs, 8, 32, &high_p, &max_d, false));
    // Probe tick fires every predraft_probe_interval ticks.
    var probes: usize = 0;
    for (0..group_policy.GroupSchedState.predraft_probe_interval) |_| {
        if (!shouldSkipPredraft(&gs, 8, 32, &low_p, &max_d, false)) probes += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), probes);

    // finalizeWidths charges sunk_draft_ms so borderline drafts already paid for are verified, not discarded.
    m5_cfg.moe.expert_hidden_dim = 7168;
    var flash_cfg: Config = .{ .model_type = "mistral5" };
    M5Config.set(&flash_cfg, m5_cfg);
    var fgs: group_policy.GroupSchedState = .{};
    fgs.ensure(costPolicyFor(&flash_cfg), true);
    fgs.cost.observePlain(4, 30.0);
    fgs.cost.wide_samples = 4;
    fgs.cost.cliff_ms = 4.0;
    fgs.cost.wide_row_ms = 4.0;
    const mins: [4]usize = @splat(1);
    const maxs: [4]usize = @splat(4);
    const desired: [4]usize = @splat(1);
    // q = 0.61: beats plainAt(4)=30 + sunk_draft_ms=6 (=36ms -> q_min=0.44) + 4ms cliff,
    // while failing against bare plainAt(4)=30ms (q_min=0.533 + cliff).
    const p61 = [_]f32{ 0.61, 0.50, 0.40 };
    const probs: [4][]const f32 = @splat(&p61);
    var perm = [_]usize{ 0, 1, 2, 3 };
    var final_rows: [4]usize = @splat(1);
    var dummy_m: model.Model = undefined;

    fgs.cost.sunk_draft_ms = 0;
    const without_sunk = GroupTraits.finalizeWidths(&dummy_m, &fgs, 4, 32, false, &mins, &maxs, &probs, &desired, &perm, &final_rows);
    try std.testing.expect(without_sunk == .plain_fallback);

    fgs.cost.sunk_draft_ms = 12.0;
    const with_sunk = GroupTraits.finalizeWidths(&dummy_m, &fgs, 4, 32, false, &mins, &maxs, &probs, &desired, &perm, &final_rows);
    try std.testing.expect(with_sunk == .proceed);
    // Pure measured plain_ms[4] must remain untouched.
    try std.testing.expectApproxEqAbs(@as(f64, 30.0), fgs.cost.plain_ms[4], 1e-9);
    var total_rows: usize = 0;
    for (final_rows) |w| total_rows += w;
    try std.testing.expect(total_rows > 4);
}

test "mistral5 verifyGreedyBatchEligible and DraftScope.predraftGated" {
    var m: model.Model = undefined;
    var cfg: @import("mistral5_config.zig").Config = undefined;
    cfg.vocab_size = 262144;
    var weights: @import("mistral5_weights.zig").ModelWeights = undefined;
    weights.output = .{ .weight = api.none, .mode = .fast6_g1 };
    m.config = cfg;
    m.weights = weights;
    m.greedy_head = true;

    const seg2 = [_]u32{ 1, 2 };
    const seg3 = [_]u32{ 1, 2, 3 };
    const seg4 = [_]u32{ 1, 2, 3, 4 };
    const seg1 = [_]u32{1};

    // Valid single-pass greedy_multi envelopes (total in 2..8, every slot strictly verifying).
    try std.testing.expect(verifyGreedyBatchEligible(&m, true, &.{ &seg4, &seg4 }, 8));
    try std.testing.expect(verifyGreedyBatchEligible(&m, true, &.{ &seg2, &seg3, &seg3 }, 8));
    try std.testing.expect(verifyGreedyBatchEligible(&m, true, &.{ &seg2, &seg2, &seg2, &seg2 }, 8));
    try std.testing.expect(verifyGreedyBatchEligible(&m, true, &.{&seg2}, 2));

    // Rejected: scope not greedy, non-fast6_g1 output, vocab unsupported, greedy_head disabled.
    try std.testing.expect(!verifyGreedyBatchEligible(&m, false, &.{ &seg4, &seg4 }, 8));
    m.weights.output.mode = .fast8;
    try std.testing.expect(!verifyGreedyBatchEligible(&m, true, &.{ &seg4, &seg4 }, 8));
    m.weights.output.mode = .fast6_g1;
    m.greedy_head = false;
    try std.testing.expect(!verifyGreedyBatchEligible(&m, true, &.{ &seg4, &seg4 }, 8));
    m.greedy_head = true;
    m.config.vocab_size = 1000;
    try std.testing.expect(!verifyGreedyBatchEligible(&m, true, &.{ &seg4, &seg4 }, 8));
    m.config.vocab_size = 262144;

    // Rejected: mixed plain (len == 1), total > 8, empty, or mismatched total.
    try std.testing.expect(!verifyGreedyBatchEligible(&m, true, &.{ &seg2, &seg1 }, 3));
    try std.testing.expect(!verifyGreedyBatchEligible(&m, true, &.{ &seg3, &seg3, &seg3 }, 9));
    try std.testing.expect(!verifyGreedyBatchEligible(&m, true, &.{}, 0));
    try std.testing.expect(!verifyGreedyBatchEligible(&m, true, &.{ &seg2, &seg2 }, 5));

    // DraftScope.predraftGated marks only gated greedy slots in mixed copy+greedy batches and bounds-checks index.
    var scope: GroupTraits.DraftScope = .{};
    try std.testing.expect(!scope.predraftGated(0));
    try std.testing.expect(!scope.predraftGated(max_rows));
    scope.predraft_gated_slots[1] = true;
    scope.predraft_gated_slots[3] = true;
    try std.testing.expect(!scope.predraftGated(0));
    try std.testing.expect(scope.predraftGated(1));
    try std.testing.expect(!scope.predraftGated(2));
    try std.testing.expect(scope.predraftGated(3));
    try std.testing.expect(!scope.predraftGated(max_rows + 5));

    // Exercise both direct skip (.gain) and mixed copy + skipped greedy (predraftGated) in draftGroupWithCopy.
    const device = @import("sushi_device");
    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5" };
    M5Config.set(&xfm.config, try M5Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config));
    const mc = M5Config.ofMut(&xfm.config).?;
    defer mc.deinit(std.testing.allocator);
    mc.pack = .{ .expert_format = .pair1 };
    mc.moe.expert_hidden_dim = 4096;
    const RealSlot = @import("../scheduler.zig").Slot;
    const Scheduler = @import("../scheduler.zig").Scheduler;
    var loaded: @import("../model_registry.zig").LoadedModel = undefined;
    loaded.config = &xfm.config;
    loaded.handle = @import("../arch/handle.zig").handleOf(&xfm);

    const s0 = try std.testing.allocator.create(RealSlot);
    s0.* = RealSlot.initForTest(std.testing.io, std.testing.allocator, &loaded);
    defer s0.deinit();
    const s1 = try std.testing.allocator.create(RealSlot);
    s1.* = RealSlot.initForTest(std.testing.io, std.testing.allocator, &loaded);
    defer s1.deinit();
    const AllLines = struct {
        pub fn hasNewline(_: @This(), _: u32) bool {
            return true;
        }
    };
    const copy_prompt = [_]u32{
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        30, 31, 32, 33, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        22, 23, 24,
    };
    var g0 = Generator.initForTest(&xfm, s0.ctx, &.{}, std.testing.io);
    g0.drafter_on = true;
    g0.drafter_copy = true;
    g0.prompt_ids_owned = try std.testing.allocator.dupe(u32, &copy_prompt);
    g0.prompt_ids_alloc = std.testing.allocator;
    var g0_installed = false;
    errdefer if (!g0_installed) {
        std.testing.allocator.free(g0.prompt_ids_owned);
        g0.prompt_ids_owned = &.{};
        g0.prompt_ids_alloc = null;
    };
    var idx = @import("../mtp_lookup.zig").Index.init(std.testing.allocator);
    errdefer if (!g0_installed) idx.deinit();
    try idx.extend(g0.prompt_ids_owned, AllLines{});
    g0.mtp_lookup.idx = idx;
    g0.mtp_lookup.gen = 0;
    g0.next_token_id = 25;
    g0.max_tokens = 32;
    g0.completion_tokens = 0;
    g0.drafter_policy.range = .{ .min_rows = 1, .max_rows = 4 };
    g0.drafter_policy.group_accept_prior = 0.45;
    g0.sampling = .{ .temperature = 0.0 };
    var g1 = Generator.initForTest(&xfm, s1.ctx, &.{}, std.testing.io);
    g1.drafter_on = true;
    g1.drafter_copy = false;
    g1.next_token_id = 99;
    g1.max_tokens = 32;
    g1.completion_tokens = 0;
    g1.drafter_policy.range = .{ .min_rows = 1, .max_rows = 4 };
    g1.drafter_policy.group_accept_prior = 0.45;
    g1.sampling = .{ .temperature = 0.0 };
    _ = s0.installDecodeState(g0);
    g0_installed = true;
    _ = s1.installDecodeState(g1);
    var r0: model.Request = .{ .limit = 64 };
    var r1: model.Request = .{ .limit = 64 };
    r0.cache.pos = copy_prompt.len;
    r1.cache.pos = copy_prompt.len;
    s0.cache.step = copy_prompt.len;
    s1.cache.step = copy_prompt.len;
    s0.ctx.cache = &s0.cache;
    s1.ctx.cache = &s1.cache;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    const arch_sched = @import("../arch/sched.zig");
    var v0 = arch_sched.slotView(s0, 0);
    var v1 = arch_sched.slotView(s1, 1);
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(costPolicyFor(&xfm.config), true);
    gs.gates[2].trial = false;
    gs.cost.observePlain(2, 9.0);
    gs.cost.row_samples = 4;
    gs.cost.draft_ms = 6.0;
    m.s = api.stream();
    var mixed: GroupTraits.DraftScope = .{};
    defer mixed.deinit();
    const mixed_res = try GroupTraits.draftGroupWithCopy(
        arch_sched.batchCtx(&sch),
        std.testing.allocator,
        &xfm,
        &m,
        &gs,
        &.{ &v0, &v1 },
        &.{ &s0.ctx, &s1.ctx },
        &.{ &r0, &r1 },
        &.{ true, true },
        32,
        false,
        &mixed,
    );
    try std.testing.expect(mixed.greedy_batch_ok);
    try std.testing.expect(mixed.greedy_suppress == null);
    try std.testing.expectEqual(@as(?group_policy.PlainReason, null), mixed_res);
    try std.testing.expectEqual(@as(usize, 1), mixed.n_drafting);
    try std.testing.expect(mixed.isCopy(0));
    try std.testing.expect(!mixed.predraftGated(0));
    try std.testing.expect(mixed.predraftGated(1));
    try std.testing.expect(!gs.tick_predraft_skip);
    // Copy-disabled s0 produces direct predraft skip (.gain) with no predraft_gated_slots marked.
    s0.decodeState().?.drafter_copy = false;
    var all_skipped: GroupTraits.DraftScope = .{};
    defer all_skipped.deinit();
    const skip_reason = try GroupTraits.draftGroupWithCopy(
        arch_sched.batchCtx(&sch),
        std.testing.allocator,
        &xfm,
        &m,
        &gs,
        &.{ &v0, &v1 },
        &.{ &s0.ctx, &s1.ctx },
        &.{ &r0, &r1 },
        &.{ true, true },
        32,
        false,
        &all_skipped,
    );
    try std.testing.expectEqual(@as(?group_policy.PlainReason, .gain), skip_reason);
    try std.testing.expect(gs.tick_predraft_skip);
    try std.testing.expect(!all_skipped.predraftGated(0));
    try std.testing.expect(!all_skipped.predraftGated(1));
}

test "mistral5 sched: armDecodeEndPoint, takeDecodeEndPoint, and commitGroupedVerdict track exact decode-end points" {
    try api.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const pc = @import("../prefix_cache.zig");
    const mtp_plan = @import("../mtp_plan.zig");
    const prefix = @import("mistral5_prefix.zig");
    const tokenizer_mod = @import("../text/tokenizer.zig");
    const model_registry = @import("../model_registry.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tok_arena = std.heap.ArenaAllocator.init(a);
    defer tok_arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, tok_arena.allocator(), &.{
        "</s>", "[/INST]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const eos_id = tok.specialTokenId("</s>").?;
    const inst_close_id = tok.specialTokenId("[/INST]").?;
    const call_open_id = tok.specialTokenId("[TOOL_CALLS]").?;
    const args_open_id = tok.specialTokenId("[ARGS]").?;
    const think_open_id = tok.specialTokenId("[THINK]").?;
    const think_close_id = tok.specialTokenId("[/THINK]").?;

    var m: model.Model = undefined;
    m.s = s;
    m.kv_offload = null;
    m.sidecar_slots = @splat(.{});

    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5" };
    xfm.arch_state = .{};
    @import("mistral5_state.zig").of(&xfm).model = &m;

    var cfg: Config = .{ .model_type = "mistral5" };
    var lm: model_registry.LoadedModel = undefined;
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.handle = @import("../arch/handle.zig").fixtureHandle(&xfm);
    lm.prefix_cache = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
    lm.prefix_cache.?.arrays_on = s;
    lm.prefix_cache.?.ssm_checkpoint_max = prefix.entryCheckpointMax(16);
    lm.prefix_cache.?.lean_points = prefix.leanPoints;
    defer if (lm.prefix_cache) |*hc| hc.deinit();

    const prompt_ids = [_]u32{ 'H', 'i', '!', inst_close_id };
    const RealSlot = @import("../scheduler.zig").Slot;
    const slot = try a.create(RealSlot);
    slot.* = RealSlot.initForTest(t.io, a, &lm);
    defer slot.deinit();
    slot.full_prompt = try a.dupe(u32, &prompt_ids);
    slot.eos_token_ids = try a.dupe(u32, &.{eos_id});

    const req_spec: state.Spec = .{
        .gdp_count = 1,
        .dsa_count = 1,
        .gdp_heads = 1,
        .trunk_fp8_kv = true,
        .mtp_fp8_kv = false,
    };
    var req = model.Request{ .spec = req_spec, .dim = 4, .mtp_enabled = true, .limit = 128 };
    defer req.deinit();
    try req.reserve(64);
    {
        const g = &req.cache.gdpSlice()[0];
        const h_shape = api.getShape(g.hist);
        const s_shape = api.getShape(g.state);
        const h_buf = try a.alloc(f32, @intCast(h_shape[0] * h_shape[1]));
        defer a.free(h_buf);
        @memset(h_buf, 0.5);
        const s_buf = try a.alloc(f32, @intCast(s_shape[0] * s_shape[1] * s_shape[2]));
        defer a.free(s_buf);
        @memset(s_buf, -0.25);
        const h_arr = try api.newData(h_buf.ptr, h_shape, .float32);
        defer api.free(h_arr);
        const s_arr = try api.newData(s_buf.ptr, s_shape, .float32);
        defer api.free(s_arr);
        try api.copyInto(g.hist, h_arr);
        try api.copyInto(g.state, s_arr);
        g.cold = false;
        const hid = [_]u16{ 0x3F00, 0xBF80, 0x4000, 0xBE80 };
        req.hidden = try api.newData(&hid, &.{ 1, 4 }, .bfloat16);
    }

    slot.ctx.cache = &slot.cache;
    @import("mistral5_state.zig").ctxOf(&slot.ctx).request = &req;
    var gen = Generator.initForTest(&xfm, slot.ctx, &.{eos_id}, t.io);
    gen.ssm_checkpoint_alloc = a;
    _ = slot.installDecodeState(gen);
    const gp = slot.decodeState().?;
    const hc = &lm.prefix_cache.?;
    const arch_sched = @import("../arch/sched.zig");

    // armDecodeEndPoint gates on checkpoints_on and prefix_cache presence.
    var sv = arch_sched.slotView(slot, 0);
    armDecodeEndPoint(&sv, gp, false);
    try t.expect(!gp.end_point_armed);
    try t.expectEqual(@as(?mtp_plan.EndPoint, null), takeDecodeEndPoint(&sv, hc, gp));
    armDecodeEndPoint(&sv, gp, true);
    try t.expect(gp.end_point_armed);

    // Non-EOS / cancelled / empty guards.
    try t.expectEqual(@as(?mtp_plan.EndPoint, .not_eos), takeDecodeEndPoint(&sv, hc, gp));
    gp.stop_token = eos_id;
    try t.expectEqual(@as(?mtp_plan.EndPoint, .not_eos), takeDecodeEndPoint(&sv, hc, gp));

    // Commit a grouped drafter verdict `[THINK]ok[/THINK]yes` and verify `trunk_stands_at` tracks `ctx.cache.step`.
    const reply = [_]u32{ think_open_id, 'o', 'k', think_close_id, 'y', 'e', 's' };
    req.cache.pos = prompt_ids.len + reply.len;
    slot.cache.step = req.cache.pos;
    gp.ctx.cache = &slot.cache;
    const committed = try drafter.rounds.commitGroupedVerdict(gp, a, &reply, &.{}, .{ .accepted = reply.len - 1, .pending = eos_id }, 0, 0, .{});
    defer a.free(committed.tokens);
    try t.expectEqual(@as(?usize, prompt_ids.len + reply.len), gp.trunk_stands_at);

    // Cancelled slot refuses decode-end capture.
    slot.cancelled.store(true, .release);
    try t.expectEqual(@as(?mtp_plan.EndPoint, .not_eos), takeDecodeEndPoint(&sv, hc, gp));
    slot.cancelled.store(false, .release);

    // Natural EOS capture succeeds and commits to HotPrefixCache.
    try t.expectEqual(@as(?mtp_plan.EndPoint, .taken), takeDecodeEndPoint(&sv, hc, gp));
    try t.expectEqual(@as(usize, 1), gp.ssm_checkpoints.items.len);
    try t.expectEqual(prompt_ids.len + reply.len, gp.ssm_checkpoints.items[0].pos);

    // Drafted EOS accepted (`generated_ids` ends with `</s>`): also captured at `prompt + reply + 1`!
    gp.ssm_checkpoints.items[0].deinit(a);
    gp.ssm_checkpoints.clearRetainingCapacity();
    try gp.generated_ids.append(a, eos_id);
    req.cache.pos = prompt_ids.len + reply.len + 1;
    slot.cache.step = req.cache.pos;
    gp.trunk_stands_at = req.cache.pos;
    try t.expectEqual(@as(?mtp_plan.EndPoint, .taken), takeDecodeEndPoint(&sv, hc, gp));
    try t.expectEqual(@as(usize, 1), gp.ssm_checkpoints.items.len);
    try t.expectEqual(prompt_ids.len + reply.len + 1, gp.ssm_checkpoints.items[0].pos);

    // Bad template edges (unclosed `[THINK]`) -> `.edges` and no checkpoint appended.
    gp.ssm_checkpoints.items[0].deinit(a);
    gp.ssm_checkpoints.clearRetainingCapacity();
    gp.generated_ids.clearRetainingCapacity();
    try gp.generated_ids.appendSlice(a, &.{ think_open_id, 'o', 'k' });
    req.cache.pos = prompt_ids.len + 3;
    slot.cache.step = req.cache.pos;
    gp.trunk_stands_at = req.cache.pos;
    try t.expectEqual(@as(?mtp_plan.EndPoint, .edges), takeDecodeEndPoint(&sv, hc, gp));
    try t.expectEqual(@as(usize, 0), gp.ssm_checkpoints.items.len);

    // Tool-call reply with `has_tools = true` -> `.taken`.
    slot.has_tools = true;
    sv = arch_sched.slotView(slot, 0);
    gp.generated_ids.clearRetainingCapacity();
    const tool_reply = [_]u32{ think_open_id, 'p', think_close_id, call_open_id, 'f', args_open_id, '{', '}' };
    try gp.generated_ids.appendSlice(a, &tool_reply);
    req.cache.pos = prompt_ids.len + tool_reply.len;
    slot.cache.step = req.cache.pos;
    gp.trunk_stands_at = req.cache.pos;
    try t.expectEqual(@as(?mtp_plan.EndPoint, .taken), takeDecodeEndPoint(&sv, hc, gp));
    try t.expectEqual(@as(usize, 1), gp.ssm_checkpoints.items.len);
    try t.expectEqual(prompt_ids.len + tool_reply.len, gp.ssm_checkpoints.items[0].pos);
}
