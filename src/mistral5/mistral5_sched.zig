//! Packed text prefill, joined plain decode and variable-width grouped MTP with independent GDP and DSA caches.
const build_options = @import("build_options");
const group_sched = @import("../group_sched.zig");
const group_policy = @import("../group_spec_policy.zig");
const state = @import("mistral5_state.zig");
const types = @import("mistral5_types.zig");
const fwd_call = @import("mistral5_forward_call.zig");
const m5_tp = @import("mistral5_tp.zig");
const mtp = fwd_call.drafter;
const drafter = @import("mistral5_drafter.zig");
const generate = @import("../generate.zig");
const Generator = generate.Generator;
const Stopwatch = @import("../io_util.zig").Stopwatch;
const max_rows = group_policy.max_rows;
pub const max_concurrent_slots = types.max_batch;
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../tensor.zig");
const ForwardCtx = @import("../trunk.zig").ForwardCtx;
const tp = @import("../tp_types.zig");
const Config = @import("../model.zig").ModelConfig;
const M5Config = @import("mistral5_config.zig").Config;
const sched = @import("../arch/sched_types.zig");
const Slot = sched.SlotView;
const SlotConst = sched.SlotConstView;
const BatchCtx = sched.BatchCtx;
const Trunk = @import("../trunk.zig").Trunk;

pub fn initRequest(_: std.mem.Allocator, config: *const Config) !?state.Request {
    const c = M5Config.ofPtr(config) orelse return error.Mistral5ConfigMissing;
    const shard = try types.ShardInfo.fromModelConfig(config);
    const c_local = shard.localConfig(c.*);
    return .{
        .spec = state.Spec.fromConfig(&c_local),
        .dim = c_local.dim,
        .limit = c_local.max_pos,
        .mtp_enabled = !shard.isFollower() and config.stream_mtp_head and c.mtp != null,
        .defer_checkpoint_rows = !shard.isActive(),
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
    const resident = !types.isStreamingActive(config);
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
    return batches(&xfm.config) and (fwd_call.of(xfm) catch null) != null;
}

pub fn rowCap(config: *const Config) ?usize {
    return group_sched.rowCapFrom(@min(max_concurrent_slots, coolerRows(config).rows));
}

const PrefilledRow = @import("../model_handle.zig").PrefilledRow;

pub fn packedMaxTokens(xfm: *const Trunk) usize {
    const m = fwd_call.of(xfm) catch return 0;
    const cfg = &xfm.config;
    var limit: usize = types.max_group_rows;
    if (fwd_call.modelHasStream(m)) {
        // Cache-biased routing depends on which earlier prompts populated the slots.
        if (fwd_call.modelStreamCacheBias(m) != 0) return 0;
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
    const req = if (slot.request.*) |*r| r.asConst(.mistral5, state.Request) orelse return false else return false;
    return req.verify == null;
}

// A packed span is shorter than the prime window. Pair its first token only with
// this request's handover, never with the preceding prompt in the joined tensor.
fn primeSpan(m: *fwd_call.ModelOpaque, r: *state.Request, emb: api.Arr, h: api.Arr, start: usize, end: usize, last: api.Arr) !void {
    const base = r.cache.pos;
    if (end == start + 1 and !(fwd_call.modelPlainKeepHiddenPtr(m).* and r.plain_keep_hidden)) {
        try r.clearMtpRows(base -| 1, base);
        api.free(r.hidden);
        r.hidden = api.none;
        return;
    }
    const from_prev = base != 0 and r.hidden.ctx != null;
    const first = start + @as(usize, @intFromBool(!from_prev));
    const pos = if (from_prev) base - 1 else base;
    try r.clearMtpRows(base -| 1, pos);
    if (first < end) {
        const e = try types.rows(emb, first, end);
        defer api.free(e);
        const seq = if (end > start + 1) try types.rows(h, start, end - 1) else api.none;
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
    groups: [types.max_batch]state.Group = undefined,
    count: usize = 0,
    total: usize = 0,
    limit: usize,

    pub fn append(self: *PackedLayout, r: *state.Request, step: usize, len: usize) !usize {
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
    if (n == 0 or n > types.max_batch or n != ctxs.len or n != rows.len or limit == 0) return error.PackedPrefillUnsupported;
    const m = try fwd_call.of(xfm);
    const m_cfg = fwd_call.modelConfig(m);
    const m_mtp = fwd_call.modelMtpEnabled(m);
    const scope = api.enter(fwd_call.modelStream(m));
    defer scope.end();
    var ids: [types.max_group_rows]u32 = undefined;
    var layout: PackedLayout = .{ .limit = limit };
    for (tokens, ctxs, rows, 0..) |a, ctx, row, i| {
        const shape = api.getShape(a);
        if (shape.len != 2 or shape[0] != 1 or shape[1] <= 0) return error.InvalidMistral5Input;
        const len: usize = @intCast(shape[1]);
        if (ctx.vision_embeddings != null or ctx.skip_lm_head != ctxs[0].skip_lm_head or
            row.n_spans >= row.spans.len) return error.PackedPrefillUnsupported;
        const r = state.ctxOf(ctx).request orelse return error.Mistral5NoRequest;
        for (rows[0..i], ctxs[0..i]) |prev_row, prev_ctx| if (prev_row == row or prev_ctx.cache == ctx.cache) return error.InvalidMistral5Input;
        if (r.verify != null or r.mtp_enabled != m_mtp or
            (ctx.cache.step != 0 and r.cache.pos != ctx.cache.step)) return error.Mistral5CachePositionMismatch;
        const start = try layout.append(r, ctx.cache.step, len);
        // PackedGroup slices a flat int32 array. Negative ids fail embed's unsigned vocabulary check.
        if (api.dtype(a) != .int32 and api.dtype(a) != .uint32) return error.InvalidMistral5Input;
        @memcpy(ids[start..layout.total], try api.hostResult(u32, a, m_cfg.vocab_size));
    }

    if (tp.isLost()) return error.TpLost;
    const groups = layout.groups[0..n];
    const total = layout.total;
    const pp = group_sched.ScopedPassPhase.enter(.prefill, n, total);
    defer pp.end();
    errdefer for (groups, ctxs) |g, ctx| {
        g.req.reset();
        ctx.cache.step = 0;
    };
    var goals: [types.max_batch]usize = undefined;
    var resets: [types.max_batch]bool = undefined;
    var will_reserve = false;
    for (groups, ctxs, 0..) |g, ctx, i| {
        resets[i] = ctx.cache.step == 0;
        goals[i] = ctx.cache.end_tokens;
        if (resets[i]) {
            if (g.req.cache.pos != 0 or g.req.verify != null or g.req.hidden.ctx != null) g.req.reset() else g.req.cache.reset();
        }
        try fwd_call.modelEnsureOffload(m, g.req);
        const need = @max(ctx.cache.step + g.rows, @min(g.req.limit, ctx.cache.end_tokens));
        if (need > g.req.cache.capacity or g.req.cache.offload_kv != (g.req.offload_rt != null)) will_reserve = true;
    }
    const cap = try @import("mistral5_prefix.zig").ScopedLiveCap.enter(xfm, fwd_call.modelStream(m), total > types.verify_max or will_reserve);
    defer cap.end();
    for (groups, ctxs) |g, ctx| {
        try g.req.reserve(@max(ctx.cache.step + g.rows, @min(g.req.limit, ctx.cache.end_tokens)));
    }
    if (tp.canLeadLive()) try m5_tp.leadForwardPrefillGroups(m, groups, goals[0..n], resets[0..n], ids[0..total]);
    const emb = try fwd_call.modelEmbed(m, ids[0..total]);
    defer api.free(emb);
    const h = try fwd_call.forwardGroupsRaw(m, groups, emb);
    defer api.free(h);
    var start: usize = 0;
    for (groups, ctxs, rows) |g, ctx, row| {
        const end = start + g.rows;
        const last = try types.rows(h, end - 1, end);
        defer api.free(last);
        if (m_mtp) try primeSpan(m, g.req, emb, h, start, end, last);
        try g.req.cache.advance(g.rows);
        if (g.rows > 1) {
            if (g.req.offload_rt) |rt| if (g.req.offload_slot) |slot| fwd_call.offloadWarmPrefillTail(rt, slot, g.req.cache.pos, g.req.cache.pos -| 1);
        }
        ctx.cache.step = g.req.cache.pos;
        const span = &row.spans[row.n_spans];
        span.len = g.rows;
        if (!ctx.skip_lm_head) {
            const logits = try fwd_call.modelLmHead(m, last);
            defer api.free(logits);
            span.logits = try api.reshape(logits, &.{ 1, 1, @intCast(m_cfg.vocab_size) });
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
inline fn isFast6GreedyHead(m: anytype) bool {
    const T = @TypeOf(m);
    if (T == *const fwd_call.ModelOpaque or T == *fwd_call.ModelOpaque) {
        return fwd_call.modelFast6GreedyHead(m);
    }
    return m.weights.output.mode == .fast6_g1 and m.greedyHeadSupported();
}

pub fn plainGreedyBatchEligible(m: anytype, batch: []const *Slot) ?struct { suppress: ?mlx.mlx_array } {
    if (batch.len == 0 or batch.len > 8) return null;
    if (!isFast6GreedyHead(m)) return null;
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
pub fn verifyGreedyBatchEligible(
    m: anytype,
    scope_greedy_ok: bool,
    ids: []const []const u32,
    total: usize,
) bool {
    if (!scope_greedy_ok or !isFast6GreedyHead(m)) return false;
    if (ids.len == 0 or ids.len > 8 or total < 2 or total > 8) return false;
    var sum: usize = 0;
    for (ids) |seg| {
        if (seg.len < 2 or seg.len > 8 - sum) return false;
        sum += seg.len;
    }
    return sum == total;
}

pub fn slotCopyEligible(gen: *const Generator, stream_exact: bool, layout_exact: bool) bool {
    const fixed = drafter.rounds.drafterFixedRows(gen.sampling, gen.drafter_policy.range, stream_exact, layout_exact);
    return group_sched.slotCopyEligible(gen, layout_exact, fixed);
}

fn activeTpWorld() tp.TpWorld {
    if (!tp.on()) return .tp1;
    return tp.TpWorld.checkedFromSize(tp.effSize()) catch .tp2;
}

/// Model-, codec-, hardware-, and TP-world-aware grouped cost policy backed by `TpSpecDescriptor`.
pub fn costPolicyForTp(config: *const Config, tp_world: tp.TpWorld) group_policy.CostPolicy {
    return types.specProfile(config, tp_world).cost_policy;
}

pub fn costPolicyFor(config: *const Config) group_policy.CostPolicy {
    return costPolicyForTp(config, activeTpWorld());
}

/// When a batch sits strictly below a measured piecewise kernel cliff (`n < cliff < eff_cap`),
/// check whether crossing into the wider regime beats staying below the cliff under the slots'
/// acceptance priors. Checks `cliff_rows` first and falls back to `cliff_rows_2` when `n >= cliff_rows`.
/// Returns `cliff / n - 1` when staying narrow wins so `draftBatch` avoids wasted draft steps.
fn cliffAwareDraftWidth(
    cost: *const group_policy.GroupCost,
    n: usize,
    cap: usize,
    priors: []const f32,
    max_d: usize,
    any_forced: bool,
) usize {
    if (any_forced or max_d == 0 or n == 0 or n > max_rows or priors.len == 0) return max_d;
    const eff_cap = cost.effectiveRowCap(n, cap);
    const cliff: usize = if (cost.cliff_rows > 0 and n < cost.cliff_rows and eff_cap > cost.cliff_rows and
        cost.wide_samples > 0 and std.math.isFinite(cost.cliff_ms) and cost.cliff_ms > 0.0)
        cost.cliff_rows
    else if (cost.hasSecondCliff() and n < cost.cliff_rows_2 and eff_cap > cost.cliff_rows_2 and
        cost.wide2_samples > 0 and std.math.isFinite(cost.cliff2_ms) and cost.cliff2_ms > 0.0)
        cost.cliff_rows_2
    else
        return max_d;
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
    group_policy.allocateGroupWidthsPiecewise(cost, n, eff_cap, synth_min[0..n], synth_max[0..n], synth_slices[0..n], synth_out[0..n]);
    var max_w: usize = 1;
    for (synth_out[0..n]) |w| max_w = @max(max_w, w);
    return if (max_w -| 1 > narrow_d) max_d else narrow_d;
}

pub const GroupTraits = struct {
    pub const Model = *fwd_call.ModelOpaque;
    pub const Request = *state.Request;
    pub const Rounds = drafter.rounds;
    pub const joined_rows_min = 2;
    pub const deferred_tick_obs = true;
    pub const uniform_widths_in_test = false;
    pub const NoModelErr = error.Mistral5ModelMissing;
    pub const NoRequestErr = error.Mistral5NoRequest;
    pub const NoGeneratorErr = error.Mistral5NoGenerator;
    pub const RowsWidthErr = error.InvalidMistral5Input;
    pub const cost_policy: group_policy.CostPolicy = types.default_group_cost_policy;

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
        return if (modelOf(xfm)) |m| fwd_call.modelMtpEnabled(m) else false;
    }

    pub fn groupsOnForTest() bool {
        return groups_on_for_test;
    }

    pub fn groupsAllowed(xfm: *const Trunk) bool {
        return hasDrafter(xfm) and (!build_options.test_seams or groupsOnForTest());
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
        return n <= types.max_batch and draftBudget(cap) >= 2 * n;
    }

    pub fn groupEligible(gen: *const Generator) bool {
        return gen.drafter_on and !gen.done and !gen.spec_disabled_runtime and !gen.samplesSync() and
            gen.sampling.constraint == null and gen.sampling.think_bound == null and gen.sampling.call_force == null and
            @import("../mtp.zig").mtpCtxWithinLimit(gen.opts.max_mtp_ctx, gen.mtpKvLen());
    }

    pub fn slotReadyToDraft(m: Model, gen: *const Generator, ctx: *const ForwardCtx, req: Request) bool {
        return fwd_call.modelPlainKeepHiddenPtr(m).* and req.plain_keep_hidden and req.mtp_enabled and req.hidden.ctx != null and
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
        if (build_options.test_seams) state.joined_ticks_for_test += 1;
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
            const pp = group_sched.ScopedPassPhase.enter(.decode, n, n);
            defer pp.end();
            forwarded.* = true;
            const keep = groupsAllowed(xfm) and groupFitsCap(m, joinedCap(xfm, m), n);
            const picked = try fwd_call.modelJoinPlainGreedy(m, reqs, ids, keep, g.suppress);
            defer api.free(picked);
            const host_ids = try api.hostResult(u32, picked, fwd_call.modelConfig(m).vocab_size);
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
        const pp = group_sched.ScopedPassPhase.enter(.decode, n, n);
        defer pp.end();
        forwarded.* = true;
        const keep = groupsAllowed(xfm) and groupFitsCap(m, joinedCap(xfm, m), n);
        const joined = try fwd_call.modelJoinPlain(m, reqs, ids, keep);
        defer api.free(joined);
        const shaped = try api.reshape(joined, &.{ @intCast(n), 1, @intCast(fwd_call.modelConfig(m).vocab_size) });
        defer api.free(shaped);
        return .{ .out = try Trunk.sliceBatchRows(allocator, fwd_call.modelStream(m), shaped, n) };
    }

    pub const DraftScope = struct {
        blocks: [types.max_batch]mtp.Draft = undefined,
        n_mtp_blocks: usize = 0,
        ids_buf: [types.max_batch][mtp.max_rows]u32 = undefined,
        ids_len: [types.max_batch]usize = @splat(0),
        mtp_drafts: [types.max_batch]usize = @splat(0),
        block_idx: [types.max_batch]?usize = @splat(null),
        is_copy: [types.max_batch]bool = @splat(false),
        strong: [types.max_batch]bool = @splat(false),
        slot_draft_idx: [types.max_batch]?usize = @splat(null),
        predraft_gated_slots: [max_rows]bool = @splat(false),
        greedy_batch_ok: bool = false,
        greedy_suppress: ?mlx.mlx_array = null,
        n_drafting: usize = 0,
        draft_ns: u64 = 0,

        pub fn reset(self: *DraftScope) void {
            self.n_mtp_blocks = 0;
            @memset(&self.ids_len, 0);
            @memset(&self.mtp_drafts, 0);
            @memset(&self.block_idx, null);
            @memset(&self.is_copy, false);
            @memset(&self.strong, false);
            @memset(&self.slot_draft_idx, null);
            @memset(&self.predraft_gated_slots, false);
            self.greedy_batch_ok = false;
            self.greedy_suppress = null;
            self.n_drafting = 0;
            self.draft_ns = 0;
        }

        pub fn deinit(self: *DraftScope) void {
            for (self.blocks[0..self.n_mtp_blocks]) |*b| b.deinit();
            self.n_mtp_blocks = 0;
            self.n_drafting = 0;
        }
        pub fn isCopy(self: *const DraftScope, d: usize) bool {
            return self.is_copy[d];
        }
        pub fn allCopy(self: *const DraftScope) bool {
            return self.n_drafting > 0 and self.n_mtp_blocks == 0;
        }
        pub fn predraftGated(self: *const DraftScope, slot_idx: usize) bool {
            return slot_idx < max_rows and self.predraft_gated_slots[slot_idx];
        }
        pub fn idsFor(self: *const DraftScope, d: usize) []const u32 {
            return self.ids_buf[d][0..self.ids_len[d]];
        }
        pub fn confFor(self: *const DraftScope, d: usize) []const f32 {
            const bi = self.block_idx[d] orelse return &.{};
            const full = self.blocks[bi].conf;
            return full[0..@min(self.mtp_drafts[d], full.len)];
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
        const stream_exact = mlx.engine.isStream(fwd_call.modelStream(m)) and layout_exact;
        var copy_draft_lens: [types.max_batch]usize = undefined;
        var n_copy: usize = 0;

        var greedy_slot_idx: [types.max_batch]usize = undefined;
        var greedy_reqs: [types.max_batch]*state.Request = undefined;
        var greedy_ids: [types.max_batch]u32 = undefined;
        var greedy_min_d: [types.max_batch]usize = undefined;
        var greedy_max_d: [types.max_batch]usize = undefined;
        var greedy_priors: [types.max_batch]f32 = undefined;
        var greedy_forced: [types.max_batch]bool = @splat(false);
        var greedy_copy_elig: [types.max_batch]bool = @splat(false);
        var greedy_copy_vmax: [types.max_batch]usize = @splat(0);
        var greedy_n: usize = 0;
        var max_greedy_limit: usize = 0;
        var any_greedy_forced = false;

        for (batch, ctxs, reqs, wants, 0..) |slot, ctx, req, want, i| {
            if (!want) continue;
            const gen = slot.decodeState() orelse return NoGeneratorErr;
            const room = req.limit -| req.cache.pos;
            const limit = group_sched.slotMaxDrafts(gen, mtp.depth, @min(room, mtp.max_rows), cap, n);
            if (limit == 0) continue;
            var min_d: usize = 1;
            switch (gen.drafter_diag) {
                .rows => |r| min_d = @min(limit, @max(@as(usize, 1), r -| 1)),
                .off, .log => min_d = @min(limit, @max(@as(usize, 1), gen.drafter_policy.range.min_rows -| 1)),
                .sweep => {},
            }
            const copy_elig = slotCopyEligible(gen, stream_exact, layout_exact);
            const copy_v_max: usize = if (copy_elig)
                @min(room, mtp.max_rows, copy_arm.?.exact_rows, gen.drafter_copy_rows orelse mtp.max_rows, gen.drafter_policy.range.max_rows)
            else
                0;
            if (copy_elig) {
                const idx = try gen.ensureLookupIndex(allocator);
                const res = group_policy.probeGroupCopy(idx, gen.next_token_id, &gen.drafter_copy_backoff, .{
                    .verify_rows_cap = copy_v_max,
                    .rem_tokens = gen.max_tokens -| gen.completion_tokens,
                    .cap = cap,
                    .n = n,
                    .stage_max_d = limit,
                    .min_d = min_d,
                    .copy_narrow = drafter.Hooks.copy_narrow,
                    .max_drafts_cap = mtp.depth,
                    .copy_only = copy_only,
                }, scope.ids_buf[n_copy][1..]);
                if (res.len > 0) {
                    scope.ids_buf[n_copy][0] = gen.next_token_id;
                    scope.ids_len[n_copy] = 1 + res.len;
                    scope.mtp_drafts[n_copy] = 0;
                    scope.block_idx[n_copy] = null;
                    scope.is_copy[n_copy] = true;
                    scope.strong[n_copy] = res.strong;
                    scope.slot_draft_idx[i] = n_copy;
                    copy_draft_lens[n_copy] = res.len;
                    n_copy += 1;
                    continue;
                }
            }
            if (copy_only) continue;
            if (req.cache.pos != ctx.cache.step or req.verify != null) return error.Mistral5CachePositionMismatch;
            const forced = group_sched.slotForcesDraft(gen);
            greedy_slot_idx[greedy_n] = i;
            greedy_reqs[greedy_n] = req;
            greedy_ids[greedy_n] = gen.next_token_id;
            greedy_min_d[greedy_n] = min_d;
            greedy_max_d[greedy_n] = limit;
            greedy_priors[greedy_n] = gen.drafter_policy.group_accept_prior;
            greedy_forced[greedy_n] = forced;
            greedy_copy_elig[greedy_n] = copy_elig;
            greedy_copy_vmax[greedy_n] = copy_v_max;
            max_greedy_limit = @max(max_greedy_limit, limit);
            if (forced) any_greedy_forced = true;
            greedy_n += 1;
        }
        if (n_copy == 0 and greedy_n == 0) return if (copy_only) .gate else .ineligible;

        const eff_cap = if (any_greedy_forced) cap else gs.cost.effectiveRowCap(n, cap);
        const greedy_cap = group_policy.dsparkDraftCapWithCopy(eff_cap, n, greedy_n, copy_draft_lens[0..n_copy]);
        if (n_copy == 0 and greedy_cap == 0) return .cap;

        var greedy_widths_u32: [types.max_batch]u32 = undefined;
        var greedy_limits: [types.max_batch]usize = undefined;
        if (greedy_n > 0 and greedy_cap > 0) {
            const cliff_cap = cliffAwareDraftWidth(&gs.cost, n, eff_cap, greedy_priors[0..greedy_n], max_greedy_limit, any_greedy_forced);
            for (greedy_max_d[0..greedy_n], greedy_min_d[0..greedy_n]) |*hi, *lo| {
                hi.* = @min(hi.*, cliff_cap);
                lo.* = @min(lo.*, hi.*);
            }
            if (gs.shouldSkipPredraft(n, eff_cap, greedy_priors[0..greedy_n], greedy_max_d[0..greedy_n], any_greedy_forced, false)) {
                for (greedy_slot_idx[0..greedy_n]) |si| {
                    if (si < max_rows) scope.predraft_gated_slots[si] = true;
                }
                greedy_n = 0;
                if (n_copy == 0) {
                    gs.tick_predraft_skip = true;
                    return .gain;
                }
            } else {
                const min_prior = gs.predraftSlotMinPrior(n, any_greedy_forced);
                group_policy.allocateDraftWidthsWithFloor(
                    greedy_n,
                    greedy_cap,
                    greedy_min_d[0..greedy_n],
                    greedy_max_d[0..greedy_n],
                    greedy_priors[0..greedy_n],
                    greedy_forced[0..greedy_n],
                    min_prior,
                    gs.draft_rr,
                    greedy_widths_u32[0..greedy_n],
                );
                var n_active: usize = 0;
                for (0..greedy_n) |k| {
                    if (greedy_widths_u32[k] == 0) {
                        const si = greedy_slot_idx[k];
                        if (si < max_rows) scope.predraft_gated_slots[si] = true;
                        continue;
                    }
                    if (n_active != k) {
                        greedy_slot_idx[n_active] = greedy_slot_idx[k];
                        greedy_reqs[n_active] = greedy_reqs[k];
                        greedy_ids[n_active] = greedy_ids[k];
                        greedy_copy_elig[n_active] = greedy_copy_elig[k];
                        greedy_copy_vmax[n_active] = greedy_copy_vmax[k];
                    }
                    greedy_limits[n_active] = greedy_widths_u32[k];
                    n_active += 1;
                }
                greedy_n = n_active;
                if (greedy_n == 0 and n_copy == 0) {
                    gs.tick_predraft_skip = true;
                    return .gain;
                }
            }
        }

        if (greedy_n == 0 or greedy_cap == 0) {
            scope.n_drafting = n_copy;
            scope.n_mtp_blocks = 0;
            scope.draft_ns = 0;
            return null;
        }
        gs.draft_rr +%= 1;

        var timer = Stopwatch.init(sch.io);
        {
            const api_scope = api.enter(fwd_call.modelStream(m));
            defer api_scope.end();
            const pp = group_sched.ScopedPassPhase.enter(.mtp_draft, greedy_n, greedy_n);
            defer pp.end();
            var offset: usize = 0;
            while (offset < greedy_n) {
                const chunk = @min(@as(usize, 8), greedy_n - offset);
                try mtp.draftBatch(
                    m,
                    greedy_reqs[offset..][0..chunk],
                    greedy_ids[offset..][0..chunk],
                    greedy_limits[offset..][0..chunk],
                    scope.blocks[offset..][0..chunk],
                );
                scope.n_mtp_blocks = offset + chunk;
                offset += chunk;
            }
        }
        scope.draft_ns = timer.read();
        gs.cost.sunk_draft_ms = @as(f64, @floatFromInt(scope.draft_ns)) / 1e6;

        const explicit_depth = @import("../mtp_depth_bounds.zig").shared().active.explicit();
        for (0..greedy_n) |k| {
            const d = n_copy + k;
            const slot_i = greedy_slot_idx[k];
            const src_ids = scope.blocks[k].ids;
            const w: usize = @min(src_ids.len -| 1, scope.blocks[k].conf.len);
            const total_len: usize = @min(1 + w, src_ids.len, scope.ids_buf[d].len);
            @memcpy(scope.ids_buf[d][0..total_len], src_ids[0..total_len]);
            scope.ids_len[d] = total_len;
            scope.mtp_drafts[d] = total_len -| 1;
            scope.block_idx[d] = k;
            scope.is_copy[d] = false;
            scope.strong[d] = false;
            scope.slot_draft_idx[slot_i] = d;

            if (greedy_copy_elig[k] and !explicit_depth and greedy_copy_vmax[k] > total_len) {
                const gen = batch[slot_i].decodeState().?;
                const arm = copy_arm.?;
                const idx = try gen.ensureLookupIndex(allocator);
                const ext = group_policy.probeGroupCopyExtend(
                    idx,
                    scope.ids_buf[d][0..total_len],
                    @min(arm.block, mtp.depth),
                    greedy_copy_vmax[k],
                    gen.max_tokens -| gen.completion_tokens,
                    cap,
                    n,
                    mtp.depth,
                    scope.ids_buf[d][total_len..],
                );
                if (ext.len > 0) {
                    scope.ids_len[d] = total_len + ext.len;
                    scope.strong[d] = ext.strong;
                }
            }
        }
        scope.n_drafting = n_copy + greedy_n;
        return null;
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
            const n_drafts = width -| 1;
            const probs = prob_buf[i][0..n_drafts];
            if (scope.isCopy(d)) {
                @memset(probs, gs.copy_accept.probability(scope.strong[d]));
            } else {
                const conf = scope.confFor(d);
                const n_conf = @min(n_drafts, conf.len);
                for (0..n_conf) |j| {
                    probs[j] = gs.calib.probability(group_policy.unitProbF32(group_policy.sigmoidF32(conf[j])));
                }
                if (n_drafts > n_conf) {
                    @memset(probs[n_conf..n_drafts], gs.copy_accept.probability(scope.strong[d]));
                }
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
        return group_sched.finalizePiecewiseWidths(
            gs,
            n,
            cap,
            any_forced,
            min_rows_slot,
            max_rows_slot,
            prob_slices,
            final_rows,
            .{ .sort_perm = perm },
        );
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
        if (build_options.test_seams) {
            state.joined_ticks_for_test += 1;
            incGroupTicksForTest();
        }
        if (!build_options.test_seams and !gs.group_logged) {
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
        var groups: [types.max_batch]state.GroupSpec = undefined;
        for (perm, 0..) |orig, k| groups[k] = .{ .req = reqs[orig], .ids = ids[orig] };
        const pp = group_sched.ScopedPassPhase.enter(.mtp_verify, reqs.len, total);
        defer pp.end();
        rollback_reset.* = true;
        if (verifyGreedyBatchEligible(m, scope.greedy_batch_ok, ids, total)) {
            const picked = try fwd_call.modelForwardGroupsGreedy(m, groups[0..reqs.len], scope.greedy_suppress);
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
        const joined = try fwd_call.modelForwardGroups(m, groups[0..reqs.len]);
        errdefer api.free(joined);
        const vocab_size = fwd_call.modelConfig(m).vocab_size;
        var off: usize = 0;
        for (perm) |orig| {
            const n = ids[orig].len;
            const block = try types.rows(joined, off, off + n);
            defer api.free(block);
            views[orig] = try api.reshape(block, &.{ 1, @intCast(n), @intCast(vocab_size) });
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
        try drafter.finishGroupVerifyBatch(xfm, verify_ctxs, verify_slot_idx, accepteds, opened_ctxs);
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
        group_sched.observeVerifySlot(gs, gen, conf, ids, verdict.accepted, .{});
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
    const m = try fwd_call.of(xfm);
    const scope = api.enter(fwd_call.modelStream(m));
    defer scope.end();
    GroupTraits.groupSched(xfm).ensure(costPolicyFor(&xfm.config), !types.isStreamingActive(&xfm.config));
    return group_rt.batchedForward(sch, allocator, xfm, batch, next_tokens, ctxs, rope_offsets, arm, hidden_rows);
}

pub fn facts(_: *const Config) sched.Facts {
    return .{ .bills_checkpoints = true, .caps_ssm_checkpoints = true };
}

pub fn prepareCommit(slot: *Slot) !void {
    const xfm = slot.model.trunk orelse return;
    const m = fwd_call.of(xfm) catch return;
    const r = if (slot.request.*) |*req| req.as(.mistral5, state.Request) orelse fwd_call.modelOwn(m) else fwd_call.modelOwn(m);
    fwd_call.modelBindSidecarSlot(m, @intFromPtr(slot.cache), r.offload_slot, r.cache.pos);
}

/// SSD-first prefill write-through: temporarily lends zero-copy DSA row views from `Request.cache`
/// onto the newest lean checkpoint so `DiskTier` can stage/persist it without duplicating KV in RAM.
pub fn writeThrough(
    hc: *@import("../prefix_cache_client.zig").HotPrefixCache,
    slot: *Slot,
    _: *?u64,
    tokens: []const u32,
    media: @import("../prefix_cache_client.zig").MediaStamp,
    cps: []@import("../trunk.zig").SSMCheckpoint,
    _: bool,
    s: api.Stream,
) bool {
    const d = if (hc.disk) |*dd| dd else return false;
    if (d.kvp_required) return false;
    const xfm = slot.model.trunk orelse return false;
    const m = fwd_call.of(xfm) catch return false;
    const r = if (slot.request.*) |*req| req.as(.mistral5, state.Request) orelse fwd_call.modelOwn(m) else fwd_call.modelOwn(m);
    const prefix = @import("mistral5_prefix.zig");
    var lent_cp: ?*@import("../trunk.zig").SSMCheckpoint = null;
    if (cps.len > 0) {
        var i = cps.len;
        while (i > 0) {
            i -= 1;
            if (!cps[i].isReleased()) {
                if (cps[i].lean) {
                    const scope = api.enter(fwd_call.modelStream(m));
                    defer scope.end();
                    const had_err = mlx.errorPending();
                    if (prefix.lendRowsForWriteThrough(r, &cps[i]) catch |err| blk: {
                        mlx.dropLatchedErrorUnless(had_err);
                        @import("../log.zig").warn("[mistral5-prefix] write-through row lend failed: {s}\n", .{mlx.settledErrorName(err)});
                        break :blk false;
                    }) {
                        lent_cp = &cps[i];
                    } else {
                        return true;
                    }
                }
                break;
            }
        }
    }
    defer if (lent_cp) |cp| {
        const scope = api.enter(fwd_call.modelStream(m));
        defer scope.end();
        prefix.dropLentRows(cp);
    };
    const flush_bound: u64 = if (hc.ram_enabled) 1 else std.math.maxInt(u64);
    hc.writeThroughHybridWithChain(
        slot.cache.entries,
        slot.cache.config,
        tokens,
        slot.has_tools,
        media,
        slot.media_chain,
        slot.restored_disk,
        cps,
        &.{},
        flush_bound,
        s,
    );
    return true;
}

/// Materializes/donates DSA rows from `Request.cache` onto the newest non-released lean checkpoint
/// once at commit time (for both normal finishes and cancelled prefills), then returns `false` so
/// the standard `commitWithRing`/`commitWithMediaState` + `.kvp` sidecar path commits it.
pub fn commitOwn(
    hc: *@import("../prefix_cache_client.zig").HotPrefixCache,
    slot: *Slot,
    gen: ?*Generator,
    _: []const u32,
    cps_opt: ?[]@import("../trunk.zig").SSMCheckpoint,
    _: usize,
) bool {
    const cps = cps_opt orelse return false;
    if (cps.len == 0) return false;
    const prefix = @import("mistral5_prefix.zig");
    prefix.leanPoints(cps);
    var newest: ?*@import("../trunk.zig").SSMCheckpoint = null;
    var i = cps.len;
    while (i > 0) {
        i -= 1;
        if (!cps[i].isReleased()) {
            newest = &cps[i];
            break;
        }
    }
    const last = newest orelse return false;
    if (!last.lean) return false;

    const alloc = if (gen) |g| (g.ssm_checkpoint_alloc orelse hc.allocator) else hc.allocator;
    const xfm = slot.model.trunk orelse {
        for (cps) |*cp| cp.deinit(alloc);
        alloc.free(cps);
        return true;
    };
    const m = fwd_call.of(xfm) catch {
        for (cps) |*cp| cp.deinit(alloc);
        alloc.free(cps);
        return true;
    };
    const r = if (slot.request.*) |*req| req.as(.mistral5, state.Request) orelse fwd_call.modelOwn(m) else fwd_call.modelOwn(m);
    const to_ssd = if (hc.disk) |*d| d.kvp_required else !hc.ram_enabled;
    const had_err = mlx.errorPending();
    prefix.attachRowsForCommit(alloc, xfm, r, last, to_ssd) catch |err| {
        mlx.dropLatchedErrorUnless(had_err);
        @import("../log.zig").warn("[mistral5-prefix] checkpoint row handoff failed: {s} — not committed\n", .{mlx.settledErrorName(err)});
        for (cps) |*cp| cp.deinit(alloc);
        alloc.free(cps);
        return true;
    };
    return false;
}

pub fn armDecodeEndPoint(slot: *Slot, gen: *Generator, checkpoints_on: bool) void {
    if (!checkpoints_on or slot.model.prefix_cache == null) return;
    gen.end_point_armed = true;
}

pub fn takeDecodeEndPoint(slot: *Slot, hc: *@import("../prefix_cache_client.zig").HotPrefixCache, gen: *Generator) ?@import("../mtp_plan.zig").EndPoint {
    if (!gen.end_point_armed) return null;
    const stop = gen.stop_token orelse return .not_eos;
    if (slot.cancelled.load(.acquire) or !@import("../spec_types.zig").isEosId(stop, slot.eos_token_ids)) return .not_eos;
    const generated = gen.generated_ids.items;
    if (generated.len == 0) return .not_eos;
    const tok = slot.model.tokenizer orelse return .edges;
    const check_edges = @import("../arch/chat_vtable.zig").get(.mistral5).reply_edges_survive orelse return .edges;
    if (!check_edges(slot.allocator, tok.toOpaqueConst(), slot.full_prompt, generated, stop, slot.has_tools)) return .edges;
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
    const m = fwd_call.of(xfm) catch return null;
    const r = if (slot.request.*) |*req| req.as(.mistral5, state.Request) orelse return null else fwd_call.modelOwn(m);
    r.last_kvp_restored_entry = 0;
    fwd_call.modelBindRestore(m, @intFromPtr(slot.cache), r);
    return .{ .rec = @import("../arch/prefix.zig").recurrent("mistral5", r), .log_tag = "[mistral5-prefix]" };
}

pub fn restoreResume(slot: *Slot, xfm: *Trunk) void {
    const m = fwd_call.of(xfm) catch return;
    const r = if (slot.request.*) |*req| req.as(.mistral5, state.Request) orelse return else fwd_call.modelOwn(m);
    fwd_call.modelBindRestore(m, @intFromPtr(slot.cache), r);
}

pub fn restoreEnd(slot: *Slot, xfm: *Trunk) void {
    const m = fwd_call.of(xfm) catch return;
    const r = if (slot.request.*) |*req| req.as(.mistral5, state.Request) orelse fwd_call.modelOwn(m) else fwd_call.modelOwn(m);
    const key = @intFromPtr(slot.cache);
    if (fwd_call.modelRestoreBinding(m, key)) |binding| {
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
    var r: state.Request = .{ .limit = 32 };
    state.ctxOf(&ctx).request = &r;
    const group = [_]*ForwardCtx{&ctx};
    try std.testing.expect(!modelBatches(&xfm));
    try std.testing.expect(batchArm(&xfm, &group) == null);
    var dummy_m: u8 = 0;
    const m: *types.ModelOpaque = @ptrCast(&dummy_m);
    state.of(&xfm).model = m;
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

test "mistral5 joined draft budget stays independent of plain slots" {
    var dummy_m: u8 = 0;
    const m: *types.ModelOpaque = @ptrCast(&dummy_m);
    const matrix = @import("sushi_trellis").device.forceMatrix(true);
    defer matrix.end();
    var xfm: Trunk = undefined;
    xfm.config = .{ .model_type = "mistral5", .expert_resident = true };
    const cap = GroupTraits.joinedCap(&xfm, m);
    try std.testing.expectEqual(32, cap);
    for ([_]usize{ 4, 8, 16, 17, 32, 64 }, [_]usize{ 7, 3, 1, 0, 0, 0 }) |n, depth| {
        try std.testing.expect(n <= GroupTraits.plainRowsCap(m));
        try std.testing.expectEqual(depth, cap / n -| 1);
        try std.testing.expectEqual(depth != 0, GroupTraits.groupFitsCap(m, cap, n));
    }
    try std.testing.expectEqual(12, draftBudget(12));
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

    // Flash (cliff_rows = 4) at c=4/c=8 sits at/above cliff_1 (and <= cliff_2 = 32) so never clamps at cap=32.
    gs.cost.cliff_rows = 4;
    gs.cost.cliff_ms = 15.0;
    try std.testing.expectEqual(@as(usize, 7), cliffAwareDraftWidth(&gs.cost, 4, 32, p75[0..4], 7, false));
    try std.testing.expectEqual(@as(usize, 3), cliffAwareDraftWidth(&gs.cost, 8, 32, &p75, 3, false));

    // When n >= cliff_1 (n = 12) and a measured cliff_2 = 32 is costly under cap = 64, clamp to 32/12 - 1 = 1.
    gs.cost.observePlain(12, 22.0);
    gs.cost.cliff_rows_2 = 32;
    gs.cost.wide2_samples = 4;
    gs.cost.cliff2_ms = 24.0;
    gs.cost.wide2_row_ms = 1.6;
    const p75_12: [12]f32 = @splat(0.75);
    try std.testing.expectEqual(@as(usize, 1), cliffAwareDraftWidth(&gs.cost, 12, 64, &p75_12, 3, false));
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
    try std.testing.expect(group_policy.shouldSkipPredraft(&gs, 8, 32, &low_p, &max_d, false, false));
    // Forced runs never skip.
    try std.testing.expect(!group_policy.shouldSkipPredraft(&gs, 8, 32, &low_p, &max_d, true, false));
    // High-confidence batch proceeds and resets skip streak.
    try std.testing.expect(!group_policy.shouldSkipPredraft(&gs, 8, 32, &high_p, &max_d, false, false));
    // Probe tick fires every predraft_probe_interval ticks.
    var probes: usize = 0;
    for (0..group_policy.GroupSchedState.predraft_probe_interval) |_| {
        if (!group_policy.shouldSkipPredraft(&gs, 8, 32, &low_p, &max_d, false, false)) probes += 1;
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
    var dummy_m_byte: u8 = 0;
    const dummy_m: *types.ModelOpaque = @ptrCast(&dummy_m_byte);

    fgs.cost.sunk_draft_ms = 0;
    const without_sunk = GroupTraits.finalizeWidths(dummy_m, &fgs, 4, 32, false, &mins, &maxs, &probs, &desired, &perm, &final_rows);
    try std.testing.expect(without_sunk == .plain_fallback);

    fgs.cost.sunk_draft_ms = 12.0;
    const with_sunk = GroupTraits.finalizeWidths(dummy_m, &fgs, 4, 32, false, &mins, &maxs, &probs, &desired, &perm, &final_rows);
    try std.testing.expect(with_sunk == .proceed);
    // Pure measured plain_ms[4] must remain untouched.
    try std.testing.expectApproxEqAbs(@as(f64, 30.0), fgs.cost.plain_ms[4], 1e-9);
    var total_rows: usize = 0;
    for (final_rows) |w| total_rows += w;
    try std.testing.expect(total_rows > 4);
}

test "mistral5 costPolicyForTp covers STQ PAIR1, Raw MXFP4, and Ragged MXFP4 across TP1/TP2/TP4" {
    const t = std.testing;
    const device = @import("sushi_device");
    const nax = device.withProfile(device.Profile.from("applegpu_g17s", .{ .major = 26, .minor = 4 }, false));
    defer nax.end();

    var m5_cfg = std.mem.zeroes(M5Config);
    m5_cfg.dim = 5632;
    m5_cfg.moe.expert_hidden_dim = 7168;
    var cfg: Config = .{ .model_type = "mistral_large5" };

    // Flash STQ PAIR1
    m5_cfg.pack = .{ .expert_format = .pair1 };
    M5Config.set(&cfg, m5_cfg);
    const stq_tp2 = costPolicyForTp(&cfg, .tp2);
    try t.expectEqual(@as(usize, 4), stq_tp2.resident.cliff_rows);
    try t.expectEqual(@as(usize, 32), stq_tp2.resident.cliff_rows_2);
    try t.expectEqual(@as(usize, 34), stq_tp2.resident.rdma_zero_credit_max_rows);

    // Flash Raw MXFP4 (Bank.dense)
    m5_cfg.pack = null;
    M5Config.set(&cfg, m5_cfg);
    const dense_tp2 = costPolicyForTp(&cfg, .tp2);
    try t.expectEqual(@as(usize, 15), dense_tp2.resident.cliff_rows);
    try t.expectEqual(@as(usize, 32), dense_tp2.resident.cliff_rows_2);
    try t.expectEqual(@as(usize, 34), dense_tp2.resident.rdma_zero_credit_max_rows);

    // Flash Lossless Ragged MXFP4 (Bank.ragged)
    m5_cfg.pack = .{ .expert_format = .mxfp4 };
    M5Config.set(&cfg, m5_cfg);
    const ragged_tp2 = costPolicyForTp(&cfg, .tp2);
    try t.expectEqual(@as(usize, 24), ragged_tp2.resident.cliff_rows);
    try t.expectEqual(@as(usize, 32), ragged_tp2.resident.cliff_rows_2);
    try t.expectEqual(@as(usize, 34), ragged_tp2.resident.rdma_zero_credit_max_rows);

    // Nano Lossless Ragged MXFP4 (dim <= 4096)
    m5_cfg.dim = 3072;
    m5_cfg.moe.expert_hidden_dim = 4096;
    M5Config.set(&cfg, m5_cfg);
    const nano_ragged_tp2 = costPolicyForTp(&cfg, .tp2);
    try t.expectEqual(@as(usize, 24), nano_ragged_tp2.resident.cliff_rows);
    try t.expectEqual(@as(usize, 32), nano_ragged_tp2.resident.cliff_rows_2);
    try t.expectEqual(@as(usize, 64), nano_ragged_tp2.resident.rdma_zero_credit_max_rows);
}
