//! Packed text prefill, joined plain decode and variable-width grouped MTP with independent GDP and DSA caches.
const builtin = @import("builtin");
const group_sched = @import("../group_sched.zig");
const group_policy = @import("../group_spec_policy.zig");
const state = @import("mistral5_state.zig");
const mtp = @import("mistral5_mtp.zig");
const drafter = @import("mistral5_drafter.zig");
const generate = @import("../generate.zig");
const Generator = generate.Generator;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Stopwatch = @import("../io_util.zig").Stopwatch;
const max_rows = group_policy.max_rows;
pub const max_concurrent_slots = model.max_batch;
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../mlx.zig");
const ForwardCtx = @import("../trunk.zig").ForwardCtx;
const model = @import("mistral5_model.zig");
const Config = @import("../model.zig").ModelConfig;
const sched = @import("../arch/sched.zig");
const expectError = @import("../test_expect.zig").expectError;
const Slot = @import("../scheduler.zig").Slot;
const Trunk = @import("../trunk.zig").Trunk;

pub fn initRequest(_: std.mem.Allocator, config: *const Config) !?model.Request {
    const c = config.mistral5 orelse return error.Mistral5ConfigMissing;
    return .{
        .spec = @import("mistral5_state.zig").Spec.fromConfig(&c),
        .dim = c.dim,
        .limit = c.max_pos,
        .mtp_enabled = config.stream_mtp_head and c.mtp != null,
    };
}

pub fn checkKvQuant(kv: @import("../kv_quant_config.zig").KVQuantConfig) !void {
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
        .experts = if (config.mistral5) |*c| c.moe.num_experts else 0,
        .top_k = if (config.mistral5) |*c| c.moe.top_k else 0,
        .cache_slots = config.expert_cache_slots,
        .on_engine = true,
        .override = row_cap_override,
        .streamed_why = "expert cache too small for joined decode",
        .mlx_why = "Mistral 5 requires Cooler",
    });
    if (resident and @import("sushi_exl3").kernels.gemmNaxOn()) result.rows = row_cap_override.rows;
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

pub fn packedPrefillEligible(slot: *const Slot) bool {
    const xfm = @import("../arch/handle.zig").trunk(slot.model.handle orelse return false);
    if (slot.full_prompt.len == 0 or slot.full_prompt.len > packedMaxTokens(xfm)) return false;
    if (slot.cancelled.load(.acquire) or slot.cached_tokens != 0 or slot.cache.step != 0) return false;
    if (slot.vision_embeddings != null or slot.deferred_media != null or slot.media_start != null or
        slot.media_chain.len != 0 or slot.mrope.pos != null or slot.top_logprobs != null or slot.dflash != null) return false;
    if (slot.enable_mtp) if (slot.mtp) |head| if (!head.usesDrafterRounds()) return false;
    if (slot.prefillDriver()) |sp| if (sp.lookup != null or sp.job != null or sp.hot_matched != 0) return false;
    const req = &(slot.request orelse return false);
    return req.member == .mistral5 and req.member.mistral5.verify == null;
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
        const r = ctx.arch_ctx.mistral5.request orelse return error.Mistral5NoRequest;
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

pub fn tickClass(slot: *const Slot) sched.TickClass {
    if (slot.state != .decoding or slot.top_logprobs != null) return .none;
    if (slot.sampling.call_force) |cf| if (cf.pending()) return .none;
    return group_sched.drafterTickClass(slot, modelBatches);
}

pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    if (xfm.arch_state.mistral5.model == null) return false;
    const r = ctx.arch_ctx.mistral5.request orelse return false;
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
pub fn plainGreedyBatchEligible(m: *const model.Model, batch: []const *Slot) ?struct { suppress: ?mlx.mlx_array } {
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

pub fn slotCopyEligible(gen: *const Generator, stream_exact: bool, layout_exact: bool) bool {
    if (!layout_exact or !gen.drafter_copy or gen.opts.lookup_disabled) return false;
    if (gen.drafter_diag != .off and gen.drafter_diag != .log) return false;
    if (drafter.rounds.drafterFixedRows(gen.sampling, gen.drafter_policy.range, stream_exact, layout_exact) != null) return false;
    return gen.prompt_ids_owned.len + gen.generated_ids.items.len >= @import("../mtp_lookup.zig").NGRAM - 1;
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
        return xfm.arch_state.mistral5.model;
    }

    pub fn groupSched(xfm: *Trunk) *group_policy.GroupSchedState {
        return &xfm.arch_state.mistral5.group_sched;
    }

    pub fn requestOf(ctx: *const ForwardCtx) ?Request {
        return ctx.arch_ctx.mistral5.request;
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
        pub fn idsFor(self: *const DraftScope, d: usize) []const u32 {
            return if (self.isCopy(d)) self.copies[d][0..self.copy_len[d]] else self.blocks[d].ids;
        }
        pub fn confFor(self: *const DraftScope, d: usize) []const f32 {
            return if (self.isCopy(d)) &.{} else self.blocks[d].conf;
        }
    };

    pub fn draftGroupWithCopy(
        sch: *Scheduler,
        allocator: std.mem.Allocator,
        xfm: *Trunk,
        m: Model,
        _: *group_policy.GroupSchedState,
        batch: []const *Slot,
        ctxs: []const *ForwardCtx,
        reqs: []const Request,
        wants: []const bool,
        cap: usize,
        copy_only: bool,
        scope: *DraftScope,
    ) !?group_policy.PlainReason {
        const n = batch.len;
        const copy_arm = drafter.Hooks.copyArm(xfm);
        const layout_exact = copy_arm != null;
        const stream_exact = mlx.engine.isStream(m.s) and layout_exact;
        var greedy_reqs: [model.max_batch]*model.Request = undefined;
        var greedy_ids: [model.max_batch]u32 = undefined;
        var greedy_limits: [model.max_batch]usize = undefined;
        var greedy_d: [model.max_batch]usize = undefined;
        var greedy_n: usize = 0;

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
                }
            }
            if (!scope.isCopy(d)) {
                if (copy_only) continue;
                const width: u32 = @intCast(@min(limit, cap / n - 1));
                if (req.cache.pos != ctx.cache.step or req.verify != null) return error.Mistral5CachePositionMismatch;
                scope.blocks[d] = .{ .allocator = m.allocator, .ids = &.{}, .conf = &.{} };
                greedy_reqs[greedy_n] = req;
                greedy_ids[greedy_n] = gen.next_token_id;
                greedy_limits[greedy_n] = width;
                greedy_d[greedy_n] = d;
                greedy_n += 1;
            }
            scope.slot_draft_idx[i] = d;
            scope.n_drafting += 1;
        }
        if (greedy_n > 0) {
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
                for (0..chunk) |j| scope.blocks[greedy_d[offset + j]] = out[offset + j];
                offset += chunk;
            }
            scope.draft_ns += timer.read();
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
        desired_rows: []const usize,
        perm: []usize,
        final_rows: []usize,
    ) group_sched.FinalizeWidthsDecision {
        return group_sched.finalizeTemplateWidths(gs, n, cap, any_forced, false, &.{}, min_rows_slot, max_rows_slot, prob_slices, desired_rows, perm, final_rows, null);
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
        _: *const DraftScope,
        rollback_reset: *bool,
        views: []api.Arr,
    ) !api.Arr {
        var groups: [model.max_batch]model.GroupSpec = undefined;
        for (perm, 0..) |orig, k| groups[k] = .{ .req = reqs[orig], .ids = ids[orig] };
        const prev = mlx.engine.setPassPhase(.{ .kind = .mtp_verify, .active_slots = @intCast(reqs.len), .total_rows = @intCast(total), .verify_rows = @intCast(total) });
        defer _ = mlx.engine.setPassPhase(prev);
        rollback_reset.* = true;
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
    if (hidden_rows) |out| out.* = null;
    if (ctxs.len != batch.len or ctxs.len != next_tokens.len or ctxs.len > max_concurrent_slots) return error.InvalidMistral5Input;
    const m = try model.of(xfm);
    const scope = api.enter(m.s);
    defer scope.end();
    GroupTraits.groupSched(xfm).ensure(GroupTraits.cost_policy, !@import("mistral5_load.zig").isStreamingActive(&xfm.config));
    return group_rt.batchedForward(sch, allocator, xfm, batch, next_tokens, ctxs, rope_offsets, arm, hidden_rows);
}

pub fn facts(_: *const Config) sched.Facts {
    return .{ .bills_checkpoints = true, .caps_ssm_checkpoints = true };
}

pub fn prepareCommit(slot: *Slot) !void {
    const h = slot.model.handle orelse return;
    const m = model.of(@import("../arch/handle.zig").trunk(h)) catch return;
    const r = if (slot.request) |*req| req.as(.mistral5) orelse &m.own else &m.own;
    m.bindSidecarSlot(@intFromPtr(&slot.cache), r.offload_slot, r.cache.pos);
}

pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const m = model.of(xfm) catch return null;
    const r = if (slot.request) |*req| req.as(.mistral5) orelse return null else &m.own;
    r.last_kvp_restored_entry = 0;
    m.bindRestore(@intFromPtr(&slot.cache), r);
    return .{ .rec = @import("../arch/prefix.zig").recurrent("mistral5", r), .log_tag = "[mistral5-prefix]" };
}

pub fn restoreResume(slot: *Slot, xfm: *Trunk) void {
    const m = model.of(xfm) catch return;
    const r = if (slot.request) |*req| req.as(.mistral5) orelse return else &m.own;
    m.bindRestore(@intFromPtr(&slot.cache), r);
}

pub fn restoreEnd(slot: *Slot, xfm: *Trunk) void {
    const m = model.of(xfm) catch return;
    const r = if (slot.request) |*req| req.as(.mistral5) orelse &m.own else &m.own;
    const key = @intFromPtr(&slot.cache);
    if (m.restoreBinding(key)) |binding| {
        // The scheduler verifies the sidecar after ending the request's restore scope.
        const id = r.last_kvp_restored_entry;
        binding.* = if (id == 0) .{} else .{ .cache_key = key, .entry_id = id };
    }
    r.last_kvp_restored_entry = 0;
}

test "mistral5 joined decode resident and streamed row limits" {
    const fixtures = @import("mistral5_fixtures.zig");
    const matrix = @import("sushi_exl3").device.forceMatrix(true);
    defer matrix.end();
    for ([_][]const u8{ fixtures.config, fixtures.flash_config }, [_][]const u8{ "mistral5", "mistral_large5" }) |json, name| {
        const c = try @import("mistral5_config.zig").Config.parseParamsJson(std.testing.allocator, json);
        var config: Config = .{ .model_type = name, .mistral5 = c };
        try std.testing.expect(sched.batches(&config));
        try std.testing.expectEqual(64, sched.staticRowCap(&config).?);
        try std.testing.expectEqual(64, sched.rowCap(&config).?);
        try std.testing.expect(!sched.facts(&config).pads_batch);
        try std.testing.expectEqual(128, coolerRows(&config).rows);
        var buf: [128]u8 = undefined;
        try std.testing.expectEqualStrings("[cooler] one forward carries 64 rows", sched.coolerRowsLine(&buf, &config).?);
        config.expert_streaming = true;
        config.expert_cache_slots = 2;
        try std.testing.expectEqual(1, coolerRows(&config).rows);
        config.expert_cache_slots = 128;
        try std.testing.expectEqual(sched.streamedRowsCap(c.moe.num_experts, c.moe.top_k, 128, sched.hwJoinedRowsMax()), coolerRows(&config).rows);
        config.expert_resident = true;
        try std.testing.expectEqual(128, coolerRows(&config).rows);
        const simd = @import("sushi_exl3").device.forceMatrix(false);
        defer simd.end();
        try std.testing.expectEqual(16, coolerRows(&config).rows);
        try std.testing.expectEqual(16, sched.rowCap(&config).?);
    }
}

test "mistral5 joined decode eligibility and per-slot cache positions" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.config = .{ .model_type = "mistral5", .mistral5 = try @import("mistral5_config.zig").Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config) };
    defer xfm.config.mistral5.?.deinit(std.testing.allocator);
    var loaded: @import("../model_registry.zig").LoadedModel = undefined;
    loaded.config = &xfm.config;
    xfm.arch = .mistral5;
    loaded.handle = @import("../arch/handle.zig").handleOf(&xfm);
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &loaded);
    slot.ctx.cache = &slot.cache;
    var r: model.Request = .{ .limit = 32 };
    slot.ctx.arch_ctx.mistral5.request = &r;
    const group = [_]*ForwardCtx{&slot.ctx};
    try std.testing.expect(!modelBatches(&xfm));
    try std.testing.expect(batchArm(&xfm, &group) == null);
    var m: model.Model = undefined;
    xfm.arch_state.mistral5.model = &m;
    for ([_]bool{ false, true }) |stream| {
        xfm.config.expert_streaming = stream;
        xfm.config.expert_cache_slots = 128;
        try std.testing.expect(modelBatches(&xfm));
        try std.testing.expect(!padsBatch(&xfm.config));
        try std.testing.expectEqual(@min(64, coolerRows(&xfm.config).rows), rowCap(&xfm.config).?);
        slot.state = .decoding;
        slot.legacy_gen = null;
        slot.enable_mtp = false;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot));
        slot.enable_mtp = true;
        slot.legacy_gen = Generator.initForTest(&xfm, slot.ctx, &.{}, std.testing.io);
        slot.legacy_gen.?.drafter_on = true;
        slot.legacy_gen.?.done = true;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot));
        slot.legacy_gen.?.done = false;
        try std.testing.expectEqual(sched.TickClass.rows_company, sched.tickClass(&slot));
        const policy = @import("../sched_policy.zig");
        try std.testing.expectEqual(policy.TickBucket.rows, policy.bucketOf(.spec_active, tickClass(&slot), .{}));
        try std.testing.expectEqual(policy.TickBucket.batch, policy.bucketOf(.ok, .none, .{}));
        slot.sampling.presence_penalty = 1;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot));
        slot.sampling.presence_penalty = 0;
        slot.state = .finished;
        try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot));
        r.cache.pos = 0;
        slot.cache.step = 0;
        try std.testing.expect(batchArm(&xfm, &group) == null);
        r.cache.pos = 5;
        try std.testing.expect(batchArm(&xfm, &group) == null);
        slot.cache.step = 5;
        const arm = batchArm(&xfm, &group).?;
        try std.testing.expect(!arm.moe_positions and !arm.advances_offset);
        try r.beginVerify(&.{1});
        try std.testing.expect(batchArm(&xfm, &group) == null);
        r.abortVerify();
    }
    xfm.config.expert_cache_slots = 2;
    slot.state = .decoding;
    try std.testing.expect(!batches(&xfm.config) and rowCap(&xfm.config) == null);
    try std.testing.expect(batchArm(&xfm, &.{}) == null);
    try std.testing.expect(batchArm(&xfm, &.{ &slot.ctx, &slot.ctx }) == null);
    try std.testing.expectEqual(sched.TickClass.none, tickClass(&slot));
}

test "mistral5 grouped costs and deferred observations belong to the loaded model" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    const st = &xfm.arch_state.mistral5;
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
    try expectError(error.PackedPrefillUnsupported, sched.forwardPrefillRows(&xfm, &.{}, &.{}, &.{}));
}

test "mistral5 joined draft budget stays independent of plain slots" {
    var m: model.Model = undefined;
    const matrix = @import("sushi_exl3").device.forceMatrix(true);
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

    var slots: [9]Slot = undefined;
    var ptrs: [9]*Slot = undefined;
    for (&slots, 0..) |*s, i| {
        s.* = Slot.initForTest(std.testing.io, std.testing.allocator, &loaded);
        s.ctx.cache = &s.cache;
        s.legacy_gen = Generator.initForTest(&xfm, s.ctx, &.{}, std.testing.io);
        s.legacy_gen.?.sampling = .{ .temperature = 0.0 };
        ptrs[i] = s;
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
    slots[0].top_logprobs = 5;
    try std.testing.expect(plainGreedyBatchEligible(&m, ptrs[0..2]) == null);
    slots[0].top_logprobs = null;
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
