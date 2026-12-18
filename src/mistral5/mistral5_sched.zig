//! Joined plain decode and variable-width grouped MTP with independent GDP and DSA caches.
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
    .rows = model.max_group_rows,
    .why = "Mistral 5 batched decode joins up to 32 rows across 16 slots",
};
pub const joined_rows_min = GroupTraits.joined_rows_min;

pub fn coolerRows(config: *const Config) sched.CoolerRows {
    return sched.joinedCoolerRows(.{
        .expert_resident = !@import("mistral5_load.zig").isStreamingActive(config),
        .experts = if (config.mistral5) |*c| c.moe.num_experts else 0,
        .top_k = if (config.mistral5) |*c| c.moe.top_k else 0,
        .cache_slots = config.expert_cache_slots,
        .on_engine = true,
        .override = row_cap_override,
        .streamed_why = "expert cache too small for joined decode",
        .mlx_why = "Mistral 5 requires Cooler",
    });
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
        return coolerRows(&xfm.config).rows;
    }

    pub fn plainRowsCap(_: Model) usize {
        return max_concurrent_slots;
    }

    pub fn draftBlockLen(_: Model) usize {
        return mtp.depth;
    }

    pub fn groupFitsCap(_: Model, cap: usize, n: usize) bool {
        return n <= max_concurrent_slots and cap >= 2 * n;
    }

    pub fn groupEligible(gen: *const Generator) bool {
        return gen.drafter_on and !gen.done and !gen.spec_disabled_runtime and !gen.samplesSync() and
            gen.sampling.constraint == null and gen.sampling.think_bound == null and gen.sampling.call_force == null;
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
        const spec_commit = @import("../spec_commit.zig");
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
            if (gen.drafter_copy and !gen.opts.lookup_disabled and (gen.drafter_diag == .off or gen.drafter_diag == .log) and
                gen.prompt_ids_owned.len + gen.generated_ids.items.len >= @import("../mtp_lookup.zig").NGRAM - 1)
            {
                const idx = try gen.ensureLookupIndex(allocator);
                const res = group_policy.probeGroupCopy(idx, gen.next_token_id, &gen.drafter_copy_backoff, .{
                    .verify_rows_cap = @min(room, mtp.max_rows, gen.drafter_copy_rows orelse mtp.max_rows, gen.drafter_policy.range.max_rows),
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
                const stochastic = drafter.Hooks.stochasticDraftEnabled() and spec_commit.stochasticSpecEligible(gen.sampling);
                if (stochastic) {
                    var timer = Stopwatch.init(sch.io);
                    const root = gen.sampling.draw_root orelse try generate.drawRoot(sch.io, gen.sampling.seed);
                    const key = root ^ ((@as(u64, gen.drafter_stats.rounds) +% 1) *% 0x94D0_49BB_1331_11EB);
                    scope.blocks[d] = try drafter.Hooks.draftMeasuredSampled(xfm, ctx, gen.next_token_id, width, gen.sampling, key, gen.sampling.draw, null);
                    scope.draft_ns += timer.read();
                } else {
                    if (req.cache.pos != ctx.cache.step or req.verify != null) return error.Mistral5CachePositionMismatch;
                    scope.blocks[d] = .{ .allocator = m.allocator, .ids = &.{}, .conf = &.{} };
                    greedy_reqs[greedy_n] = req;
                    greedy_ids[greedy_n] = gen.next_token_id;
                    greedy_limits[greedy_n] = width;
                    greedy_d[greedy_n] = d;
                    greedy_n += 1;
                }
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

pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const m = model.of(xfm) catch return null;
    const r = if (slot.request) |*req| req.as(.mistral5) orelse return null else &m.own;
    return .{ .rec = @import("../arch/prefix.zig").recurrent("mistral5", r), .log_tag = "[mistral5-prefix]" };
}

test "mistral5 joined decode resident and streamed row limits" {
    const fixtures = @import("mistral5_fixtures.zig");
    const matrix = @import("sushi_exl3").device.forceMatrix(true);
    defer matrix.end();
    for ([_][]const u8{ fixtures.config, fixtures.flash_config }, [_][]const u8{ "mistral5", "mistral_large5" }) |json, name| {
        const c = try @import("mistral5_config.zig").Config.parseParamsJson(std.testing.allocator, json);
        var config: Config = .{ .model_type = name, .mistral5 = c };
        try std.testing.expect(sched.batches(&config));
        try std.testing.expectEqual(16, sched.staticRowCap(&config).?);
        try std.testing.expectEqual(16, sched.rowCap(&config).?);
        try std.testing.expect(!sched.facts(&config).pads_batch);
        try std.testing.expectEqual(32, coolerRows(&config).rows);
        config.expert_streaming = true;
        config.expert_cache_slots = 2;
        try std.testing.expectEqual(1, coolerRows(&config).rows);
        config.expert_cache_slots = 128;
        try std.testing.expectEqual(sched.streamedRowsCap(c.moe.num_experts, c.moe.top_k, 128, 32), coolerRows(&config).rows);
        config.expert_resident = true;
        try std.testing.expectEqual(32, coolerRows(&config).rows);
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
        try std.testing.expectEqual(@min(16, coolerRows(&xfm.config).rows), rowCap(&xfm.config).?);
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
