const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const glm5_state = @import("glm5_state.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const mtp_lookup = @import("../mtp_lookup.zig");
const round_cost = @import("../round_cost.zig");
const dflash_policy = @import("../dflash_policy.zig");
const dflash_native = @import("glm5_dflash.zig");
const Trunk = trunk_mod.Trunk;
const Tokenizer = tokenizer_mod.Tokenizer;
const SSMCheckpoint = trunk_mod.SSMCheckpoint;
const glm5_forward = @import("glm5_forward.zig");
const glm5_prefix = @import("glm5_prefix.zig");
const kv_disk_cache_mod = @import("../kv_disk_cache.zig");
const KVCache = trunk_mod.KVCache;
const testing = std.testing;
const expectError = @import("../test_expect.zig").expectError;
const mtp_plan = @import("../mtp_plan.zig");
const AdaptiveWidthState = mtp_plan.AdaptiveWidthState;
const ThoughtPoint = mtp_plan.ThoughtPoint;
const draftsRefused = mtp_plan.draftsRefused;
const mtpRefusal = mtp_plan.mtpRefusal;
const mtpUnsupported = mtp_plan.mtpUnsupported;
const specDecodeUnsupported = mtp_plan.specDecodeUnsupported;
const prefill_plan = @import("../prefill_plan.zig");
const SSM_SNAPSHOT_BACKOFF = prefill_plan.SSM_SNAPSHOT_BACKOFF;
const nextChunkEnd = prefill_plan.nextChunkEnd;
const ssmSnapshotBackoff = prefill_plan.ssmSnapshotBackoff;
const sampler = @import("../sampler.zig");
const SamplingParams = sampler.SamplingParams;
const decode_constraints = @import("../text/decode_constraints.zig");
const prefill_job = @import("../prefill_job.zig");
const spec_types = @import("../spec_types.zig");
const generate = @import("../generate.zig");
const CallForce = decode_constraints.CallForce;
const Generator = generate.Generator;
const dflash_mod = @import("../dflash.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const DrafterStepResult = Generator.DrafterStepResult;
const ForwardCtx = trunk_mod.ForwardCtx;
const isEosId = spec_types.isEosId;
const tokenStops = generate.tokenStops;

/// `nextChunkEnd` for a GLM prefill, whose checkpoint grid must be hit exactly: the tail merge never
/// absorbs a grid point.
pub fn glmChunkEnd(pos: usize, prefix_len: usize, default_chunk: usize, grid: usize, offset: usize, adaptive_width: bool) usize {
    // Grid 0 = no checkpoints for this request (prefix cache off, or admission shed them all).
    if (grid == 0) return nextChunkEnd(pos, prefix_len, default_chunk, false, 0, offset, adaptive_width);
    const next_grid = ((pos + offset) / grid + 1) * grid - offset;
    return @min(nextChunkEnd(pos, prefix_len, default_chunk, true, grid, offset, adaptive_width), next_grid);
}

/// GLM restores only on an IndexPool boundary, so its prompt-end snapshot backs off up to 3
/// more tokens to land on an absolute multiple of 4.
pub fn glmSnapshotBackoff(backoff: usize, offset: usize, prefix_len: usize) usize {
    if (backoff >= prefix_len) return backoff;
    return @min(backoff + (offset + prefix_len - backoff) % glm5_prefix.pool_size, prefix_len);
}

/// What a GLM prefill captures: the grid points inside `(offset, loop end]`, then one checkpoint at the
/// loop's end. Admission's bill and the prefill loop both read it.
pub const GlmCaptureSchedule = struct {
    /// Tail tokens held back from the chunk loop for the final span.
    backoff: usize,
    /// Checkpoints taken over the request.
    events: u32,
    /// Most held at once: one past the cap before each thin.
    peak: u32,
    /// Absolute position of the newest checkpoint, 0 = none.
    newest: usize,
};

/// The GLM prefill's capture schedule for a tail of `tail_len` tokens starting at absolute `offset`;
/// `cap` 0 thins nothing.
pub fn glmCaptureSchedule(grid: usize, cap: u32, offset: usize, tail_len: usize) GlmCaptureSchedule {
    var out: GlmCaptureSchedule = .{ .backoff = 0, .events = 0, .peak = 0, .newest = 0 };
    if (tail_len <= 1) return out;
    const prefix_len = tail_len - 1;
    out.backoff = glmSnapshotBackoff(ssmSnapshotBackoff(true, prefix_len, offset > 0), offset, prefix_len);
    const loop_end = prefix_len - out.backoff;
    if (loop_end == 0) return out;
    const end = offset + loop_end;
    var events: usize = end / grid - offset / grid;
    out.newest = end / grid * grid;
    // A grid point at the loop's end is already captured by the chunk loop.
    if (end % grid != 0) {
        events += 1;
        out.newest = end;
    }
    out.events = @intCast(@min(events, std.math.maxInt(u32)));
    out.peak = if (cap > 0) @min(out.events, cap + 1) else out.events;
    return out;
}

/// GLM restores only on an IndexPool boundary; every other arch at any checkpoint position.
pub fn restorableCheckpoint(glm: ?*glm5_forward.Request, pos: usize) bool {
    return glm == null or pos % glm5_prefix.pool_size == 0;
}

pub const DFLASH_GATE_WARMUP = dflash_policy.DFLASH_GATE_WARMUP;
pub const DFLASH_GATE_MARGIN = dflash_policy.DFLASH_GATE_MARGIN;
pub const dflashBreakEvenAccepted = dflash_policy.dflashBreakEvenAccepted;
pub const dflashGateShouldDisable = dflash_policy.dflashGateShouldDisable;
pub const DflashGateWindow = dflash_policy.DflashGateWindow;
pub const dflashSerialPrice = dflash_policy.dflashSerialPrice;

pub const glmDflashEligible = @import("glm5_drafter.zig").glmDflashEligible;

/// A verbatim-copy round: `pending` and the context's next three tokens as a chain, when the copy
/// agrees back `mtp_lookup.STRONG_SUFFIX` tokens and the budget holds the whole chain.
pub fn glmLookupProposal(got: ?mtp_lookup.Match, pending: u32, budget: u32) ?@import("glm5_dflash.zig").Proposal {
    const drafts = glm_lookup_drafts;
    const m = got orelse return null;
    if (m.suffix < mtp_lookup.STRONG_SUFFIX or m.draft.len < drafts or budget <= drafts) return null;
    var chain = @import("glm5_dflash.zig").Proposal{ .count = drafts + 1 };
    chain.tokens[0] = pending;
    chain.parents[0] = -1;
    for (m.draft[0..drafts], 1..) |token, row| {
        chain.tokens[row] = token;
        chain.parents[row] = @intCast(row - 1);
    }
    return chain;
}

/// Takes the verifier's MLA capacity right after prefill, inside the request's admission bill: no
/// round grows a buffer, and a later admission already sees the capacity as live memory.
pub const GlmSpecWindow = generate.SpecWindow;

pub fn reserveGlmDflash(config: *const model_mod.ModelConfig, ctx: ForwardCtx, assistant: *const dflash_mod.DflashCtx, max_tokens: u32, s: mlx.mlx_stream) !void {
    return @import("glm5_drafter.zig").reserveNative(config, ctx, &assistant.cache, max_tokens, s);
}

/// The cumulative round phases of a native GLM DFlash2 run, one `[spec-stats]` line.
pub fn logNativeRoundStats(self: *const Generator, req: u64) void {
    const attempts: f64 = @floatFromInt(self.dflash_state.attempted);
    const r = self.native_dflash.round;
    const plain_ticks: f64 = @floatFromInt(@max(self.native_dflash.plain.ticks, 1));
    log.info("  [spec-stats] glm_round_ms draft={d:.2} verify={d:.2} replay={d:.2} commit={d:.2} lookup={d}/{d} plain={d} serial_ms={d:.2} plain_ms verify={d:.2} replay={d:.2} commit={d:.2} req={d}\n", .{
        @as(f64, @floatFromInt(r.draft_ns)) / attempts / 1e6,
        @as(f64, @floatFromInt(r.verify_ns)) / attempts / 1e6,
        @as(f64, @floatFromInt(r.replay_ns)) / attempts / 1e6,
        @as(f64, @floatFromInt(r.commit_ns)) / attempts / 1e6,
        self.native_dflash.lookup.rounds,
        self.native_dflash.lookup.landed,
        self.native_dflash.plain.ticks,
        self.native_dflash.gate.serial_ms orelse 0.0,
        @as(f64, @floatFromInt(self.native_dflash.plain.verify_ns)) / plain_ticks / 1e6,
        @as(f64, @floatFromInt(self.native_dflash.plain.replay_ns)) / plain_ticks / 1e6,
        @as(f64, @floatFromInt(self.native_dflash.plain.commit_ns)) / plain_ticks / 1e6,
        req,
    });
}

/// GLM's chunk grid: absolute multiples of its widest prefill chunk. A narrower chunk divides
/// it and `nextChunkEnd` ends a chunk on every grid point, so a grid point is a chunk boundary in
/// every request whatever widths it runs. A test seam; serving never changes it.
pub var glm_checkpoint_stride: usize = glm5_forward.prefill_chunk;

/// GLM's restore-point grid: the chunk grid points a checkpoint is captured at (a multiple of it), the
/// same 8192 grid every arch keeps on SSD. A test seam; serving never changes it.
pub var glm_capture_stride: usize = kv_disk_cache_mod.POINT_GRID;

/// DFlash block-drafter step. ONE assistant forward proposes
/// `block_size - 1` drafts, conditioned on the trunk's cached
/// target_layer_ids hiddens (the per-request `dflash_ctx`); the trunk
/// verify over `[t1, drafts...]` follows the standard spec invariant
/// (`cache.step = prompt_len + emitted`, t1 NOT in cache on entry,
/// correction from ORIGINAL `verify_logits[accepted]`).
///
/// Rollback is an offset-only `cache.truncate` — legal because
/// `DflashModel.bind` restricts targets to the pure-KVCache standard
/// path (no SSM, no module-owned state), where a position's K/V depend
/// only on earlier positions (causal) and are identical whether computed
/// in a width-16 verify or any re-forward. No re-forward runs at all:
/// the next round's context comes from slicing THIS round's verify
/// captures to the committed prefix — exactly the reference's
/// `hidden_states[i+1][:, :n_accepted]`.
///
/// Drafts are greedy (argmax over the trunk lm_head on assistant
/// hiddens, anchor row DROPPED — reference `[:, 1:]`); sampled requests
/// use the same one-hot Leviathan acceptance.
pub const GlmSampleContext = struct { generator: *Generator, logits: mlx.mlx_array };

pub fn sampleGlmNode(raw: *anyopaque, row: usize) !u32 {
    const context: *GlmSampleContext = @ptrCast(@alignCast(raw));
    const gen = context.generator;
    var ops = @import("glm5_model.zig").Ops{ .s = gen.xfm.s };
    defer ops.deinit();
    const logits = try ops.slice(context.logits, 1, @intCast(row), @intCast(row + 1));
    const sampled = try sampler.sampleTokenLazy(logits, gen.sampling, gen.xfm.s);
    defer _ = mlx.mlx_array_free(sampled);
    try mlx.check(mlx.mlx_array_eval(sampled));
    var token: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&token, sampled));
    gen.sampling.draw +%= 1;
    return @intCast(token);
}

pub fn sampledGlmDecisions(raw: *anyopaque, verified: *@import("glm5_dflash_model.zig").Verified, budget: usize, eos: []const u32) !void {
    const gen: *Generator = @ptrCast(@alignCast(raw));
    var context = GlmSampleContext{ .generator = gen, .logits = verified.logits };
    const saved_draw = gen.sampling.draw;
    errdefer gen.sampling.draw = saved_draw;
    _ = try @import("glm5_dflash_tree.zig").sampledTargets(verified.tokens[0..verified.count], verified.parents[0..verified.count], verified.targets[0..verified.count], budget, eos, &context, sampleGlmNode);
}

/// Commits this request's row of a grouped GLM tick (`verifyGroups`, one pending token) and
/// returns the row's logits. A DFlash2 request also appends the row's captures to its
/// assistant context, so its rounds resume when it decodes alone again.
pub fn glmRowCommit(self: *Generator, verified: *const @import("glm5_dflash_model.zig").Verified) !mlx.mlx_array {
    const request = glm5_state.requestOf(&self.ctx) orelse return error.GlmRequestMissing;
    const s = self.xfm.s;
    if (self.native_dflash.enabled) {
        var verification = try verified.prepareCommitConsuming(request, 1, self.eos_token_ids, s);
        defer verification.deinit();
        _ = @import("glm5_dflash.zig").commitVerified(self.dflash.?, &self.dflash_ctx.?, request, &verification, 1, self.eos_token_ids) catch |err| {
            request.failed = true;
            return err;
        };
    } else try @import("glm5_dflash_model.zig").commitPlainRow(verified, request, s);
    self.ctx.cache.step = request.offset;
    var logits = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_array_set(&logits, verified.logits));
    return logits;
}

pub fn nextGlmDflash(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    if (!try glmRoundReady(self)) return null;
    const schedule = @import("glm5_dflash_model.zig").bindDefaultSchedule();
    defer schedule.restore();
    var timer = io_util.Stopwatch.init(self.timer.io);
    const tick = io_util.Stopwatch.init(self.timer.io);
    const action = self.native_dflash.gate.next();
    const lookup = if (self.native_dflash.gate.probing()) null else try glmLookupChain(self, allocator);
    const proposal = lookup orelse switch (action) {
        .round => try glmProposeRound(self),
        .plain => glmPlainProposal(self),
    };
    const draft_ns = timer.read();
    timer.reset();
    const request = glm5_state.requestOf(&self.ctx).?;
    // Batched rows keep every serial row's bits, so sampled decisions read the same logits.
    const group = @import("glm5_dflash_model.zig").Group{ .request = request, .tokens = proposal.tokens[0..proposal.count], .parents = proposal.parents[0..proposal.count] };
    var verified: [1]@import("glm5_dflash_model.zig").Verified = undefined;
    try @import("glm5_dflash_model.zig").verifyGroups(glm5_state.modelOf(self.xfm).?, &.{group}, self.dflash.?.config.target_layer_ids, .affine_rows_ffn, &verified);
    const layerwise = &verified[0];
    defer layerwise.deinit();
    const verify_ns = timer.read();
    const result = try glmRoundEnd(self, allocator, &proposal, layerwise, draft_ns, verify_ns, lookup != null);
    const wall_ms = @as(f64, @floatFromInt(tick.read())) / @as(f64, std.time.ns_per_ms);
    const emitted: u32 = @intCast(result.tokens.len);
    observeGlmGate(self, wall_ms, emitted, proposal.count, lookup != null, result.accepted_tokens);
    return result;
}

pub fn observeGlmGate(self: *Generator, wall_ms: f64, emitted: u32, proposal_count: usize, is_lookup: bool, accepted_tokens: u32) void {
    const epoch_moved = self.epoch_moved;
    self.epoch_moved = false;
    if (is_lookup) {
        self.native_dflash.lookup.rounds += 1;
        self.native_dflash.lookup.landed += accepted_tokens;
        self.native_dflash.gate.observeLookup(emitted);
    } else if (epoch_moved) {
        return;
    } else if (proposal_count == 1) {
        self.native_dflash.gate.observePlain(wall_ms);
    } else {
        self.native_dflash.gate.observeRound(wall_ms, emitted);
    }
}

/// The pending token alone: a plain one-row tick that still commits the assistant's taps, so
/// DFlash2 rounds resume on the next tick.
pub fn glmPlainProposal(self: *const Generator) @import("glm5_dflash.zig").Proposal {
    var one = @import("glm5_dflash.zig").Proposal{ .count = 1 };
    one.tokens[0] = self.next_token_id;
    one.parents[0] = -1;
    return one;
}

/// Drafts a verbatim-copy round takes from the context instead of the assistant: four rows,
/// the widest the native verify overlay reads.
pub const glm_lookup_drafts = 3;

/// The context's continuation after the pending token when the output is copying a long
/// span (`mtp_lookup.STRONG_SUFFIX` tokens of agreement), as a chain in place of the
/// assistant's tree.
pub fn glmLookupChain(self: *Generator, allocator: std.mem.Allocator) !?@import("glm5_dflash.zig").Proposal {
    if (self.opts.lookup_disabled or isEosId(self.next_token_id, self.eos_token_ids)) return null;
    const got = (try self.ensureLookupIndex(allocator)).match(self.next_token_id, glm_lookup_drafts);
    const chain = glmLookupProposal(got, self.next_token_id, self.max_tokens -| self.completion_tokens) orelse return null;
    if (self.native_dflash.lookup.rounds == 0) log.info("[glm-dflash] lookup chain engaged: {d} drafts, suffix {d}\n", .{ glm_lookup_drafts, got.?.suffix });
    return chain;
}

/// A DFlash2 GLM round may run: not done, no stop due.
pub fn glmRoundReady(self: *Generator) !bool {
    if (self.done or try self.checkStop()) return false;
    if (!glmDflashEligible(self.sampling)) return error.SpecDecodeUnsupported;
    if (glm5_state.requestOf(&self.ctx) == null) return error.GlmRequestMissing;
    const target = glm5_state.modelOf(self.xfm).?;
    target.s = self.xfm.s;
    target.suppress_mask = self.xfm.suppress_mask;
    self.dflash.?.s = self.xfm.s;
    return true;
}

/// This request's round draft: as many rows as the policy finds worth their verify, within the flags' bounds.
pub fn glmProposeRound(self: *Generator) !@import("glm5_dflash.zig").Proposal {
    const costs = dflash_native.ladder();
    const min = dflash_mod.drafter_min_depth orelse dflash_native.MIN_ROWS;
    return dflash_native.proposeRoundAdaptive(self.dflash.?, &self.dflash_ctx.?, glm5_state.modelOf(self.xfm).?, glm5_state.requestOf(&self.ctx).?, self.next_token_id, self.max_tokens - self.completion_tokens, self.eos_token_ids, 4, .{ .min = min, .max = std.math.clamp(dflash_native.USEFUL_ROWS, min, self.dflash_block_size) }, &self.dflash_state.calib, &costs);
}

/// This request's round draft of at most `max_nodes` nodes.
pub fn glmPropose(self: *Generator, max_nodes: usize) !@import("glm5_dflash.zig").Proposal {
    return @import("glm5_dflash.zig").proposeRound(self.dflash.?, &self.dflash_ctx.?, glm5_state.modelOf(self.xfm).?, glm5_state.requestOf(&self.ctx).?, self.next_token_id, max_nodes, self.max_tokens - self.completion_tokens, self.eos_token_ids, 4);
}

/// Samples target decisions (when `sampled`), applies any thought-point round cut, and reconciles
/// `self.sampling.draw` to the exact pre-cut committed prefix so seeded streams match serial decoding.
fn resolveGlmRoundBudget(self: *Generator, layerwise: *@import("glm5_dflash_model.zig").Verified, budget: usize, sampled: bool, anchor_offset: usize) !usize {
    const draw_before = self.sampling.draw;
    errdefer self.sampling.draw = draw_before;
    if (sampled) try sampledGlmDecisions(self, layerwise, budget, self.eos_token_ids);
    // A round that carries the thought's closer ends on the pool position at or below it; the verified targets
    // already fix the path, so the cut commits a prefix of it with the same pending token.
    var round_budget = budget;
    if (self.thought_point != null) {
        const full = try @import("glm5_dflash_tree.zig").accept(layerwise.tokens[0..layerwise.count], layerwise.parents[0..layerwise.count], layerwise.targets[0..layerwise.count], budget, self.eos_token_ids);
        var path: [16]u32 = undefined;
        for (full.rows[0..full.count], path[0..full.count]) |row, *t| t.* = layerwise.tokens[row];
        if (self.thoughtRoundCut(path[0..full.count], anchor_offset)) |keep| {
            round_budget = @min(budget, keep);
            if (sampled) {
                const kept = try @import("glm5_dflash_tree.zig").accept(layerwise.tokens[0..layerwise.count], layerwise.parents[0..layerwise.count], layerwise.targets[0..layerwise.count], round_budget, self.eos_token_ids);
                self.sampling.draw = draw_before +% @as(u64, if (kept.stopped) kept.count -| 1 else kept.count);
            }
        }
    }
    return round_budget;
}

/// Decides (sampled requests draw along the visited path), commits and books a verified
/// round, alone or as one group of a grouped tick.
pub fn glmRoundEnd(self: *Generator, allocator: std.mem.Allocator, proposal: *const @import("glm5_dflash.zig").Proposal, layerwise: *@import("glm5_dflash_model.zig").Verified, draft_ns: u64, verify_ns: u64, lookup: bool) !DrafterStepResult {
    const budget = self.max_tokens - self.completion_tokens;
    const sampled = !sampler.isGreedyTemperature(self.sampling.temperature) and self.sampling.top_k != 1;
    const draw_before = self.sampling.draw;
    errdefer self.sampling.draw = draw_before;
    const request = glm5_state.requestOf(&self.ctx).?;
    const round_budget = try resolveGlmRoundBudget(self, layerwise, budget, sampled, request.offset);
    var round = try @import("glm5_dflash.zig").finishRound(self.timer.io, self.dflash.?, &self.dflash_ctx.?, glm5_state.modelOf(self.xfm).?, request, proposal, layerwise, round_budget, self.eos_token_ids);
    if (sampled) self.sampling.draw = draw_before +% @as(u64, if (round.stopped) round.count -| 1 else round.count);
    round.draft_ns = draft_ns;
    round.verify_ns = verify_ns;
    if (!lookup and proposal.count > 1) self.dflash_state.calib.observeTree(&proposal.conf, &proposal.parents, proposal.count, round.rows[0..round.count]);
    // Accepted share of the tree's depth: a fork can land one draft, a chain two.
    var depth: [16]u32 = @splat(0);
    var deepest: u32 = 0;
    for (proposal.parents[1..proposal.count], 1..) |parent, row| {
        depth[row] = depth[@intCast(parent)] + 1;
        deepest = @max(deepest, depth[row]);
    }
    if (deepest > 0 and !lookup) {
        const rate: f32 = @as(f32, @floatFromInt(round.accepted_drafts)) / @as(f32, @floatFromInt(deepest));
        self.native_dflash.draft_rate = 0.7 * self.native_dflash.draft_rate + 0.3 * rate;
    }
    var emitted = round.count;
    for (round.tokens[1..round.count], 1..) |token, i| {
        if (tokenStops(token, self.eos_token_ids, &self.consecutive_pad)) {
            if (!isEosId(token, self.eos_token_ids)) emitted = i;
            self.endTurnOn(token);
            break;
        }
    }
    const tokens = try allocator.dupe(u32, round.tokens[0..emitted]);
    errdefer allocator.free(tokens);
    try self.generated_ids.appendSlice(allocator, tokens);
    self.advanceStep(@intCast(tokens.len));
    self.ctx.cache.step = request.offset;
    self.next_token_id = round.pending orelse tokens[tokens.len - 1];
    if (round.verified_rows > 1) {
        self.dflash_state.attempted += 1;
        self.dflash_state.accepted_tokens += round.accepted_drafts;
        self.dflash_state.round_width = @intCast(round.verified_rows - 1);
        self.native_dflash.round.drafted += round.verified_rows - 1;
        self.native_dflash.round.draft_ns += round.draft_ns;
        self.native_dflash.round.verify_ns += round.verify_ns;
        self.native_dflash.round.replay_ns += round.replay_ns;
        self.native_dflash.round.commit_ns += round.commit_ns;
    } else if (!lookup) {
        self.native_dflash.plain.ticks += 1;
        self.native_dflash.plain.verify_ns += round.verify_ns;
        self.native_dflash.plain.replay_ns += round.replay_ns;
        self.native_dflash.plain.commit_ns += round.commit_ns;
    }
    if (round.stopped) {
        self.done = true;
        self.finish_reason = "stop";
    }
    self.thoughtPointTake();
    return .{ .tokens = tokens, .accepted_tokens = @intCast(round.accepted_drafts) };
}

test "a repeat or presence penalty keeps DFlash and the drafter off and samples on the synchronous path" {
    try testing.expect(specDecodeUnsupported(.{ .presence_penalty = 0.5 }));
    try testing.expect(specDecodeUnsupported(.{ .repeat_penalty = 1.1 }));
    try testing.expect(draftsRefused(.{ .presence_penalty = 0.5 }));
    try testing.expect(!draftsRefused(.{}));
    var g: Generator = undefined;
    g.top_logprobs = null;
    g.sampling = .{ .presence_penalty = 0.5 };
    try testing.expect(g.samplesSync());
    g.sampling = .{ .repeat_penalty = 1.2 };
    try testing.expect(g.samplesSync());
    g.sampling = .{};
    try testing.expect(!g.samplesSync());
    g.top_logprobs = 0;
    try testing.expect(g.samplesSync());
}

test "a penalty keeps DFlash and the drafter off but not MTP" {
    try testing.expect(!mtpUnsupported(.{ .presence_penalty = 1.5 }));
    try testing.expect(!mtpUnsupported(.{ .repeat_penalty = 1.1, .presence_penalty = 0.5 }));
    var cf = CallForce{ .forced = &.{1}, .call_at = 0, .closer_id = null, .phase = .answer, .last = 0 };
    try testing.expect(mtpUnsupported(.{ .call_force = &cf, .presence_penalty = 1.5 }));
    try testing.expect(specDecodeUnsupported(.{ .presence_penalty = 1.5 }));
    try testing.expect(mtpRefusal(.{ .presence_penalty = 1.5 }) == null);
    try testing.expectEqualStrings("forced tool call", mtpRefusal(.{ .call_force = &cf }).?);
}

test "Generator.dflashGateShouldDisable: a serial price decides by ms per token, the ladder break-even decides without one" {
    const w = DFLASH_GATE_WARMUP;
    const round_ms: f64 = 30.6; // a 4-row round, Sushi-2.6bpw M5 Max
    // Never decided before the warmup rounds.
    try testing.expect(!dflash_policy.dflashGateShouldDisable(w - 1, 0, round_ms * @as(f64, @floatFromInt(w - 1)), 4.0, 13.3));
    // Against a 13.3 ms serial token: one accepted draft per round costs 15.3 ms per token and loses,
    // one and a half costs 12.2 and wins.
    try testing.expect(dflash_policy.dflashGateShouldDisable(w, w, round_ms * @as(f64, @floatFromInt(w)), 4.0, 13.3));
    try testing.expect(!dflash_policy.dflashGateShouldDisable(w, w + w / 2, round_ms * @as(f64, @floatFromInt(w)), 4.0, 13.3));
    // A slower serial token (a larger pack) keeps rounds the 13.3 ms one would drop.
    try testing.expect(!dflash_policy.dflashGateShouldDisable(w, w, round_ms * @as(f64, @floatFromInt(w)), 4.0, 20.0));
    // No serial sample: the neutral ladder's break-even yield, 0.80 accepted drafts at 4 rows.
    try testing.expectApproxEqAbs(@as(f32, 0.80), dflash_policy.dflashBreakEvenAccepted(4.0), 0.01);
    try testing.expect(dflash_policy.dflashGateShouldDisable(w, w / 2, 0, 4.0, null));
    try testing.expect(!dflash_policy.dflashGateShouldDisable(w, w * 9 / 10, 0, 4.0, null));
    // A round never offers fewer accepted drafts than its break-even asks for, up to eight rows.
    for ([_]f32{ 3, 4, 5, 6, 8 }) |rows| try testing.expect(dflash_policy.dflashBreakEvenAccepted(rows) < rows - 1);
    // Rows the policy left out of a round are not a cost: 1.3 accepted per round at five rows on average
    // clears the bar, and the same yield at the eight-row block does not.
    const rounds = 3 * w;
    try testing.expect(!dflash_policy.dflashGateShouldDisable(rounds, rounds * 13 / 10, 0, 5.0, null));
    try testing.expect(dflash_policy.dflashGateShouldDisable(rounds, rounds * 13 / 10, 0, 8.0, null));
    // 1.18 accepted per round over 3.3 rows at 15.26 ms per token, against 17.74 ms serial,
    // is a request DFlash wins, whether or not the bucket held a serial price when the gate looked.
    const emitted: f64 = 1370 + 1617;
    try testing.expect(!dflash_policy.dflashGateShouldDisable(1370, 1617, 15.26 * emitted, 3.33, 17.74));
    try testing.expect(!dflash_policy.dflashGateShouldDisable(1370, 1617, 15.26 * emitted, 3.33, null));
}

test "Generator.DflashGateWindow: one-time costs in the warmup rounds do not decide the request, a steady loser is still dropped" {
    const w: u64 = DFLASH_GATE_WARMUP;
    const serial: f32 = 14.5;
    // Warmup rounds of 80 ms (graph builds), then 30 ms rounds that emit 3.4 tokens: 8.8 ms per token.
    var win = DflashGateWindow{};
    var wall: f64 = 80.0 * @as(f64, @floatFromInt(w));
    try testing.expect(!win.shouldDisable(w, 2 * w, wall, 5.0, serial));
    var n: u64 = w;
    while (n < 4 * w) : (n += 1) {
        wall += 30.0;
        try testing.expect(!win.shouldDisable(n + 1, 2 * w + (n + 1 - w) * 5 / 2, wall, 5.0, serial));
    }
    // The cumulative price over the same rounds is above the serial token, so the unwindowed test dropped it.
    try testing.expect(dflash_policy.dflashGateShouldDisable(w, 2 * w, 80.0 * @as(f64, @floatFromInt(w)), 5.0, serial));
    // Rounds of 60 ms emitting 2 tokens (30 ms per token) lose once a warmup's worth of them has run.
    var loser = DflashGateWindow{};
    var lw: f64 = 30.0 * @as(f64, @floatFromInt(w));
    try testing.expect(!loser.shouldDisable(w, w, lw, 5.0, serial));
    var dropped_at: u64 = 0;
    n = w;
    while (n < 4 * w) : (n += 1) {
        lw += 60.0;
        if (loser.shouldDisable(n + 1, w + (n + 1 - w), lw, 5.0, serial)) {
            dropped_at = n + 1;
            break;
        }
    }
    try testing.expectEqual(2 * w, dropped_at);
}

test "Generator.stopDflash: the drafter's window is released and no later tick can reach it" {
    var g: Generator = undefined;
    g.spec_disabled_runtime = false;
    g.dflash_ctx = .{ .cache = try KVCache.init(testing.allocator, 5), .base_pos = 128 };
    g.stopDflash();
    try testing.expect(g.spec_disabled_runtime);
    try testing.expect(g.dflash_ctx == null);
    g.stopDflash();
    try testing.expect(g.dflash_ctx == null);
}

test "dflash_policy.dflashSerialPrice prices a context bucket by its own cell, never a shorter bucket's" {
    var t = round_cost.Table{ .layout = .long };
    const short_kv: u32 = 24000;
    const long_kv: u32 = 90000;
    for (0..round_cost.MIN_SAMPLES) |_| _ = t.observe(0, short_kv, 17.74, 1, true, false);
    try testing.expectApproxEqAbs(@as(f32, 17.74), dflash_policy.dflashSerialPrice(&t, t.bucketOf(short_kv)).?, 1e-3);
    try testing.expect(dflash_policy.dflashSerialPrice(&t, t.bucketOf(long_kv)) == null);
    for (0..round_cost.MIN_SAMPLES) |_| _ = t.observe(0, long_kv, 30.2, 1, true, false);
    try testing.expectApproxEqAbs(@as(f32, 30.2), dflash_policy.dflashSerialPrice(&t, t.bucketOf(long_kv)).?, 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 17.74), dflash_policy.dflashSerialPrice(&t, t.bucketOf(short_kv)).?, 1e-3);
}

test "dflash_policy.dflashSerialPrice reads the width-0 cell the DFlash fallback feeds, then the serial row" {
    var t = round_cost.Table{ .layout = .long };
    try testing.expect(dflash_policy.dflashSerialPrice(&t, 0) == null);
    for (0..round_cost.MIN_SAMPLES) |_| _ = t.observe(0, 1000, 13.4, 1, true, false);
    try testing.expectApproxEqAbs(@as(f32, 13.4), dflash_policy.dflashSerialPrice(&t, 0).?, 1e-3);
    var row = round_cost.Table{ .layout = .long };
    for (0..round_cost.MIN_SAMPLES) |_| _ = row.observeSerial(1000, 15.0, true, false);
    try testing.expectApproxEqAbs(@as(f32, 15.0), dflash_policy.dflashSerialPrice(&row, 0).?, 1e-3);
}

/// The checkpoints a GLM prefill takes, replayed from the loop's own chunk ends (test oracle for `glmCaptureSchedule`).
pub fn glmCaptureOracle(chunk_grid: usize, grid: usize, cap: u32, offset: usize, tail_len: usize, width: usize) GlmCaptureSchedule {
    var r: GlmCaptureSchedule = .{ .backoff = 0, .events = 0, .peak = 0, .newest = 0 };
    if (tail_len <= 1) return r;
    const prefix_len = tail_len - 1;
    r.backoff = glmSnapshotBackoff(ssmSnapshotBackoff(true, prefix_len, offset > 0), offset, prefix_len);
    const loop_end = prefix_len - r.backoff;
    var held: u32 = 0;
    var pos: usize = 0;
    while (pos < loop_end) {
        pos = glmChunkEnd(pos, loop_end, width, chunk_grid, offset, true);
        if ((pos + offset) % grid != 0) continue;
        r.events += 1;
        r.newest = pos + offset;
        held += 1;
        r.peak = @max(r.peak, held);
        if (cap > 0 and held > cap) held -= 1;
    }
    if (loop_end > 0 and r.newest != loop_end + offset) {
        r.events += 1;
        r.newest = loop_end + offset;
        held += 1;
        r.peak = @max(r.peak, held);
    }
    return r;
}

test "--no-mtp-lookup: a GLM DFlash2 lookup chain is declined too" {
    var g: Generator = undefined;
    g.opts = .{ .lookup_disabled = true };
    try testing.expect((try glmLookupChain(&g, testing.allocator)) == null);
}

test "a GLM lookup chain needs a long verbatim match and the budget for all four rows" {
    const draft = [_]u32{ 7, 8, 9, 10 };
    const strong = mtp_lookup.Match{ .draft = &draft, .suffix = mtp_lookup.STRONG_SUFFIX };
    const chain = glmLookupProposal(strong, 6, 64).?;
    try testing.expectEqualSlices(u32, &.{ 6, 7, 8, 9 }, chain.tokens[0..chain.count]);
    try testing.expectEqualSlices(i32, &.{ -1, 0, 1, 2 }, chain.parents[0..chain.count]);
    try testing.expect(glmLookupProposal(null, 6, 64) == null);
    try testing.expect(glmLookupProposal(.{ .draft = &draft, .suffix = mtp_lookup.STRONG_SUFFIX - 1 }, 6, 64) == null);
    try testing.expect(glmLookupProposal(.{ .draft = draft[0..2], .suffix = mtp_lookup.STRONG_SUFFIX }, 6, 64) == null);
    try testing.expect(glmLookupProposal(strong, 6, 3) == null);
}

test "GLM serving DFlash2 arms only requests the native verifier can reproduce" {
    try testing.expect(glmDflashEligible(.{ .temperature = 0 }));
    try testing.expect(glmDflashEligible(.{ .temperature = 1, .top_k = 1 }));
    try testing.expect(glmDflashEligible(.{ .temperature = 1 }));
    try testing.expect(!glmDflashEligible(.{ .temperature = 0, .presence_penalty = 1 }));
}

test "GLM snapshot backoff lands the prompt-end checkpoint on a pool boundary" {
    for ([_]usize{ 0, 256, 1024 }) |offset| {
        for ([_]usize{ 31, 32, 33, 34, 35, 100, 299, 4097 }) |prefix_len| {
            const back = glmSnapshotBackoff(ssmSnapshotBackoff(true, prefix_len, offset > 0), offset, prefix_len);
            try testing.expect(back >= SSM_SNAPSHOT_BACKOFF and back <= SSM_SNAPSHOT_BACKOFF + 3 or back == prefix_len);
            if (back < prefix_len) try testing.expectEqual(@as(usize, 0), (offset + prefix_len - back) % 4);
        }
    }
    // A restored tail inside the window still forwards as one span.
    try testing.expectEqual(@as(usize, 12), glmSnapshotBackoff(ssmSnapshotBackoff(true, 12, true), 256, 12));
    // A short cold prompt still ends its loop on a pool boundary.
    try testing.expectEqual(@as(usize, 1), glmSnapshotBackoff(ssmSnapshotBackoff(true, 13, false), 0, 13));
}

test "GLM short prompts and odd chunk widths still checkpoint only on pool boundaries" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const cfg = try glmGeneratorFixture(&weights);
    const greedy = SamplingParams{ .temperature = 0.0 };
    var prompt: [150]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 5 + 1) % 4);
    glm_checkpoint_stride = 64;
    glm_capture_stride = 64;
    defer glm_checkpoint_stride = glm5_forward.prefill_chunk;
    defer glm_capture_stride = kv_disk_cache_mod.POINT_GRID;
    for ([_]struct { len: usize, chunk: usize }{ .{ .len = 14, .chunk = 64 }, .{ .len = 150, .chunk = 37 } }) |case| {
        var xfm = try Trunk.init(testing.io, a, cfg, &weights);
        defer xfm.deinit();
        var gen = try prefill_job.initWithOptions(testing.io, a, &xfm, &tok, prompt[0..case.len], 2, greedy, &.{}, .{ .skip_lazy_preforward = true, .pinned_prefill_chunk = case.chunk, .adaptive_chunk_width = true, .ssm_checkpoint_stride = 1, .ssm_checkpoint_max = 16 });
        defer gen.deinit(a);
        try testing.expect(gen.ssm_checkpoints.items.len > 0);
        for (gen.ssm_checkpoints.items) |cp| try testing.expectEqual(@as(usize, 0), cp.pos % 4);
    }
}

test "an empty prompt is a typed error at the generator, never an index" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const cfg = try glmGeneratorFixture(&weights);
    var xfm = try Trunk.init(testing.io, a, cfg, &weights);
    defer xfm.deinit();
    try expectError(error.EmptyPrompt, prefill_job.initWithOptions(testing.io, a, &xfm, &tok, &.{}, 4, .{ .temperature = 0.0 }, &.{}, .{}));
}

test "a serial step whose MLX call raises at any point ends the request by name and loses no token" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const cfg = try glmGeneratorFixture(&weights);
    var xfm = try Trunk.init(testing.io, a, cfg, &weights);
    defer xfm.deinit();
    defer mlx.armLatchingFaultForTest(0);
    var prompt: [8]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 7 + i / 3) % 4);
    const Run = struct {
        /// The tokens a request publishes when its fourth step's `k`-th checked call raises as mlx-c does, latching the
        /// error (none at 0): a failed step, or one that returns with the error latched, ends it.
        fn tokens(x: *Trunk, t: *Tokenizer, ids: []const u32, sampling: SamplingParams, k: u64, out: *std.ArrayList(u32), fired: *bool) !void {
            try x.resetCache();
            var gen = try prefill_job.initWithOptions(testing.io, testing.allocator, x, t, ids, 12, sampling, &.{}, .{ .skip_lazy_preforward = true });
            defer gen.deinit(testing.allocator);
            for (0..3) |_| try out.append(testing.allocator, (try gen.next(testing.allocator)).?);
            mlx.armLatchingFaultForTest(k);
            const step = gen.next(testing.allocator);
            fired.* = mlx.latchingFaultFiredForTest();
            mlx.armLatchingFaultForTest(0);
            var got = step catch return;
            while (got) |id| {
                try out.append(testing.allocator, id);
                if (mlx.errorPending()) return;
                got = gen.next(testing.allocator) catch return;
            }
        }
    };
    // Token 0 is the pad id three of which end a request, and the fixture's argmax is often 0.
    xfm.suppress_mask = try sampler.buildSuppressMask(&.{0}, 0, cfg.vocab_size, xfm.outStream());
    var msg: [300]u8 = undefined;
    for ([_]SamplingParams{ .{ .temperature = 0.0 }, .{ .temperature = 0.8, .top_p = 0.95, .seed = 7 } }) |sampling| {
        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(a);
        var fired = false;
        try Run.tokens(&xfm, &tok, &prompt, sampling, 0, &want, &fired);
        try testing.expectEqual(@as(usize, 12), want.items.len);
        var refused: usize = 0;
        var k: u64 = 1;
        while (true) : (k += k / 8 + 1) {
            var got: std.ArrayList(u32) = .empty;
            defer got.deinit(a);
            try Run.tokens(&xfm, &tok, &prompt, sampling, k, &got, &fired);
            _ = mlx.takeError(&msg);
            if (!fired) break;
            refused += 1;
            // The refused step ends the request: it emits nothing, or the token before it with the error latched.
            try testing.expect(got.items.len <= 4);
            try testing.expectEqualSlices(u32, want.items[0..got.items.len], got.items);
        }
        try testing.expect(refused >= 20);
    }
}

fn glmGeneratorFixture(weights: *model_weights.Weights) !model_mod.ModelConfig {
    var cfg = try glm5_forward.nonzeroDecodeFixture(weights);
    cfg.max_position_embeddings = 4096;
    return cfg;
}

test "GLM prefill checkpoints sit on chunk boundaries, and a restore there prefills its suffix exactly like cold" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var first: [300]u32 = undefined;
    for (&first, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5) % 4);
    var next: [330]u32 = undefined;
    @memcpy(next[0..290], first[0..290]);
    for (next[290..], 0..) |*t, i| t.* = @intCast((i * 3 + 1) % 4);
    const greedy = SamplingParams{ .temperature = 0.0 };
    const opts: Generator.InitOptions = .{ .skip_lazy_preforward = true, .pinned_prefill_chunk = 64, .adaptive_chunk_width = true, .ssm_checkpoint_stride = 64, .ssm_checkpoint_max = 16 };
    glm_checkpoint_stride = 64;
    glm_capture_stride = 64;
    defer glm_checkpoint_stride = glm5_forward.prefill_chunk;
    defer glm_capture_stride = kv_disk_cache_mod.POINT_GRID;

    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const cfg = try glmGeneratorFixture(&weights);
    var turn = try Trunk.init(testing.io, a, cfg, &weights);
    defer turn.deinit();
    var gen = try prefill_job.initWithOptions(testing.io, a, &turn, &tok, &first, 4, greedy, &.{}, opts);
    defer gen.deinit(a);
    var at: [5]usize = undefined;
    for (gen.ssm_checkpoints.items, 0..) |cp, i| at[i] = cp.pos;
    // Stride boundaries, then the backoff snapshot pulled back to a pool boundary (299 - 31).
    try testing.expectEqualSlices(usize, &.{ 64, 128, 192, 256, 268 }, at[0..gen.ssm_checkpoints.items.len]);
    var rows = try glm5_prefix.MlaRows.capture(a, glm5_state.ownRequestOf(&turn).?, 268, turn.s);
    defer rows.deinit();

    var cold_xfm = try Trunk.init(testing.io, a, cfg, &weights);
    defer cold_xfm.deinit();
    var cold = try prefill_job.initWithOptions(testing.io, a, &cold_xfm, &tok, &next, 4, greedy, &.{}, opts);
    defer cold.deinit(a);

    var warm_xfm = try Trunk.init(testing.io, a, cfg, &weights);
    defer warm_xfm.deinit();
    try glm5_prefix.restore(glm5_state.ownRequestOf(&warm_xfm).?, &rows, &gen.ssm_checkpoints.items[3], mlx.gpuStream());
    warm_xfm.cache.step = 256;
    var warm_opts = opts;
    warm_opts.ssm_checkpoint_pos_offset = 256;
    var warm = try prefill_job.initWithOptions(testing.io, a, &warm_xfm, &tok, next[256..], 4, greedy, &.{}, warm_opts);
    defer warm.deinit(a);
    try glm5_prefix.expectSameLogicalState(glm5_state.ownRequestOf(&cold_xfm).?, glm5_state.ownRequestOf(&warm_xfm).?);
    try testing.expectEqual(cold.next_token_id, warm.next_token_id);
    try testing.expectEqual(cold.ssm_checkpoints.items[cold.ssm_checkpoints.items.len - 1].pos, warm.ssm_checkpoints.items[warm.ssm_checkpoints.items.len - 1].pos);
    const sched = glmCaptureSchedule(64, 16, 256, next.len - 256);
    try testing.expectEqual(sched.peak, warm.ssm_cp_peak);
    try testing.expectEqual(sched.newest, warm.ssm_checkpoints.items[warm.ssm_checkpoints.items.len - 1].pos);
}

test "the GLM capture schedule is what the prefill loop captures: peak, newest and count, cold and warm, at every cap" {
    const widths = [_]usize{ 2048, 512, 64 };
    for ([_][2]usize{ .{ 64, 64 }, .{ 2048, 2048 }, .{ 2048, 8192 } }) |grids| for ([_]usize{ 0, 4, 60, 2044 }) |offset| {
        const chunk_grid = grids[0];
        const grid = grids[1];
        for ([_]usize{ 1, 2, 15, 16, 31, 33, 34, 64, 65, 200, 2048, 2049, 5000, 18432, 40000 }) |tail| for (0..9) |cap_usize| {
            const cap: u32 = @intCast(cap_usize);
            const got = glmCaptureSchedule(grid, cap, offset, tail);
            for (widths) |w| {
                const want = glmCaptureOracle(chunk_grid, grid, cap, offset, tail, w);
                testing.expectEqual(want, got) catch |e| {
                    std.debug.print("grid {d} offset {d} tail {d} cap {d} width {d}: want {any} got {any}\n", .{ grid, offset, tail, cap, w, want, got });
                    return e;
                };
            }
        };
    };
    // 18,432 cold tokens: eight grid points, then the prompt-end checkpoint beside them before the thin.
    try testing.expectEqual(@as(u32, 9), glmCaptureSchedule(2048, 8, 0, 18432).peak);
    // A 40k prompt keeps the 8192 grid and the prompt end only: 8192 x 4, then the end.
    const wide = glmCaptureSchedule(8192, 0, 0, 40000);
    try testing.expectEqual(@as(u32, 5), wide.events);
    // A 16-token cold prompt captures one checkpoint, at 12.
    try testing.expectEqual(@as(usize, 12), glmCaptureSchedule(2048, 8, 0, 16).newest);
    // A grid point at a chunk's end is not absorbed by the tail merge that follows it.
    try testing.expectEqual(@as(usize, 2058), nextChunkEnd(0, 2058, 2048, true, 2048, 0, true));
    try testing.expectEqual(@as(usize, 2048), glmChunkEnd(0, 2058, 2048, 2048, 0, true));
}

test "a GLM prefill without checkpoints chunks like any other prefill" {
    for ([_]usize{ 0, 4096 }) |pos| for ([_]usize{ 2, 2058, 9000 }) |len| {
        const end = pos + len;
        try testing.expectEqual(nextChunkEnd(pos, end, 2048, false, 0, 0, true), glmChunkEnd(pos, end, 2048, 0, 0, true));
    };
}

test "the GLM prefill holds as many checkpoints as its schedule says, and ends on the newest" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const cfg = try glmGeneratorFixture(&weights);
    const greedy = SamplingParams{ .temperature = 0.0 };
    var prompt: [300]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 5 + 1) % 4);
    glm_checkpoint_stride = 64;
    glm_capture_stride = 64;
    defer glm_checkpoint_stride = glm5_forward.prefill_chunk;
    defer glm_capture_stride = kv_disk_cache_mod.POINT_GRID;
    for ([_]usize{ 14, 70, 300 }) |len| for ([_]u32{ 2, 16 }) |cap| {
        var xfm = try Trunk.init(testing.io, a, cfg, &weights);
        defer xfm.deinit();
        var gen = try prefill_job.initWithOptions(testing.io, a, &xfm, &tok, prompt[0..len], 2, greedy, &.{}, .{ .skip_lazy_preforward = true, .pinned_prefill_chunk = 64, .adaptive_chunk_width = true, .ssm_checkpoint_stride = 1, .ssm_checkpoint_max = cap });
        defer gen.deinit(a);
        const sched = glmCaptureSchedule(64, cap, 0, len);
        try testing.expectEqual(sched.peak, gen.ssm_cp_peak);
        try testing.expectEqual(@min(sched.events, cap), @as(u32, @intCast(gen.ssm_checkpoints.items.len)));
        try testing.expectEqual(sched.newest, gen.ssm_checkpoints.items[gen.ssm_checkpoints.items.len - 1].pos);
    };
}

const GlmReleasing = struct {
    peak: usize = 0,

    fn call(raw: *anyopaque, _: usize, cps: []SSMCheckpoint, _: bool) void {
        const self: *GlmReleasing = @ptrCast(@alignCast(raw));
        var held: usize = 0;
        var newest: ?usize = null;
        for (cps, 0..) |cp, i| {
            if (cp.isReleased()) continue;
            held += 1;
            newest = i;
        }
        self.peak = @max(self.peak, held);
        for (cps, 0..) |*cp, i| if (i != newest) cp.release();
    }
};

test "a GLM prefill whose hook releases landed checkpoints holds at most two states and lists every restore point" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const cfg = try glmGeneratorFixture(&weights);
    const greedy = SamplingParams{ .temperature = 0.0 };
    var prompt: [300]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 5 + 1) % 4);
    glm_checkpoint_stride = 64;
    glm_capture_stride = 64;
    defer glm_checkpoint_stride = glm5_forward.prefill_chunk;
    defer glm_capture_stride = kv_disk_cache_mod.POINT_GRID;
    for ([_]usize{ 14, 70, 300 }) |len| for ([_]u32{ 2, 16 }) |cap| {
        var kept_xfm = try Trunk.init(testing.io, a, cfg, &weights);
        defer kept_xfm.deinit();
        const base: Generator.InitOptions = .{ .skip_lazy_preforward = true, .pinned_prefill_chunk = 64, .adaptive_chunk_width = true, .ssm_checkpoint_stride = 1, .ssm_checkpoint_max = cap };
        var kept = try prefill_job.initWithOptions(testing.io, a, &kept_xfm, &tok, prompt[0..len], 2, greedy, &.{}, base);
        defer kept.deinit(a);

        var xfm = try Trunk.init(testing.io, a, cfg, &weights);
        defer xfm.deinit();
        var releasing = GlmReleasing{};
        var opts = base;
        opts.write_through_hook = .{ .ctx = &releasing, .call = GlmReleasing.call };
        var gen = try prefill_job.initWithOptions(testing.io, a, &xfm, &tok, prompt[0..len], 2, greedy, &.{}, opts);
        defer gen.deinit(a);

        const sched = glmCaptureSchedule(64, cap, 0, len);
        try testing.expect(releasing.peak <= @min(sched.peak, 2));
        if (len >= 300) try testing.expectEqual(@as(usize, 2), releasing.peak);
        // The cap bounds the states in memory, not the restore points listed: every capture stays.
        try testing.expectEqual(@as(usize, sched.events), gen.ssm_checkpoints.items.len);
        try testing.expectEqual(kept.ssm_checkpoints.items[kept.ssm_checkpoints.items.len - 1].pos, gen.ssm_checkpoints.items[gen.ssm_checkpoints.items.len - 1].pos);
        var held: usize = 0;
        for (gen.ssm_checkpoints.items) |got| held += @intFromBool(!got.isReleased());
        try testing.expect(held <= 2);
        try testing.expect(!gen.ssm_checkpoints.items[gen.ssm_checkpoints.items.len - 1].isReleased());
    };
}

const GlmStepDown = struct {
    fn call(_: *anyopaque, pos: usize, cur: u32, _: u32, _: *AdaptiveWidthState) u32 {
        return if (pos >= 128) 32 else cur;
    }
    fn confirm(_: *anyopaque, _: usize, _: u32) bool {
        return false;
    }
};

test "GLM checkpoints stay on the grid when a request steps its chunk down, and a restore there with the same widths matches cold" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const cfg = try glmGeneratorFixture(&weights);
    glm_checkpoint_stride = 64;
    glm_capture_stride = 64;
    defer glm_checkpoint_stride = glm5_forward.prefill_chunk;
    defer glm_capture_stride = kv_disk_cache_mod.POINT_GRID;
    var first: [300]u32 = undefined;
    for (&first, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5) % 4);
    var next: [330]u32 = undefined;
    @memcpy(next[0..290], first[0..290]);
    for (next[290..], 0..) |*t, i| t.* = @intCast((i * 3 + 1) % 4);
    const greedy = SamplingParams{ .temperature = 0.0 };
    var dummy: u8 = 0;
    const pricing: Generator.WidthPricing = .{ .ctx = &dummy, .call = GlmStepDown.call, .confirm = GlmStepDown.confirm };
    const opts: Generator.InitOptions = .{ .skip_lazy_preforward = true, .pinned_prefill_chunk = 64, .adaptive_chunk_width = true, .ssm_checkpoint_stride = 64, .ssm_checkpoint_max = 16 };

    var turn = try Trunk.init(testing.io, a, cfg, &weights);
    defer turn.deinit();
    var gen = try prefill_job.initPricingWidth(testing.io, a, &turn, &tok, &first, 2, greedy, &.{}, opts, pricing);
    defer gen.deinit(a);
    var at: [5]usize = undefined;
    for (gen.ssm_checkpoints.items, 0..) |cp, i| at[i] = cp.pos;
    // 64-wide chunks to 128, 32-wide after: the grid points are still chunk ends.
    try testing.expectEqualSlices(usize, &.{ 64, 128, 192, 256, 268 }, at[0..gen.ssm_checkpoints.items.len]);
    var rows = try glm5_prefix.MlaRows.capture(a, glm5_state.ownRequestOf(&turn).?, 268, turn.s);
    defer rows.deinit();

    var cold_xfm = try Trunk.init(testing.io, a, cfg, &weights);
    defer cold_xfm.deinit();
    var cold = try prefill_job.initPricingWidth(testing.io, a, &cold_xfm, &tok, &next, 2, greedy, &.{}, opts, pricing);
    defer cold.deinit(a);

    var warm_xfm = try Trunk.init(testing.io, a, cfg, &weights);
    defer warm_xfm.deinit();
    try glm5_prefix.restore(glm5_state.ownRequestOf(&warm_xfm).?, &rows, &gen.ssm_checkpoints.items[2], mlx.gpuStream());
    warm_xfm.cache.step = 192;
    var warm_opts = opts;
    warm_opts.ssm_checkpoint_pos_offset = 192;
    // The width in force at 192 in the cold run.
    warm_opts.pinned_prefill_chunk = 32;
    var warm = try prefill_job.initPricingWidth(testing.io, a, &warm_xfm, &tok, next[192..], 2, greedy, &.{}, warm_opts, pricing);
    defer warm.deinit(a);
    try glm5_prefix.expectSameLogicalState(glm5_state.ownRequestOf(&cold_xfm).?, glm5_state.ownRequestOf(&warm_xfm).?);
    try testing.expectEqual(cold.next_token_id, warm.next_token_id);
}

/// A speculative round as the generators commit one: `tokens` go through the model in one forward and join the generated ids.
fn commitTestRound(gen: *Generator, tokens: []const u32) !void {
    const ids = try testing.allocator.alloc(i32, tokens.len);
    defer testing.allocator.free(ids);
    for (tokens, ids) |t, *i| i.* = @intCast(t);
    const input = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(tokens.len) }, 2, .int32);
    defer _ = mlx.mlx_array_free(input);
    const logits = try gen.xfm.forwardWith(&gen.ctx, input);
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_array_eval(logits));
    try gen.generated_ids.appendSlice(testing.allocator, tokens);
    gen.advanceStep(@intCast(tokens.len));
}

test "GLM thought point: the round that carries the closer is cut to a pool boundary, its state is the newest checkpoint, and a restore from it is the live state" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    var prompt: [300]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5) % 3);
    const greedy = SamplingParams{ .temperature = 0.0 };
    const opts: Generator.InitOptions = .{ .skip_lazy_preforward = true, .pinned_prefill_chunk = 64, .adaptive_chunk_width = true, .ssm_checkpoint_stride = 64, .ssm_checkpoint_max = 16 };
    glm_checkpoint_stride = 64;
    glm_capture_stride = 64;
    defer glm_checkpoint_stride = glm5_forward.prefill_chunk;
    defer glm_capture_stride = kv_disk_cache_mod.POINT_GRID;

    var weights = model_weights.Weights.init(a);
    defer weights.deinit();
    const cfg = try glmGeneratorFixture(&weights);
    var turn = try Trunk.init(testing.io, a, cfg, &weights);
    defer turn.deinit();
    var gen = try prefill_job.initWithOptions(testing.io, a, &turn, &tok, &prompt, 4, greedy, &.{}, opts);
    defer gen.deinit(a);
    const closer: u32 = 3;
    const base = glm5_state.ownRequestOf(&turn).?.offset;
    gen.thought_point = .{ .closer = closer, .grid = @intCast(glm5_prefix.pool_size), .min_tokens = 8, .base = base };
    const before = gen.ssm_checkpoints.items.len;

    // A round with no closer runs whole and takes nothing.
    const plain = [_]u32{ 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0 };
    try testing.expectEqual(@as(?usize, null), gen.thoughtRoundCut(&plain, base));
    try commitTestRound(&gen, &plain);
    gen.thoughtPointTake();
    try testing.expectEqual(before, gen.ssm_checkpoints.items.len);

    // The round that carries the closer keeps the tokens up to the pool boundary at or below it.
    const anchor = glm5_state.ownRequestOf(&turn).?.offset;
    const closing = [_]u32{ 1, 2, 0, 1, 2, closer, 0, 1 };
    const want = (anchor + 5 + 1) / glm5_prefix.pool_size * glm5_prefix.pool_size - anchor;
    try testing.expect(want > 0 and want < closing.len);
    try testing.expectEqual(@as(?usize, want), gen.thoughtRoundCut(&closing, anchor));
    try commitTestRound(&gen, closing[0..want]);
    gen.thoughtPointTake();
    try testing.expectEqual(before + 1, gen.ssm_checkpoints.items.len);
    const point = &gen.ssm_checkpoints.items[before];
    try testing.expectEqual(anchor + want, point.pos);
    try testing.expectEqual(@as(usize, 0), point.pos % glm5_prefix.pool_size);
    try testing.expectEqual(ThoughtPoint.State.taken, gen.thought_point.?.state);

    // A restore from it is the live state, and the next token from both leaves them the same.
    var rows = try glm5_prefix.MlaRows.capture(a, glm5_state.ownRequestOf(&turn).?, point.pos, turn.s);
    defer rows.deinit();
    var warm_xfm = try Trunk.init(testing.io, a, cfg, &weights);
    defer warm_xfm.deinit();
    try glm5_prefix.restore(glm5_state.ownRequestOf(&warm_xfm).?, &rows, point, mlx.gpuStream());
    warm_xfm.cache.step = point.pos;
    try glm5_prefix.expectSameLogicalState(glm5_state.ownRequestOf(&turn).?, glm5_state.ownRequestOf(&warm_xfm).?);
    const next = [_]u32{closing[want]};
    try commitTestRound(&gen, &next);
    var warm_opts = opts;
    warm_opts.ssm_checkpoint_pos_offset = point.pos;
    var warm = try prefill_job.initWithOptions(testing.io, a, &warm_xfm, &tok, &next, 4, greedy, &.{}, warm_opts);
    defer warm.deinit(a);
    try glm5_prefix.expectSameLogicalState(glm5_state.ownRequestOf(&turn).?, glm5_state.ownRequestOf(&warm_xfm).?);

    // The commit may drop the point; the checkpoints are what they were.
    gen.dropThoughtPoint();
    try testing.expectEqual(before, gen.ssm_checkpoints.items.len);
}

test "epoch-move suppression: GLM native_gate skips observePlain and observeRound when epoch_moved" {
    var g: Generator = undefined;
    g.native_dflash = .{ .gate = .{ .serial_ms = 10.0 } };
    g.work_epoch = 1;
    g.epoch_moved = false;
    g.mtp_regime_clock = .{};
    g.mtp_serial_clock = .{};
    g.mtp_serial_warm = 0;
    g.spec_round_prev_width = null;
    g.spec_round_prev_width2 = null;

    // Clean baseline round updates native_gate.
    observeGlmGate(&g, 15.0, 3, 4, false, 2);
    try testing.expectEqual(@as(u32, 1), g.native_dflash.gate.window);
    const ms_after_clean = g.native_dflash.gate.ms;

    // Epoch move + 500 ms round must NOT update native_gate.
    g.enterEpoch(2);
    observeGlmGate(&g, 500.0, 3, 4, false, 2);
    try testing.expectEqual(@as(u32, 1), g.native_dflash.gate.window);
    try testing.expectEqual(ms_after_clean, g.native_dflash.gate.ms);
    try testing.expect(!g.epoch_moved);

    // Epoch move + 500 ms plain probe must NOT update native_gate.
    g.native_dflash.gate.mode = .probe;
    g.native_dflash.gate.probe_seen = 1;
    g.native_dflash.gate.probe_sum = 0;
    g.enterEpoch(3);
    observeGlmGate(&g, 500.0, 1, 1, false, 0);
    try testing.expectEqual(@as(u32, 1), g.native_dflash.gate.probe_seen);
    try testing.expectEqual(@as(f64, 0), g.native_dflash.gate.probe_sum);
    try testing.expect(!g.epoch_moved);

    // Clean plain step in epoch 3 resumes normally.
    g.enterEpoch(3);
    observeGlmGate(&g, 10.0, 1, 1, false, 0);
    try testing.expectEqual(@as(u32, 2), g.native_dflash.gate.probe_seen);
    try testing.expectEqual(@as(f64, 10.0), g.native_dflash.gate.probe_sum);
}

test "logNativeRoundStats tags the glm_round_ms line with req=N" {
    const registry = @import("../arch/registry.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(std.testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/round-stats.log", .{dir});
    const prev_level = log.getLevel();
    defer log.setLevel(prev_level);
    log.setLevel(.info);
    try log.openFile(path, 0);
    defer log.closeFile();

    var xfm: Trunk = undefined;
    xfm.arch = registry.ofModelType("glm5_next").?;
    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.dflash_state = .{ .attempted = 2 };
    gen.native_dflash = .{
        .round = .{ .drafted = 0, .draft_ns = 2_000_000, .verify_ns = 4_000_000, .replay_ns = 1_000_000, .commit_ns = 500_000 },
        .lookup = .{ .rounds = 2, .landed = 1 },
        .plain = .{ .ticks = 1, .verify_ns = 1_000_000, .replay_ns = 0, .commit_ns = 0 },
        .gate = .{ .serial_ms = 3.5 },
    };
    @import("../arch/spec_dispatch.zig").logNativeRoundStats(&gen, 42);
    log.closeFile();

    const logged = try tmp.dir.readFileAlloc(std.testing.io, "round-stats.log", std.testing.allocator, .limited(4096));
    defer std.testing.allocator.free(logged);
    try std.testing.expect(std.mem.indexOf(u8, logged, "[spec-stats] glm_round_ms ") != null);
    try std.testing.expect(std.mem.endsWith(u8, logged, " req=42\n"));
}

test "GLM sampled decisions reconcile sampling.draw on thoughtRoundCut so seeded stream matches serial" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var xfm: Trunk = undefined;
    xfm.s = s;
    const base_sampling: SamplingParams = .{ .temperature = 1.0, .top_p = 1.0, .seed = 12345, .draw = 10 };

    // 4 rows x 8 vocab: non-degenerate logits so each draw index yields distinct seeded tokens.
    const raw_logits = [_]f32{
        0.4, 0.7, 0.2, 0.9, 0.1, 0.6, 0.3, 0.5,
        0.5, 0.2, 0.8, 0.3, 0.7, 0.1, 0.6, 0.4,
        0.3, 0.6, 0.1, 0.5, 0.9, 0.2, 0.8, 0.7,
        0.8, 0.1, 0.5, 0.2, 0.4, 0.9, 0.3, 0.6,
    };
    const logits = mlx.mlx_array_new_data(&raw_logits, &[_]c_int{ 1, 4, 8 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);

    // Serial reference: sample rows 0..3 sequentially, incrementing draw by 1 per row.
    var serial_tokens: [4]u32 = undefined;
    var serial_sampling = base_sampling;
    for (0..4) |row| {
        var ops = @import("glm5_model.zig").Ops{ .s = s };
        defer ops.deinit();
        const row_logits = try ops.slice(logits, 1, @intCast(row), @intCast(row + 1));
        const sampled = try sampler.sampleTokenLazy(row_logits, serial_sampling, s);
        defer _ = mlx.mlx_array_free(sampled);
        try mlx.check(mlx.mlx_array_eval(sampled));
        var tok: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&tok, sampled));
        serial_tokens[row] = @intCast(tok);
        serial_sampling.draw +%= 1;
    }

    // Build a 4-node linear draft tree where every draft matches serial: [anchor, s0, s1, s2].
    // Set thought_point with closer = s1 (at path index 2) and anchor at pool boundary - 2 (e.g. 62, grid 4),
    // so thoughtRoundCut keeps 2 tokens ([anchor, s0], ending at 64) and trims the 2 post-cut rows.
    const anchor_tok: u32 = if (serial_tokens[1] == 0) 1 else 0;
    var verified = @import("glm5_dflash_model.zig").Verified{
        .allocator = testing.allocator,
        .layers = &.{},
        .captures = undefined,
        .count = 4,
        .offset = 62,
        .logits = logits,
    };
    verified.tokens[0..4].* = .{ anchor_tok, serial_tokens[0], serial_tokens[1], serial_tokens[2] };
    verified.parents[0..4].* = .{ -1, 0, 1, 2 };
    verified.targets[0..4].* = .{ 99, 99, 99, 99 };

    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.ctx = .{ .cache = undefined, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    gen.sampling = base_sampling;
    gen.eos_token_ids = &.{};
    gen.thought_point = .{ .closer = serial_tokens[1], .grid = 4, .min_tokens = 1, .base = 0 };

    const round_budget = try resolveGlmRoundBudget(&gen, &verified, 8, true, 62);
    try testing.expectEqual(@as(usize, 2), round_budget);
    // Serial consumed 2 draws for the 2 committed rows ([anchor, s0] -> pending s1), so draw must be 12 (not 14).
    try testing.expectEqual(@as(u64, base_sampling.draw + 2), gen.sampling.draw);
    const kept = try @import("glm5_dflash_tree.zig").accept(verified.tokens[0..4], verified.parents[0..4], verified.targets[0..4], round_budget, &.{});
    try testing.expectEqual(@as(usize, 2), kept.count);
    try testing.expectEqual(@as(?u32, serial_tokens[1]), kept.pending);

    // The next draw after the cut round must produce the exact same token as serial row 2.
    var next_ops = @import("glm5_model.zig").Ops{ .s = s };
    defer next_ops.deinit();
    const row2_logits = try next_ops.slice(logits, 1, 2, 3);
    const next_sampled = try sampler.sampleTokenLazy(row2_logits, gen.sampling, s);
    defer _ = mlx.mlx_array_free(next_sampled);
    try mlx.check(mlx.mlx_array_eval(next_sampled));
    var next_tok: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&next_tok, next_sampled));
    try testing.expectEqual(serial_tokens[2], @as(u32, @intCast(next_tok)));
}
