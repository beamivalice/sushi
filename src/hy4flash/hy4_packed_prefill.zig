//! Ragged text prefill. Attention binds one request at a time. The HC streams,
//! Engram lookups, post-attention HC expand/mix/norm, and FFN run over the
//! concatenation of the unpadded token spans.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../tensor.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const plan_host = @import("../tensor/plan/plan_host.zig");
const trellis = @import("sushi_trellis");
const tp = @import("../tp_types.zig");
const trunk = @import("../trunk.zig");
const job = @import("../prefill_job.zig");
const sched = @import("../arch/sched_types.zig");
const Row = @import("../model_handle.zig").PrefilledRow;
const Model = @import("hy4_model.zig").Model;
const Request = @import("hy4_model.zig").Request;
const state = @import("hy4_state.zig");
const joined = @import("hy4_joined.zig");
const kv = @import("hy4_kv.zig");
const hy4_flags = @import("hy4_flags.zig");
const hy4_moe = @import("hy4_forward_call.zig").moe;
const fwd = @import("hy4_forward_call.zig").fwd;
const Group = joined.Group;
const Arr = api.Arr;
const max_rows = job.PACKED_GROUP_MAX_ROWS;

/// Maximum prompt length considered for the pre-restore live-seat recruitment hint.
pub const max_hint_prompt_tokens: usize = 1_048_576;
/// Maximum total token comparisons across all parked seats in one `packedPrefillEligible` call
/// under `Scheduler.queue_mu` (~30 us ceiling even for 64 adversarial 1M-token seats).
pub const max_hint_scan_tokens: usize = 65_536;
/// Prompts whose candidate match position is at most this width verify every token `[0..best_pos)`;
/// longer contexts verify head + strided interior + tail + exact `[min_pos..best_pos]` band.
pub const exact_hint_scan_cap: usize = 8192;

var enabled_state: std.atomic.Value(u8) = .init(0);
var packed_calls: std.atomic.Value(u64) = .init(0);
var packed_reqs: std.atomic.Value(u64) = .init(0);
var packed_tokens: std.atomic.Value(u64) = .init(0);

pub fn isEnabled() bool {
    const cur = enabled_state.load(.acquire);
    if (cur != 0) return cur == 2;
    const v = hy4_flags.packedPrefillEnvOn();
    enabled_state.store(if (v) 2 else 1, .release);
    return v;
}

pub fn packedMaxTokens(xfm: *const trunk.Trunk) usize {
    const m = state.ofConst(xfm).model orelse return 0;
    const p = m.plans orelse return 0;
    return @min(p.region_rows, xfm.config.static_prefill_chunk, @as(usize, @intCast(Model.ids_rows)));
}

fn supported(xfm: *const trunk.Trunk) bool {
    const m = state.ofConst(xfm).model orelse return false;
    if (tp.on() or tp.isLost() or m.tp_shard != null or m.tap != null or m.pinned != null or
        xfm.imatrix != null or trunk.shared().linear_tap != null or m.ids_fixed == null or
        !m.hasLmHead() or packedMaxTokens(xfm) == 0) return false;
    if (m.experts) |engine| if (!engine.allResident()) return false;
    return true;
}

pub const LiveHintResult = struct {
    match_pos: ?usize,
    scanned: usize,
};

fn selectMatchPos(live_pos: ?usize, point_positions: []const usize, shared: usize, min_pos: usize) ?usize {
    if (live_pos) |lp| if (lp > 0 and lp <= shared) return if (lp >= min_pos) lp else null;
    var best: ?usize = null;
    for (point_positions) |pp| {
        if (pp <= shared and (best == null or pp >= best.?)) best = pp;
    }
    const b = best orelse return null;
    return if (b >= min_pos) b else null;
}

/// Fast, bounded read-only prefix check for one parked live seat (`tokens`, `live_pos`, `point_positions`)
/// against `prompt` (`remaining == prompt.len`), requiring `remaining -| match_pos <= limit` and never
/// exceeding `budget` token comparisons. `PackedGroup.arrive` always re-checks actual post-restore spans.
pub fn boundedLiveMatchPos(
    tokens: []const u32,
    live_pos: ?usize,
    point_positions: []const usize,
    prompt: []const u32,
    limit: usize,
    budget: usize,
) LiveHintResult {
    const remaining = prompt.len;
    if (remaining <= limit or remaining < 2 or budget == 0) return .{ .match_pos = null, .scanned = 0 };
    const min_pos = remaining - limit;
    if (tokens.len < min_pos) return .{ .match_pos = null, .scanned = 0 };

    // 1. O(1) upper bound on servable position (`live_pos` or deepest restore point < remaining).
    const max_pos = @min(tokens.len, remaining - 1);
    var best_pos: usize = 0;
    if (live_pos) |lp| if (lp > 0 and lp <= max_pos) {
        best_pos = lp;
    };
    for (point_positions) |pp| {
        if (pp <= max_pos and pp > best_pos) best_pos = pp;
    }
    if (best_pos < min_pos) return .{ .match_pos = null, .scanned = 0 };

    // 2. O(1) strategic spot-checks across `[0..min_pos)`: rejects mismatched seats before any scan.
    const probes = [_]usize{
        0,
        min_pos - 1,
        min_pos / 2,
        min_pos / 4,
        (min_pos * 3) / 4,
        min_pos -| 16,
    };
    for (probes) |idx| {
        if (tokens[idx] != prompt[idx]) return .{ .match_pos = null, .scanned = probes.len };
    }

    // 3. Exact scan for short/medium prompts (`<= exact_hint_scan_cap`).
    if (best_pos <= exact_hint_scan_cap) {
        if (best_pos > budget) return .{ .match_pos = null, .scanned = @min(probes.len, budget) };
        var shared: usize = 0;
        while (shared < best_pos and tokens[shared] == prompt[shared]) : (shared += 1) {}
        const scanned = shared + @intFromBool(shared < best_pos);
        if (shared < min_pos) return .{ .match_pos = null, .scanned = scanned };
        return .{ .match_pos = selectMatchPos(live_pos, point_positions, shared, min_pos), .scanned = scanned };
    }

    // 4. Bounded scan for >8K..1M contexts: head (1K) + 64x16 strided interior + tail (2K) + exact `[min_pos..best_pos]`.
    const head_len: usize = @min(min_pos, 1024);
    const tail_len: usize = @min(min_pos - head_len, 2048);
    const tail_start: usize = min_pos - tail_len;
    const mid_len: usize = tail_start - head_len;
    const win_len: usize = 16;
    const n_windows: usize = if (mid_len >= win_len) @min(@as(usize, 64), mid_len / win_len) else 0;
    const need_work = head_len + tail_len + n_windows * win_len + (best_pos - min_pos);
    if (need_work > budget) return .{ .match_pos = null, .scanned = @min(probes.len, budget) };

    var scanned: usize = 0;
    if (!std.mem.eql(u32, tokens[0..head_len], prompt[0..head_len])) {
        return .{ .match_pos = null, .scanned = head_len };
    }
    scanned += head_len;

    if (!std.mem.eql(u32, tokens[tail_start..min_pos], prompt[tail_start..min_pos])) {
        return .{ .match_pos = null, .scanned = scanned + tail_len };
    }
    scanned += tail_len;

    if (n_windows > 0) {
        const stride = mid_len / n_windows;
        for (0..n_windows) |w| {
            const off = head_len + w * stride;
            if (!std.mem.eql(u32, tokens[off..][0..win_len], prompt[off..][0..win_len])) {
                return .{ .match_pos = null, .scanned = scanned + (w + 1) * win_len };
            }
        }
        scanned += n_windows * win_len;
    }

    var shared: usize = min_pos;
    while (shared < best_pos and tokens[shared] == prompt[shared]) : (shared += 1) {}
    scanned += (shared - min_pos) + @intFromBool(shared < best_pos);
    return .{ .match_pos = selectMatchPos(live_pos, point_positions, shared, min_pos), .scanned = scanned };
}

fn stepLiveSeatHint(
    best_delta: *?usize,
    scan_budget: *usize,
    tokens: []const u32,
    live_pos: ?usize,
    point_positions: []const usize,
    prompt: []const u32,
    limit: usize,
) bool {
    const cur_limit = if (best_delta.*) |bd| bd - 1 else limit;
    if (cur_limit == 0 or scan_budget.* == 0) return false;
    const res = boundedLiveMatchPos(tokens, live_pos, point_positions, prompt, cur_limit, scan_budget.*);
    scan_budget.* -|= res.scanned;
    if (res.match_pos) |match_pos| {
        const delta = prompt.len -| match_pos;
        if (delta <= cur_limit) {
            best_delta.* = delta;
            if (delta <= 1) return false;
        }
    }
    return scan_budget.* > 0;
}

pub const LiveSeatHint = struct {
    tokens: []const u32,
    live_pos: ?usize,
    points: []const usize,
};

/// Finds the smallest remaining token delta `<= limit` across candidate parked live seats
/// while keeping total comparisons strictly within `max_budget`.
pub fn bestLiveSeatDelta(seats: []const LiveSeatHint, prompt: []const u32, limit: usize, max_budget: usize) ?usize {
    if (prompt.len <= limit or limit == 0 or max_budget == 0) return null;
    var best_delta: ?usize = null;
    var scan_budget: usize = max_budget;
    for (seats) |seat| {
        if (!stepLiveSeatHint(&best_delta, &scan_budget, seat.tokens, seat.live_pos, seat.points, prompt, limit)) break;
    }
    return best_delta;
}

/// Whether a >limit prompt may use parked live seats to estimate a packable delta.
/// `bypass` and `read-only` slots run unseated and never claim a parked seat.
pub fn liveSeatHintEligible(slot: *const sched.SlotConstView) bool {
    return !slot.skip_prefix_cache and !slot.no_store_prefix_cache and
        slot.full_prompt.len <= max_hint_prompt_tokens and slot.cached_tokens == 0;
}

pub fn packedPrefillEligible(slot: *const sched.SlotConstView) bool {
    if (!isEnabled()) return false;
    const xfm = slot.model.trunk orelse return false;
    if (slot.cancelled.load(.acquire) or slot.prefill_driver_started or slot.prefill_hot_matched or
        slot.has_vision_embeddings or slot.has_deferred_media or slot.media_start != null or
        slot.media_chain.len != 0 or slot.mrope_pos != null or slot.top_logprobs != null) return false;
    const req = if (slot.request.*) |*r| r.asConst(.hy4flash, Request) orelse return false else return false;
    if (req.verify != null or req.mrope_ctx != null or slot.cached_tokens != slot.cache.step) return false;
    const limit = @min(packedMaxTokens(xfm), job.PACKED_GROUP_MAX_TAIL);
    const remaining = slot.full_prompt.len -| slot.cached_tokens;
    if (remaining == 0 or limit == 0) return false;
    if (remaining > limit) {
        // Before lookup only a RAM hint is available. Bound work under the queue lock while
        // covering long contexts (>64K..1M); PackedGroup.arrive rechecks actual post-restore spans.
        if (!liveSeatHintEligible(slot)) return false;
        const cache = slot.model.prefix_cache orelse return false;
        const m = state.ofConst(xfm).model orelse return false;
        const hy4_prefix = @import("hy4_prefix.zig");
        const lives = cache.arch.get(.hy4flash, hy4_prefix.Lives) orelse return false;
        const want = slot.cache.config;
        var scan_budget: usize = max_hint_scan_tokens;
        var best_delta: ?usize = null;
        for (m.seats, 0..) |*seat, i| {
            if (i >= lives.recs.len) break;
            if (seat.holder != null) continue;
            const live = &lives.recs[i];
            if (live.vision_key != 0 or live.media_start != null or live.media_chain.items.len != 0) continue;
            if (live.epoch != seat.req.epoch) continue;
            if (seat.req.kv.scheme != want.scheme or seat.req.kv.bits != want.bits or seat.req.kv.group_size != want.group_size) continue;
            var pt_pos: [hy4_prefix.record_point_cap]usize = undefined;
            const n_pts = @min(live.points.items.len, pt_pos.len);
            for (live.points.items[0..n_pts], 0..) |*pt, k| pt_pos[k] = pt.pos;
            const live_pos: ?usize = if (live.version == seat.req.version) seat.req.pos else null;
            if (!stepLiveSeatHint(&best_delta, &scan_budget, live.tokens.items, live_pos, pt_pos[0..n_pts], slot.full_prompt, limit)) break;
        }
        const delta = best_delta orelse return false;
        if (slot.packed_tokens_hint) |out| out.* = delta;
    }
    return supported(xfm);
}

fn copyTokens(tokens: Arr, ids: []u32, vocab: u32) !void {
    try api.eval(tokens);
    switch (mlx.mlx_array_dtype(tokens)) {
        .uint32 => @memcpy(ids, (mlx.mlx_array_data_uint32(tokens) orelse return error.InvalidHy4Input)[0..ids.len]),
        .int32 => {
            const src = mlx.mlx_array_data_int32(tokens) orelse return error.InvalidHy4Input;
            for (ids, src[0..ids.len]) |*dst, id| dst.* = @bitCast(id);
        },
        else => return error.InvalidHy4Input,
    }
    for (ids) |id| if (id >= vocab) return error.InvalidHy4Input;
}

pub fn rollbackRows(rows: []const *Row, prev_spans: []const usize) void {
    for (rows, prev_spans) |row, prev| {
        for (row.spans[prev..row.n_spans]) |*sp| sp.deinit();
        row.n_spans = prev;
    }
}

pub fn forwardPrefillRows(xfm: *trunk.Trunk, tokens: []const Arr, ctxs: []const *trunk.ForwardCtx, rows: []const *Row) !void {
    const n = tokens.len;
    if (n == 0 or n > max_rows or ctxs.len != n or rows.len != n or !supported(xfm)) return error.PackedPrefillUnsupported;
    const m = state.ofConst(xfm).model.?;
    const p = m.plans.?;
    const skip = ctxs[0].skip_lm_head;
    var buf: [max_rows]Group = undefined;
    const groups = buf[0..n];
    var host: [Model.ids_rows]u32 = undefined;
    var total: usize = 0;
    var matching = n >= 2;
    var wide = true;
    for (tokens, ctxs, rows, groups, 0..) |input, ctx, row, *g, i| {
        const shape = api.getShape(input);
        if (shape.len != 2 or shape[0] != 1 or shape[1] <= 0) return error.InvalidHy4Input;
        const len: usize = @intCast(shape[1]);
        if (total + len > packedMaxTokens(xfm)) return error.Hy4RowsWidth;
        const req = state.requestOf(ctx) orelse return error.Hy4NoRequest;
        if (ctx.skip_lm_head != skip or row.n_spans >= row.spans.len or ctx.vision_embeddings != null or
            ctx.batch_slots != null or ctx.capture_hidden != null or ctx.capture_hidden_all != null or
            ctx.capture_layers != null or ctx.capture_ssm_seq or req.verify != null or state.ctxOfConst(ctx).mrope() != null)
            return error.PackedPrefillUnsupported;
        for (groups[0..i], ctxs[0..i], rows[0..i]) |other, prev, output| {
            if (other.request == req or prev.cache == ctx.cache or row == output) return error.Hy4RowsSameRequest;
        }
        if (ctx.cache.step != 0 and req.pos != ctx.cache.step) return error.Hy4CachePositionMismatch;
        const active_kv = if (ctx.cache.step == 0) ctx.cache.config else req.kv;
        if (!std.meta.eql(active_kv, p.kv)) matching = false;
        // Do not change a short verify-shaped projection into a prefill GEMM.
        if (len <= fwd.verify_rows_max) wide = false;
        const ids = host[total..][0..len];
        try copyTokens(input, ids, m.config.vocab);
        g.* = .{ .request = req, .ids = ids };
        total += len;
    }

    var prev_spans: [max_rows]usize = undefined;
    for (rows, 0..) |row, i| prev_spans[i] = row.n_spans;
    // Never replay a partially written group, including after an arena failure.
    errdefer {
        rollbackRows(rows, prev_spans[0..n]);
        for (groups, ctxs) |g, ctx| {
            g.request.reset();
            ctx.cache.step = 0;
        }
    }
    const single_tokens = !skip and total == n and n <= p.joined and n <= fwd.joinedRowsMax();
    if (!matching or (!wide and !single_tokens)) {
        for (groups, tokens, ctxs, rows) |g, input, ctx, row| {
            const out = try @import("arch.zig").forward(xfm, ctx, input);
            row.spans[row.n_spans] = .{ .len = g.ids.len, .logits = out };
            row.n_spans += 1;
        }
        return;
    }
    m.dropAhead();
    for (groups, ctxs) |g, ctx| {
        const lent = m.lend(g.request);
        defer lent.end();
        if (ctx.cache.step == 0) try @import("arch.zig").resetColdRequest(m, g.request, ctx.cache.config);
        const goal = m.forwardReserveGoal(g.request, ctx.cache.end_tokens, g.ids.len);
        if (goal > 0) try m.reserveFor(goal);
        if (m.logits_fixed[0] != null) try m.makeRequestLogits(g.request);
    }
    if (xfm.expert_stream) |engine| engine.beginForward();
    defer if (xfm.expert_stream) |engine| engine.finishForward(total);
    if (single_tokens) {
        try joinedTail(m, groups, rows);
        for (groups, ctxs) |g, ctx| ctx.cache.step = g.request.pos;
        return;
    }
    // Hy4.1 sizes its wide arena single-band (`foldNeed`, band_limit = 0); enter single-band here to match.
    var guard = try p.host.beginWide();
    defer guard.deinit();
    {
        const gemm = try trellis.linear.GemmScope.begin();
        defer gemm.end();
        run(m, groups, host[0..total], rows, skip) catch |e| {
            guard.deinit();
            if (plan_host.dispatch.logArenaRefusal("[hy4-packed]", total, groups[0].request.pos, p.region_rows)) return error.WideFull;
            return e;
        };
    }
    guard.finish() catch |e| {
        if (plan_host.dispatch.logArenaRefusal("[hy4-packed]", total, groups[0].request.pos, p.region_rows)) return error.WideFull;
        return e;
    };
    for (groups, ctxs) |g, ctx| ctx.cache.step = g.request.pos;
    const calls = packed_calls.fetchAdd(1, .monotonic) + 1;
    const reqs = packed_reqs.fetchAdd(n, .monotonic) + n;
    const toks = packed_tokens.fetchAdd(total, .monotonic) + total;
    if (calls == 1 or calls == 10 or calls == 50 or calls % 100 == 0) {
        @import("../log.zig").info("[hy4-packed] engaged: {d} requests, {d} tokens (total: {d} batches, {d} reqs, {d} toks)\n", .{ n, total, calls, reqs, toks });
    }
}

/// Runs `run()` inside a dry probe or dry pipeline warmup with scratch `Row`s, releasing any logits views
/// before the recording scope closes.
pub fn runDryProbe(m: *Model, groups: []const Group, ids: []const u32, skip: bool) !void {
    if (groups.len == 0 or groups.len > max_rows) return error.Hy4RowsWidth;
    var row_buf: [max_rows]Row = @splat(.{});
    var row_ptrs: [max_rows]*Row = undefined;
    for (0..groups.len) |i| row_ptrs[i] = &row_buf[i];
    defer for (row_buf[0..groups.len]) |*r| r.deinit();
    try run(m, groups, ids, row_ptrs[0..groups.len], skip);
}

// The final span often contains just the sampled position per request.
// Use the measured joined decode plan and its per-request logits blocks.
fn joinedTail(m: *Model, groups: []const Group, rows: []const *Row) !void {
    const plans = @import("hy4_plan.zig");
    const p = m.plans.?;
    var buf: [max_rows]joined.Seg = undefined;
    const segs = buf[0..groups.len];
    for (segs, groups) |*seg, g| seg.* = .{ .request = g.request, .id = g.ids[0] };
    var guard = try plans.beginJoined(m, segs);
    defer guard.deinit();
    const run_err: ?anyerror = blk: {
        const gemm = trellis.linear.GemmScope.begin() catch |e| break :blk e;
        defer gemm.end();
        const logits = joined.extendRows(m, segs) catch |e| break :blk e;
        defer api.free(logits);
        for (segs, rows, 0..) |seg, row, i| {
            const out = joined.writeGroupBlock(seg.request, logits, @intCast(i), @intCast(i + 1), m.logits_rows, m.s) catch |e| break :blk e;
            row.spans[row.n_spans] = .{ .len = 1, .logits = out };
            row.n_spans += 1;
        }
        break :blk null;
    };
    if (run_err) |e| {
        guard.deinit();
        if (plan_host.dispatch.logArenaRefusal("[hy4-packed]", segs.len, segs[0].request.pos, p.region_rows)) return error.WideFull;
        return e;
    }
    plans.endJoined(&guard, segs) catch |e| {
        if (plan_host.dispatch.logArenaRefusal("[hy4-packed]", segs.len, segs[0].request.pos, p.region_rows)) return error.WideFull;
        return e;
    };
    if (!api.engine.dryOn()) try api.engine.submit();
}

const Prefetch = @import("../engram_types.zig").Prefetch;

fn engramRows(m: *Model, groups: []const Group, ids: []const u32, pf: *?*Prefetch) !?Model.EngramRows {
    const hash = m.hash orelse return null;
    const env = m.kvEnv();
    const stride = hash.n_layers * hash.cols();
    const mixed = try m.gpa.alloc(u32, ids.len * stride);
    defer m.gpa.free(mixed);
    const comp = try m.gpa.alloc(u32, ids.len);
    defer m.gpa.free(comp);
    const live = try m.gpa.alloc(f32, ids.len);
    errdefer m.gpa.free(live);
    for (ids, comp, live) |id, *c, *v| {
        c.* = env.historyId(id);
        v.* = if (env.engramId(id) == m.config.engram.pad_id) 0 else 1;
    }
    var at: usize = 0;
    for (groups) |g| {
        const end = at + g.ids.len;
        hash.rows(g.request.history.items, comp[at..end], mixed[at * stride .. end * stride]);
        at = end;
    }
    const out = try m.gpa.alloc(u32, mixed.len);
    joined.transposeEngram(out, mixed, ids.len, hash.n_layers, hash.cols());
    if (!api.engine.dryOn() and hash.n_layers != 0 and m.engram_store.len == hash.n_layers)
        pf.* = joined.startMissingEngram(m, mixed, out, ids.len, hash.cols());
    return .{ .ids = out, .live = live };
}

/// Resets per-forward DFly2.1 selection/journal and hidden handover fields on `req` before packed layers run,
/// matching solo `hy4_model.forwardSpliced` (including `picks_held` and `picks_cut` on `9..64`-tok spans).
pub fn prepareGroupRequest(req: *Request, keep_hidden: bool) void {
    req.dropPicks();
    req.picks_held = @splat(0);
    req.picks_cut = @splat(0);
    if (!keep_hidden) req.dropHidden();
}

fn attention(m: *Model, groups: []const Group, l: usize, hs: Arr, pre: *?fwd.Mixed) !Model.Front {
    const layer = &m.layers[l];
    const c = m.config;
    const hc: c_int = @intCast(c.hc_mult);
    var ys: [max_rows]Model.PackedAttn = @splat(.{});
    var made: usize = 0;
    defer for (ys[0..made]) |*y| y.deinit();
    var post_a: Arr = api.none;
    defer api.free(post_a);
    {
        var mix_o: Ops = .{ .s = m.s };
        defer mix_o.deinit();
        const mixed = pre.* orelse try fwd.mixNorm(&mix_o, hs, layer.mix_attn, hc, c.hc_magnitude, c.hc_eps, c.eps, layer.input_norm);
        post_a = try Ops.share(mixed.post);
        var at: c_int = 0;
        for (groups) |g| {
            const lent = m.lend(g.request);
            defer lent.end();
            const t: c_int = @intCast(g.ids.len);
            const p0: c_int = @intCast(g.request.pos);
            var seg: Ops = .{ .s = m.s };
            defer seg.deinit();
            const local: fwd.Mixed = .{
                .post = try seg.slice(mixed.post, 0, at, at + t),
                .x = try seg.slice(mixed.x, 0, at, at + t),
            };
            // The existing wide attention owns RoPE, causal masks, SWA ring, DSA pooling and DFly picks.
            // Keeping only `[t, D]` `y` avoids holding per-request `[t, HC, D]` expansions across the loop.
            ys[made] = try m.layerAttnPacked(l, try seg.slice(hs, 0, at, at + t), local, t, p0 + t, p0);
            made += 1;
            at += t;
        }
    }
    // Release `pre.x` (`[T, D]` f32 = 12 MiB at T=1024) before concatenating `ys` and running Phase 3.
    kv.freeMixed(pre.*);
    pre.* = null;

    var all_unnormed = made > 0;
    const first_dt = if (made > 0) api.dtype(ys[0].y) else .float32;
    for (ys[0..made]) |part| {
        if (!part.unnormed or api.dtype(part.y) != first_dt) {
            all_unnormed = false;
            break;
        }
    }
    var y_all: Arr = api.none;
    defer api.free(y_all);
    {
        var jo: Ops = .{ .s = m.s };
        defer jo.deinit();
        var parts: [max_rows]Arr = undefined;
        if (all_unnormed) {
            for (ys[0..made], 0..) |part, i| parts[i] = part.y;
        } else {
            for (ys[0..made], 0..) |part, i| {
                parts[i] = if (part.unnormed)
                    try fwd.norm(&jo, part.y, layer.attn.post_norm, layer.geometry.eps)
                else
                    part.y;
            }
        }
        y_all = try jo.result(if (made == 1) parts[0] else try jo.concat(parts[0..made], 0));
    }
    for (ys[0..made]) |*y| y.deinit();
    made = 0;

    // One whole-batch Phase 3 expand/mix/norm matches solo peak scratch (no `+60 MiB` double-front spike).
    var o: Ops = .{ .s = m.s };
    defer o.deinit();
    const em = try fwd.expandWhole(
        &o,
        hs,
        post_a,
        y_all,
        if (all_unnormed) .unnormed else .normed,
        layer.attn,
        layer.geometry.eps,
        layer.mix_ffn,
        hc,
        c.hc_magnitude,
        c.hc_eps,
        c.eps,
        layer.post_norm,
    );
    var front: Model.Front = .{ .mid = api.none, .post = api.none, .x = api.none };
    errdefer front.deinit();
    try api.set(&front.mid, em.m);
    try api.set(&front.post, em.mixed.post);
    try api.set(&front.x, em.mixed.x);
    return front;
}

fn run(m: *Model, groups: []const Group, ids: []const u32, rows: []const *Row, skip: bool) !void {
    const prev = Model.beginPass(.prefill, groups.len, ids.len);
    defer _ = api.engine.setPassPhase(prev);
    defer hy4_moe.dropLastMoeAcc(&m.last_moe_acc);
    for (groups) |g| prepareGroupRequest(g.request, m.keep_hidden);
    var pf: ?*Prefetch = null;
    const hashes = try engramRows(m, groups, ids, &pf);
    defer if (hashes) |h| h.deinit(m.gpa);
    defer if (pf) |p| p.finish();
    var hs = try m.embedStreams(ids);
    defer api.free(hs);
    var ahead: ?fwd.Mixed = null;
    defer kv.freeMixed(ahead);
    for (0..m.config.layers) |l| {
        const exact = api.engine.exactF32();
        defer exact.end();
        if (m.layers[l].engram != null and hashes != null) {
            const h = try m.engramDeltaWith(l, hs, hashes, @intCast(ids.len), pf);
            api.free(hs);
            hs = h;
        }
        const front = try attention(m, groups, l, hs, &ahead);
        defer front.deinit();
        api.free(hs);
        hs = api.none;
        const fuse = l + 1 < m.config.layers and (m.layers[l + 1].engram == null or hashes == null);
        const passed = try m.finishLayer(l, front, fuse);
        hs = passed.hs;
        ahead = passed.next;
    }
    hy4_moe.dropLastMoeAcc(&m.last_moe_acc);
    var at: c_int = 0;
    for (groups, rows) |g, row| {
        const lent = m.lend(g.request);
        defer lent.end();
        var o: Ops = .{ .s = m.s };
        defer o.deinit();
        const end = at + @as(c_int, @intCast(g.ids.len));
        const local = try o.slice(hs, 0, at, end);
        if (m.keep_hidden) try kv.keepHidden(m.kvEnv(), g.request.kvMut(), local);
        const out = if (skip or !m.hasLmHead()) api.none else blk: {
            const logits = try m.readoutStreams(local, .last);
            defer api.free(logits);
            break :blk try joined.writeGroupBlock(g.request, logits, 0, 1, m.logits_rows, m.s);
        };
        row.spans[row.n_spans] = .{ .len = g.ids.len, .logits = out };
        row.n_spans += 1;
        try m.submitState(if (out.ctx != null) out else local);
        try kv.appendHistory(m.kvEnv(), g.request.kvMut(), g.ids);
        g.request.pos += g.ids.len;
        at = end;
    }
}

test "hy4 packed prefill Engram hashes restart at each restored history" {
    const testing = std.testing;
    const cfg = @import("hy4_config.zig");
    const config = try cfg.parseText(cfg.release_config);
    const e = config.engram;
    const primes = e.explicitPrimes();
    const m = try testing.allocator.create(Model);
    defer testing.allocator.destroy(m);
    m.* = .{
        .gpa = testing.allocator,
        .config = config,
        .s = .{ .ctx = null },
        .embed = api.none,
        .lm_head = api.none,
        .final_norm = api.none,
        .head_mix = .{ .fn_ = api.none, .base = api.none, .scale = api.none },
        .hash = try @import("../engram_types.zig").Hash.initWithPrimes(e.toGeometry(config.vocab), e.pad_id, &primes),
    };
    const reqs = try m.gpa.alloc(Request, 2);
    defer m.gpa.free(reqs);
    const flat = [_]u32{ 5, 6, 7, 5, 6, config.image_id, 4 };
    const groups = [_]Group{
        .{ .request = &reqs[0], .ids = flat[0..3] },
        .{ .request = &reqs[1], .ids = flat[3..] },
    };
    for (reqs) |*r| r.* = try Request.init(m.gpa, 0);
    defer for (reqs) |*r| r.history.deinit(m.gpa);
    try reqs[0].history.appendSlice(m.gpa, &.{ 101, 102 });
    try reqs[1].history.appendSlice(m.gpa, &.{ 201, 202 });
    var pf: ?*Prefetch = null;
    const packed_rows = (try engramRows(m, &groups, &flat, &pf)).?;
    defer packed_rows.deinit(m.gpa);
    try testing.expect(pf == null);
    const cols = m.hash.?.cols();
    var at: usize = 0;
    for (groups) |group| {
        const solo = (try m.engramRowsAfter(group.request.history.items, group.ids)).?;
        defer solo.deinit(m.gpa);
        const len = group.ids.len;
        try testing.expectEqualSlices(f32, solo.live, packed_rows.live[at..][0..len]);
        for (0..e.n) |module| {
            const start = (module * flat.len + at) * cols;
            try testing.expectEqualSlices(u32, solo.ids[module * len * cols ..][0 .. len * cols], packed_rows.ids[start..][0 .. len * cols]);
        }
        at += len;
    }
}

test "hy4 packed prefill prepareGroupRequest resets stale DFly2.1 picks_held, picks_cut, and journal_rows" {
    const testing = std.testing;
    var req = try Request.init(testing.allocator, 0);
    defer req.deinit();
    req.picks_held[0] = 17;
    req.picks_held[41] = 64;
    req.picks_cut[0] = 9;
    req.picks_cut[41] = 32;
    req.journal_rows = 48;
    prepareGroupRequest(&req, true);
    for (req.picks_held) |h| try testing.expectEqual(@as(u8, 0), h);
    for (req.picks_cut) |c| try testing.expectEqual(@as(u8, 0), c);
    try testing.expectEqual(@as(usize, 0), req.journal_rows);
}
