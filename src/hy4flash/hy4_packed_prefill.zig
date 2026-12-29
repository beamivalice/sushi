//! Ragged text prefill. Attention binds one request at a time. The HC streams,
//! Engram lookups and FFN use the concatenation of the unpadded token spans.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../tensor.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const plan = @import("../tensor/plan/plan_api.zig");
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
const fwd = @import("hy4_forward_call.zig").fwd;
const Group = joined.Group;
const Arr = api.Arr;
const max_rows = job.PACKED_GROUP_MAX_ROWS;
var enabled: ?bool = null;
var logged = false;
var packed_calls: u64 = 0;
var packed_reqs: u64 = 0;
var packed_tokens: u64 = 0;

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

pub fn packedPrefillEligible(slot: *const sched.SlotConstView) bool {
    if (!@import("../io_util.zig").diagEnvOnCached(&enabled, "SUSHI_HY4_PACKED_PREFILL")) return false;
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
        // Before lookup only a RAM hint is available. Bound work under the
        // queue lock while covering long contexts (>64K); PackedGroup.arrive rechecks
        // actual post-restore spans.
        if (slot.full_prompt.len > 1_048_576 or slot.cached_tokens != 0) return false;
        const cache = slot.model.prefix_cache orelse return false;
        const m = state.ofConst(xfm).model orelse return false;
        const lives = cache.arch.get(.hy4flash, @import("hy4_prefix.zig").Lives) orelse return false;
        for (m.seats, 0..) |*seat, i| {
            if (seat.holder != null) continue;
            const live = &lives.recs[i];
            if (live.media_start != null or live.media_chain.items.len != 0) continue;
            if (live.tokens.items.len + limit < remaining) continue;
            const match = live.servesIdx(&seat.req, slot.cache.config, slot.full_prompt, slot.has_tools, remaining) orelse continue;
            if (remaining -| match.pos <= limit) {
                if (slot.packed_tokens_hint) |out| out.* = remaining -| match.pos;
                break;
            }
        } else return false;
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

    // Never replay a partially written group, including after an arena failure.
    errdefer for (groups, ctxs) |g, ctx| {
        g.request.reset();
        ctx.cache.step = 0;
    };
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
        const lent = m.enterForward(g.request);
        defer lent.endForward();
        if (ctx.cache.step == 0) try @import("arch.zig").resetColdRequest(m, g.request, ctx.cache.config);
        try m.reserveFor(@max(g.request.reach, ctx.cache.end_tokens, g.request.pos + g.ids.len));
    }
    if (xfm.expert_stream) |engine| engine.beginForward();
    defer if (xfm.expert_stream) |engine| engine.finishForward(total);
    if (single_tokens) {
        try joinedTail(m, groups, rows);
        for (groups, ctxs) |g, ctx| ctx.cache.step = g.request.pos;
        return;
    }
    var guard = try p.host.beginWideBand(plan.region.wide_band_limit);
    defer guard.deinit();
    {
        const gemm = try trellis.linear.GemmScope.begin();
        defer gemm.end();
        try run(m, groups, host[0..total], rows, skip);
    }
    try guard.finish();
    for (groups, ctxs) |g, ctx| ctx.cache.step = g.request.pos;
    packed_calls += 1;
    packed_reqs += n;
    packed_tokens += total;
    if (!logged or packed_calls == 10 or packed_calls == 50 or packed_calls % 100 == 0) {
        logged = true;
        @import("../log.zig").info("[hy4-packed] engaged: {d} requests, {d} tokens (total: {d} batches, {d} reqs, {d} toks)\n", .{ n, total, packed_calls, packed_reqs, packed_tokens });
    }
}

// The final span often contains just the sampled position per request.
// Use the measured joined decode plan and its per-request logits blocks.
fn joinedTail(m: *Model, groups: []const Group, rows: []const *Row) !void {
    const plans = @import("hy4_plan.zig");
    var buf: [max_rows]joined.Seg = undefined;
    const segs = buf[0..groups.len];
    for (segs, groups) |*seg, g| seg.* = .{ .request = g.request, .id = g.ids[0] };
    var guard = try plans.beginJoined(m, segs);
    defer guard.deinit();
    {
        const gemm = try trellis.linear.GemmScope.begin();
        defer gemm.end();
        const logits = try joined.extendRows(m, segs);
        defer api.free(logits);
        for (segs, rows, 0..) |seg, row, i| {
            const out = try joined.writeGroupBlock(seg.request, logits, @intCast(i), @intCast(i + 1), m.logits_rows, m.s);
            row.spans[row.n_spans] = .{ .len = 1, .logits = out };
            row.n_spans += 1;
        }
    }
    try plans.endJoined(&guard, segs);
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

fn concatFront(o: *Ops, fronts: []const Model.Front, comptime field: []const u8) !Arr {
    var parts: [max_rows]Arr = undefined;
    for (fronts, 0..) |front, i| parts[i] = @field(front, field);
    return o.result(try o.concat(parts[0..fronts.len], 0));
}

fn attention(m: *Model, groups: []const Group, l: usize, hs: Arr, pre: ?fwd.Mixed) !Model.Front {
    const layer = &m.layers[l];
    const c = m.config;
    var o: Ops = .{ .s = m.s };
    defer o.deinit();
    const mixed = pre orelse try fwd.mixNorm(&o, hs, layer.mix_attn, @intCast(c.hc_mult), c.hc_magnitude, c.hc_eps, c.eps, layer.input_norm);
    var fronts: [max_rows]Model.Front = undefined;
    var made: usize = 0;
    defer for (fronts[0..made]) |f| f.deinit();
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
        // The existing wide front owns RoPE, causal masks, SWA ring, DSA
        // pooling and DFly picks. No key from a peer is in its address range.
        fronts[made] = try m.layerFrontWith(l, try seg.slice(hs, 0, at, at + t), local, null, t, p0 + t, p0, null, null);
        made += 1;
        at += t;
    }
    const mid = try concatFront(&o, fronts[0..made], "mid");
    errdefer api.free(mid);
    const post = try concatFront(&o, fronts[0..made], "post");
    errdefer api.free(post);
    return .{ .mid = mid, .post = post, .x = try concatFront(&o, fronts[0..made], "x") };
}

fn run(m: *Model, groups: []const Group, ids: []const u32, rows: []const *Row, skip: bool) !void {
    const prev = Model.beginPass(.prefill, groups.len, ids.len);
    defer _ = api.engine.setPassPhase(prev);
    for (groups) |g| {
        g.request.dropPicks();
        if (!m.keep_hidden) g.request.dropHidden();
    }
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
        if (m.layers[l].engram) |e| if (hashes != null) {
            if (m.ane) |*a| if (e.module > 0 and a.willTake(ids.len)) {
                if (ahead) |ah| {
                    try api.evalAll(&.{ hs, ah.post, ah.x });
                } else {
                    try api.eval(hs);
                }
            };
            const h = try m.engramDeltaWith(l, hs, hashes, @intCast(ids.len), pf);
            api.free(hs);
            hs = h;
        };
        const front = try attention(m, groups, l, hs, ahead);
        defer front.deinit();
        kv.freeMixed(ahead);
        ahead = null;
        api.free(hs);
        hs = api.none;
        const fuse = l + 1 < m.config.layers and (m.layers[l + 1].engram == null or hashes == null);
        const passed = try m.finishLayer(l, front, fuse);
        hs = passed.hs;
        ahead = passed.next;
    }
    var at: c_int = 0;
    for (groups, rows) |g, row| {
        const lent = m.lend(g.request);
        defer lent.end();
        var o: Ops = .{ .s = m.s };
        defer o.deinit();
        const end = at + @as(c_int, @intCast(g.ids.len));
        const local = try o.slice(hs, 0, at, end);
        if (m.keep_hidden) try kv.keepHidden(m.kvEnv(), g.request.kvMut(), local);
        const out = if (skip) api.none else blk: {
            const logits = try m.readoutStreams(local, .last);
            defer api.free(logits);
            break :blk try joined.writeGroupBlock(g.request, logits, 0, 1, m.logits_rows, m.s);
        };
        row.spans[row.n_spans] = .{ .len = g.ids.len, .logits = out };
        row.n_spans += 1;
        try m.submitState(if (skip) local else out);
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
