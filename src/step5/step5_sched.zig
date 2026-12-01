//! Step-5-Preview as the scheduler sees it: joined plain decode ticks up to `step5_plan.joinedRows`,
//! per-request seat lifecycle, SSD-first write-through restore points, and D97 hosted narrow execution.
const std = @import("std");
const model = @import("../model.zig");
const mlx = @import("../mlx.zig");
const kv_quant = @import("../kv_quant.zig");
const step5_model = @import("step5_model.zig");
const step5_prefix = @import("step5_prefix.zig");
const step5_plan = @import("step5_plan.zig");
const step5_flags = @import("step5_flags.zig");
const step5_state = @import("step5_state.zig");
const step5_forward = @import("step5_forward.zig");
const Slot = @import("../scheduler.zig").Slot;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Trunk = @import("../trunk.zig").Trunk;
const ForwardCtx = @import("../model_handle.zig").ForwardCtx;
const sched = @import("../arch/sched.zig");
const arch_handle = @import("../arch/handle.zig");
const group_sched = @import("../group_sched.zig");
const Generator = @import("../generate.zig").Generator;

pub fn initRequest(allocator: std.mem.Allocator, config: *const model.ModelConfig) !?step5_model.Request {
    if (config.step5) |c| return step5_model.Request.initServed(allocator, c, @import("../bills.zig").configuredKvQuantFor(config));
    return try step5_model.Request.init(allocator, 0);
}

fn slotRequest(slot: *Slot) ?*step5_model.Request {
    return if (slot.request) |*r| r.as(.step5) else null;
}

fn lendSlot(slot: *Slot) ?step5_model.Model.Lent {
    const xfm = arch_handle.trunk(slot.model.handle orelse return null);
    const m = xfm.arch_state.step5.model orelse return null;
    if (!m.serves_requests) return null;
    return m.lendFor(slotRequest(slot));
}

pub fn facts(config: *const model.ModelConfig) sched.Facts {
    _ = config;
    return .{ .always_write_through = true };
}

pub fn checkKvQuant(kv: kv_quant.KVQuantConfig) !void {
    if (step5_flags.storesKv(kv)) return;
    @import("../log.zig").err("step5_vl: KV at {s} {d} bits is not served: BF16, kv8, kv6, or kv4 affine\n", .{ @tagName(kv.scheme), kv.bits });
    return error.Step5KvWidthUnsupported;
}

pub fn writeThrough(
    hc: *@import("../prefix_cache.zig").HotPrefixCache,
    slot: *Slot,
    entry_id: *?u64,
    prompt: []const u32,
    media: @import("../prefix_cache.zig").MediaStamp,
    cps: []@import("../trunk.zig").SSMCheckpoint,
    prompt_end: bool,
    s: mlx.mlx_stream,
) bool {
    _ = entry_id;
    const m = arch_handle.trunk(slot.model.handle orelse return false).arch_state.step5.model orelse return false;
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    hc.commit_media_chain = slot.media_chain;
    step5_prefix.writeThrough(hc, m, &slot.cache, prompt, slot.has_tools, media, slot.restored_disk, cps, if (prompt_end) .prompt_end else .chunk, s);
    return true;
}

pub fn flushResident(entry: *@import("../model_registry.zig").LoadedModel, why: []const u8) void {
    const hc = if (entry.prefix_cache) |*p| p else return;
    const xfm = arch_handle.trunk(entry.handle orelse return);
    const m = xfm.arch_state.step5.model orelse return;
    if (m.serves_requests) return step5_prefix.flushSeats(hc, m, why);
    step5_prefix.flushLive(hc, m, why);
}

pub fn batches(config: *const model.ModelConfig) bool {
    return coolerRows(config).rows > 1;
}

pub fn allowsHostedNarrow(slot: *const Slot) bool {
    const h = slot.model.handle orelse return false;
    if (!arch_handle.onEngine(h, slot.model.config)) return true;
    const xfm = arch_handle.trunk(h);
    const m = xfm.arch_state.step5.model orelse return false;
    const p = m.plans orelse return false;
    if (p.host.narrow_arena == null) return false;
    return std.meta.eql(slot.cache.config, p.kv);
}

/// A joined tick's draws on the planned narrow sample arena: delegates to `arch/cooler.sampleJoinedRows`.
pub fn sampleJoinedRows(
    xfm: *Trunk,
    gens: []const *Generator,
    rows: []const mlx.mlx_array,
    params: []@import("../sampler.zig").SamplingParams,
    out: []i32,
) !bool {
    const m = xfm.arch_state.step5.model orelse return false;
    const p = m.plans orelse return false;
    const batch_cap: usize = if (p.sample.rows_max >= 2) p.sample.rows_max else if (m.logits_rows >= 2) p.joined else 0;
    return @import("../arch/cooler.zig").sampleJoinedRows(xfm, &p.sample, batch_cap, gens, rows, params, out);
}

pub fn coolerRows(config: *const model.ModelConfig) sched.CoolerRows {
    const c = config.step5;
    const exclusive_why = "its routed experts stream from SSD with fewer than 2 * top_k cached slots per layer, or its decode runs off Sushi Cooler";
    return sched.joinedCoolerRows(.{
        .expert_resident = config.expert_resident,
        .experts = if (c) |s| s.moe_num_experts else 0,
        .top_k = if (c) |s| s.moe_top_k else 0,
        .cache_slots = config.expert_cache_slots,
        .on_engine = @import("../cooler_side.zig").onEngine(config),
        .resident_note = "each row its own request's exact step; a next turn restores from the SSD tier",
        .streamed_note = "streamed expert cache holds >= 2 * top_k slots/layer; joined rows amortize dense trunk and coalesce SSD fills",
        .streamed_why = exclusive_why,
        .mlx_why = exclusive_why,
    });
}

pub fn rowCap(config: *const model.ModelConfig) ?usize {
    return group_sched.rowCapFrom(coolerRows(config).rows);
}

pub fn padsBatch(config: *const model.ModelConfig) bool {
    _ = config;
    return false;
}

pub const joined_rows_min: usize = 2;

pub fn modelBatches(xfm: *const Trunk) bool {
    const m = xfm.arch_state.step5.model orelse return false;
    return m.serves_requests;
}

pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
    const m = xfm.arch_state.step5.model orelse return true;
    if (!m.serves_requests) return true;
    const r = step5_state.requestOf(ctx) orelse return false;
    return r.pos > 0;
}

pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?sched.BatchArm {
    for (ctxs) |ctx| if (!readyToBatch(xfm, ctx)) return null;
    return .{ .moe_positions = false, .advances_offset = true };
}

const max_rows: usize = group_sched.max_rows;

fn resetPlainBatchedOnError(m: *step5_model.Model, ctxs: []const *ForwardCtx, segs: []const step5_model.Model.Seg) void {
    for (ctxs, segs) |ctx, sg| {
        const lent = m.lend(sg.request);
        defer lent.end();
        m.reset();
        ctx.cache.step = 0;
    }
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
    _ = .{ sch, rope_offsets, arm, hidden_rows };
    const m = xfm.arch_state.step5.model orelse return error.Step5ModelMissing;
    const n = ctxs.len;
    if (n < joined_rows_min or n > @as(usize, @intCast(step5_forward.joinedRowsMax()))) return error.Step5RowsWidth;
    var segs: [max_rows]step5_model.Model.Seg = undefined;
    for (ctxs, next_tokens, 0..) |ctx, t, i| {
        segs[i] = .{ .request = step5_state.requestOf(ctx) orelse return error.Step5NoRequest, .id = t };
    }
    if (@import("builtin").is_test) step5_state.joined_ticks_for_test += 1;
    const nax_ok = group_sched.batchAllowsLmHeadNax(m.lm_head.stq != null, batch.*, n);

    if (m.plans != null) {
        const GemmScope = @import("sushi_exl3").linear.GemmScope;
        var extended = false;
        errdefer if (extended) resetPlainBatchedOnError(m, ctxs, segs[0..n]);
        var narrow = try step5_plan.beginJoined(m, segs[0..n]);
        defer narrow.deinit();
        const out = blk: {
            const scope = try GemmScope.begin();
            defer scope.end();
            if (xfm.expert_stream) |engine| engine.beginForward();
            extended = true;
            const joined = blk_j: {
                const push_nax = if (nax_ok) m.pushRowsLmHeadNax(true) else null;
                defer if (push_nax) |p| p.end();
                defer if (xfm.expert_stream) |engine| engine.finishForward(n);
                break :blk_j try m.extendRows(segs[0..n]);
            };
            defer _ = mlx.mlx_array_free(joined);
            break :blk try rowsIntoRequests(allocator, joined, segs[0..n], m.logits_rows, xfm.s);
        };
        errdefer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            allocator.free(out);
        }
        try step5_plan.endJoined(&narrow, segs[0..n]);
        for (ctxs, segs[0..n]) |ctx, sg| ctx.cache.step = sg.request.pos;
        return out;
    }

    var extended = false;
    errdefer if (extended) resetPlainBatchedOnError(m, ctxs, segs[0..n]);
    if (xfm.expert_stream) |engine| engine.beginForward();
    defer if (xfm.expert_stream) |engine| engine.finishForward(n);
    extended = true;
    const joined = blk_j: {
        const push_nax = if (nax_ok) m.pushRowsLmHeadNax(true) else null;
        defer if (push_nax) |p| p.end();
        break :blk_j try m.extendRows(segs[0..n]);
    };
    defer _ = mlx.mlx_array_free(joined);
    const out = try group_sched.rowsOf(allocator, joined, n, xfm.s);
    for (ctxs, segs[0..n]) |ctx, sg| ctx.cache.step = sg.request.pos;
    return out;
}

fn rowsIntoRequests(allocator: std.mem.Allocator, joined: mlx.mlx_array, segs: []const step5_model.Model.Seg, block_rows: c_int, s: mlx.mlx_stream) ![]mlx.mlx_array {
    const out = try allocator.alloc(mlx.mlx_array, segs.len);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |o| _ = mlx.mlx_array_free(o);
        allocator.free(out);
    }
    for (segs, 0..) |sg, i| {
        out[i] = try step5_model.writeGroupBlock(sg.request, joined, @intCast(i), @intCast(i + 1), block_rows, s);
        made = i + 1;
    }
    return out;
}

pub fn cancelledNeedsCheckpoints() bool {
    return true;
}

pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?sched.RestoreTarget {
    const m = xfm.arch_state.step5.model orelse return null;
    if (m.serves_requests) {
        std.debug.assert(m.bound == null);
        if (slotRequest(slot)) |r| if (slot.model.prefix_cache) |*hc| {
            const rule: @import("../prefix_cache.zig").MediaRule = .{ .vision_key = slot.vision_key, .media_start = slot.media_start, .chain = slot.media_chain };
            step5_prefix.seatRequest(hc, m, r, slot.cache.config, slot.full_prompt, slot.has_tools, rule.limits(), slot.request_id);
        };
        _ = m.lendFor(slotRequest(slot));
    }
    {
        const r = m.req();
        if (r.pos == 0 and !std.meta.eql(r.kv, slot.cache.config)) {
            r.kv = slot.cache.config;
            r.reset();
        }
        const had = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had);
        reserveSlot(m, slot, xfm) catch |e|
            @import("../log.zig").warn("[step5-prefix] the request's state was not reserved before its lookup ({t}): its restore reserves it req={d}\n", .{ e, slot.request_id });
    }
    return .{ .rec = @import("../arch/prefix.zig").recurrent("step5", m), .log_tag = "[step5-prefix]" };
}

fn reserveSlot(m: *step5_model.Model, slot: *Slot, xfm: *Trunk) !void {
    try step5_prefix.reserveRequest(m, slot.full_prompt.len, slot.max_tokens, group_sched.slotPastEnd(slot, xfm));
}

pub fn restorePause(slot: *Slot, xfm: *Trunk) void {
    const m = xfm.arch_state.step5.model orelse return;
    if (!m.serves_requests) return;
    std.debug.assert(m.bound == slotRequest(slot));
    m.unbind(null);
}

pub fn restoreResume(slot: *Slot, xfm: *Trunk) void {
    const m = xfm.arch_state.step5.model orelse return;
    if (!m.serves_requests) return;
    std.debug.assert(m.bound == null);
    _ = m.lendFor(slotRequest(slot));
}

const RestoreHooks = struct {
    pub const log_tag = "[step5-prefix]";
    pub fn modelOf(xfm: *Trunk) ?*step5_model.Model {
        return xfm.arch_state.step5.model;
    }
    pub fn servesMulti(m: *step5_model.Model) bool {
        return m.serves_requests;
    }
    pub fn onEngine(_: *step5_model.Model) bool {
        return true;
    }
    pub fn assertBound(m: *step5_model.Model, slot: *Slot) void {
        std.debug.assert(m.bound == slotRequest(slot));
    }
    pub fn clearLiveAndReset(slot: *Slot, m: *step5_model.Model) void {
        if (slot.model.prefix_cache) |*hc| if (step5_prefix.liveFor(hc, m)) |live| live.clear(m);
        m.reset();
    }
    pub fn reserveSlot(m: *step5_model.Model, slot: *Slot, xfm: *Trunk) !void {
        return step5_prefix.reserveRequest(m, slot.full_prompt.len, slot.max_tokens, group_sched.slotPastEnd(slot, xfm));
    }
    pub fn heldBytes(m: *step5_model.Model) u64 {
        return if (m.liveReqConst() catch null) |r| step5_prefix.requestHeldBytes(r) else 0;
    }
    pub fn storesExceed(m: *step5_model.Model, end: usize) bool {
        return m.storesExceed(end);
    }
    pub fn unbind(m: *step5_model.Model) void {
        m.unbind(null);
    }
};

pub fn restoreEnd(slot: *Slot, xfm: *Trunk) void {
    group_sched.restoreEnd(RestoreHooks, slot, xfm);
}

pub fn parkedBesideLive(entry: *@import("../model_registry.zig").LoadedModel) u64 {
    const xfm = arch_handle.trunk(entry.handle orelse return 0);
    const m = xfm.arch_state.step5.model orelse return 0;
    return if (m.serves_requests) step5_prefix.parkedBytes(m, null) else 0;
}

pub fn parkState(slot: *Slot) void {
    const xfm = arch_handle.trunk(slot.model.handle orelse return);
    const m = xfm.arch_state.step5.model orelse return;
    const r = slotRequest(slot) orelse return;
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    const seat_idx = r.seat orelse {
        if (!m.serves_requests) return;
        const had_bytes = step5_prefix.requestHeldBytes(r) > 0;
        r.reset();
        if (had_bytes or mlx.engine.poolFree() > 0) group_sched.syncAndTrim();
        return;
    };
    const hc = if (slot.model.prefix_cache) |*p| p else {
        const had_bytes = step5_prefix.requestHeldBytes(r) > 0;
        r.reset();
        m.parkSeat(r);
        if (had_bytes or mlx.engine.poolFree() > 0) group_sched.syncAndTrim();
        return;
    };
    const live = &hc.arch.step5.recs[seat_idx];
    const reusable = blk: {
        if (slot.error_code != null or r.marked) break :blk false;
        if (r.pos == 0 or live.tokens.items.len == 0 or live.epoch != r.epoch) break :blk false;
        if (live.version == r.version and r.pos <= live.tokens.items.len) break :blk true;
        const bound = @min(live.tokens.items.len, r.pos);
        for (live.points.items) |*p| if (p.pos <= bound and r.holdsPoint(p)) break :blk true;
        break :blk false;
    };
    if (!reusable) {
        const had_bytes = step5_prefix.requestHeldBytes(r) > 0;
        {
            const lent = m.lend(r);
            defer lent.end();
            live.clear(m);
            m.reset();
        }
        if (had_bytes or mlx.engine.poolFree() > 0) group_sched.syncAndTrim();
    }
    m.parkSeat(r);
    const had_logits = r.logits_fixed[0] != null or r.logits_fixed[1] != null;
    if (had_logits) r.freeLogits();
    if (had_logits or mlx.engine.poolFree() > 0) group_sched.syncAndTrim();
}

pub fn publishLive(sch: *Scheduler, slot: *Slot, hc: *@import("../prefix_cache.zig").HotPrefixCache, tokens: []const u32) void {
    const xfm = arch_handle.trunk(slot.model.handle orelse return);
    const m = xfm.arch_state.step5.model orelse return;
    const media = @import("../prefix_cache.zig").MediaStamp.of(slot.vision_key, slot.media_start);
    const lent = lendSlot(slot);
    defer if (lent) |l| l.end();
    hc.commit_media_chain = slot.media_chain;
    const live = step5_prefix.liveFor(hc, m) orelse return step5_prefix.writeEndPoint(hc, m, &slot.cache, tokens, slot.has_tools, media, slot.restored_disk);
    step5_prefix.publishLive(hc, m, tokens, slot.has_tools, media);
    if (live.unflushed(if (hc.disk) |*d| d else null)) sch.live_unflushed.store(true, .release);
}

fn entryLedger(entry: *const @import("../model_registry.zig").LoadedModel, xfm: *const Trunk) ?*const @import("../ledger.zig").Ledger {
    if (entry.config) |c| if (c.static_ledger) |l| return l;
    return xfm.config.static_ledger;
}

pub fn modelStateBytes(slot: *const Slot) u64 {
    const xfm = arch_handle.trunk(slot.model.handle orelse return 0);
    const m = xfm.arch_state.step5.model orelse return 0;
    if (m.serves_requests) return 0;
    return step5_prefix.heldBytes(m, if (slot.model.prefix_cache) |*hc| hc else null);
}

pub fn releaseParked(entry: *@import("../model_registry.zig").LoadedModel, ask: sched.ParkedAsk) void {
    const xfm = arch_handle.trunk(entry.handle orelse return);
    const m = xfm.arch_state.step5.model orelse return;
    if (m.serves_requests) {
        const hc = if (entry.prefix_cache) |*p| p else return;
        if (step5_prefix.releaseSeats(hc, m, ask.bytes, ask.prompt, ask.has_tools, ask.media_limits, ask.kv) > 0) group_sched.syncAndTrim();
        return;
    }
    if (entryLedger(entry, xfm)) |l| if (l.of(.state) > 0) return;
    if (entry.prefix_cache) |*hc| step5_prefix.releaseLive(hc, m, "admission");
    m.reset();
    group_sched.syncAndTrim();
}

pub fn parkedStateBytes(entry: *@import("../model_registry.zig").LoadedModel) u64 {
    const xfm = arch_handle.trunk(entry.handle orelse return 0);
    const m = xfm.arch_state.step5.model orelse return 0;
    if (!m.serves_requests) {
        if (entryLedger(entry, xfm)) |l| if (l.of(.state) > 0) return 0;
    }
    return step5_prefix.parkedBytes(m, if (entry.prefix_cache) |*hc| hc else null);
}

test "step5 rows: resident Cooler joins up to joinedRowsMax, streamed joins when slots >= 2 * top_k" {
    const want: usize = @intCast(step5_forward.joinedRowsMax());
    var config = model.ModelConfig{ .model_type = "step5_vl" };
    config.expert_resident = true;
    config.cooler.for_test = true;
    const resident = coolerRows(&config);
    try std.testing.expectEqual(want, resident.rows);
    try std.testing.expect(resident.note != null);
    try std.testing.expect(batches(&config));
    try std.testing.expectEqual(@as(?usize, want), rowCap(&config));
    try std.testing.expect(!padsBatch(&config));

    config.expert_resident = false;
    config.step5 = try @import("step5_config.zig").parseText(@import("step5_fixtures.zig").config);
    config.expert_cache_slots = 15;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&config).rows);
    try std.testing.expect(!batches(&config));
    config.expert_cache_slots = 64;
    try std.testing.expectEqual(@min(want, @as(usize, 8)), coolerRows(&config).rows);
    try std.testing.expect(batches(&config));
    config.expert_cache_slots = 128;
    try std.testing.expectEqual(want, coolerRows(&config).rows);
}
