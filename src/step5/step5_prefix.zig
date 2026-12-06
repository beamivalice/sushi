//! Step-5 prefix cache (`arch/prefix.zig`): per-request KV + DSA state is the restore target.
//! Full/DSA layers' KV and FP8 summary rows grow in place (`row_store`), while sliding-window rings and sparse
//! pending `[region_block_size, proxy_dim]` tail buffers are fixed-size. Live points keep the fixed state in
//! pre-allocated slots (`Model.point_fixed`) so next-turn rollback costs zero row copies; SSD-first write-through
//! writes rows once per `row_span` segment via `prefix_controller.Controller`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const ssm_cache = @import("../ssm_cache.zig");
const model = @import("../model.zig");
const step5_model = @import("step5_model.zig");
const step5_config = @import("step5_config.zig");
const step5_flags = @import("step5_flags.zig");
const step5_bill = @import("step5_bill.zig");
const pool_class = @import("../tensor/pool_class.zig");
const log = @import("../log.zig");
const live_points = @import("../live_points.zig");
const prefix_arch = @import("../arch/prefix.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");
const kv_quant = @import("../kv_quant.zig");

const Bridge = prefix_controller.EngineBridge(.{
    .pc = pc,
    .kv_disk_cache = kv_disk_cache,
    .live_points = live_points,
    .mlx = mlx,
    .trunk = trunk,
});
const Ctrl = prefix_controller.Controller(Bridge, Adapter);

pub const State = *step5_model.Model;

const Point = [step5_model.point_arrays]?mlx.mlx_array;
/// A point rides `per_layer = 5` snapshot entries per layer, each up to two arrays from `step5_model.point_fields`:
///   0: (k, v)               — grows at 1 row/tok on full/DSA layers; fixed ring on sliding layers
///   1: (k_scales, k_biases) — grows at 1 row/tok on full/DSA layers (quant KV); fixed on sliding
///   2: (v_scales, v_biases) — grows at 1 row/tok on full/DSA layers (quant KV); fixed on sliding
///   3: (summary, null)      — grows at 1 row/`region_block_size` on sparse layers; absent on sliding
///   4: (pending_k, pending_z) — fixed tail buffer on sparse layers; absent on sliding
const per_layer = 5;
const snap_slots = [per_layer][2]?usize{ .{ 0, 1 }, .{ 2, 3 }, .{ 4, 5 }, .{ 6, null }, .{ 7, 8 } };

/// Tokens of rows one `g<n>` segment of an SSD entry holds.
pub const row_span: u32 = prefix_controller.default_row_span;

/// Restore points one SSD entry keeps (`row_span` grid out to 1M tokens + per-turn tips).
pub const disk_checkpoint_cap: u32 = prefix_controller.default_disk_checkpoint_cap;

pub const CacheState = Lives;

pub const Lives = prefix_controller.Lives(Live);

pub fn liveRecord(cs: *const CacheState, i: usize) ?prefix_arch.LiveRecord {
    return Ctrl.liveRecord(prefix_arch.LiveRecord, cs, i);
}

pub const record_point_cap: u32 = step5_bill.record_point_cap;

/// The most the points a model holds in RAM take, whatever the context (`step5_bill.pointsBytes`): the record's
/// (`record_point_cap = 4`) and the running request's (`live_point_cap = 3`), `7` fixed slots total.
/// Release geometry (69 SWA-512 layers + 23 sparse pending buffers): `764,968,960` B (BF16), `416,776,192` B (kv8),
/// `321,814,528` B (kv6), `226,852,864` B (kv4).
pub const ram_tier_max_bytes: u64 = 800_000_000;

pub const Live = struct {
    points: std.ArrayList(step5_model.Model.Point) = .empty,
    tokens: std.ArrayList(u32) = .empty,
    has_tools: bool = false,
    kv: kv_quant.KVQuantConfig = .dense,
    vision_key: u64 = 0,
    media_start: ?u32 = null,
    media_chain: std.ArrayList(pc.MediaSpan) = .empty,
    restored_disk: ?kv_disk_cache.RestoredRows = null,
    version: ?u64 = null,
    epoch: ?u64 = null,
    base: usize = 0,
    gpa: ?std.mem.Allocator = null,

    pub fn deinit(self: *Live, allocator: std.mem.Allocator) void {
        _ = allocator;
        const gpa = self.gpa orelse return;
        self.points.deinit(gpa);
        self.tokens.deinit(gpa);
        self.media_chain.deinit(gpa);
    }

    pub fn clear(self: *Live, m: State) void {
        for (self.points.items) |*p| m.releasePoint(p);
        self.points.clearRetainingCapacity();
        self.tokens.clearRetainingCapacity();
        self.media_chain.clearRetainingCapacity();
        self.kv = .dense;
        self.vision_key = 0;
        self.media_start = null;
        self.restored_disk = null;
        self.version = null;
        self.epoch = null;
        self.base = 0;
    }

    pub fn unflushed(self: *const Live, disk: ?*const kv_disk_cache.DiskTier) bool {
        return live_points.anyUnflushedFrom(self.points.items, self.base, disk);
    }

    fn releasePoint(m: State, p: *step5_model.Model.Point) void {
        m.releasePoint(p);
    }

    fn dropPointsPast(self: *Live, pos: usize, m: State) void {
        prefix_controller.dropPointsPast(step5_model.Model.Point, &self.points, pos, m, releasePoint);
    }

    pub fn publish(self: *Live, m: State, tokens: []const u32, has_tools: bool, media: pc.MediaStamp) void {
        self.publishWithChain(m, tokens, has_tools, media, &.{});
    }

    pub fn publishWithChain(self: *Live, m: State, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, chain: []const pc.MediaSpan) void {
        if (self.gpa == null) self.gpa = m.gpa;
        const gpa = self.gpa.?;
        const r = m.req();
        if (self.epoch != r.epoch) self.dropPointsPast(0, m);
        if (r.live_points.items.len > 0) self.dropPointsPast(r.live_points.items[0].pos -| 1, m);
        self.points.appendSlice(gpa, r.live_points.items) catch {
            self.clear(m);
            return m.dropLive();
        };
        r.live_points.clearRetainingCapacity();
        prefix_controller.trimOldestToCap(step5_model.Model.Point, &self.points, record_point_cap, m, releasePoint);
        self.tokens.clearRetainingCapacity();
        self.tokens.appendSlice(gpa, tokens) catch return self.clear(m);
        self.media_chain.clearRetainingCapacity();
        self.media_chain.appendSlice(gpa, chain) catch return self.clear(m);
        const stamped = pc.truncatedMediaKey(self.media_chain.items, media.key, if (media.start) |v| @as(usize, v) else null, tokens.len);
        self.has_tools = has_tools;
        self.kv = r.kv;
        self.vision_key = stamped.key;
        self.media_start = stamped.start;
        self.version = r.version;
        self.epoch = r.epoch;
    }

    pub fn pointBelow(self: *const Live, end: usize) ?usize {
        return prefix_controller.pointBelow(self.points.items, self.base, end);
    }

    pub const Serve = struct { pos: usize, point: ?*const step5_model.Model.Point };

    fn servesIdx(self: *const Live, r: *const step5_model.Request, want: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media_cap: usize) ?prefix_controller.LiveMatch {
        const tokens = self.tokens.items;
        if (self.epoch != r.epoch or tokens.len == 0 or prompt.len < 2 or self.has_tools != has_tools) return null;
        if (r.kv.scheme != want.scheme or r.kv.bits != want.bits or r.kv.group_size != want.group_size) return null;
        const limit = prefix_controller.restoreLimit(prefix_controller.sharedPrefixLen(tokens, prompt), null, prompt.len, media_cap);
        if (self.version == r.version and r.pos > 0 and r.pos <= limit) return .{ .pos = r.pos, .point_idx = null };
        const idx = prefix_controller.bestPointAtOrBelow(self.points.items, limit) orelse return null;
        return .{ .pos = self.points.items[idx].pos, .point_idx = idx };
    }

    pub fn serves(self: *const Live, r: *const step5_model.Request, want: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media_cap: usize) ?Serve {
        const match = self.servesIdx(r, want, prompt, has_tools, media_cap) orelse return null;
        return .{ .pos = match.pos, .point = if (match.point_idx) |idx| &self.points.items[idx] else null };
    }

    fn truncateAfterRollback(self: *Live, m: State, pos: usize) void {
        self.dropPointsPast(pos, m);
        if (self.tokens.items.len > pos) self.tokens.shrinkRetainingCapacity(pos);
        const stamped = pc.truncatedMediaKey(self.media_chain.items, self.vision_key, if (self.media_start) |v| @as(usize, v) else null, pos);
        self.vision_key = stamped.key;
        self.media_start = stamped.start;
        self.base = pos;
    }
};

pub fn publishLive(hc: *pc.HotPrefixCache, m: State, tokens: []const u32, has_tools: bool, media: pc.MediaStamp) void {
    const chain = hc.takeCommitMeta().media_chain;
    const r = m.req();
    const newest: usize = if (r.live_points.items.len > 0) r.live_points.items[r.live_points.items.len - 1].pos else 0;
    if (r.pos <= tokens.len and r.pos > newest) m.keepLivePoint() catch |err| {
        log.warn("  [step5-prefix] restore point behind the reply at {d} not kept: {s}\n", .{ r.pos, @errorName(err) });
    };
    const live = liveFor(hc, m) orelse return;
    live.publishWithChain(m, tokens, has_tools, media, chain);
    if (live.tokens.items.len > 0 and m.serves_requests) if (r.seat) |seat| {
        prefix_controller.commitPendingTurn(&m.seats[seat].turn, &r.pending_turn);
    };
}

pub fn liveOf(hc: *pc.HotPrefixCache) *Live {
    return Ctrl.liveOf(hc);
}

pub fn liveFor(hc: *pc.HotPrefixCache, m: *const step5_model.Model) ?*Live {
    return Ctrl.liveFor(hc, m);
}

/// Deduplicated pool-classed accounting of every buffer held by a Step-5 request or model.
pub const Held = struct {
    gpa: std.mem.Allocator,
    seen: std.AutoHashMapUnmanaged(usize, void) = .empty,
    bytes: u64 = 0,

    pub fn deinit(self: *Held) void {
        self.seen.deinit(self.gpa);
    }

    fn take(self: *Held, a: mlx.mlx_array, bill: bool) !void {
        if (a.ctx == null) return;
        const store = if (mlx.engine.isOurs(a)) mlx.engine.storeKey(a) else @intFromPtr(a.ctx);
        const fresh = !(try self.seen.getOrPut(self.gpa, store)).found_existing;
        if (fresh and bill) self.bytes +|= pool_class.poolBytes(@intCast(ssm_cache.arrayBytes(a)));
    }

    pub fn see(self: *Held, cps: []const ssm_cache.SSMCheckpoint) !void {
        for (cps) |cp| for (cp.layers) |l| for ([_]mlx.mlx_array{ l.conv_state, l.ssm_state }) |a| try self.take(a, false);
    }

    pub fn addPoint(self: *Held, arrays: []const [step5_model.point_arrays]?mlx.mlx_array) !void {
        for (arrays) |row| for (row) |maybe| if (maybe) |a| try self.take(a, true);
    }

    fn addPoints(self: *Held, r: *const step5_model.Request, layers: usize) !void {
        for (&r.point_fixed) |*slot| try self.addPoint(slot[0..layers]);
    }

    pub fn addRequest(self: *Held, r: *const step5_model.Request, layers: usize) !void {
        var arrays: [step5_model.max_state_arrays]mlx.mlx_array = undefined;
        for (r.state[0..layers]) |*st| for (step5_model.stateArrays(st, &arrays)) |a| try self.take(a, true);
        if (r.last_hidden) |h| try self.take(h, true);
        if (r.hidden_fixed) |h| try self.take(h, true);
        if (r.verify_hiddens_fixed) |h| try self.take(h, true);
        for (0..r.mtp_state.num_layers) |k| {
            for (step5_model.stateArrays(&r.mtp_state.layers[k], &arrays)) |a| try self.take(a, true);
            for (r.mtp_state.mark_kv[k]) |opt| if (opt) |a| try self.take(a, true);
            if (r.mtp_state.tail_h[k]) |a| try self.take(a, true);
            if (r.mtp_state.mark_tail_h[k]) |a| try self.take(a, true);
        }
        try self.addPoint(r.mark_fixed[0..layers]);
        for (r.logits_fixed) |b| if (b) |a| try self.take(a, true);
        try self.addPoints(r, layers);
    }

    pub fn addModel(self: *Held, m: State) !void {
        try self.addRequest(m.reqConst(), m.config.num_hidden_layers);
    }
};

pub fn requestHeldBytes(r: *const step5_model.Request) u64 {
    const gpa = r.gpa orelse return 0;
    const layers: usize = if (r.model) |m| m.config.num_hidden_layers else r.num_layers;
    if (layers == 0 and r.logits_fixed[0] == null and r.logits_fixed[1] == null) return 0;
    var held: Held = .{ .gpa = gpa };
    defer held.deinit();
    held.addRequest(r, layers) catch |err| log.err("[step5-prefix] the request's held bytes are short: {s}\n", .{@errorName(err)});
    return held.bytes;
}

/// What the model's `Points` slots hold past its state, each buffer once (the RAM tier, which `ram_tier_max_bytes`
/// bounds).
pub fn pointsHeldBytes(m: State) !u64 {
    const r = m.reqConst();
    var held: Held = .{ .gpa = m.gpa };
    defer held.deinit();
    var arrays: [step5_model.max_state_arrays]mlx.mlx_array = undefined;
    for (r.state[0..m.config.num_hidden_layers]) |*st| for (step5_model.stateArrays(st, &arrays)) |a| try held.take(a, false);
    try held.addPoints(r, m.config.num_hidden_layers);
    return held.bytes;
}

pub fn heldBytes(m: State, hc: ?*pc.HotPrefixCache) u64 {
    var held: Held = .{ .gpa = m.gpa };
    defer held.deinit();
    heldBytesInto(&held, m, hc) catch |err| log.err("[step5-prefix] the model's held bytes are short: {s}\n", .{@errorName(err)});
    return held.bytes;
}

fn heldBytesInto(held: *Held, m: State, hc: ?*pc.HotPrefixCache) !void {
    if (hc) |h| {
        for (h.entries.items) |e| if (e.ssm_checkpoints) |cps| try held.see(cps);
    }
    try held.addModel(m);
}

pub fn checkLent(m: State) !void {
    return m.checkLent();
}

pub fn parkedBytes(m: State, hc: ?*pc.HotPrefixCache) u64 {
    if (!m.serves_requests) return heldBytes(m, hc);
    var bytes: u64 = 0;
    for (0..m.seats.len) |i| bytes += seatBytes(m, i);
    return bytes;
}

fn seatBytes(m: *const step5_model.Model, i: usize) u64 {
    const seat = &m.seats[i];
    return if (seat.holder == null) requestHeldBytes(&seat.req) else 0;
}

pub fn seatRequest(hc: *pc.HotPrefixCache, m: State, r: *step5_model.Request, kv: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media_limits: kv_disk_cache.MediaLimits, request_id: u64) void {
    Ctrl.seatRequest(hc, m, r, kv, prompt, has_tools, media_limits, request_id);
}

fn trimSeat(m: State, i: usize) u64 {
    const seat = &m.seats[i];
    const before = seatBytes(m, i);
    {
        const latch = Bridge.Latch.begin();
        defer latch.drop();
        const lent = m.lend(&seat.req);
        defer lent.end();
        const cap = mlx.engine.uncapped();
        defer mlx.engine.capped(cap);
        m.reserveFor(seat.req.pos) catch |e| log.warn("[step5-prefix] a parked seat keeps its reserve: {s}\n", .{@errorName(e)});
        mlx.engine.sync() catch |e| log.warn("[step5-prefix] a parked seat's cut was not synced: {s}\n", .{@errorName(e)});
    }
    return before -| seatBytes(m, i);
}

pub fn releaseSeats(hc: *pc.HotPrefixCache, m: State, want: u64, prompt: []const u32, has_tools: bool, media_limits: kv_disk_cache.MediaLimits, kv: ?kv_quant.KVQuantConfig) u64 {
    return Ctrl.releaseSeats(hc, m, want, prompt, has_tools, media_limits, kv);
}

pub fn flushSeats(hc: *pc.HotPrefixCache, m: State, why: []const u8) void {
    Ctrl.flushSeats(hc, m, why);
}

pub fn reset(m: State) void {
    m.reset();
}

pub fn stateDigest(m: State, h: *std.crypto.hash.sha2.Sha256, _: mlx.mlx_stream) !void {
    const restore_dump = @import("../restore_dump.zig");
    const r = try m.liveReqConst();
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, r.pos)));
    const points = try m.gpa.alloc(Point, m.config.num_hidden_layers);
    defer m.gpa.free(points);
    try m.capturePoint(points);
    defer freePoints(points);
    for (points) |row| for (row) |maybe| try restore_dump.feedArray(h, maybe orelse .{ .ctx = null }, m.s);
}

pub fn checkpointsRequired(config: *const model.ModelConfig) bool {
    _ = config;
    return true;
}

pub fn restorePointModel(xfm: *trunk.Trunk) bool {
    return xfm.arch_state.step5.model != null;
}

/// A served Step-5 model stores reusable RAM prefix state in its parked seats (`m.seats`),
/// rather than detached copies inside `HotPrefixCache.entries`.
pub fn ramBacking(xfm: *trunk.Trunk) prefix_arch.RamBacking {
    const m = xfm.arch_state.step5.model orelse return .snapshots;
    return if (m.serves_requests) .seats else .snapshots;
}

/// Resident bytes held by parked seat `i`, or null when unseated, out-of-range, empty, or held by a running request.
pub fn parkedSeatBytes(xfm: *trunk.Trunk, i: usize) ?u64 {
    const m = xfm.arch_state.step5.model orelse return null;
    if (!m.serves_requests or i >= m.seats.len) return null;
    const seat = &m.seats[i];
    if (seat.holder != null or seat.req.pos == 0) return null;
    return requestHeldBytes(&seat.req);
}

pub const checkpoint_cap: u32 = prefix_controller.default_checkpoint_cap;

pub const checkpointMax = prefix_controller.checkpointMax;

pub fn captureCheckpoint(allocator: std.mem.Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, pos: usize, to_ssd: bool) !?ssm_cache.SSMCheckpoint {
    const m = xfm.arch_state.step5.model orelse return null;
    const lent = m.lendFor(@import("step5_state.zig").requestOf(ctx));
    defer if (lent) |l| l.end();
    if ((try m.liveReqConst()).pos != pos) return error.Step5CachePositionMismatch;
    var cp = try captureKept(allocator, m, pos);
    if (!to_ssd or pos < kv_disk_cache.MIN_PERSIST_TOKENS) cp.release();
    return cp;
}

pub fn writeThrough(hc: *pc.HotPrefixCache, m: State, cache: *const trunk.KVCache, prompt: []const u32, has_tools: bool, media: pc.MediaStamp, restored: ?kv_disk_cache.RestoredRows, cps: []ssm_cache.SSMCheckpoint, stage: live_points.Stage, s: mlx.mlx_stream) void {
    Ctrl.writeThroughChain(hc, m, cache, prompt, has_tools, media, hc.takeCommitMeta().media_chain, restored, cps, stage, s);
}

pub fn writeEndPoint(hc: *pc.HotPrefixCache, m: State, cache: *const trunk.KVCache, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, restored: ?kv_disk_cache.RestoredRows) void {
    const chain = hc.takeCommitMeta().media_chain;
    if (hc.disk == null or !hc.ssd_first or tokens.len < kv_disk_cache.MIN_PERSIST_TOKENS) return;
    const r = m.liveReqConst() catch |e| {
        log.err("[step5-prefix] no restore point behind the reply: {s}\n", .{@errorName(e)});
        return;
    };
    if (r.pos != tokens.len) return;
    const latch = Bridge.Latch.begin();
    defer latch.drop();
    var cps = [1]ssm_cache.SSMCheckpoint{captureKept(hc.allocator, m, tokens.len) catch |e| {
        log.warn("[step5-prefix] no restore point behind the reply at {d}: {s}\n", .{ tokens.len, @errorName(e) });
        return;
    }};
    defer cps[0].deinit(hc.allocator);
    Ctrl.writeThroughChain(hc, m, cache, tokens, has_tools, media, chain, restored, &cps, .decode, m.s);
}

pub fn flushLive(hc: *pc.HotPrefixCache, m: State, why: []const u8) void {
    Ctrl.flushLive(hc, m, why);
}

const FlushCtx = struct {
    m: State,

    pub fn capture(self: FlushCtx, allocator: std.mem.Allocator, p: *const step5_model.Model.Point) !ssm_cache.SSMCheckpoint {
        return captureLive(allocator, self.m, p);
    }

    pub fn prepare(_: FlushCtx, _: *trunk.KVCache) !void {}
};

pub fn releaseLive(hc: *pc.HotPrefixCache, m: State, why: []const u8) void {
    Ctrl.releaseLive(hc, m, why);
}

pub fn handover(hc: *pc.HotPrefixCache, m: State, _: mlx.mlx_stream) void {
    Ctrl.handover(hc, m);
}

pub fn rollbackLive(
    hc: *pc.HotPrefixCache,
    m: State,
    target_cache: *trunk.KVCache,
    target_moe_seq_offset: *usize,
    s: mlx.mlx_stream,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    ram_match: ?pc.RamMatch,
) ?pc.LookupResult {
    return Ctrl.rollbackLive(hc, m, target_cache, target_moe_seq_offset, s, prompt_ids, has_tools, media_limits, ram_match);
}

pub fn captureKept(allocator: std.mem.Allocator, m: State, pos: usize) !ssm_cache.SSMCheckpoint {
    const r = try m.liveReqConst();
    if (r.pos != pos) return error.Step5CachePositionMismatch;
    try m.keepLivePoint();
    const live = r.live_points.items;
    return captureLive(allocator, m, &live[live.len - 1]);
}

pub fn capture(allocator: std.mem.Allocator, m: State, pos: usize) !ssm_cache.SSMCheckpoint {
    const points = try allocator.alloc(Point, m.config.num_hidden_layers);
    defer allocator.free(points);
    try m.capturePoint(points);
    return pack(allocator, m, points, pos);
}

fn captureLive(allocator: std.mem.Allocator, m: State, p: *const step5_model.Model.Point) !ssm_cache.SSMCheckpoint {
    const points = try allocator.alloc(Point, m.config.num_hidden_layers);
    defer allocator.free(points);
    try m.pointArrays(p, points);
    errdefer freePoints(points);
    try m.captureRows(points, p.pos);
    return pack(allocator, m, points, p.pos);
}

fn pack(allocator: std.mem.Allocator, m: State, points: []Point, pos: usize) !ssm_cache.SSMCheckpoint {
    const first = m.placeholder orelse {
        freePoints(points);
        return error.Step5CheckpointPlaceholder;
    };
    const n = m.config.num_hidden_layers;
    const layers = allocator.alloc(ssm_cache.SSMCacheEntrySnapshot, per_layer * n) catch |err| {
        freePoints(points);
        return err;
    };
    var done: usize = 0;
    errdefer {
        for (layers[0..done]) |l| {
            _ = mlx.mlx_array_free(l.conv_state);
            _ = mlx.mlx_array_free(l.ssm_state);
        }
        freePoints(points);
        allocator.free(layers);
    }
    for (points) |*row| for (snap_slots) |pair| {
        var none: ?mlx.mlx_array = null;
        const a = try orPlaceholder(&row[pair[0].?], first);
        errdefer _ = mlx.mlx_array_free(a);
        const b = try orPlaceholder(if (pair[1]) |i| &row[i] else &none, first);
        layers[done] = .{ .conv_state = a, .ssm_state = b, .initialized = true };
        done += 1;
    };
    return .{ .pos = pos, .layers = layers };
}

fn freePoints(points: []Point) void {
    for (points) |*row| for (row) |*a| if (a.*) |x| {
        _ = mlx.mlx_array_free(x);
        a.* = null;
    };
}

fn orPlaceholder(slot: *?mlx.mlx_array, placeholder: mlx.mlx_array) !mlx.mlx_array {
    if (slot.*) |a| {
        slot.* = null;
        return a;
    }
    var again = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(again);
    try mlx.check(mlx.mlx_array_set(&again, placeholder));
    return again;
}

fn isPlaceholder(a: mlx.mlx_array) bool {
    return mlx.mlx_array_dtype(a) == .uint8 and mlx.getShape(a).len == 1 and mlx.mlx_array_size(a) == 1;
}

pub fn reserveRequest(m: State, prompt: usize, max_tokens: u64, past_end: u64) !void {
    return Ctrl.reserveRequest(m, prompt, max_tokens, past_end);
}

pub fn restore(m: State, cp: *const ssm_cache.SSMCheckpoint, ids: []const u32) !void {
    const n = m.config.num_hidden_layers;
    if (cp.layers.len != per_layer * n) return error.Step5CheckpointMismatch;
    const points = try m.gpa.alloc(Point, n);
    defer m.gpa.free(points);
    for (points, 0..) |*row, l| {
        row.* = @splat(null);
        for (snap_slots, 0..) |pair, k| {
            const snap = cp.layers[per_layer * l + k];
            row[pair[0].?] = if (isPlaceholder(snap.conv_state)) null else snap.conv_state;
            if (pair[1]) |i| row[i] = if (isPlaceholder(snap.ssm_state)) null else snap.ssm_state;
        }
    }
    try m.restorePoint(points, cp.pos, ids);
    if (m.keepsRecord()) m.keepLivePoint() catch |err| log.warn("[step5-prefix] live point at {d} not kept: {s}\n", .{ cp.pos, @errorName(err) });
}

pub fn restoreEntry(hc: *pc.HotPrefixCache, m: State, e: *pc.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
    return Ctrl.restoreEntry(hc, m, e, restore_cap, prompt_ids);
}

pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const model.ModelConfig, model_dir: []const u8, xfm: *trunk.Trunk) !?[]u8 {
    _ = .{ model_dir, xfm };
    const bias = config.effectiveExpertCacheBias();
    if (!(bias > 0)) return null;
    const ns = config.cacheLayoutNamespace() orelse "";
    return try std.fmt.allocPrint(allocator, "{s}{s}cbias{x:0>8}", .{ ns, if (ns.len > 0) "-" else "", @as(u32, @bitCast(bias)) });
}

pub fn setDiskGrownSpec(allocator: std.mem.Allocator, config: *const model.ModelConfig, disk: *kv_disk_cache.DiskTier) !void {
    disk.points_hold_state = true;
    const c = config.step5 orelse return;
    try setRowSpan(allocator, &c, disk, row_span, @import("../bills_policy.zig").defaultKvBits(config));
}

pub fn setRowSpan(allocator: std.mem.Allocator, c: *const step5_config.Config, disk: *kv_disk_cache.DiskTier, span: u32, kv_bits: u64) !void {
    const divs = try rowDivisors(allocator, c);
    defer allocator.free(divs);
    try disk.setGrownSpec(span, divs, step5_bill.stateBytesPerToken(c, kv_bits));
}

pub fn rowDivisors(allocator: std.mem.Allocator, c: *const step5_config.Config) ![]u32 {
    const divs = try allocator.alloc(u32, per_layer * c.num_hidden_layers);
    @memset(divs, 0);
    for (0..c.num_hidden_layers) |l| if (!c.isSlidingLayer(l)) {
        divs[per_layer * l + 0] = 1;
        divs[per_layer * l + 1] = 1;
        divs[per_layer * l + 2] = 1;
        if (c.isSparseLayer(l)) divs[per_layer * l + 3] = c.sparse_config.region_block_size;
    };
    return divs;
}

const Into = struct {
    m: State,
    rows: [step5_config.max_layers][step5_model.point_arrays]usize = @splat(@splat(0)),
    failed: ?anyerror = null,

    fn dest(ctx: *anyopaque, li: usize, field: u1, row: usize, t: @import("../prefix_vfs_tensors.zig").Named) anyerror!?[]u8 {
        const self: *Into = @ptrCast(@alignCast(ctx));
        if (t.dtype == .uint8 and t.shape.len == 1 and t.shape[0] == 1) return null;
        const i = snap_slots[li % per_layer][field] orelse return self.fail(error.Step5PointMismatch);
        const l = li / per_layer;
        const out = self.m.restoreDest(l, i, row, t.dtype, t.shape) catch |e| return self.fail(e);
        self.rows[l][i] += @intCast(t.shape[0]);
        return out;
    }

    fn fail(self: *Into, e: anyerror) anyerror {
        self.failed = e;
        return e;
    }
};

fn planDiskInto(d: *kv_disk_cache.DiskTier, m: State, target_cache: *trunk.KVCache, idx: usize, pos: u32, into: *Into) !*kv_disk_cache.DiskTier.PointJob {
    const kv = target_cache.config;
    if (!step5_flags.storesKv(kv)) return error.Step5KvWidthUnsupported;
    try m.restoreBegin(kv, pos);
    return d.beginPoint(idx, pos, per_layer * m.config.num_hidden_layers, .{ .ctx = into, .dest = Into.dest }, m.s) catch |e| return into.failed orelse e;
}

fn installDisk(d: *kv_disk_cache.DiskTier, m: State, target_cache: *trunk.KVCache, job: *kv_disk_cache.DiskTier.PointJob, into: *const Into, ids: []const u32) !void {
    try d.endPoint(job, target_cache, m.s);
    try m.restoreEnd(job.pos, ids, into.rows[0..m.config.num_hidden_layers]);
    if (m.keepsRecord()) m.keepLivePoint() catch |err| log.warn("[step5-prefix] live point at {d} not kept: {s}\n", .{ job.pos, @errorName(err) });
}

pub fn restoreDiskInto(d: *kv_disk_cache.DiskTier, m: State, target_cache: *trunk.KVCache, idx: usize, pos: u32, ids: []const u32) !void {
    return Ctrl.restoreDiskInto(d, m, target_cache, idx, pos, ids);
}

pub fn restoreDisk(
    hc: *pc.HotPrefixCache,
    d: *kv_disk_cache.DiskTier,
    m: State,
    target_cache: *trunk.KVCache,
    ram_eff: usize,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    dflash_target: ?pc.DflashTarget,
    s: mlx.mlx_stream,
) ?pc.LookupResult {
    _ = .{ dflash_target, s };
    return Ctrl.restoreDisk(hc, d, m, target_cache, ram_eff, prompt_ids, has_tools, media_limits);
}

pub fn planDiskRestore(
    hc: *pc.HotPrefixCache,
    d: *kv_disk_cache.DiskTier,
    m: State,
    target_cache: *trunk.KVCache,
    ram_eff: usize,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
) ?pc.LookupResult {
    return Ctrl.planDiskRestore(hc, d, m, target_cache, ram_eff, prompt_ids, has_tools, media_limits);
}

/// Step-5 adapter for `prefix_controller.Controller`.
const Adapter = struct {
    pub const Model = State;
    pub const ConstModel = *const step5_model.Model;
    pub const Request = *step5_model.Request;
    pub const Record = Live;
    pub const WriteThroughCache = *const trunk.KVCache;
    pub const DiskInto = Into;
    pub const log_tag = "[step5-prefix]";
    pub const require_ssd_first = false;
    pub const always_release_on_write_through = true;

    pub fn modelLayers(m: State) u32 {
        return m.config.num_hidden_layers;
    }

    pub fn livesOf(hc: *pc.HotPrefixCache) *Lives {
        if (comptime !prefix_arch.has("step5")) unreachable;
        return &hc.arch.step5;
    }

    pub fn clearLive(live: *Live, _: *pc.HotPrefixCache, m: State) void {
        live.clear(m);
    }

    pub fn seatMatch(live: *const Live, m: ConstModel, i: usize, kv: ?kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, cap: usize) ?usize {
        const seat = &m.seats[i];
        return (live.servesIdx(&seat.req, kv orelse seat.req.kv, prompt, has_tools, cap) orelse return null).pos;
    }

    pub fn lendSeat(m: State, i: usize) @TypeOf(m.lend(&m.seats[i].req)) {
        return m.lend(&m.seats[i].req);
    }

    pub fn takeSeat(m: State, r: Request, i: usize) void {
        m.takeSeat(r, i);
    }

    pub fn dropSeat(m: State, i: usize) void {
        m.dropSeat(i);
    }

    pub fn seatBytes(_: *pc.HotPrefixCache, m: ConstModel, i: usize) u64 {
        return @import("step5_prefix.zig").seatBytes(m, i);
    }

    pub const trimSeat = @import("step5_prefix.zig").trimSeat;
    pub const restoreFromCheckpoint = restore;
    pub const resetModel = reset;
    pub const planDiskInto = @import("step5_prefix.zig").planDiskInto;
    pub const installDisk = @import("step5_prefix.zig").installDisk;

    pub fn flushStatePos(live: *const Live, m: State) ?usize {
        const r = m.req();
        if (live.epoch != r.epoch or live.points.items.len == 0) return null;
        return r.pos;
    }

    pub fn makeFlushCtx(_: *kv_disk_cache.DiskTier, m: State) FlushCtx {
        return .{ .m = m };
    }

    pub fn flushQuant(_: *const Live, m: State) kv_quant.KVQuantConfig {
        return m.req().kv;
    }

    pub fn stateStream(m: State) mlx.mlx_stream {
        return m.s;
    }

    pub fn afterFlush(disk: *kv_disk_cache.DiskTier, m: State, f: prefix_controller.FlushResult) void {
        if (f.id) |id| live_points.markOnDisk(m.req().live_points.items, disk, id);
    }

    pub fn logFlush(why: []const u8, f: prefix_controller.FlushResult) void {
        log.info("[step5-prefix] live points to SSD ({s}): {d} points to {d}, {d:.2} MB staged\n", .{ why, f.points, f.top, @as(f64, @floatFromInt(f.bytes)) / 1e6 });
    }

    pub fn dropUnseatedLive(m: State) void {
        m.dropLive();
    }

    pub fn unseatedRowsBase(m: State) usize {
        return m.reqConst().rows_base;
    }

    pub fn markWrittenOnDisk(live: *Live, m: State, disk: *kv_disk_cache.DiskTier, id: u64) void {
        for ([_][]step5_model.Model.Point{ live.points.items, m.req().live_points.items }) |list| live_points.markOnDisk(list, disk, id);
    }

    pub fn logWriteThrough(prompt_len: usize, _: live_points.Stage, w: prefix_controller.WrittenResult) void {
        log.info("[step5-prefix] restore points to SSD at {d}: {d:.2} MB staged\n", .{ prompt_len, @as(f64, @floatFromInt(w.bytes)) / 1e6 });
    }

    pub fn matchLive(live: *Live, m: State, target_cache: *trunk.KVCache, prompt: []const u32, has_tools: bool, cap: usize) ?prefix_controller.LiveMatch {
        const r = m.req();
        if (live.epoch != r.epoch) {
            live.clear(m);
            return null;
        }
        return live.servesIdx(r, target_cache.config, prompt, has_tools, cap);
    }

    pub fn beforeRollbackFlush(_: *const Live, m: State, _: []const u32) void {
        m.dropLive();
    }

    pub fn rollbackCoveredPos(m: State) usize {
        return m.req().pos;
    }

    pub fn applyRollback(_: *pc.HotPrefixCache, live: *Live, m: State, match: prefix_controller.LiveMatch, prompt: []const u32) !void {
        if (match.point_idx) |idx| {
            m.rollbackPoint(&live.points.items[idx], prompt.len) catch |err| {
                log.warn("  [step5-prefix] live state not rolled back: {s}\n", .{@errorName(err)});
                live.clear(m);
                m.reset();
                return err;
            };
        }
        live.truncateAfterRollback(m, match.pos);
    }

    pub fn onEntryRestored(hc: *pc.HotPrefixCache, m: State, cp: *const ssm_cache.SSMCheckpoint, _: Bridge.Latch) void {
        if (liveFor(hc, m)) |live| live.base = cp.pos else m.req().rows_base = cp.pos;
    }

    pub fn reserveToEnd(m: State, end: usize) !void {
        const r = try m.liveReq();
        if (end >= r.pos) try m.reserveFor(end) else r.reach = end;
    }

    pub fn onDiskRestored(hc: *pc.HotPrefixCache, m: State, entry_id: u64, cp: u32, _: usize, _: u64, _: Bridge.Latch) pc.LookupResult {
        hc.last_restored_disk_id = entry_id;
        const r = m.req();
        if (liveFor(hc, m)) |live| {
            live.base = cp;
            live.restored_disk = .{ .id = entry_id, .rows = cp };
        } else r.rows_base = cp;
        if (r.live_points.items.len > 0) r.live_points.items[r.live_points.items.len - 1].disk_id = entry_id;
        return Bridge.diskLookupResult(entry_id, cp);
    }

    pub fn logDiskRestoreFailed(err: anyerror) void {
        log.warn("  [disk-cache] Step-5 restore failed: {s}; RAM or cold path\n", .{@errorName(err)});
    }
};

test "step5 prefix: setDiskGrownSpec sets row_bytes across all supported KV widths (16, 8, 6, 4)" {
    const launch_state = @import("../server_state.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    const prev_kv = launch_state.configured_kv_quant;
    defer launch_state.configured_kv_quant = prev_kv;
    launch_state.configured_kv_quant = null;
    const c = try step5_config.parseText(@import("step5_fixtures.zig").config);
    for ([_]struct { kv: kv_quant.KVQuantConfig, bits: u64 }{
        .{ .kv = .dense, .bits = 16 },
        .{ .kv = .engine_default, .bits = 8 },
        .{ .kv = kv_quant.KVQuantConfig.affine(6), .bits = 6 },
        .{ .kv = kv_quant.KVQuantConfig.affine(4), .bits = 4 },
    }) |case| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = buf[0..try tmp.dir.realPath(io, &buf)];
        var disk = try kv_disk_cache.DiskTier.init(a, io, base, "step5-kv-width", 0, 128);
        defer disk.deinit();
        var mc = model.ModelConfig{ .model_type = "step5_vl", .step5 = c, .overrides = .{ .kv_quant = case.kv } };
        try setDiskGrownSpec(a, &mc, &disk);
        try std.testing.expectEqual(step5_bill.stateBytesPerToken(&c, case.bits), disk.grown.?.row_bytes);
    }
}

test "step5 prefix: disk_checkpoint_cap is 160, restoreEntry rejects released points, writeEndPoint consumes commit meta" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 160), disk_checkpoint_cap);

    var hc = pc.HotPrefixCache.init(a, 2);
    defer hc.deinit();
    const chain = [_]pc.MediaSpan{.{ .start = 4, .key = 0x1234 }};
    hc.commit_restored = .{ .id = 3, .rows = 64 };
    hc.commit_media_chain = &chain;
    var dummy_cache: trunk.KVCache = .{ .entries = &.{}, .step = 0, .allocator = a, .config = .dense };
    var dummy_model: step5_model.Model = undefined;
    writeEndPoint(&hc, &dummy_model, &dummy_cache, &.{ 1, 2 }, false, .{}, null);
    try std.testing.expectEqual(@as(?kv_disk_cache.RestoredRows, null), hc.commit_restored);
    try std.testing.expectEqual(@as(usize, 0), hc.commit_media_chain.len);

    var cps = [_]ssm_cache.SSMCheckpoint{.{ .pos = 16, .layers = &.{} }};
    cps[0].release();
    var entry: pc.Entry = .{
        .tokens = &.{},
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 0, .allocator = a, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 0,
        .ssm_checkpoints = &cps,
        .ssm_bytes = 0,
    };
    const prompt: [32]u32 = @splat(1);
    try std.testing.expectEqual(@as(usize, 0), try restoreEntry(&hc, &dummy_model, &entry, 32, &prompt));
}

test "R3S-09: step5_prefix.pack frees layers and point arrays when m.placeholder is null" {
    const a = std.testing.allocator;
    const c = try step5_config.parseText(@import("step5_fixtures.zig").config);
    var dummy_model: step5_model.Model = undefined;
    dummy_model.config = c;
    dummy_model.placeholder = null;

    const points = try a.alloc(Point, c.num_hidden_layers);
    defer a.free(points);
    for (points) |*row| row.* = @splat(null);
    var z = [_]u8{42};
    points[0][0] = try mlx.newData(&z, &.{1}, .uint8);

    try std.testing.expectError(error.Step5CheckpointPlaceholder, pack(a, &dummy_model, points, 4));
    try std.testing.expect(points[0][0] == null);
}
