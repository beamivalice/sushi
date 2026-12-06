//! Hy4-Flash's prefix cache: its request state is the restore target. A sparse layer's rows grow in place
//! (`row_store`), so a point within the running state is its position and its small state alone (`Model.Point`: the
//! sliding rings, the open groups): the prefill keeps them live (`captureCheckpoint`), a finished request hands them to
//! the cache's live record (`Live`), and the next turn rolls the state back to the deepest one it shares
//! (`rollbackLive`) with no copy. A point stored past the state's life (`capture`, an SSMCheckpoint) holds views of the
//! rows too; the SSD tier stores it as a whole record.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const ssm_cache = @import("../ssm_cache.zig");
const model = @import("../model.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_kv = @import("hy4_kv.zig");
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

pub const State = *hy4_model.Model;

const Point = [hy4_kv.point_arrays]?mlx.mlx_array;
/// A point rides `per_layer` snapshot entries a layer, each two of its arrays (`Model.point_fields` by index, null for
/// the placeholder): the latent and rope rows, the scales and biases, the pooled keys, the open group. An entry's arrays
/// grow at one rate, which the SSD tier's split reads (`rowDivisors`).
const per_layer = 4;
const snap_slots = [per_layer][2]?usize{ .{ 0, 1 }, .{ 2, 3 }, .{ 4, null }, .{ 5, null } };

/// Tokens of rows one `g<n>` segment of an SSD entry holds: a point on this grid stores its small state alone, and a
/// conversation's rows go to its segments once.
pub const row_span: u32 = prefix_controller.default_row_span;

/// Restore points one SSD entry keeps: the `row_span` grid out to a million tokens, with room for prompt-end
/// and reply-end points of earlier turns. A point holds only its small fixed arrays on disk.
pub const disk_checkpoint_cap: u32 = prefix_controller.default_disk_checkpoint_cap;

/// What the hot cache keeps beside its entries: for each conversation whose state stays live between its turns, the
/// last finished request's tokens and the restore points its prefill took, which the next turn may roll the state back
/// to (`rollbackLive`). A fresh cache keeps none.
pub const CacheState = Lives;

/// A load's own state keeps one record; a served load one per seat (`hy4_model.Model.Seat`), by the seat's index.
pub const Lives = prefix_controller.Lives(Live);

/// Record `i`'s tokens, null past the last (`prefix_arch.liveRecord`).
pub fn liveRecord(cs: *const CacheState, i: usize) ?prefix_arch.LiveRecord {
    return Ctrl.liveRecord(prefix_arch.LiveRecord, cs, i);
}

/// Points the live record keeps: the conversation's newest, beside the running request's own (`Model.live_point_cap`).
pub const record_point_cap = prefix_controller.default_live_point_cap;

/// The most the points a model holds in RAM take, whatever the context (`hy4_ledger.pointsBytes`): the record's and the
/// running request's.
pub const ram_tier_max_bytes: u64 = 250_000_000;

pub const Live = struct {
    points: std.ArrayList(hy4_kv.Point) = .empty,
    tokens: std.ArrayList(u32) = .empty,
    /// What the record's rows were computed under: the next turn is held to it (`rollbackLive`).
    has_tools: bool = false,
    kv: kv_quant.KVQuantConfig = .dense,
    vision_key: u64 = 0,
    media_start: ?u32 = null,
    media_chain: std.ArrayList(pc.MediaSpan) = .empty,
    restored_disk: ?kv_disk_cache.RestoredRows = null,
    /// The model's `version` the record was published at: the model's own state is the record's tokens while it holds.
    version: ?u64 = null,
    /// The model's `epoch` the points were taken in: they stand on the model's rows while it holds (`Model.epoch`).
    epoch: ?u64 = null,
    /// Rows below this position are the running request's restore or rollback: a stored entry's, not computed by it
    /// (`DiskTier.rows_base`).
    base: usize = 0,
    gpa: ?std.mem.Allocator = null,

    /// The points' slots are the model's (`Model.point_fixed`), which may be gone by now: nothing of them is touched.
    pub fn deinit(self: *Live, allocator: std.mem.Allocator) void {
        _ = allocator;
        const gpa = self.gpa orelse return;
        self.points.deinit(gpa);
        self.tokens.deinit(gpa);
        self.media_chain.deinit(gpa);
    }

    /// Lets go of the record, its points' slots given back to `m`, whose they are.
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

    /// Whether a point of the record is only here, not on `disk`.
    pub fn unflushed(self: *const Live, disk: ?*const kv_disk_cache.DiskTier) bool {
        return live_points.anyUnflushedFrom(self.points.items, self.base, disk);
    }

    fn releasePoint(m: State, p: *hy4_kv.Point) void {
        m.releasePoint(p);
    }

    /// Lets go of the points deeper than `pos`: a rollback to `pos` writes over their rows.
    fn dropPointsPast(self: *Live, pos: usize, m: State) void {
        prefix_controller.dropPointsPast(hy4_kv.Point, &self.points, pos, m, releasePoint);
    }

    /// The request over `m` finished with `tokens`, run under `has_tools` and the media stamp: its points join the
    /// record's (those of an earlier turn it continued, which stand on the same rows), the newest `record_point_cap`
    /// kept; its tokens are copied, and the record is the model's state as it stands now.
    pub fn publish(self: *Live, m: State, tokens: []const u32, has_tools: bool, media: pc.MediaStamp) void {
        self.publishWithChain(m, tokens, has_tools, media, &.{});
    }

    pub fn publishWithChain(self: *Live, m: State, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, chain: []const pc.MediaSpan) void {
        if (self.gpa == null) self.gpa = m.gpa;
        const gpa = self.gpa.?;
        const r = m.req();
        // Points of another state, or past what this request kept of the last one, are not this state's.
        if (self.epoch != r.epoch) self.dropPointsPast(0, m);
        if (r.live_points.items.len > 0) self.dropPointsPast(r.live_points.items[0].pos -| 1, m);
        self.points.appendSlice(gpa, r.live_points.items) catch {
            self.clear(m);
            return m.dropLive();
        };
        r.live_points.clearRetainingCapacity();
        prefix_controller.trimOldestToCap(hy4_kv.Point, &self.points, record_point_cap, m, releasePoint);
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

    /// The deepest point left by the turn's own prompt past its restored/rolled-back base (`self.base`) and short of
    /// `end` (the prompt's length): where a regenerate/edit of that prompt lands, never a shared restored prefix at
    /// `self.base`.
    pub fn pointBelow(self: *const Live, end: usize) ?usize {
        return prefix_controller.pointBelow(self.points.items, self.base, end);
    }

    /// What of the record's state serves a request with no read: its position, and the point to roll back to (null:
    /// the state continues as it stands).
    pub const Serve = struct { pos: usize, point: ?*const hy4_kv.Point };

    fn servesIdx(self: *const Live, r: *const hy4_model.Request, want: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media_cap: usize) ?prefix_controller.LiveMatch {
        const tokens = self.tokens.items;
        if (self.epoch != r.epoch or tokens.len == 0 or prompt.len < 2 or self.has_tools != has_tools) return null;
        if (r.kv.scheme != want.scheme or r.kv.bits != want.bits or r.kv.group_size != want.group_size) return null;
        const limit = prefix_controller.restoreLimit(prefix_controller.sharedPrefixLen(tokens, prompt), null, prompt.len, media_cap);
        if (self.version == r.version and r.pos > 0 and r.pos <= limit) return .{ .pos = r.pos, .point_idx = null };
        const idx = prefix_controller.bestPointAtOrBelow(self.points.items, limit) orelse return null;
        return .{ .pos = self.points.items[idx].pos, .point_idx = idx };
    }

    /// Where the state `r`, the record's, serves a request over `prompt` at KV width `want`: where the last request's
    /// tokens and the prompt part (one short of the prompt, which must forward its last token, and within `media_cap`),
    /// the state as it stands when it is still the record's and stands within that, else the deepest point within it.
    /// A turn under other tools, or a state at another width, takes neither.
    pub fn serves(self: *const Live, r: *const hy4_model.Request, want: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media_cap: usize) ?Serve {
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

/// The request over `m` finished with `tokens`: a point where its state stands (behind the reply, which the next prompt
/// repeats, so a turn that restores it after a handover prefills only what is new) joins its own, and the record is
/// published.
pub fn publishLive(hc: *pc.HotPrefixCache, m: State, tokens: []const u32, has_tools: bool, media: pc.MediaStamp) void {
    const chain = hc.takeCommitMeta().media_chain;
    const r = m.req();
    const newest: usize = if (r.live_points.items.len > 0) r.live_points.items[r.live_points.items.len - 1].pos else 0;
    if (r.pos <= tokens.len and r.pos > newest) m.keepLivePoint() catch |err| {
        log.warn("  [hy4-prefix] restore point behind the reply at {d} not kept: {s}\n", .{ r.pos, @errorName(err) });
    };
    const live = liveFor(hc, m) orelse return;
    live.publishWithChain(m, tokens, has_tools, media, chain);
    if (live.tokens.items.len > 0 and m.serves_requests) if (r.seat) |seat| {
        prefix_controller.commitPendingTurn(&m.seats[seat].turn, &r.pending_turn);
    };
}

/// The record of a load's own state (seat 0's on a served load).
pub fn liveOf(hc: *pc.HotPrefixCache) *Live {
    return Ctrl.liveOf(hc);
}

/// The record of the state `m` runs: its own state's one, else that of the seat the lent request holds. Null for a
/// served request with no seat, which keeps none: its points go to the SSD tier.
pub fn liveFor(hc: *pc.HotPrefixCache, m: *const hy4_model.Model) ?*Live {
    return Ctrl.liveFor(hc, m);
}

/// The buffers the model holds, each billed to one owner. A stored point shares its rows' buffers with the state while
/// no forward has run past it, and its small state with the slot of the live point taken with it, so a buffer is
/// counted once, at its pool size class: the hot cache's entries bill theirs (`see`), the model bills the rest (`add`).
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

    /// An entry's points, whose bytes its `kv_bytes` bills.
    pub fn see(self: *Held, cps: []const ssm_cache.SSMCheckpoint) !void {
        for (cps) |cp| for (cp.layers) |l| for ([_]mlx.mlx_array{ l.conv_state, l.ssm_state }) |a| try self.take(a, false);
    }

    /// A point's arrays, in `Model.capturePoint`'s layout.
    pub fn addPoint(self: *Held, arrays: []const [hy4_kv.point_arrays]?mlx.mlx_array) !void {
        for (arrays) |row| for (row) |maybe| if (maybe) |a| try self.take(a, true);
    }

    /// The `Points` slots, which hold the running request's points and the live record's.
    fn addPoints(self: *Held, r: *const hy4_model.Request, layers: usize) !void {
        for (&r.point_fixed, r.point_hidden) |*slot, hidden| {
            try self.addPoint(slot[0..layers]);
            if (hidden) |h| try self.take(h, true);
        }
    }

    pub fn addRequest(self: *Held, r: *const hy4_model.Request, layers: usize) !void {
        try r.countHeld(self.gpa, &self.seen, &self.bytes, layers);
    }

    /// The request's state (with a drafter's handover, picks and mark blocks) and the `Points` slots.
    pub fn addModel(self: *Held, m: State) !void {
        try self.addRequest(m.reqConst(), m.config.layers);
    }
};

pub fn requestHeldBytes(r: *const hy4_model.Request) u64 {
    return r.residentBytes();
}

/// What the model's `Points` slots hold past its state, each buffer once (the RAM tier, which `ram_tier_max_bytes`
/// bounds).
pub fn pointsHeldBytes(m: State) !u64 {
    const r = m.reqConst();
    var held: Held = .{ .gpa = m.gpa };
    defer held.deinit();
    var arrays: [hy4_kv.max_state_arrays]mlx.mlx_array = undefined;
    for (r.state[0..m.config.layers]) |*st| for (hy4_kv.stateArrays(st, &arrays)) |a| try held.take(a, false);
    try held.addPoints(r, m.config.layers);
    return held.bytes;
}

/// What the model holds past what the hot cache's entries bill: the state it parks or runs, its running points and the
/// live record's. The scheduler reads it as the model's own state (`hy4_sched.modelStateBytes`, `parkedStateBytes`).
pub fn heldBytes(m: State, hc: ?*pc.HotPrefixCache) u64 {
    var held: Held = .{ .gpa = m.gpa };
    defer held.deinit();
    heldBytesInto(&held, m, hc) catch |err| log.err("[hy4-prefix] the model's held bytes are short: {s}\n", .{@errorName(err)});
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

/// What the model keeps for its next requests: its own state and points, or on a served load what every seat parks.
pub fn parkedBytes(m: State, hc: ?*pc.HotPrefixCache) u64 {
    if (!m.serves_requests) return heldBytes(m, hc);
    var bytes: u64 = 0;
    for (0..m.seats.len) |i| bytes += seatBytes(m, i);
    return bytes;
}

/// What a parked seat holds: its request's buffers (`requestHeldBytes`), the record's points among them.
fn seatBytes(m: *const hy4_model.Model, i: usize) u64 {
    const seat = &m.seats[i];
    return if (seat.holder == null) requestHeldBytes(&seat.req) else 0;
}

/// The seat a served request over `prompt` runs (`Model.takeSeat`), chosen before its lookup: the one whose
/// conversation the prompt continues furthest, else one that parks nothing, else the least recently used. A seat that
/// parks another conversation gives it up with its record's points on SSD: the request may roll its state back to a
/// prefix the two share, or start it over. With every seat held the request runs unseated, by name in the log.
pub fn seatRequest(hc: *pc.HotPrefixCache, m: State, r: *hy4_model.Request, kv: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media_limits: kv_disk_cache.MediaLimits, request_id: u64) void {
    Ctrl.seatRequest(hc, m, r, kv, prompt, has_tools, media_limits, request_id);
}

/// Cuts parked seat `i`'s stores back to the rows they hold: the reserve its last request left past them goes. The
/// bytes freed.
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
        m.reserveFor(seat.req.pos) catch |e| log.warn("[hy4-prefix] a parked seat keeps its reserve: {s}\n", .{@errorName(e)});
        // Wait for the shrink pass so freed buffers are idle (`store.seq <= s.done`) when `mlx.engine.trim()` evicts them.
        mlx.engine.sync() catch |e| log.warn("[hy4-prefix] a parked seat's cut was not synced: {s}\n", .{@errorName(e)});
    }
    return before -| seatBytes(m, i);
}

/// Admission takes the room of parked conversations until `want` bytes went or none is parked: first the reserve each
/// seat's last request left past its rows (`trimSeat`), which costs no conversation; then whole conversations, each
/// one's record reaching SSD before its state is released, the least recently used first and the one `prompt`
/// continues last. The bytes released.
pub fn releaseSeats(hc: *pc.HotPrefixCache, m: State, want: u64, prompt: []const u32, has_tools: bool, media_limits: kv_disk_cache.MediaLimits, kv: ?kv_quant.KVQuantConfig) u64 {
    return Ctrl.releaseSeats(hc, m, want, prompt, has_tools, media_limits, kv);
}

/// `flushLive` for every parked seat of a served load (unload, idle, shutdown).
pub fn flushSeats(hc: *pc.HotPrefixCache, m: State, why: []const u8) void {
    Ctrl.flushSeats(hc, m, why);
}

pub fn reset(m: State) void {
    m.reset();
}

/// The model's state at its position as a restore tape digests it: the arrays a restore point holds.
pub fn stateDigest(m: State, h: *std.crypto.hash.sha2.Sha256, _: mlx.mlx_stream) !void {
    const restore_dump = @import("../restore_dump.zig");
    const r = try m.liveReqConst();
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, r.pos)));
    const points = try m.gpa.alloc(Point, m.config.layers);
    defer m.gpa.free(points);
    try m.capturePoint(points);
    defer freePoints(points);
    for (points) |row| for (row) |maybe| try restore_dump.feedArray(h, maybe orelse .{ .ctx = null }, m.s);
}

/// The request state restores only from its points.
pub fn checkpointsRequired(config: *const model.ModelConfig) bool {
    _ = config;
    return true;
}

pub fn restorePointModel(xfm: *trunk.Trunk) bool {
    return xfm.arch_state.hy4flash.model != null;
}

/// A served Hy4-Flash model stores reusable RAM prefix state in its parked seats (`m.seats`),
/// rather than detached copies inside `HotPrefixCache.entries`.
pub fn ramBacking(xfm: *trunk.Trunk) prefix_arch.RamBacking {
    const m = xfm.arch_state.hy4flash.model orelse return .snapshots;
    return if (m.serves_requests) .seats else .snapshots;
}

/// Resident bytes held by parked seat `i`, or null when unseated, out-of-range, empty, or held by a running request.
pub fn parkedSeatBytes(xfm: *trunk.Trunk, i: usize) ?u64 {
    const m = xfm.arch_state.hy4flash.model orelse return null;
    if (!m.serves_requests or i >= m.seats.len) return null;
    const seat = &m.seats[i];
    if (seat.holder != null or seat.req.pos == 0) return null;
    return requestHeldBytes(&seat.req);
}

/// Restore points one prefill or one RAM entry lists: positions, their state released once a write-through has taken
/// it or at once (`captureCheckpoint`), their small state the live points' (`Live`).
pub const checkpoint_cap: u32 = prefix_controller.default_checkpoint_cap;

pub const checkpointMax = prefix_controller.checkpointMax;

/// A restore point of the request at `pos`, where it must stand: a live point, and a stored point whose rows are views
/// of the state's. Only a write-through (`to_ssd`) takes it before the next forward appends (`writeThrough`); any other
/// is its position alone, since one held past that forward would make it copy every store, and the live point serves.
pub fn captureCheckpoint(allocator: std.mem.Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, pos: usize, to_ssd: bool) !?ssm_cache.SSMCheckpoint {
    const m = xfm.arch_state.hy4flash.model orelse return null;
    const lent = m.lendFor(@import("hy4_state.zig").requestOf(ctx));
    defer if (lent) |l| l.end();
    if ((try m.liveReqConst()).pos != pos) return error.Hy4CachePositionMismatch;
    var cp = try captureKept(allocator, m, pos);
    if (!to_ssd or pos < kv_disk_cache.MIN_PERSIST_TOKENS) cp.release();
    return cp;
}

/// Hy4's write-through: the request's points on the SSD tier's row-segment grid are written, their rows into the
/// entry's segments once a conversation (`setDiskGrownSpec`), and every point leaves RAM at once, the writer having
/// copied what it stages: one that outlived this call would make the next forward copy every store. A point off the
/// grid is its live point only, and reaches the tier at the handover (`flushLive`); a request with no seat keeps no
/// record, so its tip goes to the tier as it is taken (`live_points.Stage.tip`).
pub fn writeThrough(hc: *pc.HotPrefixCache, m: State, cache: *const trunk.KVCache, prompt: []const u32, has_tools: bool, media: pc.MediaStamp, restored: ?kv_disk_cache.RestoredRows, cps: []ssm_cache.SSMCheckpoint, stage: live_points.Stage, s: mlx.mlx_stream) void {
    Ctrl.writeThroughChain(hc, m, cache, prompt, has_tools, media, hc.takeCommitMeta().media_chain, restored, cps, stage, s);
}

pub fn writeEndPoint(hc: *pc.HotPrefixCache, m: State, cache: *const trunk.KVCache, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, restored: ?kv_disk_cache.RestoredRows) void {
    const chain = hc.takeCommitMeta().media_chain;
    if (hc.disk == null or !hc.ssd_first or tokens.len < kv_disk_cache.MIN_PERSIST_TOKENS) return;
    const r = m.liveReqConst() catch |e| {
        log.err("[hy4-prefix] no restore point behind the reply: {s}\n", .{@errorName(e)});
        return;
    };
    if (r.pos != tokens.len) return;
    const latch = Bridge.Latch.begin();
    defer latch.drop();
    var cps = [1]ssm_cache.SSMCheckpoint{captureKept(hc.allocator, m, tokens.len) catch |e| {
        log.warn("[hy4-prefix] no restore point behind the reply at {d}: {s}\n", .{ tokens.len, @errorName(e) });
        return;
    }};
    defer cps[0].deinit(hc.allocator);
    Ctrl.writeThroughChain(hc, m, cache, tokens, has_tools, media, chain, restored, &cps, .decode, m.s);
}

/// Writes the live record's points that are not on SSD yet, while the rows they stand on are still the state's own:
/// run where the state is about to be lost (another conversation takes it, unload, shutdown, idle). A record with
/// images is written under its vision key (`live_points.flush`).
pub fn flushLive(hc: *pc.HotPrefixCache, m: State, why: []const u8) void {
    Ctrl.flushLive(hc, m, why);
}

/// How `flushLive` captures a live point; its records need no rows marker (`DiskTier.points_hold_state`).
const FlushCtx = struct {
    m: State,

    pub fn capture(self: FlushCtx, allocator: std.mem.Allocator, p: *const hy4_kv.Point) !ssm_cache.SSMCheckpoint {
        return captureLive(allocator, self.m, p);
    }

    pub fn prepare(_: FlushCtx, _: *trunk.KVCache) !void {}
};

/// The state is about to be replaced: its record reaches SSD (`flushLive`), then goes.
pub fn releaseLive(hc: *pc.HotPrefixCache, m: State, why: []const u8) void {
    Ctrl.releaseLive(hc, m, why);
}

pub fn handover(hc: *pc.HotPrefixCache, m: State, _: mlx.mlx_stream) void {
    Ctrl.handover(hc, m);
}

/// The live state serves the prompt in place: where the last request's tokens and the prompt part (one short of the
/// prompt, which must forward its last token, and short of the media the two turns do not share), the state continues
/// as it stands when it is still the record's and stands within that, else the deepest live point within it is
/// installed. A turn under other tools takes neither. Null when nothing serves.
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

/// The state at `pos` kept as a live point, for the next turn to roll back to without a stored restore, and as a stored
/// point that shares the live one's small state (its slot) and the state's rows.
pub fn captureKept(allocator: std.mem.Allocator, m: State, pos: usize) !ssm_cache.SSMCheckpoint {
    const r = try m.liveReqConst();
    if (r.pos != pos) return error.Hy4CachePositionMismatch;
    try m.keepLivePoint();
    const live = r.live_points.items;
    return captureLive(allocator, m, &live[live.len - 1]);
}

/// The state at `pos`, where it stands, as a stored point of its own copies: its small state and views of its rows
/// (`Model.capturePoint`).
pub fn capture(allocator: std.mem.Allocator, m: State, pos: usize) !ssm_cache.SSMCheckpoint {
    const points = try allocator.alloc(Point, m.config.layers);
    defer allocator.free(points);
    try m.capturePoint(points);
    return pack(allocator, m, points, pos);
}

/// The live point `p` as the stored point `capture` took there: its small state and views of the state's rows below it,
/// which are the point's own while the record stands on the state.
fn captureLive(allocator: std.mem.Allocator, m: State, p: *const hy4_kv.Point) !ssm_cache.SSMCheckpoint {
    const points = try allocator.alloc(Point, m.config.layers);
    defer allocator.free(points);
    try m.pointArrays(p, points);
    errdefer freePoints(points);
    try m.captureRows(points, p.pos);
    return pack(allocator, m, points, p.pos);
}

/// `points` (taken: their slots emptied) as a checkpoint at `pos`, `per_layer` snapshot entries a layer.
fn pack(allocator: std.mem.Allocator, m: State, points: []Point, pos: usize) !ssm_cache.SSMCheckpoint {
    // The absent arrays share the model's placeholder.
    const first = m.placeholder orelse {
        freePoints(points);
        return error.Hy4CheckpointPlaceholder;
    };
    const n = m.config.layers;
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

/// The slot's array, taken (the slot is emptied), or for an absent one a new handle on the placeholder.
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

/// The state reserved for a request of `prompt` tokens and `max_tokens`, `past_end` speculative rows past its reply, as
/// its first forward reserves it (`KVCache.requestEnd`), made before its lookup: a restore into it asks for nothing. A
/// state deeper than that end is left to the lookup, which rolls it back or starts it over, with `r.reach` clamped to
/// `end` so `restoreBegin` never preserves a deeper evicted conversation's reach.
pub fn reserveRequest(m: State, prompt: usize, max_tokens: u64, past_end: u64) !void {
    return Ctrl.reserveRequest(m, prompt, max_tokens, past_end);
}

/// Makes the request's state the point `cp` over the first `cp.pos` of `ids`; the point's arrays are shared.
pub fn restore(m: State, cp: *const ssm_cache.SSMCheckpoint, ids: []const u32) !void {
    const n = m.config.layers;
    if (cp.layers.len != per_layer * n) return error.Hy4CheckpointMismatch;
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
    // The restored state's own point, which a next turn that repeats this prompt rolls back to.
    if (m.keepsRecord()) m.keepLivePoint() catch |err| log.warn("[hy4-prefix] live point at {d} not kept: {s}\n", .{ cp.pos, @errorName(err) });
}

/// Installs the deepest point of `e` at or below `restore_cap`; the position it stands at, 0 when none serves.
pub fn restoreEntry(hc: *pc.HotPrefixCache, m: State, e: *pc.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
    return Ctrl.restoreEntry(hc, m, e, restore_cap, prompt_ids);
}

/// The SSD namespace of a cache-biased load (`--expert-cache-bias`): its states come from picks the expert cache steered,
/// so no exact boot reads them. An exact load keeps the config's own namespace (null).
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const model.ModelConfig, model_dir: []const u8, xfm: *trunk.Trunk) !?[]u8 {
    _ = .{ model_dir, xfm };
    const bias = config.effectiveExpertCacheBias();
    if (!(bias > 0)) return null;
    const ns = config.cacheLayoutNamespace() orelse "";
    return try std.fmt.allocPrint(allocator, "{s}{s}cbias{x:0>8}", .{ ns, if (ns.len > 0) "-" else "", @as(u32, @bitCast(bias)) });
}

/// The SSD tier stores Hy4's points as records over their tokens (they hold the request's whole state, the trunk cache
/// no rows), split as DeepSeek's are: a point's small state in its own file, its rows in the entry's segments of
/// `row_span` tokens, each written once.
pub fn setDiskGrownSpec(allocator: std.mem.Allocator, config: *const model.ModelConfig, disk: *kv_disk_cache.DiskTier) !void {
    disk.points_hold_state = true;
    const c = config.hy4flash orelse return;
    try setRowSpan(allocator, &c, disk, row_span, @import("../bills_policy.zig").defaultKvBits(config));
}

/// The tier's split of Hy4's points (`kv_disk_cache.GrownSpec`) on a grid of `span` tokens; its row bytes are the
/// served 8-bit width's.
pub fn setRowSpan(allocator: std.mem.Allocator, c: *const @import("hy4_config.zig").Config, disk: *kv_disk_cache.DiskTier, span: u32, kv_bits: u64) !void {
    const divs = try rowDivisors(allocator, c);
    defer allocator.free(divs);
    try disk.setGrownSpec(span, divs, @import("hy4_ledger.zig").stateBytesPerToken(c, kv_bits));
}

/// Per snapshot entry the tokens one of its rows holds: a sparse layer's latent and rope rows and its scales and
/// biases a token, its pooled keys a group; 0 for the rings and the open groups, which do not grow. Caller frees.
pub fn rowDivisors(allocator: std.mem.Allocator, c: *const @import("hy4_config.zig").Config) ![]u32 {
    const divs = try allocator.alloc(u32, per_layer * c.layers);
    @memset(divs, 0);
    for (0..c.layers) |l| if (c.kinds[l] == .sparse) {
        divs[per_layer * l] = 1;
        divs[per_layer * l + 1] = 1;
        divs[per_layer * l + 2] = c.indexer.group;
    };
    return divs;
}

/// Where a point's arrays land in the request's state, and the rows each took.
const Into = struct {
    m: State,
    rows: [@import("hy4_config.zig").max_layers][hy4_kv.point_arrays]usize = @splat(@splat(0)),
    /// What the state refused: the reader's own error may name only the read.
    failed: ?anyerror = null,

    fn dest(ctx: *anyopaque, li: usize, field: u1, row: usize, t: @import("../prefix_vfs_tensors.zig").Named) anyerror!?[]u8 {
        const self: *Into = @ptrCast(@alignCast(ctx));
        // An absent array's placeholder holds nothing of the state.
        if (t.dtype == .uint8 and t.shape.len == 1 and t.shape[0] == 1) return null;
        const i = snap_slots[li % per_layer][field] orelse return self.fail(error.Hy4PointMismatch);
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

/// The request's state readied for the point at `pos` of the tier's entry `idx` (`Model.restoreBegin`) and the reads
/// that fill it planned, each into the state's own bytes: no array is made, so a restore asks a closed pool nothing.
fn planDiskInto(d: *kv_disk_cache.DiskTier, m: State, target_cache: *trunk.KVCache, idx: usize, pos: u32, into: *Into) !*kv_disk_cache.DiskTier.PointJob {
    const Kv = @import("../kv_quant.zig").KVQuantConfig;
    const kv = target_cache.config;
    if (!std.meta.eql(kv, Kv.engine_default) and !std.meta.eql(kv, Kv.dense)) return error.Hy4KvWidthUnsupported;
    try m.restoreBegin(kv, pos);
    return d.beginPoint(idx, pos, per_layer * m.config.layers, .{ .ctx = into, .dest = Into.dest }, m.s) catch |e| return into.failed orelse e;
}

/// The state stands at the point `job` read, over `ids`, with its own live point.
fn installDisk(d: *kv_disk_cache.DiskTier, m: State, target_cache: *trunk.KVCache, job: *kv_disk_cache.DiskTier.PointJob, into: *const Into, ids: []const u32) !void {
    try d.endPoint(job, target_cache, m.s);
    try m.restoreEnd(job.pos, ids, into.rows[0..m.config.layers]);
    if (m.keepsRecord()) m.keepLivePoint() catch |err| log.warn("[hy4-prefix] live point at {d} not kept: {s}\n", .{ job.pos, @errorName(err) });
}

/// The point at `pos` of the tier's entry `idx` read whole into the request's state, which then stands at it.
pub fn restoreDiskInto(d: *kv_disk_cache.DiskTier, m: State, target_cache: *trunk.KVCache, idx: usize, pos: u32, ids: []const u32) !void {
    return Ctrl.restoreDiskInto(d, m, target_cache, idx, pos, ids);
}

/// The deepest point the SSD tier holds for the prompt, when it beats the RAM match: its bytes are read into the
/// request's state. A point that will not read or install falls back to the RAM or cold path.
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

/// Hy4-Flash adapter for `prefix_controller.Controller`.
const Adapter = struct {
    pub const Model = State;
    pub const ConstModel = *const hy4_model.Model;
    pub const Request = *hy4_model.Request;
    pub const Record = Live;
    pub const WriteThroughCache = *const trunk.KVCache;
    pub const DiskInto = Into;
    pub const log_tag = "[hy4-prefix]";
    pub const require_ssd_first = false;
    pub const always_release_on_write_through = true;

    pub fn livesOf(hc: *pc.HotPrefixCache) *Lives {
        if (comptime !prefix_arch.has("hy4flash")) unreachable;
        return &hc.arch.hy4flash;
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
        return @import("hy4_prefix.zig").seatBytes(m, i);
    }

    pub const trimSeat = @import("hy4_prefix.zig").trimSeat;
    pub const restoreFromCheckpoint = restore;
    pub const resetModel = reset;
    pub const planDiskInto = @import("hy4_prefix.zig").planDiskInto;
    pub const installDisk = @import("hy4_prefix.zig").installDisk;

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
        log.info("[hy4-prefix] live points to SSD ({s}): {d} points to {d}, {d:.2} MB staged\n", .{ why, f.points, f.top, @as(f64, @floatFromInt(f.bytes)) / 1e6 });
    }

    pub fn dropUnseatedLive(m: State) void {
        m.dropLive();
    }

    pub fn unseatedRowsBase(m: State) usize {
        return m.reqConst().rows_base;
    }

    pub fn markWrittenOnDisk(live: *Live, m: State, disk: *kv_disk_cache.DiskTier, id: u64) void {
        for ([_][]hy4_kv.Point{ live.points.items, m.req().live_points.items }) |list| live_points.markOnDisk(list, disk, id);
    }

    pub fn logWriteThrough(prompt_len: usize, _: live_points.Stage, w: prefix_controller.WrittenResult) void {
        log.info("[hy4-prefix] restore points to SSD at {d}: {d:.2} MB staged\n", .{ prompt_len, @as(f64, @floatFromInt(w.bytes)) / 1e6 });
    }

    pub fn matchLive(live: *Live, m: State, target_cache: *trunk.KVCache, prompt: []const u32, has_tools: bool, cap: usize) ?prefix_controller.LiveMatch {
        const r = m.req();
        // A record of another state: its points' rows are gone.
        if (live.epoch != r.epoch) {
            live.clear(m);
            return null;
        }
        // The state and its points hold rows at the width they were made at; a request at another starts over.
        return live.servesIdx(r, target_cache.config, prompt, has_tools, cap);
    }

    pub fn beforeRollbackFlush(_: *const Live, m: State, _: []const u32) void {
        // The points a request kept and never published are past the record's: not this request's.
        m.dropLive();
    }

    pub fn rollbackCoveredPos(m: State) usize {
        return m.req().pos;
    }

    pub fn applyRollback(_: *pc.HotPrefixCache, live: *Live, m: State, match: prefix_controller.LiveMatch, prompt: []const u32) !void {
        if (match.point_idx) |idx| {
            m.rollbackPoint(&live.points.items[idx], prompt.len) catch |err| {
                log.warn("  [hy4-prefix] live state not rolled back: {s}\n", .{@errorName(err)});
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
        // The point the request restored is on SSD where it was read.
        if (r.live_points.items.len > 0) r.live_points.items[r.live_points.items.len - 1].disk_id = entry_id;
        return Bridge.diskLookupResult(entry_id, cp);
    }

    pub fn logDiskRestoreFailed(err: anyerror) void {
        log.warn("  [disk-cache] Hy4 restore failed: {s}; RAM or cold path\n", .{@errorName(err)});
    }
};

test "hy4 prefix: a cache-biased load's SSD tier is its own namespace, apart from an exact load's, and the flag off keeps the exact one (HY4_STQ_TINY)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const settings = @import("../model_settings.zig");
    const flag_was = settings.expert_cache_bias_flag;
    defer settings.expert_cache_bias_flag = flag_was;
    settings.expert_cache_bias_flag = null;
    const fingerprint = struct {
        fn of(al: std.mem.Allocator, i: std.Io, d: []const u8, layout: @TypeOf(@as(model.ModelConfig, .{}).expert_layout), bias: ?settings.ExpertCacheBias) ![]u8 {
            const config = model.ModelConfig{ .model_type = "hy_v4_flash", .expert_layout = layout, .overrides = .{ .expert_cache_bias = bias } };
            const key = try diskLayoutKey(al, &config, d, undefined);
            defer if (key) |k| al.free(k);
            return @import("../disk_placement.zig").modelFingerprintFor(al, i, d, key orelse config.cacheLayoutNamespace(), null);
        }
    }.of;
    const exact = try fingerprint(a, io, dir, .exl3_k4, null);
    defer a.free(exact);
    const off = try fingerprint(a, io, dir, .exl3_k4, .off);
    defer a.free(off);
    const biased = try fingerprint(a, io, dir, .exl3_k4, .{ .raw = 0.05 });
    defer a.free(biased);
    const preset_low = try fingerprint(a, io, dir, .exl3_k4, .{ .preset = .low });
    defer a.free(preset_low);
    const other = try fingerprint(a, io, dir, .exl3_k4, .{ .raw = 0.1 });
    defer a.free(other);
    // Layouts whose router ignores cache bias (e.g. BF16) stay in the exact namespace.
    const bf16_preset = try fingerprint(a, io, dir, .bf16_fused, .{ .preset = .medium });
    defer a.free(bf16_preset);
    const bf16_raw = try fingerprint(a, io, dir, .bf16_fused, .{ .raw = 0.5 });
    defer a.free(bf16_raw);
    try std.testing.expectEqualStrings(exact, off);
    try std.testing.expectEqualStrings(exact, bf16_preset);
    try std.testing.expectEqualStrings(exact, bf16_raw);
    try std.testing.expect(!std.mem.eql(u8, exact, biased));
    try std.testing.expectEqualStrings(biased, preset_low);
    try std.testing.expect(!std.mem.eql(u8, biased, other));
    // The launch flag outranks the setting: a flag of off is an exact boot.
    settings.expert_cache_bias_flag = .off;
    const flag_off = try fingerprint(a, io, dir, .exl3_k4, .{ .raw = 0.05 });
    defer a.free(flag_off);
    try std.testing.expectEqualStrings(exact, flag_off);
}

test "hy4 prefix: setDiskGrownSpec sets row_bytes from the configured KV width (8 and 16)" {
    const bills_server_state = @import("../server_state.zig");
    const B = @import("hy4_ledger.zig");
    const hy4_config = @import("hy4_config.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    const prev_kv = bills_server_state.configured_kv_quant;
    defer bills_server_state.configured_kv_quant = prev_kv;
    bills_server_state.configured_kv_quant = null;
    const c = try hy4_config.parseText(hy4_config.release_config);
    for ([_]struct { kv: kv_quant.KVQuantConfig, bits: u64 }{
        .{ .kv = .engine_default, .bits = 8 },
        .{ .kv = .dense, .bits = 16 },
    }) |case| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = buf[0..try tmp.dir.realPath(io, &buf)];
        var disk = try kv_disk_cache.DiskTier.init(a, io, base, "hy4-kv-width", 0, 128);
        defer disk.deinit();
        var mc = model.ModelConfig{ .model_type = "hy_v4_flash", .hy4flash = c, .overrides = .{ .kv_quant = case.kv } };
        try setDiskGrownSpec(a, &mc, &disk);
        try std.testing.expectEqual(B.stateBytesPerToken(&c, case.bits), disk.grown.?.row_bytes);
    }
}

test "hy4 prefix: the held bytes count each store once, two stores a dry recording made as two" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = mlx.engine.enter(mlx.engine.stream());
    defer scope.end();
    var rec = plan.Recorder.begin(std.testing.allocator);
    defer rec.deinit();
    var driver: plan.Driver = .{ .gpa = std.testing.allocator };
    defer driver.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
    defer core.endRecording() catch {};
    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    var b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.engine.freshArray(&a, &.{ 64, 64 }, .float32));
    try mlx.check(mlx.engine.freshArray(&b, &.{ 64, 64 }, .float32));
    var shared = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(shared);
    try mlx.check(mlx.mlx_array_set(&shared, a));
    var held: Held = .{ .gpa = std.testing.allocator };
    defer held.deinit();
    const row: [hy4_kv.point_arrays]?mlx.mlx_array = .{ a, b, shared, null, null, null };
    try held.addPoint(&.{row});
    try std.testing.expectEqual(2 * pool_class.poolBytes(64 * 64 * 4), held.bytes);

    // `addRequest` includes standalone `last_hidden` and `last_picks` and deduplicates when shared with fixed blocks.
    var r: hy4_model.Request = .{};
    var h_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_arr);
    var pk_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pk_rows);
    var pk_keep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pk_keep);
    try mlx.check(mlx.engine.freshArray(&h_arr, &.{ 1, 64 }, .float32));
    try mlx.check(mlx.engine.freshArray(&pk_rows, &.{64}, .uint32));
    try mlx.check(mlx.engine.freshArray(&pk_keep, &.{ 1, 64 }, .bool_));
    r.last_hidden = h_arr;
    r.last_picks[0] = .{ .rows = pk_rows, .keep = pk_keep };
    var req_held: Held = .{ .gpa = std.testing.allocator };
    defer req_held.deinit();
    try req_held.addRequest(&r, 1);
    const want_req = pool_class.poolBytes(64 * 4) + pool_class.poolBytes(64 * 4) + pool_class.poolBytes(64);
    try std.testing.expectEqual(want_req, req_held.bytes);
    // Sharing the same stores in hidden_fixed/picks_fixed counts them once.
    r.hidden_fixed = h_arr;
    r.picks_fixed[0] = .{ pk_rows, pk_keep };
    var dedup_held: Held = .{ .gpa = std.testing.allocator };
    defer dedup_held.deinit();
    try dedup_held.addRequest(&r, 1);
    try std.testing.expectEqual(want_req, dedup_held.bytes);
}

test "hy4 prefix: disk_checkpoint_cap is 160, restoreEntry rejects zero-byte released points, and writeEndPoint consumes commit meta" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 160), disk_checkpoint_cap);

    var hc = pc.HotPrefixCache.init(a, 2);
    defer hc.deinit();
    const chain = [_]pc.MediaSpan{.{ .start = 4, .key = 0x1234 }};
    hc.commit_restored = .{ .id = 3, .rows = 64 };
    hc.commit_media_chain = &chain;
    var dummy_cache: trunk.KVCache = .{ .entries = &.{}, .step = 0, .allocator = a, .config = .dense };
    var dummy_model: hy4_model.Model = undefined;
    // hc.disk == null -> early return, yet commit_restored and commit_media_chain must be consumed.
    writeEndPoint(&hc, &dummy_model, &dummy_cache, &.{ 1, 2 }, false, .{}, null);
    try std.testing.expectEqual(@as(?kv_disk_cache.RestoredRows, null), hc.commit_restored);
    try std.testing.expectEqual(@as(usize, 0), hc.commit_media_chain.len);

    // A zero-byte released checkpoint must be rejected by restoreEntry via `isReleased()`.
    var cps = [_]ssm_cache.SSMCheckpoint{.{ .pos = 16, .layers = &.{} }};
    cps[0].release();
    try std.testing.expect(cps[0].isReleased());
    try std.testing.expectEqual(@as(u64, 0), cps[0].released_bytes);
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

test "R3S-09: hy4_prefix.pack frees layers and point arrays when m.placeholder is null" {
    const a = std.testing.allocator;
    var dummy_model: hy4_model.Model = undefined;
    dummy_model.config = std.mem.zeroes(@TypeOf(dummy_model.config));
    dummy_model.config.layers = 2;
    dummy_model.placeholder = null;

    const points = try a.alloc(Point, dummy_model.config.layers);
    defer a.free(points);
    for (points) |*row| row.* = @splat(null);
    var z = [_]u8{42};
    points[0][0] = try mlx.newData(&z, &.{1}, .uint8);

    try std.testing.expectError(error.Hy4CheckpointPlaceholder, pack(a, &dummy_model, points, 4));
    try std.testing.expect(points[0][0] == null);
}
