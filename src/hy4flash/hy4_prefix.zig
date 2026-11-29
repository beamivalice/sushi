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
const pool_class = @import("../tensor/pool_class.zig");
const log = @import("../log.zig");
const live_points = @import("../live_points.zig");
const arch_seats = @import("../arch/seats.zig");
const kv_quant = @import("../kv_quant.zig");

pub const State = *hy4_model.Model;

const Point = [hy4_model.Model.point_arrays]?mlx.mlx_array;
/// A point rides `per_layer` snapshot entries a layer, each two of its arrays (`Model.point_fields` by index, null for
/// the placeholder): the latent and rope rows, the scales and biases, the pooled keys, the open group. An entry's arrays
/// grow at one rate, which the SSD tier's split reads (`rowDivisors`).
const per_layer = 4;
const snap_slots = [per_layer][2]?usize{ .{ 0, 1 }, .{ 2, 3 }, .{ 4, null }, .{ 5, null } };

/// Tokens of rows one `g<n>` segment of an SSD entry holds: a point on this grid stores its small state alone, and a
/// conversation's rows go to its segments once.
pub const row_span: u32 = 8192;

/// Restore points one SSD entry keeps: the `row_span` grid out to a million tokens, with room for prompt-end
/// and reply-end points of earlier turns. A point holds only its small fixed arrays on disk.
pub const disk_checkpoint_cap: u32 = 160;

/// What the hot cache keeps beside its entries: for each conversation whose state stays live between its turns, the
/// last finished request's tokens and the restore points its prefill took, which the next turn may roll the state back
/// to (`rollbackLive`). A fresh cache keeps none.
pub const CacheState = Lives;

/// A load's own state keeps one record; a served load one per seat (`hy4_model.Model.Seat`), by the seat's index.
pub const Lives = struct {
    recs: [arch_seats.max]Live = @splat(.{}),

    pub fn deinit(self: *Lives, allocator: std.mem.Allocator) void {
        for (&self.recs) |*r| r.deinit(allocator);
    }
};

/// Record `i`'s tokens, null past the last (`prefix_arch.liveRecord`).
pub fn liveRecord(cs: *const CacheState, i: usize) ?@import("../arch/prefix.zig").LiveRecord {
    if (i >= cs.recs.len) return null;
    const r = &cs.recs[i];
    return .{
        .tokens = r.tokens.items,
        .has_tools = r.has_tools,
        .quant = r.kv,
        .vision_key = r.vision_key,
        .media_start = if (r.media_start) |m| @as(usize, m) else null,
        .ready = r.epoch != null,
    };
}

/// Points the live record keeps: the conversation's newest, beside the running request's own (`Model.live_point_cap`).
pub const record_point_cap = 8;

/// The most the points a model holds in RAM take, whatever the context (`hy4_ledger.pointsBytes`): the record's and the
/// running request's.
pub const ram_tier_max_bytes: u64 = 250_000_000;

pub const Live = struct {
    points: std.ArrayList(hy4_model.Model.Point) = .empty,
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
        return live_points.anyUnflushed(self.points.items, disk);
    }

    /// Lets go of the points deeper than `pos`: a rollback to `pos` writes over their rows.
    fn dropPointsPast(self: *Live, pos: usize, m: State) void {
        while (self.points.items.len > 0 and self.points.items[self.points.items.len - 1].pos > pos) {
            const p = self.points.pop().?;
            m.releasePoint(&p);
        }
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
        while (self.points.items.len > record_point_cap) {
            const p = self.points.orderedRemove(0);
            m.releasePoint(&p);
        }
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
        var best: ?usize = null;
        for (self.points.items) |*p| if (p.pos > self.base and p.pos < end and (best == null or p.pos > best.?)) {
            best = p.pos;
        };
        return best;
    }

    /// What of the record's state serves a request with no read: its position, and the point to roll back to (null:
    /// the state continues as it stands).
    pub const Serve = struct { pos: usize, point: ?*const hy4_model.Model.Point };

    /// Where the state `r`, the record's, serves a request over `prompt` at KV width `want`: where the last request's
    /// tokens and the prompt part (one short of the prompt, which must forward its last token, and within `media_cap`),
    /// the state as it stands when it is still the record's and stands within that, else the deepest point within it.
    /// A turn under other tools, or a state at another width, takes neither.
    pub fn serves(self: *const Live, r: *const hy4_model.Request, want: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media_cap: usize) ?Serve {
        const tokens = self.tokens.items;
        if (self.epoch != r.epoch or tokens.len == 0 or prompt.len < 2 or self.has_tools != has_tools) return null;
        if (r.kv.scheme != want.scheme or r.kv.bits != want.bits or r.kv.group_size != want.group_size) return null;
        const shared = std.mem.indexOfDiff(u32, tokens, prompt) orelse @min(tokens.len, prompt.len);
        const limit = @min(@min(shared, prompt.len - 1), media_cap);
        if (self.version == r.version and r.pos > 0 and r.pos <= limit) return .{ .pos = r.pos, .point = null };
        var best: ?*const hy4_model.Model.Point = null;
        for (self.points.items) |*p| if (p.pos <= limit and (best == null or p.pos > best.?.pos)) {
            best = p;
        };
        return .{ .pos = (best orelse return null).pos, .point = best };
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
    if (live.tokens.items.len > 0 and m.serves_requests) if (r.seat) |seat| if (r.pending_turn.asked > 0) {
        m.seats[seat].turn = r.pending_turn;
        r.pending_turn = .{};
    };
}

/// The record of a load's own state (seat 0's on a served load).
pub fn liveOf(hc: *pc.HotPrefixCache) *Live {
    return &hc.arch.hy4flash.recs[0];
}

/// The record of the state `m` runs: its own state's one, else that of the seat the lent request holds. Null for a
/// served request with no seat, which keeps none: its points go to the SSD tier.
pub fn liveFor(hc: *pc.HotPrefixCache, m: *const hy4_model.Model) ?*Live {
    if (!m.serves_requests) return &hc.arch.hy4flash.recs[0];
    const r = m.bound orelse return null;
    return &hc.arch.hy4flash.recs[r.seat orelse return null];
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
    pub fn addPoint(self: *Held, arrays: []const [hy4_model.Model.point_arrays]?mlx.mlx_array) !void {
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
        var arrays: [hy4_model.max_state_arrays]mlx.mlx_array = undefined;
        for (r.state[0..layers]) |*st| for (hy4_model.stateArrays(st, &arrays)) |a| try self.take(a, true);
        if (r.last_hidden) |h| try self.take(h, true);
        if (r.hidden_fixed) |h| try self.take(h, true);
        for (r.last_picks[0..layers]) |pk| if (pk) |p| {
            try self.take(p.rows, true);
            try self.take(p.keep, true);
        };
        for (r.picks_fixed[0..layers]) |pf| for (pf) |b| if (b) |a| try self.take(a, true);
        for (r.picks_rows[0..layers]) |pf| for (pf) |b| if (b) |a| try self.take(a, true);
        for (r.key_journal[0..layers]) |b| if (b) |a| try self.take(a, true);
        if (r.rows_streams) |h| try self.take(h, true);
        try self.addPoint(r.mark_fixed[0..layers]);
        if (r.mark_hidden) |h| try self.take(h, true);
        for (r.logits_fixed) |b| if (b) |a| try self.take(a, true);
        try self.addPoints(r, layers);
    }

    /// The request's state (with a drafter's handover, picks and mark blocks) and the `Points` slots.
    pub fn addModel(self: *Held, m: State) !void {
        try self.addRequest(m.reqConst(), m.config.layers);
    }
};

pub fn requestHeldBytes(r: *const hy4_model.Request) u64 {
    const gpa = r.gpa orelse return 0;
    const layers: usize = if (r.model) |m| m.config.layers else @import("hy4_config.zig").max_layers;
    var held: Held = .{ .gpa = gpa };
    defer held.deinit();
    held.addRequest(r, layers) catch |err| std.log.err("[hy4-prefix] the request's held bytes are short: {s}", .{@errorName(err)});
    return held.bytes;
}

/// What the model's `Points` slots hold past its state, each buffer once (the RAM tier, which `ram_tier_max_bytes`
/// bounds).
pub fn pointsHeldBytes(m: State) !u64 {
    const r = m.reqConst();
    var held: Held = .{ .gpa = m.gpa };
    defer held.deinit();
    var arrays: [hy4_model.max_state_arrays]mlx.mlx_array = undefined;
    for (r.state[0..m.config.layers]) |*st| for (hy4_model.stateArrays(st, &arrays)) |a| try held.take(a, false);
    try held.addPoints(r, m.config.layers);
    return held.bytes;
}

/// What the model holds past what the hot cache's entries bill: the state it parks or runs, its running points and the
/// live record's. The scheduler reads it as the model's own state (`hy4_sched.modelStateBytes`, `parkedStateBytes`).
pub fn heldBytes(m: State, hc: ?*pc.HotPrefixCache) u64 {
    var held: Held = .{ .gpa = m.gpa };
    defer held.deinit();
    heldBytesInto(&held, m, hc) catch |err| std.log.err("[hy4-prefix] the model's held bytes are short: {s}", .{@errorName(err)});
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
    if (!m.serves_requests or m.seats.len == 0 or r.seat != null or r.pos != 0) return;
    var views: [arch_seats.max]arch_seats.View = undefined;
    const all = seatViews(hc, m, kv, prompt, has_tools, media_limits, &views);
    const i = arch_seats.take(all) orelse
        return log.info("[hy4-prefix] every live seat is held ({d}): this request keeps no live record, and its next turn restores from the SSD tier req={d}\n", .{ m.seats.len, request_id });
    if (all[i].parked and all[i].reach == 0) {
        const lent = m.lend(&m.seats[i].req);
        defer lent.end();
        flushLive(hc, m, "another conversation takes the seat");
    }
    m.takeSeat(r, i);
    r.pending_turn = .{ .asked = prompt.len, .landed = all[i].reach };
}

/// The model's seats as `arch_seats` chooses among them for a request over `prompt` at KV width `kv` (null: each
/// seat's own).
fn seatViews(hc: *pc.HotPrefixCache, m: *const hy4_model.Model, kv: ?kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media_limits: kv_disk_cache.MediaLimits, views: *[arch_seats.max]arch_seats.View) []const arch_seats.View {
    for (m.seats, views[0..m.seats.len], 0..) |*seat, *v, i| {
        const live = &hc.arch.hy4flash.recs[i];
        v.* = .{ .held = seat.holder != null, .parked = seat.req.pos > 0, .used = seat.used };
        if (v.held or !v.parked) continue;
        const got = live.serves(&seat.req, kv orelse seat.req.kv, prompt, has_tools, media_limits.ceilingFor(live.vision_key, live.media_start)) orelse continue;
        if (got.pos >= seat.turn.ownFrom(live.pointBelow(seat.turn.asked))) v.reach = got.pos;
    }
    return views[0..m.seats.len];
}

/// Cuts parked seat `i`'s stores back to the rows they hold: the reserve its last request left past them goes. The
/// bytes freed.
fn trimSeat(m: State, i: usize) u64 {
    const seat = &m.seats[i];
    const before = seatBytes(m, i);
    {
        const had = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had);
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
    var views: [arch_seats.max]arch_seats.View = undefined;
    const own: ?usize = if (arch_seats.take(seatViews(hc, m, kv, prompt, has_tools, media_limits, &views))) |i| (if (views[i].reach > 0) i else null) else null;
    var got: u64 = 0;
    // An ask for everything (unload, a flush of all) releases whole seats: a cut first would copy rows to free them.
    if (want != std.math.maxInt(u64)) for (m.seats, 0..) |*seat, i| {
        if (got >= want) break;
        if (seat.holder == null and seat.req.pos > 0) got += trimSeat(m, i);
    };
    while (got < want) {
        for (m.seats, views[0..m.seats.len]) |*seat, *v| v.* = .{ .held = seat.holder != null, .parked = seat.req.pos > 0, .used = seat.used };
        const i = arch_seats.release(views[0..m.seats.len], own) orelse break;
        got += seatBytes(m, i);
        {
            const lent = m.lend(&m.seats[i].req);
            defer lent.end();
            releaseLive(hc, m, "admission");
        }
        m.dropSeat(i);
    }
    return got;
}

/// `flushLive` for every parked seat of a served load (unload, idle, shutdown).
pub fn flushSeats(hc: *pc.HotPrefixCache, m: State, why: []const u8) void {
    for (m.seats) |*seat| if (seat.holder == null and seat.req.pos > 0) {
        const lent = m.lend(&seat.req);
        defer lent.end();
        flushLive(hc, m, why);
    };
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

/// A served model's stored points keep their state only for the SSD write-through (`captureCheckpoint`): what it keeps
/// in RAM is its seats' live states, so a RAM tier's entries alone never restore.
pub fn ramHoldsNoState(xfm: *trunk.Trunk) bool {
    const m = xfm.arch_state.hy4flash.model orelse return false;
    return m.serves_requests;
}

/// Restore points one prefill or one RAM entry lists: positions, their state released once a write-through has taken
/// it or at once (`captureCheckpoint`), their small state the live points' (`Live`).
pub const checkpoint_cap: u32 = 4;

pub fn checkpointMax(global: u32) u32 {
    return if (global == 0) checkpoint_cap else @min(global, checkpoint_cap);
}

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
    writeThroughChain(hc, m, cache, prompt, has_tools, media, hc.takeCommitMeta().media_chain, restored, cps, stage, s);
}

fn writeThroughChain(hc: *pc.HotPrefixCache, m: State, cache: *const trunk.KVCache, prompt: []const u32, has_tools: bool, media: pc.MediaStamp, chain: []const pc.MediaSpan, restored: ?kv_disk_cache.RestoredRows, cps: []ssm_cache.SSMCheckpoint, stage: live_points.Stage, s: mlx.mlx_stream) void {
    defer for (cps) |*cp| cp.release();
    // A served request with no seat keeps no record: its live points go once the tier has what it takes of them.
    const live = liveFor(hc, m);
    defer if (live == null) m.dropLive();
    const d = if (hc.disk) |*dd| dd else return;
    if (!live_points.releaseOffGrid(live_points.gridSpan(d), cps, stage.tip(live != null, prompt.len))) return;
    const base = if (live) |l| l.base else m.reqConst().rows_base;
    const w = live_points.write(hc, cache.entries, cache.config, prompt, has_tools, media, chain, restored, cps, base, s);
    if (live) |l| if (w.id) |id| for ([_][]hy4_model.Model.Point{ l.points.items, m.req().live_points.items }) |list| live_points.markOnDisk(list, d, id);
    log.info("[hy4-prefix] restore points to SSD at {d}: {d:.2} MB staged\n", .{ prompt.len, @as(f64, @floatFromInt(w.bytes)) / 1e6 });
}

pub fn writeEndPoint(hc: *pc.HotPrefixCache, m: State, cache: *const trunk.KVCache, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, restored: ?kv_disk_cache.RestoredRows) void {
    const chain = hc.takeCommitMeta().media_chain;
    if (hc.disk == null or !hc.ssd_first or tokens.len < kv_disk_cache.MIN_PERSIST_TOKENS) return;
    const r = m.liveReqConst() catch |e| {
        log.err("[hy4-prefix] no restore point behind the reply: {s}\n", .{@errorName(e)});
        return;
    };
    if (r.pos != tokens.len) return;
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    var cps = [1]ssm_cache.SSMCheckpoint{captureKept(hc.allocator, m, tokens.len) catch |e| {
        log.warn("[hy4-prefix] no restore point behind the reply at {d}: {s}\n", .{ tokens.len, @errorName(e) });
        return;
    }};
    defer cps[0].deinit(hc.allocator);
    writeThroughChain(hc, m, cache, tokens, has_tools, media, chain, restored, &cps, .decode, m.s);
}

/// Writes the live record's points that are not on SSD yet, while the rows they stand on are still the state's own:
/// run where the state is about to be lost (another conversation takes it, unload, shutdown, idle). A record with
/// images is written under its vision key (`live_points.flush`).
pub fn flushLive(hc: *pc.HotPrefixCache, m: State, why: []const u8) void {
    const live = liveFor(hc, m) orelse return;
    const r = m.req();
    if (hc.disk == null or live.epoch != r.epoch or live.points.items.len == 0) return;
    // A pixel key with no boundary proves nothing about where its rows begin.
    if (live.vision_key != 0 and live.media_start == null) return;
    const had = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had);
    const rec: live_points.Record = .{ .tokens = live.tokens.items, .has_tools = live.has_tools, .vision_key = live.vision_key, .media_start = if (live.media_start) |v| @as(usize, v) else null, .media_chain = live.media_chain.items, .restored = live.restored_disk, .base = live.base };
    const f = live_points.flush(FlushCtx{ .m = m }, hc, live.points.items, rec, @min(live.tokens.items.len, r.pos), m.config.layers, r.kv, m.s, "[hy4-prefix]");
    if (f.id) |id| live_points.markOnDisk(r.live_points.items, &hc.disk.?, id);
    if (f.points == 0) return;
    log.info("[hy4-prefix] live points to SSD ({s}): {d} points to {d}, {d:.2} MB staged\n", .{ why, f.points, f.top, @as(f64, @floatFromInt(f.bytes)) / 1e6 });
}

/// How `flushLive` captures a live point; its records need no rows marker (`DiskTier.points_hold_state`).
const FlushCtx = struct {
    m: State,

    pub fn capture(self: FlushCtx, allocator: std.mem.Allocator, p: *const hy4_model.Model.Point) !ssm_cache.SSMCheckpoint {
        return captureLive(allocator, self.m, p);
    }

    pub fn prepare(_: FlushCtx, _: *trunk.KVCache) !void {}
};

/// The state is about to be replaced: its record reaches SSD (`flushLive`), then goes.
pub fn releaseLive(hc: *pc.HotPrefixCache, m: State, why: []const u8) void {
    const live = liveFor(hc, m) orelse return;
    flushLive(hc, m, why);
    live.clear(m);
}

pub fn handover(hc: *pc.HotPrefixCache, m: State, _: mlx.mlx_stream) void {
    releaseLive(hc, m, "handover");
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
    const live = liveFor(hc, m) orelse return null;
    if (rollbackLiveInPlace(hc, live, m, target_cache, target_moe_seq_offset, s, prompt_ids, has_tools, media_limits, ram_match)) |res| return res;
    // The request starts the state over or restores a stored point: the record's points reach SSD first.
    releaseLive(hc, m, "handover");
    return null;
}

fn rollbackLiveInPlace(
    hc: *pc.HotPrefixCache,
    live: *Live,
    m: State,
    target_cache: *trunk.KVCache,
    target_moe_seq_offset: *usize,
    s: mlx.mlx_stream,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    ram_match: ?pc.RamMatch,
) ?pc.LookupResult {
    const r = m.req();
    // A record of another state: its points' rows are gone.
    if (live.epoch != r.epoch) {
        live.clear(m);
        return null;
    }
    // The state and its points hold rows at the width they were made at; a request at another starts over.
    const got = live.serves(r, target_cache.config, prompt_ids, has_tools, media_limits.ceilingFor(live.vision_key, live.media_start)) orelse return null;
    const in_place = got.point == null;
    const best = got.point;
    const pos = got.pos;
    // A stored point deeper than the live one serves instead: the RAM entry's, or the SSD tier's.
    var stored: usize = if (ram_match) |rm| blk: {
        const cps = hc.entries.items[rm.idx].ssm_checkpoints orelse break :blk 0;
        break :blk (pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, rm.shared) orelse break :blk 0).pos;
    } else 0;
    if (hc.disk) |*d| if (d.bestHybridMatch(prompt_ids, has_tools, target_cache.config, @intCast(prompt_ids.len), media_limits)) |hm| {
        stored = @max(stored, hm.cp);
    };
    if (stored > pos) return null;
    // The points a request kept and never published are past the record's: not this request's.
    m.dropLive();
    // Rolling back strictly below an unflushed tip would discard it permanently: flush to SSD while its rows stand.
    if (hc.disk) |*d| {
        const covered = @min(live.tokens.items.len, r.pos);
        var has_unflushed_above = false;
        for (live.points.items) |*p| if (p.pos > pos and p.pos <= covered and p.pos >= kv_disk_cache.MIN_PERSIST_TOKENS and !live_points.onDisk(p.disk_id, p.pos, d)) {
            has_unflushed_above = true;
            break;
        };
        if (has_unflushed_above) flushLive(hc, m, "rollback");
    }
    if (!in_place) {
        const had = mlx.errorPending();
        m.rollbackPoint(best.?, prompt_ids.len) catch |err| {
            log.warn("  [hy4-prefix] live state not rolled back: {s}\n", .{@errorName(err)});
            live.clear(m);
            m.reset();
            mlx.dropLatchedErrorUnless(had);
            return null;
        };
    }
    live.dropPointsPast(pos, m);
    if (live.tokens.items.len > pos) live.tokens.shrinkRetainingCapacity(pos);
    const stamped = pc.truncatedMediaKey(live.media_chain.items, live.vision_key, if (live.media_start) |v| @as(usize, v) else null, pos);
    live.vision_key = stamped.key;
    live.media_start = stamped.start;
    live.base = pos;
    target_cache.truncate(0, s) catch {};
    target_cache.step = pos;
    target_moe_seq_offset.* = pos;
    hc.last_restored_live = true;
    return .{ .matched = pos, .full_match = false, .slot_owned = true };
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
fn captureLive(allocator: std.mem.Allocator, m: State, p: *const hy4_model.Model.Point) !ssm_cache.SSMCheckpoint {
    const points = try allocator.alloc(Point, m.config.layers);
    defer allocator.free(points);
    try m.pointArrays(p, points);
    errdefer freePoints(points);
    try m.captureRows(points, p.pos);
    return pack(allocator, m, points, p.pos);
}

/// `points` (taken: their slots emptied) as a checkpoint at `pos`, `per_layer` snapshot entries a layer.
fn pack(allocator: std.mem.Allocator, m: State, points: []Point, pos: usize) !ssm_cache.SSMCheckpoint {
    const n = m.config.layers;
    const layers = allocator.alloc(ssm_cache.SSMCacheEntrySnapshot, per_layer * n) catch |err| {
        freePoints(points);
        return err;
    };
    // The absent arrays share the model's placeholder.
    const first = m.placeholder orelse return error.Hy4CheckpointPlaceholder;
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
    const end: usize = @intCast(trunk.KVCache.requestEnd(prompt, max_tokens, prompt +| max_tokens, past_end));
    const r = try m.liveReq();
    if (end >= r.pos) try m.reserveFor(end) else r.reach = end;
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
    if (m.keepsRecord()) m.keepLivePoint() catch |err| std.log.warn("[hy4-prefix] live point at {d} not kept: {s}", .{ cp.pos, @errorName(err) });
}

/// Installs the deepest point of `e` at or below `restore_cap`; the position it stands at, 0 when none serves.
pub fn restoreEntry(hc: *pc.HotPrefixCache, m: State, e: *pc.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
    const cps = e.ssm_checkpoints orelse return 0;
    const cp = pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, restore_cap) orelse return 0;
    if (cp.isReleased() or cp.pos > prompt_ids.len) return 0;
    try restore(m, cp, prompt_ids);
    if (liveFor(hc, m)) |live| live.base = cp.pos else m.req().rows_base = cp.pos;
    return cp.pos;
}

/// The SSD namespace of a cache-biased load (`--expert-cache-bias`): its states come from picks the expert cache steered,
/// so no exact boot reads them. An exact load keeps the config's own namespace (null).
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const model.ModelConfig, model_dir: []const u8, xfm: *trunk.Trunk) !?[]u8 {
    _ = .{ model_dir, xfm };
    const bias = config.expertCacheBias();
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
    try setRowSpan(allocator, &c, disk, row_span, @import("../bills.zig").defaultKvBits(config));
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
    rows: [@import("hy4_config.zig").max_layers][hy4_model.Model.point_arrays]usize = @splat(@splat(0)),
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
    if (m.keepsRecord()) m.keepLivePoint() catch |err| std.log.warn("[hy4-prefix] live point at {d} not kept: {s}", .{ job.pos, @errorName(err) });
}

/// The point at `pos` of the tier's entry `idx` read whole into the request's state, which then stands at it.
pub fn restoreDiskInto(d: *kv_disk_cache.DiskTier, m: State, target_cache: *trunk.KVCache, idx: usize, pos: u32, ids: []const u32) !void {
    var into: Into = .{ .m = m };
    const job = try planDiskInto(d, m, target_cache, idx, pos, &into);
    defer job.deinit();
    while (try job.step(std.math.maxInt(u64))) {}
    try installDisk(d, m, target_cache, job, &into, ids);
}

/// A restore that would not read or install: the state is left empty for the RAM or cold path, and an entry whose
/// file is unreadable dies. A request that left its restore (`error.Cancelled`) blames no entry.
fn restoreFailed(d: *kv_disk_cache.DiskTier, m: State, target_cache: *trunk.KVCache, entry_id: u64, err: anyerror, refusals: u64, had: bool) void {
    if (err != error.Cancelled) {
        std.log.warn("  [disk-cache] Hy4 restore failed: {s}; RAM or cold path", .{@errorName(err)});
        for (d.entries.items, 0..) |*e, idx| if (e.id == entry_id) {
            pc.HotPrefixCache.poisonUnreadable(d, idx, err, refusals);
            break;
        };
    }
    target_cache.truncate(0, m.s) catch {};
    m.reset();
    mlx.dropLatchedErrorUnless(had);
}

/// The request stands on rows `[0, cp)` of the tier's entry `entry_id`, read where they are on SSD.
fn restoredFromDisk(hc: *pc.HotPrefixCache, m: State, entry_id: u64, cp: u32) pc.LookupResult {
    hc.last_restored_disk_id = entry_id;
    const r = m.req();
    if (liveFor(hc, m)) |live| {
        live.base = cp;
        live.restored_disk = .{ .id = entry_id, .rows = cp };
    } else r.rows_base = cp;
    // The point the request restored is on SSD where it was read.
    if (r.live_points.items.len > 0) r.live_points.items[r.live_points.items.len - 1].disk_id = entry_id;
    return .{ .matched = cp, .full_match = false, .slot_owned = true, .disk_restore = .{ .id = entry_id, .rows = cp } };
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
    _ = dflash_target;
    _ = s;
    const hm = d.bestHybridMatch(prompt_ids, has_tools, target_cache.config, @intCast(prompt_ids.len), media_limits) orelse return null;
    if (@as(usize, hm.cp) < ram_eff + kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) return null;
    // A reservation past the state's grows it: the state's own room, whatever cap the last forward left.
    const cap = mlx.engine.uncapped();
    defer mlx.engine.capped(cap);
    const had = mlx.errorPending();
    const refusals = mlx.memoryRefusals();
    const entry_id = d.entries.items[hm.idx].id;
    restoreDiskInto(d, m, target_cache, hm.idx, hm.cp, prompt_ids) catch |err| {
        restoreFailed(d, m, target_cache, entry_id, err, refusals, had);
        return null;
    };
    return restoredFromDisk(hc, m, entry_id, hm.cp);
}

/// `restoreDisk` in parts (`pc.PendingRestore`): the plan here, the reads in steps that touch no state, the install
/// at `finish`. The model is lent to the request for the plan and for the finish, not for the steps between.
const DiskJob = struct {
    hc: *pc.HotPrefixCache,
    d: *kv_disk_cache.DiskTier,
    m: State,
    target_cache: *trunk.KVCache,
    ids: []const u32,
    entry_id: u64,
    into: Into,
    point: *kv_disk_cache.DiskTier.PointJob,

    fn step(ctx: *anyopaque, max_bytes: u64) anyerror!bool {
        const job: *DiskJob = @ptrCast(@alignCast(ctx));
        return job.point.step(max_bytes);
    }

    fn finish(ctx: *anyopaque, failed: ?anyerror) ?pc.LookupResult {
        const job: *DiskJob = @ptrCast(@alignCast(ctx));
        defer job.hc.allocator.destroy(job);
        defer job.point.deinit();
        const cap = mlx.engine.uncapped();
        defer mlx.engine.capped(cap);
        const had = mlx.errorPending();
        // Counted from here: a read's error is no memory refusal, whatever other requests were refused meanwhile.
        const refusals = mlx.memoryRefusals();
        const err = failed orelse blk: {
            installDisk(job.d, job.m, job.target_cache, job.point, &job.into, job.ids) catch |e| break :blk e;
            return restoredFromDisk(job.hc, job.m, job.entry_id, job.point.pos);
        };
        restoreFailed(job.d, job.m, job.target_cache, job.entry_id, err, refusals, had);
        return null;
    }
};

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
    const hm = d.bestHybridMatch(prompt_ids, has_tools, target_cache.config, @intCast(prompt_ids.len), media_limits) orelse return null;
    if (@as(usize, hm.cp) < ram_eff + kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) return null;
    const cap = mlx.engine.uncapped();
    defer mlx.engine.capped(cap);
    const had = mlx.errorPending();
    const refusals = mlx.memoryRefusals();
    const entry_id = d.entries.items[hm.idx].id;
    const job = hc.allocator.create(DiskJob) catch |err| {
        restoreFailed(d, m, target_cache, entry_id, err, refusals, had);
        return null;
    };
    job.* = .{ .hc = hc, .d = d, .m = m, .target_cache = target_cache, .ids = prompt_ids, .entry_id = entry_id, .into = .{ .m = m }, .point = undefined };
    job.point = planDiskInto(d, m, target_cache, hm.idx, hm.cp, &job.into) catch |err| {
        hc.allocator.destroy(job);
        restoreFailed(d, m, target_cache, entry_id, err, refusals, had);
        return null;
    };
    hc.pending_restore = .{ .ctx = job, .step = DiskJob.step, .finish = DiskJob.finish };
    return .{ .matched = 0, .full_match = false, .pending = true };
}

test "hy4 prefix: a cache-biased load's SSD tier is its own namespace, apart from an exact load's, and the flag off keeps the exact one (HY4_STQ_TINY)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const settings = @import("../model_settings.zig");
    const flag_was = settings.expert_cache_bias_flag;
    defer settings.expert_cache_bias_flag = flag_was;
    settings.expert_cache_bias_flag = null;
    const fingerprint = struct {
        fn of(al: std.mem.Allocator, i: std.Io, d: []const u8, bias: ?f32) ![]u8 {
            const config = model.ModelConfig{ .model_type = "hy_v4_flash", .overrides = .{ .expert_cache_bias = bias }};
            const key = try diskLayoutKey(al, &config, d, undefined);
            defer if (key) |k| al.free(k);
            return @import("../disk_placement.zig").modelFingerprintFor(al, i, d, key orelse config.cacheLayoutNamespace(), null);
        }
    }.of;
    const exact = try fingerprint(a, io, dir, null);
    defer a.free(exact);
    const off = try fingerprint(a, io, dir, 0);
    defer a.free(off);
    const biased = try fingerprint(a, io, dir, 0.05);
    defer a.free(biased);
    const other = try fingerprint(a, io, dir, 0.1);
    defer a.free(other);
    try std.testing.expectEqualStrings(exact, off);
    try std.testing.expect(!std.mem.eql(u8, exact, biased));
    try std.testing.expect(!std.mem.eql(u8, biased, other));
    // The launch flag outranks the setting: a flag of 0 is an exact boot.
    settings.expert_cache_bias_flag = 0;
    const flag_off = try fingerprint(a, io, dir, 0.05);
    defer a.free(flag_off);
    try std.testing.expectEqualStrings(exact, flag_off);
}

test "hy4 prefix: setDiskGrownSpec sets row_bytes from the configured KV width (8 and 16)" {
    const bills = @import("../bills.zig");
    const B = @import("hy4_ledger.zig");
    const hy4_config = @import("hy4_config.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    const prev_kv = bills.launch_state.configured_kv_quant;
    defer bills.launch_state.configured_kv_quant = prev_kv;
    bills.launch_state.configured_kv_quant = null;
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
        var mc = model.ModelConfig{ .model_type = "hy_v4_flash", .hy4flash = c, .overrides = .{ .kv_quant = case.kv }};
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
    const row: [hy4_model.Model.point_arrays]?mlx.mlx_array = .{ a, b, shared, null, null, null };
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
