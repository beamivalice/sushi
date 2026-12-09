//! Unified restore-point and seat prefix controller shared across whole-state checkpoint architectures.
//!
//! Owns the arch-agnostic orchestration of:
//! - per-seat live-record tables (`Lives`), lookup metadata projection (`liveRecord`), and seat routing (`liveOf`/`liveFor`)
//! - pure restore-point / cursor / media-boundary invariants (`sharedPrefixLen`, `restoreLimit`, `bestPointAtOrBelow`,
//!   `pointBelow`, `evictionIndex`, `dropPointsPast`, `dropPointsAtOrPast`, `trimPointsForAppend`, `trimOldestToCap`,
//!   `hasUnflushedAbove`, `commitPendingTurn`)
//! - seat lifecycle (`seatViews`, `seatRequest`, `releaseSeats`, `flushSeats`, `flushAll`, `seatsBytes`)
//! - live-record persistence and rollback (`writeThroughChain`, `flushLive`, `releaseLive`, `handover`, `rollbackLive`)
//! - RAM entry and direct-into-state SSD restores, whole and stepped (`restoreEntry`, `reserveRequest`,
//!   `restoreDiskInto`, `planDiskRestore`, `restoreDisk`)
//!
//! Parameterized at compile time over an engine bridge `B` (`EngineBridge` in production, host mocks in `test-host`)
//! and an arch adapter `A`, keeping zero architecture names and zero MLX links in the host tier.
const std = @import("std");
const arch_seats = @This();
const prefix_policy = @import("../prefix_policy.zig");
const kv_quant = @import("../kv_quant_config.zig");
const log = @import("../log.zig");
const io_util = @import("../io_util.zig");

// ============================================================================
// Seat selection & lifecycle primitives (folded from src/arch/seats.zig)
// ============================================================================

/// The most seats a load fixes: a model's `max_concurrent` is never more.
pub const max = @import("../sched_policy.zig").MAX_BATCH_GROUP;

/// One seat as a choice reads it.
pub const View = struct {
    /// A running request holds it.
    held: bool = false,
    /// It parks a state whose record a flush would write or a next turn continue.
    parked: bool = false,
    /// Tokens of the new prompt the parked state serves with no read, when the prompt is its conversation's next turn
    /// (`Turn.ownFrom`); 0 for any other.
    reach: usize = 0,
    /// The table's clock when it was last taken or parked.
    used: u64 = 0,
};

/// What a seat remembers of the last request it ran: enough to tell its conversation's next turn (a reply continued,
/// regenerated, its last message edited) from another conversation that only shares a prefix with it, a common system
/// prompt say. Only the first counts as a seat's `reach`: the other takes a seat of its own.
pub const Turn = struct {
    /// The prompt's length.
    asked: usize = 0,
    /// Where the prompt landed on the seat's record, continued or rolled back; 0 when it began the record.
    landed: usize = 0,

    /// The position a prompt must be served from to be this conversation's: where the last request landed, else the
    /// deepest point its own prompt left on the record (`prompt_point`, null when it left none short of `asked`).
    pub fn ownFrom(self: Turn, prompt_point: ?usize) usize {
        if (self.landed > 0) return self.landed;
        return prompt_point orelse self.asked -| 1;
    }
};

/// The seat a new request takes: the one whose conversation its prompt continues furthest (the latest used of equals),
/// else one that parks nothing, else the least recently used, whose record the request's lookup writes to SSD before
/// the state is reused. Null when a running request holds every seat.
pub fn take(views: []const View) ?usize {
    var best: ?usize = null;
    for (views, 0..) |v, i| {
        if (v.held) continue;
        const b = views[
            best orelse {
                best = i;
                continue;
            }
        ];
        const better = if (v.reach != b.reach)
            v.reach > b.reach
        else if (v.reach > 0)
            v.used > b.used
        else if (v.parked != b.parked)
            !v.parked
        else
            v.parked and v.used < b.used;
        if (better) best = i;
    }
    return best;
}

/// The parked seat admission releases next: the least recently used, `spare` (the seat the waiting prompt continues)
/// only when no other is left. Null when nothing is parked.
pub fn release(views: []const View, spare: ?usize) ?usize {
    var best: ?usize = null;
    for (views, 0..) |v, i| {
        if (v.held or !v.parked or spare == i) continue;
        if (best == null or v.used < views[best.?].used) best = i;
    }
    if (best != null) return best;
    const s = spare orelse return null;
    return if (!views[s].held and views[s].parked) s else null;
}

/// One live seat slot holding a parked conversation's request state between turns.
pub fn Seat(comptime Request: type) type {
    return struct {
        /// The parked request: holds state while no slot runs it and is lent where read parked (a flush).
        req: Request = .{},
        /// The slot request currently running this seat's conversation.
        holder: ?*Request = null,
        /// The model's `seat_clock` when this seat was last taken or parked.
        used: u64 = 0,
        /// The last request seated here.
        turn: Turn = .{},
    };
}

/// Scoped borrow guard restoring `(bound, own_lent)` on `end()` (or `endForward()` for multi-request loads).
pub fn Lent(comptime Request: type) type {
    return struct {
        const Self = @This();
        bound_ptr: *?*Request,
        own_lent_ptr: *bool,
        serves_multi_ptr: *const bool,
        was: ?*Request,
        was_own: bool = false,

        pub fn capture(bound: *?*Request, own_lent: *bool, serves_multi: *const bool) Self {
            return .{
                .bound_ptr = bound,
                .own_lent_ptr = own_lent,
                .serves_multi_ptr = serves_multi,
                .was = bound.*,
                .was_own = own_lent.*,
            };
        }

        pub fn lend(bound: *?*Request, own_lent: *bool, serves_multi: *const bool, r: *Request) Self {
            const was = capture(bound, own_lent, serves_multi);
            bound.* = r;
            own_lent.* = false;
            return was;
        }

        pub fn lendOwn(bound: *?*Request, own_lent: *bool, serves_multi: *const bool) Self {
            const was = capture(bound, own_lent, serves_multi);
            bound.* = null;
            own_lent.* = true;
            return was;
        }

        pub fn end(self: Self) void {
            self.bound_ptr.* = self.was;
            self.own_lent_ptr.* = self.was_own;
        }

        /// Closes a forward's scope: multi-request loads unwind on every forward, while single-request loads stay bound.
        pub fn endForward(self: Self) void {
            if (self.serves_multi_ptr.*) self.end();
        }
    };
}

/// True when the model currently has a valid request state lent (always true on single-request loads).
pub fn isLent(serves_multi: bool, has_bound: bool, own_lent: bool) bool {
    return !serves_multi or has_bound or own_lent;
}

/// True when the active request keeps a live prefix record (always on single-request loads; seated requests only when multi).
pub fn keepsRecord(comptime Request: type, serves_multi: bool, bound: ?*const Request) bool {
    if (!serves_multi) return true;
    const r = bound orelse return false;
    return r.seat != null;
}

/// True when `r` is the parked backing `Request` inside `seats` (not a live slot request holding it).
pub fn isParked(comptime Request: type, seats: []const Seat(Request), r: *const Request) bool {
    const i = r.seat orelse return false;
    return i < seats.len and &seats[i].req == r;
}

/// Resets what seat `i` parks; a held seat's state belongs to its running request and stays.
pub fn drop(comptime Request: type, seats: []Seat(Request), i: usize) void {
    if (i >= seats.len) return;
    const seat = &seats[i];
    if (seat.holder != null) return;
    seat.req.reset();
    seat.turn = .{};
}

/// Whole-request seat take for models whose `Request` owns its full KV/history state inline:
/// swaps `r` with `seats[i].req` while keeping `logits_fixed`/`logits_turn` pinned to the slot request.
pub fn swapTake(
    comptime Request: type,
    comptime Model: type,
    comptime Arr: type,
    seats: []Seat(Request),
    seat_clock: *u64,
    bound: ?*const Request,
    m: *Model,
    r: *Request,
    i: usize,
) void {
    const seat = &seats[i];
    std.debug.assert(seat.holder == null and r.seat == null and r.pos == 0 and bound != r);
    seat_clock.* += 1;
    seat.used = seat_clock.*;
    seat.holder = r;
    std.mem.swap(Request, r, &seat.req);
    // Logits rings belong to the slot's Request, never to the parked seat: a cancelled slot's
    // Generator may still hold a pending logits view until cleanup/deinit.
    std.mem.swap([2]?Arr, &r.logits_fixed, &seat.req.logits_fixed);
    std.mem.swap(u1, &r.logits_turn, &seat.req.logits_turn);
    seat.req.seat = @intCast(i);
    seat.req.model = null;
    r.seat = @intCast(i);
    r.model = m;
    r.pending_turn = .{};
    // Never carry the evicted conversation's `reach` into the new request's lookup.
    r.reach = 0;
}

/// Whole-request seat park matching `swapTake`: parks `r`'s state back on its seat and restores the empty
/// slot request while keeping `logits_fixed`/`logits_turn` pinned to `r`.
pub fn swapPark(
    comptime Request: type,
    comptime Arr: type,
    seats: []Seat(Request),
    seat_clock: *u64,
    bound: *?*Request,
    r: *Request,
) void {
    const seat = &seats[r.seat orelse return];
    std.debug.assert(seat.holder == r);
    if (bound.* == r) bound.* = null;
    seat.holder = null;
    if (r.pos > 0) {
        seat_clock.* += 1;
        seat.used = seat_clock.*;
    } else {
        seat.turn = .{};
    }
    std.mem.swap(Request, r, &seat.req);
    std.mem.swap([2]?Arr, &r.logits_fixed, &seat.req.logits_fixed);
    std.mem.swap(u1, &r.logits_turn, &seat.req.logits_turn);
    seat.req.model = null;
    seat.req.pending_turn = .{};
    r.pending_turn = .{};
    r.seat = null;
}

/// Concrete scoped override guard for an optional boolean flag (e.g. `rows_lm_head_nax`).
pub const ScopedOptBool = struct {
    ptr: *?bool,
    prev: ?bool,

    pub fn push(ptr: *?bool, v: ?bool) ScopedOptBool {
        const saved: ScopedOptBool = .{ .ptr = ptr, .prev = ptr.* };
        ptr.* = v;
        return saved;
    }

    pub fn end(self: ScopedOptBool) void {
        self.ptr.* = self.prev;
    }
};

/// Default live restore points kept in RAM beside a conversation's parked state.
pub const default_live_point_cap: u32 = 8;

/// Default token span of one append-only row segment (`g<n>`) in the SSD tier.
pub const default_row_span: u32 = 8192;

/// Default restore-point cap per SSD entry (covers the row-segment grid out to 1M tokens plus turn tips).
pub const default_disk_checkpoint_cap: u32 = 160;

/// Default stored checkpoints kept per prefill or RAM entry.
pub const default_checkpoint_cap: u32 = 4;

/// Max off-grid live restore points flushed to SSD on a grown-segment tier (`HELD_POINTS_PER_REQUEST = 2`:
/// the newest tip plus at most one spare below it for regenerate / thinking-strip fallback).
pub const flush_off_grid_cap: usize = 2;

/// Clamps the launch-configured checkpoint cap to `default_checkpoint_cap` (0 means default).
pub fn checkpointMax(global: u32) u32 {
    return checkpointMaxCap(default_checkpoint_cap, global);
}

/// Clamps `global` to `cap` (0 means `cap`).
pub fn checkpointMaxCap(cap: u32, global: u32) u32 {
    return if (global == 0) cap else @min(global, cap);
}

/// Per-seat live-record table stored in `HotPrefixCache.arch.<arch>`.
/// A one-row load uses slot 0; a seated multi-request load indexes by seat.
pub fn Lives(comptime Record: type) type {
    return struct {
        recs: [arch_seats.max]Record = @splat(.{}),

        pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            for (&self.recs) |*r| r.deinit(allocator);
        }

        pub fn first(self: *@This()) *Record {
            return &self.recs[0];
        }

        pub fn forSeat(self: *@This(), seated: bool, seat: ?usize) ?*Record {
            if (!seated) return &self.recs[0];
            const idx = seat orelse return null;
            if (idx >= self.recs.len) return null;
            return &self.recs[idx];
        }
    };
}

/// Summary of one seat's status as the seat controller reads it.
pub const SeatMeta = struct {
    held: bool = false,
    parked: bool = false,
    used: u64 = 0,
    turn: arch_seats.Turn = .{},
};

/// Result of matching a prompt against a live record: `point_idx == null` continues the live state
/// in place at `pos` with no rollback; non-null selects `live.points.items[point_idx]` to roll back to.
pub const LiveMatch = struct {
    pos: usize,
    point_idx: ?usize,
};

/// Result of an SSD tier match for a restore-point lookup.
pub const DiskHit = struct {
    idx: usize,
    cp: u32,
};

/// Result of one write-through batch to the SSD tier.
pub const WrittenResult = struct {
    bytes: u64 = 0,
    id: ?u64 = null,
    elapsed_ns: u64 = 0,
};

/// Result of one live-record flush to the SSD tier.
pub const FlushResult = struct {
    points: usize = 0,
    top: usize = 0,
    bytes: u64 = 0,
    id: ?u64 = null,
    elapsed_ns: u64 = 0,
};

/// Length of the longest common prefix of two token sequences.
pub fn sharedPrefixLen(a: []const u32, b: []const u32) usize {
    return prefix_policy.commonPrefixLen(a, b, @min(a.len, b.len));
}

/// Deepest position a live restore may install: within the shared prefix, within `media_cap`,
/// leaving at least one prompt token to forward (`prompt_len -| 1`), and within `state_pos` when given.
pub fn restoreLimit(shared: usize, state_pos: ?usize, prompt_len: usize, media_cap: usize) usize {
    var limit = @min(shared, @min(media_cap, prompt_len -| 1));
    if (state_pos) |n| limit = @min(limit, n);
    return limit;
}

/// Index of the deepest point in `points` with `pos <= limit` (newest wins ties), or null if none fits.
pub fn bestPointAtOrBelow(points: anytype, limit: usize) ?usize {
    var best_idx: ?usize = null;
    var best_pos: usize = 0;
    for (points, 0..) |*p, i| {
        if (p.pos <= limit and (best_idx == null or p.pos >= best_pos)) {
            best_idx = i;
            best_pos = p.pos;
        }
    }
    return best_idx;
}

/// Deepest point position strictly between `base` and `end`, or null if none exists.
/// Used by `arch_seats.Turn.ownFrom` to distinguish a conversation's own prompt point from a shared prefix.
pub fn pointBelow(points: anytype, base: usize, end: usize) ?usize {
    var best: ?usize = null;
    for (points) |*p| {
        if (p.pos > base and p.pos < end and (best == null or p.pos > best.?)) {
            best = p.pos;
        }
    }
    return best;
}

/// Index to evict when appending a new point to a full live point list.
/// While a rollback is open and index 0 holds the rollback anchor (`base`), evicts index 1 instead
/// so a cancel/retry or handover never loses the anchor point.
pub fn evictionIndex(points: anytype, open: bool, base: usize) usize {
    return if (open and points.len > 1 and points[0].pos == base) 1 else 0;
}

/// Pops and releases every trailing point in `list` strictly past `pos`.
pub fn dropPointsPast(
    comptime P: type,
    list: *std.ArrayList(P),
    pos: usize,
    ctx: anytype,
    comptime releaseFn: fn (@TypeOf(ctx), *P) void,
) void {
    while (list.items.len > 0 and list.items[list.items.len - 1].pos > pos) {
        var p = list.pop().?;
        releaseFn(ctx, &p);
    }
}

/// Pops and releases every trailing point in `list` at or past `pos`.
pub fn dropPointsAtOrPast(
    comptime P: type,
    list: *std.ArrayList(P),
    pos: usize,
    ctx: anytype,
    comptime releaseFn: fn (@TypeOf(ctx), *P) void,
) void {
    while (list.items.len > 0 and list.items[list.items.len - 1].pos >= pos) {
        var p = list.pop().?;
        releaseFn(ctx, &p);
    }
}

/// Evicts points until `list.items.len < cap`, preserving an open rollback anchor at index 0.
pub fn trimPointsForAppend(
    comptime P: type,
    list: *std.ArrayList(P),
    cap: usize,
    open: bool,
    base: usize,
    ctx: anytype,
    comptime releaseFn: fn (@TypeOf(ctx), *P) void,
) void {
    while (list.items.len > 0 and list.items.len >= cap) {
        var p = list.orderedRemove(evictionIndex(list.items, open, base));
        releaseFn(ctx, &p);
    }
}

/// Evicts oldest points from index 0 until `list.items.len <= cap`.
pub fn trimOldestToCap(
    comptime P: type,
    list: *std.ArrayList(P),
    cap: usize,
    ctx: anytype,
    comptime releaseFn: fn (@TypeOf(ctx), *P) void,
) void {
    while (list.items.len > cap) {
        var p = list.orderedRemove(0);
        releaseFn(ctx, &p);
    }
}

/// True if any point strictly past `pos` (within `covered` and at or past `min_persist`) is not on `disk`.
pub fn hasUnflushedAbove(
    points: anytype,
    pos: usize,
    covered: usize,
    min_persist: usize,
    disk: anytype,
    comptime onDiskFn: fn (?u64, usize, @TypeOf(disk)) bool,
) bool {
    for (points) |*p| {
        if (p.pos > pos and p.pos <= covered and p.pos >= min_persist and !onDiskFn(p.disk_id, p.pos, disk)) {
            return true;
        }
    }
    return false;
}

/// Whether `points[idx]` should be captured and flushed to SSD (or counted as unflushed by `live_points`).
///
/// On a grown-segment tier (`grid > 0`), full rows live once in `g<n>` segments while each off-grid point
/// writes a full copy of the arch's fixed rings plus unsegmented tail rows:
/// - Every unflushed on-grid point (`pos % grid == 0`) within `[min_persist, cap]` is always kept.
/// - Off-grid points strictly below the highest on-grid point in `points` (within `[min_persist, cap]`)
///   are skipped because that grid point already covers the prefix at or past them.
/// - Off-grid points strictly below the highest off-grid point at or below `base` (`dropSuperseded` rule)
///   are skipped before capture.
/// - At most `max_off_grid` newest distinct off-grid positions (`0` = unlimited) are kept.
/// - Duplicate positions resolve last-wins, and any position already on disk is skipped.
pub fn shouldFlushPoint(
    points: anytype,
    idx: usize,
    base: usize,
    min_persist: usize,
    cap: usize,
    grid: usize,
    max_off_grid: usize,
    disk: anytype,
    comptime onDiskFn: fn (?u64, usize, @TypeOf(disk)) bool,
) bool {
    const pos = points[idx].pos;
    if (pos < min_persist or pos > cap) return false;
    if (onDiskFn(points[idx].disk_id, pos, disk)) return false;
    for (points, 0..) |*q, j| {
        if (q.pos != pos) continue;
        if (onDiskFn(q.disk_id, pos, disk)) return false;
        if (j > idx) return false;
    }
    if (grid == 0 or pos % grid == 0) return true;

    var max_grid: usize = 0;
    var base_tip: usize = 0;
    for (points) |*q| {
        if (q.pos < min_persist or q.pos > cap) continue;
        if (q.pos % grid == 0) {
            max_grid = @max(max_grid, q.pos);
        } else if (q.pos <= base) {
            base_tip = @max(base_tip, q.pos);
        }
    }
    if (pos < max_grid or pos < base_tip) return false;

    if (max_off_grid == 0) return true;
    var higher_distinct: usize = 0;
    for (points, 0..) |*q, j| {
        if (q.pos <= pos or q.pos > cap or q.pos % grid == 0) continue;
        var seen_earlier = false;
        for (points[0..j]) |*prev| {
            if (prev.pos == q.pos) {
                seen_earlier = true;
                break;
            }
        }
        if (!seen_earlier) {
            higher_distinct += 1;
            if (higher_distinct >= max_off_grid) return false;
        }
    }
    return true;
}

/// Records `pending_turn` onto `seat_turn` when a seated request finishes publishing a non-empty record.
pub fn commitPendingTurn(seat_turn: *arch_seats.Turn, pending_turn: *arch_seats.Turn) void {
    if (pending_turn.asked > 0) {
        seat_turn.* = pending_turn.*;
        pending_turn.* = .{};
    }
}

/// Shared runtime bridge binding `Controller` to `HotPrefixCache`, `DiskTier`, `live_points`, `trunk`, and `mlx`.
/// Instantiated lazily by production arch prefix modules so this file keeps zero MLX imports in the host tier.
pub fn EngineBridge(comptime deps: struct {
    pc: type,
    kv_disk_cache: type,
    live_points: type,
    mlx: type,
    trunk: type,
}) type {
    const pc = deps.pc;
    const kv_disk_cache = deps.kv_disk_cache;
    const live_points = deps.live_points;
    const mlx = deps.mlx;
    const trunk = deps.trunk;

    return struct {
        pub const Cache = *pc.HotPrefixCache;
        pub const Disk = *kv_disk_cache.DiskTier;
        pub const KVCache = *trunk.KVCache;
        pub const Stream = mlx.mlx_stream;
        pub const MediaLimits = kv_disk_cache.MediaLimits;
        pub const RamMatch = pc.RamMatch;
        pub const LookupResult = pc.LookupResult;
        pub const RestoredRows = kv_disk_cache.RestoredRows;
        pub const Checkpoint = trunk.SSMCheckpoint;
        pub const Stage = live_points.Stage;
        pub const Entry = *pc.Entry;
        pub const PointJob = *kv_disk_cache.DiskTier.PointJob;
        pub const Timer = io_util.Stopwatch;
        pub const EngineCap = @TypeOf(mlx.engine.uncapped());

        /// Saves whether the MLX error latch was already set before an internal handled step so a local
        /// failure's latch is cleared instead of failing the next request.
        pub const Latch = struct {
            had: bool,

            pub fn begin() Latch {
                return .{ .had = mlx.errorPending() };
            }

            pub fn drop(self: Latch) void {
                mlx.dropLatchedErrorUnless(self.had);
            }
        };

        pub const min_persist_tokens: usize = kv_disk_cache.MIN_PERSIST_TOKENS;

        pub fn beginLatch() Latch {
            return Latch.begin();
        }

        pub fn dropLatch(latch: Latch) void {
            latch.drop();
        }

        pub fn cacheAllocator(hc: Cache) std.mem.Allocator {
            return hc.allocator;
        }

        pub fn cacheDisk(hc: Cache) ?Disk {
            return if (hc.disk) |*d| d else null;
        }

        pub fn cacheSsdFirst(hc: Cache) bool {
            return hc.ssd_first;
        }

        pub fn pointOnDisk(disk_id: ?u64, pos: usize, disk: Disk) bool {
            return live_points.onDisk(disk_id, pos, disk);
        }

        pub fn releaseOffGrid(disk: Disk, cps: []Checkpoint, tip: ?usize) bool {
            return live_points.releaseOffGrid(live_points.gridSpan(disk), cps, tip);
        }

        pub fn writePoints(
            hc: Cache,
            cache: anytype,
            prompt: []const u32,
            has_tools: bool,
            media: prefix_policy.MediaStamp,
            chain: []const prefix_policy.MediaSpan,
            restored: ?RestoredRows,
            cps: []Checkpoint,
            base: usize,
            s: Stream,
        ) WrittenResult {
            const w = live_points.write(hc, cache.entries, cache.config, prompt, has_tools, media, chain, restored, cps, base, s);
            return .{ .bytes = w.bytes, .id = w.id };
        }

        pub fn flushPoints(
            flush_ctx: anytype,
            hc: Cache,
            points: anytype,
            tokens: []const u32,
            has_tools: bool,
            vision_key: u64,
            media_start: ?u32,
            media_chain: []const prefix_policy.MediaSpan,
            restored: ?RestoredRows,
            base: usize,
            covered: usize,
            layers: u32,
            quant: kv_quant.KVQuantConfig,
            s: Stream,
            comptime tag: []const u8,
        ) FlushResult {
            const rec: live_points.Record = .{
                .tokens = tokens,
                .has_tools = has_tools,
                .vision_key = vision_key,
                .media_start = if (media_start) |v| @as(usize, v) else null,
                .media_chain = media_chain,
                .restored = restored,
                .base = base,
            };
            const f = live_points.flush(flush_ctx, hc, points, rec, covered, layers, quant, s, tag);
            return .{ .points = f.points, .top = f.top, .bytes = f.bytes, .id = f.id };
        }

        pub fn bestStoredMatchPos(
            hc: Cache,
            target_cache: KVCache,
            prompt_ids: []const u32,
            has_tools: bool,
            media_limits: MediaLimits,
            ram_match: ?RamMatch,
        ) usize {
            var stored: usize = if (ram_match) |rm| blk: {
                const cps = hc.entries.items[rm.idx].ssm_checkpoints orelse break :blk 0;
                break :blk (pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, rm.shared) orelse break :blk 0).pos;
            } else 0;
            if (hc.disk) |*d| if (d.bestHybridMatch(prompt_ids, has_tools, target_cache.config, @intCast(prompt_ids.len), media_limits)) |hm| {
                stored = @max(stored, hm.cp);
            };
            return stored;
        }

        pub fn truncateTargetCache(target_cache: KVCache, s: Stream) !void {
            try target_cache.truncate(0, s);
        }

        pub fn setTargetCursor(target_cache: KVCache, target_moe_seq_offset: *usize, hc: Cache, pos: usize) void {
            target_cache.step = pos;
            target_moe_seq_offset.* = pos;
            hc.last_restored_live = true;
        }

        pub fn liveLookupResult(pos: usize) LookupResult {
            return .{ .matched = pos, .full_match = false, .slot_owned = true };
        }

        pub fn pendingLookupResult() LookupResult {
            return .{ .matched = 0, .full_match = false, .pending = true };
        }

        pub fn diskLookupResult(entry_id: u64, cp: u32) LookupResult {
            return .{ .matched = cp, .full_match = false, .slot_owned = true, .disk_restore = .{ .id = entry_id, .rows = cp } };
        }

        pub fn selectEntryCheckpoint(e: Entry, restore_cap: usize, prompt_len: usize) ?*const Checkpoint {
            const cps = e.ssm_checkpoints orelse return null;
            const cp = pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, restore_cap) orelse return null;
            if (cp.isReleased() or cp.pos > prompt_len) return null;
            return cp;
        }

        pub fn requestEndPos(prompt: usize, max_tokens: u64, past_end: u64) usize {
            return @intCast(trunk.KVCache.requestEnd(prompt, max_tokens, prompt +| max_tokens, past_end));
        }

        pub fn diskMatch(
            d: Disk,
            target_cache: KVCache,
            ram_eff: usize,
            prompt_ids: []const u32,
            has_tools: bool,
            media_limits: MediaLimits,
        ) ?DiskHit {
            const hm = d.bestHybridMatch(prompt_ids, has_tools, target_cache.config, @intCast(prompt_ids.len), media_limits) orelse return null;
            if (@as(usize, hm.cp) < ram_eff + kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) return null;
            return .{ .idx = hm.idx, .cp = hm.cp };
        }

        pub fn diskEntryId(d: Disk, idx: usize) u64 {
            return d.entries.items[idx].id;
        }

        pub fn poisonEntryById(d: Disk, entry_id: u64, err: anyerror, refusals: u64) void {
            for (d.entries.items, 0..) |*e, idx| if (e.id == entry_id) {
                pc.HotPrefixCache.poisonUnreadable(d, idx, err, refusals);
                break;
            };
        }

        pub fn beginTimer(d: Disk) Timer {
            return io_util.Stopwatch.init(d.io);
        }

        pub fn readTimer(sw: Timer) u64 {
            return sw.read();
        }

        pub fn uncapEngine() EngineCap {
            return mlx.engine.uncapped();
        }

        pub fn restoreEngineCap(cap: EngineCap) void {
            mlx.engine.capped(cap);
        }

        pub fn memoryRefusals() u64 {
            return mlx.memoryRefusals();
        }

        pub fn setPendingRestore(
            hc: Cache,
            ctx: *anyopaque,
            step_fn: *const fn (*anyopaque, u64) anyerror!bool,
            finish_fn: *const fn (*anyopaque, ?anyerror) ?LookupResult,
        ) void {
            hc.pending_restore = .{ .ctx = ctx, .step = step_fn, .finish = finish_fn };
        }
    };
}

/// Comptime-parameterized restore-point and seat prefix controller over bridge `B` and arch adapter `A`.
pub fn Controller(comptime B: type, comptime A: type) type {
    return struct {
        fn liveTokens(live: *const A.Record) []const u32 {
            return if (comptime @hasField(@FieldType(A.Record, "tokens"), "items")) live.tokens.items else live.tokens;
        }

        fn liveMediaChain(live: *const A.Record) []const prefix_policy.MediaSpan {
            return if (comptime @hasField(@FieldType(A.Record, "media_chain"), "items")) live.media_chain.items else live.media_chain;
        }

        fn liveQuant(live: *const A.Record) kv_quant.KVQuantConfig {
            return if (comptime @hasField(A.Record, "quant")) live.quant else live.kv;
        }

        fn liveReady(live: *const A.Record) bool {
            return if (comptime @hasField(A.Record, "ready")) live.ready else live.epoch != null;
        }

        fn servesSeats(m: A.ConstModel) bool {
            const M = @typeInfo(A.ConstModel).pointer.child;
            if (comptime @hasField(M, "serves_rows")) return m.serves_rows;
            if (comptime @hasField(M, "serves_requests")) return m.serves_requests;
            return m.serves_seats;
        }

        fn boundSeat(m: A.ConstModel) ?usize {
            if (comptime @hasDecl(A, "boundSeat")) return A.boundSeat(m);
            const r = m.bound orelse return null;
            return if (r.seat) |s| @as(usize, s) else null;
        }

        fn seatState(m: A.ConstModel, i: usize) SeatMeta {
            if (comptime @hasDecl(A, "seatState")) return A.seatState(m, i);
            const st = &m.seats[i];
            const Req = @TypeOf(st.req);
            const opt_state = comptime @hasField(Req, "state") and @typeInfo(@FieldType(Req, "state")) == .optional;
            const parked = if (opt_state) st.req.state != null else st.req.pos > 0;
            return .{ .held = st.holder != null, .parked = parked, .used = st.used, .turn = st.turn };
        }

        fn requestCanSeat(r: A.Request) bool {
            const Req = @typeInfo(A.Request).pointer.child;
            const opt_state = comptime @hasField(Req, "state") and @typeInfo(@FieldType(Req, "state")) == .optional;
            const empty = if (opt_state) r.state == null else r.pos == 0;
            return r.seat == null and empty;
        }

        fn modelLayers(m: A.Model) u32 {
            if (comptime @hasDecl(A, "modelLayers")) return A.modelLayers(m);
            const M = @typeInfo(A.Model).pointer.child;
            if (comptime @hasField(M, "cfg")) return m.cfg.layers;
            if (comptime @hasField(M, "config")) return m.config.layers;
            @compileError("prefix_controller Adapter must define modelLayers");
        }

        fn unseatedRowsBase(m: A.Model) usize {
            if (comptime @hasDecl(A, "unseatedRowsBase")) return A.unseatedRowsBase(m);
            return if (m.bound) |r| r.rows_base else 0;
        }

        fn usesDirectDiskRestore(m: A.Model) bool {
            if (comptime @hasDecl(A, "usesDirectDiskRestore")) return A.usesDirectDiskRestore(m);
            return true;
        }

        /// Projects record `i` into an arch-seam `LiveRecord`-shaped struct, or null past the last slot.
        pub fn liveRecord(comptime Out: type, cs: *const Lives(A.Record), i: usize) ?Out {
            if (i >= cs.recs.len) return null;
            const r = &cs.recs[i];
            return .{
                .tokens = liveTokens(r),
                .has_tools = r.has_tools,
                .quant = liveQuant(r),
                .vision_key = r.vision_key,
                .media_start = if (r.media_start) |m| @as(usize, m) else null,
                .ready = liveReady(r),
            };
        }

        /// Slot 0's live record (the sole record on a one-row load, seat 0's on a seated load).
        pub fn liveOf(hc: B.Cache) *A.Record {
            return A.livesOf(hc).first();
        }

        /// Live record for the state `m` currently runs: slot 0 on a one-row load, else the bound request's seat.
        /// Null for an unseated or unbound request on a seated load.
        pub fn liveFor(hc: B.Cache, m: A.ConstModel) ?*A.Record {
            return A.livesOf(hc).forSeat(servesSeats(m), boundSeat(m));
        }

        /// Builds seat selection views for `prompt` (at KV width `kv`, null meaning each seat's own).
        pub fn seatViews(
            hc: B.Cache,
            m: A.ConstModel,
            kv: ?kv_quant.KVQuantConfig,
            prompt: []const u32,
            has_tools: bool,
            media_limits: B.MediaLimits,
            views: *[arch_seats.max]arch_seats.View,
        ) []const arch_seats.View {
            const n = m.seats.len;
            const lives = A.livesOf(hc);
            for (0..n) |i| {
                const meta = seatState(m, i);
                const live = &lives.recs[i];
                views[i] = .{ .held = meta.held, .parked = meta.parked, .used = meta.used };
                if (meta.held) continue;
                if (comptime @hasDecl(A, "cleanSeat")) A.cleanSeat(hc, m, i);
                if (!meta.parked) continue;
                const cap = media_limits.ceilingFor(live.vision_key, live.media_start);
                const pos = A.seatMatch(live, m, i, kv, prompt, has_tools, cap) orelse continue;
                if (pos >= meta.turn.ownFrom(pointBelow(live.points.items, live.base, meta.turn.asked))) {
                    views[i].reach = pos;
                }
            }
            return views[0..n];
        }

        /// Assigns `r` the seat `prompt` continues furthest, else an empty seat, else the LRU parked seat
        /// (flushing its live record to SSD first). Logs and leaves `r` unseated when every seat is held.
        pub fn seatRequest(
            hc: B.Cache,
            m: A.Model,
            r: A.Request,
            kv: ?kv_quant.KVQuantConfig,
            prompt: []const u32,
            has_tools: bool,
            media_limits: B.MediaLimits,
            request_id: u64,
        ) void {
            const n = m.seats.len;
            if (!servesSeats(m) or n == 0 or !requestCanSeat(r)) return;
            var views: [arch_seats.max]arch_seats.View = undefined;
            const all = seatViews(hc, m, kv, prompt, has_tools, media_limits, &views);
            const i = arch_seats.take(all) orelse
                return log.info(A.log_tag ++ " every live seat is held ({d}): this request keeps no live record, and its next turn restores from the SSD tier req={d}\n", .{ n, request_id });
            if (all[i].parked and all[i].reach == 0) {
                const lent = A.lendSeat(m, i);
                defer lent.end();
                flushLive(hc, m, "another conversation takes the seat");
            }
            A.takeSeat(m, r, i);
            r.pending_turn = .{ .asked = prompt.len, .landed = all[i].reach };
        }

        /// Releases parked seat memory until `want` bytes are freed or no parked seat remains: trims excess reserves
        /// first when `A.trimSeat` exists and `want != maxInt(u64)`, then drops whole seats LRU-first (sparing the
        /// conversation `prompt` continues until last), flushing each live record to SSD before dropping.
        pub fn releaseSeats(
            hc: B.Cache,
            m: A.Model,
            want: u64,
            prompt: []const u32,
            has_tools: bool,
            media_limits: B.MediaLimits,
            kv: ?kv_quant.KVQuantConfig,
        ) u64 {
            const n = m.seats.len;
            var views: [arch_seats.max]arch_seats.View = undefined;
            const spare = arch_seats.take(seatViews(hc, m, kv, prompt, has_tools, media_limits, &views));
            const own: ?usize = if (spare) |i| (if (views[i].reach > 0) i else null) else null;
            var got: u64 = 0;
            // An ask for everything (unload, a flush of all) releases whole seats: a cut first would copy rows to free them.
            if (comptime @hasDecl(A, "trimSeat") and @TypeOf(A.trimSeat) != void) {
                if (want != std.math.maxInt(u64)) for (0..n) |i| {
                    if (got >= want) break;
                    const meta = seatState(m, i);
                    if (!meta.held and meta.parked) got += A.trimSeat(m, i);
                };
            }
            while (got < want) {
                for (0..n) |i| {
                    const meta = seatState(m, i);
                    views[i] = .{ .held = meta.held, .parked = meta.parked, .used = meta.used };
                }
                const i = arch_seats.release(views[0..n], own) orelse break;
                got += A.seatBytes(hc, m, i);
                {
                    const lent = A.lendSeat(m, i);
                    defer lent.end();
                    releaseLive(hc, m, "admission");
                }
                A.dropSeat(m, i);
            }
            return got;
        }

        /// Flushes every parked seat's live record to SSD (unload, idle, shutdown).
        pub fn flushSeats(hc: B.Cache, m: A.Model, why: []const u8) void {
            const n = m.seats.len;
            for (0..n) |i| {
                const meta = seatState(m, i);
                if (!meta.held and meta.parked) {
                    const lent = A.lendSeat(m, i);
                    defer lent.end();
                    flushLive(hc, m, why);
                }
            }
        }

        /// Flushes the one-row record or every parked seat's record depending on whether the load is seated.
        pub fn flushAll(hc: B.Cache, m: A.Model, why: []const u8) void {
            if (!servesSeats(m)) return flushLive(hc, m, why);
            flushSeats(hc, m, why);
        }

        /// Sum of parked bytes held across all seats.
        pub fn seatsBytes(hc: B.Cache, m: A.ConstModel) u64 {
            var bytes: u64 = 0;
            for (0..m.seats.len) |i| bytes += A.seatBytes(hc, m, i);
            return bytes;
        }

        /// Flushes the current live record's unflushed points to SSD while its rows still stand.
        pub fn flushLive(hc: B.Cache, m: A.Model, why: []const u8) void {
            const live = liveFor(hc, m) orelse return;
            const disk = B.cacheDisk(hc) orelse return;
            if (A.require_ssd_first and !B.cacheSsdFirst(hc)) return;
            const state_pos = A.flushStatePos(live, m) orelse return;
            // A pixel key with no boundary proves nothing about where its rows begin.
            if (live.vision_key != 0 and live.media_start == null) return;
            const latch = B.beginLatch();
            defer B.dropLatch(latch);
            const sw = B.beginTimer(disk);
            const covered = @min(liveTokens(live).len, state_pos);
            const f = B.flushPoints(
                A.makeFlushCtx(disk, m),
                hc,
                live.points.items,
                liveTokens(live),
                live.has_tools,
                live.vision_key,
                live.media_start,
                liveMediaChain(live),
                live.restored_disk,
                live.base,
                covered,
                modelLayers(m),
                A.flushQuant(live, m),
                A.stateStream(m),
                A.log_tag,
            );
            if (comptime @hasDecl(A, "afterFlush")) A.afterFlush(disk, m, f);
            if (f.points == 0) return;
            A.logFlush(why, .{
                .points = f.points,
                .top = f.top,
                .bytes = f.bytes,
                .id = f.id,
                .elapsed_ns = B.readTimer(sw),
            });
        }

        /// Flushes the live record to SSD, then clears it.
        pub fn releaseLive(hc: B.Cache, m: A.Model, why: []const u8) void {
            const live = liveFor(hc, m) orelse return;
            flushLive(hc, m, why);
            A.clearLive(live, hc, m);
        }

        /// Prefix-seam `handover` hook: flushes and clears the live record before state replacement.
        pub fn handover(hc: B.Cache, m: A.Model) void {
            releaseLive(hc, m, "handover");
        }

        fn anyPendingCheckpoint(cps: []B.Checkpoint) bool {
            for (cps) |*cp| if (!cp.isReleased()) return true;
            return false;
        }

        /// Stages grid-aligned (and unseated tip) checkpoints to the SSD tier, updating on-disk point markers
        /// and releasing checkpoints so the next forward never copies shared row buffers.
        pub fn writeThroughChain(
            hc: B.Cache,
            m: A.Model,
            cache: A.WriteThroughCache,
            prompt: []const u32,
            has_tools: bool,
            media: prefix_policy.MediaStamp,
            chain: []const prefix_policy.MediaSpan,
            restored: ?B.RestoredRows,
            cps: []B.Checkpoint,
            stage: B.Stage,
            s: B.Stream,
        ) void {
            if (comptime A.always_release_on_write_through) {
                const live = liveFor(hc, m);
                defer for (cps) |*cp| cp.release();
                defer if (live == null) A.dropUnseatedLive(m);
                const disk = B.cacheDisk(hc) orelse return;
                const latch = B.beginLatch();
                defer B.dropLatch(latch);
                writeThroughDisk(hc, disk, live, m, cache, prompt, has_tools, media, chain, restored, cps, stage, s);
                return;
            }
            const disk = B.cacheDisk(hc) orelse return;
            const latch = B.beginLatch();
            defer B.dropLatch(latch);
            if (!anyPendingCheckpoint(cps)) return;
            const live = liveFor(hc, m);
            if (prompt.len < B.min_persist_tokens) {
                if (live) |l| if (comptime @hasDecl(A, "keepLiveCheckpoints")) A.keepLiveCheckpoints(hc, l, m, cps);
                return;
            }
            defer for (cps) |*cp| cp.release();
            if (comptime @hasDecl(A, "prepareWriteThrough")) {
                A.prepareWriteThrough(disk, cache, s) catch return;
            }
            if (live) |l| if (comptime @hasDecl(A, "keepLiveCheckpoints")) A.keepLiveCheckpoints(hc, l, m, cps);
            writeThroughDisk(hc, disk, live, m, cache, prompt, has_tools, media, chain, restored, cps, stage, s);
        }

        fn writeThroughDisk(
            hc: B.Cache,
            disk: B.Disk,
            live: ?*A.Record,
            m: A.Model,
            cache: A.WriteThroughCache,
            prompt: []const u32,
            has_tools: bool,
            media: prefix_policy.MediaStamp,
            chain: []const prefix_policy.MediaSpan,
            restored: ?B.RestoredRows,
            cps: []B.Checkpoint,
            stage: B.Stage,
            s: B.Stream,
        ) void {
            if (!B.releaseOffGrid(disk, cps, stage.tip(live != null, prompt.len))) return;
            const base = if (live) |l| l.base else unseatedRowsBase(m);
            const sw = B.beginTimer(disk);
            const w = B.writePoints(hc, cache, prompt, has_tools, media, chain, restored, cps, base, s);
            if (w.id) |id| if (live) |l| A.markWrittenOnDisk(l, m, disk, id);
            A.logWriteThrough(prompt.len, stage, .{
                .bytes = w.bytes,
                .id = w.id,
                .elapsed_ns = B.readTimer(sw),
            });
        }

        /// Rolls the live state back (or continues it in place) when it serves `prompt_ids` at least as far as
        /// any stored RAM/SSD point. Otherwise flushes and clears the live record ("handover") and returns null.
        pub fn rollbackLive(
            hc: B.Cache,
            m: A.Model,
            target_cache: B.KVCache,
            target_moe_seq_offset: *usize,
            s: B.Stream,
            prompt_ids: []const u32,
            has_tools: bool,
            media_limits: B.MediaLimits,
            ram_match: ?B.RamMatch,
        ) ?B.LookupResult {
            const live = liveFor(hc, m) orelse return null;
            if (rollbackLiveInPlace(hc, live, m, target_cache, target_moe_seq_offset, s, prompt_ids, has_tools, media_limits, ram_match)) |res| return res;
            releaseLive(hc, m, "handover");
            return null;
        }

        fn rollbackLiveInPlace(
            hc: B.Cache,
            live: *A.Record,
            m: A.Model,
            target_cache: B.KVCache,
            target_moe_seq_offset: *usize,
            s: B.Stream,
            prompt_ids: []const u32,
            has_tools: bool,
            media_limits: B.MediaLimits,
            ram_match: ?B.RamMatch,
        ) ?B.LookupResult {
            const cap = media_limits.ceilingFor(live.vision_key, live.media_start);
            const match = A.matchLive(live, m, target_cache, prompt_ids, has_tools, cap) orelse return null;
            const pos = match.pos;
            const variant_live = if (comptime @hasDecl(A, "liveVariant")) A.liveVariant(m) else false;
            const stored = if (variant_live)
                0
            else
                B.bestStoredMatchPos(hc, target_cache, prompt_ids, has_tools, media_limits, ram_match);
            if (stored > pos) return null;
            if (comptime @hasDecl(A, "beforeRollbackFlush")) {
                A.beforeRollbackFlush(live, m, prompt_ids);
            }
            // Rolling back strictly below an unflushed tip would discard it permanently: flush while its rows stand.
            if (B.cacheDisk(hc)) |disk| {
                if (!A.require_ssd_first or B.cacheSsdFirst(hc)) {
                    const covered = @min(liveTokens(live).len, A.rollbackCoveredPos(m));
                    if (hasUnflushedAbove(live.points.items, pos, covered, B.min_persist_tokens, disk, B.pointOnDisk)) {
                        flushLive(hc, m, "rollback");
                    }
                }
            }
            const latch = B.beginLatch();
            A.applyRollback(hc, live, m, match, prompt_ids) catch {
                B.dropLatch(latch);
                return null;
            };
            B.truncateTargetCache(target_cache, s) catch B.dropLatch(latch);
            B.setTargetCursor(target_cache, target_moe_seq_offset, hc, pos);
            return B.liveLookupResult(pos);
        }

        /// Installs the deepest valid checkpoint of RAM entry `e` at or below `restore_cap`; 0 when none serves.
        pub fn restoreEntry(hc: B.Cache, m: A.Model, e: B.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
            const cp = B.selectEntryCheckpoint(e, restore_cap, prompt_ids.len) orelse return 0;
            try A.restoreFromCheckpoint(m, cp, prompt_ids);
            const latch = B.beginLatch();
            A.onEntryRestored(hc, m, cp, latch);
            return cp.pos;
        }

        /// Reserves `m`'s state for a request of `prompt` tokens and `max_tokens` (plus `past_end` spec rows)
        /// before lookup, or clamps `reach` when a parked state already stands deeper.
        pub fn reserveRequest(m: A.Model, prompt: usize, max_tokens: u64, past_end: u64) !void {
            try A.reserveToEnd(m, B.requestEndPos(prompt, max_tokens, past_end));
        }

        /// Reads SSD entry `idx`'s point at `pos` whole into `m`'s state.
        pub fn restoreDiskInto(d: B.Disk, m: A.Model, target_cache: B.KVCache, idx: usize, pos: u32, ids: []const u32) !void {
            var into: A.DiskInto = .{ .m = m };
            const job = try A.planDiskInto(d, m, target_cache, idx, pos, &into);
            defer job.deinit();
            while (try job.step(std.math.maxInt(u64))) {}
            try A.installDisk(d, m, target_cache, job, &into, ids);
        }

        fn diskRestoreFailed(d: B.Disk, m: A.Model, target_cache: B.KVCache, entry_id: u64, err: anyerror, refusals: u64, latch: B.Latch) void {
            if (err != error.Cancelled) {
                A.logDiskRestoreFailed(err);
                B.poisonEntryById(d, entry_id, err, refusals);
            }
            B.truncateTargetCache(target_cache, A.stateStream(m)) catch {};
            A.resetModel(m);
            B.dropLatch(latch);
        }

        const DiskJob = struct {
            hc: B.Cache,
            d: B.Disk,
            m: A.Model,
            target_cache: B.KVCache,
            ids: []const u32,
            entry_id: u64,
            ns: u64 = 0,
            into: A.DiskInto,
            point: B.PointJob,

            fn step(ctx: *anyopaque, max_bytes: u64) anyerror!bool {
                const job: *DiskJob = @ptrCast(@alignCast(ctx));
                const sw = B.beginTimer(job.d);
                defer job.ns += B.readTimer(sw);
                return job.point.step(max_bytes);
            }

            fn finish(ctx: *anyopaque, failed: ?anyerror) ?B.LookupResult {
                const job: *DiskJob = @ptrCast(@alignCast(ctx));
                defer B.cacheAllocator(job.hc).destroy(job);
                defer job.point.deinit();
                const sw = B.beginTimer(job.d);
                const cap = B.uncapEngine();
                defer B.restoreEngineCap(cap);
                const latch = B.beginLatch();
                // Counted from here: a read's error is no memory refusal, whatever other requests were refused meanwhile.
                const refusals = B.memoryRefusals();
                const err = failed orelse blk: {
                    A.installDisk(job.d, job.m, job.target_cache, job.point, &job.into, job.ids) catch |e| break :blk e;
                    return A.onDiskRestored(job.hc, job.m, job.entry_id, job.point.pos, job.ids.len, job.ns + B.readTimer(sw), latch);
                };
                diskRestoreFailed(job.d, job.m, job.target_cache, job.entry_id, err, refusals, latch);
                return null;
            }
        };

        /// Plans a stepped direct-into-state SSD restore on `hc`, or falls back to `restoreDisk` when the
        /// model does not run on the direct-restore engine.
        pub fn planDiskRestore(
            hc: B.Cache,
            d: B.Disk,
            m: A.Model,
            target_cache: B.KVCache,
            ram_eff: usize,
            prompt_ids: []const u32,
            has_tools: bool,
            media_limits: B.MediaLimits,
        ) ?B.LookupResult {
            if (!usesDirectDiskRestore(m)) {
                return restoreDisk(hc, d, m, target_cache, ram_eff, prompt_ids, has_tools, media_limits);
            }
            const hm = B.diskMatch(d, target_cache, ram_eff, prompt_ids, has_tools, media_limits) orelse return null;
            const sw = B.beginTimer(d);
            const cap = B.uncapEngine();
            defer B.restoreEngineCap(cap);
            const latch = B.beginLatch();
            const refusals = B.memoryRefusals();
            const entry_id = B.diskEntryId(d, hm.idx);
            const alloc = B.cacheAllocator(hc);
            const job = alloc.create(DiskJob) catch |err| {
                diskRestoreFailed(d, m, target_cache, entry_id, err, refusals, latch);
                return null;
            };
            job.* = .{ .hc = hc, .d = d, .m = m, .target_cache = target_cache, .ids = prompt_ids, .entry_id = entry_id, .into = .{ .m = m }, .point = undefined };
            job.point = A.planDiskInto(d, m, target_cache, hm.idx, hm.cp, &job.into) catch |err| {
                alloc.destroy(job);
                diskRestoreFailed(d, m, target_cache, entry_id, err, refusals, latch);
                return null;
            };
            job.ns = B.readTimer(sw);
            B.setPendingRestore(hc, job, DiskJob.step, DiskJob.finish);
            return B.pendingLookupResult();
        }

        /// Restores the best SSD point beating `ram_eff` whole into `m`'s state (direct or arch fallback).
        pub fn restoreDisk(
            hc: B.Cache,
            d: B.Disk,
            m: A.Model,
            target_cache: B.KVCache,
            ram_eff: usize,
            prompt_ids: []const u32,
            has_tools: bool,
            media_limits: B.MediaLimits,
        ) ?B.LookupResult {
            const hm = B.diskMatch(d, target_cache, ram_eff, prompt_ids, has_tools, media_limits) orelse return null;
            const sw = B.beginTimer(d);
            const cap = B.uncapEngine();
            defer B.restoreEngineCap(cap);
            const latch = B.beginLatch();
            const refusals = B.memoryRefusals();
            const entry_id = B.diskEntryId(d, hm.idx);
            if (usesDirectDiskRestore(m)) {
                restoreDiskInto(d, m, target_cache, hm.idx, hm.cp, prompt_ids) catch |err| {
                    diskRestoreFailed(d, m, target_cache, entry_id, err, refusals, latch);
                    return null;
                };
                return A.onDiskRestored(hc, m, entry_id, hm.cp, prompt_ids.len, B.readTimer(sw), latch);
            }
            if (comptime @hasDecl(A, "restoreDiskFallback")) {
                return A.restoreDiskFallback(hc, d, m, target_cache, hm.idx, hm.cp, entry_id, prompt_ids, refusals, latch, sw);
            }
            unreachable;
        }
    };
}

// ── Host-tier unit tests ──

const testing = std.testing;

const TestPoint = struct {
    pos: usize,
    disk_id: ?u64 = null,
    tag: u32 = 0,
};

const TestMediaLimits = struct {
    cap: usize = std.math.maxInt(usize),
    vision_key_override: ?u64 = null,
    override_cap: usize = 0,

    pub fn ceilingFor(self: TestMediaLimits, vision_key: u64, media_start: ?u32) usize {
        _ = media_start;
        if (self.vision_key_override) |k| if (vision_key == k) return self.override_cap;
        return self.cap;
    }
};

const TestStage = enum {
    chunk,
    prompt_end,
    decode,

    pub fn tip(self: TestStage, seated: bool, top: usize) ?usize {
        return if (seated or self == .chunk) null else top;
    }
};

const TestCheckpoint = struct {
    pos: usize,
    released: bool = false,

    pub fn isReleased(self: *const TestCheckpoint) bool {
        return self.released;
    }

    pub fn release(self: *TestCheckpoint) void {
        self.released = true;
    }
};

const TestRestoredRows = struct { id: u64, rows: u32 };

const TestLookupResult = struct {
    matched: usize = 0,
    full_match: bool = false,
    slot_owned: bool = false,
    disk_restore: ?TestRestoredRows = null,
    pending: bool = false,
};

const TestPendingRestore = struct {
    ctx: *anyopaque,
    step: *const fn (*anyopaque, u64) anyerror!bool,
    finish: *const fn (*anyopaque, ?anyerror) ?TestLookupResult,
};

const TestRamMatch = struct {
    pos: usize,
};

const TestEntry = struct {
    cps: []const TestCheckpoint = &.{},
};

const TestKVCache = struct {
    step: usize = 0,
    config: kv_quant.KVQuantConfig = .dense,
    truncate_calls: usize = 0,
    fail_truncate: bool = false,
};

const TestPointJob = struct {
    pos: u32,
    steps_left: usize = 2,
    fail_step: ?anyerror = null,
    deinited: *usize,

    pub fn step(self: *TestPointJob, _: u64) anyerror!bool {
        if (self.fail_step) |e| return e;
        if (self.steps_left == 0) return false;
        self.steps_left -= 1;
        return self.steps_left > 0;
    }

    pub fn deinit(self: *TestPointJob) void {
        self.deinited.* += 1;
    }
};

const TestDisk = struct {
    grid_span: usize = 8192,
    next_id: u64 = 10,
    held_points: std.ArrayList(struct { id: u64, pos: usize }) = .empty,
    best_match: ?DiskHit = null,
    entry_ids: [8]u64 = .{ 100, 101, 102, 103, 104, 105, 106, 107 },
    writes: usize = 0,
    last_write_base: usize = 0,
    last_write_positions: [16]usize = @splat(0),
    last_write_count: usize = 0,
    flushes: usize = 0,
    last_flush_why: []const u8 = "",
    last_flush_covered: usize = 0,
    last_flush_count: usize = 0,
    poisoned_ids: std.ArrayList(u64) = .empty,
    fail_plan: ?anyerror = null,
    fail_install: ?anyerror = null,
    point_job_steps: usize = 2,
    point_job_fail: ?anyerror = null,
    point_jobs_deinited: usize = 0,
    point_job_storage: TestPointJob = undefined,

    fn deinit(self: *TestDisk, allocator: std.mem.Allocator) void {
        self.held_points.deinit(allocator);
        self.poisoned_ids.deinit(allocator);
    }

    fn holds(self: *const TestDisk, id: u64, pos: usize) bool {
        for (self.held_points.items) |h| if (h.id == id and h.pos == pos) return true;
        return false;
    }
};

const TestLive = struct {
    points: std.ArrayList(TestPoint) = .empty,
    tokens: std.ArrayList(u32) = .empty,
    has_tools: bool = false,
    quant: kv_quant.KVQuantConfig = .dense,
    vision_key: u64 = 0,
    media_start: ?u32 = null,
    media_chain: std.ArrayList(prefix_policy.MediaSpan) = .empty,
    restored_disk: ?TestRestoredRows = null,
    epoch: ?u64 = null,
    version: ?u64 = null,
    base: usize = 0,
    ready: bool = false,
    open: bool = false,

    pub fn deinit(self: *TestLive, allocator: std.mem.Allocator) void {
        self.points.deinit(allocator);
        self.tokens.deinit(allocator);
        self.media_chain.deinit(allocator);
    }

    pub fn clear(self: *TestLive) void {
        self.points.clearRetainingCapacity();
        self.tokens.clearRetainingCapacity();
        self.media_chain.clearRetainingCapacity();
        self.vision_key = 0;
        self.media_start = null;
        self.restored_disk = null;
        self.epoch = null;
        self.version = null;
        self.base = 0;
        self.ready = false;
        self.open = false;
    }
};

const TestRequest = struct {
    seat: ?usize = null,
    pos: usize = 0,
    reach: usize = 0,
    epoch: u64 = 1,
    version: u64 = 1,
    kv: kv_quant.KVQuantConfig = .dense,
    rows_base: usize = 0,
    pending_turn: arch_seats.Turn = .{},
    unseated_live_dropped: usize = 0,
};

const TestSeat = struct {
    held: bool = false,
    used: u64 = 0,
    turn: arch_seats.Turn = .{},
    bytes: u64 = 0,
    trim_bytes: u64 = 0,
    req: TestRequest = .{},
};

const TestModel = struct {
    serves_seats: bool = true,
    direct_disk: bool = true,
    live_variant: bool = false,
    seats: []TestSeat = &.{},
    own: TestRequest = .{},
    bound: ?*TestRequest = null,
    bound_seat: ?usize = null,
    fail_rollback: bool = false,
    fail_entry_restore: bool = false,
    rollback_calls: usize = 0,
    last_rollback_pos: usize = 0,
    reset_calls: usize = 0,
    drop_seat_order: [arch_seats.max]usize = @splat(99),
    drop_seat_count: usize = 0,
    trim_seat_calls: usize = 0,
    fallback_restore_calls: usize = 0,
    reserved_end: usize = 0,

    fn activeReq(self: *TestModel) *TestRequest {
        if (!self.serves_seats) return &self.own;
        return self.bound orelse &self.own;
    }

    fn activeReqConst(self: *const TestModel) *const TestRequest {
        if (!self.serves_seats) return &self.own;
        return self.bound orelse &self.own;
    }
};

const TestCache = struct {
    allocator: std.mem.Allocator,
    lives: Lives(TestLive) = .{},
    disk: ?*TestDisk = null,
    ssd_first: bool = true,
    last_restored_live: bool = false,
    last_restored_disk_id: u64 = 0,
    pending_restore: ?TestPendingRestore = null,
    latch_drops: usize = 0,
    clean_seat_calls: usize = 0,
    uncap_depth: i32 = 0,
    refusals: u64 = 0,

    fn deinit(self: *TestCache) void {
        self.lives.deinit(self.allocator);
    }
};

const TestBridge = struct {
    pub const Cache = *TestCache;
    pub const Disk = *TestDisk;
    pub const KVCache = *TestKVCache;
    pub const Stream = void;
    pub const MediaLimits = TestMediaLimits;
    pub const RamMatch = TestRamMatch;
    pub const LookupResult = TestLookupResult;
    pub const RestoredRows = TestRestoredRows;
    pub const Checkpoint = TestCheckpoint;
    pub const Stage = TestStage;
    pub const Entry = *const TestEntry;
    pub const PointJob = *TestPointJob;
    pub const Timer = u64;
    pub const EngineCap = i32;
    pub const Latch = *TestCache;

    pub const min_persist_tokens: usize = 64;

    var active_cache: ?*TestCache = null;

    pub fn beginLatch() Latch {
        return active_cache.?;
    }

    pub fn dropLatch(latch: Latch) void {
        latch.latch_drops += 1;
    }

    pub fn cacheAllocator(hc: Cache) std.mem.Allocator {
        return hc.allocator;
    }

    pub fn cacheDisk(hc: Cache) ?Disk {
        return hc.disk;
    }

    pub fn cacheSsdFirst(hc: Cache) bool {
        return hc.ssd_first;
    }

    pub fn pointOnDisk(disk_id: ?u64, pos: usize, disk: Disk) bool {
        const id = disk_id orelse return false;
        return disk.holds(id, pos);
    }

    pub fn releaseOffGrid(disk: Disk, cps: []Checkpoint, tip: ?usize) bool {
        var pending = false;
        for (cps) |*cp| {
            if (!cp.isReleased() and disk.grid_span != 0 and cp.pos % disk.grid_span != 0 and cp.pos != tip) cp.release();
            pending = pending or !cp.isReleased();
        }
        return pending;
    }

    pub fn writePoints(
        hc: Cache,
        _: *TestKVCache,
        _: []const u32,
        _: bool,
        _: prefix_policy.MediaStamp,
        _: []const prefix_policy.MediaSpan,
        _: ?RestoredRows,
        cps: []Checkpoint,
        base: usize,
        _: Stream,
    ) WrittenResult {
        const d = hc.disk.?;
        const id = d.next_id;
        d.next_id += 1;
        d.writes += 1;
        d.last_write_base = base;
        d.last_write_count = 0;
        for (cps) |cp| if (!cp.isReleased()) {
            d.held_points.append(hc.allocator, .{ .id = id, .pos = cp.pos }) catch unreachable;
            if (d.last_write_count < d.last_write_positions.len) {
                d.last_write_positions[d.last_write_count] = cp.pos;
                d.last_write_count += 1;
            }
        };
        return .{ .bytes = d.last_write_count * 1024, .id = id };
    }

    pub fn flushPoints(
        _: void,
        hc: Cache,
        points: []TestPoint,
        tokens: []const u32,
        _: bool,
        _: u64,
        _: ?u32,
        _: []const prefix_policy.MediaSpan,
        _: ?RestoredRows,
        _: usize,
        covered: usize,
        _: u32,
        _: kv_quant.KVQuantConfig,
        _: Stream,
        comptime _: []const u8,
    ) FlushResult {
        const d = hc.disk.?;
        const cap = @min(covered, tokens.len);
        const id = d.next_id;
        var count: usize = 0;
        var top: usize = 0;
        for (points) |*p| {
            if (pointOnDisk(p.disk_id, p.pos, d) or p.pos < min_persist_tokens or p.pos > cap) continue;
            d.held_points.append(hc.allocator, .{ .id = id, .pos = p.pos }) catch unreachable;
            p.disk_id = id;
            count += 1;
            if (p.pos > top) top = p.pos;
        }
        if (count == 0) return .{};
        d.next_id += 1;
        d.flushes += 1;
        d.last_flush_covered = cap;
        d.last_flush_count = count;
        return .{ .points = count, .top = top, .bytes = count * 512, .id = id };
    }

    pub fn bestStoredMatchPos(
        hc: Cache,
        _: KVCache,
        _: []const u32,
        _: bool,
        _: MediaLimits,
        ram_match: ?RamMatch,
    ) usize {
        var stored: usize = if (ram_match) |rm| rm.pos else 0;
        if (hc.disk) |d| if (d.best_match) |hm| {
            stored = @max(stored, hm.cp);
        };
        return stored;
    }

    pub fn truncateTargetCache(target_cache: KVCache, _: Stream) !void {
        target_cache.truncate_calls += 1;
        if (target_cache.fail_truncate) return error.TruncateFailed;
        target_cache.step = 0;
    }

    pub fn setTargetCursor(target_cache: KVCache, target_moe_seq_offset: *usize, hc: Cache, pos: usize) void {
        target_cache.step = pos;
        target_moe_seq_offset.* = pos;
        hc.last_restored_live = true;
    }

    pub fn liveLookupResult(pos: usize) LookupResult {
        return .{ .matched = pos, .full_match = false, .slot_owned = true };
    }

    pub fn pendingLookupResult() LookupResult {
        return .{ .matched = 0, .full_match = false, .pending = true };
    }

    pub fn diskLookupResult(entry_id: u64, cp: u32) LookupResult {
        return .{ .matched = cp, .full_match = false, .slot_owned = true, .disk_restore = .{ .id = entry_id, .rows = cp } };
    }

    pub fn selectEntryCheckpoint(e: Entry, restore_cap: usize, prompt_len: usize) ?*const Checkpoint {
        var best: ?*const Checkpoint = null;
        for (e.cps) |*cp| {
            if (cp.pos <= restore_cap and (best == null or cp.pos >= best.?.pos)) best = cp;
        }
        const chosen = best orelse return null;
        if (chosen.isReleased() or chosen.pos > prompt_len) return null;
        return chosen;
    }

    pub fn requestEndPos(prompt: usize, max_tokens: u64, past_end: u64) usize {
        return prompt +| @as(usize, @intCast(max_tokens)) +| @as(usize, @intCast(past_end));
    }

    pub fn diskMatch(d: Disk, _: KVCache, ram_eff: usize, _: []const u32, _: bool, _: MediaLimits) ?DiskHit {
        const hm = d.best_match orelse return null;
        if (@as(usize, hm.cp) < ram_eff + 64) return null;
        return hm;
    }

    pub fn diskEntryId(d: Disk, idx: usize) u64 {
        return d.entry_ids[idx];
    }

    pub fn poisonEntryById(d: Disk, entry_id: u64, _: anyerror, _: u64) void {
        d.poisoned_ids.append(active_cache.?.allocator, entry_id) catch unreachable;
    }

    pub fn beginTimer(_: Disk) Timer {
        return 100;
    }

    pub fn readTimer(sw: Timer) u64 {
        return sw + 7;
    }

    pub fn uncapEngine() EngineCap {
        const c = active_cache.?;
        const prev = c.uncap_depth;
        c.uncap_depth += 1;
        return prev;
    }

    pub fn restoreEngineCap(cap: EngineCap) void {
        active_cache.?.uncap_depth = cap;
    }

    pub fn memoryRefusals() u64 {
        return active_cache.?.refusals;
    }

    pub fn setPendingRestore(
        hc: Cache,
        ctx: *anyopaque,
        step_fn: *const fn (*anyopaque, u64) anyerror!bool,
        finish_fn: *const fn (*anyopaque, ?anyerror) ?LookupResult,
    ) void {
        hc.pending_restore = .{ .ctx = ctx, .step = step_fn, .finish = finish_fn };
    }
};

fn TestAdapter(comptime cfg: struct {
    require_ssd_first: bool,
    always_release_wt: bool,
    support_trim: bool,
    support_in_place: bool,
    support_clean: bool,
}) type {
    return struct {
        pub const Model = *TestModel;
        pub const ConstModel = *const TestModel;
        pub const Request = *TestRequest;
        pub const Record = TestLive;
        pub const WriteThroughCache = *TestKVCache;
        pub const log_tag = "[test-prefix]";
        pub const require_ssd_first = cfg.require_ssd_first;
        pub const always_release_on_write_through = cfg.always_release_wt;

        pub const Lend = struct {
            m: *TestModel,
            prev_bound: ?*TestRequest,
            prev_seat: ?usize,
            pub fn end(self: Lend) void {
                self.m.bound = self.prev_bound;
                self.m.bound_seat = self.prev_seat;
            }
        };

        pub const DiskInto = struct { m: *TestModel };

        pub fn livesOf(hc: *TestCache) *Lives(TestLive) {
            return &hc.lives;
        }

        pub fn boundSeat(m: *const TestModel) ?usize {
            return m.bound_seat;
        }

        pub fn clearLive(live: *TestLive, _: *TestCache, _: *TestModel) void {
            live.clear();
        }

        pub fn seatState(m: *const TestModel, i: usize) SeatMeta {
            const s = &m.seats[i];
            return .{ .held = s.held, .parked = s.req.pos > 0, .used = s.used, .turn = s.turn };
        }

        pub fn cleanSeat(hc: *TestCache, m: *const TestModel, i: usize) void {
            if (comptime !cfg.support_clean) return;
            hc.clean_seat_calls += 1;
            const live = &hc.lives.recs[i];
            if (m.seats[i].req.pos == 0 and (live.ready or live.points.items.len > 0)) live.clear();
        }

        pub fn seatMatch(live: *const TestLive, m: *const TestModel, i: usize, kv: ?kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, cap: usize) ?usize {
            const r = &m.seats[i].req;
            const got = matchLiveFor(live, r, kv orelse r.kv, prompt, has_tools, cap) orelse return null;
            return got.pos;
        }

        pub fn lendSeat(m: *TestModel, i: usize) Lend {
            const prev_b = m.bound;
            const prev_s = m.bound_seat;
            m.bound = &m.seats[i].req;
            m.bound_seat = i;
            return .{ .m = m, .prev_bound = prev_b, .prev_seat = prev_s };
        }

        pub fn takeSeat(m: *TestModel, r: *TestRequest, i: usize) void {
            m.seats[i].held = true;
            r.seat = i;
            r.pos = m.seats[i].req.pos;
            r.epoch = m.seats[i].req.epoch;
            r.version = m.seats[i].req.version;
            r.kv = m.seats[i].req.kv;
        }

        pub fn dropSeat(m: *TestModel, i: usize) void {
            m.seats[i].req.pos = 0;
            m.seats[i].bytes = 0;
            m.seats[i].turn = .{};
            m.drop_seat_order[m.drop_seat_count] = i;
            m.drop_seat_count += 1;
        }

        pub fn seatBytes(_: *TestCache, m: *const TestModel, i: usize) u64 {
            const s = &m.seats[i];
            return if (s.held or s.req.pos == 0) 0 else s.bytes;
        }

        pub const trimSeat = if (cfg.support_trim) struct {
            fn f(m: *TestModel, i: usize) u64 {
                m.trim_seat_calls += 1;
                const cut = @min(m.seats[i].trim_bytes, m.seats[i].bytes);
                m.seats[i].bytes -= cut;
                m.seats[i].trim_bytes = 0;
                return cut;
            }
        }.f else {};

        pub fn flushStatePos(live: *const TestLive, m: *TestModel) ?usize {
            const r = m.activeReqConst();
            if (!live.ready or live.epoch != r.epoch or live.points.items.len == 0) return null;
            return r.pos;
        }

        pub fn makeFlushCtx(_: *TestDisk, _: *TestModel) void {}

        pub fn modelLayers(_: *TestModel) u32 {
            return 2;
        }

        pub fn flushQuant(live: *const TestLive, _: *TestModel) kv_quant.KVQuantConfig {
            return live.quant;
        }

        pub fn stateStream(_: *TestModel) void {}

        pub fn logFlush(why: []const u8, f: FlushResult) void {
            _ = f;
            if (TestBridge.active_cache.?.disk) |d| d.last_flush_why = why;
        }

        pub fn dropUnseatedLive(m: *TestModel) void {
            m.activeReq().unseated_live_dropped += 1;
        }

        pub fn keepLiveCheckpoints(hc: *TestCache, live: *TestLive, m: *TestModel, cps: []TestCheckpoint) void {
            const r = m.activeReqConst();
            for (cps) |*cp| if (!cp.isReleased()) {
                dropPointsAtOrPast(TestPoint, &live.points, cp.pos, {}, noopRelease);
                trimPointsForAppend(TestPoint, &live.points, default_live_point_cap, live.open, live.base, {}, noopRelease);
                live.points.append(hc.allocator, .{ .pos = cp.pos }) catch unreachable;
                live.epoch = r.epoch;
            };
        }

        pub fn prepareWriteThrough(_: *TestDisk, _: *TestKVCache, _: void) !void {
            if (cfg.always_release_wt) return;
            if (TestBridge.active_cache != null and current_fail_prepare_wt) return error.MarkFailed;
        }

        var current_fail_prepare_wt: bool = false;

        pub fn unseatedRowsBase(m: *TestModel) usize {
            return m.activeReqConst().rows_base;
        }

        pub fn markWrittenOnDisk(live: *TestLive, _: *TestModel, disk: *TestDisk, id: u64) void {
            for (live.points.items) |*p| if (disk.holds(id, p.pos)) {
                p.disk_id = id;
            };
        }

        pub fn logWriteThrough(_: usize, _: TestStage, _: WrittenResult) void {}

        fn matchLiveFor(live: *const TestLive, r: *const TestRequest, want: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, cap: usize) ?LiveMatch {
            if (!live.ready or live.epoch != r.epoch or live.has_tools != has_tools) return null;
            if (cfg.support_in_place) {
                if (live.tokens.items.len == 0 or prompt.len < 2) return null;
                if (!std.meta.eql(r.kv, want)) return null;
                const limit = restoreLimit(sharedPrefixLen(live.tokens.items, prompt), null, prompt.len, cap);
                if (live.version == r.version and r.pos > 0 and r.pos <= limit) return .{ .pos = r.pos, .point_idx = null };
                const idx = bestPointAtOrBelow(live.points.items, limit) orelse return null;
                return .{ .pos = live.points.items[idx].pos, .point_idx = idx };
            }
            const limit = restoreLimit(sharedPrefixLen(live.tokens.items, prompt), r.pos, prompt.len, cap);
            const idx = bestPointAtOrBelow(live.points.items, limit) orelse return null;
            return .{ .pos = live.points.items[idx].pos, .point_idx = idx };
        }

        pub fn matchLive(live: *TestLive, m: *TestModel, target_cache: *TestKVCache, prompt: []const u32, has_tools: bool, cap: usize) ?LiveMatch {
            const r = m.activeReqConst();
            if (live.epoch != r.epoch) {
                live.clear();
                return null;
            }
            return matchLiveFor(live, r, target_cache.config, prompt, has_tools, cap);
        }

        pub fn rollbackCoveredPos(m: *TestModel) usize {
            return m.activeReqConst().pos;
        }

        pub fn liveVariant(m: *TestModel) bool {
            return m.live_variant;
        }

        pub fn applyRollback(_: *TestCache, live: *TestLive, m: *TestModel, match: LiveMatch, _: []const u32) !void {
            if (match.point_idx != null) {
                if (m.fail_rollback) {
                    live.clear();
                    m.reset_calls += 1;
                    return error.RollbackFailed;
                }
                m.rollback_calls += 1;
                m.last_rollback_pos = match.pos;
                m.activeReq().pos = match.pos;
            }
            dropPointsPast(TestPoint, &live.points, match.pos, {}, noopRelease);
            if (live.tokens.items.len > match.pos) live.tokens.shrinkRetainingCapacity(match.pos);
            const stamped = prefix_policy.truncatedMediaKey(live.media_chain.items, live.vision_key, if (live.media_start) |v| @as(usize, v) else null, match.pos);
            live.vision_key = stamped.key;
            live.media_start = stamped.start;
            live.base = match.pos;
            if (!cfg.support_in_place) live.open = true;
        }

        pub fn restoreFromCheckpoint(m: *TestModel, cp: *const TestCheckpoint, _: []const u32) !void {
            if (m.fail_entry_restore) return error.EntryRestoreFailed;
            m.activeReq().pos = cp.pos;
        }

        pub fn onEntryRestored(hc: *TestCache, m: *TestModel, cp: *const TestCheckpoint, _: *TestCache) void {
            if (livesOf(hc).forSeat(m.serves_seats, m.bound_seat)) |live| {
                live.base = cp.pos;
            } else {
                m.activeReq().rows_base = cp.pos;
            }
        }

        pub fn reserveToEnd(m: *TestModel, end: usize) !void {
            const r = m.activeReq();
            if (end >= r.pos) {
                m.reserved_end = end;
                r.reach = end;
            } else {
                r.reach = end;
            }
        }

        pub fn resetModel(m: *TestModel) void {
            m.reset_calls += 1;
            m.activeReq().pos = 0;
        }

        pub fn usesDirectDiskRestore(m: *TestModel) bool {
            return m.direct_disk;
        }

        pub fn planDiskInto(d: *TestDisk, _: *TestModel, _: *TestKVCache, _: usize, pos: u32, _: *DiskInto) !*TestPointJob {
            if (d.fail_plan) |e| return e;
            d.point_job_storage = .{
                .pos = pos,
                .steps_left = d.point_job_steps,
                .fail_step = d.point_job_fail,
                .deinited = &d.point_jobs_deinited,
            };
            return &d.point_job_storage;
        }

        pub fn installDisk(d: *TestDisk, m: *TestModel, target_cache: *TestKVCache, job: *TestPointJob, _: *const DiskInto, _: []const u32) !void {
            if (d.fail_install) |e| return e;
            m.activeReq().pos = job.pos;
            target_cache.step = job.pos;
        }

        pub fn onDiskRestored(hc: *TestCache, m: *TestModel, entry_id: u64, cp: u32, _: usize, _: u64, _: *TestCache) TestLookupResult {
            hc.last_restored_disk_id = entry_id;
            if (livesOf(hc).forSeat(m.serves_seats, m.bound_seat)) |live| {
                live.base = cp;
                live.restored_disk = .{ .id = entry_id, .rows = cp };
            } else {
                m.activeReq().rows_base = cp;
            }
            return TestBridge.diskLookupResult(entry_id, cp);
        }

        pub fn logDiskRestoreFailed(_: anyerror) void {}

        pub fn restoreDiskFallback(hc: *TestCache, _: *TestDisk, m: *TestModel, _: *TestKVCache, _: usize, cp: u32, entry_id: u64, _: []const u32, _: u64, _: *TestCache, _: u64) ?TestLookupResult {
            m.fallback_restore_calls += 1;
            hc.last_restored_disk_id = entry_id;
            return TestBridge.diskLookupResult(entry_id, cp);
        }

        fn noopRelease(_: void, _: *TestPoint) void {}
    };
}

test "prefix controller primitives: checkpointMax, sharedPrefixLen, restoreLimit, bestPointAtOrBelow, pointBelow" {
    try testing.expectEqual(@as(u32, 4), checkpointMax(0));
    try testing.expectEqual(@as(u32, 2), checkpointMax(2));
    try testing.expectEqual(@as(u32, 4), checkpointMax(4));
    try testing.expectEqual(@as(u32, 4), checkpointMax(16));

    // Table-driven sharedPrefixLen + restoreLimit.
    const LimitCase = struct { a: []const u32, b: []const u32, state_pos: ?usize, media_cap: usize, want_shared: usize, want_limit: usize };
    for ([_]LimitCase{
        .{ .a = &.{}, .b = &.{1}, .state_pos = null, .media_cap = 100, .want_shared = 0, .want_limit = 0 },
        .{ .a = &.{ 1, 2, 3 }, .b = &.{ 1, 2, 3 }, .state_pos = null, .media_cap = 100, .want_shared = 3, .want_limit = 2 },
        .{ .a = &.{ 1, 2, 3, 4 }, .b = &.{ 1, 2, 9, 4 }, .state_pos = 10, .media_cap = 100, .want_shared = 2, .want_limit = 2 },
        .{ .a = &.{ 1, 2, 3, 4, 5 }, .b = &.{ 1, 2, 3, 4, 5, 6 }, .state_pos = 3, .media_cap = 100, .want_shared = 5, .want_limit = 3 },
        .{ .a = &.{ 1, 2, 3, 4, 5 }, .b = &.{ 1, 2, 3, 4, 5, 6 }, .state_pos = 10, .media_cap = 4, .want_shared = 5, .want_limit = 4 },
        .{ .a = &.{1}, .b = &.{1}, .state_pos = 1, .media_cap = 100, .want_shared = 1, .want_limit = 0 },
    }) |c| {
        const s = sharedPrefixLen(c.a, c.b);
        try testing.expectEqual(c.want_shared, s);
        try testing.expectEqual(c.want_limit, restoreLimit(s, c.state_pos, c.b.len, c.media_cap));
    }

    const pts = [_]TestPoint{ .{ .pos = 100 }, .{ .pos = 300 }, .{ .pos = 300 }, .{ .pos = 700 } };
    try testing.expectEqual(@as(?usize, null), bestPointAtOrBelow(&pts, 99));
    try testing.expectEqual(@as(?usize, 0), bestPointAtOrBelow(&pts, 100));
    try testing.expectEqual(@as(?usize, 2), bestPointAtOrBelow(&pts, 300)); // newest wins tie
    try testing.expectEqual(@as(?usize, 2), bestPointAtOrBelow(&pts, 699));
    try testing.expectEqual(@as(?usize, 3), bestPointAtOrBelow(&pts, 900));

    try testing.expectEqual(@as(?usize, null), pointBelow(&pts, 100, 300));
    try testing.expectEqual(@as(?usize, 300), pointBelow(&pts, 100, 700));
    try testing.expectEqual(@as(?usize, 700), pointBelow(&pts, 100, 701));
    try testing.expectEqual(@as(?usize, null), pointBelow(&pts, 700, 900));
}

test "prefix controller primitives: evictionIndex, anchor preservation, point drops, and commitPendingTurn" {
    const a = testing.allocator;
    const ReleaseCounter = struct {
        released: usize = 0,
        last_pos: usize = 0,
        fn release(self: *@This(), p: *TestPoint) void {
            self.released += 1;
            self.last_pos = p.pos;
        }
    };
    var rc: ReleaseCounter = .{};
    var list: std.ArrayList(TestPoint) = .empty;
    defer list.deinit(a);

    for (0..4) |i| try list.append(a, .{ .pos = 100 + i * 100 });
    // Open rollback with anchor at index 0 (pos=100) must evict index 1 (pos=200), keeping 100.
    try testing.expectEqual(@as(usize, 1), evictionIndex(list.items, true, 100));
    try testing.expectEqual(@as(usize, 0), evictionIndex(list.items, false, 100));
    try testing.expectEqual(@as(usize, 0), evictionIndex(list.items, true, 50));

    trimPointsForAppend(TestPoint, &list, 4, true, 100, &rc, ReleaseCounter.release);
    try testing.expectEqual(@as(usize, 1), rc.released);
    try testing.expectEqual(@as(usize, 200), rc.last_pos);
    try testing.expectEqual(@as(usize, 100), list.items[0].pos);
    try testing.expectEqual(@as(usize, 300), list.items[1].pos);

    try list.append(a, .{ .pos = 500 });
    dropPointsPast(TestPoint, &list, 300, &rc, ReleaseCounter.release);
    try testing.expectEqual(@as(usize, 2), list.items.len);
    try testing.expectEqual(@as(usize, 3), rc.released);

    dropPointsAtOrPast(TestPoint, &list, 300, &rc, ReleaseCounter.release);
    try testing.expectEqual(@as(usize, 1), list.items.len);
    try testing.expectEqual(@as(usize, 100), list.items[0].pos);

    for (2..6) |i| try list.append(a, .{ .pos = i * 100 });
    trimOldestToCap(TestPoint, &list, 2, &rc, ReleaseCounter.release);
    try testing.expectEqual(@as(usize, 2), list.items.len);
    try testing.expectEqual(@as(usize, 400), list.items[0].pos);
    try testing.expectEqual(@as(usize, 500), list.items[1].pos);

    // cap == 0 must drain without underflowing or removing from an empty list.
    const before_zero_cap = rc.released;
    trimPointsForAppend(TestPoint, &list, 0, true, 400, &rc, ReleaseCounter.release);
    try testing.expectEqual(@as(usize, 0), list.items.len);
    try testing.expectEqual(before_zero_cap + 2, rc.released);
    trimPointsForAppend(TestPoint, &list, 0, false, 0, &rc, ReleaseCounter.release);
    try testing.expectEqual(@as(usize, 0), list.items.len);
    try testing.expectEqual(before_zero_cap + 2, rc.released);

    // Lives.forSeat must bounds-check seat indices instead of panicking.
    var lives: Lives(TestLive) = .{};
    defer lives.deinit(a);
    try testing.expectEqual(&lives.recs[0], lives.forSeat(false, null).?);
    try testing.expectEqual(@as(?*TestLive, null), lives.forSeat(true, null));
    try testing.expectEqual(@as(?*TestLive, null), lives.forSeat(true, arch_seats.max));
    try testing.expectEqual(&lives.recs[1], lives.forSeat(true, 1).?);

    // commitPendingTurn: zero asked does nothing; positive asked transfers and clears.
    var seat_turn: arch_seats.Turn = .{ .asked = 50, .landed = 10 };
    var empty_pending: arch_seats.Turn = .{};
    commitPendingTurn(&seat_turn, &empty_pending);
    try testing.expectEqual(@as(usize, 50), seat_turn.asked);
    var pending: arch_seats.Turn = .{ .asked = 200, .landed = 150 };
    commitPendingTurn(&seat_turn, &pending);
    try testing.expectEqual(arch_seats.Turn{ .asked = 200, .landed = 150 }, seat_turn);
    try testing.expectEqual(arch_seats.Turn{}, pending);
}

test "prefix controller seats: seatRequest routing, ownFrom boundary, eviction flush, releaseSeats trim-first and spare-last" {
    const a = testing.allocator;
    const Adapter = TestAdapter(.{ .require_ssd_first = false, .always_release_wt = true, .support_trim = true, .support_in_place = true, .support_clean = true });
    const Ctrl = Controller(TestBridge, Adapter);

    var disk: TestDisk = .{};
    defer disk.deinit(a);
    var hc: TestCache = .{ .allocator = a, .disk = &disk };
    defer hc.deinit();
    TestBridge.active_cache = &hc;
    defer TestBridge.active_cache = null;

    var seats = [_]TestSeat{
        .{ .used = 1, .bytes = 1000, .trim_bytes = 200, .turn = .{ .asked = 200, .landed = 0 }, .req = .{ .pos = 200, .epoch = 1, .version = 1 } },
        .{ .used = 5, .bytes = 1000, .trim_bytes = 300, .turn = .{ .asked = 200, .landed = 0 }, .req = .{ .pos = 200, .epoch = 2, .version = 1 } },
        .{ .used = 0, .bytes = 0, .req = .{ .pos = 0 } },
    };
    var m: TestModel = .{ .serves_seats = true, .seats = &seats };

    // Populate seat 0 (tokens 1..200, point at 180) and seat 1 (shared prefix 1..100, then differs, point at 180).
    for (0..200) |k| {
        try hc.lives.recs[0].tokens.append(a, @intCast(k + 1));
        try hc.lives.recs[1].tokens.append(a, if (k < 100) @intCast(k + 1) else @intCast(5000 + k));
    }
    try hc.lives.recs[0].points.append(a, .{ .pos = 180 });
    hc.lives.recs[0].ready = true;
    hc.lives.recs[0].epoch = 1;
    hc.lives.recs[0].version = 1;
    try hc.lives.recs[1].points.append(a, .{ .pos = 180 });
    hc.lives.recs[1].ready = true;
    hc.lives.recs[1].epoch = 2;
    hc.lives.recs[1].version = 1;
    // Plant an orphan live record on empty seat 2 to verify `cleanSeat` drops it.
    try hc.lives.recs[2].points.append(a, .{ .pos = 99 });
    hc.lives.recs[2].ready = true;

    // A conversation sharing only the first 100 tokens (< seat 0's ownFrom=180) must take empty seat 2, not steal seat 0.
    var unrelated: [120]u32 = undefined;
    for (&unrelated, 0..) |*t, k| t.* = if (k < 100) @intCast(k + 1) else @intCast(9000 + k);
    var req_u: TestRequest = .{};
    Ctrl.seatRequest(&hc, &m, &req_u, .dense, &unrelated, false, .{}, 1);
    try testing.expectEqual(@as(?usize, 2), req_u.seat);
    try testing.expectEqual(@as(usize, 0), hc.lives.recs[2].points.items.len);
    try testing.expect(hc.clean_seat_calls >= 1);

    // Seat 2 is now held. A continuation of seat 1 takes seat 1 with landed=200 (in-place version match).
    var cont1: [210]u32 = undefined;
    for (&cont1, 0..) |*t, k| t.* = if (k < 100) @intCast(k + 1) else if (k < 200) @intCast(5000 + k) else @intCast(7000 + k);
    var req_c1: TestRequest = .{};
    Ctrl.seatRequest(&hc, &m, &req_c1, .dense, &cont1, false, .{}, 2);
    try testing.expectEqual(@as(?usize, 1), req_c1.seat);
    try testing.expectEqual(@as(usize, 200), req_c1.pending_turn.landed);
    try testing.expectEqual(@as(usize, 0), disk.flushes);

    // Now seat 0 is the only free seat (parked). A brand-new conversation displaces seat 0 and MUST flush it first.
    var fresh: [120]u32 = undefined;
    for (&fresh, 0..) |*t, k| t.* = @intCast(8000 + k);
    var req_f: TestRequest = .{};
    Ctrl.seatRequest(&hc, &m, &req_f, .dense, &fresh, false, .{}, 3);
    try testing.expectEqual(@as(?usize, 0), req_f.seat);
    try testing.expectEqual(@as(usize, 1), disk.flushes);
    try testing.expectEqualStrings("another conversation takes the seat", disk.last_flush_why);

    // Every seat is now held: a 4th request stays unseated without flushing anything further.
    var req_unseated: TestRequest = .{};
    Ctrl.seatRequest(&hc, &m, &req_unseated, .dense, &fresh, false, .{}, 4);
    try testing.expectEqual(@as(?usize, null), req_unseated.seat);
    try testing.expectEqual(@as(usize, 1), disk.flushes);

    // Park seats 0 and 1 again to test releaseSeats: trimSeat first, then LRU with `own` spared last.
    seats[0].held = false;
    seats[0].used = 10; // newer
    seats[0].bytes = 1000;
    seats[0].trim_bytes = 250;
    seats[1].held = false;
    seats[1].used = 2; // older, and `cont1` continues seat 1 -> must be spared until last!
    seats[1].bytes = 1000;
    seats[1].trim_bytes = 250;
    // Small ask (400): satisfied by trimming both seats' reserves (250 + 250 = 500), dropping zero seats!
    const trimmed = Ctrl.releaseSeats(&hc, &m, 400, &cont1, false, .{}, .dense);
    try testing.expectEqual(@as(u64, 500), trimmed);
    try testing.expectEqual(@as(usize, 0), m.drop_seat_count);
    try testing.expectEqual(@as(u64, 1500), Ctrl.seatsBytes(&hc, &m));

    // Ask for 600 more: must evict seat 0 first (sparing seat 1 even though seat 1 is older!).
    const freed1 = Ctrl.releaseSeats(&hc, &m, 600, &cont1, false, .{}, .dense);
    try testing.expectEqual(@as(u64, 750), freed1);
    try testing.expectEqual(@as(usize, 1), m.drop_seat_count);
    try testing.expectEqual(@as(usize, 0), m.drop_seat_order[0]);

    // Ask for maxInt(u64): skips trimSeat and drops remaining seat 1 (flushing its live record with "admission").
    const trims_before = m.trim_seat_calls;
    const freed_all = Ctrl.releaseSeats(&hc, &m, std.math.maxInt(u64), &cont1, false, .{}, .dense);
    try testing.expectEqual(@as(u64, 750), freed_all);
    try testing.expectEqual(trims_before, m.trim_seat_calls);
    try testing.expectEqual(@as(usize, 2), m.drop_seat_count);
    try testing.expectEqual(@as(usize, 1), m.drop_seat_order[1]);
    try testing.expectEqualStrings("admission", disk.last_flush_why);
}

test "prefix controller writeThrough: grid filtering, unseated tips, base propagation, and release policies" {
    const a = testing.allocator;
    // Mode 1: non-always-release (keeps cps when disk==null or below min_persist_tokens, prepares write-through).
    {
        const Adapter = TestAdapter(.{ .require_ssd_first = true, .always_release_wt = false, .support_trim = false, .support_in_place = false, .support_clean = false });
        const Ctrl = Controller(TestBridge, Adapter);
        var disk: TestDisk = .{ .grid_span = 128 };
        defer disk.deinit(a);
        var hc: TestCache = .{ .allocator = a, .disk = null };
        defer hc.deinit();
        TestBridge.active_cache = &hc;
        defer TestBridge.active_cache = null;
        var m: TestModel = .{ .serves_seats = false };
        var kv: TestKVCache = .{};
        const prompt: [200]u32 = @splat(1);

        // No disk: checkpoints stay unreleased.
        var cps_no_disk = [_]TestCheckpoint{.{ .pos = 128 }};
        Ctrl.writeThroughChain(&hc, &m, &kv, &prompt, false, .{}, &.{}, null, &cps_no_disk, .chunk, {});
        try testing.expect(!cps_no_disk[0].isReleased());

        // Below min_persist_tokens (64): kept live, NOT released, NOT written to disk.
        hc.disk = &disk;
        var cps_short = [_]TestCheckpoint{.{ .pos = 32 }};
        Ctrl.writeThroughChain(&hc, &m, &kv, prompt[0..32], false, .{}, &.{}, null, &cps_short, .chunk, {});
        try testing.expect(!cps_short[0].isReleased());
        try testing.expectEqual(@as(usize, 0), disk.writes);
        try testing.expectEqual(@as(usize, 1), hc.lives.recs[0].points.items.len);

        // Prepare error: releases cps and skips write.
        Adapter.current_fail_prepare_wt = true;
        defer Adapter.current_fail_prepare_wt = false;
        var cps_err = [_]TestCheckpoint{.{ .pos = 128 }};
        Ctrl.writeThroughChain(&hc, &m, &kv, &prompt, false, .{}, &.{}, null, &cps_err, .chunk, {});
        try testing.expect(cps_err[0].isReleased());
        try testing.expectEqual(@as(usize, 0), disk.writes);
        Adapter.current_fail_prepare_wt = false;

        // Seated (one-row): grid point 128 written, off-grid 192 kept live only; base propagated from live.base.
        hc.lives.recs[0].base = 64;
        var cps_mix = [_]TestCheckpoint{ .{ .pos = 128 }, .{ .pos = 192 } };
        Ctrl.writeThroughChain(&hc, &m, &kv, prompt[0..192], false, .{}, &.{}, null, &cps_mix, .prompt_end, {});
        try testing.expect(cps_mix[0].isReleased() and cps_mix[1].isReleased());
        try testing.expectEqual(@as(usize, 1), disk.writes);
        try testing.expectEqual(@as(usize, 64), disk.last_write_base);
        try testing.expectEqual(@as(usize, 1), disk.last_write_count);
        try testing.expectEqual(@as(usize, 128), disk.last_write_positions[0]);
        // Point 128 marked on disk; point 192 stays in live RAM without disk_id.
        try testing.expect(hc.lives.recs[0].points.items[1].disk_id != null);
        try testing.expectEqual(@as(?u64, null), hc.lives.recs[0].points.items[2].disk_id);
    }

    // Mode 2: always-release + unseated request (off-grid tip written on prompt_end/decode, never on chunk; live dropped).
    {
        const Adapter = TestAdapter(.{ .require_ssd_first = false, .always_release_wt = true, .support_trim = false, .support_in_place = true, .support_clean = false });
        const Ctrl = Controller(TestBridge, Adapter);
        var disk: TestDisk = .{ .grid_span = 128 };
        defer disk.deinit(a);
        var hc: TestCache = .{ .allocator = a, .disk = null };
        defer hc.deinit();
        TestBridge.active_cache = &hc;
        defer TestBridge.active_cache = null;
        var seats = [_]TestSeat{.{}};
        var unseated_req: TestRequest = .{ .rows_base = 96 };
        var m: TestModel = .{ .serves_seats = true, .seats = &seats, .bound = &unseated_req, .bound_seat = null };
        var kv: TestKVCache = .{};
        const prompt: [192]u32 = @splat(2);

        // Even with disk == null, cps are released and unseated live points are dropped, without touching latch.
        const drops_no_disk = hc.latch_drops;
        var cps0 = [_]TestCheckpoint{.{ .pos = 128 }};
        Ctrl.writeThroughChain(&hc, &m, &kv, &prompt, false, .{}, &.{}, null, &cps0, .chunk, {});
        try testing.expect(cps0[0].isReleased());
        try testing.expectEqual(@as(usize, 1), unseated_req.unseated_live_dropped);
        try testing.expectEqual(drops_no_disk, hc.latch_drops);

        // With disk: unseated .chunk writes only 128; .prompt_end writes 128 AND tip 192 with base=rows_base(96),
        // and each write-through brackets writeThroughDisk with beginLatch/dropLatch so MLX errors cannot abort prefill.
        hc.disk = &disk;
        var cps_chunk = [_]TestCheckpoint{ .{ .pos = 128 }, .{ .pos = 192 } };
        Ctrl.writeThroughChain(&hc, &m, &kv, &prompt, false, .{}, &.{}, null, &cps_chunk, .chunk, {});
        try testing.expectEqual(@as(usize, 1), disk.last_write_count);
        try testing.expectEqual(@as(usize, 96), disk.last_write_base);
        try testing.expectEqual(drops_no_disk + 1, hc.latch_drops);

        var cps_end = [_]TestCheckpoint{ .{ .pos = 128 }, .{ .pos = 192 } };
        Ctrl.writeThroughChain(&hc, &m, &kv, &prompt, false, .{}, &.{}, null, &cps_end, .prompt_end, {});
        try testing.expectEqual(@as(usize, 2), disk.last_write_count);
        try testing.expectEqual(@as(usize, 128), disk.last_write_positions[0]);
        try testing.expectEqual(@as(usize, 192), disk.last_write_positions[1]);
        try testing.expectEqual(drops_no_disk + 2, hc.latch_drops);
    }
}

test "prefix controller rollbackLive: unflushed-tip flush, cursor invariants, media truncation, stored override, and error fallback" {
    const a = testing.allocator;
    const Adapter = TestAdapter(.{ .require_ssd_first = true, .always_release_wt = false, .support_trim = false, .support_in_place = false, .support_clean = false });
    const Ctrl = Controller(TestBridge, Adapter);

    var disk: TestDisk = .{};
    defer disk.deinit(a);
    var hc: TestCache = .{ .allocator = a, .disk = &disk, .ssd_first = true };
    defer hc.deinit();
    TestBridge.active_cache = &hc;
    defer TestBridge.active_cache = null;

    var m: TestModel = .{ .serves_seats = false, .own = .{ .pos = 200, .epoch = 1 } };
    const live = Ctrl.liveOf(&hc);
    for (0..200) |k| try live.tokens.append(a, @intCast(k + 1));
    try live.points.append(a, .{ .pos = 100 });
    try live.points.append(a, .{ .pos = 180 }); // unflushed tip strictly above rollback target 100
    try live.media_chain.append(a, .{ .start = 50, .key = 0x1111 });
    try live.media_chain.append(a, .{ .start = 150, .key = 0x2222 });
    live.vision_key = 0x2222;
    live.media_start = 50;
    live.ready = true;
    live.epoch = 1;

    // Prompt diverges at 120: rolls back to 100, MUST flush unflushed tip 180 first, truncates media key back to 0x1111.
    var prompt: [160]u32 = undefined;
    for (&prompt, 0..) |*t, k| t.* = if (k < 120) @intCast(k + 1) else @intCast(9000 + k);
    var target: TestKVCache = .{ .step = 999 };
    var moe_off: usize = 999;
    const res = Ctrl.rollbackLive(&hc, &m, &target, &moe_off, {}, &prompt, false, .{}, null) orelse return error.TestExpectedRollback;
    try testing.expectEqual(@as(usize, 100), res.matched);
    try testing.expect(res.slot_owned and !res.full_match);
    try testing.expectEqual(@as(usize, 100), target.step);
    try testing.expectEqual(@as(usize, 100), moe_off);
    try testing.expectEqual(@as(usize, 1), target.truncate_calls);
    try testing.expect(hc.last_restored_live);
    try testing.expectEqual(@as(usize, 1), disk.flushes);
    try testing.expectEqualStrings("rollback", disk.last_flush_why);
    try testing.expectEqual(@as(u64, 0x1111), live.vision_key);
    try testing.expectEqual(@as(usize, 100), live.base);
    try testing.expect(live.open);
    try testing.expectEqual(@as(usize, 1), live.points.items.len);

    // Deeper stored match beats live (150 > 100): declines rollback, flushes ("handover"), clears live.
    live.points.items[0].disk_id = null; // mark unflushed to verify handover flush fires
    const res_stored = Ctrl.rollbackLive(&hc, &m, &target, &moe_off, {}, &prompt, false, .{}, .{ .pos = 150 });
    try testing.expectEqual(@as(?TestLookupResult, null), res_stored);
    try testing.expectEqual(@as(usize, 2), disk.flushes);
    try testing.expectEqualStrings("handover", disk.last_flush_why);
    try testing.expect(!live.ready);
    try testing.expectEqual(@as(usize, 0), live.points.items.len);

    // Rollback failure clears live, drops latch, and returns null.
    for (0..120) |k| try live.tokens.append(a, @intCast(k + 1));
    try live.points.append(a, .{ .pos = 100 });
    live.ready = true;
    live.epoch = 1;
    m.own.pos = 120;
    m.fail_rollback = true;
    const drops_before = hc.latch_drops;
    const res_fail = Ctrl.rollbackLive(&hc, &m, &target, &moe_off, {}, &prompt, false, .{}, null);
    try testing.expectEqual(@as(?TestLookupResult, null), res_fail);
    try testing.expect(!live.ready);
    try testing.expect(hc.latch_drops > drops_before);

    // flushLive guard: non-zero vision_key with null media_start must refuse to flush.
    m.fail_rollback = false;
    for (0..120) |k| try live.tokens.append(a, @intCast(k + 1));
    try live.points.append(a, .{ .pos = 100 });
    live.vision_key = 0xDEAD;
    live.media_start = null;
    live.ready = true;
    live.epoch = 1;
    const flushes_before = disk.flushes;
    Ctrl.flushLive(&hc, &m, "guard");
    try testing.expectEqual(flushes_before, disk.flushes);
}

test "prefix controller SSD restore: whole, stepped DiskJob, cancel without poison, read error poison, plan error cleanup, and fallback" {
    const a = testing.allocator;
    const Adapter = TestAdapter(.{ .require_ssd_first = false, .always_release_wt = true, .support_trim = false, .support_in_place = true, .support_clean = false });
    const Ctrl = Controller(TestBridge, Adapter);

    var disk: TestDisk = .{};
    defer disk.deinit(a);
    var hc: TestCache = .{ .allocator = a, .disk = &disk };
    defer hc.deinit();
    TestBridge.active_cache = &hc;
    defer TestBridge.active_cache = null;

    var m: TestModel = .{ .serves_seats = false, .direct_disk = true };
    var target: TestKVCache = .{};
    const prompt: [512]u32 = @splat(7);

    // Advantage check: cp=128 with ram_eff=100 (< 100+64) returns null.
    disk.best_match = .{ .idx = 2, .cp = 128 };
    try testing.expectEqual(@as(?TestLookupResult, null), Ctrl.restoreDisk(&hc, &disk, &m, &target, 100, &prompt, false, .{}));

    // Whole direct restore succeeds, restores cap depth to 0, records disk_id and base.
    const whole = Ctrl.restoreDisk(&hc, &disk, &m, &target, 0, &prompt, false, .{}) orelse return error.TestExpectedRestore;
    try testing.expectEqual(@as(usize, 128), whole.matched);
    try testing.expectEqual(@as(u64, 102), whole.disk_restore.?.id);
    try testing.expectEqual(@as(u64, 102), hc.last_restored_disk_id);
    try testing.expectEqual(@as(usize, 128), hc.lives.recs[0].base);
    try testing.expectEqual(@as(i32, 0), hc.uncap_depth);
    try testing.expectEqual(@as(usize, 1), disk.point_jobs_deinited);

    // Stepped planDiskRestore succeeds across steps and frees DiskJob cleanly.
    disk.best_match = .{ .idx = 3, .cp = 256 };
    disk.point_job_steps = 2;
    const planned = Ctrl.planDiskRestore(&hc, &disk, &m, &target, 0, &prompt, false, .{}) orelse return error.TestExpectedPending;
    try testing.expect(planned.pending);
    const pr = hc.pending_restore.?;
    hc.pending_restore = null;
    try testing.expect(try pr.step(pr.ctx, 4096));
    try testing.expect(!try pr.step(pr.ctx, 4096));
    const finished = pr.finish(pr.ctx, null) orelse return error.TestExpectedFinish;
    try testing.expectEqual(@as(usize, 256), finished.matched);
    try testing.expectEqual(@as(u64, 103), finished.disk_restore.?.id);
    try testing.expectEqual(@as(usize, 2), disk.point_jobs_deinited);
    try testing.expectEqual(@as(usize, 0), disk.poisoned_ids.items.len);

    // Stepped cancel: blames NO entry, resets model, drops latch, frees DiskJob.
    const planned_c = Ctrl.planDiskRestore(&hc, &disk, &m, &target, 0, &prompt, false, .{}) orelse return error.TestExpectedPending;
    try testing.expect(planned_c.pending);
    const pr_c = hc.pending_restore.?;
    hc.pending_restore = null;
    const resets_before = m.reset_calls;
    try testing.expectEqual(@as(?TestLookupResult, null), pr_c.finish(pr_c.ctx, error.Cancelled));
    try testing.expectEqual(@as(usize, 0), disk.poisoned_ids.items.len);
    try testing.expectEqual(resets_before + 1, m.reset_calls);
    try testing.expectEqual(@as(usize, 3), disk.point_jobs_deinited);

    // Stepped read error: poisons entry 103, resets model, drops latch, frees DiskJob.
    const planned_e = Ctrl.planDiskRestore(&hc, &disk, &m, &target, 0, &prompt, false, .{}) orelse return error.TestExpectedPending;
    try testing.expect(planned_e.pending);
    const pr_e = hc.pending_restore.?;
    hc.pending_restore = null;
    try testing.expectEqual(@as(?TestLookupResult, null), pr_e.finish(pr_e.ctx, error.ReadCorrupt));
    try testing.expectEqual(@as(usize, 1), disk.poisoned_ids.items.len);
    try testing.expectEqual(@as(u64, 103), disk.poisoned_ids.items[0]);

    // Plan error: destroys DiskJob without leaking, poisons entry 103, resets model.
    disk.fail_plan = error.CorruptHeader;
    try testing.expectEqual(@as(?TestLookupResult, null), Ctrl.planDiskRestore(&hc, &disk, &m, &target, 0, &prompt, false, .{}));
    try testing.expectEqual(@as(usize, 2), disk.poisoned_ids.items.len);
    disk.fail_plan = null;

    // Non-direct engine delegates planDiskRestore to restoreDiskFallback.
    m.direct_disk = false;
    const fb = Ctrl.planDiskRestore(&hc, &disk, &m, &target, 0, &prompt, false, .{}) orelse return error.TestExpectedFallback;
    try testing.expectEqual(@as(usize, 256), fb.matched);
    try testing.expectEqual(@as(usize, 1), m.fallback_restore_calls);

    // restoreEntry rejects released checkpoints and positions past prompt length; restores highest valid one.
    const cps_rel = [_]TestCheckpoint{.{ .pos = 64, .released = true }};
    const e_rel: TestEntry = .{ .cps = &cps_rel };
    try testing.expectEqual(@as(usize, 0), try Ctrl.restoreEntry(&hc, &m, &e_rel, 128, prompt[0..128]));

    const cps_ok = [_]TestCheckpoint{ .{ .pos = 64 }, .{ .pos = 200 } };
    const e_ok: TestEntry = .{ .cps = &cps_ok };
    try testing.expectEqual(@as(usize, 0), try Ctrl.restoreEntry(&hc, &m, &e_ok, 256, prompt[0..128]));
    try testing.expectEqual(@as(usize, 64), try Ctrl.restoreEntry(&hc, &m, &e_ok, 128, prompt[0..128]));
    try testing.expectEqual(@as(usize, 64), hc.lives.recs[0].base);

    // reserveRequest: grows when end >= pos, clamps reach when end < pos.
    m.own.pos = 200;
    try Ctrl.reserveRequest(&m, 100, 20, 4);
    try testing.expectEqual(@as(usize, 124), m.own.reach);
    try testing.expectEqual(@as(usize, 0), m.reserved_end);
    try Ctrl.reserveRequest(&m, 250, 20, 4);
    try testing.expectEqual(@as(usize, 274), m.reserved_end);
}

test "prefix controller: liveRecord projection, in-place continuation, flushAll seated vs unseated, and ssd_first gating" {
    const a = testing.allocator;
    const OutRecord = struct {
        tokens: []const u32,
        has_tools: bool,
        quant: kv_quant.KVQuantConfig,
        vision_key: u64,
        media_start: ?usize,
        ready: bool,
    };

    // Mode with in-place continuation + KV-width checking + flushSeats / flushAll.
    {
        const Adapter = TestAdapter(.{ .require_ssd_first = false, .always_release_wt = true, .support_trim = false, .support_in_place = true, .support_clean = false });
        const Ctrl = Controller(TestBridge, Adapter);
        var disk: TestDisk = .{};
        defer disk.deinit(a);
        var hc: TestCache = .{ .allocator = a, .disk = &disk };
        defer hc.deinit();
        TestBridge.active_cache = &hc;
        defer TestBridge.active_cache = null;

        var seats = [_]TestSeat{
            .{ .held = false, .used = 1, .req = .{ .pos = 150, .epoch = 1, .version = 3, .kv = kv_quant.KVQuantConfig.affine(8) } },
            .{ .held = true, .used = 2, .req = .{ .pos = 150, .epoch = 2, .version = 1, .kv = .dense } },
        };
        var m: TestModel = .{ .serves_seats = true, .seats = &seats };

        // Populate seat 0 record and verify liveRecord projection + bounds check.
        for (0..150) |k| try hc.lives.recs[0].tokens.append(a, @intCast(k + 1));
        try hc.lives.recs[0].points.append(a, .{ .pos = 100 });
        hc.lives.recs[0].has_tools = true;
        hc.lives.recs[0].quant = kv_quant.KVQuantConfig.affine(8);
        hc.lives.recs[0].vision_key = 0xCAFE;
        hc.lives.recs[0].media_start = 40;
        hc.lives.recs[0].epoch = 1;
        hc.lives.recs[0].version = 3;
        hc.lives.recs[0].ready = true;

        const rec0 = Ctrl.liveRecord(OutRecord, &hc.lives, 0) orelse return error.TestExpectedRecord;
        try testing.expectEqual(@as(usize, 150), rec0.tokens.len);
        try testing.expect(rec0.has_tools and rec0.ready);
        try testing.expectEqual(kv_quant.KVQuantConfig.affine(8), rec0.quant);
        try testing.expectEqual(@as(u64, 0xCAFE), rec0.vision_key);
        try testing.expectEqual(@as(?usize, 40), rec0.media_start);
        try testing.expectEqual(@as(?OutRecord, null), Ctrl.liveRecord(OutRecord, &hc.lives, arch_seats.max));

        // Populate held seat 1 too: flushAll must flush ONLY non-held parked seat 0!
        for (0..150) |k| try hc.lives.recs[1].tokens.append(a, @intCast(k + 1));
        try hc.lives.recs[1].points.append(a, .{ .pos = 120 });
        hc.lives.recs[1].epoch = 2;
        hc.lives.recs[1].ready = true;
        Ctrl.flushAll(&hc, &m, "idle");
        try testing.expectEqual(@as(usize, 1), disk.flushes);
        try testing.expectEqualStrings("idle", disk.last_flush_why);
        try testing.expect(hc.lives.recs[0].points.items[0].disk_id != null);
        try testing.expectEqual(@as(?u64, null), hc.lives.recs[1].points.items[0].disk_id);

        // In-place continuation on seat 0 (version matches, KV matches): matched=150 with zero rollback_calls!
        var prompt: [160]u32 = undefined;
        for (&prompt, 0..) |*t, k| t.* = @intCast(k + 1);
        var views: [arch_seats.max]arch_seats.View = undefined;
        // Wrong KV width (dense vs kv8) must reject seat 0 match.
        const wrong_kv = Ctrl.seatViews(&hc, &m, .dense, &prompt, true, .{}, &views);
        try testing.expectEqual(@as(usize, 0), wrong_kv[0].reach);
        // Media cap below ownFrom must reject seat 0 match.
        const capped = Ctrl.seatViews(&hc, &m, kv_quant.KVQuantConfig.affine(8), &prompt, true, .{ .vision_key_override = 0xCAFE, .override_cap = 10 }, &views);
        try testing.expectEqual(@as(usize, 0), capped[0].reach);

        const lent = Adapter.lendSeat(&m, 0);
        defer lent.end();
        var target: TestKVCache = .{ .config = kv_quant.KVQuantConfig.affine(8) };
        var moe_off: usize = 0;
        const res = Ctrl.rollbackLive(&hc, &m, &target, &moe_off, {}, &prompt, true, .{}, null) orelse return error.TestExpectedInPlace;
        try testing.expectEqual(@as(usize, 150), res.matched);
        try testing.expectEqual(@as(usize, 0), m.rollback_calls);
        try testing.expectEqual(@as(usize, 150), target.step);
        try testing.expectEqual(@as(usize, 150), moe_off);
    }

    // require_ssd_first = true with ssd_first = false must NOT flush on rollback or handover.
    {
        const Adapter = TestAdapter(.{ .require_ssd_first = true, .always_release_wt = false, .support_trim = false, .support_in_place = false, .support_clean = false });
        const Ctrl = Controller(TestBridge, Adapter);
        var disk: TestDisk = .{};
        defer disk.deinit(a);
        var hc: TestCache = .{ .allocator = a, .disk = &disk, .ssd_first = false };
        defer hc.deinit();
        TestBridge.active_cache = &hc;
        defer TestBridge.active_cache = null;

        var m: TestModel = .{ .serves_seats = false, .own = .{ .pos = 200, .epoch = 1 } };
        const live = Ctrl.liveOf(&hc);
        for (0..200) |k| try live.tokens.append(a, @intCast(k + 1));
        try live.points.append(a, .{ .pos = 100 });
        try live.points.append(a, .{ .pos = 180 });
        live.ready = true;
        live.epoch = 1;

        var prompt: [140]u32 = undefined;
        for (&prompt, 0..) |*t, k| t.* = if (k < 120) @intCast(k + 1) else @intCast(9000 + k);
        var target: TestKVCache = .{};
        var moe_off: usize = 0;
        const res = Ctrl.rollbackLive(&hc, &m, &target, &moe_off, {}, &prompt, false, .{}, null) orelse return error.TestExpectedRollback;
        try testing.expectEqual(@as(usize, 100), res.matched);
        try testing.expectEqual(@as(usize, 0), disk.flushes);
        Ctrl.handover(&hc, &m);
        try testing.expectEqual(@as(usize, 0), disk.flushes);
        try testing.expect(!live.ready);
    }
}

test "prefix controller shouldFlushPoint: grown-grid filtering drops stale off-grid points below grid or cap while preserving newest pair and idempotency" {
    const P = struct { pos: usize, disk_id: ?u64 = null };
    const FakeDisk = struct {
        cleared: bool = false,
        fn onDisk(id: ?u64, _: usize, d: ?*const @This()) bool {
            const self = d orelse return false;
            return !self.cleared and id != null;
        }
    };
    const pick = struct {
        fn run(pts: []const P, base: usize, min_persist: usize, cap: usize, grid: usize, max_off: usize, d: ?*const FakeDisk, buf: []usize) []usize {
            var n: usize = 0;
            for (0..pts.len) |i| {
                if (shouldFlushPoint(pts, i, base, min_persist, cap, grid, max_off, d, FakeDisk.onDisk)) {
                    buf[n] = pts[i].pos;
                    n += 1;
                }
            }
            return buf[0..n];
        }
    }.run;

    var disk: FakeDisk = .{};
    var out: [16]usize = undefined;

    // 1. Multi-turn crossing grid 16384: off-grid 14500 below on-disk 16384 is skipped; newest pair [20970, 21500] stays.
    const cross = [_]P{
        .{ .pos = 14500 },
        .{ .pos = 16384, .disk_id = 1 },
        .{ .pos = 20970 },
        .{ .pos = 21500 },
    };
    try testing.expectEqualSlices(usize, &.{ 20970, 21500 }, pick(&cross, 14500, 512, 22000, 8192, flush_off_grid_cap, &disk, &out));

    // 2. Multi-turn within one grid span: 3 off-grid points above 8192 keep only the newest 2 (prompt_end + reply_end).
    var same_span = [_]P{
        .{ .pos = 8192, .disk_id = 1 },
        .{ .pos = 10000 },
        .{ .pos = 13470 },
        .{ .pos = 14000 },
    };
    try testing.expectEqualSlices(usize, &.{ 13470, 14000 }, pick(&same_span, 10000, 512, 15000, 8192, flush_off_grid_cap, &disk, &out));

    // 3. Idempotency after flush marks [13470, 14000] on disk: skipped 10000 must NOT stay "unflushed".
    same_span[2].disk_id = 2;
    same_span[3].disk_id = 2;
    try testing.expectEqualSlices(usize, &.{}, pick(&same_span, 10000, 0, std.math.maxInt(usize), 8192, flush_off_grid_cap, &disk, &out));

    // 4. After cache clear, the newest 2 off-grid points + grid point become eligible again.
    disk.cleared = true;
    try testing.expectEqualSlices(usize, &.{ 8192, 13470, 14000 }, pick(&same_span, 10000, 512, 15000, 8192, flush_off_grid_cap, &disk, &out));
    disk.cleared = false;

    // 5. Cancelled follow-up rolled back to `base = 624` (below no newer point): 570 < base_tip is skipped before capture, 624 stays.
    var cancel = [_]P{
        .{ .pos = 512, .disk_id = 1 },
        .{ .pos = 570 },
        .{ .pos = 624 },
    };
    try testing.expectEqualSlices(usize, &.{624}, pick(&cancel, 624, 512, 640, 128, flush_off_grid_cap, &disk, &out));
    cancel[2].disk_id = 2;
    try testing.expectEqualSlices(usize, &.{}, pick(&cancel, 624, 0, std.math.maxInt(usize), 128, flush_off_grid_cap, &disk, &out));

    // 6. Unflushed on-grid points always flush alongside newest off-grid tips; older off-grid below unflushed grid drops.
    const unflushed_grid = [_]P{
        .{ .pos = 6000 },
        .{ .pos = 8192 },
        .{ .pos = 16384 },
        .{ .pos = 19000 },
    };
    try testing.expectEqualSlices(usize, &.{ 8192, 16384, 19000 }, pick(&unflushed_grid, 0, 512, 20000, 8192, flush_off_grid_cap, &disk, &out));

    // 7. Duplicate positions resolve last-wins and do not inflate `higher_distinct`; non-grown (`grid = 0`) keeps all.
    const dup = [_]P{
        .{ .pos = 1000 },
        .{ .pos = 1200 },
        .{ .pos = 1200 },
        .{ .pos = 1400 },
        .{ .pos = 1400 },
    };
    try testing.expectEqualSlices(usize, &.{ 1200, 1400 }, pick(&dup, 0, 512, 2000, 8192, flush_off_grid_cap, &disk, &out));
    try testing.expectEqualSlices(usize, &.{ 1000, 1200, 1400 }, pick(&dup, 0, 512, 2000, 0, flush_off_grid_cap, &disk, &out));

    // 8. Disk == null with `grid = 0` keeps points (matches `unflushed(null)` contract).
    const short = [_]P{.{ .pos = 40 }};
    try testing.expectEqualSlices(usize, &.{40}, pick(&short, 0, 0, std.math.maxInt(usize), 0, flush_off_grid_cap, null, &out));
}

test "prefix controller rollbackLive preserves ablated live state when a longer plain SSD entry exists" {
    const a = testing.allocator;
    const Adapter = TestAdapter(.{ .require_ssd_first = true, .always_release_wt = false, .support_trim = false, .support_in_place = false, .support_clean = false });
    const Ctrl = Controller(TestBridge, Adapter);
    var disk: TestDisk = .{ .best_match = .{ .idx = 0, .cp = 180 } };
    defer disk.deinit(a);
    var hc: TestCache = .{ .allocator = a, .disk = &disk, .ssd_first = true };
    defer hc.deinit();
    TestBridge.active_cache = &hc;
    defer TestBridge.active_cache = null;

    var prompt: [200]u32 = undefined;
    for (&prompt, 0..) |*tok, k| tok.* = @intCast(k + 1);

    // Ablated live state with a 100-token point alongside a 180-token plain SSD entry:
    // rollbackLive must treat stored = 0 for variant lookups so the ablated live state is preserved.
    var m: TestModel = .{ .serves_seats = false, .live_variant = true, .own = .{ .pos = 120, .epoch = 1 } };
    const live = Ctrl.liveOf(&hc);
    for (0..120) |k| try live.tokens.append(a, @intCast(k + 1));
    try live.points.append(a, .{ .pos = 100 });
    live.ready = true;
    live.epoch = 1;

    var target: TestKVCache = .{};
    var moe_off: usize = 0;
    const ablated_hit = Ctrl.rollbackLive(&hc, &m, &target, &moe_off, {}, &prompt, false, .{}, null) orelse return error.TestExpectedRollback;
    try testing.expectEqual(@as(usize, 100), ablated_hit.matched);
    try testing.expect(live.ready);
    try testing.expectEqual(@as(usize, 100), target.step);
    try testing.expectEqual(@as(usize, 100), moe_off);

    // Plain lookup (live_variant = false) still yields to the longer 180-token SSD entry.
    m.live_variant = false;
    m.own.pos = 120;
    const plain_res = Ctrl.rollbackLive(&hc, &m, &target, &moe_off, {}, &prompt, false, .{}, null);
    try testing.expectEqual(@as(?TestLookupResult, null), plain_res);
    try testing.expect(!live.ready);
}

test "prefix controller #640 seat handover: respelling a Turn 2 media prompt against Turn 1 text-only live record yields reach > 0 and avoids seat eviction" {
    const a = testing.allocator;
    const Adapter = TestAdapter(.{ .require_ssd_first = false, .always_release_wt = true, .support_trim = false, .support_in_place = true, .support_clean = false });
    const Ctrl = Controller(TestBridge, Adapter);

    const merged: u32 = 300;
    const img_tok: u32 = 500;
    const k_img1: u64 = 0xCAFE_BABE_1234_5678;

    const TestSpeller = struct {
        fn isSpecial(_: *const anyopaque, id: u32) bool {
            return id == 256 or id == 257;
        }
        fn decode(_: *const anyopaque, alloc: std.mem.Allocator, ids: []const u32, out: *std.ArrayList(u8)) anyerror!void {
            for (ids) |id| {
                if (id == merged) {
                    try out.appendSlice(alloc, ".\n\n");
                } else if (id < 256) {
                    try out.append(alloc, @intCast(id));
                } else {
                    return error.UnknownToken;
                }
            }
        }
    };
    const dummy_ctx: u8 = 0;
    const extras = [4]u32{ img_tok, 0, 0, 0 };
    const sp = (prefix_policy.Speller{
        .ctx = &dummy_ctx,
        .is_special = TestSpeller.isSpecial,
        .decode = TestSpeller.decode,
    }).withExtraSpecials(&extras);

    var disk: TestDisk = .{};
    defer disk.deinit(a);
    var hc: TestCache = .{ .allocator = a, .disk = &disk };
    defer hc.deinit();
    TestBridge.active_cache = &hc;
    defer TestBridge.active_cache = null;

    // Seat 0 holds Turn 1's respelled text-only Live record (160 tokens, with '.', '\n', '\n' at 40..43
    // and a checkpoint at 128).
    var seats = [_]TestSeat{
        .{ .held = false, .used = 1, .turn = .{ .asked = 160, .landed = 0 }, .req = .{ .pos = 160, .epoch = 1, .version = 2 } },
    };
    var m: TestModel = .{ .serves_seats = true, .seats = &seats };

    var turn1: [160]u32 = undefined;
    for (&turn1, 0..) |*t, k| t.* = @intCast('a' + (k % 26));
    turn1[0] = 256;
    turn1[39] = 256;
    turn1[40] = '.';
    turn1[41] = '\n';
    turn1[42] = '\n';
    turn1[159] = 257;

    try hc.lives.recs[0].tokens.appendSlice(a, &turn1);
    try hc.lives.recs[0].points.append(a, .{ .pos = 128 });
    hc.lives.recs[0].has_tools = false;
    hc.lives.recs[0].quant = .dense;
    hc.lives.recs[0].vision_key = 0;
    hc.lives.recs[0].media_start = null;
    hc.lives.recs[0].epoch = 1;
    hc.lives.recs[0].version = 2;
    hc.lives.recs[0].ready = true;

    // Turn 2 arrives with an un-respelled pre-image prompt (158 tokens: `merged` at 40 instead of '.', '\n', '\n')
    // followed by 4 image placeholders at index 158..162 and a trailing text token.
    var turn2_raw: [163]u32 = undefined;
    @memcpy(turn2_raw[0..40], turn1[0..40]);
    turn2_raw[40] = merged;
    @memcpy(turn2_raw[41..158], turn1[43..160]);
    turn2_raw[158] = img_tok;
    turn2_raw[159] = img_tok;
    turn2_raw[160] = img_tok;
    turn2_raw[161] = img_tok;
    turn2_raw[162] = 'z';
    const raw_chain = [_]prefix_policy.MediaSpan{.{ .start = 158, .len = 4, .key = k_img1 }};

    // 1. Before respelling (#640 failure mode): Turn 2 diverges at index 40 < checkpoint 128 -> reach == 0!
    const raw_cap = prefix_policy.mediaShareLimit(0, null, k_img1, 158, &raw_chain).?;
    try testing.expectEqual(@as(usize, 158), raw_cap);
    var views: [arch_seats.max]arch_seats.View = undefined;
    const raw_views = Ctrl.seatViews(&hc, &m, .dense, &turn2_raw, false, .{ .cap = raw_cap }, &views);
    try testing.expectEqual(@as(usize, 0), raw_views[0].reach);

    // 2. After segment-aware respelling against Seat 0's liveRecord: pre-image text aligns (158 -> 160),
    //    media boundary shifts to 160, seatViews reports reach == 160 > 0, and seatRequest reuses Seat 0
    //    with ZERO flushes (no "another conversation takes the seat" eviction).
    const OutRecord = struct {
        tokens: []const u32,
        has_tools: bool,
        quant: kv_quant.KVQuantConfig,
        vision_key: u64,
        media_start: ?usize,
        ready: bool,
    };
    const rec0 = Ctrl.liveRecord(OutRecord, &hc.lives, 0) orelse return error.TestExpectedLiveRecord;
    var scratch: prefix_policy.RespellScratch = .{};
    defer scratch.deinit(a);
    const matched = try prefix_policy.respellMatchSegmented(a, &turn2_raw, 158, rec0.tokens, rec0.tokens.len, &raw_chain, sp, &scratch);
    try testing.expect(matched.changed);
    try testing.expectEqual(@as(usize, 158), matched.prompt);
    try testing.expectEqual(@as(usize, 160), matched.record);
    const spliced = try prefix_policy.respelledWithSpans(a, &turn2_raw, rec0.tokens, matched, &raw_chain, scratch.candStarts(matched.matched_spans));
    defer spliced.deinit(a);
    try testing.expectEqual(@as(usize, 165), spliced.tokens.len);
    try testing.expectEqual(prefix_policy.MediaSpan{ .start = 160, .len = 4, .key = k_img1 }, spliced.spans[0]);

    const respelled_cap = prefix_policy.mediaShareLimit(rec0.vision_key, rec0.media_start, k_img1, spliced.spans[0].start, spliced.spans).?;
    try testing.expectEqual(@as(usize, 160), respelled_cap);
    const hit_views = Ctrl.seatViews(&hc, &m, .dense, spliced.tokens, false, .{ .cap = respelled_cap }, &views);
    try testing.expectEqual(@as(usize, 160), hit_views[0].reach);

    var req2: TestRequest = .{};
    Ctrl.seatRequest(&hc, &m, &req2, .dense, spliced.tokens, false, .{ .cap = respelled_cap }, 4206);
    try testing.expectEqual(@as(?usize, 0), req2.seat);
    try testing.expectEqual(@as(usize, 160), req2.pending_turn.landed);
    try testing.expectEqual(@as(usize, 0), disk.flushes);
}

test "a new request takes the seat its prompt continues, else an empty one, else the least recently used, never a held one" {
    const t = std.testing;
    try t.expectEqual(@as(?usize, 2), take(&.{
        .{ .parked = true, .reach = 40, .used = 9 },
        .{},
        .{ .parked = true, .reach = 900, .used = 3 },
        .{ .held = true, .parked = true, .reach = 5000, .used = 11 },
    }));
    try t.expectEqual(@as(?usize, 1), take(&.{ .{ .parked = true, .reach = 64, .used = 2 }, .{ .parked = true, .reach = 64, .used = 7 } }));
    try t.expectEqual(@as(?usize, 1), take(&.{ .{ .parked = true, .used = 1 }, .{ .used = 8 }, .{ .parked = true, .used = 4 } }));
    try t.expectEqual(@as(?usize, 2), take(&.{ .{ .parked = true, .used = 6 }, .{ .held = true, .used = 1 }, .{ .parked = true, .used = 4 } }));
    try t.expectEqual(@as(?usize, null), take(&.{ .{ .held = true }, .{ .held = true, .parked = true } }));
    try t.expectEqual(@as(?usize, null), take(&.{}));
}

test "a prompt is a seat's own from where its last request landed, or from that request's own prompt-end point" {
    const t = std.testing;
    const fresh: Turn = .{ .asked = 600 };
    try t.expectEqual(@as(usize, 580), fresh.ownFrom(580));
    try t.expectEqual(@as(usize, 599), fresh.ownFrom(null));
    try t.expectEqual(@as(usize, 604), (Turn{ .asked = 640, .landed = 604 }).ownFrom(630));
    try t.expectEqual(@as(usize, 0), (Turn{}).ownFrom(null));
}

test "admission releases parked seats least recently used first, and the waiting prompt's own conversation last" {
    const t = std.testing;
    const views = [_]View{
        .{ .parked = true, .used = 5 },
        .{ .held = true, .parked = true, .used = 1 },
        .{ .parked = true, .used = 2 },
        .{ .used = 0 },
    };
    try t.expectEqual(@as(?usize, 2), release(&views, null));
    try t.expectEqual(@as(?usize, 0), release(&views, 2));
    try t.expectEqual(@as(?usize, 2), release(&.{ .{ .held = true, .parked = true }, .{}, .{ .parked = true, .used = 2 } }, 2));
    try t.expectEqual(@as(?usize, null), release(&.{ .{}, .{ .held = true, .parked = true } }, null));
    try t.expectEqual(@as(?usize, null), release(&.{ .{}, .{ .held = true, .parked = true } }, 1));
}

test "Seat/Lent/swapTake/swapPark/ScopedOptBool preserve logits pins, borrow restoration, and parked predicates" {
    const t = std.testing;
    const Fixtures = struct {
        const MockModel = struct {
            bound: ?*MockReq = null,
            own_lent: bool = false,
            serves_multi: bool = true,
            seat_clock: u64 = 0,
            rows_lm_head_nax: ?bool = null,
            seats: [2]Seat(MockReq) = .{ .{ .req = .{ .seat = 0 } }, .{ .req = .{ .seat = 1 } } },
        };
        const MockReq = struct {
            model: ?*MockModel = null,
            seat: ?u8 = null,
            pos: usize = 0,
            reach: usize = 0,
            pending_turn: Turn = .{},
            logits_fixed: [2]?u32 = .{ null, null },
            logits_turn: u1 = 0,
            fn reset(self: *@This()) void {
                self.pos = 0;
            }
        };
    };
    const MockModel = Fixtures.MockModel;
    const MockReq = Fixtures.MockReq;

    var m: MockModel = .{};
    try t.expect(!isLent(m.serves_multi, m.bound != null, m.own_lent));
    try t.expect(!keepsRecord(MockReq, m.serves_multi, m.bound));
    try t.expect(isParked(MockReq, &m.seats, &m.seats[0].req));

    var r1: MockReq = .{ .logits_fixed = .{ 11, 12 }, .logits_turn = 1 };
    m.seats[0].req.pos = 7;
    m.seats[0].req.reach = 99;
    swapTake(MockReq, MockModel, u32, &m.seats, &m.seat_clock, m.bound, &m, &r1, 0);
    try t.expectEqual(@as(usize, 7), r1.pos);
    try t.expectEqual(@as(usize, 0), r1.reach);
    try t.expectEqual(@as(?u8, 0), r1.seat);
    try t.expectEqual([2]?u32{ 11, 12 }, r1.logits_fixed);
    try t.expectEqual(@as(u1, 1), r1.logits_turn);
    try t.expectEqual(@as(?*MockReq, &r1), m.seats[0].holder);
    try t.expect(!isParked(MockReq, &m.seats, &r1));

    const l1 = Lent(MockReq).lend(&m.bound, &m.own_lent, &m.serves_multi, &r1);
    try t.expect(isLent(m.serves_multi, m.bound != null, m.own_lent));
    try t.expect(keepsRecord(MockReq, m.serves_multi, m.bound));
    {
        const l2 = Lent(MockReq).lendOwn(&m.bound, &m.own_lent, &m.serves_multi);
        try t.expect(m.bound == null and m.own_lent);
        try t.expect(isLent(m.serves_multi, m.bound != null, m.own_lent));
        l2.endForward();
    }
    try t.expectEqual(@as(?*MockReq, &r1), m.bound);
    try t.expect(!m.own_lent);
    l1.end();
    try t.expect(m.bound == null and !m.own_lent);

    r1.pos = 15;
    swapPark(MockReq, u32, &m.seats, &m.seat_clock, &m.bound, &r1);
    try t.expectEqual(@as(?u8, null), r1.seat);
    try t.expectEqual(@as(usize, 0), r1.pos);
    try t.expectEqual([2]?u32{ 11, 12 }, r1.logits_fixed);
    try t.expectEqual(@as(usize, 15), m.seats[0].req.pos);
    try t.expectEqual(@as(?*MockReq, null), m.seats[0].holder);

    drop(MockReq, &m.seats, 0);
    try t.expectEqual(@as(usize, 0), m.seats[0].req.pos);

    m.seats[1] = .{};
    var r2: MockReq = .{};
    swapTake(MockReq, MockModel, u32, &m.seats, &m.seat_clock, m.bound, &m, &r2, 1);
    try t.expectEqual(@as(?u8, 1), r2.seat);
    try t.expectEqual(@as(?u8, 1), m.seats[1].req.seat);
    try t.expect(isParked(MockReq, &m.seats, &m.seats[1].req));
    swapPark(MockReq, u32, &m.seats, &m.seat_clock, &m.bound, &r2);
    try t.expectEqual(@as(?u8, null), r2.seat);
    try t.expectEqual(@as(?u8, 1), m.seats[1].req.seat);

    const g = ScopedOptBool.push(&m.rows_lm_head_nax, true);
    try t.expectEqual(@as(?bool, true), m.rows_lm_head_nax);
    g.end();
    try t.expectEqual(@as(?bool, null), m.rows_lm_head_nax);
}
