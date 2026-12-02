//! Seats: the conversations a load keeps live between their turns. A load that runs several requests at once fixes
//! `max_concurrent` of them at load, each the state its last request left and the record the next turn is matched
//! against. The arch owns both (its model's seats, its prefix module's records) and asks here which seat a new request
//! takes, whether a prompt is a seat's own conversation, and which seat admission releases first. Pure: host tier.
const std = @import("std");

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
        const b = views[best orelse {
            best = i;
            continue;
        }];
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

test "a new request takes the seat its prompt continues, else an empty one, else the least recently used, never a held one" {
    const t = std.testing;
    // The conversation it continues furthest wins over an empty seat and over a newer conversation.
    try t.expectEqual(@as(?usize, 2), take(&.{
        .{ .parked = true, .reach = 40, .used = 9 },
        .{},
        .{ .parked = true, .reach = 900, .used = 3 },
        .{ .held = true, .parked = true, .reach = 5000, .used = 11 },
    }));
    // Two seats that serve the same tokens (a forked conversation): the one used last.
    try t.expectEqual(@as(?usize, 1), take(&.{ .{ .parked = true, .reach = 64, .used = 2 }, .{ .parked = true, .reach = 64, .used = 7 } }));
    // No conversation of its own: a seat that parks nothing is taken before a parked one is given up.
    try t.expectEqual(@as(?usize, 1), take(&.{ .{ .parked = true, .used = 1 }, .{ .used = 8 }, .{ .parked = true, .used = 4 } }));
    // Every free seat parks another conversation: the least recently used gives way.
    try t.expectEqual(@as(?usize, 2), take(&.{ .{ .parked = true, .used = 6 }, .{ .held = true, .used = 1 }, .{ .parked = true, .used = 4 } }));
    // Running requests hold them all.
    try t.expectEqual(@as(?usize, null), take(&.{ .{ .held = true }, .{ .held = true, .parked = true } }));
    try t.expectEqual(@as(?usize, null), take(&.{}));
}

test "a prompt is a seat's own from where its last request landed, or from that request's own prompt-end point" {
    const t = std.testing;
    // The last request began the record with a 600-token prompt and left its end point at 580: a regenerate lands
    // there, and a conversation that shares the first 512 tokens does not reach it.
    const fresh: Turn = .{ .asked = 600 };
    try t.expectEqual(@as(usize, 580), fresh.ownFrom(580));
    // It left no point: only a prompt that repeats all of it is the conversation's.
    try t.expectEqual(@as(usize, 599), fresh.ownFrom(null));
    // The last request continued the conversation from 604: an edit of its message lands there again.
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
    // The prompt continues seat 2: the other parked seat goes first, and seat 2 only when it is the last.
    try t.expectEqual(@as(?usize, 0), release(&views, 2));
    try t.expectEqual(@as(?usize, 2), release(&.{ .{ .held = true, .parked = true }, .{}, .{ .parked = true, .used = 2 } }, 2));
    // Nothing parked, or only what a running request holds.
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

    // Default-initialized seat (without pre-populated `req.seat`) still tags both `r` and backing `seat.req` with `i`.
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
