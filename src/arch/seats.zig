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
