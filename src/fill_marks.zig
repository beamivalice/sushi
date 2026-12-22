//! Host memory a fill is writing. A pass of the engine that reads any of it is refused at its commit: the GPU would
//! read bytes the host has not finished.
const std = @import("std");
const shared_cell = @import("shared_cell.zig");

const max_marks = 2048;
const State = struct {
    mu: std.Io.Mutex = .init,
    begin: [max_marks]usize = @splat(0),
    end: [max_marks]usize = @splat(0),
    count: usize = 0,
    live: std.atomic.Value(u32) = .init(0),
};
pub const state_cell = shared_cell.SharedOwned(.shared_cells, State, "fill_marks_state", .{});

/// Nonzero while any fill is in flight: the commit of a pass costs this one compare when none is.
pub inline fn liveCount() u32 {
    return state_cell.get().live.load(.acquire);
}

fn lock(st: *State) std.Io {
    const io = std.Io.Threaded.global_single_threaded.io();
    st.mu.lockUncancelable(io);
    return io;
}

/// A fill of `[base, base + len)` has begun. More marks than `max_marks` is a programming error, not a quiet drop.
pub fn add(base: usize, len: usize) void {
    const st = state_cell.get();
    const io = lock(st);
    defer st.mu.unlock(io);
    if (st.count == max_marks) @panic("fill_marks: too many fills in flight");
    st.begin[st.count] = base;
    st.end[st.count] = base + len;
    st.count += 1;
    _ = st.live.fetchAdd(1, .release);
}

/// The fill that began at `base` is over.
pub fn remove(base: usize) void {
    const st = state_cell.get();
    const io = lock(st);
    defer st.mu.unlock(io);
    for (0..st.count) |i| {
        if (st.begin[i] != base) continue;
        st.count -= 1;
        st.begin[i] = st.begin[st.count];
        st.end[i] = st.end[st.count];
        st.begin[st.count] = 0;
        st.end[st.count] = 0;
        _ = st.live.fetchSub(1, .release);
        return;
    }
}

/// The fills in flight, copied under the lock once so that a pass's binds are compared without it.
pub const Snapshot = struct {
    begin: [max_marks]usize = undefined,
    end: [max_marks]usize = undefined,
    n: usize = 0,

    pub fn meets(self: *const Snapshot, ptr: usize, len: usize) bool {
        return self.met(ptr, len) != null;
    }

    /// The first marked range that `len` bytes at `ptr` touch: its first byte and the one past its last.
    pub fn met(self: *const Snapshot, ptr: usize, len: usize) ?[2]usize {
        for (self.begin[0..self.n], self.end[0..self.n]) |b, e| if (ptr < e and b < ptr + len) return .{ b, e };
        return null;
    }
};

pub fn snapshot() Snapshot {
    const st = state_cell.get();
    const io = lock(st);
    defer st.mu.unlock(io);
    var out: Snapshot = .{};
    @memcpy(out.begin[0..st.count], st.begin[0..st.count]);
    @memcpy(out.end[0..st.count], st.end[0..st.count]);
    out.n = st.count;
    return out;
}

const testing = std.testing;

test "fill marks: a range meets a fill in flight only between its add and remove" {
    try testing.expect(!snapshot().meets(1000, 100));
    add(1000, 100);
    const held = snapshot();
    try testing.expect(held.meets(1050, 10));
    try testing.expect(held.meets(900, 101));
    try testing.expect(!held.meets(900, 100));
    try testing.expect(!held.meets(1100, 10));
    remove(1000);
    try testing.expect(!snapshot().meets(1050, 10));
    try testing.expectEqual(@as(u32, 0), liveCount());
}
