//! A test's wait for another thread to reach a point, bounded: one that outlives its limit fails naming what it
//! waited for, where a bare yield loop would hang the runner, which names no test. MLX-free: the host tier links it.
const std = @import("std");

pub const Bounded = struct {
    /// What the test waits for, as its failure says it.
    what: []const u8,
    /// A guard against a hang, never the wait's expected length: normal handshakes arrive in microseconds.
    limit_ms: u64 = 2_000,
    /// TEST-ONLY: the failure prints nothing, for the test of this type.
    silent: bool = false,
    deadline_ns: ?u64 = null,
    spins: u32 = 0,

    /// One turn of `while (not there yet) try wait.tick();`.
    /// Yields first (preserving sub-millisecond happy-path wakeups), then backs off to short sleeps (100 us, then 1 ms)
    /// so a slow or stuck wait never pegs a CPU core starving the thread it waits for.
    pub fn tick(w: *Bounded) error{TestWaitTimedOut}!void {
        const now = nowNs();
        const deadline = w.deadline_ns orelse blk: {
            w.deadline_ns = now +| (w.limit_ms *| std.time.ns_per_ms);
            break :blk w.deadline_ns.?;
        };
        if (now > deadline) {
            if (!w.silent) std.debug.print("waited {d} ms for {s}\n", .{ w.limit_ms, w.what });
            return error.TestWaitTimedOut;
        }
        if (w.spins < 64) {
            w.spins += 1;
            std.Thread.yield() catch {};
        } else if (w.spins < 128) {
            w.spins += 1;
            sleepNs(100_000);
        } else {
            sleepNs(1_000_000);
        }
    }
};

fn sleepNs(nsec: c_long) void {
    const req: std.c.timespec = .{ .sec = 0, .nsec = nsec };
    _ = std.c.nanosleep(&req, null);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

test "test wait: a wait the other thread ends returns, and one nothing ends fails at its limit" {
    var flag = std.atomic.Value(bool).init(false);
    const Setter = struct {
        fn run(f: *std.atomic.Value(bool)) void {
            f.store(true, .release);
        }
    };
    const t = try std.Thread.spawn(.{}, Setter.run, .{&flag});
    defer t.join();
    var met: Bounded = .{ .what = "the flag" };
    while (!flag.load(.acquire)) try met.tick();

    var never: Bounded = .{ .what = "nothing", .limit_ms = 5, .silent = true };
    const ended = while (true) never.tick() catch |e| break e;
    try std.testing.expectEqual(error.TestWaitTimedOut, ended);
}
