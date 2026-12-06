//! `--parent-pid <pid>`: a host that runs sushi as a guest engine names its own pid, and sushi shuts down the way
//! SIGTERM does once that process is gone, so a crashed host cannot leave it holding GPU memory.

const std = @import("std");
const builtin = @import("builtin");
const log = @import("log.zig");

const pid_t = std.posix.pid_t;
const WaitResult = enum { exited, fallback };

pub fn parseArg(s: []const u8) error{InvalidParentPid}!pid_t {
    const pid = @import("flag_value.zig").parseDigits(pid_t, s) orelse return error.InvalidParentPid;
    if (pid <= 1) return error.InvalidParentPid;
    return pid;
}

pub const Watch = struct {
    pid: pid_t,
    /// The watched pid was our parent when the watch began: a reparent then proves it died even after its pid is
    /// reused by another process.
    was_parent: bool,

    pub fn init(pid: pid_t) Watch {
        return .{ .pid = pid, .was_parent = std.posix.getppid() == pid };
    }

    pub fn gone(w: Watch, exists: bool, ppid_now: pid_t) bool {
        if (!exists) return true;
        return w.was_parent and ppid_now != w.pid;
    }
};

/// A process owned by another user answers EPERM, which still means it exists.
pub fn processExists(pid: pid_t) bool {
    std.posix.kill(pid, @fromBackingInt(@intCast(0))) catch |err| return err != error.ProcessNotFound;
    return true;
}

/// Watches the parent on its own thread (kqueue EVFILT_PROC on macOS for 0 wakeups/s, 1 s poll fallback).
/// On the parent's exit it signals this whole process with SIGTERM: before the serve loop installs its
/// handler that ends a model load, after it the loop shuts down as for any SIGTERM.
pub fn start(pid: pid_t) !void {
    const t = try std.Thread.spawn(.{}, watchLoop, .{Watch.init(pid)});
    t.detach();
}

fn waitExitKqueue(w: Watch) WaitResult {
    if (comptime builtin.os.tag != .macos) {
        return .fallback;
    } else {
        const kq = std.c.kqueue();
        if (kq < 0) return .fallback;
        defer _ = std.c.close(kq);
        _ = std.posix.system.fcntl(kq, std.posix.F.SETFD, @as(usize, std.posix.FD_CLOEXEC));

        var change = [1]std.c.Kevent{.{
            .ident = @intCast(w.pid),
            .filter = std.c.EVFILT.PROC,
            .flags = std.c.EV.ADD | std.c.EV.ONESHOT,
            .fflags = std.c.NOTE.EXIT,
            .data = 0,
            .udata = 0,
        }};
        var out: [1]std.c.Kevent = undefined;
        const reg_zero = std.c.timespec{ .sec = 0, .nsec = 0 };
        while (true) {
            const rc = std.c.kevent(kq, &change, 1, &out, 0, &reg_zero);
            if (rc >= 0) break;
            switch (std.posix.errno(rc)) {
                .INTR => continue,
                .SRCH => return .exited,
                else => return .fallback,
            }
        }
        // Race guard: if our original parent exited and its pid was reused before registration, stop now.
        if (w.gone(processExists(w.pid), std.posix.getppid())) return .exited;

        while (true) {
            const rc = std.c.kevent(kq, &change, 0, &out, 1, null);
            if (rc > 0) return .exited;
            if (rc == 0) continue;
            switch (std.posix.errno(rc)) {
                .INTR => continue,
                else => return .fallback,
            }
        }
    }
}

fn watchLoop(w: Watch) void {
    if (waitExitKqueue(w) == .fallback) {
        const tick = std.c.timespec{ .sec = 1, .nsec = 0 };
        while (!w.gone(processExists(w.pid), std.posix.getppid())) {
            _ = std.c.nanosleep(&tick, null);
        }
    }
    log.info("[parent-pid] {d} is gone; shutting down\n", .{w.pid});
    std.posix.kill(std.c.getpid(), .TERM) catch {};
}

test "parent_watch: a pid that no longer exists is gone" {
    const w: Watch = .{ .pid = 4242, .was_parent = false };
    try std.testing.expect(w.gone(false, 1));
    try std.testing.expect(!w.gone(true, 1));
}

test "parent_watch: a watched parent that reparented us is gone even if its pid exists again" {
    const w: Watch = .{ .pid = 4242, .was_parent = true };
    try std.testing.expect(!w.gone(true, 4242));
    try std.testing.expect(w.gone(true, 1));
}

test "parent_watch: a watched non-parent is judged by existence alone" {
    const w: Watch = .{ .pid = 4242, .was_parent = false };
    try std.testing.expect(!w.gone(true, 1));
}

test "parent_watch: probes this process as alive and an impossible pid as gone" {
    try std.testing.expect(processExists(std.c.getpid()));
    try std.testing.expect(!processExists(std.math.maxInt(pid_t)));
    if (comptime builtin.os.tag == .macos) {
        try std.testing.expectEqual(WaitResult.exited, waitExitKqueue(.{ .pid = std.math.maxInt(pid_t), .was_parent = false }));
    }
}

test "parent_watch: the flag takes a pid above 1" {
    try std.testing.expectEqual(@as(pid_t, 4242), try parseArg("4242"));
    try std.testing.expectError(error.InvalidParentPid, parseArg("1"));
    try std.testing.expectError(error.InvalidParentPid, parseArg("0"));
    try std.testing.expectError(error.InvalidParentPid, parseArg("-7"));
    try std.testing.expectError(error.InvalidParentPid, parseArg("host"));
}
