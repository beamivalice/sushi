//! Small helpers around `std.Io.Timestamp` to ease the Zig 0.15 -> 0.16 migration.
//!
//! In 0.16 the legacy `std.time.Timer`, `std.time.timestamp()`, and
//! `std.time.milliTimestamp()` are gone — all clocks live under `std.Io` and
//! require an `Io` parameter. These helpers wrap those calls so the rest of the
//! codebase reads naturally.

const std = @import("std");
const builtin = @import("builtin");
const expectError = @import("test_expect.zig").expectError;
const shared_cell = @import("shared_cell.zig");

/// Rebinds `io` onto this compile unit's own `std.Io.Threaded` vtable when `-Dunits=true`.
///
/// Under `-Dunits`, every `.o` unit assigns its own `u16` error IDs to `anyerror` values, and a
/// `std.Io` vtable returns the error numbers of the unit that built it. Calling `local(io)` at
/// cross-unit entrypoints (including inside `host.o`, which has no `sushi_unit` decl) guarantees
/// I/O errors (`FileNotFound`, `NotDir`, etc.) match this unit's error table.
pub inline fn local(io: std.Io) std.Io {
    return localIf(comptime unitsEnabled(), io);
}

/// Conditional `rebindThreaded(io)` gated on a comptime `enabled` flag. Used by `local(io)` and
/// directly tested so unit tests exercise the `units_enabled == true` rebinding path.
pub inline fn localIf(comptime enabled: bool, io: std.Io) std.Io {
    if (comptime !enabled) return io;
    return rebindThreaded(io);
}

/// True when the active root is compiled under `-Dunits=true` (including `-Dunits=true` test binaries).
pub fn unitsEnabled() bool {
    const root = @import("root");
    if (@hasDecl(root, "sushi_test_units")) return true;
    if (builtin.is_test) return false;
    if (@hasDecl(root, "unit_split")) return root.unit_split.units_enabled;
    return @hasDecl(root, "sushi_unit");
}

/// Unconditionally rebinds a `std.Io.Threaded`-backed `std.Io` onto this compile unit's vtable.
/// Used by `local(io)` inside consumer units and directly by unit tests.
pub inline fn rebindThreaded(io: std.Io) std.Io {
    const userdata = io.userdata orelse return io;
    const t: *std.Io.Threaded = @ptrCast(@alignCast(userdata));
    return t.io();
}

extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;
const QOS_CLASS_BACKGROUND: u32 = 0x09;

/// Places the calling thread in macOS `QOS_CLASS_BACKGROUND` so periodic telemetry and
/// housekeeping timers stay on efficiency/medium cores instead of waking the high-voltage Super cluster.
pub fn setBackgroundThreadQos() void {
    if (comptime builtin.os.tag == .macos) {
        _ = pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
    }
}

/// 64-byte/iteration SIMD copy (`4 x @Vector(16, u8)`) for non-overlapping bulk copies.
/// Avoids Zig's 16-byte/iteration `compiler_rt._memcpy` loop on hot bounce/cache copies.
pub inline fn fastCopy(noalias dst: []u8, noalias src: []const u8) void {
    std.debug.assert(dst.len == src.len);
    const n = dst.len;
    const V16 = @Vector(16, u8);
    var i: usize = 0;
    const d = dst.ptr;
    const s = src.ptr;
    while (i + 64 <= n) : (i += 64) {
        const v0: V16 = @as(*align(1) const V16, @ptrCast(s + i)).*;
        const v1: V16 = @as(*align(1) const V16, @ptrCast(s + i + 16)).*;
        const v2: V16 = @as(*align(1) const V16, @ptrCast(s + i + 32)).*;
        const v3: V16 = @as(*align(1) const V16, @ptrCast(s + i + 48)).*;
        @as(*align(1) V16, @ptrCast(d + i)).* = v0;
        @as(*align(1) V16, @ptrCast(d + i + 16)).* = v1;
        @as(*align(1) V16, @ptrCast(d + i + 32)).* = v2;
        @as(*align(1) V16, @ptrCast(d + i + 48)).* = v3;
    }
    while (i + 16 <= n) : (i += 16) {
        @as(*align(1) V16, @ptrCast(d + i)).* = @as(*align(1) const V16, @ptrCast(s + i)).*;
    }
    while (i < n) : (i += 1) {
        d[i] = s[i];
    }
}

/// Seconds since the Unix epoch (wall-clock).
pub fn nowSecs(io: std.Io) i64 {
    return std.Io.Timestamp.now(io, .real).toSeconds();
}

/// Milliseconds since the Unix epoch (wall-clock).
pub fn nowMs(io: std.Io) i64 {
    return std.Io.Timestamp.now(io, .real).toMilliseconds();
}

/// Milliseconds on the MONOTONIC `boot` clock (arbitrary epoch — only
/// differences are meaningful). Use for deadlines/intervals, never for
/// timestamps a client sees: an NTP step or a manual clock change must not be
/// able to stall (or spam) a timer. `.boot` counts across pmset sleep, so a
/// deadline that expired while the lid was shut fires immediately on wake.
pub fn nowMsMonotonic(io: std.Io) i64 {
    return std.Io.Timestamp.now(io, .boot).toMilliseconds();
}

/// Drop-in replacement for `std.time.Timer` — uses the `boot` clock, which
/// counts wall-time across pmset sleep (vs `.awake`, which stops during
/// suspend). Important for long-running stopwatches that span a lid close.
/// Resolution is set by the `Io` implementation.
pub const Stopwatch = struct {
    io: std.Io,
    started_at: std.Io.Timestamp,

    pub fn init(io: std.Io) Stopwatch {
        return .{ .io = io, .started_at = std.Io.Timestamp.now(io, .boot) };
    }

    /// Nanoseconds since `init` (or last `reset`).
    pub fn read(s: Stopwatch) u64 {
        return @intCast(s.started_at.untilNow(s.io, .boot).nanoseconds);
    }

    /// Reset the start point to "now".
    pub fn reset(s: *Stopwatch) void {
        s.started_at = std.Io.Timestamp.now(s.io, .boot);
    }
};

/// Clock ties and rollback must not alias independent response envelopes.
pub fn nextCompletionId(counter: *std.atomic.Value(i64), now_ms: i64) i64 {
    var previous = counter.load(.monotonic);
    while (true) {
        const next = @max(now_ms, previous + 1);
        previous = counter.cmpxchgWeak(previous, next, .monotonic, .monotonic) orelse return next;
    }
}

pub const call_id_seq_cell = shared_cell.SharedOwned(.shared_cells, std.atomic.Value(u64), "io_util_call_id_seq", .init(0));

/// A tool call's id, `<prefix>_<16 random hex digits>_<per-process count>`: unique across the requests running
/// together, and across restarts, where a clock tick (the id's old part) repeats. The one maker of every surface's call id.
pub fn callId(io: std.Io, allocator: std.mem.Allocator, prefix: []const u8) std.mem.Allocator.Error![]u8 {
    var random: [8]u8 = undefined;
    io.random(&random);
    const seq = call_id_seq_cell.get().fetchAdd(1, .monotonic);
    return std.fmt.allocPrint(allocator, "{s}_{x:0>16}_{x}", .{ prefix, std.mem.readInt(u64, &random, .little), seq });
}

/// Diagnostic switches are off for empty values and values beginning with `0`.
pub fn diagEnvValueOn(raw: ?[*:0]const u8) bool {
    const v = raw orelse return false;
    return v[0] != 0 and v[0] != '0';
}

/// Pure core of `homeDir`: returns the non-empty slice from `raw`, or null when unset/empty.
/// Never falls back to a shared world-writable directory such as `/tmp`.
pub fn homeDirFrom(raw: ?[*:0]const u8) ?[]const u8 {
    const ptr = raw orelse return null;
    const s = std.mem.span(ptr);
    return if (s.len > 0) s else null;
}

pub const FolderError = std.Io.Dir.OpenError || std.Io.File.RealPathError;

/// Why a folder will not open, by name. On macOS, EPERM is the privacy control that guards external drives and
/// protected folders per app; EACCES is the folder's own owner and mode.
pub fn folderOpenRefusal(err: FolderError) error{Canceled}![]const u8 {
    return switch (err) {
        error.Canceled => error.Canceled,
        error.FileNotFound => "no such folder",
        error.NotDir => "not a folder",
        error.PermissionDenied => "no permission to read this folder: macOS privacy settings keep it from sushi; allow the app that runs sushi in System Settings → Privacy & Security → Files and Folders (Removable Volumes for an external drive) or Full Disk Access",
        error.AccessDenied => "no permission to read this folder: its permissions do not let this user open it",
        inline else => |e| "cannot open this folder: " ++ @errorName(e),
    };
}

/// Returns `$HOME` when set and non-empty, or null when unset/empty.
pub fn homeDir() ?[]const u8 {
    return homeDirFrom(std.c.getenv("HOME"));
}

/// Returns `$HOME` or `error.HomeNotSet`.
pub fn requireHomeDir() error{HomeNotSet}![]const u8 {
    return homeDir() orelse error.HomeNotSet;
}

pub fn diagEnvOn(name: [*:0]const u8) bool {
    return diagEnvValueOn(std.c.getenv(name));
}
/// Cache the effective switch once.
pub fn diagEnvOnCached(cache: *?bool, name: [*:0]const u8) bool {
    if (cache.*) |v| return v;
    const v = diagEnvOn(name);
    cache.* = v;
    return v;
}

/// Computes `base + delta` as a POSIX `off_t`, returning null on `u64` or `off_t` overflow.
pub fn checkedOffT(base: u64, delta: u64) ?std.c.off_t {
    const sum = std.math.add(u64, base, delta) catch return null;
    return std.math.cast(std.c.off_t, sum);
}

/// macOS rejects single `pread` counts > `INT_MAX`; chunk at 256 MiB.
pub const max_pread_bytes: usize = 256 << 20;

/// Reads exactly `dst.len` bytes at `offset`, retrying an interrupted read.
pub fn readExact(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    if (dst.len == 0) return;
    _ = checkedOffT(offset, dst.len) orelse return error.FillReadFailed;
    var done: usize = 0;
    while (done < dst.len) {
        const off = checkedOffT(offset, done) orelse return error.FillReadFailed;
        const take = @min(dst.len - done, max_pread_bytes);
        const got = std.c.pread(fd, dst[done..].ptr, take, off);
        if (got < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.FillReadFailed;
        }
        if (got == 0) return error.FillShortRead;
        done += @intCast(got);
    }
}

const IdBatch = struct {
    ids: [2000][]u8 = undefined,
    made: usize = 0,

    fn run(self: *IdBatch, prefix: []const u8) void {
        for (&self.ids) |*slot| {
            slot.* = callId(std.testing.io, std.testing.allocator, prefix) catch return;
            self.made += 1;
        }
    }
};

/// Makes the directory `path` and its missing parents. Unlike `std.Io.Dir.createDirPath`, which refuses a path whose last
/// component is a symlink (`NotDir`), it takes one that leads to a directory as made: a user's `~/.sushi` or cache
/// folder linked to another volume. A dangling link or a file there is still `NotDir`.
pub fn makeDirPath(io: std.Io, path: []const u8) !void {
    std.Io.Dir.cwd().createDirPath(io, path) catch |e| switch (e) {
        error.NotDir => {
            // Opening follows the link: only a folder at its end makes the path.
            var dir = std.Io.Dir.cwd().openDir(io, path, .{}) catch return e;
            dir.close(io);
        },
        else => return e,
    };
}

test "tool call ids made by concurrent requests, in the same millisecond or not, never repeat" {
    var a: IdBatch = .{};
    var b: IdBatch = .{};
    const ta = try std.Thread.spawn(.{}, IdBatch.run, .{ &a, "call" });
    const tb = try std.Thread.spawn(.{}, IdBatch.run, .{ &b, "call" });
    ta.join();
    tb.join();
    defer for ([_]*IdBatch{ &a, &b }) |batch| for (batch.ids[0..batch.made]) |id| std.testing.allocator.free(id);
    try std.testing.expectEqual(a.ids.len, a.made);
    try std.testing.expectEqual(b.ids.len, b.made);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(std.testing.allocator);
    for ([_]*IdBatch{ &a, &b }) |batch| for (batch.ids) |id| {
        try std.testing.expect(std.mem.startsWith(u8, id, "call_"));
        const entry = try seen.getOrPut(std.testing.allocator, id);
        if (entry.found_existing) {
            std.debug.print("tool call id made twice: {s}\n", .{id});
            return error.ToolCallIdRepeated;
        }
    };
}

test "makeDirPath takes a path whose last component links to a directory as made, and refuses a dangling link or a file" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    try tmp.dir.createDirPath(io, "volume/cache");
    try tmp.dir.symLink(io, "volume/cache", "linked", .{ .is_directory = true });
    try tmp.dir.symLink(io, "volume/gone", "dangling", .{ .is_directory = true });
    try tmp.dir.writeFile(io, .{ .sub_path = "file", .data = "" });
    var p: [std.fs.max_path_bytes]u8 = undefined;
    try makeDirPath(io, try std.fmt.bufPrint(&p, "{s}/linked", .{root}));
    try makeDirPath(io, try std.fmt.bufPrint(&p, "{s}/linked/fp/e1", .{root}));
    var made = try tmp.dir.openDir(io, "volume/cache/fp/e1", .{});
    made.close(io);
    try expectError(error.NotDir, makeDirPath(io, try std.fmt.bufPrint(&p, "{s}/dangling", .{root})));
    try expectError(error.NotDir, makeDirPath(io, try std.fmt.bufPrint(&p, "{s}/file", .{root})));
}

test "checkedOffT and readExact reject u64 and off_t overflows without panicking" {
    const t = std.testing;
    const max_off: u64 = @intCast(std.math.maxInt(std.c.off_t));
    try t.expectEqual(@as(?std.c.off_t, 12), checkedOffT(4, 8));
    try t.expectEqual(@as(?std.c.off_t, std.math.maxInt(std.c.off_t)), checkedOffT(max_off, 0));
    try t.expectEqual(@as(?std.c.off_t, null), checkedOffT(max_off, 1));
    try t.expectEqual(@as(?std.c.off_t, null), checkedOffT(max_off - 1, 2));
    try t.expectEqual(@as(?std.c.off_t, null), checkedOffT(std.math.maxInt(u64) - 4, 8));

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "small.bin", .data = "abcdefgh" });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(t.io, &pbuf)];
    const path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/small.bin", .{root}, 0);
    defer t.allocator.free(path);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try t.expect(fd >= 0);
    defer _ = std.c.close(fd);

    var dst: [16]u8 = undefined;
    try readExact(fd, dst[0..0], max_off);
    try expectError(error.FillReadFailed, readExact(fd, dst[0..2], max_off - 1));
    try expectError(error.FillReadFailed, readExact(fd, &dst, std.math.maxInt(u64) - 4));
    try expectError(error.FillReadFailed, readExact(fd, &dst, max_off));
    try expectError(error.FillReadFailed, readExact(fd, &dst, max_off - 4));
    try expectError(error.FillShortRead, readExact(fd, &dst, 0));
}

test "M-09: homeDirFrom returns null on unset or empty HOME instead of /tmp" {
    try std.testing.expectEqual(@as(?[]const u8, null), homeDirFrom(null));
    try std.testing.expectEqual(@as(?[]const u8, null), homeDirFrom(""));
    try std.testing.expectEqualStrings("/var/empty", homeDirFrom("/var/empty").?);
}

test "fastCopy matches @memcpy across unaligned sizes 0..515" {
    var src_buf: [520]u8 = undefined;
    var dst_buf: [520]u8 = undefined;
    for (&src_buf, 0..) |*b, i| b.* = @truncate(i *% 37 +% 13);
    for ([_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 513 }) |n| {
        @memset(&dst_buf, 0xAA);
        fastCopy(dst_buf[1 .. 1 + n], src_buf[3 .. 3 + n]);
        try std.testing.expectEqualSlices(u8, src_buf[3 .. 3 + n], dst_buf[1 .. 1 + n]);
        try std.testing.expectEqual(@as(u8, 0xAA), dst_buf[0]);
        try std.testing.expectEqual(@as(u8, 0xAA), dst_buf[1 + n]);
    }
}

test "io_util.local and rebindThreaded preserve Threaded Io functionality and error table" {
    const io = std.testing.io;
    const rebound_local = local(io);
    const rebound_explicit = rebindThreaded(io);

    // Same backing Threaded userdata, valid local vtable.
    try std.testing.expectEqual(io.userdata, rebound_local.userdata);
    try std.testing.expectEqual(io.userdata, rebound_explicit.userdata);
    try std.testing.expectEqual(io.vtable, rebound_explicit.vtable);

    // Clocks and filesystem error semantics work through the rebound Io.
    try std.testing.expect(nowMsMonotonic(rebound_explicit) >= 0);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try expectError(error.FileNotFound, tmp.dir.openFile(rebound_explicit, "definitely_missing_file", .{}));

    // Also works on global_single_threaded.
    const g_io = std.Io.Threaded.global_single_threaded.io();
    const g_rebound = rebindThreaded(g_io);
    try std.testing.expectEqual(g_io.userdata, g_rebound.userdata);
    try std.testing.expect(nowMsMonotonic(g_rebound) >= 0);

    // Simulate a foreign `.o` unit's `std.Io` vtable backed by a real `std.Io.Threaded` userdata:
    // `localIf(true, ...)` MUST rebind onto this unit's vtable, while `localIf(false, ...)` leaves it untouched.
    var foreign_vtable: std.Io.VTable = io.vtable.*;
    const foreign_io: std.Io = .{ .userdata = io.userdata, .vtable = &foreign_vtable };
    try std.testing.expect(foreign_io.vtable != io.vtable);
    const not_rebound = localIf(false, foreign_io);
    try std.testing.expectEqual(@as(*const std.Io.VTable, &foreign_vtable), not_rebound.vtable);
    const rebound_units = localIf(true, foreign_io);
    try std.testing.expectEqual(io.userdata, rebound_units.userdata);
    try std.testing.expectEqual(io.vtable, rebound_units.vtable);
    try std.testing.expect(rebound_units.vtable != &foreign_vtable);
    try expectError(error.FileNotFound, tmp.dir.openFile(rebound_units, "definitely_missing_file", .{}));
}
