//! Leveled logging with an optional persistent file sink.
//!
//! stderr is always written (the macOS app scrapes it into an in-memory
//! rolling buffer). When a file sink is open every emitted line is ALSO
//! appended to disk, so a server that ran hours ago can still be diagnosed —
//! the rolling buffer is gone the moment the app quits, and a crashed or
//! restarted server takes its whole history with it.
//!
//! The sink uses raw libc `write(2)` rather than `std.Io`: log calls come from
//! the accept loop, every connection thread and the inference thread, none of
//! which carry an `Io` handle. A mutex serializes writes + rotation; a failed
//! write is swallowed (logging must never take the server down).

const std = @import("std");
const builtin = @import("builtin");

pub const Level = enum {
    err,
    warn,
    info,
    debug,

    pub fn fromString(s: []const u8) ?Level {
        if (std.mem.eql(u8, s, "error")) return .err;
        if (std.mem.eql(u8, s, "warn")) return .warn;
        if (std.mem.eql(u8, s, "info")) return .info;
        if (std.mem.eql(u8, s, "debug")) return .debug;
        return null;
    }
};

var current_level: Level = .info;

pub fn setLevel(level: Level) void {
    current_level = level;
}

pub fn getLevel() Level {
    return current_level;
}

pub fn isDebug() bool {
    return @intFromEnum(current_level) >= @intFromEnum(Level.debug);
}

// ── File sink ──

/// Rotate to `<path>.1` once the live file passes this. Two files, so the
/// worst case on disk is bounded at 2x. `--log-level debug` on an agent
/// workload writes a few MB an hour, so this holds days of history.
pub const default_max_bytes: u64 = 32 * 1024 * 1024;

/// Longest single log line written to the sink. The biggest real line is the
/// debug raw-tool-parse dump (4 KB of model output plus a prefix); anything
/// past this is truncated with a visible marker so a clipped line can never be
/// mistaken for what the model actually emitted.
const line_buf_len = 16 * 1024;
const truncation_marker = "…[sushi: log line truncated]\n";

/// A pthread mutex, not `std.Io.Mutex`: locking the latter needs an `Io`
/// handle, and log calls arrive from threads that don't carry one.
var sink_mutex: std.c.pthread_mutex_t = .{};

fn lockSink() void {
    _ = std.c.pthread_mutex_lock(&sink_mutex);
}
fn unlockSink() void {
    _ = std.c.pthread_mutex_unlock(&sink_mutex);
}

var sink_fd: c_int = -1;
var sink_bytes: u64 = 0;
var sink_max_bytes: u64 = default_max_bytes;
var sink_path_buf: [1024]u8 = undefined;
var sink_path_len: usize = 0;
/// Read outside the mutex on every log call, so keep it atomic. When false the
/// sink costs one relaxed load and nothing else.
var sink_active: bool = false;
/// The monotonic time the process's first sink opened: a file line's stamp counts from it, across reopens.
var clock_origin_ms: ?u64 = null;
/// Does the sink's next byte start a line? Under `sink_mutex`.
var sink_line_start: bool = true;
/// Scratch buffer for timestamp-prefixed writes; held under `sink_mutex` so `writeToSink` stays off the stack.
var sink_scratch: [line_buf_len + 1024]u8 = undefined;
var clock_ms_for_test: ?u64 = null;

fn monotonicMs() u64 {
    if (builtin.is_test) if (clock_ms_for_test) |t| return t;
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ms_per_s + @as(u64, @intCast(t.nsec)) / std.time.ns_per_ms;
}

/// Build the default log path for a server listening on `port`:
/// `<home>/.sushi/logs/sushi-<port>.log`. Per-port so the app's server
/// and a test server never interleave into one file. Returns the slice written
/// into `buf`.
pub fn defaultLogPath(buf: []u8, home: []const u8, port: u16) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/.sushi/logs/sushi-{d}.log", .{ home, port });
}

/// Pure rotation policy: would appending `incoming` bytes push the live file
/// past its cap? An empty file never rotates, so a single line larger than the
/// cap is written rather than looping forever.
pub fn shouldRotate(current_bytes: u64, incoming: usize, max_bytes: u64) bool {
    if (max_bytes == 0) return false;
    if (current_bytes == 0) return false;
    return current_bytes + incoming > max_bytes;
}

fn openAppend(path_z: [*:0]const u8, truncate: bool) c_int {
    return std.c.open(path_z, .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .APPEND = !truncate,
        .TRUNC = truncate,
    }, @as(std.c.mode_t, 0o644));
}

/// `mkdir -p` for the directory holding `path`. Existing components (EEXIST)
/// are fine; a genuinely unwritable path surfaces later as OpenLogFileFailed.
fn makeParentDirs(path: []const u8) void {
    const last_slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return;
    var buf: [1024]u8 = undefined;
    var i: usize = 1; // skip a leading '/'
    while (i <= last_slash) : (i += 1) {
        if (i == last_slash or path[i] == '/') {
            @memcpy(buf[0..i], path[0..i]);
            buf[i] = 0;
            _ = std.c.mkdir(@ptrCast(&buf), @as(std.c.mode_t, 0o755));
        }
    }
}

/// Open (create/append) a log file, creating parent directories as needed.
/// `max_bytes` of 0 disables rotation. Errors are returned so the caller can
/// warn — a failure here is never fatal to the server.
pub fn openFile(path: []const u8, max_bytes: u64) !void {
    // Leave room for the rotated ".1" suffix and NUL terminator in `rotateLocked`'s 1024-byte stack buffer.
    if (path.len == 0 or path.len > sink_path_buf.len - 3) return error.InvalidLogPath;

    makeParentDirs(path);

    var path_z: [1024]u8 = undefined;
    @memcpy(path_z[0..path.len], path);
    path_z[path.len] = 0;

    const fd = openAppend(@ptrCast(&path_z), false);
    if (fd < 0) return error.OpenLogFileFailed;

    lockSink();
    defer unlockSink();
    if (sink_fd >= 0) _ = std.c.close(sink_fd);
    sink_fd = fd;
    if (clock_origin_ms == null) clock_origin_ms = monotonicMs();
    sink_line_start = true;
    sink_max_bytes = max_bytes;
    // Start the rotation counter at the file's current size.
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    sink_bytes = if (end > 0) @intCast(end) else 0;
    @memcpy(sink_path_buf[0..path.len], path);
    sink_path_len = path.len;
    @atomicStore(bool, &sink_active, true, .release);
}

pub fn closeFile() void {
    lockSink();
    defer unlockSink();
    @atomicStore(bool, &sink_active, false, .release);
    if (sink_fd >= 0) _ = std.c.close(sink_fd);
    sink_fd = -1;
    sink_bytes = 0;
    sink_path_len = 0;
}

/// Path of the live log file, or null when no sink is open.
pub fn filePath() ?[]const u8 {
    if (!@atomicLoad(bool, &sink_active, .acquire)) return null;
    return sink_path_buf[0..sink_path_len];
}

/// Caller holds `sink_mutex`.
fn rotateLocked() void {
    var live: [1024]u8 = undefined;
    var prev: [1024]u8 = undefined;
    if (sink_path_len == 0 or sink_path_len > prev.len - 3) return;
    @memcpy(live[0..sink_path_len], sink_path_buf[0..sink_path_len]);
    live[sink_path_len] = 0;
    @memcpy(prev[0..sink_path_len], sink_path_buf[0..sink_path_len]);
    @memcpy(prev[sink_path_len..][0..2], ".1");
    prev[sink_path_len + 2] = 0;

    if (sink_fd >= 0) _ = std.c.close(sink_fd);
    _ = std.c.rename(@ptrCast(&live), @ptrCast(&prev));
    sink_fd = openAppend(@ptrCast(&live), true);
    sink_bytes = 0;
    sink_line_start = true;
    if (sink_fd < 0) @atomicStore(bool, &sink_active, false, .release);
}

/// Caller holds `sink_mutex`.
fn appendLocked(bytes: []const u8) void {
    if (sink_fd < 0) return;
    if (shouldRotate(sink_bytes, bytes.len, sink_max_bytes)) rotateLocked();
    if (sink_fd < 0) return;

    var off: usize = 0;
    while (off < bytes.len) {
        const n = std.c.write(sink_fd, bytes.ptr + off, bytes.len - off);
        if (n <= 0) return; // ENOSPC / EIO: drop the line, never kill the server
        off += @intCast(n);
    }
    sink_bytes += bytes.len;
}

/// Appends `bytes` to the file, each line led by `S.mmm `: the monotonic time since the sink's clock started. Only
/// the file is stamped: stderr keeps a line as it was formatted, which tests and tools anchor on.
fn writeToSink(bytes: []const u8) void {
    if (bytes.len == 0) return;
    lockSink();
    defer unlockSink();
    if (sink_fd < 0) return;
    const ms = monotonicMs() -| (clock_origin_ms orelse 0);
    var stamp_buf: [32]u8 = undefined;
    const stamp = std.fmt.bufPrint(&stamp_buf, "{d}.{d:0>3} ", .{ ms / std.time.ms_per_s, ms % std.time.ms_per_s }) catch return;
    // Rotate before stamping so a fresh file after a partial line still starts with a timestamp.
    var needed: usize = bytes.len;
    var at_start = sink_line_start;
    for (bytes) |c| {
        if (at_start) needed += stamp.len;
        at_start = c == '\n';
    }
    if (shouldRotate(sink_bytes, needed, sink_max_bytes)) rotateLocked();
    if (sink_fd < 0) return;
    // One `write(2)` for a call's lines, so another thread's line cannot land between them.
    var n: usize = 0;
    var rest = bytes;
    while (rest.len > 0) {
        const line = rest[0 .. if (std.mem.indexOfScalar(u8, rest, '\n')) |i| i + 1 else rest.len];
        const lead = if (sink_line_start) stamp else "";
        if (n + lead.len + line.len > sink_scratch.len) {
            appendLocked(sink_scratch[0..n]);
            n = 0;
        }
        @memcpy(sink_scratch[n..][0..lead.len], lead);
        @memcpy(sink_scratch[n + lead.len ..][0..line.len], line);
        n += lead.len + line.len;
        sink_line_start = line[line.len - 1] == '\n';
        rest = rest[line.len..];
    }
    if (n > 0) appendLocked(sink_scratch[0..n]);
}

/// Server builds log to stderr; TEST builds do not.
///
/// A unit test that exercises a logging code path (the tool-call parse layer
/// alone emits hundreds of lines) sprays them into the suite's stderr, where
/// they do two kinds of damage: they bury the one line that matters when a test
/// actually fails, and Zig's build runner echoes any test stderr back tagged
/// with a `failed command: …/test --listen=-` line — which READS AS A FAILURE
/// even though the build exits 0 and every test passed. That false signal cost
/// real debugging time on both sides of a genuine CI break (2026-07-14). Test
/// failures themselves are unaffected: they surface through the test runner and
/// through each test's own `std.debug.print`, neither of which goes through here.
///
/// Flip it locally (see the file-sink test) when a test must assert on logging.
var stderr_enabled: bool = !builtin.is_test;

/// Env-gated live-test harnesses (generation runs driven through the test
/// binary) opt back into stderr logging: the phase/step lines ARE the
/// harness's observable output, and a profile run without them is blind.
pub fn enableStderr() void {
    stderr_enabled = true;
}

/// Only the format call is generic: each log call site instantiates a thunk, and the fan-out
/// below exists once instead of once per format string.
fn emit(comptime fmt: []const u8, args: anytype) void {
    const Args = @TypeOf(args);
    const thunk = struct {
        fn print(w: *std.Io.Writer, p: *const anyopaque) std.Io.Writer.Error!void {
            return w.print(fmt, @as(*const Args, @ptrCast(@alignCast(p))).*);
        }
    }.print;
    emitErased(thunk, &args);
}

/// Format once, fan out to stderr (as `std.debug.print` writes it) and (when open) the file.
fn emitErased(print: *const fn (*std.Io.Writer, *const anyopaque) std.Io.Writer.Error!void, args: *const anyopaque) void {
    if (stderr_enabled) {
        const io = std.Options.debug_io;
        const prev = io.swapCancelProtection(.blocked);
        defer _ = io.swapCancelProtection(prev);
        var stderr_buf: [64]u8 = undefined;
        const stderr = std.debug.lockStderr(&stderr_buf);
        defer std.debug.unlockStderr();
        print(&stderr.file_writer.interface, args) catch {};
    }
    if (!@atomicLoad(bool, &sink_active, .acquire)) return;

    var buf: [line_buf_len]u8 = undefined;
    // Format into everything but the marker's reserved tail, so an overlong
    // line stays ONE `write(2)` — two writes could interleave with another
    // thread's line between them.
    var w = std.Io.Writer.fixed(buf[0 .. buf.len - truncation_marker.len]);
    if (print(&w, args)) |_| {
        writeToSink(w.buffered());
    } else |_| {
        const kept = w.buffered().len;
        @memcpy(buf[kept..][0..truncation_marker.len], truncation_marker);
        writeToSink(buf[0 .. kept + truncation_marker.len]);
    }
}

pub fn info(comptime fmt: []const u8, args: anytype) void {
    if (@intFromEnum(current_level) >= @intFromEnum(Level.info)) {
        emit(fmt, args);
    }
}

pub fn warn(comptime fmt: []const u8, args: anytype) void {
    if (@intFromEnum(current_level) >= @intFromEnum(Level.warn)) {
        emit(fmt, args);
    }
}

pub const ANSI_YELLOW = "\x1b[33m";
pub const ANSI_RESET = "\x1b[0m";

/// PURE: format a warning line with ANSI yellow on a TTY, plain text otherwise.
pub fn formatYellowLine(buf: []u8, text: []const u8, tty: bool) []const u8 {
    if (tty) {
        return std.fmt.bufPrint(buf, ANSI_YELLOW ++ "{s}" ++ ANSI_RESET ++ "\n", .{text}) catch text;
    }
    return std.fmt.bufPrint(buf, "{s}\n", .{text}) catch text;
}

/// True when stderr (fd 2) is attached to a terminal.
pub fn stderrIsTty() bool {
    return std.c.isatty(std.posix.STDERR_FILENO) != 0;
}

/// Emit a warning at `warn` level: ANSI yellow on stderr when stderr is a TTY,
/// plain unescaped text when stderr is not a TTY and always plain text in the log file sink.
pub fn warnYellow(text: []const u8) void {
    if (!enabled(.warn)) return;
    if (stderr_enabled) {
        const io = std.Options.debug_io;
        const prev = io.swapCancelProtection(.blocked);
        defer _ = io.swapCancelProtection(prev);
        var stderr_buf: [64]u8 = undefined;
        const stderr = std.debug.lockStderr(&stderr_buf);
        defer std.debug.unlockStderr();
        const tty = stderrIsTty();
        if (tty) stderr.file_writer.interface.writeAll(ANSI_YELLOW) catch {};
        stderr.file_writer.interface.writeAll(text) catch {};
        if (tty) stderr.file_writer.interface.writeAll(ANSI_RESET) catch {};
        stderr.file_writer.interface.writeAll("\n") catch {};
    }
    if (!@atomicLoad(bool, &sink_active, .acquire)) return;
    var buf: [line_buf_len]u8 = undefined;
    var w = std.Io.Writer.fixed(buf[0 .. buf.len - truncation_marker.len]);
    if (w.print("{s}\n", .{text})) |_| {
        writeToSink(w.buffered());
    } else |_| {
        const kept = w.buffered().len;
        @memcpy(buf[kept..][0..truncation_marker.len], truncation_marker);
        writeToSink(buf[0 .. kept + truncation_marker.len]);
    }
}

pub fn err(comptime fmt: []const u8, args: anytype) void {
    if (@intFromEnum(current_level) >= @intFromEnum(Level.err)) {
        emit(fmt, args);
    }
}

pub fn debug(comptime fmt: []const u8, args: anytype) void {
    if (@intFromEnum(current_level) >= @intFromEnum(Level.debug)) {
        emit(fmt, args);
    }
}

/// Would a line at `level` be written? Ask first when the arguments are costly to build.
pub fn enabled(level: Level) bool {
    return @intFromEnum(current_level) >= @intFromEnum(level);
}

/// `info`/`debug`/`warn` with the level chosen at runtime.
pub fn atLevel(level: Level, comptime fmt: []const u8, args: anytype) void {
    if (enabled(level)) emit(fmt, args);
}

/// Appends `text` to `out[n..]` as one double-quoted, escaped literal of at most `cap` source bytes,
/// never cut inside a multi-byte sequence. Returns the new length; `n` when the literal does not fit.
pub fn appendQuoted(out: []u8, n: usize, text: []const u8, cap: usize) usize {
    var end = @min(text.len, cap);
    while (end > 0 and end < text.len and (text[end] & 0xC0) == 0x80) end -= 1;
    var w = n;
    if (w + 2 > out.len) return n;
    out[w] = '"';
    w += 1;
    for (text[0..end]) |c| {
        var one = [_]u8{if (c < 0x20) ' ' else c};
        const esc: []const u8 = switch (c) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            else => one[0..1],
        };
        if (w + esc.len + 1 > out.len) break;
        @memcpy(out[w..][0..esc.len], esc);
        w += esc.len;
    }
    out[w] = '"';
    return w + 1;
}

// ── Tests ──

const testing = std.testing;

test "Level.fromString valid levels" {
    try testing.expectEqual(Level.err, Level.fromString("error").?);
    try testing.expectEqual(Level.warn, Level.fromString("warn").?);
    try testing.expectEqual(Level.info, Level.fromString("info").?);
    try testing.expectEqual(Level.debug, Level.fromString("debug").?);
}

test "Level.fromString invalid returns null" {
    try testing.expect(Level.fromString("verbose") == null);
    try testing.expect(Level.fromString("") == null);
    try testing.expect(Level.fromString("INFO") == null);
}

test "Level ordering" {
    // err < warn < info < debug
    try testing.expect(@intFromEnum(Level.err) < @intFromEnum(Level.warn));
    try testing.expect(@intFromEnum(Level.warn) < @intFromEnum(Level.info));
    try testing.expect(@intFromEnum(Level.info) < @intFromEnum(Level.debug));
}

test "setLevel changes current level" {
    const original = current_level;
    defer setLevel(original); // restore

    setLevel(.debug);
    try testing.expectEqual(Level.debug, current_level);
    try testing.expect(isDebug());
    setLevel(.err);
    try testing.expectEqual(Level.err, current_level);
    try testing.expect(!isDebug());
}

test "defaultLogPath is per-port under ~/.sushi/logs" {
    var buf: [256]u8 = undefined;
    const p = try defaultLogPath(&buf, "/Users/x", 12345);
    try testing.expectEqualStrings("/Users/x/.sushi/logs/sushi-12345.log", p);
    // Per-port: the app's server and a test server never share a file.
    const q = try defaultLogPath(&buf, "/Users/x", 8098);
    try testing.expectEqualStrings("/Users/x/.sushi/logs/sushi-8098.log", q);
}

test "shouldRotate: caps growth, never loops on an oversized first line" {
    try testing.expect(!shouldRotate(0, 100, 1000)); // empty file: always accept
    try testing.expect(!shouldRotate(900, 100, 1000)); // exactly at the cap
    try testing.expect(shouldRotate(901, 100, 1000)); // one past
    try testing.expect(!shouldRotate(5000, 100, 0)); // 0 = rotation disabled
    // A single line larger than the whole cap is written to an empty file
    // rather than rotating forever.
    try testing.expect(!shouldRotate(0, 999_999, 1000));
}

// NOTE: the sink is a process-global singleton, so every assertion about it
// lives in ONE test — the build runner executes tests in parallel and two
// tests calling `openFile` would fight over `sink_fd`.
test "file sink: writes lines, honors level, survives reopen, rotates at the cap" {
    const dir = "/tmp/sushi-logtest";
    const path = dir ++ "/s.log";
    _ = std.c.mkdir(dir, @as(std.c.mode_t, 0o755));
    _ = std.c.unlink(path);
    _ = std.c.unlink(path ++ ".1");
    defer {
        closeFile();
        _ = std.c.unlink(path);
        _ = std.c.unlink(path ++ ".1");
    }

    const original = current_level;
    defer setLevel(original);
    setLevel(.info);
    const original_stderr = stderr_enabled;
    stderr_enabled = false; // this test drives info/debug for real
    defer stderr_enabled = original_stderr;

    // No sink yet -> nothing on disk, and filePath reports that.
    try testing.expect(filePath() == null);

    try openFile(path, 0); // rotation disabled
    try testing.expectEqualStrings(path, filePath().?);
    info("hello {d}\n", .{42});
    info("second line\n", .{});
    // Below the threshold: stderr and disk both stay quiet.
    debug("this must not reach disk\n", .{});
    closeFile();
    try testing.expect(filePath() == null);

    var buf: [4096]u8 = undefined;
    const n = readFileForTest(path, &buf);
    try testing.expect(std.mem.indexOf(u8, buf[0..n], "hello 42\n") != null);
    try testing.expect(std.mem.indexOf(u8, buf[0..n], "second line\n") != null);
    try testing.expect(std.mem.indexOf(u8, buf[0..n], "must not reach disk") == null);

    // Reopening appends rather than truncating: history survives a restart.
    try openFile(path, 0);
    info("after restart\n", .{});
    closeFile();
    const n2 = readFileForTest(path, &buf);
    try testing.expect(std.mem.indexOf(u8, buf[0..n2], "hello 42\n") != null);
    try testing.expect(std.mem.indexOf(u8, buf[0..n2], "after restart\n") != null);

    // A tiny cap forces a rotation; the old bytes land in `.log.1`.
    try openFile(path, 64);
    var i: usize = 0;
    while (i < 40) : (i += 1) info("filler line {d}\n", .{i});
    closeFile();
    const live = readFileForTest(path, &buf);
    try testing.expect(live > 0);
    try testing.expect(live <= 64 + 32); // bounded: the last line may overshoot
    var buf2: [4096]u8 = undefined;
    try testing.expect(readFileForTest(path ++ ".1", &buf2) > 0); // rotated backup exists

    // Nested parents are created: the real default path is
    // ~/.sushi/logs/… and BOTH components can be missing on a fresh HOME.
    const deep = "/tmp/sushi-logtest/a/b/c/deep.log";
    defer {
        closeFile();
        _ = std.c.unlink(deep);
        _ = std.c.rmdir("/tmp/sushi-logtest/a/b/c");
        _ = std.c.rmdir("/tmp/sushi-logtest/a/b");
        _ = std.c.rmdir("/tmp/sushi-logtest/a");
    }
    try openFile(deep, 0);
    info("deep\n", .{});
    closeFile();
    try testing.expect(readFileForTest(deep, &buf2) > 0);

    // An overlong line is clipped and SAYS SO — a silently-clipped model dump
    // must never read as the model's actual output.
    _ = std.c.unlink(deep);
    try openFile(deep, 0);
    const huge: [line_buf_len + 500]u8 = @splat('x');
    info("{s}\n", .{huge});
    closeFile();
    var big: [line_buf_len * 2]u8 = undefined;
    const wrote = readFileForTest(deep, &big);
    const stamp = std.mem.indexOfScalar(u8, big[0..wrote], ' ').? + 1;
    try testing.expectEqual(@as(usize, line_buf_len), wrote - stamp); // the line never exceeds the buffer
    try testing.expect(std.mem.endsWith(u8, big[0..wrote], truncation_marker));
}

test "file sink: each line starts with the time since the sink's clock started, a write of several lines is stamped line by line and a line written in parts once" {
    const path = "/tmp/sushi-logtest-stamp.log";
    _ = std.c.unlink(path);
    defer {
        closeFile();
        _ = std.c.unlink(path);
    }
    const original = current_level;
    defer setLevel(original);
    setLevel(.info);
    const original_stderr = stderr_enabled;
    stderr_enabled = false;
    defer stderr_enabled = original_stderr;
    const original_origin = clock_origin_ms;
    defer {
        clock_ms_for_test = null;
        clock_origin_ms = original_origin;
    }
    clock_origin_ms = null;

    clock_ms_for_test = 5_000;
    try openFile(path, 0);
    info("[load] first\n", .{});
    clock_ms_for_test = 6_083;
    info("[stop] one\n  detail of one\n", .{});
    clock_ms_for_test = 65_007;
    info("POST /v1/chat", .{});
    clock_ms_for_test = 65_009;
    info(" completions\n", .{});
    warnYellow("careful");
    closeFile();

    var buf: [1024]u8 = undefined;
    const n = readFileForTest(path, &buf);
    try testing.expectEqualStrings(
        \\0.000 [load] first
        \\1.083 [stop] one
        \\1.083   detail of one
        \\60.007 POST /v1/chat completions
        \\60.009 careful
        \\
    , buf[0..n]);
}

test "file sink: rotation starts the fresh file with a timestamp and empty writes are ignored" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/rot.log", .{dir});
    defer closeFile();

    const original = current_level;
    defer setLevel(original);
    setLevel(.info);
    const original_stderr = stderr_enabled;
    stderr_enabled = false;
    defer stderr_enabled = original_stderr;
    const original_origin = clock_origin_ms;
    defer {
        clock_ms_for_test = null;
        clock_origin_ms = original_origin;
    }
    clock_origin_ms = null;

    clock_ms_for_test = 1_000;
    try openFile(path, 16);
    info("partial", .{});
    writeToSink("");
    clock_ms_for_test = 2_250;
    // Exceeds the 16-byte cap, forcing rotation after a non-newline-terminated write.
    info("after-rotate-line\n", .{});
    closeFile();

    const fresh = try tmp.dir.readFileAlloc(testing.io, "rot.log", testing.allocator, .limited(4096));
    defer testing.allocator.free(fresh);
    try testing.expectEqualStrings("1.250 after-rotate-line\n", fresh);
}

fn readFileForTest(path: [*:0]const u8, buf: []u8) usize {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return 0;
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, buf.ptr, buf.len);
    return if (n > 0) @intCast(n) else 0;
}

test "enabled/atLevel: the level check a caller can ask BEFORE building its arguments" {
    const original = current_level;
    defer current_level = original;
    const original_stderr = stderr_enabled;
    stderr_enabled = false; // this test drives atLevel for real
    defer stderr_enabled = original_stderr;

    current_level = .info;
    try testing.expect(enabled(.err));
    try testing.expect(enabled(.warn));
    try testing.expect(enabled(.info));
    try testing.expect(!enabled(.debug));

    current_level = .warn;
    try testing.expect(enabled(.warn));
    try testing.expect(!enabled(.info));
    try testing.expect(!enabled(.debug));

    current_level = .debug;
    inline for (.{ Level.err, Level.warn, Level.info, Level.debug }) |lv| {
        try testing.expect(enabled(lv));
    }

    current_level = .info;
    atLevel(.debug, "suppressed {d}\n", .{1});
    atLevel(.info, "written {d}\n", .{2});
}

test "warnYellow: ANSI yellow on TTY, plain text on non-TTY and in the log file sink" {
    var buf: [256]u8 = undefined;
    const msg = "warning: --ssd-budget-gb is deprecated; switch to --memory-budget-gb";
    const tty_line = formatYellowLine(&buf, msg, true);
    try testing.expectEqualStrings("\x1b[33mwarning: --ssd-budget-gb is deprecated; switch to --memory-budget-gb\x1b[0m\n", tty_line);
    const plain_line = formatYellowLine(&buf, msg, false);
    try testing.expectEqualStrings("warning: --ssd-budget-gb is deprecated; switch to --memory-budget-gb\n", plain_line);
    try testing.expect(std.mem.indexOfScalar(u8, plain_line, '\x1b') == null);

    // File sink always receives plain unescaped text (never ANSI escape codes), even when warnYellow is called.
    const path = "/tmp/sushi-logtest-yellow.log";
    defer {
        closeFile();
        _ = std.c.unlink(path);
    }
    _ = std.c.unlink(path);
    const original = current_level;
    defer current_level = original;
    current_level = .warn;
    try openFile(path, 0);
    warnYellow(msg);
    closeFile();
    var file_buf: [512]u8 = undefined;
    const n = readFileForTest(path, &file_buf);
    // After the line's stamp.
    const text = file_buf[std.mem.indexOfScalar(u8, file_buf[0..n], ' ').? + 1 .. n];
    try testing.expectEqualStrings("warning: --ssd-budget-gb is deprecated; switch to --memory-budget-gb\n", text);
    try testing.expect(std.mem.indexOfScalar(u8, file_buf[0..n], '\x1b') == null);
}

test "openFile rejects empty paths and paths leaving no room for the .1 rotation suffix and NUL" {
    try testing.expectError(error.InvalidLogPath, openFile("", 0));
    var over: [sink_path_buf.len]u8 = @splat('a');
    @memcpy(over[0..10], "/dev/null/");
    try testing.expectError(error.OpenLogFileFailed, openFile(over[0 .. sink_path_buf.len - 3], 1024));
    try testing.expectError(error.InvalidLogPath, openFile(over[0 .. sink_path_buf.len - 2], 1024));
    try testing.expectError(error.InvalidLogPath, openFile(over[0 .. sink_path_buf.len - 1], 1024));
    try testing.expectError(error.InvalidLogPath, openFile(&over, 1024));
}

