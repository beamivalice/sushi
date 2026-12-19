//! Sushi's test runner: Zig 0.17.1's default runner (`lib/compiler/test_runner.zig`, MIT), unchanged but for `runTest`,
//! which asks after every test whether the engine is at rest (`sushi_after_each`, exported where the engine is built)
//! and fails the test that left it otherwise, by name, before the next one starts, for the per-test log that
//! `main` reads from `SUSHI_TEST_LOG` and `SUSHI_TEST_STEP` (`zig build test -Dtest-log=<path>`), for the run step's
//! selection (`SUSHI_TEST_SELECT`) and runtime substring filter (`SUSHI_TEST_FILTER`), for `[alone]` subprocess
//! isolation, and for the deadlock-free POSIX `flock` resource-lane throttle
//! (`--lane=cpu|gpu|pso`, `--gpu-slots=<N>`, `--pso-slots=<N>`, disabled by `SUSHI_TEST_SLOTS=0`).
const builtin = @import("builtin");

const std = @import("std");
const test_memo = @import("test_memo.zig");
const Io = std.Io;
const fatal = std.process.fatal;
const testing = std.testing;
const assert = std.debug.assert;
const panic = std.debug.panic;
const fuzz_abi = std.Build.abi.fuzz;

fn noHook() callconv(.c) ?[*:0]const u8 {
    return null;
}
comptime {
    @export(&noHook, .{ .name = "sushi_after_each", .linkage = .weak });
    @export(&noHook, .{ .name = "sushi_after_all", .linkage = .weak });
    @export(&noHook, .{ .name = "sushi_test_note", .linkage = .weak });
}
/// After each test: what of it did not run (null: all of it ran), written on its log line.
extern fn sushi_test_note() callconv(.c) ?[*:0]const u8;
extern fn sushi_after_each() callconv(.c) ?[*:0]const u8;
/// As the process ends: what the loads a run step kept across its tests left once unloaded (null: nothing).
extern fn sushi_after_all() callconv(.c) ?[*:0]const u8;

/// The step's end: a held load's unload that left anything fails the step, logged as a test of its own.
fn afterAll() bool {
    const why = sushi_after_all() orelse return true;
    std.debug.print("after the step's last test, the loads it held: {s}\n", .{why});
    _ = logTest("(the step's held loads, unloaded)", .FAIL);
    return false;
}

/// The per-test log: after each test `<UTC>\t<step>\t<PASS|SKIP|FAIL>\t<ms>\t<name>`, and once a process has run a
/// test, `<UTC>\t<step>\tDONE\t<ms>\t<p> pass, <s> skip, <f> fail` as it exits. A test's ms hold its at-rest check;
/// DONE's are the process's own wall from its first test. Nothing goes to the test's own streams.
const TestLog = struct {
    path: []const u8,
    step: []const u8,
    counts: [3]u32 = @splat(0),
    first: ?Io.Timestamp = null,

    const Status = enum { PASS, SKIP, FAIL };

    /// A test leaking or logging an error fails its step as a failed test does, so it is a FAIL here too.
    fn status(passed: bool, skipped: bool, leaked: bool, logged_errors: bool) Status {
        if (skipped and !leaked and !logged_errors) return .SKIP;
        return if (passed and !leaked and !logged_errors) .PASS else .FAIL;
    }

    /// `note`: the parts of the test that did not run, a sixth field after the name.
    fn record(self: *TestLog, name: []const u8, s: Status, ms: i64, note: ?[*:0]const u8) !void {
        self.counts[@backingInt(s)] += 1;
        if (note) |n| return self.append("{t}\t{d}\t{s}\tparts skipped: {s}", .{ s, ms, name, std.mem.span(n) });
        try self.append("{t}\t{d}\t{s}", .{ s, ms, name });
    }

    fn done(self: *TestLog) !void {
        const first = self.first orelse return;
        const ms = first.untilNow(runner_threaded_io, .awake).toMilliseconds();
        const c = self.counts;
        try self.append("DONE\t{d}\t{d} pass, {d} skip, {d} fail", .{ ms, c[0], c[1], c[2] });
    }

    /// The binaries run as parallel processes, so a line is written under the file's exclusive lock at its current end.
    fn append(self: *TestLog, comptime fmt: []const u8, args: anytype) !void {
        var line_buf: [4096]u8 = undefined;
        var w = std.Io.Writer.fixed(&line_buf);
        writeUtc(&w, Io.Timestamp.now(runner_threaded_io, .real)) catch return error.TestNameTooLong;
        w.print("\t{s}\t" ++ fmt ++ "\n", .{self.step} ++ args) catch return error.TestNameTooLong;
        const file = try Io.Dir.createFileAbsolute(runner_threaded_io, self.path, .{ .truncate = false, .lock = .exclusive });
        defer file.close(runner_threaded_io);
        try file.writePositionalAll(runner_threaded_io, w.buffered(), try file.length(runner_threaded_io));
    }
};

/// `2026-11-19T07:13:02.123Z`.
fn writeUtc(w: *std.Io.Writer, t: Io.Timestamp) !void {
    const ms: u64 = @intCast(@divTrunc(t.nanoseconds, std.time.ns_per_ms));
    const secs: std.time.epoch.EpochSeconds = .{ .secs = ms / 1000 };
    const year_day = secs.getEpochDay().calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    const day = secs.getDaySeconds();
    try w.print("{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}.{d:0>3}Z", .{
        year_day.year,         month_day.month.numeric(), month_day.day_index + 1,
        day.getHoursIntoDay(), day.getMinutesIntoHour(),  day.getSecondsIntoMinute(),
        ms % 1000,
    });
}

var test_log: ?TestLog = null;
var memo: ?test_memo.Memo = null;

/// `SUSHI_TEST_SELECT`: one test-name prefix a line, `*<substr>` lines matching anywhere, and `!<prefix>` lines
/// that drop what they match; the process runs only the tests it selects, so several run steps of one binary each
/// run their own. Unset, every test runs.
var select: ?[]const u8 = null;
/// `SUSHI_TEST_FILTER`: newline-separated user substring filters (OR semantics), applied after `SUSHI_TEST_SELECT`
/// so `-Dtest-filter=` reuses compiled test binaries and handles quotes/apostrophes without response-file escaping.
var user_filter: ?[]const u8 = null;
var shard: ?[]const u8 = null;
/// Subprocess isolation state for tests carrying `[alone]` in their name: parent spawns this binary with
/// `--alone-child --alone-select=<exact name>` so the test runs in a fresh process with clean Metal/pipeline state.
var alone_child: bool = false;
var alone_select: ?[]const u8 = null;
var self_exe_path: []const u8 = "";
var runner_environ: std.process.Environ = .empty;
/// The selected tests' indexes in `builtin.test_functions`, in the order the build runner was told them.
var selected_tests: []u32 = &.{};

fn isAnonymousTest(name: []const u8) bool {
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return false;
    const tail = name[dot + 1 ..];
    if (!std.mem.startsWith(u8, tail, "test_")) return false;
    _ = std.fmt.parseInt(u32, tail["test_".len..], 10) catch return false;
    return true;
}

fn isSelected(name: []const u8) bool {
    if (alone_child) {
        const exact = alone_select orelse return false;
        return std.mem.eql(u8, name, exact);
    }
    const lines = select orelse return true;
    var kept = false;
    var it = std.mem.splitScalar(u8, lines, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (line[0] == '!') {
            if (std.mem.startsWith(u8, name, line[1..])) return false;
        } else if (line[0] == '*') {
            if (std.mem.indexOf(u8, name, line[1..]) != null) kept = true;
        } else if (std.mem.startsWith(u8, name, line)) kept = true;
    }
    return kept;
}

fn matchesUserFilter(name: []const u8) bool {
    const raw = user_filter orelse return true;
    if (raw.len == 0) return true;
    if (isAnonymousTest(name)) return false;
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (std.mem.indexOf(u8, name, line) != null) return true;
    }
    return false;
}

fn isAloneTest(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "[alone]") != null;
}

const AloneOutcome = struct {
    status: std.zig.Server.Message.TestResults.Status,
    fuzz: bool = false,
    leak_count: usize = 0,
    log_err_count: usize = 0,
};

fn reapAloneOnEof(child: *std.process.Child, waited: *bool, io: Io, test_name: []const u8, err: anyerror) void {
    if (err == error.EndOfStream) {
        if (child.stdin) |f| {
            f.close(io);
            child.stdin = null;
        }
        if (child.wait(io)) |term| {
            waited.* = true;
            switch (term) {
                .exited => |code| std.debug.print("[alone] subprocess for '{s}' exited with code {d} before reporting results\n", .{ test_name, code }),
                .signal => |sig| std.debug.print("[alone] subprocess for '{s}' terminated by signal {t}\n", .{ test_name, sig }),
                else => std.debug.print("[alone] subprocess for '{s}' terminated unexpectedly\n", .{test_name}),
            }
            return;
        } else |_| {}
    }
    std.debug.print("[alone] protocol error for '{s}': {t}\n", .{ test_name, err });
}

fn runAloneSubprocess(test_name: []const u8) AloneOutcome {
    const gpa = std.heap.page_allocator;
    const start: Io.Timestamp = .now(runner_threaded_io, .awake);
    if (test_log) |*l| if (l.first == null) {
        l.first = start;
    };
    defer last_test_ms = start.untilNow(runner_threaded_io, .awake).toMilliseconds();

    const select_arg = std.fmt.allocPrint(gpa, "--alone-select={s}", .{test_name}) catch @panic("OOM");
    defer gpa.free(select_arg);
    const seed_arg = std.fmt.allocPrint(gpa, "--seed=0x{x}", .{testing.random_seed}) catch @panic("OOM");
    defer gpa.free(seed_arg);

    var spawn_io_instance: Io.Threaded = .init(gpa, .{ .environ = runner_environ });
    defer spawn_io_instance.deinit();
    const io = spawn_io_instance.io();

    var child = std.process.spawn(io, .{
        .argv = &.{ self_exe_path, "--listen=-", "--alone-child", select_arg, seed_arg },
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .inherit,
    }) catch |err| {
        std.debug.print("[alone] failed to spawn subprocess for '{s}': {t}\n", .{ test_name, err });
        return .{ .status = .fail };
    };
    var waited = false;
    defer if (!waited) child.kill(io);

    var read_buf: [4096]u8 = undefined;
    var write_buf: [256]u8 = undefined;
    var reader = child.stdout.?.readerStreaming(io, &read_buf);
    var writer = child.stdin.?.writerStreaming(io, &write_buf);
    const client: std.zig.Client = .{ .in = &reader.interface, .out = &writer.interface };

    client.serveBodylessMessage(.query_test_metadata) catch |err| {
        reapAloneOnEof(&child, &waited, io, test_name, err);
        return .{ .status = .fail };
    };
    var tests_len: u32 = 0;
    while (true) {
        const hdr = client.receiveMessage() catch |err| {
            reapAloneOnEof(&child, &waited, io, test_name, err);
            return .{ .status = .fail };
        };
        const body = client.in.readAlloc(gpa, hdr.bytes_len) catch |err| {
            reapAloneOnEof(&child, &waited, io, test_name, err);
            return .{ .status = .fail };
        };
        defer gpa.free(body);
        if (hdr.tag != .test_metadata) continue;
        var fixed: Io.Reader = .fixed(body);
        const meta = fixed.takeStruct(std.zig.Server.Message.TestMetadata, .little) catch |err| {
            std.debug.print("[alone] malformed metadata for '{s}': {t}\n", .{ test_name, err });
            return .{ .status = .fail };
        };
        tests_len = meta.tests_len;
        break;
    }
    if (tests_len != 1) {
        std.debug.print("[alone] child selected {d} tests for '{s}', expected 1\n", .{ tests_len, test_name });
        return .{ .status = .fail };
    }

    client.serveRunTest(0) catch |err| {
        reapAloneOnEof(&child, &waited, io, test_name, err);
        return .{ .status = .fail };
    };
    var outcome: AloneOutcome = .{ .status = .fail };
    while (true) {
        const hdr = client.receiveMessage() catch |err| {
            reapAloneOnEof(&child, &waited, io, test_name, err);
            return .{ .status = .fail };
        };
        const body = client.in.readAlloc(gpa, hdr.bytes_len) catch |err| {
            reapAloneOnEof(&child, &waited, io, test_name, err);
            return .{ .status = .fail };
        };
        defer gpa.free(body);
        if (hdr.tag != .test_results) continue;
        var fixed: Io.Reader = .fixed(body);
        const res = fixed.takeStruct(std.zig.Server.Message.TestResults, .little) catch |err| {
            std.debug.print("[alone] malformed results for '{s}': {t}\n", .{ test_name, err });
            return .{ .status = .fail };
        };
        outcome = .{
            .status = res.flags.status,
            .fuzz = res.flags.fuzz,
            .leak_count = res.flags.leak_count,
            .log_err_count = res.flags.log_err_count,
        };
        break;
    }
    client.serveBodylessMessage(.exit) catch {};
    const term = child.wait(io) catch |err| {
        std.debug.print("[alone] failed waiting for subprocess '{s}': {t}\n", .{ test_name, err });
        return .{ .status = .fail };
    };
    waited = true;
    switch (term) {
        .exited => |code| if (code != 0) {
            if (outcome.status != .fail) {
                std.debug.print("[alone] subprocess for '{s}' exited with code {d}\n", .{ test_name, code });
            }
            outcome.status = .fail;
        },
        .signal => |sig| {
            std.debug.print("[alone] subprocess for '{s}' terminated by signal {t}\n", .{ test_name, sig });
            outcome.status = .fail;
        },
        else => outcome.status = .fail,
    }
    return outcome;
}

/// The runner's own copy of the process environment, array and strings. A test's setenv or unsetenv rebuilds
/// libc's environment and can free the array (and the strings libc made) that the start block points into, so every
/// later read the runner and each test's Io make goes through this copy.
fn ownedEnviron(start: std.process.Environ) std.process.Environ {
    if (comptime std.process.Environ.Block != std.process.Environ.PosixBlock) return start;
    const gpa = std.heap.page_allocator;
    var n: usize = 0;
    while (std.c.environ[n] != null) n += 1;
    const copy = gpa.allocSentinel(?[*:0]const u8, n, null) catch @panic("OOM");
    for (copy, std.c.environ[0..n]) |*out, entry| out.* = (gpa.dupeSentinel(u8, std.mem.span(entry.?), 0) catch @panic("OOM")).ptr;
    return .{ .block = .{ .slice = copy } };
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn getdtablesize() c_int;
extern "c" fn close(fd: c_int) c_int;

/// Closes every descriptor past stdio except the progress pipe the build runner passes on purpose (`ZIG_PROGRESS`).
/// The build runner starts steps from several threads, and a pipe's CLOEXEC is a second call after `pipe()` on macOS,
/// so a process can inherit another step's pipe; that step's stdout then reaches EOF only when this process ends, and
/// the build runner kills it as unresponsive. The runner opens nothing before this.
fn closeInheritedFds() void {
    const progress: c_int = if (std.c.getenv("ZIG_PROGRESS")) |v| std.fmt.parseInt(c_int, std.mem.span(v), 10) catch -1 else -1;
    var fd: c_int = 3;
    while (fd < getdtablesize()) : (fd += 1) {
        if (fd != progress) _ = close(fd);
    }
}

const SlotLane = enum { cpu, gpu, pso };

const SlotConfig = struct {
    lane: SlotLane = .gpu,
    gpu_slots: u32 = 0,
    pso_slots: u32 = 0,
    enabled: bool = true,
};

var slot_cfg: SlotConfig = .{};

/// Deadlock-free POSIX `flock` slot pool bounding concurrent Metal/GPU and PSO-compiling test processes.
/// Strict total lock order `pso < gpu`: `.gpu` steps never request `pso`, and `.pso` steps always acquire `pso`
/// before `gpu`. Fds use `O_CLOEXEC` so child processes never inherit them, and the kernel releases locks on exit/crash.
const SlotLease = struct {
    cfg: SlotConfig,
    acquired: bool = false,
    pso_fd: ?c_int = null,
    gpu_fd: ?c_int = null,

    fn acquireOnce(self: *SlotLease) void {
        if (self.acquired) return;
        self.acquired = true;
        if (comptime builtin.os.tag != .macos and builtin.os.tag != .linux) return;
        if (!self.cfg.enabled) return;
        const need_pso = self.cfg.lane == .pso and self.cfg.pso_slots > 0;
        const need_gpu = self.cfg.lane != .cpu and self.cfg.gpu_slots > 0;
        if (!need_pso and !need_gpu) return;

        const dir_fd = openSlotDir() orelse return;
        defer _ = close(dir_fd);

        if (need_pso) {
            self.pso_fd = acquireSlot(dir_fd, "pso", self.cfg.pso_slots) orelse return;
        }
        if (need_gpu) {
            self.gpu_fd = acquireSlot(dir_fd, "gpu", self.cfg.gpu_slots) orelse {
                self.release();
                return;
            };
        }
    }

    fn release(self: *SlotLease) void {
        if (self.gpu_fd) |fd| {
            _ = close(fd);
            self.gpu_fd = null;
        }
        if (self.pso_fd) |fd| {
            _ = close(fd);
            self.pso_fd = null;
        }
    }

    fn openSlotDir() ?c_int {
        const uid = std.c.getuid();
        var path_buf: [64]u8 = undefined;
        const path = std.fmt.bufPrintSentinel(&path_buf, "/tmp/sushi-test-slots-{d}", .{uid}, 0) catch return null;
        const dir_flags: std.posix.O = .{
            .ACCMODE = .RDONLY,
            .DIRECTORY = true,
            .NOFOLLOW = true,
            .CLOEXEC = true,
        };
        for (0..2) |_| {
            const mk_rc = std.c.mkdir(path.ptr, 0o700);
            if (mk_rc != 0) {
                switch (std.posix.errno(mk_rc)) {
                    .EXIST => {},
                    else => return null,
                }
            }
            const dir_fd = openRetry(path.ptr, dir_flags, 0) orelse continue;
            var st: std.c.Stat = undefined;
            if (std.c.fstat(dir_fd, &st) != 0 or st.uid != uid or (st.mode & std.c.S.IFMT) != std.c.S.IFDIR) {
                _ = close(dir_fd);
                return null;
            }
            if ((st.mode & 0o077) != 0 and std.c.fchmod(dir_fd, 0o700) != 0) {
                _ = close(dir_fd);
                return null;
            }
            return dir_fd;
        }
        return null;
    }

    fn acquireSlot(dir_fd: c_int, prefix: []const u8, count: u32) ?c_int {
        const file_flags: std.posix.O = .{
            .ACCMODE = .RDWR,
            .CREAT = true,
            .CLOEXEC = true,
            .NOFOLLOW = true,
        };
        const lock_op: c_int = std.posix.LOCK.EX | std.posix.LOCK.NB;
        var name_buf: [32]u8 = undefined;
        const pid: u64 = @intCast(@max(std.c.getpid(), 0));
        const start: u32 = @intCast(pid % count);
        while (true) {
            var i: u32 = 0;
            var open_failures: u32 = 0;
            while (i < count) : (i += 1) {
                const slot = (start + i) % count;
                const name = std.fmt.bufPrintSentinel(&name_buf, "{s}.{d}", .{ prefix, slot }, 0) catch return null;
                const fd = openAtRetry(dir_fd, name.ptr, file_flags, 0o600) orelse {
                    open_failures += 1;
                    continue;
                };
                while (true) {
                    const rc = std.c.flock(fd, lock_op);
                    if (rc == 0) return fd;
                    switch (std.posix.errno(rc)) {
                        .INTR => continue,
                        .AGAIN => {
                            _ = close(fd);
                            break;
                        },
                        else => {
                            _ = close(fd);
                            return null;
                        },
                    }
                }
            }
            if (open_failures == count) return null;
            runner_threaded_io.sleep(.fromMilliseconds(5), .awake) catch {};
        }
    }

    fn openRetry(path: [*:0]const u8, flags: std.posix.O, mode: std.c.mode_t) ?c_int {
        while (true) {
            const rc = std.c.open(path, flags, mode);
            if (rc >= 0) return rc;
            if (std.posix.errno(rc) != .INTR) return null;
        }
    }

    fn openAtRetry(dir_fd: c_int, name: [*:0]const u8, flags: std.posix.O, mode: std.c.mode_t) ?c_int {
        while (true) {
            const rc = std.c.openat(dir_fd, name, flags, mode);
            if (rc >= 0) return rc;
            if (std.posix.errno(rc) != .INTR) return null;
        }
    }
};

/// The run step's own variables arrive as `--env=NAME=VALUE`, not in the environment the build runner hands the process:
/// a run step's environment is a snapshot taken at configure, and a cached configure replays it, so a variable set at
/// this invocation would never reach the test. The process keeps the invocation's environment as it is now and takes
/// the step's on top; a name the invocation also sets to another value is refused, naming it.
fn applyStepEnv(args: []const [:0]const u8) void {
    for (args) |arg| {
        const pair = std.mem.cutPrefix(u8, arg, "--env=") orelse continue;
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse panic("{s}: expected --env=NAME=VALUE", .{arg});
        const name = std.heap.page_allocator.dupeSentinel(u8, pair[0..eq], 0) catch @panic("OOM");
        const value = std.heap.page_allocator.dupeSentinel(u8, pair[eq + 1 ..], 0) catch @panic("OOM");
        if (std.c.getenv(name)) |set| if (!std.mem.eql(u8, std.mem.span(set), value)) {
            std.debug.print("{s} is set to '{s}' at this invocation, but the run step sets it to '{s}': unset it (the step owns it)\n", .{ name, std.mem.span(set), value });
            std.process.exit(1);
        };
        if (setenv(name, value, 1) != 0) panic("setenv {s} failed", .{name});
    }
}

/// A step that can load the Qwen cut gets `SUSHI_TEST_FIXTURE_CUT`: `1` when the build declared the cut's memory
/// (`-Dfixture-cut=true`), `0` when not, so a `0` step that sees QWEN4_TEST_MODEL fails before its first test.
fn refuseUndeclaredCut(environ: std.process.Environ, step: ?[]const u8) void {
    const declared = environ.getPosix("SUSHI_TEST_FIXTURE_CUT") orelse return;
    const model = environ.getPosix("QWEN4_TEST_MODEL") orelse return;
    if (model.len == 0 or !std.mem.eql(u8, declared, "0")) return;
    std.debug.print("step '{s}': QWEN4_TEST_MODEL is set, but the build did not declare it: zig build test -Dfixture-cut=true\n", .{step orelse "(no SUSHI_TEST_STEP)"});
    std.process.exit(1);
}

/// Fills `selected_tests`; a selection that keeps no test fails the process, naming its step.
fn selectTests(gpa: std.mem.Allocator, step: ?[]const u8) void {
    var kept: std.ArrayList(u32) = .empty;
    for (builtin.test_functions, 0..) |test_fn, i| if (isSelected(test_fn.name))
        kept.append(gpa, @intCast(i)) catch @panic("OOM");
    if (!alone_child and select != null and kept.items.len == 0) {
        std.debug.print("step '{s}': SUSHI_TEST_SELECT selects no test of this binary\n", .{step orelse "(no SUSHI_TEST_STEP)"});
        std.process.exit(1);
    }
    if (!alone_child and user_filter != null) {
        var write: usize = 0;
        for (kept.items) |fn_idx| if (matchesUserFilter(builtin.test_functions[fn_idx].name)) {
            kept.items[write] = fn_idx;
            write += 1;
        };
        kept.items.len = write;
    }
    if (!alone_child) if (shard) |raw| {
        const slash = std.mem.indexOfScalar(u8, raw, '/') orelse panic("SUSHI_TEST_SHARD={s}: expected idx/total", .{raw});
        const idx = std.fmt.parseUnsigned(usize, raw[0..slash], 10) catch panic("SUSHI_TEST_SHARD={s}: bad index", .{raw});
        const total = std.fmt.parseUnsigned(usize, raw[slash + 1 ..], 10) catch panic("SUSHI_TEST_SHARD={s}: bad total", .{raw});
        if (total == 0 or idx >= total) panic("SUSHI_TEST_SHARD={s}: require 0 <= idx < total", .{raw});
        var write: usize = 0;
        for (kept.items, 0..) |fn_idx, k| if (k % total == idx) {
            kept.items[write] = fn_idx;
            write += 1;
        };
        kept.items.len = write;
    };
    selected_tests = kept.items;
}
/// The milliseconds of the last `runTest`, its at-rest check included.
var last_test_ms: i64 = 0;

/// The test, then the engine put back at rest; a test that passed but left it otherwise fails, naming what it left.
fn runTest(func: *const fn () anyerror!void) anyerror!void {
    const start: Io.Timestamp = .now(runner_threaded_io, .awake);
    if (test_log) |*l| if (l.first == null) {
        l.first = start;
    };
    const result = func();
    const left = sushi_after_each();
    last_test_ms = start.untilNow(runner_threaded_io, .awake).toMilliseconds();
    try result;
    if (left) |why| {
        std.debug.print("{s}\n", .{why});
        return error.EngineNotAtRest;
    }
}

/// Logs a test that ended as `s`; a log that cannot be written fails the test, naming the file.
fn logTest(name: []const u8, s: TestLog.Status) bool {
    const note = sushi_test_note();
    const l = &(test_log orelse return true);
    l.record(name, s, last_test_ms, note) catch |err| {
        std.debug.print("SUSHI_TEST_LOG={s}: {t}\n", .{ l.path, err });
        return false;
    };
    return true;
}

fn logDone() void {
    if (test_log) |*l| l.done() catch |err| std.debug.print("SUSHI_TEST_LOG={s}: {t}\n", .{ l.path, err });
}

pub const std_options: std.Options = .{
    .logFn = log,
    // Keep frame-pointer unwinding active even when `-Dstrip=true` strips DWARF
    // (aarch64-macos ABI preserves x29 frame pointers with zero DWARF).
    .allow_stack_tracing = true,
};

var log_err_count: usize = 0;
var stdin_buffer: [4096]u8 = undefined;
var stdout_buffer: [4096]u8 = undefined;
var stdin_reader: Io.File.Reader = undefined;
var stdout_writer: Io.File.Writer = undefined;
const runner_threaded_io: Io = Io.Threaded.global_single_threaded.io();

/// Keep in sync with logic in `std.Build.addRunArtifact` which decides whether
/// the test runner will communicate with the build runner via `std.zig.Server`.
const need_simple = switch (builtin.zig_backend) {
    .stage2_aarch64,
    .stage2_loongarch,
    .stage2_powerpc,
    .stage2_riscv64,
    => true,
    else => false,
};

pub fn main(start: std.process.Init.Minimal) void {
    @disableInstrumentation();
    if (builtin.cpu.arch.isSpirV()) {
        // SPIR-V needs an special test-runner
        return;
    }

    if (need_simple) {
        return mainSimple() catch |err| panic("test failure: {t}", .{err});
    }

    closeInheritedFds();
    const args = start.args.toSlice(std.heap.page_allocator) catch |err| panic("unable to parse command line args: {t}", .{err});
    self_exe_path = if (args.len > 0) (Io.Dir.cwd().realPathFileAlloc(runner_threaded_io, args[0], std.heap.page_allocator) catch args[0]) else "";
    if (args.len > 1) applyStepEnv(args[1..]);
    runner_environ = ownedEnviron(start.environ);
    const init: std.process.Init.Minimal = .{ .environ = runner_environ, .args = start.args };

    var listen = false;
    var cli_no_test_cache = false;
    var opt_cache_dir: ?[]const u8 = null;

    for (if (args.len > 1) args[1..] else &.{}) |arg| {
        if (std.mem.eql(u8, arg, "--listen=-")) {
            listen = true;
        } else if (std.mem.eql(u8, arg, "--alone-child")) {
            alone_child = true;
        } else if (std.mem.startsWith(u8, arg, "--alone-select=")) {
            alone_select = arg["--alone-select=".len..];
        } else if (std.mem.startsWith(u8, arg, "--seed=")) {
            testing.random_seed = std.fmt.parseUnsigned(u32, arg["--seed=".len..], 0) catch
                @panic("unable to parse --seed command line argument");
        } else if (std.mem.startsWith(u8, arg, "--cache-dir=")) {
            opt_cache_dir = arg["--cache-dir=".len..];
        } else if (std.mem.startsWith(u8, arg, "--env=")) {
            // Taken by `applyStepEnv` above.
        } else if (std.mem.eql(u8, arg, "--no-test-cache")) {
            cli_no_test_cache = true;
        } else if (std.mem.startsWith(u8, arg, "--lane=")) {
            const raw = arg["--lane=".len..];
            slot_cfg.lane = std.meta.stringToEnum(SlotLane, raw) orelse
                panic("invalid --lane value: {s} (expected cpu, gpu, or pso)", .{raw});
        } else if (std.mem.startsWith(u8, arg, "--gpu-slots=")) {
            slot_cfg.gpu_slots = std.fmt.parseUnsigned(u32, arg["--gpu-slots=".len..], 10) catch
                panic("unable to parse --gpu-slots value: {s}", .{arg["--gpu-slots=".len..]});
        } else if (std.mem.startsWith(u8, arg, "--pso-slots=")) {
            slot_cfg.pso_slots = std.fmt.parseUnsigned(u32, arg["--pso-slots=".len..], 10) catch
                panic("unable to parse --pso-slots value: {s}", .{arg["--pso-slots=".len..]});
        } else {
            panic("unrecognized command line argument: {s}", .{arg});
        }
    }

    if (alone_child) {
        slot_cfg.enabled = false;
    } else {
        if (init.environ.getPosix("SUSHI_TEST_SLOTS")) |raw| {
            if (std.mem.eql(u8, raw, "0")) slot_cfg.enabled = false;
        }

        if (init.environ.getPosix("SUSHI_TEST_LOG")) |path| {
            if (!std.fs.path.isAbsolute(path)) panic("SUSHI_TEST_LOG must be an absolute path, not {s}", .{path});
            const step = init.environ.getPosix("SUSHI_TEST_STEP") orelse
                panic("SUSHI_TEST_LOG names no step: zig build test -Dtest-log=<path> sets SUSHI_TEST_STEP beside it", .{});
            test_log = .{ .path = path, .step = step };
        }
        select = init.environ.getPosix("SUSHI_TEST_SELECT");
        user_filter = init.environ.getPosix("SUSHI_TEST_FILTER");
        shard = init.environ.getPosix("SUSHI_TEST_SHARD");
    }
    selectTests(std.heap.page_allocator, init.environ.getPosix("SUSHI_TEST_STEP"));
    if (!builtin.fuzz and !alone_child) {
        memo = test_memo.Memo.init(runner_threaded_io, std.heap.page_allocator, runner_environ, alone_child or cli_no_test_cache);
    }

    if (builtin.fuzz) {
        const cache_dir = opt_cache_dir orelse @panic("missing --cache-dir=[path] argument");
        fuzz_abi.fuzzer_init(.fromSlice(cache_dir));
    }

    if (listen) {
        return mainServer(init) catch |err| panic("internal test runner failure: {t}", .{err});
    } else {
        return mainTerminal(init);
    }
}

fn mainServer(init: std.process.Init.Minimal) !void {
    @disableInstrumentation();
    var slots: SlotLease = .{ .cfg = slot_cfg };
    defer slots.release();
    stdin_reader = .initStreaming(.stdin(), runner_threaded_io, &stdin_buffer);
    stdout_writer = .initStreaming(.stdout(), runner_threaded_io, &stdout_buffer);
    var server: std.zig.Server = .{
        .in = &stdin_reader.interface,
        .out = &stdout_writer.interface,
    };
    try server.serveStringMessage(.zig_version, builtin.zig_version_string);

    var cache_hit_served = false;
    var saw_query_metadata = false;
    var ran_tests: usize = 0;
    var skipped_count: usize = 0;
    var any_bad = false;

    while (true) {
        const hdr = try server.receiveMessage();
        switch (hdr.tag) {
            .exit => {
                if (cache_hit_served) {
                    slots.release();
                    return std.process.exit(0);
                }
                const ok = afterAll();
                logDone();
                if (test_memo.shouldStamp(ok, any_bad, skipped_count, saw_query_metadata, ran_tests, selected_tests.len)) {
                    if (memo) |*m| m.recordPass(runner_threaded_io);
                }
                slots.release();
                return std.process.exit(if (ok) 0 else 1);
            },
            .query_test_metadata => {
                saw_query_metadata = true;
                if (ran_tests == 0) if (memo) |m| if (m.hit) {
                    cache_hit_served = true;
                    if (init.environ.getPosix("SUSHI_TEST_CACHE_VERBOSE")) |v| {
                        if (std.mem.eql(u8, v, "1")) std.debug.print("[cached] {s}\n", .{m.step});
                    }
                    try server.serveTestMetadata(.{
                        .names = &.{},
                        .expected_panic_msgs = &.{},
                        .string_bytes = &.{0},
                    });
                    continue;
                };
                var sa: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
                defer if (sa.deinit() != 0) @panic("internal test runner memory leak");
                const gpa = sa.allocator();

                var string_bytes: std.ArrayList(u8) = .empty;
                defer string_bytes.deinit(gpa);
                try string_bytes.append(gpa, 0); // Reserve 0 for null.

                const names = try gpa.alloc(u32, selected_tests.len);
                defer gpa.free(names);
                const expected_panic_msgs = try gpa.alloc(u32, selected_tests.len);
                defer gpa.free(expected_panic_msgs);

                for (selected_tests, names, expected_panic_msgs) |fn_index, *name, *expected_panic_msg| {
                    const test_fn = builtin.test_functions[fn_index];
                    name.* = @intCast(string_bytes.items.len);
                    try string_bytes.ensureUnusedCapacity(gpa, test_fn.name.len + 1);
                    string_bytes.appendSliceAssumeCapacity(test_fn.name);
                    string_bytes.appendAssumeCapacity(0);
                    expected_panic_msg.* = 0;
                }

                try server.serveTestMetadata(.{
                    .names = names,
                    .expected_panic_msgs = expected_panic_msgs,
                    .string_bytes = string_bytes.items,
                });
            },

            .run_test => {
                testing.environ = init.environ;
                testing.allocator_instance = .init(std.heap.page_allocator, .{
                    .canary = 0xc3a701ba,
                    .check_write_after_free = true,
                });
                testing.io_instance = .init(testing.allocator, .{
                    .argv0 = .init(init.args),
                    .environ = init.environ,
                });
                log_err_count = 0;
                const index = try server.receiveBody_u32();
                refuseUndeclaredCut(init.environ, init.environ.getPosix("SUSHI_TEST_STEP"));
                const test_fn = builtin.test_functions[selected_tests[index]];
                is_fuzz_test = false;

                // let the build server know we're starting the test now
                try server.serveStringMessage(.test_started, &.{});
                // Acquire lazily after `.query_test_metadata` and `.test_started` so Zig's 60s
                // runner response timeout never kills a process queued behind a long GPU/PSO pole.
                slots.acquireOnce();

                const TestResults = std.zig.Server.Message.TestResults;
                var status: TestResults.Status = undefined;
                var leak_count: usize = 0;
                if (!alone_child and selected_tests.len > 1 and isAloneTest(test_fn.name)) {
                    testing.io_instance.deinit();
                    _ = testing.allocator_instance.deinit();
                    const outcome = runAloneSubprocess(test_fn.name);
                    status = outcome.status;
                    is_fuzz_test = outcome.fuzz;
                    leak_count = outcome.leak_count;
                    log_err_count = outcome.log_err_count;
                } else {
                    status = if (runTest(test_fn.func)) |v| s: {
                        v;
                        break :s .pass;
                    } else |err| switch (err) {
                        error.SkipZigTest => .skip,
                        else => s: {
                            if (@errorReturnTrace()) |trace| {
                                std.debug.dumpErrorReturnTrace(trace);
                            }
                            break :s .fail;
                        },
                    };
                    testing.io_instance.deinit();
                    leak_count = testing.allocator_instance.deinit();
                }
                if (!logTest(test_fn.name, TestLog.status(status == .pass, status == .skip, leak_count != 0, log_err_count != 0)))
                    status = .fail;
                ran_tests += 1;
                if (status == .skip) skipped_count += 1;
                if (status == .fail or leak_count != 0 or log_err_count != 0) any_bad = true;
                try server.serveTestResults(.{
                    .index = index,
                    .flags = .{
                        .status = status,
                        .fuzz = is_fuzz_test,
                        .log_err_count = std.math.lossyCast(
                            @FieldType(TestResults.Flags, "log_err_count"),
                            log_err_count,
                        ),
                        .leak_count = std.math.lossyCast(
                            @FieldType(TestResults.Flags, "leak_count"),
                            leak_count,
                        ),
                    },
                });
            },
            .start_fuzzing => {
                // This ensures that this code won't be analyzed and hence reference fuzzer symbols
                // since they are not present.
                if (!builtin.fuzz) unreachable;

                var gpa_instance: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
                defer if (gpa_instance.deinit() != 0) {
                    @panic("internal test runner memory leak");
                };
                const gpa = gpa_instance.allocator();
                var io_instance: Io.Threaded = .init(gpa, .{
                    .argv0 = .init(init.args),
                    .environ = init.environ,
                });
                defer io_instance.deinit();

                const mode: fuzz_abi.LimitKind = @fromBackingInt(@intCast(try server.receiveBody_u8()));
                const amount_or_instance = try server.receiveBody_u64();
                const main_instance = mode == .iterations or amount_or_instance == 0;

                if (main_instance) {
                    const coverage = fuzz_abi.fuzzer_coverage();
                    try server.serveCoverageIdMessage(
                        coverage.id,
                        coverage.runs,
                        coverage.unique,
                        coverage.seen,
                    );
                }

                const n_tests: u32 = try server.receiveBody_u32();
                const test_indexes = try gpa.alloc(u32, n_tests);
                defer gpa.free(test_indexes);
                fuzz_runner = .{
                    .indexes = test_indexes,
                    .server = &server,
                    .gpa = gpa,
                    .threaded_io = &io_instance,
                    .input_poller = undefined,
                };

                {
                    var large_name_buf: std.ArrayList(u8) = .empty;
                    defer large_name_buf.deinit(gpa);
                    for (test_indexes) |*i| {
                        const name_len = try server.receiveBody_u32();
                        const name = if (name_len <= server.in.buffer.len)
                            try server.in.take(name_len)
                        else large_name: {
                            try large_name_buf.resize(gpa, name_len);
                            try server.in.readSliceAll(large_name_buf.items);
                            break :large_name large_name_buf.items;
                        };

                        for (0.., builtin.test_functions) |test_i, test_fn| {
                            if (std.mem.eql(u8, name, test_fn.name)) {
                                i.* = @intCast(test_i);
                                break;
                            }
                        } else {
                            panic("fuzz test {s} no longer exists", .{name});
                        }

                        if (main_instance) {
                            const relocated_entry_addr = @intFromPtr(builtin.test_functions[i.*].func);
                            const entry_addr = fuzz_abi.fuzzer_unslide_address(relocated_entry_addr);
                            try server.serveU64Message(.fuzz_start_addr, entry_addr);
                        }
                    }
                }

                fuzz_abi.fuzzer_main(n_tests, testing.random_seed, mode, amount_or_instance);

                assert(mode != .forever);
                std.process.exit(0);
            },

            else => {
                std.debug.print("unsupported message: {x}\n", .{@backingInt(hdr.tag)});
                std.process.exit(1);
            },
        }
    }
}

fn mainTerminal(init: std.process.Init.Minimal) void {
    @disableInstrumentation();
    if (builtin.fuzz) @panic("fuzz test requires server");
    if (memo) |m| if (m.hit) {
        std.debug.print("[cached] {s}\n", .{m.step});
        std.process.exit(0);
    };

    var ok_count: usize = 0;
    var skip_count: usize = 0;
    var fail_count: usize = 0;
    var fuzz_count: usize = 0;
    const root_node = if (builtin.fuzz) std.Progress.Node.none else std.Progress.start(runner_threaded_io, .{
        .root_name = "Test",
        .estimated_total_items = selected_tests.len,
    });
    const have_tty = Io.File.stderr().isTty(runner_threaded_io) catch unreachable;

    var leaks: usize = 0;
    var slots: SlotLease = .{ .cfg = slot_cfg };
    defer slots.release();
    if (selected_tests.len > 0) slots.acquireOnce();
    for (selected_tests, 0..) |fn_index, i| {
        const test_fn = builtin.test_functions[fn_index];
        testing.allocator_instance = .init(std.heap.page_allocator, .{
            .canary = 0xc3a701ba,
            .check_write_after_free = true,
        });
        testing.io_instance = .init(testing.allocator, .{
            .argv0 = .init(init.args),
            .environ = init.environ,
        });
        var ran: TestLog.Status = .FAIL;
        var child_leaked = false;
        const errors_before = log_err_count;
        defer {
            testing.io_instance.deinit();
            const leaked = testing.allocator_instance.deinit() != 0 or child_leaked;
            if (leaked) leaks += 1;
            if (!logTest(test_fn.name, TestLog.status(ran == .PASS, ran == .SKIP, leaked, log_err_count != errors_before)))
                fail_count += 1;
        }
        testing.log_level = .warn;
        testing.environ = init.environ;

        const test_node = root_node.start(test_fn.name, 0);
        if (!have_tty) {
            std.debug.print("{d}/{d} {s}...", .{ i + 1, selected_tests.len, test_fn.name });
        }
        is_fuzz_test = false;
        if (!alone_child and selected_tests.len > 1 and isAloneTest(test_fn.name)) {
            const outcome = runAloneSubprocess(test_fn.name);
            is_fuzz_test = outcome.fuzz;
            log_err_count +|= outcome.log_err_count;
            if (outcome.leak_count != 0) child_leaked = true;
            switch (outcome.status) {
                .pass => {
                    ran = .PASS;
                    ok_count += 1;
                    test_node.end();
                    if (!have_tty) std.debug.print("OK\n", .{});
                },
                .skip => {
                    ran = .SKIP;
                    skip_count += 1;
                    if (have_tty) {
                        std.debug.print("{d}/{d} {s}...SKIP\n", .{ i + 1, selected_tests.len, test_fn.name });
                    } else {
                        std.debug.print("SKIP\n", .{});
                    }
                    test_node.end();
                },
                .fail => {
                    fail_count += 1;
                    if (have_tty) {
                        std.debug.print("{d}/{d} {s}...FAIL (alone subprocess)\n", .{ i + 1, selected_tests.len, test_fn.name });
                    } else {
                        std.debug.print("FAIL (alone subprocess)\n", .{});
                    }
                    test_node.end();
                },
            }
        } else if (runTest(test_fn.func)) |_| {
            ran = .PASS;
            ok_count += 1;
            test_node.end();
            if (!have_tty) std.debug.print("OK\n", .{});
        } else |err| switch (err) {
            error.SkipZigTest => {
                ran = .SKIP;
                skip_count += 1;
                if (have_tty) {
                    std.debug.print("{d}/{d} {s}...SKIP\n", .{ i + 1, selected_tests.len, test_fn.name });
                } else {
                    std.debug.print("SKIP\n", .{});
                }
                test_node.end();
            },
            else => {
                fail_count += 1;
                if (have_tty) {
                    std.debug.print("{d}/{d} {s}...FAIL ({t})\n", .{
                        i + 1, selected_tests.len, test_fn.name, err,
                    });
                } else {
                    std.debug.print("FAIL ({t})\n", .{err});
                }
                if (@errorReturnTrace()) |trace| {
                    std.debug.dumpErrorReturnTrace(trace);
                }
                test_node.end();
            },
        }
        fuzz_count += @intFromBool(is_fuzz_test);
    }
    root_node.end();
    if (!afterAll()) fail_count += 1;
    logDone();
    slots.release();
    if (ok_count == selected_tests.len) {
        std.debug.print("All {d} tests passed.\n", .{ok_count});
    } else {
        std.debug.print("{d} passed; {d} skipped; {d} failed.\n", .{ ok_count, skip_count, fail_count });
    }
    if (log_err_count != 0) {
        std.debug.print("{d} errors were logged.\n", .{log_err_count});
    }
    if (leaks != 0) {
        std.debug.print("{d} tests leaked memory.\n", .{leaks});
    }
    if (fuzz_count != 0) {
        std.debug.print("{d} fuzz tests found.\n", .{fuzz_count});
    }
    if (leaks != 0 or log_err_count != 0 or fail_count != 0) {
        std.process.exit(1);
    }
    if (skip_count == 0) {
        if (memo) |*m| m.recordPass(runner_threaded_io);
    }
}

pub fn log(
    comptime message_level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    @disableInstrumentation();
    if (@backingInt(message_level) <= @backingInt(std.log.Level.err)) {
        log_err_count +|= 1;
    }
    if (@backingInt(message_level) <= @backingInt(testing.log_level)) {
        std.debug.print(
            "[" ++ @tagName(scope) ++ "] (" ++ @tagName(message_level) ++ "): " ++ format ++ "\n",
            args,
        );
    }
}

/// Simpler main(), exercising fewer language features, so that
/// work-in-progress backends can handle it.
pub fn mainSimple() anyerror!void {
    @disableInstrumentation();
    // is the backend capable of calling `Io.File.writeAll`?
    const enable_write = switch (builtin.zig_backend) {
        .stage2_aarch64, .stage2_riscv64 => true,
        else => false,
    };
    // is the backend capable of calling `Io.Writer.print`?
    const enable_print = switch (builtin.zig_backend) {
        .stage2_aarch64, .stage2_riscv64 => true,
        else => false,
    };

    testing.allocator_instance = .init(std.heap.page_allocator, .{});
    testing.io_instance = .init(testing.allocator, .{});

    var passed: u64 = 0;
    var skipped: u64 = 0;
    var failed: u64 = 0;

    // we don't want to bring in File and Writer if the backend doesn't support it
    const stdout = if (enable_write) Io.File.stdout() else {};

    for (builtin.test_functions) |test_fn| {
        if (enable_write) {
            stdout.writeStreamingAll(runner_threaded_io, test_fn.name) catch {};
            stdout.writeStreamingAll(runner_threaded_io, "... ") catch {};
        }
        if (runTest(test_fn.func)) |_| {
            if (enable_write) stdout.writeStreamingAll(runner_threaded_io, "PASS\n") catch {};
        } else |err| {
            if (err != error.SkipZigTest) {
                if (enable_write) stdout.writeStreamingAll(runner_threaded_io, "FAIL\n") catch {};
                failed += 1;
                if (!enable_write) return err;
                continue;
            }
            if (enable_write) stdout.writeStreamingAll(runner_threaded_io, "SKIP\n") catch {};
            skipped += 1;
            continue;
        }
        passed += 1;
    }
    if (enable_print) {
        var unbuffered_stdout_writer = stdout.writer(runner_threaded_io, &.{});
        unbuffered_stdout_writer.interface.print(
            "{} passed, {} skipped, {} failed\n",
            .{ passed, skipped, failed },
        ) catch {};
    }
    if (failed != 0) std.process.exit(1);
}

var is_fuzz_test: bool = undefined;
var fuzz_runner: if (builtin.fuzz) struct {
    indexes: []u32,
    server: *std.zig.Server,
    gpa: std.mem.Allocator,
    threaded_io: *Io.Threaded,
    input_poller: Io.Future(Io.Cancelable!void),

    comptime {
        assert(builtin.fuzz); // `fuzz_runner` was analyzed in non-fuzzing compilation
    }

    export fn runner_test_run(i: u32) void {
        @disableInstrumentation();

        fuzz_runner.server.serveU32Message(.fuzz_test_change, i) catch |e| switch (e) {
            error.WriteFailed => panic("failed to write to stdout: {t}", .{stdout_writer.err.?}),
        };

        testing.allocator_instance = .init(std.heap.page_allocator, .{
            .canary = 0xc3a701ba,
            .check_write_after_free = true,
        });
        defer if (testing.allocator_instance.deinit() != 0) std.process.exit(1);
        is_fuzz_test = false;

        testing.io_instance = .init(testing.allocator, .{
            .argv0 = fuzz_runner.threaded_io.argv0,
            .environ = fuzz_runner.threaded_io.environ.process_environ,
        });
        defer testing.io_instance.deinit();

        builtin.test_functions[fuzz_runner.indexes[i]].func() catch |err| switch (err) {
            error.SkipZigTest => return,
            else => {
                if (@errorReturnTrace()) |trace| {
                    std.debug.dumpErrorReturnTrace(trace);
                }
                std.debug.print("failed with error.{t}\n", .{err});
                std.process.exit(1);
            },
        };

        if (!is_fuzz_test) @panic("missed call to std.testing.fuzz");
        if (log_err_count != 0) @panic("error logs detected");
    }

    export fn runner_test_name(i: u32) fuzz_abi.Slice {
        @disableInstrumentation();
        return .fromSlice(builtin.test_functions[fuzz_runner.indexes[i]].name);
    }

    export fn runner_broadcast_input(test_i: u32, bytes_slice: fuzz_abi.Slice) void {
        @disableInstrumentation();
        const bytes = bytes_slice.toSlice();
        fuzz_runner.server.serveBroadcastFuzzInputMessage(test_i, bytes) catch |e| switch (e) {
            error.WriteFailed => panic("failed to write to stdout: {t}", .{stdout_writer.err.?}),
        };
    }

    export fn runner_start_input_poller() void {
        @disableInstrumentation();
        const io = fuzz_runner.threaded_io.io();
        const future = io.concurrent(inputPoller, .{}) catch |e| switch (e) {
            error.ConcurrencyUnavailable => @panic("failed to spawn concurrent fuzz input poller"),
        };
        fuzz_runner.input_poller = future;
    }

    export fn runner_stop_input_poller() void {
        @disableInstrumentation();
        const io = fuzz_runner.threaded_io.io();
        assert(fuzz_runner.input_poller.cancel(io) == error.Canceled);
    }

    export fn runner_futex_wait(ptr: *const u32, expected: u32) bool {
        @disableInstrumentation();
        const io = fuzz_runner.threaded_io.io();
        return io.futexWait(u32, ptr, expected) == error.Canceled;
    }

    export fn runner_futex_wake(ptr: *const u32, waiters: u32) void {
        @disableInstrumentation();
        const io = fuzz_runner.threaded_io.io();
        io.futexWake(u32, ptr, waiters);
    }

    fn inputPoller() Io.Cancelable!void {
        @disableInstrumentation();
        switch (inputPollerInner()) {
            error.Canceled => |e| return e,
            error.ReadFailed => {
                if (stdin_reader.err.? == error.Canceled) return error.Canceled;
                panic("failed to read from stdin: {t}", .{stdin_reader.err.?});
            },
            error.EndOfStream => @panic("unexpected end of stdin"),
        }
    }

    fn inputPollerInner() (Io.Cancelable || Io.Reader.Error) {
        @disableInstrumentation();
        const server = fuzz_runner.server;
        var large_bytes_list: std.ArrayList(u8) = .empty;
        defer large_bytes_list.deinit(fuzz_runner.gpa);
        while (true) {
            const hdr = try server.receiveMessage();
            if (hdr.tag != .new_fuzz_input) {
                panic("unexpected message: {x}\n", .{@backingInt(hdr.tag)});
            }
            const test_i = try server.receiveBody_u32();
            const input_len = hdr.bytes_len - 4;
            const bytes = if (input_len <= server.in.buffer.len)
                try server.in.take(input_len)
            else bytes: {
                large_bytes_list.resize(fuzz_runner.gpa, @intCast(input_len)) catch @panic("OOM");
                try server.in.readSliceAll(large_bytes_list.items);
                break :bytes large_bytes_list.items;
            };
            if (fuzz_abi.fuzzer_receive_input(test_i, .fromSlice(bytes))) {
                return error.Canceled;
            }
        }
    }
} else void = undefined;

pub fn fuzz(
    context: anytype,
    comptime testOne: fn (context: @TypeOf(context), *std.testing.Smith) anyerror!void,
    options: testing.FuzzInputOptions,
) anyerror!void {
    // Prevent this function from confusing the fuzzer by omitting its own code
    // coverage from being considered.
    @disableInstrumentation();

    // Some compiler backends are not capable of handling fuzz testing yet but
    // we still want CI test coverage enabled.
    if (need_simple) return;

    // Smoke test to ensure the test did not use conditional compilation to
    // contradict itself by making it not actually be a fuzz test when the test
    // is built in fuzz mode.
    is_fuzz_test = true;

    // Ensure no test failure occurred before starting fuzzing.
    if (log_err_count != 0) @panic("error logs detected");

    // libfuzzer is in a separate compilation unit so that its own code can be
    // excluded from code coverage instrumentation. It needs a function pointer
    // it can call for checking exactly one input. Inside this function we do
    // our standard unit test checks such as memory leaks, and interaction with
    // error logs.
    const global = struct {
        var ctx: @TypeOf(context) = undefined;

        fn test_one() callconv(.c) bool {
            @disableInstrumentation();
            testing.allocator_instance = .init(std.heap.page_allocator, .{
                .canary = 0xcacce5e0,
                .check_write_after_free = true,
            });
            defer if (testing.allocator_instance.deinit() != 0) std.process.exit(1);
            log_err_count = 0;
            testOne(ctx, @constCast(&testing.Smith{ .in = null })) catch |err| switch (err) {
                error.SkipZigTest => return true,
                else => {
                    const stderr = std.debug.lockStderr(&.{}).terminal();
                    p: {
                        if (@errorReturnTrace()) |trace| {
                            std.debug.writeErrorReturnTrace(trace, stderr) catch break :p;
                        }
                        stderr.writer.print("failed with error.{t}\n", .{err}) catch break :p;
                    }
                    std.process.exit(1);
                },
            };
            if (log_err_count != 0) {
                const stderr = std.debug.lockStderr(&.{}).terminal();
                stderr.writer.print("error logs detected\n", .{}) catch {};
                std.process.exit(1);
            }
            return false;
        }
    };

    if (builtin.fuzz) {
        // Preserve the calling test's allocator state
        const prev_allocator_state = testing.allocator_instance;
        defer testing.allocator_instance = prev_allocator_state;

        global.ctx = context;
        fuzz_abi.fuzzer_set_test(&global.test_one);
        for (options.corpus) |elem|
            fuzz_abi.fuzzer_new_input(.fromSlice(elem));
        fuzz_abi.fuzzer_start_test();
        return;
    }

    // When the unit test executable is not built in fuzz mode, only run the
    // provided corpus.
    for (options.corpus) |input| {
        var smith: testing.Smith = .{ .in = input };
        try testOne(context, &smith);
    }

    // In case there is no provided corpus, also use an empty
    // string as a smoke test.
    var smith: testing.Smith = .{ .in = "" };
    try testOne(context, &smith);
}
