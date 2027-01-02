//! The operating-system side of `sushibar`: pid files, what the process table says about a pid, and spawning a
//! program in a session of its own.
const std = @import("std");
const io_util = @import("../io_util.zig");
const builtin = @import("builtin");
const logic = @import("sushibar_logic.zig");
const expectError = @import("../test_expect.zig").expectError;

extern fn proc_pidpath(pid: c_int, buffer: *anyopaque, size: u32) c_int;
extern fn getsid(pid: c_int) c_int;
extern fn flock(fd: c_int, op: c_int) c_int;

const lock_ex = 2;
const lock_nb = 4;

const ctl_kern = 1;
const kern_procargs2 = 49;
pub const args_cap = 128 * 1024;

pub fn exeOfPid(pid: i32, buf: []u8) ?[]const u8 {
    const n = proc_pidpath(pid, buf.ptr, @intCast(buf.len));
    return if (n > 0) buf[0..@intCast(n)] else null;
}

pub fn argsOfPid(pid: i32, buf: []u8) ?[]const u8 {
    const mib = [_]c_int{ ctl_kern, kern_procargs2, pid };
    var len: usize = buf.len;
    if (std.c.sysctl(&mib, mib.len, buf.ptr, &len, null, 0) != 0) return null;
    return buf[0..len];
}

pub fn selfPid() i32 {
    return std.c.getpid();
}

/// A process that leads its own session was detached on purpose, here or by launchd.
pub fn isSessionLeader() bool {
    return getsid(0) == selfPid();
}

pub fn pidFilePath(buf: []u8, home: []const u8, name: []const u8) ?[]const u8 {
    return std.fmt.bufPrint(buf, "{s}/.sushi/{s}", .{ home, name }) catch null;
}

/// Takes the exclusive lock on `path` for the rest of the process (the descriptor stays open; `exec` closes it, and
/// the new image takes it again). False when another process holds it.
pub fn acquireLock(path: [*:0]const u8) bool {
    const fd = std.c.open(path, .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true }, @as(std.c.mode_t, 0o600));
    if (fd < 0) return false;
    if (flock(fd, lock_ex | lock_nb) == 0) return true;
    _ = std.c.close(fd);
    return false;
}

pub fn writePid(io: std.Io, home: []const u8, path: []const u8, entry: logic.PidEntry) !void {
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = std.fmt.bufPrint(&dir_buf, "{s}/.sushi", .{home}) catch return error.NameTooLong;
    try io_util.makeDirPath(io, dir);
    var text: [32]u8 = undefined;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = logic.formatPidFile(&text, entry) });
}

pub fn removePid(io: std.Io, path: []const u8) void {
    std.Io.Dir.cwd().deleteFile(io, path) catch {};
}

/// The pid file's entry while its pid is still the program that wrote it; a stale file is removed.
pub fn verifiedPid(io: std.Io, path: []const u8, want_exe: []const u8, server: bool) ?logic.PidEntry {
    var text: [64]u8 = undefined;
    var r = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    const n = r.readPositionalAll(io, &text, 0) catch 0;
    r.close(io);
    const entry = logic.parsePidFile(text[0..n]) orelse {
        removePid(io, path);
        return null;
    };
    var exe_buf: [std.fs.max_path_bytes]u8 = undefined;
    var args_buf: [args_cap]u8 = undefined;
    const probe: logic.Probe = .{
        .exe = exeOfPid(entry.pid, &exe_buf),
        .args = if (server) argsOfPid(entry.pid, &args_buf) else null,
    };
    if (logic.pidAlive(entry, probe, want_exe, server)) return entry;
    removePid(io, path);
    return null;
}

pub const SpawnError = error{SpawnFailed};

pub const max_spawn_args = 128;

/// Starts `argv` in a new session with the inherited environment and stdin on /dev/null. Output goes to
/// /dev/null too, unless `keep_stderr`.
pub fn spawnDetached(argv: []const [*:0]const u8, keep_stderr: bool) SpawnError!i32 {
    return spawnDetachedWithStderr(argv, keep_stderr, null);
}

extern "c" fn posix_spawnattr_setsigdefault(attr: *std.c.posix_spawnattr_t, sigdefault: *const std.c.sigset_t) c_int;

// sushibar ignores SIGTERM/SIGINT for GCD signal delivery; reset children so they stay interruptible.
fn defaultTermSignals(attr: *std.c.posix_spawnattr_t) bool {
    var sigs = std.posix.sigemptyset();
    std.posix.sigaddset(&sigs, .TERM);
    std.posix.sigaddset(&sigs, .INT);
    return posix_spawnattr_setsigdefault(attr, &sigs) == 0;
}

/// Starts `argv` in a new session; when `stderr_path` is set, fd 2 writes to that file (truncated) so
/// startup CLI-parse refusals can be surfaced to the user instead of disappearing into `/dev/null`.
pub fn spawnDetachedWithStderr(argv: []const [*:0]const u8, keep_stderr: bool, stderr_path: ?[*:0]const u8) SpawnError!i32 {
    var args: [max_spawn_args:null]?[*:0]const u8 = @splat(null);
    if (argv.len > args.len) return error.SpawnFailed;
    for (argv, 0..) |a, i| args[i] = a;

    var attr: std.c.posix_spawnattr_t = undefined;
    var actions: std.c.posix_spawn_file_actions_t = undefined;
    if (std.c.posix_spawnattr_init(&attr) != 0) return error.SpawnFailed;
    defer _ = std.c.posix_spawnattr_destroy(&attr);
    if (std.c.posix_spawn_file_actions_init(&actions) != 0) return error.SpawnFailed;
    defer _ = std.c.posix_spawn_file_actions_destroy(&actions);
    if (!defaultTermSignals(&attr)) return error.SpawnFailed;
    if (std.c.posix_spawnattr_setflags(&attr, .{ .SETSID = true, .CLOEXEC_DEFAULT = true, .SETSIGDEF = true }) != 0) return error.SpawnFailed;

    const o_rdwr: std.c.O = .{ .ACCMODE = .RDWR };
    const o_wr: std.c.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true };
    if (std.c.posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", @bitCast(o_rdwr), 0) != 0) return error.SpawnFailed;
    if (std.c.posix_spawn_file_actions_addopen(&actions, 1, "/dev/null", @bitCast(o_rdwr), 0) != 0) return error.SpawnFailed;
    if (stderr_path) |ep| {
        if (std.c.posix_spawn_file_actions_addopen(&actions, 2, ep, @bitCast(o_wr), 0o600) != 0) return error.SpawnFailed;
    } else if (keep_stderr) {
        if (std.c.posix_spawn_file_actions_addinherit_np(&actions, 2) != 0) return error.SpawnFailed;
    } else if (std.c.posix_spawn_file_actions_addopen(&actions, 2, "/dev/null", @bitCast(o_rdwr), 0) != 0) return error.SpawnFailed;

    var pid: std.c.pid_t = 0;
    if (std.c.posix_spawn(&pid, argv[0], &actions, &attr, &args, std.c.environ) != 0) return error.SpawnFailed;
    return pid;
}

/// Atomically replaces `path` with `data` by writing to a sibling temp file and renaming over `path`.
pub fn writeFileAtomic(io: std.Io, path: []const u8, data: []const u8) !void {
    if (path.len == 0 or data.len == 0) return error.InvalidArgument;
    var tmp_buf: [std.fs.max_path_bytes:0]u8 = undefined;
    var dst_buf: [std.fs.max_path_bytes:0]u8 = undefined;
    const tmp_z = std.fmt.bufPrintSentinel(&tmp_buf, "{s}.tmp.{d}", .{ path, selfPid() }, 0) catch return error.NameTooLong;
    const dst_z = std.fmt.bufPrintSentinel(&dst_buf, "{s}", .{path}, 0) catch return error.NameTooLong;
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp_z) catch {};
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp_z, .data = data });
    if (std.c.rename(tmp_z.ptr, dst_z.ptr) != 0) return error.RenameFailed;
}

pub fn terminate(pid: i32) void {
    _ = std.c.kill(pid, .TERM);
}

pub fn kill(pid: i32) void {
    _ = std.c.kill(pid, .KILL);
}

/// Fast existence check for a previously verified pid (avoids re-reading pid files and KERN_PROCARGS2).
pub fn pidExists(pid: i32) bool {
    if (pid <= 0) return false;
    const rc = std.c.kill(pid, @fromBackingInt(@intCast(0)));
    return rc == 0 or std.posix.errno(rc) == .PERM;
}

const prox_fdtype_socket = 2;
const proc_all_pids = 1;
const proc_pidlistfds = 1;
const proc_pidfdsocketinfo = 3;
const sockinfo_tcp = 2;
const kern_proc = 14;
const kern_proc_uid = 5;
// Verified macOS arm64 `struct kinfo_proc` layout (<sys/sysctl.h>, <sys/proc.h>):
// sizeof = 648, kp_proc.p_pid at +40 (i32), kp_proc.p_comm at +243 ([17]u8, MAXCOMLEN = 16).
const kinfo_proc_size = 648;
const kinfo_off_pid = 40;
const kinfo_off_comm = 243;
const kinfo_comm_len = 16;

extern fn proc_listpids(kind: u32, info: u32, buffer: ?*anyopaque, size: c_int) c_int;
extern fn proc_pidinfo(pid: c_int, flavor: c_int, arg: u64, buffer: ?*anyopaque, size: c_int) c_int;
extern fn proc_pidfdinfo(pid: c_int, fd: c_int, flavor: c_int, buffer: ?*anyopaque, size: c_int) c_int;
extern "c" fn getuid() u32;

const FdInfo = extern struct { fd: i32, fd_type: u32 };

// Offsets into `struct socket_fdinfo` (sys/proc_info.h): the 24-byte `proc_fileinfo`, then `socket_info`, whose
// `soi_kind` is at 232 and whose protocol union starts at 240 with `in_sockinfo` (foreign port, local port,
// `insi_vflag` at +24, the local address at +48: an IPv4 one in the last four bytes of the 16-byte slot).
const off_family = 24 + 160;
const off_kind = 24 + 232;
const off_fport = 24 + 240;
const off_lport = 24 + 244;
const off_vflag = 24 + 264;
const off_laddr = 24 + 288;
const socket_info_cap = 1024;
const ini_ipv6 = 2;

const Bound = struct { port: u16, addr: logic.Addr };

fn listeningSocket(pid: i32, fd: i32) ?Bound {
    var info: [socket_info_cap]u8 align(8) = undefined;
    const n = proc_pidfdinfo(pid, fd, proc_pidfdsocketinfo, &info, socket_info_cap);
    if (n < off_laddr + 16) return null;
    const family = std.mem.readInt(i32, info[off_family..][0..4], builtin.cpu.arch.endian());
    const kind = std.mem.readInt(i32, info[off_kind..][0..4], builtin.cpu.arch.endian());
    if (kind != sockinfo_tcp or (family != 2 and family != 30)) return null;
    // A listening socket has no peer: an accepted connection carries the same local port but a foreign one.
    if (std.mem.readInt(u16, info[off_fport..][0..2], .big) != 0) return null;
    const port = std.mem.readInt(u16, info[off_lport..][0..2], .big);
    if (port == 0) return null;
    const addr: logic.Addr = if (info[off_vflag] & ini_ipv6 != 0)
        .{ .v6 = info[off_laddr..][0..16].* }
    else
        .{ .v4 = info[off_laddr + 12 ..][0..4].* };
    return .{ .port = port, .addr = addr };
}

fn commMatches(comm_field: []const u8, want: []const u8) bool {
    const end = std.mem.indexOfScalar(u8, comm_field, 0) orelse comm_field.len;
    const comm = comm_field[0..end];
    return std.mem.eql(u8, comm, want[0..@min(want.len, kinfo_comm_len)]);
}

fn scanPidListeners(pid: i32, out: []logic.Listener, n: *usize, stack: []FdInfo, heap: *?[]FdInfo) void {
    const max_fds: usize = 1 << 20;
    var cur: []FdInfo = heap.* orelse stack;
    var fds: []const FdInfo = &.{};
    for (0..6) |attempt| {
        const cap_bytes: c_int = @intCast(cur.len * @sizeOf(FdInfo));
        const got = proc_pidinfo(pid, proc_pidlistfds, 0, cur.ptr, cap_bytes);
        if (got <= 0) return;
        const got_usize: usize = @intCast(got);
        fds = cur[0 .. got_usize / @sizeOf(FdInfo)];
        if (got_usize < @as(usize, @intCast(cap_bytes)) or cur.len >= max_fds or attempt == 5) break;
        const est = proc_pidinfo(pid, proc_pidlistfds, 0, null, 0);
        const est_fds: usize = if (est > 0) (@as(usize, @intCast(est)) + @sizeOf(FdInfo) - 1) / @sizeOf(FdInfo) else 0;
        const next_len = @min(@max(cur.len * 2, est_fds + est_fds / 4 + 64), max_fds);
        if (next_len <= cur.len) break;
        const grown = std.heap.page_allocator.alloc(FdInfo, next_len) catch break;
        if (heap.*) |old| std.heap.page_allocator.free(old);
        heap.* = grown;
        cur = grown;
    }
    for (fds) |f| {
        if (f.fd_type != prox_fdtype_socket) continue;
        const bound = listeningSocket(pid, f.fd) orelse continue;
        if (n.* == out.len) return;
        out[n.*] = .{ .pid = pid, .port = bound.port, .addr = bound.addr };
        n.* += 1;
    }
}

var kinfo_lock: std.c.os_unfair_lock = .{};
var kinfo_buf: []u8 = &.{};

fn fetchUidProcs(out_got: *usize) ?[]const u8 {
    std.c.os_unfair_lock_lock(&kinfo_lock);
    const mib = [_]c_int{ ctl_kern, kern_proc, kern_proc_uid, @intCast(getuid()) };
    if (kinfo_buf.len == 0) {
        var sz: usize = 0;
        if (std.c.sysctl(&mib, mib.len, null, &sz, null, 0) != 0 or sz < kinfo_proc_size) {
            std.c.os_unfair_lock_unlock(&kinfo_lock);
            return null;
        }
        const cap = @max(sz + sz / 2, 512 * 1024);
        kinfo_buf = std.heap.page_allocator.alloc(u8, cap) catch {
            std.c.os_unfair_lock_unlock(&kinfo_lock);
            return null;
        };
    }
    var got: usize = kinfo_buf.len;
    if (std.c.sysctl(&mib, mib.len, kinfo_buf.ptr, &got, null, 0) != 0) {
        // Buffer too small (process count grew): re-size once and retry.
        var sz: usize = 0;
        if (std.c.sysctl(&mib, mib.len, null, &sz, null, 0) != 0 or sz < kinfo_proc_size) {
            std.c.os_unfair_lock_unlock(&kinfo_lock);
            return null;
        }
        const cap = sz + sz / 2;
        std.heap.page_allocator.free(kinfo_buf);
        kinfo_buf = std.heap.page_allocator.alloc(u8, cap) catch {
            kinfo_buf = &.{};
            std.c.os_unfair_lock_unlock(&kinfo_lock);
            return null;
        };
        got = kinfo_buf.len;
        if (std.c.sysctl(&mib, mib.len, kinfo_buf.ptr, &got, null, 0) != 0) {
            std.c.os_unfair_lock_unlock(&kinfo_lock);
            return null;
        }
    }
    out_got.* = got;
    return kinfo_buf;
}

fn releaseUidProcs() void {
    std.c.os_unfair_lock_unlock(&kinfo_lock);
}

/// Every process listening on a TCP port (own user's only), optionally only those whose executable is `only_exe`.
/// Uses one `sysctl(KERN_PROC_UID)` snapshot into a reused buffer to filter by `p_comm` in memory before touching
/// `proc_pidpath` or `PROC_PIDLISTFDS`, cutting hundreds of per-PID syscalls down to ~1 on an idle system.
pub fn listeners(out: []logic.Listener, only_exe: ?[]const u8) []logic.Listener {
    var n: usize = 0;
    var exe_buf: [std.fs.max_path_bytes]u8 = undefined;
    var fds: [2048]FdInfo = undefined;
    var fds_heap: ?[]FdInfo = null;
    defer if (fds_heap) |buf| std.heap.page_allocator.free(buf);

    if (builtin.os.tag == .macos and builtin.cpu.arch == .aarch64) {
        var got: usize = 0;
        if (fetchUidProcs(&got)) |buf| {
            defer releaseUidProcs();
            const count = got / kinfo_proc_size;
            for (0..count) |i| {
                const row = buf[i * kinfo_proc_size ..][0..kinfo_proc_size];
                const pid = std.mem.readInt(i32, row[kinfo_off_pid..][0..4], .little);
                if (pid <= 0) continue;
                if (only_exe) |want| {
                    if (!commMatches(row[kinfo_off_comm..][0 .. kinfo_comm_len + 1], want)) continue;
                    const exe = exeOfPid(pid, &exe_buf) orelse continue;
                    if (!std.mem.eql(u8, std.fs.path.basename(exe), want)) continue;
                }
                scanPidListeners(pid, out, &n, &fds, &fds_heap);
                if (n == out.len) return out[0..n];
            }
            return out[0..n];
        }
    }

    var pids: [8192]i32 = undefined;
    const bytes = proc_listpids(proc_all_pids, 0, &pids, @sizeOf(@TypeOf(pids)));
    if (bytes <= 0) return out[0..0];
    for (pids[0 .. @as(usize, @intCast(bytes)) / @sizeOf(i32)]) |pid| {
        if (pid <= 0) continue;
        if (only_exe) |want| {
            const exe = exeOfPid(pid, &exe_buf) orelse continue;
            if (!std.mem.eql(u8, std.fs.path.basename(exe), want)) continue;
        }
        scanPidListeners(pid, out, &n, &fds, &fds_heap);
        if (n == out.len) return out[0..n];
    }
    return out[0..n];
}

/// True when something accepts a TCP connection on 127.0.0.1:`port`. Asked only when no sushi listens there, and
/// Start binds loopback, so a holder on another address does not block it.
pub fn portInUse(port: u16) bool {
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (fd < 0) return false;
    defer _ = std.c.close(fd);
    var addr: std.c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = std.mem.nativeToBig(u32, 0x7f000001) };
    return std.c.connect(fd, @ptrCast(&addr), @sizeOf(@TypeOf(addr))) == 0;
}

/// Runs `argv` to its end with stdout and stderr in the file `out_path`; the exit code, or null when it did not
/// start or was killed.
pub fn runCapture(argv: []const [*:0]const u8, out_path: [*:0]const u8) ?u8 {
    var args: [8:null]?[*:0]const u8 = @splat(null);
    if (argv.len > args.len) return null;
    for (argv, 0..) |a, i| args[i] = a;
    var actions: std.c.posix_spawn_file_actions_t = undefined;
    if (std.c.posix_spawn_file_actions_init(&actions) != 0) return null;
    defer _ = std.c.posix_spawn_file_actions_destroy(&actions);
    const wr: std.c.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true };
    const rd: std.c.O = .{ .ACCMODE = .RDWR };
    if (std.c.posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", @bitCast(rd), 0) != 0) return null;
    if (std.c.posix_spawn_file_actions_addopen(&actions, 1, out_path, @bitCast(wr), 0o600) != 0) return null;
    if (std.c.posix_spawn_file_actions_adddup2(&actions, 1, 2) != 0) return null;
    var attr: std.c.posix_spawnattr_t = undefined;
    if (std.c.posix_spawnattr_init(&attr) != 0) return null;
    defer _ = std.c.posix_spawnattr_destroy(&attr);
    if (!defaultTermSignals(&attr)) return null;
    if (std.c.posix_spawnattr_setflags(&attr, .{ .CLOEXEC_DEFAULT = true, .SETSIGDEF = true }) != 0) return null;
    var pid: std.c.pid_t = 0;
    if (std.c.posix_spawn(&pid, argv[0], &actions, &attr, &args, std.c.environ) != 0) return null;
    var status: c_int = 0;
    if (std.c.waitpid(pid, &status, 0) != pid) return null;
    const bits: u32 = @bitCast(status);
    return if (bits & 0x7f == 0) @intCast((bits >> 8) & 0xff) else null;
}

/// `path` with every symlink resolved: Homebrew links `bin/sushibar` to the keg's `libexec/sushibar`, and the
/// sibling `sushi` and the Cellar check belong to the keg. Resolve again at each use: an upgrade replaces the keg.
pub fn realPath(buf: []u8, path: []const u8) ?[]const u8 {
    var in: [std.fs.max_path_bytes:0]u8 = undefined;
    if (path.len >= in.len or buf.len < std.fs.max_path_bytes) return null;
    @memcpy(in[0..path.len], path);
    in[path.len] = 0;
    const r = std.c.realpath(&in, buf.ptr) orelse return null;
    return std.mem.span(r);
}

/// Replaces this process with `argv` (same pid, fds 0-2 kept, every other fd closed). Returns only on failure.
pub fn execReplace(argv: []const [*:0]const u8) void {
    var args: [max_spawn_args:null]?[*:0]const u8 = @splat(null);
    if (argv.len > args.len) return;
    for (argv, 0..) |a, i| args[i] = a;
    var actions: std.c.posix_spawn_file_actions_t = undefined;
    if (std.c.posix_spawn_file_actions_init(&actions) != 0) return;
    defer _ = std.c.posix_spawn_file_actions_destroy(&actions);
    for ([_]c_int{ 0, 1, 2 }) |fd| _ = std.c.posix_spawn_file_actions_addinherit_np(&actions, fd);
    var attr: std.c.posix_spawnattr_t = undefined;
    if (std.c.posix_spawnattr_init(&attr) != 0) return;
    defer _ = std.c.posix_spawnattr_destroy(&attr);
    if (!defaultTermSignals(&attr)) return;
    if (std.c.posix_spawnattr_setflags(&attr, .{ .SETEXEC = true, .CLOEXEC_DEFAULT = true, .SETSIGDEF = true }) != 0) return;
    var pid: std.c.pid_t = 0;
    _ = std.c.posix_spawn(&pid, argv[0], &actions, &attr, &args, std.c.environ);
}

/// A listening socket of this process on an ephemeral port of the loopback address `host`, for tests.
const TestListener = struct { fd: c_int, port: u16 };

fn testListenerOn(host: logic.Addr) !TestListener {
    const v6 = host == .v6;
    const fd = std.c.socket(if (v6) std.c.AF.INET6 else std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = std.c.close(fd);
    var a4: std.c.sockaddr.in = .{ .port = 0, .addr = if (v6) 0 else @bitCast(host.v4) };
    var a6: std.c.sockaddr.in6 = .{ .port = 0, .addr = if (v6) host.v6 else @splat(0), .flowinfo = 0, .scope_id = 0 };
    const sa: *std.c.sockaddr = if (v6) @ptrCast(&a6) else @ptrCast(&a4);
    var len: std.c.socklen_t = if (v6) @sizeOf(@TypeOf(a6)) else @sizeOf(@TypeOf(a4));
    if (std.c.bind(fd, sa, len) != 0) return error.BindFailed;
    if (std.c.listen(fd, 4) != 0) return error.ListenFailed;
    if (std.c.getsockname(fd, sa, &len) != 0) return error.NameFailed;
    return .{ .fd = fd, .port = std.mem.bigToNative(u16, if (v6) a6.port else a4.port) };
}

fn testListener() !TestListener {
    return testListenerOn(logic.loopback);
}

test "listeners: finds the TCP listener this process opened, and the name filter keeps only sushi" {
    const l = try testListener();
    defer _ = std.c.close(l.fd);
    var buf: [64]logic.Listener = undefined;
    const found = for (listeners(&buf, null)) |x| {
        if (x.port == l.port) break x;
    } else return error.ListenerNotFound;
    try std.testing.expectEqual(selfPid(), found.pid);
    for (listeners(&buf, "sushi")) |x| try std.testing.expect(x.port != l.port);
    var exe: [std.fs.max_path_bytes]u8 = undefined;
    const me = std.fs.path.basename(exeOfPid(selfPid(), &exe).?);
    var seen = false;
    for (listeners(&buf, me)) |x| {
        if (x.port == l.port) seen = true;
    }
    try std.testing.expect(seen);
}

test "listeners: one listener is listed once, and portInUse sees it" {
    const l = try testListener();
    defer _ = std.c.close(l.fd);
    try std.testing.expect(portInUse(l.port));
    var buf: [64]logic.Listener = undefined;
    var hits: usize = 0;
    for (listeners(&buf, null)) |x| {
        if (x.port == l.port and x.pid == selfPid()) hits += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), hits);
}

test "listeners: finds a loopback listener past 2048 open FDs" {
    const rlimit_nofile: c_int = 8;
    const Rlimit = extern struct { cur: u64, max: u64 };
    const RL = struct {
        extern "c" fn getrlimit(resource: c_int, rlp: *Rlimit) c_int;
        extern "c" fn setrlimit(resource: c_int, rlp: *const Rlimit) c_int;
    };
    const need_fds = 2060;
    const want_cur: u64 = 2200;
    var orig: Rlimit = undefined;
    const raised = if (RL.getrlimit(rlimit_nofile, &orig) == 0 and orig.cur < want_cur) blk: {
        const next: Rlimit = .{ .cur = @min(want_cur, orig.max), .max = orig.max };
        if (next.cur < want_cur or RL.setrlimit(rlimit_nofile, &next) != 0) break :blk false;
        break :blk true;
    } else false;
    defer if (raised) {
        _ = RL.setrlimit(rlimit_nofile, &orig);
    };

    const devnull = std.c.open("/dev/null", .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (devnull < 0) return error.OpenFailed;
    defer _ = std.c.close(devnull);

    var extra_fds: [need_fds]c_int = undefined;
    var opened: usize = 0;
    defer for (extra_fds[0..opened]) |fd| {
        _ = std.c.close(fd);
    };
    while (opened < need_fds) : (opened += 1) {
        const fd = std.c.dup(devnull);
        if (fd < 0) return error.SkipZigTest;
        extra_fds[opened] = fd;
    }

    const l = try testListener();
    defer _ = std.c.close(l.fd);
    try std.testing.expect(l.fd > 2048);

    var exe: [std.fs.max_path_bytes]u8 = undefined;
    const me = std.fs.path.basename(exeOfPid(selfPid(), &exe).?);
    var buf: [64]logic.Listener = undefined;
    var seen = false;
    for (listeners(&buf, me)) |x| {
        if (x.port == l.port and x.pid == selfPid()) seen = true;
    }
    try std.testing.expect(seen);
}

test "listeners: carry the address the socket is bound to" {
    var lo6: [16]u8 = @splat(0);
    lo6[15] = 1;
    for ([_]logic.Addr{ logic.loopback, .{ .v6 = lo6 } }) |host| {
        const l = testListenerOn(host) catch |e| switch (e) {
            error.SocketFailed, error.BindFailed => continue,
            else => return e,
        };
        defer _ = std.c.close(l.fd);
        var buf: [64]logic.Listener = undefined;
        const found = for (listeners(&buf, null)) |x| {
            if (x.port == l.port) break x;
        } else return error.ListenerNotFound;
        try std.testing.expectEqualDeep(host, found.addr);
    }
}

test "portInUse: a closed port is free" {
    const l = try testListener();
    _ = std.c.close(l.fd);
    try std.testing.expect(!portInUse(l.port));
}

test "runCapture: output and exit code of a short program, and a program that cannot start" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(std.testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/out.txt", .{dir}, 0);
    try std.testing.expectEqual(@as(?u8, 3), runCapture(&.{ "/bin/sh", "-c", "echo out; echo err >&2; exit 3" }, path));
    var text: [64]u8 = undefined;
    var f = try std.Io.Dir.cwd().openFile(std.testing.io, path, .{});
    defer f.close(std.testing.io);
    const n = try f.readPositionalAll(std.testing.io, &text, 0);
    try std.testing.expectEqualStrings("out\nerr\n", text[0..n]);
    try std.testing.expectEqual(@as(?u8, null), runCapture(&.{"/no/such/program"}, path));
}

test "acquireLock: a second holder is refused while the first lives, in this process or another" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(std.testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/bar.lock", .{dir}, 0);
    try std.testing.expect(acquireLock(path));
    try std.testing.expect(!acquireLock(path));
    try std.testing.expectEqual(@as(?u8, 1), runCapture(&.{ "/usr/bin/perl", "-e", "use Fcntl qw(:flock); open(my $f, '>>', $ARGV[0]) or exit 2; exit(flock($f, LOCK_EX|LOCK_NB) ? 0 : 1)", path }, "/dev/null"));
}

test "pid file: written, verified against the process table, and swept when stale" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    const home = home_buf[0..try tmp.dir.realPath(io, &home_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = pidFilePath(&path_buf, home, "t.pid").?;

    var exe_buf: [std.fs.max_path_bytes]u8 = undefined;
    const self_exe = exeOfPid(selfPid(), &exe_buf).?;
    const base = std.fs.path.basename(self_exe);
    try writePid(io, home, path, .{ .pid = selfPid(), .port = 18801 });
    try std.testing.expectEqual(selfPid(), verifiedPid(io, path, base, false).?.pid);
    try std.testing.expect(verifiedPid(io, path, "no-such-program", false) == null);
    try std.testing.expect(verifiedPid(io, path, base, false) == null);

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = "garbage" });
    try std.testing.expect(verifiedPid(io, path, base, false) == null);
    try expectError(error.FileNotFound, std.Io.Dir.cwd().openFile(io, path, .{}));
}

test "spawnDetached: the program leads a session of its own, with the arguments it was given" {
    const pid = try spawnDetached(&.{ "/bin/sleep", "30" }, false);
    defer {
        terminate(pid);
        _ = std.c.waitpid(pid, null, 0);
    }
    try std.testing.expectEqual(pid, getsid(pid));
    try std.testing.expect(getsid(pid) != getsid(0));
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    try std.testing.expectEqualStrings("sleep", std.fs.path.basename(exeOfPid(pid, &buf).?));
    var args: [args_cap]u8 = undefined;
    const got = argsOfPid(pid, &args).?;
    try std.testing.expect(std.mem.indexOf(u8, got, "/bin/sleep\x0030\x00") != null);
}

test "spawnDetached and runCapture: reset ignored SIGTERM and SIGINT to default" {
    const ign: std.posix.Sigaction = .{ .handler = .{ .handler = std.posix.SIG.IGN }, .mask = std.posix.sigemptyset(), .flags = 0 };
    var old_term: std.posix.Sigaction = undefined;
    var old_int: std.posix.Sigaction = undefined;
    std.posix.sigaction(.TERM, &ign, &old_term);
    std.posix.sigaction(.INT, &ign, &old_int);
    defer {
        std.posix.sigaction(.TERM, &old_term, null);
        std.posix.sigaction(.INT, &old_int, null);
    }

    try std.testing.expectEqual(@as(?u8, 0), runCapture(&.{
        "/usr/bin/perl",
        "-e",
        "exit(($SIG{TERM} // '') eq 'IGNORE' || ($SIG{INT} // '') eq 'IGNORE' ? 1 : 0)",
    }, "/dev/null"));

    const pid = try spawnDetached(&.{ "/bin/sleep", "30" }, false);
    var reaped = false;
    defer if (!reaped) {
        kill(pid);
        _ = std.c.waitpid(pid, null, 0);
    };
    terminate(pid);
    var status: c_int = 0;
    for (0..200) |_| {
        const got = std.c.waitpid(pid, &status, std.c.W.NOHANG);
        if (got == pid) {
            reaped = true;
            break;
        }
        std.Io.sleep(std.testing.io, .fromMilliseconds(10), .real) catch {};
    }
    try std.testing.expect(reaped);
    const bits: u32 = @bitCast(status);
    try std.testing.expectEqual(@as(u32, @intCast(@backingInt(std.posix.SIG.TERM))), bits & 0x7f);
}

test "realPath: a Homebrew bin symlink resolves into the keg, where the sibling sushi and the Cellar check live" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.createDirPath(io, "Cellar/sushi/1.0/libexec");
    try tmp.dir.createDirPath(io, "bin");
    try tmp.dir.writeFile(io, .{ .sub_path = "Cellar/sushi/1.0/libexec/sushibar", .data = "" });
    var target_buf: [std.fs.max_path_bytes]u8 = undefined;
    const target = try std.fmt.bufPrintSentinel(&target_buf, "{s}/Cellar/sushi/1.0/libexec/sushibar", .{root}, 0);
    var link_buf: [std.fs.max_path_bytes]u8 = undefined;
    const link = try std.fmt.bufPrintSentinel(&link_buf, "{s}/bin/sushibar", .{root}, 0);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(target.ptr, link.ptr));

    var real_buf: [std.fs.max_path_bytes]u8 = undefined;
    const real = realPath(&real_buf, link).?;
    try std.testing.expectEqualStrings(target, real);
    var sib: [std.fs.max_path_bytes]u8 = undefined;
    const sushi = logic.siblingPath(&sib, real, "sushi").?;
    try std.testing.expect(std.mem.endsWith(u8, sushi, "/Cellar/sushi/1.0/libexec/sushi"));
    try std.testing.expect(logic.isBrewKeg(sushi));
    try std.testing.expect(realPath(&real_buf, "/no/such/path") == null);
}
