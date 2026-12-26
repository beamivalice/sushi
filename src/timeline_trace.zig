//! Opt-in cross-boundary CPU / GPU / SSD timeline tracer (`SUSHI_TIMELINE_TRACE=<path.jsonl>`).
//!
//! Emits `sushi.timeline.v1` JSONL spans aligned to the macOS `CLOCK_UPTIME_RAW` nanosecond clock
//! (the exact same hardware clock behind Metal's `GPUStartTime` / `GPUEndTime`), consumable by
//! `metal-xray stream-analyze` and Perfetto (`ui.perfetto.dev`).
//!
//! Zero cost when `SUSHI_TIMELINE_TRACE` is unset: every hook checks a single cached atomic byte.
const std = @import("std");
const builtin = @import("builtin");
const split = @import("unit_split.zig");
const cooler_call = @import("cooler_call.zig");
const wired_pin = @import("wired_pin.zig");
const log = @import("log.zig");

extern "c" fn clock_gettime_nsec_np(clock_id: c_int) u64;
extern "c" fn atexit(func: *const fn () callconv(.c) void) c_int;
extern "c" fn _dyld_get_image_header(image_index: u32) ?*const anyopaque;
extern "c" fn _dyld_get_image_vmaddr_slide(image_index: u32) isize;
extern "c" fn _NSGetExecutablePath(buf: [*]u8, bufsize: *u32) c_int;

// Mach APIs for `phys_footprint` (`TASK_VM_INFO`) and opt-in arm64 CPU frame-pointer sampling.
const kern_return_t = c_int;
const mach_port_t = u32;
extern "c" fn pthread_mach_thread_np(thread: std.c.pthread_t) mach_port_t;
extern "c" fn pthread_get_stackaddr_np(thread: std.c.pthread_t) usize;
extern "c" fn pthread_get_stacksize_np(thread: std.c.pthread_t) usize;
extern "c" fn pthread_cond_timedwait_relative_np(cv: *std.c.pthread_cond_t, mutex: *std.c.pthread_mutex_t, timeout: *const std.c.timespec) c_int;
extern "c" fn mach_thread_self() mach_port_t;
extern "c" fn task_info(target_task: mach_port_t, flavor: u32, info_out: *anyopaque, count: *u32) kern_return_t;
extern "c" fn thread_suspend(target_thread: mach_port_t) kern_return_t;
extern "c" fn thread_resume(target_thread: mach_port_t) kern_return_t;
extern "c" fn thread_get_state(target_thread: mach_port_t, flavor: c_int, old_state: *anyopaque, count: *u32) kern_return_t;
extern "c" fn mach_vm_read_overwrite(target_task: mach_port_t, address: u64, size: u64, data: u64, outsize: *u64) kern_return_t;
extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;
extern "c" fn setpriority(which: c_int, who: u32, prio: c_int) c_int;
extern "c" fn getpid() c_int;
extern "c" fn proc_pidinfo(pid: c_int, flavor: c_int, arg: u64, buffer: ?*anyopaque, size: c_int) c_int;
extern "c" fn mach_port_names(
    task: mach_port_t,
    names: *?[*]u32,
    names_cnt: *u32,
    types: *?[*]u32,
    types_cnt: *u32,
) kern_return_t;
extern "c" fn vm_deallocate(target_task: mach_port_t, address: usize, size: usize) kern_return_t;

const PROC_PIDLISTFDS: c_int = 1;
const ProcFdInfo = extern struct {
    proc_fd: i32,
    proc_fdtype: u32,
};

const QOS_CLASS_BACKGROUND: u32 = 0x09;
const PRIO_DARWIN_THREAD: c_int = 3;
const PRIO_DARWIN_BG: c_int = 0x1000;

fn pinBackgroundQos() void {
    if (comptime builtin.os.tag != .macos) return;
    _ = pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
    _ = setpriority(PRIO_DARWIN_THREAD, 0, PRIO_DARWIN_BG);
}

const TASK_VM_INFO: u32 = 22;
const TASK_VM_INFO_COUNT: u32 = 88;
const ARM_THREAD_STATE64: c_int = 6;
const ARM_THREAD_STATE64_COUNT: u32 = 68;

pub const PassPhase = struct {
    kind: Kind = .other,
    active_slots: u16 = 0,
    total_rows: u16 = 0,
    verify_rows: u16 = 0,

    pub const Kind = enum(u8) {
        other = 0,
        load = 1,
        prefill = 2,
        decode = 3,
        mtp_draft = 4,
        mtp_verify = 5,
        decode_verify_mixed = 6,
        vision = 7,

        pub fn label(self: Kind) []const u8 {
            return switch (self) {
                .other => "other",
                .load => "load",
                .prefill => "prefill",
                .decode => "decode",
                .mtp_draft => "mtp_draft",
                .mtp_verify => "mtp_verify",
                .decode_verify_mixed => "decode_verify_mixed",
                .vision => "vision",
            };
        }
    };
};

/// macOS `<time.h>` `CLOCK_UPTIME_RAW` (= `mach_absolute_time` in ns, matching Metal `GPUStartTime`).
const CLOCK_UPTIME_RAW: c_int = 8;

/// 0 = uninitialized, 1 = disabled, 2 = active
var state: std.atomic.Value(u8) = .init(0);
/// 0 = uninitialized, 1 = disabled, 2 = relaxed (0), 3 = precise (1)
var dispatch_state: std.atomic.Value(u8) = .init(0);
/// 0 = uninitialized, 1 = disabled, 2 = slabs/pool/weight/vision/guard (`SUSHI_TIMELINE_MEM=1|slabs`),
/// 3 = full including `array_new`/`array_free` (`SUSHI_TIMELINE_MEM=all|arrays` or `SUSHI_TIMELINE_MEM_ARRAYS=1`).
var mem_state: std.atomic.Value(u8) = .init(0);
/// 0 = uninitialized, 1 = disabled (`0`), 2 = fast lifecycle (`1`), 3 = deep corruption (`>=2`)
var mem_guard_level: std.atomic.Value(u8) = .init(0);
var guard_faults: std.atomic.Value(u64) = .init(0);
var mu: std.c.pthread_mutex_t = .{};

pub const DispatchFlag = struct {
    index: u32,
    value: bool,
};

pub const DispatchInt = struct {
    index: u32,
    value: i32,
};
var fd: c_int = -1;
var atexit_registered: bool = false;
const BUF_CAP: usize = 262144;
var buf_a: [BUF_CAP]u8 = undefined;
var buf_b: [BUF_CAP]u8 = undefined;
var active_buf: *[BUF_CAP]u8 = &buf_a;
var active_len: usize = 0;
var drain_buf: *[BUF_CAP]u8 = &buf_b;
var drain_len: usize = 0;
var writer_thread: ?std.Thread = null;
// Producers retain mu across drain waits. The writer only needs drain_mu,
// so no other producer can refill active_buf during a flush or shutdown.
var drain_mu: std.c.pthread_mutex_t = .{};
var writer_stop: bool = false;
var flush_cv: std.c.pthread_cond_t = .{};
var drained_cv: std.c.pthread_cond_t = .{};
var dropped_records: std.atomic.Value(u64) = .init(0);

/// Fast-path check: single acquire load once initialized.
pub inline fn enabled() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_enabled", @TypeOf(enabled), .{});
    const s = state.load(.acquire);
    if (s != 0) return s == 2;
    return initFromEnv();
}

/// Optional Metal 4 per-dispatch timestamp granularity (`0 = relaxed`, `1 = precise`, `null = disabled`).
/// Controlled by `SUSHI_TIMELINE_DISPATCH` (`1`/`true`/`precise` -> 1, `relaxed` -> 0) when `SUSHI_TIMELINE_TRACE` is set.
pub inline fn dispatchGranularity() ?u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_dispatchGranularity", @TypeOf(dispatchGranularity), .{});
    if (!enabled()) return null;
    const d = dispatch_state.load(.acquire);
    if (d != 0) return switch (d) {
        2 => 0,
        3 => 1,
        else => null,
    };
    return initDispatchFromEnv();
}

/// Fast-path check for per-dispatch Metal 4 GPU kernel tracing + live FC metadata capture.
pub inline fn dispatchEnabled() bool {
    return dispatchGranularity() != null;
}

fn parseBoolEnv(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const v = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (v.len == 0 or std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false")) {
        return false;
    }
    return true;
}

/// Fast-path check for opt-in `mem.life` lifecycle event streaming (`SUSHI_TIMELINE_MEM=1|slabs|all|arrays`).
/// Requires `SUSHI_TIMELINE_TRACE` to be active; single atomic acquire load once initialized.
pub inline fn memTraceEnabled() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_memTraceEnabled", @TypeOf(memTraceEnabled), .{});
    if (!enabled()) return false;
    const m = mem_state.load(.acquire);
    if (m != 0) return m >= 2;
    return initMemFromEnv() >= 2;
}

/// Fast-path check for opt-in per-`Array` (`array_new`/`array_free`) lifecycle events.
/// Disabled by default under `SUSHI_TIMELINE_MEM=1` to avoid multi-GB per-op array floods;
/// enabled via `SUSHI_TIMELINE_MEM=all|arrays` or `SUSHI_TIMELINE_MEM_ARRAYS=1`.
pub inline fn memArrayTraceEnabled() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_memArrayTraceEnabled", @TypeOf(memArrayTraceEnabled), .{});
    if (!enabled()) return false;
    const m = mem_state.load(.acquire);
    if (m != 0) return m == 3;
    return initMemFromEnv() == 3;
}

fn initMemFromEnv() u8 {
    const raw = std.c.getenv("SUSHI_TIMELINE_MEM") orelse {
        mem_state.store(1, .release);
        return 1;
    };
    const v = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (v.len == 0 or std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false")) {
        mem_state.store(1, .release);
        return 1;
    }
    const want_arrays = std.ascii.eqlIgnoreCase(v, "all") or
        std.ascii.eqlIgnoreCase(v, "arrays") or
        parseBoolEnv("SUSHI_TIMELINE_MEM_ARRAYS");
    const mode: u8 = if (want_arrays) 3 else 2;
    mem_state.store(mode, .release);
    return mode;
}

/// Cached guard level parsed once from `SUSHI_MEM_GUARD`:
/// `0` = off (100% zero-cost), `1` = fast lifecycle guards, `2` = deep corruption guards
/// (redzone canaries, GPU WAF poison, Metal 4 `mem.bind`, residency/pin unmap race checks).
pub inline fn memGuardLevel() u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_memGuardLevel", @TypeOf(memGuardLevel), .{});
    const raw = mem_guard_level.load(.acquire);
    if (raw != 0) return raw - 1;
    return initMemGuardFromEnv();
}

/// Fast-path check for opt-in runtime memory safety guard (`SUSHI_MEM_GUARD>=1`).
/// Zero cost when unset: single atomic acquire load once initialized.
pub inline fn memGuardEnabled() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_memGuardEnabled", @TypeOf(memGuardEnabled), .{});
    return memGuardLevel() >= 1;
}

/// Fast-path check for deep runtime memory corruption guards (`SUSHI_MEM_GUARD>=2`).
/// Zero cost when `0` or `1`: single atomic acquire load once initialized.
pub inline fn memGuardDeepEnabled() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_memGuardDeepEnabled", @TypeOf(memGuardDeepEnabled), .{});
    return memGuardLevel() >= 2;
}

fn parseMemGuardLevel(raw: ?[*:0]const u8) u8 {
    const ptr = raw orelse return 0;
    const v = std.mem.trim(u8, std.mem.span(ptr), " \t\r\n");
    if (v.len == 0 or std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false")) {
        return 0;
    }
    if (std.ascii.eqlIgnoreCase(v, "deep") or std.ascii.eqlIgnoreCase(v, "full")) return 2;
    if (std.fmt.parseInt(u8, v, 10)) |n| {
        return if (n >= 2) 2 else if (n == 1) 1 else 0;
    } else |_| {}
    return 1;
}

fn initMemGuardFromEnv() u8 {
    const lvl = parseMemGuardLevel(std.c.getenv("SUSHI_MEM_GUARD"));
    mem_guard_level.store(lvl + 1, .release);
    return lvl;
}

/// Total runtime memory guard faults detected since process/test start (`SUSHI_MEM_GUARD=1`).
pub fn guardFaultCount() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_guardFaultCount", @TypeOf(guardFaultCount), .{});
    return guard_faults.load(.acquire);
}

pub fn noteGuardFault() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_noteGuardFault", @TypeOf(noteGuardFault), .{});
    _ = guard_faults.fetchAdd(1, .acq_rel);
}

fn initDispatchFromEnv() ?u8 {
    const raw = std.c.getenv("SUSHI_TIMELINE_DISPATCH") orelse {
        dispatch_state.store(1, .release);
        return null;
    };
    const v = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (v.len == 0 or std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "off") or std.ascii.eqlIgnoreCase(v, "false")) {
        dispatch_state.store(1, .release);
        return null;
    }
    if (std.ascii.eqlIgnoreCase(v, "relaxed")) {
        dispatch_state.store(2, .release);
        return 0;
    }
    dispatch_state.store(3, .release);
    return 1;
}

/// Current monotonic timestamp in nanoseconds aligned with Metal `GPUStartTime * 1e9`.
pub inline fn nowNs() u64 {
    if (builtin.os.tag == .macos) {
        return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    }
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn initFromEnv() bool {
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    const cur = state.load(.acquire);
    if (cur != 0) return cur == 2;

    const raw = std.c.getenv("SUSHI_TIMELINE_TRACE") orelse {
        state.store(1, .release);
        return false;
    };
    const path = std.mem.span(raw);
    if (path.len == 0) {
        state.store(1, .release);
        return false;
    }
    const opened = std.c.open(raw, .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .TRUNC = true,
    }, @as(std.c.mode_t, 0o600));
    if (opened < 0) {
        state.store(1, .release);
        return false;
    }
    fd = opened;
    active_buf = &buf_a;
    drain_buf = &buf_b;
    active_len = 0;
    drain_len = 0;
    startWriterLocked();
    if (!atexit_registered) {
        _ = atexit(&flushAtExit);
        atexit_registered = true;
    }
    state.store(2, .release);
    recordMemModulesLocked();
    return true;
}

/// Emit one `mem.modules` record carrying the main executable's Mach-O ASLR load address,
/// slide, and binary path so `insight mem --binary` passes the exact `-l <image_load_addr>` to `atos`.
fn formatMemModules(line_buf: *[1536]u8) ?[]const u8 {
    const ts_ns = nowNs();
    var image_load_addr: u64 = 0;
    var vmaddr_slide: u64 = 0;
    var path_buf: [1024]u8 = undefined;
    var binary_path: []const u8 = "";
    if (comptime builtin.os.tag == .macos) {
        if (_dyld_get_image_header(0)) |hdr| {
            image_load_addr = @intFromPtr(hdr);
        }
        vmaddr_slide = @bitCast(_dyld_get_image_vmaddr_slide(0));
        var sz: u32 = @intCast(path_buf.len);
        if (_NSGetExecutablePath(&path_buf, &sz) == 0) {
            binary_path = std.mem.sliceTo(&path_buf, 0);
        }
    }
    var pos: usize = 0;
    appendFmt(
        line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":0,\"lane\":\"mem\",\"event\":\"mem.modules\",\"tid\":\"mem\",\"layer\":-1,\"bytes\":0,\"meta\":{{\"image_load_addr\":{d},\"vmaddr_slide\":{d},\"binary_path\":\"",
        .{ ts_ns, image_load_addr, vmaddr_slide },
    ) catch return null;
    appendJsonEscaped(line_buf, &pos, binary_path) catch return null;
    appendFmt(line_buf, &pos, "\"}}}}\n", .{}) catch return null;
    return line_buf[0..pos];
}

/// Caller holds `mu` (used inside `initFromEnv` right after activating trace output).
fn recordMemModulesLocked() void {
    if (fd < 0) return;
    var line_buf: [1536]u8 = undefined;
    const line = formatMemModules(&line_buf) orelse return;
    if (writer_stop or line.len > BUF_CAP) {
        flushLocked();
        _ = writeAllFd(fd, line);
        return;
    }
    if (active_len + line.len > BUF_CAP) drainLocked(false);
    @memcpy(active_buf[active_len..][0..line.len], line);
    active_len += line.len;
}

/// Emit `mem.modules` on demand (e.g. from unit tests that open a trace via `openPathForTest`).
pub fn recordMemModules() void {
    if (!enabled()) return;
    var line_buf: [1536]u8 = undefined;
    const line = formatMemModules(&line_buf) orelse {
        noteDropped();
        return;
    };
    appendLine(line);
}

fn startWriterLocked() void {
    if (writer_thread != null) return;
    writer_stop = false;
    writer_thread = std.Thread.spawn(.{}, writerLoop, .{}) catch null;
}

fn writerLoop() void {
    pinBackgroundQos();
    _ = std.c.pthread_mutex_lock(&drain_mu);
    defer _ = std.c.pthread_mutex_unlock(&drain_mu);
    while (true) {
        while (drain_len == 0 and !writer_stop) {
            _ = std.c.pthread_cond_wait(&flush_cv, &drain_mu);
        }
        if (drain_len == 0) return;
        const bytes = drain_buf[0..drain_len];
        _ = std.c.pthread_mutex_unlock(&drain_mu);

        // A nonzero drain_len reserves this buffer until the write completes.
        if (!writeAllFd(fd, bytes)) _ = dropped_records.fetchAdd(1, .monotonic);

        _ = std.c.pthread_mutex_lock(&drain_mu);
        drain_len = 0;
        _ = std.c.pthread_cond_signal(&drained_cv);
    }
}

fn stopWriterAndFlush() void {
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    flushLocked();
    _ = std.c.pthread_mutex_lock(&drain_mu);
    writer_stop = true;
    _ = std.c.pthread_cond_signal(&flush_cv);
    _ = std.c.pthread_mutex_unlock(&drain_mu);
    if (writer_thread) |t| t.join();
    writer_thread = null;
}

fn flushAtExit() callconv(.c) void {
    stopSampler(true);
    stopWriterAndFlush();
}

fn writeAllFd(dst_fd: c_int, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(dst_fd, data[off..].ptr, data.len - off);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn waitForDrainLocked() void {
    while (drain_len != 0) {
        _ = std.c.pthread_cond_wait(&drained_cv, &drain_mu);
    }
}

/// Caller holds mu. Only one producer can wait on drained_cv at a time.
fn drainLocked(sync: bool) void {
    if (writer_thread == null) {
        if (fd >= 0 and active_len != 0 and !writeAllFd(fd, active_buf[0..active_len]))
            _ = dropped_records.fetchAdd(1, .monotonic);
        active_len = 0;
        return;
    }
    _ = std.c.pthread_mutex_lock(&drain_mu);
    defer _ = std.c.pthread_mutex_unlock(&drain_mu);
    waitForDrainLocked();
    if (active_len == 0) return;
    std.mem.swap(*[BUF_CAP]u8, &active_buf, &drain_buf);
    drain_len = active_len;
    active_len = 0;
    _ = std.c.pthread_cond_signal(&flush_cv);
    if (sync) waitForDrainLocked();
}

fn flushLocked() void {
    drainLocked(true);
}

/// Number of dropped records/flushes due to buffer overflow or I/O errors since process/test start.
pub fn droppedCount() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_droppedCount", @TypeOf(droppedCount), .{});
    return dropped_records.load(.acquire);
}

pub fn noteDropped() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_noteDropped", @TypeOf(noteDropped), .{});
    _ = dropped_records.fetchAdd(1, .monotonic);
}

/// Flush any buffered JSONL records to disk. Safe to call when disabled.
pub fn flush() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_flush", @TypeOf(flush), .{});
    if (state.load(.acquire) != 2) return;
    _ = std.c.pthread_mutex_lock(&sample_mu);
    flushSamplesLocked();
    _ = std.c.pthread_mutex_unlock(&sample_mu);
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    flushLocked();
}

/// Append a pre-formatted batch of complete JSONL lines under a single mutex acquisition.
pub fn appendBatch(chunk: []const u8) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_appendBatch", @TypeOf(appendBatch), .{chunk});
    if (chunk.len == 0 or state.load(.acquire) != 2) return;
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    if (fd < 0) return;
    // After teardown no future flush is guaranteed.
    if (writer_stop or chunk.len > BUF_CAP) {
        flushLocked();
        if (!writeAllFd(fd, chunk)) {
            noteDropped();
        }
        return;
    }
    if (active_len + chunk.len > BUF_CAP) drainLocked(false);
    @memcpy(active_buf[active_len..][0..chunk.len], chunk);
    active_len += chunk.len;
}

fn appendLine(line: []const u8) void {
    appendBatch(line);
}

/// Record a GPU hardware command-buffer pass span (`span` in seconds from Metal `GPUStartTime`/`GPUEndTime`).
pub fn recordGpuPass(start_s: f64, end_s: f64, phase: u8) void {
    recordGpuPassWithDropped(start_s, end_s, phase, 0);
}

/// Record a GPU hardware command-buffer pass span plus optional dropped dispatch timestamp count.
pub fn recordGpuPassWithDropped(start_s: f64, end_s: f64, phase: u8, dropped_dispatches: u32) void {
    recordGpuPassWithPhase(start_s, end_s, phase, .{}, dropped_dispatches);
}

/// Record a GPU hardware command-buffer pass span with rich `PassPhase` metadata and dropped dispatch count.
pub fn recordGpuPassWithPhase(start_s: f64, end_s: f64, phase: u8, pp: PassPhase, dropped_dispatches: u32) void {
    if (!enabled()) return;
    if (!std.math.isFinite(start_s) or !std.math.isFinite(end_s)) return;
    if (start_s <= 0 or end_s <= start_s or end_s >= 1e10) return;
    const ts_ns: u64 = @intFromFloat(start_s * 1e9);
    const dur_ns: u64 = @intFromFloat((end_s - start_s) * 1e9);
    var line_buf: [512]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"gpu\",\"event\":\"gpu.pass\",\"tid\":\"gpu0\",\"layer\":-1,\"bytes\":0,\"meta\":{{\"phase\":{d}",
        .{ ts_ns, dur_ns, phase },
    ) catch {
        noteDropped();
        return;
    };
    if (pp.kind != .other) {
        appendFmt(
            &line_buf,
            &pos,
            ",\"req_phase\":\"{s}\",\"active_slots\":{d},\"total_rows\":{d},\"verify_rows\":{d}",
            .{ pp.kind.label(), pp.active_slots, pp.total_rows, pp.verify_rows },
        ) catch {
            noteDropped();
            return;
        };
    }
    if (dropped_dispatches > 0) {
        appendFmt(&line_buf, &pos, ",\"dropped_dispatches\":{d}", .{dropped_dispatches}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

fn appendJsonEscaped(buf: []u8, pos: *usize, s: []const u8) error{NoSpaceLeft}!void {
    for (s) |ch| {
        switch (ch) {
            '"', '\\' => {
                if (pos.* + 2 > buf.len) return error.NoSpaceLeft;
                buf[pos.*] = '\\';
                buf[pos.* + 1] = ch;
                pos.* += 2;
            },
            '\n', '\r', '\t' => {
                if (pos.* + 1 > buf.len) return error.NoSpaceLeft;
                buf[pos.*] = ' ';
                pos.* += 1;
            },
            else => {
                if (ch < 0x20) continue;
                if (pos.* + 1 > buf.len) return error.NoSpaceLeft;
                buf[pos.*] = ch;
                pos.* += 1;
            },
        }
    }
}

fn appendFmt(buf: []u8, pos: *usize, comptime fmt: []const u8, args: anytype) error{NoSpaceLeft}!void {
    const out = std.fmt.bufPrint(buf[pos.*..], fmt, args) catch return error.NoSpaceLeft;
    pos.* += out.len;
}

/// Record a once-per-PSO dictionary definition (`gpu.pso_def`) mapping `pso_id` -> kernel name, live FCs, and PSO limits.
pub fn recordPsoDef(
    pso_id: u32,
    kernel: []const u8,
    pso_max_threads: usize,
    pso_tg_bytes: usize,
    fc_flags: []const DispatchFlag,
    fc_ints: []const DispatchInt,
) void {
    if (!enabled()) return;
    const ts_ns = nowNs();
    var line_buf: [1536]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":0,\"lane\":\"gpu\",\"event\":\"gpu.pso_def\",\"tid\":\"gpu0\",\"layer\":-1,\"bytes\":0,\"meta\":{{\"pso_id\":{d},\"kernel\":\"",
        .{ ts_ns, pso_id },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, kernel) catch {
        noteDropped();
        return;
    };
    appendFmt(
        &line_buf,
        &pos,
        "\",\"pso_max_threads\":{d},\"pso_tg_bytes\":{d}",
        .{ pso_max_threads, pso_tg_bytes },
    ) catch {
        noteDropped();
        return;
    };
    if (fc_flags.len > 0) {
        appendFmt(&line_buf, &pos, ",\"fc_flags\":{{", .{}) catch {
            noteDropped();
            return;
        };
        for (fc_flags, 0..) |f, i| {
            if (i > 0) appendFmt(&line_buf, &pos, ",", .{}) catch {
                noteDropped();
                return;
            };
            appendFmt(&line_buf, &pos, "\"{d}\":{}", .{ f.index, f.value }) catch {
                noteDropped();
                return;
            };
        }
        appendFmt(&line_buf, &pos, "}}", .{}) catch {
            noteDropped();
            return;
        };
    }
    if (fc_ints.len > 0) {
        appendFmt(&line_buf, &pos, ",\"fc_ints\":{{", .{}) catch {
            noteDropped();
            return;
        };
        for (fc_ints, 0..) |ci, i| {
            if (i > 0) appendFmt(&line_buf, &pos, ",", .{}) catch {
                noteDropped();
                return;
            };
            appendFmt(&line_buf, &pos, "\"{d}\":{d}", .{ ci.index, ci.value }) catch {
                noteDropped();
                return;
            };
        }
        appendFmt(&line_buf, &pos, "}}", .{}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Format a compact dictionary-referenced `gpu.dispatch` line into `buf` (for lock-free per-CB batching).
pub fn formatGpuDispatchRef(
    buf: []u8,
    ts_ns: u64,
    dur_ns: u64,
    phase: u8,
    pso_id: u32,
    dag_level: u32,
    granularity: u8,
    grid: [3]usize,
    tg: [3]usize,
    groups: bool,
) ?[]const u8 {
    return formatGpuDispatchRefWithPhase(buf, ts_ns, dur_ns, phase, .{}, pso_id, dag_level, granularity, grid, tg, groups);
}

/// Format a compact dictionary-referenced `gpu.dispatch` line with rich `PassPhase` metadata.
pub fn formatGpuDispatchRefWithPhase(
    buf: []u8,
    ts_ns: u64,
    dur_ns: u64,
    phase: u8,
    pp: PassPhase,
    pso_id: u32,
    dag_level: u32,
    granularity: u8,
    grid: [3]usize,
    tg: [3]usize,
    groups: bool,
) ?[]const u8 {
    var pos: usize = 0;
    appendFmt(
        buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"gpu\",\"event\":\"gpu.dispatch\",\"tid\":\"gpu0\",\"layer\":-1,\"bytes\":0,\"meta\":{{\"pso_id\":{d},\"phase\":{d},\"dag_level\":{d},\"granularity\":{d},\"grid\":[{d},{d},{d}],\"tg\":[{d},{d},{d}],\"groups\":{}",
        .{ ts_ns, dur_ns, pso_id, phase, dag_level, granularity, grid[0], grid[1], grid[2], tg[0], tg[1], tg[2], groups },
    ) catch {
        noteDropped();
        return null;
    };
    if (pp.kind != .other) {
        appendFmt(
            buf,
            &pos,
            ",\"req_phase\":\"{s}\",\"active_slots\":{d},\"total_rows\":{d},\"verify_rows\":{d}",
            .{ pp.kind.label(), pp.active_slots, pp.total_rows, pp.verify_rows },
        ) catch {
            noteDropped();
            return null;
        };
    }
    appendFmt(buf, &pos, "}}}}\n", .{}) catch {
        noteDropped();
        return null;
    };
    return buf[0..pos];
}

/// Record a single hardware-timed Metal 4 compute dispatch with inline FC and PSO metadata.
pub fn recordGpuDispatch(
    ts_ns: u64,
    dur_ns: u64,
    phase: u8,
    kernel: []const u8,
    grid: [3]usize,
    tg: [3]usize,
    groups: bool,
    pso_max_threads: usize,
    pso_tg_bytes: usize,
    fc_flags: []const DispatchFlag,
    fc_ints: []const DispatchInt,
) void {
    if (!enabled()) return;
    var line_buf: [1536]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"gpu\",\"event\":\"gpu.dispatch\",\"tid\":\"gpu0\",\"layer\":-1,\"bytes\":0,\"meta\":{{\"kernel\":\"",
        .{ ts_ns, dur_ns },
    ) catch return;
    appendJsonEscaped(&line_buf, &pos, kernel) catch return;
    appendFmt(
        &line_buf,
        &pos,
        "\",\"phase\":{d},\"grid\":[{d},{d},{d}],\"tg\":[{d},{d},{d}],\"groups\":{},\"pso_max_threads\":{d},\"pso_tg_bytes\":{d}",
        .{ phase, grid[0], grid[1], grid[2], tg[0], tg[1], tg[2], groups, pso_max_threads, pso_tg_bytes },
    ) catch return;
    if (fc_flags.len > 0) {
        appendFmt(&line_buf, &pos, ",\"fc_flags\":{{", .{}) catch return;
        for (fc_flags, 0..) |f, i| {
            if (i > 0) appendFmt(&line_buf, &pos, ",", .{}) catch return;
            appendFmt(&line_buf, &pos, "\"{d}\":{}", .{ f.index, f.value }) catch return;
        }
        appendFmt(&line_buf, &pos, "}}", .{}) catch return;
    }
    if (fc_ints.len > 0) {
        appendFmt(&line_buf, &pos, ",\"fc_ints\":{{", .{}) catch return;
        for (fc_ints, 0..) |ci, i| {
            if (i > 0) appendFmt(&line_buf, &pos, ",", .{}) catch return;
            appendFmt(&line_buf, &pos, "\"{d}\":{d}", .{ ci.index, ci.value }) catch return;
        }
        appendFmt(&line_buf, &pos, "}}", .{}) catch return;
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch return;
    appendLine(line_buf[0..pos]);
}

const DarwinStatfs = extern struct {
    f_bsize: u32,
    f_iosize: i32,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: [2]i32,
    f_owner: u32,
    f_type: u32,
    f_flags: u32,
    f_fssubtype: u32,
    f_fstypename: [16]u8,
    f_mntonname: [1024]u8,
    f_mntfromname: [1024]u8,
    f_flags_ext: u32,
    f_reserved: [7]u32,
};
extern "c" fn fstatfs(fd: c_int, buf: *DarwinStatfs) c_int;

var next_batch_id: std.atomic.Value(u64) = .init(1);

/// Monotonic batch ID for correlating multi-worker FillPool `ssd.pread` spans.
pub inline fn nextBatchId() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_nextBatchId", @TypeOf(nextBatchId), .{});
    return next_batch_id.fetchAdd(1, .monotonic);
}

/// Derive a short physical-device label (e.g. `"disk3s5"` or `"default"`) from an open fd.
/// Intended for setup-time or trace-enabled lazy caching, never uncached hot paths.
pub fn fdDevLabel(fd_in: std.c.fd_t, buf: *[32]u8) []const u8 {
    if (comptime builtin.os.tag != .macos) return "default";
    if (fd_in < 0) return "default";
    var st: DarwinStatfs = undefined;
    if (fstatfs(fd_in, &st) != 0) return "default";
    const raw = std.mem.sliceTo(&st.f_mntfromname, 0);
    if (raw.len == 0) return "default";
    const base = if (std.mem.lastIndexOfScalar(u8, raw, '/')) |idx| raw[idx + 1 ..] else raw;
    if (base.len == 0) return "default";
    const n = @min(base.len, buf.len);
    @memcpy(buf[0..n], base[0..n]);
    return buf[0..n];
}

/// Record an SSD `pread` executed by an `expert_io.FillPool` worker.
pub fn recordSsdPread(worker: usize, ts_ns: u64, dur_ns: u64, delivered: usize, direct: bool, issued: usize) void {
    recordSsdPreadEx(worker, ts_ns, dur_ns, -1, delivered, direct, issued, "", null);
}

/// Extended SSD `pread` span with layer, device label, and FillPool batch correlation ID.
pub fn recordSsdPreadEx(
    worker: usize,
    ts_ns: u64,
    dur_ns: u64,
    layer: i32,
    delivered: usize,
    direct: bool,
    issued: usize,
    dev: []const u8,
    batch_id: ?u64,
) void {
    if (!enabled()) return;
    var line_buf: [512]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"ssd\",\"event\":\"ssd.pread\",\"tid\":\"fill-{d}\",\"layer\":{d},\"bytes\":{d},\"meta\":{{\"direct\":{},\"issued\":{d}",
        .{ ts_ns, dur_ns, worker, layer, delivered, direct, issued },
    ) catch {
        noteDropped();
        return;
    };
    if (dev.len > 0) {
        appendFmt(&line_buf, &pos, ",\"dev\":\"", .{}) catch {
            noteDropped();
            return;
        };
        appendJsonEscaped(&line_buf, &pos, dev) catch {
            noteDropped();
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            noteDropped();
            return;
        };
    }
    if (batch_id) |bid| {
        appendFmt(&line_buf, &pos, ",\"batch_id\":{d}", .{bid}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a CPU bounce-buffer copy / reshuffle inside a FillPool worker.
pub fn recordBounceCopy(worker: usize, ts_ns: u64, dur_ns: u64, bytes: usize) void {
    recordBounceCopyEx(worker, ts_ns, dur_ns, -1, bytes, 0);
}

/// Extended CPU bounce-buffer copy span with layer and `tileMajor` reshuffle breakdown.
pub fn recordBounceCopyEx(worker: usize, ts_ns: u64, dur_ns: u64, layer: i32, bytes: usize, reshuffle_ns: u64) void {
    if (!enabled() or dur_ns == 0) return;
    var line_buf: [320]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"cpu\",\"event\":\"cpu.bounce_copy\",\"tid\":\"fill-{d}\",\"layer\":{d},\"bytes\":{d}",
        .{ ts_ns, dur_ns, worker, layer, bytes },
    ) catch {
        noteDropped();
        return;
    };
    if (reshuffle_ns > 0) {
        appendFmt(&line_buf, &pos, ",\"meta\":{{\"reshuffle_ns\":{d}}}", .{reshuffle_ns}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a causal stall waiting for a streamed expert slab on `layer`.
pub fn recordSlabWait(layer: i32, dur_ns: u64, bytes: u64) void {
    recordSlabWaitEx(layer, dur_ns, bytes, null, null, "");
}

/// Record a causal stall waiting for a streamed expert slab on `layer` with optional cache hit/miss counts.
pub fn recordSlabWaitHits(layer: i32, dur_ns: u64, bytes: u64, hits: ?u64, misses: ?u64) void {
    recordSlabWaitEx(layer, dur_ns, bytes, hits, misses, "");
}

/// Extended causal slab-wait span with optional cache hit/miss counts and overlap mode.
pub fn recordSlabWaitEx(layer: i32, dur_ns: u64, bytes: u64, hits: ?u64, misses: ?u64, overlap_mode: []const u8) void {
    if (!enabled() or dur_ns == 0) return;
    const end_ns = nowNs();
    const ts_ns = if (end_ns >= dur_ns) end_ns - dur_ns else 0;
    var line_buf: [448]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"gpu\",\"event\":\"gpu.wait_slab\",\"tid\":\"main\",\"layer\":{d},\"bytes\":{d}",
        .{ ts_ns, dur_ns, layer, bytes },
    ) catch {
        noteDropped();
        return;
    };
    if (hits != null or misses != null or overlap_mode.len > 0) {
        appendFmt(&line_buf, &pos, ",\"meta\":{{", .{}) catch {
            noteDropped();
            return;
        };
        var first = true;
        if (hits) |h| {
            appendFmt(&line_buf, &pos, "\"hits\":{d}", .{h}) catch {
                noteDropped();
                return;
            };
            first = false;
        }
        if (misses) |m| {
            appendFmt(&line_buf, &pos, "{s}\"misses\":{d}", .{ if (first) "" else ",", m }) catch {
                noteDropped();
                return;
            };
            first = false;
        }
        if (overlap_mode.len > 0) {
            appendFmt(&line_buf, &pos, "{s}\"overlap_mode\":\"", .{if (first) "" else ","}) catch {
                noteDropped();
                return;
            };
            appendJsonEscaped(&line_buf, &pos, overlap_mode) catch {
                noteDropped();
                return;
            };
            appendFmt(&line_buf, &pos, "\"", .{}) catch {
                noteDropped();
                return;
            };
        }
        appendFmt(&line_buf, &pos, "}}", .{}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a host expert-routing decision (`cpu.expert_route`) with cache, swap/bias, eviction, and prefetch metrics.
pub fn recordExpertRoute(
    layer: i32,
    dur_ns: u64,
    hits: u64,
    misses: u64,
    flips: u64,
    mean_dlogit: f64,
    starved: u64,
    evictions: u64,
    pf_hit: u64,
    pf_wasted: u64,
    pf_late: u64,
    overlap_mode: []const u8,
) void {
    if (!enabled()) return;
    const end_ns = nowNs();
    const ts_ns = if (end_ns >= dur_ns) end_ns - dur_ns else 0;
    const safe_dlogit: f64 = if (std.math.isFinite(mean_dlogit)) mean_dlogit else 0.0;
    var line_buf: [576]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"cpu\",\"event\":\"cpu.expert_route\",\"tid\":\"main\",\"layer\":{d},\"bytes\":0,\"meta\":{{\"hits\":{d},\"misses\":{d},\"flips\":{d},\"mean_dlogit\":{d:.6},\"starved\":{d},\"evictions\":{d},\"pf_hit\":{d},\"pf_wasted\":{d},\"pf_late\":{d}",
        .{ ts_ns, dur_ns, layer, hits, misses, flips, safe_dlogit, starved, evictions, pf_hit, pf_wasted, pf_late },
    ) catch {
        noteDropped();
        return;
    };
    if (overlap_mode.len > 0) {
        appendFmt(&line_buf, &pos, ",\"overlap_mode\":\"", .{}) catch {
            noteDropped();
            return;
        };
        appendJsonEscaped(&line_buf, &pos, overlap_mode) catch {
            noteDropped();
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Snapshot of KV offload SLRU pool tiers, hit/miss counters, prefetch efficacy, and speculative waste (`mem.kv_pool`).
pub const KvPoolTraceSnap = struct {
    protected_pages: u64 = 0,
    probation_pages: u64 = 0,
    spec_quarantine_pages: u64 = 0,
    pinned_tail_pages: u64 = 0,
    dirty_pages: u64 = 0,
    total_pages: u64 = 0,
    protected_hits: u64 = 0,
    probation_hits: u64 = 0,
    quarantine_hits: u64 = 0,
    pinned_hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    scan_mode: bool = false,
    pf_issued: u64 = 0,
    pf_hit: u64 = 0,
    pf_evicted_unused: u64 = 0,
    spec_rejected_bytes: u64 = 0,
    spec_unaccepted_write_bytes: u64 = 0,
};

/// Record a demand KV offload P0 `preadBatch` span (`ssd.kv_p0_pread`).
pub fn recordKvP0Pread(
    ts_ns: u64,
    dur_ns: u64,
    layer: i32,
    bytes: u64,
    pages: u64,
    iovecs: u64,
    gap_bytes: u64,
    workers: u32,
    dev: []const u8,
) void {
    if (!enabled()) return;
    var line_buf: [512]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"ssd\",\"event\":\"ssd.kv_p0_pread\",\"tid\":\"kv-p0\",\"layer\":{d},\"bytes\":{d},\"meta\":{{\"pages\":{d},\"iovecs\":{d},\"gap_bytes\":{d},\"workers\":{d}",
        .{ ts_ns, dur_ns, layer, bytes, pages, iovecs, gap_bytes, workers },
    ) catch {
        noteDropped();
        return;
    };
    if (dev.len > 0) {
        appendFmt(&line_buf, &pos, ",\"dev\":\"", .{}) catch {
            noteDropped();
            return;
        };
        appendJsonEscaped(&line_buf, &pos, dev) catch {
            noteDropped();
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a KV offload P1 background prefetch span or governor skip marker (`ssd.kv_p1_prefetch`).
/// Allows `dur_ns == 0` when `skipped_reason.len > 0`.
pub fn recordKvP1Prefetch(
    ts_ns: u64,
    dur_ns: u64,
    layer: i32,
    bytes: u64,
    pages: u64,
    dev: []const u8,
    skipped_reason: []const u8,
) void {
    if (!enabled()) return;
    if (dur_ns == 0 and skipped_reason.len == 0) return;
    var line_buf: [512]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"ssd\",\"event\":\"ssd.kv_p1_prefetch\",\"tid\":\"kv-p1\",\"layer\":{d},\"bytes\":{d},\"meta\":{{\"pages\":{d}",
        .{ ts_ns, dur_ns, layer, bytes, pages },
    ) catch {
        noteDropped();
        return;
    };
    if (dev.len > 0) {
        appendFmt(&line_buf, &pos, ",\"dev\":\"", .{}) catch {
            noteDropped();
            return;
        };
        appendJsonEscaped(&line_buf, &pos, dev) catch {
            noteDropped();
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            noteDropped();
            return;
        };
    }
    if (skipped_reason.len > 0) {
        appendFmt(&line_buf, &pos, ",\"skipped_reason\":\"", .{}) catch {
            noteDropped();
            return;
        };
        appendJsonEscaped(&line_buf, &pos, skipped_reason) catch {
            noteDropped();
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a KV offload P2 background dirty-page flush (`ssd.kv_p2_flush`).
pub fn recordKvP2Flush(
    ts_ns: u64,
    dur_ns: u64,
    bytes: u64,
    pages: u64,
    dirty_pct: f64,
    yielded_ns: u64,
    dev: []const u8,
) void {
    if (!enabled()) return;
    const safe_dirty: f64 = if (std.math.isFinite(dirty_pct)) dirty_pct else 0.0;
    var line_buf: [512]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"ssd\",\"event\":\"ssd.kv_p2_flush\",\"tid\":\"kv-p2\",\"layer\":-1,\"bytes\":{d},\"meta\":{{\"pages\":{d},\"dirty_pct\":{d:.2},\"yielded_ns\":{d}",
        .{ ts_ns, dur_ns, bytes, pages, safe_dirty, yielded_ns },
    ) catch {
        noteDropped();
        return;
    };
    if (dev.len > 0) {
        appendFmt(&line_buf, &pos, ",\"dev\":\"", .{}) catch {
            noteDropped();
            return;
        };
        appendJsonEscaped(&line_buf, &pos, dev) catch {
            noteDropped();
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a CPU KV-page resolve span (`cpu.kv_resolve`) with Direct-LUT / hit-miss / signal timestamp metadata.
pub fn recordKvResolve(
    ts_ns: u64,
    dur_ns: u64,
    layer: i32,
    direct_lut: bool,
    hits: u64,
    misses: u64,
    signal_ts_ns: u64,
) void {
    if (!enabled()) return;
    var line_buf: [448]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"cpu\",\"event\":\"cpu.kv_resolve\",\"tid\":\"kv-resolve\",\"layer\":{d},\"bytes\":0,\"meta\":{{\"direct_lut\":{},\"hits\":{d},\"misses\":{d},\"signal_ts_ns\":{d}}}}}\n",
        .{ ts_ns, dur_ns, layer, direct_lut, hits, misses, signal_ts_ns },
    ) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a GPU KV-ready wait boundary (`gpu.kv_wait_ready`).
/// Allows `dur_ns == 0` when `signal_ts_ns != null` so positive-slack non-stalling waits are recorded.
pub fn recordKvWaitReady(ts_ns: u64, dur_ns: u64, layer: i32, signal_ts_ns: ?u64) void {
    if (!enabled()) return;
    if (dur_ns == 0 and signal_ts_ns == null) return;
    var line_buf: [320]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"gpu\",\"event\":\"gpu.kv_wait_ready\",\"tid\":\"main\",\"layer\":{d},\"bytes\":0",
        .{ ts_ns, dur_ns, layer },
    ) catch {
        noteDropped();
        return;
    };
    if (signal_ts_ns) |sig| {
        appendFmt(&line_buf, &pos, ",\"meta\":{{\"signal_ts_ns\":{d}}}", .{sig}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a KV offload pool state snapshot (`lane: "mem"`, `event: "mem.kv_pool"`).
pub fn recordKvPoolSnapshot(layer: i32, snap: KvPoolTraceSnap) void {
    if (!enabled()) return;
    const ts_ns = nowNs();
    var line_buf: [768]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":0,\"lane\":\"mem\",\"event\":\"mem.kv_pool\",\"tid\":\"kv-pool\",\"layer\":{d},\"bytes\":0,\"meta\":{{\"protected_pages\":{d},\"probation_pages\":{d},\"spec_quarantine_pages\":{d},\"pinned_tail_pages\":{d},\"dirty_pages\":{d},\"total_pages\":{d},\"protected_hits\":{d},\"probation_hits\":{d},\"quarantine_hits\":{d},\"pinned_hits\":{d},\"misses\":{d},\"evictions\":{d},\"scan_mode\":{},\"pf_issued\":{d},\"pf_hit\":{d},\"pf_evicted_unused\":{d},\"spec_rejected_bytes\":{d},\"spec_unaccepted_write_bytes\":{d}}}}}\n",
        .{
            ts_ns,
            layer,
            snap.protected_pages,
            snap.probation_pages,
            snap.spec_quarantine_pages,
            snap.pinned_tail_pages,
            snap.dirty_pages,
            snap.total_pages,
            snap.protected_hits,
            snap.probation_hits,
            snap.quarantine_hits,
            snap.pinned_hits,
            snap.misses,
            snap.evictions,
            snap.scan_mode,
            snap.pf_issued,
            snap.pf_hit,
            snap.pf_evicted_unused,
            snap.spec_rejected_bytes,
            snap.spec_unaccepted_write_bytes,
        },
    ) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a CPU-side boundary span (`cpu.verify_build`, `cpu.ple_sync`, `cpu.engram_wait`, etc.).
pub fn recordCpuSpan(event: []const u8, dur_ns: u64, layer: i32) void {
    if (!enabled() or dur_ns == 0) return;
    const end_ns = nowNs();
    const ts_ns = if (end_ns >= dur_ns) end_ns - dur_ns else 0;
    var line_buf: [320]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"cpu\",\"event\":\"",
        .{ ts_ns, dur_ns },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, event) catch {
        noteDropped();
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"tid\":\"main\",\"layer\":{d},\"bytes\":0}}\n", .{layer}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record an arbitrary SSD span (`ssd.kvp_read`, `ssd.kvp_write`, `ssd.prefix_read`, etc.).
pub fn recordSsdSpan(event: []const u8, dur_ns: u64, layer: i32, bytes: u64) void {
    if (!enabled() or dur_ns == 0) return;
    const end_ns = nowNs();
    const ts_ns = if (end_ns >= dur_ns) end_ns - dur_ns else 0;
    var line_buf: [320]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"ssd\",\"event\":\"",
        .{ ts_ns, dur_ns },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, event) catch {
        noteDropped();
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"tid\":\"ssd\",\"layer\":{d},\"bytes\":{d}}}\n", .{ layer, bytes }) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record an RDMA collective span (`rdma.allreduce`, `rdma.allgather`) on `lane: "rdma"`, `tid: "rdma0"`.
pub fn recordRdmaSpan(event: []const u8, ts_ns: u64, dur_ns: u64, layer: i32, bytes: u64) void {
    if (!enabled()) return;
    var line_buf: [320]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"rdma\",\"event\":\"",
        .{ ts_ns, dur_ns },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, event) catch {
        noteDropped();
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"tid\":\"rdma0\",\"layer\":{d},\"bytes\":{d}}}\n", .{ layer, bytes }) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

pub const ProcessVmStats = struct {
    phys_footprint: u64 = 0,
    rss_bytes: u64 = 0,
    compressed_bytes: u64 = 0,
};

/// Query process `phys_footprint`, `rss_bytes`, and `compressed_bytes` on macOS via Mach `TASK_VM_INFO`.
pub fn processVmStats() ProcessVmStats {
    if (comptime builtin.os.tag != .macos) return .{};
    const TaskVmInfo = extern struct {
        virtual_size: u64,
        region_count: i32,
        page_size: i32,
        resident_size: u64,
        resident_size_peak: u64,
        device: u64,
        device_peak: u64,
        internal: u64,
        internal_peak: u64,
        external: u64,
        external_peak: u64,
        reusable: u64,
        reusable_peak: u64,
        purgeable_volatile_pmap: u64,
        purgeable_volatile_resident: u64,
        purgeable_volatile_virtual: u64,
        compressed: u64,
        compressed_peak: u64,
        compressed_lifetime: u64,
        phys_footprint: u64,
        _pad: [64]u32,
    };
    var info: TaskVmInfo = std.mem.zeroes(TaskVmInfo);
    var count: u32 = TASK_VM_INFO_COUNT;
    if (task_info(std.c.mach_task_self(), TASK_VM_INFO, &info, &count) != 0) return .{};
    return .{
        .phys_footprint = info.phys_footprint,
        .rss_bytes = info.resident_size,
        .compressed_bytes = info.compressed,
    };
}

/// Query process `phys_footprint` on macOS via Mach `TASK_VM_INFO`.
pub fn processPhysFootprint() u64 {
    return processVmStats().phys_footprint;
}

/// Query live open file descriptor count on macOS via `proc_pidinfo(PROC_PIDLISTFDS)`.
/// Intended strictly for `timeline_trace.enabled()` snapshot points.
pub fn processOpenFds() u64 {
    if (comptime builtin.os.tag != .macos) return 0;
    const pid = getpid();
    var stack_buf: [512]ProcFdInfo = undefined;
    const stack_bytes: c_int = @intCast(@sizeOf(@TypeOf(stack_buf)));
    const got = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, &stack_buf, stack_bytes);
    if (got <= 0) return 0;
    if (got < stack_bytes) return @intCast(@divTrunc(got, @as(c_int, @sizeOf(ProcFdInfo))));
    const need = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, null, 0);
    if (need <= 0) return @intCast(@divTrunc(got, @as(c_int, @sizeOf(ProcFdInfo))));
    const alloc_len: usize = @intCast(need);
    const heap_buf = std.heap.c_allocator.alignedAlloc(u8, .fromByteUnits(@alignOf(ProcFdInfo)), alloc_len) catch
        return @intCast(@divTrunc(got, @as(c_int, @sizeOf(ProcFdInfo))));
    defer std.heap.c_allocator.free(heap_buf);
    const got2 = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, heap_buf.ptr, @intCast(alloc_len));
    if (got2 <= 0) return @intCast(@divTrunc(got, @as(c_int, @sizeOf(ProcFdInfo))));
    return @intCast(@divTrunc(got2, @as(c_int, @sizeOf(ProcFdInfo))));
}

/// Query live Mach port count for this task via `mach_port_names` and immediately `vm_deallocate`
/// both kernel-allocated out-of-line arrays so zero VM pages or Mach port rights leak.
pub fn processMachPortCount() u64 {
    if (comptime builtin.os.tag != .macos) return 0;
    const task = std.c.mach_task_self();
    var names: ?[*]u32 = null;
    var names_cnt: u32 = 0;
    var types: ?[*]u32 = null;
    var types_cnt: u32 = 0;
    if (mach_port_names(task, &names, &names_cnt, &types, &types_cnt) != 0) return 0;
    if (names) |p| {
        if (names_cnt > 0) _ = vm_deallocate(task, @intFromPtr(p), @as(usize, names_cnt) * @sizeOf(u32));
    }
    if (types) |p| {
        if (types_cnt > 0) _ = vm_deallocate(task, @intFromPtr(p), @as(usize, types_cnt) * @sizeOf(u32));
    }
    return names_cnt;
}

/// Enriched memory snapshot payload for `recordMemSnapshotFull` (`insight mem` v0.15.0 schema).
pub const MemSnapshotExtra = struct {
    metal_alloc: u64 = 0,
    ledger_committed: u64 = 0,
    ledger_budget: u64 = 0,
    tail_leased: u64 = 0,
    kv_bytes: u64 = 0,
    weights_pinned: u64 = 0,
    weights_unpinned: u64 = 0,
    pool_live: u64 = 0,
    pool_free: u64 = 0,
    pool_requested: u64 = 0,
    pool_misses: u64 = 0,
    pool_allocs: u64 = 0,
    pool_trims: u64 = 0,
    arena_cap: u64 = 0,
    arena_hwm: u64 = 0,
    mapped_total: u64 = 0,
    mapped_retired: u64 = 0,
    live_arrays: u64 = 0,
    active_reqs: u32 = 0,
    parked_bytes: u64 = 0,
    vision_attach: u64 = 0,
    wired_limit: u64 = 0,
};

/// Record a memory-subsystem snapshot (`lane: "mem"`, `event: "mem.snapshot"`) with live `phys_footprint`.
pub fn recordMemSnapshot(tag: []const u8, metal_alloc: u64, ledger_committed: u64, tail_leased: u64, kv_bytes: u64) void {
    if (!enabled()) return;
    const ts_ns = nowNs();
    const phys = processPhysFootprint();
    var line_buf: [512]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":0,\"lane\":\"mem\",\"event\":\"mem.snapshot\",\"tid\":\"mem\",\"layer\":-1,\"bytes\":{d},\"meta\":{{\"tag\":\"",
        .{ ts_ns, phys },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, tag) catch {
        noteDropped();
        return;
    };
    appendFmt(
        &line_buf,
        &pos,
        "\",\"phys_footprint\":{d},\"metal_alloc\":{d},\"ledger_committed\":{d},\"tail_leased\":{d},\"kv_bytes\":{d}}}}}\n",
        .{ phys, metal_alloc, ledger_committed, tail_leased, kv_bytes },
    ) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Optional Cooler-unit callback registered once by `tensor/core.st()` so `recordMemSnapshotFull`
/// automatically fills Cooler pool/arena/mapped/array/Metal counters from any caller unit without
/// pulling `tensor/core.zig` into leaf units (e.g. `gen-metallib`, `kv_disk_*`).
pub const CoolerSnapshotProvider = *const fn (*MemSnapshotExtra) void;
var cooler_snapshot_provider: std.atomic.Value(?*const anyopaque) = .init(null);

pub fn setCoolerSnapshotProvider(provider: ?CoolerSnapshotProvider) void {
    if (comptime split.call_cooler_extern) return;
    cooler_snapshot_provider.store(if (provider) |p| @ptrCast(p) else null, .release);
}

/// Record an enriched memory-subsystem snapshot (`lane: "mem"`, `event: "mem.snapshot"`) carrying
/// all 28 forensic counters (`phys_footprint`, `rss_bytes`, `compressed_bytes`, `open_fds`, `mach_ports`,
/// `wired_limit`, Cooler pool/arena/mapped/array counters, ledger, weights, KV, parked, vision, active_reqs).
pub fn recordMemSnapshotFull(tag: []const u8, extra_in: MemSnapshotExtra) void {
    if (!enabled()) return;
    if (comptime split.call_cooler_extern) {
        cooler_call.callTyped("tl_recordMemSnapshotFull", @TypeOf(recordMemSnapshotFull), .{ tag, extra_in });
        return;
    }
    var extra = extra_in;
    if (cooler_snapshot_provider.load(.acquire)) |raw| {
        const fill: CoolerSnapshotProvider = @ptrCast(@alignCast(raw));
        const caller_supplied_cooler = extra.pool_live != 0 or extra.pool_free != 0 or extra.pool_requested != 0 or
            extra.arena_cap != 0 or extra.mapped_total != 0 or extra.live_arrays != 0;
        if (!caller_supplied_cooler) fill(&extra);
    }
    if (extra.weights_pinned == 0 and extra.weights_unpinned == 0) {
        extra.weights_pinned = wired_pin.weightsPinnedBytes();
        extra.weights_unpinned = wired_pin.weightsUnpinnedBytes();
    }
    if (extra.wired_limit == 0) {
        const wl = wired_pin.wireLimitsNow();
        if (wl.iogpu_mb > 0) extra.wired_limit = wl.iogpu_mb << 20;
    }
    const ts_ns = nowNs();
    const vm = processVmStats();
    const open_fds = processOpenFds();
    const mach_ports = processMachPortCount();
    var line_buf: [1536]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":0,\"lane\":\"mem\",\"event\":\"mem.snapshot\",\"tid\":\"mem\",\"layer\":-1,\"bytes\":{d},\"meta\":{{\"tag\":\"",
        .{ ts_ns, vm.phys_footprint },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, tag) catch {
        noteDropped();
        return;
    };
    appendFmt(
        &line_buf,
        &pos,
        "\",\"phys_footprint\":{d},\"metal_alloc\":{d},\"ledger_committed\":{d},\"ledger_budget\":{d},\"tail_leased\":{d},\"kv_bytes\":{d},\"weights_pinned\":{d},\"weights_unpinned\":{d},\"pool_live\":{d},\"pool_free\":{d},\"pool_requested\":{d},\"pool_misses\":{d},\"pool_allocs\":{d},\"pool_trims\":{d},\"arena_cap\":{d},\"arena_hwm\":{d},\"mapped_total\":{d},\"mapped_retired\":{d},\"live_arrays\":{d},\"open_fds\":{d},\"mach_ports\":{d},\"active_reqs\":{d},\"parked_bytes\":{d},\"vision_attach\":{d},\"rss_bytes\":{d},\"compressed_bytes\":{d},\"wired_limit\":{d}}}}}\n",
        .{
            vm.phys_footprint,
            extra.metal_alloc,
            extra.ledger_committed,
            extra.ledger_budget,
            extra.tail_leased,
            extra.kv_bytes,
            extra.weights_pinned,
            extra.weights_unpinned,
            extra.pool_live,
            extra.pool_free,
            extra.pool_requested,
            extra.pool_misses,
            extra.pool_allocs,
            extra.pool_trims,
            extra.arena_cap,
            extra.arena_hwm,
            extra.mapped_total,
            extra.mapped_retired,
            extra.live_arrays,
            open_fds,
            mach_ports,
            extra.active_reqs,
            extra.parked_bytes,
            extra.vision_attach,
            vm.rss_bytes,
            vm.compressed_bytes,
            extra.wired_limit,
        },
    ) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Compact lifecycle event payload for opt-in `SUSHI_TIMELINE_MEM=1` / `SUSHI_MEM_GUARD>=1` (`event: "mem.life"`).
pub const MemLifeEvent = struct {
    op: []const u8,
    id: u64 = 0,
    gen: u32 = 0,
    ptr: u64 = 0,
    bytes: u64 = 0,
    tag: []const u8 = "",
    pc: u64 = 0,
    sched_done_seq: u64 = 0,
    last_use_seq: u64 = 0,
    for_host: ?bool = null,
    open_seq: u64 = 0,
    reason: []const u8 = "",
    offset: ?u64 = null,
    expected: ?u64 = null,
    actual: ?u64 = null,
    cb_seq: ?u64 = null,
    gpu_addr: ?u64 = null,
    kernel: []const u8 = "",
};

fn emitMemLifeLine(ev: MemLifeEvent) void {
    const ts_ns = nowNs();
    var line_buf: [1024]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":0,\"lane\":\"mem\",\"event\":\"mem.life\",\"tid\":\"mem\",\"layer\":-1,\"bytes\":{d},\"meta\":{{\"op\":\"",
        .{ ts_ns, ev.bytes },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, ev.op) catch {
        noteDropped();
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"id\":{d}", .{ev.id}) catch {
        noteDropped();
        return;
    };
    if (ev.gen != 0) {
        appendFmt(&line_buf, &pos, ",\"gen\":{d}", .{ev.gen}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.ptr != 0) {
        appendFmt(&line_buf, &pos, ",\"ptr\":{d}", .{ev.ptr}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.tag.len > 0) {
        appendFmt(&line_buf, &pos, ",\"tag\":\"", .{}) catch {
            noteDropped();
            return;
        };
        appendJsonEscaped(&line_buf, &pos, ev.tag) catch {
            noteDropped();
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.pc != 0) {
        appendFmt(&line_buf, &pos, ",\"pc\":{d}", .{ev.pc}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.sched_done_seq != 0 or ev.last_use_seq != 0) {
        appendFmt(
            &line_buf,
            &pos,
            ",\"sched_done_seq\":{d},\"last_use_seq\":{d}",
            .{ ev.sched_done_seq, ev.last_use_seq },
        ) catch {
            noteDropped();
            return;
        };
    }
    if (ev.for_host) |fh| {
        appendFmt(&line_buf, &pos, ",\"for_host\":{}", .{fh}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.open_seq != 0) {
        appendFmt(&line_buf, &pos, ",\"open_seq\":{d}", .{ev.open_seq}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.reason.len > 0) {
        appendFmt(&line_buf, &pos, ",\"reason\":\"", .{}) catch {
            noteDropped();
            return;
        };
        appendJsonEscaped(&line_buf, &pos, ev.reason) catch {
            noteDropped();
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.offset) |off| {
        appendFmt(&line_buf, &pos, ",\"offset\":{d}", .{off}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.expected) |exp| {
        appendFmt(&line_buf, &pos, ",\"expected\":{d}", .{exp}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.actual) |act| {
        appendFmt(&line_buf, &pos, ",\"actual\":{d}", .{act}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.cb_seq) |cb| {
        appendFmt(&line_buf, &pos, ",\"cb_seq\":{d}", .{cb}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.gpu_addr) |ga| {
        appendFmt(&line_buf, &pos, ",\"gpu_addr\":{d}", .{ga}) catch {
            noteDropped();
            return;
        };
    }
    if (ev.kernel.len > 0) {
        appendFmt(&line_buf, &pos, ",\"kernel\":\"", .{}) catch {
            noteDropped();
            return;
        };
        appendJsonEscaped(&line_buf, &pos, ev.kernel) catch {
            noteDropped();
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            noteDropped();
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a lifecycle event (`lane: "mem"`, `event: "mem.life"`) when `SUSHI_TIMELINE_MEM=1` is active.
pub fn recordMemLife(ev: MemLifeEvent) void {
    if (!memTraceEnabled()) return;
    emitMemLifeLine(ev);
}

/// Record a lifecycle event when either `SUSHI_TIMELINE_MEM` or `SUSHI_MEM_GUARD>=2` is active
/// (used for residency-set transitions `residency_add`/`residency_remove`/`commit_resident`).
pub fn recordMemLifeDeep(ev: MemLifeEvent) void {
    if (!enabled()) return;
    if (!memTraceEnabled() and !memGuardDeepEnabled()) return;
    emitMemLifeLine(ev);
}

/// Enriched guard-fault payload for `SUSHI_MEM_GUARD>=1` / `SUSHI_MEM_GUARD=2`.
pub const GuardFaultDetail = struct {
    reason: []const u8,
    tag: []const u8 = "",
    id: u64 = 0,
    gen: u32 = 0,
    ptr: u64 = 0,
    bytes: u64 = 0,
    pc: u64 = 0,
    sched_done_seq: u64 = 0,
    last_use_seq: u64 = 0,
    offset: ?u64 = null,
    expected: ?u64 = null,
    actual: ?u64 = null,
    cb_seq: ?u64 = null,
    gpu_addr: ?u64 = null,
    kernel: []const u8 = "",
};

/// Record a `SUSHI_MEM_GUARD` runtime memory safety/corruption fault (`op: "guard_fault"`) with
/// optional corruption details (`offset`, `expected`, `actual`, `cb_seq`, `gpu_addr`, `kernel`).
pub noinline fn recordGuardFaultDetail(d: GuardFaultDetail) void {
    noteGuardFault();
    if (enabled()) {
        emitMemLifeLine(.{
            .op = "guard_fault",
            .id = d.id,
            .gen = d.gen,
            .ptr = d.ptr,
            .bytes = d.bytes,
            .tag = d.tag,
            .pc = d.pc,
            .sched_done_seq = d.sched_done_seq,
            .last_use_seq = d.last_use_seq,
            .reason = d.reason,
            .offset = d.offset,
            .expected = d.expected,
            .actual = d.actual,
            .cb_seq = d.cb_seq,
            .gpu_addr = d.gpu_addr,
            .kernel = d.kernel,
        });
    }
    if (d.offset != null or d.expected != null or d.actual != null or d.cb_seq != null or d.gpu_addr != null or d.kernel.len > 0) {
        log.warn(
            "[mem-guard] FAULT reason={s} tag={s} id=0x{x} gen={d} ptr=0x{x} bytes={d} pc=0x{x} sched_done={d} last_use={d} off={d} exp=0x{x} act=0x{x} cb_seq={d} gpu_addr=0x{x} kernel={s}\n",
            .{
                d.reason,
                d.tag,
                d.id,
                d.gen,
                d.ptr,
                d.bytes,
                d.pc,
                d.sched_done_seq,
                d.last_use_seq,
                d.offset orelse 0,
                d.expected orelse 0,
                d.actual orelse 0,
                d.cb_seq orelse 0,
                d.gpu_addr orelse 0,
                d.kernel,
            },
        );
    } else {
        log.warn(
            "[mem-guard] FAULT reason={s} tag={s} id=0x{x} gen={d} ptr=0x{x} bytes={d} pc=0x{x} sched_done={d} last_use={d}\n",
            .{ d.reason, d.tag, d.id, d.gen, d.ptr, d.bytes, d.pc, d.sched_done_seq, d.last_use_seq },
        );
    }
}

/// Record a `SUSHI_MEM_GUARD=1` runtime memory safety fault (`op: "guard_fault"`).
/// Increments `guardFaultCount()`, emits a `mem.life` record if timeline tracing is active,
/// and logs a stderr warning with the caller PC and sequence state without corrupting memory.
pub noinline fn recordGuardFault(
    reason: []const u8,
    tag: []const u8,
    id: u64,
    gen: u32,
    ptr: u64,
    bytes: u64,
    pc: u64,
    sched_done_seq: u64,
    last_use_seq: u64,
) void {
    recordGuardFaultDetail(.{
        .reason = reason,
        .tag = tag,
        .id = id,
        .gen = gen,
        .ptr = ptr,
        .bytes = bytes,
        .pc = pc,
        .sched_done_seq = sched_done_seq,
        .last_use_seq = last_use_seq,
    });
}

/// Metal 4 per-dispatch buffer bind telemetry payload (`event: "mem.bind"`, `SUSHI_MEM_GUARD=2`).
pub const MemBindEvent = struct {
    cb_seq: u64,
    level: u32,
    dispatch: u32,
    slot: u8 = 0,
    kernel: []const u8 = "",
    gpu_addr: u64,
    bytes: u64,
    rw: []const u8 = "rw",
    inplace: bool = false,
};

/// Emit one `mem.bind` JSONL record for Metal 4 same-pass aliasing & dangling-GPUVA sweeps.
pub fn recordMemBind(ev: MemBindEvent) void {
    if (!enabled()) return;
    const ts_ns = nowNs();
    var line_buf: [768]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":0,\"lane\":\"mem\",\"event\":\"mem.bind\",\"tid\":\"gpu0\",\"layer\":-1,\"bytes\":{d},\"meta\":{{\"cb_seq\":{d},\"level\":{d},\"dispatch\":{d},\"slot\":{d},\"kernel\":\"",
        .{ ts_ns, ev.bytes, ev.cb_seq, ev.level, ev.dispatch, ev.slot },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, ev.kernel) catch {
        noteDropped();
        return;
    };
    appendFmt(
        &line_buf,
        &pos,
        "\",\"gpu_addr\":{d},\"bytes\":{d},\"rw\":\"",
        .{ ev.gpu_addr, ev.bytes },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, ev.rw) catch {
        noteDropped();
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"inplace\":{}}}}}\n", .{ev.inplace}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

// ── Opt-in in-process arm64 Mach CPU stack sampler (`SUSHI_TIMELINE_CPU_SAMPLE_US`) ──

var cpu_sampler_mu: std.c.pthread_mutex_t = .{};
var sampler_exiting = false;
var sample_mu: std.c.pthread_mutex_t = .{};
var sample_cv: std.c.pthread_cond_t = .{};
var sampler_stop = false;
var batch_buf: [16384]u8 = undefined;
var batch_len: usize = 0;
var cpu_sampler_thread: ?std.Thread = null;
var cpu_sampler_target: mach_port_t = 0;
fn flushSamplesLocked() void {
    appendBatch(batch_buf[0..batch_len]);
    batch_len = 0;
}

fn parseCpuSampleUs() u64 {
    const raw = std.c.getenv("SUSHI_TIMELINE_CPU_SAMPLE_US") orelse return 0;
    const v = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (v.len == 0) return 0;
    const us = std.fmt.parseInt(u64, v, 10) catch return 0;
    if (us == 0) return 0;
    return @max(us, 200); // floor at 200 us to bound sampling overhead
}

/// Registers the calling inference thread for opt-in `CLOCK_UPTIME_RAW` frame-pointer sampling when
/// `SUSHI_TIMELINE_TRACE` and `SUSHI_TIMELINE_CPU_SAMPLE_US` are set. Zero cost when unset.
pub fn registerMainThread() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_registerMainThread", @TypeOf(registerMainThread), .{});
    if (comptime builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return;
    if (!enabled()) return;
    const us = parseCpuSampleUs();
    if (us == 0) return;
    registerSampler(us);
}

fn registerSampler(us: u64) void {
    _ = std.c.pthread_mutex_lock(&cpu_sampler_mu);
    defer _ = std.c.pthread_mutex_unlock(&cpu_sampler_mu);
    if (sampler_exiting) return;
    const self = std.c.pthread_self();
    if (cpu_sampler_thread != null and cpu_sampler_target == pthread_mach_thread_np(self)) return;
    joinSamplerLocked();
    const top = pthread_get_stackaddr_np(self);
    const bottom = top -| pthread_get_stacksize_np(self);
    const target = mach_thread_self();
    sampler_stop = false;
    cpu_sampler_thread = std.Thread.spawn(.{}, cpuSamplerLoop, .{ target, us, bottom, top }) catch {
        _ = std.c.mach_port_deallocate(std.c.mach_task_self(), target);
        return;
    };
    cpu_sampler_target = target;
}

fn joinSamplerLocked() void {
    const th = cpu_sampler_thread orelse return;
    _ = std.c.pthread_mutex_lock(&sample_mu);
    sampler_stop = true;
    _ = std.c.pthread_cond_signal(&sample_cv);
    _ = std.c.pthread_mutex_unlock(&sample_mu);
    th.join();
    _ = std.c.mach_port_deallocate(std.c.mach_task_self(), cpu_sampler_target);
    cpu_sampler_thread = null;
    cpu_sampler_target = 0;
}

fn stopSampler(exiting: bool) void {
    if (comptime builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return;
    _ = std.c.pthread_mutex_lock(&cpu_sampler_mu);
    defer _ = std.c.pthread_mutex_unlock(&cpu_sampler_mu);
    if (exiting) sampler_exiting = true;
    joinSamplerLocked();
}

pub fn stopCpuSampler() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("tl_stopCpuSampler", @TypeOf(stopCpuSampler), .{});
    stopSampler(false);
}

/// Walk an arm64 frame-pointer chain directly from a pre-captured stack snapshot buffer
/// (zero kernel syscalls; called strictly AFTER `thread_resume(target)`).
fn walkSnapshotFrames(base_fp: u64, snap: []const u8, pcs: *[16]u64, n_pcs: *usize) void {
    var fp = base_fp;
    while (n_pcs.* < pcs.len and fp >= base_fp and (fp & 7) == 0) {
        const off = fp - base_fp;
        if (off > snap.len or snap.len - off < 16) break;
        const next_fp = std.mem.readInt(u64, snap[off..][0..8], .little);
        const ret_pc = std.mem.readInt(u64, snap[off + 8 ..][0..8], .little) & 0x0000_FFFF_FFFF_FFFF; // strip arm64e PAC bits
        if (ret_pc == 0) break;
        pcs[n_pcs.*] = ret_pc;
        n_pcs.* += 1;
        if (next_fp <= fp) break;
        fp = next_fp;
    }
}

fn cpuSamplerLoop(target: mach_port_t, us: u64, bottom: usize, top: usize) void {
    pinBackgroundQos();

    const ArmThreadState64 = extern struct {
        x: [29]u64,
        fp: u64,
        lr: u64,
        sp: u64,
        pc: u64,
        cpsr: u32,
        pad: u32,
    };
    const task = std.c.mach_task_self();
    const slide_raw = _dyld_get_image_vmaddr_slide(0);
    const slide: u64 = @bitCast(slide_raw);
    const nap: std.c.timespec = .{
        .sec = @intCast(us / std.time.us_per_s),
        .nsec = @intCast((us % std.time.us_per_s) * std.time.ns_per_us),
    };
    var stack_snap: [32768]u8 = undefined;
    var last_flush_ns: u64 = nowNs();

    _ = std.c.pthread_mutex_lock(&sample_mu);
    defer _ = std.c.pthread_mutex_unlock(&sample_mu);
    defer flushSamplesLocked();
    while (!sampler_stop) {
        _ = pthread_cond_timedwait_relative_np(&sample_cv, &sample_mu, &nap);
        if (sampler_stop) break;

        const ts_ns = nowNs();
        if (thread_suspend(target) != 0) continue;
        var st: ArmThreadState64 = undefined;
        var st_count: u32 = ARM_THREAD_STATE64_COUNT;
        const got_state = thread_get_state(target, ARM_THREAD_STATE64, &st, &st_count) == 0 and st_count == ARM_THREAD_STATE64_COUNT;

        // No locks, allocation or formatting while the target may own libc locks.
        var snap_len: usize = 0;
        if (got_state and st.fp >= bottom and st.fp < top and (st.fp & 7) == 0) {
            const want = @min(stack_snap.len, top - st.fp);
            var out_sz: u64 = 0;
            if (want >= 16 and mach_vm_read_overwrite(task, st.fp, want, @intFromPtr(&stack_snap), &out_sz) == 0)
                snap_len = @min(out_sz, want);
        }
        if (thread_resume(target) != 0) {
            noteDropped();
            break;
        }

        if (!got_state) continue;
        var pcs: [16]u64 = undefined;
        var n_pcs: usize = 0;
        if (st.pc != 0) {
            pcs[n_pcs] = st.pc & 0x0000_FFFF_FFFF_FFFF;
            n_pcs += 1;
        }
        if (snap_len >= 16) {
            walkSnapshotFrames(st.fp, stack_snap[0..snap_len], &pcs, &n_pcs);
        }

        if (n_pcs == 0) continue;
        var line_buf: [768]u8 = undefined;
        var pos: usize = 0;
        appendFmt(
            &line_buf,
            &pos,
            "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":0,\"lane\":\"cpu\",\"event\":\"cpu.stack\",\"tid\":\"main\",\"layer\":-1,\"bytes\":0,\"meta\":{{\"slide\":{d},\"pcs\":[",
            .{ ts_ns, slide },
        ) catch continue;
        for (pcs[0..n_pcs], 0..) |pc, i| {
            if (i > 0) appendFmt(&line_buf, &pos, ",", .{}) catch break;
            appendFmt(&line_buf, &pos, "{d}", .{pc}) catch break;
        }
        appendFmt(&line_buf, &pos, "]}}}}\n", .{}) catch continue;

        // Batch formatted samples locally and flush every ~12 KiB or 50 ms (~50x fewer mutex locks).
        if (batch_len + pos > batch_buf.len) {
            flushSamplesLocked();
            last_flush_ns = ts_ns;
        }
        @memcpy(batch_buf[batch_len..][0..pos], line_buf[0..pos]);
        batch_len += pos;
        if (batch_len >= 12288 or ts_ns -| last_flush_ns >= 50 * std.time.ns_per_ms) {
            flushSamplesLocked();
            last_flush_ns = ts_ns;
        }
    }
}

/// C-ABI-safe test wrapper returning `true` on success, `false` on open error.
pub fn openPathRawForTest(path_z: [*:0]const u8) bool {
    openPathForTest(path_z) catch return false;
    return true;
}

/// Test-only helper to direct timeline output to an explicit file path and reset cleanly.
pub fn openPathForTest(path_z: [*:0]const u8) !void {
    if (comptime split.call_cooler_extern) {
        comptime std.debug.assert(@import("build_options").test_seams);
        const uc = @import("unit_call.zig");
        const Fn = @TypeOf(openPathRawForTest);
        if (!uc.callTyped("sushi_cooler_test_tl_open_path_" ++ uc.abiSigHex(Fn), Fn, .{path_z})) return error.OpenFailed;
        return;
    }
    stopWriterAndFlush();
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    if (fd >= 0) {
        flushLocked();
        _ = std.c.close(fd);
        fd = -1;
    }
    const opened = std.c.open(path_z, .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .TRUNC = true,
    }, @as(std.c.mode_t, 0o600));
    if (opened < 0) return error.OpenFailed;
    fd = opened;
    active_buf = &buf_a;
    drain_buf = &buf_b;
    active_len = 0;
    drain_len = 0;
    writer_stop = false;
    dropped_records.store(0, .release);
    state.store(2, .release);
}

pub fn closeForTest() void {
    if (comptime split.call_cooler_extern) {
        comptime std.debug.assert(@import("build_options").test_seams);
        const uc = @import("unit_call.zig");
        const Fn = @TypeOf(closeForTest);
        return uc.callTyped("sushi_cooler_test_tl_close_" ++ uc.abiSigHex(Fn), Fn, .{});
    }
    stopWriterAndFlush();
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    if (fd >= 0) {
        flushLocked();
        _ = std.c.close(fd);
        fd = -1;
    }
    state.store(1, .release);
    dispatch_state.store(1, .release);
    mem_state.store(1, .release);
}

pub fn setDispatchForTest(granularity: ?u8) void {
    if (comptime split.call_cooler_extern) {
        comptime std.debug.assert(@import("build_options").test_seams);
        const uc = @import("unit_call.zig");
        const Fn = @TypeOf(setDispatchForTest);
        return uc.callTyped("sushi_cooler_test_tl_set_dispatch_" ++ uc.abiSigHex(Fn), Fn, .{granularity});
    }
    const val: u8 = if (granularity) |g| (if (g == 0) 2 else 3) else 1;
    dispatch_state.store(val, .release);
}

pub fn setMemTraceForTest(on: bool) void {
    if (comptime split.call_cooler_extern) {
        comptime std.debug.assert(@import("build_options").test_seams);
        const uc = @import("unit_call.zig");
        const Fn = @TypeOf(setMemTraceForTest);
        return uc.callTyped("sushi_cooler_test_tl_set_mem_trace_" ++ uc.abiSigHex(Fn), Fn, .{on});
    }
    mem_state.store(if (on) 2 else 1, .release);
}

pub fn setMemArrayTraceForTest(on: bool) void {
    if (comptime split.call_cooler_extern) {
        comptime std.debug.assert(@import("build_options").test_seams);
        const uc = @import("unit_call.zig");
        const Fn = @TypeOf(setMemArrayTraceForTest);
        return uc.callTyped("sushi_cooler_test_tl_set_mem_array_trace_" ++ uc.abiSigHex(Fn), Fn, .{on});
    }
    mem_state.store(if (on) 3 else 2, .release);
}

pub fn setMemGuardLevelForTest(level: u8) void {
    if (comptime split.call_cooler_extern) {
        comptime std.debug.assert(@import("build_options").test_seams);
        const uc = @import("unit_call.zig");
        const Fn = @TypeOf(setMemGuardLevelForTest);
        return uc.callTyped("sushi_cooler_test_tl_set_mem_guard_level_" ++ uc.abiSigHex(Fn), Fn, .{level});
    }
    const clamped: u8 = if (level >= 2) 2 else level;
    mem_guard_level.store(clamped + 1, .release);
}

pub fn setMemGuardForTest(on: bool) void {
    if (comptime split.call_cooler_extern) {
        comptime std.debug.assert(@import("build_options").test_seams);
        const uc = @import("unit_call.zig");
        const Fn = @TypeOf(setMemGuardForTest);
        return uc.callTyped("sushi_cooler_test_tl_set_mem_guard_" ++ uc.abiSigHex(Fn), Fn, .{on});
    }
    mem_guard_level.store(if (on) 2 else 1, .release);
}

pub fn resetGuardFaultCountForTest() void {
    if (comptime split.call_cooler_extern) {
        comptime std.debug.assert(@import("build_options").test_seams);
        const uc = @import("unit_call.zig");
        const Fn = @TypeOf(resetGuardFaultCountForTest);
        return uc.callTyped("sushi_cooler_test_tl_reset_guard_faults_" ++ uc.abiSigHex(Fn), Fn, .{});
    }
    guard_faults.store(0, .release);
}

test "timeline_trace emits valid sushi.timeline.v1 JSONL across gpu, cpu, and ssd lanes" {
    const t = std.testing;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/trace.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    try openPathForTest(full);
    defer closeForTest();

    recordGpuPass(10.0, 10.004, 1);
    recordGpuPassWithPhase(10.005, 10.008, 1, .{ .kind = .decode_verify_mixed, .active_slots = 4, .total_rows = 12, .verify_rows = 9 }, 3);
    recordMemSnapshot("prefill_done", 4096, 8192, 1024, 2048);
    recordSsdSpan("ssd.kvp_read", 900_000, 7, 262144);
    recordGpuPass(std.math.nan(f64), 10.005, 1);
    recordGpuPass(10.0, std.math.inf(f64), 1);
    recordGpuPass(10.0, 1e12, 1);
    recordPsoDef(
        7,
        "sushi_rg_fold_test",
        1024,
        4096,
        &.{.{ .index = 2, .value = true }},
        &.{ .{ .index = 0, .value = 64 }, .{ .index = 1, .value = 8 } },
    );
    var ref_buf: [320]u8 = undefined;
    if (formatGpuDispatchRef(&ref_buf, 10_000_100_000, 42_000, 1, 7, 3, 1, .{ 64, 1, 1 }, .{ 128, 1, 1 }, true)) |ref_line| {
        appendBatch(ref_line);
    }
    recordSsdPread(2, 10_002_000_000, 1_500_000, 1024 * 1024, true, 1024 * 1024);
    recordBounceCopy(2, 10_003_500_000, 120_000, 512 * 1024);
    recordSlabWait(18, 800_000, 1024 * 1024);
    recordCpuSpan("cpu.verify_build", 450_000, -1);
    recordCpuSpan("cpu.engram_wait", 250_000, 14);
    flush();

    try t.expectEqual(@as(u64, 0), droppedCount());
    const data = try tmp_dir.dir.readFileAlloc(io, "trace.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);

    var lines: usize = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        try t.expectEqual(@as(i64, 1), parsed.value.object.get("v").?.integer);
        try t.expect(parsed.value.object.get("lane") != null);
        try t.expect(parsed.value.object.get("event") != null);
        lines += 1;
    }
    try t.expectEqual(@as(usize, 11), lines);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"gpu.pass\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"req_phase\":\"decode_verify_mixed\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"active_slots\":4") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"dropped_dispatches\":3") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"mem.snapshot\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"ssd.kvp_read\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"gpu.pso_def\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"pso_id\":7") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"dag_level\":3") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"gpu.dispatch\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"kernel\":\"sushi_rg_fold_test\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"fc_flags\":{\"2\":true}") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"fc_ints\":{\"0\":64,\"1\":8}") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"ssd.pread\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"cpu.bounce_copy\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"gpu.wait_slab\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"cpu.verify_build\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"cpu.engram_wait\"") != null);
}

test "timeline_trace async E-core double-buffered writer drains multi-buffer bursts cleanly without drops" {
    const t = std.testing;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/async.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    try openPathForTest(full);
    defer closeForTest();
    // Explicitly activate the async E-core writer thread and push > 2.5x BUF_CAP (640 KiB)
    _ = std.c.pthread_mutex_lock(&mu);
    startWriterLocked();
    _ = std.c.pthread_mutex_unlock(&mu);

    try t.expect(writer_thread != null);
    const line = "{\"v\":1,\"ts_ns\":1000,\"dur_ns\":10,\"lane\":\"cpu\",\"event\":\"cpu.ping\",\"tid\":\"main\",\"layer\":-1,\"bytes\":0}\n";
    const reps: usize = 7000; // ~700 KiB -> forces multiple buffer swaps across active_buf/drain_buf
    for (0..reps) |_| appendBatch(line);
    flush();

    try t.expectEqual(@as(u64, 0), droppedCount());
    const data = try tmp_dir.dir.readFileAlloc(io, "async.jsonl", t.allocator, .limited(2 * 1024 * 1024));
    defer t.allocator.free(data);
    try t.expectEqual(reps * line.len, data.len);

    const big = try t.allocator.alloc(u8, BUF_CAP + 1);
    defer t.allocator.free(big);
    @memset(big, 'x');
    big[big.len - 1] = '\n';
    appendBatch(line);
    appendBatch(big);
    appendBatch("tail\n");
    stopWriterAndFlush();
    // Earlier atexit handlers can still log after our writer has joined.
    appendBatch("late\n");
    const all = try tmp_dir.dir.readFileAlloc(io, "async.jsonl", t.allocator, .limited(2 * 1024 * 1024));
    defer t.allocator.free(all);
    try t.expectEqualSlices(u8, line, all[data.len..][0..line.len]);
    try t.expectEqualSlices(u8, big, all[data.len + line.len ..][0..big.len]);
    try t.expectEqualStrings("tail\nlate\n", all[data.len + line.len + big.len ..]);
}

test "timeline_trace walkSnapshotFrames unwinds arm64 frames from snapshot and strips PAC bits" {
    const t = std.testing;
    var snap: [128]u8 = @splat(0);
    const base_fp: u64 = 0x1_0000_0000;
    // Frame 0 at off 0 -> next_fp = base_fp + 32, ret_pc = 0x0012_0001_0000_4000 (with PAC upper bits)
    std.mem.writeInt(u64, snap[0..8], base_fp + 32, .little);
    std.mem.writeInt(u64, snap[8..16], 0x0012_0001_0000_4000, .little);
    // Frame 1 at off 32 -> next_fp = base_fp + 64, ret_pc = 0x0001_0000_8000
    std.mem.writeInt(u64, snap[32..40], base_fp + 64, .little);
    std.mem.writeInt(u64, snap[40..48], 0x0001_0000_8000, .little);
    // Frame 2 at off 64 -> next_fp = 0, ret_pc = 0 (terminates cleanly)

    var pcs: [16]u64 = undefined;
    var n_pcs: usize = 0;
    walkSnapshotFrames(base_fp, &snap, &pcs, &n_pcs);
    try t.expectEqual(@as(usize, 2), n_pcs);
    try t.expectEqual(@as(u64, 0x0001_0000_4000), pcs[0]);
    try t.expectEqual(@as(u64, 0x0001_0000_8000), pcs[1]);
}

test "timeline_trace repeated sampler registration balances Mach send rights" {
    if (comptime builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return;
    const Mach = struct {
        extern "c" fn mach_port_get_refs(task: u32, name: u32, right: u32, refs: *u32) c_int;
    };
    const task = std.c.mach_task_self();
    const port = mach_thread_self();
    defer _ = std.c.mach_port_deallocate(task, port);
    var before: u32 = undefined;
    var after: u32 = undefined;
    try std.testing.expectEqual(0, Mach.mach_port_get_refs(task, port, 0, &before));
    registerSampler(1000);
    registerSampler(1000);
    stopCpuSampler();
    try std.testing.expectEqual(0, Mach.mach_port_get_refs(task, port, 0, &after));
    try std.testing.expectEqual(before, after);
}

test "timeline_trace emits valid expert streaming, cache bias, dual-SSD IO, and KV offload JSONL" {
    const t = std.testing;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/expert_kv.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    try openPathForTest(full);
    defer closeForTest();

    const bid = nextBatchId();
    recordSsdPreadEx(1, 20_000_000_000, 950_000, 12, 524_288, false, 524_288, "disk3s5\"tb", bid);
    recordBounceCopyEx(1, 20_000_950_000, 140_000, 12, 524_288, 95_000);
    recordSlabWaitEx(12, 600_000, 524_288, 6, 2, "overlap");
    recordExpertRoute(12, 85_000, 6, 2, 1, 0.125, 0, 2, 1, 1, 0, "overlap");
    recordExpertRoute(13, 12_000, 8, 0, 0, std.math.nan(f64), 0, 0, 0, 0, 0, "spec_hit");
    recordKvP0Pread(20_001_500_000, 320_000, 4, 65_536, 4, 5, 16_384, 2, "disk5s1");
    recordKvP1Prefetch(20_002_000_000, 0, 5, 0, 0, "disk5s1", "expert_active");
    recordKvP1Prefetch(20_002_100_000, 180_000, 5, 32_768, 2, "disk5s1", "");
    recordKvP2Flush(20_002_500_000, 410_000, 131_072, 8, 78.25, 250_000, "disk5s1");
    recordKvResolve(20_001_400_000, 450_000, 4, false, 12, 4, 20_001_850_000);
    recordKvWaitReady(20_001_900_000, 0, 4, 20_001_850_000);
    recordKvPoolSnapshot(4, .{
        .protected_pages = 64,
        .probation_pages = 32,
        .spec_quarantine_pages = 4,
        .pinned_tail_pages = 8,
        .dirty_pages = 10,
        .total_pages = 128,
        .protected_hits = 500,
        .probation_hits = 120,
        .quarantine_hits = 6,
        .pinned_hits = 40,
        .misses = 35,
        .evictions = 22,
        .scan_mode = true,
        .pf_issued = 18,
        .pf_hit = 14,
        .pf_evicted_unused = 3,
        .spec_rejected_bytes = 32_768,
        .spec_unaccepted_write_bytes = 16_384,
    });
    flush();

    try t.expectEqual(@as(u64, 0), droppedCount());
    const data = try tmp_dir.dir.readFileAlloc(io, "expert_kv.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);

    var lines: usize = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try t.expectEqual(@as(i64, 1), obj.get("v").?.integer);
        try t.expect(obj.get("lane") != null);
        try t.expect(obj.get("event") != null);
        lines += 1;
    }
    try t.expectEqual(@as(usize, 12), lines);
    try t.expect(std.mem.indexOf(u8, data, "\"dev\":\"disk3s5\\\"tb\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"reshuffle_ns\":95000") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"overlap_mode\":\"overlap\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"cpu.expert_route\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"ssd.kv_p0_pread\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"gap_bytes\":16384") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"ssd.kv_p1_prefetch\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"skipped_reason\":\"expert_active\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"ssd.kv_p2_flush\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"yielded_ns\":250000") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"cpu.kv_resolve\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"gpu.kv_wait_ready\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"signal_ts_ns\":20001850000") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"mem.kv_pool\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"spec_unaccepted_write_bytes\":16384") != null);
}

// --- Bento encoder timeline hooks ---

/// Record a `bento` encoder stage lap (`lane: "cpu"`, `event: "bento.stage"`).
pub fn recordBentoStage(stage: []const u8, layer: i32, ts_ns: u64, dur_ns: u64, gpu_blocked_ns: u64, bytes: u64) void {
    if (!enabled()) return;
    var line_buf: [384]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"cpu\",\"event\":\"bento.stage\",\"tid\":\"bento\",\"layer\":{d},\"bytes\":{d},\"meta\":{{\"stage\":\"",
        .{ ts_ns, dur_ns, layer, bytes },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, stage) catch {
        noteDropped();
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"gpu_blocked_ns\":{d}}}}}\n", .{gpu_blocked_ns}) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a `bento` per-layer summary span (`lane: "cpu"`, `event: "bento.layer"`).
pub fn recordBentoLayer(
    layer: i32,
    ts_ns: u64,
    dur_ns: u64,
    factor_gate_up_ns: u64,
    factor_down_ns: u64,
    factor_retries: u64,
    factor_fallbacks: u64,
    advance_ns: u64,
    gpu_peak_bytes: u64,
) void {
    if (!enabled()) return;
    var line_buf: [512]u8 = undefined;
    const line = std.fmt.bufPrint(
        &line_buf,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"cpu\",\"event\":\"bento.layer\",\"tid\":\"bento\",\"layer\":{d},\"bytes\":{d},\"meta\":{{\"factor_gate_up_ns\":{d},\"factor_down_ns\":{d},\"factor_retries\":{d},\"factor_fallbacks\":{d},\"advance_ns\":{d},\"gpu_peak_bytes\":{d}}}}}\n",
        .{ ts_ns, dur_ns, layer, gpu_peak_bytes, factor_gate_up_ns, factor_down_ns, factor_retries, factor_fallbacks, advance_ns, gpu_peak_bytes },
    ) catch {
        noteDropped();
        return;
    };
    appendLine(line);
}

/// Record a `bento` GPU trellis search batch execution (`lane: "gpu"`, `event: "bento.search"`).
pub fn recordBentoSearch(
    layer: i32,
    ts_ns: u64,
    dur_ns: u64,
    kernel: []const u8,
    codebook: []const u8,
    rate_k: f64,
    window: u32,
    tensors: u64,
    tiles: u64,
    pin_pass: u32,
) void {
    if (!enabled()) return;
    const safe_k: f64 = if (std.math.isFinite(rate_k)) rate_k else 0.0;
    var line_buf: [512]u8 = undefined;
    var pos: usize = 0;
    appendFmt(
        &line_buf,
        &pos,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"gpu\",\"event\":\"bento.search\",\"tid\":\"gpu0\",\"layer\":{d},\"bytes\":0,\"meta\":{{\"kernel\":\"",
        .{ ts_ns, dur_ns, layer },
    ) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, kernel) catch {
        noteDropped();
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"codebook\":\"", .{}) catch {
        noteDropped();
        return;
    };
    appendJsonEscaped(&line_buf, &pos, codebook) catch {
        noteDropped();
        return;
    };
    appendFmt(
        &line_buf,
        &pos,
        "\",\"rate_k\":{d},\"window\":{d},\"tensors\":{d},\"tiles\":{d},\"pin_pass\":{d}}}}}\n",
        .{ safe_k, window, tensors, tiles, pin_pass },
    ) catch {
        noteDropped();
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Record a `bento` Metal buffer-pool snapshot (`lane: "mem"`, `event: "mem.bento_pool"`).
pub fn recordBentoPool(ts_ns: u64, layer: i32, live_bytes: u64, peak_bytes: u64, cached_bytes: u64, quarantined_count: u64) void {
    if (!enabled()) return;
    var line_buf: [384]u8 = undefined;
    const line = std.fmt.bufPrint(
        &line_buf,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":0,\"lane\":\"mem\",\"event\":\"mem.bento_pool\",\"tid\":\"mem\",\"layer\":{d},\"bytes\":{d},\"meta\":{{\"live_bytes\":{d},\"peak_bytes\":{d},\"cached_bytes\":{d},\"quarantined_count\":{d}}}}}\n",
        .{ ts_ns, layer, live_bytes, live_bytes, peak_bytes, cached_bytes, quarantined_count },
    ) catch {
        noteDropped();
        return;
    };
    appendLine(line);
}

/// Record a `bento` calibration capture-advance span (`lane: "cpu"`, `event: "bento.capture_advance"`).
pub fn recordBentoCaptureAdvance(layer: i32, ts_ns: u64, dur_ns: u64, bytes: u64) void {
    if (!enabled()) return;
    var line_buf: [320]u8 = undefined;
    const line = std.fmt.bufPrint(
        &line_buf,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"cpu\",\"event\":\"bento.capture_advance\",\"tid\":\"bento\",\"layer\":{d},\"bytes\":{d}}}\n",
        .{ ts_ns, dur_ns, layer, bytes },
    ) catch {
        noteDropped();
        return;
    };
    appendLine(line);
}

test "timeline_trace bento encoder hooks emit valid sushi.timeline.v1 JSONL and no-op when disabled" {
    const t = std.testing;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/bento.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    // Disabled path must be a strict no-op.
    closeForTest();
    try t.expect(!enabled());
    recordBentoStage("search", 0, 100, 50, 10, 0);
    recordBentoLayer(0, 100, 500, 10, 20, 1, 0, 30, 4096);
    recordBentoSearch(0, 110, 40, "pair1_fpwava", "pair1", 2.5, 15, 16, 2048, 64);
    recordBentoPool(150, 0, 1024, 2048, 512, 0);
    recordBentoCaptureAdvance(0, 200, 80, 65536);

    try openPathForTest(full);
    defer closeForTest();

    recordBentoStage("search", 3, 1_000_000, 250_000, 200_000, 128);
    recordBentoLayer(3, 1_000_000, 5_000_000, 800_000, 600_000, 2, 1, 400_000, 1_048_576);
    recordBentoSearch(3, 1_100_000, 180_000, "pair1_sphere_wava", "pair1", 2.625, 15, 16, 1024, 64);
    recordBentoSearch(3, 1_300_000, 90_000, "spec1_pull_wava", "spec1", std.math.nan(f64), 15, 8, 512, 128);
    recordBentoPool(1_500_000, 3, 262_144, 1_048_576, 524_288, 2);
    recordBentoCaptureAdvance(3, 1_600_000, 350_000, 131_072);
    flush();

    try t.expectEqual(@as(u64, 0), droppedCount());
    const data = try tmp_dir.dir.readFileAlloc(io, "bento.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);

    var lines: usize = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try t.expectEqual(@as(i64, 1), obj.get("v").?.integer);
        try t.expectEqual(@as(i64, 3), obj.get("layer").?.integer);
        const ev = obj.get("event").?.string;
        if (std.mem.eql(u8, ev, "bento.stage")) {
            try t.expectEqualStrings("cpu", obj.get("lane").?.string);
            try t.expectEqualStrings("bento", obj.get("tid").?.string);
            try t.expectEqual(@as(i64, 128), obj.get("bytes").?.integer);
            const meta = obj.get("meta").?.object;
            try t.expectEqualStrings("search", meta.get("stage").?.string);
            try t.expectEqual(@as(i64, 200_000), meta.get("gpu_blocked_ns").?.integer);
        } else if (std.mem.eql(u8, ev, "bento.layer")) {
            try t.expectEqualStrings("cpu", obj.get("lane").?.string);
            try t.expectEqualStrings("bento", obj.get("tid").?.string);
            const meta = obj.get("meta").?.object;
            try t.expectEqual(@as(i64, 800_000), meta.get("factor_gate_up_ns").?.integer);
            try t.expectEqual(@as(i64, 600_000), meta.get("factor_down_ns").?.integer);
            try t.expectEqual(@as(i64, 2), meta.get("factor_retries").?.integer);
            try t.expectEqual(@as(i64, 1), meta.get("factor_fallbacks").?.integer);
            try t.expectEqual(@as(i64, 400_000), meta.get("advance_ns").?.integer);
            try t.expectEqual(@as(i64, 1_048_576), meta.get("gpu_peak_bytes").?.integer);
        } else if (std.mem.eql(u8, ev, "bento.search")) {
            try t.expectEqualStrings("gpu", obj.get("lane").?.string);
            try t.expectEqualStrings("gpu0", obj.get("tid").?.string);
            const meta = obj.get("meta").?.object;
            try t.expect(meta.get("kernel") != null);
            try t.expect(meta.get("codebook") != null);
            try t.expectEqual(@as(i64, 15), meta.get("window").?.integer);
        } else if (std.mem.eql(u8, ev, "mem.bento_pool")) {
            try t.expectEqualStrings("mem", obj.get("lane").?.string);
            try t.expectEqualStrings("mem", obj.get("tid").?.string);
            const meta = obj.get("meta").?.object;
            try t.expectEqual(@as(i64, 262_144), meta.get("live_bytes").?.integer);
            try t.expectEqual(@as(i64, 1_048_576), meta.get("peak_bytes").?.integer);
            try t.expectEqual(@as(i64, 524_288), meta.get("cached_bytes").?.integer);
            try t.expectEqual(@as(i64, 2), meta.get("quarantined_count").?.integer);
        } else if (std.mem.eql(u8, ev, "bento.capture_advance")) {
            try t.expectEqualStrings("cpu", obj.get("lane").?.string);
            try t.expectEqualStrings("bento", obj.get("tid").?.string);
            try t.expectEqual(@as(i64, 131_072), obj.get("bytes").?.integer);
        } else {
            return error.UnexpectedEvent;
        }
        lines += 1;
    }
    try t.expectEqual(@as(usize, 6), lines);
}

test "timeline_trace enriched mem.snapshot and SUSHI_TIMELINE_MEM mem.life emit valid JSONL" {
    const t = std.testing;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/mem_life.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    try openPathForTest(full);
    defer {
        setMemGuardForTest(false);
        resetGuardFaultCountForTest();
        closeForTest();
    }

    // With mem trace OFF, recordMemLife must be a strict no-op.
    setMemTraceForTest(false);
    try t.expect(!memTraceEnabled());
    recordMemLife(.{ .op = "alloc", .id = 1, .bytes = 4096, .tag = "pool" });

    // Enriched mem.snapshot with all 28 meta fields.
    recordMemSnapshotFull("model_ready", .{
        .metal_alloc = 1000,
        .ledger_committed = 2000,
        .ledger_budget = 8000,
        .tail_leased = 512,
        .kv_bytes = 256,
        .weights_pinned = 4096,
        .weights_unpinned = 1024,
        .pool_live = 16384,
        .pool_free = 8192,
        .pool_requested = 12000,
        .pool_misses = 3,
        .pool_allocs = 7,
        .pool_trims = 1,
        .arena_cap = 65536,
        .arena_hwm = 40000,
        .mapped_total = 32768,
        .mapped_retired = 4096,
        .live_arrays = 12,
        .active_reqs = 0,
        .parked_bytes = 2048,
        .vision_attach = 8192,
        .wired_limit = 1 << 30,
    });

    // Enable SUSHI_TIMELINE_MEM and emit lifecycle events + guard fault.
    setMemTraceForTest(true);
    try t.expect(memTraceEnabled());
    recordMemLife(.{
        .op = "array_new",
        .id = 0x1000,
        .gen = 2,
        .ptr = 0x2000,
        .bytes = 1024,
        .tag = "array",
        .pc = @returnAddress(),
        .sched_done_seq = 5,
        .last_use_seq = 5,
    });
    recordMemLife(.{
        .op = "array_free",
        .id = 0x1000,
        .gen = 2,
        .ptr = 0x2000,
        .bytes = 1024,
        .tag = "array",
        .pc = @returnAddress(),
        .sched_done_seq = 5,
        .last_use_seq = 5,
    });
    resetGuardFaultCountForTest();
    setMemGuardForTest(true);
    recordGuardFault("double_free", "array", 0x1000, 2, 0x2000, 1024, @returnAddress(), 5, 6);
    try t.expectEqual(@as(u64, 1), guardFaultCount());
    flush();

    try t.expectEqual(@as(u64, 0), droppedCount());
    const data = try tmp_dir.dir.readFileAlloc(io, "mem_life.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);

    var lines: usize = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try t.expectEqual(@as(i64, 1), obj.get("v").?.integer);
        try t.expectEqualStrings("mem", obj.get("lane").?.string);
        const ev = obj.get("event").?.string;
        const meta = obj.get("meta").?.object;
        if (lines == 0) {
            try t.expectEqualStrings("mem.snapshot", ev);
            try t.expectEqualStrings("model_ready", meta.get("tag").?.string);
            inline for (.{
                "phys_footprint", "metal_alloc",      "ledger_committed", "ledger_budget",
                "tail_leased",    "kv_bytes",         "weights_pinned",   "weights_unpinned",
                "pool_live",      "pool_free",        "pool_requested",   "pool_misses",
                "pool_allocs",    "pool_trims",       "arena_cap",        "arena_hwm",
                "mapped_total",   "mapped_retired",   "live_arrays",      "open_fds",
                "mach_ports",     "active_reqs",      "parked_bytes",     "vision_attach",
                "rss_bytes",      "compressed_bytes", "wired_limit",
            }) |field| {
                try t.expect(meta.get(field) != null);
            }
            if (comptime builtin.os.tag == .macos) {
                try t.expect(meta.get("phys_footprint").?.integer > 0);
                try t.expect(meta.get("rss_bytes").?.integer > 0);
                try t.expect(meta.get("open_fds").?.integer > 0);
                try t.expect(meta.get("mach_ports").?.integer > 0);
            }
            try t.expectEqual(@as(i64, 16384), meta.get("pool_live").?.integer);
            try t.expectEqual(@as(i64, 12000), meta.get("pool_requested").?.integer);
            try t.expectEqual(@as(i64, 40000), meta.get("arena_hwm").?.integer);
            try t.expectEqual(@as(i64, 4096), meta.get("mapped_retired").?.integer);
            try t.expectEqual(@as(i64, 12), meta.get("live_arrays").?.integer);
        } else if (lines == 1) {
            try t.expectEqualStrings("mem.life", ev);
            try t.expectEqualStrings("array_new", meta.get("op").?.string);
            try t.expectEqualStrings("array", meta.get("tag").?.string);
            try t.expectEqual(@as(i64, 2), meta.get("gen").?.integer);
        } else if (lines == 2) {
            try t.expectEqualStrings("mem.life", ev);
            try t.expectEqualStrings("array_free", meta.get("op").?.string);
        } else if (lines == 3) {
            try t.expectEqualStrings("mem.life", ev);
            try t.expectEqualStrings("guard_fault", meta.get("op").?.string);
            try t.expectEqualStrings("double_free", meta.get("reason").?.string);
            try t.expectEqual(@as(i64, 5), meta.get("sched_done_seq").?.integer);
            try t.expectEqual(@as(i64, 6), meta.get("last_use_seq").?.integer);
        }
        lines += 1;
    }
    try t.expectEqual(@as(usize, 4), lines);
}

test "timeline_trace processMachPortCount and processOpenFds have zero Mach port or VM leaks" {
    if (comptime builtin.os.tag != .macos) return;
    const t = std.testing;
    // Warm up once so any first-call dyld/malloc lazily-initialized state settles.
    const warm_ports = processMachPortCount();
    const warm_fds = processOpenFds();
    try t.expect(warm_ports > 0);
    try t.expect(warm_fds > 0);

    const before_ports = processMachPortCount();
    const before_vm = processVmStats();
    const before_fds = processOpenFds();

    var i: usize = 0;
    while (i < 128) : (i += 1) {
        const p = processMachPortCount();
        const f = processOpenFds();
        try t.expect(p > 0);
        try t.expect(f > 0);
    }

    const after_ports = processMachPortCount();
    const after_vm = processVmStats();
    const after_fds = processOpenFds();

    // 128 calls must not leak 128 Mach ports, 128 FDs, or 128 VM pages (allow tiny +/-4 jitter from OS/runtime).
    try t.expect(after_ports <= before_ports + 4);
    try t.expect(after_fds <= before_fds + 2);
    // 128 leaked VM arrays (each >= 1 page = 16 KiB) would add >= 2 MiB; verify footprint stays flat (< 512 KiB).
    try t.expect(after_vm.phys_footprint <= before_vm.phys_footprint + (512 * 1024));
}

test "timeline_trace mem.modules, slab-default vs array trace modes, and pool reuse for_host/open_seq" {
    const t = std.testing;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/mem_v2.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    try openPathForTest(full);
    defer closeForTest();

    // Slab-only mode (`SUSHI_TIMELINE_MEM=1` default): memTraceEnabled == true, memArrayTraceEnabled == false.
    setMemTraceForTest(true);
    try t.expect(memTraceEnabled());
    try t.expect(!memArrayTraceEnabled());

    // Opt-in array mode (`SUSHI_TIMELINE_MEM=all` / `SUSHI_TIMELINE_MEM_ARRAYS=1`): both true.
    setMemArrayTraceForTest(true);
    try t.expect(memTraceEnabled());
    try t.expect(memArrayTraceEnabled());
    setMemArrayTraceForTest(false);
    try t.expect(memTraceEnabled());
    try t.expect(!memArrayTraceEnabled());

    // Emit mem.modules ASLR header and pool reuse with for_host + open_seq.
    recordMemModules();
    recordMemLife(.{
        .op = "reuse",
        .id = 0x4000,
        .gen = 3,
        .ptr = 0x8000,
        .bytes = 16384,
        .tag = "pool",
        .pc = @returnAddress(),
        .sched_done_seq = 10,
        .last_use_seq = 11,
        .for_host = false,
        .open_seq = 12,
    });
    recordMemLife(.{
        .op = "reuse",
        .id = 0x4000,
        .gen = 4,
        .ptr = 0x8000,
        .bytes = 16384,
        .tag = "pool",
        .pc = @returnAddress(),
        .sched_done_seq = 10,
        .last_use_seq = 11,
        .for_host = true,
        .open_seq = 12,
    });
    flush();

    try t.expectEqual(@as(u64, 0), droppedCount());
    const data = try tmp_dir.dir.readFileAlloc(io, "mem_v2.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);

    var lines: usize = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const ev = obj.get("event").?.string;
        const meta = obj.get("meta").?.object;
        if (lines == 0) {
            try t.expectEqualStrings("mem.modules", ev);
            if (comptime builtin.os.tag == .macos) {
                try t.expect(meta.get("image_load_addr").?.integer > 0);
                try t.expect(meta.get("binary_path").?.string.len > 0);
            }
            try t.expect(meta.get("vmaddr_slide") != null);
        } else if (lines == 1) {
            try t.expectEqualStrings("mem.life", ev);
            try t.expectEqualStrings("reuse", meta.get("op").?.string);
            try t.expectEqual(false, meta.get("for_host").?.bool);
            try t.expectEqual(@as(i64, 12), meta.get("open_seq").?.integer);
            try t.expectEqual(@as(i64, 10), meta.get("sched_done_seq").?.integer);
            try t.expectEqual(@as(i64, 11), meta.get("last_use_seq").?.integer);
        } else if (lines == 2) {
            try t.expectEqualStrings("mem.life", ev);
            try t.expectEqual(true, meta.get("for_host").?.bool);
            try t.expectEqual(@as(i64, 12), meta.get("open_seq").?.integer);
        }
        lines += 1;
    }
    try t.expectEqual(@as(usize, 3), lines);
}

test "timeline_trace SUSHI_MEM_GUARD=2 parsing, recordGuardFaultDetail, and recordMemBind JSONL" {
    const t = std.testing;
    try t.expectEqual(@as(u8, 0), parseMemGuardLevel(null));
    try t.expectEqual(@as(u8, 0), parseMemGuardLevel(""));
    try t.expectEqual(@as(u8, 0), parseMemGuardLevel("0"));
    try t.expectEqual(@as(u8, 0), parseMemGuardLevel("off"));
    try t.expectEqual(@as(u8, 0), parseMemGuardLevel("false"));
    try t.expectEqual(@as(u8, 1), parseMemGuardLevel("1"));
    try t.expectEqual(@as(u8, 1), parseMemGuardLevel("on"));
    try t.expectEqual(@as(u8, 1), parseMemGuardLevel("true"));
    try t.expectEqual(@as(u8, 2), parseMemGuardLevel("2"));
    try t.expectEqual(@as(u8, 2), parseMemGuardLevel("3"));
    try t.expectEqual(@as(u8, 2), parseMemGuardLevel("deep"));
    try t.expectEqual(@as(u8, 2), parseMemGuardLevel("full"));

    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/guard2.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    const prev_level = memGuardLevel();
    try openPathForTest(full);
    defer {
        setMemGuardLevelForTest(prev_level);
        resetGuardFaultCountForTest();
        closeForTest();
    }
    setMemTraceForTest(false);
    setMemGuardLevelForTest(2);
    resetGuardFaultCountForTest();

    recordGuardFaultDetail(.{
        .reason = "redzone_corrupt",
        .tag = "pool",
        .id = 0x5000,
        .gen = 9,
        .ptr = 0x9000,
        .bytes = 256,
        .pc = @returnAddress(),
        .sched_done_seq = 20,
        .last_use_seq = 19,
        .offset = 269,
        .expected = 0xAA,
        .actual = 0x55,
        .cb_seq = 42,
        .gpu_addr = 0x1000_9000,
        .kernel = "sushi_test_kernel",
    });
    recordMemBind(.{
        .cb_seq = 42,
        .level = 1,
        .dispatch = 7,
        .slot = 2,
        .kernel = "sushi_test_kernel",
        .gpu_addr = 0x1000_9000,
        .bytes = 16384,
        .rw = "rw",
        .inplace = true,
    });
    recordMemLifeDeep(.{
        .op = "residency_add",
        .id = 0xABCD,
        .ptr = 0xABCD,
        .bytes = 16384,
        .tag = "residency",
    });
    flush();

    try t.expectEqual(@as(u64, 0), droppedCount());
    try t.expectEqual(@as(u64, 1), guardFaultCount());
    const data = try tmp_dir.dir.readFileAlloc(io, "guard2.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);

    var lines: usize = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const ev = obj.get("event").?.string;
        const meta = obj.get("meta").?.object;
        if (lines == 0) {
            try t.expectEqualStrings("mem.life", ev);
            try t.expectEqualStrings("guard_fault", meta.get("op").?.string);
            try t.expectEqualStrings("redzone_corrupt", meta.get("reason").?.string);
            try t.expectEqual(@as(i64, 269), meta.get("offset").?.integer);
            try t.expectEqual(@as(i64, 0xAA), meta.get("expected").?.integer);
            try t.expectEqual(@as(i64, 0x55), meta.get("actual").?.integer);
            try t.expectEqual(@as(i64, 42), meta.get("cb_seq").?.integer);
            try t.expectEqual(@as(i64, 0x1000_9000), meta.get("gpu_addr").?.integer);
            try t.expectEqualStrings("sushi_test_kernel", meta.get("kernel").?.string);
        } else if (lines == 1) {
            try t.expectEqualStrings("mem.bind", ev);
            try t.expectEqual(@as(i64, 42), meta.get("cb_seq").?.integer);
            try t.expectEqual(@as(i64, 1), meta.get("level").?.integer);
            try t.expectEqual(@as(i64, 7), meta.get("dispatch").?.integer);
            try t.expectEqual(@as(i64, 2), meta.get("slot").?.integer);
            try t.expectEqualStrings("sushi_test_kernel", meta.get("kernel").?.string);
            try t.expectEqual(@as(i64, 0x1000_9000), meta.get("gpu_addr").?.integer);
            try t.expectEqual(@as(i64, 16384), meta.get("bytes").?.integer);
            try t.expectEqualStrings("rw", meta.get("rw").?.string);
            try t.expectEqual(true, meta.get("inplace").?.bool);
        } else if (lines == 2) {
            try t.expectEqualStrings("mem.life", ev);
            try t.expectEqualStrings("residency_add", meta.get("op").?.string);
            try t.expectEqualStrings("residency", meta.get("tag").?.string);
        }
        lines += 1;
    }
    try t.expectEqual(@as(usize, 3), lines);
}

test "timeline_trace recordRdmaSpan emits valid sushi.timeline.v1 RDMA JSONL and no-ops when disabled" {
    const t = std.testing;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/rdma.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    // Disabled path must be a strict no-op.
    closeForTest();
    try t.expect(!enabled());
    recordRdmaSpan("rdma.allreduce", 1_000_000, 100_000, -1, 40960);

    try openPathForTest(full);
    defer closeForTest();

    recordRdmaSpan("rdma.allreduce", 1_300_000, 400_000, -1, 40960);
    recordRdmaSpan("rdma.allgather", 1_700_000, 200_000, -1, 81920);
    flush();

    try t.expectEqual(@as(u64, 0), droppedCount());
    const data = try tmp_dir.dir.readFileAlloc(io, "rdma.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);

    var lines: usize = 0;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try t.expectEqual(@as(i64, 1), obj.get("v").?.integer);
        try t.expectEqualStrings("rdma", obj.get("lane").?.string);
        try t.expectEqualStrings("rdma0", obj.get("tid").?.string);
        try t.expectEqual(@as(i64, -1), obj.get("layer").?.integer);
        if (lines == 0) {
            try t.expectEqualStrings("rdma.allreduce", obj.get("event").?.string);
            try t.expectEqual(@as(i64, 1_300_000), obj.get("ts_ns").?.integer);
            try t.expectEqual(@as(i64, 400_000), obj.get("dur_ns").?.integer);
            try t.expectEqual(@as(i64, 40960), obj.get("bytes").?.integer);
        } else if (lines == 1) {
            try t.expectEqualStrings("rdma.allgather", obj.get("event").?.string);
            try t.expectEqual(@as(i64, 1_700_000), obj.get("ts_ns").?.integer);
            try t.expectEqual(@as(i64, 200_000), obj.get("dur_ns").?.integer);
            try t.expectEqual(@as(i64, 81920), obj.get("bytes").?.integer);
        }
        lines += 1;
    }
    try t.expectEqual(@as(usize, 2), lines);
}
