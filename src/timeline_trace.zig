//! Opt-in cross-boundary CPU / GPU / SSD timeline tracer (`SUSHI_TIMELINE_TRACE=<path.jsonl>`).
//!
//! Emits `sushi.timeline.v1` JSONL spans aligned to the macOS `CLOCK_UPTIME_RAW` nanosecond clock
//! (the exact same hardware clock behind Metal's `GPUStartTime` / `GPUEndTime`), consumable by
//! `metal-xray stream-analyze` and Perfetto (`ui.perfetto.dev`).
//!
//! Zero cost when `SUSHI_TIMELINE_TRACE` is unset: every hook checks a single cached atomic byte.
const std = @import("std");
const builtin = @import("builtin");

extern "c" fn clock_gettime_nsec_np(clock_id: c_int) u64;
extern "c" fn atexit(func: *const fn () callconv(.c) void) c_int;
extern "c" fn _dyld_get_image_vmaddr_slide(image_index: u32) isize;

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
    const s = state.load(.acquire);
    if (s != 0) return s == 2;
    return initFromEnv();
}

/// Optional Metal 4 per-dispatch timestamp granularity (`0 = relaxed`, `1 = precise`, `null = disabled`).
/// Controlled by `SUSHI_TIMELINE_DISPATCH` (`1`/`true`/`precise` -> 1, `relaxed` -> 0) when `SUSHI_TIMELINE_TRACE` is set.
pub inline fn dispatchGranularity() ?u8 {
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
    return true;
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
    return dropped_records.load(.acquire);
}

/// Flush any buffered JSONL records to disk. Safe to call when disabled.
pub fn flush() void {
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
    if (chunk.len == 0 or state.load(.acquire) != 2) return;
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    if (fd < 0) return;
    // After teardown no future flush is guaranteed.
    if (writer_stop or chunk.len > BUF_CAP) {
        flushLocked();
        if (!writeAllFd(fd, chunk)) {
            _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    if (pp.kind != .other) {
        appendFmt(
            &line_buf,
            &pos,
            ",\"req_phase\":\"{s}\",\"active_slots\":{d},\"total_rows\":{d},\"verify_rows\":{d}",
            .{ pp.kind.label(), pp.active_slots, pp.total_rows, pp.verify_rows },
        ) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    if (dropped_dispatches > 0) {
        appendFmt(&line_buf, &pos, ",\"dropped_dispatches\":{d}", .{dropped_dispatches}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendJsonEscaped(&line_buf, &pos, kernel) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendFmt(
        &line_buf,
        &pos,
        "\",\"pso_max_threads\":{d},\"pso_tg_bytes\":{d}",
        .{ pso_max_threads, pso_tg_bytes },
    ) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    if (fc_flags.len > 0) {
        appendFmt(&line_buf, &pos, ",\"fc_flags\":{{", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        for (fc_flags, 0..) |f, i| {
            if (i > 0) appendFmt(&line_buf, &pos, ",", .{}) catch {
                _ = dropped_records.fetchAdd(1, .monotonic);
                return;
            };
            appendFmt(&line_buf, &pos, "\"{d}\":{}", .{ f.index, f.value }) catch {
                _ = dropped_records.fetchAdd(1, .monotonic);
                return;
            };
        }
        appendFmt(&line_buf, &pos, "}}", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    if (fc_ints.len > 0) {
        appendFmt(&line_buf, &pos, ",\"fc_ints\":{{", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        for (fc_ints, 0..) |ci, i| {
            if (i > 0) appendFmt(&line_buf, &pos, ",", .{}) catch {
                _ = dropped_records.fetchAdd(1, .monotonic);
                return;
            };
            appendFmt(&line_buf, &pos, "\"{d}\":{d}", .{ ci.index, ci.value }) catch {
                _ = dropped_records.fetchAdd(1, .monotonic);
                return;
            };
        }
        appendFmt(&line_buf, &pos, "}}", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return null;
    };
    if (pp.kind != .other) {
        appendFmt(
            buf,
            &pos,
            ",\"req_phase\":\"{s}\",\"active_slots\":{d},\"total_rows\":{d},\"verify_rows\":{d}",
            .{ pp.kind.label(), pp.active_slots, pp.total_rows, pp.verify_rows },
        ) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return null;
        };
    }
    appendFmt(buf, &pos, "}}}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    if (dev.len > 0) {
        appendFmt(&line_buf, &pos, ",\"dev\":\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendJsonEscaped(&line_buf, &pos, dev) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    if (batch_id) |bid| {
        appendFmt(&line_buf, &pos, ",\"batch_id\":{d}", .{bid}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    if (reshuffle_ns > 0) {
        appendFmt(&line_buf, &pos, ",\"meta\":{{\"reshuffle_ns\":{d}}}", .{reshuffle_ns}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    if (hits != null or misses != null or overlap_mode.len > 0) {
        appendFmt(&line_buf, &pos, ",\"meta\":{{", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        var first = true;
        if (hits) |h| {
            appendFmt(&line_buf, &pos, "\"hits\":{d}", .{h}) catch {
                _ = dropped_records.fetchAdd(1, .monotonic);
                return;
            };
            first = false;
        }
        if (misses) |m| {
            appendFmt(&line_buf, &pos, "{s}\"misses\":{d}", .{ if (first) "" else ",", m }) catch {
                _ = dropped_records.fetchAdd(1, .monotonic);
                return;
            };
            first = false;
        }
        if (overlap_mode.len > 0) {
            appendFmt(&line_buf, &pos, "{s}\"overlap_mode\":\"", .{if (first) "" else ","}) catch {
                _ = dropped_records.fetchAdd(1, .monotonic);
                return;
            };
            appendJsonEscaped(&line_buf, &pos, overlap_mode) catch {
                _ = dropped_records.fetchAdd(1, .monotonic);
                return;
            };
            appendFmt(&line_buf, &pos, "\"", .{}) catch {
                _ = dropped_records.fetchAdd(1, .monotonic);
                return;
            };
        }
        appendFmt(&line_buf, &pos, "}}", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    if (overlap_mode.len > 0) {
        appendFmt(&line_buf, &pos, ",\"overlap_mode\":\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendJsonEscaped(&line_buf, &pos, overlap_mode) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    if (dev.len > 0) {
        appendFmt(&line_buf, &pos, ",\"dev\":\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendJsonEscaped(&line_buf, &pos, dev) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    if (dev.len > 0) {
        appendFmt(&line_buf, &pos, ",\"dev\":\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendJsonEscaped(&line_buf, &pos, dev) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    if (skipped_reason.len > 0) {
        appendFmt(&line_buf, &pos, ",\"skipped_reason\":\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendJsonEscaped(&line_buf, &pos, skipped_reason) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    if (dev.len > 0) {
        appendFmt(&line_buf, &pos, ",\"dev\":\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendJsonEscaped(&line_buf, &pos, dev) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
        appendFmt(&line_buf, &pos, "\"", .{}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    if (signal_ts_ns) |sig| {
        appendFmt(&line_buf, &pos, ",\"meta\":{{\"signal_ts_ns\":{d}}}", .{sig}) catch {
            _ = dropped_records.fetchAdd(1, .monotonic);
            return;
        };
    }
    appendFmt(&line_buf, &pos, "}}\n", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendJsonEscaped(&line_buf, &pos, event) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"tid\":\"main\",\"layer\":{d},\"bytes\":0}}\n", .{layer}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendJsonEscaped(&line_buf, &pos, event) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"tid\":\"ssd\",\"layer\":{d},\"bytes\":{d}}}\n", .{ layer, bytes }) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendLine(line_buf[0..pos]);
}

/// Query process `phys_footprint` on macOS via Mach `TASK_VM_INFO`.
pub fn processPhysFootprint() u64 {
    if (builtin.os.tag != .macos) return 0;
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
    if (task_info(std.c.mach_task_self(), TASK_VM_INFO, &info, &count) != 0) return 0;
    return info.phys_footprint;
}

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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendJsonEscaped(&line_buf, &pos, tag) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendFmt(
        &line_buf,
        &pos,
        "\",\"phys_footprint\":{d},\"metal_alloc\":{d},\"ledger_committed\":{d},\"tail_leased\":{d},\"kv_bytes\":{d}}}}}\n",
        .{ phys, metal_alloc, ledger_committed, tail_leased, kv_bytes },
    ) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
            _ = dropped_records.fetchAdd(1, .monotonic);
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

/// Test-only helper to direct timeline output to an explicit file path and reset cleanly.
pub fn openPathForTest(path_z: [*:0]const u8) !void {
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
}

pub fn setDispatchForTest(granularity: ?u8) void {
    const val: u8 = if (granularity) |g| (if (g == 0) 2 else 3) else 1;
    dispatch_state.store(val, .release);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendJsonEscaped(&line_buf, &pos, stage) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"gpu_blocked_ns\":{d}}}}}\n", .{gpu_blocked_ns}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendJsonEscaped(&line_buf, &pos, kernel) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendFmt(&line_buf, &pos, "\",\"codebook\":\"", .{}) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendJsonEscaped(&line_buf, &pos, codebook) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
        return;
    };
    appendFmt(
        &line_buf,
        &pos,
        "\",\"rate_k\":{d},\"window\":{d},\"tensors\":{d},\"tiles\":{d},\"pin_pass\":{d}}}}}\n",
        .{ safe_k, window, tensors, tiles, pin_pass },
    ) catch {
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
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
        _ = dropped_records.fetchAdd(1, .monotonic);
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
