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
extern "c" fn mach_task_self() mach_port_t;
extern "c" fn mach_thread_self() mach_port_t;
extern "c" fn task_info(target_task: mach_port_t, flavor: u32, info_out: *anyopaque, count: *u32) kern_return_t;
extern "c" fn thread_suspend(target_thread: mach_port_t) kern_return_t;
extern "c" fn thread_resume(target_thread: mach_port_t) kern_return_t;
extern "c" fn thread_get_state(target_thread: mach_port_t, flavor: c_int, old_state: *anyopaque, count: *u32) kern_return_t;
extern "c" fn mach_vm_read_overwrite(target_task: mach_port_t, address: u64, size: u64, data: u64, outsize: *u64) kern_return_t;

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
var write_buf: [262144]u8 = undefined;
var write_len: usize = 0;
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
    write_len = 0;
    if (!atexit_registered) {
        _ = atexit(&flushAtExit);
        atexit_registered = true;
    }
    state.store(2, .release);
    return true;
}

fn flushAtExit() callconv(.c) void {
    stopCpuSampler();
    flush();
}

fn writeAllFd(dst_fd: c_int, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(dst_fd, data[off..].ptr, data.len - off);
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn flushLocked() void {
    if (fd < 0 or write_len == 0) return;
    if (!writeAllFd(fd, write_buf[0..write_len])) {
        _ = dropped_records.fetchAdd(1, .monotonic);
    }
    write_len = 0;
}

/// Number of dropped records/flushes due to buffer overflow or I/O errors since process/test start.
pub fn droppedCount() u64 {
    return dropped_records.load(.acquire);
}

/// Flush any buffered JSONL records to disk. Safe to call when disabled.
pub fn flush() void {
    if (state.load(.acquire) != 2) return;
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
    if (chunk.len > write_buf.len) {
        flushLocked();
        if (!writeAllFd(fd, chunk)) {
            _ = dropped_records.fetchAdd(1, .monotonic);
        }
        return;
    }
    if (write_len + chunk.len > write_buf.len) flushLocked();
    @memcpy(write_buf[write_len..][0..chunk.len], chunk);
    write_len += chunk.len;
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

/// Record an SSD `pread` executed by an `expert_io.FillPool` worker.
pub fn recordSsdPread(worker: usize, ts_ns: u64, dur_ns: u64, delivered: usize, direct: bool, issued: usize) void {
    if (!enabled()) return;
    var line_buf: [320]u8 = undefined;
    const line = std.fmt.bufPrint(
        &line_buf,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"ssd\",\"event\":\"ssd.pread\",\"tid\":\"fill-{d}\",\"layer\":-1,\"bytes\":{d},\"meta\":{{\"direct\":{},\"issued\":{d}}}}}\n",
        .{ ts_ns, dur_ns, worker, delivered, direct, issued },
    ) catch return;
    appendLine(line);
}

/// Record a CPU bounce-buffer copy / reshuffle inside a FillPool worker.
pub fn recordBounceCopy(worker: usize, ts_ns: u64, dur_ns: u64, bytes: usize) void {
    if (!enabled() or dur_ns == 0) return;
    var line_buf: [256]u8 = undefined;
    const line = std.fmt.bufPrint(
        &line_buf,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"cpu\",\"event\":\"cpu.bounce_copy\",\"tid\":\"fill-{d}\",\"layer\":-1,\"bytes\":{d}}}\n",
        .{ ts_ns, dur_ns, worker, bytes },
    ) catch return;
    appendLine(line);
}

/// Record a causal stall waiting for a streamed expert slab on `layer`.
pub fn recordSlabWait(layer: i32, dur_ns: u64, bytes: u64) void {
    recordSlabWaitHits(layer, dur_ns, bytes, null, null);
}

/// Record a causal stall waiting for a streamed expert slab on `layer` with optional cache hit/miss counts.
pub fn recordSlabWaitHits(layer: i32, dur_ns: u64, bytes: u64, hits: ?u64, misses: ?u64) void {
    if (!enabled() or dur_ns == 0) return;
    const end_ns = nowNs();
    const ts_ns = if (end_ns >= dur_ns) end_ns - dur_ns else 0;
    var line_buf: [320]u8 = undefined;
    const line = if (hits != null and misses != null)
        std.fmt.bufPrint(
            &line_buf,
            "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"gpu\",\"event\":\"gpu.wait_slab\",\"tid\":\"main\",\"layer\":{d},\"bytes\":{d},\"meta\":{{\"hits\":{d},\"misses\":{d}}}}}\n",
            .{ ts_ns, dur_ns, layer, bytes, hits.?, misses.? },
        ) catch return
    else
        std.fmt.bufPrint(
            &line_buf,
            "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"gpu\",\"event\":\"gpu.wait_slab\",\"tid\":\"main\",\"layer\":{d},\"bytes\":{d}}}\n",
            .{ ts_ns, dur_ns, layer, bytes },
        ) catch return;
    appendLine(line);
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
    if (task_info(mach_task_self(), TASK_VM_INFO, &info, &count) != 0) return 0;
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
var cpu_sampler_stop: std.atomic.Value(bool) = .init(false);
var cpu_sampler_thread: ?std.Thread = null;
var cpu_sampler_target: mach_port_t = 0;
var cpu_sampler_interval_us: u64 = 0;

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

    _ = std.c.pthread_mutex_lock(&cpu_sampler_mu);
    defer _ = std.c.pthread_mutex_unlock(&cpu_sampler_mu);
    cpu_sampler_target = mach_thread_self();
    cpu_sampler_interval_us = us;
    if (cpu_sampler_thread == null) {
        cpu_sampler_stop.store(false, .release);
        cpu_sampler_thread = std.Thread.spawn(.{}, cpuSamplerLoop, .{}) catch null;
    }
}

pub fn stopCpuSampler() void {
    if (comptime builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return;
    cpu_sampler_stop.store(true, .release);
    _ = std.c.pthread_mutex_lock(&cpu_sampler_mu);
    const th = cpu_sampler_thread;
    cpu_sampler_thread = null;
    _ = std.c.pthread_mutex_unlock(&cpu_sampler_mu);
    if (th) |t| t.join();
}

fn cpuSamplerLoop() void {
    const ArmThreadState64 = extern struct {
        x: [29]u64,
        fp: u64,
        lr: u64,
        sp: u64,
        pc: u64,
        cpsr: u32,
        pad: u32,
    };
    const task = mach_task_self();
    const slide_raw = _dyld_get_image_vmaddr_slide(0);
    const slide: u64 = @bitCast(slide_raw);
    const interval_ns: u64 = cpu_sampler_interval_us * std.time.ns_per_us;
    const nap: std.c.timespec = .{
        .sec = @intCast(interval_ns / std.time.ns_per_s),
        .nsec = @intCast(interval_ns % std.time.ns_per_s),
    };
    var line_buf: [768]u8 = undefined;

    while (!cpu_sampler_stop.load(.acquire)) {
        _ = std.c.nanosleep(&nap, null);
        if (cpu_sampler_stop.load(.acquire) or !enabled()) break;
        const target = cpu_sampler_target;
        if (target == 0) continue;

        if (thread_suspend(target) != 0) continue;
        const ts_ns = nowNs();
        var st: ArmThreadState64 = undefined;
        var st_count: u32 = ARM_THREAD_STATE64_COUNT;
        const got_state = thread_get_state(target, ARM_THREAD_STATE64, &st, &st_count) == 0;

        var pcs: [16]u64 = undefined;
        var n_pcs: usize = 0;
        if (got_state) {
            if (st.pc != 0) {
                pcs[n_pcs] = st.pc;
                n_pcs += 1;
            }
            var fp = st.fp;
            while (n_pcs < pcs.len and fp >= 0x1000 and (fp & 7) == 0) {
                var frame: [2]u64 = .{ 0, 0 };
                var out_sz: u64 = 0;
                if (mach_vm_read_overwrite(task, fp, @sizeOf([2]u64), @intFromPtr(&frame), &out_sz) != 0 or out_sz != @sizeOf([2]u64)) break;
                const next_fp = frame[0];
                const ret_pc = frame[1] & 0x0000_FFFF_FFFF_FFFF; // strip PAC bits on arm64e
                if (ret_pc == 0) break;
                pcs[n_pcs] = ret_pc;
                n_pcs += 1;
                if (next_fp <= fp) break;
                fp = next_fp;
            }
        }
        _ = thread_resume(target);

        if (n_pcs == 0) continue;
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
        appendLine(line_buf[0..pos]);
    }
}

/// Test-only helper to direct timeline output to an explicit file path and reset cleanly.
pub fn openPathForTest(path_z: [*:0]const u8) !void {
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
    write_len = 0;
    dropped_records.store(0, .release);
    state.store(2, .release);
}

pub fn closeForTest() void {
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
