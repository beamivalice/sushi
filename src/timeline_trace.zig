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

/// macOS `<time.h>` `CLOCK_UPTIME_RAW` (= `mach_absolute_time` in ns, matching Metal `GPUStartTime`).
const CLOCK_UPTIME_RAW: c_int = 8;

/// 0 = uninitialized, 1 = disabled, 2 = active
var state: std.atomic.Value(u8) = .init(0);
var mu: std.c.pthread_mutex_t = .{};
var fd: c_int = -1;
var atexit_registered: bool = false;
var write_buf: [65536]u8 = undefined;
var write_len: usize = 0;

/// Fast-path check: single acquire load once initialized.
pub inline fn enabled() bool {
    const s = state.load(.acquire);
    if (s != 0) return s == 2;
    return initFromEnv();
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
    flush();
}

fn flushLocked() void {
    if (fd < 0 or write_len == 0) return;
    var off: usize = 0;
    while (off < write_len) {
        const n = std.c.write(fd, write_buf[off..write_len].ptr, write_len - off);
        if (n <= 0) break;
        off += @intCast(n);
    }
    write_len = 0;
}

/// Flush any buffered JSONL records to disk. Safe to call when disabled.
pub fn flush() void {
    if (state.load(.acquire) != 2) return;
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    flushLocked();
}

fn appendLine(line: []const u8) void {
    _ = std.c.pthread_mutex_lock(&mu);
    defer _ = std.c.pthread_mutex_unlock(&mu);
    if (fd < 0) return;
    if (line.len > write_buf.len) {
        flushLocked();
        _ = std.c.write(fd, line.ptr, line.len);
        return;
    }
    if (write_len + line.len > write_buf.len) flushLocked();
    @memcpy(write_buf[write_len..][0..line.len], line);
    write_len += line.len;
}

/// Record a GPU hardware command-buffer pass span (`span` in seconds from Metal `GPUStartTime`/`GPUEndTime`).
pub fn recordGpuPass(start_s: f64, end_s: f64, phase: u8) void {
    if (!enabled()) return;
    if (!std.math.isFinite(start_s) or !std.math.isFinite(end_s)) return;
    if (start_s <= 0 or end_s <= start_s or end_s >= 1e10) return;
    const ts_ns: u64 = @intFromFloat(start_s * 1e9);
    const dur_ns: u64 = @intFromFloat((end_s - start_s) * 1e9);
    var line_buf: [256]u8 = undefined;
    const line = std.fmt.bufPrint(
        &line_buf,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"gpu\",\"event\":\"gpu.pass\",\"tid\":\"gpu0\",\"layer\":-1,\"bytes\":0,\"meta\":{{\"phase\":{d}}}}}\n",
        .{ ts_ns, dur_ns, phase },
    ) catch return;
    appendLine(line);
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
    var line_buf: [256]u8 = undefined;
    const line = std.fmt.bufPrint(
        &line_buf,
        "{{\"v\":1,\"ts_ns\":{d},\"dur_ns\":{d},\"lane\":\"cpu\",\"event\":\"{s}\",\"tid\":\"main\",\"layer\":{d},\"bytes\":0}}\n",
        .{ ts_ns, dur_ns, event, layer },
    ) catch return;
    appendLine(line);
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
    recordGpuPass(std.math.nan(f64), 10.005, 1);
    recordGpuPass(10.0, std.math.inf(f64), 1);
    recordGpuPass(10.0, 1e12, 1);
    recordSsdPread(2, 10_002_000_000, 1_500_000, 1024 * 1024, true, 1024 * 1024);
    recordBounceCopy(2, 10_003_500_000, 120_000, 512 * 1024);
    recordSlabWait(18, 800_000, 1024 * 1024);
    recordCpuSpan("cpu.verify_build", 450_000, -1);
    recordCpuSpan("cpu.engram_wait", 250_000, 14);
    flush();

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
    try t.expectEqual(@as(usize, 6), lines);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"gpu.pass\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"ssd.pread\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"cpu.bounce_copy\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"gpu.wait_slab\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"cpu.verify_build\"") != null);
    try t.expect(std.mem.indexOf(u8, data, "\"event\":\"cpu.engram_wait\"") != null);
}
