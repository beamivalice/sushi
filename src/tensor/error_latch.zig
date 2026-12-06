//! Thread-safe process-wide error latch, classification helpers, fault-injection checkpoints, and
//! op-return checker shared by Cooler (`src/tensor/`) and the `1.x` MLX facade (`src/mlx.zig`).
//!
//! Tier 0 pure module: imports ONLY `std`, `builtin`, and `../log.zig` (zero `mlx.zig`, zero `metal.zig`,
//! zero `build_options`).
const std = @import("std");
const builtin = @import("builtin");
const log = @import("../log.zig");

/// DIAGNOSTIC op counter. Every op checked via `check()` increments this relaxed counter.
pub var op_count: std.atomic.Value(u64) = .init(0);

// ── Test-only latching fault injection for `check()` ──

const LATCH_FAULT_MSG = "injected latching mlx-c raise (test only)";
const LATCH_MEMORY_FAULT_MSG = "[METAL] Command buffer execution failed: Insufficient Memory (injected latching raise, test only)";
var latch_remaining: u64 = 0;
var latch_msg: [*:0]const u8 = LATCH_FAULT_MSG.ptr;
var latch_fired = false;

fn latchFaultHit() bool {
    if (latch_remaining == 0) return false;
    latch_remaining -= 1;
    if (latch_remaining != 0) return false;
    latch_fired = true;
    return true;
}

pub fn armLatchingFaultForTest(k: u64) void {
    latch_remaining = k;
    latch_fired = false;
    latch_msg = LATCH_FAULT_MSG.ptr;
}

/// `armLatchingFaultForTest` whose raise is a Metal out-of-memory.
pub fn armLatchingMemoryFaultForTest(k: u64) void {
    armLatchingFaultForTest(k);
    latch_msg = LATCH_MEMORY_FAULT_MSG.ptr;
}

pub fn latchingFaultFiredForTest() bool {
    return latch_fired;
}

/// Check if a C-ABI op call succeeded (returns 0 on success). Keeps `error.MlxError` intact for `1.x`.
pub fn check(ret: c_int) !void {
    _ = op_count.fetchAdd(1, .monotonic);
    if (ret != 0) return error.MlxError;
    if (comptime builtin.is_test) {
        if (latchFaultHit()) {
            latchCallback(latch_msg, null);
            return error.MlxError;
        }
    }
}

// ── Process-wide thread-safe error latch ──

var mlx_error_latched = std.atomic.Value(bool).init(false);
var mlx_error_buf: [512]u8 = undefined;
var mlx_error_len: usize = 0;
/// pthread mutex: handlers may run from any thread, none carry an `Io`.
var mlx_error_mtx: std.c.pthread_mutex_t = .{};

fn lockErrBuf() void {
    _ = std.c.pthread_mutex_lock(&mlx_error_mtx);
}

fn unlockErrBuf() void {
    _ = std.c.pthread_mutex_unlock(&mlx_error_mtx);
}

/// Opens the message of an allocation the transient cap refused.
pub const transient_cap_tag = "[mlx-transient-cap]";

/// In the message of an allocation the engine's pool refused under its cap (`engine.fail`).
pub const pool_cap_tag = "PoolOverBudget";

/// A refusal under a forward's cap, MLX's transient cap or the engine's pool cap: the bill did not cover the forward.
pub fn mlxErrorIsTransientCap(msg: []const u8) bool {
    return std.mem.startsWith(u8, msg, transient_cap_tag) or std.mem.indexOf(u8, msg, pool_cap_tag) != null;
}

/// Memory-class latched messages become a memory 503 (`[METAL] ... Insufficient Memory`,
/// `[malloc]`/`[metal::malloc]` failures, `Resource limit exceeded`).
pub fn mlxErrorIsMemory(msg: []const u8) bool {
    const needles = [_][]const u8{
        "Insufficient Memory",
        "insufficient memory",
        "Unable to allocate",
        "Resource limit",
        "out of memory",
        "Out of memory",
        "maximum allowed buffer size",
    };
    for (needles) |n| {
        if (std.mem.indexOf(u8, msg, n) != null) return true;
    }
    return false;
}

/// Raises of the memory class, counted whether or not they won the latch.
pub var memory_raises = std.atomic.Value(u64).init(0);

/// Number of memory-class raises latched so far (excluding Cooler's separate pool refusal counter).
pub fn memoryRaises() u64 {
    return memory_raises.load(.monotonic);
}

/// Text of the refusal a probe on this thread is about to provoke and will settle itself (it names its step in a
/// line of its own): its raise is logged at debug, not as an error.
pub threadlocal var expected_refusal: ?[]const u8 = null;

/// Optional external reader so `src/mlx.zig` can keep its `1.x` `pub threadlocal var expected_refusal`
/// facade variable while delegating latching to `error_latch.zig`.
pub var expected_refusal_hook: std.atomic.Value(?*const fn () ?[]const u8) = .init(null);

pub fn setExpectedRefusalHook(hook: ?*const fn () ?[]const u8) void {
    expected_refusal_hook.store(hook, .release);
}

pub fn errorLogLevel(span: []const u8) log.Level {
    const want = expected_refusal orelse (if (expected_refusal_hook.load(.acquire)) |h| h() else null) orelse return .err;
    return if (std.mem.indexOf(u8, span, want) != null) .debug else .err;
}

/// C-ABI error handler callback compatible with `mlx_set_error_handler`. First error wins so
/// follow-on noise from a poisoned stream cannot hide the root cause.
pub fn latchCallback(msg: [*:0]const u8, data: ?*anyopaque) callconv(.c) void {
    _ = data;
    const span = std.mem.span(msg);
    if (mlxErrorIsTransientCap(span) or mlxErrorIsMemory(span)) _ = memory_raises.fetchAdd(1, .monotonic);
    lockErrBuf();
    defer unlockErrBuf();
    // First error wins: follow-on noise from a poisoned stream must not hide the cause.
    if (!mlx_error_latched.load(.acquire)) {
        const n = @min(span.len, mlx_error_buf.len);
        @memcpy(mlx_error_buf[0..n], span[0..n]);
        mlx_error_len = n;
        mlx_error_latched.store(true, .release);
    }
    log.atLevel(errorLogLevel(span), "[mlx] {s}\n", .{span});
}

/// Compatibility alias for `src/mlx.zig`'s handler installation.
pub const latchMlxError = latchCallback;

/// True when an error has been latched since the last `takeError`.
pub fn errorPending() bool {
    return mlx_error_latched.load(.acquire);
}

/// Peek the latch without consuming it: the name of the error `checkError` would raise, or
/// null. A slot finish must not answer 200 over a failed forward, yet must leave the latch
/// for the decode-tick wrapper that fails the rest of a batched group.
pub fn peekErrorName() ?[]const u8 {
    if (!mlx_error_latched.load(.acquire)) return null;
    lockErrBuf();
    defer unlockErrBuf();
    if (!mlx_error_latched.load(.monotonic)) return null;
    const msg = mlx_error_buf[0..mlx_error_len];
    if (mlxErrorIsTransientCap(msg)) return "TransientCapExceeded";
    return if (mlxErrorIsMemory(msg)) "OutOfMemory" else "MlxFailure";
}

/// Consume the latched message into `buf` (copied), clearing the latch.
pub fn takeError(buf: []u8) ?[]const u8 {
    if (!mlx_error_latched.load(.acquire)) return null;
    lockErrBuf();
    defer unlockErrBuf();
    if (!mlx_error_latched.load(.monotonic)) return null;
    const n = @min(mlx_error_len, buf.len);
    @memcpy(buf[0..n], mlx_error_buf[0..n]);
    mlx_error_len = 0;
    mlx_error_latched.store(false, .release);
    return buf[0..n];
}

/// Whether an error is latched, left for its reader.
pub fn errorLatched() bool {
    return mlx_error_latched.load(.acquire);
}

/// The latched message copied into `buf` without clearing it, for a log line that names the cause of a failure.
pub fn peekErrorMessage(buf: []u8) ?[]const u8 {
    if (!mlx_error_latched.load(.acquire)) return null;
    lockErrBuf();
    defer unlockErrBuf();
    if (!mlx_error_latched.load(.monotonic)) return null;
    const n = @min(mlx_error_len, buf.len);
    @memcpy(buf[0..n], mlx_error_buf[0..n]);
    return buf[0..n];
}

/// The limit named when a custom-kernel launch asks for more threads per threadgroup than
/// the compiled pipeline allows; it varies with the kernel's register and threadgroup-memory use.
pub fn threadgroupLimit(msg: []const u8) ?u32 {
    const marker = "maximum allowed threads per threadgroup (";
    const at = std.mem.indexOf(u8, msg, marker) orelse return null;
    const digits = msg[at + marker.len ..];
    const end = std.mem.indexOfScalar(u8, digits, ')') orelse return null;
    return std.fmt.parseInt(u32, digits[0..end], 10) catch null;
}

/// Consume the latch and return its limit when it is a threadgroup-size refusal; any other error stays latched.
pub fn takeThreadgroupLimit() ?u32 {
    if (!mlx_error_latched.load(.acquire)) return null;
    lockErrBuf();
    defer unlockErrBuf();
    if (!mlx_error_latched.load(.monotonic)) return null;
    const limit = threadgroupLimit(mlx_error_buf[0..mlx_error_len]) orelse return null;
    mlx_error_len = 0;
    mlx_error_latched.store(false, .release);
    return limit;
}

/// Consume the latch only when its message contains `needle`; any other error stays latched.
pub fn takeErrorIf(needle: []const u8) bool {
    if (!mlx_error_latched.load(.acquire)) return false;
    lockErrBuf();
    defer unlockErrBuf();
    if (!mlx_error_latched.load(.monotonic)) return false;
    if (std.mem.indexOf(u8, mlx_error_buf[0..mlx_error_len], needle) == null) return false;
    mlx_error_len = 0;
    mlx_error_latched.store(false, .release);
    return true;
}

/// Drop a latch a best-effort op raised and its caller already reported, so an
/// optional write or a diagnostic can never become an unrelated request's
/// `MlxFailure`. `had_error` is the caller's `errorPending()` from BEFORE the op:
/// an error that was already latched belongs to someone else and stays.
pub fn dropLatchedErrorUnless(had_error: bool) void {
    if (!had_error and errorPending()) {
        var buf: [512]u8 = undefined;
        _ = takeError(&buf);
    }
}

/// Release-build fault injection: `SUSHI_MLX_FAULT_CHUNK=<n>` latches a synthetic Metal
/// OOM at the n-th `checkError` of the process, then disarms (`tests/test_mlx_error_recovery.sh`).
const FAULT_CHUNK_MSG = "[METAL] Command buffer execution failed: Insufficient Memory (injected by SUSHI_MLX_FAULT_CHUNK). at transforms.cpp:15";
const FAULT_STEP_MSG = "[METAL] Command buffer execution failed: Insufficient Memory (injected by SUSHI_MLX_FAULT_STEP). at transforms.cpp:15";

/// One armed, self-disarming injector; prefill and decode checkpoints count separately.
pub const FaultSite = struct {
    env: [:0]const u8,
    msg: [:0]const u8,
    at: ?u64 = null,
    seen: u64 = 0,

    pub fn target(self: *FaultSite) u64 {
        if (self.at) |v| return v;
        var v: u64 = 0;
        if (std.c.getenv(self.env.ptr)) |pz| {
            v = std.fmt.parseInt(u64, std.mem.span(pz), 10) catch 0;
        }
        self.at = v;
        if (v > 0) log.warn("[mlx] FAULT INJECTION armed: {s}=#{d}\n", .{ self.env, v });
        return v;
    }

    pub fn maybeFire(self: *FaultSite) void {
        const t = self.target();
        if (t == 0) return;
        self.seen += 1;
        if (self.seen != t) return;
        self.at = 0;
        latchErrorForTest(self.msg);
    }

    pub fn reset(self: *FaultSite) void {
        self.at = null;
        self.seen = 0;
    }
};

var fault_chunk = FaultSite{ .env = "SUSHI_MLX_FAULT_CHUNK", .msg = FAULT_CHUNK_MSG };
var fault_step = FaultSite{ .env = "SUSHI_MLX_FAULT_STEP", .msg = FAULT_STEP_MSG };

/// Consume a latched failure: `error.TransientCapExceeded` for a refused allocation, `error.OutOfMemory`
/// for the memory class, else `error.MlxFailure`.
fn consumeLatch() !void {
    if (!mlx_error_latched.load(.acquire)) return;
    var buf: [512]u8 = undefined;
    const msg = takeError(&buf) orelse return;
    if (mlxErrorIsTransientCap(msg)) return error.TransientCapExceeded;
    if (mlxErrorIsMemory(msg)) return error.OutOfMemory;
    return error.MlxFailure;
}

/// The error a caught failure is reported as, its latch settled whatever the error: on the inference thread a latch
/// pending at a failure is that failure's cause (`check`'s `MlxError`, an engine maker's `HostArrayRefused`), and left
/// set it fails the next request's first checkpoint. A refusal or a Metal out-of-memory behind it is that failure.
pub fn settledError(err: anyerror) anyerror {
    var buf: [512]u8 = undefined;
    const msg = takeError(&buf);
    // The engine's pool refused the buffer: the same refusal its latched message names.
    if (err == error.PoolOverBudget) return error.TransientCapExceeded;
    const m = msg orelse return err;
    if (mlxErrorIsTransientCap(m)) return error.TransientCapExceeded;
    return if (mlxErrorIsMemory(m)) error.OutOfMemory else err;
}

pub fn settledErrorName(err: anyerror) []const u8 {
    return @errorName(settledError(err));
}

/// The end of a unit of a request's work that returned no error (a prefill, a decode tick): a latch a step of it left
/// fails the unit here, not the next request.
pub fn checkLatch() !void {
    return consumeLatch();
}

/// The end of a step that handles its own failure (a commit or an SSD flush skipped): takes a latch it left, logged
/// under `what`. Called only where no latch was pending as the step began, so the latch is the step's own.
pub fn settleHandled(what: []const u8) void {
    var buf: [512]u8 = undefined;
    const msg = takeError(&buf) orelse return;
    log.warn("{s} left an MLX error, settled: {s}\n", .{ what, msg });
}

/// Prefill checkpoint: once per chunk plus once after the last.
pub fn checkError() !void {
    fault_chunk.maybeFire();
    return consumeLatch();
}

/// Decode checkpoint: once per decode tick, after the forward. Without it a failed decode
/// forward finished 200 with garbage and handed the latch to the NEXT request's prefill.
pub fn checkErrorDecode() !void {
    fault_step.maybeFire();
    return consumeLatch();
}

/// Latches an error of the engine's own as an mlx-c error is latched.
pub fn latchError(msg: [:0]const u8) void {
    latchCallback(msg.ptr, null);
}

pub fn latchErrorForTest(msg: [:0]const u8) void {
    latchCallback(msg.ptr, null);
}

pub fn resetFaultChunkForTest() void {
    fault_chunk.reset();
    fault_step.reset();
    var buf: [512]u8 = undefined;
    _ = takeError(&buf);
}
