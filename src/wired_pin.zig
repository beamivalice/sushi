//! Keeps resident model memory wired in physical RAM across idle periods via POSIX `mlock(2)` /
//! `munlock(2)` on macOS so macOS's IOGPU wired collector cannot drop idle Metal residency sets
//! back to compressible anonymous memory (issue #790).
//!
//! Strictly acyclic Tier-0 host leaf (imports only `std` and `builtin`).
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const shared_cell = @import("shared_cell.zig");

const can_mlock = builtin.os.tag == .macos;

extern "c" fn mlock(addr: *const anyopaque, len: usize) c_int;
extern "c" fn munlock(addr: *const anyopaque, len: usize) c_int;
extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*const anyopaque, newlen: usize) c_int;

pub const Mode = enum(u8) {
    auto = 0,
    on = 1,
    off = 2,

    pub fn label(self: Mode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .on => "on",
            .off => "off",
        };
    }
};

/// Per-allocation pin state tracked by the owner (`MappedRegion`, `PageSlab`, `Arena`).
/// Every allocation transitions cleanly through `pin` -> optional `retryPin` -> `unpin`,
/// so `pinned_bytes` and `unpinned_bytes` stay exact with zero drift across borrows and unloads.
pub const PinState = enum(u8) {
    none = 0,
    pinned = 1,
    failed = 2,
};

pub const Snapshot = struct {
    mode: Mode,
    pinned_bytes: u64,
    unpinned_bytes: u64,
    last_errno: i32,
    supported: bool,
};

const PinGlobals = struct {
    mode_raw: std.atomic.Value(u8) = .init(@backingInt(Mode.auto)),
    pinned_bytes_atomic: std.atomic.Value(u64) = .init(0),
    unpinned_bytes_atomic: std.atomic.Value(u64) = .init(0),
    weights_pinned_atomic: std.atomic.Value(u64) = .init(0),
    weights_unpinned_atomic: std.atomic.Value(u64) = .init(0),
    last_errno_atomic: std.atomic.Value(i32) = .init(0),
    wired_limit_mb_override: ?u64 = null,
};
pub const state_cell = shared_cell.SharedOwned(.shared_cells, PinGlobals, "wired_pin_state", .{});

pub inline fn wiredLimitMbOverride() *?u64 {
    return &state_cell.get().wired_limit_mb_override;
}

/// The three limits `wireLimitsCommand` sets, as the sysctls read now (0 = unreadable, or the GPU limit undeclared).
pub const WireLimits = struct { iogpu_mb: u64 = 0, global_user_bytes: u64 = 0, user_bytes: u64 = 0 };

pub fn readSysctlU64(name: [*:0]const u8) u64 {
    var v: u64 = 0;
    var len: usize = @sizeOf(u64);
    return if (sysctlbyname(name, @ptrCast(&v), &len, null, 0) == 0 and len == @sizeOf(u64)) v else 0;
}

/// Read fresh on every call, unlike `wiredLimitBytes`: the model page shows a limit raised since sushi started.
pub fn wireLimitsNow() WireLimits {
    var mb: u32 = 0;
    var len: usize = @sizeOf(u32);
    return .{
        .iogpu_mb = if (sysctlbyname("iogpu.wired_limit_mb", @ptrCast(&mb), &len, null, 0) == 0) mb else 0,
        .global_user_bytes = readSysctlU64("vm.global_user_wire_limit"),
        .user_bytes = readSysctlU64("vm.user_wire_limit"),
    };
}

/// TEST-ONLY hooks to simulate `mlock`/`munlock` outcomes (e.g. `EAGAIN` / `ENOMEM`) deterministically.
pub const LockFn = *const fn (ptr: [*]const u8, len: usize) i32;
pub const UnlockFn = *const fn (ptr: [*]const u8, len: usize) void;
const test_seam_cells = @import("test_seam_cells.zig");

pub fn setHooksForTest(lock_fn: ?LockFn, unlock_fn: ?UnlockFn) void {
    if (comptime !build_options.test_seams) @compileError("setHooksForTest is test-only");
    test_seam_cells.state().wired_lock_hook = if (lock_fn) |f| @ptrCast(f) else null;
    test_seam_cells.state().wired_unlock_hook = if (unlock_fn) |f| @ptrCast(f) else null;
}

pub fn parseMode(text: []const u8) ?Mode {
    if (std.ascii.eqlIgnoreCase(text, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(text, "on")) return .on;
    if (std.ascii.eqlIgnoreCase(text, "off")) return .off;
    return null;
}

/// Human-readable label for common `mlock(2)` errno values (macOS XNU returns `EAGAIN` when
/// `vm.user_wire_limit`/`vm.global_user_wire_limit`/`RLIMIT_MEMLOCK` is exceeded, and `ENOMEM`
/// when pages cannot be faulted or wired).
pub fn errnoLabel(code: i32) []const u8 {
    if (code == @as(i32, @intCast(@backingInt(std.c.E.AGAIN)))) return "EAGAIN: wire limit reached";
    if (code == @as(i32, @intCast(@backingInt(std.c.E.NOMEM)))) return "ENOMEM: out of wirable memory";
    if (code == @as(i32, @intCast(@backingInt(std.c.E.PERM)))) return "EPERM: permission denied";
    if (code == @as(i32, @intCast(@backingInt(std.c.E.INVAL)))) return "EINVAL: invalid range";
    if (code == @as(i32, @intCast(@backingInt(std.c.E.NOSYS)))) return "ENOSYS: unsupported OS";
    return "mlock failed";
}

pub fn setMode(m: Mode) void {
    state_cell.get().mode_raw.store(@backingInt(m), .release);
}

pub fn getMode() Mode {
    return @fromBackingInt(@intCast(state_cell.get().mode_raw.load(.acquire)));
}

pub fn supported() bool {
    return can_mlock;
}

pub fn pinnedBytes() u64 {
    return state_cell.get().pinned_bytes_atomic.load(.acquire);
}

pub fn unpinnedBytes() u64 {
    return state_cell.get().unpinned_bytes_atomic.load(.acquire);
}

pub fn weightsPinnedBytes() u64 {
    return state_cell.get().weights_pinned_atomic.load(.acquire);
}

pub fn weightsUnpinnedBytes() u64 {
    return state_cell.get().weights_unpinned_atomic.load(.acquire);
}

pub fn noteWeightTrack(bytes: u64, pinned: bool) void {
    if (bytes == 0) return;
    const st = state_cell.get();
    if (pinned) {
        _ = st.weights_pinned_atomic.fetchAdd(bytes, .acq_rel);
    } else {
        _ = st.weights_unpinned_atomic.fetchAdd(bytes, .acq_rel);
    }
}

pub fn noteWeightPromotedPinned(bytes: u64) void {
    if (bytes == 0) return;
    const st = state_cell.get();
    _ = st.weights_unpinned_atomic.fetchSub(bytes, .acq_rel);
    _ = st.weights_pinned_atomic.fetchAdd(bytes, .acq_rel);
}

pub fn noteWeightUntrack(bytes: u64, pinned: bool) void {
    if (bytes == 0) return;
    const st = state_cell.get();
    if (pinned) {
        _ = st.weights_pinned_atomic.fetchSub(bytes, .acq_rel);
    } else {
        _ = st.weights_unpinned_atomic.fetchSub(bytes, .acq_rel);
    }
}

pub fn lastErrno() i32 {
    return state_cell.get().last_errno_atomic.load(.acquire);
}

pub fn snapshot() Snapshot {
    return .{
        .mode = getMode(),
        .pinned_bytes = pinnedBytes(),
        .unpinned_bytes = unpinnedBytes(),
        .last_errno = lastErrno(),
        .supported = hasActiveBackend(),
    };
}

fn hasActiveBackend() bool {
    return can_mlock or (comptime build_options.test_seams) and test_seam_cells.state().wired_lock_hook != null;
}

fn doLock(ptr: [*]const u8, len: usize) i32 {
    if (comptime build_options.test_seams) {
        if (test_seam_cells.state().wired_lock_hook) |raw| {
            const f: LockFn = @ptrCast(@alignCast(raw));
            return f(ptr, len);
        }
    }
    if (comptime !can_mlock) return @intCast(@backingInt(std.c.E.NOSYS));
    if (mlock(ptr, len) == 0) return 0;
    return std.c._errno().*;
}

fn doUnlock(ptr: [*]const u8, len: usize) void {
    if (comptime build_options.test_seams) {
        if (test_seam_cells.state().wired_unlock_hook) |raw| {
            const f: UnlockFn = @ptrCast(@alignCast(raw));
            f(ptr, len);
            return;
        }
    }
    if (comptime !can_mlock) return;
    _ = munlock(ptr, len);
}

/// Pins `[ptr, ptr + len)` into physical RAM if the active `--wired` policy requests it.
/// Never fails the caller directly; records `.failed` + `unpinned_bytes` on `mlock` failure
/// so post-load settlement can retry after transient load-time weights drop, then warn (`auto`)
/// or refuse (`on`).
pub fn pin(ptr: [*]const u8, len: usize) PinState {
    if (len == 0) return .none;
    const st = state_cell.get();
    const mode = getMode();
    switch (mode) {
        .off => return .none,
        .auto => if (!hasActiveBackend()) return .none,
        .on => if (!hasActiveBackend()) {
            _ = st.unpinned_bytes_atomic.fetchAdd(len, .acq_rel);
            st.last_errno_atomic.store(@intCast(@backingInt(std.c.E.NOSYS)), .release);
            return .failed;
        },
    }
    const err = doLock(ptr, len);
    if (err == 0) {
        _ = st.pinned_bytes_atomic.fetchAdd(len, .acq_rel);
        return .pinned;
    }
    _ = st.unpinned_bytes_atomic.fetchAdd(len, .acq_rel);
    st.last_errno_atomic.store(err, .release);
    return .failed;
}

/// Retries pinning an allocation that previously recorded `.failed` (for instance, because
/// temporary load-time weights pushed past `vm.user_wire_limit` before `initTrunk` freed them).
/// Returns true if `state.*` is no longer `.failed`.
pub fn retryPin(ptr: [*]const u8, len: usize, state: *PinState) bool {
    if (state.* != .failed) return true;
    if (len == 0) {
        state.* = .none;
        return true;
    }
    const st = state_cell.get();
    const mode = getMode();
    if (mode == .off or (mode == .auto and !hasActiveBackend())) {
        _ = st.unpinned_bytes_atomic.fetchSub(len, .acq_rel);
        state.* = .none;
        return true;
    }
    if (!hasActiveBackend()) return false;
    const err = doLock(ptr, len);
    if (err == 0) {
        _ = st.unpinned_bytes_atomic.fetchSub(len, .acq_rel);
        _ = st.pinned_bytes_atomic.fetchAdd(len, .acq_rel);
        state.* = .pinned;
        return true;
    }
    st.last_errno_atomic.store(err, .release);
    return false;
}

pub const UnmapPinCheck = enum(u8) {
    ok,
    pin_busy_race,
};

/// Pure zero-overhead guard predicate checked under `SUSHI_MEM_GUARD=2` before unmapping a pinned region.
pub inline fn checkUnmapSafety(pin_busy: bool) UnmapPinCheck {
    return if (pin_busy) .pin_busy_race else .ok;
}

/// Releases the pin accounting (and calls `munlock` when `.pinned`) before freeing/unmapping `[ptr, ptr + len)`.
/// Idempotent: clears `state.* = .none` so a duplicate call never double-unlocks or underflows counters.
pub fn unpin(ptr: [*]const u8, len: usize, state: *PinState) void {
    const prev = state.*;
    state.* = .none;
    if (len == 0) return;
    const st = state_cell.get();
    switch (prev) {
        .none => {},
        .pinned => {
            doUnlock(ptr, len);
            _ = st.pinned_bytes_atomic.fetchSub(len, .acq_rel);
        },
        .failed => {
            _ = st.unpinned_bytes_atomic.fetchSub(len, .acq_rel);
        },
    }
}

test "wired_pin: parseMode accepts auto, on, off case-insensitively and rejects others" {
    const t = std.testing;
    try t.expectEqual(@as(?Mode, .auto), parseMode("auto"));
    try t.expectEqual(@as(?Mode, .auto), parseMode("AUTO"));
    try t.expectEqual(@as(?Mode, .on), parseMode("on"));
    try t.expectEqual(@as(?Mode, .on), parseMode("On"));
    try t.expectEqual(@as(?Mode, .off), parseMode("off"));
    try t.expectEqual(@as(?Mode, .off), parseMode("OFF"));
    try t.expectEqual(@as(?Mode, null), parseMode(""));
    try t.expectEqual(@as(?Mode, null), parseMode("true"));
    try t.expectEqual(@as(?Mode, null), parseMode("max"));
}

test "wired_pin: errnoLabel names EAGAIN, ENOMEM, ENOSYS, and unknown codes" {
    const t = std.testing;
    try t.expect(std.mem.indexOf(u8, errnoLabel(@intCast(@backingInt(std.c.E.AGAIN))), "EAGAIN") != null);
    try t.expect(std.mem.indexOf(u8, errnoLabel(@intCast(@backingInt(std.c.E.NOMEM))), "ENOMEM") != null);
    try t.expect(std.mem.indexOf(u8, errnoLabel(@intCast(@backingInt(std.c.E.NOSYS))), "ENOSYS") != null);
    try t.expectEqualStrings("mlock failed", errnoLabel(9999));
}

test "wired_pin: mode off skips mlock and leaves counters unchanged" {
    const t = std.testing;
    const saved = getMode();
    defer setMode(saved);
    const State = struct {
        var calls: usize = 0;
        fn lock(_: [*]const u8, _: usize) i32 {
            calls += 1;
            return 0;
        }
    };
    State.calls = 0;
    setHooksForTest(State.lock, null);
    defer setHooksForTest(null, null);
    setMode(.off);

    const pin0 = pinnedBytes();
    const unp0 = unpinnedBytes();
    var buf: [64]u8 = @splat(0);
    var st = pin(&buf, buf.len);
    try t.expectEqual(PinState.none, st);
    try t.expectEqual(@as(usize, 0), State.calls);
    try t.expectEqual(pin0, pinnedBytes());
    try t.expectEqual(unp0, unpinnedBytes());
    unpin(&buf, buf.len, &st);
    try t.expectEqual(pin0, pinnedBytes());
    try t.expectEqual(unp0, unpinnedBytes());
}

test "wired_pin: failed mlock (EAGAIN/ENOMEM) tracks unpinned_bytes, retries cleanly, and unpins without drift" {
    const t = std.testing;
    const saved = getMode();
    defer setMode(saved);
    const Hook = struct {
        var err_code: i32 = 0;
        var unlocks: usize = 0;
        fn lock(_: [*]const u8, _: usize) i32 {
            return err_code;
        }
        fn unlock(_: [*]const u8, _: usize) void {
            unlocks += 1;
        }
    };
    Hook.err_code = @intCast(@backingInt(std.c.E.AGAIN));
    Hook.unlocks = 0;
    setHooksForTest(Hook.lock, Hook.unlock);
    defer setHooksForTest(null, null);
    setMode(.auto);

    const pin0 = pinnedBytes();
    const unp0 = unpinnedBytes();
    var a: [4096]u8 = undefined;
    var b: [8192]u8 = undefined;
    var c: [4096]u8 = undefined;

    // 1. Both fail with EAGAIN/ENOMEM under transient load pressure.
    var st_a = pin(&a, a.len);
    Hook.err_code = @intCast(@backingInt(std.c.E.NOMEM));
    var st_b = pin(&b, b.len);
    var st_c = pin(&c, c.len);
    try t.expectEqual(PinState.failed, st_a);
    try t.expectEqual(PinState.failed, st_b);
    try t.expectEqual(PinState.failed, st_c);
    try t.expectEqual(pin0, pinnedBytes());
    try t.expectEqual(unp0 + a.len + b.len + c.len, unpinnedBytes());
    try t.expectEqual(@as(i32, @intCast(@backingInt(std.c.E.NOMEM))), lastErrno());

    // 2. Temporary allocation `b` is freed without ever pinning: unpinned_bytes drops by b.len, zero munlock calls.
    //    Calling unpin a second time is a safe idempotent no-op.
    unpin(&b, b.len, &st_b);
    try t.expectEqual(PinState.none, st_b);
    unpin(&b, b.len, &st_b);
    try t.expectEqual(unp0 + a.len + c.len, unpinnedBytes());
    try t.expectEqual(@as(usize, 0), Hook.unlocks);

    // 3. Switching to .off and retrying clears `c` from .failed -> .none without calling mlock.
    setMode(.off);
    try t.expect(retryPin(&c, c.len, &st_c));
    try t.expectEqual(PinState.none, st_c);
    try t.expectEqual(unp0 + a.len, unpinnedBytes());

    // 4. Room is now available; retryPin transitions `a` from .failed -> .pinned.
    setMode(.auto);
    Hook.err_code = 0;
    try t.expect(retryPin(&a, a.len, &st_a));
    try t.expectEqual(PinState.pinned, st_a);
    try t.expectEqual(unp0, unpinnedBytes());
    try t.expectEqual(pin0 + a.len, pinnedBytes());

    // 5. Unpinning `a` calls munlock once and restores pinned_bytes exactly; a second unpin is a safe no-op.
    unpin(&a, a.len, &st_a);
    try t.expectEqual(PinState.none, st_a);
    unpin(&a, a.len, &st_a);
    try t.expectEqual(@as(usize, 1), Hook.unlocks);
    try t.expectEqual(pin0, pinnedBytes());
    try t.expectEqual(unp0, unpinnedBytes());
}

test "wired_pin: real macOS mlock and munlock round-trip on anonymous mmap" {
    if (comptime !can_mlock) return error.SkipZigTest;
    const t = std.testing;
    const saved = getMode();
    defer setMode(saved);
    setMode(.auto);

    const page = std.heap.pageSize();
    const mapped = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(mapped);

    const pin0 = pinnedBytes();
    const unp0 = unpinnedBytes();
    var st = pin(mapped.ptr, mapped.len);
    defer unpin(mapped.ptr, mapped.len, &st);
    try t.expectEqual(PinState.pinned, st);
    try t.expectEqual(pin0 + mapped.len, pinnedBytes());
    try t.expectEqual(unp0, unpinnedBytes());
}
