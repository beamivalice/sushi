//! Lock-free NVMe queue-depth governor shared by `kv_offload`, `expert_io` and `engram_store`.
//!
//! Measured on M1 Max (plan §2.4.3): a background `pwrite` or an unclamped multi-MiB expert read in flight next
//! to a 16 KiB KV miss read inflates that read's latency 10x-26x. The governor is four atomics and no lock, so a
//! hot path pays one relaxed/acquire op to decide:
//!   * `inflight_p0`   - synchronous KV misses and expert stalls that a GPU wait is blocked on;
//!   * `inflight_bg`   - P1 prefetch reads, capped by the caller's `max_bg`;
//!   * `expert_active` - streaming expert reads in flight;
//!   * `kv_offload_active` - the KV offload engine is live, so expert reads clamp their coalesce window.
//! P2 `pwrite` flushes are capped at `max_pwrite_bytes` and only issue while `canIssuePwrite()`.
//! MLX-free and arch-free: the host tier links it.

const std = @import("std");

/// One flush `pwrite`/`pwritev` never exceeds this (plan §2.4.2: 1 MiB writes hit P99 > 3.7 ms on AP1024R).
pub const max_pwrite_bytes: usize = 256 * 1024;
/// While KV offload is active an expert read's coalesce window is clamped to this (plan §2.4.3, P99 21.7 -> 0.7 ms).
pub const kv_expert_coalesce_cap: u64 = 512 * 1024;

pub const Governor = struct {
    inflight_p0: std.atomic.Value(u32) = .init(0),
    inflight_bg: std.atomic.Value(u32) = .init(0),
    expert_active: std.atomic.Value(u32) = .init(0),
    kv_offload_active: std.atomic.Value(bool) = .init(false),
    kv_offload_refs: std.atomic.Value(u32) = .init(0),

    /// A P0 read (a decode step's miss, or an expert read someone waits on) starts.
    pub fn enterP0(self: *Governor) void {
        _ = self.inflight_p0.fetchAdd(1, .acq_rel);
    }

    pub fn exitP0(self: *Governor) void {
        const prev = self.inflight_p0.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
    }

    /// A streaming expert read starts; P2 flushes defer until it ends.
    pub fn enterExpertRead(self: *Governor) void {
        _ = self.expert_active.fetchAdd(1, .acq_rel);
    }

    pub fn exitExpertRead(self: *Governor) void {
        const prev = self.expert_active.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
    }

    /// Takes one background (P1 prefetch) read slot unless `max_bg` are already out or a P0 read is in flight.
    pub fn tryAcquireBgRead(self: *Governor, max_bg: u32) bool {
        if (self.inflight_p0.load(.acquire) > 0) return false;
        var cur = self.inflight_bg.load(.monotonic);
        while (true) {
            if (cur >= max_bg) return false;
            cur = self.inflight_bg.cmpxchgWeak(cur, cur + 1, .acq_rel, .monotonic) orelse return true;
        }
    }

    pub fn releaseBgRead(self: *Governor) void {
        const prev = self.inflight_bg.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
    }

    /// P2 `pwrite` flushes yield to every P0 read and every streaming expert read.
    pub fn canIssuePwrite(self: *Governor) bool {
        return self.inflight_p0.load(.acquire) == 0 and self.expert_active.load(.acquire) == 0;
    }

    /// The coalesce window an expert read may use: clamped to `kv_expert_coalesce_cap` while KV offload is active.
    pub fn effectiveExpertCoalesceMax(self: *const Governor, default_max: u64) u64 {
        if (self.kv_offload_active.load(.acquire)) return @min(default_max, kv_expert_coalesce_cap);
        return default_max;
    }

    /// Refcounted: `true` acquires, `false` releases; the flag clears only at zero refs so
    /// destroying one of several live KV-offload managers never disarms the others.
    pub fn setKvOffloadActive(self: *Governor, active: bool) void {
        if (active) {
            _ = self.kv_offload_refs.fetchAdd(1, .acq_rel);
            self.kv_offload_active.store(true, .release);
        } else {
            var cur = self.kv_offload_refs.load(.acquire);
            while (cur > 0) {
                cur = self.kv_offload_refs.cmpxchgWeak(cur, cur - 1, .acq_rel, .monotonic) orelse break;
            }
            if (cur == 0 or self.kv_offload_refs.load(.acquire) == 0) self.kv_offload_active.store(false, .release);
        }
    }

    pub fn acquireKvOffload(self: *Governor) void {
        self.setKvOffloadActive(true);
    }

    pub fn releaseKvOffload(self: *Governor) void {
        self.setKvOffloadActive(false);
    }

    pub fn isKvOffloadActive(self: *const Governor) bool {
        return self.kv_offload_active.load(.acquire);
    }

    pub fn resetForTest(self: *Governor) void {
        self.inflight_p0.store(0, .release);
        self.inflight_bg.store(0, .release);
        self.expert_active.store(0, .release);
        self.kv_offload_active.store(false, .release);
        self.kv_offload_refs.store(0, .release);
    }
};

var global_governor: Governor = .{};

/// The process-wide governor.
pub fn global() *Governor {
    return &global_governor;
}

test "governor: pwrite yields to P0 reads and expert reads, and resumes when both end" {
    var g: Governor = .{};
    try std.testing.expect(g.canIssuePwrite());
    g.enterP0();
    try std.testing.expect(!g.canIssuePwrite());
    g.enterExpertRead();
    g.exitP0();
    try std.testing.expect(!g.canIssuePwrite());
    g.exitExpertRead();
    try std.testing.expect(g.canIssuePwrite());
}

test "governor: background reads cap at max_bg and refuse while a P0 read is in flight" {
    var g: Governor = .{};
    try std.testing.expect(g.tryAcquireBgRead(2));
    try std.testing.expect(g.tryAcquireBgRead(2));
    try std.testing.expect(!g.tryAcquireBgRead(2));
    g.releaseBgRead();
    g.enterP0();
    try std.testing.expect(!g.tryAcquireBgRead(2));
    g.exitP0();
    try std.testing.expect(g.tryAcquireBgRead(2));
    g.releaseBgRead();
    g.releaseBgRead();
    try std.testing.expectEqual(@as(u32, 0), g.inflight_bg.load(.monotonic));
}

test "governor: expert coalesce clamps only while kv offload is active" {
    var g: Governor = .{};
    const big: u64 = 64 * 1024 * 1024;
    try std.testing.expectEqual(big, g.effectiveExpertCoalesceMax(big));
    g.setKvOffloadActive(true);
    try std.testing.expect(g.isKvOffloadActive());
    try std.testing.expectEqual(kv_expert_coalesce_cap, g.effectiveExpertCoalesceMax(big));
    try std.testing.expectEqual(@as(u64, 4096), g.effectiveExpertCoalesceMax(4096));
    g.setKvOffloadActive(false);
    try std.testing.expectEqual(big, g.effectiveExpertCoalesceMax(big));
}

test "governor: concurrent P0/bg traffic keeps counters balanced" {
    var g: Governor = .{};
    const Worker = struct {
        fn run(gov: *Governor) void {
            for (0..2000) |_| {
                gov.enterP0();
                gov.exitP0();
                if (gov.tryAcquireBgRead(3)) gov.releaseBgRead();
                gov.enterExpertRead();
                gov.exitExpertRead();
            }
        }
    };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Worker.run, .{&g});
    for (threads) |t| t.join();
    try std.testing.expectEqual(@as(u32, 0), g.inflight_p0.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 0), g.inflight_bg.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 0), g.expert_active.load(.monotonic));
    g.resetForTest();
    try std.testing.expect(g.canIssuePwrite());
}

test "governor: global is a stable singleton" {
    try std.testing.expect(global() == global());
}
