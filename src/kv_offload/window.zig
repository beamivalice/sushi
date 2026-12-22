//! Encode-ahead indirection ring: the per-window slab remap a sparse layer's attention reads, and the guard that keeps
//! a slab pinned until the GPU is done with the window that reads it.
//!
//! The main thread encodes layers ahead of the GPU. Each sparse layer owns one *window slot* (round-robin over
//! `W_INFLIGHT = 32`, safe against the 16-CB scheduler cap, a raised cap and RDMA's 254 flying CBs): the slot holds
//! the physical slab ids the layer's kernel indexes (`phys`) and the pins on those slabs. A slot is reusable only
//! once `ev_gpu_step >= unpin_seq`, the sequence of the GPU signal that follows the layer's attention; until then its
//! pins hold its slabs off the evictor and `acquire` blocks. The unpin runs on the completion-observer path
//! (`observeGpuStep`) and touches only this ring's lock and the pool's lock-free `unpinSlab`.
//!
//! Failure. `poison()` (an encode/commit error) makes every `acquire` fail and wakes blocked ones; pins stay until
//! `abort()`, which the scheduler calls once the committed work has drained (the `ExternalEventAbort` hook), drops
//! every pin and returns the ring to idle. `reset()` re-arms it after recovery.
//! Deadlock guards: `acquire` refuses a slot whose `unpin_seq` was never committed (waiting on a signal no
//! committed CB will raise would hang), and `commit` requires strictly increasing sequence numbers.
//! MLX-free and arch-free.

const std = @import("std");
const types = @import("types.zig");
const pool_mod = @import("pool.zig");
const io_util = @import("../io_util.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const SlabId = types.SlabId;
pub const W_INFLIGHT = types.W_INFLIGHT;

pub const Health = types.WindowHealth;
pub const SlotState = types.WindowSlotState;
pub const Error = types.WindowError;
pub const Slot = types.WindowSlot;

pub const Options = struct {
    pins_per_window: u32,
    phys_per_window: u32,
    /// External backing for all `W_INFLIGHT * phys_per_window` ids (e.g. a mapped buffer's memory); null allocates.
    phys_backing: ?[]u32 = null,
};

pub const Ring = struct {
    gpa: std.mem.Allocator,
    pool: *pool_mod.Pool,
    slots: [W_INFLIGHT]Slot = @splat(.{}),
    pin_store: []SlabId,
    phys_store: []u32,
    owns_phys: bool,
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    next_window: u64 = 0,
    last_commit_seq: u64 = 0,
    health: Health = .running,
    /// Highest `ev_gpu_step` the observer reported (monotonic).
    gpu_step: std.atomic.Value(u64) = .init(0),

    pub fn init(gpa: std.mem.Allocator, pool: *pool_mod.Pool, opts: Options) Error!Ring {
        if (opts.pins_per_window == 0 or opts.phys_per_window == 0) return error.TooManyPins;
        const pins = try gpa.alloc(SlabId, W_INFLIGHT * opts.pins_per_window);
        errdefer gpa.free(pins);
        const total_phys = W_INFLIGHT * @as(usize, opts.phys_per_window);
        var phys: []u32 = undefined;
        var owns = false;
        if (opts.phys_backing) |b| {
            if (b.len < total_phys) return error.TooManyPhys;
            phys = b[0..total_phys];
        } else {
            phys = try gpa.alloc(u32, total_phys);
            owns = true;
        }
        var r: Ring = .{ .gpa = gpa, .pool = pool, .pin_store = pins, .phys_store = phys, .owns_phys = owns };
        for (&r.slots, 0..) |*s, i| {
            s.* = .{
                .index = @intCast(i),
                .pins = pins[i * opts.pins_per_window ..][0..opts.pins_per_window],
                .phys = phys[i * opts.phys_per_window ..][0..opts.phys_per_window],
            };
        }
        return r;
    }

    /// The ring must be idle or aborted: every pin it still holds is dropped.
    pub fn deinit(self: *Ring) void {
        self.dropAllPins();
        self.gpa.free(self.pin_store);
        if (self.owns_phys) self.gpa.free(self.phys_store);
        self.* = undefined;
    }

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    fn unpinSlot(self: *Ring, s: *Slot) void {
        for (s.pins[0..s.n_pins]) |id| self.pool.unpinSlab(id);
        s.n_pins = 0;
        s.n_phys = 0;
        s.state = .free;
    }

    fn dropAllPins(self: *Ring) void {
        for (&self.slots) |*s| if (s.state != .free or s.n_pins != 0) self.unpinSlot(s);
    }

    /// Takes the next window's slot (round-robin). If the slot's previous window is still in flight, blocks until
    /// `ev_gpu_step >= unpin_seq` (the observer retires it), the ring is poisoned, or `timeout_ns` passes.
    pub fn acquire(self: *Ring, timeout_ns: ?u64) Error!*Slot {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const sw = io_util.Stopwatch.init(io_);
        const s = &self.slots[@intCast(self.next_window % W_INFLIGHT)];
        while (true) {
            if (self.health != .running) return error.Poisoned;
            switch (s.state) {
                .free => break,
                .encoding => return error.WindowStillEncoding,
                .committed => {
                    if (self.gpu_step.load(.acquire) >= s.unpin_seq) {
                        self.unpinSlot(s);
                        break;
                    }
                    if (s.unpin_seq > self.last_commit_seq) return error.UnpinNotCommitted;
                    if (timeout_ns) |limit| {
                        const spent = sw.read();
                        if (spent >= limit) return error.Timeout;
                        self.cv.waitTimeout(io_, &self.mu, .{ .duration = .{
                            .raw = .fromNanoseconds(@intCast(limit - spent)),
                            .clock = .awake,
                        } }) catch {};
                    } else {
                        self.cv.wait(io_, &self.mu) catch {};
                    }
                },
            }
        }
        s.state = .encoding;
        s.n_pins = 0;
        s.n_phys = 0;
        self.next_window += 1;
        return s;
    }

    /// Records a pin the window's slot now owns (the caller took it from `Pool.acquire`/`lookupPin`).
    pub fn addPin(self: *Ring, slot: *Slot, slab: SlabId) Error!void {
        _ = self;
        if (slot.n_pins >= slot.pins.len) return error.TooManyPins;
        slot.pins[slot.n_pins] = slab;
        slot.n_pins += 1;
    }

    /// Appends one remapped physical slab id for the kernel; returns its index in the window.
    pub fn addPhys(self: *Ring, slot: *Slot, phys_id: u32) Error!u32 {
        _ = self;
        if (slot.n_phys >= slot.phys.len) return error.TooManyPhys;
        slot.phys[slot.n_phys] = phys_id;
        slot.n_phys += 1;
        return slot.n_phys - 1;
    }

    /// The window's `ev_gpu_step` signal `commit_seq` is encoded (and will be committed); its pins release once the
    /// GPU reaches `unpin_seq`. Sequence numbers must strictly increase.
    pub fn commit(self: *Ring, slot: *Slot, commit_seq: u64, unpin_seq: u64) Error!void {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        std.debug.assert(slot.state == .encoding);
        if (commit_seq <= self.last_commit_seq) return error.CommitSeqNotMonotonic;
        slot.commit_seq = commit_seq;
        slot.unpin_seq = unpin_seq;
        slot.state = .committed;
        self.last_commit_seq = commit_seq;
    }

    /// The completion observer saw `ev_gpu_step` reach `v`: retire every window whose `unpin_seq` it passed.
    /// Never touches the pool's mutex (only its lock-free `unpinSlab`).
    pub fn observeGpuStep(self: *Ring, v: u64) void {
        var cur = self.gpu_step.load(.monotonic);
        while (v > cur) cur = self.gpu_step.cmpxchgWeak(cur, v, .acq_rel, .monotonic) orelse break;
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const now = self.gpu_step.load(.acquire);
        var any = false;
        for (&self.slots) |*s| {
            if (s.state == .committed and s.unpin_seq <= now) {
                self.unpinSlot(s);
                any = true;
            }
        }
        if (any) self.cv.broadcast(io_);
    }

    /// An error was observed: fail every `acquire`, wake the blocked ones. Pins stay until `abort`.
    pub fn poison(self: *Ring) void {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        if (self.health == .running) self.health = .poisoned;
        self.cv.broadcast(io_);
    }

    /// The committed work has drained (or the GPU is gone): drop every pin and stop. Idempotent.
    pub fn abort(self: *Ring) void {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        self.dropAllPins();
        self.health = .aborted;
        self.cv.broadcast(io_);
    }

    /// Re-arms an aborted ring after the scheduler's counters were re-based past every outstanding wait.
    pub fn reset(self: *Ring, gpu_step_base: u64) void {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        std.debug.assert(self.health == .aborted or self.health == .running);
        self.dropAllPins();
        self.gpu_step.store(gpu_step_base, .release);
        self.last_commit_seq = gpu_step_base;
        self.health = .running;
    }

    pub fn healthNow(self: *Ring) Health {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        return self.health;
    }

    /// Pins currently held across all windows.
    pub fn heldPins(self: *Ring) u32 {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        var n: u32 = 0;
        for (&self.slots) |*s| n += s.n_pins;
        return n;
    }

    /// Commits deferred-unpin slots (`unpin_seq == maxInt(u64)`) to `unpin_seq` and broadcasts waiters.
    pub fn commitDeferredSlots(self: *Ring, slots: []const *Slot, unpin_seq: u64) void {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        for (slots) |ws| {
            if (ws.state == .committed and ws.unpin_seq == std.math.maxInt(u64)) {
                ws.unpin_seq = unpin_seq;
            }
        }
        if (unpin_seq > self.last_commit_seq) {
            self.last_commit_seq = unpin_seq;
        }
        self.cv.broadcast(io_);
    }

    /// Advances `next_window` past any deferred-unpin slot (`unpin_seq == maxInt(u64)`).
    /// Returns true if the caller should flush the GPU epoch and call `reselectFreeSlot()` before `acquire()`.
    pub fn prepareNonDeferredSlot(self: *Ring) Error!bool {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const start: usize = @intCast(self.next_window % W_INFLIGHT);
        const s0 = &self.slots[start];
        if (s0.state == .committed and s0.unpin_seq == std.math.maxInt(u64)) {
            var free_idx: ?usize = null;
            var retired_idx: ?usize = null;
            var flush_idx: ?usize = null;
            const now_gpu = self.gpu_step.load(.acquire);
            for (1..W_INFLIGHT) |off| {
                const idx = (start + off) % W_INFLIGHT;
                const cand = &self.slots[idx];
                switch (cand.state) {
                    .free => {
                        free_idx = idx;
                        break;
                    },
                    .committed => {
                        if (cand.unpin_seq == std.math.maxInt(u64)) continue;
                        if (cand.unpin_seq <= now_gpu) {
                            if (retired_idx == null) retired_idx = idx;
                        } else if (flush_idx == null) {
                            flush_idx = idx;
                        }
                    },
                    .encoding => {},
                }
            }
            if (free_idx) |idx| {
                self.next_window = idx;
                return false;
            } else if (retired_idx) |idx| {
                self.next_window = idx;
                return false;
            } else if (flush_idx) |idx| {
                self.next_window = idx;
                return true;
            } else {
                return error.UnpinNotCommitted;
            }
        }
        return false;
    }

    /// After an epoch flush requested by `prepareNonDeferredSlot`, move `next_window` to any free slot if still blocked.
    pub fn reselectFreeSlot(self: *Ring) void {
        const io_ = io();
        self.mu.lockUncancelable(io_);
        defer self.mu.unlock(io_);
        const start: usize = @intCast(self.next_window % W_INFLIGHT);
        if (self.slots[start].state == .committed and self.slots[start].unpin_seq == std.math.maxInt(u64)) {
            for (1..W_INFLIGHT) |off| {
                const idx = (start + off) % W_INFLIGHT;
                if (self.slots[idx].state == .free) {
                    self.next_window = idx;
                    break;
                }
            }
        }
    }
};

// ------------------------------------------------------------------------ tests

const testing = std.testing;
const test_wait = @import("../test_wait.zig");

fn pinPage(p: *pool_mod.Pool, layer: u8, page: u32) !SlabId {
    const a = try p.acquire(.{ .req_slot = 0, .layer = layer, .req_gen = 1, .page_id = page });
    if (!a.hit) p.fillDone(a.slab);
    return a.slab;
}

/// Encodes `n` windows (one pin each) committing seq i+1 with unpin_seq = i+1+lag.
fn encodeWindows(r: *Ring, p: *pool_mod.Pool, first: u32, n: u32, lag: u64) !void {
    for (0..n) |i| {
        const w = first + @as(u32, @intCast(i));
        const slot = try r.acquire(2000 * std.time.ns_per_ms);
        try r.addPin(slot, try pinPage(p, 0, w));
        _ = try r.addPhys(slot, w);
        try r.commit(slot, w + 1, w + 1 + lag);
    }
}

test "window ring: 32 windows fit, the 33rd blocks until ev_gpu_step passes the old unpin_seq" {
    var p = try pool_mod.Pool.init(testing.allocator, .{ .n_slabs = 48 });
    defer p.deinit();
    var r = try Ring.init(testing.allocator, &p, .{ .pins_per_window = 2, .phys_per_window = 4 });
    defer r.deinit();
    // Window w commits seq w+1 and unpins at seq w+1+4: windows 0..31 committed; last seq 32.
    try encodeWindows(&r, &p, 0, W_INFLIGHT, 4);
    try testing.expectEqual(@as(u32, W_INFLIGHT), r.heldPins());
    // Slot 0 (window 0) unpins at seq 5: <= last committed 32, so waiting is legal; nothing has run yet.
    try expectError(error.Timeout, r.acquire(5 * std.time.ns_per_ms));
    const Obs = struct {
        fn run(ring: *Ring) void {
            // The GPU gets as far as seq 4 first (not enough), then 5.
            ring.observeGpuStep(4);
            var w: test_wait.Bounded = .{ .what = "acquirer to be parked", .limit_ms = 200, .silent = true };
            while (true) w.tick() catch break;
            ring.observeGpuStep(5);
        }
    };
    const t = try std.Thread.spawn(.{}, Obs.run, .{&r});
    const slot = try r.acquire(5000 * std.time.ns_per_ms);
    t.join();
    try testing.expectEqual(@as(u32, 0), slot.index);
    try testing.expect(r.gpu_step.load(.monotonic) >= 5);
    // Windows 0 (unpin 5) retired; window 1 (unpin 6) still holds its pin.
    try testing.expectEqual(@as(u32, W_INFLIGHT - 1), r.heldPins());
    try testing.expectEqual(@as(u16, 0), p.pinCount(try pinPageNoPin(&p, 0)));
    try r.commit(slot, 33, 40);
}

fn pinPageNoPin(p: *pool_mod.Pool, page: u32) !SlabId {
    const id = p.lookupPin(.{ .req_slot = 0, .layer = 0, .req_gen = 1, .page_id = page }) orelse return error.NotResident;
    p.unpinSlab(id);
    return id;
}

test "window ring: observer retires exactly the windows the GPU passed, in any order, never un-passing" {
    var p = try pool_mod.Pool.init(testing.allocator, .{ .n_slabs = 48 });
    defer p.deinit();
    var r = try Ring.init(testing.allocator, &p, .{ .pins_per_window = 1, .phys_per_window = 1 });
    defer r.deinit();
    try encodeWindows(&r, &p, 0, 10, 3); // unpin seqs 4..13
    r.observeGpuStep(6); // retires windows with unpin_seq <= 6: seqs 4,5,6 -> 3 windows
    try testing.expectEqual(@as(u32, 7), r.heldPins());
    r.observeGpuStep(2); // stale: ignored, gpu_step stays 6
    try testing.expectEqual(@as(u64, 6), r.gpu_step.load(.monotonic));
    try testing.expectEqual(@as(u32, 7), r.heldPins());
    r.observeGpuStep(100);
    try testing.expectEqual(@as(u32, 0), r.heldPins());
    for (0..10) |w| try testing.expectEqual(@as(u16, 0), p.pinCount(try pinPageNoPin(&p, @intCast(w))));
}

test "window ring: the observer's unpin never waits on the pool mutex" {
    var p = try pool_mod.Pool.init(testing.allocator, .{ .n_slabs = 8 });
    defer p.deinit();
    var r = try Ring.init(testing.allocator, &p, .{ .pins_per_window = 1, .phys_per_window = 1 });
    defer r.deinit();
    try encodeWindows(&r, &p, 0, 4, 0);
    const io_ = std.Io.Threaded.global_single_threaded.io();
    p.mu.lockUncancelable(io_); // an allocation parked on the pool lock
    const Obs = struct {
        fn run(ring: *Ring) void {
            ring.observeGpuStep(100);
        }
    };
    const t = try std.Thread.spawn(.{}, Obs.run, .{&r});
    t.join(); // would hang if the observer needed the pool mutex
    p.mu.unlock(io_);
    try testing.expectEqual(@as(u32, 0), r.heldPins());
}

test "window ring: commit sequence must strictly increase; a slot whose unpin was never committed refuses to wait" {
    var p = try pool_mod.Pool.init(testing.allocator, .{ .n_slabs = 40 });
    defer p.deinit();
    var r = try Ring.init(testing.allocator, &p, .{ .pins_per_window = 1, .phys_per_window = 1 });
    defer r.deinit();
    const s0 = try r.acquire(null);
    try r.commit(s0, 5, 6);
    const s1 = try r.acquire(null);
    try expectError(error.CommitSeqNotMonotonic, r.commit(s1, 5, 9));
    try expectError(error.CommitSeqNotMonotonic, r.commit(s1, 3, 9));
    try r.commit(s1, 6, 100); // unpin_seq 100 is in the future of any committed signal
    // Fill the rest of the ring, then wrap onto slot 0 (unpin 6 <= last_commit 31?).
    for (2..W_INFLIGHT) |i| {
        const s = try r.acquire(null);
        try r.commit(s, 6 + i, 6 + i);
    }
    // Slot 0 unpin_seq 6 <= last committed: legal wait (gpu_step 0 -> times out), then retire by observing.
    try expectError(error.Timeout, r.acquire(2 * std.time.ns_per_ms));
    r.observeGpuStep(6);
    const again = try r.acquire(null);
    try testing.expectEqual(@as(u32, 0), again.index);
    try r.commit(again, 100, 101);
    // Slot 1's unpin_seq 100 is <= last committed (100): legal. Make one whose unpin is not committed yet.
    const s1b = r.slots[1].unpin_seq;
    try testing.expect(s1b <= 100);
    r.slots[1].unpin_seq = 500; // beyond anything committed: a deadlock if waited on
    try expectError(error.UnpinNotCommitted, r.acquire(null));
}

test "window ring: a window opened and never committed blocks reuse loudly, not silently" {
    var p = try pool_mod.Pool.init(testing.allocator, .{ .n_slabs = 8 });
    defer p.deinit();
    var r = try Ring.init(testing.allocator, &p, .{ .pins_per_window = 1, .phys_per_window = 1 });
    defer r.deinit();
    for (0..W_INFLIGHT) |_| _ = try r.acquire(null); // all encoding, none committed
    try expectError(error.WindowStillEncoding, r.acquire(null));
    r.abort();
}

test "window ring: poison wakes a blocked acquirer, keeps pins until abort, reset re-arms" {
    var p = try pool_mod.Pool.init(testing.allocator, .{ .n_slabs = 48 });
    defer p.deinit();
    var r = try Ring.init(testing.allocator, &p, .{ .pins_per_window = 1, .phys_per_window = 1 });
    defer r.deinit();
    try encodeWindows(&r, &p, 0, W_INFLIGHT, 10);
    const Waiter = struct {
        result: ?Error = null,
        started: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This(), ring: *Ring) void {
            self.started.store(true, .release);
            if (ring.acquire(null)) |_| {} else |e| self.result = e;
        }
    };
    var w: Waiter = .{};
    const t = try std.Thread.spawn(.{}, Waiter.run, .{ &w, &r });
    var bw: test_wait.Bounded = .{ .what = "waiter to start" };
    while (!w.started.load(.acquire)) try bw.tick();
    r.poison();
    t.join();
    try testing.expectEqual(error.Poisoned, w.result.?);
    try testing.expectEqual(Health.poisoned, r.healthNow());
    try testing.expectEqual(@as(u32, W_INFLIGHT), r.heldPins()); // poison alone releases nothing
    try expectError(error.Poisoned, r.acquire(null));
    r.abort();
    r.abort(); // idempotent
    try testing.expectEqual(@as(u32, 0), r.heldPins());
    try testing.expectEqual(Health.aborted, r.healthNow());
    for (0..W_INFLIGHT) |i| try testing.expectEqual(@as(u16, 0), p.pinCount(try pinPageNoPin(&p, @intCast(i))));
    r.reset(1000);
    try testing.expectEqual(Health.running, r.healthNow());
    const s = try r.acquire(null);
    try r.commit(s, 1001, 1002);
}

test "window ring: external phys backing and per-window capacity limits" {
    var p = try pool_mod.Pool.init(testing.allocator, .{ .n_slabs = 4 });
    defer p.deinit();
    var backing: [W_INFLIGHT * 3]u32 = undefined;
    var r = try Ring.init(testing.allocator, &p, .{ .pins_per_window = 1, .phys_per_window = 3, .phys_backing = &backing });
    defer r.deinit();
    const s = try r.acquire(null);
    try testing.expectEqual(@as(u32, 0), try r.addPhys(s, 7));
    _ = try r.addPhys(s, 8);
    _ = try r.addPhys(s, 9);
    try expectError(error.TooManyPhys, r.addPhys(s, 10));
    try testing.expectEqual(@as(u32, 8), backing[1]);
    try r.addPin(s, try pinPage(&p, 0, 0));
    try expectError(error.TooManyPins, r.addPin(s, 0));
    try r.commit(s, 1, 1);
    r.observeGpuStep(1);
    try expectError(error.TooManyPhys, Ring.init(testing.allocator, &p, .{ .pins_per_window = 1, .phys_per_window = 4, .phys_backing = backing[0..10] }));
}
