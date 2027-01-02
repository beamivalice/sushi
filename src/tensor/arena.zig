//! Cooler D97 static arena execution: shared wide arena and per-model narrow arenas,
//! address-ordered first-fit scratch placement, multi-replica host ring, mapped tail lease
//! binding/transfer, execution suspend/resume state, and test guard-canary checks.
//!
//! Strictly acyclic leaf under `src/tensor/`: imports only `plan/plan_region.zig`, `storage.zig`,
//! and `pass.zig` inside `src/tensor/` and never imports `core.zig`, `route.zig`, `pool.zig`,
//! `ops.zig`, `kernel.zig`, `matmul.zig`, `stock.zig`, `plan/plan_api.zig`, or architecture folders.

const std = @import("std");
const build_options = @import("build_options");
const metal = @import("../metal.zig");
const wired_pin = @import("../wired_pin.zig");
const fill_marks = @import("../fill_marks.zig");
const plan_region = @import("plan/plan_region.zig");
const storage = @import("storage.zig");
const pass_mod = @import("pass.zig");

const ArenaHandle = storage.ArenaHandle;
const Error = storage.Error;
const PassSeq = storage.PassSeq;
const Range = storage.Range;
const RdmaSeq = storage.RdmaSeq;
const Refusal = storage.Refusal;
const Stats = storage.Stats;
const Store = storage.Store;
const Tensor = storage.Tensor;
const gpa = storage.gpa;
const ExecEnv = pass_mod.ExecEnv;
const RdmaState = pass_mod.RdmaState;
const RdmaSync = pass_mod.RdmaSync;
const Scheduler = pass_mod.Scheduler;

/// GPU lease tracking over the mapped tail past `Layout.keep`.
pub const TailLease = struct {
    leased: bool = false,
    /// Highest pass sequence that bound bytes reaching into `[h * replicas + keep ..)`: waited before returning lease.
    end_seq: PassSeq = .none,
};

/// Active borrower state (`arenaBindTail` succeeded); `borrowTailBuffer` may increment `borrows`.
pub const BoundTail = struct {
    borrows: u32 = 0,
    lease: TailLease = .{},
};

/// Borrower unbound (`arenaUnbindTail`); once `borrows == 0 and !lease.leased`, `layout.keep` clears to `null`.
pub const DrainingTail = struct {
    borrows: u32 = 0,
    lease: TailLease = .{},
};

/// Mutually exclusive lifecycle of the mapped tail past `Layout.keep`, replacing the 5-field
/// `(tail_bound, tail_unbound, tail_borrows, tail_leased, tail_end_seq)` bag and 4× `layout.keep = null` checks.
pub const TailState = union(enum) {
    none: TailLease,
    bound: BoundTail,
    draining: DrainingTail,

    pub const empty: TailState = .{ .none = .{} };

    pub fn leaseConst(self: *const TailState) *const TailLease {
        return switch (self.*) {
            .none => |*l| l,
            .bound => |*b| &b.lease,
            .draining => |*d| &d.lease,
        };
    }

    pub fn leaseMut(self: *TailState) *TailLease {
        return switch (self.*) {
            .none => |*l| l,
            .bound => |*b| &b.lease,
            .draining => |*d| &d.lease,
        };
    }

    pub fn isBound(self: TailState) bool {
        return self == .bound;
    }

    pub fn isLeased(self: TailState) bool {
        return self.leaseConst().leased;
    }

    pub fn borrowCount(self: TailState) u32 {
        return switch (self) {
            .none => 0,
            .bound => |b| b.borrows,
            .draining => |d| d.borrows,
        };
    }

    pub fn noteEndSeq(self: *TailState, seq: PassSeq) void {
        const l = self.leaseMut();
        l.end_seq = l.end_seq.max(seq);
    }

    /// Transitions `.none` (or drained) into `.bound`, preserving any existing standalone GPU lease metadata.
    pub fn bind(self: *TailState) void {
        const lease = self.leaseConst().*;
        self.* = .{ .bound = .{ .borrows = 0, .lease = lease } };
    }

    /// Transitions into `.draining` and immediately clears `layout.keep` if neither borrows nor a GPU lease remain.
    pub fn beginDrain(self: *TailState, layout: *plan_region.Layout) void {
        const borrows = self.borrowCount();
        const lease = self.leaseConst().*;
        self.* = .{ .draining = .{ .borrows = borrows, .lease = lease } };
        self.finishDrainIfIdle(layout);
    }

    /// Single clear-keep transition helper: clears `layout.keep` and resets to `.none` once a
    /// draining tail has zero live borrows and no active GPU lease.
    pub fn finishDrainIfIdle(self: *TailState, layout: *plan_region.Layout) void {
        switch (self.*) {
            .draining => |d| if (d.borrows == 0 and !d.lease.leased) {
                const end_seq = d.lease.end_seq;
                layout.keep = null;
                self.* = .{ .none = .{ .leased = false, .end_seq = end_seq } };
            },
            .none, .bound => {},
        }
    }
};

/// The host ring's replicas: narrow executions bump persistently within the active replica and flip to the next
/// replica on overflow (wide executions flip per execution), so host writes wait only when wrapping onto a replica
/// whose prior GPU/RDMA work is still in flight.
pub const ring_replicas = 2;
comptime {
    std.debug.assert(ring_replicas <= 8);
}

pub const ExecutionKind = enum { narrow, wide };

pub const WideRefusal = struct { asked: u64, room: u64, host: bool, narrow: bool = false };

/// The engine's arena, `[host ring x replicas | scratch]`, shared by planned models (wide) or dedicated per model
/// (`NarrowArena`): executions never overlap on the same arena.
pub const Arena = struct {
    buffer: metal.Buffer,
    base: [*]u8,
    layout: plan_region.Layout,
    /// Per replica of the host ring, the last pass of the execution that filled it last.
    ring_seq: [ring_replicas]PassSeq = @splat(.none),
    rdma: storage.RdmaFences(struct {
        ring: [ring_replicas]RdmaSeq = @splat(.none),
        scratch: RdmaSeq = .none,
    }) = .{},
    /// Scratch freed while an RDMA collective may still read it: a reuse waits for that collective, never the latest.
    rdma_freed: storage.RdmaFences(RdmaFreed) = .{},
    /// Active host-ring replica and persistent bump cursor across narrow executions.
    host_replica: u32 = 0,
    host_top: u64 = 0,
    /// Completed or started arena executions.
    executions: u64 = 0,
    /// The arena stores alive now, each at its `live_at`: one alive when its execution ends escaped.
    live: std.ArrayList(*Store) = .empty,
    /// Escaped stores not yet dropped: the arena may not go under them.
    escaped: u32 = 0,
    spare: std.ArrayList(*Store) = .empty,
    /// The planned loads that hold it (`arenaFor`): it goes with the last one's `arenaRelease`.
    holders: u32 = 0,
    /// Non-null when `layout.keep != null`: `base` is an `mmap` mapping of `mapped.len` bytes wrapped via `dev.wrap`.
    mapped: ?[]align(std.heap.page_size_max) u8 = null,
    /// `mlock` pin state and byte length of `base[0..pin_len]` (unlocked before buffer release/munmap).
    pin_state: wired_pin.PinState = .none,
    pin_len: usize = 0,
    /// Lifecycle of the mapped tail past `layout.keep` (binding, borrowed mapped stores, GPU lease, drain).
    tail: TailState = .empty,
    /// High-water marks reached inside scratch and host-ring regions of this arena (for `arena_hwm` telemetry).
    scratch_hwm: u64 = 0,
    host_hwm: u64 = 0,

    pub fn asHandle(self: *Arena) *ArenaHandle {
        return @ptrCast(self);
    }

    pub fn fromHandle(h: *ArenaHandle) *Arena {
        return @ptrCast(@alignCast(h));
    }
};

/// Arena scratch ranges (`[lo, hi)` arena offsets) whose last tenant was an RDMA source at `seq`. Overflow folds the
/// oldest entry into `floor`, which every reuse then waits for.
pub const RdmaFreed = struct {
    pub const cap = 32;
    pub const Freed = struct { lo: u64 = 0, hi: u64 = 0, seq: RdmaSeq = .none };

    ranges: [cap]Freed = @splat(.{}),
    n: u32 = 0,
    floor: RdmaSeq = .none,

    pub fn note(self: *RdmaFreed, lo: u64, hi: u64, seq: RdmaSeq) void {
        if (self.n == cap) {
            var oldest: usize = 0;
            for (self.ranges[1..self.n], 1..) |r, i| if (r.seq.lt(self.ranges[oldest].seq)) {
                oldest = i;
            };
            self.floor = self.floor.max(self.ranges[oldest].seq);
            self.n -= 1;
            self.ranges[oldest] = self.ranges[self.n];
        }
        self.ranges[self.n] = .{ .lo = lo, .hi = hi, .seq = seq };
        self.n += 1;
    }

    /// Drops ranges the RDMA worker finished with and returns the highest collective still reading `[lo, hi)`.
    pub fn pendingOver(self: *RdmaFreed, lo: u64, hi: u64, done: RdmaSeq) RdmaSeq {
        if (self.floor.le(done)) self.floor = .none;
        var need = self.floor;
        var i: u32 = 0;
        while (i < self.n) {
            const r = self.ranges[i];
            if (r.seq.le(done)) {
                self.n -= 1;
                self.ranges[i] = self.ranges[self.n];
                continue;
            }
            if (r.lo < hi and lo < r.hi) need = need.max(r.seq);
            i += 1;
        }
        return need;
    }

    pub fn highest(self: *const RdmaFreed) RdmaSeq {
        var hi = self.floor;
        for (self.ranges[0..self.n]) |r| hi = hi.max(r.seq);
        return hi;
    }
};

/// Scratch bytes an execution on `ar` may place, aligned down to `Layout.alignment` so band mirroring and capacity
/// checks agree identically: up to `Layout.keep` unless the tail past it is leased.
fn scratchCap(ar: *const Arena) u64 {
    const raw = if (ar.tail.isLeased()) ar.layout.g else (ar.layout.keep orelse ar.layout.g);
    return std.mem.alignBackward(u64, raw, ar.layout.alignment);
}

/// Maps a `len`-byte block between band offsets (counted down from the cap) and scratch offsets, both ways.
fn bandMirror(ar: *const Arena, off: u64, len: u64) u64 {
    return scratchCap(ar) - off - len;
}

/// A per-model narrow arena (`[narrow_host_ring x ring_replicas | narrow_scratch]`) with its own Metal buffer,
/// live-store list, host-ring replica fence tracking, and execution counter. Isolates hosted narrow executions
/// while another model is suspended mid-wide or mid-narrow.
pub const NarrowArena = Arena;

/// An execution's placement in the arena: scratch from the scratch region by address-ordered first fit (a wide one
/// begun with a band limit keeps its small asks in a band down from the cap), and host-filled asks sequentially in
/// the host ring's replica. A reused place goes above prior dispatches on it.
pub const Region = struct {
    split: plan_region.Split = .{},
    /// Host bytes asked by this execution since its start or last `evalPoint` (enforces single-execution `WideFull`).
    host_asked: u64 = 0,
    begin: u64 = 0,
    /// Bitmask of host-ring replicas written during this execution (`1 << replica`); 0 means zero host asks.
    host_replicas_used: u8 = 0,
};

/// Arena portion of a suspended execution context, stored inside `core.SavedExecution`.
pub const SavedArena = struct {
    region: Region,
    active_arena: *Arena,
};

/// Updates `tail.end_seq` when a pass binds an arena tensor reaching into the mapped tail past `Layout.keep`,
/// and returns its host address range for `pass_mapped` fill-mark checking when the arena is mmap-backed.
pub fn noteBindTail(t: *const Tensor, seq: PassSeq) ?Range {
    if (t.store.origin != .arena) return null;
    const ar = Arena.fromHandle(t.store.origin.arena.owner);
    if (ar.layout.keep) |keep| {
        const tail_off = ar.layout.h * ar.layout.replicas + keep;
        const start = t.store.at + t.offset;
        const end = start + t.reach();
        if (end > tail_off) {
            ar.tail.noteEndSeq(seq);
            if (ar.mapped != null) return .{ .ptr = @intFromPtr(t.store.ptr) + t.offset, .len = t.reach() };
        }
    }
    return null;
}

/// TEST-ONLY guard-canary tracker for arena scratch overruns (`core.arena_check`).
pub const GuardCheck = struct {
    pub const canary: u8 = 0xA5;

    /// A guard's bytes in `ar`, and its store while that is alive.
    pub const Guard = struct { ar: *const Arena, lo: u64, hi: u64, store: ?*const Store };

    guards: std.ArrayList(Guard) = .empty,

    pub fn handOut(
        self: *GuardCheck,
        byte: ?u8,
        hits: *u64,
        skipped: *u64,
        sched: *Scheduler,
        env: ExecEnv,
        ar: *Arena,
        store: *const Store,
        place_bytes: u64,
        after: u64,
    ) Error!void {
        const b = byte orelse return;
        const lo = store.at;
        const hi = lo + place_bytes;
        // An op may ask for scratch with its pass open: only passes already handed over are waited for, never that one,
        // so a place whose last tenant ran in the open pass goes unpoisoned. A mark at level 0 names no dispatch at all.
        const ran = after >> 32 < sched.seq.raw() or @as(u32, @truncate(after)) == 0;
        if (ran and sched.flying.items.len > 0) try sched.waitFor(sched.seq.prev(), env);
        const pending_rdma = sched.rdma.rdma_pending_src_rdma_seq.max(ar.rdma.get().scratch).max(ar.rdma_freed.get().highest());
        if (ran and pending_rdma.isSome()) if (env.rdma_cfg) |rs| {
            try sched.commitOpenRdmaPass(env);
            try rs.wait(pending_rdma);
        };
        var i: usize = 0;
        while (i < self.guards.items.len) {
            const g = self.guards.items[i];
            if (g.ar == ar and g.store == null and g.lo < hi and lo < g.hi) {
                if (ran) check(ar, g, hits);
                _ = self.guards.swapRemove(i);
            } else i += 1;
        }
        if (!ran) {
            skipped.* += 1;
            return;
        }
        @memset(ar.base[lo..][0..store.len], b);
        @memset(ar.base[lo + store.len .. hi], canary);
        self.guards.append(gpa, .{ .ar = ar, .lo = lo + store.len, .hi = hi, .store = store }) catch return error.OutOfMemory;
    }

    fn check(ar: *const Arena, g: Guard, hits: *u64) void {
        for (ar.base[g.lo..g.hi]) |c| if (c != canary) {
            hits.* += 1;
            return;
        };
    }

    pub fn died(self: *GuardCheck, store: *const Store) void {
        for (self.guards.items) |*g| if (g.store == store) {
            g.store = null;
        };
    }

    pub fn purge(self: *GuardCheck, ar: *const Arena) void {
        var i: usize = 0;
        while (i < self.guards.items.len) {
            if (self.guards.items[i].ar == ar) {
                _ = self.guards.swapRemove(i);
            } else i += 1;
        }
    }

    pub fn ended(self: *GuardCheck, byte: ?u8, hits: *u64, sched: *Scheduler, env: ExecEnv, ar: *const Arena) void {
        if (byte == null) {
            self.purge(ar);
            return;
        }
        sched.syncState(env) catch {};
        var i: usize = 0;
        while (i < self.guards.items.len) {
            const g = self.guards.items[i];
            if (g.ar == ar) {
                check(ar, g, hits);
                _ = self.guards.swapRemove(i);
            } else i += 1;
        }
    }
};

/// Owns the shared wide arena, live region placement, suspension state, and cross-thread arena byte counters.
pub const Manager = struct {
    arena: ?Arena = null,
    wide_arena_bytes: u64 = 0,
    narrow_arena_bytes: u64 = 0,
    arena_total: std.atomic.Value(u64) = .init(0),
    wide_arena_total: std.atomic.Value(u64) = .init(0),
    narrow_arena_total: std.atomic.Value(u64) = .init(0),
    arena_hwm_atomic: std.atomic.Value(u64) = .init(0),
    region: Region = .{},
    /// Secondary region scratchpad swapped into `region` while an outer execution is suspended so hosted narrow
    /// executions keep a completely disjoint `Fit.gaps` buffer with zero steady-state heap allocation.
    hosted_region: Region = .{},
    /// The arena serving the currently active narrow or wide execution (either `&arena.?` or a per-model `NarrowArena`).
    active_arena: ?*Arena = null,
    /// The suspended execution's arena (used to reject re-entering it while suspended).
    suspended_arena: ?*Arena = null,
    suspended_depth: u32 = 0,
    /// Live per-model narrow arenas whose initial `mlock` failed (empty on the happy path), retried by `retryUnpinned`.
    failed_narrow: std.ArrayList(*NarrowArena) = .empty,

    fn publishTotals(self: *Manager) void {
        self.wide_arena_total.store(self.wide_arena_bytes, .monotonic);
        self.narrow_arena_total.store(self.narrow_arena_bytes, .monotonic);
        self.arena_total.store(self.wide_arena_bytes + self.narrow_arena_bytes, .monotonic);
    }

    pub fn arenaTotal(self: *const Manager) u64 {
        return self.arena_total.load(.monotonic);
    }

    pub fn wideArenaTotal(self: *const Manager) u64 {
        return self.wide_arena_total.load(.monotonic);
    }

    pub fn narrowArenaTotal(self: *const Manager) u64 {
        return self.narrow_arena_total.load(.monotonic);
    }

    /// High-water mark of bytes placed in the D97 arena (scratch + host ring), readable off the inference thread.
    pub fn arenaHwm(self: *const Manager) u64 {
        return self.arena_hwm_atomic.load(.monotonic);
    }

    pub fn arenaLayout(self: *const Manager) ?plan_region.Layout {
        return if (self.arena) |ar| ar.layout else null;
    }

    pub fn narrowArenaBytes(na: *const NarrowArena) u64 {
        return na.buffer.allocatedSize();
    }

    pub fn isSuspended(self: *const Manager) bool {
        return self.suspended_depth > 0;
    }

    /// Retries `mlock` on the shared wide arena and any live narrow arenas whose initial pin failed.
    pub fn retryUnpinned(self: *Manager) void {
        if (self.arena) |*ar| {
            if (ar.pin_state == .failed) {
                _ = wired_pin.retryPin(ar.base, ar.pin_len, &ar.pin_state);
            }
        }
        var i: usize = self.failed_narrow.items.len;
        while (i > 0) {
            i -= 1;
            const na = self.failed_narrow.items[i];
            if (wired_pin.retryPin(na.base, na.pin_len, &na.pin_state)) {
                _ = self.failed_narrow.swapRemove(i);
            }
        }
    }

    /// Allocates a dedicated per-model narrow arena (`[narrow_host_ring x ring_replicas | narrow_scratch]`).
    pub fn narrowArenaCreate(
        self: *Manager,
        layout: plan_region.Layout,
        session_active: bool,
        dev: *const metal.Device,
        refusal: Refusal,
    ) Error!*NarrowArena {
        if (self.suspended_depth > 0) return refusal.refusing("a narrow arena made while an execution is suspended", error.TensorUnsupported);
        if (session_active) return refusal.refusing("a narrow arena made inside a recording or an execution", error.TensorUnsupported);
        if (layout.replicas != ring_replicas) return refusal.refusing("a narrow arena of another number of ring replicas than the engine's", error.TensorUnsupported);
        if (layout.keep != null) return refusal.refusing("a per-model narrow arena does not support a mapped tail lease", error.TensorUnsupported);
        const na = gpa.create(NarrowArena) catch return error.OutOfMemory;
        errdefer gpa.destroy(na);
        const buffer = try dev.allocArena(layout.arenaBytes());
        const buf_bytes = buffer.bytes();
        const alloc_sz = buffer.allocatedSize();
        const pin_len: usize = if (alloc_sz > 0) alloc_sz else buf_bytes.len;
        const pin_state = wired_pin.pin(buf_bytes.ptr, pin_len);
        na.* = .{ .buffer = buffer, .base = buf_bytes.ptr, .pin_state = pin_state, .pin_len = pin_len, .layout = layout, .holders = 1 };
        if (pin_state == .failed) self.failed_narrow.append(gpa, na) catch {};
        self.narrow_arena_bytes += alloc_sz;
        self.publishTotals();
        return na;
    }

    /// Destroys a per-model narrow arena once none of its stores is alive, returning its exact bytes from `arenaTotal()`.
    pub fn narrowArenaDestroy(
        self: *Manager,
        na: *NarrowArena,
        sched: *Scheduler,
        env: ExecEnv,
        guards: *GuardCheck,
        refusal: Refusal,
    ) Error!void {
        if (self.suspended_depth > 0) return refusal.refusing("a narrow arena dropped while an execution is suspended", error.TensorUnsupported);
        if (self.active_arena == na) return refusal.refusing("a narrow arena dropped inside its execution", error.TensorUnsupported);
        if (na.live.items.len > 0 or na.escaped > 0) return refusal.refusing("a narrow arena dropped while a store of it is alive", error.TensorUnsupported);
        try sched.syncState(env);
        if (comptime build_options.test_seams) guards.purge(na);
        const bytes = na.buffer.allocatedSize();
        for (self.failed_narrow.items, 0..) |item, idx| {
            if (item == na) {
                _ = self.failed_narrow.swapRemove(idx);
                break;
            }
        }
        wired_pin.unpin(na.base, na.pin_len, &na.pin_state);
        na.buffer.release();
        metal.commitResident();
        for (na.spare.items) |store| gpa.destroy(store);
        na.spare.deinit(gpa);
        na.live.deinit(gpa);
        gpa.destroy(na);
        self.narrow_arena_bytes -= bytes;
        if (self.wide_arena_bytes == 0 and self.narrow_arena_bytes == 0) self.arena_hwm_atomic.store(0, .monotonic);
        self.publishTotals();
    }

    /// Makes the shared wide arena `layout` asks for, or keeps the one held where it holds each part at least as large.
    pub fn arenaFor(
        self: *Manager,
        layout: plan_region.Layout,
        session_active: bool,
        arena_active: bool,
        sched: *Scheduler,
        env: ExecEnv,
        guards: *GuardCheck,
        refusal: Refusal,
    ) Error!void {
        if (self.suspended_depth > 0) return refusal.refusing("an arena made while an execution is suspended", error.TensorUnsupported);
        if (session_active) return refusal.refusing("an arena made inside a recording or an execution", error.TensorUnsupported);
        if (layout.replicas != ring_replicas) return refusal.refusing("an arena of another number of ring replicas than the engine's", error.TensorUnsupported);
        var want = layout;
        var holders: u32 = 1;
        if (self.arena) |*ar| {
            if (ar.layout.alignment != layout.alignment or ar.layout.guard != layout.guard)
                return refusal.refusing("an arena of another alignment, lease, or guard than the one held", error.TensorUnsupported);
            if (ar.layout.keep != layout.keep) {
                // An unaliased second model that fits inside an already-mounted tail-aliased wide arena shares it
                // without reallocating; `arena_host.shared_tail_owner` guards the tail lease around its wide forwards.
                if (layout.keep == null and ar.layout.keep != null and layout.g <= ar.layout.g and layout.h <= ar.layout.h) {
                    ar.holders += 1;
                    return;
                }
                return refusal.refusing("an arena of another alignment, lease, or guard than the one held", error.TensorUnsupported);
            }
            if (layout.g <= ar.layout.g and layout.h <= ar.layout.h) {
                ar.holders += 1;
                return;
            }
            try self.arenaDroppable(ar, arena_active, refusal);
            want.g = @max(want.g, ar.layout.g);
            want.h = @max(want.h, ar.layout.h);
            holders += ar.holders;
        }
        const buffer, const mapped_slice = try allocArenaBuffer(env.dev, want, refusal);
        errdefer {
            buffer.release();
            metal.commitResident();
            if (mapped_slice) |m| std.posix.munmap(m);
        }
        if (self.arena != null) try self.arenaDrop(sched, env, guards);
        const buf_bytes = buffer.bytes();
        const alloc_sz = buffer.allocatedSize();
        const pin_len: usize = if (mapped_slice) |m| m.len else if (alloc_sz > 0) alloc_sz else buf_bytes.len;
        const pin_state = wired_pin.pin(buf_bytes.ptr, pin_len);
        self.arena = .{ .buffer = buffer, .base = buf_bytes.ptr, .pin_state = pin_state, .pin_len = pin_len, .mapped = mapped_slice, .layout = want, .holders = holders };
        self.wide_arena_bytes = alloc_sz;
        self.publishTotals();
    }

    fn allocArenaBuffer(dev: *const metal.Device, want: plan_region.Layout, refusal: Refusal) Error!struct { metal.Buffer, ?[]align(std.heap.page_size_max) u8 } {
        const keep = want.keep orelse return .{ try dev.allocArena(want.arenaBytes()), null };
        const page: u64 = @max(std.heap.pageSize(), std.heap.page_size_max);
        const tail_off = want.h * want.replicas + keep;
        if (keep > want.g or tail_off % page != 0)
            return refusal.refusing("an arena whose tail is not page-aligned inside the scratch region", error.TensorUnsupported);
        const mapped_len = std.mem.alignForward(usize, @max(want.arenaBytes(), 1), page);
        const mapped = std.posix.mmap(null, mapped_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
        errdefer std.posix.munmap(mapped);
        const aligned: []align(std.heap.page_size_max) u8 = @alignCast(mapped);
        const buffer = try dev.wrap(aligned.ptr, aligned.len);
        return .{ buffer, aligned };
    }

    /// A planned load lets go of the arena: it goes with the last holder, when none of its stores is alive.
    pub fn arenaRelease(
        self: *Manager,
        arena_active: bool,
        sched: *Scheduler,
        env: ExecEnv,
        guards: *GuardCheck,
        refusal: Refusal,
    ) Error!void {
        if (self.suspended_depth > 0) return refusal.refusing("the arena released while an execution is suspended", error.TensorUnsupported);
        const ar = &(self.arena orelse return);
        if (ar.holders > 1) {
            ar.holders -= 1;
            return;
        }
        try self.arenaDroppable(ar, arena_active, refusal);
        try self.arenaDrop(sched, env, guards);
    }

    fn arenaDroppable(self: *const Manager, ar: *const Arena, arena_active: bool, refusal: Refusal) Error!void {
        if (self.suspended_depth > 0) return refusal.refusing("the arena dropped while an execution is suspended", error.TensorUnsupported);
        if (arena_active and self.active_arena == ar) return refusal.refusing("the arena dropped inside an execution", error.TensorUnsupported);
        if (ar.tail.isBound()) return refusal.refusing("the arena dropped while its tail is bound by a borrower", error.TensorUnsupported);
        if (ar.tail.borrowCount() > 0) return refusal.refusing("the arena dropped while its tail buffer is borrowed by a mapped store", error.TensorUnsupported);
        if (ar.tail.isLeased()) return refusal.refusing("the arena dropped while its tail lease is held", error.TensorUnsupported);
        if (ar.live.items.len > 0 or ar.escaped > 0) return refusal.refusing("the arena dropped while a store of it is alive", error.TensorUnsupported);
    }

    fn arenaDrop(self: *Manager, sched: *Scheduler, env: ExecEnv, guards: *GuardCheck) Error!void {
        const ar = &self.arena.?;
        std.debug.assert(ar.tail.borrowCount() == 0);
        // Never unpin, release, or munmap a GPU-live mapping if `syncState` fails
        // (e.g. Metal 4 timeout with `timeout_done_cap` latched).
        try sched.syncState(env);
        if (comptime build_options.test_seams) guards.purge(ar);
        wired_pin.unpin(ar.base, ar.pin_len, &ar.pin_state);
        ar.buffer.release();
        metal.commitResident();
        if (ar.mapped) |m| std.posix.munmap(m);
        for (ar.spare.items) |store| gpa.destroy(store);
        ar.spare.deinit(gpa);
        ar.live.deinit(gpa);
        self.arena = null;
        self.wide_arena_bytes = 0;
        if (self.narrow_arena_bytes == 0) self.arena_hwm_atomic.store(0, .monotonic);
        self.publishTotals();
    }

    /// The page-aligned tail past `Layout.keep` in a mapped arena, ready to alias as `PageSlab`s; null without a kept tail.
    pub fn arenaTail(self: *const Manager) ?[]align(std.heap.page_size_max) u8 {
        const ar = &(self.arena orelse return null);
        const keep = ar.layout.keep orelse return null;
        const mapped = ar.mapped orelse return null;
        const tail_off: usize = @intCast(ar.layout.h * ar.layout.replicas + keep);
        return @alignCast(mapped[tail_off..]);
    }

    /// Claims exclusive ownership of the mapped arena tail for aliasing (`expert_stream.installAliasedLayers`).
    pub fn arenaBindTail(self: *Manager, refusal: Refusal) Error![]align(std.heap.page_size_max) u8 {
        if (self.suspended_depth > 0) return refusal.refusing("arena tail bound while an execution is suspended", error.TensorUnsupported);
        const ar = &(self.arena orelse return refusal.refusing("no arena held to bind its tail", error.TensorUnsupported));
        if (ar.tail.isBound()) return refusal.refusing("the arena tail is already bound by another borrower", error.TensorUnsupported);
        if (ar.tail.borrowCount() > 0) return refusal.refusing("the arena tail still has borrowed mapped stores alive", error.TensorUnsupported);
        const tail = self.arenaTail() orelse return refusal.refusing("the arena has no mapped tail to bind", error.TensorUnsupported);
        ar.tail.bind();
        return tail;
    }

    /// True while any `.mapped` store is borrowing the shared wide arena's `metal.Buffer` over its tail.
    pub fn hasTailBorrows(self: *const Manager) bool {
        const ar = &(self.arena orelse return false);
        return ar.tail.borrowCount() > 0;
    }

    /// Borrows the shared wide arena's `metal.Buffer` at the matching byte offset when `[ptr .. ptr + len)`
    /// lies page-aligned inside the bound mapped tail past `Layout.keep`. Avoids creating a duplicate `MTLBuffer`
    /// (which macOS IOGPU double-charges against `iogpu.wired_limit_mb` and `MTLDevice.currentAllocatedSize`).
    pub fn borrowTailBuffer(self: *Manager, ptr: [*]u8, len: usize) ?storage.TailBorrow {
        if (len == 0) return null;
        const ar = &(self.arena orelse return null);
        const bound = switch (ar.tail) {
            .bound => |*b| b,
            .none, .draining => return null,
        };
        const keep = ar.layout.keep orelse return null;
        const mapped = ar.mapped orelse return null;
        const base_addr = @intFromPtr(mapped.ptr);
        const tail_off: usize = @intCast(ar.layout.h * ar.layout.replicas + keep);
        const tail_start = base_addr + tail_off;
        const tail_end = base_addr + mapped.len;
        const req_start = @intFromPtr(ptr);
        if (req_start % std.heap.pageSize() != 0) return null;
        const req_end = std.math.add(usize, req_start, len) catch return null;
        if (req_start < tail_start or req_end > tail_end) return null;
        std.debug.assert(@intFromPtr(ar.base) == base_addr);
        bound.borrows += 1;
        return .{
            .buffer = ar.buffer,
            .at = req_start - base_addr,
            .owner = ar.asHandle(),
        };
    }

    /// Releases one borrowed-tail reference when a `.mapped` store backed by the arena tail is destroyed.
    pub fn releaseTailBorrow(_: *Manager, owner: *ArenaHandle) void {
        const ar = Arena.fromHandle(owner);
        switch (ar.tail) {
            .bound => |*b| {
                std.debug.assert(b.borrows > 0);
                b.borrows -= 1;
            },
            .draining => |*d| {
                std.debug.assert(d.borrows > 0);
                d.borrows -= 1;
                ar.tail.finishDrainIfIdle(&ar.layout);
            },
            .none => unreachable,
        }
    }

    /// Releases the borrower's claim on the mapped arena tail after all aliased slabs have been destroyed.
    pub fn arenaUnbindTail(self: *Manager) void {
        std.debug.assert(self.suspended_depth == 0);
        const ar = &(self.arena orelse return);
        ar.tail.beginDrain(&ar.layout);
    }

    /// True while the tail past `Layout.keep` is leased from its borrower for GPU use.
    pub fn arenaLeaseHeld(self: *const Manager) bool {
        const ar = &(self.arena orelse return false);
        return ar.tail.isLeased();
    }

    /// Leases the arena's tail past `Layout.keep` to the GPU after its borrower drains its aliased slabs.
    pub fn arenaTakeLease(self: *Manager, arena_active: bool, refusal: Refusal) Error!void {
        if (self.suspended_depth > 0) return refusal.refusing("a tail lease taken while an execution is suspended", error.TensorUnsupported);
        const ar = &(self.arena orelse return refusal.refusing("a tail lease without an arena", error.TensorUnsupported));
        if (ar.layout.keep == null or ar.mapped == null)
            return refusal.refusing("a tail lease on an arena without Layout.keep", error.TensorUnsupported);
        if (arena_active)
            return refusal.refusing("a tail lease taken inside an execution", error.TensorUnsupported);
        if (ar.tail.isLeased()) return;
        if (self.arenaTail()) |tail| {
            if (fill_marks.liveCount() != 0 and fill_marks.snapshot().met(@intFromPtr(tail.ptr), tail.len) != null)
                return error.ReadsFillingSlab;
        }
        ar.tail.leaseMut().leased = true;
    }

    /// Waits for any pass touching the arena's tail to complete and returns the tail lease to the borrower.
    pub fn arenaReturnLease(self: *Manager, arena_active: bool, sched: *Scheduler, env: ExecEnv, refusal: Refusal) Error!void {
        if (self.suspended_depth > 0) return refusal.refusing("a tail lease returned while an execution is suspended", error.TensorUnsupported);
        const ar = &(self.arena orelse return);
        if (!ar.tail.isLeased()) return;
        if (arena_active)
            return refusal.refusing("a tail lease returned inside an execution", error.TensorUnsupported);
        const tail_off = ar.layout.h * ar.layout.replicas + (ar.layout.keep orelse ar.layout.g);
        for (ar.live.items) |store| {
            if (store.at + store.len > tail_off)
                return refusal.refusing("a tail lease returned while a store in the tail is alive", error.TensorUnsupported);
        }
        const end_seq = ar.tail.leaseConst().end_seq;
        if (sched.pass != null and end_seq.ge(sched.seq)) try sched.submit(env);
        if (end_seq.gt(sched.done)) sched.waitFor(end_seq, env) catch |e| {
            if (end_seq.le(sched.done)) {
                ar.tail.leaseMut().leased = false;
                ar.tail.finishDrainIfIdle(&ar.layout);
            }
            return e;
        };
        ar.tail.leaseMut().leased = false;
        ar.tail.finishDrainIfIdle(&ar.layout);
    }

    /// Swaps out live region state for execution suspension (preconditions already verified by caller).
    pub fn suspendState(self: *Manager, ar: *Arena) SavedArena {
        const saved: SavedArena = .{ .region = self.region, .active_arena = ar };
        self.region = self.hosted_region;
        self.hosted_region = .{};
        self.suspended_arena = ar;
        self.active_arena = null;
        self.suspended_depth = 1;
        return saved;
    }

    /// Restores arena state after a suspended execution resumes.
    pub fn resumeState(self: *Manager, saved: SavedArena) void {
        std.debug.assert(self.suspended_depth == 1);
        std.debug.assert(self.active_arena == null);
        std.debug.assert(self.suspended_arena == saved.active_arena);
        self.hosted_region = self.region;
        self.region = saved.region;
        self.active_arena = saved.active_arena;
        self.suspended_arena = null;
        self.suspended_depth = 0;
    }

    pub fn resetSuspendedForTest(self: *Manager) void {
        self.suspended_depth = 0;
        self.suspended_arena = null;
        self.active_arena = null;
        self.region.split.reset(0);
        self.hosted_region.split.reset(0);
    }

    pub fn beginRegion(
        self: *Manager,
        kind: ExecutionKind,
        target: ?*NarrowArena,
        band_limit: u64,
        session_active: bool,
        into_armed: bool,
        sched: *Scheduler,
        rdma_cfg: ?RdmaSync,
        stats: *Stats,
        refused_wide: *?WideRefusal,
        refusal: Refusal,
    ) Error!void {
        if (session_active) return refusal.refusing("an execution begun inside a recording or another execution", error.TensorUnsupported);
        if (into_armed) return refusal.refusing("an execution begun with an `into` armed", error.TensorUnsupported);
        if (self.suspended_depth > 0) {
            if (kind == .wide) return refusal.refusing("a wide execution while another execution is suspended", error.TensorUnsupported);
            const na = target orelse return refusal.refusing("a narrow execution without a dedicated NarrowArena while suspended", error.TensorUnsupported);
            if (na == self.suspended_arena) return refusal.refusing("re-entering the suspended arena", error.TensorUnsupported);
        }
        const ar: *Arena = if (target) |na| na else &(self.arena orelse return refusal.refusing("an execution with no arena made", error.TensorUnsupported));
        const active_guard: u64 = if (comptime build_options.test_seams) ar.layout.guard else 0;
        self.region.split.resetWithGuard(if (kind == .wide) band_limit else 0, active_guard);
        self.region.host_asked = 0;
        self.region.begin = sched.markNow();
        self.region.host_replicas_used = 0;
        ar.executions += 1;
        const marks = ar.rdma.get();
        if (marks.scratch.gt(sched.rdma.gpu_waited_rdma)) {
            sched.rdma.pass_wait_rdma = sched.rdma.pass_wait_rdma.max(marks.scratch);
        }
        if (sched.rdma.rdma_pending_src_rdma_seq.gt(sched.rdma.gpu_waited_rdma)) {
            sched.rdma.pass_wait_rdma = sched.rdma.pass_wait_rdma.max(sched.rdma.rdma_pending_src_rdma_seq);
        }
        if (ar.escaped == 0 and ar.host_top > 0) {
            if (kind == .wide) {
                ar.host_replica = (ar.host_replica + 1) % ar.layout.replicas;
                ar.host_top = 0;
            } else if (ar.ring_seq[ar.host_replica].le(sched.done) and (marks.ring[ar.host_replica].isNone() or rdma_cfg == null or marks.ring[ar.host_replica].le(RdmaState.doneCachedSeq(rdma_cfg)))) {
                ar.host_top = 0;
            }
        }
        refused_wide.* = null;
        self.active_arena = ar;
        if (kind == .narrow) stats.executions += 1 else stats.wide_executions += 1;
    }

    pub fn endRegion(
        self: *Manager,
        was_wide: bool,
        sched: *Scheduler,
        env: ExecEnv,
        guards: *GuardCheck,
        guard_byte: ?u8,
        guard_hits: *u64,
        refusal: Refusal,
    ) Error!void {
        const ar = self.active_arena.?;
        const alive = ar.live.items.len;
        self.leaveRegion(ar, was_wide, sched, env, guards, guard_byte, guard_hits);
        if (alive > 0) return refusal.refusing("an execution ended with a store of it still alive", error.PlanEscape);
    }

    pub fn abortRegion(
        self: *Manager,
        was_wide: bool,
        sched: *Scheduler,
        env: ExecEnv,
        guards: *GuardCheck,
        guard_byte: ?u8,
        guard_hits: *u64,
    ) bool {
        const ar = self.active_arena orelse return false;
        self.leaveRegion(ar, was_wide, sched, env, guards, guard_byte, guard_hits);
        return true;
    }

    fn leaveRegion(
        self: *Manager,
        ar: *Arena,
        was_wide: bool,
        sched: *Scheduler,
        env: ExecEnv,
        guards: *GuardCheck,
        guard_byte: ?u8,
        guard_hits: *u64,
    ) void {
        if (comptime build_options.test_seams) guards.ended(guard_byte, guard_hits, sched, env, ar);
        if (was_wide) {
            const high = self.region.split.high();
            env.stats.wide_high = @max(env.stats.wide_high, high);
            env.stats.wide_last_high = high;
        }
        const ar_used = @min(ar.layout.arenaBytes(), ar.scratch_hwm +| ar.host_hwm);
        if (ar_used > self.arena_hwm_atomic.load(.monotonic)) {
            self.arena_hwm_atomic.store(ar_used, .monotonic);
        }
        const marks = ar.rdma.update();
        if (self.region.host_replicas_used != 0) {
            const end_seq = if (sched.pass != null) sched.seq else sched.seq.prev();
            for (0..ar.layout.replicas) |rep| {
                if ((self.region.host_replicas_used & (@as(u8, 1) << @intCast(rep))) != 0) {
                    ar.ring_seq[rep] = ar.ring_seq[rep].max(end_seq);
                    marks.ring[rep] = marks.ring[rep].max(sched.rdma.rdma_seq_submitted);
                }
            }
        }
        if (sched.rdma.rdma_pending_src_rdma_seq.gt(sched.rdma.gpu_waited_rdma)) {
            marks.scratch = marks.scratch.max(sched.rdma.rdma_pending_src_rdma_seq);
        }
        const freed = ar.rdma_freed.update();
        if (freed.highest().gt(sched.rdma.gpu_waited_rdma)) marks.scratch = marks.scratch.max(freed.highest());
        freed.* = .{};
        for (ar.live.items) |store| store.escaped = true;
        ar.escaped += @intCast(ar.live.items.len);
        ar.live.clearRetainingCapacity();
        self.active_arena = null;
    }

    pub fn arenaStore(
        self: *Manager,
        len: usize,
        for_host: bool,
        narrow_mode: bool,
        sched: *Scheduler,
        env: ExecEnv,
        guards: *GuardCheck,
        guard_byte: ?u8,
        guard_hits: *u64,
        guard_skipped: *u64,
        refused_wide: *?WideRefusal,
        refusal: Refusal,
    ) Error!*Store {
        const ar = self.active_arena.?;
        const aligned = std.mem.alignForward(u64, @max(len, 1), ar.layout.alignment);
        const place_len = if (for_host) aligned else aligned + (if (comptime build_options.test_seams) ar.layout.guard else 0);
        var at: u64 = undefined;
        var after: u64 = self.region.begin;
        var gap_mark: u64 = 0;
        if (for_host) {
            if (self.region.host_asked + place_len > ar.layout.h) {
                if (refused_wide.* == null) refused_wide.* = .{ .asked = self.region.host_asked + place_len, .room = ar.layout.h, .host = true, .narrow = narrow_mode };
                return refusal.refusing("an execution's host asks past the region the load holds", error.WideFull);
            }
            if (ar.host_top + place_len > ar.layout.h) {
                const cur_rep = ar.host_replica;
                if ((self.region.host_replicas_used & (@as(u8, 1) << @intCast(cur_rep))) != 0) {
                    ar.ring_seq[cur_rep] = ar.ring_seq[cur_rep].max(if (sched.pass != null) sched.seq else sched.seq.prev());
                    const marks = ar.rdma.update();
                    marks.ring[cur_rep] = marks.ring[cur_rep].max(sched.rdma.rdma_seq_submitted);
                }
                const next_rep: u32 = (cur_rep + 1) % ar.layout.replicas;
                const next_base = next_rep * ar.layout.h;
                var next_top: u64 = 0;
                for (ar.live.items) |live_store| switch (live_store.origin) {
                    .arena => |a| if (a.host and a.at >= next_base and a.at < next_base + ar.layout.h) {
                        next_top = @max(next_top, a.at - next_base + a.len);
                    },
                    else => {},
                };
                if (next_top + place_len > ar.layout.h) {
                    if (refused_wide.* == null) refused_wide.* = .{ .asked = next_top + place_len, .room = ar.layout.h, .host = true, .narrow = narrow_mode };
                    return refusal.refusing("an execution's host asks past the region the load holds", error.WideFull);
                }
                const seq = ar.ring_seq[next_rep];
                if (seq.gt(sched.done)) try sched.waitFor(seq, env);
                const rseq = ar.rdma.get().ring[next_rep];
                if (rseq.isSome()) if (env.rdma_cfg) |rs| try rs.wait(rseq);
                ar.host_replica = next_rep;
                ar.host_top = next_top;
            } else if (ar.host_top == 0 and (self.region.host_replicas_used & (@as(u8, 1) << @intCast(ar.host_replica))) == 0) {
                const seq = ar.ring_seq[ar.host_replica];
                if (seq.gt(sched.done)) try sched.waitFor(seq, env);
                const rseq = ar.rdma.get().ring[ar.host_replica];
                if (rseq.isSome()) if (env.rdma_cfg) |rs| try rs.wait(rseq);
            }
            at = ar.host_replica * ar.layout.h + ar.host_top;
        } else {
            const cap = scratchCap(ar);
            const split = &self.region.split;
            const in_band = split.inBand(place_len);
            const fit = if (in_band) &split.band else &split.low;
            const prev = fit.*;
            const got = if (narrow_mode) blk: {
                const band_limit = std.mem.alignBackward(u64, cap / 8, ar.layout.alignment);
                const small_limit = @min(@as(u64, 4 << 20), band_limit);
                break :blk fit.takePreferColdBand(gpa, place_len, (sched.seq.raw() << 32) | 1, cap, small_limit, band_limit) catch return error.OutOfMemory;
            } else split.take(place_len);
            const reach = if (narrow_mode) fit.narrowHigh() else split.high();
            if (reach > cap) {
                fit.untake(gpa, got.at, place_len, got.mark, prev);
                if (!ar.tail.isLeased() and ar.layout.keep != null and reach <= std.mem.alignBackward(u64, ar.layout.g, ar.layout.alignment))
                    return refusal.refusing("an execution's scratch past Layout.keep without the tail lease", error.PlanNeedsLease);
                if (refused_wide.* == null) refused_wide.* = .{ .asked = reach, .room = cap, .host = false, .narrow = narrow_mode };
                return refusal.refusing("an execution's scratch past the region the load holds", error.WideFull);
            }
            at = ar.layout.h * ar.layout.replicas + (if (in_band) bandMirror(ar, got.at, place_len) else got.at);
            if (reach > ar.scratch_hwm) ar.scratch_hwm = reach;
            gap_mark = got.mark;
            after = @max(after, got.mark);
        }
        errdefer if (!for_host) self.giveScratch(ar, at, place_len, gap_mark);
        try ar.live.ensureUnusedCapacity(gpa, 1);
        const popped = ar.spare.pop();
        const prev_bind_seq: PassSeq = if (popped) |s| s.bind_seq else .none;
        const prev_gen: u32 = if (popped) |s| s.gen else 0;
        const next_gen: u32 = if (prev_gen +% 1 == 0) 1 else prev_gen +% 1;
        const store = popped orelse (gpa.create(Store) catch return error.OutOfMemory);
        errdefer ar.spare.append(gpa, store) catch gpa.destroy(store);
        store.* = .{
            .buffer = ar.buffer,
            .at = at,
            .ptr = ar.base + at,
            .len = len,
            .bind_seq = prev_bind_seq,
            .gen = next_gen,
            .origin = .{ .arena = .{ .owner = ar.asHandle(), .at = at, .len = place_len, .host = for_host } },
            // Seed with the prior tenant's gap mark so dropping an undispatched store never regresses the gap's
            // ordering edge (or RDMA mark) back to 0.
            .level_seq = PassSeq.from(gap_mark >> 32),
            .level_hi = @truncate(gap_mark),
        };
        const floor: u32 = @truncate(after);
        if (after >> 32 == sched.seq.raw() and floor > 0) {
            store.lev_seq = sched.seq;
            store.lev_read = floor;
            store.lev_write = floor;
            store.lev_whole = floor;
            env.stats.arena_floors += 1;
        }
        if (!for_host) {
            const scratch_rdma = ar.rdma.get().scratch;
            if (scratch_rdma.gt(sched.rdma.gpu_waited_rdma)) {
                sched.rdma.pass_wait_rdma = sched.rdma.pass_wait_rdma.max(scratch_rdma);
            }
            const freed = ar.rdma_freed.update();
            if (freed.n > 0 or freed.floor.isSome()) {
                const reader = freed.pendingOver(at, at + place_len, RdmaState.doneCachedSeq(env.rdma_cfg));
                if (reader.gt(sched.rdma.gpu_waited_rdma)) sched.rdma.pass_wait_rdma = sched.rdma.pass_wait_rdma.max(reader);
            }
        }
        if (comptime build_options.test_seams) if (!for_host) try guards.handOut(guard_byte, guard_hits, guard_skipped, sched, env, ar, store, place_len, after);
        if (for_host) {
            ar.host_top += place_len;
            const host_end = ar.host_replica * ar.layout.h + ar.host_top;
            if (host_end > ar.host_hwm) ar.host_hwm = host_end;
            self.region.host_asked += place_len;
            self.region.host_replicas_used |= @as(u8, 1) << @intCast(ar.host_replica);
        }
        store.live_at = @intCast(ar.live.items.len);
        ar.live.appendAssumeCapacity(store);
        if (narrow_mode) env.stats.arena_asks += 1 else env.stats.wide_asks += 1;
        return store;
    }

    /// Returns the scratch store `[at, at + len)` (arena offsets) to the half of the region that placed it.
    fn giveScratch(self: *Manager, ar: *const Arena, at: u64, len: u64, mark: u64) void {
        const split = &self.region.split;
        const rel = at - ar.layout.h * ar.layout.replicas;
        const lo = if (split.inBand(len)) bandMirror(ar, rel, len) else rel;
        split.give(gpa, lo, lo + len, mark) catch {};
    }

    pub fn dropArenaStore(
        self: *Manager,
        store: *Store,
        owner_handle: *ArenaHandle,
        at: u64,
        len: u64,
        host: bool,
        sched: *Scheduler,
        env: ExecEnv,
        guards: *GuardCheck,
    ) void {
        const ar = Arena.fromHandle(owner_handle);
        if (comptime build_options.test_seams) if (!host) guards.died(store);
        if (store.escaped) {
            ar.escaped -= 1;
        } else {
            std.debug.assert(self.active_arena == ar);
            if (!host) {
                const reader = store.rdma.get().last();
                if (reader.gt(RdmaState.doneCachedSeq(env.rdma_cfg))) ar.rdma_freed.update().note(at, at + len, reader);
                self.giveScratch(ar, at, len, pass_mod.markOf(store));
            }
            const last = ar.live.pop().?;
            if (last != store) {
                ar.live.items[store.live_at] = last;
                last.live_at = store.live_at;
            }
        }
        ar.spare.append(gpa, store) catch {
            if (store.seq.gt(sched.done) or store.bind_seq == sched.seq) {
                sched.waitFor(store.seq.max(store.bind_seq), env) catch {};
            }
            _ = sched.writers.remove(store);
            gpa.destroy(store);
        };
    }

    /// Reclaims host-ring bytes past the highest host ask still alive after a synchronized `evalPoint`.
    pub fn resetHostRingAfterEval(self: *Manager) void {
        const ar = self.active_arena.?;
        const base = ar.host_replica * ar.layout.h;
        var cur_top: u64 = 0;
        var live_host_bytes: u64 = 0;
        var live_reps: u8 = 0;
        for (ar.live.items) |store| switch (store.origin) {
            .arena => |a| if (a.host) {
                live_host_bytes += a.len;
                if (ar.layout.h > 0) live_reps |= @as(u8, 1) << @intCast(a.at / ar.layout.h);
                if (a.at >= base and a.at < base + ar.layout.h) {
                    cur_top = @max(cur_top, a.at - base + a.len);
                }
            },
            else => {},
        };
        ar.host_top = cur_top;
        self.region.host_asked = live_host_bytes;
        self.region.host_replicas_used = live_reps;
    }
};

test "arena: wide band refuses reach past aligned scratchCap without overlap or underflow" {
    const t = std.testing;

    var backing: [2048]u8 align(256) = @splat(0);
    var stats: Stats = .{};
    var refused_fill: pass_mod.RefusedFill = .{};
    var profiler: pass_mod.KernelProfiler = .{};
    var retired: std.ArrayList(*Store) = .empty;
    defer retired.deinit(gpa);
    var mapped_counters: storage.MappedCounters = .{};
    var dev: metal.Device = undefined;
    const env: ExecEnv = .{
        .dev = &dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = null,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    var sched: Scheduler = .{};
    var guards: GuardCheck = .{};
    var guard_hits: u64 = 0;
    var guard_skipped: u64 = 0;
    var why: ?[]const u8 = null;
    const ref: Refusal = .{ .why = &why };

    const cleanupArena = struct {
        fn run(mgr: *Manager) void {
            if (mgr.arena) |*ar| {
                for (ar.live.items) |st| gpa.destroy(st);
                ar.live.deinit(gpa);
                for (ar.spare.items) |st| gpa.destroy(st);
                ar.spare.deinit(gpa);
                mgr.arena = null;
            }
            mgr.active_arena = null;
            mgr.region.split.deinit(gpa);
            mgr.region.split = .{};
        }
    }.run;

    // Case 1: alignBackward(1000, 256) = 768 < reach (576 + 320 = 896) <= 1000 must refuse WideFull, not overlap low.
    {
        var mgr: Manager = .{};
        defer cleanupArena(&mgr);
        mgr.arena = .{
            .buffer = undefined,
            .base = &backing,
            .layout = .{ .g = 1000, .h = 0, .replicas = ring_replicas, .alignment = 256, .guard = 64 },
            .holders = 1,
        };
        var refused_wide: ?WideRefusal = null;
        try mgr.beginRegion(.wide, null, 320, false, false, &sched, null, &stats, &refused_wide, ref);
        const low_store = try mgr.arenaStore(257, false, false, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref);
        try t.expectEqual(@as(u64, 0), low_store.at);
        try t.expectError(
            error.WideFull,
            mgr.arenaStore(1, false, false, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref),
        );
        try t.expectEqual(WideRefusal{ .asked = 896, .room = 768, .host = false }, refused_wide.?);
        try t.expectEqual(@as(u64, 0), mgr.region.split.band.high);
    }

    // Case 2: alignBackward(700, 256) = 512 < reach (576) <= 700 on a band ask must refuse WideFull, not underflow.
    {
        var mgr: Manager = .{};
        defer cleanupArena(&mgr);
        mgr.arena = .{
            .buffer = undefined,
            .base = &backing,
            .layout = .{ .g = 700, .h = 0, .replicas = ring_replicas, .alignment = 256, .guard = 64 },
            .holders = 1,
        };
        var refused_wide: ?WideRefusal = null;
        try mgr.beginRegion(.wide, null, 600, false, false, &sched, null, &stats, &refused_wide, ref);
        try t.expectError(
            error.WideFull,
            mgr.arenaStore(257, false, false, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref),
        );
        try t.expectEqual(WideRefusal{ .asked = 576, .room = 512, .host = false }, refused_wide.?);
    }

    // Case 3: unleased tail with unaligned layout.g = 700 (aligned 512) must refuse WideFull, not spurious PlanNeedsLease.
    {
        var mgr: Manager = .{};
        defer cleanupArena(&mgr);
        mgr.arena = .{
            .buffer = undefined,
            .base = &backing,
            .layout = .{ .g = 700, .h = 0, .replicas = ring_replicas, .alignment = 256, .keep = 512, .guard = 64 },
            .holders = 1,
        };
        var refused_wide: ?WideRefusal = null;
        try mgr.beginRegion(.wide, null, 600, false, false, &sched, null, &stats, &refused_wide, ref);
        try t.expectError(
            error.WideFull,
            mgr.arenaStore(257, false, false, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref),
        );
        try t.expectEqual(WideRefusal{ .asked = 576, .room = 512, .host = false, .narrow = false }, refused_wide.?);
    }

    // Case 4: narrow-mode scratch & host-ring refusals latch `narrow = true`.
    {
        var mgr: Manager = .{};
        defer cleanupArena(&mgr);
        mgr.arena = .{
            .buffer = undefined,
            .base = &backing,
            .layout = .{ .g = 512, .h = 256, .replicas = ring_replicas, .alignment = 256, .guard = 64 },
            .holders = 1,
        };
        var refused_wide: ?WideRefusal = null;
        try mgr.beginRegion(.narrow, null, 0, false, false, &sched, null, &stats, &refused_wide, ref);
        try t.expectError(
            error.WideFull,
            mgr.arenaStore(512, false, true, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref),
        );
        try t.expectEqual(WideRefusal{ .asked = 576, .room = 512, .host = false, .narrow = true }, refused_wide.?);

        refused_wide = null;
        try t.expectError(
            error.WideFull,
            mgr.arenaStore(512, true, true, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref),
        );
        try t.expectEqual(WideRefusal{ .asked = 512, .room = 256, .host = true, .narrow = true }, refused_wide.?);
    }
}

test "arena: dropping an undispatched scratch store preserves the prior tenant's gap mark (D5-02)" {
    const t = std.testing;

    var backing: [2048]u8 align(256) = @splat(0);
    var stats: Stats = .{};
    var refused_fill: pass_mod.RefusedFill = .{};
    var profiler: pass_mod.KernelProfiler = .{};
    var retired: std.ArrayList(*Store) = .empty;
    defer retired.deinit(gpa);
    var mapped_counters: storage.MappedCounters = .{};
    var dev: metal.Device = undefined;
    const env: ExecEnv = .{
        .dev = &dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = null,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    var sched: Scheduler = .{};
    sched.seq = .from(5);
    var guards: GuardCheck = .{};
    var guard_hits: u64 = 0;
    var guard_skipped: u64 = 0;
    var why: ?[]const u8 = null;
    const ref: Refusal = .{ .why = &why };

    var mgr: Manager = .{};
    defer {
        if (mgr.arena) |*ar| {
            for (ar.live.items) |st| gpa.destroy(st);
            ar.live.deinit(gpa);
            for (ar.spare.items) |st| gpa.destroy(st);
            ar.spare.deinit(gpa);
            mgr.arena = null;
        }
        mgr.active_arena = null;
        mgr.region.split.deinit(gpa);
        mgr.region.split = .{};
    }
    mgr.arena = .{
        .buffer = undefined,
        .base = &backing,
        .layout = .{ .g = 2048, .h = 0, .replicas = ring_replicas, .alignment = 256, .guard = 0 },
        .holders = 1,
    };

    var refused_wide: ?WideRefusal = null;
    try mgr.beginRegion(.wide, null, 0, false, false, &sched, null, &stats, &refused_wide, ref);

    // 1. Store A occupies [0, 256), gets dispatched at (seq=5, lev=7), then frees.
    const a = try mgr.arenaStore(256, false, false, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref);
    try t.expectEqual(@as(usize, 0), a.at);
    pass_mod.noteArenaLevel(a, .from(5), 7);
    const a_orig = a.origin.arena;
    mgr.dropArenaStore(a, a_orig.owner, a_orig.at, a_orig.len, a_orig.host, &sched, env, &guards);

    // 2. Store B reuses [0, 256), inherits floor lev=7, and is dropped WITHOUT ever being dispatched.
    const b = try mgr.arenaStore(256, false, false, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref);
    try t.expectEqual(@as(usize, 0), b.at);
    try t.expectEqual(PassSeq.from(5), b.lev_seq);
    try t.expectEqual(@as(u32, 7), b.lev_read);
    try t.expectEqual(@as(u32, 7), b.lev_write);
    try t.expectEqual(@as(u32, 7), b.lev_whole);
    const b_orig = b.origin.arena;
    mgr.dropArenaStore(b, b_orig.owner, b_orig.at, b_orig.len, b_orig.host, &sched, env, &guards);

    // 3. Store C reuses [0, 256) and MUST still inherit A's floor (seq=5, lev=7), never regressed to 0.
    const c = try mgr.arenaStore(256, false, false, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref);
    try t.expectEqual(@as(usize, 0), c.at);
    try t.expectEqual(PassSeq.from(5), c.lev_seq);
    try t.expectEqual(@as(u32, 7), c.lev_read);
    try t.expectEqual(@as(u32, 7), c.lev_write);
    try t.expectEqual(@as(u32, 7), c.lev_whole);
    const c_orig = c.origin.arena;
    mgr.dropArenaStore(c, c_orig.owner, c_orig.at, c_orig.len, c_orig.host, &sched, env, &guards);

    // 4. Cold bytes dropped undispatched keep mark == 0 even when region.begin carries a non-zero level.
    mgr.region.begin = (5 << 32) | 2;
    const pin = try mgr.arenaStore(256, false, false, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref);
    const cold = try mgr.arenaStore(256, false, false, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref);
    try t.expectEqual(@as(usize, 256), cold.at);
    try t.expectEqual(@as(u64, 0), pass_mod.markOf(cold));
    const cold_orig = cold.origin.arena;
    mgr.dropArenaStore(cold, cold_orig.owner, cold_orig.at, cold_orig.len, cold_orig.host, &sched, env, &guards);
    const pin_orig = pin.origin.arena;
    mgr.dropArenaStore(pin, pin_orig.owner, pin_orig.at, pin_orig.len, pin_orig.host, &sched, env, &guards);
}

test "arena: scratch reuse waits only for the RDMA collective that read those bytes" {
    const t = std.testing;
    const noWait = struct {
        fn f(_: *anyopaque, _: u64) @import("../err_name.zig").Result(void) {
            return .of({});
        }
    }.f;

    var backing: [2048]u8 align(256) = @splat(0);
    var stats: Stats = .{};
    var refused_fill: pass_mod.RefusedFill = .{};
    var profiler: pass_mod.KernelProfiler = .{};
    var retired: std.ArrayList(*Store) = .empty;
    defer retired.deinit(gpa);
    var mapped_counters: storage.MappedCounters = .{};
    var dev: metal.Device = undefined;
    var gpu_done: std.atomic.Value(u32) = .init(0);
    var rdma_done: std.atomic.Value(u32) = .init(0);
    var rdma_tail: std.atomic.Value(u64) = .init(0);
    var wait_ctx: u8 = 0;
    const rdma_cfg: RdmaSync = .{
        .gpu_done_buf = undefined,
        .rdma_done_buf = undefined,
        .gpu_done_ptr = &gpu_done,
        .rdma_done_ptr = &rdma_done,
        .rdma_done_seq = &rdma_tail,
        .fence_wait = undefined,
        .input_coherent = undefined,
        .fence_update = undefined,
        .wait_fn = noWait,
        .ctx = &wait_ctx,
    };
    const env: ExecEnv = .{
        .dev = &dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = rdma_cfg,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    var sched: Scheduler = .{};
    sched.seq = .from(5);
    var guards: GuardCheck = .{};
    var guard_hits: u64 = 0;
    var guard_skipped: u64 = 0;
    var why: ?[]const u8 = null;
    const ref: Refusal = .{ .why = &why };

    var mgr: Manager = .{};
    defer {
        if (mgr.arena) |*ar| {
            for (ar.live.items) |st| gpa.destroy(st);
            ar.live.deinit(gpa);
            for (ar.spare.items) |st| gpa.destroy(st);
            ar.spare.deinit(gpa);
            mgr.arena = null;
        }
        mgr.active_arena = null;
        mgr.region.split.deinit(gpa);
        mgr.region.split = .{};
    }
    mgr.arena = .{
        .buffer = undefined,
        .base = &backing,
        .layout = .{ .g = 2048, .h = 0, .replicas = ring_replicas, .alignment = 256, .guard = 0 },
        .holders = 1,
    };
    var refused_wide: ?WideRefusal = null;
    try mgr.beginRegion(.wide, null, 0, false, false, &sched, rdma_cfg, &stats, &refused_wide, ref);

    const drop = struct {
        fn run(m: *Manager, s: *Scheduler, e: ExecEnv, g: *GuardCheck, st: *Store) void {
            const o = st.origin.arena;
            m.dropArenaStore(st, o.owner, o.at, o.len, o.host, s, e, g);
        }
    }.run;
    const take = struct {
        fn run(m: *Manager, s: *Scheduler, e: ExecEnv, g: *GuardCheck, h: *u64, sk: *u64, rw: *?WideRefusal, r: Refusal) !*Store {
            return m.arenaStore(256, false, false, s, e, g, null, h, sk, rw, r);
        }
    }.run;

    // `src` [0, 256) feeds RDMA collective 1 from pass 5; `other` [256, 512) is unrelated scratch of the same pass.
    const src = try take(&mgr, &sched, env, &guards, &guard_hits, &guard_skipped, &refused_wide, ref);
    const other = try take(&mgr, &sched, env, &guards, &guard_hits, &guard_skipped, &refused_wide, ref);
    pass_mod.noteArenaLevel(src, .from(5), 1);
    pass_mod.noteArenaLevel(other, .from(5), 1);
    src.rdma.update().read_seq = .from(1);
    sched.rdma.rdma_pending_src_seq = .from(5);
    sched.rdma.rdma_pending_src_rdma_seq = .from(1);
    sched.seq = .from(6);

    // 1. Reusing unrelated bytes while collective 1 is in flight arms no GPU wait.
    drop(&mgr, &sched, env, &guards, other);
    const reuse_other = try take(&mgr, &sched, env, &guards, &guard_hits, &guard_skipped, &refused_wide, ref);
    try t.expectEqual(@as(u64, 256), reuse_other.at);
    try t.expectEqual(RdmaSeq.none, sched.rdma.pass_wait_rdma);

    // 2. Reusing the source's bytes before collective 1 is done waits for exactly collective 1.
    drop(&mgr, &sched, env, &guards, src);
    const reuse_src = try take(&mgr, &sched, env, &guards, &guard_hits, &guard_skipped, &refused_wide, ref);
    try t.expectEqual(@as(u64, 0), reuse_src.at);
    try t.expectEqual(RdmaSeq.from(1), sched.rdma.pass_wait_rdma);

    // 3. Once the worker finished collective 1, the same bytes reuse freely.
    sched.rdma.pass_wait_rdma = .none;
    reuse_src.rdma.update().read_seq = .none;
    drop(&mgr, &sched, env, &guards, reuse_src);
    rdma_tail.store(1, .release);
    const after_done = try take(&mgr, &sched, env, &guards, &guard_hits, &guard_skipped, &refused_wide, ref);
    try t.expectEqual(@as(u64, 0), after_done.at);
    try t.expectEqual(RdmaSeq.none, sched.rdma.pass_wait_rdma);
    drop(&mgr, &sched, env, &guards, after_done);
    drop(&mgr, &sched, env, &guards, reuse_other);
}

test "arena: RdmaFreed overflow folds the oldest reader into the floor" {
    const t = std.testing;
    var f: RdmaFreed = .{};
    for (0..RdmaFreed.cap) |i| f.note(i * 256, i * 256 + 256, .from(i + 10));
    f.note(9000, 9256, .from(99));
    try t.expectEqual(RdmaSeq.from(10), f.floor);
    try t.expectEqual(RdmaSeq.from(99), f.pendingOver(9000, 9256, .none));
    try t.expectEqual(RdmaSeq.from(10), f.pendingOver(100_000, 100_256, .none));
    try t.expectEqual(RdmaSeq.none, f.pendingOver(100_000, 100_256, .from(10)));
    try t.expectEqual(RdmaSeq.from(99), f.highest());
}

test "arena: GuardCheck.handOut waits on ar.rdma_freed after flushWait clears rdma_pending_src_rdma_seq" {
    const t = std.testing;
    const WaitTracker = struct {
        waited_seq: u64 = 0,
        calls: usize = 0,
        fn wait(ctx: *anyopaque, seq: u64) @import("../err_name.zig").Result(void) {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            self.waited_seq = @max(self.waited_seq, seq);
            return .of({});
        }
    };

    var backing: [2048]u8 align(256) = @splat(0x11);
    var stats: Stats = .{};
    var refused_fill: pass_mod.RefusedFill = .{};
    var profiler: pass_mod.KernelProfiler = .{};
    var retired: std.ArrayList(*Store) = .empty;
    defer retired.deinit(gpa);
    var mapped_counters: storage.MappedCounters = .{};
    var dev: metal.Device = undefined;
    var gpu_done: std.atomic.Value(u32) = .init(0);
    var rdma_done: std.atomic.Value(u32) = .init(0);
    var rdma_tail: std.atomic.Value(u64) = .init(0);
    var tracker: WaitTracker = .{};
    const rdma_cfg: RdmaSync = .{
        .gpu_done_buf = undefined,
        .rdma_done_buf = undefined,
        .gpu_done_ptr = &gpu_done,
        .rdma_done_ptr = &rdma_done,
        .rdma_done_seq = &rdma_tail,
        .fence_wait = undefined,
        .input_coherent = undefined,
        .fence_update = undefined,
        .wait_fn = WaitTracker.wait,
        .ctx = &tracker,
    };
    const env: ExecEnv = .{
        .dev = &dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = rdma_cfg,
        .use_input_coherent = false,
        .rdma_cb_stride = 2,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    var sched: Scheduler = .{};
    sched.seq = .from(5);
    sched.done = .from(5);
    var guards: GuardCheck = .{};
    defer guards.guards.deinit(gpa);
    var guard_hits: u64 = 0;
    var guard_skipped: u64 = 0;
    var why: ?[]const u8 = null;
    const ref: Refusal = .{ .why = &why };

    var mgr: Manager = .{};
    defer {
        if (mgr.arena) |*ar| {
            for (ar.live.items) |st| gpa.destroy(st);
            ar.live.deinit(gpa);
            for (ar.spare.items) |st| gpa.destroy(st);
            ar.spare.deinit(gpa);
            mgr.arena = null;
        }
        mgr.active_arena = null;
        mgr.region.split.deinit(gpa);
        mgr.region.split = .{};
    }
    mgr.arena = .{
        .buffer = undefined,
        .base = &backing,
        .layout = .{ .g = 2048, .h = 0, .replicas = ring_replicas, .alignment = 256, .guard = 0 },
        .holders = 1,
    };
    var refused_wide: ?WideRefusal = null;
    try mgr.beginRegion(.wide, null, 0, false, false, &sched, rdma_cfg, &stats, &refused_wide, ref);

    // 1. Allocate `src` [0, 256) in pass 5, mark it as RDMA source seq 1, then simulate `flushWait`
    //    having cleared `rdma_pending_src_rdma_seq` on an open pass while the RDMA worker still reads `src`.
    const src = try mgr.arenaStore(256, false, false, &sched, env, &guards, null, &guard_hits, &guard_skipped, &refused_wide, ref);
    pass_mod.noteArenaLevel(src, .from(5), 1);
    src.rdma.update().read_seq = .from(1);
    sched.rdma.gpu_waited_rdma = .from(1);
    sched.rdma.rdma_pending_src_rdma_seq = .none;
    sched.seq = .from(6);

    // 2. Drop `src` while `rdma_tail == 0`: `ar.rdma_freed` holds [0, 256) @ seq 1.
    const o = src.origin.arena;
    mgr.dropArenaStore(src, o.owner, o.at, o.len, o.host, &sched, env, &guards);
    try t.expectEqual(RdmaSeq.from(1), mgr.arena.?.rdma_freed.get().highest());

    // 3. Reusing [0, 256) with `guard_byte = 0xCC` must drain RDMA seq 1 BEFORE CPU-poisoning backing memory.
    const reused = try mgr.arenaStore(256, false, false, &sched, env, &guards, 0xCC, &guard_hits, &guard_skipped, &refused_wide, ref);
    defer {
        const ro = reused.origin.arena;
        mgr.dropArenaStore(reused, ro.owner, ro.at, ro.len, ro.host, &sched, env, &guards);
    }
    try t.expectEqual(@as(u64, 0), reused.at);
    try t.expectEqual(@as(usize, 1), tracker.calls);
    try t.expectEqual(@as(u64, 1), tracker.waited_seq);
    try t.expectEqual(@as(u8, 0xCC), backing[0]);
}

test "issue #790: Manager.retryUnpinned re-pins wide and narrow arenas after transient mlock failure" {
    const t = std.testing;
    const saved = wired_pin.getMode();
    defer wired_pin.setMode(saved);
    const Hook = struct {
        var fail: bool = true;
        var unlocks: usize = 0;
        fn lock(_: [*]const u8, _: usize) i32 {
            return if (fail) @intCast(@backingInt(std.c.E.AGAIN)) else 0;
        }
        fn unlock(_: [*]const u8, _: usize) void {
            unlocks += 1;
        }
    };
    Hook.fail = true;
    Hook.unlocks = 0;
    wired_pin.setHooksForTest(Hook.lock, Hook.unlock);
    defer wired_pin.setHooksForTest(null, null);
    wired_pin.setMode(.auto);

    const pin0 = wired_pin.pinnedBytes();
    const unp0 = wired_pin.unpinnedBytes();

    var wide_buf: [4096]u8 align(256) = @splat(0);
    var narrow_buf: [2048]u8 align(256) = @splat(0);
    var mgr: Manager = .{};
    defer mgr.failed_narrow.deinit(gpa);

    const wide_st = wired_pin.pin(&wide_buf, wide_buf.len);
    const narrow_st = wired_pin.pin(&narrow_buf, narrow_buf.len);
    try t.expectEqual(wired_pin.PinState.failed, wide_st);
    try t.expectEqual(wired_pin.PinState.failed, narrow_st);

    mgr.arena = .{
        .buffer = undefined,
        .base = &wide_buf,
        .pin_state = wide_st,
        .pin_len = wide_buf.len,
        .layout = .{ .g = 4096, .h = 0, .replicas = ring_replicas, .alignment = 256, .guard = 0 },
        .holders = 1,
    };
    var na: NarrowArena = .{
        .buffer = undefined,
        .base = &narrow_buf,
        .pin_state = narrow_st,
        .pin_len = narrow_buf.len,
        .layout = .{ .g = 2048, .h = 0, .replicas = ring_replicas, .alignment = 256, .guard = 0 },
        .holders = 1,
    };
    try mgr.failed_narrow.append(gpa, &na);
    defer {
        wired_pin.unpin(na.base, na.pin_len, &na.pin_state);
        if (mgr.arena) |*ar| {
            wired_pin.unpin(ar.base, ar.pin_len, &ar.pin_state);
            mgr.arena = null;
        }
    }

    try t.expectEqual(unp0 + wide_buf.len + narrow_buf.len, wired_pin.unpinnedBytes());
    Hook.fail = false;
    mgr.retryUnpinned();

    try t.expectEqual(wired_pin.PinState.pinned, mgr.arena.?.pin_state);
    try t.expectEqual(wired_pin.PinState.pinned, na.pin_state);
    try t.expectEqual(@as(usize, 0), mgr.failed_narrow.items.len);
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());
    try t.expectEqual(pin0 + wide_buf.len + narrow_buf.len, wired_pin.pinnedBytes());
}

test "issue #790: narrowArenaCreate/Destroy unlinks failed narrow arena and pins real Metal buffers cleanly" {
    const t = std.testing;
    const dev = metal.device() catch return error.SkipZigTest;

    const saved = wired_pin.getMode();
    defer wired_pin.setMode(saved);
    const Hook = struct {
        var fail: bool = true;
        var locks: usize = 0;
        var unlocks: usize = 0;
        fn lock(_: [*]const u8, _: usize) i32 {
            locks += 1;
            return if (fail) @intCast(@backingInt(std.c.E.AGAIN)) else 0;
        }
        fn unlock(_: [*]const u8, _: usize) void {
            unlocks += 1;
        }
    };
    Hook.fail = true;
    Hook.locks = 0;
    Hook.unlocks = 0;
    wired_pin.setHooksForTest(Hook.lock, Hook.unlock);
    defer wired_pin.setHooksForTest(null, null);
    wired_pin.setMode(.auto);

    var stats: Stats = .{};
    var refused_fill: pass_mod.RefusedFill = .{};
    var profiler: pass_mod.KernelProfiler = .{};
    var retired: std.ArrayList(*Store) = .empty;
    defer retired.deinit(gpa);
    var mapped_counters: storage.MappedCounters = .{};
    const env: ExecEnv = .{
        .dev = dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = null,
        .use_input_coherent = false,
        .rdma_cb_stride = 2,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    var sched: Scheduler = .{};
    var guards: GuardCheck = .{};
    defer guards.guards.deinit(gpa);
    var why: ?[]const u8 = null;
    const ref: Refusal = .{ .why = &why };
    var mgr: Manager = .{};
    defer mgr.failed_narrow.deinit(gpa);

    const layout: plan_region.Layout = .{ .g = 16384, .h = 0, .replicas = ring_replicas, .alignment = 256, .guard = 0 };
    const pin0 = wired_pin.pinnedBytes();
    const unp0 = wired_pin.unpinnedBytes();

    // 1. Failed narrow arena is tracked in failed_narrow, then destroyed BEFORE retryUnpinned() (no UAF!).
    const na_failed = try mgr.narrowArenaCreate(layout, false, dev, ref);
    try t.expectEqual(wired_pin.PinState.failed, na_failed.pin_state);
    try t.expectEqual(@as(usize, 1), mgr.failed_narrow.items.len);
    try t.expectEqual(unp0 + na_failed.pin_len, wired_pin.unpinnedBytes());
    try mgr.narrowArenaDestroy(na_failed, &sched, env, &guards, ref);
    try t.expectEqual(@as(usize, 0), mgr.failed_narrow.items.len);
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());
    try t.expectEqual(@as(usize, 0), Hook.unlocks);

    // retryUnpinned() after destroying the failed narrow arena is a clean no-op.
    Hook.fail = false;
    mgr.retryUnpinned();
    try t.expectEqual(pin0, wired_pin.pinnedBytes());
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());

    // 2. Real Metal buffer mlock/munlock round-trip with live hooks cleared.
    wired_pin.setHooksForTest(null, null);
    const na_live = try mgr.narrowArenaCreate(layout, false, dev, ref);
    const expected_pin_len = na_live.pin_len;
    if (wired_pin.supported()) {
        try t.expectEqual(wired_pin.PinState.pinned, na_live.pin_state);
        try t.expectEqual(pin0 + expected_pin_len, wired_pin.pinnedBytes());
    }
    try mgr.narrowArenaDestroy(na_live, &sched, env, &guards, ref);
    try t.expectEqual(pin0, wired_pin.pinnedBytes());
    try t.expectEqual(unp0, wired_pin.unpinnedBytes());
}

test "ZIG-A04-S1: arenaDrop and narrowArenaDestroy keep GPU-live mappings intact when syncState fails" {
    const t = std.testing;
    const FailSync = struct {
        calls: usize = 0,
        fn waitFn(ctx: *anyopaque, _: u64) @import("../err_name.zig").Result(void) {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            return .fail(error.MetalCommand);
        }
    };
    var fail_sync: FailSync = .{};
    var gpu_word = std.atomic.Value(u32).init(0);
    var rdma_word = std.atomic.Value(u32).init(0);
    const rdma_cfg: pass_mod.RdmaSync = .{
        .gpu_done_buf = .{ .raw = null },
        .rdma_done_buf = .{ .raw = null },
        .gpu_done_ptr = &gpu_word,
        .rdma_done_ptr = &rdma_word,
        .fence_wait = .{ .raw = null, .max_threads = 1 },
        .input_coherent = .{ .raw = null, .max_threads = 1 },
        .fence_update = .{ .raw = null, .max_threads = 1 },
        .wait_fn = FailSync.waitFn,
        .ctx = &fail_sync,
    };

    var dev: metal.Device = .{ .raw = null, .queue = null };
    var stats: Stats = .{};
    var refused_fill: pass_mod.RefusedFill = .{};
    var profiler: pass_mod.KernelProfiler = .{};
    var retired: std.ArrayList(*Store) = .empty;
    defer retired.deinit(gpa);
    var mapped_counters: storage.MappedCounters = .{};
    const env: ExecEnv = .{
        .dev = &dev,
        .stats = &stats,
        .narrow_mode = false,
        .pass_bounds = .{},
        .phase = 0,
        .rdma_cfg = rdma_cfg,
        .use_input_coherent = false,
        .rdma_cb_stride = 0,
        .refused_fill = &refused_fill,
        .counters = null,
        .profiler = &profiler,
        .retired = &retired,
        .mapped_counters = &mapped_counters,
    };
    var sched: Scheduler = .{};
    sched.rdma.rdma_seq_submitted = RdmaSeq.from(1);
    var guards: GuardCheck = .{};
    defer guards.guards.deinit(gpa);
    var why: ?[]const u8 = null;
    const ref: Refusal = .{ .why = &why };
    var mgr: Manager = .{};
    defer mgr.failed_narrow.deinit(gpa);

    const page: usize = @max(std.heap.pageSize(), std.heap.page_size_max);
    const wide_map = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(wide_map);
    wide_map[0] = 0x5A;
    const wide_aligned: []align(std.heap.page_size_max) u8 = @alignCast(wide_map);
    mgr.arena = .{
        .buffer = .{ .raw = null },
        .base = wide_aligned.ptr,
        .pin_state = .failed,
        .pin_len = page,
        .mapped = wide_aligned,
        .layout = .{ .g = page, .h = 0, .replicas = ring_replicas, .alignment = 256, .guard = 0, .keep = 0 },
        .holders = 1,
    };
    mgr.wide_arena_bytes = page;
    defer {
        if (mgr.arena) |*ar| {
            ar.spare.deinit(gpa);
            ar.live.deinit(gpa);
            mgr.arena = null;
        }
    }

    // Wide arenaRelease must propagate syncState failure without unmapping or clearing mgr.arena.
    if (mgr.arenaRelease(false, &sched, env, &guards, ref)) |_|
        return error.TestExpectedError
    else |e|
        try t.expectEqual(error.MetalCommand, e);
    try t.expectEqual(@as(usize, 1), fail_sync.calls);
    try t.expect(mgr.arena != null);
    try t.expectEqual(wired_pin.PinState.failed, mgr.arena.?.pin_state);
    try t.expectEqual(page, mgr.wide_arena_bytes);
    try t.expectEqual(@as(u8, 0x5A), wide_map[0]);

    // Narrow arenaDestroy must propagate syncState failure without unmapping or removing from failed_narrow.
    const narrow_map = try std.posix.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(narrow_map);
    narrow_map[0] = 0xA5;
    const narrow_aligned: []align(std.heap.page_size_max) u8 = @alignCast(narrow_map);
    const na = try gpa.create(NarrowArena);
    defer {
        na.spare.deinit(gpa);
        na.live.deinit(gpa);
        gpa.destroy(na);
    }
    na.* = .{
        .buffer = .{ .raw = null },
        .base = narrow_aligned.ptr,
        .pin_state = .failed,
        .pin_len = page,
        .mapped = narrow_aligned,
        .layout = .{ .g = page, .h = 0, .replicas = ring_replicas, .alignment = 256, .guard = 0 },
        .holders = 1,
    };
    try mgr.failed_narrow.append(gpa, na);
    mgr.narrow_arena_bytes = page;
    if (mgr.narrowArenaDestroy(na, &sched, env, &guards, ref)) |_|
        return error.TestExpectedError
    else |e|
        try t.expectEqual(error.MetalCommand, e);
    try t.expectEqual(@as(usize, 2), fail_sync.calls);
    try t.expectEqual(@as(usize, 1), mgr.failed_narrow.items.len);
    try t.expectEqual(wired_pin.PinState.failed, na.pin_state);
    try t.expectEqual(page, mgr.narrow_arena_bytes);
    try t.expectEqual(@as(u8, 0xA5), narrow_map[0]);
}
