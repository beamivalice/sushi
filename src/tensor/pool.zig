//! Cooler size-class Metal buffer pool allocator: free lists, budget/eviction/trim,
//! pool gate, cross-thread byte/peak counters, peak stack tracing, and test fault/poison hooks.
//!
//! Strictly acyclic leaf under `src/tensor/`: imports only `pool_class.zig`, `storage.zig`, and
//! `pass.zig` inside `src/tensor/` and never imports `core.zig`, `route.zig`, `arena.zig`,
//! `ops.zig`, `kernel.zig`, `matmul.zig`, `stock.zig`, or architecture folders.

const std = @import("std");
const build_options = @import("build_options");
const metal = @import("../metal.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");
const mlx = @import("../tensor.zig");
const timeline = @import("../timeline_trace.zig");
const pool_class = @import("pool_class.zig");
const storage = @import("storage.zig");
const pass_mod = @import("pass.zig");

const classes = pool_class.classes;
const classOf = pool_class.classOf;
const classBytes = pool_class.classBytes;
const Error = storage.Error;
const PassSeq = storage.PassSeq;
const RdmaSeq = storage.RdmaSeq;
const Stats = storage.Stats;
const Store = storage.Store;
const gpa = storage.gpa;
const ExecEnv = pass_mod.ExecEnv;
const RdmaState = pass_mod.RdmaState;
const RdmaSync = pass_mod.RdmaSync;
const Scheduler = pass_mod.Scheduler;

/// Which high-water of the pool's bytes in use: the one the process's peak reading resets, or a forward phase's.
pub const Peak = enum { process, phase };

/// Past a load's seal its narrow phases run on the arena it planned (docs/bill_redesign.md, part 9): an ask of the
/// pool outside a wide phase is one the plan missed. `.refuse` fails it by name; `.census` counts it and serves it, a
/// diagnostic that lists what a plan still leaves on the pool.
pub const PoolGate = enum { open, census, refuse };

/// The cap as `uncapped` found it, and the pool buffers in use then.
pub const Uncapped = struct { limit: ?u64 = null, in_use: u64 = 0 };

/// What the pool refused last for its budget: the buffer wanted, what Metal held for the pool, what the tensors in use
/// asked for, and the limit on the first of those. For the refusal's message.
pub const RefusedBudget = struct {
    wanted: u64 = 0,
    held: u64 = 0,
    asked: u64 = 0,
    limit: u64 = 0,
};

/// A pool ask in use: its bytes and its caller's return addresses, innermost first, past the pool's own frames.
pub const PeakAsk = struct { len: usize, at: [8]usize };

/// TEST-ONLY fault injector state for pool allocations (`PoolOverBudget` sweeps).
pub const FaultInjector = struct {
    remaining: u64 = 0, // 0 = disarmed
    every: bool = false,
    asked: u64 = 0,

    pub fn arm(self: *FaultInjector, sites: *mlx.FaultSites, k: u64) void {
        self.remaining = k;
        self.every = false;
        sites.target = null;
        sites.armed();
    }

    pub fn armEvery(self: *FaultInjector, sites: *mlx.FaultSites) void {
        self.remaining = 0;
        self.every = true;
        sites.target = null;
        sites.armed();
    }

    pub fn disarm(self: *FaultInjector, sites: *mlx.FaultSites) void {
        self.remaining = 0;
        self.every = false;
        sites.disarmed();
    }

    pub fn armAt(self: *FaultInjector, sites: *mlx.FaultSites, p: mlx.FaultSites.SitePoint) void {
        self.remaining = 0;
        self.every = false;
        sites.armAt(p);
    }

    pub fn armed(self: *const FaultInjector, sites: *const mlx.FaultSites) bool {
        return self.remaining != 0 or self.every or sites.target != null;
    }

    pub fn count(self: *const FaultInjector) u64 {
        return self.asked;
    }

    pub fn hit(self: *FaultInjector, sites: *mlx.FaultSites) bool {
        self.asked += 1;
        switch (sites.take()) {
            .noted, .pass => return false,
            .fail => return true,
            .count => {},
        }
        if (self.every) return true;
        if (self.remaining == 0) return false;
        self.remaining -= 1;
        return self.remaining == 0;
    }
};

/// Cross-thread atomic mirrors of pool total/free/peak bytes plus optional stack-traced peak breakdown.
pub const PeakTracker = struct {
    /// `Stats.pool_bytes` and `pool_free` for a thread that is not the inference thread (`stats` is a plain read of
    /// state it writes): stored where they change, a relaxed store each, so a launch takes no lock for them.
    pool_total: std.atomic.Value(u64) = .init(0),
    pool_unused: std.atomic.Value(u64) = .init(0),
    pool_requested: std.atomic.Value(u64) = .init(0),
    pool_misses: std.atomic.Value(u64) = .init(0),
    pool_allocs: std.atomic.Value(u64) = .init(0),
    pool_trims: std.atomic.Value(u64) = .init(0),
    pool_peaks: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) },
    held_peaks: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) },
    peak_trace_env: ?bool = null,
    peak_live: std.AutoHashMapUnmanaged(usize, PeakAsk) = .empty,
    peak_set: std.ArrayList(PeakAsk) = .empty,
    peak_set_in_use: u64 = 0,

    pub fn poolTotal(self: *const PeakTracker) u64 {
        return self.pool_total.load(.monotonic);
    }

    pub fn poolFree(self: *const PeakTracker) u64 {
        return self.pool_unused.load(.monotonic);
    }

    pub fn poolRequested(self: *const PeakTracker) u64 {
        return self.pool_requested.load(.monotonic);
    }

    pub fn poolMisses(self: *const PeakTracker) u64 {
        return self.pool_misses.load(.monotonic);
    }

    pub fn poolAllocs(self: *const PeakTracker) u64 {
        return self.pool_allocs.load(.monotonic);
    }

    pub fn poolTrims(self: *const PeakTracker) u64 {
        return self.pool_trims.load(.monotonic);
    }

    pub fn poolPeak(self: *const PeakTracker, which: Peak) u64 {
        return self.pool_peaks[@backingInt(which)].load(.monotonic);
    }

    /// The high-water of what the pool holds, its free buffers included: what Metal counts against the device.
    pub fn poolHeldPeak(self: *const PeakTracker, which: Peak) u64 {
        return self.held_peaks[@backingInt(which)].load(.monotonic);
    }

    /// Both high-waters start again from now: in use, and held.
    pub fn resetPoolPeak(self: *PeakTracker, which: Peak) void {
        self.pool_peaks[@backingInt(which)].store(self.poolTotal() - self.poolFree(), .monotonic);
        if (which == .process) {
            self.peak_set.clearRetainingCapacity();
            self.peak_set_in_use = self.poolTotal() - self.poolFree();
        }
        self.held_peaks[@backingInt(which)].store(self.poolTotal(), .monotonic);
    }

    pub fn publishPool(self: *PeakTracker, stats: *const Stats) void {
        self.pool_total.store(stats.pool_bytes, .monotonic);
        self.pool_unused.store(stats.pool_free, .monotonic);
        self.pool_requested.store(stats.pool_asked, .monotonic);
        self.pool_misses.store(stats.pool_misses, .monotonic);
        self.pool_allocs.store(stats.pool_allocs, .monotonic);
        self.pool_trims.store(stats.pool_trims, .monotonic);
        const in_use = stats.pool_bytes - stats.pool_free;
        for (&self.pool_peaks) |*peak| if (in_use > peak.load(.monotonic)) peak.store(in_use, .monotonic);
        for (&self.held_peaks) |*peak| if (stats.pool_bytes > peak.load(.monotonic)) peak.store(stats.pool_bytes, .monotonic);
    }

    pub fn peakTraceOn(self: *PeakTracker, hook: ?bool) bool {
        return hook orelse io_util.diagEnvOnCached(&self.peak_trace_env, "SUSHI_ENGINE_POOL_PEAK_TRACE");
    }

    /// The asks in use when the pool was fullest since the process peak's last reset.
    pub fn peakTrace(self: *const PeakTracker) []const PeakAsk {
        return self.peak_set.items;
    }

    pub fn removeLive(self: *PeakTracker, hook: ?bool, store: *const Store) void {
        if (self.peakTraceOn(hook)) _ = self.peak_live.remove(@intFromPtr(store));
    }

    pub noinline fn tracePoolAsk(self: *PeakTracker, store: *const Store, in_use: u64) void {
        var ask: PeakAsk = .{ .len = store.len, .at = @splat(0) };
        var addrs: [ask.at.len + 2]usize = undefined;
        const all = std.debug.captureCurrentStackTrace(.{}, &addrs).return_addresses;
        // This frame and `poolStore`'s.
        if (all.len > 2) for (all[2..], 0..) |r, i| {
            ask.at[i] = r;
        };
        self.peak_live.put(gpa, @intFromPtr(store), ask) catch return;
        if (in_use <= self.peak_set_in_use) return;
        self.peak_set_in_use = in_use;
        self.peak_set.clearRetainingCapacity();
        var it = self.peak_live.valueIterator();
        while (it.next()) |v| self.peak_set.append(gpa, v.*) catch return;
    }

    /// Debug lines for the trace: the asks in use at the pool's fullest, by call site, largest first; nothing while the
    /// switch is off.
    pub fn logPoolPeakTrace(self: *PeakTracker, hook: ?bool) void {
        if (!self.peakTraceOn(hook)) return;
        var sites: std.AutoArrayHashMapUnmanaged([8]usize, struct { bytes: u64, n: u64 }) = .empty;
        defer sites.deinit(gpa);
        var total: u64 = 0;
        for (self.peak_set.items) |ask| {
            const g = sites.getOrPut(gpa, ask.at) catch return;
            if (!g.found_existing) g.value_ptr.* = .{ .bytes = 0, .n = 0 };
            g.value_ptr.bytes += ask.len;
            g.value_ptr.n += 1;
            total += ask.len;
        }
        const Order = struct {
            v: []const @TypeOf(sites.values()[0]),
            pub fn lessThan(o: @This(), a: usize, b: usize) bool {
                return o.v[a].bytes > o.v[b].bytes;
            }
        };
        sites.sort(Order{ .v = sites.values() });
        log.debug("[engine-peak] {d} MB asked by {d} tensors at the pool's fullest ({d} MB in use), {d} call sites\n", .{ total >> 20, self.peak_set.items.len, self.peak_set_in_use >> 20, sites.count() });
        for (sites.keys(), sites.values()) |at, v| {
            log.debug("[engine-peak] {d} KB in {d} tensors from:\n", .{ v.bytes >> 10, v.n });
            var addrs = at;
            const n = std.mem.indexOfScalar(usize, &addrs, 0) orelse addrs.len;
            std.debug.dumpStackTrace(&.{ .return_addresses = addrs[0..n], .skipped = .unknown });
        }
    }
};

pub const Pool = struct {
    free: [classes]std.ArrayList(*Store) = @splat(.empty),
    /// The most `pool_bytes` may be (`budget`); null before the first budget.
    pool_limit: ?u64 = null,
    /// Whether an ask outside a wide phase may reach the pool (`closePool`), and how many wide phases are open.
    pool_gate: PoolGate = .open,
    wide: u32 = 0,

    pub fn gateAsk(self: *const Pool, len: usize, stats: *Stats) Error!void {
        if (self.pool_gate == .open or self.wide > 0) return;
        stats.closed_asks += 1;
        stats.closed_ask_bytes += len;
        if (self.pool_gate == .refuse) return error.PoolClosed;
    }

    /// Writes `b` over every free buffer, every pass having run. The bytes written.
    pub fn poisonFree(self: *Pool, b: u8, sched: *Scheduler, env: ExecEnv) usize {
        sched.syncState(env) catch return 0;
        var n: usize = 0;
        for (&self.free, 0..) |*list, class| for (list.items) |store| {
            @memset(store.ptr[0..classBytes(class)], b);
            n += classBytes(class);
        };
        return n;
    }

    pub fn poisonHandOut(
        byte: ?u8,
        skipped: *u64,
        sched: *Scheduler,
        env: ExecEnv,
        store: *Store,
        bytes: usize,
    ) Error!void {
        const b = byte orelse return;
        if (store.seq.gt(sched.done) and store.seq.lt(sched.seq)) try sched.waitFor(store.seq, env);
        const rseq = store.rdma.get().last();
        if (rseq.isSome()) if (env.rdma_cfg) |rs| {
            try sched.commitOpenRdmaPass(env);
            try rs.wait(rseq);
        };
        if (store.seq.le(sched.done)) @memset(store.ptr[0..bytes], b) else skipped.* += 1;
    }

    pub const guard_redzone_bytes: usize = 64;
    pub const guard_waf_window_bytes: usize = 4096;
    pub const guard_waf_poison_word: u32 = 0x7FC0DEAD;

    /// Deterministic trailing redzone byte pattern keyed by `(ptr ^ gen)` and byte index.
    pub fn redzoneByte(ptr_addr: u64, gen: u32, idx: usize) u8 {
        var x: u64 = (ptr_addr ^ (@as(u64, gen) *% 0x9E3779B97F4A7C15)) +% (@as(u64, idx) *% 0xBF58476D1CE4E5B9);
        x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
        x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
        return @truncate(x ^ (x >> 31));
    }

    /// Stamps the 64-byte trailing redzone canary at `store.ptr[store.len .. store.len + 64)` (`SUSHI_MEM_GUARD=2`).
    pub fn stampRedzone(store: *Store, class_bytes: usize) void {
        if (store.len > class_bytes or class_bytes - store.len < guard_redzone_bytes) {
            store.guard_redzone = false;
            return;
        }
        const base = @intFromPtr(store.ptr);
        const dst = store.ptr[store.len..][0..guard_redzone_bytes];
        for (dst, 0..) |*b, i| {
            b.* = redzoneByte(base, store.gen, i);
        }
        store.guard_redzone = true;
    }

    /// Verifies the trailing 64-byte redzone canary once GPU execution is complete (`store.seq <= sched_done`).
    /// Returns `true` when intact (or not armed/not yet complete), `false` on corruption (`redzone_corrupt`).
    pub fn verifyRedzone(store: *Store, class_bytes: usize, sched_done: PassSeq, pc: usize) bool {
        if (!store.guard_redzone) return true;
        if (store.seq.gt(sched_done)) return true;
        store.guard_redzone = false;
        if (store.len > class_bytes or class_bytes - store.len < guard_redzone_bytes) return true;
        const base = @intFromPtr(store.ptr);
        const slice = store.ptr[store.len..][0..guard_redzone_bytes];
        for (slice, 0..) |act, i| {
            const exp = redzoneByte(base, store.gen, i);
            if (act != exp) {
                timeline.recordGuardFaultDetail(.{
                    .reason = "redzone_corrupt",
                    .tag = "pool",
                    .id = @intFromPtr(store),
                    .gen = store.gen,
                    .ptr = base,
                    .bytes = store.len,
                    .pc = pc,
                    .sched_done_seq = sched_done.raw(),
                    .last_use_seq = store.seq.raw(),
                    .offset = store.len + i,
                    .expected = exp,
                    .actual = act,
                });
                return false;
            }
        }
        return true;
    }

    fn writePoisonWords(dst: [*]u8, start: usize, end: usize) void {
        var off = start;
        while (off + 4 <= end) : (off += 4) {
            std.mem.writeInt(u32, dst[off..][0..4], guard_waf_poison_word, .little);
        }
    }

    /// Scribbles deterministic NaN-tagged poison (`0x7FC0DEAD`) into up to the first 4 KiB + last 4 KiB
    /// of a retired GPU-complete pool buffer (`SUSHI_MEM_GUARD=2`).
    pub fn poisonWaf(store: *Store, class_bytes: usize, sched_done: PassSeq) void {
        if (store.seq.gt(sched_done) or class_bytes < 4) return;
        const head_end = @min(class_bytes, guard_waf_window_bytes) & ~@as(usize, 3);
        writePoisonWords(store.ptr, 0, head_end);
        if (class_bytes > guard_waf_window_bytes) {
            const tail_start = @max(head_end, (class_bytes - guard_waf_window_bytes) & ~@as(usize, 3));
            const tail_end = class_bytes & ~@as(usize, 3);
            writePoisonWords(store.ptr, tail_start, tail_end);
        }
        store.guard_poisoned = true;
    }

    /// Verifies WAF poison words in head + tail 4 KiB windows are untouched right before reuse/eviction.
    /// Returns `true` when intact (or not poisoned), `false` on GPU write-after-free (`waf_gpu`).
    pub fn verifyWafPoison(store: *Store, class_bytes: usize, sched_done: PassSeq, pc: usize) bool {
        if (!store.guard_poisoned) return true;
        if (store.seq.gt(sched_done)) return true;
        store.guard_poisoned = false;
        if (class_bytes < 4) return true;
        const head_end = @min(class_bytes, guard_waf_window_bytes) & ~@as(usize, 3);
        var off: usize = 0;
        while (off + 4 <= head_end) : (off += 4) {
            const act = std.mem.readInt(u32, store.ptr[off..][0..4], .little);
            if (act != guard_waf_poison_word) {
                timeline.recordGuardFaultDetail(.{
                    .reason = "waf_gpu",
                    .tag = "pool",
                    .id = @intFromPtr(store),
                    .gen = store.gen,
                    .ptr = @intFromPtr(store.ptr),
                    .bytes = class_bytes,
                    .pc = pc,
                    .sched_done_seq = sched_done.raw(),
                    .last_use_seq = store.seq.raw(),
                    .offset = off,
                    .expected = guard_waf_poison_word,
                    .actual = act,
                });
                return false;
            }
        }
        if (class_bytes > guard_waf_window_bytes) {
            const tail_start = @max(head_end, (class_bytes - guard_waf_window_bytes) & ~@as(usize, 3));
            const tail_end = class_bytes & ~@as(usize, 3);
            off = tail_start;
            while (off + 4 <= tail_end) : (off += 4) {
                const act = std.mem.readInt(u32, store.ptr[off..][0..4], .little);
                if (act != guard_waf_poison_word) {
                    timeline.recordGuardFaultDetail(.{
                        .reason = "waf_gpu",
                        .tag = "pool",
                        .id = @intFromPtr(store),
                        .gen = store.gen,
                        .ptr = @intFromPtr(store.ptr),
                        .bytes = class_bytes,
                        .pc = pc,
                        .sched_done_seq = sched_done.raw(),
                        .last_use_seq = store.seq.raw(),
                        .offset = off,
                        .expected = guard_waf_poison_word,
                        .actual = act,
                    });
                    return false;
                }
            }
        }
        return true;
    }

    /// Opt-in `SUSHI_MEM_GUARD>=1` GPU async UAF check on pool buffer reuse.
    /// Returns `true` when safe, `false` when a premature reuse (`for_host` while GPU still uses `store`,
    /// or re-binding inside the same open pass) was detected and logged as a `guard_fault`.
    pub fn checkPoolReuseGuard(store: *const Store, for_host: bool, sched: *const Scheduler, pc: usize) bool {
        if (timeline.memGuardEnabled()) {
            @branchHint(.unlikely);
            if ((for_host and store.seq.gt(sched.done)) or (store.seq == sched.seq and sched.pass != null)) {
                timeline.recordGuardFault(
                    "gpu_async_uaf",
                    "pool",
                    @intFromPtr(store),
                    store.gen,
                    @intFromPtr(store.ptr),
                    store.len,
                    pc,
                    sched.done.raw(),
                    store.seq.raw(),
                );
                return false;
            }
        }
        return true;
    }

    /// A store of at least `len` bytes from the pool, never one the open pass binds. `for_host` asks for one no
    /// submitted pass still binds either, since the host is about to write it. A new buffer stays inside the budget:
    /// free buffers go to make room, and with none left the op is refused.
    pub fn poolStore(
        self: *Pool,
        len: usize,
        for_host: bool,
        sched: *Scheduler,
        env: ExecEnv,
        peaks: *PeakTracker,
        peak_trace_hook: ?bool,
        refused_budget: *RefusedBudget,
        pool_refusals: *u64,
        fault_inj: *FaultInjector,
        fault_sites: *mlx.FaultSites,
        poison_byte: ?u8,
        poison_skipped: *u64,
    ) Error!*Store {
        if (comptime build_options.test_seams) if (fault_inj.hit(fault_sites)) {
            pool_refusals.* += 1;
            return error.PoolOverBudget;
        };
        const guard_deep = timeline.memGuardDeepEnabled();
        const alloc_len: usize = if (guard_deep) blk: {
            @branchHint(.unlikely);
            break :blk std.math.add(usize, len, guard_redzone_bytes) catch return error.TensorShape;
        } else len;
        const class = classOf(alloc_len);
        if (class >= classes) return error.TensorShape;
        const bytes = classBytes(class);
        const list = &self.free[class];
        const found: ?usize = find: {
            var at = list.items.len;
            while (at > 0) {
                at -= 1;
                const store = list.items[at];
                const rseq = store.rdma.get().last();
                if ((for_host or guard_deep or sched.timeout_done_cap != null) and store.seq.gt(sched.done)) continue;
                if ((for_host or guard_deep) and rseq.isSome() and rseq.gt(RdmaState.doneCachedSeq(env.rdma_cfg))) continue;
                // A buffer the open pass already binds would make its next dispatch wait for the ones before it.
                if (store.seq == sched.seq and sched.pass != null) continue;
                break :find at;
            }
            var reuse: Reuse = .{ .class = class };
            if (self.pool_limit) |limit| {
                // A buffer larger than the cap fits under no trim: an empty pool would otherwise let it through.
                if (bytes > limit or !try self.trimFor(limit - bytes, sched, env, peaks, &reuse)) {
                    refused_budget.* = .{ .wanted = bytes, .held = env.stats.pool_bytes, .asked = env.stats.pool_asked, .limit = limit };
                    pool_refusals.* += 1;
                    return error.PoolOverBudget;
                }
            }
            break :find reuse.index;
        };
        if (found) |at| {
            const store = list.items[at];
            const rseq = store.rdma.get().last();
            // Remove from the free list BEFORE `poisonHandOut` waits: `waitFor` runs `drainRetired`, whose
            // `MappedRelease` callback can re-enter `dropPoolStore` -> `evict` and destroy idle stores in `self.free`.
            _ = list.swapRemove(at);
            env.stats.pool_free -= bytes;
            if (guard_deep) {
                @branchHint(.unlikely);
                _ = verifyRedzone(store, bytes, sched.done, @returnAddress());
                _ = verifyWafPoison(store, bytes, sched.done, @returnAddress());
            }
            if (comptime build_options.test_seams) poisonHandOut(poison_byte, poison_skipped, sched, env, store, bytes) catch |e| {
                if (list.append(gpa, store)) |_| {
                    env.stats.pool_free += bytes;
                } else |_| {
                    _ = sched.writers.remove(store);
                    store.buffer.release();
                    env.stats.pool_bytes -= bytes;
                    gpa.destroy(store);
                }
                peaks.publishPool(env.stats);
                return e;
            };
            if (!for_host and rseq.gt(sched.rdma.gpu_waited_rdma) and rseq.gt(RdmaState.doneCachedSeq(env.rdma_cfg))) {
                sched.rdma.pass_wait_rdma = sched.rdma.pass_wait_rdma.max(rseq);
            }
            store.refs = 1;
            store.len = len;
            store.known_zero = false;
            store.guard_freed = false;
            store.guard_redzone = false;
            store.guard_poisoned = false;
            store.gen +%= 1;
            if (store.gen == 0) store.gen = 1;
            store.rdma = .{};
            if (guard_deep) {
                @branchHint(.unlikely);
                stampRedzone(store, bytes);
            }
            _ = checkPoolReuseGuard(store, for_host, sched, @returnAddress());
            env.stats.pool_allocs += 1;
            env.stats.pool_asked += len;
            if (timeline.memTraceEnabled()) {
                @branchHint(.unlikely);
                timeline.recordMemLife(.{
                    .op = "reuse",
                    .id = @intFromPtr(store),
                    .gen = store.gen,
                    .ptr = @intFromPtr(store.ptr),
                    .bytes = bytes,
                    .tag = "pool",
                    .pc = @returnAddress(),
                    .sched_done_seq = sched.done.raw(),
                    .last_use_seq = store.seq.raw(),
                    .for_host = for_host,
                    .open_seq = if (sched.pass != null) sched.seq.raw() else 0,
                });
            }
            if (peaks.peakTraceOn(peak_trace_hook)) peaks.tracePoolAsk(store, env.stats.pool_bytes - env.stats.pool_free);
            peaks.publishPool(env.stats);
            return store;
        }
        const buffer = try env.dev.alloc(bytes);
        errdefer buffer.release();
        const store = gpa.create(Store) catch return error.OutOfMemory;
        store.* = .{ .buffer = buffer, .at = 0, .ptr = buffer.bytes().ptr, .len = len, .origin = .{ .pool = @intCast(class) }, .known_zero = true, .gen = 1 };
        if (comptime build_options.test_seams) if (poison_byte) |b| {
            @memset(store.ptr[0..bytes], b);
            store.known_zero = false;
        };
        if (guard_deep) {
            @branchHint(.unlikely);
            stampRedzone(store, bytes);
        }
        env.stats.pool_bytes += bytes;
        env.stats.pool_misses += 1;
        env.stats.pool_allocs += 1;
        env.stats.pool_asked += len;
        if (timeline.memTraceEnabled()) {
            @branchHint(.unlikely);
            timeline.recordMemLife(.{
                .op = "alloc",
                .id = @intFromPtr(store),
                .gen = store.gen,
                .ptr = @intFromPtr(store.ptr),
                .bytes = bytes,
                .tag = "pool",
                .pc = @returnAddress(),
                .sched_done_seq = sched.done.raw(),
                .last_use_seq = 0,
            });
        }
        if (peaks.peakTraceOn(peak_trace_hook)) peaks.tracePoolAsk(store, env.stats.pool_bytes - env.stats.pool_free);
        peaks.publishPool(env.stats);
        return store;
    }

    /// Releases free buffers until the pool holds at most `bytes`, waiting for the passes that still bind some when
    /// the idle ones are not enough, the open one too where no dispatch is between its binds. False when the buffers in
    /// use hold more, or those a dispatch being bound still pins.
    pub fn trimTo(self: *Pool, bytes: u64, sched: *Scheduler, env: ExecEnv, peaks: *PeakTracker) Error!bool {
        return self.trimFor(bytes, sched, env, peaks, null);
    }

    const Reuse = struct { class: usize, index: ?usize = null };

    fn trimFor(self: *Pool, bytes: u64, sched: *Scheduler, env: ExecEnv, peaks: *PeakTracker, reuse: ?*Reuse) Error!bool {
        if (env.stats.pool_bytes <= bytes) return true;
        if (self.evictFor(bytes, sched, env.rdma_cfg, env.stats, peaks, reuse)) return true;
        // Only the passes that free enough: the ones after them keep the GPU busy while the host goes on.
        try sched.waitFor(try self.pendingFrees(bytes, sched, env.stats) orelse sched.seq.prev(), env);
        if (self.evictFor(bytes, sched, env.rdma_cfg, env.stats, peaks, reuse)) return true;
        if (sched.pass != null and sched.next_in.count() == 0 and sched.next_out.count() == 0) {
            try sched.waitFor(sched.seq, env);
            if (self.evictFor(bytes, sched, env.rdma_cfg, env.stats, peaks, reuse)) return true;
        }
        if (env.rdma_cfg) |rs| {
            if (try self.pendingRdmaFrees(bytes, sched, env.rdma_cfg, env.stats)) |rseq| {
                // If an open pass still holds uncommitted RDMA fence signals (only possible here
                // when a dispatch is mid-bind with next_in/next_out != 0), refuse instead of deadlocking.
                if (sched.rdma.pass_rdma_ops > 0 and sched.pass != null) return false;
                try rs.wait(rseq);
                return self.evictFor(bytes, sched, env.rdma_cfg, env.stats, peaks, reuse);
            }
        }
        return false;
    }

    /// The committed pass whose end lets `evict` bring the pool to `bytes`, from the free buffers passes still bind.
    fn pendingFrees(self: *const Pool, bytes: u64, sched: *const Scheduler, stats: *const Stats) Error!?PassSeq {
        var pending: std.ArrayList([2]u64) = .empty;
        defer pending.deinit(gpa);
        for (self.free, 0..) |list, class| for (list.items) |store| {
            if (store.seq.gt(sched.done) and store.seq.lt(sched.seq))
                pending.append(gpa, .{ store.seq.raw(), classBytes(class) }) catch return error.OutOfMemory;
        };
        return if (passFreeing(pending.items, stats.pool_bytes, bytes)) |s| PassSeq.from(s) else null;
    }

    /// The oldest in-flight RDMA op whose completion lets `evict` bring the pool to `bytes`, from free buffers
    /// whose GPU pass has already ended (`store.seq <= sched.done`) and whose RDMA op is still running.
    fn pendingRdmaFrees(self: *const Pool, bytes: u64, sched: *const Scheduler, rdma_cfg: ?RdmaSync, stats: *const Stats) Error!?RdmaSeq {
        const rdma_done = RdmaState.doneCachedSeq(rdma_cfg);
        var pending: std.ArrayList([2]u64) = .empty;
        defer pending.deinit(gpa);
        for (self.free, 0..) |list, class| for (list.items) |store| {
            if (store.seq.gt(sched.done)) continue;
            const rseq = store.rdma.get().last();
            if (rseq.isSome() and rseq.gt(rdma_done))
                pending.append(gpa, .{ rseq.raw(), classBytes(class) }) catch return error.OutOfMemory;
        };
        return if (passFreeing(pending.items, stats.pool_bytes, bytes)) |s| RdmaSeq.from(s) else null;
    }

    /// Of free buffers `pending` (the last pass that binds each, its bytes), the oldest pass after whose end releasing
    /// them brings `held` to `bytes`; null when all of them do not.
    pub fn passFreeing(pending: [][2]u64, held: u64, bytes: u64) ?u64 {
        std.mem.sortUnstable([2]u64, pending, {}, struct {
            fn lt(_: void, a: [2]u64, b: [2]u64) bool {
                return if (a[0] != b[0]) a[0] < b[0] else a[1] < b[1];
            }
        }.lt);
        var left = held;
        for (pending) |p| {
            left -|= p[1];
            if (left <= bytes) return p[0];
        }
        return null;
    }

    /// The largest first; a buffer a pass has yet to run over stays.
    pub fn evict(self: *Pool, bytes: u64, sched: *Scheduler, rdma_cfg: ?RdmaSync, stats: *Stats, peaks: *PeakTracker) bool {
        return self.evictFor(bytes, sched, rdma_cfg, stats, peaks, null);
    }

    fn evictFor(self: *Pool, bytes: u64, sched: *Scheduler, rdma_cfg: ?RdmaSync, stats: *Stats, peaks: *PeakTracker, reuse: ?*Reuse) bool {
        var class: usize = classes;
        var evicted: usize = 0;
        scan: while (stats.pool_bytes > bytes and class > 0) {
            class -= 1;
            const list = &self.free[class];
            var at = list.items.len;
            while (at > 0 and stats.pool_bytes > bytes) {
                at -= 1;
                const store = list.items[at];
                if (store.seq.gt(sched.done)) continue;
                const rseq = store.rdma.get().last();
                if (rseq.isSome() and rseq.gt(RdmaState.doneCachedSeq(rdma_cfg))) continue;
                // A budget wait can make the very buffer we need idle. Keep it in
                // place for poolStore's normal checkout instead of replacing it.
                // The target already reserves one allocation of this class.
                if (reuse) |ask| {
                    if (class == ask.class and stats.pool_bytes - bytes <= classBytes(class)) {
                        ask.index = at;
                        break :scan;
                    }
                }
                _ = list.swapRemove(at);
                _ = sched.writers.remove(store);
                if (timeline.memGuardEnabled() and store.seq.gt(sched.done)) {
                    @branchHint(.unlikely);
                    timeline.recordGuardFault("gpu_async_uaf", "pool", @intFromPtr(store), store.gen, @intFromPtr(store.ptr), classBytes(class), @returnAddress(), sched.done.raw(), store.seq.raw());
                }
                if (timeline.memGuardDeepEnabled()) {
                    @branchHint(.unlikely);
                    _ = verifyRedzone(store, classBytes(class), sched.done, @returnAddress());
                    _ = verifyWafPoison(store, classBytes(class), sched.done, @returnAddress());
                }
                if (timeline.memTraceEnabled()) {
                    @branchHint(.unlikely);
                    timeline.recordMemLife(.{
                        .op = "free",
                        .id = @intFromPtr(store),
                        .gen = store.gen,
                        .ptr = @intFromPtr(store.ptr),
                        .bytes = classBytes(class),
                        .tag = "pool",
                        .pc = @returnAddress(),
                        .sched_done_seq = sched.done.raw(),
                        .last_use_seq = store.seq.raw(),
                    });
                }
                store.buffer.release();
                gpa.destroy(store);
                stats.pool_bytes -= classBytes(class);
                stats.pool_free -= classBytes(class);
                stats.pool_evictions += 1;
                evicted += 1;
            }
        }
        if (evicted > 0) {
            metal.commitResident();
            peaks.publishPool(stats);
        }
        return stats.pool_bytes <= bytes or (reuse != null and reuse.?.index != null);
    }

    /// Returns true if a store whose fallback wait returned still cannot be safely released
    /// (an uncompleted GPU pass or RDMA operation still binds it, e.g. under a Metal 4 timeout).
    pub fn storeStillBound(store: *const Store, sched: *const Scheduler, rdma_cfg: ?RdmaSync) bool {
        const rseq = store.rdma.get().last();
        return store.seq.gt(sched.done) or (rseq.isSome() and rseq.gt(RdmaState.doneCachedSeq(rdma_cfg)));
    }

    pub fn dropPoolStore(
        self: *Pool,
        store: *Store,
        class: u16,
        sched: *Scheduler,
        env: ExecEnv,
        peaks: *PeakTracker,
        peak_trace_hook: ?bool,
        free_cap: ?u64,
    ) void {
        peaks.removeLive(peak_trace_hook, store);
        env.stats.pool_asked -= store.len;
        if (self.free[class].append(gpa, store)) |_| {
            env.stats.pool_free += classBytes(class);
            if (timeline.memGuardDeepEnabled()) {
                @branchHint(.unlikely);
                if (!storeStillBound(store, sched, env.rdma_cfg)) {
                    _ = verifyRedzone(store, classBytes(class), sched.done, @returnAddress());
                    poisonWaf(store, classBytes(class), sched.done);
                }
            }
            if (timeline.memTraceEnabled()) {
                @branchHint(.unlikely);
                timeline.recordMemLife(.{
                    .op = "retire",
                    .id = @intFromPtr(store),
                    .gen = store.gen,
                    .ptr = @intFromPtr(store.ptr),
                    .bytes = classBytes(class),
                    .tag = "pool",
                    .pc = @returnAddress(),
                    .sched_done_seq = sched.done.raw(),
                    .last_use_seq = store.seq.raw(),
                });
            }
            if (store.seq == sched.seq and sched.pass != null) sched.pass_freed += classBytes(class);
            if (free_cap) |cap| if (env.stats.pool_free > cap) {
                _ = self.evict(env.stats.pool_bytes - (env.stats.pool_free - cap), sched, env.rdma_cfg, env.stats, peaks);
            };
        } else |_| {
            // No room to keep it: it goes once the passes that bind it have run.
            if (store.seq.gt(sched.done)) sched.waitFor(store.seq, env) catch {};
            const rseq = store.rdma.get().last();
            if (rseq.isSome()) if (env.rdma_cfg) |rs| {
                sched.commitOpenRdmaPass(env) catch {};
                rs.wait(rseq) catch {};
            };
            if (storeStillBound(store, sched, env.rdma_cfg)) {
                // Uncompleted GPU/RDMA pass (e.g. timed-out Metal 4 pass): never release or
                // destroy a still-bound store. Retain without allocating on the OOM path.
                peaks.publishPool(env.stats);
                return;
            }
            _ = sched.writers.remove(store);
            if (timeline.memGuardDeepEnabled()) {
                @branchHint(.unlikely);
                _ = verifyRedzone(store, classBytes(class), sched.done, @returnAddress());
            }
            if (timeline.memTraceEnabled()) {
                @branchHint(.unlikely);
                timeline.recordMemLife(.{
                    .op = "free",
                    .id = @intFromPtr(store),
                    .gen = store.gen,
                    .ptr = @intFromPtr(store.ptr),
                    .bytes = classBytes(class),
                    .tag = "pool",
                    .pc = @returnAddress(),
                    .sched_done_seq = sched.done.raw(),
                    .last_use_seq = store.seq.raw(),
                });
            }
            store.buffer.release();
            env.stats.pool_bytes -= classBytes(class);
            gpa.destroy(store);
        }
        peaks.publishPool(env.stats);
    }

    /// Releases every free buffer no pass still binds; the budget stays as it was.
    pub fn trim(self: *Pool, sched: *Scheduler, rdma_cfg: ?RdmaSync, stats: *Stats, peaks: *PeakTracker) void {
        stats.pool_trims += 1;
        const limit = self.pool_limit;
        _ = self.evict(0, sched, rdma_cfg, stats, peaks);
        self.pool_limit = limit;
    }

    /// Non-blocking: evicts already-finished idle pool buffers (largest size classes first) until `pool_free <= cap`.
    pub fn trimFreeAbove(self: *Pool, cap: u64, sched: *Scheduler, rdma_cfg: ?RdmaSync, stats: *Stats, peaks: *PeakTracker) void {
        if (stats.pool_free <= cap) return;
        stats.pool_trims += 1;
        const excess = stats.pool_free - cap;
        _ = self.evict(stats.pool_bytes -| excess, sched, rdma_cfg, stats, peaks);
    }

    /// Default warm free-pool cap retained during active off-ledger (`mistral5`) prefill/decode chunks.
    /// Keeps hot small/medium size-class buffers reusable across layers without letting dead giant
    /// one-shot buffers pile up in `IOAccelerator`; overridable via `SUSHI_OFFLEDGER_POOL_KEEP_MB` (`0` = trim to 0 B).
    pub const default_offledger_pool_keep_bytes: u64 = 384 << 20;
    pub const max_offledger_pool_keep_mb: u64 = 8192;

    /// Pure parser for `SUSHI_OFFLEDGER_POOL_KEEP_MB` (returns bytes; `0` disables warm keep).
    pub fn parseOffledgerPoolKeepBytes(raw: ?[]const u8) u64 {
        const text = raw orelse return default_offledger_pool_keep_bytes;
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0) return default_offledger_pool_keep_bytes;
        const mb = std.fmt.parseInt(u64, trimmed, 10) catch return default_offledger_pool_keep_bytes;
        return @as(u64, @min(mb, max_offledger_pool_keep_mb)) << 20;
    }

    /// Runtime value of `SUSHI_OFFLEDGER_POOL_KEEP_MB` in bytes (stateless so split units share no mutable global).
    pub fn offledgerPoolKeepBytes() u64 {
        const raw: ?[]const u8 = if (std.c.getenv("SUSHI_OFFLEDGER_POOL_KEEP_MB")) |p| std.mem.span(p) else null;
        return parseOffledgerPoolKeepBytes(raw);
    }

    /// From here Metal holds at most `bytes` for the pool beyond the buffers of the tensors in use, free buffers and the
    /// size rounding of what is made from here included: a forward's cap, installed as it begins. Free buffers past it
    /// go now.
    pub fn budget(self: *Pool, bytes: u64, sched: *Scheduler, env: ExecEnv, peaks: *PeakTracker) Error!void {
        self.pool_limit = (env.stats.pool_bytes - env.stats.pool_free) +| bytes;
        _ = try self.trimTo(self.pool_limit.?, sched, env, peaks);
    }

    /// The cap rises by the buffers that tensors of these `lens` bytes take from the pool.
    pub fn room(self: *Pool, lens: []const usize) void {
        const limit = self.pool_limit orelse return;
        var bytes: u64 = 0;
        const guard_pad: usize = if (timeline.memGuardDeepEnabled()) guard_redzone_bytes else 0;
        for (lens) |len| {
            if (len > 0) {
                const class = classOf(len +| guard_pad);
                if (class < classes) bytes += classBytes(class);
            }
        }
        self.pool_limit = limit +| bytes;
    }

    /// No cap from here until `capped`.
    pub fn uncapped(self: *Pool, stats: *const Stats) Uncapped {
        const was: Uncapped = .{ .limit = self.pool_limit, .in_use = stats.pool_bytes - stats.pool_free };
        self.pool_limit = null;
        return was;
    }

    /// The cap `uncapped` lifted, raised by the buffers that came into use since; free buffers past it go.
    pub fn capped(self: *Pool, was: Uncapped, sched: *Scheduler, rdma_cfg: ?RdmaSync, stats: *Stats, peaks: *PeakTracker) void {
        const limit = was.limit orelse return;
        self.pool_limit = limit +| ((stats.pool_bytes - stats.pool_free) -| was.in_use);
        _ = self.evict(self.pool_limit.?, sched, rdma_cfg, stats, peaks);
    }
};

test "a trim waits for the oldest pass whose end frees enough, not for every pass in flight" {
    const t = std.testing;
    // Free buffers as (the last pass that binds each, its bytes), in no order.
    var pending = [_][2]u64{ .{ 7, 200 }, .{ 3, 50 }, .{ 5, 100 }, .{ 3, 25 } };
    try t.expectEqual(@as(?u64, 3), Pool.passFreeing(&pending, 1000, 925));
    try t.expectEqual(@as(?u64, 5), Pool.passFreeing(&pending, 1000, 850));
    try t.expectEqual(@as(?u64, 7), Pool.passFreeing(&pending, 1000, 625));
    try t.expectEqual(@as(?u64, null), Pool.passFreeing(&pending, 1000, 600));
    try t.expectEqual(@as(?u64, null), Pool.passFreeing(pending[0..0], 1000, 900));
}

test "a pool buffer is whole pages and under a sixteenth larger than what was asked" {
    const t = std.testing;
    var len: usize = 1;
    var last: usize = 0;
    while (len < 1 << 34) : (len += len / 7 + 4097) {
        const bytes = classBytes(classOf(len));
        try t.expect(bytes >= len and bytes >= last);
        try t.expectEqual(@as(usize, 0), bytes % pool_class.page_bytes);
        try t.expect(bytes - len < pool_class.page_bytes or (bytes - len) * 16 < len);
        // The class of its own size: a returned buffer is found again.
        try t.expectEqual(classOf(len), classOf(bytes));
        last = bytes;
    }
    try t.expectEqual(@as(usize, pool_class.page_bytes), classBytes(classOf(1)));
    try t.expectEqual(@as(usize, 17 * pool_class.page_bytes), classBytes(classOf(16 * pool_class.page_bytes + 1)));
}

test "core: pool_class handles zero and near-max sizes without underflow or overflow" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), pool_class.classOf(0));
    try t.expectEqual(@as(usize, 0), pool_class.poolBytes(0));
    try t.expectEqual(@as(usize, 0), pool_class.classOf(1));
    try t.expectEqual(@as(usize, 0), pool_class.classOf(pool_class.page_bytes));
    try t.expectEqual(@as(usize, 1), pool_class.classOf(pool_class.page_bytes + 1));
    try t.expect(pool_class.classOf(std.math.maxInt(usize)) >= pool_class.classes);
    try t.expectEqual(std.math.maxInt(usize), pool_class.poolBytes(std.math.maxInt(usize)));
}

test "tensor budget eviction reuses only a completed matching store" {
    const bytes = classBytes(0);
    var pool: Pool = .{ .pool_limit = bytes };
    defer pool.free[0].deinit(gpa);
    var store: Store = .{ .buffer = undefined, .ptr = undefined, .at = 0, .len = 1, .origin = .{ .pool = 0 }, .seq = .from(1), .refs = 0 };
    try pool.free[0].append(gpa, &store);
    var sched: Scheduler = .{ .seq = .from(2) };
    var stats: Stats = .{ .pool_bytes = bytes, .pool_free = bytes };
    var peaks: PeakTracker = .{};
    var reuse: Pool.Reuse = .{ .class = 0 };
    try std.testing.expect(!pool.evictFor(0, &sched, null, &stats, &peaks, &reuse));
    try std.testing.expect(reuse.index == null);
    sched.done = .from(1);
    try std.testing.expect(pool.evictFor(0, &sched, null, &stats, &peaks, &reuse));
    try std.testing.expect(pool.free[0].items[reuse.index.?] == &store);
    try std.testing.expectEqual(bytes, stats.pool_bytes);
    try std.testing.expectEqual(bytes, stats.pool_free);
    try std.testing.expectEqual(0, stats.pool_evictions);
}

test "Pool.storeStillBound guards uncompleted timed-out passes" {
    var store: Store = .{ .buffer = undefined, .ptr = undefined, .at = 0, .len = 1, .origin = .{ .pool = 0 }, .seq = .from(5), .refs = 0 };
    var sched: Scheduler = .{ .seq = .from(8), .done = .from(3), .timeout_done_cap = .from(3) };
    try std.testing.expect(Pool.storeStillBound(&store, &sched, null));
    sched.done = .from(5);
    sched.timeout_done_cap = null;
    try std.testing.expect(!Pool.storeStillBound(&store, &sched, null));
    store.seq = .none;
    try std.testing.expect(!Pool.storeStillBound(&store, &sched, null));
}

test "Pool.parseOffledgerPoolKeepBytes honors default, zero, explicit MB, and clamping" {
    const t = std.testing;
    try t.expectEqual(Pool.default_offledger_pool_keep_bytes, Pool.parseOffledgerPoolKeepBytes(null));
    try t.expectEqual(Pool.default_offledger_pool_keep_bytes, Pool.parseOffledgerPoolKeepBytes(""));
    try t.expectEqual(Pool.default_offledger_pool_keep_bytes, Pool.parseOffledgerPoolKeepBytes("  \n"));
    try t.expectEqual(Pool.default_offledger_pool_keep_bytes, Pool.parseOffledgerPoolKeepBytes("abc"));
    try t.expectEqual(Pool.default_offledger_pool_keep_bytes, Pool.parseOffledgerPoolKeepBytes("-1"));
    try t.expectEqual(@as(u64, 0), Pool.parseOffledgerPoolKeepBytes("0"));
    try t.expectEqual(@as(u64, 256 << 20), Pool.parseOffledgerPoolKeepBytes(" 256 "));
    try t.expectEqual(@as(u64, 384 << 20), Pool.parseOffledgerPoolKeepBytes("384"));
    try t.expectEqual(Pool.max_offledger_pool_keep_mb << 20, Pool.parseOffledgerPoolKeepBytes("999999"));
}

test "Pool.trimFreeAbove evicts largest completed buffers first, keeps warm small buffers, and skips in-flight passes" {
    const t = std.testing;
    const c_small = classOf(16 * 1024);
    const c_med = classOf(256 * 1024);
    const c_big = classOf(4 * 1024 * 1024);
    const b_small = classBytes(c_small);
    const b_med = classBytes(c_med);
    const b_big = classBytes(c_big);

    const makeStore = struct {
        fn make(class: usize, seq: PassSeq) !*Store {
            const st = try gpa.create(Store);
            st.* = .{
                .buffer = .{ .raw = null, .gpu_addr = 0 },
                .ptr = undefined,
                .at = 0,
                .len = classBytes(class),
                .origin = .{ .pool = @intCast(class) },
                .seq = seq,
                .refs = 0,
            };
            return st;
        }
    }.make;

    var pool: Pool = .{ .pool_limit = 64 << 20 };
    defer for (&pool.free) |*list| {
        for (list.items) |st| gpa.destroy(st);
        list.deinit(gpa);
    };
    const s_small = try makeStore(c_small, .from(1));
    const s_med = try makeStore(c_med, .from(1));
    const s_big_done = try makeStore(c_big, .from(1));
    const s_big_flying = try makeStore(c_big, .from(5));
    try pool.free[c_small].append(gpa, s_small);
    try pool.free[c_med].append(gpa, s_med);
    try pool.free[c_big].append(gpa, s_big_done);
    try pool.free[c_big].append(gpa, s_big_flying);

    const in_use: u64 = 1 << 20;
    const free0: u64 = b_small + b_med + 2 * b_big;
    var sched: Scheduler = .{ .seq = .from(6), .done = .from(2) };
    var stats: Stats = .{ .pool_bytes = in_use + free0, .pool_free = free0 };
    var peaks: PeakTracker = .{};

    // Cap above current free is a no-op.
    pool.trimFreeAbove(free0, &sched, null, &stats, &peaks);
    try t.expectEqual(free0, stats.pool_free);
    try t.expectEqual(@as(u64, 0), stats.pool_evictions);

    // Cap just above (b_small + b_med + b_big) evicts ONLY the completed giant buffer;
    // small, medium, and in-flight giant buffers remain intact, and pool_limit is unchanged.
    const cap_warm = b_small + b_med + b_big;
    pool.trimFreeAbove(cap_warm, &sched, null, &stats, &peaks);
    try t.expectEqual(cap_warm, stats.pool_free);
    try t.expectEqual(in_use + cap_warm, stats.pool_bytes);
    try t.expectEqual(@as(u64, 1), stats.pool_evictions);
    try t.expectEqual(@as(usize, 1), pool.free[c_small].items.len);
    try t.expectEqual(@as(usize, 1), pool.free[c_med].items.len);
    try t.expectEqual(@as(usize, 1), pool.free[c_big].items.len);
    try t.expectEqual(s_big_flying, pool.free[c_big].items[0]);
    try t.expectEqual(@as(?u64, 64 << 20), pool.pool_limit);

    // Cap = 0 evicts remaining completed small+med buffers while still sparing the in-flight giant.
    pool.trimFreeAbove(0, &sched, null, &stats, &peaks);
    try t.expectEqual(b_big, stats.pool_free);
    try t.expectEqual(in_use + b_big, stats.pool_bytes);
    try t.expectEqual(@as(u64, 3), stats.pool_evictions);
    try t.expectEqual(@as(usize, 0), pool.free[c_small].items.len);
    try t.expectEqual(@as(usize, 0), pool.free[c_med].items.len);
    try t.expectEqual(@as(usize, 1), pool.free[c_big].items.len);

    // Once the GPU completes pass 5, cap = 0 evicts the last buffer cleanly.
    sched.done = .from(5);
    pool.trimFreeAbove(0, &sched, null, &stats, &peaks);
    try t.expectEqual(@as(u64, 0), stats.pool_free);
    try t.expectEqual(in_use, stats.pool_bytes);
    try t.expectEqual(@as(u64, 4), stats.pool_evictions);
}

test "Pool.evict skips metal.commitResident when all buffers above target are still in-flight" {
    const t = std.testing;
    if (comptime !build_options.test_seams) return;
    const c_big = classOf(4 * 1024 * 1024);
    const b_big = classBytes(c_big);

    const st = try gpa.create(Store);
    st.* = .{
        .buffer = .{ .raw = null, .gpu_addr = 0 },
        .ptr = undefined,
        .at = 0,
        .len = b_big,
        .origin = .{ .pool = @intCast(c_big) },
        .seq = .from(5),
        .refs = 0,
    };
    var pool: Pool = .{ .pool_limit = 64 << 20 };
    defer for (&pool.free) |*list| {
        for (list.items) |s| gpa.destroy(s);
        list.deinit(gpa);
    };
    try pool.free[c_big].append(gpa, st);

    var sched: Scheduler = .{ .seq = .from(6), .done = .from(2) };
    var stats: Stats = .{ .pool_bytes = b_big, .pool_free = b_big };
    var peaks: PeakTracker = .{};

    const CommitCounter = struct {
        var calls: usize = 0;
        fn onCommit() void {
            calls += 1;
        }
    };
    CommitCounter.calls = 0;
    const prev_hook = metal.setCommitResidentHookForTest(CommitCounter.onCommit);
    defer _ = metal.setCommitResidentHookForTest(prev_hook);

    // In-flight buffer cannot be evicted -> 0 evictions and 0 residency commits.
    pool.trimFreeAbove(0, &sched, null, &stats, &peaks);
    try t.expectEqual(@as(u64, 0), stats.pool_evictions);
    try t.expectEqual(@as(usize, 0), CommitCounter.calls);

    // Once pass 5 finishes, eviction releases the buffer and triggers exactly 1 residency commit.
    sched.done = .from(5);
    pool.trimFreeAbove(0, &sched, null, &stats, &peaks);
    try t.expectEqual(@as(u64, 1), stats.pool_evictions);
    try t.expectEqual(@as(usize, 1), CommitCounter.calls);
}
