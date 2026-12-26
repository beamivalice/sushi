//! Architecture hooks for SSD KV-offload (`src/kv_offload/`), dispatched via `arch/vtable.zig` so
//! host billing/CLI code carries zero architecture names and never imports `src/arch/registry.zig`
//! or `src/<arch>/*`.
const std = @import("std");
const model = @import("../model.zig");
const meta = @import("meta.zig");
const vtable = @import("vtable.zig");
const arch_config = @import("config.zig");
const types = @import("../kv_offload/types.zig");
const api = @import("../tensor/api.zig");
const kv_offload_mod = @import("../kv_offload_client.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const timeline = @import("../timeline_trace.zig");
const io_util = @import("../io_util.zig");

const root_kv = @This();
const SlabId = kv_offload_mod.SlabId;

/// Exact worst-case `.kvp` bytes for one active request at `ctx_tokens` (0 when arch has no offloadable KV).
pub fn spillBytesPerRequest(config: *const model.ModelConfig, kv_bits: u8, ctx_tokens: u64) u64 {
    const tag = arch_config.tagOf(config) orelse return 0;
    const kv = vtable.get(tag).kv_offload;
    if (kv.spill_bytes_per_request) |f| return f(config, kv_bits, ctx_tokens);
    return pageGeometry(config, kv_bits).spillBytesPerRequest(ctx_tokens);
}

/// Exact worst-case `.kvp` bytes across `max_concurrent` active slots at `ctx_tokens`.
pub fn spillBytesForContext(config: *const model.ModelConfig, kv_bits: u8, ctx_tokens: u64, max_concurrent: u32) u64 {
    return @as(u64, @max(max_concurrent, 1)) *| spillBytesPerRequest(config, kv_bits, ctx_tokens);
}

/// Steady-state `.kvp` bytes per token (all offloaded layers combined, excluding the fixed 4 KiB header),
/// rounded up so WebUI / offline estimates never undercount slab padding.
pub fn bytesPerTokenRate(config: *const model.ModelConfig, kv_bits: u8) u64 {
    const sample_ctx: u64 = 1 << 20;
    const sample = spillBytesPerRequest(config, kv_bits, sample_ctx);
    if (sample <= types.kvp_header_bytes) return 0;
    return (sample - types.kvp_header_bytes +| (sample_ctx - 1)) / sample_ctx;
}

/// Largest context token count in `[0, window_cap]` whose total `.kvp` footprint across `max_concurrent`
/// slots fits within `budget_bytes`.
pub fn maxContextForSsdBytes(config: *const model.ModelConfig, kv_bits: u8, budget_bytes: u64, max_concurrent: u32, window_cap: u32) u32 {
    if (window_cap == 0) return 0;
    if (spillBytesForContext(config, kv_bits, window_cap, max_concurrent) <= budget_bytes) return window_cap;
    var lo: u32 = 0;
    var hi: u32 = window_cap;
    while (lo < hi) {
        const mid: u32 = lo + (hi - lo) / 2 + ((hi - lo) & 1);
        if (spillBytesForContext(config, kv_bits, mid, max_concurrent) <= budget_bytes) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

/// Evaluates the live SSD spill bill for `config` at `(ctx_tokens, max_concurrent)` against `free_bytes`.
pub fn ssdSpillBill(config: *const model.ModelConfig, kv_bits: u8, ctx_tokens: u32, max_concurrent: u32, free_bytes: ?u64) types.SsdSpillBill {
    const conc: u32 = @max(max_concurrent, 1);
    const window_cap: u32 = @max(config.contextWindow(), ctx_tokens);
    const per_req = spillBytesPerRequest(config, kv_bits, ctx_tokens);
    const total = @as(u64, conc) *| per_req;
    const slab = config.kv_offload_slab_bytes;
    const live_spill: u64 = if (total <= slab) 0 else total;
    const avail: ?u64 = if (free_bytes) |f| f -| types.disk_free_reserve_bytes else null;
    const effective_room: u64 = if (avail) |a| @max(a, slab) else std.math.maxInt(u64);
    const max_ctx: u32 = if (avail != null)
        maxContextForSsdBytes(config, kv_bits, effective_room, conc, window_cap)
    else
        window_cap;
    const fits = if (avail) |a| live_spill <= a else true;
    return .{
        .active = supported(config),
        .per_request_bytes = per_req,
        .total_bytes = total,
        .live_spill_bytes = live_spill,
        .slab_pool_bytes = slab,
        .context_tokens = ctx_tokens,
        .max_concurrent = conc,
        .free_bytes = free_bytes,
        .avail_bytes = avail,
        .max_fitting_context = max_ctx,
        .fits = fits,
    };
}

/// Load and preview both shrink automatic contexts to the largest usable window.
pub fn loadSpillBill(config: *const model.ModelConfig, kv_bits: u8, target_ctx: u32, conc: u32, free_bytes: ?u64, auto_ctx: bool) types.SsdSpillBill {
    const bill = ssdSpillBill(config, kv_bits, target_ctx, conc, free_bytes);
    if (auto_ctx and !bill.fits and bill.max_fitting_context >= 256)
        return ssdSpillBill(config, kv_bits, bill.max_fitting_context, conc, free_bytes);
    return bill;
}

/// Page geometry for `config`'s architecture; empty when unknown, disabled, or undeclared.
pub fn pageGeometry(config: *const model.ModelConfig, kv_bits: u8) types.PageGeometry {
    const tag = arch_config.tagOf(config) orelse return .{};
    const kv = vtable.get(tag).kv_offload;
    if (kv.page_geometry) |f| return f(config, kv_bits);
    return .{};
}

/// Whether `config`'s architecture has anything offloadable to SSD.
pub fn supported(config: *const model.ModelConfig) bool {
    return pageGeometry(config, 16).offloaded_layers != 0;
}

/// Fast name-only check: true iff `model_type` belongs to an enabled arch that declares `kv_offload`.
pub fn archDeclared(model_type: []const u8) bool {
    if (model_type.len == 0) return false;
    var probe: model.ModelConfig = .{ .model_type = model_type };
    const tag = arch_config.tagOf(&probe) orelse return false;
    return vtable.get(tag).kv_offload.declared;
}

/// Scheduling policy for `config`'s architecture (`.host_predictive_exact` for unsupported archs).
pub fn policyOf(config: *const model.ModelConfig) types.Policy {
    const tag = arch_config.tagOf(config) orelse return .host_predictive_exact;
    return vtable.get(tag).kv_offload.policy;
}

/// Static admission floor (`PageGeometry.requiredSlabs * page_bytes`) and page alignment for `config`.
/// Returns `null` when `config` has no offloadable KV geometry.
pub fn minSlabPool(config: *const model.ModelConfig, kv_bits: u8) ?struct { min_bytes: u64, page_bytes: u64 } {
    const g = pageGeometry(config, kv_bits);
    if (g.offloaded_layers == 0 or g.page_bytes == 0) return null;
    const page: u64 = g.page_bytes;
    return .{
        .min_bytes = g.requiredSlabs(@max(config.max_concurrent, 1), types.auto_lru_headroom_slabs) *| page,
        .page_bytes = page,
    };
}

/// D97's pre-load KV-offload plan, stamped onto `config` before any ledger term is priced (live: `applyModelSettings`;
/// offline: `memory_bill.compute` via `BillEnv`): `--kv-offload on` on an arch with offloadable KV sets
/// `kv_offload_active` and the deterministic `kv_offload_slab_bytes` (`types.autoSlabPoolBytes` at `max_concurrent`,
/// `avail_room` the RAM the plan may use, `override_bytes` the benchmark-only `SUSHI_KV_OFFLOAD_RAM_MB`); every other
/// case clears both, so a stale plan never survives a mode change. Pure: reads only its arguments and `config`.
pub fn planOnConfig(config: *model.ModelConfig, cfg: types.Config, kv_bits: u8, avail_room: u64, override_bytes: u64) void {
    config.kv_offload_active = false;
    config.kv_offload_slab_bytes = 0;
    config.kv_offload_slab_pinned = false;
    if (cfg.mode != .on or @import("../cooler_side.zig").formatGap(config) != null) return;
    const g = pageGeometry(config, kv_bits);
    if (g.offloaded_layers == 0) return;
    const bytes = types.autoSlabPoolBytes(g, @max(config.max_concurrent, 1), avail_room, override_bytes);
    if (bytes == 0) return;
    config.kv_offload_slab_bytes = bytes;
    config.kv_offload_slab_pinned = override_bytes != 0;
    config.kv_offload_active = true;
}

// ── Shared KV Offload Runtime Core (MLX-free, architecture-agnostic) ─────────────────────────────
// Composable runtime primitives and comptime `OffloadEngine(Rt)` shared by architecture offload
// runtimes bridging Cooler's `MTLSharedEvent` sync (`src/tensor/api.zig`) with `kv_offload.Manager`.

pub const W_INFLIGHT = kv_offload_mod.window.W_INFLIGHT;
pub const max_tail_frames: usize = 128;
pub const max_batch_pages: usize = 128;
pub const default_keep_unsealed_tails: u8 = 2;
pub const job_queue_cap: usize = W_INFLIGHT * 2;
pub const max_deferred_seals: usize = 256;

/// `SUSHI_KV_OFFLOAD_DIRECT_LUT=0` or `false` forces Split-CB mode; any other value (or unset) allows it.
pub fn directLutEnvOff() bool {
    const v = std.c.getenv("SUSHI_KV_OFFLOAD_DIRECT_LUT") orelse return false;
    const s = std.mem.sliceTo(v, 0);
    return std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false");
}

pub fn runtimeIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

pub inline fn atomicFetchMax(atom: *std.atomic.Value(u64), val: u64) void {
    var cur = atom.load(.monotonic);
    while (val > cur) {
        if (atom.cmpxchgWeak(cur, val, .monotonic, .monotonic)) |actual| {
            cur = actual;
        } else break;
    }
}

pub const KvpPinGuard = struct {
    ctx: ?*anyopaque,
    entry_id: u64,
    unpin_fn: *const fn (?*anyopaque, u64) callconv(.c) void,
};

pub const TailFrame = struct {
    page_id: u32 = 0,
    slab: SlabId = types.invalid_slab,
    mode: enum { sealed_file, pinned_direct } = .sealed_file,
};

pub fn TailTrackerOf(comptime Frame: type, comptime overflow_err: anyerror) type {
    return struct {
        const Self = @This();
        frames: [max_tail_frames]Frame = @splat(.{}),
        len: u8 = 0,

        pub fn find(self: *const Self, page_id: u32) ?usize {
            for (0..self.len) |i| {
                if (self.frames[i].page_id == page_id) return i;
            }
            return null;
        }

        pub fn append(self: *Self, frame: Frame) !void {
            if (self.len >= max_tail_frames) return overflow_err;
            self.frames[self.len] = frame;
            self.len += 1;
        }

        pub fn orderedRemove(self: *Self, idx: usize) Frame {
            const out = self.frames[idx];
            var i = idx;
            while (i + 1 < self.len) : (i += 1) {
                self.frames[i] = self.frames[i + 1];
            }
            self.len -= 1;
            self.frames[self.len] = .{};
            return out;
        }

        pub fn releaseAll(self: *Self, manager: *kv_offload_mod.Manager) void {
            for (self.frames[0..self.len]) |f| manager.releaseTail(f.slab);
            self.* = .{};
        }

        pub fn sealAll(self: *Self, manager: *kv_offload_mod.Manager) void {
            for (self.frames[0..self.len]) |f| manager.sealTail(f.slab);
            self.* = .{};
        }

        /// Releases every tracked tail frame with `page_id >= from_page` and optionally clears
        /// the corresponding entries in `lut_opt`.
        pub fn dropFrom(self: *Self, manager: *kv_offload_mod.Manager, lut_opt: ?[]i32, from_page: u32) void {
            var i: usize = 0;
            while (i < self.len) {
                const f = self.frames[i];
                if (f.page_id >= from_page) {
                    const removed = self.orderedRemove(i);
                    if (lut_opt) |lut| {
                        if (removed.page_id < lut.len) lut[removed.page_id] = -1;
                    }
                    manager.releaseTail(removed.slab);
                } else {
                    i += 1;
                }
            }
        }
    };
}

pub fn TailTracker(comptime overflow_err: anyerror) type {
    return TailTrackerOf(TailFrame, overflow_err);
}

/// Ages Direct-LUT tail frames strictly before `before_page` while retaining at least `keep`
/// tracked tails, advancing `direct_unsealed_hi` to cover aged pages remaining in `page_lut`.
pub fn ageDirectTails(tails: anytype, direct_unsealed_hi: *u32, before_page: u32, keep: usize) void {
    var i: usize = 0;
    while (i < tails.len and @as(usize, tails.len) > keep) {
        const f = tails.frames[i];
        if (f.page_id < before_page) {
            const removed = tails.orderedRemove(i);
            direct_unsealed_hi.* = @max(direct_unsealed_hi.*, removed.page_id + 1);
        } else {
            i += 1;
        }
    }
}

/// Releases or seals Direct-LUT pages `[from_page .. min(direct_unsealed_hi, lut.len))` not
/// currently owned by `tails`, clearing each slot in `lut` back to `-1`.
pub fn releaseDirectUnsealedSlice(
    manager: *kv_offload_mod.Manager,
    lut: []i32,
    tails: anytype,
    direct_unsealed_hi: *u32,
    max_sealed_page: ?*u32,
    from_page: u32,
    commit_seal: bool,
) void {
    const hi: usize = @min(@as(usize, direct_unsealed_hi.*), lut.len);
    if (@as(usize, from_page) < hi) {
        var pg: usize = from_page;
        while (pg < hi) : (pg += 1) {
            const raw_id = lut[pg];
            if (raw_id >= 0 and tails.find(@intCast(pg)) == null) {
                const sid = SlabId.fromInt(@intCast(raw_id));
                if (commit_seal) {
                    manager.sealTail(sid);
                    if (max_sealed_page) |msp| msp.* = @max(msp.*, @as(u32, @intCast(pg + 1)));
                } else {
                    manager.releaseTail(sid);
                }
            }
            lut[pg] = -1;
        }
    }
    if (from_page < direct_unsealed_hi.*) direct_unsealed_hi.* = from_page;
}

/// Per-(req_slot, layer_ord) offload bookkeeping shared across architectures.
pub fn LayerState(comptime overflow_err: anyerror) type {
    return struct {
        used_rows: usize = 0,
        direct_unsealed_hi: u32 = 0,
        max_sealed_page: u32 = 0,
        active: bool = false,
        tails: TailTracker(overflow_err) = .{},
        prev_pages: []u32 = &.{},
        prev_pages_len: u32 = 0,
    };
}

pub const DeferredSeal = struct {
    slab: SlabId = types.invalid_slab,
    ready_seq: u64 = 0,
    req_slot: u8 = 0,
    layer_ord: u8 = 0,
    page_id: u32 = 0,
};

/// 64-slot atomic ring pairing worker `ev_cpu_ready` signal timestamps with GPU `waitReady` spans.
pub const TimelineRing = struct {
    ts: [64]std.atomic.Value(u64) = @splat(.init(0)),
    seq: [64]std.atomic.Value(u64) = @splat(.init(0)),
    layer: [64]std.atomic.Value(i32) = @splat(.init(-1)),

    pub fn recordSignal(self: *TimelineRing, seq: u64, layer_id: i32, sig_ts: u64) void {
        const idx = seq & 63;
        self.ts[idx].store(sig_ts, .monotonic);
        self.layer[idx].store(layer_id, .monotonic);
        self.seq[idx].store(seq, .release);
    }

    pub fn recordWaitReady(self: *const TimelineRing, seq: u64, t0: u64) void {
        const tl_end = timeline.nowNs();
        const idx = seq & 63;
        const matched = self.seq[idx].load(.acquire) == seq;
        const sig_ts: ?u64 = if (matched) self.ts[idx].load(.monotonic) else null;
        const layer_id: i32 = if (matched) self.layer[idx].load(.monotonic) else -1;
        const dur = if (tl_end > t0) tl_end - t0 else 0;
        timeline.recordKvWaitReady(t0, dur, layer_id, sig_ts);
    }
};

/// Shared atomic runtime event counters (excluding `worker_errors`, which lives directly on each
/// concrete runtime for test inspection compatibility).
pub const AtomicCounters = struct {
    jobs_resolved: std.atomic.Value(u64) = .init(0),
    direct_lut_hits: std.atomic.Value(u64) = .init(0),
    prefetches_issued: std.atomic.Value(u64) = .init(0),
    prefetches_skipped_expert: std.atomic.Value(u64) = .init(0),
    aborts: std.atomic.Value(u64) = .init(0),
    direct_to_ssd_transitions: std.atomic.Value(u64) = .init(0),
    tail_warmups: std.atomic.Value(u64) = .init(0),
    wait_ready_calls: std.atomic.Value(u64) = .init(0),
};

/// Generation-stamped open-addressing hash table for worker-exclusive zero-alloc deduplication.
pub const DedupTable = struct {
    keys: []u32,
    vals: []u32,
    gen: []u32,
    mask: u32,
    epoch: u32 = 0,

    pub const InternResult = struct {
        idx: u32,
        inserted: bool,
    };

    pub fn init(gpa: std.mem.Allocator, min_entries: usize) !DedupTable {
        var ht_cap: usize = 64;
        while (ht_cap < min_entries * 2) ht_cap *= 2;
        const keys = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(keys);
        const vals = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(vals);
        const gen = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(gen);
        @memset(gen, 0);
        return .{
            .keys = keys,
            .vals = vals,
            .gen = gen,
            .mask = @intCast(ht_cap - 1),
        };
    }

    pub fn deinit(self: *DedupTable, gpa: std.mem.Allocator) void {
        gpa.free(self.keys);
        gpa.free(self.vals);
        gpa.free(self.gen);
        self.* = undefined;
    }

    pub inline fn nextEpoch(self: *DedupTable) u32 {
        self.epoch +%= 1;
        if (self.epoch == 0) {
            @memset(self.gen, 0);
            self.epoch = 1;
        }
        return self.epoch;
    }

    pub inline fn intern(self: *DedupTable, epoch: u32, key: u32, count: *u32, cap: usize) error{TooManyMisses}!InternResult {
        std.debug.assert(epoch != 0);
        const mask = self.mask;
        var slot = (key *% 0x9E37_79B1) & mask;
        while (true) {
            if (self.gen[slot] != epoch) {
                if (count.* >= cap) return error.TooManyMisses;
                const assigned = count.*;
                self.gen[slot] = epoch;
                self.keys[slot] = key;
                self.vals[slot] = assigned;
                count.* = assigned + 1;
                return .{ .idx = assigned, .inserted = true };
            }
            if (self.keys[slot] == key) {
                return .{ .idx = self.vals[slot], .inserted = false };
            }
            slot = (slot + 1) & mask;
        }
    }
};

/// Generation-stamped open-addressing hash set for O(1)-reset membership tests (heap-backed).
pub const EpochSet = struct {
    keys: []u32,
    gen: []u32,
    mask: u32,
    epoch: u32 = 0,

    pub fn init(gpa: std.mem.Allocator, min_entries: usize) !EpochSet {
        var ht_cap: usize = 64;
        while (ht_cap < min_entries * 2) ht_cap *= 2;
        const keys = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(keys);
        const gen = try gpa.alloc(u32, ht_cap);
        errdefer gpa.free(gen);
        @memset(gen, 0);
        return .{ .keys = keys, .gen = gen, .mask = @intCast(ht_cap - 1) };
    }

    pub fn deinit(self: *EpochSet, gpa: std.mem.Allocator) void {
        gpa.free(self.keys);
        gpa.free(self.gen);
        self.* = undefined;
    }

    pub inline fn nextEpoch(self: *EpochSet) u32 {
        self.epoch +%= 1;
        if (self.epoch == 0) {
            @memset(self.gen, 0);
            self.epoch = 1;
        }
        return self.epoch;
    }

    pub inline fn insert(self: *EpochSet, epoch: u32, key: u32) void {
        std.debug.assert(epoch != 0);
        const mask = self.mask;
        var slot = (key *% 0x9E37_79B1) & mask;
        while (self.gen[slot] == epoch and self.keys[slot] != key) {
            slot = (slot + 1) & mask;
        }
        self.gen[slot] = epoch;
        self.keys[slot] = key;
    }

    pub inline fn contains(self: *const EpochSet, epoch: u32, key: u32) bool {
        if (epoch == 0) return false;
        const mask = self.mask;
        var slot = (key *% 0x9E37_79B1) & mask;
        while (self.gen[slot] == epoch) {
            if (self.keys[slot] == key) return true;
            slot = (slot + 1) & mask;
        }
        return false;
    }
};

/// Mutex-guarded deferred tail seal queue that waits until `ev_gpu_step >= ready_seq` before
/// exposing GPU-written slabs to the manager's evictor/flusher.
pub fn DeferredSealQueueOf(comptime cap: usize) type {
    return struct {
        const Self = @This();
        mu: std.Io.Mutex = .init,
        items: [cap]DeferredSeal = @splat(.{}),
        len: usize = 0,
        count: std.atomic.Value(usize) = .init(0),

        pub fn pushOrTry(self: *Self, entry: DeferredSeal) bool {
            const io_ = runtimeIo();
            self.mu.lockUncancelable(io_);
            defer self.mu.unlock(io_);
            if (self.len < cap) {
                self.items[self.len] = entry;
                self.len += 1;
                self.count.store(self.len, .release);
                return true;
            }
            return false;
        }

        pub fn hasForSlot(self: *Self, req_slot: u8) bool {
            if (self.count.load(.acquire) == 0) return false;
            const io_ = runtimeIo();
            self.mu.lockUncancelable(io_);
            defer self.mu.unlock(io_);
            for (self.items[0..self.len]) |ds| {
                if (ds.req_slot == req_slot) return true;
            }
            return false;
        }

        pub fn hasForLayerFrom(self: *Self, req_slot: u8, layer_ord: u8, from_page: u32) bool {
            if (self.count.load(.acquire) == 0) return false;
            const io_ = runtimeIo();
            self.mu.lockUncancelable(io_);
            defer self.mu.unlock(io_);
            for (self.items[0..self.len]) |ds| {
                if (ds.req_slot == req_slot and ds.layer_ord == layer_ord and ds.page_id >= from_page) return true;
            }
            return false;
        }

        pub fn drainReady(self: *Self, manager: *kv_offload_mod.Manager, observed_seq: u64) void {
            if (self.count.load(.acquire) == 0) return;
            const io_ = runtimeIo();
            var to_seal: [32]SlabId = undefined;
            while (true) {
                var n: usize = 0;
                self.mu.lockUncancelable(io_);
                var i: usize = 0;
                while (i < self.len and n < to_seal.len) {
                    if (self.items[i].ready_seq <= observed_seq) {
                        to_seal[n] = self.items[i].slab;
                        n += 1;
                        self.len -= 1;
                        self.items[i] = self.items[self.len];
                    } else {
                        i += 1;
                    }
                }
                self.count.store(self.len, .release);
                self.mu.unlock(io_);
                if (n == 0) break;
                for (to_seal[0..n]) |id| manager.sealTail(id);
            }
        }

        pub fn flushForSlotFiltered(
            self: *Self,
            manager: *kv_offload_mod.Manager,
            req_slot: u8,
            layer_filter: ?u8,
            drop_from_page: ?u32,
            release_all: bool,
        ) void {
            if (self.count.load(.acquire) == 0) return;
            const io_ = runtimeIo();
            var batch: [32]DeferredSeal = undefined;
            while (true) {
                var n: usize = 0;
                self.mu.lockUncancelable(io_);
                var i: usize = 0;
                while (i < self.len and n < batch.len) {
                    const match_layer = if (layer_filter) |lf| self.items[i].layer_ord == lf else true;
                    if (self.items[i].req_slot == req_slot and match_layer) {
                        batch[n] = self.items[i];
                        n += 1;
                        self.len -= 1;
                        self.items[i] = self.items[self.len];
                    } else {
                        i += 1;
                    }
                }
                self.count.store(self.len, .release);
                self.mu.unlock(io_);
                if (n == 0) break;
                for (batch[0..n]) |ds| {
                    const drop = release_all or (if (drop_from_page) |p| ds.page_id >= p else false);
                    if (drop) manager.releaseTail(ds.slab) else manager.sealTail(ds.slab);
                }
            }
        }

        pub fn flushForSlot(
            self: *Self,
            manager: *kv_offload_mod.Manager,
            req_slot: u8,
            drop_from_page: ?u32,
            release_all: bool,
        ) void {
            self.flushForSlotFiltered(manager, req_slot, null, drop_from_page, release_all);
        }

        pub fn flushAll(self: *Self, manager: *kv_offload_mod.Manager) void {
            if (self.count.load(.acquire) == 0) return;
            const io_ = runtimeIo();
            var batch: [32]DeferredSeal = undefined;
            while (true) {
                var n: usize = 0;
                self.mu.lockUncancelable(io_);
                while (self.len > 0 and n < batch.len) {
                    self.len -= 1;
                    batch[n] = self.items[self.len];
                    n += 1;
                }
                self.count.store(self.len, .release);
                self.mu.unlock(io_);
                if (n == 0) break;
                for (batch[0..n]) |ds| manager.sealTail(ds.slab);
            }
        }

        /// Enqueues a deferred seal or seals immediately if `ev_gpu_step >= ready_seq`; if the
        /// bounded queue is full, drains ready entries first and only waits on GPU as a fallback.
        pub fn deferSeal(
            self: *Self,
            manager: *kv_offload_mod.Manager,
            ev_gpu_step: api.SharedEvent,
            next_seq: *u64,
            next_seq_atomic: *std.atomic.Value(u64),
            poisoned: *const std.atomic.Value(bool),
            entry: DeferredSeal,
        ) void {
            if (entry.ready_seq == 0 or ev_gpu_step.signaledValue() >= entry.ready_seq) {
                manager.sealTail(entry.slab);
                return;
            }
            if (self.pushOrTry(entry)) return;
            self.drainReady(manager, ev_gpu_step.signaledValue());
            if (self.pushOrTry(entry)) return;
            if (entry.ready_seq > next_seq.*) {
                next_seq.* = entry.ready_seq;
                next_seq_atomic.store(entry.ready_seq, .release);
                api.encodeExternalSignal(ev_gpu_step, entry.ready_seq) catch {};
            }
            _ = ev_gpu_step.waitHybrid(entry.ready_seq, api.SharedEvent.default_spin_us, 5000, poisoned);
            self.drainReady(manager, ev_gpu_step.signaledValue());
            manager.sealTail(entry.slab);
        }
    };
}

pub const DeferredSealQueue = DeferredSealQueueOf(max_deferred_seals);

/// Bounded ring queue + completion watermark coordinating the main GPU encoder thread and the CPU
/// Split-CB listener/resolver worker thread.
pub fn JobQueue(comptime Job: type) type {
    return struct {
        const Self = @This();
        mu: std.Io.Mutex = .init,
        cv: std.Io.Condition = .init,
        buf: [job_queue_cap]Job = @splat(.{}),
        head: usize = 0,
        tail: usize = 0,
        len: usize = 0,
        done_seq: u64 = 0,
        stop: bool = false,
        worker_busy: std.atomic.Value(bool) = .init(false),

        pub fn enqueue(self: *Self, poisoned: *const std.atomic.Value(bool), job: Job) !void {
            const io_ = runtimeIo();
            self.mu.lockUncancelable(io_);
            defer self.mu.unlock(io_);
            while (self.len == job_queue_cap) {
                if (self.stop or poisoned.load(.acquire)) return error.Poisoned;
                self.cv.wait(io_, &self.mu) catch {};
            }
            self.buf[self.tail] = job;
            self.tail = (self.tail + 1) % job_queue_cap;
            self.len += 1;
            self.cv.broadcast(io_);
        }

        pub fn popOrStop(self: *Self) ?Job {
            const io_ = runtimeIo();
            self.mu.lockUncancelable(io_);
            while (self.len == 0 and !self.stop) {
                self.cv.wait(io_, &self.mu) catch {};
            }
            if (self.stop) {
                self.mu.unlock(io_);
                return null;
            }
            const job = self.buf[self.head];
            self.head = (self.head + 1) % job_queue_cap;
            self.len -= 1;
            self.worker_busy.store(true, .release);
            self.cv.broadcast(io_);
            self.mu.unlock(io_);
            return job;
        }

        pub fn waitDone(self: *Self, seq: u64, poisoned: *const std.atomic.Value(bool)) void {
            const io_ = runtimeIo();
            self.mu.lockUncancelable(io_);
            defer self.mu.unlock(io_);
            while (self.done_seq < seq and !self.stop and !poisoned.load(.acquire)) {
                self.cv.waitTimeout(io_, &self.mu, .{ .duration = .{
                    .raw = .fromNanoseconds(50 * std.time.ns_per_ms),
                    .clock = .awake,
                } }) catch {};
            }
        }

        pub fn signalStop(self: *Self) void {
            const io_ = runtimeIo();
            self.mu.lockUncancelable(io_);
            self.stop = true;
            self.cv.broadcast(io_);
            self.mu.unlock(io_);
        }
    };
}

pub const SlabPoolView = struct {
    arr: api.Arr,
    owned: bool,
    pub fn deinit(self: SlabPoolView) void {
        if (self.owned) api.free(self.arr);
    }
};

fn shapeElems(shape: []const c_int) error{TensorShape}!usize {
    var total: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.TensorShape;
        total = std.math.mul(usize, total, @intCast(d)) catch return error.TensorShape;
    }
    return total;
}

/// Stages an `int32` GPU tensor into persistent `.mapped` external slab `ext` at `byte_off`
/// (freeing the ephemeral wrapper immediately -> zero `PlanEscape`) and returns the CPU address.
/// Validates `src.ctx != null` and `api.size(src) == expected_elems` (using `api.getShape` so both
/// Cooler and MLX-boundary arrays are accepted without tripping `core.of` assertions, and oversized
/// sources can never overwrite an adjacent window/sub-request slice).
pub fn stageInt32(ext: *api.ExternalSlab, byte_off: usize, expected_elems: usize, src: api.Arr) !usize {
    if (src.ctx == null) return error.TensorNull;
    if (api.size(src) != expected_elems) return error.TensorShape;
    const dst = try api.wrapExternalSlab(ext, byte_off, api.getShape(src), .int32);
    defer api.free(dst);
    try api.copyInto(dst, src);
    return @intFromPtr(ext.ptr) + byte_off;
}

/// Owns the six shared GPU-visible `MTLStorageModeShared` slabs common to every slab-paged
/// offload runtime: `slab_pool`, `page_lut`, decode/verify `phys` + `topk_stage` rings, and
/// single-slot `prefill_phys` + `prefill_topk_stage` buffers.
pub const SlabPool = struct {
    slab_pool_ext: *api.ExternalSlab,
    slab_pool_arr: api.Arr,
    page_lut_ext: *api.ExternalSlab,
    page_lut_arr: api.Arr,
    phys_ext: *api.ExternalSlab,
    topk_stage_ext: *api.ExternalSlab,
    prefill_phys_ext: *api.ExternalSlab,
    prefill_topk_stage_ext: *api.ExternalSlab,
    n_slabs: u32,
    page_bytes: u32,
    n_layers: u32,
    lut_stride: u32,
    phys_per_window: u32,
    prefill_phys_cap: u32,

    pub fn init(
        n_slabs: u32,
        page_bytes: u32,
        max_slots: u8,
        n_layers: u32,
        lut_stride: u32,
        phys_per_window: u32,
        prefill_phys_cap: u32,
    ) !SlabPool {
        const pool_bytes: usize = @as(usize, n_slabs) * @as(usize, page_bytes);
        const slab_pool_ext = try api.allocExternalSlab(pool_bytes);
        errdefer api.freeExternalSlab(slab_pool_ext);
        const slab_pool_arr = try api.wrapExternalSlab(
            slab_pool_ext,
            0,
            &.{ @intCast(n_slabs), @intCast(page_bytes) },
            .uint8,
        );
        errdefer api.free(slab_pool_arr);

        const lut_elems: usize = @as(usize, max_slots) * @as(usize, n_layers) * @as(usize, lut_stride);
        const lut_bytes: usize = @max(lut_elems * @sizeOf(i32), 4096);
        const page_lut_ext = try api.allocExternalSlab(lut_bytes);
        errdefer api.freeExternalSlab(page_lut_ext);
        @memset(page_lut_ext.bytes(), 0xFF);
        const page_lut_arr = try api.wrapExternalSlab(page_lut_ext, 0, &.{@intCast(lut_elems)}, .int32);
        errdefer api.free(page_lut_arr);

        const phys_bytes: usize = @max(@as(usize, W_INFLIGHT) * @as(usize, phys_per_window) * @sizeOf(i32), 4096);
        const phys_ext = try api.allocExternalSlab(phys_bytes);
        errdefer api.freeExternalSlab(phys_ext);
        @memset(phys_ext.bytes(), 0xFF);

        const topk_stage_ext = try api.allocExternalSlab(phys_bytes);
        errdefer api.freeExternalSlab(topk_stage_ext);
        @memset(topk_stage_ext.bytes(), 0xFF);

        const prefill_bytes: usize = @max(@as(usize, prefill_phys_cap) * @sizeOf(i32), 4096);
        const prefill_phys_ext = try api.allocExternalSlab(prefill_bytes);
        errdefer api.freeExternalSlab(prefill_phys_ext);
        @memset(prefill_phys_ext.bytes(), 0xFF);

        const prefill_topk_stage_ext = try api.allocExternalSlab(prefill_bytes);
        errdefer api.freeExternalSlab(prefill_topk_stage_ext);
        @memset(prefill_topk_stage_ext.bytes(), 0xFF);

        return .{
            .slab_pool_ext = slab_pool_ext,
            .slab_pool_arr = slab_pool_arr,
            .page_lut_ext = page_lut_ext,
            .page_lut_arr = page_lut_arr,
            .phys_ext = phys_ext,
            .topk_stage_ext = topk_stage_ext,
            .prefill_phys_ext = prefill_phys_ext,
            .prefill_topk_stage_ext = prefill_topk_stage_ext,
            .n_slabs = n_slabs,
            .page_bytes = page_bytes,
            .n_layers = n_layers,
            .lut_stride = lut_stride,
            .phys_per_window = phys_per_window,
            .prefill_phys_cap = prefill_phys_cap,
        };
    }

    pub fn deinit(self: *SlabPool, comptime sync: bool) void {
        api.free(self.slab_pool_arr);
        api.free(self.page_lut_arr);
        const freeExt = if (sync) api.freeExternalSlab else api.freeExternalSlabNoSync;
        freeExt(self.prefill_topk_stage_ext);
        freeExt(self.prefill_phys_ext);
        freeExt(self.topk_stage_ext);
        freeExt(self.phys_ext);
        freeExt(self.page_lut_ext);
        freeExt(self.slab_pool_ext);
    }

    /// Returns `self.slab_pool_arr` on live dispatches, or an ephemeral `wrapExternalSlab`
    /// wrapper during `plan.Mode.dry` so dry `bindOut` never taints the persistent `Store`.
    pub fn slabPoolForDispatch(self: *const SlabPool) !SlabPoolView {
        if (api.core_mod.dryOn()) {
            const arr = try api.wrapExternalSlab(
                self.slab_pool_ext,
                0,
                &.{ @intCast(self.n_slabs), @intCast(self.page_bytes) },
                .uint8,
            );
            return .{ .arr = arr, .owned = true };
        }
        return .{ .arr = self.slab_pool_arr, .owned = false };
    }

    pub fn pageLutSlice(self: *const SlabPool, req_slot: u8, layer_ord: u8) []i32 {
        const all: [*]i32 = @ptrCast(@alignCast(self.page_lut_ext.ptr));
        const pair: usize = @as(usize, req_slot) * @as(usize, self.n_layers) + layer_ord;
        const base: usize = pair * @as(usize, self.lut_stride);
        return all[base..][0..self.lut_stride];
    }

    pub fn pageLutForDispatch(self: *const SlabPool, req_slot: u8, layer_ord: u8) !SlabPoolView {
        const pair: usize = @as(usize, req_slot) * @as(usize, self.n_layers) + layer_ord;
        const byte_off: usize = pair * @as(usize, self.lut_stride) * @sizeOf(i32);
        const arr = try api.wrapExternalSlab(
            self.page_lut_ext,
            byte_off,
            &.{@intCast(self.lut_stride)},
            .int32,
        );
        return .{ .arr = arr, .owned = true };
    }

    pub fn physBasePtr(self: *const SlabPool, use_prefill: bool, win_idx: u32) [*]i32 {
        if (use_prefill) return @ptrCast(@alignCast(self.prefill_phys_ext.ptr));
        const all: [*]i32 = @ptrCast(@alignCast(self.phys_ext.ptr));
        return all + @as(usize, win_idx) * @as(usize, self.phys_per_window);
    }

    pub const StagedTopk = struct {
        topk_ptr: usize,
        phys: api.Arr,
    };

    /// Copies `picks` into the persistent `.mapped` staging slab at `byte_off` and wraps the
    /// corresponding output `phys` view BEFORE ring commit / `next_seq` bump (zero `PlanEscape`).
    pub fn stageTopkAndWrapPhysAt(
        self: *const SlabPool,
        use_prefill: bool,
        byte_off: usize,
        dst_shape: []const c_int,
        picks: api.Arr,
    ) !StagedTopk {
        const stage_ext = if (use_prefill) self.prefill_topk_stage_ext else self.topk_stage_ext;
        const phys_ext = if (use_prefill) self.prefill_phys_ext else self.phys_ext;
        const dst_elems = try shapeElems(dst_shape);
        const topk_ptr = try stageInt32(stage_ext, byte_off, dst_elems, picks);
        const phys = try api.wrapExternalSlab(phys_ext, byte_off, dst_shape, .int32);
        return .{ .topk_ptr = topk_ptr, .phys = phys };
    }

    pub fn stageTopkAndWrapPhys(
        self: *const SlabPool,
        use_prefill: bool,
        win_idx: u32,
        shape: []const c_int,
        picks: api.Arr,
    ) !StagedTopk {
        const byte_off: usize = if (use_prefill) 0 else @as(usize, win_idx) * @as(usize, self.phys_per_window) * @sizeOf(i32);
        return self.stageTopkAndWrapPhysAt(use_prefill, byte_off, shape, picks);
    }
};

pub const SyncBundle = struct {
    manager: *kv_offload_mod.Manager,
    ev_gpu_step: api.SharedEvent,
    ev_cpu_ready: api.SharedEvent,
    listener: api.SharedEventListener,

    pub fn init(gpa: std.mem.Allocator, mgr_opts: kv_offload_mod.Options) !SyncBundle {
        const manager = try kv_offload_mod.Manager.create(gpa, mgr_opts);
        errdefer manager.destroy();
        const ev_gpu_step = try api.newSharedEvent();
        errdefer ev_gpu_step.release();
        const ev_cpu_ready = try api.newSharedEvent();
        errdefer ev_cpu_ready.release();
        const listener = try api.SharedEventListener.init();
        return .{
            .manager = manager,
            .ev_gpu_step = ev_gpu_step,
            .ev_cpu_ready = ev_cpu_ready,
            .listener = listener,
        };
    }

    pub fn deinit(self: *SyncBundle) void {
        self.listener.deinit();
        self.ev_cpu_ready.release();
        self.ev_gpu_step.release();
        self.manager.destroy();
    }
};

/// Hydrates a single boundary page into a freshly allocated temporary buffer (zero `@memcpy` alias
/// with any tail slab); returns `null` when the page is absent from both RAM pool and SSD.
pub fn hydrateBoundaryBuf(
    gpa: std.mem.Allocator,
    manager: *kv_offload_mod.Manager,
    req_slot: u8,
    layer_ord: u8,
    page_id: u32,
) !?[]u8 {
    const tmp = try gpa.alloc(u8, manager.pageBytes());
    const h = manager.hydrateBoundary(req_slot, layer_ord, page_id, tmp) catch |e| {
        gpa.free(tmp);
        return e;
    };
    if (h == .absent) {
        gpa.free(tmp);
        return null;
    }
    return tmp;
}

/// Allocates a pinned tail slab for `(req_slot, layer_ord, page_id)` and copies `buf` into it.
pub fn allocTailFromBuf(
    manager: *kv_offload_mod.Manager,
    req_slot: u8,
    layer_ord: u8,
    page_id: u32,
    buf: []const u8,
) !SlabId {
    const slab = try manager.allocTail(req_slot, layer_ord, page_id);
    @memcpy(manager.poolPtr().slabBytes(slab), buf);
    return slab;
}

/// Hydrates a partial boundary page into a freshly allocated tail slab (zero alias: hydrates into a
/// temporary buffer BEFORE `allocTail`). Returns `null` if the page is absent.
pub fn hydrateBoundaryToSlab(
    gpa: std.mem.Allocator,
    manager: *kv_offload_mod.Manager,
    req_slot: u8,
    layer_ord: u8,
    page_id: u32,
) !?SlabId {
    const tmp = (try hydrateBoundaryBuf(gpa, manager, req_slot, layer_ord, page_id)) orelse return null;
    defer gpa.free(tmp);
    return try allocTailFromBuf(manager, req_slot, layer_ord, page_id, tmp);
}

/// Promotes recent prefill-tail pages for a single offloaded layer within the pool warmup cap.
pub fn warmLayerTail(
    pool: *kv_offload_mod.pool.Pool,
    req_slot: u8,
    req_gen: u32,
    layer_ord: u8,
    n_layers: u32,
    n_slabs: u32,
    active_slots: u32,
    total_pages: u32,
) u32 {
    if (total_pages == 0) return 0;
    const plan_tail = kv_offload_mod.warmup.tailPlan(total_pages, n_layers, n_slabs, active_slots);
    if (plan_tail.pages_per_layer == 0) return 0;
    var warmer = kv_offload_mod.warmup.Warmer.init(pool, active_slots);
    return warmer.warmLayer(req_slot, req_gen, layer_ord, plan_tail);
}

/// Appends and commits a batch of pages to a `.kvp` snapshot delta.
pub fn flushKvpWriteBatch(
    delta: anytype,
    slices: []const []const u8,
    crcs: []u32,
    batch_l: []const u32,
    batch_pg: []const u32,
) !void {
    if (slices.len == 0) return;
    const wres = try delta.appendPages(slices, crcs, true);
    if (wres.written != slices.len) return error.IoFailed;
    for (0..slices.len) |k| delta.commit(batch_l[k], batch_pg[k], wres.first_file_idx + @as(u32, @intCast(k)), crcs[k]);
}

/// Executes a parallel `preadBatch` and verifies CRC32C by `req.tag` (preserving correspondence
/// across `preadBatch`'s in-place `(fd, offset)` sort).
pub fn flushKvpReadBatch(
    manager: *kv_offload_mod.Manager,
    reqs: []kv_offload_mod.io_engine.ReadReq,
    req_crcs: []const u32,
) !void {
    if (reqs.len == 0) return;
    if (manager.preadBatch(reqs, .p0) != .ok) return error.IoFailed;
    if (manager.verifyReads()) {
        for (reqs) |req| {
            if (kv_offload_mod.store.crc32c(req.dst) != req_crcs[req.tag]) return error.BadChecksum;
        }
    }
}

/// Writes `n_pages[0..n_layers]` into a sealed `e<entry_id>.kvp` + `e<entry_id>.kvi` sidecar in
/// `kvp_dir` using a safe out-of-range delta slot (`maxInt(u8)`) so it never collides with live
/// slot files when `kvp_dir` coincides with the offload store.
pub fn kvpSnapshotPages(
    gpa: std.mem.Allocator,
    gov: *governor_mod.Governor,
    kvp_dir: []const u8,
    entry_id: u64,
    page_bytes: u32,
    n_layers: u32,
    n_pages: []const u32,
    max_pages_snap: u32,
    read_ctx: anytype,
    comptime read_page_fn: fn (@TypeOf(read_ctx), u8, u32, []u8) anyerror!void,
) !void {
    try io_util.makeDirPath(runtimeIo(), kvp_dir);
    var snap_store = try kv_offload_mod.store.Store.openAtDir(gpa, kvp_dir, .{
        .page_bytes = page_bytes,
        .layers = n_layers,
        .max_pages = max_pages_snap,
        .gov = gov,
        .verify_reads = false,
        .live_instance_id = kv_offload_mod.store.nextLiveInstanceId(),
    });
    defer snap_store.close();

    const snap_gen: u32 = @truncate(entry_id +% 1);
    const delta = try snap_store.createDelta(std.math.maxInt(u8), if (snap_gen == 0) 1 else snap_gen, null, 0);
    var sealed = false;
    errdefer if (!sealed) delta.abandon();

    const pb: usize = page_bytes;
    const batch_cap: usize = 16;
    const scratch = try gpa.alloc(u8, batch_cap * pb);
    defer gpa.free(scratch);
    var slices: [batch_cap][]const u8 = undefined;
    var crcs: [batch_cap]u32 = undefined;
    var batch_l: [batch_cap]u32 = undefined;
    var batch_pg: [batch_cap]u32 = undefined;
    var n_batch: usize = 0;

    for (0..@as(usize, n_layers)) |ord| {
        const ord8: u8 = @intCast(ord);
        var pg: u32 = 0;
        while (pg < n_pages[ord]) : (pg += 1) {
            const dst_slice = scratch[n_batch * pb ..][0..pb];
            try read_page_fn(read_ctx, ord8, pg, dst_slice);
            slices[n_batch] = dst_slice;
            batch_l[n_batch] = @intCast(ord);
            batch_pg[n_batch] = pg;
            n_batch += 1;
            if (n_batch == batch_cap) {
                try flushKvpWriteBatch(delta, slices[0..n_batch], crcs[0..n_batch], batch_l[0..n_batch], batch_pg[0..n_batch]);
                n_batch = 0;
            }
        }
    }
    try flushKvpWriteBatch(delta, slices[0..n_batch], crcs[0..n_batch], batch_l[0..n_batch], batch_pg[0..n_batch]);
    _ = try delta.seal(entry_id);
    sealed = true;
    delta.destroy();
}

pub fn KvpBaseValidation(comptime max_layers: usize) type {
    return struct {
        base: *kv_offload_mod.store.Base,
        n_pages: [max_layers]u32 = @splat(0),
        total_pages: usize = 0,
        max_page_id: u32 = 0,
    };
}

/// Opens a sealed `.kvp` base, checks geometry (`page_bytes`, `n_layers`), and validates that every
/// required logical page for `layer_rows[0..n_layers]` is present in the `.kvi` index.
pub fn openAndValidateKvpBase(
    comptime max_layers: usize,
    gpa: std.mem.Allocator,
    kvp_dir: []const u8,
    entry_id: u64,
    page_bytes: u32,
    n_layers: u32,
    layer_rows: []const usize,
    rps_ctx: anytype,
    comptime rows_per_slab_fn: fn (@TypeOf(rps_ctx), u8) usize,
) !KvpBaseValidation(max_layers) {
    const base = try kv_offload_mod.store.Store.openBaseAtDir(gpa, kvp_dir, entry_id);
    errdefer base.close();
    if (base.pageBytes() != page_bytes or base.layersCount() != n_layers) return error.InvalidGeometry;

    var out: KvpBaseValidation(max_layers) = .{ .base = base };
    for (0..@as(usize, n_layers)) |ord| {
        const rows = layer_rows[ord];
        if (rows == 0) continue;
        const rps = rows_per_slab_fn(rps_ctx, @intCast(ord));
        const np: u32 = @intCast((rows + rps - 1) / rps);
        var pg: u32 = 0;
        while (pg < np) : (pg += 1) {
            if (base.locate(@intCast(ord), pg) == null) return error.PageNotOnDisk;
        }
        out.n_pages[ord] = np;
        out.total_pages += np;
        if (np > 0) out.max_page_id = @max(out.max_page_id, np - 1);
    }
    return out;
}

/// Streams all pages in `n_pages[0..n_layers]` from `base` directly into freshly allocated pinned
/// tail slabs using 64-way `preadBatch` + tag-indexed CRC32C verification, invoking `on_page_fn`
/// after each `allocTail` so the caller records the slab in `page_lut` / `tails`.
pub fn kvpReadDirectPages(
    manager: *kv_offload_mod.Manager,
    base: *kv_offload_mod.store.Base,
    req_slot: u8,
    n_layers: u32,
    n_pages: []const u32,
    keep_unsealed_tails: u8,
    ctx: anytype,
    comptime on_page_fn: fn (@TypeOf(ctx), u8, u32, SlabId, bool) anyerror!void,
) !void {
    const read_batch_cap: usize = 64;
    var reqs: [read_batch_cap]kv_offload_mod.io_engine.ReadReq = undefined;
    var req_crcs: [read_batch_cap]u32 = undefined;
    var n_req: usize = 0;
    for (0..@as(usize, n_layers)) |ord| {
        const ord8: u8 = @intCast(ord);
        const np = n_pages[ord];
        if (np == 0) continue;
        var pg: u32 = 0;
        while (pg < np) : (pg += 1) {
            const loc = base.locate(@intCast(ord), pg).?;
            const slab = try manager.allocTail(req_slot, ord8, pg);
            try on_page_fn(ctx, ord8, pg, slab, pg + keep_unsealed_tails >= np);
            reqs[n_req] = .{ .fd = loc.fd, .offset = loc.offset, .dst = manager.poolPtr().slabBytes(slab), .tag = @intCast(n_req) };
            req_crcs[n_req] = loc.crc;
            n_req += 1;
            if (n_req == read_batch_cap) {
                try flushKvpReadBatch(manager, reqs[0..n_req], req_crcs[0..n_req]);
                n_req = 0;
            }
        }
    }
    try flushKvpReadBatch(manager, reqs[0..n_req], req_crcs[0..n_req]);
}

pub const EngineConfig = struct {
    max_slots_cap: usize,
    max_layers_cap: usize,
    tail_overflow_err: anyerror,
    worker_err: anyerror,
    fast_tail_truncate: bool = false,
    write_host_keep_all_tails: bool = true,
    write_host_check_transition: bool = true,
    has_prefill_retain_seq: bool = false,
    flush_returns_ok_when_poisoned: bool = false,
};

/// Comptime-parameterized KV offload runtime engine shared across architectures.
/// `Rt` provides `pub const engine_cfg: EngineConfig`, `pub const Job: type`, and the arch hooks
/// `rowsPerSlab`, `resolveJob`, `prefetchNextLayer` (plus optional `shouldInjectPoolExhausted`).
pub fn OffloadEngine(comptime Rt: type) type {
    const cfg: EngineConfig = Rt.engine_cfg;
    const Layer = LayerState(cfg.tail_overflow_err);

    return struct {
        const E = @This();

        pub fn initLayers(gpa: std.mem.Allocator, n_pairs: usize, prev_cap: u32) ![]Layer {
            const layers = try gpa.alloc(Layer, n_pairs);
            errdefer gpa.free(layers);
            for (layers) |*ls| ls.* = .{};
            errdefer for (layers) |*ls| if (ls.prev_pages.len != 0) gpa.free(ls.prev_pages);
            for (layers) |*ls| {
                ls.prev_pages = try gpa.alloc(u32, prev_cap);
                @memset(ls.prev_pages, 0);
            }
            return layers;
        }

        pub fn deinitLayers(gpa: std.mem.Allocator, layers: []Layer) void {
            for (layers) |*ls| if (ls.prev_pages.len != 0) gpa.free(ls.prev_pages);
            gpa.free(layers);
        }

        pub fn activeSlotCount(rt: *const Rt) u32 {
            var n: u32 = 0;
            for (rt.slot_free[0..rt.max_slots]) |free| {
                if (!free) n += 1;
            }
            return @max(n, 1);
        }

        pub fn lutBase(rt: *const Rt, req_slot: u8, layer_ord: u8) usize {
            return ((@as(usize, req_slot) * @as(usize, rt.n_layers)) + layer_ord) * @as(usize, rt.max_pages);
        }

        pub fn lutPtr(rt: *Rt, req_slot: u8, layer_ord: u8, page: u32) *i32 {
            const all: [*]i32 = @ptrCast(@alignCast(rt.slabs.page_lut_ext.ptr));
            return &all[lutBase(rt, req_slot, layer_ord) + page];
        }

        pub fn layerState(rt: *Rt, req_slot: u8, layer_ord: u8) *Layer {
            return &rt.layers[@as(usize, req_slot) * @as(usize, rt.n_layers) + layer_ord];
        }

        pub fn layerStateConst(rt: *const Rt, req_slot: u8, layer_ord: u8) *const Layer {
            return &rt.layers[@as(usize, req_slot) * @as(usize, rt.n_layers) + layer_ord];
        }

        pub fn setKvpPin(rt: *Rt, slot: u8, pin: ?KvpPinGuard) void {
            const previous = rt.kvp_pins[slot];
            rt.kvp_pins[slot] = pin;
            if (previous) |old| old.unpin_fn(old.ctx, old.entry_id);
        }

        pub fn recordDirectHit(rt: *Rt, layer_ord: u8) void {
            _ = rt.ctr.direct_lut_hits.fetchAdd(1, .acq_rel);
            if (timeline.enabled()) {
                const now = timeline.nowNs();
                timeline.recordKvResolve(now, 0, @intCast(layer_ord), true, 0, 0, now);
            }
        }

        // ── Worker Lifecycle & Cooler Hooks ──────────────────────────────────────────────────

        pub fn advanceSeq(rt: *Rt, seq: u64) void {
            rt.next_seq = seq;
            rt.next_seq_atomic.store(seq, .release);
        }

        pub fn signalGpuStep(rt: *Rt) !u64 {
            if (api.core_mod.dryOn()) return 0;
            const seq = rt.next_seq + 1;
            advanceSeq(rt, seq);
            try api.encodeExternalSignal(rt.ev_gpu_step, seq);
            return seq;
        }

        pub fn commitAndSignal(
            rt: *Rt,
            win_slot: ?*kv_offload_mod.window.Slot,
            unpin_seq_override: ?u64,
            job_in: Rt.Job,
        ) !u64 {
            const seq = rt.next_seq + 1;
            if (win_slot) |ws| {
                try rt.manager.ringPtr().commit(ws, seq, unpin_seq_override orelse (seq + 1));
            }
            advanceSeq(rt, seq);
            var job = job_in;
            job.seq = seq;
            try rt.q.enqueue(&rt.poisoned, job);
            try api.encodeExternalSignal(rt.ev_gpu_step, seq);
            return seq;
        }

        pub fn recordPrevPages(rt: *Rt, req_slot: u8, layer_ord: u8, pages: []const u32) void {
            const ls = layerState(rt, req_slot, layer_ord);
            const save_n: u32 = @intCast(@min(pages.len, @as(usize, rt.prev_cap)));
            if (save_n > 0) @memcpy(ls.prev_pages[0..save_n], pages[0..save_n]);
            ls.prev_pages_len = save_n;
        }

        pub fn startWorkerAndHooks(rt: *Rt) !void {
            rt.worker = try std.Thread.spawn(.{}, workerMain, .{rt});
            errdefer stopWorker(rt);
            if (comptime @hasDecl(Rt, "startExtraWorkers")) {
                try rt.startExtraWorkers();
            }
            if (rt.register_cooler_hooks) {
                rt.cooler_hook.register(.{
                    .abort_fn = abortCallback,
                    .reset_fn = resetCallback,
                    .inflight_fn = inflightCallback,
                    .drain_fn = drainCallback,
                    .ctx = rt,
                });
            }
        }

        pub fn stopWorker(rt: *Rt) void {
            if (comptime @hasDecl(Rt, "stopExtraWorkers")) {
                rt.stopExtraWorkers();
            }
            rt.q.signalStop();
            rt.listener.abort();
            if (rt.worker) |th| {
                th.join();
                rt.worker = null;
            }
        }

        /// Stops the worker and releases manager, KVP pins, listener, and shared events.
        /// Caller syncs GPU and unregisters `cooler_hook` beforehand, and frees slabs/scratch after.
        pub fn deinitManagerAndEvents(rt: *Rt) void {
            rt.manager.destroy();
            for (0..rt.max_slots) |slot| setKvpPin(rt, @intCast(slot), null);
            rt.listener.deinit();
            rt.ev_cpu_ready.release();
            rt.ev_gpu_step.release();
        }

        pub fn resetCallback(raw: ?*anyopaque) void {
            const rt: *Rt = @ptrCast(@alignCast(raw.?));
            if (rt.poisoned.load(.acquire)) resetAfterAbort(rt);
        }

        pub fn abortCallback(raw: *anyopaque, failed_seq: u64) void {
            const rt: *Rt = @ptrCast(@alignCast(raw));
            rt.poisoned.store(true, .release);
            _ = rt.ctr.aborts.fetchAdd(1, .acq_rel);
            rt.manager.poison();
            const io_ = runtimeIo();
            rt.q.mu.lockUncancelable(io_);
            const watermark = @max(
                failed_seq,
                rt.next_seq_atomic.load(.acquire),
                rt.ev_gpu_step.signaledValue(),
                rt.ev_cpu_ready.signaledValue(),
            );
            const target_ready = watermark + 65536;
            if (target_ready > rt.ev_cpu_ready.signaledValue()) {
                rt.ev_cpu_ready.setSignaledValue(target_ready);
            }
            rt.listener.abort();
            if (!rt.q.worker_busy.load(.acquire) and rt.q.len == 0) {
                if (comptime @hasDecl(Rt, "onAbortLocked")) rt.onAbortLocked();
                rt.manager.abort();
            }
            rt.q.cv.broadcast(io_);
            rt.q.mu.unlock(io_);
        }

        pub fn inflightCallback(raw: *anyopaque) bool {
            const rt: *Rt = @ptrCast(@alignCast(raw));
            const io_ = runtimeIo();
            rt.q.mu.lockUncancelable(io_);
            defer rt.q.mu.unlock(io_);
            if (rt.q.worker_busy.load(.acquire) or rt.q.len > 0) return true;
            if (comptime @hasDecl(Rt, "hasExtraInflight")) {
                if (rt.hasExtraInflight()) return true;
            }
            return rt.manager.ringPtr().heldPins() > 0;
        }

        pub fn drainCallback(raw: *anyopaque) void {
            const rt: *Rt = @ptrCast(@alignCast(raw));
            flushEpoch(rt) catch {};
        }

        pub fn resetAfterAbort(rt: *Rt) void {
            const io_ = runtimeIo();
            rt.q.mu.lockUncancelable(io_);
            rt.q.head = 0;
            rt.q.tail = 0;
            rt.q.len = 0;
            rt.listener.abort();
            while (rt.q.worker_busy.load(.acquire)) {
                rt.q.cv.waitTimeout(io_, &rt.q.mu, .{ .duration = .{
                    .raw = .fromNanoseconds(50 * std.time.ns_per_ms),
                    .clock = .awake,
                } }) catch {};
            }
            if (comptime @hasDecl(Rt, "onAbortLocked")) rt.onAbortLocked();
            for (0..@as(usize, rt.max_slots)) |slot| {
                rt.seals.flushForSlot(rt.manager, @intCast(slot), null, true);
            }
            rt.manager.abort();
            rt.last_prefill_seq = 0;
            if (comptime cfg.has_prefill_retain_seq) rt.prefill_retain_seq = 0;
            const base_seq = @max(rt.next_seq, rt.ev_gpu_step.signaledValue(), rt.ev_cpu_ready.signaledValue()) + 1;
            advanceSeq(rt, base_seq);
            rt.ev_gpu_step.setSignaledValue(base_seq);
            rt.ev_cpu_ready.setSignaledValue(base_seq);
            rt.worker_errors.store(0, .release);
            rt.manager.ringPtr().reset(base_seq);
            rt.listener.resetAbort();
            rt.poisoned.store(false, .release);
            rt.q.done_seq = base_seq;
            if (comptime @hasDecl(Rt, "onResetAfterAbort")) rt.onResetAfterAbort(base_seq);
            rt.q.mu.unlock(io_);
        }

        pub fn canAccommodateConcurrency(rt: *const Rt, new_conc: u32) bool {
            if (new_conc == 0 or new_conc > cfg.max_slots_cap or new_conc > rt.max_slots) return false;
            return @as(u64, rt.n_slabs) >= rt.geometry.requiredSlabs(new_conc, rt.lru_headroom_slabs);
        }

        pub fn maxAdmittedConcurrency(rt: *const Rt) u32 {
            var admitted: u32 = 0;
            var c: u32 = 1;
            while (c <= rt.max_slots) : (c += 1) {
                if (!canAccommodateConcurrency(rt, c)) break;
                admitted = c;
            }
            return admitted;
        }

        // ── Slot Lifecycle ───────────────────────────────────────────────────────────────────

        pub fn allocSlot(rt: *Rt) !u8 {
            for (0..@as(usize, rt.max_slots)) |i| {
                if (rt.slot_free[i]) {
                    rt.slot_free[i] = false;
                    const slot: u8 = @intCast(i);
                    const gen = rt.next_req_gen;
                    rt.next_req_gen +%= 1;
                    if (rt.next_req_gen == 0) rt.next_req_gen = 1;
                    rt.slot_req_gen[i] = gen;
                    rt.manager.beginRequest(slot, gen, null) catch |e| {
                        rt.slot_free[i] = true;
                        if (!@import("build_options").test_seams) {
                            @import("../log.zig").err("[kv-offload] beginRequest(slot={d}, gen={d}, dir={s}) failed: {s}\n", .{
                                slot, gen, rt.manager.dir() orelse "<none>", @errorName(e),
                            });
                        }
                        return e;
                    };
                    for (0..@as(usize, rt.n_layers)) |k| {
                        const ls = layerState(rt, slot, @intCast(k));
                        ls.used_rows = 0;
                        ls.direct_unsealed_hi = 0;
                        ls.max_sealed_page = 0;
                        ls.active = true;
                        ls.tails = .{};
                        ls.prev_pages_len = 0;
                    }
                    return slot;
                }
            }
            return error.NoSlots;
        }

        fn clearLayerState(rt: *Rt, req_slot: u8, ord: u8, active_after: bool, truncate_mgr: bool) !void {
            releaseDirectUnsealedPages(rt, req_slot, ord, 0, false);
            const ls = layerState(rt, req_slot, ord);
            ls.tails.releaseAll(rt.manager);
            var trunc_err: ?kv_offload_mod.Error = null;
            if (truncate_mgr) {
                _ = rt.manager.truncateLayer(req_slot, ord, 0) catch |e| {
                    trunc_err = e;
                };
            }
            const all_lut: [*]i32 = @ptrCast(@alignCast(rt.slabs.page_lut_ext.ptr));
            @memset(all_lut[lutBase(rt, req_slot, ord)..][0..rt.max_pages], -1);
            ls.used_rows = 0;
            ls.direct_unsealed_hi = 0;
            ls.max_sealed_page = 0;
            ls.active = active_after;
            ls.prev_pages_len = 0;
            if (trunc_err) |e| return e;
        }

        pub fn freeSlot(rt: *Rt, req_slot: u8) void {
            if (req_slot >= rt.max_slots or rt.slot_free[req_slot]) return;
            flushEpoch(rt) catch {};
            rt.seals.flushForSlot(rt.manager, req_slot, null, true);
            for (0..@as(usize, rt.n_layers)) |k| clearLayerState(rt, req_slot, @intCast(k), false, false) catch {};
            _ = rt.manager.endRequest(req_slot, null) catch {};
            setKvpPin(rt, req_slot, null);
            rt.slot_free[req_slot] = true;
        }

        pub fn resetSlot(rt: *Rt, req_slot: u8) !void {
            if (api.core_mod.dryOn()) return;
            if (req_slot >= rt.max_slots) return error.InvalidSlot;
            if (rt.slot_free[req_slot]) {
                for (0..@as(usize, rt.n_layers)) |k| {
                    const ls = layerState(rt, req_slot, @intCast(k));
                    ls.used_rows = 0;
                    ls.direct_unsealed_hi = 0;
                    ls.max_sealed_page = 0;
                    ls.prev_pages_len = 0;
                }
                return;
            }
            flushEpoch(rt) catch {};
            rt.seals.flushForSlot(rt.manager, req_slot, null, true);
            for (0..@as(usize, rt.n_layers)) |k| {
                clearLayerState(rt, req_slot, @intCast(k), true, true) catch {};
            }
            setKvpPin(rt, req_slot, null);
        }

        pub fn resetAllSlots(rt: *Rt) void {
            for (0..@as(usize, rt.max_slots)) |i| {
                if (!rt.slot_free[i]) resetSlot(rt, @intCast(i)) catch {};
            }
        }

        // ── Direct-LUT Helpers & Transition ──────────────────────────────────────────────────

        pub fn releaseDirectUnsealedPages(rt: *Rt, req_slot: u8, layer_ord: u8, from_page: u32, commit_seal: bool) void {
            const ls = layerState(rt, req_slot, layer_ord);
            const all_lut: [*]i32 = @ptrCast(@alignCast(rt.slabs.page_lut_ext.ptr));
            const lut = all_lut[lutBase(rt, req_slot, layer_ord)..][0..rt.max_pages];
            releaseDirectUnsealedSlice(rt.manager, lut, &ls.tails, &ls.direct_unsealed_hi, &ls.max_sealed_page, from_page, commit_seal);
        }

        pub fn ageDirectTails(ls: *Layer, before_page: u32, keep: usize) void {
            root_kv.ageDirectTails(&ls.tails, &ls.direct_unsealed_hi, before_page, keep);
        }

        pub fn minHeadroom(rt: *const Rt) u32 {
            return @max(rt.lru_headroom_slabs, 4) + @as(u32, rt.n_layers) * @as(u32, rt.max_slots);
        }

        pub fn shouldTransition(rt: *Rt) bool {
            if (!rt.direct_lut_enabled) return false;
            if (rt.manager.stats().evictions > 0) return true;
            return rt.manager.stats().free_slabs <= minHeadroom(rt);
        }

        fn sealOldestFullTail(rt: *Rt, ls: *Layer, full_pages: u32) bool {
            var i: usize = 0;
            while (i < ls.tails.len) : (i += 1) {
                if (ls.tails.frames[i].page_id < full_pages) {
                    const removed = ls.tails.orderedRemove(i);
                    rt.manager.sealTail(removed.slab);
                    ls.max_sealed_page = @max(ls.max_sealed_page, removed.page_id + 1);
                    return true;
                }
            }
            return false;
        }

        pub fn transitionDirectToSsd(rt: *Rt) void {
            if (!rt.direct_lut_enabled) return;
            flushEpoch(rt) catch {};
            rt.seals.flushAll(rt.manager);
            const keep: u32 = rt.keep_unsealed_tails;
            const all_lut: [*]i32 = @ptrCast(@alignCast(rt.slabs.page_lut_ext.ptr));
            for (0..@as(usize, rt.max_slots)) |slot| {
                const slot_u8: u8 = @intCast(slot);
                for (0..@as(usize, rt.n_layers)) |k| {
                    const ord: u8 = @intCast(k);
                    const ls = layerState(rt, slot_u8, ord);
                    const lut = lutBase(rt, slot_u8, ord);
                    if (rt.slot_free[slot] or (ls.direct_unsealed_hi == 0 and ls.tails.len == 0)) {
                        @memset(all_lut[lut..][0..rt.max_pages], -1);
                        ls.direct_unsealed_hi = 0;
                        continue;
                    }
                    const orig_hi = ls.direct_unsealed_hi;
                    const rps: usize = rt.rowsPerSlab(ord);
                    const full_pages: u32 = @intCast(ls.used_rows / rps);
                    const rem: usize = ls.used_rows % rps;
                    const used_pages: u32 = full_pages + @intFromBool(rem > 0);
                    ls.tails.dropFrom(rt.manager, all_lut[lut..][0..rt.max_pages], used_pages);
                    const hi: usize = @min(@as(usize, orig_hi), @as(usize, rt.max_pages));
                    var pg: usize = 0;
                    while (pg < hi) : (pg += 1) {
                        const raw_id = all_lut[lut + pg];
                        if (raw_id >= 0 and ls.tails.find(@intCast(pg)) == null) {
                            const sid = SlabId.fromInt(@intCast(raw_id));
                            if (pg < full_pages) {
                                rt.manager.sealTail(sid);
                                ls.max_sealed_page = @max(ls.max_sealed_page, @as(u32, @intCast(pg + 1)));
                            } else if (rem > 0 and pg == full_pages) {
                                if (@as(usize, ls.tails.len) >= max_tail_frames) {
                                    _ = sealOldestFullTail(rt, ls, full_pages);
                                }
                                ls.tails.append(.{ .page_id = @intCast(pg), .slab = sid, .mode = .sealed_file }) catch {
                                    rt.manager.sealTail(sid);
                                    ls.max_sealed_page = @max(ls.max_sealed_page, @as(u32, @intCast(pg + 1)));
                                };
                            } else {
                                rt.manager.releaseTail(sid);
                            }
                        }
                        all_lut[lut + pg] = -1;
                    }
                    const seal_below: u32 = @min(if (used_pages > keep) used_pages - keep else 0, full_pages);
                    var i: usize = 0;
                    while (i < ls.tails.len) {
                        const f = ls.tails.frames[i];
                        if (f.page_id < seal_below) {
                            const removed = ls.tails.orderedRemove(i);
                            rt.manager.sealTail(removed.slab);
                            ls.max_sealed_page = @max(ls.max_sealed_page, removed.page_id + 1);
                        } else {
                            ls.tails.frames[i].mode = .sealed_file;
                            i += 1;
                        }
                    }
                    @memset(all_lut[lut..][0..rt.max_pages], -1);
                    ls.direct_unsealed_hi = 0;
                }
            }
            rt.direct_lut_enabled = false;
            _ = rt.ctr.direct_to_ssd_transitions.fetchAdd(1, .acq_rel);
        }

        pub fn canDirectLut(rt: *const Rt, req_slot: u8, layer_ord: u8, end_row: usize) bool {
            if (!rt.direct_lut_enabled) return false;
            if (req_slot >= rt.max_slots or layer_ord >= rt.n_layers) return false;
            if (end_row == 0) return false;
            const rps = rt.rowsPerSlab(layer_ord);
            const pages = (end_row + rps - 1) / rps;
            if (pages > rt.max_pages) return false;
            const ls = layerStateConst(rt, req_slot, layer_ord);
            return @as(u64, ls.direct_unsealed_hi) >= pages;
        }

        // ── Deferred Seals ───────────────────────────────────────────────────────────────────

        pub fn deferSeal(rt: *Rt, req_slot: u8, layer_ord: u8, page_id: u32, slab: SlabId, ready_seq: u64) void {
            const ls = layerState(rt, req_slot, layer_ord);
            ls.max_sealed_page = @max(ls.max_sealed_page, page_id + 1);
            rt.seals.deferSeal(rt.manager, rt.ev_gpu_step, &rt.next_seq, &rt.next_seq_atomic, &rt.poisoned, .{
                .slab = slab,
                .ready_seq = ready_seq,
                .req_slot = req_slot,
                .layer_ord = layer_ord,
                .page_id = page_id,
            });
        }

        // ── Append Tail Allocation & Sealing ─────────────────────────────────────────────────

        pub fn collectTailPages(
            rt: *Rt,
            req_slot: u8,
            layer_ord: u8,
            start_row: usize,
            n_rows: usize,
            phys_pages_out: *[max_batch_pages]i32,
            n_phys_out: *usize,
            transition_out: *bool,
        ) !usize {
            const rps: usize = rt.rowsPerSlab(layer_ord);
            const start_page: u32 = @intCast(start_row / rps);
            const end_row: usize = start_row + n_rows;
            const end_page: u32 = @intCast((end_row - 1) / rps);
            if (end_page >= rt.max_pages) return error.PageOutOfRange;
            if (shouldTransition(rt)) transitionDirectToSsd(rt);
            const ls = layerState(rt, req_slot, layer_ord);

            // Pre-allocation pressure check: leave Direct-LUT or drain deferred seals BEFORE allocating.
            {
                var need_new: u32 = 0;
                var pp: u32 = start_page;
                while (pp <= end_page) : (pp += 1) {
                    if (ls.tails.find(pp) != null) continue;
                    if (rt.direct_lut_enabled and pp < rt.max_pages and lutPtr(rt, req_slot, layer_ord, pp).* >= 0) continue;
                    need_new += 1;
                }
                const stats_now = rt.manager.stats();
                const active_slots: u64 = @max(@as(u64, activeSlotCount(rt)), 1);
                const window_slabs: u64 = active_slots * @as(u64, rt.geometry.max_unique_pages_per_window) * @as(u64, rt.geometry.max_pinned_windows);
                const headroom: u64 = @as(u64, need_new) + window_slabs + @as(u64, rt.lru_headroom_slabs);
                if (rt.direct_lut_enabled) {
                    if (@as(u64, stats_now.free_slabs) <= headroom) transitionDirectToSsd(rt);
                } else if (rt.seals.count.load(.acquire) > 0 and @as(u64, stats_now.free_slabs) < headroom) {
                    try flushEpoch(rt);
                }
            }

            var n_phys: usize = 0;
            var transition = false;
            var p: u32 = start_page;
            while (p <= end_page) : (p += 1) {
                const split_for_tails = !rt.direct_lut_enabled and @as(usize, ls.tails.len) >= max_tail_frames and ls.tails.find(p) == null and n_phys > 0;
                if (n_phys >= max_batch_pages or split_for_tails) break;
                if (ls.tails.find(p)) |idx| {
                    phys_pages_out[n_phys] = @intCast(ls.tails.frames[idx].slab.raw());
                } else if (rt.direct_lut_enabled and p < rt.max_pages and lutPtr(rt, req_slot, layer_ord, p).* >= 0) {
                    phys_pages_out[n_phys] = lutPtr(rt, req_slot, layer_ord, p).*;
                } else {
                    const injected = comptime @hasDecl(Rt, "shouldInjectPoolExhausted");
                    const alloc_res = if (injected and rt.shouldInjectPoolExhausted(p))
                        error.PoolExhausted
                    else
                        rt.manager.allocTail(req_slot, layer_ord, p);
                    const slab = alloc_res catch |e| blk: {
                        if (e != error.PoolExhausted) return e;
                        if (rt.direct_lut_enabled and n_phys > 0) {
                            transition = true;
                            break;
                        }
                        if (rt.direct_lut_enabled) transitionDirectToSsd(rt);
                        break :blk try rt.manager.allocTail(req_slot, layer_ord, p);
                    };
                    errdefer rt.manager.releaseTail(slab);
                    if (rt.direct_lut_enabled and @as(usize, ls.tails.len) >= max_tail_frames) {
                        const keep_cap = @min(@as(usize, rt.keep_unsealed_tails), max_tail_frames - 1);
                        E.ageDirectTails(ls, start_page, keep_cap);
                        if (@as(usize, ls.tails.len) >= max_tail_frames) E.ageDirectTails(ls, p, keep_cap);
                    }
                    try ls.tails.append(.{
                        .page_id = p,
                        .slab = slab,
                        .mode = if (rt.direct_lut_enabled) .pinned_direct else .sealed_file,
                    });
                    phys_pages_out[n_phys] = @intCast(slab.raw());
                    if (rt.direct_lut_enabled) {
                        lutPtr(rt, req_slot, layer_ord, p).* = @intCast(slab.raw());
                        ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, p + 1);
                    }
                }
                n_phys += 1;
            }
            n_phys_out.* = n_phys;
            transition_out.* = transition;
            return @min(n_phys * rps - start_row % rps, n_rows);
        }

        pub fn finishAppendTails(rt: *Rt, req_slot: u8, layer_ord: u8, end_row: usize) void {
            const ls = layerState(rt, req_slot, layer_ord);
            ls.used_rows = @max(ls.used_rows, end_row);
            if (end_row == 0) return;
            const rps: usize = rt.rowsPerSlab(layer_ord);
            const end_page: u32 = @intCast((end_row - 1) / rps);
            const keep: u32 = rt.keep_unsealed_tails;
            if (rt.direct_lut_enabled) {
                const age_below: u32 = if (end_page + 1 > keep) end_page + 1 - keep else 0;
                E.ageDirectTails(ls, age_below, keep);
                return;
            }
            const seal_below: u32 = if (end_page + 1 > keep) end_page + 1 - keep else 0;
            const ready_seq = rt.next_seq + 1;
            var i: usize = 0;
            while (i < ls.tails.len) {
                const f = ls.tails.frames[i];
                if (f.page_id < seal_below and f.mode == .sealed_file) {
                    const removed = ls.tails.orderedRemove(i);
                    deferSeal(rt, req_slot, layer_ord, removed.page_id, removed.slab, ready_seq);
                } else {
                    i += 1;
                }
            }
        }

        // ── Split-CB Synchronization & Worker Loop ───────────────────────────────────────────

        pub fn waitReady(rt: *Rt, seq: u64) !void {
            if (api.core_mod.dryOn() or seq == 0) return;
            if (rt.poisoned.load(.acquire)) return error.Poisoned;
            _ = rt.ctr.wait_ready_calls.fetchAdd(1, .monotonic);
            const tl_on = timeline.enabled();
            const tl_t0 = if (tl_on) timeline.nowNs() else 0;
            try api.flushEncoderAndWaitEvent(rt.ev_cpu_ready, seq);
            if (tl_on) rt.tl.recordWaitReady(seq, tl_t0);
            if (rt.poisoned.load(.acquire)) return error.Poisoned;
        }

        pub fn flushEpochOnStream(rt: *Rt, s: api.Stream) !void {
            if (api.core_mod.dryOn()) return;
            if (rt.poisoned.load(.acquire)) {
                if (comptime cfg.flush_returns_ok_when_poisoned) {
                    try api.synchronize(s);
                    return;
                }
                api.synchronize(s) catch {};
                return error.Poisoned;
            }
            const seq = rt.next_seq + 1;
            advanceSeq(rt, seq);
            api.encodeExternalSignal(rt.ev_gpu_step, seq) catch |e| {
                abortCallback(rt, seq);
                return e;
            };
            api.synchronize(s) catch |e| {
                abortCallback(rt, seq);
                return e;
            };
            if (!rt.poisoned.load(.acquire)) {
                try rt.q.enqueue(&rt.poisoned, .{ .seq = seq, .drain_only = true });
                rt.q.waitDone(seq, &rt.poisoned);
            }
            if (comptime @hasDecl(Rt, "onFlushEpochDone")) rt.onFlushEpochDone();
            if (timeline.enabled()) timeline.recordKvPoolSnapshot(-1, rt.manager.poolPtr().traceSnap());
            if (rt.poisoned.load(.acquire)) return error.Poisoned;
            if (rt.worker_errors.load(.acquire) != 0) return cfg.worker_err;
        }

        pub fn flushEpoch(rt: *Rt) !void {
            if (comptime @hasDecl(Rt, "flushEpochOverride")) return rt.flushEpochOverride();
            return flushEpochOnStream(rt, api.stream());
        }

        pub fn signalCpuReadyMonotonic(rt: *Rt, seq: u64) void {
            const io_ = runtimeIo();
            rt.q.mu.lockUncancelable(io_);
            defer rt.q.mu.unlock(io_);
            if (seq > rt.ev_cpu_ready.signaledValue()) {
                rt.ev_cpu_ready.setSignaledValue(seq);
            }
        }

        pub fn workerMain(rt: *Rt) void {
            kv_offload_mod.io_engine.setThreadUserInteractiveQos();
            const io_ = runtimeIo();
            while (rt.q.popOrStop()) |job| {
                if (comptime @hasDecl(Rt, "processCustomJob")) {
                    rt.processCustomJob(job);
                } else {
                    processJob(rt, job);
                }
                if (comptime @hasDecl(Rt, "onJobFinished")) rt.onJobFinished(job);
                rt.q.mu.lockUncancelable(io_);
                if (rt.poisoned.load(.acquire)) {
                    if (comptime @hasDecl(Rt, "onAbortLocked")) rt.onAbortLocked();
                    rt.manager.abort();
                }
                if (job.seq > rt.q.done_seq) rt.q.done_seq = job.seq;
                rt.q.worker_busy.store(false, .release);
                rt.q.cv.broadcast(io_);
                rt.q.mu.unlock(io_);
            }
        }

        fn processJob(rt: *Rt, job: Rt.Job) void {
            const outcome = rt.listener.waitHybrid(rt.ev_gpu_step, job.seq, api.SharedEvent.default_spin_us, 10_000);
            if (outcome != .signaled) {
                if (!rt.poisoned.load(.acquire)) _ = rt.worker_errors.fetchAdd(1, .acq_rel);
                signalCpuReadyMonotonic(rt, job.seq);
                return;
            }

            rt.manager.ringPtr().observeGpuStep(job.seq);
            rt.seals.drainReady(rt.manager, job.seq);
            if (job.drain_only) return;

            const tl_on = timeline.enabled();
            const tl_t0 = if (tl_on) timeline.nowNs() else 0;
            var ok = true;
            const fres: kv_offload_mod.FetchResult = rt.resolveJob(job) catch blk: {
                rt.poisoned.store(true, .release);
                rt.manager.poison();
                _ = rt.worker_errors.fetchAdd(1, .acq_rel);
                ok = false;
                break :blk .{};
            };

            signalCpuReadyMonotonic(rt, job.seq);
            if (tl_on) {
                const tl_sig_ts = timeline.nowNs();
                const layer_id: i32 = @intCast(job.layer_ord);
                rt.tl.recordSignal(job.seq, layer_id, tl_sig_ts);
                const dur = if (tl_sig_ts > tl_t0) tl_sig_ts - tl_t0 else 0;
                timeline.recordKvResolve(tl_t0, dur, layer_id, false, fres.hits, fres.misses, tl_sig_ts);
                if (job.layer_ord + 1 == rt.n_layers) {
                    timeline.recordKvPoolSnapshot(layer_id, rt.manager.poolPtr().traceSnap());
                }
            }
            _ = rt.ctr.jobs_resolved.fetchAdd(1, .acq_rel);

            if (!ok or rt.poisoned.load(.acquire) or job.is_prefill) return;

            // Phase-1 host-predictive prefetch (yields immediately while expert reads are active).
            if (rt.gov.expert_active.load(.acquire) > 0) {
                _ = rt.ctr.prefetches_skipped_expert.fetchAdd(1, .acq_rel);
                if (tl_on) timeline.recordKvP1Prefetch(timeline.nowNs(), 0, @intCast(job.layer_ord), 0, 0, rt.manager.devLabel(), "expert_active");
                return;
            }
            const next_ord = rt.prefetchNextLayer(job) orelse return;
            const ls = layerState(rt, job.req_slot, next_ord);
            const prev_n = ls.prev_pages_len;
            if (prev_n == 0) return;
            const n_pred = kv_offload_mod.hostPredict(ls.prev_pages[0..prev_n], job.page_count, rt.predict_scratch);
            if (n_pred == 0) return;
            _ = rt.manager.prefetch(job.req_slot, next_ord, rt.predict_scratch[0..n_pred]) catch return;
            _ = rt.ctr.prefetches_issued.fetchAdd(1, .acq_rel);
        }

        // ── Layer Truncation & Rollback ──────────────────────────────────────────────────────

        fn dropTailsPast(rt: *Rt, ls: *Layer, lut: usize, all_lut: [*]i32, last_page: u32) void {
            ls.tails.dropFrom(rt.manager, all_lut[lut..][0..rt.max_pages], last_page + 1);
        }

        pub fn truncateLayer(rt: *Rt, req_slot: u8, layer_ord: u8, new_rows: usize) !void {
            if (api.core_mod.dryOn()) return;
            if (req_slot >= rt.max_slots or layer_ord >= rt.n_layers) return error.InvalidSlot;
            const ls = layerState(rt, req_slot, layer_ord);
            const rps: usize = rt.rowsPerSlab(layer_ord);
            const lut = lutBase(rt, req_slot, layer_ord);
            const all_lut: [*]i32 = @ptrCast(@alignCast(rt.slabs.page_lut_ext.ptr));

            if (comptime cfg.fast_tail_truncate) {
                const target_pages: u32 = if (new_rows == 0) 0 else @intCast((new_rows + rps - 1) / rps);
                const has_uncommitted_tails = blk: {
                    if (rt.direct_lut_enabled and ls.direct_unsealed_hi > target_pages) break :blk true;
                    for (ls.tails.frames[0..ls.tails.len]) |f| {
                        if (f.page_id >= target_pages) break :blk true;
                    }
                    break :blk false;
                };
                if (new_rows >= ls.used_rows and !has_uncommitted_tails) return;
            }

            if (new_rows == 0) {
                try flushEpoch(rt);
                if (comptime cfg.fast_tail_truncate) {
                    rt.seals.flushForSlotFiltered(rt.manager, req_slot, layer_ord, 0, false);
                } else {
                    rt.seals.flushAll(rt.manager);
                }
                try clearLayerState(rt, req_slot, layer_ord, ls.active, true);
                return;
            }

            const last_page: u32 = @intCast((new_rows - 1) / rps);
            const rem: usize = new_rows % rps;

            if (comptime cfg.fast_tail_truncate) {
                const boundary_in_tail = (rem == 0) or (ls.tails.find(last_page) != null) or
                    (rt.direct_lut_enabled and last_page < rt.max_pages and all_lut[lut + last_page] >= 0);
                if (ls.max_sealed_page <= last_page + 1 and boundary_in_tail and (rem == 0 or ls.max_sealed_page <= last_page)) {
                    var any_released = false;
                    for (ls.tails.frames[0..ls.tails.len]) |f| {
                        if (f.page_id > last_page) {
                            any_released = true;
                            break;
                        }
                    }
                    if (rt.direct_lut_enabled and ls.used_rows > new_rows and rem != 0 and
                        ls.direct_unsealed_hi <= last_page + 1 + rt.keep_unsealed_tails)
                    {
                        ls.used_rows = new_rows;
                        return;
                    }
                    if (any_released or (rt.direct_lut_enabled and ls.direct_unsealed_hi > last_page + 1)) {
                        if (!rt.direct_lut_enabled or rt.next_seq > rt.ev_gpu_step.signaledValue()) {
                            try flushEpoch(rt);
                        } else {
                            try api.synchronize(api.stream());
                        }
                        dropTailsPast(rt, ls, lut, all_lut, last_page);
                        if (rt.direct_lut_enabled) releaseDirectUnsealedPages(rt, req_slot, layer_ord, last_page + 1, false);
                    }
                    ls.used_rows = @min(ls.used_rows, new_rows);
                    return;
                }
            }

            try flushEpoch(rt);
            rt.seals.flushAll(rt.manager);
            dropTailsPast(rt, ls, lut, all_lut, last_page);
            if (rt.direct_lut_enabled) {
                releaseDirectUnsealedPages(rt, req_slot, layer_ord, last_page + 1, false);
                if (rem != 0 and ls.tails.find(last_page) == null and last_page < rt.max_pages) {
                    const raw_id = all_lut[lut + last_page];
                    if (raw_id >= 0) {
                        if (@as(usize, ls.tails.len) >= max_tail_frames) E.ageDirectTails(ls, last_page, max_tail_frames - 1);
                        try ls.tails.append(.{ .page_id = last_page, .slab = SlabId.fromInt(@intCast(raw_id)), .mode = .pinned_direct });
                    }
                }
            }

            const need_hydrate = (rem != 0 and ls.tails.find(last_page) == null);
            const hydrated_buf: ?[]u8 = if (need_hydrate)
                try hydrateBoundaryBuf(rt.gpa, rt.manager, req_slot, layer_ord, last_page)
            else
                null;
            defer if (hydrated_buf) |b| rt.gpa.free(b);

            const trunc_from: u32 = if (need_hydrate) last_page else last_page + 1;
            _ = try rt.manager.truncateLayer(req_slot, layer_ord, trunc_from);
            var pg: u32 = trunc_from;
            while (pg < rt.max_pages) : (pg += 1) all_lut[lut + pg] = -1;
            ls.direct_unsealed_hi = @min(ls.direct_unsealed_hi, trunc_from);
            ls.max_sealed_page = @min(ls.max_sealed_page, trunc_from);

            if (hydrated_buf) |tmp| {
                const slab = try allocTailFromBuf(rt.manager, req_slot, layer_ord, last_page, tmp);
                errdefer rt.manager.releaseTail(slab);
                try ls.tails.append(.{
                    .page_id = last_page,
                    .slab = slab,
                    .mode = if (rt.direct_lut_enabled) .pinned_direct else .sealed_file,
                });
                if (rt.direct_lut_enabled) {
                    all_lut[lut + last_page] = @intCast(slab.raw());
                    ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, last_page + 1);
                }
            }
            ls.used_rows = new_rows;
            ls.prev_pages_len = 0;
        }

        // ── Prefill Tail Warm-Up ─────────────────────────────────────────────────────────────

        pub fn warmPrefillTail(rt: *Rt, req_slot: u8, layer_rows: []const usize) void {
            if (api.core_mod.dryOn() or rt.direct_lut_enabled) return;
            if (req_slot >= rt.max_slots or rt.slot_free[req_slot]) return;
            const active = activeSlotCount(rt);
            var warmer = kv_offload_mod.warmup.Warmer.init(rt.manager.poolPtr(), active);
            if (warmer.budget == 0) return;
            const gen = rt.slot_req_gen[req_slot];
            var touched: u32 = 0;
            for (0..@min(@as(usize, rt.n_layers), layer_rows.len)) |k| {
                const ord: u8 = @intCast(k);
                const pos = layer_rows[k];
                const rps = rt.rowsPerSlab(ord);
                const total_pages: u32 = if (pos == 0) 0 else @intCast((pos + rps - 1) / rps);
                if (total_pages == 0) continue;
                const plan = kv_offload_mod.warmup.tailPlan(total_pages, rt.n_layers, rt.n_slabs, active);
                touched += warmer.warmLayer(req_slot, gen, ord, plan);
                if (warmer.remaining() == 0) break;
            }
            if (touched > 0) _ = rt.ctr.tail_warmups.fetchAdd(1, .acq_rel);
        }

        // ── Host Page Read/Write Helpers ─────────────────────────────────────────────────────

        pub fn readPagesHost(
            rt: *Rt,
            req_slot: u8,
            layer_ord: u8,
            n_rows: usize,
            copy_ctx: anytype,
            comptime copy_fn: fn (@TypeOf(copy_ctx), []const u8, usize, usize) void,
        ) !void {
            if (req_slot >= rt.max_slots or layer_ord >= rt.n_layers) return error.InvalidSlot;
            try flushEpoch(rt);
            rt.seals.flushAll(rt.manager);

            const rps: usize = rt.rowsPerSlab(layer_ord);
            const n_pages: usize = if (n_rows == 0) 0 else (n_rows + rps - 1) / rps;
            if (n_pages > rt.max_pages) return error.PageOutOfRange;
            const ls = layerState(rt, req_slot, layer_ord);

            var page: u32 = 0;
            while (page < n_pages) : (page += 1) {
                var slab_opt: ?SlabId = null;
                var pinned_tail = false;
                if (ls.tails.find(page)) |idx| {
                    slab_opt = ls.tails.frames[idx].slab;
                    pinned_tail = true;
                } else if (rt.direct_lut_enabled and page < rt.max_pages and lutPtr(rt, req_slot, layer_ord, page).* >= 0) {
                    slab_opt = SlabId.fromInt(@intCast(lutPtr(rt, req_slot, layer_ord, page).*));
                    pinned_tail = true;
                }
                var fetched: [1]SlabId = undefined;
                if (slab_opt == null) {
                    _ = try rt.manager.fetch(req_slot, layer_ord, &.{page}, &fetched, null);
                    slab_opt = fetched[0];
                }
                const slab = slab_opt.?;
                const src = rt.manager.poolPtr().slabBytes(slab);
                const row0: usize = @as(usize, page) * rps;
                const rows_here: usize = @min(rps, n_rows - row0);
                copy_fn(copy_ctx, src, row0, rows_here);
                if (!pinned_tail) rt.manager.poolPtr().unpinSlab(slab);
            }
        }

        pub fn writePagesHost(
            rt: *Rt,
            req_slot: u8,
            layer_ord: u8,
            n_rows: usize,
            copy_ctx: anytype,
            comptime copy_fn: fn (@TypeOf(copy_ctx), []u8, usize, usize) void,
        ) !void {
            if (api.core_mod.dryOn()) return;
            if (req_slot >= rt.max_slots or layer_ord >= rt.n_layers) return error.InvalidSlot;
            try truncateLayer(rt, req_slot, layer_ord, 0);
            if (n_rows == 0) return;

            const rps: usize = rt.rowsPerSlab(layer_ord);
            const n_pages: usize = (n_rows + rps - 1) / rps;
            if (n_pages > rt.max_pages) return error.PageOutOfRange;
            const ls = layerState(rt, req_slot, layer_ord);
            const lut = lutBase(rt, req_slot, layer_ord);
            const all_lut: [*]i32 = @ptrCast(@alignCast(rt.slabs.page_lut_ext.ptr));

            var page: u32 = 0;
            while (page < n_pages) : (page += 1) {
                if (comptime cfg.write_host_check_transition) {
                    if (shouldTransition(rt)) transitionDirectToSsd(rt);
                }
                const slab = rt.manager.allocTail(req_slot, layer_ord, page) catch |e| blk: {
                    if (!(comptime cfg.write_host_check_transition) or e != error.PoolExhausted) return e;
                    if (rt.direct_lut_enabled) transitionDirectToSsd(rt);
                    break :blk try rt.manager.allocTail(req_slot, layer_ord, page);
                };
                errdefer rt.manager.releaseTail(slab);
                const dst_bytes = rt.manager.poolPtr().slabBytes(slab);
                @memset(dst_bytes, 0);
                const row0: usize = @as(usize, page) * rps;
                const rows_here: usize = @min(rps, n_rows - row0);
                copy_fn(copy_ctx, dst_bytes, row0, rows_here);
                const keep_direct_tail = page + rt.keep_unsealed_tails >= n_pages;
                const keep_ssd_tail = if (comptime cfg.write_host_keep_all_tails) keep_direct_tail else (page + 1 == n_pages);
                if (rt.direct_lut_enabled) {
                    if (keep_direct_tail) try ls.tails.append(.{ .page_id = page, .slab = slab, .mode = .pinned_direct });
                    all_lut[lut + page] = @intCast(slab.raw());
                    ls.direct_unsealed_hi = @max(ls.direct_unsealed_hi, page + 1);
                } else if (keep_ssd_tail) {
                    try ls.tails.append(.{ .page_id = page, .slab = slab, .mode = .sealed_file });
                } else {
                    rt.manager.sealTail(slab);
                    ls.max_sealed_page = @max(ls.max_sealed_page, page + 1);
                }
                ls.used_rows = row0 + rows_here;
            }
            ls.used_rows = n_rows;
            ls.prev_pages_len = 0;
        }

        // ── Two-FD `.kvp` Sidecar Snapshot & Restore ─────────────────────────────────────────

        pub const flushKvpReadBatch = root_kv.flushKvpReadBatch;

        pub fn snapshotSlotToKvp(
            rt: *Rt,
            req_slot: u8,
            kvp_dir: []const u8,
            entry_id: u64,
            row_counts: []const usize,
        ) !bool {
            if (api.core_mod.dryOn() or req_slot >= rt.max_slots or rt.slot_free[req_slot] or row_counts.len < rt.n_layers) return false;
            try flushEpoch(rt);
            rt.seals.flushAll(rt.manager);

            var n_pages: [cfg.max_layers_cap]u32 = @splat(0);
            var max_pages_snap: u32 = 0;
            for (0..@as(usize, rt.n_layers)) |ord| {
                const ord8: u8 = @intCast(ord);
                const ls = layerState(rt, req_slot, ord8);
                const rows = @min(row_counts[ord], ls.used_rows);
                if (rows > 0) {
                    const rps = rt.rowsPerSlab(ord8);
                    n_pages[ord] = @intCast((rows + rps - 1) / rps);
                    max_pages_snap = @max(max_pages_snap, n_pages[ord]);
                }
            }
            if (max_pages_snap == 0) return false;

            const Ctx = struct { rt: *Rt, req_slot: u8 };
            try kvpSnapshotPages(
                rt.gpa,
                rt.gov,
                kvp_dir,
                entry_id,
                rt.geometry.page_bytes,
                rt.n_layers,
                n_pages[0..rt.n_layers],
                max_pages_snap,
                Ctx{ .rt = rt, .req_slot = req_slot },
                struct {
                    fn readPage(ctx: Ctx, ord8: u8, pg: u32, dst_slice: []u8) anyerror!void {
                        const ls = layerState(ctx.rt, ctx.req_slot, ord8);
                        if (ctx.rt.direct_lut_enabled and pg < ctx.rt.max_pages and lutPtr(ctx.rt, ctx.req_slot, ord8, pg).* >= 0) {
                            @memcpy(dst_slice, ctx.rt.manager.poolPtr().slabBytes(SlabId.fromInt(@intCast(lutPtr(ctx.rt, ctx.req_slot, ord8, pg).*))));
                        } else if (ls.tails.find(pg)) |idx| {
                            @memcpy(dst_slice, ctx.rt.manager.poolPtr().slabBytes(ls.tails.frames[idx].slab));
                        } else {
                            const h = try ctx.rt.manager.hydrateBoundary(ctx.req_slot, ord8, pg, dst_slice);
                            if (h == .absent) return error.PageNotOnDisk;
                        }
                    }
                }.readPage,
            );
            return true;
        }

        /// Restores sealed `e<entry_id>.kvp` + `e<entry_id>.kvi` from `kvp_dir` into `req_slot`.
        /// Returns `true` if a read-only Two-FD base remains attached, or `false` if restored
        /// directly into RAM via Direct-LUT (or empty).
        pub fn restoreSlotFromKvp(
            rt: *Rt,
            req_slot: u8,
            kvp_dir: []const u8,
            entry_id: u64,
            row_counts: []const usize,
        ) !bool {
            if (api.core_mod.dryOn() or req_slot >= rt.max_slots or rt.slot_free[req_slot] or row_counts.len < rt.n_layers) return error.InvalidSlot;
            const val = try openAndValidateKvpBase(
                cfg.max_layers_cap,
                rt.gpa,
                kvp_dir,
                entry_id,
                rt.geometry.page_bytes,
                rt.n_layers,
                row_counts[0..rt.n_layers],
                rt,
                struct {
                    fn rps(r: *Rt, ord: u8) usize {
                        return r.rowsPerSlab(ord);
                    }
                }.rps,
            );
            const base = val.base;
            var base_owned = true;
            errdefer if (base_owned) base.close();

            if (val.total_pages == 0) {
                base.close();
                base_owned = false;
                try resetSlot(rt, req_slot);
                return false;
            }
            if (val.max_page_id >= rt.max_pages) return error.PageOutOfRange;

            try resetSlot(rt, req_slot);

            const direct_fits = rt.direct_lut_enabled and val.max_page_id < rt.max_pages and
                rt.manager.stats().free_slabs > val.total_pages +
                    @max(@as(u64, activeSlotCount(rt)), 1) * @as(u64, rt.geometry.max_unique_pages_per_window) * @as(u64, rt.geometry.max_pinned_windows) +
                    @as(u64, rt.lru_headroom_slabs);
            if (direct_fits) {
                errdefer resetSlot(rt, req_slot) catch {};
                const Ctx = struct { rt: *Rt, req_slot: u8 };
                try kvpReadDirectPages(
                    rt.manager,
                    base,
                    req_slot,
                    rt.n_layers,
                    val.n_pages[0..rt.n_layers],
                    rt.keep_unsealed_tails,
                    Ctx{ .rt = rt, .req_slot = req_slot },
                    struct {
                        fn onPage(ctx: Ctx, ord8: u8, pg: u32, slab: SlabId, keep_tail: bool) anyerror!void {
                            const ls = layerState(ctx.rt, ctx.req_slot, ord8);
                            ls.direct_unsealed_hi = pg + 1;
                            lutPtr(ctx.rt, ctx.req_slot, ord8, pg).* = @intCast(slab.raw());
                            if (keep_tail) try ls.tails.append(.{ .page_id = pg, .slab = slab, .mode = .pinned_direct });
                        }
                    }.onPage,
                );
                for (0..@as(usize, rt.n_layers)) |ord| {
                    if (val.n_pages[ord] == 0) continue;
                    const ls = layerState(rt, req_slot, @intCast(ord));
                    ls.used_rows = row_counts[ord];
                    ls.direct_unsealed_hi = val.n_pages[ord];
                    ls.max_sealed_page = 0;
                    ls.prev_pages_len = 0;
                }
                base.close();
                base_owned = false;
                return false;
            }

            if (rt.direct_lut_enabled) transitionDirectToSsd(rt);
            var layer_limits: [cfg.max_layers_cap]u32 = @splat(0);
            for (0..@as(usize, rt.n_layers)) |ord| {
                const rps: usize = rt.rowsPerSlab(@intCast(ord));
                layer_limits[ord] = @intCast(row_counts[ord] / rps);
            }
            try rt.manager.attachExternalBase(req_slot, base, layer_limits[0..rt.n_layers]);
            base_owned = false;
            errdefer resetSlot(rt, req_slot) catch {};
            for (0..@as(usize, rt.n_layers)) |ord| {
                const ord8: u8 = @intCast(ord);
                const rps: usize = rt.rowsPerSlab(ord8);
                const rows = row_counts[ord];
                const ls = layerState(rt, req_slot, ord8);
                ls.used_rows = rows;
                ls.direct_unsealed_hi = 0;
                ls.max_sealed_page = layer_limits[ord];
                ls.prev_pages_len = 0;
                if (rows > 0 and rows % rps != 0) {
                    const partial_pg: u32 = @intCast(rows / rps);
                    const slab = (try hydrateBoundaryToSlab(rt.gpa, rt.manager, req_slot, ord8, partial_pg)) orelse return error.PageNotOnDisk;
                    errdefer rt.manager.releaseTail(slab);
                    try ls.tails.append(.{ .page_id = partial_pg, .slab = slab, .mode = .sealed_file });
                }
            }
            return true;
        }
    };
}

/// Ensures `governor_mod` is available to callers through `arch/kv_offload.zig`.
pub fn resolveGovernor(opt: ?*governor_mod.Governor) *governor_mod.Governor {
    return opt orelse governor_mod.global();
}

test "arch/kv_offload: every enabled arch defaults to unsupported empty geometry unless it declares kv_offload" {
    const testing = std.testing;
    const unknown: model.ModelConfig = .{ .model_type = "unknown_dense_test" };
    try testing.expect(!supported(&unknown));
    try testing.expectEqual(@as(u16, 0), pageGeometry(&unknown, 16).offloaded_layers);
    for (vtable.all()) |vt| {
        const cfg: model.ModelConfig = .{ .model_type = vt.model_types[0] };
        if (!vt.kv_offload.declared) {
            try testing.expect(!supported(&cfg));
            try testing.expectEqual(types.PageGeometry{}, pageGeometry(&cfg, 8));
            try testing.expectEqual(types.Policy.host_predictive_exact, policyOf(&cfg));
        }
    }
}

test "arch/kv_offload: planOnConfig clears stale plans, ignores off, and leaves unsupported archs inactive" {
    const testing = std.testing;
    var cfg: model.ModelConfig = .{ .model_type = "unknown_dense_test" };
    cfg.kv_offload_active = true;
    cfg.kv_offload_slab_bytes = 123;
    planOnConfig(&cfg, .{ .mode = .off }, 8, 32 << 30, 0);
    try testing.expect(!cfg.kv_offload_active);
    try testing.expectEqual(@as(u64, 0), cfg.kv_offload_slab_bytes);
    planOnConfig(&cfg, .{ .mode = .on }, 8, 32 << 30, 0);
    try testing.expect(!cfg.kv_offload_active);
    try testing.expectEqual(@as(u64, 0), cfg.kv_offload_slab_bytes);
}

test "arch/kv_offload: ssdSpillBill distinguishes RAM-pool Direct-LUT, fitting SSD spill, and disk refusal" {
    const testing = std.testing;
    const GiB: u64 = 1 << 30;
    const g: types.PageGeometry = .{ .page_bytes = 16384, .page_tokens = 12, .offloaded_layers = 10 };
    try testing.expectEqual(@as(u64, 0), g.spillBytesPerRequest(0));
    try testing.expectEqual(@as(u64, 4096 + 10 * 16384), g.spillBytesPerRequest(12));
    try testing.expectEqual(@as(u64, 4096 + 10 * 2 * 16384), g.spillBytesPerRequest(13));

    if (comptime @hasField(meta.Tag, "qwen4")) {
        var cfg: model.ModelConfig = .{
            .model_type = "qwen4_exp",
            .num_hidden_layers = 40,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .full_attention_interval = 4,
            .indexer_compress_ratio = 4,
            .indexer_budget = 2048,
            .max_position_embeddings = 1_048_576,
            .stream_mtp_head = true,
            .kv_offload_active = true,
            .kv_offload_slab_bytes = 1 * GiB,
        };
        const small = ssdSpillBill(&cfg, 8, 16_384, 1, 5 * GiB);
        try testing.expect(small.active);
        try testing.expectEqual(@as(u64, 0), small.live_spill_bytes);
        try testing.expect(small.fits);

        const big_refused = ssdSpillBill(&cfg, 8, 1_000_000, 4, 30 * GiB);
        try testing.expect(!big_refused.fits);
        try testing.expect(big_refused.live_spill_bytes > 50 * GiB and big_refused.live_spill_bytes < 55 * GiB);
        try testing.expectEqual(@as(u64, 26 * GiB), big_refused.avail_bytes.?);
        try testing.expect(big_refused.max_fitting_context > 500_000 and big_refused.max_fitting_context < 525_000);
        const at_max = ssdSpillBill(&cfg, 8, big_refused.max_fitting_context, 4, 30 * GiB);
        try testing.expect(at_max.fits);
        try testing.expectEqual(at_max, loadSpillBill(&cfg, 8, 1_000_000, 4, 30 * GiB, true));
        try testing.expectEqual(big_refused, loadSpillBill(&cfg, 8, 1_000_000, 4, 30 * GiB, false));

        const big_fits = ssdSpillBill(&cfg, 8, 1_000_000, 4, 80 * GiB);
        try testing.expect(big_fits.fits);
    }
}

test "arch/kv_offload: unsupported Cooler format clears an active plan" {
    if (comptime !@hasField(meta.Tag, "qwen4")) return error.SkipZigTest;
    var cfg: model.ModelConfig = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 40,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
        .max_position_embeddings = 1_048_576,
    };
    planOnConfig(&cfg, .{ .mode = .on }, 8, 32 << 30, 0);
    try std.testing.expect(cfg.kv_offload_active);
    cfg.quant_bits = 4;
    planOnConfig(&cfg, .{ .mode = .on }, 8, 32 << 30, 0);
    try std.testing.expect(!cfg.kv_offload_active);
    try std.testing.expectEqual(0, cfg.kv_offload_slab_bytes);
}

test "arch/kv_offload: shared TailTracker, DedupTable, DeferredSealQueue, JobQueue, and TimelineRing" {
    const testing = std.testing;
    const expectError = @import("../test_expect.zig").expectError;

    // 1. TailTracker find / append / orderedRemove / overflow.
    var tt: TailTracker(error.TestTailOverflow) = .{};
    for (0..max_tail_frames) |i| {
        try tt.append(.{ .page_id = @intCast(i * 3), .slab = SlabId.fromInt(@intCast(i)), .mode = .pinned_direct });
    }
    try expectError(error.TestTailOverflow, tt.append(.{ .page_id = 999, .slab = SlabId.fromInt(0) }));
    try testing.expectEqual(@as(?usize, 5), tt.find(15));
    const rem = tt.orderedRemove(5);
    try testing.expectEqual(@as(u32, 15), rem.page_id);
    try testing.expectEqual(@as(?usize, null), tt.find(15));
    try testing.expectEqual(@as(u8, max_tail_frames - 1), tt.len);

    // 2. DedupTable intern, duplicate hits, epoch wrap-around, and capacity cap.
    var dt = try DedupTable.init(testing.allocator, 32);
    defer dt.deinit(testing.allocator);
    const ep1 = dt.nextEpoch();
    var count: u32 = 0;
    const r0 = try dt.intern(ep1, 42, &count, 2);
    try testing.expect(r0.inserted and r0.idx == 0 and count == 1);
    const r0_dup = try dt.intern(ep1, 42, &count, 2);
    try testing.expect(!r0_dup.inserted and r0_dup.idx == 0 and count == 1);
    const r1 = try dt.intern(ep1, 99, &count, 2);
    try testing.expect(r1.inserted and r1.idx == 1 and count == 2);
    try expectError(error.TooManyMisses, dt.intern(ep1, 100, &count, 2));
    // Force epoch wrap to 0 -> clears gen table cleanly and re-inserts 42.
    dt.epoch = std.math.maxInt(u32);
    const ep_wrap = dt.nextEpoch();
    try testing.expectEqual(@as(u32, 1), ep_wrap);
    count = 0;
    const r_after = try dt.intern(ep_wrap, 42, &count, 2);
    try testing.expect(r_after.inserted and r_after.idx == 0);

    // 3. DeferredSealQueue bounded push & atomic count.
    var dsq: DeferredSealQueue = .{};
    for (0..max_deferred_seals) |i| {
        try testing.expect(dsq.pushOrTry(.{ .slab = SlabId.fromInt(@intCast(i)), .ready_seq = i + 1, .req_slot = 0, .layer_ord = 0, .page_id = @intCast(i) }));
    }
    try testing.expect(!dsq.pushOrTry(.{ .slab = SlabId.fromInt(0), .ready_seq = 1 }));
    try testing.expectEqual(@as(usize, max_deferred_seals), dsq.count.load(.acquire));

    // 4. JobQueue enqueue / pop / stop / poisoned rejection.
    const MiniJob = struct { seq: u64 = 0 };
    var jq: JobQueue(MiniJob) = .{};
    const poisoned = std.atomic.Value(bool).init(false);
    try jq.enqueue(&poisoned, .{ .seq = 7 });
    try jq.enqueue(&poisoned, .{ .seq = 8 });
    try testing.expectEqual(@as(u64, 7), jq.popOrStop().?.seq);
    try testing.expectEqual(@as(u64, 8), jq.popOrStop().?.seq);
    jq.signalStop();
    try testing.expectEqual(@as(?MiniJob, null), jq.popOrStop());

    // 5. TimelineRing records and indexes modulo 64.
    var tr: TimelineRing = .{};
    tr.recordSignal(65, 3, 123456);
    try testing.expectEqual(@as(u64, 65), tr.seq[1].load(.acquire));
    try testing.expectEqual(@as(u64, 123456), tr.ts[1].load(.monotonic));
    try testing.expectEqual(@as(i32, 3), tr.layer[1].load(.monotonic));
}

test "arch/kv_offload: flushKvpReadBatch tracks CRC by req.tag across in-place preadBatch sort and clearLayerState wipes LUT on truncateLayer error" {
    const testing = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const a = testing.allocator;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];

    const page_bytes: u32 = 4096;
    const geom: types.PageGeometry = .{
        .page_bytes = page_bytes,
        .page_tokens = 16,
        .offloaded_layers = 1,
        .pinned_tail_slabs_per_layer = 2,
        .max_unique_pages_per_window = 4,
        .max_pinned_windows = 1,
    };
    const mgr = try kv_offload_mod.Manager.create(a, .{
        .geometry = geom,
        .n_slabs = 16,
        .max_slots = 1,
        .max_pages = 8,
        .dir = dir,
        .lru_headroom_slabs = 2,
        .verify_reads = true,
    });
    defer mgr.destroy();

    const FakeLut = struct { ptr: [*]u8 };
    const FakeSlabs = struct { page_lut_ext: *FakeLut };
    const FakeRt = struct {
        pub const Job = struct { seq: u64 = 0, drain_only: bool = false, is_prefill: bool = false, req_slot: u8 = 0, layer_ord: u8 = 0, page_count: u32 = 0 };
        pub const engine_cfg: EngineConfig = .{
            .max_slots_cap = 1,
            .max_layers_cap = 1,
            .tail_overflow_err = error.TestTailOverflow,
            .worker_err = error.TestWorkerError,
        };
        manager: *kv_offload_mod.Manager,
        slabs: FakeSlabs,
        layers: []LayerState(error.TestTailOverflow),
        n_layers: u32 = 1,
        max_pages: u32 = 8,
        pub fn rowsPerSlab(_: *const @This(), _: u8) usize {
            return 16;
        }
    };
    const Engine = OffloadEngine(FakeRt);

    // 1. Out-of-order file offsets in a sealed .kvp entry: preadBatch sorts `reqs` in place,
    //    so CRC verification must index `req_crcs[req.tag]` rather than positional order.
    {
        var snap_store = try kv_offload_mod.store.Store.openAtDir(a, dir, .{
            .page_bytes = page_bytes,
            .layers = 1,
            .max_pages = 2,
            .gov = mgr.governor(),
            .verify_reads = true,
        });
        defer snap_store.close();
        const delta = try snap_store.createDelta(std.math.maxInt(u8), 1, null, 0);
        var p0: [page_bytes]u8 = @splat(0x11);
        var p1: [page_bytes]u8 = @splat(0x22);
        var crcs: [2]u32 = undefined;
        // Write logical page 1 FIRST (lower file offset), then logical page 0 (higher file offset).
        const wres = try delta.appendPages(&.{ &p1, &p0 }, &crcs, true);
        try testing.expectEqual(@as(usize, 2), wres.written);
        delta.commit(0, 1, wres.first_file_idx, crcs[0]);
        delta.commit(0, 0, wres.first_file_idx + 1, crcs[1]);
        _ = try delta.seal(42);
        delta.destroy();

        const base = try kv_offload_mod.store.Store.openBaseAtDir(a, dir, 42);
        defer base.close();
        const loc0 = base.locate(0, 0).?;
        const loc1 = base.locate(0, 1).?;
        try testing.expect(loc0.offset > loc1.offset);

        var out0: [page_bytes]u8 = undefined;
        var out1: [page_bytes]u8 = undefined;
        var reqs = [_]kv_offload_mod.io_engine.ReadReq{
            .{ .fd = loc0.fd, .offset = loc0.offset, .dst = &out0, .tag = 0 },
            .{ .fd = loc1.fd, .offset = loc1.offset, .dst = &out1, .tag = 1 },
        };
        const want_crcs = [_]u32{ loc0.crc, loc1.crc };
        try Engine.flushKvpReadBatch(mgr, &reqs, &want_crcs);
        try testing.expectEqualSlices(u8, &p0, &out0);
        try testing.expectEqualSlices(u8, &p1, &out1);

        // Tampered CRC for logical page 0 must still be caught after sort.
        var bad_crcs = [_]u32{ loc0.crc ^ 1, loc1.crc };
        var reqs_bad = [_]kv_offload_mod.io_engine.ReadReq{
            .{ .fd = loc0.fd, .offset = loc0.offset, .dst = &out0, .tag = 0 },
            .{ .fd = loc1.fd, .offset = loc1.offset, .dst = &out1, .tag = 1 },
        };
        try expectError(error.BadChecksum, Engine.flushKvpReadBatch(mgr, &reqs_bad, &bad_crcs));
    }

    // 2. clearLayerState wipes page_lut and LayerState even if manager.truncateLayer errors.
    {
        try mgr.beginRequest(0, 1, null);
        const s0 = try mgr.allocTail(0, 0, 0);
        const s1 = try mgr.allocTail(0, 0, 1);

        var lut_backing: [8]i32 = @splat(-1);
        lut_backing[0] = @intCast(s0.raw());
        lut_backing[1] = @intCast(s1.raw());
        lut_backing[5] = 77;
        var fake_lut: FakeLut = .{ .ptr = @ptrCast(&lut_backing) };
        const layers = try Engine.initLayers(a, 1, 4);
        defer Engine.deinitLayers(a, layers);
        layers[0].used_rows = 24;
        layers[0].direct_unsealed_hi = 2;
        layers[0].max_sealed_page = 1;
        layers[0].active = true;
        layers[0].prev_pages_len = 2;
        try layers[0].tails.append(.{ .page_id = 1, .slab = s1, .mode = .pinned_direct });

        // Mark slot closing so manager.truncateLayer returns error.SlotInactive while tail slabs stay valid.
        const free_before = mgr.stats().free_slabs;
        mgr.setSlotClosingForTest(0, true);
        var rt: FakeRt = .{
            .manager = mgr,
            .slabs = .{ .page_lut_ext = &fake_lut },
            .layers = layers,
        };
        try expectError(error.SlotInactive, Engine.clearLayerState(&rt, 0, 0, true, true));
        mgr.setSlotClosingForTest(0, false);
        _ = try mgr.endRequest(0, null);
        try testing.expectEqual(free_before + 2, mgr.stats().free_slabs);
        for (lut_backing) |v| try testing.expectEqual(@as(i32, -1), v);
        try testing.expectEqual(@as(usize, 0), layers[0].used_rows);
        try testing.expectEqual(@as(u32, 0), layers[0].direct_unsealed_hi);
        try testing.expectEqual(@as(u32, 0), layers[0].max_sealed_page);
        try testing.expectEqual(@as(u32, 0), layers[0].prev_pages_len);
        try testing.expectEqual(@as(u8, 0), layers[0].tails.len);
        try testing.expect(layers[0].active);
    }
}

test "arch/kv_offload: EpochSet, DeferredSealQueueOf queries, and atomicFetchMax" {
    const testing = std.testing;

    // 1. Heap EpochSet: fresh epoch=0 guard (no infinite loop on zero-initialized gen), insert, contains, and wrap-around.
    var es = try EpochSet.init(testing.allocator, 16);
    defer es.deinit(testing.allocator);
    try testing.expect(!es.contains(es.epoch, 42));
    const ep1 = es.nextEpoch();
    try testing.expect(!es.contains(ep1, 42));
    es.insert(ep1, 42);
    es.insert(ep1, 99);
    try testing.expect(es.contains(ep1, 42));
    try testing.expect(es.contains(ep1, 99));
    try testing.expect(!es.contains(ep1, 100));
    es.epoch = std.math.maxInt(u32);
    const ep_wrap = es.nextEpoch();
    try testing.expectEqual(@as(u32, 1), ep_wrap);
    try testing.expect(!es.contains(ep_wrap, 42));

    // 1b. stageInt32 rejects null Arr without tripping core.of assertion, and shapeElems validates bounds.
    const expectError = @import("../test_expect.zig").expectError;
    try expectError(error.TensorNull, stageInt32(undefined, 0, 4, api.none));
    try testing.expectEqual(@as(usize, 24), try shapeElems(&.{ 1, 4, 6 }));
    try expectError(error.TensorShape, shapeElems(&.{ 1, -1, 4 }));

    // 2. DeferredSealQueueOf custom capacity & slot/layer queries.
    var q: DeferredSealQueueOf(1024) = .{};
    try testing.expect(!q.hasForSlot(1));
    try testing.expect(q.pushOrTry(.{ .slab = SlabId.fromInt(3), .ready_seq = 10, .req_slot = 1, .layer_ord = 2, .page_id = 5 }));
    try testing.expect(q.hasForSlot(1));
    try testing.expect(!q.hasForSlot(0));
    try testing.expect(q.hasForLayerFrom(1, 2, 5));
    try testing.expect(!q.hasForLayerFrom(1, 2, 6));
    try testing.expect(!q.hasForLayerFrom(1, 3, 0));

    // 3. atomicFetchMax monotonic update.
    var m = std.atomic.Value(u64).init(10);
    atomicFetchMax(&m, 5);
    try testing.expectEqual(@as(u64, 10), m.load(.monotonic));
    atomicFetchMax(&m, 25);
    try testing.expectEqual(@as(u64, 25), m.load(.monotonic));
}

test "arch/kv_offload: maxContextForSsdBytes avoids u32 midpoint overflow at maxInt(u32) (V3-14)" {
    if (comptime !@hasField(meta.Tag, "qwen4")) return error.SkipZigTest;
    const testing = std.testing;
    const cfg: model.ModelConfig = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 40,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .max_position_embeddings = 1_048_576,
    };
    const budget: u64 = 1024 * 1024;
    const got = maxContextForSsdBytes(&cfg, 8, budget, 1, std.math.maxInt(u32));
    try testing.expect(got > 0 and got < std.math.maxInt(u32));
    try testing.expect(spillBytesForContext(&cfg, 8, got, 1) <= budget);
    try testing.expect(spillBytesForContext(&cfg, 8, @as(u64, got) + 1, 1) > budget);
}

test "arch/kv_offload: fast_tail_truncate releases rolled-back tails in transitionDirectToSsd and filters truncateLayer(0) seals (V3-01)" {
    const testing = std.testing;
    const a = testing.allocator;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];

    const page_bytes: u32 = 4096;
    const rps: usize = 16;
    const geom: types.PageGeometry = .{
        .page_bytes = page_bytes,
        .page_tokens = rps,
        .offloaded_layers = 2,
        .pinned_tail_slabs_per_layer = 2,
        .max_unique_pages_per_window = 2,
        .max_pinned_windows = 1,
    };
    const mgr = try kv_offload_mod.Manager.create(a, .{
        .geometry = geom,
        .n_slabs = 20,
        .max_slots = 1,
        .max_pages = 8,
        .dir = dir,
        .lru_headroom_slabs = 2,
    });
    defer mgr.destroy();
    try mgr.beginRequest(0, 1, null);

    const FakeLut = struct { ptr: [*]u8 };
    const FakeSlabs = struct { page_lut_ext: *FakeLut };
    const FakeRt = struct {
        pub const Job = struct { seq: u64 = 0, drain_only: bool = false, is_prefill: bool = false, req_slot: u8 = 0, layer_ord: u8 = 0, page_count: u32 = 0 };
        pub const engine_cfg: EngineConfig = .{
            .max_slots_cap = 1,
            .max_layers_cap = 2,
            .tail_overflow_err = error.TestTailOverflow,
            .worker_err = error.TestWorkerError,
            .fast_tail_truncate = true,
        };
        gpa: std.mem.Allocator,
        manager: *kv_offload_mod.Manager,
        slabs: FakeSlabs,
        layers: []LayerState(error.TestTailOverflow),
        seals: DeferredSealQueue = .{},
        ctr: AtomicCounters = .{},
        slot_free: [1]bool = .{false},
        n_layers: u32 = 2,
        max_slots: u8 = 1,
        max_pages: u32 = 8,
        keep_unsealed_tails: u8 = 2,
        direct_lut_enabled: bool = true,
        next_seq: u64 = 0,
        ev_gpu_step: struct {
            pub fn signaledValue(_: @This()) u64 {
                return 0;
            }
        } = .{},
        pub fn rowsPerSlab(_: *const @This(), _: u8) usize {
            return rps;
        }
        pub fn flushEpochOverride(_: *@This()) !void {}
    };
    const Engine = OffloadEngine(FakeRt);

    var lut_backing: [16]i32 = @splat(-1);
    var fake_lut: FakeLut = .{ .ptr = @ptrCast(&lut_backing) };
    const layers = try Engine.initLayers(a, 2, 4);
    defer Engine.deinitLayers(a, layers);
    for (layers) |*ls| ls.active = true;

    var rt: FakeRt = .{
        .gpa = a,
        .manager = mgr,
        .slabs = .{ .page_lut_ext = &fake_lut },
        .layers = layers,
    };

    // Case A (rem > 0): layer 0 writes 3 pages (0, 1, 2) in Direct-LUT, rolls back into page 0 (8 rows),
    // leaving pages 1 and 2 in ls.tails and all_lut. transitionDirectToSsd must release both rolled-back slabs.
    const free_initial = mgr.stats().free_slabs;
    for (0..3) |pg| {
        const s = try mgr.allocTail(0, 0, @intCast(pg));
        try layers[0].tails.append(.{ .page_id = @intCast(pg), .slab = s, .mode = .pinned_direct });
        lut_backing[pg] = @intCast(s.raw());
    }
    layers[0].used_rows = 3 * rps;
    layers[0].direct_unsealed_hi = 3;

    try Engine.truncateLayer(&rt, 0, 0, 8);
    try testing.expectEqual(@as(usize, 8), layers[0].used_rows);
    try testing.expectEqual(@as(u8, 3), layers[0].tails.len); // fast path retained rolled-back tails

    Engine.transitionDirectToSsd(&rt);
    try testing.expect(!rt.direct_lut_enabled);
    // 2 rolled-back slabs freed; only active partial page 0 remains pinned in tails!
    try testing.expectEqual(free_initial - 1, mgr.stats().free_slabs);
    try testing.expectEqual(@as(u8, 1), layers[0].tails.len);
    try testing.expectEqual(@as(u32, 0), layers[0].tails.frames[0].page_id);
    try testing.expect(layers[0].tails.frames[0].mode == .sealed_file);
    try testing.expectEqual(@as(u32, 0), layers[0].max_sealed_page);
    for (lut_backing[0..8]) |v| try testing.expectEqual(@as(i32, -1), v);

    // Case B (rem == 0): re-enable Direct-LUT on layer 1 with 3 pages, roll back to 1 full page (16 rows)
    // by simulating retained tails 1..2, then transitionDirectToSsd -> pages 1 and 2 released, page 0 sealed.
    rt.direct_lut_enabled = true;
    const free_before_b = mgr.stats().free_slabs;
    for (0..3) |pg| {
        const s = try mgr.allocTail(0, 1, @intCast(pg));
        try layers[1].tails.append(.{ .page_id = @intCast(pg), .slab = s, .mode = .pinned_direct });
        lut_backing[8 + pg] = @intCast(s.raw());
    }
    layers[1].used_rows = rps; // 1 full page, rem == 0, pages 1 & 2 stale
    layers[1].direct_unsealed_hi = 3;
    Engine.transitionDirectToSsd(&rt);
    try testing.expect(!rt.direct_lut_enabled);
    // Pages 1 & 2 released (+2 free); page 0 kept as tail (used_pages=1 <= keep=2, seal_below=0).
    try testing.expectEqual(free_before_b - 1, mgr.stats().free_slabs);
    try testing.expectEqual(@as(u8, 1), layers[1].tails.len);
    try testing.expectEqual(@as(u32, 0), layers[1].tails.frames[0].page_id);

    // Case C (sibling bug kv_offload.zig:1945): truncateLayer(slot=0, layer=0, 0) must drop ONLY layer 0's
    // deferred seals and preserve layer 1's deferred seal intact.
    const ds0 = try mgr.allocTail(0, 0, 5);
    const ds1 = try mgr.allocTail(0, 1, 5);
    try testing.expect(rt.seals.pushOrTry(.{ .slab = ds0, .ready_seq = 10, .req_slot = 0, .layer_ord = 0, .page_id = 5 }));
    try testing.expect(rt.seals.pushOrTry(.{ .slab = ds1, .ready_seq = 10, .req_slot = 0, .layer_ord = 1, .page_id = 5 }));
    try Engine.truncateLayer(&rt, 0, 0, 0);
    try testing.expect(!rt.seals.hasForLayerFrom(0, 0, 0));
    try testing.expect(rt.seals.hasForLayerFrom(0, 1, 5));

    rt.seals.flushForSlot(mgr, 0, null, true);
    layers[0].tails.releaseAll(mgr);
    layers[1].tails.releaseAll(mgr);
    _ = try mgr.endRequest(0, null);
}

test "arch/kv_offload: writePagesHost transitions Direct-LUT to SSD on pool exhaustion (V3-06)" {
    const testing = std.testing;
    const a = testing.allocator;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];

    const page_bytes: u32 = 4096;
    const rps: usize = 16;
    const row_bytes: usize = page_bytes / rps;
    const geom: types.PageGeometry = .{
        .page_bytes = page_bytes,
        .page_tokens = rps,
        .offloaded_layers = 1,
        .pinned_tail_slabs_per_layer = 2,
        .max_unique_pages_per_window = 2,
        .max_pinned_windows = 1,
    };
    const n_slabs: u32 = 10;
    const mgr = try kv_offload_mod.Manager.create(a, .{
        .geometry = geom,
        .n_slabs = n_slabs,
        .max_slots = 1,
        .max_pages = 32,
        .dir = dir,
        .lru_headroom_slabs = 2,
    });
    defer mgr.destroy();
    try mgr.beginRequest(0, 1, null);

    const FakeLut = struct { ptr: [*]u8 };
    const FakeSlabs = struct { page_lut_ext: *FakeLut };
    const FakeRt = struct {
        pub const Job = struct { seq: u64 = 0, drain_only: bool = false, is_prefill: bool = false, req_slot: u8 = 0, layer_ord: u8 = 0, page_count: u32 = 0 };
        pub const engine_cfg: EngineConfig = .{
            .max_slots_cap = 1,
            .max_layers_cap = 1,
            .tail_overflow_err = error.TestTailOverflow,
            .worker_err = error.TestWorkerError,
            .fast_tail_truncate = false,
            .write_host_keep_all_tails = false,
            .write_host_check_transition = true,
        };
        gpa: std.mem.Allocator,
        manager: *kv_offload_mod.Manager,
        slabs: FakeSlabs,
        layers: []LayerState(error.TestTailOverflow),
        seals: DeferredSealQueue = .{},
        ctr: AtomicCounters = .{},
        slot_free: [1]bool = .{false},
        n_layers: u32 = 1,
        max_slots: u8 = 1,
        max_pages: u32 = 32,
        lru_headroom_slabs: u32 = 2,
        keep_unsealed_tails: u8 = 2,
        direct_lut_enabled: bool = true,
        next_seq: u64 = 0,
        ev_gpu_step: struct {
            pub fn signaledValue(_: @This()) u64 {
                return 0;
            }
        } = .{},
        pub fn rowsPerSlab(_: *const @This(), _: u8) usize {
            return rps;
        }
        pub fn flushEpochOverride(_: *@This()) !void {}
    };
    const Engine = OffloadEngine(FakeRt);

    var lut_backing: [32]i32 = @splat(-1);
    var fake_lut: FakeLut = .{ .ptr = @ptrCast(&lut_backing) };
    const layers = try Engine.initLayers(a, 1, 4);
    defer Engine.deinitLayers(a, layers);
    layers[0].active = true;

    var rt: FakeRt = .{
        .gpa = a,
        .manager = mgr,
        .slabs = .{ .page_lut_ext = &fake_lut },
        .layers = layers,
    };

    // Write 16 pages (256 rows) > n_slabs (10): must seamlessly transition Direct-LUT -> SSD and preserve all rows.
    const n_rows: usize = 16 * rps;
    const src = try a.alloc(u8, n_rows * row_bytes);
    defer a.free(src);
    for (src, 0..) |*b, idx| b.* = @truncate(idx *% 37 +% 11);

    const WCtx = struct { src: []const u8, rb: usize };
    try Engine.writePagesHost(&rt, 0, 0, n_rows, WCtx{ .src = src, .rb = row_bytes }, struct {
        fn copy(ctx: WCtx, dst: []u8, row0: usize, rows_here: usize) void {
            @memcpy(dst[0 .. rows_here * ctx.rb], ctx.src[row0 * ctx.rb ..][0 .. rows_here * ctx.rb]);
        }
    }.copy);

    try testing.expect(!rt.direct_lut_enabled);
    try testing.expectEqual(@as(u64, 1), rt.ctr.direct_to_ssd_transitions.load(.acquire));
    try testing.expectEqual(n_rows, layers[0].used_rows);

    // Flush to SSD and read every single row back bit-identically.
    try testing.expect(mgr.flushAll(5000));
    const dst = try a.alloc(u8, n_rows * row_bytes);
    defer a.free(dst);
    @memset(dst, 0);
    const RCtx = struct { dst: []u8, rb: usize };
    try Engine.readPagesHost(&rt, 0, 0, n_rows, RCtx{ .dst = dst, .rb = row_bytes }, struct {
        fn copy(ctx: RCtx, s: []const u8, row0: usize, rows_here: usize) void {
            @memcpy(ctx.dst[row0 * ctx.rb ..][0 .. rows_here * ctx.rb], s[0 .. rows_here * ctx.rb]);
        }
    }.copy);
    try testing.expectEqualSlices(u8, src, dst);

    layers[0].tails.releaseAll(mgr);
    _ = try mgr.endRequest(0, null);
}
