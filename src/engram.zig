//! Engram: the n-gram hash of the reference `engram.py` (DeepSeek's), the on-disk tables it
//! indexes, and their read-ahead. A table (tens of GB a module) is read from the checkpoint's shards per lookup and
//! never loaded. An arch gives the geometry and the tables' names; the tables are fp8 rows with one e8m0 scale per 32
//! columns. Ported from mlx-serve's `dsv41_engram.zig` (MIT).
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const mlx = @import("tensor.zig");
const expert_io = @import("expert_io_types.zig");
const safetensors = @import("safetensors.zig");
const status = @import("status.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const engram_store = @import("engram_store.zig");
const store_types = @import("engram_store_types.zig");
const engram_types = @import("engram_types.zig");
const expectError = @import("test_expect.zig").expectError;

/// Unified small-row SSD table offload namespace (`src/engram_store.zig`).
pub const EngramStore = engram_store;

pub const ShardExchange = engram_types.ShardExchange;

const ShardStatus = enum(u8) { cold, warm, failed, deferred_cold, deferred_warm };
const ShardDecision = enum { use_cache, send, prepare };

fn shardValidate(self: ShardExchange) !void {
    if (self.rank >= self.size or self.size > 8) return error.EngramShard;
}

// All ranks enter even after a local read or allocation failure.
fn shardVote(self: ShardExchange, gpa: std.mem.Allocator, state: ShardStatus) !ShardDecision {
    var offsets: [8]usize = undefined;
    var lens: [8]usize = undefined;
    const votes = try self.all_gather(self.ctx, gpa, &.{@backingInt(state)}, 1, &offsets, &lens);
    defer gpa.free(votes);
    var warm = true;
    var prepared = true;
    for (offsets[0..self.size], lens[0..self.size]) |off, len| {
        if (len != 1 or off >= votes.len) return error.EngramRead;
        const peer = std.enums.fromInt(ShardStatus, votes[off]) orelse return error.EngramRead;
        if (peer == .failed) return error.EngramRead;
        warm = warm and (peer == .warm or peer == .deferred_warm);
        prepared = prepared and (peer == .warm or peer == .cold);
    }
    return if (warm) .use_cache else if (prepared) .send else .prepare;
}

/// Broadcasts `.failed` so peers abort cleanly without hanging, preserving `err` unless the
/// vote itself failed with a non-vote transport error (e.g. `error.TpLost`).
fn shardAbortVote(self: ShardExchange, gpa: std.mem.Allocator, err: anyerror) anyerror {
    _ = shardVote(self, gpa, .failed) catch |vote_err| if (vote_err != error.EngramRead) return vote_err;
    return err;
}

pub fn tpShardExchange() ?ShardExchange {
    const tp = @import("tp_types.zig");
    if (!@hasDecl(tp, "allGatherBytes")) return null;
    if (!tp.on() or !tp.configured()) return null;
    return .{ .rank = tp.shared().rank, .size = tp.shared().size, .all_gather = gatherTpBytes };
}

fn gatherTpBytes(_: ?*anyopaque, gpa: std.mem.Allocator, local: []const u8, max_peer_bytes: usize, offsets: *[8]usize, lens: *[8]usize) ![]u8 {
    const tp = @import("tp_types.zig");
    try tp.waitWorkerIdle();
    var gathered = try tp.allGatherBytes(gpa, local, max_peer_bytes);
    if (gathered.size != tp.shared().size) {
        gathered.deinit(gpa);
        return error.EngramShard;
    }
    offsets.* = gathered.offsets;
    lens.* = gathered.lens;
    return gathered.data;
}

const Shard = struct {
    ids: []u32,
    stripe: ?Stripe,

    fn init(table: *const Table, gpa: std.mem.Allocator, ids: []const u32, ex: ShardExchange, ctx: Table.ReadCtx) !Shard {
        return initOwned(table, gpa, try gpa.dupe(u32, ids), ex, ctx);
    }

    fn initOwned(table: *const Table, gpa: std.mem.Allocator, ids: []u32, ex: ShardExchange, ctx: Table.ReadCtx) !Shard {
        errdefer gpa.free(ids);
        const cached = blk: {
            const io = std.Io.Threaded.global_single_threaded.io();
            if (ctx.table_mu) |mu| mu.lockUncancelable(io);
            defer if (ctx.table_mu) |mu| mu.unlock(io);
            if (ctx.stop) |stop| if (stop.load(.acquire)) return error.EngramRead;
            break :blk if (table.cache) |cache| cache.hasAll(ids) else false;
        };
        return .{ .ids = ids, .stripe = if (cached) null else try Stripe.init(table, gpa, ids, ex, ctx) };
    }

    fn deinit(self: Shard, gpa: std.mem.Allocator) void {
        if (self.stripe) |stripe| stripe.deinit(gpa);
        gpa.free(self.ids);
    }

    fn exchange(self: Shard, table: *const Table, gpa: std.mem.Allocator, ex: ShardExchange) !Table.Raw {
        const raw = table.allocRaw(gpa, self.ids.len) catch |err| {
            return shardAbortVote(ex, gpa, err);
        };
        errdefer raw.deinit(gpa);
        try self.fill(table, gpa, ex, raw);
        return raw;
    }

    fn fill(self: Shard, table: *const Table, gpa: std.mem.Allocator, ex: ShardExchange, raw: Table.Raw) !void {
        const scales_ram = table.scales_buf;
        const warm = if (table.cache) |cache| cache.tryLookupAllWithScales(self.ids, raw.w, raw.s, scales_ram, table.sdim) else false;
        const state: ShardStatus = if (self.stripe == null)
            (if (warm) .deferred_warm else .deferred_cold)
        else if (warm) .warm else .cold;
        var late: ?Stripe = null;
        defer if (late) |stripe| stripe.deinit(gpa);
        switch (try shardVote(ex, gpa, state)) {
            .use_cache => return,
            .prepare => {
                // A peer missed, or a read-ahead hit was evicted. Agree on preparation errors before any payload.
                if (self.stripe == null) {
                    late = Stripe.init(table, gpa, self.ids, ex, null) catch |err| {
                        return shardAbortVote(ex, gpa, err);
                    };
                }
                _ = try shardVote(ex, gpa, .cold);
            },
            .send => {},
        }
        try (self.stripe orelse late.?).exchangeInto(table, gpa, ex, self.ids, raw);
    }
};

const Stripe = struct {
    order: []u32,
    unique: usize,
    wire: []u8,
    /// The unique-row index at the first position of each of the `hostParts(order.len)` slices of `order`.
    marks: [HOST_PARTS_MAX]u32,

    fn less(ids: []const u32, a: u32, b: u32) bool {
        return ids[a] < ids[b];
    }

    fn init(table: *const Table, gpa: std.mem.Allocator, ids: []const u32, ex: ShardExchange, ctx: ?Table.ReadCtx) !Stripe {
        const order = try gpa.alloc(u32, ids.len);
        errdefer gpa.free(order);
        sortById(gpa, ids, order);
        const owned = try gpa.alloc(u32, std.math.divCeil(usize, ids.len, ex.size) catch unreachable);
        defer gpa.free(owned);
        const parts = hostParts(ids.len);
        var marks: [HOST_PARTS_MAX]u32 = @splat(0);
        var marked: usize = 0;
        var next_mark: usize = 0;
        var unique: usize = 0;
        var rank: u32 = 0;
        var n: usize = 0;
        var prev_id: u32 = 0;
        for (order, 0..) |pos, i| {
            const id = ids[pos];
            const repeat = i > 0 and prev_id == id;
            if (i == next_mark) {
                marks[marked] = @intCast(unique - @intFromBool(repeat));
                marked += 1;
                next_mark = if (marked < parts) marked * ids.len / parts else ids.len;
            }
            if (repeat) continue;
            prev_id = id;
            if (rank == ex.rank) {
                owned[n] = id;
                n += 1;
            }
            rank += 1;
            if (rank == ex.size) rank = 0;
            unique += 1;
        }
        const raw = if (ctx) |worker| try table.readWithCtx(gpa, owned[0..n], worker) else try readDeferred(table, gpa, owned[0..n]);
        defer raw.deinit(gpa);
        const wire = try std.mem.concat(gpa, u8, &.{ raw.w, raw.s });
        return .{ .order = order, .unique = unique, .wire = wire, .marks = marks };
    }

    fn fillIotaU32(out: []u32) void {
        const V8 = @Vector(8, u32);
        const iota8: V8 = std.simd.iota(u32, 8);
        var i: usize = 0;
        while (i + 8 <= out.len) : (i += 8) {
            out[i..][0..8].* = @as(V8, @splat(@as(u32, @intCast(i)))) + iota8;
        }
        while (i < out.len) : (i += 1) out[i] = @intCast(i);
    }

    fn packRadixKeys(ids: []const u32, dst: []u64) u32 {
        std.debug.assert(dst.len == ids.len);
        const V4u32 = @Vector(4, u32);
        const V4u64 = @Vector(4, u64);
        const iota4: V4u64 = .{ 0, 1, 2, 3 };
        const sh32: @Vector(4, u6) = @splat(32);
        var max_v: V4u32 = @splat(0);
        var i: usize = 0;
        while (i + 4 <= ids.len) : (i += 4) {
            const id_v: V4u32 = ids[i..][0..4].*;
            max_v = @max(max_v, id_v);
            const hi: V4u64 = @as(V4u64, id_v) << sh32;
            const lo: V4u64 = @as(V4u64, @splat(@as(u64, i))) + iota4;
            dst[i..][0..4].* = hi | lo;
        }
        var max: u32 = @reduce(.Max, max_v);
        while (i < ids.len) : (i += 1) {
            const id = ids[i];
            dst[i] = @as(u64, id) << 32 | i;
            max = @max(max, id);
        }
        return max;
    }

    fn unpackRadixOrder(src: []const u64, order: []u32) void {
        std.debug.assert(order.len == src.len);
        const V4u64 = @Vector(4, u64);
        const V4u32 = @Vector(4, u32);
        var i: usize = 0;
        while (i + 4 <= order.len) : (i += 4) {
            const kv: V4u64 = src[i..][0..4].*;
            order[i..][0..4].* = @as(V4u32, @truncate(kv));
        }
        while (i < order.len) : (i += 1) order[i] = @truncate(src[i]);
    }

    /// Positions of `ids` ordered by id, ties by position (`less`'s stable order): an LSD radix sort over the bits the
    /// ids use, 11 a pass.
    fn sortById(gpa: std.mem.Allocator, ids: []const u32, order: []u32) void {
        const keys = if (ids.len < WIDE_READ_ROWS) null else gpa.alloc(u64, 2 * ids.len) catch null;
        const both = keys orelse {
            fillIotaU32(order);
            return std.mem.sort(u32, order, ids, less);
        };
        defer gpa.free(both);
        const bits = 11;
        var src = both[0..ids.len];
        var dst = both[ids.len..];
        const max = packRadixKeys(ids, src);
        var shift: u7 = 32;
        while (shift < 64 and max >> @intCast(shift - 32) != 0) : (shift += bits) {
            var count: [1 << bits]u32 = @splat(0);
            for (src) |key| count[@intCast(key >> @intCast(shift) & (count.len - 1))] += 1;
            var sum: u32 = 0;
            for (&count) |*c| {
                const k = c.*;
                c.* = sum;
                sum += k;
            }
            for (src) |key| {
                const d: usize = @intCast(key >> @intCast(shift) & (count.len - 1));
                dst[count[d]] = key;
                count[d] += 1;
            }
            std.mem.swap([]u64, &src, &dst);
        }
        unpackRadixOrder(src, order);
    }

    fn readDeferred(table: *const Table, gpa: std.mem.Allocator, ids: []const u32) !Table.Raw {
        if (ids.len == 0) return table.allocRaw(gpa, 0);
        if (try table.tryReadCached(gpa, ids)) |raw| return raw;
        // Eviction during lookahead must still leave SSD reads on a worker with a bounded wait.
        const pf = try Prefetch.startWithPool(table.pool, gpa, &.{table}, &.{.{ .at = 0, .ids = ids, .len = ids.len }}, 1, ids.len);
        defer pf.finish();
        return pf.take(0, 0, 0);
    }

    fn deinit(self: Stripe, gpa: std.mem.Allocator) void {
        gpa.free(self.wire);
        gpa.free(self.order);
    }

    fn rankRows(self: Stripe, rank: usize, size: usize) usize {
        return self.unique / size + @intFromBool(rank < self.unique % size);
    }

    fn exchangeInto(self: Stripe, table: *const Table, gpa: std.mem.Allocator, ex: ShardExchange, ids: []const u32, raw: Table.Raw) !void {
        var offsets: [8]usize = undefined;
        var lens: [8]usize = undefined;
        const w: usize = table.w_row;
        const s: usize = table.sdim;
        const max_rows = (self.unique + ex.size - 1) / ex.size;
        const max_peer_bytes = std.math.mul(usize, max_rows, w + s) catch return error.EngramShard;
        const data = try ex.all_gather(ex.ctx, gpa, self.wire, max_peer_bytes, &offsets, &lens);
        defer gpa.free(data);
        for (0..ex.size) |r| {
            const len = self.rankRows(r, ex.size) * (w + s);
            if (lens[r] != len or offsets[r] > data.len or len > data.len - offsets[r]) return error.EngramShard;
        }
        var scales: [8]usize = undefined;
        for (scales[0..ex.size], offsets[0..ex.size], 0..) |*scale, off, r| scale.* = off + self.rankRows(r, ex.size) * w;
        const scatter: Scatter = .{ .stripe = &self, .ids = ids, .data = data, .weights = offsets, .scales = scales, .size = ex.size, .w = w, .s = s, .raw = raw };
        fanOut(hostParts(self.order.len), &scatter, Scatter.run);
        if (table.cache) |cache| cache.insert(ids, self.order, raw.w, raw.s);
    }
};

/// A slice of a stripe's sorted positions per thread: each position takes the gathered row of its id, the unique
/// rows dealt round-robin over the ranks.
const Scatter = struct {
    stripe: *const Stripe,
    ids: []const u32,
    data: []const u8,
    weights: [8]usize,
    scales: [8]usize,
    size: usize,
    w: usize,
    s: usize,
    raw: Table.Raw,

    fn run(c: *const Scatter, part: usize, parts: usize) void {
        const order = c.stripe.order;
        const lo = part * order.len / parts;
        const hi = (part + 1) * order.len / parts;
        var rank = c.stripe.marks[part] % c.size;
        var row = c.stripe.marks[part] / c.size;
        for (order[lo..hi], lo..) |pos32, i| {
            const pos: usize = pos32;
            if (i > lo and c.ids[order[i - 1]] != c.ids[pos]) {
                rank += 1;
                if (rank == c.size) {
                    rank = 0;
                    row += 1;
                }
            }
            if (c.w > 0) io_util.fastCopy(c.raw.w[pos * c.w ..][0..c.w], c.data[c.weights[rank] + row * c.w ..][0..c.w]);
            if (c.s > 0) io_util.fastCopy(c.raw.s[pos * c.s ..][0..c.s], c.data[c.scales[rank] + row * c.s ..][0..c.s]);
        }
    }
};

/// The most Engram modules a model carries, the longest n-gram and the most hash heads an n-gram size takes.
pub const max_modules = engram_store.max_modules;
pub const max_ngram = engram_store.max_ngram;
pub const max_heads = engram_store.max_heads;
pub const MAX_COLS = engram_store.MAX_COLS;

pub const Geometry = engram_store.Geometry;
pub const ScaleBuf = engram_store.ScaleBuf;

/// Reference-counted wrapper around a read-only shard `mmap` slice, mirroring `ScaleBuf`.
/// Readers `retain()` under `table_mu` and `release()` when done; `unmapAll()` / `close()` /
/// `disablePageCache()` only `munmap` once the last in-flight or quarantined reader drops its ref.
pub const MappedBuf = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    data: engram_store.MappedSlice,

    fn create(gpa: std.mem.Allocator, data: engram_store.MappedSlice) !*MappedBuf {
        const self = try gpa.create(MappedBuf);
        self.* = .{ .gpa = gpa, .data = data };
        return self;
    }

    pub fn retain(self: *MappedBuf) void {
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0 and prev < std.math.maxInt(u32));
    }

    pub fn release(self: *MappedBuf) void {
        const prev = self.refs.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        if (prev == 1) {
            const gpa = self.gpa;
            std.posix.munmap(self.data);
            gpa.destroy(self);
        }
    }
};
pub const RowCache = engram_store.RowCache;
pub const ReadPool = engram_store.ReadPool;
pub const PoolCore = engram_store.PoolCore;
pub const InFlightDiag = engram_store.InFlightDiag;
pub const DiagSnap = engram_store.DiagSnap;
pub const EnvOverrides = engram_store.EnvOverrides;
pub const HostPlan = engram_store.HostPlan;

pub const cache_rows = engram_store.cache_rows;
pub const expanded_cache_rows = engram_store.expanded_cache_rows;
pub const expanded_min_mem_bytes = engram_store.expanded_min_mem_bytes;
pub const autoDefaultsForMem = engram_store.autoDefaultsForMem;
pub const hostPlanForTotalMem = engram_store.hostPlanForTotalMem;
pub const large_cache_rows = engram_store.large_cache_rows;
pub const max_cache_rows = engram_store.max_cache_rows;
pub const assumed_model_bill_bytes = engram_store.assumed_model_bill_bytes;
pub const scaleBytes = engram_store.scaleBytes;
pub const parseEnvBool = engram_store.parseEnvBool;
pub const parseEnvRows = engram_store.parseEnvRows;
pub const envOverrides = engram_store.envOverrides;
pub const defaultHeadroomBytes = engram_store.defaultHeadroomBytes;
pub const headroomBytesForBudget = engram_store.headroomBytesForBudget;
pub const hostPlanWith = engram_store.hostPlanWith;
pub const hostPlanForHeadroom = engram_store.hostPlanForHeadroom;
pub const hostPlan = engram_store.hostPlan;
pub const hostPlanForLoadWith = engram_store.hostPlanForLoadWith;
pub const hostPlanForLoad = engram_store.hostPlanForLoad;
pub const cacheBytes = engram_store.cacheBytes;
pub const firstOccurrences = engram_store.firstOccurrences;
pub const sortPositionsByRowId = engram_store.sortPositionsByRowId;
pub const default_heartbeat_ns = engram_store.default_heartbeat_ns;
pub const default_timeout_ns = engram_store.default_timeout_ns;
pub const parseParThreads = engram_store.parseParThreads;
pub const maxParThreads = engram_store.maxParThreads;
pub const setFdNoCache = engram_store.setFdNoCache;
pub const setFdReadahead = engram_store.setFdReadahead;
pub const openUncachedFd = engram_store.openUncachedFd;
pub const readParts = engram_store.readParts;
pub const readPartsFor = engram_store.readPartsFor;

/// numpy's `default_rng(seed)`: SeedSequence entropy mixing feeding PCG64 (XSL-RR), and `integers()`'s
/// Lemire draw. The hash multipliers come from it; any other generator rehashes the whole table.
pub const NumpyRng = struct {
    state: u128,
    inc: u128,

    const MULT: u128 = (@as(u128, 2549297995355413924) << 64) | 4865540595714422341;

    pub fn init(seed: u32) NumpyRng {
        const INIT_A: u32 = 0x43b0d7e5;
        const MULT_A: u32 = 0x931e8875;
        const INIT_B: u32 = 0x8b51f9dd;
        const MULT_B: u32 = 0x58f38ded;
        const hashmix = struct {
            fn f(value: u32, hash_const: *u32) u32 {
                var v = value ^ hash_const.*;
                hash_const.* *%= MULT_A;
                v *%= hash_const.*;
                return v ^ (v >> 16);
            }
        }.f;
        const mix = struct {
            fn f(x: u32, y: u32) u32 {
                const r = 0xca01f9dd *% x -% 0x4973f715 *% y;
                return r ^ (r >> 16);
            }
        }.f;
        var pool: [4]u32 = undefined;
        var hc = INIT_A;
        for (&pool, 0..) |*p, i| p.* = hashmix(if (i == 0) seed else 0, &hc);
        for (0..4) |src| for (0..4) |dst| {
            if (src != dst) pool[dst] = mix(pool[dst], hashmix(pool[src], &hc));
        };
        var words: [8]u32 = undefined;
        var hb = INIT_B;
        for (&words, 0..) |*w, i| {
            var v = pool[i % 4] ^ hb;
            hb *%= MULT_B;
            v *%= hb;
            w.* = v ^ (v >> 16);
        }
        var u: [4]u64 = undefined;
        for (&u, 0..) |*x, k| x.* = @as(u64, words[2 * k]) | (@as(u64, words[2 * k + 1]) << 32);
        var r: NumpyRng = .{ .state = 0, .inc = ((@as(u128, u[2]) << 64 | u[3]) << 1) | 1 };
        r.step();
        r.state +%= @as(u128, u[0]) << 64 | u[1];
        r.step();
        return r;
    }

    fn step(self: *NumpyRng) void {
        self.state = self.state *% MULT +% self.inc;
    }

    fn next64(self: *NumpyRng) u64 {
        self.step();
        const x: u64 = @truncate((self.state >> 64) ^ self.state);
        return std.math.rotr(u64, x, @as(u32, @truncate(self.state >> 122)));
    }

    /// A draw in [0, n): numpy's 64-bit Lemire arm, the one `integers` takes for a range wider than 32 bits.
    pub fn below(self: *NumpyRng, n: u64) u64 {
        std.debug.assert(n > 1 << 32);
        var m: u128 = @as(u128, self.next64()) * n;
        var leftover: u64 = @truncate(m);
        if (leftover < n) {
            const threshold = (std.math.maxInt(u64) - (n - 1)) % n;
            while (leftover < threshold) {
                m = @as(u128, self.next64()) * n;
                leftover = @truncate(m);
            }
        }
        return @intCast(m >> 64);
    }
};

fn isPrime(n: u64) bool {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    var i: u64 = 3;
    while (i * i <= n) : (i += 2) {
        if (n % i == 0) return false;
    }
    return true;
}

/// The per-layer hash constants: one odd multiplier per lookback, one prime bucket per
/// (n-gram size, head), and each bucket's first row.
pub const Hash = struct {
    /// The compressed id of a token that takes no part in an n-gram: every n-gram reaching back to or
    /// past it hashes as all-pad, as the release's `engram_hash` blocks them.
    pub const DEAD: u32 = std.math.maxInt(u32);

    n_layers: u32,
    max_ngram: u32,
    heads: u32,
    pad: u32,
    mult: [max_modules][max_ngram]u64 = @splat(@splat(0)),
    primes: [max_modules][MAX_COLS]u64 = @splat(@splat(0)),
    /// Precomputed 64-bit floor reciprocals & shifts for exact division-free `rolling % primes[l][c]`.
    recip: [max_modules][MAX_COLS]u64 = @splat(@splat(0)),
    rshift: [max_modules][MAX_COLS]u6 = @splat(@splat(0)),
    offsets: [max_modules][MAX_COLS]u64 = @splat(@splat(0)),

    const Recip = struct { m: u64, s: u6 };

    /// Computes `(m, s)` such that for every `n: u64` and prime `d >= 2`,
    /// `q_est = ((u128(n) * m) >> 64) >> s` satisfies `0 <= n - q_est * d < 2 * d`,
    /// yielding bit-exact `n % d` in one branchless subtract+select (zero `udiv`).
    fn computeRecip(d: u64) Recip {
        std.debug.assert(d >= 2);
        if (d & (d - 1) == 0) return .{ .m = @as(u64, 1) << 63, .s = @intCast(@ctz(d) - 1) };
        const s: u6 = @intCast(63 - @clz(d));
        const m: u64 = @intCast((@as(u128, 1) << (@as(u7, 64) + s)) / d);
        return .{ .m = m, .s = s };
    }

    inline fn fastRem(n: u64, d: u64, m: u64, s: u6) u64 {
        const hi: u64 = @intCast((@as(u128, n) * @as(u128, m)) >> 64);
        const q: u64 = hi >> s;
        const r: u64 = n - q * d;
        return if (r >= d) r - d else r;
    }

    /// `pad` is the compressed id of the config's pad token. Refuses a config whose prime buckets do
    /// not add up to its declared table rows.
    pub fn init(e: Geometry, pad: u32) !Hash {
        return initWithPrimes(e, pad, null);
    }

    /// Like `init`, but when `explicit_primes` is non-null uses `explicit_primes.?[l][0..cols()]`
    /// verbatim instead of generating sequential primes starting from `e.vocab_size`.
    pub fn initWithPrimes(e: Geometry, pad: u32, explicit_primes: ?*const [max_modules][MAX_COLS]u64) !Hash {
        var h: Hash = .{ .n_layers = e.n, .max_ngram = e.max_ngram, .heads = e.heads, .pad = pad };
        if (e.n > max_modules or e.max_ngram < 2 or e.max_ngram > max_ngram or e.heads == 0 or e.heads > max_heads or e.compressed_vocab == 0 or e.vocab_size == 0) return error.EngramGeometry;
        const bound = (@as(u64, std.math.maxInt(i64)) / e.compressed_vocab) / 2;
        if (bound <= 1 << 32) return error.EngramGeometry;
        var p = e.vocab_size - 1;
        for (0..e.n) |l| {
            const seed_off = std.math.mul(u32, 10007, e.hash_ids[l]) catch return error.EngramGeometry;
            const layer_seed = std.math.add(u32, e.seed, seed_off) catch return error.EngramGeometry;
            var rng = NumpyRng.init(layer_seed);
            for (0..h.max_ngram) |k| h.mult[l][k] = rng.below(bound) * 2 + 1;
            var off: u64 = 0;
            for (0..h.cols()) |c| {
                const head_p: u64 = if (explicit_primes) |ep_table| blk: {
                    const ep = ep_table[l][c];
                    if (ep < 2) return error.EngramGeometry;
                    break :blk ep;
                } else blk: {
                    p = std.math.add(u64, p, 1) catch return error.EngramGeometry;
                    while (!isPrime(p)) p = std.math.add(u64, p, 1) catch return error.EngramGeometry;
                    break :blk p;
                };
                h.primes[l][c] = head_p;
                const rc = computeRecip(head_p);
                h.recip[l][c] = rc.m;
                h.rshift[l][c] = rc.s;
                h.offsets[l][c] = off;
                off = std.math.add(u64, off, head_p) catch return error.EngramTableRows;
                if (off > std.math.maxInt(u32)) return error.EngramTableRows;
            }
            if (off != e.rows[l]) return error.EngramTableRows;
        }
        return h;
    }

    pub fn cols(self: *const Hash) u32 {
        return (self.max_ngram - 1) * self.heads;
    }

    inline fn hashToks(self: *const Hash, toks: [max_ngram]u64, dst_all: []u32) void {
        const nc = self.cols();
        for (0..self.n_layers) |l| {
            const dst = dst_all[l * nc ..][0..nc];
            var rolling = toks[0] *% self.mult[l][0];
            for (1..self.max_ngram) |k| {
                rolling ^= toks[k] *% self.mult[l][k];
                for (0..self.heads) |hd| {
                    const c = (k - 1) * self.heads + hd;
                    dst[c] = @intCast(fastRem(rolling, self.primes[l][c], self.recip[l][c], self.rshift[l][c]) + self.offsets[l][c]);
                }
            }
        }
    }

    /// Row ids of the n-grams ending at each of `ids`, which follow `hist` (the request's earlier
    /// compressed ids). `out` is `[ids.len][n_layers][cols]`. Look-back stops at the sequence start,
    /// where the slots read `pad`.
    pub fn rows(self: *const Hash, hist: []const u32, ids: []const u32, out: []u32) void {
        const nc = self.cols();
        const stride = self.n_layers * nc;
        std.debug.assert(out.len == ids.len * stride);
        const boundary = @min(ids.len, @as(usize, self.max_ngram - 1));
        for (0..boundary) |i| {
            const pos = hist.len + i;
            var toks: [max_ngram]u64 = undefined;
            var blocked = false;
            for (0..self.max_ngram) |s| {
                const t: u32 = if (pos < s) self.pad else if (pos - s >= hist.len) ids[pos - s - hist.len] else hist[pos - s];
                blocked = blocked or t == DEAD;
                toks[s] = if (blocked) self.pad else t;
            }
            self.hashToks(toks, out[i * stride ..][0..stride]);
        }
        // Interior steady state (`i >= max_ngram - 1`): lookback stays strictly inside `ids`
        // (`pos >= s` and `pos - s >= hist.len` hold unconditionally).
        for (boundary..ids.len) |i| {
            var toks: [max_ngram]u64 = undefined;
            var blocked = false;
            for (0..self.max_ngram) |s| {
                const t: u32 = ids[i - s];
                blocked = blocked or t == DEAD;
                toks[s] = if (blocked) self.pad else t;
            }
            self.hashToks(toks, out[i * stride ..][0..stride]);
        }
    }
};

pub const Encoding = Table.Encoding;

/// One module's table, read per lookup from the shard that holds it: e4m3 code bytes `[rows, head_dim]`
/// with one e8m0 scale byte per 32 columns `[rows, head_dim / 32]`, BF16 `[rows, head_dim]`, or
/// single-tensor `sym_i8_row` (`U8 [rows, head_dim + 2]`, `head_dim` signed `i8` codes + LE `f16` scale).
pub const Table = struct {
    /// On-disk row encoding, derived from `(sdim, w_row, head_dim)` without changing `Table`'s C-ABI layout.
    pub const Encoding = enum(u8) { fp8_e8m0, bf16, sym_i8_row };

    fd: c_int,
    rows: u64,
    head_dim: u32,
    w_off: u64,
    s_off: u64,
    /// Scale bytes a row; 0 for BF16 and `sym_i8_row` tables (single `pread` per row).
    sdim: u32,
    /// Bytes a row of `w`: `head_dim` FP8 codes, `2 * head_dim` BF16 bytes, or `head_dim + 2` `sym_i8_row` bytes.
    w_row: u32,
    /// Optional RAM-resident `[rows, sdim]` e8m0 scale table; null reads scales from `fd` at `s_off`.
    scales_buf: ?*ScaleBuf = null,
    /// Hot rows held in RAM; null reads every row from the shard.
    cache: ?*RowCache = null,
    /// Persistent worker pool for multi-part reads; null spawns threads per read.
    pool: ?*ReadPool = null,
    /// A counter of the rows `pread` from the shard, for a test to point at its own cell.
    rows_read: ?*std.atomic.Value(u64) = null,
    /// This table's gathers ride the OS page cache: the descriptor carries no `F_NOCACHE`
    /// because the host had room for the table plus `WARM_HEADROOM_BYTES` (see `engram_store`).
    page_cache: bool = false,
    /// Read-only shared whole-file `mmap` of the shard when `page_cache` holds (0 GPU wired
    /// bytes, 100% reclaimable). `null` => gathers use `pread`.
    mapped: ?*MappedBuf = null,
    /// The background page-cache warm: the whole table read once through the kept fd so the
    /// first prompt's gathers hit resident pages instead of faulting them off the SSD.
    warm_thread: ?std.Thread = null,
    warm_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    warm_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Remembered allocator + billed host plan so `disablePageCache` (e.g.
    /// `enforcePageCacheHeadroom`) can restore the `RowCache` it evicted when downgrading
    /// from `mmap` back to `F_NOCACHE=1` + `pread`.
    row_cache_gpa: ?std.mem.Allocator = null,
    row_cache_cap_rows: u64 = 0,
    cache_sdim: u32 = 0,
    had_cache: bool = false,

    /// Derived on-disk row encoding (`fp8_e8m0`, `bf16`, or `sym_i8_row`).
    pub inline fn encoding(self: *const Table) Table.Encoding {
        if (self.sdim > 0) return .fp8_e8m0;
        if (self.head_dim != 2 and self.w_row == self.head_dim +| 2) return .sym_i8_row;
        return .bf16;
    }

    pub fn hasResidentScales(self: *const Table) bool {
        return self.scales_buf != null;
    }

    pub fn residentScaleBytes(self: *const Table) u64 {
        return if (self.scales_buf) |sb| @sizeOf(ScaleBuf) + sb.data.len else 0;
    }

    /// Stream-pack scales at load. An unrepresentable table keeps its disk read path.
    /// Keeps `F_NOCACHE=1` intact and temporarily enables `F_RDAHEAD=1` on Darwin (restored to `0` in `defer`)
    /// so the one-time sequential read achieves full NVMe bandwidth without polluting the OS page cache.
    pub fn loadResidentScales(self: *Table, gpa: std.mem.Allocator) !void {
        if (self.sdim == 0 or self.rows == 0 or self.scales_buf != null) return;
        engram_store.setFdNoCache(self.fd, true);
        engram_store.setFdReadahead(self.fd, true);
        defer {
            engram_store.setFdReadahead(self.fd, false);
            engram_store.setFdNoCache(self.fd, true);
        }

        self.scales_buf = try ScaleBuf.load(gpa, self.fd, self.s_off, self.rows, self.sdim);
    }

    /// Bytes one weight row occupies on disk (`w_row`; FP8 codes or BF16 bytes).
    pub fn rowBytes(self: *const Table) u32 {
        return self.w_row;
    }

    /// Bytes the warm / page-cache eligibility must cover: every weight row plus every scale row.
    pub fn tableBytes(self: *const Table) u64 {
        return self.rows *| @as(u64, self.w_row) +| self.rows *| @as(u64, self.sdim);
    }

    /// Headroom the page-cache warm insists on beyond the table itself (32 GiB; see `engram_store`).
    pub const WARM_HEADROOM_BYTES: u64 = engram_store.WARM_HEADROOM_BYTES;

    /// True when a read-only mapping covers this table (zero-syscall mapped gather is live).
    pub inline fn isMapped(self: *const Table) bool {
        return self.mapped != null;
    }

    /// Overflow-safe bounds-checked slice `base + r * stride` inside the shard mapping.
    inline fn mappedRowSlice(self: *const Table, base: u64, r: u64, stride: usize) ?[]const u8 {
        return engram_store.mappedSlice(if (self.mapped) |mb| mb.data else null, base, r, stride);
    }

    /// Stops any running warm thread (the only reader that may touch the mapping's pages
    /// sequentially), then drops this table's refcount on the read-only mapping and clears
    /// the pointer. `munmap` runs only when the last in-flight reader releases it too.
    pub fn unmapAll(self: *Table) void {
        self.stopWarm();
        if (self.mapped) |m| {
            self.mapped = null;
            m.release();
        }
    }

    /// Switches an eligible table onto the zero-syscall mapped arm. Maps first and only
    /// evicts an existing RAM `RowCache` once the mapping succeeds, so a failed `mmap`
    /// degrades cleanly to `pread` + `RowCache`. No-op unless `page_cache` holds.
    pub fn enableMappedArm(self: *Table, gpa: std.mem.Allocator) void {
        if (!self.page_cache or !engram_store.mmap_supported) return;
        if (self.mapped == null) {
            const flen = engram_store.fileLenOf(self.fd) orelse return;
            const map = engram_store.tryMmap(self.fd, flen) orelse return;
            self.mapped = MappedBuf.create(gpa, map) catch {
                std.posix.munmap(map);
                return;
            };
        }
        if (self.cache) |c| {
            // Mapped gathers never consult the RowCache; holding both wastes live RAM.
            c.destroy();
            self.cache = null;
        }
        engram_store.adviseRandomMapped(self.mapped.?.data);
    }

    /// Re-enables `F_NOCACHE=1` on the open descriptor, unmaps the read-only mapping,
    /// disables page-cache warming, and restores the headroom-gated `RowCache` if the
    /// mapped arm had suppressed it. Afterwards gathers fall back to `pread` (and the
    /// pool) with bit-identical output.
    pub fn disablePageCache(self: *Table) void {
        self.stopWarm();
        const was_mapped = self.isMapped();
        self.unmapAll();
        if (self.fd >= 0) engram_store.setFdNoCache(self.fd, true);
        self.page_cache = false;
        if (was_mapped and self.cache == null and self.had_cache) {
            if (self.row_cache_gpa) |gpa| {
                const rows = self.row_cache_cap_rows;
                if (rows > 0 and RowCache.bytesFor(rows, self.w_row, self.cache_sdim) > 0) {
                    self.cache = RowCache.create(gpa, rows, self.w_row, self.cache_sdim) catch null;
                }
            }
        }
    }

    /// Re-checks page-cache eligibility once subsequent allocations (e.g. streamed expert
    /// slabs) are planned: if `@min(free, ram_bytes) -| upcoming` no longer covers
    /// the table plus headroom, re-enables `F_NOCACHE=1` so tight-RAM streamed hosts never
    /// warm into swap. No-op when not `page_cache` or when the override forces the warm.
    pub fn enforcePageCacheHeadroom(self: *Table, upcoming_bytes: u64, ram_bytes: u64) void {
        if (!self.page_cache) return;
        const budget_free = @min(status.getAvailableMemBytes(), ram_bytes) -| upcoming_bytes;
        if (engram_store.pageCacheEligible(budget_free, self.tableBytes())) return;
        self.disablePageCache();
    }

    /// Reads the whole table once, in the background, so the first long prompt's gathers
    /// hit resident pages instead of faulting them in off the SSD one row at a time.
    /// No-op (with a log) unless `page_cache` holds.
    pub fn startWarm(self: *Table) void {
        if (self.warm_thread != null) return;
        const total = self.tableBytes();
        if (total == 0) return;
        if (!self.page_cache) {
            log.info("[engram] table warm: skipped, {d:.1} GB needs {d:.0} GB headroom the host does not have free (page cache)\n", .{ @as(f64, @floatFromInt(total)) / 1073741824.0, @as(f64, @floatFromInt(WARM_HEADROOM_BYTES)) / 1073741824.0 });
            return;
        }
        self.warm_stop.store(false, .release);
        self.warm_bytes.store(0, .release);
        self.warm_thread = std.Thread.spawn(.{}, warmMain, .{ self, total }) catch null;
        if (self.warm_thread == null) {
            log.info("[engram] table warm: skipped - no thread\n", .{});
            return;
        }
        log.info("[engram] table warm: started, {d:.1} GB in the background (page cache)\n", .{@as(f64, @floatFromInt(total)) / 1073741824.0});
    }

    const WARM_CHUNK: usize = 8 << 20;

    /// One byte range the warm reads: the weight payload, then (when present) the scale payload.
    fn warmRegion(self: *const Table, i: usize) ?struct { off: u64, len: u64 } {
        if (self.fd < 0) return null;
        return switch (i) {
            0 => .{ .off = self.w_off, .len = self.rows *| @as(u64, self.w_row) },
            1 => if (self.sdim > 0) .{ .off = self.s_off, .len = self.rows *| @as(u64, self.sdim) } else null,
            else => null,
        };
    }

    fn warmMain(self: *Table, total: u64) void {
        // Heap-allocate the 8 MiB warm buffer: macOS secondary pthreads default to a 512 KiB stack.
        const scratch = std.heap.page_allocator.alloc(u8, WARM_CHUNK) catch {
            log.warn("[engram] table warm: aborted - failed to allocate 8 MiB scratch buffer\n", .{});
            return;
        };
        defer std.heap.page_allocator.free(scratch);
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .boot);
        var done: u64 = 0;
        var region: usize = 0;
        while (self.warmRegion(region)) |r| : (region += 1) {
            var off: u64 = 0;
            while (off < r.len) {
                if (self.warm_stop.load(.acquire)) return;
                const want: usize = @intCast(@min(r.len - off, WARM_CHUNK));
                if (!engram_store.preadExact(self.fd, scratch[0..want], r.off + off)) {
                    log.warn("[engram] table warm: stopped early after {d:.1}/{d:.1} GB (read error)\n", .{ @as(f64, @floatFromInt(done)) / 1073741824.0, @as(f64, @floatFromInt(total)) / 1073741824.0 });
                    return;
                }
                off += want;
                done += want;
                self.warm_bytes.store(done, .release);
            }
        }
        const secs: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .boot)).nanoseconds)) / 1e9;
        log.info("[engram] table warm: done, {d:.1} GB in {d:.1} s (page cache)\n", .{ @as(f64, @floatFromInt(total)) / 1073741824.0, secs });
        engram_store.adviseRandomMapped(if (self.mapped) |mb| mb.data else null);
    }

    /// Stops and joins a running warm; `close` calls it so the thread never outlives the fd/mapping.
    pub fn stopWarm(self: *Table) void {
        if (self.warm_thread) |th| {
            self.warm_stop.store(true, .release);
            th.join();
            self.warm_thread = null;
        }
    }

    pub fn close(self: *Table) void {
        self.stopWarm();
        self.unmapAll();
        self.page_cache = false;
        if (self.scales_buf) |sb| {
            self.scales_buf = null;
            sb.release();
        }
        if (self.fd >= 0) {
            _ = std.c.close(self.fd);
            self.fd = -1;
        }
    }

    /// `dtype` is the position of the stored dtype among the ones `locate` was offered.
    pub const TensorAt = engram_types.Table.TensorAt;

    /// Resolves `name` in an already-opened `CheckpointCatalog` (zero I/O, zero JSON parsing).
    pub fn locateInCatalog(catalog: *const CheckpointCatalog, name: []const u8, dtypes: []const []const u8) !TensorAt {
        const entry = catalog.get(name) orelse return error.EngramTableMissing;
        const shard = catalog.shardOf(entry);
        if (catalog.has_index) {
            if (catalog.weight_map.get(name)) |owner| {
                if (!std.mem.eql(u8, shard.name, owner)) return error.EngramTableMissing;
            }
        }
        if (std.mem.indexOfAny(u8, shard.name, "/\\") != null) return error.EngramTableMissing;
        if (entry.ndim != 2) return error.EngramTableHeader;
        const which = matchWireDtype(entry.wire_dtype, dtypes) orelse return error.EngramTableHeader;
        return .{ .file = shard.name, .start = entry.file_offset, .shape = .{ entry.shape[0], entry.shape[1] }, .dtype = which };
    }

    /// Where `name` sits: the shard the index names for it, or the first shard whose header lists it. Its stored dtype
    /// must be one of `dtypes`.
    pub fn locate(a: std.mem.Allocator, dir_path: []const u8, name: []const u8, dtypes: []const []const u8) !TensorAt {
        if (CheckpointCatalog.currentFor(dir_path)) |cat| {
            var at = try locateInCatalog(cat, name, dtypes);
            at.file = try a.dupe(u8, at.file);
            return at;
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
        defer dir.close(io);
        var named: ?[]const u8 = null;
        if (dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(256 << 20))) |raw| {
            const idx = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return error.EngramTableMissing;
            if (idx == .object) if (idx.object.get("weight_map")) |wm| if (wm == .object) if (wm.object.get(name)) |f| {
                if (f != .string) return error.EngramTableMissing;
                named = f.string;
            };
        } else |_| {}
        if (named) |file| return try inShard(a, dir_path, file, name, dtypes) orelse error.EngramTableMissing;
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
            if (try inShard(a, dir_path, try a.dupe(u8, entry.name), name, dtypes)) |t| return t;
        }
        return error.EngramTableMissing;
    }

    fn matchWireDtype(w: safetensors.WireDtype, dtypes: []const []const u8) ?usize {
        for (dtypes, 0..) |d, i| {
            if (safetensors.WireDtype.fromName(d)) |want| {
                if (want == w) return i;
            }
        }
        return null;
    }

    fn inShard(a: std.mem.Allocator, dir_path: []const u8, file: []const u8, name: []const u8, dtypes: []const []const u8) !?TensorAt {
        if (std.mem.indexOfAny(u8, file, "/\\") != null) return error.EngramTableMissing;
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, file }, 0);
        const fd = try expert_io.openHinted(path, .{ .nocache = false, .readahead_off = false });
        defer _ = std.c.close(fd);
        var header_arena = std.heap.ArenaAllocator.init(a);
        defer header_arena.deinit();
        const header = safetensors.readHeaderFd(header_arena.allocator(), fd) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.EngramTableHeader;
        const entry = header.find(name) orelse return null;
        if (entry.shape.len != 2) return error.EngramTableHeader;
        const which = matchWireDtype(entry.wire_dtype, dtypes) orelse return error.EngramTableHeader;
        return .{
            .file = file,
            .start = header.data_start + entry.offset,
            .shape = .{ @intCast(entry.shape[0]), @intCast(entry.shape[1]) },
            .dtype = which,
        };
    }

    /// The checkpoint's names of one table's code and scale tensors.
    pub const Names = engram_types.Table.Names;

    fn openShardFd(path: [:0]const u8) !c_int {
        return engram_store.openUncachedFd(path) catch {
            var buf: [2 * std.fs.max_path_bytes + 128]u8 = undefined;
            log.err("{s}\n", .{expert_io.openFailureLine(&buf, path, std.posix.errno(@as(c_int, -1)))});
            return error.FillOpenFailed;
        };
    }

    /// The table `names` resolved from an already-opened `CheckpointCatalog`.
    pub fn openFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, names: Names, rows: u64, head_dim: u32) !Table {
        if (rows > std.math.maxInt(u32)) return error.EngramTableSize;
        const w = try locateInCatalog(catalog, names.weight, &.{"F8_E4M3"});
        const s = try locateInCatalog(catalog, names.scale, &.{"F8_E8M0"});
        if (!std.mem.eql(u8, w.file, s.file)) return error.EngramTableSplit;
        if (w.shape[0] != rows or s.shape[0] != rows) return error.EngramTableSize;
        if (w.shape[1] != head_dim or s.shape[1] * 32 != head_dim) return error.EngramTableGeometry;
        const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ catalog.dir_path, w.file }, 0);
        defer gpa.free(path);
        const fd = try openShardFd(path);
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .w_off = w.start, .s_off = s.start, .sdim = head_dim / 32, .w_row = head_dim };
    }

    /// The table `names` in the checkpoint at `dir_path`.
    pub fn open(gpa: std.mem.Allocator, dir_path: []const u8, names: Names, rows: u64, head_dim: u32) !Table {
        if (rows > std.math.maxInt(u32)) return error.EngramTableSize;
        if (CheckpointCatalog.currentFor(dir_path)) |cat| {
            return openFromCatalog(gpa, cat, names, rows, head_dim);
        }
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const w = try locate(a, dir_path, names.weight, &.{"F8_E4M3"});
        const s = try locate(a, dir_path, names.scale, &.{"F8_E8M0"});
        if (!std.mem.eql(u8, w.file, s.file)) return error.EngramTableSplit;
        if (w.shape[0] != rows or s.shape[0] != rows) return error.EngramTableSize;
        if (w.shape[1] != head_dim or s.shape[1] * 32 != head_dim) return error.EngramTableGeometry;
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, w.file }, 0);
        // Rows are read at random: bypass OS page cache and disable read-ahead.
        const fd = try openShardFd(path);
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .w_off = w.start, .s_off = s.start, .sdim = head_dim / 32, .w_row = head_dim };
    }

    /// The BF16 table `name` resolved from an already-opened `CheckpointCatalog`.
    pub fn openBf16FromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) !Table {
        if (rows > std.math.maxInt(u32)) return error.EngramTableSize;
        const w = try locateInCatalog(catalog, name, &.{"BF16"});
        if (w.shape[0] != rows) return error.EngramTableSize;
        if (w.shape[1] != head_dim) return error.EngramTableGeometry;
        const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ catalog.dir_path, w.file }, 0);
        defer gpa.free(path);
        const fd = try openShardFd(path);
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .w_off = w.start, .s_off = 0, .sdim = 0, .w_row = 2 * head_dim };
    }

    /// The BF16 table `name` (`[rows, head_dim]`, no scales) in the checkpoint at `dir_path`.
    pub fn openBf16(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) !Table {
        if (rows > std.math.maxInt(u32)) return error.EngramTableSize;
        if (CheckpointCatalog.currentFor(dir_path)) |cat| {
            return openBf16FromCatalog(gpa, cat, name, rows, head_dim);
        }
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const w = try locate(a, dir_path, name, &.{"BF16"});
        if (w.shape[0] != rows) return error.EngramTableSize;
        if (w.shape[1] != head_dim) return error.EngramTableGeometry;
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, w.file }, 0);
        const fd = try openShardFd(path);
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .w_off = w.start, .s_off = 0, .sdim = 0, .w_row = 2 * head_dim };
    }

    fn openSingleTensorRow(gpa: std.mem.Allocator, dir_path: []const u8, w: TensorAt, rows: u64, head_dim: u32, enc: Table.Encoding) !Table {
        if (head_dim == 0) return error.EngramTableGeometry;
        if (rows > std.math.maxInt(u32)) return error.EngramTableSize;
        if (w.shape[0] != rows) return error.EngramTableSize;
        const w_row: u32 = switch (enc) {
            .bf16 => blk: {
                if (w.shape[1] != head_dim) return error.EngramTableGeometry;
                break :blk std.math.mul(u32, head_dim, 2) catch return error.EngramTableGeometry;
            },
            .sym_i8_row => blk: {
                // Reject head_dim == 2 so `head_dim + 2` never aliases BF16's `2 * head_dim`.
                if (head_dim == 2) return error.EngramTableGeometry;
                const wr = std.math.add(u32, head_dim, 2) catch return error.EngramTableGeometry;
                if (w.shape[1] != wr) return error.EngramTableGeometry;
                break :blk wr;
            },
            .fp8_e8m0 => return error.EngramTableHeader,
        };
        const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir_path, w.file }, 0);
        defer gpa.free(path);
        const fd = try openShardFd(path);
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .w_off = w.start, .s_off = 0, .sdim = 0, .w_row = w_row };
    }

    /// The `sym_i8_row` table `name` (`U8 [rows, head_dim + 2]`: `i8` codes + LE `f16` scale) from an opened catalog.
    pub fn openSymI8RowFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) !Table {
        const w = try locateInCatalog(catalog, name, &.{"U8"});
        return openSingleTensorRow(gpa, catalog.dir_path, w, rows, head_dim, .sym_i8_row);
    }

    /// The `sym_i8_row` table `name` (`U8 [rows, head_dim + 2]`: `i8` codes + LE `f16` scale) in `dir_path`.
    pub fn openSymI8Row(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) !Table {
        if (CheckpointCatalog.currentFor(dir_path)) |cat| {
            return openSymI8RowFromCatalog(gpa, cat, name, rows, head_dim);
        }
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const w = try locate(arena.allocator(), dir_path, name, &.{"U8"});
        return openSingleTensorRow(gpa, dir_path, w, rows, head_dim, .sym_i8_row);
    }

    /// Auto-detects `BF16 [rows, head_dim]` vs `sym_i8_row` (`U8 [rows, head_dim + 2]`) from an opened catalog.
    pub fn openAutoFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) !Table {
        const w = try locateInCatalog(catalog, name, &.{ "BF16", "U8" });
        const enc: Table.Encoding = switch (w.dtype) {
            0 => .bf16,
            1 => .sym_i8_row,
            else => return error.EngramTableHeader,
        };
        return openSingleTensorRow(gpa, catalog.dir_path, w, rows, head_dim, enc);
    }

    /// Auto-detects `BF16 [rows, head_dim]` vs `sym_i8_row` (`U8 [rows, head_dim + 2]`) in `dir_path`.
    pub fn openAuto(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) !Table {
        if (CheckpointCatalog.currentFor(dir_path)) |cat| {
            return openAutoFromCatalog(gpa, cat, name, rows, head_dim);
        }
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const w = try locate(arena.allocator(), dir_path, name, &.{ "BF16", "U8" });
        const enc: Table.Encoding = switch (w.dtype) {
            0 => .bf16,
            1 => .sym_i8_row,
            else => return error.EngramTableHeader,
        };
        return openSingleTensorRow(gpa, dir_path, w, rows, head_dim, enc);
    }

    /// Rows `ids` as they sit on disk (host only, any thread).
    pub const Raw = engram_types.Table.Raw;

    /// Caller-owned Cooler buffers whose packed bytes the cache or TP exchange fills in place.
    const Packed = engram_types.Table.Packed;

    pub const Input = engram_types.Table.Input;

    fn stagingArray(dtype: mlx.mlx_dtype, shape: []const c_int, len: usize, bytes: *[]align(4) u8) !mlx.mlx_array {
        const core = @import("tensor/core.zig");
        const page = std.heap.pageSize();
        var allocation: ?*anyopaque = null;
        if (std.c.posix_memalign(&allocation, page, std.mem.alignForward(usize, @max(len, 1), page)) != 0) return error.OutOfMemory;
        errdefer std.c.free(allocation);
        const ptr: [*]align(4) u8 = @ptrCast(@alignCast(allocation.?));
        const arr = try core.wrapMapped(ptr, dtype, shape, allocation, std.c.free);
        bytes.* = ptr[0..len];
        return core.handle(arr);
    }

    fn allocPacked(self: *const Table, n: usize, raw: *Raw) !Packed {
        const rows: c_int = @intCast(n);
        // Both layers can wait here. Wrap their host staging itself, outside the planned forward arena.
        const wa = try stagingArray(.uint32, &.{ rows, @intCast(self.head_dim / 4) }, n * self.w_row, &raw.w);
        errdefer _ = mlx.mlx_array_free(wa);
        const sa = try stagingArray(.uint8, &.{ rows, @intCast(self.sdim) }, n * self.sdim, &raw.s);
        return .{ .w = wa, .s = sa };
    }

    fn allocRaw(self: *const Table, gpa: std.mem.Allocator, n: usize) !Raw {
        const w = try gpa.alignedAlloc(u8, .@"4", n * self.w_row);
        errdefer gpa.free(w);
        return .{ .w = w, .s = try gpa.alignedAlloc(u8, .@"4", n * self.sdim) };
    }

    /// Collective on the calling thread. Every rank supplies the same ids at a drained TP boundary.
    pub fn readSharded(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, ex: ShardExchange) !Raw {
        try shardValidate(ex);
        if (ex.size == 1) return self.read(gpa, ids);
        const shard = Shard.init(self, gpa, ids, ex, .{}) catch |err| {
            return shardAbortVote(ex, gpa, err);
        };
        defer shard.deinit(gpa);
        return shard.exchange(self, gpa, ex);
    }

    /// Fast inline path: if every row of `ids` is already in `RowCache`, copies them immediately without waking
    /// `ReadPool` or touching SSD. Returns `null` on any miss (or if caching is disabled), leaving cache stats
    /// untouched so the caller can fall back to `read` without double-counting.
    pub fn tryReadCached(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) !?Raw {
        const cache = self.cache orelse return null;
        const scales_ram = self.scales_buf;
        if (self.sdim > 0 and cache.sl == 0 and scales_ram == null) return null;
        const hit = (try cache.tryLookupAllAllocWithScales(gpa, ids, self.w_row, scales_ram, self.sdim)) orelse return null;
        return .{ .w = hit.w, .s = hit.s };
    }

    /// Each distinct id is read once, from the cache or the shard, and copied to every position that holds it.
    pub fn read(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) !Raw {
        return self.readWithCtx(gpa, ids, .{});
    }

    const ReadCtx = struct {
        core: ?*PoolCore = null,
        stop: ?*const std.atomic.Value(bool) = null,
        table_mu: ?*std.Io.Mutex = null,
        diag: ?*InFlightDiag = null,
        layer: usize = 0,
        imminent: bool = false,
    };

    fn readWithCtx(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, ctx: ReadCtx) !Raw {
        const io = std.Io.Threaded.global_single_threaded.io();
        const Snap = struct {
            fd: c_int,
            rows: u64,
            w_off: u64,
            s_off: u64,
            sdim: u32,
            w_row: u32,
            scales_buf: ?*ScaleBuf,
            cache: ?*RowCache,
            pool: ?*ReadPool,
            rows_read: ?*std.atomic.Value(u64),
            mapped: ?*MappedBuf = null,
            page_cache: bool,
        };
        const snap: Snap = blk: {
            if (ctx.table_mu) |mu| mu.lockUncancelable(io);
            defer if (ctx.table_mu) |mu| mu.unlock(io);
            if (ctx.stop) |s| if (s.load(.acquire)) return error.EngramRead;
            const sb = self.scales_buf;
            if (sb) |b| b.retain();
            // Retain the mapping under table_mu so concurrent unmapAll()/close()/disablePageCache()
            // cannot munmap pages while this snapshot is in flight.
            const mb = self.mapped;
            if (mb) |m| m.retain();
            break :blk .{
                .fd = self.fd,
                .rows = self.rows,
                .w_off = self.w_off,
                .s_off = self.s_off,
                .sdim = self.sdim,
                .w_row = self.w_row,
                .scales_buf = sb,
                .cache = self.cache,
                .pool = if (ctx.core != null or ctx.table_mu != null) null else self.pool,
                .rows_read = self.rows_read,
                .mapped = mb,
                .page_cache = self.page_cache,
            };
        };
        defer if (snap.scales_buf) |sb| sb.release();
        defer if (snap.mapped) |mb| mb.release();

        const n = ids.len;
        const w = try gpa.alignedAlloc(u8, .@"4", n * snap.w_row);
        errdefer gpa.free(w);
        const sc = try gpa.alignedAlloc(u8, .@"4", n * snap.sdim);
        errdefer gpa.free(sc);

        const cache = snap.cache orelse {
            if (n <= 1) {
                try readIntoSnap(snap.fd, snap.rows, snap.w_off, snap.s_off, snap.w_row, snap.sdim, snap.scales_buf, snap.pool, snap.rows_read, snap.mapped, snap.page_cache, ctx, ids, null, w, sc);
                return .{ .w = w, .s = sc };
            }
            var stack_only: [16 * MAX_COLS]u32 = undefined;
            const heap_only = if (n > stack_only.len) try gpa.alloc(u32, n) else null;
            defer if (heap_only) |h| gpa.free(h);
            const only = heap_only orelse stack_only[0..n];
            var stack_keys: [RADIX_SORT_MIN]u64 = undefined;
            const heap_both: ?[]u64 = if (n >= RADIX_SORT_MIN and n <= std.math.maxInt(u32)) gpa.alloc(u64, 2 * n) catch null else null;
            defer if (heap_both) |b| gpa.free(b);
            var unique_n: usize = n;
            var repeat_pairs: []const u64 = &.{};
            if (n < RADIX_SORT_MIN) {
                const keys = stack_keys[0..n];
                for (ids, keys, 0..) |id, *key, i| key.* = (@as(u64, id) << 32) | @as(u64, i);
                if (n <= 32) {
                    std.sort.insertion(u64, keys, {}, std.sort.asc(u64));
                } else {
                    std.mem.sortUnstable(u64, keys, {}, std.sort.asc(u64));
                }
                const d = dedupPackedKeys(keys, only);
                unique_n = d.unique;
                repeat_pairs = keys[0..d.repeats];
            } else if (heap_both) |both| {
                const src = both[0..n];
                const dst = both[n..];
                var diff_id: u32 = 0;
                const first_id = ids[0];
                for (ids, src, 0..) |id, *key, i| {
                    key.* = (@as(u64, id) << 32) | @as(u64, i);
                    diff_id |= id ^ first_id;
                }
                const sorted = radixSortPackedKeys(src, dst, diff_id);
                const d = dedupPackedKeys(sorted, only);
                unique_n = d.unique;
                repeat_pairs = sorted[0..d.repeats];
            } else {
                // Out of memory for radix scratch: sort positions in-place and read every position.
                Stripe.fillIotaU32(only);
                sortPositionsByRowId(ids, only);
            }
            try readIntoSnap(snap.fd, snap.rows, snap.w_off, snap.s_off, snap.w_row, snap.sdim, snap.scales_buf, snap.pool, snap.rows_read, snap.mapped, snap.page_cache, ctx, ids, only[0..unique_n], w, sc);
            if (repeat_pairs.len > 0) scatterRepeatPairs(snap.w_row, snap.sdim, repeat_pairs, w, sc);
            return .{ .w = w, .s = sc };
        };

        const scales_ram = snap.scales_buf;
        var stack_missed: [16 * MAX_COLS]u32 = undefined;
        const heap_missed = if (n > stack_missed.len) try gpa.alloc(u32, n) else null;
        defer if (heap_missed) |h| gpa.free(h);
        const missed = heap_missed orelse stack_missed[0..n];
        var k: usize = 0;
        {
            if (ctx.table_mu) |mu| mu.lockUncancelable(io);
            defer if (ctx.table_mu) |mu| mu.unlock(io);
            if (ctx.stop) |s| if (s.load(.acquire)) return error.EngramRead;
            k = cache.lookupWithScales(ids, w, sc, missed, scales_ram, snap.sdim);
        }
        if (k == 0) return .{ .w = w, .s = sc };

        var stack_keys: [RADIX_SORT_MIN]u64 = undefined;
        const heap_both: ?[]u64 = if (k >= RADIX_SORT_MIN and k <= std.math.maxInt(u32)) gpa.alloc(u64, 2 * k) catch null else null;
        defer if (heap_both) |b| gpa.free(b);
        var unique_k: usize = k;
        var repeat_pairs: []const u64 = &.{};
        if (k > 1) {
            if (k < RADIX_SORT_MIN) {
                const keys = stack_keys[0..k];
                for (missed[0..k], keys) |pos, *key| key.* = (@as(u64, ids[pos]) << 32) | pos;
                if (k <= 32) {
                    std.sort.insertion(u64, keys, {}, std.sort.asc(u64));
                } else {
                    std.mem.sortUnstable(u64, keys, {}, std.sort.asc(u64));
                }
                const d = dedupPackedKeys(keys, missed[0..k]);
                unique_k = d.unique;
                repeat_pairs = keys[0..d.repeats];
            } else if (heap_both) |both| {
                const src = both[0..k];
                const dst = both[k..];
                var diff_id: u32 = 0;
                const first_id = ids[missed[0]];
                for (missed[0..k], src) |pos, *key| {
                    const id = ids[pos];
                    key.* = (@as(u64, id) << 32) | pos;
                    diff_id |= id ^ first_id;
                }
                const sorted = radixSortPackedKeys(src, dst, diff_id);
                const d = dedupPackedKeys(sorted, missed[0..k]);
                unique_k = d.unique;
                repeat_pairs = sorted[0..d.repeats];
            } else {
                // Out of memory for radix scratch: sort missed positions in-place and read all k positions.
                sortPositionsByRowId(ids, missed[0..k]);
            }
        }
        try readIntoSnap(snap.fd, snap.rows, snap.w_off, snap.s_off, snap.w_row, snap.sdim, snap.scales_buf, snap.pool, snap.rows_read, snap.mapped, snap.page_cache, ctx, ids, missed[0..unique_k], w, sc);
        {
            if (ctx.table_mu) |mu| mu.lockUncancelable(io);
            defer if (ctx.table_mu) |mu| mu.unlock(io);
            if (ctx.stop) |s| if (s.load(.acquire)) return error.EngramRead;
            cache.insert(ids, missed[0..unique_k], w, sc);
        }
        if (repeat_pairs.len > 0) scatterRepeatPairs(snap.w_row, snap.sdim, repeat_pairs, w, sc);
        return .{ .w = w, .s = sc };
    }

    const RADIX_SORT_MIN: usize = 512;

    /// Sorts `keys` (`(id << 32) | pos`) ascending using 11-bit LSD radix sort on the upper 32 bits
    /// (preserving ascending `pos` on ties), returning the slice holding the sorted keys (`keys` or `scratch`).
    fn radixSortPackedKeys(keys: []u64, scratch: []u64, diff_id: u32) []u64 {
        std.debug.assert(keys.len == scratch.len);
        if (diff_id == 0) return keys;
        const bits = 11;
        const buckets = 1 << bits;
        const mask = buckets - 1;
        var src = keys;
        var dst = scratch;
        var shift: u7 = 32;
        while (shift < 64 and (diff_id >> @as(u5, @intCast(shift - 32))) != 0) : (shift += bits) {
            const id_sh: u5 = @intCast(shift - 32);
            if (((diff_id >> id_sh) & mask) == 0) continue;
            const sh: u6 = @intCast(shift);
            var count: [buckets]u32 = @splat(0);
            for (src) |key| count[@intCast((key >> sh) & mask)] += 1;
            var sum: u32 = 0;
            for (&count) |*c| {
                const k = c.*;
                c.* = sum;
                sum += k;
            }
            for (src) |key| {
                const d: usize = @intCast((key >> sh) & mask);
                dst[count[d]] = key;
                count[d] += 1;
            }
            std.mem.swap([]u64, &src, &dst);
        }
        return src;
    }

    /// Linearly deduplicates sorted packed `(id << 32) | pos` keys: writes the earliest position of each
    /// distinct id to `unique_out[0..unique]` (in ascending id order) and compacts repeat
    /// `(src_pos << 32) | dst_pos` pairs in-place into `sorted_keys[0..repeats]`.
    fn dedupPackedKeys(sorted_keys: []u64, unique_out: []u32) struct { unique: usize, repeats: usize } {
        var u: usize = 0;
        var r: usize = 0;
        var prev_id: u32 = 0;
        var src_pos: u32 = 0;
        for (sorted_keys, 0..) |key, j| {
            const id: u32 = @truncate(key >> 32);
            const pos: u32 = @truncate(key);
            if (j == 0 or id != prev_id) {
                prev_id = id;
                src_pos = pos;
                unique_out[u] = pos;
                u += 1;
            } else {
                // Invariant: u >= 1 and u + r == j, so r < j (safe in-place write).
                sorted_keys[r] = (@as(u64, src_pos) << 32) | pos;
                r += 1;
            }
        }
        return .{ .unique = u, .repeats = r };
    }

    fn scatterRepeatPairs(wl: u32, sl: u32, pairs: []const u64, w: []u8, sc: []u8) void {
        for (pairs) |pair| {
            const src_pos: usize = @as(u32, @truncate(pair >> 32));
            const dst_pos: usize = @as(u32, @truncate(pair));
            if (wl > 0) io_util.fastCopy(w[dst_pos * wl ..][0..wl], w[src_pos * wl ..][0..wl]);
            if (sl > 0) io_util.fastCopy(sc[dst_pos * sl ..][0..sl], sc[src_pos * sl ..][0..sl]);
        }
    }

    /// Reads `ids[i]` into row i of `w` and `sc` for every i of `only` (all of them when null).
    fn readInto(self: *const Table, ids: []const u32, only: ?[]const u32, w: []u8, sc: []u8) !void {
        return readIntoSnap(self.fd, self.rows, self.w_off, self.s_off, self.w_row, self.sdim, self.scales_buf, self.pool, self.rows_read, self.mapped, self.page_cache, .{}, ids, only, w, sc);
    }

    const IMMINENT_NARROW_THREADS: usize = 32;

    /// Parallel reader count for a narrow imminent batch (`n` unique misses): gives each miss its own
    /// worker up to `IMMINENT_NARROW_THREADS` (32, matching M5 Ultra's 32 CPU cores) while never dropping
    /// below `readPartsFor(n, disk_scales)` when `n > 192` (e.g. `c=4/8` verify).
    fn imminentPartsFor(n: usize, disk_scales: bool) usize {
        return @max(@min(engram_store.imminentReadParts(n), IMMINENT_NARROW_THREADS), readPartsFor(n, disk_scales));
    }

    fn readIntoSnap(
        fd: c_int,
        rows: u64,
        w_off: u64,
        s_off: u64,
        w_row: u32,
        sdim: u32,
        scales_buf: ?*ScaleBuf,
        pool: ?*ReadPool,
        rows_read: ?*std.atomic.Value(u64),
        mapped: ?*MappedBuf,
        page_cache: bool,
        ctx: ReadCtx,
        ids: []const u32,
        only: ?[]const u32,
        w: []u8,
        sc: []u8,
    ) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const n = if (only) |o| o.len else ids.len;
        {
            if (ctx.table_mu) |mu| mu.lockUncancelable(io);
            defer if (ctx.table_mu) |mu| mu.unlock(io);
            if (ctx.stop) |s| if (s.load(.acquire)) return error.EngramRead;
            if (rows_read) |c| _ = c.fetchAdd(n, .monotonic);
        }
        var job: Job = .{
            .fd = fd,
            .rows = rows,
            .w_off = w_off,
            .s_off = s_off,
            .w_row = w_row,
            .sdim = sdim,
            .scales_buf = scales_buf,
            .pool = pool,
            .core = ctx.core,
            .stop = ctx.stop,
            .diag = ctx.diag,
            .layer = ctx.layer,
            .ids = ids,
            .only = only,
            .w = w,
            .s = sc,
            .mapped = mapped,
            .coalesce = mapped == null and n >= WIDE_READ_ROWS,
        };
        if (n == 0) return;
        if (mapped != null) return job.readRange(0, n, engram_store.mapChunkCount(n));
        const disk_scales = sdim > 0 and scales_buf == null;
        if (n >= WIDE_READ_ROWS and builtin.os.tag.isDarwin()) {
            // F_NOCACHE already tells us to use SSD queue depth from the first row.
            if (engram_store.wideReadParts(n, disk_scales, page_cache)) |parts|
                return job.readRange(0, n, parts);
            return job.readWide(n, expert_io.processDiskBytesRead);
        }
        // A narrow imminent forward (c=1 plain, c=1/grouped verify) has only layer 0 to hide its
        // first span. Cap narrow imminent reads at 32 workers (matching M5 Ultra's 32 CPU cores)
        // to avoid 64-thread oversubscription/wakeup latency while dynamic work-stealing removes
        // straggler tail stalls; for wide narrow batches (n > 192 misses, e.g. c=4/8 verify),
        // floor at `readPartsFor` so imminent reads never use fewer workers than non-imminent ones.
        const parts = if (ctx.imminent)
            imminentPartsFor(n, disk_scales)
        else
            readPartsFor(n, disk_scales);
        return job.readRange(0, n, parts);
    }

    /// IEEE round-to-nearest-even `f32 -> bf16` bit conversion for finite values.
    inline fn f32ToBf16Bits(x: f32) u16 {
        const u: u32 = @bitCast(x);
        const round_bias: u32 = 0x7fff + ((u >> 16) & 1);
        return @truncate((u +% round_bias) >> 16);
    }

    inline fn f32Vec8ToBf16Bits(v: @Vector(8, f32)) @Vector(8, u16) {
        const u: @Vector(8, u32) = @bitCast(v);
        const one: @Vector(8, u32) = @splat(1);
        const sh16: @Vector(8, u5) = @splat(16);
        const bias: @Vector(8, u32) = @as(@Vector(8, u32), @splat(0x7fff)) + ((u >> sh16) & one);
        return @truncate((u +% bias) >> sh16);
    }

    fn dequantSymI8RowInto(comptime target_dt: mlx.mlx_dtype, raw_w: []const u8, n: usize, d: usize, w_row: usize, out: []u8) void {
        const elem_bytes: usize = if (target_dt == .float32) 4 else 2;
        const V8i8 = @Vector(8, i8);
        const V8f32 = @Vector(8, f32);
        const f16_max_v: V8f32 = @splat(65504.0);
        const f16_min_v: V8f32 = @splat(-65504.0);
        for (0..n) |r| {
            const src_row = raw_w[r * w_row ..][0..w_row];
            const dst_row = out[r * d * elem_bytes ..][0 .. d * elem_bytes];
            const sc_bits = std.mem.readInt(u16, src_row[d..][0..2], .little);
            const sc_f16: f16 = @bitCast(sc_bits);
            const scale: f32 = if (std.math.isFinite(sc_f16)) @floatCast(sc_f16) else 0.0;
            if (scale == 0.0) {
                @memset(dst_row, 0);
                continue;
            }
            const sv: V8f32 = @splat(scale);
            var c: usize = 0;
            while (c + 8 <= d) : (c += 8) {
                const raw8: [8]u8 = src_row[c..][0..8].*;
                const q8: V8i8 = @bitCast(raw8);
                const v8: V8f32 = @as(V8f32, @floatFromInt(q8)) * sv;
                switch (target_dt) {
                    .float32 => {
                        const arr: [8]f32 = v8;
                        @memcpy(dst_row[c * 4 ..][0..32], std.mem.asBytes(&arr));
                    },
                    .bfloat16 => {
                        const b8: [8]u16 = f32Vec8ToBf16Bits(v8);
                        if (comptime builtin.cpu.arch.endian() == .little) {
                            @memcpy(dst_row[c * 2 ..][0..16], std.mem.asBytes(&b8));
                        } else {
                            for (b8, 0..) |bits, j| std.mem.writeInt(u16, dst_row[(c + j) * 2 ..][0..2], bits, .little);
                        }
                    },
                    .float16 => {
                        const clamped = @min(@max(v8, f16_min_v), f16_max_v);
                        const h8: [8]f16 = @as(@Vector(8, f16), @floatCast(clamped));
                        if (comptime builtin.cpu.arch.endian() == .little) {
                            @memcpy(dst_row[c * 2 ..][0..16], std.mem.asBytes(&h8));
                        } else {
                            for (h8, 0..) |h, j| std.mem.writeInt(u16, dst_row[(c + j) * 2 ..][0..2], @bitCast(h), .little);
                        }
                    },
                    else => unreachable,
                }
            }
            while (c < d) : (c += 1) {
                const qi: i8 = @bitCast(src_row[c]);
                const val: f32 = @as(f32, @floatFromInt(qi)) * scale;
                switch (target_dt) {
                    .float32 => @memcpy(dst_row[c * 4 ..][0..4], std.mem.asBytes(&val)),
                    .bfloat16 => std.mem.writeInt(u16, dst_row[c * 2 ..][0..2], f32ToBf16Bits(val), .little),
                    .float16 => {
                        const h: f16 = @floatCast(std.math.clamp(val, -65504.0, 65504.0));
                        std.mem.writeInt(u16, dst_row[c * 2 ..][0..2], @bitCast(h), .little);
                    },
                    else => unreachable,
                }
            }
        }
    }

    fn dequantSymI8RowParallel(comptime target_dt: mlx.mlx_dtype, raw_w: []const u8, n: usize, d: usize, w_row: usize, out: []u8) void {
        const parts = hostParts(n);
        if (parts <= 1) {
            dequantSymI8RowInto(target_dt, raw_w, n, d, w_row, out);
            return;
        }
        const elem_bytes: usize = if (target_dt == .float32) 4 else 2;
        const out_row = d * elem_bytes;
        const Ctx = struct {
            raw_w: []const u8,
            out: []u8,
            n: usize,
            d: usize,
            w_row: usize,
            out_row: usize,

            fn run(c: *const @This(), part: usize, nparts: usize) void {
                const b = partBounds(0, c.n, part, nparts);
                const count = b.hi - b.lo;
                if (count == 0) return;
                dequantSymI8RowInto(
                    target_dt,
                    c.raw_w[b.lo * c.w_row ..][0 .. count * c.w_row],
                    count,
                    c.d,
                    c.w_row,
                    c.out[b.lo * c.out_row ..][0 .. count * c.out_row],
                );
            }
        };
        const ctx: Ctx = .{ .raw_w = raw_w, .out = out, .n = n, .d = d, .w_row = w_row, .out_row = out_row };
        fanOut(parts, &ctx, Ctx.run);
    }

    fn dequantSymI8RowAs(self: *const Table, raw_w: []const u8, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        const d: usize = self.head_dim;
        const w_row: usize = self.w_row;
        const need_src = std.math.mul(usize, n, w_row) catch return error.EngramRead;
        if (raw_w.len < need_src) return error.EngramRead;
        const rows: c_int = @intCast(n);
        const cols: c_int = @intCast(d);
        const direct_dt: mlx.mlx_dtype = switch (dt) {
            .float32, .bfloat16, .float16 => dt,
            else => .float32,
        };
        const elem_bytes: usize = if (direct_dt == .float32) 4 else 2;
        const total_bytes = std.math.mul(usize, std.math.mul(usize, n, d) catch return error.EngramRead, elem_bytes) catch return error.EngramRead;
        var stack_buf: [64 * 1024]u8 align(4) = undefined;
        const heap_buf: ?[]align(4) u8 = if (total_bytes > stack_buf.len)
            try std.heap.c_allocator.alignedAlloc(u8, .@"4", total_bytes)
        else
            null;
        defer if (heap_buf) |hb| std.heap.c_allocator.free(hb);
        const out = heap_buf orelse stack_buf[0..total_bytes];
        if (n > 0) switch (direct_dt) {
            .float32 => dequantSymI8RowParallel(.float32, raw_w, n, d, w_row, out),
            .bfloat16 => dequantSymI8RowParallel(.bfloat16, raw_w, n, d, w_row, out),
            .float16 => dequantSymI8RowParallel(.float16, raw_w, n, d, w_row, out),
            else => unreachable,
        };
        const va = try mlx.newData(out.ptr, &[_]c_int{ rows, cols }, direct_dt);
        if (direct_dt == dt) return va;
        defer _ = mlx.mlx_array_free(va);
        var wide = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(wide);
        try mlx.check(mlx.mlx_astype(&wide, va, dt, s));
        return wide;
    }

    /// The first `n` rows of `raw` dequantized to `dt`: `[n, head_dim]` (the caller frees).
    pub fn dequantAs(self: *const Table, raw: Raw, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        const rows: c_int = @intCast(n);
        if (self.sdim == 0) {
            if (self.encoding() == .sym_i8_row) return self.dequantSymI8RowAs(raw.w, n, dt, s);
            const va = try mlx.newData(raw.w.ptr, &[_]c_int{ rows, @intCast(self.head_dim) }, .bfloat16);
            if (dt == .bfloat16) return va;
            defer _ = mlx.mlx_array_free(va);
            var wide = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(wide);
            try mlx.check(mlx.mlx_astype(&wide, va, dt, s));
            return wide;
        }
        const wa = try mlx.newData(raw.w.ptr, &[_]c_int{ rows, @intCast(self.head_dim / 4) }, .uint32);
        defer _ = mlx.mlx_array_free(wa);
        const sa = try mlx.newData(raw.s.ptr, &[_]c_int{ rows, @intCast(self.sdim) }, .uint8);
        defer _ = mlx.mlx_array_free(sa);
        return (Packed{ .w = wa, .s = sa }).dequant(dt, s);
    }

    /// The first `n` rows of `raw` dequantized: f32 `[n, head_dim]` (the caller frees).
    pub fn dequant(self: *const Table, raw: Raw, n: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        return self.dequantAs(raw, n, .float32, s);
    }

    /// Rows `ids`, dequantized to `dt`: `[ids.len, head_dim]` (the caller frees).
    pub fn gatherAs(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        if (mlx.engine.dryOn()) return self.dequantDryAs(gpa, ids.len, dt, s);
        const raw = try self.read(gpa, ids);
        defer raw.deinit(gpa);
        return self.dequantAs(raw, ids.len, dt, s);
    }

    /// Rows `ids`, dequantized: f32 `[ids.len, head_dim]` (the caller frees).
    pub fn gather(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, s: mlx.mlx_stream) !mlx.mlx_array {
        return self.gatherAs(gpa, ids, .float32, s);
    }

    /// Dry recording of `gatherAs` for `n` rows: materializes zeroed host slices of exact byte size without SSD reads.
    pub fn dequantDryAs(self: *const Table, gpa: std.mem.Allocator, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        const w = try gpa.alignedAlloc(u8, .@"4", n * self.w_row);
        defer gpa.free(w);
        @memset(w, 0);
        const sc = try gpa.alignedAlloc(u8, .@"4", n * self.sdim);
        defer gpa.free(sc);
        @memset(sc, 0);
        return self.dequantAs(.{ .w = w, .s = sc }, n, dt, s);
    }

    /// Dry recording of `gather` for `n` rows: materializes zeroed host slices of exact byte size without SSD reads.
    pub fn dequantDry(self: *const Table, gpa: std.mem.Allocator, n: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        return self.dequantDryAs(gpa, n, .float32, s);
    }

    /// Snapshot of scalar table metadata for shard `pread`s; never dereferences `*const Table` or `*RowCache`.
    const Job = struct {
        /// Maximum inter-row byte gap and total byte span to coalesce consecutive ascending sorted
        /// `pread`s on wide unmapped batches (`n >= WIDE_READ_ROWS`). Measured on M5 Ultra NVMe:
        /// cuts random syscalls ~17.5% at 80k rows with zero extra bandwidth saturation.
        const COALESCE_MAX_GAP: u64 = 256 << 10;
        const COALESCE_MAX_SPAN: usize = 256 << 10;
        /// Dynamic work-stealing chunk size for wide coalesced `pread` batches so straggling
        /// `pread` threads competing with Metal/RDMA never stall the batch tail.
        const STEAL_CHUNK: usize = 256;

        fn stealChunkFor(is_mapped: bool, coalesce: bool, count: usize, parts: usize) usize {
            if (is_mapped or parts <= 1 or count <= parts) return 0;
            if (!coalesce) return 1;
            if (count < parts * 64) return 0;
            return @min(STEAL_CHUNK, @max(@as(usize, 32), count / (parts * 4)));
        }

        fd: c_int,
        rows: u64,
        w_off: u64,
        s_off: u64,
        w_row: u32,
        sdim: u32,
        scales_buf: ?*ScaleBuf = null,
        pool: ?*ReadPool = null,
        core: ?*PoolCore = null,
        stop: ?*const std.atomic.Value(bool) = null,
        diag: ?*InFlightDiag = null,
        layer: usize = 0,
        ids: []const u32,
        only: ?[]const u32 = null,
        w: []u8,
        s: []u8,
        mapped: ?*MappedBuf = null,
        coalesce: bool = false,
        bad: std.atomic.Value(bool) = .init(false),

        fn fromTable(t: *const Table, ids: []const u32, only: ?[]const u32, w: []u8, s: []u8) Job {
            const sb = t.scales_buf;
            if (sb) |b| b.retain();
            const mb = t.mapped;
            if (mb) |m| m.retain();
            return .{
                .fd = t.fd,
                .rows = t.rows,
                .w_off = t.w_off,
                .s_off = t.s_off,
                .w_row = t.w_row,
                .sdim = t.sdim,
                .scales_buf = sb,
                .pool = t.pool,
                .ids = ids,
                .only = only,
                .w = w,
                .s = s,
                .mapped = mb,
            };
        }

        /// Drops retained references acquired by `fromTable`; idempotent.
        fn deinit(self: *Job) void {
            if (self.mapped) |mb| {
                self.mapped = null;
                mb.release();
            }
            if (self.scales_buf) |sb| {
                self.scales_buf = null;
                sb.release();
            }
        }

        const RangeTask = struct {
            next_row: std.atomic.Value(usize) align(2 * std.atomic.cache_line) = .init(0),
            job: *Job align(std.atomic.cache_line),
            start: usize,
            end: usize,
            steal_chunk: usize = 0,

            fn runPart(raw: *anyopaque, k: usize, parts: usize, slot_idx: usize) bool {
                const self: *RangeTask = @ptrCast(@alignCast(raw));
                var scratch: ?[]u8 = null;
                defer if (scratch) |buf| std.heap.page_allocator.free(buf);
                if (self.steal_chunk == 0) {
                    const b = partBounds(self.start, self.end, k, parts);
                    return self.job.runWithScratch(b.lo, b.hi, slot_idx, &scratch);
                }
                const chunk = self.steal_chunk;
                if (self.job.diag) |d| d.beginBatch(slot_idx, self.job.layer);
                defer if (self.job.diag) |d| d.end(slot_idx);
                var op_idx: usize = 0;
                while (!self.job.isStopped()) {
                    const lo = self.next_row.fetchAdd(chunk, .monotonic);
                    if (lo >= self.end) return true;
                    const hi = @min(lo + chunk, self.end);
                    if (!self.job.runPreadRange(lo, hi, slot_idx, &op_idx, &scratch)) return false;
                }
                return false;
            }

            fn isStopped(raw: *anyopaque) bool {
                const self: *const RangeTask = @ptrCast(@alignCast(raw));
                return self.job.isStopped();
            }
        };

        fn isStopped(self: *const Job) bool {
            return if (self.stop) |s| s.load(.acquire) else false;
        }

        /// Page-cached rows read fastest on a few threads (64 preads spend ~25x the CPU for the same rows); a batch that
        /// reaches the SSD needs the queue depth, so the first sign of a physical read widens the rest to `readParts`.
        fn readWide(self: *Job, n: usize, comptime diskBytes: fn () u64) !void {
            const cached_readers = @min(4, maxParThreads());
            var start: usize = 0;
            var end: usize = 256;
            var previous = diskBytes();
            while (true) {
                if (self.isStopped()) return error.EngramRead;
                try self.readRange(start, end, @min(end - start, cached_readers));
                if (end == n) return;
                if (self.isStopped()) return error.EngramRead;
                const current = diskBytes();
                const disk_scales = self.sdim > 0 and self.scales_buf == null;
                if (current > previous) return self.readRange(end, n, readPartsFor(n - end, disk_scales));
                previous = current;
                start = end;
                end = @min(n, start + WIDE_READ_ROWS);
            }
        }

        fn runRangeOnPool(pool: *ReadPool, job: *Job, start: usize, end: usize, parts: usize) bool {
            if (parts == 0) return true;
            var task: RangeTask = .{
                .next_row = .init(start),
                .job = job,
                .start = start,
                .end = end,
                .steal_chunk = stealChunkFor(job.mapped != null, job.coalesce, end - start, parts),
            };
            return pool.runTasks(&task, RangeTask.runPart, RangeTask.isStopped, parts, true, null) and !job.bad.load(.acquire);
        }

        fn readRange(self: *Job, start: usize, end: usize, parts: usize) !void {
            if (comptime build_options.test_seams) {
                if (start == 0) first_readers_for_test = parts;
                peak_readers_for_test = @max(peak_readers_for_test, parts);
            }
            if (self.isStopped()) return error.EngramRead;
            if (parts == 1) {
                if (!self.run(start, end, 1, 0)) return error.EngramRead;
                return;
            }
            var task: RangeTask = .{
                .next_row = .init(start),
                .job = self,
                .start = start,
                .end = end,
                .steal_chunk = stealChunkFor(self.mapped != null, self.coalesce, end - start, parts),
            };
            if (self.core) |core| {
                if (!core.runTasks(&task, RangeTask.runPart, RangeTask.isStopped, parts, true, null) or self.bad.load(.acquire)) return error.EngramRead;
                return;
            }
            if (self.pool) |p| {
                if (p.runTasksIfActive(&task, RangeTask.runPart, RangeTask.isStopped, parts, true, null)) |ok| {
                    if (!ok or self.bad.load(.acquire)) return error.EngramRead;
                    return;
                }
            }
            const spawn_parts = @min(parts, PAR_THREADS_MAX);
            var threads: [PAR_THREADS_MAX]?std.Thread = @splat(null);
            for (threads[1..spawn_parts], 1..) |*t, k| {
                if (self.isStopped()) break;
                const b = partBounds(start, end, k, spawn_parts);
                t.* = std.Thread.spawn(.{}, runVoid, .{ self, b.lo, b.hi, spawn_parts, k }) catch null;
            }
            const b0 = partBounds(start, end, 0, spawn_parts);
            var failed = !self.run(b0.lo, b0.hi, spawn_parts, 0);
            for (threads[1..spawn_parts], 1..) |t, k| {
                if (t) |th| th.join() else if (!self.isStopped()) {
                    const bk = partBounds(start, end, k, spawn_parts);
                    failed = !self.run(bk.lo, bk.hi, spawn_parts, k) or failed;
                } else {
                    failed = true;
                }
            }
            if (failed or self.bad.load(.acquire) or self.isStopped()) return error.EngramRead;
        }

        fn runVoid(self: *Job, lo: usize, hi: usize, parts: usize, slot_idx: usize) void {
            _ = self.run(lo, hi, parts, slot_idx);
        }

        fn preadTracked(self: *const Job, dst: []u8, off: u64, slot_idx: usize, op_idx: usize) bool {
            if (self.diag) |d| {
                d.trackOp(slot_idx, off, dst.len, op_idx > 0 and (op_idx & 63) == 0);
            }
            return preadAll(self.fd, dst, off);
        }

        /// Contiguous `[lo, hi)` partition of rows (ascending file offsets when sorted by caller).
        fn runMapped(self: *Job, lo: usize, hi: usize) bool {
            if (self.isStopped()) return false;
            const wl = self.w_row;
            const sl = self.sdim;
            const scales_ram = self.scales_buf;
            const map = (self.mapped orelse return false).data;
            var j = lo;
            while (j < hi) : (j += 1) {
                if (self.isStopped()) return false;
                const i = if (self.only) |o| o[j] else j;
                const r: u64 = self.ids[i];
                if (r >= self.rows) {
                    self.bad.store(true, .release);
                    return false;
                }
                const wsrc = engram_store.mappedSlice(map, self.w_off, r, wl) orelse {
                    self.bad.store(true, .release);
                    return false;
                };
                @memcpy(self.w[i * wl ..][0..wl], wsrc);
                if (sl > 0) {
                    if (scales_ram) |ram| {
                        ram.readRow(r, self.s[i * sl ..][0..sl]);
                    } else {
                        const ssrc = engram_store.mappedSlice(map, self.s_off, r, sl) orelse {
                            self.bad.store(true, .release);
                            return false;
                        };
                        @memcpy(self.s[i * sl ..][0..sl], ssrc);
                    }
                }
            }
            return true;
        }

        fn run(self: *Job, lo: usize, hi: usize, _: usize, slot_idx: usize) bool {
            var scratch: ?[]u8 = null;
            defer if (scratch) |buf| std.heap.page_allocator.free(buf);
            return self.runWithScratch(lo, hi, slot_idx, &scratch);
        }

        fn runWithScratch(self: *Job, lo: usize, hi: usize, slot_idx: usize, scratch_opt: *?[]u8) bool {
            if (self.isStopped()) return false;
            if (lo >= hi) return true;
            // Zero-syscall mapped arm: byte-identical rows straight out of the read-only
            // mapping (scales still honour RAM-resident `scales_buf` when present).
            if (self.mapped != null) return self.runMapped(lo, hi);
            if (self.diag) |d| d.beginBatch(slot_idx, self.layer);
            defer if (self.diag) |d| d.end(slot_idx);
            var op_idx: usize = 0;
            return self.runPreadRange(lo, hi, slot_idx, &op_idx, scratch_opt);
        }

        fn runPreadRange(self: *Job, lo: usize, hi: usize, slot_idx: usize, op_idx: *usize, scratch_opt: *?[]u8) bool {
            const wl = self.w_row;
            const sl = self.sdim;
            const scales_ram = self.scales_buf;
            const can_coalesce = self.coalesce and wl > 0 and wl < COALESCE_MAX_SPAN;
            const max_span_rows: u64 = if (can_coalesce) (COALESCE_MAX_SPAN - wl) / wl else 0;
            const max_gap_rows: u64 = if (can_coalesce) COALESCE_MAX_GAP / wl else 0;
            var j = lo;
            while (j < hi) {
                if (self.isStopped()) return false;
                const idx0 = if (self.only) |o| o[j] else j;
                const r0: u64 = self.ids[idx0];
                if (r0 >= self.rows) {
                    self.bad.store(true, .release);
                    return false;
                }
                var end_j = j + 1;
                var last_r = r0;
                if (can_coalesce) {
                    while (end_j < hi) : (end_j += 1) {
                        const ik = if (self.only) |o| o[end_j] else end_j;
                        const rk: u64 = self.ids[ik];
                        if (rk >= self.rows or rk < last_r) break;
                        const gap_rows = if (rk > last_r) rk - last_r - 1 else 0;
                        if (gap_rows > max_gap_rows or rk - r0 > max_span_rows) break;
                        last_r = rk;
                    }
                }
                const run_len = end_j - j;
                const coalesced_buf: ?[]u8 = if (run_len > 1) blk: {
                    if (scratch_opt.* == null) {
                        scratch_opt.* = std.heap.page_allocator.alloc(u8, COALESCE_MAX_SPAN) catch null;
                    }
                    break :blk scratch_opt.*;
                } else null;

                if (coalesced_buf) |buf| {
                    const span_bytes: usize = @intCast((last_r - r0) * @as(u64, wl) + wl);
                    if (!self.preadTracked(buf[0..span_bytes], self.w_off + r0 * wl, slot_idx, op_idx.*) or self.isStopped()) {
                        self.bad.store(true, .release);
                        return false;
                    }
                    op_idx.* += 1;
                    for (j..end_j) |k| {
                        const ik = if (self.only) |o| o[k] else k;
                        const rel: usize = @intCast((@as(u64, self.ids[ik]) - r0) * @as(u64, wl));
                        io_util.fastCopy(self.w[ik * wl ..][0..wl], buf[rel..][0..wl]);
                    }
                    if (sl > 0) {
                        if (scales_ram) |ram| {
                            for (j..end_j) |k| {
                                const ik = if (self.only) |o| o[k] else k;
                                ram.readRow(self.ids[ik], self.s[ik * sl ..][0..sl]);
                            }
                        } else {
                            const s_span_u64 = (last_r - r0) * @as(u64, sl) + sl;
                            if (s_span_u64 <= buf.len) {
                                const s_span: usize = @intCast(s_span_u64);
                                if (!self.preadTracked(buf[0..s_span], self.s_off + r0 * sl, slot_idx, op_idx.*) or self.isStopped()) {
                                    self.bad.store(true, .release);
                                    return false;
                                }
                                op_idx.* += 1;
                                for (j..end_j) |k| {
                                    const ik = if (self.only) |o| o[k] else k;
                                    const s_rel: usize = @intCast((@as(u64, self.ids[ik]) - r0) * @as(u64, sl));
                                    io_util.fastCopy(self.s[ik * sl ..][0..sl], buf[s_rel..][0..sl]);
                                }
                            } else {
                                for (j..end_j) |k| {
                                    const ik = if (self.only) |o| o[k] else k;
                                    const rk: u64 = self.ids[ik];
                                    if (!self.preadTracked(self.s[ik * sl ..][0..sl], self.s_off + rk * sl, slot_idx, op_idx.*) or self.isStopped()) {
                                        self.bad.store(true, .release);
                                        return false;
                                    }
                                    op_idx.* += 1;
                                }
                            }
                        }
                    }
                    j = end_j;
                    continue;
                }

                // Single-row (or scratch-OOM fallback) direct pread path.
                for (j..end_j) |k| {
                    if (self.isStopped()) return false;
                    const i = if (self.only) |o| o[k] else k;
                    const r: u64 = self.ids[i];
                    if (!self.preadTracked(self.w[i * wl ..][0..wl], self.w_off + r * wl, slot_idx, op_idx.*) or self.isStopped()) {
                        self.bad.store(true, .release);
                        return false;
                    }
                    op_idx.* += 1;
                    if (sl > 0) {
                        if (scales_ram) |ram| {
                            ram.readRow(r, self.s[i * sl ..][0..sl]);
                        } else {
                            if (!self.preadTracked(self.s[i * sl ..][0..sl], self.s_off + r * sl, slot_idx, op_idx.*) or self.isStopped()) {
                                self.bad.store(true, .release);
                                return false;
                            }
                            op_idx.* += 1;
                        }
                    }
                }
                j = end_j;
            }
            return true;
        }
    };
};

/// Engram rows read ahead on a thread of its own: per grid (a run of `len` tokens from position `at`),
/// layer by layer and span by span, the order the forward asks for them, so the SSD reads hide behind
/// the GPU work of the spans, layers and chunks before.
pub const Prefetch = struct {
    gpa: std.mem.Allocator,
    tables: []const *const Table,
    grids: []Grid,
    shard_exchange: ?ShardExchange = null,
    span: usize,
    nc: usize,
    /// When true, `runBody` drains every span of table 0 before starting table 1 (layer-major macro prefill).
    layer_major: bool = false,
    /// Reference count: 1 for caller (`finish`), +1 for worker while scheduled/running.
    refs: std.atomic.Value(u32) = .init(1),
    stop: std.atomic.Value(bool) = .init(false),
    /// Set once the thread has read every grid (or was stopped).
    ended: std.atomic.Value(bool) = .init(false),
    /// Set once `take` or `finish` timed out and quarantined/detached the worker.
    abandoned: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    pf_node: engram_store.PrefetchNode = .{ .vtable = &pf_vtable },
    item_mu: std.Io.Mutex = .init,
    item_cv: std.Io.Condition = .init,
    /// Serializes non-blocking `Table`/`RowCache` dereferences against `requestStop` so a timed-out worker
    /// never touches caller-owned tables or row caches after `take`/`finish` returns.
    table_mu: std.Io.Mutex = .init,
    diag: InFlightDiag = .{},
    heartbeat_ns: u64 = default_heartbeat_ns,
    timeout_ns: u64 = default_timeout_ns,

    const pf_vtable: engram_store.PrefetchVTable = .{
        .run_body = vtRunBody,
        .retain = vtRetain,
        .release = vtRelease,
        .mark_ended = vtMarkEnded,
        .request_stop = vtRequestStop,
        .is_ended = vtIsEnded,
    };

    fn fromNode(node: *engram_store.PrefetchNode) *Prefetch {
        return @alignCast(@fieldParentPtr("pf_node", node));
    }

    fn fromNodeConst(node: *const engram_store.PrefetchNode) *const Prefetch {
        return @alignCast(@fieldParentPtr("pf_node", node));
    }

    fn vtRunBody(node: *engram_store.PrefetchNode, core: *store_types.PoolCore) callconv(.c) void {
        fromNode(node).runBody(PoolCore.fromHandle(core));
    }

    fn vtRetain(node: *engram_store.PrefetchNode) callconv(.c) void {
        fromNode(node).retain();
    }

    fn vtRelease(node: *engram_store.PrefetchNode) callconv(.c) void {
        fromNode(node).release();
    }

    fn vtMarkEnded(node: *engram_store.PrefetchNode) callconv(.c) void {
        fromNode(node).markEnded();
    }

    fn vtRequestStop(node: *engram_store.PrefetchNode) callconv(.c) void {
        fromNode(node).requestStop();
    }

    fn vtIsEnded(node: *const engram_store.PrefetchNode) callconv(.c) bool {
        return fromNodeConst(node).ended.load(.acquire);
    }

    /// Tests: total `Prefetch.startWithPool` jobs started in this process (shared across `engram_test.o`).
    pub const starts_for_test_cell = if (build_options.test_seams)
        @import("shared_cell.zig").SharedOwned(.engram, std.atomic.Value(u64), "engram_prefetch_starts_for_test", .init(0))
    else
        struct {
            pub inline fn keep() void {}
        };
    pub inline fn startsForTest() *std.atomic.Value(u64) {
        comptime std.debug.assert(build_options.test_seams);
        return starts_for_test_cell.get();
    }

    /// `ids` is `[len][tables.len][nc]` row ids (`Hash.rows`).
    pub const Spec = engram_types.PrefetchSpec;

    /// The row ids (`Spec.ids`' layout, `stride` ids a token) of the tokens in the `[lo, hi)` ranges of `slices`, in
    /// order, which the caller frees. A rank that applies only its own shard of a chunk reads these as one `Spec`
    /// (`len` the tokens in the ranges): no exchange, and `take` returns the rows in the order of the ranges.
    pub fn sliceIds(gpa: std.mem.Allocator, ids: []const u32, stride: usize, slices: []const [2]usize) ![]u32 {
        var tokens: usize = 0;
        for (slices) |sl| {
            if (sl[0] > sl[1]) return error.EngramRead;
            const hi_elems = std.math.mul(usize, sl[1], stride) catch return error.EngramRead;
            if (hi_elems > ids.len) return error.EngramRead;
            tokens = std.math.add(usize, tokens, sl[1] - sl[0]) catch return error.EngramRead;
        }
        const total = std.math.mul(usize, tokens, stride) catch return error.EngramRead;
        const out = try gpa.alloc(u32, total);
        var at: usize = 0;
        for (slices) |sl| {
            const n = (sl[1] - sl[0]) * stride;
            @memcpy(out[at..][0..n], ids[sl[0] * stride ..][0..n]);
            at += n;
        }
        return out;
    }

    const Grid = struct {
        at: usize,
        len: usize,
        ids: []u32,
        items: []Item,
        exchanged: bool = false,
    };
    const Result = union(enum) {
        raw: Table.Raw,
        shard: Shard,

        fn deinit(self: Result, gpa: std.mem.Allocator) void {
            switch (self) {
                inline else => |v| v.deinit(gpa),
            }
        }
    };
    const Item = struct {
        result: ?Result = null,
        state: std.atomic.Value(u8) = .init(pending),
    };
    const pending = 0;
    const done = 1;
    const failed = 2;

    /// Reads `specs` in order. Copies what it is given; the returned value must not move (the thread holds it).
    pub fn start(gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) !*Prefetch {
        return startWithPool(null, gpa, tables, specs, nc, span);
    }

    /// Reads `specs` in order on `pool`'s persistent workers when non-null, else spawns a dedicated thread.
    pub fn startWithPool(pool: ?*ReadPool, gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) !*Prefetch {
        return startImpl(pool, gpa, tables, specs, nc, span, null, false, false);
    }

    /// Like `startWithPool`, but the job jumps ahead of queued normal (warm/ahead) jobs on the
    /// shared pool: for a forward whose first Engram span is imminent (joined L1 after layer 0),
    /// so it never waits behind a warm-up it does not need (bit-identical rows either way).
    pub fn startPriority(pool: ?*ReadPool, gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) !*Prefetch {
        return startImpl(pool, gpa, tables, specs, nc, span, null, true, false);
    }

    /// Reads every span of table 0 before starting table 1, matching layer-major macro prefill where
    /// all sub-batches consume the first Engram layer long before later Engram layers run.
    pub fn startLayerMajor(pool: ?*ReadPool, gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize, priority: bool) !*Prefetch {
        return startImpl(pool, gpa, tables, specs, nc, span, null, priority, true);
    }

    pub fn startSharded(pool: ?*ReadPool, gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize, ex: ShardExchange) !*Prefetch {
        try shardValidate(ex);
        return startImpl(pool, gpa, tables, specs, nc, span, ex, false, false);
    }

    fn startImpl(pool: ?*ReadPool, gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize, ex: ?ShardExchange, priority: bool, layer_major: bool) !*Prefetch {
        std.debug.assert(!mlx.engine.dryOn());
        if (tables.len == 0 or span == 0) return error.EngramRead;
        for (specs) |sp| {
            const toks_layers = @mulWithOverflow(sp.len, tables.len);
            if (toks_layers[1] != 0) return error.EngramRead;
            const need_ids = @mulWithOverflow(toks_layers[0], nc);
            if (need_ids[1] != 0 or sp.ids.len < need_ids[0]) return error.EngramRead;
            const n_spans = std.math.divCeil(usize, sp.len, span) catch return error.EngramRead;
            if (@mulWithOverflow(tables.len, n_spans)[1] != 0) return error.EngramRead;
        }
        const self = try gpa.create(Prefetch);
        errdefer gpa.destroy(self);
        const own_tables = try gpa.dupe(*const Table, tables);
        errdefer gpa.free(own_tables);
        const grids = try gpa.alloc(Grid, specs.len);
        var made: usize = 0;
        errdefer {
            for (grids[0..made]) |g| freeGrid(gpa, g);
            gpa.free(grids);
        }
        for (specs, grids) |sp, *g| {
            const ids = try gpa.dupe(u32, sp.ids);
            errdefer gpa.free(ids);
            const n_spans = std.math.divCeil(usize, sp.len, span) catch unreachable;
            const items = try gpa.alloc(Item, tables.len * n_spans);
            @memset(items, .{});
            g.* = .{ .at = sp.at, .len = sp.len, .ids = ids, .items = items };
            made += 1;
        }
        self.* = .{
            .gpa = gpa,
            .tables = own_tables,
            .shard_exchange = ex,
            .grids = grids,
            .span = span,
            .nc = nc,
            .layer_major = layer_major,
            .refs = .init(1),
            .heartbeat_ns = if (pool) |p| p.heartbeat_ns else default_heartbeat_ns,
            .timeout_ns = if (pool) |p| p.timeout_ns else default_timeout_ns,
        };
        if (comptime build_options.test_seams) _ = startsForTest().fetchAdd(1, .monotonic);
        if (pool) |p| {
            if (priority) ReadPool.markPriority(&self.pf_node);
            if (p.submitPrefetch(&self.pf_node)) return self;
        }
        self.retain();
        self.thread = std.Thread.spawn(.{}, run, .{self}) catch |err| {
            _ = self.refs.fetchSub(1, .monotonic);
            return err;
        };
        return self;
    }

    fn retain(self: *Prefetch) void {
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0);
    }

    fn release(self: *Prefetch) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) self.destroy();
    }

    fn destroy(self: *Prefetch) void {
        const gpa = self.gpa;
        const core = self.pf_node.core;
        for (self.grids) |g| freeGrid(gpa, g);
        gpa.free(self.grids);
        gpa.free(self.tables);
        gpa.destroy(self);
        if (comptime build_options.test_seams) if (engram_store.test_hooks.on_prefetch_destroyed) |cb| cb();
        if (core) |c| PoolCore.fromHandle(c).release();
    }

    fn freeGrid(gpa: std.mem.Allocator, g: Grid) void {
        for (g.items) |*item| if (item.result) |r| r.deinit(gpa);
        gpa.free(g.items);
        gpa.free(g.ids);
    }

    fn requestStop(self: *Prefetch) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.table_mu.lockUncancelable(io);
        self.stop.store(true, .release);
        self.table_mu.unlock(io);
    }

    fn markEnded(self: *Prefetch) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.item_mu.lockUncancelable(io);
        self.ended.store(true, .release);
        self.item_cv.broadcast(io);
        self.item_mu.unlock(io);
    }

    fn run(self: *Prefetch) void {
        defer self.release();
        defer self.markEnded();
        self.runBody(null);
    }

    fn runItem(self: *Prefetch, io: std.Io, core: ?*PoolCore, g: *Grid, table: *const Table, layer: usize, n_spans: usize, k: usize) bool {
        if (self.stop.load(.acquire)) return false;
        const item = &g.items[layer * n_spans + k];
        const raw = self.readSpan(core, g, table, layer, k) catch null;
        self.item_mu.lockUncancelable(io);
        if (self.stop.load(.acquire)) {
            self.item_mu.unlock(io);
            if (raw) |r| r.deinit(self.gpa);
            return false;
        }
        item.result = raw;
        item.state.store(if (raw != null) done else failed, .release);
        self.item_cv.broadcast(io);
        self.item_mu.unlock(io);
        return true;
    }

    fn runBody(self: *Prefetch, core: ?*PoolCore) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        if (self.layer_major) {
            // Drain every grid and span of table 0 (e.g. Layer 1 MB0 then MB1) before starting table 1
            // (Layer 14), so later tables never head-of-line block earlier Engram layers.
            for (self.tables, 0..) |table, layer| {
                for (self.grids) |*g| {
                    const n_spans = g.items.len / self.tables.len;
                    for (0..n_spans) |k| {
                        if (!self.runItem(io, core, g, table, layer, n_spans, k)) return;
                    }
                }
            }
            return;
        }
        for (self.grids) |*g| {
            const n_spans = g.items.len / self.tables.len;
            // Span-major (every table's span 0, then span 1, ...): single-span forwards consume
            // span k of each table before span k+1, so imminent rows finish first.
            for (0..n_spans) |k| for (self.tables, 0..) |table, layer| {
                if (!self.runItem(io, core, g, table, layer, n_spans, k)) return;
            };
        }
    }

    fn readSpan(self: *Prefetch, core: ?*PoolCore, g: *const Grid, table: *const Table, layer: usize, k: usize) !Result {
        const lo = k * self.span;
        const hi = @min(g.len, lo + self.span);
        // Shard.initOwned retains its IDs. Local reads only borrow them for this call.
        const sharded = if (self.shard_exchange) |ex| ex.size > 1 else false;
        var stack: [16 * MAX_COLS]u32 = undefined;
        const count = (hi - lo) * self.nc;
        const heap = sharded or count > stack.len;
        const mine = if (heap) try self.gpa.alloc(u32, count) else stack[0..count];
        for (lo..hi) |t| @memcpy(mine[(t - lo) * self.nc ..][0..self.nc], g.ids[(t * self.tables.len + layer) * self.nc ..][0..self.nc]);
        // Narrow single-span decode/verify prefetches (e.g. Hy4.1 layers 1/11/21/31 or DSv4.1 layers 1/14)
        // must fan out immediately across parallel pool workers instead of running 6 serial random NVMe
        // preads/thread (~2.2–2.6 ms), which stalls Layer 1 (0.3 ms after Layer 0) and risks cumulative
        // stalls on later Engram layers while holding `PoolCore.part_busy` 5x longer.
        const narrow_single_span = self.grids.len == 1 and g.len <= self.span and count < WIDE_READ_ROWS;
        const ctx: Table.ReadCtx = .{
            .core = core,
            .stop = &self.stop,
            .table_mu = &self.table_mu,
            .diag = &self.diag,
            .layer = layer,
            .imminent = core != null and ((self.pf_node.priority and layer == 0 and (self.layer_major or k == 0)) or narrow_single_span),
        };
        if (self.shard_exchange) |ex| if (ex.size > 1) return .{ .shard = try Shard.initOwned(table, self.gpa, mine, ex, ctx) };
        defer if (heap) self.gpa.free(mine);
        return .{ .raw = try table.readWithCtx(self.gpa, mine, ctx) };
    }

    /// Does a grid start at `at` and cover `len` tokens?
    pub fn covers(self: *const Prefetch, at: usize, len: usize) bool {
        for (self.grids) |g| if (g.at == at and g.len >= len) return true;
        return false;
    }

    /// Does a grid start at `at` with `ids` (row ids, `Spec.ids`' layout) as its first tokens' rows? Row ids decide what
    /// the reads hold, so a grid that matches serves exactly the rows a fresh read of `ids` would.
    pub fn matches(self: *const Prefetch, at: usize, ids: []const u32) bool {
        for (self.grids) |g| {
            if (g.at != at or g.ids.len < ids.len) continue;
            // A peer can miss this lookahead and arm a fresh read. Both must partition the same unique rows.
            if (self.shard_exchange != null and g.len * self.tables.len * self.nc != ids.len) continue;
            if (std.mem.eql(u32, g.ids[0..ids.len], ids)) return true;
        }
        return false;
    }

    /// Like `matches`, additionally requiring the prefetch's span width to equal `span` so multi-span
    /// callers only adopt grids partitioned on the same sub-batch boundary.
    pub fn matchesSpan(self: *const Prefetch, at: usize, ids: []const u32, span: usize) bool {
        return self.span == span and self.matches(at, ids);
    }

    /// Has the thread read everything it was given?
    pub fn finished(self: *const Prefetch) bool {
        return self.ended.load(.acquire);
    }

    pub fn isSharded(self: *const Prefetch) bool {
        return self.shard_exchange != null;
    }

    pub fn spanLen(self: *const Prefetch) usize {
        return self.span;
    }

    /// Whether `take(at, layer, k)` can return immediately without blocking on background I/O.
    pub fn isReady(self: *const Prefetch, at: usize, layer: usize, k: usize) bool {
        if (self.abandoned.load(.acquire) or self.ended.load(.acquire)) return true;
        for (self.grids) |*g| if (g.at == at) {
            const n_spans = g.items.len / self.tables.len;
            if (layer >= self.tables.len or k >= n_spans) return true;
            return g.items[layer * n_spans + k].state.load(.acquire) != pending;
        };
        return true;
    }

    fn emitSlowReadWarning(snap: DiagSnap) void {
        if (comptime build_options.test_seams) if (engram_store.test_hooks.on_slow_read) |cb| cb(snap);
        log.warn("[engram] slow read: layer={d} offset={d} len={d} elapsed_ms={d} in_flight={d}\n", .{
            snap.layer, snap.offset, snap.len, snap.elapsed_ms, snap.in_flight,
        });
    }

    fn abandon(self: *Prefetch, snap: DiagSnap, from_finish: bool) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        if (self.abandoned.swap(true, .acq_rel)) return;
        self.requestStop();

        const detached_thread: ?std.Thread = blk: {
            self.item_mu.lockUncancelable(io);
            defer self.item_mu.unlock(io);
            const th = self.thread;
            self.thread = null;
            self.item_cv.broadcast(io);
            break :blk th;
        };

        const pool = self.pf_node.pool;
        self.pf_node.pool = null;
        const core = self.pf_node.core;

        if (comptime build_options.test_seams) if (engram_store.test_hooks.on_timeout) |cb| cb(snap);
        if (pool != null and core != null) {
            if (from_finish) {
                log.warn("[engram] prefetch finish timed out after {d} ms (layer={d}, offset={d}, len={d}) — quarantining prefetch pool\n", .{
                    snap.elapsed_ms, snap.layer, snap.offset, snap.len,
                });
            } else {
                log.warn("[engram] read timed out after {d} ms (layer={d}, offset={d}, len={d}) — quarantining prefetch pool\n", .{
                    snap.elapsed_ms, snap.layer, snap.offset, snap.len,
                });
            }
            ReadPool.fromHandle(pool.?).quarantine(PoolCore.fromHandle(core.?));
        } else {
            if (from_finish) {
                log.warn("[engram] prefetch finish timed out after {d} ms (layer={d}, offset={d}, len={d}) — detaching prefetch thread\n", .{
                    snap.elapsed_ms, snap.layer, snap.offset, snap.len,
                });
            } else {
                log.warn("[engram] read timed out after {d} ms (layer={d}, offset={d}, len={d}) — detaching prefetch thread\n", .{
                    snap.elapsed_ms, snap.layer, snap.offset, snap.len,
                });
            }
            if (detached_thread) |th| th.detach();
        }
    }

    /// The rows of `layer`'s span `k` of the grid at `at`, once read (the caller frees them).
    /// Waits in diagnostic heartbeat slices up to `timeout_ns`; on deadline expiry quarantines/detaches
    /// the wedged worker and returns `error.EngramReadTimeout`.
    pub fn take(self: *Prefetch, at: usize, layer: usize, k: usize) !Table.Raw {
        if (self.shard_exchange != null) {
            for (self.grids) |g| if (g.at == at and !g.exchanged) return error.EngramShard;
        }
        return switch (try self.takeLocal(at, layer, k)) {
            .raw => |r| r,
            .shard => |sh| {
                sh.deinit(self.gpa);
                return error.EngramShard;
            },
        };
    }

    /// Materialize this chunk on the inference thread before layer 0. Later layers use ordinary take().
    pub fn exchangeChunk(self: *Prefetch, at: usize) !void {
        if (self.shard_exchange == null) return;
        for (self.grids) |*g| if (g.at == at) {
            if (g.exchanged) return;
            const spans = g.items.len / self.tables.len;
            for (self.tables, 0..) |_, layer| for (0..spans) |k| {
                const raw = try self.exchangeSharded(at, layer, k);
                g.items[layer * spans + k].result = .{ .raw = raw };
            };
            g.exchanged = true;
            return;
        };
        return error.EngramRead;
    }

    /// Consume on every rank, in identical order, after draining TP and before submitting GPU work.
    /// finish() can discard any remaining local shards without entering a collective.
    pub fn exchangeSharded(self: *Prefetch, at: usize, layer: usize, k: usize) !Table.Raw {
        const ex = self.shard_exchange orelse return error.EngramShard;
        const result = try self.takeForExchange(at, layer, k, ex);
        if (result == .raw) return result.raw;
        defer result.deinit(self.gpa);
        return result.shard.exchange(self.tables[layer], self.gpa, ex);
    }

    /// Consume a span on the Cooler inference thread, in the same order as exchangeChunk.
    pub fn exchangeInput(self: *Prefetch, at: usize, layer: usize, k: usize) !Table.Input {
        const ex = self.shard_exchange orelse return error.EngramShard;
        const result = try self.takeForExchange(at, layer, k, ex);
        if (result == .raw) return .{ .raw = result.raw };
        defer result.deinit(self.gpa);
        const shard = result.shard;
        const table = self.tables[layer];
        if (shard.stripe != null or table.sdim == 0) return .{ .raw = try shard.exchange(table, self.gpa, ex) };
        var raw: Table.Raw = undefined;
        const packed_rows = table.allocPacked(shard.ids.len, &raw) catch
            return .{ .raw = try shard.exchange(table, self.gpa, ex) };
        errdefer packed_rows.deinit();
        try shard.fill(table, self.gpa, ex, raw);
        return .{ .packed_rows = packed_rows };
    }

    fn takeForExchange(self: *Prefetch, at: usize, layer: usize, k: usize, ex: ShardExchange) !Result {
        return self.takeLocal(at, layer, k) catch |err| {
            if (ex.size > 1) return shardAbortVote(ex, self.gpa, err);
            return err;
        };
    }

    fn takeLocal(self: *Prefetch, at: usize, layer: usize, k: usize) !Result {
        if (self.abandoned.load(.acquire)) return error.EngramReadTimeout;
        for (self.grids) |*g| if (g.at == at) {
            const n_spans = g.items.len / self.tables.len;
            if (layer >= self.tables.len or k >= n_spans) return error.EngramRead;
            const item = &g.items[layer * n_spans + k];
            if (item.state.load(.acquire) == done) {
                const raw = item.result orelse return error.EngramRead;
                item.result = null;
                return raw;
            }
            if (item.state.load(.acquire) == pending and !self.ended.load(.acquire)) {
                const io = std.Io.Threaded.global_single_threaded.io();
                const wait_start = std.Io.Timestamp.now(io, .awake);
                const timeout_ns = self.timeout_ns;
                const hb_ns = if (self.heartbeat_ns == 0) timeout_ns else @min(self.heartbeat_ns, timeout_ns);
                var next_hb_ns: u64 = hb_ns;

                self.item_mu.lockUncancelable(io);
                while (item.state.load(.acquire) == pending and !self.ended.load(.acquire) and !self.abandoned.load(.acquire)) {
                    const elapsed_ns = elapsedSince(io, wait_start);
                    if (elapsed_ns >= timeout_ns) {
                        const snap = self.diag.snapshot(layer, elapsed_ns, true);
                        self.item_mu.unlock(io);
                        self.abandon(snap, false);
                        return error.EngramReadTimeout;
                    }
                    if (hb_ns > 0 and hb_ns < timeout_ns and elapsed_ns >= next_hb_ns) {
                        const snap = self.diag.snapshot(layer, elapsed_ns, false);
                        next_hb_ns = (elapsed_ns / hb_ns + 1) * hb_ns;
                        self.item_mu.unlock(io);
                        emitSlowReadWarning(snap);
                        self.item_mu.lockUncancelable(io);
                        continue;
                    }
                    const target_ns = if (hb_ns > 0 and hb_ns < timeout_ns) @min(timeout_ns, next_hb_ns) else timeout_ns;
                    const slice_ns = target_ns -| elapsed_ns;
                    if (slice_ns == 0) continue;
                    self.item_cv.waitTimeout(io, &self.item_mu, .{ .duration = .{
                        .raw = .fromNanoseconds(@intCast(slice_ns)),
                        .clock = .awake,
                    } }) catch {};
                }
                const was_abandoned = self.abandoned.load(.acquire);
                const st = item.state.load(.acquire);
                const raw_opt = if (!was_abandoned and st == done) blk: {
                    const r = item.result;
                    item.result = null;
                    break :blk r;
                } else null;
                self.item_mu.unlock(io);
                if (was_abandoned) return error.EngramReadTimeout;
                if (st != done) return error.EngramRead;
                return raw_opt orelse error.EngramRead;
            }
            if (self.abandoned.load(.acquire)) return error.EngramReadTimeout;
            if (item.state.load(.acquire) != done) return error.EngramRead;
            const raw = item.result orelse return error.EngramRead;
            item.result = null;
            return raw;
        };
        return error.EngramRead;
    }

    fn cancelOrWaitStandalone(self: *Prefetch) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.requestStop();
        const wait_start = std.Io.Timestamp.now(io, .awake);
        var joined_thread: ?std.Thread = null;
        var timed_out = false;
        self.item_mu.lockUncancelable(io);
        while (!self.ended.load(.acquire) and !self.abandoned.load(.acquire)) {
            const elapsed_ns = elapsedSince(io, wait_start);
            if (elapsed_ns >= self.timeout_ns) {
                timed_out = true;
                break;
            }
            const left = self.timeout_ns - elapsed_ns;
            self.item_cv.waitTimeout(io, &self.item_mu, .{ .duration = .{
                .raw = .fromNanoseconds(@intCast(left)),
                .clock = .awake,
            } }) catch {};
        }
        if (!timed_out and !self.abandoned.load(.acquire)) {
            joined_thread = self.thread;
            self.thread = null;
        }
        self.item_mu.unlock(io);
        if (timed_out) {
            const snap = self.diag.snapshot(0, elapsedSince(io, wait_start), true);
            self.abandon(snap, true);
        } else if (joined_thread) |th| {
            th.join();
        }
    }

    /// Stops the thread and drops the caller's reference; returns immediately if already abandoned.
    pub fn finish(self: *Prefetch) void {
        if (!self.abandoned.load(.acquire)) {
            if (self.pf_node.core) |core| {
                if (!PoolCore.fromHandle(core).cancelOrWaitPrefetch(&self.pf_node, self.timeout_ns)) {
                    const snap = self.diag.snapshot(0, self.timeout_ns, true);
                    self.abandon(snap, true);
                }
            } else {
                const io = std.Io.Threaded.global_single_threaded.io();
                self.item_mu.lockUncancelable(io);
                const has_thread = self.thread != null;
                self.item_mu.unlock(io);
                if (has_thread) self.cancelOrWaitStandalone();
            }
        }
        self.release();
    }
};

const WIDE_READ_ROWS = engram_store.WIDE_READ_ROWS;
const PAR_THREADS_MAX = engram_store.PAR_THREADS_MAX;
const DEFAULT_PAR_THREADS = engram_store.DEFAULT_PAR_THREADS;
const partBounds = engram_store.partBounds;
const elapsedSince = engram_store.elapsedSince;
const HOST_PARTS_MAX = engram_store.HOST_PARTS_MAX;
const hostParts = engram_store.hostParts;
const fanOut = engram_store.fanOut;
threadlocal var first_readers_for_test: usize = 0;
threadlocal var peak_readers_for_test: usize = 0;

fn preadAll(fd: c_int, dst: []u8, off: u64) bool {
    if (comptime build_options.test_seams) {
        if (engram_store.test_hooks.pread_fn) |hook| return hook(fd, dst, off);
    }
    expert_io.readExact(fd, dst, off) catch return false;
    return true;
}

const testing = std.testing;

test "engram: Prefetch.sliceIds rejects overflowing slice extents" {
    const ids = [_]u32{ 1, 2, 3, 4 };
    try expectError(error.EngramRead, Prefetch.sliceIds(testing.allocator, &ids, 2, &.{.{ 0, std.math.maxInt(usize) }}));
    try expectError(error.EngramRead, Prefetch.sliceIds(testing.allocator, &ids, 0, &.{ .{ 0, std.math.maxInt(usize) }, .{ 0, 1 } }));
}

test "engram: warm TP staging dequantizes to the same bytes as a table read" {
    try mlx.requireGpu();
    var cache = try RowCache.init(testing.allocator, 8, 256, 8);
    defer cache.deinit();
    const table: Table = .{ .fd = -1, .rows = 8, .head_dim = 256, .w_off = 0, .s_off = 0, .w_row = 256, .sdim = 8, .cache = &cache };
    const seed_ids = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var weights: [8 * 256]u8 = undefined;
    var scales: [8 * 8]u8 = undefined;
    for (&weights, 0..) |*code, i| code.* = patternByte(0, i / 256, i % 256);
    for (&scales, 0..) |*scale, i| scale.* = patternByte(1, i / 8, i % 8);
    cache.insert(&seed_ids, &seed_ids, &weights, &scales);
    var ids: [WIDE_READ_ROWS + 3]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 5 + 1) % seed_ids.len);
    const reference = try table.read(testing.allocator, &ids);
    defer reference.deinit(testing.allocator);
    mlx.engine.enable();
    const stream = mlx.engine.stream();
    const host = mlx.engine.enter(stream);
    defer host.end();
    try mlx.engine.sync();
    const before = mlx.engine.stats().mapped_bytes;
    for ([_]u32{ 1, 2, 4 }) |size| for ([_]usize{ 1, ids.len }) |n| {
        const votes = struct {
            fn gather(ctx: ?*anyopaque, gpa: std.mem.Allocator, vote: []const u8, max_peer_bytes: usize, offsets: *[8]usize, lens: *[8]usize) ![]u8 {
                try testing.expectEqual(@as(usize, 1), max_peer_bytes);
                const peers: *const u32 = @ptrCast(@alignCast(ctx.?));
                try testing.expectEqualSlices(u8, &.{@backingInt(ShardStatus.deferred_warm)}, vote);
                const out = try gpa.alloc(u8, peers.*);
                @memset(out, vote[0]);
                for (0..peers.*) |i| {
                    offsets[i] = i;
                    lens[i] = 1;
                }
                return out;
            }
        }.gather;
        var peers = size;
        const ex: ShardExchange = .{ .rank = 0, .size = size, .ctx = &peers, .all_gather = votes };
        const pf = try Prefetch.startSharded(null, testing.allocator, &.{&table}, &.{.{ .at = 0, .len = n, .ids = ids[0..n] }}, 1, n, ex);
        defer pf.finish();
        const input = try pf.exchangeInput(0, 0, 0);
        defer input.deinit(testing.allocator);
        try testing.expectEqual(size > 1, input == .packed_rows);
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dt| {
            const want = try table.dequantAs(reference, n, dt, stream);
            defer _ = mlx.mlx_array_free(want);
            const got = try input.dequant(@ptrCast(@alignCast(&table)), n, dt, stream);
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqualSlices(u8, try mlx.engine.hostResult(u8, want, null), try mlx.engine.hostResult(u8, got, null));
        }
    };
    try mlx.engine.sync();
    try testing.expectEqual(before, mlx.engine.stats().mapped_bytes);
}

const layer1: Table.Names = .{ .weight = "layers.1.engram.embed.weight", .scale = "layers.1.engram.embed.scale" };
const layer3: Table.Names = .{ .weight = "layers.3.engram.embed.weight", .scale = "layers.3.engram.embed.scale" };

/// A shard holding layer 1's table: 4 rows of head_dim 64 as raw e4m3 codes (1.0) with row r's first
/// scale 2^r and its second 0.5.
fn writeFp8Fixture(io: std.Io, dir: std.Io.Dir, indexed: bool) !void {
    const hdr = "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[4,64],\"data_offsets\":[0,256]}," ++
        "\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[4,2],\"data_offsets\":[256,264]}}";
    var shard: [8 + hdr.len + 264]u8 = undefined;
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    const data = shard[8 + hdr.len ..];
    @memset(data[0..256], 0x38); // e4m3 1.0
    for (0..4) |r| {
        data[256 + 2 * r] = @intCast(127 + r); // 2^r for the first 32 columns
        data[256 + 2 * r + 1] = 126; // 0.5 for the rest
    }
    try dir.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = &shard });
    try dir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = "\x02\x00\x00\x00\x00\x00\x00\x00{}" });
    if (indexed) try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{" ++
        "\"layers.1.engram.embed.weight\":\"model-00002-of-00002.safetensors\"," ++
        "\"layers.1.engram.embed.scale\":\"model-00002-of-00002.safetensors\"}}" });
}

test "engram: the table is found by the index, or by the headers when there is none, and dequantizes as mxfp8" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]bool{ true, false }) |indexed| {
        var td = testing.tmpDir(.{});
        defer td.cleanup();
        try writeFp8Fixture(io, td.dir, indexed);
        var buf: [512]u8 = undefined;
        var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
        defer t.close();
        const rows = try t.gather(testing.allocator, &.{ 3, 0 }, s);
        defer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_array_eval(rows));
        const v = mlx.mlx_array_data_float32(rows).?;
        try testing.expectEqual(@as(f32, 8), v[0]);
        try testing.expectEqual(@as(f32, 0.5), v[63]);
        try testing.expectEqual(@as(f32, 1), v[64]);
        try testing.expectEqual(@as(f32, 0.5), v[64 + 32]);
        if (indexed) {
            const bf = try t.gatherAs(testing.allocator, &.{ 3, 0 }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(bf);
            var cast = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cast);
            try mlx.check(mlx.mlx_astype(&cast, rows, .bfloat16, s));
            try mlx.check(mlx.mlx_array_eval(bf));
            try mlx.check(mlx.mlx_array_eval(cast));
            try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(bf));
            const n = mlx.mlx_array_size(bf);
            const got_u16: [*]const u16 = @ptrCast(mlx.mlx_array_data_bfloat16(bf).?);
            const want_u16: [*]const u16 = @ptrCast(mlx.mlx_array_data_bfloat16(cast).?);
            try testing.expectEqualSlices(u16, want_u16[0..n], got_u16[0..n]);
        }
    }
}

test "engram: a table of the wrong size or geometry is refused by name" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    try expectError(error.EngramTableSize, Table.open(testing.allocator, dir, layer1, 5, 64));
    try expectError(error.EngramTableGeometry, Table.open(testing.allocator, dir, layer1, 4, 128));
    try expectError(error.EngramTableMissing, Table.open(testing.allocator, dir, layer3, 4, 64));
}

test "engram: an id past the table is refused by a plain read and by one split over threads" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
    defer t.close();
    try expectError(error.EngramRead, t.read(testing.allocator, &.{ 3, 1, 7 }));
    var ids: [144]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 7 + i / 5) % 4);
    const raw = try t.read(testing.allocator, &ids);
    defer raw.deinit(testing.allocator);
    for (ids, 0..) |id, i| {
        try testing.expectEqual(@as(u8, @intCast(127 + id)), raw.s[2 * i]);
        try testing.expectEqual(@as(u8, 126), raw.s[2 * i + 1]);
        try testing.expect(std.mem.allEqual(u8, raw.w[64 * i ..][0..64], 0x38));
    }
    ids[100] = 7;
    try expectError(error.EngramRead, t.read(testing.allocator, &ids));
}

/// Layer 1's table of `rows` rows of head_dim 64, every byte a function of its row and column.
fn patternByte(plane: u8, row: u64, col: u64) u8 {
    return @truncate(row *% 131 +% col *% 7 +% plane *% 91 +% (row >> 8));
}

pub fn writePatternShard(io: std.Io, dir: std.Io.Dir, rows: usize) !void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "{{\"layers.1.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},64],\"data_offsets\":[0,{d}]}}," ++
        "\"layers.1.engram.embed.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{d},2],\"data_offsets\":[{d},{d}]}}}}", .{ rows, rows * 64, rows, rows * 64, rows * 66 });
    const shard = try testing.allocator.alloc(u8, 8 + hdr.len + rows * 66);
    defer testing.allocator.free(shard);
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    const data = shard[8 + hdr.len ..];
    for (0..rows) |r| {
        for (0..64) |c| data[r * 64 + c] = patternByte(0, r, c);
        for (0..2) |c| data[rows * 64 + r * 2 + c] = patternByte(1, r, c);
    }
    try dir.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = shard });
    try dir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = "\x02\x00\x00\x00\x00\x00\x00\x00{}" });
}

fn expectPatternRows(raw: Table.Raw, ids: []const u32) !void {
    for (ids, 0..) |id, i| {
        for (0..64) |c| try testing.expectEqual(patternByte(0, id, c), raw.w[i * 64 + c]);
        for (0..2) |c| try testing.expectEqual(patternByte(1, id, c), raw.s[i * 2 + c]);
    }
}

test "engram: rows read together equal rows read one at a time, in any order, with repeats and at both ends" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 1000;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer t.close();
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    var ids: [900]u32 = undefined;
    for (&ids) |*id| id.* = rnd.uintLessThan(u32, rows);
    ids[0] = rows - 1;
    ids[1] = 0;
    ids[2] = rows - 1;
    ids[899] = 0;
    // A run of neighbours, in order and reversed, among the random ones.
    for (300..340) |i| ids[i] = @intCast(500 + (i - 300));
    for (340..380) |i| ids[i] = @intCast(539 - (i - 340));
    for ([_][]const u32{ ids[0..1], ids[0..20], ids[290..390], &ids, &.{ 0, 1, 2, 3, 999, 998, 997 } }) |part| {
        const together = try t.read(testing.allocator, part);
        defer together.deinit(testing.allocator);
        try expectPatternRows(together, part);
        for (part, 0..) |id, i| {
            const one = try t.read(testing.allocator, &.{id});
            defer one.deinit(testing.allocator);
            try testing.expectEqualSlices(u8, one.w, together.w[i * 64 ..][0..64]);
            try testing.expectEqualSlices(u8, one.s, together.s[i * 2 ..][0..2]);
        }
    }
    var bad = ids;
    for ([_]u32{ rows, rows + 1, std.math.maxInt(u32) }) |id| {
        bad[450] = id;
        try expectError(error.EngramRead, t.read(testing.allocator, &bad));
        try expectError(error.EngramRead, t.read(testing.allocator, &.{ 5, id }));
    }
}

test "engram: readPartsFor keeps decode/verify batches at <= 6 pread ops/thread for disk vs resident scales (tunable 1..64)" {
    const saved = engram_store.par_threads_override;
    defer engram_store.par_threads_override = saved;

    engram_store.par_threads_override = DEFAULT_PAR_THREADS;
    // Resident scales / BF16 (1 op/row): target <= 6 ops/thread up to default maxParThreads (64).
    for ([_][2]usize{ .{ 0, 1 }, .{ 1, 1 }, .{ 4, 1 }, .{ 24, 4 }, .{ 32, 6 }, .{ 48, 8 }, .{ 64, 11 }, .{ 96, 16 }, .{ 144, 24 }, .{ 192, 32 }, .{ 384, 64 }, .{ 49152, 64 } }) |c|
        try testing.expectEqual(c[1], readPartsFor(c[0], false));

    // Disk-backed scales (2 ops/row): n=48..192 wakes 16..64 threads (<= 6 ops/thread up to n=192)
    // and keeps full QD=64 on wide 2048-row prefill batches.
    for ([_][2]usize{ .{ 0, 1 }, .{ 1, 1 }, .{ 2, 1 }, .{ 4, 2 }, .{ 8, 3 }, .{ 16, 6 }, .{ 24, 8 }, .{ 48, 16 }, .{ 64, 22 }, .{ 96, 32 }, .{ 144, 48 }, .{ 192, 64 }, .{ 2048, 64 } }) |c|
        try testing.expectEqual(c[1], readPartsFor(c[0], true));

    engram_store.par_threads_override = 32;
    for ([_][2]usize{ .{ 0, 1 }, .{ 24, 4 }, .{ 192, 32 }, .{ 512, 32 }, .{ 49152, 32 } }) |c|
        try testing.expectEqual(c[1], readParts(c[0]));
    try testing.expectEqual(@as(usize, 32), readPartsFor(144, true));
    try testing.expectEqual(@as(usize, 32), readPartsFor(192, true));

    engram_store.par_threads_override = 16;
    try testing.expectEqual(@as(usize, 16), readParts(1024));
    try testing.expectEqual(@as(usize, 16), readPartsFor(64, true));
    try testing.expectEqual(@as(usize, 1), parseParThreads("1").?);
    try testing.expectEqual(@as(usize, 24), parseParThreads("24").?);
    try testing.expectEqual(@as(usize, 64), parseParThreads("128").?);
    try testing.expectEqual(@as(?usize, null), parseParThreads("0"));
    try testing.expectEqual(@as(?usize, null), parseParThreads("abc"));
}

test "engram: direct F_NOCACHE reads preserve bit-exact rows across disk and resident scales" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 1000;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer t.close();
    var ids: [296]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 389) % rows);

    const saved_par = engram_store.par_threads_override;
    defer engram_store.par_threads_override = saved_par;
    engram_store.par_threads_override = DEFAULT_PAR_THREADS;

    // Disk-backed scales under unconditional F_NOCACHE=1 across narrow and wide batch sizes.
    for ([_]usize{ 16, 64, 255, 256, ids.len }) |n| {
        const raw = try t.read(testing.allocator, ids[0..n]);
        defer raw.deinit(testing.allocator);
        try expectPatternRows(raw, ids[0..n]);
    }

    // RAM-resident scales under unconditional F_NOCACHE=1 across narrow and wide batch sizes.
    try t.loadResidentScales(testing.allocator);
    try testing.expect(t.hasResidentScales());
    for ([_]usize{ 24, 32, 48, ids.len }) |n| {
        const raw = try t.read(testing.allocator, ids[0..n]);
        defer raw.deinit(testing.allocator);
        try expectPatternRows(raw, ids[0..n]);
    }
}

test "engram: a row cache serves repeats from RAM with the bytes a pread gives, through evictions" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var plain = try Table.open(testing.allocator, dir, layer1, 4, 64);
    defer plain.close();
    var cached = try Table.open(testing.allocator, dir, layer1, 4, 64);
    defer cached.close();
    var cache = try RowCache.init(testing.allocator, RowCache.WAYS, 64, 2);
    defer cache.deinit();
    cached.cache = &cache;
    for ([_][]const u32{ &.{ 3, 0, 3 }, &.{3}, &.{ 0, 1, 2 }, &.{ 2, 1, 0, 3, 3 } }) |ids| {
        const want = try plain.read(testing.allocator, ids);
        defer want.deinit(testing.allocator);
        const got = try cached.read(testing.allocator, ids);
        defer got.deinit(testing.allocator);
        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
    }
    // {3, 0, 3}: row 3 is read once; {3}: a hit.
    try testing.expect(cache.hits >= 2);
    try testing.expectEqual(@as(u64, 12), cache.hits + cache.misses);
    try expectError(error.EngramRead, cached.read(testing.allocator, &.{ 1, 7 }));
}

test "engram: a full row-cache set gates eviction on 2-hit doorkeeper and gives up its least recent row on 2nd sighting" {
    var c = try RowCache.init(testing.allocator, RowCache.WAYS, 1, 1);
    defer c.deinit();
    var w: [1]u8 = undefined;
    var sc: [1]u8 = undefined;
    var missed: [1]u32 = undefined;
    // First WAYS (8) rows fill cold EMPTY slots immediately on 1st sighting.
    for (0..RowCache.WAYS) |id| {
        const ids = [_]u32{@intCast(id)};
        w[0] = @intCast(id);
        sc[0] = @intCast(id);
        try testing.expectEqual(@as(usize, 1), c.lookup(&ids, &w, &sc, &missed));
        c.insert(&ids, &missed, &w, &sc);
        // Keep row 0 the most recent so row 1 is the LRU victim once the set is full.
        if (id > 0) try testing.expectEqual(@as(usize, 0), c.lookup(&.{0}, &w, &sc, &missed));
    }
    try testing.expectEqual(@as(u64, 0), c.admit_rejects);
    // 1st sighting of row 8 on a FULL set is rejected by the doorkeeper; row 1 stays hot.
    w[0] = 8;
    sc[0] = 8;
    try testing.expectEqual(@as(usize, 1), c.lookup(&.{8}, &w, &sc, &missed));
    c.insert(&.{8}, &missed, &w, &sc);
    try testing.expectEqual(@as(u64, 1), c.admit_rejects);
    try testing.expect(c.hasAll(&.{ 0, 1, 2, 3, 4, 5, 6, 7 }));
    try testing.expect(!c.hasAll(&.{8}));
    // Keep row 0 most recent again before 2nd sighting of row 8.
    try testing.expectEqual(@as(usize, 0), c.lookup(&.{0}, &w, &sc, &missed));
    // 2nd sighting of row 8 passes the doorkeeper and replaces the least recent row (row 1).
    w[0] = 8;
    sc[0] = 8;
    try testing.expectEqual(@as(usize, 1), c.lookup(&.{8}, &w, &sc, &missed));
    c.insert(&.{8}, &missed, &w, &sc);
    try testing.expectEqual(@as(usize, 1), c.lookup(&.{1}, &w, &sc, &missed));
    try testing.expectEqual(@as(usize, 0), c.lookup(&.{8}, &w, &sc, &missed));
    try testing.expectEqual(@as(u8, 8), w[0]);
}

test "engram: wide row-cache batches split over threads return exact payload bytes" {
    const gpa = testing.allocator;
    const wl = 4;
    const sl = 1;
    const rows = 64 * RowCache.WAYS;
    const n = 140_000;
    var cache = try RowCache.init(gpa, rows, wl, sl);
    defer cache.deinit();
    const ids = try gpa.alloc(u32, n);
    defer gpa.free(ids);
    const missed = try gpa.alloc(u32, n);
    defer gpa.free(missed);
    const w = try gpa.alloc(u8, n * wl);
    defer gpa.free(w);
    const s = try gpa.alloc(u8, n * sl);
    defer gpa.free(s);
    var prng = std.Random.DefaultPrng.init(23);
    const rnd = prng.random();
    for (0..4) |round| {
        for (ids) |*id| id.* = if (rnd.uintLessThan(u32, 64) == 0) RowCache.EMPTY else rnd.uintLessThan(u32, 6 * rows);
        for (ids, 0..) |id, i| {
            for (w[i * wl ..][0..wl], 0..) |*b, c| b.* = patternByte(0, id, c);
            s[i] = patternByte(1, id, 0);
        }
        for (missed, 0..) |*pos, i| pos.* = @intCast(i);
        if (round % 2 == 1) std.mem.sortUnstable(u32, missed, @as([]const u32, ids), struct {
            fn less(by: []const u32, x: u32, y: u32) bool {
                return if (by[x] != by[y]) by[x] < by[y] else x < y;
            }
        }.less);
        cache.insert(ids, missed, w, s);
        var held: usize = 0;
        for (cache.keys) |k| if (k != RowCache.EMPTY) {
            ids[held] = k;
            held += 1;
        };
        try testing.expect(held > 0);
        for (ids[held..]) |*id| id.* = ids[rnd.uintLessThan(usize, held)];
        rnd.shuffle(u32, ids);
        try testing.expect(cache.hasAll(ids));
        @memset(w, 0);
        @memset(s, 0);
        try testing.expect(cache.tryLookupAll(ids, w, s));
        for (ids, 0..) |id, i| {
            for (w[i * wl ..][0..wl], 0..) |b, c| try testing.expectEqual(patternByte(0, id, c), b);
            try testing.expectEqual(patternByte(1, id, 0), s[i]);
        }
    }
}

/// Stands in for every peer of one rank: votes as the rank does, and serves each peer's stripe from a plain read.
const StripePeers = struct {
    plain: *const Table,
    uniq: []const u32,
    size: u32,
    rank: u32,

    fn gather(ctx: ?*anyopaque, gpa: std.mem.Allocator, local: []const u8, max_peer_bytes: usize, offsets: *[8]usize, lens: *[8]usize) ![]u8 {
        try testing.expect(local.len <= max_peer_bytes);
        const self: *const StripePeers = @ptrCast(@alignCast(ctx.?));
        const row = self.plain.w_row + self.plain.sdim;
        if (local.len % row != 0) {
            const out = try gpa.alloc(u8, self.size);
            @memset(out, local[0]);
            for (0..self.size) |r| {
                offsets[r] = r;
                lens[r] = 1;
            }
            return out;
        }
        const out = try gpa.alloc(u8, self.uniq.len * row);
        errdefer gpa.free(out);
        const mine = try gpa.alloc(u32, self.uniq.len / self.size + 1);
        defer gpa.free(mine);
        var at: usize = 0;
        for (0..self.size) |r| {
            var k: usize = 0;
            var i = r;
            while (i < self.uniq.len) : (i += self.size) {
                mine[k] = self.uniq[i];
                k += 1;
            }
            const raw = try self.plain.read(gpa, mine[0..k]);
            defer raw.deinit(gpa);
            offsets[r] = at;
            lens[r] = raw.w.len + raw.s.len;
            @memcpy(out[at..][0..raw.w.len], raw.w);
            @memcpy(out[at + raw.w.len ..][0..raw.s.len], raw.s);
            if (r == self.rank) try testing.expectEqualSlices(u8, out[at..][0..lens[r]], local);
            at += lens[r];
        }
        return out;
    }
};

test "engram: a wide TP exchange puts every rank's rows at each position of their id, cold and warm" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpa = testing.allocator;
    const rows = 40_000;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var plain = try Table.open(gpa, dir, layer1, rows, 64);
    defer plain.close();
    const ids = try gpa.alloc(u32, 140_000);
    defer gpa.free(ids);
    var prng = std.Random.DefaultPrng.init(31);
    for (ids) |*id| id.* = prng.random().uintLessThan(u32, rows);
    const want = try plain.read(gpa, ids);
    defer want.deinit(gpa);
    const uniq = try gpa.dupe(u32, ids);
    defer gpa.free(uniq);
    std.mem.sortUnstable(u32, uniq, {}, std.sort.asc(u32));
    var distinct: usize = 0;
    for (uniq, 0..) |id, i| if (i == 0 or id != uniq[i - 1]) {
        uniq[distinct] = id;
        distinct += 1;
    };
    for ([_][2]u32{ .{ 2, 0 }, .{ 4, 3 } }) |world| {
        // Size cache with headroom above `rows` so Fibonacci set mixing fits all `rows` ids without collision evictions (max_per_set <= 7 < WAYS).
        var cache = try RowCache.init(gpa, rows * 8, plain.w_row, plain.sdim);
        defer cache.deinit();
        var table = plain;
        table.cache = &cache;
        var peers: StripePeers = .{ .plain = &plain, .uniq = uniq[0..distinct], .size = world[0], .rank = world[1] };
        const ex: ShardExchange = .{ .rank = world[1], .size = world[0], .ctx = &peers, .all_gather = StripePeers.gather };
        for ([_]bool{ false, true }) |warm| {
            try testing.expectEqual(warm, cache.hasAll(ids));
            const got = try table.readSharded(gpa, ids, ex);
            defer got.deinit(gpa);
            try testing.expectEqualSlices(u8, want.w, got.w);
            try testing.expectEqualSlices(u8, want.s, got.s);
        }
    }
}

test "engram: a stripe orders a wide batch by id, then position, at every id width" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const ids = try gpa.alloc(u32, 3 * WIDE_READ_ROWS + 1);
    defer gpa.free(ids);
    const got = try gpa.alloc(u32, ids.len);
    defer gpa.free(got);
    const want = try gpa.alloc(u32, ids.len);
    defer gpa.free(want);
    for ([_]u32{ 0, 7, 2047, 1 << 22, std.math.maxInt(u32) }) |top| {
        for (ids) |*id| id.* = prng.random().uintAtMost(u32, top);
        ids[0] = top;
        for (want, 0..) |*pos, i| pos.* = @intCast(i);
        std.mem.sort(u32, want, @as([]const u32, ids), Stripe.less);
        Stripe.sortById(gpa, ids, got);
        try testing.expectEqualSlices(u32, want, got);
    }
}

test "engram: a prefetch hands each span's rows as a gather of the same ids would" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
    defer t.close();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    // 5 tokens, 2 layers, 2 columns: ids [(token * 2 + layer) * 2 + column]; spans of 2 leave a ragged last one.
    var ids: [5 * 2 * 2]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 3 + 1) % 4);
    const tables = [_]*const Table{ &t, &t };
    var pf = try Prefetch.start(testing.allocator, &tables, &.{ .{ .at = 0, .len = 5, .ids = &ids }, .{ .at = 5, .len = 2, .ids = ids[0..8] } }, 2, 2);
    defer pf.finish();
    try testing.expect(pf.covers(5, 2) and pf.covers(0, 3) and !pf.covers(0, 6) and !pf.covers(4, 1));
    for (0..2) |layer| for (0..3) |k| {
        const lo = k * 2;
        const hi = @min(5, lo + 2);
        var mine: [4]u32 = undefined;
        for (lo..hi) |tok| @memcpy(mine[(tok - lo) * 2 ..][0..2], ids[(tok * 2 + layer) * 2 ..][0..2]);
        const want = try t.gather(testing.allocator, mine[0 .. (hi - lo) * 2], s);
        defer _ = mlx.mlx_array_free(want);
        const raw = try pf.take(0, layer, k);
        defer raw.deinit(testing.allocator);
        const got = try t.dequant(raw, (hi - lo) * 2, s);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(want));
        try mlx.check(mlx.mlx_array_eval(got));
        const n = (hi - lo) * 2 * 64;
        try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0..n], mlx.mlx_array_data_float32(got).?[0..n]);
    };
}

test "engram: a prefetch of a rank's slices reads exactly those tokens' rows, in the order of the slices" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
    defer t.close();
    // 6 tokens, 2 layers, 2 columns, ids [(token * 2 + layer) * 2 + column]; a rank's slices are tokens 1..3 and 4..6.
    var ids: [6 * 2 * 2]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 3 + 1) % 4);
    const slices = [_][2]usize{ .{ 1, 3 }, .{ 4, 6 } };
    const mine = try Prefetch.sliceIds(testing.allocator, &ids, 2 * 2, &slices);
    defer testing.allocator.free(mine);
    try testing.expectEqualSlices(u32, ids[4..12], mine[0..8]);
    try testing.expectEqualSlices(u32, ids[16..24], mine[8..16]);
    try expectError(error.EngramRead, Prefetch.sliceIds(testing.allocator, &ids, 4, &.{.{ 5, 7 }}));
    try expectError(error.EngramRead, Prefetch.sliceIds(testing.allocator, &ids, 4, &.{.{ 3, 2 }}));
    const tables = [_]*const Table{ &t, &t };
    var pf = try Prefetch.start(testing.allocator, &tables, &.{.{ .at = 0, .len = 4, .ids = mine }}, 2, 4);
    defer pf.finish();
    try testing.expect(pf.matches(0, mine) and !pf.matches(0, &ids));
    for (0..2) |layer| {
        var want_ids: [8]u32 = undefined;
        for ([_]usize{ 1, 2, 4, 5 }, 0..) |tok, j| @memcpy(want_ids[j * 2 ..][0..2], ids[(tok * 2 + layer) * 2 ..][0..2]);
        const want = try t.read(testing.allocator, want_ids[0..8]);
        defer want.deinit(testing.allocator);
        const got = try pf.take(0, layer, 0);
        defer got.deinit(testing.allocator);
        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
    }
}

test "engram: an id repeated within a batch is read from the shard once and fills every place it sits" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var t = try Table.open(testing.allocator, dir, layer1, 4, 64);
    defer t.close();
    var rows_read: std.atomic.Value(u64) = .init(0);
    t.rows_read = &rows_read;
    var wide: [144]u32 = undefined;
    for (&wide, 0..) |*id, i| id.* = @intCast((i * 7 + i / 5) % 4);
    for ([_][]const u32{ &.{ 3, 1, 3, 3, 0, 1, 2, 3 }, &.{ 2, 2 }, &.{1}, &wide }) |ids| {
        const before = rows_read.load(.monotonic);
        const got = try t.read(testing.allocator, ids);
        defer got.deinit(testing.allocator);
        var distinct: u64 = 0;
        for (0..4) |r| distinct += @intFromBool(std.mem.indexOfScalar(u32, ids, @intCast(r)) != null);
        try testing.expectEqual(distinct, rows_read.load(.monotonic) - before);
        for (ids, 0..) |id, i| {
            try testing.expectEqual(@as(u8, @intCast(127 + id)), got.s[2 * i]);
            try testing.expectEqual(@as(u8, 126), got.s[2 * i + 1]);
            try testing.expect(std.mem.allEqual(u8, got.w[64 * i ..][0..64], 0x38));
        }
    }
    try expectError(error.EngramRead, t.read(testing.allocator, &.{ 7, 7 }));
}

test "engram: with a row cache a repeated missed id is read once, and a cached one not at all" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var t = try Table.open(testing.allocator, dir, layer1, 4, 64);
    defer t.close();
    var cache = try RowCache.init(testing.allocator, 4 * RowCache.WAYS, 64, 2);
    defer cache.deinit();
    t.cache = &cache;
    var rows_read: std.atomic.Value(u64) = .init(0);
    t.rows_read = &rows_read;
    for ([_]struct { ids: []const u32, reads: u64 }{
        .{ .ids = &.{ 2, 1, 2, 2, 1 }, .reads = 2 },
        .{ .ids = &.{ 1, 2, 3, 3 }, .reads = 1 },
        .{ .ids = &.{ 3, 2, 1, 2 }, .reads = 0 },
    }) |c| {
        const before = rows_read.load(.monotonic);
        const got = try t.read(testing.allocator, c.ids);
        defer got.deinit(testing.allocator);
        try testing.expectEqual(c.reads, rows_read.load(.monotonic) - before);
        for (c.ids, 0..) |id, i| try testing.expectEqual(@as(u8, @intCast(127 + id)), got.s[2 * i]);
    }
}

test "engram: a bad id in a helper thread's rows fails the read" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
    defer t.close();
    // 64 rows make four parts; part k takes the rows j with j % 4 == k, so row 17 is a helper's.
    var ids: [64]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i % 4);
    var w: [64 * 64]u8 = undefined;
    var sc: [64 * 2]u8 = undefined;
    try t.readInto(&ids, null, &w, &sc);
    ids[17] = 7;
    try expectError(error.EngramRead, t.readInto(&ids, null, &w, &sc));
}

test "engram: a prefetch is the next chunk's only when its grid starts there and holds the same row ids" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    var t = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, 4, 64);
    defer t.close();
    // 5 tokens, 2 tables, 2 columns.
    var ids: [5 * 2 * 2]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 3 + 1) % 4);
    const tables = [_]*const Table{ &t, &t };
    var pf = try Prefetch.start(testing.allocator, &tables, &.{.{ .at = 7, .len = 5, .ids = &ids }}, 2, 5);
    defer pf.finish();
    try testing.expect(pf.matches(7, &ids) and pf.matches(7, ids[0..8]) and pf.matches(7, &.{}));
    try testing.expect(!pf.matches(6, &ids) and !pf.matches(8, ids[0..8]));
    var longer: [5 * 2 * 2 + 4]u32 = undefined;
    @memcpy(longer[0..ids.len], &ids);
    @memset(longer[ids.len..], 0);
    try testing.expect(!pf.matches(7, &longer));
    var other = ids;
    other[9] ^= 1;
    try testing.expect(!pf.matches(7, &other) and pf.matches(7, other[0..8]));
    for (0..2) |layer| (try pf.take(7, layer, 0)).deinit(testing.allocator);
    var read: @import("test_wait.zig").Bounded = .{ .what = "the prefetch thread to finish its reads" };
    while (!pf.finished()) try read.tick();
}

test "engram: a module drawn with its own hash id and a seed" {
    // Modules at layers 1, 11, 21, 31 hash with the 1-based ids 2, 12, 22, 32; its config lists the
    // 16 primes of each, which are the derived ones. Multipliers: numpy over an identity map (120818 ids).
    var g: Geometry = .{ .n = 4, .layers = .{ 1, 11, 21, 31 }, .hash_ids = .{ 2, 12, 22, 32 }, .rows = .{ 164994380, 164999008, 165004086, 165008942 }, .max_ngram = 3, .vocab_size = 10312000, .heads = 8, .head_dim = 96, .pad_id = 120002, .compressed_vocab = 120818 };
    const h = try Hash.init(g, 120002);
    const want = [4][3]u64{
        .{ 62749575316035, 30426722171175, 18574837598557 },
        .{ 14916611332703, 34290019069965, 64992498366675 },
        .{ 55942601167937, 16505523750331, 42928537650479 },
        .{ 22330137526737, 12836963598171, 17229190754683 },
    };
    for (want, 0..) |row, l| try testing.expectEqualSlices(u64, &row, h.mult[l][0..3]);
    try testing.expectEqualSlices(u64, &.{ 10312007, 10312021, 10312039 }, h.primes[0][0..3]);
    try testing.expectEqualSlices(u64, &.{ 10313179, 10313189, 10313201 }, h.primes[3][13..16]);
    g.seed = 5;
    try testing.expectEqualSlices(u64, &.{ 8224917011737, 28807692472155, 5317873185359 }, (try Hash.init(g, 120002)).mult[0][0..3]);
}

test "engram wide pread starts at SSD queue depth only when uncached" {
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 8193;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    var ids: [rows]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(rows - 1 - i);
    const saved = engram_store.par_threads_override;
    defer engram_store.par_threads_override = saved;
    engram_store.par_threads_override = 8;
    first_readers_for_test = 0;
    const direct = try table.read(testing.allocator, ids[0..WIDE_READ_ROWS]);
    defer direct.deinit(testing.allocator);
    try testing.expectEqual(readPartsFor(WIDE_READ_ROWS, true), first_readers_for_test);
    try expectPatternRows(direct, ids[0..WIDE_READ_ROWS]);

    setFdNoCache(table.fd, false);
    table.page_cache = true;
    engram_store.par_threads_override = 1;
    peak_readers_for_test = 0;
    const serial = try table.read(testing.allocator, ids[0..WIDE_READ_ROWS]);
    serial.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), peak_readers_for_test);

    engram_store.par_threads_override = 8;
    first_readers_for_test = 0;
    const raw = try table.read(testing.allocator, &ids);
    defer raw.deinit(testing.allocator);
    try expectPatternRows(raw, &ids);
    try testing.expectEqual(@as(usize, 4), first_readers_for_test);

    const MixedPages = struct {
        threadlocal var samples: usize = 0;

        fn cached() u64 {
            return 0;
        }

        fn bytes() u64 {
            samples += 1;
            return if (samples >= 3) 16384 else 0;
        }
    };
    @memset(raw.w, 0);
    @memset(raw.s, 0);
    MixedPages.samples = 0;
    var job = Table.Job.fromTable(&table, &ids, null, raw.w, raw.s);
    defer job.deinit();
    // Use a controlled counter so unrelated process I/O cannot widen the cached read.
    peak_readers_for_test = 0;
    try job.readWide(ids.len, MixedPages.cached);
    try testing.expectEqual(@as(usize, 4), peak_readers_for_test);
    try expectPatternRows(raw, &ids);
    @memset(raw.w, 0);
    @memset(raw.s, 0);
    try job.readWide(ids.len, MixedPages.bytes);
    try testing.expectEqual(maxParThreads(), peak_readers_for_test);
    try testing.expectEqual(@as(usize, 3), MixedPages.samples);
    try expectPatternRows(raw, &ids);
}

test "engram ReadPool and inline RowCache tryReadCached match Table.read without SSD hits" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();
    const cache = try RowCache.create(testing.allocator, rows * 2, table.w_row, table.sdim);
    defer cache.destroy();
    var reads = std.atomic.Value(u64).init(0);
    table.pool = pool;
    table.cache = cache;
    table.rows_read = &reads;

    // Cold miss returns null with zero stat mutation or shard reads.
    const probe = [_]u32{ 3, 17, 42, 63, 17 };
    try testing.expect((try table.tryReadCached(testing.allocator, &probe)) == null);
    try testing.expectEqual(@as(u64, 0), cache.hits);
    try testing.expectEqual(@as(u64, 0), cache.misses);
    try testing.expectEqual(@as(u64, 0), reads.load(.monotonic));

    // Pooled multi-part read warms cache and matches exact pattern bytes.
    var all_ids: [rows]u32 = undefined;
    for (&all_ids, 0..) |*id, i| id.* = @intCast(i);
    const warmed = try table.read(testing.allocator, &all_ids);
    defer warmed.deinit(testing.allocator);
    try expectPatternRows(warmed, &all_ids);
    try testing.expectEqual(@as(u64, rows), reads.load(.monotonic));

    // Hot tryReadCached returns exact rows with zero additional shard reads.
    const cached = (try table.tryReadCached(testing.allocator, &probe)).?;
    defer cached.deinit(testing.allocator);
    try expectPatternRows(cached, &probe);
    try testing.expectEqual(@as(u64, rows), reads.load(.monotonic));

    // Exercise both a split grid and a joined verify span beyond sixteen tokens.
    const tables = [_]*const Table{ &table, &table };
    inline for (.{ 2, 17 }) |span| {
        const tokens = if (span == 2) 4 else span;
        var pf_ids: [tokens * 2 * 2]u32 = undefined;
        for (&pf_ids, 0..) |*id, i| id.* = @intCast((i * 7 + 5) % rows);
        const pf = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = tokens, .ids = &pf_ids }}, 2, span);
        defer pf.finish();
        for (0..2) |layer| for (0..tokens / span) |k| {
            const raw = try pf.take(0, layer, k);
            defer raw.deinit(testing.allocator);
            var want: [span * 2]u32 = undefined;
            for (0..span) |t| @memcpy(want[t * 2 ..][0..2], pf_ids[((k * span + t) * 2 + layer) * 2 ..][0..2]);
            try expectPatternRows(raw, &want);
        };
    }
    try testing.expectEqual(@as(u64, rows), reads.load(.monotonic));
}

test "engram: priority Prefetch multi-row gather is bit-exact vs Table.read (c=4 joined parity)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();
    const cache = try RowCache.create(testing.allocator, rows * 2, table.w_row, table.sdim);
    defer cache.destroy();
    table.pool = pool;
    table.cache = cache;

    // Four joined requests x 2 tables x 2 cols ids (the c=4 narrow shape), deduped by read.
    const total_tokens = 4;
    const nc = 2;
    const n_layers = 2;
    var ids: [total_tokens * n_layers * nc]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 7 + 5) % rows);
    const tables = [_]*const Table{ &table, &table };

    // Read the reference independently of the cache populated by the priority job.
    var uncached = table;
    uncached.cache = null;
    for (0..n_layers) |layer| {
        var mine: [total_tokens * nc]u32 = undefined;
        for (0..total_tokens) |t| @memcpy(mine[t * nc ..][0..nc], ids[(t * n_layers + layer) * nc ..][0..nc]);
        // Keep the first priority gather cold so it exercises the disk path.
        const pf = try Prefetch.startPriority(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = total_tokens, .ids = &ids }}, nc, total_tokens);
        defer pf.finish();
        const raw = try pf.take(0, layer, 0);
        defer raw.deinit(testing.allocator);
        const reference = try uncached.read(testing.allocator, &mine);
        defer reference.deinit(testing.allocator);

        try testing.expectEqualSlices(u8, reference.w, raw.w);
        try testing.expectEqualSlices(u8, reference.s, raw.s);
        try expectPatternRows(raw, &mine);
    }

    // Concurrent callers on the shared pool/cache (the c=4 overlap shape): two priority
    // gathers in flight at once must both return the reference bytes.
    {
        var mine0: [total_tokens * nc]u32 = undefined;
        for (0..total_tokens) |t| @memcpy(mine0[t * nc ..][0..nc], ids[(t * n_layers + 0) * nc ..][0..nc]);
        const pf_a = try Prefetch.startPriority(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = total_tokens, .ids = &ids }}, nc, total_tokens);
        defer pf_a.finish();
        const pf_b = try Prefetch.startPriority(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = total_tokens, .ids = &ids }}, nc, total_tokens);
        defer pf_b.finish();
        const ra = try pf_a.take(0, 0, 0);
        defer ra.deinit(testing.allocator);
        const rb = try pf_b.take(0, 0, 0);
        defer rb.deinit(testing.allocator);
        try testing.expectEqualSlices(u8, ra.w, rb.w);
        try testing.expectEqualSlices(u8, ra.s, rb.s);
        try expectPatternRows(ra, &mine0);
        try expectPatternRows(rb, &mine0);
    }
}

test "engram: RowCache ignores the EMPTY sentinel so tryReadCached and read reject maxInt(u32)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    const cache = try RowCache.create(testing.allocator, rows * 2, table.w_row, table.sdim);
    defer cache.destroy();
    table.cache = cache;

    const sentinel = [_]u32{std.math.maxInt(u32)};
    try testing.expect(!cache.hasAll(&sentinel));
    try testing.expect((try table.tryReadCached(testing.allocator, &sentinel)) == null);
    try testing.expectEqual(@as(u64, 0), cache.hits);
    try testing.expectEqual(@as(u64, 0), cache.misses);
    try expectError(error.EngramRead, table.read(testing.allocator, &sentinel));

    var w: [64]u8 = @splat(0xaa);
    var sc: [2]u8 = @splat(0xbb);
    cache.insert(&sentinel, &.{0}, &w, &sc);
    try testing.expect(!cache.hasAll(&sentinel));
}

test "engram: Prefetch refuses invalid specs and out-of-range take indices without crossing layers" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();

    var pf_ids: [4 * 2 * 2]u32 = undefined;
    for (&pf_ids, 0..) |*id, i| id.* = @intCast((i * 7 + 5) % rows);
    const tables = [_]*const Table{ &table, &table };

    try expectError(error.EngramRead, Prefetch.startWithPool(pool, testing.allocator, &.{}, &.{.{ .at = 0, .len = 4, .ids = &pf_ids }}, 2, 2));
    try expectError(error.EngramRead, Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 4, .ids = &pf_ids }}, 2, 0));
    try expectError(error.EngramRead, Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 4, .ids = pf_ids[0..4] }}, 2, 2));

    const pf = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 4, .ids = &pf_ids }}, 2, 2);
    defer pf.finish();
    // Out-of-range span k must refuse instead of stealing layer 1's span 0.
    try expectError(error.EngramRead, pf.take(0, 0, 2));
    try expectError(error.EngramRead, pf.take(0, 2, 0));
    // Layer 1's span 0 must still be intact.
    const raw = try pf.take(0, 1, 0);
    defer raw.deinit(testing.allocator);
    var want: [4]u32 = undefined;
    for (0..2) |t| @memcpy(want[t * 2 ..][0..2], pf_ids[(t * 2 + 1) * 2 ..][0..2]);
    try expectPatternRows(raw, &want);
}

test "engram: a BF16 table opens with F_NOCACHE=1 and reads exact rows" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const hdr = "{\"layers.1.engram.weight\":{\"dtype\":\"BF16\",\"shape\":[4,64],\"data_offsets\":[0,512]}}";
    var shard: [8 + hdr.len + 512]u8 = undefined;
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    @memset(shard[8 + hdr.len ..], 0x3f);
    try td.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = &shard });

    const Hook = struct {
        var events: [4]bool = undefined;
        var count: usize = 0;
        fn on(_: c_int, enable: bool) void {
            if (count < events.len) {
                events[count] = enable;
                count += 1;
            }
        }
    };
    const saved_hooks = engram_store.test_hooks;
    defer engram_store.test_hooks = saved_hooks;
    Hook.count = 0;
    engram_store.test_hooks = .{ .on_fcntl_nocache = Hook.on };

    var buf: [512]u8 = undefined;
    var table = try Table.openBf16(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], "layers.1.engram.weight", 4, 64);
    defer table.close();
    try testing.expectEqual(@as(usize, 1), Hook.count);
    try testing.expect(Hook.events[0]);

    const raw = try table.read(testing.allocator, &.{ 0, 2, 3 });
    defer raw.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 3 * 128), raw.w.len);
    try testing.expectEqual(@as(usize, 0), raw.s.len);
    try testing.expect(std.mem.allEqual(u8, raw.w, 0x3f));
}

test "engram: Prefetch.take wakes and returns EngramRead when stopped or submitted to a stopped pool" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();

    // 1. Submitting a Prefetch to a stopping ReadPool marks it ended so take returns EngramRead instead of hanging.
    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();
    const core = pool.core.?;
    core.pf_mu.lockUncancelable(io);
    core.pf_stop = true;
    core.pf_cv.broadcast(io);
    core.pf_mu.unlock(io);

    var pf_ids: [4 * 2]u32 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const tables = [_]*const Table{&table};
    const pf = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 4, .ids = &pf_ids }}, 2, 2);
    defer pf.finish();
    try testing.expect(pf.finished());
    try expectError(error.EngramRead, pf.take(0, 0, 0));

    // 2. A waiter already asleep in Prefetch.take wakes when markEnded fires on a pending item.
    var items = [_]Prefetch.Item{.{}};
    var grids = [_]Prefetch.Grid{.{ .at = 0, .len = 2, .ids = pf_ids[0..4], .items = &items }};
    var manual: Prefetch = .{ .gpa = testing.allocator, .tables = &tables, .grids = &grids, .span = 2, .nc = 2 };
    const Waiter = struct {
        pf: *Prefetch,
        entered: std.atomic.Value(bool) = .init(false),
        got_err: bool = false,
        fn run(self: *@This()) void {
            self.entered.store(true, .release);
            _ = self.pf.take(0, 0, 0) catch |e| {
                self.got_err = (e == error.EngramRead);
                return;
            };
        }
    };
    var waiter: Waiter = .{ .pf = &manual };
    {
        const th = try std.Thread.spawn(.{}, Waiter.run, .{&waiter});
        defer {
            manual.markEnded();
            th.join();
        }
        var entered: @import("test_wait.zig").Bounded = .{ .what = "the waiter to enter Prefetch.take" };
        while (!waiter.entered.load(.acquire)) try entered.tick();
    }
    try testing.expect(waiter.got_err);

    // 3. ReadPool.runTasks handles parts == 0 and parts > PAR_THREADS without underflow or worker-table OOB.
    const active_pool = try ReadPool.create(testing.allocator);
    defer active_pool.destroy();
    var w: [4 * 64]u8 align(4) = undefined;
    var sc: [4 * 2]u8 align(4) = undefined;
    const ids = [_]u32{ 0, 1, 2, 3 };
    var job = Table.Job.fromTable(&table, &ids, null, &w, &sc);
    defer job.deinit();
    try testing.expect(Table.Job.runRangeOnPool(active_pool, &job, 0, 4, 0));
    try testing.expect(Table.Job.runRangeOnPool(active_pool, &job, 0, 4, PAR_THREADS_MAX + 4));
    try expectPatternRows(.{ .w = &w, .s = &sc }, &ids);
}

const FaultHarness = struct {
    var mu: std.Io.Mutex = .init;
    var cv: std.Io.Condition = .init;

    var block_off: ?u64 = null;
    var block_len: ?usize = null;
    var max_blocks: u32 = 1;
    var blocked_count: u32 = 0;
    var release: bool = false;
    var release_on_slow: bool = false;
    var simulate_late_success: bool = false;
    var preads_after_release: u32 = 0;

    var slow_events: u32 = 0;
    var last_slow: DiagSnap = .{ .layer = 0, .offset = 0, .len = 0, .elapsed_ms = 0, .in_flight = 0 };
    var timeout_events: u32 = 0;
    var last_timeout: DiagSnap = .{ .layer = 0, .offset = 0, .len = 0, .elapsed_ms = 0, .in_flight = 0 };
    var quarantine_events: u32 = 0;
    var prefetches_destroyed: u32 = 0;
    var cores_destroyed: u32 = 0;
    var quarantined_cores_destroyed: u32 = 0;

    fn reset() void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        block_off = null;
        block_len = null;
        max_blocks = 1;
        blocked_count = 0;
        release = false;
        release_on_slow = false;
        simulate_late_success = false;
        preads_after_release = 0;
        slow_events = 0;
        last_slow = .{ .layer = 0, .offset = 0, .len = 0, .elapsed_ms = 0, .in_flight = 0 };
        timeout_events = 0;
        last_timeout = .{ .layer = 0, .offset = 0, .len = 0, .elapsed_ms = 0, .in_flight = 0 };
        quarantine_events = 0;
        prefetches_destroyed = 0;
        cores_destroyed = 0;
        quarantined_cores_destroyed = 0;
        mu.unlock(io);
    }

    fn install() void {
        reset();
        engram_store.test_hooks = .{
            .pread_fn = preadHook,
            .on_slow_read = onSlowRead,
            .on_timeout = onTimeout,
            .on_quarantine = onQuarantine,
            .on_prefetch_destroyed = onPrefetchDestroyed,
            .on_core_destroyed = onCoreDestroyed,
        };
    }

    fn uninstall() void {
        engram_store.test_hooks = .{};
    }

    fn unblockAll() void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        release = true;
        cv.broadcast(io);
        mu.unlock(io);
    }

    fn preadHook(fd: c_int, dst: []u8, off: u64) bool {
        const io = std.Io.Threaded.global_single_threaded.io();
        var should_simulate = false;
        {
            mu.lockUncancelable(io);
            defer mu.unlock(io);
            if (release and simulate_late_success) {
                preads_after_release += 1;
                @memset(dst, 0x5a);
                return true;
            }
            const off_match = if (block_off) |want| want == off else true;
            const len_match = if (block_len) |want| want == dst.len else true;
            if (!release and off_match and len_match and blocked_count < max_blocks) {
                blocked_count += 1;
                cv.broadcast(io);
                while (!release) cv.wait(io, &mu) catch {};
                should_simulate = simulate_late_success;
            }
        }
        if (should_simulate) {
            @memset(dst, 0x5a);
            return true;
        }
        expert_io.readExact(fd, dst, off) catch return false;
        return true;
    }

    fn onSlowRead(ev: DiagSnap) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        slow_events += 1;
        last_slow = ev;
        if (release_on_slow) {
            release = true;
            cv.broadcast(io);
        }
        mu.unlock(io);
    }

    fn onTimeout(ev: DiagSnap) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        timeout_events += 1;
        last_timeout = ev;
        mu.unlock(io);
    }

    fn onQuarantine() void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        quarantine_events += 1;
        mu.unlock(io);
    }

    fn onPrefetchDestroyed() void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        prefetches_destroyed += 1;
        cv.broadcast(io);
        mu.unlock(io);
    }

    fn onCoreDestroyed(was_quarantined: bool) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        mu.lockUncancelable(io);
        cores_destroyed += 1;
        if (was_quarantined) quarantined_cores_destroyed += 1;
        cv.broadcast(io);
        mu.unlock(io);
    }

    fn waitBlocked(want: u32) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const start = std.Io.Timestamp.now(io, .awake);
        mu.lockUncancelable(io);
        defer mu.unlock(io);
        while (blocked_count < want) {
            if (elapsedSince(io, start) >= 5 * std.time.ns_per_s) return error.TestWaitTimeout;
            cv.waitTimeout(io, &mu, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
        }
    }

    fn waitDestroyed(want_pf: u32, want_cores: u32, want_q_cores: u32) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const start = std.Io.Timestamp.now(io, .awake);
        mu.lockUncancelable(io);
        defer mu.unlock(io);
        while (prefetches_destroyed < want_pf or cores_destroyed < want_cores or quarantined_cores_destroyed < want_q_cores) {
            if (elapsedSince(io, start) >= 5 * std.time.ns_per_s) return error.TestWaitTimeout;
            cv.waitTimeout(io, &mu, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
        }
    }
};

test "engram: slow-read heartbeat reports exact layer, offset, and len before normal completion" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var table0 = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer table0.close();
    var table1 = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer table1.close();

    FaultHarness.install();
    defer FaultHarness.uninstall();

    const target_row: u32 = 19;
    const expected_off = table1.w_off + @as(u64, target_row) * table1.w_row;
    FaultHarness.block_off = expected_off;
    FaultHarness.block_len = table1.w_row;
    FaultHarness.release_on_slow = true;

    const pool = try ReadPool.create(testing.allocator);
    defer {
        FaultHarness.unblockAll();
        pool.destroy();
    }
    pool.heartbeat_ns = 5 * std.time.ns_per_ms;
    pool.timeout_ns = 250 * std.time.ns_per_ms;

    // 1 token, 2 layers, 2 cols: layer 0 has rows {3, 4}, layer 1 has rows {19, 20}.
    var pf_ids = [_]u32{ 3, 4, target_row, 20 };
    const tables = [_]*const Table{ &table0, &table1 };
    const pf = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 1, .ids = &pf_ids }}, 2, 1);
    defer pf.finish();

    const r0 = try pf.take(0, 0, 0);
    defer r0.deinit(testing.allocator);
    try expectPatternRows(r0, &.{ 3, 4 });

    const r1 = try pf.take(0, 1, 0);
    defer r1.deinit(testing.allocator);
    try expectPatternRows(r1, &.{ target_row, 20 });

    try testing.expect(FaultHarness.slow_events >= 1);
    try testing.expectEqual(@as(u32, 1), FaultHarness.last_slow.layer);
    try testing.expectEqual(expected_off, FaultHarness.last_slow.offset);
    try testing.expectEqual(@as(u32, table1.w_row), FaultHarness.last_slow.len);
    try testing.expect(FaultHarness.last_slow.in_flight >= 1);
    try testing.expectEqual(@as(u32, 0), FaultHarness.timeout_events);
    try testing.expectEqual(@as(u32, 0), FaultHarness.quarantine_events);
}

test "engram: stuck pread times out, quarantines pool, serves fresh Prefetch, and frees cleanly on late unblock" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    // Heap-allocate Table + RowCache so we can destroy & poison them BEFORE unblocking the detached worker.
    const heap_table = try testing.allocator.create(Table);
    var heap_table_alive = true;
    heap_table.* = try Table.open(testing.allocator, dir, layer1, rows, 64);
    errdefer if (heap_table_alive) {
        heap_table.close();
        testing.allocator.destroy(heap_table);
    };
    const cache = try RowCache.create(testing.allocator, rows, heap_table.w_row, heap_table.sdim);
    var cache_alive = true;
    errdefer if (cache_alive) cache.destroy();
    heap_table.cache = cache;

    var healthy_table = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer healthy_table.close();

    FaultHarness.install();
    defer FaultHarness.uninstall();

    const stuck_row: u32 = 11;
    const expected_off = heap_table.w_off + @as(u64, stuck_row) * heap_table.w_row;
    FaultHarness.block_off = expected_off;
    FaultHarness.block_len = heap_table.w_row;
    FaultHarness.max_blocks = engram_store.PF_WORKERS_MAX;
    FaultHarness.simulate_late_success = true;

    const pool = try ReadPool.create(testing.allocator);
    var pool_alive = true;
    defer {
        FaultHarness.unblockAll();
        if (pool_alive) pool.destroy();
    }
    pool.heartbeat_ns = 5 * std.time.ns_per_ms;
    pool.timeout_ns = 20 * std.time.ns_per_ms;
    heap_table.pool = pool;
    healthy_table.pool = pool;

    // Saturate the lazy runners so the next healthy job must stay queued until quarantine.
    var pf1_ids = [_]u32{ stuck_row, 12, 13, 14 };
    const tables1 = [_]*const Table{ heap_table, heap_table };
    const pf1 = try Prefetch.startWithPool(pool, testing.allocator, &tables1, &.{.{ .at = 0, .len = 1, .ids = &pf1_ids }}, 2, 1);
    try FaultHarness.waitBlocked(1);

    var queued_ids = [_]u32{ 1, 2 };
    const healthy_tables = [_]*const Table{&healthy_table};
    for (1..engram_store.PF_WORKERS_MAX) |i| {
        const job = try Prefetch.startWithPool(pool, testing.allocator, &healthy_tables, &.{.{ .at = 0, .len = 1, .ids = pf1_ids[0..1] }}, 1, 1);
        // Drop the caller reference while the blocked runner still owns the job.
        defer job.release();
        defer job.requestStop();
        try FaultHarness.waitBlocked(@intCast(i + 1));
    }
    const pf_queued = try Prefetch.startWithPool(pool, testing.allocator, &healthy_tables, &.{.{ .at = 0, .len = 1, .ids = &queued_ids }}, 2, 1);

    // 1. pf1.take emits slow-read heartbeat(s), hits deadline, quarantines core1, and returns EngramReadTimeout.
    try expectError(error.EngramReadTimeout, pf1.take(0, 0, 0));
    try testing.expect(FaultHarness.slow_events >= 1);
    try testing.expectEqual(@as(u32, 0), FaultHarness.last_slow.layer);
    try testing.expectEqual(expected_off, FaultHarness.last_slow.offset);
    try testing.expectEqual(@as(u32, heap_table.w_row), FaultHarness.last_slow.len);
    try testing.expectEqual(@as(u32, 1), FaultHarness.timeout_events);
    try testing.expectEqual(expected_off, FaultHarness.last_timeout.offset);
    try testing.expectEqual(@as(u32, 1), FaultHarness.quarantine_events);

    // 2. Subsequent take on abandoned pf1 fails immediately without waiting another timeout.
    const t_again = std.Io.Timestamp.now(io, .awake);
    try expectError(error.EngramReadTimeout, pf1.take(0, 1, 0));
    try testing.expect(elapsedSince(io, t_again) < 5 * std.time.ns_per_ms);

    // 3. Queued prefetch behind stuck pf1 was drained on quarantine and returns immediately.
    try testing.expect(pf_queued.finished());
    try expectError(error.EngramRead, pf_queued.take(0, 0, 0));
    pf_queued.finish();

    // 4. pf1.finish returns immediately while worker #1 is STILL blocked.
    const t_fin = std.Io.Timestamp.now(io, .awake);
    pf1.finish();
    try testing.expect(elapsedSince(io, t_fin) < 5 * std.time.ns_per_ms);

    // 5. While worker #1 is STILL blocked, a fresh Prefetch on the SAME ReadPool + Table succeeds on replacement core2.
    var pf2_ids = [_]u32{ 21, 22, 23, 24 };
    const pf2 = try Prefetch.startWithPool(pool, testing.allocator, &healthy_tables, &.{.{ .at = 0, .len = 2, .ids = &pf2_ids }}, 2, 2);
    const r2 = try pf2.take(0, 0, 0);
    defer r2.deinit(testing.allocator);
    try expectPatternRows(r2, &pf2_ids);
    pf2.finish();

    // 6. ReadPool.destroy returns immediately while worker #1 is STILL blocked!
    const t_des = std.Io.Timestamp.now(io, .awake);
    pool.destroy();
    pool_alive = false;
    try testing.expect(elapsedSince(io, t_des) < 50 * std.time.ns_per_ms);

    // 7. Destroy RowCache + Table BEFORE unblocking worker #1 — proves zero UAF on late wakeup.
    try testing.expect(!cache.hasAll(&.{stuck_row}));
    cache.destroy();
    cache_alive = false;
    heap_table.close();
    testing.allocator.destroy(heap_table);
    heap_table_alive = false;

    // 8. Unblock detached worker #1: must exit cleanly without issuing new preads or leaking memory.
    FaultHarness.unblockAll();
    try FaultHarness.waitDestroyed(engram_store.PF_WORKERS_MAX + 2, 2, 1);
    try testing.expectEqual(@as(u32, 0), FaultHarness.preads_after_release);
}

test "engram: multi-part stuck partWorkerMain quarantines cleanly and recovers with zero leaks" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    const heap_table = try testing.allocator.create(Table);
    var heap_table_alive = true;
    heap_table.* = try Table.open(testing.allocator, dir, layer1, rows, 64);
    errdefer if (heap_table_alive) {
        heap_table.close();
        testing.allocator.destroy(heap_table);
    };
    const cache = try RowCache.create(testing.allocator, rows, heap_table.w_row, heap_table.sdim);
    var cache_alive = true;
    errdefer if (cache_alive) cache.destroy();
    heap_table.cache = cache;

    var healthy_table = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer healthy_table.close();

    FaultHarness.install();
    defer FaultHarness.uninstall();

    // 32 distinct rows => readParts(32) == 2. Part 1 (partWorkerMain) reads [16..32), including row 17.
    var ids32: [32]u32 = undefined;
    for (&ids32, 0..) |*id, i| id.* = @intCast(i);
    const stuck_row: u32 = 17;
    const expected_off = heap_table.w_off + @as(u64, stuck_row) * heap_table.w_row;
    FaultHarness.block_off = expected_off;
    FaultHarness.block_len = heap_table.w_row;
    FaultHarness.max_blocks = 1;
    FaultHarness.simulate_late_success = true;

    const pool = try ReadPool.create(testing.allocator);
    var pool_alive = true;
    defer {
        FaultHarness.unblockAll();
        if (pool_alive) pool.destroy();
    }
    pool.heartbeat_ns = 5 * std.time.ns_per_ms;
    pool.timeout_ns = 20 * std.time.ns_per_ms;
    heap_table.pool = pool;
    healthy_table.pool = pool;

    const tables1 = [_]*const Table{heap_table};
    const pf1 = try Prefetch.startWithPool(pool, testing.allocator, &tables1, &.{.{ .at = 0, .len = 16, .ids = &ids32 }}, 2, 16);
    try FaultHarness.waitBlocked(1);

    try expectError(error.EngramReadTimeout, pf1.take(0, 0, 0));
    try testing.expectEqual(expected_off, FaultHarness.last_timeout.offset);
    try testing.expectEqual(@as(u32, 1), FaultHarness.quarantine_events);
    pf1.finish();

    // Fresh multi-part Prefetch + direct multi-part Table.read on replacement core succeed while old partWorkerMain is stuck.
    const healthy_tables = [_]*const Table{&healthy_table};
    const pf2 = try Prefetch.startWithPool(pool, testing.allocator, &healthy_tables, &.{.{ .at = 0, .len = 16, .ids = &ids32 }}, 2, 16);
    const r2 = try pf2.take(0, 0, 0);
    defer r2.deinit(testing.allocator);
    try expectPatternRows(r2, &ids32);
    pf2.finish();

    const sync_raw = try healthy_table.read(testing.allocator, &ids32);
    defer sync_raw.deinit(testing.allocator);
    try expectPatternRows(sync_raw, &ids32);

    pool.destroy();
    pool_alive = false;
    cache.destroy();
    cache_alive = false;
    heap_table.close();
    testing.allocator.destroy(heap_table);
    heap_table_alive = false;

    FaultHarness.unblockAll();
    try FaultHarness.waitDestroyed(2, 2, 1);
    try testing.expectEqual(@as(u32, 0), FaultHarness.preads_after_release);
}

test "engram: standalone Prefetch timeout detaches thread without blocking finish or leaking on late unblock" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    const heap_table = try testing.allocator.create(Table);
    var heap_table_alive = true;
    heap_table.* = try Table.open(testing.allocator, dir, layer1, rows, 64);
    errdefer if (heap_table_alive) {
        heap_table.close();
        testing.allocator.destroy(heap_table);
    };
    const cache = try RowCache.create(testing.allocator, rows, heap_table.w_row, heap_table.sdim);
    var cache_alive = true;
    errdefer if (cache_alive) cache.destroy();
    heap_table.cache = cache;

    FaultHarness.install();
    defer FaultHarness.uninstall();

    const stuck_row: u32 = 7;
    const expected_off = heap_table.w_off + @as(u64, stuck_row) * heap_table.w_row;
    FaultHarness.block_off = expected_off;
    FaultHarness.block_len = heap_table.w_row;
    FaultHarness.max_blocks = 1;
    FaultHarness.simulate_late_success = true;

    var pf_ids = [_]u32{ stuck_row, 8 };
    const tables = [_]*const Table{heap_table};
    const pf = try Prefetch.start(testing.allocator, &tables, &.{.{ .at = 0, .len = 1, .ids = &pf_ids }}, 2, 1);
    pf.heartbeat_ns = 5 * std.time.ns_per_ms;
    pf.timeout_ns = 20 * std.time.ns_per_ms;
    defer FaultHarness.unblockAll();

    try FaultHarness.waitBlocked(1);
    try expectError(error.EngramReadTimeout, pf.take(0, 0, 0));
    try testing.expect(FaultHarness.slow_events >= 1);
    try testing.expectEqual(expected_off, FaultHarness.last_timeout.offset);

    const t_again = std.Io.Timestamp.now(io, .awake);
    try expectError(error.EngramReadTimeout, pf.take(0, 0, 0));
    try testing.expect(elapsedSince(io, t_again) < 5 * std.time.ns_per_ms);

    const t_fin = std.Io.Timestamp.now(io, .awake);
    pf.finish();
    try testing.expect(elapsedSince(io, t_fin) < 5 * std.time.ns_per_ms);

    cache.destroy();
    cache_alive = false;
    heap_table.close();
    testing.allocator.destroy(heap_table);
    heap_table_alive = false;

    FaultHarness.unblockAll();
    try FaultHarness.waitDestroyed(1, 0, 0);
    try testing.expectEqual(@as(u32, 0), FaultHarness.preads_after_release);
}

test "engram: Prefetch.finish without take bounds wait on stuck pread and quarantines pool" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    var table = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer table.close();

    FaultHarness.install();
    defer FaultHarness.uninstall();

    const stuck_row: u32 = 5;
    FaultHarness.block_off = table.w_off + @as(u64, stuck_row) * table.w_row;
    FaultHarness.block_len = table.w_row;
    FaultHarness.max_blocks = 1;
    FaultHarness.simulate_late_success = true;

    const pool = try ReadPool.create(testing.allocator);
    var pool_alive = true;
    defer {
        FaultHarness.unblockAll();
        if (pool_alive) pool.destroy();
    }
    pool.heartbeat_ns = 5 * std.time.ns_per_ms;
    pool.timeout_ns = 20 * std.time.ns_per_ms;

    var pf1_ids = [_]u32{ stuck_row, 6 };
    const tables = [_]*const Table{&table};
    const pf1 = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 1, .ids = &pf1_ids }}, 2, 1);
    try FaultHarness.waitBlocked(1);

    // Caller abandons an unused prefetch (e.g. mismatched engram_ahead) via finish() without calling take().
    pf1.finish();
    try testing.expectEqual(@as(u32, 1), FaultHarness.quarantine_events);

    var pf2_ids = [_]u32{ 9, 10 };
    const pf2 = try Prefetch.startWithPool(pool, testing.allocator, &tables, &.{.{ .at = 0, .len = 1, .ids = &pf2_ids }}, 2, 1);
    const r2 = try pf2.take(0, 0, 0);
    defer r2.deinit(testing.allocator);
    try expectPatternRows(r2, &pf2_ids);
    pf2.finish();

    pool.destroy();
    pool_alive = false;

    FaultHarness.unblockAll();
    try FaultHarness.waitDestroyed(2, 2, 1);
    try testing.expectEqual(@as(u32, 0), FaultHarness.preads_after_release);
}

test "engram: RAM-resident e8m0 scales match disk bit-for-bit, issue zero scale preads, and survive quarantine UAF-free" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 256;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    var disk_t = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer disk_t.close();
    var ram_t = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer ram_t.close();
    try ram_t.loadResidentScales(testing.allocator);
    try testing.expect(ram_t.hasResidentScales());
    try testing.expectEqual(@as(u64, rows * 2 + @sizeOf(ScaleBuf)), ram_t.residentScaleBytes());

    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();
    ram_t.pool = pool;
    const cache = try RowCache.create(testing.allocator, 64, ram_t.w_row, ram_t.sdim);
    defer cache.destroy();

    // Count scale-region preads via test_hooks.pread_fn: must be 0 when scales are RAM-resident.
    const ScaleWatch = struct {
        var s_off: u64 = 0;
        var w_preads: std.atomic.Value(u64) = .init(0);
        var s_preads: std.atomic.Value(u64) = .init(0);

        fn hook(fd: c_int, dst: []u8, off: u64) bool {
            if (off >= s_off) {
                _ = s_preads.fetchAdd(1, .monotonic);
            } else {
                _ = w_preads.fetchAdd(1, .monotonic);
            }
            expert_io.readExact(fd, dst, off) catch return false;
            return true;
        }
    };
    ScaleWatch.s_off = ram_t.s_off;
    ScaleWatch.w_preads.store(0, .monotonic);
    ScaleWatch.s_preads.store(0, .monotonic);

    var prng = std.Random.DefaultPrng.init(42);
    const rnd = prng.random();
    var ids: [180]u32 = undefined;
    for (&ids) |*id| id.* = rnd.uintLessThan(u32, rows);
    ids[0] = rows - 1;
    ids[1] = 0;
    ids[2] = rows - 1;

    // 1. Uncached + cached bit-exact parity vs disk table, with zero scale preads.
    for ([_]?*RowCache{ null, cache }) |c_opt| {
        ram_t.cache = c_opt;
        const want = try disk_t.read(testing.allocator, &ids);
        defer want.deinit(testing.allocator);

        engram_store.test_hooks = .{ .pread_fn = ScaleWatch.hook };
        defer engram_store.test_hooks = .{};
        ScaleWatch.w_preads.store(0, .monotonic);
        ScaleWatch.s_preads.store(0, .monotonic);
        const got = try ram_t.read(testing.allocator, &ids);
        defer got.deinit(testing.allocator);

        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
        try testing.expect(ScaleWatch.w_preads.load(.monotonic) > 0);
        try testing.expectEqual(@as(u64, 0), ScaleWatch.s_preads.load(.monotonic));
    }

    // 2. Quarantine + Table.close() before late unblock: ScaleBuf ref-count prevents UAF and leaks.
    const heap_table = try testing.allocator.create(Table);
    var heap_alive = true;
    heap_table.* = try Table.open(testing.allocator, dir, layer1, rows, 64);
    errdefer if (heap_alive) {
        heap_table.close();
        testing.allocator.destroy(heap_table);
    };
    try heap_table.loadResidentScales(testing.allocator);

    FaultHarness.install();
    defer FaultHarness.uninstall();
    const stuck_row: u32 = 9;
    FaultHarness.block_off = heap_table.w_off + @as(u64, stuck_row) * heap_table.w_row;
    FaultHarness.block_len = heap_table.w_row;
    FaultHarness.max_blocks = 1;
    FaultHarness.simulate_late_success = true;

    const qpool = try ReadPool.create(testing.allocator);
    var qpool_alive = true;
    defer {
        FaultHarness.unblockAll();
        if (qpool_alive) qpool.destroy();
    }
    qpool.heartbeat_ns = 5 * std.time.ns_per_ms;
    qpool.timeout_ns = 20 * std.time.ns_per_ms;

    var pf_ids = [_]u32{ stuck_row, 10 };
    const tables = [_]*const Table{heap_table};
    const pf = try Prefetch.startWithPool(qpool, testing.allocator, &tables, &.{.{ .at = 0, .len = 1, .ids = &pf_ids }}, 2, 1);
    try FaultHarness.waitBlocked(1);
    try expectError(error.EngramReadTimeout, pf.take(0, 0, 0));
    pf.finish();
    qpool.destroy();
    qpool_alive = false;
    heap_table.close();
    testing.allocator.destroy(heap_table);
    heap_alive = false;
    FaultHarness.unblockAll();
    try FaultHarness.waitDestroyed(1, 1, 1);
}

test "engram: missed row IDs are read in strictly ascending file-offset order and scattered bit-identically" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 512;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    try table.loadResidentScales(testing.allocator);

    const saved_par = engram_store.par_threads_override;
    defer engram_store.par_threads_override = saved_par;
    // Pin to 1 thread so every single weight pread in the batch is serialized and strictly ascending.
    engram_store.par_threads_override = 1;

    const OrderWatch = struct {
        var prev_off: u64 = 0;
        var count: usize = 0;
        var monotonic: bool = true;

        fn hook(fd: c_int, dst: []u8, off: u64) bool {
            if (count > 0 and off <= prev_off) monotonic = false;
            prev_off = off;
            count += 1;
            expert_io.readExact(fd, dst, off) catch return false;
            return true;
        }
    };

    // Unsorted with repeats and boundary rows; must read ascending and scatter back to exact input positions.
    const ids = [_]u32{ 511, 3, 250, 12, 511, 0, 400, 12, 77, 1, 300, 250, 499, 2 };
    OrderWatch.prev_off = 0;
    OrderWatch.count = 0;
    OrderWatch.monotonic = true;
    engram_store.test_hooks = .{ .pread_fn = OrderWatch.hook };
    defer engram_store.test_hooks = .{};

    const raw = try table.read(testing.allocator, &ids);
    defer raw.deinit(testing.allocator);
    try testing.expect(OrderWatch.monotonic);
    try testing.expectEqual(@as(usize, 11), OrderWatch.count); // 11 distinct IDs in `ids`
    try expectPatternRows(raw, &ids);

    // Also verify multi-part scatter bit-exactness with 8 threads over unsorted IDs + RowCache.
    engram_store.par_threads_override = 8;
    engram_store.test_hooks = .{};
    const cache = try RowCache.create(testing.allocator, 64, table.w_row, table.sdim);
    defer cache.destroy();
    table.cache = cache;
    var big: [300]u32 = undefined;
    for (&big, 0..) |*id, i| id.* = @intCast((rows - 1 - (i * 37) % rows));
    const raw_big = try table.read(testing.allocator, &big);
    defer raw_big.deinit(testing.allocator);
    try expectPatternRows(raw_big, &big);
}

test "engram: ReadPool exact-count wakeup avoids 63-thread broadcast herd across parts=1,2,4,32,64" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 256;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    var table = try Table.open(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], layer1, rows, 64);
    defer table.close();
    try table.loadResidentScales(testing.allocator);

    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();
    const core = pool.core.?;

    var ids: [rows]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((rows - 1) - i);
    var w: [rows * 64]u8 align(4) = undefined;
    var sc: [rows * 2]u8 align(4) = undefined;

    // Warm the pool up to all 63 worker threads (parts = 64).
    {
        var warm_job = Table.Job.fromTable(&table, &ids, null, &w, &sc);
        defer warm_job.deinit();
        try testing.expect(Table.Job.runRangeOnPool(pool, &warm_job, 0, rows, PAR_THREADS_MAX));
        try testing.expectEqual(@as(usize, PAR_THREADS_MAX - 1), core.n_workers);
        try expectPatternRows(.{ .w = &w, .s = &sc }, &ids);
    }

    // Repeated runs across parts = 1, 2, 4, 32, 64: each run must wake AT MOST (parts - 1) workers,
    // never all 63, and complete bit-identically with zero hangs or deadlocks.
    for ([_]usize{ 1, 2, 4, 32, 64 }) |parts| {
        for (0..8) |_| {
            @memset(&w, 0);
            @memset(&sc, 0);
            const before = core.workers_entered_for_test.load(.monotonic);
            var job = Table.Job.fromTable(&table, &ids, null, &w, &sc);
            defer job.deinit();
            try testing.expect(Table.Job.runRangeOnPool(pool, &job, 0, rows, parts));
            const entered = core.workers_entered_for_test.load(.monotonic) - before;
            try testing.expect(entered <= parts - 1);
            try expectPatternRows(.{ .w = &w, .s = &sc }, &ids);
        }
    }
}

test "engram: Auto defaults tier at 256 GiB while explicit row caps and resident scales override cleanly" {
    const GiB: u64 = 1 << 30;
    const dsv41_geo: Geometry = .{
        .n = 2,
        .layers = .{ 1, 14, 0, 0 },
        .hash_ids = .{ 1, 14, 0, 0 },
        .rows = .{ 384_006_168, 384_016_682, 0, 0 },
        .max_ngram = 4,
        .vocab_size = 16_000_000,
        .heads = 8,
        .head_dim = 256,
        .pad_id = 2,
        .compressed_vocab = 99_092,
    };
    const saved_total = status.shared().total_mem_override;
    defer status.shared().total_mem_override = saved_total;

    const base_rc_bytes = 2 * RowCache.bytesFor(cache_rows, 256, 8);
    const full_scale_bytes: u64 = 1_539_795_806 + 2 * @sizeOf(ScaleBuf);
    const expanded_rc_bytes = 2 * RowCache.bytesFor(expanded_cache_rows, 256, 0) + full_scale_bytes;
    try testing.expectEqual(full_scale_bytes, scaleBytes(dsv41_geo));

    // Below 256 GiB: Auto scales stay off unless explicitly enabled.
    status.shared().total_mem_override = 128 * GiB;
    for ([_]u64{ 0, cache_rows, expanded_cache_rows, large_cache_rows, max_cache_rows }) |cap| {
        const disk = hostPlanWith(dsv41_geo, 56 * GiB, .{ .cache_rows = cap });
        try testing.expect(!disk.resident_scales);
        try testing.expectEqual(2 * RowCache.bytesFor(cap, 256, 8), disk.totalBytes());
        const ram = hostPlanForLoadWith(dsv41_geo, 0, 1, .{ .cache_rows = cap, .resident_scales = true });
        try testing.expect(ram.resident_scales);
        try testing.expectEqual(2 * RowCache.bytesFor(cap, 256, 0) + full_scale_bytes, ram.totalBytes());
    }
    const only_scales = hostPlanWith(dsv41_geo, 56 * GiB, .{ .resident_scales = true });
    try testing.expectEqual(cache_rows, only_scales.cache_rows_per_table);
    try testing.expectEqual(full_scale_bytes, only_scales.scale_bytes);

    // At >= 256 GiB: Auto defaults to 4M + resident scales, while explicit overrides disable scales or change rows.
    status.shared().total_mem_override = 256 * GiB;
    for ([_]u64{ 0, cache_rows, expanded_cache_rows, large_cache_rows, max_cache_rows }) |cap| {
        const auto_ram = hostPlanWith(dsv41_geo, 56 * GiB, .{ .cache_rows = cap });
        try testing.expect(auto_ram.resident_scales);
        try testing.expectEqual(2 * RowCache.bytesFor(cap, 256, 0) + full_scale_bytes, auto_ram.totalBytes());
        const disk_off = hostPlanForLoadWith(dsv41_geo, 56 * GiB, 64 * GiB, .{ .cache_rows = cap, .resident_scales = false });
        try testing.expect(!disk_off.resident_scales);
        try testing.expectEqual(2 * RowCache.bytesFor(cap, 256, 8), disk_off.totalBytes());
    }

    try testing.expectEqual(@as(?bool, true), parseEnvBool("1"));
    try testing.expectEqual(@as(?bool, false), parseEnvBool("0"));
    try testing.expectEqual(@as(?u64, 8 << 20), parseEnvRows("8M"));
    try testing.expectEqual(@as(?u64, 1 << 20), parseEnvRows("1048576"));

    // Budget capping helper honors --memory-budget-gb cleanly.
    try testing.expectEqual(@as(u64, 0), headroomBytesForBudget(256 * GiB, 192 * GiB));
    try testing.expectEqual(@as(u64, 24 * GiB), headroomBytesForBudget(256 * GiB, 224 * GiB));
    try testing.expectEqual(@as(u64, 56 * GiB), headroomBytesForBudget(256 * GiB, 0));

    // Tiny table (rows <= cache_rows): never allocates redundant resident scales automatically even on >= 256 GiB.
    const tiny_geo: Geometry = .{
        .n = 2,
        .layers = .{ 1, 2, 0, 0 },
        .hash_ids = .{ 1, 2, 0, 0 },
        .rows = .{ 4096, 4096, 0, 0 },
        .max_ngram = 3,
        .vocab_size = 512,
        .heads = 4,
        .head_dim = 64,
        .pad_id = 0,
        .compressed_vocab = 256,
    };
    const p_tiny = hostPlanWith(tiny_geo, 200 * GiB, .{});
    try testing.expect(!p_tiny.resident_scales);
    try testing.expectEqual(2 * RowCache.bytesFor(4096, 64, 2), p_tiny.totalBytes());

    for ([_]u64{ 64 * GiB, 96 * GiB, 128 * GiB, 192 * GiB, 256 * GiB - 1 }) |ram| {
        status.shared().total_mem_override = ram;
        try testing.expectEqual(base_rc_bytes, cacheBytes(dsv41_geo));
    }
    for ([_]u64{ 256 * GiB, 384 * GiB, 512 * GiB }) |ram| {
        status.shared().total_mem_override = ram;
        try testing.expectEqual(expanded_rc_bytes, cacheBytes(dsv41_geo));
    }
}

test "engram: scan-resistant RowCache doorkeeper blocks 1-hit bursts and ages cleanly at 50% fill" {
    // 1. Hot working set (64 rows filling 8 sets x 8 ways) populates cold EMPTY slots immediately on 1st sighting.
    var cache = try RowCache.init(testing.allocator, 64, 4, 0);
    defer cache.deinit();
    try testing.expectEqual(@as(usize, 0), cache.s.len);
    try testing.expectEqual(@as(u64, RowCache.DOORKEEPER_MIN_BITS), RowCache.doorkeeperBitsFor(64));
    try testing.expectEqual(@as(u64, 4 << 20), RowCache.doorkeeperBitsFor(1 << 20));
    try testing.expectEqual(@as(u64, 16 << 20), RowCache.doorkeeperBitsFor(4 << 20));
    try testing.expectEqual(@as(u64, 32 << 20), RowCache.doorkeeperBitsFor(8 << 20));
    try testing.expectEqual(@as(u64, 64 << 20), RowCache.doorkeeperBitsFor(16 << 20));

    var hot_ids: [64]u32 = undefined;
    var hot_w: [64 * 4]u8 = undefined;
    var missed: [64]u32 = undefined;
    // Select 8 ids per set under Fibonacci setIndex so all 64 slots fill cleanly on 1st sighting.
    var per_set: [8]usize = @splat(0);
    var filled_hot: usize = 0;
    var cand_id: u32 = 0;
    while (filled_hot < hot_ids.len) : (cand_id += 1) {
        const si = cache.setIndex(cand_id);
        if (per_set[si] < RowCache.WAYS) {
            per_set[si] += 1;
            hot_ids[filled_hot] = cand_id;
            @memset(hot_w[filled_hot * 4 ..][0..4], @intCast(filled_hot));
            filled_hot += 1;
        }
    }
    try testing.expectEqual(@as(usize, 64), cache.lookup(&hot_ids, &hot_w, &.{}, &missed));
    cache.insert(&hot_ids, &missed, &hot_w, &.{});
    try testing.expect(cache.hasAll(&hot_ids));
    try testing.expectEqual(@as(u64, 0), cache.admit_rejects);

    // 2. One-hit scan burst of 128 cold rows (2x cache capacity — pure LRU would evict 100% of hot rows!):
    //    the 2-hit doorkeeper blocks >90% of 1-hit evictions, preserving the hot working set.
    var cold_w: [4]u8 = .{ 0xee, 0xee, 0xee, 0xee };
    var cold_missed: [1]u32 = undefined;
    for (10_000..10_128) |raw_id| {
        const id = [_]u32{@intCast(raw_id)};
        const k = cache.lookup(&id, &cold_w, &.{}, &cold_missed);
        cache.insert(&id, cold_missed[0..k], &cold_w, &.{});
    }
    var survived: usize = 0;
    for (hot_ids) |id| {
        if (cache.hasAll(&.{id})) survived += 1;
    }
    try testing.expect(survived >= 56);
    try testing.expect(cache.admit_rejects >= 115);

    // 3. Aging / 50%-fill reset: streaming enough distinct 1-hit misses triggers resets and prevents saturation.
    const resets_before = cache.filter_resets;
    for (20_000..22_000) |raw_id| {
        const id = [_]u32{@intCast(raw_id)};
        const k = cache.lookup(&id, &cold_w, &.{}, &cold_missed);
        cache.insert(&id, cold_missed[0..k], &cold_w, &.{});
    }
    try testing.expect(cache.filter_resets > resets_before);
    const total_bits: u64 = @as(u64, cache.filter.len) * 64;
    try testing.expect(cache.filter_bits_set * 2 < total_bits);

    // 4. Genuine 2-hit recurring row AFTER resets is admitted on its 2nd sighting.
    const repeat_id = [_]u32{999_999};
    var probe_w: [4]u8 = .{ 0x11, 0x22, 0x33, 0x44 };
    const k1 = cache.lookup(&repeat_id, &probe_w, &.{}, &cold_missed);
    cache.insert(&repeat_id, cold_missed[0..k1], &probe_w, &.{});
    // 2nd sighting admits it into the cache.
    const k2 = cache.lookup(&repeat_id, &probe_w, &.{}, &cold_missed);
    if (k2 > 0) cache.insert(&repeat_id, cold_missed[0..k2], &probe_w, &.{});
    try testing.expect(cache.hasAll(&repeat_id));
}

test "engram: RowCache with omitted scales (sl=0) serves bit-exact rows alongside RAM-resident ScaleBuf" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 128;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    var table = try Table.open(testing.allocator, dir, layer1, rows, 64);
    defer table.close();
    try table.loadResidentScales(testing.allocator);

    // Zero RowCache.s allocation when scales are RAM-resident.
    const cache = try RowCache.create(testing.allocator, rows, table.w_row, 0);
    defer cache.destroy();
    try testing.expectEqual(@as(usize, 0), cache.s.len);
    try testing.expectEqual(@as(u32, 0), cache.sl);
    try testing.expectEqual(
        RowCache.bytesFor(rows, table.w_row, 0),
        @sizeOf(RowCache) + cache.keys.len * 4 + cache.ages.len * 4 + cache.w.len + cache.s.len + cache.filter.len * 8,
    );
    table.cache = cache;

    var reads = std.atomic.Value(u64).init(0);
    table.rows_read = &reads;
    const query = [_]u32{ 127, 0, 42, 127, 19, 0 };

    // Cold read fetches 4 unique rows from shard, populates cache.w (never cache.s), and returns exact scales from ScaleBuf.
    const first = try table.read(testing.allocator, &query);
    defer first.deinit(testing.allocator);
    try expectPatternRows(first, &query);
    try testing.expectEqual(@as(u64, 4), reads.load(.monotonic));

    // Warm tryReadCached hits 100% with 0 shard reads and bit-exact scales from ScaleBuf.
    const fast = (try table.tryReadCached(testing.allocator, &query)) orelse return error.TestExpectedCacheHit;
    defer fast.deinit(testing.allocator);
    try expectPatternRows(fast, &query);
    try testing.expectEqual(@as(u64, 4), reads.load(.monotonic));

    // Mixed hit + miss read with repeats returns exact weights and scales for both hits and misses.
    const mixed = [_]u32{ 42, 77, 127, 77, 88 };
    const second = try table.read(testing.allocator, &mixed);
    defer second.deinit(testing.allocator);
    try expectPatternRows(second, &mixed);
    try testing.expectEqual(@as(u64, 6), reads.load(.monotonic));
}

test "engram: Table.open and loadResidentScales keep F_NOCACHE=1 intact cleanly" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 64;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    const NoCacheLog = struct {
        var events: [16]bool = undefined;
        var count: usize = 0;

        fn reset() void {
            count = 0;
        }

        fn hook(_: c_int, enable: bool) void {
            if (count < events.len) {
                events[count] = enable;
                count += 1;
            }
        }
    };

    const saved_hooks = engram_store.test_hooks;
    defer engram_store.test_hooks = saved_hooks;
    engram_store.test_hooks = .{ .on_fcntl_nocache = NoCacheLog.hook };

    // Table.open sets F_NOCACHE=1 unconditionally, and loadResidentScales keeps F_NOCACHE=1 intact (never clears it).
    NoCacheLog.reset();
    {
        var t = try Table.open(testing.allocator, dir, layer1, rows, 64);
        defer t.close();
        try t.loadResidentScales(testing.allocator);
        try testing.expectEqual(@as(usize, 3), NoCacheLog.count);
        try testing.expectEqualSlices(bool, &.{ true, true, true }, NoCacheLog.events[0..3]);
        const raw = try t.read(testing.allocator, &.{ 0, 5, 17 });
        defer raw.deinit(testing.allocator);
        try expectPatternRows(raw, &.{ 0, 5, 17 });
    }
}

test "engram: PoolCore.runTasks(caller_participates=false) finishes unclaimed parts inline on mid-wait part_stop, insertRawLocked guards sl>0, and readPartsFor saturates" {
    // 1. readPartsFor saturates cleanly near maxInt(usize).
    try testing.expectEqual(engram_store.maxParThreads(), readPartsFor(std.math.maxInt(usize), true));
    try testing.expectEqual(engram_store.maxParThreads(), readPartsFor(std.math.maxInt(usize), false));

    // 2. insertRawLocked is a safe no-op when sl > 0 (never slices &.{} out of bounds).
    var sc = try RowCache.init(testing.allocator, 16, 16, 4);
    defer sc.deinit();
    var payload: [16]u8 = @splat(0x5a);
    sc.lock();
    sc.insertRawLocked(0, &payload);
    sc.unlock();
    try testing.expect(!sc.hasAll(&.{0}));

    // 3. Mid-wait part_stop during caller_participates=false never returns partial success: every part runs once.
    const pool = try ReadPool.create(testing.allocator);
    defer pool.destroy();
    const core = pool.core orelse return error.TestExpectedCore;
    const parts: usize = 16;
    const StopCtx = struct {
        core: *engram_store.PoolCore,
        counts: [parts]std.atomic.Value(u32) = @splat(.init(0)),
        triggered: std.atomic.Value(bool) = .init(false),
        fn run(raw_ctx: *anyopaque, part_idx: usize, _: usize, _: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(raw_ctx));
            _ = self.counts[part_idx].fetchAdd(1, .monotonic);
            if (!self.triggered.swap(true, .acq_rel)) {
                const io = std.Io.Threaded.global_single_threaded.io();
                self.core.part_mu.lockUncancelable(io);
                self.core.part_stop = true;
                self.core.part_cv.broadcast(io);
                self.core.part_done_cv.broadcast(io);
                self.core.part_mu.unlock(io);
            }
            return true;
        }
    };
    var ctx: StopCtx = .{ .core = core };
    try testing.expect(core.runTasks(&ctx, StopCtx.run, null, parts, false, null));
    for (&ctx.counts) |*c| try testing.expectEqual(@as(u32, 1), c.load(.acquire));
}

test "engram: sharded exchange preserves EngramReadTimeout and OutOfMemory across failed vote" {
    const VoteMock = struct {
        votes_seen: usize = 0,
        last_vote: u8 = 0,
        inject_err: ?anyerror = null,

        fn gather(ctx: ?*anyopaque, gpa: std.mem.Allocator, local: []const u8, _: usize, offsets: *[8]usize, lens: *[8]usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.votes_seen += 1;
            self.last_vote = if (local.len > 0) local[0] else 0;
            if (self.inject_err) |e| return e;
            const out = try gpa.alloc(u8, 2);
            out[0] = local[0];
            out[1] = @backingInt(ShardStatus.cold);
            offsets[0] = 0;
            offsets[1] = 1;
            lens[0] = 1;
            lens[1] = 1;
            return out;
        }
    };

    var cache = try RowCache.init(testing.allocator, 16, 64, 2);
    defer cache.deinit();
    const seed_ids = [_]u32{ 0, 1, 2, 3 };
    const seed_pos = [_]u32{ 0, 1, 2, 3 };
    var seed_w: [4 * 64]u8 = @splat(0x33);
    var seed_s: [4 * 2]u8 = @splat(0x7f);
    cache.insert(&seed_ids, &seed_pos, &seed_w, &seed_s);
    const table: Table = .{ .fd = -1, .rows = 4, .head_dim = 64, .w_off = 0, .s_off = 0, .w_row = 64, .sdim = 2, .cache = &cache };

    // 1. Abandoned/timed-out prefetch must surface error.EngramReadTimeout (not EngramRead) after voting .failed.
    {
        var mock: VoteMock = .{};
        const ex: ShardExchange = .{ .rank = 0, .size = 2, .ctx = &mock, .all_gather = VoteMock.gather };
        const pf = try Prefetch.startSharded(null, testing.allocator, &.{&table}, &.{.{ .at = 0, .len = 2, .ids = seed_ids[0..2] }}, 1, 2, ex);
        defer pf.finish();
        defer pf.abandoned.store(false, .release);
        pf.abandoned.store(true, .release);
        try expectError(error.EngramReadTimeout, pf.exchangeSharded(0, 0, 0));
        try testing.expectEqual(@as(usize, 1), mock.votes_seen);
        try testing.expectEqual(@backingInt(ShardStatus.failed), mock.last_vote);
    }

    const NthFailAlloc = struct {
        parent: std.mem.Allocator,
        fail_at: usize,
        seen: usize = 0,
        fn allocator(self: *@This()) std.mem.Allocator {
            return .{
                .ptr = self,
                .vtable = &.{
                    .alloc = allocFn,
                    .resize = std.mem.Allocator.noResize,
                    .remap = std.mem.Allocator.noRemap,
                    .free = freeFn,
                },
            };
        }
        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const idx = self.seen;
            self.seen += 1;
            if (idx == self.fail_at) return null;
            return self.parent.rawAlloc(len, alignment, ret_addr);
        }
        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.parent.rawFree(memory, alignment, ret_addr);
        }
    };

    // 2. OOM inside Shard.exchange (`allocRaw`) must preserve error.OutOfMemory after voting .failed.
    {
        var mock: VoteMock = .{};
        const ex: ShardExchange = .{ .rank = 0, .size = 2, .ctx = &mock, .all_gather = VoteMock.gather };
        const shard = try Shard.init(&table, testing.allocator, seed_ids[0..2], ex, .{});
        defer shard.deinit(testing.allocator);
        // Fail only the 1st allocation (`allocRaw`'s `w` buffer) so the subsequent `.failed` vote can run.
        var ffa: NthFailAlloc = .{ .parent = testing.allocator, .fail_at = 0 };
        try expectError(error.OutOfMemory, shard.exchange(&table, ffa.allocator(), ex));
        try testing.expectEqual(@as(usize, 1), mock.votes_seen);
        try testing.expectEqual(@backingInt(ShardStatus.failed), mock.last_vote);
    }

    // 3. OOM inside Shard.fill's `.prepare` fallback (`Stripe.init`) must preserve error.OutOfMemory after voting .failed.
    {
        var mock: VoteMock = .{};
        const ex: ShardExchange = .{ .rank = 0, .size = 2, .ctx = &mock, .all_gather = VoteMock.gather };
        const shard = try Shard.init(&table, testing.allocator, seed_ids[0..2], ex, .{});
        defer shard.deinit(testing.allocator);
        try testing.expect(shard.stripe == null);
        // Allocs: 0=raw.w, 1=raw.s, 2=first vote buffer, 3=Stripe.init order buffer (fail here), 4=abortVote buffer.
        var ffa: NthFailAlloc = .{ .parent = testing.allocator, .fail_at = 3 };
        try expectError(error.OutOfMemory, shard.exchange(&table, ffa.allocator(), ex));
        try testing.expectEqual(@as(usize, 2), mock.votes_seen);
        try testing.expectEqual(@backingInt(ShardStatus.failed), mock.last_vote);
    }

    // 4. A transport failure during the `.failed` vote still propagates (e.g. error.TpLost).
    {
        var mock: VoteMock = .{ .inject_err = error.TpLost };
        const ex: ShardExchange = .{ .rank = 0, .size = 2, .ctx = &mock, .all_gather = VoteMock.gather };
        const pf = try Prefetch.startSharded(null, testing.allocator, &.{&table}, &.{.{ .at = 0, .len = 2, .ids = seed_ids[0..2] }}, 1, 2, ex);
        defer pf.finish();
        defer pf.abandoned.store(false, .release);
        pf.abandoned.store(true, .release);
        try expectError(error.TpLost, pf.exchangeSharded(0, 0, 0));
    }
}

test "engram Prefetch.isReady reports false only for pending items of an active prefetch" {
    var items = [_]Prefetch.Item{
        .{ .state = .init(Prefetch.pending) },
        .{ .state = .init(Prefetch.done) },
    };
    var dummy_tbl: Table = undefined;
    const tbls = [_]*const Table{ &dummy_tbl, &dummy_tbl };
    var grids = [_]Prefetch.Grid{.{ .at = 7, .len = 1, .ids = &.{}, .items = &items }};
    var pf: Prefetch = .{
        .gpa = testing.allocator,
        .tables = &tbls,
        .grids = &grids,
        .span = 1,
        .nc = 1,
    };
    // Pending item returns false (take would block); done item and missing grid return true (take will not block).
    try testing.expect(!pf.isReady(7, 0, 0));
    try testing.expect(pf.isReady(7, 1, 0));
    try testing.expect(pf.isReady(99, 0, 0));
    // Once ended or abandoned, take never blocks so isReady returns true.
    pf.ended.store(true, .release);
    try testing.expect(pf.isReady(7, 0, 0));
    pf.ended.store(false, .release);
    pf.abandoned.store(true, .release);
    try testing.expect(pf.isReady(7, 0, 0));
}

test "engram Stripe radix SIMD helpers match scalar across lengths, lanes, and u32 boundaries" {
    const lengths = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, WIDE_READ_ROWS + 7 };
    var prng = std.Random.DefaultPrng.init(0xE46A_5017);
    const rnd = prng.random();
    for (lengths) |n| {
        const ids = try testing.allocator.alloc(u32, n);
        defer testing.allocator.free(ids);
        for (ids, 0..) |*id, i| {
            id.* = switch (i % 9) {
                0 => 0,
                1 => std.math.maxInt(u32),
                2 => std.math.maxInt(u32) - 1,
                3 => 0x8000_0000,
                else => rnd.int(u32),
            };
        }
        // fillIotaU32 parity
        const iota = try testing.allocator.alloc(u32, n);
        defer testing.allocator.free(iota);
        Stripe.fillIotaU32(iota);
        for (iota, 0..) |v, i| try testing.expectEqual(@as(u32, @intCast(i)), v);

        // packRadixKeys + unpackRadixOrder parity
        const want_keys = try testing.allocator.alloc(u64, n);
        defer testing.allocator.free(want_keys);
        const got_keys = try testing.allocator.alloc(u64, n);
        defer testing.allocator.free(got_keys);
        var want_max: u32 = 0;
        for (want_keys, ids, 0..) |*k, id, i| {
            k.* = @as(u64, id) << 32 | i;
            want_max = @max(want_max, id);
        }
        const got_max = Stripe.packRadixKeys(ids, got_keys);
        try testing.expectEqual(want_max, got_max);
        try testing.expectEqualSlices(u64, want_keys, got_keys);

        const want_order = try testing.allocator.alloc(u32, n);
        defer testing.allocator.free(want_order);
        const got_order = try testing.allocator.alloc(u32, n);
        defer testing.allocator.free(got_order);
        for (want_order, got_keys) |*o, k| o.* = @truncate(k);
        Stripe.unpackRadixOrder(got_keys, got_order);
        try testing.expectEqualSlices(u32, want_order, got_order);

        // Full Stripe.sortById stability & parity against std.mem.sort(less)
        if (n <= 17 or n == WIDE_READ_ROWS + 7) {
            for (want_order, 0..) |*o, i| o.* = @intCast(i);
            std.mem.sort(u32, want_order, ids, Stripe.less);
            Stripe.sortById(testing.allocator, ids, got_order);
            try testing.expectEqualSlices(u32, want_order, got_order);
        }
    }

    // Max id at each lane position 0..3.
    for (0..4) |lane| {
        var ids = [_]u32{ 5, 5, 5, 5, 5, 5, 5, 5 };
        ids[lane] = std.math.maxInt(u32);
        var keys: [8]u64 = undefined;
        try testing.expectEqual(std.math.maxInt(u32), Stripe.packRadixKeys(&ids, &keys));
    }
}

test "engram: E5 radix dedup/scatter helpers and Table.read/tryReadCached differential parity across empty, boundary, wide, partial-hit, and OOM cases" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    // 1. Direct differential parity of (radixSortPackedKeys + dedupPackedKeys + scatterRepeatPairs)
    //    vs original (firstOccurrences + sortPositionsByRowId + copyRepeatsScalars) across boundary sizes & bit widths.
    var prng = std.Random.DefaultPrng.init(0xE5_4AD1);
    const rnd = prng.random();
    for ([_]usize{ 0, 1, 2, 31, 32, 33, Table.RADIX_SORT_MIN - 1, Table.RADIX_SORT_MIN, Table.RADIX_SORT_MIN + 1, 2048 }) |k| {
        const ids = try a.alloc(u32, k);
        defer a.free(ids);
        const ref_first = try a.alloc(u32, k);
        defer a.free(ref_first);
        const ref_uniq = try a.alloc(u32, k);
        defer a.free(ref_uniq);
        const got_uniq = try a.alloc(u32, k);
        defer a.free(got_uniq);
        const keys = try a.alloc(u64, k);
        defer a.free(keys);
        const scratch = try a.alloc(u64, k);
        defer a.free(scratch);

        for ([_]u8{ 0, 1, 2, 3 }) |mode| {
            for (ids, 0..) |*id, i| {
                id.* = switch (mode) {
                    0 => rnd.uintLessThan(u32, 64), // heavy repeats
                    1 => 777, // all equal (diff_id == 0 -> 0 radix passes)
                    2 => (@as(u32, rnd.uintLessThan(u32, 32)) << 22), // constant low 22 bits (skip passes 0 & 1)
                    else => switch (i % 7) {
                        0 => 0,
                        1 => 2047,
                        2 => 2048,
                        3 => 1 << 22,
                        4 => std.math.maxInt(u32) - 1,
                        5 => std.math.maxInt(u32),
                        else => rnd.int(u32),
                    },
                };
            }

            // Original reference: firstOccurrences -> filter first[i] == i -> sortPositionsByRowId.
            _ = try firstOccurrences(a, ids, ref_first);
            var ref_u: usize = 0;
            for (ref_first, 0..) |f, i| if (f == i) {
                ref_uniq[ref_u] = @intCast(i);
                ref_u += 1;
            };
            sortPositionsByRowId(ids, ref_uniq[0..ref_u]);

            // New path: pack -> radixSortPackedKeys (or small sort) -> dedupPackedKeys.
            var diff_id: u32 = 0;
            const first_id: u32 = if (k > 0) ids[0] else 0;
            for (ids, keys, 0..) |id, *key, i| {
                key.* = (@as(u64, id) << 32) | @as(u64, i);
                diff_id |= id ^ first_id;
            }
            const sorted = if (k < Table.RADIX_SORT_MIN) blk: {
                if (k <= 32) std.sort.insertion(u64, keys, {}, std.sort.asc(u64)) else std.mem.sortUnstable(u64, keys, {}, std.sort.asc(u64));
                break :blk keys;
            } else Table.radixSortPackedKeys(keys, scratch, diff_id);
            const d = Table.dedupPackedKeys(sorted, got_uniq);

            try testing.expectEqual(ref_u, d.unique);
            try testing.expectEqual(k - ref_u, d.repeats);
            try testing.expectEqualSlices(u32, ref_uniq[0..ref_u], got_uniq[0..d.unique]);

            // Verify scatterRepeatPairs copies exact bytes to repeats and NEVER touches untouched sentinel slots.
            if (k > 0) {
                const wl: u32 = 67; // exercises fastCopy 64B SIMD + 3B tail
                const sl: u32 = 3;
                const w_buf = try a.alloc(u8, k * wl);
                defer a.free(w_buf);
                const s_buf = try a.alloc(u8, k * sl);
                defer a.free(s_buf);
                @memset(w_buf, 0xAA);
                @memset(s_buf, 0x55);
                for (got_uniq[0..d.unique]) |pos| {
                    const id = ids[pos];
                    for (0..wl) |b| w_buf[@as(usize, pos) * wl + b] = @truncate(id *% 31 +% b);
                    for (0..sl) |b| s_buf[@as(usize, pos) * sl + b] = @truncate(id *% 13 +% b +% 1);
                }
                Table.scatterRepeatPairs(wl, sl, sorted[0..d.repeats], w_buf, s_buf);
                for (ids, 0..) |id, pos| {
                    for (0..wl) |b| try testing.expectEqual(@as(u8, @truncate(id *% 31 +% b)), w_buf[pos * wl + b]);
                    for (0..sl) |b| try testing.expectEqual(@as(u8, @truncate(id *% 13 +% b +% 1)), s_buf[pos * sl + b]);
                }
            }
        }
    }

    // 2. End-to-end Table.read and Table.tryReadCached across empty, boundary, wide uncached, partial-hit cached,
    //    resident-scales (cache.sl == 0), and radix-scratch OOM fallback.
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 512;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    var table = try Table.open(a, dir, layer1, rows, 64);
    defer table.close();
    var reads = std.atomic.Value(u64).init(0);
    table.rows_read = &reads;

    // Empty batch: 0 reads, empty slices.
    {
        const empty_raw = try table.read(a, &.{});
        defer empty_raw.deinit(a);
        try testing.expectEqual(@as(usize, 0), empty_raw.w.len);
        try testing.expectEqual(@as(usize, 0), empty_raw.s.len);
        try testing.expectEqual(@as(u64, 0), reads.load(.monotonic));
    }

    // Uncached reads across boundary lengths (1, 2, 32, 33, 511, 512, 513, 1024).
    var ids: [1024]u32 = undefined;
    for (&ids) |*id| id.* = rnd.uintLessThan(u32, 256);
    for ([_]usize{ 1, 2, 32, 33, Table.RADIX_SORT_MIN - 1, Table.RADIX_SORT_MIN, Table.RADIX_SORT_MIN + 1, 1024 }) |len| {
        const sub = ids[0..len];
        var seen: [rows]bool = @splat(false);
        var distinct: u64 = 0;
        for (sub) |id| if (!seen[id]) {
            seen[id] = true;
            distinct += 1;
        };
        const before = reads.load(.monotonic);
        const raw = try table.read(a, sub);
        defer raw.deinit(a);
        try testing.expectEqual(distinct, reads.load(.monotonic) - before);
        try expectPatternRows(raw, sub);
    }

    // Cached wide read with partial warm hits (rows 0..128 warm, 128..256 cold) + heavy repeats,
    // followed by 100%-hit fast return (k == 0) and single-pass tryReadCached.
    var cache = try RowCache.init(a, rows, table.w_row, table.sdim);
    defer cache.deinit();
    table.cache = &cache;
    var warm_ids: [128]u32 = undefined;
    for (&warm_ids, 0..) |*id, i| id.* = @intCast(i);
    const warmed = try table.read(a, &warm_ids);
    defer warmed.deinit(a);
    try expectPatternRows(warmed, &warm_ids);

    var present: [rows]bool = @splat(false);
    for (ids) |id| present[id] = true;
    var cold_distinct: u64 = 0;
    for (128..256) |r| if (present[r]) {
        cold_distinct += 1;
    };
    const before_mixed = reads.load(.monotonic);
    const raw_mixed = try table.read(a, &ids);
    defer raw_mixed.deinit(a);
    try testing.expectEqual(cold_distinct, reads.load(.monotonic) - before_mixed);
    try expectPatternRows(raw_mixed, &ids);

    // Full-hit cached read (k == 0 early return) and single-pass tryReadCached issue zero SSD reads.
    const before_hot = reads.load(.monotonic);
    const raw_hot = try table.read(a, &ids);
    defer raw_hot.deinit(a);
    try testing.expectEqual(before_hot, reads.load(.monotonic));
    try expectPatternRows(raw_hot, &ids);

    const raw_fast = (try table.tryReadCached(a, &ids)) orelse return error.TestExpectedCacheHit;
    defer raw_fast.deinit(a);
    try testing.expectEqual(before_hot, reads.load(.monotonic));
    try expectPatternRows(raw_fast, &ids);
    try testing.expectEqualSlices(u8, raw_hot.w, raw_fast.w);
    try testing.expectEqualSlices(u8, raw_hot.s, raw_fast.s);

    // Empty batch tryReadCached succeeds with 0 SSD reads.
    const empty_fast = (try table.tryReadCached(a, &.{})) orelse return error.TestExpectedCacheHit;
    defer empty_fast.deinit(a);
    try testing.expectEqual(@as(usize, 0), empty_fast.w.len);
    try testing.expectEqual(@as(usize, 0), empty_fast.s.len);
}

test "engram: E6b Stripe.init hoisted next_mark/cyclic rank and Scatter.run fastCopy match reference across empty, all-equal, and non-pow2 parts" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows = 256;
    try writePatternShard(io, td.dir, rows);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    var table = try Table.open(a, dir, layer1, rows, 64);
    defer table.close();

    const DummyGather = struct {
        fn gather(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8, _: usize, _: *[8]usize, _: *[8]usize) anyerror![]u8 {
            return error.EngramShard;
        }
    };

    var prng = std.Random.DefaultPrng.init(0xE6B_5719);
    const rnd = prng.random();

    // Test empty (0), single (1), small (24), all-equal wide (49152 -> parts=3), and non-pow2 random wide (49152 -> parts=3).
    for ([_]struct { len: usize, all_equal: bool }{
        .{ .len = 0, .all_equal = false },
        .{ .len = 1, .all_equal = false },
        .{ .len = 24, .all_equal = false },
        .{ .len = engram_store.HOST_PART_ROWS * 3, .all_equal = true },
        .{ .len = engram_store.HOST_PART_ROWS * 3, .all_equal = false },
    }) |tc| {
        const ids = try a.alloc(u32, tc.len);
        defer a.free(ids);
        for (ids) |*id| id.* = if (tc.all_equal) 17 else rnd.uintLessThan(u32, rows);

        // Compute exact reference `order`, `marks`, `unique`, and per-rank `owned` via the original division/modulo formula.
        const ref_order = try a.alloc(u32, tc.len);
        defer a.free(ref_order);
        Stripe.sortById(a, ids, ref_order);
        const parts = hostParts(tc.len);

        for ([_]u32{ 1, 2, 3, 4 }) |size| {
            for (0..size) |rank_usize| {
                const rank: u32 = @intCast(rank_usize);
                const ex: ShardExchange = .{ .rank = rank, .size = size, .all_gather = DummyGather.gather };

                var ref_marks: [HOST_PARTS_MAX]u32 = @splat(0);
                var ref_marked: usize = 0;
                var ref_unique: usize = 0;
                const ref_owned = try a.alloc(u32, std.math.divCeil(usize, tc.len, size) catch unreachable);
                defer a.free(ref_owned);
                var ref_n: usize = 0;
                for (ref_order, 0..) |pos, i| {
                    const repeat = i > 0 and ids[ref_order[i - 1]] == ids[pos];
                    if (i == ref_marked * tc.len / parts) {
                        ref_marks[ref_marked] = @intCast(ref_unique - @intFromBool(repeat));
                        ref_marked += 1;
                    }
                    if (repeat) continue;
                    if (ref_unique % size == rank) {
                        ref_owned[ref_n] = ids[pos];
                        ref_n += 1;
                    }
                    ref_unique += 1;
                }
                const ref_raw = try table.read(a, ref_owned[0..ref_n]);
                defer ref_raw.deinit(a);
                const ref_wire = try std.mem.concat(a, u8, &.{ ref_raw.w, ref_raw.s });
                defer a.free(ref_wire);

                const stripe = try Stripe.init(&table, a, ids, ex, .{});
                defer stripe.deinit(a);

                try testing.expectEqual(ref_unique, stripe.unique);
                try testing.expectEqualSlices(u32, ref_order, stripe.order);
                try testing.expectEqualSlices(u32, &ref_marks, &stripe.marks);
                try testing.expectEqualSlices(u8, ref_wire, stripe.wire);
            }
        }
    }
}

test "engram Hash.fastRem and peeled Hash.rows: bit-exact equality with u64 modulo across boundary primes & hist" {
    // 1. Exhaustive edge values + PRNG fuzz of fastRem against `% p` across tiny, production, and 64-bit primes.
    const test_primes = [_]u64{
        2,
        3,
        5,
        7,
        257,
        65537,
        129281,
        129287,
        248323,
        1_000_000_007,
        (1 << 63) + 29,
        std.math.maxInt(u64) - 58, // largest 64-bit prime
    };
    const edge_ns = [_]u64{
        0,
        1,
        2,
        3,
        std.math.maxInt(u32),
        std.math.maxInt(u64) - 1,
        std.math.maxInt(u64),
    };
    var rng: u64 = 0xD1B5_4A32_D192_ED03;
    for (test_primes) |p| {
        const rc = Hash.computeRecip(p);
        for (edge_ns) |n| {
            try testing.expectEqual(n % p, Hash.fastRem(n, p, rc.m, rc.s));
        }
        for ([_]u64{ p - 1, p, p +% 1, (p *% 2) -% 1, p *% 2 }) |n| {
            try testing.expectEqual(n % p, Hash.fastRem(n, p, rc.m, rc.s));
        }
        for (0..1024) |_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            try testing.expectEqual(rng % p, Hash.fastRem(rng, p, rc.m, rc.s));
        }
    }

    // 2. Full Hash.rows parity vs direct scalar `% self.primes[l][c]` with hist, DEAD tokens, and peeled interior.
    var geom: Geometry = .{
        .n = 2,
        .max_ngram = 3,
        .heads = 4,
        .vocab_size = 129280,
        .compressed_vocab = 100000,
        .seed = 42,
        .hash_ids = .{ 1, 15, 0, 0 },
        .rows = .{ 0, 0, 0, 0 },
    };
    var p_cur: u64 = geom.vocab_size - 1;
    for (0..geom.n) |l| {
        var off: u64 = 0;
        for (0..8) |_| {
            p_cur += 1;
            while (!isPrime(p_cur)) p_cur += 1;
            off += p_cur;
        }
        geom.rows[l] = off;
    }
    const h = try Hash.init(geom, 7);
    const hist = [_]u32{ 11, 22, Hash.DEAD, 33 };
    const ids = [_]u32{ 44, 55, 66, Hash.DEAD, 77, 88, 99, 100, 101, 102 };
    const nc = h.cols();
    var got: [ids.len * 2 * 8]u32 = undefined;
    var ref: [ids.len * 2 * 8]u32 = undefined;
    h.rows(&hist, &ids, &got);
    for (ids, 0..) |_, i| {
        const pos = hist.len + i;
        var toks: [max_ngram]u64 = undefined;
        var blocked = false;
        for (0..h.max_ngram) |s| {
            const t: u32 = if (pos < s) h.pad else if (pos - s >= hist.len) ids[pos - s - hist.len] else hist[pos - s];
            blocked = blocked or t == Hash.DEAD;
            toks[s] = if (blocked) h.pad else t;
        }
        for (0..h.n_layers) |l| {
            const dst = ref[(i * h.n_layers + l) * nc ..][0..nc];
            var rolling = toks[0] *% h.mult[l][0];
            for (1..h.max_ngram) |k| {
                rolling ^= toks[k] *% h.mult[l][k];
                for (0..h.heads) |hd| {
                    const c = (k - 1) * h.heads + hd;
                    dst[c] = @intCast(rolling % h.primes[l][c] + h.offsets[l][c]);
                }
            }
        }
    }
    try testing.expectEqualSlices(u32, &ref, &got);
}

test "engram Hash.fastRem exhaustive near-pow2 primes and worst-case maxInt(u64) remainders" {
    const PrimeCheck = struct {
        fn mulMod(a: u64, b: u64, m: u64) u64 {
            return @intCast((@as(u128, a) * @as(u128, b)) % @as(u128, m));
        }
        fn powMod(base: u64, exp: u64, m: u64) u64 {
            var res: u64 = 1;
            var b = base % m;
            var e = exp;
            while (e > 0) : (e >>= 1) {
                if ((e & 1) != 0) res = mulMod(res, b, m);
                b = mulMod(b, b, m);
            }
            return res;
        }
        /// Deterministic Miller-Rabin for all u64 (Jaeschke / Sorenson-Webster bases).
        fn isPrimeU64(n: u64) bool {
            if (n < 2) return false;
            const bases = [_]u64{ 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37 };
            for (bases) |p| {
                if (n == p) return true;
                if (n % p == 0) return false;
            }
            var d = n - 1;
            var s: u6 = 0;
            while ((d & 1) == 0) : (d >>= 1) s += 1;
            for (bases) |a| {
                var x = powMod(a, d, n);
                if (x == 1 or x == n - 1) continue;
                var composite = true;
                var r: u6 = 1;
                while (r < s) : (r += 1) {
                    x = mulMod(x, x, n);
                    if (x == n - 1) {
                        composite = false;
                        break;
                    }
                }
                if (composite) return false;
            }
            return true;
        }
    };
    // Test primes near every power of two from 2^2 up to 2^64-1!
    var primes_buf: [140]u64 = undefined;
    var n_primes: usize = 0;
    for ([_]u64{ 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31 }) |p| {
        primes_buf[n_primes] = p;
        n_primes += 1;
    }
    // For each bit k in 5..63, pick first prime > 2^k AND last prime < 2^k.
    for (5..64) |k_usize| {
        const k: u6 = @intCast(k_usize);
        const p2: u64 = @as(u64, 1) << k;
        var up: u64 = p2 + 1;
        while (!PrimeCheck.isPrimeU64(up)) up += 2;
        primes_buf[n_primes] = up;
        n_primes += 1;
        var dn: u64 = p2 - 1;
        while (!PrimeCheck.isPrimeU64(dn)) dn -= 2;
        primes_buf[n_primes] = dn;
        n_primes += 1;
    }
    // Largest 64-bit prime: 2^64 - 59
    primes_buf[n_primes] = std.math.maxInt(u64) - 58;
    n_primes += 1;

    const max64 = std.math.maxInt(u64);
    var rng: u64 = 0xA5A5_5A5A_F0F0_0F0F;
    for (primes_buf[0..n_primes]) |p| {
        const rc = Hash.computeRecip(p);
        const rem_max = max64 % p;
        const edges = [_]u64{
            0,
            1,
            2,
            p - 1,
            p,
            p +% 1,
            (p *% 2) -% 1,
            p *% 2,
            (@as(u64, 1) << 63) - 1,
            @as(u64, 1) << 63,
            (@as(u64, 1) << 63) + 1,
            max64 - rem_max -| 1, // maximal n with r_true == p - 1
            max64 - rem_max, // maximal n with r_true == 0
            max64 - 1,
            max64,
        };
        for (edges) |n| {
            const got = Hash.fastRem(n, p, rc.m, rc.s);
            try testing.expect(got < p);
            try testing.expectEqual(n % p, got);
        }
        for (0..256) |_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            const got = Hash.fastRem(rng, p, rc.m, rc.s);
            try testing.expect(got < p);
            try testing.expectEqual(rng % p, got);
        }
    }
}

test "engram Table page-cache arm: zero-syscall mmap gather is bit-identical to pread; disable restores RowCache" {
    if (!engram_store.mmap_supported) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    const saved_override = engram_store.engram_warm_override;
    defer engram_store.engram_warm_override = saved_override;
    const saved_avail = status.shared().available_mem_override;
    defer status.shared().available_mem_override = saved_avail;
    const saved_hooks = engram_store.test_hooks;
    defer engram_store.test_hooks = saved_hooks;

    const Hook = struct {
        var enabled_true: usize = 0;
        var enabled_false: usize = 0;
        fn on(_: c_int, enable: bool) void {
            if (enable) enabled_true += 1 else enabled_false += 1;
        }
    };
    engram_store.test_hooks.on_fcntl_nocache = Hook.on;

    // 1. Tight RAM: F_NOCACHE + pread + RowCache (never warms on a 256 GB full-resident host).
    engram_store.engram_warm_override = null;
    status.shared().available_mem_override = 20 * (@as(u64, 1) << 30);
    {
        var t = try Table.open(testing.allocator, dir, layer1, 4, 64);
        defer t.close();
        const bytes = t.tableBytes();
        try testing.expectEqual(@as(u64, 4 * 64 + 4 * 2), bytes);
        try testing.expect(!engram_store.pageCacheEligible(status.shared().available_mem_override.?, bytes));
        // Full-resident DS4.1 on 256 GB (~40 GiB free, ~20 GiB total Engram tables) also stays off page cache.
        try testing.expect(!engram_store.pageCacheEligible(40 * (@as(u64, 1) << 30), 20 * (@as(u64, 1) << 30)));
        try testing.expect(!t.page_cache);
        t.startWarm();
        try testing.expect(t.warm_thread == null);
        try testing.expect(!t.isMapped());
    }

    // 2. SUSHI_ENGRAM_WARM=1 forces the mapped arm even on a tiny "host".
    Hook.enabled_true = 0;
    Hook.enabled_false = 0;
    engram_store.engram_warm_override = true;
    var t = try Table.open(testing.allocator, dir, layer1, 4, 64);
    defer t.close();
    // Remember the billed cache plan exactly as dsv41_weights does, then enable.
    t.row_cache_gpa = testing.allocator;
    t.row_cache_cap_rows = 4 * RowCache.WAYS;
    t.cache_sdim = 2;
    t.had_cache = true;
    t.cache = try RowCache.create(testing.allocator, 4 * RowCache.WAYS, 64, 2);
    t.page_cache = true;
    engram_store.setFdNoCache(t.fd, false);
    t.enableMappedArm(testing.allocator);
    try testing.expect(t.isMapped());
    try testing.expect(t.mapped != null);
    try testing.expect(t.cache == null); // mapped arm evicts the RAM cache

    const Watch = struct {
        var calls: usize = 0;
        fn hook(fd: c_int, dst: []u8, off: u64) bool {
            _ = fd;
            _ = dst;
            _ = off;
            calls += 1;
            return false; // any pread attempt fails the gather: the mapped arm must not pread
        }
    };
    Watch.calls = 0;
    engram_store.test_hooks.pread_fn = Watch.hook;
    defer engram_store.test_hooks.pread_fn = null;

    const ids = [_]u32{ 3, 0, 1, 2, 3, 0, 2 };
    const got = try t.read(testing.allocator, &ids);
    defer got.deinit(testing.allocator);
    for (ids, 0..) |id, i| {
        try testing.expectEqual(@as(u8, @intCast(127 + id)), got.s[2 * i]);
        try testing.expectEqual(@as(u8, 126), got.s[2 * i + 1]);
        try testing.expect(std.mem.allEqual(u8, got.w[64 * i ..][0..64], 0x38));
    }
    // Zero-syscall: the mapped gather never touched pread.
    try testing.expectEqual(@as(usize, 0), Watch.calls);
    // Bad ids fail cleanly on the mapping (never a fault).
    try expectError(error.EngramRead, t.read(testing.allocator, &.{7}));
    try expectError(error.EngramRead, t.read(testing.allocator, &.{std.math.maxInt(u32)}));
    try testing.expect(t.mappedRowSlice(t.w_off, std.math.maxInt(u64), 64) == null);

    // 3. Warm touches every byte of both regions, then disablePageCache restores pread.
    const total = t.tableBytes();
    t.startWarm();
    try testing.expect(t.warm_thread != null);
    var spins: usize = 0;
    while (t.warm_bytes.load(.acquire) != total) : (spins += 1) {
        if (spins > 20_000) return error.WarmNeverFinished;
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    t.stopWarm();

    const true_before = Hook.enabled_true;
    t.disablePageCache();
    try testing.expect(!t.page_cache);
    try testing.expect(!t.isMapped());
    try testing.expect(t.mapped == null);
    engram_store.test_hooks.pread_fn = null;
    try testing.expect(t.cache != null); // restored for the pread arm
    try testing.expect(Hook.enabled_true > true_before);
    defer if (t.cache) |c| c.destroy();
    const again = try t.read(testing.allocator, &ids);
    defer again.deinit(testing.allocator);
    try testing.expectEqualSlices(u8, got.w, again.w);
    try testing.expectEqualSlices(u8, got.s, again.s);

    // 4. enforcePageCacheHeadroom downgrades when planned expert slabs eat the headroom.
    engram_store.engram_warm_override = null;
    status.shared().available_mem_override = 128 * (@as(u64, 1) << 30);
    try testing.expect(engram_store.pageCacheEligible(status.shared().available_mem_override.?, total));
    t.page_cache = true;
    t.enableMappedArm(testing.allocator);
    try testing.expect(t.isMapped());
    t.enforcePageCacheHeadroom(110 * (@as(u64, 1) << 30), 128 * (@as(u64, 1) << 30));
    try testing.expect(!t.page_cache);
    try testing.expect(!t.isMapped());
}

test "engram Table.enforcePageCacheHeadroom deducts upcoming_bytes against ram_bytes cap and saturates cleanly" {
    if (!engram_store.mmap_supported) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    const saved_override = engram_store.engram_warm_override;
    defer engram_store.engram_warm_override = saved_override;
    const saved_avail = status.shared().available_mem_override;
    defer status.shared().available_mem_override = saved_avail;

    const gib: u64 = 1 << 30;
    engram_store.engram_warm_override = null;
    status.shared().available_mem_override = 200 * gib;
    var t = try Table.open(testing.allocator, dir, layer1, 4, 64);
    defer t.close();

    const total = t.tableBytes();
    const budget: u64 = 64 * gib;
    const boundary_upcoming = budget - (total + Table.WARM_HEADROOM_BYTES);

    // 1 byte above the headroom boundary stays page-cached and mapped.
    t.page_cache = true;
    t.enableMappedArm(testing.allocator);
    try testing.expect(t.isMapped());
    t.enforcePageCacheHeadroom(boundary_upcoming - 1, budget);
    try testing.expect(t.page_cache);
    try testing.expect(t.isMapped());

    // At the exact headroom boundary (strict `>`), downgrades cleanly.
    t.enforcePageCacheHeadroom(boundary_upcoming, budget);
    try testing.expect(!t.page_cache);
    try testing.expect(!t.isMapped());

    // Upcoming slabs exceeding remaining budgeted headroom downgrade even when host avail is ample.
    t.page_cache = true;
    t.enableMappedArm(testing.allocator);
    try testing.expect(t.isMapped());
    t.enforcePageCacheHeadroom(40 * gib, budget);
    try testing.expect(!t.page_cache);
    try testing.expect(!t.isMapped());

    // Large upcoming_bytes saturates at 0 without underflow.
    t.page_cache = true;
    t.enableMappedArm(testing.allocator);
    try testing.expect(t.isMapped());
    t.enforcePageCacheHeadroom(std.math.maxInt(u64), budget);
    try testing.expect(!t.page_cache);
    try testing.expect(!t.isMapped());

    // When host avail is tighter than ram_bytes, upcoming deducts from host avail.
    status.shared().available_mem_override = 50 * gib;
    t.page_cache = true;
    t.enableMappedArm(testing.allocator);
    try testing.expect(t.isMapped());
    t.enforcePageCacheHeadroom(20 * gib, 200 * gib);
    try testing.expect(!t.page_cache);
    try testing.expect(!t.isMapped());
}

test "engram Table.mapped refcount keeps mapping alive across mid-read disablePageCache, remap, close, and quarantined Prefetch" {
    if (!engram_store.mmap_supported) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeFp8Fixture(io, td.dir, true);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    const saved_override = engram_store.engram_warm_override;
    defer engram_store.engram_warm_override = saved_override;
    engram_store.engram_warm_override = true;

    const ids = [_]u32{ 3, 0, 1, 2 };

    // 1. Mid-read disablePageCache + remap during Table.readWithCtx: old MappedBuf stays live
    //    for the in-flight reader while the table installs a fresh mapping, with zero leaks.
    {
        var t = try Table.open(testing.allocator, dir, layer1, 4, 64);
        defer t.close();
        t.page_cache = true;
        engram_store.setFdNoCache(t.fd, false);
        t.enableMappedArm(testing.allocator);
        try testing.expect(t.isMapped());
        const old_mb = t.mapped.?;

        const MidReadRemap = struct {
            parent: std.mem.Allocator,
            table: *Table,
            old_mb: *MappedBuf,
            fired: bool = false,
            refs_before_drop: u32 = 0,
            refs_after_drop: u32 = 0,
            remapped_distinct: bool = false,

            fn allocator(self: *@This()) std.mem.Allocator {
                return .{
                    .ptr = self,
                    .vtable = &.{
                        .alloc = allocFn,
                        .resize = std.mem.Allocator.noResize,
                        .remap = std.mem.Allocator.noRemap,
                        .free = freeFn,
                    },
                };
            }

            fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                if (!self.fired) {
                    self.fired = true;
                    self.refs_before_drop = self.old_mb.refs.load(.acquire);
                    self.table.disablePageCache();
                    self.refs_after_drop = self.old_mb.refs.load(.acquire);
                    self.table.page_cache = true;
                    engram_store.setFdNoCache(self.table.fd, false);
                    self.table.enableMappedArm(self.parent);
                    if (self.table.mapped) |new_mb| {
                        self.remapped_distinct = new_mb != self.old_mb;
                    }
                }
                return self.parent.rawAlloc(len, alignment, ret_addr);
            }

            fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.parent.rawFree(memory, alignment, ret_addr);
            }
        };

        var hook: MidReadRemap = .{ .parent = testing.allocator, .table = &t, .old_mb = old_mb };
        const raw = try t.readWithCtx(hook.allocator(), &ids, .{});
        defer raw.deinit(testing.allocator);
        try testing.expect(hook.fired);
        try testing.expectEqual(@as(u32, 2), hook.refs_before_drop);
        try testing.expectEqual(@as(u32, 1), hook.refs_after_drop);
        try testing.expect(hook.remapped_distinct);
        for (ids, 0..) |id, i| {
            try testing.expectEqual(@as(u8, @intCast(127 + id)), raw.s[2 * i]);
            try testing.expectEqual(@as(u8, 126), raw.s[2 * i + 1]);
            try testing.expect(std.mem.allEqual(u8, raw.w[64 * i ..][0..64], 0x38));
        }
    }

    // 2. Quarantined Prefetch worker + Table.close() + Table destruction before late unblock:
    //    MappedBuf stays alive until the quarantined worker unwinds, then frees cleanly with zero leaks.
    {
        const heap_table = try testing.allocator.create(Table);
        var heap_alive = true;
        heap_table.* = try Table.open(testing.allocator, dir, layer1, 4, 64);
        errdefer if (heap_alive) {
            heap_table.close();
            testing.allocator.destroy(heap_table);
        };
        heap_table.page_cache = true;
        engram_store.setFdNoCache(heap_table.fd, false);
        heap_table.enableMappedArm(testing.allocator);
        try testing.expect(heap_table.isMapped());
        const mb = heap_table.mapped.?;

        FaultHarness.install();
        defer FaultHarness.uninstall();

        const BlockingAlloc = struct {
            parent: std.mem.Allocator,
            trigger_len: usize,
            mu: std.Io.Mutex = .init,
            cv: std.Io.Condition = .init,
            entered: bool = false,
            released: bool = false,

            fn allocator(self: *@This()) std.mem.Allocator {
                return .{
                    .ptr = self,
                    .vtable = &.{
                        .alloc = allocFn,
                        .resize = std.mem.Allocator.noResize,
                        .remap = std.mem.Allocator.noRemap,
                        .free = freeFn,
                    },
                };
            }

            fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                if (len == self.trigger_len) {
                    const io_rt = std.Io.Threaded.global_single_threaded.io();
                    self.mu.lockUncancelable(io_rt);
                    if (!self.entered) {
                        self.entered = true;
                        self.cv.broadcast(io_rt);
                        while (!self.released) self.cv.wait(io_rt, &self.mu) catch {};
                    }
                    self.mu.unlock(io_rt);
                }
                return self.parent.rawAlloc(len, alignment, ret_addr);
            }

            fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.parent.rawFree(memory, alignment, ret_addr);
            }

            fn waitEntered(self: *@This()) !void {
                const io_rt = std.Io.Threaded.global_single_threaded.io();
                const start = std.Io.Timestamp.now(io_rt, .awake);
                self.mu.lockUncancelable(io_rt);
                defer self.mu.unlock(io_rt);
                while (!self.entered) {
                    if (elapsedSince(io_rt, start) >= 5 * std.time.ns_per_s) return error.TestWaitTimeout;
                    self.cv.waitTimeout(io_rt, &self.mu, .{ .duration = .{ .raw = .fromMilliseconds(50), .clock = .awake } }) catch {};
                }
            }

            fn unblock(self: *@This()) void {
                const io_rt = std.Io.Threaded.global_single_threaded.io();
                self.mu.lockUncancelable(io_rt);
                self.released = true;
                self.cv.broadcast(io_rt);
                self.mu.unlock(io_rt);
            }
        };

        var pf_ids = [_]u32{ 0, 1, 2, 3, 0, 1, 2, 3, 0, 1 };
        var blocking: BlockingAlloc = .{ .parent = testing.allocator, .trigger_len = pf_ids.len * 64 };
        var pf_opt: ?*Prefetch = null;
        var quarantined = false;
        defer {
            blocking.unblock();
            if (pf_opt) |pf| pf.finish();
            if (quarantined) FaultHarness.waitDestroyed(1, 1, 1) catch {};
        }

        const qpool = try ReadPool.create(testing.allocator);
        var qpool_alive = true;
        defer {
            blocking.unblock();
            if (qpool_alive) qpool.destroy();
        }
        qpool.heartbeat_ns = 5 * std.time.ns_per_ms;
        qpool.timeout_ns = 20 * std.time.ns_per_ms;

        const tables = [_]*const Table{heap_table};
        const pf = try Prefetch.startWithPool(qpool, blocking.allocator(), &tables, &.{.{ .at = 0, .len = 1, .ids = &pf_ids }}, pf_ids.len, 1);
        pf_opt = pf;
        try blocking.waitEntered();
        try testing.expectEqual(@as(u32, 2), mb.refs.load(.acquire));

        try expectError(error.EngramReadTimeout, pf.take(0, 0, 0));
        quarantined = true;
        pf.finish();
        pf_opt = null;
        qpool.destroy();
        qpool_alive = false;
        heap_table.close();
        testing.allocator.destroy(heap_table);
        heap_alive = false;
        try testing.expectEqual(@as(u32, 1), mb.refs.load(.acquire));

        blocking.unblock();
        try FaultHarness.waitDestroyed(1, 1, 1);
        quarantined = false;
    }

    // 3. Fork-isolated check: Table.close() mid-read during Table.readWithCtx must not SIGSEGV/SIGBUS
    //    and must copy exact fixture rows from the retained MappedBuf.
    const pid = std.c.fork();
    if (pid < 0) return error.ForkFailed;
    if (pid == 0) {
        var t = Table.open(std.heap.page_allocator, dir, layer1, 4, 64) catch std.c._exit(2);
        t.page_cache = true;
        engram_store.setFdNoCache(t.fd, false);
        t.enableMappedArm(std.heap.page_allocator);
        if (!t.isMapped()) std.c._exit(3);

        const CloseMidRead = struct {
            table: *Table,
            closed: bool = false,

            fn allocator(self: *@This()) std.mem.Allocator {
                return .{
                    .ptr = self,
                    .vtable = &.{
                        .alloc = allocFn,
                        .resize = std.mem.Allocator.noResize,
                        .remap = std.mem.Allocator.noRemap,
                        .free = freeFn,
                    },
                };
            }

            fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                if (!self.closed) {
                    self.closed = true;
                    self.table.close();
                    if (self.table.isMapped()) std.c._exit(6);
                }
                return std.heap.page_allocator.rawAlloc(len, alignment, ret_addr);
            }

            fn freeFn(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
                std.heap.page_allocator.rawFree(memory, alignment, ret_addr);
            }
        };

        var closer: CloseMidRead = .{ .table = &t };
        const raw = t.readWithCtx(closer.allocator(), &ids, .{}) catch std.c._exit(4);
        for (ids, 0..) |id, i| {
            if (raw.s[2 * i] != @as(u8, @intCast(127 + id)) or raw.s[2 * i + 1] != 126) std.c._exit(5);
            if (!std.mem.allEqual(u8, raw.w[64 * i ..][0..64], 0x38)) std.c._exit(5);
        }
        raw.deinit(closer.allocator());
        std.c._exit(0);
    }

    var wait_status: c_int = 0;
    var wrc: std.c.pid_t = -1;
    while (true) {
        wrc = std.c.waitpid(pid, &wait_status, 0);
        if (wrc < 0 and std.posix.errno(wrc) == .INTR) continue;
        break;
    }
    try testing.expectEqual(pid, wrc);
    const exited_cleanly = (wait_status & 0x7f) == 0 and ((wait_status >> 8) & 0xff) == 0;
    try testing.expect(exited_cleanly);
}

test "engram: packed exception rows survive cold reads and cache hits without inline scales" {
    const a = testing.allocator;
    const io = testing.io;
    var dir = testing.tmpDir(.{});
    defer dir.cleanup();
    const rows = 8192;
    const scales = try a.alloc(u8, rows * 8);
    defer a.free(scales);
    for (scales, 0..) |*v, i| v.* = @intCast(118 + i % 4);
    scales[0] = 0;
    scales[scales.len - 1] = 255;
    try dir.dir.writeFile(io, .{ .sub_path = "table", .data = scales });
    const file = try dir.dir.openFile(io, "table", .{});
    var table: Table = .{ .fd = file.handle, .rows = rows, .head_dim = 256, .w_off = 0, .s_off = 0, .w_row = 1, .sdim = 8 };
    defer table.close();
    try table.loadResidentScales(a);
    try testing.expectEqual(ScaleBuf.maxBilledBytes(rows, 8), table.residentScaleBytes());
    const cache = try RowCache.create(a, 8, 1, 0);
    defer cache.destroy();
    table.cache = cache;
    const ids = [_]u32{ rows - 1, 1, 0, 1 };
    const cold = try table.read(a, &ids);
    defer cold.deinit(a);
    const warm = (try table.tryReadCached(a, &ids)) orelse return error.TestExpectedCacheHit;
    defer warm.deinit(a);
    for (ids, 0..) |id, i| try testing.expectEqualSlices(u8, scales[id * 8 ..][0..8], cold.s[i * 8 ..][0..8]);
    try testing.expectEqualSlices(u8, cold.s, warm.s);
}

test "engram: startLayerMajor drains all spans of table 0 before table 1 and matches Table.read" {
    const a = testing.allocator;
    const saved_par = engram_store.par_threads_override;
    const saved_hook = engram_store.test_hooks.pread_fn;
    defer {
        engram_store.par_threads_override = saved_par;
        engram_store.test_hooks.pread_fn = saved_hook;
    }
    engram_store.par_threads_override = 1;

    const Recorder = struct {
        var mu: std.Io.Mutex = .init;
        var fds: [64]c_int = @splat(0);
        var count: usize = 0;

        fn reset() void {
            count = 0;
            @memset(&fds, 0);
        }

        fn pread(fd: c_int, dst: []u8, off: u64) bool {
            const io = std.Io.Threaded.global_single_threaded.io();
            mu.lockUncancelable(io);
            if (count < fds.len) {
                fds[count] = fd;
                count += 1;
            }
            mu.unlock(io);
            for (dst, 0..) |*b, i| b.* = @truncate(@as(u64, @intCast(fd)) * 31 + off + i);
            return true;
        }
    };
    Recorder.reset();
    engram_store.test_hooks.pread_fn = Recorder.pread;

    const t0: Table = .{ .fd = 10, .rows = 16, .head_dim = 32, .w_off = 0, .s_off = 512, .w_row = 32, .sdim = 1 };
    const t1: Table = .{ .fd = 20, .rows = 16, .head_dim = 32, .w_off = 0, .s_off = 512, .w_row = 32, .sdim = 1 };
    const tables = [_]*const Table{ &t0, &t1 };
    // 6 tokens x 2 layers x 1 col across 3 spans of 2 tokens each.
    const ids = [_]u32{ 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13 };
    const pool = try ReadPool.create(a);
    defer pool.destroy();

    const pf = try Prefetch.startLayerMajor(pool, a, &tables, &.{.{ .at = 4, .len = 6, .ids = &ids }}, 1, 2, true);
    defer pf.finish();
    try testing.expect(pf.matchesSpan(4, &ids, 2));
    try testing.expect(!pf.matchesSpan(4, &ids, 3));

    var got: [2][3]Table.Raw = undefined;
    var taken_l: usize = 0;
    var taken_k: usize = 0;
    defer {
        for (0..2) |l| {
            const k_end = if (l < taken_l) 3 else if (l == taken_l) taken_k else 0;
            for (0..k_end) |k| got[l][k].deinit(a);
        }
    }
    for (0..2) |l| {
        for (0..3) |k| {
            got[l][k] = try pf.take(4, l, k);
            taken_l = l;
            taken_k = k + 1;
        }
        taken_l = l + 1;
        taken_k = 0;
    }

    // All 6 rows of table 0 (fd=10, 2 preads/row = 12 preads) must complete before table 1 (fd=20) starts.
    try testing.expectEqual(@as(usize, 24), Recorder.count);
    for (Recorder.fds[0..12]) |fd| try testing.expectEqual(@as(c_int, 10), fd);
    for (Recorder.fds[12..24]) |fd| try testing.expectEqual(@as(c_int, 20), fd);

    for (0..3) |k| {
        const span_ids0 = [_]u32{ ids[(k * 2) * 2], ids[(k * 2 + 1) * 2] };
        const ref0 = try t0.read(a, &span_ids0);
        defer ref0.deinit(a);
        try testing.expectEqualSlices(u8, ref0.w, got[0][k].w);
        try testing.expectEqualSlices(u8, ref0.s, got[0][k].s);

        const span_ids1 = [_]u32{ ids[(k * 2) * 2 + 1], ids[(k * 2 + 1) * 2 + 1] };
        const ref1 = try t1.read(a, &span_ids1);
        defer ref1.deinit(a);
        try testing.expectEqualSlices(u8, ref1.w, got[1][k].w);
        try testing.expectEqualSlices(u8, ref1.s, got[1][k].s);
    }
}

test "engram: engram_types.Table.rowBytes/tableBytes match engram.Table and Hash.init rejects zero vocab" {
    const impl: Table = .{ .fd = -1, .rows = 1024, .head_dim = 128, .w_off = 0, .s_off = 0, .sdim = 4, .w_row = 128 };
    const facade: engram_types.Table = .{ .fd = -1, .rows = 1024, .head_dim = 128, .w_off = 0, .s_off = 0, .sdim = 4, .w_row = 128 };
    try testing.expectEqual(impl.rowBytes(), facade.rowBytes());
    try testing.expectEqual(impl.tableBytes(), facade.tableBytes());

    var zero_comp = Geometry{ .n = 1, .max_ngram = 3, .heads = 2, .vocab_size = 1000, .compressed_vocab = 0 };
    zero_comp.rows[0] = 10;
    try expectError(error.EngramGeometry, Hash.init(zero_comp, 0));

    var zero_vocab = Geometry{ .n = 1, .max_ngram = 3, .heads = 2, .vocab_size = 0, .compressed_vocab = 1000 };
    zero_vocab.rows[0] = 10;
    try expectError(error.EngramGeometry, Hash.init(zero_vocab, 0));

    // Explicit per-head primes are honored verbatim (including custom/reordered primes and power-of-2 buckets).
    var custom = Geometry{
        .n = 1,
        .hash_ids = .{ 2, 0, 0, 0 },
        .seed = 0,
        .max_ngram = 3,
        .heads = 2,
        .vocab_size = 1000,
        .compressed_vocab = 1000,
    };
    var explicit_primes: [max_modules][MAX_COLS]u64 = @splat(@splat(0));
    explicit_primes[0][0] = 10312021;
    explicit_primes[0][1] = 10312007;
    explicit_primes[0][2] = 10312039;
    explicit_primes[0][3] = 16;
    custom.rows[0] = 10312021 + 10312007 + 10312039 + 16;
    const h = try Hash.initWithPrimes(custom, 0, &explicit_primes);
    try testing.expectEqual(@as(u64, 10312021), h.primes[0][0]);
    try testing.expectEqual(@as(u64, 10312007), h.primes[0][1]);
    try testing.expectEqual(@as(u64, 10312039), h.primes[0][2]);
    try testing.expectEqual(@as(u64, 16), h.primes[0][3]);
    try testing.expectEqual(@as(u64, 10312021), h.offsets[0][1]);

    // Verify fastRem + Hash.rows produces bit-exact `% prime + offset` for both custom prime order and power-of-2 bucket (16).
    const ids = [_]u32{ 17, 42, 99, 123 };
    var out_custom: [ids.len * 4]u32 = undefined;
    h.rows(&.{}, &ids, &out_custom);
    for (0..ids.len) |i| {
        const t0: u64 = ids[i];
        const t1: u64 = if (i >= 1) ids[i - 1] else 0;
        const t2: u64 = if (i >= 2) ids[i - 2] else 0;
        const r2 = (t0 *% h.mult[0][0]) ^ (t1 *% h.mult[0][1]);
        const r3 = r2 ^ (t2 *% h.mult[0][2]);
        try testing.expectEqual(@as(u32, @intCast(r2 % 10312021 + h.offsets[0][0])), out_custom[i * 4 + 0]);
        try testing.expectEqual(@as(u32, @intCast(r2 % 10312007 + h.offsets[0][1])), out_custom[i * 4 + 1]);
        try testing.expectEqual(@as(u32, @intCast(r3 % 10312039 + h.offsets[0][2])), out_custom[i * 4 + 2]);
        try testing.expectEqual(@as(u32, @intCast(r3 % 16 + h.offsets[0][3])), out_custom[i * 4 + 3]);
    }
    var swapped_primes = explicit_primes;
    swapped_primes[0][0] = 10312007;
    swapped_primes[0][1] = 10312021;
    const h_swapped = try Hash.initWithPrimes(custom, 0, &swapped_primes);
    var out_swapped: [ids.len * 4]u32 = undefined;
    h_swapped.rows(&.{}, &ids, &out_swapped);
    try testing.expect(!std.mem.eql(u32, &out_custom, &out_swapped));

    // Invalid explicit prime (< 2) and row-sum mismatch are refused cleanly.
    var bad_primes = explicit_primes;
    bad_primes[0][0] = 1;
    try expectError(error.EngramGeometry, Hash.initWithPrimes(custom, 0, &bad_primes));
    var bad_rows = custom;
    bad_rows.rows[0] += 1;
    try expectError(error.EngramTableRows, Hash.initWithPrimes(bad_rows, 0, &explicit_primes));

    // Derived seed overflow (`seed + 10007 * hash_ids[l]`) returns EngramGeometry instead of panicking.
    var seed_ov = custom;
    seed_ov.seed = std.math.maxInt(u32);
    try expectError(error.EngramGeometry, Hash.initWithPrimes(seed_ov, 0, &explicit_primes));
    var hash_id_ov = custom;
    hash_id_ov.hash_ids[0] = std.math.maxInt(u32);
    try expectError(error.EngramGeometry, Hash.initWithPrimes(hash_id_ov, 0, &explicit_primes));
}

fn writeSymI8RowFixture(io: std.Io, dir: std.Io.Dir, name: []const u8, rows: usize, head_dim: usize) !void {
    const w_row = head_dim + 2;
    const total = rows * w_row;
    const hdr = try std.fmt.allocPrint(
        testing.allocator,
        "{{\"__metadata__\":{{\"engram_format\":\"sym_i8_row\"}},\"{s}\":{{\"dtype\":\"U8\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ name, rows, w_row, total },
    );
    defer testing.allocator.free(hdr);
    const shard = try testing.allocator.alloc(u8, 8 + hdr.len + total);
    defer testing.allocator.free(shard);
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    const data = shard[8 + hdr.len ..];
    for (0..rows) |r| {
        const row = data[r * w_row ..][0..w_row];
        if (r == 0) {
            // Zero-scale row with non-zero code bytes must still dequantize to exact zeros.
            @memset(row[0..head_dim], 0x55);
            std.mem.writeInt(u16, row[head_dim..][0..2], 0, .little);
        } else if (r == 1) {
            // Non-finite scale (NaN) must dequantize cleanly to exact zeros.
            @memset(row[0..head_dim], 0x7f);
            std.mem.writeInt(u16, row[head_dim..][0..2], 0x7e00, .little);
        } else if (r == 2) {
            // Large finite scale: tests f16 clamping without Inf in `.float16` output.
            for (0..head_dim) |c| {
                const code: i8 = if (c % 2 == 0) 127 else -127;
                row[c] = @bitCast(code);
            }
            const huge: f16 = 65504.0;
            std.mem.writeInt(u16, row[head_dim..][0..2], @bitCast(huge), .little);
        } else {
            for (0..head_dim) |c| {
                const v: i32 = @as(i32, @intCast((r * 17 + c * 5) % 255)) - 127;
                row[c] = @bitCast(@as(i8, @intCast(v)));
            }
            const sc: f16 = @floatCast(0.015625 * @as(f32, @floatFromInt((r % 4) + 1)));
            std.mem.writeInt(u16, row[head_dim..][0..2], @bitCast(sc), .little);
        }
    }
    try dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = shard });
}

test "engram: sym_i8_row open/openAuto/catalog, encoding(), F_NOCACHE, and geometry checks" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const name = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
    var td_i8 = testing.tmpDir(.{});
    defer td_i8.cleanup();
    try writeSymI8RowFixture(io, td_i8.dir, name, 8, 96);
    var buf1: [512]u8 = undefined;
    const dir_i8 = buf1[0..try td_i8.dir.realPath(io, &buf1)];

    var t_i8 = try Table.openSymI8Row(testing.allocator, dir_i8, name, 8, 96);
    defer t_i8.close();
    try testing.expectEqual(Table.Encoding.sym_i8_row, t_i8.encoding());
    try testing.expectEqual(@as(u32, 98), t_i8.rowBytes());
    try testing.expectEqual(@as(u32, 0), t_i8.sdim);
    try testing.expectEqual(@as(u64, 8 * 98), t_i8.tableBytes());
    try t_i8.loadResidentScales(testing.allocator);
    try testing.expect(!t_i8.hasResidentScales());
    try testing.expectEqual(@as(u64, 0), t_i8.residentScaleBytes());

    var t_auto = try Table.openAuto(testing.allocator, dir_i8, name, 8, 96);
    defer t_auto.close();
    try testing.expectEqual(Table.Encoding.sym_i8_row, t_auto.encoding());
    try testing.expectEqual(@as(u32, 98), t_auto.rowBytes());

    var cat_i8 = try CheckpointCatalog.open(testing.allocator, io, dir_i8);
    defer cat_i8.deinit();
    var t_cat_i8 = try Table.openSymI8RowFromCatalog(testing.allocator, &cat_i8, name, 8, 96);
    defer t_cat_i8.close();
    var t_cat_auto = try Table.openAutoFromCatalog(testing.allocator, &cat_i8, name, 8, 96);
    defer t_cat_auto.close();
    try testing.expectEqual(Table.Encoding.sym_i8_row, t_cat_i8.encoding());
    try testing.expectEqual(Table.Encoding.sym_i8_row, t_cat_auto.encoding());

    try expectError(error.EngramTableSize, Table.openSymI8Row(testing.allocator, dir_i8, name, 9, 96));
    try expectError(error.EngramTableGeometry, Table.openSymI8Row(testing.allocator, dir_i8, name, 8, 64));
    try expectError(error.EngramTableGeometry, Table.openSymI8Row(testing.allocator, dir_i8, name, 8, 2));
    try expectError(error.EngramTableGeometry, Table.openAuto(testing.allocator, dir_i8, name, 8, 2));

    // Verify openAuto also detects BF16 seamlessly.
    var td_bf = testing.tmpDir(.{});
    defer td_bf.cleanup();
    const hdr_bf = "{\"layers.1.engram.weight\":{\"dtype\":\"BF16\",\"shape\":[4,64],\"data_offsets\":[0,512]}}";
    var shard_bf: [8 + hdr_bf.len + 512]u8 = undefined;
    std.mem.writeInt(u64, shard_bf[0..8], hdr_bf.len, .little);
    @memcpy(shard_bf[8..][0..hdr_bf.len], hdr_bf);
    @memset(shard_bf[8 + hdr_bf.len ..], 0x3f);
    try td_bf.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = &shard_bf });
    var buf2: [512]u8 = undefined;
    const dir_bf = buf2[0..try td_bf.dir.realPath(io, &buf2)];
    var t_bf = try Table.openAuto(testing.allocator, dir_bf, "layers.1.engram.weight", 4, 64);
    defer t_bf.close();
    try testing.expectEqual(Table.Encoding.bf16, t_bf.encoding());
    try testing.expectEqual(@as(u32, 128), t_bf.rowBytes());
}

test "engram: sym_i8_row dequantAs (f32/bf16/f16), zero/NaN scale safety, and SIMD tail" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const name = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
    for ([_]usize{ 12, 96 }) |d| {
        var td = testing.tmpDir(.{});
        defer td.cleanup();
        try writeSymI8RowFixture(io, td.dir, name, 6, d);
        var buf: [512]u8 = undefined;
        var t = try Table.openSymI8Row(testing.allocator, buf[0..try td.dir.realPath(io, &buf)], name, 6, @intCast(d));
        defer t.close();

        const ids = [_]u32{ 0, 1, 2, 3, 5, 4 };
        const raw = try t.read(testing.allocator, &ids);
        defer raw.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 0), raw.s.len);
        try testing.expectEqual(ids.len * (d + 2), raw.w.len);

        const a_f32 = try t.dequantAs(raw, ids.len, .float32, s);
        defer _ = mlx.mlx_array_free(a_f32);
        try mlx.check(mlx.mlx_array_eval(a_f32));
        const pf = mlx.mlx_array_data_float32(a_f32).?;

        const a_bf16 = try t.dequantAs(raw, ids.len, .bfloat16, s);
        defer _ = mlx.mlx_array_free(a_bf16);
        try mlx.check(mlx.mlx_array_eval(a_bf16));
        const pb: [*]const u16 = @ptrCast(mlx.mlx_array_data_bfloat16(a_bf16).?);

        const a_f16 = try t.dequantAs(raw, ids.len, .float16, s);
        defer _ = mlx.mlx_array_free(a_f16);
        try mlx.check(mlx.mlx_array_eval(a_f16));
        const ph: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(a_f16).?);

        for (ids, 0..) |row_id, i| {
            for (0..d) |c| {
                const idx = i * d + c;
                try testing.expect(std.math.isFinite(pf[idx]));
                const h: f16 = @bitCast(ph[idx]);
                try testing.expect(std.math.isFinite(h));
                const bf_f32: f32 = @bitCast(@as(u32, pb[idx]) << 16);
                try testing.expect(std.math.isFinite(bf_f32));
                if (row_id == 0 or row_id == 1) {
                    try testing.expectEqual(@as(f32, 0.0), pf[idx]);
                    try testing.expectEqual(@as(u16, 0), pb[idx]);
                    try testing.expectEqual(@as(u16, 0), ph[idx]);
                } else if (row_id == 2) {
                    const want: f32 = (if (c % 2 == 0) @as(f32, 127.0) else -127.0) * 65504.0;
                    try testing.expectEqual(want, pf[idx]);
                    try testing.expectEqual(if (c % 2 == 0) @as(f16, 65504.0) else -65504.0, h);
                } else {
                    const code: i8 = @intCast(@as(i32, @intCast((row_id * 17 + c * 5) % 255)) - 127);
                    const sc: f16 = @floatCast(0.015625 * @as(f32, @floatFromInt((row_id % 4) + 1)));
                    const want: f32 = @as(f32, @floatFromInt(code)) * @as(f32, @floatCast(sc));
                    try testing.expectEqual(want, pf[idx]);
                    try testing.expectEqual(Table.f32ToBf16Bits(want), pb[idx]);
                }
            }
        }
        try expectError(error.EngramRead, t.dequantAs(raw, ids.len + 1, .float32, s));
    }
}

test "engram: sym_i8_row RowCache hit/miss and ShardExchange parity" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpa = testing.allocator;
    const rows = 256;
    const d = 96;
    const name = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeSymI8RowFixture(io, td.dir, name, rows, d);
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];

    var plain = try Table.openSymI8Row(gpa, dir, name, rows, d);
    defer plain.close();
    var cache = try RowCache.init(gpa, rows * 8, plain.w_row, plain.sdim);
    defer cache.deinit();
    var reads = std.atomic.Value(u64).init(0);
    var cached = plain;
    cached.cache = &cache;
    cached.rows_read = &reads;

    const probe = [_]u32{ 5, 0, 12, 5, 255, 1, 2, 12 };
    const want = try plain.read(gpa, &probe);
    defer want.deinit(gpa);
    try testing.expect((try cached.tryReadCached(gpa, &probe)) == null);
    const got1 = try cached.read(gpa, &probe);
    defer got1.deinit(gpa);
    try testing.expectEqualSlices(u8, want.w, got1.w);
    try testing.expectEqual(@as(usize, 0), got1.s.len);
    try testing.expectEqual(@as(u64, 6), reads.load(.monotonic)); // 6 distinct rows read once each

    const got2 = (try cached.tryReadCached(gpa, &probe)).?;
    defer got2.deinit(gpa);
    try testing.expectEqualSlices(u8, want.w, got2.w);
    try testing.expectEqual(@as(u64, 6), reads.load(.monotonic)); // 0 extra reads on warm cache

    // Verify ShardExchange parity (cold and warm) with sdim == 0, w_row == 98.
    var ids: [192]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(99);
    for (&ids) |*id| id.* = prng.random().uintLessThan(u32, rows);
    const ref_wide = try plain.read(gpa, &ids);
    defer ref_wide.deinit(gpa);
    const uniq = try gpa.dupe(u32, &ids);
    defer gpa.free(uniq);
    std.mem.sortUnstable(u32, uniq, {}, std.sort.asc(u32));
    var distinct: usize = 0;
    for (uniq, 0..) |id, i| if (i == 0 or id != uniq[i - 1]) {
        uniq[distinct] = id;
        distinct += 1;
    };
    for ([_][2]u32{ .{ 2, 0 }, .{ 4, 2 } }) |world| {
        var scache = try RowCache.init(gpa, rows * 8, plain.w_row, plain.sdim);
        defer scache.deinit();
        var sharded = plain;
        sharded.cache = &scache;
        var peers: StripePeers = .{ .plain = &plain, .uniq = uniq[0..distinct], .size = world[0], .rank = world[1] };
        const ex: ShardExchange = .{ .rank = world[1], .size = world[0], .ctx = &peers, .all_gather = StripePeers.gather };
        for ([_]bool{ false, true }) |warm| {
            try testing.expectEqual(warm, scache.hasAll(&ids));
            const got = try sharded.readSharded(gpa, &ids, ex);
            defer got.deinit(gpa);
            try testing.expectEqualSlices(u8, ref_wide.w, got.w);
            try testing.expectEqual(@as(usize, 0), got.s.len);
        }
    }
}

test "engram: multi-grid startLayerMajor drains MB0 then MB1 of table 0 before table 1 (uneven spans)" {
    const a = testing.allocator;
    const saved_par = engram_store.par_threads_override;
    const saved_hook = engram_store.test_hooks.pread_fn;
    defer {
        engram_store.par_threads_override = saved_par;
        engram_store.test_hooks.pread_fn = saved_hook;
    }
    engram_store.par_threads_override = 1;

    const Recorder = struct {
        var mu: std.Io.Mutex = .init;
        var fds: [128]c_int = @splat(0);
        var count: usize = 0;

        fn reset() void {
            count = 0;
            @memset(&fds, 0);
        }

        fn pread(fd: c_int, dst: []u8, off: u64) bool {
            const io = std.Io.Threaded.global_single_threaded.io();
            mu.lockUncancelable(io);
            if (count < fds.len) {
                fds[count] = fd;
                count += 1;
            }
            mu.unlock(io);
            for (dst, 0..) |*b, i| b.* = @truncate(@as(u64, @intCast(fd)) * 53 + off + i);
            return true;
        }
    };
    Recorder.reset();
    engram_store.test_hooks.pread_fn = Recorder.pread;

    const t0: Table = .{ .fd = 11, .rows = 64, .head_dim = 32, .w_off = 0, .s_off = 2048, .w_row = 32, .sdim = 1 };
    const t1: Table = .{ .fd = 22, .rows = 64, .head_dim = 32, .w_off = 0, .s_off = 2048, .w_row = 32, .sdim = 1 };
    const tables = [_]*const Table{ &t0, &t1 };
    const nc: usize = 2;
    const stride = tables.len * nc;
    // Uneven microbatch local slices (like prefill_4k 1024 + 1152): MB0 has 3 tokens, MB1 has 5 tokens.
    const len_a: usize = 3;
    const len_b: usize = 5;
    var ids_a: [len_a * stride]u32 = undefined;
    var ids_b: [len_b * stride]u32 = undefined;
    for (&ids_a, 0..) |*v, i| v.* = @intCast((i * 3 + 1) % 64);
    for (&ids_b, 0..) |*v, i| v.* = @intCast((i * 3 + 25) % 64);

    const pool = try ReadPool.create(a);
    defer pool.destroy();
    const p0: usize = 100;
    const specs = [_]Prefetch.Spec{
        .{ .at = p0, .len = len_a, .ids = &ids_a },
        .{ .at = p0 + len_a, .len = len_b, .ids = &ids_b },
    };
    const pf = try Prefetch.startLayerMajor(pool, a, &tables, &specs, nc, @max(len_a, len_b), true);
    defer pf.finish();

    try testing.expect(pf.matches(p0, &ids_a));
    try testing.expect(pf.matches(p0 + len_a, &ids_b));
    try testing.expect(pf.covers(p0, len_a));
    try testing.expect(!pf.covers(p0, len_a + len_b));
    try testing.expectEqual(@max(len_a, len_b), pf.spanLen());

    const mb0_l0 = try pf.take(p0, 0, 0);
    defer mb0_l0.deinit(a);
    const mb1_l0 = try pf.take(p0 + len_a, 0, 0);
    defer mb1_l0.deinit(a);
    const mb0_l1 = try pf.take(p0, 1, 0);
    defer mb0_l1.deinit(a);
    const mb1_l1 = try pf.take(p0 + len_a, 1, 0);
    defer mb1_l1.deinit(a);

    // Every table-0 read (MB0 + MB1) must complete before any table-1 read starts.
    const total_reads = Recorder.count;
    try testing.expect(total_reads >= 2 * (len_a + len_b) * nc);
    var first_t1: usize = total_reads;
    for (Recorder.fds[0..total_reads], 0..) |fd, i| {
        if (fd == 22) {
            first_t1 = i;
            break;
        }
    }
    try testing.expect(first_t1 > 0 and first_t1 < total_reads);
    for (Recorder.fds[0..first_t1]) |fd| try testing.expectEqual(@as(c_int, 11), fd);
    for (Recorder.fds[first_t1..total_reads]) |fd| try testing.expectEqual(@as(c_int, 22), fd);

    // Bit-exact parity against direct Table.read for every (layer, microbatch).
    var ref_a0_ids: [len_a * nc]u32 = undefined;
    var ref_a1_ids: [len_a * nc]u32 = undefined;
    for (0..len_a) |t| {
        @memcpy(ref_a0_ids[t * nc ..][0..nc], ids_a[t * stride ..][0..nc]);
        @memcpy(ref_a1_ids[t * nc ..][0..nc], ids_a[t * stride + nc ..][0..nc]);
    }
    var ref_b0_ids: [len_b * nc]u32 = undefined;
    var ref_b1_ids: [len_b * nc]u32 = undefined;
    for (0..len_b) |t| {
        @memcpy(ref_b0_ids[t * nc ..][0..nc], ids_b[t * stride ..][0..nc]);
        @memcpy(ref_b1_ids[t * nc ..][0..nc], ids_b[t * stride + nc ..][0..nc]);
    }
    const r_a0 = try t0.read(a, &ref_a0_ids);
    defer r_a0.deinit(a);
    const r_b0 = try t0.read(a, &ref_b0_ids);
    defer r_b0.deinit(a);
    const r_a1 = try t1.read(a, &ref_a1_ids);
    defer r_a1.deinit(a);
    const r_b1 = try t1.read(a, &ref_b1_ids);
    defer r_b1.deinit(a);

    try testing.expectEqualSlices(u8, r_a0.w, mb0_l0.w);
    try testing.expectEqualSlices(u8, r_a0.s, mb0_l0.s);
    try testing.expectEqualSlices(u8, r_b0.w, mb1_l0.w);
    try testing.expectEqualSlices(u8, r_b0.s, mb1_l0.s);
    try testing.expectEqualSlices(u8, r_a1.w, mb0_l1.w);
    try testing.expectEqualSlices(u8, r_a1.s, mb0_l1.s);
    try testing.expectEqualSlices(u8, r_b1.w, mb1_l1.w);
    try testing.expectEqualSlices(u8, r_b1.s, mb1_l1.s);
}

test "engram: wide sorted-offset coalescing and work-stealing match uncoalesced reads bit-for-bit" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows: u32 = 6000;
    try writePatternShard(io, td.dir, rows);
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try td.dir.realPath(io, &pbuf)];

    var disk_t = try Table.open(a, dir, layer1, rows, 64);
    defer disk_t.close();
    var ram_t = try Table.open(a, dir, layer1, rows, 64);
    defer ram_t.close();
    try ram_t.loadResidentScales(a);

    const pool = try ReadPool.create(a);
    defer pool.destroy();
    disk_t.pool = pool;
    ram_t.pool = pool;

    // Wide unsorted batch with > WIDE_READ_ROWS unique rows (so dedup stays above WIDE_READ_ROWS
    // and engages coalescing), repeats, boundaries, and >= 4 * STEAL_CHUNK * 2 rows.
    const unique_target: usize = WIDE_READ_ROWS + 512;
    const n: usize = WIDE_READ_ROWS + 1024;
    const ids = try a.alloc(u32, n);
    defer a.free(ids);
    var prng = std.Random.DefaultPrng.init(0x5eed_cafe);
    const rand = prng.random();
    for (0..unique_target) |i| ids[i] = @intCast(i);
    for (unique_target..n) |i| ids[i] = rand.uintLessThan(u32, @intCast(unique_target));
    rand.shuffle(u32, ids);
    ids[0] = rows - 1;
    ids[1] = 0;
    ids[2] = rows - 1;
    ids[n - 1] = 0;

    const saved_par = engram_store.par_threads_override;
    const saved_hook = engram_store.test_hooks.pread_fn;
    defer {
        engram_store.par_threads_override = saved_par;
        engram_store.test_hooks.pread_fn = saved_hook;
    }

    const CoalesceWatch = struct {
        var calls: std.atomic.Value(u64) = .init(0);
        var prev_w_off: u64 = 0;
        var w_off_end: u64 = 0;
        var monotonic_w: bool = true;

        fn reset(w_end: u64) void {
            calls.store(0, .monotonic);
            prev_w_off = 0;
            w_off_end = w_end;
            monotonic_w = true;
        }

        fn hook(fd: c_int, dst: []u8, off: u64) bool {
            const c = calls.fetchAdd(1, .monotonic);
            if (off < w_off_end) {
                if (c > 0 and prev_w_off != 0 and off <= prev_w_off) monotonic_w = false;
                prev_w_off = off;
            }
            expert_io.readExact(fd, dst, off) catch return false;
            return true;
        }
    };

    // 1. Single-threaded coalesced read with RAM scales: strictly ascending offsets, massive syscall reduction, bit-exact.
    engram_store.par_threads_override = 1;
    CoalesceWatch.reset(ram_t.w_off + @as(u64, rows) * ram_t.w_row);
    engram_store.test_hooks.pread_fn = CoalesceWatch.hook;
    const ram_1t = try ram_t.read(a, ids);
    defer ram_1t.deinit(a);
    try testing.expect(CoalesceWatch.monotonic_w);
    // 6000 rows * 64 B = 384 KiB -> coalesced into <= 4 preads instead of thousands!
    try testing.expect(CoalesceWatch.calls.load(.monotonic) <= 8);
    try expectPatternRows(ram_1t, ids);

    // 2. Multi-threaded work-stealing + coalescing across BOTH disk-scale and RAM-scale tables.
    engram_store.par_threads_override = 4;
    CoalesceWatch.reset(disk_t.w_off + @as(u64, rows) * disk_t.w_row);
    const disk_4t = try disk_t.read(a, ids);
    defer disk_4t.deinit(a);
    try testing.expect(CoalesceWatch.calls.load(.monotonic) < 64);
    try expectPatternRows(disk_4t, ids);

    engram_store.test_hooks.pread_fn = null;
    const ram_4t = try ram_t.read(a, ids);
    defer ram_4t.deinit(a);
    try testing.expectEqualSlices(u8, disk_4t.w, ram_4t.w);
    try testing.expectEqualSlices(u8, disk_4t.s, ram_4t.s);

    // 3. Out-of-bounds row ID inside a coalesced wide batch must still return error.EngramRead.
    ids[n / 2] = rows;
    try expectError(error.EngramRead, ram_t.read(a, ids));
}

test "engram: lazy 2-layer sharded Prefetch.exchangeSharded completes in identical rank order without deadlock" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows: u32 = 128;
    try writePatternShard(io, td.dir, rows);
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try td.dir.realPath(io, &pbuf)];

    var t0 = try Table.open(a, dir, layer1, rows, 64);
    defer t0.close();
    var t1 = try Table.open(a, dir, layer1, rows, 64);
    defer t1.close();

    const n_tok: usize = 20;
    const nc: usize = 2;
    var all_ids: [n_tok * 2 * nc]u32 = undefined;
    var ids0: [n_tok * nc]u32 = undefined;
    var ids1: [n_tok * nc]u32 = undefined;
    for (0..n_tok) |t| {
        for (0..nc) |c| {
            const r0: u32 = @intCast((t * 7 + c * 13 + 3) % rows);
            const r1: u32 = @intCast((t * 11 + c * 19 + 5) % rows);
            all_ids[(t * 2 + 0) * nc + c] = r0;
            all_ids[(t * 2 + 1) * nc + c] = r1;
            ids0[t * nc + c] = r0;
            ids1[t * nc + c] = r1;
        }
    }
    const want0 = try t0.read(a, &ids0);
    defer want0.deinit(a);
    const want1 = try t1.read(a, &ids1);
    defer want1.deinit(a);

    const Barrier = struct {
        const Round = struct {
            bufs: [2][n_tok * nc * 66]u8 = undefined,
            lens: [2]usize = .{ 0, 0 },
            arrived: std.atomic.Value(usize) = .init(0),
            ready: std.Io.Event = .unset,
        };
        rounds: [8]Round = @splat(.{}),
    };
    var bar: Barrier = .{};

    const Worker = struct {
        bar: *Barrier,
        rank: u32,
        t0: *const Table,
        t1: *const Table,
        all_ids: []const u32,
        want0: Table.Raw,
        want1: Table.Raw,
        round: usize = 0,
        err: ?anyerror = null,

        fn gather(ctx: ?*anyopaque, gpa: std.mem.Allocator, local: []const u8, max_peer_bytes: usize, offsets: *[8]usize, lens: *[8]usize) anyerror![]u8 {
            if (local.len > max_peer_bytes) return error.OversizedPayload;
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            const r = &self.bar.rounds[self.round];
            self.round += 1;
            @memcpy(r.bufs[self.rank][0..local.len], local);
            r.lens[self.rank] = local.len;
            if (r.arrived.fetchAdd(1, .acq_rel) + 1 == 2) r.ready.set(testing.io);
            try r.ready.waitTimeout(testing.io, .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } });
            var total: usize = 0;
            for (0..2) |i| {
                offsets[i] = total;
                lens[i] = r.lens[i];
                total += lens[i];
            }
            const out = try gpa.alloc(u8, total);
            for (0..2) |i| @memcpy(out[offsets[i]..][0..lens[i]], r.bufs[i][0..lens[i]]);
            return out;
        }

        fn run(self: *@This()) void {
            self.runInner() catch |e| {
                self.err = e;
            };
        }

        fn runInner(self: *@This()) !void {
            const ex: ShardExchange = .{ .rank = self.rank, .size = 2, .ctx = self, .all_gather = gather };
            const tables = [_]*const Table{ self.t0, self.t1 };
            const pool = try ReadPool.create(a);
            defer pool.destroy();
            // Start sharded prefetch WITHOUT calling exchangeInput before Layer 0.
            const pf = try Prefetch.startSharded(pool, a, &tables, &.{.{ .at = 0, .len = n_tok, .ids = self.all_ids }}, nc, n_tok, ex);
            defer pf.finish();
            // Simulate asymmetric Layer 0 compute across ranks before Layer 1 exchange.
            if (self.rank == 1) std.Thread.yield() catch {};
            const got0 = try pf.exchangeSharded(0, 0, 0);
            defer got0.deinit(a);
            try testing.expectEqualSlices(u8, self.want0.w, got0.w);
            try testing.expectEqualSlices(u8, self.want0.s, got0.s);
            // Simulate Layers 1..13 compute before Layer 14 exchange.
            if (self.rank == 0) std.Thread.yield() catch {};
            const got1 = try pf.exchangeSharded(0, 1, 0);
            defer got1.deinit(a);
            try testing.expectEqualSlices(u8, self.want1.w, got1.w);
            try testing.expectEqualSlices(u8, self.want1.s, got1.s);
        }
    };

    var w0: Worker = .{ .bar = &bar, .rank = 0, .t0 = &t0, .t1 = &t1, .all_ids = &all_ids, .want0 = want0, .want1 = want1 };
    var w1: Worker = .{ .bar = &bar, .rank = 1, .t0 = &t0, .t1 = &t1, .all_ids = &all_ids, .want0 = want0, .want1 = want1 };
    const th0 = try std.Thread.spawn(.{}, Worker.run, .{&w0});
    const th1 = try std.Thread.spawn(.{}, Worker.run, .{&w1});
    th0.join();
    th1.join();
    if (w0.err) |e| return e;
    if (w1.err) |e| return e;
}

test "engram: narrow imminent Prefetch caps threads at 32 and uses 1-row work-stealing bit-exactly" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows: u32 = 512;
    try writePatternShard(io, td.dir, rows);
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try td.dir.realPath(io, &pbuf)];

    var t0 = try Table.open(a, dir, layer1, rows, 64);
    defer t0.close();
    try t0.loadResidentScales(a);
    var t1 = try Table.open(a, dir, layer1, rows, 64);
    defer t1.close();
    try t1.loadResidentScales(a);

    const pool = try ReadPool.create(a);
    defer pool.destroy();
    t0.pool = pool;
    t1.pool = pool;

    // Verify `stealChunkFor` thresholds across narrow, wide, mapped, and serial regimes.
    try testing.expectEqual(@as(usize, 0), Table.Job.stealChunkFor(true, false, 350, 32));
    try testing.expectEqual(@as(usize, 0), Table.Job.stealChunkFor(false, false, 24, 1));
    try testing.expectEqual(@as(usize, 0), Table.Job.stealChunkFor(false, false, 24, 24));
    try testing.expectEqual(@as(usize, 1), Table.Job.stealChunkFor(false, false, 96, 32));
    try testing.expectEqual(@as(usize, 1), Table.Job.stealChunkFor(false, false, 350, 32));
    try testing.expectEqual(@as(usize, 0), Table.Job.stealChunkFor(false, true, 1024, 64));
    try testing.expectEqual(@as(usize, 78), Table.Job.stealChunkFor(false, true, 20_000, 64));
    try testing.expectEqual(@as(usize, 156), Table.Job.stealChunkFor(false, true, 40_000, 64));
    try testing.expectEqual(@as(usize, 256), Table.Job.stealChunkFor(false, true, 80_000, 64));

    // Exercise narrow decode (1 tok = 24), mtp_verify (4 tok = 96), and decode_verify_mixed (16 tok = 384)
    // via `Prefetch.startPriority` with repeats and verify bit-exact parity against monolithic `Table.read`.
    const nc: usize = 24;
    const tables = [_]*const Table{ &t0, &t1 };
    const saved_par = engram_store.par_threads_override;
    defer engram_store.par_threads_override = saved_par;
    engram_store.par_threads_override = DEFAULT_PAR_THREADS;

    for ([_]usize{ 1, 4, 16 }) |n_tok| {
        const all_ids = try a.alloc(u32, n_tok * 2 * nc);
        defer a.free(all_ids);
        const want_l0 = try a.alloc(u32, n_tok * nc);
        defer a.free(want_l0);
        const want_l1 = try a.alloc(u32, n_tok * nc);
        defer a.free(want_l1);
        for (0..n_tok) |tok| {
            for (0..nc) |c| {
                const r0: u32 = @intCast((tok * 37 + c * 13 + 7) % rows);
                const r1: u32 = @intCast((tok * 41 + c * 17 + 3) % rows);
                all_ids[(tok * 2 + 0) * nc + c] = r0;
                all_ids[(tok * 2 + 1) * nc + c] = r1;
                want_l0[tok * nc + c] = r0;
                want_l1[tok * nc + c] = r1;
            }
        }
        const pf = try Prefetch.startPriority(pool, a, &tables, &.{.{ .at = 10, .len = n_tok, .ids = all_ids }}, nc, n_tok);
        defer pf.finish();

        const got0 = try pf.take(10, 0, 0);
        defer got0.deinit(a);
        const got1 = try pf.take(10, 1, 0);
        defer got1.deinit(a);

        const ref0 = try t0.read(a, want_l0);
        defer ref0.deinit(a);
        const ref1 = try t1.read(a, want_l1);
        defer ref1.deinit(a);

        try testing.expectEqualSlices(u8, ref0.w, got0.w);
        try testing.expectEqualSlices(u8, ref0.s, got0.s);
        try testing.expectEqualSlices(u8, ref1.w, got1.w);
        try testing.expectEqualSlices(u8, ref1.s, got1.s);
    }
}

test "engram: narrow single-span startWithPool fans out imminent reads and scales past 32 when n > 192" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const saved_par = engram_store.par_threads_override;
    defer engram_store.par_threads_override = saved_par;

    engram_store.par_threads_override = DEFAULT_PAR_THREADS;
    // Narrow imminent reads wake 1 worker per miss up to 32, and floor at readPartsFor above 192.
    try testing.expectEqual(@as(usize, 1), Table.imminentPartsFor(1, false));
    try testing.expectEqual(@as(usize, 16), Table.imminentPartsFor(16, false));
    try testing.expectEqual(@as(usize, 32), Table.imminentPartsFor(32, false));
    try testing.expectEqual(@as(usize, 32), Table.imminentPartsFor(64, false));
    try testing.expectEqual(@as(usize, 32), Table.imminentPartsFor(128, false));
    try testing.expectEqual(@as(usize, 32), Table.imminentPartsFor(192, false));
    try testing.expectEqual(@as(usize, 43), Table.imminentPartsFor(256, false));
    try testing.expectEqual(@as(usize, 64), Table.imminentPartsFor(384, false));
    try testing.expectEqual(@as(usize, 43), Table.imminentPartsFor(128, true));
    engram_store.par_threads_override = 16;
    try testing.expectEqual(@as(usize, 16), Table.imminentPartsFor(384, false));

    // Live 4-table Hy4.1 c=1 decode shape (`nc = 16`, `total = 1`) via `startWithPool`:
    // must fan out to 16 parts (15 pool workers + caller), not `readPartsFor(16, false) = 3`.
    engram_store.par_threads_override = DEFAULT_PAR_THREADS;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const rows: u32 = 256;
    try writePatternShard(io, td.dir, rows);
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try td.dir.realPath(io, &pbuf)];

    var t0 = try Table.open(a, dir, layer1, rows, 64);
    defer t0.close();
    try t0.loadResidentScales(a);
    const pool = try ReadPool.create(a);
    defer pool.destroy();
    t0.pool = pool;

    const nc: usize = 16;
    const mods: usize = 4;
    const tables = [_]*const Table{ &t0, &t0, &t0, &t0 };
    var all_ids: [mods * nc]u32 = undefined;
    for (0..mods) |m| for (0..nc) |c| {
        all_ids[m * nc + c] = @intCast((m * 31 + c) % rows);
    };
    const pf = try Prefetch.startWithPool(pool, a, &tables, &.{.{ .at = 0, .len = 1, .ids = &all_ids }}, nc, 1);
    defer pf.finish();
    for (0..mods) |m| {
        const got = try pf.take(0, m, 0);
        defer got.deinit(a);
        try expectPatternRows(got, all_ids[m * nc ..][0..nc]);
    }
    try testing.expect(pool.core.?.n_workers >= nc - 1);
}

test "engram: sym_i8_row parallel dequant matches serial bit-for-bit across wide prefill batches" {
    const a = testing.allocator;
    const n: usize = engram_store.HOST_PART_ROWS * 2 + 17;
    const d: usize = 96;
    const w_row: usize = d + 2;
    const raw_w = try a.alloc(u8, n * w_row);
    defer a.free(raw_w);
    var prng = std.Random.DefaultPrng.init(0x4879_3431);
    const rnd = prng.random();
    for (0..n) |r| {
        const row = raw_w[r * w_row ..][0..w_row];
        for (0..d) |c| row[c] = rnd.int(u8);
        const sc: f16 = if (r % 97 == 0) 0.0 else @floatCast((@as(f32, @floatFromInt((r % 19) + 1)) - 10.0) * 0.0625);
        std.mem.writeInt(u16, row[d..][0..2], @bitCast(sc), .little);
    }
    inline for (.{ mlx.mlx_dtype.float32, mlx.mlx_dtype.bfloat16, mlx.mlx_dtype.float16 }) |dt| {
        const elem_bytes: usize = if (dt == .float32) 4 else 2;
        const serial = try a.alloc(u8, n * d * elem_bytes);
        defer a.free(serial);
        const parallel = try a.alloc(u8, n * d * elem_bytes);
        defer a.free(parallel);
        Table.dequantSymI8RowInto(dt, raw_w, n, d, w_row, serial);
        Table.dequantSymI8RowParallel(dt, raw_w, n, d, w_row, parallel);
        try testing.expectEqualSlices(u8, serial, parallel);
    }
}

test "engram: Table open entry points reject row counts above u32 max" {
    const a = testing.allocator;
    const io = testing.io;
    const over: u64 = @as(u64, std.math.maxInt(u32)) + 1;

    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writePatternShard(io, td.dir, 8);
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try td.dir.realPath(io, &pbuf)];
    var cat = try CheckpointCatalog.open(a, io, dir);
    defer cat.deinit();

    const dummy_at: Table.TensorAt = .{
        .file = "model.safetensors",
        .start = 0,
        .shape = .{ over, 64 },
        .dtype = 0,
    };
    try expectError(error.EngramTableSize, Table.open(a, dir, layer1, over, 64));
    try expectError(error.EngramTableSize, Table.openFromCatalog(a, &cat, layer1, over, 64));
    try expectError(error.EngramTableSize, Table.openBf16(a, dir, layer1.weight, over, 64));
    try expectError(error.EngramTableSize, Table.openBf16FromCatalog(a, &cat, layer1.weight, over, 64));
    try expectError(error.EngramTableSize, Table.openSingleTensorRow(a, dir, dummy_at, over, 64, .bf16));
    try expectError(error.EngramTableSize, Table.openSingleTensorRow(a, dir, dummy_at, over, 62, .sym_i8_row));
}
