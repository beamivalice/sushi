//! Lightweight types, layouts, and cross-unit dispatch facade for `engram.zig`.
//!
//! Kept strictly free of `@import("engram.zig")` and `@import("engram_store.zig")` so callers
//! (`dsv41.o`, `bento_tune.o`, etc.) never compile or cache-watch `src/engram.zig` (~249 KB)
//! or `src/engram_store.zig` (~224 KB).
//!
//! Under `-Dunits=true` (`unit_split.call_engram_extern`), runtime methods route via C-ABI
//! `sushi_engram_*` symbols into `engram.o`. Under `-Dunits=false`, tests, and inside
//! `engram.o`, they call `@import("module_root").engram_backend.engram` directly with zero overhead.
const std = @import("std");
const mlx = @import("tensor.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const split = @import("unit_split.zig");
const st = @import("engram_store_types.zig");
const engram_call = @import("engram_call.zig");

const CheckpointCatalog = catalog_mod.CheckpointCatalog;

pub const EngramStore = st;

pub const max_modules = st.max_modules;
pub const max_ngram = st.max_ngram;
pub const max_heads = st.max_heads;
pub const MAX_COLS = st.MAX_COLS;

pub const Geometry = st.Geometry;
pub const ScaleBuf = st.ScaleBuf;
pub const RowCache = st.RowCache;
pub const ReadPool = st.ReadPool;
pub const PoolCore = st.PoolCore;
pub const EnvOverrides = st.EnvOverrides;
pub const HostPlan = st.HostPlan;
pub const HostPolicy = st.HostPolicy;
pub const Options = st.Options;
pub const CacheGeometry = st.CacheGeometry;

pub const cache_rows = st.cache_rows;
pub const expanded_cache_rows = st.expanded_cache_rows;
pub const large_cache_rows = st.large_cache_rows;
pub const max_cache_rows = st.max_cache_rows;
pub const assumed_model_bill_bytes = st.assumed_model_bill_bytes;
pub const WARM_HEADROOM_BYTES = st.WARM_HEADROOM_BYTES;
pub const scaleBytes = st.scaleBytes;
pub const parseEnvBool = st.parseEnvBool;
pub const parseEnvRows = st.parseEnvRows;
pub const envOverrides = st.envOverrides;
pub const defaultHeadroomBytes = st.defaultHeadroomBytes;
pub const headroomBytesForBudget = st.headroomBytesForBudget;
pub const hostPlanWith = st.hostPlanWith;
pub const hostPlanForHeadroom = st.hostPlanForHeadroom;
pub const hostPlan = st.hostPlan;
pub const hostPlanForLoadWith = st.hostPlanForLoadWith;
pub const hostPlanForLoad = st.hostPlanForLoad;
pub const cacheBytes = st.cacheBytes;
pub const default_heartbeat_ns = st.default_heartbeat_ns;
pub const default_timeout_ns = st.default_timeout_ns;
pub const maxParThreads = st.maxParThreads;
pub const setFdNoCache = st.setFdNoCache;
pub const setFdReadahead = st.setFdReadahead;
pub const openUncachedFd = st.openUncachedFd;
pub const pageCacheEligible = st.pageCacheEligible;
pub const cacheLabel = st.cacheLabel;

inline fn localEngram() type {
    return @import("module_root").engram_backend.engram;
}

pub const ShardExchange = struct {
    rank: u32,
    size: u32,
    ctx: ?*anyopaque = null,
    /// Cross-unit invariant: in `-Dunits=true` builds, both the producer (`engram.tpShardExchange`)
    /// and every caller (`shardVote`, `Stripe.exchangeInto`) live exclusively inside `engram.o`.
    /// Callers outside `engram.o` (`dsv41.o`, etc.) treat `ShardExchange` as an opaque handle and
    /// must NEVER invoke `all_gather` directly across unit boundaries (its `anyerror![]u8` return
    /// uses `engram.o`-local `u16` error IDs).
    all_gather: *const fn (?*anyopaque, std.mem.Allocator, []const u8, usize, *[8]usize, *[8]usize) anyerror![]u8,
};

pub fn tpShardExchange() ?ShardExchange {
    if (comptime split.call_engram_extern) return engram_call.tpShardExchange();
    return localEngram().tpShardExchange();
}

pub const MappedBuf = opaque {};

pub const Hash = struct {
    pub const DEAD: u32 = std.math.maxInt(u32);

    n_layers: u32,
    max_ngram: u32,
    heads: u32,
    pad: u32,
    mult: [max_modules][max_ngram]u64 = @splat(@splat(0)),
    primes: [max_modules][MAX_COLS]u64 = @splat(@splat(0)),
    recip: [max_modules][MAX_COLS]u64 = @splat(@splat(0)),
    rshift: [max_modules][MAX_COLS]u6 = @splat(@splat(0)),
    offsets: [max_modules][MAX_COLS]u64 = @splat(@splat(0)),

    pub fn init(e: Geometry, pad: u32) anyerror!Hash {
        if (comptime split.call_engram_extern) return engram_call.hashInit(e, pad);
        return st.bitReinterpret(Hash, try localEngram().Hash.init(e, pad));
    }

    pub fn initWithPrimes(e: Geometry, pad: u32, explicit_primes: ?*const [max_modules][MAX_COLS]u64) anyerror!Hash {
        if (comptime split.call_engram_extern) return engram_call.hashInitWithPrimes(e, pad, explicit_primes);
        return st.bitReinterpret(Hash, try localEngram().Hash.initWithPrimes(e, pad, explicit_primes));
    }

    pub fn cols(self: *const Hash) u32 {
        return (self.max_ngram - 1) * self.heads;
    }

    pub fn rows(self: *const Hash, hist: []const u32, ids: []const u32, out: []u32) void {
        if (comptime split.call_engram_extern) return engram_call.hashRows(self, hist, ids, out);
        const impl: *const localEngram().Hash = @ptrCast(@alignCast(self));
        impl.rows(hist, ids, out);
    }
};

pub const Encoding = Table.Encoding;

pub const Table = struct {
    pub const Encoding = enum(u8) { fp8_e8m0, bf16, sym_i8_row };
    pub const WARM_HEADROOM_BYTES: u64 = st.WARM_HEADROOM_BYTES;

    pub const TensorAt = struct { file: []const u8, start: u64, shape: [2]u64, dtype: usize = 0 };
    pub const Names = struct { weight: []const u8, scale: []const u8 };

    pub const Raw = struct {
        w: []align(4) u8,
        s: []align(4) u8,

        pub fn deinit(self: Raw, gpa: std.mem.Allocator) void {
            gpa.free(self.w);
            gpa.free(self.s);
        }
    };

    pub const Packed = struct {
        w: mlx.mlx_array,
        s: mlx.mlx_array,

        pub fn deinit(self: Packed) void {
            _ = mlx.mlx_array_free(self.w);
            _ = mlx.mlx_array_free(self.s);
        }

        pub fn dequant(self: Packed, dt: mlx.mlx_dtype, stream: mlx.mlx_stream) anyerror!mlx.mlx_array {
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_dequantize(&out, self.w, self.s, .{ .ctx = null }, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{ .ctx = null }, .{ .value = dt, .has_value = true }, stream));
            return out;
        }
    };

    pub const Input = union(enum) {
        raw: Raw,
        packed_rows: Packed,

        pub fn deinit(self: Input, gpa: std.mem.Allocator) void {
            switch (self) {
                .raw => |raw| raw.deinit(gpa),
                .packed_rows => |rows| rows.deinit(),
            }
        }

        pub fn dequant(self: Input, table: *const Table, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
            return switch (self) {
                .raw => |raw| table.dequantAs(raw, n, dt, s),
                .packed_rows => |rows| if (n == mlx.getShape(rows.w)[0]) rows.dequant(dt, s) else error.EngramShard,
            };
        }
    };

    fd: c_int,
    rows: u64,
    head_dim: u32,
    w_off: u64,
    s_off: u64,
    sdim: u32,
    w_row: u32,
    scales_buf: ?*ScaleBuf = null,
    cache: ?*RowCache = null,
    pool: ?*ReadPool = null,
    rows_read: ?*std.atomic.Value(u64) = null,
    page_cache: bool = false,
    mapped: ?*MappedBuf = null,
    warm_thread: ?std.Thread = null,
    warm_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    warm_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    row_cache_gpa: ?std.mem.Allocator = null,
    row_cache_cap_rows: u64 = 0,
    cache_sdim: u32 = 0,
    had_cache: bool = false,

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

    pub fn loadResidentScales(self: *Table, gpa: std.mem.Allocator) anyerror!void {
        if (comptime split.call_engram_extern) return engram_call.tableLoadResidentScales(self, gpa);
        const impl: *localEngram().Table = @ptrCast(@alignCast(self));
        return impl.loadResidentScales(gpa);
    }

    pub fn rowBytes(self: *const Table) u32 {
        return self.w_row;
    }

    pub fn tableBytes(self: *const Table) u64 {
        return self.rows *| @as(u64, self.w_row) +| self.rows *| @as(u64, self.sdim);
    }

    pub inline fn isMapped(self: *const Table) bool {
        return self.mapped != null;
    }

    pub fn unmapAll(self: *Table) void {
        if (comptime split.call_engram_extern) return engram_call.tableUnmapAll(self);
        const impl: *localEngram().Table = @ptrCast(@alignCast(self));
        impl.unmapAll();
    }

    pub fn enableMappedArm(self: *Table, gpa: std.mem.Allocator) void {
        if (comptime split.call_engram_extern) return engram_call.tableEnableMappedArm(self, gpa);
        const impl: *localEngram().Table = @ptrCast(@alignCast(self));
        impl.enableMappedArm(gpa);
    }

    pub fn disablePageCache(self: *Table) void {
        if (comptime split.call_engram_extern) return engram_call.tableDisablePageCache(self);
        const impl: *localEngram().Table = @ptrCast(@alignCast(self));
        impl.disablePageCache();
    }

    pub fn enforcePageCacheHeadroom(self: *Table, upcoming_bytes: u64, ram_bytes: u64) void {
        if (comptime split.call_engram_extern) return engram_call.tableEnforcePageCacheHeadroom(self, upcoming_bytes, ram_bytes);
        const impl: *localEngram().Table = @ptrCast(@alignCast(self));
        impl.enforcePageCacheHeadroom(upcoming_bytes, ram_bytes);
    }

    pub fn startWarm(self: *Table) void {
        if (comptime split.call_engram_extern) return engram_call.tableStartWarm(self);
        const impl: *localEngram().Table = @ptrCast(@alignCast(self));
        impl.startWarm();
    }

    pub fn stopWarm(self: *Table) void {
        if (comptime split.call_engram_extern) return engram_call.tableStopWarm(self);
        const impl: *localEngram().Table = @ptrCast(@alignCast(self));
        impl.stopWarm();
    }

    pub fn close(self: *Table) void {
        if (comptime split.call_engram_extern) return engram_call.tableClose(self);
        const impl: *localEngram().Table = @ptrCast(@alignCast(self));
        impl.close();
    }

    pub fn openFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, names: Names, rows: u64, head_dim: u32) anyerror!Table {
        if (comptime split.call_engram_extern) return engram_call.tableOpenFromCatalog(gpa, catalog, names, rows, head_dim);
        return st.bitReinterpret(Table, try localEngram().Table.openFromCatalog(gpa, catalog, names, rows, head_dim));
    }

    pub fn open(gpa: std.mem.Allocator, dir_path: []const u8, names: Names, rows: u64, head_dim: u32) anyerror!Table {
        if (comptime split.call_engram_extern) return engram_call.tableOpen(gpa, dir_path, names, rows, head_dim);
        return st.bitReinterpret(Table, try localEngram().Table.open(gpa, dir_path, names, rows, head_dim));
    }

    pub fn openBf16FromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) anyerror!Table {
        if (comptime split.call_engram_extern) return engram_call.tableOpenBf16FromCatalog(gpa, catalog, name, rows, head_dim);
        return st.bitReinterpret(Table, try localEngram().Table.openBf16FromCatalog(gpa, catalog, name, rows, head_dim));
    }

    pub fn openBf16(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) anyerror!Table {
        if (comptime split.call_engram_extern) return engram_call.tableOpenBf16(gpa, dir_path, name, rows, head_dim);
        return st.bitReinterpret(Table, try localEngram().Table.openBf16(gpa, dir_path, name, rows, head_dim));
    }

    pub fn openSymI8RowFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) anyerror!Table {
        if (comptime split.call_engram_extern) return engram_call.tableOpenSymI8RowFromCatalog(gpa, catalog, name, rows, head_dim);
        return st.bitReinterpret(Table, try localEngram().Table.openSymI8RowFromCatalog(gpa, catalog, name, rows, head_dim));
    }

    pub fn openSymI8Row(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) anyerror!Table {
        if (comptime split.call_engram_extern) return engram_call.tableOpenSymI8Row(gpa, dir_path, name, rows, head_dim);
        return st.bitReinterpret(Table, try localEngram().Table.openSymI8Row(gpa, dir_path, name, rows, head_dim));
    }

    pub fn openAutoFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) anyerror!Table {
        if (comptime split.call_engram_extern) return engram_call.tableOpenAutoFromCatalog(gpa, catalog, name, rows, head_dim);
        return st.bitReinterpret(Table, try localEngram().Table.openAutoFromCatalog(gpa, catalog, name, rows, head_dim));
    }

    pub fn openAuto(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) anyerror!Table {
        if (comptime split.call_engram_extern) return engram_call.tableOpenAuto(gpa, dir_path, name, rows, head_dim);
        return st.bitReinterpret(Table, try localEngram().Table.openAuto(gpa, dir_path, name, rows, head_dim));
    }

    pub fn readSharded(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, ex: ShardExchange) anyerror!Raw {
        if (comptime split.call_engram_extern) return engram_call.tableReadSharded(self, gpa, ids, ex);
        const impl: *const localEngram().Table = @ptrCast(@alignCast(self));
        return impl.readSharded(gpa, ids, ex);
    }

    pub fn tryReadCached(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) anyerror!?Raw {
        if (comptime split.call_engram_extern) return engram_call.tableTryReadCached(self, gpa, ids);
        const impl: *const localEngram().Table = @ptrCast(@alignCast(self));
        return impl.tryReadCached(gpa, ids);
    }

    pub fn read(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) anyerror!Raw {
        if (comptime split.call_engram_extern) return engram_call.tableRead(self, gpa, ids);
        const impl: *const localEngram().Table = @ptrCast(@alignCast(self));
        return impl.read(gpa, ids);
    }

    pub fn dequantAs(self: *const Table, raw: Raw, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        if (comptime split.call_engram_extern) return engram_call.tableDequantAs(self, raw, n, dt, s);
        const impl: *const localEngram().Table = @ptrCast(@alignCast(self));
        return impl.dequantAs(raw, n, dt, s);
    }

    pub fn dequant(self: *const Table, raw: Raw, n: usize, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        if (comptime split.call_engram_extern) return engram_call.tableDequant(self, raw, n, s);
        const impl: *const localEngram().Table = @ptrCast(@alignCast(self));
        return impl.dequant(raw, n, s);
    }

    pub fn gatherAs(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        if (comptime split.call_engram_extern) return engram_call.tableGatherAs(self, gpa, ids, dt, s);
        const impl: *const localEngram().Table = @ptrCast(@alignCast(self));
        return impl.gatherAs(gpa, ids, dt, s);
    }

    pub fn gather(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        if (comptime split.call_engram_extern) return engram_call.tableGather(self, gpa, ids, s);
        const impl: *const localEngram().Table = @ptrCast(@alignCast(self));
        return impl.gather(gpa, ids, s);
    }

    pub fn dequantDryAs(self: *const Table, gpa: std.mem.Allocator, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        if (comptime split.call_engram_extern) return engram_call.tableDequantDryAs(self, gpa, n, dt, s);
        const impl: *const localEngram().Table = @ptrCast(@alignCast(self));
        return impl.dequantDryAs(gpa, n, dt, s);
    }

    pub fn dequantDry(self: *const Table, gpa: std.mem.Allocator, n: usize, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        if (comptime split.call_engram_extern) return engram_call.tableDequantDry(self, gpa, n, s);
        const impl: *const localEngram().Table = @ptrCast(@alignCast(self));
        return impl.dequantDry(gpa, n, s);
    }
};

/// Optional read-only consumer. The callback must copy data before returning
/// and handle late completion after the originating request has gone away.
pub const RawObserver = struct {
    pub const Push = *const fn (u64, usize, [*]const u32, usize, [*]const u8, usize) callconv(.c) void;
    id: u64,
    push: Push,
};
pub const PrefetchSpec = struct { at: usize, len: usize, ids: []const u32, observer: ?RawObserver = null };

pub const Prefetch = opaque {
    pub const Spec = PrefetchSpec;

    pub fn sliceIds(gpa: std.mem.Allocator, ids: []const u32, stride: usize, slices: []const [2]usize) anyerror![]u32 {
        if (comptime split.call_engram_extern) return engram_call.prefetchSliceIds(gpa, ids, stride, slices);
        return localEngram().Prefetch.sliceIds(gpa, ids, stride, slices);
    }

    pub fn start(gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) anyerror!*Prefetch {
        if (comptime split.call_engram_extern) return engram_call.prefetchStart(gpa, tables, specs, nc, span);
        const impl_tables: []const *const localEngram().Table = @ptrCast(tables);
        return @ptrCast(try localEngram().Prefetch.start(gpa, impl_tables, specs, nc, span));
    }

    pub fn startWithPool(pool: ?*ReadPool, gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) anyerror!*Prefetch {
        if (comptime split.call_engram_extern) return engram_call.prefetchStartWithPool(pool, gpa, tables, specs, nc, span);
        const impl_pool: ?*localEngram().ReadPool = if (pool) |p| @ptrCast(@alignCast(p)) else null;
        const impl_tables: []const *const localEngram().Table = @ptrCast(tables);
        return @ptrCast(try localEngram().Prefetch.startWithPool(impl_pool, gpa, impl_tables, specs, nc, span));
    }

    pub fn startPriority(pool: ?*ReadPool, gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) anyerror!*Prefetch {
        if (comptime split.call_engram_extern) return engram_call.prefetchStartPriority(pool, gpa, tables, specs, nc, span);
        const impl_pool: ?*localEngram().ReadPool = if (pool) |p| @ptrCast(@alignCast(p)) else null;
        const impl_tables: []const *const localEngram().Table = @ptrCast(tables);
        return @ptrCast(try localEngram().Prefetch.startPriority(impl_pool, gpa, impl_tables, specs, nc, span));
    }

    pub fn startLayerMajor(pool: ?*ReadPool, gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize, priority: bool) anyerror!*Prefetch {
        if (comptime split.call_engram_extern) return engram_call.prefetchStartLayerMajor(pool, gpa, tables, specs, nc, span, priority);
        const impl_pool: ?*localEngram().ReadPool = if (pool) |p| @ptrCast(@alignCast(p)) else null;
        const impl_tables: []const *const localEngram().Table = @ptrCast(tables);
        return @ptrCast(try localEngram().Prefetch.startLayerMajor(impl_pool, gpa, impl_tables, specs, nc, span, priority));
    }

    pub fn startSharded(pool: ?*ReadPool, gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize, ex: ShardExchange) anyerror!*Prefetch {
        if (comptime split.call_engram_extern) return engram_call.prefetchStartSharded(pool, gpa, tables, specs, nc, span, ex);
        const impl_pool: ?*localEngram().ReadPool = if (pool) |p| @ptrCast(@alignCast(p)) else null;
        const impl_tables: []const *const localEngram().Table = @ptrCast(tables);
        return @ptrCast(try localEngram().Prefetch.startSharded(impl_pool, gpa, impl_tables, specs, nc, span, ex));
    }

    pub fn covers(self: *const Prefetch, at: usize, len: usize) bool {
        if (comptime split.call_engram_extern) return engram_call.prefetchCovers(self, at, len);
        const impl: *const localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.covers(at, len);
    }

    pub fn matches(self: *const Prefetch, at: usize, ids: []const u32) bool {
        if (comptime split.call_engram_extern) return engram_call.prefetchMatches(self, at, ids);
        const impl: *const localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.matches(at, ids);
    }

    pub fn matchesSpan(self: *const Prefetch, at: usize, ids: []const u32, span: usize) bool {
        if (comptime split.call_engram_extern) return engram_call.prefetchMatchesSpan(self, at, ids, span);
        const impl: *const localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.matchesSpan(at, ids, span);
    }

    pub fn finished(self: *const Prefetch) bool {
        if (comptime split.call_engram_extern) return engram_call.prefetchFinished(self);
        const impl: *const localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.finished();
    }

    pub fn isSharded(self: *const Prefetch) bool {
        if (comptime split.call_engram_extern) return engram_call.prefetchIsSharded(self);
        const impl: *const localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.isSharded();
    }

    pub fn spanLen(self: *const Prefetch) usize {
        if (comptime split.call_engram_extern) return engram_call.prefetchSpanLen(self);
        const impl: *const localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.spanLen();
    }

    pub fn isReady(self: *const Prefetch, at: usize, layer: usize, k: usize) bool {
        if (comptime split.call_engram_extern) return engram_call.prefetchIsReady(self, at, layer, k);
        const impl: *const localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.isReady(at, layer, k);
    }

    pub fn take(self: *Prefetch, at: usize, layer: usize, k: usize) anyerror!Table.Raw {
        if (comptime split.call_engram_extern) return engram_call.prefetchTake(self, at, layer, k);
        const impl: *localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.take(at, layer, k);
    }

    pub fn exchangeChunk(self: *Prefetch, at: usize) anyerror!void {
        if (comptime split.call_engram_extern) return engram_call.prefetchExchangeChunk(self, at);
        const impl: *localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.exchangeChunk(at);
    }

    pub fn exchangeSharded(self: *Prefetch, at: usize, layer: usize, k: usize) anyerror!Table.Raw {
        if (comptime split.call_engram_extern) return engram_call.prefetchExchangeSharded(self, at, layer, k);
        const impl: *localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.exchangeSharded(at, layer, k);
    }

    pub fn exchangeInput(self: *Prefetch, at: usize, layer: usize, k: usize) anyerror!Table.Input {
        if (comptime split.call_engram_extern) return engram_call.prefetchExchangeInput(self, at, layer, k);
        const impl: *localEngram().Prefetch = @ptrCast(@alignCast(self));
        return impl.exchangeInput(at, layer, k);
    }

    pub fn finish(self: *Prefetch) void {
        if (comptime split.call_engram_extern) return engram_call.prefetchFinish(self);
        const impl: *localEngram().Prefetch = @ptrCast(@alignCast(self));
        impl.finish();
    }
};
