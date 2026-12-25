//! Cross-unit C-ABI client for `engram.zig` inside `engram.o` (`src/engram_unit.zig`).
//!
//! Deliberately imports ONLY lightweight type modules — NEVER `src/engram.zig` or
//! `src/engram_store.zig` — so editing Engram implementation files never invalidates caller
//! units' Zig build caches. Every signature in `Sigs` is comptime-checked against
//! `engram_exports.engram_fns` via `unit_call.verifySigs`.
const std = @import("std");
const mlx = @import("tensor.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const unit_call = @import("unit_call.zig");
const st = @import("engram_store_types.zig");
const et = @import("engram_types.zig");

const CheckpointCatalog = catalog_mod.CheckpointCatalog;

pub const Sigs = struct {
    pub const tpShardExchange = fn () ?et.ShardExchange;

    pub const hash_init = fn (st.Geometry, u32) anyerror!et.Hash;
    pub const hash_initWithPrimes = fn (st.Geometry, u32, ?*const [st.max_modules][st.MAX_COLS]u64) anyerror!et.Hash;
    pub const hash_rows = fn (*const et.Hash, []const u32, []const u32, []u32) void;

    pub const table_loadResidentScales = fn (*et.Table, std.mem.Allocator) anyerror!void;
    pub const table_unmapAll = fn (*et.Table) void;
    pub const table_enableMappedArm = fn (*et.Table, std.mem.Allocator) void;
    pub const table_disablePageCache = fn (*et.Table) void;
    pub const table_enforcePageCacheHeadroom = fn (*et.Table, u64, u64) void;
    pub const table_startWarm = fn (*et.Table) void;
    pub const table_stopWarm = fn (*et.Table) void;
    pub const table_close = fn (*et.Table) void;
    pub const table_openFromCatalog = fn (std.mem.Allocator, *const CheckpointCatalog, et.Table.Names, u64, u32) anyerror!et.Table;
    pub const table_open = fn (std.mem.Allocator, []const u8, et.Table.Names, u64, u32) anyerror!et.Table;
    pub const table_openBf16FromCatalog = fn (std.mem.Allocator, *const CheckpointCatalog, []const u8, u64, u32) anyerror!et.Table;
    pub const table_openBf16 = fn (std.mem.Allocator, []const u8, []const u8, u64, u32) anyerror!et.Table;
    pub const table_openSymI8RowFromCatalog = fn (std.mem.Allocator, *const CheckpointCatalog, []const u8, u64, u32) anyerror!et.Table;
    pub const table_openSymI8Row = fn (std.mem.Allocator, []const u8, []const u8, u64, u32) anyerror!et.Table;
    pub const table_openAutoFromCatalog = fn (std.mem.Allocator, *const CheckpointCatalog, []const u8, u64, u32) anyerror!et.Table;
    pub const table_openAuto = fn (std.mem.Allocator, []const u8, []const u8, u64, u32) anyerror!et.Table;
    pub const table_readSharded = fn (*const et.Table, std.mem.Allocator, []const u32, et.ShardExchange) anyerror!et.Table.Raw;
    pub const table_tryReadCached = fn (*const et.Table, std.mem.Allocator, []const u32) anyerror!?et.Table.Raw;
    pub const table_read = fn (*const et.Table, std.mem.Allocator, []const u32) anyerror!et.Table.Raw;
    pub const table_dequantAs = fn (*const et.Table, et.Table.Raw, usize, mlx.mlx_dtype, mlx.mlx_stream) anyerror!mlx.mlx_array;
    pub const table_dequant = fn (*const et.Table, et.Table.Raw, usize, mlx.mlx_stream) anyerror!mlx.mlx_array;
    pub const table_gatherAs = fn (*const et.Table, std.mem.Allocator, []const u32, mlx.mlx_dtype, mlx.mlx_stream) anyerror!mlx.mlx_array;
    pub const table_gather = fn (*const et.Table, std.mem.Allocator, []const u32, mlx.mlx_stream) anyerror!mlx.mlx_array;
    pub const table_dequantDryAs = fn (*const et.Table, std.mem.Allocator, usize, mlx.mlx_dtype, mlx.mlx_stream) anyerror!mlx.mlx_array;
    pub const table_dequantDry = fn (*const et.Table, std.mem.Allocator, usize, mlx.mlx_stream) anyerror!mlx.mlx_array;

    pub const prefetch_sliceIds = fn (std.mem.Allocator, []const u32, usize, []const [2]usize) anyerror![]u32;
    pub const prefetch_start = fn (std.mem.Allocator, []const *const et.Table, []const et.Prefetch.Spec, usize, usize) anyerror!*et.Prefetch;
    pub const prefetch_startWithPool = fn (?*st.ReadPool, std.mem.Allocator, []const *const et.Table, []const et.Prefetch.Spec, usize, usize) anyerror!*et.Prefetch;
    pub const prefetch_startPriority = fn (?*st.ReadPool, std.mem.Allocator, []const *const et.Table, []const et.Prefetch.Spec, usize, usize) anyerror!*et.Prefetch;
    pub const prefetch_startLayerMajor = fn (?*st.ReadPool, std.mem.Allocator, []const *const et.Table, []const et.Prefetch.Spec, usize, usize, bool) anyerror!*et.Prefetch;
    pub const prefetch_startSharded = fn (?*st.ReadPool, std.mem.Allocator, []const *const et.Table, []const et.Prefetch.Spec, usize, usize, et.ShardExchange) anyerror!*et.Prefetch;
    pub const prefetch_covers = fn (*const et.Prefetch, usize, usize) bool;
    pub const prefetch_matches = fn (*const et.Prefetch, usize, []const u32) bool;
    pub const prefetch_matchesSpan = fn (*const et.Prefetch, usize, []const u32, usize) bool;
    pub const prefetch_finished = fn (*const et.Prefetch) bool;
    pub const prefetch_isSharded = fn (*const et.Prefetch) bool;
    pub const prefetch_spanLen = fn (*const et.Prefetch) usize;
    pub const prefetch_isReady = fn (*const et.Prefetch, usize, usize, usize) bool;
    pub const prefetch_take = fn (*et.Prefetch, usize, usize, usize) anyerror!et.Table.Raw;
    pub const prefetch_exchangeChunk = fn (*et.Prefetch, usize) anyerror!void;
    pub const prefetch_exchangeSharded = fn (*et.Prefetch, usize, usize, usize) anyerror!et.Table.Raw;
    pub const prefetch_exchangeInput = fn (*et.Prefetch, usize, usize, usize) anyerror!et.Table.Input;
    pub const prefetch_finish = fn (*et.Prefetch) void;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_engram_" ++ name, @field(Sigs, name), args);
}

pub fn tpShardExchange() ?et.ShardExchange {
    return call("tpShardExchange", .{});
}

pub fn hashInit(e: st.Geometry, pad: u32) anyerror!et.Hash {
    return call("hash_init", .{ e, pad });
}
pub fn hashInitWithPrimes(e: st.Geometry, pad: u32, explicit_primes: ?*const [st.max_modules][st.MAX_COLS]u64) anyerror!et.Hash {
    return call("hash_initWithPrimes", .{ e, pad, explicit_primes });
}
pub fn hashRows(self: *const et.Hash, hist: []const u32, ids: []const u32, out: []u32) void {
    return call("hash_rows", .{ self, hist, ids, out });
}

pub fn tableLoadResidentScales(self: *et.Table, gpa: std.mem.Allocator) anyerror!void {
    return call("table_loadResidentScales", .{ self, gpa });
}
pub fn tableUnmapAll(self: *et.Table) void {
    return call("table_unmapAll", .{self});
}
pub fn tableEnableMappedArm(self: *et.Table, gpa: std.mem.Allocator) void {
    return call("table_enableMappedArm", .{ self, gpa });
}
pub fn tableDisablePageCache(self: *et.Table) void {
    return call("table_disablePageCache", .{self});
}
pub fn tableEnforcePageCacheHeadroom(self: *et.Table, upcoming_bytes: u64, ram_bytes: u64) void {
    return call("table_enforcePageCacheHeadroom", .{ self, upcoming_bytes, ram_bytes });
}
pub fn tableStartWarm(self: *et.Table) void {
    return call("table_startWarm", .{self});
}
pub fn tableStopWarm(self: *et.Table) void {
    return call("table_stopWarm", .{self});
}
pub fn tableClose(self: *et.Table) void {
    return call("table_close", .{self});
}
pub fn tableOpenFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, names: et.Table.Names, rows: u64, head_dim: u32) anyerror!et.Table {
    return call("table_openFromCatalog", .{ gpa, catalog, names, rows, head_dim });
}
pub fn tableOpen(gpa: std.mem.Allocator, dir_path: []const u8, names: et.Table.Names, rows: u64, head_dim: u32) anyerror!et.Table {
    return call("table_open", .{ gpa, dir_path, names, rows, head_dim });
}
pub fn tableOpenBf16FromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
    return call("table_openBf16FromCatalog", .{ gpa, catalog, name, rows, head_dim });
}
pub fn tableOpenBf16(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
    return call("table_openBf16", .{ gpa, dir_path, name, rows, head_dim });
}
pub fn tableOpenSymI8RowFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
    return call("table_openSymI8RowFromCatalog", .{ gpa, catalog, name, rows, head_dim });
}
pub fn tableOpenSymI8Row(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
    return call("table_openSymI8Row", .{ gpa, dir_path, name, rows, head_dim });
}
pub fn tableOpenAutoFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
    return call("table_openAutoFromCatalog", .{ gpa, catalog, name, rows, head_dim });
}
pub fn tableOpenAuto(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
    return call("table_openAuto", .{ gpa, dir_path, name, rows, head_dim });
}
pub fn tableReadSharded(self: *const et.Table, gpa: std.mem.Allocator, ids: []const u32, ex: et.ShardExchange) anyerror!et.Table.Raw {
    return call("table_readSharded", .{ self, gpa, ids, ex });
}
pub fn tableTryReadCached(self: *const et.Table, gpa: std.mem.Allocator, ids: []const u32) anyerror!?et.Table.Raw {
    return call("table_tryReadCached", .{ self, gpa, ids });
}
pub fn tableRead(self: *const et.Table, gpa: std.mem.Allocator, ids: []const u32) anyerror!et.Table.Raw {
    return call("table_read", .{ self, gpa, ids });
}
pub fn tableDequantAs(self: *const et.Table, raw: et.Table.Raw, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
    return call("table_dequantAs", .{ self, raw, n, dt, s });
}
pub fn tableDequant(self: *const et.Table, raw: et.Table.Raw, n: usize, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
    return call("table_dequant", .{ self, raw, n, s });
}
pub fn tableGatherAs(self: *const et.Table, gpa: std.mem.Allocator, ids: []const u32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
    return call("table_gatherAs", .{ self, gpa, ids, dt, s });
}
pub fn tableGather(self: *const et.Table, gpa: std.mem.Allocator, ids: []const u32, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
    return call("table_gather", .{ self, gpa, ids, s });
}
pub fn tableDequantDryAs(self: *const et.Table, gpa: std.mem.Allocator, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
    return call("table_dequantDryAs", .{ self, gpa, n, dt, s });
}
pub fn tableDequantDry(self: *const et.Table, gpa: std.mem.Allocator, n: usize, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
    return call("table_dequantDry", .{ self, gpa, n, s });
}

pub fn prefetchSliceIds(gpa: std.mem.Allocator, ids: []const u32, stride: usize, slices: []const [2]usize) anyerror![]u32 {
    return call("prefetch_sliceIds", .{ gpa, ids, stride, slices });
}
pub fn prefetchStart(gpa: std.mem.Allocator, tables: []const *const et.Table, specs: []const et.Prefetch.Spec, nc: usize, span: usize) anyerror!*et.Prefetch {
    return call("prefetch_start", .{ gpa, tables, specs, nc, span });
}
pub fn prefetchStartWithPool(pool: ?*st.ReadPool, gpa: std.mem.Allocator, tables: []const *const et.Table, specs: []const et.Prefetch.Spec, nc: usize, span: usize) anyerror!*et.Prefetch {
    return call("prefetch_startWithPool", .{ pool, gpa, tables, specs, nc, span });
}
pub fn prefetchStartPriority(pool: ?*st.ReadPool, gpa: std.mem.Allocator, tables: []const *const et.Table, specs: []const et.Prefetch.Spec, nc: usize, span: usize) anyerror!*et.Prefetch {
    return call("prefetch_startPriority", .{ pool, gpa, tables, specs, nc, span });
}
pub fn prefetchStartLayerMajor(pool: ?*st.ReadPool, gpa: std.mem.Allocator, tables: []const *const et.Table, specs: []const et.Prefetch.Spec, nc: usize, span: usize, priority: bool) anyerror!*et.Prefetch {
    return call("prefetch_startLayerMajor", .{ pool, gpa, tables, specs, nc, span, priority });
}
pub fn prefetchStartSharded(pool: ?*st.ReadPool, gpa: std.mem.Allocator, tables: []const *const et.Table, specs: []const et.Prefetch.Spec, nc: usize, span: usize, ex: et.ShardExchange) anyerror!*et.Prefetch {
    return call("prefetch_startSharded", .{ pool, gpa, tables, specs, nc, span, ex });
}
pub fn prefetchCovers(self: *const et.Prefetch, at: usize, len: usize) bool {
    return call("prefetch_covers", .{ self, at, len });
}
pub fn prefetchMatches(self: *const et.Prefetch, at: usize, ids: []const u32) bool {
    return call("prefetch_matches", .{ self, at, ids });
}
pub fn prefetchMatchesSpan(self: *const et.Prefetch, at: usize, ids: []const u32, span: usize) bool {
    return call("prefetch_matchesSpan", .{ self, at, ids, span });
}
pub fn prefetchFinished(self: *const et.Prefetch) bool {
    return call("prefetch_finished", .{self});
}
pub fn prefetchIsSharded(self: *const et.Prefetch) bool {
    return call("prefetch_isSharded", .{self});
}
pub fn prefetchSpanLen(self: *const et.Prefetch) usize {
    return call("prefetch_spanLen", .{self});
}
pub fn prefetchIsReady(self: *const et.Prefetch, at: usize, layer: usize, k: usize) bool {
    return call("prefetch_isReady", .{ self, at, layer, k });
}
pub fn prefetchTake(self: *et.Prefetch, at: usize, layer: usize, k: usize) anyerror!et.Table.Raw {
    return call("prefetch_take", .{ self, at, layer, k });
}
pub fn prefetchExchangeChunk(self: *et.Prefetch, at: usize) anyerror!void {
    return call("prefetch_exchangeChunk", .{ self, at });
}
pub fn prefetchExchangeSharded(self: *et.Prefetch, at: usize, layer: usize, k: usize) anyerror!et.Table.Raw {
    return call("prefetch_exchangeSharded", .{ self, at, layer, k });
}
pub fn prefetchExchangeInput(self: *et.Prefetch, at: usize, layer: usize, k: usize) anyerror!et.Table.Input {
    return call("prefetch_exchangeInput", .{ self, at, layer, k });
}
pub fn prefetchFinish(self: *et.Prefetch) void {
    return call("prefetch_finish", .{self});
}
