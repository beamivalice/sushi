//! Cross-unit C-ABI client for `engram_store.zig` inside `engram.o` (`src/engram_unit.zig`).
//!
//! Strictly MLX-free and imports ONLY `unit_call.zig` and `engram_store_types.zig` (NEVER
//! `engram_store.zig` or `engram.zig`). Every signature in `Sigs` is comptime-checked against
//! `engram_exports.store_fns` via `unit_call.verifySigs`.
const std = @import("std");
const unit_call = @import("unit_call.zig");
const st = @import("engram_store_types.zig");

pub const Sigs = struct {
    pub const scaleBuf_load = fn (std.mem.Allocator, std.c.fd_t, u64, usize, usize) anyerror!?*st.ScaleBuf;
    pub const scaleBuf_readRow = fn (*const st.ScaleBuf, usize, []u8) void;
    pub const scaleBuf_retain = fn (*st.ScaleBuf) void;
    pub const scaleBuf_release = fn (*st.ScaleBuf) void;

    pub const rowCache_init = fn (std.mem.Allocator, u64, u32, u32) anyerror!st.RowCache;
    pub const rowCache_create = fn (std.mem.Allocator, u64, u32, u32) anyerror!*st.RowCache;
    pub const rowCache_destroy = fn (*st.RowCache) void;
    pub const rowCache_deinit = fn (*st.RowCache) void;
    pub const rowCache_lock = fn (*st.RowCache) void;
    pub const rowCache_unlock = fn (*st.RowCache) void;
    pub const rowCache_hasAll = fn (*st.RowCache, []const u32) bool;
    pub const rowCache_tryLookupAll = fn (*st.RowCache, []const u32, []u8, []u8) bool;
    pub const rowCache_tryLookupAllWithScales = fn (*st.RowCache, []const u32, []u8, []u8, ?*const st.ScaleBuf, u32) bool;
    pub const rowCache_tryLookupAllAllocWithScales = fn (*st.RowCache, std.mem.Allocator, []const u32, u32, ?*const st.ScaleBuf, u32) anyerror!?st.RowCache.CachedRaw;
    pub const rowCache_lookup = fn (*st.RowCache, []const u32, []u8, []u8, []u32) usize;
    pub const rowCache_lookupWithScales = fn (*st.RowCache, []const u32, []u8, []u8, []u32, ?*const st.ScaleBuf, u32) usize;
    pub const rowCache_insert = fn (*st.RowCache, []const u32, []const u32, []const u8, []const u8) void;
    pub const rowCache_lookupRawLocked = fn (*st.RowCache, u32) ?[]const u8;
    pub const rowCache_lookupI64Locked = fn (*st.RowCache, i64) ?[]const u8;
    pub const rowCache_insertRawLocked = fn (*st.RowCache, u32, []const u8) void;
    pub const rowCache_insertI64Locked = fn (*st.RowCache, i64, []const u8) void;
    pub const rowCache_insertBatchI64 = fn (*st.RowCache, []const i64, []const u8, usize) void;

    pub const poolCore_create = fn (std.mem.Allocator) anyerror!*st.PoolCore;
    pub const poolCore_retain = fn (*st.PoolCore) void;
    pub const poolCore_release = fn (*st.PoolCore) void;
    pub const poolCore_shutdownAndJoin = fn (*st.PoolCore) void;
    pub const poolCore_detachAndShutdown = fn (*st.PoolCore) void;
    pub const poolCore_cancelOrWaitPrefetch = fn (*st.PoolCore, *st.PrefetchNode, u64) bool;
    pub const poolCore_runTasks = fn (*st.PoolCore, *anyopaque, st.CabiTaskFn, ?st.CabiStopFn, usize, bool, ?*std.atomic.Value(u64)) bool;

    pub const readPool_create = fn (std.mem.Allocator) anyerror!*st.ReadPool;
    pub const readPool_destroy = fn (*st.ReadPool) void;
    pub const readPool_quarantine = fn (*st.ReadPool, *st.PoolCore) void;
    pub const readPool_submitPrefetch = fn (*st.ReadPool, *st.PrefetchNode) bool;
    pub const readPool_runTasksIfActive = fn (*st.ReadPool, *anyopaque, st.CabiTaskFn, ?st.CabiStopFn, usize, bool, ?*std.atomic.Value(u64)) ?bool;
    pub const readPool_runTasks = fn (*st.ReadPool, *anyopaque, st.CabiTaskFn, ?st.CabiStopFn, usize, bool, ?*std.atomic.Value(u64)) bool;

    pub const batchPool_create = fn (std.mem.Allocator) anyerror!*st.BatchPool;
    pub const batchPool_destroy = fn (*st.BatchPool) void;
    pub const batchPool_runNarrow = fn (*st.BatchPool, *const anyopaque, st.BatchPool.CabiReadSiteFn, usize, ?*st.RowCache, []const i64) bool;
    pub const batchPool_runWide = fn (*st.BatchPool, std.mem.Allocator, *const anyopaque, st.BatchPool.CabiReadSiteFn, ?*st.RowCache, usize, []const i64, *anyopaque, st.BatchPool.CabiEmitRowFn) anyerror!bool;

    pub const envOverrides = fn () st.EnvOverrides;
    pub const defaultHeadroomBytes = fn () u64;
    pub const maxParThreads = fn () usize;
    pub const envEngramWarmOverride = fn () ?bool;
    pub const pageCacheEligibleWithEnv = fn (u64, u64, ?bool) bool;
    pub const pageCacheEligible = fn (u64, u64) bool;
    pub const tryMmap = fn (std.c.fd_t, u64) ?st.MappedSlice;
    pub const fileLenOf = fn (std.c.fd_t) ?u64;
    pub const adviseRandomMapped = fn (?st.MappedSlice) void;
    pub const setFdNoCache = fn (c_int, bool) void;
    pub const setFdReadahead = fn (c_int, bool) void;
    pub const openUncachedFd = fn ([:0]const u8) error{FileNotFound}!std.c.fd_t;
    pub const preadExact = fn (std.c.fd_t, []u8, u64) bool;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_engram_store_" ++ name, @field(Sigs, name), args);
}

pub fn scaleBufLoad(gpa: std.mem.Allocator, fd: std.c.fd_t, off: u64, rows: usize, dim: usize) anyerror!?*st.ScaleBuf {
    return call("scaleBuf_load", .{ gpa, fd, off, rows, dim });
}
pub fn scaleBufReadRow(self: *const st.ScaleBuf, row: usize, dst: []u8) void {
    return call("scaleBuf_readRow", .{ self, row, dst });
}
pub fn scaleBufRetain(self: *st.ScaleBuf) void {
    return call("scaleBuf_retain", .{self});
}
pub fn scaleBufRelease(self: *st.ScaleBuf) void {
    return call("scaleBuf_release", .{self});
}

pub fn rowCacheInit(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) anyerror!st.RowCache {
    return call("rowCache_init", .{ gpa, rows, wl, sl });
}
pub fn rowCacheCreate(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) anyerror!*st.RowCache {
    return call("rowCache_create", .{ gpa, rows, wl, sl });
}
pub fn rowCacheDestroy(self: *st.RowCache) void {
    return call("rowCache_destroy", .{self});
}
pub fn rowCacheDeinit(self: *st.RowCache) void {
    return call("rowCache_deinit", .{self});
}
pub fn rowCacheLock(self: *st.RowCache) void {
    return call("rowCache_lock", .{self});
}
pub fn rowCacheUnlock(self: *st.RowCache) void {
    return call("rowCache_unlock", .{self});
}
pub fn rowCacheHasAll(self: *st.RowCache, ids: []const u32) bool {
    return call("rowCache_hasAll", .{ self, ids });
}
pub fn rowCacheTryLookupAll(self: *st.RowCache, ids: []const u32, w: []u8, s: []u8) bool {
    return call("rowCache_tryLookupAll", .{ self, ids, w, s });
}
pub fn rowCacheTryLookupAllWithScales(self: *st.RowCache, ids: []const u32, w: []u8, s: []u8, scales_ram: ?*const st.ScaleBuf, sdim: u32) bool {
    return call("rowCache_tryLookupAllWithScales", .{ self, ids, w, s, scales_ram, sdim });
}
pub fn rowCacheTryLookupAllAllocWithScales(self: *st.RowCache, gpa: std.mem.Allocator, ids: []const u32, w_row: u32, scales_ram: ?*const st.ScaleBuf, sdim: u32) anyerror!?st.RowCache.CachedRaw {
    return call("rowCache_tryLookupAllAllocWithScales", .{ self, gpa, ids, w_row, scales_ram, sdim });
}
pub fn rowCacheLookup(self: *st.RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32) usize {
    return call("rowCache_lookup", .{ self, ids, w, s, missed });
}
pub fn rowCacheLookupWithScales(self: *st.RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32, scales_ram: ?*const st.ScaleBuf, sdim: u32) usize {
    return call("rowCache_lookupWithScales", .{ self, ids, w, s, missed, scales_ram, sdim });
}
pub fn rowCacheInsert(self: *st.RowCache, ids: []const u32, missed: []const u32, w: []const u8, s: []const u8) void {
    return call("rowCache_insert", .{ self, ids, missed, w, s });
}
pub fn rowCacheLookupRawLocked(self: *st.RowCache, id: u32) ?[]const u8 {
    return call("rowCache_lookupRawLocked", .{ self, id });
}
pub fn rowCacheLookupI64Locked(self: *st.RowCache, row: i64) ?[]const u8 {
    return call("rowCache_lookupI64Locked", .{ self, row });
}
pub fn rowCacheInsertRawLocked(self: *st.RowCache, id: u32, raw: []const u8) void {
    return call("rowCache_insertRawLocked", .{ self, id, raw });
}
pub fn rowCacheInsertI64Locked(self: *st.RowCache, row: i64, raw: []const u8) void {
    return call("rowCache_insertI64Locked", .{ self, row, raw });
}
pub fn rowCacheInsertBatchI64(self: *st.RowCache, rows: []const i64, raw: []const u8, stride: usize) void {
    return call("rowCache_insertBatchI64", .{ self, rows, raw, stride });
}

pub fn poolCoreCreate(gpa: std.mem.Allocator) anyerror!*st.PoolCore {
    return call("poolCore_create", .{gpa});
}
pub fn poolCoreRetain(self: *st.PoolCore) void {
    return call("poolCore_retain", .{self});
}
pub fn poolCoreRelease(self: *st.PoolCore) void {
    return call("poolCore_release", .{self});
}
pub fn poolCoreShutdownAndJoin(self: *st.PoolCore) void {
    return call("poolCore_shutdownAndJoin", .{self});
}
pub fn poolCoreDetachAndShutdown(self: *st.PoolCore) void {
    return call("poolCore_detachAndShutdown", .{self});
}
pub fn poolCoreCancelOrWaitPrefetch(self: *st.PoolCore, node: *st.PrefetchNode, timeout_ns: u64) bool {
    return call("poolCore_cancelOrWaitPrefetch", .{ self, node, timeout_ns });
}
pub fn poolCoreRunTasks(self: *st.PoolCore, ctx: *anyopaque, run_part: st.TaskFn, is_stopped: ?st.StopFn, parts: usize, caller_participates: bool, condvar_waits: ?*std.atomic.Value(u64)) bool {
    var adapter = st.TaskAdapter{ .ctx = ctx, .run_part = run_part, .is_stopped = is_stopped };
    const stop_cb: ?st.CabiStopFn = if (is_stopped != null) st.TaskAdapter.isStoppedCabi else null;
    return call("poolCore_runTasks", .{ self, @ptrCast(&adapter), st.TaskAdapter.runPartCabi, stop_cb, parts, caller_participates, condvar_waits });
}

pub fn readPoolCreate(gpa: std.mem.Allocator) anyerror!*st.ReadPool {
    return call("readPool_create", .{gpa});
}
pub fn readPoolDestroy(self: *st.ReadPool) void {
    return call("readPool_destroy", .{self});
}
pub fn readPoolQuarantine(self: *st.ReadPool, expected: *st.PoolCore) void {
    return call("readPool_quarantine", .{ self, expected });
}
pub fn readPoolSubmitPrefetch(self: *st.ReadPool, node: *st.PrefetchNode) bool {
    return call("readPool_submitPrefetch", .{ self, node });
}
pub fn readPoolRunTasksIfActive(self: *st.ReadPool, ctx: *anyopaque, run_part: st.TaskFn, is_stopped: ?st.StopFn, parts: usize, caller_participates: bool, condvar_waits: ?*std.atomic.Value(u64)) ?bool {
    var adapter = st.TaskAdapter{ .ctx = ctx, .run_part = run_part, .is_stopped = is_stopped };
    const stop_cb: ?st.CabiStopFn = if (is_stopped != null) st.TaskAdapter.isStoppedCabi else null;
    return call("readPool_runTasksIfActive", .{ self, @ptrCast(&adapter), st.TaskAdapter.runPartCabi, stop_cb, parts, caller_participates, condvar_waits });
}
pub fn readPoolRunTasks(self: *st.ReadPool, ctx: *anyopaque, run_part: st.TaskFn, is_stopped: ?st.StopFn, parts: usize, caller_participates: bool, condvar_waits: ?*std.atomic.Value(u64)) bool {
    var adapter = st.TaskAdapter{ .ctx = ctx, .run_part = run_part, .is_stopped = is_stopped };
    const stop_cb: ?st.CabiStopFn = if (is_stopped != null) st.TaskAdapter.isStoppedCabi else null;
    return call("readPool_runTasks", .{ self, @ptrCast(&adapter), st.TaskAdapter.runPartCabi, stop_cb, parts, caller_participates, condvar_waits });
}

pub fn batchPoolCreate(gpa: std.mem.Allocator) anyerror!*st.BatchPool {
    return call("batchPool_create", .{gpa});
}
pub fn batchPoolDestroy(self: *st.BatchPool) void {
    return call("batchPool_destroy", .{self});
}
pub fn batchPoolRunNarrow(self: *st.BatchPool, ctx: *const anyopaque, read_site: st.BatchPool.ReadSiteFn, regions: usize, cache: ?*st.RowCache, rows: []const i64) bool {
    const adapter = st.BatchPool.ReadSiteAdapter{ .ctx = ctx, .read_site = read_site };
    return call("batchPool_runNarrow", .{ self, @ptrCast(&adapter), st.BatchPool.ReadSiteAdapter.callCabi, regions, cache, rows });
}
pub fn batchPoolRunWide(self: *st.BatchPool, allocator: std.mem.Allocator, ctx: *const anyopaque, read_site: st.BatchPool.ReadSiteFn, cache: ?*st.RowCache, row_bytes: usize, rows: []const i64, emit_ctx: *anyopaque, emit_row: st.BatchPool.EmitRowFn) anyerror!bool {
    const read_adapter = st.BatchPool.ReadSiteAdapter{ .ctx = ctx, .read_site = read_site };
    var emit_adapter = st.BatchPool.EmitRowAdapter{ .ctx = emit_ctx, .emit_row = emit_row };
    return call("batchPool_runWide", .{ self, allocator, @ptrCast(&read_adapter), st.BatchPool.ReadSiteAdapter.callCabi, cache, row_bytes, rows, @ptrCast(&emit_adapter), st.BatchPool.EmitRowAdapter.callCabi });
}

pub fn envOverrides() st.EnvOverrides {
    return call("envOverrides", .{});
}
pub fn defaultHeadroomBytes() u64 {
    return call("defaultHeadroomBytes", .{});
}
pub fn maxParThreads() usize {
    return call("maxParThreads", .{});
}
pub fn envEngramWarmOverride() ?bool {
    return call("envEngramWarmOverride", .{});
}
pub fn pageCacheEligibleWithEnv(free_bytes: u64, table_bytes: u64, override: ?bool) bool {
    return call("pageCacheEligibleWithEnv", .{ free_bytes, table_bytes, override });
}
pub fn pageCacheEligible(free_bytes: u64, table_bytes: u64) bool {
    return call("pageCacheEligible", .{ free_bytes, table_bytes });
}
pub fn tryMmap(fd: std.c.fd_t, file_len: u64) ?st.MappedSlice {
    return call("tryMmap", .{ fd, file_len });
}
pub fn fileLenOf(fd: std.c.fd_t) ?u64 {
    return call("fileLenOf", .{fd});
}
pub fn adviseRandomMapped(map: ?st.MappedSlice) void {
    return call("adviseRandomMapped", .{map});
}
pub fn setFdNoCache(fd: c_int, enable: bool) void {
    return call("setFdNoCache", .{ fd, enable });
}
pub fn setFdReadahead(fd: c_int, enable: bool) void {
    return call("setFdReadahead", .{ fd, enable });
}
pub fn openUncachedFd(path: [:0]const u8) error{FileNotFound}!std.c.fd_t {
    return call("openUncachedFd", .{path});
}
pub fn preadExact(fd: std.c.fd_t, dst: []u8, offset: u64) bool {
    return call("preadExact", .{ fd, dst, offset });
}
