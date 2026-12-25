//! Engram & EngramStore C-ABI exports (`sushi_engram_store_*` and `sushi_engram_*`) compiled
//! exclusively inside `engram.o` (`src/engram_unit.zig`).
//!
//! Every exported signature is comptime-checked against `engram_store_call.Sigs` and
//! `engram_call.Sigs`, and every shared value-type layout is comptime-checked field-for-field
//! via `engram_store_types.assertIdenticalLayout`.
const std = @import("std");
const mlx = @import("tensor.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const unit_call = @import("unit_call.zig");
const st = @import("engram_store_types.zig");
const et = @import("engram_types.zig");
const store_call = @import("engram_store_call.zig");
const engram_call = @import("engram_call.zig");
const engram_store = @import("engram_store.zig");
const engram = @import("engram.zig");

const CheckpointCatalog = catalog_mod.CheckpointCatalog;

comptime {
    st.verifyCompatibilityPredicates();

    st.assertIdenticalLayout(st.ScaleBuf, engram_store.ScaleBuf);
    st.assertIdenticalLayout(st.RowCache, engram_store.RowCache);
    st.assertIdenticalLayout(st.BatchPool, engram_store.BatchPool);
    st.assertIdenticalLayout(et.Hash, engram.Hash);
    st.assertIdenticalLayout(et.Table, engram.Table);

    // Mirrored constant parity across facade and implementation.
    std.debug.assert(st.WIDE_READ_ROWS == engram_store.WIDE_READ_ROWS);
    std.debug.assert(st.PAR_OPS_PER_THREAD == engram_store.PAR_OPS_PER_THREAD);
    std.debug.assert(st.PAR_THREADS_MAX == engram_store.PAR_THREADS_MAX);
    std.debug.assert(st.DEFAULT_PAR_THREADS == engram_store.DEFAULT_PAR_THREADS);
    std.debug.assert(st.HOST_PARTS_MAX == engram_store.HOST_PARTS_MAX);
    std.debug.assert(st.HOST_PART_ROWS == engram_store.HOST_PART_ROWS);
    std.debug.assert(st.MAP_PAR_MIN == engram_store.MAP_PAR_MIN);
    std.debug.assert(st.MAP_PAR_THREADS == engram_store.MAP_PAR_THREADS);
    std.debug.assert(st.PF_WORKERS_MAX == engram_store.PF_WORKERS_MAX);
    std.debug.assert(st.default_heartbeat_ns == engram_store.default_heartbeat_ns);
    std.debug.assert(st.default_timeout_ns == engram_store.default_timeout_ns);
    std.debug.assert(st.WARM_HEADROOM_BYTES == engram_store.WARM_HEADROOM_BYTES);
    std.debug.assert(st.RowCache.WAYS == engram_store.RowCache.WAYS);
    std.debug.assert(st.RowCache.EMPTY == engram_store.RowCache.EMPTY);
    std.debug.assert(st.RowCache.AGE_TICK_MASK == engram_store.RowCache.AGE_TICK_MASK);
    std.debug.assert(st.RowCache.AGE_FREQ_SHIFT == engram_store.RowCache.AGE_FREQ_SHIFT);
    std.debug.assert(st.RowCache.PREFETCH_MIN_KEYS == engram_store.RowCache.PREFETCH_MIN_KEYS);
    std.debug.assert(st.RowCache.PREFETCH_DIST == engram_store.RowCache.PREFETCH_DIST);
    std.debug.assert(st.RowCache.DOORKEEPER_MIN_BITS == engram_store.RowCache.DOORKEEPER_MIN_BITS);
    std.debug.assert(st.RowCache.DOORKEEPER_MAX_BITS == engram_store.RowCache.DOORKEEPER_MAX_BITS);
    std.debug.assert(st.BatchPool.MAX_ROWS == engram_store.BatchPool.MAX_ROWS);
    std.debug.assert(st.BatchPool.ROW_BUF == engram_store.BatchPool.ROW_BUF);
    std.debug.assert(st.BatchPool.WIDE_INSERT_BATCH == engram_store.BatchPool.WIDE_INSERT_BATCH);
    std.debug.assert(et.Hash.DEAD == engram.Hash.DEAD);

    // Bidirectional parity: every exported fn must be declared in its Sigs table.
    for (std.meta.declarations(store_fns)) |decl_name| {
        if (!@hasDecl(store_call.Sigs, decl_name)) {
            @compileError("engram_exports: store_fns." ++ decl_name ++ " missing from engram_store_call.Sigs");
        }
    }
    for (std.meta.declarations(engram_fns)) |decl_name| {
        if (!@hasDecl(engram_call.Sigs, decl_name)) {
            @compileError("engram_exports: engram_fns." ++ decl_name ++ " missing from engram_call.Sigs");
        }
    }
}

pub const store_fns = struct {
    pub fn scaleBuf_load(gpa: std.mem.Allocator, fd: std.c.fd_t, off: u64, rows: usize, dim: usize) anyerror!?*st.ScaleBuf {
        const res = try engram_store.ScaleBuf.load(gpa, fd, off, rows, dim);
        return if (res) |p| @ptrCast(@alignCast(p)) else null;
    }
    pub fn scaleBuf_readRow(self: *const st.ScaleBuf, row: usize, dst: []u8) void {
        const impl: *const engram_store.ScaleBuf = @ptrCast(@alignCast(self));
        impl.readRow(row, dst);
    }
    pub fn scaleBuf_retain(self: *st.ScaleBuf) void {
        const impl: *engram_store.ScaleBuf = @ptrCast(@alignCast(self));
        impl.retain();
    }
    pub fn scaleBuf_release(self: *st.ScaleBuf) void {
        const impl: *engram_store.ScaleBuf = @ptrCast(@alignCast(self));
        impl.release();
    }

    pub fn rowCache_init(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) anyerror!st.RowCache {
        return st.bitReinterpret(st.RowCache, try engram_store.RowCache.init(gpa, rows, wl, sl));
    }
    pub fn rowCache_create(gpa: std.mem.Allocator, rows: u64, wl: u32, sl: u32) anyerror!*st.RowCache {
        return @ptrCast(@alignCast(try engram_store.RowCache.create(gpa, rows, wl, sl)));
    }
    pub fn rowCache_destroy(self: *st.RowCache) void {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        impl.destroy();
    }
    pub fn rowCache_deinit(self: *st.RowCache) void {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        impl.deinit();
    }
    pub fn rowCache_lock(self: *st.RowCache) void {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        impl.lock();
    }
    pub fn rowCache_unlock(self: *st.RowCache) void {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        impl.unlock();
    }
    pub fn rowCache_hasAll(self: *st.RowCache, ids: []const u32) bool {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        return impl.hasAll(ids);
    }
    pub fn rowCache_tryLookupAll(self: *st.RowCache, ids: []const u32, w: []u8, s: []u8) bool {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        return impl.tryLookupAll(ids, w, s);
    }
    pub fn rowCache_tryLookupAllWithScales(self: *st.RowCache, ids: []const u32, w: []u8, s: []u8, scales_ram: ?*const st.ScaleBuf, sdim: u32) bool {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        const sc: ?*const engram_store.ScaleBuf = if (scales_ram) |p| @ptrCast(@alignCast(p)) else null;
        return impl.tryLookupAllWithScales(ids, w, s, sc, sdim);
    }
    pub fn rowCache_tryLookupAllAllocWithScales(self: *st.RowCache, gpa: std.mem.Allocator, ids: []const u32, w_row: u32, scales_ram: ?*const st.ScaleBuf, sdim: u32) anyerror!?st.RowCache.CachedRaw {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        const sc: ?*const engram_store.ScaleBuf = if (scales_ram) |p| @ptrCast(@alignCast(p)) else null;
        return impl.tryLookupAllAllocWithScales(gpa, ids, w_row, sc, sdim);
    }
    pub fn rowCache_lookup(self: *st.RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32) usize {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        return impl.lookup(ids, w, s, missed);
    }
    pub fn rowCache_lookupWithScales(self: *st.RowCache, ids: []const u32, w: []u8, s: []u8, missed: []u32, scales_ram: ?*const st.ScaleBuf, sdim: u32) usize {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        const sc: ?*const engram_store.ScaleBuf = if (scales_ram) |p| @ptrCast(@alignCast(p)) else null;
        return impl.lookupWithScales(ids, w, s, missed, sc, sdim);
    }
    pub fn rowCache_insert(self: *st.RowCache, ids: []const u32, missed: []const u32, w: []const u8, s: []const u8) void {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        impl.insert(ids, missed, w, s);
    }
    pub fn rowCache_lookupRawLocked(self: *st.RowCache, id: u32) ?[]const u8 {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        return impl.lookupRawLocked(id);
    }
    pub fn rowCache_lookupI64Locked(self: *st.RowCache, row: i64) ?[]const u8 {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        return impl.lookupI64Locked(row);
    }
    pub fn rowCache_insertRawLocked(self: *st.RowCache, id: u32, raw: []const u8) void {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        impl.insertRawLocked(id, raw);
    }
    pub fn rowCache_insertI64Locked(self: *st.RowCache, row: i64, raw: []const u8) void {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        impl.insertI64Locked(row, raw);
    }
    pub fn rowCache_insertBatchI64(self: *st.RowCache, rows: []const i64, raw: []const u8, stride: usize) void {
        const impl: *engram_store.RowCache = @ptrCast(@alignCast(self));
        impl.insertBatchI64(rows, raw, stride);
    }

    pub fn poolCore_create(gpa: std.mem.Allocator) anyerror!*st.PoolCore {
        return @ptrCast(try engram_store.PoolCore.create(gpa));
    }
    pub fn poolCore_retain(self: *st.PoolCore) void {
        const impl: *engram_store.PoolCore = @ptrCast(@alignCast(self));
        impl.retain();
    }
    pub fn poolCore_release(self: *st.PoolCore) void {
        const impl: *engram_store.PoolCore = @ptrCast(@alignCast(self));
        impl.release();
    }
    pub fn poolCore_shutdownAndJoin(self: *st.PoolCore) void {
        const impl: *engram_store.PoolCore = @ptrCast(@alignCast(self));
        impl.shutdownAndJoin();
    }
    pub fn poolCore_detachAndShutdown(self: *st.PoolCore) void {
        const impl: *engram_store.PoolCore = @ptrCast(@alignCast(self));
        impl.detachAndShutdown();
    }
    pub fn poolCore_cancelOrWaitPrefetch(self: *st.PoolCore, node: *st.PrefetchNode, timeout_ns: u64) bool {
        const impl: *engram_store.PoolCore = @ptrCast(@alignCast(self));
        return impl.cancelOrWaitPrefetch(node, timeout_ns);
    }
    pub fn poolCore_runTasks(self: *st.PoolCore, ctx: *anyopaque, run_part: st.CabiTaskFn, is_stopped: ?st.CabiStopFn, parts: usize, caller_participates: bool, condvar_waits: ?*std.atomic.Value(u64)) bool {
        const impl: *engram_store.PoolCore = @ptrCast(@alignCast(self));
        var bridge = st.TaskBridge{ .ctx = ctx, .run_part = run_part, .is_stopped = is_stopped };
        const stop_cb: ?st.StopFn = if (is_stopped != null) st.TaskBridge.isStoppedLocal else null;
        return impl.runTasks(@ptrCast(&bridge), st.TaskBridge.runPartLocal, stop_cb, parts, caller_participates, condvar_waits);
    }

    pub fn readPool_create(gpa: std.mem.Allocator) anyerror!*st.ReadPool {
        return @ptrCast(try engram_store.ReadPool.create(gpa));
    }
    pub fn readPool_destroy(self: *st.ReadPool) void {
        const impl: *engram_store.ReadPool = @ptrCast(@alignCast(self));
        impl.destroy();
    }
    pub fn readPool_quarantine(self: *st.ReadPool, expected: *st.PoolCore) void {
        const impl: *engram_store.ReadPool = @ptrCast(@alignCast(self));
        const c_impl: *engram_store.PoolCore = @ptrCast(@alignCast(expected));
        impl.quarantine(c_impl);
    }
    pub fn readPool_submitPrefetch(self: *st.ReadPool, node: *st.PrefetchNode) bool {
        const impl: *engram_store.ReadPool = @ptrCast(@alignCast(self));
        return impl.submitPrefetch(node);
    }
    pub fn readPool_runTasksIfActive(self: *st.ReadPool, ctx: *anyopaque, run_part: st.CabiTaskFn, is_stopped: ?st.CabiStopFn, parts: usize, caller_participates: bool, condvar_waits: ?*std.atomic.Value(u64)) ?bool {
        const impl: *engram_store.ReadPool = @ptrCast(@alignCast(self));
        var bridge = st.TaskBridge{ .ctx = ctx, .run_part = run_part, .is_stopped = is_stopped };
        const stop_cb: ?st.StopFn = if (is_stopped != null) st.TaskBridge.isStoppedLocal else null;
        return impl.runTasksIfActive(@ptrCast(&bridge), st.TaskBridge.runPartLocal, stop_cb, parts, caller_participates, condvar_waits);
    }
    pub fn readPool_runTasks(self: *st.ReadPool, ctx: *anyopaque, run_part: st.CabiTaskFn, is_stopped: ?st.CabiStopFn, parts: usize, caller_participates: bool, condvar_waits: ?*std.atomic.Value(u64)) bool {
        const impl: *engram_store.ReadPool = @ptrCast(@alignCast(self));
        var bridge = st.TaskBridge{ .ctx = ctx, .run_part = run_part, .is_stopped = is_stopped };
        const stop_cb: ?st.StopFn = if (is_stopped != null) st.TaskBridge.isStoppedLocal else null;
        return impl.runTasks(@ptrCast(&bridge), st.TaskBridge.runPartLocal, stop_cb, parts, caller_participates, condvar_waits);
    }

    pub fn batchPool_create(gpa: std.mem.Allocator) anyerror!*st.BatchPool {
        return @ptrCast(@alignCast(try engram_store.BatchPool.create(gpa)));
    }
    pub fn batchPool_destroy(self: *st.BatchPool) void {
        const impl: *engram_store.BatchPool = @ptrCast(@alignCast(self));
        impl.destroy();
    }
    pub fn batchPool_runNarrow(self: *st.BatchPool, ctx: *const anyopaque, read_site: st.BatchPool.CabiReadSiteFn, regions: usize, cache: ?*st.RowCache, rows: []const i64) bool {
        const impl: *engram_store.BatchPool = @ptrCast(@alignCast(self));
        const rc: ?*engram_store.RowCache = if (cache) |c| @ptrCast(@alignCast(c)) else null;
        const bridge = st.BatchPool.ReadSiteBridge{ .ctx = ctx, .read_site = read_site };
        return impl.runNarrow(@ptrCast(&bridge), st.BatchPool.ReadSiteBridge.callLocal, regions, rc, rows);
    }
    pub fn batchPool_runWide(self: *st.BatchPool, allocator: std.mem.Allocator, ctx: *const anyopaque, read_site: st.BatchPool.CabiReadSiteFn, cache: ?*st.RowCache, row_bytes: usize, rows: []const i64, emit_ctx: *anyopaque, emit_row: st.BatchPool.CabiEmitRowFn) anyerror!bool {
        const impl: *engram_store.BatchPool = @ptrCast(@alignCast(self));
        const rc: ?*engram_store.RowCache = if (cache) |c| @ptrCast(@alignCast(c)) else null;
        const read_bridge = st.BatchPool.ReadSiteBridge{ .ctx = ctx, .read_site = read_site };
        var emit_bridge = st.BatchPool.EmitRowBridge{ .ctx = emit_ctx, .emit_row = emit_row };
        return impl.runWide(allocator, @ptrCast(&read_bridge), st.BatchPool.ReadSiteBridge.callLocal, rc, row_bytes, rows, @ptrCast(&emit_bridge), st.BatchPool.EmitRowBridge.callLocal);
    }

    pub fn envOverrides() st.EnvOverrides {
        return engram_store.envOverrides();
    }
    pub fn defaultHeadroomBytes() u64 {
        return engram_store.defaultHeadroomBytes();
    }
    pub fn maxParThreads() usize {
        return engram_store.maxParThreads();
    }
    pub fn envEngramWarmOverride() ?bool {
        return engram_store.envEngramWarmOverride();
    }
    pub fn pageCacheEligibleWithEnv(free_bytes: u64, table_bytes: u64, override: ?bool) bool {
        return engram_store.pageCacheEligibleWithEnv(free_bytes, table_bytes, override);
    }
    pub fn pageCacheEligible(free_bytes: u64, table_bytes: u64) bool {
        return engram_store.pageCacheEligible(free_bytes, table_bytes);
    }
    pub fn tryMmap(fd: std.c.fd_t, file_len: u64) ?st.MappedSlice {
        return engram_store.tryMmap(fd, file_len);
    }
    pub fn fileLenOf(fd: std.c.fd_t) ?u64 {
        return engram_store.fileLenOf(fd);
    }
    pub fn adviseRandomMapped(map: ?st.MappedSlice) void {
        return engram_store.adviseRandomMapped(map);
    }
    pub fn setFdNoCache(fd: c_int, enable: bool) void {
        return engram_store.setFdNoCache(fd, enable);
    }
    pub fn setFdReadahead(fd: c_int, enable: bool) void {
        return engram_store.setFdReadahead(fd, enable);
    }
    pub fn openUncachedFd(path: [:0]const u8) error{FileNotFound}!std.c.fd_t {
        return engram_store.openUncachedFd(path);
    }
    pub fn preadExact(fd: std.c.fd_t, dst: []u8, offset: u64) bool {
        return engram_store.preadExact(fd, dst, offset);
    }
};

pub const engram_fns = struct {
    pub fn tpShardExchange() ?et.ShardExchange {
        return engram.tpShardExchange();
    }

    pub fn hash_init(e: st.Geometry, pad: u32) anyerror!et.Hash {
        return st.bitReinterpret(et.Hash, try engram.Hash.init(e, pad));
    }
    pub fn hash_initWithPrimes(e: st.Geometry, pad: u32, explicit_primes: ?*const [st.max_modules][st.MAX_COLS]u64) anyerror!et.Hash {
        return st.bitReinterpret(et.Hash, try engram.Hash.initWithPrimes(e, pad, explicit_primes));
    }
    pub fn hash_rows(self: *const et.Hash, hist: []const u32, ids: []const u32, out: []u32) void {
        const impl: *const engram.Hash = @ptrCast(@alignCast(self));
        impl.rows(hist, ids, out);
    }

    pub fn table_loadResidentScales(self: *et.Table, gpa: std.mem.Allocator) anyerror!void {
        const impl: *engram.Table = @ptrCast(@alignCast(self));
        return impl.loadResidentScales(gpa);
    }
    pub fn table_unmapAll(self: *et.Table) void {
        const impl: *engram.Table = @ptrCast(@alignCast(self));
        impl.unmapAll();
    }
    pub fn table_enableMappedArm(self: *et.Table, gpa: std.mem.Allocator) void {
        const impl: *engram.Table = @ptrCast(@alignCast(self));
        impl.enableMappedArm(gpa);
    }
    pub fn table_disablePageCache(self: *et.Table) void {
        const impl: *engram.Table = @ptrCast(@alignCast(self));
        impl.disablePageCache();
    }
    pub fn table_enforcePageCacheHeadroom(self: *et.Table, upcoming_bytes: u64, ram_bytes: u64) void {
        const impl: *engram.Table = @ptrCast(@alignCast(self));
        impl.enforcePageCacheHeadroom(upcoming_bytes, ram_bytes);
    }
    pub fn table_startWarm(self: *et.Table) void {
        const impl: *engram.Table = @ptrCast(@alignCast(self));
        impl.startWarm();
    }
    pub fn table_stopWarm(self: *et.Table) void {
        const impl: *engram.Table = @ptrCast(@alignCast(self));
        impl.stopWarm();
    }
    pub fn table_close(self: *et.Table) void {
        const impl: *engram.Table = @ptrCast(@alignCast(self));
        impl.close();
    }
    pub fn table_openFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, names: et.Table.Names, rows: u64, head_dim: u32) anyerror!et.Table {
        return st.bitReinterpret(et.Table, try engram.Table.openFromCatalog(gpa, catalog, names, rows, head_dim));
    }
    pub fn table_open(gpa: std.mem.Allocator, dir_path: []const u8, names: et.Table.Names, rows: u64, head_dim: u32) anyerror!et.Table {
        return st.bitReinterpret(et.Table, try engram.Table.open(gpa, dir_path, names, rows, head_dim));
    }
    pub fn table_openBf16FromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
        return st.bitReinterpret(et.Table, try engram.Table.openBf16FromCatalog(gpa, catalog, name, rows, head_dim));
    }
    pub fn table_openBf16(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
        return st.bitReinterpret(et.Table, try engram.Table.openBf16(gpa, dir_path, name, rows, head_dim));
    }
    pub fn table_openSymI8RowFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
        return st.bitReinterpret(et.Table, try engram.Table.openSymI8RowFromCatalog(gpa, catalog, name, rows, head_dim));
    }
    pub fn table_openSymI8Row(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
        return st.bitReinterpret(et.Table, try engram.Table.openSymI8Row(gpa, dir_path, name, rows, head_dim));
    }
    pub fn table_openAutoFromCatalog(gpa: std.mem.Allocator, catalog: *const CheckpointCatalog, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
        return st.bitReinterpret(et.Table, try engram.Table.openAutoFromCatalog(gpa, catalog, name, rows, head_dim));
    }
    pub fn table_openAuto(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8, rows: u64, head_dim: u32) anyerror!et.Table {
        return st.bitReinterpret(et.Table, try engram.Table.openAuto(gpa, dir_path, name, rows, head_dim));
    }
    pub fn table_readSharded(self: *const et.Table, gpa: std.mem.Allocator, ids: []const u32, ex: et.ShardExchange) anyerror!et.Table.Raw {
        const impl: *const engram.Table = @ptrCast(@alignCast(self));
        return impl.readSharded(gpa, ids, ex);
    }
    pub fn table_tryReadCached(self: *const et.Table, gpa: std.mem.Allocator, ids: []const u32) anyerror!?et.Table.Raw {
        const impl: *const engram.Table = @ptrCast(@alignCast(self));
        return impl.tryReadCached(gpa, ids);
    }
    pub fn table_read(self: *const et.Table, gpa: std.mem.Allocator, ids: []const u32) anyerror!et.Table.Raw {
        const impl: *const engram.Table = @ptrCast(@alignCast(self));
        return impl.read(gpa, ids);
    }
    pub fn table_dequantAs(self: *const et.Table, raw: et.Table.Raw, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        const impl: *const engram.Table = @ptrCast(@alignCast(self));
        return impl.dequantAs(raw, n, dt, s);
    }
    pub fn table_dequant(self: *const et.Table, raw: et.Table.Raw, n: usize, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        const impl: *const engram.Table = @ptrCast(@alignCast(self));
        return impl.dequant(raw, n, s);
    }
    pub fn table_gatherAs(self: *const et.Table, gpa: std.mem.Allocator, ids: []const u32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        const impl: *const engram.Table = @ptrCast(@alignCast(self));
        return impl.gatherAs(gpa, ids, dt, s);
    }
    pub fn table_gather(self: *const et.Table, gpa: std.mem.Allocator, ids: []const u32, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        const impl: *const engram.Table = @ptrCast(@alignCast(self));
        return impl.gather(gpa, ids, s);
    }
    pub fn table_dequantDryAs(self: *const et.Table, gpa: std.mem.Allocator, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        const impl: *const engram.Table = @ptrCast(@alignCast(self));
        return impl.dequantDryAs(gpa, n, dt, s);
    }
    pub fn table_dequantDry(self: *const et.Table, gpa: std.mem.Allocator, n: usize, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
        const impl: *const engram.Table = @ptrCast(@alignCast(self));
        return impl.dequantDry(gpa, n, s);
    }

    pub fn prefetch_sliceIds(gpa: std.mem.Allocator, ids: []const u32, stride: usize, slices: []const [2]usize) anyerror![]u32 {
        return engram.Prefetch.sliceIds(gpa, ids, stride, slices);
    }
    pub fn prefetch_start(gpa: std.mem.Allocator, tables: []const *const et.Table, specs: []const et.Prefetch.Spec, nc: usize, span: usize) anyerror!*et.Prefetch {
        const impl_tables: []const *const engram.Table = @ptrCast(tables);
        return @ptrCast(try engram.Prefetch.start(gpa, impl_tables, specs, nc, span));
    }
    pub fn prefetch_startWithPool(pool: ?*st.ReadPool, gpa: std.mem.Allocator, tables: []const *const et.Table, specs: []const et.Prefetch.Spec, nc: usize, span: usize) anyerror!*et.Prefetch {
        const impl_pool: ?*engram_store.ReadPool = if (pool) |p| @ptrCast(@alignCast(p)) else null;
        const impl_tables: []const *const engram.Table = @ptrCast(tables);
        return @ptrCast(try engram.Prefetch.startWithPool(impl_pool, gpa, impl_tables, specs, nc, span));
    }
    pub fn prefetch_startPriority(pool: ?*st.ReadPool, gpa: std.mem.Allocator, tables: []const *const et.Table, specs: []const et.Prefetch.Spec, nc: usize, span: usize) anyerror!*et.Prefetch {
        const impl_pool: ?*engram_store.ReadPool = if (pool) |p| @ptrCast(@alignCast(p)) else null;
        const impl_tables: []const *const engram.Table = @ptrCast(tables);
        return @ptrCast(try engram.Prefetch.startPriority(impl_pool, gpa, impl_tables, specs, nc, span));
    }
    pub fn prefetch_startLayerMajor(pool: ?*st.ReadPool, gpa: std.mem.Allocator, tables: []const *const et.Table, specs: []const et.Prefetch.Spec, nc: usize, span: usize, priority: bool) anyerror!*et.Prefetch {
        const impl_pool: ?*engram_store.ReadPool = if (pool) |p| @ptrCast(@alignCast(p)) else null;
        const impl_tables: []const *const engram.Table = @ptrCast(tables);
        return @ptrCast(try engram.Prefetch.startLayerMajor(impl_pool, gpa, impl_tables, specs, nc, span, priority));
    }
    pub fn prefetch_startSharded(pool: ?*st.ReadPool, gpa: std.mem.Allocator, tables: []const *const et.Table, specs: []const et.Prefetch.Spec, nc: usize, span: usize, ex: et.ShardExchange) anyerror!*et.Prefetch {
        const impl_pool: ?*engram_store.ReadPool = if (pool) |p| @ptrCast(@alignCast(p)) else null;
        const impl_tables: []const *const engram.Table = @ptrCast(tables);
        return @ptrCast(try engram.Prefetch.startSharded(impl_pool, gpa, impl_tables, specs, nc, span, ex));
    }
    pub fn prefetch_covers(self: *const et.Prefetch, at: usize, len: usize) bool {
        const impl: *const engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.covers(at, len);
    }
    pub fn prefetch_matches(self: *const et.Prefetch, at: usize, ids: []const u32) bool {
        const impl: *const engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.matches(at, ids);
    }
    pub fn prefetch_matchesSpan(self: *const et.Prefetch, at: usize, ids: []const u32, span: usize) bool {
        const impl: *const engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.matchesSpan(at, ids, span);
    }
    pub fn prefetch_finished(self: *const et.Prefetch) bool {
        const impl: *const engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.finished();
    }
    pub fn prefetch_isSharded(self: *const et.Prefetch) bool {
        const impl: *const engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.isSharded();
    }
    pub fn prefetch_spanLen(self: *const et.Prefetch) usize {
        const impl: *const engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.spanLen();
    }
    pub fn prefetch_isReady(self: *const et.Prefetch, at: usize, layer: usize, k: usize) bool {
        const impl: *const engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.isReady(at, layer, k);
    }
    pub fn prefetch_take(self: *et.Prefetch, at: usize, layer: usize, k: usize) anyerror!et.Table.Raw {
        const impl: *engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.take(at, layer, k);
    }
    pub fn prefetch_exchangeChunk(self: *et.Prefetch, at: usize) anyerror!void {
        const impl: *engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.exchangeChunk(at);
    }
    pub fn prefetch_exchangeSharded(self: *et.Prefetch, at: usize, layer: usize, k: usize) anyerror!et.Table.Raw {
        const impl: *engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.exchangeSharded(at, layer, k);
    }
    pub fn prefetch_exchangeInput(self: *et.Prefetch, at: usize, layer: usize, k: usize) anyerror!et.Table.Input {
        const impl: *engram.Prefetch = @ptrCast(@alignCast(self));
        return impl.exchangeInput(at, layer, k);
    }
    pub fn prefetch_finish(self: *et.Prefetch) void {
        const impl: *engram.Prefetch = @ptrCast(@alignCast(self));
        impl.finish();
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(store_call.Sigs, store_fns);
    unit_call.exportAll("sushi_engram_store_", store_fns);
    unit_call.verifySigs(engram_call.Sigs, engram_fns);
    unit_call.exportAll("sushi_engram_", engram_fns);
}
