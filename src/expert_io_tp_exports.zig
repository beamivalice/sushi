//! C-ABI export implementations and comptime layout assertions for `expert_io_tp.o`.
const std = @import("std");
const unit_call = @import("unit_call.zig");
const call_mod = @import("expert_io_tp_call.zig");
const tensor_types = @import("tensor/types.zig");
const slice_plan = @import("tp/slice_plan.zig");
const rpc_types = @import("tp/rpc_types.zig");
const expert_geometry = @import("expert_geometry.zig");
const expert_usage = @import("expert_usage.zig");
const prefetch_plan = @import("prefetch_plan.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const arch_meta = @import("arch/meta.zig");
const sushi_trellis = @import("sushi_trellis");

const tp = @import("tp.zig");
const tp_types = @import("tp_types.zig");
const expert_io = @import("expert_io.zig");
const expert_io_types = @import("expert_io_types.zig");
const expert_store = @import("expert_store.zig");
const expert_store_types = @import("expert_store_types.zig");
const expert_plan = @import("expert_plan.zig");
const expert_plan_types = @import("expert_plan_types.zig");
const expert_stream = @import("expert_stream.zig");
const expert_stream_types = @import("expert_stream_types.zig");
const es_cache = @import("expert_stream/cache.zig");
const es_metrics = @import("expert_stream/metrics.zig");
const es_bias_auto = @import("expert_stream/bias_auto.zig");
const es_slabs = @import("expert_stream/slabs.zig");
const es_txn = @import("expert_stream/txn.zig");
const es_prefetch_mod = @import("expert_stream/prefetch.zig");
const es_prefetch_ctl = @import("expert_stream/prefetch_ctl.zig");
const es_spec = @import("expert_stream/spec.zig");
const es_borrow = @import("expert_stream/borrow.zig");
const es_decode_overlap = @import("expert_stream/decode_overlap.zig");
const es_store = @import("expert_stream/store.zig");

const Arr = tensor_types.Array;
const Stream = tensor_types.Stream;
const DType = tensor_types.Dtype;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;

fn assertIdenticalLayout(comptime A: type, comptime B: type) void {
    if (@sizeOf(A) != @sizeOf(B)) @compileError("size mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    if (@alignOf(A) != @alignOf(B)) @compileError("align mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    const ia = @typeInfo(A).@"struct";
    const ib = @typeInfo(B).@"struct";
    if (ia.field_names.len != ib.field_names.len) @compileError("field count mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    inline for (ia.field_names, ia.field_types, ib.field_names, ib.field_types) |a_name, a_type, b_name, b_type| {
        if (!std.mem.eql(u8, a_name, b_name)) @compileError("field name mismatch: " ++ a_name ++ " vs " ++ b_name);
        if (@offsetOf(A, a_name) != @offsetOf(B, b_name)) @compileError("offset mismatch on " ++ @typeName(A) ++ "." ++ a_name);
        if (@sizeOf(a_type) != @sizeOf(b_type)) @compileError("field size mismatch on " ++ @typeName(A) ++ "." ++ a_name);
    }
}

fn assertIdenticalUnionLayout(comptime A: type, comptime B: type) void {
    if (@sizeOf(A) != @sizeOf(B)) @compileError("union size mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    if (@alignOf(A) != @alignOf(B)) @compileError("union align mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
}

comptime {
    assertIdenticalLayout(tp.AsyncSum, tp_types.AsyncSum);
    assertIdenticalLayout(tp.GatheredBytes, tp_types.GatheredBytes);
    assertIdenticalLayout(expert_io.PageSlab, expert_io_types.PageSlab);
    assertIdenticalLayout(expert_io.IoPool, expert_io_types.IoPoolClient);
    assertIdenticalLayout(expert_io.BatchRead, expert_io_types.BatchReadClient);
    assertIdenticalLayout(expert_io.FillSpan, expert_io_types.FillSpan);
    assertIdenticalLayout(expert_io.FillStats, expert_io_types.FillStats);
    assertIdenticalLayout(expert_io.SafetensorsHeader, expert_io_types.SafetensorsHeader);
    assertIdenticalUnionLayout(expert_store.WeightMap, expert_store_types.WeightMap);
    assertIdenticalLayout(expert_store.QuantStore, expert_store_types.QuantStore);
    assertIdenticalLayout(expert_store.Pair1Layer, expert_store_types.Pair1Layer);
    assertIdenticalLayout(expert_store.Mxfp4W12Bill, expert_store_types.Mxfp4W12Bill);
    assertIdenticalLayout(es_store.ExpertStore, expert_store_types.ExpertStore);
    assertIdenticalLayout(expert_plan.CachePlan, expert_plan_types.CachePlan);
    assertIdenticalLayout(expert_plan.ExpertBill, expert_plan_types.ExpertBill);
    assertIdenticalLayout(expert_plan.BudgetLedger, expert_plan_types.BudgetLedger);
    assertIdenticalLayout(es_metrics.RouteDetail, expert_stream_types.RouteDetailClient);
    assertIdenticalLayout(es_metrics.RouteClass, expert_stream_types.RouteClass);
    assertIdenticalLayout(es_metrics.Breakdown, expert_stream_types.BreakdownClient);
    assertIdenticalLayout(es_metrics.LayerStats, expert_stream_types.LayerStatsClient);
    assertIdenticalLayout(es_metrics.Clock, expert_stream_types.ClockClient);
    assertIdenticalLayout(es_cache.Binding, expert_stream_types.Binding);
    assertIdenticalLayout(es_cache.GroupResolution, expert_stream_types.GroupResolution);
    assertIdenticalLayout(es_cache.CacheSnapshot, expert_stream_types.CacheSnapshot);
    assertIdenticalLayout(es_cache.AgedSlot, expert_stream_types.AgedSlot);
    assertIdenticalUnionLayout(es_cache.CacheUndo, expert_stream_types.CacheUndo);
    assertIdenticalLayout(es_cache.RouteScratch, expert_stream_types.RouteScratchClient);
    assertIdenticalLayout(es_cache.GroupCache, expert_stream_types.GroupCacheClient);
    if (@sizeOf(es_cache.EvictionPolicy) != @sizeOf(expert_stream_types.EvictionPolicyClient) or
        @backingInt(es_cache.EvictionPolicy.lru) != @backingInt(expert_stream_types.EvictionPolicyClient.lru) or
        @backingInt(es_cache.EvictionPolicy.slru) != @backingInt(expert_stream_types.EvictionPolicyClient.slru))
    {
        @compileError("EvictionPolicy ABI mismatch between cache.zig and expert_stream_types.zig");
    }
    assertIdenticalLayout(es_bias_auto.Calibrator, expert_stream_types.bias_auto.CalibratorClient);
    assertIdenticalLayout(es_bias_auto.Adaptive, expert_stream_types.bias_auto.AdaptiveClient);
    assertIdenticalLayout(es_slabs.SlabOperand, expert_stream_types.SlabOperand);
    assertIdenticalLayout(es_slabs.HeldLease, expert_stream_types.HeldLease);
    assertIdenticalLayout(es_slabs.ScaleRead, expert_stream_types.ScaleRead);
    assertIdenticalLayout(es_slabs.KeptScales, expert_stream_types.KeptScales);
    assertIdenticalLayout(es_slabs.GroupedLayer, expert_stream_types.GroupedLayerClient);
    assertIdenticalLayout(es_slabs.LayerState, expert_stream_types.LayerStateClient);
    assertIdenticalLayout(es_txn.FillScratch, expert_stream_types.FillScratch);
    assertIdenticalLayout(es_txn.FillTxn, expert_stream_types.FillTxn);
    assertIdenticalLayout(es_prefetch_mod.ProbeReading, expert_stream_types.ProbeReadingClient);
    assertIdenticalLayout(es_prefetch_mod.AsyncTask, expert_stream_types.AsyncTaskClient);
    assertIdenticalLayout(es_prefetch_mod.VisitSpecCache, expert_stream_types.VisitSpecCache);
    assertIdenticalUnionLayout(es_prefetch_ctl.BiasSource, expert_stream_types.BiasSourceClient);
    assertIdenticalLayout(es_spec.SpecRoute, expert_stream_types.SpecRouteClient);
    assertIdenticalLayout(es_spec.GroupedSpec, expert_stream_types.GroupedSpecClient);
    assertIdenticalLayout(es_spec.LayerPools, expert_stream_types.LayerPoolsClient);
    assertIdenticalLayout(es_spec.ResidentRoute, expert_stream_types.ResidentRouteClient);
    assertIdenticalLayout(es_borrow.AliasPlan, expert_stream_types.AliasPlanClient);
    assertIdenticalLayout(es_decode_overlap.DecodeOverlap, expert_stream_types.DecodeOverlapClient);
    assertIdenticalLayout(expert_stream.Options, expert_stream_types.OptionsClient);
    assertIdenticalLayout(expert_stream.Prepared, expert_stream_types.PreparedClient);
    assertIdenticalLayout(expert_stream.Engine, expert_stream_types.EngineClient);
}

inline fn asEng(raw: *anyopaque) *expert_stream.Engine {
    return @ptrCast(@alignCast(raw));
}
inline fn asEngConst(raw: *const anyopaque) *const expert_stream.Engine {
    return @ptrCast(@alignCast(raw));
}
inline fn asPrep(raw: *anyopaque) *expert_stream.Prepared {
    return @ptrCast(@alignCast(raw));
}

pub const Impl = struct {
    // ── TP runtime ─────────────────────────────────────────────────────────
    pub fn tp_logOverlapStats(rows: usize) void {
        tp.logOverlapStats(rows);
    }

    pub fn tp_setConfig(allocator: std.mem.Allocator, rank: ?u32, world_size: ?u32, coordinator: ?[]const u8, ibv_devices: ?[]const u8, config_digest: [16]u8) anyerror!void {
        return tp.setConfig(allocator, .{ .rank = rank, .world_size = world_size, .coordinator = coordinator, .ibv_devices = ibv_devices, .config_digest = config_digest });
    }

    pub fn tp_clearConfig() void {
        tp.clearConfig();
    }

    pub fn tp_validateConfig(rank: ?u32, world_size: ?u32, coordinator: ?[]const u8, ibv_devices: ?[]const u8, config_digest: [16]u8) anyerror!slice_plan.RankSize {
        return tp.validateConfig(.{ .rank = rank, .world_size = world_size, .coordinator = coordinator, .ibv_devices = ibv_devices, .config_digest = config_digest });
    }

    pub fn tp_firstLostErrorName() ?[]const u8 {
        return tp.firstLostErrorName();
    }

    pub fn tp_markLostWithName(err_name_opt: ?[]const u8, context: []const u8) void {
        tp.markLostWithName(err_name_opt, context);
    }

    pub fn tp_init(allocator: std.mem.Allocator) anyerror!void {
        return tp.init(allocator);
    }

    pub fn tp_form(allocator: std.mem.Allocator, rank: u32, world_size: u32, coordinator: []const u8, ibv_devices: []const u8, config_digest: [16]u8, deadline_ms: i64, listening_ctx: ?*anyopaque, listening_fn: ?*const fn (*anyopaque) callconv(.c) void) anyerror!void {
        const listening: ?tp.jaccl.Listening = if (listening_ctx != null and listening_fn != null)
            .{ .ctx = listening_ctx.?, .ready = listening_fn.? }
        else
            null;
        return tp.form(allocator, .{
            .rank = rank,
            .world_size = world_size,
            .coordinator = coordinator,
            .ibv_devices = ibv_devices,
            .config_digest = config_digest,
            .deadline_ms = deadline_ms,
            .listening = listening,
        });
    }

    pub fn tp_release() anyerror!void {
        return tp.release();
    }

    pub fn tp_cancelLink() void {
        tp.cancelLink();
    }

    pub fn tp_cancelForShutdown() void {
        tp.cancelForShutdown();
    }

    pub fn tp_deinit() void {
        tp.deinit();
    }

    pub fn tp_checkIdleLinkHealth() bool {
        return tp.checkIdleLinkHealth();
    }

    pub fn tp_reconnect(allocator: std.mem.Allocator, window_ms: u64, hold_health: bool) anyerror!void {
        return if (hold_health) tp.reconnectHoldingHealth(allocator, window_ms) else tp.reconnect(allocator, window_ms);
    }

    pub fn tp_setCollectiveTimeoutNs(ns: u64, cap_only: bool) u64 {
        return tp.setCollectiveTimeoutNs(ns, cap_only);
    }

    pub fn tp_waitWorkerIdle() anyerror!void {
        return tp.waitWorkerIdle();
    }

    pub fn tp_execCollective(op_raw: u8, xc: Arr, force_commit: bool, esz: u32, out_h: *anyopaque) anyerror!void {
        const dst: *tp.AsyncSum = @ptrCast(@alignCast(out_h));
        return tp.execCollectiveAbi(op_raw, xc, force_commit, esz, dst);
    }

    pub fn tp_waitAsyncSum(h: *anyopaque) anyerror!void {
        const ptr: *tp.AsyncSum = @ptrCast(@alignCast(h));
        return tp.waitAsyncSum(ptr);
    }

    pub fn tp_asyncSumDeinit(h: *anyopaque) void {
        const ptr: *tp.AsyncSum = @ptrCast(@alignCast(h));
        ptr.deinit();
    }

    pub fn tp_allGatherBytes(gpa: std.mem.Allocator, local: []const u8, max_peer_bytes: usize, out_gathered: *anyopaque) anyerror!void {
        const dst: *tp.GatheredBytes = @ptrCast(@alignCast(out_gathered));
        dst.* = try tp.allGatherBytes(gpa, local, max_peer_bytes);
    }

    pub fn tp_bcastBytes(buf: []u8) anyerror!void {
        return tp.bcastBytes(buf);
    }

    pub fn tp_barrier() anyerror!void {
        return tp.barrier();
    }

    pub fn tp_minU32(val: u32) anyerror!u32 {
        return tp.minU32(val);
    }

    pub fn tp_minUsize(val: usize) anyerror!usize {
        return tp.minUsize(val);
    }

    pub fn tp_queue(kind: rpc_types.Book, args: [4]u32) anyerror!void {
        return tp.queue(kind, args);
    }

    pub fn tp_lead(op: rpc_types.Op, hdr_in: rpc_types.Header, payload: []const u32) anyerror!void {
        return tp.lead(op, hdr_in, payload);
    }

    pub fn tp_abortWarm() void {
        tp.abortWarm();
    }

    pub fn tp_follow(allocator: std.mem.Allocator, out_body: *std.ArrayList(u32)) anyerror!rpc_types.Header {
        return tp.follow(allocator, out_body);
    }

    pub fn tp_runFollower(allocator: std.mem.Allocator, fc: *const rpc_types.FollowerContract, stop_on_warm: bool) anyerror!void {
        return tp.runFollower(allocator, fc.*, stop_on_warm);
    }

    pub fn tp_runCoolerFollower(allocator: std.mem.Allocator, ctx: *anyopaque, ops: *const rpc_types.CoolerFollowerOps, stop_on_warm: bool) anyerror!void {
        return tp.runCoolerFollower(allocator, ctx, ops.*, stop_on_warm);
    }

    pub fn tp_leaderPrefill(opts: *const rpc_types.PrefillOpts, payload: []const u32) anyerror!void {
        return tp.leader_gateway.live().prefill(opts.*, payload);
    }

    pub fn tp_leaderVerify(rid: rpc_types.TpReqId, ids: []const u32, flags: u32) anyerror!void {
        return tp.leader_gateway.live().verify(rid, ids, flags);
    }

    pub fn tp_leaderForwardRows(count: u32, flags: u32, payload: []const u32) anyerror!void {
        return tp.leader_gateway.live().forwardRows(count, flags, payload);
    }

    pub fn tp_leaderForwardRowsSegs(allocator: std.mem.Allocator, segs: []const rpc_types.ForwardRowSeg, flags: u32) anyerror!void {
        return tp.leader_gateway.live().forwardRowsSegs(allocator, segs, flags);
    }

    pub fn tp_leaderBeginGroup(rid: rpc_types.TpReqId, rows: u32, payload: []const u32) anyerror!rpc_types.GroupRoundStamp {
        return tp.leader_gateway.live().beginGroupVerifyRaw(rid, rows, payload);
    }

    pub fn tp_leaderDropGroup(rid: rpc_types.TpReqId) anyerror!void {
        return tp.leader_gateway.live().dropGroup(rid);
    }

    pub fn tp_leaderDropOpenRound() void {
        tp.leader_gateway.live().dropOpenRound();
    }

    pub fn tp_leaderFinishGroup(allocator: std.mem.Allocator, entries: []const rpc_types.FinishGroupEntry, flags: u32) anyerror!void {
        return tp.leader_gateway.live().finishGroup(allocator, entries, flags);
    }

    pub fn tp_leaderFinishGroupWithStamp(allocator: std.mem.Allocator, entries: []const rpc_types.FinishGroupEntry, flags: u32, stamp: rpc_types.GroupRoundStamp) anyerror!void {
        return tp.leader_gateway.live().finishGroupWithStamp(allocator, entries, flags, stamp);
    }

    pub fn tp_leaderDropReq(rid: rpc_types.TpReqId) void {
        tp.leader_gateway.live().dropReq(rid);
    }

    pub fn tp_leaderReserveReq(rid: rpc_types.TpReqId, pos: u32, goal: u32, payload: []const u32) anyerror!void {
        return tp.leader_gateway.live().reserveReq(rid, pos, goal, payload);
    }

    pub fn tp_leaderRestoreState(opts: *const rpc_types.RestoreStateOpts, payload: []const u32) anyerror!void {
        return tp.leader_gateway.live().restoreState(opts.*, payload);
    }

    pub fn tp_leaderEnd(rid: rpc_types.TpReqId, accepted: u32) anyerror!void {
        return tp.leader_gateway.live().end(rid, accepted);
    }

    pub fn tp_leaderWarm(arg: u32) anyerror!void {
        return tp.leader_gateway.live().warm(arg);
    }

    pub fn tp_leaderResetCache() anyerror!void {
        return tp.leader_gateway.live().resetCache();
    }

    pub fn tp_leaderShutdown() anyerror!void {
        return tp.leader_gateway.live().shutdown();
    }

    pub fn tp_leaderSnapRestore(rid: rpc_types.TpReqId, cp_snap: rpc_types.EpochedSnapId, rows_snap: rpc_types.EpochedSnapId) anyerror!void {
        return tp.leader_gateway.live().snapRestore(rid, cp_snap, rows_snap);
    }

    pub fn tp_leaderSnapLean(snap: rpc_types.EpochedSnapId) anyerror!void {
        return tp.leader_gateway.live().snapLean(snap);
    }

    pub fn tp_leaderSnapFree(snap: rpc_types.EpochedSnapId) anyerror!void {
        return tp.leader_gateway.live().snapFree(snap);
    }

    pub fn tp_leaderDraft(rid: rpc_types.TpReqId, rows: u32, flags: u32, strength_bits: u32, payload: []const u32) anyerror!void {
        return tp.leader_gateway.live().draftUnchecked(rid, rows, flags, strength_bits, payload);
    }

    pub fn tp_leaderDraftBatch(count: u32, flags: u32, payload: []const u32) anyerror!void {
        return tp.leader_gateway.live().draftBatchUnchecked(count, flags, payload);
    }

    // ── Expert I/O ─────────────────────────────────────────────────────────
    pub fn eio_applyReadHints(fd: std.c.fd_t, nocache: bool, readahead_off: bool) void {
        expert_io.applyReadHints(fd, .{ .nocache = nocache, .readahead_off = readahead_off });
    }

    pub fn eio_openHinted(path: [:0]const u8, nocache: bool, readahead_off: bool) anyerror!std.c.fd_t {
        return expert_io.openHinted(path, .{ .nocache = nocache, .readahead_off = readahead_off });
    }

    pub fn eio_openFailureLine(buf: []u8, path: [:0]const u8, e: std.posix.E) []const u8 {
        return expert_io.openFailureLine(buf, path, e);
    }

    pub fn eio_retryUnpinned() void {
        expert_io.retryUnpinned();
    }

    pub fn eio_processDiskBytesRead() u64 {
        return expert_io.processDiskBytesRead();
    }

    pub fn eio_pageSlabCreate(allocator: std.mem.Allocator, len: usize) anyerror!*anyopaque {
        return @ptrCast(try expert_io.PageSlab.create(allocator, len));
    }

    pub fn eio_pageSlabDestroy(slab: *anyopaque) void {
        const ptr: *expert_io.PageSlab = @ptrCast(@alignCast(slab));
        ptr.destroy();
    }

    pub fn eio_ioPoolInit(allocator: std.mem.Allocator, workers_in: usize, chunk_bytes: usize, out_pool: *anyopaque) void {
        const dst: *expert_io.IoPool = @ptrCast(@alignCast(out_pool));
        dst.* = expert_io.IoPool.initWithChunk(allocator, workers_in, chunk_bytes);
    }

    pub fn eio_ioPoolDeinit(pool: *anyopaque) void {
        const ptr: *expert_io.IoPool = @ptrCast(@alignCast(pool));
        ptr.deinit();
    }

    pub fn eio_ioPoolReadBatch(pool: *anyopaque, reads_ptr: *const anyopaque, count: usize) anyerror!void {
        const ptr: *expert_io.IoPool = @ptrCast(@alignCast(pool));
        const items: [*]const expert_io.ReadOp = @ptrCast(@alignCast(reads_ptr));
        return ptr.readBatch(items[0..count]);
    }

    pub fn eio_ioPoolReadOne(pool: *anyopaque, fd: std.c.fd_t, dst: []u8, offset: u64) anyerror!void {
        const ptr: *expert_io.IoPool = @ptrCast(@alignCast(pool));
        return ptr.readOne(fd, dst, offset);
    }

    pub fn eio_safetensorsHeaderRead(allocator: std.mem.Allocator, fd: std.c.fd_t, out_hdr: *anyopaque) anyerror!void {
        const dst: *expert_io.SafetensorsHeader = @ptrCast(@alignCast(out_hdr));
        dst.* = try expert_io.SafetensorsHeader.read(allocator, fd);
    }

    // ── Expert Store ───────────────────────────────────────────────────────
    pub fn estore_isExpertStreamingArch(model_type: []const u8) bool {
        return expert_store.isExpertStreamingArch(model_type);
    }

    pub fn estore_rateGroupMetaBytes(key: []const u8, experts: u64) u64 {
        return expert_store.rateGroupMetaBytes(key, experts);
    }

    pub fn estore_tensorKey(buf: []u8, layer: u16, c: sushi_trellis.pack.Component) anyerror![]const u8 {
        return expert_store.tensorKey(buf, layer, c);
    }

    pub fn estore_fusedTensorKey(buf: []u8, layer: u16, down: bool) anyerror![]const u8 {
        return expert_store.fusedTensorKey(buf, layer, down);
    }

    pub fn estore_bf16IndividualTensorKey(buf: []u8, layer: u16, expert: u16, p: sushi_trellis.pack.Projection) anyerror![]const u8 {
        return expert_store.bf16IndividualTensorKey(buf, layer, expert, p);
    }

    pub fn estore_streamingLayoutOfCatalogRange(catalog: *const CheckpointCatalog, model_type: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) anyerror!expert_geometry.Layout {
        return expert_store.streamingLayoutOfCatalogRange(catalog, model_type, layers, first_moe_layer, last_moe_layer);
    }

    pub fn estore_streamingLayoutOfDir(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16, first_moe_layer: u16) anyerror!expert_geometry.Layout {
        return expert_store.streamingLayoutOfDir(allocator, io, model_type, model_dir, layers, first_moe_layer);
    }

    pub fn estore_streamingLayoutOfDirRange(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) anyerror!expert_geometry.Layout {
        return expert_store.streamingLayoutOfDirRange(allocator, io, model_type, model_dir, layers, first_moe_layer, last_moe_layer);
    }

    pub fn estore_loadDrop(allocator: std.mem.Allocator, model_dir: []const u8, geometry: expert_geometry.Geometry, layout: expert_geometry.Layout, req: expert_usage.Request) anyerror!expert_usage.Drop {
        return expert_store.loadDrop(allocator, model_dir, geometry, layout, req);
    }

    pub fn estore_loadDropFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: expert_geometry.Geometry, layout: expert_geometry.Layout, req: expert_usage.Request) anyerror!expert_usage.Drop {
        return expert_store.loadDropFromCatalog(allocator, catalog, geometry, layout, req);
    }

    pub fn estore_layoutOfWeightMapForSource(source: arch_meta.ExpertSource, map_ptr: *const anyopaque, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) ?expert_geometry.Layout {
        const map: *const expert_store.WeightMap = @ptrCast(@alignCast(map_ptr));
        return expert_store.layoutOfWeightMapForSource(source, map.*, layers, first_moe_layer, last_moe_layer);
    }

    pub fn estore_layoutFromIndexJsonWithFirstMoe(allocator: std.mem.Allocator, model_type: []const u8, raw: []const u8, layers: u16, first_moe_layer: u16) ?expert_geometry.Layout {
        return expert_store.layoutFromIndexJsonWithFirstMoe(allocator, model_type, raw, layers, first_moe_layer);
    }

    pub fn estore_layoutFromIndexJsonRange(allocator: std.mem.Allocator, model_type: []const u8, raw: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) ?expert_geometry.Layout {
        return expert_store.layoutFromIndexJsonRange(allocator, model_type, raw, layers, first_moe_layer, last_moe_layer);
    }

    pub fn estore_layoutOfCatalogRange(catalog: *const CheckpointCatalog, model_type: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) ?expert_geometry.Layout {
        return expert_store.layoutOfCatalogRange(catalog, model_type, layers, first_moe_layer, last_moe_layer);
    }

    pub fn estore_layoutOfDirWithFirstMoe(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16, first_moe_layer: u16) ?expert_geometry.Layout {
        return expert_store.layoutOfDirWithFirstMoe(allocator, io, model_type, model_dir, layers, first_moe_layer);
    }

    pub fn estore_layoutOfDirRange(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16, first_moe_layer: u16, last_moe_layer: ?u16) ?expert_geometry.Layout {
        return expert_store.layoutOfDirRange(allocator, io, model_type, model_dir, layers, first_moe_layer, last_moe_layer);
    }

    pub fn estore_layoutOfDir(allocator: std.mem.Allocator, io: std.Io, model_type: []const u8, model_dir: []const u8, layers: u16) ?expert_geometry.Layout {
        return expert_store.layoutOfDir(allocator, io, model_type, model_dir, layers);
    }

    pub fn estore_hasGroupedTrellisIndex(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) bool {
        return expert_store.hasGroupedTrellisIndex(allocator, io, model_dir);
    }

    pub fn estore_isRoutedExpertKey(layout: expert_geometry.Layout, key: []const u8) bool {
        return expert_store.isRoutedExpertKey(layout, key);
    }

    pub fn estore_mxfp4RaggedResidentBytes(catalog: *const CheckpointCatalog, entry: *const catalog_mod.TensorEntry) u64 {
        return expert_store.mxfp4RaggedResidentBytes(catalog, entry);
    }

    pub fn estore_mxfp4RaggedResidentBytesRange(catalog: *const CheckpointCatalog, entry: *const catalog_mod.TensorEntry, range: ?expert_geometry.TpExpertRange) u64 {
        return expert_store.mxfp4RaggedResidentBytesRange(catalog, entry, range);
    }

    pub fn estore_mxfp4W12BillFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: expert_geometry.Geometry, layout: expert_geometry.Layout, out_bill: *anyopaque) anyerror!void {
        const dst: *expert_store.Mxfp4W12Bill = @ptrCast(@alignCast(out_bill));
        dst.* = try expert_store.mxfp4W12BillFromCatalog(allocator, catalog, geometry, layout);
    }

    pub fn estore_pair1Layer(catalog: *const CheckpointCatalog, meta: *const catalog_mod.TensorEntry, experts: u32, out_bank: *anyopaque) anyerror!void {
        const dst: *expert_store.Pair1Layer = @ptrCast(@alignCast(out_bank));
        dst.* = try expert_store.pair1Layer(catalog, meta, experts);
    }

    pub fn estore_pair1LayerRange(catalog: *const CheckpointCatalog, meta: *const catalog_mod.TensorEntry, experts: u32, range: ?expert_geometry.TpExpertRange, out_bank: *anyopaque) anyerror!void {
        const dst: *expert_store.Pair1Layer = @ptrCast(@alignCast(out_bank));
        dst.* = try expert_store.pair1LayerRange(catalog, meta, experts, range);
    }

    pub fn estore_writeTinyMxfp4IndividualCheckpoint(allocator: std.mem.Allocator, dir: std.Io.Dir, experts: u16, hidden: u32, inter: u32) anyerror![]u8 {
        return expert_store.writeTinyMxfp4IndividualCheckpoint(allocator, dir, experts, hidden, inter);
    }

    pub fn estore_expertStoreOpen(allocator: std.mem.Allocator, model_dir: []const u8, geometry: expert_geometry.Geometry, out_store: *anyopaque) anyerror!void {
        const dst: *es_store.ExpertStore = @ptrCast(@alignCast(out_store));
        dst.* = try es_store.ExpertStore.open(allocator, model_dir, geometry);
    }

    pub fn estore_expertStoreDeinit(store_ptr: *anyopaque) void {
        const ptr: *es_store.ExpertStore = @ptrCast(@alignCast(store_ptr));
        ptr.deinit();
    }

    pub fn estore_quantStoreOpenForLayout(allocator: std.mem.Allocator, model_dir: []const u8, geometry: expert_geometry.Geometry, layout: expert_geometry.Layout, out_qs: *anyopaque) anyerror!void {
        const dst: *expert_store.QuantStore = @ptrCast(@alignCast(out_qs));
        dst.* = try expert_store.QuantStore.openForLayout(allocator, model_dir, geometry, layout);
    }

    pub fn estore_quantStoreDeinit(qs_ptr: *anyopaque) void {
        const ptr: *expert_store.QuantStore = @ptrCast(@alignCast(qs_ptr));
        ptr.deinit();
    }

    // ── Expert Plan ────────────────────────────────────────────────────────
    pub fn eplan_expertBillFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: expert_geometry.Geometry, layout: expert_geometry.Layout, out_bill: *anyopaque) anyerror!void {
        const dst: *expert_plan.ExpertBill = @ptrCast(@alignCast(out_bill));
        dst.* = try expert_plan.expertBillFromCatalog(allocator, catalog, geometry, layout);
    }

    pub fn eplan_expertBillFor(allocator: std.mem.Allocator, model_dir: []const u8, geometry: expert_geometry.Geometry, layout: expert_geometry.Layout, out_bill: *anyopaque) anyerror!void {
        const dst: *expert_plan.ExpertBill = @ptrCast(@alignCast(out_bill));
        dst.* = try expert_plan.expertBillFor(allocator, model_dir, geometry, layout);
    }

    pub fn eplan_expertBytesFor(allocator: std.mem.Allocator, model_dir: []const u8, geometry: expert_geometry.Geometry, layout: expert_geometry.Layout) anyerror!u64 {
        return expert_plan.expertBytesFor(allocator, model_dir, geometry, layout);
    }

    pub fn eplan_readWarmUsage(allocator: std.mem.Allocator, model_dir: []const u8, layers: usize, experts: usize, out_usage: *anyopaque) bool {
        const dst: *expert_usage.Usage = @ptrCast(@alignCast(out_usage));
        dst.* = expert_plan.readWarmUsage(allocator, model_dir, layers, experts) orelse return false;
        return true;
    }

    pub fn eplan_substituteMisses(ids: []u16, logits: []const f32, cached: []const bool, tolerance: f32, k: usize, taken: []bool, loading: []bool, starved: []u8) u32 {
        return expert_plan.substituteMisses(ids, logits, cached, tolerance, k, taken, loading, starved);
    }

    // ── Expert Stream Cache / BiasAuto / Prefetch / Slabs / Prepared ───────
    pub fn es_gcInit(allocator: std.mem.Allocator, capacity: u16, expert_count: u16, out_gc: *anyopaque) anyerror!void {
        const dst: *es_cache.GroupCache = @ptrCast(@alignCast(out_gc));
        dst.* = try es_cache.GroupCache.init(allocator, capacity, expert_count);
    }

    pub fn es_gcInitWithPolicy(allocator: std.mem.Allocator, capacity: u16, expert_count: u16, policy_raw: u8, out_gc: *anyopaque) anyerror!void {
        const dst: *es_cache.GroupCache = @ptrCast(@alignCast(out_gc));
        const policy: es_cache.EvictionPolicy = switch (policy_raw) {
            @backingInt(es_cache.EvictionPolicy.lru) => .lru,
            @backingInt(es_cache.EvictionPolicy.slru) => .slru,
            else => .slru,
        };
        dst.* = try es_cache.GroupCache.initWithPolicy(allocator, capacity, expert_count, policy);
    }

    pub fn es_gcDeinit(gc: *anyopaque) void {
        const ptr: *es_cache.GroupCache = @ptrCast(@alignCast(gc));
        ptr.deinit();
    }

    pub fn es_gcReset(gc: *anyopaque) void {
        const ptr: *es_cache.GroupCache = @ptrCast(@alignCast(gc));
        ptr.reset();
    }

    pub fn es_gcResolveInto(gc: *anyopaque, scratch: *anyopaque, experts: []const u16, write_remapped: bool, out_res: *anyopaque) anyerror!void {
        const ptr: *es_cache.GroupCache = @ptrCast(@alignCast(gc));
        const sc: *es_cache.RouteScratch = @ptrCast(@alignCast(scratch));
        const dst: *es_cache.GroupResolution = @ptrCast(@alignCast(out_res));
        dst.* = if (write_remapped)
            try ptr.resolveInto(sc, experts, true)
        else
            try ptr.resolveInto(sc, experts, false);
    }

    pub fn es_gcResolveIntoPinned(gc: *anyopaque, scratch: *anyopaque, experts: []const u16, pinned: []const u16, write_remapped: bool, out_res: *anyopaque) anyerror!void {
        const ptr: *es_cache.GroupCache = @ptrCast(@alignCast(gc));
        const sc: *es_cache.RouteScratch = @ptrCast(@alignCast(scratch));
        const dst: *es_cache.GroupResolution = @ptrCast(@alignCast(out_res));
        dst.* = if (write_remapped)
            try ptr.resolveIntoPinned(sc, experts, pinned, true)
        else
            try ptr.resolveIntoPinned(sc, experts, pinned, false);
    }

    pub fn es_gcMarkReady(gc: *anyopaque, slot: u16) void {
        const ptr: *es_cache.GroupCache = @ptrCast(@alignCast(gc));
        ptr.markReady(slot);
    }

    pub fn es_gcInvalidateUnready(gc: *anyopaque) void {
        const ptr: *es_cache.GroupCache = @ptrCast(@alignCast(gc));
        ptr.invalidateUnready();
    }

    pub fn es_gcTouchHit(gc: *anyopaque, slot: u16) void {
        const ptr: *es_cache.GroupCache = @ptrCast(@alignCast(gc));
        ptr.touchHit(slot);
    }

    pub fn es_gcCachedMask(gc: *const anyopaque, out: []bool) void {
        const ptr: *const es_cache.GroupCache = @ptrCast(@alignCast(gc));
        ptr.cachedMask(out);
    }

    pub fn es_gcCollectReady(gc: *const anyopaque, out: []u16) usize {
        const ptr: *const es_cache.GroupCache = @ptrCast(@alignCast(gc));
        return ptr.collectReady(out).len;
    }

    pub fn es_rsBegin(rs: *anyopaque, allocator: std.mem.Allocator, picks: usize, max_experts: usize) anyerror!void {
        const ptr: *es_cache.RouteScratch = @ptrCast(@alignCast(rs));
        return ptr.begin(allocator, picks, max_experts);
    }

    pub fn es_rsEnd(rs: *anyopaque) void {
        const ptr: *es_cache.RouteScratch = @ptrCast(@alignCast(rs));
        ptr.end();
    }

    pub fn es_rsDeinit(rs: *anyopaque, allocator: std.mem.Allocator) void {
        const ptr: *es_cache.RouteScratch = @ptrCast(@alignCast(rs));
        ptr.deinit(allocator);
    }

    pub fn es_calInit(allocator: std.mem.Allocator, layers: usize, experts: usize) anyerror!*anyopaque {
        return @ptrCast(try es_bias_auto.Calibrator.init(allocator, layers, experts));
    }

    pub fn es_calDeinit(cal: *anyopaque) void {
        const ptr: *es_bias_auto.Calibrator = @ptrCast(@alignCast(cal));
        ptr.deinit();
    }

    pub fn es_calShouldSample(cal: *anyopaque, layer: usize) bool {
        const ptr: *es_bias_auto.Calibrator = @ptrCast(@alignCast(cal));
        return ptr.shouldSample(layer);
    }

    pub fn es_calAddGaps(cal: *anyopaque, layer: usize, values: []const f32, experts: usize) void {
        const ptr: *es_bias_auto.Calibrator = @ptrCast(@alignCast(cal));
        ptr.addGaps(layer, values, experts);
    }

    pub fn es_calComplete(cal: *const anyopaque) bool {
        const ptr: *const es_bias_auto.Calibrator = @ptrCast(@alignCast(cal));
        return ptr.complete();
    }

    pub fn es_calBuildRatios(cal: *anyopaque) anyerror!?[]f32 {
        const ptr: *es_bias_auto.Calibrator = @ptrCast(@alignCast(cal));
        return ptr.buildRatios();
    }

    pub fn es_biasLoadProfile(allocator: std.mem.Allocator, k: u64, layers: usize, experts: usize) ?[]f32 {
        return es_bias_auto.loadProfile(allocator, k, layers, experts);
    }

    pub fn es_biasSaveProfile(profile: []const f32, layers: usize, experts: usize, k: u64) void {
        es_bias_auto.saveProfile(profile, layers, experts, k);
    }

    pub fn es_biasScaleProfile(allocator: std.mem.Allocator, ratios: []const f32, target_mean: f32) anyerror![]f32 {
        return es_bias_auto.scaleProfile(allocator, ratios, target_mean);
    }

    pub fn es_biasScaleProfileInto(out: []f32, ratios: []const f32, target_mean: f32) void {
        es_bias_auto.scaleProfileInto(out, ratios, target_mean);
    }

    pub fn es_rankPicks(score_raw: u8, logits: []const f32, bias: []const f32, penalty: ?[]const f32, out: []u16, best: []f32) void {
        const mode: es_prefetch_mod.PickScore = @fromBackingInt(@intCast(score_raw));
        switch (mode) {
            .sigmoid => es_prefetch_mod.rankPicks(.sigmoid, logits, bias, penalty, out, best),
            .sqrt_softplus => es_prefetch_mod.rankPicks(.sqrt_softplus, logits, bias, penalty, out, best),
        }
    }

    pub fn es_rankPicksBiased(score_raw: u8, logits: []const f32, bias: []const f32, cached_map: ?[]const i32, delta: f32, b0: f32, out: []u16, best: []f32) void {
        const mode: es_prefetch_mod.PickScore = @fromBackingInt(@intCast(score_raw));
        switch (mode) {
            .sigmoid => es_prefetch_mod.rankPicksBiased(.sigmoid, logits, bias, cached_map, delta, b0, out, best),
            .sqrt_softplus => es_prefetch_mod.rankPicksBiased(.sqrt_softplus, logits, bias, cached_map, delta, b0, out, best),
        }
    }

    pub fn es_initPrefetchBiases(gpa: std.mem.Allocator, s: Stream, sources_ptr: *const anyopaque, count: usize, out: []?[]f32) anyerror!void {
        const sources: [*]const es_prefetch_ctl.BiasSource = @ptrCast(@alignCast(sources_ptr));
        return es_prefetch_ctl.initPrefetchBiases(gpa, s, sources[0..count], out);
    }

    pub fn es_initPrefetchBiasesWithAnchors(gpa: std.mem.Allocator, s: Stream, sources_ptr: *const anyopaque, count: usize, out: []?[]f32, out_b0: ?[]f32) anyerror!void {
        const sources: [*]const es_prefetch_ctl.BiasSource = @ptrCast(@alignCast(sources_ptr));
        return es_prefetch_ctl.initPrefetchBiasesWithAnchors(gpa, s, sources[0..count], out, out_b0);
    }

    pub fn es_freePrefetchBiases(gpa: std.mem.Allocator, biases: []?[]f32) void {
        es_prefetch_ctl.freePrefetchBiases(gpa, biases);
    }

    pub fn es_logPrefetchOn(tag: []const u8, pct: u8, auto: bool, probe_ptr: *const anyopaque, lead_rows: ?u8) void {
        const probe: *const es_prefetch_mod.ProbeReading = @ptrCast(@alignCast(probe_ptr));
        es_prefetch_ctl.logPrefetchOn(tag, pct, auto, probe.*, lead_rows);
    }

    pub fn es_layerRefreshSpec(layer_ptr: *anyopaque, allocator: std.mem.Allocator, s: Stream, cache_bias: f32) anyerror!void {
        const layer: *es_slabs.LayerState = @ptrCast(@alignCast(layer_ptr));
        return layer.refreshSpec(allocator, s, cache_bias);
    }

    pub fn es_preparedDeinit(p: *anyopaque) void {
        asPrep(p).deinit();
    }

    pub fn es_preparedDeinitImmediate(p: *anyopaque) void {
        asPrep(p).deinitImmediate();
    }

    pub fn es_preparedFreeRemapped(p: *anyopaque) void {
        asPrep(p).freeRemapped();
    }

    pub fn es_decodeOverlapDeinit(ov_ptr: *anyopaque) void {
        const ov: *es_decode_overlap.DecodeOverlap = @ptrCast(@alignCast(ov_ptr));
        ov.deinit();
    }

    // ── Expert Stream Engine ───────────────────────────────────────────────
    pub fn es_initWithOptions(allocator: std.mem.Allocator, model_dir: []const u8, geometry: expert_geometry.Geometry, requested_bytes: u64, s: Stream, opts_ptr: *const anyopaque, out_eng: *anyopaque) anyerror!void {
        const opts: *const expert_stream.Options = @ptrCast(@alignCast(opts_ptr));
        asEng(out_eng).* = try expert_stream.Engine.initWithOptions(allocator, model_dir, geometry, requested_bytes, s, opts.*);
    }

    pub fn es_deinit(eng: *anyopaque) void {
        asEng(eng).deinit();
    }

    pub fn es_acquireAliasLease(eng: *anyopaque) anyerror!void {
        return asEng(eng).acquireAliasLease();
    }

    pub fn es_aliasPlan(eng: *const anyopaque, borrow_from: u16, budget: ?u64, out: *anyopaque) void {
        const dst: *es_borrow.AliasPlan = @ptrCast(@alignCast(out));
        dst.* = asEngConst(eng).aliasPlan(borrow_from, budget);
    }

    pub fn es_allResident(eng: *const anyopaque) bool {
        return asEngConst(eng).allResident();
    }

    pub fn es_applyBiasAuto(eng: *anyopaque) void {
        asEng(eng).applyBiasAuto();
    }

    pub fn es_awaitAsyncResidentLoad(eng: *anyopaque) anyerror!void {
        return asEng(eng).awaitAsyncResidentLoad();
    }

    pub fn es_awaitAsyncWarmCache(eng: *anyopaque) anyerror!void {
        return asEng(eng).awaitAsyncWarmCache();
    }

    pub fn es_beginDecodeOverlap(eng: *anyopaque, layer_index: u16, occurrences: []const u16, out: *anyopaque) anyerror!bool {
        const dst: *es_decode_overlap.DecodeOverlap = @ptrCast(@alignCast(out));
        dst.* = (try asEng(eng).beginDecodeOverlap(layer_index, occurrences)) orelse return false;
        return true;
    }

    pub fn es_beginForward(eng: *anyopaque) void {
        asEng(eng).beginForward();
    }

    pub fn es_biasAutoActive(eng: *anyopaque, layer: usize) bool {
        return asEng(eng).biasAutoActive(layer);
    }

    pub fn es_biasAutoSample(eng: *anyopaque, layer: usize, values: []const f32, experts: usize) void {
        asEng(eng).biasAutoSample(layer, values, experts);
    }

    pub fn es_biasAutoSampleDelta(eng: *anyopaque, layer: usize, scores: []const f32, bias: ?[]const f32, b0: f32, experts: usize) void {
        asEng(eng).biasAutoSampleDelta(layer, scores, bias, b0, experts);
    }

    pub fn es_reconfigureCacheBias(eng: *anyopaque, opts_ptr: *const anyopaque) anyerror!void {
        const opts: *const expert_stream.BiasReconfigureOptions = @ptrCast(@alignCast(opts_ptr));
        return asEng(eng).reconfigureCacheBias(opts.*);
    }

    pub fn es_borrowLayer(eng: *anyopaque, li: u16) anyerror!u64 {
        return asEng(eng).borrowLayer(li);
    }

    pub fn es_breakdown(eng: *const anyopaque, out: *anyopaque) void {
        const dst: *es_metrics.Breakdown = @ptrCast(@alignCast(out));
        dst.* = asEngConst(eng).breakdown();
    }

    pub fn es_cacheMapHost(eng: *anyopaque, layer_index: u16) anyerror!?[]const i32 {
        return asEng(eng).cacheMapHost(layer_index);
    }

    pub fn es_fillPackedBiasHost(eng: *anyopaque, layer_index: u16, base_bias: []const f32, b0: f32, out_packed: []f32) anyerror!bool {
        return asEng(eng).fillPackedBiasHost(layer_index, base_bias, b0, out_packed);
    }

    pub fn es_cachePenalty(eng: *anyopaque, layer_index: u16) anyerror!?Arr {
        return asEng(eng).cachePenalty(layer_index);
    }

    pub fn es_cachePenaltyHost(eng: *anyopaque, layer_index: u16, out: []f32) anyerror!bool {
        return asEng(eng).cachePenaltyHost(layer_index, out);
    }

    pub fn es_canBulkFillGrouped(eng: *const anyopaque) bool {
        return asEngConst(eng).canBulkFillGrouped();
    }

    pub fn es_canDecodeOverlap(eng: *const anyopaque, layer_index: u16) bool {
        return asEngConst(eng).canDecodeOverlap(layer_index);
    }

    pub fn es_canPrefetch(eng: *const anyopaque, layer: u16) bool {
        return asEngConst(eng).canPrefetch(layer);
    }

    pub fn es_cancelPrefillSplit(eng: *anyopaque) void {
        asEng(eng).cancelPrefillSplit();
    }

    pub fn es_drainPendingReaders(eng: *anyopaque) void {
        asEng(eng).drainPendingReaders();
    }

    pub fn es_dropMask(eng: *anyopaque, layer: u16, dtype: DType) anyerror!?Arr {
        return asEng(eng).dropMask(layer, dtype);
    }

    pub fn es_fillStaged(eng: *anyopaque, p: *anyopaque, ctx: *anyopaque, ready: call_mod.StagedReadyAbiFn) anyerror!void {
        const Wrap = struct {
            ctx: *anyopaque,
            ready: call_mod.StagedReadyAbiFn,
            fn cb(raw: *anyopaque, group: usize) anyerror!void {
                const w: *@This() = @ptrCast(@alignCast(raw));
                return w.ready(w.ctx, group).unwrap();
            }
        };
        var wrap = Wrap{ .ctx = ctx, .ready = ready };
        return asEng(eng).fillStaged(asPrep(p), @ptrCast(&wrap), &Wrap.cb);
    }

    pub fn es_fillStats(eng: *const anyopaque, out: *anyopaque) void {
        const dst: *expert_io.FillStats = @ptrCast(@alignCast(out));
        dst.* = asEngConst(eng).fillStats();
    }

    pub fn es_finishDecodeOverlap(eng: *anyopaque, ov_ptr: *anyopaque, out_p: *anyopaque) anyerror!void {
        const ov: *es_decode_overlap.DecodeOverlap = @ptrCast(@alignCast(ov_ptr));
        asPrep(out_p).* = try asEng(eng).finishDecodeOverlap(ov);
    }

    pub fn es_finishForward(eng: *anyopaque, rows: usize) void {
        asEng(eng).finishForward(rows);
    }

    pub fn es_finishPrefillSplit(eng: *anyopaque, occurrences: []const u16, out_p: *anyopaque) anyerror!void {
        asPrep(out_p).* = try asEng(eng).finishPrefillSplit(occurrences);
    }

    pub fn es_finishPrefillSplitOn(eng: *anyopaque, occurrences: []const u16, s: Stream, out_p: *anyopaque) anyerror!void {
        asPrep(out_p).* = try asEng(eng).finishPrefillSplitOn(occurrences, s);
    }

    pub fn es_fixSpecMaps(eng: *anyopaque) anyerror!void {
        return asEng(eng).fixSpecMaps();
    }

    pub fn es_healReleased(eng: *anyopaque) anyerror!void {
        return asEng(eng).healReleased();
    }

    pub fn es_installAliasedLayers(eng: *anyopaque, borrow_from: u16, tail: []align(std.heap.page_size_max) u8) anyerror!usize {
        return asEng(eng).installAliasedLayers(borrow_from, tail);
    }

    pub fn es_isBorrowed(eng: *const anyopaque, li: u16) bool {
        return asEngConst(eng).isBorrowed(li);
    }

    pub fn es_isDropped(eng: *const anyopaque, layer: u16, expert: u16) bool {
        return asEngConst(eng).isDropped(layer, expert);
    }

    pub fn es_issueRankedPrefetch(eng: *anyopaque, mode_raw: u8, s: Stream, pred_layer: usize, pred_logits: Arr, bias: []const f32, top_k: usize, prefetch_n: u8, prefetch_m: u8) void {
        const mode: es_prefetch_mod.PickScore = @fromBackingInt(@intCast(mode_raw));
        switch (mode) {
            .sigmoid => asEng(eng).issueRankedPrefetch(.sigmoid, s, pred_layer, pred_logits, bias, top_k, prefetch_n, prefetch_m),
            .sqrt_softplus => asEng(eng).issueRankedPrefetch(.sqrt_softplus, s, pred_layer, pred_logits, bias, top_k, prefetch_n, prefetch_m),
        }
    }

    pub fn es_keepScales(eng: *anyopaque) anyerror!void {
        return asEng(eng).keepScales();
    }

    pub fn es_layerBias(eng: *const anyopaque, layer_index: usize) f32 {
        return asEngConst(eng).layerBias(layer_index);
    }

    pub fn es_layerDelta(eng: *const anyopaque, layer_index: usize) f32 {
        return asEngConst(eng).layerDelta(layer_index);
    }

    pub fn es_layerPools(eng: *const anyopaque, layer_index: u16, out: *anyopaque) void {
        const dst: *es_spec.LayerPools = @ptrCast(@alignCast(out));
        dst.* = asEngConst(eng).layerPools(layer_index);
    }

    pub fn es_layerResident(eng: *const anyopaque, li: u16) bool {
        return asEngConst(eng).layerResident(li);
    }

    pub fn es_lentBytes(eng: *const anyopaque, li: u16) u64 {
        return asEngConst(eng).lentBytes(li);
    }

    pub fn es_noteExpertCompute(eng: *anyopaque, layer: u16, nanoseconds: u64) void {
        asEng(eng).noteExpertCompute(layer, nanoseconds);
    }

    pub fn es_noteRoute(eng: *anyopaque, layer: u16, full_attn: bool, detail_ptr: *const anyopaque) void {
        const detail: *const es_metrics.RouteDetail = @ptrCast(@alignCast(detail_ptr));
        asEng(eng).noteRoute(layer, full_attn, detail.*);
    }

    pub fn es_pendingReaders(eng: *const anyopaque) usize {
        return asEngConst(eng).pendingReaders();
    }

    pub fn es_pickState(eng: *anyopaque, layer: u16, cached_out: []bool) ?[]u8 {
        return asEng(eng).pickState(layer, cached_out);
    }

    pub fn es_poolBytes(eng: *const anyopaque, li: u16) u64 {
        return asEngConst(eng).poolBytes(li);
    }

    pub fn es_prefetch(eng: *anyopaque, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        asEng(eng).prefetch(layer, cand, score, rows, n, m);
    }

    pub fn es_prefetchDetachForEncode(eng: *anyopaque, layer: u16) void {
        asEng(eng).prefetchDetachForEncode(layer);
    }

    pub fn es_prefetchCacheMap(eng: *anyopaque, layer_index: u16, delta_out: *f32) ?[]const i32 {
        return asEng(eng).prefetchCacheMap(layer_index, delta_out);
    }

    pub fn es_prefetchPenalty(eng: *anyopaque, layer_index: u16, out: []f32) bool {
        return asEng(eng).prefetchPenalty(layer_index, out);
    }

    pub fn es_prefetchPending(eng: *const anyopaque, layer: u16) bool {
        return asEngConst(eng).prefetchPending(layer);
    }

    pub fn es_prefetchQuiesce(eng: *anyopaque) void {
        asEng(eng).prefetchQuiesce();
    }

    pub fn es_prefetchTargets(eng: *const anyopaque, lead: usize) usize {
        return asEngConst(eng).prefetchTargets(lead);
    }

    pub fn es_prefetchVisit(eng: *anyopaque, visit: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        asEng(eng).prefetchVisit(visit, cand, score, rows, n, m);
    }

    pub fn es_prepareDry(eng: *anyopaque, layer_index: u16, occurrences: []const u16, workspace: bool, out_p: *anyopaque) anyerror!void {
        asPrep(out_p).* = try asEng(eng).prepareDry(layer_index, occurrences, workspace);
    }

    pub fn es_prepareDrySplit(eng: *anyopaque, layer_index: u16, occurrences: []const u16, out_p: *anyopaque) anyerror!void {
        asPrep(out_p).* = try asEng(eng).prepareDrySplit(layer_index, occurrences);
    }

    pub fn es_prepareHost(eng: *anyopaque, layer_index: u16, occurrences: []const u16, out_p: *anyopaque) anyerror!void {
        asPrep(out_p).* = try asEng(eng).prepareHost(layer_index, occurrences);
    }

    pub fn es_prepareHostStaged(eng: *anyopaque, layer_index: u16, occurrences: []const u16, out_p: *anyopaque) anyerror!void {
        asPrep(out_p).* = try asEng(eng).prepareHostStaged(layer_index, occurrences);
    }

    pub fn es_prepareHostStagedRanged(eng: *anyopaque, layer_index: u16, occurrences: []const u16, out_p: *anyopaque) anyerror!void {
        asPrep(out_p).* = try asEng(eng).prepareHostStagedRanged(layer_index, occurrences);
    }

    pub fn es_prepareHostWide(eng: *anyopaque, layer_index: u16, occurrences: []const u16, out_p: *anyopaque) anyerror!void {
        asPrep(out_p).* = try asEng(eng).prepareHostWide(layer_index, occurrences);
    }

    pub fn es_probeReadRate(eng: *anyopaque, out: *anyopaque) anyerror!void {
        const dst: *es_prefetch_mod.ProbeReading = @ptrCast(@alignCast(out));
        dst.* = try asEng(eng).probeReadRate();
    }

    pub fn es_publishBorrowable(eng: *anyopaque) void {
        asEng(eng).publishBorrowable();
    }

    pub fn es_releaseAliasLease(eng: *anyopaque) anyerror!void {
        return asEng(eng).releaseAliasLease();
    }

    pub fn es_releaseAliasedLayers(eng: *anyopaque) void {
        asEng(eng).releaseAliasedLayers();
    }

    pub fn es_resetBiasAdaptive(eng: *anyopaque) void {
        asEng(eng).resetBiasAdaptive();
    }

    pub fn es_residentRoute(eng: *const anyopaque, li: u16, out: *anyopaque) bool {
        const dst: *es_spec.ResidentRoute = @ptrCast(@alignCast(out));
        dst.* = asEngConst(eng).residentRoute(li) orelse return false;
        return true;
    }

    pub fn es_restoreLayer(eng: *anyopaque, li: u16) anyerror!void {
        return asEng(eng).restoreLayer(li);
    }

    pub fn es_routeMayOverflow(eng: *const anyopaque, layer_index: u16, picks: usize) bool {
        return asEngConst(eng).routeMayOverflow(layer_index, picks);
    }

    pub fn es_routeProbeActive(eng: *const anyopaque) bool {
        return asEngConst(eng).routeProbeActive();
    }

    pub fn es_setVisitSchedule(eng: *anyopaque, visit_layers: ?[]const u16) anyerror!void {
        return asEng(eng).setVisitSchedule(visit_layers);
    }

    pub fn es_setWarmCacheOnly(eng: *anyopaque, on: bool) void {
        asEng(eng).setWarmCacheOnly(on);
    }

    pub fn es_setWarming(eng: *anyopaque, on: bool) void {
        asEng(eng).setWarming(on);
    }

    pub fn es_setBiasWarmup(eng: *anyopaque, on: bool) void {
        asEng(eng).setBiasWarmup(on);
    }

    pub fn es_slotsPerLayer(eng: *const anyopaque) u16 {
        return asEngConst(eng).slotsPerLayer();
    }

    pub fn es_specGrouped(eng: *anyopaque, layer_index: u16, out: *anyopaque) anyerror!bool {
        const dst: *es_spec.GroupedSpec = @ptrCast(@alignCast(out));
        dst.* = (try asEng(eng).specGrouped(layer_index)) orelse return false;
        return true;
    }

    pub fn es_specRoute(eng: *anyopaque, layer_index: u16, out: *anyopaque) anyerror!bool {
        const dst: *es_spec.SpecRoute = @ptrCast(@alignCast(out));
        dst.* = (try asEng(eng).specRoute(layer_index)) orelse return false;
        return true;
    }

    pub fn es_stageBank(eng: *anyopaque, p: *anyopaque) anyerror!*const sushi_trellis.Ragged {
        return asEng(eng).stageBank(asPrep(p));
    }

    pub fn es_stageEnd(eng: *anyopaque, p: *anyopaque) anyerror!void {
        return asEng(eng).stageEnd(asPrep(p));
    }

    pub fn es_stageGroup(eng: *anyopaque, p: *anyopaque, g: usize) anyerror!void {
        return asEng(eng).stageGroup(asPrep(p), g);
    }

    pub fn es_stageScales(eng: *anyopaque, p: *anyopaque) anyerror!void {
        return asEng(eng).stageScales(asPrep(p));
    }

    pub fn es_startAsyncResidentLoad(eng: *anyopaque) anyerror!void {
        return asEng(eng).startAsyncResidentLoad();
    }

    pub fn es_startAsyncWarmCache(eng: *anyopaque) anyerror!void {
        return asEng(eng).startAsyncWarmCache();
    }

    pub fn es_startPrefetch(eng: *anyopaque, credit: prefetch_plan.PrefetchCredit) anyerror!void {
        return asEng(eng).startPrefetch(credit);
    }

    pub fn es_startPrefetchWithProbe(eng: *anyopaque, tag: []const u8, pct: u8, auto: bool, lead_rows: u8, check_targets_zero: bool, out: *anyopaque) bool {
        const dst: *es_prefetch_mod.ProbeReading = @ptrCast(@alignCast(out));
        dst.* = asEng(eng).startPrefetchWithProbe(tag, pct, auto, lead_rows, check_targets_zero) orelse return false;
        return true;
    }

    pub fn es_startPrefillSplit(eng: *anyopaque, layer_index: u16) anyerror!void {
        return asEng(eng).startPrefillSplit(layer_index);
    }

    pub fn es_swapGroupedMisses(eng: *anyopaque, li: u16, ids: []u16, scores: []const f32, tolerance: f32, k: usize) anyerror!u32 {
        return asEng(eng).swapGroupedMisses(li, ids, scores, tolerance, k);
    }

    pub fn es_tryConfirmSpecHit(eng: *anyopaque, layer_index: u16, occurrences: []const u16, map: []const i32) bool {
        return asEng(eng).tryConfirmSpecHit(layer_index, occurrences, map);
    }

    pub fn es_unaliasToOwnedPools(eng: *anyopaque) anyerror!void {
        return asEng(eng).unaliasToOwnedPools();
    }

    pub fn es_unionBytes(eng: *const anyopaque) u64 {
        return asEngConst(eng).unionBytes();
    }

    pub fn es_unionPending(eng: *const anyopaque) u64 {
        return asEngConst(eng).unionPending();
    }

    pub fn es_visitCount(eng: *const anyopaque) usize {
        return asEngConst(eng).visitCount();
    }

    pub fn es_visitLayer(eng: *const anyopaque, visit: usize) ?u16 {
        return asEngConst(eng).visitLayer(visit);
    }

    pub fn es_warmCache(eng: *anyopaque) anyerror!void {
        return asEng(eng).warmCache();
    }

    pub fn es_logPrefetchStats(eng: *const anyopaque) void {
        asEngConst(eng).logPrefetchStats();
    }

    pub fn es_stopPrefetcher(eng: *anyopaque) void {
        asEng(eng).stopPrefetcher();
    }

    pub fn es_setPrefetchCredit(eng: *anyopaque, credit: prefetch_plan.PrefetchCredit) bool {
        return asEng(eng).setPrefetchCredit(credit);
    }

    pub fn es_prefetchCredit(eng: *const anyopaque, out: *anyopaque) bool {
        const credit = asEngConst(eng).prefetchCredit() orelse return false;
        const dst: *prefetch_plan.PrefetchCredit = @ptrCast(@alignCast(out));
        dst.* = credit;
        return true;
    }
};

const test_impl = struct {
    pub fn es_setIoPoolJobHook(eng: *anyopaque, hook: ?*const anyopaque) callconv(.c) void {
        asEng(eng).io_pool.?.job_hook = if (hook) |p| @ptrCast(@alignCast(p)) else null;
    }

    pub fn es_attachTestFillPool(eng: *anyopaque) callconv(.c) bool {
        asEng(eng).attachTestFillPool() catch return false;
        return true;
    }

    pub fn es_destroyTestFillPool(eng: *anyopaque) callconv(.c) void {
        asEng(eng).destroyTestFillPool();
    }
};

pub fn exportAll() void {
    comptime {
        unit_call.verifySigs(call_mod.Sigs, Impl);
        unit_call.exportAll("sushi_expert_io_tp_", Impl);
        if (@import("build_options").test_seams) {
            @export(&test_impl.es_setIoPoolJobHook, .{ .name = "sushi_expert_io_tp_test_set_io_pool_job_hook", .visibility = .hidden });
            @export(&test_impl.es_attachTestFillPool, .{ .name = "sushi_expert_io_tp_test_attach_fill_pool", .visibility = .hidden });
            @export(&test_impl.es_destroyTestFillPool, .{ .name = "sushi_expert_io_tp_test_destroy_fill_pool", .visibility = .hidden });
        }
    }
}
