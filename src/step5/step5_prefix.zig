//! Step-5 prefix cache (`arch/prefix.zig`): per-request KV + DSA state is the restore target.
//! Full/DSA layers' KV and FP8 summary rows grow in place (`row_store`), while sliding-window rings and sparse
//! pending `[region_block_size, proxy_dim]` tail buffers are fixed-size. Live points keep the fixed state in
//! pre-allocated slots (`Model.point_fixed`) so next-turn rollback costs zero row copies; SSD-first write-through
//! writes rows once per `row_span` segment via `prefix_controller.PointPrefix`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache_client.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const ssm_cache = @import("../ssm_cache.zig");
const model = @import("../model.zig");
const types = @import("step5_types.zig");
const fwd_call = @import("step5_forward_call.zig");
const step5_config = @import("step5_config.zig");
const step5_flags = @import("step5_flags.zig");
const step5_bill = @import("step5_bill.zig");
const step5_state = @import("step5_state.zig");
const pool_class = @import("../tensor/pool_class.zig");
const live_points = @import("../live_points.zig");
const prefix_arch = @import("../arch/prefix.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");
const kv_quant = @import("../kv_quant.zig");
const expectError = @import("../test_expect.zig").expectError;

/// A point rides `per_layer = 5` snapshot entries per layer, each up to two arrays from `step5_model.point_fields`:
///   0: (k, v)               — grows at 1 row/tok on full/DSA layers; fixed ring on sliding layers
///   1: (k_scales, k_biases) — grows at 1 row/tok on full/DSA layers (quant KV); fixed on sliding
///   2: (v_scales, v_biases) — grows at 1 row/tok on full/DSA layers (quant KV); fixed on sliding
///   3: (summary, null)      — grows at 1 row/`region_block_size` on sparse layers; absent on sliding
///   4: (pending_k, pending_z) — fixed tail buffer on sparse layers; absent on sliding
const per_layer = 5;
const snap_slots = [per_layer][2]?usize{ .{ 0, 1 }, .{ 2, 3 }, .{ 4, 5 }, .{ 6, null }, .{ 7, 8 } };

const Spec = struct {
    pub const deps = .{
        .mlx = api.prefix_compat,
        .trunk = trunk,
        .pc = pc,
        .kv_disk_cache = kv_disk_cache,
        .ssm_cache = ssm_cache,
        .live_points = OffloadPoints,
        .prefix_arch = prefix_arch,
        .pool_class = pool_class,
        .restore_dump = @import("../restore_dump_client.zig"),
        .prefix_vfs_tensors = @import("../safetensors.zig"),
        .model = model,
        .kv_quant = kv_quant,
    };

    pub const Model = types.Model;
    pub const Request = types.Request;
    pub const LivePoint = types.Model.Point;
    pub const point_arrays = types.point_arrays;
    pub const max_state_arrays = types.max_state_arrays;
    pub const max_layers = step5_config.max_layers;
    pub const per_layer = @import("step5_prefix.zig").per_layer;
    pub const snap_slots = @import("step5_prefix.zig").snap_slots;
    pub const arch_field = "step5";
    pub const arch_tag = .step5;
    pub const state_mod = step5_state;
    pub const log_tag = "[step5-prefix]";
    pub const disk_log_name = "Step-5";
    pub const record_point_cap: u32 = step5_bill.record_point_cap;
    /// Release geometry (69 SWA-512 layers + 23 sparse pending buffers): `764,968,960` B (BF16), `432,603,136` B (kv8),
    /// `321,814,528` B (kv6), `226,852,864` B (kv4).
    pub const ram_tier_max_bytes: u64 = 800_000_000;

    pub const CachePositionMismatch = error.Step5CachePositionMismatch;
    pub const CheckpointPlaceholder = error.Step5CheckpointPlaceholder;
    pub const CheckpointMismatch = error.Step5CheckpointMismatch;
    pub const PointMismatch = error.Step5PointMismatch;
    pub const KvWidthUnsupported = error.Step5KvWidthUnsupported;

    pub fn modelLayers(m: *const Model) usize {
        return m.config.num_hidden_layers;
    }

    pub fn requestOf(ctx: *const trunk.ForwardCtx) ?*Request {
        return step5_state.requestOf(ctx);
    }

    pub fn acceptsDiskKv(kv: kv_quant.KVQuantConfig) bool {
        return step5_flags.storesKv(kv);
    }

    pub fn stateArrays(st: anytype, out: *[max_state_arrays]api.Arr) []api.Arr {
        return types.stateArrays(st, out);
    }

    pub fn addPoints(held: anytype, r: *const Request, layers: usize) !void {
        for (&r.point_fixed) |*slot| try held.addPoint(slot[0..layers]);
    }

    pub fn addRequest(held: anytype, r: *const Request, layers: usize) !void {
        var arrays: [max_state_arrays]api.Arr = undefined;
        for (r.state[0..layers]) |*st| for (types.stateArrays(st, &arrays)) |a| try held.take(a, true);
        if (r.last_hidden) |h| try held.take(h, true);
        if (r.hidden_fixed) |h| try held.take(h, true);
        if (r.verify_hiddens_fixed) |h| try held.take(h, true);
        for (0..r.mtp_state.num_layers) |k| {
            for (types.stateArrays(&r.mtp_state.layers[k], &arrays)) |a| try held.take(a, true);
            for (r.mtp_state.mark_kv[k]) |opt| if (opt) |a| try held.take(a, true);
            if (r.mtp_state.tail_h[k]) |a| try held.take(a, true);
            if (r.mtp_state.mark_tail_h[k]) |a| try held.take(a, true);
        }
        try held.addPoint(r.mark_fixed[0..layers]);
        for (r.logits_fixed) |b| if (b) |a| try held.take(a, true);
        try held.addPoints(r, layers);
    }
};

// The controller can flush parked seats internally during handover or rollback.
const OffloadPoints = struct {
    pub const Stage = live_points.Stage;
    pub const Record = live_points.Record;
    pub const onDisk = live_points.onDisk;
    pub const releaseOffGrid = live_points.releaseOffGrid;
    pub const gridSpan = live_points.gridSpan;
    pub const write = live_points.write;
    pub const markOnDisk = live_points.markOnDisk;
    pub const anyUnflushedFrom = live_points.anyUnflushedFrom;

    pub fn flush(ctx: anytype, hc: *pc.HotPrefixCache, points: anytype, rec: Record, covered: usize, layers: u32, quant: kv_quant.KVQuantConfig, s: api.Stream, comptime tag: []const u8) live_points.Flushed {
        const result = live_points.flush(ctx, hc, points, rec, covered, layers, quant, s, tag);
        if (result.id) |id| if (hc.disk) |*d| if (d.kvp_required) snapshotRequest(ctx.m, d, id, result.top);
        return result;
    }
};

const P = prefix_controller.PointPrefix(Spec);

pub const State = P.State;
const Point = P.Point;
pub const row_span = P.row_span;
pub const disk_checkpoint_cap = P.disk_checkpoint_cap;
pub const checkpoint_cap = P.checkpoint_cap;
pub const checkpointMax = P.checkpointMax;
pub const CacheState = P.CacheState;
pub const Lives = P.Lives;

pub fn lives(hc: *pc.HotPrefixCache) *Lives {
    return hc.arch.ensure(.step5, Lives, hc.allocator) catch unreachable;
}

pub fn livesConst(hc: *const pc.HotPrefixCache) ?*const Lives {
    return hc.arch.get(.step5, Lives);
}
pub const record_point_cap = P.record_point_cap;
pub const ram_tier_max_bytes = P.ram_tier_max_bytes;
pub const Live = P.Live;
pub const Held = P.Held;
pub const liveRecord = P.liveRecord;
pub const publishLive = P.publishLive;
pub const liveOf = P.liveOf;
pub const liveFor = P.liveFor;
pub const requestHeldBytes = P.requestHeldBytes;
pub const pointsHeldBytes = P.pointsHeldBytes;
pub const heldBytes = P.heldBytes;
pub const checkLent = P.checkLent;
pub const parkedBytes = P.parkedBytes;
pub const seatRequest = P.seatRequest;
pub const releaseSeats = P.releaseSeats;
pub const flushSeats = P.flushSeats;
pub const reset = P.reset;
pub const stateDigest = P.stateDigest;
pub const checkpointsRequired = P.checkpointsRequired;
pub const restorePointModel = P.restorePointModel;
pub const ramBacking = P.ramBacking;
pub const parkedSeatBytes = P.parkedSeatBytes;
pub const captureCheckpoint = P.captureCheckpoint;
pub fn writeThrough(hc: *pc.HotPrefixCache, m: State, cache: *const trunk.KVCache, prompt: []const u32, has_tools: bool, media: pc.MediaStamp, restored: ?kv_disk_cache.RestoredRows, cps: []ssm_cache.SSMCheckpoint, stage: live_points.Stage, s: api.Stream) void {
    if (hc.disk) |*d| if (d.kvp_required) {
        d.last_store_id = null;
    };
    P.writeThrough(hc, m, cache, prompt, has_tools, media, restored, cps, stage, s);
    if (hc.disk) |*d| if (d.kvp_required) if (d.last_store_id) |id| snapshotRequest(m, d, id, prompt.len);
}

pub fn writeEndPoint(hc: *pc.HotPrefixCache, m: State, cache: *const trunk.KVCache, tokens: []const u32, has_tools: bool, media: pc.MediaStamp, restored: ?kv_disk_cache.RestoredRows) void {
    if (hc.disk) |*d| if (d.kvp_required) {
        d.last_store_id = null;
    };
    P.writeEndPoint(hc, m, cache, tokens, has_tools, media, restored);
    if (hc.disk) |*d| if (d.kvp_required) if (d.last_store_id) |id| snapshotRequest(m, d, id, tokens.len);
}
pub const flushLive = P.flushLive;
pub const releaseLive = P.releaseLive;
pub const handover = P.handover;
pub const rollbackLive = P.rollbackLive;
pub const captureKept = P.captureKept;
pub const capture = P.capture;
const pack = P.pack;
pub const reserveRequest = P.reserveRequest;
pub const restore = P.restore;
pub const restoreEntry = P.restoreEntry;
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const model.ModelConfig, model_dir: []const u8, xfm: *trunk.Trunk) !?[]u8 {
    if (try P.diskLayoutKey(allocator, config, model_dir, xfm)) |key| return key;
    if (config.kv_offload_active) return try allocator.dupe(u8, @import("arch.zig").cacheLayoutNamespace(config).?);
    return null;
}
pub const restoreDiskInto = P.restoreDiskInto;
pub const restoreDisk = P.restoreDisk;
pub const planDiskRestore = P.planDiskRestore;

pub fn setDiskGrownSpec(allocator: std.mem.Allocator, config: *const model.ModelConfig, disk: *kv_disk_cache.DiskTier) !void {
    disk.points_hold_state = true;
    const c = step5_config.ofPtr(config) orelse return;
    const bits = @import("../billing/policy.zig").defaultKvBits(config);
    disk.kvp_required = config.kv_offload_active and c.sparseLayerCount() > 0;
    if (!disk.kvp_required) return setRowSpan(allocator, c, disk, row_span, bits);
    const divs = try rowDivisors(allocator, c);
    defer allocator.free(divs);
    for (0..c.num_hidden_layers) |l| if (c.isSparseLayer(l)) {
        @memset(divs[l * per_layer ..][0..3], 0);
    };
    const sparse_bytes = c.sparseLayerCount() * step5_bill.kvRowBytes(c, bits);
    try disk.setGrownSpec(row_span, divs, step5_bill.stateBytesPerToken(c, bits) - sparse_bytes);
}

pub fn setRowSpan(allocator: std.mem.Allocator, c: *const step5_config.Config, disk: *kv_disk_cache.DiskTier, span: u32, kv_bits: u64) !void {
    const divs = try rowDivisors(allocator, c);
    defer allocator.free(divs);
    try disk.setGrownSpec(span, divs, step5_bill.stateBytesPerToken(c, kv_bits));
}

pub fn rowDivisors(allocator: std.mem.Allocator, c: *const step5_config.Config) ![]u32 {
    const divs = try allocator.alloc(u32, per_layer * c.num_hidden_layers);
    @memset(divs, 0);
    for (0..c.num_hidden_layers) |l| if (!c.isSlidingLayer(l)) {
        divs[per_layer * l + 0] = 1;
        divs[per_layer * l + 1] = 1;
        divs[per_layer * l + 2] = 1;
        if (c.isSparseLayer(l)) divs[per_layer * l + 3] = c.sparse_config.region_block_size;
    };
    return divs;
}

// ── Two-FD SSD KV-Offload `.kvp` Sidecar Commit & Restore ───────────────────────────────────────

fn snapshotRequest(m: State, tier: *kv_disk_cache.DiskTier, id: u64, pos: usize) void {
    const sealed = fwd_call.offloadSnapshotRequest(m, tier.root, id, pos) catch |err| {
        @import("../log.zig").warn("[step5-prefix] e{d} snapshot failed ({s})\n", .{ id, @errorName(err) });
        return;
    };
    if (!sealed) return;
    tier.adoptSealedKvp(id, null, 0, 0) catch |err| {
        tier.dropUnadoptedKvp(id);
        @import("../log.zig").warn("[step5-prefix] e{d} snapshot failed ({s})\n", .{ id, @errorName(err) });
    };
}

pub fn commitKvOffloadSidecar(xfm: *trunk.Trunk, _: *trunk.KVCache, _: ?*const trunk.KVCache, _: usize, tier: *kv_disk_cache.DiskTier, id: u64, pos: usize, _: api.Stream) void {
    const m = step5_state.ofConst(xfm).model orelse return;
    if (m.serves_requests and m.bound == null) return;
    snapshotRequest(m, tier, id, pos);
}

pub fn unpinKvp(ctx: ?*anyopaque, entry_id: u64) void {
    const tier: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(ctx.?));
    tier.unpinKvpEntry(entry_id);
}

pub fn restoreKvOffloadSidecar(xfm: *trunk.Trunk, _: *trunk.KVCache, _: ?[]trunk.SSMCacheEntry, _: ?*trunk.KVCache, tier: *kv_disk_cache.DiskTier, id: u64, pos: usize, _: usize, _: api.Stream) !bool {
    const m = step5_state.ofConst(xfm).model orelse return false;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = try tier.kvpDirPath(&buf);
    try tier.pinKvpEntry(id);
    var pin_owned = false;
    errdefer if (!pin_owned) tier.unpinKvpEntry(id);
    const ok = try fwd_call.offloadRestoreSidecar(m, kvp_dir, tier, id, pos, &pin_owned);
    if (!ok and !pin_owned) tier.unpinKvpEntry(id);
    return ok;
}

/// Handle holding a pinned `.kvp` base sidecar open across a restored request's lifetime.
/// Call `close()` after the request finishes (`rt.endRequest`) so `DiskTier` unpins the entry.
pub const RestoredOffloadBase = struct {
    tier: *kv_disk_cache.DiskTier,
    base: kv_disk_cache.DiskTier.KvpBase,
    req_slot: u8,
    prefix_tokens: usize,
    prefix_pages: u32,
    boundary_hydrated_layers: u32 = 0,

    pub fn close(self: *RestoredOffloadBase) void {
        self.tier.closeKvpBase(&self.base);
    }
};

pub fn commitOffloadKvp(
    tier: *kv_disk_cache.DiskTier,
    rt: anytype,
    states: []types.LayerState,
    cfg: *const step5_config.Config,
    req_slot: u8,
    entry_id: u64,
    s: api.Stream,
) !u64 {
    const kvp_bytes = try fwd_call.offloadCommitKvp(@ptrCast(rt), states, cfg, req_slot, entry_id, s);
    try tier.adoptSealedKvp(entry_id, null, 0, 0);
    return kvp_bytes;
}

pub fn restoreOffloadKvp(
    tier: *kv_disk_cache.DiskTier,
    rt: anytype,
    states: []types.LayerState,
    cfg: *const step5_config.Config,
    req_slot: u8,
    req_gen: u32,
    entry_id: u64,
    prefix_tokens: usize,
) !RestoredOffloadBase {
    var base = try tier.openKvpBase(entry_id);
    errdefer tier.closeKvpBase(&base);
    var prefix_pages: u32 = 0;
    var hydrated: u32 = 0;
    try fwd_call.offloadRestoreKvp(@ptrCast(rt), states, cfg, req_slot, req_gen, entry_id, prefix_tokens, &prefix_pages, &hydrated);
    return .{
        .tier = tier,
        .base = base,
        .req_slot = req_slot,
        .prefix_tokens = prefix_tokens,
        .prefix_pages = prefix_pages,
        .boundary_hydrated_layers = hydrated,
    };
}

test "step5 prefix: setDiskGrownSpec sets row_bytes across all supported KV widths (16, 8, 6, 4)" {
    const launch_state = @import("../runtime_state.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    const prev_kv = launch_state.shared().configured_kv_quant;
    defer launch_state.shared().configured_kv_quant = prev_kv;
    launch_state.shared().configured_kv_quant = null;
    const c = try step5_config.parseText(@import("step5_fixtures.zig").config);
    for ([_]struct { kv: kv_quant.KVQuantConfig, bits: u64 }{
        .{ .kv = .dense, .bits = 16 },
        .{ .kv = .engine_default, .bits = 8 },
        .{ .kv = kv_quant.KVQuantConfig.affine(6), .bits = 6 },
        .{ .kv = kv_quant.KVQuantConfig.affine(4), .bits = 4 },
    }) |case| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = buf[0..try tmp.dir.realPath(io, &buf)];
        var disk = try kv_disk_cache.DiskTier.init(a, io, base, "step5-kv-width", 0, 128);
        defer disk.deinit();
        var mc = (model.ModelConfig{ .model_type = "step5_vl", .overrides = .{ .kv_quant = case.kv } }).withOwnConfig(c);
        try setDiskGrownSpec(a, &mc, &disk);
        try std.testing.expectEqual(step5_bill.stateBytesPerToken(&c, case.bits), disk.grown.?.row_bytes);
        try std.testing.expect(!disk.kvp_required);
        mc.kv_offload_active = true;
        try setDiskGrownSpec(a, &mc, &disk);
        try std.testing.expect(disk.kvp_required);
        try std.testing.expectEqualStrings("step5-state-v1-kvoff1", mc.cacheLayoutNamespace().?);
        var xfm: trunk.Trunk = undefined;
        const key = (try diskLayoutKey(a, &mc, "", &xfm)).?;
        defer a.free(key);
        try std.testing.expectEqualStrings(mc.cacheLayoutNamespace().?, key);
        for (0..c.num_hidden_layers) |l| if (c.isSparseLayer(l)) {
            const divs = disk.grown.?.divs[l * per_layer ..];
            try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, c.sparse_config.region_block_size }, divs[0..4]);
        };
    }
}

test "step5 prefix: disk_checkpoint_cap is 160, restoreEntry rejects released points, writeEndPoint consumes commit meta" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 160), disk_checkpoint_cap);

    var hc = pc.HotPrefixCache.init(a, 2);
    defer hc.deinit();
    const chain = [_]pc.MediaSpan{.{ .start = 4, .key = 0x1234 }};
    hc.commit_restored = .{ .id = 3, .rows = 64 };
    hc.commit_media_chain = &chain;
    var dummy_cache: trunk.KVCache = .{ .entries = &.{}, .step = 0, .allocator = a, .config = .dense };
    var dummy_model: types.Model = undefined;
    writeEndPoint(&hc, &dummy_model, &dummy_cache, &.{ 1, 2 }, false, .{}, null);
    try std.testing.expectEqual(@as(?kv_disk_cache.RestoredRows, null), hc.commit_restored);
    try std.testing.expectEqual(@as(usize, 0), hc.commit_media_chain.len);

    var cps = [_]ssm_cache.SSMCheckpoint{.{ .pos = 16, .layers = &.{} }};
    cps[0].release();
    var entry: pc.Entry = .{
        .tokens = &.{},
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 0, .allocator = a, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 0,
        .ssm_checkpoints = &cps,
        .ssm_bytes = 0,
    };
    const prompt: [32]u32 = @splat(1);
    try std.testing.expectEqual(@as(usize, 0), try restoreEntry(&hc, &dummy_model, &entry, 32, &prompt));
}

test "R3S-09: step5_prefix.pack frees layers and point arrays when m.placeholder is null" {
    try api.requireGpu();
    const a = std.testing.allocator;
    const c = try step5_config.parseText(@import("step5_fixtures.zig").config);
    var dummy_model: types.Model = undefined;
    dummy_model.config = c;
    dummy_model.placeholder = null;

    const points = try a.alloc(Point, c.num_hidden_layers);
    defer a.free(points);
    for (points) |*row| row.* = @splat(null);
    var z = [_]u8{42};
    points[0][0] = try api.newData(&z, &.{1}, .uint8);

    try expectError(error.Step5CheckpointPlaceholder, pack(a, &dummy_model, points, 4));
    try std.testing.expect(points[0][0] == null);
}
