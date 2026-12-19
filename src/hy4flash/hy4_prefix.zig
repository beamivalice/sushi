//! Hy4-Flash's prefix cache: its request state is the restore target. A sparse layer's rows grow in place
//! (`row_store`), so a point within the running state is its position and its small state alone (`Model.Point`: the
//! sliding rings, the open groups): the prefill keeps them live (`captureCheckpoint`), a finished request hands them to
//! the cache's live record (`Live`), and the next turn rolls the state back to the deepest one it shares
//! (`rollbackLive`) with no copy. A point stored past the state's life (`capture`, an SSMCheckpoint) holds views of the
//! rows too; the SSD tier stores it as a whole record.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const ssm_cache = @import("../ssm_cache.zig");
const model = @import("../model.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_kv = @import("hy4_kv.zig");
const pool_class = @import("../tensor/pool_class.zig");
const live_points = @import("../live_points.zig");
const prefix_arch = @import("../arch/prefix.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");
const kv_quant = @import("../kv_quant.zig");
const expectError = @import("../test_expect.zig").expectError;

const per_layer = 4;
const snap_slots = [per_layer][2]?usize{ .{ 0, 1 }, .{ 2, 3 }, .{ 4, null }, .{ 5, null } };

const Spec = struct {
    pub const deps = .{
        .mlx = api.prefix_compat,
        .trunk = trunk,
        .pc = pc,
        .kv_disk_cache = kv_disk_cache,
        .ssm_cache = ssm_cache,
        .live_points = live_points,
        .prefix_arch = prefix_arch,
        .pool_class = pool_class,
        .restore_dump = @import("../restore_dump.zig"),
        .prefix_vfs_tensors = @import("../prefix_vfs_tensors.zig"),
        .model = model,
        .kv_quant = kv_quant,
    };

    pub const Model = hy4_model.Model;
    pub const Request = hy4_model.Request;
    pub const LivePoint = hy4_kv.Point;
    pub const point_arrays = hy4_kv.point_arrays;
    pub const max_state_arrays = hy4_kv.max_state_arrays;
    pub const max_layers = @import("hy4_config.zig").max_layers;
    pub const per_layer = @import("hy4_prefix.zig").per_layer;
    pub const snap_slots = @import("hy4_prefix.zig").snap_slots;
    pub const arch_field = "hy4flash";
    pub const log_tag = "[hy4-prefix]";
    pub const disk_log_name = "Hy4";
    pub const record_point_cap: u32 = prefix_controller.default_live_point_cap;
    pub const ram_tier_max_bytes: u64 = 250_000_000;

    pub const CachePositionMismatch = error.Hy4CachePositionMismatch;
    pub const CheckpointPlaceholder = error.Hy4CheckpointPlaceholder;
    pub const CheckpointMismatch = error.Hy4CheckpointMismatch;
    pub const PointMismatch = error.Hy4PointMismatch;
    pub const KvWidthUnsupported = error.Hy4KvWidthUnsupported;

    pub fn modelLayers(m: *const Model) usize {
        return m.config.layers;
    }

    pub fn requestOf(ctx: *const trunk.ForwardCtx) ?*Request {
        return @import("hy4_state.zig").requestOf(ctx);
    }

    pub fn acceptsDiskKv(kv: kv_quant.KVQuantConfig) bool {
        return std.meta.eql(kv, kv_quant.KVQuantConfig.engine_default) or std.meta.eql(kv, kv_quant.KVQuantConfig.dense);
    }

    pub fn stateArrays(st: anytype, out: *[max_state_arrays]api.Arr) []const api.Arr {
        return hy4_kv.stateArrays(st, out);
    }

    pub fn addPoints(held: anytype, r: *const Request, layers: usize) !void {
        for (&r.point_fixed, r.point_hidden) |*slot, hidden| {
            try held.addPoint(slot[0..layers]);
            if (hidden) |h| try held.take(h, true);
        }
    }

    pub fn addRequest(held: anytype, r: *const Request, layers: usize) !void {
        try r.countHeld(held.gpa, &held.seen, &held.bytes, layers);
    }

    pub fn requestHeldBytes(r: *const Request) u64 {
        return r.residentBytes();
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
pub const writeThrough = P.writeThrough;
pub const writeEndPoint = P.writeEndPoint;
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
pub const diskLayoutKey = P.diskLayoutKey;
pub const restoreDiskInto = P.restoreDiskInto;
pub const restoreDisk = P.restoreDisk;
pub const planDiskRestore = P.planDiskRestore;

/// The SSD tier stores Hy4's points as records over their tokens (they hold the request's whole state, the trunk cache
/// no rows), split as DeepSeek's are: a point's small state in its own file, its rows in the entry's segments of
/// `row_span` tokens, each written once.
pub fn setDiskGrownSpec(allocator: std.mem.Allocator, config: *const model.ModelConfig, disk: *kv_disk_cache.DiskTier) !void {
    disk.points_hold_state = true;
    const c = config.hy4flash orelse return;
    try setRowSpan(allocator, &c, disk, row_span, @import("../billing/policy.zig").defaultKvBits(config));
}

/// The tier's split of Hy4's points (`kv_disk_cache.GrownSpec`) on a grid of `span` tokens; its row bytes are the
/// served 8-bit width's.
pub fn setRowSpan(allocator: std.mem.Allocator, c: *const @import("hy4_config.zig").Config, disk: *kv_disk_cache.DiskTier, span: u32, kv_bits: u64) !void {
    const divs = try rowDivisors(allocator, c);
    defer allocator.free(divs);
    try disk.setGrownSpec(span, divs, @import("hy4_ledger.zig").stateBytesPerToken(c, kv_bits));
}

/// Per snapshot entry the tokens one of its rows holds: a sparse layer's latent and rope rows and its scales and
/// biases a token, its pooled keys a group; 0 for the rings and the open groups, which do not grow. Caller frees.
pub fn rowDivisors(allocator: std.mem.Allocator, c: *const @import("hy4_config.zig").Config) ![]u32 {
    const divs = try allocator.alloc(u32, per_layer * c.layers);
    @memset(divs, 0);
    for (0..c.layers) |l| if (c.kinds[l] == .sparse) {
        divs[per_layer * l] = 1;
        divs[per_layer * l + 1] = 1;
        divs[per_layer * l + 2] = c.indexer.group;
    };
    return divs;
}

test "hy4 prefix: a cache-biased load's SSD tier is its own namespace, apart from an exact load's, and the flag off keeps the exact one (HY4_STQ_TINY)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const settings = @import("../model_settings.zig");
    const flag_was = settings.expert_cache_bias_flag;
    defer settings.expert_cache_bias_flag = flag_was;
    settings.expert_cache_bias_flag = null;
    const fingerprint = struct {
        fn of(al: std.mem.Allocator, i: std.Io, d: []const u8, layout: @TypeOf(@as(model.ModelConfig, .{}).expert_layout), bias: ?settings.ExpertCacheBias) ![]u8 {
            const config = model.ModelConfig{ .model_type = "hy_v4_flash", .expert_layout = layout, .overrides = .{ .expert_cache_bias = bias } };
            const key = try diskLayoutKey(al, &config, d, undefined);
            defer if (key) |k| al.free(k);
            return @import("../disk_placement.zig").modelFingerprintFor(al, i, d, key orelse config.cacheLayoutNamespace(), null);
        }
    }.of;
    const exact = try fingerprint(a, io, dir, .exl3_k4, null);
    defer a.free(exact);
    const off = try fingerprint(a, io, dir, .exl3_k4, .off);
    defer a.free(off);
    const biased = try fingerprint(a, io, dir, .exl3_k4, .{ .raw = 0.05 });
    defer a.free(biased);
    const preset_low = try fingerprint(a, io, dir, .exl3_k4, .{ .preset = .low });
    defer a.free(preset_low);
    const other = try fingerprint(a, io, dir, .exl3_k4, .{ .raw = 0.1 });
    defer a.free(other);
    // Layouts whose router ignores cache bias (e.g. BF16) stay in the exact namespace.
    const bf16_preset = try fingerprint(a, io, dir, .bf16_fused, .{ .preset = .medium });
    defer a.free(bf16_preset);
    const bf16_raw = try fingerprint(a, io, dir, .bf16_fused, .{ .raw = 0.5 });
    defer a.free(bf16_raw);
    try std.testing.expectEqualStrings(exact, off);
    try std.testing.expectEqualStrings(exact, bf16_preset);
    try std.testing.expectEqualStrings(exact, bf16_raw);
    try std.testing.expect(!std.mem.eql(u8, exact, biased));
    try std.testing.expectEqualStrings(biased, preset_low);
    try std.testing.expect(!std.mem.eql(u8, biased, other));
    // The launch flag outranks the setting: a flag of off is an exact boot.
    settings.expert_cache_bias_flag = .off;
    const flag_off = try fingerprint(a, io, dir, .exl3_k4, .{ .raw = 0.05 });
    defer a.free(flag_off);
    try std.testing.expectEqualStrings(exact, flag_off);
}

test "hy4 prefix: setDiskGrownSpec sets row_bytes from the configured KV width (8 and 16)" {
    const bills_server_state = @import("../server_state.zig");
    const B = @import("hy4_ledger.zig");
    const hy4_config = @import("hy4_config.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    const prev_kv = bills_server_state.configured_kv_quant;
    defer bills_server_state.configured_kv_quant = prev_kv;
    bills_server_state.configured_kv_quant = null;
    const c = try hy4_config.parseText(hy4_config.release_config);
    for ([_]struct { kv: kv_quant.KVQuantConfig, bits: u64 }{
        .{ .kv = .engine_default, .bits = 8 },
        .{ .kv = .dense, .bits = 16 },
    }) |case| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = buf[0..try tmp.dir.realPath(io, &buf)];
        var disk = try kv_disk_cache.DiskTier.init(a, io, base, "hy4-kv-width", 0, 128);
        defer disk.deinit();
        var mc = model.ModelConfig{ .model_type = "hy_v4_flash", .hy4flash = c, .overrides = .{ .kv_quant = case.kv } };
        try setDiskGrownSpec(a, &mc, &disk);
        try std.testing.expectEqual(B.stateBytesPerToken(&c, case.bits), disk.grown.?.row_bytes);
    }
}

test "hy4 prefix: the held bytes count each store once, two stores a dry recording made as two" {
    try api.requireGpu();
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var rec = plan.Recorder.begin(std.testing.allocator);
    defer rec.deinit();
    var driver: plan.Driver = .{ .gpa = std.testing.allocator };
    defer driver.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
    defer core.endRecording() catch {};
    var a = api.empty();
    defer api.free(a);
    var b = api.empty();
    defer api.free(b);
    try api.check(api.engine.freshArray(&a, &.{ 64, 64 }, .float32));
    try api.check(api.engine.freshArray(&b, &.{ 64, 64 }, .float32));
    var shared = api.empty();
    defer api.free(shared);
    try api.set(&shared, a);
    var held: Held = .{ .gpa = std.testing.allocator };
    defer held.deinit();
    const row: [hy4_kv.point_arrays]?api.Arr = .{ a, b, shared, null, null, null };
    try held.addPoint(&.{row});
    try std.testing.expectEqual(2 * pool_class.poolBytes(64 * 64 * 4), held.bytes);

    // `addRequest` includes standalone `last_hidden` and `last_picks` and deduplicates when shared with fixed blocks.
    var r: hy4_model.Request = .{};
    var h_arr = api.empty();
    defer api.free(h_arr);
    var pk_rows = api.empty();
    defer api.free(pk_rows);
    var pk_keep = api.empty();
    defer api.free(pk_keep);
    try api.check(api.engine.freshArray(&h_arr, &.{ 1, 64 }, .float32));
    try api.check(api.engine.freshArray(&pk_rows, &.{64}, .uint32));
    try api.check(api.engine.freshArray(&pk_keep, &.{ 1, 64 }, .bool_));
    r.last_hidden = h_arr;
    r.last_picks[0] = .{ .rows = pk_rows, .keep = pk_keep };
    var req_held: Held = .{ .gpa = std.testing.allocator };
    defer req_held.deinit();
    try req_held.addRequest(&r, 1);
    const want_req = pool_class.poolBytes(64 * 4) + pool_class.poolBytes(64 * 4) + pool_class.poolBytes(64);
    try std.testing.expectEqual(want_req, req_held.bytes);
    // Sharing the same stores in hidden_fixed/picks_fixed counts them once.
    r.hidden_fixed = h_arr;
    r.picks_fixed[0] = .{ pk_rows, pk_keep };
    var dedup_held: Held = .{ .gpa = std.testing.allocator };
    defer dedup_held.deinit();
    try dedup_held.addRequest(&r, 1);
    try std.testing.expectEqual(want_req, dedup_held.bytes);
}

test "hy4 prefix: disk_checkpoint_cap is 160, restoreEntry rejects zero-byte released points, and writeEndPoint consumes commit meta" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 160), disk_checkpoint_cap);

    var hc = pc.HotPrefixCache.init(a, 2);
    defer hc.deinit();
    const chain = [_]pc.MediaSpan{.{ .start = 4, .key = 0x1234 }};
    hc.commit_restored = .{ .id = 3, .rows = 64 };
    hc.commit_media_chain = &chain;
    var dummy_cache: trunk.KVCache = .{ .entries = &.{}, .step = 0, .allocator = a, .config = .dense };
    var dummy_model: hy4_model.Model = undefined;
    // hc.disk == null -> early return, yet commit_restored and commit_media_chain must be consumed.
    writeEndPoint(&hc, &dummy_model, &dummy_cache, &.{ 1, 2 }, false, .{}, null);
    try std.testing.expectEqual(@as(?kv_disk_cache.RestoredRows, null), hc.commit_restored);
    try std.testing.expectEqual(@as(usize, 0), hc.commit_media_chain.len);

    // A zero-byte released checkpoint must be rejected by restoreEntry via `isReleased()`.
    var cps = [_]ssm_cache.SSMCheckpoint{.{ .pos = 16, .layers = &.{} }};
    cps[0].release();
    try std.testing.expect(cps[0].isReleased());
    try std.testing.expectEqual(@as(u64, 0), cps[0].released_bytes);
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

test "R3S-09: hy4_prefix.pack frees layers and point arrays when m.placeholder is null" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const a = std.testing.allocator;
    var dummy_model: hy4_model.Model = undefined;
    dummy_model.config = std.mem.zeroes(@TypeOf(dummy_model.config));
    dummy_model.config.layers = 2;
    dummy_model.placeholder = null;

    const points = try a.alloc(Point, dummy_model.config.layers);
    defer a.free(points);
    for (points) |*row| row.* = @splat(null);
    var z = [_]u8{42};
    points[0][0] = try api.newData(&z, &.{1}, .uint8);

    try expectError(error.Hy4CheckpointPlaceholder, pack(a, &dummy_model, points, 4));
    try std.testing.expect(points[0][0] == null);

    var ph_data = [_]u8{0};
    const ph = try api.newData(&ph_data, &.{1}, .uint8);
    defer api.free(ph);
    dummy_model.placeholder = ph;
    points[0][0] = try api.newData(&z, &.{1}, .uint8);
    try expectError(error.Hy4CheckpointMismatch, pack(a, &dummy_model, points[0..1], 4));
    try std.testing.expect(points[0][0] == null);
}
