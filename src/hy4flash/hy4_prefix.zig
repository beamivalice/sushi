//! Hy4.1-Flash's prefix cache: its request state is the restore target. Sparse layers grow in place
//! (`row_store`) using 2-plane `sym_i8_gs16` (`c_codes: uint8`, `c_scales: float16`, zero `c_biases`)
//! plus BF16 `k_pe` (704 B/tok/L), or BF16 (`--kv-quant 16`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache_client.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const ssm_cache = @import("../ssm_cache.zig");
const model = @import("../model.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_kv = @import("hy4_kv.zig");
const pool_class = @import("../tensor/pool_class.zig");
const live_points = @import("../live_points.zig");
const prefix_arch = @import("../arch/prefix.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");
const kv_quant = @import("../kv_quant.zig");

const per_layer = 4;
const snap_slots = [per_layer][2]?usize{ .{ 0, 1 }, .{ 2, null }, .{ 3, null }, .{ 4, null } };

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
        .restore_dump = @import("../restore_dump_client.zig"),
        .prefix_vfs_tensors = @import("../safetensors.zig"),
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
    pub const state_mod = @import("hy4_state.zig");
    pub const log_tag = "[hy4-prefix]";
    pub const disk_log_name = "Hy4.1";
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
        return std.meta.eql(kv, kv_quant.KVQuantConfig.symI8()) or std.meta.eql(kv, kv_quant.KVQuantConfig.dense);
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
pub const releaseSeatsWithFlush = P.releaseSeatsWithFlush;
pub const flushSeats = P.flushSeats;
pub const reset = P.reset;
pub const stateDigest = P.stateDigest;
pub const checkpointsRequired = P.checkpointsRequired;
pub const restorePointModel = P.restorePointModel;
pub const ramBacking = P.ramBacking;
pub const parkedSeatBytes = P.parkedSeatBytes;
pub const captureCheckpoint = P.captureCheckpoint;
pub const borrowCheckpoint = P.borrowCheckpoint;
pub const writeThrough = P.writeThrough;
pub const writeEndPoint = P.writeEndPoint;
pub const flushLive = P.flushLive;
pub const releaseLive = P.releaseLive;
pub const discardLive = P.discardLive;
pub const handover = P.handover;
pub const rollbackLive = P.rollbackLive;
pub const captureKept = P.captureKept;
pub const capture = P.capture;
pub const pack = P.pack;
pub const restore = P.restore;
pub const restoreEntry = P.restoreEntry;
pub const diskLayoutKey = P.diskLayoutKey;
pub const restoreDiskInto = P.restoreDiskInto;
pub const restoreDisk = P.restoreDisk;
pub const planDiskRestore = P.planDiskRestore;

pub fn reserveRequest(m: State, prompt: usize, max_tokens: u64, past_end: u64) !void {
    const end = trunk.KVCache.requestEnd(prompt, max_tokens, prompt +| max_tokens, past_end);
    const r = try m.liveReq();
    r.end_bound = end;
    const goal = hy4_kv.initialReserveGoal(prompt, end);
    if (goal >= r.pos) try m.reserveFor(goal) else r.reach = goal;
}

/// The SSD tier stores Hy4.1's points as records over their tokens (`sym_i8_gs16` or BF16),
/// split as DeepSeek's are: a point's small state in its own file, its rows in segments of `row_span` tokens.
pub fn setDiskGrownSpec(allocator: std.mem.Allocator, config: *const model.ModelConfig, disk: *kv_disk_cache.DiskTier) !void {
    disk.points_hold_state = true;
    const c = @import("hy4_config.zig").ofPtr(config) orelse return;
    try setRowSpan(allocator, c, disk, row_span, @import("../billing/policy.zig").defaultKvBits(config));
}

pub fn setRowSpan(allocator: std.mem.Allocator, c: *const @import("hy4_config.zig").Config, disk: *kv_disk_cache.DiskTier, span: u32, kv_bits: u64) !void {
    const divs = try rowDivisors(allocator, c);
    defer allocator.free(divs);
    try disk.setGrownSpec(span, divs, @import("hy4_ledger.zig").stateBytesPerToken(c, kv_bits));
}

/// Per snapshot entry the tokens one of its rows holds: a sparse layer's latent (`c`, `c_scales` under `sym_i8_gs16`)
/// and rope rows a token, its pooled keys a group; 0 for the rings and the open groups, which do not grow. Caller frees.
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
