//! MLX-free `expert_plan` client facade for non-`expert_io_tp` compile units.
//! Pure byte/bill math, `biasPenalty`, and `shared()` stay inline; disk/store billing and
//! `substituteMisses` dispatch through `expert_io_tp_call.zig`.
const std = @import("std");
const cells = @import("expert_io_tp_cells.zig");
pub const quant = @import("expert_quant.zig");
const expert_usage = @import("expert_usage.zig");
const expert_cache_bias = @import("expert_cache_bias.zig");
const CheckpointCatalog = @import("checkpoint_catalog.zig").CheckpointCatalog;
const call_mod = @import("expert_io_tp_call.zig");

pub const Geometry = quant.Geometry;
pub const SharedState = cells.ExpertPlanSharedState;
pub const state_cell = cells.expert_plan_state_cell;

pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub const CachePlan = struct {
    slots_per_layer: u16,
    expert_bytes: u64,
    cache_bytes: u64,
    workspace_bytes: u64,
    bounce_bytes: u64,
    layer_bytes: u64,
    prefill_peak_bytes: u64,
    resident: bool = false,
};

pub fn fillPeakBytes(expert_bytes: u64, union_size: u16, slots_per_layer: u16, batch_bytes: u64) u64 {
    const workspace = @as(u64, union_size) *| expert_bytes;
    const layer = @as(u64, slots_per_layer) *| expert_bytes;
    return workspace +| layer +| workspace +| @min(workspace, batch_bytes);
}

pub const BOUNCE_BYTES: u64 = 12 * 16 * 1024 * 1024;
pub const moeLayerCount = quant.moeLayerCount;

pub fn warmSlotCount(slots_per_layer: u16) u16 {
    return @intCast((@as(u32, slots_per_layer) * 4) / 5);
}

pub fn warmedSlots(slots_per_layer: u16, ranked: bool) u16 {
    return if (ranked) slots_per_layer else warmSlotCount(slots_per_layer);
}

pub fn mxfp4ExpertBytes(hidden: u32, intermediate: u32) !u64 {
    if (hidden == 0 or intermediate == 0 or hidden % 32 != 0 or intermediate % 32 != 0)
        return error.InvalidExpertGeometry;
    const hidden_u: u64 = hidden;
    const intermediate_u: u64 = intermediate;
    const gate_weight = std.math.mul(u64, intermediate_u, hidden_u / 8) catch return error.InvalidExpertGeometry;
    const down_weight = std.math.mul(u64, hidden_u, intermediate_u / 8) catch return error.InvalidExpertGeometry;
    const gate_scale = std.math.mul(u64, intermediate_u, hidden_u / 32) catch return error.InvalidExpertGeometry;
    const down_scale = std.math.mul(u64, hidden_u, intermediate_u / 32) catch return error.InvalidExpertGeometry;
    const weight_elements = gate_weight *| 2 +| down_weight;
    const weight_bytes = std.math.mul(u64, weight_elements, 4) catch return error.InvalidExpertGeometry;
    const scale_bytes = gate_scale *| 2 +| down_scale;
    return weight_bytes +| scale_bytes;
}

pub const ExpertBill = struct { expert_bytes: u64, shape: quant.StoreShape = .{} };

pub fn expertBillFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry, layout: quant.Layout) !ExpertBill {
    var out: ExpertBill = undefined;
    try call_mod.call("eplan_expertBillFromCatalog", .{ allocator, catalog, geometry, layout, @as(*anyopaque, @ptrCast(&out)) });
    return out;
}

pub fn expertBillFor(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, layout: quant.Layout) !ExpertBill {
    var out: ExpertBill = undefined;
    try call_mod.call("eplan_expertBillFor", .{ allocator, model_dir, geometry, layout, @as(*anyopaque, @ptrCast(&out)) });
    return out;
}

pub fn expertBytesFor(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, layout: quant.Layout) !u64 {
    return call_mod.call("eplan_expertBytesFor", .{ allocator, model_dir, geometry, layout });
}

pub const SlotLadder = struct {
    shape: quant.StoreShape,
    experts: u16,
    per_slot: u64,

    pub fn bytes(self: SlotLadder, slots: u64) u64 {
        if (self.shape.pair1_slabs) |slabs| return slabs.bytesFor(slots, self.experts);
        return self.per_slot *| slots;
    }

    pub fn fit(self: SlotLadder, budget: u64) u64 {
        if (self.shape.pair1_slabs == null) return @min(budget / self.per_slot, self.experts);
        var lo: u64 = 0;
        var hi: u64 = self.experts;
        while (lo < hi) {
            const mid = (lo + hi + 1) / 2;
            if (self.bytes(mid) <= budget) lo = mid else hi = mid - 1;
        }
        return lo;
    }
};

pub fn workspaceBytes(experts: u16, expert_bytes: u64, shape: quant.StoreShape) !u64 {
    const one = try std.math.mul(u64, experts, expert_bytes);
    return std.math.add(u64, try std.math.mul(u64, one, shape.union_sets), shape.union_meta_bytes);
}

pub fn servedShape(geometry: Geometry, shape: quant.StoreShape) quant.StoreShape {
    var s = shape;
    if (geometry.union_within_cache) s.union_sets = 0;
    return s;
}

pub fn cachePlanBytes(requested_bytes: u64, layers: u16, experts: u16, expert_bytes: u64, shape: quant.StoreShape) !CachePlan {
    if (layers == 0 or experts == 0 or expert_bytes == 0) return error.InvalidExpertGeometry;
    if (shape.all_bytes > 0 and requested_bytes >= shape.all_bytes) return .{
        .slots_per_layer = experts,
        .expert_bytes = expert_bytes,
        .cache_bytes = shape.all_bytes,
        .workspace_bytes = 0,
        .bounce_bytes = 0,
        .layer_bytes = shape.all_bytes / layers,
        .prefill_peak_bytes = 0,
        .resident = true,
    };
    const per_slot_all_layers = std.math.mul(u64, layers, expert_bytes) catch return error.InvalidExpertGeometry;
    const ladder = SlotLadder{ .shape = shape, .experts = experts, .per_slot = per_slot_all_layers };
    const slots_u64 = ladder.fit(requested_bytes);
    if (slots_u64 == 0) return error.ExpertCacheTooSmall;
    const slots: u16 = @intCast(slots_u64);
    const workspace_bytes = workspaceBytes(experts, expert_bytes, shape) catch return error.InvalidExpertGeometry;
    const bounce_bytes: u64 = if (shape.pair1_slabs != null) 0 else BOUNCE_BYTES;
    const layer_bytes = std.math.mul(u64, slots, expert_bytes) catch return error.InvalidExpertGeometry;
    return .{
        .slots_per_layer = slots,
        .expert_bytes = expert_bytes,
        .cache_bytes = ladder.bytes(slots),
        .workspace_bytes = workspace_bytes,
        .bounce_bytes = bounce_bytes,
        .layer_bytes = if (shape.pair1_slabs != null) @import("pair1_slots.zig").allocation(layer_bytes, slots, experts) else layer_bytes,
        .prefill_peak_bytes = if (shape.pair1_slabs != null) 0 else fillPeakBytes(expert_bytes, if (shape.union_sets == 0) slots else experts, slots, bounce_bytes),
    };
}

pub fn cachePlanBytesForGeometry(requested_bytes: u64, geometry: Geometry, expert_bytes: u64) !CachePlan {
    return cachePlanBytes(requested_bytes, moeLayerCount(geometry), geometry.kept(), expert_bytes, servedShape(geometry, geometry.shape));
}

pub const MTP_UNSUPPORTED: []const u8 = @import("arch/meta.zig").mtp_unsupported;
pub const MtpUnderStreaming = enum { off, keep, refuse, drop_settings, drop_default };

pub fn mtpUnderStreaming(mtp_on: bool, from_settings: bool, from_default: bool, head_supported: bool) MtpUnderStreaming {
    if (!mtp_on) return .off;
    if (head_supported) return .keep;
    if (from_default) return .drop_default;
    return if (from_settings) .drop_settings else .refuse;
}

pub fn mtpRefusal(expert_streaming: bool, mtp_requested: bool, head_loaded: bool) ?[]const u8 {
    if (!expert_streaming or !mtp_requested or head_loaded) return null;
    return MTP_UNSUPPORTED;
}

pub fn expertStreamingEngaged(capable: bool, required: bool, budget_bytes: u64) bool {
    if (!capable) return false;
    return required or budget_bytes > 0;
}

pub const BudgetLedger = struct {
    budget_bytes: u64,
    trunk_bytes: u64,
    mtp_bytes: u64,
    vision_bytes: u64,
    workspace_bytes: u64,
    selected_bytes: u64,
    bounce_bytes: u64,
    pool_bytes: u64 = 0,
    kept_bytes: u64 = 0,
    cache_bytes: u64,
    slots_per_layer: u16,
    resident: bool = false,
};

pub fn budgetLedger(
    budget_bytes: u64,
    trunk_bytes: u64,
    mtp_bytes: u64,
    vision_bytes: u64,
    layers: u16,
    experts: u16,
    top_k: u16,
    expert_bytes: u64,
    requested_bounce: u64,
    shape: quant.StoreShape,
) !BudgetLedger {
    const bounce_bytes = if (shape.pair1_slabs != null) 0 else requested_bounce;
    if (layers == 0 or experts == 0 or top_k == 0 or expert_bytes == 0) return error.InvalidExpertGeometry;
    const beside = trunk_bytes +| mtp_bytes +| vision_bytes +| shape.pool_bytes;
    if (shape.all_bytes > 0 and budget_bytes -| beside >= shape.all_bytes) return .{
        .budget_bytes = budget_bytes,
        .trunk_bytes = trunk_bytes,
        .mtp_bytes = mtp_bytes,
        .vision_bytes = vision_bytes,
        .workspace_bytes = 0,
        .selected_bytes = 0,
        .bounce_bytes = 0,
        .pool_bytes = shape.pool_bytes,
        .cache_bytes = shape.all_bytes,
        .slots_per_layer = experts,
        .resident = true,
    };
    const workspace_bytes = workspaceBytes(experts, expert_bytes, shape) catch return error.InvalidExpertGeometry;
    const selected_bytes = if (shape.pair1_slabs != null) 0 else @as(u64, @min(top_k, experts)) *| expert_bytes;
    const fixed = trunk_bytes +| mtp_bytes +| vision_bytes +| workspace_bytes +| selected_bytes +| bounce_bytes +| shape.pool_bytes +| shape.kept_bytes;
    if (fixed >= budget_bytes) return error.SsdBudgetBelowResident;
    const ladder = SlotLadder{ .shape = shape, .experts = experts, .per_slot = @as(u64, layers) *| expert_bytes };
    const slots_u64 = ladder.fit(budget_bytes - fixed);
    if (slots_u64 < @max(2, std.math.divCeil(u64, shape.layer_floor_bytes, expert_bytes) catch unreachable)) return error.SsdBudgetBelowResident;
    const slots: u16 = @intCast(slots_u64);
    return .{
        .budget_bytes = budget_bytes,
        .trunk_bytes = trunk_bytes,
        .mtp_bytes = mtp_bytes,
        .vision_bytes = vision_bytes,
        .workspace_bytes = workspace_bytes,
        .selected_bytes = selected_bytes,
        .bounce_bytes = bounce_bytes,
        .pool_bytes = shape.pool_bytes,
        .kept_bytes = shape.kept_bytes,
        .cache_bytes = ladder.bytes(slots),
        .slots_per_layer = slots,
    };
}

pub fn readWarmUsage(allocator: std.mem.Allocator, model_dir: []const u8, layers: usize, experts: usize) ?expert_usage.Usage {
    var out: expert_usage.Usage = undefined;
    if (!call_mod.call("eplan_readWarmUsage", .{ allocator, model_dir, layers, experts, @as(*anyopaque, @ptrCast(&out)) })) return null;
    return out;
}

pub const MAX_PICK_TOLERANCE: f32 = 0.6;
pub const MAX_CACHE_BIAS: f32 = expert_cache_bias.expert_cache_bias_max;
pub const ExpertCacheBias = expert_cache_bias.ExpertCacheBias;
pub const PICK_STARVE_LIMIT: u8 = 3;

pub fn parsePickTolerance(raw: []const u8) error{InvalidPickTolerance}!f32 {
    const value = std.fmt.parseFloat(f32, raw) catch return error.InvalidPickTolerance;
    if (!(value >= 0) or value > MAX_PICK_TOLERANCE) return error.InvalidPickTolerance;
    return value;
}

pub fn parseCacheBias(raw: []const u8) error{InvalidCacheBias}!ExpertCacheBias {
    return ExpertCacheBias.parse(raw);
}

pub fn biasPenalty(host_map: []const i32, bias: f32, out: []f32) void {
    const V = @Vector(8, i32);
    const F = @Vector(8, f32);
    const zero: F = @splat(0);
    const neg: F = @splat(-bias);
    const z_i: V = @splat(0);
    const n = @min(host_map.len, out.len);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const m: V = host_map[i..][0..8].*;
        out[i..][0..8].* = @select(f32, m >= z_i, zero, neg);
    }
    while (i < n) : (i += 1) {
        out[i] = if (host_map[i] >= 0) 0 else -bias;
    }
}

pub fn substituteMisses(ids: []u16, logits: []const f32, cached: []const bool, tolerance: f32, k: usize, taken: []bool, loading: []bool, starved: []u8) u32 {
    return call_mod.call("eplan_substituteMisses", .{ ids, logits, cached, tolerance, k, taken, loading, starved });
}
