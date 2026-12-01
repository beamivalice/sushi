const std = @import("std");
const test_note = @import("test_note.zig");
const expert_stats = @import("expert_stats.zig");
const fill_marks = @import("fill_marks.zig");
const mlx = @import("mlx.zig");
const core = @import("tensor/core.zig");
const gpu_mem = @import("gpu_mem.zig");
const log = @import("log.zig");
const io_mod = @import("expert_io.zig");
const kernels = @import("expert_bf16_kernels.zig");
pub const quant = @import("expert_quant.zig");
const sushi_exl3 = @import("sushi_exl3");
const expert_usage = @import("expert_usage.zig");
const prefetch_plan = @import("prefetch_plan.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const PrefetchCredit = prefetch_plan.PrefetchCredit;
const Ragged = sushi_exl3.Ragged;

pub const Span = struct {
    offset: u64,
    len: u64,
};

pub const TensorLayout = struct {
    data_offset: u64,
    tensor_offset: u64,
    tensor_bytes: u64,
    experts: u16,

    pub fn expertSpan(self: TensorLayout, expert: u16) !Span {
        if (expert >= self.experts) return error.ExpertOutOfRange;
        if (self.experts == 0 or self.tensor_bytes % self.experts != 0) return error.InvalidExpertTensor;
        const len = self.tensor_bytes / self.experts;
        const base = std.math.add(u64, self.data_offset, self.tensor_offset) catch return error.InvalidExpertTensor;
        const delta = std.math.mul(u64, expert, len) catch return error.InvalidExpertTensor;
        return .{ .offset = std.math.add(u64, base, delta) catch return error.InvalidExpertTensor, .len = len };
    }
};

pub const CachePlan = struct {
    slots_per_layer: u16,
    expert_bytes: u64,
    cache_bytes: u64,
    workspace_bytes: u64,
    bounce_bytes: u64,
    layer_bytes: u64,
    prefill_peak_bytes: u64,
    /// Every routed expert held (`StoreShape.all_bytes`): no union workspace, no misses.
    resident: bool = false,
};

pub fn fillPeakBytes(expert_bytes: u64, union_size: u16, slots_per_layer: u16, batch_bytes: u64) u64 {
    const workspace = @as(u64, union_size) *| expert_bytes;
    const layer = @as(u64, slots_per_layer) *| expert_bytes;
    return workspace +| layer +| workspace +| @min(workspace, batch_bytes);
}

/// The fill pools' bounce buffers: the serving pool's `FILL_WORKERS` and the prefetch pool's, each at `bounce_size`.
pub const BOUNCE_BYTES: u64 = 8 * 64 * 1024 * 1024;

pub fn expertBytes(gate_up_rows: u32, hidden: u32, intermediate: u32) !u64 {
    if (gate_up_rows == 0 or hidden == 0 or intermediate == 0) return error.InvalidExpertGeometry;
    const gate_elems = std.math.mul(u64, gate_up_rows, hidden) catch return error.InvalidExpertGeometry;
    const down_elems = std.math.mul(u64, hidden, intermediate) catch return error.InvalidExpertGeometry;
    return std.math.mul(u64, std.math.add(u64, gate_elems, down_elems) catch return error.InvalidExpertGeometry, 2) catch return error.InvalidExpertGeometry;
}

pub const moeLayerCount = quant.moeLayerCount;

fn warmSlotCount(slots_per_layer: u16) u16 {
    return @intCast((@as(u32, slots_per_layer) * 4) / 5);
}

/// The slots per layer the load's warm fills: a usage-ranked warm fills every pool to its slots, the lowest-id one 80%.
pub fn warmedSlots(slots_per_layer: u16, ranked: bool) u16 {
    return if (ranked) slots_per_layer else warmSlotCount(slots_per_layer);
}

/// Native MXFP4 bytes per expert: two U32-packed gate/up weights, one U32
/// down weight, and their U8 e8m0 scale banks. Bias slots are absent.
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

/// Per-expert bytes of whichever routed-expert layout this checkpoint ships:
/// the fused bf16 pair, or the sum of the nine quantized slices the pack stores.
pub fn expertBytesFor(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, layout: quant.Layout) !u64 {
    return (try expertBillFor(allocator, model_dir, geometry, layout)).expert_bytes;
}

pub const ExpertBill = struct { expert_bytes: u64, shape: quant.StoreShape = .{} };

/// `expertBytesFor` with the rest of what the store bills, computed purely in memory from `catalog` (zero shard FDs).
pub fn expertBillFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry, layout: quant.Layout) !ExpertBill {
    switch (layout) {
        .bf16_fused => return .{ .expert_bytes = try expertBytes(2 * geometry.intermediate, geometry.hidden, geometry.intermediate), .shape = .{ .union_sets = if (geometry.union_within_cache) 0 else 1 } },
        .bf16_individual, .fp8_individual, .quantized_split, .mxfp4_split, .mxfp4_individual, .mxfp4_w123, .exl3_k4 => {
            var store = try quant.QuantStore.openForLayoutFromCatalogWithMode(allocator, catalog, geometry, layout, false);
            defer store.deinit();
            return .{ .expert_bytes = store.expertBytes(), .shape = store.shape() };
        },
    }
}

/// `expertBytesFor` with the rest of what the store bills, read from the store the engine will open.
pub fn expertBillFor(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, layout: quant.Layout) !ExpertBill {
    switch (layout) {
        .bf16_fused => return .{ .expert_bytes = try expertBytes(2 * geometry.intermediate, geometry.hidden, geometry.intermediate), .shape = .{ .union_sets = if (geometry.union_within_cache) 0 else 1 } },
        .bf16_individual, .fp8_individual, .quantized_split, .mxfp4_split, .mxfp4_individual, .mxfp4_w123, .exl3_k4 => {
            if (CheckpointCatalog.currentFor(model_dir)) |cat| {
                return expertBillFromCatalog(allocator, cat, geometry, layout);
            }
            var store = try quant.QuantStore.openForLayout(allocator, model_dir, geometry, layout);
            defer store.deinit();
            return .{ .expert_bytes = store.expertBytes(), .shape = store.shape() };
        },
    }
}

pub fn exl3ExpertBytes(geometry: Geometry) !u64 {
    const h: u64 = geometry.hidden;
    const i: u64 = geometry.intermediate;
    if (h == 0 or i == 0 or h % 16 != 0 or i % 16 != 0) return error.InvalidExpertGeometry;
    if (quant.expert_exl3.kFromPackedDim(geometry.exl3_n) == null) return error.InvalidExpertGeometry;
    const tile_words: u64 = geometry.exl3_n;
    const gate_up = (h / 16) * (i / 16) * tile_words * 2 + h * 2 + i * 2;
    const down = (i / 16) * (h / 16) * tile_words * 2 + i * 2 + h * 2;
    const both = std.math.mul(u64, gate_up, 2) catch return error.InvalidExpertGeometry;
    return std.math.add(u64, both, down) catch return error.InvalidExpertGeometry;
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
    const slots_u64 = @min(requested_bytes / per_slot_all_layers, experts);
    if (slots_u64 == 0) return error.ExpertCacheTooSmall;
    const slots: u16 = @intCast(slots_u64);
    const workspace_bytes = workspaceBytes(experts, expert_bytes, shape) catch return error.InvalidExpertGeometry;
    const bounce_bytes: u64 = BOUNCE_BYTES;
    const layer_bytes = std.math.mul(u64, slots, expert_bytes) catch return error.InvalidExpertGeometry;
    return .{
        .slots_per_layer = slots,
        .expert_bytes = expert_bytes,
        .cache_bytes = std.math.mul(u64, std.math.mul(u64, layers, slots) catch return error.InvalidExpertGeometry, expert_bytes) catch return error.InvalidExpertGeometry,
        .workspace_bytes = workspace_bytes,
        .bounce_bytes = bounce_bytes,
        .layer_bytes = layer_bytes,
        // A store with no union workspace fills at most the cache's slots a route.
        .prefill_peak_bytes = fillPeakBytes(expert_bytes, if (shape.union_sets == 0) slots else experts, slots, bounce_bytes),
    };
}

/// Whether a load of rate-grouped layers makes the union workspace at its start: a streamed one whose routes may be
/// wider than a pool. A resident pack makes it only for layers it releases (`ensureUnion`, billed by `unionPending`),
/// and an arch that routes within its cache has none, uniform or grouped: `servedShape` bills it no workspace, so one
/// made here would be bytes on no bill.
fn makesGroupedUnion(geometry: Geometry, resident: bool) bool {
    return !resident and !geometry.union_within_cache;
}

/// The store's shape as the engine serves it: an arch that routes within its cache keeps no union workspace, so its
/// budget and fill peak price none.
pub fn servedShape(geometry: Geometry, shape: quant.StoreShape) quant.StoreShape {
    var s = shape;
    if (geometry.union_within_cache) s.union_sets = 0;
    return s;
}

pub fn cachePlanBytesForGeometry(requested_bytes: u64, geometry: Geometry, expert_bytes: u64) !CachePlan {
    return cachePlanBytes(requested_bytes, moeLayerCount(geometry), geometry.kept(), expert_bytes, servedShape(geometry, geometry.shape));
}

/// Every expert at the mean, once per union workspace the store keeps, plus its grouped layers' union meta tables.
pub fn workspaceBytes(experts: u16, expert_bytes: u64, shape: quant.StoreShape) !u64 {
    const one = try std.math.mul(u64, experts, expert_bytes);
    return std.math.add(u64, try std.math.mul(u64, one, shape.union_sets), shape.union_meta_bytes);
}

pub const MTP_UNSUPPORTED: []const u8 = @import("arch/admission.zig").mtp_unsupported;

/// A streamed load of a supported pack keeps the MTP head, with its own experts, resident and
/// verifies on the streamed decode path.
pub const MtpUnderStreaming = enum { off, keep, refuse, drop_settings, drop_default };

/// Takes the load's RESOLVED MTP choice and whether the pack can keep its head. A supported pack
/// keeps it whatever the source; elsewhere a launch flag is refused, a per-model `mtp: true` is
/// dropped with a warning, and the engine default quietly resolves off.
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

/// PURE: does this load stream its routed experts? A checkpoint with no resident
/// arm always does; a capable one only when an SSD budget was asked for,
/// so a quantized pack without one loads resident.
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
    /// The scales kept in host memory (`KeptScales`); 0 where the load keeps none.
    kept_bytes: u64 = 0,
    cache_bytes: u64,
    slots_per_layer: u16,
    resident: bool = false,
};

/// The budget is the weights budget (GiB, the `--ssd-budget-gb` unit; KV and prefill beside it); the expert
/// cache is what remains after trunk, MTP, the vision tower with its encode reserve, the
/// all-experts union workspace, the selected slab and the bounce buffers. The PLE table is a
/// disk gather and is never billed. A budget that holds every routed expert (`StoreShape.all_bytes`) beside the trunk,
/// MTP and tower serves them resident: nothing is ever read on a route, so no workspace, selected slab or bounce.
pub fn budgetLedger(
    budget_bytes: u64,
    trunk_bytes: u64,
    mtp_bytes: u64,
    vision_bytes: u64,
    layers: u16,
    experts: u16,
    top_k: u16,
    expert_bytes: u64,
    bounce_bytes: u64,
    shape: quant.StoreShape,
) !BudgetLedger {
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
    const selected_bytes = @as(u64, @min(top_k, experts)) *| expert_bytes;
    const fixed = trunk_bytes +| mtp_bytes +| vision_bytes +| workspace_bytes +| selected_bytes +| bounce_bytes +| shape.pool_bytes +| shape.kept_bytes;
    if (fixed >= budget_bytes) return error.SsdBudgetBelowResident;
    const per_slot = @as(u64, layers) *| expert_bytes;
    const slots_u64 = @min((budget_bytes - fixed) / per_slot, experts);
    // A layer's cache needs two slots, and a grouped layer one expert of every rate group.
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
        .cache_bytes = @as(u64, slots) *| per_slot,
        .slots_per_layer = slots,
    };
}

/// An optional pack sidecar that shapes how the expert cache splits its bytes between layers (see `docs/pack-format.md`).
pub const cache_profile_file = "expert_cache_profile.json";

/// Per routed layer, LRU stack-distance counts of calibration routes in decode order: `counts[i][d]` is the hits layer
/// i's cache gains from its (d+1)-th slot; the last entry counts first touches.
pub const CacheProfile = struct {
    counts: [][]u64,

    pub fn deinit(self: *CacheProfile, allocator: std.mem.Allocator) void {
        for (self.counts) |row| allocator.free(row);
        allocator.free(self.counts);
    }
};

/// Null unless `raw` is a version-1 profile with one row of `experts + 1` counts for each of `layers` routed layers.
pub fn parseCacheProfile(allocator: std.mem.Allocator, raw: []const u8, layers: usize, experts: usize) ?CacheProfile {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const obj = parsed.value.object;
    const version = obj.get("version") orelse return null;
    if (version != .integer or version.integer != 1) return null;
    const rows = obj.get("layers") orelse return null;
    if (rows != .array or rows.array.items.len != layers) return null;
    for (rows.array.items) |row| {
        if (row != .array or row.array.items.len != experts + 1) return null;
        for (row.array.items) |v| if (v != .integer or v.integer < 0) return null;
    }
    const counts = allocator.alloc([]u64, layers) catch return null;
    for (counts, rows.array.items, 0..) |*dst, row, i| {
        dst.* = allocator.alloc(u64, experts + 1) catch {
            for (counts[0..i]) |done| allocator.free(done);
            allocator.free(counts);
            return null;
        };
        for (row.array.items, dst.*) |v, *c| c.* = @intCast(v.integer);
    }
    return .{ .counts = counts };
}

pub fn readCacheProfile(allocator: std.mem.Allocator, model_dir: []const u8, layers: usize, experts: usize) ?CacheProfile {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return null;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, cache_profile_file, allocator, .limited(16 * 1024 * 1024)) catch return null;
    defer allocator.free(raw);
    return parseCacheProfile(allocator, raw, layers, experts);
}

/// The experts a rate-grouped layer preloads: each pool's most used experts, as many as it has slots, least used first so
/// the most used end up most recent in the pool's LRU.
fn rankedWarm(allocator: std.mem.Allocator, out: *std.ArrayList(u16), gl: *const GroupedLayer, counts: []const u64, drop: ?*const expert_usage.Drop, layer: u16) !void {
    for (0..gl.groups.count) |g| {
        const lo: u16 = @intCast(gl.groups.base[g]);
        const order = try expert_usage.rank(allocator, counts[lo .. lo + gl.groups.experts[g]]);
        defer allocator.free(order);
        var from = order.len;
        var kept: usize = 0;
        while (from > 0 and kept < gl.slots[g]) {
            from -= 1;
            if (drop) |d| if (d.isDropped(layer, lo + order[from])) continue;
            kept += 1;
        }
        for (order[from..]) |o| {
            if (drop) |d| if (d.isDropped(layer, lo + o)) continue;
            try out.append(allocator, lo + o);
        }
    }
}

/// The experts an unranked rate-grouped layer preloads: lowest kept expert IDs per pool, capped at each pool's
/// `gl.slots[g]` and `target` total so no rate group overflows its pool.
fn unrankedGroupedWarm(allocator: std.mem.Allocator, out: *std.ArrayList(u16), gl: *const GroupedLayer, target: usize, drop: ?*const expert_usage.Drop, layer: u16) !void {
    var remaining = target;
    for (0..gl.groups.count) |g| {
        if (remaining == 0) break;
        const lo: u16 = @intCast(gl.groups.base[g]);
        const cap = @min(remaining, gl.slots[g]);
        var taken: usize = 0;
        for (0..gl.groups.experts[g]) |off| {
            if (taken >= cap) break;
            const e: u16 = lo + @as(u16, @intCast(off));
            if (drop) |d| if (d.isDropped(layer, e)) continue;
            try out.append(allocator, e);
            taken += 1;
        }
        remaining -= taken;
    }
}

fn readWarmUsage(allocator: std.mem.Allocator, model_dir: []const u8, layers: usize, experts: usize) ?expert_usage.Usage {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return null;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, expert_usage.file_name, allocator, .limited(16 * 1024 * 1024)) catch return null;
    defer allocator.free(raw);
    return expert_usage.parse(allocator, raw, layers, experts) catch null;
}

/// Splits `total` bytes between layers by decode hits per byte: layer i starts at `floor[i]`, then the layer whose next
/// expert (`mean[i]` bytes, capped at `full[i]`) gains the most hits per byte takes it, until nothing fits. False when
/// the floors alone exceed `total`.
pub fn profileAllot(out: []u64, counts: []const []const u64, mean: []const u64, full: []const u64, floor: []const u64, total: u64) bool {
    var spent: u64 = 0;
    for (out, floor, full) |*o, f, cap| {
        o.* = @min(f, cap);
        spent += o.*;
    }
    if (spent > total) return false;
    while (true) {
        var best: ?usize = null;
        var best_gain: f64 = -1;
        for (out, counts, mean, full, 0..) |o, row, m, cap, i| {
            if (o >= cap or m == 0) continue;
            const step = @min(m, cap - o);
            if (spent + step > total) continue;
            const slot: usize = @intCast(o / m);
            const hits = row[@min(slot, row.len - 2)];
            const gain = @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(step));
            if (gain > best_gain) {
                best = i;
                best_gain = gain;
            }
        }
        const i = best orelse return true;
        const step = @min(mean[i], full[i] - out[i]);
        out[i] += step;
        spent += step;
    }
}

pub fn cacheSplitLine(buf: []u8, profiled: bool, min_slots: u32, max_slots: u32) []const u8 {
    return (if (profiled)
        std.fmt.bufPrint(buf, "[expert-stream] slots per layer: profile ({d}..{d})\n", .{ min_slots, max_slots })
    else
        std.fmt.bufPrint(buf, "[expert-stream] slots per layer: uniform ({d})\n", .{max_slots})) catch buf[0..0];
}

/// Each layer's cache bytes under the pack's profile, indexed by layer, or null for the uniform split: no valid profile,
/// or a routed layer that is not rate-grouped. The layers share the uniform total, so the ledger's bill holds.
fn profiledAllot(allocator: std.mem.Allocator, model_dir: []const u8, store: *const ExpertStore, geometry: Geometry, plan: CachePlan) !?[]u64 {
    const q = if (store.quantized) |*q| q else return null;
    var routed: usize = 0;
    for (0..geometry.layers) |li| {
        if (!store.hasExpertLayer(@intCast(li))) continue;
        if (q.groupsOf(@intCast(li)) == null) return null;
        routed += 1;
    }
    var profile = readCacheProfile(allocator, model_dir, routed, geometry.experts) orelse return null;
    defer profile.deinit(allocator);
    const uniform = @as(u64, plan.slots_per_layer) * plan.expert_bytes;
    const per = try allocator.alloc(u64, 4 * routed);
    defer allocator.free(per);
    const mean = per[0..routed];
    const full = per[routed .. 2 * routed];
    const floor = per[2 * routed .. 3 * routed];
    const split = per[3 * routed ..];
    var r: usize = 0;
    for (0..geometry.layers) |li| {
        const g = if (store.hasExpertLayer(@intCast(li))) q.groupsOf(@intCast(li)).? else continue;
        full[r] = 0;
        for (0..g.count) |gi| full[r] += @as(u64, g.keptOf(gi)) * g.expertBytes(gi, geometry.hidden, geometry.intermediate);
        mean[r] = full[r] / geometry.kept();
        // A quarter of the uniform share keeps a cold layer from thrashing on a prompt unlike the calibration routes.
        floor[r] = @max(g.floorBytes(geometry.hidden, geometry.intermediate), uniform / 4);
        r += 1;
    }
    if (!profileAllot(split, profile.counts, mean, full, floor, uniform * routed)) return null;
    const out = try allocator.alloc(u64, geometry.layers);
    @memset(out, 0);
    r = 0;
    for (0..geometry.layers) |li| {
        if (!store.hasExpertLayer(@intCast(li))) continue;
        out[li] = split[r];
        r += 1;
    }
    return out;
}

pub const FILL_WORKERS: usize = 4;
pub const COALESCE_MAX: u64 = 64 * 1024 * 1024;

pub const BREAKDOWN_EVERY: u64 = 64;

/// Leases one prepared route holds: a split route leases its layer's cache and the union workspace.
const HELD_MAX: usize = 2 * quant.component_count;
const PENDING_READERS_MAX: usize = 2 * HELD_MAX;

pub const RouteDetail = struct {
    build_ns: u64 = 0,
    x_wait_ns: u64 = 0,
    ids_wait_ns: u64 = 0,
    read_ns: u64 = 0,

    pub fn totalNs(self: RouteDetail) u64 {
        return self.build_ns +| self.x_wait_ns +| self.ids_wait_ns +| self.read_ns;
    }
};

pub const RouteClass = struct {
    layers: u32 = 0,
    build_ns: u64 = 0,
    x_wait_ns: u64 = 0,
    ids_wait_ns: u64 = 0,
    read_ns: u64 = 0,

    fn add(self: *RouteClass, detail: RouteDetail) void {
        self.layers += 1;
        self.build_ns +|= detail.build_ns;
        self.x_wait_ns +|= detail.x_wait_ns;
        self.ids_wait_ns +|= detail.ids_wait_ns;
        self.read_ns +|= detail.read_ns;
    }
};

pub const Breakdown = struct {
    forward: u64 = 0,
    rows: usize = 0,
    wall_ns: u64 = 0,
    route_ns: u64 = 0,
    fill_ns: u64 = 0,
    compute_ns: u64 = 0,
    fill_bytes: u64 = 0,
    hits: u64 = 0,
    union_members: u64 = 0,
    copy_ns: u64 = 0,
    unions: u64 = 0,
    hosted_ns: u64 = 0,
    route_linear: RouteClass = .{},
    route_full: RouteClass = .{},
    probe: bool = false,

    pub fn otherNs(self: Breakdown) u64 {
        const accounted = self.route_ns +| self.fill_ns +| self.compute_ns +| self.copy_ns;
        return if (self.wall_ns > accounted) self.wall_ns - accounted else 0;
    }
};

/// Cooperative fill-wait yield hook armed by the scheduler around a streamed model's prefill or decode forward.
/// When an SSD fill is in flight and another resident model has ready narrow decoding slots, the inference thread
/// suspends the active execution context and runs hosted narrow decode ticks of that other model until the fill
/// completes or no ready hosted slots remain. Zero overhead when unarmed or when `has_ready` returns false.
pub const FillWaitHook = struct {
    ctx: *anyopaque,
    host_model: usize,
    has_ready: *const fn (*anyopaque, usize) bool,
    /// Runs one hosted narrow decode tick of another model and returns its wall-clock duration in nanoseconds,
    /// or null if no eligible hosted slot ran.
    yield_tick: *const fn (*anyopaque, usize) ?u64,
    /// Reports wall-clock nanoseconds by which hosted ticks extended a fill wait past the background SSD read.
    note_overshoot: ?*const fn (*anyopaque, u64) void = null,
};

pub const FillWaitGuard = struct {
    prev: ?FillWaitHook,

    pub fn end(self: FillWaitGuard) void {
        active_fill_wait_hook = self.prev;
    }
};

threadlocal var active_fill_wait_hook: ?FillWaitHook = null;

pub fn armFillWaitHook(hook: FillWaitHook) FillWaitGuard {
    const prev = active_fill_wait_hook;
    active_fill_wait_hook = hook;
    return .{ .prev = prev };
}

pub fn activeFillWaitHook() ?FillWaitHook {
    return active_fill_wait_hook;
}

pub const Options = struct {
    io_workers: usize = FILL_WORKERS,
    bounce_size: usize = 64 * 1024 * 1024,
    layout: quant.Layout = .bf16_fused,
    /// A drop the engine frees with itself once `initWithOptions` returns; `geometry.drop` must point at it.
    drop_owned: ?*expert_usage.Drop = null,
    /// Rate-grouped trellis tiles land in the pools in `layout.tileMajor` order, which the rate-group kernels read.
    tile_major: bool = false,
    /// Decode-width picks score an expert the layer's cache lacks this much lower (`ModelConfig.expertCacheBias`, 0 =
    /// exact), in the router's own score units; an arch whose `ExpertStreamTraits.cache_bias` is set reads it. The weights
    /// stay the unbiased scores.
    cache_bias: f32 = 0,
    /// When true on a resident pack, skip the synchronous `loadResident()` during `initWithOptions` so the caller can
    /// overlap it via `startAsyncResidentLoad()` / `awaitAsyncResidentLoad()`.
    defer_resident_load: bool = false,
    /// Pre-opened checkpoint catalog to avoid re-reading `index.json` and shard headers.
    catalog: ?*const CheckpointCatalog = null,
};

pub const Binding = struct {
    expert: u16,
    slot: ?u16,
    hit: bool,
};

pub const GroupResolution = struct {
    union_ids: []u16,
    remapped: []u16,
    bindings: []Binding,
    hits: usize,
    misses: usize,
    declined: usize,
    workspace: bool,

    pub fn deinit(self: *GroupResolution, allocator: std.mem.Allocator) void {
        allocator.free(self.union_ids);
        allocator.free(self.remapped);
        allocator.free(self.bindings);
        self.* = undefined;
    }
};

pub const RouteScratch = struct {
    // Indexed by expert count (grown up to `max_experts = self.geometry.experts`, never sized by `picks`).
    last: []usize = &.{},
    counts: []u32 = &.{},
    union_slots: []u16 = &.{},
    position: []i32 = &.{},
    to_slot: []u16 = &.{},
    // Append-only regions sized by `picks` across rate groups.
    local: std.ArrayList(u16) = .empty,
    order: std.ArrayList(usize) = .empty,
    union_ids: std.ArrayList(u16) = .empty,
    bindings: std.ArrayList(Binding) = .empty,
    remapped: std.ArrayList(u16) = .empty,
    // Fill miss staging (written after `resolveInto`; sized up to `min(picks, max_experts) * quant.component_count`).
    spans: std.ArrayList(io_mod.FillSpan) = .empty,
    scale_reads: std.ArrayList(ScaleRead) = .empty,
    in_route: bool = false,

    fn ensureSlice(comptime T: type, allocator: std.mem.Allocator, buf: *[]T, need: usize) !void {
        if (buf.*.len >= need) return;
        const fresh = try allocator.alloc(T, need);
        if (buf.*.len != 0) allocator.free(buf.*);
        buf.* = fresh;
    }

    /// Resets scratch cursors and reserves worst-case capacities so `resolveInto` never resizes or fails mid-route.
    pub fn begin(self: *RouteScratch, allocator: std.mem.Allocator, picks: usize, max_experts: usize) !void {
        std.debug.assert(!self.in_route);
        self.local.clearRetainingCapacity();
        self.order.clearRetainingCapacity();
        self.union_ids.clearRetainingCapacity();
        self.bindings.clearRetainingCapacity();
        self.remapped.clearRetainingCapacity();
        self.spans.clearRetainingCapacity();
        self.scale_reads.clearRetainingCapacity();

        try ensureSlice(usize, allocator, &self.last, max_experts);
        try ensureSlice(u32, allocator, &self.counts, max_experts);
        try ensureSlice(u16, allocator, &self.union_slots, max_experts);
        try ensureSlice(i32, allocator, &self.position, max_experts);
        try ensureSlice(u16, allocator, &self.to_slot, max_experts);

        try self.local.ensureTotalCapacity(allocator, picks);
        try self.order.ensureTotalCapacity(allocator, picks);
        try self.union_ids.ensureTotalCapacity(allocator, picks);
        try self.bindings.ensureTotalCapacity(allocator, picks);
        try self.remapped.ensureTotalCapacity(allocator, picks);

        self.in_route = true;
    }

    pub fn end(self: *RouteScratch) void {
        std.debug.assert(self.in_route);
        self.in_route = false;
    }

    pub fn deinit(self: *RouteScratch, allocator: std.mem.Allocator) void {
        if (self.last.len != 0) allocator.free(self.last);
        if (self.counts.len != 0) allocator.free(self.counts);
        if (self.union_slots.len != 0) allocator.free(self.union_slots);
        if (self.position.len != 0) allocator.free(self.position);
        if (self.to_slot.len != 0) allocator.free(self.to_slot);
        self.local.deinit(allocator);
        self.order.deinit(allocator);
        self.union_ids.deinit(allocator);
        self.bindings.deinit(allocator);
        self.remapped.deinit(allocator);
        self.spans.deinit(allocator);
        self.scale_reads.deinit(allocator);
        self.* = undefined;
    }
};

pub const MAX_PICK_TOLERANCE: f32 = 0.6;

pub var pick_tolerance: f32 = 0;

pub fn parsePickTolerance(raw: []const u8) error{InvalidPickTolerance}!f32 {
    const value = std.fmt.parseFloat(f32, raw) catch return error.InvalidPickTolerance;
    if (!(value >= 0) or value > MAX_PICK_TOLERANCE) return error.InvalidPickTolerance;
    return value;
}

pub const MAX_CACHE_BIAS: f32 = @import("model_settings.zig").expert_cache_bias_max;

pub fn parseCacheBias(raw: []const u8) error{InvalidCacheBias}!f32 {
    const value = std.fmt.parseFloat(f32, raw) catch return error.InvalidCacheBias;
    if (!(value >= 0) or value > MAX_CACHE_BIAS) return error.InvalidCacheBias;
    return value;
}

/// The pick-score penalty of each expert: 0 where the cache holds it ready (`host_map` slot >= 0), -`bias` elsewhere.
pub fn biasPenalty(host_map: []const i32, bias: f32, out: []f32) void {
    for (out, host_map) |*v, slot| v.* = if (slot >= 0) 0 else -bias;
}

pub const PICK_STARVE_LIMIT: u8 = 3;

/// The line for a lossy pick asked of a resident load: every expert is pooled, so no route misses and none is swapped.
pub fn pickInertLine(resident: bool, tolerance: f32) ?[]const u8 {
    if (!resident or tolerance <= 0) return null;
    return "[expert-swap] --expert-pick-tolerance has no effect: every routed expert is resident, so nothing misses";
}

pub fn substituteMisses(ids: []u16, logits: []const f32, cached: []const bool, tolerance: f32, k: usize, taken: []bool, loading: []bool, starved: []u8) u32 {
    if (!(tolerance > 0) or k == 0 or k > 32) return 0;
    const experts = cached.len;
    const floor_gap: f32 = @log(1.0 - @min(tolerance, MAX_PICK_TOLERANCE));
    @memset(loading[0..experts], false);
    var swapped: u32 = 0;
    var row: usize = 0;
    while ((row + 1) * k <= ids.len) : (row += 1) {
        const row_ids = ids[row * k ..][0..k];
        const row_logits = logits[row * experts ..][0..experts];
        var order: [32]u8 = undefined;
        var misses: usize = 0;
        for (row_ids, 0..) |expert, pos| {
            if (cached[expert] or loading[expert]) continue;
            var at = misses;
            while (at > 0 and row_logits[row_ids[order[at - 1]]] < row_logits[expert]) : (at -= 1) order[at] = order[at - 1];
            order[at] = @intCast(pos);
            misses += 1;
        }
        if (misses == 0) continue;
        @memset(taken[0..experts], false);
        for (row_ids) |expert| taken[expert] = true;
        for (order[0..misses]) |pos| {
            const missed = row_ids[pos];
            if (starved[missed] >= PICK_STARVE_LIMIT) {
                starved[missed] = 0;
                loading[missed] = true;
                continue;
            }
            var best: ?usize = null;
            var best_logit: f32 = -std.math.inf(f32);
            for (0..experts) |candidate| {
                if (taken[candidate] or !(cached[candidate] or loading[candidate])) continue;
                const logit = row_logits[candidate];
                if (!(logit - row_logits[missed] >= floor_gap) or !(logit > best_logit)) continue;
                best = candidate;
                best_logit = logit;
            }
            if (best) |pick| {
                taken[pick] = true;
                row_ids[pos] = @intCast(pick);
                starved[missed] +|= 1;
                swapped += 1;
            } else {
                starved[missed] = 0;
                loading[missed] = true;
            }
        }
    }
    return swapped;
}

pub const GroupCache = struct {
    allocator: std.mem.Allocator,
    expert_to_slot: []i32,
    slot_to_expert: []u16,
    ages: []u64,
    ready: []bool,
    swap_starved: []u8,
    tick: u64 = 0,

    fn empty(allocator: std.mem.Allocator) GroupCache {
        return .{
            .allocator = allocator,
            .expert_to_slot = &.{},
            .slot_to_expert = &.{},
            .ages = &.{},
            .ready = &.{},
            .swap_starved = &.{},
        };
    }

    pub fn init(allocator: std.mem.Allocator, capacity: u16, expert_count: u16) !GroupCache {
        if (capacity == 0 or capacity > expert_count) return error.InvalidCacheCapacity;
        const expert_to_slot = try allocator.alloc(i32, expert_count);
        errdefer allocator.free(expert_to_slot);
        const slot_to_expert = try allocator.alloc(u16, capacity);
        errdefer allocator.free(slot_to_expert);
        const ages = try allocator.alloc(u64, capacity);
        errdefer allocator.free(ages);
        const ready = try allocator.alloc(bool, capacity);
        errdefer allocator.free(ready);
        const swap_starved = try allocator.alloc(u8, expert_count);
        @memset(swap_starved, 0);
        @memset(expert_to_slot, -1);
        @memset(slot_to_expert, std.math.maxInt(u16));
        @memset(ages, 0);
        @memset(ready, false);
        return .{ .allocator = allocator, .expert_to_slot = expert_to_slot, .slot_to_expert = slot_to_expert, .ages = ages, .ready = ready, .swap_starved = swap_starved };
    }

    pub fn deinit(self: *GroupCache) void {
        self.allocator.free(self.expert_to_slot);
        self.allocator.free(self.slot_to_expert);
        self.allocator.free(self.ages);
        self.allocator.free(self.ready);
        self.allocator.free(self.swap_starved);
        self.* = undefined;
    }

    pub fn cachedMask(self: *const GroupCache, out: []bool) void {
        for (out, 0..) |*flag, expert| {
            const raw_slot = if (expert < self.expert_to_slot.len) self.expert_to_slot[expert] else -1;
            flag.* = raw_slot >= 0 and self.ready[@intCast(raw_slot)];
        }
    }

    pub fn markReady(self: *GroupCache, slot: u16) void {
        self.ready[slot] = true;
    }

    fn collectReady(self: *const GroupCache, out: []u16) []u16 {
        var n: usize = 0;
        for (self.slot_to_expert, self.ready) |e, r| {
            if (r and e != std.math.maxInt(u16) and n < out.len) {
                out[n] = e;
                n += 1;
            }
        }
        return out[0..n];
    }

    fn invalidateUnready(self: *GroupCache) void {
        for (self.ready, 0..) |flag, i| {
            if (!flag) self.evict(@intCast(i));
        }
    }

    fn evict(self: *GroupCache, slot: u16) void {
        const old = self.slot_to_expert[slot];
        if (old != std.math.maxInt(u16)) self.expert_to_slot[old] = -1;
        self.slot_to_expert[slot] = std.math.maxInt(u16);
        self.ready[slot] = false;
        self.ages[slot] = 0;
    }

    fn touch(self: *GroupCache, slot: u16) void {
        self.tick +%= 1;
        if (self.tick == 0) self.tick = 1;
        self.ages[slot] = self.tick;
    }

    fn victim(self: *const GroupCache) u16 {
        var best: u16 = 0;
        for (self.slot_to_expert, 0..) |expert, i| {
            if (expert == std.math.maxInt(u16)) return @intCast(i);
            if (self.ages[i] < self.ages[best]) best = @intCast(i);
        }
        return best;
    }

    fn admit(self: *GroupCache, expert: u16) u16 {
        const slot = self.victim();
        const old = self.slot_to_expert[slot];
        if (old != std.math.maxInt(u16)) self.expert_to_slot[old] = -1;
        self.slot_to_expert[slot] = expert;
        self.expert_to_slot[expert] = slot;
        self.ready[slot] = false;
        self.touch(slot);
        return slot;
    }

    /// Valid until the scratch's next `begin`. When `!workspace`, `union_slots` memset and `remapped` population are skipped.
    pub fn resolveInto(self: *GroupCache, scratch: *RouteScratch, occurrences: []const u16) error{ExpertOutOfRange}!GroupResolution {
        return self.resolveIntoImpl(scratch, occurrences, false);
    }

    fn resolveIntoImpl(self: *GroupCache, scratch: *RouteScratch, occurrences: []const u16, always_remap: bool) error{ExpertOutOfRange}!GroupResolution {
        std.debug.assert(scratch.in_route);
        const expert_count = self.expert_to_slot.len;
        std.debug.assert(scratch.last.len >= expert_count);
        std.debug.assert(scratch.counts.len >= expert_count);
        std.debug.assert(scratch.union_ids.capacity - scratch.union_ids.items.len >= occurrences.len);
        std.debug.assert(scratch.bindings.capacity - scratch.bindings.items.len >= occurrences.len);
        std.debug.assert(scratch.order.capacity >= occurrences.len);

        const last = scratch.last[0..expert_count];
        @memset(last, std.math.maxInt(usize));
        const counts = scratch.counts[0..expert_count];
        @memset(counts, 0);
        for (occurrences, 0..) |expert, i| {
            if (expert >= expert_count) return error.ExpertOutOfRange;
            last[expert] = i;
            counts[expert] += 1;
        }

        const union_start = scratch.union_ids.items.len;
        for (occurrences, 0..) |expert, i| {
            if (last[expert] == i) scratch.union_ids.appendAssumeCapacity(expert);
        }
        const union_ids = scratch.union_ids.items[union_start..];

        const bindings_start = scratch.bindings.items.len;
        var hits: usize = 0;
        var misses: usize = 0;
        for (union_ids) |expert| {
            const raw_slot = self.expert_to_slot[expert];
            if (raw_slot >= 0 and self.ready[@intCast(raw_slot)]) {
                const slot: u16 = @intCast(raw_slot);
                scratch.bindings.appendAssumeCapacity(.{ .expert = expert, .slot = slot, .hit = true });
                self.touch(slot);
                hits += 1;
            } else {
                if (raw_slot >= 0) self.evict(@intCast(raw_slot));
                scratch.bindings.appendAssumeCapacity(.{ .expert = expert, .slot = null, .hit = false });
                misses += 1;
            }
        }
        const bindings = scratch.bindings.items[bindings_start..];

        const workspace = union_ids.len > self.slot_to_expert.len;
        const admission_cap = self.slot_to_expert.len - hits;
        const admit_count = @min(admission_cap, misses);
        scratch.order.clearRetainingCapacity();
        for (bindings, 0..) |binding, i| {
            if (binding.hit) continue;
            scratch.order.appendAssumeCapacity(i);
        }
        const order = scratch.order.items;
        if (workspace) {
            const Sorter = struct {
                counts: []const u32,
                bindings: []const Binding,
                fn less(ctx: @This(), a: usize, b: usize) bool {
                    const ca = ctx.counts[ctx.bindings[a].expert];
                    const cb = ctx.counts[ctx.bindings[b].expert];
                    if (ca != cb) return ca > cb;
                    return a < b;
                }
            };
            std.sort.pdq(usize, order, Sorter{ .counts = counts, .bindings = bindings }, Sorter.less);
        }
        if (workspace) {
            var taken = admit_count;
            while (taken > 0) {
                taken -= 1;
                const i = order[taken];
                bindings[i].slot = self.admit(bindings[i].expert);
            }
        } else {
            for (order[0..admit_count]) |i| bindings[i].slot = self.admit(bindings[i].expert);
        }

        var remapped: []u16 = &.{};
        if (workspace or always_remap) {
            std.debug.assert(scratch.union_slots.len >= expert_count);
            std.debug.assert(scratch.remapped.capacity - scratch.remapped.items.len >= occurrences.len);
            const union_slots = scratch.union_slots[0..expert_count];
            @memset(union_slots, std.math.maxInt(u16));
            for (union_ids, 0..) |expert, i| union_slots[expert] = @intCast(i);
            const remapped_start = scratch.remapped.items.len;
            for (occurrences) |expert| scratch.remapped.appendAssumeCapacity(union_slots[expert]);
            remapped = scratch.remapped.items[remapped_start..];
        }

        return .{
            .union_ids = union_ids,
            .remapped = remapped,
            .bindings = bindings,
            .hits = hits,
            .misses = misses,
            .declined = misses - admit_count,
            .workspace = workspace,
        };
    }

    pub fn resolve(self: *GroupCache, allocator: std.mem.Allocator, occurrences: []const u16) !GroupResolution {
        var scratch: RouteScratch = .{};
        defer scratch.deinit(allocator);
        try scratch.begin(allocator, occurrences.len, self.expert_to_slot.len);
        defer scratch.end();
        const borrowed = try self.resolveIntoImpl(&scratch, occurrences, true);
        const union_ids = try allocator.dupe(u16, borrowed.union_ids);
        errdefer allocator.free(union_ids);
        const remapped = try allocator.dupe(u16, borrowed.remapped);
        errdefer allocator.free(remapped);
        const bindings = try allocator.dupe(Binding, borrowed.bindings);
        return .{
            .union_ids = union_ids,
            .remapped = remapped,
            .bindings = bindings,
            .hits = borrowed.hits,
            .misses = borrowed.misses,
            .declined = borrowed.declined,
            .workspace = borrowed.workspace,
        };
    }
};

pub const Geometry = quant.Geometry;

pub const Component = enum(u1) {
    gate_up,
    down,
};

pub const SourceSpan = quant.SourceSpan;

const SourceFile = struct {
    name: []u8,
    fd: std.c.fd_t,
};

pub const readExact = io_mod.readExact;

fn tensorLayoutFromCatalog(catalog: *const CheckpointCatalog, shard_name: []const u8, key: []const u8, shape_expected: [3]u64) !TensorLayout {
    const shard = catalog.shardByName(shard_name) orelse return error.MissingExpertShard;
    const entry = catalog.get(key) orelse return error.MissingExpertTensor;
    if (!std.mem.eql(u8, catalog.shardOf(entry).name, shard_name)) return error.MissingExpertTensor;
    const region = io_mod.tensorRegionFromEntry(shard, entry) catch return error.InvalidExpertTensor;
    if (region.dtype != .bf16 or region.rank != 3 or !std.mem.eql(u64, region.shape[0..3], &shape_expected)) return error.InvalidExpertTensor;
    if (region.tensor_bytes != 2 * shape_expected[0] * shape_expected[1] * shape_expected[2]) return error.InvalidExpertTensor;
    return .{ .data_offset = region.data_offset, .tensor_offset = region.tensor_offset, .tensor_bytes = region.tensor_bytes, .experts = @intCast(shape_expected[0]) };
}

pub const SlabSpec = struct {
    rows: u32,
    cols: u32,
    dtype: mlx.mlx_dtype,
    elem_bytes: u8,
    slot_bytes: u64,
    exl3: bool = false,
    packed_n: u32 = 0,
};

pub const ExpertStore = struct {
    allocator: std.mem.Allocator,
    geometry: Geometry,
    files: []SourceFile,
    spans: []SourceSpan,
    quantized: ?quant.QuantStore = null,

    fn sourceIndex(self: *const ExpertStore, layer: u16, expert: u16, component: Component) usize {
        return (@as(usize, layer) * self.geometry.experts + expert) * 2 + @backingInt(component);
    }

    pub fn span(self: *const ExpertStore, layer: u16, expert: u16, component: Component) SourceSpan {
        return self.spans[self.sourceIndex(layer, expert, component)];
    }

    pub fn layout(self: *const ExpertStore) quant.Layout {
        return if (self.quantized) |*q| q.layout else .bf16_fused;
    }

    pub fn componentCount(self: *const ExpertStore) usize {
        return if (self.quantized == null) 2 else quant.component_count;
    }

    pub fn spanAt(self: *const ExpertStore, layer: u16, expert: u16, ci: usize) SourceSpan {
        if (self.quantized) |*q| return q.span(layer, expert, @fromBackingInt(@intCast(ci)));
        return self.spans[(@as(usize, layer) * self.geometry.experts + expert) * 2 + ci];
    }

    pub fn hasExpertLayer(self: *const ExpertStore, layer: u16) bool {
        if (self.quantized) |*q| return q.hasExpertLayer(layer);
        return layer < self.geometry.layers and layer >= self.geometry.first_moe_layer;
    }

    pub fn componentPresent(self: *const ExpertStore, ci: usize) bool {
        if (self.quantized) |*q| return q.componentPresent(@fromBackingInt(@intCast(ci)));
        return ci < 2;
    }

    pub fn slabSpec(self: *const ExpertStore, ci: usize) SlabSpec {
        if (self.quantized) |*q| {
            const c: quant.Component = @fromBackingInt(@intCast(ci));
            const dtype: mlx.mlx_dtype = switch (q.dtypeOf(c)) {
                .bf16 => .bfloat16,
                .f16 => .float16,
                .u16 => .uint16,
                .u8, .f8e4m3 => .uint8,
                .u32 => .uint32,
                .f32 => .float32,
                .other => .bfloat16,
            };
            const elem: u8 = switch (q.dtypeOf(c)) {
                .u8, .f8e4m3 => 1,
                .u32, .f32 => 4,
                .bf16, .f16, .u16 => 2,
                .other => 0,
            };
            return .{ .rows = q.rowsOf(c), .cols = q.colsOf(c), .dtype = dtype, .elem_bytes = elem, .slot_bytes = q.slotBytes(c), .exl3 = q.layout == .exl3_k4, .packed_n = q.packed_n[ci] };
        }
        const rows: u32 = if (ci == 0) 2 * self.geometry.intermediate else self.geometry.hidden;
        const cols: u32 = if (ci == 0) self.geometry.hidden else self.geometry.intermediate;
        return .{ .rows = rows, .cols = cols, .dtype = .bfloat16, .elem_bytes = 2, .slot_bytes = @as(u64, rows) * cols * 2 };
    }

    pub fn slabSpecAt(self: *const ExpertStore, layer: u16, ci: usize) SlabSpec {
        var spec = self.slabSpec(ci);
        if (!spec.exl3) return spec;
        spec.slot_bytes = self.spanAt(layer, 0, ci).len;
        if (spec.packed_n != 0) {
            const tiles = @as(u64, spec.rows) * (spec.cols / spec.packed_n);
            spec.packed_n = @intCast(spec.slot_bytes / (tiles * spec.elem_bytes));
            spec.cols = @intCast(spec.slot_bytes / (spec.rows * spec.elem_bytes));
        }
        return spec;
    }

    pub fn perExpertBytes(self: *const ExpertStore) u64 {
        if (self.quantized) |*q| return q.expertBytes();
        var total: u64 = 0;
        for (0..2) |ci| total += self.slabSpec(ci).slot_bytes;
        return total;
    }

    pub fn fileCount(self: *const ExpertStore) usize {
        if (self.quantized) |*q| return q.files.len;
        return self.files.len;
    }

    pub fn fdAt(self: *const ExpertStore, i: usize) std.c.fd_t {
        if (self.quantized) |*q| return q.files[i].fd;
        return self.files[i].fd;
    }

    pub fn openLayoutFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry, chosen: quant.Layout) !ExpertStore {
        if (chosen == .bf16_fused) return openFromCatalog(allocator, catalog, geometry);
        const q = try quant.QuantStore.openForLayoutFromCatalog(allocator, catalog, geometry, chosen);
        return .{ .allocator = allocator, .geometry = geometry, .files = &.{}, .spans = &.{}, .quantized = q };
    }

    pub fn openLayout(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, chosen: quant.Layout) !ExpertStore {
        if (CheckpointCatalog.currentFor(model_dir)) |cat| {
            return openLayoutFromCatalog(allocator, cat, geometry, chosen);
        }
        if (chosen == .bf16_fused) return open(allocator, model_dir, geometry);
        const q = try quant.QuantStore.openForLayout(allocator, model_dir, geometry, chosen);
        return .{ .allocator = allocator, .geometry = geometry, .files = &.{}, .spans = &.{}, .quantized = q };
    }

    pub fn openFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, geometry: Geometry) !ExpertStore {
        if (geometry.drop_n != 0) return error.ExpertDropUnsupported;
        if (geometry.layers == 0 or geometry.experts == 0 or geometry.hidden == 0 or geometry.intermediate == 0) return error.InvalidExpertGeometry;
        if (!catalog.has_index) return if (catalog.index_raw != null) error.InvalidSafetensorsIndex else error.FileNotFound;
        const weight_map = &catalog.weight_map;

        var files_list: std.ArrayList(SourceFile) = .empty;
        errdefer {
            for (files_list.items) |file| {
                _ = std.c.close(file.fd);
                allocator.free(file.name);
            }
            files_list.deinit(allocator);
        }
        const span_count = std.math.mul(usize, std.math.mul(usize, geometry.layers, geometry.experts) catch return error.InvalidExpertGeometry, 2) catch return error.InvalidExpertGeometry;
        const spans = try allocator.alloc(SourceSpan, span_count);
        errdefer allocator.free(spans);

        const openSource = struct {
            fn call(a: std.mem.Allocator, list: *std.ArrayList(SourceFile), dir_path: []const u8, name: []const u8) !u16 {
                for (list.items, 0..) |file, i| {
                    if (std.mem.eql(u8, file.name, name)) return @intCast(i);
                }
                if (list.items.len >= std.math.maxInt(u16)) return error.TooManyExpertShards;
                const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, name }, 0);
                defer a.free(path);
                const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
                if (fd < 0) return error.MissingExpertShard;
                errdefer _ = std.c.close(fd);
                _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
                const owned_name = try a.dupe(u8, name);
                errdefer a.free(owned_name);
                try list.append(a, .{ .name = owned_name, .fd = fd });
                return @intCast(list.items.len - 1);
            }
        }.call;

        var key_buf: [192]u8 = undefined;
        @memset(spans, .{ .file = 0, .offset = 0, .len = 0 });
        for (geometry.first_moe_layer..geometry.layers) |layer_usize| {
            const layer: u16 = @intCast(layer_usize);
            const gate_key = std.fmt.bufPrint(&key_buf, "{s}{d}.mlp.experts.gate_up_proj", .{ geometry.fused_prefix, layer }) catch return error.InvalidExpertGeometry;
            const gate_shard = weight_map.get(gate_key) orelse return error.MissingExpertTensor;
            const gate_layout = try tensorLayoutFromCatalog(catalog, gate_shard, gate_key, .{ geometry.experts, 2 * @as(u64, geometry.intermediate), geometry.hidden });
            const gate_file = try openSource(allocator, &files_list, catalog.dir_path, gate_shard);

            const down_key = std.fmt.bufPrint(&key_buf, "{s}{d}.mlp.experts.down_proj", .{ geometry.fused_prefix, layer }) catch return error.InvalidExpertGeometry;
            const down_shard = weight_map.get(down_key) orelse return error.MissingExpertTensor;
            const down_layout = try tensorLayoutFromCatalog(catalog, down_shard, down_key, .{ geometry.experts, geometry.hidden, geometry.intermediate });
            const down_file = try openSource(allocator, &files_list, catalog.dir_path, down_shard);

            for (0..geometry.experts) |expert_usize| {
                const expert: u16 = @intCast(expert_usize);
                const gate_span = try gate_layout.expertSpan(expert);
                const down_span = try down_layout.expertSpan(expert);
                const base = (@as(usize, layer) * geometry.experts + expert) * 2;
                spans[base] = .{ .file = gate_file, .offset = gate_span.offset, .len = gate_span.len };
                spans[base + 1] = .{ .file = down_file, .offset = down_span.offset, .len = down_span.len };
            }
        }

        return .{ .allocator = allocator, .geometry = geometry, .files = try files_list.toOwnedSlice(allocator), .spans = spans };
    }

    pub fn open(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry) !ExpertStore {
        if (geometry.drop_n != 0) return error.ExpertDropUnsupported;
        if (geometry.layers == 0 or geometry.experts == 0 or geometry.hidden == 0 or geometry.intermediate == 0) return error.InvalidExpertGeometry;
        if (CheckpointCatalog.currentFor(model_dir)) |cat| {
            return openFromCatalog(allocator, cat, geometry);
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        var cat = CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .require_index = true }) catch |err| return switch (err) {
            error.SafetensorsTensorOutOfBounds => error.ExpertTensorOutOfBounds,
            error.SafetensorsHeaderTooLarge,
            error.InvalidSafetensorsHeader,
            error.SafetensorsPayloadMismatch,
            error.SafetensorsUnexpectedEof,
            => error.InvalidExpertTensor,
            else => err,
        };
        defer cat.deinit();
        return openFromCatalog(allocator, &cat, geometry);
    }

    pub fn deinit(self: *ExpertStore) void {
        if (self.quantized) |*q| q.deinit();
        for (self.files) |file| {
            _ = std.c.close(file.fd);
            self.allocator.free(file.name);
        }
        if (self.files.len != 0) self.allocator.free(self.files);
        if (self.spans.len != 0) self.allocator.free(self.spans);
        self.* = undefined;
    }

    pub fn readSpan(self: *const ExpertStore, span_value: SourceSpan, dst: []u8) !void {
        if (span_value.file >= self.files.len or span_value.len != dst.len) return error.InvalidExpertRead;
        try readExact(self.files[span_value.file].fd, dst, span_value.offset);
    }

    pub fn readExpert(self: *const ExpertStore, layer: u16, expert: u16, dst: []u8) !void {
        if (layer >= self.geometry.layers or expert >= self.geometry.experts) return error.ExpertOutOfRange;
        const gate = self.span(layer, expert, .gate_up);
        const down = self.span(layer, expert, .down);
        if (dst.len != gate.len + down.len) return error.InvalidExpertRead;
        try self.readSpan(gate, dst[0..@intCast(gate.len)]);
        try self.readSpan(down, dst[@intCast(gate.len)..]);
    }
};

const TableRegion = struct {
    offset: u64,
    rows: u64,
    dim: u32,
};

fn tensor2dRegionFromCatalog(catalog: *const CheckpointCatalog, shard_name: []const u8, key: []const u8) !TableRegion {
    const shard = catalog.shardByName(shard_name) orelse return error.MissingNgramShard;
    const entry = catalog.get(key) orelse return error.MissingNgramTensor;
    if (!std.mem.eql(u8, catalog.shardOf(entry).name, shard_name)) return error.MissingNgramTensor;
    const region = io_mod.tensorRegionFromEntry(shard, entry) catch return error.InvalidNgramTensor;
    if (region.dtype != .bf16 or region.rank != 2 or region.shape[1] > std.math.maxInt(u32)) return error.InvalidNgramTensor;
    if (region.tensor_bytes != 2 * region.shape[0] * region.shape[1]) return error.InvalidNgramTensor;
    return .{ .offset = region.data_offset + region.tensor_offset, .rows = region.shape[0], .dim = @intCast(region.shape[1]) };
}

const TableShard = struct {
    file: u16,
    offset: u64,
};

const NgramKey = struct {
    layer: u16,
    shard: u16,
};

fn ngramKey(key: []const u8) !?NgramKey {
    const prefix = "model.language_model.layers.";
    const middle = ".ple.ple_embedding.ngram_embedding.shard_";
    const suffix = ".weight";
    if (!std.mem.startsWith(u8, key, prefix) or !std.mem.endsWith(u8, key, suffix)) return null;
    const body = key[prefix.len .. key.len - suffix.len];
    const split = std.mem.indexOf(u8, body, middle) orelse return null;
    const layer = std.fmt.parseInt(u16, body[0..split], 10) catch return error.InvalidNgramTensorKey;
    const shard = std.fmt.parseInt(u16, body[split + middle.len ..], 10) catch return error.InvalidNgramTensorKey;
    return .{ .layer = layer, .shard = shard };
}

pub const Bf16NgramStore = struct {
    allocator: std.mem.Allocator,
    files: []SourceFile,
    shards: []TableShard,
    rows_per_shard: u64,
    rows: u64,
    dim: u32,

    pub fn openFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog) !Bf16NgramStore {
        if (!catalog.has_index) return if (catalog.index_raw != null) error.InvalidSafetensorsIndex else error.FileNotFound;
        const weight_map = &catalog.weight_map;

        var table_layer: ?u16 = null;
        var table_shards: usize = 0;
        var max_shard: u16 = 0;
        var weight_it = weight_map.iterator();
        while (weight_it.next()) |entry| {
            const parsed_key = try ngramKey(entry.key_ptr.*) orelse continue;
            if (table_layer) |layer| {
                if (layer != parsed_key.layer) return error.MultipleNgramLayers;
            } else {
                table_layer = parsed_key.layer;
            }
            max_shard = @max(max_shard, parsed_key.shard);
            table_shards += 1;
        }
        const layer = table_layer orelse return error.MissingNgramTensor;
        const shard_count_usize = @as(usize, max_shard) + 1;
        if (table_shards != shard_count_usize or shard_count_usize > std.math.maxInt(u16)) return error.InvalidNgramShardCount;
        const shard_count: u16 = @intCast(shard_count_usize);

        var files_list: std.ArrayList(SourceFile) = .empty;
        errdefer {
            for (files_list.items) |file| {
                _ = std.c.close(file.fd);
                allocator.free(file.name);
            }
            files_list.deinit(allocator);
        }
        const shards = try allocator.alloc(TableShard, shard_count);
        errdefer allocator.free(shards);
        var rows_per_shard: u64 = 0;
        var dim: u32 = 0;
        var key_buf: [192]u8 = undefined;
        for (0..shard_count) |shard_usize| {
            const key = std.fmt.bufPrint(&key_buf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer, shard_usize }) catch return error.NameTooLong;
            const shard_name = weight_map.get(key) orelse return error.MissingNgramTensor;
            const region = try tensor2dRegionFromCatalog(catalog, shard_name, key);
            var file_index: ?u16 = null;
            for (files_list.items, 0..) |file, i| {
                if (std.mem.eql(u8, file.name, shard_name)) {
                    file_index = @intCast(i);
                    break;
                }
            }
            if (file_index == null) {
                const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ catalog.dir_path, shard_name }, 0);
                defer allocator.free(path);
                const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
                if (fd < 0) return error.MissingNgramShard;
                errdefer _ = std.c.close(fd);
                _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
                const name = try allocator.dupe(u8, shard_name);
                errdefer allocator.free(name);
                try files_list.append(allocator, .{ .name = name, .fd = fd });
                file_index = @intCast(files_list.items.len - 1);
            }
            if (shard_usize == 0) {
                rows_per_shard = region.rows;
                dim = region.dim;
            } else if (region.rows != rows_per_shard or region.dim != dim) {
                return error.NgramShardGeometryMismatch;
            }
            shards[shard_usize] = .{ .file = file_index.?, .offset = region.offset };
        }
        const total_rows = std.math.mul(u64, rows_per_shard, shard_count) catch return error.InvalidNgramTensor;
        return .{ .allocator = allocator, .files = try files_list.toOwnedSlice(allocator), .shards = shards, .rows_per_shard = rows_per_shard, .rows = total_rows, .dim = dim };
    }

    pub fn open(allocator: std.mem.Allocator, model_dir: []const u8) !Bf16NgramStore {
        if (CheckpointCatalog.currentFor(model_dir)) |cat| {
            return openFromCatalog(allocator, cat);
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        var cat = CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .require_index = true }) catch |err| return switch (err) {
            error.SafetensorsTensorOutOfBounds => error.NgramTensorOutOfBounds,
            error.SafetensorsHeaderTooLarge,
            error.InvalidSafetensorsHeader,
            error.SafetensorsPayloadMismatch,
            error.SafetensorsUnexpectedEof,
            => error.InvalidNgramTensor,
            else => err,
        };
        defer cat.deinit();
        return openFromCatalog(allocator, &cat);
    }

    pub fn deinit(self: *Bf16NgramStore) void {
        for (self.files) |file| {
            _ = std.c.close(file.fd);
            self.allocator.free(file.name);
        }
        self.allocator.free(self.files);
        self.allocator.free(self.shards);
        self.* = undefined;
    }

    pub fn gather(self: *const Bf16NgramStore, row_ids: []const i64, out: []f32) !void {
        if (out.len != row_ids.len * self.dim) return error.InvalidNgramOutput;
        const row_bytes: usize = @as(usize, self.dim) * 2;
        const raw = try self.allocator.alloc(u8, row_bytes);
        defer self.allocator.free(raw);
        for (row_ids, 0..) |row_signed, i| {
            try self.readRowBytes(row_signed, raw);
            try self.decodeRowBytes(raw, out[i * self.dim ..][0..self.dim]);
        }
    }

    pub fn readRowBytes(self: *const Bf16NgramStore, row_signed: i64, raw: []u8) !void {
        const row_bytes: usize = @as(usize, self.dim) * 2;
        if (raw.len != row_bytes or row_signed < 0) return error.NgramRowOutOfRange;
        const row: u64 = @intCast(row_signed);
        if (row >= self.rows) return error.NgramRowOutOfRange;
        const shard_index: usize = @intCast(row / self.rows_per_shard);
        const local = row % self.rows_per_shard;
        const shard = self.shards[shard_index];
        const offset = shard.offset + local * row_bytes;
        try readExact(self.files[shard.file].fd, raw, offset);
    }

    pub fn decodeRowBytes(self: *const Bf16NgramStore, raw: []const u8, out: []f32) !void {
        if (raw.len != @as(usize, self.dim) * 2 or out.len != self.dim) return error.InvalidNgramOutput;
        for (0..self.dim) |j| {
            const bits = std.mem.readInt(u16, raw[j * 2 ..][0..2], .little);
            out[j] = @bitCast(@as(u32, bits) << 16);
        }
    }
};

pub var slab_release_timeouts: std.atomic.Value(u64) = .init(0);

/// Every engine's lent decoder pools (`Engine.lentOutstanding`), the process's: a promise that outlives a lease counts
/// them in use (`gpu_mem.lentBytes`). Written only by `Engine.publishLent`.
pub var lent_total: std.atomic.Value(u64) = .init(0);

/// Admission's own reading of what a release frees (`bills.admissionAvailableFor`), on either engine: the active bytes,
/// MLX's and the engine's, and the engine's free buffers it credits. A buffer that leaves those in use for the free ones
/// counts twice, since the read-back reuses it.
fn lentReading() i64 {
    return -@as(i64, @intCast(gpu_mem.activeBytes())) + @as(i64, @intCast(gpu_mem.engineFree()));
}

const SlabOperand = struct {
    present: bool = false,
    slab: ?*io_mod.PageSlab = null,
    payload: ?*io_mod.ImportPayload = null,
    array: mlx.mlx_array = .{ .ctx = null },
    stride: usize,
    count: u32,

    fn absent() SlabOperand {
        return .{ .stride = 0, .count = 0 };
    }

    fn create(allocator: std.mem.Allocator, count: u32, d0: u32, d1: u32, s: mlx.mlx_stream) !SlabOperand {
        return createTyped(allocator, count, d0, d1, .bfloat16, 2, s);
    }

    fn createTyped(allocator: std.mem.Allocator, count: u32, d0: u32, d1: u32, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream) !SlabOperand {
        return createShaped(allocator, count, &.{ @intCast(d0), @intCast(d1) }, dtype, elem_bytes, s);
    }

    /// One flat axis of `elems` elements: a rate-grouped layer's trellis storage, pools back to back.
    fn createFlat(allocator: std.mem.Allocator, elems: usize, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream) !SlabOperand {
        return createFlatWithSlab(allocator, elems, dtype, elem_bytes, s, null);
    }

    pub fn createFlatAliased(allocator: std.mem.Allocator, elems: usize, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream, backing: []align(io_mod.align_bytes) u8) !SlabOperand {
        return createFlatWithSlab(allocator, elems, dtype, elem_bytes, s, backing);
    }

    fn createFlatWithSlab(allocator: std.mem.Allocator, elems: usize, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream, backing: ?[]align(io_mod.align_bytes) u8) !SlabOperand {
        if (elems == 0 or elems > std.math.maxInt(c_int) or elem_bytes == 0) return error.InvalidExpertGeometry;
        const stride = elems * elem_bytes;
        const slab = if (backing) |buf| blk: {
            if (buf.len < io_mod.pageRoundUp(stride)) return error.InvalidExpertGeometry;
            break :blk try io_mod.PageSlab.createAliased(allocator, buf);
        } else try io_mod.PageSlab.create(allocator, stride);
        errdefer slab.destroy();
        const payload = try allocator.create(io_mod.ImportPayload);
        errdefer allocator.destroy(payload);
        payload.* = .{};
        const operand = try io_mod.importSlab(slab, &.{@intCast(elems)}, dtype, payload, .{ .engine = mlx.engine.isStream(s) });
        if (!operand.aliased) {
            _ = mlx.mlx_array_free(operand.array);
            return error.ExpertSlabImportCopied;
        }
        return .{ .present = true, .slab = slab, .payload = payload, .array = operand.array, .stride = stride, .count = 1 };
    }

    fn createShaped(allocator: std.mem.Allocator, count: u32, inner: []const c_int, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream) !SlabOperand {
        return createShapedWithSlab(allocator, count, inner, dtype, elem_bytes, s, null);
    }

    pub fn createShapedAliased(allocator: std.mem.Allocator, count: u32, inner: []const c_int, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream, backing: []align(io_mod.align_bytes) u8) !SlabOperand {
        return createShapedWithSlab(allocator, count, inner, dtype, elem_bytes, s, backing);
    }

    fn createShapedWithSlab(allocator: std.mem.Allocator, count: u32, inner: []const c_int, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream, backing: ?[]align(io_mod.align_bytes) u8) !SlabOperand {
        if (count == 0 or inner.len == 0 or inner.len > 3 or elem_bytes == 0) return error.InvalidExpertGeometry;
        var stride: usize = elem_bytes;
        var shape: [4]c_int = undefined;
        shape[0] = @intCast(count);
        for (inner, 0..) |d, j| {
            if (d <= 0) return error.InvalidExpertGeometry;
            stride = try std.math.mul(usize, stride, @intCast(d));
            shape[j + 1] = d;
        }
        const total = try std.math.mul(usize, stride, count);
        const slab = if (backing) |buf| blk: {
            if (buf.len < io_mod.pageRoundUp(total)) return error.InvalidExpertGeometry;
            break :blk try io_mod.PageSlab.createAliased(allocator, buf);
        } else try io_mod.PageSlab.create(allocator, total);
        errdefer slab.destroy();
        const payload = try allocator.create(io_mod.ImportPayload);
        errdefer allocator.destroy(payload);
        payload.* = .{};
        const operand = try io_mod.importSlab(slab, shape[0 .. inner.len + 1], dtype, payload, .{ .engine = mlx.engine.isStream(s) });
        if (!operand.aliased) {
            _ = mlx.mlx_array_free(operand.array);
            return error.ExpertSlabImportCopied;
        }
        return .{ .present = true, .slab = slab, .payload = payload, .array = operand.array, .stride = stride, .count = count };
    }

    fn destroy(self: *SlabOperand, allocator: std.mem.Allocator, s: mlx.mlx_stream) void {
        _ = self.release(allocator, s);
    }

    /// `destroy`, and whether this slab's pages left: false when its release timed out and they stay mapped.
    fn release(self: *SlabOperand, allocator: std.mem.Allocator, s: mlx.mlx_stream) bool {
        if (!self.present) return true;
        const slab = self.slab orelse return true;
        const payload = self.payload orelse return true;
        _ = mlx.mlx_array_free(self.array);
        // The engine's imports of the array end when its passes have run, which only its own wait lets it know.
        if (mlx.engine.enabled) mlx.engine.close();
        var attempt: usize = 0;
        while (payload.released.load(.acquire) == 0 and attempt < 32) : (attempt += 1) {
            _ = mlx.mlx_synchronize(s);
            _ = mlx.mlx_clear_cache();
            std.Thread.yield() catch {};
        }
        if (payload.released.load(.acquire) == 0) {
            const timeouts = slab_release_timeouts.fetchAdd(1, .monotonic) + 1;
            log.warn("[expert-stream] slab release timed out: {d} bytes stay mapped for MLX and are never freed (timeouts so far {d})\n", .{ slab.bytes.len, timeouts });
            self.* = undefined;
            return false;
        }
        slab.destroy();
        allocator.destroy(payload);
        self.* = undefined;
        return true;
    }

    pub fn slotBytes(self: *const SlabOperand, slot: usize) []u8 {
        if (!self.present) return &.{};
        const slab = self.slab orelse return &.{};
        return slab.bytes[slot * self.stride ..][0..self.stride];
    }

    fn viewAs(self: *const SlabOperand, template: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        const own = mlx.getShape(self.array);
        const dims = mlx.getShape(template);
        if (own.len == dims.len and std.mem.eql(c_int, own[1..], dims[1..])) {
            // Same slot shape: slice the slot axis; one flat axis can pass MLX's 32-bit dimensions.
            var start: [4]c_int = @splat(0);
            var stop: [4]c_int = undefined;
            @memcpy(stop[0..own.len], own);
            stop[0] = @intCast(self.count);
            const step: [4]c_int = @splat(1);
            var view = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(view);
            try mlx.check(mlx.mlx_slice(&view, self.array, &start, own.len, &stop, own.len, &step, own.len, s));
            return view;
        }
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, self.array, &.{-1}, 1, s));
        var prefix = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prefix);
        const elements: c_int = @intCast(self.count * self.stride / mlx.mlx_array_itemsize(self.array));
        try mlx.check(mlx.mlx_slice(&prefix, flat, &.{0}, 1, &.{elements}, 1, &.{1}, 1, s));
        var shape: [4]c_int = undefined;
        @memcpy(shape[0..dims.len], dims);
        shape[0] = @intCast(self.count);
        var view = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_reshape(&view, prefix, &shape, dims.len, s));
        return view;
    }

    fn borrow(self: *const SlabOperand) !mlx.mlx_array {
        if (!self.present) return error.MissingExpertSlab;
        var handle = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(handle);
        try mlx.check(mlx.mlx_array_set(&handle, self.array));
        return handle;
    }
};

pub const Clock = struct {
    io: std.Io,
    start: std.Io.Timestamp,
    mark_ns: u64 = 0,

    pub fn init() Clock {
        const io = std.Io.Threaded.global_single_threaded.io();
        return .{ .io = io, .start = std.Io.Timestamp.now(io, .boot) };
    }

    pub fn lap(self: *Clock) u64 {
        const cumulative: u64 = @intCast(self.start.untilNow(self.io, .boot).nanoseconds);
        const delta = cumulative - self.mark_ns;
        self.mark_ns = cumulative;
        return delta;
    }
};

const HeldLease = struct {
    slab: *io_mod.PageSlab,
    lease: io_mod.Lease,
};

const CacheSnapshot = struct {
    expert_to_slot: []i32,
    slot_to_expert: []u16,
    ages: []u64,
    ready: []bool,
    tick: u64,

    fn take(allocator: std.mem.Allocator, cache: *const GroupCache) !CacheSnapshot {
        const expert_to_slot = try allocator.dupe(i32, cache.expert_to_slot);
        errdefer allocator.free(expert_to_slot);
        const slot_to_expert = try allocator.dupe(u16, cache.slot_to_expert);
        errdefer allocator.free(slot_to_expert);
        const ages = try allocator.dupe(u64, cache.ages);
        errdefer allocator.free(ages);
        return .{ .expert_to_slot = expert_to_slot, .slot_to_expert = slot_to_expert, .ages = ages, .ready = try allocator.dupe(bool, cache.ready), .tick = cache.tick };
    }

    fn restore(self: *const CacheSnapshot, cache: *GroupCache) void {
        @memcpy(cache.expert_to_slot, self.expert_to_slot);
        @memcpy(cache.slot_to_expert, self.slot_to_expert);
        @memcpy(cache.ages, self.ages);
        @memcpy(cache.ready, self.ready);
        cache.tick = self.tick;
    }

    fn deinit(self: *CacheSnapshot, allocator: std.mem.Allocator) void {
        allocator.free(self.expert_to_slot);
        allocator.free(self.slot_to_expert);
        allocator.free(self.ages);
        allocator.free(self.ready);
        self.* = undefined;
    }
};

const AgedSlot = struct { slot: u16, age: u64 };

/// What puts a cache back as it was before a `resolve`. Experts that all sit ready only touch their slots' ages and
/// the tick, which a log of those ages undoes; a miss can move any slot and takes a full copy.
const CacheUndo = union(enum) {
    touched: struct { tick: u64, first: usize, end: usize },
    full: CacheSnapshot,

    /// The log is the caller's, kept across routes; `experts` are the group-local ids about to be resolved.
    fn begin(allocator: std.mem.Allocator, aged: *std.ArrayList(AgedSlot), cache: *const GroupCache, experts: []const u16) !CacheUndo {
        if (allReady(cache, experts) and experts.len <= cache.ages.len) {
            const first = aged.items.len;
            for (experts) |expert| {
                const slot: u16 = @intCast(cache.expert_to_slot[expert]);
                try aged.append(allocator, .{ .slot = slot, .age = cache.ages[slot] });
            }
            return .{ .touched = .{ .tick = cache.tick, .first = first, .end = aged.items.len } };
        }
        return .{ .full = try CacheSnapshot.take(allocator, cache) };
    }

    fn allReady(cache: *const GroupCache, experts: []const u16) bool {
        for (experts) |expert| {
            if (expert >= cache.expert_to_slot.len) return false;
            const raw = cache.expert_to_slot[expert];
            if (raw < 0 or !cache.ready[@intCast(raw)]) return false;
        }
        return true;
    }

    fn restore(self: *const CacheUndo, aged: []const AgedSlot, cache: *GroupCache) void {
        switch (self.*) {
            .touched => |t| {
                for (aged[t.first..t.end]) |entry| cache.ages[entry.slot] = entry.age;
                cache.tick = t.tick;
            },
            .full => |*snapshot| snapshot.restore(cache),
        }
    }

    fn deinit(self: *CacheUndo, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .touched => {},
            .full => |*snapshot| snapshot.deinit(allocator),
        }
    }
};

fn abortFill(operand: *SlabOperand) void {
    if (!operand.present) return;
    const slab = operand.slab orelse return;
    _ = slab.publish() catch {};
    slab.retire() catch {};
}

fn releaseHeld(held: []const ?HeldLease) void {
    for (held) |entry| {
        const taken = entry orelse continue;
        taken.slab.release(taken.lease) catch {};
        taken.slab.retire() catch {};
    }
}

/// RAII transaction guarding a fill's slab fill-locks, cache-map undo state, range marks, and published leases.
///
/// Structural guarantees:
/// 1. `beginSlabs` acquires slab fill-locks one by one and aborts any partially acquired slabs immediately if
///    slab `k` fails (e.g. `SlabLeased`/`SlabFilling`/`MissingExpertSlab`) — no slab can remain wedged in `.filling`.
/// 2. `markIoStarted` is the write barrier called immediately before any cache-slot byte or kept-scale overwrite.
///    Before the barrier, rollback restores the pre-fill `GroupCache` via `CacheUndo`; after it, rollback empties
///    unready slots (`invalidateUnready`) and never puts the old map back over overwritten bytes.
/// 3. `publishAndLease` tracks acquired leases inside the transaction until `commit()` hands them off, so any
///    subsequent allocation or view failure releases and retires them automatically.
/// 4. `markRange` reserves storage before `fill_marks.add` so no range mark can leak on OOM.
const FillTxn = struct {
    const max_sets = 2;
    const BeginMode = enum { all, present_only };
    const State = enum { active, committed, rolled_back };

    const SlabSet = struct {
        slabs: []SlabOperand = &.{},
        begun: usize = 0,
        skip_absent: bool = false,
        retired: bool = false,
        leased: bool = false,
    };

    const CacheSlot = struct {
        cache: *GroupCache,
        undo: CacheUndo,
    };

    allocator: std.mem.Allocator,
    age_log: ?*std.ArrayList(AgedSlot) = null,
    caches: [quant.rate_group_limit]CacheSlot = undefined,
    cache_count: usize = 0,
    sets: [max_sets]SlabSet = @splat(.{}),
    set_count: usize = 0,
    held: [HELD_MAX]?HeldLease = @splat(null),
    held_count: usize = 0,
    marks: std.ArrayList(usize) = .empty,
    io_started: bool = false,
    state: State = .active,

    fn init(allocator: std.mem.Allocator, age_log: ?*std.ArrayList(AgedSlot)) FillTxn {
        return .{ .allocator = allocator, .age_log = age_log };
    }

    fn deinit(self: *FillTxn) void {
        if (self.state == .active) self.rollback();
        for (self.caches[0..self.cache_count]) |*entry| entry.undo.deinit(self.allocator);
        self.marks.deinit(self.allocator);
        self.* = undefined;
    }

    fn abortSlabSet(slabs: []SlabOperand, skip_absent: bool) void {
        for (slabs) |*operand| {
            if (skip_absent and !operand.present) continue;
            const slab = operand.slab orelse continue;
            _ = slab.publish() catch {};
            slab.retire() catch {};
        }
    }

    /// Captures a `CacheUndo` for `cache` before resolving `experts` (uses `age_log` for the hit-only fast path).
    fn captureUndo(self: *FillTxn, cache: *GroupCache, experts: []const u16, snapshot_counter: ?*u64) !void {
        std.debug.assert(self.cache_count < self.caches.len);
        const undo: CacheUndo = if (self.age_log) |log_list|
            try CacheUndo.begin(self.allocator, log_list, cache, experts)
        else
            .{ .full = try CacheSnapshot.take(self.allocator, cache) };
        if (snapshot_counter) |counter| counter.* += @intFromBool(undo == .full);
        self.caches[self.cache_count] = .{ .cache = cache, .undo = undo };
        self.cache_count += 1;
    }

    /// Captures a full `CacheSnapshot` for `cache` (for paths that do not share `age_log`).
    fn captureSnapshot(self: *FillTxn, cache: *GroupCache, snapshot_counter: ?*u64) !void {
        std.debug.assert(self.cache_count < self.caches.len);
        const snap = try CacheSnapshot.take(self.allocator, cache);
        if (snapshot_counter) |counter| counter.* += 1;
        self.caches[self.cache_count] = .{ .cache = cache, .undo = .{ .full = snap } };
        self.cache_count += 1;
    }

    /// Atomically acquires fill-locks on `slabs`, returning the set index.
    /// If slab `k` fails, slabs `0..k-1` are aborted before returning the error.
    fn beginSlabs(self: *FillTxn, slabs: []SlabOperand, mode: BeginMode) !usize {
        std.debug.assert(self.set_count < max_sets);
        const idx = self.set_count;
        const skip_absent = mode == .present_only;
        var begun: usize = 0;
        errdefer abortSlabSet(slabs[0..begun], skip_absent);
        while (begun < slabs.len) : (begun += 1) {
            if (skip_absent and !slabs[begun].present) continue;
            const slab = slabs[begun].slab orelse return error.MissingExpertSlab;
            _ = try slab.tryBeginFill();
        }
        self.sets[idx] = .{ .slabs = slabs, .begun = slabs.len, .skip_absent = skip_absent };
        self.set_count += 1;
        return idx;
    }

    /// Write barrier: call immediately before overwriting any cache-slot byte or kept scale.
    fn markIoStarted(self: *FillTxn) void {
        self.io_started = true;
    }

    /// Marks `[range[0], range[1])` in `fill_marks`, reserving storage first so no mark leaks on OOM.
    fn markRange(self: *FillTxn, range: [2]usize) !void {
        try self.marks.ensureUnusedCapacity(self.allocator, 1);
        fill_marks.add(range[0], range[1] - range[0]);
        self.marks.appendAssumeCapacity(range[0]);
    }

    /// Drops whole-slab `fill_marks` on all active filling sets when switching to per-stage range marks.
    fn dropWholeMarks(self: *FillTxn) void {
        for (self.sets[0..self.set_count]) |set| {
            if (set.retired or set.leased) continue;
            for (set.slabs[0..set.begun]) |*operand| {
                if (set.skip_absent and !operand.present) continue;
                if (operand.slab) |slab| slab.dropMark();
            }
        }
    }

    /// Publishes and retires every acquired slab in `set_idx` (no lease retained).
    fn retireSet(self: *FillTxn, set_idx: usize) !void {
        const set = &self.sets[set_idx];
        std.debug.assert(!set.retired and !set.leased);
        for (set.slabs[0..set.begun]) |*operand| {
            if (set.skip_absent and !operand.present) continue;
            const slab = operand.slab orelse return error.MissingExpertSlab;
            _ = try slab.publish();
            try slab.retire();
        }
        set.retired = true;
    }

    /// Publishes and leases every acquired slab in `set_idx`, keeping leases inside `self.held` until `commit()`.
    fn publishAndLease(self: *FillTxn, set_idx: usize) !void {
        const set = &self.sets[set_idx];
        std.debug.assert(!set.retired and !set.leased);
        for (set.slabs[0..set.begun]) |*operand| {
            if (set.skip_absent and !operand.present) continue;
            const slab = operand.slab orelse return error.MissingExpertSlab;
            _ = try slab.publish();
            const lease = try slab.lease();
            std.debug.assert(self.held_count < HELD_MAX);
            self.held[self.held_count] = .{ .slab = slab, .lease = lease };
            self.held_count += 1;
        }
        set.leased = true;
    }

    /// Hands active filling slab ownership to a `Staged` route and disarms rollback.
    fn commitToStaged(self: *FillTxn, st: *Staged) void {
        std.debug.assert(self.state == .active);
        std.debug.assert(self.set_count == st.sets);
        std.debug.assert(self.marks.items.len == 0);
        for (0..self.set_count) |k| st.begun[k] = self.sets[k].begun;
        self.state = .committed;
    }

    /// Disarms rollback, removes any fill range marks owned by the transaction, and returns leases from `publishAndLease`.
    fn commit(self: *FillTxn) [HELD_MAX]?HeldLease {
        std.debug.assert(self.state == .active);
        for (self.marks.items) |begin| fill_marks.remove(begin);
        self.marks.clearRetainingCapacity();
        self.state = .committed;
        return self.held;
    }

    fn rollback(self: *FillTxn) void {
        if (self.state != .active) return;
        self.state = .rolled_back;

        releaseHeld(self.held[0..self.held_count]);
        self.held = @splat(null);
        self.held_count = 0;

        for (self.sets[0..self.set_count]) |*set| {
            if (set.retired or set.leased) continue;
            abortSlabSet(set.slabs[0..set.begun], set.skip_absent);
            set.begun = 0;
            set.retired = true;
        }

        for (self.marks.items) |begin| fill_marks.remove(begin);
        self.marks.clearRetainingCapacity();

        const aged: []const AgedSlot = if (self.age_log) |log_list| log_list.items else &.{};
        if (self.io_started) {
            for (self.caches[0..self.cache_count]) |entry| entry.cache.invalidateUnready();
        } else {
            for (self.caches[0..self.cache_count]) |*entry| entry.undo.restore(aged, entry.cache);
        }
    }
};

const LayerStats = struct {
    groups: u64 = 0,
    union_members: u64 = 0,
    /// Host copies between a grouped layer's cache and the union workspace, and the routes that took that path.
    copy_ns: u64 = 0,
    unions: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    fill_bytes: u64 = 0,
    host_sync_ns: u64 = 0,
    /// Routes whose picks the host read before the experts ran.
    host_routes: u64 = 0,
    fill_ns: u64 = 0,
    /// Inference-thread wall time spent waiting on fills (including any overlapped or overshooting hosted ticks).
    fill_wait_ns: u64 = 0,
    compute_ns: u64 = 0,
    hosted_ns: u64 = 0,
};

/// A rate-grouped layer under streaming: one slot pool per rate group, each with its own cache over the group's
/// experts. The layer's nine slabs hold the pools back to back (trellis flat per projection, scale rows per slot),
/// and a `Ragged` bank over them serves the layer's routed experts by GLOBAL slot id: pool g's slots follow pool
/// g-1's, so the bank's meta table is a function of the pool structure alone. The union workspace has the same
/// structure with every expert of a group as a slot.
const GroupedLayer = struct {
    groups: quant.LayerGroups,
    hidden: u32,
    inter: u32,
    slots: [quant.rate_group_limit]u32 = @splat(0),
    slot_base: [quant.rate_group_limit]u32 = @splat(0),
    /// Where group g's union slots start in the layer's union bank: the kept experts of the groups before it.
    union_base: [quant.rate_group_limit]u32 = @splat(0),
    cache_slots: u32 = 0,
    cache_off: [quant.rate_group_limit][3]u64 = @splat(@splat(0)),
    union_off: [quant.rate_group_limit][3]u64 = @splat(@splat(0)),
    caches: [quant.rate_group_limit]GroupCache = undefined,
    caches_made: usize = 0,
    cache_ragged: Ragged = .{},
    union_ragged: Ragged = .{},
    tile_major: bool = false,
    /// The source stores trellis tiles already in the pools' tile-major order: a fill reads them as they are.
    source_tile_major: bool = false,

    fn init(allocator: std.mem.Allocator, groups: quant.LayerGroups, hidden: u32, inter: u32, allot_bytes: u64, tile_major: bool, source_tile_major: bool) !GroupedLayer {
        var self: GroupedLayer = .{ .groups = groups, .hidden = hidden, .inter = inter, .tile_major = tile_major, .source_tile_major = source_tile_major };
        errdefer self.deinitCaches();
        try self.sizePools(allot_bytes);
        var union_at: [3]u64 = @splat(0);
        var cache_at: [3]u64 = @splat(0);
        var union_slots: u32 = 0;
        for (0..groups.count) |g| {
            self.slot_base[g] = self.cache_slots;
            self.cache_slots += self.slots[g];
            self.union_base[g] = union_slots;
            union_slots += groups.keptOf(g);
            for (0..3) |pi| {
                cache_at[pi] = self.padTo(cache_at[pi]);
                union_at[pi] = self.padTo(union_at[pi]);
                self.cache_off[g][pi] = cache_at[pi];
                self.union_off[g][pi] = union_at[pi];
                cache_at[pi] += self.slots[g] * self.trellisBytes(g, pi);
                union_at[pi] += @as(u64, groups.keptOf(g)) * self.trellisBytes(g, pi);
            }
        }
        try self.initCaches(allocator);
        return self;
    }

    /// `at` moved up to the next pool start; every pool of a layer whose pack lies page-aligned starts on a page.
    fn padTo(self: *const GroupedLayer, at: u64) u64 {
        return if (self.groups.align_bytes == 0) at else std.mem.alignForward(u64, at, self.groups.align_bytes);
    }

    fn alignWords(self: *const GroupedLayer) u64 {
        return @max(1, self.groups.align_bytes / 2);
    }

    fn expertCount(self: *const GroupedLayer) usize {
        const last = self.groups.count - 1;
        return @as(usize, self.groups.base[last]) + self.groups.experts[last];
    }

    fn expertBytes(self: *const GroupedLayer, g: usize) u64 {
        return self.groups.expertBytes(g, self.hidden, self.inter);
    }

    /// Splits `allot_bytes` (the ledger's bill for the layer) so every pool caches the same fraction of its experts and
    /// the pools never hold more than was billed. A group that cannot afford one expert of its share is pinned at one
    /// slot, paid first; `ExpertCacheTooSmall` when one slot per group does not fit.
    fn sizePools(self: *GroupedLayer, allot_bytes: u64) !void {
        const count: usize = self.groups.count;
        const pad = self.groups.padBytes();
        var pinned: [quant.rate_group_limit]bool = @splat(false);
        while (true) {
            var spare = std.math.sub(u64, allot_bytes, pad) catch return error.ExpertCacheTooSmall;
            var free_bytes: u64 = 0;
            for (0..count) |g| {
                if (!pinned[g]) {
                    free_bytes += @as(u64, self.groups.keptOf(g)) * self.expertBytes(g);
                    continue;
                }
                self.slots[g] = 1;
                spare = std.math.sub(u64, spare, self.expertBytes(g)) catch return error.ExpertCacheTooSmall;
            }
            var changed = false;
            for (0..count) |g| {
                if (pinned[g]) continue;
                const fit = spare * self.groups.keptOf(g) / free_bytes;
                if (fit == 0) {
                    pinned[g] = true;
                    changed = true;
                } else self.slots[g] = @intCast(@min(fit, self.groups.keptOf(g)));
            }
            if (!changed) return;
        }
    }

    fn deinitCaches(self: *GroupedLayer) void {
        for (self.caches[0..self.caches_made]) |*cache| cache.deinit();
        self.caches_made = 0;
    }

    fn resetCaches(self: *GroupedLayer) void {
        for (self.caches[0..self.caches_made]) |*cache| {
            cache.tick = 0;
            @memset(cache.expert_to_slot, -1);
            @memset(cache.slot_to_expert, std.math.maxInt(u16));
            @memset(cache.ages, 0);
            @memset(cache.ready, false);
            @memset(cache.swap_starved, 0);
        }
    }

    fn deinitBanks(self: *GroupedLayer) void {
        self.cache_ragged.deinit();
        self.union_ragged.deinit();
    }

    fn tiles(self: *const GroupedLayer) u64 {
        return @as(u64, self.hidden / 16) * (self.inter / 16);
    }

    fn trellisBytes(self: *const GroupedLayer, g: usize, pi: usize) u64 {
        return self.tiles() * self.groups.n[g][pi] * 2;
    }

    /// Elements of projection pi's flat trellis storage holding `per_group[g]` slots of every group.
    fn trellisElems(self: *const GroupedLayer, pi: usize, per_group: []const u32) usize {
        var bytes: u64 = 0;
        for (0..self.groups.count) |g| bytes = self.padTo(bytes) + @as(u64, per_group[g]) * self.trellisBytes(g, pi);
        return @intCast(bytes / 2);
    }

    /// Bytes of one slot's piece of component `ci` in group g.
    fn pieceBytes(self: *const GroupedLayer, g: usize, ci: usize) u64 {
        const pi = ci / 3;
        return switch (ci % 3) {
            0 => self.trellisBytes(g, pi),
            1 => @as(u64, if (pi == 2) self.inter else self.hidden) * 2,
            else => @as(u64, if (pi == 2) self.hidden else self.inter) * 2,
        };
    }

    fn region(self: *const GroupedLayer, operand: *const SlabOperand, g: usize, ci: usize, row: u64, in_cache: bool) []u8 {
        const bytes = operand.slab.?.bytes;
        const len = self.pieceBytes(g, ci);
        const at = if (ci % 3 == 0)
            (if (in_cache) self.cache_off[g][ci / 3] else self.union_off[g][ci / 3]) + row * len
        else
            ((if (in_cache) self.slot_base[g] else self.union_base[g]) + row) * len;
        return bytes[@intCast(at)..][0..@intCast(len)];
    }

    /// The fill of component `ci` of one expert of group `g` from `source` into `dst`; a trellis lands tile-major
    /// when the layer is, by a reshuffle unless the source already is.
    fn fillSpan(self: *const GroupedLayer, source: SourceSpan, dst: []u8, g: usize, ci: usize) io_mod.FillSpan {
        var span: io_mod.FillSpan = .{ .file = source.file, .offset = source.offset, .len = source.len, .dst = dst.ptr, .strided = source.strided };
        if (self.tile_major and !self.source_tile_major and ci % 3 == 0) {
            const pi = ci / 3;
            const it: u32 = (if (pi == 2) self.inter else self.hidden) / 16;
            const ot: u32 = (if (pi == 2) self.hidden else self.inter) / 16;
            span.tile = .{ .it = it, .ot = ot, .n = self.groups.n[g][pi] };
        }
        return span;
    }

    fn cacheRegion(self: *const GroupedLayer, operand: *const SlabOperand, g: usize, ci: usize, slot: u64) []u8 {
        return self.region(operand, g, ci, slot, true);
    }

    fn unionRegion(self: *const GroupedLayer, operand: *const SlabOperand, g: usize, ci: usize, position: u64) []u8 {
        return self.region(operand, g, ci, position, false);
    }

    fn pools(self: *const GroupedLayer, in_union: bool, out: *[quant.rate_group_limit]rate_groups_pool) []const rate_groups_pool {
        for (0..self.groups.count) |g| out[g] = .{ .slots = if (in_union) self.groups.keptOf(g) else self.slots[g], .rates = self.groups.n[g] };
        return out[0..self.groups.count];
    }

    fn buildBanks(self: *GroupedLayer, s: mlx.mlx_stream, cache: []const SlabOperand, union_set: []const SlabOperand) !void {
        try self.buildCacheBank(s, cache);
        errdefer self.cache_ragged.deinit();
        var pool_buf: [quant.rate_group_limit]rate_groups_pool = undefined;
        self.union_ragged = try Ragged.initPoolsAligned(s, self.hidden, self.inter, self.pools(true, &pool_buf), self.alignWords(), slabTriple(union_set, 0), slabTriple(union_set, 1), slabTriple(union_set, 2));
        self.union_ragged.tile_major = self.tile_major;
    }

    fn makeCacheBank(self: *const GroupedLayer, s: mlx.mlx_stream, cache: []const SlabOperand) !Ragged {
        if (@import("builtin").is_test) {
            if (alias_bank_fail_after_for_test) |left| {
                if (left == 0) {
                    alias_bank_fail_after_for_test = null;
                    return error.AliasCacheBankFailed;
                }
                alias_bank_fail_after_for_test = left - 1;
            }
        }
        var pool_buf: [quant.rate_group_limit]rate_groups_pool = undefined;
        var bank = try Ragged.initPoolsAligned(s, self.hidden, self.inter, self.pools(false, &pool_buf), self.alignWords(), slabTriple(cache, 0), slabTriple(cache, 1), slabTriple(cache, 2));
        bank.tile_major = self.tile_major;
        return bank;
    }

    fn buildCacheBank(self: *GroupedLayer, s: mlx.mlx_stream, cache: []const SlabOperand) !void {
        self.cache_ragged = try self.makeCacheBank(s, cache);
    }

    fn initCaches(self: *GroupedLayer, allocator: std.mem.Allocator) !void {
        errdefer self.deinitCaches();
        for (0..self.groups.count) |g| {
            self.caches[g] = try GroupCache.init(allocator, @intCast(self.slots[g]), self.groups.experts[g]);
            self.caches_made += 1;
        }
    }
};

const rate_groups_pool = sushi_exl3.rate_groups.Pool;

/// The arrays of part `part` (0 trellis, 1 suh, 2 svh) of the three projections.
fn slabTriple(set: []const SlabOperand, part: usize) [3]mlx.mlx_array {
    return .{ set[part].array, set[3 + part].array, set[6 + part].array };
}

const LayerState = struct {
    cache: GroupCache,
    /// Set for a rate-grouped layer: its pools replace `cache`.
    grouped: ?*GroupedLayer = null,
    active: bool = false,
    /// Released for a prefill's working set (`Engine.borrowLayer`): no pool, every route reads into the union workspace.
    borrowed: bool = false,
    /// True while this layer's pool slabs alias sub-slices of the shared static arena tail.
    aliased: bool = false,
    /// Sub-slices of the shared arena tail assigned to each component slab while `aliased` is true.
    alias_slices: [][]align(io_mod.align_bytes) u8 = &.{},
    /// The experts the pool held when it was released (global ids), read back by `Engine.restoreLayer`, and the bytes the
    /// release gave back.
    saved: []u16 = &.{},
    lent: u64 = 0,
    /// What the pool's release moved in `lentReading` (`Engine.lentOutstanding`), its union workspace not netted out.
    lent_read: i64 = 0,
    /// A resident pack's int32 `[experts]` map from expert id to its global slot in the cache bank; null while released.
    resident_map: mlx.mlx_array = .{ .ctx = null },
    /// A rate-grouped layer's `substituteMisses` starvation counts, by global expert id.
    starved: []u8 = &.{},
    slabs: []SlabOperand = &.{},
    stats: LayerStats = .{},
    spec_host: []i32 = &.{},
    spec_slots: mlx.mlx_array = .{ .ctx = null },
    spec_raw: mlx.mlx_array = .{ .ctx = null },
    /// f32 `[experts]` pick-score penalty of `spec_host` (`biasPenalty`); null context while the engine's bias is off.
    spec_pen: mlx.mlx_array = .{ .ctx = null },
    /// True once pre-allocated on Cooler so subsequent updates overwrite in place (`hostWritable`) with zero allocs.
    spec_fixed: bool = false,
    spec_dirty: bool = false,

    /// Brings the host map and its GPU copy up to the cache. The pair only ever
    /// changes together: a failure leaves no GPU map and a host map that forces
    /// the next call to rebuild.
    /// `cache_bias` > 0 also builds the map's pick-score penalty (`spec_pen`).
    fn refreshSpec(self: *LayerState, allocator: std.mem.Allocator, s: mlx.mlx_stream, cache_bias: f32) !void {
        try self.refreshSpecHost(allocator);
        if (self.spec_fixed and self.spec_slots.ctx != null) {
            if (!self.spec_dirty) return;
            const slots_dst = std.mem.bytesAsSlice(i32, @as([]align(4) u8, @alignCast(try mlx.engine.hostWritable(self.spec_slots))));
            for (slots_dst, self.spec_host) |*dst, host| dst.* = @max(host, 0);
            if (self.spec_raw.ctx != null) {
                const raw_dst = std.mem.bytesAsSlice(i32, @as([]align(4) u8, @alignCast(try mlx.engine.hostWritable(self.spec_raw))));
                @memcpy(raw_dst, self.spec_host);
            }
            if (cache_bias > 0 and self.spec_pen.ctx != null) {
                const pen_dst = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(try mlx.engine.hostWritable(self.spec_pen))));
                biasPenalty(self.spec_host, cache_bias, pen_dst);
            }
            self.spec_dirty = false;
            return;
        }
        if (self.spec_slots.ctx != null) return;
        const experts = self.spec_host.len;
        errdefer {
            if (self.spec_slots.ctx != null) _ = mlx.mlx_array_free(self.spec_slots);
            self.spec_slots = .{ .ctx = null };
            if (self.spec_raw.ctx != null) _ = mlx.mlx_array_free(self.spec_raw);
            self.spec_raw = .{ .ctx = null };
            if (self.spec_pen.ctx != null) _ = mlx.mlx_array_free(self.spec_pen);
            self.spec_pen = .{ .ctx = null };
            @memset(self.spec_host, -2);
        }
        const gpu = try allocator.alloc(i32, experts);
        defer allocator.free(gpu);
        for (gpu, self.spec_host) |*slot, host| slot.* = @max(host, 0);
        if (@import("builtin").is_test and spec_alloc_fail_for_test) {
            spec_alloc_fail_for_test = false;
            return error.ExpertSpecMapAlloc;
        }
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const fresh = try mlx.newData(gpu.ptr, &[_]c_int{@intCast(experts)}, .int32);
        if (fresh.ctx == null) return error.ExpertSpecMapAlloc;
        errdefer _ = mlx.mlx_array_free(fresh);
        var pen: mlx.mlx_array = .{ .ctx = null };
        if (cache_bias > 0) {
            const host_pen = try allocator.alloc(f32, experts);
            defer allocator.free(host_pen);
            biasPenalty(self.spec_host, cache_bias, host_pen);
            pen = try mlx.newData(host_pen.ptr, &[_]c_int{@intCast(experts)}, .float32);
        }
        errdefer if (pen.ctx != null) {
            _ = mlx.mlx_array_free(pen);
        };
        const raw = try mlx.newData(self.spec_host.ptr, &[_]c_int{@intCast(experts)}, .int32);
        if (raw.ctx == null) return error.ExpertSpecMapAlloc;
        if (self.spec_slots.ctx != null) _ = mlx.mlx_array_free(self.spec_slots);
        self.spec_slots = fresh;
        if (self.spec_raw.ctx != null) _ = mlx.mlx_array_free(self.spec_raw);
        self.spec_raw = raw;
        if (self.spec_pen.ctx != null) _ = mlx.mlx_array_free(self.spec_pen);
        self.spec_pen = pen;
        // Freshly allocated `spec_slots`/`spec_raw`/`spec_pen` already match `spec_host`.
        self.spec_dirty = false;
    }

    /// Brings the host map up to the cache; a GPU copy it no longer matches goes, for `refreshSpec` to make again.
    fn refreshSpecHost(self: *LayerState, allocator: std.mem.Allocator) !void {
        const experts = if (self.grouped) |gl| gl.expertCount() else self.cache.expert_to_slot.len;
        if (self.spec_host.len != experts) {
            if (self.spec_host.len != 0) allocator.free(self.spec_host);
            self.spec_host = &.{};
            self.spec_host = try allocator.alloc(i32, experts);
            @memset(self.spec_host, -2);
        }
        const changed = if (self.grouped) |gl| refreshGroupedSpecMap(gl, self.spec_host) else refreshSpecMap(self.cache.expert_to_slot, self.cache.ready, self.spec_host);
        if (!changed) return;
        if (self.spec_fixed) {
            self.spec_dirty = true;
            return;
        }
        for ([_]*mlx.mlx_array{ &self.spec_slots, &self.spec_raw, &self.spec_pen }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
            a.* = .{ .ctx = null };
        }
    }
};

var spec_alloc_fail_for_test = false;
var alias_bank_fail_after_for_test: ?usize = null;

/// RAII staging transactions for arena-tail aliasing (`installAliasedLayers`) and lease handoff (`acquireAliasLease`).
/// Every fallible allocation, Metal wrapper build, or arena lease acquisition completes BEFORE any `LayerState`
/// is mutated; the final commit loop is infallible so UAF, double-free, and partial layer mutation are impossible.
const AliasTransaction = struct {
    const Install = struct {
        const Entry = struct {
            layer_index: u16,
            slices: [][]align(io_mod.align_bytes) u8,
            slabs: []SlabOperand,
            bank: Ragged,
        };

        engine: *Engine,
        entries: std.ArrayList(Entry) = .empty,
        created_union: bool = false,
        committed: bool = false,

        fn init(engine: *Engine) Install {
            return .{ .engine = engine };
        }

        fn deinit(self: *Install) void {
            const allocator = self.engine.allocator;
            if (!self.committed) {
                for (self.entries.items) |*entry| {
                    // Release bank references to `entry.slabs` before destroying the slab operands.
                    entry.bank.deinit();
                    for (entry.slabs) |*operand| operand.destroy(allocator, self.engine.s);
                    allocator.free(entry.slabs);
                    allocator.free(entry.slices);
                }
                if (self.created_union) self.engine.dropUnion();
            }
            self.entries.deinit(allocator);
            self.* = undefined;
        }

        fn ensureUnion(self: *Install, borrow_from: u16) !void {
            if (self.engine.grouped_union.len != 0) return;
            try self.engine.ensureUnionFrom(@min(self.engine.borrow_from, borrow_from));
            self.created_union = true;
        }

        fn stageLayer(self: *Install, li: u16, gl: *GroupedLayer, tail: []align(io_mod.align_bytes) u8, offset: usize) !usize {
            const allocator = self.engine.allocator;
            try self.entries.ensureUnusedCapacity(allocator, 1);

            const slices = try allocator.alloc([]align(io_mod.align_bytes) u8, quant.component_count);
            errdefer allocator.free(slices);
            var cursor = offset;
            const per_group = gl.slots[0..gl.groups.count];
            for (slices, 0..) |*dst_slice, ci| {
                const sz = groupedSlabBytes(gl, per_group, gl.cache_slots, null, ci);
                dst_slice.* = @alignCast(tail[cursor..][0..sz]);
                cursor += sz;
            }

            const new_slabs = try createGroupedSlabsAliased(allocator, gl, per_group, gl.cache_slots, self.engine.s, slices);
            errdefer {
                for (new_slabs) |*operand| operand.destroy(allocator, self.engine.s);
                allocator.free(new_slabs);
            }

            const new_bank = try gl.makeCacheBank(self.engine.s, new_slabs);

            self.entries.appendAssumeCapacity(.{
                .layer_index = li,
                .slices = slices,
                .slabs = new_slabs,
                .bank = new_bank,
            });
            return cursor;
        }

        /// Infallibly copies warm slab bytes into `tail` and swaps all staged layers into `engine.layers`.
        /// When zero layers were staged, leaves `committed == false` so `deinit()` tears down any `created_union`.
        fn commit(self: *Install) usize {
            if (self.entries.items.len == 0) return 0;
            const allocator = self.engine.allocator;
            for (self.entries.items) |entry| {
                const layer = &self.engine.layers[entry.layer_index];
                const gl = layer.grouped.?;
                if (layer.slabs.len == quant.component_count) {
                    for (layer.slabs, entry.slabs) |old, new| {
                        if (!old.present or !new.present) continue;
                        const ob = (old.slab orelse continue).bytes;
                        const nb = (new.slab orelse continue).bytes;
                        const copy_len = @min(ob.len, nb.len);
                        @memcpy(nb[0..copy_len], ob[0..copy_len]);
                    }
                }
                gl.cache_ragged.deinit();
                for (layer.slabs) |*operand| operand.destroy(allocator, self.engine.s);
                if (layer.slabs.len != 0) allocator.free(layer.slabs);
                layer.slabs = entry.slabs;
                layer.alias_slices = entry.slices;
                layer.aliased = true;
                gl.cache_ragged = entry.bank;
            }
            self.committed = true;
            return self.entries.items.len;
        }
    };

    const Lease = struct {
        const Entry = struct {
            layer_index: u16,
            saved: []u16,
        };

        engine: *Engine,
        entries: std.ArrayList(Entry) = .empty,
        committed: bool = false,

        fn init(engine: *Engine) Lease {
            return .{ .engine = engine };
        }

        fn deinit(self: *Lease) void {
            if (self.entries.capacity != 0) {
                const allocator = self.engine.allocator;
                if (!self.committed) {
                    for (self.entries.items) |entry| {
                        if (entry.saved.len != 0) allocator.free(entry.saved);
                    }
                }
                self.entries.deinit(allocator);
            }
            self.* = undefined;
        }

        fn stageLayers(self: *Lease) !void {
            var eligible: usize = 0;
            for (self.engine.layers) |*layer| {
                if (layer.aliased and layer.active and !layer.borrowed and layer.grouped != null) eligible += 1;
            }
            if (eligible == 0) return;
            const allocator = self.engine.allocator;
            try self.entries.ensureTotalCapacity(allocator, eligible);
            for (self.engine.layers, 0..) |*layer, li| {
                if (!layer.aliased or !layer.active or layer.borrowed) continue;
                const gl = layer.grouped orelse continue;
                self.engine.prefetchWait(@intCast(li));
                var ready_count: usize = 0;
                for (gl.caches[0..gl.caches_made]) |*cache| {
                    for (cache.slot_to_expert, cache.ready) |expert, ready| {
                        if (ready and expert != std.math.maxInt(u16)) ready_count += 1;
                    }
                }
                const saved: []u16 = if (ready_count == 0) &.{} else try allocator.alloc(u16, ready_count);
                var at: usize = 0;
                for (gl.caches[0..gl.caches_made], 0..) |*cache, g| {
                    for (cache.slot_to_expert, cache.ready) |expert, ready| {
                        if (ready and expert != std.math.maxInt(u16)) {
                            saved[at] = @intCast(gl.groups.base[g] + expert);
                            at += 1;
                        }
                    }
                }
                self.entries.appendAssumeCapacity(.{ .layer_index = @intCast(li), .saved = saved });
            }
        }

        /// Acquires the arena tail lease first, then infallibly commits every staged layer's saved list and cache reset.
        fn takeAndCommit(self: *Lease) !void {
            try core.arenaTakeLease();
            if (self.entries.items.len == 0) {
                self.committed = true;
                return;
            }
            const allocator = self.engine.allocator;
            for (self.entries.items) |entry| {
                const layer = &self.engine.layers[entry.layer_index];
                const gl = layer.grouped.?;
                if (layer.saved.len != 0) allocator.free(layer.saved);
                layer.saved = entry.saved;
                gl.resetCaches();
                layer.borrowed = true;
                layer.spec_dirty = true;
            }
            self.committed = true;
        }
    };
};

/// Writes the slot each expert reads from as the cache stands (-1 = not a ready
/// hit) into `out`; returns whether any entry changed.
pub fn refreshSpecMap(expert_to_slot: []const i32, ready: []const bool, out: []i32) bool {
    var changed = false;
    for (out, expert_to_slot) |*cached, raw| {
        const now: i32 = if (raw >= 0 and ready[@intCast(raw)]) raw else -1;
        if (cached.* != now) {
            cached.* = now;
            changed = true;
        }
    }
    return changed;
}

/// `refreshSpecMap` for a rate-grouped layer: the GLOBAL slot of each expert (its pool's base plus its slot).
fn refreshGroupedSpecMap(gl: *const GroupedLayer, out: []i32) bool {
    var changed = false;
    for (0..gl.groups.count) |g| {
        const cache = &gl.caches[g];
        const base = gl.groups.base[g];
        for (cache.expert_to_slot, 0..) |raw, local| {
            const now: i32 = if (raw >= 0 and cache.ready[@intCast(raw)]) @as(i32, @intCast(gl.slot_base[g])) + raw else -1;
            if (out[base + local] != now) {
                out[base + local] = now;
                changed = true;
            }
        }
    }
    return changed;
}

/// A speculative expert result is exact only when the host resolution read
/// every routed id from the slot the GPU gathered for it.
pub fn specMatches(map: []const i32, ids: []const u16, remapped: []const u16, workspace: bool) bool {
    if (workspace or ids.len != remapped.len) return false;
    for (ids, remapped) |expert, slot| if (!specPickHeld(map, expert, slot)) return false;
    return true;
}

/// Whether the GPU read `expert` from `slot`, the slot the host resolved it to.
pub fn specPickHeld(map: []const i32, expert: u16, slot: u16) bool {
    return expert < map.len and map[expert] >= 0 and map[expert] == slot;
}

fn createSlabSet(allocator: std.mem.Allocator, store: *const ExpertStore, count: u32, s: mlx.mlx_stream) ![]SlabOperand {
    return createSlabSetAt(allocator, store, null, count, s);
}

fn createSlabSetAt(allocator: std.mem.Allocator, store: *const ExpertStore, layer: ?u16, count: u32, s: mlx.mlx_stream) ![]SlabOperand {
    const n = store.componentCount();
    const slabs = try allocator.alloc(SlabOperand, n);
    errdefer allocator.free(slabs);
    var made: usize = 0;
    errdefer for (slabs[0..made]) |*operand| operand.destroy(allocator, s);
    while (made < n) : (made += 1) {
        const spec = if (layer) |li| store.slabSpecAt(li, made) else store.slabSpec(made);
        slabs[made] = if (!store.componentPresent(made) or spec.slot_bytes == 0)
            SlabOperand.absent()
        else if (spec.exl3 and spec.packed_n != 0)
            try SlabOperand.createShaped(allocator, count, &.{ @intCast(spec.rows), @intCast(spec.cols / spec.packed_n), @intCast(spec.packed_n) }, spec.dtype, spec.elem_bytes, s)
        else if (spec.exl3)
            try SlabOperand.createShaped(allocator, count, &.{@intCast(spec.cols)}, spec.dtype, spec.elem_bytes, s)
        else
            try SlabOperand.createTyped(allocator, count, spec.rows, spec.cols, spec.dtype, spec.elem_bytes, s);
    }
    return slabs;
}

/// The nine slabs of a rate-grouped layer's cache (`slots` per group) or, with `slots` null, of the union workspace
/// (`elems` trellis elements per projection): trellis flat per projection, `rows` scale rows. Scale widths and
/// dtypes come from `layer`.
fn groupedSlabBytes(layer: *const GroupedLayer, slots: ?[]const u32, rows: u32, elems: ?[3]usize, made: usize) usize {
    const pi = made / 3;
    const raw: usize = if (made % 3 == 0)
        (if (slots) |per_group| layer.trellisElems(pi, per_group) else elems.?[pi]) * 2
    else
        @as(usize, rows) * @as(usize, @intCast(layer.pieceBytes(0, made)));
    return io_mod.pageRoundUp(raw);
}

/// Page-rounded total backing bytes required to alias all rate-grouped cache slabs for `layer`.
pub fn layerSlabBytes(layer: *const GroupedLayer) u64 {
    const per_group = layer.slots[0..layer.groups.count];
    var total: u64 = 0;
    for (0..quant.component_count) |ci| total += groupedSlabBytes(layer, per_group, layer.cache_slots, null, ci);
    return total;
}

fn createGroupedSlabsWith(
    allocator: std.mem.Allocator,
    layer: *const GroupedLayer,
    slots: ?[]const u32,
    rows: u32,
    s: mlx.mlx_stream,
    elems: ?[3]usize,
    slices: ?[]const []align(io_mod.align_bytes) u8,
) ![]SlabOperand {
    const n = quant.component_count;
    if (slices) |sl| if (sl.len != n) return error.InvalidExpertGeometry;
    const slabs = try allocator.alloc(SlabOperand, n);
    errdefer allocator.free(slabs);
    var made: usize = 0;
    errdefer for (slabs[0..made]) |*operand| operand.destroy(allocator, s);
    while (made < n) : (made += 1) {
        const pi = made / 3;
        const backing: ?[]align(io_mod.align_bytes) u8 = if (slices) |sl| sl[made] else null;
        slabs[made] = if (made % 3 == 0)
            try SlabOperand.createFlatWithSlab(allocator, if (slots) |per_group| layer.trellisElems(pi, per_group) else elems.?[pi], .uint16, 2, s, backing)
        else
            try SlabOperand.createShapedWithSlab(allocator, rows, &.{@intCast(layer.pieceBytes(0, made) / 2)}, .float16, 2, s, backing);
    }
    return slabs;
}

fn createGroupedSlabs(allocator: std.mem.Allocator, layer: *const GroupedLayer, slots: ?[]const u32, rows: u32, s: mlx.mlx_stream, elems: ?[3]usize) ![]SlabOperand {
    return createGroupedSlabsWith(allocator, layer, slots, rows, s, elems, null);
}

fn createGroupedSlabsAliased(
    allocator: std.mem.Allocator,
    layer: *const GroupedLayer,
    slots: []const u32,
    rows: u32,
    s: mlx.mlx_stream,
    slices: []const []align(io_mod.align_bytes) u8,
) ![]SlabOperand {
    return createGroupedSlabsWith(allocator, layer, slots, rows, s, null, slices);
}

fn presentSlabCount(slabs: []const SlabOperand) u64 {
    var count: u64 = 0;
    for (slabs) |operand| {
        if (operand.present) count += 1;
    }
    return count;
}

/// A wide route's SSD fill in stages: stage 0 every miss's scale pieces, stage 1 + g rate group g's trellis.
/// A missed expert whose scales are being read from the SSD: where each scale component lands.
const ScaleRead = struct { expert: u16, dst: [quant.component_count][]u8 = @splat(&.{}) };

/// The scale vectors of every expert the engine has read them for (`Engine.keepScales`), in host memory: a later miss
/// of the expert copies them from here and reads only its trellis. One entry an expert, its scale components in
/// component order.
pub const KeptScales = struct {
    entries: []?[]u8,
    experts: usize,
    bytes: u64 = 0,
    /// Experts whose scales were read from the SSD and kept.
    read: u64 = 0,
    /// Misses filled from here.
    served: u64 = 0,

    fn at(self: *KeptScales, layer: u16, expert: usize) *?[]u8 {
        return &self.entries[@as(usize, layer) * self.experts + expert];
    }

    fn deinit(self: *KeptScales, allocator: std.mem.Allocator) void {
        for (self.entries) |entry| if (entry) |bytes| allocator.free(bytes);
        allocator.free(self.entries);
    }
};

pub const Staged = struct {
    layer: u16,
    gl: *GroupedLayer,
    groups: usize,
    /// Slab sets the route fills and leases: the layer's cache, then the union workspace when a group spills.
    sets: usize,
    begun: [2]usize = @splat(0),
    spans: [1 + quant.rate_group_limit]std.ArrayList(io_mod.FillSpan) = @splat(.empty),
    /// Admitted misses as (group, slot), ready once every stage has landed.
    admitted: std.ArrayList([2]u16) = .empty,
    /// The scales stage 0 reads, kept once it has landed.
    scale_reads: std.ArrayList(ScaleRead) = .empty,
    misses: u64 = 0,
    /// Stages read so far.
    done: usize = 0,
    ended: bool = false,
    /// The ranges each stage is still writing, marked in `fill_marks` (keyed by their start) when the route's caller reads
    /// stage by stage on the engine; empty otherwise, where the slabs are marked whole.
    marks: [1 + quant.rate_group_limit]std.ArrayList(usize) = @splat(.empty),
    /// Each group's overflow into the union, kept for the bank a ranged route builds once the scales have landed.
    overflow: [quant.rate_group_limit]u32 = @splat(0),

    pub fn stages(self: *const Staged) usize {
        return 1 + self.groups;
    }

    /// Stage `stage` writes `range` until it lands: marked, and kept to unmark. The room to keep it comes first, so a
    /// range is never marked with nothing to unmark it.
    fn mark(self: *Staged, allocator: std.mem.Allocator, stage: usize, range: [2]usize) !void {
        try self.marks[stage].ensureUnusedCapacity(allocator, 1);
        self.markAssumeCapacity(stage, range);
    }

    fn markAssumeCapacity(self: *Staged, stage: usize, range: [2]usize) void {
        fill_marks.add(range[0], range[1] - range[0]);
        self.marks[stage].appendAssumeCapacity(range[0]);
    }

    /// Stage `stage` has landed: its ranges may be read.
    fn unmark(self: *Staged, stage: usize) void {
        for (self.marks[stage].items) |begin| fill_marks.remove(begin);
        self.marks[stage].clearRetainingCapacity();
    }

    fn slabSets(self: *const Staged, engine: *Engine) [2][]SlabOperand {
        return .{ engine.layers[self.layer].slabs, engine.grouped_union };
    }

    /// Gives the slabs back unpublished and drops the admitted misses from the caches.
    fn abort(self: *Staged, engine: *Engine) void {
        for (self.slabSets(engine)[0..self.sets], self.begun[0..self.sets]) |set, begun| for (set[0..begun]) |*operand| abortFill(operand);
        self.begun = @splat(0);
        for (0..self.stages()) |stage| self.unmark(stage);
        for (self.gl.caches[0..self.groups]) |*cache| cache.invalidateUnready();
    }

    fn destroy(self: *Staged, allocator: std.mem.Allocator) void {
        for (0..self.stages()) |stage| self.unmark(stage);
        for (&self.marks) |*list| list.deinit(allocator);
        for (&self.spans) |*list| list.deinit(allocator);
        self.admitted.deinit(allocator);
        self.scale_reads.deinit(allocator);
        allocator.destroy(self);
    }
};

pub const Prepared = struct {
    allocator: std.mem.Allocator,
    gate: mlx.mlx_array = .{ .ctx = null },
    up: mlx.mlx_array = .{ .ctx = null },
    down: mlx.mlx_array = .{ .ctx = null },
    remapped: []u16,
    raw_gate_up: mlx.mlx_array = .{ .ctx = null },
    raw_down: mlx.mlx_array = .{ .ctx = null },
    quant_raw: [quant.component_count]mlx.mlx_array = @splat(.{ .ctx = null }),
    quantized: bool = false,
    owns_quant_views: bool = false,
    workspace: bool = false,
    /// A rate-grouped layer's bank over the slabs, indexed by the global slot ids in `remapped`.
    ragged: ?*const Ragged = null,
    held: [HELD_MAX]?HeldLease = @splat(null),
    defer_to: ?*Engine = null,
    /// A split route's own bank (`ragged` points at it), freed with the route.
    split: ?*Ragged = null,
    /// A wide route's fill, read by `Engine.fillStaged`; one dropped before it ends is aborted.
    staged: ?*Staged = null,

    pub fn quantOperand(self: *const Prepared, c: quant.Component) mlx.mlx_array {
        return self.quant_raw[@backingInt(c)];
    }

    pub fn deinit(self: *Prepared) void {
        if (self.gate.ctx != null) _ = mlx.mlx_array_free(self.gate);
        if (self.up.ctx != null) _ = mlx.mlx_array_free(self.up);
        if (self.down.ctx != null) _ = mlx.mlx_array_free(self.down);
        if (self.raw_gate_up.ctx != null) _ = mlx.mlx_array_free(self.raw_gate_up);
        if (self.raw_down.ctx != null) _ = mlx.mlx_array_free(self.raw_down);
        if (self.owns_quant_views) for (self.quant_raw) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
        };
        for (self.held) |entry| {
            const held = entry orelse continue;
            if (self.defer_to) |engine| {
                if (engine.deferReader(held)) continue;
            }
            held.slab.release(held.lease) catch {};
            held.slab.retire() catch {};
        }
        if (self.staged) |st| {
            if (!st.ended) if (self.defer_to) |engine| st.abort(engine);
            st.destroy(self.allocator);
        }
        if (self.split) |bank| {
            bank.deinit();
            self.allocator.destroy(bank);
        }
        self.allocator.free(self.remapped);
        self.* = undefined;
    }
};

const FusedViews = struct {
    gate: mlx.mlx_array,
    up: mlx.mlx_array,
    down: mlx.mlx_array,
};

/// Reads experts a later layer is expected to pick into that layer's pool, on a thread of its own, so a miss the router
/// has not made yet is a hit when the layer is queued. A job owns its layer's cache until `Engine.prefetchWait` returns.
pub const Prefetcher = struct {
    pub const rows_max = 16;
    pub const cand_max = 12;
    const jobs_max = 32;
    comptime {
        std.debug.assert(rows_max * cand_max <= prefetch_plan.candidates_max);
    }

    const Job = struct {
        layer: u16,
        rows: u8,
        n: u8,
        m: u8,
        reserved: u64 = 0,
        /// `rows` rows of `n` ranked candidates, and the router pick score predicted for each.
        cand: [prefetch_plan.candidates_max]u16,
        score: [prefetch_plan.candidates_max]f32,
    };

    pool: *io_mod.FillPool,
    thread: std.Thread,
    mu: std.Io.Mutex = .init,
    /// Read budget; `mu` guards it, the host refills it and the thread spends it.
    credit: PrefetchCredit,
    /// The fewest bytes one expert read takes; below it in credit no prediction is worth making.
    min_bytes: u64 = 0,
    cv: std.Io.Condition = .init,
    jobs: [jobs_max]Job = undefined,
    head: usize = 0,
    len: usize = 0,
    busy: i32 = -1,
    quit: bool = false,
    /// Jobs queued or running; zero lets the host skip the lock.
    live: std.atomic.Value(u32) = .init(0),
    jobs_queued: std.atomic.Value(u64) = .init(0),
    jobs_run: std.atomic.Value(u64) = .init(0),
    experts_read: std.atomic.Value(u64) = .init(0),
    /// Wanted experts a job did not read for lack of credit.
    experts_skipped: std.atomic.Value(u64) = .init(0),
    host_wait_ns: std.atomic.Value(u64) = .init(0),
    job_ns: std.atomic.Value(u64) = .init(0),
};

pub const probe_widths = [_]usize{ 2, 4, 8 };
const probe_ns: u64 = 50 * std.time.ns_per_ms;

/// What `Engine.probeReadRate` read: the rate at each of `probe_widths` and the best of them, in bytes a second.
pub const ProbeReading = struct { bps: [probe_widths.len]f64, max_bps: f64 };

/// Below this share of the routed rows kept, a drop's answers say nothing of the model's quality (`kept_share`).
const drop_quality_floor = 0.5;

pub const Engine = struct {
    allocator: std.mem.Allocator,
    geometry: Geometry,
    kept: ?KeptScales = null,
    drop_owned: ?*expert_usage.Drop = null,
    /// Per routed layer, the `[experts]` row a router adds to its logits so it never picks a dropped expert
    /// (`dropMask`), made on the first forward that asks.
    drop_masks: []mlx.mlx_array = &.{},
    /// The pack's `expert_usage.json` counts, `[routed layer][expert id]`: ranks what `warmCache` preloads.
    warm_usage: ?expert_usage.Usage = null,
    plan: CachePlan,
    /// `fillStats().bytes_read` already added to `expert_stats.process`.
    read_reported: u64 = 0,
    store: ExpertStore,
    layers: []LayerState,
    s: mlx.mlx_stream,
    forward_count: u64 = 0,
    io_pool: ?*io_mod.FillPool = null,
    prefetcher: ?*Prefetcher = null,
    fds: []std.c.fd_t = &.{},
    union_slabs: []SlabOperand = &.{},
    /// The union workspace of the rate-grouped layers: sized for the largest of them. A resident pack makes it only
    /// while a layer is released (`borrowLayer`), sized for the layers that may be.
    grouped_union: []SlabOperand = &.{},
    union_elems: [3]usize = @splat(0),
    slab_imports: u64 = 0,
    fallback_imports: u64 = 0,
    fill_experts_total: u64 = 0,
    fill_bytes_total: u64 = 0,
    bulk_bytes_read: u64 = 0,
    fill_ns_total: u64 = 0,
    hosted_ns_forward: u64 = 0,
    hosted_overshoot_ns_forward: u64 = 0,
    hosted_ns_total: u64 = 0,
    hosted_ticks_total: std.atomic.Value(u64) = .init(0),
    /// Full cache copies a route took to be able to undo itself (`CacheUndo`).
    cache_snapshots: u64 = 0,
    /// The ages a hit-only resolve overwrote, kept between routes.
    age_log: std.ArrayList(AgedSlot) = .empty,
    /// Reused per-route buffers for host routes (`prepareSlab`, `prepareGrouped`, `prepareSplit`, `prepareBorrowed`).
    route_scratch: RouteScratch = .{},
    copy_ns_total: u64 = 0,
    copy_bytes_total: u64 = 0,
    /// Wide routes whose fill the caller staged (`prepareHostStaged`).
    staged_routes: u64 = 0,
    /// The next staged route marks the ranges its stages write instead of the slabs whole (`prepareHostStagedRanged`).
    range_marks: bool = false,
    /// Defer `splitBank` until `finishPrefillSplit` so `fill_marks` clear before `concatenate` reads the scale slabs.
    defer_split_bank: bool = false,
    /// When true (during `cooler_warm.warmServed` outside the billed `longest` request), routes remap uncached
    /// expert ids on the host to ready cached experts inside the same rate-group pool (or layer cache) and suppress
    /// speculative prefetch fills, eliminating throwaway SSD reads while keeping GPU kernels unchanged.
    warm_cache_only: bool = false,
    forward_clock: Clock,
    last: Breakdown = .{},
    route_linear: RouteClass = .{},
    route_full: RouteClass = .{},
    pending: [PENDING_READERS_MAX]?HeldLease = @splat(null),
    /// The first layer whose pool a prefill may release (`borrowLayer`), and where the bytes still lendable are
    /// published (`ModelConfig.expert_borrow_bytes`, read by admission on other threads).
    borrow_from: u16 = std.math.maxInt(u16),
    borrow_publish: ?*u64 = null,
    /// Where this engine's share of `lent_total` is published (`ModelConfig.expert_lent_bytes`).
    lent_publish: ?*u64 = null,
    /// This engine's share of `lent_total`, as last published.
    lent_published: u64 = 0,
    /// Routed ids the lossy pick replaced on rate-grouped layers, of the ids it saw (`swapGroupedMisses`).
    swapped_ids: u64 = 0,
    swap_seen_ids: u64 = 0,
    swap_reported_at: u64 = 0,
    bias_logged: bool = false,
    /// `Options.cache_bias`: this load's, never another's.
    cache_bias: f32 = 0,
    /// Active background load (`startAsyncResidentLoad` or `startAsyncWarmCache`); joined before use or in `deinit`.
    async_task: ?*AsyncTask = null,
    resident_pending: bool = false,
    warm_done_async: bool = false,
    /// Persistent background coordinator for overlapping prefill SSD fills (`startPrefillSplit` / `finishPrefillSplit`).
    prefill_task: ?*PrefillTask = null,
    prefill_prep: ?Prepared = null,
    prefill_spans: ?[]io_mod.FillSpan = null,

    const AsyncKind = enum { resident, warm_cache };
    const AsyncTask = struct {
        thread: std.Thread,
        kind: AsyncKind,
        err: ?anyerror = null,
        handled: bool = false,
        bytes: u64 = 0,
        elapsed_ns: u64 = 0,
    };

    const PrefillTask = struct {
        thread: std.Thread = undefined,
        mu: std.Io.Mutex = .init,
        cv: std.Io.Condition = .init,
        quit: bool = false,
        has_job: bool = false,
        done: std.atomic.Value(bool) = .init(true),
        pool: *io_mod.FillPool,
        fds: []const std.c.fd_t,
        plan: ?io_mod.FillPlan = null,
        err: ?anyerror = null,
        elapsed_ns: u64 = 0,

        fn main(self: *PrefillTask) void {
            const io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            while (!self.quit) {
                while (!self.has_job and !self.quit) self.cv.wait(io, &self.mu) catch {};
                if (self.quit) break;
                self.has_job = false;
                var plan = self.plan.?;
                self.mu.unlock(io);
                var clock = Clock.init();
                const outcome = self.pool.run(self.fds, &plan);
                const elapsed = clock.lap();
                self.mu.lockUncancelable(io);
                self.elapsed_ns = elapsed;
                self.err = if (outcome) |_| null else |e| e;
                self.done.store(true, .release);
                self.cv.broadcast(io);
            }
        }
    };

    pub fn pendingReaders(self: *const Engine) usize {
        var n: usize = 0;
        for (self.pending) |entry| {
            if (entry != null) n += 1;
        }
        return n;
    }

    pub fn drainPendingReaders(self: *Engine) void {
        for (&self.pending) |*entry| {
            const held = entry.* orelse continue;
            held.slab.release(held.lease) catch {};
            held.slab.retire() catch {};
            entry.* = null;
        }
    }

    fn deferReader(self: *Engine, held: HeldLease) bool {
        for (&self.pending) |*entry| {
            if (entry.* != null) continue;
            entry.* = held;
            return true;
        }
        return false;
    }

    pub fn initWithOptions(allocator: std.mem.Allocator, model_dir: []const u8, geometry: Geometry, requested_bytes: u64, s: mlx.mlx_stream, opts: Options) !Engine {
        const cat = opts.catalog orelse CheckpointCatalog.currentFor(model_dir);
        var store = if (cat) |c|
            try ExpertStore.openLayoutFromCatalog(allocator, c, geometry, opts.layout)
        else
            try ExpertStore.openLayout(allocator, model_dir, geometry, opts.layout);
        errdefer store.deinit();
        // Pair-major tiles are the pools' tile-major order; the pack order's pools cannot take them without a reshuffle back.
        if (store.quantized) |q| if (q.tile_order == .pair_major and !opts.tile_major) return error.Exl3TileOrderNeedsTileMajor;
        var sized = geometry;
        if (store.quantized) |*q| sized.shape = q.shape();
        const plan = try cachePlanBytesForGeometry(requested_bytes, sized, store.perExpertBytes());
        var engine = Engine{
            .allocator = allocator,
            .geometry = geometry,
            .plan = plan,
            .store = store,
            .layers = &.{},
            .s = s,
            .forward_clock = Clock.init(),
            .cache_bias = opts.cache_bias,
        };
        errdefer engine.releaseSlabs();
        errdefer engine.age_log.deinit(allocator);
        errdefer engine.route_scratch.deinit(allocator);
        const fds = try allocator.alloc(std.c.fd_t, engine.store.fileCount());
        for (fds, 0..) |*fd, i| fd.* = engine.store.fdAt(i);
        engine.fds = fds;
        engine.io_pool = try io_mod.FillPool.create(allocator, .{
            .workers = opts.io_workers,
            .bounce_cap = opts.bounce_size,
            .coalesce_max = COALESCE_MAX,
        });
        const before_fallback = io_mod.fallback_imports.load(.monotonic);
        const layers = try allocator.alloc(LayerState, geometry.layers);
        for (layers) |*layer| layer.* = .{ .cache = GroupCache.empty(allocator) };
        engine.layers = layers;
        var initialized: usize = 0;
        errdefer {
            // The layers' slabs go before the layers: the outer `releaseSlabs` finds none left.
            engine.releaseSlabs();
            for (layers[0..initialized]) |*layer| if (layer.active) layer.cache.deinit();
            engine.layers = &.{};
            allocator.free(layers);
        }
        const allot = if (plan.resident) null else try profiledAllot(allocator, model_dir, &engine.store, geometry, plan);
        defer if (allot) |bytes| allocator.free(bytes);
        var any_uniform = false;
        for (layers, 0..) |*layer, layer_index| {
            initialized += 1;
            if (!engine.store.hasExpertLayer(@intCast(layer_index))) continue;
            if (engine.store.quantized) |*q| if (q.groupsOf(@intCast(layer_index))) |groups| {
                const grouped = try allocator.create(GroupedLayer);
                const layer_allot = if (plan.resident)
                    groups.allBytes(geometry.hidden, geometry.intermediate)
                else if (allot) |bytes| bytes[layer_index] else @as(u64, plan.slots_per_layer) * plan.expert_bytes;
                grouped.* = GroupedLayer.init(allocator, groups.*, geometry.hidden, geometry.intermediate, layer_allot, opts.tile_major, q.tile_order == .pair_major) catch |err| {
                    allocator.destroy(grouped);
                    return err;
                };
                layer.* = .{ .cache = GroupCache.empty(allocator), .grouped = grouped, .active = true };
                var per_group: [quant.rate_group_limit]u32 = undefined;
                @memcpy(per_group[0..groups.count], grouped.slots[0..groups.count]);
                layer.slabs = try createGroupedSlabs(allocator, grouped, per_group[0..groups.count], grouped.cache_slots, s, null);
                engine.slab_imports += presentSlabCount(layer.slabs);
                continue;
            };
            any_uniform = true;
            layer.* = .{ .cache = try GroupCache.init(allocator, plan.slots_per_layer, geometry.experts), .active = true };
            layer.slabs = try createSlabSetAt(allocator, &engine.store, @intCast(layer_index), plan.slots_per_layer, s);
            engine.slab_imports += presentSlabCount(layer.slabs);
        }
        // The grouped layers share one union workspace, each projection sized for the layer that needs most of it.
        var widest: ?*const GroupedLayer = null;
        var union_elems: [3]usize = @splat(0);
        for (layers) |*layer| if (layer.grouped) |g| {
            widest = g;
            var every: [quant.rate_group_limit]u32 = undefined;
            for (every[0..g.groups.count], 0..) |*dst, gi| dst.* = g.groups.keptOf(gi);
            for (0..3) |pi| union_elems[pi] = @max(union_elems[pi], g.trellisElems(pi, every[0..g.groups.count]));
        };
        if ((any_uniform or widest == null) and !geometry.union_within_cache) {
            engine.union_slabs = try createSlabSet(allocator, &engine.store, geometry.kept(), s);
            engine.slab_imports += presentSlabCount(engine.union_slabs);
        }
        engine.union_elems = union_elems;
        if (widest != null and !makesGroupedUnion(geometry, plan.resident)) {
            for (layers) |*layer| if (layer.grouped) |g| try g.buildCacheBank(s, layer.slabs);
        } else if (widest) |shape| {
            engine.grouped_union = try createGroupedSlabs(allocator, shape, null, geometry.kept(), s, union_elems);
            engine.slab_imports += presentSlabCount(engine.grouped_union);
            for (layers) |*layer| if (layer.grouped) |g| try g.buildBanks(s, layer.slabs, engine.grouped_union);
        }
        engine.fallback_imports = io_mod.fallback_imports.load(.monotonic) - before_fallback;
        var min_slots: u32 = plan.slots_per_layer;
        var max_slots: u32 = plan.slots_per_layer;
        if (allot != null) {
            min_slots = std.math.maxInt(u32);
            max_slots = 0;
            for (layers) |*layer| if (layer.grouped) |g| {
                min_slots = @min(min_slots, g.cache_slots);
                max_slots = @max(max_slots, g.cache_slots);
            };
        }
        if (plan.resident) {
            if (opts.defer_resident_load) {
                engine.resident_pending = true;
            } else {
                const load_clock = @import("load_clock.zig");
                const cache_t0 = load_clock.now();
                defer load_clock.cacheDone(cache_t0);
                try engine.loadResident();
            }
        }
        if (pickInertLine(plan.resident, pick_tolerance)) |line| log.warn("{s}\n", .{line});
        var split_buf: [96]u8 = undefined;
        log.info("{s}", .{cacheSplitLine(&split_buf, allot != null, min_slots, max_slots)});
        if (geometry.drop) |d| {
            engine.drop_owned = opts.drop_owned;
            log.info("[expert-drop] n={d} per layer, {d} experts, {d:.2} GB not loaded, list from {s}\n", .{
                d.n, @as(u64, d.n) * moeLayerCount(geometry), @as(f64, @floatFromInt(engine.droppedBytes())) / 1e9, d.source,
            });
            const speed_only = d.kept_share < drop_quality_floor;
            log.info("[expert-drop] the kept experts held {d:.1}% of the routed rows the list counts{s}; a layer past its {d} keeps every expert\n", .{
                d.kept_share * 100, if (speed_only) ": its answers are a speed reading only, never a quality one" else "", d.rows.len,
            });
            if (d.moved != 0) log.info("[expert-drop] {d} experts kept to leave each rate group one, a less-used expert dropped in each place\n", .{d.moved});
        } else engine.drop_owned = opts.drop_owned;
        if (!plan.resident) engine.warm_usage = readWarmUsage(allocator, model_dir, moeLayerCount(geometry), geometry.experts);
        log.info("[expert-stream] cache {d:.3} GB, {d} slots/layer, workspace {d:.3} GB, bounce {d:.3} GB, fallback_imports={d}\n", .{
            @as(f64, @floatFromInt(plan.cache_bytes)) / 1e9,
            plan.slots_per_layer,
            @as(f64, @floatFromInt(plan.workspace_bytes)) / 1e9,
            @as(f64, @floatFromInt(plan.bounce_bytes)) / 1e9,
            engine.fallback_imports,
        });
        expert_stats.process.engine(true, plan.cache_bytes);
        return engine;
    }

    fn releaseSlabs(self: *Engine) void {
        // A bank's arrays alias the slabs, so they go first.
        for (self.layers) |*layer| if (layer.grouped) |grouped| {
            grouped.deinitBanks();
            grouped.deinitCaches();
            self.allocator.destroy(grouped);
            layer.grouped = null;
        };
        for (self.layers) |*layer| {
            if (layer.spec_slots.ctx != null) _ = mlx.mlx_array_free(layer.spec_slots);
            layer.spec_slots = .{ .ctx = null };
            if (layer.spec_raw.ctx != null) _ = mlx.mlx_array_free(layer.spec_raw);
            layer.spec_raw = .{ .ctx = null };
            if (layer.spec_pen.ctx != null) _ = mlx.mlx_array_free(layer.spec_pen);
            layer.spec_pen = .{ .ctx = null };
            if (layer.resident_map.ctx != null) _ = mlx.mlx_array_free(layer.resident_map);
            layer.resident_map = .{ .ctx = null };
            if (layer.starved.len != 0) self.allocator.free(layer.starved);
            layer.starved = &.{};
            if (layer.spec_host.len != 0) self.allocator.free(layer.spec_host);
            layer.spec_host = &.{};
            for (layer.slabs) |*operand| operand.destroy(self.allocator, self.s);
            if (layer.slabs.len != 0) self.allocator.free(layer.slabs);
            layer.slabs = &.{};
            if (layer.alias_slices.len != 0) self.allocator.free(layer.alias_slices);
            layer.alias_slices = &.{};
            layer.aliased = false;
            if (layer.saved.len != 0) self.allocator.free(layer.saved);
            layer.saved = &.{};
        }
        for (self.union_slabs) |*operand| operand.destroy(self.allocator, self.s);
        if (self.union_slabs.len != 0) self.allocator.free(self.union_slabs);
        self.union_slabs = &.{};
        for (self.grouped_union) |*operand| operand.destroy(self.allocator, self.s);
        if (self.grouped_union.len != 0) self.allocator.free(self.grouped_union);
        self.grouped_union = &.{};
        if (self.io_pool) |pool| pool.destroy();
        self.io_pool = null;
        if (self.fds.len != 0) self.allocator.free(self.fds);
        self.fds = &.{};
    }

    fn abortAsyncTask(self: *Engine) void {
        const task = self.async_task orelse return;
        task.thread.join();
        if (task.err) |e| log.warn("[expert-stream] background {s} fill ended in {s}; the engine is being torn down\n", .{ @tagName(task.kind), @errorName(e) });
        self.allocator.destroy(task);
        self.async_task = null;
    }

    pub fn deinit(self: *Engine) void {
        self.abortAsyncTask();
        self.stopPrefillTask();
        expert_stats.process.engine(false, self.plan.cache_bytes);
        self.publishLent(0);
        self.stopPrefetch();
        self.drainPendingReaders();
        self.releaseSlabs();
        for (self.layers) |*layer| if (layer.active) layer.cache.deinit();
        self.allocator.free(self.layers);
        self.age_log.deinit(self.allocator);
        self.route_scratch.deinit(self.allocator);
        self.store.deinit();
        for (self.drop_masks) |m| if (m.ctx != null) {
            _ = mlx.mlx_array_free(m);
        };
        if (self.drop_masks.len != 0) self.allocator.free(self.drop_masks);
        if (self.drop_owned) |d| {
            d.deinit();
            self.allocator.destroy(d);
        }
        if (self.warm_usage) |*u| u.deinit();
        if (self.kept) |*k| k.deinit(self.allocator);
        self.* = undefined;
    }

    /// From here on the scales of an expert read from the SSD stay in host memory (`KeptScales`).
    pub fn keepScales(self: *Engine) !void {
        if (self.kept != null) return;
        const entries = try self.allocator.alloc(?[]u8, @as(usize, self.geometry.layers) * self.geometry.experts);
        @memset(entries, null);
        self.kept = .{ .entries = entries, .experts = self.geometry.experts };
    }

    /// Copies scale component `ci` of `expert` to `dst` from the kept ones; false where none is kept, and the
    /// caller reads it. Marks `txn.markIoStarted()` before writing whenever `writes_cache` is true so rollback
    /// never restores the pre-fill cache map over overwritten bytes.
    fn copyKeptScale(self: *Engine, txn: *FillTxn, writes_cache: bool, layer: u16, expert: u16, ci: usize, dst: []u8) bool {
        const k = &(self.kept orelse return false);
        const entry = k.at(layer, expert).* orelse return false;
        if (writes_cache) txn.markIoStarted();
        var at: usize = 0;
        for (0..ci) |cj| {
            if (cj % 3 != 0) at += self.store.spanAt(layer, expert, cj).len;
        }
        @memcpy(dst, entry[at..][0..dst.len]);
        if (ci == 1) k.served += 1;
        return true;
    }

    /// Keeps the scales `reads` name, which have landed.
    fn keepRead(self: *Engine, layer: u16, reads: []const ScaleRead) !void {
        const k = &(self.kept orelse return);
        for (reads) |r| {
            const entry = k.at(layer, r.expert);
            if (entry.* != null) continue;
            var total: usize = 0;
            for (r.dst) |d| total += d.len;
            const bytes = try self.allocator.alloc(u8, total);
            var at: usize = 0;
            for (r.dst) |d| {
                @memcpy(bytes[at..][0..d.len], d);
                at += d.len;
            }
            entry.* = bytes;
            k.bytes += total;
            k.read += 1;
        }
    }

    /// Bytes `--drop-expert` leaves unloaded: each dropped expert at its own rate group's size.
    pub fn droppedBytes(self: *const Engine) u64 {
        const d = self.geometry.drop orelse return 0;
        var total: u64 = 0;
        for (self.layers) |layer| {
            if (!layer.active) continue;
            if (layer.grouped) |gl| {
                for (0..gl.groups.count) |g| total += @as(u64, gl.groups.dropped[g]) * gl.expertBytes(g);
            } else total += @as(u64, d.n) * self.plan.expert_bytes;
        }
        return total;
    }

    pub fn cacheSlotBytes(self: *const Engine, layer: u16, slot: u16, component: Component) []u8 {
        return self.cacheSlotBytesAt(layer, slot, @backingInt(component));
    }

    pub fn cacheSlotBytesAt(self: *const Engine, layer: u16, slot: u16, ci: usize) []u8 {
        if (layer >= self.layers.len or !self.layers[layer].active or self.layers[layer].grouped != null or ci >= self.layers[layer].slabs.len)
            return &.{};
        return self.layers[layer].slabs[ci].slotBytes(slot);
    }

    pub fn unionSlotBytes(self: *const Engine, position: u16, component: Component) []u8 {
        return self.unionSlotBytesAt(position, @backingInt(component));
    }

    pub fn unionSlotBytesAt(self: *const Engine, position: u16, ci: usize) []u8 {
        return self.union_slabs[ci].slotBytes(position);
    }

    pub fn slotReady(self: *const Engine, layer: u16, slot: u16) bool {
        return layer < self.layers.len and self.layers[layer].active and self.layers[layer].grouped == null and self.layers[layer].cache.ready[slot];
    }

    pub fn warmSlotsPerLayer(self: *const Engine) u16 {
        return warmSlotCount(self.plan.slots_per_layer);
    }

    pub fn noteRoute(self: *Engine, layer: u16, full_attn: bool, detail: RouteDetail) void {
        if (layer < self.layers.len) {
            self.layers[layer].stats.host_sync_ns +|= detail.totalNs();
            self.layers[layer].stats.host_routes += 1;
        }
        if (full_attn) self.route_full.add(detail) else self.route_linear.add(detail);
    }

    pub fn routeProbeActive(self: *const Engine) bool {
        const next = self.forward_count + 1;
        return next <= 3 or next % BREAKDOWN_EVERY == BREAKDOWN_EVERY / 2;
    }

    /// Routes of every layer whose picks the host read (`noteRoute`) since the engine began.
    pub fn hostRoutes(self: *const Engine) u64 {
        var n: u64 = 0;
        for (self.layers) |*layer| n += layer.stats.host_routes;
        return n;
    }

    pub fn noteExpertCompute(self: *Engine, layer: u16, nanoseconds: u64) void {
        if (layer < self.layers.len) self.layers[layer].stats.compute_ns += nanoseconds;
    }

    pub fn pickState(self: *Engine, layer: u16, cached_out: []bool) ?[]u8 {
        if (layer >= self.layers.len or self.layers[layer].grouped != null) return null;
        const cache = &self.layers[layer].cache;
        cache.cachedMask(cached_out);
        return cache.swap_starved;
    }

    pub fn layerHits(self: *const Engine, layer: u16) u64 {
        return if (layer < self.layers.len) self.layers[layer].stats.hits else 0;
    }

    pub fn layerUnionMembers(self: *const Engine, layer: u16) u64 {
        return if (layer < self.layers.len) self.layers[layer].stats.union_members else 0;
    }

    pub fn beginForward(self: *Engine) void {
        for (self.layers) |*layer| layer.stats = .{};
        self.route_linear = .{};
        self.route_full = .{};
        self.hosted_ns_forward = 0;
        self.hosted_overshoot_ns_forward = 0;
        self.forward_clock = Clock.init();
    }

    /// Every fill since boot, the serving pool's and the prefetcher's.
    pub fn fillStats(self: *const Engine) io_mod.FillStats {
        var out: io_mod.FillStats = if (self.io_pool) |p| p.stats() else .{};
        if (self.prefetcher) |pf| {
            const more = pf.pool.stats();
            out.bytes_read += more.bytes_read;
            out.bytes_bounced += more.bytes_bounced;
            out.bytes_reshuffled += more.bytes_reshuffled;
        }
        out.bytes_read += self.bulk_bytes_read;
        out.bytes_issued += self.bulk_bytes_read;
        return out;
    }

    pub fn breakdown(self: *const Engine) Breakdown {
        return self.last;
    }

    pub fn finishForward(self: *Engine, rows: usize) void {
        self.forward_count += 1;
        const wall_ns = self.forward_clock.lap() -| self.hosted_overshoot_ns_forward;
        var acc = Breakdown{
            .forward = self.forward_count,
            .rows = rows,
            .wall_ns = wall_ns,
            .hosted_ns = self.hosted_ns_forward,
            .route_linear = self.route_linear,
            .route_full = self.route_full,
            .probe = self.route_full.x_wait_ns + self.route_linear.x_wait_ns > 0,
        };
        for (self.layers) |layer| {
            acc.fill_bytes += layer.stats.fill_bytes;
            acc.route_ns += layer.stats.host_sync_ns;
            acc.fill_ns += layer.stats.fill_ns;
            acc.compute_ns += layer.stats.compute_ns;
            acc.hits += layer.stats.hits;
            acc.union_members += layer.stats.union_members;
            acc.copy_ns += layer.stats.copy_ns;
            acc.unions += layer.stats.unions;
        }
        self.last = acc;
        const read_total = self.fillStats().bytes_read;
        expert_stats.process.recordForward(.{ .wall_ns = wall_ns, .routes = acc.union_members, .hits = acc.hits, .fill_bytes = acc.fill_bytes, .fill_ns = acc.fill_ns, .ssd_read_bytes = read_total -| self.read_reported });
        self.read_reported = read_total;
        if (self.prefetcher) |pf| {
            const io = std.Io.Threaded.global_single_threaded.io();
            pf.mu.lockUncancelable(io);
            pf.credit.refill(wall_ns, acc.fill_bytes);
            pf.mu.unlock(io);
        }
        // A load whose every expert is resident streams nothing: its breakdown is all zeros, shown only at debug level.
        if (!log.isDebug() and self.allResident()) return;
        const scheduled = self.forward_count <= 2 or self.forward_count % BREAKDOWN_EVERY == 0;
        // At debug level every prefill chunk gets its line: a chunk is one forward, so the schedule would skip them.
        if (!scheduled and !acc.probe and !(rows > 64 and log.isDebug())) return;
        const fill_seconds = @as(f64, @floatFromInt(acc.fill_ns)) / 1e9;
        const fills = self.fillStats();
        log.info("[expert-stream] forward={d} rows={d} wall_ms={d:.1} route_ms={d:.1} fill_ms={d:.1} compute_ms={d:.1} other_ms={d:.1} fill_gb={d:.3} fill_gbps={d:.2} fill_bytes_per_row={d} hits={d}/{d} slab_leaks={d} copy_ms={d:.1} unions={d} staged_routes={d} bounced_gb={d:.3} reshuffled_gb={d:.3} reads={d} reads_direct={d} issued_gb={d:.3} pread_s={d:.2} fill_s={d:.2}\n", .{
            acc.forward,
            acc.rows,
            @as(f64, @floatFromInt(acc.wall_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.fill_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.compute_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.otherNs())) / 1e6,
            @as(f64, @floatFromInt(acc.fill_bytes)) / 1e9,
            if (fill_seconds > 0) @as(f64, @floatFromInt(acc.fill_bytes)) / 1e9 / fill_seconds else 0,
            acc.fill_bytes / @max(rows, 1),
            acc.hits,
            acc.union_members,
            slab_release_timeouts.load(.monotonic),
            @as(f64, @floatFromInt(acc.copy_ns)) / 1e6,
            acc.unions,
            self.staged_routes,
            @as(f64, @floatFromInt(fills.bytes_bounced)) / 1e9,
            @as(f64, @floatFromInt(fills.bytes_reshuffled)) / 1e9,
            fills.reads_issued,
            fills.reads_direct,
            @as(f64, @floatFromInt(fills.bytes_issued)) / 1e9,
            @as(f64, @floatFromInt(fills.pread_ns)) / 1e9,
            @as(f64, @floatFromInt(self.fill_ns_total)) / 1e9,
        });
        log.info("[expert-stream] route forward={d} rows={d} probe={} linear n={d} build_ms={d:.2} xwait_ms={d:.2} idswait_ms={d:.2} read_ms={d:.2} full n={d} build_ms={d:.2} xwait_ms={d:.2} idswait_ms={d:.2} read_ms={d:.2}\n", .{
            acc.forward,
            acc.rows,
            acc.probe,
            acc.route_linear.layers,
            @as(f64, @floatFromInt(acc.route_linear.build_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_linear.x_wait_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_linear.ids_wait_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_linear.read_ns)) / 1e6,
            acc.route_full.layers,
            @as(f64, @floatFromInt(acc.route_full.build_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_full.x_wait_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_full.ids_wait_ns)) / 1e6,
            @as(f64, @floatFromInt(acc.route_full.read_ns)) / 1e6,
        });
    }

    fn splitViews(self: *Engine, gate_up: mlx.mlx_array, down_raw: mlx.mlx_array, slots: c_int) !FusedViews {
        const inter: c_int = @intCast(self.geometry.intermediate);
        const hidden: c_int = @intCast(self.geometry.hidden);
        const strides = [_]c_int{ 1, 1, 1 };
        const axes = [_]c_int{ 0, 2, 1 };
        var gate_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_raw);
        try mlx.check(mlx.mlx_slice(&gate_raw, gate_up, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ slots, inter, hidden }, 3, &strides, 3, self.s));
        var up_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up_raw);
        try mlx.check(mlx.mlx_slice(&up_raw, gate_up, &[_]c_int{ 0, inter, 0 }, 3, &[_]c_int{ slots, 2 * inter, hidden }, 3, &strides, 3, self.s));
        var gate = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(gate);
        try mlx.check(mlx.mlx_transpose_axes(&gate, gate_raw, &axes, 3, self.s));
        var up = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(up);
        try mlx.check(mlx.mlx_transpose_axes(&up, up_raw, &axes, 3, self.s));
        var down = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(down);
        try mlx.check(mlx.mlx_transpose_axes(&down, down_raw, &axes, 3, self.s));
        return .{ .gate = gate, .up = up, .down = down };
    }

    pub const SpecRoute = struct {
        /// int32 [experts]: the slot per expert, 0 where the host map says -1.
        slots: mlx.mlx_array,
        /// int32 [experts]: the host map itself, -1 where an expert is not ready.
        raw: mlx.mlx_array,
        /// Per-expert swap starvation counts (`substituteMisses` state).
        starved: []const u8,
        host: []const i32,
        operands: [quant.component_count]mlx.mlx_array,
    };

    /// The layer's cache map and slab operands, so a decode forward can queue
    /// the expert compute before the host reads the router ids. Null when the
    /// store is not quantized.
    pub fn specRoute(self: *Engine, layer_index: u16) !?SpecRoute {
        const layer = self.routeLayer(layer_index) orelse return null;
        try layer.refreshSpec(self.allocator, self.s, self.cache_bias);
        var operands: [quant.component_count]mlx.mlx_array = @splat(.{ .ctx = null });
        for (layer.slabs, 0..) |operand, ci| operands[ci] = operand.array;
        return .{ .slots = layer.spec_slots, .raw = layer.spec_raw, .starved = layer.cache.swap_starved, .host = layer.spec_host, .operands = operands };
    }

    pub const GroupedSpec = struct {
        /// int32 [experts]: the global slot per expert, 0 where the host map says -1.
        slots: mlx.mlx_array,
        /// The host map the check reads: -1 where an expert is not a ready hit of its pool.
        host: []const i32,
        bank: *const Ragged,
    };

    /// A rate-grouped layer's cache map on the GPU and the bank it indexes, so a decode forward can queue the routed
    /// chain before the host reads the router ids (`specMatches` checks it). Null for a layer that is released,
    /// resident (its own GPU map) or not rate-grouped.
    pub fn specGrouped(self: *Engine, layer_index: u16) !?GroupedSpec {
        const layer = self.groupedLayer(layer_index) orelse return null;
        try layer.refreshSpec(self.allocator, self.s, self.cache_bias);
        return .{ .slots = layer.spec_slots, .host = layer.spec_host, .bank = &layer.grouped.?.cache_ragged };
    }

    /// Pre-allocates and fixes every active layer's GPU cache map at load so planned decode executions overwrite it in
    /// place (`hostWritable`) without touching the arena or pool.
    pub fn fixSpecMaps(self: *Engine) !void {
        if (!mlx.engine.isStream(self.s)) return;
        const owned = mlx.engine.widePhase();
        defer owned.end();
        for (self.layers, 0..) |*layer, li| {
            const target = self.groupedLayer(@intCast(li)) orelse self.routeLayer(@intCast(li)) orelse continue;
            target.spec_fixed = true;
            if (self.cache_bias > 0 and target.spec_pen.ctx == null and target.spec_slots.ctx != null) {
                _ = mlx.mlx_array_free(target.spec_slots);
                target.spec_slots = .{ .ctx = null };
                if (target.spec_raw.ctx != null) _ = mlx.mlx_array_free(target.spec_raw);
                target.spec_raw = .{ .ctx = null };
            } else if (target.spec_slots.ctx != null) {
                target.spec_dirty = true;
            }
            try target.refreshSpec(self.allocator, self.s, self.cache_bias);
            _ = layer;
        }
    }

    /// The layer `specRoute` maps: an active layer of a quantized store, not rate-grouped, its slabs all there.
    fn routeLayer(self: *Engine, layer_index: u16) ?*LayerState {
        if (self.store.quantized == null or self.store.layout() == .bf16_individual or layer_index >= self.layers.len) return null;
        const layer = &self.layers[layer_index];
        if (!layer.active or layer.grouped != null or layer.slabs.len != self.store.componentCount()) return null;
        return layer;
    }

    /// The layer `specGrouped` maps, once the prefetch that touches it is done: an active rate-grouped layer, neither
    /// lent nor resident, its slabs all there.
    fn groupedLayer(self: *Engine, layer_index: u16) ?*LayerState {
        if (layer_index >= self.layers.len) return null;
        self.prefetchWait(layer_index);
        const layer = &self.layers[layer_index];
        if (layer.grouped == null) return null;
        if (!layer.active or layer.borrowed or layer.resident_map.ctx != null or layer.slabs.len != quant.component_count) return null;
        return layer;
    }

    /// The layer whose cache map `--expert-cache-bias` scores; null where the bias is off, `--expert-pick-tolerance` is
    /// set (it swaps on the host and keeps nothing queued), or the layer has no map (`specGrouped`'s and `specRoute`'s).
    fn biasedLayer(self: *Engine, layer_index: u16) ?*LayerState {
        if (!(self.cache_bias > 0)) return null;
        if (pick_tolerance > 0) {
            if (!self.bias_logged) log.warn("[expert-bias] --expert-cache-bias is ignored: --expert-pick-tolerance is set\n", .{});
            self.bias_logged = true;
            return null;
        }
        const grouped = layer_index < self.layers.len and self.layers[layer_index].grouped != null;
        return if (grouped) self.groupedLayer(layer_index) else self.routeLayer(layer_index);
    }

    fn biasEngaged(self: *Engine) void {
        if (!self.bias_logged) log.info("[expert-bias] engaged: bias={d:.2} (lossy: an expert the cache lacks scores that much lower at decode widths)\n", .{self.cache_bias});
        self.bias_logged = true;
    }

    /// The pick-score penalty `--expert-cache-bias` gives a layer's decode-width router (f32 `[experts]`); null where
    /// `biasedLayer` is.
    pub fn cachePenalty(self: *Engine, layer_index: u16) !?mlx.mlx_array {
        const layer = self.biasedLayer(layer_index) orelse return null;
        try layer.refreshSpec(self.allocator, self.s, self.cache_bias);
        if (layer.spec_pen.ctx == null) return null;
        self.biasEngaged();
        return layer.spec_pen;
    }

    /// `cachePenalty`'s scores written into `out` (f32 `[experts]`) for a forward that makes its own array of them, a
    /// planned forward's host ask (D102); false where `biasedLayer` is null. No GPU map is made.
    pub fn cachePenaltyHost(self: *Engine, layer_index: u16, out: []f32) !bool {
        const layer = self.biasedLayer(layer_index) orelse return false;
        try layer.refreshSpecHost(self.allocator);
        if (out.len != layer.spec_host.len) return error.ExpertPenaltyWidth;
        biasPenalty(layer.spec_host, self.cache_bias, out);
        self.biasEngaged();
        return true;
    }

    /// The distinct experts one route may ask for: a layer's cache slots.
    pub fn slotsPerLayer(self: *const Engine) u16 {
        return self.plan.slots_per_layer;
    }

    /// Read-only view of one layer's per-pool expert capacities and rate-group membership (`layerPools`).
    /// For a rate-grouped layer, each pool `g` in `0..groupCount()` holds at most `slotsOf(g)` distinct experts
    /// from its rate group (of `keptOf(g)` kept experts). For a uniform layer, `groupCount() == 1` with
    /// `slotsOf(0) == slotsPerLayer()`.
    pub const LayerPools = struct {
        groups: quant.LayerGroups = .{},
        slots: [quant.rate_group_limit]u32 = @splat(0),

        pub fn groupCount(self: *const LayerPools) usize {
            return self.groups.count;
        }

        pub fn groupOf(self: *const LayerPools, expert: u16) u8 {
            return if (self.groups.count <= 1) 0 else self.groups.groupOf(expert);
        }

        pub fn slotsOf(self: *const LayerPools, g: usize) u32 {
            return self.slots[g];
        }

        pub fn keptOf(self: *const LayerPools, g: usize) u16 {
            return self.groups.keptOf(g);
        }

        /// The smallest pool capacity across all active groups on this layer.
        pub fn minSlots(self: *const LayerPools) u32 {
            var m: u32 = std.math.maxInt(u32);
            for (0..self.groups.count) |g| m = @min(m, self.slots[g]);
            return if (m == std.math.maxInt(u32)) 0 else m;
        }
    };

    /// Per-pool capacity and rate-group membership for `layer_index`.
    pub fn layerPools(self: *const Engine, layer_index: u16) LayerPools {
        if (layer_index < self.layers.len) {
            if (self.layers[layer_index].grouped) |gl| {
                var p: LayerPools = .{ .groups = gl.groups };
                @memcpy(p.slots[0..gl.groups.count], gl.slots[0..gl.groups.count]);
                return p;
            }
        }
        var p: LayerPools = .{};
        p.groups.count = 1;
        p.groups.experts[0] = self.geometry.experts;
        p.groups.dropped[0] = if (self.geometry.drop) |d| d.n else 0;
        p.slots[0] = self.plan.slots_per_layer;
        return p;
    }

    /// Whether a route of `picks` distinct experts on `layer_index` can overflow a rate group's pool, so that it reads
    /// the union workspace (`prepareGrouped`): a rate-grouped layer with a union workspace and a group whose pool holds
    /// fewer slots than both `picks` and its kept experts. Never true when `union_within_cache` is set or no union
    /// workspace exists.
    pub fn routeMayOverflow(self: *const Engine, layer_index: u16, picks: usize) bool {
        if (self.geometry.union_within_cache or self.grouped_union.len == 0) return false;
        if (layer_index >= self.layers.len) return false;
        const layer = &self.layers[layer_index];
        const gl = layer.grouped orelse return false;
        if (self.grouped_union.len != layer.slabs.len) return false;
        for (gl.caches[0..gl.caches_made], 0..) |c, g| {
            if (c.slot_to_expert.len < @min(picks, @as(usize, gl.groups.keptOf(g)))) return true;
        }
        return false;
    }

    /// A dry recording's `prepareHost` (the static bill, `plan_api`): what a route whose experts all hit the layer's
    /// cache gives, its slot ids in the right rate groups and the cache's operands, or with `workspace` what a route
    /// whose group overflows its pool gives, the union workspace's; no fill, no lease and the cache untouched. A dry
    /// recording runs no kernel, so no slot's bytes are read. A layer lent to a prefill, a store of quantized slabs, or
    /// a workspace the engine does not hold, has no dry route: refused by name.
    pub fn prepareDry(self: *Engine, layer_index: u16, occurrences: []const u16, workspace: bool) !Prepared {
        if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
        const layer = &self.layers[layer_index];
        if (!layer.active) return error.ExpertLayerAbsent;
        if (layer.borrowed) return error.ExpertDryBorrowed;
        const remapped = try self.allocator.alloc(u16, occurrences.len);
        errdefer self.allocator.free(remapped);
        if (layer.grouped) |gl| {
            if (workspace and (self.grouped_union.len == 0 or self.grouped_union.len != layer.slabs.len)) return error.ExpertDryNoWorkspace;
            for (occurrences, remapped) |expert, *d| d.* = @intCast(gl.slot_base[gl.groups.groupOf(expert)]);
            return .{ .allocator = self.allocator, .remapped = remapped, .quantized = true, .workspace = workspace, .ragged = if (workspace) &gl.union_ragged else &gl.cache_ragged };
        }
        if (self.store.quantized != null) {
            if (self.store.layout() == .bf16_individual) return error.ExpertDryUnsupported;
            const n = self.store.componentCount();
            if (workspace and self.union_slabs.len != n) return error.ExpertDryNoWorkspace;
            const read_set = if (workspace) self.union_slabs else layer.slabs;
            if (read_set.len < n or layer.slabs.len < n) return error.ExpertDryUnsupported;
            @memset(remapped, 0);
            var quant_raw: [quant.component_count]mlx.mlx_array = @splat(.{ .ctx = null });
            errdefer if (workspace) for (quant_raw) |arr| if (arr.ctx != null) {
                _ = mlx.mlx_array_free(arr);
            };
            for (0..n) |ci| {
                if (!read_set[ci].present) continue;
                var op = read_set[ci];
                if (workspace) op.stride = layer.slabs[ci].stride;
                quant_raw[ci] = if (workspace) try op.viewAs(layer.slabs[ci].array, self.s) else op.array;
            }
            return .{
                .allocator = self.allocator,
                .remapped = remapped,
                .quant_raw = quant_raw,
                .quantized = true,
                .owns_quant_views = workspace,
                .workspace = workspace,
            };
        }
        if (workspace) return error.ExpertDryNoWorkspace;
        if (layer.slabs.len < 2) return error.ExpertDryUnsupported;
        @memset(remapped, 0);
        const gate_up = try layer.slabs[0].borrow();
        errdefer _ = mlx.mlx_array_free(gate_up);
        const down = try layer.slabs[1].borrow();
        errdefer _ = mlx.mlx_array_free(down);
        const views = try self.splitViews(gate_up, down, @intCast(layer.slabs[0].count));
        return .{ .allocator = self.allocator, .gate = views.gate, .up = views.up, .down = views.down, .remapped = remapped, .raw_gate_up = gate_up, .raw_down = down };
    }

    /// A dry recording's split bank for a staged wide route: cache + upper-bound spill pools per rate group.
    pub fn prepareDrySplit(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
        const layer = &self.layers[layer_index];
        if (!layer.active) return error.ExpertLayerAbsent;
        if (layer.borrowed) return error.ExpertDryBorrowed;
        const gl = layer.grouped orelse return self.prepareDry(layer_index, occurrences, true);
        if (self.grouped_union.len != layer.slabs.len) return error.ExpertDryNoWorkspace;
        var overflow: [quant.rate_group_limit]u32 = @splat(0);
        var cache_base: [quant.rate_group_limit]u32 = @splat(0);
        var at: u32 = 0;
        var spills = false;
        for (0..gl.groups.count) |g| {
            const ov = gl.groups.keptOf(g) -| gl.slots[g];
            overflow[g] = ov;
            spills = spills or ov > 0;
            cache_base[g] = at;
            at += gl.slots[g] + ov;
        }
        if (!spills) return self.prepareDry(layer_index, occurrences, false);
        const remapped = try self.allocator.alloc(u16, occurrences.len);
        errdefer self.allocator.free(remapped);
        for (occurrences, remapped) |expert, *d| d.* = @intCast(cache_base[gl.groups.groupOf(expert)]);
        const bank = try self.splitBank(gl, overflow[0..gl.groups.count], self.s);
        return .{ .allocator = self.allocator, .remapped = remapped, .quantized = true, .workspace = true, .ragged = bank, .split = bank };
    }

    pub fn prepareHost(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
        if (!self.layers[layer_index].active) return error.ExpertLayerAbsent;
        self.prefetchWait(layer_index);
        self.drainPendingReaders();
        return self.prepareSlab(layer_index, occurrences, false);
    }

    /// `prepareHost` for a route only the per-group prefill GEMMs read (`rate_groups.moePrefill`): a rate-grouped layer
    /// whose group overflows its pool then reads its cached experts in place instead of copying them into the union.
    pub fn prepareHostWide(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        self.defer_split_bank = true;
        var prepared = blk: {
            defer self.defer_split_bank = false;
            break :blk try self.prepareWide(layer_index, occurrences);
        };
        errdefer prepared.deinit();
        var unused: u8 = 0;
        try self.fillStaged(&prepared, &unused, noReady);
        if (prepared.staged != null and prepared.ragged == null) _ = try self.stageBankOn(&prepared, self.s);
        return prepared;
    }

    fn ensurePrefillTask(self: *Engine) !*PrefillTask {
        if (self.prefill_task) |task| return task;
        const pool = self.io_pool orelse return error.MissingFillPool;
        const task = try self.allocator.create(PrefillTask);
        errdefer self.allocator.destroy(task);
        task.* = .{ .pool = pool, .fds = self.fds };
        task.thread = try std.Thread.spawn(.{ .stack_size = 128 * 1024 }, PrefillTask.main, .{task});
        self.prefill_task = task;
        return task;
    }

    fn stopPrefillTask(self: *Engine) void {
        self.cancelPrefillSplit();
        const task = self.prefill_task orelse return;
        const io = std.Io.Threaded.global_single_threaded.io();
        task.mu.lockUncancelable(io);
        task.quit = true;
        task.cv.broadcast(io);
        task.mu.unlock(io);
        task.thread.join();
        self.allocator.destroy(task);
        self.prefill_task = null;
    }

    /// Resolves all `kept` experts of `layer_index` against its cache/union split bank and launches a non-blocking
    /// background `FillPool` read for all missing experts while the layer's attention/trunk execute on GPU.
    pub fn startPrefillSplit(self: *Engine, layer_index: u16) !void {
        self.cancelPrefillSplit();
        if (self.geometry.drop != null) return error.ExpertDropped;
        self.defer_split_bank = true;
        defer self.defer_split_bank = false;
        const kept = self.geometry.kept();
        const all = try self.allocator.alloc(u16, kept);
        defer self.allocator.free(all);
        for (all, 0..) |*d, i| d.* = @intCast(i);
        var prepared = self.prepareWide(layer_index, all) catch |e| switch (e) {
            error.SlabLeased => blk: {
                _ = mlx.mlx_synchronize(self.s);
                self.drainPendingReaders();
                break :blk try self.prepareWide(layer_index, all);
            },
            else => return e,
        };
        errdefer prepared.deinit();
        const st = prepared.staged orelse {
            self.prefill_prep = prepared;
            return;
        };
        var total_spans: usize = 0;
        for (st.spans[0..st.stages()]) |list| total_spans += list.items.len;
        if (total_spans == 0) {
            self.prefill_prep = prepared;
            return;
        }
        const spans = try self.allocator.alloc(io_mod.FillSpan, total_spans);
        errdefer self.allocator.free(spans);
        var at: usize = 0;
        for (st.spans[0..st.stages()]) |list| {
            @memcpy(spans[at..][0..list.items.len], list.items);
            at += list.items.len;
        }
        const task = try self.ensurePrefillTask();
        var plan = try io_mod.FillPlan.init(self.allocator, spans, COALESCE_MAX, task.pool.opts.workers, false);
        errdefer plan.deinit();
        self.prefill_spans = spans;
        self.prefill_prep = prepared;
        const io = std.Io.Threaded.global_single_threaded.io();
        task.mu.lockUncancelable(io);
        task.plan = plan;
        task.err = null;
        task.elapsed_ns = 0;
        task.done.store(false, .release);
        task.has_job = true;
        task.cv.broadcast(io);
        task.mu.unlock(io);
    }

    const TaskWaitResult = struct {
        elapsed_ns: u64,
        wait_wall_ns: u64,
        overshoot_ns: u64,
        err: ?anyerror,
    };

    fn yieldWhileTaskRuns(self: *Engine, task: *PrefillTask, hook: FillWaitHook, layer_index: ?u16) u64 {
        if (mlx.errorPending()) return 0;
        const saved_exec = core.suspendExecution() catch return 0;
        const saved_gemm = sushi_exl3.linear.GemmScope.suspendScope();
        const saved_decode = sushi_exl3.kernels.activeDecode();
        const saved_hook = active_fill_wait_hook;
        active_fill_wait_hook = null;
        defer {
            active_fill_wait_hook = saved_hook;
            if (core.hasOpenPass()) core.submit() catch core.close();
            sushi_exl3.kernels.setDecodeParams(saved_decode);
            sushi_exl3.linear.GemmScope.resumeScope(saved_gemm);
            core.resumeExecution(saved_exec);
        }

        var hosted_ns: u64 = 0;
        var hosted_ticks: u64 = 0;
        while (!task.done.load(.acquire) and hook.has_ready(hook.ctx, hook.host_model)) {
            const tick_ns = hook.yield_tick(hook.ctx, hook.host_model) orelse break;
            hosted_ns +|= tick_ns;
            hosted_ticks += 1;
            _ = self.hosted_ticks_total.fetchAdd(1, .release);
        }
        self.hosted_ns_forward +|= hosted_ns;
        self.hosted_ns_total +|= hosted_ns;
        if (layer_index) |li| if (li < self.layers.len) {
            self.layers[li].stats.hosted_ns +|= hosted_ns;
        };
        return hosted_ticks;
    }

    fn waitPrefillTaskWithYield(self: *Engine, task: *PrefillTask, layer_index: ?u16) TaskWaitResult {
        var wait_clock = Clock.init();
        var yielded_hook: ?FillWaitHook = null;
        if (!task.done.load(.acquire)) {
            if (active_fill_wait_hook) |hook| {
                if (core.canSuspendExecution() and hook.has_ready(hook.ctx, hook.host_model)) {
                    if (self.yieldWhileTaskRuns(task, hook, layer_index) > 0) yielded_hook = hook;
                }
            }
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        task.mu.lockUncancelable(io);
        var waited_after_yield = false;
        while (!task.done.load(.acquire)) {
            waited_after_yield = true;
            task.cv.wait(io, &task.mu) catch {};
        }
        var plan = task.plan;
        task.plan = null;
        const fill_err = task.err;
        task.err = null;
        const elapsed = task.elapsed_ns;
        task.mu.unlock(io);
        const wait_wall_ns = wait_clock.lap();
        if (plan) |*p| p.deinit();
        // Only the wall-clock extension past the background SSD read counts as overshoot; completely overlapped
        // hosted ticks that finished before the SSD read (`waited_after_yield`) add 0 ns of wall-clock extension.
        const overshoot_ns: u64 = if (yielded_hook != null and !waited_after_yield) wait_wall_ns -| elapsed else 0;
        self.hosted_overshoot_ns_forward +|= overshoot_ns;
        if (overshoot_ns > 0) {
            if (yielded_hook) |hook| if (hook.note_overshoot) |cb| cb(hook.ctx, overshoot_ns);
        }
        return .{ .elapsed_ns = elapsed, .wait_wall_ns = wait_wall_ns, .overshoot_ns = overshoot_ns, .err = fill_err };
    }

    /// Joins an active `startPrefillSplit`, publishes filled slabs, and remaps `occurrences` via the split map.
    pub fn finishPrefillSplit(self: *Engine, occurrences: []const u16) !Prepared {
        if (self.prefill_task) |task| {
            const layer_idx: ?u16 = if (self.prefill_prep) |*prep| if (prep.staged) |st| st.layer else null else null;
            const res = self.waitPrefillTaskWithYield(task, layer_idx);
            if (self.prefill_spans) |spans| {
                var bytes: u64 = 0;
                for (spans) |sv| bytes += sv.len;
                self.fill_ns_total += res.elapsed_ns;
                if (layer_idx) |li| {
                    self.layers[li].stats.fill_ns += res.elapsed_ns;
                    self.layers[li].stats.fill_wait_ns += res.wait_wall_ns;
                }
                self.fill_bytes_total += bytes;
                self.allocator.free(spans);
                self.prefill_spans = null;
            }
            if (res.err) |e| {
                self.cancelPrefillSplit();
                return e;
            }
        }
        var prepared = self.prefill_prep orelse return error.MissingExpertSlab;
        self.prefill_prep = null;
        errdefer prepared.deinit();
        if (prepared.staged) |st| {
            try self.keepRead(st.layer, st.scale_reads.items);
            st.scale_reads.clearRetainingCapacity();
            try self.stageEnd(&prepared);
            if (prepared.ragged == null) _ = try self.stageBankOn(&prepared, self.s);
        }
        const mapped = try self.allocator.alloc(u16, occurrences.len);
        errdefer self.allocator.free(mapped);
        for (occurrences, mapped) |e, *d| d.* = prepared.remapped[e];
        self.allocator.free(prepared.remapped);
        prepared.remapped = mapped;
        return prepared;
    }

    pub fn cancelPrefillSplit(self: *Engine) void {
        if (self.prefill_task) |task| {
            const io = std.Io.Threaded.global_single_threaded.io();
            task.mu.lockUncancelable(io);
            while (!task.done.load(.acquire)) task.cv.wait(io, &task.mu) catch {};
            var plan = task.plan;
            task.plan = null;
            task.err = null;
            task.mu.unlock(io);
            if (plan) |*p| p.deinit();
        }
        if (self.prefill_spans) |spans| {
            self.allocator.free(spans);
            self.prefill_spans = null;
        }
        if (self.prefill_prep) |*prep| {
            prep.deinit();
            self.prefill_prep = null;
        }
    }

    fn snapshotCache(self: *Engine, cache: *const GroupCache) !CacheSnapshot {
        self.cache_snapshots += 1;
        return CacheSnapshot.take(self.allocator, cache);
    }

    fn runFill(self: *Engine, layer_index: u16, spans: []const io_mod.FillSpan) !void {
        if (spans.len == 0) return;
        const pool = self.io_pool orelse return error.MissingFillPool;
        var plan = try io_mod.FillPlan.init(self.allocator, spans, COALESCE_MAX, pool.opts.workers, false);
        var plan_owned = true;
        defer if (plan_owned) plan.deinit();
        var bytes: u64 = 0;
        for (spans) |span_value| bytes += span_value.len;
        const can_yield = blk: {
            const hook = active_fill_wait_hook orelse break :blk false;
            if (self.prefill_prep != null) break :blk false;
            if (mlx.errorPending() or !core.canSuspendExecution()) break :blk false;
            break :blk hook.has_ready(hook.ctx, hook.host_model);
        };
        if (can_yield) {
            if (self.ensurePrefillTask()) |task| {
                const io = std.Io.Threaded.global_single_threaded.io();
                task.mu.lockUncancelable(io);
                const idle = task.done.load(.acquire) and task.plan == null;
                if (idle) {
                    task.plan = plan;
                    plan_owned = false;
                    task.err = null;
                    task.elapsed_ns = 0;
                    task.done.store(false, .release);
                    task.has_job = true;
                    task.cv.broadcast(io);
                }
                task.mu.unlock(io);
                if (!plan_owned) {
                    const res = self.waitPrefillTaskWithYield(task, layer_index);
                    self.fill_ns_total += res.elapsed_ns;
                    self.layers[layer_index].stats.fill_ns += res.elapsed_ns;
                    self.layers[layer_index].stats.fill_wait_ns += res.wait_wall_ns;
                    if (res.err) |e| return e;
                    self.fill_bytes_total += bytes;
                    return;
                }
            } else |_| {}
        }
        var clock = Clock.init();
        try pool.submit(self.fds, &plan);
        const outcome = pool.join();
        const elapsed = clock.lap();
        self.fill_ns_total += elapsed;
        self.layers[layer_index].stats.fill_ns += elapsed;
        self.layers[layer_index].stats.fill_wait_ns += elapsed;
        try outcome;
        self.fill_bytes_total += bytes;
    }

    /// Starts the prefetch thread, reading within `credit`; a no-op where one runs already.
    pub fn startPrefetch(self: *Engine, credit: PrefetchCredit) !void {
        if (self.prefetcher != null) return;
        const pf = try self.allocator.create(Prefetcher);
        errdefer self.allocator.destroy(pf);
        const serving = (self.io_pool orelse return error.MissingFillPool).opts;
        const pool = try io_mod.FillPool.create(self.allocator, .{ .workers = @min(serving.workers, FILL_WORKERS), .bounce_cap = serving.bounce_cap, .coalesce_max = COALESCE_MAX });
        errdefer pool.destroy();
        pf.* = .{ .pool = pool, .thread = undefined, .credit = credit, .min_bytes = self.smallestExpertBytes() };
        pf.thread = try std.Thread.spawn(.{ .stack_size = 256 * 1024 }, prefetchMain, .{ self, pf });
        self.prefetcher = pf;
    }

    fn stopPrefetch(self: *Engine) void {
        const pf = self.prefetcher orelse return;
        const io = std.Io.Threaded.global_single_threaded.io();
        pf.mu.lockUncancelable(io);
        pf.quit = true;
        pf.cv.broadcast(io);
        pf.mu.unlock(io);
        pf.thread.join();
        pf.pool.destroy();
        self.allocator.destroy(pf);
        self.prefetcher = null;
    }

    /// Whether `layer` can be prefetched: a rate-grouped pool that is neither released nor resident.
    /// Not while the credit and the next job's slice cannot cover one whole expert; when credit covers one whole
    /// expert but this layer's slice plus its share falls short, its unspent share carries into `slice`. Takes the
    /// prefetch mutex, so a caller holding it must not call this.
    pub fn canPrefetch(self: *const Engine, layer: u16) bool {
        const pf = self.prefetcher orelse return false;
        if (!self.prefetchable(layer)) return false;
        const io = std.Io.Threaded.global_single_threaded.io();
        pf.mu.lockUncancelable(io);
        defer pf.mu.unlock(io);
        return pf.credit.nextAffords(pf.min_bytes);
    }

    fn smallestExpertBytes(self: *const Engine) u64 {
        var least: u64 = std.math.maxInt(u64);
        for (self.layers, 0..) |*layer, li| {
            const gl = layer.grouped orelse continue;
            if (!layer.active) continue;
            for (0..gl.expertCount()) |e| {
                if (self.isDropped(@intCast(li), @intCast(e))) continue;
                least = @min(least, self.expertReadBytes(@intCast(li), @intCast(e)));
            }
        }
        return if (least == std.math.maxInt(u64)) 0 else least;
    }

    fn prefetchable(self: *const Engine, layer: u16) bool {
        if (layer >= self.layers.len) return false;
        const state = &self.layers[layer];
        return state.grouped != null and state.active and !state.borrowed and state.resident_map.ctx == null and state.slabs.len == quant.component_count;
    }

    /// The layers a prediction made `lead` layers ahead can fill.
    pub fn prefetchTargets(self: *const Engine, lead: usize) usize {
        var count: usize = 0;
        for (lead..self.layers.len) |layer| count += @intFromBool(self.prefetchable(@intCast(layer)));
        return count;
    }

    /// Enables or disables host-side cached-only warm clamping. Turning it on quiesces any in-flight background
    /// prefetch so no speculative SSD fill races with clamped warm forwards.
    pub fn setWarmCacheOnly(self: *Engine, on: bool) void {
        if (on and !self.warm_cache_only) self.prefetchQuiesce();
        self.warm_cache_only = on;
    }

    /// Queues the experts `layer` is expected to pick: for each of `rows` rows, the first `m` of its `n` ranked candidates
    /// (`cand`, `n` per row, with the predicted pick `score` of each) that the pool does not hold. Best effort and never
    /// blocking; a full queue drops the job.
    pub fn prefetch(self: *Engine, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        if (self.warm_cache_only) return;
        const pf = self.prefetcher orelse return;
        if (!self.prefetchable(layer) or rows == 0 or rows > Prefetcher.rows_max or n == 0 or n > Prefetcher.cand_max or cand.len != rows * n or score.len != cand.len) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        pf.mu.lockUncancelable(io);
        defer pf.mu.unlock(io);
        if (!pf.credit.affords(pf.min_bytes) or pf.len == Prefetcher.jobs_max) return;
        // With no job on the layer the host owns its cache map, so a prediction that holds nothing new queues and wakes nothing.
        if (!prefetchTouches(pf, layer)) {
            var want: [prefetch_plan.candidates_max]u16 = undefined;
            if (self.rankedWanted(layer, cand, score, rows, n, m, &want) == 0) {
                pf.credit.beginJob();
                return;
            }
        }
        pf.credit.beginJob();
        pf.credit.reserve(pf.min_bytes);
        const job = &pf.jobs[(pf.head + pf.len) % Prefetcher.jobs_max];
        job.layer = layer;
        job.rows = @intCast(rows);
        job.n = @intCast(n);
        job.m = @intCast(@min(m, n));
        job.reserved = pf.min_bytes;
        @memcpy(job.cand[0..cand.len], cand);
        @memcpy(job.score[0..score.len], score);
        pf.len += 1;
        _ = pf.live.fetchAdd(1, .release);
        _ = pf.jobs_queued.fetchAdd(1, .monotonic);
        pf.cv.broadcast(io);
    }

    /// Blocks until no prefetch job reads or writes `layer`'s cache.
    pub fn prefetchPending(self: *const Engine, layer: u16) bool {
        const pf = self.prefetcher orelse return false;
        if (pf.live.load(.acquire) == 0) return false;
        const io = std.Io.Threaded.global_single_threaded.io();
        pf.mu.lockUncancelable(io);
        const busy = prefetchTouches(pf, layer);
        pf.mu.unlock(io);
        return busy;
    }

    pub fn prefetchWait(self: *Engine, layer: u16) void {
        const pf = self.prefetcher orelse return;
        if (pf.live.load(.acquire) == 0) return;
        var clock = Clock.init();
        const io = std.Io.Threaded.global_single_threaded.io();
        pf.mu.lockUncancelable(io);
        while (prefetchTouches(pf, layer)) pf.cv.wait(io, &pf.mu) catch {};
        pf.mu.unlock(io);
        _ = pf.host_wait_ns.fetchAdd(clock.lap(), .monotonic);
    }

    fn prefetchTouches(pf: *const Prefetcher, layer: u16) bool {
        if (pf.busy == layer) return true;
        for (0..pf.len) |i| {
            if (pf.jobs[(pf.head + i) % Prefetcher.jobs_max].layer == layer) return true;
        }
        return false;
    }

    /// Blocks until every prefetch job is done.
    pub fn prefetchQuiesce(self: *Engine) void {
        const pf = self.prefetcher orelse return;
        if (pf.live.load(.acquire) == 0) return;
        const io = std.Io.Threaded.global_single_threaded.io();
        pf.mu.lockUncancelable(io);
        while (pf.len != 0 or pf.busy >= 0) pf.cv.wait(io, &pf.mu) catch {};
        pf.mu.unlock(io);
    }

    fn prefetchMain(self: *Engine, pf: *Prefetcher) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        while (true) {
            pf.mu.lockUncancelable(io);
            while (pf.len == 0 and !pf.quit) pf.cv.wait(io, &pf.mu) catch {};
            if (pf.len == 0) {
                pf.mu.unlock(io);
                return;
            }
            const job = pf.jobs[pf.head];
            pf.head = (pf.head + 1) % Prefetcher.jobs_max;
            pf.len -= 1;
            pf.busy = job.layer;
            pf.mu.unlock(io);
            var clock = Clock.init();
            self.prefetchFill(pf, &job) catch {};
            _ = pf.job_ns.fetchAdd(clock.lap(), .monotonic);
            pf.mu.lockUncancelable(io);
            pf.busy = -1;
            _ = pf.live.fetchSub(1, .release);
            pf.cv.broadcast(io);
            pf.mu.unlock(io);
        }
    }

    /// Pick-score penalty (`--expert-cache-bias`) for prefetch ranking; false when bias is off or a job owns the layer.
    pub fn prefetchPenalty(self: *Engine, layer_index: u16, out: []f32) bool {
        if (!(self.cache_bias > 0) or layer_index >= self.layers.len) return false;
        if (self.prefetcher) |pf| {
            const io = std.Io.Threaded.global_single_threaded.io();
            pf.mu.lockUncancelable(io);
            const busy = prefetchTouches(pf, layer_index);
            pf.mu.unlock(io);
            if (busy) return false;
        }
        return self.cachePenaltyHost(layer_index, out) catch false;
    }

    /// The experts the rows want of `layer`, best first, into `want` (`prefetch_plan.rankWanted`); the pool's ready
    /// experts and the dropped ones are not wanted.
    fn rankedWanted(self: *const Engine, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize, want: []u16) usize {
        const gl = self.layers[layer].grouped.?;
        var held: [prefetch_plan.candidates_max]bool = undefined;
        for (cand, held[0..cand.len]) |expert, *h| {
            h.* = expert >= gl.expertCount() or self.isDropped(layer, expert) or blk: {
                const g = gl.groups.groupOf(expert);
                const raw = gl.caches[g].expert_to_slot[expert - gl.groups.base[g]];
                break :blk raw >= 0 and gl.caches[g].ready[@intCast(raw)];
            };
        }
        return prefetch_plan.rankWanted(cand, score, held[0..cand.len], rows, n, m, want);
    }

    pub fn expertReadBytes(self: *const Engine, layer: u16, expert: u16) u64 {
        var bytes: u64 = 0;
        for (0..quant.component_count) |ci| bytes += self.store.spanAt(layer, expert, ci).len;
        return bytes;
    }

    /// Reads the job's uncached experts into their pools. Where anything fails before the read the pool is left as it
    /// was; a read that fails has written into the slots it took, which are then left empty.
    fn prefetchFill(self: *Engine, pf: *Prefetcher, job: *const Prefetcher.Job) !void {
        var reserved = job.reserved;
        defer if (reserved != 0) {
            const io = std.Io.Threaded.global_single_threaded.io();
            pf.mu.lockUncancelable(io);
            pf.credit.unreserve(reserved);
            pf.mu.unlock(io);
        };
        const layer = &self.layers[job.layer];
        const gl = layer.grouped orelse return;
        const n = quant.component_count;
        const count: usize = gl.groups.count;
        var want: [prefetch_plan.candidates_max]u16 = undefined;
        const total = @as(usize, job.rows) * job.n;
        const ranked = self.rankedWanted(job.layer, job.cand[0..total], job.score[0..total], job.rows, job.n, job.m, &want);
        if (ranked == 0) return;
        var wanted: usize = 0;
        {
            const io = std.Io.Threaded.global_single_threaded.io();
            pf.mu.lockUncancelable(io);
            defer pf.mu.unlock(io);
            pf.credit.unreserve(reserved);
            reserved = 0;
            while (wanted < ranked and pf.credit.take(self.expertReadBytes(job.layer, want[wanted]))) wanted += 1;
        }
        _ = pf.experts_skipped.fetchAdd(ranked - wanted, .monotonic);
        if (wanted == 0) return;

        if (layer.slabs.len != n) return error.MissingExpertSlab;
        var txn = FillTxn.init(self.allocator, null);
        defer txn.deinit();
        for (0..count) |g| try txn.captureSnapshot(&gl.caches[g], &self.cache_snapshots);

        var resolutions: [quant.rate_group_limit]GroupResolution = undefined;
        var resolved: usize = 0;
        defer for (resolutions[0..resolved]) |*resolution| resolution.deinit(self.allocator);
        var local: std.ArrayList(u16) = .empty;
        defer local.deinit(self.allocator);
        while (resolved < count) {
            local.clearRetainingCapacity();
            for (want[0..wanted]) |expert| {
                if (gl.groups.groupOf(expert) == resolved) try local.append(self.allocator, expert - gl.groups.base[resolved]);
            }
            resolutions[resolved] = try gl.caches[resolved].resolve(self.allocator, local.items);
            resolved += 1;
            if (resolutions[resolved - 1].workspace) return error.PrefetchTooWide;
        }

        const slab_set = try txn.beginSlabs(layer.slabs, .all);

        var spans: std.ArrayList(io_mod.FillSpan) = .empty;
        defer spans.deinit(self.allocator);
        for (resolutions[0..count], 0..) |resolution, g| {
            for (resolution.bindings) |binding| {
                if (binding.hit) continue;
                for (0..n) |ci| {
                    const source = self.store.spanAt(job.layer, gl.groups.base[g] + binding.expert, ci);
                    const dst = gl.cacheRegion(&layer.slabs[ci], g, ci, binding.slot orelse return error.ExpertBindingMissing);
                    try spans.append(self.allocator, gl.fillSpan(source, dst, g, ci));
                }
            }
        }
        {
            var plan = try io_mod.FillPlan.init(self.allocator, spans.items, COALESCE_MAX, pf.pool.opts.workers, false);
            defer plan.deinit();
            txn.markIoStarted();
            try pf.pool.run(self.fds, &plan);
        }
        try txn.retireSet(slab_set);
        for (resolutions[0..count], 0..) |resolution, g| {
            for (resolution.bindings) |binding| {
                if (!binding.hit) gl.caches[g].markReady(binding.slot.?);
            }
        }
        _ = txn.commit();
        _ = pf.jobs_run.fetchAdd(1, .monotonic);
        _ = pf.experts_read.fetchAdd(wanted, .monotonic);
    }

    pub fn cancelFills(self: *Engine) void {
        if (self.io_pool) |pool| pool.requestCancel();
    }

    /// The read rate the serving pool reaches on this machine: random uncached experts read a layer after another, `k`
    /// to a layer at each of `probe_widths`, for `probe_ns` each. The caches and counters are put back as they were.
    pub fn probeReadRate(self: *Engine) !ProbeReading {
        try self.awaitAsyncWarmCache();
        var out: ProbeReading = .{ .bps = @splat(0), .max_bps = 0 };
        if (self.plan.resident) return out;
        const Held = struct { layer: u16, caches: [quant.rate_group_limit]CacheSnapshot, count: usize, stats: LayerStats };
        var held: std.ArrayList(Held) = .empty;
        var h0_empty = true;
        defer {
            for (held.items, 0..) |*h, hi| {
                const gl = self.layers[h.layer].grouped.?;
                for (h.caches[0..h.count], gl.caches[0..h.count]) |*snapshot, *cache| {
                    // Never restore stale cache metadata onto `h0` if it already held warmed/cached experts
                    // whose slab bytes `prepareHost` may have evicted and overwritten.
                    if (h0_empty or hi != 0) snapshot.restore(cache);
                    snapshot.deinit(self.allocator);
                }
                self.layers[h.layer].stats = h.stats;
            }
            held.deinit(self.allocator);
        }
        for (self.layers, 0..) |*layer, li| {
            const gl = layer.grouped orelse continue;
            if (!layer.active or layer.borrowed) continue;
            var entry: Held = .{ .layer = @intCast(li), .caches = undefined, .count = 0, .stats = layer.stats };
            errdefer for (entry.caches[0..entry.count]) |*snapshot| snapshot.deinit(self.allocator);
            while (entry.count < gl.groups.count) : (entry.count += 1) entry.caches[entry.count] = try self.snapshotCache(&gl.caches[entry.count]);
            try held.append(self.allocator, entry);
        }
        if (held.items.len != 0) {
            const h0 = &held.items[0];
            outer: for (h0.caches[0..h0.count]) |*snap| {
                for (snap.ready) |r| if (r) {
                    h0_empty = false;
                    break :outer;
                };
            }
            if (!h0_empty) self.warm_done_async = false;
        }
        const totals = .{ self.fill_experts_total, self.fill_bytes_total, self.fill_ns_total, self.cache_snapshots, self.copy_ns_total, self.copy_bytes_total };
        defer {
            self.fill_experts_total, self.fill_bytes_total, self.fill_ns_total, self.cache_snapshots, self.copy_ns_total, self.copy_bytes_total = totals;
        }
        var prng = std.Random.DefaultPrng.init(0x5eed);
        const rnd = prng.random();
        const pickUncached = struct {
            fn pick(eng: *const Engine, layer: u16, gl: *const GroupedLayer, r: std.Random, buf: []u16) usize {
                const limit = @min(buf.len, gl.cache_slots);
                var per_group: [quant.rate_group_limit]u32 = @splat(0);
                var got: usize = 0;
                var tries: usize = 0;
                while (got < limit and tries < 1000) : (tries += 1) {
                    const e: u16 = @intCast(r.uintLessThan(usize, gl.expertCount()));
                    if (eng.isDropped(layer, e) or std.mem.indexOfScalar(u16, buf[0..got], e) != null) continue;
                    const g = gl.groups.groupOf(e);
                    if (per_group[g] >= gl.slots[g]) continue;
                    if (gl.caches[g].expert_to_slot[e - gl.groups.base[g]] >= 0) continue;
                    buf[got] = e;
                    per_group[g] += 1;
                    got += 1;
                }
                return got;
            }
        }.pick;
        var picks: [probe_widths[probe_widths.len - 1]]u16 = undefined;
        // Pre-fault one layer's probe slots so timing reflects SSD throughput, not first-touch zero-fill page faults.
        if (held.items.len != 0) {
            const h0 = held.items[0];
            const gl0 = self.layers[h0.layer].grouped.?;
            const wgot = pickUncached(self, h0.layer, gl0, rnd, &picks);
            if (wgot != 0) {
                var prepared = try self.prepareHost(h0.layer, picks[0..wgot]);
                prepared.deinit();
                if (h0_empty) for (h0.caches[0..h0.count], gl0.caches[0..h0.count]) |*snapshot, *cache| snapshot.restore(cache);
            }
        }
        for (probe_widths, &out.bps) |k, *bps| {
            const bytes0 = self.fill_bytes_total;
            const ns0 = self.fill_ns_total;
            var clock = Clock.init();
            var elapsed: u64 = 0;
            var visits: usize = 0;
            while (held.items.len != 0 and elapsed < probe_ns and visits < 4 * held.items.len) : (visits += 1) {
                const h = held.items[0];
                const gl = self.layers[h.layer].grouped.?;
                const got = pickUncached(self, h.layer, gl, rnd, picks[0..k]);
                if (got != 0) {
                    var prepared = try self.prepareHost(h.layer, picks[0..got]);
                    prepared.deinit();
                    if (h0_empty) for (h.caches[0..h.count], gl.caches[0..h.count]) |*snapshot, *cache| snapshot.restore(cache);
                }
                elapsed += clock.lap();
            }
            bps.* = prefetch_plan.readRate(self.fill_bytes_total - bytes0, self.fill_ns_total - ns0);
        }
        out.max_bps = prefetch_plan.probeMax(&out.bps);
        return out;
    }

    /// True when every active layer is rate-grouped, not borrowed, needs no CPU tile reshuffle, and uses contiguous
    /// un-sliced spans (no intra-expert `strided` TP slices), so `bulkFillGrouped` can read straight into `PageSlab`s.
    fn canBulkFillGrouped(self: *const Engine) bool {
        if (self.geometry.tp_moe_slice != null) return false;
        var any = false;
        for (self.layers) |*layer| {
            if (!layer.active) continue;
            any = true;
            const gl = layer.grouped orelse return false;
            if (layer.borrowed or layer.slabs.len != quant.component_count) return false;
            if (gl.tile_major and !gl.source_tile_major) return false;
        }
        return any;
    }

    fn groupedWarmPicks(self: *const Engine, out: *std.ArrayList(u16), gl: *const GroupedLayer, routed: usize, layer_index: u16, warm_count: usize) !void {
        out.clearRetainingCapacity();
        if (self.warm_usage) |u| {
            try rankedWarm(self.allocator, out, gl, u.counts[routed], self.geometry.drop, layer_index);
            if (out.items.len != 0) return;
        }
        try unrankedGroupedWarm(self.allocator, out, gl, warm_count, self.geometry.drop, layer_index);
    }

    const BulkMode = enum { resident, warm_cache };

    /// Cross-layer direct-IO bulk loader for `loadResident()` and `warmCache()` on rate-grouped engines.
    /// Resolves every active layer's picks, coalesces contiguous `(fd, offset, dst)` runs up to 16 MiB, sorts by
    /// `(fd, offset)`, and reads directly into `PageSlab`s via `expert_io.preadBatch` with zero bounce copies and one
    /// thread-pool barrier. Returns `false` (leaving all caches untouched) when a fallback to per-layer `prepareHost`
    /// is required (e.g. non-grouped engine, tile reshuffle, or a warm-cache pick overflowing a rate group).
    fn bulkFillGrouped(self: *Engine, mode: BulkMode) !bool {
        if (!self.canBulkFillGrouped()) return false;
        const n = quant.component_count;
        const warm_count = if (mode == .warm_cache) self.warmSlotsPerLayer() else 0;
        if (mode == .warm_cache and warm_count == 0) return true;

        var active_count: usize = 0;
        for (self.layers) |*layer| {
            if (layer.active) active_count += 1;
        }
        if (active_count == 0) return false;

        const LayerWork = struct {
            layer_index: u16,
            gl: *GroupedLayer,
            resolutions: [quant.rate_group_limit]GroupResolution = undefined,
            resolved: usize = 0,
            txn: FillTxn,
            slab_set: ?usize = null,
            has_misses: bool = false,
            has_reads: bool = false,
            scale_reads: std.ArrayList(ScaleRead) = .empty,
        };

        const work = try self.allocator.alloc(LayerWork, active_count);
        defer self.allocator.free(work);
        var age_log: std.ArrayList(AgedSlot) = .empty;
        defer age_log.deinit(self.allocator);

        var prepared_layers: usize = 0;
        defer {
            for (work[0..prepared_layers]) |*w| {
                w.txn.deinit();
                for (w.resolutions[0..w.resolved]) |*res| res.deinit(self.allocator);
                w.scale_reads.deinit(self.allocator);
            }
        }

        const occurrences = try self.allocator.alloc(u16, if (mode == .resident) self.geometry.kept() else 0);
        defer self.allocator.free(occurrences);
        var ranked: std.ArrayList(u16) = .empty;
        defer ranked.deinit(self.allocator);
        var local: std.ArrayList(u16) = .empty;
        defer local.deinit(self.allocator);

        var routed: usize = 0;
        for (self.layers, 0..) |*layer, li| {
            if (!layer.active) continue;
            defer routed += 1;
            const gl = layer.grouped.?;
            const layer_index: u16 = @intCast(li);

            const picks: []const u16 = switch (mode) {
                .resident => blk: {
                    var next: usize = 0;
                    for (0..self.geometry.experts) |e| {
                        if (self.isDropped(layer_index, @intCast(e))) continue;
                        occurrences[next] = @intCast(e);
                        next += 1;
                    }
                    break :blk occurrences[0..next];
                },
                .warm_cache => blk: {
                    try self.groupedWarmPicks(&ranked, gl, routed, layer_index, warm_count);
                    break :blk ranked.items;
                },
            };

            const w = &work[prepared_layers];
            w.* = .{ .layer_index = layer_index, .gl = gl, .txn = FillTxn.init(self.allocator, &age_log) };
            prepared_layers += 1;

            const count: usize = gl.groups.count;
            while (w.resolved < count) {
                local.clearRetainingCapacity();
                for (picks) |expert| {
                    if (gl.groups.groupOf(expert) == w.resolved) {
                        try local.append(self.allocator, expert - gl.groups.base[w.resolved]);
                    }
                }
                try w.txn.captureUndo(&gl.caches[w.resolved], local.items, &self.cache_snapshots);
                w.resolutions[w.resolved] = try gl.caches[w.resolved].resolve(self.allocator, local.items);
                const res = &w.resolutions[w.resolved];
                w.resolved += 1;
                if (res.workspace) return false;
                if (res.misses > 0) w.has_misses = true;
            }
        }

        // Acquire fill locks on all layers with misses before writing any kept scales or reading from disk.
        for (work[0..prepared_layers]) |*w| {
            if (!w.has_misses) continue;
            const layer = &self.layers[w.layer_index];
            w.slab_set = try w.txn.beginSlabs(layer.slabs, .all);
        }

        var raw_reads: std.ArrayList(io_mod.BatchRead) = .empty;
        defer raw_reads.deinit(self.allocator);
        var total_misses: u64 = 0;
        var total_bytes: u64 = 0;

        for (work[0..prepared_layers]) |*w| {
            if (!w.has_misses) continue;
            const layer = &self.layers[w.layer_index];
            const gl = w.gl;
            for (w.resolutions[0..w.resolved], 0..) |resolution, g| {
                for (resolution.bindings) |binding| {
                    if (binding.hit) continue;
                    total_misses += 1;
                    const global = gl.groups.base[g] + binding.expert;
                    const slot = binding.slot orelse return error.ExpertBindingMissing;
                    var scale_read: ScaleRead = .{ .expert = global };
                    for (0..n) |ci| {
                        const source = self.store.spanAt(w.layer_index, global, ci);
                        const dst = gl.cacheRegion(&layer.slabs[ci], g, ci, slot);
                        const slen: usize = @intCast(source.len);
                        if (ci % 3 != 0) {
                            if (self.copyKeptScale(&w.txn, true, w.layer_index, global, ci, dst[0..slen])) continue;
                            scale_read.dst[ci] = dst[0..slen];
                        }
                        try raw_reads.append(self.allocator, .{
                            .fd = self.fds[source.file],
                            .offset = source.offset,
                            .dst = dst[0..slen],
                        });
                        w.has_reads = true;
                        total_bytes += source.len;
                    }
                    if (self.kept != null and scale_read.dst[1].len > 0) {
                        try w.scale_reads.append(self.allocator, scale_read);
                    }
                }
            }
        }

        const batchReadLess = struct {
            fn less(_: void, a: io_mod.BatchRead, b: io_mod.BatchRead) bool {
                if (a.fd != b.fd) return a.fd < b.fd;
                return a.offset < b.offset;
            }
        }.less;
        std.mem.sort(io_mod.BatchRead, raw_reads.items, {}, batchReadLess);

        var coalesced: std.ArrayList(io_mod.BatchRead) = .empty;
        defer coalesced.deinit(self.allocator);
        try coalesced.ensureTotalCapacity(self.allocator, raw_reads.items.len);
        const max_coalesce: usize = 16 << 20;
        for (raw_reads.items) |r| {
            if (r.dst.len == 0) continue;
            if (coalesced.items.len > 0) {
                const prev = &coalesced.items[coalesced.items.len - 1];
                const prev_end = std.math.add(u64, prev.offset, prev.dst.len) catch null;
                if (prev.fd == r.fd and
                    prev_end != null and prev_end.? == r.offset and
                    @intFromPtr(prev.dst.ptr) + prev.dst.len == @intFromPtr(r.dst.ptr) and
                    r.dst.len <= max_coalesce - prev.dst.len)
                {
                    prev.dst = prev.dst.ptr[0 .. prev.dst.len + r.dst.len];
                    continue;
                }
            }
            try coalesced.append(self.allocator, r);
        }

        var fill_clock = Clock.init();
        if (coalesced.items.len > 0) {
            for (work[0..prepared_layers]) |*w| {
                if (w.has_reads) w.txn.markIoStarted();
            }
            const workers = if (self.io_pool) |p| p.opts.workers else FILL_WORKERS;
            io_mod.preadBatch(self.allocator, coalesced.items, workers) catch |e| {
                return if (e == error.FillShortRead) error.FillSpanPastEof else e;
            };
        }
        const elapsed = fill_clock.lap();

        for (work[0..prepared_layers]) |*w| {
            if (w.scale_reads.items.len > 0) try self.keepRead(w.layer_index, w.scale_reads.items);
        }
        for (work[0..prepared_layers]) |*w| {
            if (w.slab_set) |set_idx| try w.txn.retireSet(set_idx);
        }
        for (work[0..prepared_layers]) |*w| {
            if (w.has_misses) {
                for (w.resolutions[0..w.resolved], 0..) |resolution, g| {
                    for (resolution.bindings) |binding| {
                        if (!binding.hit) w.gl.caches[g].markReady(binding.slot.?);
                    }
                }
            }
            _ = w.txn.commit();
        }
        self.fill_experts_total += total_misses;
        self.fill_bytes_total += total_bytes;
        self.bulk_bytes_read += total_bytes;
        self.fill_ns_total += elapsed;
        return true;
    }

    fn asyncBulkMain(self: *Engine, task: *AsyncTask) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .awake);
        const before = self.fill_bytes_total;
        const mode: BulkMode = switch (task.kind) {
            .resident => .resident,
            .warm_cache => .warm_cache,
        };
        task.handled = self.bulkFillGrouped(mode) catch |e| {
            task.err = e;
            return;
        };
        task.bytes = self.fill_bytes_total - before;
        task.elapsed_ns = @intCast(@max(@as(i96, 0), t0.untilNow(io, .awake).nanoseconds));
    }

    /// Starts `bulkFillGrouped(.warm_cache)` on a background thread so SSD reads overlap with pipeline preload,
    /// model init, and vision encoder init. Joined by `warmCache()`, `awaitAsyncWarmCache()`, or `deinit()`.
    pub fn startAsyncWarmCache(self: *Engine) !void {
        if (self.plan.resident or self.async_task != null or self.warm_done_async or self.warmSlotsPerLayer() == 0 or !self.canBulkFillGrouped()) return;
        const task = try self.allocator.create(AsyncTask);
        errdefer self.allocator.destroy(task);
        task.* = .{ .thread = undefined, .kind = .warm_cache };
        task.thread = try std.Thread.spawn(.{ .stack_size = 512 * 1024 }, asyncBulkMain, .{ self, task });
        self.async_task = task;
    }

    fn awaitAsyncWarmCacheUntimed(self: *Engine) !void {
        const task = self.async_task orelse return;
        if (task.kind != .warm_cache) return;
        task.thread.join();
        const err = task.err;
        const handled = task.handled;
        self.allocator.destroy(task);
        self.async_task = null;
        if (err) |e| return e;
        if (handled) self.warm_done_async = true;
    }

    pub fn awaitAsyncWarmCache(self: *Engine) !void {
        const task = self.async_task orelse return;
        if (task.kind != .warm_cache) return;
        const load_clock = @import("load_clock.zig");
        const cache_t0 = load_clock.now();
        defer load_clock.cacheDone(cache_t0);
        try self.awaitAsyncWarmCacheUntimed();
    }

    /// Starts `bulkFillGrouped(.resident)` on a background thread when the engine was created with
    /// `defer_resident_load = true`. Joined by `awaitAsyncResidentLoad()` (which builds the GPU resident maps on the
    /// inference thread) or `deinit()`.
    pub fn startAsyncResidentLoad(self: *Engine) !void {
        if (!self.resident_pending or self.async_task != null or !self.canBulkFillGrouped()) return;
        const task = try self.allocator.create(AsyncTask);
        errdefer self.allocator.destroy(task);
        task.* = .{ .thread = undefined, .kind = .resident };
        task.thread = try std.Thread.spawn(.{ .stack_size = 512 * 1024 }, asyncBulkMain, .{ self, task });
        self.async_task = task;
    }

    pub fn awaitAsyncResidentLoad(self: *Engine) !void {
        const has_resident_task = if (self.async_task) |task| task.kind == .resident else false;
        if (!has_resident_task and !self.resident_pending) return;
        // What the load waits here for a resident pack's experts is its `[load]` line's expert cache time.
        const load_clock = @import("load_clock.zig");
        const cache_t0 = load_clock.now();
        defer load_clock.cacheDone(cache_t0);
        if (self.async_task) |task| if (task.kind == .resident) {
            task.thread.join();
            const err = task.err;
            const handled = task.handled;
            const bytes = task.bytes;
            const elapsed_ns = task.elapsed_ns;
            self.allocator.destroy(task);
            self.async_task = null;
            self.resident_pending = false;
            if (err) |e| return e;
            if (handled) {
                try self.finishResidentMaps(bytes, elapsed_ns);
                return;
            }
            return self.loadResident();
        };
        self.resident_pending = false;
        try self.loadResident();
    }

    pub fn warmCache(self: *Engine) !void {
        try self.awaitAsyncWarmCacheUntimed();
        if (self.warm_done_async) {
            self.warm_done_async = false;
            return;
        }
        self.prefetchQuiesce();
        const warm_count = self.warmSlotsPerLayer();
        if (warm_count == 0) return;
        self.drainPendingReaders();
        if (try self.bulkFillGrouped(.warm_cache)) return;

        const occurrences = try self.allocator.alloc(u16, warm_count);
        defer self.allocator.free(occurrences);
        var ranked: std.ArrayList(u16) = .empty;
        defer ranked.deinit(self.allocator);
        var routed: usize = 0;

        for (self.layers, 0..) |*layer, layer_index| {
            if (!layer.active) continue;
            defer routed += 1;
            const picks: []const u16 = if (layer.grouped) |gl| blk: {
                try self.groupedWarmPicks(&ranked, gl, routed, @intCast(layer_index), warm_count);
                break :blk ranked.items;
            } else blk: {
                var next: u16 = 0;
                for (occurrences) |*expert| {
                    while (self.isDropped(@intCast(layer_index), next)) next += 1;
                    expert.* = next;
                    next += 1;
                }
                break :blk occurrences;
            };
            if (picks.len == 0) continue;
            const saved_stats = layer.stats;
            defer layer.stats = saved_stats;
            var prepared = try self.prepareHost(@intCast(layer_index), picks);
            prepared.deinit();
        }
    }

    /// MLX bytes of layer `li`'s pool (its slabs and its bank's meta table), 0 when it is released or not rate-grouped.
    pub fn poolBytes(self: *const Engine, li: u16) u64 {
        const layer = &self.layers[li];
        const gl = layer.grouped orelse return 0;
        if (layer.borrowed) return 0;
        var bytes: u64 = 0;
        for (layer.slabs) |operand| {
            if (operand.present) bytes += operand.stride * operand.count;
        }
        const meta = gl.cache_ragged.meta;
        if (meta.ctx != null) bytes += mlx.mlx_array_size(meta) * mlx.mlx_array_itemsize(meta);
        return bytes;
    }

    pub fn isBorrowed(self: *const Engine, li: u16) bool {
        return self.layers[li].borrowed;
    }

    /// The pool bytes a prefill can still release: every resident pool from `borrow_from` on, less the union workspace
    /// a resident pack must make before its first release.
    pub fn borrowableBytes(self: *const Engine) u64 {
        var bytes: u64 = 0;
        var li: usize = self.borrow_from;
        while (li < self.layers.len) : (li += 1) bytes += self.poolBytes(@intCast(li));
        return bytes -| self.unionPending();
    }

    /// The bytes the union workspace takes: its nine slabs and the meta table of each layer that may be released.
    pub fn unionBytes(self: *const Engine) u64 {
        const parts = self.unionParts();
        return parts.slabs + parts.metas * parts.meta;
    }

    /// What making the union workspace may take from `lentReading`: its slabs, and each meta table at its pool class
    /// twice, since one the engine takes from its free buffers leaves their credit too.
    fn unionReadBound(self: *const Engine) u64 {
        const parts = self.unionParts();
        return parts.slabs + parts.metas * 2 * @import("tensor/pool_class.zig").poolBytes(parts.meta);
    }

    fn unionParts(self: *const Engine) struct { slabs: u64, meta: u64, metas: u64 } {
        var slabs: u64 = 0;
        var metas: u64 = 0;
        for (self.layers, 0..) |*layer, li| {
            const gl = layer.grouped orelse continue;
            if (slabs == 0) {
                for (self.union_elems) |elems| slabs += elems * 2;
                for (0..quant.component_count) |ci| {
                    if (ci % 3 != 0) slabs += @as(u64, self.geometry.kept()) * gl.pieceBytes(0, ci);
                }
            }
            if (li >= self.borrow_from) metas += 1;
        }
        return .{ .slabs = slabs, .meta = @as(u64, self.geometry.kept()) * sushi_exl3.rate_groups.META_WORDS * 4, .metas = metas };
    }

    /// What a resident pack's first release must first pay for the union workspace; 0 once it exists.
    pub fn unionPending(self: *const Engine) u64 {
        return if (self.plan.resident and self.grouped_union.len == 0) self.unionBytes() else 0;
    }

    /// A resident pack makes the union workspace for its released layers, sized for the widest of all of them.
    fn ensureUnion(self: *Engine) !void {
        return self.ensureUnionFrom(self.borrow_from);
    }

    fn ensureUnionFrom(self: *Engine, from: u16) !void {
        if (self.grouped_union.len != 0) return;
        var widest: ?*const GroupedLayer = null;
        for (self.layers) |*layer| if (layer.grouped) |g| {
            widest = g;
        };
        const shape = widest orelse return error.ExpertLayerNotGrouped;
        self.grouped_union = try createGroupedSlabs(self.allocator, shape, null, self.geometry.kept(), self.s, self.union_elems);
        errdefer self.dropUnion();
        var pool_buf: [quant.rate_group_limit]rate_groups_pool = undefined;
        const start: usize = @min(@as(usize, from), self.layers.len);
        for (self.layers[start..]) |*layer| if (layer.grouped) |g| {
            g.union_ragged = try Ragged.initPoolsAligned(self.s, g.hidden, g.inter, g.pools(true, &pool_buf), g.alignWords(), slabTriple(self.grouped_union, 0), slabTriple(self.grouped_union, 1), slabTriple(self.grouped_union, 2));
            g.union_ragged.tile_major = g.tile_major;
        };
    }

    fn dropUnion(self: *Engine) void {
        for (self.layers) |*layer| if (layer.grouped) |g| g.union_ragged.deinit();
        for (self.grouped_union) |*operand| operand.destroy(self.allocator, self.s);
        if (self.grouped_union.len != 0) self.allocator.free(self.grouped_union);
        self.grouped_union = &.{};
    }

    fn finishResidentMaps(self: *Engine, bytes: u64, elapsed_ns: u64) !void {
        for (self.layers, 0..) |*layer, li| {
            if (layer.grouped == null) continue;
            try self.buildResidentMap(@intCast(li));
        }
        const ms: u64 = elapsed_ns / std.time.ns_per_ms;
        log.info("[expert-stream] resident: read {d:.3} GB of routed experts in {d} ms; routes read no SSD\n", .{ @as(f64, @floatFromInt(bytes)) / 1e9, ms });
    }

    /// Reads every routed expert of a resident pack into its pool and maps each expert to its slot.
    fn loadResident(self: *Engine) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(io, .awake);
        const before = self.fill_bytes_total;
        self.drainPendingReaders();
        if (try self.bulkFillGrouped(.resident)) {
            const elapsed_ns: u64 = @intCast(@max(@as(i96, 0), t0.untilNow(io, .awake).nanoseconds));
            try self.finishResidentMaps(self.fill_bytes_total - before, elapsed_ns);
            return;
        }
        const all = try self.allocator.alloc(u16, self.geometry.kept());
        defer self.allocator.free(all);
        for (self.layers, 0..) |*layer, li| {
            if (layer.grouped == null) continue;
            const stats = layer.stats;
            defer layer.stats = stats;
            var next: usize = 0;
            for (0..self.geometry.experts) |e| {
                if (self.isDropped(@intCast(li), @intCast(e))) continue;
                all[next] = @intCast(e);
                next += 1;
            }
            var prepared = try self.prepareHost(@intCast(li), all);
            prepared.deinit();
            try self.buildResidentMap(@intCast(li));
        }
        const ms: u64 = @intCast(@divTrunc(t0.untilNow(io, .awake).nanoseconds, std.time.ns_per_ms));
        log.info("[expert-stream] resident: read {d:.3} GB of routed experts in {d} ms; routes read no SSD\n", .{ @as(f64, @floatFromInt(self.fill_bytes_total - before)) / 1e9, ms });
    }

    fn buildResidentMap(self: *Engine, li: u16) !void {
        const layer = &self.layers[li];
        const gl = layer.grouped orelse return error.ExpertLayerNotGrouped;
        const host = try self.allocator.alloc(i32, self.geometry.experts);
        defer self.allocator.free(host);
        for (host, 0..) |*slot, e| {
            // A dropped expert has no slot; the router never picks it.
            if (self.isDropped(li, @intCast(e))) {
                slot.* = -1;
                continue;
            }
            const g = gl.groups.groupOf(@intCast(e));
            const local = gl.caches[g].expert_to_slot[e - gl.groups.base[g]];
            if (local < 0 or !gl.caches[g].ready[@intCast(local)]) return error.ResidentExpertMissing;
            slot.* = @as(i32, @intCast(gl.slot_base[g])) + local;
        }
        if (layer.resident_map.ctx != null) _ = mlx.mlx_array_free(layer.resident_map);
        const scope = mlx.engine.enter(self.s);
        defer scope.end();
        layer.resident_map = try mlx.newData(host.ptr, &[_]c_int{@intCast(host.len)}, .int32);
    }

    /// The lossy pick on a rate-grouped layer: a missed expert may take any expert already in one of the layer's pools,
    /// read through that expert's own group, with the missed expert's weight (`substituteMisses`). Returns the swaps.
    pub fn swapGroupedMisses(self: *Engine, li: u16, ids: []u16, scores: []const f32, tolerance: f32, k: usize) !u32 {
        self.prefetchWait(li);
        const layer = &self.layers[li];
        const gl = layer.grouped orelse return 0;
        if (layer.borrowed) return 0;
        const experts: usize = self.geometry.experts;
        if (k == 0 or scores.len != ids.len / k * experts) return 0;
        if (layer.starved.len != experts) {
            if (layer.starved.len != 0) self.allocator.free(layer.starved);
            layer.starved = &.{};
            layer.starved = try self.allocator.alloc(u8, experts);
            @memset(layer.starved, 0);
        }
        const flags = try self.allocator.alloc(bool, experts * 3);
        defer self.allocator.free(flags);
        for (flags[0..experts], 0..) |*cached, e| {
            const g = gl.groups.groupOf(@intCast(e));
            const slot = gl.caches[g].expert_to_slot[e - gl.groups.base[g]];
            cached.* = slot >= 0 and gl.caches[g].ready[@intCast(slot)];
        }
        const swapped = substituteMisses(ids, scores, flags[0..experts], tolerance, k, flags[experts .. 2 * experts], flags[2 * experts ..], layer.starved);
        if (self.swap_seen_ids == 0) log.info("[expert-swap] engaged on rate-grouped layers: tolerance={d:.2} (lossy: a missed expert is replaced by a pooled one within that relative score)\n", .{tolerance});
        const first = swapped > 0 and self.swapped_ids == 0;
        self.swapped_ids += swapped;
        self.swap_seen_ids += ids.len;
        if (first or self.swap_seen_ids -% self.swap_reported_at >= 100_000) {
            self.swap_reported_at = self.swap_seen_ids;
            log.info("[expert-swap] swapped {d} of {d} routed ids so far\n", .{ self.swapped_ids, self.swap_seen_ids });
        }
        return swapped;
    }

    /// Every active layer routes through its resident map (`residentRoute`): no route fills a slab from the SSD.
    pub fn allResident(self: *const Engine) bool {
        for (self.layers, 0..) |*layer, li| {
            if (layer.active and self.residentRoute(@intCast(li)) == null) return false;
        }
        return true;
    }

    pub const ResidentRoute = struct { map: mlx.mlx_array, bank: *const Ragged };

    /// A resident layer's route needs no host read: the GPU maps the router's ids through `map` into `bank`. Null for a
    /// streamed or released layer.
    pub fn residentRoute(self: *const Engine, li: u16) ?ResidentRoute {
        const layer = &self.layers[li];
        if (layer.borrowed or layer.resident_map.ctx == null) return null;
        return .{ .map = layer.resident_map, .bank = &layer.grouped.?.cache_ragged };
    }

    /// Publishes what a prefill may still borrow (`ModelConfig.expert_borrow_bytes`) and what is lent (`lent_total`,
    /// this engine's share in `ModelConfig.expert_lent_bytes`).
    pub fn publishBorrowable(self: *Engine) void {
        if (self.borrow_publish) |dst| @atomicStore(u64, dst, self.borrowableBytes(), .monotonic);
        self.publishLent(self.lentOutstanding());
        if (self.lent_publish) |dst| @atomicStore(u64, dst, self.lent_published, .monotonic);
    }

    fn publishLent(self: *Engine, lent: u64) void {
        _ = lent_total.fetchAdd(lent, .monotonic);
        _ = lent_total.fetchSub(self.lent_published, .monotonic);
        self.lent_published = lent;
    }

    /// What the released pools' read-back takes back from admission's reading: what each pool's release moved in
    /// `lentReading`. A resident pack's union workspace is in the active bytes until the last read-back drops it, so a
    /// promise holds it beside every pool the read-back takes back.
    pub fn lentOutstanding(self: *const Engine) u64 {
        var lent: i64 = 0;
        var any = false;
        for (self.layers) |*layer| if (layer.borrowed) {
            lent += layer.lent_read;
            any = true;
        };
        // A layer released with no union workspace (its workspace and take-back both failed) is healed before the next
        // forward, which makes the workspace: held back before it is made.
        if (any and self.grouped_union.len == 0) lent += @intCast(self.unionReadBound());
        return @intCast(@max(lent, 0));
    }

    /// Releases rate-grouped layer `li`'s pool: its experts are remembered, its bank dropped and its slabs unmapped
    /// once MLX lets go of them. Until `restoreLayer` its routes read through the union workspace. Returns the bytes
    /// MLX gave back (a slab whose release timed out stays mapped and is not counted).
    pub fn borrowLayer(self: *Engine, li: u16) !u64 {
        self.prefetchWait(li);
        const layer = &self.layers[li];
        const gl = layer.grouped orelse return error.ExpertLayerNotGrouped;
        if (layer.borrowed) return 0;
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);
        var saved: std.ArrayList(u16) = .empty;
        errdefer saved.deinit(self.allocator);
        for (gl.caches[0..gl.caches_made], 0..) |*cache, g| {
            for (cache.slot_to_expert, cache.ready) |expert, ready| {
                if (ready and expert != std.math.maxInt(u16)) try saved.append(self.allocator, @intCast(gl.groups.base[g] + expert));
            }
        }
        layer.saved = try saved.toOwnedSlice(self.allocator);
        const before = lentReading();
        const freed = self.dropPool(layer, gl);
        // Measured as the pool leaves, so every exit that leaves the layer released publishes it, stranded included.
        layer.lent_read = lentReading() - before;
        layer.borrowed = true;
        layer.lent = freed;
        defer self.publishBorrowable();
        // Released first, so the workspace comes out of the pool it replaces; without one the layer takes its pool back.
        self.ensureUnion() catch |e| {
            self.restoreLayer(li) catch |re| log.err("[expert-stream] layer {d} stays released with no union workspace until the next forward: {s}\n", .{ li, @errorName(re) });
            return e;
        };
        return freed;
    }

    /// A released layer reads its picks through the union workspace. One left without it (a release whose take-back
    /// failed too) gets the workspace, else its pool back; when neither can be made the forward is refused.
    pub fn healReleased(self: *Engine) !void {
        if (self.grouped_union.len != 0) return;
        for (self.layers) |*layer| {
            if (layer.borrowed) break;
        } else return;
        if (self.ensureUnion()) |_| {
            self.publishBorrowable();
            return;
        } else |union_err| for (self.layers, 0..) |*layer, li| {
            if (!layer.borrowed) continue;
            self.restoreLayer(@intCast(li)) catch |e| {
                log.err("[expert-stream] layer {d} is released with no union workspace: the workspace failed ({s}), and its pool ({s})\n", .{ li, @errorName(union_err), @errorName(e) });
                return error.ReleasedLayerHasNoUnion;
            };
        }
    }

    /// Drops a layer's bank, caches, slabs and resident map once no reader holds them; returns the bytes MLX gave back.
    fn dropPool(self: *Engine, layer: *LayerState, gl: *GroupedLayer) u64 {
        const meta = gl.cache_ragged.meta;
        var freed: u64 = if (meta.ctx != null) mlx.mlx_array_size(meta) * mlx.mlx_array_itemsize(meta) else 0;
        gl.cache_ragged.deinit();
        gl.deinitCaches();
        for (layer.slabs) |*operand| {
            if (!operand.present) continue;
            const bytes = operand.stride * operand.count;
            if (operand.release(self.allocator, self.s)) freed += bytes;
        }
        if (layer.slabs.len != 0) self.allocator.free(layer.slabs);
        layer.slabs = &.{};
        if (layer.resident_map.ctx != null) _ = mlx.mlx_array_free(layer.resident_map);
        layer.resident_map = .{ .ctx = null };
        return freed;
    }

    pub fn lentBytes(self: *const Engine, li: u16) u64 {
        return if (self.layers[li].borrowed) self.layers[li].lent else 0;
    }

    /// Gives a released layer its pool back and reads into it the experts it held when released. A restore that fails
    /// leaves the layer released, as it was.
    pub fn restoreLayer(self: *Engine, li: u16) !void {
        self.prefetchWait(li);
        const layer = &self.layers[li];
        const gl = layer.grouped orelse return error.ExpertLayerNotGrouped;
        if (!layer.borrowed) return;
        try self.rebuildPool(layer, gl);
        errdefer {
            self.drainPendingReaders();
            _ = mlx.mlx_synchronize(self.s);
            _ = self.dropPool(layer, gl);
        }
        // The refill reads into the pool, which only a layer that is not released has.
        layer.borrowed = false;
        errdefer layer.borrowed = true;
        if (layer.saved.len != 0) {
            const stats = layer.stats;
            defer layer.stats = stats;
            var prepared = try self.prepareHost(li, layer.saved);
            prepared.deinit();
        }
        if (self.plan.resident) try self.buildResidentMap(li);
        self.allocator.free(layer.saved);
        layer.saved = &.{};
        self.publishBorrowable();
        if (!self.plan.resident) return;
        for (self.layers) |*other| if (other.borrowed) return;
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);
        self.dropUnion();
        self.publishBorrowable();
    }

    fn rebuildPool(self: *Engine, layer: *LayerState, gl: *GroupedLayer) !void {
        layer.slabs = try createGroupedSlabs(self.allocator, gl, gl.slots[0..gl.groups.count], gl.cache_slots, self.s, null);
        errdefer {
            for (layer.slabs) |*operand| operand.destroy(self.allocator, self.s);
            self.allocator.free(layer.slabs);
            layer.slabs = &.{};
        }
        try gl.buildCacheBank(self.s, layer.slabs);
        errdefer gl.cache_ragged.deinit();
        try gl.initCaches(self.allocator);
    }

    pub const AliasPlan = struct {
        borrow_from: u16,
        layer_count: u16,
        total_bytes: u64,
    };

    /// Computes how many active rate-grouped layers from `borrow_from` upward fit within `budget` (or all if null).
    pub fn aliasPlan(self: *const Engine, borrow_from: u16, budget: ?u64) AliasPlan {
        var total: u64 = 0;
        var count: u16 = 0;
        for (self.layers, 0..) |*layer, li| {
            if (li < borrow_from or !layer.active) continue;
            const gl = layer.grouped orelse continue;
            const need = layerSlabBytes(gl);
            if (budget) |cap| if (total + need > cap) break;
            total += need;
            count += 1;
        }
        return .{ .borrow_from = borrow_from, .layer_count = count, .total_bytes = total };
    }

    /// Replaces pool slabs for active grouped layers `[borrow_from..)` that fit in `tail` with aliases over `tail`,
    /// preserving any already-warm slab contents and caches while keeping Metal wrappers fixed for zero-churn leasing.
    pub fn installAliasedLayers(self: *Engine, borrow_from: u16, tail: []align(io_mod.align_bytes) u8) !usize {
        var txn = AliasTransaction.Install.init(self);
        defer txn.deinit();
        try txn.ensureUnion(borrow_from);
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);
        var offset: usize = 0;
        for (self.layers, 0..) |*layer, li| {
            if (li < borrow_from or !layer.active or layer.borrowed or layer.aliased) continue;
            const gl = layer.grouped orelse continue;
            const need: usize = @intCast(layerSlabBytes(gl));
            if (need > tail.len - offset) break;
            self.prefetchWait(@intCast(li));
            offset = try txn.stageLayer(@intCast(li), gl, tail, offset);
        }
        return txn.commit();
    }

    /// Saves cached experts, clears aliased group caches in CPU memory without freeing Metal buffers, marks them
    /// borrowed (routing wide calls to `grouped_union`), and hands the arena tail lease to the GPU.
    pub fn acquireAliasLease(self: *Engine) !void {
        if (core.arenaLeaseHeld()) return;
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);
        var txn = AliasTransaction.Lease.init(self);
        defer txn.deinit();
        try txn.stageLayers();
        try txn.takeAndCommit();
    }

    /// Waits for GPU passes touching the arena tail, returns the tail lease, and refills aliased layers in-place
    /// via `prepareHost` without Metal buffer allocations (safe under `closePool(.refuse)`).
    pub fn releaseAliasLease(self: *Engine) !void {
        var any_borrowed = false;
        for (self.layers) |*layer| if (layer.aliased and layer.borrowed) {
            any_borrowed = true;
            break;
        };
        if (!any_borrowed and !core.arenaLeaseHeld()) return;
        try core.arenaReturnLease();
        for (self.layers, 0..) |*layer, li| {
            if (!layer.aliased or !layer.active or !layer.borrowed) continue;
            self.prefetchWait(@intCast(li));
            layer.borrowed = false;
            errdefer layer.borrowed = true;
            if (layer.saved.len != 0) {
                const stats = layer.stats;
                defer layer.stats = stats;
                var prepared = try self.prepareHost(@intCast(li), layer.saved);
                prepared.deinit();
                self.allocator.free(layer.saved);
                layer.saved = &.{};
            }
            layer.spec_dirty = true;
        }
    }

    /// Tears down all aliased slabs and tail lease references before `core.arenaRelease()` unmaps the arena.
    pub fn releaseAliasedLayers(self: *Engine) void {
        core.arenaReturnLease() catch {};
        self.drainPendingReaders();
        _ = mlx.mlx_synchronize(self.s);
        for (self.layers, 0..) |*layer, li| {
            if (!layer.aliased) continue;
            self.prefetchWait(@intCast(li));
            if (layer.grouped) |gl| _ = self.dropPool(layer, gl);
            if (layer.alias_slices.len != 0) self.allocator.free(layer.alias_slices);
            layer.alias_slices = &.{};
            if (layer.saved.len != 0) {
                self.allocator.free(layer.saved);
                layer.saved = &.{};
            }
            layer.aliased = false;
            layer.borrowed = true;
        }
    }

    /// A released layer's route: each distinct pick is read into the union workspace at its group position and the
    /// union bank serves the route.
    fn prepareBorrowed(self: *Engine, layer_index: u16, gl: *GroupedLayer, occurrences: []const u16) !Prepared {
        const layer = &self.layers[layer_index];
        const n = quant.component_count;
        if (self.grouped_union.len != n) return error.MissingExpertSlab;
        for (occurrences) |expert| if (expert >= self.geometry.experts) return error.ExpertOutOfRange;
        try self.route_scratch.begin(self.allocator, occurrences.len, self.geometry.experts);
        defer self.route_scratch.end();
        const position = self.route_scratch.position[0..self.geometry.experts];
        @memset(position, -1);

        var txn = FillTxn.init(self.allocator, null);
        defer txn.deinit();
        const union_set = try txn.beginSlabs(self.grouped_union, .all);

        var next: [quant.rate_group_limit]u32 = @splat(0);
        for (occurrences) |expert| {
            if (position[expert] >= 0) continue;
            const g = gl.groups.groupOf(expert);
            position[expert] = @intCast(next[g]);
            for (0..n) |ci| {
                const source = self.store.spanAt(layer_index, expert, ci);
                const dst = gl.unionRegion(&self.grouped_union[ci], g, ci, next[g]);
                try self.route_scratch.spans.append(self.allocator, gl.fillSpan(source, dst, g, ci));
            }
            next[g] += 1;
        }
        txn.markIoStarted();
        try self.runFill(layer_index, self.route_scratch.spans.items);
        var distinct: u64 = 0;
        for (next[0..gl.groups.count]) |count| distinct += count;

        try txn.publishAndLease(union_set);
        const remapped = try self.allocator.alloc(u16, occurrences.len);
        for (occurrences, remapped) |expert, *slot| {
            const g = gl.groups.groupOf(expert);
            slot.* = @intCast(gl.union_base[g] + @as(u32, @intCast(position[expert])));
        }

        self.fill_experts_total += distinct;
        layer.stats.unions += 1;
        layer.stats.union_members += distinct;
        layer.stats.misses += distinct;
        layer.stats.groups += 1;
        for (self.route_scratch.spans.items) |span_value| layer.stats.fill_bytes += span_value.len;
        return .{
            .allocator = self.allocator,
            .remapped = remapped,
            .quantized = true,
            .workspace = true,
            .ragged = &gl.union_ragged,
            .held = txn.commit(),
            .defer_to = self,
        };
    }

    /// `prepareSlab` for a rate-grouped layer: each group resolves against its own pool, and one group overflowing
    /// its pool sends the whole layer through the union workspace. Ids in `remapped` are global slot ids of the
    /// layer's `Ragged` bank: pool g's slots, or its union positions, follow those of group g-1.
    fn prepareGrouped(self: *Engine, layer_index: u16, gl: *GroupedLayer, occurrences: []const u16, wide: bool) !Prepared {
        const layer = &self.layers[layer_index];
        const n = quant.component_count;
        const count: usize = gl.groups.count;
        if (layer.slabs.len != n) return error.MissingExpertSlab;

        self.age_log.clearRetainingCapacity();
        var txn = FillTxn.init(self.allocator, &self.age_log);
        defer txn.deinit();

        try self.route_scratch.begin(self.allocator, occurrences.len, self.geometry.experts);
        defer self.route_scratch.end();

        var resolutions: [quant.rate_group_limit]GroupResolution = undefined;
        var resolved: usize = 0;
        var use_union = false;
        while (resolved < count) {
            self.route_scratch.local.clearRetainingCapacity();
            for (occurrences) |expert| {
                if (gl.groups.groupOf(expert) == resolved) {
                    self.route_scratch.local.appendAssumeCapacity(expert - gl.groups.base[resolved]);
                }
            }
            try txn.captureUndo(&gl.caches[resolved], self.route_scratch.local.items, &self.cache_snapshots);
            resolutions[resolved] = try gl.caches[resolved].resolveInto(&self.route_scratch, self.route_scratch.local.items);
            use_union = use_union or resolutions[resolved].workspace;
            resolved += 1;
        }
        if ((use_union or wide) and self.geometry.union_within_cache) return error.RouteWiderThanCache;
        if (use_union and self.grouped_union.len != n) return error.MissingExpertSlab;
        if (wide) return self.prepareSplit(&txn, layer_index, gl, occurrences, resolutions[0..count]);

        const read_set = if (use_union) self.grouped_union else layer.slabs;
        const read_set_idx = try txn.beginSlabs(read_set, .all);
        const cache_set_idx: ?usize = if (use_union) try txn.beginSlabs(layer.slabs, .all) else null;

        var misses: u64 = 0;
        var copy_clock = Clock.init();
        for (resolutions[0..count], 0..) |resolution, g| {
            for (resolution.bindings, 0..) |binding, position| {
                if (binding.hit and use_union) {
                    const slot = binding.slot orelse return error.ExpertBindingMissing;
                    for (0..n) |ci| {
                        const dst = gl.unionRegion(&read_set[ci], g, ci, position);
                        @memcpy(dst, gl.cacheRegion(&layer.slabs[ci], g, ci, slot));
                        self.copy_bytes_total += dst.len;
                    }
                    continue;
                }
                if (binding.hit) continue;
                misses += 1;
                const global = gl.groups.base[g] + binding.expert;
                var read: ScaleRead = .{ .expert = global };
                for (0..n) |ci| {
                    const source = self.store.spanAt(layer_index, global, ci);
                    const dst = if (use_union)
                        gl.unionRegion(&read_set[ci], g, ci, position)
                    else
                        gl.cacheRegion(&layer.slabs[ci], g, ci, binding.slot orelse return error.ExpertBindingMissing);
                    if (ci % 3 != 0) {
                        if (self.copyKeptScale(&txn, !use_union, layer_index, global, ci, dst[0..source.len])) continue;
                        read.dst[ci] = dst[0..source.len];
                    }
                    try self.route_scratch.spans.append(self.allocator, gl.fillSpan(source, dst, g, ci));
                }
                if (self.kept != null and read.dst[1].len > 0) try self.route_scratch.scale_reads.append(self.allocator, read);
            }
        }
        const copied = copy_clock.lap();
        layer.stats.copy_ns += copied;
        self.copy_ns_total += copied;
        if (!use_union and self.route_scratch.spans.items.len > 0) txn.markIoStarted();
        try self.runFill(layer_index, self.route_scratch.spans.items);
        try self.keepRead(layer_index, self.route_scratch.scale_reads.items);

        if (use_union) {
            _ = copy_clock.lap();
            defer {
                const back = copy_clock.lap();
                layer.stats.copy_ns += back;
                self.copy_ns_total += back;
            }
            for (resolutions[0..count], 0..) |resolution, g| {
                for (resolution.bindings, 0..) |binding, position| {
                    if (binding.hit) continue;
                    const slot = binding.slot orelse continue;
                    txn.markIoStarted();
                    for (0..n) |ci| {
                        const dst = gl.cacheRegion(&layer.slabs[ci], g, ci, slot);
                        @memcpy(dst, gl.unionRegion(&read_set[ci], g, ci, position));
                        self.copy_bytes_total += dst.len;
                    }
                    gl.caches[g].markReady(slot);
                }
            }
            try txn.retireSet(cache_set_idx.?);
        }

        try txn.publishAndLease(read_set_idx);

        const remapped = try self.allocator.alloc(u16, occurrences.len);
        errdefer self.allocator.free(remapped);
        if (use_union) {
            const position = self.route_scratch.position[0..self.geometry.experts];
            for (resolutions[0..count], 0..) |resolution, g| {
                for (resolution.union_ids, 0..) |local, pos| {
                    position[gl.groups.base[g] + local] = @intCast(gl.union_base[g] + pos);
                }
            }
            for (occurrences, remapped) |expert, *slot| slot.* = @intCast(position[expert]);
        } else {
            for (occurrences, 0..) |expert, i| {
                const g = gl.groups.groupOf(expert);
                const local = expert - gl.groups.base[g];
                const raw = gl.caches[g].expert_to_slot[local];
                if (raw < 0) return error.ExpertBindingMissing;
                remapped[i] = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
            }
        }

        if (!use_union) {
            for (resolutions[0..count], 0..) |resolution, g| {
                for (resolution.bindings) |binding| {
                    if (!binding.hit) gl.caches[g].markReady(binding.slot.?);
                }
            }
        }
        self.fill_experts_total += misses;
        if (use_union) layer.stats.unions += 1;
        for (resolutions[0..count]) |resolution| {
            layer.stats.union_members += resolution.union_ids.len;
            layer.stats.hits += resolution.hits;
            layer.stats.misses += resolution.misses;
        }
        layer.stats.groups += 1;
        for (self.route_scratch.spans.items) |span_value| layer.stats.fill_bytes += span_value.len;
        return .{
            .allocator = self.allocator,
            .remapped = remapped,
            .quantized = true,
            .workspace = use_union,
            .ragged = if (use_union) &gl.union_ragged else &gl.cache_ragged,
            .held = txn.commit(),
            .defer_to = self,
        };
    }

    /// A wide route: each group keeps its hits and admitted misses in its pool, its declined misses (a group that
    /// overflows) are read into the union workspace, and `Ragged.initSplit` serves both where they lie. Nothing is
    /// read yet: `fillStaged` reads it, `Prepared.staged` says how. The caller's `FillTxn` owns rollback on error.
    fn prepareSplit(self: *Engine, txn: *FillTxn, layer_index: u16, gl: *GroupedLayer, occurrences: []const u16, resolutions: []const GroupResolution) !Prepared {
        const layer = &self.layers[layer_index];
        const n = quant.component_count;
        var overflow: [quant.rate_group_limit]u32 = @splat(0);
        var cache_base: [quant.rate_group_limit]u32 = @splat(0);
        var spill_base: [quant.rate_group_limit]u32 = @splat(0);
        var at: u32 = 0;
        var experts: usize = 0;
        var spills = false;
        for (resolutions, 0..) |resolution, g| {
            overflow[g] = @intCast(resolution.declined);
            spills = spills or overflow[g] > 0;
        }
        for (resolutions, 0..) |_, g| {
            // Keep every spillable rate group structural when any group spills so `splitBank` always produces the same
            // pool count as `prepareDrySplit` (1 unused union slot if this chunk had 0 misses in group `g`).
            if (spills and overflow[g] == 0 and gl.groups.keptOf(g) > gl.slots[g]) overflow[g] = 1;
            cache_base[g] = at;
            spill_base[g] = at + gl.slots[g];
            at += gl.slots[g] + overflow[g];
            experts += gl.groups.experts[g];
        }
        const st = try self.allocator.create(Staged);
        st.* = .{ .layer = layer_index, .gl = gl, .groups = resolutions.len, .sets = if (spills) 2 else 1 };
        errdefer st.destroy(self.allocator);
        const sets = st.slabSets(self);
        for (sets[0..st.sets]) |set| {
            if (set.len != n) return error.MissingExpertSlab;
            _ = try txn.beginSlabs(set[0..n], .all);
        }

        std.debug.assert(self.route_scratch.in_route);
        std.debug.assert(self.route_scratch.to_slot.len >= experts);
        const to_slot = self.route_scratch.to_slot[0..experts];
        // What each stage writes in each slab, as one range: a group's pool is its own region of the slab.
        var cover: [1 + quant.rate_group_limit][2][n]?[2]usize = @splat(@splat(@splat(null)));
        for (resolutions, 0..) |resolution, g| {
            var spilled: u32 = 0;
            for (resolution.bindings) |binding| {
                const global = gl.groups.base[g] + binding.expert;
                to_slot[global] = @intCast(if (binding.slot) |slot| cache_base[g] + slot else spill_base[g] + spilled);
                if (binding.hit) continue;
                st.misses += 1;
                if (binding.slot) |slot| try st.admitted.append(self.allocator, .{ @intCast(g), slot });
                var read: ScaleRead = .{ .expert = global };
                for (0..n) |ci| {
                    const source = self.store.spanAt(layer_index, global, ci);
                    const dst = if (binding.slot) |slot| gl.cacheRegion(&layer.slabs[ci], g, ci, slot) else gl.unionRegion(&self.grouped_union[ci], g, ci, spilled);
                    if (ci % 3 != 0) {
                        if (self.copyKeptScale(txn, binding.slot != null, layer_index, global, ci, dst[0..source.len])) continue;
                        read.dst[ci] = dst[0..source.len];
                    }
                    // The scales go first: every group's GEMM prepares its rows with all of them.
                    const stage = if (ci % 3 == 0) 1 + g else 0;
                    try st.spans[stage].append(self.allocator, gl.fillSpan(source, dst, g, ci));
                    const at_dst = @intFromPtr(dst.ptr);
                    const seen = &cover[stage][if (binding.slot != null) 0 else 1][ci];
                    seen.* = if (seen.*) |r| .{ @min(r[0], at_dst), @max(r[1], at_dst + dst.len) } else .{ at_dst, at_dst + dst.len };
                }
                if (self.kept != null and read.dst[1].len > 0) try st.scale_reads.append(self.allocator, read);
                if (binding.slot == null) spilled += 1;
            }
        }

        if (self.range_marks) {
            for (0..st.stages()) |stage| {
                var needed: usize = 0;
                for (cover[stage]) |per_set| for (per_set) |range| {
                    if (range != null) needed += 1;
                };
                try st.marks[stage].ensureUnusedCapacity(self.allocator, needed);
            }
            txn.dropWholeMarks();
            for (0..st.stages()) |stage| for (cover[stage]) |per_set| for (per_set) |range| if (range) |r| {
                st.markAssumeCapacity(stage, r);
            };
        }

        st.overflow = overflow;
        // A ranged or deferred-bank route builds its bank once scales land (`stageBank`): the bank concatenates them.
        const bank: ?*Ragged = if (self.range_marks or self.defer_split_bank) null else try self.splitBank(gl, overflow[0..resolutions.len], self.s);
        errdefer if (bank) |b| {
            b.deinit();
            self.allocator.destroy(b);
        };
        const remapped = try self.allocator.alloc(u16, occurrences.len);
        for (occurrences, remapped) |expert, *slot| slot.* = to_slot[expert];

        txn.commitToStaged(st);
        if (spills) layer.stats.unions += 1;
        for (resolutions) |resolution| {
            layer.stats.union_members += resolution.union_ids.len;
            layer.stats.hits += resolution.hits;
            layer.stats.misses += resolution.misses;
        }
        layer.stats.groups += 1;
        return .{
            .allocator = self.allocator,
            .remapped = remapped,
            .quantized = true,
            .workspace = spills,
            .ragged = bank,
            .split = bank,
            .staged = st,
            .defer_to = self,
        };
    }

    fn splitBank(self: *Engine, gl: *GroupedLayer, overflow: []const u32, s: mlx.mlx_stream) !*Ragged {
        const bank = try self.allocator.create(Ragged);
        errdefer self.allocator.destroy(bank);
        bank.* = try Ragged.initSplit(s, &gl.cache_ragged, &gl.union_ragged, overflow);
        return bank;
    }

    /// `0` for a kept expert and `-inf` for a dropped one, in the router logits' `dtype`, for a router that picks by
    /// softmax and renormalizes over its picks: added to the logits, the kept picks and their weights stay the
    /// unmasked ones. Null where layer `layer` drops nothing (no drop, or a layer the list does not cover).
    pub fn dropMask(self: *Engine, layer: u16, dtype: mlx.mlx_dtype) !?mlx.mlx_array {
        const d = self.geometry.drop orelse return null;
        if (layer < d.first_layer or layer - d.first_layer >= d.rows.len) return null;
        const row = layer - d.first_layer;
        if (self.drop_masks.len == 0) {
            self.drop_masks = try self.allocator.alloc(mlx.mlx_array, d.rows.len);
            @memset(self.drop_masks, .{ .ctx = null });
        }
        if (self.drop_masks[row].ctx == null) {
            const experts = self.geometry.experts;
            var mask: [expert_usage.max_experts]f32 = undefined;
            for (mask[0..experts], 0..) |*v, e| v.* = if (d.isDropped(layer, e)) -std.math.inf(f32) else 0;
            const f = try mlx.newData(&mask, &[_]c_int{@intCast(experts)}, .float32);
            defer _ = mlx.mlx_array_free(f);
            var typed = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(typed);
            try mlx.check(mlx.mlx_astype(&typed, f, dtype, self.s));
            try mlx.check(mlx.mlx_array_eval(typed));
            self.drop_masks[row] = typed;
        }
        return self.drop_masks[row];
    }

    /// Whether `--drop-expert` left this layer's expert unloaded: it has no slot and no bytes are ever read for it.
    pub fn isDropped(self: *const Engine, layer: u16, expert: u16) bool {
        const d = self.geometry.drop orelse return false;
        return d.isDropped(layer, expert);
    }

    /// `prepareHostWide` with the fill left to `fillStaged`, which hands each rate group to the caller as its experts
    /// land: the caller can run a group's GEMMs while the next group is read.
    pub fn prepareHostStaged(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        const prepared = try self.prepareWide(layer_index, occurrences);
        if (prepared.staged != null) self.staged_routes += 1;
        return prepared;
    }

    /// Reads a staged route: the scales of every miss, then each rate group's trellis in turn. `ready(ctx, g)` runs
    /// once a group's experts are all in place (those with no misses right after the scales), then the slabs are
    /// published and leased for the route.
    pub fn fillStaged(self: *Engine, p: *Prepared, ctx: *anyopaque, ready: *const fn (ctx: *anyopaque, group: usize) anyerror!void) !void {
        const st = p.staged orelse return;
        try self.stageScales(p);
        for (0..st.groups) |g| if (st.spans[1 + g].items.len == 0) try ready(ctx, g);
        for (0..st.groups) |g| {
            if (st.spans[1 + g].items.len == 0) continue;
            try self.stageGroup(p, g);
            try ready(ctx, g);
        }
        try self.stageEnd(p);
    }

    /// `prepareHostStaged` for a caller on the engine of our own, which reads the route stage by stage (`stageScales`,
    /// `stageGroup`, `stageEnd`) and encodes each group's GEMMs between them: the stages' ranges are marked, not the
    /// slabs, so a pass that binds a group whose experts have landed may commit while the next group is read.
    pub fn prepareHostStagedRanged(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        self.range_marks = true;
        defer self.range_marks = false;
        return self.prepareHostStaged(layer_index, occurrences);
    }

    /// Reads stage 0 of a staged route: the scales of every miss.
    pub fn stageScales(self: *Engine, p: *Prepared) !void {
        const st = p.staged orelse return;
        if (st.done >= 1) return;
        try self.runFill(st.layer, st.spans[0].items);
        try self.keepRead(st.layer, st.scale_reads.items);
        st.scale_reads.clearRetainingCapacity();
        st.done = 1;
        st.unmark(0);
    }

    /// The bank of a ranged route, made on the engine from the slab views and the scales that have landed: its slices and
    /// reshapes are views of the engine's, its concatenation of the scales one dispatch. Once per route.
    pub fn stageBank(self: *Engine, p: *Prepared) !*const Ragged {
        return self.stageBankOn(p, mlx.engine.stream());
    }

    fn stageBankOn(self: *Engine, p: *Prepared, s: mlx.mlx_stream) !*const Ragged {
        if (p.ragged) |bank| return bank;
        const st = p.staged orelse return error.Dsv41StqLayerNotGrouped;
        const bank = try self.splitBank(st.gl, st.overflow[0..st.groups], s);
        p.ragged = bank;
        p.split = bank;
        return bank;
    }

    /// Reads rate group `g`'s trellis of a staged route.
    pub fn stageGroup(self: *Engine, p: *Prepared, g: usize) !void {
        const st = p.staged orelse return;
        if (st.spans[1 + g].items.len > 0) try self.runFill(st.layer, st.spans[1 + g].items);
        st.done = 2 + g;
        st.unmark(1 + g);
    }

    /// Every stage has landed: the admitted misses are ready, the slabs published and leased for the route.
    pub fn stageEnd(self: *Engine, p: *Prepared) !void {
        const st = p.staged orelse return;
        if (st.ended) return;
        st.done = st.stages();
        const layer = &self.layers[st.layer];
        var held: [HELD_MAX]?HeldLease = @splat(null);
        var leased: usize = 0;
        errdefer {
            releaseHeld(held[0..leased]);
            st.abort(self);
            st.ended = true;
        }
        for (st.slabSets(self)[0..st.sets], st.begun[0..st.sets]) |set, begun| for (set[0..begun]) |operand| {
            const slab = operand.slab orelse return error.MissingExpertSlab;
            _ = try slab.publish();
            held[leased] = .{ .slab = slab, .lease = try slab.lease() };
            leased += 1;
        };
        for (st.admitted.items) |pair| st.gl.caches[pair[0]].markReady(pair[1]);
        p.held = held;
        st.ended = true;
        self.fill_experts_total += st.misses;
        for (st.spans[0..st.stages()]) |list| for (list.items) |span_value| {
            layer.stats.fill_bytes += span_value.len;
        };
    }

    fn noReady(_: *anyopaque, _: usize) anyerror!void {}

    /// A wide grouped route through `prepareSplit`; any other layer as `prepareSlab` serves it.
    fn prepareWide(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
        if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
        if (!self.layers[layer_index].active) return error.ExpertLayerAbsent;
        self.prefetchWait(layer_index);
        self.drainPendingReaders();
        return self.prepareSlab(layer_index, occurrences, true);
    }

    fn clampCacheToReady(allocator: std.mem.Allocator, cache: *const GroupCache, src: []const u16, dst: []u16) !void {
        std.debug.assert(src.len == dst.len);
        const pool = try allocator.alloc(u16, cache.slot_to_expert.len);
        defer allocator.free(pool);
        const list = cache.collectReady(pool);
        for (src, dst) |expert, *out| {
            if (expert >= cache.expert_to_slot.len) return error.ExpertOutOfRange;
            if (list.len == 0) {
                out.* = expert;
                continue;
            }
            const raw = cache.expert_to_slot[expert];
            if (raw >= 0 and cache.ready[@intCast(raw)]) {
                out.* = expert;
            } else {
                out.* = list[@as(usize, expert) % list.len];
            }
        }
    }

    fn clampGroupedToReady(allocator: std.mem.Allocator, gl: *const GroupedLayer, src: []const u16, dst: []u16) !void {
        std.debug.assert(src.len == dst.len);
        const count: usize = gl.groups.count;
        var total_cap: usize = 0;
        for (0..count) |g| total_cap += gl.caches[g].slot_to_expert.len;
        const pool = try allocator.alloc(u16, total_cap);
        defer allocator.free(pool);
        var ready_lists: [quant.rate_group_limit][]u16 = @splat(&.{});
        var off: usize = 0;
        for (0..count) |g| {
            const cap = gl.caches[g].slot_to_expert.len;
            ready_lists[g] = gl.caches[g].collectReady(pool[off..][0..cap]);
            off += cap;
        }
        for (src, dst) |expert, *out| {
            const g = gl.groups.groupOf(expert);
            const local = expert - gl.groups.base[g];
            const cache = &gl.caches[g];
            if (local >= cache.expert_to_slot.len) return error.ExpertOutOfRange;
            const raw = cache.expert_to_slot[local];
            if (raw >= 0 and cache.ready[@intCast(raw)]) {
                out.* = expert;
                continue;
            }
            const list = ready_lists[g];
            out.* = if (list.len > 0)
                gl.groups.base[g] + list[@as(usize, local) % list.len]
            else
                expert;
        }
    }

    fn prepareSlab(self: *Engine, layer_index: u16, occurrences: []const u16, wide: bool) !Prepared {
        const layer = &self.layers[layer_index];
        if (!layer.active) return error.ExpertLayerAbsent;
        for (occurrences) |expert| if (self.isDropped(layer_index, expert)) return error.ExpertDropped;
        if (layer.grouped) |grouped| {
            if (layer.borrowed) return self.prepareBorrowed(layer_index, grouped, occurrences);
            if (self.warm_cache_only and !self.plan.resident) {
                const clamped = try self.allocator.alloc(u16, occurrences.len);
                defer self.allocator.free(clamped);
                try clampGroupedToReady(self.allocator, grouped, occurrences, clamped);
                return self.prepareGrouped(layer_index, grouped, clamped, wide);
            }
            return self.prepareGrouped(layer_index, grouped, occurrences, wide);
        }
        const n = self.store.componentCount();
        if (layer.slabs.len != n) return error.MissingExpertSlab;

        var clamped_buf: ?[]u16 = null;
        defer if (clamped_buf) |b| self.allocator.free(b);
        const eff_occurrences: []const u16 = if (self.warm_cache_only and !self.plan.resident) blk: {
            const b = try self.allocator.alloc(u16, occurrences.len);
            clamped_buf = b;
            try clampCacheToReady(self.allocator, &layer.cache, occurrences, b);
            break :blk b;
        } else occurrences;

        var txn = FillTxn.init(self.allocator, null);
        defer txn.deinit();
        try txn.captureSnapshot(&layer.cache, &self.cache_snapshots);

        try self.route_scratch.begin(self.allocator, eff_occurrences.len, self.geometry.experts);
        defer self.route_scratch.end();

        const resolution = try layer.cache.resolveInto(&self.route_scratch, eff_occurrences);
        const use_union = resolution.workspace;
        // A store with no union workspace serves routes of at most its cache's slots (`Geometry.union_within_cache`).
        if (use_union and self.geometry.union_within_cache) return error.RouteWiderThanCache;
        if (use_union and self.union_slabs.len != n) return error.MissingExpertSlab;
        const read_set = if (use_union) self.union_slabs else layer.slabs;

        const read_set_idx = try txn.beginSlabs(read_set, .present_only);
        const cache_set_idx: ?usize = if (use_union) try txn.beginSlabs(layer.slabs, .present_only) else null;

        if (use_union) for (read_set, layer.slabs) |*operand, cached| {
            operand.stride = cached.stride;
        };

        var misses: u64 = 0;
        for (resolution.bindings, 0..) |binding, position| {
            if (binding.hit and use_union) {
                const slot = binding.slot orelse return error.ExpertBindingMissing;
                for (0..n) |ci| {
                    if (!read_set[ci].present) continue;
                    @memcpy(read_set[ci].slotBytes(position), layer.slabs[ci].slotBytes(slot));
                }
                continue;
            }
            if (binding.hit) continue;
            misses += 1;
            for (0..n) |ci| {
                if (!read_set[ci].present) continue;
                const source = self.store.spanAt(layer_index, binding.expert, ci);
                const dst = if (use_union)
                    read_set[ci].slotBytes(position)
                else
                    layer.slabs[ci].slotBytes(binding.slot orelse return error.ExpertBindingMissing);
                try self.route_scratch.spans.append(self.allocator, .{ .file = source.file, .offset = source.offset, .len = source.len, .dst = dst.ptr });
            }
        }
        if (!use_union and self.route_scratch.spans.items.len > 0) txn.markIoStarted();
        try self.runFill(layer_index, self.route_scratch.spans.items);

        if (use_union) {
            for (resolution.bindings, 0..) |binding, position| {
                if (binding.hit) continue;
                const slot = binding.slot orelse continue;
                txn.markIoStarted();
                for (0..n) |ci| {
                    if (!layer.slabs[ci].present) continue;
                    @memcpy(layer.slabs[ci].slotBytes(slot), read_set[ci].slotBytes(position));
                }
                layer.cache.markReady(slot);
            }
            try txn.retireSet(cache_set_idx.?);
        }

        try txn.publishAndLease(read_set_idx);

        const remapped = try self.allocator.alloc(u16, eff_occurrences.len);
        errdefer self.allocator.free(remapped);
        if (use_union) {
            @memcpy(remapped, resolution.remapped);
        } else {
            for (eff_occurrences, 0..) |expert, i| {
                const raw = layer.cache.expert_to_slot[expert];
                if (raw < 0) return error.ExpertBindingMissing;
                remapped[i] = @intCast(raw);
            }
        }

        const individual_bf16 = self.store.layout() == .bf16_individual;
        const quantized = self.store.quantized != null and !individual_bf16;
        var raws: [quant.component_count]mlx.mlx_array = @splat(.{ .ctx = null });
        var views: FusedViews = .{ .gate = .{ .ctx = null }, .up = .{ .ctx = null }, .down = .{ .ctx = null } };
        if (quantized) {
            errdefer if (use_union) for (raws) |arr| {
                if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
            };
            for (0..n) |ci| {
                raws[ci] = if (use_union and read_set[ci].present)
                    try read_set[ci].viewAs(layer.slabs[ci].array, self.s)
                else
                    read_set[ci].array;
            }
        } else if (individual_bf16) {
            const axes = [_]c_int{ 0, 2, 1 };
            views.gate = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(views.gate);
            try mlx.check(mlx.mlx_transpose_axes(&views.gate, read_set[@backingInt(quant.Component.gate_w)].array, &axes, 3, self.s));
            views.up = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(views.up);
            try mlx.check(mlx.mlx_transpose_axes(&views.up, read_set[@backingInt(quant.Component.up_w)].array, &axes, 3, self.s));
            views.down = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(views.down);
            try mlx.check(mlx.mlx_transpose_axes(&views.down, read_set[@backingInt(quant.Component.down_w)].array, &axes, 3, self.s));
        } else {
            raws[0] = try read_set[0].borrow();
            errdefer _ = mlx.mlx_array_free(raws[0]);
            raws[1] = try read_set[1].borrow();
            errdefer _ = mlx.mlx_array_free(raws[1]);
            views = try self.splitViews(raws[0], raws[1], @intCast(read_set[0].count));
        }

        if (!use_union) {
            for (resolution.bindings) |binding| {
                if (binding.hit) continue;
                layer.cache.markReady(binding.slot.?);
            }
        }
        self.fill_experts_total += misses;
        layer.stats.groups += 1;
        layer.stats.union_members += resolution.union_ids.len;
        layer.stats.hits += resolution.hits;
        layer.stats.misses += resolution.misses;
        for (self.route_scratch.spans.items) |span_value| layer.stats.fill_bytes += span_value.len;
        return .{
            .allocator = self.allocator,
            .gate = views.gate,
            .up = views.up,
            .down = views.down,
            .remapped = remapped,
            .raw_gate_up = if (quantized) .{ .ctx = null } else raws[0],
            .raw_down = if (quantized) .{ .ctx = null } else raws[1],
            .quant_raw = if (quantized) raws else @splat(.{ .ctx = null }),
            .quantized = quantized,
            .owns_quant_views = quantized and use_union,
            .workspace = resolution.workspace,
            .held = txn.commit(),
            .defer_to = self,
        };
    }
};

const expectError = @import("test_expect.zig").expectError;

test "a lossy pick on a resident load is named, never silent" {
    try std.testing.expect(pickInertLine(true, 0.2) != null);
    try std.testing.expect(pickInertLine(true, 0) == null);
    try std.testing.expect(pickInertLine(false, 0.2) == null);
}

test "expert stream span adapter derives fused first middle and last slices" {
    const t = std.testing;
    const layout = TensorLayout{ .data_offset = 4096, .tensor_offset = 8192, .tensor_bytes = 300, .experts = 3 };
    try t.expectEqual(Span{ .offset = 12288, .len = 100 }, try layout.expertSpan(0));
    try t.expectEqual(Span{ .offset = 12388, .len = 100 }, try layout.expertSpan(1));
    try t.expectEqual(Span{ .offset = 12488, .len = 100 }, try layout.expertSpan(2));
    try t.expectError(error.ExpertOutOfRange, layout.expertSpan(3));
}

fn markResolvedReady(cache: *GroupCache, resolution: *const GroupResolution) void {
    for (resolution.bindings) |binding| {
        if (binding.hit) continue;
        if (binding.slot) |slot| cache.markReady(slot);
    }
}

test "expert stream group exact LRU matches replay counts" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 2, 4);
    defer cache.deinit();

    var r1 = try cache.resolve(t.allocator, &.{ 0, 1 });
    defer r1.deinit(t.allocator);
    markResolvedReady(&cache, &r1);
    try t.expectEqual(@as(usize, 0), r1.hits);
    try t.expectEqual(@as(usize, 2), r1.misses);
    try t.expectEqual(@as(usize, 0), r1.declined);

    var r2 = try cache.resolve(t.allocator, &.{ 0, 2 });
    defer r2.deinit(t.allocator);
    markResolvedReady(&cache, &r2);
    try t.expectEqual(@as(usize, 1), r2.hits);
    try t.expectEqual(@as(usize, 1), r2.misses);
    try t.expectEqual(@as(usize, 0), r2.declined);

    var r3 = try cache.resolve(t.allocator, &.{ 1, 0, 2 });
    defer r3.deinit(t.allocator);
    try t.expectEqual(@as(usize, 2), r3.hits);
    try t.expectEqual(@as(usize, 1), r3.misses);
    try t.expectEqual(@as(usize, 1), r3.declined);
    try t.expect(r3.workspace);
    try t.expectEqualSlices(u16, &.{ 1, 0, 2 }, r3.union_ids);
    try t.expectEqualSlices(u16, &.{ 0, 1, 2 }, r3.remapped);
}

test "expert stream union orders experts by last occurrence and remaps rows" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 4, 8);
    defer cache.deinit();
    var result = try cache.resolve(t.allocator, &.{ 1, 2, 1, 3, 2 });
    defer result.deinit(t.allocator);
    markResolvedReady(&cache, &result);
    try t.expectEqualSlices(u16, &.{ 1, 3, 2 }, result.union_ids);
    try t.expectEqualSlices(u16, &.{ 0, 2, 0, 1, 2 }, result.remapped);
    try t.expect(!result.workspace);

    var reordered = try cache.resolve(t.allocator, &.{ 1, 2, 3 });
    defer reordered.deinit(t.allocator);
    try t.expectEqualSlices(u16, &.{ 1, 2, 3 }, reordered.union_ids);
    try t.expectEqualSlices(u16, &.{ 0, 1, 2 }, reordered.remapped);
    try t.expectEqual(@as(usize, 3), reordered.hits);
}

test "expert stream cache plan uses decimal gigabytes and reserves full workspace" {
    const t = std.testing;
    const p = try cachePlanBytes(60_000_000_000, 48, 512, try expertBytes(1280, 2560, 640), .{});
    try t.expectEqual(@as(u16, 127), p.slots_per_layer);
    try t.expectEqual(@as(u64, 9_830_400), p.expert_bytes);
    try t.expectEqual(@as(u64, 48 * 127 * 9_830_400), p.cache_bytes);
    try t.expectEqual(@as(u64, 512 * 9_830_400), p.workspace_bytes);
    try t.expectEqual(@as(u64, 8 * 64 * 1024 * 1024), p.bounce_bytes);
}

test "expert stream MXFP4 byte plan and dense prefix use absolute layers" {
    const t = std.testing;
    const geometry = Geometry{
        .layers = 48,
        .experts = 256,
        .hidden = 4096,
        .intermediate = 2048,
        .first_moe_layer = 1,
    };
    try t.expectEqual(@as(u16, 47), moeLayerCount(geometry));
    try t.expectEqual(@as(u64, 13_369_344), try mxfp4ExpertBytes(4096, 2048));
    const plan = try cachePlanBytesForGeometry(60_000_000_000, geometry, try mxfp4ExpertBytes(4096, 2048));
    try t.expectEqual(@as(u16, 95), plan.slots_per_layer);
    try t.expectEqual(@as(u64, 47 * 95 * 13_369_344), plan.cache_bytes);
    try t.expectError(error.InvalidExpertGeometry, mxfp4ExpertBytes(4096, 2050));
    try t.expectError(error.ExpertCacheTooSmall, cachePlanBytesForGeometry(47 * 13_369_344 - 1, geometry, 13_369_344));
}

test "expert stream rate-grouped pools stay within the layer's bill and pin a group that cannot afford its share at one slot" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{ .count = 3 };
    groups.experts[0..3].* = .{ 1, 40, 200 };
    groups.n[0] = .{ 48, 48, 48 };
    groups.n[1] = .{ 32, 32, 40 };
    groups.n[2] = .{ 24, 24, 24 };
    var layer: GroupedLayer = .{ .groups = groups, .hidden = 2560, .inter = 640 };
    var all: u64 = 0;
    var minimum: u64 = 0;
    for (0..3) |g| {
        all += @as(u64, groups.experts[g]) * layer.expertBytes(g);
        minimum += layer.expertBytes(g);
    }
    const average = (all + 240) / 241;

    for ([_]u64{ 16, 40, 120, 240 }) |slots| {
        try layer.sizePools(slots * average);
        var held: u64 = 0;
        for (0..3) |g| {
            try t.expect(layer.slots[g] >= 1 and layer.slots[g] <= groups.experts[g]);
            held += @as(u64, layer.slots[g]) * layer.expertBytes(g);
        }
        try t.expect(held <= slots * average);
    }
    try layer.sizePools(241 * average);
    try t.expectEqualSlices(u32, &.{ 1, 40, 200 }, layer.slots[0..3]);

    try layer.sizePools(minimum);
    try t.expectEqualSlices(u32, &.{ 1, 1, 1 }, layer.slots[0..3]);
    try t.expectError(error.ExpertCacheTooSmall, layer.sizePools(minimum - 1));
}

test "expert stream a drop counts its experts out of the plan: workspace, slot cap and the ledger" {
    const t = std.testing;
    const per = try expertBytes(1280, 2560, 640);
    const full = try cachePlanBytes(1 << 40, 48, 512, per, .{});
    const cut = try cachePlanBytesForGeometry(1 << 40, .{ .layers = 48, .experts = 512, .hidden = 2560, .intermediate = 640, .drop_n = 16 }, per);
    try t.expectEqual(@as(u16, 512), full.slots_per_layer);
    try t.expectEqual(@as(u16, 496), cut.slots_per_layer);
    try t.expectEqual(full.workspace_bytes - 16 * per, cut.workspace_bytes);
    const GiB: u64 = 1 << 30;
    const a = try budgetLedger(100 * GiB, 9_900_000_000, 0, 0, 48, 512, 10, per, BOUNCE_BYTES, .{});
    const b = try budgetLedger(100 * GiB, 9_900_000_000, 0, 0, 48, 496, 10, per, BOUNCE_BYTES, .{});
    try t.expectEqual(a.workspace_bytes - 16 * per, b.workspace_bytes);
    try t.expect(b.slots_per_layer >= a.slots_per_layer);
}

test "expert stream rate-grouped pools and the union hold the kept experts of each group only" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{ .count = 3 };
    groups.experts[0..3].* = .{ 3, 30, 100 };
    groups.dropped[0..3].* = .{ 0, 10, 6 };
    groups.n[0] = .{ 48, 48, 48 };
    groups.n[1] = .{ 32, 32, 40 };
    groups.n[2] = .{ 24, 24, 24 };
    groups.base[0..3].* = .{ 0, 3, 33 };
    var layer = try GroupedLayer.init(t.allocator, groups, 2560, 640, 1 << 40, false, false);
    defer layer.deinitCaches();
    // A bill that holds everything caps every pool at its kept experts, never its stored ones.
    try t.expectEqualSlices(u32, &.{ 3, 20, 94 }, layer.slots[0..3]);
    try t.expectEqualSlices(u32, &.{ 0, 3, 23 }, layer.union_base[0..3]);
    var pools: [quant.rate_group_limit]rate_groups_pool = undefined;
    const union_pools = layer.pools(true, &pools);
    try t.expectEqual(@as(u32, 3), union_pools[0].slots);
    try t.expectEqual(@as(u32, 20), union_pools[1].slots);
    try t.expectEqual(@as(u32, 94), union_pools[2].slots);
    var undropped = groups;
    undropped.dropped = @splat(0);
    var whole: GroupedLayer = .{ .groups = undropped, .hidden = 2560, .inter = 640 };
    var kept_elems: u64 = 0;
    var whole_elems: u64 = 0;
    for (0..3) |g| {
        kept_elems += @as(u64, groups.keptOf(g)) * layer.trellisBytes(g, 0);
        whole_elems += @as(u64, groups.experts[g]) * whole.trellisBytes(g, 0);
    }
    try t.expect(kept_elems < whole_elems);
    try t.expectEqual(@as(u64, kept_elems), layer.union_off[2][0] + @as(u64, groups.keptOf(2)) * layer.trellisBytes(2, 0));
    // A tight bill splits by kept bytes and still pins a group at one slot.
    var min_bill: u64 = 0;
    for (0..3) |g| min_bill += layer.expertBytes(g);
    try layer.sizePools(min_bill);
    try t.expectEqualSlices(u32, &.{ 1, 1, 1 }, layer.slots[0..3]);
}

test "expert stream: a rate-grouped load makes its union workspace only where the served shape bills one" {
    const t = std.testing;
    const within: Geometry = .{ .layers = 2, .experts = 8, .hidden = 64, .intermediate = 32, .union_within_cache = true };
    var wide = within;
    wide.union_within_cache = false;
    const grouped: quant.StoreShape = .{ .union_sets = 1 };
    for ([_]Geometry{ within, wide }) |g| for ([_]bool{ false, true }) |resident| {
        // A workspace the bill prices none of is never made at the load.
        if (servedShape(g, grouped).union_sets == 0) try t.expect(!makesGroupedUnion(g, resident));
    };
    // Hy4's streamed STQ load routes within its pools: no workspace, where one of every kept expert used to be made unbilled.
    try t.expect(!makesGroupedUnion(within, false));
    try t.expect(makesGroupedUnion(wide, false));
    try t.expect(!makesGroupedUnion(wide, true));
}

test "exl3 expert bytes bill the pack's own halfwords per tile" {
    const t = std.testing;
    const h: u64 = 2560;
    const i: u64 = 640;
    for ([_]u32{ 16, 24, 32, 36, 40, 48, 64, 80, 104, 128 }) |n| {
        const b = try exl3ExpertBytes(.{ .layers = 48, .experts = 512, .hidden = h, .intermediate = i, .exl3_n = n });
        const tile: u64 = n;
        const gate_up = (h / 16) * (i / 16) * tile * 2 + h * 2 + i * 2;
        const down = (i / 16) * (h / 16) * tile * 2 + i * 2 + h * 2;
        try t.expectEqual(gate_up * 2 + down, b);
    }
    try t.expectError(error.InvalidExpertGeometry, exl3ExpertBytes(.{ .layers = 48, .experts = 512, .hidden = h, .intermediate = i, .exl3_n = 41 }));
}

test "exl3 expert bytes at the MiMo K2.5 geometry size the resident admission" {
    const t = std.testing;
    const geometry: Geometry = .{
        .layers = 48,
        .experts = 256,
        .hidden = 4096,
        .intermediate = 2048,
        .first_moe_layer = 1,
        .exl3_n = 40,
    };
    const per_expert = try exl3ExpertBytes(geometry);
    try t.expectEqual(@as(u64, 7_901_184), per_expert);
    const routed_layers: u64 = geometry.layers - geometry.first_moe_layer;
    try t.expectEqual(@as(u64, 95_067_045_888), per_expert * geometry.experts * routed_layers);
}

test "expert stream refuses MTP by name, at load and at request parse" {
    const t = std.testing;
    try t.expect(mtpRefusal(false, true, false) == null);
    try t.expect(mtpRefusal(true, false, false) == null);
    try t.expect(mtpRefusal(false, false, false) == null);
    try t.expect(mtpRefusal(true, true, true) == null);
    const why = mtpRefusal(true, true, false) orelse return error.TestExpectedRefusal;
    try t.expect(std.mem.indexOf(u8, why, "expert streaming") != null);
}

test "a capable checkpoint streams only when it must or when a budget was asked for" {
    const t = std.testing;
    try t.expect(!expertStreamingEngaged(false, false, 0));
    try t.expect(!expertStreamingEngaged(false, true, 60 << 30));
    // The dense HF checkpoint cannot load resident: it streams with no budget.
    try t.expect(expertStreamingEngaged(true, true, 0));
    // A quantized pack with no budget loads resident.
    try t.expect(!expertStreamingEngaged(true, false, 0));
    try t.expect(expertStreamingEngaged(true, false, 50 << 30));
}

test "expert stream ssd budget ledger derives the cache and refuses by name" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const expert_bytes: u64 = 9_830_400;
    const bounce: u64 = 8 * 64 * 1024 * 1024;
    const trunk: u64 = 9_900_000_000;

    const led = try budgetLedger(100 * GiB, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, .{});
    try t.expectEqual(@as(u64, 512 * expert_bytes), led.workspace_bytes);
    try t.expectEqual(@as(u64, 10 * expert_bytes), led.selected_bytes);
    try t.expectEqual(@as(u64, 0), led.mtp_bytes);
    try t.expectEqual(trunk, led.trunk_bytes);
    try t.expectEqual(bounce, led.bounce_bytes);
    try t.expectEqual(@as(u16, 194), led.slots_per_layer);
    try t.expectEqual(@as(u64, 194) * 48 * expert_bytes, led.cache_bytes);

    const with_mtp = try budgetLedger(100 * GiB, trunk, 5_200_000_000, 0, 48, 512, 10, expert_bytes, bounce, .{});
    try t.expectEqual(@as(u16, 183), with_mtp.slots_per_layer);

    // The vision tower and its encode reserve come out of the budget before the expert slots.
    const with_vision = try budgetLedger(100 * GiB, trunk, 0, 5_200_000_000, 48, 512, 10, expert_bytes, bounce, .{});
    try t.expectEqual(@as(u64, 5_200_000_000), with_vision.vision_bytes);
    try t.expectEqual(@as(u16, 183), with_vision.slots_per_layer);

    try t.expectError(error.SsdBudgetBelowResident, budgetLedger(14 * GiB, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, .{}));
    const fixed = trunk + 512 * expert_bytes + 10 * expert_bytes + bounce;
    const per_slot = 48 * expert_bytes;
    try t.expectError(error.SsdBudgetBelowResident, budgetLedger(fixed + 2 * per_slot - 1, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, .{}));
    const two = try budgetLedger(fixed + 2 * per_slot, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, .{});
    try t.expectEqual(@as(u16, 2), two.slots_per_layer);
    try t.expectError(error.SsdBudgetBelowResident, budgetLedger(fixed + 2 * per_slot, trunk, 0, 1, 48, 512, 10, expert_bytes, bounce, .{}));
}

test "expert stream: a budget that holds every routed expert beside the trunk serves them resident, with no union, selected slab or bounce" {
    const t = std.testing;
    const expert_bytes: u64 = 9_000_000;
    const trunk: u64 = 5_000_000_000;
    const mtp: u64 = 4_000_000_000;
    const shape: quant.StoreShape = .{ .layer_floor_bytes = 30_000_000, .union_meta_bytes = 40 * 384 * 32, .all_bytes = 119_000_000_000 };
    const led = try budgetLedger(trunk + mtp + shape.all_bytes, trunk, mtp, 0, 40, 384, 6, expert_bytes, BOUNCE_BYTES, shape);
    try t.expect(led.resident);
    try t.expectEqual(shape.all_bytes, led.cache_bytes);
    try t.expectEqual(@as(u16, 384), led.slots_per_layer);
    try t.expectEqual(@as(u64, 0), led.workspace_bytes + led.selected_bytes + led.bounce_bytes);
    // A byte short streams: the cache is cut from what the union, selected slab and bounce leave.
    const short = try budgetLedger(trunk + mtp + shape.all_bytes - 1, trunk, mtp, 0, 40, 384, 6, expert_bytes, BOUNCE_BYTES, shape);
    try t.expect(!short.resident);
    try t.expect(short.workspace_bytes > 0 and short.cache_bytes < shape.all_bytes);
    // A store with any uniform layer names no resident size and always streams.
    try t.expect(!(try budgetLedger(500 * (1 << 30), trunk, mtp, 0, 40, 384, 6, expert_bytes, BOUNCE_BYTES, .{ .layer_floor_bytes = 30_000_000 })).resident);

    const plan = try cachePlanBytes(led.cache_bytes, 40, 384, expert_bytes, shape);
    try t.expect(plan.resident);
    try t.expectEqual(shape.all_bytes, plan.cache_bytes);
    try t.expectEqual(@as(u64, 0), plan.workspace_bytes + plan.bounce_bytes);
    try t.expect(!(try cachePlanBytes(short.cache_bytes, 40, 384, expert_bytes, shape)).resident);
}

test "expert stream ssd budget ledger refuses a grouped store below one expert of every rate group" {
    const t = std.testing;
    const expert_bytes: u64 = 1_380_000;
    const bounce: u64 = BOUNCE_BYTES;
    const trunk: u64 = 5_250_000_000;
    // 13 rate groups, each expert wider than the mean: the layer's floor is 17.96 MB, 14 billed slots.
    const shape: quant.StoreShape = .{ .layer_floor_bytes = 17_960_000, .union_sets = 1 };
    const fixed = trunk + 512 * expert_bytes + 10 * expert_bytes + bounce;
    const per_slot = 48 * expert_bytes;
    try t.expectError(error.SsdBudgetBelowResident, budgetLedger(fixed + 13 * per_slot, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, shape));
    const at_floor = try budgetLedger(fixed + 14 * per_slot, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, shape);
    try t.expectEqual(@as(u16, 14), at_floor.slots_per_layer);
    // A uniform store has no floor beyond its two slots.
    const uniform = try budgetLedger(fixed + 13 * per_slot, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, .{});
    try t.expectEqual(@as(u16, 13), uniform.slots_per_layer);
}

test "expert stream ssd budget ledger bills the MLX pool beside the fixed terms and the cache gives it up" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const expert_bytes: u64 = 9_830_400;
    const trunk: u64 = 9_900_000_000;
    const none = try budgetLedger(100 * GiB, trunk, 0, 0, 48, 512, 10, expert_bytes, BOUNCE_BYTES, .{});
    const pooled = try budgetLedger(100 * GiB, trunk, 0, 0, 48, 512, 10, expert_bytes, BOUNCE_BYTES, .{ .pool_bytes = 6 * GiB });
    try t.expectEqual(@as(u64, 0), none.pool_bytes);
    try t.expectEqual(6 * GiB, pooled.pool_bytes);
    try t.expect(pooled.slots_per_layer < none.slots_per_layer);
    // The planned total never passes the budget, and one more slot would.
    const fixed = trunk + pooled.workspace_bytes + pooled.selected_bytes + BOUNCE_BYTES + pooled.pool_bytes;
    try t.expect(fixed + pooled.cache_bytes <= 100 * GiB);
    try t.expect(fixed + pooled.cache_bytes + 48 * expert_bytes > 100 * GiB);
    // A budget the pool alone tips under two slots a layer is refused.
    const floor = fixed + 2 * 48 * expert_bytes;
    try t.expectError(error.SsdBudgetBelowResident, budgetLedger(floor - 1, trunk, 0, 0, 48, 512, 10, expert_bytes, BOUNCE_BYTES, .{ .pool_bytes = 6 * GiB }));
}

test "expert stream ssd budget ledger bills the kept scales beside the cache, and a resident store bills none" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    const expert_bytes: u64 = 9_830_400;
    const trunk: u64 = 9_900_000_000;
    const kept: u64 = 700_000_000;
    const none = try budgetLedger(100 * GiB, trunk, 0, 0, 40, 384, 6, expert_bytes, BOUNCE_BYTES, .{});
    const keeps = try budgetLedger(100 * GiB, trunk, 0, 0, 40, 384, 6, expert_bytes, BOUNCE_BYTES, .{ .kept_bytes = kept });
    try t.expectEqual(@as(u64, 0), none.kept_bytes);
    try t.expectEqual(kept, keeps.kept_bytes);
    try t.expect(keeps.slots_per_layer < none.slots_per_layer);
    const fixed = trunk + keeps.workspace_bytes + keeps.selected_bytes + BOUNCE_BYTES + kept;
    try t.expect(fixed + keeps.cache_bytes <= 100 * GiB);
    try t.expect(fixed + keeps.cache_bytes + 40 * expert_bytes > 100 * GiB);
    // Nothing is read on a route of a resident store, so nothing is kept.
    const shape: quant.StoreShape = .{ .all_bytes = 100_000_000_000, .kept_bytes = kept };
    const resident = try budgetLedger(trunk + shape.all_bytes, trunk, 0, 0, 40, 384, 6, 9_000_000, BOUNCE_BYTES, shape);
    try t.expect(resident.resident);
    try t.expectEqual(@as(u64, 0), resident.kept_bytes);
}

test "expert stream: a resident store still bills the pool, and a budget short by it streams" {
    const t = std.testing;
    const trunk: u64 = 5_000_000_000;
    const shape: quant.StoreShape = .{ .all_bytes = 100_000_000_000, .pool_bytes = 2_000_000_000 };
    const exact = try budgetLedger(trunk + shape.all_bytes + shape.pool_bytes, trunk, 0, 0, 40, 384, 6, 9_000_000, BOUNCE_BYTES, shape);
    try t.expect(exact.resident);
    try t.expectEqual(shape.pool_bytes, exact.pool_bytes);
    const short = try budgetLedger(trunk + shape.all_bytes + shape.pool_bytes - 1, trunk, 0, 0, 40, 384, 6, 9_000_000, BOUNCE_BYTES, shape);
    try t.expect(!short.resident);
}

test "expert stream ssd budget ledger bills each union workspace set" {
    const t = std.testing;
    const expert_bytes: u64 = 9_830_400;
    const one = try budgetLedger(100 << 30, 0, 0, 0, 48, 512, 10, expert_bytes, BOUNCE_BYTES, .{});
    const two = try budgetLedger(100 << 30, 0, 0, 0, 48, 512, 10, expert_bytes, BOUNCE_BYTES, .{ .union_sets = 2, .union_meta_bytes = 1000 });
    try t.expectEqual(2 * one.workspace_bytes + 1000, two.workspace_bytes);
}

test "expert stream prefill peak bill covers a 501 expert union and k127 cache layer" {
    const t = std.testing;
    const p = try cachePlanBytes(60_000_000_000, 48, 512, try expertBytes(1280, 2560, 640), .{});
    const peak = fillPeakBytes(p.expert_bytes, 501, p.slots_per_layer, p.bounce_bytes);
    try t.expectEqual(@as(u64, 127 * 9_830_400), p.layer_bytes);
    try t.expect(p.prefill_peak_bytes >= peak);
}

test "expert store maps fused safetensors spans and reads identical bytes" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const header = "{\"model.language_model.layers.0.mlp.experts.gate_up_proj\":{\"dtype\":\"BF16\",\"shape\":[3,2,2],\"data_offsets\":[0,24]},\"model.language_model.layers.0.mlp.experts.down_proj\":{\"dtype\":\"BF16\",\"shape\":[3,2,1],\"data_offsets\":[24,36]}}";
    const file_bytes = try t.allocator.alloc(u8, 8 + header.len + 36);
    defer t.allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    for (file_bytes[8 + header.len ..], 0..) |*b, i| b.* = @intCast(i);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = file_bytes });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"model.language_model.layers.0.mlp.experts.gate_up_proj\":\"model-00001-of-00001.safetensors\",\"model.language_model.layers.0.mlp.experts.down_proj\":\"model-00001-of-00001.safetensors\"}}",
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    var store = try ExpertStore.open(t.allocator, path_buf[0..path_len], .{ .layers = 1, .experts = 3, .hidden = 2, .intermediate = 1 });
    defer store.deinit();
    const data_offset: u64 = 8 + header.len;
    try t.expectEqual(SourceSpan{ .file = 0, .offset = data_offset, .len = 8 }, store.span(0, 0, .gate_up));
    try t.expectEqual(SourceSpan{ .file = 0, .offset = data_offset + 16, .len = 8 }, store.span(0, 2, .gate_up));
    try t.expectEqual(SourceSpan{ .file = 0, .offset = data_offset + 24 + 8, .len = 4 }, store.span(0, 2, .down));
    var got: [12]u8 = undefined;
    try store.readExpert(0, 1, &got);
    try t.expectEqualSlices(u8, file_bytes[8 + header.len + 8 .. 8 + header.len + 16], got[0..8]);
    try t.expectEqualSlices(u8, file_bytes[8 + header.len + 28 .. 8 + header.len + 32], got[8..12]);
}

test "bf16 ngram store gathers rows across safetensors shards" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const key0 = "model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_0.weight";
    const key1 = "model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_1.weight";
    const header = try std.fmt.allocPrint(t.allocator, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[8,16]}}}}", .{ key0, key1 });
    defer t.allocator.free(header);
    const file_bytes = try t.allocator.alloc(u8, 8 + header.len + 16);
    defer t.allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    const values = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100 };
    @memcpy(file_bytes[8 + header.len ..], std.mem.sliceAsBytes(&values));
    try tmp.dir.writeFile(io, .{ .sub_path = "table.safetensors", .data = file_bytes });
    const index = try std.fmt.allocPrint(t.allocator, "{{\"weight_map\":{{\"{s}\":\"table.safetensors\",\"{s}\":\"table.safetensors\"}}}}", .{ key0, key1 });
    defer t.allocator.free(index);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    var store = try Bf16NgramStore.open(t.allocator, path_buf[0..path_len]);
    defer store.deinit();
    try t.expectEqual(@as(u64, 4), store.rows);
    try t.expectEqual(@as(u32, 2), store.dim);
    var out: [4]f32 = undefined;
    try store.gather(&.{ 0, 3 }, &out);
    try t.expectEqualSlices(f32, &.{ 1.0, 2.0, 7.0, 8.0 }, &out);
}

test "expert stream slab operand preserves direct gather output" {
    try mlx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const gate_key = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    const down_key = "model.language_model.layers.0.mlp.experts.down_proj";
    const header = try std.fmt.allocPrint(t.allocator, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2,2],\"data_offsets\":[0,16]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[2,2,1],\"data_offsets\":[16,24]}}}}", .{ gate_key, down_key });
    defer t.allocator.free(header);
    const file_bytes = try t.allocator.alloc(u8, 8 + header.len + 24);
    defer t.allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8 .. 8 + header.len], header);
    const weights = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0x4100, 0x4110, 0x4120, 0x4130, 0x40a0, 0x40c0, 0x4140, 0x4150 };
    @memcpy(file_bytes[8 + header.len ..], std.mem.sliceAsBytes(&weights));
    try tmp.dir.writeFile(io, .{ .sub_path = "experts.safetensors", .data = file_bytes });
    const index = try std.fmt.allocPrint(t.allocator, "{{\"weight_map\":{{\"{s}\":\"experts.safetensors\",\"{s}\":\"experts.safetensors\"}}}}", .{ gate_key, down_key });
    defer t.allocator.free(index);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path_buf);
    const s = mlx.gpuStream();
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], .{ .layers = 1, .experts = 2, .hidden = 2, .intermediate = 1 }, 12, s, .{ .bounce_size = 1 << 20 });
    defer engine.deinit();
    {
        var prepared = try engine.prepareHost(0, &.{0});
        defer prepared.deinit();
        const x_data = [_]u16{ 0x3f80, 0x3f80 };
        const x = mlx.mlx_array_new_data(&x_data, &[_]c_int{ 1, 1, 1, 1, 2 }, 5, .bfloat16);
        defer _ = mlx.mlx_array_free(x);
        const ids_data = [_]u32{0};
        const ids = mlx.mlx_array_new_data(&ids_data, &[_]c_int{ 1, 1, 1 }, 3, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        const no_idx = mlx.mlx_array{ .ctx = null };
        var streamed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(streamed);
        try mlx.check(mlx.mlx_gather_mm(&streamed, x, prepared.gate, no_idx, ids, false, s));
        const direct_raw = mlx.mlx_array_new_data(std.mem.sliceAsBytes(weights[0..2]).ptr, &[_]c_int{ 1, 1, 2 }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(direct_raw);
        var direct_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(direct_w);
        try mlx.check(mlx.mlx_transpose_axes(&direct_w, direct_raw, &[_]c_int{ 0, 2, 1 }, 3, s));
        var direct = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(direct);
        try mlx.check(mlx.mlx_gather_mm(&direct, x, direct_w, no_idx, ids, false, s));
        try mlx.check(mlx.mlx_array_eval(streamed));
        try mlx.check(mlx.mlx_array_eval(direct));
        const direct_bytes = mlx.mlx_array_size(direct) * @sizeOf(u16);
        const streamed_bytes = mlx.mlx_array_size(streamed) * @sizeOf(u16);
        try t.expectEqual(direct_bytes, streamed_bytes);
        try t.expectEqualSlices(u8, @as([*]const u8, @ptrCast(mlx.mlx_array_data_bfloat16(direct).?))[0..direct_bytes], @as([*]const u8, @ptrCast(mlx.mlx_array_data_bfloat16(streamed).?))[0..streamed_bytes]);
    }
    var workspace = try engine.prepareHost(0, &.{ 0, 1 });
    defer workspace.deinit();
    try t.expect(workspace.workspace);
    try t.expectEqualSlices(u16, &.{ 0, 1 }, workspace.remapped);
    var workspace_gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(workspace_gate);
    try mlx.check(mlx.mlx_contiguous(&workspace_gate, workspace.gate, false, s));
    try mlx.check(mlx.mlx_array_eval(workspace_gate));
    try t.expectEqualSlices(u16, &.{ 0x3f80, 0x4000, 0x4100, 0x4110 }, mlx.mlx_array_data_bfloat16(workspace_gate).?[0..4]);
}

test "real qwen expert store spans and source bytes are exact" {
    const t = std.testing;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try @import("test_models.zig").packPath(&path_buf, "Qwen/Qwen3.8-Flash-Next");
    var dir = std.Io.Dir.openDirAbsolute(t.io, path, .{}) catch return error.SkipZigTest;
    dir.close(t.io);
    var store = try ExpertStore.open(t.allocator, path, .{ .layers = 48, .experts = 512, .hidden = 2560, .intermediate = 640 });
    defer store.deinit();
    const gate_first = store.span(2, 0, .gate_up);
    const gate_last = store.span(2, 511, .gate_up);
    const down_first = store.span(2, 0, .down);
    const down_last = store.span(2, 511, .down);
    try t.expectEqual(@as(u64, 6_553_600), gate_first.len);
    try t.expectEqual(@as(u64, 3_276_800), down_first.len);
    try t.expectEqual(@as(u64, 511 * 6_553_600), gate_last.offset - gate_first.offset);
    try t.expectEqual(@as(u64, 511 * 3_276_800), down_last.offset - down_first.offset);
    const combined = try t.allocator.alloc(u8, 9_830_400);
    defer t.allocator.free(combined);
    const direct = try t.allocator.alloc(u8, 9_830_400);
    defer t.allocator.free(direct);
    try store.readExpert(2, 17, combined);
    const gate = store.span(2, 17, .gate_up);
    const down = store.span(2, 17, .down);
    try readExact(store.files[gate.file].fd, direct[0..@intCast(gate.len)], gate.offset);
    try readExact(store.files[down.file].fd, direct[@intCast(gate.len)..], down.offset);
    try t.expectEqualSlices(u8, direct, combined);
}

pub fn writeTinyExpertCheckpoint(allocator: std.mem.Allocator, dir: std.Io.Dir, experts: u16, hidden: u32, inter: u32) ![]u8 {
    const io = std.testing.io;
    const gate_key = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    const down_key = "model.language_model.layers.0.mlp.experts.down_proj";
    const gate_bytes: usize = @as(usize, experts) * 2 * inter * hidden * 2;
    const down_bytes: usize = @as(usize, experts) * hidden * inter * 2;
    const header = try std.fmt.allocPrint(
        allocator,
        "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{ gate_key, experts, 2 * inter, hidden, gate_bytes, down_key, experts, hidden, inter, gate_bytes, gate_bytes + down_bytes },
    );
    defer allocator.free(header);
    const file_bytes = try allocator.alloc(u8, 8 + header.len + gate_bytes + down_bytes);
    errdefer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.len, .little);
    @memcpy(file_bytes[8..][0..header.len], header);
    const payload = file_bytes[8 + header.len ..];
    var i: usize = 0;
    while (i + 1 < payload.len) : (i += 2) {
        const mixed = (@as(u64, i / 2) +% 1) *% 0x9E3779B97F4A7C15;
        const sign: u16 = @intCast((mixed >> 40) & 1);
        const bits: u16 = (sign << 15) | (0x3e00 +% @as(u16, @intCast((mixed >> 53) % 0x0200)));
        std.mem.writeInt(u16, payload[i..][0..2], bits, .little);
    }
    try dir.writeFile(io, .{ .sub_path = "experts.safetensors", .data = file_bytes });
    const index = try std.fmt.allocPrint(
        allocator,
        "{{\"weight_map\":{{\"{s}\":\"experts.safetensors\",\"{s}\":\"experts.safetensors\"}}}}",
        .{ gate_key, down_key },
    );
    defer allocator.free(index);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    return file_bytes;
}

fn writeTinyExpertCheckpointLayers(allocator: std.mem.Allocator, dir: std.Io.Dir, layers: u16, experts: u16, hidden: u32, inter: u32) ![]u8 {
    const io = std.testing.io;
    if (layers == 0 or experts == 0 or hidden == 0 or inter == 0) return error.InvalidTestGeometry;
    const gate_bytes = @as(usize, experts) * 2 * @as(usize, inter) * @as(usize, hidden) * 2;
    const down_bytes = @as(usize, experts) * @as(usize, hidden) * @as(usize, inter) * 2;
    const per_layer = gate_bytes + down_bytes;

    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    try header.append(allocator, '{');
    for (0..layers) |layer_usize| {
        if (layer_usize != 0) try header.append(allocator, ',');
        const layer = @as(u16, @intCast(layer_usize));
        const layer_offset = layer_usize * per_layer;
        const piece = try std.fmt.allocPrint(
            allocator,
            "\"model.language_model.layers.{d}.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}},\"model.language_model.layers.{d}.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}",
            .{
                layer,
                experts,
                2 * inter,
                hidden,
                layer_offset,
                layer_offset + gate_bytes,
                layer,
                experts,
                hidden,
                inter,
                layer_offset + gate_bytes,
                layer_offset + per_layer,
            },
        );
        defer allocator.free(piece);
        try header.appendSlice(allocator, piece);
    }
    try header.append(allocator, '}');

    const payload_bytes = @as(usize, layers) * per_layer;
    const file_bytes = try allocator.alloc(u8, 8 + header.items.len + payload_bytes);
    errdefer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.items.len, .little);
    @memcpy(file_bytes[8..][0..header.items.len], header.items);
    for (file_bytes[8 + header.items.len ..], 0..) |*b, i| b.* = @intCast(i % 251);
    try dir.writeFile(io, .{ .sub_path = "experts.safetensors", .data = file_bytes });

    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(allocator);
    try index.appendSlice(allocator, "{\"weight_map\":{");
    for (0..layers) |layer_usize| {
        if (layer_usize != 0) try index.append(allocator, ',');
        const layer = @as(u16, @intCast(layer_usize));
        const piece = try std.fmt.allocPrint(
            allocator,
            "\"model.language_model.layers.{d}.mlp.experts.gate_up_proj\":\"experts.safetensors\",\"model.language_model.layers.{d}.mlp.experts.down_proj\":\"experts.safetensors\"",
            .{ layer, layer },
        );
        defer allocator.free(piece);
        try index.appendSlice(allocator, piece);
    }
    try index.appendSlice(allocator, "}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    return file_bytes;
}

test "expert stream zero copy hit refills nothing and keeps the slab operand" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try writeTinyExpertCheckpoint(t.allocator, tmp.dir, 4, 64, 64);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const path = path_buf[0..path_len];
    const geom = Geometry{ .layers = 1, .experts = 4, .hidden = 64, .intermediate = 64 };
    const s = mlx.gpuStream();
    var zero = try Engine.initWithOptions(t.allocator, path, geom, 2 * 24576, s, .{ .bounce_size = 1 << 20 });
    defer zero.deinit();
    try t.expectEqual(@as(u64, 0), zero.fallback_imports);
    try t.expectEqual(@as(u64, 2 * @as(u64, geom.layers) + 2), zero.slab_imports);

    var first = try zero.prepareHost(0, &.{1});
    const slot = first.remapped[0];
    try t.expect(slot < 2);
    const slab_ptr = zero.cacheSlotBytes(0, slot, .gate_up).ptr;
    first.deinit();
    try t.expectEqual(@as(u64, 1), zero.fill_experts_total);
    try t.expect(zero.slotReady(0, slot));

    var second = try zero.prepareHost(0, &.{1});
    defer second.deinit();
    try t.expectEqual(@as(u64, 1), zero.fill_experts_total);
    try t.expectEqual(slot, second.remapped[0]);
    try t.expectEqual(slab_ptr, zero.cacheSlotBytes(0, slot, .gate_up).ptr);

    const gate_span = zero.store.span(0, 1, .gate_up);
    try t.expectEqualSlices(u8, raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], zero.cacheSlotBytes(0, slot, .gate_up));
    const down_span = zero.store.span(0, 1, .down);
    try t.expectEqualSlices(u8, raw[@intCast(down_span.offset)..][0..@intCast(down_span.len)], zero.cacheSlotBytes(0, slot, .down));
    try t.expectEqual(@as(u64, 0), slab_release_timeouts.load(.monotonic));
}

const TinyEngine = struct {
    tmp: std.testing.TmpDir,
    raw: []u8,
    engine: Engine,

    fn open(slots: u16, experts: u16) !TinyEngine {
        const t = std.testing;
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const raw = try writeTinyExpertCheckpoint(t.allocator, tmp.dir, experts, 64, 64);
        errdefer t.allocator.free(raw);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try tmp.dir.realPath(t.io, &path_buf);
        const geom = Geometry{ .layers = 1, .experts = experts, .hidden = 64, .intermediate = 64 };
        const engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], geom, @as(u64, slots) * 24576, mlx.gpuStream(), .{ .io_workers = 2, .bounce_size = 1 << 20 });
        return .{ .tmp = tmp, .raw = raw, .engine = engine };
    }

    fn close(self: *TinyEngine) void {
        self.engine.deinit();
        std.testing.allocator.free(self.raw);
        self.tmp.cleanup();
    }

    fn anyReady(self: *const TinyEngine) bool {
        for (self.engine.layers[0].cache.ready) |flag| {
            if (flag) return true;
        }
        return false;
    }
};

const TinyLayersEngine = struct {
    tmp: std.testing.TmpDir,
    raw: []u8,
    engine: Engine,

    fn open(slots: u16, layers: u16, first_moe_layer: u16, experts: u16) !TinyLayersEngine {
        const t = std.testing;
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const raw = try writeTinyExpertCheckpointLayers(t.allocator, tmp.dir, layers, experts, 64, 64);
        errdefer t.allocator.free(raw);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try tmp.dir.realPath(t.io, &path_buf);
        const geom = Geometry{
            .layers = layers,
            .experts = experts,
            .hidden = 64,
            .intermediate = 64,
            .first_moe_layer = first_moe_layer,
        };
        const requested = @as(u64, slots) * @as(u64, moeLayerCount(geom)) * 24576;
        const engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], geom, requested, mlx.gpuStream(), .{ .io_workers = 2, .bounce_size = 1 << 20 });
        return .{ .tmp = tmp, .raw = raw, .engine = engine };
    }

    fn close(self: *TinyLayersEngine) void {
        self.engine.deinit();
        std.testing.allocator.free(self.raw);
        self.tmp.cleanup();
    }
};

test "the warm line reports the slots it filled: all of them ranked by usage, 80 percent by lowest id" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 262), warmedSlots(262, true));
    try t.expectEqual(@as(u16, 209), warmedSlots(262, false));
    try t.expectEqual(@as(u16, 0), warmedSlots(0, true));
}

test "expert stream warm cache floors 80 percent, including zero and one slot" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 0), warmSlotCount(0));
    try t.expectEqual(@as(u16, 0), warmSlotCount(1));
    try t.expectEqual(@as(u16, 1), warmSlotCount(2));
    try t.expectEqual(@as(u16, 3), warmSlotCount(4));
    try t.expectEqual(@as(u16, 4), warmSlotCount(5));

    var fixture = try TinyEngine.open(1, 4);
    defer fixture.close();
    try t.expectEqual(@as(u16, 0), fixture.engine.warmSlotsPerLayer());
    try fixture.engine.warmCache();
    try t.expectEqual(@as(u64, 0), fixture.engine.fill_experts_total);
    for (fixture.engine.layers[0].cache.ready) |ready| try t.expect(!ready);
}

test "expert stream warm cache fills lowest experts in every active layer and is a hit thereafter" {
    const t = std.testing;
    var fixture = try TinyLayersEngine.open(5, 3, 1, 8);
    defer fixture.close();
    const engine = &fixture.engine;
    try t.expectEqual(@as(u16, 5), engine.plan.slots_per_layer);
    const warm_count = warmSlotCount(engine.plan.slots_per_layer);
    try t.expectEqual(warm_count, engine.warmSlotsPerLayer());
    try t.expectEqual(@as(u16, 4), warm_count);

    engine.layers[1].stats = .{ .groups = 71, .hits = 72, .misses = 73, .fill_bytes = 74, .host_sync_ns = 75, .fill_ns = 76, .compute_ns = 77 };
    try engine.warmCache();
    try t.expectEqual(@as(u64, 8), engine.fill_experts_total);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    try t.expect(!engine.layers[0].active);
    try t.expectEqual(@as(u64, 0), engine.layers[0].cache.tick);
    try t.expectEqual(@as(u64, 71), engine.layers[1].stats.groups);
    try t.expectEqual(@as(u64, 72), engine.layers[1].stats.hits);
    try t.expectEqual(@as(u64, 73), engine.layers[1].stats.misses);
    try t.expectEqual(@as(u64, 74), engine.layers[1].stats.fill_bytes);
    try t.expectEqual(@as(u64, 75), engine.layers[1].stats.host_sync_ns);
    try t.expectEqual(@as(u64, 76), engine.layers[1].stats.fill_ns);
    try t.expectEqual(@as(u64, 77), engine.layers[1].stats.compute_ns);

    for (1..3) |layer_usize| {
        const layer: u16 = @intCast(layer_usize);
        try t.expectEqual(@as(u64, warm_count), engine.layers[layer].cache.tick);
        for (0..warm_count) |expert_usize| {
            const expert: u16 = @intCast(expert_usize);
            const raw_slot = engine.layers[layer].cache.expert_to_slot[expert];
            try t.expect(raw_slot >= 0);
            const slot: u16 = @intCast(raw_slot);
            try t.expect(engine.slotReady(layer, slot));
            for ([_]Component{ .gate_up, .down }) |component| {
                const source = engine.store.span(layer, expert, component);
                const want = fixture.raw[@intCast(source.offset)..][0..@intCast(source.len)];
                try t.expectEqualSlices(u8, want, engine.cacheSlotBytes(layer, slot, component));
            }
        }
        try t.expectEqual(std.math.maxInt(u16), engine.layers[layer].cache.slot_to_expert[4]);
        try t.expect(!engine.layers[layer].cache.ready[4]);
    }

    const fills = engine.fill_experts_total;
    const fill_bytes = engine.fill_bytes_total;
    var hit = try engine.prepareHost(1, &.{ 0, 1, 2, 3 });
    hit.deinit();
    try engine.warmCache();
    try t.expectEqual(fills, engine.fill_experts_total);
    try t.expectEqual(fill_bytes, engine.fill_bytes_total);
}

test "expert stream warm cache leaves an active layer reusable after a fill error" {
    const t = std.testing;
    var fixture = try TinyLayersEngine.open(5, 3, 1, 8);
    defer fixture.close();
    const engine = &fixture.engine;
    const bad_index = (1 * @as(usize, 8) + 0) * 2 + @backingInt(Component.down);
    const good = engine.store.spans[bad_index];
    engine.store.spans[bad_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    try t.expectError(error.FillSpanPastEof, engine.warmCache());
    engine.store.spans[bad_index] = good;

    try t.expectEqual(@as(u64, 0), engine.fill_experts_total);
    for (engine.layers[1].cache.ready) |ready| try t.expect(!ready);
    for (engine.layers[1].cache.expert_to_slot) |slot| try t.expectEqual(@as(i32, -1), slot);

    try engine.warmCache();
    try t.expectEqual(@as(u64, 8), engine.fill_experts_total);
}

test "expert stream a failed component fill leaves no ready slot" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    const down_index = (0 * @as(usize, 4) + 1) * 2 + 1;
    const good = engine.store.spans[down_index];
    engine.store.spans[down_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    try expectError(error.FillSpanPastEof, engine.prepareHost(0, &.{1}));
    try t.expect(!fixture.anyReady());
    try t.expectEqual(@as(i32, -1), engine.layers[0].cache.expert_to_slot[1]);

    engine.store.spans[down_index] = good;
    var recovered = try engine.prepareHost(0, &.{1});
    defer recovered.deinit();
    const slot = recovered.remapped[0];
    try t.expect(engine.slotReady(0, slot));
    try t.expectEqualSlices(u8, fixture.raw[@intCast(good.offset)..][0..@intCast(good.len)], engine.cacheSlotBytes(0, slot, .down));
}

test "expert stream a failed fill never serves the expert whose slot it took" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var warm = try engine.prepareHost(0, &.{ 0, 1 });
    warm.deinit();
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    const victim_slot: u16 = @intCast(engine.layers[0].cache.expert_to_slot[0]);
    try t.expect(engine.slotReady(0, victim_slot));

    const down_index = (0 * @as(usize, 4) + 2) * 2 + 1;
    const good = engine.store.spans[down_index];
    engine.store.spans[down_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    try expectError(error.FillSpanPastEof, engine.prepareHost(0, &.{2}));
    engine.store.spans[down_index] = good;

    try t.expect(!engine.slotReady(0, victim_slot));
    try t.expectEqual(@as(i32, -1), engine.layers[0].cache.expert_to_slot[0]);

    var again = try engine.prepareHost(0, &.{0});
    defer again.deinit();
    try t.expectEqual(@as(u64, 3), engine.fill_experts_total);
    const gate_span = engine.store.span(0, 0, .gate_up);
    try t.expectEqualSlices(u8, fixture.raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], engine.cacheSlotBytes(0, again.remapped[0], .gate_up));
}

test "expert stream never serves a hit from a slab that is still filling" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var warm = try engine.prepareHost(0, &.{1});
    const slot = warm.remapped[0];
    warm.deinit();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);

    engine.layers[0].cache.ready[slot] = false;
    var refilled = try engine.prepareHost(0, &.{1});
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    refilled.deinit();
    engine.drainPendingReaders();

    _ = try engine.layers[0].slabs[0].slab.?.tryBeginFill();
    try expectError(error.SlabFilling, engine.prepareHost(0, &.{2}));
    abortFill(&engine.layers[0].slabs[0]);
}

test "expert stream a failure after the first lease leaves every slab reusable" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    const real = engine.layers[0].slabs[1].slab.?.allocator;
    engine.layers[0].slabs[1].slab.?.allocator = failing.allocator();
    try expectError(error.OutOfMemory, engine.prepareHost(0, &.{1}));
    engine.layers[0].slabs[1].slab.?.allocator = real;

    var after = try engine.prepareHost(0, &.{2});
    defer after.deinit();
    const slot = after.remapped[0];
    const gate_span = engine.store.span(0, 2, .gate_up);
    try t.expectEqualSlices(u8, fixture.raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], engine.cacheSlotBytes(0, slot, .gate_up));
}

test "expert stream a union view past 2^31 elements keeps its slot axes" {
    const s = mlx.gpuStream();
    var slab = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slab);
    try mlx.check(mlx.mlx_zeros(&slab, &[_]c_int{ 3, 32768, 32768 }, 3, .uint8, s));
    var layer = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(layer);
    try mlx.check(mlx.mlx_zeros(&layer, &[_]c_int{ 5, 32768, 32768 }, 3, .uint8, s));
    const operand = SlabOperand{ .present = true, .array = slab, .stride = 32768 * 32768, .count = 2 };
    const view = try operand.viewAs(layer, s);
    defer _ = mlx.mlx_array_free(view);
    try std.testing.expectEqualSlices(c_int, &.{ 2, 32768, 32768 }, mlx.getShape(view));
}

test "expert stream union workspace refuses reuse while the previous reader holds it" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    var held = try engine.prepareHost(0, &.{ 0, 1, 2 });
    defer held.deinit();
    try t.expect(held.workspace);
    try expectError(error.SlabLeased, engine.prepareHost(0, &.{ 0, 1, 3 }));
}

test "expert stream a cancelled fill drains before the slab is reused" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    const canceller = try std.Thread.spawn(.{}, struct {
        fn call(e: *Engine) void {
            e.cancelFills();
        }
    }.call, .{engine});
    const outcome = engine.prepareHost(0, &.{ 0, 1, 2 });
    canceller.join();
    if (outcome) |ok| {
        var prepared = ok;
        defer prepared.deinit();
    } else |err| {
        try t.expect(err == error.FillCancelled);
        try t.expect(!fixture.anyReady());
    }

    var after = try engine.prepareHost(0, &.{3});
    defer after.deinit();
    const slot = after.remapped[0];
    const gate_span = engine.store.span(0, 3, .gate_up);
    try t.expectEqualSlices(u8, fixture.raw[@intCast(gate_span.offset)..][0..@intCast(gate_span.len)], engine.cacheSlotBytes(0, slot, .gate_up));
}

test "expert stream prefill union copies hits and fills only the misses" {
    const t = std.testing;
    var fixture = try TinyEngine.open(4, 8);
    defer fixture.close();
    const engine = &fixture.engine;

    var warm = try engine.prepareHost(0, &.{ 0, 1, 2 });
    try t.expect(!warm.workspace);
    warm.deinit();
    try t.expectEqual(@as(u64, 3), engine.fill_experts_total);

    var chunk = try engine.prepareHost(0, &.{ 0, 1, 2, 3, 4, 4 });
    defer chunk.deinit();
    try t.expect(chunk.workspace);
    try t.expectEqual(@as(u64, 5), engine.fill_experts_total);
    try t.expectEqualSlices(u16, &.{ 0, 1, 2, 3, 4, 4 }, chunk.remapped);

    for ([_]u16{ 0, 1, 2 }) |expert| {
        const slot: u16 = @intCast(engine.layers[0].cache.expert_to_slot[expert]);
        try t.expectEqualSlices(u8, engine.cacheSlotBytes(0, slot, .gate_up), engine.unionSlotBytes(expert, .gate_up));
        try t.expectEqualSlices(u8, engine.cacheSlotBytes(0, slot, .down), engine.unionSlotBytes(expert, .down));
    }
    for ([_]u16{ 3, 4 }) |expert| {
        const source = engine.store.span(0, expert, .gate_up);
        try t.expectEqualSlices(u8, fixture.raw[@intCast(source.offset)..][0..@intCast(source.len)], engine.unionSlotBytes(expert, .gate_up));
    }

    try t.expect(engine.layers[0].cache.expert_to_slot[4] >= 0);
    try t.expectEqual(@as(i32, -1), engine.layers[0].cache.expert_to_slot[3]);
    const admitted: u16 = @intCast(engine.layers[0].cache.expert_to_slot[4]);
    try t.expect(engine.slotReady(0, admitted));
    try t.expectEqualSlices(u8, engine.unionSlotBytes(4, .gate_up), engine.cacheSlotBytes(0, admitted, .gate_up));
}

fn bf16Of(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "expert stream bf16 kernels read the imported slab operand" {
    try mlx.requireGpu();
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;
    const s = engine.s;

    var prepared = try engine.prepareHost(0, &.{ 1, 2, 2, 1 });
    defer prepared.deinit();
    try t.expect(!prepared.workspace);

    var x_bits: [128]u16 = undefined;
    for (&x_bits, 0..) |*v, i| v.* = 0x3f00 +% @as(u16, @intCast(i % 97));
    const x2 = mlx.mlx_array_new_data(&x_bits, &[_]c_int{ 2, 64 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x2);
    const x5 = mlx.mlx_array_new_data(&x_bits, &[_]c_int{ 1, 2, 1, 1, 64 }, 5, .bfloat16);
    defer _ = mlx.mlx_array_free(x5);
    var ids: [4]i32 = undefined;
    for (prepared.remapped, 0..) |slot, i| ids[i] = slot;
    const slots2 = mlx.mlx_array_new_data(&ids, &[_]c_int{ 2, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(slots2);
    const ids3 = mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, 2, 2 }, 3, .int32);
    defer _ = mlx.mlx_array_free(ids3);
    const weights: [4]f32 = .{ 0.75, 0.25, 0.4, 0.6 };
    const w2 = mlx.mlx_array_new_data(&weights, &[_]c_int{ 2, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(w2);

    const h = try kernels.gateUpSwiglu(s, x2, prepared.raw_gate_up, slots2);
    defer _ = mlx.mlx_array_free(h);
    const y = try kernels.downReduce(s, h, prepared.raw_down, slots2, w2);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));

    const no_idx = mlx.mlx_array{ .ctx = null };
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_gather_mm(&gate, x5, prepared.gate, no_idx, ids3, false, s));
    var up = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up);
    try mlx.check(mlx.mlx_gather_mm(&up, x5, prepared.up, no_idx, ids3, false, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_sigmoid(&act, gate, s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, act, gate, s));
    var hidden_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden_ref);
    try mlx.check(mlx.mlx_multiply(&hidden_ref, silu, up, s));
    var down_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down_ref);
    try mlx.check(mlx.mlx_gather_mm(&down_ref, hidden_ref, prepared.down, no_idx, ids3, false, s));
    var squeezed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(squeezed);
    try mlx.check(mlx.mlx_squeeze(&squeezed, down_ref, s));
    const wexp = mlx.mlx_array_new_data(&weights, &[_]c_int{ 2, 2, 1 }, 3, .float32);
    defer _ = mlx.mlx_array_free(wexp);
    var weighted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weighted);
    try mlx.check(mlx.mlx_multiply(&weighted, squeezed, wexp, s));
    var reference = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(reference);
    try mlx.check(mlx.mlx_sum_axis(&reference, weighted, -2, false, s));
    try mlx.check(mlx.mlx_array_eval(reference));

    const got = mlx.mlx_array_data_bfloat16(y) orelse return error.KernelOutputUnreadable;
    var ref_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_f32);
    try mlx.check(mlx.mlx_astype(&ref_f32, reference, .float32, s));
    try mlx.check(mlx.mlx_array_eval(ref_f32));
    const want = mlx.mlx_array_data_float32(ref_f32) orelse return error.KernelOutputUnreadable;
    var num: f64 = 0;
    var den: f64 = 0;
    for (0..128) |i| {
        const diff = @as(f64, bf16Of(got[i])) - @as(f64, want[i]);
        num += diff * diff;
        den += @as(f64, want[i]) * @as(f64, want[i]);
    }
    try t.expect(den > 0);
    const rel = @sqrt(num / den);
    try t.expect(rel < 0.01);
}

test "expert stream route detail buckets by attention class and probes off the print cadence" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;

    engine.beginForward();
    try t.expect(engine.routeProbeActive());
    engine.noteRoute(0, false, .{ .build_ns = 1, .x_wait_ns = 2, .ids_wait_ns = 3, .read_ns = 4 });
    engine.noteRoute(0, true, .{ .build_ns = 10, .x_wait_ns = 20, .ids_wait_ns = 30, .read_ns = 40 });
    engine.finishForward(1);
    const first = engine.breakdown();
    try t.expectEqual(@as(u32, 1), first.route_linear.layers);
    try t.expectEqual(@as(u64, 3), first.route_linear.ids_wait_ns);
    try t.expectEqual(@as(u64, 2), first.route_linear.x_wait_ns);
    try t.expectEqual(@as(u32, 1), first.route_full.layers);
    try t.expectEqual(@as(u64, 30), first.route_full.ids_wait_ns);
    try t.expectEqual(@as(u64, 110), first.route_ns);
    try t.expect(first.probe);

    engine.beginForward();
    engine.noteRoute(0, false, .{ .ids_wait_ns = 7 });
    engine.finishForward(1);
    const second = engine.breakdown();
    try t.expectEqual(@as(u64, 7), second.route_linear.ids_wait_ns);
    try t.expectEqual(@as(u32, 0), second.route_full.layers);

    engine.forward_count = BREAKDOWN_EVERY - 1;
    try t.expect(!engine.routeProbeActive());
    engine.forward_count = BREAKDOWN_EVERY + BREAKDOWN_EVERY / 2 - 1;
    try t.expect(engine.routeProbeActive());
}

test "expert stream: every forward and the engine's cache reach the process counters" {
    const t = std.testing;
    const before = expert_stats.process.snapshot();
    var fixture = try TinyEngine.open(2, 4);
    errdefer fixture.close();
    const engine = &fixture.engine;
    const open = expert_stats.process.snapshot();
    try t.expectEqual(before.engines + 1, open.engines);
    try t.expectEqual(before.cache_bytes + engine.plan.cache_bytes, open.cache_bytes);

    engine.beginForward();
    var cold = try engine.prepareHost(0, &.{ 0, 2 });
    cold.deinit();
    engine.finishForward(1);
    const after_cold = expert_stats.process.snapshot();
    try t.expectEqual(open.forwards + 1, after_cold.forwards);
    try t.expectEqual(open.routes + 2, after_cold.routes);
    try t.expectEqual(open.hits, after_cold.hits);
    try t.expect(after_cold.fill_bytes > open.fill_bytes);
    try t.expect(after_cold.ssd_read_bytes - open.ssd_read_bytes >= after_cold.fill_bytes - open.fill_bytes);

    engine.beginForward();
    var warm = try engine.prepareHost(0, &.{ 0, 2 });
    warm.deinit();
    engine.finishForward(1);
    const after_warm = expert_stats.process.snapshot();
    try t.expectEqual(after_cold.routes + 2, after_warm.routes);
    try t.expectEqual(after_cold.hits + 2, after_warm.hits);
    try t.expectEqual(after_cold.fill_bytes, after_warm.fill_bytes);

    fixture.close();
    const closed = expert_stats.process.snapshot();
    try t.expectEqual(before.engines, closed.engines);
    try t.expectEqual(before.cache_bytes, closed.cache_bytes);
}

test "expert stream a streamed reader holds its slab lease until the next route readback" {
    const t = std.testing;
    var fixture = try TinyEngine.open(2, 4);
    defer fixture.close();
    const engine = &fixture.engine;
    const slab = engine.layers[0].slabs[0].slab.?;

    var first = try engine.prepareHost(0, &.{1});
    first.deinit();
    try t.expectEqual(@as(usize, 2), engine.pendingReaders());
    try t.expectEqual(@as(usize, 1), slab.readerCount());
    try t.expectError(error.SlabLeased, slab.tryBeginFill());

    var second = try engine.prepareHost(0, &.{2});
    try t.expectEqual(@as(usize, 0), engine.pendingReaders());
    try t.expectEqual(@as(usize, 1), slab.readerCount());
    second.deinit();
    try t.expectEqual(@as(usize, 2), engine.pendingReaders());
    engine.drainPendingReaders();
    try t.expectEqual(@as(usize, 0), engine.pendingReaders());
    try t.expectEqual(@as(usize, 0), slab.readerCount());
}

pub const TinyQuantPack = struct {
    allocator: std.mem.Allocator,
    file: []u8,
    data: [quant.component_count][]align(4) u8,
    rows: [quant.component_count]u32,
    cols: [quant.component_count]u32,

    pub fn dtypeOf(ci: usize) mlx.mlx_dtype {
        return if (quant.partOf(@fromBackingInt(@intCast(ci))) == .weight) .uint32 else .bfloat16;
    }

    pub fn residentBank(self: *const TinyQuantPack, experts: u16, ci: usize) mlx.HostArrayRefused!mlx.mlx_array {
        const shape = [_]c_int{ @intCast(experts), @intCast(self.rows[ci]), @intCast(self.cols[ci]) };
        return try mlx.newData(self.data[ci].ptr, &shape, dtypeOf(ci));
    }

    pub fn deinit(self: *TinyQuantPack) void {
        for (self.data) |slice| self.allocator.free(slice);
        self.allocator.free(self.file);
        self.* = undefined;
    }
};

pub fn writeTinyQuantCheckpoint(
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    seed: u64,
    experts: u16,
    hidden: u32,
    inter: u32,
    group_size: u32,
    bits: [3]u32,
) !TinyQuantPack {
    const io = std.testing.io;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var pack = TinyQuantPack{
        .allocator = allocator,
        .file = &.{},
        .data = @splat(&.{}),
        .rows = @splat(0),
        .cols = @splat(0),
    };
    errdefer {
        for (pack.data) |slice| if (slice.len != 0) allocator.free(slice);
    }
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(allocator);
    try header.append(allocator, '{');
    try index.appendSlice(allocator, "{\"weight_map\":{");
    var offset: u64 = 0;
    var key_buf: [192]u8 = undefined;
    for (0..quant.component_count) |ci| {
        const c: quant.Component = @fromBackingInt(@intCast(ci));
        const projection = quant.projectionOf(c);
        const in_dim: u32 = if (projection == .down) inter else hidden;
        const is_weight = quant.partOf(c) == .weight;
        pack.rows[ci] = if (projection == .down) hidden else inter;
        pack.cols[ci] = if (is_weight) in_dim * bits[@backingInt(projection)] / 32 else in_dim / group_size;
        const elem: u64 = if (is_weight) 4 else 2;
        const span_bytes: usize = @intCast(@as(u64, experts) * pack.rows[ci] * pack.cols[ci] * elem);
        const buffer = try allocator.alignedAlloc(u8, .@"4", span_bytes);
        pack.data[ci] = buffer;
        if (is_weight) {
            const words: []u32 = @alignCast(std.mem.bytesAsSlice(u32, buffer));
            for (words) |*word| word.* = rnd.int(u32);
        } else {
            const halves: []u16 = @alignCast(std.mem.bytesAsSlice(u16, buffer));
            const wanted = quant.partOf(c) == .scales;
            for (halves) |*half| {
                const value: f32 = if (wanted) 0.002 + rnd.float(f32) * 0.01 else -0.05 + rnd.float(f32) * 0.1;
                half.* = @truncate(@as(u32, @bitCast(value)) >> 16);
            }
        }
        const key = try quant.tensorKey(&key_buf, 0, c);
        const sep: []const u8 = if (ci == 0) "" else ",";
        const entry = try std.fmt.allocPrint(allocator, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}", .{
            sep, key, if (is_weight) "U32" else "BF16", experts, pack.rows[ci], pack.cols[ci], offset, offset + span_bytes,
        });
        defer allocator.free(entry);
        try header.appendSlice(allocator, entry);
        const mapping = try std.fmt.allocPrint(allocator, "{s}\"{s}\":\"experts.safetensors\"", .{ sep, key });
        defer allocator.free(mapping);
        try index.appendSlice(allocator, mapping);
        offset += span_bytes;
    }
    try header.append(allocator, '}');
    try index.appendSlice(allocator, "}}");
    const file_bytes = try allocator.alloc(u8, 8 + header.items.len + @as(usize, @intCast(offset)));
    errdefer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.items.len, .little);
    @memcpy(file_bytes[8..][0..header.items.len], header.items);
    var at: usize = 8 + header.items.len;
    for (pack.data) |slice| {
        @memcpy(file_bytes[at..][0..slice.len], slice);
        at += slice.len;
    }
    try dir.writeFile(io, .{ .sub_path = "experts.safetensors", .data = file_bytes });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    pack.file = file_bytes;
    return pack;
}

pub fn writeTinyMxfp4Checkpoint(
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    experts: u16,
    hidden: u32,
    inter: u32,
) ![]u8 {
    const io = std.testing.io;
    const Plan = struct {
        offset: u64,
        len: u64,
        scale: bool,
    };
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(allocator);
    try header.append(allocator, '{');
    try index.appendSlice(allocator, "{\"weight_map\":{");
    var plans: [6]Plan = undefined;
    var plan_count: usize = 0;
    var offset: u64 = 0;
    var key_buf: [192]u8 = undefined;
    for ([_]quant.Projection{ .gate, .up, .down }) |projection| {
        for ([_]quant.Part{ .weight, .scales }) |part| {
            const key = try quant.mxfp4TensorKey(&key_buf, 1, projection, part);
            const in_dim: u64 = if (projection == .down) inter else hidden;
            const rows: u64 = if (projection == .down) hidden else inter;
            const cols: u64 = if (part == .weight) in_dim / 8 else in_dim / 32;
            const elem: u64 = if (part == .weight) 4 else 1;
            const len = @as(u64, experts) * rows * cols * elem;
            const sep: []const u8 = if (plan_count == 0) "" else ",";
            const entry = try std.fmt.allocPrint(allocator, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}", .{
                sep,
                key,
                if (part == .weight) "U32" else "U8",
                experts,
                rows,
                cols,
                offset,
                offset + len,
            });
            defer allocator.free(entry);
            try header.appendSlice(allocator, entry);
            const mapping = try std.fmt.allocPrint(allocator, "{s}\"{s}\":\"mxfp4.safetensors\"", .{ sep, key });
            defer allocator.free(mapping);
            try index.appendSlice(allocator, mapping);
            plans[plan_count] = .{ .offset = offset, .len = len, .scale = part == .scales };
            plan_count += 1;
            offset += len;
        }
    }
    try header.append(allocator, '}');
    try index.appendSlice(allocator, "}}");

    const file_bytes = try allocator.alloc(u8, 8 + header.items.len + @as(usize, @intCast(offset)));
    errdefer allocator.free(file_bytes);
    std.mem.writeInt(u64, file_bytes[0..8], header.items.len, .little);
    @memcpy(file_bytes[8..][0..header.items.len], header.items);
    const payload = file_bytes[8 + header.items.len ..];
    for (plans[0..plan_count], 0..) |plan, component| {
        const out = payload[@intCast(plan.offset)..][0..@intCast(plan.len)];
        if (plan.scale) {
            const codes = [_]u8{ 0, 125, 126, 127, 128, 129, 254, 255 };
            for (out, 0..) |*byte, i| byte.* = codes[(i + component) % codes.len];
        } else {
            for (out, 0..) |*byte, i| byte.* = @truncate(i * 17 + component * 29);
        }
    }
    try dir.writeFile(io, .{ .sub_path = "mxfp4.safetensors", .data = file_bytes });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    return file_bytes;
}

test "expert stream MXFP4 header spans and fills preserve native bytes" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try writeTinyMxfp4Checkpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{
        .layers = 2,
        .experts = 2,
        .hidden = 32,
        .intermediate = 32,
        .first_moe_layer = 1,
    };
    var store = try ExpertStore.openLayout(t.allocator, path_buf[0..path_len], geometry, .mxfp4_split);
    defer store.deinit();

    try t.expectEqual(quant.Layout.mxfp4_split, store.layout());
    try t.expect(!store.hasExpertLayer(0));
    try t.expect(store.hasExpertLayer(1));
    try t.expectEqual(@as(usize, quant.component_count), store.componentCount());
    for (0..quant.component_count) |ci| {
        const c: quant.Component = @fromBackingInt(@intCast(ci));
        try t.expectEqual(@as(u64, 0), store.spanAt(0, 0, ci).len);
        if (quant.partOf(c) == .biases) {
            try t.expect(!store.componentPresent(ci));
            try t.expectEqual(@as(u64, 0), store.slabSpec(ci).slot_bytes);
            try t.expectEqual(@as(u8, 0), store.slabSpec(ci).elem_bytes);
        } else if (quant.partOf(c) == .scales) {
            try t.expectEqual(mlx.mlx_dtype.uint8, store.slabSpec(ci).dtype);
            try t.expectEqual(@as(u8, 1), store.slabSpec(ci).elem_bytes);
        }
    }

    var destination = try t.allocator.alloc(u8, @intCast(store.perExpertBytes()));
    defer t.allocator.free(destination);
    var fills: std.ArrayList(io_mod.FillSpan) = .empty;
    defer fills.deinit(t.allocator);
    var at: usize = 0;
    for (0..quant.component_count) |ci| {
        if (!store.componentPresent(ci)) continue;
        const source = store.spanAt(1, 1, ci);
        const len: usize = @intCast(source.len);
        try fills.append(t.allocator, .{ .file = source.file, .offset = source.offset, .len = source.len, .dst = destination[at..][0..len].ptr });
        at += len;
    }
    try t.expectEqual(destination.len, at);

    const fds = try t.allocator.alloc(std.c.fd_t, store.fileCount());
    defer t.allocator.free(fds);
    for (fds, 0..) |*fd, i| fd.* = store.fdAt(i);
    var fill_plan = try io_mod.FillPlan.init(t.allocator, fills.items, 64 * 1024 * 1024, 1, false);
    defer fill_plan.deinit();
    const pool = try io_mod.FillPool.create(t.allocator, .{ .workers = 1 });
    defer pool.destroy();
    try pool.run(fds, &fill_plan);

    at = 0;
    for (0..quant.component_count) |ci| {
        if (!store.componentPresent(ci)) continue;
        const source = store.spanAt(1, 1, ci);
        const len: usize = @intCast(source.len);
        try t.expectEqualSlices(u8, raw[@intCast(source.offset)..][0..len], destination[at..][0..len]);
        at += len;
    }
}

test "expert stream original MiMo source warms exact MXFP4 bytes" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try quant.writeTinyMxfp4IndividualCheckpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{ .layers = 2, .experts = 2, .hidden = 32, .intermediate = 32, .first_moe_layer = 1 };
    const per_expert = try mxfp4ExpertBytes(32, 32);
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..n], geometry, 2 * per_expert, mlx.gpuStream(), .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .mxfp4_individual,
    });
    defer engine.deinit();
    try engine.warmCache();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    try t.expectEqual(@as(u64, 12), engine.slab_imports);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    var prepared = try engine.prepareHost(1, &.{0});
    defer prepared.deinit();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    for (0..quant.component_count) |ci| {
        if (!engine.store.componentPresent(ci)) continue;
        const source = engine.store.spanAt(1, 0, ci);
        try t.expectEqualSlices(u8, raw[@intCast(source.offset)..][0..@intCast(source.len)], engine.cacheSlotBytesAt(1, prepared.remapped[0], ci));
    }
}

test "expert stream MXFP4 keeps nine component ids but imports and leases only six" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try writeTinyMxfp4Checkpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{
        .layers = 2,
        .experts = 2,
        .hidden = 32,
        .intermediate = 32,
        .first_moe_layer = 1,
    };
    const per_expert = try expertBytesFor(t.allocator, path_buf[0..path_len], geometry, .mxfp4_split);
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..path_len], geometry, 2 * per_expert, mlx.gpuStream(), .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .mxfp4_split,
    });
    defer engine.deinit();

    try t.expectEqual(@as(u64, 12), engine.slab_imports);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    try t.expectEqual(@as(usize, quant.component_count), engine.layers[1].slabs.len);
    try expectError(error.ExpertLayerAbsent, engine.prepareHost(0, &.{1}));

    try engine.warmCache();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    try t.expect(engine.slotReady(1, 0));
    try t.expect(!engine.slotReady(1, 1));
    var warm_hit = try engine.prepareHost(1, &.{0});
    warm_hit.deinit();
    try t.expectEqual(@as(u64, 1), engine.fill_experts_total);
    for (0..quant.component_count) |ci| {
        if (!engine.store.componentPresent(ci)) continue;
        const source = engine.store.spanAt(1, 0, ci);
        try t.expectEqualSlices(u8, raw[@intCast(source.offset)..][0..@intCast(source.len)], engine.cacheSlotBytesAt(1, 0, ci));
    }

    var prepared = try engine.prepareHost(1, &.{1});
    const slot = prepared.remapped[0];
    try t.expect(prepared.quantized);
    for (0..quant.component_count) |ci| {
        const c: quant.Component = @fromBackingInt(@intCast(ci));
        const operand = prepared.quantOperand(c);
        if (quant.partOf(c) == .biases) {
            try t.expect(operand.ctx == null);
            try t.expect(!engine.layers[1].slabs[ci].present);
        } else {
            try t.expect(operand.ctx != null);
            try t.expect(engine.layers[1].slabs[ci].present);
        }
    }
    prepared.deinit();
    try t.expectEqual(@as(usize, 6), engine.pendingReaders());
    engine.drainPendingReaders();
    for (0..quant.component_count) |ci| {
        if (!engine.store.componentPresent(ci)) continue;
        const source = engine.store.spanAt(1, 1, ci);
        try t.expectEqualSlices(
            u8,
            raw[@intCast(source.offset)..][0..@intCast(source.len)],
            engine.cacheSlotBytesAt(1, slot, ci),
        );
    }
}

test "expert stream quantized slabs alias the nine pack tensors and remap ids" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var pack = try writeTinyQuantCheckpoint(t.allocator, tmp.dir, 0x51ab, 4, 64, 64, 32, .{ 4, 8, 4 });
    defer pack.deinit();
    const raw = pack.file;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const path = path_buf[0..path_len];
    const geom = Geometry{ .layers = 1, .experts = 4, .hidden = 64, .intermediate = 64 };
    const s = mlx.gpuStream();

    const per_expert = try expertBytesFor(t.allocator, path, geom, .quantized_split);
    try t.expectEqual(@as(u64, 2 * (64 * 8 * 4 + 2 * 64 * 2 * 2) + (64 * 16 * 4 + 2 * 64 * 2 * 2)), per_expert);

    var engine = try Engine.initWithOptions(t.allocator, path, geom, 2 * per_expert, s, .{
        .bounce_size = 1 << 20,
        .layout = .quantized_split,
    });
    defer engine.deinit();
    try t.expectEqual(@as(u64, 0), engine.fallback_imports);
    try t.expectEqual(@as(u64, quant.component_count * (@as(usize, geom.layers) + 1)), engine.slab_imports);

    var prepared = try engine.prepareHost(0, &.{ 0, 2 });
    try t.expect(prepared.quantized);
    try t.expect(prepared.gate.ctx == null);
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    for (0..quant.component_count) |ci| {
        const operand = prepared.quantOperand(@fromBackingInt(@intCast(ci)));
        try t.expect(operand.ctx != null);
        const shape = mlx.getShape(operand);
        try t.expectEqual(@as(usize, 3), shape.len);
        try t.expectEqual(@as(c_int, 2), shape[0]);
        const spec = engine.store.slabSpec(ci);
        try t.expectEqual(@as(c_int, @intCast(spec.rows)), shape[1]);
        try t.expectEqual(@as(c_int, @intCast(spec.cols)), shape[2]);
        try t.expectEqual(spec.dtype, mlx.mlx_array_dtype(operand));
    }
    for ([_]u16{ 0, 2 }, 0..) |expert, i| {
        const slot = prepared.remapped[i];
        for (0..quant.component_count) |ci| {
            const source = engine.store.spanAt(0, expert, ci);
            try t.expectEqualSlices(
                u8,
                raw[@intCast(source.offset)..][0..@intCast(source.len)],
                engine.cacheSlotBytesAt(0, slot, ci),
            );
        }
    }

    var handles: [quant.component_count]?*anyopaque = undefined;
    for (&handles, 0..) |*handle, ci| handle.* = prepared.quantOperand(@fromBackingInt(@intCast(ci))).ctx;
    prepared.deinit();
    try t.expectEqual(quant.component_count, engine.pendingReaders());
    engine.beginForward();
    var again = try engine.prepareHost(0, &.{ 0, 2 });
    defer again.deinit();
    try t.expectEqual(@as(u64, 2), engine.fill_experts_total);
    for (handles, 0..) |handle, ci| try t.expectEqual(handle, again.quantOperand(@fromBackingInt(@intCast(ci))).ctx);
}

test "expert stream: under streaming an MTP on by flag refuses, a settings mtp is dropped, else off" {
    const t = std.testing;
    try t.expectEqual(MtpUnderStreaming.refuse, mtpUnderStreaming(true, false, false, false));
    try t.expectEqual(MtpUnderStreaming.drop_settings, mtpUnderStreaming(true, true, false, false));
    try t.expectEqual(MtpUnderStreaming.off, mtpUnderStreaming(false, true, false, false));
    try t.expectEqual(MtpUnderStreaming.off, mtpUnderStreaming(false, false, false, true));
    // The engine default never refuses a streamed load: it resolves off.
    try t.expectEqual(MtpUnderStreaming.drop_default, mtpUnderStreaming(true, false, true, false));
    // A supported pack keeps its head from every source, the engine default included.
    for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ false, true } }) |src|
        try t.expectEqual(MtpUnderStreaming.keep, mtpUnderStreaming(true, src[0], src[1], true));
}

test "exl3 Sushi CPU expert bytes at K1 and K8 include all three scale pairs" {
    for ([_]u32{ 16, 128 }) |n| {
        const got = try exl3ExpertBytes(.{ .layers = 48, .experts = 256, .hidden = 4096, .intermediate = 2048, .exl3_n = n });
        const packed_bytes: u64 = if (n == 16) 3 * 1048576 else 3 * 8388608;
        try std.testing.expectEqual(packed_bytes + 3 * (4096 + 2048) * 2, got);
    }
}

test "a uniform EXL3 layout reaches its shards: only grouped or pruned packs refuse streaming" {
    const t = std.testing;
    const opened = ExpertStore.openLayout(t.allocator, "/missing-sushi-coder-pack", .{ .layers = 2, .experts = 4, .hidden = 128, .intermediate = 128 }, .exl3_k4);
    if (opened) |store| {
        var s = store;
        s.deinit();
        return error.TestUnexpectedResult;
    } else |err| try t.expect(err != error.Exl3RaggedStreamingUnsupported and err != error.Exl3RateGroupsStreamingUnsupported);
}

fn writeMimoExl3StreamFixture(dir: std.Io.Dir) !void {
    const a = std.testing.allocator;
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try header.append(a, '{');
    try index.appendSlice(a, "{\"weight_map\":{");
    var offset: usize = 0;
    for (1..3) |layer| {
        for (0..9) |ci| {
            const c: quant.Component = @fromBackingInt(@intCast(ci));
            const weight = ci % 3 == 0;
            const n: usize = if (layer == 1) 36 else 64;
            const bytes: usize = 4 * (if (weight) 8 * 8 * n * 2 else 128 * 2);
            const key = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.switch_mlp.{s}_proj.{s}", .{ layer, @tagName(quant.projectionOf(c)), if (weight) "trellis" else if (ci % 3 == 1) "suh" else "svh" });
            defer a.free(key);
            const shape = if (weight) try std.fmt.allocPrint(a, "4,8,8,{d}", .{n}) else try a.dupe(u8, "4,128");
            defer a.free(shape);
            const sep = if (offset == 0) "" else ",";
            const item = try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{ sep, key, if (weight) "U16" else "F16", shape, offset, offset + bytes });
            defer a.free(item);
            try header.appendSlice(a, item);
            const entry = try std.fmt.allocPrint(a, "{s}\"{s}\":\"experts.safetensors\"", .{ sep, key });
            defer a.free(entry);
            try index.appendSlice(a, entry);
            offset += bytes;
        }
    }
    try header.append(a, '}');
    try index.appendSlice(a, "}}");
    const file = try a.alloc(u8, 8 + header.items.len + offset);
    defer a.free(file);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    for (file[8 + header.items.len ..], 0..) |*byte, i| byte.* = @truncate(i *% 13 +% i / 251);
    try dir.writeFile(std.testing.io, .{ .sub_path = "experts.safetensors", .data = file });
    try dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

fn checkMimoExl3Streaming(model_type: []const u8, runtime: bool) !void {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeMimoExl3StreamFixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(t.io, &buf);
    const path = buf[0..len];
    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 64 };
    try t.expectEqual(quant.Layout.exl3_k4, try quant.streamingLayoutOfDir(t.allocator, t.io, model_type, path, 3, 1));
    const per = try expertBytesFor(t.allocator, path, geometry, .exl3_k4);
    try t.expectEqual(try exl3ExpertBytes(geometry), per);
    const fixed = (1 << 20) + 4 * per + 2 * per + BOUNCE_BYTES;
    const ledger = try budgetLedger(fixed + 4 * per, 1 << 20, 0, 0, moeLayerCount(geometry), 4, 2, per, BOUNCE_BYTES, .{});
    try t.expectEqual(@as(u16, 2), ledger.slots_per_layer);
    try t.expectEqual(fixed + ledger.cache_bytes, ledger.budget_bytes);
    var store = try ExpertStore.openLayout(t.allocator, path, geometry, .exl3_k4);
    defer store.deinit();
    try t.expect(!store.hasExpertLayer(0));
    const source_file = try tmp.dir.readFileAlloc(t.io, "experts.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(source_file);
    for (1..3) |layer| {
        var cache = try GroupCache.init(t.allocator, 2, 4);
        defer cache.deinit();
        const routes = [_]u16{ 3, 0, 3, 2, 1 };
        var resolved = try cache.resolve(t.allocator, &routes);
        defer resolved.deinit(t.allocator);
        for (routes, resolved.remapped) |expert, slot| try t.expectEqual(expert, resolved.union_ids[slot]);
        for (0..9) |ci| {
            const spec = store.slabSpecAt(@intCast(layer), ci);
            if (ci % 3 == 0) try t.expectEqual(@as(u32, if (layer == 1) 36 else 64), spec.packed_n);
            for (0..4) |expert| {
                const span_value = store.spanAt(@intCast(layer), @intCast(expert), ci);
                try t.expectEqual(spec.slot_bytes, span_value.len);
                const bytes = try t.allocator.alloc(u8, @intCast(span_value.len));
                defer t.allocator.free(bytes);
                try readExact(store.fdAt(span_value.file), bytes, span_value.offset);
                try t.expectEqualSlices(u8, source_file[@intCast(span_value.offset)..][0..bytes.len], bytes);
            }
        }
    }
    if (!runtime) return;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var engine = try Engine.initWithOptions(t.allocator, path, geometry, ledger.cache_bytes, s, .{ .layout = .exl3_k4, .bounce_size = 1 << 20 });
    defer engine.deinit();
    try t.expect(!engine.layers[0].active);
    try t.expectEqual(@as(usize, 0), engine.layers[0].slabs.len);
    try t.expectEqual(@as(u64, 0), engine.fallback_imports);
    try expectError(error.ExpertLayerAbsent, engine.prepareHost(0, &.{0}));
    try engine.warmCache();
    for ([_]u16{ 1, 2 }) |layer| {
        const before = engine.fill_bytes_total;
        var warm = try engine.prepareHost(layer, &.{0});
        warm.deinit();
        try t.expectEqual(before, engine.fill_bytes_total);
    }
    for ([_]u16{ 1, 2, 1 }) |layer| {
        for ([_][]const u16{ &.{ 3, 0, 3 }, &.{ 0, 2, 3, 1, 2 } }) |routes| {
            var prepared = try engine.prepareHost(layer, routes);
            defer prepared.deinit();
            try t.expectEqual(routes.len > 3, prepared.workspace);
            for (0..9) |ci| {
                const arr = prepared.quantOperand(@fromBackingInt(@intCast(ci)));
                const shape = mlx.getShape(arr);
                if (ci % 3 == 0) try t.expectEqual(@as(c_int, if (layer == 1) 36 else 64), shape[3]);
                try mlx.check(mlx.mlx_array_eval(arr));
                const data: [*]const u8 = if (ci % 3 == 0) @ptrCast(mlx.mlx_array_data_uint16(arr).?) else @ptrCast(mlx.mlx_array_data_float16(arr).?);
                for (routes, prepared.remapped) |expert, slot| {
                    const source = engine.store.spanAt(layer, expert, ci);
                    const bytes = try t.allocator.alloc(u8, @intCast(source.len));
                    defer t.allocator.free(bytes);
                    try readExact(engine.store.fdAt(source.file), bytes, source.offset);
                    const actual = if (prepared.workspace) engine.unionSlotBytesAt(slot, ci) else engine.cacheSlotBytesAt(layer, slot, ci);
                    try t.expectEqualSlices(u8, bytes, actual);
                    try t.expectEqualSlices(u8, bytes, data[@as(usize, slot) * bytes.len ..][0..bytes.len]);
                }
            }
        }
    }
    var allocated: u64 = 0;
    for (engine.layers) |layer| for (layer.slabs) |slab| {
        allocated += slab.slab.?.bytes.len;
    };
    for (engine.union_slabs) |slab| allocated += slab.slab.?.bytes.len;
    try t.expect(allocated <= ledger.cache_bytes + ledger.workspace_bytes + ledger.selected_bytes + ledger.bounce_bytes - 4 * (1 << 20));
}

test "MiMo EXL3 streaming CPU geometry ledger and slab ids cross the dense prefix" {

    try test_note.needArchs(&.{"mimo2"});
    try checkMimoExl3Streaming("mimo_v2", false);
}

test "MiMo EXL3 streaming imported slabs warm and reuse different layer rates" {

    try test_note.needArchs(&.{"mimo2"});
    try checkMimoExl3Streaming("mimo_v2", true);
}

test "expert pick tolerance accepts 0 through 0.6 and names a bad value" {
    const t = std.testing;
    try t.expectEqual(@as(f32, 0.0), try parsePickTolerance("0"));
    try t.expectEqual(@as(f32, 0.3), try parsePickTolerance("0.3"));
    try t.expectEqual(@as(f32, 0.6), try parsePickTolerance("0.6"));
    try t.expectError(error.InvalidPickTolerance, parsePickTolerance("0.61"));
    try t.expectError(error.InvalidPickTolerance, parsePickTolerance("1"));
    try t.expectError(error.InvalidPickTolerance, parsePickTolerance("1.5"));
    try t.expectError(error.InvalidPickTolerance, parsePickTolerance("-0.1"));
    try t.expectError(error.InvalidPickTolerance, parsePickTolerance("nan"));
    try t.expectError(error.InvalidPickTolerance, parsePickTolerance("nope"));
    try t.expectError(error.InvalidPickTolerance, parsePickTolerance(""));
}

test "expert cache bias accepts 0 through 2 and penalizes only the experts the cache lacks" {
    const t = std.testing;
    try t.expectEqual(@as(f32, 0.0), try parseCacheBias("0"));
    try t.expectEqual(@as(f32, 0.2), try parseCacheBias("0.2"));
    try t.expectEqual(@as(f32, 2.0), try parseCacheBias("2"));
    for ([_][]const u8{ "2.5", "8", "-0.1", "nan", "inf", "nope", "" }) |bad| try t.expectError(error.InvalidCacheBias, parseCacheBias(bad));
    var pen: [4]f32 = undefined;
    biasPenalty(&.{ 3, -1, 0, -1 }, 0.25, &pen);
    try t.expectEqualSlices(f32, &.{ 0, -0.25, 0, -0.25 }, &pen);
}

fn PickScratch(comptime experts: usize) type {
    return struct {
        taken: [experts]bool = undefined,
        loading: [experts]bool = undefined,
        starved: [experts]u8 = @splat(0),

        fn run(self: *@This(), ids: []u16, logits: []const f32, cached: []const bool, tolerance: f32, k: usize) u32 {
            return substituteMisses(ids, logits, cached, tolerance, k, &self.taken, &self.loading, &self.starved);
        }
    };
}

test "expert substitution with zero tolerance changes nothing" {
    const t = std.testing;
    var sc = PickScratch(6){};
    const logits = [_]f32{ 3.0, 2.9, 2.8, 2.0, 1.9, -30.0 };
    var ids = [_]u16{ 0, 1, 2 };
    const cached = [_]bool{ true, true, false, true, true, true };
    try t.expectEqual(@as(u32, 0), sc.run(&ids, &logits, &cached, 0.0, 3));
    try t.expectEqualSlices(u16, &.{ 0, 1, 2 }, &ids);
}

test "expert substitution swaps a missed expert for the best cached one within tolerance" {
    const t = std.testing;
    var sc = PickScratch(6){};
    const logits = [_]f32{ 3.0, 2.9, 2.8, 2.7, 2.0, -30.0 };
    var ids = [_]u16{ 0, 1, 2 };
    const cached = [_]bool{ true, true, false, true, true, true };
    try t.expectEqual(@as(u32, 1), sc.run(&ids, &logits, &cached, 0.3, 3));
    try t.expectEqualSlices(u16, &.{ 0, 1, 3 }, &ids);
}

test "expert substitution keeps a miss whose cached alternatives fall below the tolerance" {
    const t = std.testing;
    var sc = PickScratch(6){};
    const logits = [_]f32{ 3.0, 2.9, 2.8, 0.5, 0.4, -30.0 };
    var ids = [_]u16{ 0, 1, 2 };
    const cached = [_]bool{ true, true, false, true, true, true };
    try t.expectEqual(@as(u32, 0), sc.run(&ids, &logits, &cached, 0.3, 3));
    try t.expectEqualSlices(u16, &.{ 0, 1, 2 }, &ids);
}

test "expert substitution never picks an uncached or already selected expert" {
    const t = std.testing;
    var sc = PickScratch(6){};
    const logits = [_]f32{ 3.0, 2.9, 2.8, 2.79, 2.78, -30.0 };
    var ids = [_]u16{ 0, 1, 2 };
    const cached = [_]bool{ true, true, false, false, true, true };
    try t.expectEqual(@as(u32, 1), sc.run(&ids, &logits, &cached, 0.5, 3));
    try t.expectEqualSlices(u16, &.{ 0, 1, 4 }, &ids);
}

test "expert substitution scores each row alone and gives two misses different replacements" {
    const t = std.testing;
    var sc = PickScratch(6){};
    const logits = [_]f32{
        3.0, 2.9, 2.8, 2.7, 2.6, -30.0,
        2.6, 2.7, 2.8, 2.9, 3.0, -30.0,
    };
    var ids = [_]u16{ 0, 1, 2, 4, 3, 2 };
    const cached = [_]bool{ true, false, false, true, true, true };
    try t.expectEqual(@as(u32, 3), sc.run(&ids, &logits, &cached, 0.5, 3));
    try t.expectEqualSlices(u16, &.{ 0, 3, 4, 4, 3, 0 }, &ids);
}

test "expert substitution lets the more probable miss take the better substitute" {
    const t = std.testing;
    var sc = PickScratch(6){};
    const logits = [_]f32{ 3.0, 2.5, 2.9, 2.8, 2.7, -30.0 };
    var ids = [_]u16{ 0, 1, 2 };
    const cached = [_]bool{ true, false, false, true, true, true };
    try t.expectEqual(@as(u32, 2), sc.run(&ids, &logits, &cached, 0.5, 3));
    try t.expectEqualSlices(u16, &.{ 0, 4, 3 }, &ids);
}

test "expert substitution survives non-finite logits and a trailing partial row" {
    const t = std.testing;
    var sc = PickScratch(6){};
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const logits = [_]f32{ nan, nan, nan, nan, nan, nan, -inf, -inf, -inf, -inf, -inf, -inf };
    var ids = [_]u16{ 0, 1, 2, 3, 4 };
    const cached = [_]bool{ true, false, false, true, true, true };
    try t.expectEqual(@as(u32, 0), sc.run(&ids, &logits, &cached, 0.5, 3));
    try t.expectEqualSlices(u16, &.{ 0, 1, 2, 3, 4 }, &ids);
}

test "expert substitution reuses an expert another row is fetching anyway" {
    const t = std.testing;
    var sc = PickScratch(6){};
    const logits = [_]f32{
        3.0, 2.9, 2.0, -30.0, -30.0, -30.0,
        3.0, 2.9, 2.8, 2.9,   -30.0, -30.0,
    };
    var ids = [_]u16{ 0, 1, 2, 0, 1, 3 };
    const cached = [_]bool{ true, true, false, false, true, true };
    try t.expectEqual(@as(u32, 1), sc.run(&ids, &logits, &cached, 0.3, 3));
    try t.expectEqualSlices(u16, &.{ 0, 1, 2, 0, 1, 2 }, &ids);
}

test "expert substitution stops swapping an expert out after the starvation limit" {
    const t = std.testing;
    var sc = PickScratch(6){};
    const logits = [_]f32{ 3.0, 2.9, 2.8, 2.7, 2.0, -30.0 };
    const cached = [_]bool{ true, true, false, true, true, true };
    for (0..PICK_STARVE_LIMIT) |_| {
        var ids = [_]u16{ 0, 1, 2 };
        try t.expectEqual(@as(u32, 1), sc.run(&ids, &logits, &cached, 0.3, 3));
        try t.expectEqualSlices(u16, &.{ 0, 1, 3 }, &ids);
    }
    var kept = [_]u16{ 0, 1, 2 };
    try t.expectEqual(@as(u32, 0), sc.run(&kept, &logits, &cached, 0.3, 3));
    try t.expectEqualSlices(u16, &.{ 0, 1, 2 }, &kept);
    var again = [_]u16{ 0, 1, 2 };
    try t.expectEqual(@as(u32, 1), sc.run(&again, &logits, &cached, 0.3, 3));
}

test "a cache undo puts a cache back after a resolve of hits or of misses, and copies the cache only for the misses" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 3, 6);
    defer cache.deinit();
    var warm = try cache.resolve(t.allocator, &.{ 0, 1, 2 });
    defer warm.deinit(t.allocator);
    markResolvedReady(&cache, &warm);
    var aged: std.ArrayList(AgedSlot) = .empty;
    defer aged.deinit(t.allocator);
    try aged.ensureTotalCapacity(t.allocator, 8);

    var before = try CacheSnapshot.take(t.allocator, &cache);
    defer before.deinit(t.allocator);
    // Hits need no allocation at all, repeats of an expert included.
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    const hit_undo = try CacheUndo.begin(failing.allocator(), &aged, &cache, &.{ 2, 0, 2 });
    try t.expect(hit_undo == .touched);
    var hit = try cache.resolve(t.allocator, &.{ 2, 0, 2 });
    hit.deinit(t.allocator);
    try t.expect(!std.mem.eql(u64, before.ages, cache.ages));
    hit_undo.restore(aged.items, &cache);
    try expectCacheIs(&before, &cache);

    var miss_undo = try CacheUndo.begin(t.allocator, &aged, &cache, &.{ 0, 4 });
    defer miss_undo.deinit(t.allocator);
    try t.expect(miss_undo == .full);
    var miss = try cache.resolve(t.allocator, &.{ 0, 4 });
    miss.deinit(t.allocator);
    try t.expect(cache.expert_to_slot[4] >= 0);
    miss_undo.restore(aged.items, &cache);
    try expectCacheIs(&before, &cache);
}

fn expectCacheIs(want: *const CacheSnapshot, cache: *const GroupCache) !void {
    const t = std.testing;
    try t.expectEqualSlices(i32, want.expert_to_slot, cache.expert_to_slot);
    try t.expectEqualSlices(u16, want.slot_to_expert, cache.slot_to_expert);
    try t.expectEqualSlices(u64, want.ages, cache.ages);
    try t.expectEqualSlices(bool, want.ready, cache.ready);
    try t.expectEqual(want.tick, cache.tick);
}

test "group cache reports only ready residents as cached" {
    const t = std.testing;
    var cache = try GroupCache.init(t.allocator, 3, 8);
    defer cache.deinit();
    var first = try cache.resolve(t.allocator, &.{ 0, 1, 2 });
    defer first.deinit(t.allocator);
    var mask: [8]bool = undefined;
    cache.cachedMask(&mask);
    try t.expectEqualSlices(bool, &@as([8]bool, @splat(false)), &mask);
    cache.markReady(first.bindings[0].slot.?);
    cache.markReady(first.bindings[1].slot.?);
    cache.cachedMask(&mask);
    try t.expect(mask[0] and mask[1] and !mask[2] and !mask[3]);
}

test "spec map follows the ready cache slots and reports changes" {
    const t = std.testing;
    const expert_to_slot = [_]i32{ 2, -1, 0, 1 };
    const ready = [_]bool{ true, false, true };
    var out = [_]i32{ -2, -2, -2, -2 };
    try t.expect(refreshSpecMap(&expert_to_slot, &ready, &out));
    try t.expectEqualSlices(i32, &.{ 2, -1, 0, -1 }, &out);
    try t.expect(!refreshSpecMap(&expert_to_slot, &ready, &out));
}

test "the warm set of a rate-grouped layer is each pool's most used experts, least used first" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{ .count = 2 };
    groups.experts[0..2].* = .{ 3, 5 };
    groups.base[1] = 3;
    var gl: GroupedLayer = .{ .groups = groups, .hidden = 0, .inter = 0 };
    gl.slots[0..2].* = .{ 2, 3 };
    const counts = [_]u64{ 5, 9, 1, 0, 7, 7, 2, 8 };
    var out: std.ArrayList(u16) = .empty;
    defer out.deinit(t.allocator);
    try rankedWarm(t.allocator, &out, &gl, &counts, null, 0);
    try t.expectEqualSlices(u16, &.{ 0, 1, 4, 5, 7 }, out.items);
}

test "unrankedGroupedWarm caps each rate group at its pool slots and skips dropped experts" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{ .count = 2 };
    groups.experts[0..2].* = .{ 4, 4 };
    groups.base[1] = 4;
    var gl: GroupedLayer = .{ .groups = groups, .hidden = 0, .inter = 0 };
    gl.slots[0..2].* = .{ 2, 2 };

    var out: std.ArrayList(u16) = .empty;
    defer out.deinit(t.allocator);

    // Target 3 (> gl.slots[0]=2): takes 2 from g0 and 1 from g1.
    try unrankedGroupedWarm(t.allocator, &out, &gl, 3, null, 0);
    try t.expectEqualSlices(u16, &.{ 0, 1, 4 }, out.items);

    // Target 6 (> total slots 4, e.g. cold profiled layer): caps cleanly at each pool's slots.
    out.clearRetainingCapacity();
    try unrankedGroupedWarm(t.allocator, &out, &gl, 6, null, 0);
    try t.expectEqualSlices(u16, &.{ 0, 1, 4, 5 }, out.items);

    // Target 0 and zero-slot pools produce no entries without underflow or overflow.
    out.clearRetainingCapacity();
    try unrankedGroupedWarm(t.allocator, &out, &gl, 0, null, 0);
    try t.expectEqualSlices(u16, &.{}, out.items);

    var gl_zero = gl;
    gl_zero.slots[0..2].* = .{ 0, 2 };
    out.clearRetainingCapacity();
    try unrankedGroupedWarm(t.allocator, &out, &gl_zero, 3, null, 0);
    try t.expectEqualSlices(u16, &.{ 4, 5 }, out.items);

    // Dropped experts in g0 (expert 0) and g1 (expert 4) are skipped without overflowing either pool.
    var rows = [_][@import("expert_drop.zig").words]u64{@splat(0)};
    rows[0][0] = (@as(u64, 1) << 0) | (@as(u64, 1) << 4);
    const drop: expert_usage.Drop = .{ .allocator = t.allocator, .n = 2, .first_layer = 0, .rows = &rows, .source = &.{} };
    out.clearRetainingCapacity();
    try unrankedGroupedWarm(t.allocator, &out, &gl, 3, &drop, 0);
    try t.expectEqualSlices(u16, &.{ 1, 2, 5 }, out.items);
}

test "a rate-grouped spec map holds the global slot of each ready expert of its pool and nothing else" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{ .count = 2 };
    groups.experts[0..2].* = .{ 3, 5 };
    groups.base[1] = 3;
    var gl: GroupedLayer = .{ .groups = groups, .hidden = 0, .inter = 0 };
    gl.slots[0..2].* = .{ 2, 3 };
    gl.slot_base[1] = 2;
    gl.caches[0] = try GroupCache.init(t.allocator, 2, 3);
    gl.caches[1] = try GroupCache.init(t.allocator, 3, 5);
    gl.caches_made = 2;
    defer gl.deinitCaches();
    try t.expectEqual(@as(usize, 8), gl.expertCount());
    var first = try gl.caches[0].resolve(t.allocator, &.{1});
    defer first.deinit(t.allocator);
    var second = try gl.caches[1].resolve(t.allocator, &.{ 0, 3 });
    defer second.deinit(t.allocator);
    var out: [8]i32 = @splat(-2);
    // Admitted but not yet read from the SSD: no GPU read may use the slot.
    try t.expect(refreshGroupedSpecMap(&gl, &out));
    try t.expectEqualSlices(i32, &@as([8]i32, @splat(-1)), &out);
    markResolvedReady(&gl.caches[0], &first);
    markResolvedReady(&gl.caches[1], &second);
    try t.expect(refreshGroupedSpecMap(&gl, &out));
    try t.expectEqualSlices(i32, &.{ -1, 0, -1, 2, -1, -1, 3, -1 }, &out);
    try t.expect(!refreshGroupedSpecMap(&gl, &out));
}

test "spec result is kept only when every id resolved to its gathered slot" {
    const t = std.testing;
    const map = [_]i32{ 3, -1, 0, 7 };
    try t.expect(specMatches(&map, &.{ 0, 2, 3 }, &.{ 3, 0, 7 }, false));
    try t.expect(!specMatches(&map, &.{ 0, 2, 3 }, &.{ 3, 0, 7 }, true));
    try t.expect(!specMatches(&map, &.{ 0, 1 }, &.{ 3, 5 }, false));
    try t.expect(!specMatches(&map, &.{ 0, 2 }, &.{ 3, 1 }, false));
    try t.expect(!specMatches(&map, &.{9}, &.{0}, false));
}

test "a failed spec map refresh leaves no GPU map until a rebuild matches the cache" {
    const t = std.testing;
    var layer = LayerState{ .cache = try GroupCache.init(t.allocator, 2, 4) };
    defer {
        if (layer.spec_slots.ctx != null) _ = mlx.mlx_array_free(layer.spec_slots);
        t.allocator.free(layer.spec_host);
        layer.cache.deinit();
    }
    var first = try layer.cache.resolve(t.allocator, &.{ 0, 1 });
    defer first.deinit(t.allocator);
    markResolvedReady(&layer.cache, &first);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try layer.refreshSpec(t.allocator, s, 0);
    var second = try layer.cache.resolve(t.allocator, &.{ 0, 2 });
    defer second.deinit(t.allocator);
    markResolvedReady(&layer.cache, &second);
    spec_alloc_fail_for_test = true;
    try t.expectError(error.ExpertSpecMapAlloc, layer.refreshSpec(t.allocator, s, 0));
    try t.expect(layer.spec_slots.ctx == null);
    try layer.refreshSpec(t.allocator, s, 0);
    const gpu = mlx.mlx_array_data_int32(layer.spec_slots).?;
    for (layer.spec_host, 0..) |host, e| try t.expectEqual(@max(host, 0), gpu[e]);
    try t.expectEqual(layer.cache.expert_to_slot[2], layer.spec_host[2]);
}

test "the spec map refresh builds the cache-bias penalty only while the bias is on" {
    const t = std.testing;
    var layer = LayerState{ .cache = try GroupCache.init(t.allocator, 2, 4) };
    defer {
        if (layer.spec_slots.ctx != null) _ = mlx.mlx_array_free(layer.spec_slots);
        if (layer.spec_raw.ctx != null) _ = mlx.mlx_array_free(layer.spec_raw);
        if (layer.spec_pen.ctx != null) _ = mlx.mlx_array_free(layer.spec_pen);
        t.allocator.free(layer.spec_host);
        layer.cache.deinit();
    }
    var resolved = try layer.cache.resolve(t.allocator, &.{ 0, 1 });
    defer resolved.deinit(t.allocator);
    markResolvedReady(&layer.cache, &resolved);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try layer.refreshSpec(t.allocator, s, 0);
    try t.expect(layer.spec_pen.ctx == null);
    layer.spec_host[0] = -2;
    try layer.refreshSpec(t.allocator, s, 0.25);
    const pen = mlx.mlx_array_data_float32(layer.spec_pen).?;
    for (layer.spec_host, 0..) |host, e| try t.expectEqual(if (host >= 0) @as(f32, 0) else -0.25, pen[e]);
}

test "expert cache profile: the split spends the uniform bytes, gives the most reused layer more, and caps a layer at its experts" {
    const t = std.testing;
    // Layer 0 keeps reusing deep in its stack, layer 1 only its two hottest, layer 2 in between.
    const deep = [_]u64{ 50, 40, 30, 30, 30, 30, 30, 30, 5 };
    const flat = [_]u64{ 50, 40, 1, 1, 1, 1, 1, 1, 5 };
    const mid = [_]u64{ 50, 40, 20, 10, 5, 2, 1, 1, 5 };
    const counts = [_][]const u64{ &deep, &flat, &mid };
    const mean = [_]u64{ 10, 10, 10 };
    const floor = [_]u64{ 10, 10, 10 };
    var out: [3]u64 = undefined;
    try t.expect(profileAllot(&out, &counts, &mean, &.{ 80, 80, 80 }, &floor, 140));
    try t.expectEqualSlices(u64, &.{ 80, 20, 40 }, &out);

    // Bytes past every layer's experts stay unspent.
    try t.expect(profileAllot(&out, &counts, &mean, &.{ 80, 30, 80 }, &floor, 200));
    try t.expectEqualSlices(u64, &.{ 80, 30, 80 }, &out);

    try t.expect(!profileAllot(&out, &counts, &mean, &.{ 80, 80, 80 }, &floor, 25));
}

test "expert cache profile: a missing file, a wrong layer or expert count, or bad JSON reads as no profile" {
    const t = std.testing;
    const good = "{\"version\":1,\"experts\":2,\"tokens\":9,\"source\":\"x\",\"layers\":[[3,2,1],[4,0,2]]}";
    var p = parseCacheProfile(t.allocator, good, 2, 2) orelse return error.TestExpectedProfile;
    defer p.deinit(t.allocator);
    try t.expectEqualSlices(u64, &.{ 4, 0, 2 }, p.counts[1]);
    try t.expect(parseCacheProfile(t.allocator, good, 3, 2) == null);
    try t.expect(parseCacheProfile(t.allocator, good, 2, 3) == null);
    try t.expect(parseCacheProfile(t.allocator, "{\"version\":2,\"layers\":[[3,2,1],[4,0,2]]}", 2, 2) == null);
    try t.expect(parseCacheProfile(t.allocator, "{\"version\":1,\"layers\":[[3,2,1],[4,-1,2]]}", 2, 2) == null);
    try t.expect(parseCacheProfile(t.allocator, "{\"version\":1,\"layers\":[[3,2,1],[4,0", 2, 2) == null);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    try t.expect(readCacheProfile(t.allocator, path, 2, 2) == null);
    try tmp.dir.writeFile(t.io, .{ .sub_path = cache_profile_file, .data = good });
    var read = readCacheProfile(t.allocator, path, 2, 2) orelse return error.TestExpectedProfile;
    read.deinit(t.allocator);
}

test "expert cache profile: the load line names the split" {
    const t = std.testing;
    var buf: [128]u8 = undefined;
    try t.expectEqualStrings("[expert-stream] slots per layer: profile (212..374)\n", cacheSplitLine(&buf, true, 212, 374));
    try t.expectEqualStrings("[expert-stream] slots per layer: uniform (234)\n", cacheSplitLine(&buf, false, 234, 234));
}

test "expert stream: a slab an engine pass bound is unmapped by its release, though the engine has not waited since" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var operand = try SlabOperand.createFlat(std.testing.allocator, 1 << 16, .float16, 2, gpu);
    const timeouts = slab_release_timeouts.load(.monotonic);
    var sum = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&sum, operand.array, operand.array, mlx.engine.stream()));
    _ = mlx.mlx_array_free(sum);
    operand.destroy(std.testing.allocator, gpu);
    try std.testing.expectEqual(timeouts, slab_release_timeouts.load(.monotonic));
}

test "expert stream: a slab made on the engine's stream is the engine's buffer over the slab's own bytes, and its release asks nothing of MLX" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    const mapped = mlx.engine.mappedTotal();
    var operand = try SlabOperand.createFlat(std.testing.allocator, 1 << 16, .float16, 2, s);
    try std.testing.expectEqual(mapped + (2 << 16), mlx.engine.mappedTotal());
    @memset(std.mem.bytesAsSlice(u16, operand.slotBytes(0)), 0x3c00);
    var sum = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&sum, operand.array, operand.array, s));
    try mlx.check(mlx.mlx_array_eval(sum));
    try std.testing.expectEqual(@as(u16, 0x4000), mlx.mlx_array_data_uint16(sum).?[1]);
    _ = mlx.mlx_array_free(sum);
    const timeouts = slab_release_timeouts.load(.monotonic);
    const calls = mlx.engine.mlxCalls();
    operand.destroy(std.testing.allocator, s);
    try std.testing.expectEqual(calls, mlx.engine.mlxCalls());
    try std.testing.expectEqual(timeouts, slab_release_timeouts.load(.monotonic));
    try std.testing.expectEqual(mapped, mlx.engine.mappedTotal());
}

fn writeGroupedExl3Fixture(dir: std.Io.Dir) !void {
    try writeGroupedExl3FixtureWith(dir, 2);
}

fn writeGroupedExl3FixtureWith(dir: std.Io.Dir, experts_per_group: usize) !void {
    const a = std.testing.allocator;
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try header.append(a, '{');
    try index.appendSlice(a, "{\"weight_map\":{");
    var offset: usize = 0;
    // 2 active layers (layers 1..2), 2 rate groups per layer (group 0: n=32, group 1: n=48).
    const group_n = [_]usize{ 32, 48 };
    for (1..3) |layer| {
        for (0..2) |g| {
            for (0..9) |ci| {
                const c: quant.Component = @fromBackingInt(@intCast(ci));
                const weight = ci % 3 == 0;
                const n = group_n[g];
                const bytes: usize = experts_per_group * (if (weight) 8 * 8 * n * 2 else 128 * 2);
                const key = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{
                    layer,
                    @tagName(quant.projectionOf(c)),
                    g,
                    if (weight) "trellis" else if (ci % 3 == 1) "suh" else "svh",
                });
                defer a.free(key);
                const shape = if (weight)
                    try std.fmt.allocPrint(a, "{d},8,8,{d}", .{ experts_per_group, n })
                else
                    try std.fmt.allocPrint(a, "{d},128", .{experts_per_group});
                defer a.free(shape);
                const sep = if (offset == 0) "" else ",";
                const item = try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{
                    sep,
                    key,
                    if (weight) "U16" else "F16",
                    shape,
                    offset,
                    offset + bytes,
                });
                defer a.free(item);
                try header.appendSlice(a, item);
                const entry = try std.fmt.allocPrint(a, "{s}\"{s}\":\"grouped.safetensors\"", .{ sep, key });
                defer a.free(entry);
                try index.appendSlice(a, entry);
                offset += bytes;
            }
        }
    }
    try header.append(a, '}');
    try index.appendSlice(a, "}}");
    const file = try a.alloc(u8, 8 + header.items.len + offset);
    defer a.free(file);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    for (file[8 + header.items.len ..], 0..) |*byte, i| byte.* = @truncate((i *% 37) +% (i / 19) +% 7);
    try dir.writeFile(std.testing.io, .{ .sub_path = "grouped.safetensors", .data = file });
    try dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
}

test "expert stream: a staged route's range whose record cannot be kept is not left marked" {
    const t = std.testing;
    const live = fill_marks.live.load(.acquire);
    var st: Staged = .{ .layer = 0, .gl = undefined, .groups = 1, .sets = 1 };
    defer for (&st.marks) |*list| list.deinit(t.allocator);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, st.mark(failing.allocator(), 1, .{ 1 << 20, 2 << 20 }));
    // Nothing unmarks a range the route does not hold: left marked, every pass that binds it is refused for good.
    try t.expectEqual(live, fill_marks.live.load(.acquire));
    try t.expect(!fill_marks.snapshot().meets(1 << 20, 1));

    try st.mark(t.allocator, 1, .{ 1 << 20, 2 << 20 });
    try t.expect(fill_marks.snapshot().meets(1 << 20, 1));
    st.unmark(1);
    try t.expectEqual(live, fill_marks.live.load(.acquire));
}

test "expert stream bulkFillGrouped: resident and async warm fill byte-identical grouped slabs with zero bounce" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3Fixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(source_file);

    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 48 };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    // 1. Deferred async resident load via bulkFillGrouped.
    var eng = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
    defer eng.deinit();
    try t.expect(eng.plan.resident);
    try t.expect(eng.canBulkFillGrouped());
    try t.expect(!eng.allResident());
    try eng.startAsyncResidentLoad();
    try eng.awaitAsyncResidentLoad();
    try t.expect(eng.allResident());
    try t.expectEqual(@as(u64, 0), eng.fillStats().bytes_bounced);
    for ([_]u16{ 1, 2 }) |li| {
        const layer = &eng.layers[li];
        const gl = layer.grouped.?;
        for (0..4) |e| {
            const g = gl.groups.groupOf(@intCast(e));
            const local = gl.caches[g].expert_to_slot[e - gl.groups.base[g]];
            try t.expect(local >= 0 and gl.caches[g].ready[@intCast(local)]);
            for (0..quant.component_count) |ci| {
                const span = eng.store.spanAt(li, @intCast(e), ci);
                const got = gl.cacheRegion(&layer.slabs[ci], g, ci, @intCast(local));
                const want = source_file[@intCast(span.offset)..][0..@intCast(span.len)];
                try t.expectEqualSlices(u8, want, got);
            }
        }
    }

    // 2. Async warmCache on a streamed budget with keepScales enabled.
    const streamed_budget = eng.plan.cache_bytes / 2;
    var streamed = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
    defer streamed.deinit();
    try t.expect(!streamed.plan.resident);
    try streamed.keepScales();
    try streamed.startAsyncWarmCache();
    try streamed.warmCache();
    try t.expect(streamed.fill_experts_total > 0);
    try t.expect(streamed.kept.?.read > 0);
    try t.expectEqual(@as(u64, 0), streamed.fillStats().bytes_bounced);
}

test "awaitAsyncWarmCache charges load_clock.cache_ns without double-counting warmCache" {
    const t = std.testing;
    const load_clock = @import("load_clock.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3Fixture(tmp.dir);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];

    const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 48 };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var full = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
    const streamed_budget = full.plan.cache_bytes / 2;
    full.deinit();

    const saved = load_clock.load;
    defer load_clock.load = saved;

    // 1. awaitAsyncWarmCache charges load_clock.cache_ns when joining an active async warm task.
    var eng1 = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
    defer eng1.deinit();
    load_clock.begin();
    try eng1.startAsyncWarmCache();
    try eng1.awaitAsyncWarmCache();
    load_clock.end();
    try t.expect(load_clock.load.cache_ns > 0);

    // 2. No-op awaitAsyncWarmCache and no-op awaitAsyncResidentLoad on a streamed engine charge nothing.
    load_clock.begin();
    try eng1.awaitAsyncWarmCache();
    try eng1.awaitAsyncResidentLoad();
    load_clock.end();
    try t.expectEqual(@as(u64, 0), load_clock.load.cache_ns);

    // 3. warmCache() itself uses the untimed join so callers wrapping warmCache() in load_clock.cacheDone do not double-count.
    var eng2 = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
    defer eng2.deinit();
    load_clock.begin();
    try eng2.startAsyncWarmCache();
    try eng2.warmCache();
    load_clock.end();
    try t.expectEqual(@as(u64, 0), load_clock.load.cache_ns);
}

/// Every slot a rate-grouped pool's map calls ready holds the file's bytes of the expert the map names there.
fn expectReadySlotsHoldTheirExperts(eng: *Engine, source_file: []const u8) !void {
    for (eng.layers, 0..) |*layer, li| {
        if (!layer.active) continue;
        const gl = layer.grouped orelse continue;
        for (0..gl.groups.count) |g| for (gl.caches[g].slot_to_expert, 0..) |local, slot| {
            if (local == std.math.maxInt(u16) or !gl.caches[g].ready[slot]) continue;
            for (0..quant.component_count) |ci| {
                const span = eng.store.spanAt(@intCast(li), gl.groups.base[g] + local, ci);
                const want = source_file[@intCast(span.offset)..][0..@intCast(span.len)];
                try std.testing.expectEqualSlices(u8, want, gl.cacheRegion(&layer.slabs[ci], g, ci, slot)[0..want.len]);
            }
        };
    }
}

/// The grouped fixture streamed with one slot a pool, each pool of both layers holding its group's second expert.
const OneSlotPools = struct {
    tmp: std.testing.TmpDir,
    source_file: []u8,
    s: mlx.mlx_stream,
    eng: Engine,

    fn open(self: *OneSlotPools, allocator: std.mem.Allocator) !void {
        const t = std.testing;
        self.tmp = t.tmpDir(.{});
        errdefer self.tmp.cleanup();
        try writeGroupedExl3Fixture(self.tmp.dir);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try self.tmp.dir.realPath(t.io, &buf)];
        self.source_file = try self.tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(1 << 20));
        errdefer t.allocator.free(self.source_file);
        const geometry: Geometry = .{ .layers = 3, .experts = 4, .hidden = 128, .intermediate = 128, .first_moe_layer = 1, .exl3_n = 48 };
        self.s = mlx.mlx_default_cpu_stream_new();
        errdefer _ = mlx.mlx_stream_free(self.s);
        const whole = blk: {
            var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, self.s, .{ .layout = .exl3_k4, .defer_resident_load = true });
            defer resident.deinit();
            break :blk resident.plan.cache_bytes;
        };
        self.eng = try Engine.initWithOptions(allocator, path, geometry, whole / 2, self.s, .{ .layout = .exl3_k4 });
        errdefer self.eng.deinit();
        for ([_]u16{ 1, 2 }) |li| {
            const gl = self.eng.layers[li].grouped.?;
            for (gl.slots[0..gl.groups.count]) |slots| try t.expectEqual(@as(u32, 1), slots);
            var p = try self.eng.prepareHost(li, &.{ 1, 3 });
            p.deinit();
        }
        self.eng.drainPendingReaders();
    }

    fn close(self: *OneSlotPools) void {
        self.eng.deinit();
        _ = mlx.mlx_stream_free(self.s);
        std.testing.allocator.free(self.source_file);
        self.tmp.cleanup();
    }
};

test "expert stream: multi-rate-group routeMayOverflow reads only active caches, declines under union_within_cache, and prepareHost refuses wide routes" {
    const t = std.testing;
    // 1. union_within_cache = true: no union workspace is created, routeMayOverflow is false without reading
    // uninitialized cache slots past caches_made, prepareDry(..., false) succeeds, and a route overflowing a
    // rate group's pool fails with RouteWiderThanCache.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try writeGroupedExl3Fixture(tmp.dir);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        const geometry: Geometry = .{
            .layers = 3,
            .experts = 4,
            .hidden = 128,
            .intermediate = 128,
            .first_moe_layer = 1,
            .exl3_n = 48,
            .union_within_cache = true,
        };
        const whole = blk: {
            var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
            defer resident.deinit();
            break :blk resident.plan.cache_bytes;
        };
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, whole / 2, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();

        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);
        const gl = eng.layers[1].grouped.?;
        try t.expectEqual(@as(usize, 2), gl.caches_made);
        for (gl.caches[gl.caches_made..]) |*uninit| uninit.slot_to_expert = &.{};

        try t.expect(!eng.routeMayOverflow(1, 1));
        try t.expect(!eng.routeMayOverflow(1, 2));

        var dry = try eng.prepareDry(1, &.{ 0, 2 }, false);
        defer dry.deinit();
        try t.expect(!dry.workspace);
        try t.expectEqualSlices(u16, &.{ 0, 1 }, dry.remapped);
        try t.expectError(error.ExpertDryNoWorkspace, eng.prepareDry(1, &.{ 0, 2 }, true));

        // Fitting route (1 expert per 1-slot group) succeeds; wide route (2 experts in 1-slot group 0) fails.
        var ok = try eng.prepareHost(1, &.{ 0, 2 });
        ok.deinit();
        eng.drainPendingReaders();
        try t.expectError(error.RouteWiderThanCache, eng.prepareHost(1, &.{ 0, 1 }));

        // layerPools exposes exact per-group capacity and membership.
        const pools = eng.layerPools(1);
        try t.expectEqual(@as(usize, 2), pools.groupCount());
        try t.expectEqual(@as(u32, 1), pools.slotsOf(0));
        try t.expectEqual(@as(u32, 1), pools.slotsOf(1));
        try t.expectEqual(@as(u32, 1), pools.minSlots());
        try t.expectEqual(@as(u8, 0), pools.groupOf(0));
        try t.expectEqual(@as(u8, 0), pools.groupOf(1));
        try t.expectEqual(@as(u8, 1), pools.groupOf(2));
        try t.expectEqual(@as(u8, 1), pools.groupOf(3));
    }

    // 2. union_within_cache = false with grouped_union present: routeMayOverflow must not inspect uninitialized
    // gl.caches[caches_made..] slots, and must report overflow only when picks can exceed a group's pool.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const gl = fx.eng.layers[1].grouped.?;
        try t.expectEqual(@as(usize, 2), gl.caches_made);
        for (gl.caches[gl.caches_made..]) |*uninit| uninit.slot_to_expert = &.{};
        // Both active pools hold 1 slot, so 1 pick cannot overflow either pool; poisoned tail has len 0.
        try t.expect(!fx.eng.routeMayOverflow(1, 1));
        try t.expect(fx.eng.routeMayOverflow(1, 2));
    }
}

test "expert stream a warm that fails before its read leaves each ready slot the bytes of its expert, kept scales included" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    // The scales of the experts the next warm picks are kept, so that warm copies them into the slots it takes.
    try eng.keepScales();
    for ([_]u16{ 1, 2 }) |li| {
        var p = try eng.prepareHost(li, &.{ 0, 2 });
        p.deinit();
        p = try eng.prepareHost(li, &.{ 1, 3 });
        p.deinit();
    }
    eng.drainPendingReaders();
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // Layer 2 cannot begin its fill: the warm ends after layer 1's slots are taken and before anything is read.
    _ = try eng.layers[2].slabs[0].slab.?.tryBeginFill();
    try t.expectError(error.SlabFilling, eng.warmCache());
    abortFill(&eng.layers[2].slabs[0]);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream a route that runs out of memory at any allocation leaves each ready slot the bytes of its expert" {
    const t = std.testing;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    try eng.keepScales();
    var k: usize = 0;
    while (true) : (k += 1) {
        // Each pool holds its group's second expert and both experts' scales are kept, so the route to the first
        // ones copies their scales into the slots it takes.
        for ([_][]const u16{ &.{ 0, 2 }, &.{ 1, 3 } }) |held| {
            var p = try eng.prepareHost(1, held);
            p.deinit();
        }
        eng.drainPendingReaders();
        // No list grows in place, so each growth is one of the allocations that fail.
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        var route = eng.prepareHost(1, &.{ 0, 2 });
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (route) |*p| p.deinit() else |_| {}
        eng.drainPendingReaders();
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "expert stream a prefetch whose read fails leaves each ready slot the bytes of its expert" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    try eng.startPrefetch(PrefetchCredit.unmetered);
    const layer: u16 = 1;
    // The rows want experts 0 and 2: each takes its pool's one slot. Expert 0 is read, and expert 2's read fails.
    const bad_index = (@as(usize, layer) * 4 + 2) * quant.component_count;
    const spans = eng.store.quantized.?.spans;
    const good = spans[bad_index];
    spans[bad_index] = .{ .file = good.file, .offset = 1 << 40, .len = good.len };
    eng.prefetch(layer, &.{ 0, 2 }, &.{ 2, 1 }, 1, 2, 2);
    eng.prefetchWait(layer);
    spans[bad_index] = good;
    const pf = eng.prefetcher.?;
    try t.expectEqual(@as(u64, 1), pf.jobs_queued.load(.monotonic));
    try t.expectEqual(@as(u64, 0), pf.jobs_run.load(.monotonic));
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prepareDry: quantized uniform MXFP4 supports cache and workspace slabs with zero fills" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try quant.writeTinyMxfp4IndividualCheckpoint(t.allocator, tmp.dir, 2, 32, 32);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(t.io, &path_buf);
    const geometry = Geometry{ .layers = 2, .experts = 2, .hidden = 32, .intermediate = 32, .first_moe_layer = 1 };
    const per_expert = try mxfp4ExpertBytes(32, 32);
    var engine = try Engine.initWithOptions(t.allocator, path_buf[0..n], geometry, per_expert, mlx.gpuStream(), .{
        .io_workers = 1,
        .bounce_size = 1 << 20,
        .layout = .mxfp4_individual,
    });
    defer engine.deinit();

    var cache_route = try engine.prepareDry(1, &.{ 0, 1 }, false);
    defer cache_route.deinit();
    try t.expect(cache_route.quantized);
    try t.expect(!cache_route.workspace);
    try t.expect(!cache_route.owns_quant_views);
    try t.expectEqual(@as(u64, 0), engine.fill_bytes_total);
    for ([_]quant.Component{ .gate_w, .gate_s, .up_w, .up_s, .down_w, .down_s }) |c| {
        try t.expect(cache_route.quantOperand(c).ctx != null);
    }

    var union_route = try engine.prepareDry(1, &.{ 0, 1 }, true);
    defer union_route.deinit();
    try t.expect(union_route.quantized);
    try t.expect(union_route.workspace);
    try t.expect(union_route.owns_quant_views);
    try t.expectEqual(@as(u64, 0), engine.fill_bytes_total);
    for ([_]quant.Component{ .gate_w, .gate_s, .up_w, .up_s, .down_w, .down_s }) |c| {
        try t.expect(union_route.quantOperand(c).ctx != null);
    }
}

test "FillTxn: partial beginSlabs failure, pre-barrier restore vs post-barrier invalidate, lease rollback, and markRange OOM" {
    const t = std.testing;
    const base_marks = fill_marks.live.load(.acquire);

    // Build 4 standalone PageSlabs wrapped as present SlabOperands (no MLX needed).
    var slabs: [4]SlabOperand = undefined;
    var made: usize = 0;
    defer for (slabs[0..made]) |*op| op.slab.?.destroy();
    while (made < slabs.len) : (made += 1) {
        const s = try io_mod.PageSlab.create(t.allocator, io_mod.align_bytes);
        slabs[made] = .{ .present = true, .slab = s, .stride = io_mod.align_bytes, .count = 1 };
    }

    // 1. beginSlabs hitting SlabLeased on slab 2 aborts slabs 0..1 immediately and leaves zero fill_marks.
    _ = try slabs[2].slab.?.tryBeginFill();
    _ = try slabs[2].slab.?.publish();
    const blocker = try slabs[2].slab.?.lease();
    {
        var txn = FillTxn.init(t.allocator, null);
        defer txn.deinit();
        try t.expectError(error.SlabLeased, txn.beginSlabs(&slabs, .all));
        try t.expectEqual(io_mod.SlabState.reclaimable, slabs[0].slab.?.stateOf());
        try t.expectEqual(io_mod.SlabState.reclaimable, slabs[1].slab.?.stateOf());
        try t.expectEqual(io_mod.SlabState.leased, slabs[2].slab.?.stateOf());
        try t.expectEqual(io_mod.SlabState.free, slabs[3].slab.?.stateOf());
        try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    }
    try slabs[2].slab.?.release(blocker);
    try slabs[2].slab.?.retire();

    // 2. Rollback BEFORE markIoStarted restores both .touched (age_log) and .full (miss) caches cleanly.
    var cache = try GroupCache.init(t.allocator, 2, 4);
    defer cache.deinit();
    var warm = try cache.resolve(t.allocator, &.{ 0, 1 });
    defer warm.deinit(t.allocator);
    markResolvedReady(&cache, &warm);
    var before = try CacheSnapshot.take(t.allocator, &cache);
    defer before.deinit(t.allocator);

    var age_log: std.ArrayList(AgedSlot) = .empty;
    defer age_log.deinit(t.allocator);
    {
        var txn = FillTxn.init(t.allocator, &age_log);
        defer txn.deinit();
        try txn.captureUndo(&cache, &.{ 1, 0 }, null);
        var hit = try cache.resolve(t.allocator, &.{ 1, 0 });
        hit.deinit(t.allocator);
        _ = try txn.beginSlabs(&slabs, .all);
        try t.expectEqual(io_mod.SlabState.filling, slabs[0].slab.?.stateOf());
        // Drop without commit -> restores touched ages and aborts slabs.
    }
    try expectCacheIs(&before, &cache);
    for (&slabs) |*op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    {
        var txn = FillTxn.init(t.allocator, &age_log);
        defer txn.deinit();
        try txn.captureUndo(&cache, &.{2}, null);
        var miss = try cache.resolve(t.allocator, &.{2});
        miss.deinit(t.allocator);
        try t.expect(cache.expert_to_slot[2] >= 0);
        _ = try txn.beginSlabs(&slabs, .all);
        // Drop without markIoStarted or commit -> restores full snapshot cleanly.
    }
    try expectCacheIs(&before, &cache);
    for (&slabs) |*op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    // 3. Rollback AFTER markIoStarted invalidates unready slots instead of restoring old map over overwritten bytes.
    {
        var txn = FillTxn.init(t.allocator, &age_log);
        defer txn.deinit();
        try txn.captureUndo(&cache, &.{2}, null);
        var miss = try cache.resolve(t.allocator, &.{2});
        miss.deinit(t.allocator);
        const set_idx = try txn.beginSlabs(&slabs, .all);
        txn.markIoStarted();
        // Simulate publishAndLease succeeding before a later failure -> leases must also be released on rollback.
        try txn.publishAndLease(set_idx);
        for (&slabs) |*op| try t.expectEqual(io_mod.SlabState.leased, op.slab.?.stateOf());
    }
    // Slot 0 (evicted for expert 2 and overwritten) MUST be empty, NOT restored as ready expert 0; slot 1 stays ready!
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[0]);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[2]);
    try t.expect(!cache.ready[0]);
    try t.expectEqual(@as(i32, 1), cache.expert_to_slot[1]);
    try t.expect(cache.ready[1]);
    for (&slabs) |*op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));

    // 4. markRange reserves capacity before adding to fill_marks (no leak on OOM) and removes marks on rollback.
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    {
        var txn = FillTxn.init(failing.allocator(), null);
        defer txn.deinit();
        try t.expectError(error.OutOfMemory, txn.markRange(.{ 4 << 20, 5 << 20 }));
        try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    }
    {
        var txn = FillTxn.init(t.allocator, null);
        defer txn.deinit();
        try txn.markRange(.{ 4 << 20, 5 << 20 });
        try t.expect(fill_marks.snapshot().meets(4 << 20, 1));
    }
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    try t.expect(!fill_marks.snapshot().meets(4 << 20, 1));

    // 5. Explicit rollback() + deinit() is strictly idempotent: deinit() does not re-restore caches or double-abort.
    {
        var txn = FillTxn.init(t.allocator, &age_log);
        defer txn.deinit();
        try txn.captureUndo(&cache, &.{3}, null);
        var miss = try cache.resolve(t.allocator, &.{3});
        miss.deinit(t.allocator);
        _ = try txn.beginSlabs(&slabs, .all);
        txn.rollback();
        try t.expectEqual(@as(i32, -1), cache.expert_to_slot[3]);
        for (&slabs) |*op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
        // Mutate cache after explicit rollback; deinit() must NOT clobber the new state.
        var after_rb = try cache.resolve(t.allocator, &.{3});
        defer after_rb.deinit(t.allocator);
        markResolvedReady(&cache, &after_rb);
        try t.expect(cache.expert_to_slot[3] >= 0 and cache.ready[@intCast(cache.expert_to_slot[3])]);
    }
    try t.expect(cache.expert_to_slot[3] >= 0 and cache.ready[@intCast(cache.expert_to_slot[3])]);

    // 6. commit() removes fill_marks and makes deinit() a strict rollback no-op (leases stay held).
    var committed_held: [HELD_MAX]?HeldLease = @splat(null);
    {
        var txn = FillTxn.init(t.allocator, &age_log);
        defer txn.deinit();
        const set_idx = try txn.beginSlabs(&slabs, .all);
        try txn.markRange(.{ 6 << 20, 7 << 20 });
        try txn.publishAndLease(set_idx);
        committed_held = txn.commit();
    }
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    for (&slabs) |*op| try t.expectEqual(io_mod.SlabState.leased, op.slab.?.stateOf());
    releaseHeld(&committed_held);
    for (&slabs) |*op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());

    // 7. publishAndLease mid-set OOM releases leased slabs 0..k-1, retires ready slab k, and aborts filling slabs k+1..end.
    {
        var lease_fail = std.testing.FailingAllocator.init(t.allocator, .{});
        var oom_slabs: [4]SlabOperand = undefined;
        var oom_made: usize = 0;
        defer for (oom_slabs[0..oom_made]) |*op| op.slab.?.destroy();
        while (oom_made < oom_slabs.len) : (oom_made += 1) {
            const s = try io_mod.PageSlab.create(lease_fail.allocator(), io_mod.align_bytes);
            oom_slabs[oom_made] = .{ .present = true, .slab = s, .stride = io_mod.align_bytes, .count = 1 };
        }
        {
            var txn = FillTxn.init(t.allocator, null);
            defer txn.deinit();
            const set_idx = try txn.beginSlabs(&oom_slabs, .all);
            lease_fail.fail_index = lease_fail.alloc_index + 2;
            defer lease_fail.fail_index = std.math.maxInt(usize);
            try t.expectError(error.OutOfMemory, txn.publishAndLease(set_idx));
            try t.expectEqual(io_mod.SlabState.leased, oom_slabs[0].slab.?.stateOf());
            try t.expectEqual(io_mod.SlabState.leased, oom_slabs[1].slab.?.stateOf());
            try t.expectEqual(io_mod.SlabState.ready, oom_slabs[2].slab.?.stateOf());
            try t.expectEqual(io_mod.SlabState.filling, oom_slabs[3].slab.?.stateOf());
        }
        for (&oom_slabs) |*op| {
            try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
            try t.expectEqual(@as(usize, 0), op.slab.?.readerCount());
        }
        try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    }
}

test "expert stream stageEnd partial lease OOM releases leases, aborts remaining slabs, and does not double-abort on deinit" {
    const t = std.testing;
    const base_marks = fill_marks.live.load(.acquire);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // Fresh grouped_union slabs have zero live-lease capacity, so failing the 3rd allocation in stageEnd fails
    // PageSlab.lease() mid-loop after layer.slabs and the first 2 grouped_union slabs are already leased.
    try t.expectEqual(@as(usize, 0), eng.grouped_union[0].slab.?.live.capacity);

    // Reset caches so requesting all 4 experts both admits misses into layer.slabs (st.admitted.len == 2)
    // and spills into grouped_union (st.sets == 2).
    gl.resetCaches();
    var p = try eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3 });
    defer p.deinit();
    try t.expectEqual(@as(usize, 2), p.staged.?.sets);
    try t.expectEqual(@as(usize, 2), p.staged.?.admitted.items.len);
    try eng.stageScales(&p);
    for (0..p.staged.?.groups) |g| try eng.stageGroup(&p, g);

    failing.fail_index = failing.alloc_index + 2;
    const end_res = eng.stageEnd(&p);
    failing.fail_index = std.math.maxInt(usize);
    try t.expectError(error.OutOfMemory, end_res);

    // stageEnd must mark Staged as ended so p.deinit() does not double-abort, release all partial leases,
    // abort remaining filling slabs, and never promote unready slots on error.
    try t.expect(p.staged.?.ended);
    for (layer.slabs) |op| {
        try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
        try t.expectEqual(@as(usize, 0), op.slab.?.readerCount());
    }
    for (eng.grouped_union) |op| {
        try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
        try t.expectEqual(@as(usize, 0), op.slab.?.readerCount());
    }
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    for (gl.caches[0..gl.groups.count]) |*cache| {
        for (cache.ready) |flag| try t.expect(!flag);
    }
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // Calling stageEnd again is a no-op, and subsequent wide routes work cleanly.
    try eng.stageEnd(&p);
    var ok = try eng.prepareHostWide(1, &.{ 0, 1, 2, 3 });
    ok.deinit();
    eng.drainPendingReaders();
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prepareSplit hitting SlabLeased mid-acquisition wedges zero slabs and preserves caches" {
    const t = std.testing;
    const base_marks = fill_marks.live.load(.acquire);
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    const layer = &eng.layers[1];
    const gl = layer.grouped.?;

    // Snapshot layer 1's warm caches (holding experts 1 and 3) before inducing SlabLeased on sets[1].
    var snap0 = try CacheSnapshot.take(t.allocator, &gl.caches[0]);
    defer snap0.deinit(t.allocator);
    var snap1 = try CacheSnapshot.take(t.allocator, &gl.caches[1]);
    defer snap1.deinit(t.allocator);

    // Lease grouped_union[3] directly (not in eng.pending, so drainPendingReaders won't drop it).
    // Requesting all 4 experts overflows both 1-slot pools -> prepareSplit needs sets[0] (layer.slabs) and sets[1] (grouped_union).
    const blocker_slab = eng.grouped_union[3].slab.?;
    _ = try blocker_slab.tryBeginFill();
    _ = try blocker_slab.publish();
    const blocker_lease = try blocker_slab.lease();

    try t.expectError(error.SlabLeased, eng.prepareHostStaged(1, &.{ 0, 1, 2, 3 }));

    // ZERO slabs in sets[0] or sets[1] may remain wedged in .filling, and zero fill_marks may leak!
    for (layer.slabs) |op| try t.expect(op.slab.?.stateOf() != .filling);
    for (eng.grouped_union) |op| try t.expect(op.slab.?.stateOf() != .filling);
    try t.expectEqual(io_mod.SlabState.leased, blocker_slab.stateOf());
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    // Nothing was written to cache slabs before SlabLeased, so pre-call caches stay intact!
    try expectCacheIs(&snap0, &gl.caches[0]);
    try expectCacheIs(&snap1, &gl.caches[1]);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // Release the blocker and confirm subsequent wide fills succeed cleanly.
    try blocker_slab.release(blocker_lease);
    try blocker_slab.retire();
    var p = try eng.prepareHostWide(1, &.{ 0, 1, 2, 3 });
    p.deinit();
    eng.drainPendingReaders();
    try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream prepareHostStagedRanged OOM sweep leaves zero wedged slabs, zero leaked marks, and consistent ready slots" {
    const t = std.testing;
    const base_marks = fill_marks.live.load(.acquire);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();
    const eng = &fx.eng;
    try eng.keepScales();
    var k: usize = 0;
    while (true) : (k += 1) {
        for ([_][]const u16{ &.{ 0, 2 }, &.{ 1, 3 } }) |held| {
            var p = try eng.prepareHost(1, held);
            p.deinit();
        }
        eng.drainPendingReaders();
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        var route = eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3 });
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (route) |*p| p.deinit() else |_| {}
        eng.drainPendingReaders();
        for (eng.layers[1].slabs) |op| try t.expect(op.slab.?.stateOf() != .filling);
        for (eng.grouped_union) |op| try t.expect(op.slab.?.stateOf() != .filling);
        try t.expectEqual(base_marks, fill_marks.live.load(.acquire));
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "expert stream installAliasedLayers rolls back cleanly on buildCacheBank failure and OOM with zero UAF or double-free" {
    const t = std.testing;
    const plan_bytes = blk: {
        var probe: OneSlotPools = undefined;
        try probe.open(t.allocator);
        defer probe.close();
        break :blk probe.eng.aliasPlan(1, null).total_bytes;
    };
    const tail_raw = try std.posix.mmap(
        null,
        @intCast(io_mod.pageRoundUp(plan_bytes)),
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(tail_raw);
    const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

    // 1. Fail buildCacheBank on layer 1 (0th staged) and on layer 2 (after layer 1 staged) -> all layers untouched.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        for ([_]usize{ 0, 1 }) |fail_after| {
            const orig_slabs_1 = eng.layers[1].slabs.ptr;
            const orig_slabs_2 = eng.layers[2].slabs.ptr;
            alias_bank_fail_after_for_test = fail_after;
            defer alias_bank_fail_after_for_test = null;
            try t.expectError(error.AliasCacheBankFailed, eng.installAliasedLayers(1, tail));
            for ([_]u16{ 1, 2 }) |li| {
                try t.expect(!eng.layers[li].aliased);
                try t.expectEqual(@as(usize, 0), eng.layers[li].alias_slices.len);
            }
            try t.expectEqual(orig_slabs_1, eng.layers[1].slabs.ptr);
            try t.expectEqual(orig_slabs_2, eng.layers[2].slabs.ptr);
            try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        }
        // Subsequent install succeeds and preserves all warm slab bytes in the aliased tail.
        try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));
        for ([_]u16{ 1, 2 }) |li| try t.expect(eng.layers[li].aliased);
        try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
        eng.releaseAliasedLayers();
    }

    // 2. OOM sweep across every allocation in installAliasedLayers under std.testing.allocator leak/double-free checks.
    {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{});
        var fx: OneSlotPools = undefined;
        try fx.open(failing.allocator());
        defer fx.close();
        const eng = &fx.eng;
        var k: usize = 0;
        while (true) : (k += 1) {
            failing.has_induced_failure = false;
            failing.resize_fail_index = failing.resize_index;
            failing.fail_index = failing.alloc_index + k;
            const res = eng.installAliasedLayers(1, tail);
            failing.fail_index = std.math.maxInt(usize);
            failing.resize_fail_index = std.math.maxInt(usize);
            if (res) |installed| {
                try t.expectEqual(@as(usize, 2), installed);
                try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
                eng.releaseAliasedLayers();
                break;
            } else |_| {
                for ([_]u16{ 1, 2 }) |li| {
                    try t.expect(!eng.layers[li].aliased);
                    try t.expectEqual(@as(usize, 0), eng.layers[li].alias_slices.len);
                }
                try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
            }
            if (!failing.has_induced_failure) break;
        }
        try t.expect(k > 0);
    }

    // 3. When grouped_union did not exist beforehand, both 0-layer fit and buildCacheBank failure roll back created_union.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();
        const eng = &fx.eng;
        eng.dropUnion();
        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);

        // Tail smaller than one layer installs 0 layers and tears down the union created by the transaction.
        try t.expectEqual(@as(usize, 0), try eng.installAliasedLayers(1, tail[0..io_mod.align_bytes]));
        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);

        // buildCacheBank failure after staging layer 1 tears down both layer 1's staging and created_union.
        alias_bank_fail_after_for_test = 1;
        defer alias_bank_fail_after_for_test = null;
        try t.expectError(error.AliasCacheBankFailed, eng.installAliasedLayers(1, tail));
        try t.expectEqual(@as(usize, 0), eng.grouped_union.len);
        for ([_]u16{ 1, 2 }) |li| try t.expect(!eng.layers[li].aliased);
    }
}

test "expert stream acquireAliasLease leaves zero layers borrowed or wiped on arenaTakeLease failure or OOM" {
    const t = std.testing;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    const plan_bytes = blk: {
        var probe: OneSlotPools = undefined;
        try probe.open(t.allocator);
        defer probe.close();
        break :blk probe.eng.aliasPlan(1, null).total_bytes;
    };
    const tail_raw = try std.posix.mmap(
        null,
        @intCast(io_mod.pageRoundUp(plan_bytes)),
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(tail_raw);
    const tail: []align(io_mod.align_bytes) u8 = @alignCast(tail_raw);

    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer {
        fx.eng.releaseAliasedLayers();
        fx.close();
    }
    const eng = &fx.eng;
    try t.expectEqual(@as(usize, 2), try eng.installAliasedLayers(1, tail));

    // Snapshot every group's cache across both aliased layers.
    var snaps: [2][2]CacheSnapshot = undefined;
    for ([_]u16{ 1, 2 }, 0..) |li, idx| {
        const gl = eng.layers[li].grouped.?;
        snaps[idx][0] = try CacheSnapshot.take(t.allocator, &gl.caches[0]);
        snaps[idx][1] = try CacheSnapshot.take(t.allocator, &gl.caches[1]);
        eng.layers[li].spec_dirty = false;
    }
    defer for (&snaps) |*pair| {
        pair[0].deinit(t.allocator);
        pair[1].deinit(t.allocator);
    };

    // 1. Direct arenaTakeLease failure (no static arena mapped -> error.TensorUnsupported): zero layers mutated.
    try t.expect(!core.arenaLeaseHeld());
    try t.expectError(error.TensorUnsupported, eng.acquireAliasLease());
    for ([_]u16{ 1, 2 }, 0..) |li, idx| {
        const layer = &eng.layers[li];
        const gl = layer.grouped.?;
        try t.expect(!layer.borrowed);
        try t.expect(!layer.spec_dirty);
        try t.expectEqual(@as(usize, 0), layer.saved.len);
        try expectCacheIs(&snaps[idx][0], &gl.caches[0]);
        try expectCacheIs(&snaps[idx][1], &gl.caches[1]);
    }
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);

    // 2. OOM at every allocation during acquireAliasLease (including mid-way after layer 1's saved slice): zero layers mutated.
    var k: usize = 0;
    while (true) : (k += 1) {
        failing.has_induced_failure = false;
        failing.resize_fail_index = failing.resize_index;
        failing.fail_index = failing.alloc_index + k;
        const outcome = eng.acquireAliasLease();
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        if (failing.has_induced_failure) {
            try t.expectError(error.OutOfMemory, outcome);
        } else {
            try t.expectError(error.TensorUnsupported, outcome);
        }
        for ([_]u16{ 1, 2 }, 0..) |li, idx| {
            const layer = &eng.layers[li];
            const gl = layer.grouped.?;
            try t.expect(!layer.borrowed);
            try t.expect(!layer.spec_dirty);
            try t.expectEqual(@as(usize, 0), layer.saved.len);
            try expectCacheIs(&snaps[idx][0], &gl.caches[0]);
            try expectCacheIs(&snaps[idx][1], &gl.caches[1]);
        }
        if (!failing.has_induced_failure) break;
    }
    try t.expect(k > 0);
}

test "expert stream probeReadRate on a warmed cache never restores stale metadata over overwritten slabs" {
    const t = std.testing;
    var fx: OneSlotPools = undefined;
    try fx.open(t.allocator);
    defer fx.close();
    const eng = &fx.eng;
    eng.warm_done_async = true;
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
    const probe = try eng.probeReadRate();
    try t.expect(probe.max_bps > 0);
    try t.expect(!eng.warm_done_async);
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
    try eng.warmCache();
    try expectReadySlotsHoldTheirExperts(eng, fx.source_file);
}

test "expert stream: unranked warmCache and probeReadRate fit within rate-group pools under union_within_cache" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3FixtureWith(tmp.dir, 4);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(2 << 20));
    defer t.allocator.free(source_file);

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const geometry: Geometry = .{
        .layers = 3,
        .experts = 8,
        .hidden = 128,
        .intermediate = 128,
        .first_moe_layer = 1,
        .exl3_n = 48,
        .union_within_cache = true,
    };
    const whole = blk: {
        var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
        defer resident.deinit();
        break :blk resident.plan.cache_bytes;
    };
    const streamed_budget = whole / 2;

    // 1. Bulk warm path (sync warmCache + probeReadRate before warm): warm_count (3) > gl.slots[0] (2) and probe width (8) > gl.slots[g].
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();
        try t.expect(eng.warm_usage == null);
        try t.expect(eng.canBulkFillGrouped());
        const gl1 = eng.layers[1].grouped.?;
        try t.expectEqual(@as(u16, 3), eng.warmSlotsPerLayer());
        try t.expectEqual(@as(u32, 2), gl1.slots[0]);
        try t.expectEqual(@as(u32, 2), gl1.slots[1]);

        const probe = try eng.probeReadRate();
        try t.expect(probe.max_bps > 0);
        // Probe on an empty cache restores all slots to empty.
        for (0..gl1.groups.count) |g| {
            for (gl1.caches[g].ready) |r| try t.expect(!r);
        }

        const bounced_before = eng.fillStats().bytes_bounced;
        try eng.warmCache();
        try t.expect(eng.bulk_bytes_read > 0);
        try t.expectEqual(bounced_before, eng.fillStats().bytes_bounced);
        try expectReadySlotsHoldTheirExperts(&eng, source_file);
        for ([_]u16{ 1, 2 }) |li| {
            const gl = eng.layers[li].grouped.?;
            // 2 slots in group 0 (experts 0, 1) and 1 slot in group 1 (expert 4).
            try t.expect(gl.caches[0].expert_to_slot[0] >= 0 and gl.caches[0].ready[@intCast(gl.caches[0].expert_to_slot[0])]);
            try t.expect(gl.caches[0].expert_to_slot[1] >= 0 and gl.caches[0].ready[@intCast(gl.caches[0].expert_to_slot[1])]);
            try t.expect(gl.caches[1].expert_to_slot[0] >= 0 and gl.caches[1].ready[@intCast(gl.caches[1].expert_to_slot[0])]);
            // Hits without any SSD read.
            const before = eng.fill_bytes_total;
            var hit = try eng.prepareHost(li, &.{ 0, 1, 4 });
            hit.deinit();
            try t.expectEqual(before, eng.fill_bytes_total);
        }
    }

    // 2. Async bulk warm path (startAsyncWarmCache + warmCache).
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();
        try eng.startAsyncWarmCache();
        try eng.warmCache();
        try t.expect(eng.bulk_bytes_read > 0);
        try expectReadySlotsHoldTheirExperts(&eng, source_file);
    }

    // 3. Per-layer warmCache fallback loop (canBulkFillGrouped() == false via tile_major on a non-pair-major fixture).
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4, .tile_major = true });
        defer eng.deinit();
        try t.expect(!eng.canBulkFillGrouped());
        try eng.warmCache();
        try t.expectEqual(@as(u64, 0), eng.bulk_bytes_read);
        for ([_]u16{ 1, 2 }) |li| {
            const before = eng.fill_bytes_total;
            var hit = try eng.prepareHost(li, &.{ 0, 1, 4 });
            hit.deinit();
            try t.expectEqual(before, eng.fill_bytes_total);
        }
    }
}

test "expert stream: warm_cache_only clamps uncached picks per rate group with zero SSD fills and restores normal fills when off" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3FixtureWith(tmp.dir, 4);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(2 << 20));
    defer t.allocator.free(source_file);

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const geometry: Geometry = .{
        .layers = 3,
        .experts = 8,
        .hidden = 128,
        .intermediate = 128,
        .first_moe_layer = 1,
        .exl3_n = 48,
        .union_within_cache = true,
    };
    const whole = blk: {
        var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
        defer resident.deinit();
        break :blk resident.plan.cache_bytes;
    };
    const streamed_budget = whole / 2;

    // 1. Grouped union_within_cache engine: clamping keeps every pick inside its rate-group pool with 0 SSD reads.
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();
        try eng.warmCache();

        eng.setWarmCacheOnly(true);
        defer eng.setWarmCacheOnly(false);

        const all_experts = [_]u16{ 0, 1, 2, 3, 4, 5, 6, 7 };
        for ([_]u16{ 1, 2 }) |li| {
            const gl = eng.layers[li].grouped.?;
            const fill_before = eng.fill_bytes_total;
            const misses_before = eng.layers[li].stats.misses;
            var prep = try eng.prepareHost(li, &all_experts);
            defer prep.deinit();
            try t.expectEqual(fill_before, eng.fill_bytes_total);
            try t.expectEqual(misses_before, eng.layers[li].stats.misses);
            try t.expect(!prep.workspace);
            for (all_experts, prep.remapped) |orig, slot| {
                const g = gl.groups.groupOf(orig);
                const lo = gl.slot_base[g];
                const hi = lo + gl.slots[g];
                try t.expect(slot >= lo and slot < hi);
                try t.expect(gl.caches[g].ready[slot - lo]);
            }
            // Already-cached experts keep their exact slots.
            try t.expectEqual(@as(u16, @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[0])))), prep.remapped[0]);
            try t.expectEqual(@as(u16, @intCast(gl.slot_base[0] + @as(u32, @intCast(gl.caches[0].expert_to_slot[1])))), prep.remapped[1]);
            try t.expectEqual(@as(u16, @intCast(gl.slot_base[1] + @as(u32, @intCast(gl.caches[1].expert_to_slot[0])))), prep.remapped[4]);
        }
        try expectReadySlotsHoldTheirExperts(&eng, source_file);

        // Out-of-range expert ids are still rejected instead of clamped to a cached expert.
        try t.expectError(error.ExpertOutOfRange, eng.prepareHost(1, &.{8}));

        // Speculative route map rejects uncached picks even after clamping, and matches when all picks are ready.
        const spec = (try eng.specGrouped(1)).?;
        var mixed = try eng.prepareHost(1, &.{ 0, 2, 4 });
        try t.expect(!specMatches(spec.host, &.{ 0, 2, 4 }, mixed.remapped, mixed.workspace));
        mixed.deinit();
        var hit_only = try eng.prepareHost(1, &.{ 0, 1, 4 });
        try t.expect(specMatches(spec.host, &.{ 0, 1, 4 }, hit_only.remapped, hit_only.workspace));
        hit_only.deinit();

        // Background prefetch is suppressed while warm_cache_only is enabled and resumes when disabled.
        try eng.startPrefetch(PrefetchCredit.unmetered);
        const pf = eng.prefetcher.?;
        const queued_before = pf.jobs_queued.load(.monotonic);
        eng.prefetch(1, &.{ 2, 5 }, &.{ 2, 1 }, 1, 2, 2);
        try t.expectEqual(queued_before, pf.jobs_queued.load(.monotonic));
        eng.setWarmCacheOnly(false);
        eng.prefetch(1, &.{ 2, 5 }, &.{ 2, 1 }, 1, 2, 2);
        eng.prefetchWait(1);
        try t.expect(pf.jobs_queued.load(.monotonic) > queued_before);
        eng.setWarmCacheOnly(true);

        // Turning warm_cache_only off resumes normal SSD fills.
        eng.setWarmCacheOnly(false);
        const fill_before = eng.fill_bytes_total;
        var miss = try eng.prepareHost(1, &.{ 3, 6 });
        miss.deinit();
        try t.expect(eng.fill_bytes_total > fill_before);
    }

    // 2. Grouped engine with union workspace (`prepareHostWide`, `prepareHostStaged`, `prepareHostStagedRanged`):
    //    warm_cache_only avoids union spill and SSD reads.
    {
        var geo_union = geometry;
        geo_union.union_within_cache = false;
        var eng = try Engine.initWithOptions(t.allocator, path, geo_union, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();
        try eng.warmCache();

        eng.setWarmCacheOnly(true);
        defer eng.setWarmCacheOnly(false);

        const fill_before = eng.fill_bytes_total;
        {
            var wide_prep = try eng.prepareHostWide(1, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
            defer wide_prep.deinit();
            try t.expectEqual(fill_before, eng.fill_bytes_total);
            try t.expect(!wide_prep.workspace);
        }

        {
            var staged_prep = try eng.prepareHostStaged(1, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
            defer staged_prep.deinit();
            try t.expect(!staged_prep.workspace);
            try t.expectEqual(@as(u64, 0), staged_prep.staged.?.misses);
            var unused_ctx: u8 = 0;
            try eng.fillStaged(&staged_prep, &unused_ctx, Engine.noReady);
            try t.expectEqual(fill_before, eng.fill_bytes_total);
        }

        {
            var ranged_prep = try eng.prepareHostStagedRanged(1, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
            defer ranged_prep.deinit();
            try t.expect(!ranged_prep.workspace);
            try t.expectEqual(@as(u64, 0), ranged_prep.staged.?.misses);
            try eng.stageScales(&ranged_prep);
            for (0..ranged_prep.staged.?.groups) |g| try eng.stageGroup(&ranged_prep, g);
            _ = try eng.stageBankOn(&ranged_prep, eng.s);
            try eng.stageEnd(&ranged_prep);
            try t.expectEqual(fill_before, eng.fill_bytes_total);
        }
    }

    // 3. Unwarmed (empty) cache under warm_cache_only falls back cleanly to normal fill without panic.
    {
        var eng = try Engine.initWithOptions(t.allocator, path, geometry, streamed_budget, s, .{ .layout = .exl3_k4 });
        defer eng.deinit();
        eng.setWarmCacheOnly(true);
        defer eng.setWarmCacheOnly(false);
        const fill_before = eng.fill_bytes_total;
        var prep = try eng.prepareHost(1, &.{ 0, 4 });
        prep.deinit();
        try t.expect(eng.fill_bytes_total > fill_before);
    }

    // 4. Non-grouped GroupCache clamping spreads uncached ids across ready experts, preserves empty fallback,
    //    and rejects out-of-range expert ids.
    {
        var cache = try GroupCache.init(t.allocator, 2, 6);
        defer cache.deinit();
        var dst: [6]u16 = undefined;
        const src = [_]u16{ 0, 1, 2, 3, 4, 5 };
        // Empty cache -> unchanged, and out-of-range fails.
        try Engine.clampCacheToReady(t.allocator, &cache, &src, &dst);
        try t.expectEqualSlices(u16, &src, &dst);
        try t.expectError(error.ExpertOutOfRange, Engine.clampCacheToReady(t.allocator, &cache, &.{6}, dst[0..1]));
        // Mark experts 1 and 4 ready.
        cache.slot_to_expert[0] = 1;
        cache.expert_to_slot[1] = 0;
        cache.ready[0] = true;
        cache.slot_to_expert[1] = 4;
        cache.expert_to_slot[4] = 1;
        cache.ready[1] = true;
        try Engine.clampCacheToReady(t.allocator, &cache, &src, &dst);
        try t.expectEqual(@as(u16, 1), dst[1]);
        try t.expectEqual(@as(u16, 4), dst[4]);
        for (dst) |e| try t.expect(e == 1 or e == 4);
        // Deterministic spread hits both ready experts across uncached ids.
        try t.expect(dst[0] != dst[3]);
        try t.expectError(error.ExpertOutOfRange, Engine.clampCacheToReady(t.allocator, &cache, &.{6}, dst[0..1]));
    }
}

test "expert stream: FillWaitHook bypasses when idle and yields hosted ticks during runFill while excluding hosted_ns from fill_ns and wall_ns" {
    const t = std.testing;
    try mlx.requireGpu();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeGroupedExl3FixtureWith(tmp.dir, 4);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const source_file = try tmp.dir.readFileAlloc(t.io, "grouped.safetensors", t.allocator, .limited(2 << 20));
    defer t.allocator.free(source_file);

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.enabled = was_enabled;
    }
    const s = mlx.engine.stream();
    const geometry: Geometry = .{
        .layers = 3,
        .experts = 8,
        .hidden = 128,
        .intermediate = 128,
        .first_moe_layer = 1,
        .exl3_n = 48,
        .union_within_cache = true,
    };
    const whole = blk: {
        var resident = try Engine.initWithOptions(t.allocator, path, geometry, 64 << 20, s, .{ .layout = .exl3_k4, .defer_resident_load = true });
        defer resident.deinit();
        break :blk resident.plan.cache_bytes;
    };
    var eng = try Engine.initWithOptions(t.allocator, path, geometry, whole / 2, s, .{ .layout = .exl3_k4 });
    defer eng.deinit();

    // Mount a tiny shared wide arena so `core.beginWide()` is suspendable during fill waits.
    try core.arenaFor(.{ .g = 256 << 10, .h = 64 << 10, .replicas = 2, .alignment = 256 });
    defer core.arenaRelease() catch {};

    // 1. Hook armed with has_ready == false: zero yield calls, synchronous path runs untouched.
    const IdleCtx = struct {
        has_calls: u64 = 0,
        yield_calls: u64 = 0,
        fn hasReady(p: *anyopaque, _: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.has_calls += 1;
            return false;
        }
        fn yieldTick(p: *anyopaque, _: usize) ?u64 {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.yield_calls += 1;
            return 1_000_000;
        }
    };
    {
        var idle: IdleCtx = .{};
        const guard = armFillWaitHook(.{
            .ctx = &idle,
            .host_model = 0x1111,
            .has_ready = IdleCtx.hasReady,
            .yield_tick = IdleCtx.yieldTick,
        });
        defer guard.end();
        try core.beginWide();
        defer core.abortWide();
        var prep = try eng.prepareHost(1, &.{ 0, 1 });
        prep.deinit();
        try t.expect(idle.has_calls > 0);
        try t.expectEqual(@as(u64, 0), idle.yield_calls);
        try t.expectEqual(@as(u64, 0), eng.hosted_ticks_total.load(.acquire));
    }
    try t.expectEqual(@as(?FillWaitHook, null), activeFillWaitHook());

    // 2. Hook armed with has_ready == true and FillPool.job_hook holding the read open until 2 hosted ticks run,
    //    then waiting an extra 15ms so hosted work is strictly overlapped (`hosted_ns <= fill_ns`, 0 overshoot).
    const ActiveCtx = struct {
        var gate_release: std.atomic.Value(bool) = .init(false);
        var post_release_sleep_ms: std.atomic.Value(u64) = .init(0);
        var tick_sleep_ms: u64 = 0;
        ticks: u64 = 0,
        max_ticks: u64 = 2,
        overshoot_ns: u64 = 0,
        saw_suspended: bool = true,
        saw_hook_cleared: bool = true,
        saw_gemm_detached: bool = true,
        host_model_seen: usize = 0,

        fn holdJob(_: *io_mod.FillPool, idx: usize) void {
            if (idx != 0) return;
            var spins: usize = 0;
            while (!gate_release.load(.acquire) and spins < 500) : (spins += 1) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
            const extra = post_release_sleep_ms.load(.acquire);
            if (extra > 0) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(extra * std.time.ns_per_ms) };
                _ = std.c.nanosleep(&ts, null);
            }
        }
        fn hasReady(p: *anyopaque, _: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(p));
            return self.ticks < self.max_ticks;
        }
        fn yieldTick(p: *anyopaque, host_model: usize) ?u64 {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.host_model_seen = host_model;
            if (!core.isSuspended()) self.saw_suspended = false;
            if (activeFillWaitHook() != null) self.saw_hook_cleared = false;
            // Opening a fresh GemmScope inside hosted tick succeeds only because suspended GemmScope was detached!
            if (sushi_exl3.linear.GemmScope.begin()) |gs| {
                gs.end();
            } else |_| {
                self.saw_gemm_detached = false;
            }
            // Mutate decode params inside hosted tick; outer decode params must be restored on resume.
            sushi_exl3.kernels.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
            self.ticks += 1;
            if (self.ticks >= self.max_ticks) gate_release.store(true, .release);
            if (tick_sleep_ms > 0) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(tick_sleep_ms * std.time.ns_per_ms) };
                _ = std.c.nanosleep(&ts, null);
                return tick_sleep_ms * std.time.ns_per_ms;
            }
            // Report 5 ms hosted tick (independent of SSD fill_ns).
            return 5 * std.time.ns_per_ms;
        }
        fn noteOvershoot(p: *anyopaque, ns: u64) void {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.overshoot_ns +|= ns;
        }
    };
    ActiveCtx.gate_release.store(false, .release);
    ActiveCtx.post_release_sleep_ms.store(15, .release);
    ActiveCtx.tick_sleep_ms = 0;
    eng.io_pool.?.job_hook = ActiveCtx.holdJob;
    defer eng.io_pool.?.job_hook = null;

    var active_ctx: ActiveCtx = .{};
    const guard = armFillWaitHook(.{
        .ctx = &active_ctx,
        .host_model = 0x2222,
        .has_ready = ActiveCtx.hasReady,
        .yield_tick = ActiveCtx.yieldTick,
        .note_overshoot = ActiveCtx.noteOvershoot,
    });
    defer guard.end();

    const outer_decode: @TypeOf(sushi_exl3.kernels.activeDecode()) = .{ .codebook = .alpha, .window = .w15 };
    sushi_exl3.kernels.setDecodeParams(outer_decode);
    defer sushi_exl3.kernels.setDecodeParams(.mul1);

    eng.beginForward();
    try core.beginWide();
    {
        defer core.abortWide();
        const outer_gs = try sushi_exl3.linear.GemmScope.begin();
        defer outer_gs.end();
        // Evict/miss experts 2, 3 on layer 1 to force an SSD fill through `runFill`.
        var prep = try eng.prepareHost(1, &.{ 2, 3 });
        prep.deinit();
        // Verify suspended context, GemmScope, decode params, and hook are restored intact.
        try t.expect(!core.isSuspended());
        try t.expect(activeFillWaitHook() != null);
        try t.expectEqual(outer_decode, sushi_exl3.kernels.activeDecode());
    }
    eng.finishForward(4);

    try t.expectEqual(@as(u64, 2), active_ctx.ticks);
    try t.expectEqual(@as(usize, 0x2222), active_ctx.host_model_seen);
    try t.expect(active_ctx.saw_suspended);
    try t.expect(active_ctx.saw_hook_cleared);
    try t.expect(active_ctx.saw_gemm_detached);
    try t.expectEqual(@as(u64, 2), eng.hosted_ticks_total.load(.acquire));
    try t.expectEqual(@as(u64, 10 * std.time.ns_per_ms), eng.hosted_ns_total);
    try t.expectEqual(@as(u64, 10 * std.time.ns_per_ms), eng.breakdown().hosted_ns);
    // Overlapped case (`hosted_ns <= fill_ns`): 0 overshoot, wall_ns >= fill_ns, fill_wait_ns >= fill_ns.
    try t.expectEqual(@as(u64, 0), active_ctx.overshoot_ns);
    try t.expectEqual(@as(u64, 0), eng.hosted_overshoot_ns_forward);
    try t.expect(eng.breakdown().wall_ns >= eng.breakdown().fill_ns);
    try t.expect(eng.layers[1].stats.fill_wait_ns >= eng.layers[1].stats.fill_ns);

    // 3. Overshot case (`hosted_ns > fill_ns`): hosted tick sleeps 25ms after releasing the fast SSD read.
    //    Overshoot must be > 0, reported via `note_overshoot`, subtracted from `wall_ns`, while `wall_ns >= fill_ns`.
    ActiveCtx.gate_release.store(false, .release);
    ActiveCtx.post_release_sleep_ms.store(0, .release);
    ActiveCtx.tick_sleep_ms = 25;
    active_ctx = .{ .max_ticks = 1 };

    eng.beginForward();
    try core.beginWide();
    {
        defer core.abortWide();
        var prep = try eng.prepareHost(1, &.{ 4, 5 });
        prep.deinit();
    }
    eng.finishForward(4);

    try t.expectEqual(@as(u64, 1), active_ctx.ticks);
    try t.expect(active_ctx.overshoot_ns > 0);
    try t.expectEqual(active_ctx.overshoot_ns, eng.hosted_overshoot_ns_forward);
    try t.expect(eng.breakdown().wall_ns >= eng.breakdown().fill_ns);
    try t.expect(eng.layers[1].stats.fill_wait_ns >= eng.layers[1].stats.fill_ns + active_ctx.overshoot_ns);
    try t.expectEqual(@as(u64, 3), eng.hosted_ticks_total.load(.acquire));
    try expectReadySlotsHoldTheirExperts(&eng, source_file);
}

test "expert stream GroupCache.resolve characterization over empty, misses, hits, duplicates, and overflowing union" {
    const t = std.testing;
    const Case = struct {
        occurrences: []const u16,
        mark_ready: bool = true,
        union_ids: []const u16,
        remapped: []const u16,
        bindings: []const Binding,
        hits: usize,
        misses: usize,
        declined: usize,
        workspace: bool,
        expert_to_slot: [5]i32,
        slot_to_expert: [2]u16,
        ages: [2]u64,
        ready: [2]bool,
        tick: u64,
    };
    const max_u16 = std.math.maxInt(u16);
    const cases = [_]Case{
        .{
            .occurrences = &.{},
            .union_ids = &.{},
            .remapped = &.{},
            .bindings = &.{},
            .hits = 0,
            .misses = 0,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ -1, -1, -1, -1, -1 },
            .slot_to_expert = .{ max_u16, max_u16 },
            .ages = .{ 0, 0 },
            .ready = .{ false, false },
            .tick = 0,
        },
        .{
            .occurrences = &.{ 1, 3, 1 },
            .union_ids = &.{ 3, 1 },
            .remapped = &.{ 1, 0, 1 },
            .bindings = &.{
                .{ .expert = 3, .slot = 0, .hit = false },
                .{ .expert = 1, .slot = 1, .hit = false },
            },
            .hits = 0,
            .misses = 2,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ -1, 1, -1, 0, -1 },
            .slot_to_expert = .{ 3, 1 },
            .ages = .{ 1, 2 },
            .ready = .{ true, true },
            .tick = 2,
        },
        .{
            .occurrences = &.{ 3, 1, 3 },
            .union_ids = &.{ 1, 3 },
            .remapped = &.{ 1, 0, 1 },
            .bindings = &.{
                .{ .expert = 1, .slot = 1, .hit = true },
                .{ .expert = 3, .slot = 0, .hit = true },
            },
            .hits = 2,
            .misses = 0,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ -1, 1, -1, 0, -1 },
            .slot_to_expert = .{ 3, 1 },
            .ages = .{ 4, 3 },
            .ready = .{ true, true },
            .tick = 4,
        },
        .{
            .occurrences = &.{2},
            .union_ids = &.{2},
            .remapped = &.{0},
            .bindings = &.{
                .{ .expert = 2, .slot = 1, .hit = false },
            },
            .hits = 0,
            .misses = 1,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ -1, -1, 1, 0, -1 },
            .slot_to_expert = .{ 3, 2 },
            .ages = .{ 4, 5 },
            .ready = .{ true, true },
            .tick = 5,
        },
        .{
            .occurrences = &.{ 0, 3, 4, 0, 4, 1, 4 },
            .union_ids = &.{ 3, 0, 1, 4 },
            .remapped = &.{ 1, 0, 3, 1, 3, 2, 3 },
            .bindings = &.{
                .{ .expert = 3, .slot = 0, .hit = true },
                .{ .expert = 0, .slot = null, .hit = false },
                .{ .expert = 1, .slot = null, .hit = false },
                .{ .expert = 4, .slot = 1, .hit = false },
            },
            .hits = 1,
            .misses = 3,
            .declined = 2,
            .workspace = true,
            .expert_to_slot = .{ -1, -1, -1, 0, 1 },
            .slot_to_expert = .{ 3, 4 },
            .ages = .{ 6, 7 },
            .ready = .{ true, true },
            .tick = 7,
        },
        .{
            .occurrences = &.{0},
            .mark_ready = false,
            .union_ids = &.{0},
            .remapped = &.{0},
            .bindings = &.{
                .{ .expert = 0, .slot = 0, .hit = false },
            },
            .hits = 0,
            .misses = 1,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ 0, -1, -1, -1, 1 },
            .slot_to_expert = .{ 0, 4 },
            .ages = .{ 8, 7 },
            .ready = .{ false, true },
            .tick = 8,
        },
        .{
            .occurrences = &.{0},
            .union_ids = &.{0},
            .remapped = &.{0},
            .bindings = &.{
                .{ .expert = 0, .slot = 0, .hit = false },
            },
            .hits = 0,
            .misses = 1,
            .declined = 0,
            .workspace = false,
            .expert_to_slot = .{ 0, -1, -1, -1, 1 },
            .slot_to_expert = .{ 0, 4 },
            .ages = .{ 9, 7 },
            .ready = .{ true, true },
            .tick = 9,
        },
    };

    var cache = try GroupCache.init(t.allocator, 2, 5);
    defer cache.deinit();

    for (cases) |c| {
        var res = try cache.resolve(t.allocator, c.occurrences);
        defer res.deinit(t.allocator);
        if (c.mark_ready) markResolvedReady(&cache, &res);

        try t.expectEqualSlices(u16, c.union_ids, res.union_ids);
        try t.expectEqualSlices(u16, c.remapped, res.remapped);
        try t.expectEqualSlices(Binding, c.bindings, res.bindings);
        try t.expectEqual(c.hits, res.hits);
        try t.expectEqual(c.misses, res.misses);
        try t.expectEqual(c.declined, res.declined);
        try t.expectEqual(c.workspace, res.workspace);

        try t.expectEqualSlices(i32, &c.expert_to_slot, cache.expert_to_slot);
        try t.expectEqualSlices(u16, &c.slot_to_expert, cache.slot_to_expert);
        try t.expectEqualSlices(u64, &c.ages, cache.ages);
        try t.expectEqualSlices(bool, &c.ready, cache.ready);
        try t.expectEqual(c.tick, cache.tick);
    }

    var before_err = try CacheSnapshot.take(t.allocator, &cache);
    defer before_err.deinit(t.allocator);
    try t.expectError(error.ExpertOutOfRange, cache.resolve(t.allocator, &.{ 0, 5 }));
    try expectCacheIs(&before_err, &cache);
}

test "expert stream hit-only host route on OneSlotPools makes at most 1 allocation and zero scratch resizes" {
    const t = std.testing;
    var failing = std.testing.FailingAllocator.init(t.allocator, .{});
    var fx: OneSlotPools = undefined;
    try fx.open(failing.allocator());
    defer fx.close();

    var first = try fx.eng.prepareHost(1, &.{ 1, 3 });
    first.deinit();

    const allocs_before = failing.alloc_index;
    const resizes_before = failing.resize_index;
    var second = try fx.eng.prepareHost(1, &.{ 1, 3 });
    const alloc_delta = failing.alloc_index - allocs_before;
    const resize_delta = failing.resize_index - resizes_before;
    defer second.deinit();

    try t.expect(!second.workspace);
    try t.expectEqual(@as(usize, 1), alloc_delta);
    try t.expectEqual(@as(usize, 0), resize_delta);
}

test "expert stream GroupCache.resolveInto skips union_slots and remapped when !workspace and remaps partial-group union/borrowed routes" {
    const t = std.testing;
    // 1. resolveInto skips union_slots memset and remapped when !workspace, populates remapped when workspace,
    //    and leaves the cache untouched on ExpertOutOfRange.
    {
        var cache = try GroupCache.init(t.allocator, 2, 5);
        defer cache.deinit();
        var scratch: RouteScratch = .{};
        defer scratch.deinit(t.allocator);

        {
            try scratch.begin(t.allocator, 2, 5);
            defer scratch.end();
            @memset(scratch.union_slots, 0xAA55);
            const non_union = try cache.resolveInto(&scratch, &.{ 1, 3 });
            try t.expect(!non_union.workspace);
            try t.expectEqual(@as(usize, 0), non_union.remapped.len);
            for (scratch.union_slots) |v| try t.expectEqual(@as(u16, 0xAA55), v);
            markResolvedReady(&cache, &non_union);
        }

        {
            try scratch.begin(t.allocator, 4, 5);
            defer scratch.end();
            const union_res = try cache.resolveInto(&scratch, &.{ 0, 3, 4, 0 });
            try t.expect(union_res.workspace);
            try t.expectEqualSlices(u16, &.{ 2, 0, 1, 2 }, union_res.remapped);
            try t.expectEqualSlices(u16, &.{ 3, 4, 0 }, union_res.union_ids);

            var snap = try CacheSnapshot.take(t.allocator, &cache);
            defer snap.deinit(t.allocator);
            try t.expectError(error.ExpertOutOfRange, cache.resolveInto(&scratch, &.{ 1, 5 }));
            try expectCacheIs(&snap, &cache);
        }
    }

    // 2. Partial-group overflow in prepareGrouped (group 0 overflows, group 1 fits -> use_union == true while
    //    group 1's resolution has !workspace) and prepareBorrowed both remap correctly via RouteScratch.
    {
        var fx: OneSlotPools = undefined;
        try fx.open(t.allocator);
        defer fx.close();

        const gl = fx.eng.layers[1].grouped.?;
        // Route {0, 1, 2}: group 0 has {0, 1} (overflows 1 slot), group 1 has {2} (fits 1 slot).
        {
            var partial = try fx.eng.prepareHost(1, &.{ 0, 1, 2 });
            defer partial.deinit();
            try t.expect(partial.workspace);
            try t.expectEqualSlices(u16, &.{ @intCast(gl.union_base[0] + 0), @intCast(gl.union_base[0] + 1), @intCast(gl.union_base[1] + 0) }, partial.remapped);
        }
        fx.eng.drainPendingReaders();

        // Borrow layer 1 and verify prepareBorrowed uses RouteScratch cleanly.
        _ = try fx.eng.borrowLayer(1);
        var borrowed = try fx.eng.prepareHost(1, &.{ 0, 2, 1, 2 });
        defer borrowed.deinit();
        try t.expect(borrowed.workspace);
        try t.expectEqualSlices(u16, &.{ @intCast(gl.union_base[0] + 0), @intCast(gl.union_base[1] + 0), @intCast(gl.union_base[0] + 1), @intCast(gl.union_base[1] + 0) }, borrowed.remapped);
    }
}
