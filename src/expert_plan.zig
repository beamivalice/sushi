//! Pure MLX-free host-tier expert streaming cache plan, byte/bill math, budget ledger,
//! cache profile allotment, warm ranking, and pick-tolerance / cache-bias helpers.
const std = @import("std");
pub const quant = @import("expert_quant.zig");
const expert_usage = @import("expert_usage.zig");
const expectError = @import("test_expect.zig").expectError;
const CheckpointCatalog = @import("checkpoint_catalog.zig").CheckpointCatalog;

pub const Geometry = quant.Geometry;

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
        const start = std.math.add(u64, base, delta) catch return error.InvalidExpertTensor;
        _ = std.math.add(u64, start, len) catch return error.InvalidExpertTensor;
        return .{ .offset = start, .len = len };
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

/// The fill pools' bounce buffers: the serving pool's `SERVE_FILL_WORKERS` (8) and the prefetch pool's `FILL_WORKERS` (4),
/// each at `bounce_size`.
pub const BOUNCE_BYTES: u64 = 12 * 16 * 1024 * 1024;

pub fn expertBytes(gate_up_rows: u32, hidden: u32, intermediate: u32) !u64 {
    if (gate_up_rows == 0 or hidden == 0 or intermediate == 0) return error.InvalidExpertGeometry;
    const gate_elems = std.math.mul(u64, gate_up_rows, hidden) catch return error.InvalidExpertGeometry;
    const down_elems = std.math.mul(u64, hidden, intermediate) catch return error.InvalidExpertGeometry;
    return std.math.mul(u64, std.math.add(u64, gate_elems, down_elems) catch return error.InvalidExpertGeometry, 2) catch return error.InvalidExpertGeometry;
}

pub const moeLayerCount = quant.moeLayerCount;

pub fn warmSlotCount(slots_per_layer: u16) u16 {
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
        .mxfp4_w12, .mxfp4_w12_ragged, .pair1_w12 => {
            const b = try quant.mxfp4W12BillFromCatalog(allocator, catalog, geometry, layout);
            return .{ .expert_bytes = b.expert_bytes, .shape = b.shape };
        },
        .bf16_split, .bf16_individual, .fp8_individual, .quantized_split, .mxfp4_split, .mxfp4_individual, .mxfp4_w123, .exl3_k4 => {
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
        .mxfp4_w12, .mxfp4_w12_ragged, .pair1_w12 => {
            if (CheckpointCatalog.currentFor(model_dir)) |cat| {
                return expertBillFromCatalog(allocator, cat, geometry, layout);
            }
            const io = std.Io.Threaded.global_single_threaded.io();
            var cat = try CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .tolerate_bad_index = true });
            defer cat.deinit();
            return expertBillFromCatalog(allocator, &cat, geometry, layout);
        },
        .bf16_split, .bf16_individual, .fp8_individual, .quantized_split, .mxfp4_split, .mxfp4_individual, .mxfp4_w123, .exl3_k4 => {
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
        // A store with no union workspace fills at most the cache's slots a route.
        .prefill_peak_bytes = if (shape.pair1_slabs != null) 0 else fillPeakBytes(expert_bytes, if (shape.union_sets == 0) slots else experts, slots, bounce_bytes),
    };
}

/// Whether a load of rate-grouped layers makes the union workspace at its start: a streamed one whose routes may be
/// wider than a pool. A resident pack makes it only for layers it releases (`ensureUnion`, billed by `unionPending`),
/// and an arch that routes within its cache has none, uniform or grouped: `servedShape` bills it no workspace, so one
/// made here would be bytes on no bill.
pub fn makesGroupedUnion(geometry: Geometry, resident: bool) bool {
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

pub const MTP_UNSUPPORTED: []const u8 = @import("arch/config.zig").mtp_unsupported;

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
        .cache_bytes = ladder.bytes(slots),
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
    if (layers == 0 or experts == 0) return null;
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
pub fn rankedWarm(allocator: std.mem.Allocator, out: *std.ArrayList(u16), groups: quant.LayerGroups, slots: []const u32, counts: []const u64, drop: ?*const expert_usage.Drop, layer: u16) !void {
    for (0..groups.count) |g| {
        const lo: u16 = @intCast(groups.base[g]);
        const order = try expert_usage.rank(allocator, counts[lo .. lo + groups.experts[g]]);
        defer allocator.free(order);
        var from = order.len;
        var kept: usize = 0;
        while (from > 0 and kept < slots[g]) {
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

/// `--expert-usage-allround <pct>`: each pool's all-round warm team instead of the plain top counts. The
/// weakness floor comes first — the fewest most-used experts holding `floor_pct` of the pool's recorded picks,
/// so the cache holds most of what the session actually routes — and the pool's rest goes to the experts the
/// session weighted heaviest (`values`, the recorded router-mass sums), the best-of specialists a pure count
/// ranking would leave out. Ties by count then id. The cache evicts the first slice entry first, so each pool appends
/// its specialists by rising weight, then its floor by rising count: the floor, the share of traffic the cache must
/// hold, is the last to be evicted and the hottest floor expert ends the pool's LRU.
pub fn allroundWarm(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u16),
    groups: quant.LayerGroups,
    slots: []const u32,
    counts: []const u64,
    values: []const f64,
    floor_pct: u8,
    drop: ?*const expert_usage.Drop,
    layer: u16,
) !void {
    const ByCount = struct {
        counts: []const u64,
        lo: u16,
        fn less(ctx: @This(), a: u16, b: u16) bool {
            const ca = ctx.counts[ctx.lo + a];
            const cb = ctx.counts[ctx.lo + b];
            return if (ca != cb) ca > cb else a < b;
        }
    };
    const ByValue = struct {
        counts: []const u64,
        values: []const f64,
        lo: u16,
        fn less(ctx: @This(), a: u16, b: u16) bool {
            const va = ctx.values[ctx.lo + a];
            const vb = ctx.values[ctx.lo + b];
            if (va != vb) return va > vb;
            const by_count = ByCount{ .counts = ctx.counts, .lo = ctx.lo };
            return by_count.less(a, b);
        }
    };
    for (0..groups.count) |g| {
        const lo: u16 = @intCast(groups.base[g]);
        const cap: usize = slots[g];
        if (cap == 0) continue;
        var pool = std.ArrayList(u16).empty;
        defer pool.deinit(allocator);
        // Counts come from a file: a u128 sum cannot overflow however many experts a layer has.
        var total: u128 = 0;
        for (0..groups.experts[g]) |off| {
            if (drop) |d| if (d.isDropped(layer, lo + @as(u16, @intCast(off)))) continue;
            try pool.append(allocator, @intCast(off));
            total += counts[lo + off];
        }
        if (pool.items.len == 0) continue;
        std.mem.sort(u16, pool.items, ByCount{ .counts = counts, .lo = lo }, ByCount.less);
        const need: u128 = (total * @as(u128, floor_pct) + 99) / 100;
        var floor: usize = 0;
        var held: u128 = 0;
        while (floor < pool.items.len and floor < cap and held < need) : (floor += 1) {
            held += counts[lo + pool.items[floor]];
        }
        const rest = pool.items[floor..];
        std.mem.sort(u16, rest, ByValue{ .counts = counts, .values = values, .lo = lo }, ByValue.less);
        const fill = @min(rest.len, cap -| floor);
        var j = fill;
        while (j > 0) {
            j -= 1;
            try out.append(allocator, lo + rest[j]);
        }
        var i = floor;
        while (i > 0) {
            i -= 1;
            try out.append(allocator, lo + pool.items[i]);
        }
    }
}

/// The experts an unranked rate-grouped layer preloads: lowest kept expert IDs per pool, capped at each pool's
/// `slots[g]` and `target` total so no rate group overflows its pool.
pub fn unrankedGroupedWarm(allocator: std.mem.Allocator, out: *std.ArrayList(u16), groups: quant.LayerGroups, slots: []const u32, target: usize, drop: ?*const expert_usage.Drop, layer: u16) !void {
    var remaining = target;
    for (0..groups.count) |g| {
        if (remaining == 0) break;
        const lo: u16 = @intCast(groups.base[g]);
        const cap = @min(remaining, slots[g]);
        var taken: usize = 0;
        for (0..groups.experts[g]) |off| {
            if (taken >= cap) break;
            const e: u16 = lo + @as(u16, @intCast(off));
            if (drop) |d| if (d.isDropped(layer, e)) continue;
            try out.append(allocator, e);
            taken += 1;
        }
        remaining -= taken;
    }
}

pub fn readWarmUsage(allocator: std.mem.Allocator, model_dir: []const u8, layers: usize, experts: usize) ?expert_usage.Usage {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return null;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, expert_usage.file_name, allocator, .limited(16 * 1024 * 1024)) catch return null;
    defer allocator.free(raw);
    return expert_usage.parse(allocator, raw, layers, experts) catch null;
}

pub fn cacheSplitLine(buf: []u8, profiled: bool, min_slots: u32, max_slots: u32) []const u8 {
    return (if (profiled)
        std.fmt.bufPrint(buf, "[expert-stream] slots per layer: profile ({d}..{d})\n", .{ min_slots, max_slots })
    else
        std.fmt.bufPrint(buf, "[expert-stream] slots per layer: uniform ({d})\n", .{max_slots})) catch buf[0..0];
}

pub const MAX_PICK_TOLERANCE: f32 = 0.6;

pub var pick_tolerance: f32 = 0;

pub fn parsePickTolerance(raw: []const u8) error{InvalidPickTolerance}!f32 {
    const value = std.fmt.parseFloat(f32, raw) catch return error.InvalidPickTolerance;
    if (!(value >= 0) or value > MAX_PICK_TOLERANCE) return error.InvalidPickTolerance;
    return value;
}

pub const MAX_CACHE_BIAS: f32 = @import("model_settings.zig").expert_cache_bias_max;
pub const ExpertCacheBias = @import("model_settings.zig").ExpertCacheBias;

pub fn parseCacheBias(raw: []const u8) error{InvalidCacheBias}!ExpertCacheBias {
    return ExpertCacheBias.parse(raw);
}

/// The pick-score penalty of each expert: 0 where the cache holds it ready (`host_map` slot >= 0), -`bias` elsewhere.
pub fn biasPenalty(host_map: []const i32, bias: f32, out: []f32) void {
    const V = @Vector(8, i32);
    const F = @Vector(8, f32);
    const zero: F = @splat(0);
    const neg: F = @splat(-bias);
    var i: usize = 0;
    while (i + 8 <= out.len) : (i += 8) {
        const slot: V = host_map[i..][0..8].*;
        out[i..][0..8].* = @select(f32, slot >= @as(V, @splat(0)), zero, neg);
    }
    while (i < out.len) : (i += 1) out[i] = if (host_map[i] >= 0) 0 else -bias;
}

pub const PICK_STARVE_LIMIT: u8 = 3;

/// The line for a lossy pick asked of a resident load: every expert is pooled, so no route misses and none is swapped.
pub fn pickInertLine(resident: bool, tolerance: f32) ?[]const u8 {
    if (!resident or tolerance <= 0) return null;
    return "[expert-swap] --expert-pick-tolerance has no effect: every routed expert is resident, so nothing misses";
}

/// The resident expert that may stand in for the missed `missed`: the highest logit among the
/// candidates that are not `taken` and are `cached` or `loading`, provided it clears `floor_gap`
/// above the missed expert. The masked argmax runs 8 lanes at a time; the lowest lane wins a tie,
/// exactly as the scalar's `logit > best_logit` does.
fn pickCandidateVec(row_logits: []const f32, taken: []const bool, cached: []const bool, loading: []const bool, missed: usize, floor_gap: f32) ?usize {
    const V = @Vector(8, f32);
    const B = @Vector(8, u1);
    const base: V = @splat(row_logits[missed]);
    const gap: V = @splat(floor_gap);
    const neg_inf: V = @splat(-std.math.inf(f32));
    var best: ?usize = null;
    var best_logit: f32 = -std.math.inf(f32);
    var candidate: usize = 0;
    while (candidate + 8 <= row_logits.len) : (candidate += 8) {
        const logit: V = row_logits[candidate..][0..8].*;
        // Ineligible lanes become -inf, so they can never win `@reduce(.Max)`.
        const tk: B = @bitCast(@as(@Vector(8, bool), taken[candidate..][0..8].*));
        const cd: B = @bitCast(@as(@Vector(8, bool), cached[candidate..][0..8].*));
        const ld: B = @bitCast(@as(@Vector(8, bool), loading[candidate..][0..8].*));
        const eligible = (~tk) & (cd | ld);
        // The same subtraction and rounding as the scalar's `logit - missed >= floor_gap`.
        const pass: B = @bitCast((logit - base) >= gap);
        // NaN never wins the scalar's `logit > best_logit`, so drop it too.
        const finite: B = @bitCast(logit == logit);
        const mask: @Vector(8, bool) = @bitCast(eligible & pass & finite);
        const masked = @select(f32, mask, logit, neg_inf);
        const top: f32 = @reduce(.Max, masked);
        if (top > best_logit) {
            // The lowest lane equal to the block max: the scalar's first-index-wins rule.
            const hit: @Vector(8, bool) = masked == @as(V, @splat(top));
            best = candidate + std.simd.firstTrue(hit).?;
            best_logit = top;
        }
    }
    while (candidate < row_logits.len) : (candidate += 1) {
        if (taken[candidate] or !(cached[candidate] or loading[candidate])) continue;
        const logit = row_logits[candidate];
        if (!(logit - row_logits[missed] >= floor_gap) or !(logit > best_logit)) continue;
        best = candidate;
        best_logit = logit;
    }
    return best;
}

pub const SwapStats = struct {
    swapped: u32 = 0,
    dlogit_sum: f64 = 0,
    starved: u32 = 0,
};

pub fn substituteMisses(ids: []u16, logits: []const f32, cached: []const bool, tolerance: f32, k: usize, taken: []bool, loading: []bool, starved: []u8) u32 {
    return substituteMissesImpl(false, ids, logits, cached, tolerance, k, taken, loading, starved).swapped;
}

pub fn substituteMissesTracked(ids: []u16, logits: []const f32, cached: []const bool, tolerance: f32, k: usize, taken: []bool, loading: []bool, starved: []u8) SwapStats {
    return substituteMissesImpl(true, ids, logits, cached, tolerance, k, taken, loading, starved);
}

fn substituteMissesImpl(comptime track: bool, ids: []u16, logits: []const f32, cached: []const bool, tolerance: f32, k: usize, taken: []bool, loading: []bool, starved: []u8) SwapStats {
    if (!(tolerance > 0) or k == 0 or k > 32) return .{};
    const experts = cached.len;
    const floor_gap: f32 = @log(1.0 - @min(tolerance, MAX_PICK_TOLERANCE));
    @memset(loading[0..experts], false);
    var out: SwapStats = .{};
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
                if (comptime track) out.starved += 1;
                continue;
            }
            const best = pickCandidateVec(row_logits, taken, cached, loading, missed, floor_gap);
            if (best) |pick| {
                taken[pick] = true;
                row_ids[pos] = @intCast(pick);
                starved[missed] +|= 1;
                out.swapped += 1;
                if (comptime track) {
                    const dlogit = @abs(@as(f64, row_logits[missed]) - @as(f64, row_logits[pick]));
                    if (std.math.isFinite(dlogit)) out.dlogit_sum += dlogit;
                }
            } else {
                starved[missed] = 0;
                loading[missed] = true;
            }
        }
    }
    return out;
}

test "biasPenalty: the 8-lane sign select matches the scalar over edge lengths and both signs" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 };
    var prng = std.Random.DefaultPrng.init(0xb1a5_0e77);
    const rnd = prng.random();
    for (lens) |n| {
        const host_map = try a.alloc(i32, n);
        defer a.free(host_map);
        const want = try a.alloc(f32, n);
        defer a.free(want);
        const got = try a.alloc(f32, n);
        defer a.free(got);
        for (0..5) |kind| {
            for (host_map, 0..) |*x, i| {
                x.* = switch (kind) {
                    // every expert resident
                    0 => @intCast(i),
                    // every expert pooled
                    1 => -1,
                    // alternating
                    2 => if (i % 2 == 0) 0 else -1,
                    // the int32 extremes
                    3 => if (i % 2 == 0) std.math.maxInt(i32) else std.math.minInt(i32),
                    else => rnd.intRangeAtMost(i32, -2, 2),
                };
            }
            for ([_]f32{ 0, 0.5, -0.5, 1e30, std.math.nan(f32) }) |bias| {
                for (want, host_map) |*v, slot| v.* = if (slot >= 0) 0 else -bias;
                @memset(got, 1234.5);
                biasPenalty(host_map, bias, got);
                // Bit-exact, NaN included: the same `-bias` value lands in the same lanes.
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
            }
        }
    }
}

/// The scalar masked argmax `substituteMisses` used before the 8-lane scan.
fn pickCandidateScalar(row_logits: []const f32, taken: []const bool, cached: []const bool, loading: []const bool, missed: usize, floor_gap: f32) ?usize {
    var best: ?usize = null;
    var best_logit: f32 = -std.math.inf(f32);
    for (0..row_logits.len) |candidate| {
        if (taken[candidate] or !(cached[candidate] or loading[candidate])) continue;
        const logit = row_logits[candidate];
        if (!(logit - row_logits[missed] >= floor_gap) or !(logit > best_logit)) continue;
        best = candidate;
        best_logit = logit;
    }
    return best;
}

test "substituteMisses: the 8-lane masked argmax picks the same expert as the scalar scan" {
    const t = std.testing;
    const a = t.allocator;
    const lens = [_]usize{ 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 512 };
    var prng = std.Random.DefaultPrng.init(0x5ab5_71ce);
    const rnd = prng.random();
    for (lens) |experts| {
        const row_logits = try a.alloc(f32, experts);
        defer a.free(row_logits);
        const taken = try a.alloc(bool, experts);
        defer a.free(taken);
        const cached = try a.alloc(bool, experts);
        defer a.free(cached);
        const loading = try a.alloc(bool, experts);
        defer a.free(loading);
        for (0..5) |kind| {
            for (row_logits) |*v| v.* = switch (kind) {
                0 => rnd.floatNorm(f32),
                1 => 1.25, // every tie
                2 => -1.0,
                3 => std.math.nan(f32),
                else => rnd.floatNorm(f32) * 100.0,
            };
            for (taken) |*v| v.* = switch (kind) {
                0 => rnd.boolean(),
                1 => false,
                2 => true, // nothing is a candidate
                else => rnd.boolean(),
            };
            for (cached) |*v| v.* = rnd.boolean();
            for (loading) |*v| v.* = rnd.boolean();
            for ([_]f32{ 0.05, 0.2, MAX_PICK_TOLERANCE }) |tolerance| {
                const floor_gap: f32 = @log(1.0 - @min(tolerance, MAX_PICK_TOLERANCE));
                for (0..experts) |missed| {
                    try t.expectEqual(
                        pickCandidateScalar(row_logits, taken, cached, loading, missed, floor_gap),
                        pickCandidateVec(row_logits, taken, cached, loading, missed, floor_gap),
                    );
                }
            }
        }
    }
}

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
    try expectError(error.ExpertOutOfRange, layout.expertSpan(3));
}

test "expert stream cache plan uses decimal gigabytes and reserves full workspace" {
    const t = std.testing;
    const p = try cachePlanBytes(60_000_000_000, 48, 512, try expertBytes(1280, 2560, 640), .{});
    try t.expectEqual(@as(u16, 127), p.slots_per_layer);
    try t.expectEqual(@as(u64, 9_830_400), p.expert_bytes);
    try t.expectEqual(@as(u64, 48 * 127 * 9_830_400), p.cache_bytes);
    try t.expectEqual(@as(u64, 512 * 9_830_400), p.workspace_bytes);
    try t.expectEqual(BOUNCE_BYTES, p.bounce_bytes);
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
    try expectError(error.InvalidExpertGeometry, mxfp4ExpertBytes(4096, 2050));
    try expectError(error.ExpertCacheTooSmall, cachePlanBytesForGeometry(47 * 13_369_344 - 1, geometry, 13_369_344));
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
    try expectError(error.InvalidExpertGeometry, exl3ExpertBytes(.{ .layers = 48, .experts = 512, .hidden = h, .intermediate = i, .exl3_n = 41 }));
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

    try expectError(error.SsdBudgetBelowResident, budgetLedger(14 * GiB, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, .{}));
    const fixed = trunk + 512 * expert_bytes + 10 * expert_bytes + bounce;
    const per_slot = 48 * expert_bytes;
    try expectError(error.SsdBudgetBelowResident, budgetLedger(fixed + 2 * per_slot - 1, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, .{}));
    const two = try budgetLedger(fixed + 2 * per_slot, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, .{});
    try t.expectEqual(@as(u16, 2), two.slots_per_layer);
    try expectError(error.SsdBudgetBelowResident, budgetLedger(fixed + 2 * per_slot, trunk, 0, 1, 48, 512, 10, expert_bytes, bounce, .{}));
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
    try expectError(error.SsdBudgetBelowResident, budgetLedger(fixed + 13 * per_slot, trunk, 0, 0, 48, 512, 10, expert_bytes, bounce, shape));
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
    try expectError(error.SsdBudgetBelowResident, budgetLedger(floor - 1, trunk, 0, 0, 48, 512, 10, expert_bytes, BOUNCE_BYTES, .{ .pool_bytes = 6 * GiB }));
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

test "the warm line reports the slots it filled: all of them ranked by usage, 80 percent by lowest id" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 262), warmedSlots(262, true));
    try t.expectEqual(@as(u16, 209), warmedSlots(262, false));
    try t.expectEqual(@as(u16, 0), warmedSlots(0, true));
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

test "expert pick tolerance accepts 0 through 0.6 and names a bad value" {
    const t = std.testing;
    try t.expectEqual(@as(f32, 0.0), try parsePickTolerance("0"));
    try t.expectEqual(@as(f32, 0.3), try parsePickTolerance("0.3"));
    try t.expectEqual(@as(f32, 0.6), try parsePickTolerance("0.6"));
    try expectError(error.InvalidPickTolerance, parsePickTolerance("0.61"));
    try expectError(error.InvalidPickTolerance, parsePickTolerance("1"));
    try expectError(error.InvalidPickTolerance, parsePickTolerance("1.5"));
    try expectError(error.InvalidPickTolerance, parsePickTolerance("-0.1"));
    try expectError(error.InvalidPickTolerance, parsePickTolerance("nan"));
    try expectError(error.InvalidPickTolerance, parsePickTolerance("nope"));
    try expectError(error.InvalidPickTolerance, parsePickTolerance(""));
}

test "expert cache bias accepts presets (off|low|medium|high|max) or 0 through 2 and penalizes only the experts the cache lacks" {
    const t = std.testing;
    try t.expectEqual(ExpertCacheBias.off, try parseCacheBias("0"));
    try t.expectEqual(ExpertCacheBias.off, try parseCacheBias("off"));
    try t.expectEqual(ExpertCacheBias{ .preset = .low }, try parseCacheBias("low"));
    try t.expectEqual(ExpertCacheBias{ .preset = .medium }, try parseCacheBias("medium"));
    try t.expectEqual(ExpertCacheBias{ .preset = .high }, try parseCacheBias("high"));
    try t.expectEqual(ExpertCacheBias{ .preset = .max }, try parseCacheBias("max"));
    try t.expectEqual(ExpertCacheBias{ .preset = .medium }, try parseCacheBias("auto"));
    try t.expectEqual(ExpertCacheBias{ .raw = 0.2 }, try parseCacheBias("0.2"));
    try t.expectEqual(ExpertCacheBias{ .raw = 2.0 }, try parseCacheBias("2"));
    for ([_][]const u8{ "med", "MED", "Low", "OFF", "2.5", "8", "-0.1", "nan", "inf", "nope", "" }) |bad| try expectError(error.InvalidCacheBias, parseCacheBias(bad));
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

test "the warm set of a rate-grouped layer is each pool's most used experts, least used first" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{ .count = 2 };
    groups.experts[0..2].* = .{ 3, 5 };
    groups.base[1] = 3;
    var slots: [quant.rate_group_limit]u32 = @splat(0);
    slots[0..2].* = .{ 2, 3 };
    const counts = [_]u64{ 5, 9, 1, 0, 7, 7, 2, 8 };
    var out: std.ArrayList(u16) = .empty;
    defer out.deinit(t.allocator);
    try rankedWarm(t.allocator, &out, groups, &slots, &counts, null, 0);
    try t.expectEqualSlices(u16, &.{ 0, 1, 4, 5, 7 }, out.items);
}

test "the all-round warm team keeps each pool's coverage floor and fills its rest with the heaviest experts" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{ .count = 1 };
    groups.experts[0] = 6;
    var slots: [quant.rate_group_limit]u32 = @splat(0);
    slots[0] = 3;
    // Picks: e0 50, e1 40, e2 4, e3 3, e4 2, e5 1 - of 100, a 60% floor is {e0, e1}.
    const counts = [_]u64{ 50, 40, 4, 3, 2, 1 };
    // Router mass: e5 is picked rarely but always heavily - the specialist a count ranking drops.
    const values = [_]f64{ 5.5, 4.0, 0.5, 0.4, 0.3, 2.0 };
    var out: std.ArrayList(u16) = .empty;
    defer out.deinit(t.allocator);
    try allroundWarm(t.allocator, &out, groups, &slots, &counts, &values, 60, null, 0);
    // The cache evicts the slice's head first: the specialist e5 leads, the floor {e1, e0} follows least-used first
    // so the hottest expert is the freshest and the first two misses never evict the floor.
    try t.expectEqualSlices(u16, &.{ 5, 1, 0 }, out.items);

    // A floor the slots cannot hold keeps its pool's whole budget of most-used experts.
    out.clearRetainingCapacity();
    try allroundWarm(t.allocator, &out, groups, &slots, &counts, &values, 99, null, 0);
    try t.expectEqualSlices(u16, &.{ 2, 1, 0 }, out.items);

    // Dropped experts join neither floor nor fill: the team stays full of kept experts.
    var rows = [_][@import("expert_drop.zig").words]u64{@splat(0)};
    rows[0][0] = @as(u64, 1) << 0; // e0 dropped
    const drop: expert_usage.Drop = .{ .allocator = t.allocator, .n = 1, .first_layer = 0, .rows = &rows, .source = &.{} };
    out.clearRetainingCapacity();
    try allroundWarm(t.allocator, &out, groups, &slots, &counts, &values, 60, &drop, 0);
    // Kept total 50: floor {e1}; fill takes e5 then e2 by weight - appended fill rising weight, then the floor: {2, 5, 1}.
    try t.expectEqualSlices(u16, &.{ 2, 5, 1 }, out.items);

    // Counts read from a file may sum past u64: the floor still forms.
    const huge = [_]u64{ std.math.maxInt(u64), std.math.maxInt(u64), 1, 0, 0, 0 };
    out.clearRetainingCapacity();
    try allroundWarm(t.allocator, &out, groups, &slots, &huge, &values, 60, null, 0);
    try t.expectEqual(@as(usize, 3), out.items.len);
}

test "unrankedGroupedWarm caps each rate group at its pool slots and skips dropped experts" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{ .count = 2 };
    groups.experts[0..2].* = .{ 4, 4 };
    groups.base[1] = 4;
    var slots: [quant.rate_group_limit]u32 = @splat(0);
    slots[0..2].* = .{ 2, 2 };

    var out: std.ArrayList(u16) = .empty;
    defer out.deinit(t.allocator);

    // Target 3 (> slots[0]=2): takes 2 from g0 and 1 from g1.
    try unrankedGroupedWarm(t.allocator, &out, groups, &slots, 3, null, 0);
    try t.expectEqualSlices(u16, &.{ 0, 1, 4 }, out.items);

    // Target 6 (> total slots 4, e.g. cold profiled layer): caps cleanly at each pool's slots.
    out.clearRetainingCapacity();
    try unrankedGroupedWarm(t.allocator, &out, groups, &slots, 6, null, 0);
    try t.expectEqualSlices(u16, &.{ 0, 1, 4, 5 }, out.items);

    // Target 0 and zero-slot pools produce no entries without underflow or overflow.
    out.clearRetainingCapacity();
    try unrankedGroupedWarm(t.allocator, &out, groups, &slots, 0, null, 0);
    try t.expectEqualSlices(u16, &.{}, out.items);

    var slots_zero = slots;
    slots_zero[0..2].* = .{ 0, 2 };
    out.clearRetainingCapacity();
    try unrankedGroupedWarm(t.allocator, &out, groups, &slots_zero, 3, null, 0);
    try t.expectEqualSlices(u16, &.{ 4, 5 }, out.items);

    // Dropped experts in g0 (expert 0) and g1 (expert 4) are skipped without overflowing either pool.
    var rows = [_][@import("expert_drop.zig").words]u64{@splat(0)};
    rows[0][0] = (@as(u64, 1) << 0) | (@as(u64, 1) << 4);
    const drop: expert_usage.Drop = .{ .allocator = t.allocator, .n = 2, .first_layer = 0, .rows = &rows, .source = &.{} };
    out.clearRetainingCapacity();
    try unrankedGroupedWarm(t.allocator, &out, groups, &slots, 3, &drop, 0);
    try t.expectEqualSlices(u16, &.{ 1, 2, 5 }, out.items);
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

test "bf16_split byte billing and trailing dense layer planning" {
    const t = std.testing;
    const store_mod = @import("expert_store.zig");

    // 92 layers: dense 0..2 and trailing dense 91 -> 88 routed layers, 36 MiB per expert.
    const release_geo = Geometry{
        .layers = 92,
        .experts = 352,
        .hidden = 4096,
        .intermediate = 1536,
        .first_moe_layer = 3,
        .last_moe_layer_excl = 91,
    };
    const per_release = try expertBytes(2 * release_geo.intermediate, release_geo.hidden, release_geo.intermediate);
    try t.expectEqual(@as(u64, 36 * 1024 * 1024), per_release);
    try t.expectEqual(@as(u16, 88), moeLayerCount(release_geo));
    const plan_release = try cachePlanBytesForGeometry(88 * 16 * per_release, release_geo, per_release);
    try t.expectEqual(@as(u16, 16), plan_release.slots_per_layer);
    try t.expectEqual(@as(u64, 88 * 16 * per_release), plan_release.cache_bytes);
    try t.expectEqual(@as(u64, 352 * per_release), plan_release.workspace_bytes);

    // End-to-end catalog and directory billing on a tiny bf16_split checkpoint with dense prefix + trailing dense.
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const tiny_geo = Geometry{
        .layers = 5,
        .experts = 4,
        .hidden = 32,
        .intermediate = 16,
        .first_moe_layer = 1,
        .last_moe_layer_excl = 4,
    };
    const raw = try store_mod.writeTinyBf16SplitCheckpoint(t.allocator, tmp.dir, tiny_geo);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];

    var cat = try CheckpointCatalog.open(t.allocator, t.io, path);
    defer cat.deinit();
    const bill_cat = try expertBillFromCatalog(t.allocator, &cat, tiny_geo, .bf16_split);
    const bill_dir = try expertBillFor(t.allocator, path, tiny_geo, .bf16_split);
    const expected_bytes: u64 = 3 * 16 * 32 * 2;
    try t.expectEqual(expected_bytes, bill_cat.expert_bytes);
    try t.expectEqual(expected_bytes, bill_dir.expert_bytes);
    try t.expectEqual(@as(u8, 1), bill_cat.shape.union_sets);
    try t.expectEqual(@as(u16, 3), moeLayerCount(tiny_geo));
}

test "R4M-09: parseCacheProfile rejects zero experts and a profile for the wrong layer count" {
    const t = std.testing;
    try t.expect(parseCacheProfile(t.allocator, "{\"version\":1,\"layers\":[[100]]}", 1, 0) == null);
    try t.expect(parseCacheProfile(t.allocator, "{\"version\":1,\"layers\":[]}", 0, 2) == null);
}

// Proof anchor: `proof/expert-stream/ExpertPlacement.lean` (`unchecked_end`, `span_end`).
test "TensorLayout.expertSpan rejects exclusive end exceeding u64 max" {
    const t = std.testing;
    const overflow_layout: TensorLayout = .{
        .data_offset = std.math.maxInt(u64),
        .tensor_offset = 0,
        .tensor_bytes = 2,
        .experts = 1,
    };
    try expectError(error.InvalidExpertTensor, overflow_layout.expertSpan(0));

    // Exact boundary: start + len == maxInt(u64) succeeds; +1 fails.
    const exact_layout: TensorLayout = .{
        .data_offset = std.math.maxInt(u64) - 2,
        .tensor_offset = 0,
        .tensor_bytes = 2,
        .experts = 1,
    };
    try t.expectEqual(Span{ .offset = std.math.maxInt(u64) - 2, .len = 2 }, try exact_layout.expertSpan(0));
    const one_past: TensorLayout = .{
        .data_offset = std.math.maxInt(u64) - 1,
        .tensor_offset = 0,
        .tensor_bytes = 2,
        .experts = 1,
    };
    try expectError(error.InvalidExpertTensor, one_past.expertSpan(0));
}
