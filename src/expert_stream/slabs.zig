//! Metal zero-copy slab operands (`SlabOperand`), rate-grouped pools (`GroupedLayer`),
//! kept host scales (`KeptScales`), and per-layer cache/spec state (`LayerState`).
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only `cache.zig`, `metrics.zig`,
//! `store.zig`, and shared low-level MLX/IO/EXL3 modules. Never imports `expert_stream.zig`,
//! `txn.zig`, `prefetch.zig`, `tensor/core.zig`, or architecture modules.
const std = @import("std");
const build_options = @import("build_options");
const cells = @import("../expert_io_tp_cells.zig");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const io_mod = @import("../expert_io.zig");
const quant = @import("../expert_store.zig");
const plan_mod = @import("../expert_plan.zig");
const sushi_trellis = @import("sushi_trellis");
const cache_mod = @import("cache.zig");
const metrics = @import("metrics.zig");
const store_mod = @import("store.zig");
const expectError = @import("../test_expect.zig").expectError;

const GroupCache = cache_mod.GroupCache;
const ExpertStore = store_mod.ExpertStore;
const SourceSpan = quant.SourceSpan;
const Ragged = sushi_trellis.Ragged;

/// Leases one prepared route holds: a split route leases its layer's cache and the union workspace.
pub const HELD_MAX: usize = 2 * quant.component_count;
pub const PENDING_READERS_MAX: usize = 2 * HELD_MAX;

pub const SharedState = cells.ExpertStreamSlabsSharedState;
pub const state_cell = cells.expert_stream_slabs_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub var spec_alloc_fail_for_test = false;
pub var alias_bank_fail_after_for_test: ?usize = null;

pub const SlabOperand = struct {
    present: bool = false,
    slab: ?*io_mod.PageSlab = null,
    payload: ?*io_mod.ImportPayload = null,
    array: mlx.mlx_array = .{ .ctx = null },
    stride: usize,
    count: u32,

    pub fn absent() SlabOperand {
        return .{ .stride = 0, .count = 0 };
    }

    pub fn create(allocator: std.mem.Allocator, count: u32, d0: u32, d1: u32, s: mlx.mlx_stream) !SlabOperand {
        return createTyped(allocator, count, d0, d1, .bfloat16, 2, s);
    }

    pub fn createTyped(allocator: std.mem.Allocator, count: u32, d0: u32, d1: u32, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream) !SlabOperand {
        return createShaped(allocator, count, &.{ @intCast(d0), @intCast(d1) }, dtype, elem_bytes, s);
    }

    /// One flat axis of `elems` elements: a rate-grouped layer's trellis storage, pools back to back.
    pub fn createFlat(allocator: std.mem.Allocator, elems: usize, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream) !SlabOperand {
        return createFlatWithSlab(allocator, elems, dtype, elem_bytes, s, null);
    }

    pub fn createFlatWithSlab(allocator: std.mem.Allocator, elems: usize, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream, backing: ?[]align(io_mod.align_bytes) u8) !SlabOperand {
        if (elems == 0 or elems > std.math.maxInt(c_int) or elem_bytes == 0) return error.InvalidExpertGeometry;
        const stride = try std.math.mul(usize, elems, elem_bytes);
        const slab = if (backing) |buf| blk: {
            const need = try io_mod.checkedPageRoundUp(stride);
            if (buf.len < need) return error.InvalidExpertGeometry;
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

    pub fn createShaped(allocator: std.mem.Allocator, count: u32, inner: []const c_int, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream) !SlabOperand {
        return createShapedWithSlab(allocator, count, inner, dtype, elem_bytes, s, null);
    }

    pub fn createShapedWithSlab(allocator: std.mem.Allocator, count: u32, inner: []const c_int, dtype: mlx.mlx_dtype, elem_bytes: u8, s: mlx.mlx_stream, backing: ?[]align(io_mod.align_bytes) u8) !SlabOperand {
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
            const need = try io_mod.checkedPageRoundUp(total);
            if (buf.len < need) return error.InvalidExpertGeometry;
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

    pub fn destroy(self: *SlabOperand, allocator: std.mem.Allocator, s: mlx.mlx_stream) void {
        _ = self.release(allocator, s);
    }

    /// `destroy`, and whether this slab's pages left: false when its release timed out and they stay mapped.
    pub fn release(self: *SlabOperand, allocator: std.mem.Allocator, s: mlx.mlx_stream) bool {
        if (!self.present) return true;
        const slab = self.slab orelse return true;
        const payload = self.payload orelse return true;
        _ = mlx.mlx_array_free(self.array);
        // The engine's imports of the array end when its passes have run, which only its own wait lets it know.
        if (mlx.engine.isEnabled()) mlx.engine.close();
        var attempt: usize = 0;
        while (payload.released.load(.acquire) == 0 and attempt < 32) : (attempt += 1) {
            _ = mlx.mlx_synchronize(s);
            _ = mlx.mlx_clear_cache();
            if (mlx.engine.isEnabled()) mlx.engine.close();
            std.Thread.yield() catch {};
        }
        if (payload.released.load(.acquire) == 0) {
            const timeouts = shared().slab_release_timeouts.fetchAdd(1, .monotonic) + 1;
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

    pub fn viewAs(self: *const SlabOperand, template: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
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

    pub fn borrow(self: *const SlabOperand) !mlx.mlx_array {
        if (!self.present) return error.MissingExpertSlab;
        var handle = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(handle);
        try mlx.check(mlx.mlx_array_set(&handle, self.array));
        return handle;
    }
};

pub const HeldLease = struct {
    slab: *io_mod.PageSlab,
    lease: io_mod.Lease,
};

pub fn abortFill(operand: *SlabOperand) void {
    if (!operand.present) return;
    const slab = operand.slab orelse return;
    _ = slab.publish() catch {};
    slab.retire() catch {};
}

pub fn releaseHeld(held: []const ?HeldLease) void {
    for (held) |entry| {
        const taken = entry orelse continue;
        taken.slab.release(taken.lease) catch {};
        taken.slab.retire() catch {};
    }
}

/// A missed expert whose scales are being read from the SSD: where each scale component lands.
pub const ScaleRead = struct { expert: u16, dst: [quant.component_count][]u8 = @splat(&.{}) };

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

    pub fn at(self: *KeptScales, layer: u16, expert: usize) *?[]u8 {
        return &self.entries[@as(usize, layer) * self.experts + expert];
    }

    pub fn deinit(self: *KeptScales, allocator: std.mem.Allocator) void {
        for (self.entries) |entry| if (entry) |bytes| allocator.free(bytes);
        allocator.free(self.entries);
    }
};

pub const rate_groups_pool = sushi_trellis.rate_groups.Pool;

/// The arrays of part `part` (0 trellis, 1 suh, 2 svh) of the three projections.
pub fn slabTriple(set: []const SlabOperand, part: usize) [3]mlx.mlx_array {
    return .{ set[part].array, set[3 + part].array, set[6 + part].array };
}

/// A rate-grouped layer under streaming: one slot pool per rate group, each with its own cache over the group's
/// experts. The layer's nine slabs hold the pools back to back (trellis flat per projection, scale rows per slot),
/// and a `Ragged` bank over them serves the layer's routed experts by GLOBAL slot id: pool g's slots follow pool
/// g-1's, so the bank's meta table is a function of the pool structure alone. The union workspace has the same
/// structure with every expert of a group as a slot.
pub const GroupedLayer = struct {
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
    policy: cache_mod.EvictionPolicy = .slru,

    pub fn init(allocator: std.mem.Allocator, groups: quant.LayerGroups, hidden: u32, inter: u32, allot_bytes: u64, tile_major: bool, source_tile_major: bool) !GroupedLayer {
        return initWithPolicy(allocator, groups, hidden, inter, allot_bytes, tile_major, source_tile_major, .slru);
    }

    pub fn initWithPolicy(allocator: std.mem.Allocator, groups: quant.LayerGroups, hidden: u32, inter: u32, allot_bytes: u64, tile_major: bool, source_tile_major: bool, policy: cache_mod.EvictionPolicy) !GroupedLayer {
        var self: GroupedLayer = .{ .groups = groups, .hidden = hidden, .inter = inter, .tile_major = tile_major, .source_tile_major = source_tile_major, .policy = policy };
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
        try self.initCachesWithPolicy(allocator, policy);
        return self;
    }

    /// `at` moved up to the next pool start; every pool of a layer whose pack lies page-aligned starts on a page.
    pub fn padTo(self: *const GroupedLayer, at: u64) u64 {
        return if (self.groups.align_bytes == 0) at else std.mem.alignForward(u64, at, self.groups.align_bytes);
    }

    pub fn alignWords(self: *const GroupedLayer) u64 {
        return @max(1, self.groups.align_bytes / 2);
    }

    pub fn expertCount(self: *const GroupedLayer) usize {
        const last = self.groups.count - 1;
        return @as(usize, self.groups.base[last]) + self.groups.experts[last];
    }

    pub fn expertBytes(self: *const GroupedLayer, g: usize) u64 {
        return self.groups.expertBytes(g, self.hidden, self.inter);
    }

    /// Splits `allot_bytes` (the ledger's bill for the layer) so every pool caches the same fraction of its experts and
    /// the pools never hold more than was billed. A group that cannot afford one expert of its share is pinned at one
    /// slot, paid first; `ExpertCacheTooSmall` when one slot per group does not fit.
    pub fn sizePools(self: *GroupedLayer, allot_bytes: u64) !void {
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
            if (free_bytes == 0) return;
            for (0..count) |g| {
                if (pinned[g]) continue;
                const fit = @as(u128, spare) * self.groups.keptOf(g) / free_bytes;
                if (fit == 0) {
                    pinned[g] = true;
                    changed = true;
                } else self.slots[g] = @intCast(@min(fit, self.groups.keptOf(g)));
            }
            if (!changed) return;
        }
    }

    pub fn deinitCaches(self: *GroupedLayer) void {
        for (self.caches[0..self.caches_made]) |*cache| cache.deinit();
        self.caches_made = 0;
    }

    pub fn resetCaches(self: *GroupedLayer) void {
        for (self.caches[0..self.caches_made]) |*cache| cache.reset();
    }

    pub fn deinitBanks(self: *GroupedLayer) void {
        self.cache_ragged.deinit();
        self.union_ragged.deinit();
    }

    pub fn tiles(self: *const GroupedLayer) u64 {
        return @as(u64, self.hidden / 16) * (self.inter / 16);
    }

    pub fn trellisBytes(self: *const GroupedLayer, g: usize, pi: usize) u64 {
        return self.tiles() * self.groups.n[g][pi] * 2;
    }

    /// Elements of projection pi's flat trellis storage holding `per_group[g]` slots of every group.
    pub fn trellisElems(self: *const GroupedLayer, pi: usize, per_group: []const u32) usize {
        var bytes: u64 = 0;
        for (0..self.groups.count) |g| bytes = self.padTo(bytes) + @as(u64, per_group[g]) * self.trellisBytes(g, pi);
        return @intCast(bytes / 2);
    }

    /// Bytes of one slot's piece of component `ci` in group g.
    pub fn pieceBytes(self: *const GroupedLayer, g: usize, ci: usize) u64 {
        const pi = ci / 3;
        return switch (ci % 3) {
            0 => self.trellisBytes(g, pi),
            1 => @as(u64, if (pi == 2) self.inter else self.hidden) * 2,
            else => @as(u64, if (pi == 2) self.hidden else self.inter) * 2,
        };
    }

    pub fn region(self: *const GroupedLayer, operand: *const SlabOperand, g: usize, ci: usize, row: u64, in_cache: bool) []u8 {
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
    pub fn fillSpan(self: *const GroupedLayer, source: SourceSpan, dst: []u8, g: usize, ci: usize) io_mod.FillSpan {
        var span: io_mod.FillSpan = .{ .file = source.file, .offset = source.offset, .len = source.len, .dst = dst.ptr, .strided = source.strided };
        if (self.tile_major and !self.source_tile_major and ci % 3 == 0) {
            const pi = ci / 3;
            const it: u32 = (if (pi == 2) self.inter else self.hidden) / 16;
            const ot: u32 = (if (pi == 2) self.hidden else self.inter) / 16;
            span.tile = .{ .it = it, .ot = ot, .n = self.groups.n[g][pi] };
        }
        return span;
    }

    pub fn cacheRegion(self: *const GroupedLayer, operand: *const SlabOperand, g: usize, ci: usize, slot: u64) []u8 {
        return self.region(operand, g, ci, slot, true);
    }

    pub fn unionRegion(self: *const GroupedLayer, operand: *const SlabOperand, g: usize, ci: usize, position: u64) []u8 {
        return self.region(operand, g, ci, position, false);
    }

    pub fn pools(self: *const GroupedLayer, in_union: bool, out: *[quant.rate_group_limit]rate_groups_pool) []const rate_groups_pool {
        for (0..self.groups.count) |g| out[g] = .{ .slots = if (in_union) self.groups.keptOf(g) else self.slots[g], .rates = self.groups.n[g] };
        return out[0..self.groups.count];
    }

    pub fn buildBanks(self: *GroupedLayer, s: mlx.mlx_stream, cache: []const SlabOperand, union_set: []const SlabOperand) !void {
        try self.buildCacheBank(s, cache);
        errdefer self.cache_ragged.deinit();
        var pool_buf: [quant.rate_group_limit]rate_groups_pool = undefined;
        self.union_ragged = try Ragged.initPoolsAligned(s, self.hidden, self.inter, self.pools(true, &pool_buf), self.alignWords(), slabTriple(union_set, 0), slabTriple(union_set, 1), slabTriple(union_set, 2));
        self.union_ragged.tile_major = self.tile_major;
        self.union_ragged.model_experts = @intCast(self.expertCount());
    }

    pub fn makeCacheBank(self: *const GroupedLayer, s: mlx.mlx_stream, cache: []const SlabOperand) !Ragged {
        if (build_options.test_seams) {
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
        bank.model_experts = @intCast(self.expertCount());
        return bank;
    }

    pub fn buildCacheBank(self: *GroupedLayer, s: mlx.mlx_stream, cache: []const SlabOperand) !void {
        self.cache_ragged = try self.makeCacheBank(s, cache);
    }

    pub fn initCaches(self: *GroupedLayer, allocator: std.mem.Allocator) !void {
        return self.initCachesWithPolicy(allocator, self.policy);
    }

    pub fn initCachesWithPolicy(self: *GroupedLayer, allocator: std.mem.Allocator, policy: cache_mod.EvictionPolicy) !void {
        self.policy = policy;
        errdefer self.deinitCaches();
        for (0..self.groups.count) |g| {
            self.caches[g] = try GroupCache.initWithPolicy(allocator, @intCast(self.slots[g]), self.groups.experts[g], policy);
            self.caches_made += 1;
        }
    }
};

pub const LayerState = struct {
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
    stats: metrics.LayerStats = .{},
    /// Per-route timeline telemetry accumulator (populated only when `SUSHI_TIMELINE_TRACE` is active).
    route_trace: RouteTraceAcc = .{},
    spec_host: []i32 = &.{},
    spec_slots: mlx.mlx_array = .{ .ctx = null },
    spec_raw: mlx.mlx_array = .{ .ctx = null },
    /// The idle half of the `spec_slots`/`spec_raw`/`spec_pen` ping-pong: `refreshSpec` overwrites these while the maps
    /// the in-flight GPU pass binds are still live, so its `hostWritable` does not wait on that pass. Pre-allocated
    /// alongside the live half when `spec_fixed` is true so refreshes never allocate under a sealed Cooler pool.
    spec_slots_idle: mlx.mlx_array = .{ .ctx = null },
    spec_raw_idle: mlx.mlx_array = .{ .ctx = null },
    /// f32 `[experts]` pick-score penalty of `spec_host` (`biasPenalty`); null context while the engine's bias is off.
    spec_pen: mlx.mlx_array = .{ .ctx = null },
    spec_pen_idle: mlx.mlx_array = .{ .ctx = null },
    /// True once pre-allocated on Cooler so subsequent updates overwrite in place (`hostWritable`) with zero allocs.
    spec_fixed: bool = false,
    spec_dirty: bool = false,
    /// The bias the live spec penalty map was built with; a changed bias re-dirties the map even when
    /// occupancy is unchanged (the per-layer profile lands after the scalar maps were built).
    spec_bias: f32 = -1,

    pub const RouteTraceAcc = struct {
        flips: u64 = 0,
        dlogit_sum: f64 = 0,
        starved: u64 = 0,
        pf_hit: u64 = 0,
        pf_wasted: u64 = 0,
        pf_late: u64 = 0,

        pub fn take(self: *RouteTraceAcc) RouteTraceAcc {
            const out = self.*;
            self.* = .{};
            return out;
        }
    };

    /// Frees every GPU map the layer holds (both halves of the ping-pong), leaving none bound.
    pub fn freeSpecMaps(self: *LayerState) void {
        for ([_]*mlx.mlx_array{
            &self.spec_slots,
            &self.spec_slots_idle,
            &self.spec_raw,
            &self.spec_raw_idle,
            &self.spec_pen,
            &self.spec_pen_idle,
        }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
            a.* = .{ .ctx = null };
        }
        self.spec_bias = -1;
    }

    /// An int32 `[experts]` map of `spec_host` for the GPU (`true`) or of it raw (`false`); null context on empty host.
    fn makeSpecMap(allocator: std.mem.Allocator, spec_host: []const i32, slots: bool) !mlx.mlx_array {
        if (spec_host.len == 0) return .{ .ctx = null };
        const n: c_int = @intCast(spec_host.len);
        if (slots) {
            const gpu = try allocator.alloc(i32, spec_host.len);
            defer allocator.free(gpu);
            for (gpu, spec_host) |*slot, host| slot.* = @max(host, 0);
            return mlx.newData(gpu.ptr, &[_]c_int{n}, .int32);
        }
        return mlx.newData(spec_host.ptr, &[_]c_int{n}, .int32);
    }

    /// Brings the host map and its GPU copy up to the cache. The pair only ever
    /// changes together: a failure leaves no GPU map and a host map that forces
    /// the next call to rebuild.
    /// `cache_bias` > 0 also builds the map's pick-score penalty (`spec_pen`).
    pub fn refreshSpec(self: *LayerState, allocator: std.mem.Allocator, s: mlx.mlx_stream, cache_bias: f32) !void {
        try self.refreshSpecHost(allocator);
        if (self.spec_slots.ctx != null and ((self.spec_pen.ctx != null and self.spec_bias != cache_bias) or (!self.spec_fixed and self.spec_pen.ctx == null and cache_bias > 0))) {
            self.spec_dirty = true;
        }
        if (self.spec_fixed and self.spec_slots.ctx != null) {
            if (!self.spec_dirty) return;
            // Write into the pre-allocated idle half of the ping-pong so a pass still binding the live half never stalls
            // and refreshes never allocate under a sealed Cooler pool.
            const swap_slots = self.spec_slots_idle.ctx != null;
            const slots_target = if (swap_slots) self.spec_slots_idle else self.spec_slots;
            const slots_dst = std.mem.bytesAsSlice(i32, @as([]align(4) u8, @alignCast(try mlx.engine.hostWritable(slots_target))));
            for (slots_dst, self.spec_host) |*dst, host| dst.* = @max(host, 0);
            const swap_raw = self.spec_raw.ctx != null and self.spec_raw_idle.ctx != null;
            if (self.spec_raw.ctx != null) {
                const raw_target = if (swap_raw) self.spec_raw_idle else self.spec_raw;
                const raw_dst = std.mem.bytesAsSlice(i32, @as([]align(4) u8, @alignCast(try mlx.engine.hostWritable(raw_target))));
                @memcpy(raw_dst, self.spec_host);
            }
            const swap_pen = cache_bias > 0 and self.spec_pen.ctx != null and self.spec_pen_idle.ctx != null;
            if (cache_bias > 0 and self.spec_pen.ctx != null) {
                const pen_target = if (swap_pen) self.spec_pen_idle else self.spec_pen;
                const pen_dst = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(try mlx.engine.hostWritable(pen_target))));
                plan_mod.biasPenalty(self.spec_host, cache_bias, pen_dst);
            }
            if (swap_slots) std.mem.swap(mlx.mlx_array, &self.spec_slots, &self.spec_slots_idle);
            if (swap_raw) std.mem.swap(mlx.mlx_array, &self.spec_raw, &self.spec_raw_idle);
            if (swap_pen) std.mem.swap(mlx.mlx_array, &self.spec_pen, &self.spec_pen_idle);
            self.spec_dirty = false;
            self.spec_bias = cache_bias;
            return;
        }
        if (self.spec_slots.ctx != null and !self.spec_dirty) return;
        const experts = self.spec_host.len;
        errdefer {
            self.freeSpecMaps();
            @memset(self.spec_host, -2);
        }
        if (build_options.test_seams and spec_alloc_fail_for_test) {
            spec_alloc_fail_for_test = false;
            return error.ExpertSpecMapAlloc;
        }
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const fresh = try makeSpecMap(allocator, self.spec_host, true);
        if (fresh.ctx == null) return error.ExpertSpecMapAlloc;
        errdefer _ = mlx.mlx_array_free(fresh);
        const fresh_idle: mlx.mlx_array = if (self.spec_fixed) try makeSpecMap(allocator, self.spec_host, true) else .{ .ctx = null };
        errdefer if (fresh_idle.ctx != null) {
            _ = mlx.mlx_array_free(fresh_idle);
        };
        var pen: mlx.mlx_array = .{ .ctx = null };
        var pen_idle: mlx.mlx_array = .{ .ctx = null };
        errdefer {
            if (pen.ctx != null) _ = mlx.mlx_array_free(pen);
            if (pen_idle.ctx != null) _ = mlx.mlx_array_free(pen_idle);
        }
        if (cache_bias > 0) {
            const host_pen = try allocator.alloc(f32, experts);
            defer allocator.free(host_pen);
            plan_mod.biasPenalty(self.spec_host, cache_bias, host_pen);
            pen = try mlx.newData(host_pen.ptr, &[_]c_int{@intCast(experts)}, .float32);
            if (self.spec_fixed) {
                pen_idle = try mlx.newData(host_pen.ptr, &[_]c_int{@intCast(experts)}, .float32);
            }
        }
        const raw = try makeSpecMap(allocator, self.spec_host, false);
        if (raw.ctx == null) return error.ExpertSpecMapAlloc;
        errdefer _ = mlx.mlx_array_free(raw);
        const raw_idle: mlx.mlx_array = if (self.spec_fixed) try makeSpecMap(allocator, self.spec_host, false) else .{ .ctx = null };
        errdefer if (raw_idle.ctx != null) {
            _ = mlx.mlx_array_free(raw_idle);
        };
        self.freeSpecMaps();
        self.spec_slots = fresh;
        self.spec_slots_idle = fresh_idle;
        self.spec_raw = raw;
        self.spec_raw_idle = raw_idle;
        self.spec_pen = pen;
        self.spec_pen_idle = pen_idle;
        // Freshly allocated `spec_slots`/`spec_raw`/`spec_pen` (and idle halves when fixed) already match `spec_host`.
        self.spec_dirty = false;
        self.spec_bias = cache_bias;
    }

    /// Brings the host map up to the cache; a GPU copy it no longer matches goes, for `refreshSpec` to make again.
    pub fn refreshSpecHost(self: *LayerState, allocator: std.mem.Allocator) !void {
        const experts = if (self.grouped) |gl| gl.expertCount() else self.cache.expert_to_slot.len;
        if (self.spec_host.len != experts) {
            if (self.spec_host.len != 0) allocator.free(self.spec_host);
            self.spec_host = &.{};
            self.spec_host = try allocator.alloc(i32, experts);
            @memset(self.spec_host, -2);
        }
        const changed = if (self.grouped) |gl| refreshGroupedSpecMap(gl, self.spec_host) else cache_mod.refreshSpecMap(self.cache.expert_to_slot, self.cache.ready, self.spec_host);
        if (!changed) return;
        if (self.spec_fixed) {
            self.spec_dirty = true;
            return;
        }
        self.freeSpecMaps();
    }
};

pub const FusedViews = struct {
    gate: mlx.mlx_array,
    up: mlx.mlx_array,
    down: mlx.mlx_array,
};

/// `refreshSpecMap` for a rate-grouped layer: the GLOBAL slot of each expert (its pool's base plus its slot).
pub fn refreshGroupedSpecMap(gl: *const GroupedLayer, out: []i32) bool {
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

/// Remaps uncached picks in `src` deterministically to ready experts inside the same rate-group pool.
pub fn clampGroupedToReady(allocator: std.mem.Allocator, gl: *const GroupedLayer, src: []const u16, dst: []u16) !void {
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

pub fn createSlabSet(allocator: std.mem.Allocator, store: *const ExpertStore, count: u32, s: mlx.mlx_stream) ![]SlabOperand {
    return createSlabSetAt(allocator, store, null, count, s);
}

pub fn createSlabSetAt(allocator: std.mem.Allocator, store: *const ExpertStore, layer: ?u16, count: u32, s: mlx.mlx_stream) ![]SlabOperand {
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
pub fn groupedSlabBytes(layer: *const GroupedLayer, slots: ?[]const u32, rows: u32, elems: ?[3]usize, made: usize) usize {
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

pub fn createGroupedSlabsWith(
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

pub fn createGroupedSlabs(allocator: std.mem.Allocator, layer: *const GroupedLayer, slots: ?[]const u32, rows: u32, s: mlx.mlx_stream, elems: ?[3]usize) ![]SlabOperand {
    return createGroupedSlabsWith(allocator, layer, slots, rows, s, elems, null);
}

pub fn createGroupedSlabsAliased(
    allocator: std.mem.Allocator,
    layer: *const GroupedLayer,
    slots: []const u32,
    rows: u32,
    s: mlx.mlx_stream,
    slices: []const []align(io_mod.align_bytes) u8,
) ![]SlabOperand {
    return createGroupedSlabsWith(allocator, layer, slots, rows, s, null, slices);
}

pub fn presentSlabCount(slabs: []const SlabOperand) u64 {
    var count: u64 = 0;
    for (slabs) |operand| {
        if (operand.present) count += 1;
    }
    return count;
}

fn markResolvedReady(cache: *GroupCache, resolution: *const cache_mod.GroupResolution) void {
    for (resolution.bindings) |binding| {
        if (binding.hit) continue;
        if (binding.slot) |slot| cache.markReady(slot);
    }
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
    try expectError(error.ExpertCacheTooSmall, layer.sizePools(minimum - 1));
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
    try expectError(error.ExpertSpecMapAlloc, layer.refreshSpec(t.allocator, s, 0));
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

test "expert stream: a fixed spec map pre-allocates both ping-pong halves and refreshes into the idle half under a closed Cooler pool" {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.isEnabled();
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();

    var layer = LayerState{ .cache = try GroupCache.init(t.allocator, 2, 4) };
    defer {
        layer.freeSpecMaps();
        t.allocator.free(layer.spec_host);
        layer.cache.deinit();
    }
    var resolved = try layer.cache.resolve(t.allocator, &.{ 0, 1 });
    defer resolved.deinit(t.allocator);
    markResolvedReady(&layer.cache, &resolved);

    layer.spec_fixed = true;
    try layer.refreshSpec(t.allocator, s, 0.25);
    const live = layer.spec_slots;
    const live_raw = layer.spec_raw;
    const live_pen = layer.spec_pen;
    const idle = layer.spec_slots_idle;
    const idle_raw = layer.spec_raw_idle;
    const idle_pen = layer.spec_pen_idle;
    try t.expect(live.ctx != null and idle.ctx != null and live.ctx != idle.ctx);
    try t.expect(live_raw.ctx != null and idle_raw.ctx != null and live_raw.ctx != idle_raw.ctx);
    try t.expect(live_pen.ctx != null and idle_pen.ctx != null and live_pen.ctx != idle_pen.ctx);
    try t.expect(mlx.engine.isOurs(live) and mlx.engine.isOurs(idle));
    try t.expect(mlx.engine.isOurs(live_raw) and mlx.engine.isOurs(idle_raw));
    try t.expect(mlx.engine.isOurs(live_pen) and mlx.engine.isOurs(idle_pen));

    // Gate Cooler's pool to prove dirty refreshes never allocate once fixed.
    mlx.engine.gatePool(.refuse);
    defer mlx.engine.gatePool(.open);

    // Clean refresh is a no-op.
    try layer.refreshSpec(t.allocator, s, 0.25);
    try t.expectEqual(live.ctx, layer.spec_slots.ctx);
    try t.expectEqual(live_raw.ctx, layer.spec_raw.ctx);
    try t.expectEqual(live_pen.ctx, layer.spec_pen.ctx);

    // First miss writes into the idle half and swaps, leaving the old live half untouched.
    var second = try layer.cache.resolve(t.allocator, &.{ 0, 2 });
    defer second.deinit(t.allocator);
    markResolvedReady(&layer.cache, &second);
    try layer.refreshSpec(t.allocator, s, 0.25);
    try t.expectEqual(idle.ctx, layer.spec_slots.ctx);
    try t.expectEqual(idle_raw.ctx, layer.spec_raw.ctx);
    try t.expectEqual(idle_pen.ctx, layer.spec_pen.ctx);
    try t.expectEqual(live.ctx, layer.spec_slots_idle.ctx);
    try t.expectEqual(live_raw.ctx, layer.spec_raw_idle.ctx);
    try t.expectEqual(live_pen.ctx, layer.spec_pen_idle.ctx);
    for (layer.spec_host, 0..) |host, e| {
        try t.expectEqual(@max(host, 0), mlx.mlx_array_data_int32(layer.spec_slots).?[e]);
        try t.expectEqual(host, mlx.mlx_array_data_int32(layer.spec_raw).?[e]);
        try t.expectEqual(if (host >= 0) @as(f32, 0) else -0.25, mlx.mlx_array_data_float32(layer.spec_pen).?[e]);
    }
    // The stale half (previously live) keeps the old map (experts 0 & 1 ready, 2 absent), untouched.
    try t.expectEqual(@as(i32, 0), mlx.mlx_array_data_int32(layer.spec_raw_idle).?[0]);
    try t.expectEqual(@as(i32, 1), mlx.mlx_array_data_int32(layer.spec_raw_idle).?[1]);
    try t.expectEqual(@as(i32, -1), mlx.mlx_array_data_int32(layer.spec_raw_idle).?[2]);
    try t.expectEqual(@as(f32, 0), mlx.mlx_array_data_float32(layer.spec_pen_idle).?[1]);
    try t.expectEqual(@as(f32, -0.25), mlx.mlx_array_data_float32(layer.spec_pen_idle).?[2]);

    // Second miss swaps back onto the original live half, still with zero pool allocations.
    var third = try layer.cache.resolve(t.allocator, &.{ 0, 3 });
    defer third.deinit(t.allocator);
    markResolvedReady(&layer.cache, &third);
    try layer.refreshSpec(t.allocator, s, 0.25);
    try t.expectEqual(live.ctx, layer.spec_slots.ctx);
    try t.expectEqual(live_raw.ctx, layer.spec_raw.ctx);
    try t.expectEqual(live_pen.ctx, layer.spec_pen.ctx);
    for (layer.spec_host, 0..) |host, e| {
        try t.expectEqual(@max(host, 0), mlx.mlx_array_data_int32(layer.spec_slots).?[e]);
        try t.expectEqual(host, mlx.mlx_array_data_int32(layer.spec_raw).?[e]);
        try t.expectEqual(if (host >= 0) @as(f32, 0) else -0.25, mlx.mlx_array_data_float32(layer.spec_pen).?[e]);
    }
}

test "expert stream: an unfixed spec map allocates only the live half and leaves idle ping-pong halves null" {
    const t = std.testing;
    var layer = LayerState{ .cache = try GroupCache.init(t.allocator, 2, 4) };
    defer {
        layer.freeSpecMaps();
        t.allocator.free(layer.spec_host);
        layer.cache.deinit();
    }
    var resolved = try layer.cache.resolve(t.allocator, &.{ 0, 1 });
    defer resolved.deinit(t.allocator);
    markResolvedReady(&layer.cache, &resolved);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try layer.refreshSpec(t.allocator, s, 0.25);
    try t.expect(layer.spec_slots.ctx != null);
    try t.expect(layer.spec_raw.ctx != null);
    try t.expect(layer.spec_pen.ctx != null);
    try t.expect(layer.spec_slots_idle.ctx == null);
    try t.expect(layer.spec_raw_idle.ctx == null);
    try t.expect(layer.spec_pen_idle.ctx == null);
}

test "expert stream: freeSpecMaps frees both halves of the fixed ping-pong including penalty maps" {
    const t = std.testing;
    try mlx.requireGpu();
    const was = mlx.engine.isEnabled();
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();

    var layer = LayerState{ .cache = try GroupCache.init(t.allocator, 2, 4) };
    defer {
        layer.freeSpecMaps();
        t.allocator.free(layer.spec_host);
        layer.cache.deinit();
    }
    var resolved = try layer.cache.resolve(t.allocator, &.{ 0, 1 });
    defer resolved.deinit(t.allocator);
    markResolvedReady(&layer.cache, &resolved);
    layer.spec_fixed = true;
    try layer.refreshSpec(t.allocator, s, 0.25);
    try t.expect(layer.spec_slots_idle.ctx != null);
    try t.expect(layer.spec_raw_idle.ctx != null);
    try t.expect(layer.spec_pen_idle.ctx != null);
    layer.freeSpecMaps();
    try t.expect(layer.spec_slots.ctx == null);
    try t.expect(layer.spec_raw.ctx == null);
    try t.expect(layer.spec_slots_idle.ctx == null);
    try t.expect(layer.spec_raw_idle.ctx == null);
    try t.expect(layer.spec_pen.ctx == null);
    try t.expect(layer.spec_pen_idle.ctx == null);
}

test "expert stream: a slab an engine pass bound is unmapped by its release, though the engine has not waited since" {
    try mlx.requireGpu();
    const was = mlx.engine.isEnabled();
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    var operand = try SlabOperand.createFlat(std.testing.allocator, 1 << 16, .float16, 2, gpu);
    const timeouts = shared().slab_release_timeouts.load(.monotonic);
    var sum = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&sum, operand.array, operand.array, mlx.engine.stream()));
    _ = mlx.mlx_array_free(sum);
    operand.destroy(std.testing.allocator, gpu);
    try std.testing.expectEqual(timeouts, shared().slab_release_timeouts.load(.monotonic));
}

test "expert stream: a slab made on the engine's stream is the engine's buffer over the slab's own bytes, and its release asks nothing of MLX" {
    try mlx.requireGpu();
    const was = mlx.engine.isEnabled();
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
    const timeouts = shared().slab_release_timeouts.load(.monotonic);
    operand.destroy(std.testing.allocator, s);
    try std.testing.expectEqual(timeouts, shared().slab_release_timeouts.load(.monotonic));
    try std.testing.expectEqual(mapped, mlx.engine.mappedTotal());
}

test "GroupedLayer sizePools handles maxInt(u64) budget without u64 multiplication overflow" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{};
    groups.count = 2;
    groups.n[0] = .{ 48, 48, 48 };
    groups.n[1] = .{ 64, 64, 64 };
    groups.base[0] = 0;
    groups.base[1] = 16;
    groups.experts[0] = 16;
    groups.experts[1] = 16;
    var gl: GroupedLayer = .{ .groups = groups, .hidden = 128, .inter = 128 };
    try gl.sizePools(std.math.maxInt(u64));
    try t.expectEqual(@as(u32, 16), gl.slots[0]);
    try t.expectEqual(@as(u32, 16), gl.slots[1]);
}

// Proof anchor: `proof/expert-stream/ExpertPlacement.lean` (`shaped_overflow_witness`, `intermediate_overflow`).
test "SlabOperand.createShapedWithSlab handles 2^64 - 4096 witness without intermediate u64 overflow" {
    const t = std.testing;
    var backing: [io_mod.align_bytes]u8 align(io_mod.align_bytes) = undefined;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    // Exact Lean witness: 30720 * (2 * 13421773 * 22369621) == 2^64 - 4096.
    // On 4 KiB pages checkedPageRoundUp returns 2^64 - 4096 (> backing.len -> InvalidExpertGeometry);
    // on 16 KiB pages it returns error.Overflow. Neither panics or wraps.
    const res = SlabOperand.createShapedWithSlab(t.allocator, 30720, &.{ 13421773, 22369621 }, .bfloat16, 2, s, &backing);
    if (io_mod.pageSize() == 4096) {
        try expectError(error.InvalidExpertGeometry, res);
    } else {
        try expectError(error.Overflow, res);
    }
}

test "refreshSpec rebuilds non-fixed spec_pen when bias changes with unchanged cache occupancy" {
    const t = std.testing;
    var layer = LayerState{ .cache = try GroupCache.init(t.allocator, 2, 4) };
    defer {
        layer.freeSpecMaps();
        t.allocator.free(layer.spec_host);
        layer.cache.deinit();
    }
    var resolved = try layer.cache.resolve(t.allocator, &.{ 0, 1 });
    defer resolved.deinit(t.allocator);
    markResolvedReady(&layer.cache, &resolved);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    // Non-fixed: 0 -> 0.60 builds spec_pen without requiring cache occupancy change.
    try layer.refreshSpec(t.allocator, s, 0);
    try t.expect(layer.spec_pen.ctx == null);
    try layer.refreshSpec(t.allocator, s, 0.60);
    try t.expect(layer.spec_pen.ctx != null);
    var pen = mlx.mlx_array_data_float32(layer.spec_pen).?;
    for (layer.spec_host, 0..) |host, e| try t.expectApproxEqAbs(if (host >= 0) @as(f32, 0) else -0.60, pen[e], 1e-6);

    // Non-fixed: 0.60 -> 1.75 (per-layer auto profile landing) rebuilds spec_pen even with unchanged occupancy.
    try layer.refreshSpec(t.allocator, s, 1.75);
    pen = mlx.mlx_array_data_float32(layer.spec_pen).?;
    for (layer.spec_host, 0..) |host, e| try t.expectApproxEqAbs(if (host >= 0) @as(f32, 0) else -1.75, pen[e], 1e-6);

    layer.freeSpecMaps();
    try t.expectEqual(@as(f32, -1), layer.spec_bias);
}

test "GroupedLayer preserves eviction policy across deinitCaches and initCaches (borrow/restore rebuildPool)" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{ .count = 2 };
    groups.experts[0..2].* = .{ 16, 32 };
    groups.base[0..2].* = .{ 0, 16 };
    groups.n[0] = .{ 48, 48, 48 };
    groups.n[1] = .{ 32, 32, 32 };
    const probe: GroupedLayer = .{ .groups = groups, .hidden = 128, .inter = 128 };
    const half_bill = 8 * probe.expertBytes(0) + 16 * probe.expertBytes(1);

    var lru_layer = try GroupedLayer.initWithPolicy(t.allocator, groups, 128, 128, half_bill, false, false, .lru);
    defer lru_layer.deinitCaches();
    try t.expectEqual(cache_mod.EvictionPolicy.lru, lru_layer.policy);
    for (lru_layer.caches[0..lru_layer.caches_made]) |c| {
        try t.expectEqual(cache_mod.EvictionPolicy.lru, c.policy);
        try t.expectEqual(@as(u16, 0), c.protected_cap);
    }
    // Simulate borrowLayer -> dropPool -> restoreLayer -> rebuildPool (`gl.initCaches`).
    lru_layer.deinitCaches();
    try lru_layer.initCaches(t.allocator);
    for (lru_layer.caches[0..lru_layer.caches_made]) |c| {
        try t.expectEqual(cache_mod.EvictionPolicy.lru, c.policy);
        try t.expectEqual(@as(u16, 0), c.protected_cap);
    }

    var slru_layer = try GroupedLayer.initWithPolicy(t.allocator, groups, 128, 128, half_bill, false, false, .slru);
    defer slru_layer.deinitCaches();
    try t.expectEqual(cache_mod.EvictionPolicy.slru, slru_layer.policy);
    slru_layer.deinitCaches();
    try slru_layer.initCaches(t.allocator);
    for (slru_layer.caches[0..slru_layer.caches_made]) |c| {
        try t.expectEqual(cache_mod.EvictionPolicy.slru, c.policy);
        try t.expect(c.protected_cap > 0);
    }
}
