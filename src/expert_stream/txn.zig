//! RAII fill, staged wide-route, and arena-tail alias transactions (`FillTxn`, `Staged`,
//! `FillScratch`, `AliasTransaction`).
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports `cache.zig`, `slabs.zig`, and shared
//! low-level modules (`mlx`, `tensor/core`, `fill_marks`, `expert_io`, `expert_quant`, `sushi_trellis`).
//! Never imports `expert_stream.zig`, `prefetch.zig`, or architecture modules.
const std = @import("std");
const mlx = @import("../tensor.zig");
const core = @import("../tensor/core.zig");
const fill_marks = @import("../fill_marks.zig");
const io_mod = @import("../expert_io.zig");
const quant = @import("../expert_store.zig");
const sushi_trellis = @import("sushi_trellis");
const cache_mod = @import("cache.zig");
const slabs_mod = @import("slabs.zig");
const expectError = @import("../test_expect.zig").expectError;

const GroupCache = cache_mod.GroupCache;
const CacheSnapshot = cache_mod.CacheSnapshot;
const AgedSlot = cache_mod.AgedSlot;
const CacheUndo = cache_mod.CacheUndo;
const SlabOperand = slabs_mod.SlabOperand;
const HeldLease = slabs_mod.HeldLease;
const ScaleRead = slabs_mod.ScaleRead;
const GroupedLayer = slabs_mod.GroupedLayer;
const LayerState = slabs_mod.LayerState;
const HELD_MAX = slabs_mod.HELD_MAX;
const Ragged = sushi_trellis.Ragged;

/// Reusable per-route fill staging buffers paired with `cache.RouteScratch`.
pub const FillScratch = struct {
    spans: std.ArrayList(io_mod.FillSpan) = .empty,
    scale_reads: std.ArrayList(ScaleRead) = .empty,

    pub fn clear(self: *FillScratch) void {
        self.spans.clearRetainingCapacity();
        self.scale_reads.clearRetainingCapacity();
    }

    pub fn deinit(self: *FillScratch, allocator: std.mem.Allocator) void {
        self.spans.deinit(allocator);
        self.scale_reads.deinit(allocator);
        self.* = undefined;
    }
};

/// A wide route's SSD fill in stages: stage 0 every miss's scale pieces, stage 1 + g rate group g's trellis.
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
    /// Bitmask of completed stages (bit 0 = scales, bit `1 + g` = group `g`).
    done_mask: usize = 0,
    ended: bool = false,
    aborted: bool = false,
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
    pub fn mark(self: *Staged, allocator: std.mem.Allocator, stage: usize, range: [2]usize) !void {
        try self.marks[stage].ensureUnusedCapacity(allocator, 1);
        self.markAssumeCapacity(stage, range);
    }

    pub fn markAssumeCapacity(self: *Staged, stage: usize, range: [2]usize) void {
        fill_marks.add(range[0], range[1] - range[0]);
        self.marks[stage].appendAssumeCapacity(range[0]);
    }

    /// Stage `stage` has landed: its ranges may be read.
    pub fn unmark(self: *Staged, stage: usize) void {
        for (self.marks[stage].items) |begin| fill_marks.remove(begin);
        self.marks[stage].clearRetainingCapacity();
    }

    /// Gives the slabs back unpublished and drops the admitted misses from the caches.
    pub fn abort(self: *Staged, layer_slabs: []SlabOperand, grouped_union: []SlabOperand) void {
        const sets: [2][]SlabOperand = .{ layer_slabs, grouped_union };
        for (sets[0..self.sets], self.begun[0..self.sets]) |set, begun| for (set[0..begun]) |*operand| slabs_mod.abortFill(operand);
        self.begun = @splat(0);
        for (0..self.stages()) |stage| self.unmark(stage);
        for (self.gl.caches[0..self.groups]) |*cache| cache.invalidateUnready();
    }

    pub fn destroy(self: *Staged, allocator: std.mem.Allocator) void {
        for (0..self.stages()) |stage| self.unmark(stage);
        for (&self.marks) |*list| list.deinit(allocator);
        for (&self.spans) |*list| list.deinit(allocator);
        self.admitted.deinit(allocator);
        self.scale_reads.deinit(allocator);
        allocator.destroy(self);
    }
};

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
pub const FillTxn = struct {
    pub const max_sets = 2;
    pub const BeginMode = enum { all, present_only };
    pub const State = enum { active, committed, rolled_back };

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

    pub fn init(allocator: std.mem.Allocator, age_log: ?*std.ArrayList(AgedSlot)) FillTxn {
        return .{ .allocator = allocator, .age_log = age_log };
    }

    pub fn deinit(self: *FillTxn) void {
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
    pub fn captureUndo(self: *FillTxn, cache: *GroupCache, experts: []const u16, snapshot_counter: ?*u64) !void {
        std.debug.assert(self.cache_count < self.caches.len);
        const undo: CacheUndo = if (self.age_log) |log_list|
            try CacheUndo.begin(self.allocator, log_list, cache, experts)
        else
            .{ .full = try CacheSnapshot.take(self.allocator, cache) };
        if (snapshot_counter) |counter| if (undo == .full) {
            _ = @atomicRmw(u64, counter, .Add, 1, .monotonic);
        };
        self.caches[self.cache_count] = .{ .cache = cache, .undo = undo };
        self.cache_count += 1;
    }

    /// Captures a full `CacheSnapshot` for `cache` (for paths that do not share `age_log`).
    pub fn captureSnapshot(self: *FillTxn, cache: *GroupCache, snapshot_counter: ?*u64) !void {
        std.debug.assert(self.cache_count < self.caches.len);
        const snap = try CacheSnapshot.take(self.allocator, cache);
        if (snapshot_counter) |counter| {
            _ = @atomicRmw(u64, counter, .Add, 1, .monotonic);
        }
        self.caches[self.cache_count] = .{ .cache = cache, .undo = .{ .full = snap } };
        self.cache_count += 1;
    }

    /// Atomically acquires fill-locks on `slabs`, returning the set index.
    /// If slab `k` fails, slabs `0..k-1` are aborted before returning the error.
    pub fn beginSlabs(self: *FillTxn, slabs: []SlabOperand, mode: BeginMode) !usize {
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

    /// Whether slab set `set_idx` is currently held in `.filling` (not yet retired or leased).
    pub fn isSetFilling(self: *const FillTxn, set_idx: usize) bool {
        if (set_idx >= self.set_count) return false;
        const set = self.sets[set_idx];
        return set.begun > 0 and !set.retired and !set.leased;
    }

    /// Write barrier: call immediately before overwriting any cache-slot byte or kept scale.
    pub fn markIoStarted(self: *FillTxn) void {
        self.io_started = true;
    }

    /// Marks `[range[0], range[1])` in `fill_marks`, reserving storage first so no mark leaks on OOM.
    pub fn markRange(self: *FillTxn, range: [2]usize) !void {
        try self.marks.ensureUnusedCapacity(self.allocator, 1);
        fill_marks.add(range[0], range[1] - range[0]);
        self.marks.appendAssumeCapacity(range[0]);
    }

    /// Drops whole-slab `fill_marks` on all active filling sets when switching to per-stage range marks.
    pub fn dropWholeMarks(self: *FillTxn) void {
        for (self.sets[0..self.set_count]) |set| {
            if (set.retired or set.leased) continue;
            for (set.slabs[0..set.begun]) |*operand| {
                if (set.skip_absent and !operand.present) continue;
                if (operand.slab) |slab| slab.dropMark();
            }
        }
    }

    /// Publishes and retires every acquired slab in `set_idx` (no lease retained).
    pub fn retireSet(self: *FillTxn, set_idx: usize) !void {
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
    pub fn publishAndLease(self: *FillTxn, set_idx: usize) !void {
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
    pub fn commitToStaged(self: *FillTxn, st: *Staged) void {
        std.debug.assert(self.state == .active);
        std.debug.assert(self.set_count == st.sets);
        std.debug.assert(self.marks.items.len == 0);
        for (0..self.set_count) |k| st.begun[k] = self.sets[k].begun;
        self.state = .committed;
    }

    /// Disarms rollback, removes any fill range marks owned by the transaction, and returns leases from `publishAndLease`.
    pub fn commit(self: *FillTxn) [HELD_MAX]?HeldLease {
        std.debug.assert(self.state == .active);
        for (self.marks.items) |begin| fill_marks.remove(begin);
        self.marks.clearRetainingCapacity();
        self.state = .committed;
        return self.held;
    }

    pub fn rollback(self: *FillTxn) void {
        if (self.state != .active) return;
        self.state = .rolled_back;

        slabs_mod.releaseHeld(self.held[0..self.held_count]);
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

/// RAII staging transactions for arena-tail aliasing (`installAliasedLayers`) and lease handoff (`acquireAliasLease`).
/// Every fallible allocation, Metal wrapper build, or arena lease acquisition completes BEFORE any `LayerState`
/// is mutated; the final commit loop is infallible so UAF, double-free, and partial layer mutation are impossible.
pub const AliasTransaction = struct {
    pub const UnionHooks = struct {
        ctx: *anyopaque,
        has_union: *const fn (*anyopaque) bool,
        ensure_union_from: *const fn (*anyopaque, u16) anyerror!void,
        drop_union: *const fn (*anyopaque) void,
    };

    pub const Install = struct {
        pub const Entry = struct {
            layer_index: u16,
            slices: [][]align(io_mod.align_bytes) u8,
            slabs: []SlabOperand,
            bank: Ragged,
        };

        allocator: std.mem.Allocator,
        s: mlx.mlx_stream,
        layers: []LayerState,
        union_hooks: UnionHooks,
        entries: std.ArrayList(Entry) = .empty,
        created_union: bool = false,
        committed: bool = false,

        pub fn init(allocator: std.mem.Allocator, s: mlx.mlx_stream, layers: []LayerState, union_hooks: UnionHooks) Install {
            return .{ .allocator = allocator, .s = s, .layers = layers, .union_hooks = union_hooks };
        }

        pub fn deinit(self: *Install) void {
            if (!self.committed) {
                for (self.entries.items) |*entry| {
                    // Release bank references to `entry.slabs` before destroying the slab operands.
                    entry.bank.deinit();
                    for (entry.slabs) |*operand| operand.destroy(self.allocator, self.s);
                    self.allocator.free(entry.slabs);
                    self.allocator.free(entry.slices);
                }
                if (self.created_union) self.union_hooks.drop_union(self.union_hooks.ctx);
            }
            self.entries.deinit(self.allocator);
            self.* = undefined;
        }

        pub fn ensureUnion(self: *Install, from: u16) !void {
            const had_union = self.union_hooks.has_union(self.union_hooks.ctx);
            try self.union_hooks.ensure_union_from(self.union_hooks.ctx, from);
            if (!had_union) self.created_union = true;
        }

        pub fn stageLayer(self: *Install, li: u16, gl: *GroupedLayer, tail: []align(io_mod.align_bytes) u8, offset: usize) !usize {
            try self.entries.ensureUnusedCapacity(self.allocator, 1);

            const slices = try self.allocator.alloc([]align(io_mod.align_bytes) u8, quant.component_count);
            errdefer self.allocator.free(slices);
            var cursor = offset;
            const per_group = gl.slots[0..gl.groups.count];
            for (slices, 0..) |*dst_slice, ci| {
                const sz = slabs_mod.groupedSlabBytes(gl, per_group, gl.cache_slots, null, ci);
                dst_slice.* = @alignCast(tail[cursor..][0..sz]);
                cursor += sz;
            }

            const new_slabs = try slabs_mod.createGroupedSlabsAliased(self.allocator, gl, per_group, gl.cache_slots, self.s, slices);
            errdefer {
                for (new_slabs) |*operand| operand.destroy(self.allocator, self.s);
                self.allocator.free(new_slabs);
            }

            const new_bank = try gl.makeCacheBank(self.s, new_slabs);

            self.entries.appendAssumeCapacity(.{
                .layer_index = li,
                .slices = slices,
                .slabs = new_slabs,
                .bank = new_bank,
            });
            return cursor;
        }

        /// Infallibly copies warm slab bytes into `tail` and swaps all staged layers into `layers`.
        /// When zero layers were staged, leaves `committed == false` so `deinit()` tears down any `created_union`.
        pub fn commit(self: *Install) usize {
            if (self.entries.items.len == 0) return 0;
            for (self.entries.items) |entry| {
                const layer = &self.layers[entry.layer_index];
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
                for (layer.slabs) |*operand| operand.destroy(self.allocator, self.s);
                if (layer.slabs.len != 0) self.allocator.free(layer.slabs);
                layer.slabs = entry.slabs;
                layer.alias_slices = entry.slices;
                layer.aliased = true;
                gl.cache_ragged = entry.bank;
            }
            self.committed = true;
            return self.entries.items.len;
        }
    };

    pub const Lease = struct {
        pub const Entry = struct {
            layer_index: u16,
            saved: []u16,
        };

        allocator: std.mem.Allocator,
        layers: []LayerState,
        wait_ctx: *anyopaque,
        wait_layer: *const fn (*anyopaque, u16) void,
        entries: std.ArrayList(Entry) = .empty,
        committed: bool = false,

        pub fn init(allocator: std.mem.Allocator, layers: []LayerState, wait_ctx: *anyopaque, wait_layer: *const fn (*anyopaque, u16) void) Lease {
            return .{ .allocator = allocator, .layers = layers, .wait_ctx = wait_ctx, .wait_layer = wait_layer };
        }

        pub fn deinit(self: *Lease) void {
            if (self.entries.capacity != 0) {
                if (!self.committed) {
                    for (self.entries.items) |entry| {
                        if (entry.saved.len != 0) self.allocator.free(entry.saved);
                    }
                }
                self.entries.deinit(self.allocator);
            }
            self.* = undefined;
        }

        pub fn stageLayers(self: *Lease) !void {
            var eligible: usize = 0;
            for (self.layers) |*layer| {
                if (layer.aliased and layer.active and !layer.borrowed and layer.grouped != null) eligible += 1;
            }
            if (eligible == 0) return;
            try self.entries.ensureTotalCapacity(self.allocator, eligible);
            for (self.layers, 0..) |*layer, li| {
                if (!layer.aliased or !layer.active or layer.borrowed) continue;
                const gl = layer.grouped orelse continue;
                self.wait_layer(self.wait_ctx, @intCast(li));
                var ready_count: usize = 0;
                for (gl.caches[0..gl.caches_made]) |*cache| {
                    for (cache.slot_to_expert, cache.ready) |expert, ready| {
                        if (ready and expert != std.math.maxInt(u16)) ready_count += 1;
                    }
                }
                const saved: []u16 = if (ready_count == 0) &.{} else try self.allocator.alloc(u16, ready_count);
                errdefer if (saved.len != 0) self.allocator.free(saved);
                if (ready_count != 0) {
                    const SavedEntry = struct { expert: u16, seg: u8, age: u64 };
                    const ranked = try self.allocator.alloc(SavedEntry, ready_count);
                    defer self.allocator.free(ranked);
                    var at: usize = 0;
                    for (gl.caches[0..gl.caches_made], 0..) |*cache, g| {
                        for (cache.slot_to_expert, cache.ready, cache.segments, cache.ages) |expert, ready, seg, age| {
                            if (ready and expert != std.math.maxInt(u16)) {
                                ranked[at] = .{ .expert = @intCast(gl.groups.base[g] + expert), .seg = seg, .age = age };
                                at += 1;
                            }
                        }
                    }
                    // Preserve SLRU/recency order (oldest probationary first, hottest protected last) across alias lease/release.
                    std.mem.sort(SavedEntry, ranked[0..at], {}, struct {
                        fn less(_: void, a: SavedEntry, b: SavedEntry) bool {
                            if (a.seg != b.seg) return a.seg < b.seg;
                            return a.age < b.age;
                        }
                    }.less);
                    for (ranked[0..at], saved) |entry, *dst| dst.* = entry.expert;
                }
                self.entries.appendAssumeCapacity(.{ .layer_index = @intCast(li), .saved = saved });
            }
        }

        /// Acquires the arena tail lease first, then infallibly commits every staged layer's saved list and cache reset.
        pub fn takeAndCommit(self: *Lease) !void {
            try core.arenaTakeLease();
            if (self.entries.items.len == 0) {
                self.committed = true;
                return;
            }
            for (self.entries.items) |entry| {
                const layer = &self.layers[entry.layer_index];
                const gl = layer.grouped.?;
                if (layer.saved.len != 0) self.allocator.free(layer.saved);
                layer.saved = entry.saved;
                gl.resetCaches();
                layer.borrowed = true;
                layer.spec_dirty = true;
            }
            self.committed = true;
        }
    };
};

fn markResolvedReady(cache: *GroupCache, resolution: *const cache_mod.GroupResolution) void {
    for (resolution.bindings) |binding| {
        if (binding.hit) continue;
        if (binding.slot) |slot| cache.markReady(slot);
    }
}

fn expectCacheIs(want: *const CacheSnapshot, cache: *const GroupCache) !void {
    const t = std.testing;
    try t.expectEqualSlices(i32, want.expert_to_slot, cache.expert_to_slot);
    try t.expectEqualSlices(u16, want.slot_to_expert, cache.slot_to_expert);
    try t.expectEqualSlices(u64, want.ages, cache.ages);
    try t.expectEqualSlices(bool, want.ready, cache.ready);
    try t.expectEqualSlices(u64, want.prefetch_seq, cache.prefetch_seq);
    try t.expectEqualSlices(u8, want.segments, cache.segments);
    try t.expectEqual(want.tick, cache.tick);
    try t.expectEqual(want.next_prefetch_seq, cache.next_prefetch_seq);
    try t.expectEqual(want.protected_count, cache.protected_count);
}

test "expert stream: a staged route's range whose record cannot be kept is not left marked" {
    const t = std.testing;
    const live = fill_marks.liveCount();
    var st: Staged = .{ .layer = 0, .gl = undefined, .groups = 1, .sets = 1 };
    defer for (&st.marks) |*list| list.deinit(t.allocator);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try expectError(error.OutOfMemory, st.mark(failing.allocator(), 1, .{ 1 << 20, 2 << 20 }));
    // Nothing unmarks a range the route does not hold: left marked, every pass that binds it is refused for good.
    try t.expectEqual(live, fill_marks.liveCount());
    try t.expect(!fill_marks.snapshot().meets(1 << 20, 1));

    try st.mark(t.allocator, 1, .{ 1 << 20, 2 << 20 });
    try t.expect(fill_marks.snapshot().meets(1 << 20, 1));
    st.unmark(1);
    try t.expectEqual(live, fill_marks.liveCount());
}

test "FillTxn: partial beginSlabs failure, pre-barrier restore vs post-barrier invalidate, lease rollback, and markRange OOM" {
    const t = std.testing;
    const base_marks = fill_marks.liveCount();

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
        try expectError(error.SlabLeased, txn.beginSlabs(&slabs, .all));
        try t.expectEqual(io_mod.SlabState.reclaimable, slabs[0].slab.?.stateOf());
        try t.expectEqual(io_mod.SlabState.reclaimable, slabs[1].slab.?.stateOf());
        try t.expectEqual(io_mod.SlabState.leased, slabs[2].slab.?.stateOf());
        try t.expectEqual(io_mod.SlabState.free, slabs[3].slab.?.stateOf());
        try t.expectEqual(base_marks, fill_marks.liveCount());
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
    try t.expectEqual(base_marks, fill_marks.liveCount());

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
    try t.expectEqual(base_marks, fill_marks.liveCount());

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
    try t.expectEqual(base_marks, fill_marks.liveCount());

    // 4. markRange reserves capacity before adding to fill_marks (no leak on OOM) and removes marks on rollback.
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    {
        var txn = FillTxn.init(failing.allocator(), null);
        defer txn.deinit();
        try expectError(error.OutOfMemory, txn.markRange(.{ 4 << 20, 5 << 20 }));
        try t.expectEqual(base_marks, fill_marks.liveCount());
    }
    {
        var txn = FillTxn.init(t.allocator, null);
        defer txn.deinit();
        try txn.markRange(.{ 4 << 20, 5 << 20 });
        try t.expect(fill_marks.snapshot().meets(4 << 20, 1));
    }
    try t.expectEqual(base_marks, fill_marks.liveCount());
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
    try t.expectEqual(base_marks, fill_marks.liveCount());
    for (&slabs) |*op| try t.expectEqual(io_mod.SlabState.leased, op.slab.?.stateOf());
    slabs_mod.releaseHeld(&committed_held);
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
            try expectError(error.OutOfMemory, txn.publishAndLease(set_idx));
            try t.expectEqual(io_mod.SlabState.leased, oom_slabs[0].slab.?.stateOf());
            try t.expectEqual(io_mod.SlabState.leased, oom_slabs[1].slab.?.stateOf());
            try t.expectEqual(io_mod.SlabState.ready, oom_slabs[2].slab.?.stateOf());
            try t.expectEqual(io_mod.SlabState.filling, oom_slabs[3].slab.?.stateOf());
        }
        for (&oom_slabs) |*op| {
            try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
            try t.expectEqual(@as(usize, 0), op.slab.?.readerCount());
        }
        try t.expectEqual(base_marks, fill_marks.liveCount());
    }
}

test "FillTxn captureSnapshot and captureUndo increment shared snapshot counter atomically across threads" {
    const t = std.testing;
    const n_threads: usize = 4;
    const iters: usize = 4000;
    var shared_counter: u64 = 0;

    const Worker = struct {
        fn run(counter: *u64, use_undo: bool, err_out: *?anyerror) void {
            const alloc = std.heap.c_allocator;
            var cache = GroupCache.init(alloc, 2, 4) catch |e| {
                err_out.* = e;
                return;
            };
            defer cache.deinit();
            for (0..iters) |_| {
                var txn = FillTxn.init(alloc, null);
                defer txn.deinit();
                if (use_undo) {
                    txn.captureUndo(&cache, &.{0}, counter) catch |e| {
                        err_out.* = e;
                        return;
                    };
                } else {
                    txn.captureSnapshot(&cache, counter) catch |e| {
                        err_out.* = e;
                        return;
                    };
                }
            }
        }
    };

    var threads: [n_threads]std.Thread = undefined;
    var errs: [n_threads]?anyerror = @splat(null);
    for (0..n_threads) |i| {
        threads[i] = try std.Thread.spawn(.{}, Worker.run, .{ &shared_counter, (i & 1) == 1, &errs[i] });
    }
    for (threads) |th| th.join();
    for (errs) |maybe_err| if (maybe_err) |e| return e;
    try t.expectEqual(@as(u64, n_threads * iters), @atomicLoad(u64, &shared_counter, .acquire));
}

test "FillTxn: two-stage decode overlap keeps cache slabs unmarked while union fills and rolls back cleanly" {
    const t = std.testing;
    const base_marks = fill_marks.liveCount();

    var union_slabs: [2]SlabOperand = undefined;
    var cache_slabs: [2]SlabOperand = undefined;
    var u_made: usize = 0;
    var c_made: usize = 0;
    defer {
        for (union_slabs[0..u_made]) |*op| op.slab.?.destroy();
        for (cache_slabs[0..c_made]) |*op| op.slab.?.destroy();
    }
    while (u_made < union_slabs.len) : (u_made += 1) {
        const s = try io_mod.PageSlab.create(t.allocator, io_mod.align_bytes);
        union_slabs[u_made] = .{ .present = true, .slab = s, .stride = io_mod.align_bytes, .count = 1 };
    }
    while (c_made < cache_slabs.len) : (c_made += 1) {
        const s = try io_mod.PageSlab.create(t.allocator, io_mod.align_bytes);
        cache_slabs[c_made] = .{ .present = true, .slab = s, .stride = io_mod.align_bytes, .count = 1 };
    }

    var cache = try GroupCache.init(t.allocator, 2, 4);
    defer cache.deinit();
    var warm = try cache.resolve(t.allocator, &.{ 0, 1 });
    defer warm.deinit(t.allocator);
    markResolvedReady(&cache, &warm);
    var before = try CacheSnapshot.take(t.allocator, &cache);
    defer before.deinit(t.allocator);

    // 1. Happy two-stage overlap: stage 1 marks ONLY union_slabs (cache_slabs unmarked -> zero ReadsFillingSlab);
    //    stage 2 publishes/leases union_slabs, then fills/retires cache_slabs and commits.
    {
        var txn = FillTxn.init(t.allocator, null);
        defer txn.deinit();
        const u_idx = try txn.beginSlabs(&union_slabs, .all);
        try t.expect(txn.isSetFilling(u_idx));
        const snap = fill_marks.snapshot();
        for (&union_slabs) |op| try t.expect(snap.meets(@intFromPtr(op.slab.?.bytes.ptr), op.slab.?.bytes.len));
        for (&cache_slabs) |op| try t.expect(!snap.meets(@intFromPtr(op.slab.?.bytes.ptr), op.slab.?.bytes.len));

        try txn.publishAndLease(u_idx);
        try t.expect(!txn.isSetFilling(u_idx));
        try t.expectEqual(base_marks, fill_marks.liveCount());

        const c_idx = try txn.beginSlabs(&cache_slabs, .all);
        try t.expect(txn.isSetFilling(c_idx));
        txn.markIoStarted();
        try txn.retireSet(c_idx);
        try t.expect(!txn.isSetFilling(c_idx));
        try t.expectEqual(base_marks, fill_marks.liveCount());

        const held = txn.commit();
        defer slabs_mod.releaseHeld(&held);
        for (&union_slabs) |op| try t.expectEqual(io_mod.SlabState.leased, op.slab.?.stateOf());
        for (&cache_slabs) |op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
    }
    try t.expectEqual(base_marks, fill_marks.liveCount());

    // 2. Abort after stage 1 restores cache snapshot, clears union marks, and never touches cache_slabs.
    {
        var txn = FillTxn.init(t.allocator, null);
        defer txn.deinit();
        try txn.captureUndo(&cache, &.{ 0, 2 }, null);
        var miss = try cache.resolve(t.allocator, &.{ 0, 2 });
        miss.deinit(t.allocator);
        _ = try txn.beginSlabs(&union_slabs, .all);
    }
    try expectCacheIs(&before, &cache);
    for (&union_slabs) |op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
    for (&cache_slabs) |op| try t.expectEqual(io_mod.SlabState.reclaimable, op.slab.?.stateOf());
    try t.expectEqual(base_marks, fill_marks.liveCount());
}

test "FillTxn: SLRU pre-barrier rollback restores ages, segments, protected_count, and tick after promotion+demotion" {
    const t = std.testing;
    var cache = try GroupCache.initWithPolicy(t.allocator, 4, 8, .slru);
    defer cache.deinit();
    try t.expectEqual(@as(u16, 3), cache.protected_cap);

    // Populate slots 0..3 (all probationary initially) and promote 0, 1, 2 to fill the protected segment.
    var init_res = try cache.resolve(t.allocator, &.{ 0, 1, 2, 3 });
    defer init_res.deinit(t.allocator);
    markResolvedReady(&cache, &init_res);
    var promote = try cache.resolve(t.allocator, &.{ 0, 1, 2 });
    defer promote.deinit(t.allocator);
    try t.expectEqual(@as(u16, 3), cache.protected_count);

    var before = try CacheSnapshot.take(t.allocator, &cache);
    defer before.deinit(t.allocator);

    var age_log: std.ArrayList(AgedSlot) = .empty;
    defer age_log.deinit(t.allocator);
    try age_log.ensureTotalCapacity(t.allocator, 16);

    // 1. Single promotion+demotion (expert 3 promotes, oldest protected expert 0 demotes): zero heap allocs via age_log.
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    {
        var txn = FillTxn.init(failing.allocator(), &age_log);
        defer txn.deinit();
        try txn.captureUndo(&cache, &.{3}, null);
        try t.expect(txn.caches[0].undo == .touched);
        var res = try cache.resolve(t.allocator, &.{3});
        res.deinit(t.allocator);
        try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[3])]);
        try t.expectEqual(@as(u8, 0), cache.segments[@intCast(cache.expert_to_slot[0])]);
        try t.expectEqual(@as(u16, 3), cache.protected_count);
        // Drop without markIoStarted or commit -> restores exact ages, segments, protected_count, and tick.
    }
    try expectCacheIs(&before, &cache);

    // 2. Oldest protected (0) ALSO hit in the same batch as probationary (3): 0 is touched first, so 1 demotes instead!
    age_log.clearRetainingCapacity();
    {
        var txn = FillTxn.init(failing.allocator(), &age_log);
        defer txn.deinit();
        try txn.captureUndo(&cache, &.{ 0, 3 }, null);
        try t.expect(txn.caches[0].undo == .touched);
        var res = try cache.resolve(t.allocator, &.{ 0, 3 });
        res.deinit(t.allocator);
        try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[0])]);
        try t.expectEqual(@as(u8, 1), cache.segments[@intCast(cache.expert_to_slot[3])]);
        try t.expectEqual(@as(u8, 0), cache.segments[@intCast(cache.expert_to_slot[1])]);
        try t.expectEqual(@as(u16, 3), cache.protected_count);
    }
    try expectCacheIs(&before, &cache);

    // 3. Post-barrier rollback after a miss evicts a protected slot keeps protected_count exact.
    {
        var txn = FillTxn.init(t.allocator, &age_log);
        defer txn.deinit();
        try txn.captureUndo(&cache, &.{ 0, 1, 2, 4 }, null);
        var res = try cache.resolve(t.allocator, &.{ 0, 1, 2, 4 });
        res.deinit(t.allocator);
        txn.markIoStarted();
    }
    var actual_prot: u16 = 0;
    for (cache.segments) |seg| {
        if (seg == 1) actual_prot += 1;
    }
    try t.expectEqual(actual_prot, cache.protected_count);
    try t.expectEqual(@as(i32, -1), cache.expert_to_slot[4]);
}

test "AliasTransaction.Lease.stageLayers preserves SLRU segment and recency order (oldest probationary to hottest protected)" {
    const t = std.testing;
    var groups: quant.LayerGroups = .{ .count = 1 };
    groups.experts[0] = 16;
    groups.base[0] = 0;
    groups.n[0] = .{ 32, 32, 32 };
    const probe: GroupedLayer = .{ .groups = groups, .hidden = 128, .inter = 128 };
    var gl = try GroupedLayer.initWithPolicy(t.allocator, groups, 128, 128, 4 * probe.expertBytes(0), false, false, .slru);
    defer gl.deinitCaches();

    // Seed {0, 1, 2, 3} into probationary, then promote {0, 2} to protected (2 newest protected),
    // and touch 1? No, leave {1, 3} probationary (1 older, 3 newer).
    var r0 = try gl.caches[0].resolve(t.allocator, &.{ 0, 1, 2, 3 });
    defer r0.deinit(t.allocator);
    markResolvedReady(&gl.caches[0], &r0);
    var r1 = try gl.caches[0].resolve(t.allocator, &.{ 0, 2 });
    defer r1.deinit(t.allocator);

    var layers = [_]LayerState{.{
        .cache = GroupCache.empty(t.allocator),
        .grouped = &gl,
        .active = true,
        .aliased = true,
    }};
    const noopWait = struct {
        fn wait(_: *anyopaque, _: u16) void {}
    }.wait;
    var dummy: u8 = 0;
    var lease_txn = AliasTransaction.Lease.init(t.allocator, &layers, @ptrCast(&dummy), noopWait);
    defer lease_txn.deinit();
    try lease_txn.stageLayers();
    try t.expectEqual(@as(usize, 1), lease_txn.entries.items.len);
    // Expected order: oldest probationary (1), newer probationary (3), oldest protected (0), hottest protected (2).
    try t.expectEqualSlices(u16, &.{ 1, 3, 0, 2 }, lease_txn.entries.items[0].saved);
}
