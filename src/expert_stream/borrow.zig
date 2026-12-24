//! Layer pool borrowing/restoration, resident union workspace lifecycle, and
//! arena-tail slab aliasing for `expert_stream.Engine`.
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only lower `expert_stream/`
//! leaves (`slabs`, `txn`) and shared low-level modules (`mlx`, `tensor/core`,
//! `tensor/pool_class`, `log`, `expert_io`, `expert_quant`, `sushi_trellis`). Never imports
//! `expert_stream.zig`, runtime/server callers, or architecture modules.
const std = @import("std");
const mlx = @import("../tensor.zig");
const core = @import("../tensor/core.zig");
const pool_class = @import("../tensor/pool_class.zig");
const log = @import("../log.zig");
const io_mod = @import("../expert_io.zig");
const quant = @import("../expert_store.zig");
const sushi_trellis = @import("sushi_trellis");
const slabs_mod = @import("slabs.zig");
const txn_mod = @import("txn.zig");

const SlabOperand = slabs_mod.SlabOperand;
const GroupedLayer = slabs_mod.GroupedLayer;
const LayerState = slabs_mod.LayerState;
const rate_groups_pool = slabs_mod.rate_groups_pool;
const AliasTransaction = txn_mod.AliasTransaction;
const Ragged = sushi_trellis.Ragged;

pub const AliasPlan = struct {
    borrow_from: u16,
    layer_count: u16,
    total_bytes: u64,
};

pub fn BorrowFor(comptime Deps: type) type {
    const Engine = Deps.Engine;

    return struct {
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
            while (li < self.layers.len) : (li += 1) bytes += poolBytes(self, @intCast(li));
            return bytes -| unionPending(self);
        }

        /// The bytes the union workspace takes: its nine slabs and the meta table of each layer that may be released.
        pub fn unionBytes(self: *const Engine) u64 {
            const parts = unionParts(self);
            return parts.slabs + parts.metas * parts.meta;
        }

        /// What making the union workspace may take from `lentReading`: its slabs, and each meta table at its pool class
        /// twice, since one the engine takes from its free buffers leaves their credit too.
        fn unionReadBound(self: *const Engine) u64 {
            const parts = unionParts(self);
            return parts.slabs + parts.metas * 2 * pool_class.poolBytes(parts.meta);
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
            return .{ .slabs = slabs, .meta = @as(u64, self.geometry.kept()) * sushi_trellis.rate_groups.META_WORDS * 4, .metas = metas };
        }

        /// What a resident pack's first release must first pay for the union workspace; 0 once it exists.
        pub fn unionPending(self: *const Engine) u64 {
            return if (self.plan.resident and self.grouped_union.len == 0) unionBytes(self) else 0;
        }

        /// A resident pack makes the union workspace for its released layers, sized for the widest of all of them.
        fn ensureUnionFrom(self: *Engine, from: u16) !void {
            const created_slabs = self.grouped_union.len == 0;
            if (created_slabs) {
                var widest: ?*const GroupedLayer = null;
                for (self.layers) |*layer| if (layer.grouped) |g| {
                    widest = g;
                };
                const shape = widest orelse return error.ExpertLayerNotGrouped;
                self.grouped_union = try slabs_mod.createGroupedSlabs(self.allocator, shape, null, self.geometry.kept(), self.s, self.union_elems);
            }
            errdefer if (created_slabs) dropUnion(self);
            var newly_built: std.ArrayList(u16) = .empty;
            defer newly_built.deinit(self.allocator);
            errdefer if (!created_slabs) {
                for (newly_built.items) |li| self.layers[li].grouped.?.union_ragged.deinit();
            };
            var pool_buf: [quant.rate_group_limit]rate_groups_pool = undefined;
            const start: usize = @min(@as(usize, from), self.layers.len);
            for (self.layers[start..], start..) |*layer, li| {
                const g = layer.grouped orelse continue;
                if (g.union_ragged.meta.ctx != null) continue;
                if (!created_slabs) try newly_built.ensureUnusedCapacity(self.allocator, 1);
                g.union_ragged = try Ragged.initPoolsAligned(self.s, g.hidden, g.inter, g.pools(true, &pool_buf), g.alignWords(), slabs_mod.slabTriple(self.grouped_union, 0), slabs_mod.slabTriple(self.grouped_union, 1), slabs_mod.slabTriple(self.grouped_union, 2));
                g.union_ragged.tile_major = g.tile_major;
                g.union_ragged.model_experts = @intCast(g.expertCount());
                if (!created_slabs) newly_built.appendAssumeCapacity(@intCast(li));
            }
        }

        pub fn dropUnion(self: *Engine) void {
            for (self.layers) |*layer| if (layer.grouped) |g| g.union_ragged.deinit();
            for (self.grouped_union) |*operand| operand.destroy(self.allocator, self.s);
            if (self.grouped_union.len != 0) self.allocator.free(self.grouped_union);
            self.grouped_union = &.{};
        }

        /// Publishes what a prefill may still borrow (`ModelConfig.expert_borrow_bytes`) and what is lent (`lent_total`,
        /// this engine's share in `ModelConfig.expert_lent_bytes`).
        pub fn publishBorrowable(self: *Engine) void {
            if (self.borrow_publish) |dst| @atomicStore(u64, dst, borrowableBytes(self), .monotonic);
            publishLent(self, lentOutstanding(self));
            if (self.lent_publish) |dst| @atomicStore(u64, dst, self.lent_published, .monotonic);
        }

        pub fn publishLent(self: *Engine, lent: u64) void {
            _ = Deps.lentTotal().fetchAdd(lent, .monotonic);
            _ = Deps.lentTotal().fetchSub(self.lent_published, .monotonic);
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
            if (any and self.grouped_union.len == 0) lent += @intCast(unionReadBound(self));
            return @intCast(@max(lent, 0));
        }

        /// Releases rate-grouped layer `li`'s pool: its experts are remembered, its bank dropped and its slabs unmapped
        /// once MLX lets go of them. Until `restoreLayer` its routes read through the union workspace. Returns the bytes
        /// MLX gave back (a slab whose release timed out stays mapped and is not counted).
        pub fn borrowLayer(self: *Engine, li: u16) !u64 {
            self.prefetchWait(li);
            const layer = &self.layers[li];
            const gl = layer.grouped orelse return error.ExpertLayerNotGrouped;
            if (layer.aliased) return error.ExpertLayerAliased;
            if (layer.borrowed) return 0;
            self.drainPendingReaders();
            _ = mlx.mlx_synchronize(self.s);
            const SavedEntry = struct { expert: u16, seg: u8, age: u64 };
            var ranked: std.ArrayList(SavedEntry) = .empty;
            defer ranked.deinit(self.allocator);
            for (gl.caches[0..gl.caches_made], 0..) |*cache, g| {
                for (cache.slot_to_expert, cache.ready, cache.segments, cache.ages) |expert, ready, seg, age| {
                    if (ready and expert != std.math.maxInt(u16)) {
                        try ranked.append(self.allocator, .{ .expert = @intCast(gl.groups.base[g] + expert), .seg = seg, .age = age });
                    }
                }
            }
            // Preserve SLRU/recency order (oldest probationary first, hottest protected last) across borrow/restore.
            std.mem.sort(SavedEntry, ranked.items, {}, struct {
                fn less(_: void, a: SavedEntry, b: SavedEntry) bool {
                    if (a.seg != b.seg) return a.seg < b.seg;
                    return a.age < b.age;
                }
            }.less);
            const saved = try self.allocator.alloc(u16, ranked.items.len);
            for (ranked.items, saved) |entry, *dst| dst.* = entry.expert;
            layer.saved = saved;
            const before = Deps.lentReading();
            const freed = dropPool(self, layer, gl);
            // Measured as the pool leaves, so every exit that leaves the layer released publishes it, stranded included.
            layer.lent_read = Deps.lentReading() - before;
            layer.borrowed = true;
            layer.lent = freed;
            defer publishBorrowable(self);
            // Released first, so the workspace comes out of the pool it replaces; without one the layer takes its pool back.
            ensureUnionFrom(self, @min(self.borrow_from, li)) catch |e| {
                restoreLayer(self, li) catch |re| log.err("[expert-stream] layer {d} stays released with no union workspace until the next forward: {s}\n", .{ li, @errorName(re) });
                return e;
            };
            return freed;
        }

        /// A released layer reads its picks through the union workspace. One left without it (a release whose take-back
        /// failed too) gets the workspace, else its pool back; when neither can be made the forward is refused.
        pub fn healReleased(self: *Engine) !void {
            var min_borrowed: ?u16 = null;
            var needs_union = self.grouped_union.len == 0;
            for (self.layers, 0..) |*layer, li| {
                if (!layer.borrowed) continue;
                if (min_borrowed == null) min_borrowed = @intCast(li);
                if (layer.grouped) |gl| if (gl.union_ragged.meta.ctx == null) {
                    needs_union = true;
                };
            }
            const first_borrowed = min_borrowed orelse return;
            if (!needs_union) return;
            if (ensureUnionFrom(self, @min(self.borrow_from, first_borrowed))) |_| {
                publishBorrowable(self);
                return;
            } else |union_err| for (self.layers, 0..) |*layer, li| {
                if (!layer.borrowed) continue;
                restoreLayer(self, @intCast(li)) catch |e| {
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
            if (layer.aliased) return error.ExpertLayerAliased;
            if (!layer.borrowed) return;
            try rebuildPool(self, layer, gl);
            errdefer {
                self.drainPendingReaders();
                _ = mlx.mlx_synchronize(self.s);
                _ = dropPool(self, layer, gl);
            }
            // The refill reads into the pool, which only a layer that is not released has.
            layer.borrowed = false;
            errdefer layer.borrowed = true;
            if (layer.saved.len != 0) {
                const stats = layer.stats;
                defer layer.stats = stats;
                var prepared = try self.prepareHost(li, layer.saved);
                prepared.deinitImmediate();
            }
            if (self.plan.resident or self.layerAllKeptReady(li)) try Deps.buildResidentMap(self, li);
            self.allocator.free(layer.saved);
            layer.saved = &.{};
            publishBorrowable(self);
            if (!self.plan.resident) return;
            for (self.layers) |*other| if (other.borrowed) return;
            self.drainPendingReaders();
            _ = mlx.mlx_synchronize(self.s);
            dropUnion(self);
            publishBorrowable(self);
        }

        fn rebuildPool(self: *Engine, layer: *LayerState, gl: *GroupedLayer) !void {
            layer.slabs = try slabs_mod.createGroupedSlabs(self.allocator, gl, gl.slots[0..gl.groups.count], gl.cache_slots, self.s, null);
            errdefer {
                for (layer.slabs) |*operand| operand.destroy(self.allocator, self.s);
                self.allocator.free(layer.slabs);
                layer.slabs = &.{};
            }
            try gl.buildCacheBank(self.s, layer.slabs);
            errdefer gl.cache_ragged.deinit();
            try gl.initCaches(self.allocator);
        }

        /// Computes how many active rate-grouped layers from `borrow_from` upward fit within `budget` (or all if null).
        pub fn aliasPlan(self: *const Engine, borrow_from: u16, budget: ?u64) AliasPlan {
            var total: u64 = 0;
            var count: u16 = 0;
            for (self.layers, 0..) |*layer, li| {
                if (li < borrow_from or !layer.active) continue;
                if (!self.plan.resident and layer.resident_map.ctx != null) continue;
                const gl = layer.grouped orelse continue;
                const need = slabs_mod.layerSlabBytes(gl);
                if (budget) |cap| if (total + need > cap) break;
                total += need;
                count += 1;
            }
            return .{ .borrow_from = borrow_from, .layer_count = count, .total_bytes = total };
        }

        fn aliasHasUnion(ctx: *anyopaque) bool {
            const self: *const Engine = @ptrCast(@alignCast(ctx));
            return self.grouped_union.len != 0;
        }

        fn aliasEnsureUnionFrom(ctx: *anyopaque, from: u16) anyerror!void {
            const self: *Engine = @ptrCast(@alignCast(ctx));
            try ensureUnionFrom(self, from);
        }

        fn aliasDropUnion(ctx: *anyopaque) void {
            const self: *Engine = @ptrCast(@alignCast(ctx));
            dropUnion(self);
        }

        fn aliasPrefetchWait(ctx: *anyopaque, li: u16) void {
            const self: *Engine = @ptrCast(@alignCast(ctx));
            self.prefetchWait(li);
        }

        /// Replaces pool slabs for active grouped layers `[borrow_from..)` that fit in `tail` with aliases over `tail`,
        /// preserving any already-warm slab contents and caches while keeping Metal wrappers fixed for zero-churn leasing.
        pub fn installAliasedLayers(self: *Engine, borrow_from: u16, tail: []align(io_mod.align_bytes) u8) !usize {
            var txn = AliasTransaction.Install.init(self.allocator, self.s, self.layers, .{
                .ctx = self,
                .has_union = aliasHasUnion,
                .ensure_union_from = aliasEnsureUnionFrom,
                .drop_union = aliasDropUnion,
            });
            defer txn.deinit();
            try txn.ensureUnion(@min(self.borrow_from, borrow_from));
            self.drainPendingReaders();
            _ = mlx.mlx_synchronize(self.s);
            var offset: usize = 0;
            for (self.layers, 0..) |*layer, li| {
                if (li < borrow_from or !layer.active or layer.borrowed or layer.aliased) continue;
                if (!self.plan.resident and layer.resident_map.ctx != null) continue;
                const gl = layer.grouped orelse continue;
                const need: usize = @intCast(slabs_mod.layerSlabBytes(gl));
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
            var txn = AliasTransaction.Lease.init(self.allocator, self.layers, self, aliasPrefetchWait);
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
                    prepared.deinitImmediate();
                    self.allocator.free(layer.saved);
                    layer.saved = &.{};
                }
                layer.spec_dirty = true;
            }
        }

        /// Migrates all aliased layers back onto owned pool slabs before a co-resident load grows the shared wide arena,
        /// preserving warm slab contents (when not borrowed) or refilling saved experts (when the tail lease was held)
        /// and leaving every migrated layer live (`aliased = false`, `borrowed = false`).
        /// Atomic against staging/allocation failures: if allocating owned slabs or cache banks fails, zero layers are mutated.
        pub fn unaliasToOwnedPools(self: *Engine) !void {
            var any_aliased = false;
            for (self.layers) |*layer| if (layer.aliased) {
                any_aliased = true;
                break;
            };
            if (!any_aliased) {
                if (core.arenaLeaseHeld()) try core.arenaReturnLease();
                return;
            }
            try core.arenaReturnLease();
            self.drainPendingReaders();
            _ = mlx.mlx_synchronize(self.s);

            const Entry = struct {
                layer_index: u16,
                slabs: []SlabOperand,
                bank: Ragged,
                was_borrowed: bool,
            };
            var entries: std.ArrayList(Entry) = .empty;
            var committed = false;
            defer {
                if (!committed) {
                    for (entries.items) |*entry| {
                        entry.bank.deinit();
                        for (entry.slabs) |*operand| operand.destroy(self.allocator, self.s);
                        self.allocator.free(entry.slabs);
                    }
                }
                entries.deinit(self.allocator);
            }

            for (self.layers, 0..) |*layer, li| {
                if (!layer.aliased) continue;
                self.prefetchWait(@intCast(li));
                const gl = layer.grouped orelse continue;
                try entries.ensureUnusedCapacity(self.allocator, 1);
                const new_slabs = try slabs_mod.createGroupedSlabs(self.allocator, gl, gl.slots[0..gl.groups.count], gl.cache_slots, self.s, null);
                errdefer {
                    for (new_slabs) |*operand| operand.destroy(self.allocator, self.s);
                    self.allocator.free(new_slabs);
                }
                const new_bank = try gl.makeCacheBank(self.s, new_slabs);
                entries.appendAssumeCapacity(.{
                    .layer_index = @intCast(li),
                    .slabs = new_slabs,
                    .bank = new_bank,
                    .was_borrowed = layer.borrowed,
                });
            }

            // Infallibly swap all aliased layers to their newly allocated owned pools so no reference to the arena tail remains.
            for (entries.items) |entry| {
                const layer = &self.layers[entry.layer_index];
                const gl = layer.grouped.?;
                if (!entry.was_borrowed and layer.slabs.len == quant.component_count) {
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
                if (layer.alias_slices.len != 0) self.allocator.free(layer.alias_slices);
                layer.alias_slices = &.{};
                layer.slabs = entry.slabs;
                gl.cache_ragged = entry.bank;
                layer.aliased = false;
                layer.borrowed = false;
                layer.spec_dirty = true;
                if (entry.was_borrowed and layer.resident_map.ctx != null) {
                    _ = mlx.mlx_array_free(layer.resident_map);
                    layer.resident_map = .{ .ctx = null };
                }
                if (!entry.was_borrowed and layer.saved.len != 0) {
                    self.allocator.free(layer.saved);
                    layer.saved = &.{};
                }
            }
            for (self.layers) |*layer| {
                if (!layer.aliased) continue;
                if (layer.alias_slices.len != 0) self.allocator.free(layer.alias_slices);
                layer.alias_slices = &.{};
                if (layer.saved.len != 0) {
                    self.allocator.free(layer.saved);
                    layer.saved = &.{};
                }
                if (layer.borrowed and layer.resident_map.ctx != null) {
                    _ = mlx.mlx_array_free(layer.resident_map);
                    layer.resident_map = .{ .ctx = null };
                }
                layer.aliased = false;
                layer.borrowed = false;
            }
            committed = true;

            // Refill layers whose tail lease was held when unaliasing began (best-effort warm restore onto live owned pools).
            for (entries.items) |entry| {
                if (!entry.was_borrowed) continue;
                const layer = &self.layers[entry.layer_index];
                var refilled = true;
                if (layer.saved.len != 0) {
                    const stats = layer.stats;
                    defer layer.stats = stats;
                    if (self.prepareHost(entry.layer_index, layer.saved)) |prepared_val| {
                        var prepared = prepared_val;
                        prepared.deinitImmediate();
                    } else |e| {
                        refilled = false;
                        log.warn("[expert-stream] layer {d} warm refill after unaliasToOwnedPools failed ({s}); experts will load on demand\n", .{ entry.layer_index, @errorName(e) });
                    }
                    self.allocator.free(layer.saved);
                    layer.saved = &.{};
                }
                if ((self.plan.resident or self.layerAllKeptReady(entry.layer_index)) and refilled) {
                    Deps.buildResidentMap(self, entry.layer_index) catch |e| {
                        log.warn("[expert-stream] layer {d} resident map rebuild after unaliasToOwnedPools failed ({s})\n", .{ entry.layer_index, @errorName(e) });
                    };
                }
            }
            publishBorrowable(self);
            if (self.plan.resident) blk: {
                for (self.layers) |*other| if (other.borrowed) break :blk;
                self.drainPendingReaders();
                _ = mlx.mlx_synchronize(self.s);
                dropUnion(self);
                publishBorrowable(self);
            }
        }

        /// Tears down all aliased slabs and tail lease references before `core.arenaRelease()` unmaps the arena on unload.
        /// Leaves torn-down layers with dropped slabs and `borrowed = true`; use `unaliasToOwnedPools()` for live unaliasing.
        pub fn releaseAliasedLayers(self: *Engine) void {
            core.arenaReturnLease() catch {};
            self.drainPendingReaders();
            _ = mlx.mlx_synchronize(self.s);
            for (self.layers, 0..) |*layer, li| {
                if (!layer.aliased) continue;
                self.prefetchWait(@intCast(li));
                if (layer.grouped) |gl| _ = dropPool(self, layer, gl);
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
    };
}
