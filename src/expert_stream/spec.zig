//! Speculative routing, cache-bias penalties, lossy grouped-miss swapping, layer pool
//! queries, resident-route lookups, and drop masks for `expert_stream.Engine`.
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only lower `expert_stream/`
//! leaves (`cache`, `slabs`) and shared low-level modules (`mlx`, `fill_marks`, `log`,
//! `expert_quant`, `expert_plan`, `expert_usage`, `sushi_trellis`). Never imports
//! `expert_stream.zig`, runtime/server callers, or architecture modules.
const std = @import("std");
const fill_marks = @import("../fill_marks.zig");
const timeline = @import("../timeline_trace.zig");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const quant = @import("../expert_store.zig");
const plan_mod = @import("../expert_plan.zig");
const sushi_trellis = @import("sushi_trellis");
const expert_usage = @import("../expert_usage.zig");
const expert_bias_math = @import("../expert_bias/math.zig");
const expert_bias_ctrl = @import("../expert_bias/controller.zig");
const cache_mod = @import("cache.zig");
const slabs_mod = @import("slabs.zig");

const GroupCache = cache_mod.GroupCache;
const LayerState = slabs_mod.LayerState;
const Ragged = sushi_trellis.Ragged;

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

pub const GroupedSpec = struct {
    /// int32 [experts]: the global slot per expert, 0 where the host map says -1.
    slots: mlx.mlx_array,
    /// The host map the check reads: -1 where an expert is not a ready hit of its pool.
    host: []const i32,
    bank: *const Ragged,
};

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

pub const ResidentRoute = struct { map: mlx.mlx_array, bank: *const Ragged };

fn touchCacheSlot(cache: *GroupCache, slot: u16) void {
    cache.touchHit(slot);
}

pub fn SpecFor(comptime Engine: type) type {
    return struct {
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

        /// The layer's cache map and slab operands, so a decode forward can queue
        /// the expert compute before the host reads the router ids. Null when the
        /// store is not quantized.
        pub fn specRoute(self: *Engine, layer_index: u16) !?SpecRoute {
            const layer = routeLayer(self, layer_index) orelse return null;
            try layer.refreshSpec(self.allocator, self.s, self.layerBias(layer_index));
            var operands: [quant.component_count]mlx.mlx_array = @splat(.{ .ctx = null });
            for (layer.slabs, 0..) |operand, ci| operands[ci] = operand.array;
            return .{ .slots = layer.spec_slots, .raw = layer.spec_raw, .starved = layer.cache.swap_starved, .host = layer.spec_host, .operands = operands };
        }

        /// A rate-grouped layer's cache map on the GPU and the bank it indexes, so a decode forward can queue the routed
        /// chain before the host reads the router ids (`specMatches` checks it). Null for a layer that is released,
        /// resident (its own GPU map) or not rate-grouped.
        pub fn specGrouped(self: *Engine, layer_index: u16) !?GroupedSpec {
            const layer = groupedLayer(self, layer_index) orelse return null;
            try layer.refreshSpec(self.allocator, self.s, self.layerBias(layer_index));
            return .{ .slots = layer.spec_slots, .host = layer.spec_host, .bank = &layer.grouped.?.cache_ragged };
        }

        /// Zero-lock, zero-`fill_marks`, zero-allocation fast path confirming a speculative route hit on a rate-grouped
        /// layer. Waits only for any active prefetch on `layer_index`, verifies every pick in `occurrences` sits ready
        /// in its rate-group cache at the exact flat slot recorded in `map` (`specPickHeld`), updates LRU ages and
        /// layer hit/group stats identically to `prepareGrouped`, and returns `true`. Returns `false` (leaving caches
        /// and stats completely untouched) on any miss, stale map entry, borrowed/inactive/non-grouped layer, or
        /// dropped/out-of-range pick so the caller falls back to `prepareHost`.
        pub fn tryConfirmSpecHit(self: *Engine, layer_index: u16, occurrences: []const u16, map: []const i32) bool {
            const tl_on = timeline.enabled();
            const tl_t0 = if (tl_on) timeline.nowNs() else 0;
            if (layer_index >= self.layers.len) return false;
            const layer = &self.layers[layer_index];
            if (!layer.active) return false;
            self.prefetchClaimSpec(layer_index, occurrences, map);
            if (fill_marks.liveCount() != 0) return false;
            if (layer.borrowed or (self.warm_cache_only and !self.plan.resident)) return false;
            const gl = layer.grouped orelse return false;
            if (layer.slabs.len != quant.component_count) return false;

            for (occurrences) |expert| {
                if (expert >= self.geometry.experts or self.isDropped(layer_index, expert)) return false;
                const g = gl.groups.groupOf(expert);
                const local = expert - gl.groups.base[g];
                const cache = &gl.caches[g];
                if (local >= cache.expert_to_slot.len) return false;
                const raw = cache.expert_to_slot[local];
                if (raw < 0 or !cache.ready[@intCast(raw)]) return false;
                const global_slot: u16 = @intCast(gl.slot_base[g] + @as(u32, @intCast(raw)));
                if (!cache_mod.specPickHeld(map, expert, global_slot)) return false;
            }

            // Touch each distinct expert's slot once in last-occurrence order (exact equivalence to `GroupCache.resolveInto`).
            var distinct: u64 = 0;
            if (self.geometry.experts <= 2048 and occurrences.len <= 256) {
                var seen: [32]u64 = @splat(0);
                var is_last: [256]bool = undefined;
                var i: usize = occurrences.len;
                while (i > 0) {
                    i -= 1;
                    const e = occurrences[i];
                    const bit = @as(u64, 1) << @intCast(e & 63);
                    if ((seen[e >> 6] & bit) == 0) {
                        seen[e >> 6] |= bit;
                        is_last[i] = true;
                    } else {
                        is_last[i] = false;
                    }
                }
                for (occurrences, is_last[0..occurrences.len]) |expert, last| {
                    if (!last) continue;
                    const g = gl.groups.groupOf(expert);
                    const slot: u16 = @intCast(gl.caches[g].expert_to_slot[expert - gl.groups.base[g]]);
                    touchCacheSlot(&gl.caches[g], slot);
                    distinct += 1;
                }
            } else {
                for (occurrences, 0..) |expert, i| {
                    if (std.mem.indexOfScalar(u16, occurrences[i + 1 ..], expert) != null) continue;
                    const g = gl.groups.groupOf(expert);
                    const slot: u16 = @intCast(gl.caches[g].expert_to_slot[expert - gl.groups.base[g]]);
                    touchCacheSlot(&gl.caches[g], slot);
                    distinct += 1;
                }
            }
            layer.stats.union_members += distinct;
            layer.stats.hits += distinct;
            layer.stats.groups += 1;
            // Mirror `prepareHost`'s pending-reader drain: callers only confirm a spec hit after waiting on
            // this layer's router ids, so any deferred reader leases from an earlier missed layer are retired
            // instead of lingering in `.leased` across a streak of hits and blocking `Prefetcher.fillJob`.
            self.drainPendingReaders();
            const tr = layer.route_trace.take();
            layer.stats.pf_hit += tr.pf_hit;
            layer.stats.pf_wasted += tr.pf_wasted;
            layer.stats.pf_late += tr.pf_late;
            if (tl_on) {
                const tl_end = timeline.nowNs();
                const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
                const mean_dlogit: f64 = if (tr.flips > 0) tr.dlogit_sum / @as(f64, @floatFromInt(tr.flips)) else 0.0;
                timeline.recordExpertRoute(@intCast(layer_index), dur, distinct, 0, tr.flips, mean_dlogit, tr.starved, 0, tr.pf_hit, tr.pf_wasted, tr.pf_late, "spec_hit");
            }
            return true;
        }

        /// Pre-allocates and fixes every active layer's GPU cache map at load so planned decode executions overwrite it in
        /// place (`hostWritable`) without touching the arena or pool.
        pub fn fixSpecMaps(self: *Engine) !void {
            if (!mlx.engine.isStream(self.s)) return;
            const owned = mlx.engine.widePhase();
            defer owned.end();
            for (self.layers, 0..) |*layer, li| {
                const layer_delta = self.layerDelta(li);
                const layer_biased = layer_delta > 0;
                const target = groupedLayer(self, @intCast(li)) orelse routeLayer(self, @intCast(li)) orelse (if (layer_biased and !self.plan.resident) uniformLayer(self, @intCast(li)) else null) orelse continue;
                target.spec_fixed = true;
                const missing_idle = target.spec_slots_idle.ctx == null or target.spec_raw_idle.ctx == null;
                const missing_pen = layer_biased and (target.spec_pen.ctx == null or target.spec_pen_idle.ctx == null);
                if (target.spec_slots.ctx != null and (missing_idle or missing_pen)) {
                    target.freeSpecMaps();
                } else if (target.spec_slots.ctx != null) {
                    target.spec_dirty = true;
                }
                try target.refreshSpec(self.allocator, self.s, layer_delta);
                _ = layer;
            }
            if (self.geometry.drop) |d| if (self.geometry.experts > 0) {
                for (0..d.rows.len) |r| {
                    const li: u16 = d.first_layer + @as(u16, @intCast(r));
                    for ([_]mlx.mlx_dtype{ .float32, .bfloat16, .float16 }) |dt| {
                        _ = try dropMask(self, li, dt);
                    }
                }
            };
        }

        /// The layer `specRoute` maps: an active layer of a quantized store, not rate-grouped, its slabs all there.
        fn routeLayer(self: *Engine, layer_index: u16) ?*LayerState {
            if (self.store.quantized == null or self.store.layout() == .bf16_individual) return null;
            return uniformLayer(self, layer_index);
        }

        /// An active uniform (non-rate-grouped) layer whose cache map is live, regardless of expert storage layout
        /// (including `bf16_fused` and `bf16_individual`).
        fn uniformLayer(self: *Engine, layer_index: u16) ?*LayerState {
            if (layer_index >= self.layers.len) return null;
            const layer = &self.layers[layer_index];
            if (!layer.active or layer.grouped != null or layer.slabs.len != self.store.componentCount()) return null;
            return layer;
        }

        /// The layer `specGrouped` maps, once the prefetch that touches it is done: an active rate-grouped layer, neither
        /// lent nor resident, its slabs all there.
        fn groupedLayer(self: *Engine, layer_index: u16) ?*LayerState {
            if (layer_index >= self.layers.len) return null;
            self.prefetchDetachForEncode(layer_index);
            const layer = &self.layers[layer_index];
            if (layer.grouped == null) return null;
            if (!layer.active or layer.borrowed or layer.resident_map.ctx != null or layer.slabs.len != quant.component_count) return null;
            return layer;
        }

        /// The layer whose cache map `--expert-cache-bias` scores; null where the bias is off, the engine is resident,
        /// `--expert-pick-tolerance` is set (it swaps on the host and keeps nothing queued), or the layer has no live
        /// cache map (`groupedLayer` for rate-grouped layers, `uniformLayer` for uniform layers of any layout).
        fn biasedLayer(self: *Engine, layer_index: u16) ?*LayerState {
            if (!(self.layerDelta(layer_index) > 0) or self.plan.resident) return null;
            if (plan_mod.shared().pick_tolerance > 0) {
                if (!self.bias_logged) log.warn("[expert-bias] --expert-cache-bias is ignored: --expert-pick-tolerance is set\n", .{});
                self.bias_logged = true;
                self.bias_ctrl.engaged_logged = true;
                return null;
            }
            const grouped = layer_index < self.layers.len and self.layers[layer_index].grouped != null;
            return if (grouped) groupedLayer(self, layer_index) else uniformLayer(self, layer_index);
        }

        fn biasEngaged(self: *Engine, delta: f32) void {
            if (!self.bias_logged) {
                const shown = if (self.cache_bias > 0) self.cache_bias else delta;
                if (self.cache_bias_label) |label| {
                    log.info("[expert-bias] engaged: {s} (delta={d:.2}, lossy: an expert the cache lacks is discounted at decode widths)\n", .{ label, shown });
                } else {
                    log.info("[expert-bias] engaged: delta={d:.2} (lossy: an expert the cache lacks is discounted at decode widths)\n", .{shown});
                }
            }
            self.bias_logged = true;
            self.bias_ctrl.engaged_logged = true;
        }

        /// Returns the host-resident cache-slot map (`>= 0` cached, `-1` uncached) for `layer_index` when
        /// `--expert-cache-bias` is active on it (`null` otherwise). Refreshes `layer.spec_host` in place
        /// without allocating any GPU array.
        pub fn cacheMapHost(self: *Engine, layer_index: u16) !?[]const i32 {
            self.applyBiasAuto();
            const layer = biasedLayer(self, layer_index) orelse return null;
            try layer.refreshSpecHost(self.allocator);
            biasEngaged(self, self.layerDelta(layer_index));
            return layer.spec_host;
        }

        /// Fills packed `[rows, 2 * E]` f32 router bias buffer (each row `[eff_bias[0..E], mult[0..E]]`) for
        /// `.positive_score_with_bias` routers using `layer.spec_host` and the rows' deltas (`BiasController.rowDeltas`).
        /// Returns `false` when cache bias is inactive on `layer_index`.
        pub fn fillPackedBiasHost(
            self: *Engine,
            layer_index: u16,
            base_bias: []const f32,
            b0: f32,
            out_packed: []f32,
        ) !bool {
            const map = try cacheMapHost(self, layer_index) orelse return false;
            var deltas: [expert_bias_ctrl.decode_max_rows]f32 = undefined;
            const rows = out_packed.len / (2 * map.len);
            if (map.len != base_bias.len or rows == 0 or rows > deltas.len) return error.ExpertPenaltyWidth;
            self.bias_ctrl.rowDeltas(self.layerDelta(layer_index), deltas[0..rows]);
            expert_bias_math.fillPackedRows(map, base_bias, b0, deltas[0..rows], out_packed);
            return true;
        }

        /// The pick-score penalty `--expert-cache-bias` gives a layer's decode-width router (f32 `[experts]`); null where
        /// `biasedLayer` is.
        pub fn cachePenalty(self: *Engine, layer_index: u16) !?mlx.mlx_array {
            self.applyBiasAuto();
            const layer = biasedLayer(self, layer_index) orelse return null;
            const delta = self.layerDelta(layer_index);
            try layer.refreshSpec(self.allocator, self.s, delta);
            if (layer.spec_pen.ctx == null) return null;
            biasEngaged(self, delta);
            return layer.spec_pen;
        }

        /// `cachePenalty`'s scores written into `out` (f32 `[experts]`) for a forward that makes its own array of them, a
        /// planned forward's host ask (D102); false where `biasedLayer` is null. No GPU map is made.
        pub fn cachePenaltyHost(self: *Engine, layer_index: u16, out: []f32) !bool {
            const map = try cacheMapHost(self, layer_index) orelse return false;
            if (out.len != map.len) return error.ExpertPenaltyWidth;
            plan_mod.biasPenalty(map, self.layerDelta(layer_index), out);
            return true;
        }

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
            const swapped = if (timeline.enabled()) blk: {
                const st = plan_mod.substituteMissesTracked(ids, scores, flags[0..experts], tolerance, k, flags[experts .. 2 * experts], flags[2 * experts ..], layer.starved);
                layer.route_trace.flips += st.swapped;
                layer.route_trace.dlogit_sum += st.dlogit_sum;
                layer.route_trace.starved += st.starved;
                break :blk st.swapped;
            } else plan_mod.substituteMisses(ids, scores, flags[0..experts], tolerance, k, flags[experts .. 2 * experts], flags[2 * experts ..], layer.starved);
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

        /// True when active rate-grouped layer `li` has cache pool slots for every kept (non-dropped) expert in every
        /// rate group, so once warmed no expert of `li` can ever be evicted.
        pub fn layerFitsAll(self: *const Engine, li: u16) bool {
            if (li >= self.layers.len) return false;
            const layer = &self.layers[li];
            if (!layer.active or layer.borrowed) return false;
            const gl = layer.grouped orelse return false;
            if (layer.slabs.len != quant.component_count) return false;
            for (0..gl.groups.count) |g| {
                if (gl.slots[g] < gl.groups.keptOf(g)) return false;
            }
            return true;
        }

        /// True when active rate-grouped layer `li` fits all kept experts AND every kept expert is loaded and marked ready
        /// in its pool cache, guaranteeing `buildResidentMap(li)` has exact verified slots for every non-dropped expert.
        pub fn layerAllKeptReady(self: *const Engine, li: u16) bool {
            if (!layerFitsAll(self, li)) return false;
            const gl = self.layers[li].grouped.?;
            for (0..self.geometry.experts) |e| {
                const eid: u16 = @intCast(e);
                if (isDropped(self, li, eid)) continue;
                const g = gl.groups.groupOf(eid);
                const local = gl.caches[g].expert_to_slot[eid - gl.groups.base[g]];
                if (local < 0 or !gl.caches[g].ready[@intCast(local)]) return false;
            }
            return true;
        }

        /// Whether active layer `li` routes through its GPU resident map (`residentRoute`), bypassing CPU `idswait` and
        /// host routing even when the engine as a whole is streamed (`!plan.resident`).
        pub fn layerResident(self: *const Engine, li: u16) bool {
            return li < self.layers.len and self.layers[li].active and residentRoute(self, li) != null;
        }

        /// Every active layer routes through its resident map (`residentRoute`): no route fills a slab from the SSD.
        pub fn allResident(self: *const Engine) bool {
            for (self.layers, 0..) |*layer, li| {
                if (layer.active and residentRoute(self, @intCast(li)) == null) return false;
            }
            return true;
        }

        /// A resident layer's route needs no host read: the GPU maps the router's ids through `map` into `bank`. Null for a
        /// streamed or released layer.
        pub fn residentRoute(self: *const Engine, li: u16) ?ResidentRoute {
            const layer = &self.layers[li];
            if (layer.borrowed or layer.resident_map.ctx == null) return null;
            return .{ .map = layer.resident_map, .bank = &layer.grouped.?.cache_ragged };
        }

        const drop_mask_slots: usize = 3;

        pub fn dropMaskSlot(dtype: mlx.mlx_dtype) ?usize {
            return switch (dtype) {
                .float32 => 0,
                .bfloat16 => 1,
                .float16 => 2,
                else => null,
            };
        }

        /// `0` for a kept expert and `-inf` for a dropped one, in the router logits' `dtype`, for a router that picks by
        /// softmax and renormalizes over its picks: added to the logits, the kept picks and their weights stay the
        /// unmasked ones. Caches one row per `(layer, dtype)` so wide prefill (`float32`) and decode (`bfloat16`/`float16`)
        /// never reallocate, sync-thrash, or escape a D97 arena. Null where layer `layer` drops nothing.
        pub fn dropMask(self: *Engine, layer: u16, dtype: mlx.mlx_dtype) !?mlx.mlx_array {
            const d = self.geometry.drop orelse return null;
            if (layer < d.first_layer or layer - d.first_layer >= d.rows.len) return null;
            const slot = dropMaskSlot(dtype) orelse return error.TensorDtype;
            const row = layer - d.first_layer;
            if (self.drop_masks.len == 0) {
                if (mlx.engine.planActive()) return error.PlanEscape;
                self.drop_masks = try self.allocator.alloc(mlx.mlx_array, d.rows.len * drop_mask_slots);
                @memset(self.drop_masks, .{ .ctx = null });
            }
            const base = row * drop_mask_slots;
            const idx = base + slot;
            if (self.drop_masks[idx].ctx == null) {
                if (mlx.engine.planActive()) {
                    for (self.drop_masks[base .. base + drop_mask_slots]) |alt| {
                        if (alt.ctx != null) return alt;
                    }
                    return error.PlanEscape;
                }
                const experts = self.geometry.experts;
                var mask: [expert_usage.max_experts]f32 = undefined;
                for (mask[0..experts], 0..) |*v, e| v.* = if (d.isDropped(layer, e)) -std.math.inf(f32) else 0;
                const f = try mlx.newData(&mask, &[_]c_int{@intCast(experts)}, .float32);
                defer _ = mlx.mlx_array_free(f);
                var typed = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(typed);
                try mlx.check(mlx.mlx_astype(&typed, f, dtype, self.s));
                try mlx.check(mlx.mlx_array_eval(typed));
                self.drop_masks[idx] = typed;
            }
            return self.drop_masks[idx];
        }

        /// Whether `--drop-expert` left this layer's expert unloaded: it has no slot and no bytes are ever read for it.
        pub fn isDropped(self: *const Engine, layer: u16, expert: u16) bool {
            const d = self.geometry.drop orelse return false;
            return d.isDropped(layer, expert);
        }
    };
}
