//! Prefetch orchestration, visit-schedule control, ranked speculative prefetch dispatch,
//! host router-bias evaluation, and SSD read-rate probing for `expert_stream.Engine`.
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only lower `expert_stream/`
//! leaves (`cache`, `metrics`, `slabs`, `prefetch`) and shared low-level modules (`mlx`,
//! `log`, `expert_quant`, `prefetch_plan`). Never imports `expert_stream.zig`,
//! runtime/server callers, or architecture modules.
const std = @import("std");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const quant = @import("../expert_store.zig");
const prefetch_plan = @import("../prefetch_plan.zig");
const expert_bias_math = @import("../expert_bias/math.zig");
const cache_mod = @import("cache.zig");
const metrics = @import("metrics.zig");
const slabs_mod = @import("slabs.zig");
const prefetch_mod = @import("prefetch.zig");

const PrefetchCredit = prefetch_plan.PrefetchCredit;
const GroupCache = cache_mod.GroupCache;
const CacheSnapshot = cache_mod.CacheSnapshot;
const Clock = metrics.Clock;
const LayerStats = metrics.LayerStats;
const GroupedLayer = slabs_mod.GroupedLayer;
const Prefetcher = prefetch_mod.Prefetcher;
const ProbeReading = prefetch_mod.ProbeReading;
const PickScore = prefetch_mod.PickScore;
const rankPicksBiased = prefetch_mod.rankPicksBiased;
const VisitSchedule = prefetch_mod.VisitSchedule;
const VisitSpecCache = prefetch_mod.VisitSpecCache;
const probe_widths = prefetch_mod.probe_widths;
const probe_ns = prefetch_mod.probe_ns;

/// Host bias source for `initPrefetchBiases`.
pub const BiasSource = union(enum) {
    skip,
    tensor: mlx.mlx_array,
    zeros: usize,
};

/// Evaluates per-layer router bias tensors into contiguous host `[]f32` slices in `out`,
/// skipping already-populated entries and zero-filling `.zeros` entries.
pub fn initPrefetchBiases(
    gpa: std.mem.Allocator,
    s: mlx.mlx_stream,
    sources: []const BiasSource,
    out: []?[]f32,
) !void {
    return initPrefetchBiasesWithAnchors(gpa, s, sources, out, null);
}

/// Evaluates per-layer router bias tensors into host `[]f32` slices in `out` and, when `out_b0` is
/// provided, computes each layer's robust `q05` anchor `b0 = expert_bias.math.biasAnchorQ05(...)` once.
pub fn initPrefetchBiasesWithAnchors(
    gpa: std.mem.Allocator,
    s: mlx.mlx_stream,
    sources: []const BiasSource,
    out: []?[]f32,
    out_b0: ?[]f32,
) !void {
    std.debug.assert(sources.len == out.len);
    if (out_b0) |b0s| std.debug.assert(b0s.len == out.len);
    const layer_ids = try gpa.alloc(usize, sources.len);
    defer gpa.free(layer_ids);
    const bfs = try gpa.alloc(mlx.mlx_array, sources.len);
    defer gpa.free(bfs);
    var count: usize = 0;
    defer for (bfs[0..count]) |a| {
        _ = mlx.mlx_array_free(a);
    };

    for (sources, 0..) |src, l| {
        if (out[l] != null) continue;
        switch (src) {
            .skip => {
                if (out_b0) |b0s| b0s[l] = 0.0;
            },
            .zeros => |n| {
                const z = try gpa.alloc(f32, n);
                @memset(z, 0);
                out[l] = z;
                if (out_b0) |b0s| b0s[l] = 0.0;
            },
            .tensor => |arr| {
                var casted = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(casted);
                try mlx.check(mlx.mlx_astype(&casted, arr, .float32, s));
                var contig = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(contig);
                try mlx.check(mlx.mlx_contiguous(&contig, casted, false, s));
                bfs[count] = contig;
                layer_ids[count] = l;
                count += 1;
            },
        }
    }
    if (count == 0) return;
    const vec = mlx.mlx_vector_array_new_data(bfs.ptr, count);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    var scratch_stack: [1024]f32 = undefined;
    for (layer_ids[0..count], bfs[0..count]) |l, bf| {
        const raw = try mlx.hostResult(f32, bf, null);
        const duped = try gpa.dupe(f32, raw);
        out[l] = duped;
        if (out_b0) |b0s| {
            const scratch = if (duped.len <= scratch_stack.len)
                scratch_stack[0..duped.len]
            else
                try gpa.alloc(f32, duped.len);
            defer if (duped.len > scratch_stack.len) gpa.free(scratch);
            b0s[l] = expert_bias_math.biasAnchorQ05(duped, scratch);
        }
    }
}

/// Frees all host router-bias slices allocated by `initPrefetchBiases`.
pub fn freePrefetchBiases(gpa: std.mem.Allocator, biases: []?[]f32) void {
    for (biases) |*slot| {
        if (slot.*) |b| gpa.free(b);
        slot.* = null;
    }
}

/// Logs the standard startup banner once `startPrefetchWithProbe` and model bias init succeed.
pub fn logPrefetchOn(tag: []const u8, pct: u8, auto: bool, probe: ProbeReading, lead_rows: ?u8) void {
    const mode: []const u8 = if (auto) "auto " else "";
    if (lead_rows) |lead| {
        log.info("{s} expert prefetch on: {s}{d}% of {d:.1} GB/s (probe k2/k4/k8 {d:.1}/{d:.1}/{d:.1} GB/s, lead={d})\n", .{
            tag,
            mode,
            pct,
            probe.max_bps / 1e9,
            probe.bps[0] / 1e9,
            probe.bps[1] / 1e9,
            probe.bps[2] / 1e9,
            lead,
        });
    } else {
        log.info("{s} expert prefetch on: {s}{d}% of {d:.1} GB/s (probe k2/k4/k8 {d:.1}/{d:.1}/{d:.1} GB/s)\n", .{
            tag,
            mode,
            pct,
            probe.max_bps / 1e9,
            probe.bps[0] / 1e9,
            probe.bps[1] / 1e9,
            probe.bps[2] / 1e9,
        });
    }
}

pub fn PrefetchCtlFor(comptime Engine: type) type {
    return struct {
        fn snapshotCache(self: *Engine, cache: *const GroupCache) !CacheSnapshot {
            _ = @atomicRmw(u64, &self.cache_snapshots, .Add, 1, .monotonic);
            return CacheSnapshot.take(self.allocator, cache);
        }

        /// Starts the prefetch thread, reading within `credit`; a no-op where one runs already.
        pub fn startPrefetch(self: *Engine, credit: PrefetchCredit) !void {
            if (self.prefetcher != null) return;
            const serving = (self.io_pool orelse return error.MissingFillPool).opts;
            const host: Prefetcher.Host = .{
                .allocator = self.allocator,
                .store = &self.store,
                .fds = self.fds,
                .layers = self.layers,
                .drop = self.geometry.drop,
                .cache_snapshots = &self.cache_snapshots,
            };
            self.prefetcher = try Prefetcher.create(host, serving, credit, smallestExpertBytes(self));
            self.pfq_last_total = 0;
            self.pfq_last_nowork = 0;
            self.pfq_last_fast = 0;
            self.pfq_last_inflight = 0;
            self.pfq_last_queued = 0;
        }

        /// Probes SSD read rate and starts the expert prefetcher at `pct`% of measured bandwidth for
        /// predictions `lead_rows` layers ahead. Returns the probe reading when started, or `null` when
        /// disabled, resident, targetless (when `check_targets_zero`), or when probe/start fails (logged).
        pub fn startPrefetchWithProbe(
            self: *Engine,
            tag: []const u8,
            pct: u8,
            auto: bool,
            lead_rows: u8,
            check_targets_zero: bool,
        ) ?ProbeReading {
            if (pct == 0) {
                log.info("{s} expert prefetch off (--ssd-prefetch 0)\n", .{tag});
                return null;
            }
            if (self.plan.resident) {
                log.info("{s} expert prefetch off (every routed expert is resident)\n", .{tag});
                return null;
            }
            const targets = prefetchTargets(self, lead_rows);
            if (check_targets_zero and targets == 0) {
                log.info("{s} expert prefetch off (no rate-grouped streamed layers)\n", .{tag});
                return null;
            }
            const probe = probeReadRate(self) catch |e| {
                log.warn("{s} expert prefetch off: the read-rate probe failed ({s})\n", .{ tag, @errorName(e) });
                return null;
            };
            if (probe.max_bps <= 0) {
                log.warn("{s} expert prefetch off: the read-rate probe read nothing\n", .{tag});
                return null;
            }
            const credit = if (auto)
                PrefetchCredit.initAuto(pct, probe.max_bps, targets)
            else
                PrefetchCredit.init(pct, probe.max_bps, targets);
            startPrefetch(self, credit) catch |e| {
                log.warn("{s} expert prefetch off: {s}\n", .{ tag, @errorName(e) });
                return null;
            };
            return probe;
        }

        /// Active visit-to-physical-layer schedule (`visit_layers == null` maps 1:1 to `0..layers.len - 1`).
        pub fn visitSchedule(self: *const Engine) VisitSchedule {
            return .{ .layer_count = self.layers.len, .visit_layers = self.visit_layers };
        }

        /// Number of logical visits in one forward (`layers.len` when no visit schedule is set).
        pub fn visitCount(self: *const Engine) usize {
            return visitSchedule(self).visitCount();
        }

        /// Physical layer executed at logical `visit` (`visit` itself when no visit schedule is set).
        pub fn visitLayer(self: *const Engine, visit: usize) ?u16 {
            return visitSchedule(self).visitLayer(visit);
        }

        /// Installs or clears an optional visit-to-physical-layer schedule. Quiesces in-flight prefetch jobs first
        /// and allocates per-visit speculative pick storage only when `visit_layers != null`.
        pub fn setVisitSchedule(self: *Engine, visit_layers: ?[]const u16) !void {
            if (self.async_task != null) return error.AsyncLoadActive;
            prefetchQuiesce(self);
            if (visit_layers) |vl| {
                if (vl.len > std.math.maxInt(u16) + 1) return error.InvalidVisitSchedule;
                for (vl) |layer_idx| if (layer_idx >= self.layers.len) return error.InvalidVisitSchedule;
                const duped = try self.allocator.dupe(u16, vl);
                errdefer self.allocator.free(duped);
                const cache = try VisitSpecCache.init(self.allocator, vl.len);
                if (self.visit_layers) |old| self.allocator.free(old);
                self.visit_spec.deinit(self.allocator);
                self.visit_layers = duped;
                self.visit_spec = cache;
                return;
            }
            if (self.visit_layers) |old| self.allocator.free(old);
            self.visit_layers = null;
            self.visit_spec.deinit(self.allocator);
        }

        fn cachedBiasAnchor(self: *Engine, layer_index: usize, bias: []const f32) f32 {
            if (bias.len == 0) return 0.0;
            const key_ptr = @intFromPtr(bias.ptr);
            if (layer_index < self.prefetch_b0_ptrs.len and self.prefetch_b0_ptrs[layer_index] == key_ptr) {
                return self.prefetch_b0_vals[layer_index];
            }
            var scratch_stack: [1024]f32 = undefined;
            const scratch = if (bias.len <= scratch_stack.len)
                scratch_stack[0..bias.len]
            else
                self.allocator.alloc(f32, bias.len) catch return 0.0;
            defer if (bias.len > scratch_stack.len) self.allocator.free(scratch);
            const b0 = expert_bias_math.biasAnchorQ05(bias, scratch);
            if (layer_index < self.layers.len) {
                if (self.prefetch_b0_ptrs.len != self.layers.len) {
                    const ptrs = self.allocator.alloc(usize, self.layers.len) catch return b0;
                    const vals = self.allocator.alloc(f32, self.layers.len) catch {
                        self.allocator.free(ptrs);
                        return b0;
                    };
                    @memset(ptrs, 0);
                    @memset(vals, 0.0);
                    if (self.prefetch_b0_ptrs.len != 0) self.allocator.free(self.prefetch_b0_ptrs);
                    if (self.prefetch_b0_vals.len != 0) self.allocator.free(self.prefetch_b0_vals);
                    self.prefetch_b0_ptrs = ptrs;
                    self.prefetch_b0_vals = vals;
                }
                self.prefetch_b0_ptrs[layer_index] = key_ptr;
                self.prefetch_b0_vals[layer_index] = b0;
            }
            return b0;
        }

        /// Ranks speculative router predictions `pred_logits` on the host using `mode` + `bias` + optional
        /// unified `expert_bias` (`cached_map`, `delta`, `b0`) and submits the resulting prefetch job for
        /// `pred_layer`. Best-effort: drops any newly latched MLX error on host readback.
        pub fn issueRankedPrefetch(
            self: *Engine,
            comptime mode: PickScore,
            s: mlx.mlx_stream,
            pred_layer: usize,
            pred_logits: mlx.mlx_array,
            bias: []const f32,
            top_k: usize,
            prefetch_n: u8,
            prefetch_m: u8,
        ) void {
            if (mlx.engine.dryOn()) return;
            const had_error = mlx.errorPending();
            defer mlx.dropLatchedErrorUnless(had_error);
            if (!mlx.engine.isStream(s)) mlx.check(mlx.mlx_array_eval(pred_logits)) catch return;
            const logits = mlx.hostResult(f32, pred_logits, null) catch return;
            const rows: usize = @intCast(mlx.getShape(pred_logits)[0]);
            const e_num = bias.len;
            const max_rows: usize = Prefetcher.rows_max;
            if (rows == 0 or rows > max_rows or logits.len != rows * e_num) return;
            var delta: f32 = 0.0;
            const cached_map: ?[]const i32 = blk: {
                const m = prefetchCacheMap(self, @intCast(pred_layer), &delta) orelse break :blk null;
                break :blk if (m.len == e_num and delta > 0.0) m else null;
            };
            const b0: f32 = if (cached_map != null) cachedBiasAnchor(self, pred_layer, bias) else 0.0;
            const cand_max: usize = Prefetcher.cand_max;
            const n: usize = @min(if (cached_map != null) @min(@as(usize, prefetch_n), top_k) else @as(usize, prefetch_n), cand_max, e_num);
            if (n == 0) return;
            var deltas: [max_rows]f32 = undefined;
            self.bias_ctrl.rowDeltas(delta, deltas[0..rows]);
            var cand: [max_rows * cand_max]u16 = undefined;
            var score: [max_rows * cand_max]f32 = undefined;
            for (deltas[0..rows], 0..) |d, r| rankPicksBiased(mode, logits[r * e_num ..][0..e_num], bias, cached_map, d, b0, cand[r * n ..][0..n], score[r * n ..][0..n]);
            prefetch(self, @intCast(pred_layer), cand[0 .. rows * n], score[0 .. rows * n], rows, n, prefetch_m);
        }

        pub fn stopPrefetch(self: *Engine) void {
            const pf = self.prefetcher orelse return;
            pf.stop();
            self.prefetcher = null;
        }

        /// Whether `layer` can be prefetched: a rate-grouped pool that is neither released nor resident.
        /// Not while the credit and the next job's slice cannot cover one whole expert; when credit covers one whole
        /// expert but this layer's slice plus its share falls short, its unspent share carries into `slice`. Takes the
        /// prefetch mutex, so a caller holding it must not call this.
        pub fn canPrefetch(self: *const Engine, layer: u16) bool {
            const pf = self.prefetcher orelse return false;
            if (!prefetchable(self, layer)) return false;
            return pf.nextAffords();
        }

        fn smallestExpertBytes(self: *const Engine) u64 {
            var least: u64 = std.math.maxInt(u64);
            for (self.layers, 0..) |*layer, li| {
                const gl = layer.grouped orelse continue;
                if (!layer.active) continue;
                for (0..gl.expertCount()) |e| {
                    if (self.isDropped(@intCast(li), @intCast(e))) continue;
                    least = @min(least, expertReadBytes(self, @intCast(li), @intCast(e)));
                }
            }
            return if (least == std.math.maxInt(u64)) 0 else least;
        }

        pub fn prefetchable(self: *const Engine, layer: u16) bool {
            if (layer >= self.layers.len) return false;
            const state = &self.layers[layer];
            return state.grouped != null and state.active and !state.borrowed and state.resident_map.ctx == null and state.slabs.len == quant.component_count;
        }

        /// The visits/layers a prediction made `lead` steps ahead can fill. Identical to `lead..layers.len` when
        /// `visit_layers == null`.
        pub fn prefetchTargets(self: *const Engine, lead: usize) usize {
            const sched = visitSchedule(self);
            if (sched.visit_layers == null) {
                if (lead >= self.layers.len) return 0;
                var count: usize = 0;
                for (lead..self.layers.len) |layer| count += @intFromBool(prefetchable(self, @intCast(layer)));
                return count;
            }
            var count: usize = 0;
            const n_visits = sched.visitCount();
            for (0..n_visits) |v| {
                const target = sched.lookaheadTarget(v, lead) orelse continue;
                count += @intFromBool(prefetchable(self, target.layer));
            }
            return count;
        }

        /// Enables or disables host-side cached-only warm clamping. Turning it on quiesces any in-flight background
        /// prefetch so no speculative SSD fill races with clamped warm forwards.
        pub fn setWarmCacheOnly(self: *Engine, on: bool) void {
            if (on and !self.warm_cache_only) prefetchQuiesce(self);
            self.warm_cache_only = on;
        }

        /// Queues the experts `layer` is expected to pick: for each of `rows` rows, the first `m` of its `n` ranked candidates
        /// (`cand`, `n` per row, with the predicted pick `score` of each) that the pool does not hold. Best effort and never
        /// blocking; a full queue drops the job.
        pub fn prefetch(self: *Engine, layer: u16, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
            if (self.warm_cache_only) return;
            const pf = self.prefetcher orelse return;
            if (!prefetchable(self, layer) or rows == 0 or rows > Prefetcher.rows_max or n == 0 or n > Prefetcher.cand_max or cand.len != rows * n or score.len != cand.len) return;
            pf.tryEnqueue(layer, cand, score, rows, n, m);
        }

        /// Records speculative picks under logical `visit` (when a visit schedule is active) and queues a prefetch job
        /// for `visitLayer(visit)`.
        pub fn prefetchVisit(self: *Engine, visit: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
            const layer = visitLayer(self, visit) orelse return;
            if (rows == 0 or rows > Prefetcher.rows_max or n == 0 or n > Prefetcher.cand_max or cand.len != rows * n or score.len != cand.len) return;
            self.visit_spec.record(visit, layer, cand, score, rows, n);
            if (self.warm_cache_only) return;
            const pf = self.prefetcher orelse return;
            if (!prefetchable(self, layer)) return;
            pf.tryEnqueueForVisit(@intCast(visit), layer, cand, score, rows, n, m);
        }

        /// Blocks until no prefetch job reads or writes `layer`'s cache.
        pub fn prefetchPending(self: *const Engine, layer: u16) bool {
            const pf = self.prefetcher orelse return false;
            return pf.pending(layer);
        }

        pub fn prefetchWait(self: *Engine, layer: u16) void {
            const pf = self.prefetcher orelse return;
            pf.waitLayer(layer);
        }

        pub fn prefetchDetachForEncode(self: *Engine, layer: u16) void {
            const pf = self.prefetcher orelse return;
            pf.detachForEncode(layer);
        }

        pub fn prefetchClaimSpec(self: *Engine, layer: u16, occurrences: []const u16, map: []const i32) void {
            const pf = self.prefetcher orelse return;
            pf.claimForSpec(layer, occurrences, map);
        }

        pub fn prefetchClaimRoute(self: *Engine, layer: u16, occurrences: []const u16) void {
            const pf = self.prefetcher orelse return;
            pf.claimForRoute(layer, occurrences);
        }

        /// Blocks until every prefetch job is done.
        pub fn prefetchQuiesce(self: *Engine) void {
            const pf = self.prefetcher orelse return;
            pf.quiesce();
        }

        /// Non-blocking cache-map + unified delta snapshot for speculative prefetch ranking: falls back to
        /// the last committed `spec_host` snapshot while a prefetch job owns `layer_index`, preserving exact
        /// `spec.zig` `biasedLayer` eligibility checks without stalling the prefetcher.
        pub fn prefetchCacheMap(self: *Engine, layer_index: u16, delta_out: *f32) ?[]const i32 {
            delta_out.* = 0.0;
            const delta = self.layerDelta(layer_index);
            if (!(delta > 0.0) or self.plan.resident or layer_index >= self.layers.len) return null;
            const plan_mod = @import("../expert_plan.zig");
            if (plan_mod.shared().pick_tolerance > 0) return null;
            if (self.prefetcher) |pf| {
                if (pf.isLayerBusy(layer_index)) {
                    const layer = &self.layers[layer_index];
                    if (!layer.active or layer.borrowed or layer.resident_map.ctx != null) return null;
                    if (layer.grouped != null) {
                        if (layer.slabs.len != quant.component_count) return null;
                    } else {
                        if (layer.slabs.len != self.store.componentCount()) return null;
                    }
                    if (layer.spec_host.len > 0) {
                        delta_out.* = delta;
                        return layer.spec_host;
                    }
                    return null;
                }
            }
            const map = (self.cacheMapHost(layer_index) catch return null) orelse return null;
            delta_out.* = self.layerDelta(layer_index);
            return if (delta_out.* > 0.0) map else null;
        }

        /// Pick-score penalty (`--expert-cache-bias`) for prefetch ranking; falls back to the last committed
        /// `spec_host` snapshot while a prefetch job owns the layer so speculative ranking stays bias-consistent
        /// (matching `spec.zig`'s `biasedLayer` eligibility checks).
        pub fn prefetchPenalty(self: *Engine, layer_index: u16, out: []f32) bool {
            var delta: f32 = 0.0;
            const map = prefetchCacheMap(self, layer_index, &delta) orelse return false;
            if (map.len != out.len) return false;
            @import("../expert_plan.zig").biasPenalty(map, delta, out);
            return true;
        }

        pub fn expertReadBytes(self: *const Engine, layer: u16, expert: u16) u64 {
            var bytes: u64 = 0;
            for (0..quant.component_count) |ci| bytes += self.store.spanAt(layer, expert, ci).len;
            return bytes;
        }

        pub fn cancelFills(self: *Engine) void {
            if (self.io_pool) |pool| pool.requestCancel();
        }

        /// The read rate the serving pool reaches on this machine: random uncached experts read a layer after another, `k`
        /// to a layer at each of `probe_widths`, for `probe_ns` each. The caches and counters are put back as they were.
        pub fn probeReadRate(self: *Engine) !ProbeReading {
            try self.awaitAsyncWarmCache();
            prefetchQuiesce(self);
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
                if (!layer.active or layer.borrowed or layer.resident_map.ctx != null) continue;
                var entry: Held = .{ .layer = @intCast(li), .caches = undefined, .count = 0, .stats = layer.stats };
                errdefer for (entry.caches[0..entry.count]) |*snapshot| snapshot.deinit(self.allocator);
                while (entry.count < gl.groups.count) : (entry.count += 1) entry.caches[entry.count] = try snapshotCache(self, &gl.caches[entry.count]);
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
            const totals = .{ self.fill_experts_total, self.fill_bytes_total, self.fill_ns_total, @atomicLoad(u64, &self.cache_snapshots, .monotonic), self.copy_ns_total, self.copy_bytes_total };
            defer {
                self.fill_experts_total = totals[0];
                self.fill_bytes_total = totals[1];
                self.fill_ns_total = totals[2];
                @atomicStore(u64, &self.cache_snapshots, totals[3], .monotonic);
                self.copy_ns_total = totals[4];
                self.copy_bytes_total = totals[5];
            }
            // The probe's own prepareHost claims are measurement, not serving traffic: they must not
            // reach the adaptive credit's claim/coverage accounting or shadow a real claim through
            // the per-layer dedup bit and on-time landing count.
            const claims_snap = if (self.prefetcher) |pf| try pf.snapshotClaims(self.allocator) else null;
            defer if (self.prefetcher) |pf| {
                if (claims_snap) |snap| pf.restoreClaims(self.allocator, snap);
            };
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
            defer self.drainPendingReaders();
            if (held.items.len != 0) {
                const h0 = held.items[0];
                const gl0 = self.layers[h0.layer].grouped.?;
                const wgot = pickUncached(self, h0.layer, gl0, rnd, &picks);
                if (wgot != 0) {
                    var prepared = try self.prepareHost(h0.layer, picks[0..wgot]);
                    prepared.deinitImmediate();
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
                        prepared.deinitImmediate();
                        if (h0_empty) for (h.caches[0..h.count], gl.caches[0..h.count]) |*snapshot, *cache| snapshot.restore(cache);
                    }
                    elapsed += clock.lap();
                }
                bps.* = prefetch_plan.readRate(self.fill_bytes_total - bytes0, self.fill_ns_total - ns0);
            }
            out.max_bps = prefetch_plan.probeMax(&out.bps);
            return out;
        }
    };
}
