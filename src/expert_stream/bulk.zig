//! Cross-layer bulk resident & warm-cache loading, async background bulk tasks,
//! kept host-memory scale preloading, and GPU resident-map construction for
//! `expert_stream.Engine`.
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only lower `expert_stream/`
//! leaves (`cache`, `metrics`, `slabs`, `txn`, `prefetch`) and shared low-level modules
//! (`mlx`, `log`, `load_clock`, `expert_io`, `io_util`, `expert_quant`, `expert_plan`).
//! Never imports `expert_stream.zig`, runtime/server callers, or architecture modules.
const std = @import("std");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const load_clock = @import("../load_clock.zig");
const io_mod = @import("../expert_io.zig");
const io_util = @import("../io_util.zig");
const expert_stats = @import("../expert_stats.zig");
const quant = @import("../expert_store.zig");
const plan_mod = @import("../expert_plan.zig");
const cache_mod = @import("cache.zig");
const metrics = @import("metrics.zig");
const slabs_mod = @import("slabs.zig");
const txn_mod = @import("txn.zig");
const prefetch_mod = @import("prefetch.zig");

const GroupResolution = cache_mod.GroupResolution;
const AgedSlot = cache_mod.AgedSlot;
const Clock = metrics.Clock;
const ScaleRead = slabs_mod.ScaleRead;
const GroupedLayer = slabs_mod.GroupedLayer;
const FillTxn = txn_mod.FillTxn;
const AsyncTask = prefetch_mod.AsyncTask;
const FILL_WORKERS = prefetch_mod.FILL_WORKERS;

pub fn BulkFor(comptime Engine: type) type {
    const BulkMode = enum { resident, warm_cache };

    return struct {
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
        pub fn copyKeptScale(self: *Engine, txn: *FillTxn, writes_cache: bool, layer: u16, expert: u16, ci: usize, dst: []u8) bool {
            const k = &(self.kept orelse return false);
            const entry = k.at(layer, expert).* orelse return false;
            if (writes_cache) txn.markIoStarted();
            var at: usize = 0;
            for (0..ci) |cj| {
                if (cj % 3 != 0) at += self.store.spanAt(layer, expert, cj).len;
            }
            io_util.fastCopy(dst, entry[at..][0..dst.len]);
            if (ci == 1) k.served += 1;
            return true;
        }

        /// Preloads every routed grouped expert's scale vectors into `kept` once (`0.68 GB` of the streamed budget), so a
        /// streamed decode's misses copy them from host memory instead of reading them off the SSD. Resident packs never
        /// miss, so this is a no-op for them; an entry is kept only where the store holds each scale component on its own
        /// contiguous offset. Atomic on error: OOM or I/O failure leaves `kept` and its counters untouched.
        pub fn preloadKeptScales(self: *Engine) !void {
            const k = &(self.kept orelse return);
            if (self.kept_scales_preloaded or self.plan.resident) return;
            if (self.store.quantized == null or self.fds.len == 0) {
                self.kept_scales_preloaded = true;
                return;
            }
            const Owned = struct { bytes: []u8, entry: *?[]u8 };
            var owners: std.ArrayList(Owned) = .empty;
            defer owners.deinit(self.allocator);
            var reads: std.ArrayList(io_mod.BatchRead) = .empty;
            defer reads.deinit(self.allocator);
            errdefer for (owners.items) |owned| self.allocator.free(owned.bytes);

            for (self.layers, 0..) |layer, li| {
                if (!layer.active or layer.grouped == null) continue;
                const layer_index: u16 = @intCast(li);
                for (0..self.geometry.experts) |e| {
                    const expert: u16 = @intCast(e);
                    if (self.isDropped(layer_index, expert)) continue;
                    const entry = k.at(layer_index, expert);
                    if (entry.* != null) continue;
                    var lens: [quant.component_count]usize = @splat(0);
                    var total: usize = 0;
                    var usable = true;
                    for (0..quant.component_count) |ci| {
                        if (ci % 3 == 0) continue;
                        if (!self.store.componentPresent(ci)) continue;
                        const source = self.store.spanAt(layer_index, expert, ci);
                        if (source.strided != null) {
                            usable = false;
                            break;
                        }
                        lens[ci] = @intCast(source.len);
                        total += @intCast(source.len);
                    }
                    if (!usable or total == 0) continue;
                    const bytes = try self.allocator.alloc(u8, total);
                    owners.append(self.allocator, .{ .bytes = bytes, .entry = entry }) catch |err| {
                        self.allocator.free(bytes);
                        return err;
                    };
                    var at: usize = 0;
                    for (0..quant.component_count) |ci| {
                        if (ci % 3 == 0 or lens[ci] == 0) continue;
                        const source = self.store.spanAt(layer_index, expert, ci);
                        try reads.append(self.allocator, .{
                            .fd = self.fds[source.file],
                            .offset = source.offset,
                            .dst = bytes[at..][0..lens[ci]],
                        });
                        at += lens[ci];
                    }
                }
            }
            if (reads.items.len != 0) {
                const batchReadLess = struct {
                    fn less(_: void, a: io_mod.BatchRead, b: io_mod.BatchRead) bool {
                        if (a.fd != b.fd) return a.fd < b.fd;
                        if (a.offset != b.offset) return a.offset < b.offset;
                        if (a.dst.len != b.dst.len) return a.dst.len < b.dst.len;
                        return @intFromPtr(a.dst.ptr) < @intFromPtr(b.dst.ptr);
                    }
                }.less;
                std.mem.sortUnstable(io_mod.BatchRead, reads.items, {}, batchReadLess);
                const workers = if (self.io_pool) |p| p.opts.workers else FILL_WORKERS;
                try io_mod.preadBatch(self.allocator, reads.items, workers);
            }
            for (owners.items) |owned| {
                owned.entry.* = owned.bytes;
                k.bytes += owned.bytes.len;
                k.read += 1;
            }
            self.kept_scales_preloaded = true;
        }

        /// Keeps the scales `reads` name, which have landed.
        pub fn keepRead(self: *Engine, layer: u16, reads: []const ScaleRead) !void {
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

        /// True when every active layer is rate-grouped, not borrowed, needs no CPU tile reshuffle, and uses contiguous
        /// un-sliced spans (no intra-expert `strided` TP slices), so `bulkFillGrouped` can read straight into `PageSlab`s.
        pub fn canBulkFillGrouped(self: *const Engine) bool {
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

        fn hasAnyFullLayer(self: *const Engine) bool {
            for (0..self.layers.len) |li| {
                if (self.layerFitsAll(@intCast(li))) return true;
            }
            return false;
        }

        fn groupedWarmPicks(self: *const Engine, out: *std.ArrayList(u16), gl: *const GroupedLayer, routed: usize, layer_index: u16, warm_count: usize) !void {
            out.clearRetainingCapacity();
            if (self.layerFitsAll(layer_index)) {
                for (0..self.geometry.experts) |e| {
                    if (self.isDropped(layer_index, @intCast(e))) continue;
                    try out.append(self.allocator, @intCast(e));
                }
                return;
            }
            if (self.warm_usage) |u| {
                try plan_mod.rankedWarm(self.allocator, out, gl.groups, &gl.slots, u.counts[routed], self.geometry.drop, layer_index, warm_count);
                if (out.items.len != 0) return;
            }
            try plan_mod.unrankedGroupedWarm(self.allocator, out, gl.groups, &gl.slots, warm_count, self.geometry.drop, layer_index);
        }

        /// Cross-layer direct-IO bulk loader for `loadResident()` and `warmCache()` on rate-grouped engines.
        /// Resolves every active layer's picks, coalesces contiguous `(fd, offset, dst)` runs up to 16 MiB, sorts by
        /// `(fd, offset)`, and reads directly into `PageSlab`s via `expert_io.preadBatch` with zero bounce copies and one
        /// thread-pool barrier. Returns `false` (leaving all caches untouched) when a fallback to per-layer `prepareHost`
        /// is required (e.g. non-grouped engine, tile reshuffle, or a warm-cache pick overflowing a rate group).
        fn bulkFillGrouped(self: *Engine, mode: BulkMode) !bool {
            if (!canBulkFillGrouped(self)) return false;
            const n = quant.component_count;
            const warm_count = if (mode == .warm_cache) self.warmSlotsPerLayer() else 0;
            if (mode == .warm_cache and warm_count == 0 and !hasAnyFullLayer(self)) return true;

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
                        try groupedWarmPicks(self, &ranked, gl, routed, layer_index, warm_count);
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
                                if (copyKeptScale(self, &w.txn, true, w.layer_index, global, ci, dst[0..slen])) continue;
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
                    if (a.offset != b.offset) return a.offset < b.offset;
                    if (a.dst.len != b.dst.len) return a.dst.len < b.dst.len;
                    return @intFromPtr(a.dst.ptr) < @intFromPtr(b.dst.ptr);
                }
            }.less;
            std.mem.sortUnstable(io_mod.BatchRead, raw_reads.items, {}, batchReadLess);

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
                if (w.scale_reads.items.len > 0) try keepRead(self, w.layer_index, w.scale_reads.items);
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
            task.handled = bulkFillGrouped(self, mode) catch |e| {
                task.err = .fail(e);
                return;
            };
            if (task.handled and task.kind == .warm_cache) {
                preloadKeptScales(self) catch |e| {
                    task.err = .fail(e);
                    return;
                };
            }
            task.bytes = self.fill_bytes_total - before;
            task.elapsed_ns = @intCast(@max(@as(i96, 0), t0.untilNow(io, .awake).nanoseconds));
        }

        /// Starts `bulkFillGrouped(.warm_cache)` on a background thread so SSD reads overlap with pipeline preload,
        /// model init, and vision encoder init. Joined by `warmCache()`, `awaitAsyncWarmCache()`, or `deinit()`.
        pub fn startAsyncWarmCache(self: *Engine) !void {
            if (self.plan.resident or self.async_task != null or self.warm_done_async or (self.warmSlotsPerLayer() == 0 and !hasAnyFullLayer(self)) or !canBulkFillGrouped(self)) return;
            const task = try self.allocator.create(AsyncTask);
            errdefer self.allocator.destroy(task);
            task.* = .{ .thread = undefined, .kind = .warm_cache };
            task.thread = try std.Thread.spawn(.{ .stack_size = 512 * 1024 }, asyncBulkMain, .{ self, task });
            self.async_task = task;
        }

        /// Accounts SSD bytes read during load-time resident/warm-cache population separately from
        /// runtime forward/prefetch reads and advances `self.read_reported` so the first forward does
        /// not attribute load-time reads to `sushi:expert_stream_ssd_read_bytes_total` (#1104).
        fn reportLoadReads(self: *Engine) void {
            const total = self.fillStats().bytes_read;
            const delta = total -| self.read_reported;
            if (delta > 0) {
                expert_stats.shared().process.recordLoadRead(delta);
                self.read_reported = total;
            }
        }

        fn awaitAsyncWarmCacheUntimed(self: *Engine) !void {
            const task = self.async_task orelse return;
            if (task.kind != .warm_cache) return;
            task.thread.join();
            const err = task.err;
            const handled = task.handled;
            self.allocator.destroy(task);
            self.async_task = null;
            try err.unwrap();
            if (handled) {
                try buildFullLayerResidentMaps(self);
                self.warm_done_async = true;
                reportLoadReads(self);
            }
        }

        pub fn awaitAsyncWarmCache(self: *Engine) !void {
            const task = self.async_task orelse return;
            if (task.kind != .warm_cache) return;
            const cache_t0 = load_clock.now();
            defer load_clock.cacheDone(cache_t0);
            try awaitAsyncWarmCacheUntimed(self);
        }

        /// Starts `bulkFillGrouped(.resident)` on a background thread when the engine was created with
        /// `defer_resident_load = true`. Joined by `awaitAsyncResidentLoad()` (which builds the GPU resident maps on the
        /// inference thread) or `deinit()`.
        pub fn startAsyncResidentLoad(self: *Engine) !void {
            if (!self.resident_pending or self.async_task != null or !canBulkFillGrouped(self)) return;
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
                try err.unwrap();
                if (handled) {
                    try finishResidentMaps(self, bytes, elapsed_ns);
                    return;
                }
                return loadResident(self);
            };
            self.resident_pending = false;
            try loadResident(self);
        }

        pub fn warmCache(self: *Engine) !void {
            try awaitAsyncWarmCacheUntimed(self);
            if (self.warm_done_async) {
                self.warm_done_async = false;
                self.prefetchQuiesce();
                try preloadKeptScales(self);
                return;
            }
            self.prefetchQuiesce();
            const warm_count = self.warmSlotsPerLayer();
            if (warm_count == 0 and !hasAnyFullLayer(self)) {
                try preloadKeptScales(self);
                return;
            }
            self.drainPendingReaders();
            if (try bulkFillGrouped(self, .warm_cache)) {
                try preloadKeptScales(self);
                try buildFullLayerResidentMaps(self);
                reportLoadReads(self);
                return;
            }

            const occurrences = try self.allocator.alloc(u16, warm_count);
            defer self.allocator.free(occurrences);
            var ranked: std.ArrayList(u16) = .empty;
            defer ranked.deinit(self.allocator);
            var routed: usize = 0;

            for (self.layers, 0..) |*layer, layer_index| {
                if (!layer.active) continue;
                defer routed += 1;
                const picks: []const u16 = if (layer.grouped) |gl| blk: {
                    try groupedWarmPicks(self, &ranked, gl, routed, @intCast(layer_index), warm_count);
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
                prepared.deinitImmediate();
            }
            try preloadKeptScales(self);
            try buildFullLayerResidentMaps(self);
            reportLoadReads(self);
        }

        fn finishResidentMaps(self: *Engine, bytes: u64, elapsed_ns: u64) !void {
            for (self.layers, 0..) |*layer, li| {
                if (layer.grouped == null) continue;
                try buildResidentMap(self, @intCast(li));
            }
            reportLoadReads(self);
            const ms: u64 = elapsed_ns / std.time.ns_per_ms;
            log.info("[expert-stream] resident: read {d:.3} GB of routed experts in {d} ms; routes read no SSD\n", .{ @as(f64, @floatFromInt(bytes)) / 1e9, ms });
        }

        /// Reads every routed expert of a resident pack into its pool and maps each expert to its slot.
        pub fn loadResident(self: *Engine) !void {
            const io = std.Io.Threaded.global_single_threaded.io();
            const t0 = std.Io.Timestamp.now(io, .awake);
            const before = self.fill_bytes_total;
            self.drainPendingReaders();
            if (try bulkFillGrouped(self, .resident)) {
                const elapsed_ns: u64 = @intCast(@max(@as(i96, 0), t0.untilNow(io, .awake).nanoseconds));
                try finishResidentMaps(self, self.fill_bytes_total - before, elapsed_ns);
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
                prepared.deinitImmediate();
                try buildResidentMap(self, @intCast(li));
            }
            reportLoadReads(self);
            const ms: u64 = @intCast(@divTrunc(t0.untilNow(io, .awake).nanoseconds, std.time.ns_per_ms));
            log.info("[expert-stream] resident: read {d:.3} GB of routed experts in {d} ms; routes read no SSD\n", .{ @as(f64, @floatFromInt(self.fill_bytes_total - before)) / 1e9, ms });
        }

        pub fn buildResidentMap(self: *Engine, li: u16) !void {
            const layer = &self.layers[li];
            const gl = layer.grouped orelse return error.ExpertLayerNotGrouped;
            const map_len: usize = if (self.geometry.tp_expert_range) |r| blk: {
                if (r.lo >= r.hi or r.hi > r.total or r.hi - r.lo != self.geometry.experts) return error.InvalidExpertGeometry;
                break :blk r.total;
            } else self.geometry.experts;
            const host = try self.allocator.alloc(i32, map_len);
            defer self.allocator.free(host);
            if (self.geometry.tp_expert_range != null) {
                @memset(host, @as(i32, @intCast(gl.cache_ragged.experts)));
            }
            const dst_base: usize = if (self.geometry.tp_expert_range) |r| r.lo else 0;
            for (0..self.geometry.experts) |e| {
                const slot = &host[dst_base + e];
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
            const scope = mlx.engine.enter(self.s);
            defer scope.end();
            const map = try mlx.newData(host.ptr, &[_]c_int{@intCast(host.len)}, .int32);
            if (layer.resident_map.ctx != null) _ = mlx.mlx_array_free(layer.resident_map);
            layer.resident_map = map;
        }

        /// Builds GPU `resident_map` tables on the inference thread for any streamed rate-grouped layer whose pools hold
        /// every kept expert loaded and ready, enabling zero-`idswait` GPU-only routing on those layers while keeping
        /// partial layers on the streamed path.
        fn buildFullLayerResidentMaps(self: *Engine) !void {
            var promoted: usize = 0;
            for (self.layers, 0..) |*layer, li| {
                const idx: u16 = @intCast(li);
                if (layer.resident_map.ctx != null) continue;
                if (!self.layerAllKeptReady(idx)) continue;
                try buildResidentMap(self, idx);
                promoted += 1;
            }
            if (promoted > 0) {
                log.info("[expert-stream] per-layer resident bypass: {d}/{d} active layers pinned on GPU (zero idswait)\n", .{
                    promoted, plan_mod.moeLayerCount(self.geometry),
                });
            }
        }
    };
}
