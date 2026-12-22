//! Host route preparation, dry preparation, staged wide fills, overlapping prefill split
//! fills, and cooperative fill-wait yield hooks for `expert_stream.Engine`.
//!
//! Kept strictly acyclic under `src/expert_stream/`: imports only lower `expert_stream/`
//! leaves (`cache`, `metrics`, `slabs`, `txn`, `prefetch`) and shared low-level modules
//! (`mlx`, `tensor/core`, `fill_marks`, `expert_io`, `expert_quant`, `sushi_trellis`). Never
//! imports `expert_stream.zig`, runtime/server callers, or architecture modules.
const std = @import("std");
const shared_cell = @import("../shared_cell.zig");
const fill_marks = @import("../fill_marks.zig");
const timeline = @import("../timeline_trace.zig");
const mlx = @import("../tensor.zig");
const core = @import("../tensor/core.zig");
const io_mod = @import("../expert_io.zig");
const quant = @import("../expert_quant.zig");
const sushi_trellis = @import("sushi_trellis");
const cache_mod = @import("cache.zig");
const metrics = @import("metrics.zig");
const slabs_mod = @import("slabs.zig");
const txn_mod = @import("txn.zig");
const prefetch_mod = @import("prefetch.zig");

const GroupResolution = cache_mod.GroupResolution;
const Clock = metrics.Clock;
const SlabOperand = slabs_mod.SlabOperand;
const HeldLease = slabs_mod.HeldLease;
const ScaleRead = slabs_mod.ScaleRead;
const GroupedLayer = slabs_mod.GroupedLayer;
const FusedViews = slabs_mod.FusedViews;
const HELD_MAX = slabs_mod.HELD_MAX;
const Staged = txn_mod.Staged;
const FillTxn = txn_mod.FillTxn;
const PrefillTask = prefetch_mod.PrefillTask;
const Ragged = sushi_trellis.Ragged;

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
        active_fill_wait_hook_tls.get().* = self.prev;
    }
};

pub const active_fill_wait_hook_tls = shared_cell.SharedThreadLocal(?FillWaitHook, "expert_stream_fill_wait_hook", null);

pub fn armFillWaitHook(hook: FillWaitHook) FillWaitGuard {
    const slot = active_fill_wait_hook_tls.get();
    const prev = slot.*;
    slot.* = hook;
    return .{ .prev = prev };
}

pub fn activeFillWaitHook() ?FillWaitHook {
    return active_fill_wait_hook_tls.get().*;
}

pub fn noReady(_: *anyopaque, _: usize) anyerror!void {}

pub fn PrepareFor(comptime Deps: type) type {
    const Engine = Deps.Engine;
    const Prepared = Deps.Prepared;

    const TaskWaitResult = struct {
        elapsed_ns: u64,
        wait_wall_ns: u64,
        overshoot_ns: u64,
        err: ?anyerror,
    };

    const FillTraceMeta = struct {
        hits: ?u64 = null,
        misses: ?u64 = null,
        overlap_mode: []const u8 = "fallback",
    };

    return struct {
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

        pub fn splitBank(self: *Engine, gl: *GroupedLayer, overflow: []const u32, s: mlx.mlx_stream) !*Ragged {
            const bank = try self.allocator.create(Ragged);
            errdefer self.allocator.destroy(bank);
            bank.* = try Ragged.initSplit(s, &gl.cache_ragged, &gl.union_ragged, overflow);
            return bank;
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
            const remapped_buf = try self.allocRemapped(occurrences.len);
            errdefer self.releaseRemappedBuf(remapped_buf);
            const remapped = remapped_buf.slice;
            if (layer.grouped) |gl| {
                if (workspace and (self.grouped_union.len == 0 or self.grouped_union.len != layer.slabs.len or gl.union_ragged.meta.ctx == null)) return error.ExpertDryNoWorkspace;
                for (occurrences, remapped) |expert, *d| {
                    const g = gl.groups.groupOf(expert);
                    d.* = @intCast(if (workspace) gl.union_base[g] else gl.slot_base[g]);
                }
                return .{
                    .allocator = self.allocator,
                    .remapped = remapped,
                    .remapped_slot = remapped_buf.slot,
                    .remapped_owner = if (remapped_buf.slot != null) self else null,
                    .quantized = true,
                    .workspace = workspace,
                    .ragged = if (workspace) &gl.union_ragged else &gl.cache_ragged,
                };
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
                    .remapped_slot = remapped_buf.slot,
                    .remapped_owner = if (remapped_buf.slot != null) self else null,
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
            const views = try splitViews(self, gate_up, down, @intCast(layer.slabs[0].count));
            return .{
                .allocator = self.allocator,
                .gate = views.gate,
                .up = views.up,
                .down = views.down,
                .remapped = remapped,
                .remapped_slot = remapped_buf.slot,
                .remapped_owner = if (remapped_buf.slot != null) self else null,
                .raw_gate_up = gate_up,
                .raw_down = down,
            };
        }

        /// A dry recording's split bank for a staged wide route: cache + upper-bound spill pools per rate group.
        pub fn prepareDrySplit(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
            if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
            const layer = &self.layers[layer_index];
            if (!layer.active) return error.ExpertLayerAbsent;
            if (layer.borrowed) return error.ExpertDryBorrowed;
            const gl = layer.grouped orelse return prepareDry(self, layer_index, occurrences, true);
            if (self.grouped_union.len == 0 or self.grouped_union.len != layer.slabs.len or gl.union_ragged.meta.ctx == null) return error.ExpertDryNoWorkspace;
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
            if (!spills) return prepareDry(self, layer_index, occurrences, false);
            const remapped = try self.allocator.alloc(u16, occurrences.len);
            errdefer self.allocator.free(remapped);
            for (occurrences, remapped) |expert, *d| d.* = @intCast(cache_base[gl.groups.groupOf(expert)]);
            const bank = try splitBank(self, gl, overflow[0..gl.groups.count], self.s);
            return .{ .allocator = self.allocator, .remapped = remapped, .quantized = true, .workspace = true, .ragged = bank, .split = bank };
        }

        pub fn prepareHost(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
            if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
            if (!self.layers[layer_index].active) return error.ExpertLayerAbsent;
            self.drainPendingReaders();
            self.prefetchClaimRoute(layer_index, occurrences);
            return prepareSlab(self, layer_index, occurrences, false);
        }

        /// `prepareHost` for a route only the per-group prefill GEMMs read (`rate_groups.moePrefill`): a rate-grouped layer
        /// whose group overflows its pool then reads its cached experts in place instead of copying them into the union.
        pub fn prepareHostWide(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
            self.defer_split_bank = true;
            var prepared = blk: {
                defer self.defer_split_bank = false;
                break :blk try prepareWide(self, layer_index, occurrences);
            };
            errdefer prepared.deinit();
            var unused: u8 = 0;
            try fillStaged(self, &prepared, &unused, noReady);
            if (prepared.staged != null and prepared.ragged == null) _ = try self.stageBankOn(&prepared, self.s);
            return prepared;
        }

        pub fn ensurePrefillTask(self: *Engine) !*PrefillTask {
            if (self.prefill_task) |task| return task;
            const pool = self.io_pool orelse return error.MissingFillPool;
            const task = try PrefillTask.create(self.allocator, pool, self.fds);
            self.prefill_task = task;
            return task;
        }

        pub fn stopPrefillTask(self: *Engine) void {
            cancelPrefillSplit(self);
            const task = self.prefill_task orelse return;
            task.stop(self.allocator);
            self.prefill_task = null;
        }

        /// Resolves all `kept` experts of `layer_index` against its cache/union split bank and launches a non-blocking
        /// background `FillPool` read for all missing experts while the layer's attention/trunk execute on GPU.
        pub fn startPrefillSplit(self: *Engine, layer_index: u16) !void {
            cancelPrefillSplit(self);
            if (self.geometry.drop != null) return error.ExpertDropped;
            self.defer_split_bank = true;
            defer self.defer_split_bank = false;
            const kept = self.geometry.kept();
            const all = try self.allocator.alloc(u16, kept);
            defer self.allocator.free(all);
            for (all, 0..) |*d, i| d.* = @intCast(i);
            var prepared = prepareWide(self, layer_index, all) catch |e| switch (e) {
                error.SlabLeased => blk: {
                    _ = mlx.mlx_synchronize(self.s);
                    self.drainPendingReaders();
                    break :blk try prepareWide(self, layer_index, all);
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
            const task = try ensurePrefillTask(self);
            var plan = try io_mod.FillPlan.init(self.allocator, spans, task.pool.opts.coalesce_max, task.pool.opts.workers, false);
            plan.layer = @intCast(layer_index);
            errdefer plan.deinit();
            self.prefill_spans = spans;
            self.prefill_prep = prepared;
            task.submit(plan);
        }

        fn yieldWhileTaskRuns(self: *Engine, task: *PrefillTask, hook: FillWaitHook, layer_index: ?u16) u64 {
            if (mlx.errorPending()) return 0;
            const saved_exec = core.suspendExecution() catch return 0;
            const saved_gemm = sushi_trellis.linear.GemmScope.suspendScope();
            const saved_decode = sushi_trellis.kernels.activeDecode();
            const saved_hook = active_fill_wait_hook_tls.get().*;
            active_fill_wait_hook_tls.get().* = null;
            defer {
                active_fill_wait_hook_tls.get().* = saved_hook;
                if (core.hasOpenPass()) core.submit() catch core.close();
                sushi_trellis.kernels.setDecodeParams(saved_decode);
                sushi_trellis.linear.GemmScope.resumeScope(saved_gemm);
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
                if (active_fill_wait_hook_tls.get().*) |hook| {
                    if (core.canSuspendExecution() and hook.has_ready(hook.ctx, hook.host_model)) {
                        if (yieldWhileTaskRuns(self, task, hook, layer_index) > 0) yielded_hook = hook;
                    }
                }
            }
            const out = task.waitAndTake();
            const wait_wall_ns = wait_clock.lap();
            // Only the wall-clock extension past the background SSD read counts as overshoot; completely overlapped
            // hosted ticks that finished before the SSD read (`out.waited`) add 0 ns of wall-clock extension.
            const overshoot_ns: u64 = if (yielded_hook != null and !out.waited) wait_wall_ns -| out.elapsed_ns else 0;
            self.hosted_overshoot_ns_forward +|= overshoot_ns;
            if (overshoot_ns > 0) {
                if (yielded_hook) |hook| if (hook.note_overshoot) |cb| cb(hook.ctx, overshoot_ns);
            }
            return .{ .elapsed_ns = out.elapsed_ns, .wait_wall_ns = wait_wall_ns, .overshoot_ns = overshoot_ns, .err = out.err };
        }

        /// Joins an active `startPrefillSplit`, publishes filled slabs, and remaps `occurrences` via the split map.
        pub fn finishPrefillSplit(self: *Engine, occurrences: []const u16) !Prepared {
            return finishPrefillSplitOn(self, occurrences, self.s);
        }

        /// `finishPrefillSplit` building the deferred split bank on stream `s` (for Cooler callers whose stream differs from `self.s`).
        pub fn finishPrefillSplitOn(self: *Engine, occurrences: []const u16, s: mlx.mlx_stream) !Prepared {
            if (self.prefill_task) |task| {
                const layer_idx: ?u16 = if (self.prefill_prep) |*prep| if (prep.staged) |st| st.layer else null else null;
                const res = waitPrefillTaskWithYield(self, task, layer_idx);
                if (self.prefill_spans) |spans| {
                    var bytes: u64 = 0;
                    for (spans) |sv| bytes += sv.len;
                    self.fill_ns_total += res.elapsed_ns;
                    if (layer_idx) |li| {
                        self.layers[li].stats.fill_ns += res.elapsed_ns;
                        self.layers[li].stats.fill_wait_ns += res.wait_wall_ns;
                        const split_mode: []const u8 = if (self.prefill_prep) |*p| (if (p.workspace) "union_overflow" else "fallback") else "fallback";
                        const split_misses: ?u64 = if (self.prefill_prep) |*p| (if (p.staged) |st| st.misses else null) else null;
                        timeline.recordSlabWaitEx(@intCast(li), res.wait_wall_ns, bytes, null, split_misses, split_mode);
                    }
                    self.fill_bytes_total += bytes;
                    self.allocator.free(spans);
                    self.prefill_spans = null;
                }
                if (res.err) |e| {
                    cancelPrefillSplit(self);
                    return e;
                }
            }
            var prepared = self.prefill_prep orelse return error.MissingExpertSlab;
            self.prefill_prep = null;
            errdefer prepared.deinit();
            if (prepared.staged) |st| {
                try Deps.keepRead(self, st.layer, st.scale_reads.items);
                st.scale_reads.clearRetainingCapacity();
                st.done_mask |= requiredStagesMask(st);
                st.done = @popCount(st.done_mask);
                try stageEnd(self, &prepared);
                if (prepared.ragged == null) _ = try self.stageBankOn(&prepared, s);
            }
            const mapped = try self.allocator.alloc(u16, occurrences.len);
            errdefer self.allocator.free(mapped);
            for (occurrences, mapped) |e, *d| d.* = prepared.remapped[e];
            prepared.freeRemapped();
            prepared.remapped = mapped;
            return prepared;
        }

        pub fn cancelPrefillSplit(self: *Engine) void {
            if (self.prefill_task) |task| task.cancel();
            if (self.prefill_spans) |spans| {
                self.allocator.free(spans);
                self.prefill_spans = null;
            }
            if (self.prefill_prep) |*prep| {
                prep.deinit();
                self.prefill_prep = null;
            }
        }

        fn runFill(self: *Engine, layer_index: u16, spans: []const io_mod.FillSpan, meta: FillTraceMeta) !void {
            if (spans.len == 0) return;
            const pool = self.io_pool orelse return error.MissingFillPool;
            var plan = try io_mod.FillPlan.init(self.allocator, spans, pool.opts.coalesce_max, pool.opts.workers, false);
            plan.layer = @intCast(layer_index);
            var plan_owned = true;
            defer if (plan_owned) plan.deinit();
            var bytes: u64 = 0;
            for (spans) |span_value| bytes += span_value.len;
            const can_yield = blk: {
                const hook = active_fill_wait_hook_tls.get().* orelse break :blk false;
                if (self.prefill_prep != null) break :blk false;
                if (mlx.errorPending() or !core.canSuspendExecution()) break :blk false;
                break :blk hook.has_ready(hook.ctx, hook.host_model);
            };
            if (can_yield) {
                if (ensurePrefillTask(self)) |task| {
                    if (task.trySubmitIfIdle(plan)) {
                        plan_owned = false;
                        const res = waitPrefillTaskWithYield(self, task, layer_index);
                        self.fill_ns_total += res.elapsed_ns;
                        self.layers[layer_index].stats.fill_ns += res.elapsed_ns;
                        self.layers[layer_index].stats.fill_wait_ns += res.wait_wall_ns;
                        timeline.recordSlabWaitEx(@intCast(layer_index), res.wait_wall_ns, bytes, meta.hits, meta.misses, meta.overlap_mode);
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
            timeline.recordSlabWaitEx(@intCast(layer_index), elapsed, bytes, meta.hits, meta.misses, meta.overlap_mode);
            try outcome;
            self.fill_bytes_total += bytes;
        }

        /// A released layer's route: each distinct pick is read into the union workspace at its group position and the
        /// union bank serves the route.
        fn prepareBorrowed(self: *Engine, layer_index: u16, gl: *GroupedLayer, occurrences: []const u16) !Prepared {
            const tl_on = timeline.enabled();
            const tl_t0 = if (tl_on) timeline.nowNs() else 0;
            const layer = &self.layers[layer_index];
            const n = quant.component_count;
            if (self.grouped_union.len != n or gl.union_ragged.meta.ctx == null) return error.MissingExpertSlab;
            for (occurrences) |expert| if (expert >= self.geometry.experts) return error.ExpertOutOfRange;
            try self.route_scratch.begin(self.allocator, occurrences.len, self.geometry.experts);
            defer self.route_scratch.end();
            self.fill_scratch.clear();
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
                    try self.fill_scratch.spans.append(self.allocator, gl.fillSpan(source, dst, g, ci));
                }
                next[g] += 1;
            }
            var distinct: u64 = 0;
            for (next[0..gl.groups.count]) |count| distinct += count;
            const tr = layer.route_trace.take();
            layer.stats.pf_hit += tr.pf_hit;
            layer.stats.pf_wasted += tr.pf_wasted;
            layer.stats.pf_late += tr.pf_late;
            if (tl_on) {
                const tl_end = timeline.nowNs();
                const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
                const mean_dlogit: f64 = if (tr.flips > 0) tr.dlogit_sum / @as(f64, @floatFromInt(tr.flips)) else 0.0;
                timeline.recordExpertRoute(@intCast(layer_index), dur, 0, distinct, tr.flips, mean_dlogit, tr.starved, 0, tr.pf_hit, tr.pf_wasted, tr.pf_late, "union_overflow");
            }
            txn.markIoStarted();
            try runFill(self, layer_index, self.fill_scratch.spans.items, .{ .hits = 0, .misses = distinct, .overlap_mode = "union_overflow" });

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
            for (self.fill_scratch.spans.items) |span_value| layer.stats.fill_bytes += span_value.len;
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
            const tl_on = timeline.enabled();
            const tl_t0 = if (tl_on) timeline.nowNs() else 0;
            const layer = &self.layers[layer_index];
            const n = quant.component_count;
            const count: usize = gl.groups.count;
            if (layer.slabs.len != n) return error.MissingExpertSlab;

            self.age_log.clearRetainingCapacity();
            var txn = FillTxn.init(self.allocator, &self.age_log);
            defer txn.deinit();

            try self.route_scratch.begin(self.allocator, occurrences.len, self.geometry.experts);
            defer self.route_scratch.end();
            self.fill_scratch.clear();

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
                if (self.route_scratch.local.items.len == 0) {
                    resolutions[resolved] = .{
                        .union_ids = &.{},
                        .remapped = &.{},
                        .bindings = &.{},
                        .hits = 0,
                        .misses = 0,
                        .declined = 0,
                        .workspace = false,
                    };
                    resolved += 1;
                    continue;
                }
                try txn.captureUndo(&gl.caches[resolved], self.route_scratch.local.items, &self.cache_snapshots);
                resolutions[resolved] = try gl.caches[resolved].resolveInto(&self.route_scratch, self.route_scratch.local.items, false);
                use_union = use_union or resolutions[resolved].workspace;
                resolved += 1;
            }
            if ((use_union or wide) and self.geometry.union_within_cache) return error.RouteWiderThanCache;
            if (use_union and (self.grouped_union.len != n or gl.union_ragged.meta.ctx == null)) return error.MissingExpertSlab;
            var total_hits: u64 = 0;
            var misses: u64 = 0;
            var total_evictions: u64 = 0;
            for (resolutions[0..count]) |resolution| {
                total_hits += resolution.hits;
                misses += resolution.misses;
                total_evictions += resolution.evictions;
            }
            const overlap_mode: []const u8 = if (use_union) "union_overflow" else "fallback";
            const tr = layer.route_trace.take();
            layer.stats.pf_hit += tr.pf_hit;
            layer.stats.pf_wasted += tr.pf_wasted;
            layer.stats.pf_late += tr.pf_late;
            if (tl_on) {
                const tl_end = timeline.nowNs();
                const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
                const mean_dlogit: f64 = if (tr.flips > 0) tr.dlogit_sum / @as(f64, @floatFromInt(tr.flips)) else 0.0;
                timeline.recordExpertRoute(@intCast(layer_index), dur, total_hits, misses, tr.flips, mean_dlogit, tr.starved, total_evictions, tr.pf_hit, tr.pf_wasted, tr.pf_late, overlap_mode);
            }
            if (wide) return prepareSplit(self, &txn, layer_index, gl, occurrences, resolutions[0..count]);

            // Defer slab fill-locks and `fill_marks` until a miss, union spill, or active fill mark requires them,
            // so steady-state 0-miss non-speculative routes skip all `PageSlab.mu` locks and `fill_marks` traffic
            // while still rejecting currently `.filling` slabs with `error.SlabFilling`.
            if (use_union or misses > 0 or fill_marks.liveCount() != 0) {
                const read_set = if (use_union) self.grouped_union else layer.slabs;
                const read_set_idx = try txn.beginSlabs(read_set, .all);
                const cache_set_idx: ?usize = if (use_union) try txn.beginSlabs(layer.slabs, .all) else null;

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
                        const global = gl.groups.base[g] + binding.expert;
                        var read: ScaleRead = .{ .expert = global };
                        for (0..n) |ci| {
                            const source = self.store.spanAt(layer_index, global, ci);
                            const dst = if (use_union)
                                gl.unionRegion(&read_set[ci], g, ci, position)
                            else
                                gl.cacheRegion(&layer.slabs[ci], g, ci, binding.slot orelse return error.ExpertBindingMissing);
                            if (ci % 3 != 0) {
                                if (Deps.copyKeptScale(self, &txn, !use_union, layer_index, global, ci, dst[0..source.len])) continue;
                                read.dst[ci] = dst[0..source.len];
                            }
                            try self.fill_scratch.spans.append(self.allocator, gl.fillSpan(source, dst, g, ci));
                        }
                        if (self.kept != null and read.dst[1].len > 0) try self.fill_scratch.scale_reads.append(self.allocator, read);
                    }
                }
                const copied = copy_clock.lap();
                layer.stats.copy_ns += copied;
                self.copy_ns_total += copied;
                if (!use_union and self.fill_scratch.spans.items.len > 0) txn.markIoStarted();
                try runFill(self, layer_index, self.fill_scratch.spans.items, .{ .hits = total_hits, .misses = misses, .overlap_mode = overlap_mode });
                try Deps.keepRead(self, layer_index, self.fill_scratch.scale_reads.items);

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
            }

            const remapped_buf = try self.allocRemapped(occurrences.len);
            errdefer self.releaseRemappedBuf(remapped_buf);
            const remapped = remapped_buf.slice;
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
            for (self.fill_scratch.spans.items) |span_value| layer.stats.fill_bytes += span_value.len;
            return .{
                .allocator = self.allocator,
                .remapped = remapped,
                .remapped_slot = remapped_buf.slot,
                .remapped_owner = if (remapped_buf.slot != null) self else null,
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
            if (spills and (self.grouped_union.len != n or gl.union_ragged.meta.ctx == null)) return error.MissingExpertSlab;
            const st = try self.allocator.create(Staged);
            st.* = .{ .layer = layer_index, .gl = gl, .groups = resolutions.len, .sets = if (spills) 2 else 1 };
            errdefer st.destroy(self.allocator);
            const sets: [2][]SlabOperand = .{ layer.slabs, self.grouped_union };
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
                            if (Deps.copyKeptScale(self, txn, binding.slot != null, layer_index, global, ci, dst[0..source.len])) continue;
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
            // A ranged, deferred-bank, or engine-stream route builds its bank once scales land (`stageBank`): the bank concatenates them.
            const bank: ?*Ragged = if (self.range_marks or self.defer_split_bank or mlx.engine.isStream(self.s)) null else try splitBank(self, gl, overflow[0..resolutions.len], self.s);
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

        /// `prepareHostWide` with the fill left to `fillStaged`, which hands each rate group to the caller as its experts
        /// land: the caller can run a group's GEMMs while the next group is read.
        pub fn prepareHostStaged(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
            const prepared = try prepareWide(self, layer_index, occurrences);
            if (prepared.staged != null) self.staged_routes += 1;
            return prepared;
        }

        /// Reads a staged route: the scales of every miss, then each rate group's trellis in turn. `ready(ctx, g)` runs
        /// once a group's experts are all in place (those with no misses right after the scales), then the slabs are
        /// published and leased for the route.
        pub fn fillStaged(self: *Engine, p: *Prepared, ctx: *anyopaque, ready: *const fn (ctx: *anyopaque, group: usize) anyerror!void) !void {
            const st = p.staged orelse return;
            try stageScales(self, p);
            for (0..st.groups) |g| if (st.spans[1 + g].items.len == 0) try ready(ctx, g);
            for (0..st.groups) |g| {
                if (st.spans[1 + g].items.len == 0) continue;
                try stageGroup(self, p, g);
                try ready(ctx, g);
            }
            try stageEnd(self, p);
            if (p.ragged == null) _ = try self.stageBankOn(p, self.s);
        }

        /// `prepareHostStaged` for a caller on the engine of our own, which reads the route stage by stage (`stageScales`,
        /// `stageGroup`, `stageEnd`) and encodes each group's GEMMs between them: the stages' ranges are marked, not the
        /// slabs, so a pass that binds a group whose experts have landed may commit while the next group is read.
        pub fn prepareHostStagedRanged(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
            self.range_marks = true;
            defer self.range_marks = false;
            return prepareHostStaged(self, layer_index, occurrences);
        }

        comptime {
            std.debug.assert(1 + quant.rate_group_limit <= @bitSizeOf(usize));
        }

        inline fn stageBit(stage: usize) usize {
            std.debug.assert(stage < @bitSizeOf(usize));
            return @as(usize, 1) << @intCast(stage);
        }

        /// Bitmask of stages that must complete before `stageEnd` may publish cold admissions as ready:
        /// stage 0 whenever scales or any cold admission require reading, plus each group stage `1 + g`
        /// with non-empty trellis spans.
        fn requiredStagesMask(st: *const Staged) usize {
            var req: usize = 0;
            if (st.misses > 0 or st.spans[0].items.len > 0 or st.scale_reads.items.len > 0) req |= stageBit(0);
            for (0..st.groups) |g| {
                if (st.spans[1 + g].items.len > 0) req |= stageBit(1 + g);
            }
            return req;
        }

        /// Reads stage 0 of a staged route: the scales of every miss.
        pub fn stageScales(self: *Engine, p: *Prepared) !void {
            const st = p.staged orelse return;
            if (st.ended) return error.StagedFillEnded;
            if ((st.done_mask & stageBit(0)) != 0) return;
            try runFill(self, st.layer, st.spans[0].items, .{ .misses = st.misses, .overlap_mode = if (p.workspace) "union_overflow" else "fallback" });
            try Deps.keepRead(self, st.layer, st.scale_reads.items);
            st.scale_reads.clearRetainingCapacity();
            st.done_mask |= stageBit(0);
            st.done = @popCount(st.done_mask);
            st.unmark(0);
        }

        /// The bank of a ranged route, made on the engine from the slab views and the scales that have landed: its slices and
        /// reshapes are views of the engine's, its concatenation of the scales one dispatch. Once per route.
        pub fn stageBank(self: *Engine, p: *Prepared) !*const Ragged {
            return self.stageBankOn(p, mlx.engine.stream());
        }

        /// Reads rate group `g`'s trellis of a staged route.
        pub fn stageGroup(self: *Engine, p: *Prepared, g: usize) !void {
            const st = p.staged orelse return;
            if (st.ended) return error.StagedFillEnded;
            if (g >= st.groups) return error.ExpertGroupOutOfRange;
            const bit = stageBit(1 + g);
            if ((st.done_mask & bit) != 0) return;
            if (st.spans[1 + g].items.len > 0) try runFill(self, st.layer, st.spans[1 + g].items, .{ .misses = st.misses, .overlap_mode = if (p.workspace) "union_overflow" else "fallback" });
            st.done_mask |= bit;
            st.done = @popCount(st.done_mask);
            st.unmark(1 + g);
        }

        /// Every stage has landed: the admitted misses are ready, the slabs published and leased for the route.
        /// Fails with `error.StagedFillIncomplete` and aborts cleanly if any required scale or group stage has not completed.
        pub fn stageEnd(self: *Engine, p: *Prepared) !void {
            const st = p.staged orelse return;
            if (st.ended) {
                if (st.aborted) return error.StagedFillIncomplete;
                return;
            }
            const layer = &self.layers[st.layer];
            const required = requiredStagesMask(st);
            if ((st.done_mask & required) != required) {
                st.abort(layer.slabs, self.grouped_union);
                st.ended = true;
                st.aborted = true;
                return error.StagedFillIncomplete;
            }
            var held: [HELD_MAX]?HeldLease = @splat(null);
            var leased: usize = 0;
            errdefer {
                slabs_mod.releaseHeld(held[0..leased]);
                st.abort(layer.slabs, self.grouped_union);
                st.ended = true;
                st.aborted = true;
            }
            const sets: [2][]SlabOperand = .{ layer.slabs, self.grouped_union };
            for (sets[0..st.sets], st.begun[0..st.sets]) |set, begun| for (set[0..begun]) |operand| {
                const slab = operand.slab orelse return error.MissingExpertSlab;
                _ = try slab.publish();
                held[leased] = .{ .slab = slab, .lease = try slab.lease() };
                leased += 1;
            };
            for (st.admitted.items) |pair| st.gl.caches[pair[0]].markReady(pair[1]);
            p.held = held;
            st.done_mask |= required;
            st.done = st.stages();
            st.ended = true;
            self.fill_experts_total += st.misses;
            for (st.spans[0..st.stages()]) |list| for (list.items) |span_value| {
                layer.stats.fill_bytes += span_value.len;
            };
        }

        /// A wide grouped route through `prepareSplit`; any other layer as `prepareSlab` serves it.
        fn prepareWide(self: *Engine, layer_index: u16, occurrences: []const u16) !Prepared {
            if (layer_index >= self.layers.len) return error.ExpertLayerOutOfRange;
            if (!self.layers[layer_index].active) return error.ExpertLayerAbsent;
            self.prefetchWait(layer_index);
            self.drainPendingReaders();
            return prepareSlab(self, layer_index, occurrences, true);
        }

        fn prepareSlab(self: *Engine, layer_index: u16, occurrences: []const u16, wide: bool) !Prepared {
            const layer = &self.layers[layer_index];
            if (!layer.active) return error.ExpertLayerAbsent;
            for (occurrences) |expert| if (self.isDropped(layer_index, expert)) return error.ExpertDropped;
            if (layer.grouped) |grouped| {
                if (layer.borrowed) return prepareBorrowed(self, layer_index, grouped, occurrences);
                if (self.warm_cache_only and !self.plan.resident) {
                    const clamped = try self.allocator.alloc(u16, occurrences.len);
                    defer self.allocator.free(clamped);
                    try slabs_mod.clampGroupedToReady(self.allocator, grouped, occurrences, clamped);
                    return prepareGrouped(self, layer_index, grouped, clamped, wide);
                }
                return prepareGrouped(self, layer_index, grouped, occurrences, wide);
            }
            const n = self.store.componentCount();
            if (layer.slabs.len != n) return error.MissingExpertSlab;

            var clamped_buf: ?[]u16 = null;
            defer if (clamped_buf) |b| self.allocator.free(b);
            const eff_occurrences: []const u16 = if (self.warm_cache_only and !self.plan.resident) blk: {
                const b = try self.allocator.alloc(u16, occurrences.len);
                clamped_buf = b;
                try cache_mod.clampCacheToReady(self.allocator, &layer.cache, occurrences, b);
                break :blk b;
            } else occurrences;

            var txn = FillTxn.init(self.allocator, null);
            defer txn.deinit();
            try txn.captureSnapshot(&layer.cache, &self.cache_snapshots);

            try self.route_scratch.begin(self.allocator, eff_occurrences.len, self.geometry.experts);
            defer self.route_scratch.end();
            self.fill_scratch.clear();

            const tl_on = timeline.enabled();
            const tl_t0 = if (tl_on) timeline.nowNs() else 0;
            const resolution = try layer.cache.resolveInto(&self.route_scratch, eff_occurrences, true);
            const use_union = resolution.workspace;
            const slab_mode: []const u8 = if (use_union) "union_overflow" else "fallback";
            const tr = layer.route_trace.take();
            layer.stats.pf_hit += tr.pf_hit;
            layer.stats.pf_wasted += tr.pf_wasted;
            layer.stats.pf_late += tr.pf_late;
            if (tl_on) {
                const tl_end = timeline.nowNs();
                const dur = if (tl_end > tl_t0) tl_end - tl_t0 else 0;
                const mean_dlogit: f64 = if (tr.flips > 0) tr.dlogit_sum / @as(f64, @floatFromInt(tr.flips)) else 0.0;
                timeline.recordExpertRoute(@intCast(layer_index), dur, resolution.hits, resolution.misses, tr.flips, mean_dlogit, tr.starved, resolution.evictions, tr.pf_hit, tr.pf_wasted, tr.pf_late, slab_mode);
            }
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
                    try self.fill_scratch.spans.append(self.allocator, .{ .file = source.file, .offset = source.offset, .len = source.len, .dst = dst.ptr });
                }
            }
            if (!use_union and self.fill_scratch.spans.items.len > 0) txn.markIoStarted();
            try runFill(self, layer_index, self.fill_scratch.spans.items, .{ .hits = resolution.hits, .misses = misses, .overlap_mode = slab_mode });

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

            const remapped_buf = try self.allocRemapped(eff_occurrences.len);
            errdefer self.releaseRemappedBuf(remapped_buf);
            const remapped = remapped_buf.slice;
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
                views = try splitViews(self, raws[0], raws[1], @intCast(read_set[0].count));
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
            for (self.fill_scratch.spans.items) |span_value| layer.stats.fill_bytes += span_value.len;
            return .{
                .allocator = self.allocator,
                .gate = views.gate,
                .up = views.up,
                .down = views.down,
                .remapped = remapped,
                .remapped_slot = remapped_buf.slot,
                .remapped_owner = if (remapped_buf.slot != null) self else null,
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
}
