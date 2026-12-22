const std = @import("std");
const registry = @import("arch/registry.zig");
const arch_handle = @import("arch/handle.zig");
const sched_policy = @import("sched_policy.zig");
const trunk = @import("trunk.zig");
const moe_gqmv = @import("moe_gqmv.zig");
const mlx = @import("mlx.zig");
const generate_mod = @import("generate.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
const model_registry_mod = @import("model_registry.zig");
const log = @import("log.zig");
const io_util = @import("io_util.zig");
const Trunk = trunk.Trunk;
const arch_state = @import("arch/handle.zig");
const Generator = generate_mod.Generator;
const MtpHeadRef = generate_mod.MtpHeadRef;
const round_cost_mod = @import("round_cost.zig");
const group_cost_mod = @import("mtp_group_cost.zig");
const prefill_rows = @import("prefill_rows.zig");
const LoadedModel = model_registry_mod.LoadedModel;
const MAX_BATCH_GROUP = sched_policy.MAX_BATCH_GROUP;
const slot_admission = @import("slot_admission.zig");
const sched = @import("arch/sched.zig");
const slotMtpGroupable = sched.mtpGroupable;
const Planner = @import("mtp_group_planner.zig");
const degenerate = @import("degenerate.zig");
const mtp_plan = @import("mtp_plan.zig");
const sampler = @import("sampler.zig");
const testing = std.testing;
const scheduler_mod = @import("scheduler.zig");
const slot_outcome = @import("slot_outcome.zig");
const spec_cost_gate = @import("spec_cost_gate.zig");
const mtp_round = @import("mtp_round.zig");
pub const PROBE_MIN_ROOM = Planner.PROBE_MIN_ROOM;
pub const probeWidthAtRoom = Planner.probeWidthAtRoom;
pub const PooledAcceptance = Planner.PooledAcceptance;
const mtp_policy = @import("mtp_policy.zig");
const spec_types = @import("spec_types.zig");
const timeline = @import("timeline_trace.zig");
const decode_constraints = @import("text/decode_constraints.zig");
const LoopAction = scheduler_mod.LoopAction;
const Scheduler = scheduler_mod.Scheduler;
const Slot = scheduler_mod.Slot;
const SpecParadigm = sched_policy.SpecParadigm;
const batchedTickRows = scheduler_mod.batchedTickRows;
const capMtpRoundToThinkBound = scheduler_mod.capMtpRoundToThinkBound;
const checkDispatchStop = scheduler_mod.checkDispatchStop;
const loopGuardTick = scheduler_mod.loopGuardTick;
const loopRecoveryAction = scheduler_mod.loopRecoveryAction;
const loopStopReason = slot_outcome.loopStopReason;
const publishSpeculativeResult = scheduler_mod.publishSpeculativeResult;
const runBatchedDecodeTick = scheduler_mod.runBatchedDecodeTick;
const decodeTickRows = scheduler_mod.decodeTickRows;
const runSingleDecodeTick = scheduler_mod.runSingleDecodeTick;
const specParadigm = sched_policy.specParadigm;
const thinkBoundDraftLimit = scheduler_mod.thinkBoundDraftLimit;
const thinkBoundForcesPlain = scheduler_mod.thinkBoundForcesPlain;

pub fn plannerShape(slots: []const *Slot, widths: []const u8) group_cost_mod.GroupShape {
    const xfm = arch_handle.trunk(slots[0].model.handle.?);
    var shape = group_cost_mod.GroupShape{ .n = @intCast(slots.len), .kv_format = cacheCostFormat(slots[0].cache.config) };
    for (slots, widths, 0..) |slot, width, i| {
        const gen = slot.decodeState().?;
        const kv: u8 = @intCast(xfm.spec.round_cost.bucketOf(@intCast(slot.moe_seq_offset)));
        if (width == 0) {
            shape.rows[i] = group_cost_mod.GroupShape.row(0, 0, 0, kv, 0, 0, group_cost_mod.GroupShape.samplingMode(false, false, false, !sampler.isGreedyTemperature(gen.sampling.temperature)));
        } else {
            const off = spec_types.mtpRoundOff0(gen.mtp_hist_stash, gen.mtp_cache.?.step());
            const history = 1 + if (gen.mtp_hist_stash) |stash| stash.n else @as(usize, 0);
            shape.head_format = cacheCostFormat(arch_state.headCache(&xfm.arch_state).?.config);
            shape.rows[i] = group_cost_mod.GroupShape.row(width, width, width, kv, @intCast(xfm.spec.round_cost.bucketOf(@intCast(off))), @intCast(@min(history, round_cost_mod.MAX_WIDTH + 2)), mtp_policy.mtpPlannerMode(gen));
        }
    }
    return shape;
}

fn plannerInputSame(a: *const group_cost_mod.GroupShape, b: *const group_cost_mod.GroupShape) bool {
    if (a.n != b.n or a.kv_format != b.kv_format or a.head_format != b.head_format or a.padding != b.padding) return false;
    return std.mem.eql(u64, &a.rows, &b.rows);
}

/// The level of a planner tick's line, null for none. A probe (its prime tick included) and the tick that returns
/// from it are debug, so the default log holds only choices that stood and their primes.
fn plannerLineLevel(prime: bool, probe: bool, choice_changed: bool, moved: bool) ?log.Level {
    if (probe) return .debug;
    if (prime) return .info;
    if (choice_changed) return .info;
    return if (moved) .debug else null;
}

fn plannerPriceTransition(previous: u8, width: u8, pending: bool) bool {
    return width > 0 and (pending or previous != width);
}

/// Whether two plain (`width == 0`) shapes share the same row count, KV format, max KV bucket,
/// and per-row sampling-mode multiset (pooling across individual per-row KV buckets so a single
/// worker advancing across buckets does not reset the plain baseline to `null`).
fn plannerPlainInputSame(a: *const group_cost_mod.ShapeMeta, b: *const group_cost_mod.ShapeMeta) bool {
    if (a.width != 0 or b.width != 0) return false;
    if (a.n != b.n) return false;
    if (a.max_part24 != b.max_part24) return false;
    return std.mem.eql(u64, &a.plain_rows, &b.plain_rows);
}

/// Whether the table's entry `b` is a recurring round of key `a`'s rows and widths, head histories aside.
/// Recorded entries (`b`) must have recurring head history (`>= 2` on every speculative row) so cold
/// first-round timings never pollute the pool; the query key (`a`) may carry cold history (`1`, as after
/// a prime or plain tick) so `choose` can resume previously measured speculative widths immediately instead
/// of deadlocking in plain decode with `price=null`.
fn plannerRecurringInputSame(a: *const group_cost_mod.ShapeMeta, b: *const group_cost_mod.ShapeMeta) bool {
    if (a.width == 0 or b.width == 0) return false;
    if (a.n != b.n) return false;
    if (a.max_part24 != b.max_part24 or a.max_part32 != b.max_part32) return false;
    if (b.has_cold_spec) return false;
    return std.mem.eql(u64, &a.recurring_rows, &b.recurring_rows);
}

/// Reference scans the memoized summaries replace: the exact row sorts and maxima the pool predicates used
/// to run per candidate.
fn plannerPlainInputSameReference(a: *const group_cost_mod.GroupShape, b: *const group_cost_mod.GroupShape) bool {
    if (a.n != b.n or a.kv_format != b.kv_format or a.head_format != b.head_format or a.padding != b.padding) return false;
    if (a.width() != 0 or b.width() != 0) return false;
    if (referenceMaxPart(a, 24) != referenceMaxPart(b, 24)) return false;
    var a_rows: [group_cost_mod.MAX_GROUP_ROWS]u64 = @splat(0);
    var b_rows: [group_cost_mod.MAX_GROUP_ROWS]u64 = @splat(0);
    const n: usize = a.n;
    for (0..n) |i| {
        a_rows[i] = a.rows[i] & group_cost_mod.PLAIN_ROW_MASK;
        b_rows[i] = b.rows[i] & group_cost_mod.PLAIN_ROW_MASK;
    }
    std.sort.pdq(u64, a_rows[0..n], {}, std.sort.asc(u64));
    std.sort.pdq(u64, b_rows[0..n], {}, std.sort.asc(u64));
    return std.mem.eql(u64, a_rows[0..n], b_rows[0..n]);
}

fn plannerRecurringInputSameReference(a: *const group_cost_mod.GroupShape, b: *const group_cost_mod.GroupShape) bool {
    if (a.n != b.n or a.kv_format != b.kv_format or a.head_format != b.head_format or a.padding != b.padding) return false;
    if (a.width() == 0 or b.width() == 0) return false;
    inline for (.{ @as(u6, 24), @as(u6, 32) }) |shift| {
        var a_max: u8 = 0;
        var b_max: u8 = 0;
        for (a.rows[0..a.n], b.rows[0..b.n]) |arow, brow| {
            a_max = @max(a_max, group_cost_mod.GroupShape.part(arow, shift));
            b_max = @max(b_max, group_cost_mod.GroupShape.part(brow, shift));
        }
        if (a_max != b_max) return false;
    }
    var a_rows: [group_cost_mod.MAX_GROUP_ROWS]u64 = @splat(0);
    var b_rows: [group_cost_mod.MAX_GROUP_ROWS]u64 = @splat(0);
    const n: usize = a.n;
    for (0..n) |i| {
        const br = b.rows[i];
        if (group_cost_mod.GroupShape.part(br, 0) > 0 and group_cost_mod.GroupShape.part(br, 40) < 2) return false;
        a_rows[i] = a.rows[i] & group_cost_mod.RECURRING_ROW_MASK;
        b_rows[i] = br & group_cost_mod.RECURRING_ROW_MASK;
    }
    std.sort.pdq(u64, a_rows[0..n], {}, std.sort.asc(u64));
    std.sort.pdq(u64, b_rows[0..n], {}, std.sort.asc(u64));
    return std.mem.eql(u64, a_rows[0..n], b_rows[0..n]);
}

/// The per-shape scans the memoized summaries replace, kept as the reference the fast paths must match.
fn referenceWidth(shape: *const group_cost_mod.GroupShape) u8 {
    var result: u8 = 0;
    for (shape.rows[0..shape.n]) |code| result = @max(result, group_cost_mod.GroupShape.part(code, 0));
    return result;
}

fn referenceSumDrafts(shape: *const group_cost_mod.GroupShape) u16 {
    var total: u16 = 0;
    for (shape.rows[0..shape.n]) |code| total +|= group_cost_mod.GroupShape.part(code, 0);
    return total;
}

fn referenceMaxPart(shape: *const group_cost_mod.GroupShape, comptime shift: u6) u8 {
    var m: u8 = 0;
    for (shape.rows[0..shape.n]) |code| m = @max(m, group_cost_mod.GroupShape.part(code, shift));
    return m;
}

fn referenceSpecMode(shape: *const group_cost_mod.GroupShape) ?u8 {
    var mode: ?u8 = null;
    for (shape.rows[0..shape.n]) |code| {
        if (group_cost_mod.GroupShape.part(code, 0) == 0) continue;
        const m = group_cost_mod.GroupShape.part(code, 48);
        if (mode) |prev| {
            if (prev != m) return null;
        } else {
            mode = m;
        }
    }
    return mode;
}

fn referenceHasColdSpecRow(shape: *const group_cost_mod.GroupShape) bool {
    for (shape.rows[0..shape.n]) |code| {
        if (group_cost_mod.GroupShape.part(code, 0) > 0 and group_cost_mod.GroupShape.part(code, 40) < 2) return true;
    }
    return false;
}

/// The parts of a shape a price compares: the exact-key geometry, and the row summaries.
const ShapeQuery = struct {
    shape: group_cost_mod.GroupShape,
    meta: group_cost_mod.ShapeMeta,

    fn of(shape: *const group_cost_mod.GroupShape) ShapeQuery {
        return .{ .shape = shape.*, .meta = group_cost_mod.ShapeMeta.of(shape) };
    }
};

/// Which of the cost table's entries a price may rest on.
const Need = enum {
    /// Any recorded round: a probe's prediction.
    any,
    /// `MIN_SAMPLES` rounds: what `choose` prices a decision from.
    trusted,
    /// Trusted, and at least `MIN_SAMPLES` fresh observations since any reseed within the table's last
    /// `RESEED_GAP` samples: what may refuse a probe. A refused shape is not observed again, so a price that refuses
    /// must lapse, or it would hold for the server's life.
    standing,

    fn takes(need: Need, table: *const group_cost_mod.Table, cell: group_cost_mod.Cell) bool {
        if (cell.n == 0) return false;
        if (need == .any) return true;
        if (cell.n < Planner.MIN_SAMPLES) return false;
        return need == .trusted or (cell.fresh >= Planner.MIN_SAMPLES and table.shape_seq -% cell.last_seen <= group_cost_mod.RESEED_GAP);
    }
};

const PlannerPrices = struct {
    slots: []const *Slot,
    geometry: group_cost_mod.GroupShape,
    fused_plain: bool = true,
    verify_cap: usize = 0,
    tick_plain: ?Planner.Price = null,

    fn init(slots: []const *Slot) PlannerPrices {
        const xfm = arch_handle.trunk(slots[0].model.handle.?);
        var shape = group_cost_mod.GroupShape{ .n = @intCast(slots.len), .kv_format = cacheCostFormat(slots[0].cache.config) };
        const head_fmt: ?u64 = if (arch_state.headCache(&xfm.arch_state)) |hc| cacheCostFormat(hc.config) else null;
        for (slots, 0..) |slot, i| {
            const gen = slot.decodeState().?;
            const kv: u8 = @intCast(xfm.spec.round_cost.bucketOf(@intCast(slot.moe_seq_offset)));
            const head_ref = gen.mtp orelse if (slot.enable_mtp) slot.model.mtp else null;
            if (head_ref) |head| {
                // Always price speculative candidates under their attached speculative geometry
                // (even if the head is currently detached or waiting to prime) so detached vs
                // attached geometry cannot price the same candidate differently.
                const head_kv: u8 = if (gen.mtp_cache) |mc|
                    @intCast(xfm.spec.round_cost.bucketOf(@intCast(spec_types.mtpRoundOff0(gen.mtp_hist_stash, mc.step()))))
                else
                    kv;
                const history: u8 = @intCast(@min(1 + if (gen.mtp_hist_stash) |stash| stash.n else @as(usize, 0), round_cost_mod.MAX_WIDTH + 2));
                const mode = mtp_policy.plannerModeFor(
                    head.canRerankDrafts(),
                    mtp_policy.mtpDraftSampling(gen),
                    mtp_policy.mtpDrawsAtPositions(gen),
                    !sampler.isGreedyTemperature(gen.sampling.temperature),
                );
                if (head_fmt) |hf| shape.head_format = hf;
                shape.rows[i] = group_cost_mod.GroupShape.row(1, 1, 1, kv, head_kv, history, mode);
            } else {
                shape.rows[i] = group_cost_mod.GroupShape.row(0, 0, 0, kv, 0, 0, group_cost_mod.GroupShape.samplingMode(false, false, false, !sampler.isGreedyTemperature(gen.sampling.temperature)));
            }
        }
        return .{
            .slots = slots,
            .geometry = shape,
            .fused_plain = xfm.expert_stream == null,
        };
    }

    fn keyFor(self: *const PlannerPrices, slots: []const *Slot, widths: []const u8) group_cost_mod.GroupShape {
        var key = self.geometry;
        key.n = @intCast(slots.len);
        key.rows = @splat(0);
        key.head_format = 0;
        for (slots, widths, 0..) |slot, width, i| {
            for (self.slots, 0..) |original, j| {
                if (original != slot) continue;
                const code = self.geometry.rows[j];
                key.rows[i] = if (width == 0) group_cost_mod.GroupShape.row(0, 0, 0, group_cost_mod.GroupShape.part(code, 24), 0, 0, group_cost_mod.GroupShape.part(code, 48) & 8) else (code & ~@as(u64, 0xffffff)) | @as(u64, width) * 0x10101;
                if (width > 0) key.head_format = self.geometry.head_format;
                break;
            }
        }
        return key.canonical();
    }

    /// The query's key and its row summaries, computed once so every slot comparison in a scan is a
    /// scalar compare and a `std.mem.eql`: no shape is canonicalized or sorted per candidate.
    fn queryFor(self: *const PlannerPrices, slots: []const *Slot, widths: []const u8) ShapeQuery {
        const key = self.keyFor(slots, widths);
        return ShapeQuery.of(&key);
    }

    fn sample(self: *const PlannerPrices, slots: []const *Slot, widths: []const u8, need: Need) ?Planner.Price {
        if (slots.len == 0) return .{ .ms = 0, .samples = std.math.maxInt(u32) };
        const query = self.queryFor(slots, widths);
        const table = &arch_handle.trunk(slots[0].model.handle.?).spec.mtp_group_cost;
        if (query.meta.width == 0) {
            var selected: ?Planner.Price = null;
            var score: f32 = 0;
            var mean_lower: f32 = std.math.inf(f32);
            for (&table.shapes) |*entry| {
                if (entry.cell.n == 0 or !need.takes(table, entry.cell) or !plannerInputSame(&query.shape, &entry.shape)) continue;
                const deviation = 2 * @sqrt(entry.variance);
                const mean_deviation = 2 * @sqrt(entry.variance * entry.mean_weight_sq);
                mean_lower = @min(mean_lower, entry.cell.ms - mean_deviation);
                const value = entry.cell.ms - deviation;
                if (selected == null or value < score) {
                    score = value;
                    selected = .{ .ms = entry.cell.ms, .variance = entry.variance, .samples = if (need == .standing) entry.cell.fresh else entry.cell.n };
                }
            }
            if (selected) |*value| {
                value.mean_lower_ms = mean_lower;
                return selected;
            }
            var pooled_n: u32 = 0;
            var sum: f64 = 0;
            var sum_sq: f64 = 0;
            var mean_sum_sq: f64 = 0;
            for (&table.shapes) |*entry| {
                if (entry.cell.n == 0) continue;
                const count = if (need == .standing) entry.cell.fresh else entry.cell.n;
                if (count == 0 or (need == .standing and table.shape_seq -% entry.cell.last_seen > group_cost_mod.RESEED_GAP)) continue;
                // The plain pool spans per-row KV buckets, not cache formats or the row count.
                if (entry.shape.n != query.shape.n or entry.shape.kv_format != query.shape.kv_format or
                    entry.shape.head_format != query.shape.head_format or entry.shape.padding != query.shape.padding) continue;
                if (!plannerPlainInputSame(&query.meta, &entry.metaFor())) continue;
                const n: f64 = @floatFromInt(count);
                const mean: f64 = entry.cell.ms;
                pooled_n +|= count;
                sum += n * mean;
                sum_sq += n * (@as(f64, entry.variance) + mean * mean);
                mean_sum_sq += n * (@as(f64, entry.variance) * entry.mean_weight_sq + mean * mean);
            }
            const required: u32 = if (need == .any) 1 else Planner.MIN_SAMPLES;
            if (pooled_n < required) return null;
            const n: f64 = @floatFromInt(pooled_n);
            const mean = sum / n;
            const variance = @max(0, sum_sq / n - mean * mean);
            const mean_variance = @max(0, mean_sum_sq / n - mean * mean);
            return .{
                .ms = @floatCast(mean),
                .variance = @floatCast(variance),
                .samples = pooled_n,
                .mean_lower_ms = @floatCast(@max(@as(f64, 0), mean - 2 * @sqrt(mean_variance))),
            };
        }

        // Speculative shapes: always price from the recurring (`history >= 2`) cohort so cold
        // post-detach/post-prime queries (`history == 1`) and warm recurring queries (`history >= 2`)
        // yield the exact same price and cannot ping-pong between `{0,...}` and `action=prime`.
        var first_recurring: ?*const group_cost_mod.GroupShape = null;
        var multiple_inputs = false;
        var pooled_n: u32 = 0;
        var sum: f64 = 0;
        var sum_sq: f64 = 0;
        var mean_sum_sq: f64 = 0;
        for (&table.shapes) |*entry| {
            if (entry.cell.n == 0) continue;
            // A pooled entry is one history of several: the pool is trusted by its total, each entry by its recency.
            const count = if (need == .standing) entry.cell.fresh else entry.cell.n;
            if (count == 0 or (need == .standing and table.shape_seq -% entry.cell.last_seen > group_cost_mod.RESEED_GAP)) continue;
            // The recurring pool spans head histories, not cache formats or the row count.
            if (entry.shape.n != query.shape.n or entry.shape.kv_format != query.shape.kv_format or
                entry.shape.head_format != query.shape.head_format or entry.shape.padding != query.shape.padding) continue;
            if (!plannerRecurringInputSame(&query.meta, &entry.metaFor())) continue;
            if (first_recurring) |first| {
                if (!plannerInputSame(first, &entry.shape)) multiple_inputs = true;
            } else {
                first_recurring = &entry.shape;
            }
            const n: f64 = @floatFromInt(count);
            const mean: f64 = entry.cell.ms;
            pooled_n +|= count;
            sum += n * mean;
            sum_sq += n * (@as(f64, entry.variance) + mean * mean);
            // History-to-history differences remain uncertainty in a pooled prediction.
            mean_sum_sq += n * (@as(f64, entry.variance) * entry.mean_weight_sq + mean * mean);
        }
        // When the recurring cohort has a single exact input key (possibly split across multiple
        // attention/moe/head_calls arms), keep the conservative worst-case bound across those arms.
        if (first_recurring) |single_key| if (!multiple_inputs) {
            var selected: ?Planner.Price = null;
            var score: f32 = 0;
            var mean_upper: f32 = 0;
            for (&table.shapes) |*entry| {
                if (entry.cell.n == 0 or !need.takes(table, entry.cell)) continue;
                if (!plannerInputSame(single_key, &entry.shape)) continue;
                const deviation = 2 * @sqrt(entry.variance);
                const mean_deviation = 2 * @sqrt(entry.variance * entry.mean_weight_sq);
                mean_upper = @max(mean_upper, entry.cell.ms + mean_deviation);
                const value = entry.cell.ms + deviation;
                if (selected == null or value > score) {
                    score = value;
                    selected = .{ .ms = entry.cell.ms, .variance = entry.variance, .samples = if (need == .standing) entry.cell.fresh else entry.cell.n };
                }
            }
            if (selected) |*value| {
                value.mean_upper_ms = mean_upper;
                return selected;
            }
        };
        const required: u32 = if (need == .any) 1 else Planner.MIN_SAMPLES;
        if (pooled_n < required) return null;
        const n: f64 = @floatFromInt(pooled_n);
        const mean = sum / n;
        const variance = @max(0, sum_sq / n - mean * mean);
        const mean_variance = @max(0, mean_sum_sq / n - mean * mean);
        return .{ .ms = @floatCast(mean), .variance = @floatCast(variance), .samples = pooled_n, .mean_upper_ms = @floatCast(mean + 2 * @sqrt(mean_variance)) };
    }

    fn plainMeanLower(ms: f32, variance: f32, mean_weight_sq: f32) f32 {
        return @max(@as(f32, 0), ms - 2 * @sqrt(@max(@as(f32, 0), variance * mean_weight_sq)));
    }

    fn plainMeanSigma(plain: Planner.Price) f32 {
        if (plain.mean_lower_ms) |lo| return @max(@as(f32, 0), plain.ms - lo) * 0.5;
        return @sqrt(@max(@as(f32, 0), plain.variance));
    }

    /// Analytical/interpolated fused latency fallback anchored on measured `plain_ms(n)` plus
    /// the empirical marginal per-draft verify cost from trusted speculative rounds in the same
    /// format/KV/mode cohort (`plain_ms(n) + row_ms * sum(widths)`). Prevents `price=null` stalls
    /// across unmeasured intermediate/ragged widths (`{2,2,2,2}`, `{3,3,2,2}`, `{0,2,2,2}`) and
    /// concurrency transitions (`c=4 -> c=3 -> c=2 -> c=1`).
    fn interpolatedPrice(self: *const PlannerPrices, widths: []const u8, plain: Planner.Price) ?Planner.Price {
        if (!std.math.isFinite(plain.ms) or plain.ms <= 0 or !std.math.isFinite(plain.variance) or plain.variance < 0) return null;
        if (plain.latency_base_ms) |base_ms| if (!std.math.isFinite(base_ms) or base_ms <= 0) return null;
        const query = self.queryFor(self.slots, widths);
        const d_cand = query.meta.sum_drafts;
        const w_cand = query.meta.width;
        if (d_cand == 0 or w_cand == 0) return null;
        const cand_kv = query.meta.max_part24;
        const cand_head_kv = query.meta.max_part32;
        const cand_mode = query.meta.spec_mode orelse return null;
        const table = &arch_handle.trunk(self.slots[0].model.handle.?).spec.mtp_group_cost;

        var best_same_n: ?Planner.Price = null;
        var best_same_upper: f32 = 0;

        for (&table.shapes) |*entry| {
            if (entry.cell.n == 0 or !Need.trusted.takes(table, entry.cell)) continue;
            if (!std.math.isFinite(entry.cell.ms) or entry.cell.ms <= 0 or !std.math.isFinite(entry.variance) or entry.variance < 0) continue;
            const emeta = entry.metaFor();
            if (emeta.width == 0 or emeta.has_cold_spec) continue;
            if (entry.shape.kv_format != query.shape.kv_format or entry.shape.head_format != query.shape.head_format) continue;
            if (emeta.max_part24 != cand_kv or emeta.max_part32 != cand_head_kv) continue;
            if (emeta.spec_mode != cand_mode) continue;
            const d_ref = emeta.sum_drafts;
            const w_ref = emeta.width;
            if (d_ref == 0 or w_ref == 0) continue;

            if (entry.shape.n == query.shape.n) {
                // Allow any interpolation (`d_cand <= d_ref`) and bounded extrapolation (`+2` width, `<= 2x` drafts).
                if (d_cand > d_ref and (w_cand > w_ref + 2 or d_cand > 2 * d_ref)) continue;
                const ratio = @as(f32, @floatFromInt(d_cand)) / @as(f32, @floatFromInt(d_ref));
                const slope_guard: f32 = if (d_cand > d_ref) 1.05 else 1.0;
                const base_ms: f32 = if (d_cand <= d_ref) (plain.latency_base_ms orelse plain.ms) else plain.ms;
                const delta = @max(@as(f32, 0), entry.cell.ms - base_ms);
                const ms = base_ms + delta * ratio * slope_guard;
                const std_dev = @sqrt(plain.variance + entry.variance * ratio * ratio);
                const mean_dev = @sqrt(@max(@as(f32, 0), entry.variance * entry.mean_weight_sq)) * ratio;
                const plain_mean_sigma = plainMeanSigma(plain);
                const upper = ms + 2 * std_dev;
                if (!std.math.isFinite(upper)) continue;
                if (best_same_n == null or upper > best_same_upper) {
                    best_same_upper = upper;
                    best_same_n = .{
                        .ms = ms,
                        .variance = std_dev * std_dev,
                        .samples = @min(plain.samples, entry.cell.n),
                        .mean_upper_ms = ms + 2 * @sqrt(plain_mean_sigma * plain_mean_sigma + mean_dev * mean_dev),
                    };
                }
            }
        }
        return best_same_n orelse Planner.crossPrice(table, &query.shape, query.meta, plain);
    }

    /// The plain tick an unpriced row count prices from (#1662): the size table's own `n`-row tick, else its
    /// nearest measured sibling's scaled by the row ratio. `basis` says which the planner may refuse a probe on.
    fn plainFromSize(self: *const PlannerPrices, n: usize) ?struct { price: Planner.Price, basis: prefill_rows.ProbeBasis } {
        if (self.slots.len == 0) return null;
        const handle = self.slots[0].model.handle orelse return null;
        const table = &arch_handle.trunk(handle).spec.group_size_cost;
        var measured: [group_cost_mod.SIZE_SLOTS]usize = undefined;
        const n_measured = table.measured(&measured);
        const basis = prefill_rows.probeBasis(table.tick(n) != null, prefill_rows.siblingRows(n, measured[0..n_measured]) != null);
        if (basis == .cold) return null;
        const cell = table.priceFor(n, measured[0..n_measured]) orelse return null;
        return .{ .price = .{
            .ms = cell.ms,
            .variance = cell.variance,
            .samples = @max(cell.n, Planner.MIN_SAMPLES),
            .mean_lower_ms = plainMeanLower(cell.ms, cell.variance, cell.mean_weight_sq),
        }, .basis = basis };
    }

    /// Own-size measurements alone can support a scaled probe refusal.
    fn plainOwn(self: *const PlannerPrices, n: usize) ?Planner.Price {
        if (self.slots.len == 0) return null;
        const handle = self.slots[0].model.handle orelse return null;
        const cell = arch_handle.trunk(handle).spec.group_size_cost.tick(n) orelse return null;
        return .{
            .ms = cell.ms,
            .variance = cell.variance,
            .samples = @max(cell.n, Planner.MIN_SAMPLES),
            .mean_lower_ms = plainMeanLower(cell.ms, cell.variance, cell.mean_weight_sq),
        };
    }

    fn measuredPlain(self: *const PlannerPrices) ?Planner.Price {
        const zeros: [Planner.MAX_ROWS]u8 = @splat(0);
        return self.sample(self.slots, zeros[0..self.slots.len], .trusted) orelse self.plainOwn(self.slots.len);
    }

    fn decisionPlain(self: *const PlannerPrices) ?Planner.Price {
        if (self.tick_plain) |plain| return plain;
        if (self.measuredPlain()) |plain| return plain;
        const spec = &arch_handle.trunk(self.slots[0].model.handle.?).spec;
        return Planner.drainPlain(&spec.mtp_group_cost, &spec.group_size_cost, &self.geometry);
    }

    pub fn price(self: *PlannerPrices, widths: []const u8) ?Planner.Price {
        var positive: [Planner.MAX_ROWS]*Slot = undefined;
        var drafts: [Planner.MAX_ROWS]u8 = undefined;
        var zeros: [Planner.MAX_ROWS]*Slot = undefined;
        const zero_widths: [Planner.MAX_ROWS]u8 = @splat(0);
        var pn: usize = 0;
        var zn: usize = 0;
        for (self.slots, widths) |slot, width| {
            if (width == 0) {
                zeros[zn] = slot;
                zn += 1;
            } else {
                positive[pn] = slot;
                drafts[pn] = width;
                pn += 1;
            }
        }
        if (pn == 0) return self.decisionPlain();
        // 1. Direct or pooled recurring measurement of the full group shape (including fused mixed shapes).
        if (self.sample(self.slots, widths, .trusted)) |direct| return direct;
        // 2. Analytical/interpolated fused estimate anchored on measured `plain(n)` + empirical per-draft cost.
        // Mixed shapes (`zn > 0`) only use the fused model when plain riders actually fuse into verify.
        if (zn == 0 or self.fused_plain) {
            if (self.decisionPlain()) |plain_all| {
                if (self.interpolatedPrice(widths, plain_all)) |interp| return interp;
            }
        }
        // 3. Legacy split fallback (non-fused plain + verify) when full plain(n) is not measured.
        if (zn == 0) return null;
        const plain = self.sample(zeros[0..zn], zero_widths[0..zn], .trusted) orelse
            self.plainOwn(zn) orelse return null;
        const spec = self.sample(positive[0..pn], drafts[0..pn], .trusted) orelse return null;
        // Independent halves add in quadrature (was a linear sum inflating both
        // the single-round envelope and the SEM by up to sqrt(2) on c=4 mixes).
        const deviation = @sqrt(plain.variance + spec.variance);
        const spec_mean_sigma: f32 = if (spec.mean_upper_ms) |up| @max(@as(f32, 0), up - spec.ms) * 0.5 else @sqrt(@max(@as(f32, 0), spec.variance));
        const mean_sigma = @sqrt(plainMeanSigma(plain) * plainMeanSigma(plain) + spec_mean_sigma * spec_mean_sigma);
        return .{ .ms = plain.ms + spec.ms, .variance = deviation * deviation, .samples = @min(plain.samples, spec.samples), .mean_upper_ms = plain.ms + spec.ms + 2 * mean_sigma, .mean_lower_ms = null };
    }

    /// A probe round's predicted upper bound. `binding`: it rests on standing prices of both the drafting rows and
    /// any width-0 riders (`Need.standing`), so it may refuse the probe; a prediction from fewer or older rounds, or
    /// the prior drawn from the plain tick, may not.
    const ProbeEstimate = struct { ms: f32, binding: bool };

    fn probeEstimate(self: *PlannerPrices, widths: []const u8, plain: Planner.Price) ProbeEstimate {
        return self.probeEstimateWithBasis(widths, plain, true);
    }

    fn probeEstimateWithBasis(self: *PlannerPrices, widths: []const u8, plain: Planner.Price, plain_trusted: bool) ProbeEstimate {
        // Direct standing measurement of a fused mixed or uniform shape takes precedence.
        if (self.sample(self.slots, widths, .standing)) |direct| {
            return .{ .ms = upperOf(direct), .binding = true };
        }
        var drafting: [Planner.MAX_ROWS]*Slot = undefined;
        var drafts: [Planner.MAX_ROWS]u8 = undefined;
        var riding: [Planner.MAX_ROWS]*Slot = undefined;
        const zero_widths: [Planner.MAX_ROWS]u8 = @splat(0);
        var dn: usize = 0;
        var rn: usize = 0;
        for (self.slots, widths) |slot, width| {
            if (width == 0) {
                riding[rn] = slot;
                rn += 1;
            } else {
                drafting[dn] = slot;
                drafts[dn] = width;
                dn += 1;
            }
        }
        // The rows that ride the round at width 0 tick plain beside it when unfused: their own tick's price, else the
        // whole group's plain tick, which bounds it. A binding refusal requires standing prices on both halves,
        // and any scaled estimate resting on `plain` binds only when `plain` is own-`n` trusted.
        const standing_ride: ?f32 = if (rn == 0) 0 else if (self.sample(riding[0..rn], zero_widths[0..rn], .standing) orelse
            self.sample(self.slots, zero_widths[0..self.slots.len], .standing)) |v| upperOf(v) else null;
        if (standing_ride) |r| if (self.draftingEstimate(drafting[0..dn], drafts[0..dn], plain, .standing, plain_trusted)) |ms| return .{ .ms = ms + r, .binding = true };
        if (self.sample(self.slots, widths, .any)) |direct| {
            return .{ .ms = upperOf(direct), .binding = false };
        }
        const ride = if (rn == 0) 0 else upperOf(self.sample(riding[0..rn], zero_widths[0..rn], .any) orelse plain);
        if (self.draftingEstimate(drafting[0..dn], drafts[0..dn], plain, .any, true)) |ms| return .{ .ms = ms + ride, .binding = false };
        return .{ .ms = self.probeFallbackEstimate(widths, plain), .binding = false };
    }

    fn upperOf(value: Planner.Price) f32 {
        return value.ms + 2 * @sqrt(value.variance);
    }

    /// The drafting rows' round from the rounds the table holds of them: this shape, a narrower one scaled
    /// above the fixed trunk floor (`plain`), or its halves. Null when it holds none.
    fn draftingEstimate(self: *PlannerPrices, slots: []const *Slot, widths: []const u8, plain: Planner.Price, need: Need, allow_scaled: bool) ?f32 {
        if (self.sample(slots, widths, need)) |value| return upperOf(value);
        if (allow_scaled) {
            var widest: u8 = 0;
            for (widths) |width| widest = @max(widest, width);
            var lower: [Planner.MAX_ROWS]u8 = undefined;
            for ([_]u8{ 5, 4, 3, 2, 1 }) |cap| {
                if (cap >= widest) continue;
                for (widths, 0..) |width, i| lower[i] = @min(width, cap);
                if (self.sample(slots, lower[0..widths.len], need)) |value| {
                    return scaledProbeEstimate(value, widths, lower[0..widths.len], plain);
                }
            }
        }
        if (slots.len >= 4 and slots.len % 2 == 0) {
            const half = slots.len / 2;
            if (self.sample(slots[0..half], widths[0..half], need)) |a| {
                if (self.sample(slots[half..], widths[half..], need)) |b| return a.ms + b.ms + 2 * (@sqrt(a.variance) + @sqrt(b.variance));
            }
        }
        return null;
    }

    fn probeFallbackEstimate(_: *PlannerPrices, widths: []const u8, plain: Planner.Price) f32 {
        var widest: u8 = 0;
        var sum_drafts: u32 = 0;
        for (widths) |width| {
            widest = @max(widest, width);
            sum_drafts += width;
        }
        const upper = plain.ms + 2 * @sqrt(@max(@as(f32, 0), plain.variance));
        if (widest <= 2) return 2 * upper;
        // Grouped verify amortizes dense trunk weight reads across all slots; scale by average draft width.
        const avg_drafts = @as(f32, @floatFromInt(sum_drafts)) / @as(f32, @floatFromInt(@max(widths.len, 1)));
        return upper * (1.0 + 0.5 * avg_drafts);
    }

    /// Extrapolate from a measured narrower grouped shape `lower` to `widths` by scaling only the
    /// speculative increment above the fixed `plain` trunk floor by the actual total-draft ratio
    /// `sum(widths) / sum(lower)` instead of scaling the entire trunk floor by `(max+1)/(cap+1)`.
    fn scaledProbeEstimate(value: Planner.Price, widths: []const u8, lower: []const u8, plain: Planner.Price) f32 {
        var sum_target: u32 = 0;
        var sum_lower: u32 = 0;
        for (widths, lower) |w, lw| {
            sum_target += w;
            sum_lower += lw;
        }
        const base = @min(plain.ms, value.ms);
        const delta = @max(value.ms - base, @max(@as(f32, 0), 0.1 * plain.ms));
        const ratio = @as(f32, @floatFromInt(sum_target)) / @as(f32, @floatFromInt(@max(sum_lower, 1)));
        return base + delta * ratio + 2 * @sqrt(@max(@as(f32, 0), value.variance));
    }
};

var planner_engaged_logged = false;
var planner_calibration_block_logged = false;
var planner_depth_two_reject_logged = false;

const ProbeSource = enum { calibrate, recovery };

/// Whether a stepped-down calibration candidate is worth calibrating: either some positive row has
/// insufficient acceptance history yet, or its expected tokens beat the plain baseline optimistically
/// (so known 0%-accept rows do not step down into losing narrower probes).
fn steppedCandidatePromising(rows: []const Planner.Row, widths: []const u8, plain: Planner.Price) bool {
    if (rows.len == 0 or !std.math.isFinite(plain.ms) or plain.ms <= 0) return false;
    var tokens: f32 = 0;
    var any_unobserved = false;
    var speculative = false;
    for (rows, widths) |row, w| {
        if (w > 0) {
            speculative = true;
            if (row.history.trials[0] < Planner.MIN_SAMPLES) any_unobserved = true;
        }
        tokens += row.history.expected(w);
    }
    if (!speculative or !std.math.isFinite(tokens) or tokens <= 0) return false;
    if (any_unobserved) return true;
    const optimistic_ms = plain.ms * 1.15;
    const base_ms_per_tok = plain.ms / @as(f32, @floatFromInt(rows.len));
    return (optimistic_ms / tokens) * (1.0 + @as(f32, @floatCast(spec_cost_gate.DEFAULT_MARGIN))) < base_ms_per_tok;
}

/// Widths for a calibration or recovery probe round, priced against the plain tick. False leaves `decision`
/// untouched: no row can probe, no plain price, or no latency-safe candidate remains. When a calibration
/// candidate's binding estimate exceeds `latency_limit`, steps down (`stepDownProbe`) to the widest
/// latency-safe unmeasured candidate instead of dead-ending at `{0,0,...,0}`.
fn planProbe(
    prices: *PlannerPrices,
    active: []*Slot,
    rows: []const Planner.Row,
    decision: *Planner.Decision,
    comptime source: ProbeSource,
) bool {
    var candidate: [Planner.MAX_ROWS]u8 = @splat(0);
    var row_probing: [Planner.MAX_ROWS]bool = @splat(false);
    var probing = false;
    const cur_kv = geometryMaxKv(&prices.geometry, active.len);
    for (active, rows, 0..) |slot, row, i| {
        const gen = slot.decodeState().?;
        // A row that cannot probe (a plain row, a room of 1, a budget under the probe's floor) rides the round plain
        // unless it already won a speculative width from `choose` (preserving calibrated peers when a new slot joins).
        const probed = switch (source) {
            .calibrate => blk: {
                const same_cohort = gen.mtp_planner_probes_n == active.len and gen.mtp_planner_probes_kv == cur_kv;
                // Probe ticks clear the incumbent signature, but retain the width.
                const previous = if (same_cohort) if (slot.decodingPhase()) |dec| dec.planner_last_width else 0 else 0;
                break :blk Planner.calibrationWidth(gen.mtp_planner_probes, gen.max_tokens -| gen.completion_tokens, row, prices.verify_cap / active.len, previous);
            },
            .recovery => gen.mtp_planner_recovery.width(gen.completion_tokens, gen.max_tokens -| gen.completion_tokens, row.cap, gen.mtp_planner_probes),
        };
        if (probed) |w| {
            candidate[i] = w;
            row_probing[i] = true;
            probing = true;
        } else {
            candidate[i] = if (source == .calibrate) @min(decision.widths[i], row.cap) else 0;
        }
    }
    if (!probing) return false;
    // An unpriced row count still probes using a sibling SizeTable seed, which may never bind a refusal.
    const own_plain = prices.measuredPlain();
    const plain = own_plain orelse (if (prices.plainFromSize(active.len)) |seed| seed.price else return false);
    const plain_trusted = own_plain != null;
    const estimate = prices.probeEstimateWithBasis(candidate[0..active.len], plain, plain_trusted);
    var latency_limit: f32 = std.math.floatMax(f32);
    for (rows) |row| latency_limit = @min(latency_limit, row.latency_ms);
    if (estimate.binding and estimate.ms > latency_limit) {
        if (source == .calibrate and !planner_calibration_block_logged) {
            planner_calibration_block_logged = true;
            log.info("[mtp-planner] calibration blocked widths={any} predicted_ms={d:.2} latency_ms={d:.2}\n", .{ candidate[0..active.len], estimate.ms, latency_limit });
        }
        if (source == .calibrate) {
            var stepped = candidate;
            while (Planner.stepDownProbe(stepped[0..active.len])) {
                const step_slice = stepped[0..active.len];
                if (std.mem.eql(u8, step_slice, decision.widths[0..active.len])) continue;
                if (prices.sample(active, step_slice, .trusted) != null) continue;
                const step_est = prices.probeEstimateWithBasis(step_slice, plain, plain_trusted);
                if (step_est.binding and step_est.ms > latency_limit) continue;
                if (!steppedCandidatePromising(rows, step_slice, plain)) continue;
                decision.widths = stepped;
                decision.upper_ms = step_est.ms;
                return true;
            }
        }
        // Refused probes run no round, so nothing else would count them: without this a prime, one unrecorded round
        // and this refusal repeat for as long as the request decodes.
        for (active, row_probing[0..active.len]) |slot, was_probing| {
            if (!was_probing) continue;
            const gen = slot.decodeState().?;
            if (source == .calibrate) gen.mtp_planner_probes = Planner.CALIBRATION_DONE;
            gen.mtp_planner_recovery.observe(gen.completion_tokens, false);
        }
        return false;
    }
    decision.widths = candidate;
    decision.upper_ms = estimate.ms;
    return true;
}

/// Drafts the planner may give an MTP row: the depth range, the tokens `max_tokens` leaves and the
/// thought room (0 = a plain row). A row with a think bound is `observe`d first.
fn plannerRowCap(gen: *const Generator) u32 {
    const depth = if (gen.mtp_depth > 0) gen.mtp_depth else @max(1, gen.mtp_depth_current);
    const cap = @min(@min(depth, Planner.MAX_DEPTH), gen.max_tokens -| gen.completion_tokens -| 1);
    return if (thinkBoundDraftLimit(gen)) |limit| @min(cap, limit) else cap;
}

/// Whether a slot can be a row of the planner's tick. Each of these is the slot's own: the rows that can still group,
/// and it decodes in the regular path beside them.
fn plannerRowFits(sch: *const Scheduler, slot: *Slot) bool {
    // A request that opted out of batched MTP, and a penalty neither the plain batched tick nor the head tick's row
    // samples.
    if (!slot.allow_batch_mtp or sampler.penaltyActive(slot.sampling)) return false;
    const gen = slot.decodeState() orelse return false;
    // M-RoPE positions are a table the grouped rows do not read.
    if (arch_state.mropeOf(&gen.ctx.arch_ctx) != null) return false;
    // A grammar, a forced call, a head release still to land: a slot that is neither a plain batchable row
    // nor an MTP row the planner groups.
    const why = sch.batchVerdict(slot);
    return why == .ok or (why == .spec_active and slotMtpGroupable(slot));
}

const PlannerRowSplit = struct {
    kept: usize,
    fitted: usize,
};

/// Moves the rows that ride the planner's tick to the front of `active` and returns how many are kept
/// (`kept`) alongside how many passed `plannerRowFits` (`fitted`): of the fitting rows, keeps those whose
/// billed KV lengths pad no more than the batched kernel's cap lets one verify waste
/// (`slot_admission.fillGroupPadWasteKvLens` + `sched_policy.groupKeepCount`), leaving the longest to the
/// regular path.
fn plannerRows(sch: *const Scheduler, active: []*Slot) PlannerRowSplit {
    const n = sched_policy.takeFront(*Slot, active, sch, plannerRowFits);
    if (n < 2 or n > Planner.MAX_ROWS) return .{ .kept = n, .fitted = n };
    // Per-row attention reads each slot's own cache: nothing pads (matches decode_tick.zig).
    if (!active[0].facts.pads_batch) return .{ .kept = n, .fitted = n };
    var caches: [Planner.MAX_ROWS]*const trunk.KVCache = undefined;
    var lens: [Planner.MAX_ROWS]u32 = undefined;
    for (active[0..n], 0..) |slot, i| caches[i] = &slot.cache;
    slot_admission.fillGroupPadWasteKvLens(caches[0..n], active[0].model.config, 1, lens[0..n]);
    const ctx_max = slot_admission.groupCtxMax(caches[0..n]);
    var sorted_lens: [Planner.MAX_ROWS]u32 = undefined;
    @memcpy(sorted_lens[0..n], lens[0..n]);
    std.sort.insertion(u32, sorted_lens[0..n], {}, std.sort.asc(u32));
    const keep = sched_policy.groupKeepCount(sorted_lens[0..n], ctx_max);
    if (keep == n or keep == 0) return .{ .kept = keep, .fitted = n };
    sched_policy.sortByKeyStable(*Slot, active[0..n], lens[0..n]);
    return .{ .kept = keep, .fitted = n };
}

/// The `batchVerdict` `slot` will see in `decode_tick.zig` after `runPlannerTicks` returns
/// (`decode_tick` sets `planner_force_plain = true` on every remaining `mtp_planner_owned` slot).
fn effectivePostPlannerVerdict(sch: *const Scheduler, slot: *Slot) sched_policy.BatchVerdict {
    const owns = if (slot.decodeStateConst()) |gen| gen.mtp_planner_owned else false;
    if (!owns) return sch.batchVerdict(slot);
    const prev_phase = slot.exec_phase;
    slot.setPlannerForcePlain(true);
    defer slot.exec_phase = prev_phase;
    return sch.batchVerdict(slot);
}

/// Records `decode_serial.pad_waste` for slots ejected from `plannerRows` that will decode serially
/// in the regular path without reaching `decode_tick`'s own `padWasteKeepCount` (avoiding double-counting).
fn notePlannerPadWaste(sch: *Scheduler, ejected: []*Slot, remaining: []*Slot) void {
    if (ejected.len == 0) return;
    if (remaining.len == 1) {
        if (!(sch.force_batched and effectivePostPlannerVerdict(sch, ejected[0]) == .ok)) {
            slot_admission.noteSerial(sch, ejected[0], .pad_waste);
        }
        return;
    }
    var rem_mtp: usize = 0;
    var rem_plain: usize = 0;
    var rem_mtp_penalised = false;
    for (remaining) |s| {
        const why = effectivePostPlannerVerdict(sch, s);
        if (why == .spec_active and slotMtpGroupable(s)) {
            rem_mtp += 1;
            if (sampler.penaltyActive(s.sampling)) rem_mtp_penalised = true;
        } else if (why == .ok) {
            rem_plain += 1;
        }
    }
    const crowd_thr = mtpCrowdThresholdFor(remaining[0]);
    const crowded_spec = sched_policy.crowdFits(rem_mtp, crowd_thr, rem_plain) and !rem_mtp_penalised;
    const total_batchable = rem_plain + if (crowded_spec) rem_mtp else 0;
    for (ejected) |s| {
        const why = effectivePostPlannerVerdict(sch, s);
        if (why == .spec_active and slotMtpGroupable(s)) {
            if (!crowded_spec) slot_admission.noteSerial(sch, s, .pad_waste);
        } else if (why == .ok) {
            if (total_batchable < 2 and !sch.force_batched) slot_admission.noteSerial(sch, s, .pad_waste);
        }
    }
}

/// The planner's tick for the rows of `active`, all of one model, that can ride it, which it moves to the front of
/// `active`; returns how many it ticked (0: the planner declined, and every row is the regular path's).
fn tryPlannerTick(sch: *Scheduler, active: []*Slot) anyerror!usize {
    if (!Planner.enabled() or active.len == 0) return 0;
    const xfm = arch_handle.trunk(active[0].model.handle orelse return 0);
    if (!arch_state.rowVerify(&xfm.arch_state) or arch_state.headCache(&xfm.arch_state) == null) return 0;
    const split = plannerRows(sch, active);
    const n = split.kept;
    if (n == 0 or n > Planner.MAX_ROWS) return 0;
    if (n == 1) {
        const gen = active[0].decodeState().?;
        if (!gen.mtp_planner_owned) return 0;
    }
    if (!try plannerTickRows(sch, active[0..n])) return 0;
    if (n < split.fitted) notePlannerPadWaste(sch, active[n..split.fitted], active[n..]);
    return n;
}

/// The planner's tick for each model's run of `active`, in the batched path's model order: a model's rows group
/// among themselves, whatever another model's decode beside them. The slots a tick took go to the front of `active`;
/// returns how many, and a failed tick fails its own model's rows and counts them taken.
pub fn runPlannerTicks(sch: *Scheduler, active: []*Slot) usize {
    sched_policy.sortByModel(*Slot, active);
    var taken: usize = 0;
    var start: usize = 0;
    while (start < active.len) {
        const end = sched_policy.modelRunEnd(*Slot, active, start);
        const run = active[start..end];
        const ticked = tryPlannerTick(sch, run) catch |e| blk: {
            scheduler_mod.failTick(run, e, "[mtp-planner]");
            break :blk run.len;
        };
        // The taken rows of this run and the rows left from the runs before it swap places.
        std.mem.rotate(*Slot, active[taken .. start + ticked], start - taken);
        taken += ticked;
        start = end;
    }
    return taken;
}

const TickPlan = struct {
    decision: Planner.Decision,
    probe: bool = false,
    recovering: bool = false,
};

/// Order-independent non-zero signature of a planner group's slot membership and size, used to
/// invalidate `planner_last_width` as an incumbent whenever row count or membership changes.
fn plannerGroupSig(active: []const *Slot) u64 {
    var sig: u64 = @as(u64, active.len) *% 0x9e3779b97f4a7c15;
    for (active) |slot| {
        const key = [2]u64{ @intFromPtr(slot), slot.request_id };
        sig ^= std.hash.Wyhash.hash(0, std.mem.asBytes(&key));
    }
    return if (sig == 0) 1 else sig;
}

fn geometryMaxKv(geometry: *const group_cost_mod.GroupShape, n: usize) u8 {
    var max_kv: u8 = 0;
    for (geometry.rows[0..n]) |code| max_kv = @max(max_kv, group_cost_mod.GroupShape.part(code, 24));
    return max_kv;
}

fn hasDirectSpecSample(prices: *const PlannerPrices, active: []const *Slot, widths: []const u8) bool {
    if (prices.sample(active, widths, .trusted) != null) return true;
    if (prices.fused_plain) return false;
    var pos_slots: [Planner.MAX_ROWS]*Slot = undefined;
    var pos_widths: [Planner.MAX_ROWS]u8 = undefined;
    var pn: usize = 0;
    for (active, widths) |slot, w| {
        if (w == 0) continue;
        pos_slots[pn] = slot;
        pos_widths[pn] = w;
        pn += 1;
    }
    if (pn == 0 or pn == active.len) return false;
    return prices.sample(pos_slots[0..pn], pos_widths[0..pn], .trusted) != null;
}

/// Include latency step-downs and the mixed depths selected by per-row acceptance.
fn hasWideSample(prices: *const PlannerPrices, active: []const *Slot, rows: []const Planner.Row) bool {
    var widths: [Planner.MAX_ROWS]u8 = @splat(0);
    var max_cap: u8 = 0;
    for (rows) |row| max_cap = @max(max_cap, row.cap);
    for ([_]u8{ 4, 6, 5, 3 }) |depth| {
        if (depth > max_cap) continue;
        for (rows, 0..) |row, i| widths[i] = @min(row.cap, depth);
        if (hasDirectSpecSample(prices, active, widths[0..active.len])) return true;
    }
    if (max_cap <= 4 or prices.verify_cap / active.len <= 5) return false;
    for (rows, 0..) |row, i| {
        widths[i] = Planner.calibrationWidth(Planner.CALIBRATION_WIDE_START, Planner.PROBE_MIN_ROOM, row, prices.verify_cap / active.len, 0) orelse @min(row.cap, 2);
    }
    return hasDirectSpecSample(prices, active, widths[0..active.len]);
}

fn plannerVerifyRows(positives: []const *Slot) usize {
    var total: usize = 0;
    for (positives) |slot| {
        const w: usize = slot.decodeState().?.mtp_planner_width orelse 1;
        total += 1 + w;
    }
    return total;
}

fn planTickDecision(prices: *PlannerPrices, active: []*Slot, rows: []const Planner.Row) TickPlan {
    const group_sig = plannerGroupSig(active);
    var incumbent_buf: [Planner.MAX_ROWS]u8 = undefined;
    var has_incumbent = true;
    var any_positive = false;
    for (active, rows, 0..) |slot, row, i| {
        const dec = slot.decodingPhase() orelse {
            has_incumbent = false;
            break;
        };
        const w = dec.planner_last_width;
        if (dec.planner_last_group_sig != group_sig or w > row.cap or w > Planner.MAX_DEPTH) {
            has_incumbent = false;
            break;
        }
        incumbent_buf[i] = w;
        if (w > 0) any_positive = true;
    }
    const incumbent: ?[]const u8 = if (has_incumbent and any_positive) incumbent_buf[0..active.len] else null;
    // All candidates share one baseline. Never carry it across ticks or use it to refuse a probe.
    prices.tick_plain = prices.decisionPlain();
    defer prices.tick_plain = null;
    var plan: TickPlan = .{ .decision = Planner.chooseWithIncumbent(rows, prices, incumbent) };

    const cur_n: u8 = @intCast(active.len);
    const cur_kv = geometryMaxKv(&prices.geometry, active.len);
    var max_chosen: u8 = 0;
    for (plan.decision.widths[0..active.len]) |w| max_chosen = @max(max_chosen, w);
    var depth2: [Planner.MAX_ROWS]u8 = @splat(0);
    var any_wide = false;
    var any_cohort_changed = false;
    for (active, rows, 0..) |slot, row, i| {
        if (row.cap == 0) continue;
        depth2[i] = @min(@as(u8, 2), row.cap);
        if (row.cap > 2) any_wide = true;
        const gen = slot.decodeState().?;
        const size_changed = gen.mtp_planner_probes_n != 0 and gen.mtp_planner_probes_n != cur_n;
        const kv_changed = gen.mtp_planner_probes_kv != 0xff and gen.mtp_planner_probes_kv != cur_kv;
        if (size_changed or kv_changed) any_cohort_changed = true;
    }
    const has_narrow = if (any_cohort_changed and max_chosen == 0)
        hasDirectSpecSample(prices, active, depth2[0..active.len])
    else
        true;
    const has_wide = if (any_cohort_changed and any_wide and max_chosen <= 2)
        hasWideSample(prices, active, rows)
    else
        true;

    var probe_rounds: u8 = std.math.maxInt(u8);
    for (active, rows) |slot, row| {
        if (row.cap == 0) continue;
        const gen = slot.decodeState().?;
        const size_changed = gen.mtp_planner_probes_n != 0 and gen.mtp_planner_probes_n != cur_n;
        const kv_changed = gen.mtp_planner_probes_kv != 0xff and gen.mtp_planner_probes_kv != cur_kv;
        const cohort_changed = size_changed or kv_changed;
        if (cohort_changed) {
            gen.mtp_planner_probes = Planner.probesForCohort(
                gen.mtp_planner_probes,
                true,
                max_chosen,
                has_narrow,
                any_wide,
                has_wide,
            );
        }
        probe_rounds = @min(probe_rounds, gen.mtp_planner_probes);
    }
    if (!planner_depth_two_reject_logged and plan.decision.plain_rate > 0 and probe_rounds != std.math.maxInt(u8) and probe_rounds >= Planner.CALIBRATION_WIDE_START and Planner.shouldProbe(plan.decision, Planner.CALIBRATION_DONE)) {
        var expected: f32 = 0;
        for (rows, 0..) |row, i| expected += row.history.expected(depth2[i]);
        planner_depth_two_reject_logged = true;
        log.info("[mtp-planner] depth-two rejected price={any} expected_tokens={d:.2} plain_rate={d:.1}\n", .{ prices.price(depth2[0..active.len]), expected, plan.decision.plain_rate });
    }
    if (Planner.shouldProbe(plan.decision, probe_rounds)) {
        plan.probe = planProbe(prices, active, rows, &plan.decision, .calibrate);
    }
    if (!plan.probe and Planner.shouldProbe(plan.decision, Planner.CALIBRATION_DONE) and planProbe(prices, active, rows, &plan.decision, .recovery)) {
        plan.probe = true;
        plan.recovering = true;
    }
    // planProbe needs the previous cohort to distinguish entry from continuation.
    for (active, rows) |slot, row| {
        if (row.cap == 0) continue;
        const gen = slot.decodeState().?;
        gen.mtp_planner_probes_n = cur_n;
        gen.mtp_planner_probes_kv = cur_kv;
    }
    return plan;
}

/// One planner tick for `active`, rows that all fit and share a model.
fn plannerTickRows(sch: *Scheduler, active: []*Slot) anyerror!bool {
    var rows: [Planner.MAX_ROWS]Planner.Row = undefined;
    var has_mtp = false;
    var pending_pipeline = false;
    var pending_draft = false;
    for (active, 0..) |slot, i| {
        const gen = slot.decodeState().?;
        pending_pipeline = pending_pipeline or gen.pending != null;
        pending_draft = pending_draft or gen.mtp_pre_draft != null;
        const mtp_row = sch.batchVerdict(slot) == .spec_active;
        has_mtp = has_mtp or mtp_row;
        if (gen.sampling.think_bound) |tb| tb.observe(gen.generated_ids.items);
        const cap = if (mtp_row) plannerRowCap(gen) else 0;
        // A row with no trials of its own starts from the model's pooled prior (capped at eight per depth), so a short
        // stream calibrates without spending its whole budget on probes.
        if (cap > 0 and gen.mtp_planner_history.trials[0] == 0) {
            const xfm = arch_handle.trunk(slot.model.handle.?);
            xfm.spec.mtp_pooled_acceptance.prior(&gen.mtp_planner_history.trials, &gen.mtp_planner_history.accepted);
        }
        rows[i] = .{ .history = &gen.mtp_planner_history, .cap = @intCast(cap), .latency_ms = sched_policy.STALL_CEILING_MS };
    }
    if (!has_mtp) return false;
    const entry = Planner.entry(pending_pipeline, pending_draft);
    if (entry == .wait_predraft) {
        // Consume the pending rounds without perpetually replacing their successors.
        for (active) |slot| slot.decodeState().?.mtp_planner_pending = true;
        return false;
    }
    if (entry == .drain) {
        for (active, rows[0..active.len]) |slot, row| {
            const gen = slot.decodeState().?;
            if (gen.mtp != null) try mtp_round.mtpDetachHead(gen, slot.allocator, true);
            if (row.cap > 0) gen.mtp_planner_owned = true;
            const dec = slot.ensureDecoding();
            dec.planner_plain_transition = true;
            dec.planner_last_group_sig = 0;
            dec.mtp_plain_tick = row.cap > 0;
        }
        log.info("[mtp-planner] rows={d} action=drain\n", .{active.len});
        timeline.registerMainThread();
        const drain_n: u16 = @intCast(@min(active.len, std.math.maxInt(u16)));
        const prev_pp = mlx.engine.setPassPhase(.{ .kind = .decode, .active_slots = drain_n, .total_rows = drain_n });
        defer _ = mlx.engine.setPassPhase(prev_pp);
        try runBatchedDecodeTick(sch, active);
        return true;
    }

    var live: [Planner.MAX_ROWS]*Slot = undefined;
    var count: usize = 0;
    for (active) |slot| {
        const gen = slot.decodeState().?;
        if (try loopGuardTick(sch, slot, gen)) continue;
        if (try checkDispatchStop(sch, slot, gen)) continue;
        live[count] = slot;
        count += 1;
    }
    if (count != active.len) {
        if (count > 0) {
            for (live[0..count]) |slot| {
                if (slot.exec_phase == .decoding) slot.exec_phase.decoding.planner_last_group_sig = 0;
            }
            if (sch.in_hosted_tick)
                try scheduler_mod.runHostedSideTick(sch, live[0..count], scheduler_mod.slotOnEngine(live[0]))
            else
                try decodeTickRows(sch, live[0..count]);
        }
        return true;
    }
    for (active, rows[0..active.len]) |slot, row| if (row.cap > 0) {
        slot.decodeState().?.mtp_planner_owned = true;
    };
    var prices = PlannerPrices.init(active);
    const xfm = arch_handle.trunk(active[0].model.handle.?);
    prices.verify_cap = if (sched.rowCap(&xfm.config)) |rc| @intCast(rc) else 0;
    const planned = planTickDecision(&prices, active, rows[0..active.len]);
    var decision = planned.decision;
    var probe = planned.probe;
    var recovering = planned.recovering;
    // A width the range moves no longer matches what a probe was meant to price.
    for (rows[0..active.len], 0..) |row, i| {
        const width: u8 = @intCast(depth_bounds.plannerWidth(decision.widths[i], row.cap, depth_bounds.active));
        if (width != decision.widths[i] or depth_bounds.active.pinned() != null) {
            decision.widths[i] = width;
            probe = false;
            recovering = false;
        }
    }
    var stale: [Planner.MAX_ROWS]bool = undefined;
    for (active, 0..) |slot, row| stale[row] = slot.decodeState().?.mtp_hidden_stale;
    const execution = Planner.execution(decision.widths[0..active.len], stale[0..active.len]);
    const prime = execution.prime;
    var positives: [Planner.MAX_ROWS]*Slot = undefined;
    var plains: [Planner.MAX_ROWS]*Slot = undefined;
    const pn = execution.speculative_n;
    const zn = execution.plain_n;
    var changed = false;
    var choice_changed = false;
    const group_sig = plannerGroupSig(active);
    for (active, decision.widths[0..active.len]) |slot, width| {
        const dec = slot.ensureDecoding();
        const row_changed = dec.planner_last_width != width;
        changed = changed or row_changed;
        choice_changed = choice_changed or dec.planner_logged_width != width;
        dec.planner_price_transition = plannerPriceTransition(dec.planner_last_width, width, dec.planner_price_transition);
        dec.planner_last_width = width;
        dec.planner_last_group_sig = if (probe) 0 else group_sig;
    }
    for (execution.plain[0..zn], 0..) |row, i| {
        const slot = active[row];
        const gen = slot.decodeState().?;
        const dec = slot.ensureDecoding();
        dec.planner_plain_transition = gen.mtp_hist_stash != null or gen.mtp_pre_draft != null or prime;
        if (gen.mtp != null) try mtp_round.mtpDetachHead(gen, slot.allocator, true);
        gen.mtp_planner_width = null;
        gen.mtp_planner_probe = false;
        gen.mtp_planner_recovering = false;
        dec.mtp_plain_tick = execution.capture[row];
        plains[i] = slot;
    }
    for (execution.speculative[0..pn], 0..) |row, i| {
        const slot = active[row];
        const gen = slot.decodeState().?;
        gen.mtp_planner_width = decision.widths[row];
        gen.mtp_planner_probe = probe;
        gen.mtp_planner_recovering = recovering;
        positives[i] = slot;
    }
    if (!planner_engaged_logged) {
        planner_engaged_logged = true;
        log.info("[mtp-planner] engaged: margin=5% noise=2sigma latency_ms={d:.1} max_rows={d}\n", .{ sched_policy.STALL_CEILING_MS, Planner.MAX_ROWS });
    }
    if (plannerLineLevel(prime, probe, choice_changed, changed)) |level| {
        if (level == .info) for (active, decision.widths[0..active.len]) |slot, width| {
            slot.ensureDecoding().planner_logged_width = width;
        };
        log.atLevel(level, "[mtp-planner] rows={d} widths={any} action={s} predicted_ms={d:.2} rate={d:.1} plain={d:.1}\n", .{ active.len, decision.widths[0..active.len], if (prime) "prime" else if (recovering) "recover" else if (probe) "calibrate" else "choose", decision.upper_ms, decision.rate, decision.plain_rate });
    }
    timeline.registerMainThread();
    const verify_rows_usize = plannerVerifyRows(positives[0..pn]);
    if (pn > 0 and zn > 0 and canFusePlainWithVerify(arch_handle.trunk(active[0].model.handle.?), positives[0..pn], plains[0..zn])) {
        for (plains[0..zn]) |slot| slot.setMtpPlainTick(false);
        const prev_pp = mlx.engine.setPassPhase(.{
            .kind = .decode_verify_mixed,
            .active_slots = @intCast(@min(pn + zn, std.math.maxInt(u16))),
            .total_rows = @intCast(@min(verify_rows_usize + zn, std.math.maxInt(u16))),
            .verify_rows = @intCast(@min(verify_rows_usize, std.math.maxInt(u16))),
        });
        defer _ = mlx.engine.setPassPhase(prev_pp);
        try runBatchedMtpHeadTick(sch, positives[0..pn], plains[0..zn]);
    } else {
        if (pn > 0) {
            const verify_rows: u16 = @intCast(@min(verify_rows_usize, std.math.maxInt(u16)));
            const prev_pp = mlx.engine.setPassPhase(.{
                .kind = .mtp_verify,
                .active_slots = @intCast(@min(pn, std.math.maxInt(u16))),
                .total_rows = verify_rows,
                .verify_rows = verify_rows,
            });
            defer _ = mlx.engine.setPassPhase(prev_pp);
            try runBatchedMtpHeadTick(sch, positives[0..pn], &.{});
        }
        if (zn > 0) {
            const plain_n: u16 = @intCast(@min(zn, std.math.maxInt(u16)));
            const prev_pp = mlx.engine.setPassPhase(.{
                .kind = .decode,
                .active_slots = plain_n,
                .total_rows = plain_n,
            });
            defer _ = mlx.engine.setPassPhase(prev_pp);
            try runBatchedDecodeTick(sch, plains[0..zn]);
        }
    }
    return true;
}

/// Whether `plains` (width-0 rows) can ride `positives`'s single grouped row-axis verify forward
/// instead of paying a second sequential trunk forward pass.
fn canFusePlainWithVerify(xfm: *const Trunk, positives: []const *Slot, plains: []const *Slot) bool {
    if (positives.len == 0 or plains.len == 0) return false;
    if (positives.len + plains.len > @min(MAX_BATCH_GROUP, Planner.MAX_ROWS)) return false;
    if (!arch_state.rowVerify(&xfm.arch_state) or xfm.expert_stream != null) return false;
    var total_rows: usize = plains.len;
    for (positives) |slot| {
        const gen = slot.decodeState() orelse return false;
        total_rows += 1 + @as(usize, gen.mtp_planner_width orelse 1);
    }
    if (sched.rowCap(&xfm.config)) |rc| {
        if (total_rows > rc) return false;
    }
    if (xfm.config.num_experts > 0 and xfm.config.num_experts_per_tok > 0) {
        if ((@as(u64, total_rows) * xfm.config.num_experts_per_tok) / xfm.config.num_experts >= 4) return false;
    }
    for (plains) |slot| {
        const gen = slot.decodeState() orelse return false;
        if (gen.pending != null or gen.ctx.ssm_entries == null or gen.top_logprobs != null) return false;
        if (arch_state.mropeOf(&gen.ctx.arch_ctx) != null or gen.ctx.vision_embeddings != null) return false;
        if (gen.ctx.capture_hidden != null or gen.ctx.capture_hidden_all != null or gen.ctx.capture_layers != null or gen.ctx.batch_slots != null) return false;
        if (sampler.penaltyActive(slot.sampling) or sampler.penaltyActive(gen.sampling) or slot.sampling.constraint != null or gen.sampling.constraint != null) return false;
    }
    return true;
}

/// Maximum prompt-lookup draft width for slot `slot_idx` inside a group of `n_pos` speculative
/// slots plus `n_plain` plain riders, respecting `rowCap`, `thinkBound`, remaining token budget,
/// and `extra_slack` above the already-planned widths.
fn groupLookupDraftMax(
    xfm: *const Trunk,
    gen: *const Generator,
    planned_m: u32,
    n_pos: usize,
    n_plain: usize,
    extra_slack: u32,
) u32 {
    if (gen.opts.lookup_disabled or gen.mtp == null or gen.mtp_planner_probe) return 0;
    const rem: u32 = @intCast(gen.max_tokens -| gen.completion_tokens -| 1);
    if (rem == 0) return 0;
    const lookup_cap = depth_bounds.lookupCap(mtp_policy.mtpLookupDraftCap(&xfm.config), depth_bounds.active);
    const row_cap: u32 = if (sched.rowCap(&xfm.config)) |rc| @intCast(rc) else 16;
    const avail_for_pos: u32 = row_cap -| @as(u32, @intCast(n_plain));
    const fair_drafts: u32 = if (n_pos <= 1) lookup_cap else (@max(@as(u32, 1), avail_for_pos / @as(u32, @intCast(n_pos)))) -| 1;
    var max_w: u32 = @max(planned_m, @min(fair_drafts, planned_m +| extra_slack));
    max_w = @min(max_w, @min(lookup_cap, rem));
    if (thinkBoundDraftLimit(gen)) |limit| max_w = @min(max_w, limit);
    return max_w;
}

/// A plain batched tick samples no repeat or presence penalty, so a penalised slot keeps its MTP round.
pub fn anyPenalised(slots: []const *Slot) bool {
    for (slots) |slot| {
        if (sampler.penaltyActive(slot.sampling)) return true;
    }
    return false;
}

/// MTP slots on one model at or past this count decode on the plain batched tick instead. Every slot that reaches
/// `runMtpGroups` runs its rounds solo (see there), so the threshold is the same for all of them.
pub const mtp_crowd_threshold: usize = 3;

pub fn mtpCrowdThresholdFor(_: *const Slot) usize {
    return mtp_crowd_threshold;
}

fn runBatchedMtpHeadTick(sch: *Scheduler, group: []*Slot, plain_riders: []*Slot) !void {
    const cost_xfm = arch_handle.trunk(group[0].model.handle.?);
    cost_xfm.spec.cost_trace = .{ .active = arch_state.rowVerify(&cost_xfm.arch_state) };
    const head_calls_before = moe_gqmv.mtp_head_row_dispatches;
    defer cost_xfm.spec.cost_trace.active = false;
    defer for (group) |slot| {
        if (slot.decodeState()) |gen| gen.mtp_batch_head = false;
    };
    var tick_sw = io_util.Stopwatch.init(group[0].io);
    var gens: [MAX_BATCH_GROUP]*generate_mod.Generator = undefined;
    var chains: [MAX_BATCH_GROUP]spec_types.MtpPreDraft = undefined;
    var opens: [MAX_BATCH_GROUP]mtp_round.MtpRoundOpen = undefined;
    var live: [MAX_BATCH_GROUP]*Slot = undefined;
    var n: usize = 0;
    var n_chain: usize = 0;
    defer for (opens[0..n]) |*o| {
        if (o.chain.drafts.len != 0) o.chain.deinit(live[0].allocator);
    };
    defer for (chains[0..n_chain]) |*c| c.deinit(live[0].allocator);

    for (group) |slot| {
        const gen = slot.decodeState().?;
        if (try loopGuardTick(sch, slot, gen)) continue;
        const tok0_slot: u32 = slot.completion_tokens;
        gen.mtp_group_cap = 0;
        capMtpRoundToThinkBound(gen);
        gen.mtp_batch_head = true;
        const begun = mtp_round.mtpRoundBegin(gen, slot.allocator) catch |e| {
            gen.mtp_batch_head = false;
            failRows(&.{slot}, e);
            continue;
        };
        switch (begun) {
            .done => |r| {
                publishMtpResult(sch, slot, gen, r);
                const d: u64 = slot.completion_tokens -| tok0_slot;
                if (d > 0) scheduler_mod.noteForwardWeightBytes(sch, slot.model, d);
            },
            .verify => |st_in| {
                var state = st_in;
                defer state.deinit(slot.allocator);
                mtp_round.mtpRoundVerify(gen, &state) catch |e| {
                    failRows(&.{slot}, e);
                    continue;
                };
                mtpFinishPublish(sch, slot, gen, &state);
                const d: u64 = slot.completion_tokens -| tok0_slot;
                scheduler_mod.noteForwardWeightBytes(sch, slot.model, @max(d, 1));
            },
            .open => |o| {
                opens[n] = o;
                gens[n] = gen;
                live[n] = slot;
                n += 1;
            },
        }
    }
    if (n == 0 and plain_riders.len == 0) return;

    var depth: u32 = 1;
    var total_planned_rows: u32 = @intCast(plain_riders.len);
    for (opens[0..n], 0..) |*o, i| {
        depth = @max(depth, o.chain.m);
        total_planned_rows +|= 1 + o.chain.m;
        chains[i] = o.chain;
        o.chain = .{
            .plan = chains[i].plan,
            .off0 = 0,
            .t1 = 0,
            .t1_arr = .{ .ctx = null },
            .drafts = &.{},
            .draft_arrs = undefined,
            .n_drafted = 0,
            .conf_arrs = null,
            .n_conf = 0,
            .q_probs = null,
            .n_qp = 0,
            .h_chain = null,
            .m = 0,
        };
        n_chain = i + 1;
    }

    // Grouped prompt-lookup copy-drafting: fill matching slots directly from prompt/output
    // history at 0 MTP head cost, leaving only non-lookup slots for the batched MTP head.
    var any_lookup = false;
    if (n > 0) {
        const row_cap: u32 = if (sched.rowCap(&cost_xfm.config)) |rc| @intCast(rc) else 16;
        var extra_slack: u32 = row_cap -| total_planned_rows;
        for (0..n) |i| {
            const max_w = groupLookupDraftMax(cost_xfm, gens[i], chains[i].m, n, plain_riders.len, extra_slack);
            if (max_w == 0) continue;
            const lc_opt = mtp_round.mtpGroupLookupChain(gens[i], live[i].allocator, chains[i].plan, chains[i].t1, max_w) catch |e| return failRows(live[0..n], e);
            if (lc_opt) |lc| {
                const extra_used = lc.m -| chains[i].m;
                extra_slack -|= extra_used;
                chains[i].deinit(live[i].allocator);
                chains[i] = lc;
                depth = @max(depth, lc.m);
                any_lookup = true;
            }
        }

        const chain_lap = mtp_policy.SubLap.start(mtp_policy.mtpTraceOn(), live[0].io);
        {
            const draft_n: u16 = @intCast(@min(n, std.math.maxInt(u16)));
            const prev_draft_pp = mlx.engine.setPassPhase(.{
                .kind = .mtp_draft,
                .active_slots = draft_n,
                .total_rows = draft_n,
            });
            defer _ = mlx.engine.setPassPhase(prev_draft_pp);
            mtp_round.mtpChainBuildBatched(gens[0..n], chains[0..n], 0, depth) catch |e| return failRows(live[0..n], e);
            // Dispatched before the verify build so the chain's GPU time covers the build.
            mtp_round.mtpChainDispatchBatched(chains[0..n]) catch |e| return failRows(live[0..n], e);
            // Overlap SSD PLE row pre-warming for already-known tokens (`t1` + lookup drafts + plain riders)
            // behind the in-flight GPU `mtp_draft` pass.
            {
                var warm_ctxs: [MAX_BATCH_GROUP]*trunk.ForwardCtx = undefined;
                var warm_tok_buf: [MAX_BATCH_GROUP][17]u32 = undefined;
                var warm_toks: [MAX_BATCH_GROUP][]const u32 = undefined;
                var wn: usize = 0;
                for (0..n) |wi| {
                    if (wn >= MAX_BATCH_GROUP) break;
                    warm_ctxs[wn] = &gens[wi].ctx;
                    warm_tok_buf[wn][0] = chains[wi].t1;
                    var tlen: usize = 1;
                    if (chains[wi].lookup and chains[wi].m > 0) {
                        const take = @min(@as(usize, chains[wi].m), @min(chains[wi].drafts.len, warm_tok_buf[wn].len - 1));
                        @memcpy(warm_tok_buf[wn][1..][0..take], chains[wi].drafts[0..take]);
                        tlen += take;
                    }
                    warm_toks[wn] = warm_tok_buf[wn][0..tlen];
                    wn += 1;
                }
                for (plain_riders) |pslot| {
                    if (wn >= MAX_BATCH_GROUP) break;
                    const pgen = pslot.decodeState() orelse continue;
                    warm_ctxs[wn] = &pgen.ctx;
                    warm_tok_buf[wn][0] = pgen.next_token_id;
                    warm_toks[wn] = warm_tok_buf[wn][0..1];
                    wn += 1;
                }
                if (wn > 0) arch_handle.warmDraftTokens(cost_xfm, warm_ctxs[0..wn], warm_toks[0..wn]);
            }
        }
        if (chain_lap.read()) |chain_ns| {
            for (gens[0..n]) |gen| mtp_policy.mtpTraceSub(gen, .chain, chain_ns);
        }
    }

    const taken = n;
    n = 0;
    n_chain = 0;
    var states: [MAX_BATCH_GROUP]mtp_round.MtpRoundState = undefined;
    var vgens: [MAX_BATCH_GROUP]*generate_mod.Generator = undefined;
    var vlive: [MAX_BATCH_GROUP]*Slot = undefined;
    var vn: usize = 0;
    defer for (states[0..vn], vlive[0..vn]) |*st, slot| {
        st.deinit(slot.allocator);
    };
    for (0..taken) |i| {
        opens[i].chain = chains[i];
        states[vn] = mtp_round.mtpRoundContinue(gens[i], live[i].allocator, opens[i]) catch |e| {
            failRows(&.{live[i]}, e);
            continue;
        };
        vgens[vn] = gens[i];
        vlive[vn] = live[i];
        vn += 1;
    }
    for (plain_riders) |slot| {
        const gen = slot.decodeState().?;
        if (try loopGuardTick(sch, slot, gen)) continue;
        if (try gen.checkStop()) {
            publishMtpResult(sch, slot, gen, null);
            continue;
        }
        states[vn] = mtp_round.mtpPlainRiderInit(gen) catch |e| {
            failRows(&.{slot}, e);
            continue;
        };
        vgens[vn] = gen;
        vlive[vn] = slot;
        vn += 1;
    }
    if (vn == 0) return;

    var tok0: [MAX_BATCH_GROUP]u32 = undefined;
    for (vlive[0..vn], 0..) |s, i| tok0[i] = s.completion_tokens;
    var verify_ran = false;
    defer if (verify_ran) {
        var delta: u64 = 0;
        for (vlive[0..vn], 0..) |s, i| delta +|= s.completion_tokens -| tok0[i];
        // Scale by effective accepted tokens (floored at `vn`) for parity with `runSingleDecodeTickInner`.
        scheduler_mod.noteForwardWeightBytes(sch, vlive[0].model, @max(delta, @as(u64, vn)));
    };
    sch.noteJoinedForward(vn);
    for (vgens[0..vn], vlive[0..vn]) |gen, slot| {
        gen.ctx.enable_thinking = slot.enable_thinking;
    }
    var sts: [MAX_BATCH_GROUP]*mtp_round.MtpRoundState = undefined;
    var v_total: usize = 0;
    var v_verify: usize = 0;
    var has_plain_rider = false;
    var has_spec_row = false;
    for (states[0..vn], 0..) |*st, i| {
        sts[i] = st;
        v_total += st.verify_len;
        if (st.plain_rider) {
            has_plain_rider = true;
        } else {
            has_spec_row = true;
            v_verify += st.verify_len;
        }
    }
    {
        const verify_kind: mlx.engine.PassPhase.Kind = if (has_spec_row and has_plain_rider)
            .decode_verify_mixed
        else if (has_spec_row)
            .mtp_verify
        else
            .decode;
        const prev_v_pp = mlx.engine.setPassPhase(.{
            .kind = verify_kind,
            .active_slots = @intCast(@min(vn, std.math.maxInt(u16))),
            .total_rows = @intCast(@min(v_total, std.math.maxInt(u16))),
            .verify_rows = @intCast(@min(v_verify, std.math.maxInt(u16))),
        });
        defer _ = mlx.engine.setPassPhase(prev_v_pp);
        if (mtp_round.mtpGroupVerify(vgens[0..vn], sts[0..vn])) |_| {
            verify_ran = true;
            mtp_round.mtpGroupAccept(vgens[0..vn], sts[0..vn]) catch |e| return failRows(vlive[0..vn], e);
        } else |e| return failRows(vlive[0..vn], e);
    }
    var skip_observe = any_lookup;
    for (states[0..vn], vgens[0..vn]) |st, gen| {
        if (!st.plain_rider and gen.mtp_lookup.after_lookup) skip_observe = true;
    }
    for (states[0..vn], vgens[0..vn], vlive[0..vn]) |*st, gen, slot| {
        if (slot.state == .errored) continue;
        if (st.plain_rider) {
            mtpPlainRiderFinishPublish(sch, slot, gen, st);
        } else {
            mtpFinishPublish(sch, slot, gen, st);
        }
    }
    if (skip_observe) {
        for (vlive[0..vn], states[0..vn]) |slot, st| {
            if (slot.exec_phase == .decoding) {
                slot.exec_phase.decoding.planner_price_transition = false;
                if (st.plain_rider) slot.exec_phase.decoding.planner_plain_transition = false;
            }
            slot.clearEpochMoved();
        }
    } else {
        observeGroupRound(vlive[0..vn], states[0..vn], group.len + plain_riders.len, &tick_sw, head_calls_before);
    }
}

/// A group step that failed fails every row in it, settles/logs any Cooler detail, and unwinds
/// open Cooler tick state so the next tick is never poisoned.
pub fn failRows(rows: []const *Slot, err: anyerror) void {
    scheduler_mod.failTick(rows, err, "[mtp-group]");
}

/// Every MTP slot that reaches here is Flash-Next (`slotMtpGroupable` needs its GDN trunk) or MiMo
/// (`slotMimoMtpCrowdable`), and both keep each round solo: a MiMo verify holds each row's decode arithmetic only
/// in its own forward, and Flash-Next verify rows are expert bytes, so a batched verify measured no better.
pub fn runMtpGroups(sch: *Scheduler, slots: []*Slot) void {
    for (slots) |slot| scheduler_mod.tickUnit((&slot)[0..1], runSingleDecodeTick(sch, slot), "[mtp] a row");
}

fn groupCostSampleComplete(expected: usize, retained: []const u32, published: []const bool) bool {
    if (expected < 1 or expected > group_cost_mod.MAX_GROUP_ROWS or retained.len != expected or published.len != expected) return false;
    for (retained, published) |count, complete| if (count == 0 or !complete) return false;
    return true;
}

fn cacheCostFormat(config: trunk.KVQuantConfig) u64 {
    return (@as(u64, config.group_size) << 16) | (@as(u64, config.bits) << 8) | @backingInt(config.scheme);
}

/// Returns whether any active arch KV-offload runtime flagged the just-finished decode round
/// as a cold-warmup P0-miss outlier (so `observeGroupRound` skips folding that outlier wall
/// time into `mtp_group_cost`). Zero-cost nullable pointer check when offload is inactive.
fn consumeKvOffloadColdRound(s: *arch_state.State) bool {
    var cold = false;
    inline for (std.enums.values(registry.Tag)) |t| {
        const field = &@field(s, @tagName(t));
        const F = @TypeOf(field.*);
        if (comptime F != void and @hasField(F, "kv_offload")) {
            if (field.kv_offload) |rt| {
                if (comptime @hasDecl(@TypeOf(rt.*), "consumeColdRoundFlag")) {
                    if (rt.consumeColdRoundFlag()) cold = true;
                }
            }
        }
    }
    return cold;
}

/// One wall for the group grid: from the tick's first round-begin to its last publish.
/// Both group sites hand their tick stopwatch here rather than starting one of their own.
fn observeGroupRound(live: []*Slot, states: []const mtp_round.MtpRoundState, expected: usize, tick_sw: *io_util.Stopwatch, head_calls_before: u64) void {
    const xfm = arch_handle.trunk(live[0].model.handle orelse return);
    const offload_cold = consumeKvOffloadColdRound(&xfm.arch_state);
    if (live.len > group_cost_mod.MAX_GROUP_ROWS) return;
    var price_transition = false;
    for (live, states) |slot, st| {
        const epoch_moved = slot.epochMoved();
        const price_tr = if (slot.decodingPhase()) |d| d.planner_price_transition else false;
        const plain_tr = if (st.plain_rider) (if (slot.decodingPhase()) |d| d.planner_plain_transition else false) else false;
        price_transition = price_transition or price_tr or plain_tr or epoch_moved;
    }
    defer {
        for (live, states) |slot, st| {
            if (slot.exec_phase == .decoding) {
                slot.exec_phase.decoding.planner_price_transition = false;
                if (st.plain_rider) slot.exec_phase.decoding.planner_plain_transition = false;
            }
            slot.clearEpochMoved();
        }
    }
    var emitted: [group_cost_mod.MAX_GROUP_ROWS]u32 = undefined;
    var published: [group_cost_mod.MAX_GROUP_ROWS]bool = undefined;
    for (live, states, 0..) |slot, st, i| {
        emitted[i] = st.retained;
        published[i] = slot.state == .decoding and !slot.cancelled.load(.acquire);
    }
    if (!groupCostSampleComplete(expected, emitted[0..live.len], published[0..live.len])) return;
    if (price_transition or offload_cold) return;
    var key = group_cost_mod.GroupShape{
        .n = @intCast(live.len),
        .kv_format = cacheCostFormat(live[0].cache.config),
        .head_format = if (arch_state.headCache(&xfm.arch_state)) |head| cacheCostFormat(head.config) else 0,
        .attention = xfm.spec.cost_trace.attention,
        .moe = xfm.spec.cost_trace.moe,
        .head_calls = @intCast(@min(std.math.maxInt(u16), moe_gqmv.mtp_head_row_dispatches -% head_calls_before)),
    };
    var probe_rows: [group_cost_mod.MAX_GROUP_ROWS]*Slot = undefined;
    var probe_n: usize = 0;
    for (live, states, 0..) |slot, st, i| {
        if (st.plain_rider) {
            const mode = group_cost_mod.GroupShape.samplingMode(false, false, false, !sampler.isGreedyTemperature(slot.decodeState().?.sampling.temperature));
            key.rows[i] = group_cost_mod.GroupShape.row(0, 0, 0, @intCast(xfm.spec.round_cost.bucketOf(@intCast(st.moe_seq_offset_snap))), 0, 0, mode);
            continue;
        }
        probe_rows[probe_n] = slot;
        probe_n += 1;
        const chain = st.chain;
        if (chain.lookup) return;
        if (chain.m > round_cost_mod.MAX_WIDTH or chain.n_drafted > round_cost_mod.MAX_WIDTH or chain.head_input_rows > round_cost_mod.MAX_WIDTH + 2) return;
        const mode = group_cost_mod.GroupShape.samplingMode(slot.decodeState().?.mtp.?.canRerankDrafts(), chain.conf_arrs != null, chain.q_probs != null, !sampler.isGreedyTemperature(slot.decodeState().?.sampling.temperature));
        key.rows[i] = group_cost_mod.GroupShape.row(@intCast(chain.m), @intCast(chain.n_drafted), @intCast(@min(chain.plan.m_lo, chain.n_drafted)), @intCast(xfm.spec.round_cost.bucketOf(@intCast(st.moe_seq_offset_snap))), @intCast(xfm.spec.round_cost.bucketOf(@intCast(chain.off0))), @intCast(chain.head_input_rows), mode);
        key.padding += @intCast(st.verify_len - (1 + chain.m));
    }
    const ms = @as(f32, @floatFromInt(tick_sw.read())) / @as(f32, std.time.ns_per_ms);
    // An all-plain round is a plain tick of its row count: fold it into the row-count-only table an unpriced
    // burst prices its group-size calibration from (#1662).
    if (probe_n == 0) _ = xfm.spec.group_size_cost.observe(live.len, ms, xfm.spec.mtp_group_cost.shape_seq);
    recordRound(&xfm.spec.mtp_group_cost, key, ms, emitted[0..live.len], probe_rows[0..probe_n]);
    // The model's pool takes every grouped round (warm-up requests excluded), so a request the planner takes over
    // starts from what the model measured.
    const pool = &xfm.spec.mtp_pooled_acceptance;
    for (live, states) |slot, st| {
        if (st.plain_rider or slot.decodeState().?.completion_tokens == 0) continue;
        // `retained` includes the anchor token; only the `m` verified drafts count as observed trials.
        pool.observe(st.chain.m, st.retained -| 1);
    }
}

/// Folds a round's measured wall into the cost table. A probe counts here, where its sample is recorded: a round the
/// table did not take leaves each of its rows the probe.
fn recordRound(table: *group_cost_mod.Table, key: group_cost_mod.GroupShape, ms: f32, emitted: []const u32, rows: []const *Slot) void {
    const verdict = table.observeShape(key, ms, emitted, .round);
    if (verdict != .folded and verdict != .reseeded) return;
    for (rows) |slot| mtp_policy.mtpPlannerProbeRecorded(slot.decodeState().?);
}

/// One verify forward for a whole group: ragged rows ride the row-axis form, equal-lane
/// trunks the merged padded forward, one row a solo round.
/// Finish one row's round and publish it; a failed finish errors the slot instead.
fn mtpFinishPublish(sch: *Scheduler, slot: *Slot, gen: *Generator, st: *mtp_round.MtpRoundState) void {
    const r = mtp_round.mtpRoundFinish(gen, slot.allocator, st) catch |e| {
        failRows(&.{slot}, e);
        return;
    };
    publishMtpResult(sch, slot, gen, r);
}

fn mtpPlainRiderFinishPublish(sch: *Scheduler, slot: *Slot, gen: *Generator, st: *mtp_round.MtpRoundState) void {
    const r = mtp_round.mtpPlainRiderFinish(gen, slot.allocator, st) catch |e| {
        failRows(&.{slot}, e);
        return;
    };
    publishMtpResult(sch, slot, gen, r);
}

fn publishMtpResult(sch: *Scheduler, slot: *Slot, gen: *Generator, result: ?Generator.DrafterStepResult) void {
    defer if (result) |r| slot.allocator.free(r.tokens);
    publishSpeculativeResult(sch, slot, gen, result);
}

test "loopStopReason: a VARIED-phrasing restatement loop is cut at the near-repeat tier" {
    // The agent-traffic shape (2026-08-04): the same intent restated forever in
    // slightly different words. No exact cycle exists, so tiers 1 and 2 are
    // blind and this ran to max_tokens.
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(testing.allocator);
    const phrasings = [_][]const u32{
        &[_]u32{ 40, 41, 42, 43, 44, 45, 46 },
        &[_]u32{ 40, 41, 42, 43, 44, 46 },
        &[_]u32{ 40, 41, 42, 43, 44, 45, 47, 48, 46 },
        &[_]u32{ 49, 40, 41, 42, 43, 44, 45, 46 },
        &[_]u32{ 40, 41, 42, 43, 44, 45, 50, 46 },
    };
    var i: usize = 0;
    while (ids.items.len < degenerate.near_repeat_min_span + 32) : (i += 1) {
        try ids.appendSlice(testing.allocator, phrasings[i % phrasings.len]);
    }
    const reason = loopStopReason(ids.items) orelse return error.TestExpectedLoopCut;
    try testing.expectEqualStrings("stop", reason);

    // A long answer that keeps introducing new material is untouched, however
    // repetitive its scaffolding.
    var healthy = std.ArrayList(u32).empty;
    defer healthy.deinit(testing.allocator);
    var line: u32 = 0;
    while (healthy.items.len < degenerate.near_repeat_window + 32) : (line += 1) {
        try healthy.appendSlice(testing.allocator, &[_]u32{ 10, 11, 12 });
        try healthy.append(testing.allocator, 1000 + line);
        try healthy.appendSlice(testing.allocator, &[_]u32{ 13, 14 });
    }
    try testing.expect(loopStopReason(healthy.items) == null);
}

test "a planner tick's line is info when the choice it logged last changed or a head primes, debug for a probe and the tick that returns from one, and nothing when no width moved" {
    const t = std.testing;
    // prime, probe, the chosen widths differ from the last info line's, any width moved since the last tick.
    try t.expectEqual(@as(?log.Level, .info), plannerLineLevel(false, false, true, true));
    try t.expectEqual(@as(?log.Level, .info), plannerLineLevel(false, false, true, false));
    // A standing-choice prime (probe=false) stays info; a probe-triggered prime from plain decode stays debug
    // so it neither logs info nor overwrites planner_logged_width.
    try t.expectEqual(@as(?log.Level, .info), plannerLineLevel(true, false, false, false));
    try t.expectEqual(@as(?log.Level, .info), plannerLineLevel(true, false, true, true));
    try t.expectEqual(@as(?log.Level, .debug), plannerLineLevel(true, true, true, true));
    try t.expectEqual(@as(?log.Level, .debug), plannerLineLevel(true, true, false, true));
    try t.expectEqual(@as(?log.Level, .debug), plannerLineLevel(false, true, true, true));
    // The tick after a probe goes back to the widths the last info line named.
    try t.expectEqual(@as(?log.Level, .debug), plannerLineLevel(false, false, false, true));
    try t.expectEqual(@as(?log.Level, null), plannerLineLevel(false, false, false, false));
}

test "only the models with per-slot head state are admitted to the MTP slot groups, whose rounds run solo" {
    var t: trunk.Trunk = undefined;
    t.arch_state = .{};
    t.moe_layers = &.{};
    t.expert_stream = null;
    for ([_][]const u8{ "qwen4_exp", "mimo_v2", "glm5_next", "deepseek_v41", "qwen3_moe", "" }) |model_type| {
        t.config = .{ .model_type = model_type, .full_attention_interval = 4 };
        const admitted = sched.modelBatches(&t);
        const per_slot_head = std.mem.eql(u8, model_type, "qwen4_exp") or std.mem.eql(u8, model_type, "mimo_v2");
        try testing.expectEqual(per_slot_head and registry.ofModelType(model_type) != null, admitted);
    }
}

test "a fired thinking bound keeps an MTP slot speculating and the answer in MTP ticks" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    var t: trunk.Trunk = undefined;
    var forced = [_]u32{7};
    var tb = decode_constraints.ThinkBound{ .budget = 4, .opener_id = null, .closer_id = 7, .forced = &forced, .in_think = true, .fired = true };
    var gen: Generator = undefined;
    gen.sampling = .{ .think_bound = &tb };
    gen.think_closed_by_loop = false;
    gen.mtp = MtpHeadRef.of("qwen4", &t);
    gen.drafter_on = false;
    gen.dflash = null;
    // What commitThoughtClose leaves behind after a head resumed.
    gen.spec_disabled_runtime = false;
    gen.spec_disable_reason = .none;
    try testing.expect(!thinkBoundForcesPlain(&gen));
    try testing.expectEqual(SpecParadigm.autoregressive_mtp, specParadigm(true, gen.mtp != null, gen.drafter_on, false, false));
    // A head that may not resume leaves `.think_bound`: plain, as before.
    gen.spec_disable_reason = .think_bound;
    try testing.expect(thinkBoundForcesPlain(&gen));
    // DFlash2 carries no MTP head: a fired bound still decodes it plain.
    gen.mtp = null;
    gen.drafter_on = false;
    gen.spec_disable_reason = .none;
    try testing.expect(thinkBoundForcesPlain(&gen));
    gen.think_closed_by_loop = true;
    tb.fired = false;
    try testing.expect(thinkBoundForcesPlain(&gen));
}

test "an MTP round never accepts past the position serial decode closes the thought at" {
    // Serial decode fires when the thought holds `budget` tokens; a round emits t1 plus its accepted drafts.
    for ([_]u32{ 1, 2, 3, 9, 48 }) |budget| {
        for ([_]u32{ 0, 1, 2, 3, 5, 8 }) |accept_every| {
            var tb = decode_constraints.ThinkBound{ .budget = budget, .opener_id = null, .closer_id = 99, .forced = &.{99}, .in_think = true };
            var emitted: u32 = 0;
            var rounds: u32 = 0;
            while (!tb.due()) : (rounds += 1) {
                const room = tb.room().?;
                const drafts: u32 = mtp_plan.mtpDraftCapForRoom(room) orelse 0;
                const accepted = @min(drafts, accept_every);
                emitted += 1 + accepted;
                tb.count = emitted;
                try testing.expect(emitted <= budget);
            }
            try testing.expectEqual(budget, emitted);
        }
    }
    var tb = decode_constraints.ThinkBound{ .budget = 5, .opener_id = null, .closer_id = 9, .forced = &.{9}, .in_think = true, .count = 4 };
    try testing.expectEqual(@as(?u32, 1), tb.room());
    try testing.expectEqual(@as(?u32, null), mtp_plan.mtpDraftCapForRoom(1));
    try testing.expectEqual(@as(?u32, 3), mtp_plan.mtpDraftCapForRoom(4));
    tb.fired = true;
    try testing.expectEqual(@as(?u32, null), tb.room());
    tb.fired = false;
    tb.in_think = false;
    try testing.expectEqual(@as(?u32, null), tb.room());
}

test "the last thought token before the bound runs serial, wider rooms cap the drafts" {
    var tb = decode_constraints.ThinkBound{ .budget = 5, .opener_id = null, .closer_id = 9, .forced = &.{9}, .in_think = true, .count = 4 };
    var gen: Generator = undefined;
    gen.sampling = .{ .think_bound = &tb };
    gen.mtp_group_cap = 0;
    gen.mtp_serial_left = 0;
    capMtpRoundToThinkBound(&gen);
    try testing.expectEqual(@as(u32, 1), gen.mtp_serial_left);
    try testing.expectEqual(@as(u32, 0), gen.mtp_group_cap);
    gen.mtp_serial_left = 0;
    tb.count = 1;
    capMtpRoundToThinkBound(&gen);
    try testing.expectEqual(@as(u32, 3), gen.mtp_group_cap);
    try testing.expectEqual(@as(u32, 0), gen.mtp_serial_left);
    gen.sampling = .{};
    gen.mtp_group_cap = 0;
    capMtpRoundToThinkBound(&gen);
    try testing.expectEqual(@as(u32, 0), gen.mtp_group_cap);
}

test "a group's row cap and the thought room both bound a round's drafts" {
    var tb = decode_constraints.ThinkBound{ .budget = 12, .opener_id = null, .closer_id = 9, .forced = &.{9}, .in_think = true, .count = 1 };
    var gen: Generator = undefined;
    gen.sampling = .{ .think_bound = &tb };
    // Room 11 leaves the group's row cap of 3 in force.
    gen.mtp_group_cap = 3;
    gen.mtp_serial_left = 0;
    capMtpRoundToThinkBound(&gen);
    try testing.expectEqual(@as(u32, 3), gen.mtp_group_cap);
    // Room 4 caps below the row cap of 6.
    gen.mtp_group_cap = 6;
    tb.count = 8;
    capMtpRoundToThinkBound(&gen);
    try testing.expectEqual(@as(u32, 3), gen.mtp_group_cap);
    try testing.expectEqual(@as(u32, 0), gen.mtp_serial_left);
}

test "a planner row never gets more drafts than its thought room" {
    var tb = decode_constraints.ThinkBound{ .budget = 20, .opener_id = null, .closer_id = 9, .forced = &.{9}, .in_think = true, .count = 0 };
    var gen: Generator = undefined;
    gen.mtp_depth = 4;
    gen.mtp_depth_current = 4;
    gen.max_tokens = 1000;
    gen.completion_tokens = 10;
    gen.sampling = .{};
    try testing.expectEqual(@as(u32, 4), plannerRowCap(&gen));
    gen.sampling = .{ .think_bound = &tb };
    try testing.expectEqual(@as(u32, 4), plannerRowCap(&gen));
    tb.count = 17;
    try testing.expectEqual(@as(u32, 2), plannerRowCap(&gen));
    // Room 1: the slot takes a plain row.
    tb.count = 19;
    try testing.expectEqual(@as(u32, 0), plannerRowCap(&gen));
    // A bound that already fired no longer limits the answer.
    tb.fired = true;
    try testing.expectEqual(@as(u32, 4), plannerRowCap(&gen));
}

test "a plain batched tick checks the thinking budget before its rows forward" {
    // A thought past its budget with no room left to close it: the bound fires, the slot decodes on.
    const forced = [_]u32{ 9, 7 };
    var tb = decode_constraints.ThinkBound{ .budget = 2, .opener_id = 5, .closer_id = 7, .forced = &forced, .in_think = false };
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(testing.allocator);
    try ids.appendSlice(testing.allocator, &.{ 5, 11, 12, 13 });
    var gen: Generator = undefined;
    gen.generated_ids = ids;
    gen.loop_guard_start = 0;
    gen.sampling = .{ .think_bound = &tb };
    gen.completion_tokens = 4;
    gen.max_tokens = 4;
    gen.pending = null;
    gen.step = 0;
    gen.next_token_id = 9;
    gen.eos_token_ids = &.{2};
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, scheduler_mod.testSlotModel());
    slot.bindCtxForTest();
    _ = slot.installDecodeState(gen);
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var active = [_]*Slot{&slot};
    var live: [1]*Slot = undefined;
    try testing.expectEqual(@as(usize, 1), try batchedTickRows(&sch, &active, &live));
    try testing.expect(tb.fired);
}

test "group cost geometry rejects partial rounds and keeps complete cache formats" {
    try testing.expect(groupCostSampleComplete(2, &.{ 1, 3 }, &.{ true, true }));
    try testing.expect(!groupCostSampleComplete(3, &.{ 1, 3 }, &.{ true, true }));
    try testing.expect(!groupCostSampleComplete(2, &.{ 1, 0 }, &.{ true, true }));
    try testing.expect(!groupCostSampleComplete(2, &.{ 1, 3 }, &.{ true, false }));
    const a = trunk.KVQuantConfig.affine(8);
    var b = a;
    b.group_size = 128;
    try testing.expect(cacheCostFormat(a) != cacheCostFormat(b));
    try testing.expect(cacheCostFormat(a) != cacheCostFormat(trunk.KVQuantConfig.affine(4)));
    try testing.expect(cacheCostFormat(a) != cacheCostFormat(trunk.KVQuantConfig.affine(6)));
    try testing.expect(cacheCostFormat(trunk.KVQuantConfig.affine(4)) != cacheCostFormat(trunk.KVQuantConfig.affine(6)));
}

test "scheduler prices each shared execution once and preserves row sampling geometry" {
    var xfm: Trunk = undefined;
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    var model: LoadedModel = undefined;
    model.handle = arch_handle.fixtureHandle(&xfm);
    var a = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    a.bindCtxForTest();
    var b = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    b.bindCtxForTest();
    a.model = &model;
    b.model = &model;
    const slots = [_]*Slot{ &a, &b };
    var geometry = group_cost_mod.GroupShape{ .n = 2, .kv_format = 8, .head_format = 8 };
    geometry.rows[0] = group_cost_mod.GroupShape.row(1, 1, 1, 2, 1, 3, 1);
    geometry.rows[1] = group_cost_mod.GroupShape.row(1, 1, 1, 5, 2, 2, 9);
    var prices = PlannerPrices{ .slots = &slots, .geometry = geometry };
    const speculative = prices.keyFor(&slots, &.{ 2, 4 });
    const swapped = prices.keyFor(&.{ &b, &a }, &.{ 4, 2 });
    try testing.expectEqual(speculative, swapped);
    for (0..3) |_| _ = xfm.spec.mtp_group_cost.observeShape(speculative, 30, &.{ 2, 4 }, .round);
    try testing.expectEqual(@as(f32, 30), prices.price(&.{ 2, 4 }).?.ms);
    const plain_a = prices.keyFor(&.{&a}, &.{0});
    const spec_b = prices.keyFor(&.{&b}, &.{4});
    for (0..3) |_| {
        _ = xfm.spec.mtp_group_cost.observeShape(plain_a, 10, &.{1}, .round);
        _ = xfm.spec.mtp_group_cost.observeShape(spec_b, 25, &.{4}, .round);
    }
    try testing.expectEqual(@as(f32, 35), prices.price(&.{ 0, 4 }).?.ms);
    try testing.expect(prices.price(&.{ 4, 0 }) == null);
    const plain_b = prices.keyFor(&.{&b}, &.{0});
    try testing.expectEqual(@as(u8, 8), group_cost_mod.GroupShape.part(plain_b.rows[0], 48));
    try testing.expectEqual(@as(u8, 5), group_cost_mod.GroupShape.part(plain_b.rows[0], 24));
    try testing.expectEqual(@as(u8, 0), group_cost_mod.GroupShape.part(plain_b.rows[0], 40));
    try testing.expectEqual(@as(u64, 0), plain_b.head_format);
}

test "planner pools recurring head histories without mixing the cold first history" {
    var xfm: Trunk = undefined;
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    var model: LoadedModel = undefined;
    model.handle = arch_handle.fixtureHandle(&xfm);
    var slots_storage: [4]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, &model));
    var slots: [4]*Slot = undefined;
    for (&slots_storage, 0..) |*slot, i| {
        slot.bindCtxForTest();
        slot.model = &model;
        slots[i] = slot;
    }
    var geometry = group_cost_mod.GroupShape{ .n = 4, .kv_format = 8, .head_format = 8 };
    @memset(geometry.rows[0..4], group_cost_mod.GroupShape.row(2, 2, 2, 2, 1, 4, 1));
    var prices = PlannerPrices{ .slots = &slots, .geometry = geometry };

    var cold = geometry;
    cold.rows[0] = group_cost_mod.GroupShape.row(2, 2, 2, 2, 1, 1, 1);
    _ = xfm.spec.mtp_group_cost.observeShape(cold, 180, &.{ 2, 2, 2, 2 }, .round);
    var h2 = geometry;
    h2.rows[0] = group_cost_mod.GroupShape.row(2, 2, 2, 2, 1, 2, 1);
    _ = xfm.spec.mtp_group_cost.observeShape(h2, 74, &.{ 2, 3, 3, 2 }, .round);
    const probe_seed = prices.sample(&slots, &.{ 2, 2, 2, 2 }, .any).?;
    try testing.expectEqual(@as(u32, 1), probe_seed.samples);
    try testing.expectEqual(@as(f32, 74), probe_seed.ms);
    var h3 = geometry;
    h3.rows[1] = group_cost_mod.GroupShape.row(2, 2, 2, 1, 1, 3, 1);
    _ = xfm.spec.mtp_group_cost.observeShape(h3, 76, &.{ 3, 2, 3, 2 }, .round);
    var other_head_kv = geometry;
    other_head_kv.rows[1] = group_cost_mod.GroupShape.row(2, 2, 2, 2, 2, 3, 1);
    _ = xfm.spec.mtp_group_cost.observeShape(other_head_kv, 20, &.{ 3, 3, 3, 3 }, .round);
    var other_mode = geometry;
    other_mode.rows[1] = group_cost_mod.GroupShape.row(2, 2, 2, 2, 1, 3, 9);
    _ = xfm.spec.mtp_group_cost.observeShape(other_mode, 20, &.{ 3, 3, 3, 3 }, .round);
    try testing.expect(prices.price(&.{ 2, 2, 2, 2 }) == null);

    var h4 = geometry;
    h4.rows[2] = group_cost_mod.GroupShape.row(2, 2, 2, 2, 0, 2, 1);
    _ = xfm.spec.mtp_group_cost.observeShape(h4, 78, &.{ 3, 3, 2, 2 }, .round);
    const pooled = prices.price(&.{ 2, 2, 2, 2 }).?;
    try testing.expectEqual(@as(u32, 3), pooled.samples);
    try testing.expect(pooled.ms >= 74 and pooled.ms <= 78);
    try testing.expect(pooled.variance > 0);

    const plain = prices.keyFor(&slots, &.{ 0, 0, 0, 0 });
    for (0..3) |_| _ = xfm.spec.mtp_group_cost.observeShape(plain, 37, &.{ 1, 1, 1, 1 }, .round);
    var histories: [4]Planner.History = @splat(.{});
    var rows: [4]Planner.Row = undefined;
    for (&histories, 0..) |*history, i| {
        for (0..3) |_| history.observe(2, 2);
        rows[i] = .{ .history = history, .latency_ms = sched_policy.STALL_CEILING_MS };
    }
    const decision = Planner.choose(&rows, &prices);
    try testing.expectEqualSlices(u8, &.{ 2, 2, 2, 2 }, decision.widths[0..4]);
}

test "mean cost pooling retains differences between histories and both worst-case bounds" {
    var xfm: Trunk = undefined;
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    var model: LoadedModel = undefined;
    model.handle = arch_handle.fixtureHandle(&xfm);
    var storage: [2]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, &model));
    var slots: [2]*Slot = undefined;
    for (&storage, 0..) |*slot, i| {
        slot.bindCtxForTest();
        slot.model = &model;
        slots[i] = slot;
    }
    var geometry = group_cost_mod.GroupShape{ .n = 2 };
    @memset(geometry.rows[0..2], group_cost_mod.GroupShape.row(2, 2, 2, 4, 4, 4, 1));
    var prices = PlannerPrices{ .slots = &slots, .geometry = geometry };
    var a = geometry;
    var b = geometry;
    a.rows[0] = group_cost_mod.GroupShape.row(2, 2, 2, 4, 4, 2, 1);
    b.rows[0] = group_cost_mod.GroupShape.row(2, 2, 2, 4, 4, 3, 1);
    for (0..20) |_| {
        _ = xfm.spec.mtp_group_cost.observeShape(a, 64, &.{ 3, 3 }, .round);
        _ = xfm.spec.mtp_group_cost.observeShape(b, 80, &.{ 3, 3 }, .round);
    }
    const pooled = prices.price(&.{ 2, 2 }).?;
    try testing.expectApproxEqAbs(@as(f32, 88), pooled.mean_upper_ms.?, 0.001);
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    a = geometry;
    b = geometry;
    b.head_calls = 2;
    xfm.spec.mtp_group_cost.shapes[0] = .{ .shape = a, .cell = .{ .ms = 60, .n = 100 }, .variance = 225, .mean_weight_sq = 1.0 / 19.0 };
    xfm.spec.mtp_group_cost.shapes[1] = .{ .shape = b, .cell = .{ .ms = 75, .n = 3 }, .variance = 9, .mean_weight_sq = 1.0 / 3.0 };
    const exact = prices.price(&.{ 2, 2 }).?;
    try testing.expectApproxEqAbs(@as(f32, 90), exact.ms + 2 * @sqrt(exact.variance), 0.001);
    try testing.expectApproxEqAbs(@as(f32, 75) + 2 * @sqrt(@as(f32, 3)), exact.mean_upper_ms.?, 0.001);
    a = prices.keyFor(&slots, &.{ 0, 0 });
    b = a;
    b.head_calls = 2;
    xfm.spec.mtp_group_cost.shapes[0] = .{ .shape = a, .cell = .{ .ms = 40, .n = 100 }, .variance = 25, .mean_weight_sq = 1.0 / 19.0 };
    xfm.spec.mtp_group_cost.shapes[1] = .{ .shape = b, .cell = .{ .ms = 35, .n = 3 }, .variance = 1, .mean_weight_sq = 1.0 / 3.0 };
    const plain = prices.price(&.{ 0, 0 }).?;
    try testing.expectApproxEqAbs(@as(f32, 35) - 2 * @sqrt(@as(f32, 1.0 / 3.0)), plain.mean_lower_ms.?, 0.001);
}

test "cold grouped depths one and two use a bounded two-tick bootstrap and wider depths scale above plain" {
    var prices: PlannerPrices = undefined;
    prices.slots = &.{};
    const plain = Planner.Price{ .ms = 40, .variance = 4, .samples = 10 };
    try testing.expectEqual(@as(f32, 88), prices.probeFallbackEstimate(&.{ 1, 1, 1, 1 }, plain));
    try testing.expectEqual(@as(f32, 88), prices.probeFallbackEstimate(&.{ 2, 2, 2, 2 }, plain));
    // Grouped verify amortizes trunk reads across slots: avg_drafts=4 -> 44 * (1 + 0.5 * 4) = 132 ms (not 330 ms).
    try testing.expectEqual(@as(f32, 132), prices.probeFallbackEstimate(&.{ 4, 4, 4, 4 }, plain));
    // Scaling from {2,2,2,2} (115 ms) to {4,4,2,2} above plain (58 ms): 58 + (115 - 58) * (12/8) = 143.5 ms.
    const plain_c4 = Planner.Price{ .ms = 58, .variance = 0, .samples = 10 };
    const lower = Planner.Price{ .ms = 115, .variance = 0, .samples = 4 };
    try testing.expectApproxEqAbs(@as(f32, 143.5), PlannerPrices.scaledProbeEstimate(lower, &.{ 4, 4, 2, 2 }, &.{ 2, 2, 2, 2 }, plain_c4), 1e-4);
}

/// Slots of one model for a planner pricing test, each with a generator that can probe.
const ProbeRows = struct {
    xfm: Trunk = undefined,
    model: LoadedModel = undefined,
    storage: [8]Slot = undefined,
    slots: [8]*Slot = undefined,

    fn init(self: *ProbeRows) void {
        self.xfm.arch_state = .{};
        self.xfm.spec = .{ .round_cost = .{ .layout = .long } };
        self.model.handle = arch_handle.fixtureHandle(&self.xfm);
        var gen: Generator = undefined;
        gen.mtp_planner_probes = 0;
        gen.mtp_planner_probes_n = 0;
        gen.mtp_planner_probes_kv = 0xff;
        gen.mtp_planner_probe = false;
        gen.mtp_planner_recovering = false;
        gen.mtp_planner_recovery = .{};
        gen.max_tokens = 400;
        gen.completion_tokens = 0;
        for (&self.storage, 0..) |*slot, i| {
            slot.* = Slot.initForTest(std.testing.io, std.testing.allocator, &self.model);
            slot.bindCtxForTest();
            slot.model = &self.model;
            _ = slot.installDecodeState(gen);
            self.slots[i] = slot;
        }
    }

    /// Prices for the first `n` rows, each at head history `history`.
    fn prices(self: *ProbeRows, n: usize, history: u8) PlannerPrices {
        var geometry = group_cost_mod.GroupShape{ .n = @intCast(n), .kv_format = 8, .head_format = 8 };
        @memset(geometry.rows[0..n], group_cost_mod.GroupShape.row(1, 1, 1, 2, 1, history, 1));
        return .{ .slots = self.slots[0..n], .geometry = geometry };
    }

    fn measure(self: *ProbeRows, n: usize, width: u8, ms: f32) void {
        const group = self.prices(n, 2);
        const widths: [8]u8 = @splat(width);
        const emitted: [8]u32 = @splat(1);
        const key = group.keyFor(group.slots, widths[0..n]);
        for (0..Planner.MIN_SAMPLES) |_| _ = self.xfm.spec.mtp_group_cost.observeShape(key, ms, emitted[0..n], .round);
    }

    fn probes(self: *ProbeRows, row: usize) *u8 {
        return &self.slots[row].decodeState().?.mtp_planner_probes;
    }
};

test "a calibration probe is refused only by a standing price over its rows' ceiling: not the prior, not one round, not a price the table has moved past" {
    const saved_block_logged = planner_calibration_block_logged;
    defer planner_calibration_block_logged = saved_block_logged;
    var r: ProbeRows = .{};
    r.init();
    var prices = r.prices(2, 2);
    const active = r.slots[0..2];
    const history: Planner.History = .{};
    const rows: [2]Planner.Row = @splat(.{ .history = &history, .cap = 1, .latency_ms = 100 });
    const table = &r.xfm.spec.mtp_group_cost;
    // Only the plain tick is measured: the prior, twice its upper bound, passes the ceiling and the probe still runs.
    for (0..3) |_| _ = table.observeShape(prices.keyFor(active, &.{ 0, 0 }), 60, &.{ 1, 1 }, .round);
    var decision: Planner.Decision = .{ .n = 2 };
    try testing.expect(planProbe(&prices, active, &rows, &decision, .calibrate));
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
    try testing.expectEqual(@as(f32, 120), decision.upper_ms);
    // One round over the ceiling predicts the next and refuses nothing: an outlier cannot price the shape out.
    const round = prices.keyFor(active, &.{ 1, 1 });
    _ = table.observeShape(round, 130, &.{ 2, 2 }, .round);
    decision = .{ .n = 2 };
    try testing.expect(planProbe(&prices, active, &rows, &decision, .calibrate));
    try testing.expectEqual(@as(f32, 130), decision.upper_ms);
    try testing.expectEqual(@as(u8, 0), r.probes(0).*);
    // Three do. The refusal ends the rows' calibration: no round ran to count the probe, and a wider one costs more.
    for (0..2) |_| _ = table.observeShape(round, 130, &.{ 2, 2 }, .round);
    decision = .{ .n = 2 };
    try testing.expect(!planProbe(&prices, active, &rows, &decision, .calibrate));
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    for (0..2) |i| try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(i).*);
    // A refused recovery waits out its idle tokens again.
    for (active) |slot| slot.decodeState().?.completion_tokens = 60;
    try testing.expect(!planProbe(&prices, active, &rows, &decision, .recovery));
    try testing.expectEqual(@as(u32, 60), active[0].decodeState().?.mtp_planner_recovery.last_spec_tokens);
    // A refused shape is observed no more, so its price lapses once the table has moved on, and a probe measures it again.
    for (0..2) |i| r.probes(i).* = 0;
    table.shape_seq +%= group_cost_mod.RESEED_GAP + 1;
    try testing.expect(planProbe(&prices, active, &rows, &decision, .calibrate));
}

test "a lapsed refusal does not re-arm on a fast re-probe and re-arms only after MIN_SAMPLES slow fresh rounds" {
    const saved_block_logged = planner_calibration_block_logged;
    defer planner_calibration_block_logged = saved_block_logged;
    var r: ProbeRows = .{};
    r.init();
    var prices = r.prices(2, 2);
    var cold = r.prices(2, 1);
    const active = r.slots[0..2];
    const history: Planner.History = .{};
    const rows: [2]Planner.Row = @splat(.{ .history = &history, .cap = 1, .latency_ms = 100 });
    const table = &r.xfm.spec.mtp_group_cost;
    for (0..3) |_| {
        _ = table.observeShape(prices.keyFor(active, &.{ 0, 0 }), 20, &.{ 1, 1 }, .round);
        _ = table.observeShape(prices.keyFor(active, &.{ 1, 1 }), 130, &.{ 2, 2 }, .round);
    }
    var decision: Planner.Decision = .{ .n = 2 };
    try testing.expect(!planProbe(&prices, active, &rows, &decision, .calibrate));
    for (0..2) |i| r.probes(i).* = 0;

    // Lapse past RESEED_GAP and fold one fast re-probe: Probe #2 must still run, not re-arm refusal.
    table.shape_seq +%= group_cost_mod.RESEED_GAP + 1;
    const round = prices.keyFor(active, &.{ 1, 1 });
    decision = .{ .n = 2 };
    try testing.expect(planProbe(&prices, active, &rows, &decision, .calibrate));
    _ = table.observeShape(round, 40, &.{ 2, 2 }, .round);
    decision = .{ .n = 2 };
    try testing.expect(planProbe(&prices, active, &rows, &decision, .calibrate));
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
    try testing.expectEqual(@as(u8, 0), r.probes(0).*);
    decision = .{ .n = 2 };
    try testing.expect(planProbe(&cold, active, &rows, &decision, .calibrate));
    for (0..2) |_| _ = table.observeShape(round, 40, &.{ 2, 2 }, .round);
    decision = .{ .n = 2 };
    try testing.expect(planProbe(&prices, active, &rows, &decision, .calibrate));

    // Lapse again and observe slow rounds: refusal re-arms only once MIN_SAMPLES fresh slow rounds land.
    table.shape_seq +%= group_cost_mod.RESEED_GAP + 1;
    for (0..2) |_| {
        _ = table.observeShape(round, 130, &.{ 2, 2 }, .round);
        decision = .{ .n = 2 };
        try testing.expect(planProbe(&prices, active, &rows, &decision, .calibrate));
        decision = .{ .n = 2 };
        try testing.expect(planProbe(&cold, active, &rows, &decision, .calibrate));
    }
    _ = table.observeShape(round, 130, &.{ 2, 2 }, .round);
    decision = .{ .n = 2 };
    try testing.expect(!planProbe(&prices, active, &rows, &decision, .calibrate));
    for (0..2) |i| try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(i).*);
    for (0..2) |i| r.probes(i).* = 0;
    decision = .{ .n = 2 };
    try testing.expect(!planProbe(&cold, active, &rows, &decision, .calibrate));
}

test "a width-0 rider causes a binding refusal only from a standing price and adds to drafting cost" {
    const saved_block_logged = planner_calibration_block_logged;
    defer planner_calibration_block_logged = saved_block_logged;
    var r: ProbeRows = .{};
    r.init();
    const history: Planner.History = .{};
    var rows: [3]Planner.Row = @splat(.{ .history = &history, .cap = 1, .latency_ms = 100 });
    rows[2].cap = 0;
    const active3 = r.slots[0..3];
    var three = r.prices(3, 2);
    const table = &r.xfm.spec.mtp_group_cost;

    // 1) Single-sample outlier on {0} must not produce a binding refusal when {1,1} + {0,0,0} fit.
    for (0..3) |_| {
        _ = table.observeShape(three.keyFor(active3, &.{ 0, 0, 0 }), 30, &.{ 1, 1, 1 }, .round);
        _ = table.observeShape(three.keyFor(r.slots[0..2], &.{ 1, 1 }), 60, &.{ 2, 2 }, .round);
    }
    _ = table.observeShape(three.keyFor(r.slots[2..3], &.{0}), 180, &.{1}, .round);
    var decision: Planner.Decision = .{ .n = 3 };
    try testing.expect(planProbe(&three, active3, &rows, &decision, .calibrate));
    try testing.expectEqualSlices(u8, &.{ 1, 1, 0 }, decision.widths[0..3]);
    try testing.expectEqual(@as(u8, 0), r.probes(0).*);

    // 2) Stale lapsed {0} outlier must not produce a binding refusal either.
    for (0..2) |_| _ = table.observeShape(three.keyFor(r.slots[2..3], &.{0}), 180, &.{1}, .round);
    table.shape_seq +%= group_cost_mod.RESEED_GAP + 1;
    for (0..3) |_| {
        _ = table.observeShape(three.keyFor(active3, &.{ 0, 0, 0 }), 30, &.{ 1, 1, 1 }, .round);
        _ = table.observeShape(three.keyFor(r.slots[0..2], &.{ 1, 1 }), 60, &.{ 2, 2 }, .round);
    }
    decision = .{ .n = 3 };
    try testing.expect(planProbe(&three, active3, &rows, &decision, .calibrate));
    try testing.expectEqual(@as(u8, 0), r.probes(0).*);

    // 3) Stale {0,0,0} plain fallback must not produce a binding refusal when {0} is absent.
    table.* = .{};
    for (0..3) |_| _ = table.observeShape(three.keyFor(active3, &.{ 0, 0, 0 }), 60, &.{ 1, 1, 1 }, .round);
    table.shape_seq +%= group_cost_mod.RESEED_GAP + 1;
    for (0..3) |_| _ = table.observeShape(three.keyFor(r.slots[0..2], &.{ 1, 1 }), 60, &.{ 2, 2 }, .round);
    decision = .{ .n = 3 };
    try testing.expect(planProbe(&three, active3, &rows, &decision, .calibrate));
    try testing.expectEqual(@as(u8, 0), r.probes(0).*);

    // 4) Genuine standing rider-sum refusal: drafting (80) <= 100, rider (30) <= 100, plain (15), sum 80+30 = 110 > 100.
    table.* = .{};
    for (0..3) |_| {
        _ = table.observeShape(three.keyFor(active3, &.{ 0, 0, 0 }), 15, &.{ 1, 1, 1 }, .round);
        _ = table.observeShape(three.keyFor(r.slots[0..2], &.{ 1, 1 }), 80, &.{ 2, 2 }, .round);
        _ = table.observeShape(three.keyFor(r.slots[2..3], &.{0}), 30, &.{1}, .round);
    }
    decision = .{ .n = 3 };
    try testing.expect(!planProbe(&three, active3, &rows, &decision, .calibrate));
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0 }, decision.widths[0..3]);
    try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(0).*);
    try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(1).*);
    try testing.expectEqual(@as(u8, 0), r.probes(2).*);
}

test "calibration refusal does not let recovery clobber a winning choose decision on the same tick" {
    const saved_block_logged = planner_calibration_block_logged;
    const saved_d2_logged = planner_depth_two_reject_logged;
    defer {
        planner_calibration_block_logged = saved_block_logged;
        planner_depth_two_reject_logged = saved_d2_logged;
    }
    var r: ProbeRows = .{};
    r.init();
    var prices = r.prices(2, 2);
    const active = r.slots[0..2];
    var history: Planner.History = .{};
    for (0..10) |_| history.observe(4, 4);
    const rows: [2]Planner.Row = @splat(.{ .history = &history, .cap = 4, .latency_ms = 100 });
    const table = &r.xfm.spec.mtp_group_cost;
    for (0..3) |_| {
        _ = table.observeShape(prices.keyFor(active, &.{ 0, 0 }), 20, &.{ 1, 1 }, .round);
        _ = table.observeShape(prices.keyFor(active, &.{ 1, 1 }), 21, &.{ 2, 2 }, .round);
        _ = table.observeShape(prices.keyFor(active, &.{ 2, 2 }), 130, &.{ 3, 3 }, .round);
    }
    for (0..2) |i| r.probes(i).* = 0;
    active[0].decodeState().?.completion_tokens = 10;
    active[1].decodeState().?.completion_tokens = 60;

    const planned = planTickDecision(&prices, active, &rows);
    try testing.expect(!planned.probe);
    try testing.expect(!planned.recovering);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, planned.decision.widths[0..2]);
    for (0..2) |i| try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(i).*);
}

test "calibration refusal suppresses same-tick recovery on plain decisions and waits 48 idle tokens" {
    const saved_block_logged = planner_calibration_block_logged;
    const saved_d2_logged = planner_depth_two_reject_logged;
    defer {
        planner_calibration_block_logged = saved_block_logged;
        planner_depth_two_reject_logged = saved_d2_logged;
    }
    var r: ProbeRows = .{};
    r.init();
    var prices = r.prices(2, 2);
    const active = r.slots[0..2];
    var history: Planner.History = .{};
    for (0..10) |_| history.observe(4, 0);
    const rows: [2]Planner.Row = @splat(.{ .history = &history, .cap = 4, .latency_ms = 100 });
    const table = &r.xfm.spec.mtp_group_cost;
    for (0..3) |_| {
        _ = table.observeShape(prices.keyFor(active, &.{ 0, 0 }), 20, &.{ 1, 1 }, .round);
        _ = table.observeShape(prices.keyFor(active, &.{ 4, 4 }), 130, &.{ 5, 5 }, .round);
    }
    for (0..2) |i| {
        r.probes(i).* = Planner.CALIBRATION_WIDE_START;
        active[i].decodeState().?.completion_tokens = 60;
    }

    const refused = planTickDecision(&prices, active, &rows);
    try testing.expect(!refused.probe);
    try testing.expect(!refused.recovering);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, refused.decision.widths[0..2]);
    for (0..2) |i| {
        try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(i).*);
        try testing.expectEqual(@as(u32, 60), active[i].decodeState().?.mtp_planner_recovery.last_spec_tokens);
    }

    // Still under 48 idle tokens after the refusal: recovery stays quiet.
    for (active) |slot| slot.decodeState().?.completion_tokens = 107;
    const waiting = planTickDecision(&prices, active, &rows);
    try testing.expect(!waiting.probe);
    try testing.expect(!waiting.recovering);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, waiting.decision.widths[0..2]);

    // 48 idle tokens later: recovery fires cleanly.
    for (active) |slot| slot.decodeState().?.completion_tokens = 108;
    const recovered = planTickDecision(&prices, active, &rows);
    try testing.expect(recovered.probe);
    try testing.expect(recovered.recovering);
    try testing.expectEqualSlices(u8, &.{ 2, 2 }, recovered.decision.widths[0..2]);
}

test "a freshly primed group reads recurring prices without deadlocking at price=null, and still refuses shapes over its ceiling" {
    const saved_block_logged = planner_calibration_block_logged;
    defer planner_calibration_block_logged = saved_block_logged;
    var r: ProbeRows = .{};
    r.init();
    const history: Planner.History = .{};
    var rows: [3]Planner.Row = @splat(.{ .history = &history, .cap = 1, .latency_ms = 100 });
    const table = &r.xfm.spec.mtp_group_cost;
    // Rounds are recorded at the head history a round leaves (two rows or more); none ever at a fresh head's one.
    var warm = r.prices(2, 2);
    for (0..3) |_| {
        _ = table.observeShape(warm.keyFor(r.slots[0..2], &.{ 0, 0 }), 20, &.{ 1, 1 }, .round);
        _ = table.observeShape(warm.keyFor(r.slots[0..2], &.{ 1, 1 }), 130, &.{ 2, 2 }, .round);
    }
    var decision: Planner.Decision = .{ .n = 2 };
    var cold = r.prices(2, 1);
    try testing.expect(!planProbe(&cold, r.slots[0..2], rows[0..2], &decision, .calibrate));
    // Cold query (history=1 after plain/prime) reads recurring prices directly so choose() can resume profitable widths
    // while still rejecting overpriced shapes (> ceiling).
    try testing.expectEqual(@as(f32, 130), cold.price(&.{ 1, 1 }).?.ms);

    // A third row with no drafts to give rides the same round at width 0: the two that draft are still priced.
    for (0..2) |i| r.probes(i).* = 0;
    rows[2].cap = 0;
    const active3 = r.slots[0..3];
    var three = r.prices(3, 2);
    for (0..3) |_| _ = table.observeShape(three.keyFor(active3, &.{ 0, 0, 0 }), 30, &.{ 1, 1, 1 }, .round);
    decision = .{ .n = 3 };
    try testing.expect(!planProbe(&three, active3, &rows, &decision, .calibrate));
    try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(0).*);
    try testing.expectEqual(@as(u8, 0), r.probes(2).*);
}

test "a probe counts where the cost table records its round, and a round it does not take leaves the row its probe" {
    var r: ProbeRows = .{};
    r.init();
    var prices = r.prices(2, 2);
    const key = prices.keyFor(r.slots[0..2], &.{ 1, 1 });
    const table = &r.xfm.spec.mtp_group_cost;
    r.slots[0].decodeState().?.mtp_planner_probe = true;
    // A sample the table refuses (no wall) is no probe.
    recordRound(table, key, 0, &.{ 2, 2 }, r.slots[0..2]);
    try testing.expectEqual(@as(u8, 0), r.probes(0).*);
    recordRound(table, key, 30, &.{ 2, 2 }, r.slots[0..2]);
    try testing.expectEqual(@as(u8, 1), r.probes(0).*);
    // The row beside it was not probing.
    try testing.expectEqual(@as(u8, 0), r.probes(1).*);
}

test "pooled acceptance lives on Trunk.SpecState: isolated per model and reset across reloads" {
    var xfm_a: Trunk = undefined;
    xfm_a.spec = .{};
    var xfm_b: Trunk = undefined;
    xfm_b.spec = .{};
    for (0..10) |_| xfm_a.spec.mtp_pooled_acceptance.observe(2, 2);
    try testing.expect(xfm_a.spec.mtp_pooled_acceptance.calibratedNarrow());
    try testing.expect(!xfm_b.spec.mtp_pooled_acceptance.calibratedNarrow());
    // Simulating a reload at the same Trunk address starts with a clean SpecState.
    xfm_a.spec = .{};
    try testing.expect(!xfm_a.spec.mtp_pooled_acceptance.calibratedNarrow());
}

test "transition pricing skips the first realized round after prime or width change" {
    try testing.expect(plannerPriceTransition(255, 1, false));
    try testing.expect(plannerPriceTransition(1, 1, true));
    try testing.expect(!plannerPriceTransition(1, 1, false));
    try testing.expect(plannerPriceTransition(1, 2, false));
    try testing.expect(!plannerPriceTransition(2, 0, true));
}

test "observeGroupRound skips mtp_group_cost on the first tick after an epoch move and resumes cleanly" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("dsv41")) return error.SkipZigTest;
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    var model: LoadedModel = undefined;
    model.handle = arch_handle.fixtureHandle(&xfm);

    var slot = Slot.initForTest(testing.io, testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.state = .decoding;
    slot.ensureDecoding().planner_price_transition = false;
    slot.ensureDecoding().planner_plain_transition = false;

    var gen: Generator = undefined;
    gen.work_epoch = 1;
    gen.epoch_moved = false;
    gen.mtp = generate_mod.MtpHeadRef.of("dsv41", undefined);
    gen.sampling = .{ .temperature = 0 };
    gen.mtp_planner_probe = true;
    gen.mtp_planner_recovering = false;
    gen.mtp_planner_recovery = .{};
    gen.mtp_planner_probes = 0;
    _ = slot.installDecodeState(gen);

    var st: mtp_round.MtpRoundState = undefined;
    st.plain_rider = false;
    st.retained = 2;
    st.verify_len = 3;
    st.moe_seq_offset_snap = 100;
    st.chain = undefined;
    st.chain.lookup = false;
    st.chain.m = 2;
    st.chain.n_drafted = 2;
    st.chain.off0 = 100;
    st.chain.head_input_rows = 2;
    st.chain.plan = .{ .m_lo = 2, .m_hi = 2, .tau_ln = 0, .width_trial = false };
    st.chain.conf_arrs = null;
    st.chain.q_probs = null;

    var sw = io_util.Stopwatch.init(testing.io);
    while (sw.read() == 0) {}
    var live = [_]*Slot{&slot};
    const states = [_]mtp_round.MtpRoundState{st};

    // Epoch moved before this tick: observeGroupRound must treat it as a transition and record nothing.
    slot.decodeState().?.enterEpoch(2);
    observeGroupRound(&live, &states, 1, &sw, moe_gqmv.mtp_head_row_dispatches);
    try testing.expectEqual(@as(u32, 0), xfm.spec.mtp_group_cost.shapes[0].cell.n);
    try testing.expectEqual(@as(u8, 0), slot.decodeState().?.mtp_planner_probes);

    // Same epoch on the next tick: resumes recording cleanly.
    slot.decodeState().?.enterEpoch(2);
    observeGroupRound(&live, &states, 1, &sw, moe_gqmv.mtp_head_row_dispatches);
    try testing.expectEqual(@as(u32, 1), xfm.spec.mtp_group_cost.shapes[0].cell.n);
    try testing.expectEqual(@as(u8, 1), slot.decodeState().?.mtp_planner_probes);
}

test "observeGroupRound preserves GroupShape head/base width after st.releaseFinishedArrays()" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("dsv41")) return error.SkipZigTest;
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    var model: LoadedModel = undefined;
    model.handle = arch_handle.fixtureHandle(&xfm);

    var slot = Slot.initForTest(testing.io, testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.state = .decoding;
    slot.ensureDecoding().planner_price_transition = false;

    var gen: Generator = undefined;
    gen.work_epoch = 1;
    gen.epoch_moved = false;
    gen.mtp = generate_mod.MtpHeadRef.of("dsv41", undefined);
    gen.sampling = .{ .temperature = 0 };
    gen.mtp_planner_probe = true;
    gen.mtp_planner_recovering = false;
    gen.mtp_planner_probes = 0;
    _ = slot.installDecodeState(gen);

    const drafts = try testing.allocator.alloc(u32, 2);
    var chain = spec_types.MtpPreDraft{
        .plan = .{ .m_lo = 2, .m_hi = 2, .tau_ln = 0, .width_trial = false },
        .off0 = 100,
        .head_input_rows = 2,
        .t1 = 7,
        .t1_arr = mlx.mlx_array_new_int(7),
        .drafts = drafts,
        .draft_arrs = undefined,
        .n_drafted = 2,
        .conf_arrs = null,
        .n_conf = 0,
        .q_probs = null,
        .n_qp = 0,
        .h_chain = mlx.mlx_array_new_float(1.0),
        .m = 2,
    };
    chain.draft_arrs[0] = mlx.mlx_array_new_int(8);
    chain.draft_arrs[1] = mlx.mlx_array_new_int(9);

    var st = mtp_round.MtpRoundState{
        .chain = chain,
        .tracing = false,
        .ph = undefined,
        .round_watch = undefined,
        .kv_step_snap = 0,
        .kv_snap = null,
        .moe_seq_offset_snap = 100,
        .verify_input = mlx.mlx_array_new_int(7),
        .verify_len = 3,
        .retained = 2,
    };
    defer st.deinit(testing.allocator);

    // Mirrors `runBatchedMtpHeadTick`: `mtpRoundFinish` releases finished arrays BEFORE `observeGroupRound` runs.
    st.releaseFinishedArrays();

    var sw = io_util.Stopwatch.init(testing.io);
    while (sw.read() == 0) {}
    var live = [_]*Slot{&slot};
    const states = [_]mtp_round.MtpRoundState{st};
    observeGroupRound(&live, &states, 1, &sw, moe_gqmv.mtp_head_row_dispatches);

    try testing.expectEqual(@as(u32, 1), xfm.spec.mtp_group_cost.shapes[0].cell.n);
    const recorded_row = xfm.spec.mtp_group_cost.shapes[0].shape.rows[0];
    const kv_bucket: u8 = @intCast(xfm.spec.round_cost.bucketOf(100));
    const expected_row = group_cost_mod.GroupShape.row(2, 2, 2, kv_bucket, kv_bucket, 2, group_cost_mod.GroupShape.samplingMode(slot.decodeState().?.mtp.?.canRerankDrafts(), false, false, false));
    try testing.expectEqual(expected_row, recorded_row);
}

test "loop recovery: a loop inside an open think block closes the thought once" {
    const OPEN: u32 = 10;
    const CLOSE: u32 = 11;
    const forced = [_]u32{ 30, 31, CLOSE, 32 };
    var tb = decode_constraints.ThinkBound{ .budget = std.math.maxInt(u32), .opener_id = OPEN, .closer_id = CLOSE, .forced = &forced, .in_think = true };
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(testing.allocator);
    try ids.appendSlice(testing.allocator, &.{ 5, 6 });
    for (0..degenerate.degenerate_loop_min_span / 3 + 1) |_| try ids.appendSlice(testing.allocator, &.{ 101, 102, 103 });

    try testing.expectEqual(LoopAction.close_thought, loopRecoveryAction(&tb, ids.items, 400, 4096, false));
    // No room to close the thought: the ordinary cut.
    try testing.expectEqual(LoopAction.cut, loopRecoveryAction(&tb, ids.items, 4095, 4096, false));
    // Once recovered, a second loop is cut.
    try testing.expectEqual(LoopAction.cut, loopRecoveryAction(&tb, ids.items, 400, 4096, true));
}

test "loop recovery: an answer-side loop is still cut, a thought the prompt opened is recoverable" {
    const OPEN: u32 = 10;
    const CLOSE: u32 = 11;
    const forced = [_]u32{ 30, CLOSE, 32 };
    var tb = decode_constraints.ThinkBound{ .budget = std.math.maxInt(u32), .opener_id = OPEN, .closer_id = CLOSE, .forced = &forced, .in_think = true };
    const closed = [_]u32{ 5, 6, CLOSE, 7, 8 };
    try testing.expectEqual(LoopAction.cut, loopRecoveryAction(&tb, &closed, 5, 4096, false));

    var reopened = decode_constraints.ThinkBound{ .budget = std.math.maxInt(u32), .opener_id = OPEN, .closer_id = CLOSE, .forced = &forced, .in_think = false };
    const inside = [_]u32{ 7, OPEN, 5, 6 };
    try testing.expectEqual(LoopAction.close_thought, loopRecoveryAction(&reopened, &inside, 4, 4096, false));
}

test "c=4 calibration steps down from latency-blocked {4,4,2,2} to {3,3,2,2} or {2,2,2,2} instead of dead-ending at plain" {
    const saved_block_logged = planner_calibration_block_logged;
    const saved_d2_logged = planner_depth_two_reject_logged;
    defer {
        planner_calibration_block_logged = saved_block_logged;
        planner_depth_two_reject_logged = saved_d2_logged;
    }
    var r: ProbeRows = .{};
    r.init();
    var prices = r.prices(4, 2);
    const active = r.slots[0..4];
    var history: Planner.History = .{};
    for (0..6) |_| history.observe(4, 3);
    const rows: [4]Planner.Row = @splat(.{ .history = &history, .cap = 4, .latency_ms = 250 });
    const table = &r.xfm.spec.mtp_group_cost;

    // Plain at c=4 is 58 ms (68.8 tok/s); {4,4,2,2} is standing-blocked at 260 ms > 250 ms; {2,2,2,2} unmeasured.
    for (0..3) |_| {
        _ = table.observeShape(prices.keyFor(active, &.{ 0, 0, 0, 0 }), 58, &.{ 1, 1, 1, 1 }, .round);
        _ = table.observeShape(prices.keyFor(active, &.{ 4, 4, 2, 2 }), 260, &.{ 4, 4, 3, 3 }, .round);
    }
    r.probes(0).* = Planner.CALIBRATION_WIDE_START;
    r.probes(1).* = Planner.CALIBRATION_WIDE_START;
    r.probes(2).* = 0;
    r.probes(3).* = 0;

    var decision: Planner.Decision = .{ .n = 4 };
    try testing.expect(planProbe(&prices, active, &rows, &decision, .calibrate));
    try testing.expectEqualSlices(u8, &.{ 3, 3, 2, 2 }, decision.widths[0..4]);
    try testing.expect(r.probes(0).* < Planner.CALIBRATION_DONE);

    // If {3,3,2,2} is also standing-blocked > 250 ms, step down further to {2,2,2,2}.
    for (0..3) |_| {
        _ = table.observeShape(prices.keyFor(active, &.{ 3, 3, 2, 2 }), 255, &.{ 4, 4, 3, 3 }, .round);
    }
    decision = .{ .n = 4 };
    try testing.expect(planProbe(&prices, active, &rows, &decision, .calibrate));
    try testing.expectEqualSlices(u8, &.{ 2, 2, 2, 2 }, decision.widths[0..4]);
}

test "analytical interpolated pricing prices unmeasured widths, mixed fused rows, and c=4->c=3 transitions without price=null" {
    var r: ProbeRows = .{};
    r.init();
    const active4 = r.slots[0..4];
    var prices4 = r.prices(4, 2);
    const table = &r.xfm.spec.mtp_group_cost;

    for (0..3) |_| {
        _ = table.observeShape(prices4.keyFor(active4, &.{ 0, 0, 0, 0 }), 58, &.{ 1, 1, 1, 1 }, .round);
        _ = table.observeShape(prices4.keyFor(active4, &.{ 2, 2, 2, 2 }), 114, &.{ 3, 3, 3, 3 }, .round);
    }
    // 1. Intermediate / wider widths at c=4 interpolate cleanly: delta = 56 ms over 8 drafts = 7 ms/draft.
    const p3 = prices4.price(&.{ 3, 3, 2, 2 }).?;
    try testing.expectApproxEqAbs(@as(f32, 58 + 56 * (10.0 / 8.0) * 1.05), p3.ms, 0.01);
    // 2. Fused mixed plain + verify {0,0,2,2}: 4 drafts -> 58 + 56 * (4/8) = 86 ms (single trunk forward!).
    const p_mixed = prices4.price(&.{ 0, 0, 2, 2 }).?;
    try testing.expectApproxEqAbs(@as(f32, 86), p_mixed.ms, 0.01);
    // 3. Cold query (history=1 after prime/plain) immediately sees {2,2,2,2} at 114 ms (never price=null).
    var cold4 = r.prices(4, 1);
    try testing.expectApproxEqAbs(@as(f32, 114), cold4.price(&.{ 2, 2, 2, 2 }).?.ms, 0.01);
    // 4. Concurrency drops c=4 -> c=3: once plain(3) is measured, {2,2,2} prices immediately via cross-n transfer.
    var prices3 = r.prices(3, 2);
    const active3 = r.slots[0..3];
    for (0..3) |_| _ = table.observeShape(prices3.keyFor(active3, &.{ 0, 0, 0 }), 48, &.{ 1, 1, 1 }, .round);
    const p3_2 = prices3.price(&.{ 2, 2, 2 }).?;
    try testing.expectApproxEqAbs(@as(f32, 48 + 56 * (6.0 / 8.0) * 1.05), p3_2.ms, 0.01);
    var history: Planner.History = .{};
    for (0..6) |_| history.observe(4, 3);
    const rows3: [3]Planner.Row = @splat(.{ .history = &history, .cap = 4, .latency_ms = 250 });
    const d3 = Planner.choose(&rows3, &prices3);
    try testing.expectEqualSlices(u8, &.{ 2, 2, 2 }, d3.widths[0..3]);
}

test "observeGroupRound records fused plain-rider shapes and skips lookup rounds" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    var model: LoadedModel = undefined;
    model.handle = arch_handle.fixtureHandle(&xfm);

    var s0 = Slot.initForTest(testing.io, testing.allocator, &model);
    s0.bindCtxForTest();
    s0.model = &model;
    s0.state = .decoding;
    s0.ensureDecoding().planner_price_transition = false;
    var s1 = Slot.initForTest(testing.io, testing.allocator, &model);
    s1.bindCtxForTest();
    s1.model = &model;
    s1.state = .decoding;
    s1.ensureDecoding().planner_price_transition = false;

    var g0: Generator = undefined;
    g0.work_epoch = 1;
    g0.epoch_moved = false;
    g0.mtp = generate_mod.MtpHeadRef.of("qwen4", &xfm);
    g0.sampling = .{ .temperature = 0 };
    g0.mtp_planner_probe = false;
    g0.mtp_planner_recovering = false;
    g0.mtp_planner_probes = 0;
    _ = s0.installDecodeState(g0);

    var g1 = g0;
    g1.mtp = null; // Non-MTP plain rider!
    _ = s1.installDecodeState(g1);

    var st0: mtp_round.MtpRoundState = undefined;
    st0.retained = 3;
    st0.verify_len = 3;
    st0.plain_rider = false;
    st0.moe_seq_offset_snap = 100;
    st0.chain = undefined;
    st0.chain.m = 2;
    st0.chain.n_drafted = 2;
    st0.chain.off0 = 100;
    st0.chain.head_input_rows = 2;
    st0.chain.plan = .{ .m_lo = 2, .m_hi = 2, .tau_ln = 0, .width_trial = false };
    st0.chain.conf_arrs = null;
    st0.chain.q_probs = null;
    st0.chain.lookup = false;

    var st1: mtp_round.MtpRoundState = undefined;
    st1.retained = 1;
    st1.verify_len = 1;
    st1.plain_rider = true;
    st1.moe_seq_offset_snap = 100;
    st1.chain = undefined;
    st1.chain.m = 0;
    st1.chain.lookup = false;

    var sw = io_util.Stopwatch.init(testing.io);
    while (sw.read() == 0) {}
    var live = [_]*Slot{ &s0, &s1 };

    // Lookup round must be skipped so zero-head-cost lookup timings do not skew MTP cost cells.
    st0.chain.lookup = true;
    observeGroupRound(&live, &.{ st0, st1 }, 2, &sw, moe_gqmv.mtp_head_row_dispatches);
    try testing.expectEqual(@as(u32, 0), xfm.spec.mtp_group_cost.shapes[0].cell.n);

    // Plain rider with `planner_plain_transition = true` skips recording and clears the flag.
    st0.chain.lookup = false;
    s1.ensureDecoding().planner_plain_transition = true;
    observeGroupRound(&live, &.{ st0, st1 }, 2, &sw, moe_gqmv.mtp_head_row_dispatches);
    try testing.expectEqual(@as(u32, 0), xfm.spec.mtp_group_cost.shapes[0].cell.n);
    try testing.expect(!s1.ensureDecoding().planner_plain_transition);

    // Non-lookup fused {2, 0} round records cleanly (including a plain rider with gen.mtp == null)
    // and never increments `mtp_planner_probes` on a plain rider even if `mtp_planner_probe` were set.
    s0.decodeState().?.mtp_planner_probe = true;
    s1.decodeState().?.mtp_planner_probe = true;
    observeGroupRound(&live, &.{ st0, st1 }, 2, &sw, moe_gqmv.mtp_head_row_dispatches);
    try testing.expectEqual(@as(u32, 1), xfm.spec.mtp_group_cost.shapes[0].cell.n);
    try testing.expectEqual(@as(u8, 2), xfm.spec.mtp_group_cost.shapes[0].shape.n);
    try testing.expectEqual(@as(u8, 1), s0.decodeState().?.mtp_planner_probes);
    try testing.expectEqual(@as(u8, 0), s1.decodeState().?.mtp_planner_probes);
}

test "planner math guards NaN/Inf/zero/negative inputs and respects unfused mixed pricing" {
    var r: ProbeRows = .{};
    r.init();
    const active4 = r.slots[0..4];
    var prices = r.prices(4, 2);
    const table = &r.xfm.spec.mtp_group_cost;

    for (0..3) |_| {
        _ = table.observeShape(prices.keyFor(active4, &.{ 0, 0, 0, 0 }), 58, &.{ 1, 1, 1, 1 }, .round);
        _ = table.observeShape(prices.keyFor(active4, &.{ 2, 2, 2, 2 }), 114, &.{ 3, 3, 3, 3 }, .round);
    }

    // Unfused mixed pricing (`fused_plain == false`): must not return fused interpolatedPrice for `{0,0,2,2}`.
    prices.fused_plain = false;
    try testing.expect(prices.price(&.{ 0, 0, 2, 2 }) == null);
    // Uniform speculative shapes still interpolate when `fused_plain == false`.
    try testing.expect(prices.price(&.{ 3, 3, 2, 2 }) != null);

    // Degenerate plain prices must return null / false without NaN or div-by-zero.
    try testing.expect(prices.interpolatedPrice(&.{ 2, 2, 2, 2 }, .{ .ms = 0, .variance = 0, .samples = 3 }) == null);
    try testing.expect(prices.interpolatedPrice(&.{ 2, 2, 2, 2 }, .{ .ms = std.math.nan(f32), .variance = 0, .samples = 3 }) == null);
    try testing.expect(prices.interpolatedPrice(&.{ 2, 2, 2, 2 }, .{ .ms = 58, .variance = -1, .samples = 3 }) == null);
    const sc = PlannerPrices.scaledProbeEstimate(.{ .ms = 80, .variance = -4, .samples = 3 }, &.{ 2, 2 }, &.{ 0, 0 }, .{ .ms = 50, .variance = 0, .samples = 3 });
    try testing.expect(std.math.isFinite(sc) and sc >= 50);

    const history: Planner.History = .{};
    const rows: [2]Planner.Row = @splat(.{ .history = &history, .cap = 4, .latency_ms = 250 });
    try testing.expect(!steppedCandidatePromising(&rows, &.{ 2, 2 }, .{ .ms = 0, .samples = 3 }));
    try testing.expect(!steppedCandidatePromising(&rows, &.{ 2, 2 }, .{ .ms = std.math.nan(f32), .samples = 3 }));
    try testing.expect(!steppedCandidatePromising(&.{}, &.{}, .{ .ms = 50, .samples = 3 }));
}

test "groupLookupDraftMax honors rowCap, probe suppression, lookup_disabled, and think bounds" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const exl3 = @import("sushi_exl3");
    const cooler_side = @import("cooler_side.zig");
    var xfm: Trunk = undefined;
    xfm.config = .{
        .model_type = "qwen4_exp",
        .full_attention_interval = 4,
        .expert_layout = .exl3_k4,
        .expert_quant_codebook = .spec1,
    };
    cooler_side.forTest(&xfm.config, true);

    var gen: Generator = undefined;
    gen.opts = .{};
    gen.mtp = MtpHeadRef.of("qwen4", &xfm);
    gen.mtp_planner_probe = false;
    gen.max_tokens = 256;
    gen.completion_tokens = 10;
    gen.sampling = .{};

    {
        const scope = exl3.device.forceMatrix(true);
        defer scope.end();
        // Cooler NAX rowCap=64: 8 slots -> fair_drafts = 64/8 - 1 = 7; 4 slots clamps at MAX_DEPTH (8).
        try testing.expectEqual(@as(u32, 7), groupLookupDraftMax(&xfm, &gen, 2, 8, 0, 40));
        try testing.expectEqual(@as(u32, 8), groupLookupDraftMax(&xfm, &gen, 2, 4, 0, 20));
        // Solo (n=1): full lookup cap (8).
        try testing.expectEqual(@as(u32, 8), groupLookupDraftMax(&xfm, &gen, 2, 1, 0, 29));
        // Calibration probe active -> 0 (never skip calibration probes).
        gen.mtp_planner_probe = true;
        try testing.expectEqual(@as(u32, 0), groupLookupDraftMax(&xfm, &gen, 2, 4, 0, 20));
        gen.mtp_planner_probe = false;
        // Lookup disabled -> 0.
        gen.opts.lookup_disabled = true;
        try testing.expectEqual(@as(u32, 0), groupLookupDraftMax(&xfm, &gen, 2, 4, 0, 20));
    }
}

test "plannerRows keeps mixed-length Qwen4 QSA slots together and enforces MAX_PAD_WASTE on dense attention" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    const model_mod = @import("model.zig");
    const metrics_mod = @import("metrics.zig");
    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    var metrics = metrics_mod.Metrics.init();
    sch.metrics = &metrics;

    // 1. Mixed-length Qwen4 QSA slots (16k, 36k, 59k, 85k): billed at 2052 each -> keep == 4 even with pads_batch=true.
    var q4_cfg = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .full_attention_interval = 4,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
    };
    var xfm: Trunk = undefined;
    xfm.config = q4_cfg;
    xfm.arch_state = .{};
    xfm.moe_layers = &.{};
    xfm.expert_stream = null;
    var q4_model: LoadedModel = undefined;
    q4_model.id = "qwen4-test";
    q4_model.config = &q4_cfg;
    q4_model.handle = arch_handle.fixtureHandle(&xfm);
    q4_model.mtp = null;

    var q4_slots: [4]Slot = undefined;
    var q4_ptrs: [4]*Slot = undefined;
    var built_q4: usize = 0;
    defer for (q4_slots[0..built_q4]) |*s| s.cache.deinit();
    const q4_lens = [_]usize{ 16_000, 36_000, 59_000, 85_000 };
    var base_gen: Generator = undefined;
    base_gen.sampling = .{};
    base_gen.mtp = null;
    base_gen.mtp_cache = null;
    base_gen.drafter_on = false;
    base_gen.dflash = null;
    base_gen.spec_disabled_runtime = false;
    base_gen.spec_disable_reason = .none;
    base_gen.think_closed_by_loop = false;
    base_gen.mtp_planner_owned = false;
    base_gen.mtp_adaptive = .{};
    base_gen.mtp_head_released = false;
    base_gen.has_last_hidden = false;
    base_gen.mtp_serial_left = 0;
    base_gen.mtp_serial_exit = .none;
    for (&q4_slots, q4_lens, 0..) |*slot, len, i| {
        slot.* = Slot.initForTest(testing.io, testing.allocator, &q4_model);
        slot.cache = try trunk.KVCache.init(testing.allocator, 8);
        built_q4 += 1;
        slot.cache.entries[3].initialized = true;
        slot.cache.entries[3].offset = len;
        slot.moe_seq_offset = len;
        slot.facts.pads_batch = true;
        slot.facts.long_ctx = true;
        slot.allow_batch_mtp = true;
        slot.sampling = .{};
        slot.bindCtxForTest();
        _ = slot.installDecodeState(base_gen);
        slot.decodeState().?.ctx = slot.ctx;
        q4_ptrs[i] = slot;
    }
    const q4_split = plannerRows(&sch, &q4_ptrs);
    try testing.expectEqual(@as(usize, 4), q4_split.fitted);
    try testing.expectEqual(@as(usize, 4), q4_split.kept);

    // 2. Dense-attention model (pads_batch=true, no QSA sparse cap): genuinely imbalanced {16k, 36k, 38k, 59k}
    //    splits to 3, and {17k, 42k, 60k, 85k} splits to 2 with longest slots placed past `kept`.
    var dense_cfg = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .full_attention_interval = 4,
        .indexer_budget = 0,
        .indexer_compress_ratio = 0,
    };
    var dense_xfm: Trunk = undefined;
    dense_xfm.config = dense_cfg;
    dense_xfm.arch_state = .{};
    dense_xfm.moe_layers = &.{};
    dense_xfm.expert_stream = null;
    var dense_model: LoadedModel = undefined;
    dense_model.id = "dense-test";
    dense_model.config = &dense_cfg;
    dense_model.handle = arch_handle.fixtureHandle(&dense_xfm);
    dense_model.mtp = null;

    var dense_slots: [4]Slot = undefined;
    var dense_ptrs: [4]*Slot = undefined;
    var built_dense: usize = 0;
    defer for (dense_slots[0..built_dense]) |*s| s.cache.deinit();
    for (&dense_slots, [_]usize{ 59_000, 16_000, 38_000, 36_000 }, 0..) |*slot, len, i| {
        slot.* = Slot.initForTest(testing.io, testing.allocator, &dense_model);
        slot.cache = try trunk.KVCache.init(testing.allocator, 8);
        built_dense += 1;
        slot.cache.entries[3].initialized = true;
        slot.cache.entries[3].offset = len;
        slot.moe_seq_offset = len;
        slot.facts.pads_batch = true;
        slot.facts.long_ctx = true;
        slot.allow_batch_mtp = true;
        slot.sampling = .{};
        slot.bindCtxForTest();
        _ = slot.installDecodeState(base_gen);
        slot.decodeState().?.ctx = slot.ctx;
        dense_ptrs[i] = slot;
    }
    const dense_split = plannerRows(&sch, &dense_ptrs);
    try testing.expectEqual(@as(usize, 4), dense_split.fitted);
    try testing.expectEqual(@as(usize, 3), dense_split.kept);
    try testing.expectEqual(@as(usize, 59_000), dense_ptrs[3].cache.entries[3].offset);

    // Ejecting 1 slot to solo decode records `decode_serial.pad_waste` once.
    notePlannerPadWaste(&sch, dense_ptrs[3..4], dense_ptrs[3..4]);
    try testing.expectEqual(@as(u64, 1), metrics.decode_serial_total[@backingInt(sched_policy.BatchVerdict.pad_waste)].load());

    // {17k, 42k, 60k, 85k} splits to kept=2; when 2 plain slots remain, `notePlannerPadWaste` defers to
    // decode_tick's own pad-waste gate so it does not double-count.
    for (&dense_slots, [_]usize{ 85_000, 17_000, 60_000, 42_000 }, 0..) |*slot, len, i| {
        slot.cache.entries[3].offset = len;
        slot.moe_seq_offset = len;
        dense_ptrs[i] = slot;
    }
    const dense_split2 = plannerRows(&sch, &dense_ptrs);
    try testing.expectEqual(@as(usize, 2), dense_split2.kept);
    try testing.expectEqual(@as(usize, 60_000), dense_ptrs[2].cache.entries[3].offset);
    try testing.expectEqual(@as(usize, 85_000), dense_ptrs[3].cache.entries[3].offset);
    notePlannerPadWaste(&sch, dense_ptrs[2..4], dense_ptrs[2..4]);
    try testing.expectEqual(@as(u64, 1), metrics.decode_serial_total[@backingInt(sched_policy.BatchVerdict.pad_waste)].load());

    // When 2 ejected slots are `mtp_planner_owned` MTP slots, `decode_tick` forces them plain into
    // `batchable_buf` (where they batch or hit `padWasteKeepCount`), so `notePlannerPadWaste` must
    // defer to `decode_tick` instead of false-counting or double-counting `decode_serial.pad_waste`.
    var dummy_ssm: [1]trunk.SSMCacheEntry = undefined;
    for (dense_ptrs[2..4]) |slot| {
        slot.enable_mtp = true;
        slot.decodeState().?.mtp = MtpHeadRef.of("qwen4", &dense_xfm);
        slot.decodeState().?.mtp_cache = MtpHeadRef.Cache.of("qwen4", undefined);
        slot.decodeState().?.has_last_hidden = true;
        slot.decodeState().?.ctx.ssm_entries = &dummy_ssm;
        slot.decodeState().?.mtp_planner_owned = true;
    }
    try testing.expect(slotMtpGroupable(dense_ptrs[2]));
    try testing.expectEqual(sched_policy.BatchVerdict.spec_active, sch.batchVerdict(dense_ptrs[2]));
    notePlannerPadWaste(&sch, dense_ptrs[2..4], dense_ptrs[2..4]);
    try testing.expectEqual(@as(u64, 1), metrics.decode_serial_total[@backingInt(sched_policy.BatchVerdict.pad_waste)].load());

    // Without `mtp_planner_owned`, 2 ejected MTP slots (< crowd_thr=3) run solo in `runMtpGroups`,
    // so `notePlannerPadWaste` records `decode_serial.pad_waste` once per slot.
    for (dense_ptrs[2..4]) |slot| slot.decodeState().?.mtp_planner_owned = false;
    notePlannerPadWaste(&sch, dense_ptrs[2..4], dense_ptrs[2..4]);
    try testing.expectEqual(@as(u64, 3), metrics.decode_serial_total[@backingInt(sched_policy.BatchVerdict.pad_waste)].load());
}

test "plain lookup pools across per-row KV buckets sharing max(kv_bucket) without cold resets" {
    var r: ProbeRows = .{};
    r.init();
    const active = r.slots[0..4];
    const table = &r.xfm.spec.mtp_group_cost;

    // Measure plain baseline at buckets {4, 5, 5, 6} (max = 6).
    var geom_a = group_cost_mod.GroupShape{ .n = 4, .kv_format = 8, .head_format = 8 };
    geom_a.rows[0] = group_cost_mod.GroupShape.row(1, 1, 1, 4, 4, 2, 1);
    geom_a.rows[1] = group_cost_mod.GroupShape.row(1, 1, 1, 5, 5, 2, 1);
    geom_a.rows[2] = group_cost_mod.GroupShape.row(1, 1, 1, 5, 5, 2, 1);
    geom_a.rows[3] = group_cost_mod.GroupShape.row(1, 1, 1, 6, 6, 2, 1);
    var prices_a = PlannerPrices{ .slots = active, .geometry = geom_a };
    for (0..3) |_| _ = table.observeShape(prices_a.keyFor(active, &.{ 0, 0, 0, 0 }), 48, &.{ 1, 1, 1, 1 }, .round);

    // Worker 0 advances from bucket 4 -> 5 ({5, 5, 5, 6}, still max = 6): plain lookup must pool, never return null.
    var geom_b = geom_a;
    geom_b.rows[0] = group_cost_mod.GroupShape.row(1, 1, 1, 5, 5, 2, 1);
    var prices_b = PlannerPrices{ .slots = active, .geometry = geom_b };
    const pooled_plain = prices_b.price(&.{ 0, 0, 0, 0 }) orelse return error.TestUnexpectedResult;
    try testing.expectApproxEqAbs(@as(f32, 48), pooled_plain.ms, 0.01);
    try testing.expectEqual(@as(u32, 3), pooled_plain.samples);
    try testing.expect(pooled_plain.mean_lower_ms != null and pooled_plain.mean_lower_ms.? > 0);

    // Different max(kv_bucket) (max = 7) must still miss so longer contexts are never underpriced.
    var geom_c = geom_b;
    geom_c.rows[3] = group_cost_mod.GroupShape.row(1, 1, 1, 7, 7, 2, 1);
    var prices_c = PlannerPrices{ .slots = active, .geometry = geom_c };
    try testing.expect(prices_c.price(&.{ 0, 0, 0, 0 }) == null);

    // Different sampling mode (stochastic vs greedy) must still miss.
    var geom_d = geom_b;
    geom_d.rows[0] = group_cost_mod.GroupShape.row(1, 1, 1, 5, 5, 2, 9);
    var prices_d = PlannerPrices{ .slots = active, .geometry = geom_d };
    try testing.expect(prices_d.price(&.{ 0, 0, 0, 0 }) == null);
}

test "detached-to-prime-to-attached transitions price identically and cannot ping-pong between plain and prime" {
    var r: ProbeRows = .{};
    r.init();
    const active = r.slots[0..3];
    const table = &r.xfm.spec.mtp_group_cost;

    var hist_plain: Planner.History = .{};
    var hist_good: Planner.History = .{};
    for (0..20) |_| hist_good.observe(2, 2);
    const rows = [_]Planner.Row{
        .{ .history = &hist_plain, .cap = 0, .latency_ms = 250 },
        .{ .history = &hist_good, .cap = 2, .latency_ms = 250 },
        .{ .history = &hist_good, .cap = 2, .latency_ms = 250 },
    };
    for (active) |slot| slot.decodeState().?.mtp_planner_probes = Planner.CALIBRATION_DONE;

    // Populate plain {0,0,0} at 41.7 ms (71.9 tok/s), plus two recurring histories for {0,2,2}:
    // history=2 (20 samples @ 64 ms) and history=3 (3 noisy samples @ 88 ms, which alone loses to plain).
    var p_h2 = r.prices(3, 2);
    var p_h3 = r.prices(3, 3);
    var p_cold = r.prices(3, 1); // after mtpDetachHead / prime
    for (0..3) |_| _ = table.observeShape(p_h2.keyFor(active, &.{ 0, 0, 0 }), 41.7, &.{ 1, 1, 1 }, .round);
    for (0..20) |_| _ = table.observeShape(p_h2.keyFor(active, &.{ 0, 2, 2 }), 64.0, &.{ 1, 3, 3 }, .round);
    for (0..3) |_| _ = table.observeShape(p_h3.keyFor(active, &.{ 0, 2, 2 }), 88.0, &.{ 1, 3, 3 }, .round);

    // Cold (post-detach/prime), warm history=2, and warm history=3 must all read the exact same pooled price.
    const price_cold = p_cold.price(&.{ 0, 2, 2 }) orelse return error.TestUnexpectedResult;
    const price_h2 = p_h2.price(&.{ 0, 2, 2 }) orelse return error.TestUnexpectedResult;
    const price_h3 = p_h3.price(&.{ 0, 2, 2 }) orelse return error.TestUnexpectedResult;
    try testing.expectApproxEqAbs(price_cold.ms, price_h2.ms, 1e-4);
    try testing.expectApproxEqAbs(price_cold.ms, price_h3.ms, 1e-4);
    try testing.expectApproxEqAbs(price_cold.mean_upper_ms.?, price_h3.mean_upper_ms.?, 1e-4);

    // Simulate detached -> prime -> speculative round (history=3) transition:
    // decision MUST stay {0,2,2} across all three states without ping-ponging back to {0,0,0}.
    const d_cold = planTickDecision(&p_cold, active, &rows);
    try testing.expectEqualSlices(u8, &.{ 0, 2, 2 }, d_cold.decision.widths[0..3]);
    const sig = plannerGroupSig(active);
    for (active, d_cold.decision.widths[0..3]) |slot, w| {
        const dec = slot.ensureDecoding();
        dec.planner_last_width = w;
        dec.planner_last_group_sig = sig;
    }
    const d_h3 = planTickDecision(&p_h3, active, &rows);
    try testing.expectEqualSlices(u8, &.{ 0, 2, 2 }, d_h3.decision.widths[0..3]);
    const d_h2 = planTickDecision(&p_h2, active, &rows);
    try testing.expectEqualSlices(u8, &.{ 0, 2, 2 }, d_h2.decision.widths[0..3]);

    // PlannerPrices.init on a detached slot (gen.mtp == null, slot.model.mtp != null) must match attached geometry.
    if (comptime @import("arch/drafter.zig").Drafter.has("qwen4")) {
        r.xfm.config = .{ .model_type = "qwen4_exp" };
        r.model.mtp = MtpHeadRef.of("qwen4", &r.xfm);
        for (active) |slot| {
            slot.enable_mtp = true;
            slot.moe_seq_offset = 4096;
            slot.decodeState().?.xfm = &r.xfm;
            slot.decodeState().?.sampling = .{ .temperature = 0 };
            slot.decodeState().?.mtp_hist_stash = null;
            slot.decodeState().?.mtp_cache = null;
            slot.decodeState().?.mtp = MtpHeadRef.of("qwen4", &r.xfm);
        }
        const attached = PlannerPrices.init(active);
        active[1].decodeState().?.mtp = null;
        const detached = PlannerPrices.init(active);
        try testing.expectEqual(attached.keyFor(active, &.{ 0, 2, 2 }), detached.keyFor(active, &.{ 0, 2, 2 }));
    }
}

test "planTickDecision uses planner_last_width for switching hysteresis to suppress noisy width flips" {
    var r: ProbeRows = .{};
    r.init();
    const active = r.slots[0..2];
    const table = &r.xfm.spec.mtp_group_cost;
    var prices = r.prices(2, 2);

    var hist: Planner.History = .{};
    for (0..100) |_| hist.observe(2, 2);
    const rows: [2]Planner.Row = @splat(.{ .history = &hist, .cap = 2, .latency_ms = 250 });
    const sig = plannerGroupSig(active);
    for (active) |slot| {
        slot.decodeState().?.mtp_planner_probes = Planner.CALIBRATION_DONE;
        const dec = slot.ensureDecoding();
        dec.planner_last_width = 1;
        dec.planner_last_group_sig = sig;
    }

    // Plain = 20 ms (100 tok/s); {1,1} = 30 ms (~132.3 tok/s); {1,2} = 36.7 ms (~135.0 tok/s, +2% < 4% hysteresis);
    // {2,2} = 55 ms (~108 tok/s) so interpolatedPrice does not extrapolate a faster unobserved {2,2}.
    for (0..3) |_| {
        _ = table.observeShape(prices.keyFor(active, &.{ 0, 0 }), 20.0, &.{ 1, 1 }, .round);
        _ = table.observeShape(prices.keyFor(active, &.{ 1, 1 }), 30.0, &.{ 2, 2 }, .round);
        _ = table.observeShape(prices.keyFor(active, &.{ 1, 2 }), 36.7, &.{ 2, 3 }, .round);
        _ = table.observeShape(prices.keyFor(active, &.{ 2, 2 }), 55.0, &.{ 3, 3 }, .round);
    }
    const held = planTickDecision(&prices, active, &rows);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, held.decision.widths[0..2]);

    // Reordering the same group keeps the exact same signature and still holds {1,1}.
    var swapped = [_]*Slot{ active[1], active[0] };
    try testing.expectEqual(sig, plannerGroupSig(&swapped));
    const held_swapped = planTickDecision(&prices, &swapped, &rows);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, held_swapped.decision.widths[0..2]);

    // Stale `planner_last_width` from a different group size/membership (e.g. c=3 -> c=2) must NOT hold {1,1};
    // `MtpGroupCostTable` keys by multiset so symmetric `{2,1}` and `{1,2}` tie and the planner assigns index 0 first.
    const stale_sig = plannerGroupSig(r.slots[0..3]);
    for (active) |slot| slot.ensureDecoding().planner_last_group_sig = stale_sig;
    const fresh_after_membership_change = planTickDecision(&prices, active, &rows);
    try testing.expectEqualSlices(u8, &.{ 2, 1 }, fresh_after_membership_change.decision.widths[0..2]);

    // Restore current group signature and verify a > 4% challenger ({2,2}) switches cleanly.
    for (active) |slot| slot.ensureDecoding().planner_last_group_sig = sig;
    table.* = .{};
    for (0..3) |_| {
        _ = table.observeShape(prices.keyFor(active, &.{ 0, 0 }), 20.0, &.{ 1, 1 }, .round);
        _ = table.observeShape(prices.keyFor(active, &.{ 1, 1 }), 30.0, &.{ 2, 2 }, .round);
        _ = table.observeShape(prices.keyFor(active, &.{ 2, 2 }), 40.0, &.{ 3, 3 }, .round);
    }
    const switched = planTickDecision(&prices, active, &rows);
    try testing.expectEqualSlices(u8, &.{ 2, 2 }, switched.decision.widths[0..2]);
}

test "memoized shape summaries answer the planner's comparisons bit-identically to the row scans they replace" {
    var table: group_cost_mod.Table = .{};
    var shapes: [6]group_cost_mod.GroupShape = undefined;
    // Plain: same rows, a different per-row KV bucket, and a colder sampling mode.
    shapes[0] = .{ .n = 2, .kv_format = 8, .head_format = 8 };
    shapes[0].rows[0] = group_cost_mod.GroupShape.row(0, 0, 0, 3, 0, 0, 8);
    shapes[0].rows[1] = group_cost_mod.GroupShape.row(0, 0, 0, 4, 0, 0, 8);
    shapes[1] = shapes[0];
    shapes[1].rows[0] = group_cost_mod.GroupShape.row(0, 0, 0, 6, 0, 0, 8);
    // Plain with a mode the first shape does not carry.
    shapes[2] = shapes[0];
    shapes[2].rows[0] = group_cost_mod.GroupShape.row(0, 0, 0, 3, 0, 0, 0);
    // Recurring, cold first history, and a wider recurring shape.
    shapes[3] = .{ .n = 2, .kv_format = 8, .head_format = 8 };
    shapes[3].rows[0] = group_cost_mod.GroupShape.row(2, 2, 2, 3, 1, 2, 1);
    shapes[3].rows[1] = group_cost_mod.GroupShape.row(3, 3, 3, 4, 2, 3, 1);
    shapes[4] = shapes[3];
    shapes[4].rows[0] = group_cost_mod.GroupShape.row(2, 2, 2, 3, 1, 1, 1);
    shapes[5] = shapes[3];
    shapes[5].rows[1] = group_cost_mod.GroupShape.row(4, 4, 4, 4, 2, 3, 1);
    for (shapes, 0..) |shape, i| {
        _ = table.observeShape(shape, 40 + @as(f32, @floatFromInt(i)), &.{ 1, 1 }, .round);
    }

    for (shapes) |shape| {
        const query = ShapeQuery.of(&shape);
        const meta = query.meta;
        try testing.expectEqual(referenceWidth(&shape), meta.width);
        try testing.expectEqual(referenceSumDrafts(&shape), meta.sum_drafts);
        try testing.expectEqual(referenceMaxPart(&shape, 24), meta.max_part24);
        try testing.expectEqual(referenceMaxPart(&shape, 32), meta.max_part32);
        try testing.expectEqual(referenceSpecMode(&shape), meta.spec_mode);
        try testing.expectEqual(referenceHasColdSpecRow(&shape), meta.has_cold_spec);
        try testing.expectEqual(shape.n, meta.n);
        for (&table.shapes) |*entry| {
            if (entry.cell.n == 0) continue;
            // The pooled predicates leave the format and padding gates to their callers; the reference
            // scans keep them, so fold them in before comparing.
            const geometry_same = query.shape.n == entry.shape.n and
                query.shape.kv_format == entry.shape.kv_format and
                query.shape.head_format == entry.shape.head_format and
                query.shape.padding == entry.shape.padding;
            try testing.expectEqual(
                geometry_same and plannerPlainInputSameReference(&query.shape, &entry.shape),
                plannerPlainInputSame(&query.meta, &entry.metaFor()),
            );
            try testing.expectEqual(
                geometry_same and plannerRecurringInputSameReference(&query.shape, &entry.shape),
                plannerRecurringInputSame(&query.meta, &entry.metaFor()),
            );
        }
    }
}

test "PlannerPrices.probeEstimate: cold head history prices from warm pool and only standing samples bind" {
    var xfm: Trunk = undefined;
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    var model: LoadedModel = undefined;
    model.handle = arch_handle.fixtureHandle(&xfm);
    var slots_storage: [4]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, &model));
    var slots: [4]*Slot = undefined;
    for (&slots_storage, 0..) |*slot, i| {
        slot.bindCtxForTest();
        slot.model = &model;
        slots[i] = slot;
    }
    var warm = group_cost_mod.GroupShape{ .n = 4, .kv_format = 8, .head_format = 8 };
    @memset(warm.rows[0..4], group_cost_mod.GroupShape.row(1, 1, 1, 2, 1, 2, 1));
    var cold = group_cost_mod.GroupShape{ .n = 4, .kv_format = 8, .head_format = 8 };
    @memset(cold.rows[0..4], group_cost_mod.GroupShape.row(1, 1, 1, 2, 1, 1, 1));
    var prices = PlannerPrices{ .slots = &slots, .geometry = cold };
    const plain = Planner.Price{ .ms = 27, .variance = 1, .samples = 10 };

    // 1. Single (non-standing) warm sample still prices the probe from the pool, but MUST NOT bind.
    _ = xfm.spec.mtp_group_cost.observeShape(warm, 75, &.{ 1, 1, 1, 1 }, .round);
    const est_one_direct = prices.probeEstimate(&.{ 1, 1, 1, 1 }, plain);
    try testing.expect(!est_one_direct.binding);
    try testing.expect(est_one_direct.ms >= 75);
    const est_one_scaled = prices.probeEstimate(&.{ 2, 2, 2, 2 }, plain);
    try testing.expect(!est_one_scaled.binding);
    try testing.expect(est_one_scaled.ms > 100);

    // 2. Once standing (MIN_SAMPLES fresh rounds), cold head history still hits the warm pool and binds.
    for (0..Planner.MIN_SAMPLES - 1) |_| _ = xfm.spec.mtp_group_cost.observeShape(warm, 75, &.{ 1, 1, 1, 1 }, .round);
    const est_standing = prices.probeEstimate(&.{ 2, 2, 2, 2 }, plain);
    try testing.expect(est_standing.binding);
    try testing.expect(est_standing.ms > 100);

    // 3. Once stale past RESEED_GAP, the refusal lapses (`binding = false`).
    xfm.spec.mtp_group_cost.shape_seq +%= group_cost_mod.RESEED_GAP + 1;
    const est_stale = prices.probeEstimate(&.{ 1, 1, 1, 1 }, plain);
    try testing.expect(!est_stale.binding);
}

test "PlannerPrices.price: ignores sibling extrapolation in Planner.choose, propagates own-n variance, and keeps sibling probe estimates non-binding" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    var model: LoadedModel = undefined;
    model.handle = arch_handle.fixtureHandle(&xfm);

    var slots_storage: [8]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, &model));
    var slots: [8]*Slot = undefined;
    for (&slots_storage, 0..) |*slot, i| {
        slot.bindCtxForTest();
        slot.model = &model;
        var gen: Generator = undefined;
        gen.max_tokens = 256;
        gen.completion_tokens = 10;
        gen.mtp_planner_probes = Planner.CALIBRATION_WIDE_START;
        gen.mtp_planner_probes_n = 0;
        gen.mtp_planner_probes_kv = 0xff;
        gen.mtp_planner_recovery = .{};
        _ = slot.installDecodeState(gen);
        slots[i] = slot;
    }

    // Only 2-row plain is measured (20 ms); 8-row plain has not been measured yet.
    for (1..4) |clk| _ = xfm.spec.group_size_cost.observe(2, 20.0, @intCast(clk));
    try testing.expect(xfm.spec.group_size_cost.tick(8) == null);

    var spec8 = group_cost_mod.GroupShape{ .n = 8, .kv_format = 8, .head_format = 8 };
    @memset(spec8.rows[0..8], group_cost_mod.GroupShape.row(2, 2, 2, 2, 1, 2, 1));
    for (0..Planner.MIN_SAMPLES) |_| {
        _ = xfm.spec.mtp_group_cost.observeShape(spec8, 35.0, &.{ 2, 2, 2, 2, 1, 1, 1, 1 }, .round);
    }

    var geom = group_cost_mod.GroupShape{ .n = 8, .kv_format = 8, .head_format = 8 };
    @memset(geom.rows[0..8], group_cost_mod.GroupShape.row(0, 0, 0, 2, 1, 2, 1));
    var prices = PlannerPrices{ .slots = &slots, .geometry = geom };

    var hist: Planner.History = .{};
    for (0..10) |_| hist.observe(2, 1);
    var rows: [8]Planner.Row = @splat(.{ .history = &hist, .cap = 4, .latency_ms = 50.0 });

    // Without an own-8 plain tick, `Planner.choose` stays plain rather than committing on a 4x sibling seed.
    const decision = Planner.choose(&rows, &prices);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0, 0, 0, 0, 0 }, decision.widths[0..8]);

    // `planProbe` still probes on the sibling seed and must not binding-refuse a width-4 probe scaled from
    // standing width-2 (35 ms) against the 80 ms sibling seed when latency_ms is 50 ms.
    var probe_dec = decision;
    try testing.expect(planProbe(&prices, &slots, &rows, &probe_dec, .calibrate));
    try testing.expectEqualSlices(u8, &.{ 4, 4, 4, 4, 4, 4, 4, 4 }, probe_dec.widths[0..8]);
    try testing.expectEqual(Planner.CALIBRATION_WIDE_START, slots[0].decodeState().?.mtp_planner_probes);

    // Once own-8 plain is measured with non-zero variance, `price` returns it with variance intact
    // and an SEM-tightened `mean_lower_ms` (matching `Table.sample`, not a full 2*sigma sample bound).
    _ = xfm.spec.group_size_cost.observe(8, 28.0, 4);
    _ = xfm.spec.group_size_cost.observe(8, 30.0, 5);
    _ = xfm.spec.group_size_cost.observe(8, 32.0, 6);
    const own_cell = xfm.spec.group_size_cost.tick(8).?;
    const own_plain = prices.price(&.{ 0, 0, 0, 0, 0, 0, 0, 0 }).?;
    try testing.expect(own_plain.variance > 0);
    try testing.expectEqual(own_cell.variance, own_plain.variance);
    const want_lower = own_cell.ms - 2 * @sqrt(own_cell.variance * own_cell.mean_weight_sq);
    try testing.expectApproxEqAbs(want_lower, own_plain.mean_lower_ms.?, 1e-4);
    try testing.expect(own_plain.mean_lower_ms.? > own_cell.ms - 2 * @sqrt(own_cell.variance));
    // Interpolated price uses `plain`'s SEM (via `mean_lower_ms`) rather than raw single-sample stddev.
    const interp = prices.interpolatedPrice(&.{ 1, 1, 1, 1, 1, 1, 1, 1 }, own_plain).?;
    const raw_upper = interp.ms + 2 * @sqrt(own_plain.variance);
    try testing.expect(interp.mean_upper_ms.? < raw_upper);
}

test "observeGroupRound records only verified chain.m depths in mtp_pooled_acceptance" {
    const drafter_arch = @import("arch/drafter.zig");
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    xfm.spec = .{ .round_cost = .{ .layout = .long } };
    const head_ref: generate_mod.MtpHeadRef = if (comptime drafter_arch.Drafter.has("qwen4"))
        generate_mod.MtpHeadRef.of("qwen4", &xfm)
    else if (comptime drafter_arch.Drafter.has("dsv41"))
        generate_mod.MtpHeadRef.of("dsv41", &xfm)
    else if (comptime drafter_arch.Drafter.has("hy4flash"))
        generate_mod.MtpHeadRef.of("hy4flash", &xfm)
    else if (comptime drafter_arch.Drafter.has("step5"))
        generate_mod.MtpHeadRef.of("step5", &xfm)
    else
        return error.SkipZigTest;

    var model: LoadedModel = undefined;
    model.handle = arch_handle.fixtureHandle(&xfm);

    var slot = Slot.initForTest(testing.io, testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.state = .decoding;
    slot.ensureDecoding().planner_price_transition = false;
    slot.ensureDecoding().planner_plain_transition = false;

    var gen: Generator = undefined;
    gen.work_epoch = 1;
    gen.epoch_moved = false;
    gen.completion_tokens = 10;
    gen.mtp = head_ref;
    gen.sampling = .{ .temperature = 0 };
    gen.mtp_planner_probe = false;
    gen.mtp_planner_recovering = false;
    gen.mtp_planner_recovery = .{};
    gen.mtp_planner_probes = 0;
    _ = slot.installDecodeState(gen);

    var st: mtp_round.MtpRoundState = undefined;
    st.plain_rider = false;
    st.retained = 3; // anchor token + 2 accepted verified drafts
    st.verify_len = 3;
    st.moe_seq_offset_snap = 100;
    st.chain = undefined;
    st.chain.lookup = false;
    st.chain.m = 2;
    st.chain.n_drafted = 4;
    st.chain.off0 = 100;
    st.chain.head_input_rows = 2;
    st.chain.plan = .{ .m_lo = 2, .m_hi = 4, .tau_ln = 0, .width_trial = false };
    st.chain.conf_arrs = null;
    st.chain.q_probs = null;

    var sw = io_util.Stopwatch.init(testing.io);
    while (sw.read() == 0) {}
    var live = [_]*Slot{&slot};
    const states = [_]mtp_round.MtpRoundState{st};
    observeGroupRound(&live, &states, 1, &sw, moe_gqmv.mtp_head_row_dispatches);

    try testing.expectEqual(@as(u16, 1), xfm.spec.mtp_pooled_acceptance.trials[0]);
    try testing.expectEqual(@as(u16, 1), xfm.spec.mtp_pooled_acceptance.accepted[0]);
    try testing.expectEqual(@as(u16, 1), xfm.spec.mtp_pooled_acceptance.trials[1]);
    try testing.expectEqual(@as(u16, 1), xfm.spec.mtp_pooled_acceptance.accepted[1]);
    try testing.expectEqual(@as(u16, 0), xfm.spec.mtp_pooled_acceptance.trials[2]);
    try testing.expectEqual(@as(u16, 0), xfm.spec.mtp_pooled_acceptance.trials[3]);
}

test "4->3 group shrink after CALIBRATION_DONE calibrates rows=3 and engages MTP instead of deadlocking plain" {
    const saved_block_logged = planner_calibration_block_logged;
    const saved_d2_logged = planner_depth_two_reject_logged;
    defer {
        planner_calibration_block_logged = saved_block_logged;
        planner_depth_two_reject_logged = saved_d2_logged;
    }
    planner_depth_two_reject_logged = false;

    var r: ProbeRows = .{};
    r.init();
    const table = &r.xfm.spec.mtp_group_cost;
    const size_table = &r.xfm.spec.group_size_cost;

    var hist: Planner.History = .{};
    for (0..12) |_| hist.observe(4, 3);
    const rows4: [4]Planner.Row = @splat(.{ .history = &hist, .cap = 4, .latency_ms = 250 });
    const rows3: [3]Planner.Row = @splat(.{ .history = &hist, .cap = 4, .latency_ms = 250 });

    // 1. Calibrate and settle rows=4 at kv=2 (`probes == CALIBRATION_DONE` on all 4 slots).
    var prices4 = r.prices(4, 2);
    for (0..3) |k| {
        _ = size_table.observe(4, 58.0, @intCast(k + 1));
        _ = table.observeShape(prices4.keyFor(r.slots[0..4], &.{ 0, 0, 0, 0 }), 58.0, &.{ 1, 1, 1, 1 }, .round);
        _ = table.observeShape(prices4.keyFor(r.slots[0..4], &.{ 2, 2, 2, 2 }), 110.0, &.{ 3, 3, 3, 3 }, .round);
        _ = table.observeShape(prices4.keyFor(r.slots[0..4], &.{ 4, 4, 4, 4 }), 150.0, &.{ 4, 4, 4, 4 }, .round);
    }
    for (0..4) |i| r.probes(i).* = Planner.CALIBRATION_DONE;
    const p4 = planTickDecision(&prices4, r.slots[0..4], &rows4);
    try testing.expect(!p4.probe);
    try testing.expect(p4.decision.widths[0] > 0);
    for (0..4) |i| try testing.expectEqual(@as(u8, 4), r.slots[i].decodeState().?.mtp_planner_probes_n);

    // 2. Slot 3 finishes: surviving 3 slots transition 4 -> 3 with NO rows=3 entries yet.
    //    (Use kv=3 for rows=3 so cross-n interpolation from kv=2 cannot mask probe exhaustion.)
    var geom3 = group_cost_mod.GroupShape{ .n = 3, .kv_format = 8, .head_format = 8 };
    @memset(geom3.rows[0..3], group_cost_mod.GroupShape.row(1, 1, 1, 3, 1, 2, 1));
    var prices3 = PlannerPrices{ .slots = r.slots[0..3], .geometry = geom3 };

    const first3 = planTickDecision(&prices3, r.slots[0..3], &rows3);
    // Must reset probes for n=3 and immediately launch stage-1 calibration probe via plainFromSize(3),
    // without falsely logging `depth-two rejected`.
    try testing.expect(first3.probe);
    try testing.expect(!first3.recovering);
    try testing.expectEqualSlices(u8, &.{ 2, 2, 2 }, first3.decision.widths[0..3]);
    try testing.expect(!planner_depth_two_reject_logged);
    for (0..3) |i| {
        try testing.expectEqual(@as(u8, 0), r.probes(i).*);
        try testing.expectEqual(@as(u8, 3), r.slots[i].decodeState().?.mtp_planner_probes_n);
        try testing.expectEqual(@as(u8, 3), r.slots[i].decodeState().?.mtp_planner_probes_kv);
    }

    // 3. Fold 3 stage-1 probe rounds of {2,2,2} (plain(3) still unmeasured) -> stage-2 probes {4,4,4}.
    for (0..3) |_| {
        _ = table.observeShape(prices3.keyFor(r.slots[0..3], &.{ 2, 2, 2 }), 88.0, &.{ 3, 3, 3 }, .round);
        for (0..3) |i| r.probes(i).* += 1;
    }
    const wide3 = planTickDecision(&prices3, r.slots[0..3], &rows3);
    try testing.expect(wide3.probe);
    try testing.expectEqualSlices(u8, &.{ 4, 4, 4 }, wide3.decision.widths[0..3]);
    try testing.expect(!planner_depth_two_reject_logged);

    // 4. Fold 3 stage-2 probe rounds of {4,4,4} + 3 plain(3) ticks -> choose() engages MTP!
    for (0..3) |k| {
        _ = table.observeShape(prices3.keyFor(r.slots[0..3], &.{ 4, 4, 4 }), 112.0, &.{ 4, 4, 4 }, .round);
        _ = size_table.observe(3, 46.0, @intCast(k + 10));
        _ = table.observeShape(prices3.keyFor(r.slots[0..3], &.{ 0, 0, 0 }), 46.0, &.{ 1, 1, 1 }, .round);
        for (0..3) |i| r.probes(i).* += 1;
    }
    const steady3 = planTickDecision(&prices3, r.slots[0..3], &rows3);
    try testing.expect(!steady3.probe);
    try testing.expectEqualSlices(u8, &.{ 4, 4, 4 }, steady3.decision.widths[0..3]);
}

test "2->1 group shrink after CALIBRATION_DONE calibrates rows=1 instead of deadlocking in plain decode" {
    const saved_block_logged = planner_calibration_block_logged;
    const saved_d2_logged = planner_depth_two_reject_logged;
    defer {
        planner_calibration_block_logged = saved_block_logged;
        planner_depth_two_reject_logged = saved_d2_logged;
    }
    var r: ProbeRows = .{};
    r.init();
    const table = &r.xfm.spec.mtp_group_cost;
    const size_table = &r.xfm.spec.group_size_cost;

    var hist: Planner.History = .{};
    for (0..12) |_| hist.observe(4, 3);
    const rows2: [2]Planner.Row = @splat(.{ .history = &hist, .cap = 4, .latency_ms = 250 });
    const rows1: [1]Planner.Row = .{.{ .history = &hist, .cap = 4, .latency_ms = 250 }};

    // Calibrate rows=2 at kv=4 (slot 1 is longer than slot 0).
    var geom2 = group_cost_mod.GroupShape{ .n = 2, .kv_format = 8, .head_format = 8 };
    geom2.rows[0] = group_cost_mod.GroupShape.row(1, 1, 1, 1, 1, 2, 1);
    geom2.rows[1] = group_cost_mod.GroupShape.row(1, 1, 1, 4, 4, 2, 1);
    var prices2 = PlannerPrices{ .slots = r.slots[0..2], .geometry = geom2 };
    for (0..3) |k| {
        _ = size_table.observe(2, 34.0, @intCast(k + 1));
        _ = table.observeShape(prices2.keyFor(r.slots[0..2], &.{ 0, 0 }), 34.0, &.{ 1, 1 }, .round);
        _ = table.observeShape(prices2.keyFor(r.slots[0..2], &.{ 2, 2 }), 58.0, &.{ 3, 3 }, .round);
        _ = table.observeShape(prices2.keyFor(r.slots[0..2], &.{ 4, 4 }), 76.0, &.{ 4, 4 }, .round);
    }
    for (0..2) |i| r.probes(i).* = Planner.CALIBRATION_DONE;
    const p2 = planTickDecision(&prices2, r.slots[0..2], &rows2);
    try testing.expect(!p2.probe);
    try testing.expectEqual(@as(u8, 2), r.slots[0].decodeState().?.mtp_planner_probes_n);
    try testing.expectEqual(@as(u8, 4), r.slots[0].decodeState().?.mtp_planner_probes_kv);

    // Slot 1 finishes: slot 0 runs alone at rows=1, kv=1 (neither plain(1) nor spec(1) measured yet).
    var geom1 = group_cost_mod.GroupShape{ .n = 1, .kv_format = 8, .head_format = 8 };
    geom1.rows[0] = group_cost_mod.GroupShape.row(1, 1, 1, 1, 1, 2, 1);
    var prices1 = PlannerPrices{ .slots = r.slots[0..1], .geometry = geom1 };

    const first1 = planTickDecision(&prices1, r.slots[0..1], &rows1);
    try testing.expect(first1.probe);
    try testing.expect(!first1.recovering);
    try testing.expectEqualSlices(u8, &.{2}, first1.decision.widths[0..1]);
    try testing.expectEqual(@as(u8, 0), r.probes(0).*);
    try testing.expectEqual(@as(u8, 1), r.slots[0].decodeState().?.mtp_planner_probes_n);
    try testing.expectEqual(@as(u8, 1), r.slots[0].decodeState().?.mtp_planner_probes_kv);

    // Fold 3 stage-1 rounds of {2} (plain(1) still unmeasured) -> stage-2 probes {4}.
    for (0..3) |_| {
        _ = table.observeShape(prices1.keyFor(r.slots[0..1], &.{2}), 36.0, &.{3}, .round);
        r.probes(0).* += 1;
    }
    const stage2 = planTickDecision(&prices1, r.slots[0..1], &rows1);
    try testing.expect(stage2.probe);
    try testing.expectEqualSlices(u8, &.{4}, stage2.decision.widths[0..1]);

    // Fold 3 stage-2 rounds of {4} + 3 plain(1) ticks -> choose() selects MTP at rows=1.
    for (0..3) |k| {
        _ = table.observeShape(prices1.keyFor(r.slots[0..1], &.{4}), 46.0, &.{4}, .round);
        _ = size_table.observe(1, 22.0, @intCast(k + 10));
        _ = table.observeShape(prices1.keyFor(r.slots[0..1], &.{0}), 22.0, &.{1}, .round);
        r.probes(0).* += 1;
    }
    const steady1 = planTickDecision(&prices1, r.slots[0..1], &rows1);
    try testing.expect(!steady1.probe);
    try testing.expectEqualSlices(u8, &.{3}, steady1.decision.widths[0..1]);
    try testing.expect(steady1.decision.rate > steady1.decision.plain_rate);
}

test "cohort transitions never infinite-probe an already measured unprofitable or standing-refused group size" {
    const saved_block_logged = planner_calibration_block_logged;
    const saved_d2_logged = planner_depth_two_reject_logged;
    defer {
        planner_calibration_block_logged = saved_block_logged;
        planner_depth_two_reject_logged = saved_d2_logged;
    }
    var r: ProbeRows = .{};
    r.init();
    const table = &r.xfm.spec.mtp_group_cost;

    var low_hist: Planner.History = .{};
    for (0..20) |_| low_hist.observe(4, 0);
    const rows4: [4]Planner.Row = @splat(.{ .history = &low_hist, .cap = 4, .latency_ms = 100 });
    const rows3: [3]Planner.Row = @splat(.{ .history = &low_hist, .cap = 4, .latency_ms = 100 });

    var prices4 = r.prices(4, 2);
    var prices3 = r.prices(3, 2);

    // 1. Already measured and unprofitable at rows=3 ({2,2,2} and {4,4,4} both trusted, 0% acceptance).
    for (0..3) |_| {
        _ = table.observeShape(prices4.keyFor(r.slots[0..4], &.{ 0, 0, 0, 0 }), 30.0, &.{ 1, 1, 1, 1 }, .round);
        _ = table.observeShape(prices4.keyFor(r.slots[0..4], &.{ 2, 2, 2, 2 }), 70.0, &.{ 1, 1, 1, 1 }, .round);
        _ = table.observeShape(prices4.keyFor(r.slots[0..4], &.{ 4, 4, 4, 4 }), 95.0, &.{ 1, 1, 1, 1 }, .round);
        _ = table.observeShape(prices3.keyFor(r.slots[0..3], &.{ 0, 0, 0 }), 25.0, &.{ 1, 1, 1 }, .round);
        _ = table.observeShape(prices3.keyFor(r.slots[0..3], &.{ 2, 2, 2 }), 60.0, &.{ 1, 1, 1 }, .round);
        _ = table.observeShape(prices3.keyFor(r.slots[0..3], &.{ 4, 4, 4 }), 85.0, &.{ 1, 1, 1 }, .round);
    }
    for (0..4) |i| {
        r.probes(i).* = Planner.CALIBRATION_DONE;
        r.slots[i].decodeState().?.mtp_planner_probes_n = 4;
        r.slots[i].decodeState().?.mtp_planner_probes_kv = 2;
        r.slots[i].decodeState().?.completion_tokens = 10;
    }

    // Oscillating 4 -> 3 -> 4 -> 3 must launch ZERO probes.
    for (0..3) |_| {
        const d3 = planTickDecision(&prices3, r.slots[0..3], &rows3);
        try testing.expect(!d3.probe);
        try testing.expectEqualSlices(u8, &.{ 0, 0, 0 }, d3.decision.widths[0..3]);
        for (0..3) |i| try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(i).*);

        const d4 = planTickDecision(&prices4, r.slots[0..4], &rows4);
        try testing.expect(!d4.probe);
        try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, d4.decision.widths[0..4]);
    }

    // 2. Standing-refused at rows=3 ({2,2,2} = 130 ms > 100 ms latency_ms; {4,4,4} never measured).
    table.* = .{};
    for (0..3) |_| {
        _ = table.observeShape(prices3.keyFor(r.slots[0..3], &.{ 0, 0, 0 }), 25.0, &.{ 1, 1, 1 }, .round);
        _ = table.observeShape(prices3.keyFor(r.slots[0..3], &.{ 2, 2, 2 }), 130.0, &.{ 3, 3, 3 }, .round);
    }
    for (0..3) |i| {
        r.probes(i).* = Planner.CALIBRATION_DONE;
        r.slots[i].decodeState().?.mtp_planner_probes_n = 4;
        r.slots[i].decodeState().?.mtp_planner_probes_kv = 2;
    }
    const refused1 = planTickDecision(&prices3, r.slots[0..3], &rows3);
    try testing.expect(!refused1.probe);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0 }, refused1.decision.widths[0..3]);
    for (0..3) |i| {
        try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(i).*);
        try testing.expectEqual(@as(u8, 3), r.slots[i].decodeState().?.mtp_planner_probes_n);
    }
    // Subsequent tick at rows=3 stays quiet with zero probes.
    const refused2 = planTickDecision(&prices3, r.slots[0..3], &rows3);
    try testing.expect(!refused2.probe);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0 }, refused2.decision.widths[0..3]);
}

test "same-n KV bucket crossing and growing group transitions re-calibrate unmeasured cohorts" {
    const saved_block_logged = planner_calibration_block_logged;
    const saved_d2_logged = planner_depth_two_reject_logged;
    defer {
        planner_calibration_block_logged = saved_block_logged;
        planner_depth_two_reject_logged = saved_d2_logged;
    }
    var r: ProbeRows = .{};
    r.init();
    const table = &r.xfm.spec.mtp_group_cost;
    const size_table = &r.xfm.spec.group_size_cost;

    var hist: Planner.History = .{};
    for (0..12) |_| hist.observe(4, 3);
    const rows2: [2]Planner.Row = @splat(.{ .history = &hist, .cap = 4, .latency_ms = 250 });
    const rows4: [4]Planner.Row = @splat(.{ .history = &hist, .cap = 4, .latency_ms = 250 });

    // 1. Growing group 2 -> 4: slots 0..1 finished calibration at n=2, slots 2..3 join at n=4 (unmeasured).
    var prices2 = r.prices(2, 2);
    for (0..3) |k| {
        _ = size_table.observe(2, 34.0, @intCast(k + 1));
        _ = table.observeShape(prices2.keyFor(r.slots[0..2], &.{ 0, 0 }), 34.0, &.{ 1, 1 }, .round);
        _ = table.observeShape(prices2.keyFor(r.slots[0..2], &.{ 2, 2 }), 58.0, &.{ 3, 3 }, .round);
    }
    for (0..2) |i| r.probes(i).* = Planner.CALIBRATION_DONE;
    _ = planTickDecision(&prices2, r.slots[0..2], &rows2);
    try testing.expectEqual(@as(u8, 2), r.slots[0].decodeState().?.mtp_planner_probes_n);

    var prices4 = r.prices(4, 2);
    for (2..4) |i| r.probes(i).* = Planner.CALIBRATION_DONE;
    r.slots[2].decodeState().?.mtp_planner_probes_n = 2;
    r.slots[3].decodeState().?.mtp_planner_probes_n = 2;
    const grown = planTickDecision(&prices4, r.slots[0..4], &rows4);
    try testing.expect(grown.probe);
    try testing.expectEqualSlices(u8, &.{ 2, 2, 2, 2 }, grown.decision.widths[0..4]);
    for (0..4) |i| {
        try testing.expectEqual(@as(u8, 0), r.probes(i).*);
        try testing.expectEqual(@as(u8, 4), r.slots[i].decodeState().?.mtp_planner_probes_n);
    }

    // 2. Same-n KV bucket crossing: n=4 calibrated at kv=2, then advances to kv=3 (unmeasured spec).
    for (0..3) |k| {
        _ = size_table.observe(4, 58.0, @intCast(k + 10));
        _ = table.observeShape(prices4.keyFor(r.slots[0..4], &.{ 2, 2, 2, 2 }), 110.0, &.{ 3, 3, 3, 3 }, .round);
    }
    for (0..4) |i| {
        r.probes(i).* = Planner.CALIBRATION_DONE;
        r.slots[i].decodeState().?.mtp_planner_probes_n = 4;
        r.slots[i].decodeState().?.mtp_planner_probes_kv = 2;
    }
    var geom4_kv3 = group_cost_mod.GroupShape{ .n = 4, .kv_format = 8, .head_format = 8 };
    @memset(geom4_kv3.rows[0..4], group_cost_mod.GroupShape.row(1, 1, 1, 3, 1, 2, 1));
    var prices4_kv3 = PlannerPrices{ .slots = r.slots[0..4], .geometry = geom4_kv3 };
    const crossed = planTickDecision(&prices4_kv3, r.slots[0..4], &rows4);
    try testing.expect(crossed.probe);
    try testing.expectEqualSlices(u8, &.{ 2, 2, 2, 2 }, crossed.decision.widths[0..4]);
    for (0..4) |i| {
        try testing.expectEqual(@as(u8, 0), r.probes(i).*);
        try testing.expectEqual(@as(u8, 3), r.slots[i].decodeState().?.mtp_planner_probes_kv);
    }
}

test "plannerVerifyRows sums 1 + planned width per positive slot" {
    var r: ProbeRows = .{};
    r.init();
    r.slots[0].decodeState().?.mtp_planner_width = 2;
    r.slots[1].decodeState().?.mtp_planner_width = 4;
    r.slots[2].decodeState().?.mtp_planner_width = null;
    try testing.expectEqual(@as(usize, 0), plannerVerifyRows(&.{}));
    try testing.expectEqual(@as(usize, 3 + 5 + 2), plannerVerifyRows(r.slots[0..3]));
}

test "8 to 7 to 6 drain uses a compatible sibling without a plain tick or a new probe" {
    var r: ProbeRows = .{};
    r.init();
    const table = &r.xfm.spec.mtp_group_cost;
    var hist: Planner.History = .{};
    for (0..16) |i| hist.observe(4, if (i == 0) 0 else 4);
    const rows: [8]Planner.Row = @splat(.{ .history = &hist, .cap = 4, .latency_ms = 250 });
    const zeros: [8]u8 = @splat(0);
    const wide: [8]u8 = @splat(4);
    const emitted: [8]u32 = @splat(1);
    for (0..8) |i| r.probes(i).* = Planner.CALIBRATION_DONE;
    for ([_]usize{ 6, 8 }) |n| {
        const prices = r.prices(n, 2);
        const ms: f32 = if (n == 6) 27 else 35;
        for (0..Planner.MIN_SAMPLES) |_| {
            _ = r.xfm.spec.group_size_cost.observe(n, ms, table.shape_seq);
            _ = table.observeShape(prices.keyFor(prices.slots, zeros[0..n]), ms, emitted[0..n], .round);
            _ = table.observeShape(prices.keyFor(prices.slots, wide[0..n]), ms + 7 * @as(f32, @floatFromInt(n)), emitted[0..n], .round);
        }
    }
    for ([_]usize{ 8, 7, 7, 6 }) |n| {
        var prices = r.prices(n, 2);
        if (n == 7) try testing.expect(prices.measuredPlain() == null);
        const plan = planTickDecision(&prices, r.slots[0..n], rows[0..n]);
        try testing.expect(!plan.probe);
        try testing.expect(plan.decision.plain_rate > 0);
        try testing.expectEqualSlices(u8, wide[0..n], plan.decision.widths[0..n]);
    }
    var wrong = r.prices(7, 2);
    wrong.geometry.kv_format = 4;
    try testing.expect(wrong.decisionPlain() == null);
}

test "drain baseline cannot bind a scaled probe refusal and same-size interpolation wins" {
    var r: ProbeRows = .{};
    r.init();
    r.measure(4, 0, 40);
    r.measure(4, 4, 240);
    for (0..Planner.MIN_SAMPLES) |_| _ = r.xfm.spec.group_size_cost.observe(4, 40, 0);
    var prices = r.prices(3, 2);
    const active = r.slots[0..3];
    const plain = prices.decisionPlain().?;
    try testing.expect(prices.measuredPlain() == null);
    prices.tick_plain = plain;
    const widths = [_]u8{ 4, 4, 4 };
    try testing.expect(prices.interpolatedPrice(&widths, plain).?.ms > 180);
    r.measure(3, 2, 80);
    try testing.expectApproxEqAbs(@as(f32, 135), prices.interpolatedPrice(&widths, plain).?.ms, 0.001);
    const history: Planner.History = .{};
    const rows: [3]Planner.Row = @splat(.{ .history = &history, .latency_ms = 90 });
    for (0..3) |i| r.probes(i).* = Planner.CALIBRATION_WIDE_START;
    var decision: Planner.Decision = .{ .n = 3 };
    try testing.expect(planProbe(&prices, active, &rows, &decision, .calibrate));
    try testing.expect(decision.upper_ms > 90);
    try testing.expectEqualSlices(u8, &widths, decision.widths[0..3]);
}

test "wide calibration at verify cap 64 steps from six through five to four" {
    const saved = planner_calibration_block_logged;
    defer planner_calibration_block_logged = saved;
    var r: ProbeRows = .{};
    r.init();
    r.measure(8, 0, 40);
    var prices = r.prices(8, 2);
    prices.verify_cap = 64;
    var history: Planner.History = .{};
    for (0..Planner.MIN_SAMPLES) |_| history.observe(2, 2);
    const rows: [8]Planner.Row = @splat(.{ .history = &history, .cap = 6, .latency_ms = 200 });
    for (0..8) |i| r.probes(i).* = Planner.CALIBRATION_WIDE_START;
    for ([_]u8{ 6, 5, 4 }) |w| {
        var decision: Planner.Decision = .{ .n = 8 };
        try testing.expect(planProbe(&prices, &r.slots, &rows, &decision, .calibrate));
        try testing.expect(std.mem.allEqual(u8, decision.widths[0..8], w));
        r.measure(8, w, 250);
    }
}

test "wide calibration records a full series after an unpriced transition" {
    var r: ProbeRows = .{};
    r.init();
    r.measure(1, 0, 20);
    var prices = r.prices(1, 2);
    prices.verify_cap = 64;
    var history: Planner.History = .{};
    for (0..Planner.MIN_SAMPLES) |_| history.observe(4, 4);
    const rows = [_]Planner.Row{.{ .history = &history, .cap = 6, .latency_ms = 200 }};
    const active = r.slots[0..1];
    const slot = active[0];
    const gen = slot.decodeState().?;
    gen.max_tokens = 32;
    gen.mtp_planner_probes = Planner.CALIBRATION_WIDE_START;
    const dec = slot.ensureDecoding();
    dec.planner_last_width = 2;
    slot.state = .decoding;
    gen.epoch_moved = false;
    const key = prices.keyFor(active, &.{6});
    for (0..Planner.MIN_SAMPLES + 1) |i| {
        const plan = planTickDecision(&prices, active, &rows);
        try testing.expect(plan.probe);
        const w = plan.decision.widths[0];
        try testing.expectEqual(@as(u8, 6), w);
        const transition = plannerPriceTransition(dec.planner_last_width, w, false);
        try testing.expectEqual(i == 0, transition);
        dec.planner_last_width = w;
        dec.planner_last_group_sig = 0;
        gen.mtp_planner_probe = true;
        const emitted: u32 = if (i == 1) 3 else 7;
        gen.completion_tokens += emitted;
        history.observe(6, emitted - 1);
        if (transition) {
            dec.planner_price_transition = true;
            var state: mtp_round.MtpRoundState = undefined;
            state.plain_rider = false;
            state.retained = emitted;
            var sw = io_util.Stopwatch.init(testing.io);
            observeGroupRound(active, &.{state}, 1, &sw, 0);
            try testing.expect(!dec.planner_price_transition);
            try testing.expectEqual(Planner.CALIBRATION_WIDE_START, r.probes(0).*);
        } else {
            recordRound(&r.xfm.spec.mtp_group_cost, key, 100, &.{emitted}, active);
        }
    }
    try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(0).*);
    try testing.expect(hasDirectSpecSample(&prices, active, &.{6}));
}

test "unprofitable depth five and six stay measured across 8 to 7 to 8" {
    const saved = planner_depth_two_reject_logged;
    defer planner_depth_two_reject_logged = saved;
    var r: ProbeRows = .{};
    r.init();
    var history: Planner.History = .{};
    for (0..20) |_| history.observe(6, 0);
    const rows: [8]Planner.Row = @splat(.{ .history = &history, .cap = 6, .latency_ms = 250 });
    for (0..8) |i| r.probes(i).* = Planner.CALIBRATION_DONE;
    for ([_]usize{ 8, 7 }) |n| {
        r.measure(n, 0, 30);
        r.measure(n, 2, 80);
        r.measure(n, if (n == 8) 6 else 5, 150);
    }
    for ([_]usize{ 8, 7, 8 }) |n| {
        var prices = r.prices(n, 2);
        prices.verify_cap = 64;
        const plan = planTickDecision(&prices, r.slots[0..n], rows[0..n]);
        try testing.expect(!plan.probe);
        try testing.expect(std.mem.allEqual(u8, plan.decision.widths[0..n], 0));
        for (0..n) |i| try testing.expectEqual(Planner.CALIBRATION_DONE, r.probes(i).*);
    }
}

test "interpolatedPrice anchors same-n interpolation on drainPlain latency_base_ms" {
    var r: ProbeRows = .{};
    r.init();
    // 2 -> 1 drain with stale low SizeTable(2) = 10 ms alongside tagged plain(2) = 100 ms.
    r.measure(2, 0, 100);
    r.measure(2, 4, 120);
    for (0..Planner.MIN_SAMPLES) |i| _ = r.xfm.spec.group_size_cost.observe(2, 10, @intCast(i));
    // After 3 drained ticks, direct spec(1, w=4) = 120 ms is measured while plain(1) is still unmeasured.
    r.measure(1, 4, 120);
    var prices = r.prices(1, 2);
    const dp = prices.decisionPlain() orelse return error.TestUnexpectedResult;
    try testing.expect(dp.ms < 10); // stale SizeTable tightened throughput floor
    try testing.expectApproxEqAbs(@as(f32, 100), dp.latency_base_ms.?, 0.01);
    // Same-n interpolation to w=1 (d_cand <= d_ref) must anchor on latency_base_ms (100 ms), NOT plain.ms (5 ms).
    const p1 = prices.interpolatedPrice(&.{1}, dp) orelse return error.TestUnexpectedResult;
    try testing.expectApproxEqAbs(@as(f32, 105), p1.ms, 0.01);
    // Invalid latency_base_ms must be rejected cleanly.
    var bad = dp;
    bad.latency_base_ms = std.math.nan(f32);
    try testing.expect(prices.interpolatedPrice(&.{1}, bad) == null);
}
