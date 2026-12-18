//! Step-5 as the scheduler sees it: joined plain and grouped speculative decode ticks up to
//! `step5_plan.joinedRows` via `group_sched.Runtime`, per-request seat lifecycle, SSD-first
//! write-through restore points, and D97 hosted narrow execution.
const std = @import("std");
const model = @import("../model.zig");
const api = @import("../tensor/api.zig");
const kv_quant = @import("../kv_quant.zig");
const step5_config = @import("step5_config.zig");
const step5_model = @import("step5_model.zig");
const step5_prefix = @import("step5_prefix.zig");
const step5_plan = @import("step5_plan.zig");
const step5_flags = @import("step5_flags.zig");
const step5_state = @import("step5_state.zig");
const step5_forward = @import("step5_forward.zig");
const step5_mtp = @import("step5_mtp.zig");
const step5_drafter = @import("step5_drafter.zig");
const arch_sched = @import("../arch/sched_types.zig");
const Slot = arch_sched.SlotView;
const group_policy = @import("../group_spec_policy.zig");
const group_sched = @import("../group_sched.zig");
const cooler_kit = @import("../arch/cooler_kit.zig");

var groups_on_for_test: bool = true;

pub fn initRequest(allocator: std.mem.Allocator, config: *const model.ModelConfig) !?step5_model.Request {
    if (step5_config.of(config)) |c| return step5_model.Request.initServed(allocator, c, @import("../billing/policy.zig").configuredKvQuantFor(config));
    return try step5_model.Request.init(allocator, 0);
}

pub fn checkKvQuant(_: *const model.ModelConfig, kv: kv_quant.KVQuantConfig) !void {
    if (step5_flags.storesKv(kv)) return;
    @import("../log.zig").err("step5_vl: KV at {s} {d} bits is not served: BF16, kv8, kv6, or kv4 affine\n", .{ @tagName(kv.scheme), kv.bits });
    return error.Step5KvWidthUnsupported;
}

const SchedSpec = struct {
    pub const arch_field = "step5";
    pub const arch_tag = .step5;
    pub const prefix_log_tag = "[step5-prefix]";
    pub const group_engaged_log = "[step5-groups] grouped MTP-3 engaged";
    pub const resident_note = "each row its own request's exact step; a next turn restores from the SSD tier";
    pub const Model = step5_model.Model;
    pub const Request = step5_model.Request;
    pub const Seg = step5_model.Model.Seg;
    pub const Group = step5_model.Model.Group;
    pub const Draft = step5_mtp.Draft;
    pub const prefix_mod = step5_prefix;
    pub const plan_mod = step5_plan;
    pub const state_mod = step5_state;
    pub const drafter_mod = step5_drafter;
    pub const max_concurrent_slots: usize = step5_forward.max_joined_slots;
    pub const verify_rows_max = step5_forward.verify_rows_max;
    pub const sample_joined_cap: usize = step5_forward.max_joined_slots;
    pub const ModelMissingErr = error.Step5ModelMissing;
    pub const NoRequestErr = error.Step5NoRequest;
    pub const NoGeneratorErr = error.Step5NoGenerator;
    pub const RowsWidthErr = error.Step5RowsWidth;

    pub const cost_policy: group_policy.CostPolicy = .{
        .resident = .{ .base_ms = 14.0, .row_ms = 2.8, .draft_ms = 4.5 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    pub fn expertCounts(config: *const model.ModelConfig) struct { experts: usize, top_k: usize } {
        return if (step5_config.ofPtr(config)) |s| .{ .experts = s.moe_num_experts, .top_k = s.moe_top_k } else .{ .experts = 0, .top_k = 0 };
    }

    pub fn defaultJoinedCap() usize {
        return @intCast(step5_forward.joinedRowsMax());
    }

    pub fn plainRowsCap(_: *step5_model.Model) usize {
        return step5_forward.max_joined_slots;
    }

    pub fn draftBlockLen(m: *const step5_model.Model) usize {
        if (m.mtp_layers > 0) return m.mtp_layers;
        return @min(@as(usize, m.config.num_nextn_predict_layers), step5_mtp.max_layers);
    }

    pub fn groupBudget(drafts: usize, cap: usize, slots: usize) usize {
        return step5_forward.groupRows(drafts, cap, slots);
    }

    pub fn lmHeadNaxEligible(m: *const step5_model.Model) bool {
        return m.lm_head.stq != null;
    }

    pub fn groupsOnForTest() bool {
        return groups_on_for_test;
    }

    pub fn incGroupTicksForTest() void {
        step5_state.group_ticks_for_test += 1;
    }

    pub fn prepareRestoreRequest(m: *step5_model.Model, slot: *Slot) void {
        const r = m.req();
        if (r.pos == 0 and !std.meta.eql(r.kv, slot.cache.config)) {
            r.kv = slot.cache.config;
            r.reset();
        }
    }

    pub fn extendRows(m: *step5_model.Model, segs: []const Seg) !api.Arr {
        return m.extendRows(segs);
    }

    pub fn extendGroups(m: *step5_model.Model, groups: []const Group) !api.Arr {
        return m.extendGroups(groups);
    }

    pub fn writeGroupBlock(m: *step5_model.Model, req: *step5_model.Request, joined: api.Arr, start: c_int, end: c_int, w_k: usize, s: api.Stream) !api.Arr {
        const cap_rows = @max(m.requestLogitsRows(), @as(c_int, @intCast(w_k)));
        return step5_model.writeGroupBlock(req, joined, start, end, cap_rows, s);
    }
};

const Kit = cooler_kit.CoolerSched(SchedSpec);
const max_rows: usize = group_policy.max_rows;
const cost_policy = SchedSpec.cost_policy;

pub const facts = Kit.facts;
pub const writeThrough = Kit.writeThrough;
pub const flushResident = Kit.flushResident;
pub const batches = Kit.batches;
pub const allowsHostedNarrow = Kit.allowsHostedNarrow;
pub const sampleJoinedRows = Kit.sampleJoinedRows;
pub const max_concurrent_slots = Kit.max_concurrent_slots;
pub const coolerRows = Kit.coolerRows;
pub const rowCap = Kit.rowCap;
pub const padsBatch = Kit.padsBatch;
pub const joined_rows_min = Kit.joined_rows_min;
pub const tickClass = Kit.tickClass;
pub const modelBatches = Kit.modelBatches;
pub const readyToBatch = Kit.readyToBatch;
pub const batchArm = Kit.batchArm;
pub const evalGroupVerdicts = Kit.evalGroupVerdicts;
pub const observeBatchedTick = Kit.observeBatchedTick;
pub const batchedForward = Kit.batchedForward;
pub const cancelledNeedsCheckpoints = Kit.cancelledNeedsCheckpoints;
pub const restoreTarget = Kit.restoreTarget;
pub const restorePause = Kit.restorePause;
pub const restoreResume = Kit.restoreResume;
pub const restoreEnd = Kit.restoreEnd;
pub const parkedBesideLive = Kit.parkedBesideLive;
pub const parkState = Kit.parkState;
pub const publishLive = Kit.publishLive;
pub const modelStateBytes = Kit.modelStateBytes;
pub const releaseParked = Kit.releaseParked;
pub const parkedStateBytes = Kit.parkedStateBytes;

test "step5 rows: resident Cooler joins up to joinedRowsMax, streamed joins with working-set headroom" {
    const want: usize = @intCast(step5_forward.joinedRowsMax());
    var config = model.ModelConfig{ .model_type = "step5_vl" };
    config.expert_resident = true;
    config.cooler.for_test = true;
    const resident = coolerRows(&config);
    try std.testing.expectEqual(want, resident.rows);
    try std.testing.expect(resident.note != null);
    try std.testing.expect(batches(&config));
    try std.testing.expectEqual(@as(?usize, @min(want, max_concurrent_slots)), rowCap(&config));
    try std.testing.expect(!padsBatch(&config));

    config.expert_resident = false;
    config.setOwnConfig(try step5_config.parseText(@import("step5_fixtures.zig").config));
    config.expert_cache_slots = 53;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&config).rows);
    try std.testing.expect(!batches(&config));
    config.expert_cache_slots = 64;
    try std.testing.expectEqual(@min(want, @as(usize, 2)), coolerRows(&config).rows);
    try std.testing.expect(batches(&config));
    config.expert_cache_slots = 128;
    try std.testing.expectEqual(@min(want, @as(usize, 5)), coolerRows(&config).rows);
    config.expert_cache_slots = 256;
    try std.testing.expectEqual(@min(want, @as(usize, 18)), coolerRows(&config).rows);
    config.expert_cache_slots = 320;
    try std.testing.expectEqual(@min(want, @as(usize, 35)), coolerRows(&config).rows);

    // On M5 NAX, Step-5 joins up to 64 total rows (c = 16 x 4 or 16 x 2 MTP-3 at the 32-row worked examples below) while capping concurrent slots at 16.
    {
        const scope = @import("sushi_exl3").device.forceMatrix(true);
        defer scope.end();
        var na_cfg = model.ModelConfig{ .model_type = "step5_vl", .expert_resident = true, .cooler = .{ .for_test = true } };
        try std.testing.expectEqual(@as(usize, 64), arch_sched.hwJoinedRowsMax());
        try std.testing.expectEqual(@as(usize, 64), coolerRows(&na_cfg).rows);
        try std.testing.expectEqual(@as(?usize, max_concurrent_slots), rowCap(&na_cfg));
        try std.testing.expectEqual(@as(usize, 16), max_concurrent_slots);
        try std.testing.expectEqual(@as(c_int, 64), step5_forward.joinedRowsMax());
        try std.testing.expectEqual(@as(usize, 4), step5_forward.groupRows(3, 32, 8));
        try std.testing.expectEqual(@as(usize, 2), step5_forward.groupRows(3, 32, 16));
        try std.testing.expectEqual(@as(usize, 1), step5_forward.groupRows(3, 32, 17));
        na_cfg.expert_resident = false;
        step5_config.set(&na_cfg, step5_config.of(&config));
        na_cfg.expert_cache_slots = 128;
        try std.testing.expectEqual(@as(usize, 5), coolerRows(&na_cfg).rows);
        na_cfg.expert_cache_slots = 256;
        try std.testing.expectEqual(@as(usize, 18), coolerRows(&na_cfg).rows);
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&na_cfg));
        na_cfg.expert_cache_slots = 320;
        try std.testing.expectEqual(@as(usize, 35), coolerRows(&na_cfg).rows);
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&na_cfg));
    }

    // SIMD machines join up to 16 rows and 16 concurrent slots via ROWS_SMAT.
    {
        const scope = @import("sushi_exl3").device.forceMatrix(false);
        defer scope.end();
        var simd_cfg = model.ModelConfig{ .model_type = "step5_vl", .expert_resident = true, .cooler = .{ .for_test = true } };
        try std.testing.expectEqual(@as(usize, 16), arch_sched.hwJoinedRowsMax());
        try std.testing.expectEqual(@as(usize, 16), coolerRows(&simd_cfg).rows);
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&simd_cfg));
        try std.testing.expectEqual(@as(c_int, 16), step5_forward.joinedRowsMax());
    }
}

test "step5 cost_policy pins resident/streamed priors and avoids cold-start c=4 streamed plain_gain lockout" {
    const resident = group_policy.GroupCost.forLoad(cost_policy, true);
    try std.testing.expectApproxEqAbs(@as(f64, 14.0), resident.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.8), resident.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), resident.draft_ms, 1e-9);

    var streamed = group_policy.GroupCost.forLoad(cost_policy, false);
    try std.testing.expectApproxEqAbs(@as(f64, 35.0), streamed.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), streamed.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), streamed.draft_ms, 1e-9);

    // Partial-resident streamed c=4 (plain_ms[4] = 55ms): row_ms=5.0 avoids cold-start q_min > 1.0
    // plain_gain lockout while pruning <35% slots and converging upward on slow 14 ms/row SSD verify.
    streamed.observePlain(4, 55.0);
    const hi4 = [_]f32{ 0.90, 0.88, 0.86 };
    const lo4 = [_]f32{ 0.30, 0.25, 0.20 };
    const mins4: [4]usize = @splat(1);
    const maxs4: [4]usize = @splat(4);
    var out4: [4]usize = undefined;
    const probs_hi4: [4][]const f32 = @splat(&hi4);
    group_policy.allocateGroupWidths(4, 16, streamed.plainAt(4), streamed.row_ms, &mins4, &maxs4, &probs_hi4, &out4);
    for (out4) |w| try std.testing.expect(w >= 2);
    const probs_lo4: [4][]const f32 = @splat(&lo4);
    group_policy.allocateGroupWidths(4, 16, streamed.plainAt(4), streamed.row_ms, &mins4, &maxs4, &probs_lo4, &out4);
    try std.testing.expectEqual([4]usize{ 1, 1, 1, 1 }, out4);

    // Unmeasured plain_ms[8] skips row_ms fitting; measured dense verify adapts upward cleanly.
    streamed.observeVerify(8, 16, 120.0, 0.5, 5.0);
    try std.testing.expectEqual(@as(u32, 0), streamed.row_samples);
    streamed.observeVerify(4, 16, 55.0 + 12.0 * 14.0, 0.0, 5.0);
    try std.testing.expectEqual(@as(u32, 1), streamed.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75 * 5.0 + 0.25 * 14.0), streamed.row_ms, 1e-9);
}

test "step5 streamed c=4 recovers from transient row_ms spike via finalizeTemplateWidths plain_gain probe" {
    const t = std.testing;
    var narrow_templates: [step5_plan.max_group_templates][max_rows]u16 = undefined;
    const n_tpl = step5_plan.groupWidthTemplates(3, 16, 4, &narrow_templates);
    const mins4: [4]usize = @splat(1);
    const maxs4: [4]usize = @splat(4);
    const p65 = [_]f32{ 0.65, 0.65, 0.60 };
    const probs4: [4][]const f32 = @splat(&p65);
    var desired_rows: [4]usize = @splat(1);
    var perm: [4]usize = .{ 0, 1, 2, 3 };
    var final_rows: [4]usize = @splat(1);

    for ([_]bool{ false, true }) |use_narrow| {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(cost_policy, false);
        gs.cost.observePlain(4, 55.0);
        gs.gates[4].serial_ms = 55.0 / 4.0;
        gs.cost.row_ms = 14.0;

        var spec_rounds: usize = 0;
        for (0..40) |_| {
            if (gs.gates[4].next() == .plain) {
                gs.observePlain(4, 55.0, null, false);
                continue;
            }
            desired_rows = @splat(1);
            group_policy.allocateGroupWidthsWithCensus(4, 16, gs.cost.plainAt(4), gs.cost.row_ms, &mins4, &maxs4, &probs4, &desired_rows, null);
            perm = .{ 0, 1, 2, 3 };
            final_rows = desired_rows;
            const dec = group_sched.finalizeTemplateWidths(&gs, 4, 16, false, use_narrow, narrow_templates[0..n_tpl], &mins4, &maxs4, &probs4, &desired_rows, &perm, &final_rows, null);
            switch (dec) {
                .plain_fallback => {
                    gs.observePlain(4, 55.0, 5.0, false);
                    continue;
                },
                .proceed => {},
            }
            spec_rounds += 1;
            var total_rows: usize = 0;
            for (final_rows) |w| total_rows += w;
            gs.observeVerify(4, total_rows, 5.0, 55.0 + @as(f64, @floatFromInt(total_rows - 4)) * 4.0, 1.5, 6, false, false);
        }
        try t.expect(spec_rounds >= 10);
        try t.expect(gs.cost.row_ms < 8.0);
    }
}
