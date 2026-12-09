//! Hy4-Flash as the scheduler sees it: one request at a time, as a streamed DeepSeek load. Restore points go to the SSD
//! tier as the prefill takes them, and the live record's reach it before its state is lost (`hy4_prefix`).
const std = @import("std");
const model = @import("../model.zig");
const mlx = @import("../mlx.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_joined = @import("hy4_joined.zig");
const hy4_prefix = @import("hy4_prefix.zig");
const hy4_state = @import("hy4_state.zig");
const hy4_forward = @import("hy4_forward.zig");
const hy4_config = @import("hy4_config.zig");
const Slot = @import("../scheduler.zig").Slot;
const Scheduler = @import("../scheduler.zig").Scheduler;
const ForwardCtx = @import("../model_handle.zig").ForwardCtx;
const Generator = @import("../generate.zig").Generator;
const arch_handle = @import("../arch/handle.zig");
const sched = @import("../arch/sched.zig");
const group_policy = @import("../group_spec_policy.zig");
const group_sched = @import("../group_sched.zig");
const cooler_kit = @import("../arch/cooler_kit.zig");
const knobs = @import("hy4_sched_knobs.zig");

pub fn initRequest(allocator: std.mem.Allocator, config: *const model.ModelConfig) !?hy4_model.Request {
    _ = config;
    return try hy4_model.Request.init(allocator, 0);
}

const max_rows: usize = group_policy.max_rows;
comptime {
    std.debug.assert(max_rows == @as(usize, @intCast(@import("sushi_exl3").project_rows.NAX_ROWS_MAX)));
}

pub const rows_company_min: usize = 2;
const pickPlannedTemplate = group_policy.pickPlannedTemplate;

const SchedSpec = struct {
    pub const arch_field = "hy4flash";
    pub const arch_tag = .hy4flash;
    pub const prefix_log_tag = "[hy4-prefix]";
    pub const group_engaged_log = "[hy4-groups] grouped DFly2 engaged";
    pub const resident_note = "each row its own request's exact step up to 16 rows and INT8 row-32 NAX for 17..32 grouped verify rows; a next turn restores from the SSD tier";
    pub const Model = hy4_model.Model;
    pub const Request = hy4_model.Request;
    pub const Seg = hy4_joined.Seg;
    pub const Group = hy4_joined.Group;
    pub const Draft = @import("hy4_dfly.zig").Drafter.Draft;
    pub const prefix_mod = hy4_prefix;
    pub const plan_mod = @import("hy4_plan.zig");
    pub const state_mod = hy4_state;
    pub const drafter_mod = @import("hy4_drafter.zig");
    pub const max_concurrent_slots: usize = hy4_config.max_concurrent_slots;
    pub const verify_rows_max = hy4_forward.verify_rows_max;
    pub const sample_joined_cap: usize = @import("hy4_sample_plan.zig").max_verdict_rows;
    pub const ModelMissingErr = error.Hy4ModelMissing;
    pub const NoRequestErr = error.Hy4NoRequest;
    pub const NoGeneratorErr = error.Hy4NoGenerator;
    pub const RowsWidthErr = error.Hy4RowsWidth;

    pub const cost_policy: group_policy.CostPolicy = .{
        .resident = .{ .base_ms = 12.4, .row_ms = 2.5, .draft_ms = 4.5 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0 },
        .plain_row_drift = 0.02,
        .require_measured_plain = true,
        .guard_sparse_verify = true,
        .row_alpha = .{ .bounded = .{ .prior_weight = 3, .max_denom = 24 } },
    };

    pub fn expertCounts(config: *const model.ModelConfig) struct { experts: usize, top_k: usize } {
        return if (config.hy4flash) |h| .{ .experts = h.experts, .top_k = h.top_k } else .{ .experts = 0, .top_k = 0 };
    }

    pub fn defaultJoinedCap() usize {
        return sched.hwJoinedRowsMax();
    }

    pub fn plainRowsCap(_: *hy4_model.Model) usize {
        return @min(@as(usize, @intCast(hy4_forward.joinedRowsMax())), hy4_config.max_concurrent_slots);
    }

    pub fn draftBlockLen(m: *const hy4_model.Model) usize {
        return @intCast(m.config.dfly.draft);
    }

    pub fn groupBudget(drafts: usize, cap: usize, slots: usize) usize {
        return hy4_forward.groupRows(drafts, cap, slots);
    }

    pub fn lmHeadNaxEligible(m: *const hy4_model.Model) bool {
        return m.lm_head_stq != null;
    }

    pub fn groupsOnForTest() bool {
        return knobs.groups_on_for_test;
    }

    pub fn incGroupTicksForTest() void {
        knobs.group_ticks_for_test += 1;
    }

    pub fn noteGroupsRefused(widths: []const u16) void {
        knobs.groups_refused_for_test += 1;
        if (@import("builtin").is_test) return;
        var buf: [256]u8 = undefined;
        const text = std.fmt.bufPrint(&buf, "[hy4-groups] a group tick of widths {any} has no planned root; it decodes as plain rows\n", .{widths}) catch return;
        @import("../log.zig").info("{s}", .{text});
    }

    pub fn onTestDraftBatch(draft_w: usize) void {
        knobs.last_draft_w_for_test = draft_w;
        knobs.draft_batch_calls_for_test += 1;
    }

    pub fn afterTestDraftBatch(batch: []const *Slot, reqs: []const *hy4_model.Request, draft_slot_idx: []const usize, blocks: []@import("hy4_dfly.zig").Drafter.Draft) void {
        if (knobs.copy_streams_for_test) |streams| {
            for (draft_slot_idx, 0..) |i, di| {
                const gen = &batch[i].legacy_gen.?;
                const req = reqs[i];
                for (streams) |cs| if (cs.request == req) {
                    const at = gen.generated_ids.items.len;
                    for (1..blocks[di].ids.len) |j| {
                        if (at + j < cs.tokens.len) blocks[di].ids[j] = cs.tokens[at + j];
                    }
                    break;
                };
            }
        }
    }

    pub const extendRows = hy4_joined.extendRows;
    pub const extendGroups = hy4_joined.extendGroups;
    pub fn writeGroupBlock(m: *hy4_model.Model, req: *hy4_model.Request, joined: mlx.mlx_array, start: c_int, end: c_int, _: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        return hy4_joined.writeGroupBlock(req, joined, start, end, m.logits_rows, s);
    }
};

const Kit = cooler_kit.CoolerSched(SchedSpec);
const GroupTraits = Kit.GroupTraits;
const group_rt = Kit.group_rt;
const cost_policy = SchedSpec.cost_policy;
const groupBudget = SchedSpec.groupBudget;
const groupDraftPlanWidth = Kit.groupDraftPlanWidth;
const slotMaxDrafts = Kit.slotMaxDrafts;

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

test "hy4 rows: a group's rows are its drafts plus one, capped by the joined rows the tick shares" {
    try std.testing.expectEqual(@as(usize, 6), groupBudget(5, 16, 2));
    try std.testing.expectEqual(@as(usize, 5), groupBudget(5, 16, 3));
    try std.testing.expectEqual(@as(usize, 4), groupBudget(5, 16, 4));
    try std.testing.expectEqual(@as(usize, 3), groupBudget(5, 16, 5));
    try std.testing.expectEqual(@as(usize, 2), groupBudget(5, 16, 8));
    try std.testing.expectEqual(@as(usize, 1), groupBudget(5, 16, 16));
    try std.testing.expectEqual(@as(usize, 1), groupBudget(0, 16, 2));
    try std.testing.expectEqual(@as(usize, 1), groupBudget(5, 8, 16));
    try std.testing.expectEqual(@as(usize, 8), groupBudget(20, 64, 4));
    try std.testing.expectEqual(@as(usize, 0), groupBudget(5, 16, 0));
}

test "hy4 rows: a resident Cooler load declares the shared ops' joined rows, its cap and batching, a streamed load one row" {
    const testTrunk = @import("../test_support.zig").testTrunk;
    const want: usize = @intCast(@import("hy4_forward.zig").joinedRowsMax());
    const want_slots: usize = @min(want, max_concurrent_slots);
    try std.testing.expectEqual(if (@import("sushi_exl3").kernels.gemmNaxOn()) @as(usize, 32) else 8, want);
    var config = model.ModelConfig{ .model_type = "hy_v4_flash" };
    config.expert_resident = true;
    config.cooler.for_test = true;
    const resident = coolerRows(&config);
    try std.testing.expectEqual(want, resident.rows);
    try std.testing.expect(resident.note != null);
    try std.testing.expect(batches(&config));
    try std.testing.expectEqual(@as(?usize, want_slots), rowCap(&config));
    try std.testing.expect(!padsBatch(&config));
    config.cooler.for_test = false;
    try std.testing.expectEqual(want, coolerRows(&config).rows);
    config.expert_resident = false;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&config).rows);
    try std.testing.expect(!batches(&config));
    try std.testing.expectEqual(@as(?usize, null), rowCap(&config));
    // Streamed Cooler load scales joined rows with working-set headroom (`arch/sched.streamedRowsCap`).
    try std.testing.expectEqual(@as(usize, 1), sched.streamedRowsCap(512, 16, 0, 32));
    try std.testing.expectEqual(@as(usize, 1), sched.streamedRowsCap(512, 16, 103, 32));
    try std.testing.expectEqual(@as(usize, 2), sched.streamedRowsCap(512, 16, 104, 32));
    try std.testing.expectEqual(@as(usize, 2), sched.streamedRowsCap(512, 16, 128, 32));
    try std.testing.expectEqual(@as(usize, 6), sched.streamedRowsCap(512, 16, 256, 32));
    try std.testing.expectEqual(@as(usize, 15), sched.streamedRowsCap(512, 16, 390, 32));
    try std.testing.expectEqual(@as(usize, 32), sched.streamedRowsCap(512, 16, 512, 32));
    try std.testing.expectEqual(@as(usize, 1), sched.streamedRowsCap(8, 2, 3, 32));
    try std.testing.expectEqual(@as(usize, 3), sched.streamedRowsCap(8, 2, 6, 32));
    config.hy4flash = try @import("hy4_config.zig").parseText(@import("hy4_config.zig").release_file);
    config.cooler.for_test = true;
    config.expert_cache_slots = 103;
    try std.testing.expectEqual(@as(usize, 1), coolerRows(&config).rows);
    try std.testing.expect(!batches(&config));
    config.expert_cache_slots = 128;
    try std.testing.expectEqual(@min(want, @as(usize, 2)), coolerRows(&config).rows);
    try std.testing.expect(batches(&config));
    try std.testing.expectEqual(@as(?usize, @min(want_slots, @as(usize, 2))), rowCap(&config));
    config.expert_cache_slots = 390;
    try std.testing.expectEqual(@min(want, @as(usize, 15)), coolerRows(&config).rows);
    try std.testing.expectEqual(@as(?usize, @min(want_slots, @as(usize, 15))), rowCap(&config));
    config.expert_cache_slots = 512;
    try std.testing.expectEqual(want, coolerRows(&config).rows);
    try std.testing.expectEqual(@as(?usize, want_slots), rowCap(&config));
    var xfm = testTrunk("hy_v4_flash");
    var lm: @import("../model_registry.zig").LoadedModel = undefined;
    var slot = sched.testSlot(&xfm, &lm, .{ .model_type = "hy_v4_flash" });
    try std.testing.expectEqual(sched.TickClass.none, sched.tickClass(&slot));
}

test "hy4 rows: without matrix units the joined rows reach 16 (SIMD smat arm), and with them 32 across up to 16 concurrent slots" {
    var config = model.ModelConfig{ .model_type = "hy_v4_flash" };
    config.expert_resident = true;
    config.cooler.for_test = true;
    {
        const scope = @import("sushi_exl3").device.forceMatrix(false);
        defer scope.end();
        try std.testing.expectEqual(@as(usize, 16), @import("hy4_plan.zig").joinedRows(&config));
        try std.testing.expectEqual(@as(?usize, 16), rowCap(&config));
        try std.testing.expectEqual(@as(?usize, 16), sched.staticRowCap(&config));
    }
    const scope = @import("sushi_exl3").device.forceMatrix(true);
    defer scope.end();
    try std.testing.expectEqual(@as(usize, 32), sched.hwJoinedRowsMax());
    try std.testing.expectEqual(@as(usize, 32), @import("hy4_plan.zig").joinedRows(&config));
    try std.testing.expectEqual(@as(?usize, max_concurrent_slots), rowCap(&config));
    try std.testing.expectEqual(@as(?usize, max_concurrent_slots), sched.staticRowCap(&config));
}

test "hy4 rows: c = 8 and c = 16 grouped DFly2 schedule up to 32 rows while rowCap caps concurrent slots at 16" {
    const hy4_plan = @import("hy4_plan.zig");
    try std.testing.expectEqual(@as(usize, 16), max_concurrent_slots);
    try std.testing.expectEqual(@as(usize, 6), groupBudget(5, 32, 4));
    try std.testing.expectEqual(@as(usize, 6), groupBudget(5, 32, 5));
    try std.testing.expectEqual(@as(usize, 5), groupBudget(5, 32, 6));
    try std.testing.expectEqual(@as(usize, 4), groupBudget(5, 32, 8));
    try std.testing.expectEqual(@as(usize, 2), groupBudget(5, 32, 16));
    try std.testing.expectEqual(@as(usize, 5), hy4_plan.groupDraftWidth(5, 32, 4));
    try std.testing.expectEqual(@as(usize, 5), hy4_plan.groupDraftWidth(5, 32, 5));
    try std.testing.expectEqual(@as(usize, 4), hy4_plan.groupDraftWidth(5, 32, 6));
    try std.testing.expectEqual(@as(usize, 3), hy4_plan.groupDraftWidth(5, 32, 8));
    try std.testing.expectEqual(@as(usize, 1), hy4_plan.groupDraftWidth(5, 32, 16));

    var templates: [hy4_plan.max_group_templates][max_rows]u16 = undefined;
    var allowed: [hy4_plan.max_group_templates]bool = @splat(true);
    const high_p = [_]f32{ 0.95, 0.93, 0.91, 0.89, 0.87 };

    // c = 8 schedules 8 x 4 = 32 rows (> 16).
    const cnt8 = hy4_plan.groupWidthTemplates(5, 32, 8, &templates);
    try std.testing.expect(cnt8 > 0 and cnt8 < hy4_plan.max_group_templates);
    const probs8: [8][]const f32 = @splat(&high_p);
    const perm8 = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const picked8 = pickPlannedTemplate(8, templates[0..cnt8], allowed[0..cnt8], &perm8, &.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{ 4, 4, 4, 4, 4, 4, 4, 4 }, &probs8, 35.0, 0.8, true).?;
    try std.testing.expectEqualSlices(u16, &.{ 4, 4, 4, 4, 4, 4, 4, 4 }, templates[picked8][0..8]);

    // c = 16 schedules 16 x 2 = 32 rows (> 16).
    const cnt16 = hy4_plan.groupWidthTemplates(5, 32, 16, &templates);
    try std.testing.expect(cnt16 > 0 and cnt16 < hy4_plan.max_group_templates);
    const probs16: [16][]const f32 = @splat(&high_p);
    const perm16 = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const min16: [16]usize = @splat(1);
    const max16: [16]usize = @splat(2);
    const picked16 = pickPlannedTemplate(16, templates[0..cnt16], allowed[0..cnt16], &perm16, &min16, &max16, &probs16, 45.0, 0.8, true).?;
    const want16: [16]u16 = @splat(2);
    try std.testing.expectEqualSlices(u16, &want16, templates[picked16][0..16]);
}

test "hy4 rows: planned group templates are sorted descending within cap and pickPlannedTemplate favors mixed code+prose" {
    const hy4_plan = @import("hy4_plan.zig");
    var templates: [hy4_plan.max_group_templates][max_rows]u16 = undefined;
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |slots| {
        const cnt = hy4_plan.groupWidthTemplates(5, 16, slots, &templates);
        try std.testing.expect(cnt >= 2);
        for (0..cnt) |ti| {
            var sum: usize = 0;
            for (0..slots) |k| {
                try std.testing.expect(templates[ti][k] >= 1 and templates[ti][k] <= 6);
                if (k > 0) try std.testing.expect(templates[ti][k] <= templates[ti][k - 1]);
                sum += templates[ti][k];
            }
            try std.testing.expect(sum <= 16 and sum > slots);
        }
    }
    const cnt4 = hy4_plan.groupWidthTemplates(5, 16, 4, &templates);
    var allowed: [hy4_plan.max_group_templates]bool = @splat(true);
    const code_p = [_]f32{ 0.96, 0.94, 0.92 };
    const prose_p = [_]f32{ 0.12, 0.10, 0.10 };
    const probs: [4][]const f32 = .{ &prose_p, &code_p, &prose_p, &code_p };
    // Sorted descending order places the two code slots (1, 3) first, prose (0, 2) last.
    const perm = [_]usize{ 1, 3, 0, 2 };
    const picked = pickPlannedTemplate(4, templates[0..cnt4], allowed[0..cnt4], &perm, &.{ 1, 1, 1, 1 }, &.{ 4, 4, 4, 4 }, &probs, 33.5, 4.65, true).?;
    try std.testing.expectEqualSlices(u16, &.{ 4, 4, 1, 1 }, templates[picked][0..4]);

    // When all 4 slots are low-confidence prose, plain wins (null).
    const all_prose: [4][]const f32 = .{ &prose_p, &prose_p, &prose_p, &prose_p };
    try std.testing.expectEqual(@as(?usize, null), pickPlannedTemplate(4, templates[0..cnt4], allowed[0..cnt4], &perm, &.{ 1, 1, 1, 1 }, &.{ 4, 4, 4, 4 }, &all_prose, 33.5, 4.65, true));

    // `groupDraftWidth` caps batched draft depth to the per-slot uniform share `fwd.groupRows(drafts, joined, slots) - 1`
    // while `groupWidthTemplates` keeps asymmetric verify templates up to `max_w = 6` (`[5,5,1,1,1,1,1,1]`).
    try std.testing.expectEqual(@as(usize, 5), hy4_plan.groupDraftWidth(5, 16, 2));
    try std.testing.expectEqual(@as(usize, 4), hy4_plan.groupDraftWidth(5, 16, 3));
    try std.testing.expectEqual(@as(usize, 3), hy4_plan.groupDraftWidth(5, 16, 4));
    try std.testing.expectEqual(@as(usize, 2), hy4_plan.groupDraftWidth(5, 16, 5));
    try std.testing.expectEqual(@as(usize, 1), hy4_plan.groupDraftWidth(5, 16, 6));
    try std.testing.expectEqual(@as(usize, 1), hy4_plan.groupDraftWidth(5, 16, 7));
    try std.testing.expectEqual(@as(usize, 1), hy4_plan.groupDraftWidth(5, 16, 8));
    const cnt8 = hy4_plan.groupWidthTemplates(5, 16, 8, &templates);
    const probs8: [8][]const f32 = .{ &code_p, &code_p, &code_p, &code_p, &prose_p, &prose_p, &prose_p, &prose_p };
    const perm8 = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const picked8 = pickPlannedTemplate(8, templates[0..cnt8], allowed[0..cnt8], &perm8, &.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{ 2, 2, 2, 2, 2, 2, 2, 2 }, &probs8, 42.0, 3.2, true).?;
    try std.testing.expectEqualSlices(u16, &.{ 2, 2, 2, 2, 1, 1, 1, 1 }, templates[picked8][0..8]);

    const code5 = [_]f32{ 0.96, 0.95, 0.94, 0.93, 0.92 };
    const probs8_2hi: [8][]const f32 = .{ &code5, &code5, &prose_p, &prose_p, &prose_p, &prose_p, &prose_p, &prose_p };
    const picked8_2hi = pickPlannedTemplate(8, templates[0..cnt8], allowed[0..cnt8], &perm8, &.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{ 6, 6, 6, 6, 6, 6, 6, 6 }, &probs8_2hi, 32.4, 2.5, true).?;
    try std.testing.expectEqualSlices(u16, &.{ 5, 5, 1, 1, 1, 1, 1, 1 }, templates[picked8_2hi][0..8]);
}

test "hy4 rows: pickPlannedTemplate treats NaN probabilities as 0 and rejects non-finite costs" {
    const nan = std.math.nan(f32);
    const nan_p = [_]f32{ nan, nan, nan };
    const hy4_plan = @import("hy4_plan.zig");
    var templates: [hy4_plan.max_group_templates][max_rows]u16 = undefined;
    const cnt2 = hy4_plan.groupWidthTemplates(5, 16, 2, &templates);
    var allowed: [hy4_plan.max_group_templates]bool = @splat(true);
    const all_nan: [2][]const f32 = .{ &nan_p, &nan_p };
    const perm2 = [_]usize{ 0, 1 };
    try std.testing.expectEqual(@as(?usize, null), pickPlannedTemplate(2, templates[0..cnt2], allowed[0..cnt2], &perm2, &.{ 1, 1 }, &.{ 4, 4 }, &all_nan, 33.5, 4.65, true));
}

test "hy4 plainBatchedForward error unwind resets every segment request and zeroes ctx.cache.step" {
    const testing = std.testing;
    const KVCache = @import("../kv_cache.zig").KVCache;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = mlx.mlx_array_new(),
        .lm_head = mlx.mlx_array_new(),
        .final_norm = mlx.mlx_array_new(),
        .head_mix = .{ .fn_ = mlx.mlx_array_new(), .base = mlx.mlx_array_new(), .scale = mlx.mlx_array_new() },
    };
    var req0: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 6 };
    defer req0.deinit();
    var req1: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 9 };
    defer req1.deinit();

    var kv0 = try KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    kv0.step = 5;
    var kv1 = try KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    kv1.step = 8;
    var off0: usize = 0;
    var off1: usize = 0;
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &off1, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    const reqs = [_]*hy4_model.Request{ &req0, &req1 };

    group_rt.resetAllSlotsOnError(&m, &.{ &ctx0, &ctx1 }, &reqs);
    try testing.expectEqual(@as(usize, 0), req0.pos);
    try testing.expectEqual(@as(usize, 0), req1.pos);
    try testing.expectEqual(@as(usize, 0), ctx0.cache.step);
    try testing.expectEqual(@as(usize, 0), ctx1.cache.step);
}

test "hy4 groupForward error unwind resets finished-verify, open-verify, and plain slots uniformly when rollback_reset is set" {
    const testing = std.testing;
    const KVCache = @import("../kv_cache.zig").KVCache;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = mlx.mlx_array_new(),
        .lm_head = mlx.mlx_array_new(),
        .final_norm = mlx.mlx_array_new(),
        .head_mix = .{ .fn_ = mlx.mlx_array_new(), .base = mlx.mlx_array_new(), .scale = mlx.mlx_array_new() },
    };
    var xfm = @import("../test_support.zig").testTrunk("hy_v4_flash");
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.arch_state.hy4flash.model = &m;
    defer xfm.arch_state.hy4flash.model = null;

    var req0: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 8 };
    defer req0.deinit();
    var req1: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 10 };
    defer req1.deinit();
    var req2: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 5 };
    defer req2.deinit();

    var kv0 = try KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    kv0.step = 8;
    var kv1 = try KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    kv1.step = 7;
    var kv2 = try KVCache.init(testing.allocator, 0);
    defer kv2.deinit();
    kv2.step = 4;

    var off0: usize = 0;
    var off1: usize = 0;
    var off2: usize = 0;
    var ctx0 = ForwardCtx{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .arch_ctx = .{} };
    ctx0.arch_ctx.hy4flash.request = &req0;
    var ctx1 = ForwardCtx{ .cache = &kv1, .moe_seq_offset = &off1, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .arch_ctx = .{} };
    ctx1.arch_ctx.hy4flash.request = &req1;
    var ctx2 = ForwardCtx{ .cache = &kv2, .moe_seq_offset = &off2, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .arch_ctx = .{} };
    ctx2.arch_ctx.hy4flash.request = &req2;

    const ctxs = [_]*ForwardCtx{ &ctx0, &ctx1, &ctx2 };
    const reqs = [_]*hy4_model.Request{ &req0, &req1, &req2 };

    // Before extendGroups (`rollback_reset = false`): only open verify marks are dropped; state and step stay intact.
    {
        const lent = m.lend(&req1);
        defer lent.end();
        req1.verify = .{ .mark = try m.markSpan(2), .ids = .{ 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, .n = 2 };
    }
    const pre_opened = [_]?*ForwardCtx{ null, &ctx1, null };
    group_rt.unwindGroupForwardOnError(&xfm, &m, &ctxs, &reqs, &pre_opened, false);
    try testing.expect(req1.verify == null);
    try testing.expect(!req1.marked);
    try testing.expectEqual(@as(usize, 8), req0.pos);
    try testing.expectEqual(@as(usize, 10), req1.pos);
    try testing.expectEqual(@as(usize, 5), req2.pos);
    try testing.expectEqual(@as(usize, 8), ctx0.cache.step);
    try testing.expectEqual(@as(usize, 7), ctx1.cache.step);
    try testing.expectEqual(@as(usize, 4), ctx2.cache.step);

    // After extendGroups (`rollback_reset = true`): finished-verify (ctx0, opened_ctxs[0] == null),
    // open-verify (ctx1), and plain (ctx2) slots are all reset uniformly.
    {
        const lent = m.lend(&req1);
        defer lent.end();
        req1.verify = .{ .mark = try m.markSpan(2), .ids = .{ 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, .n = 2 };
    }
    const mid_opened = [_]?*ForwardCtx{ null, &ctx1, null };
    group_rt.unwindGroupForwardOnError(&xfm, &m, &ctxs, &reqs, &mid_opened, true);
    try testing.expect(req1.verify == null);
    try testing.expect(!req1.marked);
    try testing.expectEqual(@as(usize, 0), req0.pos);
    try testing.expectEqual(@as(usize, 0), req1.pos);
    try testing.expectEqual(@as(usize, 0), req2.pos);
    try testing.expectEqual(@as(usize, 0), ctx0.cache.step);
    try testing.expectEqual(@as(usize, 0), ctx1.cache.step);
    try testing.expectEqual(@as(usize, 0), ctx2.cache.step);
}

test "hy4 parkSeat drops open verify and mark and resets the request instead of parking unaccepted draft state" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = mlx.mlx_array_new(),
        .lm_head = mlx.mlx_array_new(),
        .final_norm = mlx.mlx_array_new(),
        .head_mix = .{ .fn_ = mlx.mlx_array_new(), .base = mlx.mlx_array_new(), .scale = mlx.mlx_array_new() },
        .serves_requests = true,
    };
    defer {
        for (m.seats) |*seat| seat.req.deinit();
        testing.allocator.free(m.seats);
    }
    try m.setSeats(1);

    // Case 1: open r.verify with mark set.
    var req0: hy4_model.Request = .{ .gpa = testing.allocator };
    defer req0.deinit();
    m.takeSeat(&req0, 0);
    m.seats[0].turn = .{ .asked = 12, .landed = 0 };
    req0.pos = 12;
    req0.marked = true;
    req0.verify = .{
        .mark = .{ .pos = 10, .epoch = req0.epoch, .hidden = false },
        .ids = @splat(1),
        .n = 2,
    };
    m.parkSeat(&req0);
    try testing.expect(m.seats[0].holder == null);
    try testing.expect(m.seats[0].req.verify == null);
    try testing.expect(!m.seats[0].req.marked);
    try testing.expectEqual(@as(usize, 0), m.seats[0].req.pos);
    try testing.expectEqual(@import("../arch/prefix_controller.zig").Turn{}, m.seats[0].turn);

    // Case 2: open r.marked without r.verify.
    var req1: hy4_model.Request = .{ .gpa = testing.allocator };
    defer req1.deinit();
    m.takeSeat(&req1, 0);
    m.seats[0].turn = .{ .asked = 8, .landed = 0 };
    req1.pos = 8;
    req1.marked = true;
    m.parkSeat(&req1);
    try testing.expect(m.seats[0].holder == null);
    try testing.expect(m.seats[0].req.verify == null);
    try testing.expect(!m.seats[0].req.marked);
    try testing.expectEqual(@as(usize, 0), m.seats[0].req.pos);
    try testing.expectEqual(@import("../arch/prefix_controller.zig").Turn{}, m.seats[0].turn);
}

test "epoch-move suppression: hy4 grouped cost and gate skip samples when any batch slot moved epoch" {
    const testing = std.testing;

    var slot0 = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    var slot1 = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    var g0: Generator = undefined;
    g0.work_epoch = 1;
    g0.epoch_moved = false;
    g0.mtp_regime_clock = .{};
    g0.mtp_serial_clock = .{};
    g0.mtp_serial_warm = 0;
    g0.spec_round_prev_width = null;
    g0.spec_round_prev_width2 = null;
    const g1 = g0;
    slot0.legacy_gen = g0;
    slot1.legacy_gen = g1;
    const batch = [_]*Slot{ &slot0, &slot1 };
    try testing.expect(!group_sched.anyEpochMoved(&batch));

    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(cost_policy, true);
    gs.cost.observePlain(2, 18.0);
    gs.gates[2].serial_ms = 10.0;
    gs.observeVerify(2, 6, 4.0, 20.0, 2.0, 5, false, group_sched.anyEpochMoved(&batch));
    try testing.expectEqual(@as(u32, 1), gs.cost.row_samples);
    try testing.expectEqual(@as(u32, 1), gs.gates[2].window);
    const row_ms_before = gs.cost.row_ms;
    const gate_ms_before = gs.gates[2].ms;

    // One slot moves epoch: both group verify and group plain must skip updates.
    slot1.legacy_gen.?.enterEpoch(2);
    try testing.expect(group_sched.anyEpochMoved(&batch));
    gs.observeVerify(2, 6, 50.0, 500.0, 50.0, 5, false, group_sched.anyEpochMoved(&batch));
    try testing.expectEqual(@as(u32, 1), gs.cost.row_samples);
    try testing.expectEqual(row_ms_before, gs.cost.row_ms);
    try testing.expectEqual(@as(u32, 1), gs.gates[2].window);
    try testing.expectEqual(gate_ms_before, gs.gates[2].ms);

    const plain_2_before = gs.cost.plain_ms[2];
    gs.observePlain(2, 500.0, null, group_sched.anyEpochMoved(&batch));
    try testing.expectEqual(plain_2_before, gs.cost.plain_ms[2]);
    try testing.expectEqual(@as(u32, 0), gs.gates[2].plain_tokens);

    gs.observePlain(2, 500.0, 10.0, group_sched.anyEpochMoved(&batch));
    try testing.expectEqual(plain_2_before, gs.cost.plain_ms[2]);
    try testing.expectEqual(@as(u32, 1), gs.gates[2].window);
}

test "hy4 single-row active donor: cedeFromDonor never wipes live state or double-counts .parked while ceding idle headroom" {
    const testing = std.testing;
    const ledger_mod = @import("../billing/ledger.zig");
    const static_bill = @import("../billing/static_bill.zig");
    const testTrunk = @import("../test_support.zig").testTrunk;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = mlx.mlx_array_new(),
        .lm_head = mlx.mlx_array_new(),
        .final_norm = mlx.mlx_array_new(),
        .head_mix = .{ .fn_ = mlx.mlx_array_new(), .base = mlx.mlx_array_new(), .scale = mlx.mlx_array_new() },
        .serves_requests = false,
        .own = .{ .gpa = testing.allocator, .pos = 42 },
    };
    defer m.own.deinit();

    var l: ledger_mod.Ledger = .{};
    defer l.letGo();
    const terms: ledger_mod.RequestTerms = .{ .per_token = 1, .fixed = 10 };
    l.terms = terms;
    // Budget 100_000: weights 50_000, active request .state 15_000 (committed = 65_000), floor 60_000 -> idle cedable = 35_000.
    l.setBudget(100_000);
    try l.reserve(.weights, 50_000, null);
    l.context.store(ledger_mod.contextFor(50_000, terms, 100), .release);
    l.sealFloor(50_000, 100, 100, 60_000);
    l.holdWhole(50_000);
    try l.reserve(.state, 15_000, null);

    var cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash", .static_ledger = &l };
    var xfm = testTrunk("hy_v4_flash");
    xfm.config = cfg;
    xfm.arch_state.hy4flash.model = &m;
    var lm: @import("../model_registry.zig").LoadedModel = undefined;
    lm.id = "hy4-single";
    lm.config = &cfg;
    lm.handle = arch_handle.fixtureHandle(&xfm);
    lm.prefix_cache = null;

    // While a single-row request owns `.state`, `parkedStateBytes` returns 0 and `releaseParked` is a no-op (`m.own.pos` preserved).
    try testing.expectEqual(@as(u64, 0), parkedStateBytes(&lm));
    releaseParked(&lm, .{});
    try testing.expectEqual(@as(usize, 42), m.own.pos);

    // `cedeFromDonor` asking 50_000 cedes only the 35_000 idle headroom, never wipes `m.own.pos`, and keeps `.parked == 0`.
    const res = static_bill.cedeFromDonor(&lm, 50_000, &.{});
    try testing.expectEqual(@as(u64, 35_000), res.given);
    try testing.expect(!res.flushed);
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expectEqual(@as(u64, 15_000), l.of(.state));
    try testing.expectEqual(@as(u64, 65_000), l.budget());
    try testing.expectEqual(@as(usize, 42), m.own.pos);

    // Once idle (`l.of(.state) == 0`), `releaseParked` resets the parked single-row state cleanly.
    l.release(.state, 15_000);
    releaseParked(&lm, .{});
    try testing.expectEqual(@as(usize, 0), m.own.pos);
}

test "hy4 grouped plain census leaves rows_hist scoped to rounds and classifies max_rows <= 1 as ineligible" {
    const testing = std.testing;
    const scheduler = @import("../scheduler.zig");
    try testing.expectEqual(group_policy.PlainReason.ineligible, group_policy.classifyGroupPlain(null, 3, false));
    try testing.expectEqual(group_policy.PlainReason.ineligible, group_policy.classifyGroupPlain(0, 1, false));
    try testing.expectEqual(group_policy.PlainReason.ineligible, group_policy.classifyGroupPlain(0, 1, true));
    try testing.expectEqual(group_policy.PlainReason.cap, group_policy.classifyGroupPlain(0, 3, true));
    try testing.expectEqual(group_policy.PlainReason.gain, group_policy.classifyGroupPlain(0, 3, false));

    var prompt_buf = [_]u32{ 1, 2 };
    var gen_elig: Generator = undefined;
    gen_elig.drafter_on = true;
    gen_elig.done = false;
    gen_elig.spec_disabled_runtime = false;
    gen_elig.sampling = .{};
    gen_elig.top_logprobs = null;
    gen_elig.max_tokens = 32;
    gen_elig.completion_tokens = 0;
    gen_elig.opts = .{ .max_mtp_ctx = 4096 };
    gen_elig.prompt_ids_owned = &prompt_buf;
    gen_elig.generated_ids = .empty;
    gen_elig.drafter_diag = .off;
    gen_elig.drafter_policy = .{};
    gen_elig.drafter_stats = .{ .rounds = 2 };
    gen_elig.drafter_stats.rows_hist[3] = 2;

    var gen_max1 = gen_elig;
    gen_max1.drafter_policy.range.max_rows = 1;
    gen_max1.drafter_stats = .{};

    try testing.expect(group_sched.slotWantsGroupDraft(&gen_elig, GroupTraits.groupEligible(&gen_elig)));
    try testing.expect(!group_sched.slotWantsGroupDraft(&gen_max1, GroupTraits.groupEligible(&gen_max1)));

    var slot_elig = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    var slot_max1 = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    slot_elig.legacy_gen = gen_elig;
    slot_max1.legacy_gen = gen_max1;

    group_rt.recordPlainBatch(null, &.{ &slot_elig, &slot_max1 }, null, 12_000_000, .cap);

    const st_elig = slot_elig.legacy_gen.?.drafter_stats;
    try testing.expectEqual(@as(u64, 1), st_elig.group_plain);
    try testing.expectEqual(@as(u64, 12_000_000), st_elig.group_plain_ns);
    try testing.expectEqual(@as(u64, 1), st_elig.group_plain_cap);
    try testing.expectEqual(@as(u64, 0), st_elig.group_plain_inelig);
    try testing.expectEqual(@as(u32, 0), st_elig.rows_hist[1]);
    try testing.expectEqual(@as(u32, 2), st_elig.rows_hist[3]);

    const st_max1 = slot_max1.legacy_gen.?.drafter_stats;
    try testing.expectEqual(@as(u64, 1), st_max1.group_plain);
    try testing.expectEqual(@as(u64, 0), st_max1.group_plain_cap);
    try testing.expectEqual(@as(u64, 1), st_max1.group_plain_inelig);
    try testing.expectEqual(@as(u32, 0), st_max1.rows_hist[1]);
}

test "hy4 recordGroupSlotCensus credits template-narrowed drafts and classifies narrowed plain slots as cap" {
    const testing = std.testing;
    const probs = [_]f32{ 0.90, 0.80, 0.70 };
    var prompt_buf = [_]u32{ 1, 2 };

    // Case 1: verifying slot narrowed from desired=4 to final=2 credits drafts at j=1,2 and does not record plain.
    var gen_narrow_verify: Generator = undefined;
    gen_narrow_verify.drafter_on = true;
    gen_narrow_verify.done = false;
    gen_narrow_verify.spec_disabled_runtime = false;
    gen_narrow_verify.sampling = .{};
    gen_narrow_verify.max_tokens = 32;
    gen_narrow_verify.completion_tokens = 0;
    gen_narrow_verify.opts = .{ .max_mtp_ctx = 4096 };
    gen_narrow_verify.prompt_ids_owned = &prompt_buf;
    gen_narrow_verify.generated_ids = .empty;
    gen_narrow_verify.drafter_diag = .off;
    gen_narrow_verify.drafter_policy = .{};
    gen_narrow_verify.drafter_stats = .{};

    group_sched.recordGroupSlotCensus(&gen_narrow_verify, 0, 4, 4, 2, &probs, 1, 0.45, false, 9_000_000);
    const q1 = @as(f64, @floatCast(probs[0])) * @as(f64, @floatCast(probs[1]));
    const q2 = q1 * @as(f64, @floatCast(probs[2]));
    try testing.expectEqual(@as(u64, 3), gen_narrow_verify.drafter_stats.group_refused_drafts);
    try testing.expectApproxEqAbs(0.45 + q1 + q2, gen_narrow_verify.drafter_stats.group_refused_exp_tok, 1e-6);
    try testing.expectEqual(@as(u64, 0), gen_narrow_verify.drafter_stats.group_plain);

    // Case 2: slot narrowed from desired=3 to plain final=1 classifies as .cap (not .gain) and credits drafts at j=0,1.
    var gen_narrow_plain = gen_narrow_verify;
    gen_narrow_plain.drafter_stats = .{};
    group_sched.recordGroupSlotCensus(&gen_narrow_plain, 0, 4, 3, 1, &probs, 0, 0.0, false, 7_000_000);
    const q0 = @as(f64, @floatCast(probs[0]));
    try testing.expectEqual(@as(u64, 2), gen_narrow_plain.drafter_stats.group_refused_drafts);
    try testing.expectApproxEqAbs(q0 + q1, gen_narrow_plain.drafter_stats.group_refused_exp_tok, 1e-6);
    try testing.expectEqual(@as(u64, 1), gen_narrow_plain.drafter_stats.group_plain);
    try testing.expectEqual(@as(u64, 7_000_000), gen_narrow_plain.drafter_stats.group_plain_ns);
    try testing.expectEqual(@as(u64, 1), gen_narrow_plain.drafter_stats.group_plain_cap);
    try testing.expectEqual(@as(u64, 0), gen_narrow_plain.drafter_stats.group_plain_gain);

    // Case 3: non-narrowed slot at desired=1, final=1, cap_blocked_first=false still classifies as .gain.
    var gen_gain_plain = gen_narrow_verify;
    gen_gain_plain.drafter_stats = .{};
    group_sched.recordGroupSlotCensus(&gen_gain_plain, 0, 4, 1, 1, &probs, 0, 0.0, false, 5_000_000);
    try testing.expectEqual(@as(u64, 0), gen_gain_plain.drafter_stats.group_refused_drafts);
    try testing.expectEqual(@as(u64, 1), gen_gain_plain.drafter_stats.group_plain);
    try testing.expectEqual(@as(u64, 0), gen_gain_plain.drafter_stats.group_plain_cap);
    try testing.expectEqual(@as(u64, 1), gen_gain_plain.drafter_stats.group_plain_gain);
}

test "hy4 evalGroupVerdicts batches multi-slot verdicts with greedy and seeded parity" {
    const testing = std.testing;
    const hy4_drafter = @import("hy4_drafter.zig");
    try mlx.requireGpu();
    mlx.engine.allowLatePipelines("synthetic vocab=16 verdict test compiles shapes outside earlier fixture warms");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var xfm = @import("../test_support.zig").testTrunk("hy_v4_flash");
    xfm.s = s;
    xfm.arch = .hy4flash;

    const vocab: usize = 16;
    const n_slots: usize = 3;
    const id0 = [_]u32{ 1, 2, 3 };
    const id1 = [_]u32{ 4, 5 };
    const id2 = [_]u32{ 6, 7, 8, 9 };
    const ids_list = [n_slots][]const u32{ &id0, &id1, &id2 };

    var views: [n_slots]mlx.mlx_array = @splat(mlx.mlx_array_new());
    defer for (&views) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    for (ids_list, 0..) |ids, si| {
        var data: [4 * 16]f32 = @splat(-5.0);
        for (0..ids.len) |r| {
            const target: usize = if (r + 1 < ids.len) ids[r + 1] else (10 + si);
            data[r * vocab + target] = 12.0;
        }
        const shape = [_]c_int{ 1, @intCast(ids.len), @intCast(vocab) };
        const raw = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
        defer _ = mlx.mlx_array_free(raw);
        try mlx.check(mlx.mlx_astype(&views[si], raw, .float32, s));
    }

    var slots: [n_slots]Slot = undefined;
    for (&slots, 0..) |*sl, si| {
        sl.* = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
        var g: Generator = undefined;
        g.xfm = &xfm;
        g.generated_ids = .empty;
        g.sampling = switch (si) {
            0 => .{ .temperature = 0.0, .draw_root = 101 },
            1 => .{ .temperature = 0.7, .top_p = 0.95, .seed = 7, .draw_root = 202 },
            else => .{ .temperature = 0.0, .draw_root = 303 },
        };
        sl.legacy_gen = g;
    }
    const batch = [_]*Slot{ &slots[0], &slots[1], &slots[2] };
    const verify_idx = [_]usize{ 0, 1, 2 };

    var want: [n_slots]hy4_drafter.rounds.Verdict = undefined;
    for (0..n_slots) |si| {
        want[si] = try hy4_drafter.rounds.verdictOf(hy4_drafter.rounds.verdictInFor(&batch[si].legacy_gen.?, views[si], ids_list[si], null));
    }

    var got: [n_slots]hy4_drafter.rounds.Verdict = undefined;
    try evalGroupVerdicts(&xfm, &batch, &verify_idx, &views, &ids_list, false, &got);
    for (0..n_slots) |si| {
        try testing.expectEqual(want[si], got[si]);
    }
    // Empty verifying slice is a clean no-op even when planned=true.
    try evalGroupVerdicts(&xfm, &batch, &.{}, &.{}, &.{}, true, &got);
}

test "hy4 cost_policy pins resident/streamed priors, measured-plain and sparse guards, and admits 65-79% coding drafts at N=8" {
    var cost = group_policy.GroupCost.forLoad(cost_policy, true);
    try std.testing.expectApproxEqAbs(@as(f64, 12.4), cost.base_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), cost.row_ms, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), cost.draft_ms, 1e-9);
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
    streamed.observeVerify(4, 16, 55.0 + 12.0 * 14.0, 0.0, 5.0);
    try std.testing.expectEqual(@as(u32, 1), streamed.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75 * 5.0 + 0.25 * 14.0), streamed.row_ms, 1e-9);

    const med_code = [_]f32{ 0.70, 0.68 };
    const prose = [_]f32{ 0.35, 0.25 };
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(3);
    const probs = [_][]const f32{ &med_code, &med_code, &med_code, &med_code, &prose, &prose, &prose, &prose };
    var out: [8]usize = undefined;
    group_policy.allocateGroupWidths(8, 16, cost.plainAt(8), cost.row_ms, &mins, &maxs, &probs, &out);
    for (0..4) |i| try std.testing.expect(out[i] >= 2);
    for (4..8) |i| try std.testing.expectEqual(@as(usize, 1), out[i]);

    // Unmeasured plain_ms[8] and sparse rounds skip row_ms fitting; dense verify adapts with alpha = 0.25.
    cost.observeVerify(8, 16, 80.0, 0.5, 4.0);
    try std.testing.expectEqual(@as(u32, 0), cost.row_samples);
    cost.observePlain(8, 50.0);
    cost.observeVerify(8, 12, 66.0, 0.5, 4.0);
    try std.testing.expectEqual(@as(u32, 0), cost.row_samples);
    cost.observeVerify(8, 16, 90.0, 0.0, 5.0);
    try std.testing.expectEqual(@as(u32, 1), cost.row_samples);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75 * 2.5 + 0.25 * 5.0), cost.row_ms, 1e-9);
    const high_row_ms = cost.row_ms;
    cost.observePlain(8, 50.0);
    try std.testing.expectApproxEqAbs(high_row_ms + 0.02 * (2.5 - high_row_ms), cost.row_ms, 1e-9);
}

test "hy4 grouped .rows pushRowsLmHeadNax eligibility predicate requires STQ head, unseeded non-greedy slots, and > 8 rows" {
    const testing = std.testing;
    const exl3 = @import("sushi_exl3");
    const prof = exl3.device.withProfile(exl3.device.Profile.from("g17d", .{ .major = 26, .minor = 2 }, false));
    defer prof.end();

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m: hy4_model.Model = undefined;
    m.s = s;
    m.lm_head_stq = .{
        .w = mlx.mlx_array_new(),
        .suh = mlx.mlx_array_new(),
        .svh = mlx.mlx_array_new(),
        .dec = exl3.format.Decode.tabled(.spec1, .w15),
    };

    var s_unseeded0 = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    var s_unseeded1 = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    var s_greedy = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    var s_seeded = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    var g_unseeded: Generator = undefined;
    g_unseeded.sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = null };
    var g_greedy = g_unseeded;
    g_greedy.sampling = .{ .temperature = 0.0, .seed = null };
    var g_seeded = g_unseeded;
    g_seeded.sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = 7 };
    s_unseeded0.legacy_gen = g_unseeded;
    s_unseeded1.legacy_gen = g_unseeded;
    s_greedy.legacy_gen = g_greedy;
    s_seeded.legacy_gen = g_seeded;

    const all_unseeded = [_]*Slot{ &s_unseeded0, &s_unseeded1 };
    const with_greedy = [_]*Slot{ &s_unseeded0, &s_greedy };
    const with_seeded = [_]*Slot{ &s_unseeded0, &s_seeded };

    try testing.expect(group_sched.allSlotsUnseededNonGreedy(&all_unseeded));
    try testing.expect(!group_sched.allSlotsUnseededNonGreedy(&with_greedy));
    try testing.expect(!group_sched.allSlotsUnseededNonGreedy(&with_seeded));
    try testing.expect(!group_sched.allSlotsUnseededNonGreedy(&.{}));

    try testing.expect(group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &all_unseeded, 9));
    try testing.expect(group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &all_unseeded, 16));
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &all_unseeded, 8));
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &with_greedy, 16));
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &with_seeded, 16));

    s_unseeded0.legacy_gen = null;
    s_unseeded0.sampling = .{ .temperature = 0.8, .seed = null };
    try testing.expect(group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &all_unseeded, 12));
    s_unseeded0.sampling.top_k = 1;
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .top_p = 0.0, .seed = null };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .top_p = std.math.nan(f32), .seed = null };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .min_p = 1.0, .seed = null };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &all_unseeded, 12));
    s_unseeded0.sampling = .{ .temperature = 0.8, .min_p = std.math.nan(f32), .seed = null };
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &all_unseeded, 12));

    m.lm_head_stq = null;
    try testing.expect(!group_sched.batchAllowsLmHeadNax(m.lm_head_stq != null, &all_unseeded, 16));
}

test "hy4_sched: slotMaxDrafts and groupDraftPlanWidth clamp pre-draftBatch widths" {
    const testing = std.testing;
    const depth_bounds = @import("../mtp_depth_bounds.zig");
    const Policy = @import("../drafter_rows.zig").Policy;
    const Range = @import("../drafter_rows.zig").Range;

    var gen: Generator = undefined;
    gen.drafter_on = true;
    gen.done = false;
    gen.spec_disabled_runtime = false;
    gen.max_tokens = 100;
    gen.completion_tokens = 0;
    gen.drafter_diag = .off;
    gen.drafter_policy = Policy.init(.{}, 5);

    // Default unbounded: capped at dfly.draft (5), verify_rows_max - 1 (7), and cap - n.
    try testing.expectEqual(@as(usize, 5), slotMaxDrafts(&gen, 5, 16, 2));
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 4, 2));
    try testing.expectEqual(@as(usize, 0), slotMaxDrafts(&gen, 5, 2, 2));
    // For wide blocks (max_d > 5), the adaptive draftLimit ladder starts at rung 1 (5 drafts)
    // and climbs to rung 2 (8 drafts), where verify_rows_max - 1 (7) clamps pre-draftBatch.
    gen.drafter_policy.range = Range.of(.{}, 10);
    try testing.expectEqual(@as(usize, 5), slotMaxDrafts(&gen, 10, 16, 2));
    gen.drafter_policy.draft_rung = 2;
    try testing.expectEqual(@as(usize, 7), slotMaxDrafts(&gen, 10, 16, 2));
    gen.drafter_policy.draft_rung = 1;
    gen.drafter_policy.range = Range.of(.{}, 5);

    // --mtp-max-depth 2 clamps via drafter_policy.range.max_rows (= 3 => 2 drafts).
    gen.drafter_policy.range = Range.of(depth_bounds.Bounds{ .max = 2 }, 5);
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 16, 2));

    // Range pinned to max_rows = 1 leaves 0 drafts.
    gen.drafter_policy.range.max_rows = 1;
    try testing.expectEqual(@as(usize, 0), slotMaxDrafts(&gen, 5, 16, 2));

    // Policy.draftLimit() (= 2 when low_stages == 3 and min_rows == 1) clamps pre-draftBatch too.
    gen.drafter_policy.range = Range.of(.{}, 5);
    gen.drafter_policy.low_stages = 3;
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 16, 2));
    gen.drafter_policy.low_stages = 0;

    // drafter_diag = .rows overrides policy and clamps to r -| 1.
    gen.drafter_diag = .{ .rows = 3 };
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 16, 2));
    gen.drafter_diag = .{ .rows = 1 };
    try testing.expectEqual(@as(usize, 0), slotMaxDrafts(&gen, 5, 16, 2));
    gen.drafter_diag = .off;

    // Remaining tokens (`max_tokens - completion_tokens`) clamps pre-draftBatch; rem <= 1 yields 0.
    gen.max_tokens = 10;
    gen.completion_tokens = 7;
    try testing.expectEqual(@as(usize, 2), slotMaxDrafts(&gen, 5, 16, 2));
    gen.completion_tokens = 8;
    try testing.expectEqual(@as(usize, 1), slotMaxDrafts(&gen, 5, 16, 2));
    gen.completion_tokens = 9;
    try testing.expectEqual(@as(usize, 0), slotMaxDrafts(&gen, 5, 16, 2));
    gen.completion_tokens = 10;
    try testing.expectEqual(@as(usize, 0), slotMaxDrafts(&gen, 5, 16, 2));

    // groupDraftPlanWidth respects `groupDraftWidth` for nd >= 2 and `block` for nd == 1, clamped by max_needed_d.
    try testing.expectEqual(@as(usize, 5), groupDraftPlanWidth(5, 16, 2, 5));
    try testing.expectEqual(@as(usize, 2), groupDraftPlanWidth(5, 16, 2, 2));
    try testing.expectEqual(@as(usize, 3), groupDraftPlanWidth(5, 16, 4, 5));
    try testing.expectEqual(@as(usize, 2), groupDraftPlanWidth(5, 16, 4, 2));
    try testing.expectEqual(@as(usize, 2), groupDraftPlanWidth(5, 16, 1, 2));
    try testing.expectEqual(@as(usize, 0), groupDraftPlanWidth(5, 16, 2, 0));
}

test "hy4_sched: groupForward clamps draft_w before draftBatch for max depth, drafter_diag, max_tokens, and skips rem <= 1" {
    const testing = std.testing;
    const KVCache = @import("../kv_cache.zig").KVCache;
    const hy4_dfly = @import("hy4_dfly.zig");
    const hy4_drafter = @import("hy4_drafter.zig");
    const depth_bounds = @import("../mtp_depth_bounds.zig");
    const Policy = @import("../drafter_rows.zig").Policy;
    const Range = @import("../drafter_rows.zig").Range;

    try mlx.requireGpu();
    mlx.engine.allowLatePipelines("synthetic dim=16/vocab=16 groupForward test compiles shapes outside earlier fixture warms");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const prev_calls = knobs.draft_batch_calls_for_test;
    const prev_w = knobs.last_draft_w_for_test;
    defer {
        knobs.draft_batch_calls_for_test = prev_calls;
        knobs.last_draft_w_for_test = prev_w;
    }

    const Ops = @import("../mlx_ops.zig").Ops;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const dim: c_int = 16;
    const hc_mult: c_int = 4;
    const vocab: c_int = 16;
    const ones_vd = try o.ones(&.{ vocab, dim }, .bfloat16);
    var lm_host: [16 * 16]f32 = @splat(0);
    @memset(lm_host[3 * 16 .. 4 * 16], 1.0);
    const lm_raw = try mlx.newData(&lm_host, &[_]c_int{ vocab, dim }, .float32);
    defer _ = mlx.mlx_array_free(lm_raw);
    const lm_vd = try o.cast(lm_raw, .bfloat16);
    const ones_d = try o.ones(&.{dim}, .float32);
    const zeros_1d = try o.zeros(&.{ 1, dim }, .float32);
    const zeros_hc_fn = try o.zeros(&.{ hc_mult, hc_mult * dim }, .float32);
    const zeros_hc_base = try o.zeros(&.{hc_mult}, .float32);
    const zeros_1 = try o.zeros(&.{1}, .float32);
    const zeros_d2d = try o.zeros(&.{ dim, 2 * dim }, .bfloat16);
    const zeros_dd = try o.zeros(&.{ dim, dim }, .bfloat16);
    const zeros_1d_proj = try o.zeros(&.{ 1, dim }, .bfloat16);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{
            .vocab = @intCast(vocab),
            .dim = @intCast(dim),
            .layers = 0,
            .hc_mult = @intCast(hc_mult),
            .hc_eps = 1e-4,
            .hc_magnitude = 1.0,
            .eps = 1e-5,
            .window = 4,
            .dfly = .{ .draft = 5, .mask_id = 1 },
        },
        .s = s,
        .embed = ones_vd,
        .lm_head = lm_vd,
        .final_norm = ones_d,
        .head_mix = .{ .fn_ = zeros_hc_fn, .base = zeros_hc_base, .scale = zeros_1 },
        .keep_hidden = true,
        .serves_requests = true,
    };
    const drafter = hy4_dfly.Drafter{
        .gpa = testing.allocator,
        .layers = &.{},
        .enorm = ones_d,
        .hnorm = ones_d,
        .eh_proj = .{ .w = zeros_d2d },
        .fusion_gate = zeros_1d,
        .embed_norm = ones_d,
        .hidden_norm = ones_d,
        .correction = .{
            .gate = .{ .w = zeros_d2d },
            .up = .{ .w = zeros_d2d },
            .down = .{ .w = zeros_dd },
        },
        .conf_w = zeros_1d_proj,
        .conf_b = zeros_1,
        .final_norm = ones_d,
    };

    var xfm = @import("../test_support.zig").testTrunk("hy_v4_flash");
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.config.vocab_size = @intCast(vocab);
    xfm.arch_state.hy4flash.model = &m;
    xfm.arch_state.hy4flash.drafter = drafter;
    defer {
        xfm.arch_state.hy4flash.model = null;
        xfm.arch_state.hy4flash.drafter = null;
    }

    var req0: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 1 };
    defer req0.deinit();
    var req1: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 1 };
    defer req1.deinit();
    var kv0 = try KVCache.init(testing.allocator, 0);
    defer kv0.deinit();
    kv0.step = 1;
    var kv1 = try KVCache.init(testing.allocator, 0);
    defer kv1.deinit();
    kv1.step = 1;
    var off0: usize = 0;
    var off1: usize = 0;

    var empty_tok = @import("../text/tokenizer.zig").Tokenizer.initEmpty(testing.allocator);
    defer empty_tok.deinit();

    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    defer sch.deinitCleanupQueueForTest();

    const slot0 = try testing.allocator.create(Slot);
    slot0.* = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    defer if (slot0.cleanup_next == null and sch.cleanup_tail != slot0) slot0.deinit();
    slot0.max_tokens = 64;
    const slot1 = try testing.allocator.create(Slot);
    slot1.* = Slot.initForTest(testing.io, testing.allocator, @import("../scheduler.zig").testSlotModel());
    defer if (slot1.cleanup_next == null and sch.cleanup_tail != slot1) slot1.deinit();
    slot1.max_tokens = 64;

    var prompt_buf = [_]u32{2};
    const g_base: Generator = .{
        .xfm = &xfm,
        .ctx = .{ .cache = &kv0, .moe_seq_offset = &off0, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .arch_ctx = .{} },
        .tok = &empty_tok,
        .next_token_id = 3,
        .step = 0,
        .max_tokens = 64,
        .sampling = .{ .temperature = 0 },
        .prompt_tokens = 1,
        .completion_tokens = 0,
        .finish_reason = "length",
        .done = false,
        .eos_token_ids = &.{},
        .generated_ids = .empty,
        .timeout_ns = 0,
        .timer = @import("../io_util.zig").Stopwatch.init(testing.io),
        .opts = .{ .max_mtp_ctx = 4096 },
        .prompt_ids_owned = &prompt_buf,
        .drafter_on = true,
        .drafter_copy = false,
        .drafter_policy = Policy.init(.{}, 5),
    };

    slot0.legacy_gen = g_base;
    slot0.legacy_gen.?.ctx.arch_ctx.hy4flash.request = &req0;
    slot1.legacy_gen = g_base;
    slot1.legacy_gen.?.ctx.cache = &kv1;
    slot1.legacy_gen.?.ctx.moe_seq_offset = &off1;
    slot1.legacy_gen.?.ctx.arch_ctx.hy4flash.request = &req1;

    const h0 = try o.result(try o.ones(&.{ 1, dim }, .float32));
    req0.last_hidden = h0;
    const h1 = try o.result(try o.ones(&.{ 1, dim }, .float32));
    req1.last_hidden = h1;
    try testing.expect(hy4_drafter.groupEligible(&slot0.legacy_gen.?));

    // 1. --mtp-max-depth 2 (`range.max_rows = 3`): draft_w clamped to 2 before draftBatch.
    slot0.legacy_gen.?.drafter_policy.range = Range.of(depth_bounds.Bounds{ .max = 2 }, 5);
    slot1.legacy_gen.?.drafter_policy.range = Range.of(depth_bounds.Bounds{ .max = 2 }, 5);
    knobs.draft_batch_calls_for_test = 0;
    knobs.last_draft_w_for_test = 0;
    {
        var batch_buf = [_]*Slot{ slot0, slot1 };
        var batch: []*Slot = &batch_buf;
        const next_toks = [_]u32{ 3, 3 };
        const ctxs = [_]*ForwardCtx{ &slot0.legacy_gen.?.ctx, &slot1.legacy_gen.?.ctx };
        const out = try group_rt.groupForward(&sch, testing.allocator, &xfm, &batch, &next_toks, &ctxs);
        defer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            testing.allocator.free(out);
        }
        try testing.expectEqual(@as(u64, 1), knobs.draft_batch_calls_for_test);
        try testing.expectEqual(@as(usize, 2), knobs.last_draft_w_for_test);
    }

    // 2. Policy.draftLimit() (`low_stages == 3`, short_drafts = 2): draft_w clamped to 2 before draftBatch.
    slot0.legacy_gen.?.drafter_policy.range = Range.of(.{}, 5);
    slot1.legacy_gen.?.drafter_policy.range = Range.of(.{}, 5);
    slot0.legacy_gen.?.drafter_policy.low_stages = 3;
    slot1.legacy_gen.?.drafter_policy.low_stages = 3;
    {
        var batch_buf = [_]*Slot{ slot0, slot1 };
        var batch: []*Slot = &batch_buf;
        const next_toks = [_]u32{ 3, 3 };
        const ctxs = [_]*ForwardCtx{ &slot0.legacy_gen.?.ctx, &slot1.legacy_gen.?.ctx };
        const out = try group_rt.groupForward(&sch, testing.allocator, &xfm, &batch, &next_toks, &ctxs);
        defer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            testing.allocator.free(out);
        }
        try testing.expectEqual(@as(u64, 2), knobs.draft_batch_calls_for_test);
        try testing.expectEqual(@as(usize, Policy.short_drafts), knobs.last_draft_w_for_test);
    }

    // 3. drafter_diag = .rows(2): draft_w clamped to 1 before draftBatch.
    slot0.legacy_gen.?.drafter_policy.low_stages = 0;
    slot1.legacy_gen.?.drafter_policy.low_stages = 0;
    slot0.legacy_gen.?.drafter_diag = .{ .rows = 2 };
    slot1.legacy_gen.?.drafter_diag = .{ .rows = 2 };
    {
        var batch_buf = [_]*Slot{ slot0, slot1 };
        var batch: []*Slot = &batch_buf;
        const next_toks = [_]u32{ 3, 3 };
        const ctxs = [_]*ForwardCtx{ &slot0.legacy_gen.?.ctx, &slot1.legacy_gen.?.ctx };
        const out = try group_rt.groupForward(&sch, testing.allocator, &xfm, &batch, &next_toks, &ctxs);
        defer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            testing.allocator.free(out);
        }
        try testing.expectEqual(@as(u64, 3), knobs.draft_batch_calls_for_test);
        try testing.expectEqual(@as(usize, 1), knobs.last_draft_w_for_test);
    }

    // 4. Both slots with rem <= 1: skips draftBatch completely and falls back to plainBatchedForward.
    slot0.legacy_gen.?.drafter_diag = .off;
    slot1.legacy_gen.?.drafter_diag = .off;
    slot0.legacy_gen.?.max_tokens = slot0.legacy_gen.?.completion_tokens + 1;
    slot1.legacy_gen.?.max_tokens = slot1.legacy_gen.?.completion_tokens + 1;
    {
        var batch_buf = [_]*Slot{ slot0, slot1 };
        var batch: []*Slot = &batch_buf;
        const next_toks = [_]u32{ 3, 3 };
        const ctxs = [_]*ForwardCtx{ &slot0.legacy_gen.?.ctx, &slot1.legacy_gen.?.ctx };
        const out = try group_rt.groupForward(&sch, testing.allocator, &xfm, &batch, &next_toks, &ctxs);
        defer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            testing.allocator.free(out);
        }
        try testing.expectEqual(@as(u64, 3), knobs.draft_batch_calls_for_test);
        try testing.expectEqual(@as(usize, 2), out.len);
    }

    // 5. max_tokens remaining: slot0 has rem = 2 (1 draft), slot1 has rem = 1 (excluded => nd = 1, draft_w = 1).
    slot0.legacy_gen.?.max_tokens = slot0.legacy_gen.?.completion_tokens + 2;
    slot1.legacy_gen.?.max_tokens = slot1.legacy_gen.?.completion_tokens + 1;
    {
        var batch_buf = [_]*Slot{ slot0, slot1 };
        var batch: []*Slot = &batch_buf;
        const next_toks = [_]u32{ 3, 3 };
        const ctxs = [_]*ForwardCtx{ &slot0.legacy_gen.?.ctx, &slot1.legacy_gen.?.ctx };
        const out = try group_rt.groupForward(&sch, testing.allocator, &xfm, &batch, &next_toks, &ctxs);
        defer {
            for (out) |a| _ = mlx.mlx_array_free(a);
            testing.allocator.free(out);
        }
        try testing.expectEqual(@as(u64, 4), knobs.draft_batch_calls_for_test);
        try testing.expectEqual(@as(usize, 1), knobs.last_draft_w_for_test);
        // slot1 was excluded from drafting and returned as a plain logit row.
        try testing.expectEqual(@as(usize, 1), out.len);
        try testing.expectEqual(@as(usize, 1), batch.len);
    }
}

test "hy4 streamed c=4 recovers from transient row_ms spike via finalizeTemplateWidths plain_gain probe" {
    const t = std.testing;
    const hy4_plan = @import("hy4_plan.zig");
    var narrow_templates: [hy4_plan.max_group_templates][max_rows]u16 = undefined;
    const n_tpl = hy4_plan.groupWidthTemplates(4, 16, 4, &narrow_templates);
    const mins4: [4]usize = @splat(1);
    const maxs4: [4]usize = @splat(5);
    const p65 = [_]f32{ 0.65, 0.65, 0.60, 0.55 };
    const probs4: [4][]const f32 = @splat(&p65);
    var desired_rows: [4]usize = @splat(1);
    var perm: [4]usize = .{ 0, 1, 2, 3 };
    var final_rows: [4]usize = @splat(1);

    for ([_]bool{ false, true }) |use_narrow| {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(cost_policy, false);
        gs.cost.observePlain(4, 55.0);
        gs.gates[4].serial_ms = 55.0 / 4.0;
        gs.cost.row_ms = 14.0; // transient SSD spike above break-even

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
            gs.observeVerify(4, total_rows, 5.0, 55.0 + @as(f64, @floatFromInt(total_rows - 4)) * 4.0, 1.5, 7, false, false);
        }
        try t.expect(spec_rounds >= 10);
        try t.expect(gs.cost.row_ms < 8.0);
    }
}
