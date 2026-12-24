//! Hy4-Flash as the scheduler sees it: one request at a time, as a streamed DeepSeek load. Restore points go to the SSD
//! tier as the prefill takes them, and the live record's reach it before its state is lost (`hy4_prefix`).
const std = @import("std");
const model = @import("../model.zig");
const api = @import("../tensor/api.zig");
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
// Folded from legacy `hy4_sched_zig`.
pub var groups_on_for_test: bool = false;
pub var group_ticks_for_test: u64 = 0;
pub var groups_refused_for_test: u64 = 0;
pub const CopyStreamForTest = struct { request: *hy4_model.Request, tokens: []const u32 };
pub var copy_streams_for_test: ?[]const CopyStreamForTest = null;
pub var last_draft_w_for_test: usize = 0;
pub var draft_batch_calls_for_test: u64 = 0;

pub fn initRequest(allocator: std.mem.Allocator, config: *const model.ModelConfig) !?hy4_model.Request {
    _ = config;
    return try hy4_model.Request.init(allocator, 0);
}

const max_rows: usize = group_policy.max_rows;
comptime {
    std.debug.assert(max_rows == @as(usize, @intCast(@import("sushi_trellis").project_rows.NAX_ROWS_MAX)));
}

pub const rows_company_min: usize = 2;
const pickPlannedTemplate = group_policy.pickPlannedTemplate;

const SchedSpec = struct {
    pub const arch_field = "hy4flash";
    pub const arch_tag = .hy4flash;
    pub const prefix_log_tag = "[hy4-prefix]";
    pub const group_engaged_log = "[hy4-groups] grouped DFly2.1 engaged";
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
        return groups_on_for_test;
    }

    pub fn incGroupTicksForTest() void {
        group_ticks_for_test += 1;
    }

    pub fn noteGroupsRefused(widths: []const u16) void {
        groups_refused_for_test += 1;
        if (@import("builtin").is_test) return;
        var buf: [256]u8 = undefined;
        const text = std.fmt.bufPrint(&buf, "[hy4-groups] a group tick of widths {any} has no planned root; it decodes as plain rows\n", .{widths}) catch return;
        @import("../log.zig").info("{s}", .{text});
    }

    pub fn onTestDraftBatch(draft_w: usize) void {
        last_draft_w_for_test = draft_w;
        draft_batch_calls_for_test += 1;
    }

    pub fn afterTestDraftBatch(batch: []const *Slot, reqs: []const *hy4_model.Request, draft_slot_idx: []const usize, blocks: []@import("hy4_dfly.zig").Drafter.Draft) void {
        if (copy_streams_for_test) |streams| {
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
    pub fn writeGroupBlock(m: *hy4_model.Model, req: *hy4_model.Request, joined: api.Arr, start: c_int, end: c_int, _: usize, s: api.Stream) !api.Arr {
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

