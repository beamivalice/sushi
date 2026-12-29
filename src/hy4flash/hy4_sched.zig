//! Hy4-Flash as the scheduler sees it: one request at a time, as a streamed DeepSeek load. Restore points go to the SSD
//! tier as the prefill takes them, and the live record's reach it before its state is lost (`hy4_prefix`).
const std = @import("std");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");
const trunk_mod = @import("../trunk.zig");
const api = @import("../tensor/api.zig");
const tp = @import("../tp_types.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_joined = @import("hy4_joined.zig");
const hy4_prefix = @import("hy4_prefix.zig");
const hy4_state = @import("hy4_state.zig");
const hy4_forward = @import("hy4_forward_call.zig").fwd;
const hy4_config = @import("hy4_config.zig");
const hy4_drafter = @import("hy4_drafter.zig");
const hy4_tp = @import("hy4_tp.zig");
const sched = @import("../arch/sched_types.zig");
const group_policy = @import("../group_spec_policy.zig");
const group_sched = @import("../group_sched.zig");
const cooler_kit = @import("../arch/cooler_kit.zig");
var groups_on_for_test: bool = false;
var group_ticks_for_test: u64 = 0;

pub fn initRequest(allocator: std.mem.Allocator, config: *const model.ModelConfig) !?hy4_model.Request {
    _ = config;
    return try hy4_model.Request.init(allocator, 0);
}

const max_rows: usize = group_policy.max_rows;
comptime {
    std.debug.assert(max_rows == @as(usize, @intCast(@import("sushi_trellis").project_rows.NAX_ROWS_MAX)));
}

pub const rows_company_min: usize = 2;

fn activeTpWorld() tp.TpWorld {
    if (!tp.on()) return .tp1;
    return tp.TpWorld.checkedFromSize(tp.effSize()) catch .tp2;
}

fn tpWorldFromConfig(config: *const model.ModelConfig) tp.TpWorld {
    if (tp.on()) return tp.TpWorld.checkedFromSize(tp.effSize()) catch .tp2;
    const rs = hy4_tp.resolvedRankSizeOrSingle(config);
    if (rs.size <= 1) return .tp1;
    return tp.TpWorld.checkedFromSize(rs.size) catch .tp2;
}

fn tpWorldForTrunk(xfm: *const trunk_mod.Trunk) tp.TpWorld {
    if (tp.on()) return tp.TpWorld.checkedFromSize(tp.effSize()) catch .tp2;
    if (hy4_state.ofConst(xfm).model) |m| {
        if (m.tp_shard) |sh| {
            if (sh.size > 1) return tp.TpWorld.checkedFromSize(sh.size) catch .tp2;
        }
    }
    return tpWorldFromConfig(&xfm.config);
}

/// TP-world-aware grouped cost policy: TP1 stays byte-for-byte identical to `SchedSpec.cost_policy`
/// (`hy4_tp.default_group_cost_policy`), while TP2+ loads calibrated priors and RDMA row caps from
/// `hy4_tp.specProfile`.
pub fn costPolicyForTp(config: *const model.ModelConfig, tp_world: tp.TpWorld) group_policy.CostPolicy {
    if (tp_world == .tp1) return SchedSpec.cost_policy;
    return hy4_tp.specProfile(config, tp_world).cost_policy;
}

pub fn costPolicyFor(config: *const model.ModelConfig) group_policy.CostPolicy {
    return costPolicyForTp(config, tpWorldFromConfig(config));
}

fn verifyCurveFor(n: usize, tp_world: tp.TpWorld) ?group_sched.VerifyCurve {
    return hy4_drafter.verifyCurveFor(n, tp_world);
}

fn verifyCurveActive(n: usize) ?group_sched.VerifyCurve {
    return verifyCurveFor(n, activeTpWorld());
}

const DrafterAdapter = struct {
    pub const free_narrow_widths = hy4_drafter.free_narrow_widths;
    pub const rounds = hy4_drafter.rounds;
    pub const groupEligible = hy4_drafter.groupEligible;
    pub const copy_narrow = hy4_drafter.copy_narrow;
    pub const copyArm = hy4_drafter.copyArm;
    pub const draftBatch = hy4_drafter.draftBatch;
    pub const beginGroupVerify = hy4_drafter.beginGroupVerify;
    pub const finishGroupVerify = hy4_drafter.finishGroupVerify;
    pub const verifyCurve = verifyCurveActive;
};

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
    pub const drafter_mod = DrafterAdapter;
    pub const max_concurrent_slots: usize = hy4_config.max_concurrent_slots;
    pub const verify_rows_max = hy4_forward.verify_rows_max;
    pub const sample_joined_cap: usize = @import("hy4_sample_plan.zig").max_verdict_rows;
    pub const ModelMissingErr = error.Hy4ModelMissing;
    pub const NoRequestErr = error.Hy4NoRequest;
    pub const NoGeneratorErr = error.Hy4NoGenerator;
    pub const RowsWidthErr = error.Hy4RowsWidth;

    /// Calibrated resident Hy4.1-Flash STQ TP1 grouped cost policy (single source of truth in
    /// `hy4_tp.default_group_cost_policy`); TP2+ overrides via `costPolicyFor(&xfm.config)` in `batchedForward`.
    pub const cost_policy: group_policy.CostPolicy = hy4_tp.default_group_cost_policy;

    pub fn expertCounts(config: *const model.ModelConfig) struct { experts: usize, top_k: usize } {
        return if (hy4_config.ofPtr(config)) |h| .{ .experts = h.experts, .top_k = h.top_k } else .{ .experts = 0, .top_k = 0 };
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
        if (@import("builtin").is_test) return;
        var buf: [256]u8 = undefined;
        const text = std.fmt.bufPrint(&buf, "[hy4-groups] a group tick of widths {any} has no planned root; it decodes as plain rows\n", .{widths}) catch return;
        @import("../log.zig").info("{s}", .{text});
    }

    pub const extendRows = hy4_joined.extendRows;
    pub const extendGroups = hy4_joined.extendGroups;
    pub fn writeGroupBlock(m: *hy4_model.Model, req: *hy4_model.Request, joined: api.Arr, start: c_int, end: c_int, _: usize, s: api.Stream) !api.Arr {
        return hy4_joined.writeGroupBlock(req, joined, start, end, m.logits_rows, s);
    }
};

const Kit = cooler_kit.CoolerSched(SchedSpec);

const packed_prefill = @import("hy4_packed_prefill.zig");
pub const packedMaxTokens = packed_prefill.packedMaxTokens;
pub const packedPrefillEligible = packed_prefill.packedPrefillEligible;
pub const forwardPrefillRows = packed_prefill.forwardPrefillRows;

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
pub fn batchedForward(
    sch: sched.BatchCtx,
    allocator: std.mem.Allocator,
    xfm: *trunk_mod.Trunk,
    batch: *[]*sched.SlotView,
    next_tokens: []const u32,
    ctxs: []const *trunk_mod.ForwardCtx,
    rope_offsets: []const u32,
    arm: sched.BatchArm,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    const gs = Kit.GroupTraits.groupSched(xfm);
    if (!gs.inited) {
        gs.ensure(costPolicyForTp(&xfm.config, tpWorldForTrunk(xfm)), xfm.config.expert_resident);
    }
    return Kit.batchedForward(sch, allocator, xfm, batch, next_tokens, ctxs, rope_offsets, arm, hidden_rows);
}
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

comptime {
    std.debug.assert(SchedSpec.cost_policy.resident.base_ms == 14.5);
    std.debug.assert(SchedSpec.cost_policy.resident.row_ms == 1.35);
    std.debug.assert(SchedSpec.cost_policy.resident.draft_ms == 2.7);
    std.debug.assert(SchedSpec.cost_policy.resident.cliff_rows == 16);
    std.debug.assert(SchedSpec.cost_policy.stale_plain_rounds == group_policy.GroupSchedState.plain_gain_probe_interval);

    // TP1 verifyCurve stays byte-for-byte unchanged; TP2/TP4 curves stay strictly below TP1
    // within 4..8 and match the 1.05 ms/row TP2 resident slope prior.
    std.debug.assert(verifyCurveFor(3, .tp2) == null);
    std.debug.assert(verifyCurveFor(9, .tp2) == null);
    for (4..9) |n| {
        const c1 = verifyCurveFor(n, .tp1).?;
        const orig = hy4_drafter.verifyCurve(n).?;
        std.debug.assert(std.meta.eql(c1, orig));
        const c2 = verifyCurveFor(n, .tp2).?;
        const c4 = verifyCurveFor(n, .tp4).?;
        std.debug.assert(c2.plain_ms < c1.plain_ms);
        std.debug.assert(c2.at16_ms < c1.at16_ms);
        std.debug.assert(c2.at24_ms < c1.at24_ms);
        std.debug.assert(c2.at32_ms < c1.at32_ms);
        std.debug.assert(c4.plain_ms < c2.plain_ms);
        std.debug.assert(@abs(c2.marginalSlope(n) - 1.05) < 1e-9);
    }
}
