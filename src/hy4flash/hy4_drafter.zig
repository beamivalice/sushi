//! Hy4-Flash's drafter slot: DFly2 (`hy4_dfly`) in the shared drafter rounds (`drafter_round.Rounds`). A round drafts a
//! block `[t1, mask × draft]` from the model's own state, verifies `[t1, drafts]` through the trunk with a mark taken
//! before it (`Model.mark`), and keeps the first `accepted + 1` rows by rolling back to the mark and running them again
//! (`Model.rollbackTo`). There is no head to step: `arch/drafter.zig` answers every head operation with its default.
const api = @import("../tensor/api.zig");
const trunk_mod = @import("../trunk.zig");
const drafter_round = @import("../drafter_round.zig");
const cooler_kit = @import("../arch/cooler_kit.zig");
const hy4_dfly = @import("hy4_dfly.zig");
const hy4_drafter_head = @import("hy4_drafter_head.zig");
const hy4_plan = @import("hy4_plan.zig");
const hy4_forward = @import("hy4_forward.zig");
const expectError = @import("../test_expect.zig").expectError;
const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;

/// The widest verify a round runs: the pending token and its drafts, and room past them.
pub const max_rows: usize = 16;

const Spec = struct {
    pub const arch_field = "hy4flash";
    pub const state_mod = @import("hy4_state.zig");
    pub const plan_mod = hy4_plan;
    pub const head_mod = hy4_drafter_head;
    pub const Request = @import("hy4_model.zig").Request;
    pub const Draft = hy4_dfly.Drafter.Draft;
    pub const Verify = @import("hy4_state.zig").State.Verify;
    pub const max_rows: usize = 16;
    pub const max_batch_slots: usize = hy4_dfly.Drafter.max_batch_slots;
    pub const max_verdict_rows: usize = 16;
    pub const diag_env = "SUSHI_HY4_DFLY2_ROWS";
    pub const copy_narrow: usize = @intCast(hy4_forward.verify_rows_max - 1);
    pub const ModelMissingErr = error.Hy4ModelMissing;
    pub const DrafterMissingErr = error.Hy4DflyMissing;
    pub const RowsWidthErr = error.Hy4RowsWidth;
    pub const NoRequestErr = error.Hy4NoRequest;
    pub const CachePositionMismatchErr = error.Hy4CachePositionMismatch;
    pub const VerifyOpenErr = error.Hy4VerifyOpen;
    pub const VerifyNotOpenErr = error.Hy4VerifyNotOpen;

    pub fn tryFastKeepRows(m: *@import("hy4_model.zig").Model, mk: *const @import("hy4_kv.zig").Mark, keep: usize) bool {
        return m.keepRowsApplies(mk, keep);
    }

    pub fn widthExact(xfm: *Trunk) bool {
        const m = xfm.arch_state.hy4flash.model orelse return false;
        if (!api.isStream(m.s) or !api.streamIsGpu(m.s)) return false;
        if (m.quant.trunk == null or m.quant.expert == null) return false;
        if (m.config.dfly.draft + 1 > @import("hy4_config.zig").verify_rows_max) return false;
        return true;
    }

    pub fn vocab(xfm: *Trunk) usize {
        return if (xfm.arch_state.hy4flash.model) |m| m.config.vocab else 0;
    }

    pub fn copyArm(xfm: *Trunk, exact: bool) ?drafter_round.CopyArm {
        const m = xfm.arch_state.hy4flash.model orelse return null;
        if (!exact) return null;
        return .{ .exact_rows = @intCast(hy4_forward.verify_rows_max), .block = m.config.dfly.draft };
    }

    pub fn narrowVerifyMax(xfm: *Trunk) ?usize {
        const m = xfm.arch_state.hy4flash.model orelse return null;
        const p = m.plans orelse return null;
        return if (p.drafter != null) @intCast(hy4_forward.verify_rows_max) else 1;
    }
};

const Kit = cooler_kit.CoolerDrafter(Spec);

pub const kinds = Kit.kinds;
pub const head_kind = Kit.head_kind;
pub const Head = Kit.Head;
pub const headOf = Kit.headOf;
pub const groupEligible = Kit.groupEligible;
pub const draftBlock = Kit.draftBlock;
pub const draftBatch = Kit.draftBatch;
pub const beginGroupVerify = Kit.beginGroupVerify;
pub const finishGroupVerify = Kit.finishGroupVerify;
const Hooks = Kit.Hooks;
pub const rounds = Kit.rounds;
pub const nextDrafterRound = Kit.nextDrafterRound;
pub const drafterResumeAfterForced = Kit.drafterResumeAfterForced;

test "hy4 drafter: finish keeps r.verify intact on rollback failure so abort drops mark once and resets request" {
    const testing = @import("std").testing;
    const testTrunk = @import("../test_support.zig").testTrunk;
    const hy4_model = @import("hy4_model.zig");
    const hy4_state = @import("hy4_state.zig");
    const KVCache = @import("../kv_cache.zig").KVCache;
    const s = api.stream();

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = api.empty(),
        .lm_head = api.empty(),
        .final_norm = api.empty(),
        .head_mix = .{ .fn_ = api.empty(), .base = api.empty(), .scale = api.empty() },
    };
    var req: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 4, .marked = true, .epoch = 1 };
    defer req.deinit();
    // Stale mark epoch causes rollbackTo -> error.Hy4PointMismatch cleanly.
    var verify: hy4_state.State.Verify = .{
        .mark = .{ .pos = 2, .span = 2, .epoch = 999, .hidden = false },
        .ids = @splat(0),
        .n = 2,
    };
    verify.ids[0] = 1;
    verify.ids[1] = 2;
    req.verify = verify;

    var xfm = testTrunk("hy_v4_flash");
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.arch_state.hy4flash.model = &m;
    defer xfm.arch_state.hy4flash.model = null;

    var kv = try KVCache.init(testing.allocator, 0);
    defer kv.deinit();
    kv.step = 2;
    var off: usize = 0;
    var ctx = ForwardCtx{ .cache = &kv, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    ctx.arch_ctx.hy4flash.request = &req;

    try expectError(error.Hy4PointMismatch, finishGroupVerify(&xfm, &ctx, 0));
    // r.verify must still be open so caller errdefer -> Hooks.abort / dropVerifyReq resets the request!
    try testing.expect(req.verify != null);
    try testing.expectEqual(@as(usize, 4), req.pos);

    Hooks.abort(&xfm, &ctx);
    try testing.expect(req.verify == null);
    try testing.expectEqual(@as(usize, 0), req.pos);
    try testing.expectEqual(@as(usize, 0), kv.step);
    try testing.expect(!req.marked);
}

test "hy4 drafter: widthExact enforces hy4_config.verify_rows_max (8) and rejects draft=8..15" {
    const testing = @import("std").testing;
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const testTrunk = @import("../test_support.zig").testTrunk;
    const hy4_model = @import("hy4_model.zig");
    const hy4_config = @import("hy4_config.zig");
    const exl3 = @import("sushi_exl3");

    const dec: exl3.format.Decode = .mul1;
    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = es,
        .quant = .{ .trunk = dec, .expert = dec },
        .embed = api.empty(),
        .lm_head = api.empty(),
        .final_norm = api.empty(),
        .head_mix = .{ .fn_ = api.empty(), .base = api.empty(), .scale = api.empty() },
    };
    var xfm = testTrunk("hy_v4_flash");
    xfm.s = es;
    xfm.arch_state.hy4flash.model = &m;
    defer xfm.arch_state.hy4flash.model = null;

    // draft + 1 <= verify_rows_max (8) -> draft 0..7 accepted (including with --expert-cache-bias active).
    var fake_eng: @import("../expert_stream.zig").Engine = undefined;
    fake_eng.cache_bias = 0.35;
    m.experts = &fake_eng;
    defer m.experts = null;
    for (0..hy4_config.verify_rows_max) |d| {
        m.config.dfly.draft = @intCast(d);
        try testing.expect(Hooks.widthExact(&xfm));
        try testing.expect(Hooks.copyArm(&xfm) != null);
    }
    // draft = 8..15 (draft + 1 = 9..16 <= hy4_row.max_rows but > verify_rows_max) must be rejected.
    for (hy4_config.verify_rows_max..@as(u32, @intCast(@import("hy4_row.zig").max_rows))) |d| {
        m.config.dfly.draft = @intCast(d);
        try testing.expect(!Hooks.widthExact(&xfm));
    }
}

test "cooler_kit: finish updates ctx.cache.step before afterFinishVerify error and abort still resets request" {
    const testing = @import("std").testing;
    const testTrunk = @import("../test_support.zig").testTrunk;
    const hy4_model = @import("hy4_model.zig");
    const hy4_state = @import("hy4_state.zig");
    const KVCache = @import("../kv_cache.zig").KVCache;
    const s = api.stream();

    const FailingSpec = struct {
        pub const arch_field = Spec.arch_field;
        pub const state_mod = Spec.state_mod;
        pub const plan_mod = Spec.plan_mod;
        pub const head_mod = Spec.head_mod;
        pub const Request = Spec.Request;
        pub const Draft = Spec.Draft;
        pub const Verify = Spec.Verify;
        pub const max_rows = Spec.max_rows;
        pub const max_batch_slots = Spec.max_batch_slots;
        pub const max_verdict_rows = Spec.max_verdict_rows;
        pub const diag_env = Spec.diag_env;
        pub const copy_narrow = Spec.copy_narrow;
        pub const ModelMissingErr = Spec.ModelMissingErr;
        pub const DrafterMissingErr = Spec.DrafterMissingErr;
        pub const RowsWidthErr = Spec.RowsWidthErr;
        pub const NoRequestErr = Spec.NoRequestErr;
        pub const CachePositionMismatchErr = Spec.CachePositionMismatchErr;
        pub const VerifyOpenErr = Spec.VerifyOpenErr;
        pub const VerifyNotOpenErr = Spec.VerifyNotOpenErr;
        pub const widthExact = Spec.widthExact;
        pub const vocab = Spec.vocab;
        pub const copyArm = Spec.copyArm;

        pub fn afterFinishVerify(_: *hy4_state.State, _: *hy4_model.Model, _: *hy4_model.Request, _: []const u32) !void {
            return error.OutOfMemory;
        }
    };
    const FailingKit = cooler_kit.CoolerDrafter(FailingSpec);

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = api.empty(),
        .lm_head = api.empty(),
        .final_norm = api.empty(),
        .head_mix = .{ .fn_ = api.empty(), .base = api.empty(), .scale = api.empty() },
    };
    var req: hy4_model.Request = .{ .gpa = testing.allocator, .model = &m, .pos = 4, .marked = true, .epoch = 1 };
    defer req.deinit();
    req.verify = .{
        .mark = .{ .pos = 2, .span = 2, .epoch = 1, .hidden = false },
        .ids = @splat(0),
        .n = 2,
    };

    var xfm = testTrunk("hy_v4_flash");
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.arch_state.hy4flash.model = &m;
    defer xfm.arch_state.hy4flash.model = null;

    var kv = try KVCache.init(testing.allocator, 0);
    defer kv.deinit();
    kv.step = 2;
    var off: usize = 0;
    var ctx = ForwardCtx{ .cache = &kv, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    ctx.arch_ctx.hy4flash.request = &req;

    // `accepted = 1` -> keep == v.n == 2 (no rollback), clears r.verify, updates ctx.cache.step = r.pos, then fails in afterFinishVerify.
    try expectError(error.OutOfMemory, FailingKit.Hooks.finish(&xfm, &ctx, 1));
    try testing.expect(req.verify == null);
    try testing.expect(!req.marked);
    try testing.expectEqual(@as(usize, 4), req.pos);
    try testing.expectEqual(@as(usize, 4), kv.step);

    // Caller errdefer Hooks.abort must still reset model request pos to 0 even though r.verify is already null.
    FailingKit.Hooks.abort(&xfm, &ctx);
    try testing.expectEqual(@as(usize, 0), req.pos);
    try testing.expectEqual(@as(usize, 0), kv.step);

    // CoolerSched.dropVerify(reset = true) must also reset both req.pos and kv.step when r.verify == null,
    // while reset = false leaves both untouched.
    const MinSched = cooler_kit.CoolerSched(struct {
        pub const arch_field = Spec.arch_field;
        pub const arch_tag = .hy4flash;
        pub const Model = hy4_model.Model;
        pub const Request = hy4_model.Request;
        pub const prefix_mod = void;
        pub const plan_mod = Spec.plan_mod;
        pub const state_mod = Spec.state_mod;
        pub const drafter_mod = void;
    });
    req.pos = 5;
    kv.step = 5;
    MinSched.dropVerify(&xfm, &ctx, false);
    try testing.expectEqual(@as(usize, 5), req.pos);
    try testing.expectEqual(@as(usize, 5), kv.step);
    MinSched.dropVerify(&xfm, &ctx, true);
    try testing.expectEqual(@as(usize, 0), req.pos);
    try testing.expectEqual(@as(usize, 0), kv.step);
}

test "cooler_kit: UbenchMarks.ubenchMark drops prior mark before replacing it" {
    const testing = @import("std").testing;
    const testTrunk = @import("../test_support.zig").testTrunk;
    const hy4_model = @import("hy4_model.zig");
    const hy4_load = @import("hy4_load.zig");
    const s = api.stream();

    var m = hy4_model.Model{
        .gpa = testing.allocator,
        .config = .{ .layers = 0, .window = 4 },
        .s = s,
        .embed = api.empty(),
        .lm_head = api.empty(),
        .final_norm = api.empty(),
        .head_mix = .{ .fn_ = api.empty(), .base = api.empty(), .scale = api.empty() },
    };
    defer m.own.deinit();
    m.own.gpa = testing.allocator;
    m.own.model = &m;
    m.own.pos = 2;

    var xfm = testTrunk("hy_v4_flash");
    xfm.s = s;
    xfm.arch_state.hy4flash.model = &m;
    defer {
        hy4_load.ubenchDropMark(&xfm);
        xfm.arch_state.hy4flash.model = null;
    }

    try testing.expect(try hy4_load.ubenchMark(&xfm));
    try testing.expect(m.own.marked);
    const first_epoch = xfm.arch_state.hy4flash.ubench_mark.?.epoch;
    m.own.pos = 3;
    // Taking a second mark without dropping the first must cleanly drop the old mark and install the new one.
    try testing.expect(try hy4_load.ubenchMark(&xfm));
    try testing.expect(m.own.marked);
    try testing.expect(xfm.arch_state.hy4flash.ubench_mark.?.epoch != first_epoch or xfm.arch_state.hy4flash.ubench_mark.?.pos == 3);
    hy4_load.ubenchDropMark(&xfm);
    try testing.expect(!m.own.marked);
    try testing.expect(xfm.arch_state.hy4flash.ubench_mark == null);
}
