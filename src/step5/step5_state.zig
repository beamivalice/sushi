//! What a Step-5-Preview model owns beyond the trunk shell (`Trunk.arch_state.step5`, `arch/arch_state.zig`):
//! its composed Cooler model and the pack's text tensors moved out of the loader's map so they live as long as it,
//! leaving `vision_model.*` and `vit_large_projector.*` in the loader's map for `VisionEncoder`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const trunk = @import("../trunk.zig");
const arch_state = @import("../arch/arch_state.zig");
const step5_model = @import("step5_model.zig");
const step5_mtp = @import("step5_mtp.zig");

pub var joined_ticks_for_test: u64 = 0;

/// An open speculative verify round's rollback mark and verified token block (`[t1, drafts...]`).
pub const Verify = struct {
    mark: ?step5_model.Model.Mark = null,
    ids: [16]u32 = @splat(0),
    n: usize = 0,
};

pub const Ctx = struct {
    request: ?*step5_model.Request = null,
    mtp: ?*step5_mtp.MtpRequestState = null,
};

pub fn requestOf(ctx: *const trunk.ForwardCtx) ?*step5_model.Request {
    return if (comptime @hasField(arch_state.Ctx, "step5")) ctx.arch_ctx.step5.request else null;
}

pub fn mtpOf(ctx: *const trunk.ForwardCtx) ?*step5_mtp.MtpRequestState {
    return if (comptime @hasField(arch_state.Ctx, "step5")) ctx.arch_ctx.step5.mtp else null;
}

pub fn mtpStateOf(st: *State, ctx: *const trunk.ForwardCtx) ?*step5_mtp.MtpRequestState {
    if (mtpOf(ctx)) |ms| return ms;
    return if (st.mtp_own) |*own| own else null;
}

pub const State = struct {
    model: ?*step5_model.Model = null,
    weights: ?*model_mod.Weights = null,
    /// The loader's map, keeping the vision tower and projector tensors (`takeWeights`) for as long as the model.
    loader_weights: ?*const model_mod.Weights = null,
    /// MTP-3 drafter, when the checkpoint ships MTP weights and MTP is enabled.
    drafter: ?step5_mtp.Drafter = null,
    /// Open speculative verify state (`step5_drafter`).
    verify: ?Verify = null,
    /// Single-stream / fallback MTP request state when `ForwardCtx` carries no per-slot MTP state.
    mtp_own: ?step5_mtp.MtpRequestState = null,
    /// Fallback un-normed FP32 target hidden handover (`[1, H]` F32) until per-request handover lands.
    last_hidden: ?mlx.mlx_array = null,
    /// Prefill meter mark (`SUSHI_PREFILL_UBENCH_KV`).
    ubench_mark: ?step5_model.Model.Mark = null,
    own_run: ?step5_model.Model.Lent = null,
    /// Per-model grouped speculative scheduler state (`group_sched.Runtime`).
    group_sched: @import("../group_spec_policy.zig").GroupSchedState = .{},

    /// True when the loaded Step-5 model carries an MTP-3 drafter and can roll back speculative verifies.
    pub fn specRollsBack(self: *const State) bool {
        return self.model != null and self.drafter != null;
    }

    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        self.group_sched = .{};
        dropVerify(self, false);
        if (self.ubench_mark) |*mk| {
            if (self.model) |m| m.dropMark(mk);
            self.ubench_mark = null;
        }
        if (self.last_hidden) |h| {
            _ = mlx.mlx_array_free(h);
            self.last_hidden = null;
        }
        if (self.mtp_own) |*ms| {
            ms.deinit();
            self.mtp_own = null;
        }
        if (self.drafter) |*d| {
            d.deinit();
            self.drafter = null;
        }
        if (self.model) |m| {
            m.deinit();
            self.model = null;
        }
        if (self.weights) |w| {
            w.deinit();
            allocator.destroy(w);
            self.weights = null;
        }
    }

    /// The composed model, not the trunk's layers, runs every forward.
    pub fn runsOwnModel(self: *const State) bool {
        return self.model != null;
    }

    pub fn servedWarmBegin(self: *State) void {
        const m = self.model orelse return;
        if (m.serves_requests and m.bound == null) self.own_run = m.lendOwn();
    }

    pub fn servedWarmEnd(self: *State) void {
        if (self.own_run) |l| l.end();
        self.own_run = null;
        if (self.model) |m| if (m.serves_requests) {
            const own = m.lendOwn();
            defer own.end();
            m.reset();
        };
    }
};

/// Moves every entry of `from` except vision tower (`vision_model.*`) and projector (`vit_large_projector.*`) tensors
/// into a new map owned by the caller. Vision/projector tensors stay in `from` for the shared `VisionEncoder`.
pub fn takeWeights(allocator: std.mem.Allocator, from: *model_mod.Weights, c: *const @import("step5_config.zig").Config) !*model_mod.Weights {
    const own = try allocator.create(model_mod.Weights);
    own.* = model_mod.Weights.init(allocator);
    errdefer {
        own.deinit();
        allocator.destroy(own);
    }
    try own.map.ensureTotalCapacity(from.map.count());
    var it = from.map.iterator();
    while (it.next()) |e| {
        if (@import("step5_census.zig").roleOf(c, e.key_ptr.*)) |r| {
            if (r.role == .vision or r.role == .projector) continue;
        } else |_| {}
        own.map.putAssumeCapacity(e.key_ptr.*, e.value_ptr.*);
    }
    var moved = own.map.iterator();
    while (moved.next()) |e| _ = from.map.remove(e.key_ptr.*);
    return own;
}

/// Drops an open verify's mark, if any; with `reset`, resets model state too (round failed mid-way).
pub fn dropVerify(st: *State, reset: bool) void {
    const m = st.model orelse {
        st.verify = null;
        return;
    };
    const own: ?step5_model.Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
    defer if (own) |l| l.end();
    if (st.verify) |*v| {
        st.verify = null;
        if (v.mark) |*mk| m.dropMark(mk);
        if (reset) m.reset();
    }
    dropVerifyReq(m, st, m.req(), reset);
}

pub fn dropVerifyReq(m: *step5_model.Model, st: *State, r: *step5_model.Request, reset: bool) void {
    if (comptime @hasField(step5_model.Request, "verify")) {
        var v = r.verify orelse return;
        r.verify = null;
        if (v.mark) |*mk| m.dropMark(mk);
        if (reset) m.reset();
        return;
    }
    var v = st.verify orelse return;
    st.verify = null;
    if (v.mark) |*mk| m.dropMark(mk);
    if (reset) m.reset();
}

test "step5 state: takeWeights moves text tensors and leaves vision tower and projector in loader map" {
    const testing = std.testing;
    const a = testing.allocator;
    const cfg = try @import("step5_config.zig").parseText(@import("step5_fixtures.zig").config);
    var from = model_mod.Weights.init(a);
    defer from.deinit();
    for ([_][]const u8{
        "vision_model.conv1.weight",
        "vit_large_projector.weight",
        "model.embed_tokens.weight",
    }) |k| {
        try from.map.put(try a.dupe(u8, k), try mlx.newData(&[_]f32{1}, &.{1}, .float32));
    }
    const own = try takeWeights(a, &from, &cfg);
    defer {
        own.deinit();
        a.destroy(own);
    }
    try testing.expect(own.get("model.embed_tokens.weight") != null);
    try testing.expect(own.get("vision_model.conv1.weight") == null);
    try testing.expect(own.get("vit_large_projector.weight") == null);
    try testing.expect(from.get("vision_model.conv1.weight") != null);
    try testing.expect(from.get("vit_large_projector.weight") != null);
}

test "step5 request: requestOf reads the bound step5_model.Request from ForwardCtx" {
    const testing = std.testing;
    var req = try step5_model.Request.init(testing.allocator, 0);
    defer req.deinit();
    var ctx: trunk.ForwardCtx = undefined;
    ctx.arch_ctx = .{};
    try testing.expectEqual(@as(?*step5_model.Request, null), requestOf(&ctx));
    ctx.arch_ctx.step5.request = &req;
    try testing.expectEqual(@as(?*step5_model.Request, &req), requestOf(&ctx));
    try testing.expectEqual(@as(usize, 0), req.position());
    try testing.expectEqual(@as(u64, 0), req.residentBytes());
}

test "step5 mtp: PyTorch CPU oracle parity (solo, full prefill, chunked sync, round 2)" {
    try @import("step5_mtp_test.zig").testOracleParity();
}

test "step5 mtp: multi-round partial accept, ring wrap, rollback, and re-draft zero drift (BF16 and kv8)" {
    try @import("step5_mtp_test.zig").testMultiRoundRollbackZeroDrift();
}

test "step5 mtp: draftBatch matches solo draftBlock across heterogeneous requests" {
    try @import("step5_mtp_test.zig").testDraftBatchParity();
}

test "step5 mtp: missing MTP weights returns null cleanly and billing helpers match geometry" {
    try @import("step5_mtp_test.zig").testMissingMtpWeightsAndBilling();
}

test "step5 mtp: step5_drafter slot contract, Rounds instantiation, and rollback abort semantics" {
    try @import("step5_mtp_test.zig").testDrafterContractAndAbort();
}
