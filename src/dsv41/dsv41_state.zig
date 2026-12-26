//! What a DeepSeek-V4.1 model owns beyond the trunk shell: its native model, which parks the decode state between
//! requests, and the streams its routed experts come through. They live in `Trunk.arch_state.dsv41` (`arch/arch_state.zig`).
const std = @import("std");
const trunk = @import("../trunk.zig");
const dsv41_model = @import("dsv41_forward_call.zig");
const dsv41_stream = @import("dsv41_forward_call.zig");
const dsv41_borrow = @import("dsv41_borrow.zig");
const group_spec_policy = @import("../group_spec_policy.zig");
const mlx = @import("../tensor.zig");
const Trunk = trunk.Trunk;

/// The model-lifetime state.
pub const State = struct {
    model: ?*dsv41_model.Model = null,
    experts: ?*dsv41_stream.StreamOpaque = null,
    stq_experts: ?*dsv41_stream.StqStreamOpaque = null,
    /// What `lendOwn` replaced, for `endOwn`.
    own_run: ?dsv41_model.Lent = null,
    loader_weights: ?*trunk.Weights = null,
    /// Per-model grouped decode cost/gate/calibration state (`group_spec_policy`).
    group_sched: group_spec_policy.GroupSchedState = .{},

    /// `Model.deinit` frees the model itself, and a `Stream` holds no resource of its own (the engine it reads is the
    /// trunk's `expert_stream`): neither takes more than the destroy below.
    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        self.loader_weights = null;
        if (self.model) |m| {
            m.deinit();
            self.model = null;
        }
        if (self.experts) |st| {
            dsv41_stream.streamDestroy(allocator, st);
            self.experts = null;
        }
        if (self.stq_experts) |st| {
            dsv41_stream.stqStreamDestroy(allocator, st);
            self.stq_experts = null;
        }
        self.group_sched.deinit();
        self.group_sched = .{};
    }

    /// DeepSeek cuts its own rows back to the accepted prefix (`dsv41_model.finishVerify`) when its state carries
    /// verify rollback slack (`Model.hasVerifySlack`): with DSpark stages, or on a head-less lookup load.
    pub fn specRollsBack(self: *const State) bool {
        return if (self.model) |m| m.hasVerifySlack() else false;
    }

    /// The stream the sampler and the token arrays run on after a forward: the engine's.
    pub fn outStream(self: *const State, s: mlx.mlx_stream) mlx.mlx_stream {
        _ = self.model orelse return s;
        return mlx.engine.stream();
    }

    /// The served warm's forwards run under the caps a request of their rows has (`dsv41_borrow.enterWarm`), and its
    /// requests, which no slot carries, read the model's own state: with joined rows it is lent for the warm.
    pub fn servedWarmBegin(self: *State) void {
        if (self.model == null or self.model.?.plans == null) dsv41_borrow.warm_budget = true;
        if (self.model) |m| {
            if (m.serves_rows and m.bound == null) self.own_run = dsv41_model.lendOwn(m);
        }
    }

    pub fn servedWarmEnd(self: *State) void {
        if (self.model == null or self.model.?.plans == null) dsv41_borrow.endWarm();
        if (self.own_run) |l| l.end();
        self.own_run = null;
    }

    /// The state a forward with no slot request runs is reset: the model's own, with joined rows lent for the reset.
    pub fn reset(self: *State) void {
        const m = self.model orelse return;
        const own: ?dsv41_model.Lent = if (m.serves_rows and m.bound == null) dsv41_model.lendOwn(m) else null;
        defer if (own) |l| l.end();
        dsv41_model.resetState(m);
    }

    pub fn stqHasBorrow(self: *const State) bool {
        return if (self.stq_experts) |x| dsv41_model.stqStreamHasBorrow(x) else false;
    }
};

/// A forward's DeepSeek part: the slot request whose decode state it runs (`dsv41_model.bind`).
pub const Ctx = struct {
    request: ?*dsv41_model.Request = null,
};

const empty_state: State = .{};
const empty_ctx: Ctx = .{};

pub fn of(t: *Trunk) *State {
    return t.arch_state.ensure(.dsv41, State);
}

pub fn ofConst(t: *const Trunk) *const State {
    return t.arch_state.get(State) orelse &empty_state;
}

pub fn ctxOf(c: *trunk.ForwardCtx) *Ctx {
    return c.arch_ctx.ensure(.dsv41, Ctx);
}

pub fn ctxOfConst(c: *const trunk.ForwardCtx) *const Ctx {
    return c.arch_ctx.get(Ctx) orelse &empty_ctx;
}

/// The slot request a forward context carries; null when it carries none.
pub fn requestOf(ctx: *const trunk.ForwardCtx) ?*dsv41_model.Request {
    return if (ctx.arch_ctx.get(Ctx)) |c| c.request else null;
}

/// DeepSeek's state on `t`.
pub fn stateOf(t: *Trunk) ?*State {
    return of(t);
}

/// DeepSeek's native model on `t`: null when the model is not DeepSeek.
pub fn modelOf(t: *const Trunk) ?*dsv41_model.Model {
    return if (t.arch_state.get(State)) |s| s.model else null;
}

/// The mxfp4 expert stream on `t`; null on an STQ pack or a non-DeepSeek model.
pub fn expertsOf(t: *const Trunk) ?*dsv41_stream.StreamOpaque {
    return if (t.arch_state.get(State)) |s| s.experts else null;
}

/// The STQ expert stream on `t`; null on an mxfp4 pack or a non-DeepSeek model.
pub fn stqExpertsOf(t: *const Trunk) ?*dsv41_stream.StqStreamOpaque {
    return if (t.arch_state.get(State)) |s| s.stq_experts else null;
}

test "DeepSeek state: an empty state releases and resets as a no-op, twice" {
    var state: State = .{};
    state.reset();
    state.deinit(std.testing.allocator);
    state.deinit(std.testing.allocator);
    try std.testing.expect(state.model == null and state.experts == null and state.stq_experts == null);
}

test "dsv41 borrow: a load's served warm runs its forwards under the warm budget, which its end lifts" {
    const arch_state = @import("../arch/handle.zig");
    defer {
        dsv41_borrow.warm_budget = false;
        dsv41_borrow.warm_budget_set = false;
    }
    var s: arch_state.State = .{};
    _ = s.ensure(.dsv41, State);
    arch_state.servedWarmBegin(&s);
    try std.testing.expect(dsv41_borrow.warm_budget);
    arch_state.servedWarmEnd(&s);
    try std.testing.expect(!dsv41_borrow.warm_budget);
}
