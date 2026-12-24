//! What a Hy4.1-Flash model owns beyond the trunk shell (`Trunk.arch_state.hy4flash`): its
//! composed model and the pack's tensors the model reads, moved out of the loader's map so they live as long as it.
const std = @import("std");
const model_weights = @import("../model_weights.zig");
const trunk = @import("../trunk.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_kv = @import("hy4_kv.zig");
const hy4_dfly = @import("hy4_dfly.zig");
const group_spec_policy = @import("../group_spec_policy.zig");
const Trunk = trunk.Trunk;

pub var joined_ticks_for_test: u64 = 0;

pub const Ctx = struct {
    request: ?*hy4_model.Request = null,
};

const empty_state: State = .{};
const empty_ctx: Ctx = .{};

pub fn of(t: *Trunk) *State {
    return t.arch_state.ensure(.hy4flash, State);
}

pub fn ofConst(t: *const Trunk) *const State {
    return t.arch_state.get(State) orelse &empty_state;
}

pub fn ctxOf(c: *trunk.ForwardCtx) *Ctx {
    return c.arch_ctx.ensure(.hy4flash, Ctx);
}

pub fn ctxOfConst(c: *const trunk.ForwardCtx) *const Ctx {
    return c.arch_ctx.get(Ctx) orelse &empty_ctx;
}

pub fn requestOf(ctx: *const trunk.ForwardCtx) ?*hy4_model.Request {
    return if (ctx.arch_ctx.get(Ctx)) |c| c.request else null;
}

pub const State = struct {
    model: ?*hy4_model.Model = null,
    weights: ?*model_weights.Weights = null,
    /// The loader's map, which keeps the vision tower's tensors (`takeWeights`) for as long as the model.
    loader_weights: ?*const model_weights.Weights = null,
    /// DFly2.1, when the load keeps it (`drafterOn`).
    drafter: ?hy4_dfly.Drafter = null,
    /// A DFly2.1 round's open verify: the state before the block and the block's ids (`hy4_drafter`).
    verify: ?Verify = null,
    /// The prefill meter's mark (`SUSHI_PREFILL_UBENCH_KV`), each timed chunk rolled back to it.
    ubench_mark: ?hy4_kv.Mark = null,
    own_run: ?hy4_model.Model.Lent = null,
    /// Per-model grouped decode cost/gate/calibration state (`group_spec_policy`).
    group_sched: group_spec_policy.GroupSchedState = .{},

    pub const Verify = hy4_model.Verify;

    /// Whether a served request may draft: DFly2.1 rolls the model back to the verify's mark itself.
    pub fn specRollsBack(self: *const State) bool {
        return self.model != null and self.drafter != null;
    }

    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        dropVerify(self, false);
        if (self.ubench_mark) |*mk| {
            if (self.model) |m| m.dropMark(mk);
            self.ubench_mark = null;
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
        self.group_sched = .{};
    }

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

/// Moves every entry of `from` but the vision tower's into a new map the caller owns.
pub fn takeWeights(allocator: std.mem.Allocator, from: *model_weights.Weights, c: *const @import("hy4_config.zig").Config) !*model_weights.Weights {
    const Config = @import("hy4_config.zig").Config;
    const keep = struct {
        fn f(ctx: *const anyopaque, key: []const u8) bool {
            const cfg: *const Config = @ptrCast(@alignCast(ctx));
            if (@import("hy4_census.zig").roleOf(cfg, key)) |r| return r.role != .vision else |_| return true;
        }
    }.f;
    return from.takeFiltered(allocator, c, keep);
}

/// Drops an open verify's mark, if any; with `reset` the model's state too.
pub fn dropVerify(st: *State, reset: bool) void {
    const m = st.model orelse {
        st.verify = null;
        return;
    };
    const own: ?hy4_model.Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
    defer if (own) |l| l.end();
    if (st.verify) |*v| {
        st.verify = null;
        if (v.mark) |*mk| m.dropMark(mk);
        if (reset) m.reset();
    }
    dropVerifyReq(m, m.req(), reset);
}

pub fn dropVerifyReq(m: *hy4_model.Model, r: *hy4_model.Request, reset: bool) void {
    var v = r.verify orelse return;
    r.verify = null;
    if (v.mark) |*mk| m.dropMark(mk);
    if (reset) m.reset();
}
