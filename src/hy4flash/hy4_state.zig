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
    const PositionContext = @import("../mrope.zig").PositionContext;

    request: ?*hy4_model.Request = null,
    unbound_mrope: ?PositionContext = null,

    pub fn mrope(self: *const Ctx) ?PositionContext {
        return if (self.request) |r| r.mrope_ctx else self.unbound_mrope;
    }

    pub fn setMrope(self: *Ctx, pos: ?[]const i32, total: usize, delta: i32) void {
        const next: ?PositionContext = if (pos) |p| .{ .pos = p, .total = total, .delta = delta } else null;
        if (self.request) |r| {
            // A slot rebinds the same immutable table on each ForwardCtx refresh.
            if (r.mrope_ctx) |prev| {
                if (pos == null or prev.pos.ptr != pos.?.ptr or prev.pos.len != pos.?.len or prev.total != total or prev.delta != delta) r.clearMrope();
            }
            r.mrope_ctx = next;
        } else self.unbound_mrope = next;
    }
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
    /// Per-request TP follower state keyed by leader `rid` (`arch.hy4FollowerOps`).
    follower_reqs: std.AutoHashMapUnmanaged(u64, FollowerReq) = .empty,

    pub const Verify = hy4_model.Verify;

    pub const FollowerReq = struct {
        req: *hy4_model.Request,
        mark: ?hy4_kv.Mark = null,
        verify_ids: std.ArrayList(u32) = .empty,

        pub fn deinit(self: *FollowerReq, m: ?*hy4_model.Model, allocator: std.mem.Allocator) void {
            if (self.mark) |*mk| {
                if (m) |model| {
                    const lent = model.lend(self.req);
                    defer lent.end();
                    model.dropMark(mk);
                }
                self.mark = null;
            }
            self.verify_ids.deinit(allocator);
            self.req.deinit();
            allocator.destroy(self.req);
        }
    };

    /// A null id ends the whole session. A duplicate drop must not drain an idle pool again.
    pub fn removeFollowers(self: *State, allocator: std.mem.Allocator, rid: ?u64, comptime drain: fn (?*hy4_model.Model) void) void {
        if (rid) |id| {
            var removed = self.follower_reqs.fetchRemove(id) orelse return;
            removed.value.deinit(self.model, allocator);
            if (self.follower_reqs.count() != 0) return;
        } else {
            if (self.follower_reqs.count() == 0) return;
            self.clearFollowerReqs(allocator);
        }
        drain(self.model);
    }

    pub fn clearFollowerReqs(self: *State, allocator: std.mem.Allocator) void {
        var it = self.follower_reqs.valueIterator();
        while (it.next()) |fr| fr.deinit(self.model, allocator);
        self.follower_reqs.clearRetainingCapacity();
    }

    /// Whether a served request may draft: DFly2.1 rolls the model back to the verify's mark itself.
    pub fn specRollsBack(self: *const State) bool {
        return self.model != null and self.drafter != null;
    }

    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        dropVerify(self, false);
        self.clearFollowerReqs(allocator);
        self.follower_reqs.deinit(allocator);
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
        self.group_sched.deinit();
        self.group_sched = .{};
    }

    pub fn runsOwnModel(self: *const State) bool {
        return self.model != null;
    }

    /// Admission leaves grouped state after binding positions and before prefix lookup. A full hit can skip prefill.
    pub fn releaseGroup(_: *Trunk, ctx: *trunk.ForwardCtx) anyerror!void {
        if (requestOf(ctx)) |r| try r.ensureMropeTable();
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

test "hy4 M-RoPE follows the slot across a restored seat and cold reset, never the parked conversation" {
    const api = @import("../tensor/api.zig");
    const scope = api.enter(api.stream());
    defer scope.end();
    const a = std.testing.allocator;
    const m = try a.create(hy4_model.Model);
    defer a.destroy(m);
    const null_arr: api.Arr = .{ .ctx = null };
    m.* = .{
        .gpa = a,
        .config = .{ .indexer = .{ .group = 1 } },
        .s = api.stream(),
        .embed = null_arr,
        .lm_head = null_arr,
        .final_norm = null_arr,
        .head_mix = .{ .fn_ = null_arr, .base = null_arr, .scale = null_arr },
    };
    m.seats = try a.alloc(hy4_model.Model.Seat, 1);
    defer a.free(m.seats);
    const seat = &m.seats[0];
    seat.* = .{ .req = .{ .pos = 2 } };
    const r = try a.create(hy4_model.Request);
    defer a.destroy(r);
    r.* = try hy4_model.Request.init(a, 0);
    defer r.deinit();
    var ctx: trunk.ForwardCtx = undefined;
    ctx.arch_ctx = .{};
    const c = ctxOf(&ctx);
    c.request = r;
    const pos = [_]i32{ 0, 0, 0, 1, 0, 1 };
    const t = try a.create(Trunk);
    defer a.destroy(t);
    c.setMrope(pos[0..5], 2, -1);
    try @import("../test_expect.zig").expectError(error.InvalidHy4Input, State.releaseGroup(t, &ctx));
    c.setMrope(&pos, 2, -1);
    try State.releaseGroup(t, &ctx);
    const table = r.mrope_table.?;
    try std.testing.expectEqualSlices(c_int, &.{ 3, 2 }, api.getShape(table));
    try std.testing.expectEqualSlices(i32, &pos, try api.data(i32, table));
    m.takeSeat(r, 0);
    try std.testing.expect(seat.req.mrope_ctx == null and seat.req.mrope_table == null);
    try std.testing.expectEqual(@as(c_int, 1), r.ropePosition(r.pos));
    m.parkSeat(r);
    try std.testing.expect(seat.req.mrope_ctx == null and seat.req.mrope_table == null);
    r.reset();
    c.setMrope(&pos, 2, -1);
    try r.ensureMropeTable();
    try std.testing.expectEqual(table.ctx, r.mrope_table.?.ctx);
    try std.testing.expectEqual(@as(c_int, 0), r.ropePosition(1));
    c.setMrope(null, 0, 0);
    m.takeSeat(r, 0);
    try std.testing.expect(c.mrope() == null and r.mrope_table == null);
    try std.testing.expectEqual(@as(c_int, 2), r.ropePosition(r.pos));
}
