//! What a Hy4-Flash model owns beyond the trunk shell (`Trunk.arch_state.hy4flash`, `arch/arch_state.zig`): its
//! composed model and the pack's tensors the model reads, moved out of the loader's map so they live as long as it.
const std = @import("std");
const model_weights = @import("../model_weights.zig");
const trunk = @import("../trunk.zig");
const arch_state = @import("../arch/handle.zig");
const hy4_model = @import("hy4_model.zig");
const hy4_kv = @import("hy4_kv.zig");
const hy4_dfly = @import("hy4_dfly.zig");
const group_spec_policy = @import("../group_spec_policy.zig");

pub var joined_ticks_for_test: u64 = 0;

pub const Ctx = struct {
    request: ?*hy4_model.Request = null,
};

pub fn requestOf(ctx: *const trunk.ForwardCtx) ?*hy4_model.Request {
    return if (comptime @hasField(arch_state.Ctx, "hy4flash")) ctx.arch_ctx.hy4flash.request else null;
}

pub const State = struct {
    model: ?*hy4_model.Model = null,
    weights: ?*model_weights.Weights = null,
    /// The loader's map, which keeps the vision tower's tensors (`takeWeights`) for as long as the model: the plans
    /// record the encode over them (`hy4_encode_plan`).
    loader_weights: ?*const model_weights.Weights = null,
    /// DFly2, when the load keeps it (`drafterOn`).
    drafter: ?hy4_dfly.Drafter = null,
    /// A DFly2 round's open verify: the state before the block and the block's ids (`hy4_drafter`).
    verify: ?Verify = null,
    /// The prefill meter's mark (`SUSHI_PREFILL_UBENCH_KV`), each timed chunk rolled back to it.
    ubench_mark: ?hy4_kv.Mark = null,
    own_run: ?hy4_model.Model.Lent = null,
    /// Per-model grouped decode cost/gate/calibration state (`group_spec_policy`).
    group_sched: group_spec_policy.GroupSchedState = .{},

    pub const Verify = hy4_model.Verify;

    /// Whether a served request may draft: DFly2 rolls the model back to the verify's mark itself.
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

/// Moves every entry of `from` but the vision tower's into a new map the caller owns. The tower stays in `from`, the
/// map the shared loader builds its vision encoder from; `deinit` of `from` frees nothing the model reads.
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

/// Drops an open verify's mark, if any; with `reset` the model's state too (a round that failed mid-way).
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

test "hy4 state: the model takes the load's tensors but the vision tower's, which the shared loader's encoder reads" {
    const testing = std.testing;
    const api = @import("../tensor/api.zig");
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const a = testing.allocator;
    const cfg = try @import("hy4_config.zig").parseText(@import("hy4_config.zig").release_config);
    var from = model_weights.Weights.init(a);
    defer from.deinit();
    for ([_][]const u8{ "vit.embeddings.patch_embedding.weight", "model.embed_tokens.weight" }) |k| {
        try from.map.put(try a.dupe(u8, k), try api.newData(&[_]f32{1}, &.{1}, .float32));
    }
    const own = try takeWeights(a, &from, &cfg);
    defer {
        own.deinit();
        a.destroy(own);
    }
    try testing.expect(own.get("model.embed_tokens.weight") != null);
    try testing.expect(own.get("vit.embeddings.patch_embedding.weight") == null);
    try testing.expect(from.get("vit.embeddings.patch_embedding.weight") != null);
}

test "hy4 request: requestOf reads the bound hy4_model.Request from ForwardCtx" {
    const testing = std.testing;
    var req = try hy4_model.Request.init(testing.allocator, 0);
    defer req.deinit();
    var ctx: trunk.ForwardCtx = undefined;
    ctx.arch_ctx = .{};
    try testing.expectEqual(@as(?*hy4_model.Request, null), requestOf(&ctx));
    ctx.arch_ctx.hy4flash.request = &req;
    try testing.expectEqual(@as(?*hy4_model.Request, &req), requestOf(&ctx));
    try testing.expectEqual(@as(usize, 0), req.position());
    try testing.expectEqual(@as(u64, 0), req.residentBytes());
}
