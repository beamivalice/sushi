//! What a Step-5 model owns beyond the trunk shell (`Trunk.arch_state` via `step5_state.of` / `ofConst`):
//! its composed Cooler model, optional MTP-3 drafter, grouped speculative scheduler state, and the
//! pack's text tensors moved out of the loader's map so `vision_model.*` and `vit_large_projector.*`
//! remain in the loader's map for `VisionEncoder`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const model_weights = @import("../model_weights.zig");
const trunk = @import("../trunk.zig");
const step5_config = @import("step5_config.zig");
const step5_model = @import("step5_model.zig");
const step5_mtp = @import("step5_mtp.zig");
const expectError = @import("../test_expect.zig").expectError;

pub var joined_ticks_for_test: u64 = 0;
pub var group_ticks_for_test: u64 = 0;

/// An open speculative verify round's rollback mark and verified token block (`[t1, drafts...]`).
pub const Verify = struct {
    mark: ?step5_model.Model.Mark = null,
    ids: [16]u32 = @splat(0),
    n: usize = 0,
};

pub const Ctx = struct {
    request: ?*step5_model.Request = null,

    pub fn verifyRowsMax(config: *const @import("../model.zig").ModelConfig) usize {
        const max_d: usize = if (step5_config.ofPtr(config)) |c|
            (if (c.num_nextn_predict_layers > 0) @min(@as(usize, c.num_nextn_predict_layers), step5_config.max_mtp_layers) else step5_config.max_mtp_layers)
        else
            step5_config.max_mtp_layers;
        return 1 + max_d;
    }
};

const empty_state: State = .{};
const empty_ctx: Ctx = .{};

pub fn of(t: *trunk.Trunk) *State {
    return t.arch_state.ensure(.step5, State);
}

pub fn ofConst(t: *const trunk.Trunk) *const State {
    return t.arch_state.get(State) orelse &empty_state;
}

pub fn ctxOf(c: *trunk.ForwardCtx) *Ctx {
    return c.arch_ctx.ensure(.step5, Ctx);
}

pub fn ctxOfConst(c: *const trunk.ForwardCtx) *const Ctx {
    return c.arch_ctx.get(Ctx) orelse &empty_ctx;
}

pub fn requestOf(ctx: *const trunk.ForwardCtx) ?*step5_model.Request {
    return if (ctx.arch_ctx.get(Ctx)) |c| c.request else null;
}

pub const State = struct {
    model: ?*step5_model.Model = null,
    weights: ?*model_weights.Weights = null,
    /// The loader's map, keeping the vision tower and projector tensors (`takeWeights`) for as long as the model.
    loader_weights: ?*const model_weights.Weights = null,
    /// MTP-3 drafter, when the checkpoint ships MTP weights and MTP is enabled.
    drafter: ?step5_mtp.Drafter = null,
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
        if (self.drafter) |*d| {
            d.deinit();
            self.drafter = null;
        }
        if (self.model) |m| {
            // Both failed loads and normal unloads detach every DSA layer before freeing its runtime.
            const rt = @import("step5_offload.zig").unregisterForModel(m);
            m.deinit();
            if (rt) |r| r.destroy();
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
pub fn takeWeights(allocator: std.mem.Allocator, from: *model_weights.Weights, c: *const @import("step5_config.zig").Config) !*model_weights.Weights {
    const Config = @import("step5_config.zig").Config;
    const keep = struct {
        fn f(ctx: *const anyopaque, key: []const u8) bool {
            const cfg: *const Config = @ptrCast(@alignCast(ctx));
            if (@import("step5_census.zig").roleOf(cfg, key)) |r| return r.role != .vision and r.role != .projector else |_| return true;
        }
    }.f;
    return from.takeFiltered(allocator, c, keep);
}

/// Drops an open verify's mark, if any; with `reset`, resets model state too (round failed mid-way).
pub fn dropVerify(st: *State, reset: bool) void {
    const m = st.model orelse return;
    const own: ?step5_model.Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
    defer if (own) |l| l.end();
    dropVerifyReq(m, m.req(), reset);
}

pub fn dropVerifyReq(m: *step5_model.Model, r: *step5_model.Request, reset: bool) void {
    var v = r.verify orelse return;
    r.verify = null;
    if (v.mark) |*mk| m.dropMark(mk);
    if (reset) m.reset();
}

test "step5 state: takeWeights moves text tensors and leaves vision tower and projector in loader map" {
    try api.requireGpu();
    const testing = std.testing;
    const a = testing.allocator;
    const cfg = try @import("step5_config.zig").parseText(@import("step5_fixtures.zig").config);
    var from = model_weights.Weights.init(a);
    defer from.deinit();
    for ([_][]const u8{
        "vision_model.conv1.weight",
        "vit_large_projector.weight",
        "model.embed_tokens.weight",
    }) |k| {
        try from.map.put(try a.dupe(u8, k), try api.newData(&[_]f32{1}, &.{1}, .float32));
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
    ctxOf(&ctx).request = &req;
    try testing.expectEqual(@as(?*step5_model.Request, &req), requestOf(&ctx));
    try testing.expectEqual(@as(usize, 0), req.position());
    try testing.expectEqual(@as(u64, 0), req.residentBytes());
}

test "step5 state: Ctx.verifyRowsMax reflects num_nextn_predict_layers capped at max_mtp_layers" {
    const testing = std.testing;
    comptime std.debug.assert(step5_config.max_mtp_layers == step5_mtp.max_layers);
    const model_mod = @import("../model.zig");
    var cfg: model_mod.ModelConfig = .{ .model_type = "step5_vl" };
    try testing.expectEqual(@as(usize, 4), Ctx.verifyRowsMax(&cfg));
    step5_config.set(&cfg, .{ .num_nextn_predict_layers = 2 });
    try testing.expectEqual(@as(usize, 3), Ctx.verifyRowsMax(&cfg));
    step5_config.set(&cfg, .{ .num_nextn_predict_layers = 0 });
    try testing.expectEqual(@as(usize, 4), Ctx.verifyRowsMax(&cfg));
}

test "step5 state: seat-holder Request.deinit parks conversation and Model.deinit detaches surviving holders" {
    const testing = std.testing;
    const a = testing.allocator;
    const cfg = try step5_config.parseText(step5_config.tiny_oracle_config);

    // Build a lightweight Model shell with 2 seats (no weights needed to exercise seat lifecycle).
    const makeShell = struct {
        fn build(alloc: std.mem.Allocator, c: step5_config.Config) !*step5_model.Model {
            const m = try alloc.create(step5_model.Model);
            m.* = .{
                .gpa = alloc,
                .config = c,
                .s = api.nonGpuStream(),
                .serves_requests = true,
            };
            m.own.initServedInPlace(alloc, c, .dense);
            try m.setSeats(2);
            return m;
        }
    }.build;

    // 1. Holder deinit without parkSeat parks the conversation onto the seat and clears seat.holder / m.bound.
    {
        const m = try makeShell(a, cfg);
        defer m.deinit();

        var r1 = try step5_model.Request.init(a, 0);
        m.takeSeat(&r1, 0);
        m.bind(&r1);
        r1.pos = 5;
        try testing.expectEqual(@as(?u8, 0), r1.seat);
        try testing.expectEqual(@as(?*step5_model.Request, &r1), m.seats[0].holder);
        r1.deinit();

        try testing.expectEqual(@as(?*step5_model.Request, null), m.seats[0].holder);
        try testing.expectEqual(@as(?*step5_model.Request, null), m.bound);
        try testing.expectEqual(@as(usize, 5), m.seats[0].req.pos);

        // Seat 0 is clean and can be taken by a new request.
        var r2 = try step5_model.Request.init(a, 0);
        defer r2.deinit();
        m.takeSeat(&r2, 0);
        try testing.expectEqual(@as(usize, 5), r2.pos);
    }

    // 2. Model.deinit while a request still holds a seat detaches the surviving holder cleanly (no UAF on later r.deinit).
    {
        const m = try makeShell(a, cfg);

        var holder = try step5_model.Request.init(a, 0);
        defer holder.deinit();
        m.takeSeat(&holder, 1);
        m.bind(&holder);
        holder.pos = 3;

        m.deinit();
        try testing.expectEqual(@as(?u8, null), holder.seat);
        try testing.expectEqual(@as(?*step5_model.Model, null), holder.model);
    }
}

test "step5 model: initWith refuses non-whole STQ swiglu_limits and missing tensors with Step-5 named errors" {
    const testing = std.testing;
    const a = testing.allocator;
    const s = api.nonGpuStream();

    var w = model_weights.Weights.init(a);
    defer w.deinit();

    var cfg = try step5_config.parseText(step5_config.tiny_oracle_config);
    // Missing weight surfaces Step5TensorMissing (not bare MissingWeight).
    try expectError(error.Step5TensorMissing, step5_model.Model.initWith(a, cfg, &w, s, .{}));

    // Non-whole swiglu_limits on an STQ expert pack fails at load time with SwigluLimitNotWhole.
    cfg.swiglu_limits[3] = 7.5;
    const q = try @import("step5_stq.zig").parseQuantText(a,
        \\{"expert_quant":{"format":"stq","k":2,"codebook":"pair1","window":16,"codebook_table":"pair1-w16-v1","codebook_digest":"c089b4eb","tile_order":"pair_major"}}
    );
    try expectError(error.SwigluLimitNotWhole, step5_model.Model.initWith(a, cfg, &w, s, .{ .quant = q }));
}
