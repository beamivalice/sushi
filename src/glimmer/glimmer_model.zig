//! Muse-Glimmer-1.5 Cooler `Model` owner (weights, default request, forward entrypoints).
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const cfg = @import("glimmer_config.zig");
const types = @import("glimmer_types.zig");
const state = @import("glimmer_state.zig");
const weights_mod = @import("glimmer_weights.zig");
const fwd = @import("glimmer_forward.zig");

pub const Arr = api.Arr;
pub const Config = cfg.Config;
pub const ModelConfig = model_mod.ModelConfig;
pub const Trunk = trunk.Trunk;
pub const ForwardCtx = trunk.ForwardCtx;
pub const Request = state.Request;
pub const Group = state.Group;
pub const ForwardOpts = types.ForwardOpts;
pub const VisionInput = types.VisionInput;
pub const TapSpec = types.TapSpec;

pub const Model = struct {
    allocator: std.mem.Allocator,
    config: Config,
    kv_mode: types.GlobalKvMode,
    weights: weights_mod.GlimmerWeights,
    storage: trunk.Weights,
    own: Request,
    s: api.Stream,

    pub fn init(allocator: std.mem.Allocator, mc: *const ModelConfig, raw_weights: *trunk.Weights, s: api.Stream) !*Model {
        const c = Config.of(mc) orelse return error.GlimmerConfigMissing;
        try c.validate();
        const kv_mode = types.GlobalKvMode.ofModelConfig(mc) orelse return error.GlimmerKvWidthUnsupported;

        const scope = api.enter(s);
        defer scope.end();

        var gw = try weights_mod.GlimmerWeights.init(allocator, &c, raw_weights);
        errdefer gw.deinit();

        const self = try allocator.create(Model);
        errdefer allocator.destroy(self);

        self.* = .{
            .allocator = allocator,
            .config = c,
            .kv_mode = kv_mode,
            .weights = gw,
            .storage = raw_weights.*,
            .own = Request.initFor(&c, kv_mode),
            .s = s,
        };
        raw_weights.* = trunk.Weights.init(raw_weights.allocator);
        return self;
    }

    pub fn deinit(self: *Model) void {
        const scope = api.enter(self.s);
        defer scope.end();
        self.own.deinit();
        self.weights.deinit();
        self.storage.deinit();
        self.allocator.destroy(self);
    }

    pub fn request(self: *Model, ctx: *const ForwardCtx) *Request {
        return state.requestOf(ctx) orelse &self.own;
    }

    pub fn embedRaw(self: *Model, ids: []const u32) !Arr {
        return fwd.embedRaw(self.s, &self.weights, ids);
    }

    pub fn embedNormed(self: *Model, ids: []const u32, vision: ?VisionInput) !Arr {
        return fwd.embedNormed(self.s, &self.config, &self.weights, ids, vision);
    }

    pub fn lmHead(self: *Model, hidden: Arr, skip_softcap: bool) !Arr {
        return fwd.lmHead(self.s, &self.config, &self.weights, hidden, skip_softcap);
    }

    pub fn forward(self: *Model, req: *Request, ids: []const u32, opts: ForwardOpts) !Arr {
        const scope = api.enter(self.s);
        defer scope.end();

        const t_len: usize = if (opts.vision) |vis| blk: {
            if (vis.full_embeds.ctx != null) {
                const sh = api.getShape(vis.full_embeds);
                if (sh.len == 2) break :blk @intCast(sh[0]);
                if (sh.len == 3 and sh[0] == 1) break :blk @intCast(sh[1]);
                return error.InvalidGlimmerInput;
            }
            break :blk ids.len;
        } else ids.len;

        if (t_len == 0) return error.InvalidGlimmerInput;
        try req.reserve(req.cache.pos + t_len);

        const emb = try self.embedNormed(ids, opts.vision);
        defer api.free(emb);

        const groups = [_]Group{.{ .req = req, .rows = t_len }};
        const h = try fwd.forwardGroupsRaw(self.allocator, self.s, &self.config, &self.weights, &groups, emb, opts.taps);
        defer api.free(h);

        try req.cache.advance(t_len);

        switch (opts.mode) {
            .skip_head => return api.none,
            .hidden => return api.retain(h),
            .logits, .raw_logits => {
                const skip_sc = opts.skip_softcap or opts.mode == .raw_logits;
                if (opts.all_logits) {
                    return self.lmHead(h, skip_sc);
                }
                const last = try types.rows(h, t_len - 1, t_len);
                defer api.free(last);
                return self.lmHead(last, skip_sc);
            },
        }
    }

    pub fn forwardGroupsRaw(self: *Model, groups: []const Group, emb: Arr, taps: ?TapSpec) !Arr {
        return fwd.forwardGroupsRaw(self.allocator, self.s, &self.config, &self.weights, groups, emb, taps);
    }

    pub fn joinPlain(self: *Model, reqs: []const *Request, ids: []const u32) !Arr {
        if (reqs.len == 0 or reqs.len != ids.len or reqs.len > types.max_batch) return error.InvalidGlimmerInput;
        const scope = api.enter(self.s);
        defer scope.end();

        var groups: [types.max_batch]Group = undefined;
        for (reqs, 0..) |r, i| {
            try r.reserve(r.cache.pos + 1);
            groups[i] = .{ .req = r, .rows = 1 };
        }
        const emb = try self.embedNormed(ids, null);
        defer api.free(emb);

        const h = try fwd.forwardGroupsRaw(self.allocator, self.s, &self.config, &self.weights, groups[0..reqs.len], emb, null);
        defer api.free(h);

        for (reqs) |r| try r.cache.advance(1);
        return self.lmHead(h, false);
    }
};

/// `RuntimeTraits.forward` entrypoint called by Sushi's scheduler, generator, and KLD harness.
pub fn forwardTrunk(xfm: *Trunk, ctx: *ForwardCtx, ids_arr: Arr) !Arr {
    const op = state.ofConst(xfm).model orelse return error.GlimmerModelMissing;
    const m: *Model = @ptrCast(@alignCast(op));
    const scope = api.enter(m.s);
    defer scope.end();

    const r = m.request(ctx);
    if (ctx.cache.step == 0 and r.cache.pos != 0) r.reset();
    if (ctx.cache.step != r.cache.pos) return error.GlimmerCachePositionMismatch;

    const sh = api.getShape(ids_arr);
    if (sh.len != 2 or sh[0] != 1 or sh[1] <= 0) return error.InvalidGlimmerInput;
    const t_len: usize = @intCast(sh[1]);
    if (api.dtype(ids_arr) != .int32 and api.dtype(ids_arr) != .uint32) return error.InvalidGlimmerInput;

    const host_ids = try api.hostResult(u32, ids_arr, m.config.vocab_size);
    if (host_ids.len != t_len) return error.InvalidGlimmerInput;

    const want_reserve = @max(r.cache.pos + t_len, @min(r.limit, ctx.cache.end_tokens));
    try r.reserve(want_reserve);

    const vis: ?VisionInput = if (ctx.vision_embeddings) |ve| .{ .full_embeds = ve } else null;
    const mode: types.Mode = if (ctx.skip_lm_head) .skip_head else .logits;

    var tap_ids_buf: [types.max_tap_layers]usize = undefined;
    var tap_outs_buf: [types.max_tap_layers]Arr = @splat(api.none);
    var tap_spec_val: TapSpec = .{};
    const tap_opt: ?TapSpec = if (ctx.capture_layers) |cl| blk: {
        if (cl.ids.len > types.max_tap_layers or cl.out.len < cl.ids.len) return error.InvalidGlimmerInput;
        for (cl.ids, 0..) |id, i| tap_ids_buf[i] = id;
        tap_spec_val = .{ .layers = tap_ids_buf[0..cl.ids.len], .outputs = tap_outs_buf[0..cl.ids.len] };
        break :blk tap_spec_val;
    } else null;
    errdefer for (&tap_outs_buf) |*a| {
        api.free(a.*);
        a.* = api.none;
    };

    const logits_2d = try m.forward(r, host_ids, .{
        .mode = mode,
        .all_logits = false,
        .vision = vis,
        .taps = tap_opt,
    });
    defer api.free(logits_2d);
    ctx.cache.step = r.cache.pos;

    if (ctx.capture_layers) |cl| {
        var converted: usize = 0;
        errdefer for (cl.out[0..converted]) |*a| {
            api.free(a.*);
            a.* = api.none;
        };
        for (0..cl.ids.len) |i| {
            const t_arr = tap_outs_buf[i];
            tap_outs_buf[i] = api.none;
            defer api.free(t_arr);
            if (t_arr.ctx != null) {
                const tsh = api.getShape(t_arr);
                cl.out[i] = try api.reshape(t_arr, &.{ 1, tsh[0], tsh[1] });
                converted = i + 1;
            }
        }
    }

    if (mode == .skip_head) {
        return api.zeros(&.{ 1, 1, 1 }, .float32);
    }
    const lsh = api.getShape(logits_2d);
    return api.reshape(logits_2d, &.{ 1, lsh[0], lsh[1] });
}
