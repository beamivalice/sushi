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
const dflash2 = @import("glimmer_dflash2.zig");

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

pub const DFlash2Box = struct {
    allocator: std.mem.Allocator,
    state: dflash2.DFlash2State,

    pub fn deinitAndDestroy(self: *DFlash2Box) void {
        const a = self.allocator;
        self.state.deinit(a);
        a.destroy(self);
    }
};

pub const Model = struct {
    allocator: std.mem.Allocator,
    config: Config,
    kv_mode: types.GlobalKvMode,
    weights: weights_mod.GlimmerWeights,
    storage: trunk.Weights,
    own: Request,
    s: api.Stream,
    drafter: ?*dflash2.DFlash2Weights = null,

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
            .drafter = null,
        };
        raw_weights.* = trunk.Weights.init(raw_weights.allocator);
        return self;
    }

    pub fn deinit(self: *Model) void {
        const scope = api.enter(self.s);
        defer scope.end();
        self.own.deinit();
        if (self.drafter) |df| {
            df.deinit(self.allocator);
            self.allocator.destroy(df);
            self.drafter = null;
        }
        self.weights.deinit();
        self.storage.deinit();
        self.allocator.destroy(self);
    }

    pub fn loadDrafter(self: *Model, io: std.Io, draft_dir: []const u8) !void {
        const scope = api.enter(self.s);
        defer scope.end();
        var loaded = try dflash2.DFlash2Weights.loadFromDir(io, self.allocator, self.s, draft_dir);
        errdefer loaded.deinit(self.allocator);
        try loaded.config.validateTargetLayers(self.config.num_hidden_layers);
        if (loaded.config.hidden_size != self.config.hidden_size) return error.InvalidDFlash2Config;
        if (loaded.config.target_layer_ids.len > types.max_tap_layers) return error.InvalidDFlash2TapCount;

        const ptr = try self.allocator.create(dflash2.DFlash2Weights);
        ptr.* = loaded;
        if (self.drafter) |old| {
            old.deinit(self.allocator);
            self.allocator.destroy(old);
        }
        self.drafter = ptr;
        self.config.dflash2 = .{
            .enabled = true,
            .num_layers = ptr.config.num_hidden_layers,
            .num_kv_heads = ptr.config.num_key_value_heads,
            .head_dim = ptr.config.head_dim,
            .sliding_window = ptr.config.sliding_window,
            .block_size = ptr.config.block_size,
            .weight_bytes = ptr.byteSize(),
        };
    }

    pub fn hasDrafter(self: *const Model) bool {
        return self.drafter != null;
    }

    pub fn drafterBlockSize(self: *const Model) u32 {
        return if (self.drafter) |df| df.config.block_size else 0;
    }

    pub fn drafterWindow(self: *const Model) usize {
        return if (self.drafter) |df| (if (df.config.sliding_window > 0) df.config.sliding_window else 4096) else 2048;
    }

    pub fn drafterWeightBytes(self: *const Model) u64 {
        return if (self.drafter) |df| df.byteSize() else 0;
    }

    fn ensureDFlashState(self: *Model, r: *Request, start_pos: u32) !*dflash2.DFlash2State {
        const df = self.drafter orelse return error.GlimmerDrafterMissing;
        if (r.dflash) |op| {
            const box: *DFlash2Box = @ptrCast(@alignCast(op));
            return &box.state;
        }
        const box = try self.allocator.create(DFlash2Box);
        errdefer self.allocator.destroy(box);
        box.* = .{
            .allocator = self.allocator,
            .state = try dflash2.DFlash2State.init(self.allocator, &df.config, start_pos, df.act_dtype),
        };
        r.dflash = @ptrCast(box);
        return &box.state;
    }

    fn ingestTapsFor(self: *Model, r: *Request, start_pos: usize, taps: []const Arr) !void {
        const df = self.drafter orelse return;
        const pos_u32: u32 = std.math.cast(u32, start_pos) orelse return error.GlimmerContextExceeded;
        const st = try self.ensureDFlashState(r, pos_u32);
        if (st.abs_pos != pos_u32) {
            st.reset(pos_u32);
        }
        try dflash2.ingestTargetTaps(df, st, self.s, taps);
    }

    pub fn draftBlock(self: *Model, r: *Request, t1: u32, limit: ?u32, temp: f32, seed: ?u64) !types.Draft {
        const df = self.drafter orelse return error.GlimmerDrafterMissing;
        const scope = api.enter(self.s);
        defer scope.end();
        const pos_u32: u32 = std.math.cast(u32, r.cache.pos) orelse return error.GlimmerContextExceeded;
        const st = try self.ensureDFlashState(r, pos_u32);
        const max_drafts: u32 = df.config.block_size -| 1;
        const n_drafts: u32 = @max(@as(u32, 1), @min(max_drafts, limit orelse max_drafts));
        var prng = std.Random.DefaultPrng.init(seed orelse 0x9e37_79b9_7f4a_7c15);
        var res = try dflash2.draftBlock(
            self.allocator,
            df,
            st,
            self.s,
            self.weights.embed_tokens,
            self.weights.lm_head,
            t1,
            .{
                .block_size = n_drafts + 1,
                .use_selector = true,
                .temperature = temp,
                .random = if (temp > 0.0) prng.random() else null,
                .return_logits = false,
            },
        );
        defer res.deinit(self.allocator);

        const ids_out = try self.allocator.alloc(u32, 1 + res.tokens.len);
        errdefer self.allocator.free(ids_out);
        const conf_out = try self.allocator.alloc(f32, res.conf.len);
        errdefer self.allocator.free(conf_out);
        ids_out[0] = t1;
        @memcpy(ids_out[1..], res.tokens);
        @memcpy(conf_out, res.conf);
        return .{
            .allocator = self.allocator,
            .ids = ids_out,
            .conf = conf_out,
        };
    }

    pub fn verifyPlain(self: *Model, r: *Request, id: u32) !Arr {
        const scope = api.enter(self.s);
        defer scope.end();
        if (r.verify_start_pos != null) return error.GlimmerVerifyOpen;
        const start_pos = r.cache.pos;
        const df = self.drafter;

        var tap_ids_buf: [types.max_tap_layers]usize = undefined;
        var tap_outs_buf: [types.max_tap_layers]Arr = @splat(api.none);
        defer for (&tap_outs_buf) |*a| {
            api.free(a.*);
            a.* = api.none;
        };
        const tap_opt: ?TapSpec = if (df) |d| blk: {
            for (d.config.target_layer_ids, 0..) |lid, i| tap_ids_buf[i] = lid;
            break :blk .{ .layers = tap_ids_buf[0..d.config.target_layer_ids.len], .outputs = tap_outs_buf[0..d.config.target_layer_ids.len] };
        } else null;

        const logits_2d = try self.forward(r, &.{id}, .{
            .mode = .logits,
            .all_logits = false,
            .taps = tap_opt,
        });
        defer api.free(logits_2d);
        if (df) |d| {
            try self.ingestTapsFor(r, start_pos, tap_outs_buf[0..d.config.target_layer_ids.len]);
        }
        const lsh = api.getShape(logits_2d);
        return api.reshape(logits_2d, &.{ 1, lsh[0], lsh[1] });
    }

    pub fn verifyBlock(self: *Model, r: *Request, ids: []const u32) !Arr {
        const scope = api.enter(self.s);
        defer scope.end();
        if (ids.len == 0 or ids.len > types.dflash2_max_block) return error.InvalidGlimmerInput;
        if (r.verify_start_pos != null) return error.GlimmerVerifyOpen;
        const start_pos = r.cache.pos;
        const df = self.drafter;

        var tap_ids_buf: [types.max_tap_layers]usize = undefined;
        const tap_len: usize = if (df) |d| d.config.target_layer_ids.len else 0;
        const tap_opt: ?TapSpec = if (df) |d| blk: {
            for (d.config.target_layer_ids, 0..) |lid, i| tap_ids_buf[i] = lid;
            break :blk .{ .layers = tap_ids_buf[0..tap_len], .outputs = r.verify_taps[0..tap_len] };
        } else null;

        r.verify_tap_count = tap_len;
        r.verify_start_pos = start_pos;
        errdefer {
            r.cache.pos = start_pos;
            r.clearVerify();
        }

        const logits_2d = try self.forward(r, ids, .{
            .mode = .logits,
            .all_logits = true,
            .taps = tap_opt,
        });
        defer api.free(logits_2d);
        const lsh = api.getShape(logits_2d);
        return api.reshape(logits_2d, &.{ 1, lsh[0], lsh[1] });
    }

    pub fn finishVerify(self: *Model, r: *Request, accepted: usize) !void {
        const scope = api.enter(self.s);
        defer scope.end();
        const start_pos = r.verify_start_pos orelse return error.GlimmerVerifyNotOpen;
        defer r.clearVerify();

        const verified = r.cache.pos -| start_pos;
        const keep = 1 + accepted;
        if (keep > verified) return error.InvalidGlimmerInput;

        // O(1) target rollback: 13 Global NoPE caches are linear and 39 SWA-2048 rings carry 512 slack rows (>> 16).
        r.cache.pos = start_pos + keep;

        if (self.drafter != null and r.verify_tap_count > 0) {
            var kept_taps: [types.max_tap_layers]Arr = @splat(api.none);
            defer for (kept_taps[0..r.verify_tap_count]) |a| api.free(a);
            for (0..r.verify_tap_count) |i| {
                const full_t = r.verify_taps[i];
                if (full_t.ctx == null) return error.GlimmerVerifyNotOpen;
                kept_taps[i] = if (keep == verified) try api.retain(full_t) else try types.rows(full_t, 0, keep);
            }
            try self.ingestTapsFor(r, start_pos, kept_taps[0..r.verify_tap_count]);
        }
    }

    pub fn abortVerify(self: *Model, r: *Request) void {
        const scope = api.enter(self.s);
        defer scope.end();
        if (r.verify_start_pos) |start_pos| {
            r.cache.pos = start_pos;
        }
        r.clearVerify();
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

    // Media splicing: `ctx.vision_embeddings` holds `[1, total_media_rows, hidden]` (or `[total, hidden]`)
    // for all `<|patch|>` (`image_token_id`) and `<|video|>` (`video_token_id`) slots in the prompt.
    var vis_positions: []usize = &.{};
    defer if (vis_positions.len > 0) m.allocator.free(vis_positions);
    var vis_slice: Arr = api.none;
    defer api.free(vis_slice);
    var vis_consumed: usize = 0;
    const vis: ?VisionInput = if (ctx.vision_embeddings) |ve| blk: {
        var count: usize = 0;
        for (host_ids) |id| {
            if (id == m.config.image_token_id or id == m.config.video_token_id) count += 1;
        }
        if (count == 0) break :blk null;
        const vsh = api.getShape(ve);
        const flat_ve = if (vsh.len == 3 and vsh[0] == 1)
            try api.reshape(ve, &.{ vsh[1], vsh[2] })
        else if (vsh.len == 2)
            try api.retain(ve)
        else
            return error.ImageSpliceMismatch;
        defer api.free(flat_ve);
        const fsh = api.getShape(flat_ve);
        const end_off = try std.math.add(usize, ctx.vision_splice_offset, count);
        if (fsh[0] < 0 or end_off > @as(usize, @intCast(fsh[0])) or @as(u32, @intCast(fsh[1])) != m.config.hidden_size) {
            return error.ImageSpliceMismatch;
        }
        vis_slice = try types.rows(flat_ve, ctx.vision_splice_offset, end_off);
        vis_positions = try m.allocator.alloc(usize, count);
        var pi: usize = 0;
        for (host_ids, 0..) |id, ti| {
            if (id == m.config.image_token_id or id == m.config.video_token_id) {
                vis_positions[pi] = ti;
                pi += 1;
            }
        }
        vis_consumed = count;
        break :blk .{ .patch_rows = vis_slice, .positions = vis_positions };
    } else null;

    const mode: types.Mode = if (ctx.skip_lm_head) .skip_head else .logits;
    const start_pos = r.cache.pos;

    var tap_ids_buf: [types.max_tap_layers]usize = undefined;
    var tap_outs_buf: [types.max_tap_layers]Arr = @splat(api.none);
    var tap_spec_val: TapSpec = .{};
    const auto_dflash_taps = (ctx.capture_layers == null and m.drafter != null);
    const tap_opt: ?TapSpec = if (ctx.capture_layers) |cl| blk: {
        if (cl.ids.len > types.max_tap_layers or cl.out.len < cl.ids.len) return error.InvalidGlimmerInput;
        for (cl.ids, 0..) |id, i| tap_ids_buf[i] = id;
        tap_spec_val = .{ .layers = tap_ids_buf[0..cl.ids.len], .outputs = tap_outs_buf[0..cl.ids.len] };
        break :blk tap_spec_val;
    } else if (m.drafter) |df| blk: {
        const n_taps = df.config.target_layer_ids.len;
        for (df.config.target_layer_ids, 0..) |id, i| tap_ids_buf[i] = id;
        tap_spec_val = .{ .layers = tap_ids_buf[0..n_taps], .outputs = tap_outs_buf[0..n_taps] };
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
    if (vis_consumed > 0) ctx.vision_splice_offset += vis_consumed;

    if (auto_dflash_taps) {
        const n_taps = m.drafter.?.config.target_layer_ids.len;
        defer for (tap_outs_buf[0..n_taps]) |*a| {
            api.free(a.*);
            a.* = api.none;
        };
        try m.ingestTapsFor(r, start_pos, tap_outs_buf[0..n_taps]);
    } else if (ctx.capture_layers) |cl| {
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
