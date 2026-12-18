//! Hybrid decode. A block owns one mixer and at most one FFN.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const Arr = api.Arr;
const cfg = @import("mistral5_config.zig");
const W = @import("mistral5_weights.zig");
const wide = @import("mistral5_wide_res.zig");
const mlp = @import("mistral5_mlp.zig");
const model = @import("mistral5_model.zig");
const core = api.core_mod;

fn packedWords(w: Arr) !Arr {
    const t = try core.take(w);
    defer core.release(t);
    return core.handle(try api.ops_mod.reinterpret(t, .uint32));
}

pub fn linear(o: *Ops, x: Arr, w: W.DenseLin) !Arr {
    if (w.qscale_weight) |scales| {
        const words = try packedWords(w.weight);
        defer api.free(words);
        return o.own(try api.quantizedMatmul(x, words, scales, api.none, true, 32, 8, .mxfp8));
    }
    return o.own(try mlp.linear(x, w.weight));
}

/// For operators that take dense matrices, scope the expanded weights to this block.
fn denseWeight(o: *Ops, w: W.DenseLin) !Arr {
    const scales = w.qscale_weight orelse return w.weight;
    const words = try packedWords(w.weight);
    defer api.free(words);
    const s = try core.take(scales);
    defer core.release(s);
    const tensor = try @import("../tensor/stock.zig").dequantize(core.of(words), s, null, 32, 8, .mxfp8, null, .bfloat16);
    return o.own(core.handle(tensor));
}

fn block(b: anytype, ffn: cfg.FfnType) !void {
    const shortcut = if (ffn == .moe) try b.readShortcut() else null;
    try b.mix();
    switch (ffn) {
        .none => {},
        .dense => try b.dense(),
        .moe => try b.moe(shortcut.?),
    }
}

const Block = struct {
    o: *Ops,
    r: *model.Request,
    c: *const cfg.Config,
    streams: Arr,
    w: *const W.BlockW,
    slot: usize,
    mixer: ?Arr = null,

    fn reader(self: *Block, logits: Arr, weight: Arr) !wide.Read {
        return .{ .logits = try self.o.cast(logits, .float32), .weight = weight, .eps = self.c.norm_eps };
    }

    fn input(self: *Block, shortcut: ?wide.Read) !Arr {
        const first = try self.reader(self.w.attention_connection.read_logit, self.w.attention_norm);
        return self.o.own(try wide.read(self.streams, first, shortcut));
    }

    fn readShortcut(self: *Block) !Arr {
        const w = self.w.ffn.moe;
        const pair = try self.input(try self.reader(w.shortcut_read_logit.?, w.shortcut_moe_pre_norm.?));
        const shape = api.getShape(pair);
        const flat = try self.o.reshape(pair, &.{ 2 * shape[1], shape[2] });
        self.mixer = try self.o.slice(flat, 0, 0, shape[1]);
        return self.o.slice(flat, 0, shape[1], 2 * shape[1]);
    }

    fn write(self: *Block, c: W.WideConnW, update: Arr, extra: ?Arr) !void {
        try wide.writeWithForget(self.streams, update, extra, try self.o.cast(c.write_logit, .float32), try self.o.cast(c.retention_logit, .float32), self.c.wide_res.max_forget);
    }

    fn mix(self: *Block) !void {
        const x = self.mixer orelse try self.input(null);
        const y = switch (self.w.attention) {
            .gdp => |w| try gdpForward(self.o, self.r, self.slot, x, w, self.c),
            .dsa => |w| try attention(self.o, self.r, self.slot, self.r.cache.pos, x, w, self.c.dsa),
        };
        try self.write(self.w.attention_connection, y, null);
    }

    fn ffnInput(self: *Block) !Arr {
        const read = try self.reader(self.w.ffn_connection.?.read_logit, self.w.ffn_norm.?);
        return self.o.own(try wide.read(self.streams, read, null));
    }

    fn dense(self: *Block) !void {
        const w = self.w.ffn.dense;
        const up = try linear(self.o, try self.ffnInput(), w.w1);
        const act = try self.o.own(try mlp.activateScaled(up, self.c.clamp_scale));
        try self.write(self.w.ffn_connection.?, try linear(self.o, act, w.w2), null);
    }

    fn moe(self: *Block, shortcut: Arr) !void {
        const y = try experts(self.o, self.w.ffn.moe, try self.ffnInput(), shortcut, self.c);
        try self.write(self.w.ffn_connection.?, y.routed, y.shared);
    }
};

pub fn forward(m: *model.Model, r: *model.Request, embeddings: Arr) !Arr {
    const x = try api.astype(embeddings, .float32);
    defer api.free(x);
    const streams = try api.concat(&.{ x, x, x }, 1);
    defer api.free(streams);
    var gdp_idx: usize = 0;
    var dsa_idx: usize = 0;
    for (m.config.layerSlice(), m.weights.blocks) |spec, *weights| {
        var o: Ops = .{ .s = m.s };
        defer o.deinit();
        const cursor = if (spec.mixer == .gdp) &gdp_idx else &dsa_idx;
        var b: Block = .{ .o = &o, .r = r, .c = &m.config, .streams = streams, .w = weights, .slot = cursor.* };
        try block(&b, spec.ffn);
        cursor.* += 1;
    }
    const logits = try api.astype(m.weights.read_logit, .float32);
    defer api.free(logits);
    return wide.wideResidualReadout(streams, .{ .logits = logits, .weight = m.weights.norm, .eps = m.config.norm_eps });
}

fn gdpForward(o: *Ops, req: *model.Request, slot: usize, x: Arr, w: W.GdpW, c: *const cfg.Config) !Arr {
    const qkv = try o.concat(&.{ try linear(o, x, w.wq), try linear(o, x, w.wk), try linear(o, x, w.wv), try linear(o, x, w.wo_gate) }, 1);
    const gates = try o.concat(&.{ try linear(o, x, w.w_decay), try linear(o, x, w.w_beta) }, 1);
    const y = try o.own(try @import("mistral5_gdp.zig").applyProjected(&req.cache.gdpSlice()[slot], qkv, gates, .{
        .conv = try o.concat(&.{ w.q_conv1d, w.k_conv1d, w.v_conv1d }, 0),
        .a_log = try o.cast(w.A_log, .float32),
        .dt_bias = try o.cast(w.dt_bias, .float32),
        .o_norm = w.o_norm,
    }, .{ .eps = c.norm_eps, .lower_bound = c.gdp.lower_bound }));
    return linear(o, y, w.wo);
}

pub fn attention(o: *Ops, req: *model.Request, slot: usize, pos: usize, x: Arr, w: W.DsaW, dsa_cfg: cfg.DsaConfig) !Arr {
    const i = w.indexer;
    const p: c_int = @intCast(pos);
    const cache = &req.cache.dsaSlice()[slot];
    const picks = try @import("mistral5_index.zig").forwardWithEps(o.s, x, .{
        .q_input_norm = .{ .w = i.q_input_norm, .bias = i.q_input_norm_bias },
        .k_norm = .{ .w = i.k_norm, .bias = i.k_norm_bias },
        .wk = i.wk.weight,
        .weights_proj = i.weights_proj.weight,
        .wq_b = if (pos + @as(usize, @intCast(api.getShape(x)[0])) > dsa_cfg.topk) try denseWeight(o, i.wq_b) else api.none,
    }, cache.index, p, dsa_cfg.norm_eps);
    defer if (picks) |ids| api.free(ids);
    const y = try o.own(try @import("mistral5_attn.zig").attention(try linear(o, x, w.wq), try linear(o, x, w.wk), try linear(o, x, w.wv), cache.kv, p, picks));
    return linear(o, y, w.wo);
}

const moe_mod = @import("mistral5_moe.zig");

pub fn experts(o: *Ops, w: W.LatentMoeW, shared: Arr, shortcut: Arr, c: *const cfg.Config) !moe_mod.Result {
    const logits = try o.own(try moe_mod.gateLogits(shortcut, w.gate.weight));
    const latent = try linear(o, shortcut, w.routed_expert_down_proj);
    const y = try o.own(try moe_mod.routedLatent(latent, logits, w.router_biases, .{
        .w1 = w.w1,
        .w1_scale = w.w1_scale,
        .w2 = w.w2,
        .w2_scale = w.w2_scale,
    }, w.routed_expert_norm, c.norm_eps, .{
        .bias_on_score = c.moe.bias_on_score,
        .routed_scale = c.moe.routed_scale,
        .top_k = c.moe.top_k,
        .clamp_scale = c.clamp_scale,
    }));
    const up = try linear(o, shared, w.shared_experts.w1);
    const act = try o.own(try mlp.activateScaled(up, c.clamp_scale));
    return .{ .routed = try linear(o, y, w.routed_expert_up_proj), .shared = try linear(o, act, w.shared_experts.w2) };
}

test "mistral5 shortcut precedes mixer write and shared expert sees updated streams" {
    const Probe = struct {
        x: u32 = 3,
        fn readShortcut(self: *@This()) !u32 {
            return self.x;
        }
        fn mix(self: *@This()) !void {
            self.x += 4;
        }
        fn moe(self: *@This(), shortcut: u32) !void {
            self.x = 10 * shortcut + self.x;
        }
        fn dense(self: *@This()) !void {
            self.x *= 2;
        }
    };
    var p: Probe = .{};
    try block(&p, .moe);
    try std.testing.expectEqual(37, p.x);
    try block(&p, .none);
    try std.testing.expectEqual(41, p.x);
    try block(&p, .dense);
    try std.testing.expectEqual(90, p.x);
}
