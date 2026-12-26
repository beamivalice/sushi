//! Hybrid decode. A block owns one mixer and at most one FFN.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const Arr = api.Arr;
const cfg = @import("mistral5_config.zig");
const types = @import("mistral5_types.zig");
const state = @import("mistral5_state.zig");
const W = @import("mistral5_weights.zig");
const wide = @import("mistral5_wide_res.zig");
const mlp = @import("mistral5_mlp.zig");
const model = @import("mistral5_model.zig");
const stream_mod = @import("mistral5_stream.zig");
const offload_mod = @import("mistral5_offload.zig");
const tp = @import("../tp_types.zig");
const tp_m5 = @import("mistral5_tp.zig");
const expectError = @import("../test_expect.zig").expectError;
const core = api.core_mod;

inline fn asOffload(op: *types.OffloadRuntimeOpaque) *offload_mod.Runtime {
    return @ptrCast(@alignCast(op));
}

/// Precomputed `[1, K_local]` BF16 sign-fix vectors (`±1.0`) for K-sliced `FAST6-G1` / `FAST8`
/// trunk projections on `rank > 0`. Left `api.none` on TP1 and Rank 0 (zero overhead).
pub const TpSignFix = struct {
    gdp_wo: Arr = api.none,
    dsa_wo: Arr = api.none,
    dense_w2: Arr = api.none,
    shared_w2: Arr = api.none,

    pub fn deinit(self: *TpSignFix) void {
        api.free(self.gdp_wo);
        api.free(self.dsa_wo);
        api.free(self.dense_w2);
        api.free(self.shared_w2);
        self.* = .{};
    }
};

fn needsSignFix(w: W.DenseLin, fix: Arr) bool {
    return fix.ctx != null and (w.mode == .fast6_g1 or w.mode == .fast8);
}

fn applySignFix(o: *Ops, x: Arr, w: W.DenseLin, fix: Arr) !Arr {
    if (!needsSignFix(w, fix)) return x;
    return o.binary(.mul, x, fix);
}

fn packedWords(w: Arr) !Arr {
    const t = try core.take(w);
    defer core.release(t);
    return core.handle(try api.ops_mod.reinterpret(t, .uint32));
}

const fast6 = @import("../fast6_dense.zig");
const fast8 = @import("../fast8_dense.zig");

pub fn linear(o: *Ops, x: Arr, w: W.DenseLin) !Arr {
    return o.own(switch (w.mode) {
        .bf16 => try mlp.linear(x, w.weight),
        .fast6_g1 => try fast6.linear(o.s, x, w.weight, w.scales),
        .fast8 => try fast8.linear(o.s, x, w.weight, w.scales),
        .mxfp8 => if (mlp.mxfp8RowsFit(x, w.weight, w.scales)) try mlp.mxfp8Rows(x, w.weight, w.scales) else blk: {
            const words = try packedWords(w.weight);
            defer api.free(words);
            break :blk try api.quantizedMatmul(x, words, w.scales, api.none, true, 32, 8, .mxfp8);
        },
    });
}

fn canFuseRotate(x: Arr, w: W.DenseLin) bool {
    if (w.mode != .fast6_g1) return false;
    const dims = api.getShape(x);
    return dims.len >= 2 and dims[0] <= 8 and @rem(dims[dims.len - 1], 128) == 0;
}

fn canFuseQuantDims(rows: c_int, d: c_int, w: W.DenseLin, nax: bool) bool {
    return nax and w.mode == .fast6_g1 and rows > 8 and d > 0 and d <= 16896 and @rem(d, 128) == 0;
}

fn canFuseQuant(x: Arr, w: W.DenseLin) bool {
    const dims = api.getShape(x);
    return dims.len == 2 and canFuseQuantDims(dims[0], dims[1], w, @import("../nax_gate.zig").verifyQmmNaxAvailable());
}

fn canFuseQuantStreams(streams: Arr, w: W.DenseLin) bool {
    const dims = api.getShape(streams);
    return dims.len == 2 and @rem(dims[1], 3) == 0 and canFuseQuantDims(dims[0], @divExact(dims[1], 3), w, @import("../nax_gate.zig").verifyQmmNaxAvailable());
}

fn linearPreQuant(o: *Ops, qa: fast6.QuantizedActivation, w: W.DenseLin) !Arr {
    return o.own(try fast6.linearPreQuant(o.s, qa, w.weight, w.scales, .bfloat16));
}

fn linearMaybeRotated(o: *Ops, x: Arr, w: W.DenseLin, rotated: bool) !Arr {
    if (rotated and w.mode == .fast6_g1) return o.own(try fast6.linearRotated(o.s, x, w.weight, w.scales));
    return linear(o, x, w);
}

fn projections(o: *Ops, x: Arr, comptime n: usize, layers: [n]W.DenseLin) ![n]Arr {
    var weights: [n]Arr = undefined;
    var scales: [n]Arr = undefined;
    var out: [n]Arr = undefined;
    const mode = layers[0].mode;
    if (n == 6 and mode == .bf16) one: {
        for (layers, &weights) |w, *dst| {
            if (w.mode != .bf16 or !mlp.rowsFit(x, w.weight)) break :one;
            dst.* = w.weight;
        }
        if (o.values.len - o.count < n) return error.GraphTooLarge;
        out = try mlp.linearRows6(x, weights);
        for (out) |arr| _ = try o.own(arr);
        return out;
    }
    for (layers, 0..) |w, i| {
        if (w.mode != mode or (mode != .fast6_g1 and mode != .fast8)) {
            for (layers, 0..) |layer, j| out[j] = try linear(o, x, layer);
            return out;
        }
        weights[i] = w.weight;
        scales[i] = w.scales;
    }
    if (o.values.len - o.count < n) return error.GraphTooLarge;
    if (mode == .fast6_g1) try fast6.linearShared(o.s, x, &weights, &scales, &out) else try fast8.linearShared(o.s, x, &weights, &scales, &out);
    for (out) |arr| _ = try o.own(arr);
    return out;
}

fn block(b: anytype, ffn: cfg.FfnType, sink: anytype) !void {
    const shortcut = if (ffn == .moe) try b.readShortcut() else null;
    try b.mix();
    switch (ffn) {
        .none => {},
        .dense => try b.dense(),
        .moe => try b.moe(shortcut.?, sink),
    }
}

const Flight = struct {
    o: Ops,
    h: tp.AsyncSum = .{},
    live: bool = false,
    open: bool = true,

    fn start(s: api.Stream, x: Arr) !Flight {
        var f: Flight = .{ .o = .{ .s = s } };
        errdefer f.o.deinit();
        const kept = try f.o.own(try Ops.share(x));
        f.h = try tp.sumBegin(&f.o, kept);
        f.live = true;
        return f;
    }

    fn land(self: *Flight, dst: *Ops) !Arr {
        const raw = try tp.sumAwait(&self.o, &self.h);
        self.live = false;
        const kept = try dst.own(try Ops.share(raw));
        self.o.deinit();
        self.open = false;
        return kept;
    }

    fn deinit(self: *Flight) void {
        if (self.live) self.h.deinit();
        self.live = false;
        if (self.open) {
            self.o.deinit();
            self.open = false;
        }
    }
};

const PendingFfn = struct {
    flight: Flight,
    ffn_conn: W.WideConnW,
    moe_w: ?W.LatentMoeW = null,
    moe_weights: Arr = api.none,
    rot_up: bool = false,

    fn deinit(self: *PendingFfn) void {
        self.flight.deinit();
        api.free(self.moe_weights);
        self.moe_weights = api.none;
    }
};

fn flushPendingStreams(streams: Arr, slot: *?wide.PendingWrite, max_forget: f32) !void {
    const p = slot.* orelse return;
    slot.* = null;
    var owned = p;
    defer owned.deinit();
    try wide.writeWithForget(streams, owned.update, owned.extra, owned.wr, owned.ret, max_forget);
}

fn writeStreams(streams: Arr, pending: ?*?wide.PendingWrite, c: W.WideConnW, update: Arr, extra: ?Arr, max_forget: f32) !void {
    if (wide.fused_write_read_enabled) {
        if (pending) |slot| {
            try flushPendingStreams(streams, slot, max_forget);
            const u = try Ops.share(update);
            errdefer api.free(u);
            const e = if (extra) |ex| try Ops.share(ex) else null;
            slot.* = .{ .update = u, .extra = e, .wr = c.write_logit, .ret = c.retention_logit };
            return;
        }
    }
    try wide.writeWithForget(streams, update, extra, c.write_logit, c.retention_logit, max_forget);
}

fn landPendingFfn(
    o: *Ops,
    streams: Arr,
    pending: *?wide.PendingWrite,
    pend_ffn: *?PendingFfn,
    c: *const cfg.Config,
) !void {
    var pf = pend_ffn.* orelse return;
    pend_ffn.* = null;
    defer pf.deinit();
    const landed = try pf.flight.land(o);
    if (pf.moe_w) |w| {
        const dim_c: c_int = @intCast(c.dim);
        const lat_c: c_int = @intCast(c.moe.latent_dim);
        const shared_out = try o.contiguous(try o.slice(landed, 1, 0, dim_c));
        const latent_bf16 = try o.contiguous(try o.slice(landed, 1, dim_c, dim_c + lat_c));
        const latent_f32 = try o.cast(latent_bf16, .float32);
        const y = try o.own(try moe_mod.mixNormRotated(latent_f32, pf.moe_weights, w.routed_expert_norm, c.norm_eps, lat_c, 0, pf.rot_up));
        const routed_out = try linearMaybeRotated(o, y, w.routed_expert_up_proj, pf.rot_up);
        try writeStreams(streams, pending, pf.ffn_conn, routed_out, shared_out, c.wide_res.max_forget);
    } else {
        try writeStreams(streams, pending, pf.ffn_conn, landed, null, c.wide_res.max_forget);
    }
}

const Block = struct {
    o: *Ops,
    r: *model.Request,
    batch: ?[]const Group = null,
    c: *const cfg.Config,
    stream: ?*stream_mod.StreamEngine = null,
    shard: tp_m5.ShardInfo = .{},
    sign_fix: TpSignFix = .{},
    streams: Arr,
    w: *const W.BlockW,
    slot: usize,
    pos_override: ?usize = null,
    mixer: ?Arr = null,
    mixer_rot: ?Arr = null,
    shortcut_rot: ?Arr = null,
    pending: ?*?wide.PendingWrite = null,

    fn reader(self: *Block, logits: Arr, weight: Arr) wide.Read {
        return .{ .logits = logits, .weight = weight, .eps = self.c.norm_eps };
    }

    fn mixRotates(self: *const Block) bool {
        return switch (self.w.attention) {
            .gdp => |w| if (w.in_proj) |p| canFuseRotate(self.streams, p) else false,
            .dsa => false,
        };
    }

    fn dsaQkvRotates(self: *const Block) bool {
        return switch (self.w.attention) {
            .dsa => |w| if (w.qkv_proj) |p| canFuseRotate(self.streams, p) else false,
            .gdp => false,
        };
    }

    fn flushPending(self: *Block) !void {
        const slot = self.pending orelse return;
        const p = slot.* orelse return;
        slot.* = null;
        var owned = p;
        defer owned.deinit();
        try wide.writeWithForget(self.streams, owned.update, owned.extra, owned.wr, owned.ret, self.c.wide_res.max_forget);
    }

    fn readWide(self: *Block, first: wide.Read, shortcut: ?wide.Read, rot_first: bool, rot_second: bool, rot_extra: i32) !Arr {
        if (wide.fused_write_read_enabled) {
            if (self.pending) |slot| {
                if (slot.*) |p| {
                    slot.* = null;
                    var owned = p;
                    defer owned.deinit();
                    return self.o.own(try wide.writeReadRotated(self.streams, owned, self.c.wide_res.max_forget, first, shortcut, rot_first, rot_second, rot_extra));
                }
            }
        }
        return self.o.own(try wide.readWithExtra(self.streams, first, shortcut, rot_first, rot_second, rot_extra));
    }

    fn input(self: *Block, shortcut: ?wide.Read, rot_first: bool, rot_extra: i32) !Arr {
        const first = self.reader(self.w.attention_connection.read_logit, self.w.attention_norm);
        return self.readWide(first, shortcut, rot_first, false, rot_extra);
    }

    fn readShortcut(self: *Block) !Arr {
        const w = self.w.ffn.moe;
        const rot_qkv = self.dsaQkvRotates();
        const rot_down = canFuseRotate(self.streams, w.routed_expert_down_proj);
        const rot_extra: i32 = (if (rot_qkv) @as(i32, 1) else 0) | (if (rot_down) @as(i32, 2) else 0);
        const pair = try self.input(self.reader(w.shortcut_read_logit.?, w.shortcut_moe_pre_norm.?), self.mixRotates(), rot_extra);
        const shape = api.getShape(pair);
        const rows_n = shape[1];
        const flat = try self.o.reshape(pair, &.{ shape[0] * rows_n, shape[2] });
        self.mixer = try self.o.slice(flat, 0, 0, rows_n);
        const shortcut = try self.o.slice(flat, 0, rows_n, 2 * rows_n);
        var next_slot: c_int = 2;
        if (rot_qkv) {
            self.mixer_rot = try self.o.slice(flat, 0, next_slot * rows_n, (next_slot + 1) * rows_n);
            next_slot += 1;
        }
        if (rot_down) {
            self.shortcut_rot = try self.o.slice(flat, 0, next_slot * rows_n, (next_slot + 1) * rows_n);
        }
        return shortcut;
    }

    fn write(self: *Block, c: W.WideConnW, update: Arr, extra: ?Arr) !void {
        try writeStreams(self.streams, self.pending, c, update, extra, self.c.wide_res.max_forget);
    }

    fn mixLocal(self: *Block, do_tp_sum: bool) !Arr {
        if (self.mixer == null and self.w.attention == .gdp) {
            const w = self.w.attention.gdp;
            if (w.in_proj) |proj| if (canFuseQuantStreams(self.streams, proj)) {
                try self.flushPending();
                const first = self.reader(self.w.attention_connection.read_logit, self.w.attention_norm);
                const qa = try wide.readQuantized(self.streams, first);
                defer qa.deinit();
                const packed_in = try linearPreQuant(self.o, qa, proj);
                return if (self.batch) |reqs|
                    try gdpBatchProjected(self.o, reqs, self.slot, packed_in, undefined, w, self.c, self.sign_fix.gdp_wo, do_tp_sum)
                else blk: {
                    const gdp_y = try self.o.own(try applyGdp(self.r, self.slot, w, self.c, packed_in, undefined));
                    var out = try linear(self.o, try applySignFix(self.o, gdp_y, w.wo, self.sign_fix.gdp_wo), w.wo);
                    if (do_tp_sum and tp.on()) out = try tp.sum(self.o, out);
                    break :blk out;
                };
            };
        }
        const rot = self.mixRotates();
        const x = if (self.mixer) |m| m else if (self.dsaQkvRotates()) blk: {
            const pair = try self.input(null, false, 1);
            const shape = api.getShape(pair);
            const rows_n = shape[1];
            const flat = try self.o.reshape(pair, &.{ 2 * rows_n, shape[2] });
            self.mixer_rot = try self.o.slice(flat, 0, rows_n, 2 * rows_n);
            break :blk try self.o.slice(flat, 0, 0, rows_n);
        } else try self.input(null, rot, 0);
        return if (self.batch) |reqs| switch (self.w.attention) {
            .gdp => |w| try gdpBatch(self.o, reqs, self.slot, x, w, self.c, rot, self.sign_fix.gdp_wo, do_tp_sum),
            .dsa => |w| try attentionGroupsImpl(self.o, reqs, self.slot, x, self.mixer_rot, w, self.c.dsa, self.sign_fix.dsa_wo, do_tp_sum),
        } else switch (self.w.attention) {
            .gdp => |w| try gdpForward(self.o, self.r, self.slot, x, w, self.c, rot, self.sign_fix.gdp_wo, do_tp_sum),
            .dsa => |w| try attentionImpl(self.o, self.r, self.slot, self.pos_override orelse self.r.cache.pos, x, self.mixer_rot, w, self.c.dsa, self.sign_fix.dsa_wo, do_tp_sum),
        };
    }

    fn mix(self: *Block) !void {
        // Scope mixer intermediates in an inner `Ops` so GDP/DSA projections and activations
        // return to the pool immediately before dense/MoE FFN allocates its peak scratch.
        const saved_o = self.o;
        var mix_o: Ops = .{ .s = saved_o.s };
        defer {
            self.o = saved_o;
            self.mixer = null;
            self.mixer_rot = null;
            mix_o.deinit();
        }
        self.o = &mix_o;
        const y = try self.mixLocal(true);
        try self.write(self.w.attention_connection, y, null);
    }

    fn denseLocal(self: *Block) !Arr {
        const w = self.w.ffn.dense;
        const up = if (canFuseQuantStreams(self.streams, w.w1)) blk: {
            const qa = try self.ffnInputQuantized();
            defer qa.deinit();
            break :blk try linearPreQuant(self.o, qa, w.w1);
        } else blk: {
            const rot1 = canFuseRotate(self.streams, w.w1);
            break :blk try linearMaybeRotated(self.o, try self.ffnInput(rot1), w.w1, rot1);
        };
        const fix_w2 = self.sign_fix.dense_w2;
        const need_fix = needsSignFix(w.w2, fix_w2);
        return if (!need_fix and canFuseQuant(up, w.w2)) blk: {
            const qa = try mlp.activateScaledQuantized(up, self.c.clamp_scale);
            defer qa.deinit();
            break :blk try linearPreQuant(self.o, qa, w.w2);
        } else blk: {
            const rot2 = !need_fix and canFuseRotate(up, w.w2);
            const act = try self.o.own(try mlp.activateScaledRotated(up, self.c.clamp_scale, rot2));
            const fixed_act = if (need_fix) try self.o.binary(.mul, act, fix_w2) else act;
            break :blk try linearMaybeRotated(self.o, fixed_act, w.w2, rot2);
        };
    }

    const MoePartial = struct { packed_ar: Arr, weights: Arr, rot_up: bool };

    fn moeLocalPartial(self: *Block, shortcut: Arr, shortcut_rot: ?Arr) !MoePartial {
        const w = self.w.ffn.moe;
        const sh = self.shard;
        const shared_qa: ?fast6.QuantizedActivation = if (canFuseQuantStreams(self.streams, w.shared_experts.w1))
            try self.ffnInputQuantized()
        else
            null;
        defer if (shared_qa) |qa| qa.deinit();
        const rot_shared = shared_qa == null and canFuseRotate(self.streams, w.shared_experts.w1);
        const shared_in = if (shared_qa == null) try self.ffnInput(rot_shared) else api.none;

        const route_opts: moe_mod.RouteOpts = .{
            .bias_on_score = self.c.moe.bias_on_score,
            .routed_scale = self.c.moe.routed_scale,
            .top_k = self.c.moe.top_k,
            .clamp_scale = self.c.clamp_scale,
            .expert_lo = sh.expert_lo,
            .expert_hi = sh.expert_hi,
        };
        const logits = try self.o.own(try moe_mod.gateLogits(shortcut, w.gate.weight));
        const routes = blk: {
            const rr = try moe_mod.router(logits, w.router_biases, route_opts);
            const r0 = blk0: {
                errdefer api.free(rr[1]);
                break :blk0 try self.o.own(rr[0]);
            };
            break :blk [2]Arr{ r0, try self.o.own(rr[1]) };
        };
        const latent = if (shortcut_rot) |sr|
            try linearMaybeRotated(self.o, sr, w.routed_expert_down_proj, true)
        else
            try linear(self.o, shortcut, w.routed_expert_down_proj);
        const up = if (shared_qa) |qa|
            try linearPreQuant(self.o, qa, w.shared_experts.w1)
        else
            try linearMaybeRotated(self.o, shared_in, w.shared_experts.w1, rot_shared);
        const need_fix = needsSignFix(w.shared_experts.w2, self.sign_fix.shared_w2);
        const shared_partial = if (!need_fix and canFuseQuant(up, w.shared_experts.w2)) blk: {
            const qa = try mlp.activateScaledQuantized(up, self.c.clamp_scale);
            defer qa.deinit();
            break :blk try linearPreQuant(self.o, qa, w.shared_experts.w2);
        } else blk: {
            const rot_w2 = !need_fix and canFuseRotate(up, w.shared_experts.w2);
            const act = try self_act(self.o, up, self.c.clamp_scale, rot_w2);
            const fixed_act = if (need_fix) try self.o.binary(.mul, act, self.sign_fix.shared_w2) else act;
            break :blk try linearMaybeRotated(self.o, fixed_act, w.shared_experts.w2, rot_w2);
        };
        const local_latent_f32 = try self.o.own(switch (w.bank) {
            .streamed => |moe_idx| try (self.stream orelse return error.MissingExpertStream).routedLatentPartial(moe_idx, latent, routes[0], routes[1], self.c.clamp_scale),
            .dense, .ragged, .pair1 => try moe_mod.routedLatentPartialFromRoutes(latent, routes, @intCast(sh.local_num_experts), w.bank, route_opts),
        });
        const local_latent_bf16 = try self.o.cast(local_latent_f32, .bfloat16);
        const packed_ar = try self.o.concat(&.{ shared_partial, local_latent_bf16 }, 1);
        const rot_up = w.bank != .streamed and canFuseRotate(latent, w.routed_expert_up_proj);
        return .{ .packed_ar = packed_ar, .weights = routes[1], .rot_up = rot_up };
    }

    fn ffnInput(self: *Block, rot: bool) !Arr {
        const read = self.reader(self.w.ffn_connection.?.read_logit, self.w.ffn_norm.?);
        return self.readWide(read, null, rot, false, 0);
    }

    fn ffnInputQuantized(self: *Block) !fast6.QuantizedActivation {
        try self.flushPending();
        const read = self.reader(self.w.ffn_connection.?.read_logit, self.w.ffn_norm.?);
        return wide.readQuantized(self.streams, read);
    }

    fn dense(self: *Block) !void {
        var out = try self.denseLocal();
        if (tp.on()) out = try tp.sum(self.o, out);
        try self.write(self.w.ffn_connection.?, out, null);
    }

    fn moe(self: *Block, shortcut: Arr, sink: anytype) !void {
        const w = self.w.ffn.moe;
        const shared_qa: ?fast6.QuantizedActivation = if (canFuseQuantStreams(self.streams, w.shared_experts.w1))
            try self.ffnInputQuantized()
        else
            null;
        defer if (shared_qa) |qa| qa.deinit();
        const rot_shared = shared_qa == null and canFuseRotate(self.streams, w.shared_experts.w1);
        const shared_in = if (shared_qa == null) try self.ffnInput(rot_shared) else api.none;
        const y = try expertsImpl(sink, self.o, w, shared_in, shared_qa, shortcut, self.shortcut_rot, self.c, self.stream, rot_shared, self.shard, self.sign_fix.shared_w2);
        try self.write(self.w.ffn_connection.?, y.routed, y.shared);
    }
};

pub fn forward(m: *model.Model, r: *model.Request, embeddings: Arr) !Arr {
    return run(m, r, null, embeddings, null);
}

pub const Group = state.Group;

fn singleRows(reqs: []const *model.Request, buf: *[model.max_batch]Group, x_shape: []const c_int) ![]const Group {
    if (reqs.len == 0 or reqs.len > buf.len or x_shape.len != 2 or x_shape[0] != reqs.len) return error.InvalidMistral5Input;
    for (reqs, 0..) |req, i| buf[i] = .{ .req = req, .rows = 1 };
    return buf[0..reqs.len];
}

pub fn forwardBatch(m: *model.Model, reqs: []const *model.Request, embeddings: Arr) !Arr {
    var buf: [model.max_batch]Group = undefined;
    return forwardGroups(m, try singleRows(reqs, &buf, api.getShape(embeddings)), embeddings);
}

pub fn forwardGroups(m: *model.Model, groups: []const Group, embeddings: Arr) !Arr {
    if (groups.len == 0 or groups.len > model.max_batch) return error.InvalidMistral5Input;
    var total: usize = 0;
    for (groups) |g| {
        if (g.rows == 0 or g.rows > model.max_group_rows - total) return error.InvalidMistral5Input;
        total += g.rows;
    }
    try mlp.check(embeddings, .bfloat16, &.{ @intCast(total), @intCast(m.config.dim) });
    return run(m, groups[0].req, groups, embeddings, null);
}

/// A null sink specializes away the entire calibration path.
pub fn forwardCapture(m: *model.Model, r: *model.Request, embeddings: Arr, sink: anytype) !Arr {
    return run(m, r, null, embeddings, sink);
}

fn readoutStreams(streams: Arr, pending: *?wide.PendingWrite, final: wide.Read, max_forget: f32) !Arr {
    if (pending.*) |p| {
        pending.* = null;
        var owned = p;
        defer owned.deinit();
        if (wide.fused_write_read_enabled) {
            return wide.writeReadout(streams, owned, final, max_forget);
        }
        try wide.writeWithForget(streams, owned.update, owned.extra, owned.wr, owned.ret, max_forget);
    }
    return wide.wideResidualReadout(streams, final);
}

/// 2-microbatch GPU||RDMA ping-pong for wide single-request TP prefill (`T >= 256`).
/// Splits `[0..len_a)` and `[len_a..T)` across all blocks so every mixer (GDP & DSA),
/// dense FFN, and fused MoE AllReduce runs concurrently with the peer microbatch's GPU compute,
/// while preserving exact sequential GDP recurrence and causal DSA KV/index positions.
fn runTwoMicrobatch(m: *model.Model, r: *model.Request, embeddings: Arr, total_rows: usize) !Arr {
    if (m.stream) |st| st.beginForward();
    defer if (m.stream) |st| st.finishForward();

    const len_a = (total_rows / 2) & ~@as(usize, 31);
    const dim_c: c_int = @intCast(m.config.dim);
    const len_a_c: c_int = @intCast(len_a);
    const total_c: c_int = @intCast(total_rows);

    const streams_a, const streams_b = blk: {
        const x = try api.astype(embeddings, .float32);
        defer api.free(x);
        const x_a_view = try api.slice(x, &.{ 0, 0 }, &.{ len_a_c, dim_c }, &.{ 1, 1 });
        defer api.free(x_a_view);
        const x_b_view = try api.slice(x, &.{ len_a_c, 0 }, &.{ total_c, dim_c }, &.{ 1, 1 });
        defer api.free(x_b_view);
        const x_a = try api.contiguous(x_a_view);
        defer api.free(x_a);
        const x_b = try api.contiguous(x_b_view);
        defer api.free(x_b);
        const sa = try api.concat(&.{ x_a, x_a, x_a }, 1);
        errdefer api.free(sa);
        const sb = try api.concat(&.{ x_b, x_b, x_b }, 1);
        break :blk .{ sa, sb };
    };
    defer api.free(streams_a);
    defer api.free(streams_b);

    const pos_a = r.cache.pos;
    const pos_b = pos_a + len_a;
    var pending_a: ?wide.PendingWrite = null;
    defer if (pending_a) |*p| p.deinit();
    var pending_b: ?wide.PendingWrite = null;
    defer if (pending_b) |*p| p.deinit();
    var pend_ffn_a: ?PendingFfn = null;
    defer if (pend_ffn_a) |*p| p.deinit();
    var pend_ffn_b: ?PendingFfn = null;
    defer if (pend_ffn_b) |*p| p.deinit();

    var gdp_idx: usize = 0;
    var dsa_idx: usize = 0;
    for (m.config.layerSlice(), m.weights.blocks) |spec, *weights| {
        const cursor = if (spec.mixer == .gdp) &gdp_idx else &dsa_idx;
        const slot = cursor.*;

        var shortcut_a: Arr = api.none;
        defer api.free(shortcut_a);
        var shortcut_rot_a: Arr = api.none;
        defer api.free(shortcut_rot_a);
        var shortcut_b: Arr = api.none;
        defer api.free(shortcut_b);
        var shortcut_rot_b: Arr = api.none;
        defer api.free(shortcut_rot_b);

        // 1. Microbatch A: land prev FFN_A + run mixer A -> launch mix_ar_a.
        var mix_ar_a = blk: {
            var oa: Ops = .{ .s = m.s };
            defer oa.deinit();
            try landPendingFfn(&oa, streams_a, &pending_a, &pend_ffn_a, &m.config);
            var ba: Block = .{
                .o = &oa,
                .r = r,
                .c = &m.config,
                .stream = m.stream,
                .shard = m.shard,
                .sign_fix = m.tp_sign_fix,
                .streams = streams_a,
                .w = weights,
                .slot = slot,
                .pos_override = pos_a,
                .pending = &pending_a,
            };
            if (spec.ffn == .moe) {
                shortcut_a = try Ops.share(try ba.readShortcut());
                if (ba.shortcut_rot) |sr| shortcut_rot_a = try Ops.share(sr);
            }
            const mix_a = try ba.mixLocal(false);
            break :blk try Flight.start(m.s, mix_a);
        };
        errdefer mix_ar_a.deinit();

        // 2. Microbatch B: land prev FFN_B + run mixer B (overlaps with mix_ar_a) -> launch mix_ar_b.
        var mix_ar_b = blk: {
            var ob: Ops = .{ .s = m.s };
            defer ob.deinit();
            try landPendingFfn(&ob, streams_b, &pending_b, &pend_ffn_b, &m.config);
            var bb: Block = .{
                .o = &ob,
                .r = r,
                .c = &m.config,
                .stream = m.stream,
                .shard = m.shard,
                .sign_fix = m.tp_sign_fix,
                .streams = streams_b,
                .w = weights,
                .slot = slot,
                .pos_override = pos_b,
                .pending = &pending_b,
            };
            if (spec.ffn == .moe) {
                shortcut_b = try Ops.share(try bb.readShortcut());
                if (bb.shortcut_rot) |sr| shortcut_rot_b = try Ops.share(sr);
            }
            const mix_b = try bb.mixLocal(false);
            break :blk try Flight.start(m.s, mix_b);
        };
        errdefer mix_ar_b.deinit();

        // 3. Microbatch A: land mix_ar_a + run FFN_A (overlaps with mix_ar_b) -> launch pend_ffn_a.
        {
            var ofa: Ops = .{ .s = m.s };
            defer ofa.deinit();
            const y_attn_a = try mix_ar_a.land(&ofa);
            var ba: Block = .{
                .o = &ofa,
                .r = r,
                .c = &m.config,
                .stream = m.stream,
                .shard = m.shard,
                .sign_fix = m.tp_sign_fix,
                .streams = streams_a,
                .w = weights,
                .slot = slot,
                .pending = &pending_a,
            };
            try ba.write(weights.attention_connection, y_attn_a, null);
            switch (spec.ffn) {
                .none => {},
                .dense => {
                    const dp = try ba.denseLocal();
                    pend_ffn_a = .{ .flight = try Flight.start(m.s, dp), .ffn_conn = weights.ffn_connection.? };
                },
                .moe => {
                    const mp = try ba.moeLocalPartial(shortcut_a, if (shortcut_rot_a.ctx != null) shortcut_rot_a else null);
                    const mw = try Ops.share(mp.weights);
                    errdefer api.free(mw);
                    pend_ffn_a = .{
                        .flight = try Flight.start(m.s, mp.packed_ar),
                        .ffn_conn = weights.ffn_connection.?,
                        .moe_w = weights.ffn.moe,
                        .moe_weights = mw,
                        .rot_up = mp.rot_up,
                    };
                },
            }
        }

        // 4. Microbatch B: land mix_ar_b + run FFN_B (overlaps with pend_ffn_a) -> launch pend_ffn_b.
        {
            var ofb: Ops = .{ .s = m.s };
            defer ofb.deinit();
            const y_attn_b = try mix_ar_b.land(&ofb);
            var bb: Block = .{
                .o = &ofb,
                .r = r,
                .c = &m.config,
                .stream = m.stream,
                .shard = m.shard,
                .sign_fix = m.tp_sign_fix,
                .streams = streams_b,
                .w = weights,
                .slot = slot,
                .pending = &pending_b,
            };
            try bb.write(weights.attention_connection, y_attn_b, null);
            switch (spec.ffn) {
                .none => {},
                .dense => {
                    const dp = try bb.denseLocal();
                    pend_ffn_b = .{ .flight = try Flight.start(m.s, dp), .ffn_conn = weights.ffn_connection.? };
                },
                .moe => {
                    const mp = try bb.moeLocalPartial(shortcut_b, if (shortcut_rot_b.ctx != null) shortcut_rot_b else null);
                    const mw = try Ops.share(mp.weights);
                    errdefer api.free(mw);
                    pend_ffn_b = .{
                        .flight = try Flight.start(m.s, mp.packed_ar),
                        .ffn_conn = weights.ffn_connection.?,
                        .moe_w = weights.ffn.moe,
                        .moe_weights = mw,
                        .rot_up = mp.rot_up,
                    };
                },
            }
        }

        cursor.* += 1;
        if (total_rows >= 64 and !core.planActive()) {
            api.engine.trimFreeAbove(api.engine.offledgerPoolKeepBytes());
        }
    }

    // Drain any final in-flight FFN collectives before readout.
    if (pend_ffn_a != null) {
        var oa: Ops = .{ .s = m.s };
        defer oa.deinit();
        try landPendingFfn(&oa, streams_a, &pending_a, &pend_ffn_a, &m.config);
    }
    if (pend_ffn_b != null) {
        var ob: Ops = .{ .s = m.s };
        defer ob.deinit();
        try landPendingFfn(&ob, streams_b, &pending_b, &pend_ffn_b, &m.config);
    }

    const final: wide.Read = .{ .logits = m.weights.read_logit, .weight = m.weights.norm, .eps = m.config.norm_eps };
    const out_a = try readoutStreams(streams_a, &pending_a, final, m.config.wide_res.max_forget);
    defer api.free(out_a);
    const out_b = try readoutStreams(streams_b, &pending_b, final, m.config.wide_res.max_forget);
    defer api.free(out_b);
    tp.logOverlapStats(total_rows);
    return api.concat(&.{ out_a, out_b }, 0);
}

fn run(m: *model.Model, r: *model.Request, groups: ?[]const Group, embeddings: Arr, sink: anytype) !Arr {
    const total_rows: usize = @intCast(api.getShape(embeddings)[0]);
    const is_single_req = groups == null or groups.?.len == 1;
    if (@TypeOf(sink) == @TypeOf(null) and is_single_req and r.offload_rt == null and r.verify == null and
        tp.on() and m.shard.isActive() and total_rows >= 256)
    {
        return runTwoMicrobatch(m, r, embeddings, total_rows);
    }
    if (m.stream) |st| st.beginForward();
    defer if (m.stream) |st| st.finishForward();
    const streams = blk: {
        const x = try api.astype(embeddings, .float32);
        defer api.free(x);
        break :blk try api.concat(&.{ x, x, x }, 1);
    };
    defer api.free(streams);
    var pending: ?wide.PendingWrite = null;
    defer if (pending) |*p| p.deinit();
    var gdp_idx: usize = 0;
    var dsa_idx: usize = 0;
    const trim_between_layers = total_rows >= 64 and !core.planActive();
    const keep_cap = if (trim_between_layers) api.engine.offledgerPoolKeepBytes() else 0;
    for (m.config.layerSlice(), m.weights.blocks) |spec, *weights| {
        {
            var o: Ops = .{ .s = m.s };
            defer o.deinit();
            const cursor = if (spec.mixer == .gdp) &gdp_idx else &dsa_idx;
            var b: Block = .{ .o = &o, .r = r, .batch = groups, .c = &m.config, .stream = m.stream, .shard = m.shard, .sign_fix = m.tp_sign_fix, .streams = streams, .w = weights, .slot = cursor.*, .pending = &pending };
            try block(&b, spec.ffn, sink);
            cursor.* += 1;
        }
        // Non-blocking: evict completed giant one-shot buffers (e.g. per-layer ragged PAIR1 up
        // tensors across differing max_h size classes) while keeping reusable classes warm.
        if (trim_between_layers) api.engine.trimFreeAbove(keep_cap);
    }
    const final: wide.Read = .{ .logits = m.weights.read_logit, .weight = m.weights.norm, .eps = m.config.norm_eps };
    const out = try readoutStreams(streams, &pending, final, m.config.wide_res.max_forget);
    if (tp.on() and total_rows >= 64) tp.logOverlapStats(total_rows);
    return out;
}

const gdp = @import("mistral5_gdp.zig");

fn gdpParams(w: W.GdpW) gdp.Params {
    return .{ .conv = w.conv, .a_log = w.A_log, .dt_bias = w.dt_bias, .o_norm = w.o_norm };
}

fn rowViews(o: *Ops, arrays: anytype, start: usize, end: usize) !@TypeOf(arrays) {
    var views: @TypeOf(arrays) = undefined;
    for (arrays, &views) |a, *v| v.* = try o.own(try model.rows(a, start, end));
    return views;
}

fn gdpBatch(o: *Ops, groups: []const Group, slot: usize, x: Arr, w: W.GdpW, c: *const cfg.Config, rotated: bool, sign_fix_wo: Arr, do_tp_sum: bool) !Arr {
    const packed_in = if (w.in_proj) |proj| try linearMaybeRotated(o, x, proj, rotated) else null;
    const parts = if (packed_in == null) try projections(o, x, 6, .{ w.wq, w.wk, w.wv, w.wo_gate, w.w_decay, w.w_beta }) else undefined;
    return gdpBatchProjected(o, groups, slot, packed_in, parts, w, c, sign_fix_wo, do_tp_sum);
}

fn gdpBatchProjected(o: *Ops, groups: []const Group, slot: usize, packed_in: ?Arr, parts: [6]Arr, w: W.GdpW, c: *const cfg.Config, sign_fix_wo: Arr, do_tp_sum: bool) !Arr {
    var ys: [model.max_batch]Arr = undefined;
    var n_ys: usize = 0;
    var off: usize = 0;
    const params = gdpParams(w);
    const opts: gdp.Options = .{ .eps = c.norm_eps, .lower_bound = c.gdp.lower_bound };
    var i: usize = 0;
    while (i < groups.len) {
        if (groups[i].rows == 1 and groups[i].req.verify == null) {
            var j = i + 1;
            while (j < groups.len and groups[j].rows == 1 and groups[j].req.verify == null) : (j += 1) {}
            const run_len = j - i;
            if (run_len >= 2) {
                var tmp: Ops = .{ .s = o.s };
                defer tmp.deinit();
                var caches: [model.max_batch]*gdp.Cache = undefined;
                for (groups[i..j], 0..) |g, k| caches[k] = &g.req.cache.gdpSlice()[slot];
                const end = off + run_len;
                ys[n_ys] = if (packed_in) |p|
                    try o.own(try gdp.applyPackedBatch(caches[0..run_len], try tmp.own(try model.rows(p, off, end)), params, opts))
                else blk: {
                    const v = try rowViews(&tmp, parts, off, end);
                    break :blk try o.own(try gdp.applySeparateBatch(caches[0..run_len], v[0], v[1], v[2], v[3], v[4], v[5], params, opts));
                };
                n_ys += 1;
                off = end;
                i = j;
                continue;
            }
        }
        if (groups[i].req.verify != null) {
            const slot_rows = groups[i].rows;
            var j = i + 1;
            while (j < groups.len and groups[j].req.verify != null and groups[j].rows == slot_rows) : (j += 1) {}
            const run_len = j - i;
            if (run_len >= 2) {
                const trace = @import("mistral5_gdp_trace.zig");
                var tmp: Ops = .{ .s = o.s };
                defer tmp.deinit();
                var caches: [model.max_batch]*gdp.Cache = undefined;
                var holds: [model.max_batch]trace.Replay = @splat(.{});
                var hist_seqs: [model.max_batch]Arr = @splat(api.none);
                var transferred = false;
                defer if (!transferred) {
                    for (holds[0..run_len]) |*h| h.deinit();
                    for (hist_seqs[0..run_len]) |hs| api.free(hs);
                };
                for (groups[i..j], 0..) |g, k| {
                    const v = &g.req.verify.?;
                    v.clearSlot(slot);
                    v.gdp_count = @max(v.gdp_count, @as(u16, @intCast(slot + 1)));
                    caches[k] = &g.req.cache.gdpSlice()[slot];
                }
                const end = off + run_len * slot_rows;
                const rows_c: c_int = @intCast(slot_rows);
                ys[n_ys] = if (packed_in) |p|
                    try o.own(try trace.applyPackedTraceBatch(caches[0..run_len], try tmp.own(try model.rows(p, off, end)), rows_c, params, opts, holds[0..run_len], hist_seqs[0..run_len]))
                else blk: {
                    const views = try rowViews(&tmp, parts, off, end);
                    break :blk try o.own(try trace.applySeparateTraceBatch(caches[0..run_len], rows_c, views[0], views[1], views[2], views[3], views[4], views[5], params, opts, holds[0..run_len], hist_seqs[0..run_len]));
                };
                for (groups[i..j], 0..) |g, k| {
                    const v = &g.req.verify.?;
                    v.gdp_state_seq[slot] = holds[k];
                    v.gdp_hist_seq[slot] = hist_seqs[k];
                }
                transferred = true;
                n_ys += 1;
                off = end;
                i = j;
                continue;
            }
        }
        const g = groups[i];
        var tmp: Ops = .{ .s = o.s };
        defer tmp.deinit();
        const end = off + g.rows;
        const joined = if (packed_in) |a| try tmp.own(try model.rows(a, off, end)) else null;
        const views = if (joined == null) try rowViews(&tmp, parts, off, end) else undefined;
        ys[n_ys] = try o.own(try applyGdp(g.req, slot, w, c, joined, views));
        n_ys += 1;
        off = end;
        i += 1;
    }
    const y = if (n_ys == 1) ys[0] else try o.own(try api.concat(ys[0..n_ys], 0));
    var out = try linear(o, try applySignFix(o, y, w.wo, sign_fix_wo), w.wo);
    if (do_tp_sum and tp.on()) out = try tp.sum(o, out);
    return out;
}

fn gdpForward(o: *Ops, req: *model.Request, slot: usize, x: Arr, w: W.GdpW, c: *const cfg.Config, rotated: bool, sign_fix_wo: Arr, do_tp_sum: bool) !Arr {
    const packed_in = if (w.in_proj) |proj| try linearMaybeRotated(o, x, proj, rotated) else null;
    const parts = if (packed_in == null) try projections(o, x, 6, .{ w.wq, w.wk, w.wv, w.wo_gate, w.w_decay, w.w_beta }) else undefined;
    const y = try o.own(try applyGdp(req, slot, w, c, packed_in, parts));
    var out = try linear(o, try applySignFix(o, y, w.wo, sign_fix_wo), w.wo);
    if (do_tp_sum and tp.on()) out = try tp.sum(o, out);
    return out;
}

fn applyGdp(req: *model.Request, slot: usize, w: W.GdpW, c: *const cfg.Config, packed_in: ?Arr, a: [6]Arr) !Arr {
    const cache = &req.cache.gdpSlice()[slot];
    const params = gdpParams(w);
    const opts: gdp.Options = .{ .eps = c.norm_eps, .lower_bound = c.gdp.lower_bound };
    const trace = @import("mistral5_gdp_trace.zig");
    if (req.verify) |*v| {
        v.clearSlot(slot);
        v.gdp_count = @max(v.gdp_count, @as(u16, @intCast(slot + 1)));
        if (packed_in) |p| return trace.applyPackedTrace(cache, p, params, opts, &v.gdp_state_seq[slot], &v.gdp_hist_seq[slot]);
        return trace.applySeparateTrace(cache, a[0], a[1], a[2], a[3], a[4], a[5], params, opts, &v.gdp_state_seq[slot], &v.gdp_hist_seq[slot]);
    }
    if (packed_in) |p| return gdp.applyPacked(cache, p, params, opts);
    return gdp.applySeparate(cache, a[0], a[1], a[2], a[3], a[4], a[5], params, opts);
}

fn idxWeights(w: W.DsaW) @import("mistral5_index.zig").Weights {
    const i = w.indexer;
    return .{
        .q_input_norm = .{ .w = i.q_input_norm, .bias = i.q_input_norm_bias },
        .k_norm = .{ .w = i.k_norm, .bias = i.k_norm_bias },
        .wk = i.wk.weight,
        .weights_proj = i.weights_proj.weight,
        .wq_b = i.wq_b,
    };
}

fn indexPicks(o: *Ops, x: Arr, w: W.DsaW, index: Arr, p: c_int, dsa_cfg: cfg.DsaConfig) !?Arr {
    return @import("mistral5_index.zig").forwardWithEps(o.s, x, idxWeights(w), index, p, dsa_cfg.norm_eps);
}

fn projectQkv(o: *Ops, x: Arr, x_rot: ?Arr, w: W.DsaW) ![3]Arr {
    return if (w.qkv_proj) |proj| blk: {
        const joined = if (x_rot) |xr|
            try fast6.linearRotated(o.s, xr, proj.weight, proj.scales)
        else
            try fast6.linear(o.s, x, proj.weight, proj.scales);
        defer api.free(joined);
        if (o.values.len - o.count < 3) return error.GraphTooLarge;
        const split = try mlp.splitQkv(joined);
        for (split) |a| _ = try o.own(a);
        break :blk split;
    } else try projections(o, x, 3, .{ w.wq, w.wk, w.wv });
}

pub fn attentionBatch(o: *Ops, reqs: []const *model.Request, slot: usize, x: Arr, w: W.DsaW, dsa_cfg: cfg.DsaConfig) !Arr {
    var buf: [model.max_batch]Group = undefined;
    return attentionGroupsImpl(o, try singleRows(reqs, &buf, api.getShape(x)), slot, x, null, w, dsa_cfg, api.none, false);
}

fn attentionGroupsImpl(o: *Ops, groups: []const Group, slot: usize, x: Arr, x_rot: ?Arr, w: W.DsaW, dsa_cfg: cfg.DsaConfig, sign_fix_wo: Arr, tp_attn: bool) !Arr {
    const idx_mod = @import("mistral5_index.zig");
    const attn_mod = @import("mistral5_attn.zig");
    const offload = @import("mistral5_offload.zig");
    var any_offload = false;
    for (groups) |g| {
        if (g.req.offload_rt != null) {
            any_offload = true;
            break;
        }
    }
    var need_scores = false;
    for (groups) |g| {
        if (g.req.cache.pos + g.rows > idx_mod.topk) {
            need_scores = true;
            break;
        }
    }
    if (any_offload) {
        var proj = try idx_mod.projectBatch(o.s, x, idxWeights(w), dsa_cfg.norm_eps, need_scores);
        defer proj.deinit();
        var qkv_opt: ?[3]Arr = null;
        var out: Arr = api.none;
        var base_off: usize = 0;
        var sub_start: usize = 0;
        while (sub_start < groups.len) {
            // Chunk to `W_INFLIGHT` so a batch > 32 groups never exhausts the ring window slots.
            const sub_end = @min(sub_start + offload.W_INFLIGHT, groups.len);
            const sub = groups[sub_start..sub_end];
            const defer_unpin = sub.len > 1;
            var picks_arr: [offload.W_INFLIGHT]?Arr = @splat(null);
            defer for (picks_arr[0..sub.len]) |p| if (p) |ids| api.free(ids);
            var preps: [offload.W_INFLIGHT]offload.PreparedAttn = @splat(.{});
            defer for (preps[0..sub.len]) |*pr| pr.deinit();
            var batch_rt: ?*offload.Runtime = null;
            defer if (batch_rt) |rt| rt.releaseBatchWindows(preps[0..sub.len]);

            var off: usize = base_off;
            for (sub, 0..) |g, i| {
                const r = g.req;
                const cache = &r.cache.dsaSlice()[slot];
                const p: c_int = @intCast(r.cache.pos);
                picks_arr[i] = try idx_mod.selectFromBatch(o.s, &proj, @intCast(off), @intCast(g.rows), cache.index, p, .shared);
                if (r.offload_rt) |raw_rt| {
                    const rt = asOffload(raw_rt);
                    if (batch_rt == null) batch_rt = rt;
                    const req_slot = r.offload_slot orelse return error.InvalidSlot;
                    const is_verify = r.verify != null;
                    const is_prefill = g.rows > 1 and !is_verify;
                    preps[i] = try rt.prepareAttentionDeferred(req_slot, @intCast(slot), r.cache.pos, g.rows, picks_arr[i], is_prefill, is_verify, defer_unpin);
                }
                off += g.rows;
            }
            if (qkv_opt == null) {
                qkv_opt = try projectQkv(o, x, x_rot, w);
                out = try o.own(api.core_mod.handle(try api.core_mod.fresh(.bfloat16, api.getShape(qkv_opt.?[0]))));
            }
            const qkv = qkv_opt.?;
            off = base_off;
            for (sub, 0..) |g, i| {
                const r = g.req;
                const end = off + g.rows;
                var tmp: Ops = .{ .s = o.s };
                defer tmp.deinit();
                const a = try rowViews(&tmp, qkv, off, end);
                if (r.offload_rt) |raw_rt| {
                    const rt = asOffload(raw_rt);
                    const is_verify = r.verify != null;
                    const is_prefill = g.rows > 1 and !is_verify;
                    const dst = try tmp.own(try model.rows(out, off, end));
                    api.free(try rt.finishAttention(&preps[i], a[0], a[1], a[2], picks_arr[i], dst, is_prefill, is_verify));
                } else {
                    const cache = &r.cache.dsaSlice()[slot];
                    try attn_mod.attentionInto(a[0], a[1], a[2], cache.kv, @intCast(r.cache.pos), picks_arr[i], out, @intCast(off));
                }
                off = end;
            }
            base_off = off;
            sub_start = sub_end;
        }
        var res = try linear(o, try applySignFix(o, out, w.wo, sign_fix_wo), w.wo);
        if (tp_attn and tp.on()) res = try tp.sum(o, res);
        return res;
    }

    const qkv = try projectQkv(o, x, x_rot, w);
    var proj = try idx_mod.projectBatch(o.s, x, idxWeights(w), dsa_cfg.norm_eps, need_scores);
    defer proj.deinit();
    const out = try o.own(api.core_mod.handle(try api.core_mod.fresh(.bfloat16, api.getShape(qkv[0]))));
    var base_off: usize = 0;
    var base_g: usize = 0;
    while (base_g < groups.len) {
        const end_g = @min(base_g + attn_mod.batch_wave, groups.len);
        const sub = groups[base_g..end_g];
        if (sub.len == 1) {
            const g = sub[0];
            const r = g.req;
            const end = base_off + g.rows;
            var tmp: Ops = .{ .s = o.s };
            defer tmp.deinit();
            const cache = &r.cache.dsaSlice()[slot];
            const p: c_int = @intCast(r.cache.pos);
            const load: idx_mod.TopkLoad = if (groups.len <= attn_mod.batch_wave) .solo else .shared;
            const picks = try idx_mod.selectFromBatch(o.s, &proj, @intCast(base_off), @intCast(g.rows), cache.index, p, load);
            defer if (picks) |ids| api.free(ids);
            const a = try rowViews(&tmp, qkv, base_off, end);
            try attn_mod.attentionInto(a[0], a[1], a[2], cache.kv, p, picks, out, @intCast(base_off));
            base_off = end;
            base_g = end_g;
            continue;
        }
        var idx_caches: [attn_mod.batch_wave]Arr = undefined;
        var kv_caches: [attn_mod.batch_wave]Arr = undefined;
        var positions: [attn_mod.batch_wave]c_int = undefined;
        var row_counts: [attn_mod.batch_wave]c_int = undefined;
        var sub_rows: usize = 0;
        var row_bytes: c_int = 0;
        var uniform_kv = true;
        for (sub, 0..) |g, s| {
            const cache = &g.req.cache.dsaSlice()[slot];
            idx_caches[s] = cache.index;
            kv_caches[s] = cache.kv;
            positions[s] = @intCast(g.req.cache.pos);
            row_counts[s] = @intCast(g.rows);
            sub_rows += g.rows;
            const c_shape = api.getShape(cache.kv);
            if (c_shape.len != 2 or (c_shape[1] != attn_mod.fp8_row_bytes and c_shape[1] != attn_mod.bf16_row_bytes)) {
                uniform_kv = false;
            } else if (s == 0) {
                row_bytes = c_shape[1];
            } else if (c_shape[1] != row_bytes) {
                uniform_kv = false;
            }
        }
        if (!uniform_kv) {
            var off = base_off;
            for (sub) |g| {
                const r = g.req;
                const end = off + g.rows;
                var tmp: Ops = .{ .s = o.s };
                defer tmp.deinit();
                const cache = &r.cache.dsaSlice()[slot];
                const p: c_int = @intCast(r.cache.pos);
                const picks = try idx_mod.selectFromBatch(o.s, &proj, @intCast(off), @intCast(g.rows), cache.index, p, .shared);
                defer if (picks) |ids| api.free(ids);
                const a = try rowViews(&tmp, qkv, off, end);
                try attn_mod.attentionInto(a[0], a[1], a[2], cache.kv, p, picks, out, @intCast(off));
                off = end;
            }
            base_off = off;
            base_g = end_g;
            continue;
        }
        const meta_buf = try std.heap.c_allocator.alloc(i32, sub_rows * 2);
        defer std.heap.c_allocator.free(meta_buf);
        var mr: usize = 0;
        for (sub, 0..) |g, s| {
            const p0 = positions[s];
            for (0..g.rows) |lt| {
                meta_buf[mr * 2 + 0] = @intCast(s);
                meta_buf[mr * 2 + 1] = p0 + @as(c_int, @intCast(lt));
                mr += 1;
            }
        }
        const kv_meta = try api.newData(meta_buf.ptr, &.{@intCast(sub_rows * 2)}, .int32);
        defer api.free(kv_meta);
        var picks_arr: [attn_mod.batch_wave]?Arr = @splat(null);
        defer for (picks_arr[0..sub.len]) |p| if (p) |ids| api.free(ids);
        const wave_load: idx_mod.TopkLoad = if (groups.len <= attn_mod.batch_wave) .solo else .shared;
        try idx_mod.selectWave(o.s, &proj, @intCast(base_off), idx_caches[0..sub.len], positions[0..sub.len], row_counts[0..sub.len], kv_meta, picks_arr[0..sub.len], wave_load);
        var tmp: Ops = .{ .s = o.s };
        defer tmp.deinit();
        const a = try rowViews(&tmp, qkv, base_off, base_off + sub_rows);
        try attn_mod.attentionWave(a[0], a[1], a[2], kv_caches[0..sub.len], positions[0..sub.len], row_counts[0..sub.len], picks_arr[0..sub.len], kv_meta, out, @intCast(base_off));
        base_off += sub_rows;
        base_g = end_g;
    }
    var res = try linear(o, try applySignFix(o, out, w.wo, sign_fix_wo), w.wo);
    if (tp_attn and tp.on()) res = try tp.sum(o, res);
    return res;
}

pub fn attention(o: *Ops, req: *model.Request, slot: usize, pos: usize, x: Arr, w: W.DsaW, dsa_cfg: cfg.DsaConfig) !Arr {
    return attentionImpl(o, req, slot, pos, x, null, w, dsa_cfg, api.none, false);
}

fn attentionImpl(o: *Ops, req: *model.Request, slot: usize, pos: usize, x: Arr, x_rot: ?Arr, w: W.DsaW, dsa_cfg: cfg.DsaConfig, sign_fix_wo: Arr, tp_attn: bool) !Arr {
    const p: c_int = @intCast(pos);
    const cache = &req.cache.dsaSlice()[slot];
    const picks = try indexPicks(o, x, w, cache.index, p, dsa_cfg);
    defer if (picks) |ids| api.free(ids);
    if (req.offload_rt) |raw_rt| {
        const rt = asOffload(raw_rt);
        const req_slot = req.offload_slot orelse return error.InvalidSlot;
        const n_rows: usize = @intCast(api.getShape(x)[0]);
        const is_verify = req.verify != null;
        const is_prefill = n_rows > 1 and !is_verify;
        var prep = try rt.prepareAttention(req_slot, @intCast(slot), pos, n_rows, picks, is_prefill, is_verify);
        defer prep.deinit();
        const qkv = try projectQkv(o, x, x_rot, w);
        const y = try o.own(try rt.finishAttention(&prep, qkv[0], qkv[1], qkv[2], picks, api.none, is_prefill, is_verify));
        var res = try linear(o, try applySignFix(o, y, w.wo, sign_fix_wo), w.wo);
        if (tp_attn and tp.on()) res = try tp.sum(o, res);
        return res;
    }
    const qkv = try projectQkv(o, x, x_rot, w);
    const y = try o.own(try @import("mistral5_attn.zig").attention(qkv[0], qkv[1], qkv[2], cache.kv, p, picks));
    var res = try linear(o, try applySignFix(o, y, w.wo, sign_fix_wo), w.wo);
    if (tp_attn and tp.on()) res = try tp.sum(o, res);
    return res;
}

const moe_mod = @import("mistral5_moe.zig");

pub fn experts(o: *Ops, w: W.LatentMoeW, shared: Arr, shortcut: Arr, c: *const cfg.Config, stream: ?*stream_mod.StreamEngine) !moe_mod.Result {
    return expertsRotated(o, w, shared, shortcut, c, stream, false);
}

pub fn expertsRotated(o: *Ops, w: W.LatentMoeW, shared: Arr, shortcut: Arr, c: *const cfg.Config, stream: ?*stream_mod.StreamEngine, shared_rotated: bool) !moe_mod.Result {
    return expertsImpl(null, o, w, shared, null, shortcut, null, c, stream, shared_rotated, null, api.none);
}

/// Trunk `Block.moe` passes distinct `shared` and `shortcut` tensors across `mix()`
/// (and Nano normalizes its shortcut separately), so it must not share inputs.
/// Flash MTP passes `routed == shared`, letting `projections` deduplicate
/// `rotateA16Rows`/`quantizeRowsG1` across `routed_expert_down_proj` and
/// `shared_experts.w1` when both use unrotated `.fast6_g1` or `.fast8`.
fn canShareExpertInput(
    shared: Arr,
    has_shared_qa: bool,
    shared_rotated: bool,
    shortcut: Arr,
    down: W.DenseLin,
    up: W.DenseLin,
) bool {
    if (has_shared_qa or shared_rotated) return false;
    if (shared.ctx == null or shared.ctx != shortcut.ctx) return false;
    return down.mode == up.mode and (down.mode == .fast6_g1 or down.mode == .fast8);
}

fn expertsImpl(
    sink: anytype,
    o: *Ops,
    w: W.LatentMoeW,
    shared: Arr,
    shared_qa: ?fast6.QuantizedActivation,
    shortcut: Arr,
    shortcut_rot: ?Arr,
    c: *const cfg.Config,
    stream: ?*stream_mod.StreamEngine,
    shared_rotated: bool,
    tp_shard: ?tp_m5.ShardInfo,
    sign_fix_shared_w2: Arr,
) !moe_mod.Result {
    const route_opts: moe_mod.RouteOpts = .{
        .bias_on_score = c.moe.bias_on_score,
        .routed_scale = c.moe.routed_scale,
        .top_k = c.moe.top_k,
        .clamp_scale = c.clamp_scale,
    };
    const t_rows = api.getShape(shortcut)[0];
    const n_exp = api.getShape(w.gate.weight)[0];
    const tp_moe = @TypeOf(sink) == @TypeOf(null) and tp_shard != null and tp_shard.?.isActive() and tp.on();
    const eff_route_opts: moe_mod.RouteOpts = if (tp_moe) .{
        .bias_on_score = route_opts.bias_on_score,
        .routed_scale = route_opts.routed_scale,
        .top_k = route_opts.top_k,
        .clamp_scale = route_opts.clamp_scale,
        .expert_lo = tp_shard.?.expert_lo,
        .expert_hi = tp_shard.?.expert_hi,
    } else route_opts;
    const fuse_router = @TypeOf(sink) == @TypeOf(null) and (w.bank != .streamed or tp_moe) and
        t_rows >= 2 and t_rows <= 4 and moe_mod.gateRouterFits(t_rows, n_exp);
    const logits: Arr = if (fuse_router) api.none else try o.own(try moe_mod.gateLogits(shortcut, w.gate.weight));
    const fused_routes: ?[2]Arr = if (fuse_router) try moe_mod.gateLogitsRouter(shortcut, w.gate.weight, w.router_biases, eff_route_opts) else null;
    defer if (fused_routes) |r| {
        api.free(r[0]);
        api.free(r[1]);
    };
    const share_input = shortcut_rot == null and canShareExpertInput(shared, shared_qa != null, shared_rotated, shortcut, w.routed_expert_down_proj, w.shared_experts.w1);
    const shared_proj = if (share_input) try projections(o, shortcut, 2, .{ w.routed_expert_down_proj, w.shared_experts.w1 }) else undefined;
    const latent = if (share_input)
        shared_proj[0]
    else if (shortcut_rot) |sr|
        try linearMaybeRotated(o, sr, w.routed_expert_down_proj, true)
    else
        try linear(o, shortcut, w.routed_expert_down_proj);
    const up = if (share_input)
        shared_proj[1]
    else if (shared_qa) |qa|
        try linearPreQuant(o, qa, w.shared_experts.w1)
    else
        try linearMaybeRotated(o, shared, w.shared_experts.w1, shared_rotated);
    const need_fix = needsSignFix(w.shared_experts.w2, sign_fix_shared_w2);
    const shared_partial = if (!need_fix and canFuseQuant(up, w.shared_experts.w2)) blk: {
        const qa = try mlp.activateScaledQuantized(up, c.clamp_scale);
        defer qa.deinit();
        break :blk try linearPreQuant(o, qa, w.shared_experts.w2);
    } else blk: {
        const rot_w2 = !need_fix and canFuseRotate(up, w.shared_experts.w2);
        const act = try self_act(o, up, c.clamp_scale, rot_w2);
        const fixed_act = if (need_fix) try o.binary(.mul, act, sign_fix_shared_w2) else act;
        break :blk try linearMaybeRotated(o, fixed_act, w.shared_experts.w2, rot_w2);
    };
    const rot_up = w.bank != .streamed and canFuseRotate(latent, w.routed_expert_up_proj);

    if (tp_moe) {
        const sh = tp_shard.?;
        const local_routes = if (fused_routes) |r| r else blk: {
            const rr = try moe_mod.router(logits, w.router_biases, eff_route_opts);
            const r0 = blk0: {
                errdefer api.free(rr[1]);
                break :blk0 try o.own(rr[0]);
            };
            break :blk .{ r0, try o.own(rr[1]) };
        };
        const local_latent_f32 = try o.own(switch (w.bank) {
            .streamed => |moe_idx| try (stream orelse return error.MissingExpertStream).routedLatentPartial(moe_idx, latent, local_routes[0], local_routes[1], c.clamp_scale),
            .dense, .ragged, .pair1 => try moe_mod.routedLatentPartialFromRoutes(latent, local_routes, @intCast(sh.local_num_experts), w.bank, eff_route_opts),
        });
        // Fused single AllReduce: [T, dim] shared partial || [T, latent_dim] routed partial in BF16.
        // On Nano (3072 + 768 = 3840 BF16): 7,680 B at T=1 (Bucket 0) and exact 61,440 B at T=8 (Bucket 1).
        const local_latent_bf16 = try o.cast(local_latent_f32, .bfloat16);
        const packed_ar = try o.concat(&.{ shared_partial, local_latent_bf16 }, 1);
        const summed = try tp.sum(o, packed_ar);
        const dim_c: c_int = @intCast(c.dim);
        const lat_c: c_int = @intCast(c.moe.latent_dim);
        const shared_out = try o.contiguous(try o.slice(summed, 1, 0, dim_c));
        const latent_sum_bf16 = try o.contiguous(try o.slice(summed, 1, dim_c, dim_c + lat_c));
        const latent_sum_f32 = try o.cast(latent_sum_bf16, .float32);
        const y = try o.own(try moe_mod.mixNormRotated(latent_sum_f32, local_routes[1], w.routed_expert_norm, c.norm_eps, lat_c, 0, rot_up));
        return .{
            .routed = try linearMaybeRotated(o, y, w.routed_expert_up_proj, rot_up),
            .shared = shared_out,
        };
    }

    const y = try o.own(if (@TypeOf(sink) != @TypeOf(null))
        try sink.routed(latent, logits, w, c.norm_eps, route_opts, rot_up)
    else if (fused_routes) |routes|
        try moe_mod.routedLatentFromRoutes(latent, routes, n_exp, w.bank, w.routed_expert_norm, c.norm_eps, route_opts, rot_up)
    else switch (w.bank) {
        .streamed => |moe_idx| try (stream orelse return error.MissingExpertStream).routedLatent(moe_idx, latent, logits, w.router_biases, w.routed_expert_norm, c.norm_eps, route_opts),
        .dense, .ragged, .pair1 => try moe_mod.routedLatentRotated(latent, logits, w.router_biases, w.bank, w.routed_expert_norm, c.norm_eps, route_opts, rot_up),
    });
    return .{
        .routed = try linearMaybeRotated(o, y, w.routed_expert_up_proj, rot_up),
        .shared = shared_partial,
    };
}

fn self_act(o: *Ops, up: Arr, clamp_scale: f32, rot: bool) !Arr {
    return o.own(try mlp.activateScaledRotated(up, clamp_scale, rot));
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
        fn moe(self: *@This(), shortcut: u32, _: @TypeOf(null)) !void {
            self.x = 10 * shortcut + self.x;
        }
        fn dense(self: *@This()) !void {
            self.x *= 2;
        }
    };
    var p: Probe = .{};
    try block(&p, .moe, null);
    try std.testing.expectEqual(37, p.x);
    try block(&p, .none, null);
    try std.testing.expectEqual(41, p.x);
    try block(&p, .dense, null);
    try std.testing.expectEqual(90, p.x);
}

test "mistral5 single-row requests must cover the joined attention output" {
    var buf: [model.max_batch]Group = undefined;
    var req: model.Request = undefined;
    try expectError(error.InvalidMistral5Input, singleRows(&.{&req}, &buf, &.{ 2, 128 }));
    try std.testing.expectEqual(1, (try singleRows(&.{&req}, &buf, &.{ 1, 128 })).len);
}

test "mistral5 canShareExpertInput requires identical unrotated quantized-mode input" {
    var dummy_a: u8 = 0;
    var dummy_b: u8 = 0;
    const a: Arr = .{ .ctx = &dummy_a };
    const b: Arr = .{ .ctx = &dummy_b };
    const f6: W.DenseLin = .{ .weight = api.none, .mode = .fast6_g1 };
    const f8: W.DenseLin = .{ .weight = api.none, .mode = .fast8 };
    const bf: W.DenseLin = .{ .weight = api.none, .mode = .bf16 };
    const mx: W.DenseLin = .{ .weight = api.none, .mode = .mxfp8 };
    try std.testing.expect(canShareExpertInput(a, false, false, a, f6, f6));
    try std.testing.expect(canShareExpertInput(a, false, false, a, f8, f8));
    try std.testing.expect(!canShareExpertInput(a, false, false, b, f6, f6));
    try std.testing.expect(!canShareExpertInput(api.none, false, false, api.none, f6, f6));
    try std.testing.expect(!canShareExpertInput(a, true, false, a, f6, f6));
    try std.testing.expect(!canShareExpertInput(a, false, true, a, f6, f6));
    try std.testing.expect(!canShareExpertInput(a, false, false, a, f6, f8));
    try std.testing.expect(!canShareExpertInput(a, false, false, a, bf, bf));
    try std.testing.expect(!canShareExpertInput(a, false, false, a, mx, mx));
}

test "mistral5 shared expert projections match separate FAST6-G1 and FAST8 linears bit-exactly" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const k: usize = 512;
    const n0: usize = 128;
    const n1: usize = 256;
    const g_cnt = k / 128;
    const k_words = @import("../fast6_g1_tables.zig").wordsForK(k);
    const al = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5157);
    const r = prng.random();

    const makeF6 = struct {
        fn build(alloc: std.mem.Allocator, rng: std.Random, n: usize, words: usize) !W.DenseLin {
            const w_host = try alloc.alloc(i32, n * words);
            defer alloc.free(w_host);
            for (w_host) |*v| v.* = @bitCast(rng.int(u32));
            const s_host = try alloc.alloc(f32, n);
            defer alloc.free(s_host);
            for (s_host) |*v| v.* = 0.002 + 0.01 * rng.float(f32);
            const w_arr = try api.newData(w_host.ptr, &.{ @intCast(n), @intCast(words) }, .int32);
            errdefer api.free(w_arr);
            const s_arr = try api.newData(s_host.ptr, &.{ 1, @intCast(n) }, .float32);
            return .{ .weight = w_arr, .scales = s_arr, .mode = .fast6_g1 };
        }
    }.build;

    const makeF8 = struct {
        fn build(alloc: std.mem.Allocator, rng: std.Random, n: usize, groups: usize, dim: usize) !W.DenseLin {
            const w_host = try alloc.alloc(i8, n * dim);
            defer alloc.free(w_host);
            for (w_host) |*v| v.* = @intCast(@as(i32, @intCast(rng.uintLessThan(u32, 255))) - 127);
            const s_host = try alloc.alloc(f16, groups * n);
            defer alloc.free(s_host);
            for (s_host) |*v| v.* = @floatCast(0.002 + 0.02 * rng.float(f32));
            const w_arr = try api.newData(w_host.ptr, &.{ @intCast(n), @intCast(dim) }, .int8);
            errdefer api.free(w_arr);
            const s_arr = try api.newData(s_host.ptr, &.{ @intCast(groups), @intCast(n) }, .float16);
            return .{ .weight = w_arr, .scales = s_arr, .mode = .fast8 };
        }
    }.build;

    const f6_0 = try makeF6(al, r, n0, k_words);
    defer {
        api.free(f6_0.weight);
        api.free(f6_0.scales);
    }
    const f6_1 = try makeF6(al, r, n1, k_words);
    defer {
        api.free(f6_1.weight);
        api.free(f6_1.scales);
    }
    const f6_pair = [2]W.DenseLin{ f6_0, f6_1 };

    const f8_0 = try makeF8(al, r, n0, g_cnt, k);
    defer {
        api.free(f8_0.weight);
        api.free(f8_0.scales);
    }
    const f8_1 = try makeF8(al, r, n1, g_cnt, k);
    defer {
        api.free(f8_1.weight);
        api.free(f8_1.scales);
    }
    const f8_pair = [2]W.DenseLin{ f8_0, f8_1 };

    for ([_]usize{ 1, 4, 8 }) |rows| {
        const x_f32 = try al.alloc(f32, rows * k);
        defer al.free(x_f32);
        for (x_f32) |*v| v.* = (r.float(f32) - 0.5) * 2.0;
        const x_arr_f32 = try api.newData(x_f32.ptr, &.{ @intCast(rows), @intCast(k) }, .float32);
        defer api.free(x_arr_f32);
        const x = try api.astype(x_arr_f32, .bfloat16);
        defer api.free(x);

        inline for (.{ f6_pair, f8_pair }) |pair| {
            try std.testing.expect(canShareExpertInput(x, false, false, x, pair[0], pair[1]));
            var o_shared: Ops = .{ .s = api.stream() };
            defer o_shared.deinit();
            var o_sep: Ops = .{ .s = api.stream() };
            defer o_sep.deinit();
            const got = try projections(&o_shared, x, 2, pair);
            const ref0 = try linear(&o_sep, x, pair[0]);
            const ref1 = try linearMaybeRotated(&o_sep, x, pair[1], false);
            try std.testing.expectEqualSlices(u16, try api.data(u16, ref0), try api.data(u16, got[0]));
            try std.testing.expectEqualSlices(u16, try api.data(u16, ref1), try api.data(u16, got[1]));
        }
    }
}

test "mistral5 A8 fusion preserves the non-NAX dense path and Flash width fallback" {
    const w: W.DenseLin = .{ .weight = api.none, .mode = .fast6_g1 };
    try std.testing.expect(!canFuseQuantDims(9, 5632, w, false));
    try std.testing.expect(!canFuseQuantDims(8, 5632, w, true));
    try std.testing.expect(canFuseQuantDims(9, 16896, w, true));
    try std.testing.expect(!canFuseQuantDims(9, 24576, w, true));
}
