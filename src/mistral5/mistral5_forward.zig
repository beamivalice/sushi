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
const tp_kit = @import("../arch/tp_kit.zig");
const expectError = @import("../test_expect.zig").expectError;
const core = api.core_mod;

inline fn asOffload(op: *types.OffloadRuntimeOpaque) *offload_mod.Runtime {
    return @ptrCast(@alignCast(op));
}

fn packedWords(w: Arr) !Arr {
    const t = try core.take(w);
    defer core.release(t);
    return core.handle(try api.ops_mod.reinterpret(t, .uint32));
}

const fast6 = @import("../fast6_dense.zig");
const fast8 = @import("../fast8_dense.zig");
const KGrainOffset = W.KGrainOffset;

pub fn applyLoraConsumeBase(s: api.Stream, base: Arr, x: Arr, lora_opt: ?W.LoraGpu, out_dtype: ?api.Dtype) !Arr {
    const l = lora_opt orelse return base;
    return @import("../lora_rt.zig").applyLoraConsumeBase(s, base, x, .{
        .a_t = l.a_t,
        .b = l.b,
        .scale = l.scale,
        .round = l.round,
        .out_dtype = out_dtype,
    });
}

pub fn linear(o: *Ops, x: Arr, w: W.DenseLin) !Arr {
    const raw = switch (w.mode) {
        .bf16 => try mlp.linear(x, w.weight),
        .fast6_g1 => try fast6.linear(o.s, x, w.weight, w.scales, w.k_offset),
        .fast8 => try fast8.linear(o.s, x, w.weight, w.scales, w.k_offset),
        .mxfp8 => if (mlp.mxfp8RowsFit(x, w.weight, w.scales)) try mlp.mxfp8Rows(x, w.weight, w.scales) else blk: {
            const words = try packedWords(w.weight);
            defer api.free(words);
            break :blk try api.quantizedMatmul(x, words, w.scales, api.none, true, 32, 8, .mxfp8);
        },
    };
    return o.own(try applyLoraConsumeBase(o.s, raw, x, w.lora, null));
}

fn canFuseRotate(x: Arr, w: W.DenseLin) bool {
    if (w.mode != .fast6_g1 or w.hasLora()) return false;
    const dims = api.getShape(x);
    return dims.len >= 2 and dims[0] <= 8 and @rem(dims[dims.len - 1], 128) == 0;
}

fn canFuseQuantDims(rows: c_int, d: c_int, w: W.DenseLin, nax: bool) bool {
    return !w.hasLora() and nax and w.mode == .fast6_g1 and rows > 8 and d > 0 and d <= 16896 and @rem(d, 128) == 0;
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
    for (layers) |w| {
        if (w.hasLora()) {
            for (layers, 0..) |layer, j| out[j] = try linear(o, x, layer);
            return out;
        }
    }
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
        if (w.mode != mode or (mode != .fast6_g1 and mode != .fast8) or !w.k_offset.isZero()) {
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

const Flight = tp.flight.AsyncFlight(Ops);

const PendingFfnMeta = struct {
    ffn_conn: W.WideConnW,
    moe_w: ?W.LatentMoeW = null,
    moe_weights: Arr = api.none,
    rot_up: bool = false,

    pub fn deinit(self: *PendingFfnMeta) void {
        api.free(self.moe_weights);
        self.moe_weights = api.none;
    }
};

const PendingFfn = tp.flight.PendingFlight(Ops, PendingFfnMeta);

fn flushPendingStreams(streams: Arr, slot: *?wide.PendingWrite, max_forget: f32) !void {
    const p = slot.* orelse return;
    slot.* = null;
    var owned = p;
    defer owned.deinit();
    try wide.writeWithForget(streams, owned.update, owned.extra, owned.wr, owned.ret, max_forget);
}

pub fn writeStreams(streams: Arr, pending: ?*?wide.PendingWrite, c: W.WideConnW, update: Arr, extra: ?Arr, max_forget: f32) !void {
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
    pend_ffn: *PendingFfn,
    c: *const cfg.Config,
) !void {
    if (!pend_ffn.isActive()) return;
    const landed = try pend_ffn.land(o);
    var meta = landed.meta;
    defer meta.deinit();
    if (meta.moe_w) |w| {
        const dim_c: c_int = @intCast(c.dim);
        const lat_c: c_int = @intCast(c.moe.latent_dim);
        const shared_out = try o.contiguous(try o.slice(landed.arr, 1, 0, dim_c));
        const latent_bf16 = try o.contiguous(try o.slice(landed.arr, 1, dim_c, dim_c + lat_c));
        const latent_f32 = try o.cast(latent_bf16, .float32);
        const y = try o.own(try moe_mod.mixNormRotated(latent_f32, meta.moe_weights, w.routed_expert_norm, c.norm_eps, lat_c, 0, meta.rot_up));
        const routed_out = try linearMaybeRotated(o, y, w.routed_expert_up_proj, meta.rot_up);
        try writeStreams(streams, pending, meta.ffn_conn, routed_out, shared_out, c.wide_res.max_forget);
    } else {
        try writeStreams(streams, pending, meta.ffn_conn, landed.arr, null, c.wide_res.max_forget);
    }
}

const Block = struct {
    o: *Ops,
    r: *model.Request,
    batch: ?[]const Group = null,
    c: *const cfg.Config,
    stream: ?*stream_mod.StreamEngine = null,
    shard: types.ShardInfo = .{},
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
                    try gdpBatchProjected(self.o, reqs, self.slot, packed_in, undefined, w, self.c, do_tp_sum)
                else blk: {
                    const gdp_y = try self.o.own(try applyGdp(self.r, self.slot, w, self.c, packed_in, undefined));
                    var out = try linear(self.o, gdp_y, w.wo);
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
            .gdp => |w| try gdpBatch(self.o, reqs, self.slot, x, w, self.c, rot, do_tp_sum),
            .dsa => |w| try attentionGroupsImpl(self.o, reqs, self.slot, x, self.mixer_rot, w, self.c.dsa, do_tp_sum),
        } else switch (self.w.attention) {
            .gdp => |w| try gdpForward(self.o, self.r, self.slot, x, w, self.c, rot, do_tp_sum),
            .dsa => |w| try attentionImpl(self.o, self.r, self.slot, self.pos_override orelse self.r.cache.pos, x, self.mixer_rot, w, self.c.dsa, do_tp_sum),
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
        return if (canFuseQuant(up, w.w2)) blk: {
            const qa = try mlp.activateScaledQuantized(up, self.c.clamp_scale, w.w2.k_offset);
            defer qa.deinit();
            break :blk try linearPreQuant(self.o, qa, w.w2);
        } else blk: {
            const rot2 = canFuseRotate(up, w.w2);
            const act = try self_act(self.o, up, self.c.clamp_scale, rot2, w.w2.k_offset);
            break :blk try linearMaybeRotated(self.o, act, w.w2, rot2);
        };
    }

    const RoutedPartial = struct {
        latent_bf16: Arr,
        weights: Arr,
        rot_up: bool,
    };

    /// Computes the TP-local routed MoE partial `[T, latent_dim]` (BF16) and route weights
    /// strictly from pre-mixer `shortcut` inside an inner `Ops` scope so routed experts overlap
    /// with an in-flight mixer RDMA AllReduce and return their peak scratch before `shared_experts`.
    fn routedPartial(self: *Block, shortcut: Arr, shortcut_rot: ?Arr, allow_fuse_router: bool) !RoutedPartial {
        const w = self.w.ffn.moe;
        const sh = self.shard;
        const route_opts: moe_mod.RouteOpts = .{
            .bias_on_score = self.c.moe.bias_on_score,
            .routed_scale = self.c.moe.routed_scale,
            .top_k = self.c.moe.top_k,
            .clamp_scale = self.c.clamp_scale,
            .expert_lo = sh.expert_lo,
            .expert_hi = sh.expert_hi,
        };
        var ro: Ops = .{ .s = self.o.s };
        defer ro.deinit();

        const t_rows = api.getShape(shortcut)[0];
        const n_exp = api.getShape(w.gate.weight)[0];
        const fuse_router = !w.gate.hasLora() and allow_fuse_router and t_rows >= 2 and t_rows <= 4 and moe_mod.gateRouterFits(t_rows, n_exp);
        const routes: [2]Arr = if (fuse_router) blk: {
            const rr = try moe_mod.gateLogitsRouter(shortcut, w.gate.weight, w.router_biases, route_opts);
            const r0 = blk0: {
                errdefer api.free(rr[1]);
                break :blk0 try ro.own(rr[0]);
            };
            break :blk .{ r0, try ro.own(rr[1]) };
        } else blk: {
            const raw_logits = try moe_mod.gateLogits(shortcut, w.gate.weight);
            const logits = try ro.own(try applyLoraConsumeBase(ro.s, raw_logits, shortcut, w.gate.lora, .float32));
            const rr = try moe_mod.router(logits, w.router_biases, route_opts);
            const r0 = blk0: {
                errdefer api.free(rr[1]);
                break :blk0 try ro.own(rr[0]);
            };
            break :blk .{ r0, try ro.own(rr[1]) };
        };
        const latent = if (shortcut_rot) |sr|
            try linearMaybeRotated(&ro, sr, w.routed_expert_down_proj, true)
        else
            try linear(&ro, shortcut, w.routed_expert_down_proj);
        const local_latent_f32 = try ro.own(switch (w.bank) {
            .streamed => |moe_idx| try (self.stream orelse return error.MissingExpertStream).routedLatentPartial(moe_idx, latent, routes[0], routes[1], self.c.clamp_scale),
            .dense, .ragged, .pair1 => try moe_mod.routedLatentPartialFromRoutes(latent, routes, @intCast(sh.local_num_experts), w.bank, route_opts),
        });
        const local_latent_bf16 = try ro.cast(local_latent_f32, .bfloat16);
        const rot_up = w.bank != .streamed and canFuseRotate(latent, w.routed_expert_up_proj);
        const out_latent = try self.o.own(try Ops.share(local_latent_bf16));
        const out_weights = try self.o.own(try Ops.share(routes[1]));
        return .{ .latent_bf16 = out_latent, .weights = out_weights, .rot_up = rot_up };
    }

    fn sharedPartial(self: *Block) !Arr {
        const w = self.w.ffn.moe;
        const shared_qa: ?fast6.QuantizedActivation = if (canFuseQuantStreams(self.streams, w.shared_experts.w1))
            try self.ffnInputQuantized()
        else
            null;
        defer if (shared_qa) |qa| qa.deinit();
        const rot_shared = shared_qa == null and canFuseRotate(self.streams, w.shared_experts.w1);
        const shared_in = if (shared_qa == null) try self.ffnInput(rot_shared) else api.none;
        const up = if (shared_qa) |qa|
            try linearPreQuant(self.o, qa, w.shared_experts.w1)
        else
            try linearMaybeRotated(self.o, shared_in, w.shared_experts.w1, rot_shared);
        return if (canFuseQuant(up, w.shared_experts.w2)) blk: {
            const qa = try mlp.activateScaledQuantized(up, self.c.clamp_scale, w.shared_experts.w2.k_offset);
            defer qa.deinit();
            break :blk try linearPreQuant(self.o, qa, w.shared_experts.w2);
        } else blk: {
            const rot_w2 = canFuseRotate(up, w.shared_experts.w2);
            const act = try self_act(self.o, up, self.c.clamp_scale, rot_w2, w.shared_experts.w2.k_offset);
            break :blk try linearMaybeRotated(self.o, act, w.shared_experts.w2, rot_w2);
        };
    }

    /// Shortcut MoE TP overlap: launches the mixer AllReduce via `AsyncFlight`, immediately executes
    /// the pre-mixer routed experts on the GPU while RDMA flies, then lands the mixer result before
    /// `shared_experts` reads the updated residual streams. When `shouldSplitFfnAr` is active
    /// (`SUSHI_M5_SPLIT_FFN_AR_MIN_ROWS`, default `5`; `0` keeps fused `[sp || rp]`), splits the
    /// FFN collective into two overlapped flights (`rp_flight` behind `sharedPartial`, then
    /// `sp_flight` behind `mixNormRotated + routed_expert_up_proj`), eliminating `concat`/`slice`/
    /// `contiguous` and keeping `mix_flight` overlapped across separate passes. Bit-exact with
    /// `mix()` + `moe()`.
    fn mixAndMoeOverlapped(self: *Block) !void {
        const shortcut = try self.readShortcut();
        var mix_flight = blk: {
            const saved_o = self.o;
            var mix_o: Ops = .{ .s = saved_o.s };
            defer {
                self.o = saved_o;
                self.mixer = null;
                self.mixer_rot = null;
                mix_o.deinit();
            }
            self.o = &mix_o;
            const mix_local = try self.mixLocal(false);
            break :blk try Flight.startSum(.{ .s = saved_o.s }, mix_local);
        };
        errdefer mix_flight.deinit();

        const rp = try self.routedPartial(shortcut, self.shortcut_rot, true);
        const w = self.w.ffn.moe;
        const lat_c: c_int = @intCast(self.c.moe.latent_dim);
        const t_rows: usize = @intCast(api.getShape(shortcut)[0]);

        if (shouldSplitFfnAr(t_rows, cachedSplitFfnArMinRows())) {
            // Commit the routed-partial pass (zero dependency on `mix_flight`) and launch
            // `rp_flight` so `mix_flight` overlaps 100% with `routedPartial` and `rp_flight`
            // overlaps 100% with `sharedPartial`.
            var rp_flight = try Flight.startSum(.{ .s = self.o.s }, rp.latent_bf16);
            errdefer rp_flight.deinit();

            const y_attn = try mix_flight.land(self.o);
            try self.write(self.w.attention_connection, y_attn, null);

            const sp = try self.sharedPartial();
            var sp_flight = try Flight.startSum(.{ .s = self.o.s }, sp);
            errdefer sp_flight.deinit();

            const latent_sum_bf16 = try rp_flight.land(self.o);
            const latent_sum_f32 = try self.o.cast(latent_sum_bf16, .float32);
            const y = try self.o.own(try moe_mod.mixNormRotated(latent_sum_f32, rp.weights, w.routed_expert_norm, self.c.norm_eps, lat_c, 0, rp.rot_up));
            const routed_out = try linearMaybeRotated(self.o, y, w.routed_expert_up_proj, rp.rot_up);
            // Hand off `cast + mixNorm + up_proj` immediately so it runs on the GPU while
            // `sp_flight` is in flight, before the next block's `wide_write_read` binds `shared_out`.
            try api.engine.submit();

            const shared_out = try sp_flight.land(self.o);
            try self.write(self.w.ffn_connection.?, routed_out, shared_out);
            return;
        }

        const y_attn = try mix_flight.land(self.o);
        try self.write(self.w.attention_connection, y_attn, null);

        const sp = try self.sharedPartial();
        const packed_ar = try self.o.concat(&.{ sp, rp.latent_bf16 }, 1);
        const summed = try tp.sum(self.o, packed_ar);

        const dim_c: c_int = @intCast(self.c.dim);
        const shared_out = try self.o.contiguous(try self.o.slice(summed, 1, 0, dim_c));
        const latent_sum_bf16 = try self.o.contiguous(try self.o.slice(summed, 1, dim_c, dim_c + lat_c));
        const latent_sum_f32 = try self.o.cast(latent_sum_bf16, .float32);
        const y = try self.o.own(try moe_mod.mixNormRotated(latent_sum_f32, rp.weights, w.routed_expert_norm, self.c.norm_eps, lat_c, 0, rp.rot_up));
        const routed_out = try linearMaybeRotated(self.o, y, w.routed_expert_up_proj, rp.rot_up);
        try self.write(self.w.ffn_connection.?, routed_out, shared_out);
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
        const y = try expertsImpl(sink, self.o, w, shared_in, shared_qa, shortcut, self.shortcut_rot, self.c, self.stream, rot_shared, self.shard);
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

/// Runs a non-MoE layer (`.none` or `.dense`) for one sub-chunk of wave-major macro prefill,
/// mutating `streams` in place with `pending = null` and writing mixer cache at `pos_override`.
pub fn runMacroNonMoeLayer(m: *model.Model, r: *model.Request, streams: Arr, li: usize, slot: usize, pos_override: usize) !void {
    const spec = m.config.layerSlice()[li];
    std.debug.assert(spec.ffn != .moe);
    var o: Ops = .{ .s = m.s };
    defer o.deinit();
    var b: Block = .{
        .o = &o,
        .r = r,
        .c = &m.config,
        .stream = m.stream,
        .shard = m.shard,
        .streams = streams,
        .w = &m.weights.blocks[li],
        .slot = slot,
        .pos_override = pos_override,
        .pending = null,
    };
    try b.mix();
    if (spec.ffn == .dense) try b.dense();
}

pub const MacroMoePhaseA = struct {
    latent: Arr,
    route_ids: Arr,
    route_weights: Arr,

    pub fn deinit(self: *MacroMoePhaseA) void {
        api.free(self.latent);
        api.free(self.route_ids);
        api.free(self.route_weights);
        self.* = .{ .latent = api.none, .route_ids = api.none, .route_weights = api.none };
    }
};

/// Phase A of one MoE layer for a macro sub-chunk: reads the pre-mixer `shortcut` from `streams`,
/// executes `mix()` (mutating `streams` in place and updating GDP/DSA cache at `pos_override`),
/// routes experts, and projects `shortcut` through `routed_expert_down_proj` into `[len, latent_dim]` BF16.
pub fn runMacroMoePhaseA(m: *model.Model, r: *model.Request, streams: Arr, li: usize, slot: usize, pos_override: usize) !MacroMoePhaseA {
    const w_block = &m.weights.blocks[li];
    const w = w_block.ffn.moe;
    var o: Ops = .{ .s = m.s };
    defer o.deinit();
    var b: Block = .{
        .o = &o,
        .r = r,
        .c = &m.config,
        .stream = m.stream,
        .shard = m.shard,
        .streams = streams,
        .w = w_block,
        .slot = slot,
        .pos_override = pos_override,
        .pending = null,
    };
    const shortcut = try b.readShortcut();
    try b.mix();

    const route_opts: moe_mod.RouteOpts = .{
        .bias_on_score = m.config.moe.bias_on_score,
        .routed_scale = m.config.moe.routed_scale,
        .top_k = m.config.moe.top_k,
        .clamp_scale = m.config.clamp_scale,
    };
    const raw_logits = try moe_mod.gateLogits(shortcut, w.gate.weight);
    const logits = try o.own(try applyLoraConsumeBase(o.s, raw_logits, shortcut, w.gate.lora, .float32));
    const routes = try moe_mod.router(logits, w.router_biases, route_opts);
    errdefer {
        api.free(routes[0]);
        api.free(routes[1]);
    }
    const latent_view = if (b.shortcut_rot) |sr|
        try linearMaybeRotated(&o, sr, w.routed_expert_down_proj, true)
    else
        try linear(&o, shortcut, w.routed_expert_down_proj);
    const latent = try Ops.share(latent_view);
    return .{
        .latent = latent,
        .route_ids = routes[0],
        .route_weights = routes[1],
    };
}

/// Phase B of one MoE layer for a macro sub-chunk: applies `mixNormRotated(..., topk=0)` +
/// `routed_expert_up_proj` to the wave-reduced FP32 `routed_sum`, runs `sharedPartial` against
/// the post-mixer `streams`, and writes `(routed_out, shared_out)` into `streams` in place.
pub fn runMacroMoePhaseB(m: *model.Model, r: *model.Request, streams: Arr, li: usize, routed_sum: Arr, route_weights: Arr) !void {
    const w_block = &m.weights.blocks[li];
    const w = w_block.ffn.moe;
    const lat_c: c_int = @intCast(m.config.moe.latent_dim);
    var o: Ops = .{ .s = m.s };
    defer o.deinit();
    var b: Block = .{
        .o = &o,
        .r = r,
        .c = &m.config,
        .stream = m.stream,
        .shard = m.shard,
        .streams = streams,
        .w = w_block,
        .slot = 0,
        .pending = null,
    };
    const rot_up = w.bank != .streamed and canFuseRotate(routed_sum, w.routed_expert_up_proj);
    const y = try o.own(try moe_mod.mixNormRotated(routed_sum, route_weights, w.routed_expert_norm, m.config.norm_eps, lat_c, 0, rot_up));
    const routed_out = try linearMaybeRotated(&o, y, w.routed_expert_up_proj, rot_up);
    const shared_out = try b.sharedPartial();
    try b.write(w_block.ffn_connection.?, routed_out, shared_out);
}

pub fn readoutStreams(streams: Arr, pending: *?wide.PendingWrite, final: wide.Read, max_forget: f32) !Arr {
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

const default_split_ffn_ar_min_rows: u32 = 5;

fn parseSplitFfnArMinRows(raw: ?[]const u8) u32 {
    const text = raw orelse return default_split_ffn_ar_min_rows;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return default_split_ffn_ar_min_rows;
    return std.fmt.parseInt(u32, trimmed, 10) catch default_split_ffn_ar_min_rows;
}

fn cachedSplitFfnArMinRows() u32 {
    const Cache = struct {
        var loaded: std.atomic.Value(bool) = .init(false);
        var val: std.atomic.Value(u32) = .init(default_split_ffn_ar_min_rows);
    };
    if (!Cache.loaded.load(.acquire)) {
        const raw: ?[]const u8 = if (std.c.getenv("SUSHI_M5_SPLIT_FFN_AR_MIN_ROWS")) |p| std.mem.span(p) else null;
        Cache.val.store(parseSplitFfnArMinRows(raw), .release);
        Cache.loaded.store(true, .release);
    }
    return Cache.val.load(.acquire);
}

fn shouldSplitFfnAr(t_rows: usize, min_rows: u32) bool {
    return min_rows > 0 and t_rows >= min_rows;
}

pub const MoeHidden = struct {
    pair1_h: u32 = 0,
    ragged_h: u32 = 0,
};

pub fn maxMoeHidden(blocks: []const W.BlockW, c: *const cfg.Config) MoeHidden {
    var out: MoeHidden = .{};
    var has_streamed = false;
    for (blocks) |b| {
        if (b.ffn != .moe) continue;
        switch (b.ffn.moe.bank) {
            .pair1 => |bank| {
                const eff_h = @max(bank.max_h, bank.canonical_h);
                if (eff_h > 0) out.pair1_h = @max(out.pair1_h, @as(u32, @intCast(eff_h)));
            },
            .ragged => |bank| {
                const eff_h = bank.hiddenPitch();
                if (eff_h > 0) out.ragged_h = @max(out.ragged_h, @as(u32, @intCast(eff_h)));
            },
            .dense => {
                out.ragged_h = @max(out.ragged_h, c.moe.expert_hidden_dim);
            },
            .streamed => has_streamed = true,
        }
    }
    if (out.pair1_h == 0 and out.ragged_h == 0 and has_streamed) {
        if (c.pack) |p| {
            if (p.expert_format == .pair1) {
                out.pair1_h = c.moe.expert_hidden_dim;
            } else {
                out.ragged_h = c.moe.expert_hidden_dim;
            }
        } else {
            out.ragged_h = c.moe.expert_hidden_dim;
        }
    }
    return out;
}

/// Reusable per-layer free-pool cap during wide prefill so `trimFreeAbove` evicts genuine dead
/// one-shot size-class sprawl without discarding active layer scratch (`in_proj`, `gdp_z`,
/// PAIR1 FP32 `up` + INT8 `mid`, ragged/dense MXFP4 INT8 `hidden` + FP32 `scales`/`pairs`,
/// and DSA indexer `scores`) that the next block immediately re-allocates via blocking
/// `MTLDevice.newBufferWithLength:`.
/// Strictly preserves explicit `SUSHI_OFFLEDGER_POOL_KEEP_MB=0`, never clamps an explicit
/// `SUSHI_OFFLEDGER_POOL_KEEP_MB` down below itself, and respects live `pool_limit`.
pub fn layerPoolKeepBytes(
    base_keep: u64,
    total_rows: usize,
    cache_pos: usize,
    c: *const cfg.Config,
    moe_h: MoeHidden,
    two_mb: bool,
    pool_limit: ?u64,
) u64 {
    const mb_rows = tp_kit.prefillMicrobatchRows(total_rows, two_mb);
    const gdp_heads: u64 = c.gdp.n_v_heads;
    const gdp_row_bytes: u64 = gdp_heads * (772 * 2 + 704 * 4);
    const pair1_row_bytes: u64 = @as(u64, c.moe.top_k) * @as(u64, moe_h.pair1_h) * 5;
    const ragged_row_bytes: u64 = @as(u64, c.moe.top_k) * (@as(u64, moe_h.ragged_h) +| @as(u64, moe_h.ragged_h) / 8);
    const moe_row_bytes: u64 = @as(u64, c.dim) * 8 +
        @as(u64, c.hidden_dim) * 4 +
        @as(u64, c.moe.top_k) * @as(u64, c.moe.latent_dim) * 12 +
        pair1_row_bytes +
        ragged_row_bytes;
    const dsa_score_bytes: u64 = if (c.num_dsa_blocks > 0)
        @min(mb_rows *| (@as(u64, cache_pos) +| mb_rows) *| 4, 256 << 20)
    else
        0;
    const max_keep: u64 = if (two_mb)
        (6144 << 20)
    else if (moe_h.pair1_h > 0 or moe_h.ragged_h > 0)
        (4096 << 20)
    else
        (2048 << 20);
    return tp_kit.poolKeepForPrefill(.{
        .base_keep = base_keep,
        .total_rows = total_rows,
        .row_bytes = gdp_row_bytes +| moe_row_bytes,
        .extra_bytes = dsa_score_bytes,
        .max_keep = max_keep,
        .two_mb = two_mb,
        .pool_limit = pool_limit,
    });
}

/// 2-microbatch GPU||RDMA ping-pong for wide single-request TP prefill (`T >= 256`).
/// Splits `[0..len_a)` and `[len_a..T)` across all blocks so every mixer (GDP & DSA),
/// dense FFN, and fused MoE AllReduce runs concurrently with the peer microbatch's GPU compute,
/// while preserving exact sequential GDP recurrence and causal DSA KV/index positions.
fn runTwoMicrobatch(m: *model.Model, r: *model.Request, embeddings: Arr, total_rows: usize) !Arr {
    if (m.stream) |st| st.beginForward();
    defer if (m.stream) |st| st.finishForward();

    const len_a = tp.flight.twoMicrobatchSplit(total_rows);
    const dim_c: c_int = @intCast(m.config.dim);
    const len_a_c: c_int = @intCast(len_a);
    const total_c: c_int = @intCast(total_rows);
    const trim_between_layers = total_rows >= 64 and !core.planActive();
    const keep_cap = if (trim_between_layers)
        layerPoolKeepBytes(
            api.engine.offledgerPoolKeepBytes(),
            total_rows,
            r.cache.pos,
            &m.config,
            maxMoeHidden(m.weights.blocks, &m.config),
            true,
            core.poolLimit(),
        )
    else
        0;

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
    var pend_ffn_a: PendingFfn = .{};
    defer pend_ffn_a.deinit();
    var pend_ffn_b: PendingFfn = .{};
    defer pend_ffn_b.deinit();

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
        var mix_ar_a: ?Flight = blk: {
            var oa: Ops = .{ .s = m.s };
            defer oa.deinit();
            try landPendingFfn(&oa, streams_a, &pending_a, &pend_ffn_a, &m.config);
            var ba: Block = .{
                .o = &oa,
                .r = r,
                .c = &m.config,
                .stream = m.stream,
                .shard = m.shard,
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
            break :blk try Flight.startSum(.{ .s = m.s }, mix_a);
        };
        errdefer if (mix_ar_a) |*f| f.deinit();

        // 2. Microbatch B: land prev FFN_B + run mixer B (overlaps with mix_ar_a) -> launch mix_ar_b.
        var mix_ar_b: ?Flight = blk: {
            var ob: Ops = .{ .s = m.s };
            defer ob.deinit();
            try landPendingFfn(&ob, streams_b, &pending_b, &pend_ffn_b, &m.config);
            var bb: Block = .{
                .o = &ob,
                .r = r,
                .c = &m.config,
                .stream = m.stream,
                .shard = m.shard,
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
            break :blk try Flight.startSum(.{ .s = m.s }, mix_b);
        };
        errdefer if (mix_ar_b) |*f| f.deinit();

        if (spec.ffn == .none) {
            // `mix_ar_a` already overlapped 100% with Step 2 (`mix_b`): land it immediately so
            // `mix_a`'s buffer releases cleanly without an extra `pend_ffn_a` fence on layer L+1.
            // Defer ONLY `mix_ar_b` into `pend_ffn_b` so `mix_b` stays in flight across layer L+1
            // microbatch A instead of returning to the pool while RDMA still reads it.
            std.debug.assert(!pend_ffn_a.isActive() and !pend_ffn_b.isActive());
            {
                var ofa: Ops = .{ .s = m.s };
                defer ofa.deinit();
                const y_attn_a = try mix_ar_a.?.land(&ofa);
                mix_ar_a = null;
                try writeStreams(streams_a, &pending_a, weights.attention_connection, y_attn_a, null, m.config.wide_res.max_forget);
            }
            pend_ffn_b = PendingFfn.fromFlight(mix_ar_b.?, .{ .ffn_conn = weights.attention_connection });
            mix_ar_b = null;
        } else {
            // 3. Microbatch A: `mix_ar_a` already overlapped with Step 2 (`mix_b`), so land it
            //    first to free `mix_a` before `routedPartial`'s peak allocation, then launch `pend_ffn_a`.
            {
                var ofa: Ops = .{ .s = m.s };
                defer ofa.deinit();
                var ba: Block = .{
                    .o = &ofa,
                    .r = r,
                    .c = &m.config,
                    .stream = m.stream,
                    .shard = m.shard,
                    .streams = streams_a,
                    .w = weights,
                    .slot = slot,
                    .pending = &pending_a,
                };
                switch (spec.ffn) {
                    .none => unreachable,
                    .dense => {
                        const y_attn_a = try mix_ar_a.?.land(&ofa);
                        mix_ar_a = null;
                        try ba.write(weights.attention_connection, y_attn_a, null);
                        const dp = try ba.denseLocal();
                        pend_ffn_a = try PendingFfn.start(.{ .s = m.s }, dp, .{ .ffn_conn = weights.ffn_connection.? });
                    },
                    .moe => {
                        const y_attn_a = try mix_ar_a.?.land(&ofa);
                        mix_ar_a = null;
                        try ba.write(weights.attention_connection, y_attn_a, null);
                        const rp = try ba.routedPartial(shortcut_a, if (shortcut_rot_a.ctx != null) shortcut_rot_a else null, false);
                        const sp = try ba.sharedPartial();
                        const packed_ar = try ofa.concat(&.{ sp, rp.latent_bf16 }, 1);
                        pend_ffn_a = try PendingFfn.start(.{ .s = m.s }, packed_ar, .{
                            .ffn_conn = weights.ffn_connection.?,
                            .moe_w = weights.ffn.moe,
                            .moe_weights = try Ops.share(rp.weights),
                            .rot_up = rp.rot_up,
                        });
                    },
                }
            }

            // 4. Microbatch B: run pre-mixer routed MoE before landing `mix_ar_b`, then FFN_B -> launch `pend_ffn_b`.
            {
                var ofb: Ops = .{ .s = m.s };
                defer ofb.deinit();
                var bb: Block = .{
                    .o = &ofb,
                    .r = r,
                    .c = &m.config,
                    .stream = m.stream,
                    .shard = m.shard,
                    .streams = streams_b,
                    .w = weights,
                    .slot = slot,
                    .pending = &pending_b,
                };
                switch (spec.ffn) {
                    .none => unreachable,
                    .dense => {
                        const y_attn_b = try mix_ar_b.?.land(&ofb);
                        mix_ar_b = null;
                        try bb.write(weights.attention_connection, y_attn_b, null);
                        const dp = try bb.denseLocal();
                        pend_ffn_b = try PendingFfn.start(.{ .s = m.s }, dp, .{ .ffn_conn = weights.ffn_connection.? });
                    },
                    .moe => {
                        const rp = try bb.routedPartial(shortcut_b, if (shortcut_rot_b.ctx != null) shortcut_rot_b else null, false);
                        const y_attn_b = try mix_ar_b.?.land(&ofb);
                        mix_ar_b = null;
                        try bb.write(weights.attention_connection, y_attn_b, null);
                        const sp = try bb.sharedPartial();
                        const packed_ar = try ofb.concat(&.{ sp, rp.latent_bf16 }, 1);
                        pend_ffn_b = try PendingFfn.start(.{ .s = m.s }, packed_ar, .{
                            .ffn_conn = weights.ffn_connection.?,
                            .moe_w = weights.ffn.moe,
                            .moe_weights = try Ops.share(rp.weights),
                            .rot_up = rp.rot_up,
                        });
                    },
                }
            }
        }

        cursor.* += 1;
        if (trim_between_layers) {
            api.engine.trimFreeAbove(keep_cap);
        }
    }

    // Drain any final in-flight FFN collectives before readout.
    if (pend_ffn_a.isActive()) {
        var oa: Ops = .{ .s = m.s };
        defer oa.deinit();
        try landPendingFfn(&oa, streams_a, &pending_a, &pend_ffn_a, &m.config);
    }
    if (pend_ffn_b.isActive()) {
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
        tp.on() and m.shard.isActive() and tp.flight.shouldTwoMicrobatch(total_rows, tp.flight.default_two_microbatch_min_rows))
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
    const keep_cap = if (trim_between_layers)
        layerPoolKeepBytes(
            api.engine.offledgerPoolKeepBytes(),
            total_rows,
            r.cache.pos,
            &m.config,
            maxMoeHidden(m.weights.blocks, &m.config),
            false,
            core.poolLimit(),
        )
    else
        0;
    const overlap_moe_tp = @TypeOf(sink) == @TypeOf(null) and tp.on() and m.shard.isActive();
    for (m.config.layerSlice(), m.weights.blocks) |spec, *weights| {
        {
            var o: Ops = .{ .s = m.s };
            defer o.deinit();
            const cursor = if (spec.mixer == .gdp) &gdp_idx else &dsa_idx;
            var b: Block = .{ .o = &o, .r = r, .batch = groups, .c = &m.config, .stream = m.stream, .shard = m.shard, .streams = streams, .w = weights, .slot = cursor.*, .pending = &pending };
            if (overlap_moe_tp and spec.ffn == .moe) {
                try b.mixAndMoeOverlapped();
            } else {
                try block(&b, spec.ffn, sink);
            }
            cursor.* += 1;
        }
        // Non-blocking: evict completed giant one-shot buffers (e.g. per-layer ragged PAIR1 up
        // tensors across differing max_h size classes) while keeping reusable layer scratch warm.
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

fn gdpBatch(o: *Ops, groups: []const Group, slot: usize, x: Arr, w: W.GdpW, c: *const cfg.Config, rotated: bool, do_tp_sum: bool) !Arr {
    const packed_in = if (w.in_proj) |proj| try linearMaybeRotated(o, x, proj, rotated) else null;
    const parts = if (packed_in == null) try projections(o, x, 6, .{ w.wq, w.wk, w.wv, w.wo_gate, w.w_decay, w.w_beta }) else undefined;
    return gdpBatchProjected(o, groups, slot, packed_in, parts, w, c, do_tp_sum);
}

fn gdpBatchProjected(o: *Ops, groups: []const Group, slot: usize, packed_in: ?Arr, parts: [6]Arr, w: W.GdpW, c: *const cfg.Config, do_tp_sum: bool) !Arr {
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
    var out = try linear(o, y, w.wo);
    if (do_tp_sum and tp.on()) out = try tp.sum(o, out);
    return out;
}

fn gdpForward(o: *Ops, req: *model.Request, slot: usize, x: Arr, w: W.GdpW, c: *const cfg.Config, rotated: bool, do_tp_sum: bool) !Arr {
    const packed_in = if (w.in_proj) |proj| try linearMaybeRotated(o, x, proj, rotated) else null;
    const parts = if (packed_in == null) try projections(o, x, 6, .{ w.wq, w.wk, w.wv, w.wo_gate, w.w_decay, w.w_beta }) else undefined;
    const y = try o.own(try applyGdp(req, slot, w, c, packed_in, parts));
    var out = try linear(o, y, w.wo);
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
        .wk_lora = i.wk.lora,
        .weights_proj = i.weights_proj.weight,
        .weights_proj_lora = i.weights_proj.lora,
        .wq_b = i.wq_b,
    };
}

fn indexPicks(o: *Ops, x: Arr, w: W.DsaW, index: Arr, p: c_int, dsa_cfg: cfg.DsaConfig) !?Arr {
    return @import("mistral5_index.zig").forwardWithEps(o.s, x, idxWeights(w), index, p, dsa_cfg.norm_eps);
}

fn projectQkv(o: *Ops, x: Arr, x_rot: ?Arr, w: W.DsaW) ![3]Arr {
    return if (w.qkv_proj) |proj| blk: {
        const raw_joined = if (proj.mode == .bf16)
            try mlp.linear(x, proj.weight)
        else if (x_rot != null and !proj.hasLora())
            try fast6.linearRotated(o.s, x_rot.?, proj.weight, proj.scales)
        else
            try fast6.linear(o.s, x, proj.weight, proj.scales, proj.k_offset);
        const joined = try applyLoraConsumeBase(o.s, raw_joined, x, proj.lora, null);
        defer api.free(joined);
        if (o.values.len - o.count < 3) return error.GraphTooLarge;
        const split = try mlp.splitQkv(joined);
        for (split) |a| _ = try o.own(a);
        break :blk split;
    } else try projections(o, x, 3, .{ w.wq, w.wk, w.wv });
}

pub fn attentionBatch(o: *Ops, reqs: []const *model.Request, slot: usize, x: Arr, w: W.DsaW, dsa_cfg: cfg.DsaConfig) !Arr {
    var buf: [model.max_batch]Group = undefined;
    return attentionGroupsImpl(o, try singleRows(reqs, &buf, api.getShape(x)), slot, x, null, w, dsa_cfg, false);
}

fn attentionGroupsImpl(o: *Ops, groups: []const Group, slot: usize, x: Arr, x_rot: ?Arr, w: W.DsaW, dsa_cfg: cfg.DsaConfig, tp_attn: bool) !Arr {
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
        var res = try linear(o, out, w.wo);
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
    var res = try linear(o, out, w.wo);
    if (tp_attn and tp.on()) res = try tp.sum(o, res);
    return res;
}

pub fn attention(o: *Ops, req: *model.Request, slot: usize, pos: usize, x: Arr, w: W.DsaW, dsa_cfg: cfg.DsaConfig) !Arr {
    return attentionImpl(o, req, slot, pos, x, null, w, dsa_cfg, false);
}

fn attentionImpl(o: *Ops, req: *model.Request, slot: usize, pos: usize, x: Arr, x_rot: ?Arr, w: W.DsaW, dsa_cfg: cfg.DsaConfig, tp_attn: bool) !Arr {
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
        var res = try linear(o, y, w.wo);
        if (tp_attn and tp.on()) res = try tp.sum(o, res);
        return res;
    }
    const qkv = try projectQkv(o, x, x_rot, w);
    const y = try o.own(try @import("mistral5_attn.zig").attention(qkv[0], qkv[1], qkv[2], cache.kv, p, picks));
    var res = try linear(o, y, w.wo);
    if (tp_attn and tp.on()) res = try tp.sum(o, res);
    return res;
}

const moe_mod = @import("mistral5_moe.zig");

pub fn experts(o: *Ops, w: W.LatentMoeW, shared: Arr, shortcut: Arr, c: *const cfg.Config, stream: ?*stream_mod.StreamEngine) !moe_mod.Result {
    return expertsRotated(o, w, shared, shortcut, c, stream, false);
}

pub fn expertsRotated(o: *Ops, w: W.LatentMoeW, shared: Arr, shortcut: Arr, c: *const cfg.Config, stream: ?*stream_mod.StreamEngine, shared_rotated: bool) !moe_mod.Result {
    return expertsImpl(null, o, w, shared, null, shortcut, null, c, stream, shared_rotated, null);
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
    if (has_shared_qa or shared_rotated or down.hasLora() or up.hasLora()) return false;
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
    tp_shard: ?types.ShardInfo,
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
    const fuse_router = !w.gate.hasLora() and @TypeOf(sink) == @TypeOf(null) and (w.bank != .streamed or tp_moe) and
        t_rows >= 2 and t_rows <= 4 and moe_mod.gateRouterFits(t_rows, n_exp);
    const logits: Arr = if (fuse_router) api.none else blk_lg: {
        const raw_lg = try moe_mod.gateLogits(shortcut, w.gate.weight);
        break :blk_lg try o.own(try applyLoraConsumeBase(o.s, raw_lg, shortcut, w.gate.lora, .float32));
    };
    const fused_routes: ?[2]Arr = if (fuse_router) try moe_mod.gateLogitsRouter(shortcut, w.gate.weight, w.router_biases, eff_route_opts) else null;
    defer if (fused_routes) |r| {
        api.free(r[0]);
        api.free(r[1]);
    };
    const early_stream: ?struct { eng: *stream_mod.StreamEngine, moe_idx: usize } = blk: {
        if (@TypeOf(sink) == @TypeOf(null) and !tp_moe and w.bank == .streamed) {
            const moe_idx = w.bank.streamed;
            if (stream) |eng| if (eng.earlyRoutes(moe_idx, @intCast(t_rows), route_opts.top_k)) break :blk .{ .eng = eng, .moe_idx = moe_idx };
        }
        break :blk null;
    };
    var pending_routes: ?stream_mod.StreamEngine.PendingRoutes = null;
    defer if (pending_routes) |*p| {
        stream_mod.StreamEngine.freePendingRoutes(p);
    };
    if (early_stream) |es| {
        pending_routes = try es.eng.beginRouteHost(es.moe_idx, logits, w.router_biases, route_opts);
        try api.asyncEval(&.{ pending_routes.?.ids, pending_routes.?.weights });
    }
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
    const shared_partial = if (canFuseQuant(up, w.shared_experts.w2)) blk: {
        const qa = try mlp.activateScaledQuantized(up, c.clamp_scale, w.shared_experts.w2.k_offset);
        defer qa.deinit();
        break :blk try linearPreQuant(o, qa, w.shared_experts.w2);
    } else blk: {
        const rot_w2 = canFuseRotate(up, w.shared_experts.w2);
        const act = try self_act(o, up, c.clamp_scale, rot_w2, w.shared_experts.w2.k_offset);
        break :blk try linearMaybeRotated(o, act, w.shared_experts.w2, rot_w2);
    };
    const rot_up = w.bank != .streamed and canFuseRotate(latent, w.routed_expert_up_proj);
    var early_routes: ?stream_mod.StreamEngine.HostRoutes = null;
    defer if (early_routes) |*r| {
        if (early_stream) |es| es.eng.freeHostRoutes(r);
    };
    if (pending_routes) |*p| {
        try api.asyncEval(&.{ latent, shared_partial });
        if (early_stream) |es| early_routes = try es.eng.finishRouteHost(p);
        pending_routes = null;
    }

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
    else if (early_routes) |routes|
        try early_stream.?.eng.routedLatentFromHost(early_stream.?.moe_idx, latent, routes.ids, routes.weights, w.routed_expert_norm, c.norm_eps, route_opts)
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

fn self_act(o: *Ops, up: Arr, clamp_scale: f32, rot: bool, k_offset: KGrainOffset) !Arr {
    return o.own(try mlp.activateScaledRotated(up, clamp_scale, rot, if (rot) k_offset else .zero));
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

test "mistral5 twoMicrobatchSplit balances rows to nearest 32 and keeps both halves >= 128" {
    try std.testing.expectEqual(@as(usize, 2304), tp.flight.twoMicrobatchSplit(4598));
    try std.testing.expectEqual(@as(usize, 2304), tp.flight.twoMicrobatchSplit(4600));
    try std.testing.expectEqual(@as(usize, 128), tp.flight.twoMicrobatchSplit(256));
    try std.testing.expectEqual(@as(usize, 128), tp.flight.twoMicrobatchSplit(287));
    try std.testing.expectEqual(@as(usize, 160), tp.flight.twoMicrobatchSplit(288));
    for ([_]usize{ 256, 257, 287, 288, 300, 511, 512, 1000, 4096, 4598, 4600, 8192 }) |t| {
        const a = tp.flight.twoMicrobatchSplit(t);
        const b = t - a;
        try std.testing.expectEqual(@as(usize, 0), a % 32);
        try std.testing.expect(a >= 128 and b >= 128);
        try std.testing.expect(@abs(@as(i64, @intCast(a)) - @as(i64, @intCast(b))) <= 32);
    }
}

test "mistral5 layerPoolKeepBytes preserves zero opt-out, scales with PAIR1/MXFP4/DSA working set, and honors explicit overrides" {
    var c = std.mem.zeroes(cfg.Config);
    c.dim = 5632;
    c.hidden_dim = 12288;
    c.num_dsa_blocks = 12;
    c.gdp = .{ .n_v_heads = 20 };
    c.moe = .{ .top_k = 10, .latent_dim = 1536, .expert_hidden_dim = 7168 };

    const none_h: MoeHidden = .{};
    const p1_h: MoeHidden = .{ .pair1_h = 7168 };
    const rag_h: MoeHidden = .{ .ragged_h = 7168 };
    const base: u64 = 384 << 20;

    try std.testing.expectEqual(@as(u64, 0), layerPoolKeepBytes(0, 4598, 0, &c, rag_h, true, null));
    try std.testing.expectEqual(@as(u64, 0), layerPoolKeepBytes(0, 4598, 16384, &c, p1_h, true, 16 << 30));
    // Narrow 64-row prefill stays at base floor (384 MiB).
    try std.testing.expectEqual(base, layerPoolKeepBytes(base, 64, 0, &c, none_h, false, null));
    try std.testing.expectEqual(base, layerPoolKeepBytes(base, 64, 0, &c, rag_h, false, null));
    try std.testing.expectEqual(base, layerPoolKeepBytes(base, 64, 0, &c, p1_h, false, null));
    // Warm 16k + 2k suffix on ragged MXFP4 includes ragged hidden + DSA indexer scores (> 1 GiB).
    const warm_rag = layerPoolKeepBytes(base, 2268, 16384, &c, rag_h, true, 180 << 30);
    const cold_rag_2k = layerPoolKeepBytes(base, 2268, 0, &c, rag_h, true, 180 << 30);
    try std.testing.expect(warm_rag > cold_rag_2k);
    try std.testing.expect(warm_rag >= (1024 << 20));
    // Wide 8k two-microbatch chunk on ragged MXFP4 exceeds old 2 GiB cap (up to 6 GiB) so reusable
    // hidden/pairs/DSA/GDP buffers stay warm across all 52 layers.
    const wide_rag_8k = layerPoolKeepBytes(base, 8192, 8192, &c, rag_h, true, 180 << 30);
    try std.testing.expect(wide_rag_8k > (3072 << 20));
    try std.testing.expect(wide_rag_8k <= (6144 << 20));
    // PAIR1 STQ (pair1_h = 7168) scales above 2 GiB on 4.6k and stays capped at 6 GiB on two_mb 16k.
    const wide_pair1 = layerPoolKeepBytes(base, 4598, 0, &c, p1_h, true, 180 << 30);
    try std.testing.expect(wide_pair1 > (2048 << 20));
    try std.testing.expectEqual(@as(u64, 6144 << 20), layerPoolKeepBytes(base, 16384, 0, &c, p1_h, true, 180 << 30));
    // Explicit SUSHI_OFFLEDGER_POOL_KEEP_MB > max_keep is NEVER clamped down below base_keep.
    const explicit_4g: u64 = 4096 << 20;
    try std.testing.expectEqual(explicit_4g, layerPoolKeepBytes(explicit_4g, 2048, 0, &c, none_h, false, 180 << 30));
    // Tight headroom clamps safely to pool_limit / 3 (with base_keep floor) for both MXFP4 and PAIR1.
    try std.testing.expectEqual(@as(u64, 512 << 20), layerPoolKeepBytes(base, 4598, 0, &c, rag_h, true, 1536 << 20));
    try std.testing.expectEqual(base, layerPoolKeepBytes(base, 4598, 0, &c, p1_h, true, 900 << 20));
}

test "mistral5 maxMoeHidden extracts resident PAIR1, canonical ragged MXFP4, dense, and streamed fallback" {
    var c = std.mem.zeroes(cfg.Config);
    c.moe = .{ .expert_hidden_dim = 7168 };

    var b_none: W.BlockW = undefined;
    b_none.ffn = .none;
    var b_p1_a: W.BlockW = undefined;
    b_p1_a.ffn = .{ .moe = undefined };
    b_p1_a.ffn.moe.bank = .{ .pair1 = .{ .experts = 256, .width = 1536, .max_h = 6912, .canonical_h = 7168 } };
    var b_rag: W.BlockW = undefined;
    b_rag.ffn = .{ .moe = undefined };
    b_rag.ffn.moe.bank = .{ .ragged = std.mem.zeroes(@import("mistral5_lossless_kernels.zig").RaggedBank) };
    b_rag.ffn.moe.bank.ragged.max_h = 5376;
    b_rag.ffn.moe.bank.ragged.canonical_h = 7168;
    var b_streamed: W.BlockW = undefined;
    b_streamed.ffn = .{ .moe = undefined };
    b_streamed.ffn.moe.bank = .{ .streamed = 0 };

    try std.testing.expectEqual(MoeHidden{}, maxMoeHidden(&.{b_none}, &c));
    try std.testing.expectEqual(MoeHidden{ .pair1_h = 7168 }, maxMoeHidden(&.{ b_none, b_p1_a }, &c));
    try std.testing.expectEqual(MoeHidden{ .ragged_h = 7168 }, maxMoeHidden(&.{ b_none, b_rag }, &c));
    try std.testing.expectEqual(MoeHidden{ .ragged_h = 7168 }, maxMoeHidden(&.{b_streamed}, &c));
    c.pack = .{ .expert_format = .pair1 };
    try std.testing.expectEqual(MoeHidden{ .pair1_h = 7168 }, maxMoeHidden(&.{b_streamed}, &c));
}

test "mistral5 split FFN AllReduce env parser and row threshold" {
    try std.testing.expectEqual(@as(u32, 5), parseSplitFfnArMinRows(null));
    try std.testing.expectEqual(@as(u32, 5), parseSplitFfnArMinRows(""));
    try std.testing.expectEqual(@as(u32, 5), parseSplitFfnArMinRows("   "));
    try std.testing.expectEqual(@as(u32, 5), parseSplitFfnArMinRows("bogus"));
    try std.testing.expectEqual(@as(u32, 0), parseSplitFfnArMinRows("0"));
    try std.testing.expectEqual(@as(u32, 1), parseSplitFfnArMinRows("1"));
    try std.testing.expectEqual(@as(u32, 4), parseSplitFfnArMinRows(" 4\n"));
    try std.testing.expect(!shouldSplitFfnAr(1, 0));
    try std.testing.expect(!shouldSplitFfnAr(16, 0));
    try std.testing.expect(!shouldSplitFfnAr(0, 1));
    try std.testing.expect(shouldSplitFfnAr(1, 1));
    try std.testing.expect(!shouldSplitFfnAr(4, 5));
    try std.testing.expect(shouldSplitFfnAr(5, 5));
    try std.testing.expect(shouldSplitFfnAr(16, 5));
}

test "mistral5_lora GPU: 0-ULP zero-B identity, analytical BF16+FP32 delta, 3D sole in-place, and 0 late PSOs" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const lora_rt_mod = @import("../lora_rt.zig");
    const tensor_core = @import("../tensor/core.zig");
    const al = std.testing.allocator;
    const k: usize = 1024;
    const n: usize = 128;
    const r: usize = 4;

    var prng = std.Random.DefaultPrng.init(0xA5A5_1214);
    const rng = prng.random();

    const w_f32 = try al.alloc(f32, n * k);
    defer al.free(w_f32);
    for (w_f32) |*v| v.* = (rng.float(f32) - 0.5) * 0.1;
    const w_arr_f32 = try api.newData(w_f32.ptr, &.{ @intCast(n), @intCast(k) }, .float32);
    defer api.free(w_arr_f32);
    const w_bf16 = try api.astype(w_arr_f32, .bfloat16);
    defer api.free(w_bf16);

    const a_f32 = try al.alloc(f32, r * k);
    defer al.free(a_f32);
    for (a_f32) |*v| v.* = (rng.float(f32) - 0.5) * 0.25;
    const a_arr = try api.newData(a_f32.ptr, &.{ @intCast(r), @intCast(k) }, .float32);
    defer api.free(a_arr);

    const b_zero = try api.zeros(&.{ @intCast(r), @intCast(n) }, .float32);
    defer api.free(b_zero);

    const b_f32 = try al.alloc(f32, r * n);
    defer al.free(b_f32);
    for (b_f32) |*v| v.* = (rng.float(f32) - 0.5) * 0.25;
    const b_arr = try api.newData(b_f32.ptr, &.{ @intCast(r), @intCast(n) }, .float32);
    defer api.free(b_arr);

    try lora_rt_mod.warmLoraPipelines(s, .bfloat16, .float32, .trainer, true, true);
    const late0 = tensor_core.testPtrs().pipelines_late.*;

    for ([_]usize{ 1, 70 }) |rows| {
        const x_f32 = try al.alloc(f32, rows * k);
        defer al.free(x_f32);
        for (x_f32) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;
        const x_arr_f32 = try api.newData(x_f32.ptr, &.{ @intCast(rows), @intCast(k) }, .float32);
        defer api.free(x_arr_f32);
        const x_bf16 = try api.astype(x_arr_f32, .bfloat16);
        defer api.free(x_bf16);

        const dl_stock: W.DenseLin = .{ .weight = w_bf16, .mode = .bf16 };
        const dl_zero: W.DenseLin = .{
            .weight = w_bf16,
            .mode = .bf16,
            .lora = .{ .a_t = a_arr, .b = b_zero, .scale = 2.0, .round = .trainer },
        };
        const dl_active: W.DenseLin = .{
            .weight = w_bf16,
            .mode = .bf16,
            .lora = .{ .a_t = a_arr, .b = b_arr, .scale = 2.0, .round = .trainer },
        };

        var o0: Ops = .{ .s = s };
        defer o0.deinit();
        var o1: Ops = .{ .s = s };
        defer o1.deinit();
        var o2: Ops = .{ .s = s };
        defer o2.deinit();

        const y_stock = try linear(&o0, x_bf16, dl_stock);
        const y_zero = try linear(&o1, x_bf16, dl_zero);
        const y_active = try linear(&o2, x_bf16, dl_active);

        const s_bits = try api.data(u16, y_stock);
        const z_bits = try api.data(u16, y_zero);
        const a_bits = try api.data(u16, y_active);
        try std.testing.expectEqualSlices(u16, s_bits, z_bits);
        var any_diff = false;
        for (s_bits, a_bits) |sb, ab| {
            if (sb != ab) any_diff = true;
        }
        try std.testing.expect(any_diff);

        // Also test 3D `lora_rt.applyLoraConsumeBase` (`[1, rows, n]`) and `.float32` base (`gateLogits`/`lmHead`).
        const base3 = try api.zeros(&.{ 1, @intCast(rows), @intCast(n) }, .bfloat16);
        const x3 = try api.reshape(x_bf16, &.{ 1, @intCast(rows), @intCast(k) });
        defer api.free(x3);
        const y3 = try lora_rt_mod.applyLoraConsumeBase(s, base3, x3, .{
            .a_t = a_arr,
            .b = b_arr,
            .scale = 2.0,
            .round = .trainer,
        });
        defer api.free(y3);
        try api.evalAll(&.{y3});

        const base_f32 = try api.zeros(&.{ @intCast(rows), @intCast(n) }, .float32);
        const yf = try applyLoraConsumeBase(s, base_f32, x_bf16, dl_active.lora, .float32);
        defer api.free(yf);
        try api.evalAll(&.{yf});
    }

    try std.testing.expectEqual(late0, tensor_core.testPtrs().pipelines_late.*);
}

test "mistral5 experts streamed overlap path matches resident across speculative, miss-heavy, cache-biased, and wide prefill" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const al = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const E: usize = 16;
    const D: usize = 128;
    const L: usize = 64;
    const H: usize = 64;
    const shared_H: usize = 128;
    const top_k: usize = 4;

    var prng = std.Random.DefaultPrng.init(0x5150_E412);
    const rng = prng.random();

    // Write a 1-layer dense MXFP4 shard on disk and mirror it in a resident bank.
    const all_w1 = try al.alloc(u8, E * H * (L / 2));
    defer al.free(all_w1);
    const all_ws1 = try al.alloc(u8, E * H * (L / 32));
    defer al.free(all_ws1);
    const all_w2 = try al.alloc(u8, E * L * (H / 2));
    defer al.free(all_w2);
    const all_ws2 = try al.alloc(u8, E * L * (H / 32));
    defer al.free(all_ws2);
    rng.bytes(all_w1);
    rng.bytes(all_w2);
    for (all_ws1) |*v| v.* = 124 + (rng.int(u8) % 5);
    for (all_ws2) |*v| v.* = 124 + (rng.int(u8) % 5);

    {
        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(al);
        var idx: std.ArrayList(u8) = .empty;
        defer idx.deinit(al);
        var payload: std.ArrayList(u8) = .empty;
        defer payload.deinit(al);
        try hdr.append(al, '{');
        try idx.appendSlice(al, "{\"weight_map\":{");
        var first = true;
        var key_buf: [128]u8 = undefined;
        for (0..E) |e| {
            const parts = [_]struct { suffix: []const u8, rows: usize, cols: usize, bytes: []const u8 }{
                .{ .suffix = "w1.weight", .rows = H, .cols = L / 2, .bytes = all_w1[e * H * (L / 2) ..][0 .. H * (L / 2)] },
                .{ .suffix = "w1.weight_scale", .rows = H, .cols = L / 32, .bytes = all_ws1[e * H * (L / 32) ..][0 .. H * (L / 32)] },
                .{ .suffix = "w2.weight", .rows = L, .cols = H / 2, .bytes = all_w2[e * L * (H / 2) ..][0 .. L * (H / 2)] },
                .{ .suffix = "w2.weight_scale", .rows = L, .cols = H / 32, .bytes = all_ws2[e * L * (H / 32) ..][0 .. L * (H / 32)] },
            };
            for (parts) |p| {
                const key = try std.fmt.bufPrint(&key_buf, "layers.0.experts.{d}.{s}", .{ e, p.suffix });
                const start = payload.items.len;
                try payload.appendSlice(al, p.bytes);
                const end = payload.items.len;
                if (!first) {
                    try hdr.append(al, ',');
                    try idx.append(al, ',');
                }
                first = false;
                try hdr.print(al, "\"{s}\":{{\"dtype\":\"U8\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ key, p.rows, p.cols, start, end });
                try idx.print(al, "\"{s}\":\"dense-00001.safetensors\"", .{key});
            }
        }
        try hdr.append(al, '}');
        try idx.appendSlice(al, "}}");
        var file_bytes: std.ArrayList(u8) = .empty;
        defer file_bytes.deinit(al);
        var hdr_len: [8]u8 = undefined;
        std.mem.writeInt(u64, &hdr_len, hdr.items.len, .little);
        try file_bytes.appendSlice(al, &hdr_len);
        try file_bytes.appendSlice(al, hdr.items);
        try file_bytes.appendSlice(al, payload.items);
        try tmp.dir.writeFile(io, .{ .sub_path = "dense-00001.safetensors", .data = file_bytes.items });
        try tmp.dir.writeFile(io, .{ .sub_path = types.index_name, .data = idx.items });
    }
    const model_dir = try std.fmt.allocPrint(al, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer al.free(model_dir);

    var c = cfg.Config{
        .dim = D,
        .n_sublayers = 1,
        .n_blocks = 1,
        .head_dim = 256,
        .hidden_dim = shared_H,
        .n_heads = 4,
        .n_kv_heads = 1,
        .norm_eps = 1e-5,
        .vocab_size = 64,
        .max_pos = 1024,
        .clamp_scale = 16.0,
        .unemb_fp32 = true,
        .wide_res = .{},
        .gdp = .{},
        .dsa = .{},
        .moe = .{ .num_experts = E, .top_k = top_k, .expert_hidden_dim = H, .latent_dim = L, .bias_on_score = true, .routed_scale = 2.5 },
        .mtp = null,
        .pack = null,
        .num_dsa_blocks = 1,
        .num_moe_blocks = 1,
    };
    c.layers_buf[0] = .{ .block_idx = 0, .mixer = .full_attention, .ffn = .moe, .has_indexer = true, .mixer_sublayer = 0, .ffn_sublayer = 0 };

    const makeBf16 = struct {
        fn build(alloc: std.mem.Allocator, r: std.Random, shape: []const c_int, scale: f32) !Arr {
            var n: usize = 1;
            for (shape) |dim| n *= @intCast(dim);
            const f = try alloc.alloc(f32, n);
            defer alloc.free(f);
            for (f) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
            const fa = try api.newData(f.ptr, shape, .float32);
            defer api.free(fa);
            return api.astype(fa, .bfloat16);
        }
    }.build;

    const res_w1 = try api.newData(all_w1.ptr, &.{ E, H, L / 2 }, .uint8);
    defer api.free(res_w1);
    const res_ws1 = try api.newData(all_ws1.ptr, &.{ E, H, L / 32 }, .uint8);
    defer api.free(res_ws1);
    const res_w2 = try api.newData(all_w2.ptr, &.{ E, L, H / 2 }, .uint8);
    defer api.free(res_w2);
    const res_ws2 = try api.newData(all_ws2.ptr, &.{ E, L, H / 32 }, .uint8);
    defer api.free(res_ws2);

    const gate_w = try makeBf16(al, rng, &.{ E, D }, 0.25);
    defer api.free(gate_w);
    const down_w = try makeBf16(al, rng, &.{ L, D }, 0.25);
    defer api.free(down_w);
    const up_w = try makeBf16(al, rng, &.{ D, L }, 0.25);
    defer api.free(up_w);
    const norm_w = try makeBf16(al, rng, &.{L}, 0.5);
    defer api.free(norm_w);
    const sh_w1 = try makeBf16(al, rng, &.{ shared_H, D }, 0.25);
    defer api.free(sh_w1);
    const sh_w2 = try makeBf16(al, rng, &.{ D, shared_H }, 0.25);
    defer api.free(sh_w2);
    var bias_host: [E]f32 = undefined;
    for (&bias_host, 0..) |*v, i| v.* = if (i < 4) 10.0 - @as(f32, @floatFromInt(i)) else -2.0;
    const bias_hit = try api.newData(&bias_host, &.{E}, .float32);
    defer api.free(bias_hit);
    for (&bias_host, 0..) |*v, i| v.* = if (i >= 4 and i < 8) 10.0 - @as(f32, @floatFromInt(i - 4)) else -2.0;
    const bias_miss = try api.newData(&bias_host, &.{E}, .float32);
    defer api.free(bias_miss);

    const engine = try stream_mod.StreamEngine.init(al, io, model_dir, &c, 4, 0);
    defer engine.deinit();

    var w_stream: W.LatentMoeW = .{
        .shortcut_moe_pre_norm = null,
        .shortcut_read_logit = null,
        .gate = .{ .weight = gate_w, .mode = .bf16 },
        .router_biases = bias_hit,
        .routed_expert_down_proj = .{ .weight = down_w, .mode = .bf16 },
        .routed_expert_up_proj = .{ .weight = up_w, .mode = .bf16 },
        .routed_expert_norm = norm_w,
        .shared_experts = .{
            .w1 = .{ .weight = sh_w1, .mode = .bf16 },
            .w2 = .{ .weight = sh_w2, .mode = .bf16 },
        },
        .bank = .{ .streamed = 0 },
    };
    var w_res = w_stream;
    w_res.bank = .{ .dense = .{ .w1 = res_w1, .w1_scale = res_ws1, .w2 = res_w2, .w2_scale = res_ws2 } };

    const checkParity = struct {
        fn run(a: Arr, b: Arr) !void {
            try api.evalAll(&.{ a, b });
            const da = try api.data(u16, a);
            const db = try api.data(u16, b);
            try std.testing.expectEqual(da.len, db.len);
            for (da, db) |xa, xb| {
                const va: f32 = @bitCast(@as(u32, xa) << 16);
                const vb: f32 = @bitCast(@as(u32, xb) << 16);
                try std.testing.expect(std.math.isFinite(va) and std.math.isFinite(vb));
                try std.testing.expect(@abs(va - vb) < 1e-3);
            }
        }
    }.run;

    // 1. T=1 initial hit (cache holds {0,1,2,3}): unbiased speculative path (`earlyRoutes == false`).
    {
        const sh = try makeBf16(al, rng, &.{ 1, D }, 0.5);
        defer api.free(sh);
        const sc = try makeBf16(al, rng, &.{ 1, D }, 0.5);
        defer api.free(sc);
        try std.testing.expect(!engine.earlyRoutes(0, 1, top_k));
        var o_st: Ops = .{ .s = s };
        defer o_st.deinit();
        var o_re: Ops = .{ .s = s };
        defer o_re.deinit();
        engine.beginForward();
        const got = try experts(&o_st, w_stream, sh, sc, &c, engine);
        const ref = try experts(&o_re, w_res, sh, sc, &c, null);
        try checkParity(ref.routed, got.routed);
        try checkParity(ref.shared, got.shared);
        engine.finishForward();
        try std.testing.expectEqual(@as(u64, 1), engine.spec_hits);
        try std.testing.expect(!engine.earlyRoutes(0, 1, top_k));
    }

    // 2. T=1 miss ({4,5,6,7}): spec redo fills misses and marks `prefer_early = true`.
    w_stream.router_biases = bias_miss;
    w_res.router_biases = bias_miss;
    {
        const sh = try makeBf16(al, rng, &.{ 1, D }, 0.5);
        defer api.free(sh);
        const sc = try makeBf16(al, rng, &.{ 1, D }, 0.5);
        defer api.free(sc);
        var o_st: Ops = .{ .s = s };
        defer o_st.deinit();
        var o_re: Ops = .{ .s = s };
        defer o_re.deinit();
        engine.beginForward();
        const got = try experts(&o_st, w_stream, sh, sc, &c, engine);
        const ref = try experts(&o_re, w_res, sh, sc, &c, null);
        try checkParity(ref.routed, got.routed);
        try checkParity(ref.shared, got.shared);
        engine.finishForward();
        try std.testing.expectEqual(@as(u64, 1), engine.spec_redos);
        try std.testing.expect(engine.earlyRoutes(0, 1, top_k));
    }

    // 3. T=1 follow-up hit ({4,5,6,7}): takes `earlyRoutes == true` overlap path and resets `prefer_early = false`.
    {
        const sh = try makeBf16(al, rng, &.{ 1, D }, 0.5);
        defer api.free(sh);
        const sc = try makeBf16(al, rng, &.{ 1, D }, 0.5);
        defer api.free(sc);
        try std.testing.expect(engine.earlyRoutes(0, 1, top_k));
        const spec_before = engine.spec_hits;
        var o_st: Ops = .{ .s = s };
        defer o_st.deinit();
        var o_re: Ops = .{ .s = s };
        defer o_re.deinit();
        engine.beginForward();
        const got = try experts(&o_st, w_stream, sh, sc, &c, engine);
        const ref = try experts(&o_re, w_res, sh, sc, &c, null);
        try checkParity(ref.routed, got.routed);
        try checkParity(ref.shared, got.shared);
        engine.finishForward();
        try std.testing.expectEqual(spec_before, engine.spec_hits);
        try std.testing.expect(!engine.earlyRoutes(0, 1, top_k));
    }

    // 4. T=1 cache-biased decode: `prefer_early == false`, yet `earlyRoutes == true` because bias disables speculation.
    engine.bias_ctrl.target_delta = 0.5;
    try std.testing.expect(engine.earlyRoutes(0, 1, top_k));
    {
        const sh = try makeBf16(al, rng, &.{ 1, D }, 0.5);
        defer api.free(sh);
        const sc = try makeBf16(al, rng, &.{ 1, D }, 0.5);
        defer api.free(sc);
        var o_st: Ops = .{ .s = s };
        defer o_st.deinit();
        engine.beginForward();
        const got = try experts(&o_st, w_stream, sh, sc, &c, engine);
        try api.evalAll(&.{ got.routed, got.shared });
        engine.finishForward();
        try std.testing.expectEqualSlices(c_int, &.{ 1, D }, api.getShape(got.routed));
    }
    engine.bias_ctrl.target_delta = 0;

    // 5. Wide prefill T=16 (unbiased, multi-wave + split hits/misses): `earlyRoutes == true` overlap path matches resident.
    for (&bias_host) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    const bias_rand = try api.newData(&bias_host, &.{E}, .float32);
    defer api.free(bias_rand);
    w_stream.router_biases = bias_rand;
    w_res.router_biases = bias_rand;
    {
        const sh = try makeBf16(al, rng, &.{ 16, D }, 0.5);
        defer api.free(sh);
        const sc = try makeBf16(al, rng, &.{ 16, D }, 0.5);
        defer api.free(sc);
        try std.testing.expect(engine.earlyRoutes(0, 16, top_k));
        var o_st: Ops = .{ .s = s };
        defer o_st.deinit();
        var o_re: Ops = .{ .s = s };
        defer o_re.deinit();
        engine.beginForward();
        const got = try experts(&o_st, w_stream, sh, sc, &c, engine);
        const ref = try experts(&o_re, w_res, sh, sc, &c, null);
        try checkParity(ref.routed, got.routed);
        try checkParity(ref.shared, got.shared);
        engine.finishForward();
    }
}
