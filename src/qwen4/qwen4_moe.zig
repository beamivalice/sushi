//! Tier 1 MoE/FFN leaf for Flash-Next (`qwen4_exp`): MTP-row MoE + shared-expert gate tail,
//! dense-row MLP helper, and deferred streamed-expert verification & rollback state.
//! Disjoint from `qwen4_attn.zig` and `qwen4_mtp.zig`.

const sushi_trellis = @import("sushi_trellis");
const mlx = @import("../tensor.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_hc = @import("qwen4_hc.zig");

const Trunk = trunk_mod.Trunk;
const DenseMlpWeights = trunk_mod.DenseMlpWeights;
const MoeLayerWeights = trunk_mod.MoeLayerWeights;
const MoeMlpWeights = trunk_mod.MoeMlpWeights;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const HcPending = qwen4_hc.HcPending;
const expert_trellis_kernels = sushi_trellis.kernels;
const log = trunk_mod.log;
const standinRef = trunk_mod.standinRef;
const qwen4Standin = qwen4_common.qwen4Standin;

pub var expert_deferred_layers: u64 = 0;
pub var expert_deferred_rollbacks: u64 = 0;

/// The shared-expert gate tail for merged `[N, S]` rows: the router folds its gate logit to 1-D
/// `[B*S]` while the expert sum and the shared down projection are 3-D `[B, S, hidden]`, and
/// broadcasting the two is a shape error. Reshape the logit to `[B, S, 1]` (a no-op for 3-D input).
pub fn sharedGateTailRows(self: *Trunk, expert_sum: mlx.mlx_array, gate_logit: mlx.mlx_array, down: mlx.mlx_array) !mlx.mlx_array {
    const gl_shape = mlx.getShape(gate_logit);
    if (gl_shape.len == 1) {
        const es_shape = mlx.getShape(expert_sum);
        if (es_shape.len == 3 and gl_shape[0] == es_shape[0] * es_shape[1]) {
            var gl3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gl3);
            try mlx.check(mlx.mlx_reshape(&gl3, gate_logit, &[_]c_int{ es_shape[0], es_shape[1], 1 }, 3, self.s));
            return self.moeSharedGateTail(expert_sum, gl3, down);
        }
    }
    return self.moeSharedGateTail(expert_sum, gate_logit, down);
}

pub fn mtpMoeRows(self: *Trunk, x: mlx.mlx_array, mw: *const MoeMlpWeights) !mlx.mlx_array {
    if (self.config.expert_layout == .trellis_k4) {
        if (expert_trellis_kernels.usesPrefillArm(expert_trellis_kernels.rowsOfShape(mlx.getShape(x))))
            return error.TrellisMtpRowsExceedDecode;
    }
    if (mw.shared_expert_gate == .absent or qwen4Standin().moe_shared) return self.moeMLP(x, mw);
    var routed = mw.*;
    routed.shared_expert_gate = .absent;
    routed.shared_gate_vec = .{ .ctx = null };
    const expert_sum = try self.moeMLP(x, &routed);
    defer _ = mlx.mlx_array_free(expert_sum);
    const down = (try self.moeSharedDown(.mtp_rows, x, mw, &.{})).?;
    defer _ = mlx.mlx_array_free(down);
    const gate_logit = try self.mtpProjectionRows(x, &mw.shared_expert_gate, false);
    defer _ = mlx.mlx_array_free(gate_logit);
    return sharedGateTailRows(self, expert_sum, gate_logit, down);
}

/// Flash-Next MoE + shared-expert forward with optional Cooler-native loop LoRAs:
/// - `mlp.gate.lora_proj` added onto router logits BEFORE top-k (`router_override`)
/// - `mlp.shared_expert.{gate_proj, up_proj}` sharing ONE stacked `loraDown` on `x` with `mlp.gate.lora_proj`
/// - `mlp.shared_expert.down_proj` on the SwiGLU activation
/// Zero overhead when `lora == null or !lora.?.hasAnyMoe()`.
pub const MoeStreamArg = struct {
    ctx: *trunk_mod.ForwardCtx,
    layer: u16,
    deferred: ?*?Trunk.StreamMoe = null,
};

pub fn moeMlpWithLora(
    self: *Trunk,
    x: mlx.mlx_array,
    mw: *const MoeMlpWeights,
    stream_ctx: ?MoeStreamArg,
    lora: ?*const qwen4_common.LayerLoraGpu,
) !mlx.mlx_array {
    return moeMlpWithLoraMode(self, x, mw, stream_ctx, lora, false);
}

/// `moeMlpWithLora` stating whether `x` is joined decode/verify rows (`moeRowsWithLora`): a router LoRA with the
/// shared expert's own LoRA path says nothing of the row count, so a wide prefill keeps the prefill expert kernels.
fn moeMlpWithLoraMode(
    self: *Trunk,
    x: mlx.mlx_array,
    mw: *const MoeMlpWeights,
    stream_ctx: ?MoeStreamArg,
    lora: ?*const qwen4_common.LayerLoraGpu,
    verify_rows: bool,
) !mlx.mlx_array {
    const l = lora orelse {
        return if (stream_ctx) |sc|
            self.moeMLP2WithRouter(x, x, mw, null, false, .{ .ctx = sc.ctx, .layer = sc.layer, .deferred = sc.deferred }, null)
        else
            self.moeMLP(x, mw);
    };
    if (!l.hasAnyMoe()) {
        return if (stream_ctx) |sc|
            self.moeMLP2WithRouter(x, x, mw, null, false, .{ .ctx = sc.ctx, .layer = sc.layer, .deferred = sc.deferred }, null)
        else
            self.moeMLP(x, mw);
    }

    var mid = mlx.mlx_array_new();
    defer if (mid.ctx != null) {
        _ = mlx.mlx_array_free(mid);
    };
    if (l.hasMoeIn()) {
        mid = try qwen4_common.computeStackedMid(self.s, x, l.moe_in_a_t);
    }

    var router_override: ?mlx.mlx_array = null;
    defer if (router_override) |r| {
        _ = mlx.mlx_array_free(r);
    };
    if (l.moe_gate.present()) {
        var rl = try @import("../trunk_moe.zig").moeRouterLogits(self, x, mw);
        errdefer _ = mlx.mlx_array_free(rl);
        try qwen4_common.applyStackedMidUpInto(self.s, &rl, mid, l.moe_gate);
        router_override = rl;
    }

    const has_shared_lora = l.hasSharedMoe() and !qwen4Standin().moe_shared;
    const routed_out = if (stream_ctx) |sc|
        try self.moeMLP2WithRouterMode(x, x, mw, router_override, has_shared_lora, verify_rows, .{ .ctx = sc.ctx, .layer = sc.layer, .deferred = sc.deferred }, null)
    else
        try self.moeMLP2WithRouterMode(x, x, mw, router_override, has_shared_lora, verify_rows, null, null);
    if (!has_shared_lora) return routed_out;
    defer _ = mlx.mlx_array_free(routed_out);

    const joined_was = if (verify_rows) sushi_trellis.trunk.joinedRows(true) else false;
    defer if (verify_rows) {
        _ = sushi_trellis.trunk.joinedRows(joined_was);
    };

    const stacked = try self.stackedPair(x, mw.shared_gate_up_stack);
    var shared_pair: [2]mlx.mlx_array = undefined;
    const use_shared = stacked == null and !verify_rows;
    if (use_shared) try self.qmatmulShared(x, &.{ &mw.shared_gate, &mw.shared_up }, &shared_pair);
    const sg = if (stacked) |pair| pair[0] else if (use_shared) shared_pair[0] else if (verify_rows and mw.shared_gate == .trellis)
        try self.qmatmulJoinedTrellis(x, &mw.shared_gate)
    else
        try self.qmatmul(x, &mw.shared_gate);
    defer _ = mlx.mlx_array_free(sg);
    const su = if (stacked) |pair| pair[1] else if (use_shared) shared_pair[1] else if (verify_rows and mw.shared_up == .trellis)
        try self.qmatmulJoinedTrellis(x, &mw.shared_up)
    else
        try self.qmatmul(x, &mw.shared_up);
    defer _ = mlx.mlx_array_free(su);

    const act = try applySharedGateUpSwiglu(self, sg, su, mid, l);
    defer _ = mlx.mlx_array_free(act);
    var sd = if (verify_rows and mw.shared_down == .trellis)
        try self.qmatmulJoinedTrellis(act, &mw.shared_down)
    else
        try self.qmatmul(act, &mw.shared_down);
    defer _ = mlx.mlx_array_free(sd);
    try qwen4_common.applyStandaloneLoraInto(self.s, &sd, act, l.shared_down);

    if (mw.shared_expert_gate != .absent) {
        var gate_logit = try self.moeSharedGateLogit(x, mw);
        defer _ = mlx.mlx_array_free(gate_logit);
        if (l.shared_expert_gate.present()) {
            if (mlx.getShape(gate_logit).len == 1) {
                const xsh = mlx.getShape(x);
                var gl_r = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(gl_r);
                if (xsh.len == 3) {
                    try mlx.check(mlx.mlx_reshape(&gl_r, gate_logit, &[_]c_int{ xsh[0], xsh[1], 1 }, 3, self.s));
                } else {
                    try mlx.check(mlx.mlx_reshape(&gl_r, gate_logit, &[_]c_int{ xsh[0], 1 }, 2, self.s));
                }
                _ = mlx.mlx_array_free(gate_logit);
                gate_logit = gl_r;
            }
            try qwen4_common.applyStackedMidUpInto(self.s, &gate_logit, mid, l.shared_expert_gate);
        }
        return sharedGateTailRows(self, routed_out, gate_logit, sd);
    }
    var sum = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, routed_out, sd, self.s));
    return sum;
}

/// Fuses shared-expert `gate_proj` + `up_proj` LoRA up-projections and SwiGLU into ONE Metal
/// dispatch (`loop_ops.loraUpPairSwigluStacked` / `loop_ops.loraUpPairSwiglu`), replacing
/// `applyStackedMidUpInto(sg)` + `applyStackedMidUpInto(su)` + `swiglu(sg, su)`.
pub fn applySharedGateUpSwiglu(
    self: *Trunk,
    sg: mlx.mlx_array,
    su: mlx.mlx_array,
    mid: mlx.mlx_array,
    l: *const qwen4_common.LayerLoraGpu,
) !mlx.mlx_array {
    const has_g = l.shared_gate.present();
    const has_u = l.shared_up.present();
    if (!has_g and !has_u) return self.swiglu(sg, su);

    const dt = mlx.mlx_array_dtype(sg);
    if (dt != mlx.mlx_array_dtype(su) or (dt != .bfloat16 and dt != .float16 and dt != .float32)) {
        var sg_copy = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sg_copy);
        try mlx.check(mlx.mlx_array_set(&sg_copy, sg));
        var su_copy = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(su_copy);
        try mlx.check(mlx.mlx_array_set(&su_copy, su));
        try qwen4_common.applyStackedMidUpInto(self.s, &sg_copy, mid, l.shared_gate);
        try qwen4_common.applyStackedMidUpInto(self.s, &su_copy, mid, l.shared_up);
        return self.swiglu(sg_copy, su_copy);
    }

    const sh = mlx.getShape(sg);
    const orig_ndim = sh.len;
    if (orig_ndim < 2 or orig_ndim > 3) return error.TensorShape;
    var orig_shape: [3]c_int = @splat(0);
    for (sh, 0..) |d, i| orig_shape[i] = d;
    const rows: c_int = if (orig_ndim == 3) orig_shape[0] * orig_shape[1] else orig_shape[0];
    const out_dim: c_int = orig_shape[orig_ndim - 1];

    var sg2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg2);
    var su2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(su2);
    if (orig_ndim == 3) {
        try mlx.check(mlx.mlx_reshape(&sg2, sg, &[_]c_int{ rows, out_dim }, 2, self.s));
        try mlx.check(mlx.mlx_reshape(&su2, su, &[_]c_int{ rows, out_dim }, 2, self.s));
    } else {
        try mlx.check(mlx.mlx_array_set(&sg2, sg));
        try mlx.check(mlx.mlx_array_set(&su2, su));
    }

    if (mid.ctx == null) return error.TensorShape;
    const msh = mlx.getShape(mid);
    if (msh.len != 2 or msh[0] != rows) return error.TensorShape;
    const act2: mlx.mlx_array = blk: {
        if (has_g and has_u) {
            const rg = l.shared_gate.rank;
            const ru = l.shared_up.rank;
            if (l.shared_gate.r_off < 0 or l.shared_up.r_off < 0 or
                rg > msh[1] - l.shared_gate.r_off or ru > msh[1] - l.shared_up.r_off)
            {
                return error.TensorShape;
            }
            if (l.shared_gate.r_off == 0 and l.shared_up.r_off == rg and msh[1] == rg + ru) {
                break :blk try loop_ops.loraUpPairSwigluStacked(
                    self.s,
                    sg2,
                    su2,
                    mid,
                    @intCast(rg),
                    l.shared_gate.b,
                    l.shared_up.b,
                    l.shared_gate.scale,
                    l.shared_up.scale,
                    l.shared_gate.round,
                    l.shared_up.round,
                    0.0,
                    dt,
                );
            }
            if (l.shared_up.r_off == l.shared_gate.r_off + rg) {
                var mid_gu = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mid_gu);
                try mlx.check(mlx.mlx_slice(
                    &mid_gu,
                    mid,
                    &[_]c_int{ 0, l.shared_gate.r_off },
                    2,
                    &[_]c_int{ rows, l.shared_gate.r_off + rg + ru },
                    2,
                    &[_]c_int{ 1, 1 },
                    2,
                    self.s,
                ));
                break :blk try loop_ops.loraUpPairSwigluStacked(
                    self.s,
                    sg2,
                    su2,
                    mid_gu,
                    @intCast(rg),
                    l.shared_gate.b,
                    l.shared_up.b,
                    l.shared_gate.scale,
                    l.shared_up.scale,
                    l.shared_gate.round,
                    l.shared_up.round,
                    0.0,
                    dt,
                );
            }
            var mid_g = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mid_g);
            try mlx.check(mlx.mlx_slice(
                &mid_g,
                mid,
                &[_]c_int{ 0, l.shared_gate.r_off },
                2,
                &[_]c_int{ rows, l.shared_gate.r_off + rg },
                2,
                &[_]c_int{ 1, 1 },
                2,
                self.s,
            ));
            var mid_u = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mid_u);
            try mlx.check(mlx.mlx_slice(
                &mid_u,
                mid,
                &[_]c_int{ 0, l.shared_up.r_off },
                2,
                &[_]c_int{ rows, l.shared_up.r_off + ru },
                2,
                &[_]c_int{ 1, 1 },
                2,
                self.s,
            ));
            break :blk try loop_ops.loraUpPairSwiglu(
                self.s,
                sg2,
                su2,
                mid_g,
                mid_u,
                l.shared_gate.b,
                l.shared_up.b,
                l.shared_gate.scale,
                l.shared_up.scale,
                l.shared_gate.round,
                l.shared_up.round,
                0.0,
                dt,
            );
        }
        const active_pair = if (has_g) l.shared_gate else l.shared_up;
        if (active_pair.r_off < 0 or active_pair.rank > msh[1] - active_pair.r_off) return error.TensorShape;
        var mid_one = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mid_one);
        if (active_pair.r_off == 0 and active_pair.rank == msh[1]) {
            try mlx.check(mlx.mlx_array_set(&mid_one, mid));
        } else {
            try mlx.check(mlx.mlx_slice(
                &mid_one,
                mid,
                &[_]c_int{ 0, active_pair.r_off },
                2,
                &[_]c_int{ rows, active_pair.r_off + active_pair.rank },
                2,
                &[_]c_int{ 1, 1 },
                2,
                self.s,
            ));
        }
        break :blk try loop_ops.loraUpPairSwiglu(
            self.s,
            sg2,
            su2,
            mid_one,
            mid_one,
            active_pair.b,
            active_pair.b,
            if (has_g) active_pair.scale else 0.0,
            if (has_u) active_pair.scale else 0.0,
            active_pair.round,
            active_pair.round,
            0.0,
            dt,
        );
    };
    if (orig_ndim == 2) return act2;
    defer _ = mlx.mlx_array_free(act2);
    var out3 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out3);
    try mlx.check(mlx.mlx_reshape(&out3, act2, &orig_shape, 3, self.s));
    return out3;
}

/// Joined decode/verify row MoE with optional loop LoRAs.
/// Falls straight through to `self.moeVerifyRows` with 0 overhead when `lora == null or !lora.?.hasAnyMoe()`.
pub fn moeRowsWithLora(
    self: *Trunk,
    inputs: []const mlx.mlx_array,
    mw: *const MoeMlpWeights,
    lora: ?*const qwen4_common.LayerLoraGpu,
) ![]mlx.mlx_array {
    const l = lora orelse return self.moeVerifyRows(inputs, mw);
    if (!l.hasAnyMoe()) return self.moeVerifyRows(inputs, mw);

    const vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var joined = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 1, self.s));

    const joined_out = try moeMlpWithLoraMode(self, joined, mw, null, l, true);
    defer _ = mlx.mlx_array_free(joined_out);

    const out = try self.allocator.alloc(mlx.mlx_array, inputs.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |v| _ = mlx.mlx_array_free(v);
        self.allocator.free(out);
    }
    const out_dim = mlx.getShape(joined_out)[2];
    var off: c_int = 0;
    for (inputs, out) |inp, *slot| {
        const w = mlx.getShape(inp)[1];
        slot.* = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(slot.*);
        try mlx.check(mlx.mlx_slice(slot, joined_out, &.{ 0, off, 0 }, 3, &.{ 1, off + w, out_dim }, 3, &.{ 1, 1, 1 }, 3, self.s));
        off += w;
        built += 1;
    }
    return out;
}

pub fn forwardDenseMlpRows(self: *Trunk, inputs: []const mlx.mlx_array, dw: *const DenseMlpWeights) ![]mlx.mlx_array {
    const out = try self.allocator.alloc(mlx.mlx_array, inputs.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(out);
    }
    for (inputs, out) |input, *slot| {
        slot.* = try self.denseMLP(input, dw);
        built += 1;
    }
    return out;
}

pub const DeferredQwenMoe = struct {
    moe: Trunk.StreamMoe,
    h: mlx.mlx_array,
    inj: mlx.mlx_array,

    pub fn deinit(self: *DeferredQwenMoe) void {
        self.moe.deinit();
        _ = mlx.mlx_array_free(self.h);
        _ = mlx.mlx_array_free(self.inj);
    }
};

pub fn restoreStreamH(h: *mlx.mlx_array, saved: *mlx.mlx_array) void {
    // Transfer the rollback handle so a later MLX failure leaves cleanup
    // with one live owner and needs no fallible reference allocation.
    _ = mlx.mlx_array_free(h.*);
    h.* = saved.*;
    saved.* = .{ .ctx = null };
}

pub fn verifyQwenMoe(self: *Trunk, deferred: *?DeferredQwenMoe, h: *mlx.mlx_array, pending: *?HcPending, batch: c_int, seq: c_int) !bool {
    const d = &(deferred.* orelse return true);
    // The successor owns different slabs; no cache state from its wrong route
    // is committed until this layer has been verified.
    var kept = false;
    const mw = &self.moe_layers.?[d.moe.stream_ctx.layer].mlp.moe;
    const exact = try self.finishStreamedMoe(&d.moe, mw, &kept);
    defer _ = mlx.mlx_array_free(exact);
    defer {
        d.deinit();
        deferred.* = null;
    }
    noteExpertDeferred(kept);
    if (!kept) {
        if (pending.*) |*pd| pd.deinit();
        pending.* = null;
        restoreStreamH(h, &d.h);
        const next = @as(usize, d.moe.stream_ctx.layer) + 1;
        try qwen4_hc.hcWriteOrDefer(self, h, exact, d.inj, batch, seq, self.moe_layers.?[next].hc_attn.?.inject_flat, pending);
    }
    return kept;
}

pub fn noteExpertDeferred(kept: bool) void {
    expert_deferred_layers += 1;
    if (!kept) expert_deferred_rollbacks += 1;
    if (expert_deferred_layers == 1 or expert_deferred_layers % 20_000 == 0)
        log.info("[expert-defer] verified {d} layers, rolled back {d} GDN successors\n", .{ expert_deferred_layers, expert_deferred_rollbacks });
}

pub const StreamGdnUndo = struct {
    conv: mlx.mlx_array,
    state: mlx.mlx_array,
    initialized: bool,

    pub fn init(entry: *const SSMCacheEntry) !StreamGdnUndo {
        const conv = if (entry.conv_state.ctx != null) try standinRef(entry.conv_state) else entry.conv_state;
        errdefer if (conv.ctx != null) {
            _ = mlx.mlx_array_free(conv);
        };
        const state = if (entry.ssm_state.ctx != null) try standinRef(entry.ssm_state) else entry.ssm_state;
        return .{ .conv = conv, .state = state, .initialized = entry.initialized };
    }

    pub fn restore(self: *StreamGdnUndo, entry: *SSMCacheEntry) void {
        if (entry.conv_state.ctx != null) _ = mlx.mlx_array_free(entry.conv_state);
        if (entry.ssm_state.ctx != null) _ = mlx.mlx_array_free(entry.ssm_state);
        entry.conv_state = self.conv;
        entry.ssm_state = self.state;
        entry.initialized = self.initialized;
        self.conv = .{ .ctx = null };
        self.state = .{ .ctx = null };
    }

    pub fn deinit(self: *StreamGdnUndo) void {
        if (self.conv.ctx != null) _ = mlx.mlx_array_free(self.conv);
        if (self.state.ctx != null) _ = mlx.mlx_array_free(self.state);
    }
};

pub fn streamedSuccessorSafe(layer: *const MoeLayerWeights) bool {
    return layer.attn == .linear and layer.ple == null and layer.mlp == .moe;
}
