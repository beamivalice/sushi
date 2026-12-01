//! Tier 1 MoE/FFN leaf for Flash-Next (`qwen4_exp`): MTP-row MoE + shared-expert gate tail,
//! dense-row MLP helper, and deferred streamed-expert verification & rollback state.
//! Disjoint from `qwen4_attn.zig` and `qwen4_mtp.zig`.

const sushi_exl3 = @import("sushi_exl3");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_hc = @import("qwen4_hc.zig");

const Trunk = trunk_mod.Trunk;
const DenseMlpWeights = trunk_mod.DenseMlpWeights;
const MoeLayerWeights = trunk_mod.MoeLayerWeights;
const MoeMlpWeights = trunk_mod.MoeMlpWeights;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const HcPending = qwen4_hc.HcPending;
const expert_exl3_kernels = sushi_exl3.kernels;
const log = trunk_mod.log;
const standinRef = trunk_mod.standinRef;
const qwen4Standin = qwen4_common.qwen4Standin;

pub var expert_deferred_layers: u64 = 0;
pub var expert_deferred_rollbacks: u64 = 0;

pub fn mtpMoeRows(self: *Trunk, x: mlx.mlx_array, mw: *const MoeMlpWeights) !mlx.mlx_array {
    if (self.config.expert_layout == .exl3_k4) {
        if (expert_exl3_kernels.usesPrefillArm(expert_exl3_kernels.rowsOfShape(mlx.getShape(x))))
            return error.Exl3MtpRowsExceedDecode;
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
    return self.moeSharedGateTail(expert_sum, gate_logit, down);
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
