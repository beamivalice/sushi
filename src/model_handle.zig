//! The engine's handle on a loaded model: the per-request `ForwardCtx` and the operations that dispatch over the
//! loaded arch through the registry. The trunk math lives in `trunk.zig`.
const mlx = @import("tensor.zig");
const trunk_types = @import("trunk_types.zig");
const trunk = @import("trunk.zig");
const Trunk = trunk.Trunk;
const ModelConfig = @import("model.zig").ModelConfig;
const arch_forward = @import("arch/handle.zig");
const arch_prefix = @import("arch/prefix_aux.zig");
const arch_life = @import("arch/handle.zig");
const arch_request = @import("arch/handle.zig");
const arch_state = @import("arch/handle.zig");

pub const CaptureLayers = trunk_types.CaptureLayers;
pub const ForwardCtx = trunk_types.ForwardCtx;
pub const MacroCapture = trunk_types.MacroCapture;
pub const PrefilledRow = trunk_types.PrefilledRow;

// ── The loaded model's operations: each dispatches over the arch the model was loaded as ──

/// Default forward context, routing through the Trunk's own state.
/// Used by the single-slot legacy path and by Phase-2 prefill on a slot
/// that has had its KVCache temporarily swapped onto the Trunk.
pub fn defaultCtx(self: *Trunk) ForwardCtx {
    return .{
        .cache = &self.cache,
        .moe_seq_offset = &self.moe_seq_offset,
        .ssm_entries = self.ssm_entries,
        .capture_hidden = null,
        .vision_embeddings = self.vision_embeddings,
        .arch_ctx = arch_state.ctxOf(&self.arch_state),
    };
}

/// The stream the sampler and the token arrays run on after a forward: the engine's for a load whose decode runs
/// there, else the stream the model forwards on.
pub fn outStream(self: *const Trunk) mlx.mlx_stream {
    return arch_state.outStream(self, self.s);
}

/// `arch_state.setLayerCapture` on `ctx`, for a caller that reaches the engine only through this file.
pub fn setLayerCapture(cfg: *const ModelConfig, ctx: *ForwardCtx, input: ?mlx.mlx_array, skip_ple: bool) void {
    arch_state.setLayerCapture(cfg, &ctx.arch_ctx, input, skip_ple);
}

/// Whether this model is single-flight at admission (`slot_admission.modelExclusiveDecode`).
pub fn ownsModuleDecodeState(self: *const Trunk) bool {
    return arch_request.ownsModuleDecodeState(arch_life.handleOf(@constCast(self)));
}

/// A streamed expert engine is read-only per-model state every slot reads; so may an arch's own state be
/// (`arch_state.sharesReadonly`).
pub fn sharesModuleReadonlyState(self: *const Trunk) bool {
    if (self.expert_stream != null) return true;
    return arch_state.sharesReadonly(&self.arch_state);
}

/// Spec wiring class: module archs run only their OWN MTP head
/// (`moduleStateSpecRollback`), PLD/drafters stay off — unmeasured there.
/// Covers both the owned and the shared-readonly lists so a shared arch
/// does not fall onto the generic wiring and pick up PLD by default.
pub fn moduleSpecWiring(self: *const Trunk) bool {
    return self.ownsModuleDecodeState() or self.sharesModuleReadonlyState();
}

/// Can this arch's MODULE-owned decode state be rolled back across a
/// speculative verify?
///
/// This is what `ownsModuleDecodeState` actually stood in for: the reason
/// module-owned archs had every spec mode forced off is that a rejected
/// draft tail cannot be rewound, not the ownership itself. An arch earns
/// a true here by shipping per-position state capture plus a rewind,
/// pinned against fresh forwards at every accepted count. dsv4 cannot:
/// its rings and compressed caches have no per-position capture, and it
/// has DSpark for drafting anyway.
pub fn moduleStateSpecRollback(self: *const Trunk) bool {
    return arch_state.specRollsBack(&self.arch_state);
}

/// Is this arch's MTP head the checkpoint's OWN trained layer AND measured
/// no-worse-than-serial across the whole context ladder on this family?
///
/// `defaultEnableMtp`'s `is_moe` caution is about a BOLTED-ON sidecar
/// paying expert routing in a verify it was never designed around. It does
/// not describe a head that ships inside the checkpoint — dsv4's DSpark
/// stages already get the same exemption through `dsv4_stages`.
///
/// The bar for adding an arch here is a MEASUREMENT, not the head's
/// provenance: no losing cell on the context ladder against the same
/// model's serial decode, on prompt text that is not trivially draftable.
pub fn nativeMoeMtpHeadMeasured(self: *const Trunk) bool {
    _ = self;
    return false;
}

pub fn forward(self: *Trunk, token_ids: mlx.mlx_array) !mlx.mlx_array {
    var ctx = self.defaultCtx();
    return self.forwardWith(&ctx, token_ids);
}

pub fn forwardWith(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
    // A packed prefill already ran this span jointly (`forwardQwen4PrefillRows`): the trunk does not run again, the
    // span's logits and captured hiddens are read from the row. Only `PrefillJob` chunk/tail forwards arm `ctx.prefilled`.
    if (ctx.prefilled) |row| {
        const shape = mlx.getShape(token_ids);
        const seq: usize = if (shape.len == 0) 1 else @intCast(shape[shape.len - 1]);
        return row.take(ctx, seq);
    }
    // A decode or verify forward past its cache's capacity grows it here, a layer per eval, not inside its graph: the KV
    // cache's buffers, then an arch's history buffers.
    // A prefill chunk takes its reservation (`KVCache.reserve`) at the first grow and is left to it.
    const shape = mlx.getShape(token_ids);
    const rows: usize = if (shape.len == 0) 1 else @intCast(shape[shape.len - 1]);
    if (rows <= grow_ahead_rows) {
        try ctx.cache.growAhead(rows, self.s);
        try arch_prefix.aux.growQsaHistoryAhead(ctx.ssm_entries, rows, self.s);
    }
    return arch_forward.forward(arch_life.handleOf(self), ctx, token_ids);
}

/// The widest forward `forwardWith` grows the cache ahead of: past a verify block's rows it is a prefill chunk.
const grow_ahead_rows = 64;

/// Project a hidden state through the trunk's lm_head, dense (no argmax
/// prune), used for draft-head logits (bare Linear, no softcap / output_multiplier).
pub fn lmHeadForDraft(self: *const Trunk, x: mlx.mlx_array) !mlx.mlx_array {
    return arch_forward.lmHeadForDraft(arch_life.handleOf(@constCast(self)), x);
}

/// Frees the model: the arch's own state first, then the trunk's.
pub fn deinit(self: *Trunk) void {
    arch_life.deinit(arch_life.handleOf(self));
}

/// Empties every cache for a new request.
pub fn resetCache(self: *Trunk) !void {
    return arch_life.resetCache(arch_life.handleOf(self));
}

/// Pre-faults the weights and compiles the first-touch kernels before the first request.
pub fn warmup(self: *Trunk) !void {
    return arch_life.warmup(arch_life.handleOf(self));
}
