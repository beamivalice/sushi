//! Pure-CPU Mistral 5 policy C-ABI exports (`sushi_mistral5_policy_*`).
//!
//! Exported by `mistral5_forward.o` under `-Dunits=true`, by `arch/registry.zig`'s
//! `vtableFor(.mistral5)` in monolithic/GPU tests, and by `arch/registry.zig`'s
//! `hostVtableFor(.mistral5)` in MLX-free host tests (`test-host-bills`, `test-host-core`).
const std = @import("std");
const io_util = @import("../io_util.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const checkpoint_catalog = @import("../checkpoint_catalog.zig");
const drafter_rows = @import("../drafter_rows.zig");
const expert_bias_ctrl = @import("../expert_bias/controller.zig");
const unit_call = @import("../unit_call.zig");
const types = @import("mistral5_types.zig");
const fwd_call = @import("mistral5_forward_call.zig");
const m5_model = @import("mistral5_model.zig");
const m5_load = @import("mistral5_load.zig");
const mtp = @import("mistral5_mtp.zig");
const lossless = @import("mistral5_lossless_kernels.zig");

const Trunk = trunk.Trunk;
const ModelConfig = model_mod.ModelConfig;
const CheckpointCatalog = checkpoint_catalog.CheckpointCatalog;
const ModelOpaque = types.ModelOpaque;

inline fn asModelConst(op: *const ModelOpaque) *const m5_model.Model {
    return @ptrCast(@alignCast(op));
}

pub const fns = struct {
    pub fn naxMinRows() c_int {
        return lossless.naxMinRows();
    }
    pub fn exactVerifyRows(xfm: *const Trunk) usize {
        return mtp.exactVerifyRows(xfm);
    }
    pub fn stageBlock(xfm: *const Trunk) u32 {
        return mtp.stageBlock(xfm);
    }
    pub fn stochasticDraftEnabled() bool {
        return mtp.stochasticDraftEnabled();
    }
    pub fn soloCostPriors(xfm: *const Trunk) ?drafter_rows.CostPriors {
        return mtp.soloCostPriors(xfm);
    }
    pub fn drafterDiag() drafter_rows.Diag {
        return mtp.drafterDiag();
    }
    pub fn modelHasStream(op: *const ModelOpaque) bool {
        return asModelConst(op).stream != null;
    }
    pub fn modelStreamCacheBias(op: *const ModelOpaque) f32 {
        const engine = asModelConst(op).stream orelse return 0;
        return engine.effectiveTargetDelta();
    }
    pub fn modelStreamBiasCtrl(op: *ModelOpaque) ?*expert_bias_ctrl.BiasController {
        const m: *m5_model.Model = @ptrCast(@alignCast(op));
        const engine = m.stream orelse return null;
        return if (engine.effectiveTargetDelta() > 0) &engine.bias_ctrl else null;
    }
    pub fn loadCatalogResidentSplit(
        allocator: std.mem.Allocator,
        catalog: *const CheckpointCatalog,
        config: *const ModelConfig,
        streamed: bool,
        want_vision: bool,
        mtp_on: bool,
        allow_fallback: bool,
    ) anyerror!?model_weights.ResidentSplit {
        return m5_load.catalogResidentSplit(allocator, catalog, config, streamed, want_vision, mtp_on, allow_fallback);
    }
    pub fn loadStreamedSplit(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) anyerror!?model_weights.ResidentSplit {
        return m5_load.streamedSplit(io_util.local(io), allocator, model_dir, config);
    }
    pub fn loadVisionAttachBytes(catalog: *const CheckpointCatalog, config: *const ModelConfig, vision_bf16: bool) ?u64 {
        return m5_load.visionAttachBytes(catalog, config, vision_bf16);
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(fwd_call.HostPolicySigs, fns);
    unit_call.exportAll("sushi_mistral5_policy_", fns);
}
