//! Pure-CPU Muse-Glimmer-1.5 policy C-ABI exports (`sushi_glimmer_policy_*`).
const std = @import("std");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const checkpoint_catalog = @import("../checkpoint_catalog.zig");
const unit_call = @import("../unit_call.zig");
const fwd_call = @import("glimmer_forward_call.zig");
const g_load = @import("glimmer_load.zig");

const ModelConfig = model_mod.ModelConfig;
const CheckpointCatalog = checkpoint_catalog.CheckpointCatalog;

pub const fns = struct {
    pub fn loadCatalogResidentSplit(
        allocator: std.mem.Allocator,
        catalog: *const CheckpointCatalog,
        config: *const ModelConfig,
        streamed: bool,
        want_vision: bool,
        mtp_on: bool,
        allow_fallback: bool,
    ) anyerror!?model_weights.ResidentSplit {
        return g_load.catalogResidentSplit(allocator, catalog, config, streamed, want_vision, mtp_on, allow_fallback);
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(fwd_call.HostPolicySigs, fns);
    unit_call.exportAll("sushi_glimmer_policy_", fns);
}
