//! DeepSeek-V4.1's own load (the `load` slot of `arch.zig`): its resident trunk from the release's shards, read by name.
const std = @import("std");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const expert_quant = @import("../expert_quant.zig");
const source = @import("dsv41_source.zig");
const dsv41_config = @import("dsv41_config.zig");
const trunk = @import("../trunk.zig");
const ModelConfig = model.ModelConfig;

/// The resident trunk, per-layer `bias_vl` (whenever vision is enabled on any TP rank), and the vision tower
/// (on TP rank 0 / TP1 when resident); routed experts stream and dynamic towers attach on demand.
pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?model_weights.Weights {
    const stq = dsv41_config.ofPtr(config).?.expert_dec != null;
    if (config.expert_layout != (if (stq) expert_quant.Layout.trellis_k4 else .mxfp4_w123)) {
        log.err("deepseek_v41: model.safetensors.index.json does not list every routed expert (layout {s}); the download is incomplete\n", .{@tagName(config.expert_layout)});
        return error.ExpertLayoutUnsupported;
    }
    const tp_plan = try config.tpSlicePlan();
    const is_tp_follower = if (tp_plan) |pl| pl.rank > 0 else false;
    const vision_enabled = config.has_vision and (load_vision or config.visionEnabled());
    const load_tower = load_vision and config.has_vision and !config.vision_dynamic and !is_tp_follower;
    return try source.loadResidentSliced(
        io,
        allocator,
        model_dir,
        .{
            .dspark = dsv41_config.drafterOn(config),
            .vision_tower = load_tower,
            .vision_bias = vision_enabled,
        },
        tp_plan,
    );
}

/// Whether the pack ships the DSpark stages its drafter runs on.
pub fn shipsHead(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) bool {
    return source.shipsDspark(io, allocator, model_dir);
}

/// TP follower warm loop driven while the lead rank runs its spec/served warmup.
pub fn followUntilWarmDone(xfm: *trunk.Trunk) !void {
    return @import("dsv41_serving.zig").followUntilWarmDone(xfm);
}

pub const refusals = struct {
    pub const SsdBudgetBelowVision = "--memory-budget-gb / --weight-budget-gb cannot hold the vision tower (--vision, or the default on DeepSeek-V4.1) beside the minimum expert cache. Raise the budget or pass --no-vision.";
};
