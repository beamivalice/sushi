//! Shared Cooler weight-load engine seam (`engine-lifecycle` lint-blessed).
//! Kept free of `trunk.zig` and `arch/handle.zig` so `model_weights.zig` can
//! enter the Cooler weight-load scope without pulling the trunk cluster.
const std = @import("std");
const mlx = @import("../tensor.zig");
const model = @import("../model.zig");

const ModelConfig = model.ModelConfig;

pub const WeightsScope = struct {
    on: bool,

    pub fn begin(_: *const ModelConfig) error{EngineBudget}!WeightsScope {
        mlx.engine.enable();
        mlx.engine.budget(std.math.maxInt(u64)) catch return error.EngineBudget;
        mlx.engine.setOwnWeights(true);
        return .{ .on = true };
    }

    pub fn end(_: WeightsScope) void {
        mlx.engine.setOwnWeights(false);
    }
};
