//! Cross-unit C-ABI client for `trunk_kld.o` (`src/trunk_kld_unit.zig`) under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight type modules — NEVER `kld.zig`, `kld_fixture.zig`,
//! `kld_calib.zig`, `kld_layer_major.zig`, `kld_capture_util.zig`, `hidden_capture.zig`,
//! `safetensors.zig`, or `trunk_{ops,moe,kernels,stq}.zig` — so editing KLD/weight/trunk
//! implementation files never invalidates `host.o`, `server_api.o`, `scheduler.o`, or
//! `model_load_billing.o`.
//!
//! Every signature in `Sigs` is comptime-checked against `trunk_kld_exports.fns` inside
//! `trunk_kld.o` (and `cross_unit_abi_test.zig`) via `unit_call.verifySigs`.
const std = @import("std");
const unit_call = @import("unit_call.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const model_weights_types = @import("model_weights_types.zig");
const checkpoint_catalog = @import("checkpoint_catalog.zig");
const expert_quant = @import("expert_geometry.zig");
const spec_commit = @import("spec/commit.zig");
const spec_cost_model = @import("spec/cost_model.zig");
const spec_planner = @import("spec/planner.zig");
const trunk = @import("trunk.zig");
const mlx = @import("tensor.zig");

const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;
const ResidentSplit = model_weights_types.ResidentSplit;
const CheckpointCatalog = checkpoint_catalog.CheckpointCatalog;
const Trunk = trunk.Trunk;

pub const Sigs = struct {
    pub const cmd_kld = fn (std.mem.Allocator, std.Io, []const []const u8) anyerror!void;

    pub const weights_loadForConfig = fn (std.Io, std.mem.Allocator, []const u8, *const ModelConfig, bool) anyerror!Weights;
    pub const weights_loadForConfigWithCatalog = fn (std.Io, std.mem.Allocator, *const CheckpointCatalog, *const ModelConfig, bool) anyerror!Weights;
    pub const weights_deinit = fn (*Weights) void;
    pub const weights_resolvePrefix = fn (*ModelConfig, *const Weights) void;
    pub const weights_streamingResidentSplitFromCatalog = fn (std.Io, std.mem.Allocator, *const CheckpointCatalog, *const ModelConfig) anyerror!ResidentSplit;
    pub const weights_residentWeightBytesFromCatalog = fn (*const CheckpointCatalog, bool, bool, bool) anyerror!ResidentSplit;
    pub const weights_residentWeightBytes = fn (std.Io, std.mem.Allocator, []const u8, bool, bool, bool) anyerror!ResidentSplit;
    pub const weights_indexedResidentSplitFromCatalog = fn (*const CheckpointCatalog, ?expert_quant.Layout, bool, bool) anyerror!ResidentSplit;
    pub const weights_indexedResidentSplitFromCatalogWithVisionBf16 = fn (*const CheckpointCatalog, ?expert_quant.Layout, bool, bool, bool) anyerror!ResidentSplit;
    pub const weights_cancelAndJoinAsyncPin = fn () void;
    pub const weights_joinAndPinPending = fn () void;
    pub const weights_retryUnpinned = fn () void;
    pub const weights_ownedBytesTotal = fn () u64;

    pub const trunk_initTrunk = fn (std.Io, std.mem.Allocator, ModelConfig, *Weights, mlx.mlx_stream) anyerror!Trunk;
    pub const trunk_resetTrunk = fn (*Trunk) anyerror!void;
    pub const trunk_flushImatrix = fn (*Trunk) void;
    pub const trunk_deinitTrunk = fn (*Trunk) void;

    pub const spec_groupCostObservePlain = @TypeOf(spec_cost_model.GroupCost.observePlainWithFillOptDriftImpl);
    pub const spec_groupCostObserveVerify = @TypeOf(spec_cost_model.GroupCost.observeVerifyWithFillWideImpl);
    pub const spec_groupCostPlainAt = @TypeOf(spec_cost_model.GroupCost.plainAtImpl);
    pub const spec_allocateGroupWidthsCurve = @TypeOf(spec_planner.allocateGroupWidthsCurveImpl);
    pub const spec_allocateGroupWidthsPiecewise = @TypeOf(spec_planner.allocateGroupWidthsPiecewiseImpl);
    pub const spec_allocateDraftWidthsWithFloor = @TypeOf(spec_planner.allocateDraftWidthsWithFloorImpl);
    pub const spec_predraftBatchProfitable = @TypeOf(spec_planner.predraftBatchProfitableImpl);
    pub const spec_groupSchedEnsure = @TypeOf(spec_planner.GroupSchedState.ensureImpl);
    pub const spec_groupSchedShouldSkipPredraft = @TypeOf(spec_planner.GroupSchedState.shouldSkipPredraftImpl);
    pub const spec_groupSchedMaybeProbePlainGain = @TypeOf(spec_planner.GroupSchedState.maybeProbePlainGainImpl);
    pub const spec_groupSchedObserveVerify = @TypeOf(spec_planner.GroupSchedState.observeVerifyWithLookupFillWideImpl);
    pub const spec_groupSchedObservePlain = @TypeOf(spec_planner.GroupSchedState.observePlainWithFillImpl);
    pub const spec_groupSchedCompletePendingTick = @TypeOf(spec_planner.GroupSchedState.completePendingTickImpl);
    pub const spec_soloRowsWithCutoff = @TypeOf(spec_planner.SoloPolicy.rowsWithCutoffImpl);
    pub const spec_soloObserveRoundBounded = @TypeOf(spec_planner.SoloPolicy.observeRoundBoundedImpl);
    pub const spec_soloObserveGroupedRound = @TypeOf(spec_planner.SoloPolicy.observeGroupedRoundImpl);
    pub const spec_filteredRowInit = @TypeOf(spec_commit.FilteredRow.initImpl);
    pub const spec_filteredRowProbOf = @TypeOf(spec_commit.FilteredRow.probOfImpl);
    pub const spec_filteredRowSample = @TypeOf(spec_commit.FilteredRow.sampleImpl);
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_trunk_kld_" ++ name, @field(Sigs, name), args);
}

pub fn cmdKld(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
    return call("cmd_kld", .{ allocator, io, args });
}

pub fn weightsLoadForConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) anyerror!Weights {
    return call("weights_loadForConfig", .{ io, allocator, model_dir, config, load_vision });
}
pub fn weightsLoadForConfigWithCatalog(io: std.Io, allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool) anyerror!Weights {
    return call("weights_loadForConfigWithCatalog", .{ io, allocator, catalog, config, load_vision });
}
pub fn weightsDeinit(w: *Weights) void {
    return call("weights_deinit", .{w});
}
pub fn weightsResolvePrefix(config: *ModelConfig, weights: *const Weights) void {
    return call("weights_resolvePrefix", .{ config, weights });
}
pub fn weightsStreamingResidentSplitFromCatalog(io: std.Io, allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig) anyerror!ResidentSplit {
    return call("weights_streamingResidentSplitFromCatalog", .{ io, allocator, catalog, config });
}
pub fn weightsResidentWeightBytesFromCatalog(catalog: *const CheckpointCatalog, vision: bool, mtp_on: bool, engine: bool) anyerror!ResidentSplit {
    return call("weights_residentWeightBytesFromCatalog", .{ catalog, vision, mtp_on, engine });
}
pub fn weightsResidentWeightBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, vision: bool, mtp_on: bool, engine: bool) anyerror!ResidentSplit {
    return call("weights_residentWeightBytes", .{ io, allocator, model_dir, vision, mtp_on, engine });
}
pub fn weightsIndexedResidentSplitFromCatalog(catalog: *const CheckpointCatalog, streaming: ?expert_quant.Layout, mtp_on: bool, engine: bool) anyerror!ResidentSplit {
    return call("weights_indexedResidentSplitFromCatalog", .{ catalog, streaming, mtp_on, engine });
}
pub fn weightsIndexedResidentSplitFromCatalogWithVisionBf16(catalog: *const CheckpointCatalog, streaming: ?expert_quant.Layout, mtp_on: bool, engine: bool, vision_bf16: bool) anyerror!ResidentSplit {
    return call("weights_indexedResidentSplitFromCatalogWithVisionBf16", .{ catalog, streaming, mtp_on, engine, vision_bf16 });
}
pub fn weightsCancelAndJoinAsyncPin() void {
    return call("weights_cancelAndJoinAsyncPin", .{});
}
pub fn weightsJoinAndPinPending() void {
    return call("weights_joinAndPinPending", .{});
}
pub fn weightsRetryUnpinned() void {
    return call("weights_retryUnpinned", .{});
}
pub fn weightsOwnedBytesTotal() u64 {
    return call("weights_ownedBytesTotal", .{});
}

pub fn trunkInitTrunk(io: std.Io, allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights, s: mlx.mlx_stream) anyerror!Trunk {
    return call("trunk_initTrunk", .{ io, allocator, config, weights, s });
}
pub fn trunkResetTrunk(self: *Trunk) anyerror!void {
    return call("trunk_resetTrunk", .{self});
}
pub fn trunkFlushImatrix(self: *Trunk) void {
    return call("trunk_flushImatrix", .{self});
}
pub fn trunkDeinitTrunk(self: *Trunk) void {
    return call("trunk_deinitTrunk", .{self});
}
