//! Trunk & KLD C-ABI exports (`sushi_trunk_kld_*`) compiled exclusively inside `trunk_kld.o`
//! (`src/trunk_kld_unit.zig`). Every entry is comptime-checked against `trunk_kld_call.Sigs`.
const std = @import("std");
const unit_call = @import("unit_call.zig");
const trunk_kld_call = @import("trunk_kld_call.zig");
const trunk_kld_abi = @import("trunk_kld_abi.zig");
const kld = @import("kld.zig");
const kld_fixture = @import("kld_fixture.zig");
const imatrix = @import("imatrix.zig");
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

pub const fns = struct {
    pub fn cmd_kld(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
        return kld.cmdKld(allocator, io, args);
    }

    pub fn weights_loadForConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) anyerror!Weights {
        return model_weights.loadWeightsForConfigImpl(io, allocator, model_dir, config, load_vision);
    }
    pub fn weights_loadForConfigWithCatalog(io: std.Io, allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool) anyerror!Weights {
        return model_weights.loadWeightsForConfigWithCatalogImpl(io, allocator, catalog, config, load_vision);
    }
    pub fn weights_deinit(w: *Weights) void {
        return w.deinitImpl();
    }
    pub fn weights_resolvePrefix(config: *ModelConfig, weights: *const Weights) void {
        return model_weights.resolveWeightPrefixImpl(config, weights);
    }
    pub fn weights_streamingResidentSplitFromCatalog(io: std.Io, allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig) anyerror!ResidentSplit {
        return model_weights.streamingResidentSplitFromCatalogImpl(io, allocator, catalog, config);
    }
    pub fn weights_residentWeightBytesFromCatalog(catalog: *const CheckpointCatalog, vision: bool, mtp_on: bool, engine: bool) anyerror!ResidentSplit {
        return model_weights.residentWeightBytesFromCatalogImpl(catalog, vision, mtp_on, engine);
    }
    pub fn weights_residentWeightBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, vision: bool, mtp_on: bool, engine: bool) anyerror!ResidentSplit {
        return model_weights.residentWeightBytesImpl(io, allocator, model_dir, vision, mtp_on, engine);
    }
    pub fn weights_indexedResidentSplitFromCatalog(catalog: *const CheckpointCatalog, streaming: ?expert_quant.Layout, mtp_on: bool, engine: bool) anyerror!ResidentSplit {
        return model_weights.indexedResidentSplitFromCatalogImpl(catalog, streaming, mtp_on, engine);
    }
    pub fn weights_indexedResidentSplitFromCatalogWithVisionBf16(catalog: *const CheckpointCatalog, streaming: ?expert_quant.Layout, mtp_on: bool, engine: bool, vision_bf16: bool) anyerror!ResidentSplit {
        return model_weights.indexedResidentSplitFromCatalogWithVisionBf16Impl(catalog, streaming, mtp_on, engine, vision_bf16);
    }
    pub fn weights_cancelAndJoinAsyncPin() void {
        return model_weights.cancelAndJoinAsyncPinImpl();
    }
    pub fn weights_joinAndPinPending() void {
        return model_weights.joinAndPinPendingImpl();
    }
    pub fn weights_retryUnpinned() void {
        return model_weights.retryUnpinnedImpl();
    }
    pub fn weights_ownedBytesTotal() u64 {
        return model_weights.ownedBytesTotalImpl();
    }

    pub fn trunk_initTrunk(io: std.Io, allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights, s: mlx.mlx_stream) anyerror!Trunk {
        return Trunk.initTrunkImpl(io, allocator, config, weights, s);
    }
    pub fn trunk_resetTrunk(self: *Trunk) anyerror!void {
        return self.resetTrunkImpl();
    }
    pub fn trunk_flushImatrix(self: *Trunk) void {
        return self.flushImatrixImpl();
    }
    pub fn trunk_deinitTrunk(self: *Trunk) void {
        return self.deinitTrunkImpl();
    }

    pub const spec_groupCostObservePlain = spec_cost_model.GroupCost.observePlainWithFillOptDriftImpl;
    pub const spec_groupCostObserveVerify = spec_cost_model.GroupCost.observeVerifyWithFillWideImpl;
    pub const spec_groupCostPlainAt = spec_cost_model.GroupCost.plainAtImpl;
    pub const spec_allocateGroupWidthsCurve = spec_planner.allocateGroupWidthsCurveImpl;
    pub const spec_allocateGroupWidthsPiecewise = spec_planner.allocateGroupWidthsPiecewiseImpl;
    pub const spec_allocateDraftWidthsWithFloor = spec_planner.allocateDraftWidthsWithFloorImpl;
    pub const spec_predraftBatchProfitable = spec_planner.predraftBatchProfitableImpl;
    pub const spec_groupSchedEnsure = spec_planner.GroupSchedState.ensureImpl;
    pub const spec_groupSchedShouldSkipPredraft = spec_planner.GroupSchedState.shouldSkipPredraftImpl;
    pub const spec_groupSchedMaybeProbePlainGain = spec_planner.GroupSchedState.maybeProbePlainGainImpl;
    pub const spec_groupSchedObserveVerify = spec_planner.GroupSchedState.observeVerifyWithLookupFillWideImpl;
    pub const spec_groupSchedObservePlain = spec_planner.GroupSchedState.observePlainWithFillImpl;
    pub const spec_groupSchedCompletePendingTick = spec_planner.GroupSchedState.completePendingTickImpl;
    pub const spec_soloRowsWithCutoff = spec_planner.SoloPolicy.rowsWithCutoffImpl;
    pub const spec_soloObserveRoundBounded = spec_planner.SoloPolicy.observeRoundBoundedImpl;
    pub const spec_soloObserveGroupedRound = spec_planner.SoloPolicy.observeGroupedRoundImpl;
    pub const spec_filteredRowInit = spec_commit.FilteredRow.initImpl;
    pub const spec_filteredRowProbOf = spec_commit.FilteredRow.probOfImpl;
    pub const spec_filteredRowSample = spec_commit.FilteredRow.sampleImpl;
};

pub const hashed_fns = struct {
    pub const catalog_openWithOptions = CheckpointCatalog.openWithOptionsImpl;
    pub const weights_loadSingleFile = model_weights.loadWeightsSingleFileImpl;
    pub const weights_loadSafetensorsFile = model_weights.loadSafetensorsFileImpl;
    pub const kld_fixture_loadPrompts = kld_fixture.loadPromptsImpl;
    pub const kld_fixture_writeBaseline = kld_fixture.writeBaselineImpl;
    pub const kld_loadModel = kld.loadModelRaw;
    pub const imatrix_Collector_flush = imatrix.Collector.flushImpl;
};

pub fn verifyHashedExports() void {
    comptime {
        for (std.meta.declarations(trunk_kld_abi.hashed_symbol_names)) |decl_name| {
            if (!@hasDecl(hashed_fns, decl_name)) {
                @compileError("trunk_kld_exports.verifyHashedExports: missing impl for trunk_kld_abi.hashed_symbol_names." ++ decl_name);
            }
            _ = @TypeOf(@field(hashed_fns, decl_name));
        }
        for (std.meta.declarations(hashed_fns)) |decl_name| {
            if (!@hasDecl(trunk_kld_abi.hashed_symbol_names, decl_name)) {
                @compileError("trunk_kld_exports.verifyHashedExports: exported impl '" ++ decl_name ++ "' missing from trunk_kld_abi.hashed_symbol_names");
            }
        }
    }
}

pub fn exportAll() void {
    unit_call.verifySigs(trunk_kld_call.Sigs, fns);
    verifyHashedExports();
    unit_call.exportAll("sushi_trunk_kld_", fns);
    unit_call.exportAllHashed("sushi_trunk_kld_", hashed_fns);
}
