//! Cross-unit C-ABI client for `model_load_billing.o` (`src/model_load_billing_unit.zig`)
//! under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight type modules — NEVER `model_load.zig`, `model_load/*`
//! impl files, `scheduler/model_lifecycle.zig`, `billing/root.zig`, `billing/static_bill.zig`,
//! `billing/warm.zig`, or `memory_bill.zig` — so editing model-load or billing files never
//! invalidates `host.o`, `server_api.o`, `scheduler.o`, or `trunk_kld.o`.
//!
//! Every signature in `Sigs` is comptime-checked against `model_load_billing_exports.fns` inside
//! `model_load_billing.o` (and `cross_unit_abi_test.zig`) via `unit_call.verifySigs`.
const std = @import("std");
const unit_call = @import("unit_call.zig");
const state = @import("scheduler/state.zig");
const control_plane = @import("scheduler/control_plane.zig");
const model_mod = @import("model.zig");
const model_settings = @import("model_settings.zig");
const model_registry_mod = @import("model_registry.zig");
const model_weights = @import("model_weights.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const chat_mod = @import("text_chat.zig").chat;
const prefix_cache_ops = @import("prefix_cache_ops_types.zig");
const offline_opts = @import("offline_opts.zig");
const media_types = @import("media_types.zig");
const billing_call = @import("billing/engine_call.zig");
const mlb_kld_call = @import("mlb_kld_call.zig");
const trunk = @import("trunk.zig");

const Scheduler = state.Scheduler;
const Slot = state.Slot;
const LoadParams = state.LoadParams;
const LoadRequest = state.LoadRequest;
const UnloadRequest = control_plane.UnloadRequest;
const LoadReport = state.LoadReport;
const UnloadedIdle = state.UnloadedIdle;
const LoadedModel = model_registry_mod.LoadedModel;
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;
const Weights = model_weights.Weights;
const Trunk = trunk.Trunk;

pub const WarmPlan = billing_call.WarmPlan;

pub const Sigs = struct {
    pub const applyServerDefaults = fn (LoadParams) LoadParams;
    pub const cmd_memoryBill = fn (std.mem.Allocator, std.Io, []const []const u8) anyerror!void;
    pub const model_load_packShipsMtpHead = fn (std.Io, std.mem.Allocator, []const u8, []const u8) bool;
    pub const model_load_visionModeFor = fn (*const ModelConfig, bool) model_settings.VisionModeChoice;

    pub const model_load_signalStarted = fn (*Scheduler) void;
    pub const model_load_doLoadStartup = fn (*Scheduler, LoadParams) anyerror!void;
    pub const model_load_recordLoadError = fn (*Scheduler, []const u8) void;
    pub const model_load_runLoadRequest = fn (*Scheduler, *LoadRequest) bool;
    pub const model_load_runUnloadRequest = fn (*Scheduler, *UnloadRequest) void;
    pub const model_load_rearmDeclinedTiers = fn (*Scheduler, control_plane.BudgetReviseTarget) void;
    pub const model_load_offlineLoadAndSetup = fn (std.Io, std.mem.Allocator, offline_opts.OfflinePromptOpts, *ModelConfig, *Tokenizer, *ChatConfig, *Weights, *Trunk) anyerror!void;

    pub const scheduler_ensureLoaded = fn (*Scheduler, []const u8, ?*LoadReport) anyerror!*LoadedModel;
    pub const scheduler_ensureLoadedFresh = fn (*Scheduler, []const u8, ?*LoadReport) anyerror!*LoadedModel;
    pub const scheduler_release = fn (*Scheduler, *LoadedModel) void;
    pub const scheduler_releaseStatus = fn (*Scheduler, *LoadedModel) void;
    pub const scheduler_unloadModel = fn (*Scheduler, []const u8) anyerror!void;
    pub const scheduler_unloadModelIfIdle = fn (*Scheduler, []const u8, ?i64) anyerror!void;
    pub const scheduler_requestDiskRearm = fn (*Scheduler) void;
    pub const scheduler_prefixAdmin = fn (*Scheduler, prefix_cache_ops.ClearRequest) anyerror!prefix_cache_ops.ClearRequest;
    pub const scheduler_unloadLruIdleModel = fn (*Scheduler, []const u8) ?UnloadedIdle;

    pub const static_bill_requestEnded = fn (*Slot) void;
    pub const static_bill_admitProtecting = fn (*Slot, []const u64) error{PrefillDoesNotFit}!void;
    pub const static_bill_holdBillProtecting = fn (*const ModelConfig, ?*const LoadedModel, usize, u32, ?*const media_types.DeferredMedia, []const u64) ?state.services_mod.MemoryBill;

    pub const billing_pinAutoContext = billing_call.Sigs.billing_pinAutoContext;
    pub const billing_prefillAdmissionBill = billing_call.Sigs.billing_prefillAdmissionBill;
    pub const billing_requestContextRefusal = billing_call.Sigs.billing_requestContextRefusal;
    pub const billing_memoryContextRefusalMessage = billing_call.Sigs.billing_memoryContextRefusalMessage;
    pub const billing_memoryRefusalMessage = billing_call.Sigs.billing_memoryRefusalMessage;
    pub const billing_logAdmissionDecision = billing_call.Sigs.billing_logAdmissionDecision;
    pub const billing_preflightAvailableNow = billing_call.Sigs.billing_preflightAvailableNow;
    pub const billing_transferHeadroomLiveNow = billing_call.Sigs.billing_transferHeadroomLiveNow;
    pub const billing_transferBytesAdd = billing_call.Sigs.billing_transferBytesAdd;
    pub const billing_transferBytesSub = billing_call.Sigs.billing_transferBytesSub;
    pub const billing_priceAblation = billing_call.Sigs.billing_priceAblation;
    pub const billing_setPricingAblation = billing_call.Sigs.billing_setPricingAblation;
    pub const billing_getEffectiveContextLength = billing_call.Sigs.billing_getEffectiveContextLength;
    pub const billing_admissionCommitBytes = billing_call.Sigs.billing_admissionCommitBytes;
    pub const billing_walkStrideBase = billing_call.Sigs.billing_walkStrideBase;
    pub const billing_chunkBoundsOf = billing_call.Sigs.billing_chunkBoundsOf;
    pub const billing_speculativeRowsPastEnd = billing_call.Sigs.billing_speculativeRowsPastEnd;
    pub const billing_gateEstimateBytes = billing_call.Sigs.billing_gateEstimateBytes;
    pub const billing_launchCheckpointStride = billing_call.Sigs.billing_launchCheckpointStride;
    pub const billing_warmRequestBill = billing_call.Sigs.billing_warmRequestBill;
    pub const billing_warmPlan = billing_call.Sigs.billing_warmPlan;

    pub const static_bill_kvRefusal = billing_call.Sigs.static_bill_kvRefusal;
    pub const static_bill_check = billing_call.Sigs.static_bill_check;
    pub const static_bill_offLedgerMediaFault = billing_call.Sigs.static_bill_offLedgerMediaFault;
    pub const static_bill_sealContext = billing_call.Sigs.static_bill_sealContext;
    pub const static_bill_sealFloorBytes = billing_call.Sigs.static_bill_sealFloorBytes;
    pub const static_bill_syncParked = billing_call.Sigs.static_bill_syncParked;
    pub const static_bill_propsJson = billing_call.Sigs.static_bill_propsJson;

    pub const kld_parseBudgetFlag = mlb_kld_call.Sigs.kld_parseBudgetFlag;
    pub const kld_checkBudgetConflict = mlb_kld_call.Sigs.kld_checkBudgetConflict;
    pub const kld_prepareConfig = mlb_kld_call.Sigs.kld_prepareConfig;
    pub const kld_resolveStreaming = mlb_kld_call.Sigs.kld_resolveStreaming;
    pub const kld_loadTrunkAndSetup = mlb_kld_call.Sigs.kld_loadTrunkAndSetup;
    pub const kld_wiredMarginRefusal = mlb_kld_call.Sigs.kld_wiredMarginRefusal;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_mlb_" ++ name, @field(Sigs, name), args);
}

pub fn applyServerDefaults(params: LoadParams) LoadParams {
    return call("applyServerDefaults", .{params});
}
pub fn cmdMemoryBill(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
    return call("cmd_memoryBill", .{ allocator, io, args });
}
pub fn modelLoadPackShipsMtpHead(io: std.Io, allocator: std.mem.Allocator, model_type: []const u8, model_dir: []const u8) bool {
    return call("model_load_packShipsMtpHead", .{ io, allocator, model_type, model_dir });
}
pub fn modelLoadVisionModeFor(config: *const ModelConfig, streamed: bool) model_settings.VisionModeChoice {
    return call("model_load_visionModeFor", .{ config, streamed });
}

pub fn modelLoadSignalStarted(sch: *Scheduler) void {
    return call("model_load_signalStarted", .{sch});
}
pub fn modelLoadDoLoadStartup(sch: *Scheduler, params: LoadParams) anyerror!void {
    return call("model_load_doLoadStartup", .{ sch, params });
}
pub fn modelLoadRecordLoadError(sch: *Scheduler, ename: []const u8) void {
    return call("model_load_recordLoadError", .{ sch, ename });
}
pub fn modelLoadRunLoadRequest(sch: *Scheduler, req: *LoadRequest) bool {
    return call("model_load_runLoadRequest", .{ sch, req });
}
pub fn modelLoadRunUnloadRequest(sch: *Scheduler, req: *UnloadRequest) void {
    return call("model_load_runUnloadRequest", .{ sch, req });
}
pub fn modelLoadRearmDeclinedTiers(sch: *Scheduler, target: control_plane.BudgetReviseTarget) void {
    return call("model_load_rearmDeclinedTiers", .{ sch, target });
}
pub fn modelLoadOfflineLoadAndSetup(io: std.Io, allocator: std.mem.Allocator, opts: offline_opts.OfflinePromptOpts, config: *ModelConfig, tok: *Tokenizer, chat_config: *ChatConfig, out_weights: *Weights, out_xfm: *Trunk) anyerror!void {
    return call("model_load_offlineLoadAndSetup", .{ io, allocator, opts, config, tok, chat_config, out_weights, out_xfm });
}

pub fn schedulerEnsureLoaded(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) anyerror!*LoadedModel {
    return call("scheduler_ensureLoaded", .{ self, id_or_empty, report });
}
pub fn schedulerEnsureLoadedFresh(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) anyerror!*LoadedModel {
    return call("scheduler_ensureLoadedFresh", .{ self, id_or_empty, report });
}
pub fn schedulerRelease(self: *Scheduler, lm: *LoadedModel) void {
    return call("scheduler_release", .{ self, lm });
}
pub fn schedulerReleaseStatus(self: *Scheduler, lm: *LoadedModel) void {
    return call("scheduler_releaseStatus", .{ self, lm });
}
pub fn schedulerUnloadModel(self: *Scheduler, id_or_empty: []const u8) anyerror!void {
    return call("scheduler_unloadModel", .{ self, id_or_empty });
}
pub fn schedulerUnloadModelIfIdle(self: *Scheduler, id_or_empty: []const u8, idle_window_ms: ?i64) anyerror!void {
    return call("scheduler_unloadModelIfIdle", .{ self, id_or_empty, idle_window_ms });
}
pub fn schedulerRequestDiskRearm(self: *Scheduler) void {
    return call("scheduler_requestDiskRearm", .{self});
}
pub fn schedulerPrefixAdmin(self: *Scheduler, req_in: prefix_cache_ops.ClearRequest) anyerror!prefix_cache_ops.ClearRequest {
    return call("scheduler_prefixAdmin", .{ self, req_in });
}
pub fn schedulerUnloadLruIdleModel(self: *Scheduler, keep: []const u8) ?UnloadedIdle {
    return call("scheduler_unloadLruIdleModel", .{ self, keep });
}

pub fn staticBillRequestEnded(slot: *Slot) void {
    return call("static_bill_requestEnded", .{slot});
}
pub fn staticBillAdmitProtecting(slot: *Slot, protect_ids: []const u64) error{PrefillDoesNotFit}!void {
    return call("static_bill_admitProtecting", .{ slot, protect_ids });
}
pub fn staticBillHoldBillProtecting(config: *const ModelConfig, model: ?*const LoadedModel, prompt_len: usize, max_tokens: u32, media: ?*const media_types.DeferredMedia, protect_ids: []const u64) ?state.services_mod.MemoryBill {
    return call("static_bill_holdBillProtecting", .{ config, model, prompt_len, max_tokens, media, protect_ids });
}

pub const billingPinAutoContext = billing_call.billingPinAutoContext;
pub const billingPrefillAdmissionBill = billing_call.billingPrefillAdmissionBill;
pub const billingRequestContextRefusal = billing_call.billingRequestContextRefusal;
pub const billingMemoryContextRefusalMessage = billing_call.billingMemoryContextRefusalMessage;
pub const billingMemoryRefusalMessage = billing_call.billingMemoryRefusalMessage;
pub const billingLogAdmissionDecision = billing_call.billingLogAdmissionDecision;
pub const billingPreflightAvailableNow = billing_call.billingPreflightAvailableNow;
pub const billingTransferHeadroomLiveNow = billing_call.billingTransferHeadroomLiveNow;
pub const billingTransferBytesAdd = billing_call.billingTransferBytesAdd;
pub const billingTransferBytesSub = billing_call.billingTransferBytesSub;
pub const billingPriceAblation = billing_call.billingPriceAblation;
pub const billingSetPricingAblation = billing_call.billingSetPricingAblation;
pub const billingGetEffectiveContextLength = billing_call.billingGetEffectiveContextLength;
pub const billingAdmissionCommitBytes = billing_call.billingAdmissionCommitBytes;
pub const billingWalkStrideBase = billing_call.billingWalkStrideBase;
pub const billingChunkBoundsOf = billing_call.billingChunkBoundsOf;
pub const billingSpeculativeRowsPastEnd = billing_call.billingSpeculativeRowsPastEnd;
pub const billingGateEstimateBytes = billing_call.billingGateEstimateBytes;
pub const billingLaunchCheckpointStride = billing_call.billingLaunchCheckpointStride;
pub const billingWarmRequestBill = billing_call.billingWarmRequestBill;
pub const billingWarmPlan = billing_call.billingWarmPlan;

pub const staticBillKvRefusal = billing_call.staticBillKvRefusal;
pub const staticBillCheck = billing_call.staticBillCheck;
pub const staticBillOffLedgerMediaFault = billing_call.staticBillOffLedgerMediaFault;
pub const staticBillSealContext = billing_call.staticBillSealContext;
pub const staticBillSealFloorBytes = billing_call.staticBillSealFloorBytes;
pub const staticBillSyncParked = billing_call.staticBillSyncParked;
pub const staticBillPropsJson = billing_call.staticBillPropsJson;
