//! Cross-unit C-ABI client for `engine.o` (`src/engine_unit.zig`) under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight type modules — NEVER `scheduler.zig`, `kld.zig`,
//! `memory_bill.zig`, `offline_runner.zig`, `model_load.zig`, `tp.zig`, `billing/root.zig`,
//! or `billing/static_bill.zig` — so editing engine implementation files never invalidates
//! `host.o`'s Zig build cache.
//!
//! Every signature in `Sigs` is comptime-checked against `engine_exports.fns` inside `engine.o`
//! via `unit_call.verifySigs`, guaranteeing exact cross-unit ABI agreement.
const std = @import("std");
const unit_call = @import("unit_call.zig");
const state = @import("scheduler/state.zig");
const metrics_mod = @import("metrics.zig");
const model_mod = @import("model.zig");
const model_registry_mod = @import("model_registry.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const chat_mod = @import("text_chat.zig").chat;
const prefix_cache_ops = @import("prefix_cache_ops_types.zig");
const offline_opts = @import("offline_opts.zig");
const billing_call = @import("billing/engine_call.zig");
const adaptive_serving_types = @import("adaptive_serving_types.zig");
const cache_transfer = @import("cache_transfer.zig");

const Scheduler = state.Scheduler;
const Slot = state.Slot;
const SubmitParams = state.SubmitParams;
const LoadParams = state.LoadParams;
const LoadReport = state.LoadReport;
const GaugeState = state.GaugeState;
const UnloadedIdle = state.UnloadedIdle;
const LoadedModel = model_registry_mod.LoadedModel;
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;

pub const Sigs = struct {
    pub const scheduler_init = fn (std.mem.Allocator, std.Io, LoadParams, u32) anyerror!*Scheduler;
    pub const scheduler_deinit = fn (*Scheduler) void;
    pub const scheduler_awaitStartupLoad = fn (*Scheduler) anyerror!void;
    pub const scheduler_submit = fn (*Scheduler, SubmitParams) anyerror!*Slot;
    pub const scheduler_replaceForContinuation = fn (*Scheduler, *Slot, SubmitParams) anyerror!*Slot;
    pub const scheduler_complete = fn (*Scheduler, *Slot) void;
    pub const scheduler_leavePass = fn (*Scheduler, *Slot) void;
    pub const scheduler_leavePassBatch = fn (*Scheduler, []const *Slot) void;
    pub const scheduler_quiesce = fn (*Scheduler, *Slot) void;
    pub const scheduler_beginShutdown = fn (*Scheduler) void;
    pub const scheduler_stillHeld = fn (*Scheduler, []u8) []const u8;
    pub const scheduler_gaugeState = fn (*Scheduler) GaugeState;
    pub const scheduler_phaseCounts = fn (*Scheduler) metrics_mod.Phases;
    pub const scheduler_cancelSlotById = fn (*Scheduler, u64) bool;
    pub const scheduler_ensureLoaded = fn (*Scheduler, []const u8, ?*LoadReport) anyerror!*LoadedModel;
    pub const scheduler_ensureLoadedFresh = fn (*Scheduler, []const u8, ?*LoadReport) anyerror!*LoadedModel;
    pub const scheduler_release = fn (*Scheduler, *LoadedModel) void;
    pub const scheduler_releaseStatus = fn (*Scheduler, *LoadedModel) void;
    pub const scheduler_unloadModel = fn (*Scheduler, []const u8) anyerror!void;
    pub const scheduler_unloadModelIfIdle = fn (*Scheduler, []const u8, ?i64) anyerror!void;
    pub const scheduler_requestDiskRearm = fn (*Scheduler) void;
    pub const scheduler_prefixAdmin = fn (*Scheduler, prefix_cache_ops.ClearRequest) anyerror!prefix_cache_ops.ClearRequest;
    pub const scheduler_unloadLruIdleModel = fn (*Scheduler, []const u8) ?UnloadedIdle;
    pub const scheduler_closePrefill = fn (*Slot) void;

    pub const cmd_kld = fn (std.mem.Allocator, std.Io, []const []const u8) anyerror!void;
    pub const cmd_memoryBill = fn (std.mem.Allocator, std.Io, []const []const u8) anyerror!void;
    pub const run_offlinePrompt = fn (std.mem.Allocator, std.Io, offline_opts.OfflinePromptOpts, *ModelConfig, *Tokenizer, *ChatConfig) anyerror!void;
    pub const tp_cancelLink = fn () void;
    pub const model_load_packShipsMtpHead = fn (std.Io, std.mem.Allocator, []const u8, []const u8) bool;

    pub const prefix_ops_scan = fn (std.mem.Allocator, std.Io, []const u8) anyerror![]prefix_cache_ops.Namespace;
    pub const prefix_ops_scanNamespace = fn (std.mem.Allocator, std.Io, []const u8, u64) prefix_cache_ops.Namespace;
    pub const prefix_ops_deleteUnused = fn (std.mem.Allocator, std.Io, []const u8, []const u64) prefix_cache_ops.Deleted;
    pub const prefix_ops_deleteNamespaces = fn (std.mem.Allocator, std.Io, []const u8, []const u64, ?u64) prefix_cache_ops.Deleted;
    pub const prefix_ops_deleteUnusedKvp = fn (std.mem.Allocator, std.Io, []const u8, []const u64) prefix_cache_ops.Deleted;

    pub const billing_pinAutoContext = billing_call.Sigs.billing_pinAutoContext;
    pub const billing_prefillAdmissionBill = billing_call.Sigs.billing_prefillAdmissionBill;
    pub const billing_requestContextRefusal = billing_call.Sigs.billing_requestContextRefusal;
    pub const billing_memoryContextRefusalMessage = billing_call.Sigs.billing_memoryContextRefusalMessage;
    pub const billing_memoryRefusalMessage = billing_call.Sigs.billing_memoryRefusalMessage;
    pub const billing_logAdmissionDecision = billing_call.Sigs.billing_logAdmissionDecision;

    pub const static_bill_kvRefusal = billing_call.Sigs.static_bill_kvRefusal;
    pub const static_bill_check = billing_call.Sigs.static_bill_check;
    pub const static_bill_offLedgerMediaFault = billing_call.Sigs.static_bill_offLedgerMediaFault;
    pub const static_bill_sealContext = billing_call.Sigs.static_bill_sealContext;
    pub const static_bill_sealFloorBytes = billing_call.Sigs.static_bill_sealFloorBytes;
    pub const static_bill_syncParked = billing_call.Sigs.static_bill_syncParked;
    pub const static_bill_propsJson = billing_call.Sigs.static_bill_propsJson;

    pub const adaptive_initServices = fn (*adaptive_serving_types.RuntimeOpaque, *Scheduler) void;
    pub const adaptive_service = fn (*adaptive_serving_types.RuntimeOpaque) cache_transfer.Service;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_engine_" ++ name, @field(Sigs, name), args);
}

pub fn schedulerInit(allocator: std.mem.Allocator, io: std.Io, params: LoadParams, max_concurrent: u32) anyerror!*Scheduler {
    return call("scheduler_init", .{ allocator, io, params, max_concurrent });
}
pub fn schedulerDeinit(self: *Scheduler) void {
    return call("scheduler_deinit", .{self});
}
pub fn schedulerAwaitStartupLoad(self: *Scheduler) anyerror!void {
    return call("scheduler_awaitStartupLoad", .{self});
}
pub fn schedulerSubmit(self: *Scheduler, params: SubmitParams) anyerror!*Slot {
    return call("scheduler_submit", .{ self, params });
}
pub fn schedulerReplaceForContinuation(self: *Scheduler, old_slot: *Slot, params: SubmitParams) anyerror!*Slot {
    return call("scheduler_replaceForContinuation", .{ self, old_slot, params });
}
pub fn schedulerComplete(self: *Scheduler, slot: *Slot) void {
    return call("scheduler_complete", .{ self, slot });
}
pub fn schedulerLeavePass(self: *Scheduler, slot: *Slot) void {
    return call("scheduler_leavePass", .{ self, slot });
}
pub fn schedulerLeavePassBatch(self: *Scheduler, slots: []const *Slot) void {
    return call("scheduler_leavePassBatch", .{ self, slots });
}
pub fn schedulerQuiesce(self: *Scheduler, slot: *Slot) void {
    return call("scheduler_quiesce", .{ self, slot });
}
pub fn schedulerBeginShutdown(self: *Scheduler) void {
    return call("scheduler_beginShutdown", .{self});
}
pub fn schedulerStillHeld(self: *Scheduler, buf: []u8) []const u8 {
    return call("scheduler_stillHeld", .{ self, buf });
}
pub fn schedulerGaugeState(self: *Scheduler) GaugeState {
    return call("scheduler_gaugeState", .{self});
}
pub fn schedulerPhaseCounts(self: *Scheduler) metrics_mod.Phases {
    return call("scheduler_phaseCounts", .{self});
}
pub fn schedulerCancelSlotById(self: *Scheduler, request_id: u64) bool {
    return call("scheduler_cancelSlotById", .{ self, request_id });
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
pub fn schedulerClosePrefill(slot: *Slot) void {
    return call("scheduler_closePrefill", .{slot});
}

pub fn cmdKld(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
    return call("cmd_kld", .{ allocator, io, args });
}
pub fn cmdMemoryBill(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
    return call("cmd_memoryBill", .{ allocator, io, args });
}
pub fn runOfflinePrompt(allocator: std.mem.Allocator, io: std.Io, opts: offline_opts.OfflinePromptOpts, config: *ModelConfig, tok: *Tokenizer, chat_config: *ChatConfig) anyerror!void {
    return call("run_offlinePrompt", .{ allocator, io, opts, config, tok, chat_config });
}
pub fn tpCancelLink() void {
    return call("tp_cancelLink", .{});
}
pub fn modelLoadPackShipsMtpHead(io: std.Io, allocator: std.mem.Allocator, model_type: []const u8, model_dir: []const u8) bool {
    return call("model_load_packShipsMtpHead", .{ io, allocator, model_type, model_dir });
}

pub fn prefixOpsScan(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8) anyerror![]prefix_cache_ops.Namespace {
    return call("prefix_ops_scan", .{ allocator, io, base_abs });
}
pub fn prefixOpsScanNamespace(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, id: u64) prefix_cache_ops.Namespace {
    return call("prefix_ops_scanNamespace", .{ allocator, io, base_abs, id });
}
pub fn prefixOpsDeleteUnused(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64) prefix_cache_ops.Deleted {
    return call("prefix_ops_deleteUnused", .{ allocator, io, base_abs, keep });
}
pub fn prefixOpsDeleteNamespaces(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64, only: ?u64) prefix_cache_ops.Deleted {
    return call("prefix_ops_deleteNamespaces", .{ allocator, io, base_abs, keep, only });
}
pub fn prefixOpsDeleteUnusedKvp(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64) prefix_cache_ops.Deleted {
    return call("prefix_ops_deleteUnusedKvp", .{ allocator, io, base_abs, keep });
}

pub const billingPinAutoContext = billing_call.billingPinAutoContext;
pub const billingPrefillAdmissionBill = billing_call.billingPrefillAdmissionBill;
pub const billingRequestContextRefusal = billing_call.billingRequestContextRefusal;
pub const billingMemoryContextRefusalMessage = billing_call.billingMemoryContextRefusalMessage;
pub const billingMemoryRefusalMessage = billing_call.billingMemoryRefusalMessage;
pub const billingLogAdmissionDecision = billing_call.billingLogAdmissionDecision;

pub const staticBillKvRefusal = billing_call.staticBillKvRefusal;
pub const staticBillCheck = billing_call.staticBillCheck;
pub const staticBillOffLedgerMediaFault = billing_call.staticBillOffLedgerMediaFault;
pub const staticBillSealContext = billing_call.staticBillSealContext;
pub const staticBillSealFloorBytes = billing_call.staticBillSealFloorBytes;
pub const staticBillSyncParked = billing_call.staticBillSyncParked;
pub const staticBillPropsJson = billing_call.staticBillPropsJson;

pub fn adaptiveInitServices(rt: *adaptive_serving_types.RuntimeOpaque, sch: *Scheduler) void {
    return call("adaptive_initServices", .{ rt, sch });
}
pub fn adaptiveService(rt: *adaptive_serving_types.RuntimeOpaque) cache_transfer.Service {
    return call("adaptive_service", .{rt});
}
