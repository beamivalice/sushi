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
const tokenizer_mod = @import("text/tokenizer.zig");
const chat_mod = @import("chat.zig");
const trunk = @import("trunk.zig");
const prefix_cache_ops = @import("prefix_cache_ops.zig");
const offline_opts = @import("offline_opts.zig");
const billing_policy = @import("billing/policy.zig");
const billing_ledger = @import("billing/ledger.zig");
const billing_ledger_plan = @import("billing/ledger_plan.zig");
const vision_queue = @import("vision_queue.zig");
const request_media = @import("request_media.zig");
const billing_types = @import("billing/types.zig");
const adaptive_serving = @import("adaptive_serving.zig");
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

    pub const billing_pinAutoContext = fn (*ModelConfig) u32;
    pub const billing_prefillAdmissionBill = fn (*const ModelConfig, ?*LoadedModel, usize, u32, ?trunk.KVQuantConfig, bool, ?[]const u32, billing_policy.WarmPrefix) billing_types.AdmissionBill;
    pub const billing_requestContextRefusal = fn (*const ModelConfig, usize, u32, trunk.KVQuantConfig, billing_types.AdmissionBill, billing_policy.WarmPrefix) ?model_registry_mod.MemoryContextRefusal;
    pub const billing_memoryContextRefusalMessage = fn (std.mem.Allocator, model_registry_mod.MemoryContextRefusal) anyerror![]u8;
    pub const billing_memoryRefusalMessage = fn (std.mem.Allocator, usize, u32, u32, billing_types.AdmissionBill, bool) anyerror![]u8;
    pub const billing_logAdmissionDecision = fn (billing_types.AdmissionBill) void;

    pub const static_bill_kvRefusal = fn ([]u8, *const ModelConfig, trunk.KVQuantConfig) anyerror!?[]const u8;
    pub const static_bill_check = fn (*const ModelConfig, usize, u32, ?*const vision_queue.DeferredMedia) billing_types.StaticCheck;
    pub const static_bill_offLedgerMediaFault = fn (*const ModelConfig, *const vision_queue.DeferredMedia) ?request_media.MediaFault;
    pub const static_bill_sealContext = fn (*const ModelConfig, u64, billing_ledger.RequestTerms) billing_types.SealContext;
    pub const static_bill_sealFloorBytes = fn (*const ModelConfig, u64, u64, billing_ledger.RequestTerms, u32) u64;
    pub const static_bill_syncParked = fn (*LoadedModel) void;
    pub const static_bill_propsJson = fn (std.mem.Allocator, *const ModelConfig) anyerror!?[]u8;

    pub const adaptive_initServices = fn (*adaptive_serving.Runtime, *Scheduler) void;
    pub const adaptive_service = fn (*adaptive_serving.Runtime) cache_transfer.Service;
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

pub fn billingPinAutoContext(config: *ModelConfig) u32 {
    return call("billing_pinAutoContext", .{config});
}
pub fn billingPrefillAdmissionBill(config: *const ModelConfig, model: ?*LoadedModel, prompt_len: usize, max_tokens: u32, kv_override: ?trunk.KVQuantConfig, unchunked_prefill: bool, prompt_tokens: ?[]const u32, warm: billing_policy.WarmPrefix) billing_types.AdmissionBill {
    return call("billing_prefillAdmissionBill", .{ config, model, prompt_len, max_tokens, kv_override, unchunked_prefill, prompt_tokens, warm });
}
pub fn billingRequestContextRefusal(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, kv: trunk.KVQuantConfig, bill: billing_types.AdmissionBill, warm: billing_policy.WarmPrefix) ?model_registry_mod.MemoryContextRefusal {
    return call("billing_requestContextRefusal", .{ config, prompt_len, max_tokens, kv, bill, warm });
}
pub fn billingMemoryContextRefusalMessage(allocator: std.mem.Allocator, refusal: model_registry_mod.MemoryContextRefusal) anyerror![]u8 {
    return call("billing_memoryContextRefusalMessage", .{ allocator, refusal });
}
pub fn billingMemoryRefusalMessage(allocator: std.mem.Allocator, prompt_len: usize, max_tokens: u32, fitting_max_tokens: u32, bill: billing_types.AdmissionBill, carries_cache: bool) anyerror![]u8 {
    return call("billing_memoryRefusalMessage", .{ allocator, prompt_len, max_tokens, fitting_max_tokens, bill, carries_cache });
}
pub fn billingLogAdmissionDecision(bill: billing_types.AdmissionBill) void {
    return call("billing_logAdmissionDecision", .{bill});
}

pub fn staticBillKvRefusal(buf: []u8, config: *const ModelConfig, kv: trunk.KVQuantConfig) anyerror!?[]const u8 {
    return call("static_bill_kvRefusal", .{ buf, config, kv });
}
pub fn staticBillCheck(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, media: ?*const vision_queue.DeferredMedia) billing_types.StaticCheck {
    return call("static_bill_check", .{ config, prompt_len, max_tokens, media });
}
pub fn staticBillOffLedgerMediaFault(config: *const ModelConfig, media: *const vision_queue.DeferredMedia) ?request_media.MediaFault {
    return call("static_bill_offLedgerMediaFault", .{ config, media });
}
pub fn staticBillSealContext(config: *const ModelConfig, room: u64, terms: billing_ledger.RequestTerms) billing_types.SealContext {
    return call("static_bill_sealContext", .{ config, room, terms });
}
pub fn staticBillSealFloorBytes(config: *const ModelConfig, budget: u64, model_bill_bytes: u64, terms: billing_ledger.RequestTerms, context: u32) u64 {
    return call("static_bill_sealFloorBytes", .{ config, budget, model_bill_bytes, terms, context });
}
pub fn staticBillSyncParked(entry: *LoadedModel) void {
    return call("static_bill_syncParked", .{entry});
}
pub fn staticBillPropsJson(allocator: std.mem.Allocator, config: *const ModelConfig) anyerror!?[]u8 {
    return call("static_bill_propsJson", .{ allocator, config });
}

pub fn adaptiveInitServices(rt: *adaptive_serving.Runtime, sch: *Scheduler) void {
    return call("adaptive_initServices", .{ rt, sch });
}
pub fn adaptiveService(rt: *adaptive_serving.Runtime) cache_transfer.Service {
    return call("adaptive_service", .{rt});
}

comptime {
    _ = billing_ledger_plan;
}
