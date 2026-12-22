//! Engine-side C-ABI exports (`sushi_engine_*`) compiled exclusively inside `engine.o`
//! (`src/engine_unit.zig`). Every entry is comptime-checked against `engine_call.Sigs`.
const std = @import("std");
const unit_call = @import("unit_call.zig");
const engine_call = @import("engine_call.zig");
const scheduler = @import("scheduler.zig");
const state = @import("scheduler/state.zig");
const kld = @import("kld.zig");
const memory_bill = @import("memory_bill.zig");
const offline_runner = @import("offline_runner.zig");
const tp = @import("tp.zig");
const model_load = @import("model_load.zig");
const prefix_cache_ops = @import("prefix_cache_ops.zig");
const bills = @import("billing/root.zig");
const bills_ledger = @import("billing/ledger_plan.zig");
const bills_policy = @import("billing/policy.zig");
const billing_types = @import("billing/types.zig");
const billing_ledger = @import("billing/ledger.zig");
const static_bill = @import("billing/static_bill.zig");
const streaming_budget = @import("billing/budget.zig");
const request_media = @import("media_types.zig");
const runtime_state = @import("runtime_state.zig");
const decode_constraints = @import("text_chat.zig").decode_constraints;
const model_mod = @import("model.zig");
const model_registry_mod = @import("model_registry.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const chat_mod = @import("text_chat.zig").chat;
const trunk = @import("trunk.zig");
const vision_queue = @import("media_types.zig");
const metrics_mod = @import("metrics.zig");
const offline_opts = @import("offline_opts.zig");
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

// Host-exported callbacks for the two host-owned scheduler service hooks.
extern fn sushi_host_note_activity() callconv(.c) void;
extern fn sushi_host_loop_close_bound(
    alloc_ptr: *const std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ptr: [*]const u32,
    prompt_len: usize,
    enable_thinking: bool,
    out: *decode_constraints.ThinkBound,
) callconv(.c) bool;

fn hostNoteActivityBridge() void {
    sushi_host_note_activity();
}

fn hostLoopCloseBoundBridge(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    enable_thinking: bool,
) ?decode_constraints.ThinkBound {
    var out: decode_constraints.ThinkBound = undefined;
    if (!sushi_host_loop_close_bound(&allocator, lm, tok, prompt_ids.ptr, prompt_ids.len, enable_thinking, &out)) return null;
    return out;
}

/// Fills engine-side server default resolvers and service hooks inside `engine.o` when
/// `params.use_server_defaults` is true so `host.o` never takes addresses of engine functions.
pub fn applyServerDefaults(params_in: LoadParams) LoadParams {
    var params = params_in;
    if (!params.use_server_defaults) return params;
    if (params.prefix_cache_mem_resolver == null) params.prefix_cache_mem_resolver = bills.prefixCacheMemForLoad;
    if (params.prefix_cache_disk_resolver == null) params.prefix_cache_disk_resolver = bills.prefixCacheDiskForLoad;
    if (params.expert_cache_fit_resolver == null) params.expert_cache_fit_resolver = streaming_budget.expertCacheFitForLoad;
    params.services = params.services.withDefaults(.{
        .admission = .{
            .fits = &bills.prefillFitsNow,
            .numbers = &bills.prefillBillNumbersNow,
            .request_chunk = &bills.requestPrefillChunkNow,
            .adapt = &bills.adaptivePrefillWidthNow,
            .adaptive_enabled = &bills_ledger.adaptivePrefillChunkEnabled,
            .widen_ok = &bills.adaptivePrefillWidenStillFits,
            .refused_log = &bills.logPrefillRefusal,
        },
        .vision = .{
            .encode_available = &bills.visionEncodeAvailable,
            .image_decode = &request_media.decodeEncodedImage,
            .encode_bill = &request_media.visionEncodeBillBytes,
            .fit_fault = &request_media.towerFitFault,
        },
        .storage = .{
            .load_serving_bill = &bills.loadServingBill,
            .disk_ask = &bills_policy.diskAskFor,
            .effective_ssm_stride = &bills_policy.effectiveSsmCheckpointStride,
        },
        .thinking = .{
            .loop_close_bound = &hostLoopCloseBoundBridge,
        },
        .activity = .{
            .note_activity = &hostNoteActivityBridge,
        },
        .shutdown_flag = &runtime_state.shared().shutdown_requested,
    });
    return params;
}

pub const fns = struct {
    pub fn scheduler_init(allocator: std.mem.Allocator, io: std.Io, params: LoadParams, max_concurrent: u32) anyerror!*Scheduler {
        return scheduler.initImpl(allocator, io, applyServerDefaults(params), max_concurrent);
    }
    pub fn scheduler_deinit(self: *Scheduler) void {
        return scheduler.deinitImpl(self);
    }
    pub fn scheduler_awaitStartupLoad(self: *Scheduler) anyerror!void {
        return scheduler.awaitStartupLoadImpl(self);
    }
    pub fn scheduler_submit(self: *Scheduler, params: SubmitParams) anyerror!*Slot {
        return scheduler.submitImpl(self, params);
    }
    pub fn scheduler_replaceForContinuation(self: *Scheduler, old_slot: *Slot, params: SubmitParams) anyerror!*Slot {
        return scheduler.replaceForContinuationImpl(self, old_slot, params);
    }
    pub fn scheduler_complete(self: *Scheduler, slot: *Slot) void {
        return scheduler.completeImpl(self, slot);
    }
    pub fn scheduler_leavePass(self: *Scheduler, slot: *Slot) void {
        return scheduler.leavePassImpl(self, slot);
    }
    pub fn scheduler_leavePassBatch(self: *Scheduler, slots: []const *Slot) void {
        return scheduler.leavePassBatchImpl(self, slots);
    }
    pub fn scheduler_quiesce(self: *Scheduler, slot: *Slot) void {
        return scheduler.quiesceImpl(self, slot);
    }
    pub fn scheduler_beginShutdown(self: *Scheduler) void {
        return scheduler.beginShutdownImpl(self);
    }
    pub fn scheduler_stillHeld(self: *Scheduler, buf: []u8) []const u8 {
        return scheduler.stillHeldImpl(self, buf);
    }
    pub fn scheduler_gaugeState(self: *Scheduler) GaugeState {
        return scheduler.gaugeStateImpl(self);
    }
    pub fn scheduler_phaseCounts(self: *Scheduler) metrics_mod.Phases {
        return scheduler.phaseCountsImpl(self);
    }
    pub fn scheduler_cancelSlotById(self: *Scheduler, request_id: u64) bool {
        return scheduler.cancelSlotByIdImpl(self, request_id);
    }
    pub fn scheduler_ensureLoaded(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) anyerror!*LoadedModel {
        return scheduler.ensureLoadedImpl(self, id_or_empty, report);
    }
    pub fn scheduler_ensureLoadedFresh(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) anyerror!*LoadedModel {
        return scheduler.ensureLoadedFreshImpl(self, id_or_empty, report);
    }
    pub fn scheduler_release(self: *Scheduler, lm: *LoadedModel) void {
        return scheduler.releaseImpl(self, lm);
    }
    pub fn scheduler_releaseStatus(self: *Scheduler, lm: *LoadedModel) void {
        return scheduler.releaseStatusImpl(self, lm);
    }
    pub fn scheduler_unloadModel(self: *Scheduler, id_or_empty: []const u8) anyerror!void {
        return scheduler.unloadModelImpl(self, id_or_empty);
    }
    pub fn scheduler_unloadModelIfIdle(self: *Scheduler, id_or_empty: []const u8, idle_window_ms: ?i64) anyerror!void {
        return scheduler.unloadModelIfIdleImpl(self, id_or_empty, idle_window_ms);
    }
    pub fn scheduler_requestDiskRearm(self: *Scheduler) void {
        return scheduler.requestDiskRearmImpl(self);
    }
    pub fn scheduler_prefixAdmin(self: *Scheduler, req_in: prefix_cache_ops.ClearRequest) anyerror!prefix_cache_ops.ClearRequest {
        return scheduler.prefixAdminImpl(self, req_in);
    }
    pub fn scheduler_unloadLruIdleModel(self: *Scheduler, keep: []const u8) ?UnloadedIdle {
        return scheduler.unloadLruIdleModelImpl(self, keep);
    }
    pub fn scheduler_closePrefill(slot: *Slot) void {
        return scheduler.closePrefill(slot);
    }

    pub fn cmd_kld(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
        return kld.cmdKld(allocator, io, args);
    }
    pub fn cmd_memoryBill(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) anyerror!void {
        return memory_bill.cmdMemoryBill(allocator, io, args);
    }
    pub fn run_offlinePrompt(allocator: std.mem.Allocator, io: std.Io, opts: offline_opts.OfflinePromptOpts, config: *ModelConfig, tok: *Tokenizer, chat_config: *ChatConfig) anyerror!void {
        return offline_runner.runOfflinePrompt(allocator, io, opts, config, tok, chat_config);
    }
    pub fn tp_cancelLink() void {
        return tp.cancelLink();
    }
    pub fn model_load_packShipsMtpHead(io: std.Io, allocator: std.mem.Allocator, model_type: []const u8, model_dir: []const u8) bool {
        return model_load.packShipsMtpHead(io, allocator, model_type, model_dir);
    }

    pub fn prefix_ops_scan(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8) anyerror![]prefix_cache_ops.Namespace {
        return prefix_cache_ops.scanImpl(allocator, io, base_abs);
    }
    pub fn prefix_ops_scanNamespace(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, id: u64) prefix_cache_ops.Namespace {
        return prefix_cache_ops.scanNamespaceImpl(allocator, io, base_abs, id);
    }
    pub fn prefix_ops_deleteUnused(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64) prefix_cache_ops.Deleted {
        return prefix_cache_ops.deleteUnusedImpl(allocator, io, base_abs, keep);
    }
    pub fn prefix_ops_deleteNamespaces(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64, only: ?u64) prefix_cache_ops.Deleted {
        return prefix_cache_ops.deleteNamespacesImpl(allocator, io, base_abs, keep, only);
    }
    pub fn prefix_ops_deleteUnusedKvp(allocator: std.mem.Allocator, io: std.Io, base_abs: []const u8, keep: []const u64) prefix_cache_ops.Deleted {
        return prefix_cache_ops.deleteUnusedKvpImpl(allocator, io, base_abs, keep);
    }

    pub fn billing_pinAutoContext(config: *ModelConfig) u32 {
        return bills.pinAutoContextImpl(config);
    }
    pub fn billing_prefillAdmissionBill(config: *const ModelConfig, model: ?*LoadedModel, prompt_len: usize, max_tokens: u32, kv_override: ?trunk.KVQuantConfig, unchunked_prefill: bool, prompt_tokens: ?[]const u32, warm: bills_policy.WarmPrefix) billing_types.AdmissionBill {
        return bills.prefillAdmissionBillImpl(config, model, prompt_len, max_tokens, kv_override, unchunked_prefill, prompt_tokens, warm);
    }
    pub fn billing_requestContextRefusal(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, kv: trunk.KVQuantConfig, bill: billing_types.AdmissionBill, warm: bills_policy.WarmPrefix) ?model_registry_mod.MemoryContextRefusal {
        return bills.requestContextRefusalImpl(config, prompt_len, max_tokens, kv, bill, warm);
    }
    pub fn billing_memoryContextRefusalMessage(allocator: std.mem.Allocator, refusal: model_registry_mod.MemoryContextRefusal) anyerror![]u8 {
        return bills.memoryContextRefusalMessageImpl(allocator, refusal);
    }
    pub fn billing_memoryRefusalMessage(allocator: std.mem.Allocator, prompt_len: usize, max_tokens: u32, fitting_max_tokens: u32, bill: billing_types.AdmissionBill, carries_cache: bool) anyerror![]u8 {
        return bills.memoryRefusalMessageImpl(allocator, prompt_len, max_tokens, fitting_max_tokens, bill, carries_cache);
    }
    pub fn billing_logAdmissionDecision(bill: billing_types.AdmissionBill) void {
        return bills.logAdmissionDecisionImpl(bill);
    }

    pub fn static_bill_kvRefusal(buf: []u8, config: *const ModelConfig, kv: trunk.KVQuantConfig) anyerror!?[]const u8 {
        return static_bill.kvRefusalImpl(buf, config, kv);
    }
    pub fn static_bill_check(config: *const ModelConfig, prompt_len: usize, max_tokens: u32, media: ?*const vision_queue.DeferredMedia) billing_types.StaticCheck {
        return static_bill.checkImpl(config, prompt_len, max_tokens, media);
    }
    pub fn static_bill_offLedgerMediaFault(config: *const ModelConfig, media: *const vision_queue.DeferredMedia) ?request_media.MediaFault {
        return static_bill.offLedgerMediaFaultImpl(config, media);
    }
    pub fn static_bill_sealContext(config: *const ModelConfig, room: u64, terms: billing_ledger.RequestTerms) billing_types.SealContext {
        return static_bill.sealContextImpl(config, room, terms);
    }
    pub fn static_bill_sealFloorBytes(config: *const ModelConfig, budget: u64, model_bill_bytes: u64, terms: billing_ledger.RequestTerms, context: u32) u64 {
        return static_bill.sealFloorBytesImpl(config, budget, model_bill_bytes, terms, context);
    }
    pub fn static_bill_syncParked(entry: *LoadedModel) void {
        return static_bill.syncParkedImpl(entry);
    }
    pub fn static_bill_propsJson(allocator: std.mem.Allocator, config: *const ModelConfig) anyerror!?[]u8 {
        return static_bill.propsJsonImpl(allocator, config);
    }

    pub fn adaptive_initServices(rt: *adaptive_serving.RuntimeOpaque, sch: *Scheduler) void {
        return adaptive_serving.Runtime.fromOpaque(rt).initServicesImpl(sch);
    }
    pub fn adaptive_service(rt: *adaptive_serving.RuntimeOpaque) cache_transfer.Service {
        return adaptive_serving.serviceImpl(adaptive_serving.Runtime.fromOpaque(rt));
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(engine_call.Sigs, fns);
    unit_call.exportAll("sushi_engine_", fns);
}
