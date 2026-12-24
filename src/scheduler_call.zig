//! Cross-unit C-ABI client for `scheduler.o` (`src/scheduler_unit.zig`) under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight type modules — NEVER `scheduler.zig`,
//! `offline_runner.zig`, `prefix_cache_ops.zig`, `adaptive_serving.zig`, `cooler_warm.zig`,
//! `sampler.zig`, `generate.zig`, `mtp_policy.zig`, `mtp_round.zig`, or `slot_admission.zig` —
//! so editing scheduler implementation files never invalidates `host.o`, `server_api.o`,
//! `model_load_billing.o`, or `trunk_kld.o`.
//!
//! Every signature in `Sigs` is comptime-checked against `scheduler_exports.fns` inside
//! `scheduler.o` (and `cross_unit_abi_test.zig`) via `unit_call.verifySigs`.
const std = @import("std");
const build_options = @import("build_options");
const unit_call = @import("unit_call.zig");
const mlx = @import("tensor.zig");
const vision_queue = @import("media_types.zig");
const state = @import("scheduler/state.zig");
const metrics_mod = @import("metrics.zig");
const model_mod = @import("model.zig");
const model_registry_mod = @import("model_registry.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const chat_mod = @import("text_chat.zig").chat;
const prefix_cache_ops = @import("prefix_cache_ops_types.zig");
const offline_opts = @import("offline_opts.zig");
const adaptive_serving_types = @import("adaptive_serving_types.zig");
const cache_transfer = @import("cache_transfer.zig");
const scheduler_load_call = @import("scheduler_load_call.zig");

const Scheduler = state.Scheduler;
const Slot = state.Slot;
const SubmitParams = state.SubmitParams;
const LoadParams = state.LoadParams;
const GaugeState = state.GaugeState;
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
    pub const scheduler_closePrefill = fn (*Slot) void;
    pub const scheduler_publishHotCacheResidency = fn (*Scheduler) void;
    pub const scheduler_collectLiveDonorIds = fn (*Scheduler, std.mem.Allocator, usize, *std.ArrayList(u64)) void;

    pub const run_offlinePrompt = fn (std.mem.Allocator, std.Io, offline_opts.OfflinePromptOpts, *ModelConfig, *Tokenizer, *ChatConfig) anyerror!void;
    pub const tp_cancelLink = fn () void;

    pub const prefix_ops_scan = fn (std.mem.Allocator, std.Io, []const u8) anyerror![]prefix_cache_ops.Namespace;
    pub const prefix_ops_scanNamespace = fn (std.mem.Allocator, std.Io, []const u8, u64) prefix_cache_ops.Namespace;
    pub const prefix_ops_deleteUnused = fn (std.mem.Allocator, std.Io, []const u8, []const u64) prefix_cache_ops.Deleted;
    pub const prefix_ops_deleteNamespaces = fn (std.mem.Allocator, std.Io, []const u8, []const u64, ?u64) prefix_cache_ops.Deleted;
    pub const prefix_ops_deleteUnusedKvp = fn (std.mem.Allocator, std.Io, []const u8, []const u64) prefix_cache_ops.Deleted;

    pub const adaptive_initServices = fn (*adaptive_serving_types.RuntimeOpaque, *Scheduler) void;
    pub const adaptive_service = fn (*adaptive_serving_types.RuntimeOpaque) cache_transfer.Service;
    pub const adaptive_parkExportsForUnload = fn (*LoadedModel) void;
    pub const adaptive_onModelReady = fn (*LoadedModel) void;

    pub const cooler_warm_served = scheduler_load_call.Sigs.cooler_warm_served;
    pub const sampler_installSuppressMaskWith = scheduler_load_call.Sigs.sampler_installSuppressMaskWith;
    pub const round_cost_restoreTable = scheduler_load_call.Sigs.round_cost_restoreTable;
    pub const mtp_policy_resolveDepthCap = scheduler_load_call.Sigs.mtp_policy_resolveDepthCap;
    pub const mtp_policy_depthCapFree = scheduler_load_call.Sigs.mtp_policy_depthCapFree;
    pub const mtp_policy_warmVerifyCap = scheduler_load_call.Sigs.mtp_policy_warmVerifyCap;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_scheduler_" ++ name, @field(Sigs, name), args);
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
pub fn schedulerClosePrefill(slot: *Slot) void {
    return call("scheduler_closePrefill", .{slot});
}
pub fn schedulerPublishHotCacheResidency(sch: *Scheduler) void {
    return call("scheduler_publishHotCacheResidency", .{sch});
}
pub fn schedulerCollectLiveDonorIds(sch: *Scheduler, allocator: std.mem.Allocator, donor_ptr: usize, out: *std.ArrayList(u64)) void {
    return call("scheduler_collectLiveDonorIds", .{ sch, allocator, donor_ptr, out });
}

pub fn runOfflinePrompt(allocator: std.mem.Allocator, io: std.Io, opts: offline_opts.OfflinePromptOpts, config: *ModelConfig, tok: *Tokenizer, chat_config: *ChatConfig) anyerror!void {
    return call("run_offlinePrompt", .{ allocator, io, opts, config, tok, chat_config });
}
pub fn tpCancelLink() void {
    return call("tp_cancelLink", .{});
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

pub fn adaptiveInitServices(rt: *adaptive_serving_types.RuntimeOpaque, sch: *Scheduler) void {
    return call("adaptive_initServices", .{ rt, sch });
}
pub fn adaptiveService(rt: *adaptive_serving_types.RuntimeOpaque) cache_transfer.Service {
    return call("adaptive_service", .{rt});
}
pub fn adaptiveParkExportsForUnload(entry: *LoadedModel) void {
    return call("adaptive_parkExportsForUnload", .{entry});
}
pub fn adaptiveOnModelReady(entry: *LoadedModel) void {
    return call("adaptive_onModelReady", .{entry});
}

pub const coolerWarmServed = scheduler_load_call.coolerWarmServed;
pub const samplerInstallSuppressMaskWith = scheduler_load_call.samplerInstallSuppressMaskWith;
pub const roundCostRestoreTable = scheduler_load_call.roundCostRestoreTable;
pub const mtpPolicyResolveDepthCap = scheduler_load_call.mtpPolicyResolveDepthCap;
pub const mtpPolicyDepthCapFree = scheduler_load_call.mtpPolicyDepthCapFree;
pub const mtpPolicyWarmVerifyCap = scheduler_load_call.mtpPolicyWarmVerifyCap;

// ---------------------------------------------------------------------------
// Test-only scheduler harness C-ABI (`build_options.test_seams == true` ONLY).
// Zero symbols in production `scheduler.o`; lets GPU test domains share
// `scheduler_test.o` instead of compiling `scheduler.zig` + `decode_tick.zig`
// + `inference_loop.zig` + `prefill_driver.zig` + `queue_ops.zig` locally.
// ---------------------------------------------------------------------------
pub const TestCommitFn = *const fn (*Scheduler, *Slot) void;

pub const TestSigs = if (build_options.test_seams) struct {
    pub const initForTest = fn (std.Io, std.mem.Allocator) Scheduler;
    pub const respellPrompt = fn (*Slot) void;
    pub const admitPending = fn (*Scheduler) usize;
    pub const endPrefilling = fn (*Scheduler) void;
    pub const loopUnit = fn (*Scheduler, *state.LoopState) bool;
    pub const failPrefill = fn (*Slot, []const u8) void;
    pub const failTick = fn ([]const *Slot, []const u8, []const u8) void;
    pub const postPrefillTerminal = fn (*Scheduler, *Slot) bool;
    pub const postPrefillTerminalWith = fn (*Scheduler, *Slot, TestCommitFn) bool;
    pub const cullDecoding = fn (*Scheduler) void;
    pub const cullDecodingWith = fn (*Scheduler, TestCommitFn) void;
    pub const drainSlots = fn (*Scheduler, []const *Slot) void;
    pub const cleanupSlot = fn (*Scheduler, *Slot) void;
    pub const commitCancelledAtCleanup = fn (*Scheduler, *Slot, TestCommitFn) void;
    pub const releaseRequestState = fn (*Slot, []const u8) void;
    pub const releaseNativeStateWith = fn (*Slot, []const u8) void;
    pub const releaseNativeState = fn (*Slot) void;
    pub const slotStateBytes = fn (*const Slot) u64;
    pub const flushLiveState = fn (*LoadedModel, []const u8) void;
    pub const commitSlotIfApplicable = fn (*Scheduler, *Slot) void;
    pub const prefillUnit = fn (*Scheduler, *Slot) anyerror!state.PrefillStep;
    pub const runPrefill = fn (*Scheduler, *Slot) anyerror!void;
    pub const runDecodeTick = fn (*Scheduler, []*Slot) anyerror!void;
    pub const orphanVision = fn (*Scheduler, mlx.mlx_array) void;
    pub const popCleanupLocked = fn (*Scheduler) ?*Slot;
    pub const drainCleanupQueue = fn (*Scheduler) void;
    pub const deinitCleanupQueueForTest = fn (*Scheduler) void;
    pub const takeTeardownLocked = fn (*Scheduler, []*Slot) state.TeardownTake;
    pub const destroyAbandoned = fn (?*Slot) void;
    pub const takeOrphanedVisionLocked = fn (*Scheduler, *[vision_queue.orphan_vision_cap]mlx.mlx_array) usize;
    pub const finalizeSlotOnce = fn (*Scheduler, *Slot, state.FinalizeMode) void;
} else struct {};

inline fn testCall(comptime name: []const u8, args: std.meta.ArgsTuple(@field(TestSigs, name))) @typeInfo(@field(TestSigs, name)).@"fn".return_type.? {
    comptime std.debug.assert(build_options.test_seams);
    return unit_call.callTyped("sushi_scheduler_test_" ++ name, @field(TestSigs, name), args);
}

pub fn testInitForTest(io: std.Io, allocator: std.mem.Allocator) Scheduler {
    return testCall("initForTest", .{ io, allocator });
}
pub fn testRespellPrompt(slot: *Slot) void {
    return testCall("respellPrompt", .{slot});
}
pub fn testAdmitPending(sch: *Scheduler) usize {
    return testCall("admitPending", .{sch});
}
pub fn testEndPrefilling(sch: *Scheduler) void {
    return testCall("endPrefilling", .{sch});
}
pub fn testLoopUnit(sch: *Scheduler, loop: *state.LoopState) bool {
    return testCall("loopUnit", .{ sch, loop });
}
pub fn testFailPrefill(slot: *Slot, err: anyerror) void {
    return testCall("failPrefill", .{ slot, unit_call.err_name.format(err) });
}
pub fn testFailTick(active: []const *Slot, err: anyerror, tag: []const u8) void {
    return testCall("failTick", .{ active, unit_call.err_name.format(err), tag });
}
pub fn testPostPrefillTerminal(sch: *Scheduler, slot: *Slot) bool {
    return testCall("postPrefillTerminal", .{ sch, slot });
}
pub fn testPostPrefillTerminalWith(sch: *Scheduler, slot: *Slot, commit: TestCommitFn) bool {
    return testCall("postPrefillTerminalWith", .{ sch, slot, commit });
}
pub fn testCullDecoding(sch: *Scheduler) void {
    return testCall("cullDecoding", .{sch});
}
pub fn testCullDecodingWith(sch: *Scheduler, commit: TestCommitFn) void {
    return testCall("cullDecodingWith", .{ sch, commit });
}
pub fn testDrainSlots(sch: *Scheduler, slots: []const *Slot) void {
    return testCall("drainSlots", .{ sch, slots });
}
pub fn testCleanupSlot(sch: *Scheduler, s: *Slot) void {
    return testCall("cleanupSlot", .{ sch, s });
}
pub fn testCommitCancelledAtCleanup(sch: *Scheduler, s: *Slot, commit: TestCommitFn) void {
    return testCall("commitCancelledAtCleanup", .{ sch, s, commit });
}
pub fn testReleaseRequestState(slot: *Slot, why: []const u8) void {
    return testCall("releaseRequestState", .{ slot, why });
}
pub fn testReleaseNativeStateWith(slot: *Slot, reason: []const u8) void {
    return testCall("releaseNativeStateWith", .{ slot, reason });
}
pub fn testReleaseNativeState(slot: *Slot) void {
    return testCall("releaseNativeState", .{slot});
}
pub fn testSlotStateBytes(s: *const Slot) u64 {
    return testCall("slotStateBytes", .{s});
}
pub fn testFlushLiveState(entry: *LoadedModel, why: []const u8) void {
    return testCall("flushLiveState", .{ entry, why });
}
pub fn testCommitSlotIfApplicable(sch: *Scheduler, slot: *Slot) void {
    return testCall("commitSlotIfApplicable", .{ sch, slot });
}
pub fn testPrefillUnit(sch: *Scheduler, slot: *Slot) anyerror!state.PrefillStep {
    return testCall("prefillUnit", .{ sch, slot });
}
pub fn testRunPrefill(sch: *Scheduler, slot: *Slot) anyerror!void {
    return testCall("runPrefill", .{ sch, slot });
}
pub fn testRunDecodeTick(sch: *Scheduler, active: []*Slot) anyerror!void {
    return testCall("runDecodeTick", .{ sch, active });
}
pub fn testOrphanVision(sch: *Scheduler, ve: mlx.mlx_array) void {
    return testCall("orphanVision", .{ sch, ve });
}
pub fn testPopCleanupLocked(sch: *Scheduler) ?*Slot {
    return testCall("popCleanupLocked", .{sch});
}
pub fn testDrainCleanupQueue(sch: *Scheduler) void {
    return testCall("drainCleanupQueue", .{sch});
}
pub fn testDeinitCleanupQueueForTest(sch: *Scheduler) void {
    return testCall("deinitCleanupQueueForTest", .{sch});
}
pub fn testTakeTeardownLocked(sch: *Scheduler, batch: []*Slot) state.TeardownTake {
    return testCall("takeTeardownLocked", .{ sch, batch });
}
pub fn testDestroyAbandoned(head: ?*Slot) void {
    return testCall("destroyAbandoned", .{head});
}
pub fn testTakeOrphanedVisionLocked(sch: *Scheduler, out: *[vision_queue.orphan_vision_cap]mlx.mlx_array) usize {
    return testCall("takeOrphanedVisionLocked", .{ sch, out });
}
pub fn testFinalizeSlotOnce(sch: *Scheduler, slot: *Slot, mode: state.FinalizeMode) void {
    return testCall("finalizeSlotOnce", .{ sch, slot, mode });
}
