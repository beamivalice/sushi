//! Scheduler-side C-ABI exports (`sushi_scheduler_*`) compiled exclusively inside `scheduler.o`
//! (`src/scheduler_unit.zig`). Every entry is comptime-checked against `scheduler_call.Sigs`.
const std = @import("std");
const build_options = @import("build_options");
const unit_call = @import("unit_call.zig");
const err_name = @import("err_name.zig");
const io_util = @import("io_util.zig");
const mlx = @import("tensor.zig");
const vision_queue = @import("media_types.zig");
const split = @import("unit_split.zig");
const scheduler_call = @import("scheduler_call.zig");
const mlb_call = @import("model_load_billing_call.zig");
const scheduler = @import("scheduler.zig");
const state = @import("scheduler/state.zig");
const offline_runner = @import("offline_runner.zig");
const tp = @import("tp_types.zig");
const prefix_cache_ops = @import("prefix_cache_ops.zig");
const model_mod = @import("model.zig");
const model_registry_mod = @import("model_registry.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const chat_mod = @import("text_chat.zig").chat;
const script_ban = @import("text_chat.zig").script_ban;
const trunk = @import("trunk.zig");
const metrics_mod = @import("metrics.zig");
const offline_opts = @import("offline_opts.zig");
const adaptive_serving = @import("adaptive_serving.zig");
const cache_transfer = @import("cache_transfer.zig");
const cooler_warm = @import("cooler_warm.zig");
const arch_drafter = @import("arch/drafter.zig");
const sampler = @import("sampler.zig");
const round_cost_mod = @import("round_cost.zig");
const chip_mod = @import("chip.zig");
const log = @import("log.zig");
const mtp_policy = @import("mtp_policy.zig");
const spec_kind = @import("spec_kind.zig");
const slot_admission = @import("slot_admission.zig");

const Scheduler = state.Scheduler;
const Slot = state.Slot;
const SubmitParams = state.SubmitParams;
const LoadParams = state.LoadParams;
const GaugeState = state.GaugeState;
const LoadedModel = model_registry_mod.LoadedModel;
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;
const Trunk = trunk.Trunk;

pub const fns = struct {
    pub fn scheduler_init(allocator: std.mem.Allocator, io: std.Io, params_in: LoadParams, max_concurrent: u32) anyerror!*Scheduler {
        const params = if (params_in.use_server_defaults)
            (if (comptime split.call_model_load_billing_extern)
                mlb_call.applyServerDefaults(params_in)
            else
                @import("module_root").model_load_billing_backend.applyServerDefaults(params_in))
        else
            params_in;
        return scheduler.initImpl(allocator, io, params, max_concurrent);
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
    pub fn scheduler_closePrefill(slot: *Slot) void {
        return scheduler.closePrefill(slot);
    }
    pub fn scheduler_publishHotCacheResidency(sch: *Scheduler) void {
        return scheduler.publishHotCacheResidency(sch);
    }
    pub fn scheduler_collectLiveDonorIds(sch: *Scheduler, allocator: std.mem.Allocator, donor_ptr: usize, out: *std.ArrayList(u64)) void {
        var set: slot_admission.EntryIdSet = .{};
        defer set.deinit(allocator);
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            set.addLiveExcluding(allocator, sch, donor_ptr, null) catch {};
        }
        out.appendSlice(allocator, set.items()) catch {};
    }

    pub fn run_offlinePrompt(allocator: std.mem.Allocator, io: std.Io, opts: offline_opts.OfflinePromptOpts, config: *ModelConfig, tok: *Tokenizer, chat_config: *ChatConfig) anyerror!void {
        return offline_runner.runOfflinePrompt(allocator, io, opts, config, tok, chat_config);
    }
    pub fn tp_cancelLink() void {
        return tp.cancelLink();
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

    pub fn adaptive_initServices(rt: *adaptive_serving.RuntimeOpaque, sch: *Scheduler) void {
        return adaptive_serving.Runtime.fromOpaque(rt).initServicesImpl(sch);
    }
    pub fn adaptive_service(rt: *adaptive_serving.RuntimeOpaque) cache_transfer.Service {
        return adaptive_serving.serviceImpl(adaptive_serving.Runtime.fromOpaque(rt));
    }
    pub fn adaptive_parkExportsForUnload(entry: *LoadedModel) void {
        if (adaptive_serving.currentPtr().*) |rt| rt.parkExportsForUnload(entry);
    }
    pub fn adaptive_onModelReady(entry: *LoadedModel) void {
        if (adaptive_serving.currentPtr().*) |rt| rt.onModelReady(entry);
    }

    pub fn cooler_warm_served(io: std.Io, allocator: std.mem.Allocator, xfm: *Trunk, mtp_on: bool, aux_head: ?*anyopaque) anyerror!void {
        return cooler_warm.warmServed(io, allocator, xfm, arch_drafter.Drafter.fromModel(xfm, mtp_on, aux_head));
    }
    pub fn sampler_installSuppressMaskWith(xfm: *Trunk, tok: *const Tokenizer, exempt_ids: []const u32, ban_script: script_ban.Script, ban_source: []const u8) void {
        return sampler.installSuppressMaskWith(xfm, tok, exempt_ids, ban_script, ban_source);
    }
    pub fn round_cost_restoreTable(allocator: std.mem.Allocator, io: std.Io, config: *const ModelConfig, model_dir: []const u8, xfm: *Trunk) void {
        var quant_buf: [32]u8 = undefined;
        const quant = std.fmt.bufPrint(&quant_buf, "q{d}g{d}", .{
            config.quant_bits,
            config.quant_group_size,
        }) catch "q?";
        var os_buf: [64]u8 = undefined;
        const os_build = trunk.macosProductVersion(&os_buf) orelse "";
        const rc_layout: round_cost_mod.Layout = round_cost_mod.layoutFor(.{ .layout = config.costLayout() });
        xfm.spec.round_cost.layout = rc_layout;
        var rc_key_buf: [64]u8 = undefined;
        const rc_key = round_cost_mod.cacheKey(&rc_key_buf, chip_mod.chipBrand(), model_dir, quant, os_build, rc_layout, round_cost_mod.engineBuildId());
        xfm.spec.round_cost_key.set(rc_key);
        if (round_cost_mod.loadCached(allocator, io, rc_key, rc_layout)) |t| {
            xfm.spec.round_cost = t;
            log.info("[spec-cost] round-cost table restored ({d} width cells, {d} serial cells)\n", .{ t.restored, t.restored_serial });
            if (t.restored_dropped > 0) log.info("[spec-cost] dropped {d} implausible persisted cell(s)\n", .{t.restored_dropped});
        }
    }
    pub fn mtp_policy_resolveDepthCap(configured: u32, surface: spec_kind.MtpCostSurface) u32 {
        return mtp_policy.resolveMtpDepthCapForSurface(configured, surface);
    }
    pub fn mtp_policy_depthCapFree(configured: u32) u32 {
        return mtp_policy.mtpDepthCapFree(configured);
    }
    pub fn mtp_policy_warmVerifyCap(config: *const ModelConfig, depth_cap: u32) u32 {
        return mtp_policy.mtpWarmVerifyCap(config, depth_cap);
    }
};

pub const test_fns = if (build_options.test_seams) struct {
    pub fn initForTest(io: std.Io, allocator: std.mem.Allocator) Scheduler {
        return scheduler.initForTest(io_util.local(io), allocator);
    }
    pub fn respellPrompt(slot: *Slot) void {
        return scheduler.respellPrompt(slot);
    }
    pub fn admitPending(sch: *Scheduler) usize {
        return scheduler.admitPending(sch);
    }
    pub fn endPrefilling(sch: *Scheduler) void {
        return scheduler.endPrefilling(sch);
    }
    pub fn loopUnit(sch: *Scheduler, loop: *state.LoopState) bool {
        return scheduler.loopUnit(sch, loop);
    }
    pub fn failPrefill(slot: *Slot, ename: []const u8) void {
        return scheduler.failPrefill(slot, err_name.toError(ename));
    }
    pub fn failTick(active: []const *Slot, ename: []const u8, tag: []const u8) void {
        return scheduler.failTick(active, err_name.toError(ename), tag);
    }
    pub fn postPrefillTerminal(sch: *Scheduler, slot: *Slot) bool {
        return scheduler.postPrefillTerminal(sch, slot);
    }
    pub fn postPrefillTerminalWith(sch: *Scheduler, slot: *Slot, commit: scheduler_call.TestCommitFn) bool {
        return scheduler.postPrefillTerminalWith(sch, slot, commit);
    }
    pub fn cullDecoding(sch: *Scheduler) void {
        return scheduler.cullDecoding(sch);
    }
    pub fn cullDecodingWith(sch: *Scheduler, commit: scheduler_call.TestCommitFn) void {
        return scheduler.cullDecodingWith(sch, commit);
    }
    pub fn drainSlots(sch: *Scheduler, slots: []const *Slot) void {
        return scheduler.drainSlots(sch, slots);
    }
    pub fn cleanupSlot(sch: *Scheduler, s: *Slot) void {
        return scheduler.cleanupSlot(sch, s);
    }
    pub fn commitCancelledAtCleanup(sch: *Scheduler, s: *Slot, commit: scheduler_call.TestCommitFn) void {
        return scheduler.commitCancelledAtCleanup(sch, s, commit);
    }
    pub fn releaseRequestState(slot: *Slot, why: []const u8) void {
        return scheduler.releaseRequestState(slot, why);
    }
    pub fn releaseNativeStateWith(slot: *Slot, reason: []const u8) void {
        return scheduler.releaseNativeStateWith(slot, reason);
    }
    pub fn releaseNativeState(slot: *Slot) void {
        return scheduler.releaseNativeState(slot);
    }
    pub fn slotStateBytes(s: *const Slot) u64 {
        return scheduler.slotStateBytes(s);
    }
    pub fn flushLiveState(entry: *LoadedModel, why: []const u8) void {
        return scheduler.flushLiveState(entry, why);
    }
    pub fn commitSlotIfApplicable(sch: *Scheduler, slot: *Slot) void {
        return scheduler.commitSlotIfApplicable(sch, slot);
    }
    pub fn prefillUnit(sch: *Scheduler, slot: *Slot) anyerror!state.PrefillStep {
        return scheduler.prefillUnit(sch, slot);
    }
    pub fn runPrefill(sch: *Scheduler, slot: *Slot) anyerror!void {
        return scheduler.runPrefill(sch, slot);
    }
    pub fn runDecodeTick(sch: *Scheduler, active: []*Slot) anyerror!void {
        return scheduler.runDecodeTick(sch, active);
    }
    pub fn orphanVision(sch: *Scheduler, ve: mlx.mlx_array) void {
        return scheduler.orphanVisionImpl(sch, ve);
    }
    pub fn popCleanupLocked(sch: *Scheduler) ?*Slot {
        return scheduler.popCleanupLockedImpl(sch);
    }
    pub fn drainCleanupQueue(sch: *Scheduler) void {
        return scheduler.drainCleanupQueueImpl(sch);
    }
    pub fn deinitCleanupQueueForTest(sch: *Scheduler) void {
        return scheduler.deinitCleanupQueueForTestImpl(sch);
    }
    pub fn takeTeardownLocked(sch: *Scheduler, batch: []*Slot) state.TeardownTake {
        return scheduler.takeTeardownLocked(sch, batch);
    }
    pub fn destroyAbandoned(head: ?*Slot) void {
        return scheduler.destroyAbandoned(head);
    }
    pub fn takeOrphanedVisionLocked(sch: *Scheduler, out: *[vision_queue.orphan_vision_cap]mlx.mlx_array) usize {
        return scheduler.takeOrphanedVisionLocked(sch, out);
    }
    pub fn finalizeSlotOnce(sch: *Scheduler, slot: *Slot, mode: state.FinalizeMode) void {
        return scheduler.finalizeSlotOnce(sch, slot, mode);
    }
} else struct {};

pub fn exportAll() void {
    unit_call.verifySigs(scheduler_call.Sigs, fns);
    unit_call.exportAll("sushi_scheduler_", fns);
    if (comptime build_options.test_seams) {
        unit_call.verifySigs(scheduler_call.TestSigs, test_fns);
        unit_call.exportAll("sushi_scheduler_test_", test_fns);
    }
}
