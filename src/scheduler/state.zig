//! Scheduler struct layout, lightweight state types, and thin cross-unit dispatch facade.
//!
//! Kept strictly free of `@import("../scheduler.zig")`, `inference_loop.zig`, `decode_tick.zig`,
//! `model_lifecycle.zig`, `queue_ops.zig`, `model_load.zig`, and `prefill_job.zig` so `host.o`
//! can hold `*Scheduler`, read lock-guarded gauges/sessions, and call scheduler operations via
//! `engine_call` (`sushi_engine_*`) without compiling or cache-watching `src/scheduler.zig`.
const std = @import("std");
const build_options = @import("build_options");
const io_util = @import("../io_util.zig");
const metrics_mod = @import("../metrics.zig");
const mlx = @import("../tensor.zig");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const prefix_cache_ops = @import("../prefix_cache_ops_types.zig");
const runtime_state = @import("../runtime_state.zig");
const sched_policy = @import("../sched_policy.zig");
const streaming_budget = @import("../billing/budget.zig");
const tokenizer_mod = @import("../text_chat.zig").tokenizer;
const trunk = @import("../trunk.zig");
const vision_queue = @import("../media_types.zig");
const model_load_params = @import("../model_load/params.zig");
const split = @import("../unit_split.zig");
const scheduler_call = @import("../scheduler_call.zig");
const mlb_call = @import("../model_load_billing_call.zig");

pub const control_plane = @import("control_plane.zig");
pub const prefill_driver = @import("prefill_driver.zig");
pub const prefix_ops = @import("prefix_ops.zig");
pub const services_mod = @import("services.zig");
pub const slot_mod = @import("slot.zig");
pub const token_sink = @import("token_sink.zig");

const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;

pub const FinalizeMode = slot_mod.FinalizeMode;
pub const PrefillStep = prefill_driver.PrefillStep;
pub const SlotPrefill = prefill_driver.SlotPrefillFor(vision_queue.MediaEncode);
pub const DeferredFinish = slot_mod.DeferredFinish;
pub const EndTurnForTest = slot_mod.EndTurnForTest;
pub const NextResult = slot_mod.NextResult;
pub const PrefillProgress = slot_mod.PrefillProgress;
pub const CancelReason = slot_mod.CancelReason;
pub const CheckpointPlan = services_mod.CheckpointPlan;
pub const Services = services_mod.Services;
pub const SubmitParams = slot_mod.SubmitParams;
pub const Slot = slot_mod.Slot;
pub const ExecPhase = slot_mod.ExecPhase;
pub const LoadParams = model_load_params.LoadParams;
pub const MemResolver = model_load_params.MemResolver;
pub const DiskResolver = model_load_params.DiskResolver;

/// A session row with `request_id` 0 is a cached entry, not a request, so live ids start at 1.
pub const first_request_id: u64 = 1;

pub const load_refusal_cap = control_plane.load_refusal_cap;
pub const BudgetRevise = control_plane.BudgetRevise;
pub const LoadRequest = control_plane.LoadRequestFor(streaming_budget.FitResolver);
pub const UnloadRequest = control_plane.UnloadRequest;
pub const LoadReport = control_plane.LoadReport;
pub const AdminQueue = control_plane.AdminQueueFor(LoadRequest, prefix_cache_ops.ClearRequest);
pub const AdminCmd = AdminQueue.Command;

/// How long an unload waits for the requests that hold its model before refusing with `error.ModelBusy`.
pub const UNLOAD_DRAIN_MS: i64 = 30_000;

pub const TeardownTake = struct {
    cleanup_n: usize,
    abandoned: ?*Slot,
    admin: ?AdminCmd,
};

pub const UnloadedIdle = struct { id: []const u8, bytes: u64 };

pub const GaugeState = struct {
    phases: metrics_mod.Phases,
    busy: bool,
};

/// Recruit chain context stored on `Scheduler` while a packed multi-prompt prefill group forms.
/// `sch` and `loop` are type-erased pointers (`*Scheduler`, `*LoopState`) so
/// `Scheduler` layout stays independent of `inference_loop.zig`.
pub const PackedRecruitCtx = struct {
    sch: *anyopaque,
    loop: *anyopaque,
    lead: *const LoadedModel,
};

/// The inference loop's state across passes (`packed_group` is type-erased `?*prefill_job.PackedGroup`
/// so `state.zig` stays independent of `prefill_job.zig`).
pub const LoopState = struct {
    active: std.ArrayList(*Slot) = .empty,
    /// What the streams decoding are owed since the last prefill unit.
    share: sched_policy.DecodeShare = .{},
    /// Wall-time deficit tracker across active decoding models (single-model bypasses).
    model_share: sched_policy.ModelDecodeShare = .{},
    /// Last model identity ticked by `decodeTick`; switching models advances `work_epoch` so cross-model
    /// ticks never pollute `EpochClock` / MTP timing samples.
    last_decode_model: ?usize = null,
    /// The slot that unit was, while its prefill still runs.
    paid_for: ?*Slot = null,
    /// Since the streams decoding last ticked: the burst-prefill gate serves them once they waited too long.
    /// Null while no decoders are active; started when decoders first wait behind a burst and reset only when
    /// a decode tick actually runs.
    decode_idle: ?io_util.Stopwatch = null,
    /// Type-erased `?*prefill_job.PackedGroup` storage, held here so it outlives a member's yield-before-finish.
    packed_group: ?*anyopaque = null,
    /// Recursion depth while a recruit chain is running members' units reentrantly (guards against nested formation).
    packed_recruit_depth: usize = 0,
    /// Slots already visited during the active recruit chain (prevents re-recruiting a slot that yielded/declined).
    packed_visited: [trunk.MAX_BATCH_ROWS]*Slot = undefined,
    packed_visited_n: usize = 0,
    /// The recruit chain's context (scheduler + this loop + lead model), alive while a group is forming.
    packed_recruit_ctx: PackedRecruitCtx = undefined,
};

/// Per-loaded-model runtime mount owned by `Scheduler`.
pub const ModelRuntime = struct {
    /// Active (most recently loaded) resident model, null when headless or unloaded.
    entry: ?*LoadedModel = null,
    /// Active model's drafter block size (0 when no drafter is bound).
    drafter_block_size: u32 = 0,
    /// Borrowed drafter path from the active `LoadedModel` (empty when unbound).
    drafter_path: []const u8 = "",
    /// Monotonic counter incremented on every mount or reset transition.
    load_generation: u64 = 0,
    /// Set on unload: the OS hands freed pages back lazily, so the budget revise repeats
    /// before each prefill batch while this is armed and settles as the ceiling recovers.
    budget_revise_sw: ?io_util.Stopwatch = null,

    pub fn isLoaded(self: *const ModelRuntime) bool {
        return self.entry != null;
    }

    pub fn config(self: *const ModelRuntime) ?*const model_mod.ModelConfig {
        const m = self.entry orelse return null;
        return m.config;
    }

    pub fn tokenizer(self: *const ModelRuntime) ?*const tokenizer_mod.Tokenizer {
        const m = self.entry orelse return null;
        return m.tokenizer;
    }

    pub fn hotPrefixCache(self: *const ModelRuntime) ?*prefix_cache_mod.HotPrefixCache {
        const m = self.entry orelse return null;
        return if (m.prefix_cache) |*hc| hc else null;
    }

    pub fn mount(self: *ModelRuntime, entry: *LoadedModel) void {
        self.entry = entry;
        self.drafter_block_size = entry.drafter_block_size;
        self.drafter_path = entry.drafter_path;
        self.load_generation +%= 1;
    }

    pub fn armBudgetRevise(self: *ModelRuntime, io: std.Io) void {
        self.budget_revise_sw = io_util.Stopwatch.init(io);
    }

    pub fn clearBudgetRevise(self: *ModelRuntime) void {
        self.budget_revise_sw = null;
    }

    pub fn reset(self: *ModelRuntime) void {
        self.entry = null;
        self.drafter_block_size = 0;
        self.drafter_path = "";
        self.budget_revise_sw = null;
        self.load_generation +%= 1;
    }

    pub fn deinit(self: *ModelRuntime, registry: *ModelRegistry, io: std.Io) void {
        registry.mutex.lockUncancelable(io);
        defer registry.mutex.unlock(io);
        var it = registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const e = entry_ptr.*;
            if (e.state == .ready or e.state == .evicting) {
                e.unloadResident();
                registry.finalizeEvictionLocked(e);
            }
        }
        self.reset();
    }
};

/// Cohesive startup-load synchronization and error-reporting state embedded on `Scheduler`.
pub const StartupState = struct {
    started: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    load_failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    load_error_name: ?[]const u8 = null,
    prechecked: bool = false,
    pin: ?*LoadedModel = null,
};

/// Per-slot cached `sched.requestBytes(s)` entry keyed by `(slot ptr, requestResidencyStamp)`.
pub const SlotReqBytesCache = struct {
    slot: usize = 0,
    stamp: u64 = 0,
    bytes: u64 = 0,
};

pub fn setSkipMemPreflight(on: bool) void {
    runtime_state.setSkipMemPreflight(on);
}

pub fn skipMemPreflight() bool {
    return runtime_state.skipMemPreflight();
}

pub const prefillInterleaveEnabled = prefill_driver.prefillInterleaveEnabled;

pub fn prefillDecodeShare() f32 {
    return if (prefillInterleaveEnabled()) runtime_state.shared().prefill_decode_share else 0;
}

pub fn prefillDecodeShareFor(n_dec: usize, n_pref: usize) f32 {
    if (!prefillInterleaveEnabled()) return 0;
    const st = runtime_state.shared();
    const base = sched_policy.effectiveDecodeShare(st.prefill_decode_share, st.prefill_decode_share_explicit, n_dec, n_pref);
    const policy = @import("suffix_policy.zig");
    if (n_pref != 0 and n_dec >= 4 and n_dec <= 8 and policy.enabled("SUSHI_DYNAMIC_SHARE")) return policy.share(base, n_dec, n_pref);
    return base;
}

pub fn submitTestScheduler(allocator: std.mem.Allocator, max_concurrent: u32) Scheduler {
    if (comptime !build_options.test_seams) @compileError("submitTestScheduler is test-only");
    var sch = Scheduler.initForTest(std.testing.io, allocator);
    sch.kv_quant = .dense;
    sch.queue_cap = max_concurrent;
    return sch;
}

const state_self = @This();

/// Continuous-batching scheduler. One per server. Owns the inference thread, the queue of
/// in-flight slots, and the loaded model runtime state.
pub const Scheduler = struct {
    comptime {
        const cl = std.atomic.cache_line;
        if (@alignOf(Scheduler) < cl) @compileError("Scheduler alignment must be at least one cache line");
        const isolated = [_][]const u8{ "queue_mu", "digest_mu", "req_seq" };
        for (isolated, 0..) |name_a, i| {
            const a_start = @offsetOf(Scheduler, name_a) / cl;
            const a_end = (@offsetOf(Scheduler, name_a) + @sizeOf(@FieldType(Scheduler, name_a)) - 1) / cl;
            for (isolated[i + 1 ..]) |name_b| {
                const b_start = @offsetOf(Scheduler, name_b) / cl;
                const b_end = (@offsetOf(Scheduler, name_b) + @sizeOf(@FieldType(Scheduler, name_b)) - 1) / cl;
                if (!(a_end < b_start or b_end < a_start)) {
                    @compileError("Scheduler." ++ name_a ++ " and Scheduler." ++ name_b ++ " share a cache line");
                }
            }
            for (@typeInfo(Scheduler).@"struct".field_names) |fname| {
                const fsize = @sizeOf(@FieldType(Scheduler, fname));
                if (fsize == 0) continue;
                if (std.mem.eql(u8, fname, name_a)) continue;
                const f_start = @offsetOf(Scheduler, fname) / cl;
                const f_end = (@offsetOf(Scheduler, fname) + fsize - 1) / cl;
                if (!(a_end < f_start or f_end < a_start)) {
                    @compileError("Scheduler." ++ name_a ++ " shares a cache line with Scheduler." ++ fname);
                }
            }
        }
    }

    queue_mu: std.Io.Mutex align(2 * std.atomic.cache_line),
    digest_mu: std.Io.Mutex align(2 * std.atomic.cache_line) = .init,
    req_seq: std.atomic.Value(u64) align(2 * std.atomic.cache_line) = .init(first_request_id),

    allocator: std.mem.Allocator align(std.atomic.cache_line),
    io: std.Io,

    registry: *ModelRegistry,
    current_model: ?*LoadedModel,
    model_runtime: state_self.ModelRuntime = .{},

    drafter_block_size: u32,
    kv_quant: ?trunk.KVQuantConfig,
    ctx_size_flag: u32,
    prefix_cache_mem_resolver: ?MemResolver,
    prefix_cache_disk_resolver: ?DiskResolver,
    memory_budget_tenths: u32 = 0,
    weight_budget_tenths: u32 = 0,
    ssd_budget_bytes: u64,
    expert_cache_fit_resolver: ?streaming_budget.FitResolver,
    ssm_checkpoint_stride: u32,
    ssm_checkpoint_max: u32,
    mtp: ?bool,
    mtp_head_kv_quant: bool,
    mtp_depth: u32,
    primary_model_dir: []const u8,

    resident_live_kv_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    slot_req_bytes_cache: [32]SlotReqBytesCache = @splat(.{}),
    slot_req_bytes_next: usize = 0,

    live_sessions: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined,
    live_session_count: usize = 0,
    live_unflushed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    submitted_for_test: u64 = 0,
    services: Services = .{},
    end_turn_for_test: ?EndTurnForTest = null,
    cancel_after_chunks_for_test: ?u32 = null,
    cached_sessions: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined,
    cached_session_count: usize = 0,

    work_epoch: u64 = 0,
    in_hosted_tick: bool = false,
    deferred_mlx_pool_return: bool = false,
    deferred_engine_pool_trim: bool = false,
    hosted_ticks_total: u64 = 0,
    hosted_ns_total: u64 = 0,

    max_concurrent: u32,
    force_batched: bool,

    adaptive_exit: ?struct { ctx: *anyopaque, run: *const fn (*anyopaque) void } = null,
    queue_cond: std.Io.Condition,
    pending: std.ArrayList(*Slot),
    decoding: std.ArrayList(*Slot),
    admin: AdminQueue,
    tiers_declined: std.atomic.Value(u32),
    rearm: control_plane.RearmState,
    cleanup_head: ?*Slot,
    cleanup_tail: ?*Slot,
    pass_cond: std.Io.Condition,
    pass_waiters: std.atomic.Value(u32),
    abandoned: ?*Slot,
    orphan_vision: [vision_queue.orphan_vision_cap]mlx.mlx_array,
    orphan_vision_n: usize,
    prefilling: std.ArrayList(*Slot),
    live_hold: services_mod.LiveHold = .{},
    tick_joined_rows: u32 = 0,
    tick_step_weight_bytes: u64 = 0,
    metrics: ?*metrics_mod.Metrics,
    packed_group: ?*anyopaque = null,
    packed_recruit_ctx: PackedRecruitCtx = undefined,
    inflight_prefill_tokens: std.atomic.Value(u64),
    inflight_prefill_expected: std.atomic.Value(u64),
    in_flight: u32,
    queue_cap: u32,
    restore_unit_bytes: u64 = sched_policy.RESTORE_UNIT_BYTES,
    submit_cond: std.Io.Condition,

    inference_thread: ?std.Thread,
    test_skip_warm: bool = false,
    budget_revise_gen: std.atomic.Value(u64) = .init(0),
    shutdown: std.atomic.Value(bool),
    draining: bool,
    parked: bool = false,
    startup: StartupState,

    pub const GaugeState = state_self.GaugeState;
    pub const ModelRuntime = state_self.ModelRuntime;
    pub const UnloadedIdle = state_self.UnloadedIdle;

    /// `UNLOAD_DRAIN_MS`, which a test shortens via `test_seam_cells` (`test_seams = true` only).
    pub inline fn unloadDrainMs() i64 {
        return if (comptime build_options.test_seams) unloadDrainMsPtr().* else UNLOAD_DRAIN_MS;
    }

    pub inline fn unloadDrainMsPtr() *i64 {
        comptime std.debug.assert(build_options.test_seams);
        return &@import("../test_seam_cells.zig").state().scheduler_unload_drain_ms;
    }

    pub fn init(allocator: std.mem.Allocator, io: std.Io, params: LoadParams, max_concurrent: u32) anyerror!*Scheduler {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerInit(allocator, io, params, max_concurrent);
        return @import("module_root").scheduler_backend.scheduler.initImpl(allocator, io, params, max_concurrent);
    }

    pub fn awaitStartupLoad(self: *Scheduler) anyerror!void {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerAwaitStartupLoad(self);
        return @import("module_root").scheduler_backend.scheduler.awaitStartupLoadImpl(self);
    }

    pub fn hotPrefixCache(self: *const Scheduler) ?*prefix_cache_mod.HotPrefixCache {
        const model = self.current_model orelse return null;
        return if (model.prefix_cache) |*hc| hc else null;
    }

    /// Rebinds `self.io` onto the caller compile unit's `std.Io.Threaded` vtable under `-Dunits=true`
    /// without mutating the concurrently shared `Scheduler.io` field.
    pub inline fn localIo(self: *const Scheduler) std.Io {
        return io_util.local(self.io);
    }

    pub fn beginModelLoad(self: *Scheduler) void {
        self.drafter_block_size = 0;
    }

    pub fn syncModelRuntime(self: *Scheduler) void {
        if (self.current_model) |entry| {
            self.model_runtime.mount(entry);
            self.drafter_block_size = entry.drafter_block_size;
            return;
        }
        self.resetActiveModelFields();
    }

    pub fn onModelUnloaded(self: *Scheduler, entry: *LoadedModel) void {
        if (self.current_model == null or self.current_model == entry or self.model_runtime.entry == entry) {
            self.model_runtime.reset();
            self.current_model = null;
            self.drafter_block_size = 0;
        }
        self.model_runtime.armBudgetRevise(self.io);
        self.clearResidentCountersIfEmpty();
    }

    pub fn resetModelRuntime(self: *Scheduler) void {
        self.model_runtime.reset();
        self.current_model = null;
        self.drafter_block_size = 0;
        self.live_unflushed.store(false, .release);
        self.resident_live_kv_bytes.store(0, .monotonic);
    }

    pub fn deinitLoadedModels(self: *Scheduler) void {
        self.model_runtime.deinit(self.registry, self.io);
        self.current_model = null;
        self.drafter_block_size = 0;
        self.live_unflushed.store(false, .release);
        self.resident_live_kv_bytes.store(0, .monotonic);
    }

    fn resetActiveModelFields(self: *Scheduler) void {
        const sw = self.model_runtime.budget_revise_sw;
        self.model_runtime.reset();
        self.model_runtime.budget_revise_sw = sw;
        self.current_model = null;
        self.drafter_block_size = 0;
        self.clearResidentCountersIfEmpty();
    }

    fn clearResidentCountersIfEmpty(self: *Scheduler) void {
        self.registry.mutex.lockUncancelable(self.io);
        const remaining = self.registry.countLoadedLocked();
        self.registry.mutex.unlock(self.io);
        if (remaining == 0) {
            self.live_unflushed.store(false, .release);
            self.resident_live_kv_bytes.store(0, .monotonic);
        }
    }

    pub fn releaseStartupPin(self: *Scheduler) void {
        const entry = self.startup.pin orelse return;
        self.startup.pin = null;
        self.registry.releaseStatus(entry);
    }

    pub fn deinit(self: *Scheduler) void {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerDeinit(self);
        return @import("module_root").scheduler_backend.scheduler.deinitImpl(self);
    }

    pub fn shutdownGate(self: *const Scheduler) control_plane.ShutdownGate {
        return .{
            .draining = &self.draining,
            .shutdown = &self.shutdown,
            .external_shutdown = self.services.shutdown_flag,
        };
    }

    pub fn prefixHost(self: *Scheduler) prefix_ops.PrefixHost {
        return @import("module_root").scheduler_backend.scheduler.prefixHostImpl(self);
    }

    pub fn cullTarget(self: *Scheduler) prefix_ops.CullTarget {
        return @import("module_root").scheduler_backend.scheduler.cullTargetImpl(self);
    }

    pub fn prefillHost(self: *Scheduler) prefill_driver.PrefillHost {
        return @import("module_root").scheduler_backend.scheduler.prefillHostImpl(self);
    }

    pub fn refusingLocked(self: *const Scheduler) bool {
        return self.shutdownGate().isRefusing();
    }

    pub fn residencyTarget(self: *Scheduler) control_plane.ResidencyTarget {
        return @import("module_root").scheduler_backend.scheduler.residencyTargetImpl(self);
    }

    pub fn budgetReviseTarget(self: *Scheduler) control_plane.BudgetReviseTarget {
        return @import("module_root").scheduler_backend.scheduler.budgetReviseTargetImpl(self);
    }

    pub fn failQueuedWaiters(self: *Scheduler) void {
        self.admin.failQueuedWaiters(self.io);
    }

    pub fn postAdmin(self: *Scheduler, cmd: AdminCmd) (error{Shutdown} || std.mem.Allocator.Error)!void {
        return self.admin.post(self.allocator, self.localIo(), &self.queue_mu, &self.queue_cond, cmd, self.shutdownGate());
    }

    pub fn setEndTurnForTest(self: *Scheduler, v: ?EndTurnForTest) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        self.end_turn_for_test = v;
    }

    pub fn setCancelAfterChunksForTest(self: *Scheduler, n: ?u32) void {
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        self.cancel_after_chunks_for_test = n;
    }

    pub fn submit(self: *Scheduler, params: SubmitParams) anyerror!*Slot {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerSubmit(self, params);
        return @import("module_root").scheduler_backend.scheduler.submitImpl(self, params);
    }

    pub fn replaceForContinuation(self: *Scheduler, old_slot: *Slot, params: SubmitParams) anyerror!*Slot {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerReplaceForContinuation(self, old_slot, params);
        return @import("module_root").scheduler_backend.scheduler.replaceForContinuationImpl(self, old_slot, params);
    }

    pub fn orphanVision(self: *Scheduler, ve: mlx.mlx_array) void {
        if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testOrphanVision(self, ve);
        @import("module_root").scheduler_backend.scheduler.orphanVisionImpl(self, ve);
    }

    pub fn complete(self: *Scheduler, slot: *Slot) void {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerComplete(self, slot);
        return @import("module_root").scheduler_backend.scheduler.completeImpl(self, slot);
    }

    pub fn pushCleanupLocked(self: *Scheduler, slot: *Slot) void {
        @import("module_root").scheduler_backend.scheduler.pushCleanupLockedImpl(self, slot);
    }

    pub fn popCleanupLocked(self: *Scheduler) ?*Slot {
        if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testPopCleanupLocked(self);
        return @import("module_root").scheduler_backend.scheduler.popCleanupLockedImpl(self);
    }

    pub fn cleanupSettledLocked(self: *const Scheduler) bool {
        return @import("module_root").scheduler_backend.scheduler.cleanupSettledLockedImpl(self);
    }

    pub fn drainCleanupQueue(self: *Scheduler) void {
        if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testDrainCleanupQueue(self);
        @import("module_root").scheduler_backend.scheduler.drainCleanupQueueImpl(self);
    }

    pub fn deinitCleanupQueueForTest(self: *Scheduler) void {
        if (comptime build_options.test_seams and split.call_scheduler_extern) return scheduler_call.testDeinitCleanupQueueForTest(self);
        @import("module_root").scheduler_backend.scheduler.deinitCleanupQueueForTestImpl(self);
    }

    pub fn leavePass(self: *Scheduler, slot: *Slot) void {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerLeavePass(self, slot);
        return @import("module_root").scheduler_backend.scheduler.leavePassImpl(self, slot);
    }

    pub fn leavePassBatch(self: *Scheduler, slots: []const *Slot) void {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerLeavePassBatch(self, slots);
        return @import("module_root").scheduler_backend.scheduler.leavePassBatchImpl(self, slots);
    }

    pub fn quiesce(self: *Scheduler, slot: *Slot) void {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerQuiesce(self, slot);
        return @import("module_root").scheduler_backend.scheduler.quiesceImpl(self, slot);
    }

    pub fn beginShutdown(self: *Scheduler) void {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerBeginShutdown(self);
        return @import("module_root").scheduler_backend.scheduler.beginShutdownImpl(self);
    }

    pub fn wakeInferenceLoop(self: *Scheduler) void {
        self.queue_mu.lockUncancelable(self.io);
        self.queue_cond.broadcast(self.io);
        self.queue_mu.unlock(self.io);
    }

    pub fn stillHeld(self: *Scheduler, buf: []u8) []const u8 {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerStillHeld(self, buf);
        return @import("module_root").scheduler_backend.scheduler.stillHeldImpl(self, buf);
    }

    pub fn takeRequestId(self: *Scheduler) u64 {
        return self.req_seq.fetchAdd(1, .monotonic);
    }

    pub fn beginTickJoined(self: *Scheduler) void {
        self.tick_joined_rows = 0;
    }

    pub fn noteJoinedForward(self: *Scheduler, rows: usize) void {
        if (rows < 2) return;
        self.tick_joined_rows = @max(self.tick_joined_rows, @as(u32, @intCast(rows)));
    }

    pub fn publishTickJoined(self: *Scheduler) void {
        if (self.metrics) |m| m.batched_group_size.set(self.tick_joined_rows);
    }

    pub fn resetJoinedGauge(self: *Scheduler) void {
        if (self.metrics) |m| m.batched_group_size.set(0);
    }

    pub fn gaugeState(self: *Scheduler) state_self.GaugeState {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerGaugeState(self);
        return @import("module_root").scheduler_backend.scheduler.gaugeStateImpl(self);
    }

    pub fn phaseCounts(self: *Scheduler) metrics_mod.Phases {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerPhaseCounts(self);
        return @import("module_root").scheduler_backend.scheduler.phaseCountsImpl(self);
    }

    pub fn cancelSlotById(self: *Scheduler, request_id: u64) bool {
        if (comptime split.call_scheduler_extern) return scheduler_call.schedulerCancelSlotById(self, request_id);
        return @import("module_root").scheduler_backend.scheduler.cancelSlotByIdImpl(self, request_id);
    }

    pub fn ensureLoaded(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) anyerror!*LoadedModel {
        if (comptime split.call_model_load_billing_extern) return mlb_call.schedulerEnsureLoaded(self, id_or_empty, report);
        return @import("module_root").model_load_billing_backend.model_lifecycle.ensureLoaded(self, id_or_empty, report);
    }

    pub fn ensureLoadedFresh(self: *Scheduler, id_or_empty: []const u8, report: ?*LoadReport) anyerror!*LoadedModel {
        if (comptime split.call_model_load_billing_extern) return mlb_call.schedulerEnsureLoadedFresh(self, id_or_empty, report);
        return @import("module_root").model_load_billing_backend.model_lifecycle.ensureLoadedFresh(self, id_or_empty, report);
    }

    pub fn release(self: *Scheduler, lm: *LoadedModel) void {
        if (comptime split.call_model_load_billing_extern) return mlb_call.schedulerRelease(self, lm);
        return @import("module_root").model_load_billing_backend.model_lifecycle.release(self, lm);
    }

    pub fn releaseStatus(self: *Scheduler, lm: *LoadedModel) void {
        if (comptime split.call_model_load_billing_extern) return mlb_call.schedulerReleaseStatus(self, lm);
        return @import("module_root").model_load_billing_backend.model_lifecycle.releaseStatus(self, lm);
    }

    pub fn unloadModel(self: *Scheduler, id_or_empty: []const u8) anyerror!void {
        if (comptime split.call_model_load_billing_extern) return mlb_call.schedulerUnloadModel(self, id_or_empty);
        return @import("module_root").model_load_billing_backend.model_lifecycle.unloadModel(self, id_or_empty);
    }

    pub fn unloadModelIfIdle(self: *Scheduler, id_or_empty: []const u8, idle_window_ms: ?i64) anyerror!void {
        if (comptime split.call_model_load_billing_extern) return mlb_call.schedulerUnloadModelIfIdle(self, id_or_empty, idle_window_ms);
        return @import("module_root").model_load_billing_backend.model_lifecycle.unloadModelIfIdle(self, id_or_empty, idle_window_ms);
    }

    pub fn requestDiskRearm(self: *Scheduler) void {
        if (comptime split.call_model_load_billing_extern) return mlb_call.schedulerRequestDiskRearm(self);
        return @import("module_root").model_load_billing_backend.model_lifecycle.requestDiskRearm(self);
    }

    pub fn prefixAdmin(self: *Scheduler, req_in: prefix_cache_ops.ClearRequest) anyerror!prefix_cache_ops.ClearRequest {
        if (comptime split.call_model_load_billing_extern) return mlb_call.schedulerPrefixAdmin(self, req_in);
        return @import("module_root").model_load_billing_backend.model_lifecycle.prefixAdmin(self, req_in);
    }

    pub fn unloadLruIdleModel(self: *Scheduler, keep: []const u8) ?state_self.UnloadedIdle {
        if (comptime split.call_model_load_billing_extern) return mlb_call.schedulerUnloadLruIdleModel(self, keep);
        return @import("module_root").model_load_billing_backend.model_lifecycle.unloadLruIdleModel(self, keep);
    }

    pub fn batchVerdict(self: *const Scheduler, slot: *const Slot) sched_policy.BatchVerdict {
        return @import("module_root").scheduler_backend.scheduler.batchVerdictImpl(self, slot);
    }

    pub fn initForTest(io: std.Io, allocator: std.mem.Allocator) Scheduler {
        if (comptime !build_options.test_seams) @compileError("Scheduler.initForTest is test-only");
        if (comptime split.call_scheduler_extern) return scheduler_call.testInitForTest(io, allocator);
        return @import("module_root").scheduler_backend.scheduler.initForTest(io, allocator);
    }
};
