//! Unit tests extracted from `src/scheduler.zig`.
//! Rooted in `src/tests_generate.zig` (`zig build test -Dtest-step=test-generate`).
const std = @import("std");
const testing = std.testing;
const test_note = @import("test_note.zig");
const testTrunk = @import("test_support.zig").testTrunk;
const arch_handle = @import("arch/handle.zig");
const sched_policy = @import("sched_policy.zig");
const mlx = @import("tensor.zig");
const mlx_pages = @import("tensor_pages.zig");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const generate_mod = @import("generate.zig");
const decode_constraints = @import("text_chat.zig").decode_constraints;
const prefill_job = @import("prefill_job.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const chat_mod = @import("text_chat.zig").chat;
const prefix_cache_mod = @import("prefix_cache_client.zig");
const metrics_mod = @import("metrics.zig");
const model_registry_mod = @import("model_registry.zig");
const FolderId = @import("folder_identity.zig").FolderId;
const log = @import("log.zig");
const io_util = @import("io_util.zig");
const bills_policy = @import("billing/policy.zig");
const model_load = @import("model_load.zig");
const prefix_cache_admin = @import("prefix_cache_admin.zig");
const sched = @import("arch/sched.zig");
const slot_admission = @import("slot_admission.zig");
const slot_outcome = @import("slot_outcome.zig");
const services_mod = @import("scheduler/services.zig");
const streaming_budget = @import("billing/budget.zig");
const vision_queue = @import("media_types.zig");
const scheduler = @import("scheduler.zig");
const mtp_tick = @import("mtp_tick.zig");
const engine_core = @import("tensor/core.zig");
const plan_api = @import("tensor/plan/plan_api.zig");
const arena_host = @import("tensor/plan/arena_host.zig");
const sample_arena = @import("tensor/plan/sample_arena.zig");

const KVCache = trunk.KVCache;
const SSMCacheEntry = trunk.SSMCacheEntry;
const ModelConfig = model_mod.ModelConfig;
const Generator = generate_mod.Generator;
const Drafter = @import("arch/drafter.zig").Drafter;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;

const prefill_driver = scheduler.prefill_driver;
const prefix_ops = scheduler.prefix_ops;
const slot_exit = scheduler.slot_exit;
const slot_mod = scheduler.slot_mod;
const test_harness_mod = scheduler.test_harness_mod;

const CancelReason = scheduler.CancelReason;
const CheckpointPlan = scheduler.CheckpointPlan;
const EndTurnForTest = scheduler.EndTurnForTest;
const LoadReport = scheduler.LoadReport;
const LoadRequest = scheduler.LoadRequest;
const LoopState = scheduler.LoopState;
const PrefillStep = scheduler.PrefillStep;
const Scheduler = scheduler.Scheduler;
const Slot = scheduler.Slot;
const SlotPrefill = scheduler.SlotPrefill;
const SubmitParams = scheduler.SubmitParams;
const UnloadRequest = scheduler.UnloadRequest;
const cleanupSlot = scheduler.cleanupSlot;
const closePrefill = scheduler.closePrefill;
const commitCancelledAtCleanup = scheduler.commitCancelledAtCleanup;
const commitSlotIfApplicable = scheduler.commitSlotIfApplicable;
const cullDecoding = scheduler.cullDecoding;
const cullDecodingWith = scheduler.cullDecodingWith;
const destroyAbandoned = scheduler.destroyAbandoned;
const drainSlots = scheduler.drainSlots;
const endPrefilling = scheduler.endPrefilling;
const expectError = scheduler.expectError;
const failPrefill = scheduler.failPrefill;
const failTick = scheduler.failTick;
const first_request_id = scheduler.first_request_id;
const hasReadyHostedSlot = scheduler.hasReadyHostedSlot;
const isHostedSlotEligible = scheduler.isHostedSlotEligible;
const loopGuardTick = scheduler.loopGuardTick;
const loopUnit = scheduler.loopUnit;
const postPrefillTerminalWith = scheduler.postPrefillTerminalWith;
const prefillDecodeShare = scheduler.prefillDecodeShare;
const prefillInterleaveEnabled = scheduler.prefillInterleaveEnabled;
const releaseNativeStateWith = scheduler.releaseNativeStateWith;
const releaseRequestState = scheduler.releaseRequestState;
const runDecodeTick = scheduler.runDecodeTick;
const submitTestScheduler = scheduler.submitTestScheduler;
const takeTeardownLocked = scheduler.takeTeardownLocked;
const testSlotModel = scheduler.testSlotModel;
const publishLiveTokens = scheduler.publishLiveTokens;

const sched_hooks = scheduler.test_hooks;
const TO_PREFILL_MAX = sched_hooks.TO_PREFILL_MAX;
const FillWaitCtx = sched_hooks.FillWaitCtx;
const admitForPrefillLocked = sched_hooks.admitForPrefillLocked;
const admitPendingLocked = sched_hooks.admitPendingLocked;
const coldLoadDisk = sched_hooks.coldLoadDisk;
const decodeTick = sched_hooks.decodeTick;
const decodeTickWith = sched_hooks.decodeTickWith;
const decodeTickWithHosted = sched_hooks.decodeTickWithHosted;
const deinitSlotsReturningPool = sched_hooks.deinitSlotsReturningPool;
const deinitSlotsReturningPoolDeferred = sched_hooks.deinitSlotsReturningPoolDeferred;
const flushDeferredPoolReturn = scheduler.flushDeferredPoolReturn;
const liveWorkCount = sched_hooks.liveWorkCount;
const endPrefillPass = sched_hooks.endPrefillPass;
const evictFailedSsmGroupSlots = sched_hooks.evictFailedSsmGroupSlots;
const evictFailedSsmGroupSlotsWith = sched_hooks.evictFailedSsmGroupSlotsWith;
const handoverToken = sched_hooks.handoverToken;
const hasWorkPendingLocked = sched_hooks.hasWorkPendingLocked;
const pickBurstPrefillSlot = sched_hooks.pickBurstPrefillSlot;
const pickPrefillSlot = sched_hooks.pickPrefillSlot;
const prefillUnitsLeft = sched_hooks.prefillUnitsLeft;
const publishLiveKvResidency = sched_hooks.publishLiveKvResidency;
const rearmCheckDue = sched_hooks.rearmCheckDue;
const recordDrained = sched_hooks.recordDrained;
const runBatchedDecodeTickInner = sched_hooks.runBatchedDecodeTickInner;
const runHostedNarrowTickWith = sched_hooks.runHostedNarrowTickWith;
const batchedTickAction = sched_hooks.batchedTickAction;
const batchEntryStops = sched_hooks.batchEntryStops;
const serialFallback = sched_hooks.serialFallback;
const swapPrefillInterleaveForTest = sched_hooks.swapPrefillInterleaveForTest;
const waitPassesOut = sched_hooks.waitPassesOut;

fn slotPrefillOf(sch: *Scheduler, slot: *Slot) !*SlotPrefill {
    const host = sched_hooks.prefillHost(sch);
    const sv = sched_hooks.slotPrefillView(slot);
    return SlotPrefill.of(&host, &sv);
}

test "firstMediaPlaceholder finds every dynamic media kind and ignores disabled ids" {
    const tokens = [_]u32{ 0, 11, 22, 33, 44 };
    try testing.expectEqual(@as(?usize, 2), slot_mod.firstMediaPlaceholder(true, &tokens, 22, 0));
    try testing.expectEqual(@as(?usize, 4), slot_mod.firstMediaPlaceholder(true, &tokens, 0, 44));
    try testing.expectEqual(@as(?usize, 2), slot_mod.firstMediaPlaceholder(true, &tokens, 22, 44));
    try testing.expect(slot_mod.firstMediaPlaceholder(true, &tokens, 0, 0) == null);
}

test "a decode-phase cancel that never passed the cull commits at the cleanup drain, once" {
    const Hook = struct {
        var commits: usize = 0;
        fn commit(_: *Scheduler, _: *Slot) void {
            commits += 1;
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel());
    slot.bindCtxForTest();
    slot.prefix_committed = false;
    Hook.commits = 0;
    commitCancelledAtCleanup(&sch, &slot, Hook.commit);
    try testing.expectEqual(@as(usize, 1), Hook.commits);
    try testing.expect(slot.prefix_committed);
    commitCancelledAtCleanup(&sch, &slot, Hook.commit);
    try testing.expectEqual(@as(usize, 1), Hook.commits);
}

test "releaseRequestState on an already-ended slot leaves the ledger's parked line untouched" {
    const ledger_mod = @import("billing/ledger.zig");
    var led: ledger_mod.Ledger = .{};
    led.setBudget(1 << 30);
    _ = led.setLine(.parked, 128 * 1024);

    var cfg: ModelConfig = .{};
    cfg.static_ledger = &led;

    var model: model_registry_mod.LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = null;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer model.prefix_cache.?.deinit();

    // Already-ended slot (`ledger == null`, no checkout, no resident request state) cleaned up while another
    // request owns the model's live state (so `parkedBytes(model) == 0`): must not zero `.parked`.
    var slot = Slot.initForTest(testing.io, testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.ledger = null;
    slot.request = null;

    releaseRequestState(&slot, "slot cleanup");
    try testing.expectEqual(@as(u64, 128 * 1024), led.of(.parked));

    // When a slot with `ledger == null` actually releases a checked-out prefix-cache entry, `.parked` IS updated.
    const hc = &model.prefix_cache.?;
    try hc.entries.append(testing.allocator, .{
        .tokens = try testing.allocator.dupe(u32, &.{ 1, 2, 3 }),
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = trunk.KVQuantConfig.dense },
        .last_used = 1,
        .quant_config = trunk.KVQuantConfig.dense,
        .kv_bytes = 64 * 1024,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    prefix_cache_mod.HotPrefixCache.beginCheckout(&hc.entries.items[0], @intFromPtr(&slot), .whole);
    releaseRequestState(&slot, "slot cleanup");
    try testing.expectEqual(@as(u64, 64 * 1024), led.of(.parked));
}

test "a cancelled prefill with no Generator commits its forwarded prefix, pad-only flag or not" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    sch.metrics = null;
    sch.current_model = null;
    sch.digest_mu = .init;
    var model: model_registry_mod.LoadedModel = undefined;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer model.prefix_cache.?.deinit();
    model.handle = null;
    model.config = null;
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var no_ssm: [0]SSMCacheEntry = .{};
    const Case = struct { forwarded: usize, hybrid: bool, committed: bool };
    for ([_]Case{
        .{ .forwarded = 400, .hybrid = false, .committed = true },
        .{ .forwarded = 400, .hybrid = true, .committed = false },
        .{ .forwarded = prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS - 1, .hybrid = false, .committed = false },
    }) |c| {
        const before = model.prefix_cache.?.entries.items.len;
        var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
        slot.bindCtxForTest();
        slot.model = &model;
        slot.error_code = null;
        slot.legacy_gen = null;
        slot.request = null;
        slot.cancelledPrefillSink().* = .{ .forwarded = c.forwarded };
        slot.ssm_entries = if (c.hybrid) &no_ssm else null;
        slot.full_prompt = &tokens;
        slot.media_chain = &.{};
        slot.vision_key = 0;
        slot.media_start = null;
        slot.has_tools = false;
        slot.cache_key = 0;
        slot.cache = try KVCache.init(testing.allocator, 2);
        defer slot.cache.deinit();
        try @import("prefix_cache_helpers_test.zig").testFillCache(&slot.cache, s, 2, 600);
        commitSlotIfApplicable(&sch, &slot);
        try testing.expectEqual(before + @intFromBool(c.committed), model.prefix_cache.?.entries.items.len);
        if (c.committed) try testing.expectEqual(c.forwarded, model.prefix_cache.?.entries.items[before].tokens.len);
    }
}

test "a spec cache handed to Generator init is out of the caller's errdefer reach, so a cancelled init frees it once" {
    const Owned = struct {
        frees: *u32,
        fn deinit(self: *@This()) void {
            self.frees.* += 1;
        }
    };
    const Run = struct {
        fn run(held: *?Owned) !void {
            errdefer if (held.*) |*o| o.deinit();
            var adopted = prefill_driver.takeOwned(Owned, held).?;
            errdefer adopted.deinit();
            return error.Cancelled;
        }
    };
    var frees: u32 = 0;
    var held: ?Owned = .{ .frees = &frees };
    try expectError(error.Cancelled, Run.run(&held));
    try testing.expectEqual(@as(u32, 1), frees);
}

test "a live MTP slot never ticks regular, an unarmed one always does" {
    try testing.expectEqual(sched_policy.SpecParadigm.autoregressive_mtp, sched_policy.specParadigm(true, true, false));
    try testing.expectEqual(sched_policy.SpecParadigm.none, sched_policy.specParadigm(true, false, false));
}

test "a saved SSD-cache setting makes the re-arm check due at once, a declined tier otherwise waits its minute" {
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.queue_cond = .init;
    sch.rearm.forced = .init(false);
    sch.tiers_declined = .init(1);
    sch.rearm.sw = io_util.Stopwatch.init(testing.io);
    sch.rearm.wait_ns = sched_policy.REARM_PROBE_NS;
    try testing.expect(!rearmCheckDue(&sch));
    sch.requestDiskRearm();
    try testing.expect(rearmCheckDue(&sch));
    sch.rearm.forced.store(false, .release);
    sch.tiers_declined.store(0, .release);
    sch.rearm.wait_ns = 0;
    try testing.expect(!rearmCheckDue(&sch));
}

test "complete keeps a slot in decoding until its pass is out, so admission never misses it" {
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    var cfg = try model_parse.parseConfigFromJson(allocator, @embedFile("fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(allocator);
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    _ = sch.pending.orderedRemove(0);
    try sch.decoding.append(allocator, slot);
    _ = slot.in_pass.fetchAdd(1, .acq_rel);
    const visible = blk: {
        const t = try std.Thread.spawn(.{}, Scheduler.complete, .{ &sch, slot });
        defer {
            sch.leavePass(slot);
            t.join();
        }
        var waiting: @import("test_wait.zig").Bounded = .{ .what = "complete to wait for the slot's pass" };
        while (sch.pass_waiters.load(.acquire) == 0) try waiting.tick();
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        break :blk sch.decoding.items.len + @intFromBool(sch.cleanup_head != null);
    };
    try testing.expectEqual(@as(usize, 1), visible);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
    try testing.expect(sch.cleanup_head == slot and sch.cleanup_tail == slot and slot.cleanup_next == null);
}

test "the live-token gauge adds each slot's new tokens once, whatever the slot's end does around it" {
    var m = metrics_mod.Metrics.init();
    var a = slot_outcome.OutcomeStub{ .completion_tokens = 10 };
    var b = slot_outcome.OutcomeStub{ .completion_tokens = 20 };
    var active = [_]*slot_outcome.OutcomeStub{ &a, &b };
    publishLiveTokens(&m, active[0..]);
    try testing.expectEqual(@as(u64, 30), m.generation_tokens_live.load());
    publishLiveTokens(&m, active[0..]);
    try testing.expectEqual(@as(u64, 30), m.generation_tokens_live.load());
    a.completion_tokens = 15;
    a.finished = true;
    b.error_code = "OutOfMemory";
    publishLiveTokens(&m, active[0..]);
    try testing.expectEqual(@as(u64, 35), m.generation_tokens_live.load());
}

test "the live-token gauge equals the total at rest after a reply that ended on a stop sequence" {
    var m = metrics_mod.Metrics.init();
    var other = Slot.initForTest(testing.io, testing.allocator, testSlotModel());
    other.completion_tokens = 40;
    var stopped = Slot.initForTest(testing.io, testing.allocator, testSlotModel());
    stopped.completion_tokens = 900;
    var active = [_]*Slot{ &stopped, &other };
    publishLiveTokens(&m, active[0..]);
    // The stream's stop sequence cancels the slot; the tick's cull drops it uncounted.
    stopped.cancelOnStop();
    stopped.detached.store(true, .release);
    publishLiveTokens(&m, active[0..]);
    try testing.expectEqual(@as(u64, 940), m.generation_tokens_live.load());
    // The drain counts it as a success while `other` still decodes.
    recordDrained(&m, &[_]*Slot{&stopped});
    try testing.expectEqual(@as(u64, 900), m.generation_tokens_total.load());
    try testing.expectEqual(@as(u64, 940), m.generation_tokens_live.load());
}

test "the live-token gauge never loses the tokens of a request cancelled or failed mid-decode" {
    var m = metrics_mod.Metrics.init();
    var gone = Slot.initForTest(testing.io, testing.allocator, testSlotModel());
    gone.completion_tokens = 300;
    var broke = Slot.initForTest(testing.io, testing.allocator, testSlotModel());
    broke.completion_tokens = 50;
    var other = Slot.initForTest(testing.io, testing.allocator, testSlotModel());
    other.completion_tokens = 40;
    var active = [_]*Slot{ &gone, &broke, &other };
    publishLiveTokens(&m, active[0..]);
    try testing.expectEqual(@as(u64, 390), m.generation_tokens_live.load());
    gone.cancel();
    gone.detached.store(true, .release);
    broke.error_code = "OutOfMemory";
    recordDrained(&m, &[_]*Slot{ &gone, &broke });
    try testing.expectEqual(@as(u64, 390), m.generation_tokens_live.load());
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
    try testing.expectEqual(@as(u64, 350), m.generation_tokens_unfinished_total.load());
}

test "complete waits out an inference pass that still holds the slot" {
    // The pass reads handler-owned sampling state (`think_bound`) until it drops
    // `in_pass`; returning earlier lets the handler free what the pass still reads.
    const io = std.testing.io;
    var sch = Scheduler.initForTest(io, testing.allocator);
    var slot = Slot.initForTest(io, testing.allocator, testSlotModel());
    slot.in_pass = .init(1);
    const Pass = struct {
        sch: *Scheduler,
        slot: *Slot,
        read_done: std.atomic.Value(bool) = .init(false),
        fn run(p: *@This()) void {
            // A wait that times out still drops the pass, with `read_done` false, which the test reads.
            var waiting: @import("test_wait.zig").Bounded = .{ .what = "complete to wait for the slot's pass" };
            const met = while (p.sch.pass_waiters.load(.acquire) == 0) waiting.tick() catch break false else true;
            p.read_done.store(met, .release);
            p.sch.leavePass(p.slot);
        }
    };
    var pass: Pass = .{ .sch = &sch, .slot = &slot };
    const t = try std.Thread.spawn(.{}, Pass.run, .{&pass});
    sch.queue_mu.lockUncancelable(io);
    waitPassesOut(&sch, &slot.in_pass);
    const done = pass.read_done.load(.acquire);
    sch.queue_mu.unlock(io);
    t.join();
    try testing.expect(done);
    try testing.expectEqual(@as(u32, 0), sch.pass_waiters.load(.acquire));
}

test "a cancel mid batched tick keeps generated_ids level with the KV rows" {
    // Bar: kv rows == full_prompt + generated_ids even when the slot cancels mid tick.
    const prompt_len: usize = 7;
    var kv_rows = prompt_len;
    var ids: usize = 0;
    for ([_]bool{ false, false, false, true }) |cancelled| {
        kv_rows += 1;
        const act = batchedTickAction(cancelled);
        if (act.record) ids += 1;
        if (cancelled) try testing.expect(!act.publish);
    }
    try testing.expectEqual(kv_rows, prompt_len + ids);
}

test "single MTP slot reaches the round entry through runDecodeTick, and its refusal fails that slot alone" {
    if (comptime !@import("arch/drafter.zig").Drafter.has("qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const round_cost = @import("round_cost.zig");
    var xfm = testTrunk("qwen4_exp");
    // The slot's model carries the round-cost table a load leaves it: the tick must leave it as it was.
    xfm.spec.round_cost = .{ .layout = round_cost.layoutFor(.{ .layout = xfm.config.costLayout() }), .folded = 3 };
    var model: model_registry_mod.LoadedModel = undefined;
    model.handle = null;
    var gen: Generator = undefined;
    gen.xfm = &xfm;
    gen.loop_guard = .{};
    gen.drafter_on = false;
    gen.mtp_planner_owned = false;
    gen.generated_ids = .empty;
    gen.loop_guard_start = 0;
    gen.think_closed_by_loop = false;
    gen.mtp = Drafter.of(.qwen4, &xfm);
    gen.mtp_cache = generate_mod.MtpCacheRef.empty(.qwen4);
    gen.has_last_hidden = true;
    gen.done = false;
    // A forced tool call is a request a draft round cannot honour: the round entry refuses it.
    var forced = decode_constraints.CallForce{ .forced = &.{1}, .call_at = 0, .closer_id = null, .phase = .answer, .last = 0 };
    gen.sampling = .{ .call_force = &forced };
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    slot.io = testing.io;
    slot.allocator = testing.allocator;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    slot.state = .decoding;
    slot.request_id = 0;
    slot.model = &model;
    slot.legacy_gen = gen;
    slot.enable_mtp = true;
    slot.enable_drafter = false;
    slot.finished = false;
    slot.error_code = null;
    defer if (slot.error_code) |code| testing.allocator.free(code);
    slot.cancelled = std.atomic.Value(bool).init(false);
    slot.completion_tokens = 0;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.force_batched = false;
    sch.metrics = null;
    var active = [_]*Slot{&slot};
    // The tick's decode checkpoint consumes any MLX error latched before it and errors the slot instead.
    try testing.expect(!mlx.errorPending());
    try runDecodeTick(&sch, &active);
    try testing.expectEqualStrings("SpecDecodeUnsupported", slot.error_code.?);
    try testing.expectEqual(sched_policy.SlotState.errored, slot.state);
    try testing.expect(slot.legacy_gen.?.spec_cost_solo);
    try testing.expectEqual(@as(u32, 0), slot.legacy_gen.?.mtp_group_cap);
    // A refused round feeds nothing to its model's cost table.
    try testing.expectEqual(@as(u32, 3), round_cost.totalFolded(&xfm.spec.round_cost));
    try testing.expectEqual(@as(u32, 0), xfm.spec.round_cost.stored_at);
}

test "planner and batch entry count each pending punctuation token once" {
    var gen: Generator = undefined;
    gen.generated_ids = .empty;
    gen.eos_token_ids = &.{2};
    gen.step = 0;
    gen.max_tokens = 100;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.finish_reason = "length";
    const tokens = [_]u32{ 0, 17, 0, 0, 17, 0, 0, 0 };
    const counts = [_]u32{ 1, 0, 1, 2, 0, 1, 2, 3 };
    for (tokens, counts, 0..) |token, expected, i| {
        gen.next_token_id = token;
        const before = gen.consecutive_pad;
        // A planner can inspect the same pending token repeatedly before dispatch.
        try testing.expect(!(try gen.checkDispatchStop()));
        try testing.expect(!(try gen.checkDispatchStop()));
        try testing.expectEqual(before, gen.consecutive_pad);
        // A slot can leave the batch for a solo/MTP tick without resetting the run.
        const stopped = if (i % 2 == 0) try batchEntryStops(&gen) else try gen.checkStop();
        try testing.expectEqual(i == tokens.len - 1, stopped);
        try testing.expectEqual(expected, gen.consecutive_pad);
        gen.step += 1;
    }
    gen.done = false;
    gen.consecutive_pad = 0;
    gen.next_token_id = 2;
    try testing.expect(try gen.checkDispatchStop());
    try testing.expectEqualStrings("stop", gen.finish_reason);
    try testing.expectEqual(@as(u32, 0), gen.consecutive_pad);
    gen.done = false;
    gen.next_token_id = 17;
    gen.step = gen.max_tokens;
    try testing.expect(try gen.checkDispatchStop());
    try testing.expectEqualStrings("length", gen.finish_reason);
}

test "a slot with no pipeline state is stop-checked before it joins a batch, EOS is never forwarded" {
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(testing.allocator);
    var gen: Generator = undefined;
    gen.generated_ids = ids;
    gen.eos_token_ids = &.{2};
    gen.next_token_id = 2;
    gen.step = 0;
    gen.max_tokens = 8;
    gen.consecutive_pad = 0;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.finish_reason = "length";
    // A fresh slot: prefill sampled EOS synchronously and left no pending pipeline.
    try testing.expect(try batchEntryStops(&gen));
    try testing.expect(gen.done);
    try testing.expectEqualStrings("stop", gen.finish_reason);
    try testing.expectEqual(@as(u32, 0), gen.step);
    try testing.expectEqual(@as(usize, 0), gen.generated_ids.items.len);

    // Sampling does not account for the pending token; entry counts it once.
    gen.done = false;
    gen.next_token_id = 0;
    gen.consecutive_pad = 1;
    try testing.expect(!(try batchEntryStops(&gen)));
    try testing.expectEqual(@as(u32, 2), gen.consecutive_pad);
    try testing.expect(!gen.done);

    // A spent budget or stall ends it as the solo path does.
    gen.next_token_id = 5;
    gen.step = 8;
    try testing.expect(try batchEntryStops(&gen));
    try testing.expectEqualStrings("length", gen.finish_reason);
}

test "a slot the batched tick hands back to the serial path counts its pending pad once" {
    try test_note.needArchs(&.{"qwen4"});
    const Serial = struct {
        var calls: usize = 0;
        fn tick(_: *Scheduler, slot: *Slot) !void {
            calls += 1;
            _ = try slot.legacy_gen.?.checkStop();
        }
    };
    var xfm = testTrunk("qwen4_exp");
    xfm.config.full_attention_interval = 4;
    xfm.moe_layers = &.{};
    var gen: Generator = undefined;
    gen.generated_ids = .empty;
    gen.eos_token_ids = &.{2};
    gen.next_token_id = 0;
    gen.step = 0;
    gen.max_tokens = 100;
    gen.consecutive_pad = 1;
    gen.timeout_ns = 0;
    gen.stall = .{};
    gen.timer = io_util.Stopwatch.init(testing.io);
    gen.done = false;
    gen.finish_reason = "length";
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel());
    slot.bindCtxForTest();
    gen.ctx = slot.ctx;
    slot.legacy_gen = gen;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var active = [_]*Slot{&slot};

    Serial.calls = 0;
    try testing.expect(try serialFallback(&sch, &xfm, &active, Serial.tick));
    try testing.expectEqual(@as(usize, 1), Serial.calls);
    try testing.expectEqual(@as(u32, 2), slot.legacy_gen.?.consecutive_pad);
    try testing.expect(!slot.legacy_gen.?.done);

    // A group whose slots all carry state merges: nothing runs serially and nothing is counted.
    slot.legacy_gen.?.ctx.ssm_entries = &.{};
    try testing.expect(!(try serialFallback(&sch, &xfm, &active, Serial.tick)));
    try testing.expectEqual(@as(usize, 1), Serial.calls);
    try testing.expectEqual(@as(u32, 2), slot.legacy_gen.?.consecutive_pad);
}

test "firstMediaPlaceholder: a placeholder id in ORDINARY TEXT is not a media boundary" {
    // The ids are ordinary vocabulary entries, so a text-only prompt can carry
    // one (live: a pasted source file held 248056 at index 18338 of a 73k
    // prompt). A media boundary exists only where media rows do.
    const image_id: u32 = 248056;
    const text_only = [_]u32{ 7, 8, image_id, 9 };
    try testing.expectEqual(@as(?usize, null), slot_mod.firstMediaPlaceholder(false, &text_only, image_id, 0));
    try testing.expectEqual(@as(?usize, 2), slot_mod.firstMediaPlaceholder(true, &text_only, image_id, 0));
}

test "the first request after boot carries a non-zero request_id, so the dashboard can show and cancel it" {
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var sch = submitTestScheduler(testing.allocator, 2);
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    defer {
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    try testing.expect(slot.request_id != 0);
}

test "a model load or unload waits for every queued slot to be destroyed" {
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    const allocator = testing.allocator;
    for ([_]bool{ false, true }) |evicting| {
        var sch = submitTestScheduler(allocator, 32);
        defer sch.pending.deinit(allocator);
        defer sch.deinitCleanupQueueForTest();
        defer sch.prefilling.deinit(allocator);
        defer sch.admin.deinit(allocator);
        var load: LoadRequest = undefined;
        var unload = UnloadRequest{ .entry = &model };
        for (0..17) |_| {
            const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
            sch.complete(slot);
        }
        try sch.admin.items.append(allocator, if (evicting) .{ .load_model = &load } else .{ .unload_model = &unload });
        var destroyed: usize = 0;
        var model_job_after: ?usize = null;
        var batch: [16]*Slot = undefined;
        for (0..4) |_| {
            const take = takeTeardownLocked(&sch, &batch);
            for (batch[0..take.cleanup_n]) |s| s.deinit();
            destroyed += take.cleanup_n;
            if (take.admin != null) {
                model_job_after = destroyed;
                break;
            }
        }
        try testing.expectEqual(@as(?usize, 17), model_job_after);
    }
}

test "a per-request kv_quant override (16, \"16\", 8, 6, 4) reaches the submitted slot's cache as that scheme" {
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    var plain = ModelConfig{ .model_type = "not_a_served_arch", .num_hidden_layers = 1 };
    var model: LoadedModel = undefined;
    model.config = &plain;
    model.handle = null;
    model.prefix_cache = null;

    const Case = struct { body: std.json.Value, want: trunk.KVQuantConfig };
    for ([_]Case{
        .{ .body = .{ .integer = 16 }, .want = trunk.KVQuantConfig.dense },
        .{ .body = .{ .string = "16" }, .want = trunk.KVQuantConfig.dense },
        .{ .body = .{ .integer = 8 }, .want = trunk.KVQuantConfig.symI8() },
        .{ .body = .{ .integer = 6 }, .want = trunk.KVQuantConfig.affine(6) },
        .{ .body = .{ .string = "6" }, .want = trunk.KVQuantConfig.affine(6) },
        .{ .body = .{ .integer = 4 }, .want = trunk.KVQuantConfig.affine(4) },
    }) |c| {
        const override = trunk.KVQuantConfig.fromJsonValue(c.body).?;
        const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1, .kv_quant_config = override });
        try testing.expectEqual(c.want, slot.ctx.cache.config);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
}

test "an empty prompt is refused at submit, before any slot reaches the inference thread" {
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    const result = sch.submit(.{ .model = &model, .prompt_ids = &.{}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 4 });
    try expectError(error.EmptyPrompt, result);
    try testing.expectEqual(@as(usize, 0), sch.pending.items.len);
}

test "a submit refused before a slot exists frees the M-RoPE table it was handed" {
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    // The table is the slot's from the call on: no slot was made, so the refusal frees it (the test allocator sees a leak).
    const table = try allocator.alloc(i32, 3);
    try expectError(error.EmptyPrompt, sch.submit(.{ .model = &model, .prompt_ids = &.{}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 4, .mrope_pos = table, .mrope_total = 1 }));
}

test "a freed KV-reserving slot returns its KV to the OS, not to MLX's pool" {
    try test_note.needArchs(&.{"qwen4"});
    try mlx.requireGpu();
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    const s = mlx.gpuStream();
    const kv_bytes: usize = 64 << 20;
    var qwen = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 1 };
    var plain = ModelConfig{ .model_type = "not_a_served_arch", .num_hidden_layers = 1 };
    try testing.expect(qwen.reservesKvCapacity() and !plain.reservesKvCapacity());
    for ([_]*ModelConfig{ &qwen, &plain }) |cfg| {
        var model: LoadedModel = undefined;
        model.config = cfg;
        model.handle = null;
        model.prefix_cache = null;
        _ = mlx.mlx_clear_cache();
        const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        sch.complete(slot);
        const done = sch.popCleanupLocked().?;
        // The reservation a long request made, as the slot's own KV buffer.
        var kv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_arange(&kv, 0, @floatFromInt(kv_bytes / 4), 1, .float32, s));
        try mlx.check(mlx.mlx_array_eval(kv));
        _ = mlx.mlx_synchronize(s);
        _ = mlx.mlx_array_free(done.cache.entries[0].keys.array);
        done.cache.entries[0].keys = mlx_pages.InPlace.adopt(kv, .paged);
        deinitSlotsReturningPool(&.{done});
        var pooled: usize = 0;
        _ = mlx.mlx_get_cache_memory(&pooled);
        if (cfg == &qwen) {
            try testing.expectEqual(@as(usize, 0), pooled);
        } else {
            try testing.expect(pooled >= kv_bytes);
        }
    }
    _ = mlx.mlx_clear_cache();
}

test "deferred pool return survives multi-model teardown when last finisher does not reserve KV" {
    try test_note.needArchs(&.{"qwen4"});
    try mlx.requireGpu();
    const allocator = testing.allocator;
    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    const s = mlx.gpuStream();
    const kv_bytes: usize = 64 << 20;
    var qwen = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 1 };
    var plain = ModelConfig{ .model_type = "not_a_served_arch", .num_hidden_layers = 1 };
    var model_a: LoadedModel = undefined;
    model_a.config = &qwen;
    model_a.handle = null;
    model_a.prefix_cache = null;
    var model_b: LoadedModel = undefined;
    model_b.config = &plain;
    model_b.handle = null;
    model_b.prefix_cache = null;

    _ = mlx.mlx_clear_cache();
    const slot_a = try sch.submit(.{ .model = &model_a, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    const slot_b = try sch.submit(.{ .model = &model_b, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    sch.complete(slot_a);
    const done_a = sch.popCleanupLocked().?;
    var kv = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_arange(&kv, 0, @floatFromInt(kv_bytes / 4), 1, .float32, s));
    try mlx.check(mlx.mlx_array_eval(kv));
    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_array_free(done_a.cache.entries[0].keys.array);
    done_a.cache.entries[0].keys = mlx_pages.InPlace.adopt(kv, .paged);

    // Slot A drains while slot B is live: pool is NOT cleared yet, but deferred_mlx_pool_return is latched.
    var pending_mlx = false;
    var pending_engine = false;
    deinitSlotsReturningPoolDeferred(&.{done_a}, true, &pending_mlx, &pending_engine);
    try testing.expect(pending_mlx);
    var pooled: usize = 0;
    _ = mlx.mlx_get_cache_memory(&pooled);
    try testing.expect(pooled >= kv_bytes);

    // Slot B (non-reserving model) finishes last: deferred return flushes MLX cache cleanly.
    sch.complete(slot_b);
    const done_b = sch.popCleanupLocked().?;
    deinitSlotsReturningPoolDeferred(&.{done_b}, false, &pending_mlx, &pending_engine);
    try testing.expect(!pending_mlx);
    _ = mlx.mlx_get_cache_memory(&pooled);
    try testing.expectEqual(@as(usize, 0), pooled);

    // flushDeferredPoolReturn honors liveWorkCount and clears once live work hits zero.
    try testing.expectEqual(@as(usize, 0), liveWorkCount(&sch));
    sch.deferred_mlx_pool_return = true;
    flushDeferredPoolReturn(&sch);
    try testing.expect(!sch.deferred_mlx_pool_return);
    _ = mlx.mlx_clear_cache();
}

test "the admission pass respells a waiting prompt as its conversation's record before it is admitted, and leaves one sent as token ids, and one that bypasses the cache as sent; one run with other tools is respelled like any other, for tools never partition the records; a longer spelling takes its tokens from a max_tokens that filled the context" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_start|>", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    // One merged token for `.` and two newlines, which the model wrote apart.
    const merged: u32 = 300;
    var name: std.ArrayList(u8) = .empty;
    for (".\n\n") |b| {
        var buf: [4]u8 = undefined;
        try name.appendSlice(arena_state.allocator(), buf[0..try std.unicode.utf8Encode(tok.byteToUnicode(b), &buf)]);
    }
    try tok.addTestIdToToken(merged, name.items);
    const record = [_]u32{ 256, 'h', 'i', 257, 256, 'o', 'k', '.', '\n', '\n', 'd', 'o', 'n', 'e' };
    const prompt = [_]u32{ 256, 'h', 'i', 257, 256, 'o', 'k', merged, 'd', 'o', 'n', 'e', 257, 256, 'n', 'e', 'x', 't' };

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    cfg.pinned_context = @intCast(prompt.len + 10);
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.tokenizer = &tok;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.init(a, 4);
    defer model.prefix_cache.?.deinit();
    var sch = submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(a);

    const base: SubmitParams = .{ .model = &model, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 3 };
    const plain = try sch.submit(base);
    var p = base;
    p.max_tokens = 1;
    const tight = try sch.submit(p);
    p = base;
    p.keep_ids = true;
    const ids = try sch.submit(p);
    const bypass = try sch.submit(base);
    bypass.setSkipPrefixCache(true);
    p = base;
    p.has_tools = true;
    const tools = try sch.submit(p);
    p = base;
    p.max_tokens = 10;
    const full = try sch.submit(p);
    const vkey = try sch.submit(base);
    vkey.vision_key = 0x1234;
    p = base;
    const mchain = [_]prefix_cache_mod.MediaSpan{.{ .start = 1, .key = 0x5678 }};
    p.media_chain = &mchain;
    const media = try sch.submit(p);
    try model.prefix_cache.?.entries.append(a, .{
        .tokens = try a.dupe(u32, &record),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = a, .config = plain.cache.config },
        .last_used = 1,
        .quant_config = plain.cache.config,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitPendingLocked(&sch);
    var admitted: [TO_PREFILL_MAX]*Slot = undefined;
    const n_admitted = sch.prefilling.items.len;
    @memcpy(admitted[0..n_admitted], sch.prefilling.items);
    sch.queue_mu.unlock(sch.io);
    defer {
        for (admitted[0..n_admitted]) |s| endPrefillPass(&sch, s);
        for ([_]*Slot{ plain, tight, ids, bypass, tools, full, vkey, media }) |s| sch.complete(s);
        sch.deinitCleanupQueueForTest();
    }
    // Respelled: the record's tokens through the reply, then the prompt's own, taking added tokens from max_tokens
    // so full_prompt.len + max_tokens never exceeds the HTTP-admitted reach.
    try testing.expectEqual(prompt.len + 2, plain.full_prompt.len);
    try testing.expectEqual(@as(u64, prompt.len + 2), plain.prefill_progress.total.load(.acquire));
    try testing.expectEqualSlices(u32, &record, plain.full_prompt[0..record.len]);
    try testing.expectEqualSlices(u32, prompt[12..], plain.full_prompt[record.len..]);
    try testing.expectEqual(@as(u32, 1), plain.max_tokens);
    // Declined when the longer spelling would exhaust max_tokens (admitted reach 18 + 1 < 20 + 1).
    try testing.expectEqualSlices(u32, &prompt, tight.full_prompt);
    try testing.expectEqual(@as(u32, 1), tight.max_tokens);
    try testing.expectEqualSlices(u32, &prompt, ids.full_prompt);
    try testing.expectEqualSlices(u32, &prompt, bypass.full_prompt);
    // `has_tools` does not partition respelling (tools are rendered into the prompt tokens): it follows the record too.
    try testing.expectEqual(prompt.len + 2, tools.full_prompt.len);
    try testing.expectEqualSlices(u32, &record, tools.full_prompt[0..record.len]);
    try testing.expectEqualSlices(u32, &prompt, vkey.full_prompt);
    try testing.expectEqualSlices(u32, &prompt, media.full_prompt);
    // Its max_tokens filled the context: the two tokens the spelling adds come out of it.
    try testing.expectEqual(prompt.len + 2, full.full_prompt.len);
    try testing.expectEqual(@as(u64, prompt.len + 2), full.prefill_progress.total.load(.acquire));
    try testing.expectEqual(@as(u32, 8), full.max_tokens);
}

test "admission respells a #640 media slot against a text-only record, shifts media_start and media_chain, aborts cleanly on tight max_tokens without leaking, and skips explicit mrope or vision_embeddings" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_start|>", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const merged: u32 = 300;
    var name: std.ArrayList(u8) = .empty;
    for (".\n\n") |b| {
        var buf: [4]u8 = undefined;
        try name.appendSlice(arena_state.allocator(), buf[0..try std.unicode.utf8Encode(tok.byteToUnicode(b), &buf)]);
    }
    try tok.addTestIdToToken(merged, name.items);

    const img_tok: u32 = 500;
    const vis_start: u32 = 501;
    const vis_end: u32 = 502;
    const k_img1: u64 = 0x1111_2222_3333_4444;

    // Turn 1 text-only cache entry (14 tokens, spelled apart with '.', '\n', '\n').
    const record = [_]u32{ 256, 'h', 'i', 257, 256, 'o', 'k', '.', '\n', '\n', 'd', 'o', 'n', 'e' };
    // Turn 2 media prompt (20 tokens): pre-image text has `merged` (12 tokens) + turn/vision markers (3) +
    // 3 image placeholders at index 15..18 + vision_end + 'q'.
    const prompt = [_]u32{
        256, 'h', 'i',       257,     256,     'o',     'k',     merged, 'd', 'o', 'n', 'e',
        257, 256, vis_start, img_tok, img_tok, img_tok, vis_end, 'q',
    };
    const mchain = [_]prefix_cache_mod.MediaSpan{.{ .start = 15, .len = 3, .key = k_img1 }};

    var cfg = ModelConfig{
        .num_hidden_layers = 0,
        .image_token_id = img_tok,
        .vision_start_token_id = vis_start,
        .vision_end_token_id = vis_end,
    };
    cfg.pinned_context = @intCast(prompt.len + 10);
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.tokenizer = &tok;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.init(a, 4);
    defer model.prefix_cache.?.deinit();
    var sch = submitTestScheduler(a, 6);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(a);

    const makeDeferred = struct {
        fn run(alloc: std.mem.Allocator) !*vision_queue.DeferredMedia {
            const dm = try alloc.create(vision_queue.DeferredMedia);
            errdefer alloc.destroy(dm);
            const imgs = try alloc.dupe(chat_mod.ImageData, &.{.{ .pixels = "\x01", .width = 1, .height = 1 }});
            errdefer alloc.free(imgs);
            const vids = try alloc.alloc(chat_mod.VideoData, 0);
            errdefer alloc.free(vids);
            const blks = try alloc.dupe(vision_queue.MediaBlock, &.{.{ .kind = .image, .rows = 3 }});
            dm.* = .{ .allocator = alloc, .images = imgs, .videos = vids, .blocks = blks };
            return dm;
        }
    }.run;

    const base: SubmitParams = .{
        .model = &model,
        .prompt_ids = &prompt,
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 3,
        .vision_key = k_img1,
        .media_chain = &mchain,
    };

    var p_ok = base;
    p_ok.deferred_media = try makeDeferred(a);
    const media_ok = try sch.submit(p_ok);

    var p_tight = base;
    p_tight.max_tokens = 2; // over = 2 >= max_tokens -> must abort without mutating or leaking
    p_tight.deferred_media = try makeDeferred(a);
    const media_tight = try sch.submit(p_tight);

    var p_mrope = base;
    const mrope_table = try a.alloc(i32, 3 * prompt.len);
    @memset(mrope_table, 0);
    p_mrope.mrope_pos = mrope_table;
    p_mrope.mrope_total = prompt.len;
    p_mrope.deferred_media = try makeDeferred(a);
    const with_mrope = try sch.submit(p_mrope);

    var p_ve = base;
    p_ve.deferred_media = try makeDeferred(a);
    const with_ve = try sch.submit(p_ve);
    with_ve.vision_embeddings = .{ .ctx = @ptrFromInt(0x100) };

    try model.prefix_cache.?.entries.append(a, .{
        .tokens = try a.dupe(u32, &record),
        .has_tools = false,
        .snapshot = .{ .entries = try a.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = a, .config = media_ok.cache.config },
        .last_used = 1,
        .quant_config = media_ok.cache.config,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitPendingLocked(&sch);
    var admitted: [TO_PREFILL_MAX]*Slot = undefined;
    const n_admitted = sch.prefilling.items.len;
    @memcpy(admitted[0..n_admitted], sch.prefilling.items);
    sch.queue_mu.unlock(sch.io);
    defer {
        with_ve.vision_embeddings = null;
        for (admitted[0..n_admitted]) |s| endPrefillPass(&sch, s);
        for ([_]*Slot{ media_ok, media_tight, with_mrope, with_ve }) |s| sch.complete(s);
        sch.deinitCleanupQueueForTest();
    }

    // 1. Core #640 media slot: pre-image text respelled (+2 tokens), media_start & media_chain[0].start shifted
    //    15 -> 17, vision_key & span.len preserved, max_tokens adjusted 3 -> 1, prefill_progress.total updated.
    try testing.expectEqual(prompt.len + 2, media_ok.full_prompt.len);
    try testing.expectEqualSlices(u32, &record, media_ok.full_prompt[0..record.len]);
    try testing.expectEqualSlices(u32, prompt[12..], media_ok.full_prompt[record.len..]);
    try testing.expectEqual(@as(?usize, 17), media_ok.media_start);
    try testing.expectEqual(@as(usize, 1), media_ok.media_chain.len);
    try testing.expectEqual(prefix_cache_mod.MediaSpan{ .start = 17, .len = 3, .key = k_img1 }, media_ok.media_chain[0]);
    try testing.expectEqual(k_img1, media_ok.vision_key);
    try testing.expectEqual(@as(u32, 1), media_ok.max_tokens);
    try testing.expectEqual(@as(u64, prompt.len + 2), media_ok.prefill_progress.total.load(.acquire));

    // 2. Tight max_tokens rollback: leaves prompt, media_start, media_chain, max_tokens, and progress intact
    //    (testing.allocator verifies both res.tokens and res.media_chain were freed).
    try testing.expectEqualSlices(u32, &prompt, media_tight.full_prompt);
    try testing.expectEqual(@as(?usize, 15), media_tight.media_start);
    try testing.expectEqual(@as(usize, 1), media_tight.media_chain.len);
    try testing.expectEqual(prefix_cache_mod.MediaSpan{ .start = 15, .len = 3, .key = k_img1 }, media_tight.media_chain[0]);
    try testing.expectEqual(@as(u32, 2), media_tight.max_tokens);
    try testing.expectEqual(@as(u64, prompt.len), media_tight.prefill_progress.total.load(.acquire));

    // 3. Synthetic explicit mrope.pos != null and vision_embeddings != null slots skip cleanly.
    try testing.expectEqualSlices(u32, &prompt, with_mrope.full_prompt);
    try testing.expectEqual(@as(?usize, 15), with_mrope.media_start);
    try testing.expectEqual(@as(u32, 3), with_mrope.max_tokens);
    try testing.expectEqualSlices(u32, &prompt, with_ve.full_prompt);
    try testing.expectEqual(@as(?usize, 15), with_ve.media_start);
    try testing.expectEqual(@as(u32, 3), with_ve.max_tokens);
}

test "admission respells a Turn 3 multi-image slot across image 1 against a Turn 2 image-1 record, preserving relocated image 1 and shifting image 2" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{ "<|im_start|>", "<|im_end|>" });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    const merged: u32 = 300;
    var name: std.ArrayList(u8) = .empty;
    for (".\n\n") |b| {
        var buf: [4]u8 = undefined;
        try name.appendSlice(arena_state.allocator(), buf[0..try std.unicode.utf8Encode(tok.byteToUnicode(b), &buf)]);
    }
    try tok.addTestIdToToken(merged, name.items);

    const img_tok: u32 = 500;
    const vis_start: u32 = 501;
    const vis_end: u32 = 502;
    const k_img1: u64 = 0x1111_2222_3333_4444;
    const k_img2: u64 = 0x5555_6666_7777_8888;

    // Turn 2 cache entry (18 tokens): pre-image-1 text (9 tokens) + image 1 (3 tokens at start=9) +
    // post-image-1 text (6 tokens, also spelled apart with '.', '\n', '\n').
    const record2 = [_]u32{
        256,     'a',     '.',     '\n',    '\n', 'b', 257,  256,  vis_start,
        img_tok, img_tok, img_tok, vis_end, 'c',  '.', '\n', '\n', 'd',
    };
    // Turn 3 prompt (21 tokens): pre-image-1 has `merged` (image 1 at 7..10), post-image-1 has `merged`,
    // then image 2 at 17..19.
    const prompt3 = [_]u32{
        256,     'a',     merged,    'b',     257,     256,     vis_start,
        img_tok, img_tok, img_tok,   vis_end, 'c',     merged,  'd',
        257,     256,     vis_start, img_tok, img_tok, vis_end, 'e',
    };
    const mchain3 = [_]prefix_cache_mod.MediaSpan{
        .{ .start = 7, .len = 3, .key = k_img1 },
        .{ .start = 17, .len = 2, .key = k_img2 },
    };

    var cfg = ModelConfig{
        .num_hidden_layers = 0,
        .image_token_id = img_tok,
        .vision_start_token_id = vis_start,
        .vision_end_token_id = vis_end,
    };
    cfg.pinned_context = 64;
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.tokenizer = &tok;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.init(a, 4);
    defer model.prefix_cache.?.deinit();
    var sch = submitTestScheduler(a, 4);
    defer sch.pending.deinit(a);
    defer sch.decoding.deinit(a);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(a);

    const dm = blk: {
        const d = try a.create(vision_queue.DeferredMedia);
        errdefer a.destroy(d);
        const imgs = try a.dupe(chat_mod.ImageData, &.{
            .{ .pixels = "\x01", .width = 1, .height = 1 },
            .{ .pixels = "\x02", .width = 1, .height = 1 },
        });
        errdefer a.free(imgs);
        const vids = try a.alloc(chat_mod.VideoData, 0);
        errdefer a.free(vids);
        const blks = try a.dupe(vision_queue.MediaBlock, &.{
            .{ .kind = .image, .rows = 3 },
            .{ .kind = .image, .rows = 2 },
        });
        d.* = .{ .allocator = a, .images = imgs, .videos = vids, .blocks = blks };
        break :blk d;
    };

    const slot = try sch.submit(.{
        .model = &model,
        .prompt_ids = &prompt3,
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 10,
        .deferred_media = dm,
        .vision_key = k_img2,
        .media_chain = &mchain3,
    });

    try model.prefix_cache.?.entries.append(a, .{
        .tokens = try a.dupe(u32, &record2),
        .has_tools = false,
        .vision_key = k_img1,
        .media_start = 9,
        .snapshot = .{ .entries = try a.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = a, .config = slot.cache.config },
        .last_used = 1,
        .quant_config = slot.cache.config,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitPendingLocked(&sch);
    var admitted: [TO_PREFILL_MAX]*Slot = undefined;
    const n_admitted = sch.prefilling.items.len;
    @memcpy(admitted[0..n_admitted], sch.prefilling.items);
    sch.queue_mu.unlock(sch.io);
    defer {
        for (admitted[0..n_admitted]) |s| endPrefillPass(&sch, s);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }

    // Both text runs before and after image 1 expanded (+2 each = +4 total):
    // image 1 relocated from 7 -> 9 (matching record2), image 2 shifted from 17 -> 21.
    try testing.expectEqual(prompt3.len + 4, slot.full_prompt.len);
    try testing.expectEqualSlices(u32, &record2, slot.full_prompt[0..record2.len]);
    try testing.expectEqualSlices(u32, prompt3[14..], slot.full_prompt[record2.len..]);
    try testing.expectEqual(@as(?usize, 9), slot.media_start);
    try testing.expectEqual(@as(usize, 2), slot.media_chain.len);
    try testing.expectEqual(prefix_cache_mod.MediaSpan{ .start = 9, .len = 3, .key = k_img1 }, slot.media_chain[0]);
    try testing.expectEqual(prefix_cache_mod.MediaSpan{ .start = 21, .len = 2, .key = k_img2 }, slot.media_chain[1]);
    try testing.expectEqualSlices(u32, &.{ img_tok, img_tok, img_tok }, slot.full_prompt[9..12]);
    try testing.expectEqualSlices(u32, &.{ img_tok, img_tok }, slot.full_prompt[21..23]);
    try testing.expectEqual(k_img2, slot.vision_key);
    try testing.expectEqual(@as(u32, 6), slot.max_tokens);
    try testing.expectEqual(@as(u64, prompt3.len + 4), slot.prefill_progress.total.load(.acquire));
}

test "shutdown cancels a slot whose prefill is running, so the prefill stops at its next chunk" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    // The inference thread's admission step, as `inferenceLoop` runs it.
    sch.queue_mu.lockUncancelable(sch.io);
    const taken = admitForPrefillLocked(&sch, slot);
    _ = sch.pending.orderedRemove(0);
    sch.queue_mu.unlock(sch.io);
    try testing.expectEqual(slot, taken);
    sch.beginShutdown();
    const cancelled = slot.cancelled.load(.acquire);
    endPrefillPass(&sch, slot);
    sch.complete(slot);
    sch.deinitCleanupQueueForTest();
    try testing.expect(cancelled);
}

test "the scheduler's phase counts are its lists: a queued request is pending alone, and a slot its prefill has just handed to decode is decoding, not both" {
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling = .empty;
    sch.decoding = .empty;
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);
    var slots: [7]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel()));
    try testing.expectEqual(metrics_mod.Phases{}, sch.phaseCounts());
    // Seven requests on a four-row load: three queued, one in its prefill, three decoding.
    for (slots[0..3]) |*s| try sch.pending.append(testing.allocator, s);
    try sch.prefilling.append(testing.allocator, &slots[3]);
    for (slots[4..7]) |*s| try sch.decoding.append(testing.allocator, s);
    try testing.expectEqual(metrics_mod.Phases{ .pending = 3, .prefilling = 1, .decoding = 3 }, sch.phaseCounts());
    // The pass over a slot ends after `decoding` has it: between the two it is one request.
    try sch.prefilling.append(testing.allocator, &slots[6]);
    try testing.expectEqual(metrics_mod.Phases{ .pending = 3, .prefilling = 1, .decoding = 3 }, sch.phaseCounts());
}

test "the scheduler's phase counts terminate with a decoding list as long as the gauge's hash buckets, probing a prefilling slot that is absent from it" {
    const queue_ops = scheduler.queue_ops_mod;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling = .empty;
    sch.decoding = .empty;
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);
    // Fake addresses stand in for the slots: `gaugeState` only reads the pointer value, nothing dereferences them.
    const stride = std.mem.alignForward(usize, 16, @alignOf(Slot));
    const base = std.mem.alignForward(usize, 0x10_0000, @alignOf(Slot));
    const n = queue_ops.decoding_buckets;
    // A decoding list of exactly `decoding_buckets` distinct slots: were it hashed into that many buckets, every bucket
    // would be taken and the probe for an absent slot would never meet an empty one.
    for (0..n) |i| try sch.decoding.append(testing.allocator, @ptrFromInt(base + i * stride));
    const absent: *Slot = @ptrFromInt(base + n * stride);
    try sch.prefilling.append(testing.allocator, absent);
    try testing.expectEqual(metrics_mod.Phases{ .prefilling = 1, .decoding = n }, sch.phaseCounts());
    // A prefilling slot that is also decoding is not counted twice, at the hashed size and past it alike.
    try sch.prefilling.append(testing.allocator, sch.decoding.items[n - 1]);
    try testing.expectEqual(metrics_mod.Phases{ .prefilling = 1, .decoding = n }, sch.phaseCounts());
    sch.decoding.shrinkRetainingCapacity(n / 2);
    try testing.expectEqual(metrics_mod.Phases{ .prefilling = 2, .decoding = n / 2 }, sch.phaseCounts());
    sch.prefilling.items[1] = sch.decoding.items[n / 2 - 1];
    try testing.expectEqual(metrics_mod.Phases{ .prefilling = 1, .decoding = n / 2 }, sch.phaseCounts());
}

test "a decode tick's gauge is the rows of its widest joined forward, whoever dispatched it, and 0 for a tick that joined none" {
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var m = metrics_mod.Metrics.init();
    sch.metrics = &m;
    m.batched_group_size.set(2);
    // A planner's tick: a grouped head round over three rows, then its one plain row's forward.
    sch.beginTickJoined();
    sch.noteJoinedForward(3);
    sch.noteJoinedForward(1);
    sch.publishTickJoined();
    try testing.expectEqual(@as(u64, 3), m.batched_group_size.load());
    sch.beginTickJoined();
    sch.publishTickJoined();
    try testing.expectEqual(@as(u64, 0), m.batched_group_size.load());
    // A single-row dispatch is not joined: the gauge stays 0.
    m.batched_group_size.set(2);
    sch.beginTickJoined();
    sch.noteJoinedForward(1);
    sch.publishTickJoined();
    try testing.expectEqual(@as(u64, 0), m.batched_group_size.load());
}

test "decode tick bandwidth accounting scales joined speculative batches by emitted rows and accumulates per-forward bytes" {
    const moe: metrics_mod.ModelBwSpec = .{
        .hidden_size = 5120,
        .num_hidden_layers = 40,
        .attn_layers = 40,
        .num_attention_heads = 32,
        .num_key_value_heads = 32,
        .head_dim = 128,
        .vocab_size = 129_280,
        .num_experts = 384,
        .num_experts_per_tok = 8,
        .moe_layers = 40,
        .moe_intermediate_size = 2048,
        .shared_expert_intermediate_size = 2048,
        .expert_bits_x16 = 28,
        .trunk_bits_x16 = 48,
    };

    // 1. Plain joined batch (c=2, emitted=2) matches 2-row estimate; speculative joined batch (c=2, emitted=8)
    //    must scale MoE expert reads to 8 effective rows instead of clamping to slot count 2.
    const specs2 = [_]metrics_mod.ModelBwSpec{ moe, moe };
    const plain2 = scheduler.estimateFallbackTickWeightBytes(&specs2, 2, 2);
    const spec8 = scheduler.estimateFallbackTickWeightBytes(&specs2, 2, 8);
    try testing.expectEqual(metrics_mod.estimateStepWeightBytes(moe, 2), plain2);
    try testing.expectEqual(metrics_mod.estimateStepWeightBytes(moe, 8), spec8);
    try testing.expect(spec8 > plain2);

    // 2. Mixed joined (2 slots) + serial (1 slot) with 7 emitted tokens attributes 6 to joined and 1 to serial.
    const specs3 = [_]metrics_mod.ModelBwSpec{ moe, moe, moe };
    const mixed = scheduler.estimateFallbackTickWeightBytes(&specs3, 2, 7);
    try testing.expectEqual(
        metrics_mod.estimateStepWeightBytes(moe, 6) +| metrics_mod.estimateStepWeightBytes(moe, 1),
        mixed,
    );

    // 2b. Fallback boundary cases: empty specs, zero emitted, emitted < serial, and joined_raw > specs.len.
    try testing.expectEqual(@as(u64, 0), scheduler.estimateFallbackTickWeightBytes(&.{}, 2, 4));
    try testing.expectEqual(@as(u64, 0), scheduler.estimateFallbackTickWeightBytes(&specs2, 2, 0));
    try testing.expectEqual(
        metrics_mod.estimateStepWeightBytes(moe, 2) +| metrics_mod.estimateStepWeightBytes(moe, 1),
        scheduler.estimateFallbackTickWeightBytes(&specs3, 2, 1),
    );
    try testing.expectEqual(
        metrics_mod.estimateStepWeightBytes(moe, 5),
        scheduler.estimateFallbackTickWeightBytes(&specs2, 99, 5),
    );

    // 3. Per-forward accumulator survives reentrant beginTickJoined (hosted narrow ticks) and sums independent forwards.
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var m = metrics_mod.Metrics.init();
    sch.metrics = &m;
    var cfg = ModelConfig{
        .hidden_size = 5120,
        .num_hidden_layers = 40,
        .num_attention_heads = 32,
        .num_key_value_heads = 32,
        .head_dim = 128,
        .vocab_size = 129_280,
        .num_experts = 384,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 2048,
        .shared_expert_intermediate_size = 2048,
        .quant_bits = 4,
    };
    var lm: LoadedModel = undefined;
    lm.config = &cfg;
    lm.bytes_resident = 0;
    lm.bytes_on_disk = null;

    sch.tick_step_weight_bytes = 0;
    sch.beginTickJoined();
    try testing.expectEqual(@as(u64, 0), sch.tick_step_weight_bytes);
    scheduler.noteForwardWeightBytes(&sch, &lm, 5);
    const b5 = sch.tick_step_weight_bytes;
    try testing.expect(b5 > 0);
    // Reentrant beginTickJoined (from runHostedNarrowTick mid-SSD-fill) must not clobber accumulated bytes.
    sch.beginTickJoined();
    try testing.expectEqual(b5, sch.tick_step_weight_bytes);
    scheduler.noteForwardWeightBytes(&sch, &lm, 2);
    try testing.expect(sch.tick_step_weight_bytes > b5);
    // Zero rows or null metrics is a no-op.
    sch.tick_step_weight_bytes = 0;
    scheduler.noteForwardWeightBytes(&sch, &lm, 0);
    try testing.expectEqual(@as(u64, 0), sch.tick_step_weight_bytes);
    sch.metrics = null;
    scheduler.noteForwardWeightBytes(&sch, &lm, 4);
    try testing.expectEqual(@as(u64, 0), sch.tick_step_weight_bytes);
}

test "batched_group_size resets to 0 when the last decoding slots cull or a tick finds none" {
    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling = .empty;
    sch.decoding = .empty;
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);
    var m = metrics_mod.Metrics.init();
    sch.metrics = &m;

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.id = "m";
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var slots: [2]Slot = @splat(Slot.initForTest(testing.io, testing.allocator, &model));
    for (&slots, 1..) |*slot, id| {
        slot.bindCtxForTest();
        slot.io = testing.io;
        slot.request_id = id;
        slot.cancelled = .init(false);
        slot.out_mu = .init;
        slot.out_cond = .init;
        slot.out_event = .unset;
        slot.finished = false;
        slot.state = .decoding;
        slot.error_code = null;
    }
    try sch.decoding.append(testing.allocator, &slots[0]);
    try sch.decoding.append(testing.allocator, &slots[1]);

    const noopCommit = struct {
        fn run(_: *Scheduler, _: *Slot) void {}
    }.run;

    // Culling one finished slot while another still decodes keeps the gauge intact.
    m.batched_group_size.set(2);
    slots[0].finished = true;
    cullDecodingWith(&sch, noopCommit);
    try testing.expectEqual(@as(usize, 1), sch.decoding.items.len);
    try testing.expectEqual(@as(u64, 2), m.batched_group_size.load());

    // Culling the last decoding slot resets batched_group_size to 0.
    slots[1].finished = true;
    cullDecodingWith(&sch, noopCommit);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
    try testing.expectEqual(@as(u64, 0), m.batched_group_size.load());

    // A tick with no active decoding slots also clears a stale gauge.
    m.batched_group_size.set(3);
    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(testing.allocator);
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_decode_model: ?usize = null;
    try testing.expect(!decodeTick(&sch, &active, &share, &model_share, &last_decode_model, null));
    try testing.expectEqual(@as(u64, 0), m.batched_group_size.load());
}

test "request ids are taken one by one from any thread, and a submit keeps the id its handler took" {
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    const Taker = struct {
        fn run(s: *Scheduler, out: *[64]u64) void {
            for (out) |*id| id.* = s.takeRequestId();
        }
    };
    var got: [4][64]u64 = undefined;
    var threads: [4]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |t| t.join();
    for (&threads, &got) |*t, *out| {
        t.* = try std.Thread.spawn(.{}, Taker.run, .{ &sch, out });
        spawned += 1;
    }
    for (threads[0..spawned]) |t| t.join();
    spawned = 0;
    var seen: [256]bool = @splat(false);
    for (got) |ids| for (ids) |id| {
        try testing.expect(!seen[id - first_request_id]);
        seen[id - first_request_id] = true;
    };
    try testing.expectEqual(first_request_id + 256, sch.takeRequestId());

    // A submit carrying a handler-allocated request_id keeps it; request_id == 0 takes the next sequence id.
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.id = "m";
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sub_sch = submitTestScheduler(testing.allocator, 2);
    defer sub_sch.pending.deinit(testing.allocator);
    defer sub_sch.decoding.deinit(testing.allocator);
    defer sub_sch.deinitCleanupQueueForTest();
    defer sub_sch.prefilling.deinit(testing.allocator);
    const took = sub_sch.takeRequestId();
    const s1 = try sub_sch.submit(.{ .request_id = took, .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    const s2 = try sub_sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    defer {
        sub_sch.complete(s1);
        sub_sch.complete(s2);
        sub_sch.deinitCleanupQueueForTest();
    }
    try testing.expectEqual(took, s1.request_id);
    try testing.expectEqual(took + 1, s2.request_id);
}

test "publishRestoredPrefill publishes matching cached_tokens and prefill progress before chunk 0" {
    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling = .empty;
    sch.decoding = .empty;
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);
    var m = metrics_mod.Metrics.init();
    sch.metrics = &m;

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.id = "m";
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var prompt: [1024]u32 = @splat(1);
    var slot = Slot.initForTest(testing.io, testing.allocator, &model);
    slot.io = testing.io;
    slot.request_id = 7;
    slot.full_prompt = &prompt;
    slot.request_start_ts = std.Io.Timestamp.now(testing.io, .boot);
    try sch.prefilling.append(testing.allocator, &slot);

    const host = sched_hooks.prefillHost(&sch);
    const sv = sched_hooks.slotPrefillView(&slot);
    prefill_driver.publishRestoredPrefill(&host, &sv, 512, .hot, true);
    try testing.expectEqual(@as(usize, 1), sch.live_session_count);
    const row = sch.live_sessions[0];
    try testing.expectEqual(@as(u32, 512), row.cached_tokens);
    try testing.expect(row.prefill != null);
    try testing.expectEqual(@as(u32, 512), row.prefill.?.cache);
    try testing.expectEqual(@as(u32, 512), row.prefill.?.processed);
}

test "cancelSlotById cancels the slot with that id in any queue and no other" {
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling = .empty;
    sch.decoding = .empty;
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    defer sch.decoding.deinit(testing.allocator);
    var slots: [4]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel()));
    for (&slots, 1..) |*slot, id| {
        slot.bindCtxForTest();
        slot.io = testing.io;
        slot.request_id = id;
        slot.cancelled = .init(false);
        slot.out_mu = .init;
        slot.out_cond = .init;
        slot.out_event = .unset;
    }
    try sch.pending.append(testing.allocator, &slots[0]);
    try sch.prefilling.append(testing.allocator, &slots[1]);
    try sch.decoding.append(testing.allocator, &slots[2]);
    try sch.decoding.append(testing.allocator, &slots[3]);

    try testing.expect(!sch.cancelSlotById(99));
    for (&slots) |*slot| try testing.expect(!slot.cancelled.load(.acquire));

    for ([_]u64{ 1, 2, 3 }) |id| {
        try testing.expect(sch.cancelSlotById(id));
        for (&slots) |*slot| try testing.expectEqual(slot.request_id <= id, slot.cancelled.load(.acquire));
    }
}

test "a shutdown refuses a submit that comes after its first step, and the one waiting for room" {
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(testing.allocator, 1);
    defer sch.pending.deinit(testing.allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(testing.allocator);
    const params: SubmitParams = .{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 };
    const held = try sch.submit(params);
    var waited: anyerror!*Slot = error.NotRun;
    const waiter = try std.Thread.spawn(.{}, struct {
        fn run(s: *Scheduler, p: SubmitParams, out: *anyerror!*Slot) void {
            out.* = s.submit(p);
        }
    }.run, .{ &sch, params, &waited });
    sch.beginShutdown();
    sch.complete(held);
    waiter.join();
    try expectError(error.Shutdown, waited);
    try expectError(error.Shutdown, sch.submit(params));
    var batch: [16]*Slot = undefined;
    const take = takeTeardownLocked(&sch, &batch);
    for (batch[0..take.cleanup_n]) |s| s.deinit();
    destroyAbandoned(take.abandoned);
}

test "a shutdown asked and not yet begun admits no waiting request, takes no new one and parks the loop" {
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(testing.allocator, 2);
    defer sch.pending.deinit(testing.allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(testing.allocator);
    var shutdown_flag = std.atomic.Value(bool).init(false);
    sch.services.shutdown_flag = &shutdown_flag;
    const params: SubmitParams = .{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 };
    const waiting = try sch.submit(params);
    // The accept loop sees the flag up to a second later; `beginShutdown` runs only then.
    shutdown_flag.store(true, .release);
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        try testing.expectEqual(@as(usize, 0), admitPendingLocked(&sch));
        try testing.expect(!hasWorkPendingLocked(&sch));
    }
    try expectError(error.Shutdown, sch.submit(params));
    sch.beginShutdown();
    try testing.expect(waiting.waitNext() == .err);
    sch.complete(waiting);
    var batch: [16]*Slot = undefined;
    const take = takeTeardownLocked(&sch, &batch);
    for (batch[0..take.cleanup_n]) |s| s.deinit();
    destroyAbandoned(take.abandoned);
}

test "a shutdown drain ends a queued request with an error, a client cancel ends it as cancelled" {
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(testing.allocator, 2);
    defer sch.pending.deinit(testing.allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(testing.allocator);
    const params: SubmitParams = .{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 };
    const gone = try sch.submit(params);
    gone.cancel();
    try testing.expect(gone.waitNext() == .cancelled);
    const drained = try sch.submit(params);
    sch.beginShutdown();
    // The server ended it: readers see an error, never a finish reason.
    try testing.expect(drained.waitNextTimeout(0).? == .err);
    try testing.expect(drained.waitNext() == .err);
    sch.complete(drained);
    sch.complete(gone);
    var batch: [16]*Slot = undefined;
    const take = takeTeardownLocked(&sch, &batch);
    for (batch[0..take.cleanup_n]) |s| s.deinit();
    destroyAbandoned(take.abandoned);
}

test "decode share: the default is 0.25 and reaches /props" {
    const saved = swapPrefillInterleaveForTest(true);
    defer _ = swapPrefillInterleaveForTest(saved);
    try testing.expectEqual(@as(f32, 0.25), @import("runtime_state.zig").shared().prefill_decode_share);
    try testing.expectEqual(@as(f32, 0.25), prefillDecodeShare());
}

test "decode share: the kill switch disables the effective share" {
    const rt = @import("runtime_state.zig").shared();
    const saved_share = rt.prefill_decode_share;
    const saved_explicit = rt.prefill_decode_share_explicit;
    const saved_interleave = swapPrefillInterleaveForTest(false);
    defer {
        rt.prefill_decode_share = saved_share;
        rt.prefill_decode_share_explicit = saved_explicit;
        _ = swapPrefillInterleaveForTest(saved_interleave);
    }
    rt.prefill_decode_share = 0.5;
    try testing.expectEqual(@as(f32, 0), prefillDecodeShare());
    try testing.expectEqual(@as(f32, 0), scheduler.prefillDecodeShareFor(7, 1));
    _ = swapPrefillInterleaveForTest(true);
    try testing.expectEqual(@as(f32, 0.5), prefillDecodeShare());
    try testing.expectEqual(@as(f32, 0.5), scheduler.prefillDecodeShareFor(7, 1));
    // Default (0.25, not explicit) scales with active decoding concurrency; explicit 0.25 stays pinned.
    rt.prefill_decode_share = sched_policy.PREFILL_DECODE_SHARE_DEFAULT;
    rt.prefill_decode_share_explicit = false;
    try testing.expectEqual(@as(f32, 0.25), scheduler.prefillDecodeShareFor(2, 1));
    try testing.expectApproxEqAbs(@as(f32, 0.50), scheduler.prefillDecodeShareFor(7, 1), 1e-6);
    rt.prefill_decode_share_explicit = true;
    try testing.expectEqual(@as(f32, 0.25), scheduler.prefillDecodeShareFor(7, 1));
    try testing.expectEqual(std.math.maxInt(u64), sched_policy.decodeShareBudgetNs(std.math.maxInt(u64), 0.9));
}

test "slot: fused_sample is one-shot consumed in decoding phase and cleared cleanly" {
    var slot = Slot.initForTest(testing.io, testing.allocator, scheduler.testSlotModel());
    try testing.expectEqual(@as(?i32, null), slot.takeFusedSample());
    slot.setFusedSample(42);
    try testing.expectEqual(@as(?i32, 42), slot.takeFusedSample());
    // Second read returns null (one-shot handoff).
    try testing.expectEqual(@as(?i32, null), slot.takeFusedSample());
    slot.setFusedSample(99);
    slot.setFusedSample(null);
    try testing.expectEqual(@as(?i32, null), slot.takeFusedSample());
}

test "prefill pick: the loop runs the request with the fewest units left, one its client left before any, and counts each wait" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    cfg.pinned_prefill_chunk = 100;
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    // Ten units, two and four at 100 rows a chunk, in the order they arrived.
    const ids: [1000]u32 = @splat(1);
    var slots: [3]*Slot = undefined;
    for (&slots, [_]usize{ 1000, 150, 400 }) |*slot, len| {
        slot.* = try sch.submit(.{ .model = &model, .prompt_ids = ids[0..len], .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        sch.queue_mu.lockUncancelable(sch.io);
        _ = admitForPrefillLocked(&sch, slot.*);
        _ = sch.pending.orderedRemove(0);
        sch.queue_mu.unlock(sch.io);
    }
    defer for (slots) |slot| {
        endPrefillPass(&sch, slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    };
    // Before its lookup a prefill is one unit whatever its prompt: the earliest arrival runs.
    try testing.expectEqual(slots[0], pickPrefillSlot(&sch).?);
    for (slots) |slot| {
        slot.setPrefillPassed(0);
        (try slotPrefillOf(&sch, slot)).state = .plan;
    }
    try testing.expectEqual(slots[1], pickPrefillSlot(&sch).?);
    try testing.expectEqualSlices(u32, &.{ 1, 0, 1 }, &.{ slots[0].prefillPassed(), slots[1].prefillPassed(), slots[2].prefillPassed() });
    // What its restore covered is not left to run: the long prompt with 900 rows restored is one unit.
    slots[0].prefillDriver().?.hot_matched = 900;
    try testing.expectEqual(slots[0], pickPrefillSlot(&sch).?);
    slots[0].prefillDriver().?.hot_matched = 0;
    // With the interleave off a prefill that started runs to its end before another gets a unit.
    {
        const saved = swapPrefillInterleaveForTest(false);
        defer _ = swapPrefillInterleaveForTest(saved);
        try testing.expectEqual(slots[0], pickPrefillSlot(&sch).?);
    }
    // One not started yet runs before any that has, whatever they have left: admission waits on it.
    closePrefill(slots[2]);
    try testing.expectEqual(slots[2], pickPrefillSlot(&sch).?);
    (try slotPrefillOf(&sch, slots[2])).state = .plan;
    for (slots) |slot| slot.setPrefillPassed(0);
    // The client of the four-unit one leaves: its connection waits on this pass, so it runs next.
    slots[2].cancelled.store(true, .release);
    try testing.expectEqual(slots[2], pickPrefillSlot(&sch).?);
    try testing.expectEqualSlices(u32, &.{ 1, 1, 0 }, &.{ slots[0].prefillPassed(), slots[1].prefillPassed(), slots[2].prefillPassed() });
}

test "prefillPhases aborts immediately on cancel in encode, plan, and retried restore" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const dm = try allocator.create(vision_queue.DeferredMedia);
    dm.* = .{
        .allocator = allocator,
        .images = try allocator.dupe(chat_mod.ImageData, &.{.{ .pixels = "\x01", .width = 1, .height = 1 }}),
        .videos = try allocator.alloc(chat_mod.VideoData, 0),
        .blocks = try allocator.dupe(vision_queue.MediaBlock, &.{.{ .kind = .image, .rows = 1 }}),
    };
    const slot = try sch.submit(.{
        .model = &model,
        .prompt_ids = &.{ 1, 2 },
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 1,
        .deferred_media = dm,
    });
    defer {
        closePrefill(slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    _ = sch.pending.orderedRemove(0);
    const host = sched_hooks.prefillHost(&sch);
    const sv = sched_hooks.slotPrefillView(slot);
    const sp = try SlotPrefill.of(&host, &sv);
    slot.cancelled.store(true, .release);

    // Cancelled in .encode must return error.Cancelled immediately without starting MediaEncode (which would fail VisionEncoderNotLoaded).
    sp.state = .{ .encode = null };
    try expectError(error.Cancelled, sp.phases(&host, &sv));
    try testing.expect(sp.state == .encode and sp.state.encode == null);

    // Cancelled in .plan must return error.Cancelled immediately without touching model.handle or hot cache.
    sp.state = .plan;
    try expectError(error.Cancelled, sp.phases(&host, &sv));

    // Cancelled in .restore (e.g. after QSA-gap retry) must return error.Cancelled immediately.
    sp.state = .{ .restore = null };
    try expectError(error.Cancelled, sp.phases(&host, &sv));
}

test "prefillPhases begins MediaEncode by value when entering encode" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const dm = try allocator.create(vision_queue.DeferredMedia);
    dm.* = .{
        .allocator = allocator,
        .images = try allocator.dupe(chat_mod.ImageData, &.{.{ .pixels = "\x01", .width = 1, .height = 1 }}),
        .videos = try allocator.alloc(chat_mod.VideoData, 0),
        .blocks = try allocator.dupe(vision_queue.MediaBlock, &.{.{ .kind = .image, .rows = 1 }}),
    };
    const slot = try sch.submit(.{
        .model = &model,
        .prompt_ids = &.{ 1, 2 },
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 1,
        .deferred_media = dm,
    });
    defer {
        closePrefill(slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    _ = sch.pending.orderedRemove(0);
    const host = sched_hooks.prefillHost(&sch);
    const sv = sched_hooks.slotPrefillView(slot);
    const sp = try SlotPrefill.of(&host, &sv);

    // `MediaEncode.begin()` now returns by value into `sp.state.encode`, so entering `.encode` can
    // never call `end()` on an uninitialized handle even under `ReleaseFast`.
    sp.state = .{ .encode = null };
    try expectError(error.MediaRefused, sp.phases(&host, &sv));
    const refusal = slot.media_refusal orelse return error.TestUnexpectedResult;
    try testing.expect(std.mem.indexOf(u8, refusal.text(), "VisionEncoderNotLoaded") != null);
    sp.reset(&sv, host.hooks);
    try testing.expect(sp.state == .restore and sp.state.restore == null);
}

test "MediaEncode.begin returns initialized handle by value and end releases cleanly" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    const ctx: vision_queue.EncodeContext = .{
        .allocator = allocator,
        .io = testing.io,
    };
    const target: vision_queue.EncodeTarget = .{
        .config = &cfg,
        .handle = null,
        .vision_encoder = null,
    };
    const images = [_]chat_mod.ImageData{.{ .pixels = "\x01", .width = 1, .height = 1 }};
    const blocks = [_]vision_queue.MediaBlock{.{ .kind = .image, .rows = 1 }};
    var dm: vision_queue.DeferredMedia = .{
        .allocator = allocator,
        .images = &images,
        .videos = &.{},
        .blocks = &blocks,
    };

    var media = try vision_queue.MediaEncode.begin(ctx, target, &dm, 0, .{});
    defer media.end();
    try testing.expect(media.handle != null);
    media.end();
    try testing.expect(media.handle == null);
    // Starting a second handle after end() allocates and releases cleanly under testing.allocator.
    media = try vision_queue.MediaEncode.begin(ctx, target, &dm, 0, .{});
    try testing.expect(media.handle != null);
    media.end();
    try testing.expect(media.handle == null);
}

test "loopUnit advances work_epoch on pre-start cancel and preserves owed decode share on mid-prefill cancel" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;
    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    // 1. Cancelled before first unit: finishSlot runs cache clear / flush, so work_epoch must move.
    const slot1 = try sch.submit(.{ .model = &model, .prompt_ids = &.{1}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitForPrefillLocked(&sch, slot1);
    _ = sch.pending.orderedRemove(0);
    sch.queue_mu.unlock(sch.io);
    defer {
        endPrefilling(&sch);
        sch.complete(slot1);
        sch.deinitCleanupQueueForTest();
    }
    slot1.cancelled.store(true, .release);
    // Cancellation raced the opening of a packed group, before the lead arrived.
    var group: prefill_job.PackedGroup = .{};
    sch.packed_group = &group;
    var loop: LoopState = .{ .packed_group = &group };
    defer loop.active.deinit(allocator);
    const epoch0 = sch.work_epoch;
    try testing.expect(loopUnit(&sch, &loop));
    try testing.expect(sch.work_epoch != epoch0);
    try testing.expect(sch.packed_group == null);

    // 2. Cancelled mid-prefill: sibling cancel preserves both loop.share and loop.paid_for == slotA;
    // cancelling slotA itself clears loop.paid_for to null.
    const slot_a = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    const slot_b = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    const slot_c = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitForPrefillLocked(&sch, slot_a);
    _ = admitForPrefillLocked(&sch, slot_b);
    _ = admitForPrefillLocked(&sch, slot_c);
    sch.pending.clearRetainingCapacity();
    sch.queue_mu.unlock(sch.io);
    defer {
        endPrefilling(&sch);
        for ([_]*Slot{ slot_a, slot_b, slot_c }) |sl| sch.complete(sl);
        sch.deinitCleanupQueueForTest();
    }
    const makeCancelledJob = struct {
        fn init(alloc: std.mem.Allocator, sl: *Slot) prefill_job.PrefillJob {
            var j: prefill_job.PrefillJob = undefined;
            j.allocator = alloc;
            j.phase = .stepping;
            j.prompt_ids = sl.full_prompt;
            j.ids_i32 = &.{};
            j.prompt_owned = null;
            j.prediction_owned = &.{};
            j.packed_row = null;
            j.loop_end = 1;
            j.pos = 0;
            j.reprice_due = false;
            j.pending_widen = 0;
            j.ssm_cp_offset = 0;
            j.ssm_checkpoints = .empty;
            j.mtp_cache = null;
            j.options = .{ .cancel_flag = &sl.cancelled, .cancelled_checkpoint_sink = sl.cancelledPrefillSink() };
            return j;
        }
    }.init;
    const sp_a = try slotPrefillOf(&sch, slot_a);
    sp_a.state = .{ .chunks = makeCancelledJob(allocator, slot_a) };
    const sp_b = try slotPrefillOf(&sch, slot_b);
    sp_b.state = .{ .chunks = makeCancelledJob(allocator, slot_b) };

    loop.share.prefillRan(200 * std.time.ns_per_ms);
    loop.paid_for = slot_a;
    const owed_before = loop.share.unit_ns;

    // 2a. Pre-start cancel of sibling slot_c must preserve loop.paid_for == slot_a and owed share.
    slot_c.cancelled.store(true, .release);
    try testing.expect(loopUnit(&sch, &loop));
    try testing.expectEqual(owed_before, loop.share.unit_ns);
    try testing.expectEqual(@intFromPtr(slot_a), if (loop.paid_for) |p| @intFromPtr(p) else 0);

    // 2b. Mid-prefill cancel of sibling slot_b must preserve loop.paid_for == slot_a and owed share.
    slot_b.cancelled.store(true, .release);
    try testing.expect(loopUnit(&sch, &loop));
    try testing.expectEqual(owed_before, loop.share.unit_ns);
    try testing.expectEqual(@intFromPtr(slot_a), if (loop.paid_for) |p| @intFromPtr(p) else 0);

    // 2c. Mid-prefill cancel of slot_a itself must clear loop.paid_for to null (no dangling *Slot).
    slot_a.cancelled.store(true, .release);
    try testing.expect(loopUnit(&sch, &loop));
    try testing.expectEqual(owed_before, loop.share.unit_ns);
    try testing.expect(loop.paid_for == null);
}

test "pickPrefillSlot finds cancelled and unstarted slots past the candidate slice cap" {
    const allocator = testing.allocator;
    const N = sched_policy.MAX_BATCH_GROUP * 2 + 2;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    cfg.pinned_prefill_chunk = 100;
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, N + 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    var slots: [N]*Slot = undefined;
    for (&slots) |*slot| {
        slot.* = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2, 3 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        sch.queue_mu.lockUncancelable(sch.io);
        _ = admitForPrefillLocked(&sch, slot.*);
        _ = sch.pending.orderedRemove(0);
        sch.queue_mu.unlock(sch.io);
        (try slotPrefillOf(&sch, slot.*)).state = .plan;
    }
    defer for (slots) |slot| {
        endPrefillPass(&sch, slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    };

    // Unstarted slot past MAX_BATCH_GROUP * 2 must still be picked first.
    closePrefill(slots[N - 1]);
    try testing.expectEqual(slots[N - 1], pickPrefillSlot(&sch).?);

    // Cancelled slot past MAX_BATCH_GROUP * 2 must beat even an unstarted slot.
    slots[N - 2].cancelled.store(true, .release);
    try testing.expectEqual(slots[N - 2], pickPrefillSlot(&sch).?);
}

test "pickBurstPrefillSlot scans past 64 slots and defers to cancelled slots or whole-prefill mode" {
    const allocator = testing.allocator;
    const N = sched_policy.MAX_BATCH_GROUP * 2 + 2;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    cfg.pinned_prefill_chunk = 100;
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, N + 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    var slots: [N]*Slot = undefined;
    for (&slots) |*slot| {
        slot.* = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2, 3 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        sch.queue_mu.lockUncancelable(sch.io);
        _ = admitForPrefillLocked(&sch, slot.*);
        _ = sch.pending.orderedRemove(0);
        sch.queue_mu.unlock(sch.io);
        (try slotPrefillOf(&sch, slot.*)).state = .plan;
    }
    defer for (slots) |slot| {
        endPrefillPass(&sch, slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    };

    // Unstarted short prompt past MAX_BATCH_GROUP * 2 is found when decode wait is under cap.
    closePrefill(slots[N - 1]);
    try testing.expectEqual(slots[N - 1], pickBurstPrefillSlot(&sch, 0).?);
    try testing.expectEqual(@as(?*Slot, null), pickBurstPrefillSlot(&sch, sched_policy.BURST_DECODE_WAIT_NS));

    // Whole-prefill mode (!interleave) with a started prefill must not be preempted by a burst prompt.
    const prev_interleave = swapPrefillInterleaveForTest(false);
    defer _ = swapPrefillInterleaveForTest(prev_interleave);
    try testing.expectEqual(@as(?*Slot, null), pickBurstPrefillSlot(&sch, 0));
    _ = swapPrefillInterleaveForTest(true);

    // Any cancelled prefill defers burst selection immediately.
    slots[N - 2].cancelled.store(true, .release);
    try testing.expectEqual(@as(?*Slot, null), pickBurstPrefillSlot(&sch, 0));
}

test "prefillUnitsLeft does not add a phantom media unit in plan phase" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    cfg.pinned_prefill_chunk = 100;
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const dm = try allocator.create(vision_queue.DeferredMedia);
    dm.* = .{
        .allocator = allocator,
        .images = try allocator.dupe(chat_mod.ImageData, &.{.{ .pixels = "\x01", .width = 1, .height = 1 }}),
        .videos = try allocator.alloc(chat_mod.VideoData, 0),
        .blocks = try allocator.dupe(vision_queue.MediaBlock, &.{.{ .kind = .image, .rows = 1 }}),
    };
    const slot = try sch.submit(.{
        .model = &model,
        .prompt_ids = &.{ 1, 2, 3 },
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 1,
        .deferred_media = dm,
    });
    defer {
        closePrefill(slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    _ = sch.pending.orderedRemove(0);
    const sp = try slotPrefillOf(&sch, slot);
    sp.state = .{ .encode = null };
    try testing.expectEqual(@as(u32, 2), prefillUnitsLeft(slot));
    sp.state = .plan;
    try testing.expectEqual(@as(u32, 1), prefillUnitsLeft(slot));
}

test "endPrefilling closes SlotPrefill before finishSlot and keeps in_pass until finishSlot returns" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitForPrefillLocked(&sch, slot);
    _ = sch.pending.orderedRemove(0);
    sch.queue_mu.unlock(sch.io);
    defer {
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }

    const sp = try slotPrefillOf(&sch, slot);
    sp.observed = true;
    sp.gauge_tokens = 17;
    sp.gauge_expected = 32;
    _ = sch.inflight_prefill_tokens.fetchAdd(17, .monotonic);
    _ = sch.inflight_prefill_expected.fetchAdd(32, .monotonic);

    endPrefilling(&sch);
    try testing.expect(slot.prefillDriver() == null);
    try testing.expect(slot.finished);
    try testing.expectEqual(@as(usize, 0), sch.prefilling.items.len);
    try testing.expectEqual(@as(usize, 0), slot.in_pass.load(.acquire));
    try testing.expectEqual(@as(u64, 0), sch.inflight_prefill_tokens.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), sch.inflight_prefill_expected.load(.monotonic));
}

test "MTP handover: t1 streams at the prefill handover unless it ends the answer or nothing speculates" {
    const eos = [_]u32{ 2, 7 };
    try testing.expectEqual(@as(?u32, 42), handoverToken(true, 0, false, 42, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(true, 0, false, 7, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(false, 0, false, 42, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(true, 1, false, 42, &eos));
    try testing.expectEqual(@as(?u32, null), handoverToken(true, 0, true, 42, &eos));
}

test "MTP handover: the first block's echo of the streamed t1 is swallowed once, anything else is published" {
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel());
    slot.bindCtxForTest();
    slot.handover_token = 42;
    try testing.expect(slot.takeHandoverEcho(42));
    try testing.expectEqual(@as(?u32, null), slot.handover_token);
    try testing.expect(!slot.takeHandoverEcho(42));
    slot.handover_token = 42;
    try testing.expect(!slot.takeHandoverEcho(43));
    try testing.expectEqual(@as(?u32, null), slot.handover_token);
}

test "an error whose name cannot be copied still ends the consumer and leaves scheduling" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var mm = metrics_mod.Metrics.init();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.current_model = null;
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    sch.queue_mu = .init;
    sch.metrics = &mm;
    sch.live_sessions = undefined;
    sch.live_session_count = 0;
    sch.decoding = .empty;
    defer sch.decoding.deinit(testing.allocator);
    var model: model_registry_mod.LoadedModel = undefined;
    model.id = "org/err-alloc";
    model.prefix_cache = null;
    model.handle = null;
    model.config = null;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    slot.io = testing.io;
    slot.allocator = failing.allocator();
    slot.model = &model;
    slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    slot.ssm_entries = null;
    slot.ring_cps = .{};
    slot.restored_entry = 0;
    slot.restored_disk = null;
    slot.full_prompt = &.{};
    slot.prompt_tokens = 4;
    slot.completion_tokens = 0;
    slot.cached_tokens = 0;
    slot.request_id = 0;
    slot.max_tokens = 8;
    slot.request_start_ts = std.Io.Timestamp.now(testing.io, .boot);
    slot.legacy_gen = null;
    slot.request = null;
    slot.state = .decoding;
    slot.finished = false;
    slot.error_code = null;
    slot.cancelled = .init(false);
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    slot.out_buf = .empty;
    slot.out_idx = 0;
    try sch.decoding.append(testing.allocator, &slot);
    slot.markError("TensorFailure");
    try testing.expect(slot.waitNextTimeout(0).? == .err);
    try testing.expect(slot.waitNext() == .err);
    cullDecoding(&sch);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
}

test "publishLiveKvResidency snapshots decode and prefill rows with stable ids" {
    var mm = metrics_mod.Metrics.init();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.current_model = null;
    sch.io = testing.io;
    sch.metrics = &mm;
    sch.live_sessions = undefined;
    sch.live_session_count = 999; // a stale count must not survive a publish
    sch.decoding = .empty;
    var model: model_registry_mod.LoadedModel = undefined;
    model.id = "org/live-test";
    model.prefix_cache = null;
    model.handle = null;
    model.config = null;
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    // Only the fields the publish path reads: rows are value copies.
    slot.model = &model;
    slot.legacy_gen = null;
    slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    slot.ssm_entries = null;
    slot.request = null;
    slot.ring_cps = .{};
    slot.restored_entry = 0;
    slot.restored_disk = null;
    slot.full_prompt = &.{};
    slot.prompt_tokens = 1000;
    slot.completion_tokens = 7;
    slot.cached_tokens = 900;
    slot.request_id = 42;
    slot.max_tokens = 32000;
    slot.request_start_ts = std.Io.Timestamp.now(testing.io, .boot);
    var ptrs = [_]*Slot{&slot};
    sch.decoding.items = &ptrs;
    sch.decoding.capacity = ptrs.len;
    sch.prefilling = .empty;

    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 1), sch.live_session_count);
    const d = &sch.live_sessions[0];
    try testing.expectEqualStrings("org/live-test", d.model());
    try testing.expectEqual(metrics_mod.Session.Phase.decode, d.phase);
    // Decode row: prompt_tokens + completion_tokens, the generated tail split
    // out for the dashboard's context-fill bar.
    try testing.expectEqual(@as(u32, 1007), d.context_tokens);
    try testing.expectEqual(@as(u32, 900), d.cached_tokens);
    try testing.expectEqual(@as(u32, 7), d.generated_tokens);
    try testing.expectEqual(@as(u64, 42), d.request_id);
    try testing.expectEqual(@as(u32, 32000), d.max_tokens);
    try testing.expectApproxEqAbs(@as(f64, 0), d.elapsed_seconds, 10.0);

    // An empty KV cache and no SSM entries bill EXACTLY zero — the state
    // bytes come from the slot's own arrays, never a modeled estimate.
    try testing.expectEqual(@as(u64, 0), d.state_bytes);

    // A republish (the next poll) carries the SAME request_id — the row
    // identity a per-request downstream key needs — and a non-decreasing age.
    const first_elapsed = d.elapsed_seconds;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(u64, 42), sch.live_sessions[0].request_id);
    try testing.expect(sch.live_sessions[0].elapsed_seconds >= first_elapsed);

    // Prefilling slot (not in `decoding` yet) gets its own row: two live rows.
    var prompt_ids: [64]u32 = undefined;
    slot.full_prompt = &prompt_ids;
    var pre = [_]*Slot{&slot};
    sch.prefilling.items = &pre;
    sch.prefilling.capacity = pre.len;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 2), sch.live_session_count);
    try testing.expectEqual(metrics_mod.Session.Phase.prefill, sch.live_sessions[0].phase);
    // The prefill row bills the FULL prompt (the decode row's `prompt_tokens`
    // only lands at prefill completion): 64 + 7.
    try testing.expectEqual(@as(u32, 71), sch.live_sessions[0].context_tokens);
    try testing.expectEqual(metrics_mod.Session.Phase.decode, sch.live_sessions[1].phase);

    // The step-5 cull republishes without the prefilling row; the slot still
    // decoding keeps only its decode row.
    sch.prefilling.items = &.{};
    sch.prefilling.capacity = 0;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 1), sch.live_session_count);
    // Culling the slot empties the snapshot: a poll must never resurrect a
    // finished row.
    _ = sch.decoding.orderedRemove(0);
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 0), sch.live_session_count);

    // Zero-when-off: with no sink the publish is a single reset — no rows.
    var ptrs2 = [_]*Slot{&slot};
    sch.decoding.items = &ptrs2;
    sch.metrics = null;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 0), sch.live_session_count);
}

test "publishLiveKvResidency gives each prefilling slot its own prompt_progress numbers in the live rows" {
    var mm = metrics_mod.Metrics.init();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.current_model = null;
    sch.io = testing.io;
    sch.metrics = &mm;
    sch.live_sessions = undefined;
    sch.live_session_count = 0;
    sch.decoding = .empty;
    sch.prefilling = .empty;
    var model: model_registry_mod.LoadedModel = undefined;
    model.id = "org/prefill-two";
    model.prefix_cache = null;
    model.handle = null;
    model.config = null;
    var prompts = [_][4]u32{
        .{ 7, 8, 9, 10 },
        .{ 7, 8, 9, 10 },
    };
    var slots: [2]Slot = @splat(Slot.initForTest(std.testing.io, std.testing.allocator, &model));
    for (&slots, 0..) |*slot, i| {
        slot.bindCtxForTest();
        slot.model = &model;
        slot.legacy_gen = null;
        slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
        slot.ssm_entries = null;
        slot.request = null;
        slot.ring_cps = .{};
        slot.restored_entry = 0;
        slot.restored_disk = null;
        slot.full_prompt = prompts[i][0..if (i == 0) 4 else 2];
        slot.prompt_tokens = 0;
        slot.completion_tokens = 0;
        slot.cached_tokens = 0;
        slot.request_id = @intCast(i + 1);
        slot.max_tokens = 8;
        slot.request_start_ts = std.Io.Timestamp.now(testing.io, .boot);
        slot.prefill_progress = .{};
    }
    slots[0].prefill_progress.cache.store(2, .monotonic);
    slots[0].prefill_progress.processed.store(3, .monotonic);
    slots[0].prefill_progress.elapsed_ms.store(120, .monotonic);
    slots[1].prefill_progress.processed.store(1, .monotonic);
    slots[1].prefill_progress.elapsed_ms.store(35, .monotonic);
    var ptrs = [_]*Slot{ &slots[0], &slots[1] };
    sch.prefilling.items = &ptrs;
    sch.prefilling.capacity = ptrs.len;

    // Two requests prefilling at once: each row carries its own numbers, never one shared reading.
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 2), sch.live_session_count);
    try testing.expectEqual(metrics_mod.Session.Phase.prefill, sch.live_sessions[0].phase);
    const first = sch.live_sessions[0].prefill.?;
    try testing.expectEqual(@as(u32, 4), first.total);
    try testing.expectEqual(@as(u64, 2), first.cache);
    try testing.expectEqual(@as(u64, 3), first.processed);
    try testing.expectEqual(@as(u64, 120), first.time_ms);
    try testing.expectEqual(metrics_mod.Session.Phase.prefill, sch.live_sessions[1].phase);
    const second = sch.live_sessions[1].prefill.?;
    try testing.expectEqual(@as(u32, 2), second.total);
    try testing.expectEqual(@as(u64, 0), second.cache);
    try testing.expectEqual(@as(u64, 1), second.processed);
    try testing.expectEqual(@as(u64, 35), second.time_ms);

    // The feed renders each as its own `prefill` object, in `prompt_progress`'s shape.
    var w: std.Io.Writer.Allocating = .init(testing.allocator);
    defer w.deinit();
    try metrics_mod.renderJson(&mm, sch.live_sessions[0..sch.live_session_count], &w.writer);
    const json = w.written();
    for ([_][]const u8{
        "\"prefill\":{\"total\":4,\"cache\":2,\"processed\":3,\"time_ms\":120}",
        "\"prefill\":{\"total\":2,\"cache\":0,\"processed\":1,\"time_ms\":35}",
    }) |member| if (std.mem.indexOf(u8, json, member) == null) {
        std.debug.print("no {s} in: {s}\n", .{ member, json });
        return error.NoPrefillMember;
    };

    // A row of another phase carries none.
    sch.prefilling.items = ptrs[0..1];
    sch.prefilling.capacity = 1;
    var dec = [_]*Slot{&slots[1]};
    sch.decoding.items = &dec;
    sch.decoding.capacity = dec.len;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(@as(usize, 2), sch.live_session_count);
    try testing.expect(sch.live_sessions[0].prefill != null);
    try testing.expect(sch.live_sessions[1].prefill == null);
}

test "the live KV bill counts ring restore points and nets out a donated checkout the hot cache bills" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.current_model = null;
    sch.io = testing.io;
    sch.metrics = null;
    sch.live_session_count = 0;
    sch.resident_live_kv_bytes = .init(999);
    var model: model_registry_mod.LoadedModel = undefined;
    model.id = "org/live-test";
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 4);
    model.handle = null;
    model.config = null;
    defer model.prefix_cache.?.entries.deinit(testing.allocator);
    sch.current_model = &model;

    var cp_entries = [_]trunk.KVCacheEntry{trunk.newEmptyKVEntry()};
    var cp_keys = mlx.mlx_array_new();
    _ = mlx.mlx_zeros(&cp_keys, &[_]c_int{ 1, 1, 8, 4 }, 4, .bfloat16, s);
    cp_entries[0].keys = mlx_pages.InPlace.adopt(cp_keys, .paged);
    defer cp_entries[0].keys.deinit();
    var cp_values = mlx.mlx_array_new();
    _ = mlx.mlx_zeros(&cp_values, &[_]c_int{ 1, 1, 8, 4 }, 4, .bfloat16, s);
    cp_entries[0].values = mlx_pages.InPlace.adopt(cp_values, .paged);
    defer cp_entries[0].values.deinit();
    cp_entries[0].initialized = true;
    const cp_bytes: u64 = 2 * (8 * 4) * 2;

    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &model);
    slot.bindCtxForTest();
    slot.model = &model;
    slot.legacy_gen = null;
    slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense };
    slot.ssm_entries = null;
    slot.request = null;
    slot.ring_cps = .{ .fork = .{ .entries = &cp_entries, .step = 8, .allocator = testing.allocator, .config = .dense } };
    slot.full_prompt = &.{};
    slot.prompt_tokens = 8;
    slot.completion_tokens = 0;
    slot.cached_tokens = 8;
    slot.request_id = 1;
    slot.max_tokens = 16;
    slot.request_start_ts = std.Io.Timestamp.now(testing.io, .boot);
    slot.restored_entry = 7;
    var ptrs = [_]*Slot{&slot};
    sch.decoding = .empty;
    sch.decoding.items = &ptrs;
    sch.decoding.capacity = ptrs.len;

    // `/props` reads the bill without `--metrics`: no rows, but the bytes are published.
    publishLiveKvResidency(&sch);
    try testing.expectEqual(cp_bytes, sch.resident_live_kv_bytes.load(.monotonic));
    try testing.expectEqual(@as(usize, 0), sch.live_session_count);

    try model.prefix_cache.?.entries.append(testing.allocator, .{
        .tokens = &.{},
        .has_tools = false,
        .snapshot = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 48,
        .checkout = .{ .slot = @intFromPtr(&slot), .kind = .whole, .donated = 48 },
    });
    var mm = metrics_mod.Metrics.init();
    sch.metrics = &mm;
    publishLiveKvResidency(&sch);
    try testing.expectEqual(cp_bytes - 48, sch.resident_live_kv_bytes.load(.monotonic));
    const row = &sch.live_sessions[0];
    try testing.expectEqual(cp_bytes, row.state_bytes);
    try testing.expectEqual(@as(u64, 7), row.entry_id);
}

test "ensureLoaded: a load refused because every other resident model is pinned leaves the registry unlocked and unpinned" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @import("arch/registry.zig").Fixtures("qwen4").shipped });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const resident = try reg.registerStub("a", "a", 10);
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(resident, 10);
    reg.mutex.unlock(io);
    _ = resident.refcount.fetchAdd(1, .acq_rel); // an in-flight request

    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = io;
    sch.allocator = testing.allocator;
    sch.ssd_budget_bytes = 0;
    sch.mtp = null;
    sch.kv_quant = null;
    sch.ctx_size_flag = 0;

    try expectError(error.ResidentModelsCapReached, sch.ensureLoaded("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
    try testing.expectEqual(@as(u32, 0), target.refcount.load(.acquire));
    // The failed claim unlocked once: a second unlock would leave this free or release another thread's hold.
    try testing.expect(reg.mutex.tryLock());
    reg.mutex.unlock(io);

    // A model of no served arch is refused as that before the eviction gate plans for it.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"not_a_served_arch\"}" });
    try expectError(error.ArchitectureUnsupported, sch.ensureLoaded("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.ready, resident.state);
    try testing.expect(reg.mutex.tryLock());
    reg.mutex.unlock(io);
    resident.refcount.store(0, .release);
}

test "ensureLoadedFresh: a model whose load failed is tried again, not answered from the failure, and a refusal keeps the failure" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @import("arch/registry.zig").Fixtures("qwen4").shipped });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const resident = try reg.registerStub("a", "a", 10);
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(resident, 10);
    reg.markErrorLocked(target, "OutOfMemory");
    reg.mutex.unlock(io);
    _ = resident.refcount.fetchAdd(1, .acq_rel);

    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = io;
    sch.allocator = testing.allocator;
    sch.ssd_budget_bytes = 0;
    sch.mtp = null;
    sch.kv_quant = null;
    sch.ctx_size_flag = 0;

    // An ordinary request keeps failing fast, and the failure stays on /v1/models.
    try expectError(error.InsufficientMemory, sch.ensureLoaded("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.error_state, target.state);
    // An explicit load runs the whole attempt again: here it reaches the eviction gate and its own verdict, which
    // decides nothing about the model, so the stored failure stays as it was.
    try expectError(error.ResidentModelsCapReached, sch.ensureLoadedFresh("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.error_state, target.state);
    try testing.expectEqualStrings("OutOfMemory", target.error_name.?);
    try testing.expectEqual(@as(u32, 0), target.refcount.load(.acquire));
    try testing.expect(reg.mutex.tryLock());
    reg.mutex.unlock(io);
    resident.refcount.store(0, .release);
}

/// One `unloadModel` or `ensureLoaded` on a thread of its own, for a test that ends what it waits on.
const ModelCall = struct {
    sch: *Scheduler,
    id: []const u8,
    load: bool,
    got: anyerror!void = error.NotRun,
    done: std.atomic.Value(bool) = .init(false),
    fn run(self: *@This()) void {
        self.got = if (self.load) if (self.sch.ensureLoaded(self.id, null)) |lm| self.sch.release(lm) else |e| e else self.sch.unloadModel(self.id);
        self.done.store(true, .release);
    }
    fn answeredWithin(self: *@This(), ms: u32) bool {
        for (0..ms) |_| {
            if (self.done.load(.acquire)) return true;
            const ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        return self.done.load(.acquire);
    }
};

test "an unload ended before the inference thread takes it leaves its model ready, and a shutdown ends its waits" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("m", "m", 10);
    var sch = submitTestScheduler(testing.allocator, 1);
    defer sch.admin.deinit(testing.allocator);
    sch.registry = reg;
    const drain_was = Scheduler.unloadDrainMsPtr().*;
    Scheduler.unloadDrainMsPtr().* = 1000;
    defer Scheduler.unloadDrainMsPtr().* = drain_was;

    // Refused at the queue: the shutdown was asked and the registry not yet told, or the queue could not grow.
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(e, 10);
    reg.mutex.unlock(reg.io);
    var shutdown_flag = std.atomic.Value(bool).init(false);
    sch.services.shutdown_flag = &shutdown_flag;
    for ([_]bool{ true, false }) |asked| {
        shutdown_flag.store(asked, .release);
        defer shutdown_flag.store(false, .release);
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
        sch.allocator = if (asked) testing.allocator else failing.allocator();
        defer sch.allocator = testing.allocator;
        try expectError(if (asked) error.Shutdown else error.OutOfMemory, sch.unloadModel("m"));
        try testing.expectEqual(model_registry_mod.LoadState.ready, e.state);
    }

    // Waiting on another job, then draining the requests that hold the model: the shutdown ends both at once.
    for ([_]model_registry_mod.LoadState{ .loading, .ready }) |state| {
        reg.shutting_down.store(false, .release);
        e.state = state;
        if (state == .ready) e.refcount.store(1, .release);
        defer e.refcount.store(0, .release);
        var call: ModelCall = .{ .sch = &sch, .id = "m", .load = false };
        const t = try std.Thread.spawn(.{}, ModelCall.run, .{&call});
        try testing.expect(!call.answeredWithin(50));
        reg.beginShutdown();
        const answered = call.answeredWithin(500);
        if (!answered) {
            reg.mutex.lockUncancelable(reg.io);
            if (e.state == .loading) reg.markUnloadedLocked(e);
            reg.mutex.unlock(reg.io);
        }
        t.join();
        try testing.expect(answered);
        try expectError(error.Shutdown, call.got);
        try testing.expectEqual(state, e.state);
    }
}

test "a cold load ended before the inference thread takes it returns its model and its victim, and a shutdown ends its wait" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @import("arch/registry.zig").Fixtures("qwen4").shipped });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const victim = try reg.registerStub("a", "a", 10);
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(victim, 10);
    reg.mutex.unlock(io);

    var sch = coldLoadTestScheduler(reg);
    defer sch.admin.deinit(testing.allocator);

    // What a test does at the gate check the claim makes under the registry mutex, or at the one before the files.
    const Gate = struct {
        var reg_: *ModelRegistry = undefined;
        var sch_: *Scheduler = undefined;
        var failing: std.testing.FailingAllocator = undefined;
        var mode: enum { none, fail_post, claim_meanwhile } = .none;
        fn check(_: std.Io, _: []u8, _: *const FolderId) ?[]const u8 {
            const at_claim = !reg_.mutex.tryLock();
            if (!at_claim) reg_.mutex.unlock(reg_.io);
            switch (mode) {
                .none => {},
                // Past the claim the next allocation is the post's.
                .fail_post => if (at_claim) {
                    sch_.allocator = failing.allocator();
                },
                .claim_meanwhile => if (!at_claim) {
                    reg_.entries.get("b").?.state = .loading;
                },
            }
            return null;
        }
    };
    Gate.reg_ = reg;
    Gate.sch_ = &sch;
    Gate.failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    reg.load_gate = ModelRegistry.wrapLoadGate(Gate.check);

    // Refused at the queue: the shutdown was asked, or the queue could not grow.
    var shutdown_flag = std.atomic.Value(bool).init(false);
    sch.services.shutdown_flag = &shutdown_flag;
    for ([_]bool{ true, false }) |asked| {
        shutdown_flag.store(asked, .release);
        defer shutdown_flag.store(false, .release);
        Gate.mode = if (asked) .none else .fail_post;
        defer sch.allocator = testing.allocator;
        try expectError(if (asked) error.Shutdown else error.OutOfMemory, sch.ensureLoaded("b", null));
        try testing.expectEqual(model_registry_mod.LoadState.ready, victim.state);
        try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
        try testing.expectEqual(@as(u32, 0), target.refcount.load(.acquire));
        try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    }

    // Another load claims the model while this one reads its files: the shutdown ends the wait for it.
    Gate.mode = .claim_meanwhile;
    var call: ModelCall = .{ .sch = &sch, .id = "b", .load = true };
    const t = try std.Thread.spawn(.{}, ModelCall.run, .{&call});
    try testing.expect(!call.answeredWithin(200));
    reg.beginShutdown();
    const answered = call.answeredWithin(500);
    if (!answered) {
        reg.mutex.lockUncancelable(io);
        reg.markErrorLocked(target, "Unblocked");
        reg.mutex.unlock(io);
    }
    t.join();
    try testing.expect(answered);
    try expectError(error.Shutdown, call.got);
    target.state = .unloaded;
}

test "ensureLoaded: a load whose files fail to read stores the failure only on a model nobody else loaded meanwhile" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    var sch = submitTestScheduler(testing.allocator, 1);
    sch.registry = reg;

    // Another request loads the model while this one reads its files, which no longer read.
    const Meanwhile = struct {
        var r: *ModelRegistry = undefined;
        var to: ?model_registry_mod.LoadState = null;
        fn gate(_: std.Io, _: []u8, _: *const FolderId) ?[]const u8 {
            const e = r.entries.get("b").?;
            const state = to orelse return null;
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            if (state == .ready) r.markReadyLocked(e, 10) else e.state = state;
            return null;
        }
    };
    Meanwhile.r = reg;
    reg.load_gate = ModelRegistry.wrapLoadGate(Meanwhile.gate);
    for ([_]model_registry_mod.LoadState{ .ready, .loading }) |state| {
        Meanwhile.to = state;
        try expectError(error.LoadFailed, sch.ensureLoaded("b", null));
        try testing.expectEqual(state, target.state);
        target.state = .unloaded;
    }
    // With nothing meanwhile the failure is stored.
    Meanwhile.to = null;
    try expectError(error.LoadFailed, sch.ensureLoaded("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.error_state, target.state);
}

test "ensureLoaded: a streamed pack with no ssd budget is gated at its RAM-tier default, not at 0" {
    const fixture = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // The fixture ships weights only: link them beside a stub tokenizer, as a pack folder holds both.
    for ([_][]const u8{ "config.json", "model.safetensors.index.json", "model-00001-of-00001.safetensors", "engram_token_map.json" }) |name| {
        const target_path = try std.fs.path.join(testing.allocator, &.{ fixture, name });
        defer testing.allocator.free(target_path);
        try tmp.dir.symLink(io, target_path, name, .{});
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var cfg = try model_parse.parseConfig(io, testing.allocator, dir);
    defer cfg.deinit(testing.allocator);
    if (streaming_budget.ramDefaultTierFor(&cfg) == null) return error.SkipZigTest;

    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const resident = try reg.registerStub("a", "a", 10);
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(resident, 10);
    reg.mutex.unlock(io);
    _ = resident.refcount.fetchAdd(1, .acq_rel);

    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = io;
    sch.allocator = testing.allocator;
    sch.ssd_budget_bytes = 0;
    sch.mtp = null;
    sch.kv_quant = null;
    sch.ctx_size_flag = 0;
    sch.primary_model_dir = "";

    // The plan the gate bills reaches the eviction verdict: the pinned resident model cannot go.
    try expectError(error.ResidentModelsCapReached, sch.ensureLoaded("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
    resident.refcount.store(0, .release);
}

test "a prefill's time is its compute: its units less the restore lookups in them" {
    const ms = std.time.ns_per_ms;
    // 3.5 s in its units, 1 s of it restoring from SSD.
    try testing.expectEqual(@as(u64, 2500 * ms), prefill_driver.prefillComputeNs(3500 * ms, 1000 * ms));
    try testing.expectEqual(@as(u64, 5000 * ms), prefill_driver.prefillComputeNs(5000 * ms, null));
    try testing.expectEqual(@as(u64, 0), prefill_driver.prefillComputeNs(2 * ms, 4 * ms));
}

fn readLogFileForTest(path: [*:0]const u8, buf: []u8) []const u8 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return buf[0..0];
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, buf.ptr, buf.len);
    return buf[0..if (n > 0) @intCast(n) else 0];
}

test "a slot that fails names its error in the log, whichever path latched it" {
    const dir = "/tmp/sushi-slot-errlog";
    const path = dir ++ "/s.log";
    _ = std.c.mkdir(dir, @as(std.c.mode_t, 0o755));
    _ = std.c.unlink(path);
    try log.openFile(path, 0);
    defer {
        log.closeFile();
        _ = std.c.unlink(path);
    }

    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, testSlotModel());
    slot.bindCtxForTest();
    slot.io = testing.io;
    slot.allocator = testing.allocator;
    slot.request_id = 77;
    slot.state = .pending_prefill;
    slot.finished = false;
    slot.error_code = null;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    defer if (slot.error_code) |code| testing.allocator.free(code);

    slot.markError("GlmStreamRequestBusy");
    slot.markError("SecondFailureIsIgnored");
    slot.out_mu.lockUncancelable(testing.io);
    slot.latchErrorLocked("NeverLands");
    slot.out_mu.unlock(testing.io);

    var other: Slot = slot;
    other.error_code = null;
    other.request_id = 78;
    other.out_mu.lockUncancelable(testing.io);
    other.latchErrorLocked("OutOfMemory");
    other.out_mu.unlock(testing.io);
    defer if (other.error_code) |code| if (code.ptr != slot_mod.static_error_name.ptr) testing.allocator.free(code);

    log.closeFile();
    var buf: [2048]u8 = undefined;
    const text = readLogFileForTest(path, &buf);
    try testing.expect(std.mem.indexOf(u8, text, "request 77") != null);
    try testing.expect(std.mem.indexOf(u8, text, "GlmStreamRequestBusy") != null);
    try testing.expect(std.mem.indexOf(u8, text, "SecondFailureIsIgnored") == null);
    try testing.expect(std.mem.indexOf(u8, text, "NeverLands") == null);
    try testing.expect(std.mem.indexOf(u8, text, "request 78") != null);
    try testing.expect(std.mem.indexOf(u8, text, "OutOfMemory") != null);
}

/// The scheduler of a cold-load test, its launch settings at their test values.
fn coldLoadTestScheduler(reg: *ModelRegistry) Scheduler {
    var sch = submitTestScheduler(testing.allocator, 1);
    sch.registry = reg;
    sch.ssd_budget_bytes = 0;
    sch.mtp = null;
    sch.kv_quant = null;
    sch.ctx_size_flag = 0;
    sch.primary_model_dir = "";
    sch.ssm_checkpoint_stride = 0;
    sch.ssm_checkpoint_max = 0;
    sch.prefix_cache_mem_resolver = null;
    sch.prefix_cache_disk_resolver = null;
    sch.expert_cache_fit_resolver = null;
    sch.mtp_head_kv_quant = false;
    sch.mtp_depth = 0;
    return sch;
}

/// The inference thread's answer to the next posted load, as `model_load.failLoadRequest` gives it: it fails with `err`.
const FailNextLoad = struct {
    sch: *Scheduler,
    err: anyerror,
    stop: std.atomic.Value(bool) = .init(false),
    fn run(self: *@This()) void {
        const s = self.sch;
        s.queue_mu.lockUncancelable(s.io);
        while (s.admin.items.items.len == 0 and !self.stop.load(.acquire)) s.queue_cond.waitUncancelable(s.io, &s.queue_mu);
        if (s.admin.items.items.len == 0) return s.queue_mu.unlock(s.io);
        const req = s.admin.items.orderedRemove(0).load_model;
        s.queue_mu.unlock(s.io);
        req.done_mu.lockUncancelable(s.io);
        req.failed_name.set(@import("err_name.zig").format(self.err));
        req.outcome = .{ .failed = self.err };
        req.done = true;
        req.done_cond.broadcast(s.io);
        req.done_mu.unlock(s.io);
    }
    fn end(self: *@This()) void {
        self.stop.store(true, .release);
        self.sch.queue_mu.lockUncancelable(self.sch.io);
        self.sch.queue_cond.broadcast(self.sch.io);
        self.sch.queue_mu.unlock(self.sch.io);
    }
};

test "a setting saved after a cold load read its settings and before it claims the model keeps that load's failure from being stored" {
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const Preload = model_load.AsyncCpuPreload;
    const Save = struct {
        registry: *ModelRegistry,
        target: *LoadedModel,
        server_wide: bool,
        before_claim: bool = false,

        threadlocal var current: *@This() = undefined;

        fn afterSettings(preload: *Preload) void {
            const self = current;
            self.before_claim = self.target.state == .unloaded;
            if (self.server_wide) self.registry.forgetLoadFailures() else self.registry.forgetLoadFailure(self.target);
            // Make a bad tokenizer visible to pollEarlyError before the inference thread can answer.
            preload.join();
        }
    };
    // The save names this model, or a server key and so every model; the load then fails on the inference thread, or
    // at its files.
    const Row = struct { server_wide: bool, tokenizer: []const u8 };
    const tok = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}";
    for ([_]Row{ .{ .server_wide = false, .tokenizer = tok }, .{ .server_wide = true, .tokenizer = tok }, .{ .server_wide = false, .tokenizer = "not json" } }) |row| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @import("arch/registry.zig").Fixtures("qwen4").shipped });
        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = buf[0..try tmp.dir.realPath(io, &buf)];
        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = row.tokenizer });

        var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
        defer reg.deinit();
        const target = try reg.registerStub("b", dir, 10);
        var sch = coldLoadTestScheduler(reg);
        defer sch.admin.deinit(testing.allocator);

        var infer = FailNextLoad{ .sch = &sch, .err = error.FileNotFound };
        const it = try std.Thread.spawn(.{}, FailNextLoad.run, .{&infer});
        defer it.join();
        defer infer.end();
        var save = Save{ .registry = reg, .target = target, .server_wide = row.server_wide };
        Save.current = &save;
        Preload.setOnStartedForTest(Save.afterSettings);
        defer Preload.setOnStartedForTest(null);
        var report: LoadReport = .{};
        try expectError(error.LoadFailed, sch.ensureLoaded("b", &report));
        try testing.expect(save.before_claim);
        try testing.expectEqualStrings(if (row.tokenizer[0] == '{') "FileNotFound" else "SyntaxError", report.failed.get().?);
        // The load ran on the settings read before the save: the next request loads again.
        try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
    }
}

test "a queued cold load a shutdown ends with no memory left for its answer still sets back its claim and its victim" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @import("arch/registry.zig").Fixtures("qwen4").shipped });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const victim = try reg.registerStub("a", "a", 10);
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(victim, 10);
    reg.mutex.unlock(io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.admin.deinit(testing.allocator);

    var call: ModelCall = .{ .sch = &sch, .id = "b", .load = true };
    const t = try std.Thread.spawn(.{}, ModelCall.run, .{&call});
    // The load is posted, its claim and victim marked, and no inference thread takes it.
    var posted = false;
    for (0..20_000) |_| {
        sch.queue_mu.lockUncancelable(io);
        posted = sch.admin.items.items.len == 1;
        sch.queue_mu.unlock(io);
        if (posted) break;
        const ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    sch.allocator = failing.allocator();
    sch.beginShutdown();
    sch.allocator = testing.allocator;
    const answered = call.answeredWithin(5000);
    t.join();
    const target_state = target.state;
    const victim_state = victim.state;
    // The registry's deinit needs both at rest, whatever the verdict.
    reg.mutex.lockUncancelable(io);
    if (victim.state == .evicting) reg.unmarkEvictingLocked(victim);
    if (target.state == .loading) reg.markUnloadedLocked(target);
    reg.mutex.unlock(io);
    try testing.expect(posted);
    try testing.expect(answered);
    try expectError(error.Shutdown, call.got);
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target_state);
    try testing.expectEqual(model_registry_mod.LoadState.ready, victim_state);
}

test "an explicit load of a failed model refused at its claim keeps the stored failure" {
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @import("arch/registry.zig").Fixtures("qwen4").shipped });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(target, "TrellisShardStampMismatch");
    reg.mutex.unlock(io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.admin.deinit(testing.allocator);
    // A download into the folder starts between the gate before the files and the one at the claim.
    const Gate = struct {
        var r: *ModelRegistry = undefined;
        fn check(_: std.Io, _: []u8, _: *const FolderId) ?[]const u8 {
            const at_claim = !r.mutex.tryLock();
            if (!at_claim) r.mutex.unlock(r.io);
            return if (at_claim) "a download into this folder is running" else null;
        }
    };
    Gate.r = reg;
    reg.load_gate = ModelRegistry.wrapLoadGate(Gate.check);
    try expectError(error.PackDownloading, sch.ensureLoadedFresh("b", null));
    try testing.expectEqual(model_registry_mod.LoadState.error_state, target.state);
    try testing.expectEqualStrings("TrellisShardStampMismatch", target.error_name.?);
    try testing.expectEqual(@as(u32, 0), target.refcount.load(.acquire));
}

test "a cold load whose files read runs out of memory is not stored, as a load's OutOfMemory is not" {
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @import("arch/registry.zig").Fixtures("qwen4").shipped });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    var sch = coldLoadTestScheduler(reg);
    defer sch.admin.deinit(testing.allocator);
    // Every allocation of the files read fails, as under memory pressure.
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    sch.allocator = failing.allocator();
    const got = sch.ensureLoaded("b", null);
    sch.allocator = testing.allocator;
    try expectError(error.InsufficientMemory, got);
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
}

test "a files-read failure is not stored on a model another request loaded and unloaded during the read" {
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const Preload = model_load.AsyncCpuPreload;
    const Churn = struct {
        registry: *ModelRegistry,
        target: *LoadedModel,
        began: bool = false,

        threadlocal var current: *@This() = undefined;

        fn duringRead(preload: *Preload) void {
            const self = current;
            self.registry.mutex.lockUncancelable(testing.io);
            self.began = self.registry.tryBeginLoadLocked(self.target);
            if (self.began) {
                self.registry.markReadyLocked(self.target, 10);
                _ = self.target.refcount.fetchSub(1, .acq_rel);
                self.registry.markEvictingLocked(self.target);
                self.registry.finalizeEvictionLocked(self.target);
            }
            self.registry.mutex.unlock(testing.io);
            // Make the bad tokenizer failure visible to pollEarlyError before the load claims the model.
            preload.join();
        }
    };
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @import("arch/registry.zig").Fixtures("qwen4").shipped });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "not json" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    var sch = coldLoadTestScheduler(reg);
    defer sch.admin.deinit(testing.allocator);
    var churn = Churn{ .registry = reg, .target = target };
    Churn.current = &churn;
    Preload.setOnStartedForTest(Churn.duringRead);
    defer Preload.setOnStartedForTest(null);
    try expectError(error.LoadFailed, sch.ensureLoaded("b", null));
    try testing.expect(churn.began);
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
}

fn writeTinyDir(tmp: *std.testing.TmpDir) !void {
    const io = testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @import("arch/registry.zig").Fixtures("qwen4").shipped });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"x\"}" });
}

fn sleep1ms() void {
    const ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
    _ = std.c.nanosleep(&ts, null);
}

/// One `ensureLoadedFresh("b")` on a thread of its own.
const FreshCall = struct {
    sch: *Scheduler,
    got: anyerror!void = error.NotRun,
    done: std.atomic.Value(bool) = .init(false),
    fn run(self: *@This()) void {
        self.got = if (self.sch.ensureLoadedFresh("b", null)) |lm| self.sch.release(lm) else |e| e;
        self.done.store(true, .release);
    }
};

test "an explicit retry whose load turns ready before it is marked posted frees the kept failure's name" {
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try writeTinyDir(&tmp);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(target, "TrellisShardStampMismatch");
    reg.mutex.unlock(io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.admin.deinit(testing.allocator);
    // Hold the queue so the request stops at its post, then the registry once it has claimed.
    sch.queue_mu.lockUncancelable(io);
    var call: FreshCall = .{ .sch = &sch };
    var cs: ?model_load.CpuState = null;
    defer if (cs) |*s| model_load.freeCpuState(testing.allocator, s);
    const t = try std.Thread.spawn(.{}, FreshCall.run, .{&call});
    defer t.join();
    var claimed = false;
    for (0..20_000) |_| {
        if (reg.mutex.tryLock()) {
            if (target.state == .loading) {
                claimed = true;
                break;
            }
            reg.mutex.unlock(io);
        }
        sleep1ms();
    }
    sch.queue_mu.unlock(io);
    if (!claimed) return error.NeverClaimed;
    // Registry held: the request posts, then waits in posted(). The "inference thread" takes the load and marks it
    // ready first, as a load that finishes before the request thread is scheduled again does.
    var req: *LoadRequest = undefined;
    while (true) {
        sch.queue_mu.lockUncancelable(io);
        if (sch.admin.items.items.len > 0) {
            req = sch.admin.items.orderedRemove(0).load_model;
            sch.queue_mu.unlock(io);
            break;
        }
        sch.queue_mu.unlock(io);
        sleep1ms();
    }
    // The attempt holds the kept name: the entry carries one only while `.error_state`.
    const name_on_entry_while_loading = target.error_name != null;
    reg.markReadyLocked(target, 10);
    reg.mutex.unlock(io);
    cs = .{ .config = req.config, .tok = req.tok, .chat_config = req.chat_config };
    req.done_mu.lockUncancelable(io);
    req.outcome = .ok;
    req.done = true;
    req.done_cond.broadcast(io);
    req.done_mu.unlock(io);
    for (0..20_000) |_| {
        if (call.done.load(.acquire)) break;
        sleep1ms();
    }
    try call.got;
    try testing.expect(!name_on_entry_while_loading);
    // Return the entry to rest so deinit frees nothing it never installed; the leak check is testing.allocator's.
    reg.mutex.lockUncancelable(io);
    target.state = .unloaded;
    reg.current_resident_bytes = 0;
    reg.mutex.unlock(io);
}

/// Wraps testing.allocator: the first allocation made while `target` is claimed and the registry mutex is free saves
/// a setting for it (as settings_api does), then fails, so the attempt ends before its post.
const SaveThenFail = struct {
    reg: *ModelRegistry,
    target: *LoadedModel,
    fired: bool = false,
    fn allocator(self: *@This()) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(ctx: *anyopaque, len: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        if (!self.fired and self.target.state == .loading and self.reg.mutex.tryLock()) {
            const claimed = self.target.state == .loading;
            self.reg.mutex.unlock(self.reg.io);
            if (claimed) {
                self.fired = true;
                self.reg.forgetLoadFailure(self.target);
                return null;
            }
        }
        return testing.allocator.rawAlloc(len, a, ra);
    }
    fn resize(_: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) bool {
        return testing.allocator.rawResize(m, a, n, ra);
    }
    fn remap(_: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        return testing.allocator.rawRemap(m, a, n, ra);
    }
    fn free(_: *anyopaque, m: []u8, a: std.mem.Alignment, ra: usize) void {
        testing.allocator.rawFree(m, a, ra);
    }
};

test "a setting saved while an explicit retry holds its claim ends the stored failure even when the retry ends before its post" {
    const io = testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try writeTinyDir(&tmp);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", dir, 10);
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(target, "TrellisShardStampMismatch");
    reg.mutex.unlock(io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.admin.deinit(testing.allocator);
    var hook: SaveThenFail = .{ .reg = reg, .target = target };
    sch.allocator = hook.allocator();
    const got = sch.ensureLoadedFresh("b", null);
    sch.allocator = testing.allocator;
    if (got) |lm| {
        sch.release(lm);
        return error.LoadSucceeded;
    } else |_| {}
    try testing.expect(hook.fired);
    try testing.expectEqual(@as(u32, 0), target.refcount.load(.acquire));
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    // The save ended the failure: an ordinary request loads again instead of answering the old one.
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, target.state);
}

test "a request answered fast from a stored failure carries that failure's name in its report" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const target = try reg.registerStub("b", "/b", 10);
    reg.mutex.lockUncancelable(testing.io);
    reg.markErrorLocked(target, "FileNotFound");
    reg.mutex.unlock(testing.io);
    var sch = coldLoadTestScheduler(reg);
    var report: LoadReport = .{};
    try expectError(error.LoadFailed, sch.ensureLoaded("b", &report));
    try testing.expectEqualStrings("FileNotFound", report.stored.get().?);
    try testing.expect(report.failed.get() == null);
}

test "beginShutdown fails a queued unload with error.Shutdown and restores the entry" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("a", "/a", 10);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(entry, 10);
    reg.mutex.unlock(io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.admin.deinit(testing.allocator);

    const State = struct {
        sch: *Scheduler,
        done: std.Io.Event = .unset,
        got: anyerror!void = {},
        fn run(s: *@This()) void {
            s.got = s.sch.unloadModel("a");
            s.done.set(s.sch.io);
        }
    };
    var st: State = .{ .sch = &sch };
    const th = try std.Thread.spawn(.{}, State.run, .{&st});
    sch.queue_mu.lockUncancelable(io);
    while (sch.admin.items.items.len == 0) {
        sch.queue_cond.waitTimeout(io, &sch.queue_mu, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break;
    }
    const queued = sch.admin.items.items.len == 1;
    sch.queue_mu.unlock(io);
    if (!queued) {
        sch.beginShutdown();
        th.join();
        std.debug.print("unloadModel never posted to admin_queue within 10000 ms\n", .{});
        return error.UnloadNeverQueued;
    }
    sch.beginShutdown();
    const woke = blk: {
        st.done.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break :blk false;
        break :blk true;
    };
    if (!woke) {
        sch.queue_mu.lockUncancelable(io);
        sch.admin.failQueuedWaiters(io);
        sch.queue_mu.unlock(io);
    }
    th.join();
    const state_after = entry.state;
    reg.mutex.lockUncancelable(io);
    if (entry.state == .evicting) reg.unmarkEvictingLocked(entry);
    reg.mutex.unlock(io);
    if (!woke) {
        std.debug.print("beginShutdown left queued unload waiting past 10000 ms\n", .{});
        return error.QueuedUnloadOutlivedShutdown;
    }
    try expectError(error.Shutdown, st.got);
    try testing.expectEqual(model_registry_mod.LoadState.ready, state_after);
}

test "beginShutdown fails a queued prefix-cache clear with error.Shutdown" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("a", "/a", 10);
    var sch = coldLoadTestScheduler(reg);
    defer sch.admin.deinit(testing.allocator);

    const State = struct {
        sch: *Scheduler,
        entry: *LoadedModel,
        done: std.Io.Event = .unset,
        got: anyerror!prefix_cache_admin.ClearRequest = error.TestUnexpectedResult,
        fn run(s: *@This()) void {
            s.got = s.sch.prefixAdmin(.{ .entry = s.entry });
            s.done.set(s.sch.io);
        }
    };
    var st: State = .{ .sch = &sch, .entry = entry };
    const th = try std.Thread.spawn(.{}, State.run, .{&st});
    sch.queue_mu.lockUncancelable(io);
    while (sch.admin.items.items.len == 0) {
        sch.queue_cond.waitTimeout(io, &sch.queue_mu, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break;
    }
    const queued = sch.admin.items.items.len == 1;
    sch.queue_mu.unlock(io);
    if (!queued) {
        sch.beginShutdown();
        th.join();
        std.debug.print("prefixAdmin never posted to admin_queue within 10000 ms\n", .{});
        return error.ClearNeverQueued;
    }
    sch.beginShutdown();
    const woke = blk: {
        st.done.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break :blk false;
        break :blk true;
    };
    if (!woke) {
        sch.queue_mu.lockUncancelable(io);
        sch.admin.failQueuedWaiters(io);
        sch.queue_mu.unlock(io);
    }
    th.join();
    if (!woke) {
        std.debug.print("beginShutdown left queued prefix clear waiting past 10000 ms\n", .{});
        return error.QueuedClearOutlivedShutdown;
    }
    try expectError(error.Shutdown, st.got);
}

test "beginShutdown wakes orphanVision when the orphan queue is full" {
    const io = testing.io;
    var sch = submitTestScheduler(testing.allocator, 1);
    sch.orphan_vision_n = vision_queue.orphan_vision_cap;

    const State = struct {
        sch: *Scheduler,
        entered: std.Io.Event = .unset,
        done: std.Io.Event = .unset,
        fn run(s: *@This()) void {
            s.entered.set(s.sch.io);
            s.sch.orphanVision(undefined);
            s.done.set(s.sch.io);
        }
    };
    var st: State = .{ .sch = &sch };
    const th = try std.Thread.spawn(.{}, State.run, .{&st});
    st.entered.waitUncancelable(io);
    sch.beginShutdown();
    const woke = blk: {
        st.done.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break :blk false;
        break :blk true;
    };
    if (!woke) {
        sch.queue_mu.lockUncancelable(io);
        sch.shutdown.store(true, .release);
        sch.submit_cond.broadcast(io);
        sch.queue_mu.unlock(io);
    }
    th.join();
    if (!woke) {
        std.debug.print("beginShutdown left orphanVision waiting past 10000 ms\n", .{});
        return error.OrphanVisionOutlivedShutdown;
    }
}

test "failPrefill tags the prefill failure line with req=N" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/fail_prefill.log", .{dir});

    const saved_level = log.getLevel();
    log.setLevel(.info);
    defer log.setLevel(saved_level);
    try log.openFile(path, 0);
    defer log.closeFile();

    var slot = Slot.initForTest(testing.io, testing.allocator, testSlotModel());
    slot.request_id = 42;
    failPrefill(&slot, error.OutOfMemory);
    defer if (slot.error_code) |ec| if (ec.ptr != slot_mod.static_error_name.ptr) testing.allocator.free(ec);
    log.closeFile();

    const text = try tmp.dir.readFileAlloc(testing.io, "fail_prefill.log", testing.allocator, .limited(4096));
    defer testing.allocator.free(text);
    errdefer std.debug.print("failPrefill log: {s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "[scheduler] prefill failed for slot: OutOfMemory req=42\n") != null);
}

test "interleaved prefills: prefillRestore declines up-front checkout while a sibling slot shares the entry" {
    try test_note.needArchs(&.{"qwen4"});
    if (comptime !@hasField(@import("arch/registry.zig").Tag, "qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    prefix_cache_mod.shared().restore_move_override = true;
    defer prefix_cache_mod.shared().restore_move_override = null;

    var xfm = testTrunk("");
    xfm.config.num_hidden_layers = 1;
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.arch = .qwen4;

    var toks: [600]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 31);
    var prompt: [608]u32 = undefined;
    @memcpy(prompt[0..toks.len], &toks);
    for (prompt[toks.len..], 0..) |*t, i| t.* = @intCast(9000 + i);

    var hc = prefix_cache_mod.HotPrefixCache.initWithMem(allocator, 4, 0);
    hc.ssd_first = true;
    {
        var seed = try KVCache.init(allocator, 1);
        defer seed.deinit();
        try @import("prefix_cache_helpers_test.zig").testFillCache(&seed, s, 1, toks.len);
        for (seed.entries) |*e| {
            if (e.keys.array.ctx != null) _ = mlx.mlx_array_eval(e.keys.array);
            if (e.values.array.ctx != null) _ = mlx.mlx_array_eval(e.values.array);
        }
        _ = try hc.commit(&seed, &toks, false);
    }
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    const id_e = hc.entries.items[0].id;

    var model: LoadedModel = undefined;
    model.id = "test/interleaved-checkout";
    model.config = &xfm.config;
    model.handle = arch_handle.handleOf(&xfm);
    model.prefix_cache = hc;
    defer if (model.prefix_cache) |*p| p.deinit();
    model.mtp = null;
    model.vision_encoder = null;
    model.tokenizer = null;
    model.ssm_checkpoint_stride = 0;
    model.ssm_checkpoint_max = 0;
    model.reserved_tokens = .init(0);

    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    // Slot A holds a shared view of entry E (e.g., restored a partial prefix or yielded into .encode).
    const slot_a = try sch.submit(.{ .model = &model, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    const slot_b = try sch.submit(.{ .model = &model, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
    sch.queue_mu.lockUncancelable(sch.io);
    _ = admitForPrefillLocked(&sch, slot_a);
    _ = admitForPrefillLocked(&sch, slot_b);
    sch.pending.clearRetainingCapacity();
    sch.queue_mu.unlock(sch.io);
    defer {
        for ([_]*Slot{ slot_a, slot_b }) |sl| {
            endPrefillPass(&sch, sl);
            sch.complete(sl);
        }
        sch.deinitCleanupQueueForTest();
    }

    // Slot A restores E without checkout (shared_view = true on slot_a.cache).
    var off_a: usize = 0;
    const hit_a = try model.prefix_cache.?.lookupAndRestore(&slot_a.cache, &off_a, null, s, &prompt, false, 0, null);
    try testing.expectEqual(toks.len, hit_a.matched);
    try testing.expect(!hit_a.checked_out);
    slot_a.restored_entry = id_e;
    try testing.expect(slot_a.cache.entries[0].shared_view);

    // Slot B runs prefillRestore while Slot A still holds shared_view on E:
    // B MUST NOT check out E up front or via checkoutRestored!
    const host_b = sched_hooks.prefillHost(&sch);
    const sv_b = sched_hooks.slotPrefillView(slot_b);
    const sp_b = try SlotPrefill.of(&host_b, &sv_b);
    try testing.expectEqual(PrefillStep.done, try sp_b.restore(&host_b, &sv_b));
    try testing.expectEqual(@as(u32, toks.len), sp_b.hot_matched);
    try testing.expect(!sp_b.hot_checked_out);
    try testing.expect(model.prefix_cache.?.entries.items[0].checkout == null);
    {
        var live_shared: slot_admission.EntryIdSet = .{};
        defer live_shared.deinit(allocator);
        try live_shared.addLiveShared(allocator, &sch, @intFromPtr(&model), slot_b);
        try testing.expect(live_shared.contains(id_e));
        model.prefix_cache.?.setLastRestored(sp_b.restored);
        try testing.expect(!model.prefix_cache.?.checkoutRestored(@intFromPtr(slot_b), false, live_shared.items()));
    }

    // Even if Slot A is marked finished and queued in `cleanup_head` with shared_view still live,
    // addLiveShared still blocks checkout until A releases its shared views.
    slot_a.finished = true;
    {
        var live_shared: slot_admission.EntryIdSet = .{};
        defer live_shared.deinit(allocator);
        try live_shared.addLiveShared(allocator, &sch, @intFromPtr(&model), slot_b);
        try testing.expect(live_shared.contains(id_e));
    }
    releaseRequestState(slot_a, "test");
    try testing.expect(!slot_a.cache.hasSharedView());
    try testing.expectEqual(@as(u64, 0), slot_a.restored_entry);
    try testing.expect(!slot_a.restored_whole);
    {
        var live_shared: slot_admission.EntryIdSet = .{};
        defer live_shared.deinit(allocator);
        try live_shared.addLiveShared(allocator, &sch, @intFromPtr(&model), slot_b);
        try testing.expect(!live_shared.contains(id_e));
        model.prefix_cache.?.setLastRestored(sp_b.restored);
        try testing.expect(model.prefix_cache.?.checkoutRestored(@intFromPtr(slot_b), false, live_shared.items()));
        model.prefix_cache.?.releaseCheckout(@intFromPtr(slot_b), "test");
    }

    // Re-restore A so it shares E again, then clear shared_view via first write:
    // a fresh prefillRestore by B CAN now check out E up front.
    slot_a.finished = false;
    _ = try model.prefix_cache.?.lookupAndRestore(&slot_a.cache, &off_a, null, s, &prompt, false, 0, null);
    slot_a.restored_entry = id_e;
    try testing.expect(slot_a.cache.hasSharedView());
    try @import("prefix_cache_helpers_test.zig").testFillCache(&slot_a.cache, s, 1, 1);
    try testing.expect(!slot_a.cache.hasSharedView());
    sp_b.reset(&sv_b, &sched_hooks.prefill_hooks);
    try testing.expectEqual(PrefillStep.done, try sp_b.restore(&host_b, &sv_b));
    try testing.expect(sp_b.hot_checked_out);
    try testing.expect(model.prefix_cache.?.entries.items[0].checkout != null);
    model.prefix_cache.?.releaseCheckout(@intFromPtr(slot_b), "test");
}

test "turnFor: postPrefillTerminalWith, cullDecodingWith, failPrefill, and QSA-gap retry stay in Cooler turn beside a held Cooler scope" {
    try test_note.needArchs(&.{"qwen4"});
    if (comptime !@hasField(@import("arch/registry.zig").Tag, "qwen4")) return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    var xfm = @import("test_support.zig").testTrunk("");
    defer mlx.engine.forgetSlot(&xfm.cooler_budget);
    xfm.arch = .qwen4;
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.config.num_hidden_layers = 1;

    var led = @import("billing/ledger.zig").Ledger{};
    var cfg = ModelConfig{ .num_hidden_layers = 1, .static_ledger = &led };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = arch_handle.handleOf(&xfm);
    model.prefix_cache = null;
    model.vision_encoder = null;

    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const Hook = struct {
        var calls: usize = 0;
        var active: bool = false;

        fn reset() void {
            calls = 0;
            active = false;
        }

        fn commit(_: *Scheduler, _: *Slot) void {
            calls += 1;
            active = mlx.engine.isActive();
        }
    };

    const was_enabled = mlx.engine.enabled;
    defer @import("test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer arch_handle.engineHoldEnd();
    try testing.expect(mlx.engine.isActive());

    // Build Cooler-side slot caches under the held Cooler scope.
    const slot_term = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    const slot_cull = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    const slot_fail = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    const slot_retry = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    sch.pending.clearRetainingCapacity();
    defer {
        for ([_]*Slot{ slot_term, slot_cull, slot_fail, slot_retry }) |sl| {
            closePrefill(sl);
            sch.complete(sl);
        }
        while (sch.popCleanupLocked()) |sl| {
            const turn = arch_handle.turnFor(sl.model.handle, sl.model.config);
            defer turn.end();
            sl.deinit();
        }
    }

    for ([_]*Slot{ slot_term, slot_cull, slot_fail, slot_retry }) |sl| {
        try @import("prefix_cache_helpers_test.zig").testFillCache(&sl.cache, s, 1, 4);
        sl.cache.entries[0].shared_view = true;
    }
    const sp_retry = try slotPrefillOf(&sch, slot_retry);
    slot_term.cancelled.store(true, .release);
    slot_cull.cancelled.store(true, .release);
    try sch.decoding.append(allocator, slot_cull);

    // 1. postPrefillTerminalWith: commit callback and releaseNativeState stay in Cooler's turn.
    Hook.reset();
    try testing.expect(postPrefillTerminalWith(&sch, slot_term, Hook.commit));
    try testing.expectEqual(@as(usize, 1), Hook.calls);
    try testing.expect(Hook.active);
    try testing.expect(mlx.engine.isActive());

    // 2. cullDecodingWith: commit callback and releaseNativeState stay in Cooler's turn.
    Hook.reset();
    cullDecodingWith(&sch, Hook.commit);
    try testing.expectEqual(@as(usize, 1), Hook.calls);
    try testing.expect(Hook.active);
    try testing.expect(mlx.engine.isActive());

    // 3. failPrefill: releaseNativeState frees Cooler shared views inside Cooler's turn.
    failPrefill(slot_fail, error.OutOfMemory);
    try testing.expect(mlx.engine.isActive());

    // 4. QSA-gap retry: cache.truncate / resetTables / resetForRetry stay in Cooler's turn.
    const sv_retry = sched_hooks.slotPrefillView(slot_retry);
    sp_retry.retryQsaHistoryGap(&sv_retry, &sched_hooks.prefill_hooks);
    try testing.expect(mlx.engine.isActive());
}

test "QSA-gap retry clears restored_entry, restored_disk, sp.restored, and ring_cps.fork on the slot" {
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    var cfg = ModelConfig{ .num_hidden_layers = 1 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;

    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2, 3, 4 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    sch.pending.clearRetainingCapacity();
    defer {
        closePrefill(slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }

    try @import("prefix_cache_helpers_test.zig").testFillCache(&slot.cache, s, 1, 8);
    const host = sched_hooks.prefillHost(&sch);
    const sv = sched_hooks.slotPrefillView(slot);
    const sp = try SlotPrefill.of(&host, &sv);
    slot.restored_entry = 42;
    slot.restored_whole = true;
    slot.restored_disk = .{ .id = 7, .rows = 256 };
    slot.setRestoreTier(.hot);
    slot.cached_tokens = 256;
    slot.prefill_progress.processed.store(256, .monotonic);
    slot.prefill_progress.cache.store(256, .monotonic);
    sp.restored = .{ .entry_id = 42, .snapshot_gen = 3, .shared = 256, .disk_id = 7 };
    slot.ring_cps.fork = try slot.cache.snapshot();
    slot.ring_cps.armMarks(&slot.cache, &.{ 4, 8 });
    slot.cache.ring_marks = slot.ring_cps.markSlice();

    sp.retryQsaHistoryGap(&sv, &sched_hooks.prefill_hooks);

    try testing.expectEqual(@as(u64, 0), slot.restored_entry);
    try testing.expect(!slot.restored_whole);
    try testing.expect(slot.restored_disk == null);
    try testing.expect(slot.restoreTier() == null);
    try testing.expectEqual(@as(u32, 0), slot.cached_tokens);
    try testing.expectEqual(@as(u32, 0), slot.prefill_progress.processed.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), slot.prefill_progress.cache.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), sp.restored.entry_id);
    try testing.expectEqual(@as(usize, 0), sp.restored.shared);
    try testing.expect(sp.restored.disk_id == null);
    try testing.expect(slot.ring_cps.fork == null);
    try testing.expectEqual(@as(usize, 0), slot.ring_cps.n_marks);
    try testing.expectEqual(@as(usize, 0), slot.cache.ring_marks.len);
    try testing.expect(slot.skipPrefixCache());
    try testing.expect(sp.qsa_gap_retried);
}

test "decodeTickWith: time-fair cross-model selection, untouched skipped in_pass, isolated decode_ns, and work_epoch switches" {
    const allocator = testing.allocator;
    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var fast_model: LoadedModel = undefined;
    fast_model.config = &cfg;
    fast_model.handle = null;
    fast_model.prefix_cache = null;
    fast_model.vision_encoder = null;
    var slow_model: LoadedModel = undefined;
    slow_model.config = &cfg;
    slow_model.handle = null;
    slow_model.prefix_cache = null;
    slow_model.vision_encoder = null;

    var slots: [3]Slot = undefined;
    const models = [_]*LoadedModel{ &fast_model, &fast_model, &slow_model };
    for (&slots, models, 0..) |*slot, m, idx| {
        slot.* = Slot.initForTest(std.testing.io, allocator, m);
        slot.request_id = idx + 1;
        slot.state = .decoding;
    }
    for (&slots) |*slot| try sch.decoding.append(allocator, slot);

    const fast_ns: u64 = 35 * std.time.ns_per_ms;
    const slow_ns: u64 = 229 * std.time.ns_per_ms;

    const Ctx = struct {
        fast: *LoadedModel,
        slow: *LoadedModel,
        all: *[3]Slot,
        fast_ticks: u64 = 0,
        slow_ticks: u64 = 0,
        bad_in_pass: bool = false,
        mixed_models: bool = false,
        bad_count: bool = false,
        last_model: ?*LoadedModel = null,
    };
    var ctx: Ctx = .{ .fast = &fast_model, .slow = &slow_model, .all = &slots };
    const runner = struct {
        fn run(c: *Ctx, _: *Scheduler, batch: []*Slot) u64 {
            const picked = batch[0].model;
            c.last_model = picked;
            for (batch) |s| {
                if (s.model != picked) c.mixed_models = true;
                if (s.in_pass.load(.acquire) != 1) c.bad_in_pass = true;
            }
            for (c.all) |*s| {
                if (s.model != picked and s.in_pass.load(.acquire) != 0) c.bad_in_pass = true;
            }
            if (picked == c.fast) {
                if (batch.len != 2) c.bad_count = true;
                c.fast_ticks += 1;
                return fast_ns;
            } else {
                if (batch.len != 1) c.bad_count = true;
                c.slow_ticks += 1;
                return slow_ns;
            }
        }
    }.run;

    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(allocator);
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_decode_model: ?usize = null;

    var prev_model: ?*LoadedModel = null;
    for (0..80) |_| {
        const epoch_before = sch.work_epoch;
        try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &ctx, runner));
        const picked = ctx.last_model.?;
        if (prev_model != null and prev_model.? != picked) {
            try testing.expectEqual(epoch_before + 1, sch.work_epoch);
        } else {
            try testing.expectEqual(epoch_before, sch.work_epoch);
        }
        prev_model = picked;
        for (&slots) |*s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
    }

    try testing.expect(!ctx.bad_in_pass);
    try testing.expect(!ctx.mixed_models);
    try testing.expect(!ctx.bad_count);
    // 229 / 35 = 6.543 -> ~10-12 slow ticks, ~68-70 fast ticks (~50/50 wall share).
    try testing.expect(ctx.slow_ticks >= 9 and ctx.slow_ticks <= 13);
    try testing.expect(ctx.fast_ticks >= ctx.slow_ticks * 6 and ctx.fast_ticks <= ctx.slow_ticks * 7);
    // Each slot's decode_ns reflects ONLY its own model's ticks (zero cross-model timing pollution).
    try testing.expectEqual(ctx.fast_ticks * fast_ns, slots[0].decode_ns);
    try testing.expectEqual(ctx.fast_ticks * fast_ns, slots[1].decode_ns);
    try testing.expectEqual(ctx.slow_ticks * slow_ns, slots[2].decode_ns);
    const diff = if (slots[0].decode_ns >= slots[2].decode_ns) slots[0].decode_ns - slots[2].decode_ns else slots[2].decode_ns - slots[0].decode_ns;
    try testing.expect(diff <= slow_ns);

    // Single-model bypass: remove slow_model's slot (leaves only fast_model's 2 slots).
    _ = sch.decoding.pop();
    const epoch_solo0 = sch.work_epoch;
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &ctx, runner));
    try testing.expectEqual(@as(usize, 0), model_share.len);
    try testing.expectEqual(@as(usize, 2), active.items.len);
    if (prev_model.? == &fast_model) {
        try testing.expectEqual(epoch_solo0, sch.work_epoch);
    } else {
        try testing.expectEqual(epoch_solo0 + 1, sch.work_epoch);
    }
    const epoch_solo1 = sch.work_epoch;
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &ctx, runner));
    try testing.expectEqual(epoch_solo1, sch.work_epoch);
}

test "prefillUnitsLeft returns 1 in prefix_done and PrefillJob.step honors cancel before finish" {
    const allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;

    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);

    const slot = try sch.submit(.{ .model = &model, .prompt_ids = &.{ 1, 2, 3, 4 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 2 });
    sch.pending.clearRetainingCapacity();
    defer {
        closePrefill(slot);
        sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }

    const sp = try slotPrefillOf(&sch, slot);
    var j: prefill_job.PrefillJob = undefined;
    j.allocator = allocator;
    j.phase = .prefix_done;
    j.prompt_ids = slot.full_prompt;
    j.ids_i32 = &.{};
    j.prompt_owned = null;
    j.prediction_owned = &.{};
    j.packed_row = null;
    j.loop_end = 3;
    j.pos = 3;
    j.cur_chunk = 2;
    j.reprice_due = false;
    j.pending_widen = 0;
    j.ssm_cp_offset = 0;
    j.ssm_checkpoints = .empty;
    j.mtp_cache = null;
    j.options = .{ .cancel_flag = &slot.cancelled, .cancelled_checkpoint_sink = slot.cancelledPrefillSink() };
    sp.state = .{ .chunks = j };

    // A yielded prefill waiting on its `finish()` unit reports 1 unit left to pickPrefill.
    try testing.expectEqual(@as(u32, 1), prefillUnitsLeft(slot));
    // Uncancelled step in `.prefix_done` advances straight to `.done` without touching `pos`.
    try testing.expectEqual(prefill_job.PrefillJob.Step.done, try sp.activeJob().?.step(0));
    try testing.expectEqual(@as(usize, 3), sp.activeJob().?.pos);

    // If cancelled while yielded between last chunk and finish(), step() aborts with Cancelled
    // and salvages forwarded progress instead of running `finish()`.
    slot.cancelled.store(true, .release);
    try expectError(error.Cancelled, sp.activeJob().?.step(0));
    try testing.expectEqual(@as(usize, 3), slot.cancelledPrefillSalvage().?.forwarded);
}

test "decodeTickWith: interleaved prefill preserves per-model DecodeShare baselines and >MAX_DECODE_MODELS falls back unpartitioned" {
    const allocator = testing.allocator;
    const ms = std.time.ns_per_ms;
    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var fast_model: LoadedModel = undefined;
    fast_model.config = &cfg;
    fast_model.handle = null;
    fast_model.prefix_cache = null;
    fast_model.vision_encoder = null;
    var slow_model: LoadedModel = undefined;
    slow_model.config = &cfg;
    slow_model.handle = null;
    slow_model.prefix_cache = null;
    slow_model.vision_encoder = null;

    var fast_slot = Slot.initForTest(std.testing.io, allocator, &fast_model);
    var slow_slot = Slot.initForTest(std.testing.io, allocator, &slow_model);
    for ([_]*Slot{ &fast_slot, &slow_slot }, 0..) |slot, idx| {
        slot.request_id = idx + 1;
        slot.state = .decoding;
    }
    var prefill_slot = Slot.initForTest(std.testing.io, allocator, &fast_model);
    const sp = try slotPrefillOf(&sch, &prefill_slot);
    defer {
        allocator.destroy(sp);
        prefill_slot.setPrefillDriver(null);
    }

    try sch.decoding.append(allocator, &fast_slot);
    try sch.decoding.append(allocator, &slow_slot);

    const fast_ns: u64 = 35 * ms;
    const slow_ns: u64 = 229 * ms;
    const RunCtx = struct {
        fast: *LoadedModel,
        extra_tail_ns: u64 = 0,
        last: ?*LoadedModel = null,
    };
    var rctx: RunCtx = .{ .fast = &fast_model };
    const runner = struct {
        fn run(c: *RunCtx, _: *Scheduler, batch: []*Slot) u64 {
            c.last = batch[0].model;
            const base: u64 = if (batch[0].model == c.fast) fast_ns else slow_ns;
            const tail = c.extra_tail_ns;
            c.extra_tail_ns = 0;
            return base + tail;
        }
    }.run;

    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(allocator);
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_decode_model: ?usize = null;

    // 1. Clean tick on fast_model (35ms): sets fast's baseline = 35ms, model_share charges fast 35ms (so slow runs next!).
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &rctx, runner));
    try testing.expectEqual(&fast_model, rctx.last.?);
    try testing.expectEqual(fast_ns, fast_slot.decode_ns);

    // 2. Interleaved prefill (100ms) followed by first post-prefill decode tick on slow_model (229ms, 0 tail):
    //    MUST NOT clamp slow_model to 2 * 35ms = 70ms!
    share.prefillRan(100 * ms);
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, &prefill_slot, &rctx, runner));
    try testing.expectEqual(&slow_model, rctx.last.?);
    try testing.expectEqual(slow_ns, slow_slot.decode_ns);
    try testing.expectEqual(@as(u64, 0), sp.ns);
    try testing.expectEqual(slow_ns, sp.hosted_ns);
    try testing.expectEqual(100 * ms, share.unit_ns);

    // Advance fast ticks until slow runs a second clean tick (establishing slow's 229ms baseline), then leave fast behind slow.
    share.ticks = null;
    while (true) {
        try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &rctx, runner));
        if (rctx.last.? == &slow_model) break;
    }
    // Slow just ran (229ms ahead of fast), so next pick is fast_model!
    const fast_before = fast_slot.decode_ns;
    const sp_ns_before = sp.ns;
    share.prefillRan(100 * ms);
    rctx.extra_tail_ns = 200 * ms; // 200ms prefill GPU tail lands on fast_model's 35ms tick (total 235ms)
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, &prefill_slot, &rctx, runner));
    try testing.expectEqual(&fast_model, rctx.last.?);
    // Split against fast_model's 35ms baseline: own = 70ms, unit tail = 165ms (NOT hidden by slow's 229ms baseline!).
    try testing.expectEqual(fast_before + 70 * ms, fast_slot.decode_ns);
    try testing.expectEqual(sp_ns_before + 165 * ms, sp.ns);
    try testing.expectEqual((100 + 165) * ms, share.unit_ns);

    // 3. >MAX_DECODE_MODELS (17 distinct active models) falls back to an unpartitioned tick so model #17 never starves.
    sch.decoding.clearRetainingCapacity();
    const many_models = try allocator.alloc(LoadedModel, sched_policy.MAX_DECODE_MODELS + 1);
    defer allocator.free(many_models);
    const many_slots = try allocator.alloc(Slot, sched_policy.MAX_DECODE_MODELS + 1);
    defer allocator.free(many_slots);
    for (many_models, many_slots, 0..) |*m, *slot, idx| {
        m.* = undefined;
        m.config = &cfg;
        m.handle = null;
        m.prefix_cache = null;
        m.vision_encoder = null;
        slot.* = Slot.initForTest(std.testing.io, allocator, m);
        slot.request_id = 100 + idx;
        slot.state = .decoding;
        try sch.decoding.append(allocator, slot);
    }
    var seen_len: usize = 0;
    const count_runner = struct {
        fn run(out_len: *usize, _: *Scheduler, batch: []*Slot) u64 {
            out_len.* = batch.len;
            return 10 * ms;
        }
    }.run;
    try testing.expect(decodeTickWith(&sch, &active, &share, &model_share, &last_decode_model, null, &seen_len, count_runner));
    try testing.expectEqual(sched_policy.MAX_DECODE_MODELS + 1, seen_len);
    try testing.expectEqual(@as(usize, 0), model_share.len);
    try testing.expectEqual(10 * ms, many_slots[sched_policy.MAX_DECODE_MODELS].decode_ns);
}

test "drainSlots handles more than 16 distinct model configs without OOB or UAF on overflow OOM" {
    const allocator = testing.allocator;
    const n_models = 20;
    const cfgs = try allocator.alloc(ModelConfig, n_models);
    defer allocator.free(cfgs);
    @memset(cfgs, .{ .num_hidden_layers = 0 });
    const models = try allocator.alloc(LoadedModel, n_models);
    defer allocator.free(models);
    @memset(models, testSlotModel().*);

    var sch = submitTestScheduler(allocator, n_models);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    for (models, cfgs, 0..) |*m, *cfg, i| {
        // Exercise duplicate config deduplication alongside >16 distinct configs.
        m.config = if (i == 17) &cfgs[0] else cfg;
        m.vision_encoder = null;
    }

    var drained: [n_models]*Slot = undefined;
    for (models, &drained) |*m, *out| {
        const slot = try sch.submit(.{ .model = m, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        _ = sch.pending.orderedRemove(0);
        sch.complete(slot);
        out.* = slot;
    }
    for (drained) |expected| try testing.expectEqual(expected, sch.popCleanupLocked().?);
    try testing.expect(sch.cleanup_head == null and sch.cleanup_tail == null);
    drainSlots(&sch, &drained);

    // OOM on extra.append after the 16-entry stack buffer fills: must not UAF freed slots or leak.
    for (models, &drained) |*m, *out| {
        const slot = try sch.submit(.{ .model = m, .prompt_ids = &.{ 1, 2 }, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 1 });
        _ = sch.pending.orderedRemove(0);
        sch.complete(slot);
        out.* = slot;
    }
    for (drained) |expected| try testing.expectEqual(expected, sch.popCleanupLocked().?);
    try testing.expect(sch.cleanup_head == null and sch.cleanup_tail == null);
    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 0 });
    sch.allocator = failing.allocator();
    defer sch.allocator = allocator;
    drainSlots(&sch, &drained);
    try testing.expect(failing.has_induced_failure);
}

test "hosted narrow tick: eligibility, cross-model isolation, deferred finishSlot, and ModelDecodeShare credit" {
    const allocator = testing.allocator;
    const ms = std.time.ns_per_ms;

    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);

    var cfg: ModelConfig = .{ .model_type = "qwen3" };
    var t_host = testTrunk("qwen3");
    t_host.expert_stream = null;
    var t_other = testTrunk("qwen3");
    t_other.expert_stream = null;

    var host_model: LoadedModel = undefined;
    host_model.config = &cfg;
    host_model.handle = arch_handle.fixtureHandle(&t_host);
    host_model.prefix_cache = null;
    host_model.vision_encoder = null;

    var other_model: LoadedModel = undefined;
    other_model.config = &cfg;
    other_model.handle = arch_handle.fixtureHandle(&t_other);
    other_model.prefix_cache = null;
    other_model.vision_encoder = null;

    var host_slot = Slot.initForTest(std.testing.io, allocator, &host_model);
    host_slot.request_id = 1;
    host_slot.state = .decoding;

    var other_slot = Slot.initForTest(std.testing.io, allocator, &other_model);
    other_slot.request_id = 2;
    other_slot.state = .decoding;

    var vision_slot = Slot.initForTest(std.testing.io, allocator, &other_model);
    vision_slot.request_id = 3;
    vision_slot.state = .decoding;
    vision_slot.ctx.vision_embeddings = .{ .ctx = @ptrFromInt(0x100) };

    const host_id = @intFromPtr(&host_model);
    const other_id = @intFromPtr(&other_model);

    // 1. Eligibility rules: excludes host_model itself and slots with vision_embeddings.
    try testing.expect(!isHostedSlotEligible(&host_slot, host_id));
    try testing.expect(isHostedSlotEligible(&other_slot, host_id));
    try testing.expect(!isHostedSlotEligible(&vision_slot, host_id));

    try sch.decoding.append(allocator, &host_slot);
    try testing.expect(!hasReadyHostedSlot(&sch, host_id));
    try sch.decoding.append(allocator, &vision_slot);
    try testing.expect(!hasReadyHostedSlot(&sch, host_id));
    try sch.decoding.append(allocator, &other_slot);
    try testing.expect(hasReadyHostedSlot(&sch, host_id));

    // 2. Seed ModelDecodeShare with both models; hosted tick must run ONLY other_slot, bump work_epoch,
    //    credit other_slot.decode_ns and model_share, leave host_slot untouched, and defer finishSlot cleanly.
    var model_share: sched_policy.ModelDecodeShare = .{};
    _ = model_share.pick(&.{ host_id, other_id });
    model_share.record(host_id, 40 * ms);
    const epoch_before = sch.work_epoch;

    const Ctx = struct {
        ran_count: usize = 0,
        saw_only_other: bool = true,
        host_in_pass_zero: bool = true,
        other_slot_ptr: *Slot,
        host_slot_ptr: *Slot,
    };
    var rctx: Ctx = .{ .other_slot_ptr = &other_slot, .host_slot_ptr = &host_slot };
    const runner = struct {
        fn run(c: *Ctx, s: *Scheduler, batch: []*Slot) u64 {
            c.ran_count += 1;
            if (batch.len != 1 or batch[0] != c.other_slot_ptr) c.saw_only_other = false;
            if (c.host_slot_ptr.in_pass.load(.acquire) != 0) c.host_in_pass_zero = false;
            // Simulate finishSlot during a hosted tick: must defer instead of touching native state / cache.
            const was = s.in_hosted_tick;
            s.in_hosted_tick = true;
            defer s.in_hosted_tick = was;
            slot_outcome.finishSlot(s, batch[0], "stop");
            return 25 * ms;
        }
    }.run;

    const got_ns = runHostedNarrowTickWith(&sch, &model_share, host_id, &rctx, runner);
    try testing.expectEqual(@as(?u64, 25 * ms), got_ns);
    try testing.expectEqual(@as(usize, 1), rctx.ran_count);
    try testing.expect(rctx.saw_only_other);
    try testing.expect(rctx.host_in_pass_zero);
    try testing.expect(sch.work_epoch > epoch_before);
    try testing.expectEqual(@as(u64, 0), host_slot.decode_ns);
    try testing.expectEqual(25 * ms, other_slot.decode_ns);
    try testing.expectEqual(@as(u64, 1), sch.hosted_ticks_total);
    try testing.expectEqual(25 * ms, sch.hosted_ns_total);
    // Deferred finish stopped other_slot from joining further hosted ticks without marking finished yet!
    try testing.expect(!other_slot.finished);
    try testing.expectEqualStrings("stop", other_slot.deferredFinish().?.reason);
    try testing.expect(!other_slot.joinsTick());
    try testing.expect(!hasReadyHostedSlot(&sch, host_id));
    // ModelDecodeShare retained host_id and credited other_id with 25ms (host=15ms, other=0ms after rebase).
    try testing.expectEqual(@as(usize, 2), model_share.len);
    try testing.expectEqual(@as(u32, 0), other_slot.in_pass.load(.acquire));

    // 3. Top-level cullDecodingWith drains deferredFinish via finishSlot.
    cullDecodingWith(&sch, struct {
        fn noop(_: *Scheduler, _: *Slot) void {}
    }.noop);
    try testing.expect(other_slot.finished);
    try testing.expectEqualStrings("stop", other_slot.finish_reason);
    try testing.expect(!other_slot.hasDeferredFinish());
}

test "decodeTickWithHosted: overlapped hosted_ns has 0 overshoot while overshooting hosted_ns subtracts only overshoot from host accounting" {
    const allocator = testing.allocator;
    const ms = std.time.ns_per_ms;

    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);

    var cfg: ModelConfig = .{ .model_type = "qwen3" };
    var t_host = testTrunk("qwen3");
    t_host.expert_stream = null;
    var t_other = testTrunk("qwen3");
    t_other.expert_stream = null;

    var host_model: LoadedModel = undefined;
    host_model.config = &cfg;
    host_model.handle = arch_handle.fixtureHandle(&t_host);
    host_model.prefix_cache = null;
    host_model.vision_encoder = null;

    var other_model: LoadedModel = undefined;
    other_model.config = &cfg;
    other_model.handle = arch_handle.fixtureHandle(&t_other);
    other_model.prefix_cache = null;
    other_model.vision_encoder = null;

    var host_slot = Slot.initForTest(std.testing.io, allocator, &host_model);
    host_slot.request_id = 10;
    host_slot.state = .decoding;

    var other_slot = Slot.initForTest(std.testing.io, allocator, &other_model);
    other_slot.request_id = 20;
    other_slot.state = .decoding;

    try sch.decoding.append(allocator, &host_slot);
    try sch.decoding.append(allocator, &other_slot);

    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(allocator);
    var share: sched_policy.DecodeShare = .{};
    var model_share: sched_policy.ModelDecodeShare = .{};
    var last_decode_model: ?usize = null;

    var fill_ctx: FillWaitCtx = .{
        .sch = &sch,
        .model_share = &model_share,
    };

    const host_id = @intFromPtr(&host_model);
    const other_id = @intFromPtr(&other_model);
    const Ctx = struct {
        fill_ctx: *FillWaitCtx,
        model_share: *sched_policy.ModelDecodeShare,
        host_id: usize,
        overshoot_ns: u64,
        ran_model: usize = 0,
    };
    const runner = struct {
        fn run(c: *Ctx, s: *Scheduler, batch: []*Slot) u64 {
            c.ran_model = @intFromPtr(batch[0].model);
            // Simulate 3 hosted ticks of 50ms each (= 150ms) inside host_model's 220ms decode tick.
            for (0..3) |_| {
                const h_ns = runHostedNarrowTickWith(s, c.model_share, c.host_id, {}, struct {
                    fn hosted(_: void, _: *Scheduler, _: []*Slot) u64 {
                        return 50 * ms;
                    }
                }.hosted).?;
                c.fill_ctx.hosted_ns +|= h_ns;
                c.fill_ctx.hosted_ticks += 1;
            }
            if (c.overshoot_ns > 0) FillWaitCtx.noteOvershoot(c.fill_ctx, c.overshoot_ns);
            return 220 * ms;
        }
    }.run;

    // 1. Overlapped case (`hosted_ns <= fill_ns`, 0 overshoot): host keeps full 220ms (NO double-subtraction!).
    var rctx_overlap: Ctx = .{ .fill_ctx = &fill_ctx, .model_share = &model_share, .host_id = host_id, .overshoot_ns = 0 };
    try testing.expect(decodeTickWithHosted(&sch, &active, &share, &model_share, &last_decode_model, null, &fill_ctx, &rctx_overlap, runner));
    try testing.expectEqual(host_id, rctx_overlap.ran_model);
    try testing.expectEqual(220 * ms, host_slot.decode_ns);
    try testing.expectEqual(150 * ms, other_slot.decode_ns);
    // ModelDecodeShare: host=220ms, other=150ms -> other is behind by 70ms -> picked next!
    try testing.expectEqual(@as(?usize, other_id), model_share.pick(&.{ host_id, other_id }));
    // DecodeShare recorded host's true 220ms clean baseline (not falsely shrunk to 70ms).
    share.prefillRan(100 * ms);
    try testing.expectEqual(@as(u64, 0), share.decodeRanFor(host_id, 220 * ms));

    // 2. Overshot case (`hosted_ns > fill_ns`, 150ms hosted with 100ms overshoot past SSD read):
    //    host gets 220ms - 100ms = 120ms; hosted slot gets full 150ms.
    host_slot.decode_ns = 0;
    other_slot.decode_ns = 0;
    share = .{};
    model_share = .{};
    last_decode_model = null;
    var rctx_over: Ctx = .{ .fill_ctx = &fill_ctx, .model_share = &model_share, .host_id = host_id, .overshoot_ns = 100 * ms };
    try testing.expect(decodeTickWithHosted(&sch, &active, &share, &model_share, &last_decode_model, null, &fill_ctx, &rctx_over, runner));
    try testing.expectEqual(host_id, rctx_over.ran_model);
    try testing.expectEqual(120 * ms, host_slot.decode_ns);
    try testing.expectEqual(150 * ms, other_slot.decode_ns);
    // ModelDecodeShare: other=150ms, host=120ms -> host is 30ms behind -> picked next!
    try testing.expectEqual(@as(?usize, host_id), model_share.pick(&.{ host_id, other_id }));
    // DecodeShare recorded host's clean baseline as 120ms -> 2 * 120ms = 240ms cap -> 300ms tick yields 60ms tail!
    share.prefillRan(100 * ms);
    try testing.expectEqual(60 * ms, share.decodeRanFor(host_id, 300 * ms));
}

test "hosted finishSlot preserves MLX error latch for sibling slots and cleanupSlot applies deferred_finish_error before cancel commit" {
    const allocator = testing.allocator;
    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);

    var cfg: ModelConfig = .{ .model_type = "qwen3" };
    var t_mod = testTrunk("qwen3");
    var m: LoadedModel = undefined;
    m.config = &cfg;
    m.handle = arch_handle.fixtureHandle(&t_mod);
    m.prefix_cache = null;
    m.vision_encoder = null;

    // 1. Hosted finishSlot peeks the global MLX error latch WITHOUT clearing it, so sibling slots still see the
    //    latched error at `mlx.checkLatch()` / `failTick`.
    var s0 = Slot.initForTest(std.testing.io, allocator, &m);
    defer if (s0.error_code) |e| allocator.free(e);
    s0.request_id = 1;
    s0.state = .decoding;
    var s1 = Slot.initForTest(std.testing.io, allocator, &m);
    defer if (s1.error_code) |e| allocator.free(e);
    s1.request_id = 2;
    s1.state = .decoding;

    const had_err = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_err);
    mlx.latchError("[test] simulated metal error during hosted tick");
    try testing.expect(mlx.errorPending());

    {
        const was_hosted = sch.in_hosted_tick;
        sch.in_hosted_tick = true;
        defer sch.in_hosted_tick = was_hosted;
        slot_outcome.finishSlot(&sch, &s0, "stop");
        // Latch MUST remain pending so sibling `s1` and `runHostedNarrowTick`'s `mlx.checkLatch()` still fail!
        try testing.expect(mlx.errorPending());
        try testing.expectEqualStrings("stop", s0.deferredFinish().?.reason);
        try testing.expect(s0.deferredFinish().?.error_name != null);
    }
    var batch = [_]*Slot{ &s0, &s1 };
    mlx.checkLatch() catch |err| failTick(&batch, err, "[hosted-test]");
    mlx.dropLatchedErrorUnless(had_err);
    try testing.expect(!mlx.errorPending());
    try testing.expect(s0.error_code != null);
    try testing.expect(s1.error_code != null);

    // 2. Cancel race before `cullDecodingWith`: cleanupSlot must preserve deferred error and mark the
    //    slot errored BEFORE checking `s.error_code == null` so corrupted KV is never committed.
    var s_race = Slot.initForTest(std.testing.io, allocator, &m);
    defer if (s_race.error_code) |e| allocator.free(e);
    s_race.request_id = 3;
    s_race.state = .decoding;
    s_race.cancelled.store(true, .release);
    s_race.deferFinish("stop", "TensorError");
    try testing.expect(s_race.error_code == null);

    cleanupSlot(&sch, &s_race);
    try testing.expectEqualStrings("TensorError", s_race.error_code.?);
    try testing.expect(!s_race.hasDeferredFinish());
    try testing.expect(!s_race.prefix_committed);
    try testing.expect(!s_race.finished);
}

test "loopGuardTick defers thinkBoundTick and closeThoughtOnLoop during hosted ticks without firing commitForcedTokens" {
    const allocator = testing.allocator;
    var sch = Scheduler.initForTest(std.testing.io, allocator);
    defer sch.decoding.deinit(allocator);

    var cfg: ModelConfig = .{ .model_type = "qwen3" };
    var t_mod = testTrunk("qwen3");
    var m: LoadedModel = undefined;
    m.config = &cfg;
    m.handle = arch_handle.fixtureHandle(&t_mod);
    m.prefix_cache = null;
    m.vision_encoder = null;

    var slot = Slot.initForTest(std.testing.io, allocator, &m);
    slot.request_id = 42;
    slot.state = .decoding;

    const forced = [_]u32{ 99, 100 };
    var tb: decode_constraints.ThinkBound = .{
        .budget = 4,
        .opener_id = 10,
        .closer_id = 100,
        .forced = &forced,
        .in_think = true,
    };

    var gen: Generator = undefined;
    gen.generated_ids = .empty;
    gen.loop_guard = .{};
    gen.loop_guard_start = 0;
    gen.completion_tokens = 4;
    gen.max_tokens = 64;
    gen.think_closed_by_loop = false;
    gen.sampling = .{ .think_bound = &tb };
    slot.legacy_gen = gen;
    defer {
        slot.legacy_gen.?.generated_ids.deinit(allocator);
        slot.legacy_gen = null;
    }
    try slot.legacy_gen.?.generated_ids.appendSlice(allocator, &.{ 1, 2, 3, 4 });

    // `isHostedSlotEligible` sees `tb.wouldBeDue` and refuses before even entering a hosted tick.
    try testing.expect(!isHostedSlotEligible(&slot, 0x9999));

    // Direct `loopGuardTick` while `in_hosted_tick` defers without firing `tb` or calling `commitForcedTokens`!
    sch.in_hosted_tick = true;
    try testing.expect(try loopGuardTick(&sch, &slot, &slot.legacy_gen.?));
    sch.in_hosted_tick = false;
    try testing.expect(!tb.fired);
    try testing.expect(slot.hostedNeedsToplevel());
    try testing.expect(!slot.finished);
    try testing.expect(!slot.hasDeferredFinish());

    // Repetition loop inside an open think block during a hosted tick also defers without cutting or calling commitForcedTokens.
    tb.budget = 1000;
    tb.cursor = 0;
    tb.count = 0;
    tb.fired = false;
    slot.setHostedNeedsToplevel(false);
    slot.legacy_gen.?.generated_ids.clearRetainingCapacity();
    for (0..50) |_| try slot.legacy_gen.?.generated_ids.appendSlice(allocator, &.{ 7, 8, 9 });
    slot.legacy_gen.?.completion_tokens = @intCast(slot.legacy_gen.?.generated_ids.items.len);
    slot.legacy_gen.?.max_tokens = 512;
    slot.legacy_gen.?.loop_guard = .{};

    sch.in_hosted_tick = true;
    try testing.expect(try loopGuardTick(&sch, &slot, &slot.legacy_gen.?));
    sch.in_hosted_tick = false;
    try testing.expect(!tb.fired);
    try testing.expect(!slot.legacy_gen.?.think_closed_by_loop);
    try testing.expect(slot.hostedNeedsToplevel());
    try testing.expect(!slot.hasDeferredFinish());
    try testing.expect(!isHostedSlotEligible(&slot, 0x9999));
}

test "allowsHostedNarrow rejects Cooler loads without plans and rejects drafter diag or oversized copy rows" {
    const allocator = testing.allocator;
    const registry = @import("arch/registry.zig");

    if (comptime @hasField(registry.Tag, "qwen4")) {
        var cfg: ModelConfig = .{ .model_type = "qwen4_exp" };
        var trunk_q = testTrunk("qwen4_exp");
        trunk_q.config = cfg;
        trunk_q.s = mlx.engine.stream();
        trunk_q.arch_state.ensure(.qwen4, registry.Mod(.qwen4).State).plans = null;
        var m: LoadedModel = undefined;
        m.config = &cfg;
        m.handle = arch_handle.fixtureHandle(&trunk_q);
        m.prefix_cache = null;
        m.vision_encoder = null;
        var s = Slot.initForTest(std.testing.io, allocator, &m);
        s.state = .decoding;
        try testing.expect(!sched.allowsHostedNarrow(&s));
    }
    if (comptime @hasField(registry.Tag, "dsv41")) {
        const dsv41_model = @import("dsv41/dsv41_model.zig");
        const dsv41_plan = @import("dsv41/dsv41_plan.zig");
        const core = @import("tensor/core.zig");
        var cfg: ModelConfig = .{ .model_type = "deepseek_v41" };
        var trunk_d = testTrunk("deepseek_v41");
        trunk_d.config = cfg;
        trunk_d.s = mlx.engine.stream();
        var dm: dsv41_model.Model = undefined;
        dm.plans = null;
        dm.dspark = null;
        dm.serves_rows = false;
        dm.joined_rows_cap = 0;
        dm.logits_rows = 8;
        dm.cfg = .{ .dspark = .{ .block = 3 } };
        trunk_d.arch_state.ensure(.dsv41, registry.Mod(.dsv41).State).model = &dm;
        var m: LoadedModel = undefined;
        m.config = &cfg;
        m.handle = arch_handle.fixtureHandle(&trunk_d);
        m.prefix_cache = null;
        m.vision_encoder = null;
        var s = Slot.initForTest(std.testing.io, allocator, &m);
        s.state = .decoding;
        // plans == null on Cooler load -> refused!
        try testing.expect(!sched.allowsHostedNarrow(&s));

        var fake_na: core.NarrowArena = undefined;
        var fake_plans: dsv41_plan.Plans = .{ .gpa = allocator, .reach = 1, .joined = dm.servedJoinedRows() };
        fake_plans.sample.planned = true;
        fake_plans.host.narrow_arena = &fake_na;
        dm.plans = &fake_plans;
        const fake_dspark: @TypeOf(dm.dspark.?) = undefined;
        dm.dspark = fake_dspark;
        var g: Generator = undefined;
        g.drafter_on = true;
        g.drafter_diag = .off;
        g.drafter_copy_rows = null;
        s.legacy_gen = g;
        defer s.legacy_gen = null;
        const vmax = dsv41_plan.groupVerifyMax(&dm);
        try testing.expect(sched.allowsHostedNarrow(&s));
        s.legacy_gen.?.drafter_diag = .{ .rows = 12 };
        try testing.expect(!sched.allowsHostedNarrow(&s));
        s.legacy_gen.?.drafter_diag = .off;
        s.legacy_gen.?.drafter_copy_rows = vmax + 1;
        try testing.expect(!sched.allowsHostedNarrow(&s));
        s.legacy_gen.?.drafter_copy_rows = vmax;
        try testing.expect(sched.allowsHostedNarrow(&s));
    }
}

test "complete queues FIFO without allocating under FailingAllocator and never runs deinit off the inference thread" {
    const allocator = testing.allocator;
    const Probe = struct {
        var inference_id: std.Thread.Id = undefined;
        var frees: usize = 0;
        var off_thread_frees: usize = 0;
        fn free(_: mlx.mlx_array) void {
            frees += 1;
            if (std.Thread.getCurrentId() != inference_id) off_thread_frees += 1;
        }
        fn completeAll(sch: *Scheduler, slots: []const *Slot) void {
            for (slots) |s| sch.complete(s);
        }
    };
    Probe.inference_id = std.Thread.getCurrentId();
    Probe.frees = 0;
    Probe.off_thread_frees = 0;
    vision_queue.setSlotVisionFreeTestHook(Probe.free);
    defer vision_queue.setSlotVisionFreeTestHook(null);

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.prefix_cache = null;
    model.vision_encoder = null;

    var sch = submitTestScheduler(allocator, 4);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.prefilling.deinit(allocator);

    var slots: [3]*Slot = undefined;
    {
        var built: usize = 0;
        errdefer for (slots[0..built]) |s| s.deinit();
        for (&slots, 1..) |*out, rid| {
            const slot = try sched_hooks.initSlot(&sch, .{
                .model = &model,
                .prompt_ids = &.{1},
                .sampling = .{},
                .eos_token_ids = &.{},
                .max_tokens = 1,
                .vision_embeddings = .{ .ctx = @ptrFromInt(1) },
            });
            slot.request_id = rid;
            out.* = slot;
            built += 1;
            try sch.decoding.append(allocator, slot);
        }
    }

    // Arm FailingAllocator with zero spare budget BEFORE complete() runs on a connection thread.
    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 0 });
    sch.allocator = failing.allocator();
    defer sch.allocator = allocator;

    const conn = try std.Thread.spawn(.{}, Probe.completeAll, .{ &sch, &slots });
    conn.join();

    try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
    try testing.expectEqual(@as(usize, 0), Probe.frees);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);

    // Inference thread drains in strict FIFO order (1, 2, 3) with queue settled afterward.
    sch.allocator = allocator;
    var batch: [16]*Slot = undefined;
    const take = takeTeardownLocked(&sch, &batch);
    try testing.expectEqual(@as(usize, 3), take.cleanup_n);
    try testing.expectEqual(@as(u64, 1), batch[0].request_id);
    try testing.expectEqual(@as(u64, 2), batch[1].request_id);
    try testing.expectEqual(@as(u64, 3), batch[2].request_id);
    drainSlots(&sch, batch[0..take.cleanup_n]);
    try testing.expectEqual(@as(usize, 3), Probe.frees);
    try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
}

test "waitPassesOut wakes promptly via pass_cond without 1 ms polling and never loses a concurrent wakeup" {
    const io = testing.io;
    const allocator = testing.allocator;
    var sch = Scheduler.initForTest(io, allocator);
    var slot = Slot.initForTest(io, allocator, testSlotModel());
    slot.cancelled = .init(true);

    const Worker = struct {
        sch: *Scheduler,
        slot: *Slot,
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        round: u32 = 0,
        wait_for_register: bool = false,
        stop: bool = false,

        fn run(self: *@This()) void {
            var seen: u32 = 0;
            while (true) {
                var wait_reg = false;
                {
                    self.mu.lockUncancelable(self.sch.io);
                    defer self.mu.unlock(self.sch.io);
                    while (self.round == seen and !self.stop) {
                        self.cond.waitUncancelable(self.sch.io, &self.mu);
                    }
                    if (self.stop) return;
                    seen = self.round;
                    wait_reg = self.wait_for_register;
                }
                if (wait_reg) {
                    var waiting: @import("test_wait.zig").Bounded = .{ .what = "waiter to register in pass_waiters" };
                    while (self.sch.pass_waiters.load(.acquire) == 0) {
                        waiting.tick() catch return;
                    }
                }
                self.sch.leavePass(self.slot);
            }
        }
    };

    var worker: Worker = .{ .sch = &sch, .slot = &slot };
    const t = try std.Thread.spawn(.{}, Worker.run, .{&worker});
    defer {
        worker.mu.lockUncancelable(io);
        worker.stop = true;
        worker.cond.broadcast(io);
        worker.mu.unlock(io);
        t.join();
    }

    // 1. Prompt wakeup: 500 forced condvar wakeups would take >= 500 ms with 1 ms polling.
    const prompt_rounds: u32 = 500;
    var sw = io_util.Stopwatch.init(io);
    var round: u32 = 0;
    while (round < prompt_rounds) : (round += 1) {
        slot.in_pass.store(1, .release);
        worker.mu.lockUncancelable(io);
        worker.wait_for_register = true;
        worker.round += 1;
        worker.cond.signal(io);
        worker.mu.unlock(io);
        sch.quiesce(&slot);
    }
    const elapsed_ns = sw.read();
    try testing.expect(elapsed_ns < 250 * std.time.ns_per_ms);

    // 2. Dekker race stress: 4000 unguarded concurrent leavePass vs waitPassesOut rounds.
    var r: u32 = 0;
    while (r < 4000) : (r += 1) {
        slot.in_pass.store(1, .release);
        worker.mu.lockUncancelable(io);
        worker.wait_for_register = false;
        worker.round += 1;
        worker.cond.signal(io);
        worker.mu.unlock(io);
        sch.quiesce(&slot);
    }
    try testing.expectEqual(@as(u32, 0), sch.pass_waiters.load(.acquire));

    // 3. endPrefillPass also wakes a blocked waiter on pass_cond.
    var prefill_slot = Slot.initForTest(io, allocator, testSlotModel());
    prefill_slot.cancelled = .init(true);
    defer sch.prefilling.deinit(allocator);
    try sch.prefilling.ensureUnusedCapacity(allocator, 1);
    sch.queue_mu.lockUncancelable(io);
    _ = admitForPrefillLocked(&sch, &prefill_slot);
    sch.queue_mu.unlock(io);

    const end_thread = try std.Thread.spawn(.{}, struct {
        fn run(s: *Scheduler, sl: *Slot) void {
            var waiting: @import("test_wait.zig").Bounded = .{ .what = "quiesce to wait on prefill in_pass" };
            while (s.pass_waiters.load(.acquire) == 0) waiting.tick() catch return;
            endPrefillPass(s, sl);
        }
    }.run, .{ &sch, &prefill_slot });
    sch.quiesce(&prefill_slot);
    end_thread.join();
    try testing.expectEqual(@as(u32, 0), prefill_slot.in_pass.load(.acquire));
    try testing.expectEqual(@as(u32, 0), sch.pass_waiters.load(.acquire));
}

test "two schedulers hold distinct Services and test seams without cross-talk" {
    const Probes = struct {
        var hits_a: u32 = 0;
        var hits_b: u32 = 0;

        fn fitsTrue(
            _: *const model_mod.ModelConfig,
            _: usize,
            _: u32,
            _: trunk.KVQuantConfig,
            _: bool,
            _: u64,
            _: u64,
            _: bool,
            _: bool,
            _: CheckpointPlan,
        ) bool {
            return true;
        }

        fn fitsFalse(
            _: *const model_mod.ModelConfig,
            _: usize,
            _: u32,
            _: trunk.KVQuantConfig,
            _: bool,
            _: u64,
            _: u64,
            _: bool,
            _: bool,
            _: CheckpointPlan,
        ) bool {
            return false;
        }

        fn noteA() void {
            hits_a += 1;
        }

        fn noteB() void {
            hits_b += 1;
        }
    };

    Probes.hits_a = 0;
    Probes.hits_b = 0;
    var shutdown_a = std.atomic.Value(bool).init(false);
    var shutdown_b = std.atomic.Value(bool).init(true);

    var sch_a = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var sch_b = Scheduler.initForTest(std.testing.io, std.testing.allocator);

    try testing.expect(sch_a.services.admission.fits == null);
    try testing.expect(sch_b.services.admission.fits == null);
    try testing.expect(sch_a.services.shutdown_flag == null);
    try testing.expect(sch_b.services.shutdown_flag == null);

    sch_a.services = .{
        .admission = .{ .fits = services_mod.AdmissionHooks.wrapFits(Probes.fitsTrue) },
        .activity = .{ .note_activity = services_mod.ActivityHooks.wrapNoteActivity(Probes.noteA) },
        .shutdown_flag = &shutdown_a,
    };
    sch_b.services = .{
        .admission = .{ .fits = services_mod.AdmissionHooks.wrapFits(Probes.fitsFalse) },
        .activity = .{ .note_activity = services_mod.ActivityHooks.wrapNoteActivity(Probes.noteB) },
        .shutdown_flag = &shutdown_b,
    };

    sch_a.setEndTurnForTest(.{ .cache_key = 11, .after = 3 });
    sch_b.setCancelAfterChunksForTest(2);

    var cfg: model_mod.ModelConfig = .{};
    const dense = trunk.KVQuantConfig.dense;
    const empty_cp: services_mod.CheckpointPlan = .{};
    try testing.expect(sch_a.services.admission.fits.?(&cfg, 0, 8, &dense, false, 0, 0, false, false, &empty_cp));
    try testing.expect(!sch_b.services.admission.fits.?(&cfg, 0, 8, &dense, false, 0, 0, false, false, &empty_cp));
    try testing.expect(!sch_a.services.shutdownRequested());
    try testing.expect(sch_b.services.shutdownRequested());

    sch_a.services.activity.noteActivity();
    try testing.expectEqual(@as(u32, 1), Probes.hits_a);
    try testing.expectEqual(@as(u32, 0), Probes.hits_b);

    sch_b.services.activity.noteActivity();
    try testing.expectEqual(@as(u32, 1), Probes.hits_a);
    try testing.expectEqual(@as(u32, 1), Probes.hits_b);

    try testing.expectEqual(@as(?u32, 3), if (sch_a.end_turn_for_test) |e| e.after else null);
    try testing.expectEqual(@as(?EndTurnForTest, null), sch_b.end_turn_for_test);
    try testing.expectEqual(@as(?u32, null), sch_a.cancel_after_chunks_for_test);
    try testing.expectEqual(@as(?u32, 2), sch_b.cancel_after_chunks_for_test);
}

test "coldLoadDisk with bills takes the SSD ask and the checkpoint stride the settings hold now, not the boot snapshot" {
    const server_state = @import("runtime_state.zig");
    const saved_flag = server_state.shared().prefix_cache_disk_flag;
    const saved_srv = server_state.serverDiskCacheGb();
    defer {
        server_state.shared().prefix_cache_disk_flag = saved_flag;
        server_state.setServerDiskCacheGb(saved_srv);
    }
    server_state.shared().prefix_cache_disk_flag = null;

    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.services.storage = .{
        .disk_ask = services_mod.StorageHooks.wrapDiskAsk(bills_policy.diskAskFor),
        .effective_ssm_stride = services_mod.StorageHooks.wrapEffectiveSsmStride(bills_policy.effectiveSsmCheckpointStride),
    };
    var cfg: model_mod.ModelConfig = .{};

    server_state.setServerDiskCacheGb(0);
    const off = coldLoadDisk(sch.services.storage, &cfg, 256);
    try testing.expectEqual(@as(u64, 0), off.bytes);
    try testing.expectEqual(@as(u32, 0), off.stride);

    server_state.setServerDiskCacheGb(40);
    const on = coldLoadDisk(sch.services.storage, &cfg, 256);
    try testing.expectEqual(@as(u64, 40 << 30), on.bytes);
    try testing.expectEqual(@as(u32, 256), on.stride);
}

test "CancelReason and complete(): normal or errored detach leaves cancelled false while unfinished cancel sets reason" {
    const allocator = testing.allocator;
    var sch = Scheduler.initForTest(testing.io, allocator);
    defer sch.decoding.deinit(allocator);

    // 1. Normal completion detach: finished == true -> detached == true, cancelled == false, cancelReason == .none.
    var finished_slot = Slot.initForTest(testing.io, allocator, testSlotModel());
    finished_slot.bindCtxForTest();
    finished_slot.markFinished("stop");
    try sch.decoding.append(allocator, &finished_slot);
    sch.complete(&finished_slot);
    try testing.expect(finished_slot.isDetached());
    try testing.expect(!finished_slot.cancelled.load(.acquire));
    try testing.expect(!finished_slot.isCancelled());
    try testing.expectEqual(CancelReason.none, finished_slot.cancelReason());
    try testing.expect(!finished_slot.joinsTick());
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
    _ = sch.popCleanupLocked();
    // Cleanup on normally detached finished slot runs release once and skips cancelled commit.
    cleanupSlot(&sch, &finished_slot);
    try testing.expect(!finished_slot.prefix_committed);
    try testing.expect(finished_slot.state_released);

    // 2. Errored detach: error_code != null -> detached == true, cancelled == false, cancelReason == .none.
    var err_slot = Slot.initForTest(testing.io, allocator, testSlotModel());
    err_slot.bindCtxForTest();
    defer if (err_slot.error_code) |e| allocator.free(e);
    err_slot.markError("OutOfMemory");
    sch.complete(&err_slot);
    try testing.expect(err_slot.isDetached());
    try testing.expect(!err_slot.cancelled.load(.acquire));
    try testing.expect(!err_slot.isCancelled());
    try testing.expectEqual(CancelReason.none, err_slot.cancelReason());
    _ = sch.popCleanupLocked();

    // 3. Unfinished detach: !finished and error_code == null -> cancelled == true, cancelReason == .client_cancel.
    var aborted = Slot.initForTest(testing.io, allocator, testSlotModel());
    aborted.bindCtxForTest();
    sch.complete(&aborted);
    try testing.expect(aborted.isDetached());
    try testing.expect(aborted.cancelled.load(.acquire));
    try testing.expect(aborted.isCancelled());
    try testing.expectEqual(CancelReason.client_cancel, aborted.cancelReason());
    _ = sch.popCleanupLocked();

    // 4. Stop-sequence vs shutdown reasons and priority escalation.
    var stopped = Slot.initForTest(testing.io, allocator, testSlotModel());
    stopped.bindCtxForTest();
    stopped.cancelOnStop();
    try testing.expectEqual(CancelReason.stop_sequence, stopped.cancelReason());
    stopped.cancel(); // Must not downgrade `.stop_sequence` to `.client_cancel`.
    try testing.expectEqual(CancelReason.stop_sequence, stopped.cancelReason());
    sch.complete(&stopped);
    try testing.expect(stopped.isDetached());
    try testing.expectEqual(CancelReason.stop_sequence, stopped.cancelReason());
    _ = sch.popCleanupLocked();

    var shut = Slot.initForTest(testing.io, allocator, testSlotModel());
    shut.bindCtxForTest();
    shut.cancel();
    shut.cancelForShutdown();
    try testing.expectEqual(CancelReason.shutdown, shut.cancelReason());
    try testing.expect(shut.cancelledResult() == .err);
}

test "cullDecodingWith holds Slot.in_pass across finalization so complete() waits before cleanup" {
    const allocator = testing.allocator;
    var sch = Scheduler.initForTest(testing.io, allocator);
    defer sch.decoding.deinit(allocator);

    var slot = Slot.initForTest(testing.io, allocator, testSlotModel());
    slot.bindCtxForTest();
    slot.deferFinish("stop", null);
    defer _ = sch.popCleanupLocked();
    try sch.decoding.append(allocator, &slot);

    const Harness = struct {
        var sch_ptr: *Scheduler = undefined;
        var slot_ptr: *Slot = undefined;
        var entered_finish: std.atomic.Value(bool) = .init(false);
        var completer_done: std.atomic.Value(bool) = .init(false);
        var finished_before_complete: bool = false;
        var timed_out: bool = false;
        var held_in_pass: u32 = 0;

        fn completer() void {
            var wait: @import("test_wait.zig").Bounded = .{ .what = "cullDecodingWith test entered_finish" };
            while (!entered_finish.load(.acquire)) wait.tick() catch return;
            sch_ptr.complete(slot_ptr);
            completer_done.store(true, .release);
        }

        fn finishSlot(sch_raw: *prefix_ops.SchedOpaque, slot_raw: *prefix_ops.SlotOpaque, reason: []const u8) void {
            const s: *Scheduler = @ptrCast(@alignCast(sch_raw));
            const sl: *Slot = @ptrCast(@alignCast(slot_raw));
            entered_finish.store(true, .release);
            var wait: @import("test_wait.zig").Bounded = .{ .what = "cullDecodingWith test complete contention" };
            while (!completer_done.load(.acquire) and s.pass_waiters.load(.acquire) == 0) {
                wait.tick() catch {
                    timed_out = true;
                    break;
                };
            }
            held_in_pass = sl.in_pass.load(.acquire);
            finished_before_complete = !completer_done.load(.acquire);
            sched_hooks.prefix_hooks.finish_slot(sch_raw, slot_raw, reason);
        }

        fn noopCommit(_: ?*const anyopaque, _: *prefix_ops.SchedOpaque, _: *prefix_ops.SlotOpaque) void {}
    };

    Harness.sch_ptr = &sch;
    Harness.slot_ptr = &slot;
    Harness.entered_finish = .init(false);
    Harness.completer_done = .init(false);
    Harness.finished_before_complete = false;
    Harness.timed_out = false;
    Harness.held_in_pass = 0;

    var joined = false;
    const th = try std.Thread.spawn(.{}, Harness.completer, .{});
    defer if (!joined) th.join();

    var hooks = sched_hooks.prefix_hooks;
    hooks.finish_slot = Harness.finishSlot;
    var target = sched_hooks.cullTarget(&sch);
    target.host.hooks = &hooks;
    slot_exit.cullDecodingWith(target, .{ .call = Harness.noopCommit });
    th.join();
    joined = true;

    try testing.expect(!Harness.timed_out);
    try testing.expect(Harness.finished_before_complete);
    try testing.expectEqual(@as(u32, 1), Harness.held_in_pass);
    try testing.expectEqual(@as(u32, 0), slot.in_pass.load(.acquire));
    try testing.expect(slot.isDetached());
    try testing.expect(slot.finished);
}

test "prefillInterleaveEnabled and prefillDecodeShare stay race-free across concurrent callers" {
    const saved = swapPrefillInterleaveForTest(null);
    defer _ = swapPrefillInterleaveForTest(saved);

    const Runner = struct {
        var mismatches: std.atomic.Value(u32) = .init(0);
        fn run(expected: bool) void {
            for (0..200) |_| {
                if (prefillInterleaveEnabled() != expected) _ = mismatches.fetchAdd(1, .monotonic);
                const expected_share: f32 = if (expected) @import("runtime_state.zig").shared().prefill_decode_share else 0;
                if (prefillDecodeShare() != expected_share) _ = mismatches.fetchAdd(1, .monotonic);
            }
        }
    };
    Runner.mismatches.store(0, .release);
    const expected = prefillInterleaveEnabled();
    _ = swapPrefillInterleaveForTest(null);

    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Runner.run, .{expected});
    for (&threads) |t| t.join();
    try testing.expectEqual(@as(u32, 0), Runner.mismatches.load(.acquire));
}

test "batched decode early exit and serialFallback clear stale mtp_plain_tick" {
    // 1. runBatchedDecodeTickInner returning early (e.g. .none when all slots fail drain) must clear mtp_plain_tick.
    {
        var xfm = testTrunk("test");
        var model: model_registry_mod.LoadedModel = undefined;
        model.handle = arch_handle.fixtureHandle(&xfm);
        var slot0 = Slot.initForTest(testing.io, testing.allocator, &model);
        defer if (slot0.error_code) |c| testing.allocator.free(c);
        var slot1 = Slot.initForTest(testing.io, testing.allocator, &model);
        defer if (slot1.error_code) |c| testing.allocator.free(c);
        slot0.setMtpPlainTick(true);
        slot1.setMtpPlainTick(true);
        var sch = Scheduler.initForTest(testing.io, testing.allocator);
        var active = [_]*Slot{ &slot0, &slot1 };
        const alone = try runBatchedDecodeTickInner(&sch, &active);
        try testing.expectEqual(@as(?*Slot, null), alone);
        try testing.expect(!slot0.mtpPlainTick());
        try testing.expect(!slot1.mtpPlainTick());
    }

    // 2. serialFallback must clear mtp_plain_tick before running the serial callback.
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") != null) {
        const Serial = struct {
            var saw_plain_tick: bool = false;
            fn tick(_: *Scheduler, slot: *Slot) !void {
                if (slot.mtpPlainTick()) saw_plain_tick = true;
            }
        };
        var xfm = testTrunk("qwen4_exp");
        xfm.config.full_attention_interval = 4;
        xfm.moe_layers = &.{};
        var slot = Slot.initForTest(testing.io, testing.allocator, testSlotModel());
        slot.bindCtxForTest();
        var gen: Generator = undefined;
        gen.ctx = slot.ctx;
        slot.legacy_gen = gen;
        slot.setMtpPlainTick(true);
        var sch = Scheduler.initForTest(testing.io, testing.allocator);
        var active = [_]*Slot{&slot};
        Serial.saw_plain_tick = false;
        try testing.expect(try serialFallback(&sch, &xfm, &active, Serial.tick));
        try testing.expect(!Serial.saw_plain_tick);
        try testing.expect(!slot.mtpPlainTick());
    }
}

test "Scheduler.init frees load_error_name on startup load refusal" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("bad-arch", "/nonexistent", 1);
    var cpu = try model_load.headlessStubCpuState(testing.allocator);
    defer model_load.freeCpuState(testing.allocator, &cpu);

    try expectError(error.LoadFailed, Scheduler.init(testing.allocator, testing.io, .{
        .registry = reg,
        .entry = entry,
        .config = cpu.config,
        .tok = cpu.tok,
        .chat_config = cpu.chat_config,
        .model_dir = "/nonexistent",
        .no_initial_load = false,
    }, 1));
}

test "M-21: evictFailedSsmGroupSlots fails and removes affected SSM decoding slots without touching unrelated slots" {
    const a = testing.allocator;
    var sch = Scheduler.initForTest(testing.io, a);
    defer sch.decoding.deinit(a);

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model_a: LoadedModel = undefined;
    model_a.id = "qwen-a";
    model_a.config = &cfg;
    model_a.handle = null;
    model_a.prefix_cache = null;
    var model_b: LoadedModel = undefined;
    model_b.id = "other-b";
    model_b.config = &cfg;
    model_b.handle = null;
    model_b.prefix_cache = null;

    var dummy_entries = [_]trunk.SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false }};
    var s_affected = Slot.initForTest(testing.io, a, &model_a);
    defer if (s_affected.error_code) |c| a.free(c);
    s_affected.ssm_entries = &dummy_entries;
    var s_no_ssm = Slot.initForTest(testing.io, a, &model_a);
    defer if (s_no_ssm.error_code) |c| a.free(c);
    var s_other = Slot.initForTest(testing.io, a, &model_b);
    defer if (s_other.error_code) |c| a.free(c);
    s_other.ssm_entries = &dummy_entries;

    try sch.decoding.appendSlice(a, &.{ &s_affected, &s_no_ssm, &s_other });
    evictFailedSsmGroupSlots(&sch, &model_a, error.OutOfMemory);

    try testing.expectEqual(@as(usize, 2), sch.decoding.items.len);
    try testing.expectEqual(&s_no_ssm, sch.decoding.items[0]);
    try testing.expectEqual(&s_other, sch.decoding.items[1]);
    try testing.expect(s_affected.error_code != null);
    try testing.expectEqualStrings("OutOfMemory", s_affected.error_code.?);
    try testing.expectEqual(@as(u32, 0), s_affected.in_pass.load(.acquire));
    try testing.expectEqual(@as(?[]const u8, null), s_no_ssm.error_code);
    try testing.expectEqual(@as(?[]const u8, null), s_other.error_code);
}

test "M-21: evictFailedSsmGroupSlots holds Slot.in_pass across finalization so complete() waits until markError lands" {
    const a = testing.allocator;
    var sch = Scheduler.initForTest(testing.io, a);
    defer sch.decoding.deinit(a);

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model_a: LoadedModel = undefined;
    model_a.id = "qwen-a";
    model_a.config = &cfg;
    model_a.handle = null;
    model_a.prefix_cache = null;

    var dummy_entries = [_]trunk.SSMCacheEntry{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false }};
    var slot = Slot.initForTest(testing.io, a, &model_a);
    defer if (slot.error_code) |c| a.free(c);
    slot.bindCtxForTest();
    slot.ssm_entries = &dummy_entries;
    defer _ = sch.popCleanupLocked();
    try sch.decoding.append(a, &slot);

    const Harness = struct {
        var sch_ptr: *Scheduler = undefined;
        var slot_ptr: *Slot = undefined;
        var entered_release: std.atomic.Value(bool) = .init(false);
        var completer_done: std.atomic.Value(bool) = .init(false);
        var finalized_before_complete: bool = false;
        var saw_error_on_return: bool = false;
        var timed_out: bool = false;
        var held_in_pass: u32 = 0;

        fn completer() void {
            var wait: @import("test_wait.zig").Bounded = .{ .what = "M-21 evictFailedSsmGroupSlots entered_release" };
            while (!entered_release.load(.acquire)) wait.tick() catch return;
            sch_ptr.complete(slot_ptr);
            saw_error_on_return = slot_ptr.error_code != null;
            completer_done.store(true, .release);
        }

        fn hookRelease(sl: *Slot, reason: []const u8) void {
            entered_release.store(true, .release);
            var wait: @import("test_wait.zig").Bounded = .{ .what = "M-21 evictFailedSsmGroupSlots complete contention" };
            while (!completer_done.load(.acquire) and sch_ptr.pass_waiters.load(.acquire) == 0) {
                wait.tick() catch {
                    timed_out = true;
                    break;
                };
            }
            held_in_pass = sl.in_pass.load(.acquire);
            finalized_before_complete = !completer_done.load(.acquire);
            releaseNativeStateWith(sl, reason);
        }
    };

    Harness.sch_ptr = &sch;
    Harness.slot_ptr = &slot;
    Harness.entered_release = .init(false);
    Harness.completer_done = .init(false);
    Harness.finalized_before_complete = false;
    Harness.saw_error_on_return = false;
    Harness.timed_out = false;
    Harness.held_in_pass = 0;

    var joined = false;
    const th = try std.Thread.spawn(.{}, Harness.completer, .{});
    defer if (!joined) th.join();

    evictFailedSsmGroupSlotsWith(&sch, &model_a, error.OutOfMemory, Harness.hookRelease);
    th.join();
    joined = true;

    try testing.expect(!Harness.timed_out);
    try testing.expect(Harness.finalized_before_complete);
    try testing.expect(Harness.saw_error_on_return);
    try testing.expectEqual(@as(u32, 1), Harness.held_in_pass);
    try testing.expectEqual(@as(u32, 0), slot.in_pass.load(.acquire));
    try testing.expect(slot.isDetached());
    try testing.expectEqualStrings("OutOfMemory", slot.error_code.?);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
}

// ============================================================================
// ModelRuntime lifecycle owner (#1), 3-stage slot_exit pipeline (#2),
// and extracted test_harness scaffolding (#6) unit tests
// ============================================================================

test "ModelRuntime: mount, reset, and deinit clear all per-model fields atomically" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();

    const model_a = try reg.registerStub("model-a", "/tmp/model-a", 1);
    var cfg_a: ModelConfig = .{};
    model_a.config = &cfg_a;
    model_a.drafter_block_size = 16;
    model_a.drafter_path = try testing.allocator.dupe(u8, "/tmp/drafter-a");
    model_a.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 2, 0);
    {
        reg.mutex.lockUncancelable(testing.io);
        reg.markReadyLocked(model_a, 1024);
        reg.mutex.unlock(testing.io);
    }

    const model_b = try reg.registerStub("model-b", "/tmp/model-b", 1);
    model_b.drafter_block_size = 0;
    model_b.drafter_path = "";

    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    sch.registry = reg;

    // Initial mount of model_a (with drafter).
    sch.beginModelLoad();
    sch.current_model = model_a;
    sch.drafter_block_size = model_a.drafter_block_size;
    sch.syncModelRuntime();
    try testing.expect(sch.model_runtime.isLoaded());
    try testing.expectEqual(model_a, sch.model_runtime.entry.?);
    try testing.expectEqual(@as(u32, 16), sch.model_runtime.drafter_block_size);
    try testing.expectEqual(@as(u32, 16), sch.drafter_block_size);
    try testing.expectEqualStrings("/tmp/drafter-a", sch.model_runtime.drafter_path);
    try testing.expect(sch.model_runtime.hotPrefixCache() != null);
    try testing.expectEqual(@as(u64, 1), sch.model_runtime.load_generation);

    // Failed load of model_b without evicting model_a must restore model_a's drafter_block_size.
    sch.beginModelLoad();
    try testing.expectEqual(@as(u32, 0), sch.drafter_block_size);
    sch.syncModelRuntime();
    try testing.expectEqual(@as(u32, 16), sch.drafter_block_size);
    try testing.expectEqual(@as(u32, 16), sch.model_runtime.drafter_block_size);

    // Reload to model_b (no drafter): beginModelLoad prevents stale drafter_block_size bleed.
    sch.beginModelLoad();
    try testing.expectEqual(@as(u32, 0), sch.drafter_block_size);
    sch.current_model = model_b;
    sch.syncModelRuntime();
    try testing.expectEqual(model_b, sch.model_runtime.entry.?);
    try testing.expectEqual(@as(u32, 0), sch.drafter_block_size);
    try testing.expectEqual(@as(u32, 0), sch.model_runtime.drafter_block_size);
    try testing.expectEqualStrings("", sch.model_runtime.drafter_path);
    try testing.expect(sch.model_runtime.hotPrefixCache() == null);

    // Unload clears active mount and arms post-unload budget-revise window.
    sch.live_unflushed.store(true, .release);
    sch.resident_live_kv_bytes.store(8192, .monotonic);
    sch.onModelUnloaded(model_b);
    try testing.expect(!sch.model_runtime.isLoaded());
    try testing.expect(sch.current_model == null);
    try testing.expectEqual(@as(u32, 0), sch.drafter_block_size);
    try testing.expect(sch.model_runtime.budget_revise_sw != null);
    // model_a is still .ready in registry, so global counters stay until last model leaves.
    try testing.expect(sch.live_unflushed.load(.acquire));

    // Detach stack config before deinitLoadedModels unloads model_a.
    model_a.config = null;
    sch.deinitLoadedModels();
    try testing.expect(!sch.model_runtime.isLoaded());
    try testing.expect(sch.current_model == null);
    try testing.expectEqual(@as(u32, 0), sch.drafter_block_size);
    try testing.expect(sch.model_runtime.budget_revise_sw == null);
    try testing.expect(!sch.live_unflushed.load(.acquire));
    try testing.expectEqual(@as(u64, 0), sch.resident_live_kv_bytes.load(.monotonic));
    try testing.expectEqual(model_registry_mod.LoadState.unloaded, model_a.state);
}

const SlotExitStubSlot = struct {
    allocator: std.mem.Allocator = testing.allocator,
    model: *LoadedModel,
    cache: KVCache,
    legacy_gen: ?Generator = null,
    request_bytes: u64 = 0,
    ledger: ?*anyopaque = null,
    ssm_entries: ?[]SSMCacheEntry = null,
    cancelled_prefill: Generator.CancelledCheckpointSink = .{},
    full_prompt: []const u32 = &.{},
    eos_token_ids: []const u32 = &.{},
    media_chain: []const @import("prefix_policy.zig").MediaSpan = &.{},
    ring_cps: prefix_cache_mod.SlotRingCps = .{},
    prefill_progress: slot_mod.PrefillProgress = .{},
    vision_key: u64 = 0,
    cache_key: u64 = 0,
    media_start: ?usize = null,
    has_tools: bool = false,
    restored_disk: ?@import("kv_disk_client.zig").RestoredRows = null,
    restored_entry: u64 = 0,
    restored_whole: bool = false,
    was_pad_only: bool = true,
    finished: bool = false,
    error_code: ?[]const u8 = null,
    cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    detached: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    in_pass: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    state: sched_policy.SlotState = .decoding,
    prefix_committed: bool = false,
    state_released: bool = false,
    terminated: bool = false,
    deferred_finish_reason: ?[]const u8 = null,
    deferred_finish_error: ?[]const u8 = null,
    facts: slot_mod.Facts = .{},
    restore_tier: ?@import("cache_stats.zig").Source = null,
    cached_tokens: u32 = 0,

    fn joinsTick(self: *const @This()) bool {
        return self.deferred_finish_reason == null and
            sched_policy.joinsTick(self.cancelled.load(.acquire) or self.detached.load(.acquire), self.finished, self.error_code != null);
    }

    fn markError(self: *@This(), name: []const u8) void {
        if (self.error_code != null or self.finished) return;
        self.error_code = name;
        self.state = .errored;
    }

    fn markErrorCb(raw: *prefix_ops.SlotOpaque, name: []const u8) void {
        const s: *@This() = @ptrCast(@alignCast(raw));
        s.markError(name);
    }
    fn takeDeferredFinishCb(raw: *prefix_ops.SlotOpaque) ?slot_mod.DeferredFinish {
        const s: *@This() = @ptrCast(@alignCast(raw));
        const reason = s.deferred_finish_reason orelse {
            if (s.deferred_finish_error) |err_name| {
                s.deferred_finish_error = null;
                return .{ .reason = "", .error_name = err_name };
            }
            return null;
        };
        const err_name = s.deferred_finish_error;
        s.deferred_finish_reason = null;
        s.deferred_finish_error = null;
        return .{ .reason = reason, .error_name = err_name };
    }
    fn enterTerminatedCb(raw: *prefix_ops.SlotOpaque) void {
        const s: *@This() = @ptrCast(@alignCast(raw));
        s.terminated = true;
        SlotExitOpsState.pushEvent('Z');
    }
    fn clearCancelledPrefillCb(raw: *prefix_ops.SlotOpaque) void {
        const s: *@This() = @ptrCast(@alignCast(raw));
        s.cancelled_prefill = .{};
    }
    fn requestResidentBytesCb(raw: *prefix_ops.SlotOpaque) u64 {
        const s: *@This() = @ptrCast(@alignCast(raw));
        return s.request_bytes;
    }
    fn hasLedgerCb(raw: *prefix_ops.SlotOpaque) bool {
        const s: *@This() = @ptrCast(@alignCast(raw));
        return s.ledger != null;
    }

    fn view(self: *@This()) prefix_ops.PrefixSlot {
        return prefix_ops.PrefixSlot.forTest(.{
            .raw = @as(*prefix_ops.SlotOpaque, @ptrCast(self)),
            .allocator = self.allocator,
            .model = self.model,
            .cache = &self.cache,
            .decode_state = &self.legacy_gen,
            .ssm_entries = self.ssm_entries,
            .full_prompt = self.full_prompt,
            .eos_token_ids = self.eos_token_ids,
            .media_chain = self.media_chain,
            .ring_cps = &self.ring_cps,
            .prefill_progress = &self.prefill_progress,
            .facts = self.facts,
            .vision_key = self.vision_key,
            .cache_key = self.cache_key,
            .media_start = self.media_start,
            .has_tools = self.has_tools,
            .restored_disk = &self.restored_disk,
            .restored_entry = &self.restored_entry,
            .restored_whole = &self.restored_whole,
            .cached_tokens = &self.cached_tokens,
            .finished = &self.finished,
            .error_code = &self.error_code,
            .cancelled = &self.cancelled,
            .detached = &self.detached,
            .state = &self.state,
            .prefix_committed = &self.prefix_committed,
            .state_released = &self.state_released,
            .was_pad_only = self.was_pad_only,
            .cancelled_salvage = &self.cancelled_prefill,
            .mark_error = markErrorCb,
            .take_deferred_finish = takeDeferredFinishCb,
            .enter_terminated = enterTerminatedCb,
            .clear_cancelled_prefill = clearCancelledPrefillCb,
            .request_resident_bytes = requestResidentBytesCb,
            .has_ledger = hasLedgerCb,
        });
    }

    fn viewOpaque(raw: *anyopaque) prefix_ops.PrefixSlot {
        const s: *@This() = @ptrCast(@alignCast(raw));
        return s.view();
    }
};

const SlotExitOpsState = struct {
    var commits: usize = 0;
    var release_state_calls: usize = 0;
    var request_ended_calls: usize = 0;
    var sync_parked_calls: usize = 0;
    var commits_at_cull_val: bool = false;
    var finish_slot_calls: usize = 0;
    var finish_spec_calls: usize = 0;
    var reset_tables_calls: usize = 0;
    var close_request_calls: usize = 0;
    var publish_reserved_calls: usize = 0;
    var events: [32]u8 = undefined;
    var events_len: usize = 0;

    fn reset() void {
        commits = 0;
        release_state_calls = 0;
        request_ended_calls = 0;
        sync_parked_calls = 0;
        commits_at_cull_val = false;
        finish_slot_calls = 0;
        finish_spec_calls = 0;
        reset_tables_calls = 0;
        close_request_calls = 0;
        publish_reserved_calls = 0;
        events_len = 0;
    }

    fn pushEvent(ch: u8) void {
        if (events_len < events.len) {
            events[events_len] = ch;
            events_len += 1;
        }
    }
};

const SlotExitStubOps = struct {
    fn commitsAtCull(_: *prefix_ops.SlotOpaque) bool {
        return SlotExitOpsState.commits_at_cull_val;
    }
    fn releaseState(raw: *prefix_ops.SlotOpaque) void {
        const slot: *SlotExitStubSlot = @ptrCast(@alignCast(raw));
        SlotExitOpsState.release_state_calls += 1;
        SlotExitOpsState.pushEvent('R');
        slot.request_bytes = 0;
    }
    fn requestEnded(raw: *prefix_ops.SlotOpaque) void {
        const slot: *SlotExitStubSlot = @ptrCast(@alignCast(raw));
        SlotExitOpsState.request_ended_calls += 1;
        SlotExitOpsState.pushEvent('E');
        slot.ledger = null;
    }
    fn syncParked(_: *LoadedModel) void {
        SlotExitOpsState.sync_parked_calls += 1;
        SlotExitOpsState.pushEvent('S');
    }
    fn finishSlot(_: *prefix_ops.SchedOpaque, raw: *prefix_ops.SlotOpaque, _: []const u8) void {
        const slot: *SlotExitStubSlot = @ptrCast(@alignCast(raw));
        SlotExitOpsState.finish_slot_calls += 1;
        slot.finished = true;
    }
    fn finishSpecAtCleanup(_: *prefix_ops.SlotOpaque) void {
        SlotExitOpsState.finish_spec_calls += 1;
        SlotExitOpsState.pushEvent('O');
    }
    fn resetTables(_: *trunk.Trunk) void {
        SlotExitOpsState.reset_tables_calls += 1;
        SlotExitOpsState.pushEvent('T');
    }
    fn closeRequest(_: *const ModelConfig) void {
        SlotExitOpsState.close_request_calls += 1;
        SlotExitOpsState.pushEvent('K');
    }
    fn publishModelReserved(_: *prefix_ops.SchedOpaque, _: *LoadedModel) void {
        SlotExitOpsState.publish_reserved_calls += 1;
        SlotExitOpsState.pushEvent('P');
    }
};

const slot_exit_stub_hooks: prefix_ops.PrefixHooks = prefix_ops.PrefixHooks.forTest(.{
    .commits_at_cull = SlotExitStubOps.commitsAtCull,
    .release_state = SlotExitStubOps.releaseState,
    .request_ended = SlotExitStubOps.requestEnded,
    .sync_parked = SlotExitStubOps.syncParked,
    .finish_slot = SlotExitStubOps.finishSlot,
    .finish_spec_at_cleanup = SlotExitStubOps.finishSpecAtCleanup,
    .reset_tables = SlotExitStubOps.resetTables,
    .close_request = SlotExitStubOps.closeRequest,
    .publish_model_reserved = SlotExitStubOps.publishModelReserved,
});

fn slotExitStubCommit(_: ?*const anyopaque, _: *prefix_ops.SchedOpaque, _: *prefix_ops.SlotOpaque) void {
    SlotExitOpsState.commits += 1;
    SlotExitOpsState.pushEvent('C');
}

const slot_exit_custom_commit: prefix_ops.CommitHook = .{ .call = slotExitStubCommit };

const SlotExitStubSch = struct {
    allocator: std.mem.Allocator = testing.allocator,
    io: std.Io = testing.io,
    queue_mu: std.Io.Mutex = .init,
    decoding: std.ArrayList(*SlotExitStubSlot) = .empty,
    joined_resets: usize = 0,
    leave_pass_calls: usize = 0,

    fn host(self: *@This()) prefix_ops.PrefixHost {
        return .{
            .raw = @ptrCast(self),
            .allocator = self.allocator,
            .io = self.io,
            .queue_mu = &self.queue_mu,
            .hooks = &slot_exit_stub_hooks,
        };
    }

    fn cullTarget(self: *@This()) prefix_ops.CullTarget {
        return .{
            .host = self.host(),
            .collect_droppable = collectDroppable,
            .leave_pass_batch = leavePassBatch,
            .view_slot = SlotExitStubSlot.viewOpaque,
        };
    }

    fn collectDroppable(raw: *prefix_ops.SchedOpaque, out: *std.ArrayList(*anyopaque), allocator: std.mem.Allocator) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        self.queue_mu.lockUncancelable(self.io);
        defer self.queue_mu.unlock(self.io);
        var i: usize = 0;
        while (i < self.decoding.items.len) {
            const s = self.decoding.items[i];
            const drop = !s.joinsTick();
            if (drop and if (out.append(allocator, s)) true else |_| false) {
                _ = self.decoding.orderedRemove(i);
                _ = s.in_pass.fetchAdd(1, .seq_cst);
            } else i += 1;
        }
        if (self.decoding.items.len == 0) self.joined_resets += 1;
    }

    fn leavePassBatch(raw: *prefix_ops.SchedOpaque, slots: []const *anyopaque) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        for (slots) |rs| {
            const s: *SlotExitStubSlot = @ptrCast(@alignCast(rs));
            _ = s.in_pass.fetchSub(1, .seq_cst);
            self.leave_pass_calls += 1;
        }
    }
};

test "slot_exit: 3-stage finalizeSlotOnce enforces commit -> recordOutcome -> release and idempotency" {
    SlotExitOpsState.reset();
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    var sch = SlotExitStubSch{};
    var cfg: ModelConfig = .{};
    const model = try reg.registerStub("fin", "fin", 1);
    model.config = &cfg;
    defer model.config = null;
    var slot = SlotExitStubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .request_bytes = 4096,
    };
    var gen: Generator = undefined;
    gen.pending = .{ .logits = mlx.mlx_array_new() };
    slot.legacy_gen = gen;

    const sv = slot.view();
    slot_exit.finalizeSlotOnce(sch.host(), &sv, .{
        .commit = true,
        .record_cleanup_spec = true,
        .release = true,
        .release_reason = "finish",
        .cleanup_model_state = true,
    }, slot_exit_custom_commit);
    try testing.expect(slot.prefix_committed);
    try testing.expect(slot.state_released);
    try testing.expect(slot.terminated);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.commits);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.finish_spec_calls);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.release_state_calls);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.request_ended_calls);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.sync_parked_calls);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.close_request_calls);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.publish_reserved_calls);
    try testing.expect(slot.legacy_gen.?.pending == null);
    // Strict stage ordering: Commit (C) -> Outcome (O) -> Release/Ended/Sync/Close/Publish/Terminate (RESKPZ).
    try testing.expectEqualStrings("CORESKPZ", SlotExitOpsState.events[0..SlotExitOpsState.events_len]);

    // Second call must skip both commit and release (idempotent latches).
    slot_exit.finalizeSlotOnce(sch.host(), &sv, .{ .commit = true, .release = true, .release_reason = "slot cleanup" }, slot_exit_custom_commit);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.commits);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.release_state_calls);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.request_ended_calls);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.sync_parked_calls);
}

test "slot_exit: cull commits open cancellations before release even when commitsAtCull is false" {
    SlotExitOpsState.reset();
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    var sch = SlotExitStubSch{};
    var cfg: ModelConfig = .{};
    const model = try reg.registerStub("cull", "cull", 1);
    model.config = &cfg;
    defer model.config = null;
    var slot = SlotExitStubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .request_bytes = 2048,
        .cancelled = .init(true),
    };
    defer sch.decoding.deinit(testing.allocator);
    try sch.decoding.append(testing.allocator, &slot);

    // Even when `commitsAtCull == false`, Stage 1 (`commit`) must strictly precede Stage 3 (`release`)
    // so `releaseRequestState` (`releaseSharedViews` / `releaseCheckoutMoved`) cannot run before commit.
    slot_exit.cullDecodingWith(sch.cullTarget(), slot_exit_custom_commit);
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
    try testing.expectEqual(@as(usize, 1), sch.leave_pass_calls);
    try testing.expectEqual(@as(u32, 0), slot.in_pass.load(.acquire));
    try testing.expect(slot.prefix_committed);
    try testing.expect(slot.state_released);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.commits);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.release_state_calls);
    try testing.expectEqualStrings("CR", SlotExitOpsState.events[0..2]);

    // Subsequent cleanup commit/release calls on the culled slot are strictly idempotent.
    const sv = slot.view();
    slot_exit.commitCancelledAtCleanup(sch.host(), &sv, slot_exit_custom_commit);
    slot_exit.finalizeSlotOnce(sch.host(), &sv, .{ .commit = true, .release = true, .release_reason = "slot cleanup" }, null);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.commits);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.release_state_calls);

    // A cancelled slot that never passed cull still commits once via `commitCancelledAtCleanup`.
    var unculled = SlotExitStubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .cancelled = .init(true),
    };
    const uv = unculled.view();
    slot_exit.commitCancelledAtCleanup(sch.host(), &uv, slot_exit_custom_commit);
    slot_exit.commitCancelledAtCleanup(sch.host(), &uv, slot_exit_custom_commit);
    try testing.expect(unculled.prefix_committed);
    try testing.expectEqual(@as(usize, 2), SlotExitOpsState.commits);
}

test "slot_exit: releaseRequestState keeps parked ledger accurate and clears restored state" {
    const ledger_mod = @import("billing/ledger.zig");
    SlotExitOpsState.reset();
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    var led = ledger_mod.Ledger{};
    led.setBudget(1 << 30);
    _ = led.setLine(.parked, 128 * 1024);

    var cfg: ModelConfig = .{};
    cfg.static_ledger = &led;
    const model = try reg.registerStub("rel", "rel", 1);
    model.config = &cfg;
    defer model.config = null;
    model.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer {
        model.prefix_cache.?.deinit();
        model.prefix_cache = null;
    }

    var slot = SlotExitStubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .restored_entry = 7,
        .restored_whole = true,
        .ledger = null,
        .request_bytes = 0,
    };
    const sv = slot.view();

    // No checkout and no state delta -> `requestEnded` runs, `syncParked` does not.
    slot_exit.releaseRequestState(&sv, "slot cleanup", &slot_exit_stub_hooks);
    try testing.expectEqual(@as(u64, 0), slot.restored_entry);
    try testing.expect(!slot.restored_whole);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.request_ended_calls);
    try testing.expectEqual(@as(usize, 0), SlotExitOpsState.sync_parked_calls);

    // Adding an active checkout causes `releaseRequestState` to release it and sync `.parked`.
    const hc = &model.prefix_cache.?;
    try hc.entries.append(testing.allocator, .{
        .tokens = try testing.allocator.dupe(u32, &.{ 1, 2, 3 }),
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = .dense },
        .last_used = 1,
        .quant_config = .dense,
        .kv_bytes = 64 * 1024,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    prefix_cache_mod.HotPrefixCache.beginCheckout(&hc.entries.items[0], @intFromPtr(&slot), .whole);
    slot_exit.releaseRequestState(&sv, "slot cleanup", &slot_exit_stub_hooks);
    try testing.expect(hc.entries.items[0].checkout == null);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.sync_parked_calls);
}

test "slot_exit: postPrefillTerminalWith, deferred_finish_error cleanup, and cancelled prefill commit" {
    SlotExitOpsState.reset();
    SlotExitOpsState.commits_at_cull_val = true;
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();
    var sch = SlotExitStubSch{};
    const model = try reg.registerStub("post", "post", 1);

    var cancelled_pre = SlotExitStubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .cancelled = .init(true),
    };
    const cpv = cancelled_pre.view();
    try testing.expect(slot_exit.postPrefillTerminalWith(sch.host(), &cpv, slot_exit_custom_commit));
    try testing.expect(cancelled_pre.prefix_committed);
    try testing.expect(cancelled_pre.state_released);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.commits);

    // Cleanup with a deferred finish error must apply error before commit check and leave `prefix_committed` false.
    var err_race = SlotExitStubSlot{
        .model = model,
        .cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
        .cancelled = .init(true),
        .deferred_finish_reason = "stop",
        .deferred_finish_error = "TensorError",
    };
    const erv = err_race.view();
    slot_exit.cleanupSlot(sch.host(), &erv);
    try testing.expectEqualStrings("TensorError", err_race.error_code.?);
    try testing.expect(!err_race.prefix_committed);
    try testing.expect(err_race.state_released);
    try testing.expectEqual(@as(usize, 1), SlotExitOpsState.commits);

    // Cancelled prefill without Generator commits forwarded chunks when MLX GPU is available.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const m_gpu = try reg.registerStub("gpu", "gpu", 1);
    m_gpu.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer {
        m_gpu.prefix_cache.?.deinit();
        m_gpu.prefix_cache = null;
    }
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    var pslot = SlotExitStubSlot{
        .model = m_gpu,
        .cache = try KVCache.init(testing.allocator, 2),
        .cancelled_prefill = .{ .forwarded = 320 },
        .full_prompt = &tokens,
        .was_pad_only = true,
    };
    defer pslot.cache.deinit();
    try @import("prefix_cache_helpers_test.zig").testFillCache(&pslot.cache, s, 2, 512);
    const pv = pslot.view();
    slot_exit.finalizeSlotOnce(sch.host(), &pv, .{ .commit = true, .release = true, .release_reason = "cancelled" }, null);
    try testing.expect(pslot.prefix_committed);
    try testing.expect(pslot.state_released);
    try testing.expectEqual(@as(usize, 1), m_gpu.prefix_cache.?.entries.items.len);
    try testing.expectEqual(@as(usize, 320), m_gpu.prefix_cache.?.entries.items[0].tokens.len);
}

test "test_harness: initForTest, submitTestScheduler, and slot fixture defaults stay clean" {
    const sch = Scheduler.initForTest(testing.io, testing.allocator);
    try testing.expect(sch.current_model == null);
    try testing.expect(!sch.model_runtime.isLoaded());
    try testing.expectEqual(@as(u32, 0), sch.drafter_block_size);
    try testing.expectEqual(@as(u32, 1), sch.queue_cap);

    const sub = submitTestScheduler(testing.allocator, 6);
    try testing.expectEqual(@as(u32, 6), sub.queue_cap);
    try testing.expect(sub.kv_quant != null);

    const empty_cache = test_harness_mod.testEmptyCache(testing.allocator);
    try testing.expectEqual(@as(usize, 0), empty_cache.entries.len);
    const ctx = test_harness_mod.testDefaultForwardCtx();
    try testing.expect(ctx.ssm_entries == null);
    try testing.expectEqualStrings("", testSlotModel().id);
}

test "slot_exit: postPrefillTerminalWith commits cancelled slot before releaseSharedViews without poisoning HotPrefixCache" {
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    const a = testing.allocator;
    const io = testing.io;

    var reg = try ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();
    var cfg: ModelConfig = .{};
    const model = try reg.registerStub("poison-model", "poison-model", 1);
    model.config = &cfg;
    defer model.config = null;

    var hc = prefix_cache_mod.HotPrefixCache.initWithMem(a, 4, 0);
    hc.arrays_on = cpu;
    model.prefix_cache = hc;
    defer {
        model.prefix_cache.?.deinit();
        model.prefix_cache = null;
    }

    const N: usize = prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS;
    var prompt: [N]u32 = undefined;
    for (&prompt, 0..) |*tk, i| tk.* = @intCast(1000 + i);
    {
        var kv1 = try KVCache.init(a, 2);
        defer kv1.deinit();
        kv1.bound(N);
        var raw_vals: [N * 4]f32 = undefined;
        for (&raw_vals, 0..) |*v, i| v.* = @floatFromInt(i + 1);
        for (0..2) |li| {
            const k = try mlx.newData(&raw_vals, &.{ 1, 1, @intCast(N), 4 }, .float32);
            defer _ = mlx.mlx_array_free(k);
            const v = try mlx.newData(&raw_vals, &.{ 1, 1, @intCast(N), 4 }, .float32);
            defer _ = mlx.mlx_array_free(v);
            var view = try kv1.update(@intCast(li), k, v, cpu, 0);
            view.deinit();
        }
        try testing.expectEqual(N, kv1.step);
        const st = try model.prefix_cache.?.commit(&kv1, &prompt, false);
        try testing.expectEqual(prefix_cache_mod.CommitStatus{ .ok = N }, st);
    }
    try testing.expectEqual(@as(usize, 1), model.prefix_cache.?.entries.items.len);
    const valid_kv_bytes = model.prefix_cache.?.entries.items[0].kv_bytes;
    try testing.expect(valid_kv_bytes > 0);

    var prompt2: [N + 1]u32 = undefined;
    @memcpy(prompt2[0..N], &prompt);
    prompt2[N] = 9999;
    var kv2 = try KVCache.init(a, 2);
    defer kv2.deinit();
    kv2.bound(N + 1);
    var moe_off: usize = 0;
    const lr = try model.prefix_cache.?.lookupAndRestore(&kv2, &moe_off, null, cpu, &prompt2, false, 0, null);
    try testing.expectEqual(N, lr.matched);
    try testing.expectEqual(N, kv2.step);
    for (kv2.entries) |le| {
        try testing.expect(le.initialized);
        try testing.expect(le.shared_view);
    }

    var legacy_gen: ?Generator = null;
    var salvage: Generator.CancelledCheckpointSink = .{ .forwarded = N };
    var ring_cps: prefix_cache_mod.SlotRingCps = .{};
    defer ring_cps.deinit();
    var prefill_progress: slot_mod.PrefillProgress = .{};
    var restored_disk: ?@import("kv_disk_client.zig").RestoredRows = null;
    var restored_entry: u64 = lr.entry_id;
    var restored_whole: bool = lr.whole_entry;
    var cached_tokens: u32 = @intCast(lr.matched);
    const finished: bool = false;
    var error_code: ?[]const u8 = null;
    var cancelled = std.atomic.Value(bool).init(true);
    var detached = std.atomic.Value(bool).init(false);
    var state: sched_policy.SlotState = .decoding;
    var prefix_committed: bool = false;
    var state_released: bool = false;

    var dummy_sch: u8 = 0;
    var queue_mu: std.Io.Mutex = .init;
    const hooks = prefix_ops.PrefixHooks.forTest(.{}); // commits_at_cull returns false
    const host: prefix_ops.PrefixHost = .{
        .raw = @ptrCast(&dummy_sch),
        .allocator = a,
        .io = io,
        .queue_mu = &queue_mu,
        .hooks = &hooks,
    };
    const sv = prefix_ops.PrefixSlot.forTest(.{
        .raw = @as(*prefix_ops.SlotOpaque, @ptrCast(&kv2)),
        .allocator = a,
        .model = model,
        .cache = &kv2,
        .decode_state = &legacy_gen,
        .cancelled_salvage = &salvage,
        .full_prompt = &prompt2,
        .ring_cps = &ring_cps,
        .prefill_progress = &prefill_progress,
        .restored_disk = &restored_disk,
        .restored_entry = &restored_entry,
        .restored_whole = &restored_whole,
        .cached_tokens = &cached_tokens,
        .finished = &finished,
        .error_code = &error_code,
        .cancelled = &cancelled,
        .detached = &detached,
        .state = &state,
        .prefix_committed = &prefix_committed,
        .state_released = &state_released,
        .was_pad_only = true,
    });

    const CommitBridge = struct {
        host: prefix_ops.PrefixHost,
        slot: *const prefix_ops.PrefixSlot,
        fn cb(ctx: ?*const anyopaque, _: *prefix_ops.SchedOpaque, _: *prefix_ops.SlotOpaque) void {
            const b: *const @This() = @ptrCast(@alignCast(ctx.?));
            prefix_ops.commitSlotIfApplicable(b.host, b.slot);
        }
    };
    var cb_ctx: CommitBridge = .{ .host = host, .slot = &sv };
    const commit_hook: prefix_ops.CommitHook = .{ .ctx = &cb_ctx, .call = CommitBridge.cb };

    // Stage A: postPrefillTerminalWith commits BEFORE releaseSharedViews() even when commitsAtCull == false.
    try testing.expect(slot_exit.postPrefillTerminalWith(host, &sv, commit_hook));
    try testing.expect(prefix_committed);
    try testing.expect(state_released);

    // Stage B: cleanupSlot skips redundant commit and preserves the intact HotPrefixCache entry.
    slot_exit.cleanupSlot(host, &sv);
    try testing.expectEqual(@as(usize, 1), model.prefix_cache.?.entries.items.len);
    const after_entry = &model.prefix_cache.?.entries.items[0];
    try testing.expectEqual(valid_kv_bytes, after_entry.kv_bytes);

    var kv3 = try KVCache.init(a, 2);
    defer kv3.deinit();
    kv3.bound(N + 1);
    var moe_off3: usize = 0;
    const lr3 = try model.prefix_cache.?.lookupAndRestore(&kv3, &moe_off3, null, cpu, &prompt2, false, 0, null);
    try testing.expectEqual(N, lr3.matched);
    for (kv3.entries) |le| {
        try testing.expect(le.initialized);
    }
}

test "R3S-11: live_unflushed idle park does not starve tiers_declined rearm check for 300s" {
    const control_plane = @import("scheduler/control_plane.zig");
    const saved_warm = control_plane.shared().gpu_warm_secs;
    control_plane.shared().gpu_warm_secs = 0;
    defer control_plane.shared().gpu_warm_secs = saved_warm;

    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("rearm-starve-test", "/nonexistent", 1);
    var cpu = try model_load.headlessStubCpuState(testing.allocator);
    defer model_load.freeCpuState(testing.allocator, &cpu);

    const sch = try Scheduler.init(testing.allocator, testing.io, .{
        .registry = reg,
        .entry = entry,
        .config = cpu.config,
        .tok = cpu.tok,
        .chat_config = cpu.chat_config,
        .model_dir = "/nonexistent",
        .no_initial_load = true,
    }, 1);
    defer sch.deinit();

    // Wait until inferenceLoop is parked idle.
    var waited_ms: usize = 0;
    while (waited_ms < 500) : (waited_ms += 1) {
        sch.queue_mu.lockUncancelable(testing.io);
        const parked = sch.parked;
        sch.queue_mu.unlock(testing.io);
        if (parked) break;
        testing.io.sleep(.fromMilliseconds(1), .awake) catch {};
    }

    // Arm both live_unflushed (300s idle timer) and a declined tier due for rearm in 25ms.
    const short_wait: u64 = 25 * std.time.ns_per_ms;
    sch.queue_mu.lockUncancelable(testing.io);
    sch.live_unflushed.store(true, .release);
    sch.tiers_declined.store(1, .release);
    sch.rearm.wait_ns = short_wait;
    sch.rearm.sw = io_util.Stopwatch.init(testing.io);
    sch.queue_cond.broadcast(testing.io);
    sch.queue_mu.unlock(testing.io);

    // rearmDeclinedTiers must run promptly and advance rearm.wait_ns instead of starving for 300s.
    var fired = false;
    var poll_ms: usize = 0;
    while (poll_ms < 500) : (poll_ms += 1) {
        sch.queue_mu.lockUncancelable(testing.io);
        const wait_now = sch.rearm.wait_ns;
        const parked_now = sch.parked;
        sch.queue_mu.unlock(testing.io);
        if (parked_now and wait_now != short_wait) {
            fired = true;
            break;
        }
        testing.io.sleep(.fromMilliseconds(5), .awake) catch {};
    }
    try testing.expect(fired);
}

test "releaseRequestState frees Cooler slot KV, SSM/QSA, and Generator GPU state and trims pool before drainSlots" {
    try mlx.requireGpu();
    const ta = testing.allocator;
    const ledger_mod = @import("billing/ledger.zig");
    const qsa_state = @import("qwen4/qwen4_qsa_state.zig");

    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const wide = mlx.engine.widePhase();
    defer wide.end();

    mlx.engine.close();
    mlx.engine.trim();
    const baseline = mlx.engine.poolTotal();

    var led: ledger_mod.Ledger = .{};
    led.setBudget(1 << 30);
    try led.reserve(.state, 16 << 20, null);

    var cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 2,
        .full_attention_interval = 2,
        .expert_layout = .trellis_k4,
        .expert_quant_codebook = .spec1,
    };
    cfg.static_ledger = &led;

    var reg = try ModelRegistry.init(ta, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const model = try reg.registerStub("cooler-release", "/stub", 1);
    model.config = &cfg;
    defer model.config = null;

    var slot = Slot.initForTest(testing.io, ta, model);
    var gen_xfm: trunk.Trunk = undefined;
    gen_xfm.s = s;
    gen_xfm.config = cfg;
    gen_xfm.arch_state = .{};
    defer {
        slot.cache.deinit();
        if (slot.ssm_entries) |entries| {
            for (entries) |*e| {
                trunk.ssmFreeSpecCapture(e);
                trunk.ssm_cache.ssmFreeFixed(e);
                if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
                if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
                qsa_state.ssmFreeQsaState(e);
            }
            ta.free(entries);
        }
        if (slot.vision_embeddings) |ve| _ = mlx.mlx_array_free(ve);
        if (slot.legacy_gen) |*g| g.deinit(ta);
    }
    slot.cache.deinit();
    slot.cache = try KVCache.initWithConfig(ta, 2, .affine(8));
    slot.cache.entries[1].keys = try mlx_pages.inPlaceBuffer(&.{ 1, 2, 256, 64 }, .uint32, s);
    slot.cache.entries[1].values = try mlx_pages.inPlaceBuffer(&.{ 1, 2, 256, 64 }, .uint32, s);
    slot.cache.entries[1].keys_scales = try mlx_pages.inPlaceBuffer(&.{ 1, 2, 256, 4 }, .bfloat16, s);
    slot.cache.entries[1].keys_biases = try mlx_pages.inPlaceBuffer(&.{ 1, 2, 256, 4 }, .bfloat16, s);
    slot.cache.entries[1].values_scales = try mlx_pages.inPlaceBuffer(&.{ 1, 2, 256, 4 }, .bfloat16, s);
    slot.cache.entries[1].values_biases = try mlx_pages.inPlaceBuffer(&.{ 1, 2, 256, 4 }, .bfloat16, s);
    slot.cache.entries[1].offset = 256;
    slot.cache.entries[1].initialized = true;
    slot.cache.step = 256;

    const entries = try ta.alloc(trunk.SSMCacheEntry, 2);
    for (entries) |*e| e.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = 4 };
    slot.ssm_entries = entries;
    try mlx.check(mlx.mlx_zeros(&entries[0].ssm_state, &.{ 1, 16, 128, 128 }, 4, .float32, s));
    try mlx.check(mlx.mlx_array_eval(entries[0].ssm_state));
    entries[0].initialized = true;
    const acc = qsa_state.qsaAccel(&entries[1]);
    acc.pooled_buf = try mlx_pages.inPlaceBuffer(&.{ 1, 512, 128 }, .bfloat16, s);
    acc.score_buf = try mlx_pages.inPlaceBuffer(&.{ 1, 1, 128, 512 }, .float32, s);
    try mlx.check(mlx.mlx_array_eval(acc.pooled_buf.array));
    try mlx.check(mlx.mlx_array_eval(acc.score_buf.array));

    var ve = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&ve, &.{ 1, 64, 128 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(ve));
    slot.vision_embeddings = ve;

    var last_h = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&last_h, &.{ 1, 1, 256 }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(last_h));
    var gen = Generator.initForTest(&gen_xfm, slot.ctx, &.{}, testing.io);
    gen.max_tokens = 16;
    gen.prompt_tokens = 1;
    gen.completion_tokens = 3;
    gen.last_hidden = last_h;
    gen.has_last_hidden = true;
    slot.legacy_gen = gen;

    slot.ledger = .{ .reach = 16 << 20 };
    slot.bindCtxForTest();
    try testing.expect(slot.cache.residentBytes() > 0);
    try testing.expect(mlx.engine.poolTotal() > baseline);

    // Release request state WITHOUT calling `complete()` / `drainSlots()` / `Slot.deinit()`.
    releaseRequestState(&slot, "slot release");
    try testing.expectEqual(@as(u64, 0), led.of(.state));
    try testing.expectEqual(@as(u64, 0), slot.cache.residentBytes());
    try testing.expectEqual(@as(u64, 0), scheduler.slotStateBytes(&slot));
    try testing.expect(slot.vision_embeddings == null);
    try testing.expect(!slot.legacy_gen.?.has_last_hidden);
    // Scalar metrics on Generator remain intact for post-release logging.
    try testing.expectEqual(@as(usize, 3), slot.legacy_gen.?.completion_tokens);
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolFree());
    try testing.expectEqual(baseline, mlx.engine.poolTotal());
}

test "recoverTickState unwinds a leaked armed into, into_taken, and recording, leaving clean or suspended state alone" {
    const t = testing;
    const prev_session = plan_api.current().*;
    defer plan_api.current().* = prev_session;
    plan_api.current().* = .{};
    const mgr = engine_core.test_hooks.arenaMgrPtr();
    mgr.resetSuspendedForTest();
    // LIFO: unsuspends first, then clears any leaked into_next / into_taken / session even on assertion failure.
    defer _ = engine_core.recoverTickState();
    defer mgr.resetSuspendedForTest();

    try t.expect(engine_core.recoverTickState() == null);

    var dst: engine_core.Tensor = undefined;
    _ = try engine_core.into(&dst);
    try t.expectEqualStrings("leaked armed into", engine_core.recoverTickState().?);
    try t.expect(engine_core.recoverTickState() == null);

    // Leaked `into_taken` (freshOut consumed `into_next`, then failed before `Into.end()`).
    var fake_store: engine_core.Store = undefined;
    engine_core.test_hooks.intoTakenPtr().* = &fake_store;
    try t.expectEqualStrings("leaked armed into", engine_core.recoverTickState().?);
    try t.expect(engine_core.test_hooks.intoTakenPtr().* == null);
    try t.expect(engine_core.recoverTickState() == null);

    // Leaked `.real` / `.dry` recording calls `endRecording` with `"leaked recording"` and clears `into_taken`.
    plan_api.current().* = .{ .mode = .real };
    engine_core.test_hooks.intoTakenPtr().* = &fake_store;
    try t.expectEqualStrings("leaked recording", engine_core.recoverTickState().?);
    try t.expectEqual(plan_api.Mode.off, plan_api.current().mode);
    try t.expect(engine_core.test_hooks.intoTakenPtr().* == null);

    plan_api.current().* = .{ .mode = .dry };
    try t.expectEqualStrings("leaked recording", engine_core.recoverTickState().?);
    try t.expectEqual(plan_api.Mode.off, plan_api.current().mode);

    // A suspended outer execution is never touched.
    _ = try engine_core.into(&dst);
    mgr.suspended_depth = 1;
    try t.expect(engine_core.recoverTickState() == null);
    mgr.resetSuspendedForTest();
    try t.expectEqualStrings("leaked armed into", engine_core.recoverTickState().?);
}

test "prefillUnitWithHosted preserves refused_why for failPrefill and prefillUnitSettledWith drains on cancel" {
    const t = testing;
    const allocator = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(t.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/prefill_refusal.log", .{dir});

    const saved_level = log.getLevel();
    log.setLevel(.info);
    defer log.setLevel(saved_level);
    try log.openFile(path, 0);
    defer log.closeFile();

    var reg = try ModelRegistry.init(allocator, t.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "m", 10);
    var sch = coldLoadTestScheduler(reg);
    defer sch.decoding.deinit(allocator);
    defer sch.pending.deinit(allocator);
    defer sch.prefilling.deinit(allocator);
    defer sch.admin.deinit(allocator);

    const refusal_msg = "kv_quant.appendAffineInPlace: test prefill refusal detail";
    defer _ = mlx.engine.takeRefusal();

    // 1. prefillUnitWithHosted returns the raw error without double-settling, so failPrefill logs `refused_why`.
    var slot = Slot.initForTest(t.io, allocator, entry);
    defer if (slot.error_code) |ec| if (ec.ptr != slot_mod.static_error_name.ptr) allocator.free(ec);
    slot.request_id = 712;
    slot.cancelled.store(true, .release);

    mlx.engine.setRefusal(refusal_msg);
    const err = if (sched_hooks.prefillUnitWithHosted(&sch, &slot, null, null)) |_|
        return error.TestUnexpectedResult
    else |e|
        e;
    try t.expectEqual(error.Cancelled, err);
    failPrefill(&slot, err);
    try t.expect(mlx.engine.takeRefusal() == null);
    log.closeFile();

    const text = try tmp.dir.readFileAlloc(t.io, "prefill_refusal.log", allocator, .limited(4096));
    defer allocator.free(text);
    errdefer std.debug.print("prefill_refusal log: {s}\n", .{text});
    try t.expect(std.mem.indexOf(u8, text, refusal_msg) != null);
    try t.expect(std.mem.indexOf(u8, text, "req=712") != null);

    // 2. prefillUnitSettledWith drains any stale refusal and unwinds leaked armed into on `.Cancelled`.
    var slot2 = Slot.initForTest(t.io, allocator, entry);
    slot2.request_id = 713;
    slot2.cancelled.store(true, .release);
    var cancel_dst: engine_core.Tensor = undefined;
    _ = try engine_core.into(&cancel_dst);
    defer _ = engine_core.recoverTickState();
    mlx.engine.setRefusal("stale cancel refusal");
    const outcome = sched_hooks.prefillUnitSettledWith(&sch, &slot2, null, null);
    try t.expect(outcome == .cancelled);
    try t.expect(mlx.engine.takeRefusal() == null);
    try t.expect(engine_core.recoverTickState() == null);
}

test "mtp_tick.failRows unwinds leaked Cooler tick state, drains refusal, and marks all rows errored" {
    const t = testing;
    const allocator = t.allocator;
    var reg = try ModelRegistry.init(allocator, t.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "m", 10);

    var s0 = Slot.initForTest(t.io, allocator, entry);
    defer if (s0.error_code) |e| if (e.ptr != slot_mod.static_error_name.ptr) allocator.free(e);
    s0.request_id = 901;
    var s1 = Slot.initForTest(t.io, allocator, entry);
    defer if (s1.error_code) |e| if (e.ptr != slot_mod.static_error_name.ptr) allocator.free(e);
    s1.request_id = 902;

    const prev_session = plan_api.current().*;
    defer plan_api.current().* = prev_session;
    plan_api.current().* = .{};
    defer _ = engine_core.recoverTickState();
    defer _ = mlx.engine.takeRefusal();

    var dst: engine_core.Tensor = undefined;
    _ = try engine_core.into(&dst);
    mlx.engine.setRefusal("mtp_group_verify: test cooler refusal");

    mtp_tick.failRows(&.{ &s0, &s1 }, error.TensorUnsupported);
    try t.expectEqualStrings("TensorUnsupported", s0.error_code.?);
    try t.expectEqualStrings("TensorUnsupported", s1.error_code.?);
    try t.expect(mlx.engine.takeRefusal() == null);
    try t.expect(engine_core.recoverTickState() == null);
}

test "sessionModeName names each session mode for a log line" {
    const t = testing;
    const prev_session = plan_api.current().*;
    defer plan_api.current().* = prev_session;
    plan_api.current().* = .{ .mode = .off };
    try t.expectEqualStrings("off", engine_core.sessionModeName());
    plan_api.current().* = .{ .mode = .real };
    try t.expectEqualStrings("record", engine_core.sessionModeName());
    plan_api.current().* = .{ .mode = .dry };
    try t.expectEqualStrings("record", engine_core.sessionModeName());
    plan_api.current().* = .{ .mode = .narrow };
    try t.expectEqualStrings("narrow", engine_core.sessionModeName());
    plan_api.current().* = .{ .mode = .wide };
    try t.expectEqualStrings("wide", engine_core.sessionModeName());
}

test "sample_arena.begin refuses to open inside an open arena execution" {
    const t = testing;
    var st: sample_arena.State = .{ .planned = true };
    defer st.deinit();
    var host: arena_host.ArenaHost = undefined;
    const prev_session = plan_api.current().*;
    defer plan_api.current().* = prev_session;

    plan_api.current().* = .{ .mode = .narrow };
    try t.expect(!(try sample_arena.begin(&st, &host, undefined, .{ .entry = .step })));
    plan_api.current().* = .{ .mode = .wide };
    try t.expect(!(try sample_arena.begin(&st, &host, undefined, .{ .entry = .step })));
    // Not planned: no execution either way.
    st.planned = false;
    plan_api.current().* = .{};
    try t.expect(!(try sample_arena.begin(&st, &host, undefined, .{ .entry = .step })));
}

/// The inference thread's answer to the next posted unload: it completes the request as the real handler does.
const FinishNextUnload = struct {
    sch: *Scheduler,
    stop: std.atomic.Value(bool) = .init(false),
    fn run(self: *@This()) void {
        const s = self.sch;
        s.queue_mu.lockUncancelable(s.io);
        while (s.admin.items.items.len == 0 and !self.stop.load(.acquire)) s.queue_cond.waitUncancelable(s.io, &s.queue_mu);
        if (s.admin.items.items.len == 0) return s.queue_mu.unlock(s.io);
        const req = s.admin.items.orderedRemove(0).unload_model;
        s.queue_mu.unlock(s.io);
        req.done_mu.lockUncancelable(s.io);
        req.done = true;
        req.done_cond.broadcast(s.io);
        req.done_mu.unlock(s.io);
    }
    fn end(self: *@This()) void {
        self.stop.store(true, .release);
        self.sch.queue_mu.lockUncancelable(self.sch.io);
        self.sch.queue_cond.broadcast(self.sch.io);
        self.sch.queue_mu.unlock(self.sch.io);
    }
};

test "a failed decode tick drains its refusal and leaves the model unloadable once the slot releases it" {
    const allocator = testing.allocator;
    var reg = try ModelRegistry.init(allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "m", 10);
    reg.mutex.lockUncancelable(testing.io);
    reg.markReadyLocked(entry, 10);
    reg.mutex.unlock(testing.io);
    var sch = coldLoadTestScheduler(reg);
    defer sch.decoding.deinit(allocator);
    defer sch.pending.deinit(allocator);
    defer sch.prefilling.deinit(allocator);
    defer sch.admin.deinit(allocator);

    var slot = Slot.initForTest(testing.io, allocator, entry);
    defer if (slot.error_code) |e| allocator.free(e);
    slot.request_id = 1631;
    slot.state = .decoding;

    mlx.engine.setRefusal("kv_quant.appendAffineInPlace: an append whose keys and values do not fit the affine kernel");
    failTick(&.{&slot}, error.TensorUnsupported, "[test]");
    try testing.expectEqualStrings("TensorUnsupported", slot.error_code.?);
    // The failure drained the refusal: no stale reason reaches the next request.
    try testing.expect(mlx.engine.takeRefusal() == null);

    // The connection completes the slot and releases the model: the refcount drains at once, no 30 s wait.
    entry.refcount.store(1, .release);
    sch.release(entry);
    try testing.expectEqual(@as(u32, 0), entry.refcount.load(.acquire));

    const drain_was = Scheduler.unloadDrainMsPtr().*;
    Scheduler.unloadDrainMsPtr().* = 0;
    defer Scheduler.unloadDrainMsPtr().* = drain_was;
    var finish = FinishNextUnload{ .sch = &sch };
    const th = try std.Thread.spawn(.{}, FinishNextUnload.run, .{&finish});
    sch.unloadModel("m") catch |e| {
        finish.end();
        th.join();
        return e;
    };
    th.join();
    reg.mutex.lockUncancelable(testing.io);
    if (entry.state == .evicting) reg.unmarkEvictingLocked(entry);
    reg.mutex.unlock(testing.io);
}

test "runLoadCommand never touches req after run_load_fn signals req.done so caller stack unwind cannot UAF" {
    const allocator = testing.allocator;
    var reg = try ModelRegistry.init(allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m-uaf", "m-uaf", 10);
    var sch = coldLoadTestScheduler(reg);
    defer sch.decoding.deinit(allocator);
    defer sch.pending.deinit(allocator);
    defer sch.prefilling.deinit(allocator);
    defer sch.admin.deinit(allocator);

    const State = struct {
        fn runLoad(s: *Scheduler, req: *LoadRequest) bool {
            const e = req.entry;
            s.current_model = e;
            // Simulate finishLoadRequest waking the caller thread and popping `req` off its stack
            // before runLoadRequest returns: poison and free `req` immediately.
            @memset(std.mem.asBytes(req), 0xAA);
            s.allocator.destroy(req);
            return true;
        }
    };

    const req = try allocator.create(LoadRequest);
    req.* = .{
        .entry = entry,
        .config = undefined,
        .tok = undefined,
        .chat_config = undefined,
        .model_dir = "",
    };
    const ok = scheduler.inference_loop_mod.runLoadCommand(&sch, req, State.runLoad);
    try testing.expect(ok);
    try testing.expectEqual(@as(?*LoadedModel, entry), sch.model_runtime.entry);
}

test "verifyTpProfilesWith detects cross-rank profile mismatch before commit and passes when fingerprints match" {
    const MatchTransport = struct {
        fn bcast(_: []u8) anyerror!void {}
        fn minU32(v: u32) anyerror!u32 {
            return v;
        }
    };
    try model_load.verifyTpProfilesWith(null, MatchTransport.bcast, MatchTransport.minU32);

    const MismatchTransport = struct {
        fn bcast(buf: []u8) anyerror!void {
            buf[0] ^= 0xFF;
        }
        fn minU32(v: u32) anyerror!u32 {
            return v;
        }
    };
    try expectError(
        error.SushiTpConfigMismatch,
        model_load.verifyTpProfilesWith(null, MismatchTransport.bcast, MismatchTransport.minU32),
    );

    const FollowerMismatchTransport = struct {
        fn bcast(_: []u8) anyerror!void {}
        fn minU32(_: u32) anyerror!u32 {
            return 0;
        }
    };
    try expectError(
        error.SushiTpConfigMismatch,
        model_load.verifyTpProfilesWith(null, FollowerMismatchTransport.bcast, FollowerMismatchTransport.minU32),
    );
}

test "S2 pointRequestStamp: stable across steady-state decode (pos & version) and invalidates on every billed buffer" {
    const pointRequestStamp = scheduler.queue_ops_mod.pointRequestStamp;
    const DummyArr = struct { ctx: ?*anyopaque = null };
    const DummyBuf = struct { array: DummyArr = .{} };
    const DummyStore = struct { n: usize = 0, cap: usize = 0, bufs: [2]DummyBuf = @splat(.{}) };

    // 1. Union-layer request (union LayerState .sliding/.dsa + mtp_state.layers + 9-slot mark/point_fixed).
    const MockSliding = struct {
        k_bf16: ?DummyArr = null,
        v_bf16: ?DummyArr = null,
        k_q: ?DummyArr = null,
        k_s: ?DummyArr = null,
        k_b: ?DummyArr = null,
        v_q: ?DummyArr = null,
        v_s: ?DummyArr = null,
        v_b: ?DummyArr = null,
    };
    const MockDsa = struct {
        kv_bf16: ?DummyStore = null,
        k_qstore: ?DummyStore = null,
        v_qstore: ?DummyStore = null,
        summary_init: bool = false,
        summary: DummyStore = .{},
        pending_k_buf: ?DummyArr = null,
        pending_z_buf: ?DummyArr = null,
    };
    const MockUnionLayer = union(enum) { sliding: MockSliding, dsa: MockDsa };
    const MockMtpState = struct {
        num_layers: usize = 0,
        layers: [2]MockUnionLayer = .{ .{ .sliding = .{} }, .{ .sliding = .{} } },
        tail_h: [2]?DummyArr = .{ null, null },
        mark_tail_h: [2]?DummyArr = .{ null, null },
        mark_kv: [2][6]?DummyArr = @splat(@splat(null)),
    };
    const MockUnionReq = struct {
        reach: usize = 0,
        pos: usize = 0,
        epoch: u64 = 1,
        version: u64 = 0,
        point_takes: u64 = 0,
        num_layers: usize = 2,
        marked: bool = false,
        seat: ?u8 = null,
        kv: trunk.KVQuantConfig = .dense,
        state: [2]MockUnionLayer = .{ .{ .sliding = .{} }, .{ .dsa = .{} } },
        logits_fixed: [2]?DummyArr = .{ null, null },
        last_hidden: ?DummyArr = null,
        hidden_fixed: ?DummyArr = null,
        verify_hiddens_fixed: ?DummyArr = null,
        mark_fixed: [2][9]?DummyArr = @splat(@splat(null)),
        point_fixed: [2][2][9]?DummyArr = @splat(@splat(@splat(null))),
        mtp_state: MockMtpState = .{},
    };

    var dummy_a: u8 = 0;
    var dummy_b: u8 = 0;
    const arr_a: DummyArr = .{ .ctx = &dummy_a };
    const arr_b: DummyArr = .{ .ctx = &dummy_b };

    var u_req: MockUnionReq = .{};
    // Unreserved (`reach == 0`) -> null.
    try testing.expectEqual(@as(?u64, null), pointRequestStamp(1, &u_req));

    // Steady-state decode: advancing `pos`, `version`, and `marked` within `reach` keeps stamp identical!
    u_req.reach = 1024;
    u_req.pos = 128;
    const base_u = pointRequestStamp(1, &u_req) orelse return error.TestUnexpectedResult;
    u_req.pos = 512;
    u_req.version += 17;
    u_req.marked = true;
    try testing.expectEqual(@as(?u64, base_u), pointRequestStamp(1, &u_req));
    u_req.pos = 1024;
    u_req.version += 1;
    try testing.expectEqual(@as(?u64, base_u), pointRequestStamp(1, &u_req));
    // Past reach -> null (forces live recompute).
    u_req.pos = 1025;
    try testing.expectEqual(@as(?u64, null), pointRequestStamp(1, &u_req));
    u_req.pos = 512;

    // Every billed buffer invalidates the stamp:
    try testing.expect(pointRequestStamp(2, &u_req).? != base_u);
    u_req.state[0].sliding.v_bf16 = arr_a;
    try testing.expect(pointRequestStamp(1, &u_req).? != base_u);
    u_req.state[0].sliding.v_bf16 = null;
    u_req.state[1].dsa.kv_bf16 = .{ .n = 1, .cap = 1024, .bufs = .{ .{ .array = arr_a }, .{} } };
    try testing.expect(pointRequestStamp(1, &u_req).? != base_u);
    u_req.state[1].dsa.kv_bf16 = null;
    u_req.state[1].dsa.summary_init = true;
    u_req.state[1].dsa.summary = .{ .n = 1, .cap = 128, .bufs = .{ .{ .array = arr_a }, .{} } };
    try testing.expect(pointRequestStamp(1, &u_req).? != base_u);
    u_req.state[1].dsa.summary_init = false;
    u_req.state[1].dsa.pending_z_buf = arr_a;
    try testing.expect(pointRequestStamp(1, &u_req).? != base_u);
    u_req.state[1].dsa.pending_z_buf = null;
    // Non-[0][0] mark_fixed and point_fixed slots (e.g. DSA slots[7]/slots[8]).
    u_req.mark_fixed[1][8] = arr_a;
    try testing.expect(pointRequestStamp(1, &u_req).? != base_u);
    u_req.mark_fixed[1][8] = null;
    u_req.point_fixed[1][1][7] = arr_a;
    try testing.expect(pointRequestStamp(1, &u_req).? != base_u);
    u_req.point_fixed[1][1][7] = null;
    // MTP layer state, mark_kv, and tail_h.
    u_req.mtp_state.num_layers = 1;
    const mtp_base = pointRequestStamp(1, &u_req).?;
    try testing.expect(mtp_base != base_u);
    u_req.mtp_state.layers[0].sliding.k_bf16 = arr_a;
    try testing.expect(pointRequestStamp(1, &u_req).? != mtp_base);
    u_req.mtp_state.layers[0].sliding.k_bf16 = null;
    u_req.mtp_state.mark_kv[0][5] = arr_b;
    try testing.expect(pointRequestStamp(1, &u_req).? != mtp_base);
    u_req.mtp_state.mark_kv[0][5] = null;
    u_req.mtp_state.num_layers = 0;
    u_req.logits_fixed[1] = arr_a;
    const u_log_a = pointRequestStamp(1, &u_req).?;
    try testing.expect(u_log_a != base_u);
    u_req.logits_fixed[1] = arr_b;
    try testing.expect(pointRequestStamp(1, &u_req).? != u_log_a);

    // 2. Pooled-indexer shaped request (struct LayerState + point_hidden + picks_fixed[l][1] + last_picks).
    const MockPicks = struct { rows: DummyArr, keep: DummyArr };
    const MockPooledLayer = struct {
        c: ?DummyArr = null,
        c_scales: ?DummyArr = null,
        c_biases: ?DummyArr = null,
        k_pe: ?DummyArr = null,
        open_buf: ?DummyArr = null,
        rows: ?DummyStore = null,
        pooled: ?DummyStore = null,
    };
    const MockPooledModel = struct { config: struct { layers: usize = 2 } = .{} };
    const MockPooledReq = struct {
        model: ?*const MockPooledModel = null,
        reach: usize = 1024,
        pos: usize = 128,
        epoch: u64 = 1,
        version: u64 = 0,
        point_takes: u32 = 0,
        seat: ?u8 = null,
        kv: trunk.KVQuantConfig = .dense,
        state: [2]MockPooledLayer = @splat(.{}),
        logits_fixed: [2]?DummyArr = .{ null, null },
        last_hidden: ?DummyArr = null,
        hidden_fixed: ?DummyArr = null,
        mark_hidden: ?DummyArr = null,
        rows_streams: ?DummyArr = null,
        mark_fixed: [2][4]?DummyArr = @splat(@splat(null)),
        point_fixed: [2][2][4]?DummyArr = @splat(@splat(@splat(null))),
        point_hidden: [2]?DummyArr = .{ null, null },
        last_picks: [2]?MockPicks = .{ null, null },
        key_journal: [2]?DummyArr = .{ null, null },
        picks_rows: [2][2]?DummyArr = @splat(.{ null, null }),
        picks_fixed: [2][2]?DummyArr = @splat(.{ null, null }),
    };
    const pooled_m: MockPooledModel = .{};
    var p_req: MockPooledReq = .{ .model = &pooled_m };
    const base_p = pointRequestStamp(9, &p_req) orelse return error.TestUnexpectedResult;
    // Steady-state decode (`pos` & `version` advance) -> identical stamp.
    p_req.pos = 900;
    p_req.version += 42;
    try testing.expectEqual(@as(?u64, base_p), pointRequestStamp(9, &p_req));
    // All pooled billed buffers invalidate the stamp:
    p_req.state[1].pooled = .{ .n = 1, .cap = 64, .bufs = .{ .{ .array = arr_a }, .{} } };
    try testing.expect(pointRequestStamp(9, &p_req).? != base_p);
    p_req.state[1].pooled = null;
    p_req.point_hidden[1] = arr_a;
    try testing.expect(pointRequestStamp(9, &p_req).? != base_p);
    p_req.point_hidden[1] = null;
    p_req.picks_fixed[1][1] = arr_b;
    try testing.expect(pointRequestStamp(9, &p_req).? != base_p);
    p_req.picks_fixed[1][1] = null;
    p_req.last_picks[1] = .{ .rows = arr_a, .keep = arr_b };
    try testing.expect(pointRequestStamp(9, &p_req).? != base_p);
    p_req.last_picks[1] = null;
    p_req.mark_fixed[1][3] = arr_a;
    try testing.expect(pointRequestStamp(9, &p_req).? != base_p);
}

test "queue_ops: the decoding set's bucket keeps the two entries a slot and its neighbour hash to" {
    const queue_ops = scheduler.queue_ops_mod;
    // `gaugeState` hashes `decoding` into a stack set and probes linearly, comparing pointers: two slots in the same
    // bucket must both be found, not one overwriting the other. The bucket reads only the address, so two addresses
    // a whole bucket ring apart stand in for the slots; nothing dereferences them.
    const ring = (@as(usize, 1) << 4) * queue_ops.decoding_buckets;
    const base = std.mem.alignForward(usize, 0x10_0000, @alignOf(Slot));
    const a: *Slot = @ptrFromInt(base);
    const b: *Slot = @ptrFromInt(base + ring);
    try std.testing.expectEqual(queue_ops.decodingBucket(a), queue_ops.decodingBucket(b));
    var buckets: [queue_ops.decoding_buckets]?*Slot = @splat(null);
    for ([_]*Slot{ a, b }) |slot| {
        var idx = queue_ops.decodingBucket(slot);
        while (buckets[idx]) |occupant| : (idx = (idx + 1) & (queue_ops.decoding_buckets - 1)) {
            if (occupant == slot) break;
        } else buckets[idx] = slot;
    }
    for ([_]*Slot{ a, b }) |slot| {
        var idx = queue_ops.decodingBucket(slot);
        const found = while (buckets[idx]) |occupant| : (idx = (idx + 1) & (queue_ops.decoding_buckets - 1)) {
            if (occupant == slot) break true;
        } else false;
        try std.testing.expect(found);
    }
}

test "packed prefill keeps a joint failure until the lead unwinds" {
    const close = scheduler.inference_loop_mod.closePackedGroupIfDone;
    var group: prefill_job.PackedGroup = .{ .n = 2, .done = true, .failed = error.OutOfMemory };
    var loop: LoopState = .{ .packed_group = &group, .packed_recruit_depth = 1 };
    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    sch.packed_group = &group;
    close(&sch, &loop);
    try testing.expect(group.failed.? == error.OutOfMemory);
    try testing.expect(sch.packed_group == @as(?*anyopaque, @ptrCast(&group)));
    loop.packed_recruit_depth = 0;
    close(&sch, &loop);
    try testing.expect(sch.packed_group == null);
    try testing.expect(group.failed == null);
}

test "runTpFollowerIfNeeded sets shutdown_requested and wakes shutdown pipe on follower exit" {
    const runtime_state = @import("runtime_state.zig");
    const tp = @import("tp.zig");
    const shut = &runtime_state.shared().shutdown_requested;
    const prev_shutdown = shut.swap(false, .acq_rel);
    const prev_hook = tp.swapOnLostHook(null);
    defer {
        tp.setOnLostHook(prev_hook);
        tp.deinit();
        shut.store(prev_shutdown, .release);
        runtime_state.drainShutdownWakeIfNotRequested();
    }

    const rfd = runtime_state.ensureShutdownWake();
    try testing.expect(rfd >= 0);
    runtime_state.drainShutdownWakeIfNotRequested();

    // Non-follower (TP1): returns false and leaves shutdown_requested untouched.
    tp.shared().size = 1;
    tp.shared().rank = 0;
    try testing.expect(!scheduler.runTpFollowerIfNeeded(null));
    try testing.expect(!shut.load(.acquire));

    // Follower (size > 1, rank > 0): exit sets shutdown_requested = true AND wakes pipe (not drained/ignored).
    tp.shared().size = 2;
    tp.shared().rank = 1;
    try testing.expect(scheduler.runTpFollowerIfNeeded(null));
    try testing.expect(shut.load(.acquire));
    runtime_state.drainShutdownWakeIfNotRequested();
    var pfd = [_]std.posix.pollfd{.{ .fd = rfd, .events = std.posix.POLL.IN, .revents = 0 }};
    try testing.expectEqual(@as(usize, 1), try std.posix.poll(&pfd, 0));
    try testing.expect((pfd[0].revents & std.posix.POLL.IN) != 0);

    // Follower race regression (P1 #1): even when `workerLoop` already set `tp.isLost() == true`
    // before `on_lost_hook` ran, `finishTpFollower(error.TpLost)` still invokes `on_lost_hook`
    // BEFORE `requestShutdown()` so `onTpLost()` observes `shutdown_requested == false`.
    tp.deinit();
    shut.store(false, .release);
    runtime_state.drainShutdownWakeIfNotRequested();
    const Hook = struct {
        var calls: std.atomic.Value(u32) = .init(0);
        var saw_shutdown_false: std.atomic.Value(bool) = .init(false);
        fn run() callconv(.c) void {
            _ = calls.fetchAdd(1, .acq_rel);
            if (!runtime_state.shared().shutdown_requested.load(.acquire)) {
                saw_shutdown_false.store(true, .release);
            }
        }
    };
    Hook.calls.store(0, .release);
    Hook.saw_shutdown_false.store(false, .release);
    tp.shared().size = 2;
    tp.shared().rank = 1;
    // Simulate workerLoop having latched isLost() prior to hook invocation.
    tp.markLostWith(error.JacclQpErrorState, "worker_all_sum");
    try testing.expect(tp.isLost());
    tp.setOnLostHook(&Hook.run);
    scheduler.finishTpFollower(error.TpLost);
    try testing.expectEqual(@as(u32, 1), Hook.calls.load(.acquire));
    try testing.expect(Hook.saw_shutdown_false.load(.acquire));
    try testing.expect(shut.load(.acquire));
    try testing.expectEqual(@as(?anyerror, error.JacclQpErrorState), tp.firstLostError());

    // Planned leave (`tp.cancelLink()`): `finishTpFollower(error.TpLost)` skips `markLostWith` hook
    // and still requests clean shutdown.
    tp.deinit();
    shut.store(false, .release);
    runtime_state.drainShutdownWakeIfNotRequested();
    Hook.calls.store(0, .release);
    tp.shared().size = 2;
    tp.shared().rank = 1;
    tp.cancelLink();
    tp.setOnLostHook(&Hook.run);
    scheduler.finishTpFollower(error.TpLost);
    try testing.expectEqual(@as(u32, 0), Hook.calls.load(.acquire));
    try testing.expect(shut.load(.acquire));
}

test "static TP follower reconnects within window, falls back on timeout, and respects reconnect_ms=0" {
    const runtime_state = @import("runtime_state.zig");
    const tp = @import("tp.zig");
    const shut = &runtime_state.shared().shutdown_requested;
    const prev_shutdown = shut.swap(false, .acq_rel);
    const prev_reconnect = runtime_state.shared().tp_reconnect_ms_flag;
    const prev_adaptive = runtime_state.shared().adaptive_tp;
    const prev_hook = tp.swapOnLostHook(null);
    const prev_fatal = tp.swapOnLostFatalHook(null);
    defer {
        tp.setOnLostHook(prev_hook);
        tp.setOnLostFatalHook(prev_fatal);
        tp.deinit();
        runtime_state.shared().tp_reconnect_ms_flag = prev_reconnect;
        runtime_state.shared().adaptive_tp = prev_adaptive;
        shut.store(prev_shutdown, .release);
        runtime_state.drainShutdownWakeIfNotRequested();
    }
    runtime_state.shared().adaptive_tp = false;

    const FatalCounter = struct {
        var calls: std.atomic.Value(u32) = .init(0);
        fn hit() callconv(.c) void {
            _ = calls.fetchAdd(1, .acq_rel);
        }
    };
    tp.setOnLostFatalHook(&FatalCounter.hit);

    // 1. Reconnect succeeds: follower re-enters followLoop and finishes cleanly on leader `.shutdown`.
    const RecoverCase = struct {
        var follow_calls: u32 = 0;
        var reconnect_calls: u32 = 0;
        var last_window_ms: u64 = 0;
        fn follow(_: void) anyerror!void {
            follow_calls += 1;
            if (follow_calls == 1) return error.TpLost;
            return;
        }
        fn reconnect(_: std.mem.Allocator, window_ms: u64) anyerror!void {
            reconnect_calls += 1;
            last_window_ms = window_ms;
            tp.shared().phase.store(.active, .release);
        }
    };
    RecoverCase.follow_calls = 0;
    RecoverCase.reconnect_calls = 0;
    FatalCounter.calls.store(0, .release);
    shut.store(false, .release);
    runtime_state.shared().tp_reconnect_ms_flag = 5000;
    tp.shared().size = 2;
    tp.shared().rank = 1;
    scheduler.runTpFollowerWith(testing.allocator, testing.io, {}, RecoverCase.follow, RecoverCase.reconnect);
    try testing.expectEqual(@as(u32, 2), RecoverCase.follow_calls);
    try testing.expectEqual(@as(u32, 1), RecoverCase.reconnect_calls);
    try testing.expectEqual(@as(u64, 5000), RecoverCase.last_window_ms);
    try testing.expectEqual(@as(u32, 0), FatalCounter.calls.load(.acquire));
    try testing.expect(shut.load(.acquire));
    tp.deinit();

    // 2. Reconnect times out: invokes fatal hook and requests shutdown.
    const TimeoutCase = struct {
        var follow_calls: u32 = 0;
        var reconnect_calls: u32 = 0;
        fn follow(_: void) anyerror!void {
            follow_calls += 1;
            return error.TpLost;
        }
        fn reconnect(_: std.mem.Allocator, _: u64) anyerror!void {
            reconnect_calls += 1;
            return error.JacclCoordinatorTimeout;
        }
    };
    TimeoutCase.follow_calls = 0;
    TimeoutCase.reconnect_calls = 0;
    FatalCounter.calls.store(0, .release);
    shut.store(false, .release);
    runtime_state.shared().tp_reconnect_ms_flag = 5000;
    tp.shared().size = 2;
    tp.shared().rank = 1;
    scheduler.runTpFollowerWith(testing.allocator, testing.io, {}, TimeoutCase.follow, TimeoutCase.reconnect);
    try testing.expectEqual(@as(u32, 1), TimeoutCase.follow_calls);
    try testing.expectEqual(@as(u32, 1), TimeoutCase.reconnect_calls);
    try testing.expectEqual(@as(u32, 1), FatalCounter.calls.load(.acquire));
    try testing.expect(shut.load(.acquire));
    tp.deinit();

    // 3. `reconnect_ms == 0`: immediate fail-fast exit without calling reconnect.
    TimeoutCase.follow_calls = 0;
    TimeoutCase.reconnect_calls = 0;
    FatalCounter.calls.store(0, .release);
    shut.store(false, .release);
    runtime_state.shared().tp_reconnect_ms_flag = 0;
    tp.shared().size = 2;
    tp.shared().rank = 1;
    scheduler.runTpFollowerWith(testing.allocator, testing.io, {}, TimeoutCase.follow, TimeoutCase.reconnect);
    try testing.expectEqual(@as(u32, 1), TimeoutCase.follow_calls);
    try testing.expectEqual(@as(u32, 0), TimeoutCase.reconnect_calls);
    try testing.expectEqual(@as(u32, 1), FatalCounter.calls.load(.acquire));
    try testing.expect(shut.load(.acquire));
}

test "static TP leader handleStaticTpLossWith reconnects, resets state, or falls back on failure/0ms" {
    const runtime_state = @import("runtime_state.zig");
    const tp = @import("tp.zig");
    const prev_reconnect = runtime_state.shared().tp_reconnect_ms_flag;
    const prev_adaptive = runtime_state.shared().adaptive_tp;
    const prev_hook = tp.swapOnLostHook(null);
    const prev_fatal = tp.swapOnLostFatalHook(null);
    defer {
        tp.setOnLostHook(prev_hook);
        tp.setOnLostFatalHook(prev_fatal);
        tp.deinit();
        runtime_state.shared().tp_reconnect_ms_flag = prev_reconnect;
        runtime_state.shared().adaptive_tp = prev_adaptive;
    }
    runtime_state.shared().adaptive_tp = false;

    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    defer {
        sch.decoding.deinit(testing.allocator);
        sch.prefilling.deinit(testing.allocator);
        sch.pending.deinit(testing.allocator);
    }
    var loop: scheduler.inference_loop_mod.LoopState = .{};
    defer loop.active.deinit(testing.allocator);

    // Put a live decoding slot in `sch.decoding` and prove `handleStaticTpLossWith` evicts and fails it with `TpLost`.
    var live_slot = Slot.initForTest(testing.io, testing.allocator, testSlotModel());
    defer if (live_slot.error_code) |ec| testing.allocator.free(ec);
    live_slot.bindCtxForTest();
    try sch.decoding.append(testing.allocator, &live_slot);

    const State = struct {
        var reconnect_calls: u32 = 0;
        var post_reset_calls: u32 = 0;
        var saw_health_lost_during_reset: bool = false;
        var fatal_calls: std.atomic.Value(u32) = .init(0);
        fn okReconnect(_: std.mem.Allocator, _: u64) anyerror!void {
            reconnect_calls += 1;
            tp.shared().phase.store(.reconnecting_reset_cache, .seq_cst);
        }
        fn failReconnect(_: std.mem.Allocator, _: u64) anyerror!void {
            reconnect_calls += 1;
            return error.JacclCoordinatorTimeout;
        }
        fn postReset(_: *Scheduler) anyerror!void {
            post_reset_calls += 1;
            saw_health_lost_during_reset = tp.isHealthLost() and tp.isReconnecting();
        }
        fn failPostReset(_: *Scheduler) anyerror!void {
            post_reset_calls += 1;
            saw_health_lost_during_reset = tp.isHealthLost() and tp.isReconnecting();
            return error.TpLost;
        }
        fn onFatal() callconv(.c) void {
            _ = fatal_calls.fetchAdd(1, .acq_rel);
        }
    };
    tp.setOnLostFatalHook(&State.onFatal);

    // 1. Successful reconnect evicts in-flight decoding slot with `TpLost`, keeps `/health` 503
    //    throughout `postReset`, clears `reconnecting` only after `postReset` succeeds, and does NOT trigger fatal shutdown.
    State.reconnect_calls = 0;
    State.post_reset_calls = 0;
    State.saw_health_lost_during_reset = false;
    State.fatal_calls.store(0, .release);
    runtime_state.shared().tp_reconnect_ms_flag = 5000;
    tp.shared().size = 2;
    tp.shared().rank = 0;
    tp.markLostWith(error.JacclQpErrorState, "leader_idle_poll");
    try testing.expect(scheduler.handleStaticTpLossWith(&sch, &loop, State.okReconnect, State.postReset));
    try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
    try testing.expectEqualStrings("TpLost", live_slot.error_code.?);
    try testing.expectEqual(@as(u32, 1), State.reconnect_calls);
    try testing.expectEqual(@as(u32, 1), State.post_reset_calls);
    try testing.expect(State.saw_health_lost_during_reset);
    try testing.expect(!tp.isReconnecting());
    try testing.expect(!tp.isHealthLost());
    try testing.expectEqual(@as(u32, 0), State.fatal_calls.load(.acquire));

    // 2. Failed reconnect returns false and triggers fatal shutdown.
    State.reconnect_calls = 0;
    State.post_reset_calls = 0;
    State.fatal_calls.store(0, .release);
    tp.markLostWith(error.JacclQpErrorState, "leader_idle_poll");
    try testing.expect(!scheduler.handleStaticTpLossWith(&sch, &loop, State.failReconnect, State.postReset));
    try testing.expectEqual(@as(u32, 1), State.reconnect_calls);
    try testing.expectEqual(@as(u32, 0), State.post_reset_calls);
    try testing.expectEqual(@as(u32, 1), State.fatal_calls.load(.acquire));

    // 3. `reconnect_ms == 0` skips reconnect and triggers fatal shutdown immediately.
    State.reconnect_calls = 0;
    State.post_reset_calls = 0;
    State.fatal_calls.store(0, .release);
    runtime_state.shared().tp_reconnect_ms_flag = 0;
    tp.markLostWith(error.JacclQpErrorState, "leader_idle_poll");
    try testing.expect(!scheduler.handleStaticTpLossWith(&sch, &loop, State.okReconnect, State.postReset));
    try testing.expectEqual(@as(u32, 0), State.reconnect_calls);
    try testing.expectEqual(@as(u32, 0), State.post_reset_calls);
    try testing.expectEqual(@as(u32, 1), State.fatal_calls.load(.acquire));

    // 4. Failed post-reconnect `resetCache` keeps `/health` 503 with zero flicker, does NOT resume
    //    serving, and triggers fatal shutdown.
    State.reconnect_calls = 0;
    State.post_reset_calls = 0;
    State.saw_health_lost_during_reset = false;
    State.fatal_calls.store(0, .release);
    runtime_state.shared().tp_reconnect_ms_flag = 5000;
    tp.markLostWith(error.JacclQpErrorState, "leader_idle_poll");
    try testing.expect(!scheduler.handleStaticTpLossWith(&sch, &loop, State.okReconnect, State.failPostReset));
    try testing.expectEqual(@as(u32, 1), State.reconnect_calls);
    try testing.expectEqual(@as(u32, 1), State.post_reset_calls);
    try testing.expect(State.saw_health_lost_during_reset);
    try testing.expect(!tp.isReconnecting());
    try testing.expect(tp.isLost());
    try testing.expect(tp.isHealthLost());
    try testing.expectEqual(@as(u32, 1), State.fatal_calls.load(.acquire));

    // 5. SIGTERM (`shutdown_requested == true`) short-circuits `handleStaticTpLossWith` before
    //    entering the 5 s reconnect loop and does not invoke the fatal TP-loss hook.
    const prev_shut = runtime_state.shared().shutdown_requested.swap(true, .acq_rel);
    defer runtime_state.shared().shutdown_requested.store(prev_shut, .release);
    State.reconnect_calls = 0;
    State.post_reset_calls = 0;
    State.fatal_calls.store(0, .release);
    runtime_state.shared().tp_reconnect_ms_flag = 5000;
    tp.markLostWith(error.JacclQpErrorState, "leader_idle_poll");
    try testing.expect(!scheduler.handleStaticTpLossWith(&sch, &loop, State.okReconnect, State.postReset));
    try testing.expectEqual(@as(u32, 0), State.reconnect_calls);
    try testing.expectEqual(@as(u32, 0), State.post_reset_calls);
    try testing.expectEqual(@as(u32, 0), State.fatal_calls.load(.acquire));
}

test "gpuWarmNextWaitNs preserves fixed 500ms warm cadence near warm_ns without Zeno rapid-fire" {
    const ms = std.time.ns_per_ms;
    const warm_ns: u64 = 30_000 * ms;
    const tick_ns: u64 = 500 * ms;
    const tp_poll_ns: u64 = 150 * ms;
    const inf: u64 = std.math.maxInt(u64);

    // Mid-window on TP leader: capped by 150 ms idle poll, then aligns to the 500 ms warm tick.
    try testing.expectEqual(150 * ms, scheduler.inference_loop_mod.gpuWarmNextWaitNs(0, 0, tick_ns, warm_ns, tp_poll_ns));
    try testing.expectEqual(150 * ms, scheduler.inference_loop_mod.gpuWarmNextWaitNs(150 * ms, 0, tick_ns, warm_ns, tp_poll_ns));
    try testing.expectEqual(50 * ms, scheduler.inference_loop_mod.gpuWarmNextWaitNs(450 * ms, 0, tick_ns, warm_ns, tp_poll_ns));

    // Final 500 ms of warm window: never shrinks tick stride toward 1 ns (Zeno rapid-fire).
    try testing.expectEqual(150 * ms, scheduler.inference_loop_mod.gpuWarmNextWaitNs(29_650 * ms, 29_500 * ms, tick_ns, warm_ns, tp_poll_ns));
    try testing.expectEqual(150 * ms, scheduler.inference_loop_mod.gpuWarmNextWaitNs(29_800 * ms, 29_500 * ms, tick_ns, warm_ns, tp_poll_ns));
    try testing.expectEqual(50 * ms, scheduler.inference_loop_mod.gpuWarmNextWaitNs(29_950 * ms, 29_500 * ms, tick_ns, warm_ns, tp_poll_ns));

    // Non-TP server: sleeps the exact remaining 500 ms to warm_ns in one wait.
    try testing.expectEqual(500 * ms, scheduler.inference_loop_mod.gpuWarmNextWaitNs(29_500 * ms, 29_500 * ms, tick_ns, warm_ns, inf));
    try testing.expectEqual(200 * ms, scheduler.inference_loop_mod.gpuWarmNextWaitNs(29_800 * ms, 29_500 * ms, tick_ns, warm_ns, inf));
}

test "resetLeaderModelsAfterTpReconnectWith clears parked seats with lead suppressed and syncs residency when hc.entries is empty" {
    const tp = @import("tp.zig");
    const prev_sup = tp.leadSuppressed();
    defer tp.setSuppressLead(prev_sup);
    tp.setSuppressLead(false);

    var sch = Scheduler.initForTest(testing.io, testing.allocator);
    defer {
        sch.decoding.deinit(testing.allocator);
        sch.prefilling.deinit(testing.allocator);
        sch.pending.deinit(testing.allocator);
    }
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 1, 0, null);
    defer reg.deinit();
    sch.registry = reg;

    var cfg: ModelConfig = .{ .num_hidden_layers = 0 };
    var tr = testTrunk("test");
    tr.config = cfg;
    var lm: LoadedModel = undefined;
    lm.state = .ready;
    lm.config = &cfg;
    lm.handle = arch_handle.fixtureHandle(&tr);
    lm.prefix_cache = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 4);
    defer if (lm.prefix_cache) |*hc| hc.deinit();
    try testing.expectEqual(@as(usize, 0), lm.prefix_cache.?.entries.items.len);
    try reg.entries.put("test-model", &lm);
    defer _ = reg.entries.remove("test-model");

    const State = struct {
        var parked_bytes: u64 = 128 << 20;
        var events: [8]Event = undefined;
        var event_n: usize = 0;
        var release_saw_suppressed: bool = false;
        var release_flush_to_disk: bool = true;
        var release_bytes_ask: u64 = 0;
        var reset_saw_suppressed: bool = true;

        const Event = enum { release_parked, sync_parked, reset_cache, publish_residency };

        fn record(ev: Event) void {
            if (event_n < events.len) {
                events[event_n] = ev;
                event_n += 1;
            }
        }
        pub fn parkedStateBytes(_: *LoadedModel) u64 {
            return parked_bytes;
        }
        pub fn releaseParked(_: *LoadedModel, ask: sched.ParkedAsk) void {
            release_saw_suppressed = tp.leadSuppressed();
            release_flush_to_disk = ask.flush_to_disk;
            release_bytes_ask = ask.bytes;
            parked_bytes = 0;
            record(.release_parked);
        }
        pub fn syncParkedModel(_: *LoadedModel) void {
            record(.sync_parked);
        }
        pub fn publishResidency(_: *Scheduler) void {
            record(.publish_residency);
        }
        pub fn resetCache(_: arch_handle.Handle) !void {
            reset_saw_suppressed = tp.leadSuppressed();
            record(.reset_cache);
        }
    };

    try scheduler.inference_loop_mod.resetLeaderModelsAfterTpReconnectWith(&sch, State);

    try testing.expect(State.release_saw_suppressed);
    try testing.expect(!State.release_flush_to_disk);
    try testing.expectEqual(@as(u64, std.math.maxInt(u64)), State.release_bytes_ask);
    try testing.expect(!State.reset_saw_suppressed);
    try testing.expect(!tp.leadSuppressed());
    try testing.expectEqualSlices(
        State.Event,
        &.{ .release_parked, .sync_parked, .reset_cache, .publish_residency },
        State.events[0..State.event_n],
    );
}
