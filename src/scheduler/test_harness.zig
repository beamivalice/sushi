//! Acyclic test scaffolding leaf for `Scheduler` and `Slot` fixtures (`initForTest`,
//! `submitTestScheduler`, `testSlotModel`, `expectOutcomes`, `queue_test_prompt`, and
//! test-only `KVCache`/`ForwardCtx` defaults).
//!
//! Kept strictly acyclic under `src/scheduler/`: never imports `../scheduler.zig`,
//! `../server.zig`, or architecture modules. Concrete `Scheduler` and default hooks
//! are supplied by `src/scheduler.zig` via `Deps`.
const std = @import("std");
const io_util = @import("../io_util.zig");
const metrics_mod = @import("../metrics.zig");
const model_handle = @import("../model_handle.zig");
const model_registry_mod = @import("../model_registry.zig");
const trunk = @import("../trunk.zig");

const KVCache = trunk.KVCache;
const LoadedModel = model_registry_mod.LoadedModel;
const ModelRegistry = model_registry_mod.ModelRegistry;

pub var queue_test_prompt: [4096]u32 = undefined;

pub const expectError = @import("../test_expect.zig").expectError;

const SlotTestCtx = struct {
    var cache: KVCache = .{ .entries = &.{}, .step = 0, .allocator = std.heap.page_allocator, .config = .dense };
    var offset: usize = 0;
};

pub fn testEmptyCache(allocator: std.mem.Allocator) KVCache {
    return .{ .entries = &.{}, .step = 0, .allocator = allocator, .config = .dense };
}

pub fn testDefaultForwardCtx() model_handle.ForwardCtx {
    return .{
        .cache = &SlotTestCtx.cache,
        .moe_seq_offset = &SlotTestCtx.offset,
        .ssm_entries = null,
        .vision_embeddings = null,
        .capture_hidden = null,
    };
}

pub fn testSchedulerRegistry(io: std.Io) *ModelRegistry {
    const One = struct {
        var registry: ?*ModelRegistry = null;
    };
    if (One.registry == null) One.registry = ModelRegistry.init(std.heap.page_allocator, io, null, 1, 0, null) catch unreachable;
    return One.registry.?;
}

pub fn testSlotModel() *LoadedModel {
    const One = struct {
        var model: LoadedModel = undefined;
        var ready: bool = false;
    };
    if (!One.ready) {
        One.model.id = "";
        One.model.path = "";
        One.model.config = null;
        One.model.handle = null;
        One.model.prefix_cache = null;
        One.ready = true;
    }
    return &One.model;
}

pub fn expectOutcomes(m: *const metrics_mod.Metrics, success: u64, cancelled: u64, failed: u64, rejected: u64) !void {
    try std.testing.expectEqual(success, m.requests_success_total.load());
    try std.testing.expectEqual(cancelled, m.requests_cancelled_total.load());
    try std.testing.expectEqual(failed, m.requests_failed_total.load());
    try std.testing.expectEqual(rejected, m.requests_rejected_total.load());
}

pub fn TestHarnessFor(comptime Deps: type) type {
    const Scheduler = Deps.Scheduler;

    return struct {
        pub fn initForTest(io: std.Io, allocator: std.mem.Allocator) Scheduler {
            return .{
                .allocator = allocator,
                .io = io,
                .registry = testSchedulerRegistry(io),
                .current_model = null,
                .model_runtime = .{},
                .drafter_block_size = 0,
                .kv_quant = null,
                .ctx_size_flag = 0,
                .prefix_cache_mem_resolver = null,
                .prefix_cache_disk_resolver = null,
                .memory_budget_tenths = 0,
                .ssd_budget_bytes = 0,
                .expert_cache_fit_resolver = null,
                .ssm_checkpoint_stride = 0,
                .ssm_checkpoint_max = 0,
                .mtp = null,
                .mtp_head_kv_quant = false,
                .mtp_depth = 0,
                .no_drafter = false,
                .drafter_dir = "",
                .primary_model_dir = "",
                .resident_live_kv_bytes = std.atomic.Value(u64).init(0),
                .live_sessions = @splat(metrics_mod.Session.init("", .prefill, 0, 0, 0, 0)),
                .live_session_count = 0,
                .live_unflushed = std.atomic.Value(bool).init(false),
                .req_seq = .init(Deps.first_request_id),
                .cached_sessions = @splat(metrics_mod.Session.init("", .prefill, 0, 0, 0, 0)),
                .cached_session_count = 0,
                .digest_mu = .init,
                .max_concurrent = 1,
                .force_batched = false,
                .queue_mu = .init,
                .queue_cond = .init,
                .pending = .empty,
                .decoding = .empty,
                .admin = .{},
                .tiers_declined = std.atomic.Value(u32).init(0),
                .rearm = .{
                    .forced = std.atomic.Value(bool).init(false),
                    .sw = io_util.Stopwatch.init(io),
                    .wait_ns = 0,
                },
                .cleanup_head = null,
                .cleanup_tail = null,
                .pass_cond = .init,
                .pass_waiters = std.atomic.Value(u32).init(0),
                .abandoned = null,
                .orphan_vision = @splat(.{}),
                .orphan_vision_n = 0,
                .prefilling = .empty,
                .live_hold = .{},
                .metrics = null,
                .inflight_prefill_tokens = std.atomic.Value(u64).init(0),
                .inflight_prefill_expected = std.atomic.Value(u64).init(0),
                .in_flight = 0,
                .queue_cap = 1,
                .submit_cond = .init,
                .inference_thread = null,
                .test_on_cooler = null,
                .test_skip_warm = false,
                .budget_revise_gen = std.atomic.Value(u64).init(0),
                .shutdown = std.atomic.Value(bool).init(false),
                .draining = false,
                .startup = .{},
                .services = .{ .spec = Deps.default_spec_hooks },
                .end_turn_for_test = null,
                .cancel_after_chunks_for_test = null,
            };
        }

        pub fn submitTestScheduler(allocator: std.mem.Allocator, queue_cap: u32) Scheduler {
            var sch = initForTest(std.testing.io, allocator);
            sch.kv_quant = .dense;
            sch.queue_cap = queue_cap;
            return sch;
        }
    };
}
