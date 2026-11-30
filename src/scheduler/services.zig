const std = @import("std");
const chat = @import("../chat.zig");
const log = @import("../log.zig");
const model_mod = @import("../model.zig");
const model_registry = @import("../model_registry.zig");
const mtp_plan = @import("../mtp_plan.zig");
const settings_resolve = @import("../settings_resolve.zig");
const tokenizer_mod = @import("../tokenizer.zig");
const trunk = @import("../trunk.zig");

/// Per-slot checkpoint retention summary passed into memory admission checks.
pub const CheckpointPlan = struct {
    keep: u32 = 0,
    released: bool = false,
    thought: bool = false,
};

/// Prefill memory accounting figures reported by admission pricing hooks.
pub const MemoryBill = struct {
    needed: u64,
    available: u64,
    commit: u64 = 0,
    held: u64 = 0,
};

/// Serving memory requirement summary computed during model preflight/load.
pub const LoadServingBill = struct {
    requested_context: u32,
    needed: u64,
    max_context: u32,
    kv_bits: u64,
    chunk: u64,
};

/// Client-facing or server-side failure from multimodal validation or encoding.
pub const MediaFault = struct {
    server_error: bool = false,
    buf: [640]u8 = undefined,
    len: usize = 0,

    pub fn init(server_error: bool, comptime fmt: []const u8, args: anytype) MediaFault {
        var f: MediaFault = .{ .server_error = server_error };
        f.len = (std.fmt.bufPrint(&f.buf, fmt, args) catch blk: {
            log.warn("[media] a refusal of {d} bytes is past its {d}-byte store: the client reads its start\n", .{ std.fmt.count(fmt, args), f.buf.len });
            break :blk @as([]u8, &f.buf);
        }).len;
        return f;
    }

    pub fn text(self: *const MediaFault) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn status(self: *const MediaFault) []const u8 {
        return if (self.server_error) "500 Internal Server Error" else "400 Bad Request";
    }

    pub fn code(self: *const MediaFault) u16 {
        return if (self.server_error) 500 else 400;
    }

    pub fn errorType(self: *const MediaFault) []const u8 {
        return if (self.server_error) "server_error" else "invalid_request_error";
    }
};

pub const MediaRefusal = MediaFault;

/// Configured SSD prefix-cache ask and where that setting originated.
pub const DiskAsk = struct {
    bytes: u64 = 0,
    source: settings_resolve.Source = .default,

    pub fn explicit(self: DiskAsk) bool {
        return self.source != .default;
    }

    pub fn sourceName(self: DiskAsk) []const u8 {
        return if (self.source == .model_settings) "model-settings.json" else "--prefix-cache-disk";
    }
};

pub const AdmissionFitsFn = *const fn (
    *const model_mod.ModelConfig,
    usize,
    u32,
    trunk.KVQuantConfig,
    bool,
    u64,
    u64,
    bool,
    bool,
    CheckpointPlan,
) bool;

pub const AdmissionNumbersFn = *const fn (
    *const model_mod.ModelConfig,
    usize,
    u32,
    trunk.KVQuantConfig,
    bool,
    bool,
) MemoryBill;

pub const RequestChunkFn = *const fn (
    *const model_mod.ModelConfig,
    usize,
    u32,
    trunk.KVQuantConfig,
    bool,
    u64,
    u64,
    bool,
    bool,
) u32;

pub const AdaptWidthFn = *const fn (
    *const model_mod.ModelConfig,
    u64,
    usize,
    u32,
    u32,
    *mtp_plan.AdaptiveWidthState,
    u64,
) u32;

pub const AdaptiveEnabledFn = *const fn (*const model_mod.ModelConfig) bool;

pub const WidenOkFn = *const fn (
    *const model_mod.ModelConfig,
    u64,
    usize,
    u32,
    ?usize,
    trunk.Room,
    u64,
) bool;

pub const RefusedLogFn = *const fn (
    *const model_mod.ModelConfig,
    ?*model_registry.LoadedModel,
    usize,
    u32,
    trunk.KVQuantConfig,
    bool,
    u64,
    u64,
    bool,
    bool,
    CheckpointPlan,
) ?model_registry.MemoryContextRefusal;

pub const VisionEncodeAvailableFn = *const fn (*const model_mod.ModelConfig) u64;
pub const VisionImageDecodeFn = *const fn (std.mem.Allocator, []const u8, *const model_mod.ModelConfig) ?chat.ImageData;
pub const VisionEncodeBillFn = *const fn (*const model_mod.ModelConfig, []const chat.ImageData, []const chat.VideoData, usize) u64;
pub const VisionFitFaultFn = *const fn (*const model_mod.ModelConfig, []const chat.ImageData, []const chat.VideoData, usize, u64) ?MediaRefusal;

pub const LoadServingBillFn = *const fn (*const model_mod.ModelConfig, u64) ?LoadServingBill;
pub const HotCacheBudgetInvalidateFn = *const fn () void;
pub const DiskAskFn = *const fn () DiskAsk;
pub const EffectiveSsmStrideFn = *const fn (u32, u32, bool, u64) u32;

pub const LoopCloseBoundFn = *const fn (
    std.mem.Allocator,
    *model_registry.LoadedModel,
    *const tokenizer_mod.Tokenizer,
    []const u32,
    bool,
) ?mtp_plan.ThinkBound;

pub const NoteActivityFn = *const fn () void;

/// Prefill admission, chunk sizing, and refusal hooks supplied to Scheduler.
pub const AdmissionHooks = struct {
    fits: ?AdmissionFitsFn = null,
    numbers: ?AdmissionNumbersFn = null,
    request_chunk: ?RequestChunkFn = null,
    adapt: ?AdaptWidthFn = null,
    adaptive_enabled: ?AdaptiveEnabledFn = null,
    widen_ok: ?WidenOkFn = null,
    refused_log: ?RefusedLogFn = null,

    pub fn withDefaults(self: AdmissionHooks, defaults: AdmissionHooks) AdmissionHooks {
        return .{
            .fits = self.fits orelse defaults.fits,
            .numbers = self.numbers orelse defaults.numbers,
            .request_chunk = self.request_chunk orelse defaults.request_chunk,
            .adapt = self.adapt orelse defaults.adapt,
            .adaptive_enabled = self.adaptive_enabled orelse defaults.adaptive_enabled,
            .widen_ok = self.widen_ok orelse defaults.widen_ok,
            .refused_log = self.refused_log orelse defaults.refused_log,
        };
    }

    pub fn checkFits(
        self: AdmissionHooks,
        cfg: *const model_mod.ModelConfig,
        active_slots: usize,
        prompt_len: u32,
        kv_quant: trunk.KVQuantConfig,
        need_logits: bool,
        room_bytes: u64,
        cached_bytes: u64,
        thinking: bool,
        mtp: bool,
        checkpoint: CheckpointPlan,
    ) bool {
        if (self.fits) |f| {
            return f(cfg, active_slots, prompt_len, kv_quant, need_logits, room_bytes, cached_bytes, thinking, mtp, checkpoint);
        }
        return true;
    }

    pub fn requestedChunk(
        self: AdmissionHooks,
        cfg: *const model_mod.ModelConfig,
        active_slots: usize,
        prompt_len: u32,
        kv_quant: trunk.KVQuantConfig,
        need_logits: bool,
        room_bytes: u64,
        cached_bytes: u64,
        thinking: bool,
        mtp: bool,
    ) ?u32 {
        if (self.request_chunk) |f| {
            return f(cfg, active_slots, prompt_len, kv_quant, need_logits, room_bytes, cached_bytes, thinking, mtp);
        }
        return null;
    }
};

/// Multimodal image decode and vision encode budget/fit hooks.
pub const VisionHooks = struct {
    encode_available: ?VisionEncodeAvailableFn = null,
    image_decode: ?VisionImageDecodeFn = null,
    encode_bill: ?VisionEncodeBillFn = null,
    fit_fault: ?VisionFitFaultFn = null,

    pub fn withDefaults(self: VisionHooks, defaults: VisionHooks) VisionHooks {
        return .{
            .encode_available = self.encode_available orelse defaults.encode_available,
            .image_decode = self.image_decode orelse defaults.image_decode,
            .encode_bill = self.encode_bill orelse defaults.encode_bill,
            .fit_fault = self.fit_fault orelse defaults.fit_fault,
        };
    }
};

/// Serving memory bill, hot-cache invalidation, and SSD cache policy hooks.
pub const StorageHooks = struct {
    load_serving_bill: ?LoadServingBillFn = null,
    hot_cache_budget_invalidate: ?HotCacheBudgetInvalidateFn = null,
    disk_ask: ?DiskAskFn = null,
    effective_ssm_stride: ?EffectiveSsmStrideFn = null,

    pub fn withDefaults(self: StorageHooks, defaults: StorageHooks) StorageHooks {
        return .{
            .load_serving_bill = self.load_serving_bill orelse defaults.load_serving_bill,
            .hot_cache_budget_invalidate = self.hot_cache_budget_invalidate orelse defaults.hot_cache_budget_invalidate,
            .disk_ask = self.disk_ask orelse defaults.disk_ask,
            .effective_ssm_stride = self.effective_ssm_stride orelse defaults.effective_ssm_stride,
        };
    }

    pub fn invalidateHotCacheBudget(self: StorageHooks) void {
        if (self.hot_cache_budget_invalidate) |f| f();
    }

    pub fn currentDiskAsk(self: StorageHooks) DiskAsk {
        if (self.disk_ask) |f| return f();
        return .{};
    }

    pub fn ssmCheckpointStride(self: StorageHooks, raw_stride: u32, capacity: u32, ram_enabled: bool, disk_bytes: u64) u32 {
        if (self.effective_ssm_stride) |f| return f(raw_stride, capacity, ram_enabled, disk_bytes);
        return raw_stride;
    }
};

/// Reasoning-loop boundary lookup hooks.
pub const ThinkingHooks = struct {
    loop_close_bound: ?LoopCloseBoundFn = null,

    pub fn withDefaults(self: ThinkingHooks, defaults: ThinkingHooks) ThinkingHooks {
        return .{
            .loop_close_bound = self.loop_close_bound orelse defaults.loop_close_bound,
        };
    }

    pub fn closeBound(
        self: ThinkingHooks,
        alloc: std.mem.Allocator,
        model: *model_registry.LoadedModel,
        tok: *const tokenizer_mod.Tokenizer,
        prompt: []const u32,
        enable_thinking: bool,
    ) ?mtp_plan.ThinkBound {
        if (self.loop_close_bound) |f| return f(alloc, model, tok, prompt, enable_thinking);
        return null;
    }
};

/// Server activity notification hook (for idle gauge sampling).
pub const ActivityHooks = struct {
    note_activity: ?NoteActivityFn = null,

    pub fn withDefaults(self: ActivityHooks, defaults: ActivityHooks) ActivityHooks {
        return .{
            .note_activity = self.note_activity orelse defaults.note_activity,
        };
    }

    pub fn noteActivity(self: ActivityHooks) void {
        if (self.note_activity) |f| f();
    }
};

/// Immutable server-side service callbacks injected into a Scheduler instance.
pub const Services = struct {
    admission: AdmissionHooks = .{},
    vision: VisionHooks = .{},
    storage: StorageHooks = .{},
    thinking: ThinkingHooks = .{},
    activity: ActivityHooks = .{},

    /// Fills any null fields from `defaults` while keeping caller overrides intact.
    pub fn withDefaults(self: Services, defaults: Services) Services {
        return .{
            .admission = self.admission.withDefaults(defaults.admission),
            .vision = self.vision.withDefaults(defaults.vision),
            .storage = self.storage.withDefaults(defaults.storage),
            .thinking = self.thinking.withDefaults(defaults.thinking),
            .activity = self.activity.withDefaults(defaults.activity),
        };
    }
};

test "services default to safe null hooks and no-op dispatch" {
    const s: Services = .{};
    try std.testing.expect(s.admission.fits == null);
    try std.testing.expect(s.admission.numbers == null);
    try std.testing.expect(s.admission.request_chunk == null);
    try std.testing.expect(s.admission.adapt == null);
    try std.testing.expect(s.admission.adaptive_enabled == null);
    try std.testing.expect(s.admission.widen_ok == null);
    try std.testing.expect(s.admission.refused_log == null);
    try std.testing.expect(s.vision.encode_available == null);
    try std.testing.expect(s.vision.image_decode == null);
    try std.testing.expect(s.vision.encode_bill == null);
    try std.testing.expect(s.vision.fit_fault == null);
    try std.testing.expect(s.storage.load_serving_bill == null);
    try std.testing.expect(s.storage.hot_cache_budget_invalidate == null);
    try std.testing.expect(s.storage.disk_ask == null);
    try std.testing.expect(s.storage.effective_ssm_stride == null);
    try std.testing.expect(s.thinking.loop_close_bound == null);
    try std.testing.expect(s.activity.note_activity == null);

    s.storage.invalidateHotCacheBudget();
    s.activity.noteActivity();
    const ask = s.storage.currentDiskAsk();
    try std.testing.expectEqual(@as(u64, 0), ask.bytes);
    try std.testing.expect(!ask.explicit());
    try std.testing.expectEqual(@as(u32, 32), s.storage.ssmCheckpointStride(32, 128, false, 0));

    var cfg: model_mod.ModelConfig = .{};
    try std.testing.expect(s.admission.checkFits(&cfg, 0, 16, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));
    try std.testing.expectEqual(@as(?u32, null), s.admission.requestedChunk(&cfg, 0, 16, trunk.KVQuantConfig.dense, false, 0, 0, false, false));
}

test "services withDefaults preserves overrides and backfills nulls" {
    const DefaultHooks = struct {
        var activity_calls: u32 = 0;
        var invalidated: u32 = 0;

        fn fitsDefault(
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

        fn numbersDefault(_: *const model_mod.ModelConfig, _: usize, _: u32, _: trunk.KVQuantConfig, _: bool, _: bool) MemoryBill {
            return .{ .needed = 100, .available = 200 };
        }

        fn invalidate() void {
            invalidated += 1;
        }

        fn note() void {
            activity_calls += 1;
        }

        fn ask() DiskAsk {
            return .{ .bytes = 4096, .source = .flag };
        }

        fn stride(_: u32, _: u32, _: bool, _: u64) u32 {
            return 64;
        }
    };
    const OverrideHooks = struct {
        fn fitsOverride(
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

        fn chunkOverride(
            _: *const model_mod.ModelConfig,
            _: usize,
            _: u32,
            _: trunk.KVQuantConfig,
            _: bool,
            _: u64,
            _: u64,
            _: bool,
            _: bool,
        ) u32 {
            return 512;
        }
    };

    DefaultHooks.activity_calls = 0;
    DefaultHooks.invalidated = 0;

    const defaults: Services = .{
        .admission = .{
            .fits = &DefaultHooks.fitsDefault,
            .numbers = &DefaultHooks.numbersDefault,
        },
        .storage = .{
            .hot_cache_budget_invalidate = &DefaultHooks.invalidate,
            .disk_ask = &DefaultHooks.ask,
            .effective_ssm_stride = &DefaultHooks.stride,
        },
        .activity = .{
            .note_activity = &DefaultHooks.note,
        },
    };
    const override: Services = .{
        .admission = .{
            .fits = &OverrideHooks.fitsOverride,
            .request_chunk = &OverrideHooks.chunkOverride,
        },
    };
    const merged = override.withDefaults(defaults);

    var cfg: model_mod.ModelConfig = .{};
    try std.testing.expect(!merged.admission.checkFits(&cfg, 1, 64, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));
    try std.testing.expectEqual(@as(?u32, 512), merged.admission.requestedChunk(&cfg, 1, 64, trunk.KVQuantConfig.dense, false, 0, 0, false, false));
    try std.testing.expectEqual(@as(u64, 100), merged.admission.numbers.?(&cfg, 1, 64, trunk.KVQuantConfig.dense, false, false).needed);

    merged.storage.invalidateHotCacheBudget();
    merged.activity.noteActivity();
    try std.testing.expectEqual(@as(u32, 1), DefaultHooks.invalidated);
    try std.testing.expectEqual(@as(u32, 1), DefaultHooks.activity_calls);
    const got_ask = merged.storage.currentDiskAsk();
    try std.testing.expectEqual(@as(u64, 4096), got_ask.bytes);
    try std.testing.expect(got_ask.explicit());
    try std.testing.expectEqual(@as(u32, 64), merged.storage.ssmCheckpointStride(16, 128, true, got_ask.bytes));
}

test "distinct Services instances dispatch independently without cross-talk" {
    const HooksA = struct {
        var hits: u32 = 0;
        fn fits(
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
        fn note() void {
            hits += 1;
        }
        fn ask() DiskAsk {
            return .{ .bytes = 1024, .source = .flag };
        }
    };
    const HooksB = struct {
        var hits: u32 = 0;
        fn fits(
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
        fn note() void {
            hits += 10;
        }
        fn ask() DiskAsk {
            return .{ .bytes = 8192, .source = .model_settings };
        }
    };

    HooksA.hits = 0;
    HooksB.hits = 0;

    const a_services: Services = .{
        .admission = .{ .fits = &HooksA.fits },
        .storage = .{ .disk_ask = &HooksA.ask },
        .activity = .{ .note_activity = &HooksA.note },
    };
    const b_services: Services = .{
        .admission = .{ .fits = &HooksB.fits },
        .storage = .{ .disk_ask = &HooksB.ask },
        .activity = .{ .note_activity = &HooksB.note },
    };

    var cfg: model_mod.ModelConfig = .{};
    try std.testing.expect(a_services.admission.checkFits(&cfg, 0, 8, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));
    try std.testing.expect(!b_services.admission.checkFits(&cfg, 0, 8, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));

    a_services.activity.noteActivity();
    try std.testing.expectEqual(@as(u32, 1), HooksA.hits);
    try std.testing.expectEqual(@as(u32, 0), HooksB.hits);

    b_services.activity.noteActivity();
    try std.testing.expectEqual(@as(u32, 1), HooksA.hits);
    try std.testing.expectEqual(@as(u32, 10), HooksB.hits);

    try std.testing.expectEqualStrings("--prefix-cache-disk", a_services.storage.currentDiskAsk().sourceName());
    try std.testing.expectEqualStrings("model-settings.json", b_services.storage.currentDiskAsk().sourceName());
}

test "two schedulers hold distinct Services and test seams without cross-talk" {
    const scheduler_mod = @import("../scheduler.zig");
    const Scheduler = scheduler_mod.Scheduler;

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

    var sch_a = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    var sch_b = Scheduler.initForTest(std.testing.io, std.testing.allocator);

    try std.testing.expect(sch_a.services.admission.fits == null);
    try std.testing.expect(sch_b.services.admission.fits == null);

    sch_a.services = .{
        .admission = .{ .fits = &Probes.fitsTrue },
        .activity = .{ .note_activity = &Probes.noteA },
    };
    sch_b.services = .{
        .admission = .{ .fits = &Probes.fitsFalse },
        .activity = .{ .note_activity = &Probes.noteB },
    };

    sch_a.setEndTurnForTest(.{ .cache_key = 11, .after = 3 });
    sch_b.setCancelAfterChunksForTest(2);

    var cfg: model_mod.ModelConfig = .{};
    try std.testing.expect(sch_a.services.admission.checkFits(&cfg, 0, 8, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));
    try std.testing.expect(!sch_b.services.admission.checkFits(&cfg, 0, 8, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));

    sch_a.services.activity.noteActivity();
    try std.testing.expectEqual(@as(u32, 1), Probes.hits_a);
    try std.testing.expectEqual(@as(u32, 0), Probes.hits_b);

    sch_b.services.activity.noteActivity();
    try std.testing.expectEqual(@as(u32, 1), Probes.hits_a);
    try std.testing.expectEqual(@as(u32, 1), Probes.hits_b);

    try std.testing.expectEqual(@as(?u32, 3), if (sch_a.end_turn_for_test) |e| e.after else null);
    try std.testing.expectEqual(@as(?scheduler_mod.EndTurnForTest, null), sch_b.end_turn_for_test);
    try std.testing.expectEqual(@as(?u32, null), sch_a.cancel_after_chunks_for_test);
    try std.testing.expectEqual(@as(?u32, 2), sch_b.cancel_after_chunks_for_test);
}
