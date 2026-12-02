const std = @import("std");
const chat = @import("../chat.zig");
const log = @import("../log.zig");
const model_mod = @import("../model.zig");
const model_registry = @import("../model_registry.zig");
const decode_constraints = @import("../text/decode_constraints.zig");
const generate_mod = @import("../generate.zig");
const mtp_plan = @import("../mtp_plan.zig");
const setting_source = @import("../setting_source.zig");
const spec_kind = @import("../spec_kind.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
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
    source: setting_source.Source = .default,

    pub fn explicit(self: DiskAsk) bool {
        return self.source != .default;
    }

    pub fn sourceName(self: DiskAsk) []const u8 {
        return if (self.source == .model_settings) "model-settings.json" else "--prefix-cache-disk";
    }
};

pub const AdmissionFitsFn = *const fn (
    config: *const model_mod.ModelConfig,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: trunk.KVQuantConfig,
    unchunked_prefill: bool,
    warm_matched: u64,
    warm_capacity: u64,
    warm_will_donate: bool,
    enable_mtp: bool,
    checkpoints: CheckpointPlan,
) bool;

pub const AdmissionNumbersFn = *const fn (
    config: *const model_mod.ModelConfig,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: trunk.KVQuantConfig,
    unchunked_prefill: bool,
    enable_mtp: bool,
) MemoryBill;

pub const RequestChunkFn = *const fn (
    config: *const model_mod.ModelConfig,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: trunk.KVQuantConfig,
    unchunked_prefill: bool,
    warm_matched: u64,
    warm_capacity: u64,
    warm_will_donate: bool,
    enable_mtp: bool,
) u32;

pub const AdaptWidthFn = *const fn (
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    pos: usize,
    current: u32,
    cap: u32,
    st: *mtp_plan.AdaptiveWidthState,
    staged_host: u64,
) u32;

pub const AdaptiveEnabledFn = *const fn (config: *const model_mod.ModelConfig) bool;

pub const WidenOkFn = *const fn (
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    pos: usize,
    want: u32,
    loop_end: ?usize,
    room: trunk.Room,
    staged_host: u64,
) bool;

pub const RefusedLogFn = *const fn (
    config: *const model_mod.ModelConfig,
    model: ?*model_registry.LoadedModel,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: trunk.KVQuantConfig,
    unchunked_prefill: bool,
    warm_matched: u64,
    warm_capacity: u64,
    warm_will_donate: bool,
    enable_mtp: bool,
    checkpoints: CheckpointPlan,
) ?model_registry.MemoryContextRefusal;

pub const VisionEncodeAvailableFn = *const fn (config: *const model_mod.ModelConfig) u64;
pub const VisionImageDecodeFn = *const fn (allocator: std.mem.Allocator, encoded: []const u8, config: *const model_mod.ModelConfig) ?chat.ImageData;
pub const VisionEncodeBillFn = *const fn (config: *const model_mod.ModelConfig, images: []const chat.ImageData, videos: []const chat.VideoData, rows: usize) u64;
pub const VisionFitFaultFn = *const fn (config: *const model_mod.ModelConfig, images: []const chat.ImageData, videos: []const chat.VideoData, rows: usize, available: u64) ?MediaRefusal;

pub const LoadServingBillFn = *const fn (config: *const model_mod.ModelConfig, budget: u64) ?LoadServingBill;
pub const HotCacheBudgetInvalidateFn = *const fn () void;
pub const DiskAskFn = *const fn () DiskAsk;
pub const EffectiveSsmStrideFn = *const fn (raw_stride: u32, capacity: u32, ram_enabled: bool, disk_bytes: u64) u32;

pub const LoopCloseBoundFn = *const fn (
    allocator: std.mem.Allocator,
    lm: *model_registry.LoadedModel,
    tok: *const tokenizer_mod.Tokenizer,
    prompt_ids: []const u32,
    enable_thinking: bool,
) ?decode_constraints.ThinkBound;

pub const NoteActivityFn = *const fn () void;
pub const ResumeAfterForcedFn = *const fn (gen: *generate_mod.Generator, allocator: std.mem.Allocator) anyerror!spec_kind.ResumeOutcome;
pub const ObservePlainTickFn = *const fn (gen: *generate_mod.Generator) void;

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
    ) ?decode_constraints.ThinkBound {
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

/// Cold/lifecycle speculation callbacks supplied by `Scheduler` (`arch/spec_dispatch.zig`) so
/// `src/scheduler/` leaves stay decoupled from `mtp_round.zig`, `mtp_policy.zig`, and `arch/spec_dispatch.zig`.
pub const SpecHooks = struct {
    resume_after_forced: ?ResumeAfterForcedFn = null,
    observe_plain_tick: ?ObservePlainTickFn = null,

    pub fn withDefaults(self: SpecHooks, defaults: SpecHooks) SpecHooks {
        return .{
            .resume_after_forced = self.resume_after_forced orelse defaults.resume_after_forced,
            .observe_plain_tick = self.observe_plain_tick orelse defaults.observe_plain_tick,
        };
    }

    pub fn resumeAfterForced(self: SpecHooks, gen: *generate_mod.Generator, allocator: std.mem.Allocator) !spec_kind.ResumeOutcome {
        if (self.resume_after_forced) |f| return f(gen, allocator);
        return .refused;
    }

    pub fn observePlainTick(self: SpecHooks, gen: *generate_mod.Generator) void {
        if (self.observe_plain_tick) |f| f(gen);
    }
};

/// Server-side service callbacks and flags injected at Scheduler.init (isolated per-instance overrides allowed in tests).
pub const Services = struct {
    admission: AdmissionHooks = .{},
    vision: VisionHooks = .{},
    storage: StorageHooks = .{},
    thinking: ThinkingHooks = .{},
    activity: ActivityHooks = .{},
    spec: SpecHooks = .{},
    shutdown_flag: ?*const std.atomic.Value(bool) = null,

    /// Fills any null fields from `defaults` while keeping caller overrides intact.
    pub fn withDefaults(self: Services, defaults: Services) Services {
        return .{
            .admission = self.admission.withDefaults(defaults.admission),
            .vision = self.vision.withDefaults(defaults.vision),
            .storage = self.storage.withDefaults(defaults.storage),
            .thinking = self.thinking.withDefaults(defaults.thinking),
            .activity = self.activity.withDefaults(defaults.activity),
            .spec = self.spec.withDefaults(defaults.spec),
            .shutdown_flag = self.shutdown_flag orelse defaults.shutdown_flag,
        };
    }

    pub fn shutdownRequested(self: Services) bool {
        return if (self.shutdown_flag) |flag| flag.load(.acquire) else false;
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
    try std.testing.expect(s.shutdown_flag == null);

    s.storage.invalidateHotCacheBudget();
    s.activity.noteActivity();
    try std.testing.expect(!s.shutdownRequested());
    const ask = s.storage.currentDiskAsk();
    try std.testing.expectEqual(@as(u64, 0), ask.bytes);
    try std.testing.expect(!ask.explicit());
    try std.testing.expectEqual(@as(u32, 32), s.storage.ssmCheckpointStride(32, 128, false, 0));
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
    var default_shutdown = std.atomic.Value(bool).init(true);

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
        .shutdown_flag = &default_shutdown,
    };
    const override: Services = .{
        .admission = .{
            .fits = &OverrideHooks.fitsOverride,
            .request_chunk = &OverrideHooks.chunkOverride,
        },
    };
    const merged = override.withDefaults(defaults);

    var cfg: model_mod.ModelConfig = .{};
    try std.testing.expect(!merged.admission.fits.?(&cfg, 1, 64, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));
    try std.testing.expectEqual(@as(u32, 512), merged.admission.request_chunk.?(&cfg, 1, 64, trunk.KVQuantConfig.dense, false, 0, 0, false, false));
    try std.testing.expectEqual(@as(u64, 100), merged.admission.numbers.?(&cfg, 1, 64, trunk.KVQuantConfig.dense, false, false).needed);
    try std.testing.expect(merged.shutdownRequested());
    default_shutdown.store(false, .release);
    try std.testing.expect(!merged.shutdownRequested());

    var override_shutdown = std.atomic.Value(bool).init(true);
    const with_override_flag = Services.withDefaults(.{ .shutdown_flag = &override_shutdown }, defaults);
    try std.testing.expect(with_override_flag.shutdownRequested());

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
    var shutdown_a = std.atomic.Value(bool).init(false);
    var shutdown_b = std.atomic.Value(bool).init(true);

    const a_services: Services = .{
        .admission = .{ .fits = &HooksA.fits },
        .storage = .{ .disk_ask = &HooksA.ask },
        .activity = .{ .note_activity = &HooksA.note },
        .shutdown_flag = &shutdown_a,
    };
    const b_services: Services = .{
        .admission = .{ .fits = &HooksB.fits },
        .storage = .{ .disk_ask = &HooksB.ask },
        .activity = .{ .note_activity = &HooksB.note },
        .shutdown_flag = &shutdown_b,
    };

    var cfg: model_mod.ModelConfig = .{};
    try std.testing.expect(a_services.admission.fits.?(&cfg, 0, 8, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));
    try std.testing.expect(!b_services.admission.fits.?(&cfg, 0, 8, trunk.KVQuantConfig.dense, false, 0, 0, false, false, .{}));
    try std.testing.expect(!a_services.shutdownRequested());
    try std.testing.expect(b_services.shutdownRequested());

    a_services.activity.noteActivity();
    try std.testing.expectEqual(@as(u32, 1), HooksA.hits);
    try std.testing.expectEqual(@as(u32, 0), HooksB.hits);

    b_services.activity.noteActivity();
    try std.testing.expectEqual(@as(u32, 1), HooksA.hits);
    try std.testing.expectEqual(@as(u32, 10), HooksB.hits);

    try std.testing.expectEqualStrings("--prefix-cache-disk", a_services.storage.currentDiskAsk().sourceName());
    try std.testing.expectEqualStrings("model-settings.json", b_services.storage.currentDiskAsk().sourceName());
}
