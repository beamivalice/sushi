const std = @import("std");
const err_name = @import("../err_name.zig");
const media_state = @import("../media_state.zig");
const model_mod = @import("../model.zig");
const model_registry = @import("../model_registry.zig");
const decode_constraints = @import("../text_chat.zig").decode_constraints;
const generate_mod = @import("../generate.zig");
const mtp_plan = @import("../mtp_plan.zig");
const prefix_policy = @import("../prefix_policy.zig");
const spec_kind = @import("../spec_kind.zig");
const tokenizer_mod = @import("../text_chat.zig").tokenizer;
const trunk = @import("../trunk.zig");

/// Prefill chunk width chosen after the eviction-to-admit pass re-asks live memory.
pub const PostEvictionWidth = struct {
    /// The width the prefill runs at. Always the re-ask.
    width: u32,
    widened: bool,
    /// The re-ask came back narrower than the admitted width: memory moved between the reads.
    moved: bool,
};

/// Per-slot checkpoint retention summary passed into memory admission checks.
pub const CheckpointPlan = struct {
    keep: u32 = 0,
    released: bool = false,
    thought: bool = false,
    ablated: bool = false,
};

/// Prefill memory accounting figures reported by admission pricing hooks.
pub const MemoryBill = struct {
    needed: u64,
    available: u64,
    commit: u64 = 0,
    held: u64 = 0,
};

pub const LiveHold = struct { requests: u32 = 0, bytes: u64 = 0 };

/// Serving memory requirement summary computed during model preflight/load.
pub const LoadServingBill = @import("../arch/sched_types.zig").LoadServingBill;

/// Client-facing or server-side failure from multimodal validation or encoding.
pub const MediaFault = media_state.MediaFault;
pub const MediaRefusal = media_state.MediaRefusal;

/// Configured SSD prefix-cache ask and where that setting originated.
pub const DiskAsk = prefix_policy.DiskCacheAsk;

pub const AdmissionFitsFn = *const fn (
    config: *const model_mod.ModelConfig,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: *const trunk.KVQuantConfig,
    unchunked_prefill: bool,
    warm_matched: u64,
    warm_capacity: u64,
    warm_will_donate: bool,
    enable_mtp: bool,
    checkpoints: *const CheckpointPlan,
) callconv(.c) bool;

pub const AdmissionNumbersFn = *const fn (
    config: *const model_mod.ModelConfig,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: *const trunk.KVQuantConfig,
    unchunked_prefill: bool,
    enable_mtp: bool,
    ablated: bool,
    out: *MemoryBill,
) callconv(.c) void;

pub const RequestChunkFn = @import("../arch/sched_types.zig").RequestChunkFn;
pub const wrapRequestChunk = @import("../arch/sched_abi.zig").wrapRequestChunk;
pub const wrapLoadServingBill = @import("../arch/sched_abi.zig").wrapLoadServingBill;
pub const callLoadServingBill = @import("../arch/sched_abi.zig").callLoadServingBill;

pub const AdaptWidthFn = *const fn (
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    pos: usize,
    current: u32,
    cap: u32,
    st: *mtp_plan.AdaptiveWidthState,
    staged_host: u64,
) callconv(.c) u32;

pub const AdaptiveEnabledFn = *const fn (config: *const model_mod.ModelConfig) callconv(.c) bool;

pub const WidenOkFn = *const fn (
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    pos: usize,
    want: u32,
    has_loop_end: bool,
    loop_end: usize,
    room: *const trunk.Room,
    staged_host: u64,
) callconv(.c) bool;

pub const RefusedLogFn = *const fn (
    config: *const model_mod.ModelConfig,
    model: ?*model_registry.LoadedModel,
    prompt_len: usize,
    max_tokens: u32,
    kv_cfg: *const trunk.KVQuantConfig,
    unchunked_prefill: bool,
    warm_matched: u64,
    warm_capacity: u64,
    warm_will_donate: bool,
    enable_mtp: bool,
    checkpoints: *const CheckpointPlan,
    out: *model_registry.MemoryContextRefusal,
) callconv(.c) bool;

pub const VisionEncodeAvailableFn = media_state.VisionEncodeAvailableFn;
pub const VisionImageDecodeFn = media_state.VisionImageDecodeFn;
pub const VisionEncodeBillFn = media_state.VisionEncodeBillFn;
pub const VisionFitFaultFn = media_state.VisionFitFaultFn;

pub const LoadServingBillFn = @import("../arch/sched_types.zig").LoadServingBillFn;
pub const DiskAskFn = *const fn (config: *const model_mod.ModelConfig, out: *DiskAsk) callconv(.c) void;
pub const EffectiveSsmStrideFn = *const fn (raw_stride: u32, ram_enabled: bool, disk_bytes: u64) callconv(.c) u32;

pub const LoopCloseBoundFn = *const fn (
    allocator: *const std.mem.Allocator,
    lm: *model_registry.LoadedModel,
    tok: *const tokenizer_mod.Tokenizer,
    prompt_ptr: [*]const u32,
    prompt_len: usize,
    enable_thinking: bool,
    out: *decode_constraints.ThinkBound,
) callconv(.c) bool;

pub const NoteActivityFn = *const fn () callconv(.c) void;
pub const ResumeAfterForcedFn = *const fn (
    gen: *generate_mod.Generator,
    allocator: *const std.mem.Allocator,
    out: *spec_kind.ResumeOutcome,
) callconv(.c) err_name.CResult;
pub const ObservePlainTickFn = *const fn (gen: *generate_mod.Generator) callconv(.c) void;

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

    pub fn wrapFits(comptime f: fn (*const model_mod.ModelConfig, usize, u32, trunk.KVQuantConfig, bool, u64, u64, bool, bool, CheckpointPlan) bool) AdmissionFitsFn {
        return struct {
            fn call(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: *const trunk.KVQuantConfig, unchunked_prefill: bool, warm_matched: u64, warm_capacity: u64, warm_will_donate: bool, enable_mtp: bool, checkpoints: *const CheckpointPlan) callconv(.c) bool {
                return f(config, prompt_len, max_tokens, kv_cfg.*, unchunked_prefill, warm_matched, warm_capacity, warm_will_donate, enable_mtp, checkpoints.*);
            }
        }.call;
    }

    pub fn wrapNumbers(comptime f: anytype) AdmissionNumbersFn {
        const param_count = @typeInfo(@TypeOf(f)).@"fn".param_types.len;
        comptime std.debug.assert(param_count == 6 or param_count == 7);
        return struct {
            fn call(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: *const trunk.KVQuantConfig, unchunked_prefill: bool, enable_mtp: bool, ablated: bool, out: *MemoryBill) callconv(.c) void {
                if (comptime param_count == 7) {
                    out.* = f(config, prompt_len, max_tokens, kv_cfg.*, unchunked_prefill, enable_mtp, ablated);
                } else {
                    out.* = f(config, prompt_len, max_tokens, kv_cfg.*, unchunked_prefill, enable_mtp);
                }
            }
        }.call;
    }

    pub fn wrapAdapt(comptime f: fn (*const model_mod.ModelConfig, u64, usize, u32, u32, *mtp_plan.AdaptiveWidthState, u64) u32) AdaptWidthFn {
        return struct {
            fn call(config: *const model_mod.ModelConfig, kv_bits: u64, pos: usize, current: u32, cap: u32, st: *mtp_plan.AdaptiveWidthState, staged_host: u64) callconv(.c) u32 {
                return f(config, kv_bits, pos, current, cap, st, staged_host);
            }
        }.call;
    }

    pub fn wrapAdaptiveEnabled(comptime f: fn (*const model_mod.ModelConfig) bool) AdaptiveEnabledFn {
        return struct {
            fn call(config: *const model_mod.ModelConfig) callconv(.c) bool {
                return f(config);
            }
        }.call;
    }

    pub fn wrapWidenOk(comptime f: fn (*const model_mod.ModelConfig, u64, usize, u32, ?usize, trunk.Room, u64) bool) WidenOkFn {
        return struct {
            fn call(config: *const model_mod.ModelConfig, kv_bits: u64, pos: usize, want: u32, has_loop_end: bool, loop_end: usize, room: *const trunk.Room, staged_host: u64) callconv(.c) bool {
                return f(config, kv_bits, pos, want, if (has_loop_end) loop_end else null, room.*, staged_host);
            }
        }.call;
    }

    pub fn wrapRefusedLog(comptime f: fn (*const model_mod.ModelConfig, ?*model_registry.LoadedModel, usize, u32, trunk.KVQuantConfig, bool, u64, u64, bool, bool, CheckpointPlan) ?model_registry.MemoryContextRefusal) RefusedLogFn {
        return struct {
            fn call(config: *const model_mod.ModelConfig, model: ?*model_registry.LoadedModel, prompt_len: usize, max_tokens: u32, kv_cfg: *const trunk.KVQuantConfig, unchunked_prefill: bool, warm_matched: u64, warm_capacity: u64, warm_will_donate: bool, enable_mtp: bool, checkpoints: *const CheckpointPlan, out: *model_registry.MemoryContextRefusal) callconv(.c) bool {
                if (f(config, model, prompt_len, max_tokens, kv_cfg.*, unchunked_prefill, warm_matched, warm_capacity, warm_will_donate, enable_mtp, checkpoints.*)) |r| {
                    out.* = r;
                    return true;
                }
                return false;
            }
        }.call;
    }
};

/// Multimodal image decode and vision encode budget/fit hooks.
pub const VisionHooks = media_state.VisionHooks;

/// Serving memory bill and SSD cache policy hooks.
pub const StorageHooks = struct {
    load_serving_bill: ?LoadServingBillFn = null,
    disk_ask: ?DiskAskFn = null,
    effective_ssm_stride: ?EffectiveSsmStrideFn = null,

    pub fn withDefaults(self: StorageHooks, defaults: StorageHooks) StorageHooks {
        return .{
            .load_serving_bill = self.load_serving_bill orelse defaults.load_serving_bill,
            .disk_ask = self.disk_ask orelse defaults.disk_ask,
            .effective_ssm_stride = self.effective_ssm_stride orelse defaults.effective_ssm_stride,
        };
    }

    pub fn wrapDiskAsk(comptime f: fn (*const model_mod.ModelConfig) DiskAsk) DiskAskFn {
        return struct {
            fn call(config: *const model_mod.ModelConfig, out: *DiskAsk) callconv(.c) void {
                out.* = f(config);
            }
        }.call;
    }

    pub fn wrapEffectiveSsmStride(comptime f: fn (u32, bool, u64) u32) EffectiveSsmStrideFn {
        return struct {
            fn call(raw_stride: u32, ram_enabled: bool, disk_bytes: u64) callconv(.c) u32 {
                return f(raw_stride, ram_enabled, disk_bytes);
            }
        }.call;
    }

    pub fn currentDiskAskFor(self: StorageHooks, config: *const model_mod.ModelConfig) DiskAsk {
        if (self.disk_ask) |f| {
            var out: DiskAsk = undefined;
            f(config, &out);
            return out;
        }
        return config.prefix_cache.diskAsk();
    }

    pub fn ssmCheckpointStride(self: StorageHooks, raw_stride: u32, ram_enabled: bool, disk_bytes: u64) u32 {
        if (self.effective_ssm_stride) |f| return f(raw_stride, ram_enabled, disk_bytes);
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

    pub fn wrapLoopCloseBound(comptime f: fn (std.mem.Allocator, *model_registry.LoadedModel, *const tokenizer_mod.Tokenizer, []const u32, bool) ?decode_constraints.ThinkBound) LoopCloseBoundFn {
        return struct {
            fn call(allocator: *const std.mem.Allocator, lm: *model_registry.LoadedModel, tok: *const tokenizer_mod.Tokenizer, prompt_ptr: [*]const u32, prompt_len: usize, enable_thinking: bool, out: *decode_constraints.ThinkBound) callconv(.c) bool {
                if (f(allocator.*, lm, tok, prompt_ptr[0..prompt_len], enable_thinking)) |b| {
                    out.* = b;
                    return true;
                }
                return false;
            }
        }.call;
    }

    pub fn closeBound(
        self: ThinkingHooks,
        alloc: std.mem.Allocator,
        model: *model_registry.LoadedModel,
        tok: *const tokenizer_mod.Tokenizer,
        prompt: []const u32,
        enable_thinking: bool,
    ) ?decode_constraints.ThinkBound {
        if (self.loop_close_bound) |f| {
            var out: decode_constraints.ThinkBound = undefined;
            if (!f(&alloc, model, tok, prompt.ptr, prompt.len, enable_thinking, &out)) return null;
            return out;
        }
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

    pub fn wrapNoteActivity(comptime f: fn () void) NoteActivityFn {
        return struct {
            fn call() callconv(.c) void {
                f();
            }
        }.call;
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

    pub fn wrapResumeAfterForced(comptime f: fn (*generate_mod.Generator, std.mem.Allocator) anyerror!spec_kind.ResumeOutcome) ResumeAfterForcedFn {
        return struct {
            fn call(gen: *generate_mod.Generator, allocator: *const std.mem.Allocator, out: *spec_kind.ResumeOutcome) callconv(.c) err_name.CResult {
                const res = f(gen, allocator.*) catch |err| return err_name.CResult.fail(err);
                out.* = res;
                return err_name.CResult.success();
            }
        }.call;
    }

    pub fn wrapObservePlainTick(comptime f: fn (*generate_mod.Generator) void) ObservePlainTickFn {
        return struct {
            fn call(gen: *generate_mod.Generator) callconv(.c) void {
                f(gen);
            }
        }.call;
    }

    pub fn resumeAfterForced(self: SpecHooks, gen: *generate_mod.Generator, allocator: std.mem.Allocator) !spec_kind.ResumeOutcome {
        if (self.resume_after_forced) |f| {
            var out: spec_kind.ResumeOutcome = undefined;
            try f(gen, &allocator, &out).unwrap();
            return out;
        }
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
    try std.testing.expect(s.storage.disk_ask == null);
    try std.testing.expect(s.storage.effective_ssm_stride == null);
    try std.testing.expect(s.thinking.loop_close_bound == null);
    try std.testing.expect(s.activity.note_activity == null);
    try std.testing.expect(s.shutdown_flag == null);

    s.activity.noteActivity();
    try std.testing.expect(!s.shutdownRequested());
    var cfg: model_mod.ModelConfig = .{};
    const ask = s.storage.currentDiskAskFor(&cfg);
    try std.testing.expectEqual(prefix_policy.DEFAULT_DISK_CAP, ask.bytes);
    try std.testing.expect(!ask.explicit());
    try std.testing.expectEqual(@as(u32, 32), s.storage.ssmCheckpointStride(32, false, 0));
}

test "services withDefaults preserves overrides and backfills nulls" {
    const DefaultHooks = struct {
        var activity_calls: u32 = 0;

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

        fn note() void {
            activity_calls += 1;
        }

        fn ask(_: *const model_mod.ModelConfig) DiskAsk {
            return .{ .mode = .cap, .bytes = 4096, .source = .flag };
        }

        fn stride(_: u32, _: bool, _: u64) u32 {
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
    var default_shutdown = std.atomic.Value(bool).init(true);

    const defaults: Services = .{
        .admission = .{
            .fits = AdmissionHooks.wrapFits(DefaultHooks.fitsDefault),
            .numbers = AdmissionHooks.wrapNumbers(DefaultHooks.numbersDefault),
        },
        .storage = .{
            .disk_ask = StorageHooks.wrapDiskAsk(DefaultHooks.ask),
            .effective_ssm_stride = StorageHooks.wrapEffectiveSsmStride(DefaultHooks.stride),
        },
        .activity = .{
            .note_activity = ActivityHooks.wrapNoteActivity(DefaultHooks.note),
        },
        .shutdown_flag = &default_shutdown,
    };
    const override: Services = .{
        .admission = .{
            .fits = AdmissionHooks.wrapFits(OverrideHooks.fitsOverride),
            .request_chunk = wrapRequestChunk(OverrideHooks.chunkOverride),
        },
    };
    const merged = override.withDefaults(defaults);

    var cfg: model_mod.ModelConfig = .{};
    const dense = trunk.KVQuantConfig.dense;
    const empty_cp: CheckpointPlan = .{};
    try std.testing.expect(!merged.admission.fits.?(&cfg, 1, 64, &dense, false, 0, 0, false, false, &empty_cp));
    try std.testing.expectEqual(@as(u32, 512), merged.admission.request_chunk.?(&cfg, 1, 64, &dense, false, 0, 0, false, false, false));
    var bill: MemoryBill = undefined;
    merged.admission.numbers.?(&cfg, 1, 64, &dense, false, false, false, &bill);
    try std.testing.expectEqual(@as(u64, 100), bill.needed);
    try std.testing.expect(merged.shutdownRequested());
    default_shutdown.store(false, .release);
    try std.testing.expect(!merged.shutdownRequested());

    var override_shutdown = std.atomic.Value(bool).init(true);
    const with_override_flag = Services.withDefaults(.{ .shutdown_flag = &override_shutdown }, defaults);
    try std.testing.expect(with_override_flag.shutdownRequested());

    merged.activity.noteActivity();
    try std.testing.expectEqual(@as(u32, 1), DefaultHooks.activity_calls);
    const got_ask = merged.storage.currentDiskAskFor(&cfg);
    try std.testing.expectEqual(@as(u64, 4096), got_ask.bytes);
    try std.testing.expect(got_ask.explicit());
    try std.testing.expectEqual(@as(u32, 64), merged.storage.ssmCheckpointStride(16, true, got_ask.bytes));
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
        fn ask(_: *const model_mod.ModelConfig) DiskAsk {
            return .{ .mode = .cap, .bytes = 1024, .source = .flag };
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
        fn ask(_: *const model_mod.ModelConfig) DiskAsk {
            return .{ .mode = .cap, .bytes = 8192, .source = .server_key };
        }
    };

    HooksA.hits = 0;
    HooksB.hits = 0;
    var shutdown_a = std.atomic.Value(bool).init(false);
    var shutdown_b = std.atomic.Value(bool).init(true);

    const a_services: Services = .{
        .admission = .{ .fits = AdmissionHooks.wrapFits(HooksA.fits) },
        .storage = .{ .disk_ask = StorageHooks.wrapDiskAsk(HooksA.ask) },
        .activity = .{ .note_activity = ActivityHooks.wrapNoteActivity(HooksA.note) },
        .shutdown_flag = &shutdown_a,
    };
    const b_services: Services = .{
        .admission = .{ .fits = AdmissionHooks.wrapFits(HooksB.fits) },
        .storage = .{ .disk_ask = StorageHooks.wrapDiskAsk(HooksB.ask) },
        .activity = .{ .note_activity = ActivityHooks.wrapNoteActivity(HooksB.note) },
        .shutdown_flag = &shutdown_b,
    };

    var cfg: model_mod.ModelConfig = .{};
    const dense = trunk.KVQuantConfig.dense;
    const empty_cp: CheckpointPlan = .{};
    try std.testing.expect(a_services.admission.fits.?(&cfg, 0, 8, &dense, false, 0, 0, false, false, &empty_cp));
    try std.testing.expect(!b_services.admission.fits.?(&cfg, 0, 8, &dense, false, 0, 0, false, false, &empty_cp));
    try std.testing.expect(!a_services.shutdownRequested());
    try std.testing.expect(b_services.shutdownRequested());

    a_services.activity.noteActivity();
    try std.testing.expectEqual(@as(u32, 1), HooksA.hits);
    try std.testing.expectEqual(@as(u32, 0), HooksB.hits);

    b_services.activity.noteActivity();
    try std.testing.expectEqual(@as(u32, 1), HooksA.hits);
    try std.testing.expectEqual(@as(u32, 10), HooksB.hits);

    try std.testing.expectEqualStrings("--prefix-cache-disk", a_services.storage.currentDiskAskFor(&cfg).sourceName());
    try std.testing.expectEqualStrings("model-settings.json", b_services.storage.currentDiskAskFor(&cfg).sourceName());
}
