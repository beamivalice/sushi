const std = @import("std");
const test_note = @import("test_note.zig");
const settings_resolve = @import("settings_resolve.zig");
const server_state = @import("server_state.zig");
const arch_flags = @import("arch/flags.zig");
const arch_config = @import("arch/config.zig");
const mlx = @import("mlx.zig");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("tokenizer.zig");
const generate_mod = @import("generate.zig");
const drafter_mod = @import("arch/drafter.zig");
const mtp_mod = @import("mtp.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
const chip_mod = @import("chip.zig");
const model_mod = @import("model.zig");
const admission = @import("arch/admission.zig");
const vision_mod = @import("vision.zig");
const chat_mod = @import("chat.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const prefix_arch = @import("arch/prefix.zig");
const arch_serve = @import("arch/serve.zig");
const metrics_mod = @import("metrics.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const disk_placement = @import("disk_placement.zig");
const tokenize_cache_mod = @import("tokenize_cache.zig");
const segment_cache_mod = @import("segment_cache.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const model_discovery = @import("model_discovery.zig");
const log = @import("log.zig");
const load_clock = @import("load_clock.zig");
const catalog_mod = @import("checkpoint_catalog.zig");
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const gpu_mem = @import("gpu_mem.zig");
const io_util = @import("io_util.zig");
const status = @import("status.zig");
const Trunk = trunk.Trunk;
const arch_state = @import("arch/arch_state.zig");
const arch_handle = @import("arch/handle.zig");
const arch_load = @import("arch/load.zig");
const arch_sched = @import("arch/sched.zig");
const arch_packs = @import("arch/packs.zig");
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const dflash_mod = @import("dflash.zig");
const round_cost_mod = @import("round_cost.zig");
const expert_stream_mod = @import("expert_stream.zig");
const expert_store_mod = @import("expert_store.zig");
const expert_usage = @import("expert_usage.zig");
const DflashModel = dflash_mod.DflashModel;
const VisionEncoder = vision_mod.VisionEncoder;
const Weights = model_mod.Weights;
const ChatConfig = chat_mod.ChatConfig;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const sampler = @import("sampler.zig");
const testing = std.testing;
const bills = @import("bills.zig");
const bills_machine = @import("bills_machine.zig");
const bills_refusal = @import("bills_refusal.zig");
const static_bill = @import("static_bill.zig");
const ledger_mod = @import("ledger.zig");
const slot_admission = @import("slot_admission.zig");

// The load-time bills live in bills.zig; these are the names the loader and its callers use.
pub const billedFillPeakBytes = bills.billedFillPeakBytes;
const expertStreamingGateBytes = bills.expertStreamingGateBytes;
const fp8ExpertScratchBytes = bills.fp8ExpertScratchBytes;
pub const gateEstimateBytes = bills.gateEstimateBytes;
pub const loadRequirementBytes = bills.loadRequirementBytes;
pub const loadStagingBytes = bills.loadStagingBytes;
pub const coarseHeadBytes = bills.coarseHeadBytes;
const residentWeightBytes = bills.residentWeightBytes;
pub const streamedLoadRequirementBytes = bills.streamedLoadRequirementBytes;
pub const warmFloorChunkBytes = bills.warmFloorChunkBytes;
pub const warmNeedBytes = bills.warmNeedBytes;
const scheduler_mod = @import("scheduler.zig");
const services_mod = @import("scheduler/services.zig");
const BudgetRevise = scheduler_mod.BudgetRevise;
const LoadRequest = scheduler_mod.LoadRequest;
const Scheduler = scheduler_mod.Scheduler;
const UnloadRequest = scheduler_mod.UnloadRequest;
const hotCacheMemForLoad = scheduler_mod.hotCacheMemForLoad;
const publishDiskStats = scheduler_mod.publishDiskStats;
const publishHotCacheResidency = scheduler_mod.publishHotCacheResidency;

const exl3_kernels = @import("sushi_exl3").kernels;
const request_media = @import("request_media.zig");

/// Phase A1: model-load plan executed on the scheduler's inference thread.
///
/// mlx 0.31.2 uses thread-local GPU streams: every `mlx_*` op binds to the
/// stream of the calling thread, and JIT-compiled closures are tied to that
/// stream too. If main loads the model and the scheduler later calls forward,
/// mlx aborts with "no Stream(gpu, N) in current thread". Solution: the
/// scheduler's inference thread does the load itself so the stream is bound
/// on the right thread from t0.
///
/// CPU-only state (parsed config, tokenizer, chat config) is loaded by main
/// and passed in by reference. The mlx-allocating pieces (weights tensors,
/// Trunk, vision encoder, drafter, JIT compile, warmup) all run on the
/// inference thread before `init()` returns.
pub const LoadParams = struct {
    /// Registry that owns the entry to populate + provides snapshot/eviction
    /// bookkeeping. Outlives the scheduler.
    registry: *ModelRegistry,
    /// The (pre-registered) LoadedModel stub that will be promoted to
    /// `.ready` by the inference-thread load. Holds id/path on entry;
    /// `loadModelOnInferenceThread` installs weights/transformer/vision/
    /// drafter/tokenizer/chat_config/config into this slot. Lifetime
    /// matches the registry.
    entry: *LoadedModel,
    /// Heap-allocated parsed config. Ownership transfers to `entry` on
    /// successful load; caller must NOT deinit/free externally after
    /// a successful load.
    config: *ModelConfig,
    /// Heap-allocated tokenizer. Ownership transfers to `entry`.
    tok: *Tokenizer,
    /// Heap-allocated chat config. Ownership transfers to `entry`.
    chat_config: *ChatConfig,
    /// Path to the model directory. Borrowed; outlive scheduler.
    model_dir: []const u8,
    /// Optional pre-opened single-pass catalog (borrowed; caller keeps alive across load).
    catalog: ?*const CheckpointCatalog = null,
    /// Path to the assistant drafter checkpoint. Empty disables the drafter.
    /// Borrowed; outlive scheduler.
    drafter_dir: []const u8 = "",
    /// `--no-drafter`: never load a drafter, including one MERGED into the
    /// checkpoint. `drafter_dir == ""` stopped meaning "off" the moment a
    /// checkpoint could carry its own, so the opt-out needs its own bit.
    no_drafter: bool = false,
    /// Auto-load the Qwen native MTP sidecar when the model dir ships one.
    /// `--mtp` / `--no-mtp`; null = not given. A flag outranks the per-model `mtp`.
    mtp: ?bool = null,
    mtp_head_kv_quant: bool = false,
    /// Max MTP draft depth (CLI --mtp-max-depth; 0 = auto, resolved by
    /// generate_mod.resolveMtpDepthCap at load/Generator init).
    mtp_depth: u32 = 0,
    /// Whether to also load vision-tower weights. Combined with
    /// `config.has_vision` — false here disables vision regardless of config.
    load_vision: bool = false,
    /// Eager warmup: fault weight pages + run a tiny forward to JIT-compile
    /// the decode path on the inference thread. Adds ~600-900 ms at boot but
    /// keeps the first user request fast.
    warmup_eager: bool = true,
    /// `--kv-quant`; null = not given. A flag outranks the per-model `kv_quant`, which outranks the kv8 engine default.
    kv_quant: ?trunk.KVQuantConfig = null,
    /// Per-model hot prefix cache capacity (count). 0 disables.
    prefix_cache_capacity: u32 = 1,
    prefix_cache_ram_enabled: bool = true,
    /// Per-model hot prefix cache KV-bytes budget. 0 disables the byte cap.
    prefix_cache_mem_bytes: u64 = 0,
    /// Clamp the hot-cache byte budget against live post-load headroom
    /// (`server.prefixCacheMemForLoad`) — a pointer because the scheduler
    /// deliberately has no server.zig import. Null = no clamp (tests).
    prefix_cache_mem_resolver: ?*const fn (*model_mod.ModelConfig, u64, BudgetRevise, *u64) u64 = null,
    /// SSD tier byte budget for the hot prefix cache (`--prefix-cache-disk`).
    /// 0 disables persistence. Attached per model at load for pure-attention
    /// archs; entries live under `~/.sushi/kv-cache/<fingerprint>`.
    prefix_cache_disk_bytes: u64 = 0,
    /// Sizes the SSD budget for this model and logs the `Allocating` line (`server.prefixCacheDiskForLoad`);
    /// takes the cache directory. Null = `prefix_cache_disk_bytes` as given (tests).
    prefix_cache_disk_resolver: ?DiskResolver = null,
    memory_budget_tenths: u32 = 0,
    ssd_budget_bytes: u64 = 0,
    expert_cache_fit_resolver: ?FitResolver = null,
    /// Phase 1 (perf-plan): SSM/conv state snapshot stride during prefill.
    /// 0 = disabled (hybrid models bypass the hot prefix cache). Non-zero
    /// enables hybrid in `HotPrefixCache.shouldUse` and triggers per-stride
    /// snapshots in the Generator's prefill loop. Default 0 here so callers
    /// that don't set it (legacy paths) preserve pre-Phase-1 behavior;
    /// `main.zig` overrides via `--ssm-checkpoint-stride` for the serve path.
    ssm_checkpoint_stride: u32 = 0,
    /// Phase 1: cap on snapshots retained per request.
    ssm_checkpoint_max: u32 = 16,
    /// Iteration 2 (perf-plan Phase 4 #3): per-LoadedModel LRU cache
    /// of chat-template render+tokenize results. 0 disables the cache
    /// (useful for ablation benches / debugging). Default 4 matches
    /// `prefix_cache_capacity` — most warm-reuse benches exercise a
    /// handful of repeated prompts, and full chat conversations bump
    /// this counter anyway via LRU as new turns arrive.
    tokenize_cache_entries: u32 = 4,
    /// Headless boot: skip the startup load entirely and run the inference
    /// loop idle. The registry holds discovery stubs (or nothing); the first
    /// model — chat or media — loads on demand via `/v1/load-model`. `entry`/
    /// `config`/`tok`/`chat_config` are still required (they seed the
    /// scheduler's borrowed-view fields) but are never installed on an entry.
    no_initial_load: bool = false,
    /// Optional metrics sink. Null when --metrics is off (the default).
    /// Stored on the Scheduler and read by the `finishSlot` per-request funnel.
    metrics: ?*metrics_mod.Metrics = null,
    /// The --ctx-size launch flag (0 = not given).
    ctx_size: u32 = 0,
    /// Server-side callbacks injected immutably into the Scheduler.
    services: services_mod.Services = .{},
};

/// Signal to the parent waiting in `init()` that the inference thread is done
/// with its load (or has failed). After `started` flips, the parent reads
/// `load_failed` to decide whether to surface a startup error.
/// CPU time of every thread of this process, user and system.
fn processCpuNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.PROCESS_CPUTIME_ID, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn signalStarted(sch: *Scheduler) void {
    sch.started_mu.lockUncancelable(sch.io);
    defer sch.started_mu.unlock(sch.io);
    sch.started.store(true, .release);
    sch.started_cond.broadcast(sch.io);
}
/// The startup load passed every refusal that runs before its weights: `Scheduler.init` returns and the server
/// listens while the rest of the load runs.
pub fn signalPrechecked(sch: *Scheduler) void {
    sch.started_mu.lockUncancelable(sch.io);
    defer sch.started_mu.unlock(sch.io);
    sch.prechecked = true;
    sch.started_cond.broadcast(sch.io);
}

/// `SUSHI_TEST_LOAD_DELAY_MS=<ms>` holds the startup load after its refusals, so a test can observe the server
/// while the model loads (tests/test_early_listener.sh).
fn startupLoadDelayMs() u64 {
    if (!io_util.diagEnvOn("SUSHI_TEST_LOAD_DELAY_MS")) return 0;
    return std.fmt.parseInt(u64, std.mem.span(std.c.getenv("SUSHI_TEST_LOAD_DELAY_MS").?), 10) catch 0;
}

/// Set the load_error_name + flip load_failed. Best-effort dupe; on OOM the
/// parent still sees `load_failed=true` and surfaces "unknown".
pub fn recordLoadError(sch: *Scheduler, err_name: []const u8) void {
    if (sch.load_error_name) |old| sch.allocator.free(old);
    sch.load_error_name = sch.allocator.dupe(u8, err_name) catch null;
    sch.load_failed.store(true, .release);
}

/// Both load construction sites (here and main.zig's startup load) stamp the
/// per-model settings onto the config the bills and defaults read.
pub fn applyModelSettings(config: *ModelConfig, o: model_settings.Override) void {
    config.overrides.ctx = o.ctx_size orelse 0;
    config.overrides.kv_quant = o.kv_quant;
    if (o.kv_quant) |k| if (arch_flags.kvQuantRequestRefusal(config, k)) |why| {
        config.overrides.kv_quant = null;
        log.warn("[model-settings] kv_quant {s} ignored: {s}\n", .{ k.wireName(), why });
    };
    config.overrides.mtp = o.mtp;
    config.overrides.memory_budget_tenths = o.memory_budget_gb orelse 0;
    config.overrides.ssd_budget_gb = o.ssd_budget_gb orelse 0;
    config.overrides.budget_settings_conflict = o.budget_conflict;
    config.overrides.ssd_prefetch = o.ssd_prefetch;
    config.overrides.cooler = arch_flags.coolerSettingOf(config, o);
    config.cooler.setting_stray = arch_flags.strayCoolerSetting(config, o);
    config.stampCooler();
    config.overrides.preserve_thinking = o.preserve_thinking;
    config.overrides.vision = o.vision;
    config.overrides.max_tokens = o.max_tokens;
    config.overrides.expert_cache_bias = o.expert_cache_bias;
    config.overrides.prefill_chunk_max = o.prefill_chunk_max;
    config.overrides.prefill_chunk_min = o.prefill_chunk_min;
    config.overrides.max_concurrent = o.max_concurrent;
    config.overrides.max_kv_tokens = o.max_kv_tokens;
    resolveConcurrency(config);
    if (yarnFactorIgnoredLine(config, o.yarn_factor)) |line| log.warn("{s}\n", .{line});
    if (resolveBudget(0, 0, config.overrides.memory_budget_tenths, config.overrides.ssd_budget_gb, config.supportsExpertStreaming()).setting_ignored) {
        if (config.overrides.memory_budget_tenths > 0)
            log.warn("[model-settings] memory_budget_gb ignored: this checkpoint does not stream experts from SSD\n", .{});
        if (config.overrides.ssd_budget_gb > 0)
            log.warn("[model-settings] ssd_budget_gb ignored: this checkpoint does not stream experts from SSD\n", .{});
    }
}

/// The rows one batched tick of this model carries: the arch's own bound, else the shared batch width. An exclusive
/// model has one.
pub fn maxConcurrentCapFor(config: *const ModelConfig) u32 {
    if (arch_config.exclusiveDecode(config)) return 1;
    return @intCast(arch_sched.rowCap(config) orelse @import("sched_policy.zig").MAX_BATCH_GROUP);
}

/// The label a load line gives for who decided `max_concurrent`.
pub fn concurrencySourceText(source: model_mod.ConcurrencySource) []const u8 {
    return switch (source) {
        .flag => "--max-concurrent",
        .model_key => "the model's max_concurrent in model-settings.json",
        .server_key => "server.max_concurrent in model-settings.json",
        .default => "the default",
    };
}

/// Resolves `max_concurrent` onto the config: `--max-concurrent`, else the model's key, else the saved
/// `server.max_concurrent`, else 1. A value is held to the model's own batched width. An arch whose decode state can
/// never batch (`exclusiveDecode`) is fixed at 1; a model that owns its state only at runtime (DeepSeek when it does not
/// serve rows, a streamed GLM) is left to the admission gate's runtime `ownsModuleDecodeState` answer. Silent: it runs
/// again once the streaming plan sets residency (`applyStreamingPlan`), which a resident load's rows read, and
/// `logConcurrency` names a held value once the load has its own.
pub fn resolveConcurrency(config: *ModelConfig) void {
    const pick = concurrencyPick(config);
    config.max_kv_tokens = config.overrides.max_kv_tokens orelse 0;
    // A context frozen by an earlier load never outlives a lower cap.
    const cap = config.contextCap();
    if (cap > 0 and config.pinned_context > cap) config.pinned_context = cap;
    config.max_concurrent_source = pick.source;
    config.max_concurrent = if (arch_config.exclusiveDecode(config)) 1 else @min(pick.value, maxConcurrentCapFor(config));
}

const ConcurrencyPick = struct { value: u32, source: model_mod.ConcurrencySource };

fn concurrencyPick(config: *const ModelConfig) ConcurrencyPick {
    if (server_state.max_concurrent_flag) |v| return .{ .value = v, .source = .flag };
    if (config.overrides.max_concurrent) |v| return .{ .value = v, .source = .model_key };
    if (server_state.maxConcurrentFile()) |v| return .{ .value = v, .source = .server_key };
    return .{ .value = 1, .source = .default };
}

/// The load's concurrency line, and the reason when it serves fewer than were asked: read once the load is placed.
pub fn logConcurrency(config: *const ModelConfig) void {
    const pick = concurrencyPick(config);
    const src = concurrencySourceText(pick.source);
    if (pick.value > config.max_concurrent and arch_config.exclusiveDecode(config)) {
        log.info("[concurrency] {s} serves one request at a time: max_concurrent {d} ({s}) is fixed at 1\n", .{ config.model_type, pick.value, src });
    } else if (pick.value > config.max_concurrent) {
        log.info("[concurrency] {s}: max_concurrent {d} ({s}) is above its {d}-row decode limit; serving {d}\n", .{ config.model_type, pick.value, src, config.max_concurrent, config.max_concurrent });
    } else log.info("[concurrency] {s}: max_concurrent {d} ({s})\n", .{ config.model_type, config.max_concurrent, src });
}

/// A saved `yarn_factor` the parse did not apply is ignored with this one line, never a refusal: the file outlives the arch it was saved for.
pub fn yarnFactorIgnoredLine(config: *const ModelConfig, saved: ?u8) ?[]const u8 {
    if (saved == null or config.overrides.yarn_factor != null) return null;
    return model_settings.unavailable("yarn_factor", arch_flags.settingsFit(config)) orelse "model-settings.json yarn_factor is ignored: the config.json was parsed without it";
}

/// A context the flag or the saved ctx_size asks above the model's `max_kv_tokens`: no request could ever hold it.
pub fn contextKvTokensRefusal(buf: []u8, config: *const ModelConfig, ctx_flag: u32) ?[]const u8 {
    const pick = model_settings.contextPick(ctx_flag, config.overrides.ctx);
    return model_settings.ctxAboveKvTokensLine(buf, pick.value, config.overrides.max_kv_tokens orelse 0, pick.source);
}

/// The line that refuses a load whose `--ctx-size`, or else model-settings.json `ctx_size`, is above the window the config
/// has under the settings and `--config-overrides`; null when it fits.
pub fn contextWindowRefusal(buf: []u8, config: *const ModelConfig, ctx_flag: u32) ?[]const u8 {
    const pick = model_settings.contextPick(ctx_flag, config.overrides.ctx);
    return model_settings.ctxAboveWindowLine(buf, pick.value, config.contextWindow(), config.overrides.yarn_factor, pick.source);
}

/// The load's warm: faults weight pages and compiles the decode path's kernels with throwaway forwards on this thread's
/// stream (~600-900 ms at boot, so the first request skips a cold path), then the verify widths up to `verify_cap` when
/// MTP is on, then the arch's spec warm; on Sushi Cooler then served requests at every templated width
/// (`cooler_warm.warmServed`). On MLX a failed step warns and the load serves. On Sushi Cooler a forward that fails in
/// the warm fails in a request, so the load does not serve; a warm that ends seals the engine.
pub fn warmLoad(io: std.Io, a: std.mem.Allocator, config: *const ModelConfig, xfm: *Trunk, verify_cap: ?u32, aux_head: ?*anyopaque, kv: trunk.KVQuantConfig) !void {
    if (comptime @import("builtin").is_test) {
        if (config.test_skip_warm) {
            // A light load still ends with the plans and the seal a served load's warm leaves.
            if (arch_handle.onEngine(null, config)) {
                const cooler = @import("arch/cooler.zig");
                try cooler.planLoad(xfm);
                cooler.warmEnded(xfm);
                if (!xfm.warm_skipped) mlx.engine.warmSkipped();
                xfm.warm_skipped = true;
            }
            return;
        }
    }
    var pipelines = beginPipelines(io, a, config);
    defer if (pipelines) |*p| p.deinit();
    return warmLoadWith(io, a, config, xfm, verify_cap, aux_head, kv, if (pipelines) |*p| p else null);
}

/// Starts preloading a Cooler load's pipeline manifest asynchronously on worker threads so weight I/O can overlap.
/// Caller must call `plan.await()` before the first Metal dispatch (or `plan.deinit()` on error).
pub fn beginPipelinesAsync(io: std.Io, a: std.mem.Allocator, config: *const ModelConfig) ?@import("arch/cooler_pipelines.zig").Plan {
    if (!arch_handle.onEngine(null, config)) return null;
    var plan = @import("arch/cooler_pipelines.zig").beginFor(a, io, config) orelse return null;
    plan.startAsync();
    return plan;
}

/// A Cooler load's pipeline manifest, opened before anything it lists is needed: it first makes what the manifest
/// lists (the warm's and what earlier requests compiled late), on worker threads, so the warm makes nothing it lists;
/// the kept shapes of the load's plans sit beside it. null off Cooler.
pub fn beginPipelines(io: std.Io, a: std.mem.Allocator, config: *const ModelConfig) ?@import("arch/cooler_pipelines.zig").Plan {
    var plan = beginPipelinesAsync(io, a, config) orelse return null;
    _ = plan.await();
    return plan;
}

/// `warmLoad` over the manifest `pipelines` the load opened (`beginPipelines`).
pub fn warmLoadWith(io: std.Io, a: std.mem.Allocator, config: *const ModelConfig, xfm: *Trunk, verify_cap: ?u32, aux_head: ?*anyopaque, kv: trunk.KVQuantConfig, pipelines: ?*@import("arch/cooler_pipelines.zig").Plan) !void {
    if (comptime @import("builtin").is_test) {
        if (config.test_skip_warm) {
            if (arch_handle.onEngine(null, config)) {
                const cooler = @import("arch/cooler.zig");
                try cooler.planLoad(xfm);
                cooler.warmEnded(xfm);
                if (!xfm.warm_skipped) mlx.engine.warmSkipped();
                xfm.warm_skipped = true;
            }
            return;
        }
    }
    // Every step below is the load's warm; an arch's own warm inside it charges itself (`load_clock.warmDone`).
    const warm_clock = load_clock.outer();
    const made_before = mlx.engine.pipelinesMade();
    defer {
        const made = mlx.engine.pipelinesMade();
        load_clock.outerWarmDone(warm_clock, made.ns -| made_before.ns, made.count -| made_before.count);
    }
    const warmup_start = std.Io.Timestamp.now(io, .awake);
    const on_engine = arch_handle.onEngine(null, config);
    const cooler_pipelines = @import("arch/cooler_pipelines.zig");
    const plan = pipelines;
    if (on_engine) @import("arch/cooler.zig").warmBegins(xfm);
    xfm.warmup() catch |err| {
        var cause: [512]u8 = undefined;
        if (on_engine) {
            log.err("Warmup failed ({s}: {s}); a load on Sushi Cooler does not serve without it\n", .{ @errorName(err), latchedCause(&cause) });
            return err;
        }
        log.warn("Warmup failed ({s}: {s}); continuing without it — first request may be slow.\n", .{ @errorName(err), latchedCause(&cause) });
    };
    const tp = @import("tp.zig");
    const warmup_ns: u64 = @intCast(warmup_start.untilNow(io, .awake).nanoseconds);
    log.info("Warmup complete ({d} ms).\n", .{warmup_ns / std.time.ns_per_ms});
    if (tp.on() and tp.isFollower()) {
        if (comptime @hasField(@import("arch/registry.zig").Arch, "dsv41")) {
            if (xfm.arch == .dsv41) try @import("dsv41/dsv41_serving.zig").followUntilWarmDone(xfm);
        }
    } else {
        if (verify_cap) |cap| arch_load.warmVerify(config, xfm, cap, kv) catch |err| {
            var cause: [512]u8 = undefined;
            if (on_engine) {
                log.err("[spec-warmup] failed ({s}: {s}); a load on Sushi Cooler does not serve without it\n", .{ @errorName(err), latchedCause(&cause) });
                return err;
            }
            log.warn("[spec-warmup] failed ({s}: {s}); the first round at each width pays its kernel compile inside the round.\n", .{ @errorName(err), latchedCause(&cause) });
        };
        arch_load.warmSpec(io, config, xfm, aux_head, kv);
        if (!on_engine) return;
        // The served warm runs to make pipelines: a manifest that holds the marker of a warm that ran whole under this load's
        // shape has made every one, and the warm skips its requests (`cooler_warm.warmServed`); a request that compiles one
        // late writes it in for the next load.
        @import("cooler_warm.zig").warmServed(io, a, xfm, generate_mod.MtpHeadRef.fromModel(xfm, verify_cap != null, aux_head)) catch |err| {
            var cause: [512]u8 = undefined;
            log.err("[warm] a served request failed ({s}: {s}); a load on Sushi Cooler does not serve without it\n", .{ @errorName(err), latchedCause(&cause) });
            return err;
        };
        if (tp.on() and tp.isLead()) try tp.lead(.warm, .{ .arg = 1 }, &.{});
    }
    if (!on_engine) return;
    @import("arch/cooler.zig").planLoad(xfm) catch |err| {
        var cause: [512]u8 = undefined;
        log.err("[plan] the load's plans were not built ({s}: {s}); a load on the static bill does not serve without them\n", .{ @errorName(err), latchedCause(&cause) });
        return err;
    };
    @import("arch/cooler.zig").warmEnded(xfm);
    if (plan) |p| p.store() else cooler_pipelines.finalizeLate();
}

/// The load's `[mtp]` line. The switch is `--mtp` whatever drafts: an arch whose head is its own block drafter
/// (`block`) is named beside it.
fn mtpLoadLine(buf: []u8, state: []const u8, why: []const u8, source: []const u8, block: ?@import("spec_types.zig").Kind) []const u8 {
    const drafting = if (std.mem.eql(u8, state, "on")) block else null;
    return std.fmt.bufPrint(buf, "[mtp] {s} ({s}{s}){s}{s}", .{ state, why, source, if (drafting != null) ", drafting with " else "", if (drafting) |k| k.label() else "" }) catch buf[0..0];
}

test "the load's [mtp] line names the arch's own drafter beside the switch, and nothing more for an MTP head or a switch that is off" {
    var buf: [192]u8 = undefined;
    try testing.expectEqualStrings("[mtp] on (--mtp), drafting with DFly2", mtpLoadLine(&buf, "on", "", "--mtp", .dfly2));
    try testing.expectEqualStrings("[mtp] on (default), drafting with DSpark", mtpLoadLine(&buf, "on", "", "default", .dspark));
    try testing.expectEqualStrings("[mtp] on (default)", mtpLoadLine(&buf, "on", "", "default", null));
    try testing.expectEqualStrings("[mtp] off (streaming; default)", mtpLoadLine(&buf, "off", "streaming; ", "default", null));
    try testing.expectEqualStrings("[mtp] off (--no-mtp)", mtpLoadLine(&buf, "off", "", "--no-mtp", .dspark));
    try testing.expectEqualStrings("[mtp] off (model settings)", mtpLoadLine(&buf, "off", "", "model settings", .dfly2));
}

/// The SSD tier's hold grid: the checkpoint stride's base, so a point the checkpoint grid made is never off the hold grid
/// (a named `--prefill-chunk-max 2048` holds 2048-grid points; a bound-free load keeps the 8192 it always had).
pub fn ssdHoldStride(config: *const model_mod.ModelConfig, stride: u32) u32 {
    return @intCast(@import("prefill_plan.zig").effectiveSsmCheckpointStride(stride, @import("bills.zig").checkpointStrideBase(config)));
}

/// The arena a load on the ledger holds at a candidate chunk, from the plans it recorded (`arch/cooler.zig` `planArena`).
/// A load that warms, of an arch on the ledger (`static_bill.onLedger`): its ledger opens with its budget, read once, its
/// plans are recorded, its prefill chunk is fixed on the arena they measure (D98), and that arena is made, so its warm
/// runs what a request runs (D107). The trunk's copy of the config takes the chunk. Any other load is left as it is.
pub fn openLedger(config: *ModelConfig, xfm: *Trunk, before: static_bill.Before, warms: bool, tower: ?*@import("arch/media.zig").Tower) !void {
    const plan_t0 = load_clock.now();
    defer load_clock.planDone(plan_t0);
    const cooler = @import("arch/cooler.zig");
    const room: ?u64 = if (static_bill.onLedger(config, warms)) try static_bill.open(config, before) else null;
    var measured: PlanArena = .{ .xfm = xfm };
    if (room) |r| {
        try bills.refuseStaticChunkBeforePlans(config, r);
        try cooler.planRecord(xfm, tower);
    }
    const chunk = try bills.fixStaticPrefillChunk(config, if (room) |r| .{ .room = r, .arena = measured.arena() } else null);
    if (chunk == 0) return;
    xfm.config.static_prefill_chunk = chunk;
    xfm.config.pinned_prefill_chunk = chunk;
    config.static_ledger.?.terms = bills.ledgerTermsAt(config, bills.defaultKvBits(config), chunk).?;
    try cooler.planLoad(xfm);
}

/// A load on the ledger whose warm ended is sealed: its model bill is committed and its context fixed
/// (`static_bill.seal`), and the trunk's copy of the config takes both. Any other load is left as it is.
pub fn sealLedger(config: *ModelConfig, xfm: *Trunk, before: static_bill.Before) !void {
    if (config.static_ledger == null) return;
    var measured: PlanArena = .{ .xfm = xfm };
    try static_bill.seal(config, before, measured.arena());
    xfm.config.static_ledger = config.static_ledger;
    xfm.config.pinned_context = config.pinned_context;
}

pub const PlanArena = struct {
    xfm: *Trunk,

    pub fn arena(self: *PlanArena) bills.ArenaAt {
        return .{ .ctx = self, .at = at };
    }

    fn at(ctx: *anyopaque, chunk: u32) anyerror!u64 {
        const self: *PlanArena = @ptrCast(@alignCast(ctx));
        return (try @import("arch/cooler.zig").planArena(self.xfm, chunk)) orelse error.LedgerLoadRecordedNoPlans;
    }
};

/// Points a load's expert engine at the config admission reads: what a prefill may still borrow, and its own share of
/// the lent decoder pools.
pub fn publishEngine(xfm: *Trunk, config: *model_mod.ModelConfig) void {
    const engine = xfm.expert_stream orelse return;
    engine.borrow_publish = &config.expert_borrow_bytes;
    engine.lent_publish = &config.expert_lent_bytes;
    engine.publishBorrowable();
}

/// JIT-compiles the activation kernels, bound to this thread's MLX stream. Skipped when there's no GPU backend
/// (iOS Simulator's CPU-only MLX): mlx_compile is Metal kernel fusion and asks for a GPU stream that doesn't exist;
/// the runtime falls back to the uncompiled paths when compiled_* stays null. A Cooler load compiles none: an MLX
/// closure would run its forwards' chains off the engine of our own, which runs each chain op by op instead.
pub fn compileClosures(xfm: *Trunk, set: arch_state.CompileSet) void {
    if (mlx.noGpuBackend() or mlx.engine.isStream(xfm.s)) return;
    if (xfm.config.hidden_act == .gelu_approx) {
        xfm.compileGelu();
        xfm.compileGeglu();
    }
    if (xfm.moe_layers != null) xfm.compileMoeRouting();
    arch_state.compile(xfm, set);
}

pub const LaunchRefusal = struct { err: error{ ArchitectureUnsupported, GlmKvQuantUnsupported, LaunchFlagUnsupported, PrefillChunkSettingRefused, ContextSizeAboveWindow, ContextSizeAboveKvTokens }, line: []const u8 };

/// Why a load of `config` is refused before it reads a weight: its arch, a launch flag or saved kv_quant it cannot act
/// on, a context above its window. The cold-load pre-check, the load and offline mode ask the same question.
pub fn launchRefusal(buf: []u8, config: *const ModelConfig, kv_quant: ?trunk.KVQuantConfig, ctx_flag: u32) ?LaunchRefusal {
    return launchRefusalFor(buf, config, kv_quant, ctx_flag, .serves);
}

/// What a load is for: one that serves requests warms, so an arch that bills on the ledger is on it
/// (`static_bill.onLedger`); an offline one (`sushi kld`) is on none.
pub const LoadUse = enum { serves, offline };

/// `launchRefusal` of a load for `use`.
pub fn launchRefusalFor(buf: []u8, config: *const ModelConfig, kv_quant: ?trunk.KVQuantConfig, ctx_flag: u32, use: LoadUse) ?LaunchRefusal {
    if (model_mod.archGateLine(buf, config)) |line| return .{ .err = error.ArchitectureUnsupported, .line = line };
    const launch_kv = trunk.KvCacheChoice.resolve(kv_quant, config.overrides.kv_quant);
    if (arch_flags.kvQuantRequestRefusal(config, launch_kv.config)) |why| {
        const line = std.fmt.bufPrint(buf, "[kv-cache] {s}", .{why}) catch why;
        return .{ .err = error.GlmKvQuantUnsupported, .line = line };
    }
    if (arch_flags.archFlagRefusal(config, .{
        .kv_quant = kv_quant != null,
        .qwen_gdn_16 = !model_mod.qwen_gdn_f32,
        .mtp_head_kv_quant = trunk.Trunk.mtp_head_kv_quant_flag,
        .drop_expert = config.drop_expert != 0,
        .ssd_prefetch = config.ssd_prefetch != null,
        .drafter = settings_resolve.launch.drafter,
        .mtp_min_depth = if (depth_bounds.active.min > 1) depth_bounds.active.min else 0,
        .mtp_max_depth = depth_bounds.active.max,
    })) |why| return .{ .err = error.LaunchFlagUnsupported, .line = why };
    switch (bills.prefillChunkBounds(buf, config)) {
        .refused => |line| return .{ .err = if (settings_resolve.chunkBounds(config).refused.fromFile()) error.PrefillChunkSettingRefused else error.LaunchFlagUnsupported, .line = line },
        .bounds => {},
    }
    if (contextWindowRefusal(buf, config, ctx_flag)) |line| return .{ .err = error.ContextSizeAboveWindow, .line = line };
    if (contextKvTokensRefusal(buf, config, ctx_flag)) |line| return .{ .err = error.ContextSizeAboveKvTokens, .line = line };
    if (use == .serves) if (bills.ledgerWindowRefusal(buf, config, ctx_flag)) |line| return .{ .err = error.ContextSizeAboveWindow, .line = line };
    return null;
}

/// The load lines for each setting and flag the model takes no effect from.
pub fn logIgnoredSettings(config: *const ModelConfig) void {
    if (arch_flags.settingsSsdPrefetchIgnoredLine(config)) |line| log.info("{s}\n", .{line});
    if (arch_flags.expertCacheBiasIgnoredLine(config)) |line| log.info("{s}\n", .{line});
    if (arch_flags.settingsCoolerIgnoredLine(config)) |line| log.info("{s}\n", .{line});
    for (arch_flags.coolerOffIgnoredLines(config)) |line| if (line) |l| log.info("{s}\n", .{l});
    if (arch_flags.settingsKvQuantIgnoredLine(config)) |line| log.info("{s}\n", .{line});
}

/// A load's MTP decision: `--mtp`/`--no-mtp` > the per-model `mtp` > on.
pub fn mtpChoiceFor(flag: ?bool, config: *const ModelConfig) model_settings.MtpChoice {
    return model_settings.MtpChoice.resolve(flag, config.overrides.mtp, model_settings.default_mtp);
}

/// The streaming gate's verdict on a load's MTP choice (`expert_stream.mtpUnderStreaming`). The gate
/// runs before the load marks its config streamed.
pub fn mtpStreamingVerdict(choice: model_settings.MtpChoice, head_supported: bool) expert_stream_mod.MtpUnderStreaming {
    return expert_stream_mod.mtpUnderStreaming(choice.on, choice.source == .model_settings, choice.source == .default, head_supported);
}

/// The layouts whose experts stream beside a resident drafting head; the pack's own head is read from disk only after this.
fn headLayoutSupported(config: *const ModelConfig, layout: expert_stream_mod.quant.Layout) bool {
    return admission.streamedMtpHead(config, layout);
}

pub fn streamedHeadSupportedFromCatalog(io: std.Io, allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig) bool {
    const scope = catalog.enter();
    defer scope.end();
    const geometry = config.expertGeometry();
    const layout = expert_store_mod.streamingLayoutOfCatalog(catalog, config.model_type, geometry.layers, geometry.first_moe_layer) catch return false;
    if (!headLayoutSupported(config, layout)) return false;
    return arch_load.shipsHead(io, allocator, config, catalog.dir_path) orelse true;
}

pub fn streamedHeadSupportedAt(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8) bool {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return streamedHeadSupportedFromCatalog(io, allocator, cat, config);
    }
    const span = load_clock.beginCatalog();
    defer span.end();
    const geometry = config.expertGeometry();
    const layout = expert_stream_mod.quant.streamingLayoutOfDir(allocator, io, config.model_type, model_dir, geometry.layers, geometry.first_moe_layer) catch return false;
    if (!headLayoutSupported(config, layout)) return false;
    return arch_load.shipsHead(io, allocator, config, model_dir) orelse true;
}

test "a drafting head streams beside the experts only for the layouts its arch reads" {
    const rows = [_]struct { model_type: []const u8, exl3: bool, mxfp4_w123: bool }{
        .{ .model_type = "qwen4_exp", .exl3 = true, .mxfp4_w123 = false },
        .{ .model_type = "deepseek_v41", .exl3 = true, .mxfp4_w123 = true },
        .{ .model_type = "mimo_v2", .exl3 = false, .mxfp4_w123 = false },
        .{ .model_type = "glm5_next", .exl3 = false, .mxfp4_w123 = false },
    };
    for (rows) |r| {
        if (@import("arch/registry.zig").ofModelType(r.model_type) == null) continue;
        const config = ModelConfig{ .model_type = r.model_type };
        for (std.enums.values(expert_stream_mod.quant.Layout)) |layout| {
            const want = (layout == .exl3_k4 and r.exl3) or (layout == .mxfp4_w123 and r.mxfp4_w123);
            try testing.expectEqual(want, headLayoutSupported(&config, layout));
        }
    }
}

/// Does the pack in `model_dir` ship the head its arch drafts with: Flash-Next's MTP head, MiMo's heads, DeepSeek's DSpark stages?
pub fn packShipsMtpHead(io: std.Io, allocator: std.mem.Allocator, model_type: []const u8, model_dir: []const u8) bool {
    const probe = ModelConfig{ .model_type = model_type };
    if (arch_config.fact(&probe, "dflash_by_flag")) return model_discovery.readStubMeta(io, allocator, model_dir).has_mtp;
    if (arch_load.shipsHead(io, allocator, &probe, model_dir)) |ships| return ships;
    return false;
}

/// A resident load's drafting head from its MTP decision and whether the pack ships the head: kept when both hold,
/// missing (resolved off) for the default on a pack without one, refused for an asked-for one.
pub fn residentHead(mtp: model_settings.MtpChoice, ships: bool) error{MtpHeadMissing}!struct { kept: bool, missing: bool } {
    if (mtp.on and !ships and mtp.source != .default) return error.MtpHeadMissing;
    return .{ .kept = mtp.on and ships, .missing = mtp.on and !ships };
}

test "a resident load keeps the drafting head the pack ships, drops a default one it lacks and refuses an asked-for one" {
    const on_default: model_settings.MtpChoice = .{ .on = true, .source = .default };
    const on_flag: model_settings.MtpChoice = .{ .on = true, .source = .flag };
    const off_flag: model_settings.MtpChoice = .{ .on = false, .source = .flag };
    const kept = try residentHead(on_default, true);
    try testing.expect(kept.kept and !kept.missing);
    const dropped = try residentHead(on_default, false);
    try testing.expect(!dropped.kept and dropped.missing);
    try testing.expectError(error.MtpHeadMissing, residentHead(on_flag, false));
    const off = try residentHead(off_flag, true);
    try testing.expect(!off.kept and !off.missing);
}

/// An engine-default MTP under expert streaming resolves off (`expert_stream.mtpUnderStreaming`):
/// the head is not loaded and the load log reads `off (streaming; default)`.
pub fn mtpDefaultOffUnderStreaming(choice: model_settings.MtpChoice, expert_streaming: bool, head_kept: bool) bool {
    return expert_streaming and !head_kept and choice.on and choice.source == .default;
}

test "a streamed load drops only the engine-default MTP, never an asked-for one" {
    try testing.expect(mtpDefaultOffUnderStreaming(.{ .on = true, .source = .default }, true, false));
    try testing.expect(!mtpDefaultOffUnderStreaming(.{ .on = true, .source = .default }, true, true));
    try testing.expect(!mtpDefaultOffUnderStreaming(.{ .on = true, .source = .default }, false, false));
    try testing.expect(!mtpDefaultOffUnderStreaming(.{ .on = true, .source = .flag }, true, false));
    try testing.expect(!mtpDefaultOffUnderStreaming(.{ .on = false, .source = .default }, true, false));
}

/// What a load line and `/props` read for the MTP and KV keys.
const LaunchPicks = struct {
    mtp: model_settings.MtpChoice,
    kv: trunk.KvCacheChoice,

    fn of(mtp_flag: ?bool, kv_flag: ?trunk.KVQuantConfig, config: *const ModelConfig) LaunchPicks {
        return .{
            .mtp = mtpChoiceFor(mtp_flag, config),
            .kv = trunk.KvCacheChoice.resolve(kv_flag, config.overrides.kv_quant),
        };
    }
};

test "an explicit launch flag outranks model-settings.json for MTP and KV" {
    var file = ModelConfig{};
    file.overrides.mtp = false;
    file.overrides.kv_quant = .dense;

    const unflagged = LaunchPicks.of(null, null, &file);
    try testing.expect(!unflagged.mtp.on);
    try testing.expectEqual(settings_resolve.Source.model_settings, unflagged.mtp.source);
    try testing.expectEqualStrings("model-settings.json", unflagged.kv.sourceName());

    const flagged = LaunchPicks.of(true, trunk.KVQuantConfig.affine(4), &file);
    try testing.expect(flagged.mtp.on);
    try testing.expectEqualStrings("--mtp", flagged.mtp.sourceName());
    try testing.expectEqualStrings("kv4", flagged.kv.label());
    try testing.expectEqualStrings("--kv-quant", flagged.kv.sourceName());
}

test "the width a load warms its spec verify at is the one it resolved, a file kv_quant included" {
    var cfg = ModelConfig{ .model_type = "qwen4_exp" };
    try testing.expectEqual(trunk.KVQuantConfig.engine_default, bills.kvCacheForLaunch(&cfg, null).config);
    cfg.overrides.kv_quant = trunk.KVQuantConfig.affine(4);
    try testing.expectEqual(trunk.KVQuantConfig.affine(4), bills.kvCacheForLaunch(&cfg, null).config);
    try testing.expectEqual(trunk.KVQuantConfig.affine(6), bills.kvCacheForLaunch(&cfg, trunk.KVQuantConfig.affine(6)).config);
}

test "a model-settings kv_quant the MLA latent cannot store is dropped at stamping, never a refused load" {

    try test_note.needArchs(&.{"glm5"});
    var glm = ModelConfig{ .model_type = "glm5_next" };
    applyModelSettings(&glm, .{ .kv_quant = trunk.KVQuantConfig.affine(4) });
    try testing.expect(glm.overrides.kv_quant == null);
    applyModelSettings(&glm, .{ .kv_quant = trunk.KVQuantConfig.affine(6) });
    try testing.expectEqual(@as(u8, 6), glm.overrides.kv_quant.?.bits);
    var qwen = ModelConfig{ .model_type = "qwen4_exp" };
    applyModelSettings(&qwen, .{ .kv_quant = trunk.KVQuantConfig.affine(4) });
    try testing.expectEqual(@as(u8, 4), qwen.overrides.kv_quant.?.bits);
}

test "a saved yarn_factor an arch cannot read is ignored with a line naming why; one the parse applied says nothing" {
    var glm = ModelConfig{ .model_type = "glm5_next" };
    try testing.expect(std.mem.indexOf(u8, yarnFactorIgnoredLine(&glm, 4).?, "YaRN") != null);
    try testing.expect(yarnFactorIgnoredLine(&glm, null) == null);
    var qwen = ModelConfig{ .model_type = "qwen4_exp", .overrides = .{ .yarn_factor = 4 }};
    try testing.expect(yarnFactorIgnoredLine(&qwen, 4) == null);
}

test "an explicit --mtp keeps the head on a streamed load, or refuses when it cannot" {
    const asked = mtpChoiceFor(true, &ModelConfig{});
    try testing.expectEqual(expert_stream_mod.MtpUnderStreaming.keep, mtpStreamingVerdict(asked, true));
    try testing.expectEqual(expert_stream_mod.MtpUnderStreaming.refuse, mtpStreamingVerdict(asked, false));
    var streamed = ModelConfig{};
    streamed.expert_streaming = true;
    try testing.expect(mtpChoiceFor(true, &streamed).on);
}

pub const BudgetMode = enum {
    /// Legacy `--ssd-budget-gb` / `ssd_budget_gb` / RAM default: `bytes` is the weights-only budget.
    weights_only,
    /// Canonical `--memory-budget-gb` / `memory_budget_gb`: `bytes` is the total RAM budget (weights + cache + scratch + serving).
    total_memory,
};

pub const SsdBudgetOrigin = enum { none, flag, model_settings, ram_default };

pub const SsdBudgetChoice = struct {
    bytes: u64,
    origin: SsdBudgetOrigin,
    setting_ignored: bool,
    mode: BudgetMode = .weights_only,
    /// Requested tenths of GiB when `mode == .total_memory` (e.g. 455 = 45.5 GiB); 0 otherwise.
    tenths: u32 = 0,
    /// The `iogpu.wired_limit_mb` that earned a 128 GB Mac the larger default; 0 = none did.
    wired_limit_mb: u64 = 0,
    /// The RAM default holds every routed expert resident (a 192 or 256 GB Mac).
    resident: bool = false,
};

/// Resolve the streaming budget with strict precedence:
/// explicit CLI flag (`--memory-budget-gb` or `--ssd-budget-gb`) overrides any model-settings entry
/// (switching modes cleanly), then model-settings (`memory_budget_gb` or `ssd_budget_gb`), else none (RAM default).
pub fn resolveBudget(
    memory_flag_tenths: u32,
    ssd_flag_bytes: u64,
    memory_setting_tenths: u32,
    ssd_setting_gb: u32,
    streaming: bool,
) SsdBudgetChoice {
    const any_setting = memory_setting_tenths > 0 or ssd_setting_gb > 0;
    if (!streaming) return .{ .bytes = 0, .origin = .none, .setting_ignored = any_setting };
    if (memory_flag_tenths > 0) return .{
        .bytes = bills.memoryBudgetTenthsToBytes(memory_flag_tenths),
        .origin = .flag,
        .setting_ignored = false,
        .mode = .total_memory,
        .tenths = memory_flag_tenths,
    };
    if (ssd_flag_bytes > 0) return .{
        .bytes = ssd_flag_bytes,
        .origin = .flag,
        .setting_ignored = false,
        .mode = .weights_only,
    };
    if (memory_setting_tenths > 0) return .{
        .bytes = bills.memoryBudgetTenthsToBytes(memory_setting_tenths),
        .origin = .model_settings,
        .setting_ignored = false,
        .mode = .total_memory,
        .tenths = memory_setting_tenths,
    };
    if (ssd_setting_gb > 0) return .{
        .bytes = @as(u64, ssd_setting_gb) << 30,
        .origin = .model_settings,
        .setting_ignored = false,
        .mode = .weights_only,
    };
    return .{ .bytes = 0, .origin = .none, .setting_ignored = false };
}

/// The launch flag wins over the per-model setting; a non-streaming model ignores the
/// setting (warned once). 0 bytes with origin `none` leaves the RAM default to the load.
pub fn resolveSsdBudget(flag_bytes: u64, setting_gb: u32, streaming: bool) SsdBudgetChoice {
    return resolveBudget(0, flag_bytes, 0, setting_gb, streaming);
}

/// The Macs a load picks its own `--ssd-budget-gb` on, by physical RAM.
pub const RamTier = enum {
    gb48,
    gb64,
    gb96,
    gb128,
    gb192,
    gb256,

    fn gib(self: RamTier) u64 {
        return switch (self) {
            .gb48 => 48,
            .gb64 => 64,
            .gb96 => 96,
            .gb128 => 128,
            .gb192 => 192,
            .gb256 => 256,
        };
    }

    /// Whether the tier wants the pack's whole resident need as its default: a Mac that can hold the pack loads it
    /// resident, one that cannot streams at the largest budget its limits and preflight admit.
    fn wantsResident(self: RamTier) bool {
        return switch (self) {
            .gb48, .gb64, .gb192, .gb256 => true,
            .gb96, .gb128 => false,
        };
    }
};

/// The tier `ram_bytes` belongs to, within 3% of its nominal size, or null.
pub fn ramTier(ram_bytes: u64) ?RamTier {
    for (std.enums.values(RamTier)) |tier| {
        const nominal = tier.gib() << 30;
        if (ram_bytes *| 100 >= nominal * 97 and ram_bytes <= nominal * 103 / 100) return tier;
    }
    return null;
}

/// The tier a load with no flag and no setting takes its default budget from: a model that asks for one, on a tiered Mac.
pub fn ramDefaultTierFor(config: *const ModelConfig) ?RamTier {
    if (!config.serve_defaults.ram_budget) return null;
    return ramTier(status.getTotalMemBytes());
}

/// What bounds a default budget: the residency limit and the user-wire cap, each with the bytes kept unplanned under it.
pub const BudgetLimits = struct {
    /// `iogpu.wired_limit_mb` in bytes; 0 = unset, the macOS default.
    wired_limit: u64 = 0,
    ceiling: u64,
    ceiling_name: []const u8,
    margin: u64,
    user_wire: u64,
    user_wire_name: []const u8,
    user_wire_margin: u64,
    /// What the planner's need at the default must fit (`ramDefaultBudget`): the free RAM for a preflight's need, 0 for a
    /// `LoadPlanner`'s, which is 0 where every check admits; null = unread.
    free: ?u64 = null,
    /// What a step-down by `free` is said to fit (`RamDefault.bound_by`).
    free_name: []const u8 = "free RAM",
};

/// A 128 GB Mac takes the larger default only with the wired limit raised to at least this (`iogpu.wired_limit_mb`).
const wired_limit_for_108: u64 = 120_000 << 20;

pub const RamDefault = struct {
    wired_limit_mb: u64 = 0,
    bytes: u64,
    resident: bool,
    /// What the tier asked for, 0 when the pack cannot load resident on a resident tier.
    wanted_bytes: u64,
    /// The limit that stepped the budget down, empty when nothing did.
    bound_by: []const u8,
};

/// PURE: the budget a load takes with no flag and no setting. A 96 GB Mac streams at 80 GiB and a 128 GB Mac at
/// 96, or 108 once `iogpu.wired_limit_mb` is at least 120000;
/// 48, 64, 192 and 256 GB Macs load fully resident (`resident_need`, the planner's bytes for it, 0 = the pack cannot)
/// where the limits and the preflight hold it, else at the largest streamed budget they do.
/// A budget the limits cannot hold beside `beside` (the 1M request bill and the image encode) steps down to the
/// largest whole-GiB streamed budget they do, and one whose load needs more than `limits.free` (`preflight.needAt`,
/// the load preflight's need) to the largest the preflight admits; none admitted leaves the preflight to refuse it.
pub fn ramDefaultBudget(tier: RamTier, resident_need: u64, beside: u64, limits: BudgetLimits, preflight: anytype) RamDefault {
    const d = limitsDefault(tier, resident_need, beside, limits);
    const free = limits.free orelse return d;
    if (d.bytes == 0) return d;
    const active = if (comptime @hasDecl(@TypeOf(preflight), "prepared")) preflight.prepared() else preflight;
    const need = active.needAt(d.bytes) orelse return d;
    if (need <= free) return d;
    const fits = bills.streamedBudgetThatFits(d.bytes, free, active);
    if (fits == 0) return d;
    return .{ .bytes = fits << 30, .resident = false, .wanted_bytes = if (d.wanted_bytes > 0) d.wanted_bytes else d.bytes, .bound_by = limits.free_name };
}

/// The default a load takes: the limits' default, stepped down to the largest budget every check the load runs admits
/// on `readings` (`LoadPlannerOf(plan)`); none admitted leaves it to the load, whose refusal names the budget that fits.
pub fn ramDefaultAtLoad(tier: RamTier, resident_need: u64, beside: u64, limits: BudgetLimits, plan: anytype, readings: bills_machine.FitReadings) RamDefault {
    var at = limits;
    at.free = 0;
    at.free_name = "the memory free at the load";
    return ramDefaultBudget(tier, resident_need, beside, at, LoadPlannerOf(@TypeOf(plan)){ .plan = plan, .readings = readings });
}

fn limitsDefault(tier: RamTier, resident_need: u64, beside: u64, limits: BudgetLimits) RamDefault {
    const GiB: u64 = 1 << 30;
    const wanted: u64 = switch (tier) {
        .gb96 => 80 * GiB,
        .gb128 => if (limits.wired_limit >= wired_limit_for_108) 108 * GiB else 96 * GiB,
        .gb48, .gb64, .gb192, .gb256 => resident_need,
    };
    const by_ceiling = limits.ceiling -| limits.margin -| beside;
    const by_wire = if (limits.user_wire > 0) limits.user_wire -| limits.user_wire_margin -| beside else std.math.maxInt(u64);
    const room = @min(by_ceiling, by_wire);
    if (wanted > 0 and wanted <= room)
        return .{
            .bytes = wanted,
            .resident = tier.wantsResident(),
            .wanted_bytes = wanted,
            .bound_by = "",
            .wired_limit_mb = if (tier == .gb128 and wanted == 108 * GiB) limits.wired_limit >> 20 else 0,
        };
    return .{
        .bytes = room / GiB * GiB,
        .resident = false,
        .wanted_bytes = wanted,
        .bound_by = if (wanted == 0) "" else if (by_wire < by_ceiling) limits.user_wire_name else limits.ceiling_name,
    };
}

/// The load line naming the arm and where the budget came from.
pub fn budgetOriginLine(buf: []u8, choice: SsdBudgetChoice, resident: bool) []const u8 {
    if (choice.mode == .total_memory) {
        var tbuf: [16]u8 = undefined;
        const ts = bills_refusal.formatTenthsGb(&tbuf, choice.tenths);
        return (switch (choice.origin) {
            .flag => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB (--memory-budget-gb)", .{ts}),
            .model_settings => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB (model-settings.json)", .{ts}),
            .ram_default, .none => std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB", .{ts}),
        }) catch "[expert-stream] memory budget";
    }
    const gib = choice.bytes >> 30;
    return (switch (choice.origin) {
        .flag => std.fmt.bufPrint(buf, "[expert-stream] ssd budget {d} GiB (--ssd-budget-gb)", .{gib}),
        .model_settings => std.fmt.bufPrint(buf, "[expert-stream] ssd budget {d} GiB (model-settings.json)", .{gib}),
        .ram_default => if (resident)
            std.fmt.bufPrint(buf, "[expert-stream] ssd budget: resident (RAM default)", .{})
        else if (choice.wired_limit_mb > 0)
            std.fmt.bufPrint(buf, "[expert-stream] ssd budget: streamed {d} GB (RAM default, iogpu.wired_limit_mb {d})", .{ gib, choice.wired_limit_mb })
        else
            std.fmt.bufPrint(buf, "[expert-stream] ssd budget: streamed {d} GB (RAM default)", .{gib}),
        .none => std.fmt.bufPrint(buf, "[expert-stream] ssd budget {d} GiB", .{gib}),
    }) catch "[expert-stream] ssd budget";
}

/// Why a step-down happened, naming the default, what was chosen and the limit that bound it.
fn stepDownLine(buf: []u8, d: RamDefault) []const u8 {
    return std.fmt.bufPrint(buf, "[expert-stream] default ssd budget {d} GiB does not fit {s}; using {d} GiB streamed", .{
        d.wanted_bytes >> 30,
        d.bound_by,
        d.bytes >> 30,
    }) catch "[expert-stream] default ssd budget stepped down";
}

/// The refusal for a load that needs a budget and has no default: names the flag, the setting and the two tiers' defaults.
pub const budget_required_message = "This checkpoint streams its experts from SSD and needs --memory-budget-gb <n[.d]> or \"memory_budget_gb\" in model-settings.json; with neither, a 48, 64, 192 or 256 GB Mac loads the pack fully resident where its memory holds it and else takes the largest budget that fits, a 96 GB Mac takes 80, and a 128 GB Mac 96 (108 with iogpu.wired_limit_mb at 120000 or more); a Mac of another memory size has no default.";

/// Zero-syscall RAM-default resolution operating purely on a precomputed `StreamingGeometry`.
pub fn ramDefaultFromGeometry(
    io: std.Io,
    config: *const ModelConfig,
    geom: ?*const StreamingGeometry,
    tier: RamTier,
    load_vision: bool,
    assistant_bytes: u64,
    settle: ?*bills_machine.SettleBudget,
) RamDefault {
    return ramDefaultFromGeometryWithCedable(io, config, geom, tier, load_vision, assistant_bytes, settle, 0);
}

pub fn ramDefaultFromGeometryWithCedable(
    io: std.Io,
    config: *const ModelConfig,
    geom: ?*const StreamingGeometry,
    tier: RamTier,
    load_vision: bool,
    assistant_bytes: u64,
    settle: ?*bills_machine.SettleBudget,
    cedable_bytes: u64,
) RamDefault {
    // A streamed plan's requirement does not read `mtp_on`.
    const plan = PreparedBudgetPlanner{
        .config = config,
        .geom = if (geom) |g| g.* else null,
        .vision = load_vision,
        .assistant = assistant_bytes,
        .beside = 0,
        .mtp_on = false,
    };
    const limits = bills_machine.defaultBudgetLimitsFor(bills.ledgerArch(config));
    var resident_need: u64 = 0;
    var beside: u64 = 0;
    const unbound = blk: {
        const unbounded: u64 = 1 << 50;
        const probe = if (geom) |g| planFromGeometry(g, config, unbounded, load_vision, assistant_bytes, false) catch null else null;
        var encode: u64 = 0;
        if (probe) |p| {
            encode = if (p.vision.on) p.vision.encode_bytes else 0;
            if (p.resolved.ledger) |led| if (led.resident) {
                resident_need = led.trunk_bytes +| led.mtp_bytes +| led.vision_bytes +| led.pool_bytes +| led.cache_bytes;
            };
        }
        beside = bills.defaultRequestBill(config) +| encode;
        break :blk ramDefaultBudget(tier, resident_need, beside, limits, plan);
    };
    const budget = settle orelse return unbound;
    var reader = PreflightReader{ .io = io, .config = config, .cedable_bytes = cedable_bytes };
    const first = reader.read();
    const needed = plan.needAt(unbound.bytes) orelse 0;
    if (first) |f| if (f < needed and reader.freeRamBinds()) log.info("[expert-stream] {d:.2} GB available of {d:.2} GB needed at the default ssd budget; waiting while memory is still being released\n", .{
        @as(f64, @floatFromInt(f)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(needed)) / (1024.0 * 1024.0 * 1024.0),
    });
    const settled = bills_machine.settleAvailableBytes(first, needed, budget, &reader);
    var give_up_buf: [320]u8 = undefined;
    const gave_up = settled.giveUpLine(&give_up_buf);
    if (gave_up.len > 0) log.info("[expert-stream] {s}\n", .{gave_up});
    return ramDefaultAtLoad(tier, resident_need, beside, limits, plan, reader.readings);
}

/// The budget a DeepSeek load takes from its Mac's RAM tier. The planner is asked what holding every routed expert
/// resident needs (a budget no pack exhausts), and the limits then decide whether that, or a streamed budget, fits.
/// A `settle` budget (the load's `bills_machine.SettleBudget`) steps it down to what every check the load runs admits on the
/// readings at the load, once memory still being released has come back, and charges the wait to that budget; none
/// (the registry gate, before its evictions) bills the default without them (never less). It calls no MLX.
pub fn ramDefaultFor(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, tier: RamTier, load_vision: bool, assistant_bytes: u64, settle: ?*bills_machine.SettleBudget) RamDefault {
    const geom_opt: ?StreamingGeometry = blk: {
        const span = load_clock.beginCatalog();
        defer span.end();
        break :blk computeStreamingGeometryForDir(io, allocator, model_dir, config) catch null;
    };
    return ramDefaultFromGeometry(io, config, if (geom_opt) |*g| g else null, tier, load_vision, assistant_bytes, settle);
}

/// The load preflight's readings, polled by `bills_machine.settleAvailableBytes` while memory still being released comes back:
/// each read takes `bills_machine.FitReadings.nowFor` (using 0 GiB default wired margin for static-bill loads) and the bound the
/// preflight compares its need with.
const PreflightReader = struct {
    io: std.Io,
    config: *const ModelConfig,
    /// Bytes ready ledger donors can cede above their seal floors (projected into readings before actual cede).
    cedable_bytes: u64 = 0,
    /// The readings last taken, which a refusal and the budgets it names are priced on, and their bounds.
    readings: bills_machine.FitReadings = .{},
    last: ?bills_machine.SushiAvailable = null,

    pub fn read(r: *PreflightReader) ?u64 {
        const readings = bills_machine.FitReadings.nowForWithCedable(bills.ledgerArch(r.config), r.cedable_bytes);
        const got = readings.preflightAvailable();
        // An unread figure keeps the last one read, which the wait returns and a refusal is priced on.
        if (got.bytes == null and r.last != null) return null;
        r.readings = readings;
        r.last = got;
        return got.bytes;
    }
    pub fn sleep(r: *PreflightReader, ms: u64) void {
        std.Io.sleep(r.io, .fromMilliseconds(@intCast(ms)), .real) catch {};
    }
    pub fn freeRamBinds(r: *PreflightReader) bool {
        return r.last.?.bound() == .free_ram;
    }
    pub fn shutdownAsked(_: *PreflightReader) bool {
        return server_state.shutdown_requested.load(.acquire);
    }
};

/// The refusal of a streamed load with no flag, no setting and no RAM tier to take a default from.
pub fn requireBudgetSource(choice: SsdBudgetChoice, tier: ?RamTier) error{ExpertStreamingRequired}!void {
    if (choice.bytes == 0 and tier == null) {
        log.err("{s}\n", .{budget_required_message});
        return error.ExpertStreamingRequired;
    }
}

/// Zero-syscall variant of `withRamDefault` operating on a precomputed `StreamingGeometry`.
pub fn withRamDefaultFromGeometry(io: std.Io, config: *const ModelConfig, geom: ?*const StreamingGeometry, choice: SsdBudgetChoice, tier: ?RamTier, load_vision: bool, assistant_bytes: u64, settle: *bills_machine.SettleBudget) error{ExpertStreamingRequired}!SsdBudgetChoice {
    return withRamDefaultFromGeometryWithCedable(io, config, geom, choice, tier, load_vision, assistant_bytes, settle, 0);
}

pub fn withRamDefaultFromGeometryWithCedable(io: std.Io, config: *const ModelConfig, geom: ?*const StreamingGeometry, choice: SsdBudgetChoice, tier: ?RamTier, load_vision: bool, assistant_bytes: u64, settle: *bills_machine.SettleBudget, cedable_bytes: u64) error{ExpertStreamingRequired}!SsdBudgetChoice {
    try requireBudgetSource(choice, tier);
    if (choice.bytes > 0) return choice;
    const d = ramDefaultFromGeometryWithCedable(io, config, geom, tier.?, load_vision, assistant_bytes, settle, cedable_bytes);
    var buf: [256]u8 = undefined;
    if (d.bound_by.len > 0) log.warn("{s}\n", .{stepDownLine(&buf, d)});
    return .{ .bytes = d.bytes, .origin = .ram_default, .setting_ignored = false, .wired_limit_mb = d.wired_limit_mb, .resident = d.resident };
}

/// The one place a streamed load with no flag and no setting takes its budget: every load path that takes `--ssd-budget-gb`
/// (serve, `kld`) resolves it here, so a box whose tier defaults to fully resident loads resident on each.
pub fn withRamDefault(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, choice: SsdBudgetChoice, tier: ?RamTier, load_vision: bool, assistant_bytes: u64, settle: *bills_machine.SettleBudget) error{ExpertStreamingRequired}!SsdBudgetChoice {
    try requireBudgetSource(choice, tier);
    if (choice.bytes > 0) return choice;
    const d = ramDefaultFor(io, allocator, config, model_dir, tier.?, load_vision, assistant_bytes, settle);
    var buf: [256]u8 = undefined;
    if (d.bound_by.len > 0) log.warn("{s}\n", .{stepDownLine(&buf, d)});
    return .{ .bytes = d.bytes, .origin = .ram_default, .setting_ignored = false, .wired_limit_mb = d.wired_limit_mb, .resident = d.resident };
}

/// Plan 05 Phase D: pre-loaded CPU state bundle. Built by the conn thread
/// (CPU only — file I/O + parse, no mlx) ahead of posting a LoadRequest.
/// Ownership transfers to the entry on successful load; on failure the
/// conn thread frees via `freeCpuState`.
pub const CpuState = struct {
    config: *ModelConfig,
    tok: *Tokenizer,
    chat_config: *ChatConfig,
};

/// Phase D: parse config.json, tokenizer, and chat config from `model_dir`
/// into heap pointers ready to hand off to `LoadRequest`. Mirrors the
/// pre-load that main.zig does for the startup model in serve mode.
///
/// Errdefer pattern: for each `try ... else error`, the `deinit` errdefer
/// is registered AFTER the successful init so a downstream failure doesn't
/// call deinit on uninitialized memory. `ModelConfig.deinit` frees the config's
/// one owned field; `allocator.destroy` alone would leak it.
pub fn preloadCpuState(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !CpuState {
    // An unsupported file format is refused by name before any config.json
    // read (such a dir has none).
    if (model_discovery.isGgufModelPath(io, model_dir)) return error.ModelFormatUnsupported;

    const config = try allocator.create(ModelConfig);
    errdefer allocator.destroy(config);
    config.* = try model_mod.parseConfig(io, allocator, model_dir);
    errdefer config.deinit(allocator);

    const tok = try allocator.create(Tokenizer);
    errdefer allocator.destroy(tok);
    tok.* = try tokenizer_mod.loadTokenizer(io, allocator, model_dir);
    errdefer tok.deinit();

    const cc = try allocator.create(ChatConfig);
    errdefer allocator.destroy(cc);
    cc.* = try chat_mod.loadChatConfig(io, allocator, model_dir, config.model_type);
    errdefer cc.deinit();

    // Same EOS-resolution as main.zig — merge the tokenizer's chat-terminator
    // EOS into the stop set ALWAYS, even when config.json already specified an
    // eos_token_id. Some checkpoints (e.g. Qwen2.5-Coder-7B) set config.json
    // eos_token_id to <|endoftext|> but end chat turns with <|im_end|>; gating
    // on `num_eos_tokens == 0` left <|im_end|> out of the stop set and it leaked
    // into output. Additive + dedup-guarded: only ever ADDS a declared stop.
    if (cc.eos_token) |eos_str| {
        if (tok.special_tokens.get(eos_str)) |eos_id| {
            if (!config.isEosToken(eos_id)) config.addEosToken(eos_id);
        }
    }
    if (tok.special_tokens.get("<|endoftext|>")) |eot_id| {
        if (!config.isEosToken(eot_id)) config.addEosToken(eot_id);
    }
    if (tok.special_tokens.get("<pad>")) |pad_id| {
        if (pad_id > 0 and !config.isEosToken(pad_id)) {
            config.addEosToken(pad_id);
        }
    }

    return .{ .config = config, .tok = tok, .chat_config = cc };
}

pub const StreamingPlan = struct {
    layout: expert_stream_mod.quant.Layout,
    /// `vision` is the tower only when the load keeps it.
    split: model_mod.ResidentSplit,
    resolved: ExpertCacheResolution,
    cache: expert_stream_mod.CachePlan,
    vision: VisionCost,
};

/// What the pack's tower costs a streamed load: its weights in the budget, its largest image
/// encode beside it. Slot counts come from the ssd-budget ledger: `slots_without` 0 = no
/// ledger, `slots_with` null = the budget cannot hold the tower.
pub const VisionCost = struct {
    on: bool = false,
    tower_bytes: u64 = 0,
    encode_bytes: u64 = 0,
    slots_without: u16 = 0,
    slots_with: ?u16 = null,
};

/// The stored-state layout the SSD namespace is keyed by: the loaded arch's own key, else the config's tag.
fn diskLayoutKey(allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, xfm: ?*trunk.Trunk) !?[]u8 {
    if (xfm) |x| if (try prefix_arch.diskLayoutKey(allocator, config, model_dir, x)) |key| return key;
    return if (config.cacheLayoutNamespace()) |tag| try allocator.dupe(u8, tag) else null;
}

/// Disk-inspected streaming metadata of a pack, built once so any number of budget candidates can be evaluated in memory.
pub const StreamingPack = struct {
    streamed: ModelConfig,
    split: model_mod.ResidentSplit,
    per_expert: u64,
};

/// Budget-invariant streaming geometry computed ONCE from a `CheckpointCatalog` so every
/// `planFromGeometry`, `packFromGeometry`, `solveMemoryBudgetForPack`, `memoryBudgetThatFits`,
/// `bills.streamedBudgetThatFits`, and `bills_refusal.smallestBudgetGb` step is pure O(1) in-memory
/// arithmetic with zero syscalls and zero allocations.
pub const StreamingGeometry = struct {
    layout: expert_stream_mod.quant.Layout,
    raw_split: model_mod.ResidentSplit,
    bill: expert_stream_mod.ExpertBill,
};

/// Computes `StreamingGeometry` once from an already-opened `CheckpointCatalog` (zero shard FDs opened).
pub fn computeStreamingGeometry(
    io: std.Io,
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
) !StreamingGeometry {
    const scope = catalog.enter();
    defer scope.end();
    var geometry = config.expertGeometry();
    if (config.drop_expert != 0 and !admission.expertStream(config).drop_expert) return error.LaunchFlagUnsupported;
    var streamed = config.*;
    streamed.expert_layout = try expert_store_mod.streamingLayoutOfCatalog(catalog, config.model_type, geometry.layers, geometry.first_moe_layer);
    var drop: ?expert_usage.Drop = if (config.drop_expert == 0) null else expert_store_mod.loadDropFromCatalog(allocator, catalog, geometry, streamed.expert_layout, config.expertDropRequest()) catch |err| {
        log.err("{s}\n", .{expert_usage.describe(err)});
        return error.ExpertDropRefused;
    };
    defer if (drop) |*d| d.deinit();
    if (drop) |*d| geometry.drop = d;
    if (config.stream_mtp_head and !admission.streamedMtpHead(config, streamed.expert_layout)) {
        log.err("[expert-stream] {s}; drop --mtp\n", .{expert_stream_mod.MTP_UNSUPPORTED});
        return error.ExpertStreamingMtpUnsupported;
    }
    const raw_split = try model_mod.streamingResidentSplitFromCatalog(io, allocator, catalog, &streamed);
    const bill = expert_stream_mod.expertBillFromCatalog(allocator, catalog, geometry, streamed.expert_layout) catch |err| {
        if (err == error.DropEmptiesRateGroup) log.err("--drop-expert {d} would leave a rate group of some layer with no expert; use a smaller n\n", .{config.drop_expert});
        return err;
    };
    return .{
        .layout = streamed.expert_layout,
        .raw_split = raw_split,
        .bill = bill,
    };
}

/// Computes `StreamingGeometry` once for `model_dir`, reusing `CheckpointCatalog.currentFor(model_dir)` if active.
pub fn computeStreamingGeometryForDir(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    config: *const ModelConfig,
) !StreamingGeometry {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return computeStreamingGeometry(io, allocator, cat, config);
    }
    var cat = try CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{ .tolerate_bad_index = true });
    defer cat.deinit();
    return computeStreamingGeometry(io, allocator, &cat, config);
}

/// PURE O(1) in-memory construction of a `StreamingPack` from precomputed `StreamingGeometry` (zero syscalls).
pub fn packFromGeometry(
    geom: *const StreamingGeometry,
    config: *const ModelConfig,
    assistant_bytes: u64,
) StreamingPack {
    const geometry = config.expertGeometry();
    var streamed = config.*;
    streamed.expert_layout = geom.layout;
    var split = geom.raw_split;
    split.trunk +|= coarseHeadBytes(&streamed) +| fp8ExpertScratchBytes(geom.layout, geometry) +| assistant_bytes +|
        admission.residentExtra(&streamed);
    if (!config.has_vision) split.vision = 0;
    if (!config.stream_mtp_head) split.mtp = 0;
    streamed.expert_shape = geom.bill.shape;
    streamed.expert_shape.pool_bytes = config.expertPoolBytes();
    streamed.expert_shape.kept_bytes = if (config.expertKeepsScales()) geom.bill.shape.scale_bytes else 0;
    return .{ .streamed = streamed, .split = split, .per_expert = geom.bill.expert_bytes };
}

/// Inspect a streaming checkpoint's headers/spans once from an already-opened `CheckpointCatalog` (zero shard FDs).
pub fn inspectStreamingPackFromCatalog(
    io: std.Io,
    allocator: std.mem.Allocator,
    catalog: *const CheckpointCatalog,
    config: *const ModelConfig,
    assistant_bytes: u64,
) !StreamingPack {
    const geom = try computeStreamingGeometry(io, allocator, catalog, config);
    return packFromGeometry(&geom, config, assistant_bytes);
}

/// Inspect a streaming checkpoint's headers/spans once from disk (reuses active `CheckpointCatalog` when scoped).
pub fn inspectStreamingPack(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, assistant_bytes: u64) !StreamingPack {
    const span = load_clock.beginCatalog();
    defer span.end();
    const geom = try computeStreamingGeometryForDir(io, allocator, model_dir, config);
    return packFromGeometry(&geom, config, assistant_bytes);
}

/// PURE (zero disk I/O): build the `StreamingPlan` for `pack` at weights budget `budget_bytes`.
pub fn planFromPack(pack: *const StreamingPack, budget_bytes: u64, vision: bool) !StreamingPlan {
    var split = pack.split;
    const picked = try resolveStreamedVision(budget_bytes, &pack.streamed, split, pack.per_expert, vision);
    if (!picked.cost.on) split.vision = 0;
    // A budget of 0 (a RAM default the GPU memory limit left no room for) holds no expert cache.
    if (budget_bytes == 0) return error.SsdBudgetBelowResident;
    const cache = try expert_stream_mod.cachePlanBytesForGeometry(picked.resolved.cache_bytes, pack.streamed.expertGeometry(), pack.per_expert);
    return .{ .layout = pack.streamed.expert_layout, .split = split, .resolved = picked.resolved, .cache = cache, .vision = picked.cost };
}

/// PURE O(1) in-memory streaming plan from precomputed `StreamingGeometry` (zero syscalls, zero allocations).
pub fn planFromGeometry(
    geom: *const StreamingGeometry,
    config: *const ModelConfig,
    budget_bytes: u64,
    vision: bool,
    assistant_bytes: u64,
    log_errors: bool,
) !StreamingPlan {
    const pack = packFromGeometry(geom, config, assistant_bytes);
    return planFromPack(&pack, budget_bytes, vision) catch |err| {
        if (log_errors and err == error.SsdBudgetBelowVision) log.err("[vision] --ssd-budget-gb {d} cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer; raise the budget or pass --no-vision\n", .{
            budget_bytes >> 30,
            @as(f64, @floatFromInt(pack.split.vision)) / 1e9,
        });
        return err;
    };
}

/// The ONE streamed-load plan, read by the serving load, its registry gate and `kld`: the
/// on-disk layout, what stays resident, and the expert cache the budget leaves.
pub fn planExpertStreaming(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, budget_bytes: u64, vision: bool) !StreamingPlan {
    return planExpertStreamingWith(io, allocator, config, model_dir, budget_bytes, vision, 0);
}

/// `assistant_bytes` is a resident DFlash2 drafter: it comes out of the budget the expert cache is cut from.
pub fn planExpertStreamingWith(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, budget_bytes: u64, vision: bool, assistant_bytes: u64) !StreamingPlan {
    const span = load_clock.beginCatalog();
    defer span.end();
    const geom = try computeStreamingGeometryForDir(io, allocator, model_dir, config);
    return planFromGeometry(&geom, config, budget_bytes, vision, assistant_bytes, true);
}

/// Breakdown of a load planned under `--memory-budget-gb` (total RAM budget).
pub const TotalMemoryBreakdown = struct {
    /// Exact weights/cache/scratch budget `W` handed to `applyStreamingPlan` (`expert_ssd_budget_bytes`).
    weights_budget_bytes: u64,
    /// Resident weights (trunk + mtp + vision + beside drafter).
    resident_bytes: u64,
    /// Expert LRU cache bytes (or all routed experts when resident).
    cache_bytes: u64,
    /// Streaming scratch (workspace + selected + bounce + pool + kept scales).
    scratch_bytes: u64,
    /// Non-weight serving/KV/vision/warm overhead (`total_need_bytes -| weights_budget_bytes`).
    serving_bytes: u64,
    /// What a load on the ledger commits beside its weights that is known before it loads
    /// (`bills.ledgerBesideLoadBytes`); 0 off the ledger.
    cooler_bytes: u64 = 0,
    /// Exact binding load requirement: `@max(budget_need, @max(fit_need, preflight_need))` and `cooler_bytes`.
    total_need_bytes: u64,
    budget_need_bytes: u64,
    fit_need_bytes: u64,
    preflight_need_bytes: u64,
    slots_per_layer: u16,
    resident: bool,
};

pub const TotalMemoryEval = struct {
    plan: StreamingPlan,
    config: ModelConfig,
    resident: u64,
    breakdown: TotalMemoryBreakdown,
};

pub const TotalMemorySolve = union(enum) {
    fits: TotalMemoryEval,
    too_small: struct {
        /// True when text-only (`--no-vision`) fits `total_budget_bytes`, so the vision tower pushed it over.
        below_vision: bool,
        floor: TotalMemoryBreakdown,
        min_tenths: u32,
    },
};

/// PURE: evaluate a candidate weights budget `W` against all three load checks (budget check, fit check without active,
/// and preflight check). Returns null if `W` cannot plan the minimum expert cache / tower.
pub fn evaluateWeightsBudget(
    pack: *const StreamingPack,
    weights_budget_bytes: u64,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
) ?TotalMemoryEval {
    const plan = planFromPack(pack, weights_budget_bytes, vision) catch return null;
    const led = plan.resolved.ledger orelse return null;
    var planned = pack.streamed;
    applyStreamingPlan(&planned, plan, weights_budget_bytes);
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    const weights = resident +| beside_drafter;
    const budget_need = weights_budget_bytes +| bills.expertStreamingBesideBudgetBytes(&planned);
    const fit_need = bills.expertStreamingFitNeed(&planned, 0, resident);
    const preflight_need = loadRequirementBytes(&planned, weights, mtp_on, 0);
    const cooler = bills.ledgerBesideLoadBytes(&planned);
    const total_need = @max(budget_need, @max(fit_need, preflight_need)) +| cooler;
    const scratch = led.workspace_bytes +| led.selected_bytes +| led.bounce_bytes +| led.pool_bytes +| led.kept_bytes;
    return .{
        .plan = plan,
        .config = planned,
        .resident = resident,
        .breakdown = .{
            .weights_budget_bytes = weights_budget_bytes,
            .resident_bytes = weights,
            .cache_bytes = led.cache_bytes,
            .scratch_bytes = scratch,
            .serving_bytes = total_need -| weights_budget_bytes,
            .cooler_bytes = cooler,
            .total_need_bytes = total_need,
            .budget_need_bytes = budget_need,
            .fit_need_bytes = fit_need,
            .preflight_need_bytes = preflight_need,
            .slots_per_layer = plan.cache.slots_per_layer,
            .resident = led.resident,
        },
    };
}

/// PURE: given total RAM budget `total_budget_bytes` (`--memory-budget-gb`), find the largest whole-slot weights
/// budget `W <= total_budget_bytes` whose full load requirement (budget check, fit check without active, AND preflight
/// check) is `<= total_budget_bytes`. Stops at the exact resident cap when all experts + serving fit.
pub fn solveMemoryBudgetForPack(
    pack: *const StreamingPack,
    total_budget_bytes: u64,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
) !TotalMemorySolve {
    const layers: u16 = @intCast(pack.streamed.expertLayerCount());
    const experts: u16 = @intCast(pack.streamed.keptExperts());
    const top_k: u16 = @intCast(pack.streamed.num_experts_per_tok);
    const per_expert: u64 = pack.per_expert;
    if (layers == 0 or experts == 0 or top_k == 0 or per_expert == 0) return error.InvalidExpertGeometry;
    const shape = expert_stream_mod.servedShape(pack.streamed.expertGeometry(), pack.streamed.expert_shape);
    const vision_bytes: u64 = if (vision) pack.split.vision else 0;
    const mtp_bytes: u64 = if (pack.streamed.stream_mtp_head) pack.split.mtp else 0;
    const trunk_bytes: u64 = pack.split.trunk;

    // 1. Resident cap: if all routed experts fit resident beside trunk/mtp/vision/pool + serving inside B,
    // stop at the exact resident weights need so no workspace/bounce is billed and leftover room goes to context.
    // When `ctx_size` is unpinned (`expertStreamingPinnedContext == 0`), `evaluateWeightsBudget` prices the resident
    // arm at model bill + one request at the narrowest chunk, preferring resident-at-smaller-context over streamed;
    // when pinned (`--ctx-size` / `ctx_size` / `pinned_context`), full-context pricing is kept so D89 is honored.
    const resident_beside = trunk_bytes +| mtp_bytes +| vision_bytes +| shape.pool_bytes;
    const w_resident: ?u64 = if (shape.all_bytes > 0) resident_beside +| shape.all_bytes else null;
    const res_eval: ?TotalMemoryEval = if (w_resident) |wr|
        evaluateWeightsBudget(pack, wr, vision, beside_drafter, mtp_on)
    else
        null;
    if (res_eval) |re| {
        if (re.breakdown.total_need_bytes <= total_budget_bytes) {
            return .{ .fits = re };
        }
    }

    // 2. Streamed slot ladder: W(s) = fixed + s * per_slot for s in [min_slots .. max_slots].
    const workspace_bytes = try expert_stream_mod.workspaceBytes(experts, per_expert, shape);
    const selected_bytes = @as(u64, @min(top_k, experts)) *| per_expert;
    const fixed = trunk_bytes +| mtp_bytes +| vision_bytes +| workspace_bytes +| selected_bytes +| expert_stream_mod.BOUNCE_BYTES +| shape.pool_bytes +| shape.kept_bytes;
    const per_slot = @as(u64, layers) *| per_expert;
    const min_slots: u64 = @max(@as(u64, 2), std.math.divCeil(u64, shape.layer_floor_bytes, per_expert) catch unreachable);
    var max_slots: u64 = experts;
    var has_streamed_floor = min_slots <= max_slots;
    if (w_resident) |wr| {
        if (fixed >= wr) {
            has_streamed_floor = false;
        } else {
            const under_res = (wr - 1 - fixed) / per_slot;
            max_slots = @min(max_slots, under_res);
            has_streamed_floor = min_slots <= max_slots;
        }
    }

    const floor_eval: ?TotalMemoryEval = if (has_streamed_floor)
        evaluateWeightsBudget(pack, fixed +| min_slots *| per_slot, vision, beside_drafter, mtp_on)
    else
        null;

    if (floor_eval) |fe| {
        if (fe.breakdown.total_need_bytes <= total_budget_bytes) {
            var lo: u64 = min_slots;
            var hi: u64 = max_slots;
            var best = fe;
            if (hi > lo) {
                if (evaluateWeightsBudget(pack, fixed +| hi *| per_slot, vision, beside_drafter, mtp_on)) |top_eval| {
                    if (top_eval.breakdown.total_need_bytes <= total_budget_bytes) {
                        return .{ .fits = top_eval };
                    }
                }
                while (hi - lo > 1) {
                    const mid = lo + (hi - lo) / 2;
                    if (evaluateWeightsBudget(pack, fixed +| mid *| per_slot, vision, beside_drafter, mtp_on)) |mid_eval| {
                        if (mid_eval.breakdown.total_need_bytes <= total_budget_bytes) {
                            lo = mid;
                            best = mid_eval;
                            continue;
                        }
                    }
                    hi = mid;
                }
            }
            return .{ .fits = best };
        }
    }

    // 3. Even the minimum viable plan exceeds B: pick the smallest total need between streamed floor and resident cap.
    const min_eval: TotalMemoryEval = blk: {
        if (floor_eval) |fe| {
            if (res_eval) |re| {
                break :blk if (re.breakdown.total_need_bytes < fe.breakdown.total_need_bytes) re else fe;
            }
            break :blk fe;
        }
        break :blk res_eval orelse return error.SsdBudgetBelowResident;
    };
    const min_tenths = bills.bytesToMemoryBudgetTenthsCeil(min_eval.breakdown.total_need_bytes);
    const below_vision = if (vision and pack.split.vision > 0) blk: {
        const text_only = solveMemoryBudgetForPack(pack, total_budget_bytes, false, beside_drafter, mtp_on) catch break :blk false;
        break :blk text_only == .fits;
    } else false;
    return .{ .too_small = .{
        .below_vision = below_vision,
        .floor = min_eval.breakdown,
        .min_tenths = min_tenths,
    } };
}

pub const StreamedGateSolve = union(enum) {
    gate_bytes: u64,
    too_small: @FieldType(TotalMemorySolve, "too_small"),
};

/// PURE: Stage-1 registry eviction estimate for a streamed cold load (`pack` already includes `assistant_bytes`).
/// Under `.total_memory` returns `solveMemoryBudgetForPack`'s `ev.breakdown.total_need_bytes` directly (keeping
/// `ev.config` and `cooler_bytes = bills.ledgerBesideLoadBytes(&ev.config)`). Under `.weights_only` / RAM-default
/// applies `plan` onto a planned `ModelConfig` copy and returns `loadRequirementBytes` + `bills.ledgerBesideLoadBytes`.
pub fn resolveStreamedColdLoadGate(
    pack: *const StreamingPack,
    mode: BudgetMode,
    budget_bytes: u64,
    load_vision: bool,
    mtp_on: bool,
    log_errors: bool,
) !StreamedGateSolve {
    if (mode == .total_memory) {
        return switch (try solveMemoryBudgetForPack(pack, budget_bytes, load_vision, 0, mtp_on)) {
            .too_small => |ts| .{ .too_small = ts },
            .fits => |ev| .{ .gate_bytes = ev.breakdown.total_need_bytes },
        };
    }
    const plan = planFromPack(pack, budget_bytes, load_vision) catch |err| {
        if (log_errors and err == error.SsdBudgetBelowVision) log.err("[vision] --ssd-budget-gb {d} cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer; raise the budget or pass --no-vision\n", .{
            budget_bytes >> 30,
            @as(f64, @floatFromInt(pack.split.vision)) / 1e9,
        });
        return err;
    };
    var planned = pack.streamed;
    applyStreamingPlan(&planned, plan, budget_bytes);
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    return .{ .gate_bytes = loadRequirementBytes(&planned, resident, mtp_on, 0) +| bills.ledgerBesideLoadBytes(&planned) };
}

/// PURE: returns true if a solved total-RAM plan passes all three live checks on `readings`, with room for what a load
/// on the ledger commits beside its weights (`cooler_bytes`).
fn totalMemoryPlanFitsReadings(eval: TotalMemoryEval, beside_drafter: u64, mtp_on: bool, readings: bills_machine.FitReadings) bool {
    if (bills.expertCacheRefusal(&eval.config, eval.resident, readings) != null) return false;
    const weights = eval.resident +| beside_drafter;
    const avail = readings.preflightAvailable().bytes;
    if (bills_machine.memInsufficientForLoad(weights, avail, loadRequirementBytes(&eval.config, weights, mtp_on, 0))) return false;
    // What a load on the ledger commits beside its weights stands under the same reading as its dearest check.
    const dearest = @max(eval.breakdown.budget_need_bytes, @max(eval.breakdown.fit_need_bytes, eval.breakdown.preflight_need_bytes));
    if (eval.breakdown.cooler_bytes > 0) if (avail) |a| if (dearest +| eval.breakdown.cooler_bytes > a) return false;
    return true;
}

/// PURE: largest `--memory-budget-gb` (in tenths of GiB) strictly below `upper_tenths` whose solved plan passes all
/// three checks on `readings`; 0 when none does. Pass `bills_refusal.memory_budget_max_tenths + 1` to include `512.0`.
pub fn memoryBudgetThatFits(
    upper_tenths: u32,
    pack: *const StreamingPack,
    vision: bool,
    beside_drafter: u64,
    mtp_on: bool,
    readings: bills_machine.FitReadings,
) u32 {
    if (upper_tenths <= 1) return 0;
    const cap_tenths: u32 = @min(upper_tenths - 1, bills_refusal.memory_budget_max_tenths);
    const probe = solveMemoryBudgetForPack(pack, 1, vision, beside_drafter, mtp_on) catch return 0;
    const min_tenths: u32 = switch (probe) {
        .fits => 1,
        .too_small => |ts| ts.min_tenths,
    };
    if (min_tenths == 0 or min_tenths > cap_tenths) return 0;
    const floor_solve = solveMemoryBudgetForPack(pack, bills.memoryBudgetTenthsToBytes(min_tenths), vision, beside_drafter, mtp_on) catch return 0;
    switch (floor_solve) {
        .too_small => return 0,
        .fits => |fe| if (!totalMemoryPlanFitsReadings(fe, beside_drafter, mtp_on, readings)) return 0,
    }
    if (cap_tenths > min_tenths) {
        const top_solve = solveMemoryBudgetForPack(pack, bills.memoryBudgetTenthsToBytes(cap_tenths), vision, beside_drafter, mtp_on) catch return min_tenths;
        if (top_solve == .fits and totalMemoryPlanFitsReadings(top_solve.fits, beside_drafter, mtp_on, readings)) return cap_tenths;
    }
    var lo: u32 = min_tenths;
    var hi: u32 = cap_tenths;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        const solved = solveMemoryBudgetForPack(pack, bills.memoryBudgetTenthsToBytes(mid), vision, beside_drafter, mtp_on) catch {
            hi = mid;
            continue;
        };
        if (solved == .fits and totalMemoryPlanFitsReadings(solved.fits, beside_drafter, mtp_on, readings)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/// Transparent boot line for `--memory-budget-gb` showing total budget -> weights/cache + serving/KV/arena breakdown.
pub fn memoryBudgetBreakdownLine(buf: []u8, asked_tenths: u32, plan: StreamingPlan, b: TotalMemoryBreakdown) []const u8 {
    const led = plan.resolved.ledger orelse return "[expert-stream] memory budget";
    var tbuf: [16]u8 = undefined;
    var kept_buf: [48]u8 = undefined;
    return std.fmt.bufPrint(buf, "[expert-stream] memory budget {s} GiB -> weights/cache {d:.2} GB (trunk {d:.2} GB, mtp {d:.2} GB, vision {d:.2} GB, workspace {d:.2} GB, selected {d:.2} GB, bounce {d:.2} GB, mlx pool {d:.2} GB{s}, expert cache {d:.2} GB = {d} slots/layer{s}) + serving/KV/arena {d:.2} GB = {d:.2} GB total", .{
        bills_refusal.formatTenthsGb(&tbuf, asked_tenths),
        @as(f64, @floatFromInt(b.weights_budget_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.trunk_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.mtp_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.vision_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.workspace_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.selected_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.bounce_bytes)) / 1e9,
        @as(f64, @floatFromInt(led.pool_bytes)) / 1e9,
        if (led.kept_bytes > 0) std.fmt.bufPrint(&kept_buf, ", kept scales {d:.2} GB", .{@as(f64, @floatFromInt(led.kept_bytes)) / 1e9}) catch "" else "",
        @as(f64, @floatFromInt(led.cache_bytes)) / 1e9,
        plan.cache.slots_per_layer,
        if (led.resident) ", every routed expert resident" else "",
        @as(f64, @floatFromInt(b.serving_bytes)) / 1e9,
        @as(f64, @floatFromInt(b.total_need_bytes)) / 1e9,
    }) catch "[expert-stream] memory budget";
}

/// Boot notice emitted when resident mode inside `--memory-budget-gb` trades down unpinned auto context
/// below the model's default context rather than demoting to expert streaming. Null when streamed, pinned,
/// or when the budget holds the full default context.
pub fn residentContextTradeDownLine(buf: []u8, asked_tenths: u32, budget_bytes: u64, ev: TotalMemoryEval) ?[]const u8 {
    if (!ev.breakdown.resident or bills.expertStreamingPinnedContext(&ev.config) > 0) return null;
    var tbuf: [16]u8 = undefined;
    const budget_s = bills_refusal.formatTenthsGb(&tbuf, asked_tenths);
    const default_ctx = bills.ledgerWindow(&ev.config);
    if (bills.ledgerArch(&ev.config)) {
        const min_chunk = bills.chunkBoundsOf(&ev.config).min;
        const terms = bills.ledgerTermsAt(&ev.config, bills.defaultKvBits(&ev.config), min_chunk) orelse return null;
        const room = budget_bytes -| ev.breakdown.weights_budget_bytes -| ev.breakdown.cooler_bytes;
        const est = @import("ledger.zig").contextFor(room, terms, default_ctx);
        if (est >= default_ctx) return null;
        return std.fmt.bufPrint(buf, "[expert-stream] keeping all routed experts resident inside --memory-budget-gb {s} GiB (trades down context from {d} default to ~{d} tokens; exact context fixed at seal)", .{ budget_s, default_ctx, est }) catch null;
    }
    const full_seq = @min(ev.config.contextCap(), @as(u64, 65_536));
    const kv_bits = bills.defaultKvBits(&ev.config);
    const full_kv = bills.sessionBytesPerToken(&ev.config, kv_bits) *| full_seq +| bills.slotRingBytes(&ev.config, kv_bits);
    if (ev.breakdown.weights_budget_bytes +| full_kv +| ev.config.expert_vision_encode_bytes <= budget_bytes) return null;
    return std.fmt.bufPrint(buf, "[expert-stream] keeping all routed experts resident inside --memory-budget-gb {s} GiB with reduced context headroom (vs {d} default)", .{ budget_s, default_ctx }) catch null;
}

/// Refusal text when `--memory-budget-gb` fits text-only but cannot hold the vision tower + encode reserve.
pub fn memoryBudgetVisionRefusal(buf: []u8, asked_tenths: u32, tower_bytes: u64, min_tenths: u32, source: bills_refusal.BudgetSource) []const u8 {
    var asked_buf: [16]u8 = undefined;
    var min_buf: [16]u8 = undefined;
    const asked_s = bills_refusal.formatTenthsGb(&asked_buf, asked_tenths);
    const min_s = bills_refusal.formatTenthsGbDecimal(&min_buf, min_tenths);
    const tower_gb = @as(f64, @floatFromInt(tower_bytes)) / 1e9;
    return (switch (source) {
        .flag => std.fmt.bufPrint(buf, "[vision] --memory-budget-gb {s} cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer and serving; raise to --memory-budget-gb {s} or pass --no-vision", .{ asked_s, tower_gb, min_s }),
        .setting, .ram_default => std.fmt.bufPrint(buf, "[vision] Memory budget (GiB) ({s}) cannot hold the vision tower ({d:.2} GB) beside two expert slots per layer and serving; raise memory_budget_gb (--memory-budget-gb) to {s} or pass --no-vision", .{ asked_s, tower_gb, min_s }),
    }) catch "[vision] --memory-budget-gb cannot hold the vision tower; raise the budget or pass --no-vision";
}

/// PURE: the expert cache with the pack's tower (`split.vision`) kept or left off, and what
/// keeping it costs. Asked for on a budget that cannot hold it, it is refused by name.
pub fn resolveStreamedVision(budget_bytes: u64, config: *const ModelConfig, split: model_mod.ResidentSplit, per_expert: u64, want: bool) !struct { resolved: ExpertCacheResolution, cost: VisionCost } {
    var text = split;
    text.vision = 0;
    const without = try resolveExpertCache(budget_bytes, config, text, config.stream_mtp_head, per_expert);
    if (split.vision == 0) return .{ .resolved = without, .cost = .{} };
    const with: ?ExpertCacheResolution = resolveExpertCache(budget_bytes, config, split, config.stream_mtp_head, per_expert) catch |err| switch (err) {
        error.SsdBudgetBelowResident => null,
        else => return err,
    };
    if (want and with == null) return error.SsdBudgetBelowVision;
    const cost = VisionCost{
        .on = want,
        .tower_bytes = split.vision,
        .encode_bytes = request_media.largestImageEncodeBytes(config),
        .slots_without = if (without.ledger) |l| l.slots_per_layer else 0,
        .slots_with = if (with) |w| (if (w.ledger) |l| l.slots_per_layer else null) else null,
    };
    return .{ .resolved = if (want) with.? else without, .cost = cost };
}

/// One `[vision]` line per load: its choice and source, and on a streamed load what the tower costs.
fn visionLoadLine(buf: []u8, choice: model_settings.VisionChoice, streamed: bool, cost: VisionCost) []const u8 {
    const tower = @as(f64, @floatFromInt(cost.tower_bytes)) / 1e9;
    const encode = @as(f64, @floatFromInt(cost.encode_bytes)) / 1e9;
    if (!streamed or (!choice.on and choice.source != .default))
        return std.fmt.bufPrint(buf, "[vision] {s} ({s})", .{ if (choice.on) "on" else "off", choice.sourceName() }) catch "[vision]";
    if (cost.tower_bytes == 0) return "[vision] off: this checkpoint ships no vision tower weights";
    const lost = cost.slots_without -| (cost.slots_with orelse 0);
    return (if (cost.on and cost.slots_without == 0)
        std.fmt.bufPrint(buf, "[vision] on ({s}): tower {d:.2} GB resident beside the expert cache; an image encode up to {d:.2} GB is billed per request", .{ choice.sourceName(), tower, encode })
    else if (cost.on)
        std.fmt.bufPrint(buf, "[vision] on ({s}): tower {d:.2} GB in the ssd budget (-{d} slots/layer); an image encode up to {d:.2} GB is billed per request", .{ choice.sourceName(), tower, lost, encode })
    else if (cost.slots_without == 0)
        std.fmt.bufPrint(buf, "[vision] off under expert streaming; pass --vision to load the tower (+{d:.2} GB resident)", .{tower})
    else if (cost.slots_with == null)
        std.fmt.bufPrint(buf, "[vision] off under expert streaming; pass --vision to load the tower (+{d:.2} GB: more than this ssd budget holds)", .{tower})
    else
        std.fmt.bufPrint(buf, "[vision] off under expert streaming; pass --vision to load the tower (+{d:.2} GB, -{d} slots/layer)", .{ tower, lost })) catch "[vision]";
}

/// The streamed preflight's need at another ssd budget, as this load's planner plans it (null: the planner refuses it).
fn smallerPackOf(model_dir: []const u8) bills_refusal.LoadMemoryRefusal.SmallerPack {
    const smaller = arch_packs.smallerPack(model_dir) orelse return .unknown;
    return if (smaller) .exists else .none;
}

/// A streamed load's fit check once its plan is applied (`bills.expertCacheFitForLoad`): its refusal, or null.
pub const FitResolver = *const fn (*const model_mod.ModelConfig, u64) ?bills.ExpertCacheRefusal;

/// The one planner every ssd budget a load refusal names comes from: `needAt` is 0 where every check a streamed load
/// runs, in its order (the budget against the GPU limit and the fit under the ceiling, then the preflight), admits the
/// budget's plan on `readings`, and past any figure where one refuses, so `streamedBudgetThatFits(budget, 0, ...)`
/// finds the largest the load admits.
pub const LoadPlanner = LoadPlannerOf(BudgetPlanner);

/// `Plan` gives the config a load at a budget applies and its resident bytes (`planAt`), and the `beside` and `mtp_on`
/// its preflight bills: `BudgetPlanner`, or a test's stand-in for a pack's planner.
pub fn LoadPlannerOf(comptime Plan: type) type {
    return struct {
        plan: Plan,
        readings: bills_machine.FitReadings,

        pub fn prepared(p: @This()) if (@hasDecl(Plan, "prepared")) LoadPlannerOf(@TypeOf(p.plan.prepared())) else @This() {
            if (comptime @hasDecl(Plan, "prepared")) {
                return .{ .plan = p.plan.prepared(), .readings = p.readings };
            }
            return p;
        }

        pub fn needAt(p: @This(), budget_bytes: u64) ?u64 {
            const at = p.plan.planAt(budget_bytes) orelse return null;
            const r = p.readings;
            if (bills.expertCacheRefusal(&at.config, at.resident, r) != null) return std.math.maxInt(u64);
            const weights = at.resident +| p.plan.beside;
            const avail = r.preflightAvailable().bytes;
            if (bills_machine.memInsufficientForLoad(weights, avail, loadRequirementBytes(&at.config, weights, p.plan.mtp_on, 0))) return std.math.maxInt(u64);
            return 0;
        }
    };
}

/// Zero-syscall refusal text over a precomputed `StreamingGeometry` (`bills_refusal.smallestBudgetGb` runs purely in memory).
pub fn ssdBudgetBelowRefusalFromGeometry(
    buf: []u8,
    config: *const ModelConfig,
    geom: ?*const StreamingGeometry,
    model_dir: []const u8,
    budget: SsdBudgetChoice,
    vision: bool,
    assistant: u64,
) []const u8 {
    const floor = bills_refusal.smallestBudgetGb(budget.bytes >> 30, PreparedPlanFloor{
        .config = config,
        .geom = if (geom) |g| g.* else null,
        .vision = vision,
        .assistant = assistant,
    });
    return bills_refusal.ssdBudgetBelowText(buf, budget.bytes >> 30, floor, switch (budget.origin) {
        .flag => .flag,
        .ram_default => .ram_default,
        .model_settings, .none => .setting,
    }, smallerPackOf(model_dir) == .exists);
}

/// What a budget's plan holds beside its expert cache, null when the plan refuses it (`bills_refusal.smallestBudgetGb`).
/// The refusal of a streamed load whose ssd budget holds less than its pack beside two cache slots per layer, naming
/// the smallest budget its planner makes; in `buf`. The load and its registry gate refuse in this one text.
pub fn ssdBudgetBelowRefusal(buf: []u8, io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, budget: SsdBudgetChoice, vision: bool, assistant: u64) []const u8 {
    const geom_opt: ?StreamingGeometry = computeStreamingGeometryForDir(io, allocator, model_dir, config) catch null;
    return ssdBudgetBelowRefusalFromGeometry(buf, config, if (geom_opt) |*g| g else null, model_dir, budget, vision, assistant);
}

const PreparedPlanFloor = struct {
    config: *const ModelConfig,
    geom: ?StreamingGeometry,
    vision: bool,
    assistant: u64,

    pub fn heldAt(p: PreparedPlanFloor, budget_bytes: u64) ?u64 {
        const g = p.geom orelse return null;
        const plan = planFromGeometry(&g, p.config, budget_bytes, p.vision, p.assistant, false) catch return null;
        const led = plan.resolved.ledger orelse return null;
        return led.trunk_bytes +| led.mtp_bytes +| led.vision_bytes +| led.workspace_bytes +| led.selected_bytes +| led.bounce_bytes +| led.pool_bytes +| led.kept_bytes;
    }
};

const PlanFloor = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    model_dir: []const u8,
    vision: bool,
    assistant: u64,
    geom: ?*const StreamingGeometry = null,

    pub fn prepared(p: PlanFloor) PreparedPlanFloor {
        const g: ?StreamingGeometry = if (p.geom) |ptr|
            ptr.*
        else
            computeStreamingGeometryForDir(p.io, p.allocator, p.model_dir, p.config) catch null;
        return .{ .config = p.config, .geom = g, .vision = p.vision, .assistant = p.assistant };
    }

    pub fn heldAt(p: PlanFloor, budget_bytes: u64) ?u64 {
        return p.prepared().heldAt(budget_bytes);
    }
};

pub const PlannedBudget = struct { config: ModelConfig, resident: u64 };

/// Zero-syscall O(1) budget planner holding precomputed `StreamingGeometry` by value.
pub const PreparedBudgetPlanner = struct {
    config: *const ModelConfig,
    geom: ?StreamingGeometry,
    vision: bool,
    assistant: u64,
    beside: u64,
    mtp_on: bool,

    pub fn planAt(p: PreparedBudgetPlanner, budget_bytes: u64) ?PlannedBudget {
        const g = p.geom orelse return null;
        const plan = planFromGeometry(&g, p.config, budget_bytes, p.vision, p.assistant, false) catch return null;
        var planned = p.config.*;
        applyStreamingPlan(&planned, plan, budget_bytes);
        return .{ .config = planned, .resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision };
    }

    pub fn needAt(p: PreparedBudgetPlanner, budget_bytes: u64) ?u64 {
        const at = p.planAt(budget_bytes) orelse return null;
        return loadRequirementBytes(&at.config, at.resident +| p.beside, p.mtp_on, 0);
    }
};

pub const BudgetPlanner = struct {
    io: std.Io,
    allocator: std.mem.Allocator,
    config: *const ModelConfig,
    model_dir: []const u8,
    vision: bool,
    assistant: u64,
    /// Resident bytes the preflight bills beside the plan's (a staged drafter).
    beside: u64,
    mtp_on: bool,
    /// Optional precomputed `StreamingGeometry`; when set, `prepared()` / `planAt()` perform zero syscalls.
    geom: ?*const StreamingGeometry = null,

    pub fn prepared(p: BudgetPlanner) PreparedBudgetPlanner {
        const g: ?StreamingGeometry = if (p.geom) |ptr|
            ptr.*
        else
            computeStreamingGeometryForDir(p.io, p.allocator, p.model_dir, p.config) catch null;
        return .{
            .config = p.config,
            .geom = g,
            .vision = p.vision,
            .assistant = p.assistant,
            .beside = p.beside,
            .mtp_on = p.mtp_on,
        };
    }

    /// The config a load at `budget_bytes` applies and the resident bytes its fit check holds; null where the planner
    /// refuses the budget.
    pub fn planAt(p: BudgetPlanner, budget_bytes: u64) ?PlannedBudget {
        return p.prepared().planAt(budget_bytes);
    }

    /// The preflight's need at `budget_bytes` (the RAM default steps down by it); null where the planner refuses it.
    pub fn needAt(p: BudgetPlanner, budget_bytes: u64) ?u64 {
        const at = p.planAt(budget_bytes) orelse return null;
        return loadRequirementBytes(&at.config, at.resident +| p.beside, p.mtp_on, 0);
    }
};

/// Marks the config streamed: the fields every streamed forward and bill reads.
pub fn applyStreamingPlan(config: *ModelConfig, plan: StreamingPlan, budget_bytes: u64) void {
    config.expert_layout = plan.layout;
    config.expert_streaming = true;
    config.expert_resident = plan.cache.resident;
    config.expert_cache_slots = plan.cache.slots_per_layer;
    arch_config.adoptPlan(config);
    resolveConcurrency(config);
    config.expert_cache_bytes = plan.cache.cache_bytes;
    config.expert_ssd_budget_bytes = if (plan.resolved.ledger != null) budget_bytes else 0;
    config.expert_workspace_bytes = plan.cache.workspace_bytes;
    config.expert_bounce_bytes = plan.cache.bounce_bytes;
    config.expert_fill_peak_bytes = billedFillPeakBytes(config, plan.cache.prefill_peak_bytes);
    config.expert_borrow_bytes = arch_serve.plannedBorrowBytes(config, plan.layout == .exl3_k4, plan.cache.cache_bytes);
    config.expert_vision_tower_bytes = plan.split.vision;
    config.expert_vision_encode_bytes = if (plan.vision.on) plan.vision.encode_bytes else 0;
}

pub const ExpertCacheResolution = struct {
    cache_bytes: u64,
    ledger: ?expert_stream_mod.BudgetLedger,
};

/// PURE: the expert-cache byte budget for this load. `--ssd-budget-gb` is the weights budget (KV and prefill beside it) and the cache is what is left of it
/// after the resident trunk, the MTP head (only when it stays resident), the vision tower the
/// split carries, the whole-layer prefill union, the selected-expert slab and the fill bounce buffers.
pub fn resolveExpertCache(
    budget_bytes: u64,
    config: *const model_mod.ModelConfig,
    split: model_mod.ResidentSplit,
    mtp_resident: bool,
    per_expert: u64,
) !ExpertCacheResolution {
    if (budget_bytes == 0) return .{ .cache_bytes = 0, .ledger = null };
    const ledger = try expert_stream_mod.budgetLedger(
        budget_bytes,
        split.trunk,
        if (mtp_resident) split.mtp else 0,
        split.vision,
        @intCast(config.expertLayerCount()),
        @intCast(config.keptExperts()),
        @intCast(config.num_experts_per_tok),
        per_expert,
        expert_stream_mod.BOUNCE_BYTES,
        expert_stream_mod.servedShape(config.expertGeometry(), config.expert_shape),
    );
    return .{ .cache_bytes = ledger.cache_bytes, .ledger = ledger };
}

/// Frees the three CPU-state pointers.
pub fn freeCpuState(allocator: std.mem.Allocator, s: *CpuState) void {
    s.config.deinit(allocator);
    allocator.destroy(s.config);
    s.tok.deinit();
    allocator.destroy(s.tok);
    s.chat_config.deinit();
    allocator.destroy(s.chat_config);
}

/// The scheduler's borrowed-view seed for a headless boot (`no_initial_load`):
/// never installed on an entry and never loaded.
pub fn headlessStubCpuState(allocator: std.mem.Allocator) !CpuState {
    return stubCpuState(allocator, .{
        .model_type = "headless",
        .weight_prefix = "model",
        .num_hidden_layers = 1,
        .hidden_size = 1,
        .head_dim = 1,
        .num_attention_heads = 1,
        .num_key_value_heads = 1,
        .max_position_embeddings = 4096,
    });
}

/// Heap CPU state around `config` with an empty byte-level tokenizer and an
/// empty chat template: a caller that never tokenizes only needs the shapes.
fn stubCpuState(allocator: std.mem.Allocator, config_value: ModelConfig) !CpuState {
    const config = try allocator.create(ModelConfig);
    errdefer allocator.destroy(config);
    config.* = config_value;

    const tok = try allocator.create(Tokenizer);
    errdefer allocator.destroy(tok);
    var byte_map: [256]u21 = undefined;
    for (0..256) |b| byte_map[b] = @intCast(b);
    tok.* = .{
        .vocab = std.StringHashMap(u32).init(allocator),
        .id_to_token = std.AutoHashMap(u32, []const u8).init(allocator),
        .merge_ranks = @TypeOf(tok.merge_ranks).init(allocator),
        .allocator = allocator,
        .special_tokens = std.StringHashMap(u32).init(allocator),
        .byte_to_unicode = byte_map,
        .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
        .bos_id = null,
        .eos_id = null,
        .parsed_json = null,
    };
    errdefer tok.deinit();

    const cc = try allocator.create(ChatConfig);
    errdefer allocator.destroy(cc);
    cc.* = .{
        .chat_template = try allocator.dupe(u8, ""),
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = allocator,
    };

    return .{ .config = config, .tok = tok, .chat_config = cc };
}

/// Zero-syscall shard byte total from an already-opened `CheckpointCatalog`.
pub fn modelDiskBytesFromCatalog(catalog: *const CheckpointCatalog) u64 {
    var total: u64 = 0;
    for (catalog.shards) |shard| total += shard.file_size;
    return total;
}

/// Sum of `*.safetensors` bytes in `model_dir` — the MLX weight footprint used
/// by the load pre-flight. Returns 0 if the dir can't be read (treated as
/// "unknown" by the caller, which then skips the check). Symlinked weights
/// count (statFile follows links) — an HF hub-cache snapshot is ALL symlinks.
fn modelDiskBytes(io: std.Io, model_dir: []const u8) u64 {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| return modelDiskBytesFromCatalog(cat);
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    // A pack's index names the shards the loader reads; a stray shard beside
    // them (issue #274) is dead weight and must not be billed.
    var referenced: ?std.StringHashMapUnmanaged(void) = model_discovery.indexShardSet(io, dir);
    defer if (referenced) |*r| model_discovery.freeShardSet(r);
    var it = dir.iterate();
    var total: u64 = 0;
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (referenced) |r| if (!r.contains(entry.name)) continue;
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        if (st.kind != .file) continue;
        total += @intCast(st.size);
    }
    return total;
}

test "modelDiskBytes follows HF-cache symlinks (a snapshot dir measured ZERO)" {
    // A model served straight out of the HuggingFace hub cache is a snapshot
    // dir of SYMLINKS into ../../blobs. Skipping .sym_link entries measured a
    // 121 GB checkpoint at 0 bytes, and memInsufficientForLoad treats 0 as
    // "unknown" → the preflight waved the load through into 34 GB of swap.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/abc123", .data = "0123456789abcdef" });
    try tmp.dir.createDirPath(io, "snapshots/rev");
    try tmp.dir.symLink(io, "../../blobs/abc123", "snapshots/rev/model.safetensors", .{});
    // A dangling link (blob pruned) is skipped, never an error…
    try tmp.dir.symLink(io, "../../blobs/gone", "snapshots/rev/model-00002.safetensors", .{});
    // …and a symlink to a DIRECTORY must not be summed (statFile follows it).
    try tmp.dir.symLink(io, "../../blobs", "snapshots/rev/dir.safetensors", .{});

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const snap = try std.fmt.allocPrint(std.testing.allocator, "{s}/.zig-cache/tmp/{s}/snapshots/rev", .{ cwd, tmp.sub_path });
    defer std.testing.allocator.free(snap);

    try std.testing.expectEqual(@as(u64, 16), modelDiskBytes(io, snap));
}

test "modelDiskBytes bills only the shards the index names (issue #274)" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "m");
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model-00001-of-00002.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model-00002-of-00002.safetensors", .data = "01234" });
    // Dead weight: present on disk, referenced by nothing.
    try tmp.dir.writeFile(io, .{ .sub_path = "m/stray.safetensors", .data = "0123456789abcdef0123456789abcdef" });
    try tmp.dir.writeFile(io, .{ .sub_path = "m/model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors","c":"model-00001-of-00002.safetensors"}}
    });

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_ptr = std.c.getcwd(&cwd_buf, cwd_buf.len) orelse return error.NoCwd;
    const cwd = std.mem.span(@as([*:0]const u8, @ptrCast(cwd_ptr)));
    const dir = try std.fmt.allocPrint(std.testing.allocator, "{s}/.zig-cache/tmp/{s}/m", .{ cwd, tmp.sub_path });
    defer std.testing.allocator.free(dir);
    try std.testing.expectEqual(@as(u64, 15), modelDiskBytes(io, dir));
}

/// The full requested-context bill and the largest context fitting the same budget.
pub const LoadServingBill = services_mod.LoadServingBill;

pub const PreflightServing = struct { serving: ?LoadServingBill, needed: u64 };

/// A load's requirement on a preflight reading, and its explicit context's serving bill: the context is priced on the room
/// the reading leaves once the weights are resident. A load on the ledger prices its measured arena beside the context
/// at its chunk's choice (D98), after its weights, and refuses there by name.
pub fn preflightServing(config: *const ModelConfig, weights: u64, mtp_on: bool, avail: bills_machine.SushiAvailable, bill_fn: ?services_mod.LoadServingBillFn) PreflightServing {
    const resident = weights;
    const serving = if (bill_fn) |bill| bill(config, if (avail.bytes) |b| b -| resident else 0) else null;
    return .{ .serving = serving, .needed = loadRequirementBytes(config, weights, mtp_on, if (serving) |b| b.needed else 0) };
}

/// The drafter is quantized at load, so it stays resident at its quantized bytes, not its file bytes.
fn sushiAssistantLoadBytes(io: std.Io, allocator: std.mem.Allocator, directory: []const u8) !u64 {
    if (directory.len == 0) return 0;
    const catalog = load_clock.beginCatalog();
    defer catalog.end();
    return (try dflash_mod.assistantLoadBytes(io, allocator, directory, dflash_mod.quantBitsFromEnv())).resident;
}

pub fn sushiResidentLoadBytesFromCatalog(catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !u64 {
    const split = try model_mod.residentWeightBytesFromCatalog(catalog, load_vision, mtp_on, @import("cooler_side.zig").onEngine(config));
    return split.trunk +| split.mtp +| bills.rerankCoarseBill(split, config, mtp_on, mtp_mod.rerankCoarseBits()) +| admission.residentExtra(config);
}

pub fn sushiResidentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !u64 {
    if (CheckpointCatalog.currentFor(model_dir)) |cat| {
        return sushiResidentLoadBytesFromCatalog(cat, config, load_vision, mtp_on);
    }
    const catalog = load_clock.beginCatalog();
    defer catalog.end();
    const split = try model_mod.residentWeightBytes(io, allocator, model_dir, load_vision, mtp_on, @import("cooler_side.zig").onEngine(config));
    return split.trunk +| split.mtp +| bills.rerankCoarseBill(split, config, mtp_on, mtp_mod.rerankCoarseBits()) +| admission.residentExtra(config);
}

/// The drafter a load binds: `--no-drafter` wins, then an explicit dir, then one shipped in the model dir.
/// Flash-Next keeps MTP unless `--drafter` asks for DFlash2, so a drafter beside its pack is never loaded.
pub const LoadDrafterDir = struct {
    dir: []const u8,
    owned: ?[]u8 = null,

    pub fn resolve(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, no_drafter: bool, drafter_dir: []const u8, model_dir: []const u8) LoadDrafterDir {
        if (no_drafter) return .{ .dir = "" };
        if (drafter_dir.len > 0) return .{ .dir = drafter_dir };
        if (arch_config.fact(config, "dflash_by_flag")) return .{ .dir = "" };
        const in_dir = dflash_mod.resolveInDirDrafter(io, allocator, model_dir) orelse return .{ .dir = "" };
        return .{ .dir = in_dir, .owned = in_dir };
    }

    pub fn deinit(self: LoadDrafterDir, allocator: std.mem.Allocator) void {
        if (self.owned) |p| allocator.free(p);
    }
};

/// A streamed Flash-Next load keeps the found DFlash2 drafter resident beside the trunk.
pub fn streamedAssistantBytes(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, no_drafter: bool, drafter_dir: []const u8, model_dir: []const u8) !u64 {
    if (!arch_config.fact(config, "dflash_by_flag")) return 0;
    const found = LoadDrafterDir.resolve(io, allocator, config, no_drafter, drafter_dir, model_dir);
    defer found.deinit(allocator);
    return sushiAssistantLoadBytes(io, allocator, found.dir);
}

/// The serving bill a cold load reserves, read on the config the load will stamp with the drafter's request terms.
fn coldServingBillBytes(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, drafter_dir: []const u8, bill_fn: ?services_mod.LoadServingBillFn) u64 {
    const bill = bill_fn orelse return 0;
    var stamped = config.*;
    if (arch_config.fact(config, "dflash_by_flag") and drafter_dir.len > 0) stampDflashRequestTerms(io, allocator, &stamped, drafter_dir) catch {};
    return if (bill(&stamped, std.math.maxInt(u64))) |b| b.needed else 0;
}

/// What a resident cold load reserves in the registry: the requirement its load preflight
/// compares with free memory, so the gate and the preflight read one bill.
pub fn residentColdLoadBillBytes(io: std.Io, allocator: std.mem.Allocator, config: *const ModelConfig, model_dir: []const u8, load_vision: bool, mtp_on: bool, no_drafter: bool, drafter_dir: []const u8, bill_fn: ?services_mod.LoadServingBillFn) !u64 {
    var weights = (try arch_load.residentLoadBytes(io, allocator, model_dir, config, load_vision, mtp_on)) orelse
        try sushiResidentLoadBytes(io, allocator, model_dir, config, load_vision, mtp_on);
    const drafter = LoadDrafterDir.resolve(io, allocator, config, no_drafter, drafter_dir, model_dir);
    defer drafter.deinit(allocator);
    var context: u64 = 0;
    if (model_mod.usesSushiQuantMemoryBill(config)) {
        weights +|= try sushiAssistantLoadBytes(io, allocator, drafter.dir);
        context = coldServingBillBytes(io, allocator, config, drafter.dir, bill_fn);
    }
    return loadRequirementBytes(config, weights, mtp_on, context);
}

/// Which drafter directory a COLD load should use.
///
/// `--no-drafter` is a policy — it silences every model, including one whose
/// own dir ships a sidecar `dflash.resolveInDirDrafter` would otherwise find.
/// `--drafter <path>`, by contrast, names a sidecar for the checkpoint it was
/// passed beside: handing it to whatever model is swapped in next would load a
/// mismatched assistant, so it applies only when the entry being loaded IS the
/// launch model (which happens on a reload after eviction). Every other model
/// is served by the in-dir probe.
pub fn coldLoadDrafterDir(
    no_drafter: bool,
    primary_model_dir: []const u8,
    drafter_dir: []const u8,
    entry_path: []const u8,
) []const u8 {
    if (no_drafter) return "";
    if (drafter_dir.len == 0) return "";
    if (!std.mem.eql(u8, primary_model_dir, entry_path)) return "";
    return drafter_dir;
}

/// The load's vision choice: `--vision`/`--no-vision` (process-wide, so cold loads honour it
/// too) > the per-model `vision` > on, except off on a streamed load that is not DeepSeek-V4.1
/// (its tower comes out of the expert cache; DeepSeek-V4.1 always streams and keeps images on).
pub fn visionChoiceFor(config: *const ModelConfig, streamed: bool) model_settings.VisionChoice {
    return model_settings.VisionChoice.resolve(model_settings.vision_flag, config.overrides.vision, visionDefaultOn(config, streamed));
}

pub fn visionDefaultOn(config: *const ModelConfig, streamed: bool) bool {
    return !streamed or arch_config.fact(config, "vision_on_streamed");
}

/// Should a cold load bring up the checkpoint's vision tower?
pub fn coldLoadVision(config: *const ModelConfig, streamed: bool) bool {
    return config.has_vision and visionChoiceFor(config, streamed).on;
}

test "coldLoadDrafterDir: --no-drafter wins, an explicit --drafter belongs to its OWN model" {
    // `--drafter <path>` names a sidecar for the checkpoint it was passed
    // with; handing it to whatever model gets swapped in next would load a
    // mismatched assistant. Other models are served by the in-dir probe.
    // Reloading the launch model AFTER an eviction must still get it back.
    try testing.expectEqualStrings("/d", coldLoadDrafterDir(false, "/m", "/d", "/m"));
    try testing.expectEqualStrings("", coldLoadDrafterDir(false, "/m", "/d", "/other"));
    // --no-drafter is a policy, not a path: it silences every model, including
    // one whose own dir ships a sidecar the in-dir probe would find.
    try testing.expectEqualStrings("", coldLoadDrafterDir(true, "/m", "/d", "/m"));
    try testing.expectEqualStrings("", coldLoadDrafterDir(true, "/m", "/d", "/other"));
    // No --drafter at launch: nothing to carry, the in-dir probe decides.
    try testing.expectEqualStrings("", coldLoadDrafterDir(false, "/m", "", "/m"));
}

test "the expert cache resolves from --ssd-budget-gb" {
    const t = testing;
    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 48;
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 10;
    cfg.hidden_size = 2560;
    cfg.moe_intermediate_size = 640;
    const split = model_mod.ResidentSplit{ .trunk = 9_900_000_000, .mtp = 5_200_000_000 };
    const GiB: u64 = 1 << 30;
    const fused: u64 = 9_830_400;

    const from_budget = try resolveExpertCache(60 * GiB, &cfg, split, false, fused);
    try t.expect(from_budget.ledger != null);
    try t.expectEqual(@as(u16, 103), from_budget.ledger.?.slots_per_layer);
    try t.expectEqual(from_budget.ledger.?.cache_bytes, from_budget.cache_bytes);

    const with_mtp = try resolveExpertCache(60 * GiB, &cfg, split, true, fused);
    try t.expectEqual(@as(u16, 92), with_mtp.ledger.?.slots_per_layer);

    const no_budget = try resolveExpertCache(0, &cfg, split, false, fused);
    try t.expectEqual(@as(u64, 0), no_budget.cache_bytes);
    try t.expect(no_budget.ledger == null);

    try t.expectError(error.SsdBudgetBelowResident, resolveExpertCache(14 * GiB, &cfg, split, false, fused));
}

test "streamed vision: the tower comes out of the ssd budget only when asked, refused by name when it does not fit" {
    const t = testing;
    const cfg = model_mod.ModelConfig{
        .num_hidden_layers = 48,
        .num_experts = 512,
        .num_experts_per_tok = 10,
        .hidden_size = 2560,
        .moe_intermediate_size = 640,
        .has_vision = true,
        .qwen_vision = true,
        .qv_heads = 16,
        .qv_hidden = 1152,
        .qv_intermediate = 4304,
        .qv_out_hidden = 2560,
        .qv_patch = 16,
        .qv_temporal_patch = 2,
        .qv_merge = 2,
    };
    const split = model_mod.ResidentSplit{ .trunk = 9_900_000_000, .mtp = 0, .vision = 897_862_112 };
    const GiB: u64 = 1 << 30;
    const fused: u64 = 9_830_400;
    const encode = request_media.largestImageEncodeBytes(&cfg);
    try t.expect(encode > 0);

    const off = try resolveStreamedVision(60 * GiB, &cfg, split, fused, false);
    try t.expect(!off.cost.on);
    try t.expectEqual(@as(u64, 0), off.resolved.ledger.?.vision_bytes);
    const on = try resolveStreamedVision(60 * GiB, &cfg, split, fused, true);
    try t.expect(on.cost.on);
    try t.expectEqual(split.vision, on.resolved.ledger.?.vision_bytes);
    try t.expectEqual(encode, on.cost.encode_bytes);
    try t.expectEqual(off.resolved.ledger.?.slots_per_layer, on.cost.slots_without);
    try t.expectEqual(on.resolved.ledger.?.slots_per_layer, on.cost.slots_with.?);
    try t.expect(on.cost.slots_with.? < on.cost.slots_without);
    // Off, the plan still prices what --vision would take.
    try t.expectEqual(on.cost.slots_with, off.cost.slots_with);

    const fixed = split.trunk + 522 * fused + expert_stream_mod.BOUNCE_BYTES;
    const tight = fixed + 2 * 48 * fused;
    try t.expectEqual(@as(?u16, null), (try resolveStreamedVision(tight, &cfg, split, fused, false)).cost.slots_with);
    try t.expectError(error.SsdBudgetBelowVision, resolveStreamedVision(tight, &cfg, split, fused, true));
    try t.expectError(error.SsdBudgetBelowResident, resolveStreamedVision(14 * GiB, &cfg, split, fused, true));

    var bare = split;
    bare.vision = 0;
    try t.expect(!(try resolveStreamedVision(60 * GiB, &cfg, bare, fused, true)).cost.on);
}

test "the vision load line names its source, and what --vision would cost a streamed load" {
    const t = testing;
    var buf: [256]u8 = undefined;
    const cost = VisionCost{ .tower_bytes = 900_000_000, .encode_bytes = 1_700_000_000, .slots_without = 103, .slots_with = 101 };
    const off = visionLoadLine(&buf, .{ .on = false, .source = .default }, true, cost);
    try t.expectEqualStrings("[vision] off under expert streaming; pass --vision to load the tower (+0.90 GB, -2 slots/layer)", off);
    var on_cost = cost;
    on_cost.on = true;
    try t.expectEqualStrings("[vision] on (--vision): tower 0.90 GB in the ssd budget (-2 slots/layer); an image encode up to 1.70 GB is billed per request", visionLoadLine(&buf, .{ .on = true, .source = .flag }, true, on_cost));
    var cache_cost = cost;
    cache_cost.slots_with = null;
    cache_cost.slots_without = 0;
    try t.expectEqualStrings("[vision] off under expert streaming; pass --vision to load the tower (+0.90 GB resident)", visionLoadLine(&buf, .{ .on = false, .source = .default }, true, cache_cost));
    cache_cost.on = true;
    try t.expectEqualStrings("[vision] on (model-settings.json): tower 0.90 GB resident beside the expert cache; an image encode up to 1.70 GB is billed per request", visionLoadLine(&buf, .{ .on = true, .source = .model_settings }, true, cache_cost));
    cache_cost.on = false;
    cache_cost.slots_without = 103;
    try t.expectEqualStrings("[vision] off under expert streaming; pass --vision to load the tower (+0.90 GB: more than this ssd budget holds)", visionLoadLine(&buf, .{ .on = false, .source = .default }, true, cache_cost));
    try t.expectEqualStrings("[vision] off (--no-vision)", visionLoadLine(&buf, .{ .on = false, .source = .flag }, true, cost));
    try t.expectEqualStrings("[vision] on (default)", visionLoadLine(&buf, .{ .on = true, .source = .default }, false, .{}));
    try t.expectEqualStrings("[vision] off (model-settings.json)", visionLoadLine(&buf, .{ .on = false, .source = .model_settings }, false, .{}));
}

test "a load with no flag and no setting takes its RAM tier's budget" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const GB: u64 = 1_000_000_000;
    // Tiers read from physical RAM within a few percent, never from exact bytes.
    try t.expectEqual(RamTier.gb96, ramTier(96 * GiB).?);
    try t.expectEqual(RamTier.gb128, ramTier(137_438_953_472).?);
    try t.expectEqual(RamTier.gb128, ramTier(127 * GiB).?);
    try t.expectEqual(RamTier.gb192, ramTier(192 * GiB).?);
    try t.expectEqual(RamTier.gb256, ramTier(256 * GiB).?);
    // Any other size has no default: the budget stays required.
    try t.expectEqual(@as(?RamTier, null), ramTier(512 * GiB));
    try t.expectEqual(@as(?RamTier, null), ramTier(0));

    // Roomy limits: 96 GB takes 80; 128 GB takes 108 only with the wired limit raised to 120000 MB or more.
    const roomy = BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 125 * GB, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = 125 * GB, .user_wire_name = "vm.user_wire_limit", .user_wire_margin = GiB };
    const beside = 5 * GB;
    const d128 = ramDefaultBudget(.gb128, 0, beside, roomy, TestPreflight{});
    try t.expectEqual(108 * GiB, d128.bytes);
    try t.expectEqual(@as(u64, 125_000), d128.wired_limit_mb);
    try t.expect(!d128.resident);
    try t.expectEqualStrings("", d128.bound_by);
    try t.expectEqual(80 * GiB, ramDefaultBudget(.gb96, 0, beside, roomy, TestPreflight{}).bytes);
    var at = roomy;
    at.wired_limit = 120_000 << 20;
    try t.expectEqual(108 * GiB, ramDefaultBudget(.gb128, 0, beside, at, TestPreflight{}).bytes);
    for ([_]u64{ 0, 119_999 << 20 }) |below| {
        var unset = roomy;
        unset.wired_limit = below;
        const d = ramDefaultBudget(.gb128, 0, beside, unset, TestPreflight{});
        try t.expectEqual(96 * GiB, d.bytes);
        try t.expectEqual(@as(u64, 0), d.wired_limit_mb);
        // The 96 GB tier does not read the wired limit.
        try t.expectEqual(80 * GiB, ramDefaultBudget(.gb96, 0, beside, unset, TestPreflight{}).bytes);
    }

    // The flag wins, and the setting outranks the default; neither reaches `ramDefaultBudget`.
    try t.expectEqual(60 * GiB, resolveSsdBudget(60 * GiB, 40, true).bytes);
    const settings = resolveSsdBudget(0, 40, true);
    try t.expectEqual(40 * GiB, settings.bytes);
    try t.expectEqual(SsdBudgetOrigin.model_settings, settings.origin);
    // A 64 GB Mac has no tier: the choice stays unset and the load refuses by name.
    try t.expectEqual(SsdBudgetOrigin.none, resolveSsdBudget(0, 0, true).origin);

    // A low wire limit steps the default down to the largest whole GiB the limit holds, and names the limit.
    const low = BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 100 * GB, .ceiling_name = "the GPU working set", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    const stepped = ramDefaultBudget(.gb128, 0, beside, low, TestPreflight{});
    const room = 100 * GB - GiB - beside;
    try t.expectEqual(room / GiB * GiB, stepped.bytes);
    try t.expect(stepped.bytes < 108 * GiB);
    try t.expectEqual(108 * GiB, stepped.wanted_bytes);
    try t.expectEqualStrings("the GPU working set", stepped.bound_by);
    // The user-wire cap binds when it is the lower one, and holds what stands beside the weights as the ceiling does.
    const wired = BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 125 * GB, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = 100 * GB, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
    const by_wire = ramDefaultBudget(.gb128, 0, beside, wired, TestPreflight{});
    try t.expect(beside > 0);
    try t.expectEqual((100 * GB - GiB - beside) / GiB * GiB, by_wire.bytes);
    try t.expectEqualStrings("vm.global_user_wire_limit", by_wire.bound_by);
    // The step-down never lands on a budget the wired-limit preflight refuses.
    try t.expect(by_wire.bytes + beside + GiB <= 125 * GB);
}

test "192 and 256 GB Macs load the shipped pack fully resident, a pack too big for the limits streams instead" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const GB: u64 = 1_000_000_000;
    // The shipped STQ pack: trunk 4.25 + DSpark 3.92 + tower 0.50 + Engram rows 0.57, the 1 GiB decode pool, 119.6 GB of experts.
    const shipped: u64 = 9_240_000_000 + GiB + 119_600_000_000;
    const beside = 3_400_000_000 + 1_600_000_000;
    for ([_]struct { tier: RamTier, ceiling: u64, wire: u64 }{
        .{ .tier = .gb192, .ceiling = 172 * GB, .wire = 175 * GB },
        .{ .tier = .gb256, .ceiling = 230 * GB, .wire = 233 * GB },
    }) |c| {
        const limits = BudgetLimits{ .ceiling = c.ceiling, .ceiling_name = "the GPU working set", .margin = GiB, .user_wire = c.wire, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
        const d = ramDefaultBudget(c.tier, shipped, beside, limits, TestPreflight{});
        try t.expect(d.resident);
        try t.expectEqual(shipped, d.bytes);
        try t.expectEqualStrings("", d.bound_by);
        // A pack that cannot be resident here streams at the largest budget that fits.
        const big = ramDefaultBudget(c.tier, c.ceiling, beside, limits, TestPreflight{});
        try t.expect(!big.resident);
        try t.expect(big.bytes < c.ceiling);
        try t.expectEqual(c.ceiling, big.wanted_bytes);
        try t.expectEqualStrings("the GPU working set", big.bound_by);
        // A pack with no resident layout (need 0) streams with nothing to warn about.
        const none = ramDefaultBudget(c.tier, 0, beside, limits, TestPreflight{});
        try t.expect(!none.resident);
        try t.expectEqualStrings("", none.bound_by);
    }
    // 128 and 96 GB never take the resident arm, whatever the pack.
    const roomy = BudgetLimits{ .ceiling = 400 * GB, .ceiling_name = "x", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    try t.expect(!ramDefaultBudget(.gb128, shipped, beside, roomy, TestPreflight{}).resident);
    try t.expect(!ramDefaultBudget(.gb96, shipped, beside, roomy, TestPreflight{}).resident);
    // The flag still wins on any tier.
    try t.expectEqual(50 * GiB, resolveSsdBudget(50 * GiB, 0, true).bytes);
}

/// The load preflight's need at a budget, as `BudgetPlanner.needAt` gives it: the budget plus what it bills past it.
const TestPreflight = struct {
    over: u64 = 0,

    pub fn needAt(p: TestPreflight, budget: u64) ?u64 {
        return budget + p.over;
    }
};

test "a default budget the load's free RAM cannot hold steps down to the largest its preflight admits; 128 GB keeps 96 and 108 where free RAM holds them" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    // 256 GB, the FP8-trunk FP4-expert release checkpoint: too big to be resident, so the 248 GB wired limit steps the
    // default down to 237; the preflight then needs 239.8 GB against 217.3 GB free.
    const preflight = TestPreflight{ .over = 28 * GiB / 10 };
    var limits = BudgetLimits{ .wired_limit = 248 << 30, .ceiling = 248 * GiB, .ceiling_name = "iogpu.wired_limit_mb", .margin = 8 * GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    const release_resident: u64 = 300 * GiB;
    try t.expectEqual(237 * GiB, ramDefaultBudget(.gb256, release_resident, 3 * GiB, limits, preflight).bytes);
    limits.free = 2173 * GiB / 10;
    const d = ramDefaultBudget(.gb256, release_resident, 3 * GiB, limits, preflight);
    try t.expectEqual(214 * GiB, d.bytes);
    try t.expect(preflight.needAt(d.bytes).? <= limits.free.?);
    try t.expect(preflight.needAt(d.bytes + GiB).? > limits.free.?);
    try t.expect(!d.resident);
    try t.expectEqualStrings("free RAM", d.bound_by);
    // A resident default free RAM cannot hold streams at the largest budget it does.
    var roomy256 = limits;
    roomy256.free = 120 * GiB;
    const shipped = ramDefaultBudget(.gb256, 130 * GiB, 3 * GiB, roomy256, preflight);
    try t.expect(!shipped.resident);
    try t.expectEqual(117 * GiB, shipped.bytes);
    roomy256.free = 140 * GiB;
    try t.expect(ramDefaultBudget(.gb256, 130 * GiB, 3 * GiB, roomy256, preflight).resident);

    // 128 GB: an idle Mac's free RAM holds 108 (wired limit raised) and 96 (not): both kept, as with no reading.
    const GB: u64 = 1_000_000_000;
    var at = BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 125 * GB, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = 125 * GB, .user_wire_name = "vm.user_wire_limit", .user_wire_margin = GiB, .free = 118 * GiB };
    const d108 = ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight);
    try t.expectEqual(108 * GiB, d108.bytes);
    try t.expectEqual(@as(u64, 125_000), d108.wired_limit_mb);
    try t.expectEqualStrings("", d108.bound_by);
    var unset = at;
    unset.wired_limit = 0;
    try t.expectEqual(96 * GiB, ramDefaultBudget(.gb128, 0, 5 * GB, unset, preflight).bytes);
    // Other apps holding RAM step it down instead of a refused load; an unread reading never does.
    at.free = 100 * GiB;
    const held = ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight);
    try t.expectEqual(97 * GiB, held.bytes);
    try t.expectEqual(@as(u64, 0), held.wired_limit_mb);
    try t.expectEqualStrings("free RAM", held.bound_by);
    at.free = null;
    try t.expectEqual(108 * GiB, ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight).bytes);
    // Free RAM too short for any budget leaves the default to the preflight, which refuses it by name.
    at.free = GiB;
    try t.expectEqual(108 * GiB, ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight).bytes);
}

test "the 96, 128, 192 and 256 GB tiers choose what they chose before the 48 and 64 GB tiers joined" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const roomy = BudgetLimits{ .ceiling = 400 * GiB, .ceiling_name = "the GPU working-set limit", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    var raised = roomy;
    raised.wired_limit = 125_000 << 20;
    var tight = roomy;
    tight.ceiling = 60 * GiB;
    const cases = [_]struct { tier: RamTier, limits: BudgetLimits, need: u64, bytes: u64, resident: bool, wanted: u64, bound: []const u8 }{
        .{ .tier = .gb96, .limits = roomy, .need = 90 * GiB, .bytes = 80 * GiB, .resident = false, .wanted = 80 * GiB, .bound = "" },
        .{ .tier = .gb96, .limits = tight, .need = 0, .bytes = 52 * GiB, .resident = false, .wanted = 80 * GiB, .bound = "the GPU working-set limit" },
        .{ .tier = .gb128, .limits = roomy, .need = 0, .bytes = 96 * GiB, .resident = false, .wanted = 96 * GiB, .bound = "" },
        .{ .tier = .gb128, .limits = raised, .need = 0, .bytes = 108 * GiB, .resident = false, .wanted = 108 * GiB, .bound = "" },
        .{ .tier = .gb128, .limits = tight, .need = 0, .bytes = 52 * GiB, .resident = false, .wanted = 96 * GiB, .bound = "the GPU working-set limit" },
        .{ .tier = .gb192, .limits = roomy, .need = 130 * GiB, .bytes = 130 * GiB, .resident = true, .wanted = 130 * GiB, .bound = "" },
        .{ .tier = .gb192, .limits = tight, .need = 130 * GiB, .bytes = 52 * GiB, .resident = false, .wanted = 130 * GiB, .bound = "the GPU working-set limit" },
        .{ .tier = .gb256, .limits = roomy, .need = 130 * GiB, .bytes = 130 * GiB, .resident = true, .wanted = 130 * GiB, .bound = "" },
        .{ .tier = .gb256, .limits = tight, .need = 0, .bytes = 52 * GiB, .resident = false, .wanted = 0, .bound = "" },
    };
    for (cases) |c| {
        const d = ramDefaultBudget(c.tier, c.need, 7 * GiB, c.limits, TestPreflight{});
        errdefer std.debug.print("{s}: {d} GiB resident {}, wanted {d} GiB, bound by '{s}'\n", .{ @tagName(c.tier), d.bytes >> 30, d.resident, d.wanted_bytes >> 30, d.bound_by });
        try t.expectEqual(c.bytes, d.bytes);
        try t.expectEqual(c.resident, d.resident);
        try t.expectEqual(c.wanted, d.wanted_bytes);
        try t.expectEqualStrings(c.bound, d.bound_by);
    }
}

test "a 48 and a 64 GB Mac are RAM tiers within 3% of their size; a 32 or 36 GB Mac has none and its load refuses by name" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(@as(?RamTier, .gb64), ramTier(64 * GiB));
    try t.expectEqual(@as(?RamTier, .gb48), ramTier(48 * GiB));
    try t.expectEqual(@as(?RamTier, .gb64), ramTier(64 * GiB * 103 / 100));
    try t.expectEqual(@as(?RamTier, .gb64), ramTier(621 * GiB / 10));
    try t.expectEqual(@as(?RamTier, null), ramTier(614 * GiB / 10));
    try t.expectEqual(@as(?RamTier, null), ramTier(32 * GiB));
    try t.expectEqual(@as(?RamTier, null), ramTier(36 * GiB));
    // A model that asks for a RAM default takes it on the Mac the machine reports, and a load with no budget source on a
    // Mac with no tier refuses.
    const asks = ModelConfig{ .serve_defaults = .{ .ram_budget = true } };
    const was = status.total_mem_override;
    defer status.total_mem_override = was;
    status.total_mem_override = 64 * GiB;
    try t.expectEqual(@as(?RamTier, .gb64), ramDefaultTierFor(&asks));
    try requireBudgetSource(.{ .bytes = 0, .origin = .none, .setting_ignored = false }, ramDefaultTierFor(&asks));
    status.total_mem_override = 36 * GiB;
    try t.expectError(error.ExpertStreamingRequired, requireBudgetSource(.{ .bytes = 0, .origin = .none, .setting_ignored = false }, ramDefaultTierFor(&asks)));
}

/// A streamed plan's preflight need as the user's 64 GB Mac read it: a budget holds the pack resident from 46 GiB (47.2
/// GiB needed in all) and, streamed, adds 4.2 GiB of warmup and context to the budget.
const SixtyFourPreflight = struct {
    pub fn needAt(_: SixtyFourPreflight, budget: u64) ?u64 {
        const GiB: u64 = 1 << 30;
        return @min(budget + 42 * GiB / 10, 472 * GiB / 10);
    }
};

test "a 64 GB Mac with no budget flag loads the pack resident where it fits, else at the largest streamed budget its preflight admits, never a refusal while one fits" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    // `iogpu.wired_limit_mb=60000` and both user-wire limits raised.
    const wired: u64 = 60_000 << 20;
    const limits = BudgetLimits{ .wired_limit = wired, .ceiling = wired, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = wired, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
    const resident_need = 472 * GiB / 10;
    const beside = 3 * GiB;
    // 45.2 GiB free: the resident default does not fit it, so it steps down to what does.
    var idle = limits;
    idle.free = 452 * GiB / 10;
    const d = ramDefaultBudget(.gb64, resident_need, beside, idle, SixtyFourPreflight{});
    errdefer std.debug.print("64 GB: {d} GiB resident {}, wanted {d} B, bound by '{s}'\n", .{ d.bytes >> 30, d.resident, d.wanted_bytes, d.bound_by });
    try t.expectEqual(41 * GiB, d.bytes);
    try t.expect(!d.resident);
    try t.expectEqual(resident_need, d.wanted_bytes);
    try t.expectEqualStrings("free RAM", d.bound_by);
    try t.expect(SixtyFourPreflight.needAt(.{}, d.bytes).? <= idle.free.?);
    try t.expect(SixtyFourPreflight.needAt(.{}, d.bytes + GiB).? > idle.free.?);
    // Free RAM that holds the pack loads it resident, and the load line names no limit.
    idle.free = 50 * GiB;
    const resident = ramDefaultBudget(.gb64, resident_need, beside, idle, SixtyFourPreflight{});
    try t.expect(resident.resident);
    try t.expectEqual(resident_need, resident.bytes);
    try t.expectEqualStrings("", resident.bound_by);
    // A pack the limits cannot hold resident, or one with no resident layout, streams at the largest budget they admit.
    const big = ramDefaultBudget(.gb64, 90 * GiB, beside, limits, SixtyFourPreflight{});
    try t.expect(!big.resident);
    try t.expectEqual((wired - GiB - beside) / GiB * GiB, big.bytes);
    const none = ramDefaultBudget(.gb64, 0, beside, limits, SixtyFourPreflight{});
    try t.expect(!none.resident);
    try t.expectEqual((wired - GiB - beside) / GiB * GiB, none.bytes);
    // The 48 GB Mac reads the same rule at its own limits.
    const wired48: u64 = 36_000 << 20;
    var lim48 = BudgetLimits{ .wired_limit = wired48, .ceiling = wired48, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = wired48, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
    lim48.free = 30 * GiB;
    const small = ramDefaultBudget(.gb48, 20 * GiB, beside, lim48, SixtyFourPreflight{});
    try t.expect(small.resident);
    try t.expectEqual(20 * GiB, small.bytes);
    const stepped = ramDefaultBudget(.gb48, resident_need, beside, lim48, SixtyFourPreflight{});
    try t.expect(!stepped.resident);
    try t.expect(stepped.bytes > 0 and stepped.bytes <= 25 * GiB);
    try t.expect(SixtyFourPreflight.needAt(.{}, stepped.bytes).? <= lim48.free.?);
}

test "only a model with serve defaults takes a RAM-tier default, and the load lines name the arm" {
    const t = testing;
    try t.expectEqual(@as(?RamTier, null), ramDefaultTierFor(&ModelConfig{ .model_type = "qwen4_exp" }));
    try t.expectEqual(@as(?RamTier, null), ramDefaultTierFor(&ModelConfig{ .model_type = "glm5_next" }));
    var buf: [160]u8 = undefined;
    const GiB: u64 = 1 << 30;
    try t.expectEqualStrings("[expert-stream] ssd budget: resident (RAM default)", budgetOriginLine(&buf, .{ .bytes = 130 * GiB, .origin = .ram_default, .setting_ignored = false }, true));
    try t.expectEqualStrings("[expert-stream] ssd budget: streamed 108 GB (RAM default)", budgetOriginLine(&buf, .{ .bytes = 108 * GiB, .origin = .ram_default, .setting_ignored = false }, false));
    try t.expectEqualStrings("[expert-stream] ssd budget: streamed 108 GB (RAM default, iogpu.wired_limit_mb 125000)", budgetOriginLine(&buf, .{ .bytes = 108 * GiB, .origin = .ram_default, .setting_ignored = false, .wired_limit_mb = 125_000 }, false));
    try t.expectEqualStrings("[expert-stream] ssd budget 60 GiB (--ssd-budget-gb)", budgetOriginLine(&buf, .{ .bytes = 60 * GiB, .origin = .flag, .setting_ignored = false }, false));
    try t.expectEqualStrings("[expert-stream] ssd budget 40 GiB (model-settings.json)", budgetOriginLine(&buf, .{ .bytes = 40 * GiB, .origin = .model_settings, .setting_ignored = false }, false));
    const d = RamDefault{ .bytes = 102 * GiB, .resident = false, .wanted_bytes = 108 * GiB, .bound_by = "the GPU working-set limit" };
    try t.expectEqualStrings("[expert-stream] default ssd budget 108 GiB does not fit the GPU working-set limit; using 102 GiB streamed", stepDownLine(&buf, d));
}

test "the ssd budget falls back to the per-model setting, and a non-streaming model ignores it" {
    const t = testing;
    const GiB: u64 = 1 << 30;

    const flag_wins = resolveSsdBudget(60 * GiB, 40, true);
    try t.expectEqual(60 * GiB, flag_wins.bytes);
    try t.expectEqual(SsdBudgetOrigin.flag, flag_wins.origin);
    try t.expect(!flag_wins.setting_ignored);

    const from_setting = resolveSsdBudget(0, 60, true);
    try t.expectEqual(60 * GiB, from_setting.bytes);
    try t.expectEqual(SsdBudgetOrigin.model_settings, from_setting.origin);
    try t.expect(!from_setting.setting_ignored);

    const neither = resolveSsdBudget(0, 0, true);
    try t.expectEqual(@as(u64, 0), neither.bytes);
    try t.expectEqual(SsdBudgetOrigin.none, neither.origin);

    const not_streaming = resolveSsdBudget(0, 60, false);
    try t.expectEqual(@as(u64, 0), not_streaming.bytes);
    try t.expect(not_streaming.setting_ignored);
    try t.expect(!resolveSsdBudget(0, 0, false).setting_ignored);

    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 48;
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 10;
    cfg.hidden_size = 2560;
    cfg.moe_intermediate_size = 640;
    const split = model_mod.ResidentSplit{ .trunk = 9_900_000_000, .mtp = 5_200_000_000 };
    const via_setting = try resolveExpertCache(resolveSsdBudget(0, 60, true).bytes, &cfg, split, false, 9_830_400);
    try t.expectEqual(@as(u16, 103), via_setting.ledger.?.slots_per_layer);
}

test "EXL3 streaming CPU settings budget engages the EXL3 loader" {

    try test_note.needArchs(&.{"qwen4"});
    // The streamed load refuses an EXL3 layout by name; the budget used to engage it anyway, so a
    // settings-file budget made the pack unloadable with a "re-convert the pack" 503.
    const t = std.testing;
    var q4 = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 4,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .hidden_size = 128,
        .moe_intermediate_size = 128,
        .expert_layout = .exl3_k4,
    };
    q4.overrides.ssd_budget_gb = 60;
    try t.expect(q4.supportsExpertStreaming());
    const budget = resolveSsdBudget(0, q4.overrides.ssd_budget_gb, q4.supportsExpertStreaming());
    try t.expect(!budget.setting_ignored);
    try t.expectEqual(@as(u64, 60 << 30), budget.bytes);
    try t.expect(expert_stream_mod.expertStreamingEngaged(q4.supportsExpertStreaming(), q4.expertStreamingRequired(), budget.bytes));
}

test "coldLoadVision honors --no-vision, --vision and the per-model vision, resident and streamed" {
    const saved = model_settings.vision_flag;
    defer model_settings.vision_flag = saved;
    var cfg = ModelConfig{ .has_vision = true };
    model_settings.vision_flag = null;
    try std.testing.expect(coldLoadVision(&cfg, false));
    try std.testing.expect(!coldLoadVision(&cfg, true));
    try std.testing.expect(!coldLoadVision(&ModelConfig{}, false));
    model_settings.vision_flag = false;
    try std.testing.expect(!coldLoadVision(&cfg, false));
    model_settings.vision_flag = true;
    try std.testing.expect(coldLoadVision(&cfg, true));
    try std.testing.expect(!coldLoadVision(&ModelConfig{}, true));
    model_settings.vision_flag = null;
    cfg.overrides.vision = true;
    try std.testing.expect(coldLoadVision(&cfg, true));
    cfg.overrides.vision = false;
    try std.testing.expect(!coldLoadVision(&cfg, false));
}

/// Stamp the per-request terms of a sliding DFlash2 assistant on the target's config.
pub fn stampDflashRequestTerms(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, directory: []const u8) !void {
    if (!dflash_mod.probeIsDflash(io, allocator, directory)) return error.DflashAssistantRequired;
    var cfg = try dflash_mod.parseConfig(io, allocator, directory);
    defer cfg.deinit(allocator);
    if (!cfg.isDflash2() or cfg.hidden_size != config.hidden_size or cfg.sliding_window < 2) return error.DflashTargetMismatch;
    for (cfg.layer_types) |kind| if (kind != .sliding_attention) return error.DflashWindowUnsupported;
    config.dflash.loaded = true;
    if (arch_config.fact(config, "dflash_by_flag")) config.dflash.load_transient_bytes = (try dflash_mod.assistantLoadBytes(io, allocator, directory, dflash_mod.quantBitsFromEnv())).transient;
    const per_token = @as(u64, cfg.num_hidden_layers) * cfg.num_key_value_heads * cfg.head_dim * 4;
    // A draft block grows a 2047-row window to the next 256-row allocation, where its cache is bound (`DflashCtx.init`).
    config.dflash.window_bytes = per_token * ((dflash_mod.contextRows(&cfg) + 255) / 256 * 256);
    config.dflash.capture_bytes_per_token = (@as(u64, cfg.target_layer_ids.len) * cfg.hidden_size + @as(u64, cfg.hidden_size) * 2) * 2 + per_token;
}

test "Sushi quant memory production pack CPU header audit" {
    const raw = std.c.getenv("SUSHI_MEMORY_AUDIT_MODEL") orelse return error.SkipZigTest;
    const path = std.mem.span(raw);
    const io = std.testing.io;
    const a = std.testing.allocator;
    var cfg = try model_mod.parseConfig(io, a, path);
    defer cfg.deinit(a);
    try testing.expect(model_mod.usesSushiQuantMemoryBill(&cfg));
    const text = try sushiResidentLoadBytes(io, a, path, &cfg, false, false);
    const vision = try sushiResidentLoadBytes(io, a, path, &cfg, true, false);
    const all = try sushiResidentLoadBytes(io, a, path, &cfg, true, true);
    try testing.expect(all > vision);
    try testing.expect(vision > text);
    try testing.expectEqual(loadRequirementBytes(&cfg, all, true, 0), try residentColdLoadBillBytes(io, a, &cfg, path, true, true, true, "", null));
}

test "the drafter is billed at its quantized resident bytes and its load transient joins the warmup" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const gib: u64 = 1 << 30;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // fc [1024, 2048] bf16 quantizes at gs 64; the codebook and the norm stay dense.
    const header =
        \\{"fc.weight":{"dtype":"BF16","shape":[1024,2048],"data_offsets":[0,4194304]},
        \\"candidate_selector.predecessor_codebook":{"dtype":"BF16","shape":[256,128],"data_offsets":[4194304,4259840]},
        \\"norm.weight":{"dtype":"BF16","shape":[2048],"data_offsets":[4259840,4263936]}}
    ;
    // Data bytes the header declares: the fc matrix, the codebook and the norm, all bf16.
    const stored: u64 = (1024 * 2048 + 256 * 128 + 2048) * 2;
    const body = try a.alloc(u8, 8 + header.len + stored);
    defer a.free(body);
    @memset(body, 0);
    std.mem.writeInt(u64, body[0..8], header.len, .little);
    @memcpy(body[8 .. 8 + header.len], header);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = body });
    var path_buf: [512]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    const billed = try sushiAssistantLoadBytes(io, a, dir);
    try testing.expect(billed < stored);
    try testing.expectEqual((try dflash_mod.assistantLoadBytes(io, a, dir, dflash_mod.quantBitsFromEnv())).resident, billed);

    var f = try @import("bills_fixtures_test.zig").LoadBillFixtures.init();
    defer f.deinit();
    const bare = loadRequirementBytes(&f.qwen, 44 * gib, false, 0);
    f.qwen.dflash.load_transient_bytes = gib / 2;
    try testing.expectEqual(bare + gib / 2, loadRequirementBytes(&f.qwen, 44 * gib, false, 0));
    // An MTP-on load pays both peaks, and a context bill still replaces them.
    try testing.expectEqual(44 * gib + gib * 5 / 4 + gib / 2, loadRequirementBytes(&f.qwen, 44 * gib, true, 0));
    try testing.expectEqual(44 * gib + 6 * gib, loadRequirementBytes(&f.qwen, 44 * gib, true, 6 * gib));
}

test "a cold load reads the serving bill on the config the load stamps with the drafter's request terms" {
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    const io = std.testing.io;
    const a = std.testing.allocator;
    const gib: u64 = 1 << 30;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try @import("bills_fixtures_test.zig").LoadBillFixtures.init();
    defer f.deinit();
    const Hook = struct {
        fn bill(config: *const ModelConfig, _: u64) ?LoadServingBill {
            return .{ .requested_context = 0, .needed = if (config.dflash.loaded) 9 * (1 << 30) else 8 * (1 << 30), .max_context = 0, .kv_bits = 8, .chunk = 0 };
        }
    };
    var cfg = f.qwen;
    cfg.hidden_size = 64;
    try testing.expectEqual(8 * gib, coldServingBillBytes(io, a, &cfg, "", Hook.bill));

    try tmp.dir.createDirPath(io, "drafter");
    var dd = try tmp.dir.openDir(io, "drafter", .{});
    defer dd.close(io);
    var path_buf: [512]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const drafter = try std.fmt.allocPrint(a, "{s}/drafter", .{root});
    defer a.free(drafter);
    try dflash_mod.TinyFix.writeAssistant2(io, dd, drafter, mlx.gpuStream());
    // The stamp refuses a full-attention layer; the fixture's config ships one.
    const sliding = try std.mem.replaceOwned(u8, a, dflash_mod.TinyFix.ASSISTANT2_CONFIG, "\"full_attention\"", "\"sliding_attention\"");
    defer a.free(sliding);
    try dd.writeFile(io, .{ .sub_path = "config.json", .data = sliding });
    try testing.expectEqual(9 * gib, coldServingBillBytes(io, a, &cfg, drafter, Hook.bill));
    try testing.expect(!cfg.dflash.loaded);
}

/// Sizes the SSD budget for a model under a cache directory, null when the tier is off. `quiet` keeps the sizing
/// and refusal lines for a load: a re-arm check logs only when it arms.
pub const DiskResolver = *const fn (*model_mod.ModelConfig, []const u8, u64, bool) ?disk_placement.DefaultDiskBudget;

/// What a model's prefix-cache attach is sized from: the launch's cache settings, read alike by the load and by a
/// later re-arm of a tier the load declined.
pub const CacheAttach = struct {
    capacity: u32,
    ram_enabled: bool,
    mem_bytes: u64,
    mem_resolver: ?*const fn (*model_mod.ModelConfig, u64, BudgetRevise, *u64) u64,
    disk_resolver: ?DiskResolver,
    ssm_checkpoint_stride: u32,
    ssm_checkpoint_max: u32,
    /// How a re-arm reads the cache volume's free space.
    space_probe: disk_placement.SpaceProbeFn = disk_placement.volumeSpaceNear,
};

pub const AttachMode = enum { load, rearm };

/// Brings up the model's SSD tier and the hot prefix cache hanging off it, and bills the tier on the config.
/// `entry` has its config, path and handle; `disk_bytes` is the SSD ask. Infallible, as the load calls it after the
/// entry took its pointers: a tier that fails to come up is declined. A re-arm of a declined tier logs nothing when it
/// fails and leaves the config declined; one that finds the cache built (a RAM tier) attaches the tier to it.
pub fn attachPrefixCache(allocator: std.mem.Allocator, io: std.Io, entry: *LoadedModel, p: CacheAttach, disk_bytes: u64, mode: AttachMode) void {
    const config = entry.config.?;
    const xfm: ?*trunk.Trunk = if (entry.handle) |h| arch_handle.trunk(h) else null;
    const failed: log.Level = if (mode == .rearm) .debug else .warn;
    // Per-model hot prefix cache (Plan 03 → Plan 05 move). Hybrid recurrent
    // archs are accepted iff `ssm_checkpoint_stride > 0` (Phase 1 of the
    // performance plan): with per-stride SSM checkpoints we can rewind both
    // KV and SSM to a snapshotted prefix; without them, divergence forces a
    // full reset, so we keep the legacy single-slot path for hybrid.
    const enable_ssm_cps = p.ssm_checkpoint_stride > 0;
    var ram_prefix_cache = p.ram_enabled;
    // Phase 3 persists hybrid recurrent state too: the disk tier is allowed whenever the RAM tier
    // accepts the arch — pure-attention always, hybrid iff SSM checkpoints are enabled.
    const has_ssm_layers = config.full_attention_interval > 0;
    const disk_ok = !has_ssm_layers or enable_ssm_cps;
    const cache_applies = p.capacity > 0 and
        prefix_cache_mod.HotPrefixCache.shouldUse(config, enable_ssm_cps);
    // The SSD tier comes up BEFORE anything is sized for it: whether this model has one decides its
    // RAM semantics (SSD-first or not), its bills and its checkpoint capture. A tier that was wanted
    // and did not come up (no room, an unreadable fingerprint, a failed init) is recorded on the config,
    // so every bill reads the same answer as `--prefix-cache-disk off`.
    var disk_tier: ?kv_disk_cache.DiskTier = null;
    if (mode == .load and p.capacity > 0 and disk_bytes == 0) {
        const ask = bills.diskAsk();
        var off_buf: [96]u8 = undefined;
        if (ask.explicit()) log.info("{s}\n", .{disk_placement.diskOffLine(&off_buf, 0, "", ask.sourceName())});
    }
    if (cache_applies and disk_bytes > 0 and disk_ok) attach: {
        const layout = diskLayoutKey(allocator, config, entry.path, xfm) catch |err| {
            log.atLevel(failed, "[disk-cache] fingerprint failed: {s} — persistence off for this model\n", .{@errorName(err)});
            break :attach;
        };
        defer if (layout) |l| allocator.free(l);
        const fp = disk_placement.modelFingerprintFor(allocator, io, entry.path, layout, config.overrides.yarn_factor) catch |err| {
            log.atLevel(failed, "[disk-cache] fingerprint failed: {s} — persistence off for this model\n", .{@errorName(err)});
            break :attach;
        };
        defer allocator.free(fp);
        const base = disk_placement.defaultBaseDir(allocator) catch break :attach;
        defer allocator.free(base);
        const plan: disk_placement.DefaultDiskBudget = if (p.disk_resolver) |resolve|
            resolve(config, base, disk_placement.tierBytes(io, base, fp), mode == .rearm) orelse break :attach
        else
            .{ .bytes = disk_bytes, .bound = .flag, .cap = disk_bytes };
        disk_tier = kv_disk_cache.DiskTier.initWith(
            allocator,
            io,
            base,
            fp,
            plan.bytes,
            kv_disk_cache.DEFAULT_CHUNK_TOKENS,
            .{ .defer_budget = true },
        ) catch |err| {
            log.atLevel(failed, "[disk-cache] init failed: {s} — persistence off for this model\n", .{@errorName(err)});
            break :attach;
        };
        disk_tier.?.operator_cap = plan.cap;
    }
    var spec_failed = false;
    if (disk_tier) |*tier| {
        prefix_arch.setDiskGrownSpec(allocator, config, tier) catch |err| {
            log.atLevel(failed, "[disk-cache] init failed: {s} — persistence off for this model\n", .{@errorName(err)});
            tier.deinit();
            spec_failed = true;
        };
    }
    if (spec_failed) disk_tier = null;
    if (mode == .rearm and disk_tier == null) return;
    config.prefix_cache_disk_declined = disk_bytes > 0 and disk_tier == null;
    const disk_prefix_cache = disk_tier != null;
    if (cache_applies and ram_prefix_cache) if (xfm) |x| if (prefix_arch.ramHoldsNoState(x)) {
        if (!disk_prefix_cache) {
            log.info("[prefix-cache] {s} restores a prompt only from the SSD tier, which is off: it keeps no RAM prefix entries\n", .{config.model_type});
        }
        ram_prefix_cache = false;
    };
    const traits = prefix_arch.traits(config, ram_prefix_cache);
    if (disk_tier) |*tier| {
        tier.cp_thin = traits.disk_cp_thin;
        tier.ssm_max_per_entry = traits.disk_ssm_max_per_entry;
        if (prefix_cache_mod.ssdFirstActive(config, true, ram_prefix_cache)) {
            tier.hold_stride = ssdHoldStride(config, p.ssm_checkpoint_stride);
        }
        // Now that `grown` (`setDiskGrownSpec`) and `hold_stride` are configured, enforce the startup cap so
        // off-grid points are thinned on the true grid before any whole conversation is evicted.
        tier.enforceBudget();
    }
    if (cache_applies and (ram_prefix_cache or disk_prefix_cache)) {
        if (entry.prefix_cache == null) {
            // The weights are resident here, so the resolver's active-memory read
            // is honest; the raw launch budget never reaches initWithMem (a 40 GB
            // cap beside a ~70 GB pack was the 2026-08-30 uncatchable Metal OOM).
            // Disk-only mode retains no reusable KV in RAM, so it asks for no RAM budget.
            var ssd_idle_mem: u64 = 0;
            const clamped_prefix_mem = hotCacheMemForLoad(ram_prefix_cache, p.mem_resolver, config, p.mem_bytes, &ssd_idle_mem);
            if (ram_prefix_cache) {
                // On an SSD-first arch `--prefix-cache-mem` is the idle allowance beside the live session.
                const ram_bytes = if (prefix_cache_mod.ssdFirstActive(config, disk_prefix_cache, ram_prefix_cache)) ssd_idle_mem else clamped_prefix_mem;
                log.info("Allocating {d:.1} GB RAM for the prefix cache (--prefix-cache-mem)\n", .{@as(f64, @floatFromInt(ram_bytes)) / (1024.0 * 1024.0 * 1024.0)});
            }
            entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(
                allocator,
                if (ram_prefix_cache) config.max_concurrent else 0,
                clamped_prefix_mem,
            );
            entry.prefix_cache.?.qsa_history_required = traits.qsa_history_required;
            // Checkpoint-retention arch gate, mirrored once: `HotPrefixCache`/`DiskTier` never
            // see a ModelConfig. The ungated value names the previous behaviour at each site.
            entry.prefix_cache.?.cp_thin = traits.ram_cp_thin;
            entry.prefix_cache.?.ssd_idle_mem = ssd_idle_mem;
        } else if (ram_prefix_cache and mode == .rearm) {
            // The RAM cache was built while the SSD tier was declined (so `ssd_idle_mem` resolved to 0 under
            // non-SSD-first semantics). Re-resolve now that `prefix_cache_disk_declined` is cleared so SSD-first
            // `spillIdleEntries` keeps the configured `--prefix-cache-mem` idle allowance.
            const hc = &entry.prefix_cache.?;
            var ssd_idle_mem: u64 = 0;
            const budget = if (p.mem_resolver) |resolve|
                resolve(config, p.mem_bytes, .{ .exclude_bytes = hc.residentBytes(), .quiet = true }, &ssd_idle_mem)
            else
                p.mem_bytes;
            hc.setBudget(budget);
            hc.ssd_idle_mem = ssd_idle_mem;
            hc.qsa_history_required = traits.qsa_history_required;
            hc.cp_thin = traits.ram_cp_thin;
            @import("static_bill.zig").syncParked(entry);
        }
        if (ram_prefix_cache) entry.prefix_cache.?.setMaxEntries(config.max_concurrent);
        // On the ledger a session a request stays in RAM for its next turn, as parked bytes admission takes back.
        entry.prefix_cache.?.session_floor = if (config.static_ledger != null) config.max_concurrent else 1;
        if (disk_tier) |tier| {
            entry.prefix_cache.?.disk = tier;
            // Published at attach: a model owns its namespace while it loads, before the publisher reads it ready.
            const d = &entry.prefix_cache.?.disk.?;
            entry.disk_stats.publish(.{ .budget = d.max_bytes, .namespace = disk_placement.namespaceOfRoot(d.root, d.private_root) });
        }
        entry.prefix_cache.?.arrays_on = prefix_arch.arraysOn(config);
        if (entry.prefix_cache.?.disk) |*d| d.arrays_on = entry.prefix_cache.?.arrays_on;
        // SSD-first: arch + env switch + a live disk tier (attached above); without one qwen4_exp takes the RAM arm.
        entry.prefix_cache.?.ssd_first = prefix_cache_mod.ssdFirstActive(
            config,
            entry.prefix_cache.?.disk != null,
            ram_prefix_cache,
        );
        // Every tier writes off the inference thread, so a commit lands whole after the response.
        if (entry.prefix_cache.?.disk) |*d| {
            d.writer_permit_bytes = server_state.disk_writer_permit_bytes;
            d.enableBackgroundWriter();
        }
        if (entry.prefix_cache.?.ssd_first) {
            entry.prefix_cache.?.disk.?.ssd_first = true;
            // The grid its prefills checkpoint on (`bills.walkStrideBase`); only an arch that holds its points off
            // it in RAM has a budget for them.
            entry.prefix_cache.?.disk.?.hold_stride = ssdHoldStride(config, p.ssm_checkpoint_stride);
            if (traits.holds_off_grid_points) {
                entry.prefix_cache.?.disk.?.held_cap = @import("bills.zig").heldPointsBudget(config);
                entry.prefix_cache.?.disk.?.held_slack = @import("bills.zig").heldPointBytes(config);
            }
            // Startup sweep of strays + root-wide LRU across sibling fingerprints.
            entry.prefix_cache.?.disk.?.sweepSiblings();
        }
        entry.ssm_checkpoint_stride = p.ssm_checkpoint_stride;
        const cp_max = prefix_arch.checkpointMax(config, p.ssm_checkpoint_max);
        entry.ssm_checkpoint_max = cp_max;
        // The cache re-applies the cap after a replace-path merge; without this
        // it defaults to 0 (unlimited) and multi-turn entries grow unbounded.
        entry.prefix_cache.?.ssm_checkpoint_max = cp_max;
    }
}

/// Attaches the SSD tier a load declined, on the inference thread with no request holding the model: the tier, the
/// cache that hangs off it if the load built none, and the bill, which reads `prefix_cache_disk_declined`. Quiet
/// until it arms; true when it did. A non-explicit ask waits for the volume to leave room above the reserve.
pub fn rearmDiskTier(allocator: std.mem.Allocator, io: std.Io, entry: *LoadedModel, p: CacheAttach, why: []const u8) bool {
    const config = entry.config orelse return false;
    if (!config.prefix_cache_disk_declined) return false;
    const ask = bills.diskAsk();
    if (ask.bytes == 0) return false;
    if (!ask.explicit()) {
        const base = disk_placement.defaultBaseDir(allocator) catch return false;
        defer allocator.free(base);
        if (p.space_probe(base)) |v| if (disk_placement.freeDiskRoom(v.free) == 0) return false;
    }
    attachPrefixCache(allocator, io, entry, p, ask.bytes, .rearm);
    if (config.prefix_cache_disk_declined) return false;
    const d = &entry.prefix_cache.?.disk.?;
    log.info("[disk-cache] re-armed ({s}): {d:.1} GB at {s}\n", .{ why, @as(f64, @floatFromInt(d.max_bytes)) / (1024.0 * 1024.0 * 1024.0), d.root });
    return true;
}

/// Phase A1 → Plan 05: do the full model load on the inference thread.
/// mlx ops here bind to this thread's GPU stream from t0; subsequent
/// forwards stay on the same thread.
///
/// `params` is duck-typed (`anytype`): both `LoadParams` (startup) and
/// `*LoadRequest` (on-demand) supply the same field set — `entry`,
/// `config`/`tok`/`chat_config` (heap pointers), `model_dir`,
/// `drafter_dir`, `load_vision`, `warmup_eager`, `kv_quant`,
/// `prefix_cache_capacity`, `prefix_cache_mem_bytes`. The function reads them by name.
///
/// On any error the partial state has already been freed via errdefer; the
/// caller decides how to surface (startup → recordLoadError + signal
/// started; on-demand → req.outcome + done broadcast).
/// The MLX message behind a failed load step, for its log line.
fn latchedCause(buf: *[512]u8) []const u8 {
    return mlx.peekErrorMessage(buf) orelse "no MLX message";
}

/// An MLX error the load raised and nothing handled is said once and cleared, so it cannot become the first request's
/// `MlxFailure`. A step whose result matters returns `error.MlxError` through `mlx.check` and stops the load; what is
/// latched here came from a call nobody checked, after the weights bound and the warmups ran.
fn settleLoadLatch(had_error: bool) void {
    if (had_error) return; // raised before the load began: it belongs to someone else
    var buf: [512]u8 = undefined;
    const msg = mlx.takeError(&buf) orelse return;
    log.warn("[load] MLX raised an error nothing handled during the load; cleared so the first request does not fail on it: {s}\n", .{msg});
}

/// `Trunk.init` for a caller that bills from its own copy of the config: the copy takes what the load decided.
pub fn initTrunk(io: std.Io, allocator: std.mem.Allocator, config: *model_mod.ModelConfig, weights: *Weights) !Trunk {
    const t = try Trunk.init(io, allocator, config.*, weights);
    arch_config.adoptLoaded(config, &t.config);
    config.affine_prefill = t.config.affine_prefill;
    return t;
}

/// Clears `keeps_tower` across the load's live `ModelConfig` copies when `VisionEncoder.init` degrades on
/// `error.MissingVisionWeights` so ledger planning (`Hy4TowerUnbilled`) and tower billing match `vision_ptr == null`.
pub fn clearMissingVisionTower(config: *ModelConfig, trunk_config: *ModelConfig) void {
    config.keeps_tower = false;
    trunk_config.keeps_tower = false;
}

/// Opens the single-pass `CheckpointCatalog` once for a load or cold-load gate. Returns null when
/// `model_dir` cannot be opened up front so earlier refusal paths keep their exact error precedence
/// and real weight readers surface the underlying filesystem/header error directly.
pub fn openLoadCatalog(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig) ?CheckpointCatalog {
    return CheckpointCatalog.openWithOptions(allocator, io, model_dir, .{
        .scan_subdirs = config.pack_revision != null,
        .tolerate_bad_index = config.expert_layout != .exl3_k4,
    }) catch null;
}

/// Thread-scoped single-pass `CheckpointCatalog` handle shared by all four load entrypoints
/// (`serve`, `offline`, `kld`, `contract_test`). Must be initialized in place via `enter()` so the
/// thread-local catalog pointer remains valid until `deinit()`.
pub const LoadCatalogScope = struct {
    owned: ?CheckpointCatalog = null,
    active: ?*const CheckpointCatalog = null,
    scope: ?CheckpointCatalog.Scope = null,

    pub fn enter(
        self: *LoadCatalogScope,
        io: std.Io,
        allocator: std.mem.Allocator,
        model_dir: []const u8,
        config: *const ModelConfig,
        borrowed: ?*const CheckpointCatalog,
    ) void {
        self.owned = if (borrowed == null) openLoadCatalog(io, allocator, model_dir, config) else null;
        self.active = borrowed orelse if (self.owned) |*c| c else null;
        self.scope = if (self.active) |c| c.enter() else null;
    }

    pub fn deinit(self: *LoadCatalogScope) void {
        if (self.scope) |s| s.end();
        self.scope = null;
        if (self.owned) |*c| c.deinit();
        self.owned = null;
        self.active = null;
    }
};

/// Temporarily applies a resolved `overrides.mtp` flag on `config` during weight loading and `initTrunk`,
/// then restores the original setting on scope exit (including early errors) without copying `ModelConfig`.
pub const ScopedMtpOverride = struct {
    config: *ModelConfig,
    saved: ?bool,

    pub fn enter(config: *ModelConfig, resolved_on: bool) ScopedMtpOverride {
        const saved = config.overrides.mtp;
        config.overrides.mtp = resolved_on;
        return .{ .config = config, .saved = saved };
    }

    pub fn end(self: ScopedMtpOverride) void {
        self.config.overrides.mtp = self.saved;
    }
};

/// Distinguishes the four load entrypoints sharing `model_load`'s core loading and runtime setup primitives.
pub const LoadProfile = enum {
    serve,
    offline,
    kld,
    contract_test,

    pub fn compileSet(self: LoadProfile) arch_state.CompileSet {
        return switch (self) {
            .serve, .contract_test => .all,
            .offline, .kld => .gates,
        };
    }

    pub fn publishesEngine(self: LoadProfile) bool {
        return switch (self) {
            .serve, .contract_test => true,
            .offline, .kld => false,
        };
    }

    pub fn appliesWiredPolicy(self: LoadProfile) bool {
        return switch (self) {
            .serve, .offline, .kld => true,
            .contract_test => false,
        };
    }

    pub fn appliesHeadKvQuant(self: LoadProfile) bool {
        return switch (self) {
            .serve, .offline => true,
            .kld, .contract_test => false,
        };
    }
};

pub const TrunkCoreArgs = struct {
    profile: LoadProfile,
    model_dir: []const u8,
    config: *ModelConfig,
    catalog: ?*const CheckpointCatalog = null,
    load_vision: bool = false,
    /// When set, temporarily scopes `config.overrides.mtp` during weight load + `initTrunk` and restores
    /// the original value on both `config` and `out_xfm.config` (including on early errors).
    mtp_override: ?bool = null,
    /// Optional callback invoked after `resolveWeightPrefix` and immediately before `initTrunk`
    /// (used by serving loads to settle async `cooler_pipelines.Plan` before Metal setup kernels).
    on_before_trunk: ?*const fn (ctx: *anyopaque) void = null,
    on_before_trunk_ctx: ?*anyopaque = null,
    out_weights: *Weights,
    out_xfm: *Trunk,
};

/// Unified core trunk load shared by serving, offline single-prompt, KLD scoring, and contract tests:
/// opens/reuses a single-pass `CheckpointCatalog`, loads weights, resolves weight prefix, runs any
/// pre-trunk hook, builds `Trunk` (adopting loaded config fields), and publishes the expert engine.
pub fn loadTrunkCore(io: std.Io, allocator: std.mem.Allocator, args: TrunkCoreArgs) !void {
    var cat_scope: LoadCatalogScope = .{};
    cat_scope.enter(io, allocator, args.model_dir, args.config, args.catalog);
    defer cat_scope.deinit();

    const saved_mtp = args.config.overrides.mtp;
    const mtp_scope: ?ScopedMtpOverride = if (args.mtp_override) |on| ScopedMtpOverride.enter(args.config, on) else null;
    defer if (mtp_scope) |s| s.end();

    args.out_weights.* = if (cat_scope.active) |c|
        try model_mod.loadWeightsForConfigWithCatalog(io, allocator, c, args.config, args.load_vision)
    else
        try model_mod.loadWeightsForConfig(io, allocator, args.model_dir, args.config, args.load_vision);
    errdefer args.out_weights.deinit();

    model_mod.resolveWeightPrefix(args.config, args.out_weights);

    if (args.on_before_trunk) |cb| cb(args.on_before_trunk_ctx.?);

    const build_clock: ?load_clock.Outer = if (args.profile == .serve) load_clock.outer() else null;
    args.out_xfm.* = try initTrunk(io, allocator, args.config, args.out_weights);
    errdefer args.out_xfm.deinit();
    if (args.mtp_override != null) {
        args.out_xfm.config.overrides.mtp = saved_mtp;
    }
    if (build_clock) |bc| load_clock.buildDone(bc);
    if (args.profile.publishesEngine()) publishEngine(args.out_xfm, args.config);
}

/// Binds tokenizer stop tokens, chat template facts, segment cache, and reserved-token suppression mask
/// onto `config`/`tok`/`xfm`. Shared by serve and offline single-prompt loads.
pub fn bindTokenizerRuntime(config: *ModelConfig, tok: *Tokenizer, chat_config: *const ChatConfig, xfm: *Trunk) !void {
    config.mergeTokenizerStops(tok);
    try tok.bindTemplate(chat_config.printedFacts(), config.eosTokenSlice(), &.{ config.image_token_id, config.video_token_id });
    try tok.enableSegmentCache(segment_cache_mod.default_budget);
    sampler.installSuppressMask(xfm, tok);
}

pub const RuntimeSetupArgs = struct {
    profile: LoadProfile,
    config: *const ModelConfig,
    xfm: *Trunk,
    kv_quant: trunk.KVQuantConfig = .dense,
    mtp_head_kv_quant: ?bool = null,
    compile_closures: bool = true,
};

/// Unified post-`initTrunk` runtime setup shared across all four load profiles: KV cache quantization,
/// MTP head KV quant, GPU wired-memory policy, and JIT closure compilation.
pub fn applyRuntimeSetup(args: RuntimeSetupArgs) !void {
    if (args.kv_quant.scheme != .off or args.xfm.cache.config.scheme != args.kv_quant.scheme) {
        try args.xfm.cache.reinit(args.config.num_hidden_layers, args.kv_quant);
    }
    if (args.mtp_head_kv_quant) |flag| Trunk.mtp_head_kv_quant_flag = flag;
    if (args.profile.appliesHeadKvQuant()) {
        try arch_state.applyHeadKvQuant(args.xfm, args.kv_quant);
    }
    if (args.profile.appliesWiredPolicy()) {
        switch (args.profile) {
            .serve => {
                const wired_t0 = load_clock.now();
                logWiredPolicy(mlx.applyWiredPolicy());
                load_clock.wiredDone(wired_t0);
            },
            .offline => {
                if (mlx.applyWiredPolicy()) |limit| log.debug("[wired] limit={d} MB\n", .{limit / (1024 * 1024)});
            },
            .kld => {
                _ = mlx.applyWiredPolicy();
            },
            .contract_test => {},
        }
    }
    if (args.compile_closures) compileClosures(args.xfm, args.profile.compileSet());
}

fn writeRefusalText(buf: ?*[640]u8, len_out: ?*usize, text: []const u8) void {
    const dst = buf orelse return;
    const out = len_out orelse return;
    const n = @min(text.len, dst.len);
    @memcpy(dst[0..n], text[0..n]);
    out.* = n;
}

pub const CheckedBudget = struct {
    budget: SsdBudgetChoice,
    streamed: bool,
};

/// Validates conflicting budget settings, resolves the active streaming budget (CLI > model-settings > none),
/// emits deprecation warnings for legacy `ssd_budget_gb` model settings, and determines whether streaming engages.
pub fn resolveBudgetChecked(
    config: *const ModelConfig,
    memory_budget_tenths: u32,
    ssd_budget_bytes: u64,
    refusal_buf: ?*[640]u8,
    refusal_len: ?*usize,
) error{ConflictingBudgetSettings}!CheckedBudget {
    if (memory_budget_tenths == 0 and ssd_budget_bytes == 0 and config.overrides.budget_settings_conflict) {
        log.err("{s}\n", .{bills.budget_settings_conflict_msg});
        writeRefusalText(refusal_buf, refusal_len, bills.budget_settings_conflict_msg);
        return error.ConflictingBudgetSettings;
    }
    const streaming_budget = resolveBudget(
        memory_budget_tenths,
        ssd_budget_bytes,
        config.overrides.memory_budget_tenths,
        config.overrides.ssd_budget_gb,
        config.supportsExpertStreaming(),
    );
    if (streaming_budget.mode == .weights_only and streaming_budget.origin == .model_settings) {
        log.warnYellow(bills.ssd_budget_setting_deprecated_msg);
    }
    const streamed = expert_stream_mod.expertStreamingEngaged(
        config.supportsExpertStreaming(),
        config.expertStreamingRequired(),
        streaming_budget.bytes,
    );
    return .{ .budget = streaming_budget, .streamed = streamed };
}

pub const StreamingBudgetRequest = struct {
    profile: LoadProfile,
    model_dir: []const u8,
    config: *ModelConfig,
    catalog: ?*const CheckpointCatalog = null,
    budget: SsdBudgetChoice,
    mtp_flag: ?bool = null,
    load_vision: bool = false,
    no_drafter: bool = true,
    drafter_dir: []const u8 = "",
    settle_budget: *bills_machine.SettleBudget,
    /// Bytes ready ledger donors can cede above their seal floors (D90 amendment), credited to RAM-default sizing.
    cedable_bytes: u64 = 0,
    refusal_buf: ?*[640]u8 = null,
    refusal_len: ?*usize = null,
};

pub const ResolvedStreamingPlan = struct {
    budget: SsdBudgetChoice,
    plan: StreamingPlan,
    geom: StreamingGeometry,
    pack: ?StreamingPack = null,
    weights_budget: u64,
    resident_bytes: u64,
    assistant_bytes: u64,
    expert_source_assigned: bool,
};

/// Shared streaming-budget solver used by both serving loads (`doLoadOnInferenceThread`) and KLD scoring
/// (`kld.loadModel`). Computes `StreamingGeometry` once from the active `CheckpointCatalog`, resolves RAM defaults,
/// solves `--memory-budget-gb` or legacy `--ssd-budget-gb`, logs origin/breakdown lines, applies the plan onto
/// `req.config`, and assigns `expert_source_dir` if unset.
pub fn resolveStreamingBudgetPlan(
    io: std.Io,
    allocator: std.mem.Allocator,
    req: StreamingBudgetRequest,
) !ResolvedStreamingPlan {
    var budget = req.budget;
    const tier = ramDefaultTierFor(req.config);
    try requireBudgetSource(budget, tier);

    if (req.profile == .kld) {
        const mtp = model_settings.MtpChoice.resolve(req.mtp_flag, req.config.overrides.mtp, false);
        switch (expert_stream_mod.mtpUnderStreaming(mtp.on, mtp.source == .model_settings, mtp.source == .default, false)) {
            .keep, .refuse => {
                log.err("[expert-stream] KLD scoring under expert streaming runs without the MTP head; drop --mtp\n", .{});
                return error.ExpertStreamingMtpUnsupported;
            },
            .drop_settings => {
                log.info("[expert-stream] model-settings mtp=true ignored: {s}\n", .{expert_stream_mod.MTP_UNSUPPORTED});
                req.config.overrides.mtp = false;
            },
            .drop_default, .off => {},
        }
    } else {
        const mtp = mtpChoiceFor(req.mtp_flag, req.config);
        const head_supported = if (req.catalog) |c|
            streamedHeadSupportedFromCatalog(io, allocator, c, req.config)
        else
            streamedHeadSupportedAt(io, allocator, req.config, req.model_dir);
        switch (mtpStreamingVerdict(mtp, head_supported)) {
            .refuse => {
                log.err("[expert-stream] {s}; MTP is on ({s}), pass --no-mtp\n", .{ expert_stream_mod.MTP_UNSUPPORTED, mtp.sourceName() });
                return error.ExpertStreamingMtpUnsupported;
            },
            .keep => {
                log.info("[expert-stream] MTP head resident ({s}); routed experts stream\n", .{mtp.sourceName()});
                req.config.stream_mtp_head = true;
            },
            .drop_settings => {
                log.info("[expert-stream] model-settings mtp=true ignored: {s}\n", .{expert_stream_mod.MTP_UNSUPPORTED});
                req.config.overrides.mtp = false;
            },
            .drop_default, .off => {},
        }
    }

    const assistant_bytes: u64 = if (req.profile == .serve)
        try streamedAssistantBytes(io, allocator, req.config, req.no_drafter, req.drafter_dir, req.model_dir)
    else
        0;
    const geom = blk: {
        const span = load_clock.beginCatalog();
        defer span.end();
        break :blk if (req.catalog) |c|
            try computeStreamingGeometry(io, allocator, c, req.config)
        else
            try computeStreamingGeometryForDir(io, allocator, req.model_dir, req.config);
    };
    budget = try withRamDefaultFromGeometryWithCedable(io, req.config, &geom, budget, tier, req.load_vision, assistant_bytes, req.settle_budget, req.cedable_bytes);
    var planned_pack: ?StreamingPack = null;
    var origin_buf: [160]u8 = undefined;
    const mtp_on = if (req.profile == .kld) false else mtpChoiceFor(req.mtp_flag, req.config).on;
    const resolved_stream: struct { plan: StreamingPlan, weights_budget: u64 } = if (budget.mode == .total_memory) blk: {
        const pack = packFromGeometry(&geom, req.config, assistant_bytes);
        planned_pack = pack;
        const solved = try solveMemoryBudgetForPack(&pack, budget.bytes, req.load_vision, 0, mtp_on);
        switch (solved) {
            .too_small => |ts| {
                const src: bills_refusal.BudgetSource = switch (budget.origin) {
                    .flag => .flag,
                    .ram_default => .ram_default,
                    .model_settings, .none => .setting,
                };
                var text_buf: [640]u8 = undefined;
                if (ts.below_vision) {
                    const text = memoryBudgetVisionRefusal(&text_buf, budget.tenths, pack.split.vision, ts.min_tenths, src);
                    log.err("{s}\n", .{text});
                    writeRefusalText(req.refusal_buf, req.refusal_len, text);
                    return error.SsdBudgetBelowVision;
                }
                const smaller_exists = if (req.profile == .serve) smallerPackOf(req.model_dir) == .exists else false;
                const text = bills_refusal.memoryBudgetBelowText(&text_buf, budget.tenths, .{
                    .min_tenths = ts.min_tenths,
                    .total_need_bytes = ts.floor.total_need_bytes,
                    .weights_and_scratch_bytes = ts.floor.weights_budget_bytes -| ts.floor.cache_bytes,
                    .cache_floor_bytes = ts.floor.cache_bytes,
                    .serving_bytes = ts.floor.serving_bytes,
                }, src, smaller_exists);
                log.err("{s}\n", .{text});
                writeRefusalText(req.refusal_buf, req.refusal_len, text);
                return error.SsdBudgetBelowResident;
            },
            .fits => |ev| {
                log.info("{s}\n", .{budgetOriginLine(&origin_buf, budget, if (ev.plan.resolved.ledger) |led| led.resident else false)});
                var bd_buf: [512]u8 = undefined;
                log.info("{s}\n", .{memoryBudgetBreakdownLine(&bd_buf, budget.tenths, ev.plan, ev.breakdown)});
                var td_buf: [256]u8 = undefined;
                if (residentContextTradeDownLine(&td_buf, budget.tenths, budget.bytes, ev)) |td| log.info("{s}\n", .{td});
                break :blk .{ .plan = ev.plan, .weights_budget = ev.breakdown.weights_budget_bytes };
            },
        }
    } else blk: {
        const p = planFromGeometry(&geom, req.config, budget.bytes, req.load_vision, assistant_bytes, true) catch |e| {
            if (e == error.SsdBudgetBelowResident) {
                var text_buf: [512]u8 = undefined;
                const text = ssdBudgetBelowRefusalFromGeometry(&text_buf, req.config, &geom, req.model_dir, budget, req.load_vision, assistant_bytes);
                log.err("{s}\n", .{text});
                writeRefusalText(req.refusal_buf, req.refusal_len, text);
            }
            return e;
        };
        var kept_buf: [48]u8 = undefined;
        log.info("{s}\n", .{budgetOriginLine(&origin_buf, budget, if (p.resolved.ledger) |led| led.resident else false)});
        if (req.profile == .serve) {
            if (p.resolved.ledger) |led| log.info("[expert-stream] ssd budget {d} GiB: trunk {d:.2} GB, mtp {d:.2} GB, vision {d:.2} GB, workspace {d:.2} GB, selected {d:.2} GB, bounce {d:.2} GB, mlx pool {d:.2} GB{s} -> expert cache {d:.2} GB = {d} slots/layer{s}\n", .{
                led.budget_bytes >> 30,
                @as(f64, @floatFromInt(led.trunk_bytes)) / 1e9,
                @as(f64, @floatFromInt(led.mtp_bytes)) / 1e9,
                @as(f64, @floatFromInt(led.vision_bytes)) / 1e9,
                @as(f64, @floatFromInt(led.workspace_bytes)) / 1e9,
                @as(f64, @floatFromInt(led.selected_bytes)) / 1e9,
                @as(f64, @floatFromInt(led.bounce_bytes)) / 1e9,
                @as(f64, @floatFromInt(led.pool_bytes)) / 1e9,
                if (led.kept_bytes > 0) std.fmt.bufPrint(&kept_buf, ", kept scales {d:.2} GB", .{@as(f64, @floatFromInt(led.kept_bytes)) / 1e9}) catch unreachable else "",
                @as(f64, @floatFromInt(led.cache_bytes)) / 1e9,
                p.cache.slots_per_layer,
                if (led.resident) ", every routed expert resident" else "",
            });
        }
        break :blk .{ .plan = p, .weights_budget = budget.bytes };
    };

    const plan = resolved_stream.plan;
    const effective_weights_budget = resolved_stream.weights_budget;
    applyStreamingPlan(req.config, plan, effective_weights_budget);
    if (budget.mode == .total_memory) req.config.expert_memory_budget_tenths = budget.tenths;
    var expert_source_assigned = false;
    if (req.config.expert_source_dir == null) {
        req.config.expert_source_dir = try allocator.dupe(u8, req.model_dir);
        expert_source_assigned = true;
    }
    return .{
        .budget = budget,
        .plan = plan,
        .geom = geom,
        .pack = planned_pack,
        .weights_budget = effective_weights_budget,
        .resident_bytes = plan.split.trunk +| plan.split.mtp +| plan.split.vision,
        .assistant_bytes = assistant_bytes,
        .expert_source_assigned = expert_source_assigned,
    };
}

/// Value-owned transaction owning all transient and staged resources of an in-flight serving load.
/// Replaces scattered `errdefer`s with a single deterministic `errdefer txn.rollback();` tearing down
/// acquired resources in reverse dependency order, and a single infallible `commit()` transferring
/// ownership onto `LoadedModel` and disarming rollback.
pub const LoadTransaction = struct {
    allocator: std.mem.Allocator,
    config: *ModelConfig,
    own_load: bool,
    engine_before: static_bill.Before,
    static_bill_open: bool = true,
    pool_capped: bool = false,
    expert_source_assigned: bool = false,
    drafter_path_owned: []u8 = &[_]u8{},
    cooler_load_entered: bool = false,
    cooler_manifest_settled: bool = false,
    pipelines: ?@import("arch/cooler_pipelines.zig").Plan = null,
    weights_ptr: ?*Weights = null,
    xfm_ptr: ?*Trunk = null,
    vision_ptr: ?*VisionEncoder = null,
    dflash_ptr: ?*DflashModel = null,
    aux_head: ?*anyopaque = null,
    /// Donor ledgers that ceded budget room to admit this load (`errdefer txn.rollback()` restores them via
    /// `restoreCeded`; `commit()` disarms restoration).
    ceded: [16]CededDonor = undefined,
    ceded_len: usize = 0,
    committed: bool = false,
    /// Optional trace sink for deterministic rollback-order unit tests (null in production).
    rollback_trace: ?*RollbackTrace = null,

    pub const CededDonor = struct {
        ledger: *ledger_mod.Ledger,
        bytes: u64,
    };

    pub const RollbackStep = enum {
        aux_head,
        dflash,
        vision,
        trunk,
        weights,
        pipelines,
        cooler_abort,
        pool_cap,
        expert_source_dir,
        drafter_path,
        static_bill,
        ceded_restore,
    };

    pub const RollbackTrace = struct {
        steps: [16]RollbackStep = undefined,
        len: usize = 0,

        pub fn record(self: *RollbackTrace, step: RollbackStep) void {
            if (self.len < self.steps.len) {
                self.steps[self.len] = step;
                self.len += 1;
            }
        }

        pub fn slice(self: *const RollbackTrace) []const RollbackStep {
            return self.steps[0..self.len];
        }
    };

    pub const CommitArgs = struct {
        entry: *LoadedModel,
        tok: *Tokenizer,
        chat_config: *ChatConfig,
        drafter_block_size: u32,
        mtp_enabled: bool,
        mtp_depth: u32,
        mtp_cost_profile: mtp_mod.MtpCostProfile,
    };

    pub fn init(allocator: std.mem.Allocator, config: *ModelConfig, own_load: bool) LoadTransaction {
        return .{
            .allocator = allocator,
            .config = config,
            .own_load = own_load,
            .engine_before = static_bill.Before.now(),
        };
    }

    /// True when `l` can be tracked in `ceded` without overflowing the fixed rollback table.
    pub fn canRecordCeded(self: *const LoadTransaction, l: *const ledger_mod.Ledger) bool {
        if (self.ceded_len < self.ceded.len) return true;
        for (self.ceded[0..self.ceded_len]) |c| {
            if (c.ledger == l) return true;
        }
        return false;
    }

    /// Records `bytes` ceded by `l` so `rollback()` restores them if this load fails before `commit()`.
    pub fn recordCeded(self: *LoadTransaction, l: *ledger_mod.Ledger, bytes: u64) void {
        if (bytes == 0) return;
        for (self.ceded[0..self.ceded_len]) |*c| {
            if (c.ledger == l) {
                c.bytes +|= bytes;
                return;
            }
        }
        if (self.ceded_len < self.ceded.len) {
            self.ceded[self.ceded_len] = .{ .ledger = l, .bytes = bytes };
            self.ceded_len += 1;
        }
    }

    /// Arms Cooler pool/manifest abort on rollback once the load enters GPU/pipeline bring-up,
    /// so early CPU-side refusals (launch flags, budget, preflight) never touch Metal pool state.
    pub fn armCoolerAbort(self: *LoadTransaction) void {
        self.cooler_load_entered = true;
    }

    pub fn settlePipelines(self: *LoadTransaction) void {
        self.cooler_load_entered = true;
        self.cooler_manifest_settled = true;
        if (self.pipelines) |*p| _ = p.await();
    }

    fn settlePipelinesCb(ctx: *anyopaque) void {
        const self: *LoadTransaction = @ptrCast(@alignCast(ctx));
        self.settlePipelines();
    }

    pub fn deinitPipelines(self: *LoadTransaction) void {
        if (self.pipelines) |*p| {
            p.deinit();
            self.pipelines = null;
        }
    }

    /// Loads `Weights` + `Trunk` directly against `self.config` (temporarily scoping `overrides.mtp` without
    /// duplicating `ModelConfig`), settling preloaded pipelines right before `initTrunk`.
    pub fn loadTrunk(
        self: *LoadTransaction,
        io: std.Io,
        model_dir: []const u8,
        catalog: ?*const CheckpointCatalog,
        load_vision: bool,
        mtp_override: ?bool,
    ) !void {
        self.cooler_load_entered = true;
        const w = try self.allocator.create(Weights);
        errdefer if (self.weights_ptr == null) self.allocator.destroy(w);
        const x = try self.allocator.create(Trunk);
        errdefer if (self.xfm_ptr == null) self.allocator.destroy(x);
        try loadTrunkCore(io, self.allocator, .{
            .profile = .serve,
            .model_dir = model_dir,
            .config = self.config,
            .catalog = catalog,
            .load_vision = load_vision,
            .mtp_override = mtp_override,
            .on_before_trunk = settlePipelinesCb,
            .on_before_trunk_ctx = self,
            .out_weights = w,
            .out_xfm = x,
        });
        self.weights_ptr = w;
        self.xfm_ptr = x;
    }

    /// Deterministic reverse-dependency teardown of all staged/transient resources on failure.
    /// Idempotent and no-op once `commit()` has disarmed the transaction.
    pub fn rollback(self: *LoadTransaction) void {
        if (self.committed) return;
        if (self.aux_head) |h| {
            if (self.rollback_trace) |tr| tr.record(.aux_head);
            arch_load.freeHead(self.config, self.allocator, h);
            self.aux_head = null;
        }
        if (self.dflash_ptr) |d| {
            if (self.rollback_trace) |tr| tr.record(.dflash);
            d.deinit();
            self.allocator.destroy(d);
            self.dflash_ptr = null;
        }
        if (self.vision_ptr) |v| {
            if (self.rollback_trace) |tr| tr.record(.vision);
            v.deinit();
            self.allocator.destroy(v);
            self.vision_ptr = null;
        }
        if (self.xfm_ptr) |x| {
            if (self.rollback_trace) |tr| tr.record(.trunk);
            x.deinit();
            self.allocator.destroy(x);
            self.xfm_ptr = null;
        }
        if (self.weights_ptr) |w| {
            if (self.rollback_trace) |tr| tr.record(.weights);
            w.deinit();
            self.allocator.destroy(w);
            self.weights_ptr = null;
        }
        if (self.pipelines != null) {
            if (self.rollback_trace) |tr| tr.record(.pipelines);
            self.deinitPipelines();
        }
        if (self.own_load and self.cooler_load_entered) {
            if (self.rollback_trace) |tr| tr.record(.cooler_abort);
            @import("arch/cooler.zig").abortFailedLoad(self.config, self.cooler_manifest_settled);
            self.own_load = false;
            self.cooler_load_entered = false;
            self.cooler_manifest_settled = false;
        } else if (self.pool_capped) {
            if (self.rollback_trace) |tr| tr.record(.pool_cap);
            arch_serve.unloadModel(self.config);
            self.pool_capped = false;
        }
        if (self.expert_source_assigned) {
            if (self.rollback_trace) |tr| tr.record(.expert_source_dir);
            if (self.config.expert_source_dir) |dir| {
                self.allocator.free(dir);
                self.config.expert_source_dir = null;
            }
            self.expert_source_assigned = false;
        }
        if (self.drafter_path_owned.len > 0) {
            if (self.rollback_trace) |tr| tr.record(.drafter_path);
            self.allocator.free(self.drafter_path_owned);
            self.drafter_path_owned = &[_]u8{};
        }
        if (self.static_bill_open) {
            if (self.rollback_trace) |tr| tr.record(.static_bill);
            static_bill.close(self.config);
            self.static_bill_open = false;
        }
        if (self.ceded_len > 0) {
            if (self.rollback_trace) |tr| tr.record(.ceded_restore);
            for (self.ceded[0..self.ceded_len]) |c| c.ledger.restoreCeded(c.bytes);
            self.ceded_len = 0;
        }
    }

    pub fn deinit(self: *LoadTransaction) void {
        self.rollback();
    }

    /// Infallibly transfers ownership of all staged load resources onto `args.entry`, closes the transient
    /// `pipelines` plan, and disarms rollback.
    pub fn commit(self: *LoadTransaction, args: CommitArgs) void {
        self.deinitPipelines();
        const entry = args.entry;
        if (self.weights_ptr) |w| entry.weights = w;
        if (self.xfm_ptr) |xfm_ptr| {
            entry.handle = arch_handle.adopt(xfm_ptr);
            entry.mtp = generate_mod.MtpHeadRef.fromModel(xfm_ptr, args.mtp_enabled, self.aux_head);
            // Resolve the auto (0) cap here so every downstream reader of
            // `lm.mtp_depth` (server log lines, slot params) sees the real value.
            entry.mtp_depth = generate_mod.Generator.resolveMtpDepthCapForProfile(args.mtp_depth, args.mtp_cost_profile);
            xfm_ptr.spec.mtp_depth_free = generate_mod.Generator.mtpDepthCapFree(args.mtp_depth);
            if (self.aux_head) |h| if (arch_load.headDepthCap(self.config, h)) |cap| {
                entry.mtp_depth = @min(entry.mtp_depth, cap);
                xfm_ptr.spec.mtp_depth_free = @min(xfm_ptr.spec.mtp_depth_free, cap);
            };
            // A round never drafts past the verify rows that stay byte-identical to serial decode.
            const verify_drafts = generate_mod.Generator.mtpVerifyDraftsMax(self.config);
            entry.mtp_depth = @min(entry.mtp_depth, verify_drafts);
            xfm_ptr.spec.mtp_depth_free = @min(xfm_ptr.spec.mtp_depth_free, verify_drafts);
            if (entry.mtp != null and !arch_config.fact(self.config, "no_mtp_head")) log.info("[mtp] depth range {d}..{d} ({s})\n", .{
                depth_bounds.floorFor(depth_bounds.active, entry.mtp_depth),
                entry.mtp_depth,
                if (depth_bounds.active.explicit()) "--mtp-min-depth/--mtp-max-depth" else "default",
            });
        }
        entry.vision_encoder = self.vision_ptr;
        entry.dflash = self.dflash_ptr;
        entry.drafter_block_size = args.drafter_block_size;
        entry.drafter_path = self.drafter_path_owned;
        // Transfer ownership of the heap-allocated CPU state from `params` to
        // the entry. The caller (main.zig) MUST NOT free these — `LoadedModel.deinit`
        // walks them in the same `*X` pointer form they came in.
        entry.releaseRetainedCpuState();
        entry.config = self.config;
        entry.tokenizer = args.tok;
        entry.chat_config = args.chat_config;

        self.weights_ptr = null;
        self.xfm_ptr = null;
        self.vision_ptr = null;
        self.dflash_ptr = null;
        self.aux_head = null;
        self.drafter_path_owned = &[_]u8{};
        self.expert_source_assigned = false;
        self.pool_capped = false;
        self.own_load = false;
        self.cooler_load_entered = false;
        self.cooler_manifest_settled = false;
        self.static_bill_open = false;
        self.ceded_len = 0;
        self.committed = true;
    }
};

/// Pass 1 of donor ceding: atomically cedes idle budget room (`cedableNow`) from ready ledger donors (excluding
/// `exclude_id`) without touching GPU/pool state. Safe both before weight load and right before `static_bill.open`.
fn cedeDonorsIdleOnly(sch: *Scheduler, exclude_id: []const u8, txn: *LoadTransaction, want: u64) u64 {
    if (want == 0) return 0;
    var donors_buf: [16]*LoadedModel = undefined;
    const donors = sch.registry.collectLedgerDonors(exclude_id, &donors_buf);
    var left: u64 = want;
    var total_given: u64 = 0;
    for (donors) |donor| {
        if (left == 0) break;
        const l = (donor.config orelse continue).static_ledger orelse continue;
        if (!txn.canRecordCeded(l)) continue;
        const given = l.cede(left);
        if (given > 0) {
            txn.recordCeded(l, given);
            left -|= given;
            total_given +|= given;
            log.info("[ledger] donor {s} ceded {d} MB (budget now {d} MB, floor {d} MB, context {d} tokens)\n", .{
                donor.id, given >> 20, l.budget() >> 20, l.floorBytes() >> 20, l.context.load(.acquire),
            });
        }
    }
    return total_given;
}

/// Cedes up to `want` bytes from ready ledger donors (excluding `exclude_id`): takes already-idle room (`cedableNow`)
/// across donors first, then flushes donor parked state above seal floor via D86 (`static_bill.cedeFromDonor`,
/// protecting any live slots) only for any remaining shortfall. Records every `(donor, given)` on `txn` so
/// `errdefer txn.rollback()` restores them if this load fails before `commit()`.
/// Call only BEFORE this load allocates Metal/engine buffers, and refresh `txn.engine_before` afterwards when
/// `flushed` is true.
fn cedeDonorsForLoad(sch: *Scheduler, exclude_id: []const u8, txn: *LoadTransaction, want: u64) static_bill.CedeDonorResult {
    if (want == 0) return .{};
    var given = cedeDonorsIdleOnly(sch, exclude_id, txn, want);
    if (given >= want) return .{ .given = given, .flushed = false };
    var donors_buf: [16]*LoadedModel = undefined;
    const donors = sch.registry.collectLedgerDonors(exclude_id, &donors_buf);
    var left: u64 = want - given;
    var flushed = false;
    for (donors) |donor| {
        if (left == 0) break;
        const l = (donor.config orelse continue).static_ledger orelse continue;
        if (!txn.canRecordCeded(l)) continue;
        var protect: slot_admission.EntryIdSet = .{};
        defer protect.deinit(sch.allocator);
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            protect.addLiveExcluding(sch.allocator, sch, @intFromPtr(donor), null) catch {};
        }
        const res = static_bill.cedeFromDonor(donor, left, protect.items());
        if (res.flushed) flushed = true;
        if (res.given > 0) {
            txn.recordCeded(l, res.given);
            left -|= res.given;
            given +|= res.given;
        }
    }
    return .{ .given = given, .flushed = flushed };
}

pub fn doLoadOnInferenceThread(sch: *Scheduler, params: anytype) !void {
    load_clock.begin();
    defer load_clock.end();
    // The tally at both ends of the load: what lies between is the load's own.
    generate_mod.logMlxCalls();
    defer generate_mod.logMlxCalls();
    const had_error_at_start = mlx.errorPending();
    try model_mod.archGate(params.config);
    // A load whose arch brings its own stream is the engine's from here on; the model keeps a hold of its own to its
    // unload.
    const job = JobTurn.begin(null, params.config);
    defer job.end();
    const own_load = job.own;
    var txn = LoadTransaction.init(sch.allocator, params.config, own_load);
    errdefer txn.rollback();

    if (params.config.unsupported_note) |note| log.warn("{s}\n", .{note});
    // Every refusal of this model, a request's included, offers a smaller pack from this one fact.
    params.config.smaller_pack = blk: {
        const catalog = load_clock.beginCatalog();
        defer catalog.end();
        break :blk smallerPackOf(params.model_dir) == .exists;
    };
    var streaming_resident_bytes: ?u64 = null;
    // The waits for memory to come back, here and in the preflight, share one bound.
    var settle_budget: bills_machine.SettleBudget = .{};
    var launch_buf: [384]u8 = undefined;
    if (launchRefusal(&launch_buf, params.config, params.kv_quant, sch.ctx_size_flag)) |r| {
        log.err("{s}\n", .{r.line});
        return r.err;
    }
    logIgnoredSettings(params.config);
    var refusal_buf: [640]u8 = undefined;
    var refusal_len: usize = 0;
    const checked_budget = resolveBudgetChecked(
        params.config,
        params.memory_budget_tenths,
        params.ssd_budget_bytes,
        &refusal_buf,
        &refusal_len,
    ) catch |err| {
        if (@TypeOf(params) == *LoadRequest and refusal_len > 0) params.recordRefusalText(refusal_buf[0..refusal_len]);
        return err;
    };
    // Single-pass CheckpointCatalog opened ONCE per load (or reused from `ensureLoadedOnce`) and scoped
    // onto this thread so every downstream bill, stamp/index check, weight loader, expert store, and aux head reuses it.
    var cat_scope: LoadCatalogScope = .{};
    cat_scope.enter(sch.io, sch.allocator, params.model_dir, params.config, params.catalog);
    defer cat_scope.deinit();
    const load_catalog = cat_scope.active;
    var streaming_geom: ?StreamingGeometry = null;

    const streaming_budget = checked_budget.budget;
    const streamed = checked_budget.streamed;
    const vision_choice = visionChoiceFor(params.config, streamed);
    var load_vision = params.load_vision and vision_choice.on;
    var vision_cost: VisionCost = .{};
    // What the planner resolved, for a refusal that names the budget that fits.
    var planned_resident: u64 = 0;
    var planned_assistant: u64 = 0;
    var planned_pack: ?StreamingPack = null;
    var active_budget = streaming_budget;
    // A resident load keeps the drafting head only where its arch says the pack ships it (`shipsHead`): the default
    // resolves off, an asked-for head the pack lacks is refused by name.
    var head_missing = false;
    if (!streamed) {
        const ships_opt = blk: {
            const catalog = load_clock.beginCatalog();
            defer catalog.end();
            break :blk arch_load.shipsHead(sch.io, sch.allocator, params.config, params.model_dir);
        };
        if (ships_opt) |ships| {
            const mtp = mtpChoiceFor(params.mtp, params.config);
            const head = residentHead(mtp, ships) catch |e| {
                log.err("[mtp] the pack ships no drafting head; MTP is on ({s}), pass --no-mtp\n", .{mtp.sourceName()});
                return e;
            };
            head_missing = head.missing;
            params.config.stream_mtp_head = head.kept;
        }
    }
    if (streamed) {
        refusal_len = 0;
        const rs = resolveStreamingBudgetPlan(sch.io, sch.allocator, .{
            .profile = .serve,
            .model_dir = params.model_dir,
            .config = params.config,
            .catalog = load_catalog,
            .budget = streaming_budget,
            .mtp_flag = params.mtp,
            .load_vision = load_vision,
            .no_drafter = params.no_drafter,
            .drafter_dir = params.drafter_dir,
            .settle_budget = &settle_budget,
            .cedable_bytes = sch.registry.cedableLedgerBytes(params.entry.id),
            .refusal_buf = &refusal_buf,
            .refusal_len = &refusal_len,
        }) catch |err| {
            if (@TypeOf(params) == *LoadRequest and refusal_len > 0) params.recordRefusalText(refusal_buf[0..refusal_len]);
            return err;
        };
        txn.expert_source_assigned = rs.expert_source_assigned;
        // MLX's pool holds nothing under a load that is the engine's: its cap stays the process's, with none to give back.
        if (!own_load) if (rs.plan.resolved.ledger) |led| if (led.pool_bytes > 0) {
            txn.pool_capped = gpu_mem.capMlxPool(led.pool_bytes);
        };
        active_budget = rs.budget;
        streaming_geom = rs.geom;
        planned_pack = rs.pack;
        vision_cost = rs.plan.vision;
        load_vision = rs.plan.vision.on;
        streaming_resident_bytes = rs.resident_bytes;
        planned_resident = rs.resident_bytes;
        planned_assistant = rs.assistant_bytes;
        // Before the streamed fit check, cede unused budget room above ready ledger donors' seal floors (D90
        // amendment) when donors can supply the shortfall so unbudgeted resident -> budgeted/streamed co-loads cleanly.
        // Uses unclamped `RawMemoryReadings.cedeShortfall` so D91/OS-free saturation deficits and `static_bill.open`'s
        // `mlx_cache + engine_before.held.free` term are never lost.
        {
            const mtp_for_fit = mtpChoiceFor(params.mtp, params.config).on;
            const fit_need = bills.expertStreamingFitNeed(params.config, 0, streaming_resident_bytes.?);
            const min_want = @max(fit_need, loadRequirementBytes(params.config, streaming_resident_bytes.?, mtp_for_fit, 0));
            const target_want: u64 = if (active_budget.mode == .total_memory and active_budget.bytes > 0)
                @max(active_budget.bytes, min_want)
            else
                min_want +| bills.ledgerBesideLoadBytes(params.config);
            const is_ledger = bills.ledgerArch(params.config);
            const on_ledger = static_bill.onLedger(params.config, params.warmup_eager);
            for (0..2) |_| {
                const extra_others: u64 = if (on_ledger)
                    (gpu_mem.cacheBytes() -| gpu_mem.engineFree()) +| txn.engine_before.held.free
                else
                    0;
                const raw = bills_machine.RawMemoryReadings.nowFor(is_ledger);
                const cedable = sch.registry.cedableLedgerBytes(params.entry.id);
                const shortfall = raw.cedeShortfall(target_want, extra_others);
                if (shortfall == 0 or cedable == 0) break;
                if (!raw.feasibleWithCedable(min_want, cedable, true)) break;
                const res = cedeDonorsForLoad(sch, params.entry.id, &txn, shortfall);
                if (res.flushed) txn.engine_before = static_bill.Before.now();
                if (res.given == 0) break;
            }
        }
        if (params.expert_cache_fit_resolver) |fit| if (fit(params.config, streaming_resident_bytes.?)) |refused| {
            var refusal = refused.refusal;
            refusal.smaller_pack = smallerPackOf(params.model_dir);
            const ref_readings = bills_machine.FitReadings.nowForWithCedable(bills.ledgerArch(params.config), sch.registry.cedableLedgerBytes(params.entry.id));
            if (active_budget.mode == .total_memory) {
                const fits_t = if (planned_pack) |*pk| memoryBudgetThatFits(active_budget.tenths, pk, load_vision, 0, mtpChoiceFor(params.mtp, params.config).on, ref_readings) else 0;
                refusal.knob = .{ .memory_budget = .{ .tenths = active_budget.tenths, .fits_tenths = fits_t, .from_flag = active_budget.origin == .flag } };
            } else {
                const asked = params.config.expert_ssd_budget_bytes;
                if (asked > 0) {
                    const plan_at = BudgetPlanner{ .io = sch.io, .allocator = sch.allocator, .config = params.config, .model_dir = params.model_dir, .vision = load_vision, .assistant = planned_assistant, .beside = 0, .mtp_on = mtpChoiceFor(params.mtp, params.config).on, .geom = if (streaming_geom) |*g| g else null };
                    refusal.knob = .{ .ssd_budget = .{ .gb = asked >> 30, .fits_gb = bills.streamedBudgetThatFits(asked, 0, LoadPlanner{ .plan = plan_at, .readings = ref_readings }), .from_flag = active_budget.origin == .flag } };
                }
            }
            var text_buf: [2048]u8 = undefined;
            const text = bills_refusal.loadMemoryRefusalText(&text_buf, refusal);
            log.err("{s}\n", .{text});
            if (@TypeOf(params) == *LoadRequest) params.recordRefusalText(text);
            return refused.err;
        };
    } else if (blk: {
        const catalog = load_clock.beginCatalog();
        defer catalog.end();
        break :blk try arch_load.residentLoadBytes(sch.io, sch.allocator, params.model_dir, params.config, load_vision, mtpChoiceFor(params.mtp, params.config).on and !head_missing);
    }) |bytes| {
        streaming_resident_bytes = bytes;
    } else if (model_mod.usesSushiQuantMemoryBill(params.config)) {
        streaming_resident_bytes = if (load_catalog) |c|
            try sushiResidentLoadBytesFromCatalog(c, params.config, load_vision, mtpChoiceFor(params.mtp, params.config).on)
        else
            try sushiResidentLoadBytes(sch.io, sch.allocator, params.model_dir, params.config, load_vision, mtpChoiceFor(params.mtp, params.config).on);
    }
    if (params.config.has_vision) {
        var line_buf: [256]u8 = undefined;
        log.info("{s}\n", .{visionLoadLine(&line_buf, vision_choice, streamed, vision_cost)});
    } else if (model_settings.vision_flag == true) log.warn("[vision] --vision ignored: this checkpoint has no vision tower\n", .{});

    // Resolve the sidecar before preflight so billing and loading see the same dependency.
    const drafter = LoadDrafterDir.resolve(sch.io, sch.allocator, params.config, params.no_drafter or try arch_load.drafterOff(params.config, params.drafter_dir), params.drafter_dir, params.model_dir);
    defer drafter.deinit(sch.allocator);
    var drafter_dir = drafter.dir;
    var prepared_drafter_path: ?[]u8 = null;
    defer if (prepared_drafter_path) |path| sch.allocator.free(path);
    if (drafter.owned != null) log.info("[dflash] auto-detected assistant: {s}\n", .{drafter_dir});
    if (dflash_mod.drafterDepthExplicit() and drafter_dir.len == 0) log.warn("[dflash] --drafter-min-depth/--drafter-max-depth ignored: no drafter is loaded for this model\n", .{});
    if (model_mod.usesSushiQuantMemoryBill(params.config) and drafter_dir.len > 0 and !streamed)
        streaming_resident_bytes = streaming_resident_bytes.? +| try sushiAssistantLoadBytes(sch.io, sch.allocator, drafter_dir);
    try arch_load.drafterChosen(sch.io, sch.allocator, params.config, drafter_dir, params.no_drafter, mtpChoiceFor(params.mtp, params.config).on);
    if (blk: {
        const catalog = load_clock.beginCatalog();
        defer catalog.end();
        break :blk try arch_load.stageDrafter(sch.io, sch.allocator, params.config, params.model_dir, drafter_dir, params.no_drafter);
    }) |assistant_bytes|
        streaming_resident_bytes = streaming_resident_bytes.? +| assistant_bytes;

    params.config.keeps_tower = load_vision and params.config.has_vision;

    // GPU-memory pre-flight (MLX path). A Metal OOM during weight load / warmup
    // is thrown by MLX as a C++ exception that can't be caught across the C ABI,
    // so it terminates the whole process. Refuse the load up front instead, with
    // an actionable error, when free RAM clearly can't hold the weights + warmup
    // headroom — catches the common "restarted before the prior server released
    // its memory" case. Bypass with --skip-mem-preflight.
    if (!scheduler_mod.skipMemPreflight()) {
        const weights_bytes = streaming_resident_bytes orelse modelDiskBytes(sch.io, params.model_dir);
        var reader = PreflightReader{ .io = sch.io, .config = params.config };
        var avail_bytes = reader.read();
        const mtp_on = mtpChoiceFor(params.mtp, params.config).on;
        // Its maximum context is read only by a refusal, which an unread figure never makes.
        var priced = preflightServing(params.config, weights_bytes, mtp_on, reader.last.?, sch.services.storage.load_serving_bill);
        var serving = priced.serving;
        var needed = priced.needed;
        // D90 amendment: if ready ledger donors can cede room above their seal floors to fit this load, cede before
        // settling/refusing (flushing donor parked state via D86 only when idle room alone is insufficient).
        // Uses unclamped `RawMemoryReadings` so saturation deficits and `static_bill.open`'s cache/free term are covered.
        if (avail_bytes != null) {
            const is_ledger = bills.ledgerArch(params.config);
            const on_ledger = static_bill.onLedger(params.config, params.warmup_eager);
            const want_preflight: u64 = if (is_ledger)
                (if (params.config.expert_memory_budget_tenths > 0)
                    @max(bills.memoryBudgetTenthsToBytes(params.config.expert_memory_budget_tenths), needed)
                else
                    @max(bills.ledgerDesiredBudget(params.config, weights_bytes), needed))
            else
                needed;
            var any_given = false;
            for (0..2) |_| {
                const extra_others: u64 = if (on_ledger)
                    (gpu_mem.cacheBytes() -| gpu_mem.engineFree()) +| txn.engine_before.held.free
                else
                    0;
                const raw = bills_machine.RawMemoryReadings.nowFor(is_ledger);
                const cedable = sch.registry.cedableLedgerBytes(params.entry.id);
                const shortfall = raw.cedeShortfall(want_preflight, extra_others);
                if (shortfall == 0 or cedable == 0) break;
                if (!raw.feasibleWithCedable(needed, cedable, false)) break;
                const res = cedeDonorsForLoad(sch, params.entry.id, &txn, shortfall);
                if (res.flushed) txn.engine_before = static_bill.Before.now();
                if (res.given == 0) break;
                any_given = true;
            }
            if (any_given) {
                avail_bytes = reader.read();
                priced = preflightServing(params.config, weights_bytes, mtp_on, reader.last.?, sch.services.storage.load_serving_bill);
                serving = priced.serving;
                needed = priced.needed;
            }
        }
        if (bills_machine.memInsufficientForLoad(weights_bytes, avail_bytes, needed) and reader.freeRamBinds()) {
            log.info("[preflight] {d:.2} GB available of {d:.2} GB needed; waiting while memory is still being released\n", .{
                @as(f64, @floatFromInt(avail_bytes.?)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(needed)) / (1024.0 * 1024.0 * 1024.0),
            });
            const settled = bills_machine.settleAvailableBytes(avail_bytes, needed, &settle_budget, &reader);
            if (settled.end == .shutdown) {
                log.info("[preflight] a shutdown was asked while waiting for memory; the load is refused\n", .{});
                return error.Shutdown;
            }
            avail_bytes = settled.avail;
            priced = preflightServing(params.config, weights_bytes, mtp_on, reader.last.?, sch.services.storage.load_serving_bill);
            serving = priced.serving;
            needed = priced.needed;
            var give_up_buf: [320]u8 = undefined;
            const gave_up = settled.giveUpLine(&give_up_buf);
            if (gave_up.len > 0) log.info("[preflight] {s}\n", .{gave_up});
        }
        var avail_buf: [192]u8 = undefined;
        const wired_mb = (reader.readings.ceiling.declared orelse 0) >> 20;
        const avail_line = bills_refusal.sushiAvailableLine(&avail_buf, reader.last.?, wired_mb);
        var line_buf: [384]u8 = undefined;
        log.info("[preflight] {s}\n", .{bills_refusal.preflightLine(&line_buf, params.config, weights_bytes, needed, avail_line)});
        // Every bound that was read refuses here, an exhausted one (read as 0) included.
        if (bills_machine.memInsufficientForLoad(weights_bytes, avail_bytes, needed)) {
            const avail = avail_bytes.?;
            var refusal = bills_refusal.LoadMemoryRefusal{
                .needed = needed,
                .avail = reader.last.?,
                .wired_limit_mb = wired_mb,
                .wired_beside = reader.readings.active +| reader.readings.ceiling.unplanned,
                .total_ram = reader.readings.ceiling.total_ram,
                .smaller_pack = smallerPackOf(params.model_dir),
            };
            const ref_readings = bills_machine.FitReadings.nowForWithCedable(bills.ledgerArch(params.config), sch.registry.cedableLedgerBytes(params.entry.id));
            if (params.config.expert_streaming and active_budget.mode == .total_memory and active_budget.tenths > 0) {
                const fits_t = if (planned_pack) |*pk| memoryBudgetThatFits(active_budget.tenths, pk, load_vision, weights_bytes -| planned_resident, mtp_on, ref_readings) else 0;
                refusal.knob = .{ .memory_budget = .{ .tenths = active_budget.tenths, .fits_tenths = fits_t, .from_flag = active_budget.origin == .flag } };
            } else if (serving) |b| {
                const maximum: u32 = if (avail < loadRequirementBytes(params.config, weights_bytes, mtp_on, 0)) 0 else b.max_context;
                sch.registry.mutex.lockUncancelable(sch.io);
                const context = model_registry_mod.MemoryContextRefusal{ .requested = b.requested_context, .maximum = maximum, .needed = needed, .available = avail, .kv_bits = b.kv_bits, .chunk = b.chunk, .smaller_pack = params.config.smaller_pack };
                params.entry.memory_context_refusal = context;
                if (@TypeOf(params) == *LoadRequest) params.memory_context_refusal = context;
                sch.registry.mutex.unlock(sch.io);
                refusal.knob = .{ .ctx_size = .{ .requested = b.requested_context, .fits = maximum, .from_flag = sch.ctx_size_flag > 0 } };
            } else if (params.config.expert_streaming and params.config.expert_ssd_budget_bytes > 0) {
                const budget = params.config.expert_ssd_budget_bytes;
                const plan_at = BudgetPlanner{ .io = sch.io, .allocator = sch.allocator, .config = params.config, .model_dir = params.model_dir, .vision = load_vision, .assistant = planned_assistant, .beside = weights_bytes -| planned_resident, .mtp_on = mtp_on, .geom = if (streaming_geom) |*g| g else null };
                refusal.knob = .{ .ssd_budget = .{ .gb = budget >> 30, .fits_gb = bills.streamedBudgetThatFits(budget, 0, LoadPlanner{ .plan = plan_at, .readings = ref_readings }), .from_flag = streaming_budget.origin == .flag } };
            }
            // A resident load of a pack that can stream: the `--memory-budget-gb` that loads it streamed, by the same planner.
            if (!params.config.expert_streaming and params.config.supportsExpertStreaming()) {
                const assistant = try streamedAssistantBytes(sch.io, sch.allocator, params.config, params.no_drafter, params.drafter_dir, params.model_dir);
                const pack_res = if (load_catalog) |c|
                    inspectStreamingPackFromCatalog(sch.io, sch.allocator, c, params.config, assistant)
                else
                    inspectStreamingPack(sch.io, sch.allocator, params.config, params.model_dir, assistant);
                if (pack_res) |pack| {
                    refusal.stream_fits_tenths = memoryBudgetThatFits(bills_refusal.memory_budget_max_tenths + 1, &pack, load_vision, 0, mtp_on, ref_readings);
                } else |_| {}
            }
            var text_buf: [2048]u8 = undefined;
            const text = bills_refusal.loadMemoryRefusalText(&text_buf, refusal);
            log.err("{s}\n", .{text});
            if (@TypeOf(params) == *LoadRequest) params.recordRefusalText(text);
            return error.InsufficientMemory;
        }
    }

    if (try arch_load.prepareDrafter(sch.io, sch.allocator, params.config, params.model_dir, drafter_dir, streaming_resident_bytes)) |prepared| {
        prepared_drafter_path = prepared.path;
        streaming_resident_bytes = prepared.resident_bytes;
        drafter_dir = prepared.path;
    }

    // Allocate the drafter_path dupe up front so Phase 05 (`txn.commit`) stays completely infallible.
    if (params.drafter_dir.len > 0) {
        txn.drafter_path_owned = try sch.allocator.dupe(u8, drafter_dir);
    }

    if (@TypeOf(params) == LoadParams) {
        signalPrechecked(sch);
        const hold_ms = startupLoadDelayMs();
        if (hold_ms > 0) {
            log.info("[load] SUSHI_TEST_LOAD_DELAY_MS: holding the startup load {d} ms\n", .{hold_ms});
            std.Io.sleep(sch.io, .fromMilliseconds(@intCast(hold_ms)), .awake) catch {};
        }
    }

    // Launch pipeline preload worker threads BEFORE reading weight shards from SSD so Metal pipeline creation
    // overlaps with disk I/O, then join right before `initTrunk` / first Metal dispatch.
    txn.armCoolerAbort();
    const skip_warm = comptime @import("builtin").is_test;
    txn.pipelines = if (params.warmup_eager and !(skip_warm and params.config.test_skip_warm)) beginPipelinesAsync(sch.io, sch.allocator, params.config) else null;

    // Weights + Trunk — first mlx call binds the stream on this thread; `loadTrunk` temporarily scopes
    // the resolved MTP choice on `params.config` without duplicating `ModelConfig` and settles pipelines
    // right before `initTrunk`.
    try txn.loadTrunk(sch.io, params.model_dir, load_catalog, load_vision, mtpChoiceFor(params.mtp, params.config).on);
    const weights_ptr = txn.weights_ptr.?;
    const xfm_ptr = txn.xfm_ptr.?;

    // Reserved-token suppression mask (never sample `<|fim_hole|>`-class
    // specials): derived per model from tokenizer + template + eos.
    try bindTokenizerRuntime(params.config, params.tok, params.chat_config, xfm_ptr);

    // Propagate the kv-quant config to the Trunk's own cache. Slot
    // caches in serve mode honor this independently in `Slot.init`; this
    // call covers any path that still touches `xfm.cache` directly (legacy
    // single-slot fallbacks, prompt-cache reuse).
    // An explicit launch flag outranks the per-model settings stamped on the config at BOTH construction sites.
    const kv_cache = bills.kvCacheForLaunch(params.config, params.kv_quant);
    const load_ctx = model_settings.contextPick(sch.ctx_size_flag, params.config.overrides.ctx);
    var ctx_buf: [16]u8 = undefined;
    log.info("[kv-cache] {s} ({s}); ctx {s} ({s})\n", .{
        kv_cache.label(),                                      kv_cache.sourceName(),
        model_settings.contextLabel(&ctx_buf, load_ctx.value), settings_resolve.sourceLabel(load_ctx.source, "--ctx-size"),
    });
    const kv_quant_config = kv_cache.config;
    const mtp = mtpChoiceFor(params.mtp, params.config);
    const mtp_streaming_off = mtpDefaultOffUnderStreaming(mtp, params.config.expert_streaming, params.config.stream_mtp_head);
    const mtp_off = mtp_streaming_off or head_missing;
    const mtp_enabled = mtp.on and !mtp_off and !arch_config.fact(params.config, "no_mtp_head");
    // GLM has no MTP head; the server's `MTP: off` line already says so.
    if (!arch_config.fact(params.config, "no_mtp_head")) {
        var mtp_line: [192]u8 = undefined;
        log.info("{s}\n", .{mtpLoadLine(
            &mtp_line,
            if (mtp_off) "off" else mtp.label(),
            if (head_missing) "the pack ships no drafting head; " else if (mtp_streaming_off) "streaming; " else "",
            mtp.sourceName(),
            if (!mtp_enabled) null else generate_mod.MtpHeadRef.blockKindOf(xfm_ptr),
        )});
    }
    arch_serve.loadLines(params.config, .{ .io = sch.io, .allocator = sch.allocator, .model_dir = params.model_dir, .mtp_source = mtp.sourceName() });
    arch_load.logLoad(params.config, kv_quant_config, mtp.on, params);
    var rows_buf: [320]u8 = undefined;
    if (arch_sched.coolerRowsLine(&rows_buf, params.config)) |line| log.info("{s}\n", .{line});
    if (@import("chat.zig").templateTakesPreserveThinking(params.chat_config)) {
        const keep = settings_resolve.resolve(bool, model_settings.preserve_thinking_flag, params.config.overrides.preserve_thinking, model_settings.default_preserve_thinking);
        log.info("[chat] preserve_thinking {s} ({s})\n", .{ if (keep.value) "on" else "off", settings_resolve.sourceLabel(keep.source, "--preserve-thinking") });
    }
    try applyRuntimeSetup(.{
        .profile = .serve,
        .config = params.config,
        .xfm = xfm_ptr,
        .kv_quant = kv_quant_config,
        .mtp_head_kv_quant = params.mtp_head_kv_quant,
    });

    if (trunk.diagEnvOn("SUSHI_PREFILL_UBENCH")) prefillUbench(sch.allocator, xfm_ptr, params.config, params.tok, sch.services.admission.request_chunk);
    arch_load.warmUbench(sch.allocator, xfm_ptr, kv_quant_config, params.tok);

    // DIAGNOSTIC (SUSHI_DECODE_FWD_UBENCH=N): time N decode-width forward
    // passes back to back, with NO sampling, detokenization, stop-checking or
    // cache bookkeeping around them. The server reports `predicted_ms` around
    // the whole decode LOOP, so this is the only way to say how much of a
    // token is the model and how much is everything else. Resets the KV cache
    // afterwards so the probe cannot pollute real requests.
    if (std.c.getenv("SUSHI_DECODE_FWD_UBENCH")) |raw| {
        const n = std.fmt.parseInt(usize, std.mem.sliceTo(raw, 0), 10) catch 0;
        if (n > 0) {
            const io_u = @import("io_util.zig");
            const tio = std.Io.Threaded.global_single_threaded.io();
            var ctx = xfm_ptr.defaultCtx();
            // SUSHI_DECODE_FWD_UBENCH_S=<rows>[,<rows>...]: verify-width forwards
            // (per-position SSM capture on, as spec verify runs them), one pass per width.
            // SUSHI_DECODE_FWD_UBENCH_KV=<tokens>: prefill that many
            // tokens first so the meter runs at a real context length.
            // SUSHI_DECODE_FWD_UBENCH_PROFILE=1: one more pass per width under the
            // sub-block profiler (`[decode-prof]`).
            var widths: [16]usize = @splat(1);
            var n_widths: usize = 1;
            if (std.c.getenv("SUSHI_DECODE_FWD_UBENCH_S")) |r| {
                n_widths = 0;
                var it = std.mem.tokenizeScalar(u8, std.mem.sliceTo(r, 0), ',');
                while (it.next()) |w| {
                    if (n_widths == widths.len) break;
                    widths[n_widths] = @max(1, std.fmt.parseInt(usize, w, 10) catch 1);
                    n_widths += 1;
                }
                n_widths = @max(n_widths, 1);
            }
            const profile_pass = trunk.diagEnvOn("SUSHI_DECODE_FWD_UBENCH_PROFILE");
            const kv_pre: usize = blk: {
                const r = std.c.getenv("SUSHI_DECODE_FWD_UBENCH_KV") orelse break :blk 0;
                break :blk std.fmt.parseInt(usize, std.mem.sliceTo(r, 0), 10) catch 0;
            };
            // The prefilled context and its first pass; a later pass grows to exactly its own rows.
            xfm_ptr.bindOwnRows(kv_pre + 1);
            if (kv_pre > 0) {
                const done_pre = try meterPrefill(sch.allocator, xfm_ptr, &ctx, kv_pre);
                log.info("[fwd-ubench] prefilled {d} tokens\n", .{done_pre});
            }
            for (widths[0..n_widths]) |rows| {
            const tok_slice = try sch.allocator.alloc(i32, @min(rows, 4096));
            defer sch.allocator.free(tok_slice);
            for (tok_slice, 0..) |*v, i| v.* = @intCast(1 + (i % 997));
            const tok = tok_slice.ptr;
            const tsh = [_]c_int{ 1, @intCast(tok_slice.len) };
            ctx.capture_ssm_seq = rows > 1 and rows <= 16 and ctx.ssm_entries != null; // verify widths capture, prefill chunks do not
            const verify_rows = rows > 1 and rows <= (arch_state.verifyRowsMax(&xfm_ptr.config) orelse 0);
            arch_state.setVerifyRows(&xfm_ptr.config, &ctx.arch_ctx, verify_rows);
            log.info("[fwd-ubench] rows={d} capture={} verify_rows={}\n", .{ tok_slice.len, ctx.capture_ssm_seq, verify_rows });
            // Decode widths run as a decode tick does; a prefill width keeps the size budget.
            const tick: ?mlx.DecodeBuffers = if (rows <= 16) mlx.DecodeBuffers.begin() else null;
            defer if (tick) |k| k.end();
            // Warm: first forward pays kernel JIT + lazy weight materialization.
            for (0..3) |_| {
                const ti = try mlx.newData(tok, &tsh, .int32);
                defer _ = mlx.mlx_array_free(ti);
                const lg = xfm_ptr.forwardWith(&ctx, ti) catch break;
                _ = mlx.mlx_array_eval(lg);
                _ = mlx.mlx_array_free(lg);
            }
            // Split CPU graph CONSTRUCTION from GPU execution. MLX is lazy, so
            // `forwardWith` only issues ops — if that half dominates, the token
            // is bounded by op count / FFI overhead, not by memory bandwidth,
            // and no kernel-level optimization can reach it.
            var sw = io_u.Stopwatch.init(tio);
            var build_ns: u64 = 0;
            var eval_ns: u64 = 0;
            var submit_ns: u64 = 0;
            var submit_cpu_ns: u64 = 0;
            var ops_total: u64 = 0;
            var done: usize = 0;
            const proc_cpu0 = processCpuNs();
            const engine0 = mlx.engine.stats();
            mlx.engine.resetKernelProfile();
            var buffers0: usize = 0;
            _ = mlx.mlx_metal_command_buffer_count(&buffers0);
            gpu_mem.resetPeak();
            const active0 = gpu_mem.activeBytes();
            for (0..n) |_| {
                const ti = try mlx.newData(tok, &tsh, .int32);
                defer _ = mlx.mlx_array_free(ti);
                const ops_before = mlx.op_count.load(.monotonic);
                var swb = io_u.Stopwatch.init(tio);
                const lg = xfm_ptr.forwardWith(&ctx, ti) catch break;
                build_ns += swb.read();
                ops_total += mlx.op_count.load(.monotonic) - ops_before;
                var swe = io_u.Stopwatch.init(tio);
                const lg_vec = mlx.mlx_vector_array_new_value(lg);
                var cpu0: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.THREAD_CPUTIME_ID, &cpu0);
                _ = mlx.mlx_async_eval(lg_vec);
                var cpu1: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.THREAD_CPUTIME_ID, &cpu1);
                submit_cpu_ns += @intCast((cpu1.sec - cpu0.sec) * std.time.ns_per_s + (cpu1.nsec - cpu0.nsec));
                _ = mlx.mlx_vector_array_free(lg_vec);
                submit_ns += swe.read();
                _ = mlx.mlx_array_eval(lg);
                eval_ns += swe.read();
                _ = mlx.mlx_array_free(lg);
                done += 1;
            }
            const proc_cpu_ns = processCpuNs() - proc_cpu0;
            var buffers1: usize = 0;
            _ = mlx.mlx_metal_command_buffer_count(&buffers1);
            const peak1 = gpu_mem.peakBytes();
            const dn: f64 = @floatFromInt(@max(done, 1));
            const ms = @as(f64, @floatFromInt(sw.read())) / 1.0e6 / dn;
            log.info("[fwd-ubench] {d} decode forwards, eval-per-step: {d:.3} ms/forward, process CPU {d:.3} ms/forward on every thread, {d:.0} command buffers/forward, peak {d} MB over the start (build {d:.3} ms CPU + eval {d:.3} ms GPU of which submit {d:.3} ms ({d:.3} ms thread CPU), {d:.0} ops/forward)\n", .{
                done,
                ms,
                @as(f64, @floatFromInt(proc_cpu_ns)) / 1.0e6 / dn,
                @as(f64, @floatFromInt(buffers1 - buffers0)) / dn,
                (peak1 -| active0) >> 20,
                @as(f64, @floatFromInt(build_ns)) / 1.0e6 / dn,
                @as(f64, @floatFromInt(eval_ns)) / 1.0e6 / dn,
                @as(f64, @floatFromInt(submit_ns)) / 1.0e6 / dn,
                @as(f64, @floatFromInt(submit_cpu_ns)) / 1.0e6 / dn,
                @as(f64, @floatFromInt(ops_total)) / dn,
            });
            if (mlx.engine.enabled) {
                const e = mlx.engine.stats();
                log.info("[fwd-ubench] engine: {d:.0} dispatches behind {d:.0} barriers, {d:.1} command buffers, {d:.1} waits, {d:.0} imports, {d:.1} lends per forward; slice updates {d} in place, {d} copied; pool {d} MB; GPU waits {d:.3} ms, commits {d:.3} ms per forward; GPU busy {d:.3} ms and idle between passes {d:.3} ms per forward ({d} buffers untimed); pauses per forward under 20 us / 100 us / 1 ms / longer: {d:.1} ({d:.3} ms) / {d:.1} ({d:.3} ms) / {d:.1} ({d:.3} ms) / {d:.1} ({d:.3} ms)\n", .{
                    @as(f64, @floatFromInt(e.dispatches - engine0.dispatches)) / dn,
                    @as(f64, @floatFromInt(e.barriers - engine0.barriers)) / dn,
                    @as(f64, @floatFromInt(e.submits - engine0.submits)) / dn,
                    @as(f64, @floatFromInt(e.waits - engine0.waits)) / dn,
                    @as(f64, @floatFromInt(e.imports - engine0.imports)) / dn,
                    @as(f64, @floatFromInt(e.lends - engine0.lends)) / dn,
                    e.updates_in_place - engine0.updates_in_place,
                    e.updates_copied - engine0.updates_copied,
                    e.pool_bytes >> 20,
                    @as(f64, @floatFromInt(e.wait_ns - engine0.wait_ns)) / 1.0e6 / dn,
                    @as(f64, @floatFromInt(e.commit_ns - engine0.commit_ns)) / 1.0e6 / dn,
                    @as(f64, @floatFromInt(e.gpu_busy_ns - engine0.gpu_busy_ns)) / 1.0e6 / dn,
                    @as(f64, @floatFromInt(e.gpu_gap_ns - engine0.gpu_gap_ns)) / 1.0e6 / dn,
                    e.gpu_untimed - engine0.gpu_untimed,
                    @as(f64, @floatFromInt(e.gpu_gap_count[0] - engine0.gpu_gap_count[0])) / dn,
                    @as(f64, @floatFromInt(e.gpu_gap_sum[0] - engine0.gpu_gap_sum[0])) / 1.0e6 / dn,
                    @as(f64, @floatFromInt(e.gpu_gap_count[1] - engine0.gpu_gap_count[1])) / dn,
                    @as(f64, @floatFromInt(e.gpu_gap_sum[1] - engine0.gpu_gap_sum[1])) / 1.0e6 / dn,
                    @as(f64, @floatFromInt(e.gpu_gap_count[2] - engine0.gpu_gap_count[2])) / dn,
                    @as(f64, @floatFromInt(e.gpu_gap_sum[2] - engine0.gpu_gap_sum[2])) / 1.0e6 / dn,
                    @as(f64, @floatFromInt(e.gpu_gap_count[3] - engine0.gpu_gap_count[3])) / dn,
                    @as(f64, @floatFromInt(e.gpu_gap_sum[3] - engine0.gpu_gap_sum[3])) / 1.0e6 / dn,
                });
                mlx.engine.logKernelProfile(dn);
            }
            // SUSHI_DECODE_FWD_GRAPH=<abs path>: one forward's unevaluated tape, one primitive per
            // line; a primitive is at most one dispatch, so a histogram of it is the dispatch plan.
            if (std.c.getenv("SUSHI_DECODE_FWD_GRAPH")) |path| {
                const ti = try mlx.newData(tok, &tsh, .int32);
                defer _ = mlx.mlx_array_free(ti);
                const lg = try xfm_ptr.forwardWith(&ctx, ti);
                defer _ = mlx.mlx_array_free(lg);
                if (std.c.fopen(path, "w")) |f| {
                    const outs = mlx.mlx_vector_array_new_value(lg);
                    defer _ = mlx.mlx_vector_array_free(outs);
                    const namer = mlx.mlx_node_namer_new();
                    defer _ = mlx.mlx_node_namer_free(namer);
                    _ = mlx.mlx_print_graph(f, namer, outs);
                    _ = std.c.fclose(f);
                    log.info("[fwd-ubench] graph written to {s}\n", .{std.mem.sliceTo(path, 0)});
                }
                _ = mlx.mlx_array_eval(lg);
            }

            // Same forward with the vocab projection suppressed. lm_head is
            // terminal — nothing downstream depends on it — so dropping it
            // cannot change the work the rest of the graph does, which makes
            // this the one sound ablation in the probe.
            ctx.skip_lm_head = true;
            for (0..3) |_| {
                const ti = try mlx.newData(tok, &tsh, .int32);
                defer _ = mlx.mlx_array_free(ti);
                const lg = xfm_ptr.forwardWith(&ctx, ti) catch break;
                _ = mlx.mlx_array_eval(lg);
                _ = mlx.mlx_array_free(lg);
            }
            var sw_nolm = io_u.Stopwatch.init(tio);
            var done_nolm: usize = 0;
            for (0..n) |_| {
                const ti = try mlx.newData(tok, &tsh, .int32);
                defer _ = mlx.mlx_array_free(ti);
                const lg = xfm_ptr.forwardWith(&ctx, ti) catch break;
                _ = mlx.mlx_array_eval(lg);
                _ = mlx.mlx_array_free(lg);
                done_nolm += 1;
            }
            const ms_nolm = @as(f64, @floatFromInt(sw_nolm.read())) / 1.0e6 / @as(f64, @floatFromInt(@max(done_nolm, 1)));
            ctx.skip_lm_head = false;
            log.info("[fwd-ubench] without lm_head: {d:.3} ms/forward  => lm_head = {d:.3} ms\n", .{ ms_nolm, ms - ms_nolm });
            if (profile_pass) {
                trunk.decodeProfileSession(@intCast(rows));
                for (0..n) |_| {
                    const ti = try mlx.newData(tok, &tsh, .int32);
                    defer _ = mlx.mlx_array_free(ti);
                    const lg = xfm_ptr.forwardWith(&ctx, ti) catch break;
                    _ = mlx.mlx_array_eval(lg);
                    _ = mlx.mlx_array_free(lg);
                }
                trunk.decodeProfileSession(0);
            }
            }
            log.info("[fwd-ubench] done\n", .{});
            xfm_ptr.resetCache() catch {};
        }
    }

    // Vision encoder if requested. `MissingVisionWeights` is a benign opt-out
    // (model declares vision in config but the safetensors didn't ship the
    // tower); other errors fail the whole load.
    if (load_vision) {
        const v = try sch.allocator.create(VisionEncoder);
        if (VisionEncoder.init(sch.allocator, params.config.*, weights_ptr)) |encoder| {
            v.* = encoder;
            txn.vision_ptr = v;
        } else |err| {
            sch.allocator.destroy(v);
            if (err == error.MissingVisionWeights) {
                log.warn("Vision weights missing — vision disabled (model may have been quantized without vision tower)\n", .{});
                clearMissingVisionTower(params.config, &xfm_ptr.config);
            } else {
                return err;
            }
        }
    }

    // The measured round-cost table (`round_cost.zig`) is keyed per (chip,
    // model, quant, OS build); restored here, written at request end.
    {
        var quant_buf: [32]u8 = undefined;
        const quant = std.fmt.bufPrint(&quant_buf, "q{d}g{d}", .{
            params.config.quant_bits,
            params.config.quant_group_size,
        }) catch "q?";
        var os_buf: [64]u8 = undefined;
        const os_build = trunk.macosProductVersion(&os_buf) orelse "";
        // The measured round-cost table rides the same identity: restored
        // here, written at the end of any request that folded new samples.
        // The bucket grid and store version are the arch's (only qwen4_exp gets the long
        // grid); every other arch keeps the `rc1` table 26.9.1 wrote and boots warm.
        const rc_layout: round_cost_mod.Layout = round_cost_mod.layoutFor(params.config);
        xfm_ptr.spec.round_cost.layout = rc_layout;
        var rc_key_buf: [64]u8 = undefined;
        const rc_key = round_cost_mod.cacheKey(&rc_key_buf, chip_mod.chipBrand(), params.model_dir, quant, os_build, rc_layout, round_cost_mod.engineBuildId());
        xfm_ptr.spec.round_cost_key.set(rc_key);
        if (round_cost_mod.loadCached(sch.allocator, sch.io, rc_key, rc_layout)) |t| {
            xfm_ptr.spec.round_cost = t;
            log.info("[spec-cost] round-cost table restored ({d} width cells, {d} serial cells)\n", .{ t.restored, t.restored_serial });
            if (t.restored_dropped > 0) log.info("[spec-cost] dropped {d} implausible persisted cell(s)\n", .{t.restored_dropped});
        }
    }

    // Assistant sidecar (optional). Loaded only when `drafter_dir` is
    // non-empty. The sidecar KIND is decided by its config CONTRACT: a
    // config declaring block_size + mask_token_id + target_layer_ids is a
    // DFlash block-drafter (any `*_assistant` family); anything else is refused.
    if (drafter_dir.len > 0 and dflash_mod.probeIsDflash(sch.io, sch.allocator, drafter_dir)) {
        if (!drafter_mod.supportsDflash(xfm_ptr)) {
            log.err("DFlash assistant at {s} refused: {s} models have no DFlash2 drafter\n", .{ drafter_dir, params.config.model_type });
            return error.DrafterUnsupported;
        }
        const d = try sch.allocator.create(DflashModel);
        d.* = arch_load.loadDflash(sch.io, sch.allocator, xfm_ptr, drafter_dir) catch |err| {
            sch.allocator.destroy(d);
            log.err("Failed to load DFlash assistant at {s}: {s}\n", .{ drafter_dir, @errorName(err) });
            return err;
        };
        txn.dflash_ptr = d;
        const bound = arch_load.bindDflash(sch.allocator, xfm_ptr, d, kv_quant_config, params.tok) catch |err| {
            log.err("DFlash assistant at {s} is incompatible with target: {s}\n", .{ drafter_dir, @errorName(err) });
            return err;
        };
        if (!bound) {
            log.err("--drafter: a DFlash2 assistant serves {s} only\n", .{arch_packs.dflash_targets_and});
            return error.DflashTargetMismatch;
        }
        const wide_lane = dflash_mod.wideVerifyLaneAvailable();
        const block_cap = dflash_mod.blockCapForMachine(chip_mod.chipBrand());
        sch.drafter_block_size = dflash_mod.resolveBlockSize(d.config.block_size, wide_lane, block_cap.cap);
        if (try arch_load.dflashRowBounds(params.config, dflash_mod.drafter_min_depth, dflash_mod.drafter_max_depth, d.config.block_size)) |rows| {
            sch.drafter_block_size = rows;
        }
        var cap_note_buf: [96]u8 = undefined;
        const cap_note: []const u8 = if (!wide_lane and arch_config.fact(params.config, "chip_capped_drafter_block") and !dflash_mod.drafterDepthExplicit() and d.config.block_size > sch.drafter_block_size)
            std.fmt.bufPrint(&cap_note_buf, ", capped ({s} cap {d})", .{
                block_cap.label,
                block_cap.cap,
            }) catch ", capped"
        else
            "";
        log.info("DFlash drafter ready (block_size={d}{s}, wide_verify_lane={}, targets={any}).\n", .{
            sch.drafter_block_size,
            cap_note,
            wide_lane,
            d.config.target_layer_ids,
        });
        arch_load.logDflashReady(params.config, sch.drafter_block_size);
    } else if (drafter_dir.len > 0) {
        log.err("Drafter at {s} is not a DFlash assistant (its config lacks block_size, mask_token_id and target_layer_ids)\n", .{drafter_dir});
        return error.UnsupportedDrafter;
    }

    const mtp_cost_profile: mtp_mod.MtpCostProfile = .generic;
    txn.aux_head = arch_load.loadHead(sch.io, sch.allocator, params.model_dir, params.config, xfm_ptr, mtp_enabled);
    arch_load.prepare(params.config, xfm_ptr);
    // The qwen4_exp in-checkpoint head's coarse rerank build: a
    // `requantizeRows` of the whole
    // trunk lm_head plus a synchronous eval of ~240 MB. Lazily it ran inside
    // the FIRST request's draft chain — on this thread, mid-round, with the
    // stream drained — i.e. first-token latency for whoever loaded the model.
    // Gated exactly like `entry.mtp`'s `.qwen4` arm below: `--no-mtp` never
    // drafts, so it never pays. One-shot, so the draft path's ask stays a
    // pure read; if this ever does not run, that ask still builds.
    if (mtp_enabled) _ = try arch_state.buildDraftRerank(xfm_ptr);

    if (xfm_ptr.expert_stream) |engine| warm: {
        if (engine.plan.resident) break :warm;
        const layers = expert_stream_mod.moeLayerCount(engine.geometry);
        const ranked = engine.warm_usage != null;
        const slots = expert_stream_mod.warmedSlots(engine.plan.slots_per_layer, ranked);
        const bytes = if (ranked) engine.plan.cache_bytes else @as(u64, slots) * layers * engine.plan.expert_bytes;
        log.info("[expert-stream] cache warm: preloading {d:.3} GB ({s})\n", .{ @as(f64, @floatFromInt(bytes)) / 1e9, if (ranked) "every pool, most used experts first" else "80% of cache slots, lowest expert IDs" });
        const start = std.Io.Timestamp.now(sch.io, .awake);
        const cache_t0 = load_clock.now();
        try engine.warmCache();
        load_clock.cacheDone(cache_t0);
        const elapsed_ns: u64 = @intCast(start.untilNow(sch.io, .awake).nanoseconds);
        log.info("[expert-stream] cache warm complete: slots={d}/{d} per layer, layers={d}, bytes={d}, elapsed_ms={d}\n", .{
            slots, engine.plan.slots_per_layer, layers, bytes, elapsed_ns / std.time.ns_per_ms,
        });
    }

    // With its weights and expert cache resident, a load on the ledger reads its budget, once, and fixes its chunk and
    // its arena in it. If any remaining idle donor room is still needed to reach the target budget (e.g. actual
    // mapped bytes exceeded preflight estimate), cede idle-only room so `txn.engine_before` stays exact.
    if (static_bill.onLedger(params.config, params.warmup_eager)) {
        const target: u64 = if (params.config.expert_memory_budget_tenths > 0)
            bills.memoryBudgetTenthsToBytes(params.config.expert_memory_budget_tenths)
        else
            bills.ledgerDesiredBudget(params.config, txn.engine_before.heldSince());
        const shortfall = static_bill.budgetShortfall(txn.engine_before, target);
        if (shortfall > 0) _ = cedeDonorsIdleOnly(sch, params.entry.id, &txn, shortfall);
    }
    try openLedger(params.config, xfm_ptr, txn.engine_before, params.warmup_eager, if (txn.vision_ptr) |v| if (v.tower) |*tw| tw else null else null);

    // Initialize zero-MLX direct Zig JACCL RDMA AFTER openLedger (ledger/plans settled) and BEFORE warmLoadWith.
    const tp = @import("tp.zig");
    try tp.setConfig(sch.allocator, .{
        .rank = params.config.tp_rank,
        .world_size = params.config.tp_size,
        .coordinator = params.config.tp_coord,
        .ibv_devices = params.config.ibv_devices,
    });
    try tp.init(sch.allocator);
    errdefer if (tp.on()) tp.deinit();

    // Synchronize per-rank openLedger static_prefill_chunk before warmLoadWith so all ranks
    // run identical warmWide/warmAllAt collective sequences with leadSuppressed=true.
    if (tp.on() and xfm_ptr.config.static_prefill_chunk > 0) {
        const local_chunk = xfm_ptr.config.static_prefill_chunk;
        const synced_chunk = try tp.minU32(local_chunk);
        if (synced_chunk > 0 and synced_chunk != local_chunk) {
            log.info("[tp] synchronized static_prefill_chunk {d} -> {d} across {d} ranks\n", .{ local_chunk, synced_chunk, tp.size });
            xfm_ptr.config.static_prefill_chunk = synced_chunk;
            xfm_ptr.config.pinned_prefill_chunk = synced_chunk;
            if (params.config.static_ledger) |led| {
                if (bills.ledgerTermsAt(params.config, bills.defaultKvBits(params.config), synced_chunk)) |terms| {
                    led.terms = terms;
                }
            }
            try @import("arch/cooler.zig").planLoad(xfm_ptr);
        }
    }

    // Eager warmup: faults weight pages + compiles the decode-path kernels
    // on this thread's stream. ~600-900 ms at boot but the first user request
    // skips a cold path.
    if (params.warmup_eager) {
        const verify_cap: ?u32 = if (mtp_enabled) generate_mod.Generator.mtpWarmVerifyCap(
            params.config,
            generate_mod.Generator.resolveMtpDepthCapForProfile(params.mtp_depth, mtp_cost_profile),
        ) else null;
        try warmLoadWith(sch.io, sch.allocator, params.config, xfm_ptr, verify_cap, txn.aux_head, kv_quant_config, if (txn.pipelines) |*p| p else null);
    }
    settleLoadLatch(had_error_at_start);
    try bills.refuseLoadChunkBelowMin(params.config);
    try sealLedger(params.config, xfm_ptr, txn.engine_before);

    // A MERGED drafter has no `--drafter` to echo, so the reported path comes
    // from what was actually resolved — `drafter_loaded` and `drafter_path`
    // must not disagree about the same sidecar.
    if (txn.drafter_path_owned.len == 0 and drafter_dir.len > 0 and txn.dflash_ptr != null) {
        txn.drafter_path_owned = try sch.allocator.dupe(u8, drafter_dir);
    }

    // ── Phase 05: install everything onto the LoadedModel entry, mark
    //    ready, and update the scheduler's borrowed views. The registry
    //    mutex guards the state transition + `current_resident_bytes`
    //    accounting; `state_cond.broadcast` (inside markReadyLocked) wakes
    //    any waiter blocked in ensureLoaded.
    //
    //    Everything below this comment is infallible: `txn.commit(...)`
    //    transfers ownership and disarms rollback cleanly; `attachPrefixCache`
    //    declines a tier it cannot bring up instead of failing.
    const entry = params.entry;
    txn.commit(.{
        .entry = entry,
        .tok = params.tok,
        .chat_config = params.chat_config,
        .drafter_block_size = sch.drafter_block_size,
        .mtp_enabled = mtp_enabled,
        .mtp_depth = params.mtp_depth,
        .mtp_cost_profile = mtp_cost_profile,
    });
    attachPrefixCache(sch.allocator, sch.io, entry, .{
        .capacity = params.prefix_cache_capacity,
        .ram_enabled = params.prefix_cache_ram_enabled,
        .mem_bytes = params.prefix_cache_mem_bytes,
        .mem_resolver = params.prefix_cache_mem_resolver,
        .disk_resolver = params.prefix_cache_disk_resolver,
        .ssm_checkpoint_stride = params.ssm_checkpoint_stride,
        .ssm_checkpoint_max = params.ssm_checkpoint_max,
    }, params.prefix_cache_disk_bytes, .load);
    // Iteration 2 (perf-plan Phase 4 #3): tokenize cache for warm-path
    // chat-template renders (`chat_mod.formatChat` at the handler boundary).
    // Default capacity is small (4 entries) because chat conversations
    // mutate the messages list every turn; the goal is to catch warm
    // reuse benches and repeated agent-loop probes, not to memoize a
    // full session.
    if (params.tokenize_cache_entries > 0) {
        entry.tokenize_cache = tokenize_cache_mod.TokenizeCache.init(
            sch.allocator,
            params.tokenize_cache_entries,
        );
    }

    // The weights the load preflight billed. Drives the registry's resident-memory gate and
    // `/v1/models` `bytes_resident`.
    const bytes_resident: u64 = if (params.config.expert_streaming)
        expertStreamingGateBytes(
            streaming_resident_bytes.?,
            params.config.expert_cache_bytes,
            loadStagingBytes(params.config, params.config.expert_fill_peak_bytes, params.config.expert_workspace_bytes),
            params.config.expert_bounce_bytes,
        )
    else
        residentWeightBytes(
            streaming_resident_bytes,
            entry.bytes_on_disk,
            if (streaming_resident_bytes == null and entry.bytes_on_disk == 0) modelDiskBytes(sch.io, params.model_dir) else 0,
            params.config.num_hidden_layers,
            params.config.hidden_size,
        );

    sch.registry.mutex.lockUncancelable(sch.io);
    sch.registry.markReadyLocked(entry, bytes_resident);
    sch.registry.mutex.unlock(sch.io);

    sch.current_model = entry;
    publishHotCacheResidency(sch);
    load_clock.end();
    {
        var line_buf: [512]u8 = undefined;
        log.info("{s}\n", .{load_clock.line(&line_buf, &load_clock.load)});
    }
}

/// Plan 05 Phase D: service a cold-load work item on the inference thread.
/// Conn thread has already:
///   * Marked `req.entry.state = .loading` (transitioned from .unloaded).
///   * (Optionally) marked `req.evict_entry.state = .evicting` and drained
///     its refcount to 0.
///   * Parsed CPU-only state (config/tok/chat_config) and handed pointers
///     in via the request.
/// We unload the victim (if any), run the load body, install everything on
/// `req.entry`, mark ready, and broadcast `req.done_cond` so the conn
/// thread wakes. On failure, mark `.error_state` so future ensureLoaded
/// calls fail fast; the conn thread surfaces a 500.
fn logWiredPolicy(limit: ?usize) void {
    if (limit) |bytes| {
        log.info("[wired] limit={d} MB\n", .{bytes / (1024 * 1024)});
    } else {
        log.debug("[wired] MLX's limit left as it is (no GPU, or the load is the engine's)\n", .{});
    }
}

/// One model's load or unload job on the inference thread. A model on the engine's own stream has the job held to
/// its end, so what the job does around the model itself (a pool clear, a limit) asks MLX nothing; beside such a
/// model, any other model's job steps out of the held scope for its span.
pub const JobTurn = struct {
    turn: mlx.engine.Turn,
    own: bool,

    pub fn begin(handle: ?arch_handle.Handle, config: ?*const ModelConfig) JobTurn {
        const own = arch_handle.onEngine(handle, config);
        const turn = mlx.engine.turnTo(own);
        if (own) mlx.engine.hold();
        return .{ .turn = turn, .own = own };
    }

    pub fn end(self: JobTurn) void {
        if (self.own) arch_handle.engineHoldEnd();
        self.turn.end();
    }
};

/// Takes a resident model out of memory, inside its job turn: its restore points not on SSD are written while the
/// state they lean on is still there, then its arrays and its arch's process-wide state go. Every unload of a resident
/// model on the inference thread (an unload request, an eviction by another model's load) runs this.
fn retire(entry: *LoadedModel, why: []const u8) void {
    const on_mlx = !arch_handle.onEngine(entry.handle, entry.config);
    scheduler_mod.flushLiveState(entry, why);
    entry.unloadResident();
    if (entry.config) |c| arch_serve.unloadModel(c);
    // A model on MLX freed its arrays into MLX's pool, kept for that model's next turn, which never comes: the pool
    // goes now, in the model's own turn, where the clear reaches MLX (at rest under a held scope it would not).
    if (on_mlx) _ = mlx.mlx_clear_cache();
}

/// The scheduler's view of a model `retire` freed: an unload's or an eviction's, whether the load that evicted it then
/// succeeds or fails, or the next reader dereferences freed memory. Every other view derives from `current_model`.
fn dropViewsOf(sch: *Scheduler, entry: *LoadedModel) void {
    if (sch.current_model != entry) return;
    sch.current_model = null;
    publishHotCacheResidency(sch);
    sch.services.storage.invalidateHotCacheBudget();
}

pub fn runLoadRequest(sch: *Scheduler, req: *LoadRequest) bool {
    const job = JobTurn.begin(null, req.config);
    defer job.end();
    // Step 1: evict victims (if any) BEFORE the load, so peak GPU residency
    // never holds the old + new model at once. unloadResident() drops
    // mlx_arrays — same thread-stream invariant as cleanup_head drain.
    const wired_before = if (req.evict_entries.len > 0) status.getWiredMemBytes() else 0;
    var evicted_bytes: u64 = 0;
    for (req.evict_entries) |victim| {
        const victim_bytes = victim.bytes_resident; // unloadResident zeroes it
        log.info("[registry] evicting model id={s} ({d:.2} GB resident)\n", .{
            victim.id,
            @as(f64, @floatFromInt(victim_bytes)) / 1_073_741_824.0,
        });
        {
            const victim_job = JobTurn.begin(victim.handle, victim.config);
            defer victim_job.end();
            retire(victim, "evict");
        }
        dropViewsOf(sch, victim);
        evicted_bytes +|= victim_bytes;
        sch.registry.mutex.lockUncancelable(sch.io);
        sch.registry.accountEvictedLocked(victim_bytes);
        sch.registry.finalizeEvictionLocked(victim);
        sch.registry.mutex.unlock(sch.io);
    }
    // The preflight below reads free memory: the victims' must be back first (`retire` gave their pools back).
    if (evicted_bytes > 0) waitForUnwire(sch.io, wired_before, evicted_bytes);
    sch.registry.mutex.lockUncancelable(sch.io);
    const idle = sch.registry.countLoadedLocked() == 0;
    sch.registry.mutex.unlock(sch.io);
    if (idle) gpu_mem.refreshIdleGpuFloor();

    // Step 2: the actual load. On error, mark .error_state and signal done
    // (conn thread frees pre-parsed CPU state — ownership stays on req on
    // the failure path).
    const had_error = mlx.errorPending();
    doLoadOnInferenceThread(sch, req) catch |err| {
        failLoadRequest(sch, req, err, had_error);
        return false;
    };

    log.info("[registry] model id={s} ready ({d:.2} GB resident)\n", .{
        req.entry.id,
        @as(f64, @floatFromInt(req.entry.bytes_resident)) / 1_073_741_824.0,
    });
    // Re-apply so `fit` capacity covers everything this load brought in
    // (MTP head / drafter / vision land after the mid-load apply).
    logWiredPolicy(mlx.applyWiredPolicy());
    finishLoadRequest(sch, req, .ok);
    return true;
}

fn failLoadRequest(sch: *Scheduler, req: *LoadRequest, err: anyerror, had_error: bool) void {
    log.err("[registry] load failed for model id={s}: {s}\n", .{ req.entry.id, @errorName(err) });
    // The load's own MLX error is reported here; latched, it would fail the next request.
    mlx.dropLatchedErrorUnless(had_error);
    finishLoadRequest(sch, req, .{ .failed = err });
}

/// The requester's `LoadAttempt` stores the outcome: this only hands it over.
fn finishLoadRequest(sch: *Scheduler, req: *LoadRequest, outcome: model_registry_mod.LoadAttempt.Outcome) void {
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    req.outcome = outcome;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

/// Free a model's resident mlx state on the inference thread (stream-bound,
/// same invariant as the cleanup-queue drain) and finalize the eviction
/// accounting. The conn thread already marked the entry `.evicting` and
/// drained its refcount in `unloadModel`.
pub fn runUnloadRequest(sch: *Scheduler, req: *UnloadRequest) void {
    const entry = req.entry;
    const bytes = entry.bytes_resident; // unloadResident zeroes it
    log.info("[registry] unloading model id={s} ({d:.2} GB resident)\n", .{
        entry.id,
        @as(f64, @floatFromInt(bytes)) / 1_073_741_824.0,
    });
    const wired_before = status.getWiredMemBytes();
    const job = JobTurn.begin(entry.handle, entry.config);
    // `retire` gives the model's freed buffers back to the OS: the unload returns its memory.
    retire(entry, "unload");
    waitForUnwire(sch.io, wired_before, bytes);
    job.end();
    dropViewsOf(sch, entry);
    sch.registry.mutex.lockUncancelable(sch.io);
    sch.registry.accountEvictedLocked(bytes);
    sch.registry.finalizeEvictionLocked(entry);
    const left = sch.registry.countLoadedLocked();
    sch.registry.mutex.unlock(sch.io);
    publishDiskStats(sch);

    // Shrink `fit` capacity back to the surviving live set — leaving the
    // freed model's headroom in place is exactly the per-transient-commit
    // configuration the policy exists to avoid. An engine model that leaves no model behind left MLX nothing to
    // wire, and nothing is asked of it.
    if (!(job.own and left == 0)) logWiredPolicy(mlx.applyWiredPolicy());

    req.done_mu.lockUncancelable(sch.io);
    req.done = true;
    req.done_cond.broadcast(sch.io);
    req.done_mu.unlock(sch.io);
}

/// The kernel unwires a freed Metal buffer asynchronously (measured ~0.5 s for 50 GB), and a
/// load right behind the unload read that memory as taken (preflight 45 GB free, 95 GB half a
/// second later). The unload answers once most of what it freed is back, or after a bound.
fn waitForUnwire(io: std.Io, wired_before: u64, freed: u64) void {
    if (wired_before == 0 or freed == 0) return;
    var waited_ms: u32 = 0;
    while (!unwireSettled(wired_before, status.getWiredMemBytes(), freed) and waited_ms < unwire_wait_max_ms and !server_state.shutdown_requested.load(.acquire)) : (waited_ms += 50) {
        if (comptime @import("builtin").is_test) _ = unwire_polls_for_test.fetchAdd(1, .acq_rel);
        std.Io.sleep(io, .fromMilliseconds(50), .real) catch return;
    }
    if (waited_ms > 0) log.info("[registry] waited {d} ms for the unloaded model's memory to unwire\n", .{waited_ms});
}

const UNWIRE_WAIT_MAX_MS: u32 = 3000;
/// How long an unload waits for its pages to leave the wired set; a test's tiny model never frees 90% of its bill.
pub var unwire_wait_max_ms: u32 = UNWIRE_WAIT_MAX_MS;
var unwire_polls_for_test = std.atomic.Value(u32).init(0);

/// Nine tenths of the freed bytes back from the wired set; other processes wire and unwire too.
pub fn unwireSettled(wired_before: u64, wired_now: u64, freed: u64) bool {
    return wired_before -| wired_now >= freed / 10 * 9;
}

test "unwireSettled: the unload waits until most of the freed bytes left the wired set" {
    const gib: u64 = 1 << 30;
    try testing.expect(!unwireSettled(53 * gib, 37 * gib, 50 * gib)); // t+0.1 s in the measured unload
    try testing.expect(unwireSettled(53 * gib, 7 * gib, 50 * gib)); // t+0.7 s
    try testing.expect(unwireSettled(53 * gib, 60 * gib, 0)); // nothing freed, nothing to wait for
    try testing.expect(!unwireSettled(10 * gib, 12 * gib, 5 * gib)); // wired grew: never underflows
}

test "waitForUnwire honors unwire_wait_max_ms" {
    try testing.expectEqual(@as(u32, UNWIRE_WAIT_MAX_MS), unwire_wait_max_ms);
    const was = unwire_wait_max_ms;
    unwire_wait_max_ms = 0;
    defer unwire_wait_max_ms = was;
    unwire_polls_for_test.store(0, .release);
    const tio = std.Io.Threaded.global_single_threaded.io();
    waitForUnwire(tio, 1 << 30, 100 << 30);
    try testing.expectEqual(@as(u32, 0), unwire_polls_for_test.load(.acquire));
}

test "waitForUnwire returns at once when shutdown_requested is set" {
    const prev_max = unwire_wait_max_ms;
    unwire_wait_max_ms = 500;
    defer unwire_wait_max_ms = prev_max;
    const prev_shutdown = server_state.shutdown_requested.swap(true, .acq_rel);
    defer server_state.shutdown_requested.store(prev_shutdown, .release);
    unwire_polls_for_test.store(0, .release);
    const tio = std.Io.Threaded.global_single_threaded.io();
    waitForUnwire(tio, 1, 10 << 30);
    try testing.expectEqual(@as(u32, 0), unwire_polls_for_test.load(.acquire));
}

/// The decode meter's context: `tokens` ids through the model in chunks of 2048, as a served prefill runs them. No
/// row of a chunk is sampled, so none reads out its logits (`skip_lm_head`).
pub fn meterPrefill(allocator: std.mem.Allocator, xfm: *Trunk, ctx: *@import("model_handle.zig").ForwardCtx, tokens: usize) !usize {
    return meterPrefillChunk(allocator, xfm, ctx, tokens, 2048);
}

/// `meterPrefill` in chunks of `chunk_max`.
fn meterPrefillChunk(allocator: std.mem.Allocator, xfm: *Trunk, ctx: *@import("model_handle.zig").ForwardCtx, tokens: usize, chunk_max: usize) !usize {
    const stride = @max(1, chunk_max);
    const ids = try allocator.alloc(i32, @min(stride, @max(1, tokens)));
    defer allocator.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(1 + (i % 1000));
    ctx.skip_lm_head = true;
    defer ctx.skip_lm_head = false;
    var done: usize = 0;
    while (done < tokens) {
        const n_chunk = @min(stride, tokens - done);
        const ti = (try @import("arch/cooler.zig").forwardIds(xfm, ids[0..n_chunk])) orelse blk: {
            const shape = [_]c_int{ 1, @intCast(n_chunk) };
            break :blk try mlx.newData(ids.ptr, &shape, .int32);
        };
        defer _ = mlx.mlx_array_free(ti);
        const logits = try xfm.forwardWith(ctx, ti);
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
        done += n_chunk;
    }
    return done;
}

/// DIAGNOSTIC (SUSHI_PREFILL_UBENCH=N): N cold one-chunk prefills per arm at load, each from an
/// empty cache, logits never projected (the chunk loop never reads them), or with `_KV=<n>` each after n tokens (an
/// arch that marks its state rolls back to the mark between chunks; any other prefills them again, untimed).
/// `_ROWS` (default 2025) is capped at the chunk admission would pick for such a prompt; `_TEXT=<abs path>` tokenized
/// for real routing; `_ARMS=0,1,1,0` runs a pass per arm, 0 on the reference EXL3 NAX GEMM body, or with
/// `_LEVER=decoded` 0 on the trunk's sorted GEMM instead of its decoded path.
pub const PrefillUbenchOpts = struct {
    n: usize = 3,
    rows: usize = 2025,
    kv: usize = 0,
    arms: []const ?bool = &.{null},
    decoded_lever: bool = false,
    text_path: ?[]const u8 = null,
    quiet: bool = false,
};

/// Where the meter's last timed chunk started and ended, and how many chunks ran (warm-up included).
pub const PrefillUbenchResult = struct {
    last_start_pos: usize = 0,
    last_end_pos: usize = 0,
    iterations: usize = 0,
};

fn prefillUbench(alloc: std.mem.Allocator, xfm: *Trunk, cfg: *const ModelConfig, tok: *Tokenizer, request_chunk: ?services_mod.RequestChunkFn) void {
    const iters = parsePrefillUbenchIters(std.mem.sliceTo(std.c.getenv("SUSHI_PREFILL_UBENCH").?, 0));
    if (iters.capped) {
        log.warn("[prefill-ubench] SUSHI_PREFILL_UBENCH={d} capped at {d} iterations (use SUSHI_PREFILL_UBENCH_ROWS for token count)\n", .{ iters.asked, iters.n });
    }
    const n = iters.n;
    const asked: usize = if (std.c.getenv("SUSHI_PREFILL_UBENCH_ROWS")) |r| std.fmt.parseInt(usize, std.mem.sliceTo(r, 0), 10) catch 2025 else 2025;
    const kv: usize = if (std.c.getenv("SUSHI_PREFILL_UBENCH_KV")) |r| std.fmt.parseInt(usize, std.mem.sliceTo(r, 0), 10) catch 0 else 0;
    const pick = request_chunk orelse {
        log.warn("[prefill-ubench] skipped: no admission hook to size the chunk\n", .{});
        return;
    };
    // A wider forward than admission would run allocates outside the load's memory bill.
    const rows = @max(1, @min(asked, pick(cfg, asked + 1, 1, xfm.cache.config, false, 0, 0, false, false)));
    var arms: [16]?bool = @splat(null);
    const n_arms = if (std.c.getenv("SUSHI_PREFILL_UBENCH_ARMS")) |r| parseUbenchArms(std.mem.sliceTo(r, 0), &arms) else 1;
    const decoded_lever = if (std.c.getenv("SUSHI_PREFILL_UBENCH_LEVER")) |l| std.mem.eql(u8, std.mem.sliceTo(l, 0), "decoded") else false;
    const text_path: ?[]const u8 = if (std.c.getenv("SUSHI_PREFILL_UBENCH_TEXT")) |path| std.mem.sliceTo(path, 0) else null;
    _ = runPrefillUbench(alloc, xfm, tok, .{
        .n = n,
        .rows = rows,
        .kv = kv,
        .arms = arms[0..n_arms],
        .decoded_lever = decoded_lever,
        .text_path = text_path,
    }) catch |err| {
        log.warn("[prefill-ubench] failed: {s}\n", .{@errorName(err)});
    };
}

/// The prefill meter's run: `opts.n` timed chunks of `opts.rows` per arm, each after `opts.kv` tokens.
pub fn runPrefillUbench(alloc: std.mem.Allocator, xfm: *Trunk, tok: ?*Tokenizer, opts: PrefillUbenchOpts) !PrefillUbenchResult {
    const tio = std.Io.Threaded.global_single_threaded.io();
    const n = @max(1, opts.n);
    const rows = @max(1, opts.rows);
    const ids = try alloc.alloc(i32, rows);
    defer alloc.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(1 + (i % 997));
    if (opts.text_path) |path| if (tok) |tk| blk: {
        const text = std.Io.Dir.cwd().readFileAlloc(tio, path, alloc, .limited(64 << 20)) catch break :blk;
        defer alloc.free(text);
        const enc = tk.encode(alloc, text) catch break :blk;
        defer alloc.free(enc);
        if (enc.len == 0) break :blk;
        for (ids, 0..) |*v, i| v.* = @intCast(enc[i % enc.len]);
    };
    defer exl3_kernels.nax_reference_override = false;
    defer @import("sushi_exl3").trunk_gemm.enabled = true;
    const had_error = mlx.errorPending();
    defer xfm.resetCache() catch {};
    const shape = [_]c_int{ 1, @intCast(rows) };
    const times = try alloc.alloc(f64, n);
    defer alloc.free(times);
    var first_ms: f64 = 0;
    var res: PrefillUbenchResult = .{};
    var ctx = xfm.defaultCtx();
    var marked = false;
    defer if (marked) arch_load.ubenchDropMark(xfm);
    if (opts.kv > 0) {
        try xfm.resetCache();
        xfm.bindOwnRows(opts.kv + rows);
        ctx = xfm.defaultCtx();
        ctx.cache.end_tokens = opts.kv + rows;
        const done_pre = try meterPrefillChunk(alloc, xfm, &ctx, opts.kv, rows);
        if (!opts.quiet) log.info("[prefill-ubench] prefilled {d} tokens\n", .{done_pre});
        marked = try arch_load.ubenchMark(xfm);
    }
    for (opts.arms) |arm| {
        if (opts.decoded_lever)
            @import("sushi_exl3").trunk_gemm.enabled = if (arm) |a| a else true
        else
            exl3_kernels.nax_reference_override = if (arm) |a| !a else false;
        var engine0 = mlx.engine.stats();
        for (0..n + 1) |iter| {
            if (opts.kv == 0) {
                try xfm.resetCache();
                xfm.bindOwnRows(rows);
                ctx = xfm.defaultCtx();
                ctx.cache.end_tokens = rows;
            } else if (ctx.cache.step != opts.kv) {
                if (marked) {
                    try arch_load.ubenchRollback(xfm, &ctx);
                } else {
                    try xfm.resetCache();
                    xfm.bindOwnRows(opts.kv + rows);
                    ctx = xfm.defaultCtx();
                    ctx.cache.end_tokens = opts.kv + rows;
                    _ = try meterPrefillChunk(alloc, xfm, &ctx, opts.kv, rows);
                }
            }
            if (iter == 1) {
                mlx.engine.resetKernelProfile();
                engine0 = mlx.engine.stats();
            }
            ctx.skip_lm_head = true;
            res.last_start_pos = ctx.cache.step;
            const ti = try mlx.newData(ids.ptr, &shape, .int32);
            defer _ = mlx.mlx_array_free(ti);
            var sw = io_util.Stopwatch.init(tio);
            const out = xfm.forwardWith(&ctx, ti) catch |err| {
                mlx.dropLatchedErrorUnless(had_error);
                if (!opts.quiet) log.warn("[prefill-ubench] forward failed: {s}\n", .{@errorName(err)});
                return err;
            };
            defer _ = mlx.mlx_array_free(out);
            mlx.check(mlx.mlx_array_eval(out)) catch |err| {
                mlx.dropLatchedErrorUnless(had_error);
                if (!opts.quiet) log.warn("[prefill-ubench] eval failed: {s}\n", .{@errorName(err)});
                return err;
            };
            res.last_end_pos = ctx.cache.step;
            res.iterations += 1;
            const ms = @as(f64, @floatFromInt(sw.read())) / 1.0e6;
            if (iter > 0) times[iter - 1] = ms else first_ms = ms;
        }
        std.mem.sortUnstable(f64, times, {}, std.sort.asc(f64));
        if (!opts.quiet) {
            log.info("[prefill-ubench] arm={s} rows={d} kv={d} n={d} median {d:.2} ms min {d:.2} max {d:.2} ({d:.1} tok/s), untimed first {d:.2} ms\n", .{
                if (arm) |a| (if (a) "1" else "0") else "shipped", rows, opts.kv, n, times[n / 2], times[0], times[n - 1],
                @as(f64, @floatFromInt(rows)) / times[n / 2] * 1000.0, first_ms,
            });
            const engine1 = mlx.engine.stats();
            if (engine1.dispatches > engine0.dispatches) {
                const chunks: f64 = @floatFromInt(n);
                log.info("[prefill-ubench] engine: {d:.1} dispatches, {d:.1} barriers, {d:.1} command buffers, {d:.1} waits, {d:.3} ms GPU busy, {d:.3} ms idle between passes per chunk\n", .{
                    @as(f64, @floatFromInt(engine1.dispatches - engine0.dispatches)) / chunks,
                    @as(f64, @floatFromInt(engine1.barriers - engine0.barriers)) / chunks,
                    @as(f64, @floatFromInt(engine1.submits - engine0.submits)) / chunks,
                    @as(f64, @floatFromInt(engine1.waits - engine0.waits)) / chunks,
                    @as(f64, @floatFromInt(engine1.gpu_busy_ns - engine0.gpu_busy_ns)) / 1e6 / chunks,
                    @as(f64, @floatFromInt(engine1.gpu_gap_ns - engine0.gpu_gap_ns)) / 1e6 / chunks,
                });
                mlx.engine.logKernelProfile(chunks);
            }
        }
    }
    return res;
}

/// Upper bound on `SUSHI_PREFILL_UBENCH=<N>` iterations so passing a token count (e.g. `4096`)
/// instead of an iteration count does not run thousands of cold prefill chunks.
const PREFILL_UBENCH_MAX_ITERS: usize = 64;

const PrefillUbenchIters = struct { n: usize, capped: bool, asked: usize };

fn parsePrefillUbenchIters(raw: []const u8) PrefillUbenchIters {
    const parsed = std.fmt.parseInt(usize, raw, 10) catch return .{ .n = 3, .capped = false, .asked = 3 };
    const clamped = @max(1, parsed);
    if (clamped > PREFILL_UBENCH_MAX_ITERS) {
        return .{ .n = PREFILL_UBENCH_MAX_ITERS, .capped = true, .asked = clamped };
    }
    return .{ .n = clamped, .capped = false, .asked = clamped };
}

test "prefill ubench iteration parser caps token-sized values and keeps normal counts" {
    const t = std.testing;
    try t.expectEqual(PrefillUbenchIters{ .n = 3, .capped = false, .asked = 3 }, parsePrefillUbenchIters("3"));
    try t.expectEqual(PrefillUbenchIters{ .n = 1, .capped = false, .asked = 1 }, parsePrefillUbenchIters("0"));
    try t.expectEqual(PrefillUbenchIters{ .n = 3, .capped = false, .asked = 3 }, parsePrefillUbenchIters("bad"));
    try t.expectEqual(PrefillUbenchIters{ .n = 64, .capped = false, .asked = 64 }, parsePrefillUbenchIters("64"));
    try t.expectEqual(PrefillUbenchIters{ .n = 64, .capped = true, .asked = 4096 }, parsePrefillUbenchIters("4096"));
}

/// `_ARMS` list: each comma-separated entry is an arm, `0` the reference, anything else the shipped one.
fn parseUbenchArms(raw: []const u8, out: *[16]?bool) usize {
    var n: usize = 0;
    var it = std.mem.tokenizeScalar(u8, raw, ',');
    while (it.next()) |a| {
        if (n == out.len) break;
        out[n] = a[0] != '0';
        n += 1;
    }
    return @max(n, 1);
}

test "prefill ubench arms parse one entry per comma, 0 the reference and an empty list the shipped arm" {
    var arms: [16]?bool = @splat(null);
    try std.testing.expectEqual(@as(usize, 4), parseUbenchArms("0,1,1,0", &arms));
    try std.testing.expectEqualSlices(?bool, &.{ false, true, true, false }, arms[0..4]);
    arms = @splat(null);
    try std.testing.expectEqual(@as(usize, 1), parseUbenchArms("", &arms));
    try std.testing.expectEqual(@as(?bool, null), arms[0]);
    try std.testing.expectEqual(@as(usize, 16), parseUbenchArms("1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0", &arms));
}

test "preloadCpuState refuses an unsupported checkpoint format by name" {
    // The verdict is a NAMED load error the client sees as a 503, never a
    // stub config.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "g");
    try tmp.dir.writeFile(io, .{ .sub_path = "g/model-Q4_K_M.gguf", .data = "GGUF" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/g", .{buf[0..root_len]});
    defer testing.allocator.free(path);
    try testing.expectError(error.ModelFormatUnsupported, preloadCpuState(testing.allocator, io, path));
}

test "preloadCpuState frees the parsed config when the tokenizer then fails to read" {
    const io = std.testing.io;
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // qwen4's config owns a path of its own (`ngram_table_path`).
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "not json" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    if (preloadCpuState(testing.allocator, io, dir)) |state| {
        var s = state;
        freeCpuState(testing.allocator, &s);
        return error.TestExpectedError;
    } else |_| {}
}

test "every real streamed pack and source on this box plans a streamed load" {
    const t = std.testing;
    // A box with none of the packs proves nothing: the test skips, never passes.
    var planned: usize = 0;
    const Case = struct { name: []const u8, layout: expert_stream_mod.quant.Layout, tower: u64 };
    for ([_]Case{
        .{ .name = "Qwen3.8-Flash-Next-Sushi-2.6bpw", .layout = .exl3_k4, .tower = 597_327_776 },
        .{ .name = "Qwen3.8-Flash-Next-Sushi-4bpw", .layout = .exl3_k4, .tower = 597_327_776 },
        .{ .name = "Qwen/Qwen3.8-Flash-Next", .layout = .bf16_fused, .tower = 597_327_776 },
        .{ .name = "MiMo-V2.6-Flash-Sushi-2.3bpw", .layout = .exl3_k4, .tower = 1_457_188_864 },
        .{ .name = "GLM-5.3-Flash-Sushi-2.3bpw", .layout = .exl3_k4, .tower = 493_389_824 },
        .{ .name = "GLM-5.3-Flash-Sushi-2.5bpw", .layout = .exl3_k4, .tower = 493_389_824 },
        .{ .name = "GLM-5.3-Flash-BF16", .layout = .bf16_individual, .tower = 1_127_254_016 },
        .{ .name = "GLM-5.3-Flash-FP8", .layout = .fp8_individual, .tower = 1_127_254_016 },
    }) |case| {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = try @import("test_models.zig").packPath(&path_buf, case.name);
        var config = model_mod.parseConfig(t.io, t.allocator, path) catch continue;
        defer config.deinit(t.allocator);
        planned += 1;
        const plan = try planExpertStreaming(t.io, t.allocator, &config, path, 60 << 30, false);
        try t.expectEqual(case.layout, plan.layout);
        try t.expect(plan.cache.slots_per_layer > 1);
        try t.expect(plan.split.trunk > 0 and plan.split.trunk < 40 << 30);
        try t.expectEqual(@as(u64, 0), plan.split.vision);
        try t.expectEqual(case.tower, plan.vision.tower_bytes);
        const seen = try planExpertStreaming(t.io, t.allocator, &config, path, 60 << 30, true);
        try t.expectEqual(case.tower, seen.split.vision);
        try t.expectEqual(plan.split.trunk, seen.split.trunk);
        try t.expectEqual(seen.vision.slots_with.?, seen.cache.slots_per_layer);
        // Slots are whole per layer: a tower smaller than one slot across the layers, or a pack that fits in full, costs none.
        try t.expect(seen.cache.slots_per_layer <= plan.cache.slots_per_layer);
    }
    if (planned == 0) return error.SkipZigTest;
}

test "planExpertStreamingWith takes a resident drafter out of the expert cache" {
    const t = testing;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try @import("test_models.zig").packPath(&path_buf, "Qwen3.8-Flash-Next-Sushi-2.6bpw");
    var config = model_mod.parseConfig(t.io, t.allocator, path) catch return error.SkipZigTest;
    defer config.deinit(t.allocator);
    const drafter: u64 = 2 << 30;
    const without = try planExpertStreamingWith(t.io, t.allocator, &config, path, 32 << 30, false, 0);
    const with = try planExpertStreamingWith(t.io, t.allocator, &config, path, 32 << 30, false, drafter);
    try t.expectEqual(without.split.trunk + drafter, with.split.trunk);
    try t.expect(with.cache.slots_per_layer < without.cache.slots_per_layer);
    try t.expect(without.cache.cache_bytes - with.cache.cache_bytes >= drafter - drafter / 8);
}

test "a failed cold load drops the MLX error it latched and keeps one latched before it" {
    try mlx.requireGpu();
    mlx.installErrorHandler();
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/m", 1);
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = testing.io;
    var req = LoadRequest{ .entry = entry, .config = undefined, .tok = undefined, .chat_config = undefined, .model_dir = "" };

    try testing.expect(!mlx.errorPending());
    mlx.latchErrorForTest("[load] the load's own failure");
    failLoadRequest(&sch, &req, error.LoadFailed, false);
    try testing.expect(!mlx.errorPending());

    mlx.latchErrorForTest("[decode] another request's failure");
    failLoadRequest(&sch, &req, error.LoadFailed, true);
    try testing.expect(mlx.errorPending());
    mlx.dropLatchedErrorUnless(false);
}

test "a failed cold load hands its error over as it is, a refusal for memory or a setting and any other failure alike" {
    try mlx.requireGpu();
    mlx.installErrorHandler();
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/m", 1);
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.registry = reg;
    sch.io = testing.io;
    var req = LoadRequest{ .entry = entry, .config = undefined, .tok = undefined, .chat_config = undefined, .model_dir = "" };

    for ([_]anyerror{ error.InsufficientMemory, error.OutOfMemory, error.SsdBudgetBelowResident, error.ExpertCacheDoesNotFit }) |memory| {
        failLoadRequest(&sch, &req, memory, false);
        try testing.expectEqual(memory, req.outcome.failed);
    }
    failLoadRequest(&sch, &req, error.LoadFailed, false);
    try testing.expectEqual(error.LoadFailed, req.outcome.failed);
}

// ── Prefix-cache attach ──

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// A one-shard model dir and a private cache dir (`SUSHI_PREFIX_CACHE_DIR`) under a tmp dir, and a stub entry.
const AttachFixture = struct {
    tmp: std.testing.TmpDir,
    reg: *ModelRegistry,
    entry: *LoadedModel,
    config: ModelConfig = .{},
    cache_dir: [:0]u8,

    fn init(self: *AttachFixture) !void {
        const io = testing.io;
        const a = testing.allocator;
        self.tmp = testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        try self.tmp.dir.createDirPath(io, "m");
        try self.tmp.dir.createDirPath(io, "c");
        try self.tmp.dir.writeFile(io, .{ .sub_path = "m/w.safetensors", .data = "x" });
        var buf: [512]u8 = undefined;
        const root = buf[0..try self.tmp.dir.realPath(io, &buf)];
        const model_dir = try std.fmt.allocPrint(a, "{s}/m", .{root});
        defer a.free(model_dir);
        self.cache_dir = try std.fmt.allocPrintSentinel(a, "{s}/c", .{root}, 0);
        errdefer a.free(self.cache_dir);
        self.reg = try ModelRegistry.init(a, io, null, 3, 0, null);
        errdefer self.reg.deinit();
        self.entry = try self.reg.registerStub("m", model_dir, 1);
        self.config = .{};
        self.entry.config = &self.config;
        _ = setenv("SUSHI_PREFIX_CACHE_DIR", self.cache_dir.ptr, 1);
    }

    fn deinit(self: *AttachFixture) void {
        _ = unsetenv("SUSHI_PREFIX_CACHE_DIR");
        if (self.entry.prefix_cache) |*hc| hc.deinit();
        self.entry.prefix_cache = null;
        self.entry.config = null;
        self.reg.deinit();
        testing.allocator.free(self.cache_dir);
        self.tmp.cleanup();
    }

    fn settings(ram: bool) CacheAttach {
        return .{ .capacity = 4, .ram_enabled = ram, .mem_bytes = 0, .mem_resolver = null, .disk_resolver = null, .ssm_checkpoint_stride = 0, .ssm_checkpoint_max = 16 };
    }
};

test "attachPrefixCache: SSD-only builds a tier-only cache with the tier's policy and a started writer" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(false), 1 << 30, .load);

    try testing.expect(!f.config.prefix_cache_disk_declined);
    const hc = &f.entry.prefix_cache.?;
    const disk = &hc.disk.?;
    try testing.expect(!hc.ram_enabled);
    try testing.expectEqual(@as(u64, 1 << 30), disk.max_bytes);
    try testing.expectEqual(@as(u64, 1 << 30), disk.operator_cap);
    try testing.expectEqual(prefix_cache_mod.ssdFirstActive(&f.config, true, false), hc.ssd_first);
    try testing.expectEqual(hc.ssd_first, disk.ssd_first);
    try testing.expect(disk.writer != null);
    try testing.expectEqual(server_state.disk_writer_permit_bytes, disk.writer_permit_bytes);
    try testing.expectEqual(@as(usize, kv_disk_cache.SSM_DISK_MAX_PER_ENTRY), disk.ssm_max_per_entry);
    try testing.expectEqual(trunk.ThinPolicy.min_span_recency, disk.cp_thin);
    try testing.expectEqual(trunk.ThinPolicy.min_span, hc.cp_thin);
    try testing.expectEqual(@as(u32, 16), f.entry.ssm_checkpoint_max);
    try testing.expectEqual(@as(u32, 16), hc.ssm_checkpoint_max);
}

test "attachPrefixCache: at a load, an allocation that fails in the tier's grown-state spec leaves the tier declined, never an error after the load published its pointers" {
    const own = try arch_config.releaseOwn("dsv41") orelse return error.SkipZigTest;
    var induced: usize = 0;
    for (0..256) |fail_at| {
        var f: AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.config.model_type = "deepseek_v41";
        f.config.dsv41 = own;
        var settings = AttachFixture.settings(false);
        settings.ssm_checkpoint_stride = 512;
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_at });
        attachPrefixCache(failing.allocator(), testing.io, f.entry, settings, 1 << 30, .load);
        if (!failing.has_induced_failure) break;
        induced += 1;
        try testing.expectEqual(f.entry.prefix_cache == null, f.config.prefix_cache_disk_declined);
    }
    try testing.expect(induced > 0);
}

test "attachPrefixCache: a tier attached at a load publishes its namespace, so the loading model owns it before it is ready" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(false), 1 << 30, .load);
    const disk = &f.entry.prefix_cache.?.disk.?;
    const ns = disk_placement.namespaceOfRoot(disk.root, disk.private_root);
    try testing.expect(ns != 0);
    try testing.expectEqual(ns, f.entry.disk_stats.snapshot().namespace);
}

test "attachPrefixCache: RAM beside the tier keeps the RAM cache and the legacy checkpoint cap" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 1 << 30, .load);

    try testing.expect(!f.config.prefix_cache_disk_declined);
    const hc = &f.entry.prefix_cache.?;
    try testing.expect(hc.ram_enabled);
    try testing.expectEqual(@as(usize, kv_disk_cache.SSM_DISK_MAX_PER_ENTRY_LEGACY), hc.disk.?.ssm_max_per_entry);
    try testing.expectEqual(trunk.ThinPolicy.oldest, hc.disk.?.cp_thin);
    try testing.expect(!hc.ssd_first);
}

test "attachPrefixCache: the RAM cache keeps as many conversations as the model's max_concurrent, and a reload takes the new count" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    var l: @import("ledger.zig").Ledger = .{};
    f.config.static_ledger = &l;
    defer f.config.static_ledger = null;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    try testing.expectEqual(@as(u32, 1), f.entry.prefix_cache.?.max_entries);
    try testing.expectEqual(@as(u32, 1), f.entry.prefix_cache.?.session_floor);

    f.config.max_concurrent = 3;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    try testing.expectEqual(@as(u32, 3), f.entry.prefix_cache.?.max_entries);
    try testing.expectEqual(@as(u32, 3), f.entry.prefix_cache.?.session_floor);
}

fn retainAttachConversation(cache: *prefix_cache_mod.HotPrefixCache, id: u32) !bool {
    const tokens = [_]u32{ id, id + 100 };
    return cache.retainNewEntry(.{
        .tokens = try testing.allocator.dupe(u32, &tokens),
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(trunk.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = trunk.KVQuantConfig.dense },
        .last_used = id,
        .quant_config = trunk.KVQuantConfig.dense,
        .kv_bytes = 20,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
}

test "attachPrefixCache: a reload with a smaller max_concurrent drops conversations past the new count and keeps the newest" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.config.max_concurrent = 4;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    const hc = &f.entry.prefix_cache.?;
    for (1..5) |i| try testing.expect(try retainAttachConversation(hc, @intCast(i)));
    try testing.expectEqual(@as(usize, 4), hc.entries.items.len);

    f.config.max_concurrent = 1;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(u32, 4), hc.entries.items[0].tokens[0]);
}

test "attachPrefixCache: a shrink leaves a conversation a live slot has checked out" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.config.max_concurrent = 4;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    const hc = &f.entry.prefix_cache.?;
    for (1..5) |i| try testing.expect(try retainAttachConversation(hc, @intCast(i)));
    hc.entries.items[0].checkout = .{ .slot = 7, .kind = .whole };

    f.config.max_concurrent = 1;
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(true), 0, .load);
    // The checked-out entry occupies the whole new count, so every evictable one goes.
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expect(hc.entries.items[0].checkout != null);
    try testing.expectEqual(@as(u32, 1), hc.entries.items[0].tokens[0]);
}

test "attachPrefixCache: a tier the resolver refuses is recorded as declined, and SSD-only then builds no cache" {
    const Refuse = struct {
        fn resolve(_: *model_mod.ModelConfig, _: []const u8, _: u64, _: bool) ?disk_placement.DefaultDiskBudget {
            return null;
        }
    };
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    var s = AttachFixture.settings(false);
    s.disk_resolver = Refuse.resolve;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, 1 << 30, .load);
    try testing.expect(f.config.prefix_cache_disk_declined);
    try testing.expect(f.entry.prefix_cache == null);

    s.ram_enabled = true;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, 1 << 30, .load);
    try testing.expect(f.config.prefix_cache_disk_declined);
    try testing.expect(f.entry.prefix_cache.?.ram_enabled);
    try testing.expect(f.entry.prefix_cache.?.disk == null);
    try testing.expect(!f.entry.prefix_cache.?.ssd_first);
}

test "attachPrefixCache: an SSD ask of zero declines nothing and builds no SSD-only cache" {
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    attachPrefixCache(testing.allocator, testing.io, f.entry, AttachFixture.settings(false), 0, .load);
    try testing.expect(!f.config.prefix_cache_disk_declined);
    try testing.expect(f.entry.prefix_cache == null);
}

const RoomProbe = struct {
    var free: u64 = 0;
    fn probe(_: []const u8) ?disk_placement.VolumeSpace {
        return .{ .free = free, .total = 1 << 40 };
    }
    fn refuse(_: *model_mod.ModelConfig, _: []const u8, _: u64, _: bool) ?disk_placement.DefaultDiskBudget {
        return null;
    }
};

/// A load that declined its SSD tier (the resolver refused), with the ask `source` and a volume probe of `free`.
fn declinedFixture(f: *AttachFixture, ram: bool, source: @import("settings_resolve.zig").Source, free: u64) !CacheAttach {
    server_state.setDiskAsk(1 << 30, source);
    var s = AttachFixture.settings(ram);
    s.disk_resolver = RoomProbe.refuse;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, 1 << 30, .load);
    try testing.expect(f.config.prefix_cache_disk_declined);
    RoomProbe.free = free;
    s.disk_resolver = null;
    s.space_probe = RoomProbe.probe;
    return s;
}

test "rearmDiskTier: a declined SSD tier stays off without room above the reserve and arms when it returns" {
    const saved = bills.diskAsk();
    defer server_state.setDiskAsk(saved.bytes, saved.source);
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    var s = try declinedFixture(&f, false, .default, disk_placement.DISK_FREE_RESERVE);

    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(f.config.prefix_cache_disk_declined);
    try testing.expect(f.entry.prefix_cache == null);

    RoomProbe.free = disk_placement.DISK_FREE_RESERVE + (8 << 30);
    s.disk_resolver = RoomProbe.refuse;
    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(f.config.prefix_cache_disk_declined);
    try testing.expect(f.entry.prefix_cache == null);

    s.disk_resolver = null;
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(!f.config.prefix_cache_disk_declined);
    const disk = &f.entry.prefix_cache.?.disk.?;
    try testing.expectEqual(@as(u64, 1 << 30), disk.max_bytes);
    try testing.expect(disk.writer != null);
    try testing.expectEqual(f.entry.prefix_cache.?.ssd_first, disk.ssd_first);
    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
}

test "rearmDiskTier: an SSD size named in settings arms a declined tier on a full volume, a size of zero does not" {
    const saved = bills.diskAsk();
    defer server_state.setDiskAsk(saved.bytes, saved.source);
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    const s = try declinedFixture(&f, false, .default, 0);
    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));

    server_state.setDiskAsk(0, .model_settings);
    try testing.expect(!rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(f.config.prefix_cache_disk_declined);

    server_state.setDiskAsk(2 << 30, .model_settings);
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(!f.config.prefix_cache_disk_declined);
    try testing.expectEqual(@as(u64, 2 << 30), f.entry.prefix_cache.?.disk.?.max_bytes);
}

test "rearmDiskTier: a RAM cache the load built keeps its object and entries when the tier joins it" {
    const saved = bills.diskAsk();
    defer server_state.setDiskAsk(saved.bytes, saved.source);
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    const s = try declinedFixture(&f, true, .default, disk_placement.DISK_FREE_RESERVE + (8 << 30));
    const before = &f.entry.prefix_cache.?;
    try testing.expect(before.disk == null);

    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expectEqual(before, &f.entry.prefix_cache.?);
    try testing.expect(before.ram_enabled);
    try testing.expect(before.disk != null);
    try testing.expectEqual(prefix_cache_mod.ssdFirstActive(&f.config, true, true), before.ssd_first);
}

test "rearmDiskTier: re-resolves ssd_idle_mem when SSD-first arms onto an existing RAM cache" {
    const saved = bills.diskAsk();
    defer server_state.setDiskAsk(saved.bytes, saved.source);
    const Resolver = struct {
        fn resolve(cfg: *model_mod.ModelConfig, asked: u64, _: BudgetRevise, ssd_idle_out: *u64) u64 {
            // Mirror production `resolvePrefixCacheMem`: idle allowance is only nonzero once SSD is active.
            ssd_idle_out.* = if (cfg.prefix_cache_disk_declined) 0 else asked;
            return asked;
        }
    };
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    if (@import("arch/registry.zig").ofModelType("hy_v4_flash") != null) {
        f.config.model_type = "hy_v4_flash";
    }
    server_state.setDiskAsk(1 << 30, .default);
    var s = AttachFixture.settings(true);
    s.mem_bytes = 256 << 20;
    s.mem_resolver = Resolver.resolve;
    s.disk_resolver = RoomProbe.refuse;
    s.ssm_checkpoint_stride = 256;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, 1 << 30, .load);
    try testing.expect(f.config.prefix_cache_disk_declined);
    try testing.expectEqual(@as(u64, 0), f.entry.prefix_cache.?.ssd_idle_mem);

    RoomProbe.free = disk_placement.DISK_FREE_RESERVE + (8 << 30);
    s.disk_resolver = null;
    s.space_probe = RoomProbe.probe;
    try testing.expect(rearmDiskTier(testing.allocator, testing.io, f.entry, s, "test"));
    try testing.expect(!f.config.prefix_cache_disk_declined);
    try testing.expectEqual(@as(u64, 256 << 20), f.entry.prefix_cache.?.ssd_idle_mem);
}

test "attachPrefixCache: hy4flash keeps disk_checkpoint_cap 160, min_span_recency, and ssd_first under --prefix-cache-mem > 0" {
    if (@import("arch/registry.zig").ofModelType("hy_v4_flash") == null) return error.SkipZigTest;
    var f: AttachFixture = undefined;
    try f.init();
    defer f.deinit();
    f.config.model_type = "hy_v4_flash";
    var s = AttachFixture.settings(true);
    s.ssm_checkpoint_stride = 256;
    attachPrefixCache(testing.allocator, testing.io, f.entry, s, 1 << 30, .load);
    const hc = &f.entry.prefix_cache.?;
    try testing.expect(hc.ssd_first);
    try testing.expectEqual(trunk.ThinPolicy.min_span_recency, hc.cp_thin);
    try testing.expectEqual(trunk.ThinPolicy.min_span_recency, hc.disk.?.cp_thin);
    try testing.expectEqual(@as(usize, 160), hc.disk.?.ssm_max_per_entry);
}

// ── Bill pins ──
// One test per load-time bill function, on the committed fixture config of every served pack.


fn readLoadLogForTest(path: [*:0]const u8, buf: []u8) []const u8 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return buf[0..0];
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, buf.ptr, buf.len);
    return buf[0..if (n > 0) @intCast(n) else 0];
}

test "an MLX error latched during a load is named in the log and does not reach the first request" {
    const dir = "/tmp/sushi-load-latch";
    const path = dir ++ "/s.log";
    _ = std.c.mkdir(dir, @as(std.c.mode_t, 0o755));
    _ = std.c.unlink(path);
    try log.openFile(path, 0);
    defer {
        log.closeFile();
        _ = std.c.unlink(path);
    }
    mlx.installErrorHandler();
    var scratch: [512]u8 = undefined;
    _ = mlx.takeError(&scratch);

    mlx.latchErrorForTest("[array] expected a non-empty mlx_array");
    try testing.expect(mlx.errorPending());
    settleLoadLatch(false);
    try testing.expect(!mlx.errorPending());
    try mlx.checkError();
    mlx.latchErrorForTest("[decode] another request's failure");
    settleLoadLatch(true);
    try testing.expect(mlx.errorPending());
    _ = mlx.takeError(&scratch);

    log.closeFile();
    var buf: [2048]u8 = undefined;
    const text = readLoadLogForTest(path, &buf);
    try testing.expect(std.mem.indexOf(u8, text, "expected a non-empty mlx_array") != null);
}

test "a saved ctx_size above the window the loaded config has is refused by name; a flag, an auto context and a fitting value are not" {
    var buf: [256]u8 = undefined;
    var c = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262144, .overrides = .{ .ctx = 1048576 }};
    const line = contextWindowRefusal(&buf, &c, 0).?;
    try testing.expectEqualStrings("[model-settings] ctx_size 1048576 is above the 262144-token window this model has without yarn_factor; lower ctx_size or set yarn_factor", line);

    c.rope_yarn = true;
    c.yarn_factor = 2;
    c.yarn_orig_max_pos = 262144;
    c.max_position_embeddings = 524288;
    c.overrides.yarn_factor = 2;
    try testing.expectEqualStrings("[model-settings] ctx_size 1048576 is above the 524288-token window this model has with yarn_factor 2; lower ctx_size or yarn_factor", contextWindowRefusal(&buf, &c, 0).?);

    c.overrides.ctx = 524288;
    try testing.expect(contextWindowRefusal(&buf, &c, 0) == null);
    c.overrides.ctx = 0;
    try testing.expect(contextWindowRefusal(&buf, &c, 0) == null);
    // An explicit launch flag outranks the file, so the file's value is not what loads.
    c.overrides.ctx = 1048576;
    try testing.expect(contextWindowRefusal(&buf, &c, 100000) == null);
}

test "an explicit --ctx-size above the window is refused by name, under the yarn_factor in force; 0 and a fitting value are not" {
    var buf: [256]u8 = undefined;
    var c = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262144 };
    try testing.expectEqualStrings("--ctx-size 1048576 is above the 262144-token window this model has without yarn_factor; lower --ctx-size or set yarn_factor", contextWindowRefusal(&buf, &c, 1048576).?);
    try testing.expect(contextWindowRefusal(&buf, &c, 262144) == null);
    try testing.expect(contextWindowRefusal(&buf, &c, 0) == null);

    c.rope_yarn = true;
    c.yarn_factor = 2;
    c.yarn_orig_max_pos = 262144;
    c.max_position_embeddings = 524288;
    c.overrides.yarn_factor = 2;
    try testing.expectEqualStrings("--ctx-size 1048576 is above the 524288-token window this model has with yarn_factor 2; lower --ctx-size or yarn_factor", contextWindowRefusal(&buf, &c, 1048576).?);
    try testing.expect(contextWindowRefusal(&buf, &c, 524288) == null);

    // The flag outranks the file: a fitting flag loads whatever the file holds, a too-large one is the flag's refusal.
    c.overrides.ctx = 1048576;
    try testing.expect(contextWindowRefusal(&buf, &c, 100000) == null);
    try testing.expect(std.mem.startsWith(u8, contextWindowRefusal(&buf, &c, 2000000).?, "--ctx-size 2000000 "));
}

test "a prefill chunk min the arch cannot run is a refusal the next load retries when the file names it, fixed when the flag does" {
    const saved = settings_resolve.launch;
    defer settings_resolve.launch = saved;
    var cfg = @import("bills_fixtures_test.zig").mimoV2BillConfig();
    var buf: [512]u8 = undefined;
    settings_resolve.launch = .{};
    cfg.overrides.prefill_chunk_min = 8192;
    const file = launchRefusal(&buf, &cfg, null, 0) orelse return error.TestExpectedRefusal;
    var retried = false;
    for (@import("model_registry.zig").refusals) |name| retried = retried or std.mem.eql(u8, name, @errorName(file.err));
    try testing.expect(retried);
    cfg.overrides.prefill_chunk_min = null;
    settings_resolve.launch = .{ .prefill_chunk_min = 8192 };
    const flag = launchRefusal(&buf, &cfg, null, 0) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.LaunchFlagUnsupported, flag.err);
}

test "a launch flag or saved kv_quant the arch cannot act on is refused with its line, the same answer for the pre-check and the load" {
    if (@import("arch/registry.zig").ofModelType("deepseek_v41") == null) return error.SkipZigTest;
    var buf: [384]u8 = undefined;
    const dsv = ModelConfig{ .model_type = "deepseek_v41" };
    const r = launchRefusal(&buf, &dsv, trunk.KVQuantConfig.affine(8), 0).?;
    try testing.expect(r.err == error.LaunchFlagUnsupported);
    try testing.expect(std.mem.startsWith(u8, r.line, "--kv-quant has no effect on "));
    try testing.expect(launchRefusal(&buf, &dsv, null, 0) == null);
}

test "a model of no served arch is refused as such before any launch flag it cannot act on" {
    var buf: [384]u8 = undefined;
    const other = ModelConfig{ .model_type = "mistral", .drop_expert = 4 };
    const r = launchRefusal(&buf, &other, trunk.KVQuantConfig.affine(8), 0).?;
    try testing.expect(r.err == error.ArchitectureUnsupported);
    try testing.expect(std.mem.startsWith(u8, r.line, "model_type \"mistral\" is not served by this build ("));
}

test "model settings: Hy4-Flash answers max_concurrent by its load, held to its joined rows where it joins and fixed at 1 where it cannot" {
    const saved = server_state.max_concurrent_flag;
    defer server_state.max_concurrent_flag = saved;
    defer server_state.setMaxConcurrentFile(server_state.maxConcurrentFile());
    server_state.max_concurrent_flag = null;
    server_state.setMaxConcurrentFile(null);

    var off = ModelConfig{ .model_type = "hy_v4_flash" };
    try testing.expect(arch_config.exclusiveDecode(&off));
    applyModelSettings(&off, .{ .max_concurrent = 4 });
    try testing.expectEqual(@as(u32, 1), off.max_concurrent);
    try testing.expectEqual(@as(u32, 1), arch_flags.settingsFit(&off).max_concurrent_cap);

    var joins = ModelConfig{ .model_type = "hy_v4_flash" };
    joins.expert_resident = true;
    joins.cooler.for_test = true;
    const scope = @import("sushi_exl3").device.forceMatrix(false);
    defer scope.end();
    try testing.expect(!arch_config.exclusiveDecode(&joins));
    try testing.expectEqual(@as(u32, 8), arch_flags.settingsFit(&joins).max_concurrent_cap);
    // No setting: the default is one request, joined rows or not.
    applyModelSettings(&joins, .{});
    try testing.expectEqual(@as(u32, 1), joins.max_concurrent);
    // A server default of 8 reaches a joining load, held to its rows; a load that cannot join stays at 1.
    server_state.setMaxConcurrentFile(8);
    applyModelSettings(&joins, .{});
    try testing.expectEqual(@as(u32, 8), joins.max_concurrent);
    applyModelSettings(&off, .{});
    try testing.expectEqual(@as(u32, 1), off.max_concurrent);
    server_state.setMaxConcurrentFile(16);
    applyModelSettings(&joins, .{});
    try testing.expectEqual(@as(u32, 8), joins.max_concurrent);
    server_state.setMaxConcurrentFile(null);
    applyModelSettings(&joins, .{ .max_concurrent = 4 });
    try testing.expectEqual(@as(u32, 4), joins.max_concurrent);
    applyModelSettings(&joins, .{ .max_concurrent = 12 });
    try testing.expectEqual(@as(u32, 8), joins.max_concurrent);
}

test "model settings: max_concurrent is the launch flag, else the model key, else the saved server key, else 1; a value is held to the batch width, and a never-batching arch is fixed at 1" {
    const saved = server_state.max_concurrent_flag;
    defer server_state.max_concurrent_flag = saved;
    defer server_state.setMaxConcurrentFile(server_state.maxConcurrentFile());
    server_state.max_concurrent_flag = null;
    server_state.setMaxConcurrentFile(null);

    var qwen = ModelConfig{ .model_type = "qwen4_exp" };
    applyModelSettings(&qwen, .{});
    try testing.expectEqual(@as(u32, 1), qwen.max_concurrent);
    try testing.expectEqual(model_mod.ConcurrencySource.default, qwen.max_concurrent_source);

    server_state.setMaxConcurrentFile(3);
    applyModelSettings(&qwen, .{});
    try testing.expectEqual(@as(u32, 3), qwen.max_concurrent);
    try testing.expectEqual(model_mod.ConcurrencySource.server_key, qwen.max_concurrent_source);

    applyModelSettings(&qwen, .{ .max_concurrent = 2 });
    try testing.expectEqual(@as(u32, 2), qwen.max_concurrent);
    try testing.expectEqual(model_mod.ConcurrencySource.model_key, qwen.max_concurrent_source);

    // A model that owns its state only at runtime is not fixed by the config.
    try testing.expect(!arch_config.exclusiveDecode(&ModelConfig{ .model_type = "deepseek_v41" }));
    try testing.expect(arch_config.exclusiveDecode(&ModelConfig{ .model_type = "hy_v4_flash" }));

    // An explicit launch flag outranks the model's key and the saved server key.
    server_state.max_concurrent_flag = 4;
    applyModelSettings(&qwen, .{ .max_concurrent = 2 });
    try testing.expectEqual(@as(u32, 4), qwen.max_concurrent);
    try testing.expectEqual(model_mod.ConcurrencySource.flag, qwen.max_concurrent_source);

    server_state.max_concurrent_flag = null;
    var ds = ModelConfig{ .model_type = "deepseek_v41" };
    applyModelSettings(&ds, .{ .max_concurrent = 4 });
    try testing.expectEqual(@as(u32, 4), ds.max_concurrent);
    var hy4 = ModelConfig{ .model_type = "hy_v4_flash" };
    applyModelSettings(&hy4, .{ .max_concurrent = 8 });
    try testing.expectEqual(@as(u32, 1), hy4.max_concurrent);
    applyModelSettings(&hy4, .{});
    try testing.expectEqual(@as(u32, 1), hy4.max_concurrent);

    // A model runs no more rows than its batched tick carries (qwen4 joins 8), whoever asked for more.
    var batched = ModelConfig{ .model_type = "qwen4_exp" };
    applyModelSettings(&batched, .{ .max_concurrent = 12 });
    try testing.expectEqual(@as(u32, 8), batched.max_concurrent);
    server_state.setMaxConcurrentFile(12);
    applyModelSettings(&batched, .{});
    try testing.expectEqual(@as(u32, 8), batched.max_concurrent);
    server_state.max_concurrent_flag = 12;
    applyModelSettings(&batched, .{});
    try testing.expectEqual(@as(u32, 8), batched.max_concurrent);
    server_state.max_concurrent_flag = null;
    server_state.setMaxConcurrentFile(null);

    // max_kv_tokens is the key alone; unset is no cap.
    applyModelSettings(&qwen, .{ .max_kv_tokens = 65_536 });
    try testing.expectEqual(@as(u64, 65_536), qwen.max_kv_tokens);
    applyModelSettings(&qwen, .{});
    try testing.expectEqual(@as(u64, 0), qwen.max_kv_tokens);
}

test "a context above the model's max_kv_tokens is refused by name, from the flag or the saved ctx_size; one under it, an unset cap or an auto context is not" {
    var buf: [256]u8 = undefined;
    var c = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262144 };
    c.overrides.max_kv_tokens = 4096;
    const r = launchRefusal(&buf, &c, null, 16384) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.ContextSizeAboveKvTokens, r.err);
    try testing.expectEqualStrings("--ctx-size 16384 is above this model's max_kv_tokens 4096, the tokens its requests may hold together; lower --ctx-size or raise max_kv_tokens", r.line);
    c.overrides.ctx = 8192;
    try testing.expectEqualStrings("[model-settings] ctx_size 8192 is above this model's max_kv_tokens 4096, the tokens its requests may hold together; lower ctx_size or raise max_kv_tokens", (launchRefusal(&buf, &c, null, 0) orelse return error.TestExpectedRefusal).line);
    try testing.expect(launchRefusal(&buf, &c, null, 4096) == null);
    c.overrides.ctx = 0;
    try testing.expect(launchRefusal(&buf, &c, null, 0) == null);
    c.overrides.max_kv_tokens = null;
    try testing.expect(launchRefusal(&buf, &c, null, 16384) == null);
}

test "a context above an applied max_kv_tokens is refused as the cap, one above the model's window as the window" {
    var buf: [384]u8 = undefined;
    var c = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262_144 };
    applyModelSettings(&c, .{ .max_kv_tokens = 4096 });
    try testing.expectEqual(@as(u64, 4096), c.max_kv_tokens);
    // Both MLX and Sushi Cooler (ledger archs) must refuse a context past max_kv_tokens as ContextSizeAboveKvTokens,
    // never hijacked by ledgerWindowRefusal.
    for ([_]bool{ false, true }) |on_cooler| {
        @import("cooler_side.zig").forTest(&c, on_cooler);
        const kv = launchRefusal(&buf, &c, null, 16384) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.ContextSizeAboveKvTokens, kv.err);
        try testing.expectEqualStrings("--ctx-size 16384 is above this model's max_kv_tokens 4096, the tokens its requests may hold together; lower --ctx-size or raise max_kv_tokens", kv.line);
        const win = launchRefusal(&buf, &c, null, 1_048_576) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.ContextSizeAboveWindow, win.err);
        try testing.expectEqualStrings("--ctx-size 1048576 is above the 262144-token window this model has without yarn_factor; lower --ctx-size or set yarn_factor", win.line);
        try testing.expect(launchRefusal(&buf, &c, null, 4096) == null);
    }
    if (@import("arch/registry.zig").ofModelType("hy_v4_flash") != null) {
        var hy = ModelConfig{ .model_type = "hy_v4_flash", .max_position_embeddings = 262_144 };
        applyModelSettings(&hy, .{ .max_kv_tokens = 4096 });
        const kv = launchRefusal(&buf, &hy, null, 16384) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.ContextSizeAboveKvTokens, kv.err);
    }
    // With serve_defaults.context < ctx <= max_kv_tokens < contextWindow, ledgerWindowRefusal reports contextWindow
    // (not contextCap clamped to max_kv_tokens), and a direct max_kv_tokens without serve_defaults.context does not
    // falsely fire ledgerWindowRefusal.
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") != null) {
        var cl = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262_144 };
        @import("cooler_side.zig").forTest(&cl, true);
        cl.max_kv_tokens = 4096;
        try testing.expect(bills.ledgerWindowRefusal(&buf, &cl, 16384) == null);

        cl.serve_defaults.context = 200_000;
        applyModelSettings(&cl, .{ .max_kv_tokens = 220_000 });
        const above_kv = launchRefusal(&buf, &cl, null, 250_000) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.ContextSizeAboveKvTokens, above_kv.err);
        const between = launchRefusal(&buf, &cl, null, 210_000) orelse return error.TestExpectedRefusal;
        try testing.expectEqual(error.ContextSizeAboveWindow, between.err);
        try testing.expectEqualStrings("--ctx-size 210000 is above the 200000 tokens this model serves on Sushi Cooler (its default context, inside its 262144-token window); lower --ctx-size to 200000 or less", between.line);
    }
}

test "a fixed context past what the ledger serves is refused before the load reads a weight, naming that context, and a load off the ledger takes it" {
    if (@import("arch/registry.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    var buf: [384]u8 = undefined;
    var c = ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262_144 };
    c.serve_defaults.context = 200_000;
    @import("cooler_side.zig").forTest(&c, true);
    try testing.expect(bills.ledgerArch(&c));
    // Inside the model's window, past its default context: after a whole load the ledger's seal blamed memory for it.
    const r = launchRefusal(&buf, &c, null, 262_144) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.ContextSizeAboveWindow, r.err);
    try testing.expectEqualStrings("--ctx-size 262144 is above the 200000 tokens this model serves on Sushi Cooler (its default context, inside its 262144-token window); lower --ctx-size to 200000 or less", r.line);
    c.overrides.ctx = 250_000;
    try testing.expectEqualStrings("[model-settings] ctx_size 250000 is above the 200000 tokens this model serves on Sushi Cooler (its default context, inside its 262144-token window); lower ctx_size to 200000 or less", (launchRefusal(&buf, &c, null, 0) orelse return error.TestExpectedRefusal).line);
    c.overrides.ctx = 0;
    try testing.expect(launchRefusal(&buf, &c, null, 200_000) == null);
    try testing.expect(launchRefusal(&buf, &c, null, 0) == null);
    // A load that serves no request (`sushi kld`) is on no ledger: its context is held to the window alone.
    try testing.expect(launchRefusalFor(&buf, &c, null, 262_144, .offline) == null);
    try testing.expectEqual(error.ContextSizeAboveWindow, (launchRefusalFor(&buf, &c, null, 2_000_000, .offline) orelse return error.TestExpectedRefusal).err);
    // The same model kept on MLX has no ledger: the window alone bounds its context.
    @import("cooler_side.zig").forTest(&c, false);
    try testing.expect(launchRefusal(&buf, &c, null, 262_144) == null);
}

test "max_concurrent resolves where the streaming plan decides residency: a resident Hy4 load joins up to its rows, not one request at a time (HY4_STQ_TINY)" {
    const dir = std.mem.span(std.c.getenv("HY4_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_mod.parseConfig(io, a, dir);
    defer config.deinit(a);
    config.has_vision = false;
    const saved = server_state.max_concurrent_flag;
    defer server_state.max_concurrent_flag = saved;
    server_state.max_concurrent_flag = 8;
    applyModelSettings(&config, .{});
    const budget: u64 = 64 << 30;
    const plan = try planExpertStreamingWith(io, a, &config, dir, budget, false, 0);
    applyStreamingPlan(&config, plan, budget);
    try testing.expect(config.expert_resident);
    const rows: u32 = @intCast(arch_sched.rowCap(&config) orelse return error.SkipZigTest);
    try testing.expectEqual(@min(@as(u32, 8), rows), config.max_concurrent);
}

test "load_clock accounts plan_ns and catalog_ns, avoids nested catalog double-counting, and formats them" {
    const ms_ns = std.time.ns_per_ms;
    const sample: load_clock.Phases = .{
        .catalog_ns = 12 * ms_ns,
        .headers_ns = 10 * ms_ns,
        .read_ns = 200 * ms_ns,
        .read_bytes = 2_000_000_000,
        .build_ns = 50 * ms_ns,
        .plan_ns = 34 * ms_ns,
        .pipelines_ns = 20 * ms_ns,
        .compiled = 7,
        .warm_ns = 100 * ms_ns,
        .wired_ns = 5 * ms_ns,
        .cache_ns = 40 * ms_ns,
        .total_ns = 500 * ms_ns,
    };
    // 500 - (12 + 10 + 200 + 50 + 34 + 20 + 100 + 5 + 40) = 29 ms.
    try testing.expectEqual(29 * ms_ns, sample.otherNs());

    var buf: [512]u8 = undefined;
    const text = load_clock.line(&buf, &sample);
    try testing.expect(std.mem.indexOf(u8, text, "catalog 12 ms") != null);
    try testing.expect(std.mem.indexOf(u8, text, "plan 34 ms") != null);
    try testing.expect(std.mem.indexOf(u8, text, "other 29 ms") != null);
    try testing.expect(std.mem.indexOf(u8, text, "total 500 ms") != null);

    // Nested beginCatalog() spans (and any nested catalogDone) must charge catalog_ns only once (outermost span)
    // and never exceed total_ns; otherNs() saturates cleanly at 0 if phases exceed total_ns.
    const overflow_sample: load_clock.Phases = .{ .catalog_ns = 40 * ms_ns, .plan_ns = 30 * ms_ns, .total_ns = 50 * ms_ns };
    try testing.expectEqual(@as(u64, 0), overflow_sample.otherNs());

    const saved = load_clock.load;
    defer load_clock.load = saved;
    load_clock.begin();
    {
        const outer = load_clock.beginCatalog();
        defer outer.end();
        try testing.expect(outer.active);
        const nested_t0 = load_clock.now();
        {
            const inner = load_clock.beginCatalog();
            defer inner.end();
            try testing.expect(!inner.active);
            std.atomic.spinLoopHint();
        }
        load_clock.catalogDone(nested_t0);
        try testing.expectEqual(@as(u64, 0), load_clock.load.catalog_ns);
    }
    const plan_t0 = load_clock.now();
    std.atomic.spinLoopHint();
    load_clock.planDone(plan_t0);
    load_clock.end();
    try testing.expectEqual(@as(u32, 0), load_clock.load.catalog_depth);
    try testing.expect(load_clock.load.catalog_ns <= load_clock.load.total_ns);
    try testing.expect(load_clock.load.plan_ns <= load_clock.load.total_ns);
    try testing.expect(load_clock.load.catalog_ns + load_clock.load.plan_ns <= load_clock.load.total_ns);
}

test "clearMissingVisionTower clears keeps_tower on both load and trunk configs" {
    var load_cfg: ModelConfig = .{ .model_type = "hy_v4_flash", .has_vision = true, .keeps_tower = true };
    var trunk_cfg: ModelConfig = .{ .model_type = "hy_v4_flash", .has_vision = true, .keeps_tower = true };
    clearMissingVisionTower(&load_cfg, &trunk_cfg);
    try testing.expect(!load_cfg.keeps_tower);
    try testing.expect(!trunk_cfg.keeps_tower);
}

test "cooler abortFailedLoad preserves resident manifest before await and clears settled state after await" {
    const cooler = @import("arch/cooler.zig");
    const cooler_pipelines = @import("arch/cooler_pipelines.zig");
    const manifest = @import("pipeline_manifest.zig");
    const registry = mlx.engine.pipeline_registry;
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const prev_hook = cooler_pipelines.root_hook;
    cooler_pipelines.root_hook = tmp.dir;
    defer cooler_pipelines.root_hook = prev_hook;
    defer cooler_pipelines.modelUnloaded();
    registry.resetForTest();
    defer registry.resetForTest();

    const key: manifest.Key = .{ .scope = @splat('c'), .build = @splat('1') };
    try manifest.write(testing.allocator, io, tmp.dir, key, &.{});

    // Simulate an already-resident Cooler model A with a settled and stored pipeline manifest.
    var plan_a = cooler_pipelines.begin(testing.allocator, io, tmp.dir, "", key, 0);
    _ = plan_a.settle();
    plan_a.store();
    plan_a.deinit();
    try testing.expect(cooler_pipelines.writtenKey() != null);
    try testing.expect(cooler_pipelines.settledScope() != null);

    // Second Cooler load fails BEFORE pipelines.await() (manifest_settled = false):
    // abortFailedLoad must NOT clobber resident model A's writtenKey/settledScope.
    const cfg: ModelConfig = .{ .model_type = "hy_v4_flash" };
    var early_plan = cooler_pipelines.begin(testing.allocator, io, tmp.dir, "", key, 0);
    early_plan.deinit();
    cooler.abortFailedLoad(&cfg, false);
    try testing.expect(cooler_pipelines.writtenKey() != null);
    try testing.expect(cooler_pipelines.settledScope() != null);

    // Load fails AFTER pipelines.await() (manifest_settled = true):
    // unwind order matches doLoadOnInferenceThread: plan.deinit() then abortFailedLoad(&cfg, true).
    var plan_b = cooler_pipelines.begin(testing.allocator, io, tmp.dir, "", key, 0);
    _ = plan_b.settle();
    plan_b.store();
    plan_b.deinit();
    cooler.abortFailedLoad(&cfg, true);

    try testing.expect(cooler_pipelines.writtenKey() == null);
    try testing.expect(cooler_pipelines.settledScope() == null);

    // Verify pipeline_registry.settled was cleared: a marker recorded now is treated as an early marker
    // and survives the next load's settleMarkers(true).
    registry.recordMarker("vision tower", "post_failed_load_marker");
    registry.settleMarkers(true);
    const survived = for (registry.recipes()) |r| {
        if (r.kind == .marker and std.mem.eql(u8, r.key, "post_failed_load_marker")) break true;
    } else false;
    try testing.expect(survived);
}

test "resolveBudget: explicit CLI flag overrides settings and switches modes cleanly; legacy ssd_budget_gb preserved" {
    const GiB: u64 = 1 << 30;
    // CLI --memory-budget-gb overrides saved ssd_budget_gb (switches mode cleanly).
    const cli_mem = resolveBudget(455, 0, 0, 40, true);
    try testing.expectEqual(BudgetMode.total_memory, cli_mem.mode);
    try testing.expectEqual(SsdBudgetOrigin.flag, cli_mem.origin);
    try testing.expectEqual(@as(u32, 455), cli_mem.tenths);
    try testing.expectEqual((@as(u64, 455) * GiB) / 10, cli_mem.bytes);

    // CLI --ssd-budget-gb overrides saved memory_budget_gb (preserves weights-only 1.x behavior).
    const cli_ssd = resolveBudget(0, 41 * GiB, 455, 0, true);
    try testing.expectEqual(BudgetMode.weights_only, cli_ssd.mode);
    try testing.expectEqual(SsdBudgetOrigin.flag, cli_ssd.origin);
    try testing.expectEqual(@as(u64, 41) * GiB, cli_ssd.bytes);

    // Model-settings memory_budget_gb when no CLI flag.
    const set_mem = resolveBudget(0, 0, 460, 0, true);
    try testing.expectEqual(BudgetMode.total_memory, set_mem.mode);
    try testing.expectEqual(SsdBudgetOrigin.model_settings, set_mem.origin);
    try testing.expectEqual(@as(u32, 460), set_mem.tenths);
    try testing.expectEqual(@as(u64, 46) * GiB, set_mem.bytes);

    // Model-settings ssd_budget_gb when no CLI flag (weights-only preserved).
    const set_ssd = resolveBudget(0, 0, 0, 41, true);
    try testing.expectEqual(BudgetMode.weights_only, set_ssd.mode);
    try testing.expectEqual(SsdBudgetOrigin.model_settings, set_ssd.origin);
    try testing.expectEqual(@as(u64, 41) * GiB, set_ssd.bytes);

    // Non-streaming model ignores either setting.
    try testing.expect(resolveBudget(0, 0, 455, 0, false).setting_ignored);
    try testing.expect(resolveBudget(0, 0, 0, 41, false).setting_ignored);
    try testing.expect(!resolveBudget(0, 0, 0, 0, false).setting_ignored);
}

fn syntheticQwenPack(io: std.Io, allocator: std.mem.Allocator, on_cooler: bool, with_all_bytes: bool, vision_bytes: u64) !StreamingPack {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var cfg = try model_mod.parseConfig(io, allocator, root);
    cfg.expert_layout = .exl3_k4;
    cfg.expert_quant_codebook = .spec1;
    @import("cooler_side.zig").forTest(&cfg, on_cooler);
    cfg.has_vision = vision_bytes > 0;
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_expert: u64 = 1_600_000;
    cfg.expert_shape = .{
        .all_bytes = if (with_all_bytes) layers * experts * per_expert else 0,
        .pool_bytes = cfg.expertPoolBytes(),
    };
    const GiB: u64 = 1 << 30;
    return .{
        .streamed = cfg,
        .split = .{ .trunk = 12 * GiB, .mtp = 0, .vision = vision_bytes },
        .per_expert = per_expert,
    };
}

test "solveMemoryBudgetForPack: zero gap between planner and all three checks across Cooler and legacy MLX, ctx-size, resident cap, and minimum floor" {
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    // Test BOTH Static Bill Cooler mode and legacy MLX mode (--qwen-mlx-engine).
    for ([_]bool{ true, false }) |on_cooler| {
        var pack = try syntheticQwenPack(io, a, on_cooler, true, 600 * 1024 * 1024);
        defer pack.streamed.deinit(a);
        try testing.expectEqual(on_cooler, bills.ledgerArch(&pack.streamed));

        // 1. Probe minimum total budget: too-small refuses naming exact min_tenths, and min_tenths itself SUCCEEDS!
        const tiny = try solveMemoryBudgetForPack(&pack, 10 * GiB, false, 0, false);
        const min_tenths = switch (tiny) {
            .too_small => |ts| ts.min_tenths,
            .fits => return error.TestExpectedTooSmall,
        };
        try testing.expect(min_tenths > 100 and min_tenths < bills_refusal.memory_budget_max_tenths);
        if (min_tenths > 1) {
            const just_below = try solveMemoryBudgetForPack(&pack, bills.memoryBudgetTenthsToBytes(min_tenths - 1), false, 0, false);
            try testing.expect(just_below == .too_small);
        }
        const at_min = try solveMemoryBudgetForPack(&pack, bills.memoryBudgetTenthsToBytes(min_tenths), false, 0, false);
        try testing.expect(at_min == .fits);

        // 2. Sweep total budgets B from min_tenths up past resident cap:
        //    ZERO gap invariant — when avail >= B, ALL THREE live checks pass (budget, fit, preflight)!
        for ([_]u32{ min_tenths, min_tenths + 25, min_tenths + 100, min_tenths + 300, 1200 }) |tenths| {
            const B = bills.memoryBudgetTenthsToBytes(tenths);
            const solved = try solveMemoryBudgetForPack(&pack, B, false, 0, false);
            const ev = switch (solved) {
                .fits => |e| e,
                .too_small => return error.TestExpectedFits,
            };
            try testing.expect(ev.breakdown.total_need_bytes <= B);
            // A load on the ledger also commits its margin and its arena under B: the plan leaves them room, where the
            // weights budget alone used to take it.
            const dearest = @max(ev.breakdown.budget_need_bytes, @max(ev.breakdown.fit_need_bytes, ev.breakdown.preflight_need_bytes));
            try testing.expectEqual(dearest + ev.breakdown.cooler_bytes, ev.breakdown.total_need_bytes);
            if (on_cooler) try testing.expect(ev.breakdown.cooler_bytes >= bills.BILL_MARGIN_BYTES) else try testing.expectEqual(@as(u64, 0), ev.breakdown.cooler_bytes);
            try testing.expect(ev.breakdown.budget_need_bytes <= B);
            try testing.expect(ev.breakdown.fit_need_bytes <= B);
            try testing.expect(ev.breakdown.preflight_need_bytes <= B);

            // Live Check A (budget) and Check B (fit) at exact ceiling = B, free = B, active = 0:
            const readings: bills_machine.FitReadings = .{
                .ceiling = .{ .working_set = B, .total_ram = 256 * GiB },
                .free = B,
                .active = 0,
                .cache = 0,
            };
            try testing.expect(bills.expertCacheRefusal(&ev.config, ev.resident, readings) == null);
            // Live Check C (preflight) at exact avail = B:
            const req = loadRequirementBytes(&ev.config, ev.resident, false, 0);
            try testing.expect(!bills_machine.memInsufficientForLoad(ev.resident, B, req));

            // Maximality: when streamed (not resident), one more slot per layer MUST exceed B!
            if (!ev.breakdown.resident) {
                const per_slot = @as(u64, @intCast(pack.streamed.expertLayerCount())) * pack.per_expert;
                if (evaluateWeightsBudget(&pack, ev.breakdown.weights_budget_bytes + per_slot, false, 0, false)) |next_ev| {
                    try testing.expect(next_ev.breakdown.total_need_bytes > B);
                }
            }
        }

        // 3. Resident cap: huge B stops at exact resident weights need with workspace == 0 and bounce == 0.
        const huge = try solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false);
        const res_ev = switch (huge) {
            .fits => |e| e,
            .too_small => return error.TestExpectedFits,
        };
        try testing.expect(res_ev.breakdown.resident);
        try testing.expectEqual(@as(u64, 0), res_ev.plan.resolved.ledger.?.workspace_bytes);
        try testing.expectEqual(@as(u64, 0), res_ev.plan.resolved.ledger.?.bounce_bytes);
        try testing.expect(res_ev.breakdown.weights_budget_bytes < 120 * GiB);

        // 4. Explicit --ctx-size reserves larger planned KV inside the SAME total budget B, shrinking expert cache slots.
        const B_mid = bills.memoryBudgetTenthsToBytes(min_tenths + 80);
        const auto_ev = (try solveMemoryBudgetForPack(&pack, B_mid, false, 0, false)).fits;
        var ctx_pack = pack;
        ctx_pack.streamed.overrides.ctx = 262_144;
        const ctx_ev = (try solveMemoryBudgetForPack(&ctx_pack, B_mid, false, 0, false)).fits;
        try testing.expect(ctx_ev.breakdown.serving_bytes > auto_ev.breakdown.serving_bytes);
        try testing.expect(ctx_ev.breakdown.slots_per_layer < auto_ev.breakdown.slots_per_layer);
        try testing.expect(ctx_ev.breakdown.total_need_bytes <= B_mid);
        const readings_mid: bills_machine.FitReadings = .{
            .ceiling = .{ .working_set = B_mid, .total_ram = 256 * GiB },
            .free = B_mid,
        };
        try testing.expect(bills.expertCacheRefusal(&ctx_ev.config, ctx_ev.resident, readings_mid) == null);
        try testing.expect(!bills_machine.memInsufficientForLoad(ctx_ev.resident, B_mid, loadRequirementBytes(&ctx_ev.config, ctx_ev.resident, false, 0)));

        // 5. Vision tower pushing over B sets below_vision == true when text-only fits B.
        const at_text_min = bills.memoryBudgetTenthsToBytes(min_tenths);
        const with_vis = try solveMemoryBudgetForPack(&pack, at_text_min, true, 0, false);
        switch (with_vis) {
            .too_small => |ts| try testing.expect(ts.below_vision),
            .fits => return error.TestExpectedTooSmall,
        }

        // 6. memoryBudgetThatFits returns the exact largest tenths strictly below asked that fits tight readings.
        const tight_tenths = min_tenths + 30;
        const tight_B = bills.memoryBudgetTenthsToBytes(tight_tenths);
        const tight_readings: bills_machine.FitReadings = .{
            .ceiling = .{ .working_set = tight_B, .total_ram = 256 * GiB },
            .free = tight_B,
        };
        const fits_t = memoryBudgetThatFits(tight_tenths + 50, &pack, false, 0, false, tight_readings);
        try testing.expectEqual(tight_tenths, fits_t);

        // 7. Transparent breakdown boot line formats total budget, weights, cache, scratch, and serving cleanly.
        var line_buf: [512]u8 = undefined;
        const line = memoryBudgetBreakdownLine(&line_buf, min_tenths + 80, auto_ev.plan, auto_ev.breakdown);
        try testing.expect(std.mem.indexOf(u8, line, "[expert-stream] memory budget") != null);
        try testing.expect(std.mem.indexOf(u8, line, "serving/KV/arena") != null);
        try testing.expect(std.mem.indexOf(u8, line, "slots/layer") != null);
    }
}

test "solveMemoryBudgetForPack: unpinned resident pack stays resident inside tight total budget while pinned ctx_size keeps full-context pricing" {
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    for ([_]bool{ true, false }) |on_cooler| {
        var pack = try syntheticQwenPack(io, a, on_cooler, true, 0);
        defer pack.streamed.deinit(a);
        // Scale to ~48.5 GB total resident weights, matching the Qwen2.75 co-serving scenario where
        // full-context pricing used to demote the resident pack into streamed mode.
        const layers: u64 = pack.streamed.expertLayerCount();
        const experts: u64 = pack.streamed.keptExperts();
        pack.per_expert = 1_450_000;
        pack.streamed.expert_shape.all_bytes = layers * experts * pack.per_expert;

        const unpinned_roomy = (try solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false)).fits;
        try testing.expect(unpinned_roomy.breakdown.resident);

        var setting_pack = pack;
        setting_pack.streamed.overrides.ctx = 262_144;
        const setting_res = (try solveMemoryBudgetForPack(&setting_pack, 120 * GiB, false, 0, false)).fits;
        try testing.expect(setting_res.breakdown.resident);
        try testing.expect(setting_res.breakdown.serving_bytes > unpinned_roomy.breakdown.serving_bytes);
        try testing.expect(setting_res.breakdown.total_need_bytes > unpinned_roomy.breakdown.total_need_bytes + 512 * MiB);

        // Pick a tight total budget strictly between unpinned resident total need and pinned 262k resident total need.
        const tight_B: u64 = unpinned_roomy.breakdown.total_need_bytes + 512 * MiB;
        const tight_tenths = bills.bytesToMemoryBudgetTenthsCeil(tight_B);

        // (a) Unpinned: resident arm prices at narrowest chunk, so the pack stays RESIDENT inside tight_B
        // and satisfies every live gate (budget, fit, preflight) with zero gap.
        const unpinned = (try solveMemoryBudgetForPack(&pack, tight_B, false, 0, false)).fits;
        try testing.expect(unpinned.breakdown.resident);
        try testing.expectEqual(@as(u64, 0), unpinned.plan.resolved.ledger.?.workspace_bytes);
        try testing.expectEqual(@as(u64, 0), unpinned.plan.resolved.ledger.?.bounce_bytes);
        try testing.expect(unpinned.breakdown.total_need_bytes <= tight_B);

        const tight_readings: bills_machine.FitReadings = .{
            .ceiling = .{ .working_set = tight_B, .total_ram = 256 * GiB },
            .free = tight_B,
        };
        try testing.expect(bills.expertCacheRefusal(&unpinned.config, unpinned.resident, tight_readings) == null);
        try testing.expect(!bills_machine.memInsufficientForLoad(unpinned.resident, tight_B, loadRequirementBytes(&unpinned.config, unpinned.resident, false, 0)));
        var td_buf: [256]u8 = undefined;
        if (on_cooler) {
            const td = residentContextTradeDownLine(&td_buf, tight_tenths, tight_B, unpinned);
            try testing.expect(td != null);
            try testing.expect(std.mem.indexOf(u8, td.?, "trades down context") != null);
        }
        // With plenty of headroom (120 GiB), no trade-down notice is emitted.
        try testing.expect(residentContextTradeDownLine(&td_buf, 1200, 120 * GiB, unpinned_roomy) == null);

        // (b) Pinned via model-settings ctx_size: keeps full-context pricing and cannot stay resident inside tight_B (D89).
        const setting_tight = (try solveMemoryBudgetForPack(&setting_pack, tight_B, false, 0, false)).fits;
        try testing.expect(!setting_tight.breakdown.resident);

        // (c) Pinned via session pinned_context (D89 reload): also keeps full-context pricing.
        var pinned_pack = pack;
        pinned_pack.streamed.pinned_context = 262_144;
        const pinned_res = (try solveMemoryBudgetForPack(&pinned_pack, 120 * GiB, false, 0, false)).fits;
        try testing.expect(pinned_res.breakdown.resident);
        try testing.expectEqual(setting_res.breakdown.serving_bytes, pinned_res.breakdown.serving_bytes);
        const pinned_tight = (try solveMemoryBudgetForPack(&pinned_pack, tight_B, false, 0, false)).fits;
        try testing.expect(!pinned_tight.breakdown.resident);

        // (d) Pinned via --ctx-size launch flag: also keeps full-context pricing.
        const saved_ctx = bills.launch_state.server_config.max_context_size;
        bills.launch_state.server_config.max_context_size = 262_144;
        defer bills.launch_state.server_config.max_context_size = saved_ctx;
        const flag_res = (try solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false)).fits;
        try testing.expect(flag_res.breakdown.resident);
        try testing.expectEqual(setting_res.breakdown.serving_bytes, flag_res.breakdown.serving_bytes);
        const flag_tight = (try solveMemoryBudgetForPack(&pack, tight_B, false, 0, false)).fits;
        try testing.expect(!flag_tight.breakdown.resident);
    }
}

test "solveMemoryBudgetForPack: unpinned resident arm prices heldPointsBill and --prefill-chunk-min with zero gap and no double-count" {
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    var pack = try syntheticQwenPack(io, a, true, true, 0);
    defer pack.streamed.deinit(a);
    const layers: u64 = pack.streamed.expertLayerCount();
    const experts: u64 = pack.streamed.keptExperts();
    pack.per_expert = 1_450_000;
    pack.streamed.expert_shape.all_bytes = layers * experts * pack.per_expert;
    pack.streamed.overrides.max_concurrent = 4;
    pack.streamed.max_concurrent = 4;

    const saved_disk = bills.launch_state.prefix_cache_disk_bytes;
    const saved_ram = bills.launch_state.prefix_cache_ram_enabled;
    const saved_cap = bills.launch_state.prefix_cache_capacity;
    const saved_stride = bills.launch_state.ssm_checkpoint_stride;
    const saved_min_chunk = settings_resolve.launch.prefill_chunk_min;
    defer {
        bills.launch_state.prefix_cache_disk_bytes = saved_disk;
        bills.launch_state.prefix_cache_ram_enabled = saved_ram;
        bills.launch_state.prefix_cache_capacity = saved_cap;
        bills.launch_state.ssm_checkpoint_stride = saved_stride;
        settings_resolve.launch.prefill_chunk_min = saved_min_chunk;
    }

    // 1. Enable SSD-first tier with max_concurrent=4 so heldPointsBill > 0 (committed on `bill.host` at seal).
    bills.launch_state.prefix_cache_disk_bytes = 64 * GiB;
    bills.launch_state.prefix_cache_ram_enabled = false;
    bills.launch_state.prefix_cache_capacity = 4;
    bills.launch_state.ssm_checkpoint_stride = 8192;
    settings_resolve.launch.prefill_chunk_min = null;

    const ev_512 = (try solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false)).fits;
    try testing.expect(ev_512.breakdown.resident);
    const held_pts = bills.heldPointsBill(&ev_512.config);
    try testing.expect(held_pts > 0);
    const warm_512 = bills.warmFloorChunkBytes(&ev_512.config);
    try testing.expectEqual(bills.BILL_MARGIN_BYTES +| held_pts +| warm_512, ev_512.breakdown.cooler_bytes);

    // At the exact solved budget `B = ev_512.breakdown.total_need_bytes`, `static_bill.open` subtracts
    // `weights + BILL_MARGIN_BYTES + heldPointsBill`; remaining room must still hold `warm_512` + one 512-tok request.
    const terms_512 = bills.ledgerTermsAt(&ev_512.config, bills.defaultKvBits(&ev_512.config), 512).?;
    const open_room_512 = ev_512.breakdown.total_need_bytes -| ev_512.breakdown.weights_budget_bytes -| bills.BILL_MARGIN_BYTES -| held_pts;
    try testing.expect(open_room_512 >= warm_512 +| terms_512.at(512));

    // Verify `ledgerDesiredBudget` does NOT double-count `heldPointsBill` (both at resolved concurrency and at max_concurrent=4).
    const conc: u64 = @max(1, ev_512.config.max_concurrent);
    const desired = bills.ledgerDesiredBudget(&ev_512.config, ev_512.breakdown.weights_budget_bytes);
    const full_req = bills.ledgerRequestBeforeLoad(&ev_512.config, bills.ledgerWindow(&ev_512.config)).?;
    try testing.expectEqual(
        ev_512.breakdown.weights_budget_bytes +| bills.BILL_MARGIN_BYTES +| held_pts +| warm_512 +| conc *| full_req,
        desired,
    );
    var cfg_4 = ev_512.config;
    cfg_4.max_concurrent = 4;
    const held_pts_4 = bills.heldPointsBill(&cfg_4);
    try testing.expect(held_pts_4 > held_pts);
    try testing.expectEqual(
        ev_512.breakdown.weights_budget_bytes +| bills.BILL_MARGIN_BYTES +| held_pts_4 +| warm_512 +| 4 *| full_req,
        bills.ledgerDesiredBudget(&cfg_4, ev_512.breakdown.weights_budget_bytes),
    );

    // `residentContextTradeDownLine` subtracts `cooler_bytes` (including `heldPointsBill`): at `B = total_need_bytes`
    // it reports a reduced context below default rather than overestimating room by `heldPointsBill`.
    var td_buf: [256]u8 = undefined;
    const tight_tenths = bills.bytesToMemoryBudgetTenthsCeil(ev_512.breakdown.total_need_bytes);
    const td = residentContextTradeDownLine(&td_buf, tight_tenths, ev_512.breakdown.total_need_bytes, ev_512);
    try testing.expect(td != null);

    // 2. Pin `--prefill-chunk-min 2048`: `warmFloorChunkBytes` and `cooler_bytes` must price at 2048 (not 512)
    //    so `static_bill.open` + `seal` still hold the 2048-row arena floor + one 2048-tok request with zero gap!
    settings_resolve.launch.prefill_chunk_min = 2048;
    const ev_2048 = (try solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false)).fits;
    try testing.expect(ev_2048.breakdown.resident);
    const warm_2048 = bills.warmFloorChunkBytes(&ev_2048.config);
    try testing.expect(warm_2048 > warm_512);
    try testing.expectEqual(bills.BILL_MARGIN_BYTES +| held_pts +| warm_2048, ev_2048.breakdown.cooler_bytes);
    const terms_2048 = bills.ledgerTermsAt(&ev_2048.config, bills.defaultKvBits(&ev_2048.config), 2048).?;
    const open_room_2048 = ev_2048.breakdown.total_need_bytes -| ev_2048.breakdown.weights_budget_bytes -| bills.BILL_MARGIN_BYTES -| held_pts;
    try testing.expect(open_room_2048 >= warm_2048 +| terms_2048.at(2048));
    try testing.expect(ev_2048.breakdown.total_need_bytes > ev_512.breakdown.total_need_bytes);
}

test "StreamingGeometry: budget bisection & solveMemoryBudgetForPack run in-memory with zero shard re-opens and bit-identical results" {
    try test_note.needArchs(&.{"qwen4"});
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // Minimal valid 2-shard bf16_fused checkpoint (2 layers, 4 experts, hidden=64, inter=32).
    const writeShard = struct {
        fn w(dir: std.Io.Dir, name: []const u8, hdr: []const u8, payload_len: usize) !void {
            const buf = try a.alloc(u8, 8 + hdr.len + payload_len);
            defer a.free(buf);
            @memset(buf, 0);
            std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
            @memcpy(buf[8..][0..hdr.len], hdr);
            try dir.writeFile(io, .{ .sub_path = name, .data = buf });
        }
    }.w;

    // Trunk shard: embed + norm + layer0/1 attn (total 2 * 1024 * 1024 bytes = 2 MiB)
    const trunk_hdr =
        \\{"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[512,1024],"data_offsets":[0,1048576]},
        \\"model.language_model.norm.weight":{"dtype":"BF16","shape":[512,1024],"data_offsets":[1048576,2097152]}}
    ;
    try writeShard(tmp.dir, "trunk.safetensors", trunk_hdr, 2097152);

    // Expert shard: 2 layers of bf16_fused experts: gate_up [4, 64, 64] = 32768 B, down [4, 64, 32] = 16384 B.
    const exp_hdr =
        \\{"model.language_model.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[4,64,64],"data_offsets":[0,32768]},
        \\"model.language_model.layers.0.mlp.experts.down_proj":{"dtype":"BF16","shape":[4,64,32],"data_offsets":[32768,49152]},
        \\"model.language_model.layers.1.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[4,64,64],"data_offsets":[49152,81920]},
        \\"model.language_model.layers.1.mlp.experts.down_proj":{"dtype":"BF16","shape":[4,64,32],"data_offsets":[81920,98304]}}
    ;
    try writeShard(tmp.dir, "experts.safetensors", exp_hdr, 98304);

    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data =
        \\{"weight_map":{
        \\"model.language_model.embed_tokens.weight":"trunk.safetensors",
        \\"model.language_model.norm.weight":"trunk.safetensors",
        \\"model.language_model.layers.0.mlp.experts.gate_up_proj":"experts.safetensors",
        \\"model.language_model.layers.0.mlp.experts.down_proj":"experts.safetensors",
        \\"model.language_model.layers.1.mlp.experts.gate_up_proj":"experts.safetensors",
        \\"model.language_model.layers.1.mlp.experts.down_proj":"experts.safetensors"
        \\}}
        ,
    });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..plen];

    var cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 2,
        .hidden_size = 64,
        .moe_intermediate_size = 32,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 16,
        .vocab_size = 512,
    };

    const opens0 = catalog_mod.open_count.load(.monotonic);
    const parses0 = catalog_mod.shard_parse_count.load(.monotonic);
    var cat = try CheckpointCatalog.open(a, io, root);
    defer cat.deinit();
    try testing.expectEqual(opens0 + 1, catalog_mod.open_count.load(.monotonic));
    try testing.expectEqual(parses0 + 2, catalog_mod.shard_parse_count.load(.monotonic));

    // Compute StreamingGeometry once from the catalog: ZERO extra opens or shard parses!
    const geom = try computeStreamingGeometry(io, a, &cat, &cfg);
    try testing.expectEqual(opens0 + 1, catalog_mod.open_count.load(.monotonic));
    try testing.expectEqual(parses0 + 2, catalog_mod.shard_parse_count.load(.monotonic));

    // Run streamedBudgetThatFits, smallestBudgetGb, solveMemoryBudgetForPack, AND memoryBudgetThatFits
    // over precomputed StreamingGeometry: MUST execute ZERO catalog opens and ZERO shard parses!
    const opens_before_bisect = catalog_mod.open_count.load(.monotonic);
    const parses_before_bisect = catalog_mod.shard_parse_count.load(.monotonic);

    const planner_fast = BudgetPlanner{
        .io = io,
        .allocator = a,
        .config = &cfg,
        .model_dir = root,
        .vision = false,
        .assistant = 0,
        .beside = 0,
        .mtp_on = false,
        .geom = &geom,
    };
    const top_budget: u64 = 64 << 30;
    const need_16 = planner_fast.needAt(16 << 30).?;
    const fits_fast = bills.streamedBudgetThatFits(top_budget, need_16, planner_fast);
    const floor_fast = bills_refusal.smallestBudgetGb(0, PreparedPlanFloor{
        .config = &cfg,
        .geom = geom,
        .vision = false,
        .assistant = 0,
    });
    const plan_fast = try planFromGeometry(&geom, &cfg, 16 << 30, false, 0, false);

    // Total-RAM solver + memoryBudgetThatFits over packFromGeometry(&geom): ZERO syscalls / shard opens!
    const pack_from_geom = packFromGeometry(&geom, &cfg, 0);
    const solved_mem = try solveMemoryBudgetForPack(&pack_from_geom, 16 << 30, false, 0, false);
    try testing.expect(solved_mem == .fits);
    const mem_readings: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = 16 << 30, .total_ram = 64 << 30 },
        .free = 16 << 30,
    };
    const mem_fits_tenths = memoryBudgetThatFits(320, &pack_from_geom, false, 0, false, mem_readings);
    try testing.expect(mem_fits_tenths > 0);

    try testing.expectEqual(opens_before_bisect, catalog_mod.open_count.load(.monotonic));
    try testing.expectEqual(parses_before_bisect, catalog_mod.shard_parse_count.load(.monotonic));
    try testing.expect(fits_fast > 0);
    try testing.expect(floor_fast != null);

    // Even an unprepared BudgetPlanner (geom = null) opens the catalog AT MOST ONCE across the entire bisection!
    const planner_unprepared = BudgetPlanner{
        .io = io,
        .allocator = a,
        .config = &cfg,
        .model_dir = root,
        .vision = false,
        .assistant = 0,
        .beside = 0,
        .mtp_on = false,
    };
    const opens_u0 = catalog_mod.open_count.load(.monotonic);
    const parses_u0 = catalog_mod.shard_parse_count.load(.monotonic);
    const fits_unprepared = bills.streamedBudgetThatFits(top_budget, need_16, planner_unprepared);
    try testing.expectEqual(opens_u0 + 1, catalog_mod.open_count.load(.monotonic));
    try testing.expectEqual(parses_u0 + 2, catalog_mod.shard_parse_count.load(.monotonic));
    try testing.expectEqual(fits_fast, fits_unprepared);

    // Bit-identical to direct planExpertStreamingWith and inspectStreamingPack!
    const plan_direct = try planExpertStreamingWith(io, a, &cfg, root, 16 << 30, false, 0);
    try testing.expectEqualDeep(plan_direct, plan_fast);
    const pack_direct = try inspectStreamingPack(io, a, &cfg, root, 0);
    try testing.expectEqualDeep(pack_direct, pack_from_geom);
}

test "LoadTransaction: deterministic rollback order, manifest preservation before settle, and commit disarmament" {
    const cooler_pipelines = @import("arch/cooler_pipelines.zig");
    const manifest = @import("pipeline_manifest.zig");
    const registry = mlx.engine.pipeline_registry;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const prev_hook = cooler_pipelines.root_hook;
    cooler_pipelines.root_hook = tmp.dir;
    defer cooler_pipelines.root_hook = prev_hook;
    defer cooler_pipelines.modelUnloaded();
    registry.resetForTest();
    defer registry.resetForTest();

    const key_a: manifest.Key = .{ .scope = @splat('a'), .build = @splat('1') };
    try manifest.write(a, io, tmp.dir, key_a, &.{});

    // Establish an already-resident Cooler model A with published manifest key_a.
    {
        var plan_a = cooler_pipelines.begin(a, io, tmp.dir, "", key_a, 0);
        defer plan_a.deinit();
        _ = plan_a.settle();
        plan_a.store();
    }
    try testing.expectEqual(key_a, cooler_pipelines.writtenKey().?);
    try testing.expect(cooler_pipelines.settledScope() != null);

    // 1a0. Early CPU-side refusal BEFORE armCoolerAbort (own_load == true, cooler_load_entered == false):
    //      - must NOT touch Cooler pool/manifest via abortFailedLoad
    //      - still frees expert_source_dir, drafter_path_owned, and closes static_bill.
    {
        var cfg: ModelConfig = .{ .model_type = "hy_v4_flash" };
        defer cfg.deinit(a);
        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, &cfg, true);
        txn.rollback_trace = &trace;
        cfg.expert_source_dir = try a.dupe(u8, "/tmp/test-early-src");
        txn.expert_source_assigned = true;
        txn.drafter_path_owned = try a.dupe(u8, "/tmp/test-early-drafter");

        txn.rollback();

        try testing.expectEqualSlices(LoadTransaction.RollbackStep, &.{
            .expert_source_dir,
            .drafter_path,
            .static_bill,
        }, trace.slice());
        try testing.expect(cfg.expert_source_dir == null);
        try testing.expectEqual(@as(usize, 0), txn.drafter_path_owned.len);
        try testing.expectEqual(key_a, cooler_pipelines.writtenKey().?);
        try testing.expect(cooler_pipelines.settledScope() != null);
    }

    // 1a. Failed Cooler load AFTER armCoolerAbort and BEFORE settlePipelines (own_load == true, cooler_manifest_settled == false):
    //     - runs deterministic reverse rollback order
    //     - frees expert_source_dir and drafter_path_owned cleanly
    //     - preserves resident model A's writtenKey() and settledScope()!
    {
        var cfg: ModelConfig = .{ .model_type = "hy_v4_flash" };
        defer cfg.deinit(a);
        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, &cfg, true);
        txn.rollback_trace = &trace;
        txn.armCoolerAbort();
        txn.pipelines = cooler_pipelines.begin(a, io, tmp.dir, "", .{ .scope = @splat('b'), .build = @splat('2') }, 0);
        cfg.expert_source_dir = try a.dupe(u8, "/tmp/test-src");
        txn.expert_source_assigned = true;
        txn.drafter_path_owned = try a.dupe(u8, "/tmp/test-drafter");

        try testing.expect(!txn.cooler_manifest_settled);
        txn.rollback();

        try testing.expectEqualSlices(LoadTransaction.RollbackStep, &.{
            .pipelines,
            .cooler_abort,
            .expert_source_dir,
            .drafter_path,
            .static_bill,
        }, trace.slice());
        try testing.expect(txn.pipelines == null);
        try testing.expect(cfg.expert_source_dir == null);
        try testing.expectEqual(@as(usize, 0), txn.drafter_path_owned.len);
        try testing.expect(cooler_pipelines.writtenKey() != null);
        try testing.expectEqual(key_a, cooler_pipelines.writtenKey().?);
        try testing.expect(cooler_pipelines.settledScope() != null);

        // Idempotent second rollback does nothing.
        const len_after = trace.len;
        txn.rollback();
        try testing.expectEqual(len_after, trace.len);
    }

    // 1b. Failed non-Cooler load with lowered MLX pool cap (own_load == false, pool_capped == true):
    //     - runs pool_cap unloadModel before freeing expert_source_dir, drafter_path, and closing static_bill
    //     - leaves resident Cooler model A's manifest untouched.
    {
        var cfg: ModelConfig = .{ .model_type = "qwen4_exp" };
        defer cfg.deinit(a);
        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, &cfg, false);
        txn.rollback_trace = &trace;
        txn.pool_capped = true;
        cfg.expert_source_dir = try a.dupe(u8, "/tmp/test-mlx-src");
        txn.expert_source_assigned = true;
        txn.drafter_path_owned = try a.dupe(u8, "/tmp/test-mlx-drafter");

        txn.rollback();

        try testing.expectEqualSlices(LoadTransaction.RollbackStep, &.{
            .pool_cap,
            .expert_source_dir,
            .drafter_path,
            .static_bill,
        }, trace.slice());
        try testing.expect(!txn.pool_capped);
        try testing.expect(cfg.expert_source_dir == null);
        try testing.expectEqual(@as(usize, 0), txn.drafter_path_owned.len);
        try testing.expect(cooler_pipelines.writtenKey() != null);
        try testing.expectEqual(key_a, cooler_pipelines.writtenKey().?);
    }

    // 2. Failed load AFTER settlePipelines (cooler_manifest_settled == true):
    //    - clears settled manifest state via abortFailedLoad(config, true).
    {
        var cfg: ModelConfig = .{ .model_type = "hy_v4_flash" };
        defer cfg.deinit(a);
        var txn = LoadTransaction.init(a, &cfg, true);
        txn.pipelines = cooler_pipelines.begin(a, io, tmp.dir, "", .{ .scope = @splat('c'), .build = @splat('3') }, 0);
        txn.settlePipelines();
        try testing.expect(txn.cooler_manifest_settled);
        txn.rollback();

        try testing.expect(txn.pipelines == null);
        try testing.expect(cooler_pipelines.writtenKey() == null);
        try testing.expect(cooler_pipelines.settledScope() == null);
    }

    // 3. Commit transfers ownership onto LoadedModel, closes transient pipelines, and disarms rollback.
    {
        var reg = try ModelRegistry.init(a, io, null, 3, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStub("txn-test", "/tmp/txn-test", 1);
        const cpu = try stubCpuState(a, .{ .model_type = "hy_v4_flash" });
        const key_c: manifest.Key = .{ .scope = @splat('d'), .build = @splat('4') };

        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, cpu.config, true);
        txn.rollback_trace = &trace;
        txn.pipelines = cooler_pipelines.begin(a, io, tmp.dir, "", key_c, 0);
        txn.settlePipelines();
        txn.pipelines.?.store();
        cpu.config.expert_source_dir = try a.dupe(u8, "/tmp/committed-src");
        txn.expert_source_assigned = true;
        txn.drafter_path_owned = try a.dupe(u8, "/tmp/committed-drafter");
        txn.pool_capped = true;

        txn.commit(.{
            .entry = entry,
            .tok = cpu.tok,
            .chat_config = cpu.chat_config,
            .drafter_block_size = 8,
            .mtp_enabled = false,
            .mtp_depth = 0,
            .mtp_cost_profile = .generic,
        });

        try testing.expect(txn.committed);
        try testing.expect(!txn.own_load);
        try testing.expect(!txn.cooler_load_entered);
        try testing.expect(!txn.cooler_manifest_settled);
        try testing.expect(txn.pipelines == null);
        try testing.expect(cooler_pipelines.activeManifestKey() == null);
        try testing.expectEqual(key_c, cooler_pipelines.writtenKey().?);
        try testing.expectEqualStrings("/tmp/committed-drafter", entry.drafter_path);
        try testing.expectEqualStrings("/tmp/committed-src", entry.config.?.expert_source_dir.?);

        // Post-commit rollback must be completely disarmed!
        txn.rollback();
        try testing.expectEqual(@as(usize, 0), trace.len);
        try testing.expectEqualStrings("/tmp/committed-drafter", entry.drafter_path);
        try testing.expectEqualStrings("/tmp/committed-src", entry.config.?.expert_source_dir.?);
        try testing.expectEqual(key_c, cooler_pipelines.writtenKey().?);
    }

    // 4. LoadProfile contract: only serving and contract_test publish expert-stream borrow pointers onto config.
    try testing.expect(LoadProfile.serve.publishesEngine());
    try testing.expect(LoadProfile.contract_test.publishesEngine());
    try testing.expect(!LoadProfile.offline.publishesEngine());
    try testing.expect(!LoadProfile.kld.publishesEngine());
}

test "ScopedMtpOverride: restores original overrides.mtp on normal exit and on early error" {
    const Helper = struct {
        fn run(cfg: *ModelConfig, resolved_on: bool, fail: bool) !bool {
            const scope = ScopedMtpOverride.enter(cfg, resolved_on);
            defer scope.end();
            const seen = cfg.overrides.mtp.?;
            if (fail) return error.SimulatedLoadFailure;
            return seen;
        }
    };
    for ([_]?bool{ null, true, false }) |orig| {
        for ([_]bool{ false, true }) |resolved| {
            var cfg: ModelConfig = .{};
            cfg.overrides.mtp = orig;
            try testing.expectEqual(resolved, try Helper.run(&cfg, resolved, false));
            try testing.expectEqual(orig, cfg.overrides.mtp);

            try testing.expectError(error.SimulatedLoadFailure, Helper.run(&cfg, resolved, true));
            try testing.expectEqual(orig, cfg.overrides.mtp);
        }
    }
}

test "resolveBudgetChecked and resolveStreamingBudgetPlan: shared conflict, KLD MTP refusal, and single-pass catalog reuse" {
    try test_note.needArchs(&.{"qwen4"});
    const a = testing.allocator;
    const io = testing.io;

    // 1. Conflicting budget settings refused with recorded text.
    {
        var cfg: ModelConfig = .{ .model_type = "qwen4_exp" };
        cfg.overrides.budget_settings_conflict = true;
        var rbuf: [640]u8 = undefined;
        var rlen: usize = 0;
        try testing.expectError(error.ConflictingBudgetSettings, resolveBudgetChecked(&cfg, 0, 0, &rbuf, &rlen));
        try testing.expectEqualStrings(bills.budget_settings_conflict_msg, rbuf[0..rlen]);
    }

    // 2. Shared streaming solver on a tiny 2-shard checkpoint: KLD refuses explicit --mtp, and both
    //    serve + kld profiles plan cleanly with ZERO redundant catalog opens!
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const writeShard = struct {
        fn w(dir: std.Io.Dir, name: []const u8, hdr: []const u8, payload_len: usize) !void {
            const buf = try a.alloc(u8, 8 + hdr.len + payload_len);
            defer a.free(buf);
            @memset(buf, 0);
            std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
            @memcpy(buf[8..][0..hdr.len], hdr);
            try dir.writeFile(io, .{ .sub_path = name, .data = buf });
        }
    }.w;
    try writeShard(tmp.dir, "trunk.safetensors",
        \\{"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[512,1024],"data_offsets":[0,1048576]},
        \\"model.language_model.norm.weight":{"dtype":"BF16","shape":[512,1024],"data_offsets":[1048576,2097152]}}
    , 2097152);
    try writeShard(tmp.dir, "experts.safetensors",
        \\{"model.language_model.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[4,64,64],"data_offsets":[0,32768]},
        \\"model.language_model.layers.0.mlp.experts.down_proj":{"dtype":"BF16","shape":[4,64,32],"data_offsets":[32768,49152]},
        \\"model.language_model.layers.1.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[4,64,64],"data_offsets":[49152,81920]},
        \\"model.language_model.layers.1.mlp.experts.down_proj":{"dtype":"BF16","shape":[4,64,32],"data_offsets":[81920,98304]}}
    , 98304);
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data =
        \\{"weight_map":{
        \\"model.language_model.embed_tokens.weight":"trunk.safetensors",
        \\"model.language_model.norm.weight":"trunk.safetensors",
        \\"model.language_model.layers.0.mlp.experts.gate_up_proj":"experts.safetensors",
        \\"model.language_model.layers.0.mlp.experts.down_proj":"experts.safetensors",
        \\"model.language_model.layers.1.mlp.experts.gate_up_proj":"experts.safetensors",
        \\"model.language_model.layers.1.mlp.experts.down_proj":"experts.safetensors"
        \\}}
        ,
    });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const base_cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 2,
        .hidden_size = 64,
        .moe_intermediate_size = 32,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 16,
        .vocab_size = 512,
    };

    var cat_scope: LoadCatalogScope = .{};
    cat_scope.enter(io, a, root, &base_cfg, null);
    defer cat_scope.deinit();
    try testing.expect(cat_scope.active != null);
    const opens0 = catalog_mod.open_count.load(.monotonic);
    const parses0 = catalog_mod.shard_parse_count.load(.monotonic);

    // KLD profile refuses explicit --mtp under streaming.
    {
        var cfg = base_cfg;
        defer cfg.deinit(a);
        const checked = try resolveBudgetChecked(&cfg, 160, 0, null, null);
        try testing.expect(checked.streamed);
        var settle: bills_machine.SettleBudget = .{};
        try testing.expectError(error.ExpertStreamingMtpUnsupported, resolveStreamingBudgetPlan(io, a, .{
            .profile = .kld,
            .model_dir = root,
            .config = &cfg,
            .catalog = cat_scope.active,
            .budget = checked.budget,
            .mtp_flag = true,
            .settle_budget = &settle,
        }));
    }

    // Both KLD (.total_memory) and serve (.weights_only) succeed using the scoped catalog with 0 extra opens!
    {
        var cfg_kld = base_cfg;
        defer cfg_kld.deinit(a);
        const checked = try resolveBudgetChecked(&cfg_kld, 160, 0, null, null);
        var settle: bills_machine.SettleBudget = .{};
        const rs = try resolveStreamingBudgetPlan(io, a, .{
            .profile = .kld,
            .model_dir = root,
            .config = &cfg_kld,
            .catalog = cat_scope.active,
            .budget = checked.budget,
            .settle_budget = &settle,
        });
        try testing.expect(cfg_kld.expert_streaming);
        try testing.expectEqual(@as(u32, 160), cfg_kld.expert_memory_budget_tenths);
        try testing.expect(rs.expert_source_assigned);
        try testing.expectEqualStrings(root, cfg_kld.expert_source_dir.?);
    }
    {
        var cfg_serve = base_cfg;
        defer cfg_serve.deinit(a);
        const checked = try resolveBudgetChecked(&cfg_serve, 0, 16 << 30, null, null);
        var settle: bills_machine.SettleBudget = .{};
        const rs = try resolveStreamingBudgetPlan(io, a, .{
            .profile = .serve,
            .model_dir = root,
            .config = &cfg_serve,
            .catalog = cat_scope.active,
            .budget = checked.budget,
            .settle_budget = &settle,
        });
        try testing.expect(cfg_serve.expert_streaming);
        try testing.expect(rs.resident_bytes > 0);
        try testing.expect(rs.expert_source_assigned);
    }
    try testing.expectEqual(opens0, catalog_mod.open_count.load(.monotonic));
    try testing.expectEqual(parses0, catalog_mod.shard_parse_count.load(.monotonic));
}

test "LoadTransaction ceded donor rollback, commit disarmament, and symmetric load orders (D90 amendment)" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const base_unseen = ledger_mod.unseenBeside(null);

    // Build a Scheduler + ModelRegistry with an unbudgeted resident donor (Qwen: bill 50, budget 121, floor 60 -> cedable 61).
    const reg = try ModelRegistry.init(a, io, null, 4, 0, null);
    defer reg.deinit();
    var sch = scheduler_mod.Scheduler.initForTest(io, a);
    sch.registry = reg;

    const qwen_entry = try reg.registerStub("qwen", "/tmp/qwen", 50);
    var qwen_cfg: ModelConfig = .{};
    var qwen_ledger: ledger_mod.Ledger = .{};
    defer qwen_ledger.letGo();
    const qwen_terms: ledger_mod.RequestTerms = .{ .per_token = 1, .fixed = 1 };
    qwen_ledger.terms = qwen_terms;
    qwen_ledger.setBudget(121);
    try qwen_ledger.reserve(.weights, 50, null);
    qwen_ledger.context.store(ledger_mod.contextFor(71, qwen_terms, 4), .release);
    qwen_ledger.sealFloor(50, 4, 4, 60);
    qwen_ledger.holdWhole(50);
    qwen_cfg.static_ledger = &qwen_ledger;
    qwen_entry.config = &qwen_cfg;
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(qwen_entry, 50);
    reg.mutex.unlock(io);
    try testing.expectEqual(base_unseen + 71, ledger_mod.unseenBeside(null));

    // Order A (unbudgeted resident loaded first -> budgeted/streamed Hy4 loads second, wants 58):
    // First simulate a failed Hy4 load: `cedeDonorsForLoad` cedes 58 from Qwen, then `txn.rollback()` restores all 58!
    {
        var hy4_cfg: ModelConfig = .{};
        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, &hy4_cfg, false);
        txn.rollback_trace = &trace;
        const ceded = cedeDonorsForLoad(&sch, "hy4", &txn, 58);
        try testing.expectEqual(@as(u64, 58), ceded.given);
        try testing.expectEqual(@as(u64, 63), qwen_ledger.budget());
        try testing.expect(qwen_ledger.budget() >= qwen_ledger.floorBytes());
        try testing.expectEqual(base_unseen + 13, ledger_mod.unseenBeside(null));

        txn.rollback();
        try testing.expectEqualSlices(LoadTransaction.RollbackStep, &.{ .static_bill, .ceded_restore }, trace.slice());
        try testing.expectEqual(@as(u64, 121), qwen_ledger.budget());
        try testing.expectEqual(base_unseen + 71, ledger_mod.unseenBeside(null));
    }

    // Now simulate a successful Hy4 load: `commit()` disarms `.ceded_restore`, leaving Qwen at 63 (>= 60 floor)
    // and Hy4 at 58 — total 121, zero lockout!
    const hy4_entry = try reg.registerStub("hy4", "/tmp/hy4", 58);
    const hy4_cpu = try stubCpuState(a, .{});
    {
        var trace: LoadTransaction.RollbackTrace = .{};
        var txn = LoadTransaction.init(a, hy4_cpu.config, false);
        txn.rollback_trace = &trace;
        const ceded = cedeDonorsForLoad(&sch, "hy4", &txn, 58);
        try testing.expectEqual(@as(u64, 58), ceded.given);
        txn.commit(.{
            .entry = hy4_entry,
            .tok = hy4_cpu.tok,
            .chat_config = hy4_cpu.chat_config,
            .drafter_block_size = 8,
            .mtp_enabled = false,
            .mtp_depth = 0,
            .mtp_cost_profile = .generic,
        });
        txn.rollback(); // disarmed
        try testing.expectEqual(@as(usize, 0), trace.len);
        try testing.expectEqual(@as(u64, 63), qwen_ledger.budget());
    }

    // Order B (budgeted Hy4 loaded first at 58 with floor 55 -> cedable 3; unbudgeted Qwen loads second):
    // Hy4 holds 58 (leaving 63 free on a 121 ceiling), and Qwen only needs 60 <= 63, or if Qwen asks for 65
    // it cedes at most 3 from Hy4 (never crossing Hy4's 55 floor).
    var hy4_ledger: ledger_mod.Ledger = .{};
    defer hy4_ledger.letGo();
    hy4_ledger.terms = qwen_terms;
    hy4_ledger.setBudget(58);
    try hy4_ledger.reserve(.weights, 50, null);
    hy4_ledger.context.store(ledger_mod.contextFor(8, qwen_terms, 4), .release);
    hy4_ledger.sealFloor(50, 4, 4, 55);
    hy4_ledger.holdWhole(50);
    hy4_entry.config.?.static_ledger = &hy4_ledger;
    qwen_entry.config = null;
    qwen_ledger.letGo();
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(hy4_entry, 50);
    reg.mutex.unlock(io);
    {
        var q2_cfg: ModelConfig = .{};
        var txn = LoadTransaction.init(a, &q2_cfg, false);
        defer txn.rollback();
        const ceded = cedeDonorsForLoad(&sch, "qwen", &txn, 10);
        try testing.expectEqual(@as(u64, 3), ceded.given);
        try testing.expectEqual(@as(u64, 55), hy4_ledger.budget());
    }
    try testing.expectEqual(@as(u64, 58), hy4_ledger.budget());
    hy4_entry.config.?.static_ledger = null;
    hy4_ledger.letGo();
    try testing.expectEqual(base_unseen, ledger_mod.unseenBeside(null));
}

test "LoadTransaction: skips ceding from donors past rollback table capacity (16) without panicking and rolls back exact" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const base_unseen = ledger_mod.unseenBeside(null);

    const reg = try ModelRegistry.init(a, io, null, 20, 0, null);
    defer reg.deinit();
    var sch = scheduler_mod.Scheduler.initForTest(io, a);
    sch.registry = reg;

    const terms: ledger_mod.RequestTerms = .{ .per_token = 1, .fixed = 1 };
    const n_donors = 17;
    var cfgs: [n_donors]ModelConfig = undefined;
    var ledgers: [n_donors]ledger_mod.Ledger = undefined;
    var entries: [n_donors]*LoadedModel = undefined;
    var names_buf: [n_donors][16]u8 = undefined;
    var paths_buf: [n_donors][24]u8 = undefined;
    var made: usize = 0;
    defer {
        for (0..made) |i| {
            entries[i].config = null;
            ledgers[i].letGo();
        }
    }
    for (0..n_donors) |i| {
        const id = std.fmt.bufPrint(&names_buf[i], "donor-{d}", .{i}) catch unreachable;
        const path = std.fmt.bufPrint(&paths_buf[i], "/tmp/donor-{d}", .{i}) catch unreachable;
        entries[i] = try reg.registerStub(id, path, 10);
        cfgs[i] = .{};
        ledgers[i] = .{};
        ledgers[i].terms = terms;
        ledgers[i].setBudget(30);
        try ledgers[i].reserve(.weights, 10, null);
        ledgers[i].context.store(ledger_mod.contextFor(20, terms, 4), .release);
        ledgers[i].sealFloor(10, 4, 4, 20);
        ledgers[i].holdWhole(10);
        cfgs[i].static_ledger = &ledgers[i];
        entries[i].config = &cfgs[i];
        made = i + 1;
        reg.mutex.lockUncancelable(io);
        reg.markReadyLocked(entries[i], 10);
        reg.mutex.unlock(io);
    }

    var in_cfg: ModelConfig = .{};
    var txn = LoadTransaction.init(a, &in_cfg, false);
    // First pass cedes from 16 donors (10 each = 160), filling txn.ceded[0..16].
    const res1 = cedeDonorsForLoad(&sch, "incoming", &txn, 160);
    try testing.expectEqual(@as(u64, 160), res1.given);
    try testing.expectEqual(@as(usize, 16), txn.ceded_len);

    // One donor still has 10 cedable, but rollback table is full: asking for more MUST skip it (0 given, no panic!).
    const res2 = cedeDonorsForLoad(&sch, "incoming", &txn, 10);
    try testing.expectEqual(@as(u64, 0), res2.given);
    try testing.expectEqual(@as(usize, 16), txn.ceded_len);

    // Rollback restores every single ceded byte so all 17 donors return to budget 30!
    txn.rollback();
    for (0..n_donors) |i| {
        try testing.expectEqual(@as(u64, 30), ledgers[i].budget());
    }
    for (0..n_donors) |i| {
        entries[i].config = null;
        ledgers[i].letGo();
    }
    try testing.expectEqual(base_unseen, ledger_mod.unseenBeside(null));
}
