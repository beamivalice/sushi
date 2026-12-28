//! Top-level model-load coordinator executing inference-thread loads, cold-load requests, and
//! model unloads across the acyclic `src/model_load/` leaf modules:
//!   - Tier 0 (host): `model_load/settings.zig`
//!   - Tier 1:        `model_load/streaming.zig`, `model_load/weights.zig`, `model_load/prefix_attach.zig`
//!   - Tier 2:        `model_load/cooler_lifecycle.zig`
//!   - Tier 3:        `model_load/warmup.zig`
const std = @import("std");
const settings = @import("model_load/settings.zig");
const streaming = @import("model_load/streaming.zig");
const weights_mod = @import("model_load/weights.zig");
const prefix_attach = @import("model_load/prefix_attach.zig");
const cooler_lifecycle = @import("model_load/cooler_lifecycle.zig");
const warmup_mod = @import("model_load/warmup.zig");
const settings_resolve = @import("settings_resolve.zig");
const server_state = @import("runtime_state.zig");
const arch_config = @import("arch/config.zig");
const arch_kv_offload = @import("arch/kv_offload.zig");
const arch_handle = @import("arch/handle.zig");
const arch_load = @import("arch/handle.zig");
const arch_media = @import("arch/media.zig");
const arch_sched = @import("arch/sched.zig");
const arch_serve = @import("arch/handle.zig");
const arch_cooler = @import("arch/handle.zig");
const mlx = @import("tensor.zig");
const metal = @import("metal.zig");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const arch_drafter = @import("arch/drafter.zig");
const spec_kind = @import("spec_kind.zig");
const split = @import("unit_split.zig");
const scheduler_call = @import("scheduler_call.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const model_weights = @import("model_weights.zig");
const chat_mod = @import("text_chat.zig").chat;
const tokenize_cache_mod = @import("text_chat.zig").tokenize_cache;
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const model_discovery = @import("model_discovery.zig");
const log = @import("log.zig");
const load_clock = @import("load_clock.zig");
const timeline = @import("timeline_trace.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const gpu_mem = @import("gpu_mem.zig");
const disk_placement = @import("disk_placement_client.zig");
const err_name = @import("err_name.zig");
const io_util = @import("io_util.zig");
const status = @import("status.zig");
const arch_state = @import("arch/handle.zig");
const tp = @import("tp_types.zig");
const bills = @import("billing/root.zig");
const bills_ledger = @import("billing/ledger_plan.zig");
const bills_policy = @import("billing/policy.zig");
const bills_machine = @import("billing/machine.zig");
const bills_refusal = @import("billing/refusal.zig");
const streaming_budget_mod = @import("billing/budget.zig");
const static_bill = @import("billing/static_bill.zig");
const scheduler_state = @import("scheduler/state.zig");
const control_plane = @import("scheduler/control_plane.zig");
const expectError = @import("test_expect.zig").expectError;

const Trunk = trunk.Trunk;
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const LoadRequest = scheduler_state.LoadRequest;
const Scheduler = scheduler_state.Scheduler;
const UnloadRequest = scheduler_state.UnloadRequest;
const testing = std.testing;

pub const LoadParams = @import("model_load/params.zig").LoadParams;

// ── Top-level coordinator entrypoints kept for HTTP/bill callers ──

/// Stamps per-model `model-settings.json` overrides onto `config`.
pub fn applyModelSettings(config: *ModelConfig, o: model_settings.Override) void {
    settings.applyModelSettings(config, o);
}

/// Label a load line gives for who decided `max_concurrent`.
pub fn concurrencySourceText(source: model_mod.ConcurrencySource) []const u8 {
    return settings.concurrencySourceText(source);
}

/// Logs the load's resolved concurrency and any clamping reason.
pub fn logConcurrency(config: *const ModelConfig) void {
    settings.logConcurrency(config);
}

/// Resolves a load's MTP decision (`--mtp`/`--no-mtp` > model setting > default).
pub fn mtpChoiceFor(flag: ?bool, config: *const ModelConfig) model_settings.MtpChoice {
    return settings.mtpChoiceFor(flag, config);
}

/// Default vision-tower enablement for a resident or streamed load.
pub fn visionDefaultOn(config: *const ModelConfig, streamed: bool) bool {
    return settings.visionDefaultOn(config, streamed);
}

/// Resolves a load's vision choice (`--vision`/`--no-vision` > model setting > default).
pub fn visionChoiceFor(config: *const ModelConfig, streamed: bool) model_settings.VisionChoice {
    return settings.visionChoiceFor(config, streamed);
}

/// Resolves a load's 3-state vision mode (`.off`, `.resident`, `.dynamic`).
pub fn visionModeFor(config: *const ModelConfig, streamed: bool) model_settings.VisionModeChoice {
    return settings.visionModeFor(config, streamed);
}

/// The SSD tier's hold grid for a model's prefill checkpoints.
pub fn ssdHoldStride(config: *const ModelConfig, stride: u32) u32 {
    return settings.ssdHoldStride(config, stride);
}

/// Pre-load weight byte estimate for callers that still query `model_load`; new callers use `bills_policy.gateEstimateBytes`.
pub fn gateEstimateBytes(bytes_on_disk: ?u64, num_layers: u32, hidden_size: u32) u64 {
    return bills_policy.gateEstimateBytes(bytes_on_disk, num_layers, hidden_size);
}

/// Does the pack in `model_dir` ship the head its arch drafts with: Flash-Next's MTP head, DeepSeek's DSpark stages?
pub fn packShipsMtpHead(io: std.Io, allocator: std.mem.Allocator, model_type: []const u8, model_dir: []const u8) bool {
    const probe = ModelConfig{ .model_type = model_type };
    if (arch_load.shipsHead(io, allocator, &probe, model_dir)) |ships| return ships;
    return model_discovery.readStubMeta(io, allocator, model_dir).has_mtp;
}

// ── Startup / load signaling & CPU state ──

pub fn signalStarted(sch: *Scheduler) void {
    sch.startup.mu.lockUncancelable(sch.localIo());
    defer sch.startup.mu.unlock(sch.localIo());
    sch.startup.started.store(true, .release);
    sch.startup.cond.broadcast(sch.localIo());
}

/// The startup load passed every refusal that runs before its weights: `Scheduler.init` returns and the server
/// listens while the rest of the load runs.
pub fn signalPrechecked(sch: *Scheduler) void {
    sch.startup.mu.lockUncancelable(sch.localIo());
    defer sch.startup.mu.unlock(sch.localIo());
    sch.startup.prechecked = true;
    sch.startup.cond.broadcast(sch.localIo());
}

/// `SUSHI_TEST_LOAD_DELAY_MS=<ms>` holds the startup load after its refusals, so a test can observe the server
/// while the model loads (tests/test_early_listener.sh).
fn startupLoadDelayMs() u64 {
    if (!io_util.diagEnvOn("SUSHI_TEST_LOAD_DELAY_MS")) return 0;
    return std.fmt.parseInt(u64, std.mem.span(std.c.getenv("SUSHI_TEST_LOAD_DELAY_MS").?), 10) catch 0;
}

/// Set the load_error_name + flip load_failed. Best-effort dupe; on OOM the
/// parent still sees `load_failed=true` and surfaces "unknown".
pub fn recordLoadError(sch: *Scheduler, name: []const u8) void {
    if (sch.startup.load_error_name) |old| sch.allocator.free(old);
    sch.startup.load_error_name = sch.allocator.dupe(u8, name) catch null;
    sch.startup.load_failed.store(true, .release);
}

/// Pre-loaded CPU state bundle built on a connection thread (file I/O + parse, no GPU) ahead of posting a LoadRequest.
/// Ownership transfers to the entry on successful load; on failure the caller frees via `freeCpuState`.
pub const CpuState = @import("model_load/params.zig").CpuState;

/// Merges chat-template EOS, `<|endoftext|>`, and non-zero `<pad>` stop IDs from `tok`/`cc` into `config`.
pub fn mergeTokenizerEos(config: *ModelConfig, tok: *const Tokenizer, cc: *const ChatConfig) void {
    if (cc.eos_token) |eos_str| {
        if (tok.specialTokenId(eos_str)) |eos_id| {
            if (!config.isEosToken(eos_id)) config.addEosToken(eos_id);
        }
    }
    if (tok.specialTokenId("<|endoftext|>")) |eot_id| {
        if (!config.isEosToken(eot_id)) config.addEosToken(eot_id);
    }
    if (tok.specialTokenId("<pad>")) |pad_id| {
        if (pad_id > 0 and !config.isEosToken(pad_id)) {
            config.addEosToken(pad_id);
        }
    }
}

/// Asynchronous CPU-state preloader that parses `config.json` synchronously (~0.1 ms) and runs
/// `loadTokenizer` + `loadChatConfig` (~90–500 ms) on a background thread overlapped with
/// `CheckpointCatalog.open`, budget planning, eviction, and `loadTrunk` weight I/O.
/// Joins cleanly right before `bindTokenizerRuntime` (or on any error teardown).
pub const AsyncCpuPreload = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []u8,
    model_type: []const u8,
    config: *ModelConfig,
    tok: *Tokenizer,
    chat_config: *ChatConfig,
    tok_ready: bool = false,
    chat_ready: bool = false,
    worker_done: std.atomic.Value(bool) = .init(false),
    err: ?anyerror = null,
    err_name: model_registry_mod.FailureName = .{},
    elapsed_ns: u64 = 0,
    thread: ?std.Thread = null,
    committed: bool = false,
    merged: bool = false,

    // A settings save can race the synchronous caller before it claims the model.
    pub const OnStartedForTestFn = *const fn (*AsyncCpuPreload) void;
    pub inline fn setOnStartedForTest(cb: ?OnStartedForTestFn) void {
        @import("test_seam_cells.zig").onStartedSlot().* = if (cb) |f| @ptrCast(f) else null;
    }
    inline fn getOnStartedForTest() ?OnStartedForTestFn {
        const raw = @import("test_seam_cells.zig").onStartedSlot().* orelse return null;
        return @ptrCast(@alignCast(raw));
    }

    pub fn start(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !*AsyncCpuPreload {
        if (model_discovery.isGgufModelPath(io, model_dir)) return error.ModelFormatUnsupported;

        const p = try allocator.create(AsyncCpuPreload);
        errdefer allocator.destroy(p);

        const dir_owned = try allocator.dupe(u8, model_dir);
        errdefer allocator.free(dir_owned);

        const config = try allocator.create(ModelConfig);
        errdefer allocator.destroy(config);
        config.* = try model_parse.parseConfig(io, allocator, model_dir);
        errdefer config.deinit(allocator);

        const tok = try allocator.create(Tokenizer);
        errdefer allocator.destroy(tok);

        const cc = try allocator.create(ChatConfig);
        errdefer allocator.destroy(cc);

        p.* = .{
            .allocator = allocator,
            .io = io,
            .model_dir = dir_owned,
            .model_type = config.model_type,
            .config = config,
            .tok = tok,
            .chat_config = cc,
        };
        // Use default OS stack size (zero extra RSS until touched) so recursive JSON parsing and
        // Jinja chat-template compilation (`loadChatConfig` -> `compileSaying`) have full stack headroom.
        p.thread = std.Thread.spawn(.{}, workerMain, .{p}) catch blk: {
            workerMain(p);
            break :blk null;
        };
        if (comptime @import("build_options").test_seams) {
            if (getOnStartedForTest()) |on_started| on_started(p);
        }
        return p;
    }

    fn workerMain(p: *AsyncCpuPreload) void {
        const t0 = load_clock.now();
        defer {
            p.elapsed_ns = load_clock.now() -| t0;
            p.worker_done.store(true, .release);
        }
        p.tok.* = tokenizer_mod.loadTokenizer(p.io, p.allocator, p.model_dir) catch |e| {
            p.err = e;
            p.err_name.set(err_name.format(e));
            return;
        };
        p.tok_ready = true;
        p.chat_config.* = chat_mod.loadChatConfig(p.io, p.allocator, p.model_dir, p.model_type) catch |e| {
            p.err = e;
            p.err_name.set(err_name.format(e));
            return;
        };
        p.chat_ready = true;
    }

    /// Non-blocking check for an already-completed failure (e.g. missing `tokenizer.json`), so
    /// callers can fail fast before claiming `.loading` or evicting resident victims.
    pub fn pollEarlyError(p: *const AsyncCpuPreload) ?anyerror {
        if (!p.worker_done.load(.acquire)) return null;
        return p.err;
    }

    pub fn earlyErrorName(p: *const AsyncCpuPreload) ?[]const u8 {
        if (!p.worker_done.load(.acquire)) return null;
        return p.err_name.get();
    }

    pub fn join(p: *AsyncCpuPreload) void {
        if (p.thread) |th| {
            th.join();
            p.thread = null;
        }
    }

    /// Joins the background worker, surfaces any tokenizer/chat error, and merges stop tokens
    /// into `config_a` (and optional trunk copy `config_b`) exactly once.
    pub fn awaitAndMerge(p: *AsyncCpuPreload, config_a: *ModelConfig, config_b: ?*ModelConfig) !void {
        p.join();
        if (p.err) |e| {
            if (e == error.EngineFailed) {
                if (p.err_name.get()) |n| err_name.setLast(n);
            }
            return e;
        }
        if (!p.merged) {
            mergeTokenizerEos(config_a, p.tok, p.chat_config);
            if (config_b) |cb| mergeTokenizerEos(cb, p.tok, p.chat_config);
            p.merged = true;
        }
    }

    /// Synchronous handoff into a `CpuState` bundle (caller still calls `deinit` to release the wrapper).
    pub fn finish(p: *AsyncCpuPreload) !CpuState {
        try p.awaitAndMerge(p.config, null);
        p.committed = true;
        return .{ .config = p.config, .tok = p.tok, .chat_config = p.chat_config };
    }

    /// Marks `config`/`tok`/`chat_config` as transferred to `entry` so `deinit` frees only the wrapper.
    pub fn markCommitted(p: *AsyncCpuPreload) void {
        p.committed = true;
    }

    pub fn deinit(p: *AsyncCpuPreload) void {
        p.join();
        if (!p.committed) {
            if (p.chat_ready) p.chat_config.deinit();
            p.allocator.destroy(p.chat_config);
            if (p.tok_ready) p.tok.deinit();
            p.allocator.destroy(p.tok);
            p.config.deinit(p.allocator);
            p.allocator.destroy(p.config);
        }
        p.allocator.free(p.model_dir);
        p.allocator.destroy(p);
    }
};

var pending_preload_mu: std.c.pthread_mutex_t = .{};
var pending_preloads: std.AutoHashMapUnmanaged(*LoadedModel, *AsyncCpuPreload) = .empty;

pub fn attachAsyncCpuPreload(entry: *LoadedModel, preload: *AsyncCpuPreload) !void {
    _ = std.c.pthread_mutex_lock(&pending_preload_mu);
    defer _ = std.c.pthread_mutex_unlock(&pending_preload_mu);
    try pending_preloads.put(std.heap.c_allocator, entry, preload);
}

pub fn detachAsyncCpuPreload(entry: *LoadedModel) void {
    _ = std.c.pthread_mutex_lock(&pending_preload_mu);
    defer _ = std.c.pthread_mutex_unlock(&pending_preload_mu);
    _ = pending_preloads.remove(entry);
}

fn takeAsyncCpuPreload(entry: *LoadedModel) ?*AsyncCpuPreload {
    _ = std.c.pthread_mutex_lock(&pending_preload_mu);
    defer _ = std.c.pthread_mutex_unlock(&pending_preload_mu);
    return if (pending_preloads.fetchRemove(entry)) |kv| kv.value else null;
}

/// Parse config.json, tokenizer, and chat config from `model_dir` into heap pointers ready to hand off to `LoadRequest`.
pub fn preloadCpuState(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !CpuState {
    const t0 = load_clock.now();
    defer load_clock.cpuPreloadDone(t0);
    if (model_discovery.isGgufModelPath(io, model_dir)) return error.ModelFormatUnsupported;

    const config = try allocator.create(ModelConfig);
    errdefer allocator.destroy(config);
    config.* = try model_parse.parseConfig(io, allocator, model_dir);
    errdefer config.deinit(allocator);

    const tok = try allocator.create(Tokenizer);
    errdefer allocator.destroy(tok);
    tok.* = try tokenizer_mod.loadTokenizer(io, allocator, model_dir);
    errdefer tok.deinit();

    const cc = try allocator.create(ChatConfig);
    errdefer allocator.destroy(cc);
    cc.* = try chat_mod.loadChatConfig(io, allocator, model_dir, config.model_type);
    errdefer cc.deinit();

    mergeTokenizerEos(config, tok, cc);

    return .{ .config = config, .tok = tok, .chat_config = cc };
}

pub const freeCpuState = @import("model_load/params.zig").freeCpuState;
pub const headlessStubCpuState = @import("model_load/params.zig").headlessStubCpuState;

// ── Inference-thread load orchestration ──

const SchedulerDonorProtect = struct {
    sch: *Scheduler,

    fn collect(ctx: *anyopaque, allocator: std.mem.Allocator, donor: *LoadedModel, out: *std.ArrayList(u64)) void {
        const self: *SchedulerDonorProtect = @ptrCast(@alignCast(ctx));
        if (comptime split.call_scheduler_extern) {
            scheduler_call.schedulerCollectLiveDonorIds(self.sch, allocator, @intFromPtr(donor), out);
            return;
        }
        var set: @import("module_root").scheduler_backend.slot_admission.EntryIdSet = .{};
        defer set.deinit(allocator);
        {
            self.sch.queue_mu.lockUncancelable(self.sch.localIo());
            defer self.sch.queue_mu.unlock(self.sch.localIo());
            set.addLiveExcluding(allocator, self.sch, @intFromPtr(donor), null) catch {};
        }
        out.appendSlice(allocator, set.items()) catch {};
    }

    fn hook(self: *SchedulerDonorProtect) cooler_lifecycle.LiveDonorProtect {
        return .{ .ctx = self, .collect = collect };
    }
};

fn failExpertCacheRefusal(
    sch: *Scheduler,
    params: anytype,
    refused: streaming_budget_mod.ExpertCacheRefusal,
    active_budget: anytype,
    planned_pack: ?streaming_budget_mod.StreamingPack,
    load_vision: bool,
    planned_assistant: u64,
    streaming_geom: ?*const streaming_budget_mod.StreamingGeometry,
) @TypeOf(refused.err) {
    var refusal = refused.refusal;
    refusal.smaller_pack = settings.smallerPackOf(params.model_dir);
    const ref_readings = bills_machine.FitReadings.nowForWithCedable(bills_ledger.ledgerArch(params.config), sch.registry.cedableLedgerBytes(params.entry.id));
    if (active_budget.mode == .total_memory) {
        const fits_t: u32 = if (planned_pack) |*pk|
            streaming_budget_mod.memoryBudgetThatFitsWith(
                active_budget.tenths,
                pk,
                load_vision,
                0,
                settings.mtpChoiceFor(params.mtp, params.config).on,
                ref_readings,
                .{
                    .max_weights_bytes = if (active_budget.weight_cap_bytes > 0) active_budget.weight_cap_bytes else null,
                    .machine_room_bytes = if (ref_readings.ceiling.planning() > 0) ref_readings.ceiling.planning() -| ref_readings.active else null,
                },
            )
        else
            0;
        refusal.knob = .{ .memory_budget = .{
            .tenths = active_budget.tenths,
            .fits_tenths = fits_t,
            .from_flag = active_budget.origin == .flag,
            .weight_cap_tenths = active_budget.weight_cap_tenths,
            .weight_from_flag = active_budget.weight_origin == .flag,
            .weight_from_legacy_ssd = active_budget.weight_from_legacy_ssd,
        } };
    } else {
        const asked = if (params.config.expert_ssd_budget_bytes > 0) params.config.expert_ssd_budget_bytes else active_budget.bytes;
        if (asked > 0) {
            const plan_at = streaming.BudgetPlanner{ .io = sch.localIo(), .allocator = sch.allocator, .config = params.config, .model_dir = params.model_dir, .vision = load_vision, .assistant = planned_assistant, .beside = 0, .mtp_on = settings.mtpChoiceFor(params.mtp, params.config).on, .geom = streaming_geom };
            const lp = streaming.LoadPlanner{ .plan = plan_at, .readings = ref_readings };
            const is_weight_budget = !active_budget.weight_from_legacy_ssd and active_budget.origin != .ram_default and (active_budget.tenths > 0 or active_budget.weight_cap_tenths > 0);
            if (is_weight_budget) {
                const asked_tenths: u32 = if (active_budget.weight_cap_tenths > 0) active_budget.weight_cap_tenths else active_budget.tenths;
                refusal.knob = .{ .weight_budget = .{ .tenths = asked_tenths, .fits_tenths = streaming_budget_mod.streamedWeightBudgetTenthsThatFits(asked_tenths, 0, lp), .from_flag = active_budget.origin == .flag } };
            } else {
                refusal.knob = .{ .ssd_budget = .{ .gb = asked >> 30, .fits_gb = streaming_budget_mod.streamedBudgetThatFits(asked, 0, lp), .from_flag = active_budget.origin == .flag } };
            }
        }
    }
    var text_buf: [2048]u8 = undefined;
    const text = bills_refusal.loadMemoryRefusalText(&text_buf, refusal);
    log.err("{s}\n", .{text});
    if (@TypeOf(params) == *LoadRequest) params.recordRefusalText(text);
    return refused.err;
}

fn warnLiveKvOffload(config: *const ModelConfig) void {
    if (config.kv_offload_active and server_state.shared().kv_offload_flag != .on)
        log.warnYellow("warning: SSD KV offload is an experimental feature");
}

pub fn doLoadOnInferenceThread(sch: *Scheduler, params: anytype) !void {
    load_clock.begin();
    defer load_clock.end();
    const had_error_at_start = mlx.errorPending();
    try model_mod.archGate(params.config);
    params.config.adaptive_tp = @import("runtime_state.zig").shared().adaptive_tp;
    _ = try params.config.tpShardSpec();
    _ = try tp.validateConfig(.{
        .rank = params.config.tp.rank,
        .world_size = params.config.tp.size,
        .coordinator = params.config.tp.coord,
        .ibv_devices = params.config.tp.ibv_devices,
    });
    const job = cooler_lifecycle.JobTurn.begin(null, params.config);
    defer job.end();
    const own_load = job.own;
    if (own_load) {
        // Release idle Cooler free-pool buffers from prior turns/unloads before snapshotting `Before.now()`
        // so dead pre-load pool buffers never skew `budgetFor`, `budgetShortfall`, or `cedeDonorsToFit`.
        mlx.engine.close();
        mlx.engine.trim();
    }
    var txn = cooler_lifecycle.LoadTransaction.init(sch.allocator, params.config, own_load);
    errdefer txn.rollback();
    // Ensure any in-flight deferred background `mlock` worker is cancelled & joined BEFORE `txn.rollback()`
    // unmaps weight regions on early load error (no-op on success after `settleWiredPin()` already joined).
    defer model_weights.cancelAndJoinAsyncPin();
    var donor_protect = SchedulerDonorProtect{ .sch = sch };

    if (params.config.unsupported_note) |note| log.warn("{s}\n", .{note});
    params.config.smaller_pack = blk: {
        const catalog = load_clock.beginCatalog();
        defer catalog.end();
        break :blk settings.smallerPackOf(params.model_dir) == .exists;
    };
    var streaming_resident_bytes: ?u64 = null;
    var settle_budget: bills_machine.SettleBudget = .{};
    settings.stampLoraAvailability(sch.localIo(), params.config, params.model_dir);
    var launch_buf: [384]u8 = undefined;
    if (settings.launchRefusal(&launch_buf, params.config, params.kv_quant, sch.ctx_size_flag, Trunk.mtpHeadKvQuantFlag().*)) |r| {
        log.err("{s}\n", .{r.line});
        return r.err;
    }
    @import("arch/flags.zig").configureKv(params.config, params.kv_quant);
    settings.stampLoopAvailability(sch.localIo(), params.config, params.model_dir);
    settings.stampLoraAvailability(sch.localIo(), params.config, params.model_dir);
    settings.logIgnoredSettings(params.config);
    var refusal_buf: [640]u8 = undefined;
    var refusal_len: usize = 0;
    const checked_budget = streaming_budget_mod.resolveBudgetCheckedDual(
        params.config,
        params.memory_budget_tenths,
        params.weight_budget_tenths,
        params.ssd_budget_bytes,
        &refusal_buf,
        &refusal_len,
    ) catch |err| {
        if (@TypeOf(params) == *LoadRequest and refusal_len > 0) params.recordRefusalText(refusal_buf[0..refusal_len]);
        return err;
    };
    var cat_scope: settings.LoadCatalogScope = .{};
    cat_scope.enter(sch.localIo(), sch.allocator, params.model_dir, params.config, params.catalog);
    defer cat_scope.deinit();
    const load_catalog = cat_scope.active;
    var streaming_geom: ?streaming_budget_mod.StreamingGeometry = null;

    const streaming_budget = checked_budget.budget;
    const streamed = checked_budget.streamed;
    const vision_mode = settings.visionModeFor(params.config, streamed);
    const vision_choice = settings.visionChoiceFor(params.config, streamed);
    var load_vision = params.load_vision and params.config.has_vision and vision_mode.on();
    var vision_dynamic = load_vision and vision_mode.isDynamic();
    var vision_missing_weights = false;
    // Zero-I/O missing-vision-weights check right after `CheckpointCatalog` opens (before planning/ledger/init).
    if (load_vision) if (load_catalog) |cat| {
        if (!arch_media.hasVisionWeights(cat, params.config)) {
            log.warn("[vision] vision weights missing in checkpoint — vision disabled\n", .{});
            load_vision = false;
            vision_dynamic = false;
            vision_missing_weights = true;
        }
    };
    if (vision_dynamic and !arch_media.supportsDynamicVision(params.config)) {
        log.warn("[vision] dynamic vision is not supported on {s}; falling back to resident tower\n", .{params.config.model_type});
        vision_dynamic = false;
    }
    var vision_attach_bytes: u64 = 0;
    if (vision_dynamic) {
        if (load_catalog) |cat| {
            const vision_bf16 = @import("vision_common_types.zig").shared().vision_bf16;
            vision_attach_bytes = arch_media.visionAttachBytes(cat, params.config, vision_bf16) orelse blk: {
                const split_est = model_weights.residentWeightBytesFromCatalog(cat, true, false, true) catch null;
                break :blk if (split_est) |sp| sp.vision else 0;
            };
        } else if (!streamed) {
            const mtp_on_est = settings.mtpChoiceFor(params.mtp, params.config).on;
            const res_with = (arch_load.residentLoadBytes(sch.localIo(), sch.allocator, params.model_dir, params.config, true, mtp_on_est) catch null) orelse
                (if (model_weights.usesSushiQuantMemoryBill(params.config))
                    (streaming.sushiResidentLoadBytes(sch.localIo(), sch.allocator, params.model_dir, params.config, true, mtp_on_est) catch null)
                else
                    null);
            const res_without = (arch_load.residentLoadBytes(sch.localIo(), sch.allocator, params.model_dir, params.config, false, mtp_on_est) catch null) orelse
                (if (model_weights.usesSushiQuantMemoryBill(params.config))
                    (streaming.sushiResidentLoadBytes(sch.localIo(), sch.allocator, params.model_dir, params.config, false, mtp_on_est) catch null)
                else
                    null);
            if (res_with != null and res_without != null) {
                vision_attach_bytes = res_with.? -| res_without.?;
            }
            const is_tp_follower = if (params.config.tpShardSpec() catch null) |sp| sp.isFollower() else false;
            if (vision_attach_bytes == 0 and !is_tp_follower) {
                log.warn("[vision] dynamic vision attach footprint unavailable without checkpoint catalog; falling back to resident tower\n", .{});
                vision_dynamic = false;
            }
        }
        params.config.vision_dynamic = vision_dynamic;
        params.config.vision_attach_bytes = if (vision_dynamic) vision_attach_bytes else 0;
    } else {
        params.config.vision_dynamic = false;
        params.config.vision_attach_bytes = 0;
    }
    var vision_cost: streaming_budget_mod.VisionCost = if (vision_dynamic) .{
        .on = true,
        .dynamic = true,
        .tower_bytes = 0,
        .attach_bytes = vision_attach_bytes,
        .encode_bytes = arch_media.largestImageEncodeBytes(params.config),
    } else .{};
    var planned_resident: u64 = 0;
    var planned_assistant: u64 = 0;
    var planned_pack: ?streaming_budget_mod.StreamingPack = null;
    var active_budget = streaming_budget;
    var deferred_expert_fit_need: u64 = 0;
    var head_missing = false;
    if (!streamed) {
        const ships_opt = blk: {
            const catalog = load_clock.beginCatalog();
            defer catalog.end();
            break :blk arch_load.shipsHead(sch.localIo(), sch.allocator, params.config, params.model_dir);
        };
        if (ships_opt) |ships| {
            const mtp = settings.mtpChoiceFor(params.mtp, params.config);
            const head = settings.residentHead(mtp, ships) catch |e| {
                log.err("[mtp] the pack ships no drafting head; MTP is on ({s}), pass --no-mtp\n", .{mtp.sourceName()});
                return e;
            };
            head_missing = head.missing;
            params.config.stream_mtp_head = head.kept;
        }
    }
    if (streamed) {
        if (params.config.kv_offload_active) {
            const prev_stream_mtp = params.config.stream_mtp_head;
            defer params.config.stream_mtp_head = prev_stream_mtp;
            const mtp = settings.mtpChoiceFor(params.mtp, params.config);
            if (!params.config.stream_mtp_head and mtp.on) {
                const head_supported = if (load_catalog) |c|
                    streaming.streamedHeadSupportedFromCatalog(sch.localIo(), sch.allocator, c, params.config)
                else
                    streaming.streamedHeadSupportedAt(sch.localIo(), sch.allocator, params.config, params.model_dir);
                if (settings.mtpStreamingVerdict(mtp, head_supported) == .keep)
                    params.config.stream_mtp_head = true;
            }
            var pf_reader = streaming.PreflightReader{ .io = sch.localIo(), .config = params.config, .cedable_bytes = sch.registry.cedableLedgerBytes(params.entry.id) };
            _ = pf_reader.read();
            const plan_ceiling: ?u64 = if (pf_reader.readings.ceiling.planning() > 0) pf_reader.readings.ceiling.planning() else null;
            settings.replanKvOffloadForStreamedBudget(params.config, streaming_budget.bytes, plan_ceiling);
        }
        refusal_len = 0;
        const rs = streaming.resolveStreamingBudgetPlan(sch.localIo(), sch.allocator, .{
            .profile = .serve,
            .model_dir = params.model_dir,
            .config = params.config,
            .catalog = load_catalog,
            .budget = streaming_budget,
            .mtp_flag = params.mtp,
            .load_vision = load_vision,
            .settle_budget = &settle_budget,
            .cedable_bytes = sch.registry.cedableLedgerBytes(params.entry.id),
            .refusal_buf = &refusal_buf,
            .refusal_len = &refusal_len,
        }) catch |err| {
            if (@TypeOf(params) == *LoadRequest and refusal_len > 0) params.recordRefusalText(refusal_buf[0..refusal_len]);
            return err;
        };
        txn.expert_source_assigned = rs.expert_source_assigned;
        active_budget = rs.budget;
        streaming_geom = rs.geom;
        planned_pack = rs.pack;
        vision_cost = rs.plan.vision;
        load_vision = rs.plan.vision.on;
        vision_dynamic = rs.plan.vision.on and rs.plan.vision.dynamic;
        if (vision_dynamic and vision_attach_bytes == 0) vision_attach_bytes = rs.plan.vision.attach_bytes;
        streaming_resident_bytes = rs.resident_bytes;
        planned_resident = rs.resident_bytes;
        planned_assistant = rs.assistant_bytes;
        {
            const mtp_for_fit = settings.mtpChoiceFor(params.mtp, params.config).on;
            const fit_need = streaming_budget_mod.expertStreamingFitNeed(params.config, 0, streaming_resident_bytes.?);
            const min_want = @max(fit_need, bills_ledger.loadRequirementBytes(params.config, streaming_resident_bytes.?, mtp_for_fit, 0));
            const target_want: u64 = if (active_budget.mode == .total_memory and active_budget.bytes > 0)
                @max(active_budget.bytes, min_want)
            else
                min_want +| bills_ledger.ledgerBesideLoadBytes(params.config);
            _ = cooler_lifecycle.cedeDonorsToFit(sch.allocator, sch.registry, params.entry.id, &txn, params.config, params.warmup_eager, target_want, min_want, true, donor_protect.hook());
        }
        if (params.expert_cache_fit_resolver) |fit| if (streaming_budget_mod.callFitResolver(fit, params.config, streaming_resident_bytes.?)) |refused| {
            // Static GPU working-set / declared wired-limit / SSD-budget refusals are unconditional.
            // Pure free-RAM refusals (`.check == .preflight`) wait for `settleAvailableBytes` and honor `--skip-mem-preflight`.
            if (refused.refusal.check == .preflight) {
                deferred_expert_fit_need = refused.refusal.needed;
            } else {
                return failExpertCacheRefusal(sch, params, refused, active_budget, planned_pack, load_vision, planned_assistant, if (streaming_geom) |*g| g else null);
            }
        };
    } else if (blk: {
        const catalog = load_clock.beginCatalog();
        defer catalog.end();
        break :blk try arch_load.residentLoadBytes(sch.localIo(), sch.allocator, params.model_dir, params.config, load_vision and !vision_dynamic, settings.mtpChoiceFor(params.mtp, params.config).on and !head_missing);
    }) |bytes| {
        streaming_resident_bytes = bytes;
    } else if (model_weights.usesSushiQuantMemoryBill(params.config)) {
        streaming_resident_bytes = if (load_catalog) |c|
            try streaming.sushiResidentLoadBytesFromCatalog(c, params.config, load_vision and !vision_dynamic, settings.mtpChoiceFor(params.mtp, params.config).on)
        else
            try streaming.sushiResidentLoadBytes(sch.localIo(), sch.allocator, params.model_dir, params.config, load_vision and !vision_dynamic, settings.mtpChoiceFor(params.mtp, params.config).on);
    }
    if (params.config.has_vision) {
        var line_buf: [256]u8 = undefined;
        if (vision_missing_weights) {
            log.info("[vision] off: this checkpoint ships no vision tower weights\n", .{});
        } else {
            log.info("{s}\n", .{streaming_budget_mod.visionLoadLine(&line_buf, vision_choice, streamed, vision_cost)});
        }
    } else if (model_settings.shared().vision_flag == true or model_settings.shared().vision_dynamic_flag == true) log.warn("[vision] --vision/--vision-dynamic ignored: this checkpoint has no vision tower\n", .{});

    params.config.keeps_tower = load_vision and !vision_dynamic and params.config.has_vision;
    params.config.vision_dynamic = load_vision and vision_dynamic and params.config.has_vision;
    params.config.vision_attach_bytes = if (params.config.vision_dynamic) vision_attach_bytes else 0;

    if (!scheduler_state.skipMemPreflight()) {
        const weights_bytes = streaming_resident_bytes orelse streaming.modelDiskBytes(sch.localIo(), params.model_dir);
        var reader = streaming.PreflightReader{ .io = sch.localIo(), .config = params.config };
        var avail_bytes = reader.read();
        const cedable_pre = sch.registry.cedableLedgerBytes(params.entry.id);
        const replan_avail: ?u64 = if (cedable_pre > 0)
            bills_machine.FitReadings.nowForWithCedable(bills_ledger.ledgerArch(params.config), cedable_pre).preflightAvailable().bytes
        else
            avail_bytes;
        settings.replanKvOffloadForHeadroom(params.config, weights_bytes, replan_avail);
        const mtp_on = settings.mtpChoiceFor(params.mtp, params.config).on;
        var priced = settings.preflightServing(params.config, weights_bytes, mtp_on, reader.last.?, sch.services.storage.load_serving_bill);
        var serving = priced.serving;
        var needed = priced.needed;
        if (avail_bytes != null) {
            const is_ledger = bills_ledger.ledgerArch(params.config);
            const want_preflight: u64 = if (is_ledger)
                (if (params.config.expert_memory_budget_tenths > 0)
                    @max(streaming_budget_mod.memoryBudgetTenthsToBytes(params.config.expert_memory_budget_tenths), needed)
                else
                    @max(bills_ledger.ledgerDesiredBudget(params.config, weights_bytes), needed))
            else
                needed;
            if (cooler_lifecycle.cedeDonorsToFit(sch.allocator, sch.registry, params.entry.id, &txn, params.config, params.warmup_eager, want_preflight, needed, false, donor_protect.hook())) {
                avail_bytes = reader.read();
                settings.replanKvOffloadForHeadroom(params.config, weights_bytes, avail_bytes);
                priced = settings.preflightServing(params.config, weights_bytes, mtp_on, reader.last.?, sch.services.storage.load_serving_bill);
                serving = priced.serving;
                needed = priced.needed;
            }
        }
        const settle_need = @max(needed, deferred_expert_fit_need);
        if (bills_machine.memInsufficientForLoad(weights_bytes, avail_bytes, settle_need) and reader.freeRamBinds()) {
            log.info("[preflight] {d:.2} GB available of {d:.2} GB needed; waiting while memory is still being released\n", .{
                @as(f64, @floatFromInt(avail_bytes.?)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(settle_need)) / (1024.0 * 1024.0 * 1024.0),
            });
            const settled = bills_machine.settleAvailableBytes(avail_bytes, settle_need, &settle_budget, &reader);
            if (settled.end == .shutdown) {
                log.info("[preflight] a shutdown was asked while waiting for memory; the load is refused\n", .{});
                return error.Shutdown;
            }
            avail_bytes = settled.avail;
            priced = settings.preflightServing(params.config, weights_bytes, mtp_on, reader.last.?, sch.services.storage.load_serving_bill);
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
        if (bills_machine.memInsufficientForLoad(weights_bytes, avail_bytes, needed)) {
            const avail = avail_bytes.?;
            var refusal = bills_refusal.LoadMemoryRefusal{
                .needed = needed,
                .avail = reader.last.?,
                .wired_limit_mb = wired_mb,
                .wired_beside = reader.readings.active +| reader.readings.ceiling.unplanned,
                .total_ram = reader.readings.ceiling.total_ram,
                .smaller_pack = settings.smallerPackOf(params.model_dir),
            };
            const ref_readings = bills_machine.FitReadings.nowForWithCedable(bills_ledger.ledgerArch(params.config), sch.registry.cedableLedgerBytes(params.entry.id));
            if (params.config.expert_streaming and active_budget.mode == .total_memory and active_budget.tenths > 0) {
                const fits_t: u32 = if (planned_pack) |*pk|
                    streaming_budget_mod.memoryBudgetThatFitsWith(
                        active_budget.tenths,
                        pk,
                        load_vision,
                        weights_bytes -| planned_resident,
                        mtp_on,
                        ref_readings,
                        .{
                            .max_weights_bytes = if (active_budget.weight_cap_bytes > 0) active_budget.weight_cap_bytes else null,
                            .machine_room_bytes = if (ref_readings.ceiling.planning() > 0) ref_readings.ceiling.planning() -| ref_readings.active else null,
                        },
                    )
                else
                    0;
                refusal.knob = .{ .memory_budget = .{
                    .tenths = active_budget.tenths,
                    .fits_tenths = fits_t,
                    .from_flag = active_budget.origin == .flag,
                    .weight_cap_tenths = active_budget.weight_cap_tenths,
                    .weight_from_flag = active_budget.weight_origin == .flag,
                    .weight_from_legacy_ssd = active_budget.weight_from_legacy_ssd,
                } };
            } else if (serving) |b| {
                const maximum: u32 = if (avail < bills_ledger.loadRequirementBytes(params.config, weights_bytes, mtp_on, 0)) 0 else b.max_context;
                sch.registry.mutex.lockUncancelable(sch.localIo());
                const context = model_registry_mod.MemoryContextRefusal{ .requested = b.requested_context, .maximum = maximum, .needed = needed, .available = avail, .kv_bits = b.kv_bits, .chunk = b.chunk, .smaller_pack = params.config.smaller_pack };
                params.entry.memory_context_refusal = context;
                if (@TypeOf(params) == *LoadRequest) params.memory_context_refusal = context;
                sch.registry.mutex.unlock(sch.localIo());
                refusal.knob = .{ .ctx_size = .{ .requested = b.requested_context, .fits = maximum, .from_flag = sch.ctx_size_flag > 0 } };
            } else if (params.config.expert_streaming and (params.config.expert_ssd_budget_bytes > 0 or active_budget.bytes > 0)) {
                const budget = if (params.config.expert_ssd_budget_bytes > 0) params.config.expert_ssd_budget_bytes else active_budget.bytes;
                const plan_at = streaming.BudgetPlanner{ .io = sch.localIo(), .allocator = sch.allocator, .config = params.config, .model_dir = params.model_dir, .vision = load_vision, .assistant = planned_assistant, .beside = weights_bytes -| planned_resident, .mtp_on = mtp_on, .geom = if (streaming_geom) |*g| g else null };
                const lp = streaming.LoadPlanner{ .plan = plan_at, .readings = ref_readings };
                const is_weight_budget = !active_budget.weight_from_legacy_ssd and active_budget.origin != .ram_default and (active_budget.tenths > 0 or active_budget.weight_cap_tenths > 0);
                if (is_weight_budget) {
                    const asked_tenths: u32 = if (active_budget.weight_cap_tenths > 0) active_budget.weight_cap_tenths else active_budget.tenths;
                    refusal.knob = .{ .weight_budget = .{ .tenths = asked_tenths, .fits_tenths = streaming_budget_mod.streamedWeightBudgetTenthsThatFits(asked_tenths, 0, lp), .from_flag = active_budget.origin == .flag } };
                } else {
                    refusal.knob = .{ .ssd_budget = .{ .gb = budget >> 30, .fits_gb = streaming_budget_mod.streamedBudgetThatFits(budget, 0, lp), .from_flag = active_budget.origin == .flag } };
                }
            }
            if (!params.config.expert_streaming and params.config.supportsExpertStreaming()) {
                const pack_res = if (load_catalog) |c|
                    streaming.inspectStreamingPackFromCatalog(sch.localIo(), sch.allocator, c, params.config, 0)
                else
                    streaming.inspectStreamingPack(sch.localIo(), sch.allocator, params.config, params.model_dir, 0);
                if (pack_res) |pack| {
                    refusal.stream_fits_tenths = streaming_budget_mod.memoryBudgetThatFits(bills_refusal.memory_budget_max_tenths + 1, &pack, load_vision, 0, mtp_on, ref_readings);
                } else |_| {}
            }
            var text_buf: [2048]u8 = undefined;
            const text = bills_refusal.loadMemoryRefusalText(&text_buf, refusal);
            log.err("{s}\n", .{text});
            if (@TypeOf(params) == *LoadRequest) params.recordRefusalText(text);
            return error.InsufficientMemory;
        }
        if (deferred_expert_fit_need > 0) if (params.expert_cache_fit_resolver) |fit| if (streaming_budget_mod.callFitResolver(fit, params.config, streaming_resident_bytes.?)) |refused| {
            return failExpertCacheRefusal(sch, params, refused, active_budget, planned_pack, load_vision, planned_assistant, if (streaming_geom) |*g| g else null);
        };
    } else if (params.config.kv_offload_active) {
        const weights_bytes = streaming_resident_bytes orelse streaming.modelDiskBytes(sch.localIo(), params.model_dir);
        var reader = streaming.PreflightReader{ .io = sch.localIo(), .config = params.config };
        settings.replanKvOffloadForHeadroom(params.config, weights_bytes, reader.read());
    }

    warnLiveKvOffload(params.config);
    if (params.config.kv_offload_active) {
        var dir_override_buf: [std.fs.max_path_bytes]u8 = undefined;
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const offload_dir = disk_placement.kvOffloadDir(server_state.activeKvOffloadDir(sch.localIo(), &dir_override_buf), &dir_buf);
        const kvp_fd = @import("kv_offload_client.zig").store.openKvpDirFd(offload_dir, true) catch |err|
            return disk_placement.kvOffloadInitError(offload_dir, err);
        _ = std.c.close(kvp_fd);
        const free_bytes: ?u64 = if (disk_placement.volumeSpaceNear(offload_dir)) |v| v.free else null;
        const kv_launch = bills_policy.kvCacheForLaunch(params.config, params.kv_quant);
        const kv_bits: u8 = if (kv_launch.config.isQuant()) kv_launch.config.bits else 16;
        const conc: u32 = @max(params.config.max_concurrent, 1);
        const load_ctx = model_settings.contextPick(sch.ctx_size_flag, params.config.overrides.ctx);
        const explicit_ctx = load_ctx.value > 0;
        const target_ctx: u32 = if (explicit_ctx)
            load_ctx.value
        else
            @min(params.config.contextCap(), bills_ledger.ledgerAutoWindow(params.config));
        const ssd_bill = arch_kv_offload.loadSpillBill(params.config, kv_bits, target_ctx, conc, free_bytes, !explicit_ctx);
        const auto_capped_to = if (ssd_bill.context_tokens < target_ctx) ssd_bill.context_tokens else 0;
        if (auto_capped_to != 0) params.config.kv_offload_ssd_ctx_cap = auto_capped_to;
        if (!ssd_bill.fits and !scheduler_state.skipMemPreflight()) {
            var text_buf: [2048]u8 = undefined;
            const text = bills_refusal.kvOffloadDiskRefusalText(&text_buf, ssd_bill, offload_dir);
            log.err("{s}\n", .{text});
            if (@TypeOf(params) == *LoadRequest) params.recordRefusalText(text);
            return error.KvOffloadDiskInsufficient;
        }
        var line_buf: [384]u8 = undefined;
        const line = bills_refusal.kvOffloadDiskLine(&line_buf, ssd_bill, offload_dir, auto_capped_to);
        if (line.len > 0) log.info("[kv-offload] {s}\n", .{line});
    }

    if (@TypeOf(params) == LoadParams) {
        signalPrechecked(sch);
        const hold_ms = startupLoadDelayMs();
        if (hold_ms > 0) {
            log.info("[load] SUSHI_TEST_LOAD_DELAY_MS: holding the startup load {d} ms\n", .{hold_ms});
            std.Io.sleep(sch.localIo(), .fromMilliseconds(@intCast(hold_ms)), .awake) catch {};
        }
    }

    txn.armCoolerAbort();
    const skip_warm = comptime @import("build_options").test_seams;
    txn.pipelines = if (params.warmup_eager and !(skip_warm and params.config.test_skip_warm)) cooler_lifecycle.beginPipelinesAsync(sch.localIo(), sch.allocator, params.config) else null;

    if (txn.pipelines) |*pipelines| {
        if (load_catalog) |cat| pipelines.bindPlanPack(cat);
    }
    try txn.loadTrunk(sch.localIo(), params.model_dir, load_catalog, load_vision and !vision_dynamic, settings.mtpChoiceFor(params.mtp, params.config).on);
    const weights_ptr = txn.weights_ptr.?;
    const xfm_ptr = txn.xfm_ptr.?;

    if (takeAsyncCpuPreload(params.entry)) |preload| {
        const preload_t0 = load_clock.now();
        try preload.awaitAndMerge(params.config, &xfm_ptr.config);
        load_clock.cpuPreloadDone(preload_t0);
    }
    try weights_mod.bindTokenizerRuntime(params.config, params.tok, params.chat_config, xfm_ptr);

    const kv_cache = bills_policy.kvCacheForLaunch(params.config, params.kv_quant);
    const load_ctx = model_settings.contextPick(sch.ctx_size_flag, params.config.overrides.ctx);
    var ctx_buf: [16]u8 = undefined;
    log.info("[kv-cache] {s} ({s}); ctx {s} ({s})\n", .{
        kv_cache.label(),                                      kv_cache.sourceName(),
        model_settings.contextLabel(&ctx_buf, load_ctx.value), settings_resolve.sourceLabel(load_ctx.source, "--ctx-size"),
    });
    const kv_quant_config = kv_cache.config;
    const mtp = settings.mtpChoiceFor(params.mtp, params.config);
    const mtp_streaming_off = settings.mtpDefaultOffUnderStreaming(mtp, params.config.expert_streaming, params.config.stream_mtp_head);
    const mtp_off = mtp_streaming_off or head_missing;
    const mtp_enabled = mtp.on and !mtp_off and !arch_config.fact(params.config, "no_mtp_head");
    if (!arch_config.fact(params.config, "no_mtp_head")) {
        var mtp_line: [192]u8 = undefined;
        log.info("{s}\n", .{settings.mtpLoadLine(
            &mtp_line,
            if (mtp_off) "off" else mtp.label(),
            if (head_missing) "the pack ships no drafting head; " else if (mtp_streaming_off) "streaming; " else "",
            mtp.sourceName(),
            if (!mtp_enabled) null else arch_drafter.Drafter.blockKindOf(xfm_ptr),
        )});
    }
    arch_serve.loadLines(params.config, .{ .io = sch.localIo(), .allocator = sch.allocator, .model_dir = params.model_dir, .mtp_source = mtp.sourceName() });
    arch_load.logLoad(params.config, kv_quant_config, mtp.on, params);
    var rows_buf: [320]u8 = undefined;
    if (arch_sched.coolerRowsLine(&rows_buf, params.config)) |line| log.info("{s}\n", .{line});
    if (chat_mod.templateTakesPreserveThinking(params.chat_config)) {
        const keep = settings_resolve.resolve(bool, model_settings.shared().preserve_thinking_flag, params.config.overrides.preserve_thinking, model_settings.default_preserve_thinking);
        log.info("[chat] preserve_thinking {s} ({s})\n", .{ if (keep.value) "on" else "off", settings_resolve.sourceLabel(keep.source, "--preserve-thinking") });
    }
    try weights_mod.applyRuntimeSetup(.{
        .profile = .serve,
        .config = params.config,
        .xfm = xfm_ptr,
        .kv_quant = kv_quant_config,
        .mtp_head_kv_quant = params.mtp_head_kv_quant,
    });

    if (trunk.diagEnvOn("SUSHI_PREFILL_UBENCH")) warmup_mod.prefillUbench(sch.allocator, xfm_ptr, params.config, params.tok, sch.services.admission.request_chunk);
    arch_load.warmUbench(sch.allocator, xfm_ptr, kv_quant_config, params.tok);
    try warmup_mod.decodeFwdUbench(sch.allocator, xfm_ptr);

    txn.vision_ptr = try weights_mod.loadVisionEncoder(sch.localIo(), sch.allocator, params.model_dir, params.config, xfm_ptr, weights_ptr, load_vision);
    weights_mod.restoreRoundCostTable(sch.allocator, sch.localIo(), params.config, params.model_dir, xfm_ptr);
    sch.drafter_block_size = 0;

    const mtp_cost_surface: spec_kind.MtpCostSurface = .generic;
    txn.aux_head = arch_load.loadHead(sch.localIo(), sch.allocator, params.model_dir, params.config, xfm_ptr, mtp_enabled);
    arch_load.prepare(params.config, xfm_ptr);
    if (mtp_enabled) _ = try arch_state.buildDraftRerank(xfm_ptr);

    try weights_mod.warmExpertStreamCache(sch.localIo(), xfm_ptr);

    if (static_bill.onLedger(params.config, params.warmup_eager)) {
        mlx.engine.close();
        mlx.engine.trim();
        const target: u64 = if (params.config.expert_memory_budget_tenths > 0)
            streaming_budget_mod.memoryBudgetTenthsToBytes(params.config.expert_memory_budget_tenths)
        else
            bills_ledger.ledgerDesiredBudget(params.config, txn.engine_before.heldSince() +| bills_policy.actualOrPlannedEngramHostBytes(params.config));
        const shortfall = static_bill.budgetShortfall(txn.engine_before, target);
        if (shortfall > 0) _ = cooler_lifecycle.cedeDonorsIdleOnly(sch.registry, params.entry.id, &txn, shortfall);
    }
    {
        var dry_tower: ?arch_media.Tower = if (params.config.vision_dynamic and txn.vision_ptr != null and txn.vision_ptr.?.mode != .resident)
            try arch_media.Tower.initDryForPlan(sch.allocator, params.config.*)
        else
            null;
        defer if (dry_tower) |*dt| dt.deinit();
        const plan_tower: ?*arch_media.Tower = if (txn.vision_ptr) |v|
            switch (v.mode) {
                .resident => |*tw| tw,
                .dynamic, .unloaded => if (dry_tower) |*dt| dt else null,
            }
        else
            null;
        try cooler_lifecycle.openLedger(params.config, xfm_ptr, txn.engine_before, params.warmup_eager, plan_tower);
        if (txn.vision_ptr) |v| v.setStaticLedger(params.config.static_ledger);
    }

    try tp.setConfig(sch.allocator, .{
        .rank = params.config.tp.rank,
        .world_size = params.config.tp.size,
        .coordinator = params.config.tp.coord,
        .ibv_devices = params.config.tp.ibv_devices,
        .config_digest = params.config.tpConfigDigest(),
    });
    try tp.init(sch.allocator);
    errdefer tp.deinit();

    if (tp.on() and xfm_ptr.config.static_prefill_chunk > 0) {
        const local_chunk = xfm_ptr.config.static_prefill_chunk;
        const synced_chunk = try tp.minU32(local_chunk);
        if (synced_chunk > 0 and synced_chunk != local_chunk) {
            log.info("[tp] synchronized static_prefill_chunk {d} -> {d} across {d} ranks\n", .{ local_chunk, synced_chunk, tp.shared().size });
            applySyncedPrefillChunk(params.config, &xfm_ptr.config, synced_chunk);
            try arch_cooler.planLoad(xfm_ptr);
        }
    }

    if (params.warmup_eager) {
        const verify_cap: ?u32 = if (mtp_enabled) (if (comptime split.call_scheduler_extern)
            scheduler_call.mtpPolicyWarmVerifyCap(
                params.config,
                scheduler_call.mtpPolicyResolveDepthCap(params.mtp_depth, mtp_cost_surface),
            )
        else blk: {
            const mp = @import("module_root").scheduler_backend.mtp_policy;
            break :blk mp.mtpWarmVerifyCap(
                params.config,
                mp.resolveMtpDepthCapForSurface(params.mtp_depth, mtp_cost_surface),
            );
        }) else null;
        try warmup_mod.warmLoadWith(sch.localIo(), sch.allocator, params.config, xfm_ptr, verify_cap, txn.aux_head, kv_quant_config, if (txn.pipelines) |*p| p else null);
    }
    weights_mod.settleLoadLatch(had_error_at_start);
    try bills.refuseLoadChunkBelowMin(params.config);
    try cooler_lifecycle.sealLedger(params.config, xfm_ptr, txn.engine_before);
    {
        const wired_t0 = load_clock.now();
        try weights_mod.settleWiredPin();
        weights_mod.logWiredPolicy();
        load_clock.wiredDone(wired_t0);
    }

    const entry = params.entry;
    @import("arch/handle.zig").stampIdentity(params.config, xfm_ptr, kv_quant_config);
    // Attach adaptive profiles and verify TP profile parity BEFORE `txn.commit` / `markReadyLocked`
    // so a startup mismatch rolls back cleanly via `errdefer tp.deinit()` + `errdefer txn.rollback()`
    // while `entry.state == .loading` (never publishing `.ready` to early HTTP readers), and cold
    // loads expose attached profiles before `finishLoadRequest` wakes the waiting HTTP thread.
    try attachLoadedProfiles(xfm_ptr, @TypeOf(params) == LoadParams);
    txn.commit(.{
        .entry = entry,
        .tok = params.tok,
        .chat_config = params.chat_config,
        .drafter_block_size = sch.drafter_block_size,
        .mtp_enabled = mtp_enabled,
        .mtp_depth = params.mtp_depth,
        .mtp_cost_surface = mtp_cost_surface,
    });
    prefix_attach.attachPrefixCache(sch.allocator, sch.localIo(), entry, .{
        .mem_resolver = params.prefix_cache_mem_resolver,
        .disk_resolver = params.prefix_cache_disk_resolver,
        .ssm_checkpoint_stride = params.ssm_checkpoint_stride,
        .ssm_checkpoint_max = params.ssm_checkpoint_max,
    }, .load);
    if (params.tokenize_cache_entries > 0) {
        entry.tokenize_cache = tokenize_cache_mod.TokenizeCache.init(
            sch.allocator,
            params.tokenize_cache_entries,
        );
    }

    var bytes_resident: u64 = if (params.config.expert_streaming)
        bills_policy.expertStreamingGateBytes(
            streaming_resident_bytes.?,
            params.config.expert_cache_bytes,
            bills_policy.loadStagingBytes(params.config, params.config.expert_fill_peak_bytes, params.config.expert_workspace_bytes),
            params.config.expert_bounce_bytes,
        )
    else
        bills_policy.residentWeightBytes(
            streaming_resident_bytes,
            entry.bytes_on_disk,
            if (streaming_resident_bytes == null and entry.bytes_on_disk == 0) streaming.modelDiskBytes(sch.localIo(), params.model_dir) else 0,
            params.config.num_hidden_layers,
            params.config.hidden_size,
        );
    if (params.config.static_ledger) |l| {
        bytes_resident = @max(bytes_resident, l.seenBytes());
    }

    sch.registry.mutex.lockUncancelable(sch.localIo());
    sch.registry.markReadyLocked(entry, bytes_resident);
    sch.registry.mutex.unlock(sch.localIo());

    sch.current_model = entry;
    if (comptime split.call_scheduler_extern) {
        scheduler_call.schedulerPublishHotCacheResidency(sch);
    } else {
        control_plane.publishHotCacheResidency(sch.residencyTarget());
    }
    load_clock.end();
    if (timeline.enabled()) {
        var extra: timeline.MemSnapshotExtra = .{
            .metal_alloc = metal.allocatedBytes(),
            .active_reqs = 0,
        };
        if (params.config.static_ledger) |l| {
            const snap = l.snapshot();
            extra.ledger_committed = snap.committed;
            extra.ledger_budget = snap.budget;
            extra.kv_bytes = snap.of(.state) +| snap.of(.kv_slab);
            extra.parked_bytes = snap.classBytes(.parked);
            extra.vision_attach = snap.of(.vision_attach);
        } else {
            extra.kv_bytes = kv_offload_types.slab_bytes.load(.monotonic);
            if (entry.vision_encoder) |v| {
                if (v.isAttached()) extra.vision_attach = v.attachBytes();
            }
        }
        timeline.recordMemSnapshotFull("model_ready", extra);
    }
    {
        var line_buf: [512]u8 = undefined;
        log.info("{s}\n", .{load_clock.line(&line_buf, &load_clock.shared().load)});
    }
}

// ── Cold-load, eviction, and unload request handlers ──

/// Attaches active adaptive ablation profiles to `xfm_ptr` and, on startup loads (`verify_tp`),
/// verifies profile-registry fingerprint parity across all TP ranks before committing residency.
pub fn attachLoadedProfiles(xfm_ptr: *Trunk, verify_tp: bool) !void {
    const profiles = @import("adaptive_config.zig").activeProfiles().load(.acquire);
    arch_handle.attachProfiles(xfm_ptr, profiles);
    if (!verify_tp) return;
    if (!tp.configured() or tp.isLost()) return;
    try verifyTpProfilesWith(profiles, tp.bcastBytes, tp.minU32);
}

/// Pure TP profile-fingerprint consensus check factored out for deterministic host testing.
pub fn verifyTpProfilesWith(
    profiles: ?*const @import("ablation.zig").Registry,
    comptime bcast_fn: fn ([]u8) anyerror!void,
    comptime min_u32_fn: fn (u32) anyerror!u32,
) !void {
    const fp: [32]u8 = if (profiles) |reg| reg.fingerprint() else @splat(0);
    var leader_fp = fp;
    try bcast_fn(&leader_fp);
    if (try min_u32_fn(@intFromBool(std.mem.eql(u8, &leader_fp, &fp))) == 0) {
        return error.SushiTpConfigMismatch;
    }
}

/// Propagates a TP-synchronized static prefill chunk to both the load config (installed on
/// `LoadedModel` and read by warmup, `sealLedger`, and serving prefill) and the trunk's config copy,
/// re-clamping `interleave_prefill_chunk` and updating the open ledger's terms.
fn applySyncedPrefillChunk(load_cfg: *ModelConfig, xfm_cfg: *ModelConfig, synced_chunk: u32) void {
    load_cfg.static_prefill_chunk = synced_chunk;
    load_cfg.pinned_prefill_chunk = synced_chunk;
    const interleave = bills_ledger.fixInterleaveChunk(load_cfg, synced_chunk);
    xfm_cfg.static_prefill_chunk = synced_chunk;
    xfm_cfg.pinned_prefill_chunk = synced_chunk;
    xfm_cfg.interleave_prefill_chunk = interleave;
    if (load_cfg.static_ledger) |led| {
        if (bills_ledger.ledgerTermsAt(load_cfg, bills_policy.defaultKvBits(load_cfg), synced_chunk)) |terms| {
            led.terms = terms;
        }
    }
}

/// Takes a resident model out of memory, inside its job turn: its restore points not on SSD are written while the
/// state they lean on is still there, then its arrays and its arch's process-wide state go.
fn retire(entry: *LoadedModel, why: []const u8) void {
    control_plane.flushLiveState(entry, why, arch_sched.flushResident, static_bill.syncParked);
    if (std.mem.eql(u8, why, "unload") or std.mem.eql(u8, why, "evict")) {
        if (comptime split.call_scheduler_extern) {
            scheduler_call.adaptiveParkExportsForUnload(entry);
        } else if (@import("module_root").scheduler_backend.adaptive_serving.currentPtr().*) |rt| {
            rt.parkExportsForUnload(entry);
        }
    }
    entry.unloadResident();
    if (entry.config) |c| arch_serve.unloadModel(c);
}

/// Drops the scheduler's view of a model `retire` freed.
fn dropViewsOf(sch: *Scheduler, entry: *LoadedModel) void {
    if (sch.current_model != entry) return;
    sch.current_model = null;
    if (comptime split.call_scheduler_extern) {
        scheduler_call.schedulerPublishHotCacheResidency(sch);
    } else {
        control_plane.publishHotCacheResidency(sch.residencyTarget());
    }
}

fn flushEviction(evicted_cooler: bool) void {
    if (!evicted_cooler or !metal.deviceInitialized()) return;
    if (metal.healthFault() == null) mlx.engine.close();
    mlx.engine.trim();
    metal.commitResident();
    if (metal.isMetal4Stalled()) metal.recoverStalledQueue();
    if (metal.healthFault() == null) {
        const dev = metal.device() catch unreachable;
        dev.touchAfterEviction();
    }
}

pub fn runLoadRequest(sch: *Scheduler, req: *LoadRequest) bool {
    const job = cooler_lifecycle.JobTurn.begin(null, req.config);
    defer job.end();
    const wired_before = if (req.evict_entries.len > 0) status.getWiredMemBytes() else 0;
    var evicted_bytes: u64 = 0;
    var evicted_cooler = false;
    for (req.evict_entries) |victim| {
        const victim_bytes = victim.bytes_resident;
        log.info("[registry] evicting model id={s} ({d:.2} GB resident)\n", .{
            victim.id,
            @as(f64, @floatFromInt(victim_bytes)) / 1_073_741_824.0,
        });
        {
            const victim_job = cooler_lifecycle.JobTurn.begin(victim.handle, victim.config);
            defer victim_job.end();
            evicted_cooler = evicted_cooler or victim_job.own;
            retire(victim, "evict");
        }
        dropViewsOf(sch, victim);
        evicted_bytes +|= victim_bytes;
        sch.registry.mutex.lockUncancelable(sch.localIo());
        sch.registry.accountEvictedLocked(victim_bytes);
        sch.registry.finalizeEvictionLocked(victim);
        sch.registry.mutex.unlock(sch.localIo());
    }
    flushEviction(evicted_cooler);
    if (evicted_bytes > 0) waitForUnwire(sch.localIo(), wired_before, evicted_bytes);
    sch.registry.mutex.lockUncancelable(sch.localIo());
    const idle = sch.registry.countLoadedLocked() == 0;
    sch.registry.mutex.unlock(sch.localIo());
    if (idle) gpu_mem.refreshIdleGpuFloor();

    const had_error = mlx.errorPending();
    doLoadOnInferenceThread(sch, req) catch |err| {
        failLoadRequest(sch, req, err, had_error);
        return false;
    };

    log.info("[registry] model id={s} ready ({d:.2} GB resident)\n", .{
        req.entry.id,
        @as(f64, @floatFromInt(req.entry.bytes_resident)) / 1_073_741_824.0,
    });
    if (comptime split.call_scheduler_extern) {
        scheduler_call.adaptiveOnModelReady(req.entry);
    } else if (@import("module_root").scheduler_backend.adaptive_serving.currentPtr().*) |rt| {
        rt.onModelReady(req.entry);
    }
    finishLoadRequest(sch, req, .ok);
    return true;
}

fn failLoadRequest(sch: *Scheduler, req: *LoadRequest, err: anyerror, had_error: bool) void {
    const ename = err_name.format(err);
    log.err("[registry] load failed for model id={s}: {s}\n", .{ req.entry.id, ename });
    mlx.dropLatchedErrorUnless(had_error);
    req.failed_name.set(ename);
    finishLoadRequest(sch, req, .{ .failed = err });
}

fn finishLoadRequest(sch: *Scheduler, req: *LoadRequest, outcome: model_registry_mod.LoadAttempt.Outcome) void {
    req.done_mu.lockUncancelable(sch.localIo());
    defer req.done_mu.unlock(sch.localIo());
    req.outcome = outcome;
    req.done = true;
    req.done_cond.broadcast(sch.localIo());
}

pub fn runUnloadRequest(sch: *Scheduler, req: *UnloadRequest) void {
    const entry = req.entry;
    const bytes = entry.bytes_resident;
    log.info("[registry] unloading model id={s} ({d:.2} GB resident)\n", .{
        entry.id,
        @as(f64, @floatFromInt(bytes)) / 1_073_741_824.0,
    });
    const wired_before = status.getWiredMemBytes();
    const job = cooler_lifecycle.JobTurn.begin(entry.handle, entry.config);
    const was_cooler = job.own;
    retire(entry, "unload");
    job.end();
    flushEviction(was_cooler);
    waitForUnwire(sch.localIo(), wired_before, bytes);
    dropViewsOf(sch, entry);
    sch.registry.mutex.lockUncancelable(sch.localIo());
    sch.registry.accountEvictedLocked(bytes);
    sch.registry.finalizeEvictionLocked(entry);
    const left = sch.registry.countLoadedLocked();
    sch.registry.mutex.unlock(sch.localIo());
    control_plane.publishDiskStats(sch.localIo(), sch.registry, sch.services.storage, &sch.tiers_declined);

    if (left > 0) weights_mod.retryWiredPin();
    if (!(was_cooler and left == 0)) weights_mod.logWiredPolicy();

    req.done_mu.lockUncancelable(sch.localIo());
    req.done = true;
    req.done_cond.broadcast(sch.localIo());
    req.done_mu.unlock(sch.localIo());
}

/// The kernel unwires a freed Metal buffer asynchronously (~0.5 s for 50 GB); wait until most of what
/// was freed leaves the wired set, or until `unwire_wait_max_ms` elapses.
fn waitForUnwire(io: std.Io, wired_before: u64, freed: u64) void {
    if (wired_before == 0 or freed == 0) return;
    var waited_ms: u32 = 0;
    const deadline = unwireDeadline(freed);
    while (!server_state.shared().shutdown_requested.load(.acquire)) : (waited_ms += 50) {
        const now = status.getWiredMemBytes();
        if (settings.unwireSettled(wired_before, now, freed)) break;
        if (waited_ms >= deadline) {
            const short = freed -| (wired_before -| now);
            if (deadline != 0 and short > 2 << 30)
                log.warn("[registry] unwire deadline after {d} ms, wired memory fell {d} MiB short of the expected drop\n", .{ waited_ms, short >> 20 });
            break;
        }
        if (comptime @import("build_options").test_seams) _ = unwire_polls_for_test.fetchAdd(1, .acq_rel);
        std.Io.sleep(io, .fromMilliseconds(50), .real) catch return;
    }
    if (waited_ms > 0) log.info("[registry] waited {d} ms for the unloaded model's memory to unwire\n", .{waited_ms});
}

fn unwireDeadline(freed: u64) u32 {
    const max_ms = if (comptime @import("build_options").test_seams) unwireWaitMaxMsPtr().* else UNWIRE_WAIT_MAX_MS;
    if (freed > 10 << 30 and max_ms == UNWIRE_WAIT_MAX_MS) return 8000;
    return max_ms;
}

const UNWIRE_WAIT_MAX_MS: u32 = 3000;
/// How long an unload waits for its pages to leave the wired set; a test's tiny model never frees 90% of its bill.
pub inline fn unwireWaitMaxMsPtr() *u32 {
    return &@import("test_seam_cells.zig").state().model_load_unwire_wait_max_ms;
}
var unwire_polls_for_test = std.atomic.Value(u32).init(0);

// ── Coordinator tests ──

test "waitForUnwire honors unwire_wait_max_ms" {
    try testing.expectEqual(@as(u32, UNWIRE_WAIT_MAX_MS), unwireWaitMaxMsPtr().*);
    const was = unwireWaitMaxMsPtr().*;
    unwireWaitMaxMsPtr().* = 0;
    defer unwireWaitMaxMsPtr().* = was;
    unwire_polls_for_test.store(0, .release);
    const tio = std.Io.Threaded.global_single_threaded.io();
    waitForUnwire(tio, 1 << 30, 100 << 30);
    try testing.expectEqual(@as(u32, 0), unwire_polls_for_test.load(.acquire));
}

test "waitForUnwire returns at once when shutdown_requested is set" {
    const prev_max = unwireWaitMaxMsPtr().*;
    unwireWaitMaxMsPtr().* = 500;
    defer unwireWaitMaxMsPtr().* = prev_max;
    const prev_shutdown = server_state.shared().shutdown_requested.swap(true, .acq_rel);
    defer server_state.shared().shutdown_requested.store(prev_shutdown, .release);
    unwire_polls_for_test.store(0, .release);
    const tio = std.Io.Threaded.global_single_threaded.io();
    waitForUnwire(tio, 1, 10 << 30);
    try testing.expectEqual(@as(u32, 0), unwire_polls_for_test.load(.acquire));
}

test "preloadCpuState refuses an unsupported checkpoint format by name" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "g");
    try tmp.dir.writeFile(io, .{ .sub_path = "g/model-Q4_K_M.gguf", .data = "GGUF" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/g", .{buf[0..root_len]});
    defer testing.allocator.free(path);
    try expectError(error.ModelFormatUnsupported, preloadCpuState(testing.allocator, io, path));
}

test "preloadCpuState frees the parsed config when the tokenizer then fails to read" {
    const io = std.testing.io;
    if (@import("arch/meta.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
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

test "a failed cold load drops the MLX error it latched and keeps one latched before it" {
    try mlx.requireGpu();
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

test "applySyncedPrefillChunk updates both load config and trunk config including interleave width" {
    var load_cfg: ModelConfig = .{
        .model_type = "test",
        .weight_prefix = "model",
        .num_hidden_layers = 4,
        .hidden_size = 128,
        .head_dim = 32,
        .num_attention_heads = 4,
        .num_key_value_heads = 4,
        .max_position_embeddings = 4096,
        .static_prefill_chunk = 2048,
        .pinned_prefill_chunk = 2048,
        .interleave_prefill_chunk = 1024,
    };
    var xfm_cfg = load_cfg;

    applySyncedPrefillChunk(&load_cfg, &xfm_cfg, 512);

    try testing.expectEqual(@as(u32, 512), load_cfg.static_prefill_chunk);
    try testing.expectEqual(@as(u32, 512), load_cfg.pinned_prefill_chunk);
    try testing.expectEqual(@as(u32, 512), xfm_cfg.static_prefill_chunk);
    try testing.expectEqual(@as(u32, 512), xfm_cfg.pinned_prefill_chunk);
    try testing.expectEqual(load_cfg.interleave_prefill_chunk, xfm_cfg.interleave_prefill_chunk);
    try testing.expect(load_cfg.interleave_prefill_chunk <= 512);
}

test "L6 differential parity: AsyncCpuPreload produces identical CpuState and EOS merge as preloadCpuState and cleans up on error" {
    const io = std.testing.io;
    if (@import("arch/meta.zig").ofModelType("qwen4_exp") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("fixtures/model-configs/qwen4_exp.json") });
    const minimal_tok =
        \\{
        \\  "version": "1.0",
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"a": 0, "b": 1, "<|im_end|>": 2, "<|endoftext|>": 3, "<pad>": 4},
        \\    "merges": []
        \\  },
        \\  "added_tokens": [
        \\    {"id": 2, "content": "<|im_end|>", "special": true},
        \\    {"id": 3, "content": "<|endoftext|>", "special": true},
        \\    {"id": 4, "content": "<pad>", "special": true}
        \\  ]
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = minimal_tok });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\":\"<|im_end|>\"}" });

    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];

    var sync_state = try preloadCpuState(testing.allocator, io, dir);
    defer freeCpuState(testing.allocator, &sync_state);

    const async_preload = try AsyncCpuPreload.start(testing.allocator, io, dir);
    defer async_preload.deinit();
    var async_state = try async_preload.finish();
    defer freeCpuState(testing.allocator, &async_state);

    try testing.expectEqualStrings(sync_state.config.model_type, async_state.config.model_type);
    try testing.expectEqualSlices(u32, sync_state.config.eosTokenSlice(), async_state.config.eosTokenSlice());
    try testing.expect(async_state.config.isEosToken(2));
    try testing.expect(async_state.config.isEosToken(3));
    try testing.expect(async_state.config.isEosToken(4));
    try testing.expectEqual(sync_state.tok.vocabCount(), async_state.tok.vocabCount());
    try testing.expectEqual(sync_state.tok.specialCount(), async_state.tok.specialCount());

    // Error path: invalid tokenizer.json must fail cleanly on awaitAndMerge / finish without leaking config or wrapper.
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "not json" });
    const bad = try AsyncCpuPreload.start(testing.allocator, io, dir);
    defer bad.deinit();
    if (bad.finish()) |st| {
        var s = st;
        freeCpuState(testing.allocator, &s);
        return error.TestExpectedError;
    } else |_| {}
}

test "large evictions extend the unwire deadline and honor test overrides" {
    try testing.expectEqual(@as(u32, 3000), unwireDeadline(10 << 30));
    try testing.expectEqual(@as(u32, 8000), unwireDeadline(11 << 30));
    const saved = unwireWaitMaxMsPtr().*;
    defer unwireWaitMaxMsPtr().* = saved;
    unwireWaitMaxMsPtr().* = 0;
    try testing.expectEqual(@as(u32, 0), unwireDeadline(11 << 30));
}

test "Cooler eviction flushes dirty residency and touches the queue once" {
    const dev = metal.device() catch return error.SkipZigTest;
    const buf = try dev.alloc(4096);
    metal.commitResident();
    buf.release();
    const before = metal.touchesCount();
    flushEviction(false);
    try testing.expect(metal.residentDirty());
    try testing.expectEqual(before, metal.touchesCount());
    flushEviction(true);
    try testing.expect(!metal.residentDirty());
    try testing.expectEqual(before + 1, metal.touchesCount());
    try testing.expect(metal.healthFault() == null);
}

test "Cooler eviction commits even when unhealthy and recovers a stalled queue before touching" {
    const dev = metal.device() catch return error.SkipZigTest;
    const buf = try dev.alloc(4096);
    metal.commitResident();
    buf.release();
    const before = metal.touchesCount();
    {
        metal.TestQueues.unhealthy(true);
        defer metal.TestQueues.unhealthy(false);
        try testing.expect(metal.residentDirty());
        flushEviction(true);
        try testing.expect(!metal.residentDirty());
        try testing.expectEqual(before, metal.touchesCount());
    }
    if (dev.metal4Active()) {
        const queues = try metal.TestQueues.install();
        defer queues.restore();
        metal.TestQueues.stall();
        flushEviction(true);
        try testing.expect(metal.healthFault() == null);
        try testing.expectEqual(before + 2, metal.touchesCount());
    }
}

test "Cooler eviction drains retired mappings and the free pool during a JobTurn" {
    try mlx.requireGpu();
    const core = @import("tensor/core.zig");
    const cfg: ModelConfig = .{ .model_type = "mistral5" };
    const enabled = mlx.engine.enabled;
    defer @import("test_support.zig").restoreEngine(enabled);
    const job = cooler_lifecycle.JobTurn.begin(null, &cfg);
    defer job.end();
    const live = try core.freshForHost(.uint8, &.{4096});
    defer core.release(live);
    live.store.ptr[0] = 73;
    const before = core.mappedTotal();
    {
        const region = try model_weights.ownedRegionUnpinned(4096);
        const src = core.wrapMapped(region.ptr, .float32, &.{1024}, region, struct {
            fn release(raw: ?*anyopaque) callconv(.c) void {
                model_weights.destroyRegion(@ptrCast(@alignCast(raw.?)));
            }
        }.release) catch |err| {
            model_weights.destroyRegion(region);
            return err;
        };
        defer core.release(src);
        const copy = try @import("tensor/ops.zig").contiguousCopy(src);
        core.release(copy);
    }
    try testing.expect(core.mappedTotal() > before);
    try testing.expect(core.poolFree() > 0);
    flushEviction(true);
    try testing.expectEqual(before, core.mappedTotal());
    try testing.expectEqual(@as(u64, 0), core.poolFree());
    try testing.expectEqual(@as(u8, 73), live.store.ptr[0]);
}

test "live KV offload warns only for active loads without the launch flag" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    var path: [std.fs.max_path_bytes]u8 = undefined;
    try log.openFile(try std.fmt.bufPrint(&path, "{s}/offload.log", .{root}), 0);
    defer log.closeFile();
    const level = log.getLevel();
    defer log.setLevel(level);
    log.setLevel(.warn);
    const flag = server_state.shared().kv_offload_flag;
    defer server_state.shared().kv_offload_flag = flag;
    server_state.shared().kv_offload_flag = null;
    var config = ModelConfig{};
    warnLiveKvOffload(&config);
    config.kv_offload_active = true;
    server_state.shared().kv_offload_flag = .on;
    warnLiveKvOffload(&config);
    try testing.expectEqual(0, (try tmp.dir.statFile(testing.io, "offload.log", .{})).size);
    server_state.shared().kv_offload_flag = null;
    warnLiveKvOffload(&config);
    const lines = try tmp.dir.readFileAlloc(testing.io, "offload.log", testing.allocator, .limited(4096));
    defer testing.allocator.free(lines);
    try testing.expectEqual(1, std.mem.count(u8, lines, "warning: SSD KV offload is an experimental feature"));
}
