const std = @import("std");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const prompt_tok_cache_mod = @import("text/prompt_tok_cache.zig");
const generate_mod = @import("generate.zig");
const chat_mod = @import("chat.zig");
const decode_constraints = @import("text/decode_constraints.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const log = @import("log.zig");
const server_state = @import("server_state.zig");
const runtime_state = @import("runtime_state.zig");
const adaptive = @import("adaptive_serving.zig");
const internal = @import("internal_mode.zig");
const http = @import("http.zig");
const json_text = @import("text/json_text.zig");
const request_model = @import("request_model.zig");
const request_parse = @import("request_parse.zig");
const request_arm = @import("request_arm.zig");
const request_admission = @import("request_admission.zig");
const web_tools = @import("web_tools.zig");
const webui = @import("webui.zig");
const chat_completions = @import("chat_completions.zig");
const arch_flags = @import("arch/flags.zig");
const arch_serve = @import("arch/handle.zig");
const arch_media = @import("arch/media.zig");
const scheduler_mod = @import("scheduler/state.zig");
const sched_policy = @import("sched_policy.zig");
const services_mod = @import("scheduler/services.zig");
const model_load = @import("model_load/params.zig");
const load_settings = @import("model_load/settings.zig");
const split = @import("unit_split.zig");
const engine_call = @import("engine_call.zig");
const model_registry_mod = @import("model_registry.zig");
const FolderId = @import("folder_identity.zig").FolderId;
const model_settings = @import("model_settings.zig");
const settings_resolve = @import("settings_resolve.zig");
const metrics = @import("status.zig");
const instr = @import("metrics.zig");
const update_mod = @import("update.zig");
const io_util = @import("io_util.zig");
const err_name = @import("err_name.zig");

const Tokenizer = tokenizer_mod.Tokenizer;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const anthropic = @import("anthropic.zig");
const completions = @import("completions.zig");
const gemini = @import("gemini.zig");
const gemini_api = @import("gemini_api.zig");
const responses_api = @import("responses_api.zig");
const generation_stream = @import("generation_stream.zig");
const http_conn = @import("http_conn.zig");
const http_head = @import("http_head.zig");
const http_routes = @import("http_routes.zig");
const boot_gate = @import("boot_gate.zig");
const fd_limits = @import("fd_limits.zig");
const request_media = @import("request_media.zig");
const request_policy = @import("request_policy.zig");
const models_api = @import("models_api.zig");
const prefix_cache_admin = @import("prefix_cache_admin.zig");
const downloads = @import("downloads.zig");
const loop_download = @import("loop_download.zig");
const metrics_history = @import("metrics_history.zig");
const expert_stats = @import("expert_stats.zig");
const gpu_clock_live = @import("gpu_clock_live.zig");
const settings_api = @import("settings_api.zig");
const bills = @import("billing/root.zig");
const bills_policy = @import("billing/policy.zig");
const bills_ledger = @import("billing/ledger_plan.zig");
const bills_mlx = @import("billing/legacy_mlx.zig");
const fast_model = @import("fast_model.zig");
const flag_value = @import("flag_value.zig");
const mcp_http_server = @import("mcp/http_server.zig");
const mcp_worker_types = @import("mcp/worker_types.zig");
const bills_machine = @import("billing/machine.zig");
const bills_refusal = @import("billing/refusal.zig");
const streaming_budget = @import("billing/budget.zig");
const gpu_mem = @import("gpu_mem.zig");
const expectError = @import("test_expect.zig").expectError;

/// Number of live per-connection threads. Incremented before each spawn,
/// decremented when the thread's handler returns. On shutdown, `serve` waits
/// for this to reach 0 before returning (which runs `scheduler.deinit`) — a
/// detached conn thread still in `Scheduler.complete` would otherwise race
/// deinit's teardown of the slot queues into a use-after-free (SIGSEGV).
var active_conn_threads = std.atomic.Value(u32).init(0);
/// Default cap on concurrent HTTP connection threads so a connection flood
/// cannot spawn unbounded OS threads. Scales up when `queue_cap` is larger.
pub const DEFAULT_MAX_CONN_THREADS: u32 = 256;
/// Test hook to lower the connection-thread cap without spawning hundreds of threads.
pub var max_conn_threads_for_test: ?u32 = null;
var conn_drain_mu: std.Io.Mutex = .init;
var conn_drain_cond: std.Io.Condition = .init;
/// A test runs this between the drain loop and the drain's verdict, to prove the verdict reads what the loop read.
pub var after_drain_loop_for_test: ?*const fn () void = null;

/// Latched when `serve()` is terminating due to an unexpected static-TP link loss (exits non-zero for supervisors).
var tp_lost_shutdown = std.atomic.Value(bool).init(false);

fn signalHandler(_: std.posix.SIG) callconv(.c) void {
    server_state.requestShutdown();
}

// Plan 05: drafter state moved to `LoadedModel` (per-model `drafter`,
// `drafter_block_size`, `drafter_path`). The previous module-level
// `default_drafter` / `default_enable_drafter` / `default_draft_block_size`
// / `global_drafter_path` singletons were removed; handlers now read
// these fields off the request's resolved `*LoadedModel` (`lm.drafter`,
// etc.). `default_enable_drafter` semantics (`drafter != null and !isMoe()`)
// is re-computed per-request as `lm.drafter != null and !config.isMoe()`.

pub fn requestShutdown() void {
    server_state.requestShutdown();
    if (server_state.global_registry) |r| r.beginShutdown();
}

fn onTpLost() void {
    const tp = @import("tp.zig");
    // Planned teardown (`tp.cancelLink` / `tp.markShutdown`) and adaptive TP mode (which recovers
    // back to TP1 and quarantines via `adaptive.Runtime`) must not terminate the server.
    if (tp.leaving() or tp.isShuttingDown() or runtime_state.shared().adaptive_tp) return;
    if (!runtime_state.shared().shutdown_requested.swap(true, .acq_rel)) {
        tp_lost_shutdown.store(true, .release);
    }
    server_state.wakeShutdown();
}

/// The browser chat page: assembled and validated at build time from `src/webui/` into one self-contained HTML document.
const chat_page_html = webui.index_html;
/// Clickjacking defenses emitted on every served Web UI HTML response.
const webui_security_headers = "X-Frame-Options: DENY\r\nContent-Security-Policy: frame-ancestors 'none'\r\n";

fn activeDownloadGate(io: std.Io, folder: *const FolderId) bool {
    return downloads.hasActiveJobFor(io, folder) or loop_download.hasActiveJobFor(io, folder);
}

fn activeDownloadAny() bool {
    return downloads.hasAnyActiveJob() or loop_download.hasAnyActiveJob();
}

/// Installs the load and active-download gates and says why the launch folder cannot load, or null: a `--model`
/// folder the gate refuses ends the boot, as a failed startup load does.
fn launchRefusal(params: model_load.LoadParams, buf: []u8) ?[]const u8 {
    params.registry.load_gate = downloads.loadGate;
    params.registry.active_download_gate = activeDownloadGate;
    params.registry.active_download_any = activeDownloadAny;
    if (params.no_initial_load) return null;
    return params.registry.loadBlocked(buf, params.entry);
}

/// Start the HTTP server on the given host and port.
///
/// `cfg` carries all process-wide defaults (context size, timeouts, PLD
/// defaults, reasoning budget). It's copied into the module-level
/// `server_config` before the listen loop starts.
///
/// Order: bind; start the launch model's load and wait out its refusals (`Scheduler.init`); serve while the rest of
/// the load runs; then the post-load lines and hooks, which a request that got the model waits for (`boot_gate`).
fn noteGaugeActivity() void {
    server_state.gauge_sampler.noteActivity();
}

/// Scheduler service callbacks and shutdown flag wired by the HTTP server.
fn loopCloseBoundForModel(allocator: std.mem.Allocator, lm: *LoadedModel, tok: *const Tokenizer, prompt_ids: []const u32, enable_thinking: bool) ?decode_constraints.ThinkBound {
    return request_arm.loopCloseBound(allocator, lm.handle != null, lm.chat_config, tok, prompt_ids, enable_thinking);
}

pub fn serverServices() services_mod.Services {
    return .{
        .admission = .{
            .fits = &bills.prefillFitsNow,
            .numbers = &bills.prefillBillNumbersNow,
            .request_chunk = &bills.requestPrefillChunkNow,
            .adapt = &bills.adaptivePrefillWidthNow,
            .adaptive_enabled = &bills_ledger.adaptivePrefillChunkEnabled,
            .widen_ok = &bills.adaptivePrefillWidenStillFits,
            .refused_log = &bills.logPrefillRefusal,
        },
        .vision = .{
            .encode_available = &request_media.visionEncodeAvailable,
            .image_decode = &request_media.decodeEncodedImage,
            .encode_bill = &request_media.visionEncodeBillBytes,
            .fit_fault = &request_media.towerFitFault,
        },
        .storage = .{
            .load_serving_bill = &bills.loadServingBill,
            .disk_ask = &bills_policy.diskAskFor,
            .effective_ssm_stride = &bills_policy.effectiveSsmCheckpointStride,
        },
        .thinking = .{
            .loop_close_bound = &loopCloseBoundForModel,
        },
        .activity = .{
            .note_activity = &noteGaugeActivity,
        },
        .shutdown_flag = &runtime_state.shared().shutdown_requested,
    };
}

pub fn serve(
    io: std.Io,
    allocator: std.mem.Allocator,
    /// Phase A1: model load happens on the scheduler's inference thread. The
    /// caller (main.zig) is responsible only for CPU-side setup (config parse,
    /// tokenizer load, EOS resolution, chat-template load); everything that
    /// touches mlx is done on the inference thread.
    load_params: model_load.LoadParams,
    config: *model_mod.ModelConfig,
    host: []const u8,
    port: u16,
    cfg: server_state.ServerConfig,
) !void {
    var refusal_buf: [512]u8 = undefined;
    if (launchRefusal(load_params, &refusal_buf)) |why| {
        log.err("[load] {s} is not loaded: {s}\n", .{ load_params.entry.id, why });
        return error.PackDownloading;
    }
    // Before the listener and the SSD tier take their descriptors.
    fd_limits.raiseOpenFileLimit();
    _ = server_state.ensureShutdownWake();
    server_state.drainShutdownWakeIfNotRequested();
    runtime_state.shared().server_config = cfg;
    // Before `Scheduler.init`: that call starts the model load and every load-time bill inside it
    // asks for the KV width.
    runtime_state.shared().configured_kv_quant = load_params.kv_quant;
    defer runtime_state.shared().configured_kv_quant = null;
    runtime_state.shared().configured_mtp = load_params.mtp;
    defer runtime_state.shared().configured_mtp = null;
    if (comptime @import("builtin").is_test) if (cfg.test_on_cooler) |on| @import("cooler_side.zig").forTest(load_params.config, on);

    server_state.listen_host = host;
    server_state.listen_port = port;
    _ = server_state.ownLocalHost();
    var listener: ?std.Io.net.Server = if (cfg.embedded_client != null) null else http_conn.startListener(host, port) catch |err| {
        var msg_buf: [512]u8 = undefined;
        if (http.startupRefusal(err, host, port, &msg_buf)) |msg| {
            log.err("{s}\n", .{msg});
            std.process.exit(1);
        }
        return err;
    };
    if (listener) |l| server_state.listen_port = l.socket.address.ip4.port;

    // `stopServing` closes the downloads; a process that serves again (the test binary does) opens them here.
    downloads.start();
    loop_download.start();
    const boots_model = !load_params.no_initial_load;
    if (boots_model) boot_gate.process.begin();
    defer if (!boot_gate.process.opened.isSet()) boot_gate.process.fail(io);

    // ── Phase A1: spin up the scheduler. Its inference thread does the
    //    Trunk/vision/drafter load, JIT compile, and warmup; mlx ops
    //    are bound to that thread's GPU stream. `init` returns once the load
    //    has passed its refusals, so a refusal still ends the boot unserved.
    // False once a shutdown left connection threads running: what they hold is then never freed (`stopServing`).
    var params = load_params;
    if (comptime split.call_engine_extern) {
        params.use_server_defaults = true;
    } else {
        params.services = params.services.withDefaults(serverServices());
    }
    var drained = true;
    var arch_hooks_installed = false;
    // Uninstalled AFTER `stopServing` and `scheduler.deinit` finish so active connections and the
    // inference thread never observe zeroed arch hooks (and skipped when `!drained`, like `deinit`).
    defer if (drained and arch_hooks_installed) arch_serve.uninstall();
    const adaptive_cfg = @import("adaptive_config.zig");
    const adaptive_rt = try allocator.create(adaptive.Runtime);
    adaptive_rt.config = adaptive_cfg.Config.load(allocator, io, adaptive_cfg.paths, server_state.g_api_key);
    adaptive_cfg.activeProfiles().store(if (adaptive_rt.config.profiles) |*p| p else null, .release);
    var adaptive_started = false;
    defer if (drained) {
        adaptive_cfg.activeProfiles().store(null, .release);
        if (adaptive_started) {
            adaptive.currentPtr().* = null;
            adaptive_rt.parked_exports.deinit(io);
            adaptive_rt.manager.deinit(io);
        }
        adaptive_rt.config.deinit();
        allocator.destroy(adaptive_rt);
    };
    tp_lost_shutdown.store(false, .release);
    const prev_tp_hook = @import("tp.zig").swapOnLostHook(&onTpLost);
    defer @import("tp.zig").setOnLostHook(prev_tp_hook);
    var scheduler = scheduler_mod.Scheduler.init(
        allocator,
        io,
        params,
        runtime_state.shared().max_concurrent,
    ) catch |err| {
        if (listener) |*l| l.deinit(io);
        return err;
    };
    defer if (drained) scheduler.deinit();
    runtime_state.shared().live_scheduler_launch_fn = server_state.liveSchedulerLaunch;
    runtime_state.shared().other_ready_arena_fn = server_state.otherReadyArenaHoldsShared;
    defer runtime_state.shared().other_ready_arena_fn = null;
    runtime_state.shared().off_ledger_resident_bytes_fn = server_state.offLedgerResidentBytes;
    defer runtime_state.shared().off_ledger_resident_bytes_fn = null;
    server_state.global_scheduler = scheduler;
    defer server_state.global_scheduler = null;
    server_state.global_registry = scheduler.registry;
    defer server_state.global_registry = null;
    if (server_state.global_mcp_server) |ms| {
        ms.setServerHooks(.{
            .ctx = scheduler.registry,
            .resolve_fast_model = mcpResolveFastModelHook,
            .fast_model_status = mcpFastModelStatusHook,
            .resolve_loaded_model = mcpResolveLoadedModelHook,
            .board_defaults = mcpBoardDefaultsHook,
        });
    }
    defer if (server_state.global_mcp_server) |ms| ms.clearServerHooks();
    adaptive_rt.initServices(scheduler);
    adaptive.currentPtr().* = adaptive_rt;
    adaptive_started = true;
    scheduler.test_on_cooler = cfg.test_on_cooler;
    scheduler.test_skip_warm = cfg.test_skip_warm;
    responses_api.initGlobalResponseStore(io, allocator);
    defer if (drained) responses_api.deinitGlobalResponseStore();

    // `stopGaugeSampler` closes the gate on exit; a process that serves again (the test binary does) re-arms it here.
    resetGaugeSampler();
    // Registered after the scheduler's deinit defer, so it runs first and the sampler never reads a freed scheduler.
    defer stopGaugeSampler();
    if (instr.current() != null) {
        startGaugeSampler() catch |err| log.err("metrics gauge sampler failed to start: {s}\n", .{@errorName(err)});
        log.info("Prometheus metrics: ENABLED — GET http://{s}:{d}/metrics and /metrics.json\n", .{ host, port });
    }

    var client_thread: ?std.Thread = null;
    defer if (listener) |*l| http_conn.closeEmbeddedListener(io, l, client_thread) else if (client_thread) |t| t.join();
    var accept_thread: ?std.Thread = null;
    var stopped = false;
    defer if (!stopped) {
        drained = stopServing(io, &accept_thread, &listener, &client_thread);
    };
    var post_load_hooks_ready = false;
    // A `--model` boot accepts while its model loads: a request that got the model waits at `boot_gate` for the startup
    // load and post-load hooks; headless boots have no gate, so they accept only after startup load, services, and
    // arch serve hooks are all installed.
    if (boots_model) accept_thread = try startAccepting(allocator, io, &listener, host, load_params.entry.id, scheduler, post_load_hooks_ready);

    try scheduler.awaitStartupLoad();

    arch_serve.install(bills_machine.mlxCacheLimitBytes(metrics.getTotalMemBytes()));
    arch_hooks_installed = true;
    post_load_hooks_ready = true;
    if (!boots_model) accept_thread = try startAccepting(allocator, io, &listener, host, "", scheduler, post_load_hooks_ready);

    // Idle eviction (--idle-evict-secs). Same lifetime shape as the sampler,
    // and never in `Scheduler.deinit` — see `IdleEvictCtx.stop`.
    var idle_evict_thread: ?std.Thread = null;
    var idle_evict_stop = std.atomic.Value(bool).init(false);
    if (scheduler.registry.idle_evict_secs) |secs| {
        idle_evict_thread = try std.Thread.spawn(.{}, idleEvictLoop, .{IdleEvictCtx{
            .scheduler = scheduler,
            .window_ms = @as(i64, secs) * 1000,
            .stop = &idle_evict_stop,
        }});
        log.info("[registry] idle eviction ON — unloading models idle for {d}s\n", .{secs});
    }
    defer if (idle_evict_thread) |t| t.join();
    defer {
        scheduler.registry.mutex.lockUncancelable(scheduler.io);
        idle_evict_stop.store(true, .release);
        scheduler.registry.state_cond.broadcast(scheduler.io);
        scheduler.registry.mutex.unlock(scheduler.io);
    }

    // Plan 05: the hot prefix cache lives on the LoadedModel
    // (entry.prefix_cache) and is set up by `loadModelOnInferenceThread`
    // using the per-LoadParams capacity + byte budget. Surface a friendly
    // log line so users see whether the cache engaged.
    if (scheduler.hotPrefixCache() != null) {
        if (!config.prefix_cache.isRamActive() and bills_policy.diskTierOn(config)) {
            log.info("Prefix cache: SSD ONLY (RAM retention off)\n", .{});
        } else if (bills_policy.resolvedPrefixCacheMemFor(config) > 0) {
            const cap_mb = @as(f64, @floatFromInt(bills_policy.resolvedPrefixCacheMemFor(config))) / (1024.0 * 1024.0);
            log.info("Hot prefix cache: ENABLED (mem-cap={d:.1} MB, {d} conversations = max_concurrent)\n", .{ cap_mb, config.max_concurrent });
        } else {
            log.info("Hot prefix cache: ENABLED (mem-cap=unlimited, {d} conversations = max_concurrent)\n", .{config.max_concurrent});
        }
    } else if (boots_model) {
        var line_buf: [192]u8 = undefined;
        log.info("{s}\n", .{bills_policy.hotCacheDisabledLine(&line_buf, bills_policy.ramTierOn(config), bills_policy.diskTierOn(config), config.full_attention_interval > 0)});
    }

    // `--max-concurrent N` is honored when the model can ride the batched
    // decode kernel (pure-attention, no SSM/MoE/encoder). Hybrid / MoE /
    // encoder architectures clamp to 1 — they need single-slot serial
    // because the batched kernel doesn't model their state. DSV4 is
    // honored (per-slot LatentKVCache landed in Plan 04 Section 4
    // Phase A+B; Section B fix 2026-05-13 excludes DSV4 from
    // `Scheduler.batchable` so two DSV4 slots fall through to per-slot
    // `runSingleDecodeTick` — sequential through the inference thread,
    // safe).
    // `--max-concurrent` sizes the submit queue; requests decode together at
    // any value. Whether they share ONE forward is the model's answer, printed
    // at every value so a default boot does not read as "one at a time".
    const startup_entry = scheduler.registry.resolveEntry("") catch null;
    const verdict = if (startup_entry) |e| request_admission.batchVerdictFor(e) else request_admission.batchVerdictOf(config, false);
    load_settings.logConcurrency(config);
    log.info("Concurrency: max_concurrent={d} ({s}), {s} (arch: {s})\n", .{ config.max_concurrent, load_settings.concurrencySourceText(config.max_concurrent_source), request_admission.concurrencyClause(verdict), config.model_type });
    // Installed only now: until the load ends, a signal's default action ends the process mid-load.
    const sigact = std.posix.Sigaction{
        .handler = .{ .handler = signalHandler },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    if (!cfg.hosted) {
        std.posix.sigaction(std.posix.SIG.INT, &sigact, null);
        std.posix.sigaction(std.posix.SIG.TERM, &sigact, null);
    }

    client_thread = if (runtime_state.shared().server_config.on_ready) |ready| try ready(server_state.listen_port) else null;

    // Freeze the auto-context NOW, at startup, while the model is freshly
    // loaded and nothing else has taken RAM. Clients read this number once
    // (pi/opencode bake it into a config file) and budget against it for the
    // whole session, so it must not drift with system load. `--ctx-size` wins.
    const pinned = bills.pinAutoContext(config);
    bills_refusal.warnUserWireLimit();
    if (bills_policy.manualContext(config) > 0) {
        const ctx = model_settings.contextPick(runtime_state.shared().server_config.max_context_size, config.overrides.ctx);
        log.info("Context size: {d} tokens ({s})\n", .{ ctx.value, settings_resolve.sourceLabel(ctx.source, "--ctx-size") });
    } else {
        const memory_ctx = bills_mlx.computeMemoryContext(config);
        const memory_allows = bills_policy.safeAutoContext(memory_ctx);
        const rope_ctx = config.contextCap();
        if (config.defaultContext() > 0 and pinned == config.defaultContext()) {
            log.info("Context size: {d} tokens (auto: the model's default; memory would allow {d}) [pinned]\n", .{ pinned, memory_ctx });
        } else if (rope_ctx > 0 and pinned >= rope_ctx) {
            // The checkpoint's own maximum binds; memory had room to spare.
            log.info("Context size: {d} tokens (auto: the model's maximum; memory would allow {d}) [pinned]\n", .{ pinned, memory_allows });
        } else {
            log.info("Context size: {d} tokens (auto: {d}% of the {d}-token memory ceiling, reserving headroom) [pinned]\n", .{ pinned, bills_policy.auto_ctx_safety_pct, memory_ctx });
        }
    }

    if (runtime_state.shared().server_config.request_timeout_sec > 0) {
        log.info("Request timeout: {d}s\n", .{runtime_state.shared().server_config.request_timeout_sec});
    }
    const model_ctx = config.contextCap();
    if (model_ctx > 0) {
        log.info("Model context length: {d} tokens\n", .{model_ctx});
    }
    var default_max_tokens_buf: [request_parse.MAX_TOKENS_DESC_LEN]u8 = undefined;
    log.info("default max_tokens for omitted requests: {s}\n", .{request_policy.describeMaxTokens(&default_max_tokens_buf, request_policy.filledMaxTokens(config), request_policy.maxTokensOrigin(null, request_policy.launchMaxTokensDefault(), config.defaultMaxTokens()))});
    if (arch_flags.mtpOffLine(config)) |line| {
        log.info("{s}\n", .{line});
    } else if (config.expert_streaming and !config.stream_mtp_head) {
        log.info("MTP: off under expert streaming (--mtp keeps the head resident)\n", .{});
    } else if (runtime_state.shared().server_config.default_force_mtp) {
        log.info("MTP: forced ON for MoE targets (--mtp; default for new requests)\n", .{});
    }
    const launch_use = arch_flags.LaunchFlagUse{ .qwen_gdn_16 = !model_mod.shared().qwen_gdn_f32, .mtp_head_kv_quant = trunk.Trunk.mtpHeadKvQuantFlag().* };
    var boot_lines: [arch_flags.max_options]?[]const u8 = undefined;
    for (arch_flags.bootLines(config, launch_use, &boot_lines)) |line| if (line) |l| log.info("{s}\n", .{l});
    if (generate_mod.shared().max_mtp_ctx != 0) {
        log.info("MTP context ceiling: {d} tokens (--max-mtp-ctx; requests past it decode serially)\n", .{generate_mod.shared().max_mtp_ctx});
    }
    if (listener != null) {
        if (server_state.g_api_key != null) {
            log.info("API key auth: ENABLED for non-loopback requests (localhost is trusted; /health and the chat page stay open)\n", .{});
        }
        if (server_state.g_admin_key != null) {
            log.info("Admin key auth: ENABLED for non-loopback admin routes (localhost is trusted; inference stays open unless --api-key is also set)\n", .{});
        }
        log.info("  GET  /, /chat (chat page)\n", .{});
        log.info("  GET  /health\n", .{});
        log.info("  GET  /props\n", .{});
        log.info("  GET  /v1/models\n", .{});
        log.info("  POST /v1/chat/completions\n", .{});
        log.info("  POST /v1/completions\n", .{});
        log.info("  POST /v1/messages (Anthropic)\n", .{});
        log.info("  POST /v1/messages/count_tokens (Anthropic)\n", .{});
        log.info("  POST /v1/responses (OpenAI Responses)\n", .{});
        log.info("  POST /v1/responses/compact\n", .{});
        log.info("  GET  /v1/responses/{{id}}\n", .{});
        log.info("  DEL  /v1/responses/{{id}}\n", .{});
        log.info("  POST /v1beta/models/{{model}}:generateContent | :streamGenerateContent | :countTokens (Gemini)\n", .{});
        log.info("  POST /tokenize\n", .{});
        log.info("  POST /detokenize\n\n", .{});
        var chat_url_buf: [96]u8 = undefined;
        log.info("chat in your browser: {s}chat\n\n", .{http.chatPageUrl(&chat_url_buf, host, server_state.listen_port)});
    }

    // Print system metrics once at startup
    const rss = metrics.getAppRssMb();
    if (rss >= 1024) {
        log.info("RSS: {d}.{d}G  Mem: {d}%  CPU: {d}%  GPU: {d}%\n", .{
            rss / 1024,             (rss % 1024) * 10 / 1024,
            metrics.getSysMemPct(), metrics.getCpuPct(),
            metrics.getGpuPct(),
        });
    } else {
        log.info("RSS: {d}M  Mem: {d}%  CPU: {d}%  GPU: {d}%\n", .{
            rss, metrics.getSysMemPct(), metrics.getCpuPct(), metrics.getGpuPct(),
        });
    }

    scheduler.releaseStartupPin();
    boot_gate.process.open(io);

    if (cfg.embedded_client) |start| client_thread = try start();

    if (accept_thread) |t| {
        t.join();
        accept_thread = null;
    } else acceptLoop(allocator, io, null);
    stopped = true;
    drained = stopServing(io, &accept_thread, &listener, &client_thread);
    @import("tp.zig").setOnLostHook(prev_tp_hook);
    if (!drained) return error.ConnectionsOutliveShutdown;
    if (tp_lost_shutdown.load(.acquire)) {
        log.err("\nShutting down due to tensor-parallel link loss...\n", .{});
        return error.TpLost;
    }

    log.info("\nShutting down gracefully...\n", .{});
}

/// Whether request services and post-load serve hooks were ready when the accept thread was spawned (a test reads it).
pub var accept_spawned_with_hooks: bool = false;

fn requestHooksReady(scheduler: *const scheduler_mod.Scheduler, post_load_hooks_ready: bool) bool {
    const admission = scheduler.services.admission;
    return post_load_hooks_ready and
        scheduler.startup.started.load(.acquire) and
        arch_serve.isInstalled() and
        admission.fits != null and
        admission.numbers != null and
        admission.request_chunk != null and
        scheduler.services.vision.encode_available != null and
        scheduler.services.storage.load_serving_bill != null and
        scheduler.services.shutdown_flag != null;
}

/// Logs the listening line and starts the accept thread; null for a boot without a listener. `loading_id` is the launch
/// model still loading ("" for a headless boot).
fn startAccepting(allocator: std.mem.Allocator, io: std.Io, listener: *?std.Io.net.Server, host: []const u8, loading_id: []const u8, scheduler: *const scheduler_mod.Scheduler, post_load_hooks_ready: bool) !?std.Thread {
    if (listener.* == null) return null;
    log.info("\nServer listening on http://{s}:{d}\n", .{ host, server_state.listen_port });
    if (loading_id.len > 0) log.info("  {s} is loading: the page, /health, /v1/models, /props, /v1/settings and the metrics answer now; generation waits for the model\n", .{loading_id});
    if (comptime @import("builtin").is_test) accept_spawned_with_hooks = requestHooksReady(scheduler, post_load_hooks_ready);
    return try std.Thread.spawn(.{}, acceptLoop, .{ allocator, io, &listener.*.? });
}

var accept_entered_for_test: std.atomic.Value(bool) = .init(false);

/// Accepts until shutdown, one detached thread per connection. With no listener (an embedded client) it only
/// watches the shutdown flag: poll ignores a negative fd and sleeps out the timeout.
fn acceptLoop(allocator: std.mem.Allocator, io: std.Io, listener: ?*std.Io.net.Server) void {
    const wake_fd = server_state.ensureShutdownWake();
    var poll_fds = [_]std.posix.pollfd{
        .{
            .fd = if (listener) |l| l.socket.handle else -1,
            .events = std.posix.POLL.IN,
            .revents = 0,
        },
        .{
            .fd = wake_fd,
            .events = std.posix.POLL.IN,
            .revents = 0,
        },
    };
    const nfds: usize = if (wake_fd >= 0) 2 else 1;
    // Out of descriptors, every accept fails alike: the census is logged once, until an accept succeeds again, and the
    // loop pauses between tries.
    var fd_quota_logged = false;

    const sweep_rdma = if (adaptive.currentPtr().*) |rt| rt.controller.cache_rdma else false;
    const poll_timeout: i32 = if (wake_fd >= 0 and !sweep_rdma) -1 else 1000;
    while (!runtime_state.shared().shutdown_requested.load(.acquire)) {
        if (comptime @import("builtin").is_test) accept_entered_for_test.store(true, .release);
        // Block indefinitely when the shutdown self-pipe is active; fall back to 1 s poll only without it.
        const poll_result = std.posix.poll(poll_fds[0..nfds], poll_timeout) catch |err| {
            if (runtime_state.shared().shutdown_requested.load(.acquire)) break;
            log.err("poll error: {}\n", .{err});
            continue;
        };
        if (sweep_rdma) _ = adaptive.currentPtr().*.?.manager.sweepExpired(io);
        if (poll_result == 0) continue; // timeout, re-check shutdown flag
        if (runtime_state.shared().shutdown_requested.load(.acquire)) break;
        if (nfds == 2 and poll_fds[1].revents != 0) server_state.drainShutdownWakeIfNotRequested();
        if (listener == null or poll_fds[0].revents == 0) continue;

        const accepted_stream = listener.?.accept(io) catch |err| {
            if (runtime_state.shared().shutdown_requested.load(.acquire)) break;
            const pause_ms = fd_limits.acceptPauseMs(err);
            if (pause_ms == 0) {
                log.err("accept error: {}\n", .{err});
                continue;
            }
            if (!fd_quota_logged) {
                fd_quota_logged = true;
                logFdQuota(allocator, err);
            }
            std.Io.sleep(io, .fromMilliseconds(pause_ms), .awake) catch {};
            continue;
        };
        fd_quota_logged = false;

        // When the scheduler is engaged AND the model is pure-attention,
        // Spawn a per-connection thread so HTTP I/O for one request can
        // overlap with another request's generation. mlx ops (forward
        // passes, eval, etc.) live exclusively on the scheduler's inference
        // thread, so the connection thread NEVER touches `xfm.s` directly —
        // it parses HTTP, encodes the prompt, calls `scheduler.submit`,
        // reads tokens via `slot.waitNext`, and writes the response.
        spawnConnection(allocator, io, accepted_stream);
    }
}

/// Concurrent HTTP connection thread cap. Scales above `DEFAULT_MAX_CONN_THREADS`
/// when `queue_cap` is configured higher so valid load never starves health/UI sockets.
pub fn maxConnThreads() u32 {
    if (comptime @import("builtin").is_test) {
        if (max_conn_threads_for_test) |cap| return cap;
    }
    const queue_cap: u32 = if (server_state.global_scheduler) |sch| sch.queue_cap else 0;
    return @max(DEFAULT_MAX_CONN_THREADS, queue_cap +| 64);
}

fn tryAcquireConnThreadSlot(cap: u32) bool {
    var cur = active_conn_threads.load(.acquire);
    while (cur < cap) {
        if (active_conn_threads.cmpxchgWeak(cur, cur + 1, .acq_rel, .acquire)) |actual| {
            cur = actual;
        } else return true;
    }
    return false;
}

fn releaseConnThreadSlot(io: std.Io) void {
    if (active_conn_threads.fetchSub(1, .acq_rel) == 1) {
        conn_drain_mu.lockUncancelable(io);
        conn_drain_cond.broadcast(io);
        conn_drain_mu.unlock(io);
    }
}

/// Non-blocking 503 response written directly on the accept thread when the connection cap is full.
fn rejectOverloadedConnection(io: std.Io, accepted_stream: std.Io.net.Stream) void {
    defer accepted_stream.close(io);
    const fd = accepted_stream.socket.handle;
    if (comptime @import("builtin").os.tag.isDarwin()) {
        const on: c_int = 1;
        _ = std.posix.system.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.NOSIGPIPE, @ptrCast(&on), @sizeOf(c_int));
    }
    var fba_buf: [512]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&fba_buf);
    const env = http.ErrorEnvelope.of(
        "503 Service Unavailable",
        .{ .openai = "server_error", .anthropic = "overloaded_error" },
        "Server is busy: too many concurrent connections",
        503,
    );
    const body = env.body(fba.allocator(), .openai) catch return;
    var resp_buf: [768]u8 = undefined;
    const resp = std.fmt.bufPrint(
        &resp_buf,
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nRetry-After: 1\r\nConnection: close\r\n\r\n{s}",
        .{ body.len, body },
    ) catch return;
    var sent: usize = 0;
    while (sent < resp.len) {
        const iov = [_]std.posix.iovec_const{.{ .base = resp[sent..].ptr, .len = resp.len - sent }};
        const msg: std.posix.msghdr_const = .{ .name = null, .namelen = 0, .iov = &iov, .iovlen = 1, .control = null, .controllen = 0, .flags = 0 };
        const rc = std.posix.system.sendmsg(fd, &msg, std.posix.MSG.DONTWAIT | std.posix.MSG.NOSIGNAL);
        switch (std.posix.errno(rc)) {
            .SUCCESS => {
                if (rc <= 0) break;
                sent += @intCast(rc);
            },
            .INTR => continue,
            else => break,
        }
    }
}

/// Serves `accepted_stream` on a detached thread of its own; rejects with 503 when the
/// concurrent connection cap is reached, or closes it on allocation/spawn failure.
pub fn spawnConnection(allocator: std.mem.Allocator, io: std.Io, accepted_stream: std.Io.net.Stream) void {
    // Count the thread before spawning so the shutdown drain can't miss a
    // thread that's about to start and excess connections never spawn unbounded threads.
    const cap = maxConnThreads();
    if (!tryAcquireConnThreadSlot(cap)) {
        log.warn("[http] connection cap reached ({d}): rejecting incoming connection with 503\n", .{cap});
        rejectOverloadedConnection(io, accepted_stream);
        return;
    }
    const args = allocator.create(http_conn.ConnThreadArgs) catch |err| {
        log.err("conn thread args alloc failed: {}\n", .{err});
        releaseConnThreadSlot(io);
        accepted_stream.close(io);
        return;
    };
    args.* = .{
        .allocator = allocator,
        .accepted_stream = accepted_stream,
        .io = io,
    };
    const conn_thread = std.Thread.spawn(.{}, handleConnectionThread, .{args}) catch |err| {
        log.err("spawn conn thread failed: {}\n", .{err});
        releaseConnThreadSlot(io);
        accepted_stream.close(io);
        allocator.destroy(args);
        return;
    };
    // Detach: a joinable handle dropped per request leaks a stack region; no spawn site may discard its handle.
    conn_thread.detach();
}

/// The connection threads not yet returned.
pub fn activeConnections() u32 {
    return active_conn_threads.load(.acquire);
}

fn logFdQuota(allocator: std.mem.Allocator, err: anyerror) void {
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    var line_buf: [std.fs.max_path_bytes + 256]u8 = undefined;
    const c = fd_limits.takeCensus(allocator, &dir_buf) catch |e| return log.err("accept error: {s} (no census: {s})\n", .{ @errorName(err), @errorName(e) });
    log.err("{s}\n", .{fd_limits.quotaLine(&line_buf, err, c)});
}

/// How long a shutdown waits for its connection threads. Past `beginShutdown` a read ends at the shutdown
/// (`Conn.awaitReadable`) and a send at its limit: no new work is taken, and what a thread waited on is cancelled or failed.
const CONN_DRAIN_MS: u64 = 35_000;

/// Shutdown ordering (prevents a SIGSEGV in Scheduler.complete): stop the accept
/// loop, begin the scheduler's shutdown (`beginShutdown`: new work refused, every
/// in-flight slot cancelled, queued loads and encodes failed), then WAIT for all
/// connection threads to finish — `serve` runs `scheduler.deinit` on return, which
/// frees the slots, the models and the stores those threads hold. The inference
/// thread is still alive here (deinit joins it later), so cancelled slots settle
/// promptly. The detached threads of `downloads.zig` are not connection threads: the one that registers a finished
/// pack and the catalog refresh read the registry, so the wait covers them too (`downloads.registryBusy`).
/// False when a thread is still alive past the bound: it would read what
/// the teardown frees, so `serve` skips that teardown and returns
/// `error.ConnectionsOutliveShutdown`, and its caller must free nothing it passed in.
/// Idempotent; also the cleanup of a boot whose load failed with the listener up.
fn stopServing(io: std.Io, accept_thread: *?std.Thread, listener: *?std.Io.net.Server, client_thread: *?std.Thread) bool {
    // A request parked at the boot gate holds the drain below: a boot that stops before its gate opened fails it first.
    if (!boot_gate.process.opened.isSet()) boot_gate.process.fail(io);
    requestShutdown();
    downloads.stop();
    loop_download.stop();
    if (server_state.global_mcp_server) |ms| ms.cancelAllWaits();
    if (accept_thread.*) |t| {
        t.join();
        accept_thread.* = null;
    }
    if (adaptive.currentPtr().*) |rt| {
        const snap = rt.controller.snapshot();
        if (snap.state == .forming or snap.role == .follower) {
            if (comptime split.call_engine_extern) {
                engine_call.tpCancelLink();
            } else {
                @import("module_root").engine_backend.tp.cancelLink();
            }
        }
    }
    if (@import("tp.zig").isFollower()) @import("tp.zig").cancelLink();
    if (server_state.global_scheduler) |sch| sch.beginShutdown();
    // The embedded client may still send after the shutdown: it ends before the drain counts the connections.
    if (listener.*) |*l| {
        http_conn.closeEmbeddedListener(io, l, client_thread.*);
        listener.* = null;
        client_thread.* = null;
    } else if (client_thread.*) |t| {
        t.join();
        client_thread.* = null;
    }
    const drain_start_ms = io_util.nowMsMonotonic(io);
    conn_drain_mu.lockUncancelable(io);
    var remaining = active_conn_threads.load(.acquire);
    var downloads_busy = downloads.registryBusy() or loop_download.registryBusy();
    while (remaining > 0 or downloads_busy) {
        const elapsed = io_util.nowMsMonotonic(io) - drain_start_ms;
        if (elapsed >= CONN_DRAIN_MS) break;
        const step_ms: i64 = @min(@as(i64, @intCast(CONN_DRAIN_MS)) - elapsed, 20);
        conn_drain_cond.waitTimeout(io, &conn_drain_mu, .{ .duration = .{ .raw = .fromMilliseconds(step_ms), .clock = .awake } }) catch {};
        remaining = active_conn_threads.load(.acquire);
        downloads_busy = downloads.registryBusy() or loop_download.registryBusy();
    }
    conn_drain_mu.unlock(io);
    if (comptime @import("builtin").is_test) if (after_drain_loop_for_test) |f| f();
    const waited_ms: u64 = @intCast(@max(0, io_util.nowMsMonotonic(io) - drain_start_ms));
    if (remaining > 0 or downloads_busy) {
        var held_buf: [512]u8 = undefined;
        const held = if (server_state.global_scheduler) |sch| sch.stillHeld(&held_buf) else "nothing the scheduler knows";
        log.warn("shutdown: {d} connection thread(s) and {s} still active after {d}ms, holding {s}: ending without the teardown that would free it\n", .{ remaining, if (downloads_busy) "a downloads thread reading the registry" else "no downloads thread", waited_ms, held });
        if (comptime @import("builtin").is_test) std.debug.print("shutdown: {d} connection thread(s) and {s} still active after {d}ms, holding {s}\n", .{ remaining, if (downloads_busy) "a downloads thread reading the registry" else "no downloads thread", waited_ms, held });
        return false;
    }
    return true;
}

fn findReadyModelLocked(reg: *ModelRegistry, requested: ?[]const u8) struct { entry: ?*LoadedModel, any_ready: bool } {
    var any_ready = false;
    if (requested) |req_id| {
        if (reg.entries.get(req_id)) |e| {
            if (e.state == .ready) return .{ .entry = e, .any_ready = true };
        }
        var it = reg.entries.valueIterator();
        while (it.next()) |ep| {
            if (ep.*.state == .ready) {
                any_ready = true;
                break;
            }
        }
        return .{ .entry = null, .any_ready = any_ready };
    }
    if (reg.default_id.len > 0) {
        if (reg.entries.get(reg.default_id)) |e| {
            if (e.state == .ready) return .{ .entry = e, .any_ready = true };
        }
    }
    var best: ?*LoadedModel = null;
    var it = reg.entries.valueIterator();
    while (it.next()) |ep| {
        const e = ep.*;
        if (e.state != .ready) continue;
        any_ready = true;
        if (best == null or e.last_used_ns > best.?.last_used_ns) best = e;
    }
    return .{ .entry = best, .any_ready = any_ready };
}

fn mcpResolveFastModelHook(raw_ctx: ?*anyopaque, primary_model: []const u8, out_buf: []u8) ?[]const u8 {
    const reg: *ModelRegistry = @ptrCast(@alignCast(raw_ctx orelse return null));
    var cfg_buf: [flag_value.MAX_FAST_MODEL_BYTES]u8 = undefined;
    const configured = server_state.configuredFastModel(reg.io, &cfg_buf);
    const res = reg.resolveFastModel(configured, primary_model);
    const active = res.active orelse return null;
    if (active.len == 0 or active.len > out_buf.len) return null;
    @memcpy(out_buf[0..active.len], active);
    return out_buf[0..active.len];
}

fn mcpFastModelStatusHook(raw_ctx: ?*anyopaque, cfg_buf: []u8, active_buf: []u8) fast_model.FastModelResolution {
    const reg: *ModelRegistry = @ptrCast(@alignCast(raw_ctx orelse return .{
        .configured = null,
        .active = null,
        .mode = .default_primary,
    }));
    var raw_cfg_buf: [flag_value.MAX_FAST_MODEL_BYTES]u8 = undefined;
    const configured = server_state.configuredFastModel(reg.io, &raw_cfg_buf);
    var primary_buf: [256]u8 = undefined;
    const primary_id: ?[]const u8 = blk: {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const found = findReadyModelLocked(reg, null);
        const e = found.entry orelse break :blk null;
        if (e.id.len > primary_buf.len) break :blk null;
        @memcpy(primary_buf[0..e.id.len], e.id);
        break :blk primary_buf[0..e.id.len];
    };
    const res = reg.resolveFastModelWithProbe(configured, primary_id, .{ .log_fallback = false });
    const cfg_copy: ?[]const u8 = if (res.configured) |c| blk: {
        if (c.len > cfg_buf.len) break :blk null;
        @memcpy(cfg_buf[0..c.len], c);
        break :blk cfg_buf[0..c.len];
    } else null;
    const active_copy: ?[]const u8 = if (res.active) |a| blk: {
        if (a.len > active_buf.len) break :blk null;
        @memcpy(active_buf[0..a.len], a);
        break :blk active_buf[0..a.len];
    } else null;
    return .{ .configured = cfg_copy, .active = active_copy, .mode = res.mode };
}

fn mcpResolveLoadedModelHook(raw_ctx: ?*anyopaque, requested: ?[]const u8, out_id_buf: []u8) mcp_http_server.LoadedModelQuery {
    const reg: *ModelRegistry = @ptrCast(@alignCast(raw_ctx orelse return .no_model_loaded));
    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    const found = findReadyModelLocked(reg, requested);
    const e = found.entry orelse return if (requested != null) .model_not_loaded else .no_model_loaded;
    if (e.id.len == 0 or e.id.len > out_id_buf.len) return .model_not_loaded;
    @memcpy(out_id_buf[0..e.id.len], e.id);
    const max_ctx: ?u64 = if (e.config) |cfg| blk: {
        const raw_len: u64 = @intCast(bills_mlx.getEffectiveContextLength(cfg));
        const capped = if (cfg.max_kv_tokens > 0)
            (if (raw_len > 0) @min(raw_len, cfg.max_kv_tokens) else cfg.max_kv_tokens)
        else
            raw_len;
        break :blk if (capped > 0) capped else null;
    } else null;
    return .{ .ok = .{ .id = out_id_buf[0..e.id.len], .max_context_tokens = max_ctx } };
}

fn mcpBoardDefaultsHook(_: ?*anyopaque) mcp_http_server.BoardSpawnDefaults {
    const raw_access = server_state.boardDefaultAccess();
    return .{
        .compact_threshold_pct = server_state.boardDefaultCompactPct(),
        .max_turns = server_state.boardDefaultMaxTurns(),
        .access_mode = if (raw_access == .full_access) mcp_worker_types.AccessMode.full_access else mcp_worker_types.AccessMode.read_only,
    };
}

fn handleConnectionThread(args: *http_conn.ConnThreadArgs) void {
    const conn_io = args.io;
    // Decrement LAST (declared first → runs after every other defer), so the
    // shutdown drain in `serve` only sees this thread leave once it has fully
    // returned from `complete()` and closed its socket.
    defer {
        if (active_conn_threads.fetchSub(1, .acq_rel) == 1) {
            conn_drain_mu.lockUncancelable(conn_io);
            conn_drain_cond.broadcast(conn_io);
            conn_drain_mu.unlock(conn_io);
        }
    }
    var conn: http_conn.Conn = undefined;
    http_conn.Conn.init(&conn, args.accepted_stream, args.io);
    defer conn.close();
    handleConnection(args.allocator, &conn) catch |err| {
        switch (err) {
            error.WriteFailed, error.ReadFailed => {
                // error.WriteFailed/ReadFailed collapses BrokenPipe + ConnectionResetByPeer
                // + other low-level errors. Surface the actual cause from write_state.err /
                // read_state.err so debug logs distinguish "client hung up" from real bugs.
                if (err == error.WriteFailed) {
                    if (conn.write_state.err) |we| {
                        log.debug("  -> client disconnected (write: {s})\n", .{@errorName(we)});
                    } else {
                        log.debug("  -> client disconnected (write)\n", .{});
                    }
                } else {
                    if (conn.read_state.err) |re| {
                        log.debug("  -> client disconnected (read: {s})\n", .{@errorName(re)});
                    } else {
                        log.debug("  -> client disconnected (read)\n", .{});
                    }
                }
            },
            else => log.err("  -> error: {}\n", .{err}),
        }
    };
    args.allocator.destroy(args);
}

const transfer = @import("cache_transfer.zig");
const rdma = @import("cache_rdma.zig");

fn sendTransfer(a: std.mem.Allocator, stream: *http_conn.Conn, res: transfer.Response) !void {
    defer res.deinit(a);
    var headers: [160]u8 = undefined;
    try http_conn.sendResponseQuietWithHeaders(stream, internal.statusLine(res.status), res.content_type, res.body, try res.extraHeaders(&headers));
}

fn handleTransfer(a: std.mem.Allocator, stream: *http_conn.Conn, head: http_conn.RequestHead, path: []const u8) !void {
    const rt = adaptive.currentPtr().* orelse return sendTransfer(a, stream, try transfer.failure(a, error.TransferDisabled));
    const svc = adaptive.service(rt);
    if (svc.key == null) return sendTransfer(a, stream, try transfer.failure(a, error.TransferDisabled));
    const auth_ok = if (head.parsed) |p|
        !p.authorization_multi and svc.authorizedHeader(p.authorization)
    else blk: {
        var auth_fields = http_head.fields(head.head(), "Authorization");
        const auth = auth_fields.next();
        break :blk auth_fields.next() == null and svc.authorizedHeader(auth);
    };
    if (!auth_ok)
        return sendTransfer(a, stream, try transfer.failure(a, error.Unauthorized));
    var req = transfer.Request.fromHead(head.head(), "") catch return sendTransfer(a, stream, try transfer.failure(a, error.BadRequest));
    const importing = std.mem.eql(u8, path, "/v1/cache/import");
    const exporting = std.mem.eql(u8, path, "/v1/cache/export");
    if (!importing and !exporting and !std.mem.startsWith(u8, path, rdma.prefix))
        return sendTransfer(a, stream, try transfer.failure(a, error.NotFound));
    const moving = importing or exporting or std.mem.eql(u8, path, rdma.prefix ++ "offer") or std.mem.eql(u8, path, rdma.prefix ++ "accept") or std.mem.eql(u8, path, rdma.prefix ++ "pull");
    if (moving and !rt.controller.enter()) return sendTransfer(a, stream, try transfer.failure(a, error.Draining));
    defer if (moving) rt.controller.leave();
    if (moving and rt.distributed.load(.acquire)) return sendTransfer(a, stream, try transfer.failure(a, error.Unavailable));
    var limit: usize = 64 * 1024;
    var lease: transfer.Lease = .{};
    defer lease.release();
    if (importing) {
        if (!std.mem.eql(u8, req.method, "POST")) return sendTransfer(a, stream, try transfer.failure(a, error.MethodNotAllowed));
        const session = req.session_key orelse return sendTransfer(a, stream, try transfer.failure(a, error.BadRequest));
        if (session.len == 0 or req.deadline_ms == 0) return sendTransfer(a, stream, try transfer.failure(a, error.BadRequest));
        const frame = (if (head.parsed) |p| p.framing() else http_head.framing(head.head())) catch return sendTransfer(a, stream, try transfer.failure(a, error.BadRequest));
        limit = switch (frame) {
            .length => |n| n,
            .chunked => return http_conn.sendResponse(stream, "411 Length Required", "application/json", "{}"),
        };
        svc.admit(@max(req.import_peak orelse 0, limit)) catch |err| return sendTransfer(a, stream, try transfer.failure(a, err));
        lease = svc.reserve(@max(head.total_read, head.header_end +| limit)) catch |err| return sendTransfer(a, stream, try transfer.failure(a, err));
        req.reserved_bytes = lease.bytes;
    }
    const raw = switch (try http_conn.readBodyWithinLimit(a, stream, head, http_conn.REQUEST_READ_LIMIT_MS, head.header_end +| limit)) {
        .request => |r| r,
        else => return,
    };
    defer a.free(raw.buf);
    req.body = raw.buf[raw.header_end..raw.end];
    const res = if (importing) try svc.handleHttpImport(a, req) else if (exporting) try svc.handleHttpExport(a, req) else try rdma.handleRequest(&rt.manager, &svc, rt.scheduler.io, a, req);
    try sendTransfer(a, stream, res);
}

fn handleInternal(a: std.mem.Allocator, stream: *http_conn.Conn, head: http_conn.RequestHead, method: []const u8, path: []const u8) !void {
    const rt = adaptive.currentPtr().* orelse return http_conn.sendResponse(stream, "404 Not Found", "application/json", "{}");
    const key = rt.controller.key orelse return http_conn.sendResponse(stream, "404 Not Found", "application/json", "{}");
    const auth: ?[]const u8 = if (head.parsed) |p| blk: {
        if (p.authorization_multi or !internal.authorized(key, p.authorization)) return http_conn.sendUnauthorized(a, stream);
        break :blk p.authorization;
    } else blk: {
        var fields = http_head.fields(head.head(), "Authorization");
        const v = fields.next();
        if (fields.next() != null or !internal.authorized(key, v)) return http_conn.sendUnauthorized(a, stream);
        break :blk v;
    };
    const raw = switch (try http_conn.readBodyWithinLimit(a, stream, head, http_conn.REQUEST_READ_LIMIT_MS, head.header_end + internal.max_body)) {
        .request => |r| r,
        else => return,
    };
    defer a.free(raw.buf);
    var buf: [internal.response_bytes]u8 = undefined;
    const res = rt.controller.handle(.{ .method = method, .path = path, .authorization = auth, .body = raw.buf[raw.header_end..raw.end] }, &buf);
    try http_conn.sendResponse(stream, internal.statusLine(res.status), "application/json", res.body);
}

pub fn handleConnection(
    allocator: std.mem.Allocator,
    stream: *http_conn.Conn,
) !void {
    // Phase 1: read and validate the request line + headers into a bounded stack buffer
    // BEFORE allocating or reading any request body, so CORS preflight and API-key
    // authentication reject unauthorized requests immediately without buffering a body.
    var hdr_buf: [http_conn.MAX_HEAD_BYTES]u8 = undefined;
    const req_head = switch (try http_conn.readHeadWithin(allocator, stream, &hdr_buf, http_conn.REQUEST_READ_LIMIT_MS)) {
        .head => |h| h,
        // Answered already, or dropped: nothing to route.
        else => return,
    };
    // The reader validated and parsed the request line + known headers in one pass (`http_head.parse`).
    const parsed_head = req_head.parsed.?;
    const line = parsed_head.request_line;
    const wire_method = line.method;
    // HEAD is the GET without its body.
    const is_head = std.mem.eql(u8, wire_method, "HEAD");
    const method = if (is_head) "GET" else wire_method;
    stream.head_only = is_head;
    const raw_path = line.target;
    // Strip query string for route matching (e.g. /v1/messages?beta=true -> /v1/messages)
    const path = if (std.mem.indexOf(u8, raw_path, "?")) |qpos| raw_path[0..qpos] else raw_path;

    const route = http_routes.find(path);
    stream.cors_restricted = http_routes.restrictsCorsPath(path);
    const is_options = std.mem.eql(u8, method, "OPTIONS");
    const is_get = std.mem.eql(u8, method, "GET");
    const is_post = std.mem.eql(u8, method, "POST");

    // Handle CORS preflight cleanly ahead of auth/body/route dispatch: returns an empty 204
    // (omitting wildcard CORS headers on restricted routes) and NEVER executes any handler
    // or buffers a request body.
    if (is_options) {
        log.debug("OPTIONS {s} -> 204\n", .{path});
        try http_conn.sendResponse(stream, "204 No Content", "text/plain", "");
        return;
    }

    // ── API-key auth gate (runs BEFORE allocating or reading the request body).
    //    When --api-key is set, every NON-LOOPBACK request requires the key (the
    //    OpenAI/Anthropic/Gemini APIs AND the metrics feed) — EXCEPT `/health`, CORS
    //    preflight and the chat page (it holds no data and asks for the key itself),
    //    which load balancers and browsers must reach unauthenticated. Loopback is
    //    trusted (the local app connects via 127.0.0.1), so it's exempt unless
    //    `--api-key-strict` is set. Exempt GET/HEAD routes are only exempt when they
    //    declare no body (absent Content-Length or Content-Length: 0) so an
    //    unauthenticated caller cannot smuggle a multi-MB/chunked body past the gate.
    //    On failure, return 401 and let the connection close immediately without
    //    allocating or draining any declared body.
    if (std.mem.startsWith(u8, path, "/v1/cache/")) return handleTransfer(allocator, stream, req_head, path);
    if (internal.isInternalPath(path)) {
        try handleInternal(allocator, stream, req_head, wire_method, path);
        return;
    }
    const exempt_get_no_body = is_get and route != null and route.?.auth_exempt_get and switch (parsed_head.framing() catch .chunked) {
        .length => |n| n == 0,
        .chunked => false,
    };
    const is_admin = if (route) |r| r.isAdmin(method) else false;
    if (!http_conn.requestAuthorizedParsed(
        server_state.g_api_key,
        server_state.g_admin_key,
        server_state.g_api_key_strict,
        http_conn.peerIsLoopback(stream),
        exempt_get_no_body,
        is_admin,
        parsed_head,
        raw_path,
    )) {
        log.debug("{s} {s} -> 401 (missing/invalid {s})\n", .{ method, path, if (is_admin and server_state.g_admin_key != null) "admin key" else "API key" });
        try http_conn.sendUnauthorized(allocator, stream);
        return;
    }

    const registry = server_state.global_registry orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };

    const model_admin = if (route) |r| is_post and (r.id == .load_model or r.id == .unload_model or r.id == .models_delete) else false;
    const needs_model = model_admin or (route != null and route.?.admitsGenerationOnRequest(wire_method)) or
        (route != null and (route.?.id == .tokenize or route.?.id == .detokenize));
    const ctl = if (adaptive.currentPtr().*) |rt| if (rt.controller.key != null and needs_model) &rt.controller else null else null;
    if (ctl) |c| if (!c.enter()) {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "unavailable", "Generation admission is closed", 503);
        return;
    };
    defer if (ctl) |c| c.leave();
    if (model_admin and adaptive.currentPtr().* != null and adaptive.currentPtr().*.?.distributed.load(.acquire))
        return http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "unavailable", "Release the tensor parallel group before changing models", 503);

    stream.ablation_key = if (parsed_head.x_ablation_key_multi) null else parsed_head.x_ablation_key;
    if (adaptive.currentPtr().*) |rt| if (rt.config.profiles) |*p| {
        stream.ablation_profiles = p;
    };
    if (parsed_head.x_session_key) |session| {
        if (session.len == 0 or parsed_head.x_session_key_multi) return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Expected one nonempty X-Session-Key", 400);
        std.crypto.hash.sha2.Sha256.hash(session, &stream.session_tag, .{});
    }

    // Phase 2: caller is authorized (or peer/route is exempt) — read the full request body.
    const raw = switch (try http_conn.readBodyWithin(allocator, stream, req_head, http_conn.REQUEST_READ_LIMIT_MS)) {
        .request => |r| r,
        // Answered already, or dropped: nothing to route.
        else => return,
    };
    defer allocator.free(raw.buf);
    // A WebSocket frame sent with the upgrade is read before the socket.
    stream.early = raw.buf[raw.end..];

    const total_read = raw.end;
    const header_end_pos = raw.header_end;
    const request = raw.buf[0..total_read];
    const headers = request[0..header_end_pos];
    const request_body = if (total_read > header_end_pos) request[header_end_pos..total_read] else "";
    http.logHttpRequest(method, raw_path, request_body);

    if (route) |r| {
        if (!http_routes.methodAllowed(r.allow, wire_method)) {
            log.debug("{s} {s} -> 405 (allow: {s})\n", .{ wire_method, path, r.allow });
            try http_conn.sendMethodNotAllowed(allocator, stream, path, r.allow);
            return;
        }
    }

    if (chat_mod.jsonNestingExceeds(request_body, chat_mod.max_json_nesting)) {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "JSON nesting is too deep", 400);
        return;
    }

    if (http_conn.crossOriginRefusedForPeerParsed(method, path, parsed_head, server_state.listen_host, server_state.listen_port, http_conn.peerIsLoopback(stream), server_state.ownLocalHost())) {
        log.debug("{s} {s} -> 403 (foreign Origin)\n", .{ method, path });
        try http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "invalid_request_error", "This route accepts browser requests from this server's own page only", 403);
        return;
    }

    // ── Routes that do not require resolving or holding a model. Exhaustive over
    //    `http_routes.RouteId` so every route lives in one table (`http_routes.zig`).
    if (route) |r| switch (r.id) {
        .tools => {
            if (!is_post) {
                try http_conn.sendMethodNotAllowed(allocator, stream, path, r.allow);
                return;
            }
            try web_tools.handleWebTools(allocator, stream, headers, request_body);
            return;
        },
        .health => {
            const tp = @import("tp.zig");
            const health = boot_gate.process.healthWithFaults(
                @import("metal.zig").healthFault() != null,
                tp.isLost() and !tp.leaving(),
            );
            log.debug("GET  /health -> {s}\n", .{health.status});
            try http_conn.sendResponse(stream, health.status, "application/json", health.body);
            return;
        },
        .metrics => {
            if (instr.current()) |m| {
                server_state.gauge_sampler.noteScrapeAndRefresh(stream.io, metrics_history.interval_ms);
                var out: std.Io.Writer.Allocating = .init(allocator);
                defer out.deinit();
                try instr.renderPrometheus(m, &out.writer);
                try promptTokCacheStats(registry).writePrometheus(&out.writer);
                // Quiet: don't dump the ~3 KB scrape body every 2 s at debug level.
                try http_conn.sendResponseQuiet(stream, "200 OK", "text/plain; version=0.0.4; charset=utf-8", out.written());
            } else {
                try http_conn.sendResponse(stream, "503 Service Unavailable", "text/plain", "metrics not enabled (remove --no-metrics, or POST /metrics/enable)");
            }
            return;
        },
        .metrics_json => {
            if (instr.current()) |m| {
                server_state.gauge_sampler.noteScrapeAndRefresh(stream.io, metrics_history.interval_ms);
                var out: std.Io.Writer.Allocating = .init(allocator);
                defer out.deinit();
                var sessions: [2 * instr.MAX_SESSIONS]instr.Session = undefined;
                var extra: std.Io.Writer.Allocating = .init(allocator);
                defer extra.deinit();
                try promptTokCacheStats(registry).writeJsonField(&extra.writer);
                if (metrics_history.sinceParam(raw_path)) |since| {
                    try extra.writer.writeAll(",");
                    try metrics_history.process.writeSince(stream.io, since, &extra.writer);
                    try extra.writer.writeAll(",");
                    try m.finished.writeSince(stream.io, since, &extra.writer);
                }
                try instr.renderJsonWith(m, liveSessions(registry, &sessions), extra.written(), &out.writer);
                // Quiet: dashboards poll this ~1 Hz — don't log the body.
                try http_conn.sendResponseQuiet(stream, "200 OK", "application/json", out.written());
            } else {
                try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "metrics_disabled", "Metrics are off: remove --no-metrics, or POST /metrics/enable", 503);
            }
            return;
        },
        .metrics_enable => {
            try handleMetricsEnable(allocator, stream);
            return;
        },
        .update => {
            try handleUpdate(allocator, stream, headers, raw_path);
            return;
        },
        .chat_page => {
            try http_conn.sendResponseQuietWithHeaders(stream, "200 OK", "text/html; charset=utf-8", chat_page_html, webui_security_headers);
            return;
        },
        .models => {
            log.debug("GET  /v1/models -> 200\n", .{});
            try models_api.handleModels(allocator, stream);
            return;
        },
        .models_load_preview => {
            log.debug("GET  /v1/models/load-preview -> 200\n", .{});
            try models_api.handleModelsLoadPreview(allocator, stream, raw_path);
            return;
        },
        .models_item => {
            try models_api.handleModelGet(allocator, stream, path["/v1/models/".len..]);
            return;
        },
        .responses_item => {
            const id = path["/v1/responses/".len..];
            if (is_get) {
                if (std.mem.indexOfScalar(u8, id, '/') != null) {
                    try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Only GET and DELETE /v1/responses/{id} are served: this sub-resource is not supported", 404);
                    return;
                }
                try responses_api.handleResponsesGet(allocator, stream, id);
            } else if (std.mem.eql(u8, method, "DELETE")) {
                try responses_api.handleResponsesDelete(allocator, stream, id);
            }
            return;
        },
        .responses_compact => {
            // Compaction is a pure data transformation — no model load needed.
            try responses_api.handleResponsesCompact(allocator, stream, request_body);
            return;
        },
        .load_model => {
            log.debug("POST /v1/load-model -> 200\n", .{});
            try handleLoadModelStrict(allocator, stream, request_body);
            return;
        },
        .unload_model => {
            log.debug("POST /v1/unload-model -> 200\n", .{});
            try handleUnloadModelStrict(allocator, stream, request_body);
            return;
        },
        .settings => {
            if (is_get) {
                try settings_api.handleGet(allocator, stream);
            } else if (is_post) {
                try settings_api.handlePost(allocator, stream, request_body);
            }
            return;
        },
        .prefix_cache => {
            try prefix_cache_admin.handleList(allocator, stream);
            return;
        },
        .prefix_cache_clear => {
            try prefix_cache_admin.handleClear(allocator, stream, request_body);
            return;
        },
        .downloads => {
            if (is_get) {
                try downloads.handleGet(allocator, stream, raw_path);
            } else if (is_post) {
                if (@import("download_progress.zig").startRefused(http_conn.peerIsLoopback(stream), server_state.g_api_key != null or server_state.g_admin_key != null)) {
                    try http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "invalid_request_error", "A download from another machine needs the server started with --api-key or --admin-key", 403);
                    return;
                }
                try downloads.handleStart(allocator, stream, request_body);
            }
            return;
        },
        .downloads_cancel => {
            if (@import("download_progress.zig").startRefused(http_conn.peerIsLoopback(stream), server_state.g_api_key != null or server_state.g_admin_key != null)) {
                try http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "invalid_request_error", "Stopping a download from another machine needs the server started with --api-key or --admin-key", 403);
                return;
            }
            try downloads.handleCancel(allocator, stream, request_body);
            return;
        },
        .downloads_settings => {
            if (@import("download_progress.zig").startRefused(http_conn.peerIsLoopback(stream), server_state.g_api_key != null or server_state.g_admin_key != null)) {
                try http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "invalid_request_error", "Changing download settings from another machine needs the server started with --api-key or --admin-key", 403);
                return;
            }
            try downloads.handleSettings(allocator, stream, request_body);
            return;
        },
        .slots_cancel => {
            try handleSlotCancel(allocator, stream, request_body);
            return;
        },
        .board_messages,
        .board_wait,
        .board_post,
        .board_clear,
        .board_namer_suggest,
        .board_workers,
        .board_workers_spawn,
        .board_workers_compact,
        .board_workers_pause,
        .board_workers_resume,
        .board_workers_abort,
        .board_workers_abort_all,
        .board_workers_delete,
        .board_workers_max_turns,
        .board_worker_log,
        .board_workers_external_register,
        .board_workers_external_item,
        => {
            if (http_routes.boardRemoteRefused(http_conn.peerIsLoopback(stream), server_state.g_api_key != null or server_state.g_admin_key != null)) {
                try http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "permission_error", "MCP message board access from another machine requires --api-key or --admin-key", 403);
                return;
            }
            const ms = server_state.global_mcp_server orelse {
                try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "mcp_disabled", "MCP message board is off (start with --mcp-port 12346)", 503);
                return;
            };
            if (r.id == .board_workers_external_item) {
                if (http_routes.boardWorkerExternalHeartbeatId(path) != null) {
                    if (!std.mem.eql(u8, method, "POST")) {
                        try http_conn.sendMethodNotAllowed(allocator, stream, path, "POST");
                        return;
                    }
                } else {
                    if (!std.mem.eql(u8, method, "DELETE")) {
                        try http_conn.sendMethodNotAllowed(allocator, stream, path, "DELETE");
                        return;
                    }
                }
            }
            const query = if (std.mem.indexOfScalar(u8, raw_path, '?')) |qpos| raw_path[qpos + 1 ..] else "";
            const res = switch (r.id) {
                .board_messages => ms.handleBoardMessages(allocator, query),
                .board_wait => ms.handleBoardWaitWithPeer(allocator, query, stream.stream.socket.handle, mcp_http_server.WEBUI_MAX_WAIT_MS),
                .board_post => ms.handleBoardPost(allocator, request_body),
                .board_clear => ms.handleBoardClear(allocator),
                .board_namer_suggest => ms.handleBoardNamerSuggest(allocator),
                .board_workers => ms.handleBoardWorkers(allocator),
                .board_workers_spawn => ms.handleBoardWorkerSpawn(allocator, request_body),
                .board_workers_compact => ms.handleBoardWorkerCompact(allocator, request_body),
                .board_workers_pause => ms.handleBoardWorkerPause(allocator, request_body),
                .board_workers_resume => ms.handleBoardWorkerResume(allocator, request_body),
                .board_workers_abort => ms.handleBoardWorkerAbort(allocator, request_body),
                .board_workers_abort_all => ms.handleBoardWorkerAbortAll(allocator),
                .board_workers_delete => ms.handleBoardWorkerDelete(allocator, request_body),
                .board_workers_max_turns => ms.handleBoardWorkerMaxTurns(allocator, request_body),
                .board_worker_log => ms.handleBoardWorkerLog(allocator, http_routes.boardWorkerLogId(path) orelse "", query),
                .board_workers_external_register => ms.handleBoardWorkerExternalRegister(allocator, request_body),
                .board_workers_external_item => blk: {
                    if (http_routes.boardWorkerExternalHeartbeatId(path)) |eid| {
                        break :blk ms.handleBoardWorkerExternalHeartbeat(allocator, eid, request_body);
                    }
                    break :blk ms.handleBoardWorkerExternalDelete(allocator, http_routes.boardWorkerExternalId(path) orelse "", request_body);
                },
                else => unreachable,
            };
            defer res.deinit(allocator);
            try http_conn.sendResponseQuietWithHeaders(stream, res.status_line, "application/json", res.body, "Cache-Control: no-store\r\n");
            return;
        },
        .models_rescan => {
            try models_api.handleModelsRescan(allocator, stream);
            return;
        },
        .models_delete => {
            try handleDeleteModelStrict(allocator, stream, request_body);
            return;
        },
        .models_loop_download => {
            try loop_download.handleDownload(allocator, stream, request_body);
            return;
        },
        .models_loop_check => {
            try loop_download.handleCheck(allocator, stream, request_body);
            return;
        },
        .responses => {
            // `GET /v1/responses` serves WebSocket upgrades only; validate Upgrade before model
            // routing/loading so a plain GET can never trigger `ensureLoaded` or evict models.
            if (is_get) {
                if (parsed_head.isWsUpgrade()) {
                    try responses_api.handleResponsesWebSocket(allocator, stream, headers, .{ .hold = &holdTurnModel, .release = &releaseTurnModel, .controller = if (adaptive.currentPtr().*) |rt| if (rt.controller.key != null) &rt.controller else null else null });
                    return;
                }
                log.debug("GET  /v1/responses -> 426 (missing Upgrade: websocket)\n", .{});
                try http_conn.sendErrorResponseWithHeaders(allocator, stream, "426 Upgrade Required", "invalid_request_error", "GET /v1/responses requires a WebSocket upgrade (Upgrade: websocket)", 426, "Upgrade: websocket\r\n");
                return;
            }
        },
        // Model-backed routes proceed to model resolution below.
        .props, .chat_completions, .completions, .messages, .messages_count_tokens, .gemini_models, .tokenize, .detokenize => {},
    };

    // ── Resolve target model via scheduler (`ensureLoaded`).
    const scheduler = server_state.global_scheduler orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    // An endpoint that doesn't exist is a 404, and it must cost NOTHING to say
    // so. Placed above model extraction and every load: a typo like
    // `POST /v1/load` must never parse/route or cold-load a checkpoint.
    const matched = route orelse {
        if (is_post and (std.mem.eql(u8, path, "/api/chat") or std.mem.eql(u8, path, "/api/generate"))) {
            const parsed = (try @import("request_ingress.zig").parseBodyObject(allocator, stream, request_body, path, false)) orelse return;
            parsed.deinit();
        }
        try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Unknown endpoint", 404);
        return;
    };
    var gemini_model_buf: [512]u8 = undefined;
    const gemini_route: ?gemini.ModelAction = if (matched.id == .gemini_models) blk: {
        break :blk gemini.parseModelAction(path, &gemini_model_buf) orelse {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Unknown Gemini model endpoint (expected /v1beta/models/{model}:generateContent, :streamGenerateContent, or :countTokens)", 404);
            return;
        };
    } else null;
    // Extract and decode the top-level `"model"` key via RFC-8259 JSON scanning
    // (decodes escaped keys like `"\u006dodel"` and escaped values like Swift's
    // `org\/repo` or `\u002f`, skips nested `"model"` keys, and rejects duplicate
    // top-level `"model"` keys with 400 before any model routing or cold-load).
    var extracted_model = try request_model.extractTopLevelModel(allocator, request_body);
    defer extracted_model.deinit(allocator);
    const is_text_gen = matched.isTextGen(method);
    const is_tok_post = matched.isTokenizePost(method);
    const body_model_id: ?[]const u8 = switch (extracted_model) {
        .empty => if (matched.id == .gemini_models) {
            log.warn("{s} {s} -> 400 (empty request body)\n", .{ method, path });
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
            return;
        } else null,
        .ok => |m| m.value,
        .duplicate_model => {
            log.warn("{s} {s} -> 400 (duplicate top-level model key)\n", .{ method, path });
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_model.duplicate_model_message, 400);
            return;
        },
        .not_object => if (is_text_gen or is_tok_post) {
            log.warn("{s} {s} -> 400 (body is not a JSON object)\n", .{ method, path });
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
            return;
        } else null,
        .malformed_json => if (is_text_gen) {
            log.warn("{s} {s} -> 400 (invalid JSON)\n", .{ method, path });
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON in request body", 400);
            return;
        } else if (is_tok_post) {
            log.warn("{s} {s} -> 400 (invalid JSON)\n", .{ method, path });
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON", 400);
            return;
        } else null,
    };
    var query_model_buf: [512]u8 = undefined;
    const query_model_id: ?[]const u8 = if (gemini_route == null) switch (request_parse.queryModel(&query_model_buf, raw_path)) {
        .absent => null,
        .ok => |m| m,
        .too_long => {
            log.warn("{s} {s} -> 400 (query model parameter too long)\n", .{ method, path });
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_parse.QUERY_MODEL_TOO_LONG, 400);
            return;
        },
    } else null;
    const target_model_id = if (gemini_route) |gr| gr.model else (body_model_id orelse query_model_id orelse "");
    const requested_model_id = (try routeModel(allocator, stream, registry, target_model_id)) orelse return;
    if (needs_model) if (adaptive.currentPtr().*) |rt| if (!rt.servesModel(requested_model_id))
        return http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "unavailable", "The tensor parallel group serves a different model", 503);
    // A text-gen route aimed at a KNOWN non-text model is refused before the load it would cost; the post-load
    // `text_gen_reject` below stays the authoritative crash barrier.
    if (is_text_gen and try refuseNonTextModel(allocator, stream, registry, requested_model_id)) return;
    // `GET /props` is a STATUS read, and falling into `ensureLoaded` makes a
    // poll cold-load the model. Nothing resident means nothing to report — the
    // same body the `NoDefaultModel` arm already sends.
    const status_read = matched.isStatus(method);
    if (status_read) {
        const resident = if (registry.resolveEntry(requested_model_id)) |e| blk: {
            registry.mutex.lockUncancelable(stream.io);
            defer registry.mutex.unlock(stream.io);
            break :blk e.state == .ready;
        } else |_| false;
        if (!resident) {
            try models_api.handlePropsNoModel(allocator, stream);
            return;
        }
    }
    const lm = (try holdModel(allocator, stream, scheduler, requested_model_id, status_read)) orelse return;
    defer if (status_read) scheduler.releaseStatus(lm) else scheduler.release(lm);
    stream.served_model = if (lm.config) |cfg| request_policy.servedModelId(lm, cfg) else if (lm.id.len > 0) lm.id else null;
    defer stream.served_model = null;

    const text_gen_reject: ?[]const u8 = textGenRejectReason(textGenTargetOf(lm));
    if (is_text_gen and is_post) {
        if (text_gen_reject) |reason| {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        }
    }

    switch (matched.id) {
        .props => {
            log.debug("GET  /props -> 200\n", .{});
            try models_api.handleProps(allocator, stream, lm);
        },
        .chat_completions => try chat_completions.handleChatCompletions(allocator, stream, request_body, lm),
        .completions => try completions.handleCompletions(allocator, stream, request_body, lm),
        .messages => try anthropic.handleAnthropicMessages(allocator, stream, request_body, lm),
        .messages_count_tokens => try anthropic.handleAnthropicCountTokens(allocator, stream, request_body, lm),
        .gemini_models => try gemini_api.handleGemini(allocator, stream, raw_path, request_body, lm, gemini_route.?.action),
        .responses => {
            std.debug.assert(is_post);
            try responses_api.handleResponses(allocator, stream, request_body, lm, .{});
        },
        .tokenize => try handleTokenize(allocator, stream, request_body, lm),
        .detokenize => try handleDetokenize(allocator, stream, request_body, lm),
        else => unreachable,
    }
}

/// Aggregates incremental prompt tokenization cache counters across all ready models.
fn promptTokCacheStats(registry: *ModelRegistry) prompt_tok_cache_mod.StatsSnapshot {
    var total: prompt_tok_cache_mod.StatsSnapshot = .{};
    registry.mutex.lockUncancelable(registry.io);
    defer registry.mutex.unlock(registry.io);
    var it = registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        if (entry.state != .ready) continue;
        if (entry.tokenizer) |tok| {
            if (tok.prompt_tok_cache) |cache| total.add(cache.statsSnapshot());
        }
    }
    return total;
}

/// Live requests, then each hot-cache entry no live row restored from, each row stamped with its
/// model's effective context limit. The connection-thread reader copies the inference thread's
/// `queue_mu` and `digest_mu` snapshots under those same locks: a
/// Session is POD with an inline model buffer, so the copy stays valid after
/// its slot frees. Rows carry no pointers into scheduler or registry state.
fn liveSessions(registry: *ModelRegistry, buf: *[2 * instr.MAX_SESSIONS]instr.Session) []instr.Session {
    const sch = server_state.global_scheduler orelse return buf[0..0];
    sch.queue_mu.lockUncancelable(sch.io);
    const live = sch.live_session_count;
    @memcpy(buf[0..live], sch.live_sessions[0..live]);
    sch.queue_mu.unlock(sch.io);

    sch.digest_mu.lockUncancelable(sch.io);
    const n = instr.appendUnclaimedCached(buf, live, sch.cached_sessions[0..sch.cached_session_count]);
    sch.digest_mu.unlock(sch.io);

    registry.mutex.lockUncancelable(registry.io);
    defer registry.mutex.unlock(registry.io);
    for (buf[0..n]) |*s| {
        const entry = registry.peekLocked(s.model()) orelse continue;
        if (entry.state != .ready) continue;
        if (entry.config) |cfg| s.context_length = bills_mlx.getEffectiveContextLength(cfg);
    }
    return buf[0..n];
}

/// A request's `model` routed (`routeRequestModel`): a registered id, "" for the default; null once the 404 is sent.
fn routeModel(allocator: std.mem.Allocator, stream: *http_conn.Conn, registry: *ModelRegistry, requested: []const u8) !?[]const u8 {
    const home: ?[]const u8 = if (std.c.getenv("HOME")) |h| std.mem.span(h) else null;
    switch (http_conn.routeRequestModel(registry, requested, home)) {
        .entry => |id| return id,
        .default => return "",
        .not_found_id => {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
            return null;
        },
        .not_found_path => {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "No model is registered at that path; POST /v1/load-model with the absolute path registers it", 404);
            return null;
        },
    }
}

/// True once a text-generation request aimed at a registered model that cannot serve text is refused, before any load.
fn refuseNonTextModel(allocator: std.mem.Allocator, stream: *http_conn.Conn, registry: *ModelRegistry, id: []const u8) !bool {
    if (id.len == 0) return false;
    // Entry and snapshot under ONE hold — plain `peek` unlocks before it returns.
    const target: ?TextGenTarget = blk: {
        registry.mutex.lockUncancelable(stream.io);
        defer registry.mutex.unlock(stream.io);
        const peeked = registry.peekLocked(id) orelse break :blk null;
        break :blk textGenTargetOf(peeked);
    };
    const reason = textGenRejectReason(target orelse return false) orelse return false;
    try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
    return true;
}

comptime {
    err_name.assertKnown(error{
        UnknownModelId,
        NotLoaded,
        NoDefaultModel,
        LoadFailed,
        Shutdown,
        ModelBusy,
        PackDownloading,
        ResidentModelsCapReached,
        NotEnoughMemory,
        EntryRetired,
        IdTaken,
        ModelDirNotFound,
        InvalidModelPath,
        UnsupportedArch,
        UnsupportedQuantMode,
    });
}

/// The answer to a request whose model `ensureLoaded` or `ensureLoadedFresh` refused with `err`: the one map every
/// route that holds or loads a model answers through. `props`: the request is `GET /props`, answered without a model
/// when none is the default.
fn sendModelRefusal(allocator: std.mem.Allocator, stream: *http_conn.Conn, scheduler: *scheduler_mod.Scheduler, id: []const u8, err: anyerror, report: *const scheduler_mod.LoadReport, props: bool) !void {
    switch (err) {
        error.UnknownModelId => try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404),
        error.NotLoaded => try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "model_not_loaded", http.model_not_loaded_message, 503),
        // Headless gen-only boot (media models resident, no default chat
        // model): /props keeps answering with the live memory counters —
        // the app's tray polls it, and a 503 here read as "0 MB".
        error.NoDefaultModel => if (props)
            try models_api.handlePropsNoModel(allocator, stream)
        else
            try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "no_model", http.no_model_message, 503),
        error.LoadFailed => try generation_stream.sendLoadFailedResponse(allocator, stream, report),
        error.Shutdown => try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503),
        // Other errors (CPU-side preload failures like FileNotFound on a
        // missing tokenizer.json, JSON parse errors on a malformed
        // config.json, etc.) bubble out of `preloadCpuState`. A refusal the
        // registry preserves by name answers 503 under that name; anything
        // else is a 500 with the error name, never a hung connection.
        else => {
            if (try generation_stream.sendNamedLoadRefusal(allocator, stream, scheduler, id, err, report)) return;
            const name = err_name.format(err);
            log.warn("  -> 500 ({s}) while resolving model\n", .{name});
            const msg = std.fmt.allocPrint(allocator, "Failed to load model: {s}", .{name}) catch
                return http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_load_failed", "Failed to load model", 500);
            defer allocator.free(msg);
            try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_load_failed", msg, 500);
        },
    }
}

/// Holds `id`'s model (`ensureLoaded`, loading it when it is not resident); null once the refusal is sent. `props`:
/// the request is `GET /props`, answered without a model when none is the default.
fn holdModel(allocator: std.mem.Allocator, stream: *http_conn.Conn, scheduler: *scheduler_mod.Scheduler, id: []const u8, props: bool) !?*LoadedModel {
    var report: scheduler_mod.LoadReport = .{};
    const lm = scheduler.ensureLoaded(id, &report) catch |err| {
        try sendModelRefusal(allocator, stream, scheduler, id, err, &report, props);
        return null;
    };
    // The launch model turns ready before its boot pins its context and installs the request hooks.
    boot_gate.process.waitOpen(stream.io);

    // A model loaded on demand freezes its own auto-context here, for the same
    // reason the `--model` primary does at startup: the number we advertise is
    // what clients budget against, and each model has its own dims. Idempotent,
    // and a no-op under `--ctx-size`.
    if (lm.config) |c| _ = bills.pinAutoContext(c);
    bills_refusal.warnUserWireLimit();
    return lm;
}

/// A Responses WebSocket turn's model, routed and held as `POST /v1/responses` holds its own; null once the turn's
/// refusal is sent. The socket holds no model between turns.
fn holdTurnModel(allocator: std.mem.Allocator, stream: *http_conn.Conn, model_id: []const u8) anyerror!?*LoadedModel {
    const registry = server_state.global_registry orelse return error.ServerNotReady;
    const scheduler = server_state.global_scheduler orelse return error.ServerNotReady;
    const id = (try routeModel(allocator, stream, registry, model_id)) orelse return null;
    if (adaptive.currentPtr().*) |rt| if (!rt.servesModel(id)) {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "unavailable", "The tensor parallel group serves a different model", 503);
        return null;
    };
    if (try refuseNonTextModel(allocator, stream, registry, id)) return null;
    const lm = (try holdModel(allocator, stream, scheduler, id, false)) orelse return null;
    if (textGenRejectReason(textGenTargetOf(lm))) |reason| {
        scheduler.release(lm);
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
        return null;
    }
    return lm;
}

fn releaseTurnModel(lm: *LoadedModel) void {
    server_state.global_scheduler.?.release(lm);
}

/// Facts about a request's target model that decide whether a TEXT-
/// GENERATION route (/v1/chat/completions, /v1/completions, /v1/messages,
/// /v1/responses + WS) may serve it. Extracted
/// from a LoadedModel by `textGenTargetOf`; kept as plain facts so the
/// decision is hermetically testable.
const TextGenTarget = struct {
    /// A text-capable LM is resident (transformer) —
    /// or the entry isn't loaded yet, in which case stubs default to
    /// "assume text until the arch hint or a load says otherwise".
    has_text_lm: bool = true,
};

/// Reason a text-generation route must reject this model with a 400, or null
/// when it can serve text: a request that reached prefill with no language
/// model resident would dereference a null transformer.
fn textGenRejectReason(t: TextGenTarget) ?[]const u8 {
    if (!t.has_text_lm) return "This model cannot serve text generation (no language model resident).";
    return null;
}

fn textGenTargetOf(lm: *LoadedModel) TextGenTarget {
    return .{
        .has_text_lm = lm.state != .ready or lm.handle != null,
    };
}

/// Plan 05 Phase E: `POST /v1/load-model`. Renders a status payload for the
/// resolved-and-loaded `lm` (the dispatcher already called
/// `scheduler.ensureLoaded` against the body's `model` field, so the load
/// has actually happened by the time we get here). Returns the single
/// loaded entry with resident bytes + state so clients can confirm.
/// Plan 05 Phase E: explicit cold-load. Strict on unknown ids (404 — the
/// caller asked for a specific id, not "anything"). Routes through
/// scheduler.ensureLoaded so eviction/back-pressure kicks in.
fn handleLoadModelStrict(allocator: std.mem.Allocator, stream: *http_conn.Conn, request_body: []const u8) !void {
    const scheduler = server_state.global_scheduler orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    // Parse the model field with std.json (NOT the quick scanner): clients
    // like Swift's JSONSerialization legally escape '/' as '\/', and the raw
    // scanner slice would read "\/Users\/…" — missing the absolute-path
    // branch below and 404ing on the mangled id (live failure 2026-06-12).
    var requested_id: []const u8 = "";
    // `"default": true` — promote the loaded model to the server default
    // (requests that omit `model` / the "sushi" alias, and /v1/models'
    // default-first sort). Explicit opt-in: the app's model SWITCH sends it;
    // media-gen side-loads must never steal the chat default.
    var make_default = false;
    var parsed_body: ?request_model.ParsedObject = null;
    defer if (parsed_body) |p| p.deinit();
    if (std.mem.trim(u8, request_body, " \t\r\n").len > 0) {
        switch (try request_model.parseBodyObject(allocator, request_body)) {
            .ok => |doc| {
                parsed_body = doc;
                if (doc.object.get("model")) |m| {
                    if (m != .string and m != .null) return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'model' must be a string", 400);
                    if (m == .string) requested_id = m.string;
                }
                if (doc.object.get("default")) |d| {
                    if (d != .bool and d != .null) return http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'default' must be true or false", 400);
                    if (d == .bool) make_default = d.bool;
                }
            },
            .duplicate_model => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_model.duplicate_model_message, 400);
                return;
            },
            .not_object => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
                return;
            },
            .invalid_json => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON in request body", 400);
                return;
            },
        }
    }
    // Register-by-path: an absolute path to a model directory OUTSIDE the
    // --model-dir scan (e.g. a pack in the app's download root).
    // The dir is validated exactly like discovery (config.json, supported
    // model_type + quant mode) before anything is registered; the load then
    // proceeds under the directory-basename id.
    if (std.mem.startsWith(u8, requested_id, "/")) {
        const registry = server_state.global_registry orelse {
            try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
            return;
        };
        requested_id = registry.registerByPath(stream.io, requested_id) catch |err| switch (err) {
            error.IdTaken => {
                try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_id_taken", "Another model folder is registered under this folder's name and under its org/name: load it by its id", 409);
                return;
            },
            error.ModelDirNotFound, error.InvalidModelPath => {
                try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "No loadable model directory at that path", 404);
                return;
            },
            error.UnsupportedArch => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Model at that path has an unsupported model_type", 400);
                return;
            },
            error.UnsupportedQuantMode => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Model at that path has an unsupported quantization mode", 400);
                return;
            },
            else => return err,
        };
    }
    var report: scheduler_mod.LoadReport = .{};
    const lm = scheduler.ensureLoadedFresh(requested_id, &report) catch |err| return sendModelRefusal(allocator, stream, scheduler, requested_id, err, &report, false);
    defer scheduler.release(lm);
    boot_gate.process.waitOpen(stream.io);
    // Promotion happens only past ensureLoaded's error switch: a load that
    // FAILED must never steal the default from a model that answers.
    if (make_default) {
        if (server_state.global_registry) |registry| {
            registry.setDefault(lm.id) catch {};
            log.info("[registry] default model -> {s} (load-model request)\n", .{lm.id});
        }
    }
    const config = lm.config orelse {
        try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_not_ready", "Loaded model has no parsed config", 500);
        return;
    };
    const model_id: []const u8 = if (lm.id.len > 0) lm.id else config.model_type;
    const bytes_resident = lm.bytes_resident;
    const bytes_on_disk_str = if (lm.bytes_on_disk) |b|
        try std.fmt.allocPrint(allocator, "{d}", .{b})
    else
        try allocator.dupe(u8, "null");
    defer allocator.free(bytes_on_disk_str);
    const drafter_loaded = false;
    const drafter_path_json = try allocator.dupe(u8, "null");
    defer allocator.free(drafter_path_json);

    const body = try std.fmt.allocPrint(allocator,
        \\{{"model":{{"id":{f},"object":"model","loaded":true,"state":"ready","bytes_resident":{d},"bytes_on_disk":{s},"drafter_loaded":{s},"drafter_path":{s}}}}}
    , .{
        json_text.Str{ .s = model_id },
        bytes_resident,
        bytes_on_disk_str,
        if (drafter_loaded) "true" else "false",
        drafter_path_json,
    });
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "200 OK", "application/json", body);
}

/// Does an unload body carry keys but no usable `"model"`? `{"model_id": id}`
/// and `{"id": id}` parse fine, leave the id empty, and so resolve to the
/// DEFAULT model — which, when that default is already unloaded, answers 200
/// with `{"id":"sushi","state":"unloaded"}`. That is a success-shaped
/// payload for an unload that never happened, and no client can tell it apart
/// from a real one (and on a server whose default IS resident, it unloads the
/// wrong model). Same class as the context-overflow 400: an unload that did
/// not do what was asked has to say so.
///
/// An EMPTY object (or no body at all) is left alone — "the default model" is
/// the documented shorthand this endpoint has always taken.
fn unloadBodyNamesNoModel(obj: std.json.ObjectMap) bool {
    if (obj.count() == 0) return false;
    if (obj.get("model")) |m| return m != .string;
    return true;
}

test "an unload body naming an unrecognised key is a 400, not the default model" {
    const Case = struct { body: []const u8, rejected: bool };
    for ([_]Case{
        .{ .body = "{\"model\":\"org/repo\"}", .rejected = false },
        .{ .body = "{\"model\":\"/abs/path/org-repo\"}", .rejected = false },
        // The shorthand every other endpoint honours must keep working.
        .{ .body = "{}", .rejected = false },
        // The live bug: 200 + "sushi" with the named model still resident.
        .{ .body = "{\"model_id\":\"org/repo\"}", .rejected = true },
        .{ .body = "{\"id\":\"org/repo\"}", .rejected = true },
        // A present-but-unusable `model` took the same silent path.
        .{ .body = "{\"model\":123}", .rejected = true },
        .{ .body = "{\"model\":null}", .rejected = true },
    }) |c| {
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, c.body, .{});
        defer parsed.deinit();
        try testing.expectEqual(c.rejected, unloadBodyNamesNoModel(parsed.value.object));
    }
}

/// `POST /v1/unload-model` `{"model": id}`. Frees the model's resident GPU
/// state (the stub stays registered so it can reload). Idempotent. Returns a
/// small status payload confirming the model is unloaded.
fn handleUnloadModelStrict(allocator: std.mem.Allocator, stream: *http_conn.Conn, request_body: []const u8) !void {
    const scheduler = server_state.global_scheduler orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    // Parse the model id with std.json (handles '\/'-escaped absolute paths
    // the same way /v1/load-model does), then reduce an absolute path to its
    // basename — the registry keys media + by-path models by dir basename.
    var requested_id: []const u8 = "";
    var parsed_body: ?request_model.ParsedObject = null;
    defer if (parsed_body) |p| p.deinit();
    if (std.mem.trim(u8, request_body, " \t\r\n").len > 0) {
        switch (try request_model.parseBodyObject(allocator, request_body)) {
            .ok => |doc| {
                parsed_body = doc;
                if (unloadBodyNamesNoModel(doc.object)) {
                    try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Unload requires the model id as a string under the \"model\" key", 400);
                    return;
                }
                if (doc.object.get("model")) |m| {
                    if (m == .string) requested_id = m.string;
                }
            },
            .duplicate_model => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_model.duplicate_model_message, 400);
                return;
            },
            .not_object => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
                return;
            },
            .invalid_json => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON in request body", 400);
                return;
            },
        }
    }
    if (std.mem.startsWith(u8, requested_id, "/")) {
        // A discovered entry is keyed `org/name`, so the path is the only exact handle; a path no entry is at names none.
        const by_path = if (server_state.global_registry) |r| r.peekByPath(requested_id) else null;
        requested_id = (by_path orelse {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
            return;
        }).id;
    }

    scheduler.unloadModel(requested_id) catch |err| switch (err) {
        error.UnknownModelId => {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
            return;
        },
        error.NoDefaultModel => {
            try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "no_model", http.no_model_message, 503);
            return;
        },
        error.Shutdown => {
            try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503);
            return;
        },
        error.ModelBusy => {
            try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_busy", "The model is still serving requests: unload refused", 409);
            return;
        },
        else => {
            try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_unload_failed", "Model unload failed", 500);
            return;
        },
    };

    const id_for_body = if (requested_id.len > 0) requested_id else "sushi";
    const body = try std.fmt.allocPrint(allocator,
        \\{{"model":{{"id":{f},"object":"model","loaded":false,"state":"unloaded"}}}}
    , .{json_text.Str{ .s = id_for_body }});
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "200 OK", "application/json", body);
}

fn sendDeleteModelError(allocator: std.mem.Allocator, stream: *http_conn.Conn, err: model_registry_mod.ModelRegistry.DeleteError) !void {
    switch (err) {
        error.UnknownModelId => try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404),
        error.HfCacheReadOnly => try http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "model_read_only", "Models discovered from the Hugging Face Hub cache are read-only and cannot be deleted here", 403),
        error.OutsideModelsDir => try http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "model_outside_dir", "Model folder is outside the configured models directory and cannot be deleted here", 403),
        error.DownloadInProgress => try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "download_in_progress", "A download is in progress for this model: cancel it before deleting", 409),
        error.ModelBusy => try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_busy", "The model is currently busy or loaded: delete refused", 409),
        else => try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_delete_failed", "Failed to delete model folder from disk", 500),
    }
}

/// `POST /v1/models/delete` `{"model": id}`. Unloads the model if currently ready,
/// deletes its pack folder inside the active writable models directory, and retires its
/// registry entry. Refuses remote calls without an API/admin key, HF Hub cache entries,
/// active downloads, active requests, and paths outside the configured models directories.
fn handleDeleteModelStrict(allocator: std.mem.Allocator, stream: *http_conn.Conn, request_body: []const u8) !void {
    if (@import("download_progress.zig").startRefused(http_conn.peerIsLoopback(stream), server_state.g_api_key != null or server_state.g_admin_key != null)) {
        try http_conn.sendErrorResponse(allocator, stream, "403 Forbidden", "invalid_request_error", "Deleting a model from another machine needs the server started with --api-key or --admin-key", 403);
        return;
    }
    const registry = server_state.global_registry orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    if (runtime_state.shared().shutdown_requested.load(.acquire) or registry.shutting_down.load(.acquire)) {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503);
        return;
    }
    var parsed_body: ?request_model.ParsedObject = null;
    defer if (parsed_body) |p| p.deinit();
    const requested_raw: []const u8 = blk: {
        if (std.mem.trim(u8, request_body, " \t\r\n").len == 0) {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Delete requires the model id as a non-empty string under the \"model\" key", 400);
            return;
        }
        switch (try request_model.parseBodyObject(allocator, request_body)) {
            .ok => |doc| {
                parsed_body = doc;
                const mv = doc.object.get("model") orelse {
                    try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Delete requires the model id as a non-empty string under the \"model\" key", 400);
                    return;
                };
                if (mv != .string or mv.string.len == 0) {
                    try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Delete requires the model id as a non-empty string under the \"model\" key", 400);
                    return;
                }
                break :blk mv.string;
            },
            .duplicate_model => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_model.duplicate_model_message, 400);
                return;
            },
            .not_object => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
                return;
            },
            .invalid_json => {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON in request body", 400);
                return;
            },
        }
    };

    const resolved_id: []const u8 = if (std.mem.startsWith(u8, requested_raw, "/"))
        (registry.peekByPath(requested_raw) orelse {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
            return;
        }).id
    else
        requested_raw;

    // Validate eligibility (writable root containment, HF cache, active download, busy) BEFORE unloading
    // a resident model from GPU memory, so a 403/409 refusal never evicts the user's loaded model.
    registry.validateDeleteTarget(allocator, resolved_id) catch |err| {
        try sendDeleteModelError(allocator, stream, err);
        return;
    };

    const PreState = enum { missing, busy, ready, unloaded };
    const pre: PreState = blk: {
        registry.mutex.lockUncancelable(registry.io);
        defer registry.mutex.unlock(registry.io);
        const e = registry.peekLocked(resolved_id) orelse break :blk .missing;
        if (e.deleting or e.state == .loading or e.state == .evicting or e.refcount.load(.acquire) > 0) {
            break :blk .busy;
        }
        break :blk if (e.state == .ready) .ready else .unloaded;
    };
    switch (pre) {
        .missing => {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
            return;
        },
        .busy => {
            try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_busy", "The model is currently busy or loading: delete refused", 409);
            return;
        },
        .ready => {
            const scheduler = server_state.global_scheduler orelse {
                try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_busy", "Unload the model before deleting it", 409);
                return;
            };
            scheduler.unloadModel(resolved_id) catch |err| switch (err) {
                error.UnknownModelId => {
                    try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
                    return;
                },
                error.Shutdown => {
                    try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", http.shutting_down_type, http.shutting_down_message, 503);
                    return;
                },
                error.ModelBusy => {
                    try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "model_busy", "The model is still serving requests: delete refused", 409);
                    return;
                },
                else => {
                    try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_unload_failed", "Model unload failed before delete", 500);
                    return;
                },
            };
        },
        .unloaded => {},
    }

    const res = registry.deleteModel(allocator, resolved_id) catch |err| {
        try sendDeleteModelError(allocator, stream, err);
        return;
    };
    defer allocator.free(res.id);

    if (res.folder.len > 0) {
        downloads.forgetFinishedJobFor(stream.io, &res.folder);
        loop_download.forgetFinishedJobFor(stream.io, &res.folder);
    }

    const body = try std.fmt.allocPrint(allocator,
        \\{{"deleted":true,"id":{f},"freed_bytes":{d}}}
    , .{ json_text.Str{ .s = res.id }, res.freed_bytes });
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "200 OK", "application/json", body);
}

/// A request decoding or queued, or a model loading or evicting: an update now would cut it off.
fn busyForUpdate(io: std.Io) bool {
    if (server_state.global_scheduler) |sch| {
        sch.queue_mu.lockUncancelable(sch.io);
        const in_flight = sch.in_flight;
        sch.queue_mu.unlock(sch.io);
        if (in_flight > 0) return true;
    }
    const reg = server_state.global_registry orelse return false;
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var it = reg.entries.valueIterator();
    while (it.next()) |e| if (e.*.state == .loading or e.*.state == .evicting) return true;
    return false;
}

/// `POST /v1/update`: `update.guard` decides. On accept the answer is 202 and the server shuts down through its
/// SIGTERM path; main then replaces the process with the updater (`update.relaunchIfRequested`).
/// Turns metrics on for the running server; 200 whether this call did it or it was already on. Counters start
/// from zero at the moment of the first enable.
fn handleMetricsEnable(allocator: std.mem.Allocator, stream: *http_conn.Conn) !void {
    const changed = instr.shared().process.enable();
    server_state.gauge_sampler.noteScrape(stream.io);
    startGaugeSampler() catch |err| {
        log.err("metrics gauge sampler failed to start: {s}\n", .{@errorName(err)});
        return http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "Metrics are on, but the gauge sampler did not start: retry", 500);
    };
    if (changed) log.info("Prometheus metrics: ENABLED at runtime (POST /metrics/enable)\n", .{});
    try http_conn.sendResponse(stream, "200 OK", "application/json", if (changed) "{\"metrics\":true,\"already_enabled\":false}" else "{\"metrics\":true,\"already_enabled\":true}");
}

fn handleSlotCancel(allocator: std.mem.Allocator, stream: *http_conn.Conn, request_body: []const u8) !void {
    const target_id = request_parse.parseCancelRequestId(allocator, request_body) orelse {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Send {\"id\": <request_id>}", 400);
        return;
    };
    const scheduler = server_state.global_scheduler orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "server_error", "Server is not ready to process requests", 503);
        return;
    };
    if (!scheduler.cancelSlotById(target_id)) {
        try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "No in-flight request matches that id", 404);
        return;
    }
    log.info("[cancel] slot request_id={d} cancelled via API\n", .{target_id});
    try http_conn.sendResponse(stream, "200 OK", "application/json", "{\"ok\":true}");
}

fn handleUpdate(allocator: std.mem.Allocator, stream: *http_conn.Conn, headers: []const u8, raw_path: []const u8) !void {
    var ebuf: [std.fs.max_path_bytes]u8 = undefined;
    var rbuf: [512]u8 = undefined;
    var vbuf: [64]u8 = undefined;
    const latest = update_mod.availableVersion(&vbuf);
    const update_key = server_state.g_admin_key orelse server_state.g_api_key;
    var origin_it = http_head.fields(headers, "origin");
    const first_origin = origin_it.next();
    const single_origin: ?[]const u8 = if (origin_it.next() != null) "" else first_origin;
    const ask: update_mod.Ask = .{
        .bind_host = server_state.listen_host,
        .port = server_state.listen_port,
        .peer_loopback = http_conn.peerIsLoopback(stream),
        .origin = single_origin,
        .key_set = update_key != null,
        .key_ok = if (update_key) |k| http_conn.keyMatches(k, headers, raw_path) else true,
        .busy = busyForUpdate(stream.io),
        .install = update_mod.selfInstallRefusal(stream.io, &ebuf, &rbuf),
        .available = latest != null,
    };
    if (update_mod.guard(ask)) |r| {
        log.info("[update] POST /v1/update -> {d}: {s}\n", .{ r.code, r.message });
        if (r.code == 401) return http_conn.sendUnauthorized(allocator, stream);
        return http_conn.sendErrorResponse(allocator, stream, r.status, r.kind, r.message, r.code);
    }
    const body = try std.fmt.allocPrint(allocator, "{{\"status\":\"updating\",\"from\":\"{s}\",\"to\":\"{s}\"}}", .{ update_mod.version, latest.? });
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "202 Accepted", "application/json", body);
    log.info("[update] updating {s} -> {s} from the chat page; the server restarts\n", .{ update_mod.version, latest.? });
    update_mod.relaunch_requested.store(true, .release);
    server_state.requestShutdown();
}

fn handleTokenize(
    allocator: std.mem.Allocator,
    stream: *http_conn.Conn,
    body: []const u8,
    lm: *LoadedModel,
) !void {
    const tok = lm.tokenizer.?;
    const parsed = switch (try request_model.parseBodyObject(allocator, body)) {
        .ok => |doc| doc,
        .duplicate_model => {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_model.duplicate_model_message, 400);
            return;
        },
        .invalid_json => {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON", 400);
            return;
        },
        .not_object => {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
            return;
        },
    };
    defer parsed.deinit();
    const root = parsed.object;

    const content = if (root.get("content")) |v| (if (v == .string) v.string else null) else null;
    if (content == null) {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'content' is required", 400);
        return;
    }

    const ids = try tok.encodeRequest(allocator, content.?);
    defer allocator.free(ids);

    var result = std.ArrayList(u8).empty;
    defer result.deinit(allocator);
    try result.appendSlice(allocator, "{\"tokens\":[");
    for (ids, 0..) |id, i| {
        if (i > 0) try result.append(allocator, ',');
        var num_buf: [12]u8 = undefined;
        const num = std.fmt.bufPrint(&num_buf, "{d}", .{id}) catch continue;
        try result.appendSlice(allocator, num);
    }
    try result.appendSlice(allocator, "]}");

    log.debug("POST /tokenize -> {d} tokens\n", .{ids.len});
    try http_conn.sendResponse(stream, "200 OK", "application/json", result.items);
}

fn handleDetokenize(
    allocator: std.mem.Allocator,
    stream: *http_conn.Conn,
    body: []const u8,
    lm: *LoadedModel,
) !void {
    const tok = lm.tokenizer.?;
    const parsed = switch (try request_model.parseBodyObject(allocator, body)) {
        .ok => |doc| doc,
        .duplicate_model => {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", request_model.duplicate_model_message, 400);
            return;
        },
        .invalid_json => {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON", 400);
            return;
        },
        .not_object => {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
            return;
        },
    };
    defer parsed.deinit();
    const root = parsed.object;

    const tokens_val = root.get("tokens") orelse {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'tokens' is required", 400);
        return;
    };
    if (tokens_val != .array) {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'tokens' must be an array", 400);
        return;
    }

    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(allocator);
    var fault_buf: [128]u8 = undefined;
    if (request_parse.tokenIdFault(&fault_buf, tokens_val.array.items, @min(lm.config.?.vocab_size, tok.definedVocabSize()))) |msg| {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
        return;
    }
    for (tokens_val.array.items) |item| try ids.append(allocator, @intCast(request_parse.wholeNumber(item).?));

    const text = try tok.decode(allocator, ids.items);
    defer allocator.free(text);

    const result = try detokenizeResponseJson(allocator, text);
    defer allocator.free(result);

    log.debug("POST /detokenize -> {d} tokens -> {d} chars\n", .{ ids.items.len, text.len });
    try http_conn.sendResponse(stream, "200 OK", "application/json", result);
}

/// `{"content": <text>}` with the text escaped by the SHARED escaper.
///
/// This handler used to hand-roll a five-character escape table and pass every
/// other byte through raw, so any token whose bytes are below 0x20 produced a
/// body no JSON parser accepts — found live 2026-08-04 detokenizing single ids
/// while cross-checking a vocabulary. Same class as the control-byte rule on
/// the chat render path: a decoded token is arbitrary bytes, so it goes through
/// `appendJsonString`, never a local switch.
fn detokenizeResponseJson(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var result = std.ArrayList(u8).empty;
    errdefer result.deinit(allocator);
    try result.appendSlice(allocator, "{\"content\":");
    try json_text.appendJsonString(allocator, &result, text);
    try result.append(allocator, '}');
    return result.toOwnedSlice(allocator);
}

const GaugeSamplerCtx = struct {
    metrics: *instr.Metrics,
    scheduler: *scheduler_mod.Scheduler,
    bw: ?*GaugeBwState = null,
};

const GaugeBwState = struct {
    prev_step_bytes: u64 = 0,
    prev_step_ns: u64 = 0,
    ssd: instr.SsdRateTracker = .{},
};

/// Sample instantaneous system/queue state into the gauges. Non-blocking
/// syscalls plus a brief scheduler-counter lock. Called by the sampler thread.
/// Returns true while the scheduler or background warm has active work.
fn sampleGauges(ctx: GaugeSamplerCtx, reset_clock_baseline: bool) bool {
    var local_bw: GaugeBwState = .{};
    const bw = ctx.bw orelse &local_bw;
    // System gauges (non-blocking syscalls).
    ctx.metrics.gpu_utilization_pct.set(@as(u64, metrics.getGpuPct()));
    if (reset_clock_baseline) {
        gpu_clock_live.resetBaseline();
        ctx.metrics.gpu_clock_mhz.set(0);
    } else {
        ctx.metrics.gpu_clock_mhz.set(gpu_clock_live.sampleMhz());
    }
    ctx.metrics.memory_mb.set(@as(u64, metrics.getAppMemFootprintMb()));
    // The two halves of the GPU allocators (MLX's and the engine's), so `memory_mb`'s gap has a name.
    const mlx_active = gpu_mem.activeBytes();
    const mlx_cache = gpu_mem.cacheBytes();
    ctx.metrics.mlx_active_bytes.set(@as(u64, mlx_active));
    ctx.metrics.mlx_cache_bytes.set(@as(u64, mlx_cache));
    // qwen4 n-gram table warm (F8) — same lock-free published-atomic pattern.
    const warm_bytes = arch_serve.warmBytes(.monotonic);
    const warm_total = arch_serve.warmTotal(.monotonic);
    ctx.metrics.ngram_warm_bytes.set(warm_bytes);

    // The queue: the scheduler's own three counts plus active-work state, under a brief lock.
    const gs = ctx.scheduler.gaugeState();
    const phases = gs.phases;
    ctx.metrics.setPhases(phases);
    const running = phases.running();
    const waiting = phases.pending;

    // Prompt-token counters and the prefill-time histogram only advance at request COMPLETION, so a long prefill
    // was invisible: GPU pinned, decode reading 0, prefill reading "—". These gauges move per prefill chunk and
    // return to 0 the moment the prefill ends.
    ctx.metrics.prefill_tokens_live.set(ctx.scheduler.inflight_prefill_tokens.load(.monotonic));
    ctx.metrics.prefill_tokens_expected.set(ctx.scheduler.inflight_prefill_expected.load(.monotonic));
    // The admission cap never changes after init; publishing it here (with the other gauges) keeps
    // /metrics.json's `max_concurrent` in step with the queue counts beside it.
    ctx.metrics.max_concurrent.set(ctx.scheduler.max_concurrent);

    // Effective decode memory bandwidth over the latest active window (`Δbytes / Δns`), plus live measured SSD read rate.
    const cur_step_bytes = ctx.metrics.decode_step_bytes_total.load();
    const cur_step_ns = ctx.metrics.decode_step_ns_total.load();
    const exp_snap = expert_stats.shared().process.snapshot();
    const mono_ms = io_util.nowMsMonotonic(ctx.scheduler.io);

    var sample_eff_bw_mbps: u64 = 0;
    if (cur_step_ns > bw.prev_step_ns and cur_step_bytes >= bw.prev_step_bytes) {
        sample_eff_bw_mbps = instr.effectiveBwMbps(cur_step_bytes - bw.prev_step_bytes, cur_step_ns - bw.prev_step_ns);
    }
    if (sample_eff_bw_mbps > 0) {
        ctx.metrics.decode_eff_bw_mbps.set(sample_eff_bw_mbps);
    } else if (phases.decoding == 0) {
        ctx.metrics.decode_eff_bw_mbps.set(0);
    }
    const sample_ssd_mbps = bw.ssd.sample(
        exp_snap.ssd_read_bytes,
        exp_snap.engines,
        exp_snap.forwards,
        running,
        mono_ms,
        reset_clock_baseline,
    );
    ctx.metrics.ssd_read_mbps.set(sample_ssd_mbps);
    bw.prev_step_bytes = cur_step_bytes;
    bw.prev_step_ns = cur_step_ns;

    metrics_history.process.push(ctx.scheduler.io, .{
        .t_ms = io_util.nowMs(ctx.scheduler.io),
        .gen_tokens = ctx.metrics.generation_tokens_live.load(),
        .prefill_tokens = ctx.metrics.prefill_tokens_live.load(),
        .mlx_active = mlx_active,
        .mlx_cache = mlx_cache,
        .memory_mb = @intCast(@min(ctx.metrics.memory_mb.load(), std.math.maxInt(u32))),
        .gpu_pct = @intCast(@min(ctx.metrics.gpu_utilization_pct.load(), 100)),
        .gpu_mhz = @intCast(@min(ctx.metrics.gpu_clock_mhz.load(), std.math.maxInt(u16))),
        .running = @intCast(@min(running, std.math.maxInt(u16))),
        .waiting = @intCast(@min(waiting, std.math.maxInt(u16))),
        .prefilling = @intCast(@min(phases.prefilling, std.math.maxInt(u16))),
        .batched = @intCast(@min(ctx.metrics.batched_group_size.load(), std.math.maxInt(u16))),
        .eff_bw_mbps = @intCast(@min(sample_eff_bw_mbps, std.math.maxInt(u32))),
        .ssd_read_mbps = @intCast(@min(sample_ssd_mbps, std.math.maxInt(u32))),
    });
    return gs.busy or running > 0 or waiting > 0 or (warm_total > 0 and warm_bytes < warm_total);
}

const IdleEvictCtx = struct {
    scheduler: *scheduler_mod.Scheduler,
    /// `--idle-evict-secs`, in ms.
    window_ms: i64,
    /// Dedicated stop flag, for the same reason `GaugeSamplerCtx` has one:
    /// gating on `scheduler.shutdown` would never be observed, because
    /// `scheduler.deinit()` (which sets it) is the FIRST-registered defer and
    /// runs LAST, after this thread's join. Worse here than for the sampler —
    /// a sweep blocked inside `unloadModel` is waiting on the inference thread,
    /// and `deinit` only rescues orphaned unload requests AFTER joining it, so
    /// a join placed inside `deinit` would hang forever.
    stop: *std.atomic.Value(bool),
};

/// `--idle-evict-secs`: unload models that have served nothing for the window.
///
/// Goes through `Scheduler.unloadModelIfIdle`, the same path
/// `POST /v1/unload-model` uses, so the eviction itself is unchanged and
/// nothing here touches mlx directly.
fn idleEvictLoop(ctx: IdleEvictCtx) void {
    const sch = ctx.scheduler;
    const tick_ms = sched_policy.idleEvictTickMs(ctx.window_ms);
    while (true) {
        // One victim per sweep. `unloadModelIfIdle` blocks on the inference
        // thread, so holding the registry mutex across it would stall every
        // request; the next pass takes anything else that has gone idle.
        var victim: ?*model_registry_mod.LoadedModel = null;
        var idle_ms: i64 = 0;
        var bytes: u64 = 0;
        {
            sch.registry.mutex.lockUncancelable(sch.io);
            defer sch.registry.mutex.unlock(sch.io);
            while (true) {
                if (ctx.stop.load(.acquire)) return;
                const now_ms = io_util.nowMsMonotonic(sch.io);
                const scan = sch.registry.idleEvictScanLocked(now_ms, ctx.window_ms);
                if (scan.victim) |v| {
                    victim = v;
                    idle_ms = now_ms - v.last_used_ms.load(.acquire);
                    bytes = v.bytes_resident;
                    break;
                }
                // `state_cond` broadcasts on model load, final refcount release, and shutdown.
                if (sched_policy.idleEvictWaitMs(scan.min_remaining_ms, tick_ms)) |wait_ms| {
                    if (wait_ms > 0) {
                        sch.registry.state_cond.waitTimeout(sch.io, &sch.registry.mutex, .{ .duration = .{
                            .raw = .fromMilliseconds(wait_ms),
                            .clock = .awake,
                        } }) catch {};
                    }
                } else {
                    sch.registry.state_cond.waitUncancelable(sch.io, &sch.registry.mutex);
                }
            }
        }

        if (victim) |entry| {
            log.info("[registry] idle-evicting model id={s} ({d:.2} GB resident, idle {d}s)\n", .{
                entry.id,
                @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0),
                @divTrunc(idle_ms, 1000),
            });
            // Age and refcount are re-checked under the mutex inside, so a
            // request arriving since the pick cancels the eviction instead of
            // pinning the model in `.evicting` behind a live stream.
            sch.unloadModelIfIdle(entry.id, ctx.window_ms) catch |err| {
                log.warn("[registry] idle eviction failed for {s}: {t}\n", .{ entry.id, err });
            };
        }
    }
}

fn resetGaugeSampler() void {
    server_state.gauge_sampler.reset();
}

/// Starts the gauge sampler once, from `--metrics` at boot or from `POST /metrics/enable`, whichever gets
/// there first. A no-op while metrics are off, before the scheduler exists, and after shutdown began.
fn startGaugeSampler() !void {
    const m = instr.current() orelse return;
    const sch = server_state.global_scheduler orelse return;
    try server_state.gauge_sampler.start(sch.io, gaugeSamplerLoop, GaugeSamplerCtx{ .metrics = m, .scheduler = sch });
}

fn stopGaugeSampler() void {
    server_state.gauge_sampler.stop();
}

/// Adaptive gauge sampler: ticks every 2 s while work is active (+ 10 s cooldown) or a `/metrics*` scrape
/// arrived within 15 s, and parks on a condition variable at 0 wakeups/s otherwise. Dedicated stop flag
/// avoids a LIFO deadlock with `scheduler.deinit()`.
fn gaugeSamplerLoop(ctx: GaugeSamplerCtx, gate: *server_state.GaugeSampler) void {
    const io = ctx.scheduler.io;
    ctx.metrics.gpu_clock_max_mhz.set(gpu_clock_live.maxMhz());
    ctx.metrics.soc_peak_mem_bw_gbps.set(instr.detectSocPeakMemBandwidthGbps());
    var bw_state: GaugeBwState = .{};
    var loop_ctx = ctx;
    loop_ctx.bw = &bw_state;
    var seen_activity = gate.activitySeq();
    var seen_scrape = gate.scrapeSeq();
    var seen_wake: u64 = 0;

    // Sample once immediately so the panel / Grafana show real values from the first scrape.
    var work_active = sampleGauges(loop_ctx, false);
    var now_ms = io_util.nowMsMonotonic(io);
    var last_work_ms: ?i64 = if (work_active) now_ms else null;
    var last_sample_ms: ?i64 = now_ms;
    gate.noteSampled(now_ms);

    while (true) {
        seen_scrape = gate.scrapeSeq();
        const wait_ms = server_state.GaugeSamplerPolicy.nextWaitMs(work_active, now_ms, last_work_ms, gate.lastScrapeMs());
        const prev_activity = seen_activity;
        if (!gate.waitNext(wait_ms, &seen_activity, &seen_wake, &seen_scrape)) break;
        const wake_now = io_util.nowMsMonotonic(io);
        const reset_clock = server_state.GaugeSamplerPolicy.shouldResetClockBaseline(wake_now, last_sample_ms);
        work_active = sampleGauges(loop_ctx, reset_clock);
        now_ms = io_util.nowMsMonotonic(io);
        if (work_active or seen_activity != prev_activity) last_work_ms = now_ms;
        last_sample_ms = now_ms;
        gate.noteSampled(now_ms);
    }
}

// ── API-key auth helpers (used only when --api-key / g_api_key is set) ──

// ── Tests ──

const testing = std.testing;

test "detokenizeResponseJson escapes arbitrary token bytes (control-byte class)" {
    const allocator = testing.allocator;
    // A decoded token is arbitrary bytes. The old hand-rolled escaper covered
    // five characters and passed everything else through, so a single id whose
    // bytes are below 0x20 shipped a body no JSON parser accepts — live
    // 2026-08-04 while cross-checking a vocabulary id by id.
    const nasty = "a\x01b\x1fc\"d\\e\nf\tg";
    const out = try detokenizeResponseJson(allocator, nasty);
    defer allocator.free(out);
    for (out) |c| try testing.expect(c >= 0x20);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, out, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings(nasty, parsed.value.object.get("content").?.string);

    // Ordinary text is untouched apart from the quoting.
    const plain = try detokenizeResponseJson(allocator, "hello");
    defer allocator.free(plain);
    try testing.expectEqualStrings("{\"content\":\"hello\"}", plain);
}

test "textGenRejectReason: LM-less entries rejected, chat models pass" {
    // Chat-capable targets pass — resident MLX LM, embedded engines, and
    // unloaded stubs (benefit of the doubt until load).
    try std.testing.expect(textGenRejectReason(.{}) == null);
    // A READY entry with no LM resident rejects instead of crashing.
    try std.testing.expect(textGenRejectReason(.{ .has_text_lm = false }) != null);
}

test "settingsPropsJson: /props reports the prefill decode share" {
    const frag = try models_api.settingsPropsJson(testing.allocator, .{ .engine = "mlx", .kv_quant = "off", .prefill_chunk = 8192, .mtp_loaded = false, .mtp_default_on = false, .mtp_depth = 0, .mtp_adaptive = false, .max_mtp_ctx = 0, .drafter = "none", .max_concurrent = 8, .max_kv_tokens = 65_536, .reserved_tokens = 1234, .prefix_cache_mem_bytes = 0, .prefix_cache_disk_bytes = 0, .prefill_decode_share = 0.5 });
    defer testing.allocator.free(frag);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, frag[",\"settings\":".len..], .{});
    defer parsed.deinit();
    const v = parsed.value.object.get("prefill_decode_share") orelse return error.MissingShare;
    try testing.expectApproxEqAbs(@as(f64, 0.5), v.float, 1e-6);
    try testing.expectEqual(@as(i64, 8), parsed.value.object.get("max_concurrent").?.integer);
    try testing.expectEqual(@as(i64, 65_536), parsed.value.object.get("max_kv_tokens").?.integer);
    try testing.expectEqual(@as(i64, 1234), parsed.value.object.get("reserved_tokens").?.integer);
}

test "liveSessions copies the queue snapshot and stamps the effective context limit" {
    const t = std.testing;
    var sch = scheduler_mod.Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = t.io;
    sch.queue_mu = .init;
    sch.live_sessions = undefined;
    sch.live_session_count = 2;
    var row = instr.Session.init("org/live-test", .decode, 1700, 1200, 200, 4096);
    row.request_id = 42;
    row.max_tokens = 32000;
    row.elapsed_seconds = 12.5;
    row.entry_id = 7;
    sch.live_sessions[0] = row;
    sch.live_sessions[1] = instr.Session.init("org/never-loaded", .prefill, 512, 0, 0, 1024);
    sch.digest_mu = .init;
    var restored = instr.Session.init("org/live-test", .cached, 1200, 1200, 0, 2048);
    restored.entry_id = 7;
    var idle = instr.Session.init("org/live-test", .cached, 300, 300, 0, 512);
    idle.entry_id = 9;
    sch.cached_sessions[0] = restored;
    sch.cached_sessions[1] = idle;
    sch.cached_session_count = 2;
    const prev_sch = server_state.global_scheduler;
    defer server_state.global_scheduler = prev_sch;
    server_state.global_scheduler = &sch;

    const reg = try ModelRegistry.init(t.allocator, t.io, null, 1, 0, null);
    defer reg.deinit();
    const lm = try reg.registerStub("org/live-test", "/path/to/m", null);
    var cfg = std.mem.zeroes(model_mod.ModelConfig);
    lm.state = .ready;
    lm.config = &cfg;
    defer lm.config = null; // LoadedModel.deinit destroys a non-null config — detach first
    const prev_ctx = runtime_state.shared().server_config.max_context_size;
    defer runtime_state.shared().server_config.max_context_size = prev_ctx;
    runtime_state.shared().server_config.max_context_size = 8192; // manualContext wins: no GPU sizing

    var buf: [2 * instr.MAX_SESSIONS]instr.Session = undefined;
    const rows = liveSessions(reg, &buf);
    // The entry the decode row restored from is listed once, as that row.
    try t.expectEqual(@as(usize, 3), rows.len);
    try t.expectEqual(instr.Session.Phase.cached, rows[2].phase);
    try t.expectEqual(@as(u32, 300), rows[2].context_tokens);
    try t.expectEqual(@as(u32, 8192), rows[2].context_length);
    try t.expectEqualStrings("org/live-test", rows[0].model());
    try t.expectEqual(@as(u64, 42), rows[0].request_id);
    try t.expectEqual(@as(u32, 32000), rows[0].max_tokens);
    try t.expectEqual(@as(f64, 12.5), rows[0].elapsed_seconds);
    // The ready model's row carries its EFFECTIVE limit (`--ctx-size` ranks
    // above the model default, auto sizing never runs here).
    try t.expectEqual(@as(u32, 8192), rows[0].context_length);
    // An id the registry never resolved keeps 0 = unknown — a placeholder,
    // never a modeled guess — and the queue snapshot itself is untouched:
    // the reader copies, it never mutates the inference thread's rows.
    try t.expectEqual(@as(u32, 0), rows[1].context_length);
    try t.expectEqual(@as(u32, 0), sch.live_sessions[0].context_length);

    // Before `serve()` wires a scheduler: an empty slice, not a crash.
    server_state.global_scheduler = null;
    try t.expectEqual(@as(usize, 0), liveSessions(reg, &buf).len);
}

test "a streamed --vision load proves its largest image encode beside the budget, with the planned KV" {
    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, @embedFile("fixtures/model-configs/qwen4_exp.json"));
    defer cfg.deinit(std.testing.allocator);
    if (!arch_media.claimed(&cfg)) return;
    cfg.expert_streaming = true;
    const kv = bills_mlx.expertStreamingPlannedKvBytes(&cfg);
    try std.testing.expectEqual(kv, streaming_budget.expertStreamingBesideBudgetBytes(&cfg));
    cfg.expert_vision_encode_bytes = arch_media.largestImageEncodeBytes(&cfg);
    try std.testing.expect(cfg.expert_vision_encode_bytes > 0);
    try std.testing.expectEqual(kv + cfg.expert_vision_encode_bytes, streaming_budget.expertStreamingBesideBudgetBytes(&cfg));
    try std.testing.expect(!streaming_budget.ssdBudgetAdmits(32 << 30, streaming_budget.expertStreamingBesideBudgetBytes(&cfg), (32 << 30) + kv));
}

test "countRejected moves only the rejected counter, and does nothing with metrics off" {
    instr.shared().process = .{};
    defer instr.shared().process = .{};
    http.countRejected();

    _ = instr.shared().process.enable();
    const m = instr.current().?;
    http.countRejected();
    try std.testing.expectEqual(@as(u64, 1), m.requests_rejected_total.load());
    try std.testing.expectEqual(@as(u64, 0), m.requests_failed_total.load());
    try std.testing.expectEqual(@as(u64, 0), m.requests_cancelled_total.load());
}

test "acceptLoop wakes on requestShutdown without waiting out the poll timeout" {
    const t = std.testing;
    const prev = runtime_state.shared().shutdown_requested.swap(false, .acq_rel);
    defer {
        runtime_state.shared().shutdown_requested.store(prev, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    server_state.drainShutdownWakeIfNotRequested();
    accept_entered_for_test.store(false, .release);
    const t0 = blk: {
        const th = try std.Thread.spawn(.{}, acceptLoop, .{ t.allocator, t.io, @as(?*std.Io.net.Server, null) });
        errdefer {
            requestShutdown();
            th.join();
        }
        var entered: @import("test_wait.zig").Bounded = .{ .what = "the accept loop to start" };
        while (!accept_entered_for_test.load(.acquire)) try entered.tick();
        const start = io_util.nowMsMonotonic(t.io);
        requestShutdown();
        th.join();
        break :blk start;
    };
    const elapsed = io_util.nowMsMonotonic(t.io) - t0;
    try t.expect(elapsed < 500);
}

test "stopServing does not fail at 0 ms when active_conn_threads rises after the drain loop" {
    const t = std.testing;
    const prev = runtime_state.shared().shutdown_requested.swap(false, .acq_rel);
    defer {
        runtime_state.shared().shutdown_requested.store(prev, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    server_state.drainShutdownWakeIfNotRequested();
    const Hook = struct {
        var bumped = std.atomic.Value(bool).init(false);
        fn run() void {
            _ = active_conn_threads.fetchAdd(1, .acq_rel);
            bumped.store(true, .release);
        }
    };
    Hook.bumped.store(false, .release);
    after_drain_loop_for_test = Hook.run;
    defer {
        after_drain_loop_for_test = null;
        if (Hook.bumped.load(.acquire)) _ = active_conn_threads.fetchSub(1, .acq_rel);
    }
    var accept_thread: ?std.Thread = null;
    var listener: ?std.Io.net.Server = null;
    var client_thread: ?std.Thread = null;
    try t.expect(stopServing(t.io, &accept_thread, &listener, &client_thread));
}

test "serve: a launch folder the load gate refuses ends the boot with its reason, and one it admits boots as asked" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "pack");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pack/config.json", .data = "{}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pack/model.safetensors", .data = "12345" });
    const pack = try tmp.dir.realPathFileAlloc(std.testing.io, "pack", a);
    defer a.free(pack);
    const reg = try ModelRegistry.init(a, std.testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerLaunchFolder(pack);
    const launch = model_load.LoadParams{ .registry = reg, .entry = entry, .config = undefined, .tok = undefined, .chat_config = undefined, .model_dir = pack };
    var why: [512]u8 = undefined;
    try std.testing.expect(launchRefusal(launch, &why) == null);
    try std.testing.expect(reg.load_gate != null);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pack/.pull-incomplete", .data = "" });
    const reason = launchRefusal(launch, &why) orelse return error.LaunchNotRefused;
    try std.testing.expect(std.mem.indexOf(u8, reason, "did not finish") != null);
    var headless = launch;
    headless.no_initial_load = true;
    try std.testing.expect(launchRefusal(headless, &why) == null);
}

test "sampleGauges excludes queued waiting requests from requests_running" {
    const a = std.testing.allocator;
    var sch = scheduler_mod.submitTestScheduler(a, 8);
    defer sch.pending.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.decoding.deinit(a);
    var m = instr.Metrics.init();
    var lm: LoadedModel = undefined;
    lm.config = null;
    lm.handle = null;
    lm.prefix_cache = null;
    lm.reserved_tokens = std.atomic.Value(u64).init(0);
    var s0 = scheduler_mod.Slot.initForTest(std.testing.io, a, &lm);
    var s1 = scheduler_mod.Slot.initForTest(std.testing.io, a, &lm);
    var s2 = scheduler_mod.Slot.initForTest(std.testing.io, a, &lm);

    // 2 waiting in pending and 1 decoding => 1 running, 2 waiting.
    m.decode_eff_bw_mbps.set(452_500);
    try sch.pending.append(a, &s0);
    try sch.pending.append(a, &s1);
    try sch.decoding.append(a, &s2);
    try std.testing.expect(sampleGauges(.{ .metrics = &m, .scheduler = &sch }, false));
    const p1 = m.loadPhases();
    try std.testing.expectEqual(@as(u64, 1), p1.running());
    try std.testing.expectEqual(@as(u64, 2), p1.pending);
    try std.testing.expectEqual(@as(u64, 1), p1.decoding);
    try std.testing.expectEqual(@as(u64, 452_500), m.decode_eff_bw_mbps.load());

    // All requests waiting in pending => 0 running, 2 waiting, stale decode_eff_bw_mbps resets to 0.
    sch.decoding.clearRetainingCapacity();
    try std.testing.expect(sampleGauges(.{ .metrics = &m, .scheduler = &sch }, false));
    const p2 = m.loadPhases();
    try std.testing.expectEqual(@as(u64, 0), p2.running());
    try std.testing.expectEqual(@as(u64, 2), p2.pending);
    try std.testing.expectEqual(@as(u64, 0), m.decode_eff_bw_mbps.load());
}

test "sampleGauges records live eff_bw_mbps into metrics_history and drops to 0 when idle" {
    const a = std.testing.allocator;
    var sch = scheduler_mod.submitTestScheduler(a, 4);
    defer sch.pending.deinit(a);
    defer sch.prefilling.deinit(a);
    defer sch.decoding.deinit(a);
    var m = instr.Metrics.init();
    var bw: GaugeBwState = .{};

    // Seed baseline while idle: emits 0 MB/s.
    _ = sampleGauges(.{ .metrics = &m, .scheduler = &sch, .bw = &bw }, false);
    try std.testing.expectEqual(@as(u64, 0), m.decode_eff_bw_mbps.load());

    // Record active decode steps: 18.1 GB read over 40 ms => 452,500 MB/s (452.5 GB/s).
    m.recordDecodeStep(18_000_000_000, 100_000_000, 40_000_000);
    _ = sampleGauges(.{ .metrics = &m, .scheduler = &sch, .bw = &bw }, false);
    try std.testing.expectEqual(@as(u64, 452_500), m.decode_eff_bw_mbps.load());

    // Verify latest sample in metrics_history.process carries eff_bw_mbps = 452_500.
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try out.writer.writeAll("{");
    try metrics_history.process.writeSince(std.testing.io, 0, &out.writer);
    try out.writer.writeAll("}");
    const parsed_active = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    defer parsed_active.deinit();
    const h_obj = parsed_active.value.object.get("history").?.object;
    const fields = h_obj.get("fields").?.array.items;
    const rows = h_obj.get("samples").?.array.items;
    var bw_idx: ?usize = null;
    for (fields, 0..) |f, i| {
        if (std.mem.eql(u8, f.string, "eff_bw_mbps")) bw_idx = i;
    }
    try std.testing.expect(bw_idx != null);
    try std.testing.expectEqual(@as(i64, 452_500), rows[rows.len - 1].array.items[bw_idx.?].integer);

    // Subsequent idle tick with no new steps => 0 MB/s in both gauge and history ring.
    _ = sampleGauges(.{ .metrics = &m, .scheduler = &sch, .bw = &bw }, false);
    try std.testing.expectEqual(@as(u64, 0), m.decode_eff_bw_mbps.load());
    out.clearRetainingCapacity();
    try out.writer.writeAll("{");
    try metrics_history.process.writeSince(std.testing.io, 0, &out.writer);
    try out.writer.writeAll("}");
    const parsed_idle = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    defer parsed_idle.deinit();
    const idle_rows = parsed_idle.value.object.get("history").?.object.get("samples").?.array.items;
    try std.testing.expectEqual(@as(i64, 0), idle_rows[idle_rows.len - 1].array.items[bw_idx.?].integer);
}

test "requestHooksReady requires services, startup completion, arch_serve.install, and post-load readiness" {
    var sch = scheduler_mod.Scheduler.initForTest(std.testing.io, std.testing.allocator);
    try std.testing.expect(!requestHooksReady(&sch, false));
    try std.testing.expect(!requestHooksReady(&sch, true));

    sch.services = serverServices();
    try std.testing.expect(!requestHooksReady(&sch, false));
    try std.testing.expect(!requestHooksReady(&sch, true));

    sch.startup.started.store(true, .release);
    try std.testing.expect(!requestHooksReady(&sch, false));
    try std.testing.expect(!requestHooksReady(&sch, true));

    arch_serve.install(0);
    defer arch_serve.uninstall();
    try std.testing.expect(!requestHooksReady(&sch, false));
    try std.testing.expect(requestHooksReady(&sch, true));
}

test "serve keeps arch_serve installed until stopServing and scheduler.deinit finish" {
    const a = std.testing.allocator;
    const prev_shutdown = runtime_state.shared().shutdown_requested.swap(false, .acq_rel);
    const prev_cfg = runtime_state.shared().server_config;
    const prev_host = server_state.listen_host;
    const prev_port = server_state.listen_port;
    const prev_hook = after_drain_loop_for_test;
    defer {
        after_drain_loop_for_test = prev_hook;
        runtime_state.shared().server_config = prev_cfg;
        server_state.listen_host = prev_host;
        server_state.listen_port = prev_port;
        runtime_state.shared().shutdown_requested.store(prev_shutdown, .release);
        server_state.drainShutdownWakeIfNotRequested();
        if (arch_serve.isInstalled()) arch_serve.uninstall();
    }
    server_state.drainShutdownWakeIfNotRequested();

    const Probe = struct {
        var installed_during_stop: bool = false;
        var scheduler_live_during_stop: bool = false;

        fn dummyClient() anyerror!std.Thread {
            return error.ShouldNotStartClient;
        }
        fn failOnReady(_: u16) anyerror!std.Thread {
            return error.TestAbortAfterInstall;
        }
        fn afterDrain() void {
            installed_during_stop = arch_serve.isInstalled();
            scheduler_live_during_stop = server_state.global_scheduler != null;
        }
    };
    Probe.installed_during_stop = false;
    Probe.scheduler_live_during_stop = false;
    after_drain_loop_for_test = Probe.afterDrain;

    var reg = try ModelRegistry.init(a, std.testing.io, null, 2, 0, null);
    defer reg.deinit();
    var stub = try model_load.headlessStubCpuState(a);
    defer model_load.freeCpuState(a, &stub);
    const entry = try reg.registerStub("tiny", "serve-uninstall-stub", 64 << 20);
    try reg.setDefault("tiny");

    const load_params = model_load.LoadParams{
        .registry = reg,
        .entry = entry,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = "",
        .no_initial_load = true,
        .load_vision = false,
        .warmup_eager = false,
    };
    const cfg = server_state.ServerConfig{
        .embedded_client = &Probe.dummyClient,
        .on_ready = &Probe.failOnReady,
        .test_skip_warm = true,
    };

    try expectError(error.TestAbortAfterInstall, serve(std.testing.io, a, load_params, stub.config, "127.0.0.1", 0, cfg));
    try std.testing.expect(Probe.scheduler_live_during_stop);
    try std.testing.expect(Probe.installed_during_stop);
    try std.testing.expect(!arch_serve.isInstalled());
}

test "M-17: spawnConnection caps concurrent connection threads and rejects excess with 503" {
    const t = std.testing;
    const saved_active = active_conn_threads.swap(256, .acq_rel);
    defer {
        // If an un-capped implementation spawned a thread, wait briefly for it to drain after socket close.
        active_conn_threads.store(saved_active, .release);
    }

    var sv: [2]std.posix.fd_t = undefined;
    try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);

    spawnConnection(t.allocator, t.io, .{ .socket = .{ .handle = sv[0], .address = undefined } });

    const observed_active = activeConnections();
    var pfd = [_]std.posix.pollfd{.{ .fd = sv[1], .events = std.posix.POLL.IN, .revents = 0 }};
    var buf: [1024]u8 = undefined;
    var n_read: usize = 0;
    while (n_read < buf.len) {
        const ready = std.posix.poll(&pfd, 200) catch break;
        if (ready <= 0) break;
        const rc = std.c.read(sv[1], buf[n_read..].ptr, buf.len - n_read);
        if (rc <= 0) break;
        n_read += @intCast(rc);
    }
    const reply = buf[0..n_read];
    try t.expectEqual(@as(u32, 256), observed_active);
    try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 503 Service Unavailable\r\n"));
    try t.expect(std.mem.indexOf(u8, reply, "Retry-After: 1\r\n") != null);
    try t.expect(std.mem.indexOf(u8, reply, "too many concurrent connections") != null);
}

test "cache import authenticates and admits the declared bytes before reading the body" {
    const t = std.testing;
    var sch = scheduler_mod.Scheduler.initForTest(t.io, t.allocator);
    sch.registry = try ModelRegistry.init(t.allocator, t.io, null, 1, 0, null);
    defer sch.registry.deinit();
    sch.in_flight = 0;
    sch.queue_mu = .init;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("transfer", &digest, .{});
    var rt: adaptive.Runtime = undefined;
    rt.init(&sch, .{ .transfer_key = try transfer.TransferKey.init(digest, null, null) });
    defer rt.manager.deinit(t.io);
    const saved = adaptive.currentPtr().*;
    adaptive.currentPtr().* = &rt;
    defer adaptive.currentPtr().* = saved;
    for ([_]bool{ false, true }) |authenticated| {
        var wire: http_conn.TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        _ = std.posix.system.shutdown(wire.peer, std.posix.SHUT.WR);
        var buf: [http_conn.MAX_HEAD_BYTES]u8 = undefined;
        const header = try std.fmt.bufPrint(&buf, "POST /v1/cache/import HTTP/1.1\r\nAuthorization: Bearer {s}\r\nX-Session-Key: test\r\nContent-Length: 67108864\r\n\r\n", .{if (authenticated) @as([]const u8, "transfer") else "invalid"});
        try handleTransfer(t.allocator, &wire.conn, .{ .buf = &buf, .header_end = header.len, .total_read = header.len }, "/v1/cache/import");
        var reply: [1024]u8 = undefined;
        const response = wire.read(&reply);
        try t.expect(std.mem.startsWith(u8, response, if (authenticated) @as([]const u8, "HTTP/1.1 409") else "HTTP/1.1 401"));
        if (authenticated) try t.expect(std.mem.indexOf(u8, response, "identity_pending") != null);
    }
}

test "issue #1155: --alias routes and echoes aliased served model ID across all OpenAI, Anthropic, Responses, Gemini, /v1/models, and /props endpoints" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "beamster/OrigPack");
    try tmp.dir.writeFile(io, .{
        .sub_path = "beamster/OrigPack/config.json",
        .data = "{\"model_type\":\"qwen4_exp\",\"max_position_embeddings\":32768}",
    });
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_path = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const model_dir = try std.fmt.allocPrint(a, "{s}/beamster/OrigPack", .{root_path});
    defer a.free(model_dir);

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena_state.allocator(), &.{"<|im_end|>"});
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 0, .max_position_embeddings = 32768 };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = "<|im_end|>", .add_bos_token = false, .allocator = a };

    const reg = try ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();
    const alias_id = "openai/gpt-4o";
    const lm = try reg.registerLaunchFolderWithAlias(model_dir, alias_id);
    try reg.setDefault(lm.id);
    lm.config = &cfg;
    lm.tokenizer = &tok;
    lm.chat_config = &chat_cfg;
    lm.state = .ready;
    defer {
        lm.config = null;
        lm.tokenizer = null;
        lm.chat_config = null;
        lm.state = .unloaded;
    }

    var sch = scheduler_mod.submitTestScheduler(a, 2);
    sch.registry = reg;
    defer {
        sch.deinitCleanupQueueForTest();
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const prev_sch = server_state.global_scheduler;
    const prev_reg = server_state.global_registry;
    const prev_ctx = runtime_state.shared().server_config.max_context_size;
    server_state.global_scheduler = &sch;
    server_state.global_registry = reg;
    runtime_state.shared().server_config.max_context_size = 4096;
    defer {
        server_state.global_scheduler = prev_sch;
        server_state.global_registry = prev_reg;
        runtime_state.shared().server_config.max_context_size = prev_ctx;
    }

    const Driver = struct {
        sch: *scheduler_mod.Scheduler,
        abort: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            while (self.sch.pending.items.len == 0) {
                if (self.abort.load(.acquire)) {
                    self.sch.queue_mu.unlock(self.sch.io);
                    return;
                }
                self.sch.queue_cond.waitUncancelable(self.sch.io, &self.sch.queue_mu);
            }
            const slot = self.sch.pending.orderedRemove(0);
            self.sch.queue_mu.unlock(self.sch.io);
            slot.prompt_tokens = 4;
            slot.cached_tokens = 0;
            slot.completion_tokens = 2;
            slot.pushToken('O');
            slot.pushToken('K');
            slot.markFinished("stop");
        }
        fn shutdown(self: *@This()) void {
            self.abort.store(true, .release);
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            self.sch.queue_cond.broadcast(self.sch.io);
            self.sch.queue_mu.unlock(self.sch.io);
        }
    };

    const runHttp = struct {
        fn call(alloc: std.mem.Allocator, test_io: std.Io, raw_req: []const u8) ![]u8 {
            var sv: [2]std.posix.fd_t = undefined;
            try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
            defer _ = std.c.close(sv[1]);
            const wide: c_int = 256 * 1024;
            _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
            _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
            var sent: usize = 0;
            while (sent < raw_req.len) {
                const n = std.c.write(sv[1], raw_req[sent..].ptr, raw_req.len - sent);
                try t.expect(n > 0);
                sent += @intCast(n);
            }
            _ = std.posix.system.shutdown(sv[1], std.posix.SHUT.WR);
            var conn: http_conn.Conn = undefined;
            http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, test_io);
            {
                defer _ = std.c.close(sv[0]);
                try handleConnection(alloc, &conn);
            }
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(alloc);
            var buf: [4096]u8 = undefined;
            while (true) {
                const n = std.c.read(sv[1], &buf, buf.len);
                if (n <= 0) break;
                try out.appendSlice(alloc, buf[0..@intCast(n)]);
            }
            return out.toOwnedSlice(alloc);
        }
    }.call;

    // 1. Full HTTP routing via handleConnection: /v1/models, /v1/models/{alias} (verbatim and %2F),
    //    /props?model=..., and 404 on replaced original id across /v1/models/{id}, chat, and Gemini.
    {
        const raw = try runHttp(a, io, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK"));
        const body = raw[(std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MissingBody) + 4 ..];
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        try t.expectEqualStrings(alias_id, parsed.value.object.get("data").?.array.items[0].object.get("id").?.string);
    }
    for ([_][]const u8{
        "GET /v1/models/openai/gpt-4o HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "GET /v1/models/openai%2Fgpt-4o HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    }) |req| {
        const raw = try runHttp(a, io, req);
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK"));
        const body = raw[(std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MissingBody) + 4 ..];
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        try t.expectEqualStrings(alias_id, parsed.value.object.get("id").?.string);
    }
    {
        const raw = try runHttp(a, io, "GET /v1/models/OrigPack HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 404 Not Found"));
        try t.expect(std.mem.indexOf(u8, raw, "model_not_found") != null);
    }
    {
        const raw = try runHttp(a, io, "GET /props?model=openai%2Fgpt-4o HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK"));
        try t.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: openai/gpt-4o\r\n") != null);
        const body = raw[(std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MissingBody) + 4 ..];
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        try t.expectEqualStrings(alias_id, parsed.value.object.get("default_generation_settings").?.object.get("model").?.string);
    }
    {
        const body = "{\"model\":\"OrigPack\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const req = try std.fmt.allocPrint(a, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer a.free(req);
        const raw = try runHttp(a, io, req);
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 404 Not Found"));
        try t.expect(std.mem.indexOf(u8, raw, "model_not_found") != null);
    }
    {
        const body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}]}";
        const req = try std.fmt.allocPrint(a, "POST /v1beta/models/OrigPack:generateContent HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer a.free(req);
        const raw = try runHttp(a, io, req);
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 404 Not Found"));
    }

    // 2. Every generative & count-tokens surface reports the alias in its response model field and X-Sushi-Model header.
    const Surface = enum { chat, completions, messages, messages_count_tokens, responses, gemini_gen, gemini_count };
    for ([_]Surface{ .chat, .completions, .messages, .messages_count_tokens, .responses, .gemini_gen, .gemini_count }) |surf| {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        const wide: c_int = 256 * 1024;
        _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
        _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
        var conn: http_conn.Conn = undefined;
        http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, io);

        const needs_driver = surf != .messages_count_tokens and surf != .gemini_count;
        var driver = Driver{ .sch = &sch };
        const th: ?std.Thread = if (needs_driver) try std.Thread.spawn(.{}, Driver.run, .{&driver}) else null;
        const call_res = switch (surf) {
            .chat => chat_completions.handleChatCompletions(a, &conn, "{\"model\":\"openai/gpt-4o\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", lm),
            .completions => completions.handleCompletions(a, &conn, "{\"model\":\"openai/gpt-4o\",\"max_tokens\":8,\"prompt\":\"hi\"}", lm),
            .messages => anthropic.handleAnthropicMessages(a, &conn, "{\"model\":\"openai/gpt-4o\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", lm),
            .messages_count_tokens => anthropic.handleAnthropicCountTokens(a, &conn, "{\"model\":\"openai/gpt-4o\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", lm),
            .responses => responses_api.handleResponses(a, &conn, "{\"model\":\"openai/gpt-4o\",\"input\":\"hi\",\"store\":false,\"max_output_tokens\":8}", lm, .{}),
            .gemini_gen => gemini_api.handleGemini(a, &conn, "/v1beta/models/openai/gpt-4o:generateContent", "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"maxOutputTokens\":8}}", lm, .generate),
            .gemini_count => gemini_api.handleGemini(a, &conn, "/v1beta/models/openai%2Fgpt-4o:countTokens", "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}]}", lm, .count_tokens),
        };
        if (th) |thread| {
            driver.shutdown();
            _ = std.c.close(sv[0]);
            thread.join();
        } else {
            _ = std.c.close(sv[0]);
        }
        try call_res;

        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &buf, buf.len);
            if (n <= 0) break;
            try raw.appendSlice(a, buf[0..@intCast(n)]);
        }
        try t.expect(std.mem.startsWith(u8, raw.items, "HTTP/1.1 200 OK"));
        try t.expect(std.mem.indexOf(u8, raw.items, "X-Sushi-Model: openai/gpt-4o\r\n") != null);
        const body = raw.items[(std.mem.indexOf(u8, raw.items, "\r\n\r\n") orelse return error.MissingBody) + 4 ..];
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        switch (surf) {
            .chat, .completions, .messages, .responses => {
                try t.expectEqualStrings(alias_id, parsed.value.object.get("model").?.string);
            },
            .gemini_gen => {
                try t.expectEqualStrings(alias_id, parsed.value.object.get("modelVersion").?.string);
            },
            .messages_count_tokens => {
                try t.expect(parsed.value.object.get("input_tokens") != null);
            },
            .gemini_count => {
                try t.expect(parsed.value.object.get("totalTokens") != null);
            },
        }
    }

    // 3. Alias containing JSON-special quote characters escapes cleanly in response JSON and X-Sushi-Model.
    const quoted_alias = "org/model\"quoted";
    _ = try reg.registerLaunchFolderWithAlias(model_dir, quoted_alias);
    for ([_]Surface{ .chat, .completions, .messages, .responses, .gemini_gen }) |surf| {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        const wide: c_int = 256 * 1024;
        _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
        _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
        var conn: http_conn.Conn = undefined;
        http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, io);

        var driver = Driver{ .sch = &sch };
        const thread = try std.Thread.spawn(.{}, Driver.run, .{&driver});
        const call_res = switch (surf) {
            .chat => chat_completions.handleChatCompletions(a, &conn, "{\"model\":\"org/model\\\"quoted\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", lm),
            .completions => completions.handleCompletions(a, &conn, "{\"model\":\"org/model\\\"quoted\",\"max_tokens\":8,\"prompt\":\"hi\"}", lm),
            .messages => anthropic.handleAnthropicMessages(a, &conn, "{\"model\":\"org/model\\\"quoted\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", lm),
            .responses => responses_api.handleResponses(a, &conn, "{\"model\":\"org/model\\\"quoted\",\"input\":\"hi\",\"store\":false,\"max_output_tokens\":8}", lm, .{}),
            .gemini_gen => gemini_api.handleGemini(a, &conn, "/v1beta/models/org%2Fmodel%22quoted:generateContent", "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"maxOutputTokens\":8}}", lm, .generate),
            else => unreachable,
        };
        driver.shutdown();
        _ = std.c.close(sv[0]);
        thread.join();
        try call_res;

        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = std.c.read(sv[1], &buf, buf.len);
            if (n <= 0) break;
            try raw.appendSlice(a, buf[0..@intCast(n)]);
        }
        try t.expect(std.mem.startsWith(u8, raw.items, "HTTP/1.1 200 OK"));
        try t.expect(std.mem.indexOf(u8, raw.items, "X-Sushi-Model: org/model\"quoted\r\n") != null);
        const body = raw.items[(std.mem.indexOf(u8, raw.items, "\r\n\r\n") orelse return error.MissingBody) + 4 ..];
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        if (surf == .gemini_gen) {
            try t.expectEqualStrings(quoted_alias, parsed.value.object.get("modelVersion").?.string);
        } else {
            try t.expectEqualStrings(quoted_alias, parsed.value.object.get("model").?.string);
        }
    }
}

test "GET /health returns 503 tp_lost when tp.isLost() is true and 200 OK after reset" {
    const t = std.testing;
    const tp = @import("tp.zig");
    const prev_hook = tp.swapOnLostHook(null);
    defer tp.setOnLostHook(prev_hook);
    defer tp.deinit();

    const prev_reg = server_state.global_registry;
    const reg = try ModelRegistry.init(t.allocator, t.io, null, 1, 0, null);
    defer reg.deinit();
    server_state.global_registry = reg;
    defer server_state.global_registry = prev_reg;

    boot_gate.process.open(t.io);

    const probeHealth = struct {
        fn call(a: std.mem.Allocator, io: std.Io) ![]u8 {
            var sv: [2]std.posix.fd_t = undefined;
            if (std.c.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
            defer _ = std.c.close(sv[1]);
            const req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
            _ = std.c.write(sv[1], req.ptr, req.len);
            _ = std.c.shutdown(sv[1], std.c.SHUT.WR);
            {
                var conn: http_conn.Conn = undefined;
                http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, io);
                defer conn.close();
                try handleConnection(a, &conn);
            }
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(a);
            var buf: [1024]u8 = undefined;
            while (true) {
                const n = std.c.read(sv[1], &buf, buf.len);
                if (n <= 0) break;
                try out.appendSlice(a, buf[0..@intCast(n)]);
            }
            return out.toOwnedSlice(a);
        }
    }.call;

    tp.shared().size = 2;
    tp.shared().rank = 1;
    tp.markLost();
    const lost_resp = try probeHealth(t.allocator, t.io);
    defer t.allocator.free(lost_resp);
    try t.expect(std.mem.startsWith(u8, lost_resp, "HTTP/1.1 503 Service Unavailable\r\n"));
    try t.expect(std.mem.indexOf(u8, lost_resp, "{\"status\":\"error\",\"reason\":\"tp_lost\"}") != null);

    // Planned leave (`tp.cancelLink()` -> `tp.leaving() == true`) must NOT report 503 tp_lost.
    tp.cancelLink();
    const leaving_resp = try probeHealth(t.allocator, t.io);
    defer t.allocator.free(leaving_resp);
    try t.expect(std.mem.startsWith(u8, leaving_resp, "HTTP/1.1 200 OK\r\n"));
    try t.expect(std.mem.indexOf(u8, leaving_resp, "{\"status\":\"ok\"}") != null);

    tp.deinit();
    const ok_resp = try probeHealth(t.allocator, t.io);
    defer t.allocator.free(ok_resp);
    try t.expect(std.mem.startsWith(u8, ok_resp, "HTTP/1.1 200 OK\r\n"));
    try t.expect(std.mem.indexOf(u8, ok_resp, "{\"status\":\"ok\"}") != null);
}

test "leader onTpLost wakes acceptLoop cleanly, latches tp_lost_shutdown, and guards leaving/SIGTERM" {
    const t = std.testing;
    const tp = @import("tp.zig");
    const shut = &runtime_state.shared().shutdown_requested;
    const prev_shutdown = shut.swap(false, .acq_rel);
    const prev_tp_lost = tp_lost_shutdown.swap(false, .acq_rel);
    const prev_adaptive_tp = runtime_state.shared().adaptive_tp;
    const prev_hook = tp.swapOnLostHook(null);
    defer {
        tp.setOnLostHook(prev_hook);
        tp.deinit();
        runtime_state.shared().adaptive_tp = prev_adaptive_tp;
        tp_lost_shutdown.store(prev_tp_lost, .release);
        shut.store(prev_shutdown, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    runtime_state.shared().adaptive_tp = false;
    server_state.drainShutdownWakeIfNotRequested();

    // 0. Adaptive TP mode (`runtime_state.shared().adaptive_tp`) must NOT terminate the server even during formation/teardown.
    runtime_state.shared().adaptive_tp = true;
    tp.shared().size = 2;
    tp.shared().rank = 0;
    onTpLost();
    try t.expect(!shut.load(.acquire));
    try t.expect(!tp_lost_shutdown.load(.acquire));
    tp.deinit();
    runtime_state.shared().adaptive_tp = false;

    // 1. Planned leave (`tp.cancelLink`) must NOT trigger shutdown or tp_lost_shutdown.
    tp.shared().size = 2;
    tp.shared().rank = 0;
    tp.cancelLink();
    onTpLost();
    try t.expect(!shut.load(.acquire));
    try t.expect(!tp_lost_shutdown.load(.acquire));
    tp.deinit();

    // 2. Planned shutdown (`tp.markShutdown`) must NOT trigger tp_lost_shutdown.
    tp.shared().size = 2;
    tp.shared().rank = 0;
    tp.markShutdown();
    onTpLost();
    try t.expect(!shut.load(.acquire));
    try t.expect(!tp_lost_shutdown.load(.acquire));
    tp.deinit();

    // 3. SIGTERM already set shutdown_requested: onTpLost must NOT flip tp_lost_shutdown.
    shut.store(true, .release);
    tp.shared().size = 2;
    tp.shared().rank = 0;
    onTpLost();
    try t.expect(!tp_lost_shutdown.load(.acquire));
    tp.deinit();
    shut.store(false, .release);
    server_state.drainShutdownWakeIfNotRequested();

    // 4. Live leader link loss wakes acceptLoop promptly and latches tp_lost_shutdown.
    tp.setOnLostHook(&onTpLost);
    tp.shared().size = 2;
    tp.shared().rank = 0;
    accept_entered_for_test.store(false, .release);
    const t0 = blk: {
        const th = try std.Thread.spawn(.{}, acceptLoop, .{ t.allocator, t.io, @as(?*std.Io.net.Server, null) });
        errdefer {
            requestShutdown();
            th.join();
        }
        var entered: @import("test_wait.zig").Bounded = .{ .what = "the accept loop to start for TpLost" };
        while (!accept_entered_for_test.load(.acquire)) try entered.tick();
        const start = io_util.nowMsMonotonic(t.io);
        tp.markLostWith(error.JacclQpErrorState, "lead");
        th.join();
        break :blk start;
    };
    const elapsed = io_util.nowMsMonotonic(t.io) - t0;
    try t.expect(elapsed < 500);
    try t.expect(shut.load(.acquire));
    try t.expect(tp_lost_shutdown.load(.acquire));
    try t.expectEqual(@as(?anyerror, error.JacclQpErrorState), tp.firstLostError());
}

test "POST /v1/models/delete: validates request, enforces origin/HF/root guards before unload, and deletes by id, alias, and path" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "root/org/PackA");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/org/PackA/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "root/org/PackA/model.safetensors", .data = "0123456789" });
    try tmp.dir.createDirPath(io, "root/AliasedPack");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/AliasedPack/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "root/AliasedPack/model.safetensors", .data = "abcd" });
    try tmp.dir.createDirPath(io, "root/ByPathPack");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/ByPathPack/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "root/ByPathPack/model.safetensors", .data = "wxyz" });
    try tmp.dir.createDirPath(io, "outside/ReadyOutside");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/ReadyOutside/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/ReadyOutside/model.safetensors", .data = "1234" });

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const root_path = try std.fmt.allocPrint(a, "{s}/root", .{base});
    defer a.free(root_path);
    const pack_a_path = try std.fmt.allocPrint(a, "{s}/root/org/PackA", .{base});
    defer a.free(pack_a_path);
    const alias_path = try std.fmt.allocPrint(a, "{s}/root/AliasedPack", .{base});
    defer a.free(alias_path);
    const by_path = try std.fmt.allocPrint(a, "{s}/root/ByPathPack", .{base});
    defer a.free(by_path);
    const outside_path = try std.fmt.allocPrint(a, "{s}/outside/ReadyOutside", .{base});
    defer a.free(outside_path);

    const settings_json = try std.fmt.allocPrint(a, "{{\"server\":{{\"models_dir\":\"{s}\"}}}}", .{root_path});
    defer a.free(settings_json);
    try tmp.dir.writeFile(io, .{ .sub_path = "settings.json", .data = settings_json });
    const settings_path = try std.fmt.allocPrint(a, "{s}/settings.json", .{base});
    defer a.free(settings_path);

    const reg = try ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();
    reg.settings_path = settings_path;
    const e_a = try reg.registerStubWithArch("org/PackA", pack_a_path, 10, "mistral5");
    e_a.bytes_total = 42;
    _ = try reg.registerLaunchFolderWithAlias(alias_path, "custom/alias");
    _ = try reg.registerStubWithArch("ByPathPack", by_path, 4, "mistral5");
    const e_out = try reg.registerStubWithArch("ReadyOutside", outside_path, 4, "mistral5");
    e_out.state = .ready;
    defer e_out.state = .unloaded;

    const prev_reg = server_state.global_registry;
    const prev_sch = server_state.global_scheduler;
    const prev_key = server_state.g_api_key;
    const prev_admin = server_state.g_admin_key;
    const prev_host = server_state.listen_host;
    const prev_port = server_state.listen_port;
    server_state.global_registry = reg;
    server_state.global_scheduler = null;
    server_state.g_api_key = null;
    server_state.g_admin_key = null;
    server_state.listen_host = "127.0.0.1";
    server_state.listen_port = 12345;
    defer {
        server_state.global_registry = prev_reg;
        server_state.global_scheduler = prev_sch;
        server_state.g_api_key = prev_key;
        server_state.g_admin_key = prev_admin;
        server_state.listen_host = prev_host;
        server_state.listen_port = prev_port;
    }

    const runHttp = struct {
        fn call(alloc: std.mem.Allocator, test_io: std.Io, raw_req: []const u8) ![]u8 {
            var sv: [2]std.posix.fd_t = undefined;
            try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
            defer _ = std.c.close(sv[1]);
            var sent: usize = 0;
            while (sent < raw_req.len) {
                const n = std.c.write(sv[1], raw_req[sent..].ptr, raw_req.len - sent);
                try t.expect(n > 0);
                sent += @intCast(n);
            }
            _ = std.posix.system.shutdown(sv[1], std.posix.SHUT.WR);
            var conn: http_conn.Conn = undefined;
            http_conn.Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, test_io);
            {
                defer _ = std.c.close(sv[0]);
                try handleConnection(alloc, &conn);
            }
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(alloc);
            var buf: [4096]u8 = undefined;
            while (true) {
                const n = std.c.read(sv[1], &buf, buf.len);
                if (n <= 0) break;
                try out.appendSlice(alloc, buf[0..@intCast(n)]);
            }
            return out.toOwnedSlice(alloc);
        }
    }.call;

    // 1. GET /v1/models/delete -> 405 Method Not Allowed (exact route beats /v1/models/{id}).
    {
        const raw = try runHttp(a, io, "GET /v1/models/delete HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 405"));
    }
    // 2. Foreign Origin refused with 403.
    {
        const body = "{\"model\":\"org/PackA\"}";
        const req = try std.fmt.allocPrint(a, "POST /v1/models/delete HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nOrigin: https://evil.example\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer a.free(req);
        const raw = try runHttp(a, io, req);
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 403"));
    }
    // 2b. Non-loopback peer (socketpair) without --api-key/--admin-key -> 403 Forbidden.
    {
        const body = "{\"model\":\"org/PackA\"}";
        const req = try std.fmt.allocPrint(a, "POST /v1/models/delete HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        defer a.free(req);
        const raw = try runHttp(a, io, req);
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 403"));
    }

    server_state.g_admin_key = "test-admin";
    const auth = "Authorization: Bearer test-admin\r\n";

    // 3. Invalid/empty bodies -> 400.
    for ([_][]const u8{ "", "{}", "{\"model\":\"\"}", "{\"model\":123}", "{\"model\":\"a\",\"model\":\"b\"}" }) |body| {
        const req = try std.fmt.allocPrint(a, "POST /v1/models/delete HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n{s}Content-Length: {d}\r\n\r\n{s}", .{ auth, body.len, body });
        defer a.free(req);
        const raw = try runHttp(a, io, req);
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400"));
    }
    // 4. Ready model outside models_dir returns 403 BEFORE attempting unload (stays .ready, even with null scheduler!).
    {
        const body = "{\"model\":\"ReadyOutside\"}";
        const req = try std.fmt.allocPrint(a, "POST /v1/models/delete HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n{s}Content-Length: {d}\r\n\r\n{s}", .{ auth, body.len, body });
        defer a.free(req);
        const raw = try runHttp(a, io, req);
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 403"));
        try t.expect(std.mem.indexOf(u8, raw, "model_outside_dir") != null);
        try t.expectEqual(model_registry_mod.LoadState.ready, e_out.state);
    }
    // 5. Delete by org/Pack id -> 200 OK with freed_bytes and removes pack + empty org dir.
    {
        const body = "{\"model\":\"org/PackA\"}";
        const req = try std.fmt.allocPrint(a, "POST /v1/models/delete HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n{s}Content-Length: {d}\r\n\r\n{s}", .{ auth, body.len, body });
        defer a.free(req);
        const raw = try runHttp(a, io, req);
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK"));
        try t.expect(std.mem.indexOf(u8, raw, "\"deleted\":true") != null);
        try t.expect(std.mem.indexOf(u8, raw, "\"freed_bytes\":42") != null);
        try t.expect(reg.peek("org/PackA") == null);
    }
    // 6. Delete by --alias id -> 200 OK.
    {
        const body = "{\"model\":\"custom/alias\"}";
        const req = try std.fmt.allocPrint(a, "POST /v1/models/delete HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n{s}Content-Length: {d}\r\n\r\n{s}", .{ auth, body.len, body });
        defer a.free(req);
        const raw = try runHttp(a, io, req);
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK"));
        try t.expect(reg.peek("custom/alias") == null);
    }
    // 7. Delete by absolute path -> 200 OK.
    {
        const body = try std.fmt.allocPrint(a, "{{\"model\":\"{s}\"}}", .{by_path});
        defer a.free(body);
        const req = try std.fmt.allocPrint(a, "POST /v1/models/delete HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n{s}Content-Length: {d}\r\n\r\n{s}", .{ auth, body.len, body });
        defer a.free(req);
        const raw = try runHttp(a, io, req);
        defer a.free(raw);
        try t.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 OK"));
        try t.expect(reg.peek("ByPathPack") == null);
    }
}
