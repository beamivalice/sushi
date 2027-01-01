//! Server-boot environment preparation, primary CPU-state loading, headless serve, and primary
//! model serve runners (`src/main.zig`).
//!
//! Rank 1 leaf in the CLI DAG (imports `cli_flags.zig` only among CLI modules; never imports
//! `main.zig`, `cli_dispatch.zig`, or `cli_offline.zig`).
const std = @import("std");
const err_name = @import("err_name.zig");
const io_util = @import("io_util.zig");
const http = @import("http.zig");
const http_conn = @import("http_conn.zig");
const request_policy = @import("request_policy.zig");
const bills = @import("billing/root.zig");
const bills_machine = @import("billing/machine.zig");
const mlx = @import("tensor.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const effort_mod = @import("effort.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const trunk = @import("trunk.zig");
const model_discovery = @import("model_discovery.zig");
const model_registry_mod = @import("model_registry.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
const chat_mod = @import("text_chat.zig").chat;
const server_mod = @import("server.zig");
const server_state = @import("server_state.zig");
const runtime_state = @import("runtime_state.zig");
const streaming_budget = @import("billing/budget.zig");
const loop_spec = @import("loop_spec.zig");
const scheduler_mod = @import("scheduler/state.zig");
const model_load = @import("model_load/params.zig");
const load_settings = @import("model_load/settings.zig");
const split = @import("unit_split.zig");
const model_settings_mod = @import("model_settings.zig");
const cli_parse = @import("cli_parse.zig");
const cli_ops_call = @import("cli_ops_call.zig");
const cli_error = @import("cli_error.zig");
const cli_flags = @import("cli_flags.zig");
const arch_packs = @import("arch/config.zig");
const log = @import("log.zig");
const metrics_mod = @import("metrics.zig");
const sleep_inhibit_mod = @import("sleep_inhibit.zig");
const host_http_call = @import("host_http_call.zig");
const server_api_admin_call = @import("server_api_admin_call.zig");
const mcp_types = @import("mcp_types.zig");
const mcp_call = @import("mcp_call.zig");
const expectError = @import("test_expect.zig").expectError;

const isGgufPath = model_discovery.isGgufModelPath;

/// `sushi run` REPL thread: chats against the in-process server over
/// its own Ollama /api/chat endpoint, then brings the server down cleanly
/// (SIGTERM → the serve loop's shutdown path) when the user exits.
fn replThreadMain(allocator: std.mem.Allocator, io: std.Io, port: u16, opts: cli_parse.ReplOptions) void {
    cli_ops_call.cliRunRepl(allocator, io, port, opts) catch |err| {
        log.warn("chat REPL exited: {s}\n", .{err_name.format(err)});
    };
    std.posix.raise(std.posix.SIG.TERM) catch {};
}

pub const PromptClient = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    body: []const u8,
    stream: bool,
    err: ?anyerror = null,
    err_name_buf: [128]u8 = @splat(0),
    err_name_len: usize = 0,

    fn recordErr(self: *PromptClient, err: anyerror) void {
        self.err = err;
        const name = err_name.format(err);
        const n = @min(name.len, self.err_name_buf.len);
        @memcpy(self.err_name_buf[0..n], name[0..n]);
        self.err_name_len = n;
    }

    pub fn rethrow(self: *const PromptClient) anyerror!void {
        const err = self.err orelse return;
        if (err == error.EngineFailed and self.err_name_len > 0) {
            err_name.setLast(self.err_name_buf[0..self.err_name_len]);
        }
        return err;
    }

    fn ready(port: u16) !std.Thread {
        return std.Thread.spawn(.{}, run, .{ prompt_client.?, port });
    }

    fn run(self: *PromptClient, port: u16) void {
        defer server_mod.requestShutdown();
        cli_ops_call.cliRunPrompt(self.allocator, self.io, port, self.body, self.stream, server_state.shared().g_api_key) catch |err| {
            self.recordErr(err);
        };
    }
};
var prompt_client: ?*PromptClient = null;

/// Registry resident-memory cap: the user's explicit value, or 80% of mlx's
/// wired limit at startup (mirrors the MLX serve block). 0 = query failed →
/// unlimited (the count cap still applies).
fn autoResidentMemBytes(flag: ?u64) u64 {
    if (flag) |bytes| return bytes;
    return @as(u64, mlx.maxRecommendedWorkingSet()) * 4 / 5;
}

/// Owned environment state initialized by `prepareServeEnv` and torn down in LIFO order on exit.
pub const ServeEnv = struct {
    default_models_root_storage: ?[]u8 = null,
    hf_root_storage: ?[]u8 = null,
    mcp_root_storage: ?[]u8 = null,
    discovery_storage: ?model_discovery.DiscoveryResult = null,
    prompt_body: ?[]u8 = null,
    prompt_state: ?PromptClient = null,
    mcp_server: ?*mcp_types.HttpMcpServerOpaque = null,

    pub fn deinit(self: *ServeEnv, allocator: std.mem.Allocator) void {
        server_state.setGlobalMcpServer(@as(?*mcp_types.HttpMcpServerOpaque, null));
        if (self.mcp_server) |ms| mcp_call.httpStopAndDeinit(ms);
        if (self.discovery_storage) |*d| d.deinit();
        log.closeFile();
        prompt_client = null;
        if (self.prompt_body) |body| allocator.free(body);
        if (self.mcp_root_storage) |r| {
            if (server_state.shared().mcp_root) |cur| {
                if (cur.ptr == r.ptr and cur.len == r.len) server_state.shared().mcp_root = null;
            }
            allocator.free(r);
        }
        if (self.hf_root_storage) |r| allocator.free(r);
        if (self.default_models_root_storage) |r| allocator.free(r);
        self.* = .{};
    }
};

fn resolveDefaultModelsRoot(
    allocator: std.mem.Allocator,
    io: std.Io,
    env: *ServeEnv,
    launch: *cli_flags.LaunchArgs,
    use_default_models_root: bool,
) !void {
    // An unspecified `--model-dir` falls back to the shared models root that
    // `pull`/`list`/the app already agree on. Gated so `--model <path> --serve`
    // still serves exactly the one model it named (cli.shouldDefaultModelsRoot).
    if (launch.models_root == null and cli_parse.shouldDefaultModelsRoot(.{
        .subcommand = use_default_models_root,
        .serve_mode = launch.serve_mode,
        .has_explicit_model = launch.model_dir.len > 0,
    })) {
        if (io_util.homeDir()) |home| {
            env.default_models_root_storage = try cli_parse.modelsRootPath(allocator, home);
        }
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        var file = model_settings_mod.load(allocator, io, model_settings_mod.defaultPath(&path_buf));
        defer file.deinit();
        if (model_settings_mod.server(&file).models_dir) |dir| {
            if (std.Io.Dir.openDirAbsolute(io, dir, .{})) |d| {
                d.close(io);
                if (env.default_models_root_storage) |old_root| allocator.free(old_root);
                env.default_models_root_storage = try allocator.dupe(u8, dir);
            } else |err| log.warn("[model-settings] server.models_dir {s} cannot be opened ({s}), using the default models directory\n", .{ dir, io_util.folderOpenRefusal(err) catch |e| @errorName(e) });
        }
        if (env.default_models_root_storage == null) {
            log.warn("HOME is not set and server.models_dir is unset; pass --model-dir to discover models\n", .{});
        }
        launch.models_root = env.default_models_root_storage;
    }
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var file = model_settings_mod.load(allocator, io, model_settings_mod.defaultPath(&path_buf));
    defer file.deinit();
    const srv = model_settings_mod.server(&file);
    server_state.setServerDiskCacheGb(srv.prefix_cache_disk_gb);
    server_state.setServerRamCacheTenths(srv.prefix_cache_mem_tenths);
    if (runtime_state.shared().prefix_cache_disk_flag == null) if (srv.prefix_cache_disk_gb) |gb| {
        log.info("[model-settings] server.prefix_cache_disk_gb {d} sets the SSD prefix cache budget\n", .{gb});
    };
    if (runtime_state.shared().prefix_cache_mem_flag == null) if (srv.prefix_cache_mem_tenths) |t| {
        log.info("[model-settings] server.prefix_cache_mem_gb {d}.{d} sets the RAM prefix cache budget\n", .{ t / 10, t % 10 });
    };
}

fn openServeLogFile(
    launch: *cli_flags.LaunchArgs,
    bench_run: ?*cli_ops_call.BenchInProcessOpaque,
    repl_after_serve: bool,
) !void {
    // Persist the server log. The macOS app only keeps stderr in a 64 KB
    // in-memory ring, so a server that crashed or was restarted takes its
    // history with it — exactly when you need it (see the 2026-07-08 pi
    // session post-mortem). Serving paths only; `pull`/`list` stay quiet.
    //
    // NOTE: opened AFTER `--log-level` is parsed (so the level gates what
    // reaches disk) and BEFORE model discovery/loading (so weight-load and
    // auto-context lines land in the file).
    if (bench_run) |r| {
        try cli_ops_call.benchPrepare(r);
        if (launch.log_file_arg == null) launch.log_file_arg = try cli_ops_call.benchLogPath(r);
    }
    if (launch.serve_mode or repl_after_serve) {
        var log_path_buf: [1024]u8 = undefined;
        const chosen: ?[]const u8 = if (launch.log_file_arg) |a|
            (if (std.mem.eql(u8, a, "off") or std.mem.eql(u8, a, "none")) null else a)
        else if (std.c.getenv("HOME")) |h|
            log.defaultLogPath(&log_path_buf, std.mem.span(h), launch.port) catch null
        else
            null;
        if (chosen) |p| {
            if (log.openFile(p, log.default_max_bytes)) |_| {
                log.info("Logging to {s} (rotates at {d} MB)\n", .{ p, log.default_max_bytes / (1024 * 1024) });
            } else |e| {
                log.warn("could not open log file {s}: {s} (stderr only)\n", .{ p, @errorName(e) });
            }
        }
    }
}

fn applyServerSettings(
    allocator: std.mem.Allocator,
    io: std.Io,
    launch: *const cli_flags.LaunchArgs,
    in_process: bool,
) bool {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var file = model_settings_mod.load(allocator, io, model_settings_mod.defaultPath(&path_buf));
    defer file.deinit();
    const srv = model_settings_mod.server(&file);
    scheduler_mod.setSkipMemPreflight(model_settings_mod.skipMemPreflight(launch.skip_mem_preflight, srv.skip_mem_preflight).value);
    server_state.setMaxRequestMb(srv.max_request_mb);
    server_state.setWiredMarginFile(srv.wired_margin_gib);
    server_state.setMaxConcurrentFile(srv.max_concurrent);
    server_state.setBanScriptFile(srv.ban_script);
    server_state.setKvOffloadFile(srv.kv_offload);
    server_state.setKvOffloadDirFile(io, srv.kv_offload_dir);
    server_state.setContinueAfterThought(model_settings_mod.continueAfterThought(launch.no_continue_after_thought, srv.continue_after_thought).value);
    server_state.applyBoardSettings(io, srv.board);
    const hf_cache_on = model_settings_mod.hfCache(launch.hf_cache, srv.hf_cache).value;
    const serving = launch.serve_mode and launch.prompt == null and !in_process;
    if (serving) host_http_call.updateStartDailyCheck(io, launch.no_update_check, srv.update_check);
    cli_ops_call.cliConfigurePackUpdates(io, serving and !launch.no_update_check, model_settings_mod.autoCheck(launch.no_update_check, srv.pack_update_check).value);
    return hf_cache_on;
}

fn discoverServeModels(
    allocator: std.mem.Allocator,
    io: std.Io,
    env: *ServeEnv,
    launch: *const cli_flags.LaunchArgs,
    hf_cache_on: bool,
) void {
    // Plan 05 Phase 1: model discovery. When --model-dir is passed, scan
    // the directory for subdirectories containing config.json. The
    // discovered list is published via /v1/models.
    if (launch.models_root == null and !(hf_cache_on and launch.serve_mode)) return;

    // Every `--model-dir`, first-wins on a repeated id (see
    // `discoverModelsWithHf` for why de-dup is not optional here).
    var roots_buf: [8][]const u8 = undefined;
    var roots_n: usize = 0;
    if (launch.models_root) |root| {
        roots_buf[0] = root;
        roots_n = 1;
        for (launch.extra_roots[0..launch.extra_roots_n]) |r| {
            roots_buf[roots_n] = r;
            roots_n += 1;
        }
    }
    const roots = roots_buf[0..roots_n];
    if (hf_cache_on) {
        env.hf_root_storage = server_api_admin_call.discoveryHfHubCacheRoot(allocator) catch null;
    }
    const hf_extra_root: ?[]const u8 = if (env.hf_root_storage) |hf| blk: {
        const hf_trim = std.mem.trimEnd(u8, hf, "/");
        for (roots) |r| {
            if (std.mem.eql(u8, std.mem.trimEnd(u8, r, "/"), hf_trim)) break :blk null;
        }
        break :blk hf;
    } else null;
    env.discovery_storage = server_api_admin_call.discoveryDiscoverModelsWithHf(io, allocator, roots, hf_extra_root) catch |err| blk: {
        log.warn("--model-dir scan failed: {s}\n", .{@errorName(err)});
        break :blk null;
    };
    if (env.discovery_storage) |*d| {
        if (d.models.len > 0) {
            const hf_extra: usize = if (hf_extra_root != null) 1 else 0;
            if (roots.len + hf_extra == 1) {
                const only = if (roots.len == 1) roots[0] else hf_extra_root.?;
                log.info("Discovered {d} model(s) under {s}:\n", .{ d.models.len, only });
            } else {
                log.info("Discovered {d} model(s) under {d} folders:\n", .{ d.models.len, roots.len + hf_extra });
                for (roots) |r| log.info("  (scanning {s})\n", .{r});
                if (hf_extra_root) |hf| log.info("  (scanning {s})\n", .{hf});
            }
            for (d.models) |m| {
                if (m.bytes_on_disk) |b| {
                    log.info("  - {s} ({d:.1} GB)\n", .{ m.id, @as(f64, @floatFromInt(b)) / 1_073_741_824.0 });
                } else {
                    log.info("  - {s}\n", .{m.id});
                }
            }
            // No auto-select: when `--model` is omitted but `--model-dir` is
            // present, the server starts HEADLESS (no primary model). All
            // discovered models are registered as stubs and load on demand via
            // `/v1/load-model` — chat OR media.
        }
    }
}

fn startMcpHttpListener(
    allocator: std.mem.Allocator,
    io: std.Io,
    env: *ServeEnv,
    launch: *const cli_flags.LaunchArgs,
    listen_port: u16,
) !void {
    var settings_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var settings_file = model_settings_mod.load(allocator, io, model_settings_mod.defaultPath(&settings_path_buf));
    defer settings_file.deinit();
    const saved_ws_root = model_settings_mod.server(&settings_file).board.workspace_root;
    const resolved_root = try model_settings_mod.resolveMcpWorkspaceRoot(
        allocator,
        io,
        launch.mcp_root,
        saved_ws_root,
        io_util.homeDir(),
    );
    const owned_root: ?[]u8 = resolved_root.path;
    errdefer if (owned_root) |r| allocator.free(r);

    var url_buf: [320]u8 = undefined;
    const upstream_host: []const u8 = if (launch.host.len == 0 or
        std.mem.eql(u8, launch.host, "0.0.0.0") or
        std.mem.eql(u8, launch.host, "127.0.0.1") or
        std.mem.eql(u8, launch.host, "localhost") or
        std.mem.eql(u8, launch.host, "::") or
        std.mem.eql(u8, launch.host, "::1"))
        "127.0.0.1"
    else
        launch.host;
    const is_bare_ipv6 = std.mem.indexOfScalar(u8, upstream_host, ':') != null and upstream_host[0] != '[';
    const local_url = if (is_bare_ipv6)
        std.fmt.bufPrint(&url_buf, "http://[{s}]:{d}", .{ upstream_host, launch.port }) catch "http://127.0.0.1:12345"
    else
        std.fmt.bufPrint(&url_buf, "http://{s}:{d}", .{ upstream_host, launch.port }) catch "http://127.0.0.1:12345";
    const mcp_keys = mcp_types.resolveServeKeys(server_state.shared().g_api_key, server_state.shared().g_admin_key);
    const ms = try mcp_call.httpStart(allocator, io, .{
        .listen_port = listen_port,
        .sushi_url = local_url,
        .auth_key = mcp_keys.auth_key,
        .upstream_api_key = mcp_keys.upstream_api_key,
        .mcp_root = owned_root,
        .legacy_tools = launch.mcp_legacy_tools,
    });

    // Commit live env & server globals only after `HttpMcpServer.start` succeeds.
    if (env.mcp_server) |old_ms| {
        if (server_state.globalMcpServer(mcp_types.HttpMcpServerOpaque) == old_ms) server_state.setGlobalMcpServer(@as(?*mcp_types.HttpMcpServerOpaque, null));
        mcp_call.httpStopAndDeinit(old_ms);
    }
    if (env.mcp_root_storage) |old_root| {
        if (server_state.shared().mcp_root) |cur| {
            if (cur.ptr == old_root.ptr and cur.len == old_root.len) server_state.shared().mcp_root = null;
        }
        allocator.free(old_root);
    }
    env.mcp_server = ms;
    env.mcp_root_storage = owned_root;
    server_state.shared().mcp_root = owned_root;
    server_state.shared().mcp_root_locked = launch.mcp_root != null;
    server_state.shared().mcp_root_flag = launch.mcp_root;
    server_state.setGlobalMcpServer(ms);

    const active_port = mcp_call.httpPort(ms);
    if (owned_root) |root| {
        log.info("MCP HTTP listener: http://127.0.0.1:{d}/mcp (workspace={s}, source={s})\n", .{
            active_port,
            root,
            @tagName(resolved_root.source),
        });
    } else {
        log.info("MCP HTTP listener: http://127.0.0.1:{d}/mcp (filesystem=off)\n", .{active_port});
    }
}

/// Prepares the serving/offline runtime environment (subcommand plumbing, effort tables,
/// prompt client, default models root, log file, model-settings defaults,
/// model discovery, port availability check, REPL thread, metrics, and GGUF format refusal).
pub fn prepareServeEnv(
    allocator: std.mem.Allocator,
    io: std.Io,
    env: *ServeEnv,
    launch: *cli_flags.LaunchArgs,
    run_model_dir: ?[]const u8,
    use_default_models_root: bool,
    bench_run: ?*cli_ops_call.BenchInProcessOpaque,
    /// No listener: the run's client is in this process (`InProcess`).
    in_process: bool,
    /// Hosted inside another process (`libsushi_engine.dylib`): skips local `~/.sushi/model-settings.json`,
    /// model discovery, and background metrics sampling so the host owns policy and process lifecycle.
    hosted: bool,
    repl_after_serve: *bool,
) !void {
    // Subcommand plumbing: `run <model>` supplies the model dir + serve
    // mode; `run`/`serve` default the discovery root to ~/.sushi/models
    // so every pulled model is loadable by name (Ollama-style).
    if (run_model_dir) |d| {
        launch.model_dir = d;
        launch.serve_mode = true;
    }
    if (use_default_models_root) launch.serve_mode = true;
    if (launch.prompt != null) {
        if (launch.model_dir.len == 0) {
            log.err("--prompt/-p requires --model <path> or run <model>\n", .{});
            return error.PromptModelRequired;
        }
        launch.serve_mode = true;
        repl_after_serve.* = false;
    }
    if (launch.lora.isRequested() and launch.model_dir.len == 0) {
        log.err("--lora requires --model <path> or sushi run <model>\n", .{});
        return error.RefusalLogged;
    }
    if (launch.mtp_lora.isRequested() and launch.model_dir.len == 0) {
        log.err("--mtp-lora requires --model <path> or sushi run <model>\n", .{});
        return error.RefusalLogged;
    }
    runtime_state.shared().loop_flag = launch.loop;
    runtime_state.shared().lora_flag = launch.lora;
    runtime_state.shared().mtp_lora_flag = launch.mtp_lora;
    runtime_state.shared().setLoraModelDir(if (launch.lora.isRequested() or launch.mtp_lora.isRequested()) launch.model_dir else "");
    effort_mod.shared().think_effort_flag = if (launch.run_opts.think == .effort) launch.run_opts.think.effort else null;
    if (!hosted) model_settings_mod.loadEffortTables(allocator, io);
    if (launch.prompt) |text| {
        env.prompt_body = try cli_parse.buildPromptBody(allocator, text, launch.run_opts.think, .{
            .max_tokens = launch.max_tokens,
            .temperature = launch.temperature(),
            .top_p = launch.top_p_flag orelse 1.0,
            .top_k = launch.top_k_flag orelse 0,
        });
        env.prompt_state = .{
            .allocator = allocator,
            .io = io,
            .body = env.prompt_body.?,
            .stream = launch.stream_mode,
        };
        prompt_client = &env.prompt_state.?;
    }

    if (!hosted) try resolveDefaultModelsRoot(allocator, io, env, launch, use_default_models_root);

    // `sushi run` on a TTY quiets logs to warn (unless --log-level was
    // given) BEFORE the models-root scan below — discovery's per-directory
    // `[discovery] skip …` info lines would otherwise spam the chat REPL.
    if (repl_after_serve.* and launch.log_level_flag == null) log.setLevel(.warn);

    try openServeLogFile(launch, bench_run, repl_after_serve.*);
    if (launch.ssd_budget_bytes > 0) log.warnYellow(streaming_budget.ssd_budget_flag_deprecated_msg);
    if (launch.loop.isRequested()) log.warnYellow(loop_spec.experimental_warning);
    const hf_cache_on = if (hosted) false else applyServerSettings(allocator, io, launch, in_process);
    if (server_state.activeKvOffloadMode().value == .on) log.warnYellow("warning: SSD KV offload is an experimental feature");

    if (!hosted) discoverServeModels(allocator, io, env, launch, hf_cache_on);

    // In serve mode, check if the port is already in use before loading the model
    // (model loading takes seconds — fail fast instead of wasting time)
    if (launch.serve_mode and !in_process) {
        http_conn.ensurePortFree(io, launch.host, launch.port) catch |err| {
            var msg_buf: [512]u8 = undefined;
            if (http.startupRefusal(err, launch.host, launch.port, &msg_buf)) |msg| {
                log.err("{s}\n", .{msg});
                std.process.exit(1);
            }
            return err;
        };
        if (launch.mcp_port > 0) {
            startMcpHttpListener(allocator, io, env, launch, launch.mcp_port) catch |err| {
                if (launch.mcp_root) |r| {
                    log.err("--mcp-port {d} / --mcp-root {s}: failed to start HTTP MCP listener ({s})\n", .{ launch.mcp_port, r, err_name.format(err) });
                } else {
                    log.err("--mcp-port {d}: failed to bind loopback HTTP MCP listener: {s}\n", .{ launch.mcp_port, err_name.format(err) });
                }
                std.process.exit(1);
            };
        }
    }

    // `sushi run` on a TTY: chat REPL on a side thread. It polls
    // /health until the model is up, then drives the server's own
    // /v1/chat/completions (SSE) endpoint. (Logs were already quieted to warn above,
    // before discovery, so streamed tokens aren't interleaved with [info]
    // lines.)
    if (repl_after_serve.* and launch.serve_mode) {
        var repl_opts = launch.run_opts;
        repl_opts.api_key = server_state.shared().g_api_key;
        const t = std.Thread.spawn(.{}, replThreadMain, .{ allocator, io, launch.port, repl_opts }) catch |err| blk: {
            log.warn("could not start chat REPL: {s}\n", .{@errorName(err)});
            break :blk null;
        };
        if (t) |thread| thread.detach();
    }

    // Observability: the process-wide core is on before serving; `--no-metrics` keeps it off
    // until POST /metrics/enable. Every LoadParams builder reads it back as the scheduler's initial sink.
    if (launch.metrics_enabled and !hosted) _ = metrics_mod.shared().process.enable();

    // An unsupported file format is refused by name before any config.json read.
    if (isGgufPath(io, launch.model_dir)) {
        log.err("[load] {s}: unsupported model format. Serve a safetensors checkpoint (" ++ arch_packs.served_types_or ++ ").\n", .{launch.model_dir});
        return error.RefusalLogged;
    }
}

/// Prints version/launch args, initializes Metal GPU default device and RNG seed, and settles
/// the MLX allocator and SSD disk-writer permit before loading weights or entering headless serve.
pub fn initMetalAndLogBoot(io: std.Io, launch: *const cli_flags.LaunchArgs, app_version: []const u8) !void {
    _ = io;
    log.info("sushi {s} (Cooler)\n", .{app_version});

    // Echo the resolved arguments — makes drafter/target mismatches obvious
    // from the log without having to scroll through the whole launch line in
    // the parent's process listing.
    log.info("[args] model: {s}\n", .{launch.model_dir});
    if (launch.lora.dir) |lora_dir| {
        log.info("[args] lora: {s}\n", .{lora_dir});
    }
    if (launch.mtp_lora.dir) |mtp_lora_dir| {
        log.info("[args] mtp-lora: {s}\n", .{mtp_lora_dir});
    }
    if (launch.alias_flag) |alias| {
        log.info("[args] alias: {s}\n", .{alias});
    }
    if (launch.serve_mode) {
        log.info("[args] serve: {s}:{d}, ctx-size={d}, vision={s}, prevent-sleep={}\n", .{
            launch.host,
            launch.port,
            launch.ctx_size,
            launch.visionBootLabel(),
            sleep_inhibit_mod.isEnabled(),
        });
    }
    if (launch.kv_quant_flag) |kv| switch (kv.scheme) {
        .off => log.info("[args] kv-quant: off\n", .{}),
        .sym_i8 => log.info("[args] kv-quant: sym_i8 (group={d})\n", .{kv.group_size}),
        .affine => log.info("[args] kv-quant: affine {d}-bit (group={d})\n", .{ kv.bits, kv.group_size }),
    } else {
        log.info("[args] kv-quant: model default (resolved at load)\n", .{});
    }

    log.info("Metal GPU: {}\n", .{!mlx.noGpuBackend()});
    runtime_state.shared().disk_writer_permit_bytes = @import("prefix_policy.zig").permitForRam(@import("status.zig").getTotalMemBytes());
}

/// Heap-allocated primary model CPU state (`ModelConfig`, `Tokenizer`, `ChatConfig`).
/// Ownership transfers to `ModelRegistry` once `entry.config != null` in serve mode; otherwise
/// freed by `deinit` (including offline mode and early serve failures).
pub const PrimaryCpuState = struct {
    config: *model_mod.ModelConfig,
    tok: *tokenizer_mod.Tokenizer,
    chat_config: *chat_mod.ChatConfig,
    owned_by_registry: bool = false,

    pub fn deinit(self: *PrimaryCpuState, allocator: std.mem.Allocator) void {
        if (self.owned_by_registry) return;
        self.chat_config.deinit();
        allocator.destroy(self.chat_config);
        self.tok.deinit();
        allocator.destroy(self.tok);
        self.config.deinit(allocator);
        allocator.destroy(self.config);
        self.owned_by_registry = true;
    }
};

/// Parses `config.json`, applies TP/model-settings overrides, validates `--think` effort,
/// loads tokenizer & chat config, merges chat EOS/stop tokens, and sets `keeps_tower`.
pub fn loadPrimaryCpuState(
    allocator: std.mem.Allocator,
    io: std.Io,
    launch: *const cli_flags.LaunchArgs,
    hosted: bool,
) !PrimaryCpuState {
    const model_dir = launch.model_dir;

    const config_storage = try allocator.create(model_mod.ModelConfig);
    config_storage.* = std.mem.zeroes(model_mod.ModelConfig);
    errdefer {
        config_storage.deinit(allocator);
        allocator.destroy(config_storage);
    }
    config_storage.* = model_parse.parseConfig(io, allocator, model_dir) catch |err| {
        log.err("cannot read the model at {s}: {s}{s}\n", .{ model_dir, cli_error.describe(err), if (err == error.FileNotFound) " (a model is a folder holding config.json)" else "" });
        return error.RefusalLogged;
    };
    const config = config_storage;
    config.tp = .{
        .rank = launch.tp_rank_flag,
        .size = launch.tp_size_flag,
        .coord = launch.tp_coord_flag,
        .ibv_devices = launch.ibv_devices_flag,
    };
    runtime_state.shared().loop_flag = launch.loop;
    runtime_state.shared().lora_flag = launch.lora;
    runtime_state.shared().setLoraModelDir(if (launch.lora.isRequested()) model_dir else "");
    const model_override: model_settings_mod.Override = if (hosted) .{} else model_settings_mod.overrideFor(allocator, io, model_dir);
    load_settings.applyWithKv(config, model_override, launch.kv_quant_flag);
    load_settings.stampLoopAvailability(io, config, model_dir);
    load_settings.stampLoraAvailability(io, config, model_dir);
    if (!launch.loop.isRequested() and config.loop.spec.isRequested()) log.warnYellow(loop_spec.experimental_warning);
    if (effort_mod.shared().think_effort_flag) |e| if (effort_mod.servedArms(config.model_type)) |served| {
        var choices: [std.enums.values(effort_mod.Effort).len]effort_mod.Effort = undefined;
        if (effort_mod.resolve(served.slice(), e)) |pick| {
            if (pick.rerouted_from) |from| log.info("[effort] " ++ effort_mod.effort_reroute_notice ++ "\n", .{ config.model_type, @tagName(from), @tagName(pick.arm.effort) });
        } else {
            var w = std.Io.Writer.Allocating.init(allocator);
            defer w.deinit();
            try cli_parse.writeEffortRefusal(&w.writer, @tagName(e), config.model_type, effort_mod.listedWords(served.slice(), &choices));
            log.err("--think: {s}\n", .{w.written()});
            return error.RefusalLogged;
        }
    };
    if (config.fp8_block128_trunk) {
        log.info("Model: {s} ({d} layers, {d}-dim, raw FP8 E4M3FN block128 trunk)\n", .{ config.model_type, config.num_hidden_layers, config.hidden_size });
    } else {
        log.info("Model: {s} ({d} layers, {d}-dim, head_dim={d}, {d}h/{d}kv, {d}-bit {s} quant)\n", .{
            config.model_type,
            config.num_hidden_layers,
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.quant_bits,
            @tagName(config.quant_mode),
        });
    }

    log.info("Loading tokenizer...\n", .{});
    const tok = try allocator.create(tokenizer_mod.Tokenizer);
    tok.* = tokenizer_mod.loadTokenizer(io, allocator, model_dir) catch |err| {
        allocator.destroy(tok);
        log.err("failed to load tokenizer from {s}: {s} (incomplete download? `sushi pull` the model again to resume, or delete the dir)\n", .{ model_dir, cli_error.describe(err) });
        return error.RefusalLogged;
    };
    errdefer {
        tok.deinit();
        allocator.destroy(tok);
    }

    const chat_config = try allocator.create(chat_mod.ChatConfig);
    chat_config.* = chat_mod.loadChatConfig(io, allocator, model_dir, config.model_type) catch |err| {
        allocator.destroy(chat_config);
        return err;
    };
    errdefer {
        chat_config.deinit();
        allocator.destroy(chat_config);
    }

    // Merge the tokenizer's chat-terminator EOS into the stop set — ALWAYS,
    // even when config.json already specified an eos_token_id. Some checkpoints
    // (e.g. Qwen2.5-Coder-7B) set config.json eos_token_id to <|endoftext|>
    // (151643) but their chat template ends turns with <|im_end|> (151645);
    // stopping only on config's id leaks <|im_end|> into the output (breaks
    // structured-JSON / tool-calling). Additive + dedup-guarded: this can only
    // ADD a model-declared stop token, never remove one.
    if (chat_config.eos_token) |eos_str| {
        if (tok.specialTokenId(eos_str)) |eos_id| {
            if (!config.isEosToken(eos_id)) {
                config.addEosToken(eos_id);
                log.info("EOS token from tokenizer: {s} (id={d})\n", .{ eos_str, eos_id });
            }
        }
    }
    // Also add <|endoftext|> if it exists and wasn't already added.
    if (tok.specialTokenId("<|endoftext|>")) |eot_id| {
        if (!config.isEosToken(eot_id)) {
            config.addEosToken(eot_id);
        }
    }

    // Treat <pad> as a stop token, but only if it's not token ID 0
    // (ID 0 can be produced spuriously by models under long/confusing prompts)
    if (tok.specialTokenId("<pad>")) |pad_id| {
        if (pad_id > 0 and !config.isEosToken(pad_id)) {
            config.addEosToken(pad_id);
            log.info("Added <pad> as stop token (id={d})\n", .{pad_id});
        }
    }

    const load_vision = config.has_vision and !launch.visionDisabled();
    config.keeps_tower = load_vision;

    return .{
        .config = config,
        .tok = tok,
        .chat_config = chat_config,
    };
}

/// A serve whose client is in this process (`server_state.ServerConfig`'s fields of the same names).
pub const InProcess = struct {
    embedded_client: ?*const fn () anyerror!std.Thread = null,
    hosted: bool = false,
};

/// Primary-model serve mode: builds `ModelRegistry`, registers the launch folder, hands CPU state
/// to the inference thread, and enters `server.serve`.
pub fn runModelServe(
    io: std.Io,
    allocator: std.mem.Allocator,
    env: *ServeEnv,
    launch: *const cli_flags.LaunchArgs,
    cpu: *PrimaryCpuState,
    bench_run: ?*cli_ops_call.BenchInProcessOpaque,
    in_process: InProcess,
) !void {
    const discovery_for_registry = env.discovery_storage;
    env.discovery_storage = null; // ownership moves to the registry

    // Plan 05 Phase D: compute the effective max_resident_mem. When the
    // user didn't pass an explicit cap, derive 80% of mlx's wired limit
    // (mlx_set_wired_limit returns a value the platform considers safe
    // for sustained GPU work). The wired limit was already applied in
    // the inference thread's load path; here we mirror that calculation
    // so the registry's eviction gate stays in sync. 0 disables the cap.
    const effective_max_resident_mem = autoResidentMemBytes(launch.max_resident_mem_flag);
    if (effective_max_resident_mem > 0) {
        log.info("[registry] max_resident_models={d}, max_resident_mem={d:.1} GB\n", .{
            launch.max_resident_models,
            @as(f64, @floatFromInt(effective_max_resident_mem)) / 1_073_741_824.0,
        });
    } else {
        log.info("[registry] max_resident_models={d}, max_resident_mem=unlimited\n", .{launch.max_resident_models});
    }

    const registry = try model_registry_mod.ModelRegistry.init(
        allocator,
        io,
        discovery_for_registry,
        launch.max_resident_models,
        effective_max_resident_mem,
        launch.idle_evict_secs,
    );
    defer registry.deinit();
    registry.mem_cap_binds_alone = launch.max_resident_mem_flag != null;
    registry.static_ceiling_bytes = bills_machine.ceilingNowStatic().planning();

    // Register the loaded model. Use the pre-registered discovery entry
    // when available (so id/path/bytes_on_disk are consistent across
    // /v1/models listings); otherwise create a fresh stub. When `--alias`
    // is given, override the launch entry's served model ID.
    const entry = registry.registerLaunchFolderWithAlias(launch.model_dir, launch.alias_flag) catch |err| switch (err) {
        error.AliasConflict => {
            log.err("--alias '{s}': conflicts with another discovered model of the same id\n", .{launch.alias_flag.?});
            return error.RefusalLogged;
        },
        else => return err,
    };
    try registry.setDefault(entry.id);

    // Ownership-transfer defer: registry takes ownership of
    // config/tok/chat_config IF the inference-thread load installed
    // them on `entry` (entry.config != null). Declared AFTER
    // registry.deinit so it fires BEFORE it on scope exit — by the
    // time registry.deinit walks the entry we've already decided who
    // owns the heap pointers, so the caller's cpu.deinit can no-op.
    defer if (entry.config != null) {
        cpu.owned_by_registry = true;
    };

    const load_vision = cpu.config.has_vision and !launch.visionDisabled();
    const params = model_load.LoadParams{
        .registry = registry,
        .entry = entry,
        .config = cpu.config,
        .tok = cpu.tok,
        .chat_config = cpu.chat_config,
        .model_dir = launch.model_dir,
        .ctx_size = launch.ctx_size,
        .mtp = launch.mtpFlag(),
        .mtp_head_kv_quant = trunk.Trunk.mtpHeadKvQuantFlag().*,
        .mtp_depth = depth_bounds.shared().active.max,
        .load_vision = load_vision,
        .kv_quant = launch.kv_quant_flag,
        .prefix_cache_mem_resolver = if (comptime split.call_model_load_billing_extern) null else model_load.wrapMemResolver(bills.prefixCacheMemForLoad),
        .prefix_cache_disk_resolver = if (comptime split.call_model_load_billing_extern) null else model_load.wrapDiskResolver(bills.prefixCacheDiskForLoad),
        .memory_budget_tenths = launch.memory_budget_tenths,
        .weight_budget_tenths = launch.weight_budget_tenths,
        .ssd_budget_bytes = launch.ssd_budget_bytes,
        .expert_cache_fit_resolver = if (comptime split.call_model_load_billing_extern) null else streaming_budget.wrapFitResolver(streaming_budget.expertCacheFitForLoad),
        .ssm_checkpoint_stride = runtime_state.shared().ssm_checkpoint_stride,
        .ssm_checkpoint_max = runtime_state.shared().ssm_checkpoint_max,
        .tokenize_cache_entries = request_policy.tokenize_cache_entries,
        .metrics = metrics_mod.current(),
        .use_server_defaults = split.call_model_load_billing_extern,
    };
    const launch_serve = launch.launchServe();
    var serve_cfg = launch_serve.serverConfig();
    serve_cfg.on_ready = if (launch.prompt != null) PromptClient.ready else null;
    serve_cfg.embedded_client = in_process.embedded_client;
    serve_cfg.hosted = in_process.hosted;
    serve_cfg.default_force_mtp = launch.mtpFlag() == true;
    server_mod.serve(io, allocator, params, cpu.config, launch.host, launch.port, serve_cfg) catch |err| {
        // A connection thread outlived the shutdown and still holds what main's defers would free.
        if (err == error.ConnectionsOutliveShutdown and !in_process.hosted) std.process.exit(1);
        return err;
    };
    if (env.prompt_state) |ps| try ps.rethrow();
    if (bench_run) |r| try cli_ops_call.benchCheckErr(r);
}

/// Headless serve mode: start with NO primary model. The registry holds all
/// discovery stubs; chat AND media models load on demand via `/v1/load-model`
/// (or a request targeting a discovered id), coexisting under one memory
/// budget. The scheduler's borrowed-view fields are seeded from a throwaway
/// stub that's never installed on an entry (`no_initial_load`).
pub fn runHeadlessServe(
    io: std.Io,
    allocator: std.mem.Allocator,
    env: *ServeEnv,
    launch: *const cli_flags.LaunchArgs,
    app_version: []const u8,
) !void {
    const discovery = env.discovery_storage;
    env.discovery_storage = null; // ownership moves to the registry
    const launch_serve = launch.launchServe();

    log.info("sushi {s} (headless — models load on demand)\n", .{app_version});
    log.info("[args] serve: {s}:{d}\n", .{ launch.host, launch.port });

    var stub = try model_load.headlessStubCpuState(allocator);
    defer model_load.freeCpuState(allocator, &stub);

    const effective_max_resident_mem = autoResidentMemBytes(launch.max_resident_mem_flag);
    if (effective_max_resident_mem > 0) {
        log.info("[registry] max_resident_models={d}, max_resident_mem={d:.1} GB\n", .{ launch.max_resident_models, @as(f64, @floatFromInt(effective_max_resident_mem)) / 1_073_741_824.0 });
    } else {
        log.info("[registry] max_resident_models={d}, max_resident_mem=unlimited\n", .{launch.max_resident_models});
    }

    const registry = try model_registry_mod.ModelRegistry.init(allocator, io, discovery, launch.max_resident_models, effective_max_resident_mem, launch.idle_evict_secs);
    defer registry.deinit();
    registry.mem_cap_binds_alone = launch.max_resident_mem_flag != null;
    registry.static_ceiling_bytes = bills_machine.ceilingNowStatic().planning();

    // Carrier entry for LoadParams (required field), never loaded here
    // (`no_initial_load`). Prefer a discovered stub (so it's listed in
    // /v1/models); else a throwaway placeholder — headless is valid with empty
    // discovery because the app loads media/chat models by ABSOLUTE PATH via
    // /v1/load-model (registerByPath), regardless of what --model-dir scans.
    // No default is set, so a request that omits `model` gets a clean 503
    // until a model is loaded.
    var placeholder = model_registry_mod.LoadedModel{
        .allocator = allocator,
        .id = "",
        .path = "",
        .bytes_on_disk = null,
        .arch_hint = .static(""),
        .config = null,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    const carrier: *model_registry_mod.LoadedModel = blk: {
        var it = registry.entries.valueIterator();
        if (it.next()) |e| break :blk e.*;
        log.info("Headless: no models under --model-dir; load by path via /v1/load-model.\n", .{});
        break :blk &placeholder;
    };

    const params = model_load.LoadParams{
        .registry = registry,
        .entry = carrier,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = "",
        .ctx_size = launch_serve.ctx_size,
        .no_initial_load = true,
        .load_vision = false,
        .warmup_eager = false,
        .kv_quant = launch.kv_quant_flag,
        .mtp = launch.mtpFlag(),
        .mtp_head_kv_quant = trunk.Trunk.mtpHeadKvQuantFlag().*,
        .prefix_cache_mem_resolver = if (comptime split.call_model_load_billing_extern) null else model_load.wrapMemResolver(bills.prefixCacheMemForLoad),
        .prefix_cache_disk_resolver = if (comptime split.call_model_load_billing_extern) null else model_load.wrapDiskResolver(bills.prefixCacheDiskForLoad),
        .memory_budget_tenths = launch.memory_budget_tenths,
        .weight_budget_tenths = launch.weight_budget_tenths,
        .ssd_budget_bytes = launch.ssd_budget_bytes,
        .expert_cache_fit_resolver = if (comptime split.call_model_load_billing_extern) null else streaming_budget.wrapFitResolver(streaming_budget.expertCacheFitForLoad),
        .ssm_checkpoint_stride = runtime_state.shared().ssm_checkpoint_stride,
        .ssm_checkpoint_max = runtime_state.shared().ssm_checkpoint_max,
        .tokenize_cache_entries = request_policy.tokenize_cache_entries,
        .metrics = metrics_mod.current(),
        .use_server_defaults = split.call_model_load_billing_extern,
    };

    var serve_cfg = launch_serve.serverConfig();
    // On-demand MLX loads auto-attach an MTP sidecar (MTP is on unless a flag or the
    // file says off), so the MoE force flag has to reach this path too.
    serve_cfg.default_force_mtp = launch.mtpFlag() == true;
    server_mod.serve(io, allocator, params, stub.config, launch.host, launch.port, serve_cfg) catch |err| {
        // A connection thread outlived the shutdown and still holds what main's defers would free.
        if (err == error.ConnectionsOutliveShutdown) std.process.exit(1);
        return err;
    };
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "R3A-05: discoverServeModels honors saved server.hf_cache when models_root is null" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const root_path = path_buf[0..root_len];

    try tmp.dir.createDirPath(io, "home/.sushi");
    try tmp.dir.writeFile(io, .{
        .sub_path = "home/.sushi/model-settings.json",
        .data = "{\"server\":{\"hf_cache\":true}}",
    });
    try tmp.dir.createDirPath(io, "primary");
    try tmp.dir.writeFile(io, .{ .sub_path = "primary/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--CachedTiny/snapshots/abc123");
    try tmp.dir.writeFile(io, .{
        .sub_path = "hf_hub/models--mlx-community--CachedTiny/snapshots/abc123/config.json",
        .data = "{\"model_type\":\"qwen4_exp\"}",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "hf_hub/models--mlx-community--CachedTiny/snapshots/abc123/model.safetensors",
        .data = "0123",
    });

    const new_home = try std.fmt.allocPrintSentinel(a, "{s}/home", .{root_path}, 0);
    defer a.free(new_home);
    const new_hf = try std.fmt.allocPrintSentinel(a, "{s}/hf_hub", .{root_path}, 0);
    defer a.free(new_hf);
    const primary_dir = try std.fmt.allocPrint(a, "{s}/primary", .{root_path});
    defer a.free(primary_dir);

    const old_home = if (std.c.getenv("HOME")) |p| try std.fmt.allocPrintSentinel(a, "{s}", .{std.mem.span(p)}, 0) else null;
    defer {
        if (old_home) |oh| {
            _ = setenv("HOME", oh.ptr, 1);
            a.free(oh);
        } else _ = unsetenv("HOME");
    }
    const old_hf = if (std.c.getenv("HF_HUB_CACHE")) |p| try std.fmt.allocPrintSentinel(a, "{s}", .{std.mem.span(p)}, 0) else null;
    defer {
        if (old_hf) |oh| {
            _ = setenv("HF_HUB_CACHE", oh.ptr, 1);
            a.free(oh);
        } else _ = unsetenv("HF_HUB_CACHE");
    }

    _ = setenv("HOME", new_home.ptr, 1);
    _ = setenv("HF_HUB_CACHE", new_hf.ptr, 1);

    const prev_skip_preflight = scheduler_mod.skipMemPreflight();
    const prev_continue_thought = server_state.continueAfterThought();
    const prev_max_concurrent = server_state.maxConcurrentFile();
    const prev_ban_script = server_state.banScriptFile();
    const prev_kv_offload = server_state.kvOffloadFile();
    const prev_update_auto = host_http_call.updateAutoCheckOn();
    const prev_pack_auto = host_http_call.packUpdateAutoOn();
    defer {
        scheduler_mod.setSkipMemPreflight(prev_skip_preflight);
        server_state.setMaxRequestMb(null);
        server_state.setWiredMarginFile(null);
        server_state.setMaxConcurrentFile(prev_max_concurrent);
        server_state.setBanScriptFile(prev_ban_script);
        server_state.setKvOffloadFile(prev_kv_offload);
        server_state.setKvOffloadDirFile(std.testing.io, null);
        server_state.setContinueAfterThought(prev_continue_thought);
        host_http_call.updateSetAutoCheck(prev_update_auto);
        host_http_call.packUpdateSetAuto(prev_pack_auto);
    }

    var launch_args: cli_flags.LaunchArgs = .{};
    launch_args.serve_mode = true;
    launch_args.model_dir = primary_dir;
    launch_args.models_root = null;
    launch_args.hf_cache = false;
    launch_args.no_update_check = true;

    const hf_cache_on = applyServerSettings(a, io, &launch_args, false);
    try std.testing.expect(hf_cache_on);

    var env: ServeEnv = .{};
    defer env.deinit(a);
    discoverServeModels(a, io, &env, &launch_args, hf_cache_on);

    try std.testing.expect(env.discovery_storage != null);
    try std.testing.expectEqual(@as(usize, 1), env.discovery_storage.?.models.len);
    try std.testing.expectEqualStrings("mlx-community/CachedTiny", env.discovery_storage.?.models[0].id);
}

test "cli_serve: startMcpHttpListener auto-creates ~/.sushi/workspace, honors saved workspace_root, and locks --mcp-root" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.createDirPath(io, "home/.sushi");
    try tmp.dir.createDirPath(io, "saved_ws");
    try tmp.dir.createDirPath(io, "cli_ws");

    const new_home = try std.fmt.allocPrintSentinel(a, "{s}/home", .{base}, 0);
    defer a.free(new_home);
    const expected_default = try std.fmt.allocPrint(a, "{s}/home/.sushi/workspace", .{base});
    defer a.free(expected_default);
    const saved_ws = try std.fmt.allocPrint(a, "{s}/saved_ws", .{base});
    defer a.free(saved_ws);
    const cli_ws = try std.fmt.allocPrint(a, "{s}/cli_ws", .{base});
    defer a.free(cli_ws);

    const old_home = if (std.c.getenv("HOME")) |p| try std.fmt.allocPrintSentinel(a, "{s}", .{std.mem.span(p)}, 0) else null;
    defer {
        if (old_home) |oh| {
            _ = setenv("HOME", oh.ptr, 1);
            a.free(oh);
        } else _ = unsetenv("HOME");
    }
    _ = setenv("HOME", new_home.ptr, 1);

    const prev_root = server_state.shared().mcp_root;
    const prev_flag = server_state.shared().mcp_root_flag;
    const prev_locked = server_state.shared().mcp_root_locked;
    defer {
        server_state.shared().mcp_root = prev_root;
        server_state.shared().mcp_root_flag = prev_flag;
        server_state.shared().mcp_root_locked = prev_locked;
    }

    const root_mod = @import("module_root");
    const hs = if (@hasDecl(root_mod, "mcp_http_server_test")) root_mod.mcp_http_server_test else root_mod.mcp_backend.http_server;
    // 1. Default auto-creates ~/.sushi/workspace and boots HttpMcpServer confined to it.
    {
        var env: ServeEnv = .{};
        defer env.deinit(a);
        var launch: cli_flags.LaunchArgs = .{};
        try startMcpHttpListener(a, io, &env, &launch, 0);
        try std.testing.expectEqualStrings(expected_default, server_state.shared().mcp_root.?);
        try std.testing.expect(!server_state.shared().mcp_root_locked);
        try std.testing.expect(server_state.shared().mcp_root_flag == null);
        try std.testing.expect(env.mcp_server != null);
        const ms: *hs.HttpMcpServer = @ptrCast(@alignCast(env.mcp_server.?));
        try std.testing.expect(ms.ctx.allow_files);
        try std.testing.expectEqualStrings(expected_default, ms.root_owned);
    }
    try std.testing.expect(server_state.shared().mcp_root == null);

    // 2. Persisted server.board.workspace_root overrides auto-default.
    const ms_json = try std.fmt.allocPrint(a, "{{\"server\":{{\"board\":{{\"workspace_root\":\"{s}\"}}}}}}", .{saved_ws});
    defer a.free(ms_json);
    try tmp.dir.writeFile(io, .{ .sub_path = "home/.sushi/model-settings.json", .data = ms_json });
    {
        var env: ServeEnv = .{};
        defer env.deinit(a);
        var launch: cli_flags.LaunchArgs = .{};
        try startMcpHttpListener(a, io, &env, &launch, 0);
        try std.testing.expectEqualStrings(saved_ws, server_state.shared().mcp_root.?);
        try std.testing.expect(!server_state.shared().mcp_root_locked);
        const ms: *hs.HttpMcpServer = @ptrCast(@alignCast(env.mcp_server.?));
        try std.testing.expectEqualStrings(saved_ws, ms.root_owned);
    }

    // 3. Explicit CLI --mcp-root overrides saved workspace_root and marks locked = true.
    {
        var env: ServeEnv = .{};
        defer env.deinit(a);
        var launch: cli_flags.LaunchArgs = .{};
        launch.mcp_root = cli_ws;
        try startMcpHttpListener(a, io, &env, &launch, 0);
        try std.testing.expectEqualStrings(cli_ws, server_state.shared().mcp_root.?);
        try std.testing.expect(server_state.shared().mcp_root_locked);
        try std.testing.expectEqualStrings(cli_ws, server_state.shared().mcp_root_flag.?);
        const ms: *hs.HttpMcpServer = @ptrCast(@alignCast(env.mcp_server.?));
        try std.testing.expectEqualStrings(cli_ws, ms.root_owned);

        // 4. Transactional rollback: bind failure on an occupied port leaves existing state untouched & leak-free.
        var env_fail: ServeEnv = .{};
        defer env_fail.deinit(a);
        var launch_fail: cli_flags.LaunchArgs = .{};
        launch_fail.mcp_root = saved_ws;
        try expectError(error.AddressInUse, startMcpHttpListener(a, io, &env_fail, &launch_fail, mcp_call.httpPort(env.mcp_server.?)));
        try std.testing.expect(env_fail.mcp_root_storage == null);
        try std.testing.expect(env_fail.mcp_server == null);
        try std.testing.expectEqualStrings(cli_ws, server_state.shared().mcp_root.?);
        try std.testing.expectEqualStrings(cli_ws, server_state.shared().mcp_root_flag.?);
    }
}

test "cli_serve: hosted prepareServeEnv ignores ~/.sushi/model-settings.json prefix-cache budgets" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.createDirPath(io, "home/.sushi");
    try tmp.dir.createDirPath(io, "pack");
    try tmp.dir.writeFile(io, .{
        .sub_path = "home/.sushi/model-settings.json",
        .data = "{\"server\":{\"hf_cache\":true,\"prefix_cache_disk_gb\":42,\"prefix_cache_mem_gb\":7.5,\"max_concurrent\":9}}",
    });

    const new_home = try std.fmt.allocPrintSentinel(a, "{s}/home", .{base}, 0);
    defer a.free(new_home);
    const pack_dir = try std.fmt.allocPrint(a, "{s}/pack", .{base});
    defer a.free(pack_dir);

    const old_home = if (std.c.getenv("HOME")) |p| try std.fmt.allocPrintSentinel(a, "{s}", .{std.mem.span(p)}, 0) else null;
    defer {
        if (old_home) |oh| {
            _ = setenv("HOME", oh.ptr, 1);
            a.free(oh);
        } else _ = unsetenv("HOME");
    }
    _ = setenv("HOME", new_home.ptr, 1);

    const prev_disk = server_state.serverDiskCacheGb();
    const prev_ram = server_state.serverRamCacheTenths();
    const prev_mc = server_state.maxConcurrentFile();
    defer {
        server_state.setServerDiskCacheGb(prev_disk);
        server_state.setServerRamCacheTenths(prev_ram);
        server_state.setMaxConcurrentFile(prev_mc);
    }
    server_state.setServerDiskCacheGb(null);
    server_state.setServerRamCacheTenths(null);
    server_state.setMaxConcurrentFile(null);

    var env: ServeEnv = .{};
    defer env.deinit(a);
    var launch: cli_flags.LaunchArgs = .{};
    launch.serve_mode = true;
    launch.model_dir = pack_dir;
    launch.log_file_arg = "none";
    var repl_after = false;

    try prepareServeEnv(a, io, &env, &launch, null, false, null, true, true, &repl_after);
    try std.testing.expectEqual(@as(?u32, null), server_state.serverDiskCacheGb());
    try std.testing.expectEqual(@as(?u32, null), server_state.serverRamCacheTenths());
    try std.testing.expectEqual(@as(?u32, null), server_state.maxConcurrentFile());
    try std.testing.expect(env.discovery_storage == null);
}

test "PromptClient preserves unmapped EngineFailed error name across threads" {
    const t = std.testing;
    defer err_name.clearLast();
    err_name.clearLast();

    var pc: PromptClient = .{
        .allocator = t.allocator,
        .io = t.io,
        .body = "",
        .stream = false,
    };
    const worker = try std.Thread.spawn(.{}, struct {
        fn run(self: *PromptClient) void {
            err_name.setLast("CustomCrossUnitPromptErr");
            self.recordErr(error.EngineFailed);
        }
    }.run, .{&pc});
    worker.join();

    // Main thread's TLS is still empty before rethrow() restores it.
    try t.expectEqualStrings("", err_name.last());
    const res = pc.rethrow();
    try expectError(error.EngineFailed, res);
    try t.expectEqualStrings("CustomCrossUnitPromptErr", err_name.format(error.EngineFailed));
}
