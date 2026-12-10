//! Launch-flag parsing, validation, and settings-lock pinning for `sushi` (`src/main.zig`).
//!
//! Rank 0 leaf in the CLI DAG (never imports `main.zig`, `cli_dispatch.zig`, `cli_serve.zig`,
//! or `cli_offline.zig`). Preserves exact flag spellings, error messages, exit codes, and
//! settings-API lock pinning.
const std = @import("std");
const settings_resolve = @import("settings_resolve.zig");
const settings_schema = @import("settings_schema.zig");
const http = @import("http.zig");
const request_arm = @import("request_arm.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const arch_config = @import("arch/config.zig");
const arch_flags = @import("arch/flags.zig");
const trunk = @import("trunk.zig");
const generate_mod = @import("generate.zig");
const mtp_mod = @import("mtp.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
const dflash_mod = @import("dflash.zig");
const server_state = @import("server_state.zig");
const streaming_budget = @import("billing/budget.zig");
const bills_machine = @import("billing/machine.zig");
const bills_refusal = @import("billing/refusal.zig");
const scheduler_mod = @import("scheduler.zig");
const expert_plan = @import("expert_plan.zig");
const model_settings_mod = @import("model_settings.zig");
const cli_mod = @import("cli.zig");
const help = @import("help.zig");
const flag_value = @import("flag_value.zig");
const loop_spec = @import("loop_spec.zig");
const wired_pin = @import("wired_pin.zig");
const log = @import("log.zig");
const sleep_inhibit_mod = @import("sleep_inhibit.zig");
const parent_watch = @import("parent_watch.zig");

pub const DEFAULT_MODEL_DIR = ""; // pass --model <path> to specify

/// The ServerConfig fields both boot modes take from the parsed launch flags; a mode
/// adds only what is its own (`on_ready`, `default_force_mtp`).
pub const LaunchServe = struct {
    ctx_size: u32,
    timeout: u32,
    max_tokens: u32,
    temperature: ?f32,
    top_p: ?f32,
    top_k: ?u32,

    pub fn serverConfig(self: LaunchServe) server_state.ServerConfig {
        return .{
            .max_context_size = self.ctx_size,
            .request_timeout_sec = self.timeout,
            .default_max_tokens = self.max_tokens,
            .default_temperature = self.temperature,
            .default_top_p = self.top_p,
            .default_top_k = self.top_k,
        };
    }
};

/// All parsed CLI launch flags for serve, run, bench, and offline single-prompt modes.
pub const LaunchArgs = struct {
    model_dir: []const u8 = DEFAULT_MODEL_DIR,
    models_root: ?[]const u8 = null, // --model-dir for plan 05 discovery
    // Additional `--model-dir` folders, scanned after the first. Fixed-size:
    // a handful of library folders is the shape this serves, and a bound the
    // parser enforces beats an allocation the arg loop has to unwind.
    extra_roots: [7][]const u8 = undefined,
    extra_roots_n: usize = 0,
    port_flag: ?u16 = null,
    mcp_port_flag: ?u16 = null,
    mcp_port: u16 = 0,
    mcp_root: ?[]const u8 = null,
    mcp_legacy_tools: bool = false,
    fast_model_flag: ?[]const u8 = null,
    host_flag: ?[]const u8 = null,
    host: []const u8 = "",
    port: u16 = 0,
    // `--log-file <path|off>`. null = default (`~/.sushi/logs/sushi-<port>.log`).
    log_file_arg: ?[]const u8 = null,
    parent_pid: ?std.posix.pid_t = null,
    no_update_check: bool = false,
    hf_cache: bool = false,
    skip_mem_preflight: bool = false,
    no_continue_after_thought: bool = false,
    serve_mode: bool = false,
    serve_explicit: bool = false,
    stream_mode: bool = false,
    tool_flag_given: bool = false,
    prompt: ?[]const u8 = null,
    max_tokens: u32 = 100,
    // Serve-mode default for requests that omit max_tokens (0 = flag not given).
    serve_default_max_tokens: u32 = 0,
    // Serve-mode sampling defaults for requests that omit the field
    // (request > flag > model generation_config.json > hardcoded). `--temp`
    // doubles as the offline --prompt sampling temp, so track whether it was
    // explicitly given — only then does it become the serve default.
    temp_flag: ?f32 = null,
    top_p_flag: ?f32 = null,
    top_k_flag: ?u32 = null,
    ctx_size: u32 = 0, // 0 = use model default
    timeout: u32 = 300, // seconds, 0 = no timeout
    no_vision: bool = false,
    vision: bool = false,
    drafter_dir: ?[]const u8 = null, // Path to a DFlash2 assistant checkpoint
    no_drafter: bool = false, // --no-drafter: never load one, merged-in ones included
    // `--mtp` / `--no-mtp`, the last one given. `--mtp` also forces the head on where requests do not default to
    // it: an SSD-streamed pack and inherited MoE arches (server.defaultEnableMtp).
    mtp_flag: ?bool = null,
    mtp_on: bool = false,
    no_mtp: bool = false,
    kv_quant_flag: ?trunk.KVQuantConfig = null,
    // Plan 05 Phase D: multi-model caps. Defaults aim for "comfortable on
    // 32–64 GB systems running small models". Override via the
    // CLI flags below; the Swift app exposes them under Advanced settings.
    max_resident_models: u32 = 3,
    max_resident_mem_flag: ?u64 = null, // null = auto (80% of wired limit at startup)
    idle_evict_secs: ?u32 = null,
    metrics_enabled: bool = true,
    log_level_flag: ?log.Level = null,
    decode_share_flag: ?[]const u8 = null,
    tp_rank_flag: ?u32 = null,
    tp_size_flag: ?u32 = null,
    tp_coord_flag: ?[]const u8 = null,
    ibv_devices_flag: ?[]const u8 = null,
    memory_budget_tenths: u32 = 0,
    ssd_budget_bytes: u64 = 0,
    loop: loop_spec.LoopSpec = .{},
    run_opts: cli_mod.ReplOptions = .{},

    pub fn launchServe(self: *const LaunchArgs) LaunchServe {
        return .{
            .ctx_size = self.ctx_size,
            .timeout = self.timeout,
            .max_tokens = self.serve_default_max_tokens,
            .temperature = self.temp_flag,
            .top_p = self.top_p_flag,
            .top_k = self.top_k_flag,
        };
    }

    pub fn temperature(self: *const LaunchArgs) f32 {
        return self.temp_flag orelse 0.0;
    }
};

pub const ParseResult = union(enum) {
    print_version,
    print_guest_manifest,
    print_help,
    ok: LaunchArgs,
};

pub const ValidationContext = struct {
    has_bench_run: bool,
    has_run_model_dir: bool,
    use_default_models_root: bool,
};

/// Parses launch flags starting at `args[arg_start..]`. Exits 1 on invalid/unrecognized flags.
pub fn parseLaunchArgs(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    arg_start: usize,
) ParseResult {
    var out: LaunchArgs = .{};
    var i: usize = arg_start;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--version")) {
            return .print_version;
        } else if (std.mem.eql(u8, args[i], "--guest-manifest")) {
            return .print_guest_manifest;
        } else if (std.mem.eql(u8, args[i], "--help") or std.mem.eql(u8, args[i], "-h")) {
            return .print_help;
        } else if (std.mem.eql(u8, args[i], "--model") and flag_value.follows(args, i)) {
            i += 1;
            out.model_dir = cli_mod.resolveRelativeDir(allocator, io, args[i]) orelse args[i];
        } else if (std.mem.eql(u8, args[i], "--port") and flag_value.follows(args, i)) {
            i += 1;
            out.port_flag = flag_value.parsePort(args[i]) orelse {
                log.err("--port: expected an integer in 1..65535; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--mcp-port") and flag_value.follows(args, i)) {
            i += 1;
            out.mcp_port_flag = parseMcpPort(args[i]) orelse {
                log.err("--mcp-port: expected an integer in 0..65535 (0 = off); got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--mcp-root") and flag_value.follows(args, i)) {
            i += 1;
            out.mcp_root = cli_mod.resolveRelativeDir(allocator, io, args[i]) orelse args[i];
        } else if (std.mem.eql(u8, args[i], "--mcp-legacy-tools")) {
            out.mcp_legacy_tools = true;
        } else if (std.mem.eql(u8, args[i], "--fast-model") and flag_value.follows(args, i)) {
            i += 1;
            out.fast_model_flag = flag_value.parseFastModel(args[i]) orelse {
                log.err("--fast-model: expected a non-empty model id (<= {d} bytes, no control characters); got '{s}'\n", .{ flag_value.MAX_FAST_MODEL_BYTES, args[i] });
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--host") and flag_value.follows(args, i)) {
            i += 1;
            out.host_flag = args[i];
        } else if (std.mem.eql(u8, args[i], "--serve")) {
            out.serve_mode = true;
            out.serve_explicit = true;
        } else if (std.mem.eql(u8, args[i], "--think")) {
            const f = cli_mod.parseThinkFlag(if (i + 1 < args.len) args[i + 1] else null) catch {
                log.err("--think requires a model-supported value: " ++ help.think_values ++ "\n", .{});
                std.process.exit(1);
            };
            out.run_opts.think = f.think;
            if (f.consumed) i += 1;
        } else if (std.mem.eql(u8, args[i], "--tool") and flag_value.follows(args, i)) {
            i += 1;
            out.run_opts.tools = cli_mod.parseToolSwitch(args[i]) orelse {
                log.err("--tool takes on or off, not '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            out.tool_flag_given = true;
        } else if (std.mem.eql(u8, args[i], "--edit") and flag_value.follows(args, i)) {
            i += 1;
            out.run_opts.edit = cli_mod.parseToolSwitch(args[i]) orelse {
                log.err("--edit takes on or off, not '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            server_state.g_web_edit = out.run_opts.edit;
        } else if (std.mem.eql(u8, args[i], "--stream")) {
            out.stream_mode = true;
        } else if (cli_mod.isPromptFlag(args[i]) and flag_value.follows(args, i)) {
            i += 1;
            out.prompt = args[i];
        } else if (std.mem.eql(u8, args[i], "--max-tokens") and flag_value.follows(args, i)) {
            i += 1;
            out.max_tokens = flagInt(u32, "--max-tokens", args[i], 1);
            out.serve_default_max_tokens = out.max_tokens;
        } else if (std.mem.eql(u8, args[i], "--temp") and flag_value.follows(args, i)) {
            i += 1;
            out.temp_flag = flag_value.parseTemperature(args[i]) orelse {
                log.err("--temp: expected a number from 0 to 2; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--top-p") and flag_value.follows(args, i)) {
            i += 1;
            out.top_p_flag = flag_value.parseTopP(args[i]) orelse {
                log.err("--top-p: expected a number above 0 and at most 1; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--top-k") and flag_value.follows(args, i)) {
            i += 1;
            out.top_k_flag = flag_value.parseTopK(args[i]) orelse {
                log.err("--top-k: expected a whole number from 0 to 1000; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--ctx-size") and flag_value.follows(args, i)) {
            i += 1;
            out.ctx_size = flagInt(u32, "--ctx-size", args[i], 0);
        } else if (std.mem.eql(u8, args[i], "--config-overrides") and flag_value.follows(args, i)) {
            // vLLM's `--hf-overrides` analogue. Applied the moment the flag is
            // seen, so no config.json is ever parsed without it — the loaded
            // model, the registry stubs and `/v1/models` all agree on the
            // resulting document. Validated here so a typo names the flag
            // instead of surfacing as a model-load parse error.
            i += 1;
            if (!configOverridesJsonValid(args[i])) {
                log.err("--config-overrides: expected a JSON object; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            }
            model_parse.setConfigOverrides(args[i]);
            log.info("[args] config-overrides: {s}\n", .{args[i]});
        } else if (std.mem.eql(u8, args[i], "--timeout") and flag_value.follows(args, i)) {
            i += 1;
            out.timeout = flagInt(u32, "--timeout", args[i], 0);
        } else if (std.mem.eql(u8, args[i], "--no-vision")) {
            out.no_vision = true;
        } else if (std.mem.eql(u8, args[i], "--vision")) {
            out.vision = true;
        } else if (std.mem.eql(u8, args[i], "--vision-bf16")) {
            @import("vision_common.zig").vision_bf16 = true;
        } else if (std.mem.eql(u8, args[i], "--no-prevent-sleep")) {
            sleep_inhibit_mod.setEnabled(false);
        } else if (std.mem.eql(u8, args[i], "--skip-mem-preflight")) {
            out.skip_mem_preflight = true;
        } else if (std.mem.eql(u8, args[i], "--no-continue-after-thought")) {
            out.no_continue_after_thought = true;
        } else if (std.mem.eql(u8, args[i], "--no-tool-autocorrect")) {
            server_state.g_tool_autocorrect = false;
        } else if (cli_mod.isNoMtpLookupFlag(args[i])) {
            generate_mod.mtp_lookup_disabled = true;
        } else if (std.mem.eql(u8, args[i], "--drafter") and flag_value.follows(args, i)) {
            i += 1;
            out.drafter_dir = args[i];
            settings_resolve.launch.drafter = true;
        } else if (std.mem.eql(u8, args[i], "--metrics")) {
            out.metrics_enabled = true;
        } else if (std.mem.eql(u8, args[i], "--no-metrics")) {
            out.metrics_enabled = false;
        } else if (std.mem.eql(u8, args[i], "--api-key") and flag_value.follows(args, i)) {
            i += 1;
            server_state.g_api_key = requireNonEmptyKey("--api-key", "the server", args[i]);
        } else if (std.mem.eql(u8, args[i], "--internal-key-file") and flag_value.follows(args, i)) {
            i += 1;
            @import("adaptive_config.zig").paths.internal_key_file = args[i];
        } else if (std.mem.eql(u8, args[i], "--cache-transfer-key-file") and flag_value.follows(args, i)) {
            i += 1;
            @import("adaptive_config.zig").paths.cache_transfer_key_file = args[i];
        } else if (std.mem.eql(u8, args[i], "--ablation-profiles-dir") and flag_value.follows(args, i)) {
            i += 1;
            @import("adaptive_config.zig").paths.ablation_profiles_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--ablation-key-file") and flag_value.follows(args, i)) {
            i += 1;
            @import("adaptive_config.zig").paths.ablation_key_file = args[i];
        } else if (std.mem.eql(u8, args[i], "--adaptive-tp")) {
            server_state.adaptive_tp = true;
        } else if (std.mem.eql(u8, args[i], "--api-key-strict")) {
            server_state.g_api_key_strict = true;
        } else if (std.mem.eql(u8, args[i], "--api-key-env") and flag_value.follows(args, i)) {
            i += 1;
            server_state.g_api_key = requireEnvKey(allocator, "--api-key-env", "the server", args[i]);
        } else if (std.mem.eql(u8, args[i], "--admin-key") and flag_value.follows(args, i)) {
            i += 1;
            server_state.g_admin_key = requireNonEmptyKey("--admin-key", "admin routes", args[i]);
        } else if (std.mem.eql(u8, args[i], "--admin-key-env") and flag_value.follows(args, i)) {
            i += 1;
            server_state.g_admin_key = requireEnvKey(allocator, "--admin-key-env", "admin routes", args[i]);
        } else if (std.mem.eql(u8, args[i], "--drafter-min-depth") or std.mem.eql(u8, args[i], "--drafter-max-depth")) {
            const is_min = std.mem.eql(u8, args[i], "--drafter-min-depth");
            i += 1;
            const text: []const u8 = if (i < args.len) args[i] else "";
            const n = dflash_mod.parseDrafterDepth(text) catch {
                log.err("{s}: expected an integer in {d}..{d}; got '{s}'\n", .{ args[i - 1], dflash_mod.DRAFTER_DEPTH_MIN, dflash_mod.DRAFTER_DEPTH_MAX, text });
                std.process.exit(1);
            };
            if (is_min) dflash_mod.drafter_min_depth = n else dflash_mod.drafter_max_depth = n;
        } else if (std.mem.eql(u8, args[i], "--no-drafter")) {
            out.no_drafter = true;
        } else if (std.mem.eql(u8, args[i], "--no-mtp")) {
            out.no_mtp = true;
        } else if (std.mem.eql(u8, args[i], "--mtp")) {
            out.mtp_on = true;
        } else if (std.mem.eql(u8, args[i], "--mtp-min-depth") or std.mem.eql(u8, args[i], "--mtp-max-depth")) {
            const is_min = std.mem.eql(u8, args[i], "--mtp-min-depth");
            i += 1;
            const text: []const u8 = if (i < args.len) args[i] else "";
            const n = depth_bounds.parseDepth(text, mtp_mod.MAX_DEPTH) catch {
                log.err("{s}: expected an integer in 1..{d}; got '{s}'\n", .{ args[i - 1], mtp_mod.MAX_DEPTH, text });
                std.process.exit(1);
            };
            if (is_min) depth_bounds.active.min = n else depth_bounds.active.max = n;
        } else if (std.mem.eql(u8, args[i], "--max-mtp-ctx") and flag_value.follows(args, i)) {
            i += 1;
            generate_mod.max_mtp_ctx = flagInt(u32, "--max-mtp-ctx", args[i], 0);
        } else if (std.mem.eql(u8, args[i], "--log-level") and flag_value.follows(args, i)) {
            i += 1;
            const level = log.Level.fromString(args[i]) orelse {
                log.err("--log-level: expected error, warn, info or debug; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            log.setLevel(level);
            out.log_level_flag = level;
        } else if (std.mem.eql(u8, args[i], "--log-file") and flag_value.follows(args, i)) {
            i += 1;
            out.log_file_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--parent-pid") and flag_value.follows(args, i)) {
            i += 1;
            out.parent_pid = parent_watch.parseArg(args[i]) catch {
                log.err("--parent-pid: expected a process id above 1; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            server_state.host_managed = true;
        } else if (std.mem.eql(u8, args[i], "--no-update-check")) {
            out.no_update_check = true;
        } else if (std.mem.eql(u8, args[i], "--hf-cache")) {
            out.hf_cache = true;
        } else if (std.mem.eql(u8, args[i], "--rank") and flag_value.follows(args, i)) {
            i += 1;
            out.tp_rank_flag = flagInt(u32, "--rank", args[i], 0);
        } else if (std.mem.eql(u8, args[i], "--world-size") and flag_value.follows(args, i)) {
            i += 1;
            out.tp_size_flag = flagInt(u32, "--world-size", args[i], 1);
        } else if (std.mem.eql(u8, args[i], "--tp-coord") and flag_value.follows(args, i)) {
            i += 1;
            out.tp_coord_flag = args[i];
        } else if (std.mem.eql(u8, args[i], "--ibv-devices") and flag_value.follows(args, i)) {
            i += 1;
            out.ibv_devices_flag = args[i];
        } else if (removedFlagRefusal(args[i])) |line| {
            log.err("{s}\n", .{line});
            std.process.exit(1);
        } else if (std.mem.eql(u8, args[i], "--prefix-cache-mem") and flag_value.follows(args, i)) {
            // Wave 1.B — KV-bytes budget for the hot prefix cache. Accepts
            // bare numbers (bytes), a suffix of `MB`/`GB`/`KB` (case-
            // insensitive); `0`/`off` keeps RAM retention off.
            i += 1;
            const bytes = parseSizeArg(args[i]) catch {
                log.err("--prefix-cache-mem: expected '<n>{{MB,GB,KB}}' or '0'/'off'; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            server_state.prefix_cache_mem_flag = .{
                .enabled = bytes > 0,
                .bytes = bytes,
                .source = .flag,
            };
        } else if (std.mem.eql(u8, args[i], "--prefix-cache-disk") and flag_value.follows(args, i)) {
            // SSD tier for the hot prefix cache: previously-seen prefixes are
            // persisted as chunked safetensors and restored across restarts
            // and RAM evictions instead of recomputed. Byte budget with the
            // same size grammar as --prefix-cache-mem; `0`/`off` disables.
            i += 1;
            const bytes = parseSizeArg(args[i]) catch {
                log.err("--prefix-cache-disk: expected '<n>{{MB,GB,KB}}' or '0'/'off'; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            server_state.prefix_cache_disk_flag = .{
                .mode = if (bytes == 0) .off else .cap,
                .bytes = bytes,
                .source = .flag,
            };
        } else if (std.mem.eql(u8, args[i], "--preserve-thinking") and flag_value.follows(args, i)) {
            i += 1;
            model_settings_mod.preserve_thinking_flag = request_arm.parseOnOff(args[i]) orelse {
                log.err("--preserve-thinking: expected on or off; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--ssm-checkpoint-max") and flag_value.follows(args, i)) {
            i += 1;
            server_state.ssm_checkpoint_max = flagInt(u32, "--ssm-checkpoint-max", args[i], 0);
        } else if (std.mem.eql(u8, args[i], "--wired") and flag_value.follows(args, i)) {
            i += 1;
            const mode = wired_pin.parseMode(args[i]) orelse {
                log.err("--wired: expected auto, on, or off; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
            wired_pin.setMode(mode);
        } else if (std.mem.eql(u8, args[i], "--wired-margin-gib") and flag_value.follows(args, i)) {
            i += 1;
            server_state.wired_margin_flag_bytes = settings_schema.parseWiredMarginCli(args[i]) orelse {
                log.err("--wired-margin-gib: expected an integer {d}..{d}, got '{s}'\n", .{ model_settings_mod.wired_margin_gib_min, model_settings_mod.wired_margin_gib_max, args[i] });
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--expert-pick-tolerance") and flag_value.follows(args, i)) {
            i += 1;
            expert_plan.pick_tolerance = expert_plan.parsePickTolerance(args[i]) catch {
                log.err("--expert-pick-tolerance: expected a number from 0 to 0.6, got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--expert-cache-bias") and flag_value.follows(args, i)) {
            i += 1;
            model_settings_mod.expert_cache_bias_flag = expert_plan.parseCacheBias(args[i]) catch {
                log.err("--expert-cache-bias: expected off, low, medium, high, max, or a number from 0 to {d}, got '{s}'\n", .{ expert_plan.MAX_CACHE_BIAS, args[i] });
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--prefill-decode-share") and flag_value.follows(args, i)) {
            i += 1;
            out.decode_share_flag = args[i];
        } else if (std.mem.eql(u8, args[i], "--max-concurrent") and flag_value.follows(args, i)) {
            i += 1;
            const n = parseMaxConcurrent(args[i]) catch |err| switch (err) {
                error.BelowMin, error.Invalid => {
                    log.err("--max-concurrent: expected a whole number of at least 1; got '{s}'\n", .{args[i]});
                    std.process.exit(1);
                },
                error.AboveMax => {
                    log.err("--max-concurrent: expected a whole number of at most {d}; got '{s}'\n", .{ MAX_CONCURRENT_CAP, args[i] });
                    std.process.exit(1);
                },
            };
            server_state.max_concurrent = n;
            server_state.max_concurrent_flag = n;
        } else if (std.mem.eql(u8, args[i], "--model-dir") and flag_value.follows(args, i)) {
            // REPEATABLE. A user's library can live in more than one place (the
            // app's download folder, an external drive, an LM Studio tree), and
            // with one root the others are invisible to /v1/models even though
            // the picker lists them. Extras past the cap are refused loudly —
            // silently dropping a folder the user asked us to scan is the
            // silent-flag-eater class.
            i += 1;
            if (out.models_root == null) {
                out.models_root = args[i];
            } else if (out.extra_roots_n < out.extra_roots.len) {
                out.extra_roots[out.extra_roots_n] = args[i];
                out.extra_roots_n += 1;
            } else {
                log.err("--model-dir: at most {d} folders (got one more: {s})\n", .{ out.extra_roots.len + 1, args[i] });
                std.process.exit(1);
            }
        } else if (std.mem.eql(u8, args[i], "--max-resident-models") and flag_value.follows(args, i)) {
            // Plan 05 Phase D: cap on .ready entries in the registry.
            // ensureLoaded evicts LRU before loading when this would be exceeded.
            i += 1;
            out.max_resident_models = flagInt(u32, "--max-resident-models", args[i], 1);
        } else if (std.mem.eql(u8, args[i], "--max-resident-mem") and flag_value.follows(args, i)) {
            // Plan 05 Phase D: cap on summed resident bytes. Accepts the
            // same suffixes as --prefix-cache-mem. "auto" (null, the default)
            // → 80% of mlx_set_wired_limit at server start; 0 disables the cap.
            i += 1;
            if (std.mem.eql(u8, args[i], "auto")) {
                out.max_resident_mem_flag = null;
            } else {
                out.max_resident_mem_flag = parseSizeArg(args[i]) catch {
                    log.err("--max-resident-mem: expected '<n>{{MB,GB,KB}}' or 'auto'; got '{s}'\n", .{args[i]});
                    std.process.exit(1);
                };
            }
        } else if (std.mem.eql(u8, args[i], "--gpu-warm-secs") and flag_value.follows(args, i)) {
            i += 1;
            scheduler_mod.control_plane.gpu_warm_secs = flag_value.parseDigits(u32, args[i]) orelse {
                log.err("--gpu-warm-secs: expected a whole number of seconds, got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--idle-evict-secs") and flag_value.follows(args, i)) {
            // Idle eviction window. When set, `server.idleEvictLoop` unloads
            // .ready entries (refcount==0) whose last_used_ms is older than
            // this. Default off — eviction is on-demand only.
            i += 1;
            const n = flagInt(u32, "--idle-evict-secs", args[i], 0);
            out.idle_evict_secs = if (n > 0) n else null;
        } else if (std.mem.eql(u8, args[i], "--kv-quant") and flag_value.follows(args, i)) {
            i += 1;
            out.kv_quant_flag = trunk.KVQuantConfig.fromJsonValue(.{ .string = args[i] }) orelse {
                log.err("--kv-quant: expected one of {{16, 8, 6, 4}} (16 = BF16, also `off` or 0); got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--memory-budget-gb") and flag_value.follows(args, i)) {
            i += 1;
            out.memory_budget_tenths = settings_schema.parseMemoryBudgetCli(args[i]) orelse {
                log.err("--memory-budget-gb: expected a number in 0.1..512.0 with at most 1 decimal digit; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--ssd-budget-gb") and flag_value.follows(args, i)) {
            i += 1;
            out.ssd_budget_bytes = settings_schema.parseSsdBudgetCli(args[i]) orelse {
                log.err("--ssd-budget-gb: expected an integer in 1..512; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, args[i], "--ssd-prefetch") and flag_value.follows(args, i)) {
            i += 1;
            model_mod.ssd_prefetch = model_mod.parseSsdPrefetch(args[i]) orelse {
                log.err("--ssd-prefetch: expected an integer in 0..100; got '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (loop_spec.parseOption(&out.loop, args, &i)) |parsed| {
            switch (parsed) {
                .applied => {},
                .refused => |r| {
                    log.err("{s}: {s}; got '{s}'\n", .{ r.name, r.expected, r.got });
                    std.process.exit(1);
                },
            }
        } else if (arch_flags.parseOption(args, &i)) |parsed| {
            switch (parsed) {
                .applied => {},
                .refused => |r| {
                    log.err("{s}: {s}; got '{s}'\n", .{ r.name, r.expected, r.got });
                    std.process.exit(1);
                },
            }
        } else {
            // Nothing above consumed it. This loop used to end here with no
            // else at all, so an unrecognized argument was dropped in SILENCE
            // — `--model=<path>` (the '='-joined form none of the arms match)
            // booted a clean-looking headless server that then auto-picked
            // some other model. A launcher that ignores what it was asked for
            // is worse than one that refuses to start.
            const reason = cli_mod.classifyUnparsedArg(args[i], !flag_value.follows(args, i), takesValue(args[i]));
            log.err("unrecognized argument '{s}' — {s}\n", .{ args[i], reason.hint() });
            std.process.exit(1);
        }
    }
    return .{ .ok = out };
}

/// Whether the launch parser reads a value after `arg`: its own value flags, `loop_spec`'s, and every enabled arch's.
pub fn takesValue(arg: []const u8) bool {
    if (flag_value.isLaunchValueFlag(arg)) return true;
    inline for (arch_flags.options) |o| {
        if (o.takes_value and std.mem.eql(u8, arg, o.name)) return true;
    }
    return false;
}

/// `--api-key-strict` hardens key checks on a server that has a key; alone it would boot an open server that
/// looks hardened, so it is refused. Null when the pair is coherent.
pub fn apiKeyStrictRefusal(strict: bool, key: ?[]const u8) ?[]const u8 {
    if (strict and key == null) return "--api-key-strict requires --api-key, --api-key-env, --admin-key, or --admin-key-env; without a key the server would start open";
    return null;
}

/// Validates cross-flag constraints, resolves host/port binding, pins settings-API launch locks,
/// and validates draft-depth and wired-margin bounds.
pub fn validateAndFinalize(
    allocator: std.mem.Allocator,
    io: std.Io,
    parsed: *LaunchArgs,
    ctx: ValidationContext,
) !void {
    streaming_budget.checkBudgetFlagConflict(streaming_budget.memoryBudgetTenthsToBytes(parsed.memory_budget_tenths), parsed.ssd_budget_bytes) catch {
        log.err("{s}\n", .{streaming_budget.budget_flags_conflict_msg});
        std.process.exit(1);
    };
    if (apiKeyStrictRefusal(server_state.g_api_key_strict, server_state.g_api_key orelse server_state.g_admin_key)) |why| {
        log.err("{s}\n", .{why});
        std.process.exit(1);
    }
    parsed.mtp_flag = model_settings_mod.onOffFlagFrom(parsed.mtp_on, parsed.no_mtp) catch {
        log.err("--mtp and --no-mtp conflict; pass one\n", .{});
        std.process.exit(1);
    };
    model_settings_mod.vision_flag = model_settings_mod.onOffFlagFrom(parsed.vision, parsed.no_vision) catch {
        log.err("--vision and --no-vision conflict; pass one\n", .{});
        std.process.exit(1);
    };
    if (settings_resolve.launch.prefill_chunk_min) |lo| if (settings_resolve.launch.prefill_chunk_max) |hi| if (lo > hi) {
        log.err("--prefill-chunk-min {d} is above --prefill-chunk-max {d}\n", .{ lo, hi });
        std.process.exit(1);
    };

    if (ctx.has_bench_run and (parsed.host_flag != null or parsed.port_flag != null or parsed.prompt != null)) {
        log.err("sushi bench --model: --host, --port and --prompt do not apply, it starts no server\n", .{});
        std.process.exit(1);
    }
    if (ctx.has_run_model_dir and parsed.model_dir.len != 0) {
        log.err("sushi run: --model names a second model; pass one (sushi run <model>, or sushi serve --model <path>)\n", .{});
        std.process.exit(1);
    }
    if (parsed.tool_flag_given and !ctx.has_run_model_dir) {
        log.err("--tool: only valid with `sushi run <model>`\n", .{});
        std.process.exit(1);
    }
    if (parsed.stream_mode and parsed.prompt == null) {
        log.err("--stream: only valid with --prompt\n", .{});
        std.process.exit(1);
    }

    if (parsed.prompt != null and (parsed.serve_explicit or (ctx.use_default_models_root and !ctx.has_run_model_dir) or parsed.host_flag != null or parsed.port_flag != null or parsed.run_opts.tools)) {
        log.err("--prompt/-p cannot be combined with serve, --serve, --host, --port, or --tool on; it uses a private local listener and exits after one reply.\n", .{});
        return error.PromptModeConflict;
    }
    const bind = if (parsed.prompt != null or ctx.has_bench_run)
        http.resolveBind(parsed.host_flag, 0, server_state.default_port)
    else
        http.resolveBind(parsed.host_flag, parsed.port_flag, model_settings_mod.defaultPort(allocator, io));
    parsed.host = bind.host;
    parsed.port = bind.port;
    parsed.mcp_port = if (parsed.prompt != null or ctx.has_bench_run)
        0
    else
        (parsed.mcp_port_flag orelse model_settings_mod.defaultMcpPort(allocator, io));
    if (parsed.mcp_port != 0 and parsed.mcp_port == parsed.port) {
        log.err("--mcp-port ({d}) cannot be the same as the server --port ({d}); pick a distinct port (e.g. 12346)\n", .{ parsed.mcp_port, parsed.port });
        std.process.exit(1);
    }

    if (parsed.decode_share_flag) |text| {
        scheduler_mod.prefill_decode_share = @import("sched_policy.zig").parseDecodeShare(text) catch {
            log.err("--prefill-decode-share: expected a number from 0 to 0.9; got '{s}'\n", .{text});
            std.process.exit(1);
        };
        scheduler_mod.prefill_decode_share_explicit = true;
        log.info("[prefill] decode share: configured={d}, effective={d} (--prefill-decode-share)\n", .{
            scheduler_mod.prefill_decode_share, scheduler_mod.prefillDecodeShare(),
        });
    }

    server_state.loop_flag = parsed.loop;
    server_state.mcp_root = parsed.mcp_root;
    server_state.fast_model_flag = parsed.fast_model_flag;
    pinLaunchFlags(.{
        .ctx_size = parsed.ctx_size,
        .kv_quant = if (parsed.kv_quant_flag) |q| q.wireName() else null,
        .mtp = parsed.mtp_flag,
        .vision = if (parsed.vision) true else if (parsed.no_vision) false else null,
        .models_dir = parsed.models_root,
        .no_update_check = parsed.no_update_check,
        .skip_mem_preflight = parsed.skip_mem_preflight,
        .no_continue_after_thought = parsed.no_continue_after_thought,
        .hf_cache = parsed.hf_cache,
        .port = parsed.port_flag,
        .mcp_port = parsed.mcp_port_flag,
        .fast_model = parsed.fast_model_flag,
        .memory_budget_tenths = parsed.memory_budget_tenths,
        .ssd_budget_bytes = parsed.ssd_budget_bytes,
        .serve_default_max_tokens = parsed.serve_default_max_tokens,
        .loop = parsed.loop,
    });
    if (dflash_mod.drafter_min_depth) |lo| if (dflash_mod.drafter_max_depth) |hi| if (lo > hi) {
        log.err("--drafter-min-depth {d} is above --drafter-max-depth {d}\n", .{ lo, hi });
        std.process.exit(1);
    };
    depth_bounds.validate(depth_bounds.active) catch {
        log.err("--mtp-min-depth {d} is above --mtp-max-depth {d}\n", .{ depth_bounds.active.min, depth_bounds.active.max });
        std.process.exit(1);
    };
    var margin_buf: [bills_machine.WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    if (bills_machine.wiredMarginRefusal(&margin_buf, bills_machine.ceilingNow())) |why| {
        log.err("{s}\n", .{why});
        std.process.exit(1);
    }
}

/// `--config-overrides` takes a JSON OBJECT (every field it names is merged into
/// config.json). Parsed here purely to fail the launch on a typo; the merge
/// itself happens per-config in `model.parseConfigFromJson`.
fn configOverridesJsonValid(raw: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), raw, .{}) catch return false;
    return v == .object;
}

fn requireNonEmptyKey(flag: []const u8, target: []const u8, value: []const u8) []const u8 {
    if (value.len == 0) {
        log.err("{s}: the key is empty, so {s} would start without authentication; leave the flag out to run open\n", .{ flag, target });
        std.process.exit(1);
    }
    return value;
}

fn requireEnvKey(allocator: std.mem.Allocator, flag: []const u8, target: []const u8, env_name: []const u8) []const u8 {
    const name = std.fmt.allocPrintSentinel(allocator, "{s}", .{env_name}, 0) catch null;
    defer if (name) |n| allocator.free(n);
    const key: []const u8 = if (name) |name_z| (if (std.c.getenv(name_z.ptr)) |value| std.mem.span(value) else "") else "";
    if (key.len == 0) {
        log.err("{s}: environment variable '{s}' is unset or empty, so {s} would start without authentication\n", .{ flag, env_name, target });
        std.process.exit(1);
    }
    return key;
}

/// The line a removed launch flag refuses with, naming both replacements and their values; null for any other argument.
pub const removedFlagRefusal = settings_schema.removedFlagRefusal;

/// Records which launch flags were given, so the settings API shows their keys locked: a flag outranks the file.
pub fn pinLaunchFlags(given: struct {
    ctx_size: u32,
    kv_quant: ?[]const u8,
    mtp: ?bool,
    vision: ?bool,
    models_dir: ?[]const u8,
    no_update_check: bool,
    skip_mem_preflight: bool = false,
    no_continue_after_thought: bool = false,
    hf_cache: bool = false,
    port: ?u16 = null,
    mcp_port: ?u16 = null,
    fast_model: ?[]const u8 = null,
    memory_budget_tenths: u32 = 0,
    ssd_budget_bytes: u64 = 0,
    serve_default_max_tokens: u32 = 0,
    loop: loop_spec.LoopSpec = .{},
}) void {
    const locks = &model_settings_mod.launch_locks;
    if (given.ctx_size > 0) locks.modelMut("ctx_size").pin("{d}", .{given.ctx_size});
    if (given.kv_quant) |q| locks.modelMut("kv_quant").pin("{s}", .{q});
    if (given.mtp) |m| locks.modelMut("mtp").pin("{s}", .{if (m) "on" else "off"});
    if (given.memory_budget_tenths != 0) {
        var mbuf: [16]u8 = undefined;
        const text = bills_refusal.formatTenthsGb(&mbuf, given.memory_budget_tenths);
        locks.modelMut("memory_budget_gb").pin("{s}", .{text});
        locks.modelMut("ssd_budget_gb").pin("--memory-budget-gb {s}", .{text});
    }
    if (given.ssd_budget_bytes != 0) {
        locks.modelMut("ssd_budget_gb").pin("{d}", .{given.ssd_budget_bytes >> 30});
        locks.modelMut("memory_budget_gb").pin("--ssd-budget-gb {d}", .{given.ssd_budget_bytes >> 30});
    }
    if (model_mod.ssd_prefetch) |p| locks.modelMut("ssd_prefetch").pin("{d}", .{p});
    inline for (comptime std.meta.tags(arch_config.Tag)) |t| {
        if (comptime arch_config.coolerOptOut(t)) |o| if (model_mod.cooler_off.contains(t)) locks.modelMut(o.setting).pin("{s}", .{o.flag});
    }
    if (model_settings_mod.preserve_thinking_flag) |p| locks.modelMut("preserve_thinking").pin("{s}", .{if (p) "on" else "off"});
    if (model_settings_mod.expert_cache_bias_flag) |b| {
        var bias_buf: [32]u8 = undefined;
        locks.modelMut("expert_cache_bias").pin("{s}", .{b.formatLabel(&bias_buf)});
    }
    if (settings_resolve.launch.prefill_chunk_max) |n| locks.modelMut("prefill_chunk_max").pin("{d}", .{n});
    if (settings_resolve.launch.prefill_chunk_min) |n| locks.modelMut("prefill_chunk_min").pin("{d}", .{n});
    if (given.serve_default_max_tokens > 0) locks.modelMut("max_tokens").pin("{d}", .{given.serve_default_max_tokens});
    if (given.vision) |v| locks.modelMut("vision").pin("{s}", .{if (v) "on" else "off"});
    if (model_parse.configOverridesSetRope()) locks.modelMut("yarn_factor").pin("--config-overrides", .{});
    if (server_state.prefix_cache_disk_flag) |disk| {
        var size_buf: [32]u8 = undefined;
        const text = model_settings_mod.sizeText(&size_buf, disk.bytes);
        locks.prefix_cache_disk_gb.pin("{s}", .{text});
        locks.modelMut("prefix_cache_disk_gb").pin("{s}", .{text});
    }
    if (server_state.prefix_cache_mem_flag) |ram| {
        var size_buf: [32]u8 = undefined;
        const text = model_settings_mod.sizeText(&size_buf, ram.bytes);
        locks.prefix_cache_mem_gb.pin("{s}", .{text});
        locks.modelMut("prefix_cache_mem_gb").pin("{s}", .{text});
    }
    if (server_state.wired_margin_flag_bytes) |b| locks.wired_margin_gib.pin("{d}", .{b >> 30});
    if (server_state.max_concurrent_flag) |n| {
        locks.max_concurrent.pin("{d}", .{n});
        locks.modelMut("max_concurrent").pin("{d}", .{n});
    }
    if (given.models_dir) |d| locks.models_dir.pin("{s}", .{d});
    if (given.port) |p| locks.port.pin("{d}", .{p});
    if (given.mcp_port) |p| locks.mcp_port.pin("{d}", .{p});
    if (given.fast_model) |m| locks.fast_model.pin("{s}", .{m});
    if (given.skip_mem_preflight) locks.skip_mem_preflight.pin("--skip-mem-preflight", .{});
    if (given.no_continue_after_thought) locks.continue_after_thought.pin("--no-continue-after-thought", .{});
    if (given.hf_cache) locks.hf_cache.pin("--hf-cache", .{});
    if (given.no_update_check) {
        locks.update_check.pin("--no-update-check", .{});
        locks.pack_update_check.pin("--no-update-check", .{});
    }
    if (given.loop.no_loop) {
        locks.modelMut("loop").pin("{s}", .{if (given.loop.loop_flag_given) "--loop off" else "--no-loop"});
    } else if (given.loop.enabled) {
        if (given.loop.dir) |d| {
            locks.modelMut("loop").pin("--loop {s}", .{d});
        } else {
            locks.modelMut("loop").pin("--loop", .{});
        }
    } else if (given.loop.depth) |d| {
        locks.modelMut("loop").pin("--loop-depth {d}", .{d});
    }
    if (given.loop.depth) |d| locks.modelMut("loop_depth").pin("{d}", .{d});
    if (given.loop.cd_omega_given) locks.modelMut("loop_cd_omega").pin("{d}", .{given.loop.cd_omega});
    if (given.loop.cd_ref_given) locks.modelMut("loop_cd_ref").pin("{s}", .{@tagName(given.loop.cd_ref)});
    if (given.loop.exit_cos_given) locks.modelMut("loop_exit_cos").pin("{d}", .{given.loop.exit_cos});
}

/// Parses `--mcp-port <n>`: 0 (off) or 1..65535.
pub fn parseMcpPort(text: []const u8) ?u16 {
    if (std.mem.eql(u8, text, "0") or std.ascii.eqlIgnoreCase(text, "off")) return 0;
    return flag_value.parsePort(text);
}

/// Upper bound on `--max-concurrent` so scheduler slot-cap arithmetic (`cap + 32`) never wraps `u32`.
pub const MAX_CONCURRENT_CAP: u32 = 4096;

pub fn parseMaxConcurrent(text: []const u8) error{ Invalid, BelowMin, AboveMax }!u32 {
    const n = flag_value.parseDigits(u32, text) orelse return error.Invalid;
    if (n < 1) return error.BelowMin;
    if (n > MAX_CONCURRENT_CAP) return error.AboveMax;
    return n;
}

/// A flag's whole-number value, or a named error and exit: a bad value never falls back to a default.
fn flagInt(comptime T: type, flag: []const u8, text: []const u8, min: T) T {
    return cli_mod.parseFlagInt(T, text, min) orelse {
        log.err("{s}: expected a whole number of at least {d}; got '{s}'\n", .{ flag, min, text });
        std.process.exit(1);
    };
}

/// Parse a size-style CLI argument: bare integer = bytes, suffix `KB`/`MB`/
/// `GB` (case-insensitive) multiplies by 1024^N, "0"/"off" = 0. Used by
/// `--prefix-cache-mem` and `--prefix-cache-disk`; returns `error.InvalidSize` on malformed input.
pub fn parseSizeArg(s: []const u8) !u64 {
    return @import("prefix_policy.zig").parseSizeArg(s);
}

test "parseSizeArg refuses a size that overflows 64 bits instead of wrapping it" {
    try std.testing.expectEqual(@as(u64, 3 * 1024 * 1024 * 1024), try parseSizeArg("3GB"));
    try std.testing.expectEqual(@as(u64, 0), try parseSizeArg("off"));
    try std.testing.expectError(error.InvalidSize, parseSizeArg("99999999999999999GB"));
    try std.testing.expectError(error.InvalidSize, parseSizeArg("x"));
}

test "both boot modes build their server defaults from the same launch flags" {
    const launch = LaunchServe{
        .ctx_size = 32768,
        .timeout = 77,
        .max_tokens = 4096,
        .temperature = 0.3,
        .top_p = 0.8,
        .top_k = 20,
    };
    const cfg = launch.serverConfig();
    try std.testing.expectEqual(@as(?f32, 0.3), cfg.default_temperature);
    try std.testing.expectEqual(@as(?f32, 0.8), cfg.default_top_p);
    try std.testing.expectEqual(@as(?u32, 20), cfg.default_top_k);
    try std.testing.expectEqual(@as(u32, 4096), cfg.default_max_tokens);
    try std.testing.expectEqual(@as(u32, 32768), cfg.max_context_size);

    var unset = launch;
    unset.temperature = null;
    unset.top_p = null;
    unset.top_k = null;
    const none = unset.serverConfig();
    try std.testing.expectEqual(@as(?f32, null), none.default_temperature);
    try std.testing.expectEqual(@as(?u32, null), none.default_top_k);
}

test "launch flags: --prefill-chunk is gone and refuses by name, naming both replacements and their values" {
    try std.testing.expectEqualStrings("--prefill-chunk is removed: use --prefill-chunk-max <n> and --prefill-chunk-min <n> (512, 1024, 2048, 4096, 8192 or 16384 rows)", removedFlagRefusal("--prefill-chunk").?);
    try std.testing.expectEqualStrings("--prefill-chunk is removed: use --prefill-chunk-max <n> and --prefill-chunk-min <n> (512, 1024, 2048, 4096, 8192 or 16384 rows)", removedFlagRefusal("--prefill-chunk=4096").?);
    try std.testing.expect(removedFlagRefusal("--prefill-chunk-max") == null);
    try std.testing.expect(removedFlagRefusal("--prefill-chunk-min") == null);
}

test "launch flags: --prefix-cache-entries is gone and refuses by name, naming what replaces it" {
    const want = "--prefix-cache-entries is removed: a model's RAM prefix cache keeps as many finished conversations as its max_concurrent; set max_concurrent (--max-concurrent), and --prefix-cache-mem or the model's max_kv_tokens to bound its memory";
    try std.testing.expectEqualStrings(want, removedFlagRefusal("--prefix-cache-entries").?);
    try std.testing.expectEqualStrings(want, removedFlagRefusal("--prefix-cache-entries=32").?);
    try std.testing.expect(removedFlagRefusal("--prefix-cache-mem") == null);
}

test "launch flags: --prefill-chunk-max and --prefill-chunk-min pin their keys, and no flag leaves them free" {
    const saved = model_settings_mod.launch_locks;
    defer model_settings_mod.launch_locks = saved;
    const launch_was = settings_resolve.launch;
    defer settings_resolve.launch = launch_was;
    model_settings_mod.launch_locks = .{};
    settings_resolve.launch = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.launch_locks.model("prefill_chunk_max").?.set);
    try std.testing.expect(!model_settings_mod.launch_locks.model("prefill_chunk_min").?.set);
    settings_resolve.launch = .{ .prefill_chunk_max = 4096, .prefill_chunk_min = 512 };
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expectEqualStrings("4096", model_settings_mod.launch_locks.model("prefill_chunk_max").?.text());
    try std.testing.expectEqualStrings("512", model_settings_mod.launch_locks.model("prefill_chunk_min").?.text());
}

test "launch flags: --port pins server.port as typed, and no flag leaves it free" {
    const saved = model_settings_mod.launch_locks;
    defer model_settings_mod.launch_locks = saved;
    model_settings_mod.launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.launch_locks.port.set);
    try std.testing.expect(!model_settings_mod.launch_locks.mcp_port.set);
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .port = 8080, .mcp_port = 12346 });
    try std.testing.expectEqualStrings("8080", model_settings_mod.launch_locks.port.text());
    try std.testing.expectEqualStrings("12346", model_settings_mod.launch_locks.mcp_port.text());
    try std.testing.expectEqual(@as(?u16, 0), parseMcpPort("0"));
    try std.testing.expectEqual(@as(?u16, 0), parseMcpPort("off"));
    try std.testing.expectEqual(@as(?u16, 12346), parseMcpPort("12346"));
    try std.testing.expectEqual(@as(?u16, null), parseMcpPort("70000"));
}

test "launch flags: --no-update-check pins both automatic update checks, and no flag pins neither" {
    const saved = model_settings_mod.launch_locks;
    defer model_settings_mod.launch_locks = saved;
    model_settings_mod.launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.launch_locks.update_check.set);
    try std.testing.expect(!model_settings_mod.launch_locks.pack_update_check.set);
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = true });
    try std.testing.expectEqualStrings("--no-update-check", model_settings_mod.launch_locks.update_check.text());
    try std.testing.expectEqualStrings("--no-update-check", model_settings_mod.launch_locks.pack_update_check.text());
}

test "launch flags: --skip-mem-preflight pins server.skip_mem_preflight, and no flag leaves it free" {
    const saved = model_settings_mod.launch_locks;
    defer model_settings_mod.launch_locks = saved;
    model_settings_mod.launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.launch_locks.skip_mem_preflight.set);
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .skip_mem_preflight = true });
    try std.testing.expectEqualStrings("--skip-mem-preflight", model_settings_mod.launch_locks.skip_mem_preflight.text());
}

test "launch flags: --hf-cache pins server.hf_cache, and no flag leaves it free" {
    const saved = model_settings_mod.launch_locks;
    defer model_settings_mod.launch_locks = saved;
    model_settings_mod.launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.launch_locks.hf_cache.set);
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .hf_cache = true });
    try std.testing.expectEqualStrings("--hf-cache", model_settings_mod.launch_locks.hf_cache.text());
}

test "launch flags: --wired-margin-gib pins server.wired_margin_gib to the flag's value, and no flag leaves it free" {
    const saved = model_settings_mod.launch_locks;
    const flag_was = server_state.wired_margin_flag_bytes;
    defer {
        model_settings_mod.launch_locks = saved;
        server_state.wired_margin_flag_bytes = flag_was;
    }
    model_settings_mod.launch_locks = .{};
    server_state.wired_margin_flag_bytes = null;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.launch_locks.wired_margin_gib.set);
    server_state.wired_margin_flag_bytes = 5 << 30;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expectEqualStrings("5", model_settings_mod.launch_locks.wired_margin_gib.text());
}

test "launch flags: --max-concurrent pins the saved server key and every model's own key, and no flag leaves both free" {
    const saved = model_settings_mod.launch_locks;
    const flag_was = server_state.max_concurrent_flag;
    defer {
        model_settings_mod.launch_locks = saved;
        server_state.max_concurrent_flag = flag_was;
    }
    model_settings_mod.launch_locks = .{};
    server_state.max_concurrent_flag = null;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.launch_locks.max_concurrent.set);
    try std.testing.expect(!model_settings_mod.launch_locks.model("max_concurrent").?.set);
    server_state.max_concurrent_flag = 4;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expectEqualStrings("4", model_settings_mod.launch_locks.max_concurrent.text());
    try std.testing.expectEqualStrings("4", model_settings_mod.launch_locks.model("max_concurrent").?.text());
}

test "launch flags: --prefix-cache-disk and --prefix-cache-mem pin both the server key and every model's own key" {
    const saved = model_settings_mod.launch_locks;
    const disk_was = server_state.prefix_cache_disk_flag;
    const mem_was = server_state.prefix_cache_mem_flag;
    defer {
        model_settings_mod.launch_locks = saved;
        server_state.prefix_cache_disk_flag = disk_was;
        server_state.prefix_cache_mem_flag = mem_was;
    }
    model_settings_mod.launch_locks = .{};
    server_state.prefix_cache_disk_flag = null;
    server_state.prefix_cache_mem_flag = null;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.launch_locks.prefix_cache_disk_gb.set);
    try std.testing.expect(!model_settings_mod.launch_locks.model("prefix_cache_disk_gb").?.set);
    try std.testing.expect(!model_settings_mod.launch_locks.prefix_cache_mem_gb.set);
    try std.testing.expect(!model_settings_mod.launch_locks.model("prefix_cache_mem_gb").?.set);

    server_state.prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    server_state.prefix_cache_mem_flag = .{ .enabled = true, .bytes = 4 << 30, .source = .flag };
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expectEqualStrings("0", model_settings_mod.launch_locks.prefix_cache_disk_gb.text());
    try std.testing.expectEqualStrings("0", model_settings_mod.launch_locks.model("prefix_cache_disk_gb").?.text());
    try std.testing.expectEqualStrings("4GB", model_settings_mod.launch_locks.prefix_cache_mem_gb.text());
    try std.testing.expectEqualStrings("4GB", model_settings_mod.launch_locks.model("prefix_cache_mem_gb").?.text());
}

test "a launch margin of 0 pins the saved setting instead of leaving it free" {
    const saved = model_settings_mod.launch_locks;
    const flag_was = server_state.wired_margin_flag_bytes;
    defer {
        model_settings_mod.launch_locks = saved;
        server_state.wired_margin_flag_bytes = flag_was;
    }
    model_settings_mod.launch_locks = .{};
    server_state.wired_margin_flag_bytes = 0;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(model_settings_mod.launch_locks.wired_margin_gib.set);
    try std.testing.expectEqualStrings("0", model_settings_mod.launch_locks.wired_margin_gib.text());
}

test "launch flags: --config-overrides pins yarn_factor only when it names the RoPE or the window" {
    const saved = model_settings_mod.launch_locks;
    defer model_settings_mod.launch_locks = saved;
    defer model_parse.setConfigOverrides(null);
    model_settings_mod.launch_locks = .{};
    model_parse.setConfigOverrides("{\"text_config\":{\"num_experts_per_tok\":4}}");
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.launch_locks.model("yarn_factor").?.set);
    model_parse.setConfigOverrides("{\"text_config\":{\"rope_parameters\":{\"factor\":4}}}");
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expectEqualStrings("--config-overrides", model_settings_mod.launch_locks.model("yarn_factor").?.text());
}

test "launch flags: each arch's Sushi Cooler opt-out flag pins that arch's model setting, and no flag leaves it free" {
    const saved_off = model_mod.cooler_off;
    defer model_mod.cooler_off = saved_off;
    const saved = model_settings_mod.launch_locks;
    defer model_settings_mod.launch_locks = saved;
    inline for (comptime std.meta.tags(arch_config.Tag)) |t| {
        if (comptime arch_config.coolerOptOut(t)) |o| {
            model_settings_mod.launch_locks = .{};
            model_mod.cooler_off = .empty;
            pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
            try std.testing.expect(!model_settings_mod.launch_locks.model(o.setting).?.set);
            model_mod.cooler_off.insert(t);
            pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
            try std.testing.expectEqualStrings(o.flag, model_settings_mod.launch_locks.model(o.setting).?.text());
        }
    }
}

test "launch flags: --loop, --no-loop, --loop-depth, --loopcd-omega, and --loopcd-ref pin their model settings keys" {
    const saved = model_settings_mod.launch_locks;
    defer model_settings_mod.launch_locks = saved;

    model_settings_mod.launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    for ([_][]const u8{ "loop", "loop_depth", "loop_cd_omega", "loop_cd_ref", "loop_exit_cos" }) |k| {
        try std.testing.expect(!model_settings_mod.launch_locks.model(k).?.set);
    }

    model_settings_mod.launch_locks = .{};
    pinLaunchFlags(.{
        .ctx_size = 0,
        .kv_quant = null,
        .mtp = null,
        .vision = null,
        .models_dir = null,
        .no_update_check = false,
        .loop = .{ .enabled = true, .dir = "/tmp/my-loop", .loop_flag_given = true, .depth = 4, .cd_omega = 0.25, .cd_omega_given = true, .cd_ref = .first, .cd_ref_given = true, .exit_cos = 0.999, .exit_cos_given = true },
    });
    try std.testing.expectEqualStrings("--loop /tmp/my-loop", model_settings_mod.launch_locks.model("loop").?.text());
    try std.testing.expectEqualStrings("4", model_settings_mod.launch_locks.model("loop_depth").?.text());
    try std.testing.expectEqualStrings("0.25", model_settings_mod.launch_locks.model("loop_cd_omega").?.text());
    try std.testing.expectEqualStrings("first", model_settings_mod.launch_locks.model("loop_cd_ref").?.text());
    try std.testing.expectEqualStrings("0.999", model_settings_mod.launch_locks.model("loop_exit_cos").?.text());

    model_settings_mod.launch_locks = .{};
    pinLaunchFlags(.{
        .ctx_size = 0,
        .kv_quant = null,
        .mtp = null,
        .vision = null,
        .models_dir = null,
        .no_update_check = false,
        .loop = .{ .no_loop = true },
    });
    try std.testing.expectEqualStrings("--no-loop", model_settings_mod.launch_locks.model("loop").?.text());
    try std.testing.expect(!model_settings_mod.launch_locks.model("loop_depth").?.set);

    model_settings_mod.launch_locks = .{};
    pinLaunchFlags(.{
        .ctx_size = 0,
        .kv_quant = null,
        .mtp = null,
        .vision = null,
        .models_dir = null,
        .no_update_check = false,
        .loop = .{ .no_loop = true, .loop_flag_given = true },
    });
    try std.testing.expectEqualStrings("--loop off", model_settings_mod.launch_locks.model("loop").?.text());
}

test "L-47: parseMaxConcurrent enforces 1..MAX_CONCURRENT_CAP so cap + 32 cannot wrap u32" {
    try std.testing.expectEqual(@as(u32, 1), try parseMaxConcurrent("1"));
    try std.testing.expectEqual(@as(u32, 16), try parseMaxConcurrent("16"));
    try std.testing.expectEqual(MAX_CONCURRENT_CAP, try parseMaxConcurrent("4096"));
    try std.testing.expectError(error.BelowMin, parseMaxConcurrent("0"));
    try std.testing.expectError(error.AboveMax, parseMaxConcurrent("4097"));
    try std.testing.expectError(error.AboveMax, parseMaxConcurrent("4294967295"));
    try std.testing.expectError(error.Invalid, parseMaxConcurrent("-1"));
    try std.testing.expectError(error.Invalid, parseMaxConcurrent("abc"));
    try std.testing.expectError(error.Invalid, parseMaxConcurrent("+4"));
    try std.testing.expectError(error.Invalid, parseMaxConcurrent("1_6"));
}

test "launch flags: a value flag in the last slot is missing its value, an unknown one is unknown" {
    try std.testing.expect(takesValue("--model"));
    try std.testing.expect(takesValue("--prefill-chunk-max"));
    try std.testing.expect(takesValue("--loop-depth"));
    try std.testing.expect(!takesValue("--bogus"));
    try std.testing.expect(!takesValue("--serve"));
    try std.testing.expectEqual(cli_mod.ArgReject.missing_value, cli_mod.classifyUnparsedArg("--model", true, takesValue("--model")));
    try std.testing.expectEqual(cli_mod.ArgReject.unknown, cli_mod.classifyUnparsedArg("--bogus", true, takesValue("--bogus")));
    // Every listed value flag is one --help documents.
    for (flag_value.launch_value_flags) |f| try std.testing.expect(helpDocuments(f));
}

/// Whether `--help` names `flag` as a whole word (space before it, space or comma after).
fn helpDocuments(flag: []const u8) bool {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, help.text, from, flag)) |at| : (from = at + 1) {
        const end = at + flag.len;
        if (at == 0 or help.text[at - 1] != ' ' or end >= help.text.len) continue;
        if (help.text[end] == ' ' or help.text[end] == ',') return true;
    }
    return false;
}

test "launch flags: --api-key-strict without a key is refused by name" {
    try std.testing.expectEqualStrings("--api-key-strict requires --api-key, --api-key-env, --admin-key, or --admin-key-env; without a key the server would start open", apiKeyStrictRefusal(true, null).?);
    try std.testing.expect(apiKeyStrictRefusal(true, "k") == null);
    try std.testing.expect(apiKeyStrictRefusal(false, null) == null);
}

test "launch flags: --admin-key sets g_admin_key and pairs with --api-key-strict" {
    const a = std.testing.allocator;
    const prev_api = server_state.g_api_key;
    const prev_admin = server_state.g_admin_key;
    const prev_strict = server_state.g_api_key_strict;
    defer {
        server_state.g_api_key = prev_api;
        server_state.g_admin_key = prev_admin;
        server_state.g_api_key_strict = prev_strict;
    }
    server_state.g_api_key = null;
    server_state.g_admin_key = null;
    server_state.g_api_key_strict = false;

    const args = [_][]const u8{ "sushi", "--model", "/tmp/m", "--prompt", "hi", "--admin-key", "adm-s3cret", "--api-key-strict" };
    var parsed = switch (parseLaunchArgs(a, std.testing.io, &args, 1)) {
        .ok => |p| p,
        else => return error.UnexpectedNonOk,
    };
    try std.testing.expect(server_state.g_api_key == null);
    try std.testing.expectEqualStrings("adm-s3cret", server_state.g_admin_key.?);
    try std.testing.expect(server_state.g_api_key_strict);
    try std.testing.expect(apiKeyStrictRefusal(server_state.g_api_key_strict, server_state.g_api_key orelse server_state.g_admin_key) == null);
    try validateAndFinalize(a, std.testing.io, &parsed, .{
        .has_bench_run = false,
        .has_run_model_dir = false,
        .use_default_models_root = false,
    });
}

test "R3A-10: CLI --temp and --top-k bounds match request_fields" {
    const a = std.testing.allocator;
    const request_fields = @import("request_fields.zig");

    // Out-of-range values rejected by /v1/chat/completions are rejected by flag_value before launch.
    try std.testing.expectEqual(@as(?f32, null), flag_value.parseTemperature("3.0"));
    try std.testing.expectEqual(@as(?u32, null), flag_value.parseTopK("2000"));

    // Maximum accepted CLI values pass request_fields.check(.chat, ...).
    const args = [_][]const u8{ "sushi", "--model", "/tmp/m", "--prompt", "hi", "--temp", "2.0", "--top-k", "1000" };
    var parsed = switch (parseLaunchArgs(a, std.testing.io, &args, 1)) {
        .ok => |p| p,
        else => return error.UnexpectedNonOk,
    };
    try validateAndFinalize(a, std.testing.io, &parsed, .{
        .has_bench_run = false,
        .has_run_model_dir = false,
        .use_default_models_root = false,
    });

    const body = try cli_mod.buildPromptBody(a, parsed.prompt.?, parsed.run_opts.think, .{
        .max_tokens = parsed.max_tokens,
        .temperature = parsed.temperature(),
        .top_p = parsed.top_p_flag orelse 1.0,
        .top_k = parsed.top_k_flag orelse 0,
    });
    defer a.free(body);

    var doc = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer doc.deinit();
    var fault_buf: [256]u8 = undefined;
    try std.testing.expect(request_fields.check(.chat, &fault_buf, doc.value.object) == .ok);
}

test "issue #790: launch flags --wired sets wired_pin mode for auto, on, and off" {
    const a = std.testing.allocator;
    const saved = wired_pin.getMode();
    defer wired_pin.setMode(saved);

    inline for (.{
        .{ "on", wired_pin.Mode.on },
        .{ "off", wired_pin.Mode.off },
        .{ "auto", wired_pin.Mode.auto },
    }) |case| {
        const args = [_][]const u8{ "sushi", "--model", "/tmp/m", "--prompt", "hi", "--wired", case[0] };
        _ = switch (parseLaunchArgs(a, std.testing.io, &args, 1)) {
            .ok => |p| p,
            else => return error.UnexpectedNonOk,
        };
        try std.testing.expectEqual(case[1], wired_pin.getMode());
    }
    try std.testing.expect(takesValue("--wired"));
}

test "launch flags: --fast-model parses model ID and pins server.board.fast_model lock" {
    const a = std.testing.allocator;
    const saved_locks = model_settings_mod.launch_locks;
    const saved_fast = server_state.fast_model_flag;
    const saved_root = server_state.mcp_root;
    defer {
        model_settings_mod.launch_locks = saved_locks;
        server_state.fast_model_flag = saved_fast;
        server_state.mcp_root = saved_root;
    }
    model_settings_mod.launch_locks = .{};
    server_state.fast_model_flag = null;

    const args = [_][]const u8{ "sushi", "--serve", "--fast-model", "small-4bpw" };
    var parsed = switch (parseLaunchArgs(a, std.testing.io, &args, 1)) {
        .ok => |p| p,
        else => return error.UnexpectedNonOk,
    };
    try std.testing.expectEqualStrings("small-4bpw", parsed.fast_model_flag.?);
    try validateAndFinalize(a, std.testing.io, &parsed, .{
        .has_bench_run = false,
        .has_run_model_dir = false,
        .use_default_models_root = false,
    });
    try std.testing.expectEqualStrings("small-4bpw", server_state.fast_model_flag.?);
    try std.testing.expect(model_settings_mod.launch_locks.fast_model.set);
    try std.testing.expectEqualStrings("small-4bpw", model_settings_mod.launch_locks.fast_model.text());

    // Without --fast-model, lock stays unset.
    model_settings_mod.launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.launch_locks.fast_model.set);
}
