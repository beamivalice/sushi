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
const arch_flags = @import("arch/flags.zig");
const trunk = @import("trunk.zig");
const generate_mod = @import("generate.zig");
const mtp_mod = @import("mtp.zig");
const depth_bounds = @import("mtp_depth_bounds.zig");
const server_state = @import("server_state.zig");
const runtime_state = @import("runtime_state.zig");
const streaming_budget = @import("billing/budget.zig");
const bills_machine = @import("billing/machine.zig");
const bills_refusal = @import("billing/refusal.zig");
const scheduler_mod = @import("scheduler/state.zig");
const expert_plan = @import("expert_plan_types.zig");
const model_settings_mod = @import("model_settings.zig");
const cli_mod = @import("cli_parse.zig");
const help = @import("help.zig");
const flag_value = @import("flag_value.zig");
const loop_spec = @import("loop_spec.zig");
const lora_spec = @import("lora_spec.zig");
const wired_pin = @import("wired_pin.zig");
const script_ban = @import("text_chat.zig").script_ban;
const kv_offload_types = @import("kv_offload/types.zig");
const log = @import("log.zig");
const sleep_inhibit_mod = @import("sleep_inhibit.zig");
const expectError = @import("test_expect.zig").expectError;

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
/// Typed CLI tri-state + conflict latch for paired `--foo` / `--no-foo` flags.
/// Replaces disconnected `foo: bool`, `no_foo: bool`, `foo_flag: ?bool` bags so
/// contradicting flags are latched once at parse time and resolved exhaustively in
/// `tryValidateAndFinalize`.
pub fn FlagOverride(comptime T: type) type {
    return union(enum) {
        unset,
        set: T,
        conflict,

        const Self = @This();

        pub fn apply(self: *Self, value: T) void {
            switch (self.*) {
                .unset => self.* = .{ .set = value },
                .set => |cur| {
                    if (!std.meta.eql(cur, value)) self.* = .conflict;
                },
                .conflict => {},
            }
        }

        pub fn resolve(self: Self) error{Conflict}!?T {
            return switch (self) {
                .unset => null,
                .set => |v| v,
                .conflict => error.Conflict,
            };
        }

        pub fn toOptional(self: Self) ?T {
            return switch (self) {
                .unset, .conflict => null,
                .set => |v| v,
            };
        }
    };
}

/// Resolved CLI vision policy across `--vision` / `--no-vision` and
/// `--vision-dynamic` / `--no-vision-dynamic`.
pub const VisionCliMode = enum {
    off,
    resident,
    dynamic,
};

pub const LaunchArgs = struct {
    model_dir: []const u8 = DEFAULT_MODEL_DIR,
    alias_flag: ?[]const u8 = null,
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
    vision_override: FlagOverride(bool) = .unset,
    vision_dynamic_override: FlagOverride(bool) = .unset,
    // `--mtp` / `--no-mtp`. `--mtp` also forces the head on where requests do not default to
    // it: an SSD-streamed pack and inherited MoE arches (server.defaultEnableMtp).
    mtp_override: FlagOverride(bool) = .unset,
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
    tp_reconnect_ms_flag: ?u32 = null,
    memory_budget_tenths: u32 = 0,
    weight_budget_tenths: u32 = 0,
    weight_budget_given: bool = false,
    ssd_budget_bytes: u64 = 0,
    ssd_budget_given: bool = false,
    loop: loop_spec.LoopSpec = .{},
    lora: lora_spec.LoraSpec = .{},
    mtp_lora: lora_spec.LoraSpec = .{},
    ban_script_flag: ?script_ban.Script = null,
    kv_offload_flag: ?kv_offload_types.Mode = null,
    kv_offload_dir_flag: ?[]const u8 = null,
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

    pub fn visionFlag(self: *const LaunchArgs) ?bool {
        return self.vision_override.toOptional();
    }

    pub fn visionDisabled(self: *const LaunchArgs) bool {
        return self.visionFlag() == false;
    }

    pub fn visionDynamicFlag(self: *const LaunchArgs) ?bool {
        return self.vision_dynamic_override.toOptional();
    }

    pub fn visionMode(self: *const LaunchArgs) ?VisionCliMode {
        if (self.visionFlag() == false) return .off;
        if (self.visionDynamicFlag() == true) return .dynamic;
        if (self.visionFlag() == true or self.visionDynamicFlag() == false) return .resident;
        return null;
    }

    pub fn visionBootLabel(self: *const LaunchArgs) []const u8 {
        return if (self.visionFlag()) |on|
            (if (on) "--vision" else "--no-vision")
        else
            "default";
    }

    pub fn mtpFlag(self: *const LaunchArgs) ?bool {
        return self.mtp_override.toOptional();
    }
};

pub const ParseDiagnostic = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,
    kind: Kind,

    pub const Kind = enum {
        missing_value,
        bad_value,
        unknown_flag,
        removed_flag,
        conflict,
        missing_env_key,
    };

    pub fn message(self: *const ParseDiagnostic) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn fmt(kind: Kind, comptime format: []const u8, args: anytype) ParseDiagnostic {
        var d: ParseDiagnostic = .{ .kind = kind };
        var w = std.Io.Writer.fixed(&d.buf);
        w.print(format, args) catch {};
        d.len = w.end;
        return d;
    }
};

pub const ParseOutcome = union(enum) {
    print_version,
    print_guest_manifest,
    print_help,
    ok: LaunchArgs,
    refused: ParseDiagnostic,
};

pub const ParseResult = union(enum) {
    print_version,
    print_guest_manifest,
    print_help,
    ok: LaunchArgs,
};

pub const ValidationOutcome = union(enum) {
    ok,
    prompt_mode_conflict: ParseDiagnostic,
    refused: ParseDiagnostic,
};

pub const ValidationContext = struct {
    in_process: bool,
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
    return switch (tryParseLaunchArgs(allocator, io, args, arg_start)) {
        .print_version => .print_version,
        .print_guest_manifest => .print_guest_manifest,
        .print_help => .print_help,
        .ok => |parsed| .{ .ok = parsed },
        .refused => |diag| {
            log.err("{s}\n", .{diag.message()});
            std.process.exit(1);
        },
    };
}

/// In-process testable launch-flag parser. Returns a typed `ParseDiagnostic` instead of exiting.
/// Dispatches exhaustively over `flag_value.LaunchFlag` so flag parsing and `isLaunchValueFlag`
/// can never drift out of sync.
pub fn tryParseLaunchArgs(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    arg_start: usize,
) ParseOutcome {
    var out: LaunchArgs = .{};
    var diag: ParseDiagnostic = .{ .kind = .bad_value };
    var i: usize = arg_start;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (flag_value.parseLaunchFlag(arg)) |flag| {
            const spec = flag_value.launchFlagSpec(flag);
            if (spec.takes_value and flag != .think and !flag_value.follows(args, i)) {
                return .{ .refused = ParseDiagnostic.fmt(.missing_value, "unrecognized argument '{s}' — {s}", .{ arg, cli_mod.ArgReject.missing_value.hint() }) };
            }
            switch (flag) {
                .version => return .print_version,
                .guest_manifest => return .print_guest_manifest,
                .help => return .print_help,
                .model => {
                    i += 1;
                    out.model_dir = cli_mod.resolveRelativeDir(allocator, io, args[i]) orelse args[i];
                },
                .alias => {
                    i += 1;
                    out.alias_flag = flag_value.parseModelAlias(args[i]) catch |err| {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--alias: {s}; got '{s}'", .{ flag_value.aliasErrorReason(err), args[i] }) };
                    };
                },
                .port => {
                    i += 1;
                    out.port_flag = flag_value.parsePort(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--port: expected an integer in 1..65535; got '{s}'", .{args[i]}) };
                    };
                },
                .mcp_port => {
                    i += 1;
                    out.mcp_port_flag = parseMcpPort(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--mcp-port: expected an integer in 0..65535 (0 = off); got '{s}'", .{args[i]}) };
                    };
                },
                .mcp_root => {
                    i += 1;
                    if (args[i].len == 0) {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--mcp-root: workspace directory path cannot be empty", .{}) };
                    }
                    out.mcp_root = cli_mod.resolveRelativeDir(allocator, io, args[i]) orelse args[i];
                },
                .mcp_legacy_tools => out.mcp_legacy_tools = true,
                .fast_model => {
                    i += 1;
                    out.fast_model_flag = flag_value.parseFastModel(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--fast-model: expected a non-empty model id (<= {d} bytes, no control characters); got '{s}'", .{ flag_value.MAX_FAST_MODEL_BYTES, args[i] }) };
                    };
                },
                .host => {
                    i += 1;
                    out.host_flag = args[i];
                },
                .serve => {
                    out.serve_mode = true;
                    out.serve_explicit = true;
                },
                .think => {
                    const f = cli_mod.parseThinkFlag(if (i + 1 < args.len) args[i + 1] else null) catch {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--think requires a model-supported value: {s}", .{help.thinkValues()}) };
                    };
                    out.run_opts.think = f.think;
                    if (f.consumed) i += 1;
                },
                .tool => {
                    i += 1;
                    out.run_opts.tools = cli_mod.parseToolSwitch(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--tool takes on or off, not '{s}'", .{args[i]}) };
                    };
                    out.tool_flag_given = true;
                },
                .edit => {
                    i += 1;
                    out.run_opts.edit = cli_mod.parseToolSwitch(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--edit takes on or off, not '{s}'", .{args[i]}) };
                    };
                    server_state.shared().g_web_edit = out.run_opts.edit;
                },
                .stream => out.stream_mode = true,
                .prompt => {
                    i += 1;
                    out.prompt = args[i];
                },
                .max_tokens => {
                    i += 1;
                    out.max_tokens = flagIntOrDiag(u32, "--max-tokens", args[i], 1, &diag) orelse return .{ .refused = diag };
                    out.serve_default_max_tokens = out.max_tokens;
                },
                .temp => {
                    i += 1;
                    out.temp_flag = flag_value.parseTemperature(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--temp: expected a number from 0 to 2; got '{s}'", .{args[i]}) };
                    };
                },
                .top_p => {
                    i += 1;
                    out.top_p_flag = flag_value.parseTopP(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--top-p: expected a number above 0 and at most 1; got '{s}'", .{args[i]}) };
                    };
                },
                .top_k => {
                    i += 1;
                    out.top_k_flag = flag_value.parseTopK(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--top-k: expected a whole number from 0 to 1000; got '{s}'", .{args[i]}) };
                    };
                },
                .ctx_size => {
                    i += 1;
                    out.ctx_size = flagIntOrDiag(u32, "--ctx-size", args[i], 0, &diag) orelse return .{ .refused = diag };
                },
                .config_overrides => {
                    // vLLM's `--hf-overrides` analogue. Applied the moment the flag is
                    // seen, so no config.json is ever parsed without it — the loaded
                    // model, the registry stubs and `/v1/models` all agree on the
                    // resulting document. Validated here so a typo names the flag
                    // instead of surfacing as a model-load parse error.
                    i += 1;
                    if (!configOverridesJsonValid(args[i])) {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--config-overrides: expected a JSON object; got '{s}'", .{args[i]}) };
                    }
                    model_parse.setConfigOverrides(args[i]);
                    log.info("[args] config-overrides: {s}\n", .{args[i]});
                },
                .timeout => {
                    i += 1;
                    out.timeout = flagIntOrDiag(u32, "--timeout", args[i], 0, &diag) orelse return .{ .refused = diag };
                },
                .no_vision => out.vision_override.apply(false),
                .vision => out.vision_override.apply(true),
                .vision_dynamic => out.vision_dynamic_override.apply(true),
                .no_vision_dynamic => out.vision_dynamic_override.apply(false),
                .vision_bf16 => @import("vision_common_types.zig").shared().vision_bf16 = true,
                .no_prevent_sleep => sleep_inhibit_mod.setEnabled(false),
                .skip_mem_preflight => out.skip_mem_preflight = true,
                .no_continue_after_thought => out.no_continue_after_thought = true,
                .no_tool_autocorrect => @import("text_chat.zig").reply.setToolAutocorrect(false),
                .no_mtp_lookup => generate_mod.shared().mtp_lookup_disabled = true,
                .metrics => out.metrics_enabled = true,
                .no_metrics => out.metrics_enabled = false,
                .api_key => {
                    i += 1;
                    server_state.shared().g_api_key = requireNonEmptyKeyOrDiag("--api-key", "the server", args[i], &diag) orelse return .{ .refused = diag };
                },
                .internal_key_file => {
                    i += 1;
                    @import("adaptive_config.zig").paths.internal_key_file = args[i];
                },
                .cache_transfer_key_file => {
                    i += 1;
                    @import("adaptive_config.zig").paths.cache_transfer_key_file = args[i];
                },
                .ablation_profiles_dir => {
                    i += 1;
                    @import("adaptive_config.zig").paths.ablation_profiles_dir = args[i];
                },
                .ablation_key_file => {
                    i += 1;
                    @import("adaptive_config.zig").paths.ablation_key_file = args[i];
                },
                .adaptive_tp => runtime_state.shared().adaptive_tp = true,
                .api_key_strict => server_state.shared().g_api_key_strict = true,
                .api_key_env => {
                    i += 1;
                    server_state.shared().g_api_key = requireEnvKeyOrDiag(allocator, "--api-key-env", "the server", args[i], &diag) orelse return .{ .refused = diag };
                },
                .admin_key => {
                    i += 1;
                    server_state.shared().g_admin_key = requireNonEmptyKeyOrDiag("--admin-key", "admin routes", args[i], &diag) orelse return .{ .refused = diag };
                },
                .admin_key_env => {
                    i += 1;
                    server_state.shared().g_admin_key = requireEnvKeyOrDiag(allocator, "--admin-key-env", "admin routes", args[i], &diag) orelse return .{ .refused = diag };
                },
                .no_mtp => out.mtp_override.apply(false),
                .mtp => out.mtp_override.apply(true),
                .mtp_min_depth, .mtp_max_depth, .mtp_lookup_max_depth => {
                    i += 1;
                    const text = args[i];
                    const n = depth_bounds.parseDepth(text, mtp_mod.MAX_DEPTH) catch {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "{s}: expected an integer in 1..{d}; got '{s}'", .{ arg, mtp_mod.MAX_DEPTH, text }) };
                    };
                    switch (flag) {
                        .mtp_min_depth => depth_bounds.shared().active.min = n,
                        .mtp_max_depth => depth_bounds.shared().active.max = n,
                        .mtp_lookup_max_depth => depth_bounds.shared().active.lookup_max = n,
                        else => unreachable,
                    }
                },
                .max_mtp_ctx => {
                    i += 1;
                    generate_mod.shared().max_mtp_ctx = flagIntOrDiag(u32, "--max-mtp-ctx", args[i], 0, &diag) orelse return .{ .refused = diag };
                },
                .log_level => {
                    i += 1;
                    const level = log.Level.fromString(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--log-level: expected error, warn, info or debug; got '{s}'", .{args[i]}) };
                    };
                    log.setLevel(level);
                    out.log_level_flag = level;
                },
                .log_file => {
                    i += 1;
                    out.log_file_arg = args[i];
                },
                .no_update_check => out.no_update_check = true,
                .hf_cache => out.hf_cache = true,
                .rank => {
                    i += 1;
                    out.tp_rank_flag = flagIntOrDiag(u32, "--rank", args[i], 0, &diag) orelse return .{ .refused = diag };
                },
                .world_size => {
                    i += 1;
                    out.tp_size_flag = flagIntOrDiag(u32, "--world-size", args[i], 1, &diag) orelse return .{ .refused = diag };
                },
                .tp_coord => {
                    i += 1;
                    out.tp_coord_flag = args[i];
                },
                .ibv_devices => {
                    i += 1;
                    out.ibv_devices_flag = args[i];
                },
                .tp_reconnect_ms => {
                    i += 1;
                    out.tp_reconnect_ms_flag = flagIntOrDiag(u32, "--tp-reconnect-ms", args[i], 0, &diag) orelse return .{ .refused = diag };
                },
                .prefix_cache_mem => {
                    // Wave 1.B — KV-bytes budget for the hot prefix cache. Accepts
                    // bare numbers (bytes), a suffix of `MB`/`GB`/`KB` (case-
                    // insensitive); `0`/`off` keeps RAM retention off.
                    i += 1;
                    const bytes = parseSizeArg(args[i]) catch {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--prefix-cache-mem: expected '<n>{{MB,GB,KB}}' or '0'/'off'; got '{s}'", .{args[i]}) };
                    };
                    runtime_state.shared().prefix_cache_mem_flag = .{
                        .enabled = bytes > 0,
                        .bytes = bytes,
                        .source = .flag,
                    };
                },
                .prefix_cache_disk => {
                    // SSD tier for the hot prefix cache: previously-seen prefixes are
                    // persisted as chunked safetensors and restored across restarts
                    // and RAM evictions instead of recomputed. Byte budget with the
                    // same size grammar as --prefix-cache-mem; `0`/`off` disables.
                    i += 1;
                    const bytes = parseSizeArg(args[i]) catch {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--prefix-cache-disk: expected '<n>{{MB,GB,KB}}' or '0'/'off'; got '{s}'", .{args[i]}) };
                    };
                    runtime_state.shared().prefix_cache_disk_flag = .{
                        .mode = if (bytes == 0) .off else .cap,
                        .bytes = bytes,
                        .source = .flag,
                    };
                },
                .preserve_thinking => {
                    i += 1;
                    model_settings_mod.shared().preserve_thinking_flag = request_arm.parseOnOff(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--preserve-thinking: expected on or off; got '{s}'", .{args[i]}) };
                    };
                },
                .ssm_checkpoint_max => {
                    i += 1;
                    runtime_state.shared().ssm_checkpoint_max = flagIntOrDiag(u32, "--ssm-checkpoint-max", args[i], 0, &diag) orelse return .{ .refused = diag };
                },
                .wired => {
                    i += 1;
                    const mode = wired_pin.parseMode(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--wired: expected auto, on, or off; got '{s}'", .{args[i]}) };
                    };
                    wired_pin.setMode(mode);
                },
                .wired_margin_gib => {
                    i += 1;
                    runtime_state.shared().wired_margin_flag_bytes = settings_schema.parseWiredMarginCli(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--wired-margin-gib: expected an integer {d}..{d}, got '{s}'", .{ model_settings_mod.wired_margin_gib_min, model_settings_mod.wired_margin_gib_max, args[i] }) };
                    };
                },
                .expert_pick_tolerance => {
                    i += 1;
                    expert_plan.shared().pick_tolerance = expert_plan.parsePickTolerance(args[i]) catch {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--expert-pick-tolerance: expected a number from 0 to 0.6, got '{s}'", .{args[i]}) };
                    };
                },
                .expert_cache_bias => {
                    i += 1;
                    model_settings_mod.shared().expert_cache_bias_flag = expert_plan.parseCacheBias(args[i]) catch {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--expert-cache-bias: expected off, verylow, low, medium, high, max, auto, or a number from 0 to {d}, got '{s}'", .{ expert_plan.MAX_CACHE_BIAS, args[i] }) };
                    };
                },
                .prefill_decode_share => {
                    i += 1;
                    out.decode_share_flag = args[i];
                },
                .max_concurrent => {
                    i += 1;
                    const n = parseMaxConcurrent(args[i]) catch |err| switch (err) {
                        error.BelowMin, error.Invalid => {
                            return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--max-concurrent: expected a whole number of at least 1; got '{s}'", .{args[i]}) };
                        },
                        error.AboveMax => {
                            return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--max-concurrent: expected a whole number of at most {d}; got '{s}'", .{ MAX_CONCURRENT_CAP, args[i] }) };
                        },
                    };
                    runtime_state.shared().max_concurrent = n;
                    runtime_state.shared().max_concurrent_flag = n;
                },
                .model_dir => {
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
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--model-dir: at most {d} folders (got one more: {s})", .{ out.extra_roots.len + 1, args[i] }) };
                    }
                },
                .max_resident_models => {
                    // Plan 05 Phase D: cap on .ready entries in the registry.
                    // ensureLoaded evicts LRU before loading when this would be exceeded.
                    i += 1;
                    out.max_resident_models = flagIntOrDiag(u32, "--max-resident-models", args[i], 1, &diag) orelse return .{ .refused = diag };
                },
                .max_resident_mem => {
                    // Plan 05 Phase D: cap on summed resident bytes. Accepts the
                    // same suffixes as --prefix-cache-mem. "auto" (null, the default)
                    // → 80% of mlx_set_wired_limit at server start; 0 disables the cap.
                    i += 1;
                    if (std.mem.eql(u8, args[i], "auto")) {
                        out.max_resident_mem_flag = null;
                    } else {
                        out.max_resident_mem_flag = parseSizeArg(args[i]) catch {
                            return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--max-resident-mem: expected '<n>{{MB,GB,KB}}' or 'auto'; got '{s}'", .{args[i]}) };
                        };
                    }
                },
                .gpu_warm_secs => {
                    i += 1;
                    scheduler_mod.control_plane.shared().gpu_warm_secs = flag_value.parseDigits(u32, args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--gpu-warm-secs: expected a whole number of seconds, got '{s}'", .{args[i]}) };
                    };
                },
                .idle_evict_secs => {
                    // Idle eviction window. When set, `server.idleEvictLoop` unloads
                    // .ready entries (refcount==0) whose last_used_ms is older than
                    // this. Default off — eviction is on-demand only.
                    i += 1;
                    const n = flagIntOrDiag(u32, "--idle-evict-secs", args[i], 0, &diag) orelse return .{ .refused = diag };
                    out.idle_evict_secs = if (n > 0) n else null;
                },
                .kv_quant => {
                    i += 1;
                    out.kv_quant_flag = trunk.KVQuantConfig.fromJsonValue(.{ .string = args[i] }) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--kv-quant: expected one of {{16, 8, 6, 4}} (16 = BF16, also `off` or 0); got '{s}'", .{args[i]}) };
                    };
                },
                .memory_budget_gb => {
                    i += 1;
                    out.memory_budget_tenths = settings_schema.parseMemoryBudgetCli(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--memory-budget-gb: expected a number in 0.1..512.0 with at most 1 decimal digit; got '{s}'", .{args[i]}) };
                    };
                },
                .weight_budget_gb => {
                    i += 1;
                    out.weight_budget_tenths = settings_schema.parseWeightBudgetCli(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--weight-budget-gb: expected a number in 0.1..512.0 with at most 1 decimal digit; got '{s}'", .{args[i]}) };
                    };
                    out.weight_budget_given = true;
                },
                .ssd_budget_gb => {
                    i += 1;
                    out.ssd_budget_bytes = settings_schema.parseSsdBudgetCli(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--ssd-budget-gb: expected an integer in 1..512; got '{s}'", .{args[i]}) };
                    };
                    out.ssd_budget_given = true;
                },
                .engram_cache_rows => {
                    i += 1;
                    model_mod.shared().engram_flags.rows = flag_value.EngramRows.parse(args[i]) orelse
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--engram-cache-rows: expected auto, off, 0, 256K, 512K, 1M, 2M, 4M, 8M or 16M; got '{s}'", .{args[i]}) };
                },
                .engram_resident_scales => {
                    i += 1;
                    model_mod.shared().engram_flags.scales = flag_value.EngramScales.parse(args[i]) orelse
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--engram-resident-scales: expected auto, on or off; got '{s}'", .{args[i]}) };
                },
                .ssd_prefetch => {
                    i += 1;
                    // One field, so a repeated flag simply overwrites: last flag wins.
                    model_mod.shared().ssd_prefetch = model_mod.parseSsdPrefetchMode(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--ssd-prefetch: expected an integer in 0..100 or auto; got '{s}'", .{args[i]}) };
                    };
                },
                .loop, .no_loop, .loop_depth, .loopcd_omega, .loopcd_ref, .loop_exit_cos => {
                    const parsed = loop_spec.parseOption(&out.loop, args, &i) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.missing_value, "unrecognized argument '{s}' — {s}", .{ arg, cli_mod.ArgReject.missing_value.hint() }) };
                    };
                    switch (parsed) {
                        .applied => {},
                        .refused => |r| {
                            return .{ .refused = ParseDiagnostic.fmt(.bad_value, "{s}: {s}; got '{s}'", .{ r.name, r.expected, r.got }) };
                        },
                    }
                },
                .lora => {
                    i += 1;
                    out.lora.dir = lora_spec.parseDir(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--lora: expected a LoRA adapter directory; got '{s}'", .{args[i]}) };
                    };
                },
                .mtp_lora => {
                    i += 1;
                    out.mtp_lora.dir = lora_spec.parseDir(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--mtp-lora: expected an MTP LoRA adapter directory; got '{s}'", .{args[i]}) };
                    };
                },
                .ban_script => {
                    i += 1;
                    out.ban_script_flag = script_ban.Script.parse(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--ban-script: expected one of {{off, cjk}}; got '{s}'", .{args[i]}) };
                    };
                },
                .kv_offload => {
                    i += 1;
                    out.kv_offload_flag = settings_schema.parseKvOffloadMode(args[i]) orelse {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--kv-offload: expected one of {{off, on}}; got '{s}'", .{args[i]}) };
                    };
                },
                .kv_offload_dir => {
                    i += 1;
                    if (!settings_schema.isValidKvOffloadDirCli(args[i])) {
                        return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--kv-offload-dir: expected an absolute directory path; got '{s}'", .{args[i]}) };
                    }
                    out.kv_offload_dir_flag = args[i];
                },
            }
        } else if (removedFlagRefusal(arg)) |line| {
            return .{ .refused = ParseDiagnostic.fmt(.removed_flag, "{s}", .{line}) };
        } else if (arch_flags.parseOption(args, &i)) |parsed| {
            switch (parsed) {
                .applied => {},
                .refused => |r| {
                    return .{ .refused = ParseDiagnostic.fmt(.bad_value, "{s}: {s}; got '{s}'", .{ r.name, r.expected, r.got }) };
                },
            }
        } else {
            // Nothing above consumed it. This loop used to end here with no
            // else at all, so an unrecognized argument was dropped in SILENCE
            // — `--model=<path>` (the '='-joined form none of the arms match)
            // booted a clean-looking headless server that then auto-picked
            // some other model. A launcher that ignores what it was asked for
            // is worse than one that refuses to start.
            const reason = cli_mod.classifyUnparsedArg(arg, !flag_value.follows(args, i), takesValue(arg));
            const kind: ParseDiagnostic.Kind = if (reason == .missing_value) .missing_value else .unknown_flag;
            return .{ .refused = ParseDiagnostic.fmt(kind, "unrecognized argument '{s}' — {s}", .{ arg, reason.hint() }) };
        }
    }
    return .{ .ok = out };
}

/// Whether the launch parser reads a value after `arg`: its own value flags, `loop_spec`'s, and every enabled arch's.
pub fn takesValue(arg: []const u8) bool {
    if (flag_value.isLaunchValueFlag(arg)) return true;
    var opts_buf: [arch_flags.max_options]arch_flags.Option = undefined;
    for (arch_flags.collectOptions(&opts_buf)) |o| {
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
/// and validates draft-depth and wired-margin bounds. Exits 1 on validation refusal.
pub const expert_pick_tolerance_deprecated_msg =
    "warning: --expert-pick-tolerance is deprecated; prefer --expert-cache-bias <off|verylow|low|medium|high|max|auto|0..2>";

pub fn validateAndFinalize(
    allocator: std.mem.Allocator,
    io: std.Io,
    parsed: *LaunchArgs,
    ctx: ValidationContext,
) !void {
    switch (tryValidateAndFinalize(allocator, io, parsed, ctx)) {
        .ok => {
            if (expert_plan.shared().pick_tolerance > 0) {
                log.warnYellow(expert_pick_tolerance_deprecated_msg);
            }
        },
        .prompt_mode_conflict => |diag| {
            log.err("{s}\n", .{diag.message()});
            return error.PromptModeConflict;
        },
        .refused => |diag| {
            log.err("{s}\n", .{diag.message()});
            return error.RefusalLogged;
        },
    }
}

/// In-process testable cross-flag validation and finalization. Returns a typed `ValidationOutcome`
/// instead of exiting on refusal.
pub fn tryValidateAndFinalize(
    allocator: std.mem.Allocator,
    io: std.Io,
    parsed: *LaunchArgs,
    ctx: ValidationContext,
) ValidationOutcome {
    const cli_weight_bytes: u64 = if (parsed.weight_budget_tenths > 0) streaming_budget.memoryBudgetTenthsToBytes(parsed.weight_budget_tenths) else 0;
    streaming_budget.checkBudgetFlagConflict(cli_weight_bytes, parsed.ssd_budget_bytes) catch {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "{s}", .{streaming_budget.budget_flags_conflict_msg}) };
    };
    const eff_w_tenths: u32 = if (parsed.weight_budget_tenths > 0)
        parsed.weight_budget_tenths
    else if (parsed.ssd_budget_bytes > 0)
        streaming_budget.bytesToMemoryBudgetTenthsCeil(parsed.ssd_budget_bytes)
    else
        0;
    if (parsed.memory_budget_tenths > 0 and eff_w_tenths > parsed.memory_budget_tenths) {
        var wbuf: [16]u8 = undefined;
        var mbuf: [16]u8 = undefined;
        const wflag: []const u8 = if (parsed.weight_budget_tenths == 0 and parsed.ssd_budget_bytes > 0) "--ssd-budget-gb" else "--weight-budget-gb";
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "{s} ({s}) cannot exceed --memory-budget-gb ({s})", .{
            wflag,
            bills_refusal.formatTenthsGb(&wbuf, eff_w_tenths),
            bills_refusal.formatTenthsGb(&mbuf, parsed.memory_budget_tenths),
        }) };
    }
    if (apiKeyStrictRefusal(server_state.shared().g_api_key_strict, server_state.shared().g_api_key orelse server_state.shared().g_admin_key)) |why| {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "{s}", .{why}) };
    }
    if (lora_spec.comboRefusal(parsed.lora, parsed.loop)) |why| {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "{s}", .{why}) };
    }
    if (lora_spec.mtpComboRefusal(parsed.mtp_lora, parsed.loop)) |why| {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "{s}", .{why}) };
    }
    if (parsed.lora.isRequested() and !ctx.has_run_model_dir and parsed.model_dir.len == 0) {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "--lora requires --model <path> or sushi run <model>", .{}) };
    }
    if (parsed.mtp_lora.isRequested() and !ctx.has_run_model_dir and parsed.model_dir.len == 0) {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "--mtp-lora requires --model <path> or sushi run <model>", .{}) };
    }
    const mtp_flag = parsed.mtp_override.resolve() catch {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "--mtp and --no-mtp conflict; pass one", .{}) };
    };
    const vision_flag = parsed.vision_override.resolve() catch {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "--vision and --no-vision conflict; pass one", .{}) };
    };
    model_settings_mod.shared().vision_flag = vision_flag;
    const vision_dynamic_flag = parsed.vision_dynamic_override.resolve() catch {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "--vision-dynamic and --no-vision-dynamic conflict; pass one", .{}) };
    };
    if (vision_flag == false and vision_dynamic_flag == true) {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "--no-vision and --vision-dynamic conflict; pass one", .{}) };
    }
    model_settings_mod.shared().vision_dynamic_flag = vision_dynamic_flag;
    if (settings_resolve.shared().launch.prefill_chunk_min) |lo| if (settings_resolve.shared().launch.prefill_chunk_max) |hi| if (lo > hi) {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "--prefill-chunk-min {d} is above --prefill-chunk-max {d}", .{ lo, hi }) };
    };

    if (ctx.in_process and (parsed.host_flag != null or parsed.port_flag != null or parsed.prompt != null)) {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "sushi bench --model: --host, --port and --prompt do not apply, it starts no server", .{}) };
    }
    if (ctx.has_run_model_dir and parsed.model_dir.len != 0) {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "sushi run: --model names a second model; pass one (sushi run <model>, or sushi serve --model <path>)", .{}) };
    }
    if (parsed.tool_flag_given and !ctx.has_run_model_dir) {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "--tool: only valid with `sushi run <model>`", .{}) };
    }
    if (parsed.stream_mode and parsed.prompt == null) {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "--stream: only valid with --prompt", .{}) };
    }

    if (parsed.prompt != null and (parsed.serve_explicit or (ctx.use_default_models_root and !ctx.has_run_model_dir) or parsed.host_flag != null or parsed.port_flag != null or parsed.run_opts.tools)) {
        return .{ .prompt_mode_conflict = ParseDiagnostic.fmt(.conflict, "--prompt/-p cannot be combined with serve, --serve, --host, --port, or --tool on; it uses a private local listener and exits after one reply.", .{}) };
    }
    if (parsed.alias_flag != null) {
        if (ctx.in_process) {
            return .{ .refused = ParseDiagnostic.fmt(.conflict, "sushi bench --model: --alias does not apply, it starts no server", .{}) };
        }
        if (!ctx.has_run_model_dir and parsed.model_dir.len == 0) {
            return .{ .refused = ParseDiagnostic.fmt(.conflict, "--alias requires --model <dir> or `sushi run <model>` (headless serve has no single launch model to alias)", .{}) };
        }
        if (parsed.prompt != null) {
            return .{ .prompt_mode_conflict = ParseDiagnostic.fmt(.conflict, "--prompt/-p cannot be combined with --alias; it uses a private local listener and exits after one reply.", .{}) };
        }
        if (!(parsed.serve_mode or ctx.use_default_models_root or ctx.has_run_model_dir)) {
            return .{ .refused = ParseDiagnostic.fmt(.conflict, "--alias requires serve mode (`sushi serve --model <dir>`, `sushi --model <dir> --serve`, or `sushi run <model>`)", .{}) };
        }
    }
    const bind = if (parsed.prompt != null or ctx.in_process)
        http.resolveBind(parsed.host_flag, 0, server_state.default_port)
    else
        http.resolveBind(parsed.host_flag, parsed.port_flag, model_settings_mod.defaultPort(allocator, io));
    parsed.host = bind.host;
    parsed.port = bind.port;
    parsed.mcp_port = if (parsed.prompt != null or ctx.in_process)
        0
    else
        (parsed.mcp_port_flag orelse model_settings_mod.defaultMcpPort(allocator, io));
    if (parsed.mcp_port != 0 and parsed.mcp_port == parsed.port) {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "--mcp-port ({d}) cannot be the same as the server --port ({d}); pick a distinct port (e.g. 12346)", .{ parsed.mcp_port, parsed.port }) };
    }

    if (parsed.decode_share_flag) |text| {
        runtime_state.shared().prefill_decode_share = @import("sched_policy.zig").parseDecodeShare(text) catch {
            return .{ .refused = ParseDiagnostic.fmt(.bad_value, "--prefill-decode-share: expected a number from 0 to 0.9; got '{s}'", .{text}) };
        };
        runtime_state.shared().prefill_decode_share_explicit = true;
        log.info("[prefill] decode share: configured={d}, effective={d} (--prefill-decode-share)\n", .{
            runtime_state.shared().prefill_decode_share, scheduler_mod.prefillDecodeShare(),
        });
    }

    runtime_state.shared().loop_flag = parsed.loop;
    runtime_state.shared().lora_flag = parsed.lora;
    runtime_state.shared().mtp_lora_flag = parsed.mtp_lora;
    server_state.shared().mcp_root = parsed.mcp_root;
    server_state.shared().mcp_root_flag = parsed.mcp_root;
    server_state.shared().mcp_root_locked = parsed.mcp_root != null;
    server_state.shared().fast_model_flag = parsed.fast_model_flag;
    runtime_state.setBanScriptFlag(parsed.ban_script_flag);
    runtime_state.shared().kv_offload_flag = parsed.kv_offload_flag;
    runtime_state.shared().kv_offload_dir_flag = parsed.kv_offload_dir_flag;
    runtime_state.shared().tp_reconnect_ms_flag = parsed.tp_reconnect_ms_flag;
    pinLaunchFlags(.{
        .ctx_size = parsed.ctx_size,
        .kv_quant = if (parsed.kv_quant_flag) |q| q.wireName() else null,
        .mtp = mtp_flag,
        .vision = vision_flag,
        .vision_dynamic = vision_dynamic_flag,
        .models_dir = parsed.models_root,
        .no_update_check = parsed.no_update_check,
        .skip_mem_preflight = parsed.skip_mem_preflight,
        .no_continue_after_thought = parsed.no_continue_after_thought,
        .hf_cache = parsed.hf_cache,
        .port = parsed.port_flag,
        .mcp_port = parsed.mcp_port_flag,
        .mcp_root = parsed.mcp_root,
        .fast_model = parsed.fast_model_flag,
        .memory_budget_tenths = parsed.memory_budget_tenths,
        .weight_budget_tenths = parsed.weight_budget_tenths,
        .ssd_budget_bytes = parsed.ssd_budget_bytes,
        .serve_default_max_tokens = parsed.serve_default_max_tokens,
        .temp_flag = parsed.temp_flag,
        .top_p_flag = parsed.top_p_flag,
        .top_k_flag = parsed.top_k_flag,
        .loop = parsed.loop,
        .lora = parsed.lora,
        .mtp_lora = parsed.mtp_lora,
        .ban_script = parsed.ban_script_flag,
        .kv_offload = parsed.kv_offload_flag,
        .kv_offload_dir = parsed.kv_offload_dir_flag,
    });
    depth_bounds.validate(depth_bounds.shared().active) catch |err| switch (err) {
        error.MinAboveMax => return .{ .refused = ParseDiagnostic.fmt(.conflict, "--mtp-min-depth {d} is above --mtp-max-depth {d}", .{ depth_bounds.shared().active.min, depth_bounds.shared().active.max }) },
        error.MinAboveLookupMax => return .{ .refused = ParseDiagnostic.fmt(.conflict, "--mtp-min-depth {d} is above --mtp-lookup-max-depth {d}", .{ depth_bounds.shared().active.min, depth_bounds.shared().active.lookup_max }) },
    };
    var margin_buf: [bills_machine.WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
    if (bills_machine.wiredMarginRefusal(&margin_buf, bills_machine.ceilingNow())) |why| {
        return .{ .refused = ParseDiagnostic.fmt(.conflict, "{s}", .{why}) };
    }
    return .ok;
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

fn requireNonEmptyKeyOrDiag(flag: []const u8, target: []const u8, value: []const u8, diag: *ParseDiagnostic) ?[]const u8 {
    if (value.len == 0) {
        diag.* = ParseDiagnostic.fmt(.bad_value, "{s}: the key is empty, so {s} would start without authentication; leave the flag out to run open", .{ flag, target });
        return null;
    }
    return value;
}

fn requireEnvKeyOrDiag(allocator: std.mem.Allocator, flag: []const u8, target: []const u8, env_name: []const u8, diag: *ParseDiagnostic) ?[]const u8 {
    const name = std.fmt.allocPrintSentinel(allocator, "{s}", .{env_name}, 0) catch null;
    defer if (name) |n| allocator.free(n);
    const key: []const u8 = if (name) |name_z| (if (std.c.getenv(name_z.ptr)) |value| std.mem.span(value) else "") else "";
    if (key.len == 0) {
        diag.* = ParseDiagnostic.fmt(.missing_env_key, "{s}: environment variable '{s}' is unset or empty, so {s} would start without authentication", .{ flag, env_name, target });
        return null;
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
    vision_dynamic: ?bool = null,
    models_dir: ?[]const u8,
    no_update_check: bool,
    skip_mem_preflight: bool = false,
    no_continue_after_thought: bool = false,
    hf_cache: bool = false,
    port: ?u16 = null,
    mcp_port: ?u16 = null,
    mcp_root: ?[]const u8 = null,
    fast_model: ?[]const u8 = null,
    memory_budget_tenths: u32 = 0,
    weight_budget_tenths: u32 = 0,
    ssd_budget_bytes: u64 = 0,
    serve_default_max_tokens: u32 = 0,
    temp_flag: ?f32 = null,
    top_p_flag: ?f32 = null,
    top_k_flag: ?u32 = null,
    loop: loop_spec.LoopSpec = .{},
    lora: @import("lora_spec.zig").LoraSpec = .{},
    mtp_lora: @import("lora_spec.zig").LoraSpec = .{},
    ban_script: ?script_ban.Script = null,
    kv_offload: ?kv_offload_types.Mode = null,
    kv_offload_dir: ?[]const u8 = null,
}) void {
    const locks = &model_settings_mod.shared().launch_locks;
    if (given.ctx_size > 0) locks.modelMut("ctx_size").pin("{d}", .{given.ctx_size});
    if (given.kv_quant) |q| locks.modelMut("kv_quant").pin("{s}", .{q});
    if (given.mtp) |m| locks.modelMut("mtp").pin("{s}", .{if (m) "on" else "off"});
    if (given.memory_budget_tenths != 0) {
        var mbuf: [16]u8 = undefined;
        const text = bills_refusal.formatTenthsGb(&mbuf, given.memory_budget_tenths);
        locks.modelMut("memory_budget_gb").pin("{s}", .{text});
    }
    if (given.weight_budget_tenths != 0) {
        var wbuf: [16]u8 = undefined;
        const text = bills_refusal.formatTenthsGb(&wbuf, given.weight_budget_tenths);
        locks.modelMut("weight_budget_gb").pin("{s}", .{text});
        locks.modelMut("ssd_budget_gb").pin("--weight-budget-gb {s}", .{text});
    }
    if (given.ssd_budget_bytes != 0) {
        locks.modelMut("ssd_budget_gb").pin("{d}", .{given.ssd_budget_bytes >> 30});
        locks.modelMut("weight_budget_gb").pin("--ssd-budget-gb {d}", .{given.ssd_budget_bytes >> 30});
    }
    if (model_mod.shared().engram_flags.rows) |r| locks.modelMut("engram_cache_rows").pin("{s}", .{@tagName(r)});
    if (model_mod.shared().engram_flags.scales) |s| locks.modelMut("engram_resident_scales").pin("{s}", .{@tagName(s)});
    if (model_mod.shared().ssd_prefetch) |m| switch (m) {
        .pct => |p| locks.modelMut("ssd_prefetch").pin("{d}", .{p}),
        .auto => locks.modelMut("ssd_prefetch").pin("auto", .{}),
    };
    if (model_settings_mod.shared().preserve_thinking_flag) |p| locks.modelMut("preserve_thinking").pin("{s}", .{if (p) "on" else "off"});
    if (model_settings_mod.shared().expert_cache_bias_flag) |b| {
        var bias_buf: [32]u8 = undefined;
        locks.modelMut("expert_cache_bias").pin("{s}", .{b.formatLabel(&bias_buf)});
    }
    if (settings_resolve.shared().launch.prefill_chunk_max) |n| locks.modelMut("prefill_chunk_max").pin("{d}", .{n});
    if (settings_resolve.shared().launch.prefill_chunk_min) |n| locks.modelMut("prefill_chunk_min").pin("{d}", .{n});
    if (given.serve_default_max_tokens > 0) locks.modelMut("max_tokens").pin("{d}", .{given.serve_default_max_tokens});
    if (given.temp_flag) |t| locks.modelMut("temperature").pin("{d}", .{if (t == 0) @as(f32, 0.0) else t});
    if (given.top_p_flag) |p| locks.modelMut("top_p").pin("{d}", .{if (p == 0) @as(f32, 0.0) else p});
    if (given.top_k_flag) |k| locks.modelMut("top_k").pin("{d}", .{k});
    if (given.vision) |v| locks.modelMut("vision").pin("{s}", .{if (v) "on" else "off"});
    if (given.vision_dynamic) |vd| {
        const label = if (vd) "on" else "off";
        locks.modelMut("vision_dynamic").pin("{s}", .{label});
        locks.vision_dynamic.pin("{s}", .{label});
    }
    if (model_parse.configOverridesSetRope()) locks.modelMut("yarn_factor").pin("--config-overrides", .{});
    if (runtime_state.shared().prefix_cache_disk_flag) |disk| {
        var size_buf: [32]u8 = undefined;
        const text = model_settings_mod.sizeText(&size_buf, disk.bytes);
        locks.prefix_cache_disk_gb.pin("{s}", .{text});
        locks.modelMut("prefix_cache_disk_gb").pin("{s}", .{text});
    }
    if (runtime_state.shared().prefix_cache_mem_flag) |ram| {
        var size_buf: [32]u8 = undefined;
        const text = model_settings_mod.sizeText(&size_buf, ram.bytes);
        locks.prefix_cache_mem_gb.pin("{s}", .{text});
        locks.modelMut("prefix_cache_mem_gb").pin("{s}", .{text});
    }
    if (runtime_state.shared().wired_margin_flag_bytes) |b| locks.wired_margin_gib.pin("{d}", .{b >> 30});
    if (runtime_state.shared().max_concurrent_flag) |n| {
        locks.max_concurrent.pin("{d}", .{n});
        locks.modelMut("max_concurrent").pin("{d}", .{n});
    }
    if (given.models_dir) |d| locks.models_dir.pin("{s}", .{d});
    if (given.port) |p| locks.port.pin("{d}", .{p});
    if (given.mcp_port) |p| locks.mcp_port.pin("{d}", .{p});
    if (given.mcp_root) |r| locks.mcp_root.pin("{s}", .{r});
    if (given.fast_model) |m| locks.fast_model.pin("{s}", .{m});
    if (given.skip_mem_preflight) locks.skip_mem_preflight.pin("--skip-mem-preflight", .{});
    if (given.no_continue_after_thought) locks.continue_after_thought.pin("--no-continue-after-thought", .{});
    if (given.hf_cache) locks.hf_cache.pin("--hf-cache", .{});
    if (given.ban_script) |s| locks.ban_script.pin("{s}", .{s.wireName()});
    if (given.kv_offload) |m| locks.kv_offload.pin("{s}", .{@tagName(m)});
    if (given.kv_offload_dir) |d| locks.kv_offload_dir.pin("{s}", .{d});
    if (given.no_update_check) {
        locks.update_check.pin("--no-update-check", .{});
        locks.pack_update_check.pin("--no-update-check", .{});
    }
    if (given.lora.isRequested()) {
        locks.modelMut("loop").pin("--lora", .{});
    } else if (given.mtp_lora.isRequested()) {
        locks.modelMut("loop").pin("--mtp-lora", .{});
    } else if (given.loop.no_loop) {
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

/// A flag's whole-number value, or a named diagnostic: a bad value never falls back to a default.
fn flagIntOrDiag(comptime T: type, flag: []const u8, text: []const u8, min: T, diag: *ParseDiagnostic) ?T {
    return cli_mod.parseFlagInt(T, text, min) orelse {
        diag.* = ParseDiagnostic.fmt(.bad_value, "{s}: expected a whole number of at least {d}; got '{s}'", .{ flag, min, text });
        return null;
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
    try expectError(error.InvalidSize, parseSizeArg("99999999999999999GB"));
    try expectError(error.InvalidSize, parseSizeArg("x"));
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
    const saved = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved;
    const launch_was = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = launch_was;
    model_settings_mod.shared().launch_locks = .{};
    settings_resolve.shared().launch = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.model("prefill_chunk_max").?.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.model("prefill_chunk_min").?.set);
    settings_resolve.shared().launch = .{ .prefill_chunk_max = 4096, .prefill_chunk_min = 512 };
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expectEqualStrings("4096", model_settings_mod.shared().launch_locks.model("prefill_chunk_max").?.text());
    try std.testing.expectEqualStrings("512", model_settings_mod.shared().launch_locks.model("prefill_chunk_min").?.text());
}

test "launch flags: --temp, --top-p and --top-k pin their keys, and no flag leaves them free" {
    const saved = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved;
    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.model("temperature").?.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.model("top_p").?.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.model("top_k").?.set);
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .temp_flag = 0.6, .top_p_flag = 0.95, .top_k_flag = 40 });
    try std.testing.expectEqualStrings("0.6", model_settings_mod.shared().launch_locks.model("temperature").?.text());
    try std.testing.expectEqualStrings("0.95", model_settings_mod.shared().launch_locks.model("top_p").?.text());
    try std.testing.expectEqualStrings("40", model_settings_mod.shared().launch_locks.model("top_k").?.text());
    // Explicit 0 flags pin too: greedy / top-k off are real values.
    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .temp_flag = 0, .top_k_flag = 0 });
    try std.testing.expectEqualStrings("0", model_settings_mod.shared().launch_locks.model("temperature").?.text());
    try std.testing.expectEqualStrings("0", model_settings_mod.shared().launch_locks.model("top_k").?.text());
}

test "launch flags: --port pins server.port as typed, and no flag leaves it free" {
    const saved = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved;
    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.port.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.mcp_port.set);
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .port = 8080, .mcp_port = 12346 });
    try std.testing.expectEqualStrings("8080", model_settings_mod.shared().launch_locks.port.text());
    try std.testing.expectEqualStrings("12346", model_settings_mod.shared().launch_locks.mcp_port.text());
    try std.testing.expectEqual(@as(?u16, 0), parseMcpPort("0"));
    try std.testing.expectEqual(@as(?u16, 0), parseMcpPort("off"));
    try std.testing.expectEqual(@as(?u16, 12346), parseMcpPort("12346"));
    try std.testing.expectEqual(@as(?u16, null), parseMcpPort("70000"));
}

test "launch flags: --no-update-check pins both automatic update checks, and no flag pins neither" {
    const saved = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved;
    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.update_check.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.pack_update_check.set);
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = true });
    try std.testing.expectEqualStrings("--no-update-check", model_settings_mod.shared().launch_locks.update_check.text());
    try std.testing.expectEqualStrings("--no-update-check", model_settings_mod.shared().launch_locks.pack_update_check.text());
}

test "launch flags: --skip-mem-preflight pins server.skip_mem_preflight, and no flag leaves it free" {
    const saved = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved;
    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.skip_mem_preflight.set);
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .skip_mem_preflight = true });
    try std.testing.expectEqualStrings("--skip-mem-preflight", model_settings_mod.shared().launch_locks.skip_mem_preflight.text());
}

test "launch flags: --hf-cache pins server.hf_cache, and no flag leaves it free" {
    const saved = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved;
    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.hf_cache.set);
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .hf_cache = true });
    try std.testing.expectEqualStrings("--hf-cache", model_settings_mod.shared().launch_locks.hf_cache.text());
}

test "launch flags: --wired-margin-gib pins server.wired_margin_gib to the flag's value, and no flag leaves it free" {
    const saved = model_settings_mod.shared().launch_locks;
    const flag_was = runtime_state.shared().wired_margin_flag_bytes;
    defer {
        model_settings_mod.shared().launch_locks = saved;
        runtime_state.shared().wired_margin_flag_bytes = flag_was;
    }
    model_settings_mod.shared().launch_locks = .{};
    runtime_state.shared().wired_margin_flag_bytes = null;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.wired_margin_gib.set);
    runtime_state.shared().wired_margin_flag_bytes = 5 << 30;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expectEqualStrings("5", model_settings_mod.shared().launch_locks.wired_margin_gib.text());
}

test "launch flags: --max-concurrent pins the saved server key and every model's own key, and no flag leaves both free" {
    const saved = model_settings_mod.shared().launch_locks;
    const flag_was = runtime_state.shared().max_concurrent_flag;
    defer {
        model_settings_mod.shared().launch_locks = saved;
        runtime_state.shared().max_concurrent_flag = flag_was;
    }
    model_settings_mod.shared().launch_locks = .{};
    runtime_state.shared().max_concurrent_flag = null;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.max_concurrent.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.model("max_concurrent").?.set);
    runtime_state.shared().max_concurrent_flag = 4;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expectEqualStrings("4", model_settings_mod.shared().launch_locks.max_concurrent.text());
    try std.testing.expectEqualStrings("4", model_settings_mod.shared().launch_locks.model("max_concurrent").?.text());
}

test "launch flags: --prefix-cache-disk and --prefix-cache-mem pin both the server key and every model's own key" {
    const saved = model_settings_mod.shared().launch_locks;
    const disk_was = runtime_state.shared().prefix_cache_disk_flag;
    const mem_was = runtime_state.shared().prefix_cache_mem_flag;
    defer {
        model_settings_mod.shared().launch_locks = saved;
        runtime_state.shared().prefix_cache_disk_flag = disk_was;
        runtime_state.shared().prefix_cache_mem_flag = mem_was;
    }
    model_settings_mod.shared().launch_locks = .{};
    runtime_state.shared().prefix_cache_disk_flag = null;
    runtime_state.shared().prefix_cache_mem_flag = null;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.prefix_cache_disk_gb.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.model("prefix_cache_disk_gb").?.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.prefix_cache_mem_gb.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.model("prefix_cache_mem_gb").?.set);

    runtime_state.shared().prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    runtime_state.shared().prefix_cache_mem_flag = .{ .enabled = true, .bytes = 4 << 30, .source = .flag };
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expectEqualStrings("0", model_settings_mod.shared().launch_locks.prefix_cache_disk_gb.text());
    try std.testing.expectEqualStrings("0", model_settings_mod.shared().launch_locks.model("prefix_cache_disk_gb").?.text());
    try std.testing.expectEqualStrings("4GB", model_settings_mod.shared().launch_locks.prefix_cache_mem_gb.text());
    try std.testing.expectEqualStrings("4GB", model_settings_mod.shared().launch_locks.model("prefix_cache_mem_gb").?.text());
}

test "a launch margin of 0 pins the saved setting instead of leaving it free" {
    const saved = model_settings_mod.shared().launch_locks;
    const flag_was = runtime_state.shared().wired_margin_flag_bytes;
    defer {
        model_settings_mod.shared().launch_locks = saved;
        runtime_state.shared().wired_margin_flag_bytes = flag_was;
    }
    model_settings_mod.shared().launch_locks = .{};
    runtime_state.shared().wired_margin_flag_bytes = 0;
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(model_settings_mod.shared().launch_locks.wired_margin_gib.set);
    try std.testing.expectEqualStrings("0", model_settings_mod.shared().launch_locks.wired_margin_gib.text());
}

test "launch flags: --config-overrides pins yarn_factor only when it names the RoPE or the window" {
    const saved = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved;
    defer model_parse.setConfigOverrides(null);
    model_settings_mod.shared().launch_locks = .{};
    model_parse.setConfigOverrides("{\"text_config\":{\"num_experts_per_tok\":4}}");
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.model("yarn_factor").?.set);
    model_parse.setConfigOverrides("{\"text_config\":{\"rope_parameters\":{\"factor\":4}}}");
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expectEqualStrings("--config-overrides", model_settings_mod.shared().launch_locks.model("yarn_factor").?.text());
}

test "launch flags: --loop, --no-loop, --loop-depth, --loopcd-omega, and --loopcd-ref pin their model settings keys" {
    const saved = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved;

    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    for ([_][]const u8{ "loop", "loop_depth", "loop_cd_omega", "loop_cd_ref", "loop_exit_cos" }) |k| {
        try std.testing.expect(!model_settings_mod.shared().launch_locks.model(k).?.set);
    }

    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{
        .ctx_size = 0,
        .kv_quant = null,
        .mtp = null,
        .vision = null,
        .models_dir = null,
        .no_update_check = false,
        .loop = .{ .enabled = true, .dir = "/tmp/my-loop", .loop_flag_given = true, .depth = 4, .cd_omega = 0.25, .cd_omega_given = true, .cd_ref = .first, .cd_ref_given = true, .exit_cos = 0.999, .exit_cos_given = true },
    });
    try std.testing.expectEqualStrings("--loop /tmp/my-loop", model_settings_mod.shared().launch_locks.model("loop").?.text());
    try std.testing.expectEqualStrings("4", model_settings_mod.shared().launch_locks.model("loop_depth").?.text());
    try std.testing.expectEqualStrings("0.25", model_settings_mod.shared().launch_locks.model("loop_cd_omega").?.text());
    try std.testing.expectEqualStrings("first", model_settings_mod.shared().launch_locks.model("loop_cd_ref").?.text());
    try std.testing.expectEqualStrings("0.999", model_settings_mod.shared().launch_locks.model("loop_exit_cos").?.text());

    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{
        .ctx_size = 0,
        .kv_quant = null,
        .mtp = null,
        .vision = null,
        .models_dir = null,
        .no_update_check = false,
        .loop = .{ .no_loop = true },
    });
    try std.testing.expectEqualStrings("--no-loop", model_settings_mod.shared().launch_locks.model("loop").?.text());
    try std.testing.expect(!model_settings_mod.shared().launch_locks.model("loop_depth").?.set);

    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{
        .ctx_size = 0,
        .kv_quant = null,
        .mtp = null,
        .vision = null,
        .models_dir = null,
        .no_update_check = false,
        .loop = .{ .no_loop = true, .loop_flag_given = true },
    });
    try std.testing.expectEqualStrings("--loop off", model_settings_mod.shared().launch_locks.model("loop").?.text());
}

test "launch flags: --mtp-lora parses alongside --lora, rejects empty, loop, and missing model" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const base_ctx: ValidationContext = .{ .in_process = false, .has_run_model_dir = false, .use_default_models_root = false };
    const saved_model_settings = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved_model_settings;
    const saved_lora = runtime_state.shared().lora_flag;
    const saved_mtp_lora = runtime_state.shared().mtp_lora_flag;
    const saved_loop = runtime_state.shared().loop_flag;
    defer {
        runtime_state.shared().lora_flag = saved_lora;
        runtime_state.shared().mtp_lora_flag = saved_mtp_lora;
        runtime_state.shared().loop_flag = saved_loop;
    }

    var args = switch (tryParseLaunchArgs(a, io, &.{ "--model", "/tmp/model", "--lora", "/tmp/trunk", "--mtp-lora", "/tmp/mtp" }, 0)) {
        .ok => |parsed| parsed,
        else => return error.TestUnexpectedResult,
    };
    try std.testing.expectEqualStrings("/tmp/trunk", args.lora.dir.?);
    try std.testing.expectEqualStrings("/tmp/mtp", args.mtp_lora.dir.?);
    try std.testing.expect(tryValidateAndFinalize(a, io, &args, base_ctx) == .ok);
    try std.testing.expectEqualStrings("/tmp/mtp", runtime_state.shared().mtp_lora_flag.dir.?);

    // Empty path rejected
    try std.testing.expect(tryParseLaunchArgs(a, io, &.{ "--model", "/tmp/model", "--mtp-lora", "" }, 0) == .refused);

    // Loop conflict rejected
    var args_loop: LaunchArgs = .{ .model_dir = "/tmp/model", .mtp_lora = .{ .dir = "/tmp/mtp" }, .loop = .{ .enabled = true, .loop_flag_given = true } };
    try std.testing.expect(tryValidateAndFinalize(a, io, &args_loop, base_ctx) == .refused);

    // Missing model / run rejected, `sushi run` accepted
    var args_nomodel: LaunchArgs = .{ .mtp_lora = .{ .dir = "/tmp/mtp" } };
    try std.testing.expect(tryValidateAndFinalize(a, io, &args_nomodel, base_ctx) == .refused);
    try std.testing.expect(tryValidateAndFinalize(a, io, &args_nomodel, .{ .in_process = false, .has_run_model_dir = true, .use_default_models_root = false }) == .ok);
}

test "L-47: parseMaxConcurrent enforces 1..MAX_CONCURRENT_CAP so cap + 32 cannot wrap u32" {
    try std.testing.expectEqual(@as(u32, 1), try parseMaxConcurrent("1"));
    try std.testing.expectEqual(@as(u32, 16), try parseMaxConcurrent("16"));
    try std.testing.expectEqual(MAX_CONCURRENT_CAP, try parseMaxConcurrent("4096"));
    try expectError(error.BelowMin, parseMaxConcurrent("0"));
    try expectError(error.AboveMax, parseMaxConcurrent("4097"));
    try expectError(error.AboveMax, parseMaxConcurrent("4294967295"));
    try expectError(error.Invalid, parseMaxConcurrent("-1"));
    try expectError(error.Invalid, parseMaxConcurrent("abc"));
    try expectError(error.Invalid, parseMaxConcurrent("+4"));
    try expectError(error.Invalid, parseMaxConcurrent("1_6"));
}

test "launch flags: in-process parser refuses missing values (including key-file and MCP flags), bad values, unknown flags, and removed flags" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Missing value: trailing flag OR flag followed by another `--flag` (covers the 6 previously missing flags too).
    const missing_flags = [_][]const u8{
        "--model",
        "--port",
        "--mcp-port",
        "--mcp-root",
        "--fast-model",
        "--internal-key-file",
        "--cache-transfer-key-file",
        "--ablation-profiles-dir",
        "--ablation-key-file",
        "--api-key",
        "--model-dir",
        "--log-file",
        "--prompt",
        "-p",
        "--prefill-chunk-max",
        "--loop-depth",
        "--mtp-min-depth",
        "--mtp-lookup-max-depth",
    };
    for (missing_flags) |flag| {
        try std.testing.expect(takesValue(flag));
        const trailing = tryParseLaunchArgs(a, io, &.{ "sushi", flag }, 1);
        switch (trailing) {
            .refused => |d| {
                try std.testing.expectEqual(ParseDiagnostic.Kind.missing_value, d.kind);
                try std.testing.expect(std.mem.indexOf(u8, d.message(), flag) != null);
                try std.testing.expect(std.mem.indexOf(u8, d.message(), "expects a value") != null);
            },
            else => return error.TestUnexpectedResult,
        }
        const followed = tryParseLaunchArgs(a, io, &.{ "sushi", flag, "--port", "18901" }, 1);
        switch (followed) {
            .refused => |d| {
                try std.testing.expectEqual(ParseDiagnostic.Kind.missing_value, d.kind);
                try std.testing.expect(std.mem.indexOf(u8, d.message(), "expects a value") != null);
            },
            else => return error.TestUnexpectedResult,
        }
    }

    // Bad-value table (replaces subprocess launch-flag refusal loops).
    const bad_cases = [_]struct { args: []const []const u8, kind: ParseDiagnostic.Kind, needle: []const u8 }{
        .{ .args = &.{ "sushi", "--port", "70000" }, .kind = .bad_value, .needle = "--port: expected an integer in 1..65535" },
        .{ .args = &.{ "sushi", "--port", "0" }, .kind = .bad_value, .needle = "--port: expected an integer in 1..65535" },
        .{ .args = &.{ "sushi", "--port", "-1" }, .kind = .bad_value, .needle = "--port: expected an integer in 1..65535" },
        .{ .args = &.{ "sushi", "--mcp-port", "70000" }, .kind = .bad_value, .needle = "--mcp-port: expected an integer in 0..65535" },
        .{ .args = &.{ "sushi", "--temp", "-1" }, .kind = .bad_value, .needle = "--temp: expected a number from 0 to 2" },
        .{ .args = &.{ "sushi", "--temp", "3.0" }, .kind = .bad_value, .needle = "--temp: expected a number from 0 to 2" },
        .{ .args = &.{ "sushi", "--top-p", "2" }, .kind = .bad_value, .needle = "--top-p: expected a number above 0 and at most 1" },
        .{ .args = &.{ "sushi", "--top-p", "0" }, .kind = .bad_value, .needle = "--top-p: expected a number above 0 and at most 1" },
        .{ .args = &.{ "sushi", "--top-k", "2000" }, .kind = .bad_value, .needle = "--top-k: expected a whole number from 0 to 1000" },
        .{ .args = &.{ "sushi", "--top-k", "-1" }, .kind = .bad_value, .needle = "--top-k: expected a whole number from 0 to 1000" },
        .{ .args = &.{ "sushi", "--max-tokens", "0" }, .kind = .bad_value, .needle = "--max-tokens: expected a whole number of at least 1" },
        .{ .args = &.{ "sushi", "--api-key", "" }, .kind = .bad_value, .needle = "--api-key: the key is empty" },
        .{ .args = &.{ "sushi", "--admin-key", "" }, .kind = .bad_value, .needle = "--admin-key: the key is empty" },
        .{ .args = &.{ "sushi", "--api-key-env", "SUSHI_TEST_DEFINITELY_UNSET_KEY_VAR" }, .kind = .missing_env_key, .needle = "SUSHI_TEST_DEFINITELY_UNSET_KEY_VAR" },
        .{ .args = &.{ "sushi", "--admin-key-env", "SUSHI_TEST_DEFINITELY_UNSET_KEY_VAR" }, .kind = .missing_env_key, .needle = "SUSHI_TEST_DEFINITELY_UNSET_KEY_VAR" },
        .{ .args = &.{ "sushi", "--max-concurrent", "0" }, .kind = .bad_value, .needle = "--max-concurrent: expected a whole number of at least 1" },
        .{ .args = &.{ "sushi", "--prefill-chunk-max", "3000" }, .kind = .bad_value, .needle = "--prefill-chunk-max: expected 512, 1024, 2048, 4096, 8192 or 16384 rows" },
        .{ .args = &.{ "sushi", "--prefill-chunk-min", "256" }, .kind = .bad_value, .needle = "--prefill-chunk-min: expected 512, 1024, 2048, 4096, 8192 or 16384 rows" },
        .{ .args = &.{ "sushi", "--ssd-prefetch", "101" }, .kind = .bad_value, .needle = "--ssd-prefetch: expected an integer in 0..100" },
        .{ .args = &.{ "sushi", "--ssd-prefetch", "-1" }, .kind = .bad_value, .needle = "--ssd-prefetch: expected an integer in 0..100" },
        .{ .args = &.{ "sushi", "--ssd-prefetch", "abc" }, .kind = .bad_value, .needle = "--ssd-prefetch: expected an integer in 0..100" },
        .{ .args = &.{ "sushi", "--ssd-prefetch", "" }, .kind = .bad_value, .needle = "--ssd-prefetch: expected an integer in 0..100" },
        .{ .args = &.{ "sushi", "--ssd-prefetch", "6.5" }, .kind = .bad_value, .needle = "--ssd-prefetch: expected an integer in 0..100" },
        .{ .args = &.{ "sushi", "--ssd-prefetch", "+5" }, .kind = .bad_value, .needle = "--ssd-prefetch: expected an integer in 0..100" },
        .{ .args = &.{ "sushi", "--ssd-prefetch", "1000" }, .kind = .bad_value, .needle = "--ssd-prefetch: expected an integer in 0..100" },
        .{ .args = &.{ "sushi", "--think" }, .kind = .bad_value, .needle = "--think requires" },
        .{ .args = &.{ "sushi", "--think", "--help" }, .kind = .bad_value, .needle = "--think requires" },
        .{ .args = &.{ "sushi", "--think", "bogus" }, .kind = .bad_value, .needle = "--think requires" },
        .{ .args = &.{ "sushi", "--wired", "always" }, .kind = .bad_value, .needle = "--wired: expected auto, on, or off" },
        .{ .args = &.{ "sushi", "--fast-model", "" }, .kind = .bad_value, .needle = "--fast-model: expected a non-empty model id" },
        .{ .args = &.{ "sushi", "--config-overrides", "[]" }, .kind = .bad_value, .needle = "--config-overrides: expected a JSON object" },
        .{ .args = &.{ "sushi", "--kv-quant", "3" }, .kind = .bad_value, .needle = "--kv-quant: expected one of" },
        .{ .args = &.{ "sushi", "--prefix-cache-entries", "2" }, .kind = .removed_flag, .needle = "--prefix-cache-entries is removed" },
        .{ .args = &.{ "sushi", "--prefix-cache-entries=2" }, .kind = .removed_flag, .needle = "--prefix-cache-entries is removed" },
        .{ .args = &.{ "sushi", "--prefill-chunk", "4096" }, .kind = .removed_flag, .needle = "--prefill-chunk is removed: use --prefill-chunk-max <n> and --prefill-chunk-min <n> (512, 1024, 2048, 4096, 8192 or 16384 rows)" },
        .{ .args = &.{ "sushi", "--prefill-chunk=4096" }, .kind = .removed_flag, .needle = "--prefill-chunk is removed" },
        .{ .args = &.{ "sushi", "--drafter", "/tmp/d" }, .kind = .removed_flag, .needle = "--drafter is removed" },
        .{ .args = &.{ "sushi", "--drafter=/tmp/d" }, .kind = .removed_flag, .needle = "--drafter is removed" },
        .{ .args = &.{ "sushi", "--drafter-min-depth", "2" }, .kind = .removed_flag, .needle = "--drafter-min-depth is removed" },
        .{ .args = &.{ "sushi", "--drafter-max-depth", "8" }, .kind = .removed_flag, .needle = "--drafter-max-depth is removed" },
        .{ .args = &.{ "sushi", "--no-drafter" }, .kind = .removed_flag, .needle = "--no-drafter is removed" },
        .{ .args = &.{ "sushi", "--glm-mlx-engine" }, .kind = .removed_flag, .needle = "--glm-mlx-engine is removed" },
        .{ .args = &.{ "sushi", "--qwen-mlx-engine" }, .kind = .removed_flag, .needle = "--qwen-mlx-engine is removed" },
        .{ .args = &.{ "sushi", "--ds41-mlx-engine" }, .kind = .removed_flag, .needle = "--ds41-mlx-engine is removed" },
    };
    for (bad_cases) |c| {
        switch (tryParseLaunchArgs(a, io, c.args, 1)) {
            .refused => |d| {
                try std.testing.expectEqual(c.kind, d.kind);
                try std.testing.expect(std.mem.indexOf(u8, d.message(), c.needle) != null);
            },
            else => return error.TestUnexpectedResult,
        }
    }

    // Unknown & historically removed flags stay refused by name (replaces 30 subprocesses in test_serving_deps.sh).
    const rejected_flags = [_][]const u8{
        "--no-such-flag",
        "--engine",
        "--model=/tmp/m",
        "--no-safety",
        "--warmup-eager",
        "--no-warmup-eager",
        "--kv-attn-mode",
        "--decode-attn-quant",
        "--no-decode-attn-quant",
        "--mtp-depth",
        "--mtp-history-window",
        "--draft-block-size",
        "--tokenize-cache-entries",
        "--prefill-trace",
        "--hf-overrides",
        "--mtp-cascade",
        "--no-prefix-cache-ram",
        "--fast",
        "--pld",
        "--no-pld",
        "--pld-draft-len",
        "--pld-key-len",
        "--ssm-checkpoint-stride",
        "--expert-cache-gb",
        "--embedding-max-length",
        "--reasoning-budget",
        "--logit-bias-file",
        "--think-penalty",
        "--mtp-typical",
        "--mtp-tokenv3",
        "--mtp-greedy-tail",
    };
    for (rejected_flags) |flag| {
        try std.testing.expect(!takesValue(flag));
        switch (tryParseLaunchArgs(a, io, &.{ "sushi", flag }, 1)) {
            .refused => |d| {
                try std.testing.expectEqual(ParseDiagnostic.Kind.unknown_flag, d.kind);
                try std.testing.expect(std.mem.indexOf(u8, d.message(), flag) != null);
            },
            else => return error.TestUnexpectedResult,
        }
    }
}

test "launch flags: in-process parser accepts --ssd-prefetch, key-file flags, and --max-resident-mem auto reset" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const adaptive_config = @import("adaptive_config.zig");
    const saved_prefetch = model_mod.shared().ssd_prefetch;
    const saved_paths = adaptive_config.paths;
    defer {
        model_mod.shared().ssd_prefetch = saved_prefetch;
        adaptive_config.paths = saved_paths;
    }

    for ([_]struct { text: []const u8, want: u8 }{
        .{ .text = "0", .want = 0 },
        .{ .text = "65", .want = 65 },
        .{ .text = "100", .want = 100 },
    }) |c| {
        switch (tryParseLaunchArgs(a, io, &.{ "sushi", "--ssd-prefetch", c.text }, 1)) {
            .ok => {},
            else => return error.TestUnexpectedResult,
        }
        try std.testing.expectEqual(@as(?@import("model_settings.zig").SsdPrefetchMode, .{ .pct = c.want }), model_mod.shared().ssd_prefetch);
    }

    // Repeated flags: the last one wins, and `auto` survives as the adaptive mode.
    switch (tryParseLaunchArgs(a, io, &.{ "sushi", "--ssd-prefetch", "auto", "--ssd-prefetch", "0" }, 1)) {
        .ok => {},
        else => return error.TestUnexpectedResult,
    }
    try std.testing.expectEqual(@as(?@import("model_settings.zig").SsdPrefetchMode, .{ .pct = 0 }), model_mod.shared().ssd_prefetch);
    switch (tryParseLaunchArgs(a, io, &.{ "sushi", "--ssd-prefetch", "40", "--ssd-prefetch", "auto" }, 1)) {
        .ok => {},
        else => return error.TestUnexpectedResult,
    }
    try std.testing.expectEqual(@as(?@import("model_settings.zig").SsdPrefetchMode, .auto), model_mod.shared().ssd_prefetch);

    switch (tryParseLaunchArgs(a, io, &.{
        "sushi",
        "--internal-key-file",
        "/tmp/ik",
        "--cache-transfer-key-file",
        "/tmp/ck",
        "--ablation-profiles-dir",
        "/tmp/ap",
        "--ablation-key-file",
        "/tmp/ak",
        "--mcp-legacy-tools",
        "--max-resident-mem",
        "1GB",
        "--max-resident-mem",
        "auto",
    }, 1)) {
        .ok => |p| {
            try std.testing.expect(p.mcp_legacy_tools);
            try std.testing.expectEqual(@as(?u64, null), p.max_resident_mem_flag);
            try std.testing.expectEqualStrings("/tmp/ik", adaptive_config.paths.internal_key_file.?);
            try std.testing.expectEqualStrings("/tmp/ck", adaptive_config.paths.cache_transfer_key_file.?);
            try std.testing.expectEqualStrings("/tmp/ap", adaptive_config.paths.ablation_profiles_dir.?);
            try std.testing.expectEqualStrings("/tmp/ak", adaptive_config.paths.ablation_key_file.?);
        },
        else => return error.TestUnexpectedResult,
    }
}

test "launch flags: in-process validation refuses cross-flag conflicts" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const saved_launch = settings_resolve.shared().launch;
    const saved_vision = model_settings_mod.shared().vision_flag;
    const saved_decode = runtime_state.shared().prefill_decode_share;
    const saved_decode_exp = runtime_state.shared().prefill_decode_share_explicit;
    defer {
        settings_resolve.shared().launch = saved_launch;
        model_settings_mod.shared().vision_flag = saved_vision;
        runtime_state.shared().prefill_decode_share = saved_decode;
        runtime_state.shared().prefill_decode_share_explicit = saved_decode_exp;
    }

    const base_ctx = ValidationContext{ .in_process = false, .has_run_model_dir = false, .use_default_models_root = false };

    // --mtp-lookup-max-depth parses into the lookup-only cap without touching MTP bounds and validates against --mtp-min-depth.
    {
        const saved_bounds = depth_bounds.shared().active;
        const saved_lookup_disabled = generate_mod.shared().mtp_lookup_disabled;
        defer {
            depth_bounds.shared().active = saved_bounds;
            generate_mod.shared().mtp_lookup_disabled = saved_lookup_disabled;
        }
        depth_bounds.shared().active = .{};
        var parsed = switch (tryParseLaunchArgs(a, io, &.{ "sushi", "--mtp-max-depth", "2", "--mtp-lookup-max-depth", "7" }, 1)) {
            .ok => |p| p,
            else => return error.TestUnexpectedResult,
        };
        try std.testing.expectEqual(@as(u32, 2), depth_bounds.shared().active.max);
        try std.testing.expectEqual(@as(u32, 7), depth_bounds.shared().active.lookup_max);
        try std.testing.expectEqual(@as(u32, 1), depth_bounds.shared().active.min);
        switch (tryValidateAndFinalize(a, io, &parsed, base_ctx)) {
            .ok => {},
            else => return error.TestUnexpectedResult,
        }
        for ([_][]const u8{ "0", "9", "-1", "abc" }) |bad| {
            switch (tryParseLaunchArgs(a, io, &.{ "sushi", "--mtp-lookup-max-depth", bad }, 1)) {
                .refused => |d| try std.testing.expectEqual(ParseDiagnostic.Kind.bad_value, d.kind),
                else => return error.TestUnexpectedResult,
            }
        }
        // --mtp-min-depth above --mtp-lookup-max-depth is refused at validation.
        for ([_][]const []const u8{
            &.{ "sushi", "--mtp-min-depth", "4", "--mtp-lookup-max-depth", "2" },
            &.{ "sushi", "--mtp-min-depth", "4", "--mtp-max-depth", "6", "--mtp-lookup-max-depth", "2" },
        }) |argv| {
            depth_bounds.shared().active = .{};
            var bad_p = switch (tryParseLaunchArgs(a, io, argv, 1)) {
                .ok => |p| p,
                else => return error.TestUnexpectedResult,
            };
            switch (tryValidateAndFinalize(a, io, &bad_p, base_ctx)) {
                .refused => |d| try std.testing.expect(std.mem.indexOf(u8, d.message(), "--mtp-min-depth 4 is above --mtp-lookup-max-depth 2") != null),
                else => return error.TestUnexpectedResult,
            }
        }
        // Pinned neural depth with wider lookup cap and A/B --no-mtp-lookup override both validate cleanly.
        depth_bounds.shared().active = .{};
        generate_mod.shared().mtp_lookup_disabled = false;
        var pinned_p = switch (tryParseLaunchArgs(a, io, &.{ "sushi", "--mtp-min-depth", "2", "--mtp-max-depth", "2", "--mtp-lookup-max-depth", "7", "--no-mtp-lookup" }, 1)) {
            .ok => |p| p,
            else => return error.TestUnexpectedResult,
        };
        try std.testing.expectEqual(@as(?u32, 2), depth_bounds.shared().active.pinned());
        try std.testing.expectEqual(@as(u32, 7), depth_bounds.shared().active.lookup_max);
        switch (tryValidateAndFinalize(a, io, &pinned_p, base_ctx)) {
            .ok => {},
            else => return error.TestUnexpectedResult,
        }
    }

    // --mtp / --no-mtp conflicts in both orders.
    for ([_][]const []const u8{
        &.{ "sushi", "--mtp", "--no-mtp" },
        &.{ "sushi", "--no-mtp", "--mtp" },
    }) |argv| {
        var parsed = switch (tryParseLaunchArgs(a, io, argv, 1)) {
            .ok => |p| p,
            else => return error.TestUnexpectedResult,
        };
        switch (tryValidateAndFinalize(a, io, &parsed, base_ctx)) {
            .refused => |d| try std.testing.expect(std.mem.indexOf(u8, d.message(), "--mtp and --no-mtp conflict; pass one") != null),
            else => return error.TestUnexpectedResult,
        }
        // A host that runs the serve in its own process lives on past a refusal: it returns, never exits.
        try expectError(error.RefusalLogged, validateAndFinalize(a, io, &parsed, base_ctx));
    }

    // --prefill-chunk-min above --prefill-chunk-max.
    settings_resolve.shared().launch = .{};
    {
        var parsed = switch (tryParseLaunchArgs(a, io, &.{ "sushi", "--prefill-chunk-min", "2048", "--prefill-chunk-max", "1024" }, 1)) {
            .ok => |p| p,
            else => return error.TestUnexpectedResult,
        };
        switch (tryValidateAndFinalize(a, io, &parsed, base_ctx)) {
            .refused => |d| try std.testing.expect(std.mem.indexOf(u8, d.message(), "--prefill-chunk-min 2048 is above --prefill-chunk-max 1024") != null),
            else => return error.TestUnexpectedResult,
        }
    }
    settings_resolve.shared().launch = .{};

    // --prefill-decode-share out of range.
    for ([_][]const u8{ "0.95", "inf" }) |bad| {
        var parsed = switch (tryParseLaunchArgs(a, io, &.{ "sushi", "--prefill-decode-share", bad }, 1)) {
            .ok => |p| p,
            else => return error.TestUnexpectedResult,
        };
        switch (tryValidateAndFinalize(a, io, &parsed, base_ctx)) {
            .refused => |d| try std.testing.expect(std.mem.indexOf(u8, d.message(), "--prefill-decode-share: expected a number from 0 to 0.9") != null),
            else => return error.TestUnexpectedResult,
        }
    }

    // --prompt / -p conflicts with --serve, --port, --host, --tool on.
    for ([_][]const u8{ "-p", "--prompt" }) |alias| {
        for ([_][]const []const u8{
            &.{ "sushi", "--model", "/m", alias, "hi", "--serve" },
            &.{ "sushi", "--model", "/m", alias, "hi", "--port", "12345" },
            &.{ "sushi", "--model", "/m", alias, "hi", "--host", "0.0.0.0" },
        }) |argv| {
            var parsed = switch (tryParseLaunchArgs(a, io, argv, 1)) {
                .ok => |p| p,
                else => return error.TestUnexpectedResult,
            };
            switch (tryValidateAndFinalize(a, io, &parsed, base_ctx)) {
                .prompt_mode_conflict => |d| try std.testing.expect(std.mem.indexOf(u8, d.message(), "cannot be combined") != null),
                else => return error.TestUnexpectedResult,
            }
        }
        // --tool on with `sushi run`: hits prompt_mode_conflict; without `sushi run`: hits `--tool: only valid with`.
        var with_run = switch (tryParseLaunchArgs(a, io, &.{ "sushi", alias, "hi", "--tool", "on" }, 1)) {
            .ok => |p| p,
            else => return error.TestUnexpectedResult,
        };
        switch (tryValidateAndFinalize(a, io, &with_run, .{ .in_process = false, .has_run_model_dir = true, .use_default_models_root = false })) {
            .prompt_mode_conflict => |d| try std.testing.expect(std.mem.indexOf(u8, d.message(), "cannot be combined") != null),
            else => return error.TestUnexpectedResult,
        }
        var without_run = switch (tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", alias, "hi", "--tool", "on" }, 1)) {
            .ok => |p| p,
            else => return error.TestUnexpectedResult,
        };
        switch (tryValidateAndFinalize(a, io, &without_run, base_ctx)) {
            .refused => |d| try std.testing.expect(std.mem.indexOf(u8, d.message(), "only valid with") != null),
            else => return error.TestUnexpectedResult,
        }
    }
}

test "launch flags: --api-key-strict without a key is refused by name" {
    try std.testing.expectEqualStrings("--api-key-strict requires --api-key, --api-key-env, --admin-key, or --admin-key-env; without a key the server would start open", apiKeyStrictRefusal(true, null).?);
    try std.testing.expect(apiKeyStrictRefusal(true, "k") == null);
    try std.testing.expect(apiKeyStrictRefusal(false, null) == null);
}

test "launch flags: --admin-key sets g_admin_key and pairs with --api-key-strict" {
    const a = std.testing.allocator;
    const prev_api = server_state.shared().g_api_key;
    const prev_admin = server_state.shared().g_admin_key;
    const prev_strict = server_state.shared().g_api_key_strict;
    defer {
        server_state.shared().g_api_key = prev_api;
        server_state.shared().g_admin_key = prev_admin;
        server_state.shared().g_api_key_strict = prev_strict;
    }
    server_state.shared().g_api_key = null;
    server_state.shared().g_admin_key = null;
    server_state.shared().g_api_key_strict = false;

    const args = [_][]const u8{ "sushi", "--model", "/tmp/m", "--prompt", "hi", "--admin-key", "adm-s3cret", "--api-key-strict" };
    var parsed = switch (parseLaunchArgs(a, std.testing.io, &args, 1)) {
        .ok => |p| p,
        else => return error.UnexpectedNonOk,
    };
    try std.testing.expect(server_state.shared().g_api_key == null);
    try std.testing.expectEqualStrings("adm-s3cret", server_state.shared().g_admin_key.?);
    try std.testing.expect(server_state.shared().g_api_key_strict);
    try std.testing.expect(apiKeyStrictRefusal(server_state.shared().g_api_key_strict, server_state.shared().g_api_key orelse server_state.shared().g_admin_key) == null);
    try validateAndFinalize(a, std.testing.io, &parsed, .{
        .in_process = false,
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
        .in_process = false,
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
    const saved_locks = model_settings_mod.shared().launch_locks;
    const saved_fast = server_state.shared().fast_model_flag;
    const saved_root = server_state.shared().mcp_root;
    const saved_root_flag = server_state.shared().mcp_root_flag;
    const saved_root_locked = server_state.shared().mcp_root_locked;
    defer {
        model_settings_mod.shared().launch_locks = saved_locks;
        server_state.shared().fast_model_flag = saved_fast;
        server_state.shared().mcp_root = saved_root;
        server_state.shared().mcp_root_flag = saved_root_flag;
        server_state.shared().mcp_root_locked = saved_root_locked;
    }
    model_settings_mod.shared().launch_locks = .{};
    server_state.shared().fast_model_flag = null;

    const args = [_][]const u8{ "sushi", "--serve", "--fast-model", "small-4bpw" };
    var parsed = switch (parseLaunchArgs(a, std.testing.io, &args, 1)) {
        .ok => |p| p,
        else => return error.UnexpectedNonOk,
    };
    try std.testing.expectEqualStrings("small-4bpw", parsed.fast_model_flag.?);
    try validateAndFinalize(a, std.testing.io, &parsed, .{
        .in_process = false,
        .has_run_model_dir = false,
        .use_default_models_root = false,
    });
    try std.testing.expectEqualStrings("small-4bpw", server_state.shared().fast_model_flag.?);
    try std.testing.expect(model_settings_mod.shared().launch_locks.fast_model.set);
    try std.testing.expectEqualStrings("small-4bpw", model_settings_mod.shared().launch_locks.fast_model.text());

    // Without --fast-model, lock stays unset.
    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.fast_model.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.mcp_root.set);
}

test "launch flags: --mcp-root sets server_state.shared().mcp_root_locked/flag and pins launch_locks.mcp_root" {
    const a = std.testing.allocator;
    const saved_locks = model_settings_mod.shared().launch_locks;
    const saved_root = server_state.shared().mcp_root;
    const saved_root_flag = server_state.shared().mcp_root_flag;
    const saved_root_locked = server_state.shared().mcp_root_locked;
    defer {
        model_settings_mod.shared().launch_locks = saved_locks;
        server_state.shared().mcp_root = saved_root;
        server_state.shared().mcp_root_flag = saved_root_flag;
        server_state.shared().mcp_root_locked = saved_root_locked;
    }
    model_settings_mod.shared().launch_locks = .{};
    server_state.shared().mcp_root = null;
    server_state.shared().mcp_root_flag = null;
    server_state.shared().mcp_root_locked = false;

    const args = [_][]const u8{ "sushi", "--serve", "--mcp-root", "/workspace/custom" };
    var parsed = switch (parseLaunchArgs(a, std.testing.io, &args, 1)) {
        .ok => |p| p,
        else => return error.UnexpectedNonOk,
    };
    try validateAndFinalize(a, std.testing.io, &parsed, .{
        .in_process = false,
        .has_run_model_dir = false,
        .use_default_models_root = false,
    });
    try std.testing.expectEqualStrings("/workspace/custom", server_state.shared().mcp_root.?);
    try std.testing.expectEqualStrings("/workspace/custom", server_state.shared().mcp_root_flag.?);
    try std.testing.expect(server_state.shared().mcp_root_locked);
    try std.testing.expect(model_settings_mod.shared().launch_locks.mcp_root.set);
    try std.testing.expectEqualStrings("/workspace/custom", model_settings_mod.shared().launch_locks.mcp_root.text());

    // Empty `--mcp-root ""` is refused instead of silently falling through.
    const empty_args = [_][]const u8{ "sushi", "--serve", "--mcp-root", "" };
    switch (tryParseLaunchArgs(a, std.testing.io, &empty_args, 1)) {
        .refused => |d| try std.testing.expectEqual(ParseDiagnostic.Kind.bad_value, d.kind),
        else => return error.TestExpectedRejection,
    }
}

test "launch flags: --ban-script parses off|cjk, rejects invalid values, and pins server.ban_script" {
    const a = std.testing.allocator;
    const saved_locks = model_settings_mod.shared().launch_locks;
    const saved_flag = runtime_state.banScriptFlag();
    defer {
        model_settings_mod.shared().launch_locks = saved_locks;
        runtime_state.setBanScriptFlag(saved_flag);
    }

    const r_cjk = tryParseLaunchArgs(a, std.testing.io, &.{ "sushi", "--ban-script", "cjk" }, 1);
    try std.testing.expectEqual(@as(?script_ban.Script, .cjk), r_cjk.ok.ban_script_flag);

    const r_off = tryParseLaunchArgs(a, std.testing.io, &.{ "sushi", "--ban-script", "off" }, 1);
    try std.testing.expectEqual(@as(?script_ban.Script, .off), r_off.ok.ban_script_flag);

    const r_bad = tryParseLaunchArgs(a, std.testing.io, &.{ "sushi", "--ban-script", "latin" }, 1);
    try std.testing.expect(r_bad == .refused);
    try std.testing.expectEqual(ParseDiagnostic.Kind.bad_value, r_bad.refused.kind);
    try std.testing.expect(std.mem.indexOf(u8, r_bad.refused.message(), "--ban-script") != null);

    const r_miss = tryParseLaunchArgs(a, std.testing.io, &.{ "sushi", "--ban-script" }, 1);
    try std.testing.expect(r_miss == .refused);
    try std.testing.expectEqual(ParseDiagnostic.Kind.missing_value, r_miss.refused.kind);

    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .ban_script = .cjk });
    try std.testing.expect(model_settings_mod.shared().launch_locks.ban_script.set);
    try std.testing.expectEqualStrings("cjk", model_settings_mod.shared().launch_locks.ban_script.text());

    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.ban_script.set);
}

test "launch flags: --kv-offload and --kv-offload-dir parse, reject bad values (no auto, no ram flag), and pin their server locks" {
    const a = std.testing.allocator;
    const saved_locks = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved_locks;

    const r_ok = tryParseLaunchArgs(a, std.testing.io, &.{ "sushi", "--kv-offload", "on", "--kv-offload-dir", "/tmp/kvo" }, 1);
    try std.testing.expectEqual(@as(?kv_offload_types.Mode, .on), r_ok.ok.kv_offload_flag);
    try std.testing.expectEqualStrings("/tmp/kvo", r_ok.ok.kv_offload_dir_flag.?);
    for ([_][]const u8{ "off", "on" }) |word| {
        const r = tryParseLaunchArgs(a, std.testing.io, &.{ "sushi", "--kv-offload", word }, 1);
        try std.testing.expectEqualStrings(word, @tagName(r.ok.kv_offload_flag.?));
    }

    const bad = [_][]const []const u8{
        &.{ "sushi", "--kv-offload", "maybe" },
        &.{ "sushi", "--kv-offload", "auto" },
        &.{ "sushi", "--kv-offload-dir", "" },
        &.{ "sushi", "--kv-offload-dir", "relative/path" },
    };
    for (bad) |argv| {
        const r = tryParseLaunchArgs(a, std.testing.io, argv, 1);
        try std.testing.expect(r == .refused);
        try std.testing.expectEqual(ParseDiagnostic.Kind.bad_value, r.refused.kind);
        try std.testing.expect(std.mem.indexOf(u8, r.refused.message(), "--kv-offload") != null);
    }
    for ([_][]const []const u8{ &.{ "sushi", "--kv-offload" }, &.{ "sushi", "--kv-offload-dir" } }) |argv| {
        const r = tryParseLaunchArgs(a, std.testing.io, argv, 1);
        try std.testing.expect(r == .refused);
        try std.testing.expectEqual(ParseDiagnostic.Kind.missing_value, r.refused.kind);
    }
    // The pool size is never a user flag: D97 sizes it.
    const gone = tryParseLaunchArgs(a, std.testing.io, &.{ "sushi", "--kv-offload-ram-gb", "1" }, 1);
    try std.testing.expect(gone == .refused);

    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .kv_offload = .on, .kv_offload_dir = "/tmp/kvo" });
    try std.testing.expectEqualStrings("on", model_settings_mod.shared().launch_locks.kv_offload.text());
    try std.testing.expectEqualStrings("/tmp/kvo", model_settings_mod.shared().launch_locks.kv_offload_dir.text());

    model_settings_mod.shared().launch_locks = .{};
    pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false });
    try std.testing.expect(!model_settings_mod.shared().launch_locks.kv_offload.set);
    try std.testing.expect(!model_settings_mod.shared().launch_locks.kv_offload_dir.set);
}

test "launch flags: Engram accepts explicit auto and rejects unsupported choices" {
    const saved = model_mod.shared().engram_flags;
    defer model_mod.shared().engram_flags = saved;
    for ([_][]const u8{ "auto", "off", "0", "256K", "512K", "1M", "2M", "4M", "8M", "16M" }) |rows| {
        switch (tryParseLaunchArgs(std.testing.allocator, std.testing.io, &.{ "sushi", "--engram-cache-rows", rows, "--engram-resident-scales", "auto" }, 1)) {
            .ok => {},
            else => return error.TestUnexpectedResult,
        }
        try std.testing.expectEqualStrings(if (std.mem.eql(u8, rows, "0")) "off" else rows, @tagName(model_mod.shared().engram_flags.rows.?));
        try std.testing.expect(model_mod.shared().engram_flags.scales == .auto);
    }
    for ([_][]const u8{ "--engram-cache-rows", "--engram-resident-scales" }) |key| {
        try std.testing.expect(tryParseLaunchArgs(std.testing.allocator, std.testing.io, &.{ "sushi", key, "bad" }, 1) == .refused);
    }
}

test "launch flags: --guest-manifest routes to compat print without refusal" {
    try std.testing.expect(tryParseLaunchArgs(std.testing.allocator, std.testing.io, &.{ "sushi", "--guest-manifest" }, 1) == .print_guest_manifest);
}

test "launch flags: --alias parses valid IDs, rejects bad/missing/equals values, and validates serve/model requirements" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const saved_locks = model_settings_mod.shared().launch_locks;
    defer model_settings_mod.shared().launch_locks = saved_locks;

    // 1. Valid serve modes: `--model --serve`, `sushi serve --model`, `sushi run <model>`.
    {
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/models/pack", "--serve", "--alias", "gpt-4o" }, 1).ok;
        try std.testing.expectEqualStrings("gpt-4o", p.alias_flag.?);
        model_settings_mod.shared().launch_locks = .{};
        try std.testing.expect(tryValidateAndFinalize(a, io, &p, .{ .in_process = false, .has_run_model_dir = false, .use_default_models_root = false }) == .ok);
    }
    {
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "serve", "--model", "/models/pack", "--alias", "anthropic/claude-sonnet-4-5" }, 2).ok;
        try std.testing.expectEqualStrings("anthropic/claude-sonnet-4-5", p.alias_flag.?);
        model_settings_mod.shared().launch_locks = .{};
        try std.testing.expect(tryValidateAndFinalize(a, io, &p, .{ .in_process = false, .has_run_model_dir = false, .use_default_models_root = true }) == .ok);
    }
    {
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "run", "qwen3.8-flash-next", "--alias", "claude-opus-4-6" }, 3).ok;
        try std.testing.expectEqualStrings("claude-opus-4-6", p.alias_flag.?);
        model_settings_mod.shared().launch_locks = .{};
        try std.testing.expect(tryValidateAndFinalize(a, io, &p, .{ .in_process = false, .has_run_model_dir = true, .use_default_models_root = true }) == .ok);
    }
    // Last --alias wins.
    {
        const p = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--alias", "first", "--alias", "second" }, 1).ok;
        try std.testing.expectEqualStrings("second", p.alias_flag.?);
    }

    // 2. Missing value, equals form, and invalid values refused at parse time.
    {
        const r = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--alias" }, 1);
        try std.testing.expect(r == .refused);
        try std.testing.expectEqual(ParseDiagnostic.Kind.missing_value, r.refused.kind);
    }
    {
        const r = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--alias=gpt-4o" }, 1);
        try std.testing.expect(r == .refused);
        try std.testing.expectEqual(ParseDiagnostic.Kind.unknown_flag, r.refused.kind);
    }
    for ([_][]const u8{ "", "   ", "bad\nid", "/abs/path", "foo/", "~/home", "a/../b", "sushi", "rescan", "load-preview", "foo?bar" }) |bad| {
        const r = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--alias", bad }, 1);
        try std.testing.expect(r == .refused);
        try std.testing.expectEqual(ParseDiagnostic.Kind.bad_value, r.refused.kind);
        try std.testing.expect(std.mem.indexOf(u8, r.refused.message(), "--alias") != null);
    }

    // 3. Cross-flag conflicts: headless serve, offline mode, --prompt, and in-process bench.
    {
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "serve", "--alias", "gpt-4o" }, 2).ok;
        const v = tryValidateAndFinalize(a, io, &p, .{ .in_process = false, .has_run_model_dir = false, .use_default_models_root = true });
        try std.testing.expect(v == .refused);
        try std.testing.expectEqual(ParseDiagnostic.Kind.conflict, v.refused.kind);
        try std.testing.expect(std.mem.indexOf(u8, v.refused.message(), "--alias") != null);
    }
    {
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--alias", "gpt-4o" }, 1).ok;
        const v = tryValidateAndFinalize(a, io, &p, .{ .in_process = false, .has_run_model_dir = false, .use_default_models_root = false });
        try std.testing.expect(v == .refused);
        try std.testing.expectEqual(ParseDiagnostic.Kind.conflict, v.refused.kind);
    }
    {
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "-p", "hi", "--alias", "gpt-4o" }, 1).ok;
        const v = tryValidateAndFinalize(a, io, &p, .{ .in_process = false, .has_run_model_dir = false, .use_default_models_root = false });
        try std.testing.expect(v == .prompt_mode_conflict);
    }
    {
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--alias", "gpt-4o" }, 1).ok;
        const v = tryValidateAndFinalize(a, io, &p, .{ .in_process = true, .has_run_model_dir = false, .use_default_models_root = false });
        try std.testing.expect(v == .refused);
        try std.testing.expectEqual(ParseDiagnostic.Kind.conflict, v.refused.kind);
    }
}

test "launch flags: --vision-dynamic and --no-vision-dynamic parse, reject conflicts, store runtime flag, and pin launch locks" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const saved_locks = model_settings_mod.shared().launch_locks;
    const saved_vision = model_settings_mod.shared().vision_flag;
    const saved_vision_dyn = model_settings_mod.shared().vision_dynamic_flag;
    defer {
        model_settings_mod.shared().launch_locks = saved_locks;
        model_settings_mod.shared().vision_flag = saved_vision;
        model_settings_mod.shared().vision_dynamic_flag = saved_vision_dyn;
    }
    const base_ctx = ValidationContext{ .in_process = false, .has_run_model_dir = false, .use_default_models_root = false };

    // 1. Neither flag leaves flag and locks unset.
    {
        model_settings_mod.shared().launch_locks = .{};
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve" }, 1).ok;
        try std.testing.expectEqual(@as(?bool, null), p.visionDynamicFlag());
        try std.testing.expectEqual(@as(?VisionCliMode, null), p.visionMode());
        try std.testing.expect(tryValidateAndFinalize(a, io, &p, base_ctx) == .ok);
        try std.testing.expectEqual(@as(?bool, null), model_settings_mod.shared().vision_dynamic_flag);
        try std.testing.expect(!model_settings_mod.shared().launch_locks.vision_dynamic.set);
        try std.testing.expect(!model_settings_mod.shared().launch_locks.model("vision_dynamic").?.set);
    }

    // 2. --vision-dynamic sets flag true and pins both launch lock slots to "on".
    {
        model_settings_mod.shared().launch_locks = .{};
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--vision-dynamic" }, 1).ok;
        try std.testing.expectEqual(@as(?bool, true), p.visionDynamicFlag());
        try std.testing.expectEqual(@as(?VisionCliMode, .dynamic), p.visionMode());
        try std.testing.expect(tryValidateAndFinalize(a, io, &p, base_ctx) == .ok);
        try std.testing.expectEqual(@as(?bool, true), model_settings_mod.shared().vision_dynamic_flag);
        try std.testing.expectEqual(@as(?bool, null), model_settings_mod.shared().vision_flag);
        try std.testing.expectEqualStrings("on", model_settings_mod.shared().launch_locks.vision_dynamic.text());
        try std.testing.expectEqualStrings("on", model_settings_mod.shared().launch_locks.model("vision_dynamic").?.text());
    }

    // 3. --no-vision-dynamic sets flag false and pins both launch lock slots to "off".
    {
        model_settings_mod.shared().launch_locks = .{};
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--no-vision-dynamic" }, 1).ok;
        try std.testing.expectEqual(@as(?bool, false), p.visionDynamicFlag());
        try std.testing.expectEqual(@as(?VisionCliMode, .resident), p.visionMode());
        try std.testing.expect(tryValidateAndFinalize(a, io, &p, base_ctx) == .ok);
        try std.testing.expectEqual(@as(?bool, false), model_settings_mod.shared().vision_dynamic_flag);
        try std.testing.expectEqualStrings("off", model_settings_mod.shared().launch_locks.vision_dynamic.text());
        try std.testing.expectEqualStrings("off", model_settings_mod.shared().launch_locks.model("vision_dynamic").?.text());
    }

    // 4. --vision + --vision-dynamic and --no-vision + --no-vision-dynamic are allowed.
    for ([_][]const []const u8{
        &.{ "sushi", "--model", "/m", "--serve", "--vision", "--vision-dynamic" },
        &.{ "sushi", "--model", "/m", "--serve", "--no-vision", "--no-vision-dynamic" },
    }) |argv| {
        model_settings_mod.shared().launch_locks = .{};
        var p = tryParseLaunchArgs(a, io, argv, 1).ok;
        try std.testing.expect(tryValidateAndFinalize(a, io, &p, base_ctx) == .ok);
    }

    // 5. Conflicts: --vision-dynamic + --no-vision-dynamic (both orders) and --no-vision + --vision-dynamic (both orders).
    for ([_]struct { argv: []const []const u8, needle: []const u8 }{
        .{ .argv = &.{ "sushi", "--vision-dynamic", "--no-vision-dynamic" }, .needle = "--vision-dynamic and --no-vision-dynamic conflict" },
        .{ .argv = &.{ "sushi", "--no-vision-dynamic", "--vision-dynamic" }, .needle = "--vision-dynamic and --no-vision-dynamic conflict" },
        .{ .argv = &.{ "sushi", "--no-vision", "--vision-dynamic" }, .needle = "--no-vision and --vision-dynamic conflict" },
        .{ .argv = &.{ "sushi", "--vision-dynamic", "--no-vision" }, .needle = "--no-vision and --vision-dynamic conflict" },
    }) |c| {
        var p = tryParseLaunchArgs(a, io, c.argv, 1).ok;
        switch (tryValidateAndFinalize(a, io, &p, base_ctx)) {
            .refused => |d| {
                try std.testing.expectEqual(ParseDiagnostic.Kind.conflict, d.kind);
                try std.testing.expect(std.mem.indexOf(u8, d.message(), c.needle) != null);
            },
            else => return error.TestUnexpectedResult,
        }
    }
}

test "--tp-reconnect-ms parses 0 and positive ms, rejects invalid values, and outranks SUSHI_TP_RECONNECT_MS" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const prev_flag = runtime_state.shared().tp_reconnect_ms_flag;
    defer runtime_state.shared().tp_reconnect_ms_flag = prev_flag;

    // Default (when flag and env unset) is 5000 ms; env parses 0 / positive ms and flag outranks env.
    runtime_state.shared().tp_reconnect_ms_flag = null;
    if (std.c.getenv("SUSHI_TP_RECONNECT_MS") == null) {
        try std.testing.expectEqual(runtime_state.DEFAULT_TP_RECONNECT_MS, runtime_state.resolvedTpReconnectMs());
    }
    try std.testing.expectEqual(runtime_state.DEFAULT_TP_RECONNECT_MS, runtime_state.parseTpReconnectMs(null, null));
    try std.testing.expectEqual(@as(u32, 0), runtime_state.parseTpReconnectMs(null, "0"));
    try std.testing.expectEqual(@as(u32, 0), runtime_state.parseTpReconnectMs(null, " 0 \n"));
    try std.testing.expectEqual(@as(u32, 1234), runtime_state.parseTpReconnectMs(null, "1234"));
    try std.testing.expectEqual(runtime_state.DEFAULT_TP_RECONNECT_MS, runtime_state.parseTpReconnectMs(null, "bogus"));
    try std.testing.expectEqual(@as(u32, 7500), runtime_state.parseTpReconnectMs(7500, "0"));
    try std.testing.expectEqual(@as(u32, 0), runtime_state.parseTpReconnectMs(0, "9000"));

    // Valid values: 0 (immediate fail-fast) and positive ms.
    {
        const p = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--tp-reconnect-ms", "0" }, 1).ok;
        try std.testing.expectEqual(@as(?u32, 0), p.tp_reconnect_ms_flag);
    }
    {
        var p = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--tp-reconnect-ms", "7500" }, 1).ok;
        try std.testing.expectEqual(@as(?u32, 7500), p.tp_reconnect_ms_flag);
        try std.testing.expect(tryValidateAndFinalize(a, io, &p, .{ .in_process = false, .has_run_model_dir = false, .use_default_models_root = false }) == .ok);
        try std.testing.expectEqual(@as(u32, 7500), runtime_state.resolvedTpReconnectMs());
    }

    // Invalid values refused.
    for ([_][]const u8{ "-1", "abc", "" }) |bad| {
        const r = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--tp-reconnect-ms", bad }, 1);
        try std.testing.expect(r == .refused);
        try std.testing.expectEqual(ParseDiagnostic.Kind.bad_value, r.refused.kind);
    }
    {
        const r = tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--tp-reconnect-ms" }, 1);
        try std.testing.expect(r == .refused);
        try std.testing.expectEqual(ParseDiagnostic.Kind.missing_value, r.refused.kind);
    }
}

test "FlagOverride latches conflicts and LaunchArgs.visionMode resolves all legal combinations" {
    const t = std.testing;
    var f: FlagOverride(bool) = .unset;
    try t.expectEqual(@as(?bool, null), try f.resolve());
    f.apply(true);
    f.apply(true); // idempotent repeat
    try t.expectEqual(@as(?bool, true), try f.resolve());
    f.apply(false); // opposite latches conflict
    if (f.resolve()) |_| return error.TestUnexpectedResult else |err| try t.expectEqual(error.Conflict, err);
    try t.expectEqual(@as(?bool, null), f.toOptional());
    f.apply(true); // conflict stays latched
    if (f.resolve()) |_| return error.TestUnexpectedResult else |err| try t.expectEqual(error.Conflict, err);

    var args: LaunchArgs = .{};
    try t.expectEqual(@as(?VisionCliMode, null), args.visionMode());
    try t.expectEqualStrings("default", args.visionBootLabel());
    args.vision_override.apply(true);
    try t.expectEqual(@as(?VisionCliMode, .resident), args.visionMode());
    try t.expectEqualStrings("--vision", args.visionBootLabel());
    args.vision_dynamic_override.apply(true);
    try t.expectEqual(@as(?VisionCliMode, .dynamic), args.visionMode());

    var off: LaunchArgs = .{};
    off.vision_override.apply(false);
    try t.expectEqual(@as(?VisionCliMode, .off), off.visionMode());
    try t.expect(off.visionDisabled());
    try t.expectEqualStrings("--no-vision", off.visionBootLabel());
}
