//! Value rules the launch-flag parser applies before anything loads. MLX-free, so a host test pins them.
const std = @import("std");
const expectError = @import("test_expect.zig").expectError;

pub const EngramRows = enum(u32) {
    auto = std.math.maxInt(u32),
    off = 0,
    @"256K" = 256 << 10,
    @"512K" = 512 << 10,
    @"2M" = 2 << 20,
    @"1M" = 1 << 20,
    @"4M" = 4 << 20,
    @"8M" = 8 << 20,
    @"16M" = 16 << 20,

    pub fn parse(text: []const u8) ?EngramRows {
        if (std.mem.eql(u8, text, "0")) return .off;
        return std.meta.stringToEnum(EngramRows, text);
    }

    pub fn value(self: EngramRows) ?u64 {
        return if (self == .auto) null else @backingInt(self);
    }
};

pub const EngramScales = enum {
    auto,
    on,
    off,

    pub fn parse(text: []const u8) ?EngramScales {
        if (std.mem.eql(u8, text, "1") or std.ascii.eqlIgnoreCase(text, "true")) return .on;
        if (std.mem.eql(u8, text, "0") or std.ascii.eqlIgnoreCase(text, "false")) return .off;
        return std.meta.stringToEnum(EngramScales, text);
    }

    pub fn value(self: EngramScales) ?bool {
        return if (self == .auto) null else self == .on;
    }
};

/// Explicit auto masks both the file and the legacy environment for that field.
pub const TableCacheFlags = struct {
    rows: ?EngramRows = null,
    scales: ?EngramScales = null,
};

/// True when the flag at `args[i]` is followed by its value: a flag never takes the next flag as its value.
pub fn follows(args: []const []const u8, i: usize) bool {
    return i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "--");
}

pub fn isHelp(arg: []const u8) bool {
    return parseLaunchFlag(arg) == .help;
}

/// Metadata for one shared CLI launch flag (`cli_flags.parseLaunchArgs` and `loop_spec`).
/// Arch-owned flags answer separately through `arch_flags.options`.
pub const LaunchFlagSpec = struct {
    name: []const u8,
    takes_value: bool,
    in_help: bool = true,
    short_alias: ?[]const u8 = null,
};

/// Single declarative source of truth for every shared launch flag parsed by `cli_flags.parseLaunchArgs`
/// (including `loop_spec` options). Adding a flag here wires `isLaunchValueFlag`, `parseLaunchFlag`,
/// `cli_flags`'s exhaustive dispatch switch, and `help.zig`'s comptime `--help` coverage check together.
pub const LaunchFlag = enum {
    version,
    guest_manifest,
    help,
    model,
    alias,
    port,
    mcp_port,
    mcp_root,
    mcp_legacy_tools,
    fast_model,
    host,
    serve,
    think,
    tool,
    edit,
    stream,
    prompt,
    max_tokens,
    temp,
    top_p,
    top_k,
    ctx_size,
    config_overrides,
    timeout,
    no_vision,
    vision,
    vision_bf16,
    no_prevent_sleep,
    skip_mem_preflight,
    no_continue_after_thought,
    no_tool_autocorrect,
    no_mtp_lookup,
    drafter,
    metrics,
    no_metrics,
    api_key,
    internal_key_file,
    cache_transfer_key_file,
    ablation_profiles_dir,
    ablation_key_file,
    adaptive_tp,
    api_key_strict,
    api_key_env,
    admin_key,
    admin_key_env,
    drafter_min_depth,
    drafter_max_depth,
    no_drafter,
    no_mtp,
    mtp,
    mtp_min_depth,
    mtp_max_depth,
    max_mtp_ctx,
    log_level,
    log_file,
    no_update_check,
    hf_cache,
    rank,
    world_size,
    tp_coord,
    ibv_devices,
    prefix_cache_mem,
    prefix_cache_disk,
    preserve_thinking,
    ssm_checkpoint_max,
    wired,
    wired_margin_gib,
    expert_pick_tolerance,
    expert_cache_bias,
    record_expert_usage,
    expert_usage_ranking,
    expert_usage_allround,
    prefill_decode_share,
    max_concurrent,
    model_dir,
    max_resident_models,
    max_resident_mem,
    gpu_warm_secs,
    idle_evict_secs,
    kv_quant,
    memory_budget_gb,
    weight_budget_gb,
    ssd_budget_gb,
    ssd_prefetch,
    engram_cache_rows,
    engram_resident_scales,
    loop,
    no_loop,
    loop_depth,
    loopcd_omega,
    loopcd_ref,
    loop_exit_cos,
    ban_script,
    kv_offload,
    kv_offload_dir,
};

pub fn launchFlagSpec(flag: LaunchFlag) LaunchFlagSpec {
    return switch (flag) {
        .version => .{ .name = "--version", .takes_value = false },
        // Hidden compat shim so 1.1-1.9.3 `sushi update` smoke tests pass against newer binaries.
        .guest_manifest => .{ .name = "--guest-manifest", .takes_value = false, .in_help = false },
        .help => .{ .name = "--help", .takes_value = false, .short_alias = "-h" },
        .model => .{ .name = "--model", .takes_value = true },
        .alias => .{ .name = "--alias", .takes_value = true },
        .port => .{ .name = "--port", .takes_value = true },
        .mcp_port => .{ .name = "--mcp-port", .takes_value = true },
        .mcp_root => .{ .name = "--mcp-root", .takes_value = true },
        .mcp_legacy_tools => .{ .name = "--mcp-legacy-tools", .takes_value = false },
        .fast_model => .{ .name = "--fast-model", .takes_value = true },
        .host => .{ .name = "--host", .takes_value = true },
        .serve => .{ .name = "--serve", .takes_value = false },
        .think => .{ .name = "--think", .takes_value = true },
        .tool => .{ .name = "--tool", .takes_value = true },
        .edit => .{ .name = "--edit", .takes_value = true },
        .stream => .{ .name = "--stream", .takes_value = false },
        .prompt => .{ .name = "--prompt", .takes_value = true, .short_alias = "-p" },
        .max_tokens => .{ .name = "--max-tokens", .takes_value = true },
        .temp => .{ .name = "--temp", .takes_value = true },
        .top_p => .{ .name = "--top-p", .takes_value = true },
        .top_k => .{ .name = "--top-k", .takes_value = true },
        .ctx_size => .{ .name = "--ctx-size", .takes_value = true },
        .config_overrides => .{ .name = "--config-overrides", .takes_value = true },
        .timeout => .{ .name = "--timeout", .takes_value = true },
        .no_vision => .{ .name = "--no-vision", .takes_value = false },
        .vision => .{ .name = "--vision", .takes_value = false },
        .vision_bf16 => .{ .name = "--vision-bf16", .takes_value = false },
        .no_prevent_sleep => .{ .name = "--no-prevent-sleep", .takes_value = false },
        .skip_mem_preflight => .{ .name = "--skip-mem-preflight", .takes_value = false },
        .no_continue_after_thought => .{ .name = "--no-continue-after-thought", .takes_value = false },
        .no_tool_autocorrect => .{ .name = "--no-tool-autocorrect", .takes_value = false },
        .no_mtp_lookup => .{ .name = "--no-mtp-lookup", .takes_value = false },
        .drafter => .{ .name = "--drafter", .takes_value = true },
        .metrics => .{ .name = "--metrics", .takes_value = false },
        .no_metrics => .{ .name = "--no-metrics", .takes_value = false },
        .api_key => .{ .name = "--api-key", .takes_value = true },
        .internal_key_file => .{ .name = "--internal-key-file", .takes_value = true },
        .cache_transfer_key_file => .{ .name = "--cache-transfer-key-file", .takes_value = true },
        .ablation_profiles_dir => .{ .name = "--ablation-profiles-dir", .takes_value = true },
        .ablation_key_file => .{ .name = "--ablation-key-file", .takes_value = true },
        .adaptive_tp => .{ .name = "--adaptive-tp", .takes_value = false },
        .api_key_strict => .{ .name = "--api-key-strict", .takes_value = false },
        .api_key_env => .{ .name = "--api-key-env", .takes_value = true },
        .admin_key => .{ .name = "--admin-key", .takes_value = true },
        .admin_key_env => .{ .name = "--admin-key-env", .takes_value = true },
        .drafter_min_depth => .{ .name = "--drafter-min-depth", .takes_value = true },
        .drafter_max_depth => .{ .name = "--drafter-max-depth", .takes_value = true },
        .no_drafter => .{ .name = "--no-drafter", .takes_value = false },
        .no_mtp => .{ .name = "--no-mtp", .takes_value = false },
        .mtp => .{ .name = "--mtp", .takes_value = false },
        .mtp_min_depth => .{ .name = "--mtp-min-depth", .takes_value = true },
        .mtp_max_depth => .{ .name = "--mtp-max-depth", .takes_value = true },
        .max_mtp_ctx => .{ .name = "--max-mtp-ctx", .takes_value = true },
        .log_level => .{ .name = "--log-level", .takes_value = true },
        .log_file => .{ .name = "--log-file", .takes_value = true },
        .no_update_check => .{ .name = "--no-update-check", .takes_value = false },
        .hf_cache => .{ .name = "--hf-cache", .takes_value = false },
        .rank => .{ .name = "--rank", .takes_value = true },
        .world_size => .{ .name = "--world-size", .takes_value = true },
        .tp_coord => .{ .name = "--tp-coord", .takes_value = true },
        .ibv_devices => .{ .name = "--ibv-devices", .takes_value = true },
        .prefix_cache_mem => .{ .name = "--prefix-cache-mem", .takes_value = true },
        .prefix_cache_disk => .{ .name = "--prefix-cache-disk", .takes_value = true },
        .preserve_thinking => .{ .name = "--preserve-thinking", .takes_value = true },
        .ssm_checkpoint_max => .{ .name = "--ssm-checkpoint-max", .takes_value = true },
        .wired => .{ .name = "--wired", .takes_value = true },
        .wired_margin_gib => .{ .name = "--wired-margin-gib", .takes_value = true },
        .expert_pick_tolerance => .{ .name = "--expert-pick-tolerance", .takes_value = true },
        .expert_cache_bias => .{ .name = "--expert-cache-bias", .takes_value = true },
        .record_expert_usage => .{ .name = "--record-expert-usage", .takes_value = true },
        .expert_usage_ranking => .{ .name = "--expert-usage-ranking", .takes_value = true },
        .expert_usage_allround => .{ .name = "--expert-usage-allround", .takes_value = true },
        .prefill_decode_share => .{ .name = "--prefill-decode-share", .takes_value = true },
        .max_concurrent => .{ .name = "--max-concurrent", .takes_value = true },
        .model_dir => .{ .name = "--model-dir", .takes_value = true },
        .max_resident_models => .{ .name = "--max-resident-models", .takes_value = true },
        .max_resident_mem => .{ .name = "--max-resident-mem", .takes_value = true },
        .gpu_warm_secs => .{ .name = "--gpu-warm-secs", .takes_value = true },
        .idle_evict_secs => .{ .name = "--idle-evict-secs", .takes_value = true },
        .kv_quant => .{ .name = "--kv-quant", .takes_value = true },
        .memory_budget_gb => .{ .name = "--memory-budget-gb", .takes_value = true },
        .weight_budget_gb => .{ .name = "--weight-budget-gb", .takes_value = true },
        .ssd_budget_gb => .{ .name = "--ssd-budget-gb", .takes_value = true },
        .engram_cache_rows => .{ .name = "--engram-cache-rows", .takes_value = true },
        .engram_resident_scales => .{ .name = "--engram-resident-scales", .takes_value = true },
        .ssd_prefetch => .{ .name = "--ssd-prefetch", .takes_value = true },
        // `--loop` takes an optional directory or `off`; bare `--loop` is valid.
        .loop => .{ .name = "--loop", .takes_value = false },
        .no_loop => .{ .name = "--no-loop", .takes_value = false },
        .loop_depth => .{ .name = "--loop-depth", .takes_value = true },
        .loopcd_omega => .{ .name = "--loopcd-omega", .takes_value = true },
        .loopcd_ref => .{ .name = "--loopcd-ref", .takes_value = true },
        .loop_exit_cos => .{ .name = "--loop-exit-cos", .takes_value = true },
        .ban_script => .{ .name = "--ban-script", .takes_value = true },
        .kv_offload => .{ .name = "--kv-offload", .takes_value = true },
        .kv_offload_dir => .{ .name = "--kv-offload-dir", .takes_value = true },
    };
}

const launch_flag_map = blk: {
    @setEvalBranchQuota(100_000);
    const tags = std.meta.tags(LaunchFlag);
    var count: usize = 0;
    for (tags) |tag| {
        count += 1;
        if (launchFlagSpec(tag).short_alias != null) count += 1;
    }
    var entries: [count]struct { []const u8, LaunchFlag } = undefined;
    var idx: usize = 0;
    for (tags) |tag| {
        const spec = launchFlagSpec(tag);
        entries[idx] = .{ spec.name, tag };
        idx += 1;
        if (spec.short_alias) |alias| {
            entries[idx] = .{ alias, tag };
            idx += 1;
        }
    }
    break :blk std.StaticStringMap(LaunchFlag).initComptime(entries);
};

comptime {
    @setEvalBranchQuota(200_000);
    const tags = std.meta.tags(LaunchFlag);
    for (tags, 0..) |tag, i| {
        const spec = launchFlagSpec(tag);
        if (!std.mem.startsWith(u8, spec.name, "--")) {
            @compileError("LaunchFlag '" ++ @tagName(tag) ++ "' name must start with '--': " ++ spec.name);
        }
        if (launch_flag_map.get(spec.name) != tag) {
            @compileError("LaunchFlag '" ++ @tagName(tag) ++ "' failed map lookup for " ++ spec.name);
        }
        if (spec.short_alias) |alias| {
            if (!std.mem.startsWith(u8, alias, "-")) {
                @compileError("LaunchFlag '" ++ @tagName(tag) ++ "' short_alias must start with '-': " ++ alias);
            }
            if (launch_flag_map.get(alias) != tag) {
                @compileError("LaunchFlag '" ++ @tagName(tag) ++ "' failed map lookup for " ++ alias);
            }
        }
        for (tags[i + 1 ..]) |other| {
            const os = launchFlagSpec(other);
            if (std.mem.eql(u8, spec.name, os.name)) {
                @compileError("duplicate LaunchFlag name: " ++ spec.name);
            }
            if (spec.short_alias) |a| {
                if (std.mem.eql(u8, a, os.name)) @compileError("LaunchFlag alias collides with name: " ++ a);
                if (os.short_alias) |b| if (std.mem.eql(u8, a, b)) @compileError("duplicate LaunchFlag alias: " ++ a);
            }
            if (os.short_alias) |b| {
                if (std.mem.eql(u8, spec.name, b)) @compileError("LaunchFlag name collides with alias: " ++ b);
            }
        }
    }
}

pub fn parseLaunchFlag(arg: []const u8) ?LaunchFlag {
    return launch_flag_map.get(arg);
}

pub fn isLaunchValueFlag(arg: []const u8) bool {
    const flag = parseLaunchFlag(arg) orelse return false;
    return launchFlagSpec(flag).takes_value;
}

/// A whole number written in plain decimal digits: `std.fmt.parseInt` also takes a leading `+` and `_`
/// separators (`+80`, `8_0`), which no flag documents; signed `T` takes one leading `-`. Null on
/// anything else or on overflow.
pub fn parseDigits(comptime T: type, text: []const u8) ?T {
    const digits = if (@typeInfo(T).int.signedness == .signed and std.mem.startsWith(u8, text, "-")) text[1..] else text;
    if (digits.len == 0) return null;
    for (digits) |c| if (!std.ascii.isDigit(c)) return null;
    return std.fmt.parseInt(T, text, 10) catch null;
}

/// A TCP port a server can bind: 1..65535.
pub fn parsePort(text: []const u8) ?u16 {
    const n = parseDigits(u16, text) orelse return null;
    return if (n == 0) null else n;
}

/// A sampling temperature: finite, from 0 to 2 (matching request_fields).
pub fn parseTemperature(text: []const u8) ?f32 {
    const v = std.fmt.parseFloat(f32, text) catch return null;
    return if (std.math.isFinite(v) and v >= 0 and v <= 2) v else null;
}

/// A top-p mass: above 0, at most 1.
pub fn parseTopP(text: []const u8) ?f32 {
    const v = std.fmt.parseFloat(f32, text) catch return null;
    return if (std.math.isFinite(v) and v > 0 and v <= 1) v else null;
}

/// A top-k cap: whole number from 0 to 1000 (0 = off, matching request_fields).
pub fn parseTopK(text: []const u8) ?u32 {
    const n = parseDigits(u32, text) orelse return null;
    return if (n <= 1000) n else null;
}

/// Maximum byte length of a `--fast-model` / `server.board.fast_model` model identifier.
pub const MAX_FAST_MODEL_BYTES: usize = 256;

/// Maximum byte length of an `--alias` served model identifier (matches `metrics.Session.model_buf`).
pub const MAX_ALIAS_BYTES: usize = 256;

pub const AliasError = error{
    Empty,
    TooLong,
    InvalidChar,
    InvalidPath,
    Reserved,
};

/// Human-readable diagnostic phrase for an invalid `--alias <name>` value.
pub fn aliasErrorReason(err: AliasError) []const u8 {
    return switch (err) {
        error.Empty => "expected a non-empty model alias",
        error.TooLong => "model alias must be at most 256 bytes",
        error.InvalidChar => "model alias must use printable ASCII without whitespace, '\\', '?', '#', or '%'",
        error.InvalidPath => "model alias must not start with '/' or '~/', end with '/', or contain empty, '.', or '..' path segments",
        error.Reserved => "model alias collides with a reserved model name or /v1/models sub-route",
    };
}

/// Validates `--alias <name>` for safe routing across `/v1/models/{id}`, `/props`,
/// `/v1beta/models/{model}:{action}`, JSON `"model"` fields, and `X-Sushi-Model` headers.
/// Accepts plain names (`gpt-4o`, `claude-sonnet-4-5`), tag-colon names (`qwen3:32b`), and
/// org/repo names (`openai/gpt-4o`), while rejecting empty/whitespace-only values, spaces,
/// non-ASCII/control/DEL bytes (preventing RFC 9110 `X-Sushi-Model` obs-text and U+FFFD JSON
/// drift), URL/path pitfalls, and reserved `/v1/models/*` sub-routes or `"sushi"`.
pub fn parseModelAlias(text: []const u8) AliasError![]const u8 {
    if (std.mem.trim(u8, text, " \t\r\n").len == 0) return error.Empty;
    if (text.len > MAX_ALIAS_BYTES) return error.TooLong;
    for (text) |c| {
        if (c <= 0x20 or c >= 0x7f or c == '\\' or c == '?' or c == '#' or c == '%') {
            return error.InvalidChar;
        }
    }
    if (text[0] == '/' or text[text.len - 1] == '/' or std.mem.startsWith(u8, text, "~/")) {
        return error.InvalidPath;
    }
    var segs = std.mem.splitScalar(u8, text, '/');
    while (segs.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) {
            return error.InvalidPath;
        }
    }
    const reserved = [_][]const u8{
        "sushi",
        "load-preview",
        "rescan",
        "delete",
        "loop/download",
        "loop/check",
    };
    for (reserved) |r| {
        if (std.mem.eql(u8, text, r)) return error.Reserved;
    }
    return text;
}

/// A model ID for `--fast-model`: non-empty, <= 256 bytes, no leading/trailing spaces, no ASCII control bytes.
pub fn parseFastModel(text: []const u8) ?[]const u8 {
    if (text.len == 0 or text.len > MAX_FAST_MODEL_BYTES) return null;
    if (text[0] == ' ' or text[text.len - 1] == ' ') return null;
    for (text) |c| {
        if (c < 0x20 or c == 0x7f) return null;
    }
    return text;
}

test "flag value: a flag does not take the next flag as its value" {
    const t = std.testing;
    try t.expect(follows(&.{ "--api-key", "k" }, 0));
    try t.expect(follows(&.{ "--temp", "-1" }, 0));
    try t.expect(!follows(&.{ "--api-key", "--port", "18901" }, 0));
    try t.expect(!follows(&.{"--api-key"}, 0));
}

test "flag value: ports are 1..65535" {
    const t = std.testing;
    try t.expectEqual(@as(?u16, 18901), parsePort("18901"));
    try t.expectEqual(@as(?u16, 65535), parsePort("65535"));
    try t.expectEqual(@as(?u16, null), parsePort("0"));
    try t.expectEqual(@as(?u16, null), parsePort("70000"));
    try t.expectEqual(@as(?u16, null), parsePort("-1"));
    try t.expectEqual(@as(?u16, null), parsePort("http"));
    try t.expectEqual(@as(?u16, null), parsePort("+80"));
    try t.expectEqual(@as(?u16, null), parsePort("8_0"));
    try t.expectEqual(@as(?u16, null), parsePort(""));
}

test "flag value: whole numbers are plain digits, with no sign or underscore" {
    const t = std.testing;
    try t.expectEqual(@as(?u32, 80), parseDigits(u32, "80"));
    try t.expectEqual(@as(?u32, 8), parseDigits(u32, "08"));
    try t.expectEqual(@as(?u32, null), parseDigits(u32, "+80"));
    try t.expectEqual(@as(?u32, null), parseDigits(u32, "-0"));
    try t.expectEqual(@as(?u32, null), parseDigits(u32, "8_0"));
    try t.expectEqual(@as(?u32, null), parseDigits(u32, " 8"));
    try t.expectEqual(@as(?u32, null), parseDigits(u32, "99999999999"));
    try t.expectEqual(@as(?i32, -1), parseDigits(i32, "-1"));
    try t.expectEqual(@as(?i32, null), parseDigits(i32, "-"));
    try t.expectEqual(@as(?i32, null), parseDigits(i32, "+1"));
    try t.expectEqual(@as(?i32, null), parseDigits(i32, "-1_0"));
    try t.expectEqual(@as(?u32, null), parseTopK("+40"));
}

test "flag value: temperature is in [0, 2], top-p is in (0, 1], and top-k is in [0, 1000]" {
    const t = std.testing;
    try t.expectEqual(@as(?f32, 0), parseTemperature("0"));
    try t.expectEqual(@as(?f32, 1.5), parseTemperature("1.5"));
    try t.expectEqual(@as(?f32, 2.0), parseTemperature("2.0"));
    try t.expectEqual(@as(?f32, null), parseTemperature("2.01"));
    try t.expectEqual(@as(?f32, null), parseTemperature("3.0"));
    try t.expectEqual(@as(?f32, null), parseTemperature("-1"));
    try t.expectEqual(@as(?f32, null), parseTemperature("nan"));
    try t.expectEqual(@as(?f32, 1), parseTopP("1"));
    try t.expectEqual(@as(?f32, 0.9), parseTopP("0.9"));
    try t.expectEqual(@as(?f32, null), parseTopP("0"));
    try t.expectEqual(@as(?f32, null), parseTopP("2"));
    try t.expectEqual(@as(?u32, 0), parseTopK("0"));
    try t.expectEqual(@as(?u32, 40), parseTopK("40"));
    try t.expectEqual(@as(?u32, 1000), parseTopK("1000"));
    try t.expectEqual(@as(?u32, null), parseTopK("1001"));
    try t.expectEqual(@as(?u32, null), parseTopK("2000"));
    try t.expectEqual(@as(?u32, null), parseTopK("-1"));
}

test "flag value: LaunchFlag single source covers value flags, aliases, and key-file flags" {
    const t = std.testing;
    try t.expect(isLaunchValueFlag("--think"));
    try t.expect(isLaunchValueFlag("--wired"));
    try t.expect(isLaunchValueFlag("--weight-budget-gb"));
    try t.expect(isLaunchValueFlag("--loop-depth"));
    try t.expect(isLaunchValueFlag("--loop-exit-cos"));
    try t.expect(isLaunchValueFlag("--admin-key"));
    try t.expect(isLaunchValueFlag("--admin-key-env"));
    try t.expect(isLaunchValueFlag("--fast-model"));
    try t.expect(isLaunchValueFlag("--alias"));
    try t.expect(isLaunchValueFlag("--mcp-port"));
    try t.expect(isLaunchValueFlag("--mcp-root"));
    try t.expect(isLaunchValueFlag("--internal-key-file"));
    try t.expect(isLaunchValueFlag("--cache-transfer-key-file"));
    try t.expect(isLaunchValueFlag("--ablation-profiles-dir"));
    try t.expect(isLaunchValueFlag("--ablation-key-file"));
    try t.expect(isLaunchValueFlag("-p"));
    try t.expect(!isLaunchValueFlag("-h"));
    try t.expect(!isLaunchValueFlag("--loop"));
    try t.expect(!isLaunchValueFlag("--mcp-legacy-tools"));
    try t.expect(!isLaunchValueFlag("--no-such-flag"));
    try t.expect(isHelp("--help"));
    try t.expect(isHelp("-h"));
    try t.expect(!isHelp("--host"));
}

test "flag value: --guest-manifest is accepted as a hidden no-value compat flag" {
    const t = std.testing;
    const flag = parseLaunchFlag("--guest-manifest") orelse return error.TestUnexpectedResult;
    const spec = launchFlagSpec(flag);
    try t.expectEqualStrings("--guest-manifest", spec.name);
    try t.expect(!spec.takes_value);
    try t.expect(!spec.in_help);
    try t.expect(!isLaunchValueFlag("--guest-manifest"));
}

test "flag value: parseFastModel accepts valid model IDs and rejects empty, blank, overlong, or control bytes" {
    const t = std.testing;
    try t.expectEqualStrings("small-4bpw", parseFastModel("small-4bpw").?);
    try t.expectEqualStrings("org/small-model", parseFastModel("org/small-model").?);
    try t.expectEqual(@as(?[]const u8, null), parseFastModel(""));
    try t.expectEqual(@as(?[]const u8, null), parseFastModel("   "));
    try t.expectEqual(@as(?[]const u8, null), parseFastModel(" small-4bpw"));
    try t.expectEqual(@as(?[]const u8, null), parseFastModel("small-4bpw "));
    try t.expectEqual(@as(?[]const u8, null), parseFastModel("bad\nid"));
    try t.expectEqual(@as(?[]const u8, null), parseFastModel("bad\x00id"));
    var overlong: [MAX_FAST_MODEL_BYTES + 1]u8 = @splat('a');
    try t.expectEqual(@as(?[]const u8, null), parseFastModel(&overlong));
}

test "flag value: parseModelAlias accepts harness model IDs and rejects invalid/pitfall/reserved values" {
    const t = std.testing;
    for ([_][]const u8{
        "gpt-4o",
        "claude-sonnet-4-5-20250929",
        "gemini-2.5-pro",
        "openai/gpt-4o",
        "anthropic/claude-opus-4-6",
        "accounts/fireworks/models/deepseek-v3",
        "qwen3:32b",
        "my_model.v2",
    }) |ok| {
        try t.expectEqualStrings(ok, try parseModelAlias(ok));
    }

    var exact_max: [MAX_ALIAS_BYTES]u8 = @splat('a');
    try t.expectEqualStrings(&exact_max, try parseModelAlias(&exact_max));
    var overlong: [MAX_ALIAS_BYTES + 1]u8 = @splat('a');
    try expectError(error.TooLong, parseModelAlias(&overlong));

    for ([_][]const u8{ "", "   ", "\t\n" }) |empty| {
        try expectError(error.Empty, parseModelAlias(empty));
    }
    for ([_][]const u8{
        " gpt-4o",
        "gpt-4o ",
        "gpt 4o",
        "bad\nid",
        "bad\rid",
        "bad\x00id",
        "bad\x7fid",
        "bad\\id",
        "bad?id",
        "bad#id",
        "bad%2Fid",
        "caf\xc3\xa9",
        "bad\xff\xfeid",
    }) |bad_char| {
        try expectError(error.InvalidChar, parseModelAlias(bad_char));
    }
    for ([_][]const u8{
        "/gpt-4o",
        "gpt-4o/",
        "~/gpt-4o",
        "openai//gpt-4o",
        ".",
        "..",
        "./gpt-4o",
        "../gpt-4o",
        "openai/./gpt-4o",
        "openai/../gpt-4o",
        "openai/..",
    }) |bad_path| {
        try expectError(error.InvalidPath, parseModelAlias(bad_path));
    }
    for ([_][]const u8{
        "sushi",
        "load-preview",
        "rescan",
        "delete",
        "loop/download",
        "loop/check",
    }) |res| {
        try expectError(error.Reserved, parseModelAlias(res));
    }
    for ([_]AliasError{ error.Empty, error.TooLong, error.InvalidChar, error.InvalidPath, error.Reserved }) |e| {
        try t.expect(aliasErrorReason(e).len > 0);
    }
}

test "Engram launch value flags distinguish auto, explicit pins and invalid values" {
    const t = std.testing;
    try t.expect(isLaunchValueFlag("--engram-cache-rows"));
    try t.expect(isLaunchValueFlag("--engram-resident-scales"));
    try t.expect(EngramRows.parse("auto").?.value() == null);
    try t.expect(EngramScales.parse("auto").?.value() == null);
    for ([_][]const u8{ "on", "true", "1", "off", "false", "0" }, 0..) |v, i| {
        try t.expectEqual(i < 3, EngramScales.parse(v).?.value().?);
    }
    try t.expect(EngramRows.parse("32M") == null);
    try t.expect(EngramScales.parse("2") == null);
}
