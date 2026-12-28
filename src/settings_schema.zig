//! Single comptime schema for Sushi settings and shared CLI flags (MLX-free, host tier).
//!
//! Drives:
//! - `model_settings.zig` (`model_keys`, `server_keys`, `removed_model_keys`, defaults, value normalizers/parsers)
//! - `settings_api.zig` (`reachesLoad`, `reachesSsdTier`, `KeySpec` rendering, override field reflection)
//! - `cli_flags.zig` (shared CLI value parsers, `removedFlagRefusal`)
//! - `memory_bill.zig` (shared CLI flag table, value-taking lookup, pure flag parser — zero duplicated parser)
//! - `help.zig` (`memory_bill_usage` option lines and CLI flag coverage guard)
const std = @import("std");
const setting_source = @import("setting_source.zig");
const kv_quant = @import("kv_quant_config.zig");
const sched_policy = @import("sched_policy.zig");
const loop_spec = @import("loop_spec.zig");
const flag_value = @import("flag_value.zig");
const prefix_policy = @import("prefix_policy.zig");
const script_ban = @import("text_chat.zig").script_ban;
const kv_offload_types = @import("kv_offload/types.zig");
const expert_cache_bias = @import("expert_cache_bias.zig");

// ── Shared Defaults & Bounds ──

/// What a load picks for a key with no flag and no file value; the load sites and the settings API read these.
pub const default_mtp = true;
pub const default_preserve_thinking = true;
pub const default_max_request_mb: u32 = 128;
pub const max_request_mb_limit: u32 = 1024;
/// Parallel connections per large file for `sushi pull` and WebUI Downloads (`server.download_connections`).
pub const default_download_connections: u8 = 2;
pub const min_download_connections: u8 = 1;
pub const max_download_connections: u8 = 16;
/// The safety margin under the GPU memory limit, in GiB: `--wired-margin-gib` and `server.wired_margin_gib` share it.
/// Defaults to `0` (auto: leave other apps' measured GPU floor + 512 MiB slack unplanned under a declared wired limit).
pub const default_wired_margin_gib: u32 = 0;
pub const default_static_wired_margin_gib: u32 = default_wired_margin_gib;
pub const wired_margin_gib_min: u32 = 0;
pub const wired_margin_gib_max: u32 = 32;
/// The most `--expert-cache-bias` / `expert_cache_bias` takes, as unified dimensionless log-weight tolerance `delta in [0, 2.0]`.
pub const expert_cache_bias_max: f32 = expert_cache_bias.expert_cache_bias_max;

/// Cross-model `--expert-cache-bias` preset names (`auto` adapts the target mean strictly inside `[verylow, high]`).
pub const cache_bias_choices = expert_cache_bias.cache_bias_choices;

/// Normalizes string spellings for `expert_cache_bias`.
pub fn normalizeCacheBiasChoice(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string => |s| if (expert_cache_bias.CacheBiasPreset.parse(s)) |p| p.wireName() else null,
        else => null,
    };
}

/// String preset names for `ssd_prefetch` (`auto` adapts the prefetch credit from live claim outcomes).
pub const ssd_prefetch_choices = [_][]const u8{"auto"};

/// Normalizes string spellings for `ssd_prefetch`.
pub fn normalizeSsdPrefetchChoice(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string => |s| if (std.mem.eql(u8, s, "auto")) "auto" else null,
        else => null,
    };
}
/// The six prefill chunk widths a model's two bounds take, as the settings page offers them.
pub const chunk_choices = [_][]const u8{ "512", "1024", "2048", "4096", "8192", "16384" };
/// The LoopCD-Hidden reference pass choices.
pub const loop_cd_ref_choices = [_][]const u8{ "prev", "first" };

/// MCP Board defaults & bounds (`server.board.*` in `model-settings.json`).
pub const default_board_enabled = false;
pub const default_board_compact_pct: u8 = 90;
pub const board_compact_pct_min: u8 = 50;
pub const board_compact_pct_max: u8 = 98;
pub const default_board_max_turns: u16 = 96;
pub const board_max_turns_min: u16 = 1;
pub const board_max_turns_max: u16 = 256;
pub const board_thinking_watchdog_max: usize = 524288;
pub const board_access_choices = [_][]const u8{ "read_only", "full_access" };
pub const default_board_access: []const u8 = "read_only";
pub const max_fast_model_id_bytes: usize = flag_value.MAX_FAST_MODEL_BYTES;

/// Default worker filesystem/tool access mode for MCP Board spawns.
pub const BoardAccess = enum(u8) {
    read_only = 0,
    full_access = 1,

    pub fn parse(raw: []const u8) ?BoardAccess {
        if (std.mem.eql(u8, raw, "read_only")) return .read_only;
        if (std.mem.eql(u8, raw, "full_access")) return .full_access;
        return null;
    }

    pub fn wireName(self: BoardAccess) []const u8 {
        return @tagName(self);
    }
};

pub fn isValidFastModelId(s: []const u8) bool {
    return flag_value.parseFastModel(s) != null;
}

pub fn isValidBoardCompactPct(v: i64) bool {
    return v == 0 or (v >= board_compact_pct_min and v <= board_compact_pct_max);
}

pub fn parseBoardCompactPctJson(v: std.json.Value) ?u8 {
    return switch (v) {
        .integer => |i| if (isValidBoardCompactPct(i)) std.math.cast(u8, i) else null,
        else => null,
    };
}

pub fn parseBoardMaxTurnsJson(v: std.json.Value) ?u16 {
    return switch (v) {
        .integer => |i| if (i >= board_max_turns_min and i <= board_max_turns_max) std.math.cast(u16, i) else null,
        else => null,
    };
}

pub fn parseBoardThinkingWatchdogJson(v: std.json.Value) ?usize {
    return switch (v) {
        .integer => |i| if (i <= board_thinking_watchdog_max) std.math.cast(usize, i) else null,
        else => null,
    };
}

pub fn parseBoardAccessJson(v: std.json.Value) ?BoardAccess {
    return switch (v) {
        .string => |s| BoardAccess.parse(s),
        else => null,
    };
}

pub fn parseFastModelJson(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string => |s| flag_value.parseFastModel(s),
        else => null,
    };
}

pub const WorkspaceRootError = error{
    Empty,
    InvalidCharacters,
    PathTraversal,
    NotAbsolute,
    HomeNotSet,
    PathTooLong,
};

fn trimTrailingSlash(p: []const u8) []const u8 {
    var s = p;
    while (s.len > 1 and s[s.len - 1] == '/') s = s[0 .. s.len - 1];
    return s;
}

fn hasControlBytes(s: []const u8) bool {
    for (s) |c| {
        if (c < 0x20 or c == 0x7f) return true;
    }
    return false;
}

fn hasParentTraversal(s: []const u8) bool {
    var it = std.mem.tokenizeScalar(u8, s, '/');
    while (it.next()) |comp| {
        if (std.mem.eql(u8, comp, "..")) return true;
    }
    return false;
}

/// Validates raw `server.board.workspace_root` syntax before `~/` expansion:
/// non-empty, <= `std.fs.max_path_bytes`, no NUL or ASCII control bytes, no `..` traversal
/// components, and either an absolute path (`/…`) or a home-relative path (`~` / `~/…`).
pub fn checkWorkspaceRootSyntax(raw: []const u8) WorkspaceRootError!void {
    if (raw.len == 0) return error.Empty;
    if (raw.len > std.fs.max_path_bytes) return error.PathTooLong;
    if (!std.unicode.utf8ValidateSlice(raw) or hasControlBytes(raw)) return error.InvalidCharacters;
    const check_slice: []const u8 = if (std.fs.path.isAbsolute(raw))
        raw
    else if (std.mem.eql(u8, raw, "~"))
        ""
    else if (std.mem.startsWith(u8, raw, "~/"))
        raw[2..]
    else
        return error.NotAbsolute;
    if (hasParentTraversal(check_slice)) return error.PathTraversal;
}

pub fn isValidWorkspaceRootSyntax(raw: []const u8) bool {
    checkWorkspaceRootSyntax(raw) catch return false;
    return true;
}

/// Validates raw absolute directory setting syntax (`kv_offload_dir`, `models_dir`):
/// non-empty, <= `std.fs.max_path_bytes`, absolute, valid UTF-8, no NUL or ASCII control bytes,
/// and no `..` parent-traversal components.
pub fn isValidAbsoluteDirSyntax(raw: []const u8) bool {
    if (raw.len == 0 or raw.len > std.fs.max_path_bytes) return false;
    if (!std.fs.path.isAbsolute(raw)) return false;
    if (!std.unicode.utf8ValidateSlice(raw) or hasControlBytes(raw)) return false;
    if (hasParentTraversal(raw)) return false;
    return true;
}

pub fn parseWorkspaceRootJson(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string => |s| if (isValidWorkspaceRootSyntax(s)) s else null,
        else => null,
    };
}

/// Resolves the built-in default MCP Board workspace directory (`<home>/.sushi/workspace`) for `home`.
/// Returns `""` if `home` is unset, empty, non-absolute, or malformed (never falls back to `/` or `$HOME`).
pub fn defaultWorkspaceRootForHome(buf: []u8, home: ?[]const u8) []const u8 {
    const h = home orelse return "";
    if (h.len == 0 or !std.fs.path.isAbsolute(h) or !std.unicode.utf8ValidateSlice(h) or hasControlBytes(h) or hasParentTraversal(h)) return "";
    const trimmed = trimTrailingSlash(h);
    if (std.mem.eql(u8, trimmed, "/")) return std.fmt.bufPrint(buf, "/.sushi/workspace", .{}) catch "";
    return std.fmt.bufPrint(buf, "{s}/.sushi/workspace", .{trimmed}) catch "";
}

/// Validates `raw` and expands leading `~` / `~/...` against `home`, writing the normalized
/// absolute path (trailing slashes trimmed except `"/"`) into `buf`.
pub fn expandWorkspaceRoot(buf: []u8, raw: []const u8, home: ?[]const u8) WorkspaceRootError![]const u8 {
    try checkWorkspaceRootSyntax(raw);
    if (std.fs.path.isAbsolute(raw)) {
        const clean = trimTrailingSlash(raw);
        if (clean.len > buf.len or clean.len > std.fs.max_path_bytes) return error.PathTooLong;
        @memcpy(buf[0..clean.len], clean);
        return buf[0..clean.len];
    }
    const h = home orelse return error.HomeNotSet;
    if (h.len == 0 or !std.fs.path.isAbsolute(h)) return error.HomeNotSet;
    if (!std.unicode.utf8ValidateSlice(h) or hasControlBytes(h)) return error.InvalidCharacters;
    if (hasParentTraversal(h)) return error.PathTraversal;
    const h_clean = trimTrailingSlash(h);
    const suffix = if (raw.len > 2) std.mem.trimStart(u8, raw[2..], "/") else "";
    const out = if (suffix.len == 0)
        std.fmt.bufPrint(buf, "{s}", .{h_clean}) catch return error.PathTooLong
    else if (std.mem.eql(u8, h_clean, "/"))
        std.fmt.bufPrint(buf, "/{s}", .{suffix}) catch return error.PathTooLong
    else
        std.fmt.bufPrint(buf, "{s}/{s}", .{ h_clean, suffix }) catch return error.PathTooLong;
    const clean = trimTrailingSlash(out);
    if (clean.len > std.fs.max_path_bytes) return error.PathTooLong;
    return clean;
}

// ── Unified Setting Key Schema ──

/// One editable per-model or server-wide setting key, with validation bounds, load-reach metadata,
/// and canonical CLI flag bindings.
pub const KeySpec = struct {
    name: []const u8,
    kind: enum { int, bool, number, choice, string },
    min: f64 = 0,
    max: f64 = 0,
    /// When true, `min` itself is excluded: valid values are `(min, max]` (e.g. `top_p`).
    min_exclusive: bool = false,
    max_decimals: ?u8 = null,
    choices: []const []const u8 = &.{},
    /// For a `.choice` key that also accepts a bounded JSON number in `[min, max]` (e.g. `expert_cache_bias`).
    allow_number: bool = false,
    /// For a `.choice` key that also accepts a bounded JSON integer in `[min, max]` (e.g. `ssd_prefetch`).
    allow_int: bool = false,
    /// Maps every spelling the loader reads to its choice name; null = not a value.
    normalize: ?*const fn (std.json.Value) ?[]const u8 = null,
    /// Whether changing this key alters what a model load or its preflight reads (clears stored load failures).
    reaches_load: bool = false,
    /// Whether changing this key sizes an SSD tier (re-arms a declined SSD tier).
    reaches_ssd_tier: bool = false,
    /// Positive / value-taking launch CLI flag that overrides this key (null when none).
    cli_flag: ?[]const u8 = null,
    /// Negative toggle CLI flag that overrides this key (null when none).
    cli_neg_flag: ?[]const u8 = null,
    /// Struct field name on `Override` / `Server` when different from `name` (empty = same as `name`).
    field_name: []const u8 = "",

    pub fn structField(comptime self: KeySpec) []const u8 {
        return if (self.field_name.len > 0) self.field_name else self.name;
    }
};

// ── Shared Fixed-Point, JSON, and Choice Parsers ──

/// Strict 1-decimal-digit ASCII parser into exact tenths within `[min_tenths, max_tenths]`.
/// Rejects trailing dot (`45.`), leading dot (`.5`), signs, underscores, >1 decimal digit, or out-of-range.
pub fn parseTenthsText(s: []const u8, min_tenths: u32, max_tenths: u32) ?u32 {
    if (s.len == 0) return null;
    const max_whole: u64 = @intCast(max_tenths / 10);
    const dot = std.mem.indexOfScalar(u8, s, '.');
    const whole_slice: []const u8 = if (dot) |d| blk: {
        if (d == 0 or d + 2 != s.len) return null;
        break :blk s[0..d];
    } else s;
    var whole: u64 = 0;
    for (whole_slice) |c| {
        if (c < '0' or c > '9') return null;
        whole = whole * 10 + (c - '0');
        if (whole > max_whole) return null;
    }
    var frac: u64 = 0;
    if (dot) |d| {
        const fc = s[d + 1];
        if (fc < '0' or fc > '9') return null;
        frac = fc - '0';
    }
    const tenths = whole * 10 + frac;
    if (tenths < min_tenths or tenths > max_tenths) return null;
    return @intCast(tenths);
}

/// Parse a JSON number with at most 1 decimal digit into exact tenths within `[min_tenths, max_tenths]`;
/// returns null on invalid type, out-of-range, or > 1 decimal digit.
pub fn parseTenthsJson(v: std.json.Value, min_tenths: u32, max_tenths: u32) ?u32 {
    const max_whole: i64 = @intCast(max_tenths / 10);
    return switch (v) {
        .integer => |i| blk: {
            if (i < 0 or i > max_whole) break :blk null;
            const tenths: u64 = @intCast(i * 10);
            if (tenths < min_tenths or tenths > max_tenths) break :blk null;
            break :blk @intCast(tenths);
        },
        .float => |f| blk: {
            const min_f: f64 = @as(f64, @floatFromInt(min_tenths)) / 10.0 - 0.05;
            const max_f: f64 = @as(f64, @floatFromInt(max_tenths)) / 10.0 + 0.05;
            if (!std.math.isFinite(f) or f < min_f or f > max_f) break :blk null;
            const scaled = f * 10.0;
            const rounded = @round(scaled);
            if (@abs(scaled - rounded) > 1e-6) break :blk null;
            const tenths: i64 = @intFromFloat(rounded);
            if (tenths < @as(i64, min_tenths) or tenths > @as(i64, max_tenths)) break :blk null;
            break :blk @intCast(tenths);
        },
        .number_string => |s| parseTenthsText(s, min_tenths, max_tenths),
        else => null,
    };
}

/// Parse a non-negative JSON number with at most `decimals` fractional digits (`1..6`) into exact
/// fixed-point units within `[min_scaled, max_scaled]`; returns null on invalid type, out-of-range,
/// or more than `decimals` fractional digits.
pub fn parseScaledDecimalJson(v: std.json.Value, min_scaled: u64, max_scaled: u64, decimals: u8) ?u64 {
    if (decimals == 0 or decimals > 6) return null;
    const scale: u64 = std.math.powi(u64, 10, decimals) catch return null;
    const scale_f: f64 = @floatFromInt(scale);
    switch (v) {
        .integer => |i| {
            const u = std.math.cast(u64, i) orelse return null;
            const scaled = std.math.mul(u64, u, scale) catch return null;
            if (scaled < min_scaled or scaled > max_scaled) return null;
            return scaled;
        },
        .float => |f| {
            if (!std.math.isFinite(f) or f < 0) return null;
            const scaled = f * scale_f;
            if (!std.math.isFinite(scaled)) return null;
            const rounded = @round(scaled);
            if (@abs(scaled - rounded) > 1e-9) return null;
            if (rounded < @as(f64, @floatFromInt(min_scaled)) or rounded > @as(f64, @floatFromInt(max_scaled))) return null;
            const u: u64 = @intFromFloat(rounded);
            if (u < min_scaled or u > max_scaled) return null;
            return u;
        },
        .number_string => |s| {
            if (s.len == 0) return null;
            const dot = std.mem.indexOfScalar(u8, s, '.');
            const whole_slice: []const u8 = if (dot) |d| blk: {
                if (d == 0 or d + 1 >= s.len or s.len - (d + 1) > decimals) return null;
                break :blk s[0..d];
            } else s;
            const max_whole: u64 = max_scaled / scale;
            var whole: u64 = 0;
            for (whole_slice) |c| {
                if (c < '0' or c > '9') return null;
                whole = whole * 10 + (c - '0');
                if (whole > max_whole) return null;
            }
            var frac: u64 = 0;
            if (dot) |d| {
                const frac_slice = s[d + 1 ..];
                var mult: u64 = scale / 10;
                for (frac_slice) |fc| {
                    if (fc < '0' or fc > '9') return null;
                    frac += @as(u64, fc - '0') * mult;
                    mult /= 10;
                }
            }
            const scaled = whole * scale + frac;
            if (scaled < min_scaled or scaled > max_scaled) return null;
            return scaled;
        },
        else => return null,
    }
}

/// Parse a JSON number for `memory_budget_gb` into exact tenths of GiB (`1..5120`, i.e. `0.1..512.0` GiB).
pub fn parseMemoryBudgetJsonTenths(v: std.json.Value) ?u32 {
    return parseTenthsJson(v, 1, 5120);
}

/// Parse a JSON number for `weight_budget_gb` into exact tenths of GiB (`1..5120`, i.e. `0.1..512.0` GiB).
pub fn parseWeightBudgetJsonTenths(v: std.json.Value) ?u32 {
    return parseTenthsJson(v, 1, 5120);
}

/// Parse a JSON number for `prefix_cache_mem_gb` into exact tenths of GiB (`0..5120`, i.e. `0` or `0.1..512.0` GiB).
pub fn parsePrefixCacheMemJsonTenths(v: std.json.Value) ?u32 {
    return parseTenthsJson(v, 0, 5120);
}

/// `--kv-offload` / `server.kv_offload` choices (default `off`; `on` lets D97 size the slab pool).
pub const kv_offload_mode_choices = [_][]const u8{ "off", "on" };

pub fn parseKvOffloadMode(s: []const u8) ?kv_offload_types.Mode {
    return std.meta.stringToEnum(kv_offload_types.Mode, s);
}

/// `--kv-offload-dir <path>`: syntactic check only (absolute, bounded, valid UTF-8, no control bytes or `..`);
/// an unusable directory is refused at load as `KvOffloadDirInvalid`.
pub fn isValidKvOffloadDirCli(s: []const u8) bool {
    return isValidAbsoluteDirSyntax(s) and s.len < std.fs.max_path_bytes;
}

/// Parse a JSON number for `loop_exit_cos` (`0.95..1.0` with at most 3 decimal digits) into exact f64.
pub fn parseExitCosJson(v: std.json.Value) ?f64 {
    const scaled = parseScaledDecimalJson(v, 950, 1000, loop_spec.exit_cos_max_decimals) orelse return null;
    return @as(f64, @floatFromInt(scaled)) / 1000.0;
}

/// Represent tenths of GiB as a JSON number value (`46` for 460, `45.5` for 455).
pub fn tenthsJsonValue(tenths: u32) std.json.Value {
    if (tenths % 10 == 0) return .{ .integer = @intCast(tenths / 10) };
    return .{ .float = @as(f64, @floatFromInt(tenths)) / 10.0 };
}

pub fn kvQuantChoice(v: std.json.Value) ?[]const u8 {
    return (kv_quant.KVQuantConfig.fromJsonValue(v) orelse return null).wireName();
}

pub fn yarnChoice(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .integer => |i| if (i == 1) "1" else if (i == 2) "2" else if (i == 4) "4" else null,
        .string => |t| if (std.mem.eql(u8, t, "1") or std.mem.eql(u8, t, "off") or std.mem.eql(u8, t, "native"))
            "1"
        else if (std.mem.eql(u8, t, "2") or std.mem.eql(u8, t, "4"))
            t
        else
            null,
        else => null,
    };
}

fn engramChoice(v: std.json.Value) ?[]const u8 {
    if (v != .string) return null;
    const rows = @import("flag_value.zig").EngramRows.parse(v.string) orelse return null;
    return if (rows == .auto) null else @tagName(rows);
}

pub fn chunkChoice(v: std.json.Value) ?[]const u8 {
    var text_buf: [16]u8 = undefined;
    const text: []const u8 = switch (v) {
        .integer => |i| if (i > 0) std.fmt.bufPrint(&text_buf, "{d}", .{i}) catch return null else return null,
        .string => |t| t,
        else => return null,
    };
    for (chunk_choices) |c| if (std.mem.eql(u8, c, text)) return c;
    return null;
}

// ── Single Comptime Schema Tables ──

pub const model_keys = [_]KeySpec{
    .{ .name = "ctx_size", .kind = .int, .min = 1, .max = std.math.maxInt(u32), .reaches_load = true, .cli_flag = "--ctx-size" },
    .{ .name = "kv_quant", .kind = .choice, .choices = &.{ "off", "4", "6", "8" }, .normalize = kvQuantChoice, .reaches_load = true, .cli_flag = "--kv-quant" },
    .{ .name = "mtp", .kind = .bool, .reaches_load = true, .cli_flag = "--mtp", .cli_neg_flag = "--no-mtp" },
    .{ .name = "memory_budget_gb", .kind = .number, .min = 0.1, .max = 512, .max_decimals = 1, .reaches_load = true, .reaches_ssd_tier = true, .cli_flag = "--memory-budget-gb" },
    .{ .name = "weight_budget_gb", .kind = .number, .min = 0.1, .max = 512, .max_decimals = 1, .reaches_load = true, .reaches_ssd_tier = true, .cli_flag = "--weight-budget-gb" },
    .{ .name = "ssd_budget_gb", .kind = .int, .min = 1, .max = 512, .reaches_load = true, .reaches_ssd_tier = true, .cli_flag = "--ssd-budget-gb" },
    .{ .name = "engram_cache_rows", .kind = .choice, .choices = &.{ "off", "256K", "512K", "1M", "2M", "4M", "8M", "16M" }, .normalize = engramChoice, .reaches_load = true, .cli_flag = "--engram-cache-rows" },
    .{ .name = "engram_resident_scales", .kind = .bool, .reaches_load = true, .cli_flag = "--engram-resident-scales" },
    .{ .name = "ssd_prefetch", .kind = .choice, .choices = &ssd_prefetch_choices, .min = 0, .max = 100, .allow_int = true, .normalize = normalizeSsdPrefetchChoice, .reaches_load = true, .cli_flag = "--ssd-prefetch" },
    .{ .name = "preserve_thinking", .kind = .bool, .reaches_load = false, .cli_flag = "--preserve-thinking" },
    .{ .name = "vision", .kind = .bool, .reaches_load = true, .cli_flag = "--vision", .cli_neg_flag = "--no-vision" },
    .{ .name = "vision_dynamic", .kind = .bool, .reaches_load = true, .cli_flag = "--vision-dynamic", .cli_neg_flag = "--no-vision-dynamic" },
    .{ .name = "max_tokens", .kind = .int, .min = 1, .max = std.math.maxInt(u32), .reaches_load = false, .cli_flag = "--max-tokens" },
    .{ .name = "temperature", .kind = .number, .min = 0, .max = 2, .reaches_load = false, .cli_flag = "--temp" },
    .{ .name = "top_p", .kind = .number, .min = 0, .max = 1, .min_exclusive = true, .reaches_load = false, .cli_flag = "--top-p" },
    .{ .name = "top_k", .kind = .int, .min = 0, .max = 1000, .reaches_load = false, .cli_flag = "--top-k" },
    .{ .name = "yarn_factor", .kind = .choice, .choices = &.{ "1", "2", "4" }, .normalize = yarnChoice, .reaches_load = true },
    .{ .name = "expert_cache_bias", .kind = .choice, .choices = &cache_bias_choices, .min = 0, .max = expert_cache_bias_max, .allow_number = true, .normalize = normalizeCacheBiasChoice, .reaches_load = true, .cli_flag = "--expert-cache-bias" },
    .{ .name = "prefill_chunk_max", .kind = .choice, .choices = &chunk_choices, .normalize = chunkChoice, .reaches_load = true, .cli_flag = "--prefill-chunk-max" },
    .{ .name = "prefill_chunk_min", .kind = .choice, .choices = &chunk_choices, .normalize = chunkChoice, .reaches_load = true, .cli_flag = "--prefill-chunk-min" },
    .{ .name = "max_concurrent", .kind = .int, .min = 1, .max = sched_policy.MAX_BATCH_GROUP, .reaches_load = true, .cli_flag = "--max-concurrent" },
    .{ .name = "max_kv_tokens", .kind = .int, .min = 0, .max = std.math.maxInt(u32), .reaches_load = true },
    .{ .name = "prefix_cache_disk_gb", .kind = .int, .min = 0, .max = 1 << 20, .reaches_load = true, .reaches_ssd_tier = true, .cli_flag = "--prefix-cache-disk" },
    .{ .name = "prefix_cache_mem_gb", .kind = .number, .min = 0, .max = 512, .max_decimals = 1, .reaches_load = true, .cli_flag = "--prefix-cache-mem", .field_name = "prefix_cache_mem_tenths" },
    .{ .name = "loop", .kind = .bool, .reaches_load = true, .cli_flag = "--loop", .cli_neg_flag = "--no-loop" },
    .{ .name = "loop_depth", .kind = .int, .min = 1, .max = loop_spec.max_depth, .reaches_load = true, .cli_flag = "--loop-depth" },
    .{ .name = "loop_cd_omega", .kind = .number, .min = 0, .max = loop_spec.max_cd_omega, .reaches_load = true, .cli_flag = "--loopcd-omega" },
    .{ .name = "loop_cd_ref", .kind = .choice, .choices = &loop_cd_ref_choices, .reaches_load = true, .cli_flag = "--loopcd-ref" },
    .{ .name = "loop_exit_cos", .kind = .number, .min = loop_spec.min_exit_cos, .max = loop_spec.max_exit_cos, .max_decimals = loop_spec.exit_cos_max_decimals, .reaches_load = true, .cli_flag = "--loop-exit-cos" },
};

/// Server-wide keys, under the file's `"server"` object (a model's key is its absolute path, so the two never meet).
pub const server_keys = [_]KeySpec{
    .{ .name = "models_dir", .kind = .choice, .reaches_load = true, .cli_flag = "--model-dir" },
    .{ .name = "prefix_cache_disk_gb", .kind = .int, .min = 0, .max = 1 << 20, .reaches_load = true, .reaches_ssd_tier = true, .cli_flag = "--prefix-cache-disk" },
    .{ .name = "prefix_cache_mem_gb", .kind = .number, .min = 0, .max = 512, .max_decimals = 1, .reaches_load = true, .cli_flag = "--prefix-cache-mem", .field_name = "prefix_cache_mem_tenths" },
    .{ .name = "update_check", .kind = .bool, .reaches_load = false, .cli_neg_flag = "--no-update-check" },
    .{ .name = "pack_update_check", .kind = .bool, .reaches_load = false, .cli_neg_flag = "--no-update-check" },
    .{ .name = "skip_mem_preflight", .kind = .bool, .reaches_load = true, .cli_flag = "--skip-mem-preflight" },
    .{ .name = "port", .kind = .int, .min = 1, .max = 65535, .reaches_load = false, .cli_flag = "--port" },
    .{ .name = "mcp_port", .kind = .int, .min = 0, .max = 65535, .reaches_load = false, .cli_flag = "--mcp-port" },
    .{ .name = "max_request_mb", .kind = .int, .min = 1, .max = max_request_mb_limit, .reaches_load = false },
    .{ .name = "wired_margin_gib", .kind = .int, .min = wired_margin_gib_min, .max = wired_margin_gib_max, .reaches_load = true, .cli_flag = "--wired-margin-gib" },
    .{ .name = "continue_after_thought", .kind = .bool, .reaches_load = false, .cli_neg_flag = "--no-continue-after-thought" },
    .{ .name = "max_concurrent", .kind = .int, .min = 1, .max = sched_policy.MAX_BATCH_GROUP, .reaches_load = true, .cli_flag = "--max-concurrent" },
    .{ .name = "hf_cache", .kind = .bool, .reaches_load = false, .cli_flag = "--hf-cache" },
    .{ .name = "ban_script", .kind = .choice, .choices = &script_ban.Script.choices, .reaches_load = true, .cli_flag = "--ban-script" },
    .{ .name = "kv_offload", .kind = .choice, .choices = &kv_offload_mode_choices, .reaches_load = true, .cli_flag = "--kv-offload" },
    .{ .name = "kv_offload_dir", .kind = .choice, .reaches_load = true, .cli_flag = "--kv-offload-dir" },
    .{ .name = "download_connections", .kind = .int, .min = min_download_connections, .max = max_download_connections, .reaches_load = false },
};

/// MCP Board keys, nested under the file's `"server"."board"` object.
pub const board_keys = [_]KeySpec{
    .{ .name = "enabled", .kind = .bool, .reaches_load = false },
    .{ .name = "fast_model", .kind = .string, .reaches_load = false, .cli_flag = "--fast-model" },
    .{ .name = "workspace_root", .kind = .choice, .reaches_load = false, .cli_flag = "--mcp-root" },
    .{ .name = "default_compact_pct", .kind = .int, .min = 0, .max = board_compact_pct_max, .reaches_load = false },
    .{ .name = "thinking_watchdog_chars", .kind = .int, .min = 0, .max = board_thinking_watchdog_max, .reaches_load = false },
    .{ .name = "default_max_turns", .kind = .int, .min = board_max_turns_min, .max = board_max_turns_max, .reaches_load = false },
    .{ .name = "default_access", .kind = .choice, .choices = &board_access_choices, .reaches_load = false },
};

pub fn findKey(specs: []const KeySpec, name: []const u8) ?KeySpec {
    for (specs) |k| if (std.mem.eql(u8, k.name, name)) return k;
    return null;
}

pub fn findByStructField(comptime specs: []const KeySpec, comptime field_name: []const u8) ?KeySpec {
    @setEvalBranchQuota(20_000);
    for (specs) |k| if (std.mem.eql(u8, k.structField(), field_name)) return k;
    return null;
}

pub fn modelKeyIndex(comptime name: []const u8) usize {
    return comptime for (model_keys, 0..) |k, i| {
        if (std.mem.eql(u8, k.name, name)) break i;
    } else @compileError("no model setting named " ++ name);
}

/// Whether saving `key` changes what a load or its preflight reads, so a model that failed to load deserves another try.
pub fn reachesLoad(key: []const u8) bool {
    for (model_keys) |k| if (k.reaches_load and std.mem.eql(u8, k.name, key)) return true;
    for (server_keys) |k| if (k.reaches_load and std.mem.eql(u8, k.name, key)) return true;
    return false;
}

/// A saved key that sizes an SSD tier: the SSD prefix cache's size, or the expert-streaming memory/SSD budget.
pub fn reachesSsdTier(key: []const u8) bool {
    for (model_keys) |k| if (k.reaches_ssd_tier and std.mem.eql(u8, k.name, key)) return true;
    for (server_keys) |k| if (k.reaches_ssd_tier and std.mem.eql(u8, k.name, key)) return true;
    return false;
}

pub fn isLoopKey(key: []const u8) bool {
    return std.mem.eql(u8, key, "loop") or std.mem.eql(u8, key, "loop_depth") or
        std.mem.eql(u8, key, "loop_cd_omega") or std.mem.eql(u8, key, "loop_cd_ref") or
        std.mem.eql(u8, key, "loop_exit_cos");
}

pub fn isChunkBound(key: []const u8) bool {
    return std.mem.eql(u8, key, "prefill_chunk_max") or std.mem.eql(u8, key, "prefill_chunk_min");
}

/// Per-model keys a release removed. A file written before keeps loading; each one it still holds is named once.
pub const RemovedKey = struct { name: []const u8, why: []const u8 };

pub const removed_model_keys = [_]RemovedKey{
    .{ .name = "mtp_acceptance", .why = "MTP accepts drafts by the exact rule only" },
    .{ .name = "mtp_greedy_tail", .why = "MTP accepts drafts by the exact rule only" },
    .{ .name = "prefix_cache_entries", .why = "the hot cache keeps as many finished conversations as the model's max_concurrent; set max_concurrent, and max_kv_tokens to bound its memory" },
    .{ .name = "think_penalty", .why = "bound a thought with reasoning_effort or reasoning_budget_tokens" },
    .{ .name = "logit_bias_file", .why = "sushi applies no vocabulary biases" },
    .{ .name = "ds41_cooler", .why = "Sushi 2.0 serves models exclusively on Sushi Cooler (MLX serving engine removed)" },
    .{ .name = "qwen_cooler", .why = "Sushi 2.0 serves models exclusively on Sushi Cooler (MLX serving engine removed)" },
};

/// Why `key` is no longer a setting; null when it never was one or still is.
pub fn removedWhy(key: []const u8) ?[]const u8 {
    for (removed_model_keys) |r| if (std.mem.eql(u8, r.name, key)) return r.why;
    return null;
}

/// Launch flags a release removed, matched in both `--flag` and `--flag=...` form.
pub const RemovedFlag = struct { flag: []const u8, refusal: []const u8 };

pub const removed_cli_flags = [_]RemovedFlag{
    .{
        .flag = "--prefix-cache-entries",
        .refusal = "--prefix-cache-entries is removed: a model's RAM prefix cache keeps as many finished conversations as its max_concurrent; set max_concurrent (--max-concurrent), and --prefix-cache-mem or the model's max_kv_tokens to bound its memory",
    },
    .{
        .flag = "--prefill-chunk",
        .refusal = "--prefill-chunk is removed: use --prefill-chunk-max <n> and --prefill-chunk-min <n> (" ++ setting_source.static_chunk_rungs_text ++ ")",
    },
    .{
        .flag = "--drafter",
        .refusal = "--drafter is removed: DFlash2 sidecar drafters were retired in Sushi 2.0; native MTP and DSpark drafters are controlled with --mtp / --no-mtp",
    },
    .{
        .flag = "--drafter-min-depth",
        .refusal = "--drafter-min-depth is removed: DFlash2 sidecar drafters were retired in Sushi 2.0; use --mtp-min-depth <n> for native MTP / DSpark",
    },
    .{
        .flag = "--drafter-max-depth",
        .refusal = "--drafter-max-depth is removed: DFlash2 sidecar drafters were retired in Sushi 2.0; use --mtp-max-depth <n> for native MTP / DSpark",
    },
    .{
        .flag = "--no-drafter",
        .refusal = "--no-drafter is removed: DFlash2 sidecar drafters were retired in Sushi 2.0; use --no-mtp to disable native MTP / DSpark",
    },
    .{
        .flag = "--glm-mlx-engine",
        .refusal = "--glm-mlx-engine is removed: GLM-5.3-Flash was retired in Sushi 2.0",
    },
    .{
        .flag = "--qwen-mlx-engine",
        .refusal = "--qwen-mlx-engine is removed: Sushi 2.0 serves models exclusively on Sushi Cooler (MLX serving engine removed)",
    },
    .{
        .flag = "--ds41-mlx-engine",
        .refusal = "--ds41-mlx-engine is removed: Sushi 2.0 serves models exclusively on Sushi Cooler (MLX serving engine removed)",
    },
};

/// The line a removed launch flag refuses with, naming both replacements and their values; null for any other argument.
pub fn removedFlagRefusal(arg: []const u8) ?[]const u8 {
    for (removed_cli_flags) |r| {
        if (std.mem.eql(u8, arg, r.flag)) return r.refusal;
        if (arg.len > r.flag.len and std.mem.startsWith(u8, arg, r.flag) and arg[r.flag.len] == '=') return r.refusal;
    }
    return null;
}

// ── Pure Shared CLI Value Parsers ──

pub fn parseMemoryBudgetCli(raw: []const u8) ?u32 {
    return parseTenthsText(raw, 1, 5120);
}

pub fn parseWeightBudgetCli(raw: []const u8) ?u32 {
    return parseTenthsText(raw, 1, 5120);
}

pub fn parseSsdBudgetCli(raw: []const u8) ?u64 {
    const gb = flag_value.parseDigits(u64, raw) orelse return null;
    if (gb == 0 or gb > 512) return null;
    return std.math.mul(u64, gb, 1 << 30) catch null;
}

pub fn parseWiredMarginCli(raw: []const u8) ?u64 {
    const n = flag_value.parseDigits(u32, raw) orelse return null;
    if (n < wired_margin_gib_min or n > wired_margin_gib_max) return null;
    return @as(u64, n) << 30;
}

pub fn parseChunkRungCli(raw: []const u8) ?u32 {
    const n = flag_value.parseDigits(u32, raw) orelse return null;
    return if (setting_source.isStaticChunkRung(n)) n else null;
}

pub fn parseDropExpertCli(raw: []const u8) ?u16 {
    const n = flag_value.parseDigits(u16, raw) orelse return null;
    if (n == 0 or n % 8 != 0 or n >= 512) return null;
    return n;
}

pub fn parseLoopDepthCli(raw: []const u8) ?u32 {
    const n = flag_value.parseDigits(u32, raw) orelse return null;
    if (n < 1 or n > loop_spec.max_depth) return null;
    return n;
}

pub fn parseMcpPortCli(raw: []const u8) ?u16 {
    return flag_value.parseDigits(u16, raw);
}

pub const MaxConcurrentError = error{ Invalid, BelowMin, AboveMax };

pub fn parseMaxConcurrentCli(raw: []const u8) MaxConcurrentError!u32 {
    const n = flag_value.parseDigits(u32, raw) orelse return error.Invalid;
    if (n < 1) return error.BelowMin;
    if (n > sched_policy.MAX_BATCH_GROUP) return error.AboveMax;
    return n;
}

// ── Unified Memory-Bill / Shared Dry-Load CLI Flag Schema ──

/// Typed target for shared dry-load CLI flags parsed via `parseMemoryBillFlag`.
pub const BillFlagState = struct {
    ctx_size: u32 = 0,
    memory_budget_tenths: u32 = 0,
    weight_budget_tenths: u32 = 0,
    weight_from_legacy_ssd: bool = false,
    table_cache: flag_value.TableCacheFlags = .{},
    ssd_budget_bytes: u64 = 0,
    kv_quant_flag: ?kv_quant.KVQuantConfig = null,
    mtp_head_kv_quant: bool = false,
    vision_on: bool = false,
    vision_off: bool = false,
    vision_dynamic_on: bool = false,
    vision_dynamic_off: bool = false,
    vision_bf16: bool = false,
    mtp_on: bool = false,
    mtp_off: bool = false,
    prefill_chunk_max: ?u32 = null,
    prefill_chunk_min: ?u32 = null,
    max_concurrent: u32 = 1,
    prefix_cache_disk: ?prefix_policy.DiskCacheAsk = null,
    prefix_cache_mem: ?prefix_policy.RamCacheAsk = null,
    wired_margin_bytes: ?u64 = null,
    drop_expert: u16 = 0,
    loop: loop_spec.LoopSpec = .{},
    lora: @import("lora_spec.zig").LoraSpec = .{},
    kv_offload_mode: kv_offload_types.Mode = .off,
    kv_offload_dir: ?[]const u8 = null,
    plan_envelope_path: ?[]const u8 = null,
    json: bool = false,

    pub const Conflict = struct {
        flag: []const u8,
        detail: []const u8,
    };

    /// Validates mutually exclusive vision / dynamic-vision flag combinations.
    pub fn visionConflict(self: BillFlagState) ?Conflict {
        if (self.vision_on and self.vision_off) {
            return .{ .flag = "--vision / --no-vision", .detail = "pass one of --vision or --no-vision" };
        }
        if (self.vision_dynamic_on and self.vision_dynamic_off) {
            return .{ .flag = "--vision-dynamic / --no-vision-dynamic", .detail = "pass one of --vision-dynamic or --no-vision-dynamic" };
        }
        if (self.vision_off and self.vision_dynamic_on) {
            return .{ .flag = "--no-vision / --vision-dynamic", .detail = "--no-vision and --vision-dynamic conflict; pass one" };
        }
        return null;
    }

    /// Resolves `--vision-dynamic` / `--no-vision-dynamic` after checking conflicts with `--no-vision`.
    pub fn visionDynamicFlag(self: BillFlagState) error{FlagConflict}!?bool {
        if (self.vision_dynamic_on and self.vision_dynamic_off) return error.FlagConflict;
        if (self.vision_off and self.vision_dynamic_on) return error.FlagConflict;
        return if (self.vision_dynamic_on) true else if (self.vision_dynamic_off) false else null;
    }
};

pub const BillFlagError = struct {
    code: enum { missing_value, bad_value },
    flag: []const u8,
    detail: []const u8,
};

pub const BillFlagResult = union(enum) {
    consumed,
    err: BillFlagError,
};

pub const BillFlagSpec = struct {
    name: []const u8,
    takes_value: bool,
    missing_detail: []const u8 = "",
    bad_detail: []const u8 = "",
    /// Help synopsis column for `sushi memory-bill --help` (empty = paired or omitted from standalone line).
    help_synopsis: []const u8 = "",
    help_desc: []const u8 = "",
    apply: *const fn (state: *BillFlagState, value: []const u8) bool,
};

fn setKvOffloadMode(s: *BillFlagState, v: []const u8) bool {
    s.kv_offload_mode = parseKvOffloadMode(v) orelse return false;
    return true;
}

fn setKvOffloadDir(s: *BillFlagState, v: []const u8) bool {
    if (!isValidKvOffloadDirCli(v)) return false;
    s.kv_offload_dir = v;
    return true;
}

fn setLoraDir(s: *BillFlagState, v: []const u8) bool {
    s.lora.dir = @import("lora_spec.zig").parseDir(v) orelse return false;
    return true;
}

fn setJson(s: *BillFlagState, _: []const u8) bool {
    s.json = true;
    return true;
}
fn setVisionOn(s: *BillFlagState, _: []const u8) bool {
    s.vision_on = true;
    return true;
}
fn setVisionOff(s: *BillFlagState, _: []const u8) bool {
    s.vision_off = true;
    return true;
}
fn setVisionDynamicOn(s: *BillFlagState, _: []const u8) bool {
    s.vision_dynamic_on = true;
    return true;
}
fn setVisionDynamicOff(s: *BillFlagState, _: []const u8) bool {
    s.vision_dynamic_off = true;
    return true;
}
fn setVisionBf16(s: *BillFlagState, _: []const u8) bool {
    s.vision_bf16 = true;
    return true;
}
fn setMtpOn(s: *BillFlagState, _: []const u8) bool {
    s.mtp_on = true;
    return true;
}
fn setMtpOff(s: *BillFlagState, _: []const u8) bool {
    s.mtp_off = true;
    return true;
}
fn setMtpHeadKvQuant(s: *BillFlagState, _: []const u8) bool {
    s.mtp_head_kv_quant = true;
    return true;
}
fn setNoLoop(s: *BillFlagState, _: []const u8) bool {
    s.loop.no_loop = true;
    s.loop.enabled = false;
    s.loop.dir = null;
    return true;
}
fn setCtxSize(s: *BillFlagState, v: []const u8) bool {
    s.ctx_size = flag_value.parseDigits(u32, v) orelse return false;
    return true;
}
fn setMemoryBudget(s: *BillFlagState, v: []const u8) bool {
    s.memory_budget_tenths = parseMemoryBudgetCli(v) orelse return false;
    return true;
}
fn setWeightBudget(s: *BillFlagState, v: []const u8) bool {
    s.weight_budget_tenths = parseWeightBudgetCli(v) orelse return false;
    s.weight_from_legacy_ssd = false;
    return true;
}
fn setEngramRows(s: *BillFlagState, v: []const u8) bool {
    s.table_cache.rows = flag_value.EngramRows.parse(v) orelse return false;
    return true;
}
fn setEngramScales(s: *BillFlagState, v: []const u8) bool {
    s.table_cache.scales = flag_value.EngramScales.parse(v) orelse return false;
    return true;
}
fn setSsdBudget(s: *BillFlagState, v: []const u8) bool {
    s.ssd_budget_bytes = parseSsdBudgetCli(v) orelse return false;
    s.weight_from_legacy_ssd = true;
    return true;
}
fn setKvQuant(s: *BillFlagState, v: []const u8) bool {
    s.kv_quant_flag = kv_quant.KVQuantConfig.fromJsonValue(.{ .string = v }) orelse return false;
    return true;
}
fn setChunkMax(s: *BillFlagState, v: []const u8) bool {
    s.prefill_chunk_max = parseChunkRungCli(v) orelse return false;
    return true;
}
fn setChunkMin(s: *BillFlagState, v: []const u8) bool {
    s.prefill_chunk_min = parseChunkRungCli(v) orelse return false;
    return true;
}
fn setMaxConcurrent(s: *BillFlagState, v: []const u8) bool {
    s.max_concurrent = parseMaxConcurrentCli(v) catch return false;
    return true;
}
fn setPrefixCacheDisk(s: *BillFlagState, v: []const u8) bool {
    const bytes = prefix_policy.parseSizeArg(v) catch return false;
    s.prefix_cache_disk = .{ .mode = if (bytes == 0) .off else .cap, .bytes = bytes, .source = .flag };
    return true;
}
fn setPrefixCacheMem(s: *BillFlagState, v: []const u8) bool {
    const bytes = prefix_policy.parseSizeArg(v) catch return false;
    s.prefix_cache_mem = .{ .enabled = bytes > 0, .bytes = bytes, .source = .flag };
    return true;
}
fn setWiredMargin(s: *BillFlagState, v: []const u8) bool {
    s.wired_margin_bytes = parseWiredMarginCli(v) orelse return false;
    return true;
}
fn setDropExpert(s: *BillFlagState, v: []const u8) bool {
    s.drop_expert = parseDropExpertCli(v) orelse return false;
    return true;
}
fn setLoopDepth(s: *BillFlagState, v: []const u8) bool {
    s.loop.depth = parseLoopDepthCli(v) orelse return false;
    return true;
}
fn setPlanEnvelope(s: *BillFlagState, v: []const u8) bool {
    s.plan_envelope_path = v;
    return true;
}

/// Single comptime table of all non-arch flags accepted by `sushi memory-bill` (except `--loop`,
/// whose optional adapter directory depends on positional `<pack>` lookahead).
/// Drives `memoryBillTakesValue`, `parseMemoryBillFlag`, and `help.memory_bill_usage`.
pub const memory_bill_flags = [_]BillFlagSpec{
    .{
        .name = "--ctx-size",
        .takes_value = true,
        .missing_detail = "expected integer token count",
        .bad_detail = "expected non-negative integer",
        .help_synopsis = "--ctx-size <n>",
        .help_desc = "Requested context length in tokens (0 = auto)",
        .apply = setCtxSize,
    },
    .{
        .name = "--memory-budget-gb",
        .takes_value = true,
        .missing_detail = "expected 0.1..512.0",
        .bad_detail = "expected 0.1..512.0 with at most 1 decimal digit",
        .help_synopsis = "--memory-budget-gb <n>",
        .help_desc = "Total memory budget in GiB (0.1..512.0, 1 decimal)",
        .apply = setMemoryBudget,
    },
    .{
        .name = "--weight-budget-gb",
        .takes_value = true,
        .missing_detail = "expected 0.1..512.0",
        .bad_detail = "expected 0.1..512.0 with at most 1 decimal digit",
        .help_synopsis = "--weight-budget-gb <n>",
        .help_desc = "Weight + expert cache budget cap in GiB (0.1..512.0, 1 decimal)",
        .apply = setWeightBudget,
    },
    .{
        .name = "--engram-cache-rows",
        .takes_value = true,
        .missing_detail = "expected auto, off, 0, 256K, 512K, 1M, 2M, 4M, 8M or 16M",
        .bad_detail = "expected auto, off, 0, 256K, 512K, 1M, 2M, 4M, 8M or 16M",
        .help_synopsis = "--engram-cache-rows <rows>",
        .help_desc = "Engram rows per table (auto, off, 0, 256K, 512K, 1M, 2M, 4M, 8M, 16M). Auto uses 4M on >=256 GiB DeepSeek (1M below)",
        .apply = setEngramRows,
    },
    .{
        .name = "--engram-resident-scales",
        .takes_value = true,
        .missing_detail = "expected auto, on or off",
        .bad_detail = "expected auto, on or off",
        .help_synopsis = "--engram-resident-scales <mode>",
        .help_desc = "Keep Engram e8m0 scales in RAM (auto: RAM on >=256 GiB, SSD below; on, off)",
        .apply = setEngramScales,
    },
    .{
        .name = "--ssd-budget-gb",
        .takes_value = true,
        .missing_detail = "expected integer 1..512",
        .bad_detail = "expected integer in 1..512",
        .help_synopsis = "--ssd-budget-gb <n>",
        .help_desc = "Legacy weights-only SSD budget in GiB (1..512)",
        .apply = setSsdBudget,
    },
    .{
        .name = "--kv-quant",
        .takes_value = true,
        .missing_detail = "expected one of {16, 8, 6, 4, off}",
        .bad_detail = "expected one of {16, 8, 6, 4} (16 = BF16, also `off`)",
        .help_synopsis = "--kv-quant <spec>",
        .help_desc = "KV width: 16/off (BF16), 8, 6, or 4",
        .apply = setKvQuant,
    },
    .{
        .name = "--kv-offload",
        .takes_value = true,
        .missing_detail = "expected 'off' or 'on'",
        .bad_detail = "expected 'off' or 'on'",
        .help_synopsis = "--kv-offload <mode>",
        .help_desc = "[Experimental] SSD KV-cache offload: off (default) or on",
        .apply = setKvOffloadMode,
    },
    .{
        .name = "--kv-offload-dir",
        .takes_value = true,
        .missing_detail = "expected absolute directory path",
        .bad_detail = "expected a valid directory path",
        .help_synopsis = "--kv-offload-dir <dir>",
        .help_desc = "[Experimental] Directory for offloaded live .kvp pages",
        .apply = setKvOffloadDir,
    },
    .{
        .name = "--lora",
        .takes_value = true,
        .missing_detail = "expected LoRA adapter directory",
        .bad_detail = "expected non-empty LoRA adapter directory",
        .help_synopsis = "--lora <dir>",
        .help_desc = "Load non-recurrent LoRA adapter directory",
        .apply = setLoraDir,
    },
    .{
        .name = "--mtp-head-kv-quant",
        .takes_value = false,
        .help_synopsis = "--mtp-head-kv-quant",
        .help_desc = "Apply --kv-quant to the MTP head KV cache",
        .apply = setMtpHeadKvQuant,
    },
    .{
        .name = "--vision",
        .takes_value = false,
        .help_synopsis = "--vision / --no-vision",
        .help_desc = "Enable or disable the vision tower",
        .apply = setVisionOn,
    },
    .{ .name = "--no-vision", .takes_value = false, .apply = setVisionOff },
    .{
        .name = "--vision-dynamic",
        .takes_value = false,
        .help_synopsis = "--vision-dynamic / --no-vision-dynamic",
        .help_desc = "Attach vision tower on demand from disk (0 B at rest) or keep resident",
        .apply = setVisionDynamicOn,
    },
    .{ .name = "--no-vision-dynamic", .takes_value = false, .apply = setVisionDynamicOff },
    .{
        .name = "--vision-bf16",
        .takes_value = false,
        .help_synopsis = "--vision-bf16",
        .help_desc = "Keep vision tower weights in BF16",
        .apply = setVisionBf16,
    },
    .{
        .name = "--mtp",
        .takes_value = false,
        .help_synopsis = "--mtp / --no-mtp",
        .help_desc = "Enable or disable the speculative MTP/drafter head",
        .apply = setMtpOn,
    },
    .{ .name = "--no-mtp", .takes_value = false, .apply = setMtpOff },
    .{
        .name = "--prefill-chunk-max",
        .takes_value = true,
        .missing_detail = setting_source.static_chunk_rungs_text,
        .bad_detail = setting_source.static_chunk_rungs_text,
        .help_synopsis = "--prefill-chunk-max <n>",
        .help_desc = "Upper prefill chunk rung (512|1024|2048|4096|8192|16384)",
        .apply = setChunkMax,
    },
    .{
        .name = "--prefill-chunk-min",
        .takes_value = true,
        .missing_detail = setting_source.static_chunk_rungs_text,
        .bad_detail = setting_source.static_chunk_rungs_text,
        .help_synopsis = "--prefill-chunk-min <n>",
        .help_desc = "Lower prefill chunk rung (512|1024|2048|4096|8192|16384)",
        .apply = setChunkMin,
    },
    .{
        .name = "--max-concurrent",
        .takes_value = true,
        .missing_detail = "expected integer in 1..64",
        .bad_detail = "expected integer in 1..64",
        .help_synopsis = "--max-concurrent <n>",
        .help_desc = "Concurrent request slots to budget (1..64, default 1)",
        .apply = setMaxConcurrent,
    },
    .{
        .name = "--prefix-cache-disk",
        .takes_value = true,
        .missing_detail = "expected '<n>{KB,MB,GB}' or '0'/'off'",
        .bad_detail = "expected '<n>{KB,MB,GB}' or '0'/'off'",
        .help_synopsis = "--prefix-cache-disk <sz>",
        .help_desc = "SSD prefix cache cap (<n>{KB,MB,GB} or 0/off)",
        .apply = setPrefixCacheDisk,
    },
    .{
        .name = "--prefix-cache-mem",
        .takes_value = true,
        .missing_detail = "expected '<n>{KB,MB,GB}' or '0'/'off'",
        .bad_detail = "expected '<n>{KB,MB,GB}' or '0'/'off'",
        .help_synopsis = "--prefix-cache-mem <sz>",
        .help_desc = "RAM prefix cache budget (<n>{KB,MB,GB} or 0/off)",
        .apply = setPrefixCacheMem,
    },
    .{
        .name = "--wired-margin-gib",
        .takes_value = true,
        .missing_detail = "expected integer in 0..32",
        .bad_detail = "expected integer in 0..32",
        .help_synopsis = "--wired-margin-gib <n>",
        .help_desc = "Safety margin under iogpu.wired_limit_mb (default: 0 = auto, 0..32 GiB)",
        .apply = setWiredMargin,
    },
    .{
        .name = "--drop-expert",
        .takes_value = true,
        .missing_detail = "expected positive multiple of 8",
        .bad_detail = "expected positive multiple of 8",
        .help_synopsis = "--drop-expert <n>",
        .help_desc = "Drop n lowest-usage routed experts per layer (mult of 8)",
        .apply = setDropExpert,
    },
    .{ .name = "--no-loop", .takes_value = false, .apply = setNoLoop },
    .{
        .name = "--loop-depth",
        .takes_value = true,
        .missing_detail = "expected integer in 1..8",
        .bad_detail = "expected integer in 1..8",
        .apply = setLoopDepth,
    },
    .{
        .name = "--plan-envelope",
        .takes_value = true,
        .missing_detail = "expected path to .plan.bin",
        .bad_detail = "expected path to .plan.bin",
        .help_synopsis = "--plan-envelope <path>",
        .help_desc = "Read D97 arena envelope from an explicit .plan.bin file",
        .apply = setPlanEnvelope,
    },
    .{
        .name = "--json",
        .takes_value = false,
        .help_synopsis = "--json",
        .help_desc = "Emit machine-readable JSON instead of text",
        .apply = setJson,
    },
};

pub fn memoryBillTakesValue(arg: []const u8) bool {
    inline for (memory_bill_flags) |f| {
        if (f.takes_value and std.mem.eql(u8, arg, f.name)) return true;
    }
    return false;
}

/// Parses one non-arch `sushi memory-bill` flag at `args[i.*]` into `state`, advancing `i` past its value.
/// Returns null when `args[i.*]` is not in `memory_bill_flags`.
pub fn parseMemoryBillFlag(state: *BillFlagState, args: []const []const u8, i: *usize) ?BillFlagResult {
    const a = args[i.*];
    inline for (memory_bill_flags) |f| {
        if (std.mem.eql(u8, a, f.name)) {
            if (!f.takes_value) {
                _ = f.apply(state, "");
                return .consumed;
            }
            if (!flag_value.follows(args, i.*)) {
                return .{ .err = .{ .code = .missing_value, .flag = a, .detail = f.missing_detail } };
            }
            i.* += 1;
            if (!f.apply(state, args[i.*])) {
                return .{ .err = .{ .code = .bad_value, .flag = a, .detail = f.bad_detail } };
            }
            return .consumed;
        }
    }
    return null;
}

/// Comptime help block generator for `help.memory_bill_usage` from `memory_bill_flags`.
/// Inserts `arch_lines` right after `after_flag`.
pub fn comptimeMemoryBillOptionsHelp(comptime arch_lines: []const u8, comptime after_flag: []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(200_000);
        const col_width: usize = 26;
        var out: []const u8 = "";
        for (memory_bill_flags) |f| {
            if (f.help_synopsis.len > 0) {
                const pad_len = if (f.help_synopsis.len + 2 < col_width) col_width - (f.help_synopsis.len + 2) else 2;
                const spaces: [pad_len]u8 = @splat(' ');
                out = out ++ "  " ++ f.help_synopsis ++ &spaces ++ f.help_desc ++ "\n";
            }
            if (std.mem.eql(u8, f.name, after_flag)) {
                out = out ++ arch_lines;
            }
        }
        return out;
    }
}
