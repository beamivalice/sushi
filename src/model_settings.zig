//! Per-model settings (`~/.sushi/model-settings.json`): context size, KV
//! quant, MTP and `preserve_thinking` that follow the MODEL, applied at every load construction
//! site. Keyed by the model's absolute path, or `org/name` for a Hugging Face cache snapshot.
//! The app edits the file; the server owns applying it. A malformed file is
//! logged and treated as empty: a settings typo must never stop a load.
const std = @import("std");
const io_util = @import("io_util.zig");
const kv_quant = @import("kv_quant_config.zig");
const log = @import("log.zig");
const default_port = @import("default_port.zig");
const effort = @import("effort.zig");
const setting_source = @import("setting_source.zig");
const settings_schema = @import("settings_schema.zig");
const sched_policy = @import("sched_policy.zig");
const loop_spec = @import("loop_spec.zig");
const script_ban = @import("text/script_ban.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const expectError = @import("test_expect.zig").expectError;

const Source = setting_source.Source;

/// `--preserve-thinking on|off`; null = not given. Read per render, where a
/// request's `chat_template_kwargs.preserve_thinking` outranks it.
pub var preserve_thinking_flag: ?bool = null;

/// What a load picks for a key with no flag and no file value; the load sites and the settings API read these.
pub const default_mtp = settings_schema.default_mtp;
pub const default_preserve_thinking = settings_schema.default_preserve_thinking;
pub const default_max_request_mb = settings_schema.default_max_request_mb;
pub const max_request_mb_limit = settings_schema.max_request_mb_limit;
pub const default_download_connections = settings_schema.default_download_connections;
pub const min_download_connections = settings_schema.min_download_connections;
pub const max_download_connections = settings_schema.max_download_connections;
pub const default_wired_margin_gib = settings_schema.default_wired_margin_gib;
pub const default_static_wired_margin_gib = settings_schema.default_static_wired_margin_gib;
pub const wired_margin_gib_min = settings_schema.wired_margin_gib_min;
pub const wired_margin_gib_max = settings_schema.wired_margin_gib_max;
pub const BoardAccess = settings_schema.BoardAccess;
pub const default_board_enabled = settings_schema.default_board_enabled;
pub const default_board_compact_pct = settings_schema.default_board_compact_pct;
pub const board_compact_pct_min = settings_schema.board_compact_pct_min;
pub const board_compact_pct_max = settings_schema.board_compact_pct_max;
pub const default_board_max_turns = settings_schema.default_board_max_turns;
pub const board_max_turns_min = settings_schema.board_max_turns_min;
pub const board_max_turns_max = settings_schema.board_max_turns_max;
pub const board_access_choices = settings_schema.board_access_choices;
pub const default_board_access = settings_schema.default_board_access;

/// Cross-model `--expert-cache-bias` preset names; each arch maps them to native router score units.
pub const CacheBiasPreset = enum {
    off,
    low,
    medium,
    high,
    max,
    /// Starts at `medium` and adapts the target mean from observed decode-width cache hit rates.
    auto,

    pub const choices = settings_schema.cache_bias_choices;

    pub fn parse(raw: []const u8) ?CacheBiasPreset {
        if (std.mem.eql(u8, raw, "off")) return .off;
        if (std.mem.eql(u8, raw, "low")) return .low;
        if (std.mem.eql(u8, raw, "medium")) return .medium;
        if (std.mem.eql(u8, raw, "high")) return .high;
        if (std.mem.eql(u8, raw, "max")) return .max;
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        return null;
    }

    pub fn wireName(self: CacheBiasPreset) []const u8 {
        return @tagName(self);
    }
};

/// Native router-unit penalties for each named cache-bias preset on one architecture.
pub const CacheBiasScale = struct {
    low: f32,
    medium: f32,
    high: f32,
    max: f32,

    pub fn resolve(self: CacheBiasScale, preset: CacheBiasPreset) f32 {
        return switch (preset) {
            .off => 0,
            .low => self.low,
            .medium => self.medium,
            .high => self.high,
            .max => self.max,
            // `auto` starts at the medium target and walks it from live outcomes.
            .auto => self.medium,
        };
    }
};

/// A user-configured `--expert-cache-bias` / `expert_cache_bias`: either a named cross-model preset
/// (`off|low|medium|high|max|auto`) or an explicit raw router penalty
/// (`0..2`, stored as f64 to avoid f32->f64 JSON drift).
pub const ExpertCacheBias = union(enum) {
    preset: CacheBiasPreset,
    raw: f64,

    pub const off: ExpertCacheBias = .{ .preset = .off };

    pub fn isActive(self: ExpertCacheBias) bool {
        return switch (self) {
            .preset => |p| p != .off,
            .raw => |r| r > 0,
        };
    }

    pub fn resolve(self: ExpertCacheBias, scale: ?CacheBiasScale) f32 {
        return switch (self) {
            .preset => |p| if (p == .off) 0 else if (scale) |s| s.resolve(p) else 0,
            .raw => |r| if (r > 0) @floatCast(r) else 0,
        };
    }

    pub fn parse(raw_str: []const u8) error{InvalidCacheBias}!ExpertCacheBias {
        if (CacheBiasPreset.parse(raw_str)) |p| return .{ .preset = p };
        const value = std.fmt.parseFloat(f64, raw_str) catch return error.InvalidCacheBias;
        if (!std.math.isFinite(value) or value < 0 or value > expert_cache_bias_max) return error.InvalidCacheBias;
        if (value == 0) return .off;
        return .{ .raw = value };
    }

    pub fn fromJsonValue(v: std.json.Value) ?ExpertCacheBias {
        return switch (v) {
            .string => |s| if (CacheBiasPreset.parse(s)) |p| .{ .preset = p } else null,
            .integer => |i| blk: {
                const f: f64 = @floatFromInt(i);
                if (f < 0 or f > expert_cache_bias_max) break :blk null;
                break :blk if (i == 0) .off else .{ .raw = f };
            },
            .float => |f| if (std.math.isFinite(f) and f >= 0 and f <= expert_cache_bias_max)
                (if (f == 0) .off else .{ .raw = f })
            else
                null,
            else => null,
        };
    }

    pub fn toJsonValue(self: ExpertCacheBias) std.json.Value {
        return switch (self) {
            .preset => |p| .{ .string = p.wireName() },
            .raw => |r| if (r <= 0)
                .{ .string = "off" }
            else if (@floor(r) == r and r <= expert_cache_bias_max)
                .{ .integer = @intFromFloat(r) }
            else
                .{ .float = r },
        };
    }

    pub fn formatLabel(self: ExpertCacheBias, buf: []u8) []const u8 {
        return switch (self) {
            .preset => |p| p.wireName(),
            .raw => |r| std.fmt.bufPrint(buf, "{d}", .{r}) catch "0",
        };
    }

    pub fn presetName(self: ExpertCacheBias) ?[]const u8 {
        return switch (self) {
            .preset => |p| p.wireName(),
            .raw => null,
        };
    }
};

/// `--expert-cache-bias <level|n>`; null = not given. It outranks a model's `expert_cache_bias`.
pub var expert_cache_bias_flag: ?ExpertCacheBias = null;
/// The most `--expert-cache-bias` / `expert_cache_bias` takes, in the router's own score units.
pub const expert_cache_bias_max = settings_schema.expert_cache_bias_max;

/// The manual context: `--ctx-size` > `ctx_size` > auto. 0 = auto, i.e. not given, on both sides.
pub fn contextPick(flag: u32, setting: u32) setting_source.Setting(u32) {
    return setting_source.resolve(u32, if (flag > 0) flag else null, if (setting > 0) setting else null, 0);
}

/// Whether a load arms the MTP head, and whether requests then default to it on any arch.
pub const MtpChoice = struct {
    on: bool,
    source: Source,

    pub fn resolve(flag: ?bool, setting: ?bool, default: bool) MtpChoice {
        const p = setting_source.resolve(bool, flag, setting, default);
        return .{ .on = p.value, .source = p.source };
    }

    /// The engine default arms the head but leaves the request default to the arch
    /// (`server.defaultEnableMtp`); an operator's `on` forces it for MoE targets too.
    pub fn forced(self: MtpChoice) bool {
        return self.on and self.source != .default;
    }

    pub fn label(self: MtpChoice) []const u8 {
        return if (self.on) "on" else "off";
    }

    pub fn sourceName(self: MtpChoice) []const u8 {
        return setting_source.sourceLabel(self.source, if (self.on) "--mtp" else "--no-mtp");
    }
};

/// `--vision` (true) / `--no-vision` (false); null = neither given.
pub var vision_flag: ?bool = null;

/// A `--x` / `--no-x` pair: null when neither was given, an error when both were.
pub fn onOffFlagFrom(on: bool, off: bool) error{FlagConflict}!?bool {
    if (on and off) return error.FlagConflict;
    return if (on) true else if (off) false else null;
}

/// Whether a load brings up the checkpoint's vision tower, when it has one.
pub const VisionChoice = struct {
    on: bool,
    source: Source,

    /// `default_on` is false for a streamed load, whose tower and encode reserve come out of the expert cache.
    pub fn resolve(flag: ?bool, setting: ?bool, default_on: bool) VisionChoice {
        const p = setting_source.resolve(bool, flag, setting, default_on);
        return .{ .on = p.value, .source = p.source };
    }

    pub fn sourceName(self: VisionChoice) []const u8 {
        return setting_source.sourceLabel(self.source, if (self.on) "--vision" else "--no-vision");
    }
};

/// Whether the arch decodes on Sushi Cooler: the launch flag that turns it off > the model's `ds41_cooler` > on.
pub const CoolerChoice = struct {
    on: bool,
    source: Source,

    pub fn resolve(flag_given: bool, setting: ?bool) CoolerChoice {
        const p = setting_source.resolve(bool, if (flag_given) false else null, setting, true);
        return .{ .on = p.value, .source = p.source };
    }

    /// `opt` is the arch's own opt-out (`arch/config.CoolerOptOut`).
    pub fn sourceName(self: CoolerChoice, comptime opt: anytype) []const u8 {
        return switch (self.source) {
            .flag => opt.flag,
            .model_settings => "model-settings.json " ++ opt.setting,
            .default => "default",
        };
    }
};

test "model_settings: a Hugging Face snapshot reads the section keyed by its repo id, at any revision; its own path's section first" {
    const t = std.testing;
    var s = try parse(t.allocator,
        \\{"org/name": {"ctx_size": 64}, "/hub/models--org--name/snapshots/rev3/": {"ctx_size": 128}, "org/na--me": {"ctx_size": 256}}
    );
    defer s.deinit();
    for ([_][]const u8{ "/hub/models--org--name/snapshots/rev1", "/hub/models--org--name/snapshots/rev2/" }) |snap| {
        try t.expectEqual(@as(?u32, 64), s.lookup(snap).ctx_size);
        try t.expect(modelObject(&s, snap) != null);
    }
    try t.expectEqual(@as(?u32, 128), s.lookup("/hub/models--org--name/snapshots/rev3").ctx_size);
    // The repo id splits at the first `--`: a name may hold one.
    try t.expectEqual(@as(?u32, 256), s.lookup("/hub/models--org--na--me/snapshots/r").ctx_size);
    // A folder that only looks like the id, or no valid snapshot of an absolute repo path, reads nothing.
    for ([_][]const u8{
        "/m/org/name",
        "/hub/models--org--name",
        "/hub/models--org--name/snapshots",
        "/hub/models--org--name/snapshots/.",
        "/hub/models--org--name/snapshots/..",
        "/hub/models--org--name/snapshots/rev1/sub",
        "models--org--name/snapshots/rev1",
        "/hub/models--other--name/snapshots/rev1",
        "/hub/models--org/snapshots/rev1",
        "/hub/models----name/snapshots/rev1",
        "/hub/models--org--/snapshots/rev1",
        "/hub/models--..--name/snapshots/rev1",
        "/hub/models--org--../snapshots/rev1",
        "/hub/models--.--name/snapshots/rev1",
        "/hub/models--org--./snapshots/rev1",
    }) |other| {
        try t.expect(s.lookup(other).isEmpty());
        try t.expect(modelObject(&s, other) == null);
    }
}

test "model_settings: writeEdits keys a Hugging Face snapshot's new section by its repo id, and edits the section it reads" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"/hub/models--old--pack/snapshots/a\":{\"ctx_size\":64}}" });

    // Clearing a key when no section exists creates no empty repo-id section.
    try writeEdits(t.allocator, io, path, "/hub/models--org--name/snapshots/rev1/", &.{.{ .key = "ctx_size", .value = null }});
    try writeEdits(t.allocator, io, path, "/hub/models--org--name/snapshots/rev1/", &.{.{ .key = "ctx_size", .value = .{ .integer = 128 } }});
    try writeEdits(t.allocator, io, path, "/hub/models--org--name/snapshots/rev2", &.{.{ .key = "mtp", .value = .{ .bool = false } }});
    try writeEdits(t.allocator, io, path, "/hub/models--old--pack/snapshots/a", &.{.{ .key = "ctx_size", .value = .{ .integer = 256 } }});
    {
        var s = load(t.allocator, io, path);
        defer s.deinit();
        const root = s.parsed.?.value.object;
        try t.expectEqual(@as(usize, 2), root.count());
        try t.expect(root.get("org/name") != null);
        const o = s.lookup("/hub/models--org--name/snapshots/rev9");
        try t.expectEqual(@as(?u32, 128), o.ctx_size);
        try t.expectEqual(@as(?bool, false), o.mtp);
        // A section the file already keys by the path is the one edited: one model never has two.
        try t.expectEqual(@as(?u32, 256), s.lookup("/hub/models--old--pack/snapshots/a").ctx_size);
        try t.expect(s.lookup("/hub/models--old--pack/snapshots/b").isEmpty());
    }
    // Clearing all keys from any revision removes the repo-id section cleanly.
    try writeEdits(t.allocator, io, path, "/hub/models--org--name/snapshots/rev9", &.{
        .{ .key = "ctx_size", .value = null },
        .{ .key = "mtp", .value = null },
    });
    var after = load(t.allocator, io, path);
    defer after.deinit();
    try t.expectEqual(@as(usize, 1), after.parsed.?.value.object.count());
    try t.expect(after.parsed.?.value.object.get("org/name") == null);
    try t.expect(after.lookup("/hub/models--org--name/snapshots/rev1").isEmpty());
}

test "model_settings: writeEdits edits a section whose key the hand-edited file spelled with a trailing slash" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"/m/a/\":{\"ctx_size\":64,\"mtp\":false}}" });

    try writeEdits(t.allocator, io, path, "/m/a", &.{.{ .key = "ctx_size", .value = .{ .integer = 128 } }});
    {
        var s = load(t.allocator, io, path);
        defer s.deinit();
        try t.expectEqual(@as(?u32, 128), s.lookup("/m/a").ctx_size);
        try t.expectEqual(@as(?bool, false), s.lookup("/m/a").mtp);
        try t.expectEqual(@as(usize, 1), s.parsed.?.value.object.count());
    }
    try writeEdits(t.allocator, io, path, "/m/a", &.{ .{ .key = "ctx_size", .value = null }, .{ .key = "mtp", .value = null } });
    var s = load(t.allocator, io, path);
    defer s.deinit();
    try t.expectEqual(@as(usize, 0), s.parsed.?.value.object.count());
}

test "model_settings: writeEdits writes through a symlinked settings file and leaves the link in place" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    try tmp.dir.createDirPath(io, "real");
    try tmp.dir.writeFile(io, .{ .sub_path = "real/settings.json", .data = "{}" });
    var target_buf: [600]u8 = undefined;
    const target = try std.fmt.bufPrintSentinel(&target_buf, "{s}/real/settings.json", .{dir}, 0);
    var link_buf: [600]u8 = undefined;
    const link = try std.fmt.bufPrintSentinel(&link_buf, "{s}/model-settings.json", .{dir}, 0);
    try t.expectEqual(@as(c_int, 0), std.c.symlink(target, link));

    try writeEdits(t.allocator, io, link, "/m/a", &.{.{ .key = "ctx_size", .value = .{ .integer = 128 } }});
    var target_settings = load(t.allocator, io, target);
    defer target_settings.deinit();
    try t.expectEqual(@as(?u32, 128), target_settings.lookup("/m/a").ctx_size);
    var link_target: [600]u8 = undefined;
    try t.expectEqualStrings(target, link_target[0..try tmp.dir.readLink(io, "model-settings.json", &link_target)]);
}

/// Log token for a manual context; 0 is auto.
pub fn contextLabel(buf: []u8, ctx: u32) []const u8 {
    if (ctx == 0) return "auto";
    return std.fmt.bufPrint(buf, "{d}", .{ctx}) catch "auto";
}

pub const Override = struct {
    ctx_size: ?u32 = null,
    kv_quant: ?kv_quant.KVQuantConfig = null,
    mtp: ?bool = null,
    /// Total RAM budget in tenths of GiB (`--memory-budget-gb`, e.g. 455 = 45.5 GiB).
    memory_budget_gb: ?u32 = null,
    /// Weight + expert cache budget cap in tenths of GiB (`--weight-budget-gb`, e.g. 455 = 45.5 GiB).
    weight_budget_gb: ?u32 = null,
    ssd_budget_gb: ?u32 = null,
    /// True when the file sets both `weight_budget_gb` and `ssd_budget_gb` on the same model.
    budget_conflict: bool = false,
    ssd_prefetch: ?u8 = null,
    engram_cache_rows: ?@import("flag_value.zig").EngramRows = null,
    engram_resident_scales: ?bool = null,
    preserve_thinking: ?bool = null,
    vision: ?bool = null,
    /// Decode on Sushi Cooler (true, the default) or on MLX (false): one key per arch that has the engine, each read
    /// only by its own arch (`arch_flags.coolerSettingOf`).
    ds41_cooler: ?bool = null,
    qwen_cooler: ?bool = null,
    /// The omitted-`max_tokens` budget.
    max_tokens: ?u32 = null,
    /// The omitted-`temperature` sampling default (`0` = greedy, stored as f64 to avoid f32->f64 JSON drift).
    temperature: ?f64 = null,
    /// The omitted-`top_p` sampling default (`(0, 1]`, stored as f64 to avoid f32->f64 JSON drift).
    top_p: ?f64 = null,
    /// The omitted-`top_k` sampling default (`0` = off).
    top_k: ?u32 = null,
    /// The YaRN factor the config is parsed with (`1` = native RoPE, `2` / `4` = YaRN); null = the config.json's own RoPE.
    yarn_factor: ?u8 = null,
    /// The cache-favoring pick (`--expert-cache-bias`), lossy; `off` / `0` = exact routing.
    expert_cache_bias: ?ExpertCacheBias = null,
    /// The rows a static-bill load's prefill chunk is chosen within (`--prefill-chunk-max` / `--prefill-chunk-min`).
    prefill_chunk_max: ?u32 = null,
    prefill_chunk_min: ?u32 = null,
    /// How many requests of this model run at once; null takes the launch `--max-concurrent`, else `server.max_concurrent`, else 1.
    max_concurrent: ?u32 = null,
    /// The most prompt + max_tokens this model's live and retained slots may hold; null/0 = no cap.
    max_kv_tokens: ?u64 = null,
    /// Per-model SSD prefix-cache cap in whole GiB (`0` = off, null = inherit `server.prefix_cache_disk_gb` / default).
    prefix_cache_disk_gb: ?u32 = null,
    /// Per-model RAM prefix-cache budget in tenths of GiB (`0` = off, null = inherit `server.prefix_cache_mem_gb` / default).
    prefix_cache_mem_tenths: ?u32 = null,
    /// Per-model looped-decoder toggle (`true` = enable baked `<model-dir>/loop/`, `false` = force off, `null` = default off).
    loop: ?bool = null,
    /// Per-model recurrent pass count (`1..loop_spec.max_depth`).
    loop_depth: ?u32 = null,
    /// Per-model LoopCD-Hidden extrapolation weight (`0..loop_spec.max_cd_omega`, stored as f64 to avoid f32->f64 JSON drift).
    loop_cd_omega: ?f64 = null,
    /// Per-model LoopCD-Hidden reference pass (`prev` | `first`).
    loop_cd_ref: ?loop_spec.CdRef = null,
    /// Per-model token-level adaptive early-exit cosine threshold (`0.95..1`, `1` = off, stored as f64 to avoid f32->f64 JSON drift).
    loop_exit_cos: ?f64 = null,

    pub fn isEmpty(o: Override) bool {
        inline for (@typeInfo(Override).@"struct".field_names) |fname| {
            if (comptime std.mem.eql(u8, fname, "budget_conflict")) continue;
            if (@field(o, fname) != null) return false;
        }
        return true;
    }
};

pub const Settings = struct {
    parsed: ?std.json.Parsed(std.json.Value) = null,

    pub fn deinit(self: *Settings) void {
        if (self.parsed) |*p| p.deinit();
        self.parsed = null;
    }

    pub fn lookup(self: *const Settings, model_path: []const u8) Override {
        const p = self.parsed orelse return .{};
        const root = switch (p.value) {
            .object => |o| o,
            else => return .{},
        };
        return fromValue(root.get(sectionKey(root, model_path) orelse return .{}).?);
    }
};

fn trimSlash(p: []const u8) []const u8 {
    var s = p;
    while (s.len > 1 and s[s.len - 1] == '/') s = s[0 .. s.len - 1];
    return s;
}

fn isDotSegment(s: []const u8) bool {
    return std.mem.eql(u8, s, ".") or std.mem.eql(u8, s, "..");
}

/// The repo id (`org/name`) of a Hugging Face cache snapshot `<hub>/models--org--name/snapshots/<rev>`: the key its
/// section keeps across the pack's revisions. Null for any other path.
fn hfRepoKey(buf: []u8, model_path: []const u8) ?[]const u8 {
    const trimmed = trimSlash(model_path);
    if (!std.fs.path.isAbsolute(trimmed)) return null;
    const rev = std.fs.path.basename(trimmed);
    if (rev.len == 0 or isDotSegment(rev)) return null;
    const snapshots = std.fs.path.dirname(trimmed) orelse return null;
    if (!std.mem.eql(u8, std.fs.path.basename(snapshots), "snapshots")) return null;
    const repo = std.fs.path.basename(std.fs.path.dirname(snapshots) orelse return null);
    const flat = if (std.mem.startsWith(u8, repo, "models--")) repo["models--".len..] else return null;
    const cut = std.mem.indexOf(u8, flat, "--") orelse return null;
    const org = flat[0..cut];
    const name = flat[cut + 2 ..];
    if (org.len == 0 or name.len == 0 or isDotSegment(org) or isDotSegment(name)) return null;
    return std.fmt.bufPrint(buf, "{s}/{s}", .{ org, name }) catch null;
}

/// The key of the section `root` holds for the model at `model_path`: the path as the file spells it, else the repo
/// id of a Hugging Face snapshot. The loader and the editor both read through it.
fn sectionKey(root: std.json.ObjectMap, model_path: []const u8) ?[]const u8 {
    const want = trimSlash(model_path);
    for (root.keys()) |k| if (std.mem.eql(u8, trimSlash(k), want)) return k;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const id = hfRepoKey(&buf, model_path) orelse return null;
    return root.getKey(id);
}

/// The editor's range for a key: the loader applies what `validate` accepts, no more.
fn accepts(key: []const u8, v: std.json.Value) bool {
    validate(findKey(&model_keys, key).?, v) catch return false;
    return true;
}

fn fromValue(v: std.json.Value) Override {
    const obj = switch (v) {
        .object => |o| o,
        else => return .{},
    };
    var o: Override = .{};
    inline for (@typeInfo(Override).@"struct".field_names, @typeInfo(Override).@"struct".field_types) |fname, FieldT| {
        if (comptime settings_schema.findByStructField(&model_keys, fname)) |spec| {
            if (obj.get(spec.name)) |val| {
                if (comptime std.mem.eql(u8, spec.name, "memory_budget_gb")) {
                    if (parseMemoryBudgetJsonTenths(val)) |tenths| o.memory_budget_gb = tenths;
                } else if (comptime std.mem.eql(u8, spec.name, "weight_budget_gb")) {
                    if (parseWeightBudgetJsonTenths(val)) |tenths| o.weight_budget_gb = tenths;
                } else if (comptime std.mem.eql(u8, spec.name, "prefix_cache_mem_gb")) {
                    if (parsePrefixCacheMemJsonTenths(val)) |tenths| o.prefix_cache_mem_tenths = tenths;
                } else if (comptime std.mem.eql(u8, spec.name, "loop_exit_cos")) {
                    if (parseExitCosJson(val)) |cos| o.loop_exit_cos = cos;
                } else if (comptime FieldT == ?@import("flag_value.zig").EngramRows) {
                    if (accepts(spec.name, val)) o.engram_cache_rows = @import("flag_value.zig").EngramRows.parse(val.string);
                } else if (comptime FieldT == ?bool) {
                    if (val == .bool) @field(o, fname) = val.bool;
                } else if (comptime FieldT == ?kv_quant.KVQuantConfig) {
                    if (accepts(spec.name, val)) o.kv_quant = kv_quant.KVQuantConfig.fromJsonValue(val);
                } else if (comptime FieldT == ?ExpertCacheBias) {
                    if (accepts(spec.name, val)) o.expert_cache_bias = ExpertCacheBias.fromJsonValue(val);
                } else if (comptime FieldT == ?loop_spec.CdRef) {
                    if (accepts(spec.name, val)) o.loop_cd_ref = loop_spec.parseCdRef(val.string);
                } else if (comptime std.mem.eql(u8, spec.name, "prefill_chunk_max") or std.mem.eql(u8, spec.name, "prefill_chunk_min")) {
                    if (accepts(spec.name, val)) @field(o, fname) = std.fmt.parseInt(u32, chunkChoice(val).?, 10) catch unreachable;
                } else if (comptime std.mem.eql(u8, spec.name, "yarn_factor")) {
                    if (accepts(spec.name, val)) o.yarn_factor = std.fmt.parseInt(u8, yarnChoice(val).?, 10) catch unreachable;
                } else if (comptime FieldT == ?f64) {
                    if (accepts(spec.name, val)) @field(o, fname) = blk: {
                        const f: f64 = switch (val) {
                            .float => |flt| flt,
                            .integer => |i| @as(f64, @floatFromInt(i)),
                            .number_string => |s| std.fmt.parseFloat(f64, s) catch unreachable,
                            else => unreachable,
                        };
                        break :blk if (f == 0) 0.0 else f;
                    };
                } else {
                    if (accepts(spec.name, val)) @field(o, fname) = @intCast(val.integer);
                }
            }
        }
    }
    if (o.weight_budget_gb != null and o.ssd_budget_gb != null) {
        o.budget_conflict = true;
    }
    return o;
}

/// What a key takes, as the clause after "expected" in a rejection line.
pub fn expectedText(buf: []u8, spec: KeySpec) []const u8 {
    if (std.mem.eql(u8, spec.name, "default_compact_pct")) {
        return std.fmt.bufPrint(buf, "0 (off) or a whole number from {d} to {d}", .{ board_compact_pct_min, board_compact_pct_max }) catch "a valid value";
    }
    return (switch (spec.kind) {
        .bool => std.fmt.bufPrint(buf, "true or false", .{}),
        .int => std.fmt.bufPrint(buf, "a whole number from {d} to {d}", .{ spec.min, spec.max }),
        .number => if (spec.min_exclusive)
            std.fmt.bufPrint(buf, "a number above {d} and at most {d}", .{ spec.min, spec.max })
        else if (spec.max_decimals) |d|
            std.fmt.bufPrint(buf, "a number from {d} to {d} with at most {d} decimal digit{s}", .{ spec.min, spec.max, d, if (d == 1) "" else "s" })
        else
            std.fmt.bufPrint(buf, "a number from {d} to {d}", .{ spec.min, spec.max }),
        .string => std.fmt.bufPrint(buf, "a non-empty model id", .{}),
        .choice => if (spec.choices.len == 0)
            std.fmt.bufPrint(buf, "{s}", .{if (std.mem.eql(u8, spec.name, "workspace_root")) "an absolute path or ~/... directory without '..'" else "an absolute path"})
        else blk: {
            var w = std.Io.Writer.fixed(buf);
            w.writeAll("one of ") catch break :blk error.NoSpaceLeft;
            for (spec.choices, 0..) |c, i| w.print("{s}{s}", .{ if (i > 0) ", " else "", c }) catch break :blk error.NoSpaceLeft;
            if (spec.allow_number) w.print(", or a number from {d} to {d}", .{ spec.min, spec.max }) catch break :blk error.NoSpaceLeft;
            break :blk w.buffered();
        },
    }) catch "a valid value";
}

/// The warning for a hand-edited value the loader ignores; null for a value it reads (null counts as unset).
pub fn rejectionLine(buf: []u8, section: []const u8, spec: KeySpec, v: std.json.Value) ?[]const u8 {
    if (v == .null) return null;
    validate(spec, v) catch {
        var value_buf: [96]u8 = undefined;
        var vw = std.Io.Writer.fixed(&value_buf);
        std.json.Stringify.value(v, .{}, &vw) catch {};
        var expected_buf: [160]u8 = undefined;
        return std.fmt.bufPrint(buf, "[model-settings] {s}: {s} {s} is ignored; expected {s}", .{ section, spec.name, vw.buffered(), expectedText(&expected_buf, spec) }) catch null;
    };
    return null;
}

/// One warning per ignored key of a settings section; returns how many. The file keeps loading.
pub fn warnRejected(section: []const u8, obj: std.json.ObjectMap, specs: []const KeySpec) usize {
    var n: usize = 0;
    var buf: [512]u8 = undefined;
    for (specs) |spec| {
        const v = obj.get(spec.name) orelse continue;
        if (rejectionLine(&buf, section, spec, v)) |line| {
            log.warn("{s}\n", .{line});
            n += 1;
        }
    }
    return n;
}

/// Per-model keys a release removed. A file written before keeps loading; each one it still holds is named once.
pub const removed_model_keys = settings_schema.removed_model_keys;
pub const removedWhy = settings_schema.removedWhy;

/// The warning for a removed key a model section still holds; null for any other key.
pub fn removedLine(buf: []u8, section: []const u8, key: []const u8) ?[]const u8 {
    const why = removedWhy(key) orelse return null;
    return std.fmt.bufPrint(buf, "[model-settings] {s}: {s} is removed and ignored: {s}; delete the key", .{ section, key, why }) catch null;
}

/// One warning per removed key of a model section; returns how many.
pub fn warnRemoved(section: []const u8, obj: std.json.ObjectMap) usize {
    var n: usize = 0;
    var buf: [512]u8 = undefined;
    for (removed_model_keys) |r| if (obj.get(r.name) != null) {
        log.warn("{s}\n", .{removedLine(&buf, section, r.name).?});
        n += 1;
    };
    return n;
}

pub fn parse(alloc: std.mem.Allocator, body: []const u8) !Settings {
    return .{ .parsed = try std.json.parseFromSlice(std.json.Value, alloc, body, .{}) };
}

/// Missing file = empty. Unreadable or malformed = empty, logged.
pub fn load(alloc: std.mem.Allocator, io: std.Io, path: []const u8) Settings {
    if (path.len == 0) return .{};
    const body = std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(1 << 20)) catch |err| {
        if (err != error.FileNotFound) log.warn("[model-settings] {s}: unreadable ({s}), ignored\n", .{ path, @errorName(err) });
        return .{};
    };
    defer alloc.free(body);
    return parse(alloc, body) catch |err| {
        log.warn("[model-settings] {s}: malformed ({s}), ignored\n", .{ path, @errorName(err) });
        return .{};
    };
}

/// Suggested default HTTP MCP port when `server.board.enabled` is true without a positive `server.mcp_port`.
pub const default_mcp_board_port: u16 = 12346;

/// Pure resolution of the HTTP MCP port a server binds without `--mcp-port`:
/// - `server.board.enabled == false` forces off (`0`)
/// - `server.board.enabled == true` binds `server.mcp_port` if `> 0`, else `default_mcp_board_port` (`12346`)
/// - `server.board.enabled == null` preserves legacy `server.mcp_port orelse 0`
pub fn resolveDefaultMcpPort(srv: Server) u16 {
    if (srv.board.enabled) |en| {
        if (!en) return 0;
        if (srv.mcp_port) |p| return if (p > 0) p else default_mcp_board_port;
        return default_mcp_board_port;
    }
    return srv.mcp_port orelse 0;
}

/// The HTTP MCP port a server binds without `--mcp-port`: honors `server.board.enabled` and `server.mcp_port`.
pub fn defaultMcpPort(allocator: std.mem.Allocator, io: std.Io) u16 {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var s = load(allocator, io, defaultPath(&path_buf));
    defer s.deinit();
    return resolveDefaultMcpPort(server(&s));
}

/// The port a server binds and a client targets without `--port`: the file's `server.port`, else the built-in one.
pub fn defaultPort(alloc: std.mem.Allocator, io: std.Io) u16 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var file = load(alloc, io, defaultPath(&buf));
    defer file.deinit();
    return server(&file).port orelse default_port.port;
}

/// Parallel connections for downloads from `settings_path`: `server.download_connections` (`1..16`), else default (`2`).
pub fn downloadConnectionsAt(alloc: std.mem.Allocator, io: std.Io, settings_path: []const u8) u8 {
    var file = load(alloc, io, settings_path);
    defer file.deinit();
    return server(&file).download_connections orelse default_download_connections;
}

/// Parallel connections for `sushi pull` / `sushi run` when `--connections` is omitted: persisted `server.download_connections`, else `2`.
pub fn defaultDownloadConnections(alloc: std.mem.Allocator, io: std.Io) u8 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    return downloadConnectionsAt(alloc, io, defaultPath(&buf));
}

pub fn defaultPath(buf: []u8) []const u8 {
    const home = io_util.homeDir() orelse return "";
    return std.fmt.bufPrint(buf, "{s}/.sushi/model-settings.json", .{home}) catch "";
}

/// Default MCP Board workspace directory (`<home>/.sushi/workspace`), or `""` when `$HOME` is unset.
pub fn defaultWorkspaceRoot(buf: []u8) []const u8 {
    return settings_schema.defaultWorkspaceRootForHome(buf, io_util.homeDir());
}

pub const defaultWorkspaceRootForHome = settings_schema.defaultWorkspaceRootForHome;

pub const McpWorkspaceSource = enum { flag, file, default, none };

pub const ResolvedMcpWorkspace = struct {
    /// Owned canonical realpath of the active MCP workspace root, or null when filesystem tools stay disabled.
    path: ?[]u8 = null,
    source: McpWorkspaceSource = .none,
};

fn openAndRealPathDirBuf(io: std.Io, path: []const u8, buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    const n = try dir.realPath(io, buf);
    return buf[0..n];
}

fn openAndRealPathDir(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const real = try openAndRealPathDirBuf(io, path, &buf);
    return try allocator.dupe(u8, real);
}

fn isSelfOrAncestor(candidate: []const u8, target: []const u8) bool {
    if (std.mem.eql(u8, candidate, target)) return true;
    if (std.mem.eql(u8, candidate, "/")) return true;
    return target.len > candidate.len and std.mem.startsWith(u8, target, candidate) and target[candidate.len] == '/';
}

/// Resolves the effective MCP workspace root when the HTTP MCP listener is enabled (`mcp_port > 0`):
/// 1. Explicit CLI `--mcp-root` (`cli_mcp_root`) — highest priority; errors if empty, missing, or not a directory.
/// 2. Saved `server.board.workspace_root` from `model-settings.json` (expands `~/...`); if invalid or
///    missing on disk, logs a clear warning and falls back to the default `~/.sushi/workspace`.
/// 3. Auto-default `<home>/.sushi/workspace`: auto-created via `io_util.makeDirPath` if absent and
///    resolved to its canonical realpath. Never exposes `$HOME`, `~/.sushi`, or any ancestor (`/` etc.) by default.
pub fn resolveMcpWorkspaceRoot(
    allocator: std.mem.Allocator,
    io: std.Io,
    cli_mcp_root: ?[]const u8,
    saved_workspace_root: ?[]const u8,
    home_dir: ?[]const u8,
) !ResolvedMcpWorkspace {
    // 1. Explicit CLI `--mcp-root <dir>` wins unconditionally (`locked = true`).
    if (cli_mcp_root) |raw| {
        if (raw.len == 0) return error.Empty;
        var exp_buf: [std.fs.max_path_bytes]u8 = undefined;
        const target: []const u8 = if (std.mem.eql(u8, raw, "~") or std.mem.startsWith(u8, raw, "~/"))
            try settings_schema.expandWorkspaceRoot(&exp_buf, raw, home_dir)
        else
            raw;
        const real = try openAndRealPathDir(allocator, io, target);
        return .{ .path = real, .source = .flag };
    }

    // 2. Saved `server.board.workspace_root` from `model-settings.json`.
    if (saved_workspace_root) |saved| if (saved.len > 0) {
        var exp_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (settings_schema.expandWorkspaceRoot(&exp_buf, saved, home_dir)) |expanded| {
            if (openAndRealPathDir(allocator, io, expanded)) |real| {
                return .{ .path = real, .source = .file };
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                log.warn("[model-settings] server.board.workspace_root '{s}' cannot be opened ({s}), falling back to default workspace\n", .{ expanded, @errorName(err) });
            }
        } else |err| {
            log.warn("[model-settings] server.board.workspace_root '{s}' is invalid ({s}), falling back to default workspace\n", .{ saved, @errorName(err) });
        }
    };

    // 3. Auto-default `~/.sushi/workspace`: auto-create if absent, confine strictly inside it.
    var ws_buf: [std.fs.max_path_bytes]u8 = undefined;
    const default_ws = defaultWorkspaceRootForHome(&ws_buf, home_dir);
    if (default_ws.len == 0) {
        log.warn("[mcp] HOME is not set; MCP workspace root disabled (pass --mcp-root <dir> or set server.board.workspace_root)\n", .{});
        return .{ .path = null, .source = .none };
    }
    io_util.makeDirPath(io, default_ws) catch |err| {
        log.warn("[mcp] cannot create default workspace '{s}' ({s}); MCP filesystem tools disabled\n", .{ default_ws, @errorName(err) });
        return .{ .path = null, .source = .none };
    };
    const real = openAndRealPathDir(allocator, io, default_ws) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        log.warn("[mcp] cannot resolve default workspace '{s}' ({s}); MCP filesystem tools disabled\n", .{ default_ws, @errorName(err) });
        return .{ .path = null, .source = .none };
    };
    errdefer allocator.free(real);

    // Security invariant (fail-closed): never expose `~/.sushi`, `$HOME`, or any ancestor (e.g. `/Users`, `/`)
    // by default — even if `~/.sushi/workspace` is a symlink pointing to `.`, `..`, `../..`, or `/`.
    // External symlink targets (e.g. `/Volumes/SSD/workspace`) remain allowed.
    const dot_sushi_path = std.fs.path.dirname(default_ws) orelse {
        allocator.free(real);
        return .{ .path = null, .source = .none };
    };
    var dot_sushi_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dot_sushi_real = openAndRealPathDirBuf(io, dot_sushi_path, &dot_sushi_buf) catch |err| {
        log.warn("[mcp] cannot resolve '{s}' ({s}); refusing default workspace\n", .{ dot_sushi_path, @errorName(err) });
        allocator.free(real);
        return .{ .path = null, .source = .none };
    };
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    const home_real = openAndRealPathDirBuf(io, home_dir.?, &home_buf) catch |err| {
        log.warn("[mcp] cannot resolve HOME '{s}' ({s}); refusing default workspace\n", .{ home_dir.?, @errorName(err) });
        allocator.free(real);
        return .{ .path = null, .source = .none };
    };
    if (isSelfOrAncestor(real, dot_sushi_real) or isSelfOrAncestor(real, home_real)) {
        log.warn("[mcp] default workspace '{s}' resolves to '{s}'; refusing to expose ~/.sushi, $HOME, or an ancestor by default\n", .{ default_ws, real });
        allocator.free(real);
        return .{ .path = null, .source = .none };
    }

    return .{ .path = real, .source = .default };
}

/// The one call load sites make: read the default file, look the model up, log a hit.
pub fn overrideFor(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8) Override {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var s = load(alloc, io, defaultPath(&buf));
    defer s.deinit();
    const o = s.lookup(model_path);
    if (modelObject(&s, model_path)) |obj| {
        _ = warnRejected(model_path, obj, &model_keys);
        _ = warnRemoved(model_path, obj);
    }
    var bias_buf: [32]u8 = undefined;
    if (!o.isEmpty()) log.info("[model-settings] {s}: ctx={d} kv={s} mtp={s} memory_budget_gb={d}.{d} weight_budget_gb={d}.{d} ssd_budget_gb={d} ssd_prefetch={?d} engram_cache_rows={s} engram_resident_scales={?} preserve_thinking={s} vision={s} ds41_cooler={s} qwen_cooler={s} max_tokens={d} temperature={?d} top_p={?d} top_k={?d} yarn_factor={d} expert_cache_bias={s} prefill_chunk_max={?d} prefill_chunk_min={?d} prefix_cache_disk_gb={?d} prefix_cache_mem_gb={?d}.{?d} loop={s} loop_depth={?d} loop_cd_omega={?d} loop_cd_ref={s} loop_exit_cos={?d}\n", .{
        model_path,
        o.ctx_size orelse 0,
        if (o.kv_quant) |k| k.wireName() else "default",
        if (o.mtp) |m| (if (m) "on" else "off") else "default",
        (o.memory_budget_gb orelse 0) / 10,
        (o.memory_budget_gb orelse 0) % 10,
        (o.weight_budget_gb orelse 0) / 10,
        (o.weight_budget_gb orelse 0) % 10,
        o.ssd_budget_gb orelse 0,
        o.ssd_prefetch,
        if (o.engram_cache_rows) |r| @tagName(r) else "auto",
        o.engram_resident_scales,
        if (o.preserve_thinking) |p| (if (p) "on" else "off") else "default",
        if (o.vision) |v| (if (v) "on" else "off") else "default",
        if (o.ds41_cooler) |v| (if (v) "on" else "off") else "default",
        if (o.qwen_cooler) |v| (if (v) "on" else "off") else "default",
        o.max_tokens orelse 0,
        o.temperature,
        o.top_p,
        o.top_k,
        o.yarn_factor orelse 0,
        if (o.expert_cache_bias) |b| b.formatLabel(&bias_buf) else "default",
        o.prefill_chunk_max,
        o.prefill_chunk_min,
        o.prefix_cache_disk_gb,
        if (o.prefix_cache_mem_tenths) |t| t / 10 else null,
        if (o.prefix_cache_mem_tenths) |t| t % 10 else null,
        if (o.loop) |l| (if (l) "on" else "off") else "default",
        o.loop_depth,
        o.loop_cd_omega,
        if (o.loop_cd_ref) |r| @tagName(r) else "default",
        o.loop_exit_cos,
    });
    return o;
}

/// The YaRN factor saved for the model at `model_path`, read quietly: every parse of a model's config.json (load,
/// discovery, tools) asks it here, so none can disagree about the RoPE the model runs.
pub fn yarnFactorOf(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8) ?u8 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    return yarnFactorIn(alloc, io, defaultPath(&buf), model_path);
}

pub fn yarnFactorIn(alloc: std.mem.Allocator, io: std.Io, settings_path: []const u8, model_path: []const u8) ?u8 {
    var s = load(alloc, io, settings_path);
    defer s.deinit();
    return s.lookup(model_path).yarn_factor;
}

// ── Editing ──

pub const KeySpec = settings_schema.KeySpec;
pub const parseTenthsJson = settings_schema.parseTenthsJson;
pub const parseMemoryBudgetJsonTenths = settings_schema.parseMemoryBudgetJsonTenths;
pub const parseWeightBudgetJsonTenths = settings_schema.parseWeightBudgetJsonTenths;
pub const parsePrefixCacheMemJsonTenths = settings_schema.parsePrefixCacheMemJsonTenths;
pub const tenthsJsonValue = settings_schema.tenthsJsonValue;
pub const parseExitCosJson = settings_schema.parseExitCosJson;
pub const chunk_choices = settings_schema.chunk_choices;
pub const loop_cd_ref_choices = settings_schema.loop_cd_ref_choices;
pub const model_keys = settings_schema.model_keys;
pub const server_keys = settings_schema.server_keys;
pub const board_keys = settings_schema.board_keys;
pub const findKey = settings_schema.findKey;
const yarnChoice = settings_schema.yarnChoice;
const chunkChoice = settings_schema.chunkChoice;
const isLoopKey = settings_schema.isLoopKey;
const isChunkBound = settings_schema.isChunkBound;

pub const server_section = "server";
pub const board_subsection = "board";

pub const EditError = error{ UnknownSetting, InvalidSetting };

/// What decides which keys and values a model honours; the loader's own gates read the same answers. The fields past
/// `has_vision` default to "not ruled out", so a caller that cannot read one never hides a key.
pub const Fit = struct {
    arch: []const u8,
    streams_experts: bool,
    has_vision: bool,
    /// The arch runs a speculative head at all.
    serves_mtp: bool = true,
    /// The pack ships that head.
    mtp_head: bool = true,
    /// The pack cannot load without streaming its experts.
    streaming_required: bool = false,
    /// The head survives a streamed load.
    head_streams: bool = true,
    /// The pack's experts are STQ, the only stream with an expert prefetcher.
    stq_experts: bool = true,
    /// The arch has an expert prefetcher (`arch/admission.zig` `ExpertStreamTraits.prefetch`). It keeps no KV cache either.
    prefetch: bool = false,
    engram_geometry: @import("engram_store.zig").CacheGeometry = .{},
    has_engram: bool = false,
    has_engram_scales: bool = false,
    /// The arch's router favours the experts its cache holds (`ExpertStreamTraits.cache_bias`).
    cache_bias: bool = false,
    /// The arch auto-calibrates the bias profile per layer (`ExpertStreamTraits.cache_bias_auto`);
    /// gates the `adaptive` preset, which would otherwise pin a fixed scalar under a live label.
    cache_bias_auto: bool = false,
    /// The `kv_quant` spellings the cache stores, when it stores fewer than all of them; empty = every width.
    kv_choices: []const []const u8 = &.{},
    /// The model's context window; 0 = unknown.
    context_cap: u32 = 0,
    /// The widest prefill chunk the arch's width reaches (`settings_resolve.chunkCeiling`); 0 = unknown.
    prefill_chunk_ceiling: u32 = 0,
    /// The `--ctx-size` in force, which outranks the file's `ctx_size`; 0 = not given.
    ctx_flag: u32 = 0,
    /// The `--memory-budget-gb` in force (tenths of GiB), which outranks the file; 0 = not given.
    memory_budget_flag_tenths: u32 = 0,
    /// The `--weight-budget-gb` / `--ssd-budget-gb` in force (tenths of GiB), which outranks the file; 0 = not given.
    weight_budget_flag_tenths: u32 = 0,
    template_preserves_thinking: bool = true,
    /// The arch's RoPE reads YaRN (`arch/config.zig` `Facts.reads_yarn`).
    reads_yarn: bool = true,
    /// What the config.json declares by itself: the window a YaRN factor extends from, and the window with no `yarn_factor`.
    /// 0 = unknown, which judges nothing.
    window_native: u32 = 0,
    window_default: u32 = 0,
    /// The model setting that turns this arch's Sushi Cooler off; null for an arch without the engine.
    cooler_setting: ?[]const u8 = null,
    /// The model serves one request at a time: `max_concurrent` is fixed at 1.
    exclusive_decode: bool = false,
    /// The rows one batched tick of this model carries, its own bound or the shared batch width.
    max_concurrent_cap: u32 = sched_policy.MAX_BATCH_GROUP,
    /// The model's architecture supports looped-decoder execution (`arch_flags.supportsLoop`).
    supports_loop: bool = false,
    /// The model's architecture supports token-level adaptive early exit (`arch_flags.supportsLoopExit`).
    supports_loop_exit: bool = false,
    /// The model has a baked `<model-dir>/loop/` adapter (or an active loop adapter loaded).
    loop_available: bool = false,
};

/// The context window the model has once `yarn_factor` (null = unset) is applied; 0 = unknown.
fn windowUnder(fit: Fit, yarn: ?u32) u32 {
    if (yarn) |n| return if (fit.reads_yarn and fit.window_native > 0) std.math.mul(u32, fit.window_native, n) catch std.math.maxInt(u32) else fit.context_cap;
    return if (fit.window_default > 0) fit.window_default else fit.context_cap;
}

fn yarnOf(v: ?std.json.Value) ?u32 {
    const text = yarnChoice(v orelse return null) orelse return null;
    return std.fmt.parseInt(u32, text, 10) catch null;
}

/// A `ctx_size` the settings the save leaves would load above the model's window under them; null when it fits or the
/// save touches neither key.
fn ctxAboveWindow(fit: Fit, existing: ?std.json.ObjectMap, edits: []const Edit, buf: []u8) ?Refusal {
    var touches = false;
    for (edits) |e| touches = touches or std.mem.eql(u8, e.key, "ctx_size") or std.mem.eql(u8, e.key, "yarn_factor");
    if (!touches) return null;
    const ctx = stateOf(existing, edits, "ctx_size") orelse return null;
    if (ctx != .integer or ctx.integer < 1) return null;
    const yarn = yarnOf(stateOf(existing, edits, "yarn_factor"));
    const window = windowUnder(fit, yarn);
    if (window == 0 or ctx.integer <= window) return null;
    const why = if (yarn) |n|
        std.fmt.bufPrint(buf, "ctx_size {d} is above the {d}-token window this model has with yarn_factor {d}; lower ctx_size first", .{ ctx.integer, window, n })
    else
        std.fmt.bufPrint(buf, "ctx_size {d} is above the {d}-token window this model has without yarn_factor; lower ctx_size first", .{ ctx.integer, window });
    return .{ .key = "ctx_size", .why = why catch "ctx_size is above the model's window" };
}

/// The same refusal for a value a load meets, from the file or from `--ctx-size`: the window the loaded config has, no edits.
pub fn ctxAboveKvTokensLine(buf: []u8, ctx: u32, cap: u64, source: setting_source.Source) ?[]const u8 {
    if (ctx == 0 or cap == 0 or ctx <= cap) return null;
    const key = if (source == .flag) "--ctx-size" else "ctx_size";
    const prefix = if (source == .flag) "" else "[model-settings] ";
    return std.fmt.bufPrint(buf, "{s}{s} {d} is above this model's max_kv_tokens {d}, the tokens its requests may hold together; lower {s} or raise max_kv_tokens", .{ prefix, key, ctx, cap, key }) catch null;
}

pub fn ctxAboveWindowLine(buf: []u8, ctx: u32, window: u32, yarn: ?u8, source: setting_source.Source) ?[]const u8 {
    if (ctx == 0 or window == 0 or ctx <= window) return null;
    const key = if (source == .flag) "--ctx-size" else "ctx_size";
    const prefix = if (source == .flag) "" else "[model-settings] ";
    const n = yarn orelse return std.fmt.bufPrint(buf, "{s}{s} {d} is above the {d}-token window this model has without yarn_factor; lower {s} or set yarn_factor", .{ prefix, key, ctx, window, key }) catch null;
    // yarn_factor 1 is the native window already: only a higher factor widens it.
    const fix = if (n <= 1) "raise yarn_factor" else "yarn_factor";
    return std.fmt.bufPrint(buf, "{s}{s} {d} is above the {d}-token window this model has with yarn_factor {d}; lower {s} or {s}", .{ prefix, key, ctx, window, n, key, fix }) catch null;
}

/// Why the loader ignores `key` for this model, as a sentence for the person editing; null when it takes effect.
pub fn unavailable(key: []const u8, fit: Fit) ?[]const u8 {
    const eql = std.mem.eql;
    const special = fit.prefetch;
    if (eql(u8, key, "memory_budget_gb") or eql(u8, key, "weight_budget_gb") or eql(u8, key, "ssd_budget_gb")) return if (fit.streams_experts) null else "This model does not stream its experts from SSD.";
    if (eql(u8, key, "engram_cache_rows")) return if (fit.has_engram) null else "This model has no Engram tables.";
    if (eql(u8, key, "engram_resident_scales")) return if (fit.has_engram_scales) null else "This model has no Engram e8m0 scales.";
    if (eql(u8, key, "ssd_prefetch")) {
        if (!special) return "This model has no expert prefetcher.";
        return if (fit.stq_experts) null else "This pack has no STQ experts, so there is no expert prefetcher.";
    }
    if (eql(u8, key, "vision")) return if (fit.has_vision) null else "This checkpoint has no vision tower.";
    if (eql(u8, key, "ds41_cooler") or eql(u8, key, "qwen_cooler")) {
        const own = fit.cooler_setting orelse return "This model has no Sushi Cooler engine to turn off.";
        return if (eql(u8, own, key)) null else "This setting turns Sushi Cooler off for another architecture.";
    }
    if (eql(u8, key, "kv_quant")) return if (special) "This model keeps no KV cache to quantize." else null;
    if (eql(u8, key, "mtp")) {
        if (!fit.serves_mtp) return "This model serves without a speculative head.";
        if (!fit.mtp_head) return "This pack ships no MTP head.";
        if (fit.streaming_required and !fit.head_streams) return "This pack streams its experts, and its MTP head cannot run while they stream.";
        return null;
    }
    if (eql(u8, key, "preserve_thinking")) return if (fit.template_preserves_thinking) null else "This model's chat template has no preserve-thinking switch.";
    if (eql(u8, key, "yarn_factor")) return if (fit.reads_yarn) null else "This model's RoPE has no YaRN context extension.";
    if (eql(u8, key, "expert_cache_bias")) {
        // The pick runs in the arch's router on whichever streamed layouts `ExpertStreamTraits.cache_bias` declares.
        if (!fit.cache_bias) return "This model's router cannot favour the experts already in memory.";
        if (!fit.streams_experts) return "This model does not stream its experts from SSD.";
    }
    if (isLoopKey(key)) {
        if (!fit.supports_loop) return "This model does not support looped reasoning.";
        if (eql(u8, key, "loop_exit_cos") and !fit.supports_loop_exit) return "This model does not support adaptive early exit.";
        if (!fit.loop_available) return "This model has no baked loop adapter (<model-dir>/loop/).";
        return null;
    }
    return null;
}

pub fn applies(key: []const u8, fit: Fit) bool {
    return unavailable(key, fit) == null;
}

/// A pack that does not require streaming is started streaming by `ssd_budget_gb`, which drops a head that cannot stream.
fn budgetDropsHead(fit: Fit) bool {
    return fit.streams_experts and !fit.streaming_required and !fit.head_streams;
}

/// Whether the model's cache stores `choice` of `key`.
pub fn choiceAllowed(key: []const u8, choice: []const u8, fit: Fit) bool {
    if (std.mem.eql(u8, key, "engram_cache_rows") and fit.has_engram) {
        const v = @import("flag_value.zig").EngramRows.parse(choice) orelse return false;
        const rows = v.value() orelse return false;
        return rows == 0 or (rows >= fit.engram_geometry.min_rows and rows <= fit.engram_geometry.max_rows);
    }
    // `auto` walks a per-layer profile built by auto calibration; on an arch without it the preset would
    // silently pin the medium scalar, so the settings page and API refuse it instead of storing a lie.
    if (std.mem.eql(u8, key, "expert_cache_bias") and std.mem.eql(u8, choice, "auto")) return fit.cache_bias_auto;
    if (fit.kv_choices.len == 0 or !std.mem.eql(u8, key, "kv_quant")) return true;
    for (fit.kv_choices) |c| if (std.mem.eql(u8, c, choice)) return true;
    return false;
}

pub const Limit = struct {
    /// The key does nothing for this model.
    disabled: bool = false,
    /// The largest value the model takes; 0 = no bound.
    max: u32 = 0,
    /// Takes effect only while none of these keys is set.
    unset: []const []const u8 = &.{},
    why: []const u8 = "",

    pub fn isEmpty(self: Limit) bool {
        return !self.disabled and self.max == 0 and self.unset.len == 0;
    }
};

const unset_budget = [_][]const u8{ "memory_budget_gb", "weight_budget_gb", "ssd_budget_gb" };
const unset_weight_budget = [_][]const u8{"weight_budget_gb"};

/// What the settings page may offer for `key` on this model, besides the choices `choiceAllowed` keeps.
pub fn limit(key: []const u8, fit: Fit) Limit {
    const eql = std.mem.eql;
    if (unavailable(key, fit)) |why| return .{ .disabled = true, .why = why };
    var l: Limit = .{};
    if (eql(u8, key, "mtp") and budgetDropsHead(fit)) {
        l.unset = &unset_budget;
        l.why = "A memory/SSD streaming budget makes this model stream its experts, and its MTP head cannot run while they stream.";
    }
    if (eql(u8, key, "ssd_budget_gb")) {
        l.unset = &unset_weight_budget;
        l.why = "Cannot set both ssd_budget_gb and weight_budget_gb; ssd_budget_gb is an alias for weight_budget_gb, prefer weight_budget_gb (--weight-budget-gb).";
    }
    if (eql(u8, key, "ctx_size") or eql(u8, key, "max_tokens")) l.max = fit.context_cap;
    if (eql(u8, key, "prefill_chunk_min")) l.max = fit.prefill_chunk_ceiling;
    if (eql(u8, key, "max_concurrent")) {
        if (fit.exclusive_decode) {
            l.max = 1;
            l.why = "This model serves one request at a time.";
        } else if (fit.max_concurrent_cap > 0) {
            l.max = fit.max_concurrent_cap;
            l.why = "This model's decode joins at most this many requests at once.";
        }
    }
    return l;
}

pub fn maxWhy(buf: []u8, max: u32) []const u8 {
    return std.fmt.bufPrint(buf, "This model's context window is {d} tokens.", .{max}) catch "Above this model's context window.";
}

pub fn maxWhyFor(buf: []u8, key: []const u8, max: u32) []const u8 {
    if (std.mem.eql(u8, key, "prefill_chunk_min")) {
        return std.fmt.bufPrint(buf, "This model's prefill width reaches at most {d} rows.", .{max}) catch "Above this model's prefill width.";
    }
    return maxWhy(buf, max);
}

/// Explanation when a choice key's allowed set is narrowed for a model (`refuseEdits` and `settings_api.writeLimits`).
pub fn narrowedWhy(key: []const u8) []const u8 {
    if (std.mem.eql(u8, key, "expert_cache_bias")) return "This model's cache bias has no adaptive controller.";
    return "This model's cache stores only these widths.";
}

pub const Refusal = struct { key: []const u8, why: []const u8 };

/// The first of `edits` the model cannot honour, judged against the settings the file would hold after them. Only what an
/// edit sets is judged: a removal is always allowed, and a value already in the file stays.
pub fn refuseEdits(fit: Fit, existing: ?std.json.ObjectMap, edits: []const Edit, buf: []u8) ?Refusal {
    for (edits) |e| {
        const v = e.value orelse continue;
        const lim = limit(e.key, fit);
        if (lim.disabled) return .{ .key = e.key, .why = lim.why };
        if (v == .string and !choiceAllowed(e.key, v.string, fit)) return .{ .key = e.key, .why = narrowedWhy(e.key) };
        if (isChunkBound(e.key) and v == .integer and !setting_source.isStaticChunkRung(@intCast(@max(v.integer, 0))))
            return .{ .key = e.key, .why = "This model's prefill chunk is one of " ++ setting_source.static_chunk_rungs_text ++ "." };
        // `max_tokens` is bounded by the window the save leaves (its `yarn_factor` applied), as `ctx_size` is.
        const max = if (std.mem.eql(u8, e.key, "max_tokens")) windowUnder(fit, yarnOf(stateOf(existing, edits, "yarn_factor"))) else lim.max;
        if (max > 0 and v == .integer and v.integer > max and !std.mem.eql(u8, e.key, "ctx_size") and !isChunkBound(e.key)) return .{ .key = e.key, .why = if (lim.why.len > 0) lim.why else if (std.mem.eql(u8, e.key, "max_concurrent")) "This model's decode joins at most this many requests at once." else maxWhy(buf, max) };
        for (lim.unset) |other| if (stateOf(existing, edits, other) != null) return .{ .key = e.key, .why = lim.why };
    }
    if (loopWithoutCooler(fit, existing, edits)) |r| return r;
    if (bothBudgetsSet(existing, edits)) |r| return r;
    if (weightExceedsMemory(fit, existing, edits, buf)) |r| return r;
    if (chunkMinAboveMax(existing, edits, buf)) |r| return r;
    if (chunkMinAboveCeiling(fit, existing, edits, buf)) |r| return r;
    // The `--ctx-size` in force first: a file `ctx_size` it outranks is not what the next load reads.
    if (flagAboveKvTokens(fit, existing, edits, buf)) |r| return r;
    if (flagAboveWindow(fit, existing, edits, buf)) |r| return r;
    if (ctxAboveKvTokens(existing, edits, buf)) |r| return r;
    return ctxAboveWindow(fit, existing, edits, buf);
}

/// A save that leaves looped reasoning on with this arch's Sushi Cooler off, judged on the merged post-edit state: `loop:
/// true` with the Cooler setting false, or a loop knob the save sets while `loop` is not false. Turning both off, or both
/// on, is allowed; a save that touches neither the Cooler setting nor a loop key judges nothing.
fn loopWithoutCooler(fit: Fit, existing: ?std.json.ObjectMap, edits: []const Edit) ?Refusal {
    const cs = fit.cooler_setting orelse return null;
    var touches_cooler = false;
    var loop_edit: ?[]const u8 = null;
    for (edits) |e| {
        if (std.mem.eql(u8, e.key, cs)) touches_cooler = true;
        if (loop_edit == null and isLoopKey(e.key) and e.value != null) loop_edit = e.key;
    }
    if (!touches_cooler and loop_edit == null) return null;
    const cv = stateOf(existing, edits, cs) orelse return null;
    if (cv != .bool or cv.bool) return null;
    const lv = stateOf(existing, edits, "loop");
    const loop_on = if (lv) |l| l == .bool and l.bool else false;
    const loop_off = if (lv) |l| l == .bool and !l.bool else false;
    if (loop_off or (!loop_on and loop_edit == null)) return null;
    return .{ .key = loop_edit orelse cs, .why = "Looped reasoning requires Sushi Cooler." };
}

/// A save that leaves both `weight_budget_gb` and `ssd_budget_gb` set on the same model.
fn bothBudgetsSet(existing: ?std.json.ObjectMap, edits: []const Edit) ?Refusal {
    var touched: ?[]const u8 = null;
    for (edits) |e| {
        if (std.mem.eql(u8, e.key, "ssd_budget_gb")) touched = "ssd_budget_gb";
        if (std.mem.eql(u8, e.key, "weight_budget_gb") and touched == null) touched = "weight_budget_gb";
    }
    const key = touched orelse return null;
    if (stateOf(existing, edits, "weight_budget_gb") != null and stateOf(existing, edits, "ssd_budget_gb") != null) {
        return .{
            .key = key,
            .why = "model-settings.json sets both weight_budget_gb and ssd_budget_gb for this model; keep weight_budget_gb and remove ssd_budget_gb",
        };
    }
    return null;
}

fn formatTenthsShort(buf: []u8, tenths: u32) []const u8 {
    if (tenths % 10 == 0) return std.fmt.bufPrint(buf, "{d}", .{tenths / 10}) catch "0";
    return std.fmt.bufPrint(buf, "{d}.{d}", .{ tenths / 10, tenths % 10 }) catch "0";
}

/// Rejects an effective weight budget (`weight_budget_gb` / `ssd_budget_gb` / CLI lock) above the effective
/// total memory budget (`memory_budget_gb` / CLI lock) when a save touches any budget key.
fn weightExceedsMemory(fit: Fit, existing: ?std.json.ObjectMap, edits: []const Edit, buf: []u8) ?Refusal {
    var touched: ?[]const u8 = null;
    for (edits) |e| {
        if (std.mem.eql(u8, e.key, "weight_budget_gb")) {
            touched = "weight_budget_gb";
        } else if (std.mem.eql(u8, e.key, "ssd_budget_gb")) {
            if (touched == null or !std.mem.eql(u8, touched.?, "weight_budget_gb")) touched = "ssd_budget_gb";
        } else if (std.mem.eql(u8, e.key, "memory_budget_gb") and touched == null) {
            touched = "memory_budget_gb";
        }
    }
    const key = touched orelse return null;
    const eff_m: u32 = if (fit.memory_budget_flag_tenths > 0)
        fit.memory_budget_flag_tenths
    else if (stateOf(existing, edits, "memory_budget_gb")) |mv|
        parseMemoryBudgetJsonTenths(mv) orelse 0
    else
        0;
    const eff_w: u32 = if (fit.weight_budget_flag_tenths > 0)
        fit.weight_budget_flag_tenths
    else if (stateOf(existing, edits, "weight_budget_gb")) |wv|
        parseWeightBudgetJsonTenths(wv) orelse 0
    else if (stateOf(existing, edits, "ssd_budget_gb")) |sv|
        if (sv == .integer and sv.integer >= 1 and sv.integer <= 512) @intCast(sv.integer * 10) else 0
    else
        0;
    if (eff_m == 0 or eff_w == 0 or eff_w <= eff_m) return null;
    var wbuf: [16]u8 = undefined;
    var mbuf: [16]u8 = undefined;
    const why = std.fmt.bufPrint(buf, "weight_budget_gb ({s}) cannot exceed memory_budget_gb ({s})", .{
        formatTenthsShort(&wbuf, eff_w),
        formatTenthsShort(&mbuf, eff_m),
    }) catch "weight_budget_gb cannot exceed memory_budget_gb";
    return .{ .key = key, .why = why };
}

/// A save that leaves `ctx_size` above `max_kv_tokens`, named by the key it edits (`ctx_size` when it edits both).
fn ctxAboveKvTokens(existing: ?std.json.ObjectMap, edits: []const Edit, buf: []u8) ?Refusal {
    var key: ?[]const u8 = null;
    for (edits) |e| {
        if (std.mem.eql(u8, e.key, "ctx_size")) key = "ctx_size";
        if (std.mem.eql(u8, e.key, "max_kv_tokens") and key == null) key = "max_kv_tokens";
    }
    const k = key orelse return null;
    const ctx = stateOf(existing, edits, "ctx_size") orelse return null;
    const cap = stateOf(existing, edits, "max_kv_tokens") orelse return null;
    if (ctx != .integer or cap != .integer or ctx.integer < 1 or cap.integer < 1 or ctx.integer <= cap.integer) return null;
    const why = std.fmt.bufPrint(buf, "ctx_size {d} is above max_kv_tokens {d}, the tokens this model's requests may hold together; lower ctx_size or raise max_kv_tokens", .{ ctx.integer, cap.integer }) catch "ctx_size is above max_kv_tokens";
    return .{ .key = k, .why = why };
}

/// A `yarn_factor` the save leaves below the `--ctx-size` in force: the next load refuses that pair, and a flag cannot be edited.
fn flagAboveWindow(fit: Fit, existing: ?std.json.ObjectMap, edits: []const Edit, buf: []u8) ?Refusal {
    if (fit.ctx_flag == 0) return null;
    for (edits) |e| if (std.mem.eql(u8, e.key, "yarn_factor")) {
        const yarn = yarnOf(stateOf(existing, edits, "yarn_factor"));
        const window = windowUnder(fit, yarn);
        const shown: ?u8 = if (yarn) |n| @intCast(n) else null; // yarnChoice keeps 1, 2 and 4
        const line = ctxAboveWindowLine(buf, fit.ctx_flag, window, shown, .flag) orelse return null;
        return .{ .key = "yarn_factor", .why = line };
    };
    return null;
}

/// A `max_kv_tokens` the save sets below the `--ctx-size` in force: the next load refuses that pair, and a flag cannot be edited.
fn flagAboveKvTokens(fit: Fit, existing: ?std.json.ObjectMap, edits: []const Edit, buf: []u8) ?Refusal {
    if (fit.ctx_flag == 0) return null;
    for (edits) |e| if (std.mem.eql(u8, e.key, "max_kv_tokens")) {
        const cap = stateOf(existing, edits, "max_kv_tokens") orelse return null;
        if (cap != .integer or cap.integer < 1 or fit.ctx_flag <= cap.integer) return null;
        const line = ctxAboveKvTokensLine(buf, fit.ctx_flag, @intCast(cap.integer), .flag) orelse "--ctx-size is above this model's max_kv_tokens; lower --ctx-size or raise max_kv_tokens";
        return .{ .key = "max_kv_tokens", .why = line };
    };
    return null;
}

/// A `prefill_chunk_min` the save leaves above its `prefill_chunk_max`; null when they hold or the save touches neither.
fn chunkMinAboveMax(existing: ?std.json.ObjectMap, edits: []const Edit, buf: []u8) ?Refusal {
    var touches = false;
    for (edits) |e| touches = touches or std.mem.eql(u8, e.key, "prefill_chunk_max") or std.mem.eql(u8, e.key, "prefill_chunk_min");
    if (!touches) return null;
    const max = chunkRowsOf(stateOf(existing, edits, "prefill_chunk_max") orelse return null) orelse return null;
    const min = chunkRowsOf(stateOf(existing, edits, "prefill_chunk_min") orelse return null) orelse return null;
    if (min <= max) return null;
    const why = std.fmt.bufPrint(buf, "prefill_chunk_min {d} is above prefill_chunk_max {d}; lower the min or raise the max", .{ min, max }) catch "prefill_chunk_min is above prefill_chunk_max";
    return .{ .key = "prefill_chunk_min", .why = why };
}

/// A save touching a chunk bound that leaves `prefill_chunk_min` above the width the arch reaches, which the next load
/// refuses (`settings_resolve.chunkBounds`); null when the ceiling is unknown or the min fits.
fn chunkMinAboveCeiling(fit: Fit, existing: ?std.json.ObjectMap, edits: []const Edit, buf: []u8) ?Refusal {
    if (fit.prefill_chunk_ceiling == 0) return null;
    var touches = false;
    for (edits) |e| touches = touches or isChunkBound(e.key);
    if (!touches) return null;
    const min = chunkRowsOf(stateOf(existing, edits, "prefill_chunk_min") orelse return null) orelse return null;
    if (min <= fit.prefill_chunk_ceiling) return null;
    const why = std.fmt.bufPrint(buf, "prefill_chunk_min {d} is above the {d} rows this model's prefill width can reach; lower prefill_chunk_min", .{ min, fit.prefill_chunk_ceiling }) catch "prefill_chunk_min is above the rows this model's prefill width can reach";
    return .{ .key = "prefill_chunk_min", .why = why };
}

/// A chunk bound's rows, from the integer or choice spelling the file may hold; null for anything else.
fn chunkRowsOf(v: std.json.Value) ?u32 {
    const text = chunkChoice(v) orelse return null;
    return std.fmt.parseInt(u32, text, 10) catch null;
}

/// A key's value once `edits` land on `existing`; null = unset.
fn stateOf(existing: ?std.json.ObjectMap, edits: []const Edit, key: []const u8) ?std.json.Value {
    for (edits) |e| if (std.mem.eql(u8, e.key, key)) return e.value;
    if (existing) |o| if (o.get(key)) |v| return if (v == .null) null else v;
    return null;
}

/// The one stored spelling of a value, for a key that has several (`kv_quant`: 0, 16, "16" and "off" are one choice).
pub fn canonicalValue(spec: KeySpec, v: std.json.Value) std.json.Value {
    if (spec.normalize) |norm| if (norm(v)) |text| return .{ .string = text };
    if (spec.allow_number) switch (v) {
        .integer => |i| if (i == 0) return .{ .string = "off" },
        .float => |f| if (f == 0) return .{ .string = "off" },
        else => {},
    };
    if (spec.kind == .number and spec.max_decimals == null) switch (v) {
        .float => |f| if (f == 0) return .{ .integer = 0 },
        .number_string => |s| if (std.fmt.parseFloat(f64, s)) |f| {
            return if (f == 0) .{ .integer = 0 } else .{ .float = f };
        } else |_| {},
        else => {},
    };
    return v;
}

/// Is `v` a value the key takes? A `choice` with no list (models_dir) takes an absolute path.
pub fn validate(spec: KeySpec, v: std.json.Value) EditError!void {
    switch (spec.kind) {
        .bool => if (v != .bool) return error.InvalidSetting,
        .int => switch (v) {
            .integer => |i| {
                if (std.mem.eql(u8, spec.name, "default_compact_pct")) {
                    if (!settings_schema.isValidBoardCompactPct(i)) return error.InvalidSetting;
                    return;
                }
                if (@as(f64, @floatFromInt(i)) < spec.min or @as(f64, @floatFromInt(i)) > spec.max) return error.InvalidSetting;
            },
            else => return error.InvalidSetting,
        },
        .string => switch (v) {
            .string => |s| if (!settings_schema.isValidFastModelId(s)) return error.InvalidSetting,
            else => return error.InvalidSetting,
        },
        .number => {
            if (spec.max_decimals) |d| {
                if (d == 1) {
                    const min_tenths: u32 = @intFromFloat(@round(spec.min * 10.0));
                    const max_tenths: u32 = @intFromFloat(@round(spec.max * 10.0));
                    if (parseTenthsJson(v, min_tenths, max_tenths) == null) return error.InvalidSetting;
                    return;
                }
                const scale: f64 = @floatFromInt(std.math.powi(u64, 10, d) catch return error.InvalidSetting);
                const min_scaled: u64 = @intFromFloat(@round(spec.min * scale));
                const max_scaled: u64 = @intFromFloat(@round(spec.max * scale));
                if (settings_schema.parseScaledDecimalJson(v, min_scaled, max_scaled, d) == null) return error.InvalidSetting;
                return;
            }
            const x: f64 = switch (v) {
                .integer => |i| @floatFromInt(i),
                .float => |f| f,
                .number_string => |s| std.fmt.parseFloat(f64, s) catch return error.InvalidSetting,
                else => return error.InvalidSetting,
            };
            const below_min = if (spec.min_exclusive)
                x <= spec.min or @as(f32, @floatCast(x)) <= @as(f32, @floatCast(spec.min))
            else
                x < spec.min;
            if (!std.math.isFinite(x) or below_min or x > spec.max) return error.InvalidSetting;
        },
        .choice => {
            if (spec.allow_number) switch (v) {
                .integer => |i| {
                    const x: f64 = @floatFromInt(i);
                    if (x < spec.min or x > spec.max) return error.InvalidSetting;
                    return;
                },
                .float => |f| {
                    if (!std.math.isFinite(f) or f < spec.min or f > spec.max) return error.InvalidSetting;
                    return;
                },
                else => {},
            };
            const text: []const u8 = if (spec.normalize) |norm| (norm(v) orelse return error.InvalidSetting) else switch (v) {
                .string => |t| t,
                else => return error.InvalidSetting,
            };
            if (spec.choices.len == 0) {
                if (std.mem.eql(u8, spec.name, "workspace_root")) {
                    if (!settings_schema.isValidWorkspaceRootSyntax(text)) return error.InvalidSetting;
                    return;
                }
                if (text.len == 0 or text.len > std.fs.max_path_bytes or !std.fs.path.isAbsolute(text)) return error.InvalidSetting;
                return;
            }
            for (spec.choices) |c| if (std.mem.eql(u8, c, text)) return;
            return error.InvalidSetting;
        },
    }
}

pub const Edit = struct {
    key: []const u8,
    /// Null removes the key.
    value: ?std.json.Value,
};

var write_mu: std.Io.Mutex = .init;

/// Held by an edit that reads the file, merges into it and writes it (`writeSectionsLocked`), so no other write lands between.
pub fn lockWrites(io: std.Io) void {
    write_mu.lockUncancelable(io);
}

pub fn unlockWrites(io: std.Io) void {
    write_mu.unlock(io);
}

pub const SectionEdits = struct {
    section: []const u8,
    /// Optional nested object key under `section` (e.g. `"board"` under `"server"`).
    /// When set, edits merge into that nested object and remove it when emptied.
    subsection: ?[]const u8 = null,
    edits: []const Edit,
};

/// Applies `edits` to the object keyed `section` (a model path, or `server_section`) and rewrites the file through a
/// temp file and a rename. Keys and sections it does not touch are kept as they are; an emptied section goes.
pub fn writeEdits(alloc: std.mem.Allocator, io: std.Io, link_path: []const u8, section: []const u8, edits: []const Edit) !void {
    lockWrites(io);
    defer unlockWrites(io);
    return writeSectionsLocked(alloc, io, link_path, &.{.{ .section = section, .edits = edits }});
}

/// `writeEdits` over several sections in one rewrite; the caller holds `lockWrites`.
pub fn writeSectionsLocked(alloc: std.mem.Allocator, io: std.Io, link_path: []const u8, sections: []const SectionEdits) !void {
    if (link_path.len == 0) return error.HomeNotSet;
    if (!std.fs.path.isAbsolute(link_path)) return error.InvalidSettingsPath;
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // A rename onto a symlink replaces the link, so the write goes to the file it points at.
    const path: []const u8 = std.Io.Dir.cwd().realPathFileAlloc(io, link_path, arena) catch link_path;
    if (!std.fs.path.isAbsolute(path)) return error.InvalidSettingsPath;

    const existing = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    var root: std.json.ObjectMap = .empty;
    if (existing) |body| {
        const tree = std.json.parseFromSliceLeaky(std.json.Value, arena, body, .{}) catch return error.MalformedSettingsFile;
        if (tree != .object) return error.MalformedSettingsFile;
        root = tree.object;
    }
    for (sections) |one| {
        // The editor edits the key the loader reads; a snapshot's new section is keyed by its repo id.
        var id_buf: [std.fs.max_path_bytes]u8 = undefined;
        const key = sectionKey(root, one.section) orelse if (hfRepoKey(&id_buf, one.section)) |id| try arena.dupe(u8, id) else one.section;
        var sec: std.json.ObjectMap = if (root.get(key)) |v| (if (v == .object) v.object else .empty) else .empty;
        if (one.subsection) |sub_key| {
            var sub: std.json.ObjectMap = if (sec.get(sub_key)) |v| (if (v == .object) v.object else .empty) else .empty;
            for (one.edits) |e| {
                if (e.value) |v| {
                    try sub.put(arena, try arena.dupe(u8, e.key), v);
                } else {
                    _ = sub.orderedRemove(e.key);
                }
            }
            if (sub.count() == 0) {
                _ = sec.orderedRemove(sub_key);
            } else {
                try sec.put(arena, try arena.dupe(u8, sub_key), .{ .object = sub });
            }
        } else {
            for (one.edits) |e| {
                if (e.value) |v| {
                    try sec.put(arena, try arena.dupe(u8, e.key), v);
                } else {
                    _ = sec.orderedRemove(e.key);
                }
            }
        }
        if (sec.count() == 0) {
            _ = root.orderedRemove(key);
        } else {
            try root.put(arena, key, .{ .object = sec });
        }
    }
    const out = try std.json.Stringify.valueAlloc(arena, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });

    if (std.fs.path.dirname(path)) |dir| try io_util.makeDirPath(io, dir);
    const tmp = try std.fmt.allocPrint(arena, "{s}.tmp{d}", .{ path, std.c.getpid() });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = out });
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
    try std.Io.Dir.renameAbsolute(tmp, path, io);
}

/// Removes a deleted model's saved override section (matching `trimSlash(section)`) from `link_path` if present.
/// Never creates the settings file when absent, never rewrites it when no matching section exists, and refuses
/// non-absolute section keys (so `"server"` or other non-model sections are never touched).
pub fn removeModelSectionIfPresent(alloc: std.mem.Allocator, io: std.Io, link_path: []const u8, section: []const u8) !bool {
    if (link_path.len == 0 or !std.fs.path.isAbsolute(link_path)) return false;
    const want = trimSlash(section);
    if (want.len == 0 or !std.fs.path.isAbsolute(want)) return false;
    lockWrites(io);
    defer unlockWrites(io);

    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const path: []const u8 = std.Io.Dir.cwd().realPathFileAlloc(io, link_path, arena) catch link_path;
    if (!std.fs.path.isAbsolute(path)) return false;

    const existing = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1 << 20)) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    const tree = std.json.parseFromSliceLeaky(std.json.Value, arena, existing, .{}) catch return error.MalformedSettingsFile;
    if (tree != .object) return error.MalformedSettingsFile;
    var root = tree.object;

    var removed = false;
    var to_remove: std.ArrayList([]const u8) = .empty;
    for (root.keys()) |k| {
        if (std.mem.eql(u8, trimSlash(k), want)) try to_remove.append(arena, k);
    }
    for (to_remove.items) |k| {
        if (root.orderedRemove(k)) removed = true;
    }
    if (!removed) return false;

    const out = try std.json.Stringify.valueAlloc(arena, std.json.Value{ .object = root }, .{ .whitespace = .indent_2 });
    if (std.fs.path.dirname(path)) |dir| try io_util.makeDirPath(io, dir);
    const tmp = try std.fmt.allocPrint(arena, "{s}.tmp{d}", .{ path, std.c.getpid() });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = out });
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
    try std.Io.Dir.renameAbsolute(tmp, path, io);
    return true;
}

/// Persisted MCP Board settings under `"server"."board"` in `model-settings.json`.
pub const Board = struct {
    enabled: ?bool = null,
    /// Optional fast model ID for background compaction; borrows from `Settings`.
    fast_model: ?[]const u8 = null,
    /// Optional workspace root directory for MCP tools & workers (`~/.sushi/workspace` when unset); borrows from `Settings`.
    workspace_root: ?[]const u8 = null,
    /// Auto-compaction context threshold percentage: `0` (off) or `50..98` (default `90`).
    default_compact_pct: ?u8 = null,
    /// Default turn cap for spawned board workers: `1..256` (default `96`).
    default_max_turns: ?u16 = null,
    /// Per-turn thinking byte cap. Zero leaves only loop detection enabled.
    thinking_watchdog_chars: ?usize = null,
    /// Default access mode for spawned board workers (`read_only` | `full_access`; default `read_only`).
    default_access: ?BoardAccess = null,

    pub fn isEmpty(b: Board) bool {
        return b.enabled == null and b.fast_model == null and b.workspace_root == null and
            b.default_compact_pct == null and b.default_max_turns == null and
            b.thinking_watchdog_chars == null and b.default_access == null;
    }
};

pub const Server = struct {
    models_dir: ?[]const u8 = null,
    prefix_cache_disk_gb: ?u32 = null,
    /// Server-wide RAM prefix-cache budget in tenths of GiB (`0` = off, null = default off).
    prefix_cache_mem_tenths: ?u32 = null,
    /// The automatic sushi release check; null = the file says nothing.
    update_check: ?bool = null,
    /// The automatic pack revision check.
    pack_update_check: ?bool = null,
    /// Load a model without the free-memory check; null = the file says nothing (check on).
    skip_mem_preflight: ?bool = null,
    /// The port a server binds and the clients target without `--port`.
    port: ?u16 = null,
    /// Optional loopback HTTP MCP listener port (`0` = off [default]; `1..65535` = enabled).
    mcp_port: ?u16 = null,
    max_request_mb: ?u32 = null,
    /// GiB kept unplanned under the wired GPU limit (`--wired-margin-gib` outranks it).
    wired_margin_gib: ?u32 = null,
    /// Continue once a reply whose turn ends inside its thought; null = the file says nothing (on).
    continue_after_thought: ?bool = null,
    /// Requests of one model that run at once, for every model without a `max_concurrent` of its own.
    max_concurrent: ?u32 = null,
    /// Also discover models already downloaded into the Hugging Face Hub cache (read-only); null = off.
    hf_cache: ?bool = null,
    /// Output script suppression mode (`off` | `cjk`); null = off.
    ban_script: ?script_ban.Script = null,
    /// SSD KV-offload mode (`off` | `on`); null = `off`.
    kv_offload: ?kv_offload_types.Mode = null,
    /// Absolute directory that holds the KV-offload `kvp/` sidecars; null = under the prefix-cache disk dir.
    kv_offload_dir: ?[]const u8 = null,
    /// Parallel multi-connection download count (`1..16`; default `2`).
    download_connections: ?u8 = null,
    /// MCP Board settings (`server.board.*`).
    board: Board = .{},
};

/// Output script suppression: `--ban-script` > `server.ban_script` > `off`.
pub fn banScript(flag: ?script_ban.Script, file: ?script_ban.Script) setting_source.Setting(script_ban.Script) {
    return setting_source.resolve(script_ban.Script, flag, file, .off);
}

/// SSD KV-offload mode: `--kv-offload` > `server.kv_offload` > `off`.
pub fn kvOffloadMode(flag: ?kv_offload_types.Mode, file: ?kv_offload_types.Mode) setting_source.Setting(kv_offload_types.Mode) {
    return setting_source.resolve(kv_offload_types.Mode, flag, file, .off);
}

/// The resolved offload `Config` handed to billing/load (`dir` borrows from the arguments).
pub fn kvOffloadConfig(mode: kv_offload_types.Mode, dir: ?[]const u8) kv_offload_types.Config {
    return .{ .mode = mode, .dir = dir };
}

/// An automatic network look is on unless `--no-update-check` or the file turns it off.
pub fn autoCheck(no_update_check: bool, file: ?bool) setting_source.Setting(bool) {
    return setting_source.resolve(bool, if (no_update_check) false else null, file, true);
}

/// The load-time memory check runs unless `--skip-mem-preflight` or the file turns it off.
pub fn skipMemPreflight(flag: bool, file: ?bool) setting_source.Setting(bool) {
    return setting_source.resolve(bool, if (flag) true else null, file, false);
}

/// The Hugging Face Hub cache is only scanned when `--hf-cache` or `server.hf_cache` opts in; off by default.
pub fn hfCache(flag: bool, file: ?bool) setting_source.Setting(bool) {
    return setting_source.resolve(bool, if (flag) true else null, file, false);
}

/// A reply whose turn ends inside its thought is continued unless `--no-continue-after-thought` or the file turns it off.
pub fn continueAfterThought(no_flag: bool, file: ?bool) setting_source.Setting(bool) {
    return setting_source.resolve(bool, if (no_flag) false else null, file, true);
}

/// The file's `"server"` section. `models_dir` borrows from `self`.
pub fn server(self: *const Settings) Server {
    const p = self.parsed orelse return .{};
    const root = switch (p.value) {
        .object => |o| o,
        else => return .{},
    };
    const sec = switch (root.get(server_section) orelse return .{}) {
        .object => |o| o,
        else => return .{},
    };
    var out: Server = .{};
    inline for (@typeInfo(Server).@"struct".field_names, @typeInfo(Server).@"struct".field_types) |fname, FieldT| {
        if (comptime settings_schema.findByStructField(&server_keys, fname)) |spec| {
            if (sec.get(spec.name)) |val| {
                if (comptime std.mem.eql(u8, spec.name, "models_dir")) {
                    if (val == .string and std.fs.path.isAbsolute(val.string)) out.models_dir = val.string;
                } else if (comptime std.mem.eql(u8, spec.name, "prefix_cache_mem_gb")) {
                    if (parsePrefixCacheMemJsonTenths(val)) |tenths| out.prefix_cache_mem_tenths = tenths;
                } else if (comptime std.mem.eql(u8, spec.name, "port")) {
                    out.port = default_port.fromValue(val);
                } else if (comptime std.mem.eql(u8, spec.name, "ban_script")) {
                    if (val == .string) out.ban_script = script_ban.Script.parse(val.string);
                } else if (comptime std.mem.eql(u8, spec.name, "kv_offload")) {
                    if (val == .string) out.kv_offload = settings_schema.parseKvOffloadMode(val.string);
                } else if (comptime std.mem.eql(u8, spec.name, "kv_offload_dir")) {
                    if (val == .string and std.fs.path.isAbsolute(val.string)) out.kv_offload_dir = val.string;
                } else if (comptime FieldT == ?bool) {
                    if (val == .bool) @field(out, fname) = val.bool;
                } else {
                    const IntT = @typeInfo(FieldT).optional.child;
                    if (validate(spec, val)) |_| {
                        @field(out, fname) = std.math.cast(IntT, val.integer);
                    } else |_| {}
                }
            }
        }
    }
    if (sec.get(board_subsection)) |bv| if (bv == .object) {
        out.board = boardFromObject(bv.object);
    };
    return out;
}

fn boardFromObject(obj: std.json.ObjectMap) Board {
    var b: Board = .{};
    if (obj.get("enabled")) |v| if (v == .bool) {
        b.enabled = v.bool;
    };
    if (obj.get("fast_model")) |v| {
        b.fast_model = settings_schema.parseFastModelJson(v);
    }
    if (obj.get("workspace_root")) |v| {
        b.workspace_root = settings_schema.parseWorkspaceRootJson(v);
    }
    if (obj.get("default_compact_pct")) |v| {
        b.default_compact_pct = settings_schema.parseBoardCompactPctJson(v);
    }
    if (obj.get("thinking_watchdog_chars")) |v| {
        b.thinking_watchdog_chars = settings_schema.parseBoardThinkingWatchdogJson(v);
    }
    if (obj.get("default_max_turns")) |v| {
        b.default_max_turns = settings_schema.parseBoardMaxTurnsJson(v);
    }
    if (obj.get("default_access")) |v| {
        b.default_access = settings_schema.parseBoardAccessJson(v);
    }
    return b;
}

/// The raw per-model object (for the editor), or null.
pub fn modelObject(self: *const Settings, model_path: []const u8) ?std.json.ObjectMap {
    const p = self.parsed orelse return null;
    const root = switch (p.value) {
        .object => |o| o,
        else => return null,
    };
    return switch (root.get(sectionKey(root, model_path) orelse return null).?) {
        .object => |o| o,
        else => null,
    };
}

/// The family's effort table as the file holds it, checked as a load checks it: a bad field or a default left
/// unoffered is skipped, each with a log line when `log_problems`.
pub fn effortEdits(file: *const Settings, f: effort.Family, log_problems: bool) effort.Edits {
    const p = file.parsed orelse return .{};
    if (p.value != .object) return .{};
    var buf: [64]u8 = undefined;
    const v = p.value.object.get(effort.sectionName(&buf, f)) orelse return .{};
    const read = effort.parseSection(f, v, log_problems).edits;
    const kept = effort.servable(f, read);
    if (log_problems and !std.meta.eql(kept, read)) log.warn("[effort] model-settings.json effort:{s}: the default word must be offered; the edit that unoffered it is ignored\n", .{@tagName(f)});
    return effort.normalize(f, kept);
}

/// Publishes every family's table from the file: what a start serves until a settings save replaces it.
pub fn publishEffortTables(file: *const Settings) void {
    for (effort.families) |f| {
        const e = effortEdits(file, f, true);
        effort.publish(f, e);
        if (!std.meta.eql(e, effort.Edits{})) log.info("[effort] {s}: table from model-settings.json\n", .{@tagName(f)});
    }
}

/// Reads the default settings file and publishes its effort tables.
pub fn loadEffortTables(alloc: std.mem.Allocator, io: std.Io) void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var s = load(alloc, io, defaultPath(&buf));
    defer s.deinit();
    if (s.parsed) |p| if (p.value == .object) if (p.value.object.get(server_section)) |sec| if (sec == .object) {
        _ = warnRejected(server_section, sec.object, &server_keys);
        if (sec.object.get(board_subsection)) |b| if (b == .object) {
            _ = warnRejected("server.board", b.object, &board_keys);
        };
    };
    publishEffortTables(&s);
}

/// A launch flag that pins a key: set by `main.zig` once the arguments are parsed, read by the settings API.
pub const Lock = struct {
    set: bool = false,
    buf: [std.fs.max_path_bytes]u8 = undefined,
    len: u16 = 0,

    pub fn pin(self: *Lock, comptime fmt: []const u8, args: anytype) void {
        self.set = true;
        var w: std.Io.Writer = .fixed(&self.buf);
        w.print(fmt, args) catch {};
        self.len = @intCast(w.end);
    }

    pub fn text(self: *const Lock) []const u8 {
        return self.buf[0..self.len];
    }
};

/// A byte count in the launch flag's own size syntax (`512MB`), so it reads back as typed.
pub fn sizeText(buf: []u8, bytes: u64) []const u8 {
    const units = [_]struct { suffix: []const u8, size: u64 }{ .{ .suffix = "GB", .size = 1 << 30 }, .{ .suffix = "MB", .size = 1 << 20 }, .{ .suffix = "KB", .size = 1 << 10 } };
    if (bytes == 0) return "0";
    for (units) |u| if (bytes % u.size == 0) return std.fmt.bufPrint(buf, "{d}{s}", .{ bytes / u.size, u.suffix }) catch "";
    return std.fmt.bufPrint(buf, "{d}B", .{bytes}) catch "";
}

pub const LaunchLocks = struct {
    models: [model_keys.len]Lock = @splat(.{}),
    models_dir: Lock = .{},
    prefix_cache_disk_gb: Lock = .{},
    prefix_cache_mem_gb: Lock = .{},
    update_check: Lock = .{},
    pack_update_check: Lock = .{},
    skip_mem_preflight: Lock = .{},
    port: Lock = .{},
    mcp_port: Lock = .{},
    wired_margin_gib: Lock = .{},
    continue_after_thought: Lock = .{},
    max_concurrent: Lock = .{},
    hf_cache: Lock = .{},
    ban_script: Lock = .{},
    kv_offload: Lock = .{},
    kv_offload_dir: Lock = .{},
    fast_model: Lock = .{},
    mcp_root: Lock = .{},

    pub fn model(self: *const LaunchLocks, name: []const u8) ?*const Lock {
        for (model_keys, 0..) |k, i| if (std.mem.eql(u8, k.name, name)) return &self.models[i];
        return null;
    }

    pub fn modelMut(self: *LaunchLocks, comptime name: []const u8) *Lock {
        return &self.models[comptime settings_schema.modelKeyIndex(name)];
    }
};

pub var launch_locks: LaunchLocks = .{};

test "model_settings: the editor accepts exactly the values the loader applies" {
    const t = std.testing;
    const cases = [_]struct { key: []const u8, body: []const u8 }{
        .{ .key = "ssd_budget_gb", .body = "600" },
        .{ .key = "ssd_budget_gb", .body = "512" },
        .{ .key = "ssd_budget_gb", .body = "0" },
        .{ .key = "ssd_prefetch", .body = "101" },
        .{ .key = "ctx_size", .body = "0" },
        .{ .key = "kv_quant", .body = "\"16\"" },
        .{ .key = "kv_quant", .body = "\"0\"" },
        .{ .key = "kv_quant", .body = "16" },
        .{ .key = "kv_quant", .body = "0" },
        .{ .key = "kv_quant", .body = "\"5\"" },
        .{ .key = "mtp", .body = "1" },
    };
    for (cases) |c| {
        const doc = try std.fmt.allocPrint(t.allocator, "{{\"/m/a\":{{\"{s}\":{s}}}}}", .{ c.key, c.body });
        defer t.allocator.free(doc);
        var s = try parse(t.allocator, doc);
        defer s.deinit();
        const value = s.parsed.?.value.object.get("/m/a").?.object.get(c.key).?;
        const editor = if (validate(findKey(&model_keys, c.key).?, value)) true else |_| false;
        try t.expectEqual(!s.lookup("/m/a").isEmpty(), editor);
    }
}

test "model_settings: applies: a key shows only for a model the loader would honour it on" {
    const t = std.testing;
    const dsv: Fit = .{ .arch = "prefetcher", .prefetch = true, .streams_experts = true, .has_vision = true };
    try t.expect(!applies("kv_quant", dsv));
    for ([_][]const u8{ "ssd_budget_gb", "ssd_prefetch", "vision", "mtp", "ctx_size", "preserve_thinking" }) |k| try t.expect(applies(k, dsv));

    const resident: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false };
    for ([_][]const u8{ "ssd_budget_gb", "ssd_prefetch", "vision" }) |k| try t.expect(!applies(k, resident));
    for ([_][]const u8{ "kv_quant", "mtp", "ctx_size" }) |k| try t.expect(applies(k, resident));

    const qwen_streamed: Fit = .{ .arch = "qwen4_exp", .streams_experts = true, .has_vision = true };
    try t.expect(applies("ssd_budget_gb", qwen_streamed));
    try t.expect(!applies("ssd_prefetch", qwen_streamed));
    for (model_keys) |k| _ = applies(k.name, dsv);
}

test "model_settings: kv_quant is stored as its choice name whatever spelling the request used" {
    const spec = findKey(&model_keys, "kv_quant").?;
    const t = std.testing;
    try t.expectEqualStrings("off", canonicalValue(spec, .{ .integer = 0 }).string);
    try t.expectEqualStrings("off", canonicalValue(spec, .{ .integer = 16 }).string);
    try t.expectEqualStrings("off", canonicalValue(spec, .{ .string = "16" }).string);
    try t.expectEqualStrings("8", canonicalValue(spec, .{ .integer = 8 }).string);
    try t.expectEqualStrings("4", canonicalValue(spec, .{ .string = "4" }).string);
    try t.expectEqual(@as(i64, 5), canonicalValue(findKey(&model_keys, "ssd_prefetch").?, .{ .integer = 5 }).integer);
}

test "model_settings: a launch lock keeps a long path whole" {
    var long: [100]u8 = undefined;
    @memset(&long, 'a');
    var l: Lock = .{};
    l.pin("{s}", .{@as([]const u8, &long)});
    try std.testing.expect(l.set);
    try std.testing.expectEqualStrings(&long, l.text());
}

test "model_settings: sizeText reads back in the flag's own syntax, sub-GB sizes included" {
    var b: [32]u8 = undefined;
    try std.testing.expectEqualStrings("40GB", sizeText(&b, 40 << 30));
    try std.testing.expectEqualStrings("512MB", sizeText(&b, 512 << 20));
    try std.testing.expectEqualStrings("1500MB", sizeText(&b, 1500 << 20));
    try std.testing.expectEqualStrings("3KB", sizeText(&b, 3 << 10));
    try std.testing.expectEqualStrings("1000B", sizeText(&b, 1000));
    try std.testing.expectEqualStrings("0", sizeText(&b, 0));
}

test "model_settings: parse + lookup with and without trailing slash" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a/": {"ctx_size": 65536, "kv_quant": "8", "mtp": false}, "/m/b": {"kv_quant": 4}, "/m/c": {"kv_quant": "6"}}
    );
    defer s.deinit();
    const a = s.lookup("/m/a");
    try std.testing.expectEqual(@as(?u32, 65536), a.ctx_size);
    try std.testing.expectEqual(@as(u8, 8), a.kv_quant.?.bits);
    try std.testing.expectEqual(@as(?bool, false), a.mtp);
    const b = s.lookup("/m/b/");
    try std.testing.expectEqual(@as(?u32, null), b.ctx_size);
    try std.testing.expectEqual(@as(u8, 4), b.kv_quant.?.bits);
    try std.testing.expectEqual(@as(?bool, null), b.mtp);
    try std.testing.expectEqual(@as(u8, 6), s.lookup("/m/c").kv_quant.?.bits);
    try std.testing.expect(s.lookup("/m/d").isEmpty());
}

test "model_settings: bad values ignored, bad JSON = empty" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"ctx_size": 0, "kv_quant": "3", "mtp": "yes", "future": 1}}
    );
    defer s.deinit();
    try std.testing.expect(s.lookup("/m/a").isEmpty());
    try expectError(error.SyntaxError, parse(std.testing.allocator, "{nope"));
    var empty = load(std.testing.allocator, std.testing.io, "/nonexistent/model-settings.json");
    defer empty.deinit();
    try std.testing.expect(empty.lookup("/m/a").isEmpty());
}

test "model_settings: ssd_budget_gb rides the same file as the other keys" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"ssd_budget_gb": 60}, "/m/b": {"ssd_budget_gb": 0}, "/m/c": {"ssd_budget_gb": "60"}, "/m/d": {"ctx_size": 4096}}
    );
    defer s.deinit();
    try std.testing.expectEqual(@as(?u32, 60), s.lookup("/m/a").ssd_budget_gb);
    try std.testing.expect(s.lookup("/m/b").isEmpty());
    try std.testing.expect(s.lookup("/m/c").isEmpty());
    try std.testing.expectEqual(@as(?u32, null), s.lookup("/m/d").ssd_budget_gb);
    try std.testing.expect(!s.lookup("/m/a").isEmpty());
}

test "model_settings: ssd_prefetch is 0..100, a zero is a setting" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"ssd_prefetch": 40}, "/m/b": {"ssd_prefetch": 0}, "/m/c": {"ssd_prefetch": 101}, "/m/d": {"ssd_prefetch": "40"}, "/m/e": {"ssd_prefetch": -1}}
    );
    defer s.deinit();
    try std.testing.expectEqual(@as(?u8, 40), s.lookup("/m/a").ssd_prefetch);
    try std.testing.expectEqual(@as(?u8, 0), s.lookup("/m/b").ssd_prefetch);
    try std.testing.expect(!s.lookup("/m/b").isEmpty());
    for ([_][]const u8{ "/m/c", "/m/d", "/m/e" }) |path| try std.testing.expect(s.lookup(path).isEmpty());
}

test "an explicit --mtp / --no-mtp outranks the per-model mtp, which outranks the default" {
    const t = std.testing;
    const no_mtp = MtpChoice.resolve(false, true, true);
    try t.expect(!no_mtp.on);
    try t.expectEqualStrings("--no-mtp", no_mtp.sourceName());
    try t.expect(!no_mtp.forced());
    const mtp = MtpChoice.resolve(true, false, true);
    try t.expect(mtp.on and mtp.forced());
    try t.expectEqualStrings("--mtp", mtp.sourceName());
    const file = MtpChoice.resolve(null, true, true);
    try t.expect(file.on and file.forced());
    try t.expectEqualStrings("model-settings.json", file.sourceName());
    const engine = MtpChoice.resolve(null, null, true);
    try t.expect(engine.on and !engine.forced());
    try t.expectEqualStrings("default", engine.sourceName());
    try t.expectEqualStrings("off", MtpChoice.resolve(null, false, true).label());
}

test "an explicit --ctx-size outranks the per-model ctx_size; 0 is auto on both sides" {
    const t = std.testing;
    const flag = contextPick(16384, 4096);
    try t.expectEqual(@as(u32, 16384), flag.value);
    try t.expectEqualStrings("--ctx-size", setting_source.sourceLabel(flag.source, "--ctx-size"));
    const file = contextPick(0, 4096);
    try t.expectEqual(@as(u32, 4096), file.value);
    try t.expectEqual(Source.model_settings, file.source);
    const auto = contextPick(0, 0);
    try t.expectEqual(@as(u32, 0), auto.value);
    try t.expectEqual(Source.default, auto.source);
}

test "model_settings: expert_cache_bias takes presets (off|low|medium|high|max) or a number from 0 to 2, anything else is ignored" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"expert_cache_bias": 0.2}, "/m/b": {"expert_cache_bias": 2}, "/m/c": {"expert_cache_bias": 2.5}, "/m/d": {"expert_cache_bias": -0.1}, "/m/e": {"expert_cache_bias": "0.2"}, "/m/f": {"expert_cache_bias": 0}, "/m/g": {"expert_cache_bias": 8}, "/m/off": {"expert_cache_bias": "off"}, "/m/low": {"expert_cache_bias": "low"}, "/m/med_ok": {"expert_cache_bias": "medium"}, "/m/med_bad": {"expert_cache_bias": "med"}, "/m/high": {"expert_cache_bias": "high"}, "/m/max": {"expert_cache_bias": "max"}}
    );
    defer s.deinit();
    try std.testing.expectEqual(@as(?ExpertCacheBias, .{ .raw = 0.2 }), s.lookup("/m/a").expert_cache_bias);
    try std.testing.expectEqual(@as(?ExpertCacheBias, .{ .raw = 2 }), s.lookup("/m/b").expert_cache_bias);
    for ([_][]const u8{ "/m/c", "/m/d", "/m/e", "/m/g", "/m/med_bad" }) |m| try std.testing.expect(s.lookup(m).isEmpty());
    try std.testing.expectEqual(@as(?ExpertCacheBias, .off), s.lookup("/m/f").expert_cache_bias);
    try std.testing.expect(!s.lookup("/m/f").isEmpty());
    try std.testing.expectEqual(@as(?ExpertCacheBias, .{ .preset = .off }), s.lookup("/m/off").expert_cache_bias);
    try std.testing.expectEqual(@as(?ExpertCacheBias, .{ .preset = .low }), s.lookup("/m/low").expert_cache_bias);
    try std.testing.expectEqual(@as(?ExpertCacheBias, .{ .preset = .medium }), s.lookup("/m/med_ok").expert_cache_bias);
    try std.testing.expectEqual(@as(?ExpertCacheBias, .{ .preset = .high }), s.lookup("/m/high").expert_cache_bias);
    try std.testing.expectEqual(@as(?ExpertCacheBias, .{ .preset = .max }), s.lookup("/m/max").expert_cache_bias);
    try std.testing.expectEqual(ExpertCacheBias{ .preset = .auto }, try ExpertCacheBias.parse("auto"));
    try std.testing.expectEqual(@as(?ExpertCacheBias, .{ .preset = .auto }), ExpertCacheBias.fromJsonValue(.{ .string = "auto" }));
    try std.testing.expect(ExpertCacheBias.fromJsonValue(.{ .string = "adaptive" }) == null);
    // A value saved under the old 0 to 8 range is named when the model loads, and its row stays exact.
    var buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings(
        "[model-settings] /m/g: expert_cache_bias 8 is ignored; expected one of off, low, medium, high, max, auto, or a number from 0 to 2",
        rejectionLine(&buf, "/m/g", findKey(&model_keys, "expert_cache_bias").?, .{ .integer = 8 }).?,
    );
    // Numeric 0 canonicalizes to "off", "auto" stays "auto", positive floats stay numeric.
    const spec = findKey(&model_keys, "expert_cache_bias").?;
    try std.testing.expectEqualStrings("off", canonicalValue(spec, .{ .integer = 0 }).string);
    try std.testing.expectEqualStrings("off", canonicalValue(spec, .{ .float = 0.0 }).string);
    try std.testing.expectEqualStrings("auto", canonicalValue(spec, .{ .string = "auto" }).string);
    try validate(spec, .{ .string = "auto" });
    try std.testing.expectEqual(@as(f64, 0.6), canonicalValue(spec, .{ .float = 0.6 }).float);
}

test "model_settings: expert_cache_bias shows only for a pack whose router favours cached experts and whose experts stream" {
    const t = std.testing;
    const dsv: Fit = .{ .arch = "prefetcher", .prefetch = true, .cache_bias = true, .streams_experts = true, .has_vision = true };
    try t.expect(applies("expert_cache_bias", .{ .arch = "hy_v4_flash", .cache_bias = true, .streams_experts = true, .has_vision = true }));
    try t.expect(applies("expert_cache_bias", dsv));
    var bf16_qwen = Fit{ .arch = "qwen4_moe", .cache_bias = true, .stq_experts = false, .streams_experts = true, .has_vision = true };
    try t.expect(applies("expert_cache_bias", bf16_qwen));
    bf16_qwen.streams_experts = false;
    try t.expectEqualStrings("This model does not stream its experts from SSD.", unavailable("expert_cache_bias", bf16_qwen).?);
    var resident = dsv;
    resident.streams_experts = false;
    try t.expectEqualStrings("This model does not stream its experts from SSD.", unavailable("expert_cache_bias", resident).?);
    const qwen: Fit = .{ .arch = "qwen4_exp", .cache_bias = true, .streams_experts = true, .has_vision = true };
    try t.expect(applies("expert_cache_bias", qwen));
    const glm: Fit = .{ .arch = "glm5_next", .streams_experts = true, .has_vision = false };
    try t.expectEqualStrings("This model's router cannot favour the experts already in memory.", unavailable("expert_cache_bias", glm).?);

    // `auto` is rejected on models with `cache_bias = true, cache_bias_auto = false` (Hy4-Flash, Step-5)
    // and accepted on models with `cache_bias_auto = true`.
    const step5_fit: Fit = .{ .arch = "step5_vl", .cache_bias = true, .cache_bias_auto = false, .streams_experts = true, .has_vision = true };
    const dsv_auto: Fit = .{ .arch = "deepseek_v41", .cache_bias = true, .cache_bias_auto = true, .streams_experts = true, .has_vision = true };
    try t.expect(!choiceAllowed("expert_cache_bias", "auto", step5_fit));
    try t.expect(choiceAllowed("expert_cache_bias", "medium", step5_fit));
    try t.expect(choiceAllowed("expert_cache_bias", "auto", dsv_auto));
    var ref_buf: [192]u8 = undefined;
    const ref_step5 = refuseEdits(step5_fit, null, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "auto" } }}, &ref_buf).?;
    try t.expectEqualStrings("expert_cache_bias", ref_step5.key);
    try t.expectEqualStrings("This model's cache bias has no adaptive controller.", ref_step5.why);
    try t.expect(refuseEdits(step5_fit, null, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "medium" } }}, &ref_buf) == null);
    try t.expect(refuseEdits(dsv_auto, null, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "auto" } }}, &ref_buf) == null);
}

test "model_settings: preserve_thinking is a bool, anything else is unset" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"preserve_thinking": false}, "/m/b": {"preserve_thinking": true}, "/m/c": {"preserve_thinking": "off"}}
    );
    defer s.deinit();
    try std.testing.expectEqual(@as(?bool, false), s.lookup("/m/a").preserve_thinking);
    try std.testing.expect(!s.lookup("/m/a").isEmpty());
    try std.testing.expectEqual(@as(?bool, true), s.lookup("/m/b").preserve_thinking);
    try std.testing.expect(s.lookup("/m/c").isEmpty());
}

test "vision: a streamed load leaves the tower off unless --vision or the per-model vision asks; resident keeps it on" {
    const t = std.testing;
    try t.expect(VisionChoice.resolve(null, null, true).on);
    try t.expect(!VisionChoice.resolve(null, null, false).on);
    try t.expectEqualStrings("default", VisionChoice.resolve(null, null, false).sourceName());
    const asked = VisionChoice.resolve(true, null, false);
    try t.expect(asked.on);
    try t.expectEqualStrings("--vision", asked.sourceName());
    const from_file = VisionChoice.resolve(null, true, false);
    try t.expect(from_file.on);
    try t.expectEqualStrings("model-settings.json", from_file.sourceName());
    try t.expect(!VisionChoice.resolve(false, true, true).on);
    try t.expectEqualStrings("--no-vision", VisionChoice.resolve(false, true, true).sourceName());
    try t.expect(!VisionChoice.resolve(null, false, true).on);
}

test "a --x / --no-x pair together is refused; either alone is the flag" {
    const t = std.testing;
    try t.expectEqual(@as(?bool, null), try onOffFlagFrom(false, false));
    try t.expectEqual(@as(?bool, true), try onOffFlagFrom(true, false));
    try t.expectEqual(@as(?bool, false), try onOffFlagFrom(false, true));
    try expectError(error.FlagConflict, onOffFlagFrom(true, true));
}

test "model_settings: vision is a bool, anything else is unset" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"vision": true}, "/m/b": {"vision": false}, "/m/c": {"vision": "on"}}
    );
    defer s.deinit();
    try std.testing.expectEqual(@as(?bool, true), s.lookup("/m/a").vision);
    try std.testing.expect(!s.lookup("/m/a").isEmpty());
    try std.testing.expectEqual(@as(?bool, false), s.lookup("/m/b").vision);
    try std.testing.expect(s.lookup("/m/c").isEmpty());
}

test "model_settings: validate takes the values the loader reads and names the rest" {
    const t = std.testing;
    const ok = [_]struct { k: []const u8, v: std.json.Value }{
        .{ .k = "ctx_size", .v = .{ .integer = 32768 } },
        .{ .k = "kv_quant", .v = .{ .string = "8" } },
        .{ .k = "kv_quant", .v = .{ .integer = 0 } },
        .{ .k = "mtp", .v = .{ .bool = false } },
        .{ .k = "ssd_prefetch", .v = .{ .integer = 0 } },
        .{ .k = "expert_cache_bias", .v = .{ .string = "off" } },
        .{ .k = "expert_cache_bias", .v = .{ .string = "low" } },
        .{ .k = "expert_cache_bias", .v = .{ .string = "medium" } },
        .{ .k = "expert_cache_bias", .v = .{ .string = "high" } },
        .{ .k = "expert_cache_bias", .v = .{ .string = "max" } },
        .{ .k = "expert_cache_bias", .v = .{ .float = 0.2 } },
        .{ .k = "expert_cache_bias", .v = .{ .integer = 2 } },
    };
    for (ok) |c| try validate(findKey(&model_keys, c.k).?, c.v);
    const bad = [_]struct { k: []const u8, v: std.json.Value }{
        .{ .k = "ctx_size", .v = .{ .integer = 0 } },
        .{ .k = "kv_quant", .v = .{ .string = "5" } },
        .{ .k = "mtp", .v = .{ .string = "on" } },
        .{ .k = "ssd_budget_gb", .v = .{ .integer = 513 } },
        .{ .k = "ssd_prefetch", .v = .{ .integer = 101 } },
        .{ .k = "expert_cache_bias", .v = .{ .string = "med" } },
        .{ .k = "expert_cache_bias", .v = .{ .string = "0.2" } },
        .{ .k = "expert_cache_bias", .v = .{ .float = 2.5 } },
        .{ .k = "expert_cache_bias", .v = .{ .integer = 8 } },
        .{ .k = "vision", .v = .{ .integer = 1 } },
    };
    for (bad) |c| try expectError(error.InvalidSetting, validate(findKey(&model_keys, c.k).?, c.v));
    try t.expect(findKey(&model_keys, "logit_bias_file") == null);
    try validate(findKey(&server_keys, "models_dir").?, .{ .string = "/Users/x/models" });
    try expectError(error.InvalidSetting, validate(findKey(&server_keys, "models_dir").?, .{ .string = "models" }));
    try expectError(error.InvalidSetting, validate(findKey(&server_keys, "prefix_cache_disk_gb").?, .{ .integer = -1 }));
}

test "model_settings: the update-check keys are booleans, read from the file, and a launch flag outranks the file" {
    const t = std.testing;
    for ([_][]const u8{ "update_check", "pack_update_check" }) |name| {
        const spec = findKey(&server_keys, name).?;
        try validate(spec, .{ .bool = false });
        try expectError(error.InvalidSetting, validate(spec, .{ .string = "off" }));
        try expectError(error.InvalidSetting, validate(spec, .{ .integer = 0 }));
    }
    var s = try parse(t.allocator, "{\"server\":{\"update_check\":false,\"pack_update_check\":\"no\"}}");
    defer s.deinit();
    try t.expectEqual(@as(?bool, false), server(&s).update_check);
    try t.expectEqual(@as(?bool, null), server(&s).pack_update_check);

    try t.expect(autoCheck(false, null).value);
    try t.expectEqual(Source.default, autoCheck(false, null).source);
    try t.expect(!autoCheck(false, false).value);
    try t.expectEqual(Source.model_settings, autoCheck(false, false).source);
    try t.expect(autoCheck(false, true).value);
    try t.expect(!autoCheck(true, true).value);
    try t.expectEqual(Source.flag, autoCheck(true, true).source);
}

test "model_settings: server request limit reads a bounded MiB value" {
    const t = std.testing;
    for ([_]struct { value: []const u8, want: ?u32 }{
        .{ .value = "1", .want = 1 },
        .{ .value = "1024", .want = 1024 },
        .{ .value = "0", .want = null },
        .{ .value = "1025", .want = null },
        .{ .value = "\"5\"", .want = null },
    }) |c| {
        const text = try std.fmt.allocPrint(t.allocator, "{{\"server\":{{\"max_request_mb\":{s}}}}}", .{c.value});
        defer t.allocator.free(text);
        var file = try parse(t.allocator, text);
        defer file.deinit();
        try t.expectEqual(c.want, server(&file).max_request_mb);
    }
}

test "model_settings: server.wired_margin_gib reads an integer from the lowest to the highest margin the launch flag takes" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 0), default_wired_margin_gib);
    const spec = findKey(&server_keys, "wired_margin_gib").?;
    try t.expectEqual(@as(f64, wired_margin_gib_min), spec.min);
    try t.expectEqual(@as(f64, wired_margin_gib_max), spec.max);
    for ([_]struct { value: []const u8, want: ?u32 }{
        .{ .value = "1", .want = 1 },
        .{ .value = "32", .want = 32 },
        .{ .value = "0", .want = 0 },
        .{ .value = "-1", .want = null },
        .{ .value = "33", .want = null },
        .{ .value = "1.5", .want = null },
        .{ .value = "\"4\"", .want = null },
    }) |c| {
        const text = try std.fmt.allocPrint(t.allocator, "{{\"server\":{{\"wired_margin_gib\":{s}}}}}", .{c.value});
        defer t.allocator.free(text);
        var file = try parse(t.allocator, text);
        defer file.deinit();
        try t.expectEqual(c.want, server(&file).wired_margin_gib);
        try t.expectEqual(c.want != null, if (validate(spec, file.parsed.?.value.object.get("server").?.object.get("wired_margin_gib").?)) true else |_| false);
    }
}

test "model_settings: server.max_concurrent reads a whole number from 1 to the batch width, the default of every model without its own" {
    const t = std.testing;
    for ([_]struct { value: []const u8, want: ?u32 }{
        .{ .value = "1", .want = 1 },
        .{ .value = "3", .want = 3 },
        .{ .value = "0", .want = null },
        .{ .value = "-1", .want = null },
        .{ .value = "2.5", .want = null },
        .{ .value = "\"4\"", .want = null },
        .{ .value = std.fmt.comptimePrint("{d}", .{sched_policy.MAX_BATCH_GROUP}), .want = sched_policy.MAX_BATCH_GROUP },
        .{ .value = std.fmt.comptimePrint("{d}", .{sched_policy.MAX_BATCH_GROUP + 1}), .want = null },
    }) |c| {
        const text = try std.fmt.allocPrint(t.allocator, "{{\"server\":{{\"max_concurrent\":{s}}}}}", .{c.value});
        defer t.allocator.free(text);
        var file = try parse(t.allocator, text);
        defer file.deinit();
        try t.expectEqual(c.want, server(&file).max_concurrent);
        const spec = findKey(&server_keys, "max_concurrent").?;
        try t.expectEqual(c.want != null, if (validate(spec, file.parsed.?.value.object.get("server").?.object.get("max_concurrent").?)) true else |_| false);
    }
    var model_only = try parse(t.allocator, "{\"/m/a\":{\"max_concurrent\":2}}");
    defer model_only.deinit();
    try t.expectEqual(@as(?u32, null), server(&model_only).max_concurrent);
}

test "model_settings: server.skip_mem_preflight is a boolean read from the file, off when absent or mistyped" {
    const t = std.testing;
    const spec = findKey(&server_keys, "skip_mem_preflight").?;
    try validate(spec, .{ .bool = true });
    try expectError(error.InvalidSetting, validate(spec, .{ .string = "on" }));
    var on = try parse(t.allocator, "{\"server\":{\"skip_mem_preflight\":true}}");
    defer on.deinit();
    try t.expectEqual(@as(?bool, true), server(&on).skip_mem_preflight);
    var bad = try parse(t.allocator, "{\"server\":{\"skip_mem_preflight\":1}}");
    defer bad.deinit();
    try t.expectEqual(@as(?bool, null), server(&bad).skip_mem_preflight);
    try t.expect(!launch_locks.skip_mem_preflight.set);
}

test "model_settings: the memory check is skipped when the flag is given or the file says so, and the flag is never overridden" {
    const t = std.testing;
    try t.expect(!skipMemPreflight(false, null).value);
    try t.expectEqual(Source.default, skipMemPreflight(false, null).source);
    try t.expect(skipMemPreflight(false, true).value);
    try t.expectEqual(Source.model_settings, skipMemPreflight(false, true).source);
    try t.expect(!skipMemPreflight(false, false).value);
    try t.expect(skipMemPreflight(true, false).value);
    try t.expectEqual(Source.flag, skipMemPreflight(true, false).source);
}

test "model_settings: writeEdits keeps what it does not touch, round-trips through lookup, and removes an emptied section" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/sub/model-settings.json", .{dir});

    try writeEdits(t.allocator, io, path, "/m/a", &.{
        .{ .key = "kv_quant", .value = .{ .string = "4" } },
        .{ .key = "mtp", .value = .{ .bool = false } },
    });
    try writeEdits(t.allocator, io, path, server_section, &.{
        .{ .key = "prefix_cache_disk_gb", .value = .{ .integer = 40 } },
        .{ .key = "models_dir", .value = .{ .string = "/models" } },
    });
    try writeEdits(t.allocator, io, path, "/m/a", &.{.{ .key = "ctx_size", .value = .{ .integer = 8192 } }});
    {
        var s = load(t.allocator, io, path);
        defer s.deinit();
        const o = s.lookup("/m/a");
        try t.expectEqual(@as(?u32, 8192), o.ctx_size);
        try t.expectEqual(@as(?bool, false), o.mtp);
        try t.expectEqualStrings("4", o.kv_quant.?.wireName());
        try t.expectEqual(@as(?u32, 40), server(&s).prefix_cache_disk_gb);
        try t.expectEqualStrings("/models", server(&s).models_dir.?);
    }
    try writeEdits(t.allocator, io, path, "/m/a", &.{
        .{ .key = "kv_quant", .value = null },
        .{ .key = "mtp", .value = null },
        .{ .key = "ctx_size", .value = null },
    });
    var s = load(t.allocator, io, path);
    defer s.deinit();
    try t.expect(s.lookup("/m/a").isEmpty());
    try t.expect(modelObject(&s, "/m/a") == null);
    try t.expectEqual(@as(?u32, 40), server(&s).prefix_cache_disk_gb);

    try tmp.dir.writeFile(io, .{ .sub_path = "sub/model-settings.json", .data = "[1,2" });
    try expectError(error.MalformedSettingsFile, writeEdits(t.allocator, io, path, "/m/a", &.{.{ .key = "mtp", .value = .{ .bool = true } }}));
}

test "model_settings: limits: each arch and pack variant is offered only what the loader honours" {
    const t = std.testing;
    const latent: Fit = .{ .arch = "a", .streams_experts = false, .has_vision = false, .kv_choices = &.{ "off", "0", "16", "6", "8" }, .serves_mtp = false, .context_cap = 4096 };
    try t.expect(choiceAllowed("kv_quant", "off", latent));
    try t.expect(choiceAllowed("kv_quant", "6", latent));
    try t.expect(choiceAllowed("kv_quant", "8", latent));
    try t.expect(!choiceAllowed("kv_quant", "4", latent));
    try t.expect(choiceAllowed("kv_quant", "4", .{ .arch = "a", .streams_experts = false, .has_vision = false }));
    try t.expect(!applies("mtp", latent));
    try t.expect(limit("mtp", latent).disabled);
    try t.expect(limit("mtp", latent).why.len > 0);
    try t.expectEqual(@as(u32, 4096), limit("ctx_size", latent).max);

    const headless: Fit = .{ .arch = "a", .streams_experts = false, .has_vision = false, .mtp_head = false };
    try t.expect(!applies("mtp", headless));

    const dsv: Fit = .{ .arch = "prefetcher", .prefetch = true, .streams_experts = true, .has_vision = true, .streaming_required = true, .stq_experts = false };
    try t.expect(!applies("ssd_prefetch", dsv));
    try t.expect(applies("mtp", dsv));
    try t.expect(applies("ssd_prefetch", .{ .arch = "prefetcher", .prefetch = true, .streams_experts = true, .has_vision = true }));

    const dropped: Fit = .{ .arch = "a", .streams_experts = true, .has_vision = false, .head_streams = false };
    try t.expectEqualStrings("memory_budget_gb", limit("mtp", dropped).unset[0]);
    try t.expectEqualStrings("weight_budget_gb", limit("mtp", dropped).unset[1]);
    try t.expectEqualStrings("ssd_budget_gb", limit("mtp", dropped).unset[2]);
    try t.expect(limit("mtp", .{ .arch = "a", .streams_experts = true, .has_vision = false }).isEmpty());

    var forced = dropped;
    forced.streaming_required = true;
    try t.expect(!applies("mtp", forced));

    const plain: Fit = .{ .arch = "a", .streams_experts = false, .has_vision = false, .template_preserves_thinking = false };
    try t.expect(!applies("preserve_thinking", plain));
}

test "model_settings: refuseEdits: a value or pair the model cannot honour is refused, a removal or a kept file value never" {
    const t = std.testing;
    var buf: [128]u8 = undefined;
    const latent: Fit = .{ .arch = "a", .streams_experts = false, .has_vision = false, .kv_choices = &.{ "off", "0", "16", "6", "8" }, .serves_mtp = false, .context_cap = 4096 };
    try t.expectEqualStrings("kv_quant", refuseEdits(latent, null, &.{.{ .key = "kv_quant", .value = .{ .string = "4" } }}, &buf).?.key);
    try t.expect(refuseEdits(latent, null, &.{.{ .key = "kv_quant", .value = .{ .string = "6" } }}, &buf) == null);
    try t.expectEqualStrings("mtp", refuseEdits(latent, null, &.{.{ .key = "mtp", .value = .{ .bool = true } }}, &buf).?.key);
    try t.expect(refuseEdits(latent, null, &.{.{ .key = "mtp", .value = null }}, &buf) == null);
    const over = refuseEdits(latent, null, &.{.{ .key = "ctx_size", .value = .{ .integer = 4097 } }}, &buf).?;
    try t.expect(std.mem.indexOf(u8, over.why, "4096") != null);
    try t.expect(refuseEdits(latent, null, &.{.{ .key = "ctx_size", .value = .{ .integer = 4096 } }}, &buf) == null);

    const dropped: Fit = .{ .arch = "a", .streams_experts = true, .has_vision = false, .head_streams = false };
    var file = try parse(t.allocator, "{\"/m\":{\"mtp\":false,\"ssd_budget_gb\":40}}");
    defer file.deinit();
    const held = modelObject(&file, "/m");
    try t.expect(refuseEdits(dropped, held, &.{.{ .key = "ssd_budget_gb", .value = .{ .integer = 50 } }}, &buf) == null);
    try t.expectEqualStrings("mtp", refuseEdits(dropped, held, &.{.{ .key = "mtp", .value = .{ .bool = true } }}, &buf).?.key);
    try t.expect(refuseEdits(dropped, held, &.{ .{ .key = "mtp", .value = .{ .bool = true } }, .{ .key = "ssd_budget_gb", .value = null } }, &buf) == null);
}

test "model_settings: max_tokens is a positive integer the model's window bounds" {
    const t = std.testing;
    var s = try parse(t.allocator,
        \\{"/m/a": {"max_tokens": 4096}, "/m/b": {"max_tokens": 0}, "/m/c": {"max_tokens": -5}, "/m/d": {"max_tokens": "9"}, "/m/e": {"max_tokens": 1.5}}
    );
    defer s.deinit();
    try t.expectEqual(@as(?u32, 4096), s.lookup("/m/a").max_tokens);
    for ([_][]const u8{ "/m/b", "/m/c", "/m/d", "/m/e" }) |m| try t.expectEqual(@as(?u32, null), s.lookup(m).max_tokens);
    const fit: Fit = .{ .arch = "x", .streams_experts = false, .has_vision = false, .context_cap = 65536 };
    try t.expect(applies("max_tokens", fit));
    try t.expectEqual(@as(u32, 65536), limit("max_tokens", fit).max);
    var buf: [128]u8 = undefined;
    const over = refuseEdits(fit, null, &.{.{ .key = "max_tokens", .value = .{ .integer = 65537 } }}, &buf).?;
    try t.expectEqualStrings("max_tokens", over.key);
    try t.expect(refuseEdits(fit, null, &.{.{ .key = "max_tokens", .value = .{ .integer = 65536 } }}, &buf) == null);
    try t.expect((Override{ .max_tokens = 1 }).isEmpty() == false);
}

test "model_settings: temperature, top_p and top_k bounds, parsing, and applies on every arch" {
    const t = std.testing;
    var s = try parse(t.allocator,
        \\{"/m/a": {"temperature": 0, "top_p": 0.95, "top_k": 0}, "/m/b": {"temperature": 0.6, "top_p": 0, "top_k": 40}, "/m/c": {"temperature": 2.5, "top_p": 1.5, "top_k": 1001}, "/m/d": {"temperature": -0.0, "top_p": 1, "top_k": 1000}}
    );
    defer s.deinit();
    // Explicit 0 is a real value (greedy / top-k off), never treated as omitted.
    try t.expectEqual(@as(?f64, 0), s.lookup("/m/a").temperature);
    try t.expectEqual(@as(?f64, 0.95), s.lookup("/m/a").top_p);
    try t.expectEqual(@as(?u32, 0), s.lookup("/m/a").top_k);
    try t.expectEqual(@as(?f64, 0.6), s.lookup("/m/b").temperature);
    try t.expectEqual(@as(?f64, null), s.lookup("/m/b").top_p); // top_p 0 rejected: (0, 1]
    try t.expectEqual(@as(?u32, 40), s.lookup("/m/b").top_k);
    try t.expectEqual(@as(?f64, null), s.lookup("/m/c").temperature);
    try t.expectEqual(@as(?f64, null), s.lookup("/m/c").top_p);
    try t.expectEqual(@as(?u32, null), s.lookup("/m/c").top_k);
    // -0.0 canonicalizes to 0.0 so it never serializes with a sign.
    try t.expectEqual(@as(?f64, 0), s.lookup("/m/d").temperature);
    try t.expect(!std.math.signbit(s.lookup("/m/d").temperature.?));
    try t.expectEqual(@as(?f64, 1), s.lookup("/m/d").top_p);
    try t.expectEqual(@as(?u32, 1000), s.lookup("/m/d").top_k);
    // validate enforces the same bounds the loader applies, including number_string.
    const temp_k = findKey(&model_keys, "temperature").?;
    const top_p_k = findKey(&model_keys, "top_p").?;
    const top_k_k = findKey(&model_keys, "top_k").?;
    try validate(temp_k, .{ .integer = 0 });
    try validate(temp_k, .{ .float = 2 });
    try expectError(error.InvalidSetting, validate(temp_k, .{ .float = 2.01 }));
    try validate(top_p_k, .{ .float = 1 });
    try expectError(error.InvalidSetting, validate(top_p_k, .{ .integer = 0 }));
    try expectError(error.InvalidSetting, validate(top_p_k, .{ .float = 0 }));
    try expectError(error.InvalidSetting, validate(top_p_k, .{ .number_string = "0" }));
    try validate(top_p_k, .{ .number_string = "0.95" });
    try validate(top_k_k, .{ .integer = 0 });
    try expectError(error.InvalidSetting, validate(top_k_k, .{ .integer = 1001 }));
    var ebuf: [160]u8 = undefined;
    try t.expectEqualStrings("a number above 0 and at most 1", expectedText(&ebuf, top_p_k));
    // Like max_tokens and preserve_thinking, all three apply on every architecture.
    const plain: Fit = .{ .arch = "x", .streams_experts = false, .has_vision = false };
    for ([_][]const u8{ "temperature", "top_p", "top_k" }) |k| {
        try t.expect(applies(k, plain));
        try t.expect(!limit(k, plain).disabled);
    }
    try t.expect((Override{ .temperature = 0 }).isEmpty() == false);
    try t.expect((Override{ .top_k = 0 }).isEmpty() == false);
}

test "model_settings: server.port is a whole port from 1 to 65535, anything else is ignored" {
    const t = std.testing;
    for ([_]struct { body: []const u8, want: ?u16 }{
        .{ .body = "{\"server\":{\"port\":8080}}", .want = 8080 },
        .{ .body = "{\"server\":{\"port\":65535}}", .want = 65535 },
        .{ .body = "{\"server\":{\"port\":1}}", .want = 1 },
        .{ .body = "{\"server\":{\"port\":0}}", .want = null },
        .{ .body = "{\"server\":{\"port\":65536}}", .want = null },
        .{ .body = "{\"server\":{\"port\":\"8080\"}}", .want = null },
        .{ .body = "{\"server\":{\"port\":80.5}}", .want = null },
        .{ .body = "{\"server\":{}}", .want = null },
        .{ .body = "{}", .want = null },
    }) |c| {
        var s = try parse(t.allocator, c.body);
        defer s.deinit();
        try t.expectEqual(c.want, server(&s).port);
    }
    const spec = findKey(&server_keys, "port").?;
    try t.expectEqual(@as(f64, 1), spec.min);
    try t.expectEqual(@as(f64, 65535), spec.max);
}

test "model_settings: yarn_factor is 1 (or off/native), 2, or 4 in either spelling, offered and honoured only where the arch reads YaRN" {
    const t = std.testing;
    var s = try parse(t.allocator,
        \\{"/m/a": {"yarn_factor": "4"}, "/m/b": {"yarn_factor": 2}, "/m/n1": {"yarn_factor": 1}, "/m/n2": {"yarn_factor": "1"}, "/m/n3": {"yarn_factor": "off"}, "/m/n4": {"yarn_factor": "native"}, "/m/z": {"yarn_factor": 0}, "/m/neg": {"yarn_factor": -1}, "/m/c": {"yarn_factor": "3"}, "/m/d": {"yarn_factor": 8}, "/m/e": {"yarn_factor": true}, "/m/f": {"yarn_factor": 2.5}, "/m/g": {"yarn_factor": null}}
    );
    defer s.deinit();
    try t.expectEqual(@as(?u8, 4), s.lookup("/m/a").yarn_factor);
    try t.expectEqual(@as(?u8, 2), s.lookup("/m/b").yarn_factor);
    for ([_][]const u8{ "/m/n1", "/m/n2", "/m/n3", "/m/n4" }) |m| try t.expectEqual(@as(?u8, 1), s.lookup(m).yarn_factor);
    for ([_][]const u8{ "/m/z", "/m/neg", "/m/c", "/m/d", "/m/e", "/m/f", "/m/g" }) |m| try t.expectEqual(@as(?u8, null), s.lookup(m).yarn_factor);
    const spec = findKey(&model_keys, "yarn_factor").?;
    try t.expectEqualStrings("1", canonicalValue(spec, .{ .integer = 1 }).string);
    try t.expectEqualStrings("1", canonicalValue(spec, .{ .string = "1" }).string);
    try t.expectEqualStrings("1", canonicalValue(spec, .{ .string = "off" }).string);
    try t.expectEqualStrings("1", canonicalValue(spec, .{ .string = "native" }).string);
    try t.expectEqualStrings("2", canonicalValue(spec, .{ .integer = 2 }).string);
    try t.expectEqualStrings("4", canonicalValue(spec, .{ .integer = 4 }).string);
    try expectError(error.InvalidSetting, validate(spec, .{ .integer = 0 }));
    try expectError(error.InvalidSetting, validate(spec, .{ .integer = -1 }));
    try expectError(error.InvalidSetting, validate(spec, .{ .integer = 3 }));
    try expectError(error.InvalidSetting, validate(spec, .{ .integer = 8 }));
    try expectError(error.InvalidSetting, validate(spec, .{ .string = "0" }));
    try expectError(error.InvalidSetting, validate(spec, .{ .string = "auto" }));

    const qwen: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .reads_yarn = true };
    const other: Fit = .{ .arch = "glm5_next", .streams_experts = false, .has_vision = false, .reads_yarn = false };
    try t.expect(applies("yarn_factor", qwen));
    try t.expect(!applies("yarn_factor", other));
    try t.expect(limit("yarn_factor", other).disabled);
    var buf: [128]u8 = undefined;
    const edit: Edit = .{ .key = "yarn_factor", .value = .{ .string = "2" } };
    try t.expect(refuseEdits(qwen, null, &.{edit}, &buf) == null);
    try t.expect(refuseEdits(qwen, null, &.{.{ .key = "yarn_factor", .value = .{ .string = "1" } }}, &buf) == null);
    const refused = refuseEdits(other, null, &.{edit}, &buf).?;
    try t.expectEqualStrings("yarn_factor", refused.key);
    try t.expect(std.mem.indexOf(u8, refused.why, "YaRN") != null);
    const refused_native = refuseEdits(other, null, &.{.{ .key = "yarn_factor", .value = .{ .string = "1" } }}, &buf).?;
    try t.expectEqualStrings("yarn_factor", refused_native.key);
    try t.expect(refuseEdits(other, null, &.{.{ .key = "yarn_factor", .value = null }}, &buf) == null);
    try t.expect((Override{ .yarn_factor = 1 }).isEmpty() == false);
    try t.expect((Override{ .yarn_factor = 2 }).isEmpty() == false);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model-settings.json", .data = "{\"/m/a\":{\"yarn_factor\":\"2\"},\"/m/off\":{\"yarn_factor\":\"off\"},\"/m/nat\":{\"yarn_factor\":\"native\"},\"/m/one\":{\"yarn_factor\":1}}" });
    var dir_buf: [512]u8 = undefined;
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir_buf[0..try tmp.dir.realPath(t.io, &dir_buf)]});
    try t.expectEqual(@as(?u8, 2), yarnFactorIn(t.allocator, t.io, path, "/m/a"));
    try t.expectEqual(@as(?u8, 1), yarnFactorIn(t.allocator, t.io, path, "/m/off"));
    try t.expectEqual(@as(?u8, 1), yarnFactorIn(t.allocator, t.io, path, "/m/nat"));
    try t.expectEqual(@as(?u8, 1), yarnFactorIn(t.allocator, t.io, path, "/m/one"));
    try t.expectEqual(@as(?u8, null), yarnFactorIn(t.allocator, t.io, path, "/m/b"));
}

test "model_settings: a save that leaves ctx_size above the window the model would have under the resulting settings is refused, naming both" {
    const t = std.testing;
    const fit: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .reads_yarn = true, .context_cap = 262144, .window_native = 262144, .window_default = 262144 };
    var buf: [160]u8 = undefined;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const file = struct {
        fn obj(a: std.mem.Allocator, body: []const u8) std.json.ObjectMap {
            return (std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch unreachable).object;
        }
    }.obj;
    const arena = arena_state.allocator();
    const wide = file(arena, "{\"ctx_size\":1048576,\"yarn_factor\":\"4\"}");

    const dropped = refuseEdits(fit, wide, &.{.{ .key = "yarn_factor", .value = null }}, &buf).?;
    try t.expectEqualStrings("ctx_size", dropped.key);
    try t.expectEqualStrings("ctx_size 1048576 is above the 262144-token window this model has without yarn_factor; lower ctx_size first", dropped.why);

    const halved = refuseEdits(fit, wide, &.{.{ .key = "yarn_factor", .value = .{ .string = "2" } }}, &buf).?;
    try t.expectEqualStrings("ctx_size 1048576 is above the 524288-token window this model has with yarn_factor 2; lower ctx_size first", halved.why);

    const bare = file(arena, "{}");
    const over = refuseEdits(fit, bare, &.{.{ .key = "ctx_size", .value = .{ .integer = 300000 } }}, &buf).?;
    try t.expectEqualStrings("ctx_size 300000 is above the 262144-token window this model has without yarn_factor; lower ctx_size first", over.why);

    // Judged under the resulting settings, not the loaded ones: widening and raising in one save is fine.
    try t.expect(refuseEdits(fit, bare, &.{ .{ .key = "yarn_factor", .value = .{ .string = "4" } }, .{ .key = "ctx_size", .value = .{ .integer = 1048576 } } }, &buf) == null);
    try t.expect(refuseEdits(fit, file(arena, "{\"yarn_factor\":2}"), &.{.{ .key = "ctx_size", .value = .{ .integer = 524288 } }}, &buf) == null);
    try t.expect(refuseEdits(fit, wide, &.{.{ .key = "yarn_factor", .value = .{ .string = "4" } }}, &buf) == null);
    // Removing ctx_size, or saving a key that does not touch either, is never blocked by it.
    try t.expect(refuseEdits(fit, wide, &.{.{ .key = "ctx_size", .value = null }}, &buf) == null);
    try t.expect(refuseEdits(fit, wide, &.{.{ .key = "mtp", .value = .{ .bool = true } }}, &buf) == null);
    // A window the editor cannot know judges nothing.
    const unknown: Fit = .{ .arch = "x", .streams_experts = false, .has_vision = false };
    try t.expect(refuseEdits(unknown, bare, &.{.{ .key = "ctx_size", .value = .{ .integer = 1 << 30 } }}, &buf) == null);

    // A pack that ships YaRN x4 (native 262144, default 1048576): setting yarn_factor="1" shrinks the window back to 262144.
    const yarn_pack: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .reads_yarn = true, .context_cap = 1048576, .window_native = 262144, .window_default = 1048576 };
    try t.expect(refuseEdits(yarn_pack, bare, &.{.{ .key = "ctx_size", .value = .{ .integer = 1048576 } }}, &buf) == null);
    const native_refused = refuseEdits(yarn_pack, file(arena, "{\"ctx_size\":524288}"), &.{.{ .key = "yarn_factor", .value = .{ .string = "1" } }}, &buf).?;
    try t.expectEqualStrings("ctx_size", native_refused.key);
    try t.expectEqualStrings("ctx_size 524288 is above the 262144-token window this model has with yarn_factor 1; lower ctx_size first", native_refused.why);
    // Lowering ctx_size to the native window alongside yarn_factor="1" succeeds; raising past 262144 under yarn_factor="1" is refused.
    try t.expect(refuseEdits(yarn_pack, file(arena, "{\"ctx_size\":524288}"), &.{ .{ .key = "yarn_factor", .value = .{ .string = "1" } }, .{ .key = "ctx_size", .value = .{ .integer = 262144 } } }, &buf) == null);
    const over_native = refuseEdits(yarn_pack, file(arena, "{\"yarn_factor\":\"1\"}"), &.{.{ .key = "ctx_size", .value = .{ .integer = 300000 } }}, &buf).?;
    try t.expectEqualStrings("ctx_size 300000 is above the 262144-token window this model has with yarn_factor 1; lower ctx_size first", over_native.why);
    // --ctx-size above native is refused when setting yarn_factor="1" on a YaRN x4 pack.
    var yarn_pack_flag = yarn_pack;
    yarn_pack_flag.ctx_flag = 524288;
    const flag_native = refuseEdits(yarn_pack_flag, bare, &.{.{ .key = "yarn_factor", .value = .{ .string = "1" } }}, &buf).?;
    try t.expectEqualStrings("yarn_factor", flag_native.key);
    try t.expectEqualStrings("--ctx-size 524288 is above the 262144-token window this model has with yarn_factor 1; lower --ctx-size or raise yarn_factor", flag_native.why);
}

test "a hand-edited value the loader ignores gets one warning naming the model, the key, the value and what it takes" {
    const t = std.testing;
    var buf: [512]u8 = undefined;
    try t.expectEqualStrings(
        "[model-settings] /m/a: mtp \"yes\" is ignored; expected true or false",
        rejectionLine(&buf, "/m/a", findKey(&model_keys, "mtp").?, .{ .string = "yes" }).?,
    );
    try t.expectEqualStrings(
        "[model-settings] /m/a: ctx_size 0 is ignored; expected a whole number from 1 to 4294967295",
        rejectionLine(&buf, "/m/a", findKey(&model_keys, "ctx_size").?, .{ .integer = 0 }).?,
    );
    try t.expectEqualStrings(
        "[model-settings] /m/a: kv_quant \"5\" is ignored; expected one of off, 4, 6, 8",
        rejectionLine(&buf, "/m/a", findKey(&model_keys, "kv_quant").?, .{ .string = "5" }).?,
    );
    try t.expect(rejectionLine(&buf, "/m/a", findKey(&model_keys, "mtp").?, .{ .bool = true }) == null);
    try t.expect(rejectionLine(&buf, "/m/a", findKey(&model_keys, "mtp").?, .null) == null);
}

test "warnRejected counts exactly the keys the loader ignores, in a model section and in the server section" {
    const t = std.testing;
    var s = try parse(t.allocator, "{\"/m/a\":{\"mtp\":\"yes\",\"ctx_size\":0,\"kv_quant\":\"8\",\"vision\":false},\"server\":{\"port\":0,\"update_check\":true}}");
    defer s.deinit();
    try t.expectEqual(@as(usize, 2), warnRejected("/m/a", modelObject(&s, "/m/a").?, &model_keys));
    try t.expectEqual(@as(usize, 1), warnRejected(server_section, s.parsed.?.value.object.get(server_section).?.object, &server_keys));
    try t.expect(s.lookup("/m/a").mtp == null);
    try t.expectEqual(@as(?bool, false), s.lookup("/m/a").vision);
}

test "a removed key in a model section gets one warning naming it, and the rest of the section still loads" {
    const t = std.testing;
    var buf: [512]u8 = undefined;
    try t.expectEqualStrings(
        "[model-settings] /m/a: mtp_greedy_tail is removed and ignored: MTP accepts drafts by the exact rule only; delete the key",
        removedLine(&buf, "/m/a", "mtp_greedy_tail").?,
    );
    try t.expect(std.mem.indexOf(u8, removedLine(&buf, "/m/a", "mtp_acceptance").?, "mtp_acceptance is removed and ignored") != null);
    try t.expect(std.mem.indexOf(u8, removedLine(&buf, "/m/a", "think_penalty").?, "think_penalty is removed and ignored") != null);
    try t.expect(std.mem.indexOf(u8, removedLine(&buf, "/m/a", "logit_bias_file").?, "logit_bias_file is removed and ignored") != null);
    try t.expect(findKey(&model_keys, "think_penalty") == null);
    try t.expect(findKey(&model_keys, "logit_bias_file") == null);
    try t.expect(removedLine(&buf, "/m/a", "ctx_size") == null);
    var s = try parse(t.allocator, "{\"/m/a\":{\"mtp_acceptance\":\"exact\",\"mtp_greedy_tail\":true,\"ctx_size\":4096}}");
    defer s.deinit();
    try t.expectEqual(@as(usize, 2), warnRemoved("/m/a", modelObject(&s, "/m/a").?));
    try t.expectEqual(@as(?u32, 4096), s.lookup("/m/a").ctx_size);
}

test "model_settings: ds41_cooler is a bool, anything else is unset, and the page offers it only where the arch has the engine" {
    const t = std.testing;
    var s = try parse(t.allocator,
        \\{"/m/a": {"ds41_cooler": true}, "/m/b": {"ds41_cooler": false}, "/m/c": {"ds41_cooler": "off"}, "/m/d": {"qwen_cooler": false}}
    );
    defer s.deinit();
    try t.expectEqual(@as(?bool, true), s.lookup("/m/a").ds41_cooler);
    try t.expectEqual(@as(?bool, false), s.lookup("/m/b").ds41_cooler);
    try t.expectEqual(@as(?bool, null), s.lookup("/m/c").ds41_cooler);
    try t.expectEqual(@as(?bool, false), s.lookup("/m/d").qwen_cooler);
    try t.expectEqual(@as(?bool, null), s.lookup("/m/d").ds41_cooler);
    try t.expect(!(Override{ .ds41_cooler = false }).isEmpty());
    try t.expect(!(Override{ .qwen_cooler = false }).isEmpty());
    try t.expect(findKey(&model_keys, "ds41_cooler").?.kind == .bool);
    try t.expect(findKey(&model_keys, "qwen_cooler").?.kind == .bool);
    const ds: Fit = .{ .arch = "deepseek_v41", .streams_experts = true, .has_vision = true, .cooler_setting = "ds41_cooler" };
    const qwen: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .cooler_setting = "qwen_cooler" };
    const glm: Fit = .{ .arch = "glm5_next", .streams_experts = false, .has_vision = false };
    try t.expect(applies("ds41_cooler", ds) and !applies("qwen_cooler", ds));
    try t.expect(applies("qwen_cooler", qwen) and !applies("ds41_cooler", qwen));
    try t.expect(!applies("ds41_cooler", glm) and !applies("qwen_cooler", glm));
    try t.expectEqualStrings("This setting turns Sushi Cooler off for another architecture.", unavailable("ds41_cooler", qwen).?);
    try t.expectEqualStrings("This model has no Sushi Cooler engine to turn off.", unavailable("qwen_cooler", glm).?);
    try t.expect(limit("ds41_cooler", ds).isEmpty());
}

test "model_settings: Sushi Cooler is on unless the flag, else the model's ds41_cooler, turns it off" {
    const t = std.testing;
    const dflt = CoolerChoice.resolve(false, null);
    try t.expect(dflt.on);
    try t.expectEqual(setting_source.Source.default, dflt.source);
    try t.expect(CoolerChoice.resolve(false, true).on);
    const off = CoolerChoice.resolve(false, false);
    try t.expect(!off.on);
    try t.expectEqual(setting_source.Source.model_settings, off.source);
    const flagged = CoolerChoice.resolve(true, true);
    try t.expect(!flagged.on);
    try t.expectEqual(setting_source.Source.flag, flagged.source);
    const opt = .{ .flag = "--ds41-mlx-engine", .setting = "ds41_cooler" };
    try t.expectEqualStrings("--ds41-mlx-engine", flagged.sourceName(opt));
    try t.expectEqualStrings("model-settings.json ds41_cooler", off.sourceName(opt));
}

test "model_settings: prefill_chunk_max and prefill_chunk_min are one of 512, 1024, 2048, 4096, 8192 and 16384 rows on every model, and a save never leaves the min above the max" {
    const t = std.testing;
    var s = try parse(t.allocator,
        \\{"/m/a": {"prefill_chunk_max": 4096, "prefill_chunk_min": 1024}, "/m/b": {"prefill_chunk_max": 0, "prefill_chunk_min": "512"}, "/m/c": {"prefill_chunk_max": "2048"}}
    );
    defer s.deinit();
    try t.expectEqual(@as(?u32, 4096), s.lookup("/m/a").prefill_chunk_max);
    try t.expectEqual(@as(?u32, 1024), s.lookup("/m/a").prefill_chunk_min);
    try t.expectEqual(@as(?u32, null), s.lookup("/m/b").prefill_chunk_max);
    try t.expectEqual(@as(?u32, 512), s.lookup("/m/b").prefill_chunk_min);
    try t.expectEqual(@as(?u32, 2048), s.lookup("/m/c").prefill_chunk_max);
    try t.expect((Override{ .prefill_chunk_min = 512 }).isEmpty() == false);

    const any: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false };
    const spec = findKey(&model_keys, "prefill_chunk_max").?;
    try t.expectEqual(@as(usize, 6), spec.choices.len);
    var buf: [160]u8 = undefined;
    for ([_][]const u8{ "prefill_chunk_max", "prefill_chunk_min" }) |key| {
        try t.expect(applies(key, any));
        try t.expect(limit(key, any).isEmpty());
        const edit: Edit = .{ .key = key, .value = .{ .integer = 2048 } };
        try t.expect(refuseEdits(any, null, &.{edit}, &buf) == null);
        try t.expectEqualStrings("2048", canonicalValue(findKey(&model_keys, key).?, edit.value.?).string);
        for ([_]i64{ 256, 3000, 4095, 8193, 16385, 32768 }) |rows| {
            const off = refuseEdits(any, null, &.{.{ .key = key, .value = .{ .integer = rows } }}, &buf).?;
            try t.expectEqualStrings(key, off.key);
        }
        for ([_]i64{ 512, 1024, 4096, 8192, 16384 }) |rows| try t.expect(refuseEdits(any, null, &.{.{ .key = key, .value = .{ .integer = rows } }}, &buf) == null);
    }
    const min_above = refuseEdits(any, null, &.{ .{ .key = "prefill_chunk_max", .value = .{ .integer = 1024 } }, .{ .key = "prefill_chunk_min", .value = .{ .integer = 2048 } } }, &buf).?;
    try t.expectEqualStrings("prefill_chunk_min", min_above.key);
    try t.expectEqualStrings("prefill_chunk_min 2048 is above prefill_chunk_max 1024; lower the min or raise the max", min_above.why);
    // Judged against what the file keeps: lowering the max under a saved min is refused, equal values force the chunk.
    var existing: std.json.ObjectMap = .empty;
    defer existing.deinit(t.allocator);
    try existing.put(t.allocator, "prefill_chunk_min", .{ .integer = 2048 });
    try t.expect(refuseEdits(any, existing, &.{.{ .key = "prefill_chunk_max", .value = .{ .integer = 1024 } }}, &buf) != null);
    try t.expect(refuseEdits(any, existing, &.{.{ .key = "prefill_chunk_max", .value = .{ .integer = 2048 } }}, &buf) == null);
}

test "model_settings: a max_kv_tokens save is judged against the --ctx-size in force, naming the flag" {
    const t = std.testing;
    const flagged: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .ctx_flag = 65536 };
    var buf: [200]u8 = undefined;
    const low = refuseEdits(flagged, null, &.{.{ .key = "max_kv_tokens", .value = .{ .integer = 4096 } }}, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("max_kv_tokens", low.key);
    try t.expectEqualStrings("--ctx-size 65536 is above this model's max_kv_tokens 4096, the tokens its requests may hold together; lower --ctx-size or raise max_kv_tokens", low.why);
    try t.expect(refuseEdits(flagged, null, &.{.{ .key = "max_kv_tokens", .value = .{ .integer = 65536 } }}, &buf) == null);
    try t.expect(refuseEdits(flagged, null, &.{.{ .key = "max_kv_tokens", .value = null }}, &buf) == null);
    // A save that does not set the budget is not judged by it.
    var existing: std.json.ObjectMap = .empty;
    defer existing.deinit(t.allocator);
    try existing.put(t.allocator, "max_kv_tokens", .{ .integer = 4096 });
    try t.expect(refuseEdits(flagged, existing, &.{.{ .key = "mtp", .value = .{ .bool = true } }}, &buf) == null);
    const bare: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false };
    try t.expect(refuseEdits(bare, null, &.{.{ .key = "max_kv_tokens", .value = .{ .integer = 4096 } }}, &buf) == null);
}

test "model_settings: a save is judged against the --ctx-size in force first, then the file's own ctx_size" {
    const t = std.testing;
    var buf: [256]u8 = undefined;
    var existing: std.json.ObjectMap = .empty;
    defer existing.deinit(t.allocator);
    try existing.put(t.allocator, "ctx_size", .{ .integer = 65536 });
    const lower_cap = [_]Edit{.{ .key = "max_kv_tokens", .value = .{ .integer = 4096 } }};
    // A flag above the new cap is named, never the file's ctx_size the flag outranks.
    const over: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .ctx_flag = 32768 };
    const named = refuseEdits(over, existing, &lower_cap, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("max_kv_tokens", named.key);
    try t.expectEqualStrings("--ctx-size 32768 is above this model's max_kv_tokens 4096, the tokens its requests may hold together; lower --ctx-size or raise max_kv_tokens", named.why);
    // A flag under the cap leaves the file pair, which a later start without the flag would load.
    const under: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .ctx_flag = 2048 };
    const pair = refuseEdits(under, existing, &lower_cap, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("max_kv_tokens", pair.key);
    try t.expectEqualStrings("ctx_size 65536 is above max_kv_tokens 4096, the tokens this model's requests may hold together; lower ctx_size or raise max_kv_tokens", pair.why);

    // The window a yarn_factor save leaves is judged against the flag first as well.
    const yarn: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .reads_yarn = true, .context_cap = 262144, .window_native = 262144, .window_default = 262144, .ctx_flag = 600000 };
    const wide = std.json.Value{ .string = "2" };
    var file: std.json.ObjectMap = .empty;
    defer file.deinit(t.allocator);
    try file.put(t.allocator, "ctx_size", .{ .integer = 1_000_000 });
    try file.put(t.allocator, "yarn_factor", .{ .string = "4" });
    const drop = refuseEdits(yarn, file, &.{.{ .key = "yarn_factor", .value = wide }}, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("yarn_factor", drop.key);
    try t.expectEqualStrings("--ctx-size 600000 is above the 524288-token window this model has with yarn_factor 2; lower --ctx-size or yarn_factor", drop.why);
}

test "model_settings: a save never leaves ctx_size above max_kv_tokens, whichever of the two it edits" {
    const t = std.testing;
    const any: Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false };
    var buf: [200]u8 = undefined;
    const both = refuseEdits(any, null, &.{ .{ .key = "ctx_size", .value = .{ .integer = 8192 } }, .{ .key = "max_kv_tokens", .value = .{ .integer = 4096 } } }, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("ctx_size", both.key);
    try t.expectEqualStrings("ctx_size 8192 is above max_kv_tokens 4096, the tokens this model's requests may hold together; lower ctx_size or raise max_kv_tokens", both.why);
    var existing: std.json.ObjectMap = .empty;
    defer existing.deinit(t.allocator);
    try existing.put(t.allocator, "ctx_size", .{ .integer = 8192 });
    const lowered = refuseEdits(any, existing, &.{.{ .key = "max_kv_tokens", .value = .{ .integer = 4096 } }}, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("max_kv_tokens", lowered.key);
    try t.expect(refuseEdits(any, existing, &.{.{ .key = "max_kv_tokens", .value = .{ .integer = 8192 } }}, &buf) == null);
    try t.expect(refuseEdits(any, existing, &.{.{ .key = "max_kv_tokens", .value = .null }}, &buf) == null);
}

test "model_settings: hf_cache defaults off, honors file setting, and --hf-cache flag outranks both" {
    const t = std.testing;
    try t.expectEqual(false, hfCache(false, null).value);
    try t.expectEqual(Source.default, hfCache(false, null).source);
    try t.expectEqual(true, hfCache(false, true).value);
    try t.expectEqual(Source.model_settings, hfCache(false, true).source);
    try t.expectEqual(false, hfCache(false, false).value);
    try t.expectEqual(Source.model_settings, hfCache(false, false).source);
    try t.expectEqual(true, hfCache(true, false).value);
    try t.expectEqual(Source.flag, hfCache(true, false).source);

    var s = try parse(t.allocator, "{\"server\":{\"hf_cache\":true}}");
    defer s.deinit();
    try t.expectEqual(@as(?bool, true), server(&s).hf_cache);
}

test "model_settings: ban_script defaults off, honors file setting, validates choices, and --ban-script outranks file" {
    const t = std.testing;
    try t.expectEqual(script_ban.Script.off, banScript(null, null).value);
    try t.expectEqual(Source.default, banScript(null, null).source);
    try t.expectEqual(script_ban.Script.cjk, banScript(null, .cjk).value);
    try t.expectEqual(Source.model_settings, banScript(null, .cjk).source);
    try t.expectEqual(script_ban.Script.off, banScript(.off, .cjk).value);
    try t.expectEqual(Source.flag, banScript(.off, .cjk).source);
    try t.expectEqual(script_ban.Script.cjk, banScript(.cjk, .off).value);
    try t.expectEqual(Source.flag, banScript(.cjk, .off).source);

    var s = try parse(t.allocator, "{\"server\":{\"ban_script\":\"cjk\"}}");
    defer s.deinit();
    try t.expectEqual(@as(?script_ban.Script, .cjk), server(&s).ban_script);

    var bad = try parse(t.allocator, "{\"server\":{\"ban_script\":\"latin\"}}");
    defer bad.deinit();
    try t.expectEqual(@as(?script_ban.Script, null), server(&bad).ban_script);

    const spec = findKey(&server_keys, "ban_script").?;
    try validate(spec, .{ .string = "off" });
    try validate(spec, .{ .string = "cjk" });
    try expectError(error.InvalidSetting, validate(spec, .{ .string = "latin" }));
    try expectError(error.InvalidSetting, validate(spec, .{ .bool = true }));
}

test "model_settings: kv_offload keys default to off/unset, honor the file, validate, and flags outrank the file" {
    const t = std.testing;
    try t.expectEqual(kv_offload_types.Mode.off, kvOffloadMode(null, null).value);
    try t.expectEqual(Source.default, kvOffloadMode(null, null).source);
    try t.expectEqual(kv_offload_types.Mode.on, kvOffloadMode(null, .on).value);
    try t.expectEqual(Source.model_settings, kvOffloadMode(null, .on).source);
    try t.expectEqual(kv_offload_types.Mode.off, kvOffloadMode(.off, .on).value);
    try t.expectEqual(Source.flag, kvOffloadMode(.off, .on).source);
    const cfg = kvOffloadConfig(.on, "/x");
    try t.expectEqual(kv_offload_types.Mode.on, cfg.mode);
    try t.expectEqualStrings("/x", cfg.dir.?);

    var s = try parse(t.allocator, "{\"server\":{\"kv_offload\":\"on\",\"kv_offload_dir\":\"/var/kv\"}}");
    defer s.deinit();
    try t.expectEqual(@as(?kv_offload_types.Mode, .on), server(&s).kv_offload);
    try t.expectEqualStrings("/var/kv", server(&s).kv_offload_dir.?);

    var bad = try parse(t.allocator, "{\"server\":{\"kv_offload\":\"maybe\",\"kv_offload_dir\":\"relative\"}}");
    defer bad.deinit();
    try t.expectEqual(@as(?kv_offload_types.Mode, null), server(&bad).kv_offload);
    try t.expectEqual(@as(?[]const u8, null), server(&bad).kv_offload_dir);
    // `auto` and the removed pool-size key are not settings any more.
    var gone = try parse(t.allocator, "{\"server\":{\"kv_offload\":\"auto\",\"kv_offload_ram_gb\":4}}");
    defer gone.deinit();
    try t.expectEqual(@as(?kv_offload_types.Mode, null), server(&gone).kv_offload);
    try t.expect(findKey(&server_keys, "kv_offload_ram_gb") == null);

    const mode_spec = findKey(&server_keys, "kv_offload").?;
    for ([_][]const u8{ "off", "on" }) |w| try validate(mode_spec, .{ .string = w });
    try expectError(error.InvalidSetting, validate(mode_spec, .{ .string = "auto" }));
    try expectError(error.InvalidSetting, validate(mode_spec, .{ .string = "maybe" }));
    try expectError(error.InvalidSetting, validate(mode_spec, .{ .bool = true }));
    const dir_spec = findKey(&server_keys, "kv_offload_dir").?;
    try validate(dir_spec, .{ .string = "/var/kv" });
    try expectError(error.InvalidSetting, validate(dir_spec, .{ .string = "relative/kv" }));
}

test "model_settings: memory_budget_gb and weight_budget_gb compose, reject weight+ssd duplicate, and enforce W <= M" {
    const t = std.testing;
    var s = try parse(t.allocator,
        \\{"/m/a": {"memory_budget_gb": 45.5}, "/m/b": {"memory_budget_gb": 46}, "/m/c": {"memory_budget_gb": 0.5}, "/m/d": {"memory_budget_gb": 512.0}, "/m/e": {"memory_budget_gb": 45.25}, "/m/f": {"memory_budget_gb": 0}, "/m/g": {"memory_budget_gb": 512.1}, "/m/h": {"memory_budget_gb": "45.5"}, "/m/dual": {"memory_budget_gb": 46, "ssd_budget_gb": 41}, "/m/dual_w": {"memory_budget_gb": 46, "weight_budget_gb": 40.5}, "/m/dup_w": {"weight_budget_gb": 40.5, "ssd_budget_gb": 40}, "/m/w_bad": {"weight_budget_gb": 45.25}}
    );
    defer s.deinit();
    try t.expectEqual(@as(?u32, 455), s.lookup("/m/a").memory_budget_gb);
    try t.expect(!s.lookup("/m/a").budget_conflict);
    try t.expectEqual(@as(?u32, 460), s.lookup("/m/b").memory_budget_gb);
    try t.expectEqual(@as(?u32, 5), s.lookup("/m/c").memory_budget_gb);
    try t.expectEqual(@as(?u32, 5120), s.lookup("/m/d").memory_budget_gb);
    for ([_][]const u8{ "/m/e", "/m/f", "/m/g", "/m/h" }) |m| try t.expectEqual(@as(?u32, null), s.lookup(m).memory_budget_gb);
    try t.expectEqual(@as(?u32, null), s.lookup("/m/w_bad").weight_budget_gb);

    // memory_budget_gb + ssd_budget_gb is now allowed (composable).
    const dual = s.lookup("/m/dual");
    try t.expect(!dual.budget_conflict);
    try t.expectEqual(@as(?u32, 460), dual.memory_budget_gb);
    try t.expectEqual(@as(?u32, 41), dual.ssd_budget_gb);

    // memory_budget_gb + weight_budget_gb composes cleanly.
    const dual_w = s.lookup("/m/dual_w");
    try t.expect(!dual_w.budget_conflict);
    try t.expectEqual(@as(?u32, 460), dual_w.memory_budget_gb);
    try t.expectEqual(@as(?u32, 405), dual_w.weight_budget_gb);

    // weight_budget_gb + ssd_budget_gb is a duplicate conflict.
    const dup_w = s.lookup("/m/dup_w");
    try t.expect(dup_w.budget_conflict);
    try t.expectEqual(@as(?u32, 405), dup_w.weight_budget_gb);
    try t.expectEqual(@as(?u32, 40), dup_w.ssd_budget_gb);

    const stream_fit: Fit = .{ .arch = "qwen4_exp", .streams_experts = true, .has_vision = false, .head_streams = false };
    var buf: [200]u8 = undefined;
    try t.expect(refuseEdits(stream_fit, null, &.{.{ .key = "memory_budget_gb", .value = .{ .float = 45.5 } }}, &buf) == null);
    // Composable M + W succeeds when W <= M (including equality).
    try t.expect(refuseEdits(stream_fit, null, &.{
        .{ .key = "memory_budget_gb", .value = .{ .float = 45.5 } },
        .{ .key = "weight_budget_gb", .value = .{ .float = 40 } },
    }, &buf) == null);
    try t.expect(refuseEdits(stream_fit, null, &.{
        .{ .key = "memory_budget_gb", .value = .{ .integer = 45 } },
        .{ .key = "weight_budget_gb", .value = .{ .integer = 45 } },
    }, &buf) == null);
    try t.expect(refuseEdits(stream_fit, null, &.{
        .{ .key = "memory_budget_gb", .value = .{ .float = 45.5 } },
        .{ .key = "ssd_budget_gb", .value = .{ .integer = 40 } },
    }, &buf) == null);

    // Duplicate weight_budget_gb + ssd_budget_gb is refused.
    const conflict_dup = refuseEdits(stream_fit, null, &.{
        .{ .key = "weight_budget_gb", .value = .{ .float = 40.5 } },
        .{ .key = "ssd_budget_gb", .value = .{ .integer = 40 } },
    }, &buf) orelse return error.TestExpectedRefusal;
    try t.expect(std.mem.indexOf(u8, conflict_dup.why, "weight_budget_gb") != null);
    try t.expect(std.mem.indexOf(u8, conflict_dup.why, "ssd_budget_gb") != null);

    // Atomic migration from ssd_budget_gb -> weight_budget_gb succeeds.
    var held_ssd: std.json.ObjectMap = .empty;
    defer held_ssd.deinit(t.allocator);
    try held_ssd.put(t.allocator, "ssd_budget_gb", .{ .integer = 40 });
    try t.expect(refuseEdits(stream_fit, held_ssd, &.{.{ .key = "weight_budget_gb", .value = .{ .float = 40.5 } }}, &buf) != null);
    try t.expect(refuseEdits(stream_fit, held_ssd, &.{.{ .key = "memory_budget_gb", .value = .{ .float = 45.5 } }}, &buf) == null);
    try t.expect(refuseEdits(stream_fit, held_ssd, &.{
        .{ .key = "weight_budget_gb", .value = .{ .float = 40.5 } },
        .{ .key = "ssd_budget_gb", .value = null },
    }, &buf) == null);

    // W > M is refused across edits, file + edits, and CLI locks.
    const too_big = refuseEdits(stream_fit, null, &.{
        .{ .key = "memory_budget_gb", .value = .{ .integer = 40 } },
        .{ .key = "weight_budget_gb", .value = .{ .float = 42.5 } },
    }, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("weight_budget_gb (42.5) cannot exceed memory_budget_gb (40)", too_big.why);

    const legacy_too_big = refuseEdits(stream_fit, held_ssd, &.{
        .{ .key = "memory_budget_gb", .value = .{ .float = 35.5 } },
    }, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("weight_budget_gb (40) cannot exceed memory_budget_gb (35.5)", legacy_too_big.why);

    var locked_mem = stream_fit;
    locked_mem.memory_budget_flag_tenths = 400;
    const lock_m_refusal = refuseEdits(locked_mem, null, &.{
        .{ .key = "weight_budget_gb", .value = .{ .integer = 45 } },
    }, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("weight_budget_gb (45) cannot exceed memory_budget_gb (40)", lock_m_refusal.why);

    var locked_w = stream_fit;
    locked_w.weight_budget_flag_tenths = 455;
    const lock_w_refusal = refuseEdits(locked_w, null, &.{
        .{ .key = "memory_budget_gb", .value = .{ .integer = 40 } },
    }, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("weight_budget_gb (45.5) cannot exceed memory_budget_gb (40)", lock_w_refusal.why);

    // MTP refusal applies to memory_budget_gb, weight_budget_gb, and ssd_budget_gb when head_streams == false.
    var held_mem: std.json.ObjectMap = .empty;
    defer held_mem.deinit(t.allocator);
    try held_mem.put(t.allocator, "memory_budget_gb", .{ .float = 45.5 });
    try t.expectEqualStrings("mtp", refuseEdits(stream_fit, held_mem, &.{.{ .key = "mtp", .value = .{ .bool = true } }}, &buf).?.key);
    try t.expect(refuseEdits(stream_fit, held_mem, &.{
        .{ .key = "mtp", .value = .{ .bool = true } },
        .{ .key = "memory_budget_gb", .value = null },
    }, &buf) == null);
    var held_w: std.json.ObjectMap = .empty;
    defer held_w.deinit(t.allocator);
    try held_w.put(t.allocator, "weight_budget_gb", .{ .float = 40 });
    try t.expectEqualStrings("mtp", refuseEdits(stream_fit, held_w, &.{.{ .key = "mtp", .value = .{ .bool = true } }}, &buf).?.key);
    try t.expect(refuseEdits(stream_fit, held_w, &.{
        .{ .key = "mtp", .value = .{ .bool = true } },
        .{ .key = "weight_budget_gb", .value = null },
    }, &buf) == null);
}

test "model_settings: prefix_cache_disk_gb (int) and prefix_cache_mem_gb (tenths) validate and load on server and model scopes" {
    const t = std.testing;
    var s = try parse(t.allocator,
        \\{
        \\  "server": {"prefix_cache_disk_gb": 40, "prefix_cache_mem_gb": 4.5},
        \\  "/m/a": {"prefix_cache_disk_gb": 0, "prefix_cache_mem_gb": 0},
        \\  "/m/b": {"prefix_cache_disk_gb": 12, "prefix_cache_mem_gb": 16},
        \\  "/m/c": {"prefix_cache_disk_gb": "auto", "prefix_cache_mem_gb": 0.05},
        \\  "/m/d": {"prefix_cache_disk_gb": -1, "prefix_cache_mem_gb": 512.1},
        \\  "/m/e": {"prefix_cache_disk_gb": 1.5, "prefix_cache_mem_gb": 512.0}
        \\}
    );
    defer s.deinit();

    const srv = server(&s);
    try t.expectEqual(@as(?u32, 40), srv.prefix_cache_disk_gb);
    try t.expectEqual(@as(?u32, 45), srv.prefix_cache_mem_tenths);

    const a = s.lookup("/m/a");
    try t.expectEqual(@as(?u32, 0), a.prefix_cache_disk_gb);
    try t.expectEqual(@as(?u32, 0), a.prefix_cache_mem_tenths);
    try t.expect(!a.isEmpty());

    const b = s.lookup("/m/b");
    try t.expectEqual(@as(?u32, 12), b.prefix_cache_disk_gb);
    try t.expectEqual(@as(?u32, 160), b.prefix_cache_mem_tenths);

    // Invalid spellings rejected cleanly: "auto" and float for disk, 2 decimals / >512 for mem.
    try t.expectEqual(@as(?u32, null), s.lookup("/m/c").prefix_cache_disk_gb);
    try t.expectEqual(@as(?u32, null), s.lookup("/m/c").prefix_cache_mem_tenths);
    try t.expectEqual(@as(?u32, null), s.lookup("/m/d").prefix_cache_disk_gb);
    try t.expectEqual(@as(?u32, null), s.lookup("/m/d").prefix_cache_mem_tenths);
    try t.expectEqual(@as(?u32, null), s.lookup("/m/e").prefix_cache_disk_gb);
    try t.expectEqual(@as(?u32, 5120), s.lookup("/m/e").prefix_cache_mem_tenths);

    // Editor validation matches loader rules: 0 allowed for prefix_cache_mem_gb, still rejected for memory_budget_gb.
    const mem_model = findKey(&model_keys, "prefix_cache_mem_gb").?;
    const mem_srv = findKey(&server_keys, "prefix_cache_mem_gb").?;
    const disk_model = findKey(&model_keys, "prefix_cache_disk_gb").?;
    const mb_spec = findKey(&model_keys, "memory_budget_gb").?;
    try validate(mem_model, .{ .integer = 0 });
    try validate(mem_model, .{ .float = 0.0 });
    try validate(mem_model, .{ .float = 2.5 });
    try validate(mem_srv, .{ .integer = 0 });
    try validate(mem_srv, .{ .float = 512.0 });
    try expectError(error.InvalidSetting, validate(mem_model, .{ .float = -0.1 }));
    try expectError(error.InvalidSetting, validate(mem_model, .{ .float = 1.25 }));
    try expectError(error.InvalidSetting, validate(mem_model, .{ .float = 512.1 }));
    try expectError(error.InvalidSetting, validate(mb_spec, .{ .integer = 0 }));
    try validate(disk_model, .{ .integer = 0 });
    try validate(disk_model, .{ .integer = 100 });
    try expectError(error.InvalidSetting, validate(disk_model, .{ .string = "auto" }));
    try expectError(error.InvalidSetting, validate(disk_model, .{ .integer = -1 }));
}

test "model_settings: loop keys round-trip, validate bounds, reject invalid values, and clear cleanly" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});

    try writeEdits(t.allocator, io, path, "/m/looped", &.{
        .{ .key = "loop", .value = .{ .bool = true } },
        .{ .key = "loop_depth", .value = .{ .integer = 4 } },
        .{ .key = "loop_cd_omega", .value = .{ .float = 0.25 } },
        .{ .key = "loop_cd_ref", .value = .{ .string = "first" } },
    });
    {
        var s = load(t.allocator, io, path);
        defer s.deinit();
        const o = s.lookup("/m/looped");
        try t.expect(!o.isEmpty());
        try t.expectEqual(@as(?bool, true), o.loop);
        try t.expectEqual(@as(?u32, 4), o.loop_depth);
        try t.expectEqual(@as(?f64, 0.25), o.loop_cd_omega);
        try t.expectEqual(@as(?loop_spec.CdRef, .first), o.loop_cd_ref);
    }

    // Clearing all loop keys removes the section cleanly.
    try writeEdits(t.allocator, io, path, "/m/looped", &.{
        .{ .key = "loop", .value = null },
        .{ .key = "loop_depth", .value = null },
        .{ .key = "loop_cd_omega", .value = null },
        .{ .key = "loop_cd_ref", .value = null },
    });
    {
        var s = load(t.allocator, io, path);
        defer s.deinit();
        try t.expect(s.lookup("/m/looped").isEmpty());
        try t.expectEqual(@as(usize, 0), s.parsed.?.value.object.count());
    }

    // Validation bounds for loop, loop_depth (1..8), loop_cd_omega (0..4, finite), loop_cd_ref (prev|first).
    const loop_k = findKey(&model_keys, "loop").?;
    const depth_k = findKey(&model_keys, "loop_depth").?;
    const omega_k = findKey(&model_keys, "loop_cd_omega").?;
    const ref_k = findKey(&model_keys, "loop_cd_ref").?;

    try validate(loop_k, .{ .bool = true });
    try validate(loop_k, .{ .bool = false });
    try expectError(error.InvalidSetting, validate(loop_k, .{ .string = "true" }));

    try validate(depth_k, .{ .integer = 1 });
    try validate(depth_k, .{ .integer = 8 });
    try expectError(error.InvalidSetting, validate(depth_k, .{ .integer = 0 }));
    try expectError(error.InvalidSetting, validate(depth_k, .{ .integer = 9 }));
    try expectError(error.InvalidSetting, validate(depth_k, .{ .float = 2.5 }));

    try validate(omega_k, .{ .integer = 0 });
    try validate(omega_k, .{ .float = 0.0 });
    try validate(omega_k, .{ .float = 4.0 });
    try expectError(error.InvalidSetting, validate(omega_k, .{ .float = -0.1 }));
    try expectError(error.InvalidSetting, validate(omega_k, .{ .float = 4.1 }));
    try expectError(error.InvalidSetting, validate(omega_k, .{ .float = std.math.nan(f64) }));
    try expectError(error.InvalidSetting, validate(omega_k, .{ .float = std.math.inf(f64) }));
    try expectError(error.InvalidSetting, validate(omega_k, .{ .string = "NaN" }));

    try validate(ref_k, .{ .string = "prev" });
    try validate(ref_k, .{ .string = "first" });
    try expectError(error.InvalidSetting, validate(ref_k, .{ .string = "last" }));
    try expectError(error.InvalidSetting, validate(ref_k, .{ .integer = 0 }));

    // Invalid hand-edited values are ignored on parse without breaking other keys.
    var bad = try parse(t.allocator,
        \\{"/m/bad": {"loop": "yes", "loop_depth": 0, "loop_cd_omega": 4.1, "loop_cd_ref": "last"}}
    );
    defer bad.deinit();
    try t.expect(bad.lookup("/m/bad").isEmpty());

    // Fit gating: requires both supports_loop and loop_available.
    const unsupported: Fit = .{ .arch = "other", .streams_experts = false, .has_vision = false };
    const no_baked: Fit = .{ .arch = "loop_arch", .streams_experts = false, .has_vision = false, .supports_loop = true, .loop_available = false };
    const ready: Fit = .{ .arch = "loop_arch", .streams_experts = false, .has_vision = false, .supports_loop = true, .loop_available = true, .cooler_setting = "qwen_cooler" };
    for ([_][]const u8{ "loop", "loop_depth", "loop_cd_omega", "loop_cd_ref" }) |k| {
        try t.expect(!applies(k, unsupported));
        try t.expect(!applies(k, no_baked));
        try t.expect(applies(k, ready));
    }

    // Contradictory Cooler-off + loop edits are refused (both single-request and against existing file state),
    // while standalone Cooler-off and clearing loop keys remain allowed.
    var why_buf: [192]u8 = undefined;
    const both_bad = [_]Edit{
        .{ .key = "qwen_cooler", .value = .{ .bool = false } },
        .{ .key = "loop", .value = .{ .bool = true } },
    };
    const r_both = refuseEdits(ready, null, &both_bad, &why_buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("loop", r_both.key);
    try t.expect(std.mem.indexOf(u8, r_both.why, "Sushi Cooler") != null);

    var existing_off = try parse(t.allocator, "{\"qwen_cooler\": false}");
    defer existing_off.deinit();
    const existing_map = existing_off.parsed.?.value.object;
    const set_depth = [_]Edit{.{ .key = "loop_depth", .value = .{ .integer = 3 } }};
    const r_existing = refuseEdits(ready, existing_map, &set_depth, &why_buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("loop_depth", r_existing.key);

    const only_cooler_off = [_]Edit{.{ .key = "qwen_cooler", .value = .{ .bool = false } }};
    try t.expect(refuseEdits(ready, null, &only_cooler_off, &why_buf) == null);

    const clear_loop = [_]Edit{.{ .key = "loop", .value = null }};
    try t.expect(refuseEdits(ready, existing_map, &clear_loop, &why_buf) == null);

    const reenable_both = [_]Edit{
        .{ .key = "qwen_cooler", .value = null },
        .{ .key = "loop", .value = .{ .bool = true } },
    };
    try t.expect(refuseEdits(ready, existing_map, &reenable_both, &why_buf) == null);
}

test "M-09: model_settings load and writeSectionsLocked handle empty or relative paths safely without writing .tmp to CWD" {
    const t = std.testing;
    var empty = load(t.allocator, t.io, "");
    defer empty.deinit();
    try t.expect(empty.parsed == null);

    const edits = [_]Edit{.{ .key = "max_concurrent", .value = .{ .integer = 2 } }};
    const sections = [_]SectionEdits{.{ .section = "server", .edits = &edits }};
    try expectError(error.HomeNotSet, writeSectionsLocked(t.allocator, t.io, "", &sections));
    try expectError(error.InvalidSettingsPath, writeSectionsLocked(t.allocator, t.io, "relative-settings.json", &sections));

    var tmp_name_buf: [64]u8 = undefined;
    const cwd_tmp = try std.fmt.bufPrint(&tmp_name_buf, ".tmp{d}", .{std.c.getpid()});
    try expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(t.io, cwd_tmp, .{}));
}

test "model_settings: Cooler and loop edits are judged on the merged post-edit state, symmetrically" {
    const t = std.testing;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const obj = struct {
        fn of(a: std.mem.Allocator, body: []const u8) std.json.ObjectMap {
            return (std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch unreachable).object;
        }
    }.of;
    const ready: Fit = .{ .arch = "loop_arch", .streams_experts = false, .has_vision = false, .supports_loop = true, .loop_available = true, .cooler_setting = "qwen_cooler" };
    var buf: [192]u8 = undefined;

    // Turning both off at once is allowed, over a file that has both on or loop on.
    const both_off = [_]Edit{ .{ .key = "qwen_cooler", .value = .{ .bool = false } }, .{ .key = "loop", .value = .{ .bool = false } } };
    try t.expect(refuseEdits(ready, null, &both_off, &buf) == null);
    try t.expect(refuseEdits(ready, obj(arena, "{\"loop\":true}"), &both_off, &buf) == null);
    try t.expect(refuseEdits(ready, obj(arena, "{\"loop\":true,\"loop_depth\":3}"), &both_off, &buf) == null);

    // Turning both on at once over a file with the Cooler off is allowed.
    const both_on = [_]Edit{ .{ .key = "qwen_cooler", .value = .{ .bool = true } }, .{ .key = "loop", .value = .{ .bool = true } } };
    try t.expect(refuseEdits(ready, obj(arena, "{\"qwen_cooler\":false}"), &both_on, &buf) == null);

    // Turning the Cooler off while the file keeps loop on is refused, naming the Cooler setting.
    const cooler_off = [_]Edit{.{ .key = "qwen_cooler", .value = .{ .bool = false } }};
    const kept = refuseEdits(ready, obj(arena, "{\"loop\":true}"), &cooler_off, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("qwen_cooler", kept.key);
    try t.expectEqualStrings("Looped reasoning requires Sushi Cooler.", kept.why);
    // ... but allowed with loop off or unset in the file.
    try t.expect(refuseEdits(ready, obj(arena, "{\"loop\":false,\"loop_depth\":3}"), &cooler_off, &buf) == null);
    try t.expect(refuseEdits(ready, obj(arena, "{\"loop_depth\":3}"), &cooler_off, &buf) == null);

    // A loop knob set while loop is off stays allowed with the Cooler off; loop on is refused.
    try t.expect(refuseEdits(ready, obj(arena, "{\"qwen_cooler\":false,\"loop\":false}"), &.{.{ .key = "loop_depth", .value = .{ .integer = 2 } }}, &buf) == null);
    const loop_on = refuseEdits(ready, obj(arena, "{\"qwen_cooler\":false}"), &.{.{ .key = "loop", .value = .{ .bool = true } }}, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("loop", loop_on.key);
    // An unrelated edit does not judge a contradictory file it does not touch.
    try t.expect(refuseEdits(ready, obj(arena, "{\"qwen_cooler\":false,\"loop\":true}"), &.{.{ .key = "max_tokens", .value = .{ .integer = 8 } }}, &buf) == null);
}

test "model_settings: max_tokens is bounded by the window the saved yarn_factor leaves" {
    const t = std.testing;
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const obj = struct {
        fn of(a: std.mem.Allocator, body: []const u8) std.json.ObjectMap {
            return (std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch unreachable).object;
        }
    }.of;
    // A pack that ships YaRN x4: native 262144, default 1048576.
    const pack: Fit = .{ .arch = "yarn_arch", .streams_experts = false, .has_vision = false, .reads_yarn = true, .context_cap = 1048576, .window_native = 262144, .window_default = 1048576 };
    var buf: [192]u8 = undefined;
    const big = Edit{ .key = "max_tokens", .value = .{ .integer = 500000 } };
    const native = obj(arena, "{\"yarn_factor\":\"1\"}");
    const r = refuseEdits(pack, native, &.{big}, &buf) orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings("max_tokens", r.key);
    try t.expectEqualStrings("This model's context window is 262144 tokens.", r.why);
    try t.expect(refuseEdits(pack, null, &.{ .{ .key = "yarn_factor", .value = .{ .string = "1" } }, big }, &buf) != null);
    // Clearing yarn_factor back to the pack's x4 window admits it.
    try t.expect(refuseEdits(pack, native, &.{ .{ .key = "yarn_factor", .value = null }, big }, &buf) == null);
    try t.expect(refuseEdits(pack, null, &.{big}, &buf) == null);
    try t.expect(refuseEdits(pack, native, &.{.{ .key = "max_tokens", .value = .{ .integer = 262144 } }}, &buf) == null);

    // yarn_factor 1 is already native: the window line never says to lower it.
    var line_buf: [256]u8 = undefined;
    const line = ctxAboveWindowLine(&line_buf, 300000, 262144, 1, .model_settings).?;
    try t.expect(std.mem.indexOf(u8, line, "or yarn_factor") == null);
    try t.expect(std.mem.endsWith(u8, line, "lower ctx_size or raise yarn_factor"));
}

test "model_settings: loop_exit_cos accepts number_string and rejects extreme or over-precise floats without panicking" {
    const t = std.testing;
    const k = findKey(&model_keys, "loop_exit_cos").?;

    // Valid representations: integer 1, float 0.999, number_string "0.98" / "0.999" / "1.000".
    try t.expectEqual(@as(?f64, 1.0), parseExitCosJson(.{ .integer = 1 }));
    try t.expectEqual(@as(?f64, 0.999), parseExitCosJson(.{ .float = 0.999 }));
    try t.expectEqual(@as(?f64, 0.98), parseExitCosJson(.{ .number_string = "0.98" }));
    try t.expectEqual(@as(?f64, 0.999), parseExitCosJson(.{ .number_string = "0.999" }));
    try t.expectEqual(@as(?f64, 1.0), parseExitCosJson(.{ .number_string = "1.000" }));
    try validate(k, .{ .number_string = "0.98" });
    try validate(k, .{ .integer = 1 });

    // Invalid representations: overflow float 1e308, near-boundary over-precise 0.999999999, 4-decimal number_string, out-of-range.
    try t.expectEqual(@as(?f64, null), parseExitCosJson(.{ .float = 1e308 }));
    try t.expectEqual(@as(?f64, null), parseExitCosJson(.{ .float = 0.999999999 }));
    try t.expectEqual(@as(?f64, null), parseExitCosJson(.{ .number_string = "0.9995" }));
    try t.expectEqual(@as(?f64, null), parseExitCosJson(.{ .number_string = "0.94" }));
    try expectError(error.InvalidSetting, validate(k, .{ .float = 1e308 }));
    try expectError(error.InvalidSetting, validate(k, .{ .float = 0.999999999 }));
    try expectError(error.InvalidSetting, validate(k, .{ .number_string = "0.9995" }));

    // fromValue parses number_string without panicking and ignores invalid floats cleanly.
    var arena_state = std.heap.ArenaAllocator.init(t.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var num_str_obj: std.json.ObjectMap = .empty;
    try num_str_obj.put(a, "loop_exit_cos", .{ .number_string = "0.98" });
    const parsed_str = fromValue(.{ .object = num_str_obj });
    try t.expectEqual(@as(?f64, 0.98), parsed_str.loop_exit_cos);

    var bad_float_obj: std.json.ObjectMap = .empty;
    try bad_float_obj.put(a, "loop_exit_cos", .{ .float = 1e308 });
    const parsed_bad = fromValue(.{ .object = bad_float_obj });
    try t.expectEqual(@as(?f64, null), parsed_bad.loop_exit_cos);
}

test "model_settings: server.board parses, validates boundaries, and merges subsection edits without clobbering siblings" {
    const t = std.testing;
    const io = t.io;

    // Parse valid server.board settings.
    {
        var s = try parse(t.allocator,
            \\{"server":{"port":12345,"board":{"enabled":true,"fast_model":"small-4bpw","workspace_root":"/Users/x/work","default_compact_pct":90,"default_max_turns":96,"default_access":"full_access"}}}
        );
        defer s.deinit();
        const srv = server(&s);
        try t.expectEqual(@as(?u16, 12345), srv.port);
        try t.expectEqual(@as(?bool, true), srv.board.enabled);
        try t.expectEqualStrings("small-4bpw", srv.board.fast_model.?);
        try t.expectEqualStrings("/Users/x/work", srv.board.workspace_root.?);
        try t.expectEqual(@as(?u8, 90), srv.board.default_compact_pct);
        try t.expectEqual(@as(?u16, 96), srv.board.default_max_turns);
        try t.expectEqual(@as(?BoardAccess, .full_access), srv.board.default_access);
    }

    // Validate compact_pct boundary: 0 and 50..98 valid; 1..49, -1, 99 rejected.
    const compact_spec = findKey(&board_keys, "default_compact_pct").?;
    for ([_]i64{ 0, 50, 90, 98 }) |ok_v| try validate(compact_spec, .{ .integer = ok_v });
    for ([_]i64{ -1, 1, 49, 99, 100 }) |bad_v| try expectError(error.InvalidSetting, validate(compact_spec, .{ .integer = bad_v }));
    try expectError(error.InvalidSetting, validate(compact_spec, .{ .string = "90" }));

    // Validate max_turns boundary: 1..256 valid; 0, 257 rejected.
    const turns_spec = findKey(&board_keys, "default_max_turns").?;
    for ([_]i64{ 1, 96, 256 }) |ok_v| try validate(turns_spec, .{ .integer = ok_v });
    for ([_]i64{ -1, 0, 257 }) |bad_v| try expectError(error.InvalidSetting, validate(turns_spec, .{ .integer = bad_v }));

    // Validate default_access & fast_model & enabled.
    const access_spec = findKey(&board_keys, "default_access").?;
    try validate(access_spec, .{ .string = "read_only" });
    try validate(access_spec, .{ .string = "full_access" });
    try expectError(error.InvalidSetting, validate(access_spec, .{ .string = "rw" }));

    const fast_spec = findKey(&board_keys, "fast_model").?;
    try validate(fast_spec, .{ .string = "org/small-model" });
    try expectError(error.InvalidSetting, validate(fast_spec, .{ .string = "" }));
    try expectError(error.InvalidSetting, validate(fast_spec, .{ .string = "   " }));
    try expectError(error.InvalidSetting, validate(fast_spec, .{ .integer = 7 }));

    const ws_spec = findKey(&board_keys, "workspace_root").?;
    try validate(ws_spec, .{ .string = "/Users/x/work" });
    try validate(ws_spec, .{ .string = "~/work" });
    try expectError(error.InvalidSetting, validate(ws_spec, .{ .string = "" }));
    try expectError(error.InvalidSetting, validate(ws_spec, .{ .string = "relative/dir" }));
    try expectError(error.InvalidSetting, validate(ws_spec, .{ .string = "/Users/x/../etc" }));
    try expectError(error.InvalidSetting, validate(ws_spec, .{ .string = "~/../etc" }));
    try expectError(error.InvalidSetting, validate(ws_spec, .{ .string = "/tmp/bad\x00dir" }));
    try expectError(error.InvalidSetting, validate(ws_spec, .{ .string = "/tmp/bad\ndir" }));
    try expectError(error.InvalidSetting, validate(ws_spec, .{ .integer = 42 }));

    var ws_rej_buf: [256]u8 = undefined;
    const ws_rej = rejectionLine(&ws_rej_buf, "server.board", ws_spec, .{ .string = "relative" }).?;
    try t.expect(std.mem.indexOf(u8, ws_rej, "an absolute path or ~/...") != null);

    var line_buf: [256]u8 = undefined;
    const rej = rejectionLine(&line_buf, "server.board", compact_spec, .{ .integer = 42 }).?;
    try t.expect(std.mem.indexOf(u8, rej, "0 (off) or a whole number from 50 to 98") != null);

    // Partial subsection write preserves sibling server.board keys and sibling server keys, and prunes when empty.
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});

    lockWrites(io);
    try writeSectionsLocked(t.allocator, io, path, &.{
        .{ .section = server_section, .edits = &.{.{ .key = "port", .value = .{ .integer = 12345 } }} },
        .{ .section = server_section, .subsection = board_subsection, .edits = &.{
            .{ .key = "enabled", .value = .{ .bool = true } },
            .{ .key = "fast_model", .value = .{ .string = "small-4bpw" } },
            .{ .key = "default_compact_pct", .value = .{ .integer = 85 } },
        } },
    });
    // Partial update of just default_max_turns preserves enabled, fast_model, default_compact_pct, and port.
    try writeSectionsLocked(t.allocator, io, path, &.{
        .{ .section = server_section, .subsection = board_subsection, .edits = &.{
            .{ .key = "default_max_turns", .value = .{ .integer = 128 } },
        } },
    });
    unlockWrites(io);

    {
        var loaded = load(t.allocator, io, path);
        defer loaded.deinit();
        const srv = server(&loaded);
        try t.expectEqual(@as(?u16, 12345), srv.port);
        try t.expectEqual(@as(?bool, true), srv.board.enabled);
        try t.expectEqualStrings("small-4bpw", srv.board.fast_model.?);
        try t.expectEqual(@as(?u8, 85), srv.board.default_compact_pct);
        try t.expectEqual(@as(?u16, 128), srv.board.default_max_turns);
    }

    // Removing all board keys removes "board" while keeping "port".
    lockWrites(io);
    try writeSectionsLocked(t.allocator, io, path, &.{
        .{ .section = server_section, .subsection = board_subsection, .edits = &.{
            .{ .key = "enabled", .value = null },
            .{ .key = "fast_model", .value = null },
            .{ .key = "default_compact_pct", .value = null },
            .{ .key = "default_max_turns", .value = null },
        } },
    });
    unlockWrites(io);

    var after_clear = load(t.allocator, io, path);
    defer after_clear.deinit();
    try t.expectEqual(@as(?u16, 12345), server(&after_clear).port);
    try t.expect(server(&after_clear).board.isEmpty());
    try t.expect(after_clear.parsed.?.value.object.get("server").?.object.get("board") == null);

    // resolveDefaultMcpPort honors server.board.enabled while staying backwards-compatible with server.mcp_port.
    try t.expectEqual(@as(u16, 0), resolveDefaultMcpPort(.{}));
    try t.expectEqual(@as(u16, 12346), resolveDefaultMcpPort(.{ .mcp_port = 12346 }));
    try t.expectEqual(@as(u16, default_mcp_board_port), resolveDefaultMcpPort(.{ .board = .{ .enabled = true } }));
    try t.expectEqual(@as(u16, default_mcp_board_port), resolveDefaultMcpPort(.{ .mcp_port = 0, .board = .{ .enabled = true } }));
    try t.expectEqual(@as(u16, 12347), resolveDefaultMcpPort(.{ .mcp_port = 12347, .board = .{ .enabled = true } }));
    try t.expectEqual(@as(u16, 0), resolveDefaultMcpPort(.{ .mcp_port = 12346, .board = .{ .enabled = false } }));
}

test "model_settings: Engram choices require a matching table" {
    const t = std.testing;
    try t.expect(accepts("engram_cache_rows", .{ .string = "16M" }));
    for ([_][]const u8{ "off", "0", "256K", "512K", "2M" }) |v| try t.expect(accepts("engram_cache_rows", .{ .string = v }));
    try t.expect(accepts("engram_resident_scales", .{ .bool = false }));
    for ([_][]const u8{ "engram_cache_rows", "engram_resident_scales" }) |key| {
        try t.expect(!applies(key, .{ .arch = "plain", .streams_experts = false, .has_vision = false }));
    }
}

test "model_settings: removeModelSectionIfPresent prunes only matching model path sections and never touches server or creates missing files" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_dir = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const path = try std.fmt.allocPrint(t.allocator, "{s}/model-settings.json", .{root_dir});
    defer t.allocator.free(path);

    // Missing file: returns false and does not create the file.
    try t.expect(!(try removeModelSectionIfPresent(t.allocator, io, path, "/models/org/PackA")));
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "model-settings.json", .{}));

    try tmp.dir.writeFile(io, .{
        .sub_path = "model-settings.json",
        .data =
        \\{
        \\  "server": { "port": 12345 },
        \\  "/models/org/PackA/": { "ctx_size": 32768 },
        \\  "/models/org/PackB": { "ctx_size": 16384 }
        \\}
        ,
    });

    // Non-absolute keys like "server" are refused; unmatched path returns false.
    try t.expect(!(try removeModelSectionIfPresent(t.allocator, io, path, "server")));
    try t.expect(!(try removeModelSectionIfPresent(t.allocator, io, path, "/models/org/Other")));

    // Matching path (ignoring trailing slash) is removed while server and PackB remain intact.
    try t.expect(try removeModelSectionIfPresent(t.allocator, io, path, "/models/org/PackA"));
    var after = load(t.allocator, io, path);
    defer after.deinit();
    try t.expectEqual(@as(?u16, 12345), server(&after).port);
    try t.expect(after.lookup("/models/org/PackA").isEmpty());
    try t.expectEqual(@as(?u32, 16384), after.lookup("/models/org/PackB").ctx_size);
}
