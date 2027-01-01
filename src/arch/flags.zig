//! The launch flags an arch owns and what it says about the others, from the `flags` slot of each `arch.zig`
//! (`src/<arch>/<arch>_flags.zig`). The shared parser, `--help` and the load refusals ask here and never name an arch.
//!
//! A flags module declares what it has, each declaration optional:
//! - `options`: `[]const Option`, the flags only this arch takes;
//! - `help`: `[]const HelpChunk`, their `--help` text, placed before the shared flag `before` names;
//! - `think_rank`, `think_help`, `think_refusal`: the arch's words for `--think`;
//! - `command`: a subcommand (`name`, `runs_gpu`, `help`, `run`);
//! - `refusal(use)`: a launch flag this arch cannot act on;
//! - `mtpDepthCap(config)`: optional `?MtpDepthCap` giving the model's draft ceiling (`max_depth`, `label`) above which `--mtp-max-depth`/`--mtp-min-depth` are refused at load;
//! - `mtp_off_line`, `kvQuantRequestRefusal(kv)`, `kv_quant_choices` (the spellings its cache stores),
//!   `settings_kv_quant_ignored`: the arch's lines and refusals where it differs from the shared rule;
//! - `serve` (`install`, `uninstall`) and `warm` (`bytes`, `total`): the MLX-side hooks `arch/serve.zig` reaches.
const std = @import("std");
const runtime_cells = @import("../runtime_cells.zig");
const model = @import("../model.zig");
const model_settings = @import("../model_settings.zig");
const kv_quant = @import("../kv_quant.zig");
const meta = @import("meta.zig");
const config_types = @import("config_types.zig");
const vtable = @import("vtable.zig");
const arch_config = @import("config.zig");
const admission = @import("config.zig");
const flag_value = @import("../flag_value.zig");
const settings_resolve = @import("../settings_resolve.zig");
const sched_types = @import("sched_types.zig");
const sched_policy = @import("../sched_policy.zig");
const loop_spec = @import("../loop_spec.zig");
const lora_spec = @import("../lora_spec.zig");

pub const LaunchFlagUse = config_types.LaunchFlagUse;

/// Purely stamps arch launch-flag knobs (such as `--qwen-gdn 16|32`) onto `config` without mutating
/// process-wide globals. Used by `arch/memory_bill.BillEnv.applyToConfig`.
pub fn applyLaunchFlagsToConfig(config: *model.ModelConfig, use: LaunchFlagUse) void {
    config.gdn_state_f32 = !use.qwen_gdn_16;
}

pub const HelpChunk = config_types.HelpChunk;
pub const Option = config_types.FlagOption;
pub const Command = config_types.FlagCommand;
pub const max_options: usize = vtable.max_flag_options;
pub const max_commands: usize = vtable.max_flag_commands;

/// `--drop-expert`, which any arch whose streamed experts carry a usage list takes (`ExpertStreamTraits.drop_expert`).
const shared_options = [_]Option{
    .{ .name = "--drop-expert", .takes_value = true, .apply = setDropExpert, .expected = "expected a multiple of 8 routed experts per layer (0 = off)" },
    .{ .name = "--prefill-chunk-max", .takes_value = true, .apply = setChunkMax, .expected = chunk_expected },
    .{ .name = "--prefill-chunk-min", .takes_value = true, .apply = setChunkMin, .expected = chunk_expected },
};

const chunk_expected = "expected " ++ settings_resolve.static_chunk_rungs_text;

fn chunkRows(value: []const u8) ?u32 {
    const n = @import("../flag_value.zig").parseDigits(u32, value) orelse return null;
    return if (settings_resolve.isStaticChunkRung(n)) n else null;
}

fn setChunkMax(value: []const u8) bool {
    settings_resolve.shared().launch.prefill_chunk_max = chunkRows(value) orelse return false;
    return true;
}

fn setChunkMin(value: []const u8) bool {
    settings_resolve.shared().launch.prefill_chunk_min = chunkRows(value) orelse return false;
    return true;
}

fn setDropExpert(value: []const u8) bool {
    model.shared().drop_expert = @import("../expert_usage.zig").parseCount(value) orelse return false;
    return true;
}

/// Collects shared options followed by every enabled arch's options into `out`.
pub fn collectOptions(out: *[max_options]Option) []const Option {
    var n: usize = 0;
    for (shared_options) |o| {
        if (n < out.len) {
            out[n] = o;
            n += 1;
        }
    }
    for (vtable.all()) |vt| {
        for (vt.flags.options) |o| {
            if (n < out.len) {
                out[n] = o;
                n += 1;
            }
        }
    }
    return out[0..n];
}

pub const Parsed = union(enum) {
    applied,
    refused: struct { name: []const u8, expected: []const u8, got: []const u8 },
};

/// Parses `args[i.*]` as an arch-owned flag and steps `i` past its value. Null when no enabled arch owns it, or when it
/// needs a value and has none (the caller then reports it as unrecognized).
pub fn parseOption(args: []const []const u8, i: *usize) ?Parsed {
    var buf: [max_options]Option = undefined;
    for (collectOptions(&buf)) |o| {
        if (std.mem.eql(u8, args[i.*], o.name)) {
            if (o.takes_value and !flag_value.follows(args, i.*)) return null;
            const value: []const u8 = if (o.takes_value) args[i.* + 1] else "";
            if (o.takes_value) i.* += 1;
            if (o.apply(value)) return .applied;
            return .{ .refused = .{ .name = o.name, .expected = o.expected, .got = value } };
        }
    }
    return null;
}

/// The boot-log line of the arch flag `name` on `config`; null when the flag is not given or nothing needs saying.
pub fn bootLineFor(name: []const u8, config: *const model.ModelConfig, use: LaunchFlagUse) ?[]const u8 {
    var buf: [max_options]Option = undefined;
    for (collectOptions(&buf)) |o| {
        if (std.mem.eql(u8, name, o.name)) return if (o.boot_line) |f| f(config, use) else null;
    }
    return null;
}

/// Each arch flag's boot line for `config`, in the order the flags are declared.
pub fn bootLines(config: *const model.ModelConfig, use: LaunchFlagUse, out: *[max_options]?[]const u8) []const ?[]const u8 {
    var opt_buf: [max_options]Option = undefined;
    const opts = collectOptions(&opt_buf);
    for (opts, 0..) |o, n| out[n] = if (o.boot_line) |f| f(config, use) else null;
    return out[0..opts.len];
}

pub const MtpDepthCap = config_types.MtpDepthCap;

pub const RefusalBufs = runtime_cells.ArchFlagsRefusalBufs;
pub const refusal_bufs_tls = runtime_cells.arch_flags_refusal_bufs_tls;

fn mtpDepthRefusal(vt: *const vtable.ArchVTable, config: *const model.ModelConfig, use: LaunchFlagUse) ?[]const u8 {
    const f = vt.flags.mtp_depth_cap orelse return null;
    const cap: MtpDepthCap = f(config) orelse return null;
    if (cap.max_depth == 0) return null;
    const fmt = "{s} {d} is above {s} of {d} drafts; use {d} or lower";
    if (use.mtp_max_depth > cap.max_depth) {
        return std.fmt.bufPrint(&refusal_bufs_tls.get().mtp_depth, fmt, .{ "--mtp-max-depth", use.mtp_max_depth, cap.label, cap.max_depth, cap.max_depth }) catch "an MTP depth flag is above this model's draft limit";
    }
    if (use.mtp_min_depth > cap.max_depth) {
        return std.fmt.bufPrint(&refusal_bufs_tls.get().mtp_depth, fmt, .{ "--mtp-min-depth", use.mtp_min_depth, cap.label, cap.max_depth, cap.max_depth }) catch "an MTP depth flag is above this model's draft limit";
    }
    return null;
}

/// True iff the named architecture declares looped-decoder support (`supports_loop = true`).
pub fn archDeclaresLoop(model_type: []const u8) bool {
    const tag = arch_config.tagOfType(model_type) orelse return false;
    return vtable.get(tag).flags.supports_loop;
}

/// True iff the named architecture declares token-level adaptive early exit (`supports_loop_exit = true`).
pub fn archDeclaresLoopExit(model_type: []const u8) bool {
    const tag = arch_config.tagOfType(model_type) orelse return false;
    return vtable.get(tag).flags.supports_loop_exit;
}

/// True iff this model's architecture declares looped-decoder support and runs on Sushi Cooler.
pub fn supportsLoop(config: *const model.ModelConfig) bool {
    const tag = arch_config.tagOf(config) orelse return false;
    if (!vtable.get(tag).flags.supports_loop) return false;
    return @import("../cooler_side.zig").formatGap(config) == null;
}

/// True iff this model's architecture supports looped decoding on Sushi Cooler AND adaptive early exit.
pub fn supportsLoopExit(config: *const model.ModelConfig) bool {
    if (!supportsLoop(config)) return false;
    const tag = arch_config.tagOf(config) orelse return false;
    return vtable.get(tag).flags.supports_loop_exit;
}

/// Architecture default loop pass depth.
pub fn defaultLoopDepth(config: *const model.ModelConfig) u32 {
    if (!supportsLoop(config)) return 0;
    const tag = arch_config.tagOf(config) orelse return 0;
    return vtable.get(tag).flags.default_loop_depth;
}

/// Architecture default LoopCD-Hidden omega.
pub fn defaultLoopCdOmega(config: *const model.ModelConfig) f32 {
    if (!supportsLoop(config)) return 0;
    const tag = arch_config.tagOf(config) orelse return 0;
    return vtable.get(tag).flags.default_loop_cd_omega;
}

/// Probes planned loop adapter geometry, resident bytes, and manifest digest from disk headers.
pub fn probeLoop(io: std.Io, config: *model.ModelConfig, model_dir: []const u8, enabled: bool) void {
    const tag = arch_config.tagOf(config) orelse return;
    if (vtable.get(tag).flags.probe_loop) |f| f(io, config, model_dir, enabled);
}

/// True iff this model's architecture declares regular (`T=1`) LoRA support and runs on Sushi Cooler.
pub fn supportsLora(config: *const model.ModelConfig) bool {
    const tag = arch_config.tagOf(config) orelse return false;
    if (!vtable.get(tag).flags.supports_lora) return false;
    return @import("../cooler_side.zig").formatGap(config) == null;
}

/// Probes planned `--lora <dir>` geometry, resident bytes, and manifest digest from disk headers.
pub fn probeLora(io: std.Io, config: *model.ModelConfig, model_dir: []const u8, enabled: bool) void {
    const tag = arch_config.tagOf(config) orelse return;
    if (vtable.get(tag).flags.probe_lora) |f| f(io, config, model_dir, enabled);
}

fn loraRefusal(vt: *const vtable.ArchVTable, config: *const model.ModelConfig, use: LaunchFlagUse) ?[]const u8 {
    if (!use.lora.isRequested()) return null;
    if (lora_spec.comboRefusal(use.lora, use.loop)) |why| return why;
    const mt = if (config.model_type.len > 0) config.model_type else vt.model_types[0];
    if (!vt.flags.supports_lora) {
        return std.fmt.bufPrint(
            &refusal_bufs_tls.get().lora,
            "{s} does not support --lora; drop the flag",
            .{mt},
        ) catch "this model does not support --lora; drop the flag";
    }
    if (@import("../cooler_side.zig").formatGap(config)) |gap| {
        return std.fmt.bufPrint(
            &refusal_bufs_tls.get().lora,
            "--lora requires a Sushi Cooler checkpoint ({s})",
            .{gap},
        ) catch "--lora requires a Sushi Cooler checkpoint";
    }
    return null;
}

fn mtpLoraRefusal(vt: *const vtable.ArchVTable, config: *const model.ModelConfig, use: LaunchFlagUse) ?[]const u8 {
    if (!use.mtp_lora.isRequested()) return null;
    if (lora_spec.mtpComboRefusal(use.mtp_lora, use.loop)) |why| return why;
    const mt = if (config.model_type.len > 0) config.model_type else vt.model_types[0];
    if (!vt.flags.supports_mtp_lora) {
        return std.fmt.bufPrint(
            &refusal_bufs_tls.get().lora,
            "{s} does not support --mtp-lora; drop the flag",
            .{mt},
        ) catch "this model does not support --mtp-lora; drop the flag";
    }
    if (@import("../cooler_side.zig").formatGap(config)) |gap| {
        return std.fmt.bufPrint(
            &refusal_bufs_tls.get().lora,
            "--mtp-lora requires a Sushi Cooler checkpoint ({s})",
            .{gap},
        ) catch "--mtp-lora requires a Sushi Cooler checkpoint";
    }
    return null;
}

fn loopRefusal(vt: *const vtable.ArchVTable, model_type: []const u8, use: LaunchFlagUse) ?[]const u8 {
    if (!vt.flags.supports_loop) {
        const flag = use.loop.firstFlagName() orelse return null;
        return std.fmt.bufPrint(
            &refusal_bufs_tls.get().loop,
            "{s} has no effect on {s}: this model does not support looped decoding; drop the flag",
            .{ flag, vt.model_types[0] },
        ) catch "--loop has no effect on this model: it does not support looped decoding; drop the flag";
    }
    if (!vt.flags.supports_loop_exit) {
        if (use.loop.exit_cos != loop_spec.default_exit_cos or use.loop.exit_cos_given) {
            const mt = if (model_type.len > 0) model_type else vt.model_types[0];
            return std.fmt.bufPrint(
                &refusal_bufs_tls.get().loop,
                "--loop-exit-cos is not supported on {s}; drop the flag",
                .{mt},
            ) catch "--loop-exit-cos is not supported on this model; drop the flag";
        }
    }
    return null;
}

pub const CacheGeometry = config_types.CacheGeometry;

pub fn cacheGeometry(config: *const model.ModelConfig) CacheGeometry {
    const tag = arch_config.tagOf(config) orelse return .{};
    if (vtable.get(tag).flags.cache_geometry) |f| return f(config);
    return .{};
}

pub const EngramKind = config_types.EngramKind;

pub fn engramKind(config: *const model.ModelConfig) EngramKind {
    const tag = arch_config.tagOf(config) orelse return .none;
    if (vtable.get(tag).flags.engram_kind) |f| return f(config);
    return .none;
}

/// A launch flag with nothing to act on in this arch, named with the reason; null when every flag given applies.
pub fn archFlagRefusal(config: *const model.ModelConfig, use: LaunchFlagUse) ?[]const u8 {
    const traits = admission.expertStream(config);
    if (use.drop_expert and !traits.drop_expert) return "--drop-expert has no effect on this model: only a quantized pack whose experts stream drops them; drop the flag";
    if (config.engram_flags.rows != null and engramKind(config) == .none) return "--engram-cache-rows requires Engram tables";
    if (config.engram_flags.scales != null and engramKind(config) != .scaled) return "--engram-resident-scales requires Engram e8m0 scales";
    if (use.ssd_prefetch and !traits.prefetch) return "--ssd-prefetch has no effect on this model: it has no expert prefetcher; drop the flag";
    // `--expert-cache-bias auto` is mandatory on every arch with `cache_bias = true` (enforced by
    // `ExpertBiasSpec`); refuse only when the model has no cache-favoring pick at all.
    if (!traits.cache_bias) {
        if (model_settings.shared().expert_cache_bias_flag) |f| {
            if (f == .preset and f.preset == .auto) {
                return "--expert-cache-bias auto has no effect on this model: it has no cache-favoring pick; drop the flag";
            }
        }
    }
    const tag = arch_config.tagOf(config) orelse return null;
    const vt = vtable.get(tag);
    if (loraRefusal(vt, config, use)) |r| return r;
    if (mtpLoraRefusal(vt, config, use)) |r| return r;
    if (loopRefusal(vt, config.model_type, use)) |r| return r;
    if (vt.flags.refusal) |f| if (f(config, use)) |r| return r;
    return mtpDepthRefusal(vt, config, use);
}

fn staticRowCapForFit(config: *const model.ModelConfig) ?usize {
    const tag = arch_config.tagOf(config) orelse return null;
    const sv = vtable.get(tag).sched;
    const hw_max = sched_types.hwJoinedRowsMax();
    var cap: usize = if (sv.row_cap_override) |ov|
        @min(hw_max, ov.rows)
    else if (sv.has_cooler_rows)
        hw_max
    else
        return null;
    if (sv.max_concurrent_slots) |mc| cap = @min(cap, mc);
    return cap;
}

fn rowCapForFit(config: *const model.ModelConfig) ?usize {
    const tag = arch_config.tagOf(config) orelse return null;
    const sv = vtable.get(tag).sched;
    const arch_cap = if (sv.row_cap) |f| f(config) else null;
    const rows: sched_types.CoolerRows = if (sv.cooler_rows) |f| f(config) else .{ .rows = 1 };
    const cap: ?usize = if (rows.rows <= 1) 1 else if (arch_cap) |c| @min(c, rows.rows) else rows.rows;
    if (sv.max_concurrent_slots) |mc| return if (cap) |c| @min(c, mc) else mc;
    return cap;
}

fn settingsFitWith(config: *const model.ModelConfig, stub: bool) model_settings.Fit {
    const unserved = arch_config.fact(config, "mtp_unserved");
    const exclusive = if (stub) arch_config.fact(config, "exclusive_decode") else arch_config.exclusiveDecode(config);
    const row_cap = if (stub) staticRowCapForFit(config) else rowCapForFit(config);
    const supports_loop = supportsLoop(config);
    const supports_loop_exit = supportsLoopExit(config);
    return .{
        .arch = config.model_type,
        .streams_experts = config.supportsExpertStreaming(),
        .has_vision = config.has_vision,
        .engram_geometry = cacheGeometry(config),
        .has_engram = engramKind(config) != .none,
        .has_engram_scales = engramKind(config) == .scaled,
        .serves_mtp = !unserved,
        .streaming_required = config.expertStreamingRequired(),
        .head_streams = admission.streamedMtpHead(config, config.expert_layout),
        .stq_experts = admission.expertStream(config).stq_experts,
        .prefetch = admission.expertStream(config).prefetch,
        .cache_bias = admission.expertStream(config).cache_bias,
        .cache_bias_auto = admission.expertStream(config).cache_bias,
        .kv_choices = kvQuantChoices(config),
        .context_cap = config.contextCap(),
        .prefill_chunk_ceiling = @import("../settings_resolve.zig").chunkCeiling(config),
        .reads_yarn = arch_config.fact(config, "reads_yarn"),
        .exclusive_decode = exclusive,
        .max_concurrent_cap = if (exclusive) 1 else @intCast(row_cap orelse sched_policy.MAX_BATCH_GROUP),
        .supports_loop = supports_loop,
        .supports_loop_exit = supports_loop_exit,
        .loop_available = supports_loop and (config.loop.baked_available or config.loop.active),
    };
}

/// The facts `model_settings.applies` decides a key's reach from, so the settings API and the loader's ignored-key lines agree.
pub fn settingsFit(config: *const model.ModelConfig) model_settings.Fit {
    return settingsFitWith(config, false);
}

/// Like `settingsFit` for an unloaded stub: derives concurrency from static/hardware arch caps without probing dynamic hooks.
pub fn stubSettingsFit(config: *const model.ModelConfig) model_settings.Fit {
    return settingsFitWith(config, true);
}

pub fn kvFormat(config: *const model.ModelConfig) ?[]const u8 {
    const tag = arch_config.tagOf(config) orelse return null;
    const format = vtable.get(tag).flags.kv_format orelse return null;
    return format(config);
}

/// Stamp the physical layout before sizing the load. An omitted flag may differ from engine_default.
pub fn configureKv(config: *model.ModelConfig, flag: ?kv_quant.KVQuantConfig) void {
    const tag = arch_config.tagOf(config) orelse return;
    if (vtable.get(tag).flags.configure_kv) |f| f(config, flag orelse config.overrides.kv_quant);
}

/// The `kv_quant` spellings this arch's cache stores when it stores fewer than all of them; empty = every width.
fn kvQuantChoices(config: *const model.ModelConfig) []const []const u8 {
    const tag = arch_config.tagOf(config) orelse return &.{};
    return vtable.get(tag).flags.kv_quant_choices;
}

/// A model-settings.json `ssd_prefetch` on an arch with no expert prefetcher is ignored with this one line, as `kv_quant` is.
pub fn settingsSsdPrefetchIgnoredLine(config: *const model.ModelConfig) ?[]const u8 {
    if (admission.expertStream(config).prefetch or model_settings.applies("ssd_prefetch", settingsFit(config)) or config.overrides.ssd_prefetch == null) return null;
    return "model-settings.json ssd_prefetch is ignored: this model has no expert prefetcher";
}

/// A non-zero `--expert-cache-bias` (flag or model setting) on an engine whose arch has no cache-favoring pick is ignored.
pub fn expertCacheBiasIgnoredLine(config: *const model.ModelConfig) ?[]const u8 {
    if (!config.expertCacheBiasSetting().isActive() or admission.expertStream(config).cache_bias) return null;
    return "[expert-bias] ignored: this model has no cache-favoring pick";
}

/// A model-settings.json `kv_quant` on an arch with no KV cache is ignored with this one line, never a refusal.
pub fn settingsKvQuantIgnoredLine(config: *const model.ModelConfig) ?[]const u8 {
    if (model_settings.applies("kv_quant", settingsFit(config)) or config.overrides.kv_quant == null) return null;
    const tag = arch_config.tagOf(config) orelse return null;
    return vtable.get(tag).flags.settings_kv_quant_ignored;
}

/// Model-settings.json loop keys on a model or load that cannot run looped decoding are ignored with one line.
pub fn settingsLoopIgnoredLine(config: *const model.ModelConfig) ?[]const u8 {
    if (supportsLoop(config)) {
        if (!supportsLoopExit(config) and config.overrides.loop_exit_cos != null) {
            return "model-settings.json loop_exit_cos is ignored: this model does not support adaptive early exit";
        }
        return null;
    }
    if (config.overrides.loop == null and config.overrides.loop_depth == null and config.overrides.loop_cd_omega == null and config.overrides.loop_cd_ref == null and config.overrides.loop_exit_cos == null) return null;
    if (arch_config.tagOf(config)) |tag| {
        if (vtable.get(tag).flags.supports_loop) return "model-settings.json loop settings are ignored: looped decoding requires Sushi Cooler";
    }
    return "model-settings.json loop settings are ignored: this model does not support looped decoding";
}

/// The boot line saying the arch serves no MTP head at all; null where it may.
pub fn mtpOffLine(config: *const model.ModelConfig) ?[]const u8 {
    const tag = arch_config.tagOf(config) orelse return null;
    return vtable.get(tag).flags.mtp_off_line;
}

/// Why a request's KV scheme is refused on this arch's cache; null when it stores it.
pub fn kvQuantRequestRefusal(config: *const model.ModelConfig, kv: kv_quant.KVQuantConfig) ?[]const u8 {
    const tag = arch_config.tagOf(config) orelse return null;
    if (vtable.get(tag).flags.kv_quant_request_refusal) |f| return f(kv);
    return null;
}

/// Collects the subcommands added by every enabled arch into `out`.
pub fn collectCommands(out: *[max_commands]Command) []const Command {
    var n: usize = 0;
    for (vtable.all()) |vt| {
        if (vt.flags.command) |c| {
            if (n < out.len) {
                out[n] = .{ .name = c.name, .runs_gpu = c.runs_gpu };
                n += 1;
            }
        }
    }
    return out[0..n];
}

/// Runs the arch subcommand `name` with the arguments after it; false when no enabled arch has it.
pub fn runCommand(allocator: std.mem.Allocator, io: std.Io, name: []const u8, rest: []const []const u8) !bool {
    for (vtable.all()) |vt| {
        if (vt.flags.command) |c| {
            if (std.mem.eql(u8, name, c.name)) {
                try c.run(allocator, io, rest).unwrap();
                return true;
            }
        }
    }
    return false;
}

/// Whether the command named `name` (an arch's or not) keeps clear of MLX.
pub fn commandSkipsGpu(name: []const u8) bool {
    var buf: [max_commands]Command = undefined;
    for (collectCommands(&buf)) |c| if (!c.runs_gpu and std.mem.eql(u8, name, c.name)) return true;
    return false;
}

const testing = std.testing;

fn built(model_type: []const u8) bool {
    return meta.ofModelType(model_type) != null;
}

test "an arch-owned flag parses its value, steps past it, and names what it expected when it refuses" {
    if (!built("qwen4_exp")) return error.SkipZigTest;
    const saved = model.shared().qwen_gdn_f32;
    defer model.shared().qwen_gdn_f32 = saved;
    var i: usize = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&.{ "--qwen-gdn", "16" }, &i).?);
    try testing.expectEqual(@as(usize, 1), i);
    try testing.expect(!model.shared().qwen_gdn_f32);
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&.{ "--qwen-gdn", "32" }, &i).?);
    try testing.expect(model.shared().qwen_gdn_f32);
    i = 0;
    const refused = parseOption(&.{ "--qwen-gdn", "8" }, &i).?.refused;
    try testing.expectEqualStrings("--qwen-gdn", refused.name);
    try testing.expectEqualStrings("expected 32 or 16", refused.expected);
    try testing.expectEqualStrings("8", refused.got);
    // A value-taking flag with no value left is not consumed: the caller reports it as unrecognized.
    i = 0;
    try testing.expect(parseOption(&.{"--qwen-gdn"}, &i) == null);
    i = 0;
    try testing.expect(parseOption(&.{ "--port", "1" }, &i) == null);
}

test "--drop-expert takes a multiple of 8 and --mtp-head-kv-quant takes no value" {
    if (built("deepseek_v41")) {
        const saved = model.shared().drop_expert;
        defer model.shared().drop_expert = saved;
        var i: usize = 0;
        try testing.expectEqual(Parsed.applied, parseOption(&.{ "--drop-expert", "16" }, &i).?);
        try testing.expectEqual(@as(u16, 16), model.shared().drop_expert);
        i = 0;
        const refused = parseOption(&.{ "--drop-expert", "7" }, &i).?.refused;
        try testing.expectEqualStrings("expected a multiple of 8 routed experts per layer (0 = off)", refused.expected);
        i = 0;
        try testing.expect(parseOption(&.{"--drop-expert"}, &i) == null);
    }
    if (built("qwen4_exp")) {
        const trunk = @import("../trunk.zig");
        const saved = trunk.Trunk.mtpHeadKvQuantFlag().*;
        defer trunk.Trunk.mtpHeadKvQuantFlag().* = saved;
        trunk.Trunk.mtpHeadKvQuantFlag().* = false;
        var i: usize = 0;
        try testing.expectEqual(Parsed.applied, parseOption(&.{ "--mtp-head-kv-quant", "--next" }, &i).?);
        try testing.expectEqual(@as(usize, 0), i);
        try testing.expect(trunk.Trunk.mtpHeadKvQuantFlag().*);
    }
}

test "--mtp-head-kv-quant is reported per arch" {
    if (!built("qwen4_exp")) return error.SkipZigTest;
    const qwen4 = model.ModelConfig{ .model_type = "qwen4_exp" };
    const given = LaunchFlagUse{ .mtp_head_kv_quant = true };
    try testing.expect(bootLineFor("--mtp-head-kv-quant", &qwen4, .{}) == null);
    try testing.expectEqualStrings("MTP head KV: following --kv-quant (--mtp-head-kv-quant)", bootLineFor("--mtp-head-kv-quant", &qwen4, given).?);
}

test "the GDN-state flag is reported per arch" {
    if (!built("qwen4_exp")) return error.SkipZigTest;
    const qwen4 = model.ModelConfig{ .model_type = "qwen4_exp" };
    const given = LaunchFlagUse{ .qwen_gdn_16 = true };
    try testing.expect(bootLineFor("--qwen-gdn", &qwen4, .{}) == null);
    try testing.expectEqualStrings("GDN state: bf16 between tokens (--qwen-gdn 16; f32 is the default; the decay gate is f32 either way)", bootLineFor("--qwen-gdn", &qwen4, given).?);
}

test "deepseek_v41 refuses the launch flags it cannot act on, and ignores a model-settings kv_quant with one line" {
    if (!built("deepseek_v41")) return error.SkipZigTest;
    var dsv41 = model.ModelConfig{ .model_type = "deepseek_v41" };
    const qwen4 = model.ModelConfig{ .model_type = "qwen4_exp" };
    try testing.expect(archFlagRefusal(&dsv41, .{}) == null);
    try testing.expect(archFlagRefusal(&dsv41, .{ .kv_quant = true }) == null);
    const all = LaunchFlagUse{ .kv_quant = true, .qwen_gdn_16 = true, .mtp_head_kv_quant = true };
    try testing.expect(archFlagRefusal(&qwen4, all) == null);
    for ([_]struct { use: LaunchFlagUse, why: []const u8 }{
        .{ .use = .{ .qwen_gdn_16 = true }, .why = "--qwen-gdn has no effect on deepseek_v41: it has no GatedDeltaNet layers; drop the flag" },
        .{ .use = .{ .mtp_head_kv_quant = true }, .why = "--mtp-head-kv-quant has no effect on deepseek_v41: its DSpark stages keep their own windows; drop the flag" },
    }) |c| {
        try testing.expectEqualStrings(c.why, archFlagRefusal(&dsv41, c.use) orelse return error.TestExpectedRefusal);
    }
    try testing.expect(kvQuantRequestRefusal(&dsv41, kv_quant.KVQuantConfig.symI8()) == null);
    try testing.expect(kvQuantRequestRefusal(&dsv41, kv_quant.KVQuantConfig.affine(8)) != null);
    try testing.expect(kvQuantRequestRefusal(&dsv41, kv_quant.KVQuantConfig.affine(4)) != null);
    try testing.expect(kvQuantRequestRefusal(&dsv41, kv_quant.KVQuantConfig.affine(6)) != null);
    try testing.expect(kvQuantRequestRefusal(&dsv41, .dense) != null);
    try testing.expect(settingsKvQuantIgnoredLine(&dsv41) == null);
    dsv41.overrides.kv_quant = kv_quant.KVQuantConfig.symI8();
    try testing.expect(settingsKvQuantIgnoredLine(&dsv41) == null);
    try testing.expect(settingsKvQuantIgnoredLine(&qwen4) == null);
}

test "Engram settings and flags are refused without tables" {
    const t = std.testing;
    const cfg: model.ModelConfig = .{ .engram_flags = .{ .rows = .auto } };
    const fit = settingsFit(&cfg);
    try t.expect(archFlagRefusal(&cfg, .{}) != null);
    var buf: [256]u8 = undefined;
    for ([_]model_settings.Edit{
        .{ .key = "engram_cache_rows", .value = .{ .string = "1M" } },
        .{ .key = "engram_resident_scales", .value = .{ .bool = false } },
    }) |item| {
        try t.expect(!model_settings.applies(item.key, fit));
        try t.expect(model_settings.refuseEdits(fit, null, &.{item}, &buf) != null);
    }
}

test "settingsFit: qwen4 and dsv41 fit flags and ssd_prefetch applicability" {
    if (!built("qwen4_exp") or !built("deepseek_v41")) return error.SkipZigTest;
    const qwen4 = model.ModelConfig{ .model_type = "qwen4_exp" };
    try testing.expect(settingsFit(&qwen4).kv_choices.len == 0 and settingsFit(&qwen4).serves_mtp);
    // A DSpark pack without STQ experts has no prefetcher, and says so at its own load.
    var dsv41 = model.ModelConfig{ .model_type = "deepseek_v41", .overrides = .{ .ssd_prefetch = .{ .pct = 30 } } };
    try testing.expect(!model_settings.applies("ssd_prefetch", settingsFit(&dsv41)));
    try testing.expect(settingsSsdPrefetchIgnoredLine(&dsv41) == null);
}

test "settingsFit: arch borrows the config's model_type, so a row keeps its own copy" {
    if (!built("qwen4_exp")) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    // A loaded entry's config owns its model_type and frees it when the entry retires or reloads.
    const model_type = try testing.allocator.dupe(u8, "qwen4_exp");
    var cfg = model.ModelConfig{ .model_type = model_type };
    var fit = settingsFit(&cfg);
    try testing.expectEqualStrings(model_type, fit.arch);
    // It borrows the config's slice: nothing of its own.
    try testing.expectEqual(model_type.ptr, fit.arch.ptr);
    // The settings row outlives the registry lock: it keeps its own copy of the arch.
    fit.arch = try arena.allocator().dupe(u8, fit.arch);
    try testing.expect(fit.arch.ptr != model_type.ptr);
    testing.allocator.free(model_type);
    try testing.expectEqualStrings("qwen4_exp", fit.arch);
    try testing.expect(fit.serves_mtp and fit.kv_choices.len == 0);
}

test "--ssd-prefetch is refused where there is no expert prefetcher, before the weights load, and its model setting is ignored there" {
    if (!built("deepseek_v41")) return error.SkipZigTest;
    for ([_]@import("../model_settings.zig").SsdPrefetchMode{ .{ .pct = 50 }, .auto }) |mode| {
        const use = LaunchFlagUse{ .ssd_prefetch = true };
        var dsv41 = model.ModelConfig{ .model_type = "deepseek_v41", .ssd_prefetch = mode };
        dsv41.overrides.ssd_prefetch = .{ .pct = 30 };
        try testing.expect(archFlagRefusal(&dsv41, use) == null);
        try testing.expect(settingsSsdPrefetchIgnoredLine(&dsv41) == null);
        for ([_][]const u8{"qwen4_exp"}) |arch| {
            if (!built(arch)) continue;
            var cfg = model.ModelConfig{ .model_type = arch, .ssd_prefetch = mode };
            try testing.expectEqualStrings("--ssd-prefetch has no effect on this model: it has no expert prefetcher; drop the flag", archFlagRefusal(&cfg, .{ .ssd_prefetch = cfg.ssd_prefetch != null }) orelse return error.TestExpectedRefusal);
            try testing.expect(archFlagRefusal(&cfg, .{}) == null);
            try testing.expect(settingsSsdPrefetchIgnoredLine(&cfg) == null);
            cfg.overrides.ssd_prefetch = .{ .pct = 30 };
            try testing.expectEqualStrings("model-settings.json ssd_prefetch is ignored: this model has no expert prefetcher", settingsSsdPrefetchIgnoredLine(&cfg).?);
        }
    }
}

test "a cache bias on a model whose router has no cache-favoring pick is ignored with one line, and where it applies with none" {
    const saved = model_settings.shared().expert_cache_bias_flag;
    defer model_settings.shared().expert_cache_bias_flag = saved;
    model_settings.shared().expert_cache_bias_flag = null;
    for ([_][]const u8{ "deepseek_v41", "qwen4_exp", "qwen4_moe" }) |arch| {
        if (!built(arch)) continue;
        var cfg = model.ModelConfig{ .model_type = arch, .expert_layout = .trellis_k4 };
        try testing.expect(expertCacheBiasIgnoredLine(&cfg) == null);
        cfg.overrides.expert_cache_bias = .{ .raw = 0.5 };
        const applies = admission.expertStream(&cfg).cache_bias;
        try testing.expectEqual(applies, expertCacheBiasIgnoredLine(&cfg) == null);
        if (!applies) try testing.expectEqualStrings("[expert-bias] ignored: this model has no cache-favoring pick", expertCacheBiasIgnoredLine(&cfg).?);
        cfg.overrides.expert_cache_bias = null;
        model_settings.shared().expert_cache_bias_flag = .{ .preset = .medium };
        try testing.expectEqual(applies, expertCacheBiasIgnoredLine(&cfg) == null);
        model_settings.shared().expert_cache_bias_flag = null;
    }
    for ([_][]const u8{ "qwen4_exp", "qwen4_moe" }) |arch| {
        if (!built(arch)) continue;
        const bf16 = model.ModelConfig{ .model_type = arch, .expert_layout = .bf16_fused, .overrides = .{ .expert_cache_bias = .{ .preset = .medium } } };
        try testing.expect(expertCacheBiasIgnoredLine(&bf16) == null);
    }
    if (built("deepseek_v41")) {
        const mxfp4 = model.ModelConfig{ .model_type = "deepseek_v41", .expert_layout = .mxfp4_w123, .overrides = .{ .expert_cache_bias = .{ .preset = .medium } } };
        try testing.expect(expertCacheBiasIgnoredLine(&mxfp4) != null);
    }
}

test "--expert-cache-bias auto is refused only when cache_bias is false and vtable binds ExpertBiasToken" {
    const eb_contract = @import("../expert_bias/contract.zig");
    const eb_preset = @import("../expert_bias/preset.zig");
    const saved = model_settings.shared().expert_cache_bias_flag;
    defer model_settings.shared().expert_cache_bias_flag = saved;
    model_settings.shared().expert_cache_bias_flag = .{ .preset = .auto };

    // Every registered arch with `cache_bias_scale` must bind a sealed `ExpertBiasToken`, unified scale, and `router_score_kind`.
    for (std.meta.tags(meta.Tag)) |tag| {
        const vt = vtable.get(tag);
        const has_scale = vt.config.cache_bias_scale != null;
        try testing.expectEqual(has_scale, vt.config.expert_bias_token != null);
        try testing.expectEqual(has_scale, vt.config.router_score_kind != null);
        if (vt.config.expert_bias_token) |tok| {
            try testing.expect(tok.isValid());
            try testing.expectEqual(eb_preset.CacheBiasScale.unified, vt.config.cache_bias_scale.?);
            try testing.expectEqual(eb_preset.CacheBiasScale.unified, tok.preset_scale);
        }
    }

    // `cache_bias = false`: refused with the "no cache-favoring pick" reason.
    if (built("deepseek_v41")) {
        const cfg = model.ModelConfig{ .model_type = "deepseek_v41", .expert_layout = .mxfp4_w123 };
        const why = archFlagRefusal(&cfg, .{}) orelse return error.TestExpectedRefusal;
        try testing.expectEqualStrings("--expert-cache-bias auto has no effect on this model: it has no cache-favoring pick; drop the flag", why);
        try testing.expect(!settingsFit(&cfg).cache_bias_auto);
    }
    if (built("hy_v4_flash")) {
        const cfg = model.ModelConfig{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused };
        const why = archFlagRefusal(&cfg, .{}) orelse return error.TestExpectedRefusal;
        try testing.expectEqualStrings("--expert-cache-bias auto has no effect on this model: it has no cache-favoring pick; drop the flag", why);
        try testing.expect(!settingsFit(&cfg).cache_bias_auto);
        const vt = vtable.get(arch_config.tagOf(&cfg).?);
        try testing.expectEqual(@as(?eb_contract.RouterScoreKind, null), vt.config.router_score_kind.?(&cfg));
    }
    // `cache_bias = true`: `auto` is mandatory and never refused.
    for ([_][]const u8{ "deepseek_v41", "qwen4_exp", "qwen4_moe", "mistral5", "hy_v4_flash" }) |arch| {
        if (!built(arch)) continue;
        const cfg = model.ModelConfig{ .model_type = arch, .expert_layout = .trellis_k4 };
        try testing.expect(archFlagRefusal(&cfg, .{}) == null);
        try testing.expect(settingsFit(&cfg).cache_bias);
        try testing.expect(settingsFit(&cfg).cache_bias_auto);
    }
    if (built("hy_v4_flash")) {
        const cfg = model.ModelConfig{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4 };
        const vt = vtable.get(arch_config.tagOf(&cfg).?);
        try testing.expectEqual(eb_contract.RouterScoreKind.positive_score_with_bias, vt.config.router_score_kind.?(&cfg).?);
    }
}

test "--drop-expert is refused on every pack but a quantized one whose experts stream, before the weights load" {
    const use = LaunchFlagUse{ .drop_expert = true };
    const why = "--drop-expert has no effect on this model: only a quantized pack whose experts stream drops them; drop the flag";
    if (built("deepseek_v41")) try testing.expect(archFlagRefusal(&model.ModelConfig{ .model_type = "deepseek_v41" }, use) == null);
    if (built("qwen4_exp")) {
        try testing.expect(archFlagRefusal(&model.ModelConfig{ .model_type = "qwen4_exp", .expert_layout = .trellis_k4 }, use) == null);
        try testing.expectEqualStrings(why, archFlagRefusal(&model.ModelConfig{ .model_type = "qwen4_exp", .expert_layout = .bf16_fused }, use) orelse return error.TestExpectedRefusal);
    }
}

test "flags: --prefill-chunk-max and --prefill-chunk-min parse 512, 1024, 2048, 4096, 8192 or 16384 rows on every model and refuse any other" {
    const saved = settings_resolve.shared().launch;
    defer settings_resolve.shared().launch = saved;
    settings_resolve.shared().launch = .{};
    var i: usize = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&.{ "--prefill-chunk-max", "16384" }, &i).?);
    try testing.expectEqual(@as(usize, 1), i);
    try testing.expectEqual(@as(?u32, 16384), settings_resolve.shared().launch.prefill_chunk_max);
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&.{ "--prefill-chunk-max", "4096" }, &i).?);
    try testing.expectEqual(@as(usize, 1), i);
    try testing.expectEqual(@as(?u32, 4096), settings_resolve.shared().launch.prefill_chunk_max);
    i = 0;
    try testing.expectEqual(Parsed.applied, parseOption(&.{ "--prefill-chunk-min", "512" }, &i).?);
    try testing.expectEqual(@as(?u32, 512), settings_resolve.shared().launch.prefill_chunk_min);
    for ([_][]const u8{ "0", "31", "256", "3000", "4095", "8193", "16385", "32768", "-1", "4k" }) |bad| for ([_][]const u8{ "--prefill-chunk-max", "--prefill-chunk-min" }) |flag| {
        i = 0;
        const refused = parseOption(&.{ flag, bad }, &i).?.refused;
        try testing.expectEqualStrings("expected 512, 1024, 2048, 4096, 8192 or 16384 rows", refused.expected);
    };
    i = 0;
    try testing.expect(parseOption(&.{"--prefill-chunk-min"}, &i) == null);
    // Every served model takes them, its settings page offers them, and no arch refuses them.
    for ([_][]const u8{ "qwen4_exp", "deepseek_v41", "mistral5" }) |arch| {
        if (!built(arch)) continue;
        const cfg = model.ModelConfig{ .model_type = arch };
        try testing.expect(archFlagRefusal(&cfg, .{}) == null);
        try testing.expect(model_settings.applies("prefill_chunk_max", settingsFit(&cfg)));
        try testing.expect(model_settings.applies("prefill_chunk_min", settingsFit(&cfg)));
        const got_choices = model_settings.findKey(&model_settings.model_keys, "prefill_chunk_max").?.choices;
        try testing.expectEqual(model_settings.chunk_choices.len, got_choices.len);
        for (model_settings.chunk_choices, got_choices) |want, got| try testing.expectEqualStrings(want, got);
    }
}

test "arch flags: --loop* flags are refused by name on architectures without supports_loop" {
    const loop_cases = [_]struct { spec: loop_spec.LoopSpec, flag: []const u8 }{
        .{ .spec = .{ .enabled = true }, .flag = "--loop" },
        .{ .spec = .{ .enabled = true, .dir = "/tmp/exp" }, .flag = "--loop" },
        .{ .spec = .{ .loop_flag_given = true, .no_loop = true }, .flag = "--loop" },
        .{ .spec = .{ .no_loop = true }, .flag = "--no-loop" },
        .{ .spec = .{ .depth = 2 }, .flag = "--loop-depth" },
        .{ .spec = .{ .cd_omega = 0.25, .cd_omega_given = true }, .flag = "--loopcd-omega" },
        .{ .spec = .{ .cd_omega = 0, .cd_omega_given = true }, .flag = "--loopcd-omega" },
        .{ .spec = .{ .cd_ref = .first, .cd_ref_given = true }, .flag = "--loopcd-ref" },
        .{ .spec = .{ .exit_cos = 0.98, .exit_cos_given = true }, .flag = "--loop-exit-cos" },
        .{ .spec = .{ .exit_cos = 1.0, .exit_cos_given = true }, .flag = "--loop-exit-cos" },
    };
    for (vtable.all()) |vt| {
        const mt = vt.model_types[0];
        const cfg = model.ModelConfig{ .model_type = mt };
        const supported = vt.flags.supports_loop;
        const exit_supported = vt.flags.supports_loop_exit;
        try testing.expectEqual(supported, supportsLoop(&cfg));
        try testing.expectEqual(exit_supported, supportsLoopExit(&cfg));
        try testing.expectEqual(exit_supported, archDeclaresLoopExit(mt));
        try testing.expect(archFlagRefusal(&cfg, .{}) == null);
        if (!supported) {
            for (loop_cases) |cs| {
                const why = archFlagRefusal(&cfg, .{ .loop = cs.spec }) orelse return error.TestExpectedRefusal;
                try testing.expect(std.mem.startsWith(u8, why, cs.flag));
                try testing.expect(std.mem.indexOf(u8, why, mt) != null);
            }
            var lines: [max_options]?[]const u8 = undefined;
            for (bootLines(&cfg, .{ .loop = .{ .enabled = true, .depth = 2 } }, &lines)) |line| {
                if (line) |l| try testing.expect(std.mem.indexOf(u8, l, "loop:") == null);
            }
        } else if (!exit_supported) {
            const why = archFlagRefusal(&cfg, .{ .loop = .{ .enabled = true, .depth = 3, .exit_cos = 0.98, .exit_cos_given = true } }) orelse return error.TestExpectedRefusal;
            try testing.expect(std.mem.indexOf(u8, why, "--loop-exit-cos is not supported on") != null);
            try testing.expect(std.mem.indexOf(u8, why, mt) != null);
            const why_one = archFlagRefusal(&cfg, .{ .loop = .{ .enabled = true, .exit_cos = 1.0, .exit_cos_given = true } }) orelse return error.TestExpectedRefusal;
            try testing.expect(std.mem.indexOf(u8, why_one, "--loop-exit-cos is not supported on") != null);
        }
    }
}

test "arch flags: digit-only integer helpers reject +N and N_N" {
    try testing.expectEqual(@as(?u32, 4096), chunkRows("4096"));
    try testing.expectEqual(@as(?u32, null), chunkRows("+4096"));
    try testing.expectEqual(@as(?u32, null), chunkRows("4_096"));
}

test "model_settings cli engram zero aliases survive parsing, mask environment and leave scales independent" {
    for ([_][]const u8{ "0", "off" }) |v| {
        const json = try std.fmt.allocPrint(std.testing.allocator, "{{\"/pack\":{{\"engram_cache_rows\":\"{s}\",\"engram_resident_scales\":true}}}}", .{v});
        defer std.testing.allocator.free(json);
        var file = try model_settings.parse(std.testing.allocator, json);
        defer file.deinit();
        const saved = file.lookup("/pack");
        try std.testing.expectEqual(@as(?u64, 0), saved.engram_cache_rows.?.value());
        const opts = @import("../engram_store_types.zig").Options.resolve(.{ .rows = @import("../flag_value.zig").EngramRows.parse(v) }, .{ .cache_rows = 1 << 20, .resident_scales = saved.engram_resident_scales }, .{ .cache_rows = 2 << 20 });
        try std.testing.expectEqual(@as(?u64, 0), opts.pins.cache_rows);
        try std.testing.expect(opts.pins.resident_scales.?);
    }
}
