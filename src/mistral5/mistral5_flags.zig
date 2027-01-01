//! Launch settings for the packed sym_i8_gs16 DSA cache and the shared MTP head.
const std = @import("std");
const KVQuantConfig = @import("../kv_quant_config.zig").KVQuantConfig;
const ModelConfig = @import("../model.zig").ModelConfig;
const flags = @import("../arch/flags.zig");
const arch_config = @import("../arch/config.zig");
const lora_spec = @import("../lora_spec.zig");
const cooler_side = @import("../cooler_side.zig");
const m5_lora = @import("mistral5_lora.zig");
const Trunk = @import("../trunk.zig").Trunk;

// The combined CLI already registers this switch through Qwen.
const shared_option = @import("../arch/meta.zig").has("qwen4");
pub const options = if (shared_option) [_]flags.Option{} else [_]flags.Option{
    .{ .name = "--mtp-head-kv-quant", .takes_value = false, .apply = setMtpHeadKvQuant },
};

pub const help = [_]flags.HelpChunk{
    .{ .before = "  --mtp-min-depth", .text = if (shared_option)
        "                        On Mistral 5, MTP head KV uses sym_i8_gs16 by default.\n"
    else
        "  --mtp-head-kv-quant Store Mistral 5 MTP head KV in sym_i8_gs16 (default).\n" },
};

fn setMtpHeadKvQuant(_: []const u8) bool {
    Trunk.mtpHeadKvQuantFlag().* = true;
    return true;
}

pub const think_rank = 1;
pub const think_help = "Mistral 5 low|high|max (default high);\n";
pub const supports_lora = true;
pub const supports_mtp_lora = true;
pub const max_verify_drafts: u32 = @import("mistral5_types.zig").mtp_depth;
pub const kv_quant_choices = [_][]const u8{"8"};

pub fn storesKv(kv: KVQuantConfig) bool {
    return kv.scheme == .sym_i8 and kv.bits == 8 and kv.group_size == 16;
}

pub fn kvQuantRequestRefusal(kv: KVQuantConfig) ?[]const u8 {
    if (storesKv(kv)) return null;
    return "Mistral 5 requires kv_quant 8 for its sym_i8_gs16 DSA cache.";
}

pub fn mtpDepthCap(config: *const ModelConfig) ?flags.MtpDepthCap {
    const c = @import("mistral5_config.zig").Config.ofPtr(config) orelse return null;
    const head = c.mtp orelse return null;
    if (head.n_layers == 0 or head.depth == 0) return null;
    return .{ .max_depth = max_verify_drafts, .label = "Mistral 5's MTP head" };
}

/// Formats the `[mistral5] lora:` boot log line when `--lora <dir>` is active on Mistral 5.
pub fn loraBootLine(config: *const ModelConfig, active_blocks: u32, active_pairs: u32, buf: []u8) ?[]const u8 {
    if (!arch_config.isOf(config, "mistral5") or !config.lora.billedActive()) return null;
    const w_name: []const u8 = switch (config.lora.w_dtype_tag) {
        1 => "bf16",
        2 => "f16",
        3 => "f32",
        else => "f32",
    };
    const r_name: []const u8 = if (config.lora.round_tag == 1) "trainer" else "sushi";
    return std.fmt.bufPrint(
        buf,
        "[mistral5] lora: rank={d} scale={d:.3} dtype={s} round={s} blocks={d} pairs={d} ({d} KiB)",
        .{
            config.lora.rank,
            config.lora.scale,
            w_name,
            r_name,
            active_blocks,
            active_pairs,
            (config.lora.resident_bytes + 1023) / 1024,
        },
    ) catch null;
}

/// Probes planned Mistral 5 `--lora <dir>` geometry, header-only resident weight bytes,
/// and content digest before streaming budget solving, Stage-1 eviction, preflight, and pipeline scope computation.
pub fn probeLora(io: std.Io, config: *ModelConfig, model_dir: []const u8, enabled: bool) void {
    _ = model_dir;
    if (config.lora.active or !enabled or !config.lora.spec.isRequested()) return;
    const dir = config.lora.spec.dir orelse return;
    const gpa = std.heap.c_allocator;
    const pr = m5_lora.probeHeader(gpa, io, config, dir) catch |err| {
        config.lora.probe_err = @errorName(err);
        return;
    };
    config.lora.probe_err = null;
    config.lora.planned_active = true;
    config.lora.probed = true;
    config.lora.rank = pr.rank;
    config.lora.scale = pr.scale;
    config.lora.resident_bytes = pr.resident_bytes;
    config.lora.digest = pr.digest;
    config.lora.w_dtype_tag = pr.w_dtype.tag();
    config.lora.round_tag = pr.round.roundTag();
}

/// Launch-flag refusals specific to Mistral 5 (`--lora` + `--tp`, `--lora` + `--loop`, failed `--lora` header probe).
pub fn refusal(config: *const ModelConfig, use: flags.LaunchFlagUse) ?[]const u8 {
    if (lora_spec.comboRefusal(use.lora, use.loop)) |why| return why;
    if (use.lora.isRequested() and use.loop.isRequested()) return "--lora cannot be combined with --loop";
    if (use.lora.isRequested()) {
        const tp_rs = @import("../tp/slice_plan.zig").resolveRankSize(config.tp.rank, config.tp.size, config.tp.ibv_devices) catch null;
        const tp_active = (config.tp.size orelse 1) > 1 or config.tp.coord != null or config.tp.ibv_devices != null or
            (if (tp_rs) |rs| rs.size > 1 else true);
        if (tp_active) {
            return "--lora is single-rank only (incompatible with --tp)";
        }
        if (cooler_side.formatGap(config) != null) {
            return "--lora requires Sushi Cooler on mistral5; drop --lora";
        }
        if (config.lora.probe_err) |ename| {
            return std.fmt.bufPrint(
                &flags.refusal_bufs_tls.get().lora,
                "cannot load --lora '{s}': {s}",
                .{ use.lora.dir orelse "", ename },
            ) catch "cannot load --lora adapter: header validation failed";
        }
    }
    if (lora_spec.mtpComboRefusal(use.mtp_lora, use.loop)) |why| return why;
    if (use.mtp_lora.isRequested()) {
        const tp_rs = @import("../tp/slice_plan.zig").resolveRankSize(config.tp.rank, config.tp.size, config.tp.ibv_devices) catch null;
        const tp_active = (config.tp.size orelse 1) > 1 or config.tp.coord != null or config.tp.ibv_devices != null or
            (if (tp_rs) |rs| rs.size > 1 else true);
        if (tp_active) {
            return "--mtp-lora is single-rank only (incompatible with --tp)";
        }
        if (cooler_side.formatGap(config) != null) {
            return "--mtp-lora requires Sushi Cooler on mistral5; drop --mtp-lora";
        }
    }
    return null;
}

test "mistral5 flags admit only the engine kv8 setting" {
    try std.testing.expect(kvQuantRequestRefusal(.engine_default) == null);
    for ([_]KVQuantConfig{ .dense, .affine(4), .affine(6), .affine(8), .{ .scheme = .affine, .bits = 8, .group_size = 32 } }) |kv|
        try std.testing.expect(kvQuantRequestRefusal(kv) != null);
}

test "mistral5 flags cap the shared MTP layer at recurrent depth" {
    const M5Config = @import("mistral5_config.zig").Config;
    var config: ModelConfig = .{};
    try std.testing.expect(mtpDepthCap(&config) == null);
    M5Config.set(&config, try M5Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config));
    defer if (M5Config.ofMut(&config)) |c| c.deinit(std.testing.allocator);
    try std.testing.expectEqual(@import("mistral5_types.zig").mtp_depth, mtpDepthCap(&config).?.max_depth);
    M5Config.ofMut(&config).?.mtp.?.depth = 0;
    try std.testing.expect(mtpDepthCap(&config) == null);
    M5Config.ofMut(&config).?.mtp = null;
    try std.testing.expect(mtpDepthCap(&config) == null);
}

test "mistral5 accepts --mtp-head-kv-quant for the MTP cache only" {
    const M5Config = @import("mistral5_config.zig").Config;
    const saved = Trunk.mtpHeadKvQuantFlag().*;
    defer Trunk.mtpHeadKvQuantFlag().* = saved;
    Trunk.mtpHeadKvQuantFlag().* = false;
    var i: usize = 0;
    try std.testing.expectEqual(flags.Parsed.applied, flags.parseOption(&.{"--mtp-head-kv-quant"}, &i) orelse return error.UnknownFlag);
    var config: ModelConfig = .{ .model_type = "mistral5" };
    M5Config.set(&config, try M5Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").config));
    defer if (M5Config.ofMut(&config)) |c| c.deinit(std.testing.allocator);
    try std.testing.expect(flags.archFlagRefusal(&config, .{ .mtp_head_kv_quant = Trunk.mtpHeadKvQuantFlag().* }) == null);
    const c = M5Config.ofMut(&config).?;
    c.dsa.fp8_kv_cache = false;
    c.applyRuntimeFlags(Trunk.mtpHeadKvQuantFlag().*);
    try std.testing.expect(c.mtp.?.dsa.fp8_kv_cache);
    try std.testing.expect(!c.dsa.fp8_kv_cache);
}
