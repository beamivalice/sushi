//! Where a load runs, decided in one place for every arch: Sushi Cooler, the engine of our own, or MLX. An arch on
//! Sushi Cooler declares it (`cooler`); one with an opt-out also declares the loads it cannot run there yet
//! (`coolerGap`). The user's opt-out, the arch's gap and a test's side are read here and nowhere else (lint
//! `cooler-side-query`). The answer is a pure function of the config, so a load's side is fixed for its life.
const std = @import("std");
const builtin = @import("builtin");
const log = @import("log.zig");
const mlx = @import("mlx.zig");
const model = @import("model.zig");
const expert_quant = @import("expert_quant.zig");
const registry = @import("arch/registry.zig");
const arch_config = @import("arch/config.zig");

pub const Side = union(enum) {
    engine,
    /// The arch has no Sushi Cooler.
    mlx_no_engine,
    /// The arch's launch flag (`cooler.opt_out.flag`).
    mlx_by_flag,
    /// The model setting (`cooler.opt_out.setting`) turned Sushi Cooler off.
    mlx_by_setting,
    /// The arch cannot run this load on Sushi Cooler yet, for the reason it gives.
    mlx_gap: []const u8,
    /// A test that names no side keeps MLX.
    mlx_in_test,
};

comptime {
    for (std.meta.tags(registry.Tag)) |t| if (arch_config.cooler(t)) |c| {
        const gap = @hasDecl(registry.Mod(t), "coolerGap");
        if (c.opt_out) |o| {
            if (!gap) @compileError(@tagName(t) ++ " declares the Sushi Cooler opt-out " ++ o.flag ++ " without coolerGap");
        } else if (gap) @compileError(@tagName(t) ++ " has no MLX route for coolerGap to send a load to");
    };
}

pub fn sideOf(config: *const model.ModelConfig) Side {
    const tag = arch_config.tagOf(config) orelse return .mlx_no_engine;
    return switch (tag) {
        inline else => |t| sideFor(comptime arch_config.cooler(t), registry.Mod(t), config),
    };
}

/// The side of a load whose arch declares `cooler` and, beside an opt-out, `M.coolerGap`.
fn sideFor(comptime cooler: ?arch_config.Cooler, comptime M: type, config: *const model.ModelConfig) Side {
    const c = cooler orelse return .mlx_no_engine;
    if (c.opt_out == null) return .engine;
    switch (config.cooler.ask) {
        .flag => return .mlx_by_flag,
        .setting => return .mlx_by_setting,
        .none => {},
    }
    if (M.coolerGap(config)) |why| return .{ .mlx_gap = why };
    // The tests written against MLX keep it; the engine's own tests name the engine.
    if (comptime builtin.is_test) return if (config.cooler.for_test orelse false) .engine else .mlx_in_test;
    return .engine;
}

/// Whether the load of `config` runs on the engine of our own. Every hook that differs by side asks here.
pub fn onEngine(config: *const model.ModelConfig) bool {
    return sideOf(config) == .engine;
}

/// The stream a load of `config` runs on when it is the engine's; null for the thread's GPU stream.
pub fn stream(config: *const model.ModelConfig) ?mlx.mlx_stream {
    return if (onEngine(config)) mlx.engine.stream() else null;
}

/// Who kept a load on MLX: the user's flag, else the model setting, else nobody. Stamped once at the load.
pub fn stamp(config: *model.ModelConfig, on: bool, by_flag: bool) void {
    config.cooler.ask = if (on) .none else if (by_flag) .flag else .setting;
}

/// A test names the side its load runs on, before the load.
pub fn forTest(config: *model.ModelConfig, on: bool) void {
    config.cooler.for_test = on;
}

/// The load line of `config`'s side after `what` (the arch's own words for the forwards it moves), naming the arch's
/// flag and setting.
pub fn line(buf: []u8, what: []const u8, config: *const model.ModelConfig) []const u8 {
    const o = optOutOf(config) orelse arch_config.CoolerOptOut{ .flag = "", .setting = "" };
    return switch (sideOf(config)) {
        .engine => std.fmt.bufPrint(buf, "{s}: on Sushi Cooler, the engine of our own", .{what}),
        .mlx_no_engine => std.fmt.bufPrint(buf, "{s}: on MLX", .{what}),
        .mlx_by_flag => std.fmt.bufPrint(buf, "{s}: on MLX because {s} was given (Sushi Cooler is off)", .{ what, o.flag }),
        .mlx_by_setting => std.fmt.bufPrint(buf, "{s}: on MLX because model-settings.json {s} is off (Sushi Cooler is off)", .{ what, o.setting }),
        .mlx_gap => |why| std.fmt.bufPrint(buf, "{s}: on MLX: {s}", .{ what, why }),
        .mlx_in_test => std.fmt.bufPrint(buf, "{s}: on MLX (a test that names no side)", .{what}),
    } catch what;
}

fn optOutOf(config: *const model.ModelConfig) ?arch_config.CoolerOptOut {
    const tag = arch_config.tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| arch_config.coolerOptOut(t),
    };
}

/// Why a load or on-disk pack is leaving in Sushi 2.0 (retiring arch, MLX fallback opt-out, or MLX-only format/drafter).
pub const V2Deprecation = struct {
    kind: Kind,
    detail: []const u8 = "",

    pub const Kind = enum {
        retiring_arch,
        mlx_by_flag,
        mlx_by_setting,
        mlx_format_or_drafter,
    };
};

/// Minimal config facts from an unloaded directory (`model_discovery.StubMeta`) used to check Sushi 2.0 deprecation
/// without reading full weights or dragging MLX into discovery.
pub const StubProbe = struct {
    found: bool = false,
    quant_bits: u32 = 0,
    expert_quant_present: bool = false,
    expert_quant_codebook: ?expert_quant.expert_exl3.Codebook = null,
    trunk_quant_present: bool = false,
    trunk_quant_codebook: ?expert_quant.expert_exl3.Codebook = null,
    mtp_quant_present: bool = false,
    mtp_quant_codebook: ?expert_quant.expert_exl3.Codebook = null,
    cooler_setting_off: bool = false,
};

fn coolerGapOf(config: *const model.ModelConfig) ?[]const u8 {
    const tag = arch_config.tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime arch_config.coolerOptOut(t) != null) registry.Mod(t).coolerGap(config) else null,
    };
}

/// Whether `config` uses an architecture or MLX-only path that is removed in Sushi 2.0; null for Cooler-ready kept loads.
pub fn v2Deprecation(config: *const model.ModelConfig) ?V2Deprecation {
    if (arch_config.isDeprecatedArchType(config.model_type)) {
        return .{ .kind = .retiring_arch, .detail = config.model_type };
    }
    if (arch_config.tagOf(config) == null) return null;
    // Check an intrinsic pack/drafter gap before flag/setting opt-out so an affine pack loaded with
    // `--*-mlx-engine` does not get misleading advice to drop the flag to run on Sushi Cooler.
    if (coolerGapOf(config)) |why| return .{ .kind = .mlx_format_or_drafter, .detail = why };
    const o = optOutOf(config);
    return switch (sideOf(config)) {
        .engine, .mlx_in_test => null,
        .mlx_no_engine => .{ .kind = .retiring_arch, .detail = config.model_type },
        .mlx_by_flag => .{ .kind = .mlx_by_flag, .detail = if (o) |opt| opt.flag else "MLX engine flag" },
        .mlx_by_setting => .{ .kind = .mlx_by_setting, .detail = if (o) |opt| opt.setting else "MLX engine setting" },
        .mlx_gap => |why| .{ .kind = .mlx_format_or_drafter, .detail = why },
    };
}

/// Whether an unloaded model on disk (`arch_type` + parsed `StubProbe`) is retiring or MLX-only in Sushi 2.0.
pub fn stubV2Deprecation(arch_type: []const u8, probe: StubProbe) ?V2Deprecation {
    if (arch_type.len == 0) return null;
    if (arch_config.isDeprecatedArchType(arch_type)) {
        return .{ .kind = .retiring_arch, .detail = arch_type };
    }
    const tag = arch_config.tagOfType(arch_type) orelse return null;
    var cfg: model.ModelConfig = .{ .model_type = arch_type };
    if (model.cooler_off.contains(tag)) {
        cfg.cooler.ask = .flag;
    } else if (probe.cooler_setting_off) {
        cfg.cooler.ask = .setting;
    }
    if (probe.found) {
        cfg.quant_bits = probe.quant_bits;
        if (probe.expert_quant_present) {
            cfg.expert_layout = .exl3_k4;
            cfg.expert_quant_codebook = probe.expert_quant_codebook orelse .alpha;
        } else if (probe.quant_bits > 0) {
            cfg.expert_layout = .quantized_split;
        } else {
            cfg.expert_layout = .bf16_fused;
        }
        if (probe.trunk_quant_present) {
            cfg.trunk_quant = .{ .codebook = probe.trunk_quant_codebook orelse .alpha };
        }
        if (probe.mtp_quant_present) {
            cfg.mtp_expert_quant = .{
                .rate = .{ .n = 64 },
                .codebook = probe.mtp_quant_codebook orelse .alpha,
                .window = .w15,
            };
        }
        return v2Deprecation(&cfg);
    }
    if (cfg.cooler.ask != .none) return v2Deprecation(&cfg);
    return null;
}

/// Human-readable Sushi 2.0 deprecation notice for UI/API surfaces.
pub fn formatV2DeprecationNotice(buf: []u8, dep: V2Deprecation) []const u8 {
    return switch (dep.kind) {
        .retiring_arch => arch_config.v2_arch_deprecation_notice,
        .mlx_by_flag => std.fmt.bufPrint(buf, "Leaving in Sushi 2.0: {s} (MLX fallback) is being removed. Drop {s} to use Sushi Cooler, or install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install ++ ".", .{ dep.detail, dep.detail }) catch arch_config.v2_arch_deprecation_notice,
        .mlx_by_setting => std.fmt.bufPrint(buf, "Leaving in Sushi 2.0: {s}=false (MLX fallback) is being removed. Re-enable Sushi Cooler in model settings, or install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install ++ ".", .{dep.detail}) catch arch_config.v2_arch_deprecation_notice,
        .mlx_format_or_drafter => std.fmt.bufPrint(buf, "Leaving in Sushi 2.0: MLX-only format or drafter ({s}). Use a Sushi Cooler pack, or install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install ++ ".", .{dep.detail}) catch arch_config.v2_arch_deprecation_notice,
    };
}

/// Convenience: formats the Sushi 2.0 deprecation notice for `config`, or null when not deprecated.
pub fn v2DeprecationNotice(buf: []u8, config: *const model.ModelConfig) ?[]const u8 {
    const dep = v2Deprecation(config) orelse return null;
    return formatV2DeprecationNotice(buf, dep);
}

/// Convenience: formats the Sushi 2.0 deprecation notice for an unloaded model, or null when not deprecated.
pub fn stubV2DeprecationNotice(buf: []u8, arch_type: []const u8, probe: StubProbe) ?[]const u8 {
    const dep = stubV2Deprecation(arch_type, probe) orelse return null;
    return formatV2DeprecationNotice(buf, dep);
}

/// Formats the yellow CLI warning emitted when loading a model/path that is leaving in Sushi 2.0.
pub fn v2DeprecationWarning(buf: []u8, config: *const model.ModelConfig) ?[]const u8 {
    const dep = v2Deprecation(config) orelse return null;
    return switch (dep.kind) {
        .retiring_arch => std.fmt.bufPrint(buf, "warning: {s} is leaving in Sushi 2.0. To keep running it after upgrading, install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install, .{dep.detail}) catch "warning: this architecture is leaving in Sushi 2.0; install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install,
        .mlx_by_flag => std.fmt.bufPrint(buf, "warning: {s} (MLX fallback) is leaving in Sushi 2.0. Drop {s} to run on Sushi Cooler, or install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install, .{ dep.detail, dep.detail }) catch "warning: MLX fallback is leaving in Sushi 2.0; install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install,
        .mlx_by_setting => std.fmt.bufPrint(buf, "warning: {s}=false (MLX fallback) is leaving in Sushi 2.0. Re-enable Sushi Cooler, or install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install, .{dep.detail}) catch "warning: MLX fallback is leaving in Sushi 2.0; install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install,
        .mlx_format_or_drafter => std.fmt.bufPrint(buf, "warning: this MLX-only load ({s}) is leaving in Sushi 2.0. Use a Sushi Cooler pack, or install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install, .{dep.detail}) catch "warning: this MLX-only load is leaving in Sushi 2.0; install Sushi 1 side-by-side: " ++ arch_config.v2_sushi1_install,
    };
}

/// Logs a yellow CLI warning if `config` uses an architecture or MLX-only path leaving in Sushi 2.0.
pub fn logV2DeprecationWarning(config: *const model.ModelConfig) void {
    var buf: [384]u8 = undefined;
    if (v2DeprecationWarning(&buf, config)) |msg| log.warnYellow(msg);
}

test "cooler side: an arch on Sushi Cooler with no opt-out runs every load there, whatever the asks or a test's side" {
    const only: arch_config.Cooler = .{ .opt_out = null };
    var c: model.ModelConfig = .{ .model_type = "cooler_only" };
    try std.testing.expect(sideFor(only, struct {}, &c) == .engine);
    c.cooler.ask = .flag;
    try std.testing.expect(sideFor(only, struct {}, &c) == .engine);
    c.cooler.ask = .setting;
    try std.testing.expect(sideFor(only, struct {}, &c) == .engine);
    c.cooler.for_test = false;
    try std.testing.expect(sideFor(only, struct {}, &c) == .engine);
}

test "cooler side: an opt-out arch reads the asks, then its gap, then a test's side; an arch without Sushi Cooler stays on MLX" {
    const Gapped = struct {
        pub fn coolerGap(config: *const model.ModelConfig) ?[]const u8 {
            return if (config.quant_bits == 4) "no 4-bit packs" else null;
        }
    };
    const opt: arch_config.Cooler = .{ .opt_out = .{ .flag = "--x-mlx-engine", .setting = "x_cooler" } };
    var c: model.ModelConfig = .{ .model_type = "opt_out", .cooler = .{ .for_test = true } };
    try std.testing.expect(sideFor(opt, Gapped, &c) == .engine);
    c.cooler.ask = .flag;
    try std.testing.expect(sideFor(opt, Gapped, &c) == .mlx_by_flag);
    c.cooler.ask = .setting;
    try std.testing.expect(sideFor(opt, Gapped, &c) == .mlx_by_setting);
    c.cooler.ask = .none;
    c.quant_bits = 4;
    try std.testing.expectEqualStrings("no 4-bit packs", sideFor(opt, Gapped, &c).mlx_gap);
    c.quant_bits = 0;
    c.cooler.for_test = null;
    try std.testing.expect(sideFor(opt, Gapped, &c) == .mlx_in_test);
    try std.testing.expect(sideFor(null, Gapped, &c) == .mlx_no_engine);
}

test "v2 deprecation: retiring archs and MLX fallback loads report deprecation, kept Cooler loads stay clean" {
    var notice_buf: [384]u8 = undefined;
    var warn_buf: [384]u8 = undefined;
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        const mt = registry.Mod(t).model_types[0];
        var cfg: model.ModelConfig = .{ .model_type = mt, .cooler = .{ .for_test = true } };
        if (comptime registry.deprecatedInV2(t)) {
            const dep = v2Deprecation(&cfg).?;
            try std.testing.expectEqual(V2Deprecation.Kind.retiring_arch, dep.kind);
            const notice = v2DeprecationNotice(&notice_buf, &cfg).?;
            try std.testing.expect(std.mem.indexOf(u8, notice, "sushi@1") != null);
            const warn = v2DeprecationWarning(&warn_buf, &cfg).?;
            try std.testing.expect(std.mem.indexOf(u8, warn, "sushi1") != null);
            try std.testing.expect(stubV2Deprecation(mt, .{ .found = false }) != null);
        } else {
            try std.testing.expect(v2Deprecation(&cfg) == null);
            try std.testing.expect(v2DeprecationNotice(&notice_buf, &cfg) == null);
            try std.testing.expect(stubV2Deprecation(mt, .{ .found = true, .expert_quant_present = true, .expert_quant_codebook = .spec1 }) == null);
            if (comptime arch_config.coolerOptOut(t)) |opt| {
                cfg.cooler.ask = .flag;
                const by_flag = v2Deprecation(&cfg).?;
                try std.testing.expectEqual(V2Deprecation.Kind.mlx_by_flag, by_flag.kind);
                try std.testing.expectEqualStrings(opt.flag, by_flag.detail);
                try std.testing.expect(std.mem.indexOf(u8, v2DeprecationNotice(&notice_buf, &cfg).?, opt.flag) != null);

                cfg.cooler.ask = .setting;
                const by_setting = v2Deprecation(&cfg).?;
                try std.testing.expectEqual(V2Deprecation.Kind.mlx_by_setting, by_setting.kind);
                try std.testing.expectEqualStrings(opt.setting, by_setting.detail);
                try std.testing.expect(stubV2Deprecation(mt, .{ .found = false, .cooler_setting_off = true }).?.kind == .mlx_by_setting);

                cfg.cooler.ask = .none;
                cfg.quant_bits = 4;
                if (registry.Mod(t).coolerGap(&cfg) != null) {
                    try std.testing.expectEqual(V2Deprecation.Kind.mlx_format_or_drafter, v2Deprecation(&cfg).?.kind);
                    // Even with the opt-out flag set, an intrinsic format gap reports mlx_format_or_drafter (not "drop flag").
                    cfg.cooler.ask = .flag;
                    try std.testing.expectEqual(V2Deprecation.Kind.mlx_format_or_drafter, v2Deprecation(&cfg).?.kind);
                    cfg.cooler.ask = .none;
                    try std.testing.expectEqual(V2Deprecation.Kind.mlx_format_or_drafter, stubV2Deprecation(mt, .{ .found = true, .quant_bits = 4 }).?.kind);
                }
                cfg.quant_bits = 0;
                cfg.dflash.loaded = true;
                if (registry.Mod(t).coolerGap(&cfg) != null) {
                    try std.testing.expectEqual(V2Deprecation.Kind.mlx_format_or_drafter, v2Deprecation(&cfg).?.kind);
                    // Combined --drafter + --*-mlx-engine reports the drafter gap rather than advising dropping the flag.
                    cfg.cooler.ask = .flag;
                    try std.testing.expectEqual(V2Deprecation.Kind.mlx_format_or_drafter, v2Deprecation(&cfg).?.kind);
                    cfg.cooler.ask = .none;
                }
            }
        }
    }
    // Unknown / unbuilt non-deprecated model types are never falsely flagged as retiring_arch.
    const unknown_cfg: model.ModelConfig = .{ .model_type = "example_unknown_arch" };
    try std.testing.expect(v2Deprecation(&unknown_cfg) == null);
}
