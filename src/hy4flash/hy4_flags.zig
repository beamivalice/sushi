//! Hy4-Flash's launch face (the `flags` slot of `arch.zig`): its words for `--think`, the KV widths its latent cache
//! stores, and the DFly2 MTP depth cap.
const std = @import("std");
const kv_quant = @import("../kv_quant_config.zig");
const model = @import("../model.zig");
const flags = @import("../arch/flags.zig");
const hy4_config = @import("hy4_config.zig");
const drafter_rows = @import("../drafter_rows.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const arch_serve = @import("../arch/handle.zig");
const log = @import("../log.zig");

pub fn cacheGeometry(config: *const model.ModelConfig) flags.CacheGeometry {
    const c = config.hy4flash orelse return .{};
    const ram = @import("hy4_ledger.zig").engramCacheRamBytes(config);
    return .{ .rows = c.engram.rows, .width = 2 * c.engram.head_dim, .max_rows = hy4_config.engram_cache_rows_max, .auto_rows = hy4_config.engramCacheRowsCapWithEnv(ram, .{}) };
}

pub fn engramKind(config: *const model.ModelConfig) flags.EngramKind {
    const c = config.hy4flash orelse return .none;
    return if (c.engram.n > 0) .rows else .none;
}

pub const think_rank = 1;
pub const think_help = "Hy4 off|high|max;\n";

/// Whether the latent cache stores `kv`: the engine's affine kv8 (the default) or BF16.
pub fn storesKv(kv: kv_quant.KVQuantConfig) bool {
    return kv.scheme == .off or (kv.scheme == .affine and kv.bits == 8 and kv.group_size == 64);
}

/// The `kv_quant` spellings the settings page may keep for this arch: the ones `storesKv` takes.
pub const kv_quant_choices = [_][]const u8{ "off", "0", "16", "8" };

/// A saved width the cache cannot store is ignored with this line; a launch flag naming one is refused with it.
pub fn kvQuantRequestRefusal(kv: kv_quant.KVQuantConfig) ?[]const u8 {
    if (storesKv(kv)) return null;
    return "Hy4-Flash's latent cache supports kv_quant 8 or off.";
}

const max_verify_drafts: u32 = hy4_config.verify_rows_max - 1;

/// Maximum DFly2 draft count supported on this Hy4-Flash config, bounded by both `dfly.draft` and the verify window.
pub fn mtpDepthCap(config: *const model.ModelConfig) ?flags.MtpDepthCap {
    const c = config.hy4flash orelse return null;
    if (c.dfly.draft == 0) return null;
    if (c.dfly.draft > max_verify_drafts) {
        return .{ .max_depth = max_verify_drafts, .label = "hy_v4_flash's verify window" };
    }
    return .{ .max_depth = c.dfly.draft, .label = "hy_v4_flash's DFly2 block" };
}

pub const serve = struct {
    pub fn loadLines(config: *const model.ModelConfig, _: arch_serve.LoadLog) void {
        const cap = mtpDepthCap(config) orelse return;
        if (config.drafterOn() and depth_bounds.active.explicit()) {
            const range = drafter_rows.Range.of(depth_bounds.active, cap.max_depth);
            log.info("[spec] DFly2 verifies {d}..{d} rows a round (--mtp-min-depth/--mtp-max-depth)\n", .{ range.min_rows, range.max_rows });
        }
    }
};

test "hy4 flags: kv_quant_choices are exactly the spellings the latent cache stores" {
    for ([_][]const u8{ "off", "0", "16", "4", "6", "8" }) |spelling| {
        const kv = kv_quant.KVQuantConfig.fromJsonValue(.{ .string = spelling }).?;
        var listed = false;
        for (kv_quant_choices) |c| listed = listed or std.mem.eql(u8, c, spelling);
        try std.testing.expectEqual(storesKv(kv), listed);
        try std.testing.expectEqual(storesKv(kv), kvQuantRequestRefusal(kv) == null);
    }
}

test "hy4 flags: mtpDepthCap honors dfly.draft and caps above the verify window" {
    var cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash" };
    try std.testing.expect(mtpDepthCap(&cfg) == null);

    cfg.hy4flash = .{ .dfly = .{ .draft = 0 } };
    try std.testing.expect(mtpDepthCap(&cfg) == null);

    cfg.hy4flash = .{ .dfly = .{ .draft = 5 } };
    const rel = mtpDepthCap(&cfg).?;
    try std.testing.expectEqual(@as(u32, 5), rel.max_depth);
    try std.testing.expectEqualStrings("hy_v4_flash's DFly2 block", rel.label);
    try std.testing.expectEqualStrings("--mtp-max-depth 6 is above hy_v4_flash's DFly2 block of 5 drafts; use 5 or lower", flags.archFlagRefusal(&cfg, .{ .mtp_max_depth = 6 }).?);
    try std.testing.expectEqualStrings("--mtp-min-depth 6 is above hy_v4_flash's DFly2 block of 5 drafts; use 5 or lower", flags.archFlagRefusal(&cfg, .{ .mtp_min_depth = 6 }).?);
    try std.testing.expect(flags.archFlagRefusal(&cfg, .{ .mtp_min_depth = 5, .mtp_max_depth = 5 }) == null);

    cfg.hy4flash = .{ .dfly = .{ .draft = 10 } };
    const capped = mtpDepthCap(&cfg).?;
    try std.testing.expectEqual(@as(u32, 7), capped.max_depth);
    try std.testing.expectEqualStrings("hy_v4_flash's verify window", capped.label);
    try std.testing.expectEqualStrings("--mtp-max-depth 8 is above hy_v4_flash's verify window of 7 drafts; use 7 or lower", flags.archFlagRefusal(&cfg, .{ .mtp_max_depth = 8 }).?);
    try std.testing.expect(flags.archFlagRefusal(&cfg, .{ .mtp_max_depth = 7 }) == null);
}

test "hy4 engram geometry matches the explicit cache bill and Off" {
    var cfg: model.ModelConfig = .{ .model_type = "hy_v4_flash", .hy4flash = .{ .engram = .{
        .n = 4,
        .head_dim = 96,
        .rows = @splat(10_000_000),
    } } };
    const status = @import("../status.zig");
    const saved = status.total_mem_override;
    defer status.total_mem_override = saved;
    status.total_mem_override = 512 << 30;
    const fit = flags.settingsFit(&cfg);
    try std.testing.expectEqual(@as(u64, 1 << 20), fit.engram_geometry.auto_rows);
    try std.testing.expectEqual(@as(u64, 8 << 20), fit.engram_geometry.max_rows);
    try std.testing.expect(fit.has_engram and !fit.has_engram_scales);
    cfg.overrides.engram_cache_rows = .@"2M";
    const ledger = @import("hy4_ledger.zig");
    try std.testing.expectEqual((@as(u64, 1604 << 20)) + 4 * @sizeOf(@import("../engram_store.zig").RowCache), ledger.engramCacheBytes(&cfg));
    try std.testing.expectEqual(fit.engram_geometry.bytes(2 << 20, false), ledger.engramCacheBytes(&cfg));
    cfg.engram_flags.rows = .off;
    try std.testing.expectEqual(@as(u64, 0), ledger.engramCacheBytes(&cfg));
}
