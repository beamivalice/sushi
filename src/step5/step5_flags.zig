//! Step-5's launch face (the `flags` slot of `arch.zig`): its words for `--think`, the KV widths its cache stores,
//! and the MTP-3 draft depth cap.
const std = @import("std");
const kv_quant = @import("../kv_quant.zig");
const model = @import("../model.zig");
const flags = @import("../arch/flags.zig");
const drafter_rows = @import("../drafter_rows.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const arch_serve = @import("../arch/handle.zig");
const log = @import("../log.zig");
const step5_config = @import("step5_config.zig");

pub const think_rank = 1;
pub const think_help = "Step-5 low|medium|high|xhigh|max;\n";

/// Maximum MTP drafts supported in one Step-5 verify round (3 MTP layers -> 4 verify rows).
pub const max_verify_drafts: u32 = 3;

/// Whether Step-5's KV cache stores `kv`: BF16 (`off`), `sym_i8` (`gs=16`), or affine group-64 (`kv8`, `kv6`, `kv4` —
/// `head_dim = 192` is an exact multiple of both 16 and 64).
pub fn storesKv(kv: kv_quant.KVQuantConfig) bool {
    return kv.scheme == .off or
        (kv.scheme == .sym_i8 and kv.bits == 8 and kv.group_size == 16) or
        (kv.scheme == .affine and kv.group_size == 64 and kv_quant.KVQuantConfig.supportedBits(kv.bits));
}

/// The `kv_quant` spellings the settings page may keep for Step-5: every spelling `storesKv` takes.
pub const kv_quant_choices = [_][]const u8{ "off", "0", "16", "4", "6", "8" };

/// A saved width the cache cannot store is ignored with this line; a launch flag naming one is refused with it.
pub fn kvQuantRequestRefusal(kv: kv_quant.KVQuantConfig) ?[]const u8 {
    if (storesKv(kv)) return null;
    return "Step-5 KV cache supports kv_quant 8 (sym_i8 group_size 16 or affine group_size 64), 6, 4 (group_size 64), or off.";
}

/// Launch-flag refusals specific to Step-5 (`--kv-offload on` with unsupported `sym_i8` KV8).
pub fn refusal(config: *const model.ModelConfig, use: flags.LaunchFlagUse) ?[]const u8 {
    if ((config.kv_offload_active or use.kv_offload) and use.kv_quant_config.scheme == .sym_i8)
        return "--kv-offload does not yet support sym_i8 KV8 on step5_vl; pass --kv-quant 4|6|off or drop --kv-offload";
    return null;
}

/// Maximum MTP draft count supported on this Step-5 config, bounded by `num_nextn_predict_layers` and the verify window.
pub fn mtpDepthCap(config: *const model.ModelConfig) ?flags.MtpDepthCap {
    const c = step5_config.ofPtr(config) orelse return null;
    if (c.num_nextn_predict_layers == 0) return null;
    if (c.num_nextn_predict_layers > max_verify_drafts) {
        return .{ .max_depth = max_verify_drafts, .label = "step5_vl's verify window" };
    }
    return .{ .max_depth = c.num_nextn_predict_layers, .label = "step5_vl's MTP head" };
}

pub const serve = struct {
    pub fn loadLines(config: *const model.ModelConfig, _: arch_serve.LoadLog) void {
        const cap = mtpDepthCap(config) orelse return;
        if (config.drafterOn() and depth_bounds.shared().active.explicit()) {
            const range = drafter_rows.Range.of(depth_bounds.shared().active, cap.max_depth);
            log.info("[spec] Step-5 MTP verifies {d}..{d} rows a round (--mtp-min-depth/--mtp-max-depth)\n", .{ range.min_rows, range.max_rows });
        }
    }
};

test "step5 flags: kv_quant_choices are exactly the spellings the cache stores" {
    for ([_][]const u8{ "off", "0", "16", "4", "6", "8" }) |spelling| {
        const kv = kv_quant.KVQuantConfig.fromJsonValue(.{ .string = spelling }).?;
        var listed = false;
        for (kv_quant_choices) |c| listed = listed or std.mem.eql(u8, c, spelling);
        try std.testing.expectEqual(storesKv(kv), listed);
        try std.testing.expectEqual(storesKv(kv), kvQuantRequestRefusal(kv) == null);
    }
}

test "step5 flags: non-64 affine group sizes and unsupported bit widths are refused" {
    try std.testing.expect(storesKv(kv_quant.KVQuantConfig.dense));
    try std.testing.expect(storesKv(kv_quant.KVQuantConfig.symI8()));
    try std.testing.expect(storesKv(kv_quant.KVQuantConfig.affine(8)));
    try std.testing.expect(storesKv(kv_quant.KVQuantConfig.affine(6)));
    try std.testing.expect(storesKv(kv_quant.KVQuantConfig.affine(4)));
    for ([_]kv_quant.KVQuantConfig{
        .{ .scheme = .affine, .bits = 8, .group_size = 32 },
        .{ .scheme = .affine, .bits = 8, .group_size = 128 },
        .{ .scheme = .sym_i8, .bits = 8, .group_size = 32 },
        .{ .scheme = .sym_i8, .bits = 8, .group_size = 64 },
        .{ .scheme = .affine, .bits = 2, .group_size = 64 },
        .{ .scheme = .affine, .bits = 5, .group_size = 64 },
    }) |bad| {
        try std.testing.expect(!storesKv(bad));
        try std.testing.expect(kvQuantRequestRefusal(bad) != null);
    }
}

test "step5 flags: mtpDepthCap honors num_nextn_predict_layers and caps above the verify window" {
    var cfg: model.ModelConfig = .{ .model_type = "step5_vl" };
    try std.testing.expect(mtpDepthCap(&cfg) == null);

    step5_config.set(&cfg, .{ .num_nextn_predict_layers = 0 });
    try std.testing.expect(mtpDepthCap(&cfg) == null);

    step5_config.set(&cfg, .{ .num_nextn_predict_layers = 3 });
    const rel = mtpDepthCap(&cfg).?;
    try std.testing.expectEqual(@as(u32, 3), rel.max_depth);
    try std.testing.expectEqualStrings("step5_vl's MTP head", rel.label);
    try std.testing.expectEqualStrings("--mtp-max-depth 4 is above step5_vl's MTP head of 3 drafts; use 3 or lower", flags.archFlagRefusal(&cfg, .{ .mtp_max_depth = 4 }).?);
    try std.testing.expectEqualStrings("--mtp-min-depth 4 is above step5_vl's MTP head of 3 drafts; use 3 or lower", flags.archFlagRefusal(&cfg, .{ .mtp_min_depth = 4 }).?);
    try std.testing.expect(flags.archFlagRefusal(&cfg, .{ .mtp_min_depth = 1, .mtp_max_depth = 3 }) == null);

    step5_config.set(&cfg, .{ .num_nextn_predict_layers = 5 });
    const capped = mtpDepthCap(&cfg).?;
    try std.testing.expectEqual(@as(u32, 3), capped.max_depth);
    try std.testing.expectEqualStrings("step5_vl's verify window", capped.label);
    try std.testing.expectEqualStrings("--mtp-max-depth 4 is above step5_vl's verify window of 3 drafts; use 3 or lower", flags.archFlagRefusal(&cfg, .{ .mtp_max_depth = 4 }).?);
    try std.testing.expect(flags.archFlagRefusal(&cfg, .{ .mtp_max_depth = 3 }) == null);
}

test "step5 flags: --kv-offload on refuses sym_i8 KV8 and accepts affine 4/6 and dense BF16" {
    const kv_mod = @import("../kv_quant_config.zig");
    var cfg: model.ModelConfig = .{ .model_type = "step5_vl" };
    const why = flags.archFlagRefusal(&cfg, .{ .kv_offload = true, .kv_quant_config = .engine_default }) orelse return error.TestExpectedRefusal;
    try std.testing.expect(std.mem.indexOf(u8, why, "--kv-quant 4|6|off") != null);
    cfg.kv_offload_active = true;
    try std.testing.expect(flags.archFlagRefusal(&cfg, .{ .kv_quant_config = kv_mod.KVQuantConfig.symI8() }) != null);
    for ([_]kv_mod.KVQuantConfig{ .dense, kv_mod.KVQuantConfig.affine(6), kv_mod.KVQuantConfig.affine(4) }) |ok| {
        try std.testing.expect(flags.archFlagRefusal(&cfg, .{ .kv_offload = true, .kv_quant_config = ok }) == null);
    }
}
