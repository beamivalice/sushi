//! DeepSeek-V4.1's launch-flag refusals that read its own config. MLX-free, so the host tier runs it.
const std = @import("std");
const flags = @import("../arch/flags.zig");
const model = @import("../model.zig");

test "an MTP depth flag above the DSpark block is refused, naming the flag and the block" {
    var dsv41 = model.ModelConfig{ .model_type = "deepseek_v41" };
    dsv41.dsv41 = .{ .dspark = .{ .block = 5 } };
    const qwen4 = model.ModelConfig{ .model_type = "qwen4_exp" };
    try std.testing.expectEqualStrings("--mtp-max-depth 6 is above deepseek_v41's DSpark block of 5 drafts; use 5 or lower", flags.archFlagRefusal(&dsv41, .{ .mtp_max_depth = 6 }).?);
    try std.testing.expectEqualStrings("--mtp-min-depth 6 is above deepseek_v41's DSpark block of 5 drafts; use 5 or lower", flags.archFlagRefusal(&dsv41, .{ .mtp_min_depth = 6 }).?);
    try std.testing.expect(flags.archFlagRefusal(&dsv41, .{ .mtp_max_depth = 5, .mtp_min_depth = 5 }) == null);
    try std.testing.expect(flags.archFlagRefusal(&dsv41, .{}) == null);
    try std.testing.expect(flags.archFlagRefusal(&qwen4, .{ .mtp_max_depth = 8 }) == null);
}

test "the settings page offers ds41_cooler for the release's own layout as for an STQ pack" {
    var dsv41 = model.ModelConfig{ .model_type = "deepseek_v41" };
    dsv41.dsv41 = .{};
    const lim = @import("../model_settings.zig").limit("ds41_cooler", flags.settingsFit(&dsv41));
    try std.testing.expect(lim.isEmpty());
}

test "the Sushi Cooler choice reaches the DeepSeek config: the flag, else the setting, else nothing asked" {
    var cfg = model.ModelConfig{ .model_type = "deepseek_v41" };
    cfg.dsv41 = .{};
    cfg.stampCooler();
    try std.testing.expectEqual(.none, cfg.cooler_ask);
    cfg.cooler_override = false;
    cfg.stampCooler();
    try std.testing.expectEqual(.setting, cfg.cooler_ask);
    cfg.cooler_flag = false;
    cfg.stampCooler();
    try std.testing.expectEqual(.flag, cfg.cooler_ask);
    cfg.cooler_flag = null;
    cfg.cooler_override = true;
    cfg.stampCooler();
    try std.testing.expectEqual(.none, cfg.cooler_ask);
}

test "dsv41 flags: a Cooler load refuses DFlash2 by the rule every Cooler load takes, naming its own opt-out; its own reasons come first" {
    var c: model.ModelConfig = .{ .model_type = "deepseek_v41", .cooler_for_test = true };
    try std.testing.expectEqualStrings("--drafter is not served on Sushi Cooler: DFlash2 runs on MLX only; drop the flag, or pass --ds41-mlx-engine", flags.archFlagRefusal(&c, .{ .drafter = true }).?);
    try std.testing.expect(std.mem.startsWith(u8, flags.archFlagRefusal(&c, .{ .kv_quant = true, .drafter = true }).?, "--kv-quant has no effect on deepseek_v41"));
}

test "dsv41 flags: --loopcd-omega and --loopcd-ref parse as arch options, name what they expect, and need --loop" {
    const loop = @import("dsv41_loop.zig");
    const was = .{ loop.meta, loop.depth_flag, loop.cd_omega, loop.cd_ref, loop.cd_ref_given };
    defer {
        loop.meta = was[0];
        loop.depth_flag = was[1];
        loop.cd_omega = was[2];
        loop.cd_ref = was[3];
        loop.cd_ref_given = was[4];
    }
    loop.meta = null;
    loop.depth_flag = 0;
    var i: usize = 0;
    try std.testing.expectEqual(flags.Parsed.applied, flags.parseOption(&.{ "--loopcd-omega", "0.25" }, &i).?);
    try std.testing.expect(i == 1 and loop.cd_omega == 0.25);
    i = 0;
    try std.testing.expectEqual(flags.Parsed.applied, flags.parseOption(&.{ "--loopcd-ref", "first" }, &i).?);
    try std.testing.expect(i == 1 and loop.cd_ref == .first);
    i = 0;
    const bad = flags.parseOption(&.{ "--loopcd-omega", "-1" }, &i).?.refused;
    try std.testing.expectEqualStrings("expected a LoopCD weight in 0..4", bad.expected);
    i = 0;
    try std.testing.expectEqualStrings("expected first or prev", flags.parseOption(&.{ "--loopcd-ref", "last" }, &i).?.refused.expected);
    var dsv41 = model.ModelConfig{ .model_type = "deepseek_v41" };
    dsv41.dsv41 = .{ .layers = 43 };
    try std.testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop <dir>", flags.archFlagRefusal(&dsv41, .{}).?);
}

test "dsv41 flags: --dspark-join takes a request count in 2..16 as an arch option and names what it expects" {
    const dsv41_flags = @import("dsv41_flags.zig");
    const sched = @import("dsv41_sched.zig");
    const was = .{ sched.rows_company_min, dsv41_flags.dspark_join_given };
    defer {
        sched.rows_company_min = was[0];
        dsv41_flags.dspark_join_given = was[1];
    }
    for ([_][]const u8{ "1", "17", "0", "-2", "2.5", "x", "" }) |bad| {
        var i: usize = 0;
        try std.testing.expectEqualStrings("expected a request count in 2..16", flags.parseOption(&.{ "--dspark-join", bad }, &i).?.refused.expected);
    }
    try std.testing.expectEqual(@as(usize, 3), sched.rows_company_min);
    var i: usize = 0;
    try std.testing.expectEqual(flags.Parsed.applied, flags.parseOption(&.{ "--dspark-join", "2" }, &i).?);
    try std.testing.expect(i == 1 and sched.rows_company_min == 2 and dsv41_flags.dspark_join_given);
}
