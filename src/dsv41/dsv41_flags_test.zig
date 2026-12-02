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

test "dsv41 flags: --no-loop and --loop off parse cleanly, bundled auto-load logs clearly, and non-DeepSeek models stay silent" {
    const loop = @import("dsv41_loop.zig");
    const dsv41_flags = @import("dsv41_flags.zig");
    const was = .{ loop.dir, loop.meta, loop.depth_flag, loop.explicit_dir, loop.no_loop, loop.auto_loaded, loop.cd_omega, dsv41_flags.dspark_join_given };
    defer {
        loop.dir = was[0];
        loop.meta = was[1];
        loop.depth_flag = was[2];
        loop.explicit_dir = was[3];
        loop.no_loop = was[4];
        loop.auto_loaded = was[5];
        loop.cd_omega = was[6];
        dsv41_flags.dspark_join_given = was[7];
    }
    var i: usize = 0;
    try std.testing.expectEqual(flags.Parsed.applied, flags.parseOption(&.{ "--no-loop", "--next" }, &i).?);
    try std.testing.expectEqual(@as(usize, 0), i);
    try std.testing.expect(loop.no_loop and loop.meta == null);

    i = 0;
    try std.testing.expectEqual(flags.Parsed.applied, flags.parseOption(&.{ "--loop", "off" }, &i).?);
    try std.testing.expectEqual(@as(usize, 1), i);
    try std.testing.expect(loop.no_loop and loop.meta == null);

    loop.dir = "/tmp/bundle/adapters/r5a-000300";
    loop.meta = .{ .core_start = 24, .core_end = 36, .passes = 3, .entry_rank = 128, .dim = 5120, .hc = 4, .lora_scale = 2, .round = .trainer, .control = false, .entry_sha256 = @splat(0), .has_core = true, .has_coda = true };
    loop.depth_flag = 0;
    loop.explicit_dir = false;
    loop.no_loop = false;
    loop.auto_loaded = true;
    loop.cd_omega = 0.25;
    dsv41_flags.dspark_join_given = true;

    var dsv41 = model.ModelConfig{ .model_type = "deepseek_v41" };
    dsv41.dsv41 = .{ .layers = 40 };
    try std.testing.expectEqualStrings("[dsv41] loop: auto-loaded bundled adapter /tmp/bundle/adapters/r5a-000300 (depth=2)", flags.bootLineFor("--loop", &dsv41, .{}).?);
    try std.testing.expect(flags.bootLineFor("--loopcd-omega", &dsv41, .{}) != null);
    try std.testing.expect(flags.bootLineFor("--dspark-join", &dsv41, .{}) != null);

    // Non-DeepSeek models must never print [dsv41] boot lines or fail flag refusal for loop flags.
    const other = model.ModelConfig{ .model_type = "qwen4_exp" };
    try std.testing.expect(flags.bootLineFor("--loop", &other, .{}) == null);
    try std.testing.expect(flags.bootLineFor("--loopcd-omega", &other, .{}) == null);
    try std.testing.expect(flags.bootLineFor("--dspark-join", &other, .{}) == null);
    try std.testing.expect(flags.archFlagRefusal(&other, .{}) == null);
}
