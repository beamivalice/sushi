//! DeepSeek-V4.1's launch-flag refusals that read its own config. MLX-free, so the host tier runs it.
const std = @import("std");
const flags = @import("../arch/flags.zig");
const model = @import("../model.zig");

test "an MTP depth flag above the DSpark block is refused, naming the flag and the block" {
    const dsv41_config = @import("dsv41_config.zig");
    var dsv41 = model.ModelConfig{ .model_type = "deepseek_v41" };
    dsv41.setOwnConfig(dsv41_config.Config{ .dspark = .{ .block = 5 } });
    const qwen4 = model.ModelConfig{ .model_type = "qwen4_exp" };
    try std.testing.expectEqualStrings("--mtp-max-depth 6 is above deepseek_v41's DSpark block of 5 drafts; use 5 or lower", flags.archFlagRefusal(&dsv41, .{ .mtp_max_depth = 6 }).?);
    try std.testing.expectEqualStrings("--mtp-min-depth 6 is above deepseek_v41's DSpark block of 5 drafts; use 5 or lower", flags.archFlagRefusal(&dsv41, .{ .mtp_min_depth = 6 }).?);
    try std.testing.expect(flags.archFlagRefusal(&dsv41, .{ .mtp_max_depth = 5, .mtp_min_depth = 5 }) == null);
    try std.testing.expect(flags.archFlagRefusal(&dsv41, .{}) == null);
    try std.testing.expect(flags.archFlagRefusal(&qwen4, .{ .mtp_max_depth = 8 }) == null);
}

test "dsv41 flags: loop flags are accepted on deepseek_v41, invalid combinations refused, non-DeepSeek refused, and zero [dsv41] loop lines on non-DeepSeek" {
    const dsv41_flags = @import("dsv41_flags.zig");
    const dsv41_loop = @import("dsv41_loop.zig");
    const dsv41_config = @import("dsv41_config.zig");
    const meta = @import("../arch/meta.zig");

    var ds = model.ModelConfig{ .model_type = "deepseek_v41" };
    ds.setOwnConfig(dsv41_config.Config{ .layers = 40 });
    try std.testing.expect(flags.supportsLoop(&ds));
    try std.testing.expect(flags.supportsLoopExit(&ds));
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{} }) == null);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .enabled = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .enabled = true, .dir = "/tmp/loop", .depth = 3, .cd_omega = 0.25, .cd_ref = .first, .cd_ref_given = true, .exit_cos = 0.98, .exit_cos_given = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .depth = 2 } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .no_loop = true } }) == null);

    // Invalid combinations on DeepSeek-V4.1 are refused by name.
    try std.testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", flags.archFlagRefusal(&ds, .{ .loop = .{ .cd_omega = 0.25 } }).?);
    try std.testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", flags.archFlagRefusal(&ds, .{ .loop = .{ .cd_omega = 0, .cd_omega_given = true } }).?);
    try std.testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", flags.archFlagRefusal(&ds, .{ .loop = .{ .cd_ref = .first, .cd_ref_given = true } }).?);
    try std.testing.expectEqualStrings("--loopcd-omega and --loopcd-ref cannot be combined with --no-loop", flags.archFlagRefusal(&ds, .{ .loop = .{ .no_loop = true, .cd_omega = 0.25 } }).?);
    try std.testing.expectEqualStrings("--loopcd-omega and --loopcd-ref cannot be combined with --no-loop", flags.archFlagRefusal(&ds, .{ .loop = .{ .no_loop = true, .cd_omega = 0, .cd_omega_given = true } }).?);
    try std.testing.expectEqualStrings("--loop-exit-cos needs --loop", flags.archFlagRefusal(&ds, .{ .loop = .{ .exit_cos = 0.98, .exit_cos_given = true } }).?);
    try std.testing.expectEqualStrings("--loop-exit-cos needs --loop", flags.archFlagRefusal(&ds, .{ .loop = .{ .exit_cos = 1.0, .exit_cos_given = true } }).?);
    try std.testing.expectEqualStrings("--loop-exit-cos cannot be combined with --no-loop", flags.archFlagRefusal(&ds, .{ .loop = .{ .no_loop = true, .exit_cos = 0.98, .exit_cos_given = true } }).?);
    try std.testing.expectEqualStrings("--loop-exit-cos cannot be combined with --no-loop", flags.archFlagRefusal(&ds, .{ .loop = .{ .no_loop = true, .exit_cos = 1.0, .exit_cos_given = true } }).?);
    try std.testing.expectEqualStrings("--loop-exit-cos acts after pass 1: it needs --loop-depth 3 or more", flags.archFlagRefusal(&ds, .{ .loop = .{ .enabled = true, .depth = 2, .exit_cos = 0.98, .exit_cos_given = true } }).?);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .enabled = true, .depth = 2, .exit_cos = 1.0, .exit_cos_given = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .enabled = true, .exit_cos = 0.98, .exit_cos_given = true } }) == null);
    try std.testing.expectEqualStrings("--loop-depth >= 2 cannot be combined with --no-loop or --loop off", flags.archFlagRefusal(&ds, .{ .loop = .{ .no_loop = true, .depth = 3 } }).?);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .no_loop = true, .depth = 1 } }) == null);
    try std.testing.expectEqualStrings("--loopcd-omega acts between passes: it needs --loop-depth 2 or more", flags.archFlagRefusal(&ds, .{ .loop = .{ .enabled = true, .depth = 1, .cd_omega = 0.25 } }).?);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .enabled = true, .depth = 1, .cd_omega = 0, .cd_omega_given = true } }) == null);

    // Boot line emits only for DeepSeek-V4.1 when loop is requested and Meta is present.
    const mt: dsv41_loop.Meta = .{
        .core_start = 24,
        .core_end = 36,
        .passes = 3,
        .entry_rank = 128,
        .dim = 5120,
        .hc = 4,
        .lora_scale = 2,
        .round = .trainer,
        .control = false,
        .entry_sha256 = @splat(0),
        .has_core = true,
        .has_coda = true,
    };
    var line_buf: [256]u8 = undefined;
    try std.testing.expect(dsv41_flags.loopBootLine(&ds, .{}, mt, &line_buf) == null);
    const active_line = dsv41_flags.loopBootLine(&ds, .{ .loop = .{ .enabled = true, .depth = 2 } }, mt, &line_buf).?;
    try std.testing.expectEqualStrings("[dsv41] loop: layers 24..35 run 2 pass(es) (3 trained, LoRA rounding trainer)", active_line);
    try std.testing.expect(std.mem.indexOf(u8, active_line, "delta_rms_match") == null);

    var mt_drm = mt;
    mt_drm.delta_rms_match = true;
    const drm_line = dsv41_flags.loopBootLine(&ds, .{ .loop = .{ .enabled = true, .depth = 2 } }, mt_drm, &line_buf).?;
    try std.testing.expectEqualStrings("[dsv41] loop: layers 24..35 run 2 pass(es) (3 trained, LoRA rounding trainer, delta_rms_match)", drm_line);
    mt_drm.control = true;
    const drm_ctrl_line = dsv41_flags.loopBootLine(&ds, .{ .loop = .{ .enabled = true } }, mt_drm, &line_buf).?;
    try std.testing.expectEqualStrings("[dsv41] loop: layers 24..35 run 1 pass(es) (3 trained, LoRA rounding trainer, delta_rms_match, control export)", drm_ctrl_line);

    // Bare --loop defaults to depth=3, cd_omega=0.15, cd_ref=.prev on DeepSeek-V4.1.
    try std.testing.expectEqual(@as(u32, 3), flags.defaultLoopDepth(&ds));
    try std.testing.expectApproxEqAbs(@as(f32, 0.15), flags.defaultLoopCdOmega(&ds), 1e-6);
    const bare_spec: dsv41_loop.LoopSpec = .{ .enabled = true };
    try std.testing.expectEqual(@as(u32, 3), mt.effectiveDepth(bare_spec));
    try std.testing.expectApproxEqAbs(@as(f32, 0.15), mt.effectiveCdOmega(bare_spec, 3), 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), mt.effectiveCdOmega(bare_spec, 1));
    try std.testing.expectEqual(dsv41_loop.CdRef.prev, mt.effectiveCdRef(bare_spec));
    try std.testing.expectEqual(@as(f32, 0.0), mt.effectiveCdOmega(.{ .enabled = true, .cd_omega = 0, .cd_omega_given = true }, 3));
    try std.testing.expectEqual(dsv41_loop.CdRef.first, mt.effectiveCdRef(.{ .enabled = true, .cd_ref = .first, .cd_ref_given = true }));

    // Non-DeepSeek models emit zero `[dsv41] loop:` lines; non-loop arches also refuse every --loop* flag by name.
    for ([_][]const u8{ "qwen4_exp", "hy_v4_flash", "step5_vl", "glm5_next", "mimo_v2" }) |other| {
        if (meta.ofModelType(other) == null) continue;
        const cfg = model.ModelConfig{ .model_type = other };
        try std.testing.expect(dsv41_flags.loopBootLine(&cfg, .{ .loop = .{ .enabled = true } }, mt, &line_buf) == null);
        if (std.mem.eql(u8, other, "qwen4_exp")) continue;
        try std.testing.expect(!flags.supportsLoop(&cfg));
        const why = flags.archFlagRefusal(&cfg, .{ .loop = .{ .enabled = true, .depth = 2 } }) orelse return error.TestExpectedRefusal;
        try std.testing.expect(std.mem.startsWith(u8, why, "--loop"));
        try std.testing.expect(std.mem.indexOf(u8, why, other) != null);
    }
}

test "dsv41 probeLoop skips out-of-range cores and unrepresentable extra layers" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "loop.json", .data =
        \\{"format":"sushi-dsv41-loop-v1","core":[0,2147483648],"passes":3,"lora_round":"trainer","lora_scale":1,
        \\"entry_sha256":"0000000000000000000000000000000000000000000000000000000000000000",
        \\"adapters":{},"entry_rank":4,"hidden":8,"hc_mult":4}
    });
    const mt = try @import("dsv41_loop.zig").readMetaFromDir(std.testing.allocator, io, dir);
    try std.testing.expectEqual(1 << 31, mt.core_end);
    var cfg = model.ModelConfig{ .model_type = "deepseek_v41" };
    cfg.setOwnConfig(@import("dsv41_config.zig").Config{ .layers = 40 });
    cfg.loop.spec = .{ .enabled = true, .dir = dir, .depth = 2 };
    const probeLoop = @import("dsv41_flags.zig").probeLoop;
    probeLoop(io, &cfg, dir, true);
    try std.testing.expect(!cfg.loop.planned_active);
    cfg.clearOwnConfig();
    cfg.num_hidden_layers = 0;
    cfg.loop.spec.depth = 3;
    probeLoop(io, &cfg, dir, true);
    try std.testing.expect(!cfg.loop.planned_active);
}
