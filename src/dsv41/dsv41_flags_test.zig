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
    try std.testing.expectEqual(.none, cfg.cooler.ask);
    cfg.overrides.cooler = false;
    cfg.stampCooler();
    try std.testing.expectEqual(.setting, cfg.cooler.ask);
    cfg.cooler.flag = false;
    cfg.stampCooler();
    try std.testing.expectEqual(.flag, cfg.cooler.ask);
    cfg.cooler.flag = null;
    cfg.overrides.cooler = true;
    cfg.stampCooler();
    try std.testing.expectEqual(.none, cfg.cooler.ask);
}

test "dsv41 flags: a Cooler load refuses DFlash2 by the rule every Cooler load takes, naming its own opt-out; its own reasons come first" {
    var c: model.ModelConfig = .{ .model_type = "deepseek_v41", .cooler = .{ .for_test = true } };
    try std.testing.expectEqualStrings("--drafter is not served on Sushi Cooler: DFlash2 runs on MLX only; drop the flag, or pass --ds41-mlx-engine", flags.archFlagRefusal(&c, .{ .drafter = true }).?);
    try std.testing.expect(std.mem.startsWith(u8, flags.archFlagRefusal(&c, .{ .kv_quant = true, .drafter = true }).?, "--kv-quant has no effect on deepseek_v41"));
}

test "dsv41 flags: loop flags are accepted on deepseek_v41, invalid combinations refused, non-DeepSeek refused, and zero [dsv41] loop lines on non-DeepSeek" {
    const dsv41_flags = @import("dsv41_flags.zig");
    const dsv41_loop = @import("dsv41_loop.zig");
    const registry = @import("../arch/registry.zig");

    var ds = model.ModelConfig{ .model_type = "deepseek_v41" };
    ds.dsv41 = .{ .layers = 40 };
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
        if (registry.ofModelType(other) == null) continue;
        const cfg = model.ModelConfig{ .model_type = other };
        try std.testing.expect(dsv41_flags.loopBootLine(&cfg, .{ .loop = .{ .enabled = true } }, mt, &line_buf) == null);
        if (std.mem.eql(u8, other, "qwen4_exp")) continue;
        try std.testing.expect(!flags.supportsLoop(&cfg));
        const why = flags.archFlagRefusal(&cfg, .{ .loop = .{ .enabled = true, .depth = 2 } }) orelse return error.TestExpectedRefusal;
        try std.testing.expect(std.mem.startsWith(u8, why, "--loop"));
        try std.testing.expect(std.mem.indexOf(u8, why, other) != null);
    }

    // MLX opt-outs disable loop support and refuse `--loop` cleanly before weights load, while `--no-loop` / `--loop off` stay accepted.
    ds.cooler.ask = .flag;
    try std.testing.expect(!flags.supportsLoop(&ds));
    try std.testing.expect(std.mem.indexOf(u8, flags.archFlagRefusal(&ds, .{ .loop = .{ .enabled = true } }).?, "--ds41-mlx-engine") != null);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .no_loop = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .loop_flag_given = true, .no_loop = true } }) == null);
    ds.cooler.ask = .setting;
    try std.testing.expect(!flags.supportsLoop(&ds));
    try std.testing.expect(std.mem.indexOf(u8, flags.archFlagRefusal(&ds, .{ .loop = .{ .enabled = true } }).?, "ds41_cooler") != null);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .no_loop = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .loop = .{ .loop_flag_given = true, .no_loop = true } }) == null);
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
    var cfg = model.ModelConfig{ .model_type = "deepseek_v41", .dsv41 = .{ .layers = 40 } };
    cfg.loop.spec = .{ .enabled = true, .dir = dir, .depth = 2 };
    const probeLoop = @import("dsv41_flags.zig").probeLoop;
    probeLoop(io, &cfg, dir, true);
    try std.testing.expect(!cfg.loop.planned_active);
    cfg.dsv41 = null;
    cfg.num_hidden_layers = 0;
    cfg.loop.spec.depth = 3;
    probeLoop(io, &cfg, dir, true);
    try std.testing.expect(!cfg.loop.planned_active);
}
