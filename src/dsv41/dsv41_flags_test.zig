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
    for ([_][]const u8{ "qwen4_exp", "step5_vl", "mistral5" }) |other| {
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

test "dsv41 kv pack kernels are in the shipped catalog" {
    const custom = @import("../tensor/metallib_custom.zig");
    const specs = @import("metallib.zig").specs;
    const group = custom.RuntimeTarg{ .name = "G", .value = .{ .int = 16 } };
    const packed_inputs = [_]custom.RuntimeInput{ .{ .name = "codes", .dtype = .uint8 }, .{ .name = "scales", .dtype = .float16 }, .{ .name = "topk", .dtype = .int32 } };
    var resolved: custom.Resolved = .{};
    for ([_]custom.Dtype{ .bfloat16, .float32 }) |dt| {
        const args = [_]custom.RuntimeTarg{ group, .{ .name = "T", .value = .{ .dtype = dt } } };
        try std.testing.expect(custom.resolveSpecs(specs, "dsv41_pack_sym_i8", &.{.{ .name = "x", .dtype = dt }}, &.{ .uint8, .float16 }, &.{group}, &resolved));
        try std.testing.expect(custom.resolveSpecs(specs, "dsv41_unpack_sym_i8", packed_inputs[0..2], &.{dt}, &args, &resolved));
        try std.testing.expect(custom.resolveSpecs(specs, "dsv41_unpack_picks_sym_i8", &packed_inputs, &.{ dt, .int32 }, &args, &resolved));
    }
}

test "dsv41 kv settings offer only explicit 8" {
    const fit = flags.settingsFit(&.{ .model_type = "deepseek_v41" });
    const settings = @import("../model_settings.zig");
    try std.testing.expect(settings.applies("kv_quant", fit));
    try std.testing.expectEqual(@as(usize, 1), fit.kv_choices.len);
    try std.testing.expectEqualStrings("8", fit.kv_choices[0]);
}

test "dsv41 kv preflight prices only an explicit 8" {
    const cfg = @import("dsv41_config.zig");
    const settings = @import("../model_load/settings.zig");
    const state = @import("../runtime_state.zig").shared();
    const saved = state.configured_kv_quant;
    defer state.configured_kv_quant = saved;
    var ds = model.ModelConfig{ .model_type = "deepseek_v41" };
    var own = cfg.Config{ .head_dim = 512, .layers = 1, .kv_sources = 1, .index_sources = 1, .index_head_dim = 128 };
    own.ratios[0] = 2;
    ds.setOwnConfig(own);
    const c = cfg.ofPtr(&ds).?;
    state.configured_kv_quant = null;
    settings.applyModelSettings(&ds, .{});
    try std.testing.expectEqual(@as(u64, 288), c.compRowBytesFor());
    settings.applyModelSettings(&ds, .{ .kv_quant = .engine_default });
    try std.testing.expectEqual(@as(u64, 576), c.compRowBytesFor());
    const policy = @import("../billing/policy.zig");
    try std.testing.expect(policy.kvCacheForLaunch(&ds, null).config.isQuant());
    try std.testing.expectEqual(@as(u64, 322), c.stateBytesPerToken());
    const pool = @import("../tensor/pool_class.zig").poolBytes;
    const end = 8192;
    var caps: [cfg.max_layers]u32 = @splat(0);
    const rows = c.storeRows(0, end);
    const held = pool(rows * 512) + pool(rows * 64) + pool(rows * 64) + pool(rows * 4);
    try std.testing.expectEqual(held, c.stateReservedBytes(true, end));
    try std.testing.expectEqual(held, c.growRowStores(&caps, 0, 2, end));
    try std.testing.expectEqual(rows, caps[0]);
    try std.testing.expectEqual(@as(u64, 0), c.growRowStores(&caps, 2, 2, end));
    const kept = cfg.reservedRows(end / 2);
    try std.testing.expectEqual(pool(kept * 512) + pool(kept * 64) * 2 + pool(kept * 4), c.keptStoreBytes(end));
    state.configured_kv_quant = .engine_default;
    settings.applyModelSettings(&ds, .{});
    try std.testing.expectEqual(@as(u64, 576), c.compRowBytesFor());
    state.configured_kv_quant = null;
    settings.applyModelSettings(&ds, .{});
    try std.testing.expectEqual(@as(u64, 288), c.compRowBytesFor());
    try std.testing.expect(!policy.kvCacheForLaunch(&ds, null).config.isQuant());
    const opts = @import("../kld_abi.zig").Options;
    settings.applyKldSettings(&ds, .{ .kv_quant = .engine_default }, opts{});
    try std.testing.expect(flags.kvFormat(&ds) == null);
    settings.applyKldSettings(&ds, .{}, opts{ .kv_quant_given = true, .kv_quant_config = .engine_default });
    try std.testing.expectEqualStrings(if (c.comp_i8_keep_fp4_qat) "sym_i8_gs16-qat" else "sym_i8_gs16", flags.kvFormat(&ds).?);
    settings.applyModelSettings(&ds, .{});
    ds.kv_offload_active = true;
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .kv_quant = true }) != null);
    try std.testing.expect(flags.archFlagRefusal(&ds, .{}) == null);
    ds.kv_offload_active = false;
    try std.testing.expect(flags.archFlagRefusal(&ds, .{ .kv_offload = true, .kv_quant = true }) != null);
    // `dsv41_bill.pageGeometryFor` refuses offload geometry whenever `comp_i8` is set.
    const dsv41_bill = @import("dsv41_bill.zig");
    var i8_cfg = own;
    i8_cfg.index_topk = 64;
    try std.testing.expect(dsv41_bill.pageGeometryFor(&i8_cfg).offloaded_layers > 0);
    i8_cfg.comp_i8 = true;
    try std.testing.expectEqual(@as(u16, 0), dsv41_bill.pageGeometryFor(&i8_cfg).offloaded_layers);
}
