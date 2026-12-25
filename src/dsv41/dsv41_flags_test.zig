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
    for ([_][]const u8{ "qwen4_exp", "mistral5" }) |other| {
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

test "dsv41 bill: pageGeometryFor and spillBytesPerRequest cap offloaded layers at max_kv_sources (16)" {
    const cfg = @import("dsv41_config.zig");
    const dsv41_bill = @import("dsv41_bill.zig");
    var c = cfg.Config{
        .layers = 20,
        .head_dim = 512,
        .index_head_dim = 128,
        .index_topk = 64,
    };
    for (0..20) |l| c.ratios[l] = 2;

    // Exactly 16 KV sources succeeds.
    c.kv_sources = (@as(u64, 1) << dsv41_bill.max_kv_sources) - 1;
    c.index_sources = c.kv_sources;
    const g16 = dsv41_bill.pageGeometryFor(&c);
    try std.testing.expectEqual(dsv41_bill.max_kv_sources, g16.offloaded_layers);
    var mc16 = model.ModelConfig{ .model_type = "deepseek_v41" };
    mc16.setOwnConfig(c);
    try std.testing.expect(dsv41_bill.kv_offload.spillBytesPerRequest(&mc16, 4, 1024) > 0);

    // 17 KV sources exceeds runtime max_kv_sources (16) and must return empty geometry / 0 spill.
    c.kv_sources = (@as(u64, 1) << (dsv41_bill.max_kv_sources + 1)) - 1;
    c.index_sources = c.kv_sources;
    const g17 = dsv41_bill.pageGeometryFor(&c);
    try std.testing.expectEqual(@as(u16, 0), g17.offloaded_layers);
    var mc17 = model.ModelConfig{ .model_type = "deepseek_v41" };
    mc17.setOwnConfig(c);
    try std.testing.expectEqual(@as(u64, 0), dsv41_bill.kv_offload.spillBytesPerRequest(&mc17, 4, 1024));
}

test "dsv41 config host: parse rejects oversized c_int dimensions and u16 routed experts" {
    const cfg = @import("dsv41_config.zig");
    const expectError = @import("../test_expect.zig").expectError;
    const cases = [_]struct { from: []const u8, to: []const u8 }{
        .{ .from = "\"vocab_size\": 129280", .to = "\"vocab_size\": 3000000000" },
        .{ .from = "\"n_routed_experts\": 384", .to = "\"n_routed_experts\": 70000" },
        .{ .from = "\"hidden_size\": 5120", .to = "\"hidden_size\": 2147483648" },
        .{ .from = "\"num_attention_heads\": 64", .to = "\"num_attention_heads\": 2147483648" },
        .{ .from = "\"q_lora_rank\": 1280", .to = "\"q_lora_rank\": 2147483648" },
        .{ .from = "\"o_lora_rank\": 1024", .to = "\"o_lora_rank\": 2147483648" },
        .{ .from = "\"moe_intermediate_size\": 2304", .to = "\"moe_intermediate_size\": 2147483648" },
        .{ .from = "\"max_position_embeddings\": 1048576", .to = "\"max_position_embeddings\": 3000000000" },
        .{ .from = "\"index_n_heads\": 32", .to = "\"index_n_heads\": 2147483648" },
        .{ .from = "\"engram_head_dim\": 256", .to = "\"engram_head_dim\": 2147483648" },
        .{ .from = "\"engram_compressed_vocab_size\": 99092", .to = "\"engram_compressed_vocab_size\": 3000000000" },
        .{ .from = "\"dspark_markov_rank\": 256", .to = "\"dspark_markov_rank\": 2147483648" },
    };
    for (cases) |case| {
        const json = try std.mem.replaceOwned(u8, std.testing.allocator, cfg.release_config, case.from, case.to);
        defer std.testing.allocator.free(json);
        try std.testing.expect(!std.mem.eql(u8, json, cfg.release_config));
        try expectError(error.UnsupportedDsv41Config, cfg.parseText(json));
    }
}

test "dsv41 config host: BurstEdit env parsing and isValidWindowCap cover [0, 16..64]" {
    const cfg = @import("dsv41_config.zig");
    const t = std.testing;

    const off = cfg.parseBurstEditConfig(null, "64", "0");
    try t.expect(!off.enabled);
    try t.expectEqual(cfg.ring_slack, off.max_rows);
    try t.expect(off.exact_t0);

    const on = cfg.parseBurstEditConfig("1", null, null);
    try t.expect(on.enabled);
    try t.expectEqual(cfg.max_verify_slack, on.max_rows);
    try t.expect(on.exact_t0);

    const clamped_lo = cfg.parseBurstEditConfig("true", "8", "false");
    try t.expectEqual(cfg.ring_slack, clamped_lo.max_rows);
    try t.expect(!clamped_lo.exact_t0);

    const clamped_hi = cfg.parseBurstEditConfig("on", "128", "1");
    try t.expectEqual(cfg.max_verify_slack, clamped_hi.max_rows);

    try t.expect(cfg.isValidWindowCap(128, 128));
    try t.expect(!cfg.isValidWindowCap(129, 128));
    try t.expect(!cfg.isValidWindowCap(143, 128));
    try t.expect(cfg.isValidWindowCap(128 + 16, 128));
    try t.expect(cfg.isValidWindowCap(128 + 48, 128));
    try t.expect(cfg.isValidWindowCap(128 + 64, 128));
    try t.expect(!cfg.isValidWindowCap(128 + 65, 128));
}

test "unpackRestoredState: stq_tiny_config (true, 16) never collides with (false, 19) and explicit footer resolves wide slacks" {
    const cfg = @import("dsv41_config.zig");
    const expectError = @import("../test_expect.zig").expectError;
    const t = std.testing;
    const a = t.allocator;

    const tiny = try cfg.parseText(cfg.stq_tiny_config);
    try t.expectEqual(@as(u32, 8), tiny.layers);
    try t.expectEqual(@as(u32, 8), tiny.window);
    try t.expectEqual(@as(u32, 3), tiny.n_mtp);

    const win_row_bytes: usize = tiny.head_dim * 2;
    const base_non_win: usize = 512;

    // Confirm the raw-length collision on stq_tiny_config: (true, 16) and (false, 19) have identical raw byte length.
    const len_ds16 = cfg.packedStateTotalBytes(&tiny, base_non_win, win_row_bytes, true, 16);
    const len_nods19 = cfg.packedStateTotalBytes(&tiny, base_non_win, win_row_bytes, false, 19);
    try t.expectEqual(len_ds16, len_nods19);

    // 1. Untagged legacy `(true, 16)` MUST resolve to `(true, 16)` regardless of dst `(has_ds, slack)` — even `(false, 0)` or `(false, 19)`.
    const raw_ds16 = try a.alloc(u8, len_ds16);
    defer a.free(raw_ds16);
    @memset(raw_ds16, 0xaa);
    for ([_]struct { ds: bool, sl: usize }{
        .{ .ds = false, .sl = 0 },
        .{ .ds = false, .sl = 16 },
        .{ .ds = true, .sl = 16 },
        .{ .ds = false, .sl = 19 },
        .{ .ds = true, .sl = 64 },
    }) |dst| {
        const got = try cfg.resolvePackedStateLayout(&tiny, base_non_win, win_row_bytes, dst.ds, dst.sl, raw_ds16);
        try t.expect(got.has_ds);
        try t.expectEqual(@as(usize, 16), got.slack);
        try t.expectEqual(len_ds16, got.payload_len);
    }

    // 2. Tagged `(false, 19)` (explicit `DS41SLK1` footer appended by `packState` for `slack > 16`) resolves unambiguously to `(false, 19)`.
    const tagged_nods19 = try a.alloc(u8, len_nods19 + cfg.packed_slack_footer_bytes);
    defer a.free(tagged_nods19);
    @memset(tagged_nods19[0..len_nods19], 0xbb);
    @memcpy(tagged_nods19[len_nods19..][0..cfg.packed_slack_footer_magic.len], cfg.packed_slack_footer_magic);
    tagged_nods19[tagged_nods19.len - 2] = 0;
    tagged_nods19[tagged_nods19.len - 1] = 19;
    for ([_]struct { ds: bool, sl: usize }{
        .{ .ds = false, .sl = 0 },
        .{ .ds = true, .sl = 16 },
        .{ .ds = false, .sl = 19 },
        .{ .ds = true, .sl = 64 },
    }) |dst| {
        const got = try cfg.resolvePackedStateLayout(&tiny, base_non_win, win_row_bytes, dst.ds, dst.sl, tagged_nods19);
        try t.expect(!got.has_ds);
        try t.expectEqual(@as(usize, 19), got.slack);
        try t.expectEqual(len_nods19, got.payload_len);
    }

    // 3. Tagged `(true, 64)` resolves unambiguously across 64->64, 64->16, and 64->0.
    const len_ds64 = cfg.packedStateTotalBytes(&tiny, base_non_win, win_row_bytes, true, 64);
    const tagged_ds64 = try a.alloc(u8, len_ds64 + cfg.packed_slack_footer_bytes);
    defer a.free(tagged_ds64);
    @memset(tagged_ds64[0..len_ds64], 0xcc);
    @memcpy(tagged_ds64[len_ds64..][0..cfg.packed_slack_footer_magic.len], cfg.packed_slack_footer_magic);
    tagged_ds64[tagged_ds64.len - 2] = 1;
    tagged_ds64[tagged_ds64.len - 1] = 64;
    const got64 = try cfg.resolvePackedStateLayout(&tiny, base_non_win, win_row_bytes, true, 16, tagged_ds64);
    try t.expect(got64.has_ds);
    try t.expectEqual(@as(usize, 64), got64.slack);
    try t.expectEqual(len_ds64, got64.payload_len);

    // 4. Untagged ambiguous wider buffer (`(true, 20)` == `(false, 23)` on stq_tiny_config) is rejected instead of mis-matched.
    const len_ds20 = cfg.packedStateTotalBytes(&tiny, base_non_win, win_row_bytes, true, 20);
    try t.expectEqual(len_ds20, cfg.packedStateTotalBytes(&tiny, base_non_win, win_row_bytes, false, 23));
    const ambig = try a.alloc(u8, len_ds20);
    defer a.free(ambig);
    @memset(ambig, 0xdd);
    try expectError(error.Dsv41CheckpointMismatch, cfg.resolvePackedStateLayout(&tiny, base_non_win, win_row_bytes, false, 0, ambig));
}
