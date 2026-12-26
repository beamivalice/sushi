//! TP config/digest tests that exercise architecture-specific `ModelConfig` own-config
//! fields (`dsv41`). Kept separate from `src/tp.zig` so `tp.zig` stays arch-agnostic.
const std = @import("std");
const tp = @import("tp.zig");
const model_mod = @import("model.zig");
const arch_registry = @import("arch/registry.zig");
const expectError = @import("test_expect.zig").expectError;

test "tp: M-89 peekRankSize, validateConfig, and ModelConfig.tpSlicePlan fail loudly on bad ibv-devices" {
    const t = std.testing;
    defer tp.clearConfig();

    try tp.setConfig(t.allocator, .{ .rank = 0, .ibv_devices = "/nonexistent/sushi-tp-missing.json" });
    try expectError(error.SushiTpDevicesFileError, tp.peekRankSize());

    try tp.setConfig(t.allocator, .{ .rank = 0, .ibv_devices = "[1, 2]" });
    try expectError(error.SushiTpGeometry, tp.peekRankSize());

    // Missing coordinator for valid 2-rank devices JSON fails validateConfig before weight load.
    const valid_mesh2 = "[[null, \"rdma_en4\"], [\"rdma_en4\", null]]";
    try expectError(error.TpMissingCoordinator, tp.validateConfig(.{ .rank = 0, .ibv_devices = valid_mesh2 }));
    try expectError(error.SushiTpDevicesFileError, tp.validateConfig(.{
        .rank = 0,
        .coordinator = "127.0.0.1:29500",
        .ibv_devices = "/nonexistent/sushi-tp-missing.json",
    }));
    const ok_rs = try tp.validateConfig(.{
        .rank = 1,
        .coordinator = "127.0.0.1:29500",
        .ibv_devices = valid_mesh2,
    });
    try t.expectEqual(tp.slice_plan.RankSize{ .rank = 1, .size = 2 }, ok_rs);

    // ModelConfig.tpSlicePlan propagates bad ibv-devices and invalid TP geometry instead of catch null.
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
    cfg.tp.ibv_devices = "/nonexistent/sushi-tp-missing.json";
    try expectError(error.SushiTpDevicesFileError, cfg.tpSlicePlan());
    cfg.tp.ibv_devices = valid_mesh2;
    cfg.tp.rank = 2; // rank >= size
    try expectError(error.SushiTpGeometry, cfg.tpSlicePlan());
    if (comptime @hasField(arch_registry.Tag, "dsv41")) {
        const Dsv41Cfg = arch_registry.Mod(.dsv41).OwnConfig;
        cfg.tp.rank = 0;
        cfg.setOwnConfig(Dsv41Cfg{ .o_groups = 8, .moe_inter = 100, .vocab = 129280 }); // moe_inter not % 128
        try expectError(error.SushiTpGeometry, cfg.tpSlicePlan());
        try expectError(error.SushiTpGeometry, cfg.tpShardSpec());
        cfg.setOwnConfig(Dsv41Cfg{ .o_groups = 8, .moe_inter = 1152, .vocab = 129280 });
        const pl = (try cfg.tpSlicePlan()) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(u32, 2), pl.size);
        try t.expectEqual(@as(u32, 0), pl.rank);
        const sp = (try cfg.tpShardSpec()) orelse return error.TestUnexpectedResult;
        try t.expectEqual(tp.TpWorld.tp2, sp.size);
        try t.expectEqual(@as(u32, 0), sp.rank);
        try t.expectEqual(tp.Locality.tp_sharded, sp.head_locality);
        try t.expect(sp.headShardActive());

        // Verify DS4.1 `.inter_grain` expert geometry sharding via `applyTpExpertSharding`.
        cfg.num_hidden_layers = 40;
        cfg.num_experts = 384;
        cfg.moe_intermediate_size = 1152;
        const g0 = try cfg.checkedExpertGeometry();
        try t.expectEqual(@as(u16, 384), g0.experts);
        try t.expectEqual(@as(u32, 640), g0.intermediate);
        try t.expectEqual(@as(?@import("expert_quant.zig").TpMoeSlice, .{ .lo = 0, .hi = 5, .grains = 9 }), g0.tp_moe_slice);
        try t.expectEqual(@as(?@import("expert_quant.zig").TpExpertRange, null), g0.tp_expert_range);

        cfg.tp.rank = 1;
        const g1 = try cfg.checkedExpertGeometry();
        try t.expectEqual(@as(u16, 384), g1.experts);
        try t.expectEqual(@as(u32, 512), g1.intermediate);
        try t.expectEqual(@as(?@import("expert_quant.zig").TpMoeSlice, .{ .lo = 5, .hi = 9, .grains = 9 }), g1.tp_moe_slice);
        try t.expectEqual(@as(?@import("expert_quant.zig").TpExpertRange, null), g1.tp_expert_range);
    }
    // Different model geometry or collective-shaping env switches produce distinct startup handshake config digests.
    var cfg2 = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .hidden_size = 5120 };
    var cfg3 = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 41, .hidden_size = 5120 };
    try t.expect(!std.mem.eql(u8, &cfg2.tpConfigDigest(), &cfg3.tpConfigDigest()));
    var cfg_conc = cfg2;
    cfg_conc.max_concurrent = 3;
    try t.expect(!std.mem.eql(u8, &cfg2.tpConfigDigest(), &cfg_conc.tpConfigDigest()));
    {
        const h0_c = tp.rpc.Handshake.init(0, 2, cfg2.tpConfigDigest());
        const h1_c = tp.rpc.Handshake.init(1, 2, cfg_conc.tpConfigDigest());
        try expectError(error.SushiTpConfigMismatch, h0_c.verifyCluster(&(h0_c.encode() ++ h1_c.encode())));
    }
    if (comptime @hasField(arch_registry.Tag, "dsv41")) {
        const Dsv41Cfg = arch_registry.Mod(.dsv41).OwnConfig;
        defer model_mod.ModelConfig.tpDigestEnvForTestPtr().* = null;
        cfg2.setOwnConfig(Dsv41Cfg{});
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};
        const d_default = cfg2.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .mb = "0" };
        const d_mb_off = cfg2.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .sp = "1" };
        const d_sp_on = cfg2.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .sp = "0" };
        const d_sp_off = cfg2.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .prof = "1" };
        const d_prof_on = cfg2.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_default, &d_mb_off));
        try t.expect(!std.mem.eql(u8, &d_default, &d_sp_on));
        try t.expect(!std.mem.eql(u8, &d_default, &d_sp_off));
        try t.expect(!std.mem.eql(u8, &d_sp_on, &d_sp_off));
        try t.expect(!std.mem.eql(u8, &d_default, &d_prof_on));
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .mb = "1", .sp = "", .prof = "0" };
        try t.expectEqualSlices(u8, &d_default, &cfg2.tpConfigDigest());
        // Asymmetric SUSHI_DSV41_PREFILL_PROFILE=1 on just one rank fails cluster handshake.
        const h0 = tp.rpc.Handshake.init(0, 2, d_default);
        const h1_prof = tp.rpc.Handshake.init(1, 2, d_prof_on);
        try expectError(error.SushiTpConfigMismatch, h0.verifyCluster(&(h0.encode() ++ h1_prof.encode())));
        // Mixed-residency TP (one rank resident, one rank streaming) fails cluster handshake so
        // microbatch collective layout and static arena sizing stay uniform across every rank.
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};
        cfg2.expert_resident = true;
        const d_res = cfg2.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_default, &d_res));
        const h1_res = tp.rpc.Handshake.init(1, 2, d_res);
        try expectError(error.SushiTpConfigMismatch, h0.verifyCluster(&(h0.encode() ++ h1_res.encode())));
        // Mixing ledger-backed Cooler (static_ledger != null) with off-ledger (--ds41-mlx-engine /
        // --no-warmup) fails cluster handshake too.
        var dummy_ledger: @import("billing/ledger.zig").Ledger = undefined;
        cfg2.static_ledger = &dummy_ledger;
        const d_ledger = cfg2.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_res, &d_ledger));
        const h0_res = tp.rpc.Handshake.init(0, 2, d_res);
        const h1_ledger = tp.rpc.Handshake.init(1, 2, d_ledger);
        try expectError(error.SushiTpConfigMismatch, h0_res.verifyCluster(&(h0_res.encode() ++ h1_ledger.encode())));
        // Asymmetric SUSHI_DSV41_CED_CP_STRIDE on a CED-enabled config skips decoder layers on
        // different interior chunks per rank and must fail cluster handshake.
        var ced_cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 4, .hidden_size = 5120 };
        var d_ced: Dsv41Cfg = .{
            .layers = 4,
            .window = 16,
            .kv_sources = @as(u64, 1) << 2,
            .index_sources = @as(u64, 1) << 2,
        };
        d_ced.ratios[2] = 1;
        d_ced.ratios[3] = 1;
        ced_cfg.setOwnConfig(d_ced);
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};
        const d_ced_default = ced_cfg.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .ced = "32768" };
        try t.expectEqualSlices(u8, &d_ced_default, &ced_cfg.tpConfigDigest());
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .ced = "0" };
        const d_ced_zero = ced_cfg.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .ced = "8192" };
        const d_ced_8k = ced_cfg.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_ced_default, &d_ced_zero));
        try t.expect(!std.mem.eql(u8, &d_ced_default, &d_ced_8k));
        try t.expect(!std.mem.eql(u8, &d_ced_zero, &d_ced_8k));
        const h0_ced = tp.rpc.Handshake.init(0, 2, d_ced_default);
        const h1_ced = tp.rpc.Handshake.init(1, 2, d_ced_8k);
        try expectError(error.SushiTpConfigMismatch, h0_ced.verifyCluster(&(h0_ced.encode() ++ h1_ced.encode())));

        // Regression witnesses for `TpConfigDigest.lean` (`gap1`..`gap9` & `hardenedDigest_implies_identical_collectiveBehavior`):
        // every collective-shaping knob and model geometry field changes the startup handshake digest.
        var base = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .hidden_size = 5120 };
        base.setOwnConfig(Dsv41Cfg{ .layers = 40, .n_mtp = 2 });
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};
        const d_base = base.tpConfigDigest();

        // 1. SUSHI_DS41_TP_LOGITS_DTYPE (f32 vs bf16 vs f16; aliases match canonical names).
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .logits_dtype = "bf16" };
        const d_bf16 = base.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .logits_dtype = "bfloat16" };
        try t.expectEqualSlices(u8, &d_bf16, &base.tpConfigDigest());
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .logits_dtype = "f16" };
        const d_f16 = base.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .logits_dtype = "float16" };
        try t.expectEqualSlices(u8, &d_f16, &base.tpConfigDigest());
        try t.expect(!std.mem.eql(u8, &d_base, &d_bf16));
        try t.expect(!std.mem.eql(u8, &d_base, &d_f16));
        try t.expect(!std.mem.eql(u8, &d_bf16, &d_f16));

        // 2. SUSHI_DSV41_COMPOSED (fused vs composed unfused).
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .composed = "1" };
        const d_comp = base.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_base, &d_comp));
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .composed = "0" };
        try t.expectEqualSlices(u8, &d_base, &base.tpConfigDigest());

        // 3. self.adaptive_tp.
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};
        var cfg_adapt = base;
        cfg_adapt.adaptive_tp = true;
        const d_adapt = cfg_adapt.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_base, &d_adapt));

        // 4. SUSHI_TP_SUM=off (case-insensitive).
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .tp_sum = "off" };
        const d_sum_off = base.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_base, &d_sum_off));
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .tp_sum = "OFF" };
        try t.expectEqualSlices(u8, &d_sum_off, &base.tpConfigDigest());

        // 5. d.cedSplit() must NOT be masked when SUSHI_DSV41_CED_CP_STRIDE=0.
        var noced_cfg = ced_cfg;
        noced_cfg.ownConfigMut(Dsv41Cfg).?.kv_sources = 0;
        try t.expect(ced_cfg.ownConfig(Dsv41Cfg).?.cedSplit() != null);
        try t.expect(noced_cfg.ownConfig(Dsv41Cfg).?.cedSplit() == null);
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .ced = "0" };
        try t.expect(!std.mem.eql(u8, &ced_cfg.tpConfigDigest(), &noced_cfg.tpConfigDigest()));

        // 6. d.n_mtp.
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};
        var cfg_mtp = base;
        cfg_mtp.ownConfigMut(Dsv41Cfg).?.n_mtp = 3;
        try t.expect(!std.mem.eql(u8, &d_base, &cfg_mtp.tpConfigDigest()));

        // 7. d.engram.n.
        var cfg_eng = base;
        cfg_eng.ownConfigMut(Dsv41Cfg).?.engram.n = 2;
        try t.expect(!std.mem.eql(u8, &d_base, &cfg_eng.tpConfigDigest()));

        // 8. Full 2-bit PREFILL/VERIFY_PROFILE separation (no 1-bit collapse).
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .prof = "1", .vprof = "0" };
        const d_p10 = base.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .prof = "0", .vprof = "1" };
        const d_p01 = base.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .prof = "1", .vprof = "1" };
        const d_p11 = base.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_base, &d_p10));
        try t.expect(!std.mem.eql(u8, &d_base, &d_p01));
        try t.expect(!std.mem.eql(u8, &d_p10, &d_p01));
        try t.expect(!std.mem.eql(u8, &d_p10, &d_p11));
        try t.expect(!std.mem.eql(u8, &d_p01, &d_p11));

        // 9. JACCL_ORDERED_RS and JACCL_RING.
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .ordered_rs = "0" };
        try t.expect(!std.mem.eql(u8, &d_base, &base.tpConfigDigest()));
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .force_ring = "1" };
        try t.expect(!std.mem.eql(u8, &d_base, &base.tpConfigDigest()));

        // 10. Per-rank memory ceiling inputs (#1104): iogpu.wired_limit_mb (0 vs 122880 MiB),
        // --wired-margin-gib, and kv_offload_active must match at handshake instead of diverging in warmup.
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .wired_limit_mb = 0 };
        const d_wired_0 = base.tpConfigDigest();
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .wired_limit_mb = 122_880 };
        const d_wired_120g = base.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_wired_0, &d_wired_120g));
        {
            const h0_w = tp.rpc.Handshake.init(0, 2, d_wired_0);
            const h1_w_ok = tp.rpc.Handshake.init(1, 2, d_wired_0);
            try h0_w.verifyCluster(&(h0_w.encode() ++ h1_w_ok.encode()));
            const h1_w_bad = tp.rpc.Handshake.init(1, 2, d_wired_120g);
            try expectError(error.SushiTpConfigMismatch, h0_w.verifyCluster(&(h0_w.encode() ++ h1_w_bad.encode())));
        }
        // Also verify reading live bills_machine.wiredLimitBytes() via wired_limit_mb_override.
        {
            const bills_machine = @import("billing/machine.zig");
            const saved_wired = bills_machine.wiredLimitMbOverride().*;
            defer bills_machine.wiredLimitMbOverride().* = saved_wired;
            model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};
            bills_machine.wiredLimitMbOverride().* = 0;
            const d_live_0 = base.tpConfigDigest();
            bills_machine.wiredLimitMbOverride().* = 122_880;
            const d_live_120g = base.tpConfigDigest();
            try t.expectEqualSlices(u8, &d_wired_0, &d_live_0);
            try t.expectEqualSlices(u8, &d_wired_120g, &d_live_120g);
            try t.expect(!std.mem.eql(u8, &d_live_0, &d_live_120g));
        }
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{ .wired_limit_mb = 122_880, .wired_margin_gib = 4 };
        const d_margin_4 = base.tpConfigDigest();
        try t.expect(!std.mem.eql(u8, &d_wired_120g, &d_margin_4));
        model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};
        var cfg_kv_offload = base;
        cfg_kv_offload.kv_offload_active = true;
        try t.expect(!std.mem.eql(u8, &d_base, &cfg_kv_offload.tpConfigDigest()));

        // Cluster handshake rejects asymmetric ranks on the newly hashed fields.
        const h0_b = tp.rpc.Handshake.init(0, 2, d_base);
        for ([_][16]u8{ d_bf16, d_comp, d_adapt, d_sum_off, d_p01 }) |bad| {
            const h1_b = tp.rpc.Handshake.init(1, 2, bad);
            try expectError(error.SushiTpConfigMismatch, h0_b.verifyCluster(&(h0_b.encode() ++ h1_b.encode())));
        }

        // 11. SUSHI_DSV41_VERIFY_MASK_TAU boolean activation must match across TP ranks (while distinct positive
        // thresholds share the digest).
        {
            const test_seams = @import("test_seam_cells.zig");
            const saved_vmt = test_seams.state().verify_mask_tau_override;
            defer test_seams.state().verify_mask_tau_override = saved_vmt;
            test_seams.state().verify_mask_tau_override = 0.0;
            const d_vm_off = base.tpConfigDigest();
            test_seams.state().verify_mask_tau_override = 0.12;
            const d_vm_on1 = base.tpConfigDigest();
            test_seams.state().verify_mask_tau_override = 0.25;
            const d_vm_on2 = base.tpConfigDigest();
            try t.expect(!std.mem.eql(u8, &d_vm_off, &d_vm_on1));
            try t.expectEqualSlices(u8, &d_vm_on1, &d_vm_on2);
            const h0_vm = tp.rpc.Handshake.init(0, 2, d_vm_off);
            const h1_vm = tp.rpc.Handshake.init(1, 2, d_vm_on1);
            try expectError(error.SushiTpConfigMismatch, h0_vm.verifyCluster(&(h0_vm.encode() ++ h1_vm.encode())));
        }
    }
}

test "splithunt2: tpConfigDigest hashes --loop config so asymmetric looped ranks fail at handshake" {
    if (comptime !@hasField(arch_registry.Tag, "dsv41")) return error.SkipZigTest;
    const t = std.testing;
    const Dsv41Cfg = arch_registry.Mod(.dsv41).OwnConfig;
    const saved_ov = model_mod.ModelConfig.tpDigestEnvForTestPtr().*;
    defer model_mod.ModelConfig.tpDigestEnvForTestPtr().* = saved_ov;
    model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};

    var base = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 40, .hidden_size = 5120 };
    base.setOwnConfig(Dsv41Cfg{ .layers = 40, .n_mtp = 2 });
    const d_plain = base.tpConfigDigest();

    var looped = base;
    looped.loop.active = true;
    looped.loop.depth = 3;
    looped.loop.core_start = 4;
    looped.loop.core_end = 36;
    const d_loop3 = looped.tpConfigDigest();

    var looped2 = looped;
    looped2.loop.depth = 2;
    const d_loop2 = looped2.tpConfigDigest();

    var looped_span = looped;
    looped_span.loop.core_end = 32;
    const d_span = looped_span.tpConfigDigest();

    var looped_digest = looped;
    looped_digest.loop.digest = 0x1234_5678_9abc_def0;
    const d_digest = looped_digest.tpConfigDigest();

    try t.expect(!std.mem.eql(u8, &d_plain, &d_loop3));
    try t.expect(!std.mem.eql(u8, &d_loop3, &d_loop2));
    try t.expect(!std.mem.eql(u8, &d_loop3, &d_span));
    try t.expect(!std.mem.eql(u8, &d_loop3, &d_digest));
    const h0 = tp.rpc.Handshake.init(0, 2, d_plain);
    const h1 = tp.rpc.Handshake.init(1, 2, d_loop3);
    try expectError(error.SushiTpConfigMismatch, h0.verifyCluster(&(h0.encode() ++ h1.encode())));
}

test "splithunt3: tpConfigDigest distinguishes EXL3 quant rate/codebook/trunk rate, quant_group_size/mode, and SUSHI_LOOP_RING_WINDOW" {
    if (comptime !@hasField(arch_registry.Tag, "dsv41")) return error.SkipZigTest;
    const t = std.testing;
    const Dsv41Cfg = arch_registry.Mod(.dsv41).OwnConfig;
    const saved_ov = model_mod.ModelConfig.tpDigestEnvForTestPtr().*;
    defer model_mod.ModelConfig.tpDigestEnvForTestPtr().* = saved_ov;
    model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};

    var base = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .num_hidden_layers = 40,
        .hidden_size = 5120,
        .quant_bits = 4,
        .quant_group_size = 64,
        .quant_mode = .affine,
        .expert_layout = .trellis_k4,
        .expert_quant_rate = .{ .n = 40 }, // 2.5-bit EXL3
        .expert_quant_codebook = .pair1,
        .trunk_quant_rate = .{ .n = 64 }, // 4.0-bit trunk
    };
    base.setOwnConfig(Dsv41Cfg{ .layers = 40, .n_mtp = 2 });
    const d_base = base.tpConfigDigest();

    // 1. Different EXL3 routed-expert bitrate (2.5-bit vs 4.0-bit pack of same model).
    var diff_rate = base;
    diff_rate.expert_quant_rate = .{ .n = 64 };
    try t.expect(!std.mem.eql(u8, &d_base, &diff_rate.tpConfigDigest()));

    // 2. Different EXL3 codebook (pair1 vs spec1).
    var diff_cb = base;
    diff_cb.expert_quant_codebook = .spec1;
    try t.expect(!std.mem.eql(u8, &d_base, &diff_cb.tpConfigDigest()));

    // 3. Different EXL3 trunk quant rate (4.0-bit vs 3.0-bit).
    var diff_trunk = base;
    diff_trunk.trunk_quant_rate = .{ .n = 48 };
    try t.expect(!std.mem.eql(u8, &d_base, &diff_trunk.tpConfigDigest()));

    // 4. Different affine quant_group_size (64 vs 128) or quant_mode (.affine vs .mxfp4).
    var diff_gs = base;
    diff_gs.quant_group_size = 128;
    try t.expect(!std.mem.eql(u8, &d_base, &diff_gs.tpConfigDigest()));

    var diff_mode = base;
    diff_mode.quant_mode = .mxfp4;
    try t.expect(!std.mem.eql(u8, &d_base, &diff_mode.tpConfigDigest()));

    // 5. Asymmetric SUSHI_LOOP_RING_WINDOW when --loop is active.
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    var looped = base;
    looped.loop.active = true;
    looped.loop.depth = 3;
    looped.loop.core_start = 4;
    looped.loop.core_end = 36;
    _ = c_env.unsetenv("SUSHI_LOOP_RING_WINDOW");
    defer _ = c_env.unsetenv("SUSHI_LOOP_RING_WINDOW");
    const d_loop_full = looped.tpConfigDigest();
    try t.expectEqual(@as(c_int, 0), c_env.setenv("SUSHI_LOOP_RING_WINDOW", "12", 1));
    const d_loop_win12 = looped.tpConfigDigest();
    try t.expect(!std.mem.eql(u8, &d_loop_full, &d_loop_win12));
}

test "splithunt3-siblings: tpConfigDigest distinguishes expert_quant_window and quant_overrides_hash and ignores SUSHI_LOOP_RING_WINDOW when loop inactive" {
    const t = std.testing;
    const saved_ov = model_mod.ModelConfig.tpDigestEnvForTestPtr().*;
    defer model_mod.ModelConfig.tpDigestEnvForTestPtr().* = saved_ov;
    model_mod.ModelConfig.tpDigestEnvForTestPtr().* = .{};

    var base = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .num_hidden_layers = 40,
        .hidden_size = 5120,
        .quant_bits = 4,
        .quant_group_size = 64,
        .quant_mode = .affine,
        .expert_layout = .trellis_k4,
        .expert_quant_window = .w16,
        .quant_overrides_hash = 0x1111,
    };
    const d_base = base.tpConfigDigest();

    var diff_win = base;
    diff_win.expert_quant_window = .w12;
    try t.expect(!std.mem.eql(u8, &d_base, &diff_win.tpConfigDigest()));

    var diff_ov = base;
    diff_ov.quant_overrides_hash = 0x2222;
    try t.expect(!std.mem.eql(u8, &d_base, &diff_ov.tpConfigDigest()));

    // When loop is inactive, SUSHI_LOOP_RING_WINDOW must not alter the digest.
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    _ = c_env.unsetenv("SUSHI_LOOP_RING_WINDOW");
    defer _ = c_env.unsetenv("SUSHI_LOOP_RING_WINDOW");
    const d_unlooped_off = base.tpConfigDigest();
    try t.expectEqual(@as(c_int, 0), c_env.setenv("SUSHI_LOOP_RING_WINDOW", "12", 1));
    try t.expectEqualSlices(u8, &d_unlooped_off, &base.tpConfigDigest());
}
