// Unit tests for src/billing/budget.zig.
const std = @import("std");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const settings_resolve = @import("../settings_resolve.zig");
const status = @import("../status.zig");
const expert_plan = @import("../expert_plan.zig");
const bills_policy = @import("policy.zig");
const bills_ledger = @import("ledger_plan.zig");
const bills_mlx = @import("legacy_mlx.zig");
const bills_machine = @import("machine.zig");
const bills_refusal = @import("refusal.zig");
const admission = @import("../arch/config.zig");
const arch_config = @import("../arch/config.zig");
const arch_media = @import("../arch/media.zig");
const fixtures = @import("fixtures_test.zig");
const bills_server_state = @import("../server_state.zig");
const test_note = @import("../test_note.zig");
const ModelConfig = model_mod.ModelConfig;
const budget_mod = @import("budget.zig");
const expectError = @import("../test_expect.zig").expectError;
const testing = std.testing;
const BudgetMode = budget_mod.BudgetMode;
const ExpertCacheRefusal = budget_mod.ExpertCacheRefusal;
const NeedPlanner = budget_mod.NeedPlanner;
const RamDefault = budget_mod.RamDefault;
const RamTier = budget_mod.RamTier;
const SsdBudgetOrigin = budget_mod.SsdBudgetOrigin;
const StreamingGeometry = budget_mod.StreamingGeometry;
const StreamingPack = budget_mod.StreamingPack;
const VisionCost = budget_mod.VisionCost;
const applyStreamingPlan = budget_mod.applyStreamingPlan;
const budgetOriginLine = budget_mod.budgetOriginLine;
const budget_flags_conflict_msg = budget_mod.budget_flags_conflict_msg;
const bytesToMemoryBudgetTenthsCeil = budget_mod.bytesToMemoryBudgetTenthsCeil;
const checkBudgetFlagConflict = budget_mod.checkBudgetFlagConflict;
const expertCacheRefusal = budget_mod.expertCacheRefusal;
const expertStreamingBesideBudgetBytes = budget_mod.expertStreamingBesideBudgetBytes;
const expertStreamingConfigFits = budget_mod.expertStreamingConfigFits;
const expertStreamingFitNeed = budget_mod.expertStreamingFitNeed;
const expertStreamingLoadFits = budget_mod.expertStreamingLoadFits;
const memoryBudgetTenthsToBytes = budget_mod.memoryBudgetTenthsToBytes;
const packFromGeometry = budget_mod.packFromGeometry;
const parseMemoryBudgetGb = budget_mod.parseMemoryBudgetGb;
const parseMemoryBudgetGbTenths = budget_mod.parseMemoryBudgetGbTenths;
const parseSsdBudgetGb = budget_mod.parseSsdBudgetGb;
const planFromPack = budget_mod.planFromPack;
const plannedRamDefaultBeside = budget_mod.plannedRamDefaultBeside;
const ramDefaultBudget = budget_mod.ramDefaultBudget;
const ramDefaultTierFor = budget_mod.ramDefaultTierFor;
const ramTier = budget_mod.ramTier;
const requireBudgetSource = budget_mod.requireBudgetSource;
const residentContextTradeDownLine = budget_mod.residentContextTradeDownLine;
const resolveBudget = budget_mod.resolveBudget;
const resolveExpertCache = budget_mod.resolveExpertCache;
const resolveSsdBudget = budget_mod.resolveSsdBudget;
const resolveStreamedColdLoadGate = budget_mod.resolveStreamedColdLoadGate;
const resolveStreamedVision = budget_mod.resolveStreamedVision;
const rowSsdBudgetGb = budget_mod.rowSsdBudgetGb;
const solveMemoryBudgetForPack = budget_mod.solveMemoryBudgetForPack;
const ssdBudgetAdmits = budget_mod.ssdBudgetAdmits;
const ssd_budget_flag_deprecated_msg = budget_mod.ssd_budget_flag_deprecated_msg;
const ssd_budget_setting_deprecated_msg = budget_mod.ssd_budget_setting_deprecated_msg;
const stepDownLine = budget_mod.stepDownLine;
const streamedBudgetThatFits = budget_mod.streamedBudgetThatFits;
const visionLoadLine = budget_mod.visionLoadLine;
const wiredLimitMbForBudget = budget_mod.wiredLimitMbForBudget;

test "bf16 expert cache admission bills cache workspace bounce and resident trunk" {
    const gb: u64 = 1_000_000_000;
    const fill_peak: u64 = 2 * 5_033_164_800 + 127 * 9_830_400 + 536_870_912;
    const serving: u64 = 9 * gb;
    const needed = 10 * gb + 16 * gb + 60 * gb + 536_870_912 + fill_peak + serving;
    try std.testing.expect(expertStreamingLoadFits(needed, 10 * gb, 16 * gb, 60 * gb, 536_870_912, fill_peak, serving));
    try std.testing.expect(!expertStreamingLoadFits(needed - 1, 10 * gb, 16 * gb, 60 * gb, 536_870_912, fill_peak, serving));
}

test "a loaded streamed row reports its effective budget, an unloaded one the setting" {
    try std.testing.expectEqual(@as(u32, 60), rowSsdBudgetGb(60 << 30, 0));
    try std.testing.expectEqual(@as(u32, 48), rowSsdBudgetGb(0, 48));
    try std.testing.expectEqual(@as(u32, 60), rowSsdBudgetGb(60 << 30, 48));
    try std.testing.expectEqual(@as(u32, 0), rowSsdBudgetGb(0, 0));
}

test "ssd budget parses GiB and admits against the wired limit" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(100 * GiB, try parseSsdBudgetGb("100"));
    try expectError(error.InvalidSsdBudgetGb, parseSsdBudgetGb("0"));
    try expectError(error.InvalidSsdBudgetGb, parseSsdBudgetGb("513"));
    try expectError(error.InvalidSsdBudgetGb, parseSsdBudgetGb("100.5"));
    // The sysctl is the limit when it is set; otherwise Metal's recommended working set.
    try t.expectEqual(120 * GiB, (bills_machine.Ceiling{ .declared = 120 * GiB, .working_set = 96 * GiB }).planning());
    try t.expectEqual(96 * GiB, (bills_machine.Ceiling{ .working_set = 96 * GiB }).planning());
    try t.expect(ssdBudgetAdmits(80 * GiB, 8 * GiB, 96 * GiB));
    try t.expect(!ssdBudgetAdmits(100 * GiB, 8 * GiB, 96 * GiB));
    try t.expectEqual(@as(u64, 110_592), wiredLimitMbForBudget(100 * GiB, 8 * GiB));
    try t.expectEqual(@as(u64, 1), wiredLimitMbForBudget(1, 0));
}

test "bill pin: expertStreamingLoadFits" {
    var got = fixtures.PinGot{};
    got.add(expertStreamingLoadFits(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 16 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 9 * fixtures.pin_gib));
    got.add(expertStreamingLoadFits(80 * fixtures.pin_gib, 10 * fixtures.pin_gib, 16 * fixtures.pin_gib, 60 * fixtures.pin_gib, fixtures.pin_gib, fixtures.pin_gib, 9 * fixtures.pin_gib));
    try fixtures.pinEq("expertStreamingLoadFits", &.{ 1, 0 }, got.slice());
}

test "the ssd budget a refused streamed load names is the largest the planner itself fits, never one it refuses" {
    const gib: u64 = 1 << 30;
    // The planner's cache is whole slots of 0.385 GB past fixed terms, and it refuses a budget below those and two slots.
    const Planner = struct {
        fixed: u64,
        pub fn needAt(p: @This(), budget: u64) ?u64 {
            const slot: u64 = 385_000_000;
            if (budget < p.fixed + 2 * slot) return null;
            return p.fixed + (budget - p.fixed) / slot * slot + (3 * gib);
        }
    };
    const planner = Planner{ .fixed = 9 * gib };
    var avail: u64 = 10 * gib;
    while (avail < 40 * gib) : (avail += 100 << 20) {
        const fits = streamedBudgetThatFits(18 * gib, avail, planner);
        if (fits == 0) {
            var b: u64 = 1;
            while (b < 18) : (b += 1) if (planner.needAt(b * gib)) |need| try testing.expect(need > avail);
            continue;
        }
        try testing.expect(fits < 18);
        try testing.expect(planner.needAt(fits * gib).? <= avail);
        if (fits + 1 < 18) try testing.expect(planner.needAt((fits + 1) * gib).? > avail);
    }
}

test "streamedBudgetThatFits: fractional-GiB budget includes the integer GiB below it" {
    const gib: u64 = 1 << 30;
    const Planner = struct {
        pub fn needAt(_: @This(), budget: u64) ?u64 {
            if (budget < 10 * gib) return null;
            return budget;
        }
    };
    const planner = Planner{};
    try testing.expectEqual(@as(u64, 46), streamedBudgetThatFits(47 * gib, 47 * gib, planner));
    const fractional = 47 * gib + (gib / 5);
    try testing.expectEqual(@as(u64, 47), streamedBudgetThatFits(fractional, 47 * gib, planner));
    try testing.expectEqual(@as(u64, 46), streamedBudgetThatFits(fractional, 46 * gib + (gib / 2), planner));
    try testing.expectEqual(@as(u64, 0), streamedBudgetThatFits(0, 47 * gib, planner));
    try testing.expectEqual(@as(u64, 0), streamedBudgetThatFits(gib / 2, 47 * gib, planner));
}

test "a streamed load whose ssd budget passes the GPU limit is refused in the load refusal's one text, its GPU limit capped by RAM" {
    const gib: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true };
    cfg.expert_ssd_budget_bytes = 150 * gib;
    var buf: [2048]u8 = undefined;
    // A 128 GB Mac at macOS's default limit: no raise can hold 150 GB.
    const small = expertCacheRefusal(&cfg, 0, .{ .ceiling = .{ .working_set = 96 * gib, .total_ram = 128 * gib } }).?;
    try testing.expectEqual(error.SsdBudgetExceedsWiredLimit, small.err);
    const text = bills_refusal.loadMemoryRefusalText(&buf, small.refusal);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "It needs 150.0 GB for SSD streaming and the context it plans, and the GPU memory limit (macOS's default) is 96.0 GB: about 54.0 GB short.\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
    try testing.expect(std.mem.indexOf(u8, text, "sudo sysctl") == null);
    // The preflight's skip does not skip this check, so it is not offered.
    try testing.expect(std.mem.indexOf(u8, text, "--skip-mem-preflight") == null);
    // A 256 GB Mac can raise its limit to hold it.
    // Its declared limit's floor is the limit less what stays unplanned under it, which the raise holds too.
    const big = expertCacheRefusal(&cfg, 0, .{ .ceiling = .{ .working_set = 192 * gib, .declared = 141 * gib, .total_ram = 256 * gib, .margin = gib, .unplanned = gib } }).?;
    const raised = bills_refusal.loadMemoryRefusalText(&buf, big.refusal);
    try testing.expect(std.mem.indexOf(u8, raised, "the GPU memory limit (iogpu.wired_limit_mb = 144384 MB) leaves 140.0 GB once 1.0 GB stays unplanned under it: about 10.0 GB short.") != null);
    try testing.expect(std.mem.indexOf(u8, raised, "sudo sysctl iogpu.wired_limit_mb=154700 ") != null);
}

test "a streamed load whose expert cache does not fit its ceiling is refused with the figures, the bound and its actions" {
    const gib: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true };
    cfg.expert_cache_bytes = gib;
    var buf: [2048]u8 = undefined;
    // 2 GiB loaded under a 3 GiB working set leaves 1 GiB; the load needs its 1 GiB cache and 0.5 GiB resident beside the rest.
    const readings = bills_machine.FitReadings{ .ceiling = .{ .working_set = 3 * gib, .total_ram = 64 * gib, .margin = gib, .unplanned = gib }, .active = 2 * gib, .free = 10 * gib };
    const r = expertCacheRefusal(&cfg, gib / 2, readings).?;
    try testing.expectEqual(error.ExpertCacheDoesNotFit, r.err);
    try testing.expectEqual(expertStreamingFitNeed(&cfg, 0, gib / 2), r.refusal.needed);
    const text = bills_refusal.loadMemoryRefusalText(&buf, r.refusal);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "and the GPU memory limit (macOS's default) leaves 1.0 GB beside what is already loaded: about ") != null);
    try testing.expect(std.mem.indexOf(u8, text, " 10.0 GB of RAM is free.\n") != null);
    var cmd: [192]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, text, bills_machine.wireLimitsCommand(&cmd, bills_machine.wiredLimitMbThatFits(r.refusal.needed, 3 * gib, 64 * gib).?)) != null);
    try testing.expect(std.mem.indexOf(u8, text, "--skip-mem-preflight") == null);
    // Under a declared limit the ceiling is its floor, and the refusal names that limit.
    var floored = readings;
    floored.ceiling.declared = 2048 << 20;
    const f = expertCacheRefusal(&cfg, gib / 2, floored).?;
    try testing.expect(std.mem.indexOf(u8, bills_refusal.loadMemoryRefusalText(&buf, f.refusal), "the GPU memory limit (iogpu.wired_limit_mb = 2048 MB) leaves 0.0 GB beside what is already loaded") != null);
    try testing.expect(expertCacheRefusal(&cfg, gib / 2, .{ .ceiling = .{ .working_set = 64 * gib }, .free = 64 * gib }) == null);
}

test "the ssd budget is admitted against the ceiling the preflight and admission read: a declared limit's floor" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    // M1's 32 GB Mac: iogpu.wired_limit_mb 28000, its floor 26976 MB under the 1 GiB margin, the ceiling it logs.
    const m1 = bills_machine.FitReadings{ .ceiling = .{ .declared = 28000 * mib, .working_set = 21 * gib, .total_ram = 32 * gib, .margin = gib, .unplanned = gib } };
    cfg.expert_ssd_budget_bytes = 27 * gib;
    const r = expertCacheRefusal(&cfg, 0, m1) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.SsdBudgetExceedsWiredLimit, r.err);
    try testing.expectEqual(@as(?u64, 26976 * mib), r.refusal.avail.bytes);
    // M1's --ssd-budget-gb 30: no GPU limit this Mac can wire holds it, so none is offered.
    cfg.expert_ssd_budget_bytes = 30 * gib;
    var buf: [2048]u8 = undefined;
    const text = bills_refusal.loadMemoryRefusalText(&buf, expertCacheRefusal(&cfg, 0, m1).?.refusal);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "sudo sysctl") == null);
    try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
}

test "expertCacheRefusal treats unread os_free == 0 as unknown, honors iOS proc_free, and marks pure free_ram refusal as preflight" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true };
    cfg.expert_cache_bytes = 20 * gib;
    cfg.expert_workspace_bytes = 2 * gib;
    cfg.expert_bounce_bytes = 512 * mib;

    // 1. Unread os_free == 0 (free_known == false): falls back to working_set (96 GiB) and admits 30 GiB.
    const raw_unread: bills_machine.RawMemoryReadings = .{
        .ceiling = .{ .working_set = 96 * gib, .total_ram = 128 * gib },
        .os_free = 0,
    };
    try testing.expectEqual(@as(?ExpertCacheRefusal, null), expertCacheRefusal(&cfg, 10 * gib, raw_unread.project(0)));

    // 2. Pure transient free_ram refusal (working_set 96 GiB holds it, free RAM 15 GiB does not):
    //    classified as `.check = .preflight` so `model_load` settles first, honors `--skip-mem-preflight`, and names the flag.
    const low_free: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = 96 * gib, .total_ram = 128 * gib },
        .free = 15 * gib,
        .free_known = true,
    };
    const refused = expertCacheRefusal(&cfg, 10 * gib, low_free) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(error.ExpertCacheDoesNotFit, refused.err);
    try testing.expectEqual(bills_machine.SushiAvailable.Bound.free_ram, refused.refusal.avail.bound());
    try testing.expectEqual(bills_refusal.LoadMemoryRefusal.Check.preflight, refused.refusal.check);
    var buf: [2048]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, bills_refusal.loadMemoryRefusalText(&buf, refused.refusal), "--skip-mem-preflight") != null);

    // 3. Static GPU working-set refusal (working_set 20 GiB < need) stays `.check = .fit` even when free RAM is also low.
    const too_small_gpu: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = 20 * gib, .total_ram = 128 * gib },
        .free = 10 * gib,
        .free_known = true,
    };
    const gpu_refused = expertCacheRefusal(&cfg, 10 * gib, too_small_gpu) orelse return error.TestExpectedRefusal;
    try testing.expectEqual(bills_refusal.LoadMemoryRefusal.Check.fit, gpu_refused.refusal.check);

    // 4. iOS proc_free > os_free: trusts proc_free (60 GiB) over host os_free (5 GiB) and admits.
    const ios_ok: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = 96 * gib, .total_ram = 128 * gib },
        .free = 5 * gib,
        .free_known = true,
        .proc_free = 60 * gib,
        .proc_free_known = true,
    };
    try testing.expectEqual(@as(?ExpertCacheRefusal, null), expertCacheRefusal(&cfg, 10 * gib, ios_ok));
}

test "parseMemoryBudgetGbTenths: strict 1-decimal-digit parser and exact GiB bytes" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(@as(u32, 460), try parseMemoryBudgetGbTenths("46"));
    try t.expectEqual(@as(u32, 455), try parseMemoryBudgetGbTenths("45.5"));
    try t.expectEqual(@as(u32, 460), try parseMemoryBudgetGbTenths("46.0"));
    try t.expectEqual(@as(u32, 5), try parseMemoryBudgetGbTenths("0.5"));
    try t.expectEqual(@as(u32, 1), try parseMemoryBudgetGbTenths("0.1"));
    try t.expectEqual(@as(u32, 5120), try parseMemoryBudgetGbTenths("512"));
    try t.expectEqual(@as(u32, 5120), try parseMemoryBudgetGbTenths("512.0"));

    try t.expectEqual(@as(u64, 46) * GiB, try parseMemoryBudgetGb("46"));
    try t.expectEqual((@as(u64, 455) * GiB) / 10, try parseMemoryBudgetGb("45.5"));
    try t.expectEqual((@as(u64, 5) * GiB) / 10, try parseMemoryBudgetGb("0.5"));
    try t.expectEqual(@as(u64, 512) * GiB, try parseMemoryBudgetGb("512.0"));

    for ([_][]const u8{
        "",    "0",    "0.0",    "45.25", "45.00", "45.", ".5",
        "-1",  "-0.5", "+46",    "45_0",  "512.1", "513", "abc",
        " 46", "46 ",  "45.5.0", "1e2",
    }) |bad| {
        try expectError(error.InvalidMemoryBudgetGb, parseMemoryBudgetGbTenths(bad));
        try expectError(error.InvalidMemoryBudgetGb, parseMemoryBudgetGb(bad));
    }

    // Exact rounding invariant: passing the rounded-up tenths always yields >= bytes, and tenths-1 yields < bytes.
    for ([_]u64{
        1,
        memoryBudgetTenthsToBytes(1),
        memoryBudgetTenthsToBytes(1) + 1,
        memoryBudgetTenthsToBytes(455) - 1,
        memoryBudgetTenthsToBytes(455),
        memoryBudgetTenthsToBytes(455) + 1,
        46 * GiB,
        46 * GiB + 1,
        512 * GiB,
    }) |bytes| {
        const ceil_t = bytesToMemoryBudgetTenthsCeil(bytes);
        try t.expect(memoryBudgetTenthsToBytes(ceil_t) >= bytes);
        if (ceil_t > 1) try t.expect(memoryBudgetTenthsToBytes(ceil_t - 1) < bytes);
    }

    var buf: [16]u8 = undefined;
    try t.expectEqualStrings("46", bills_refusal.formatTenthsGb(&buf, 460));
    try t.expectEqualStrings("45.5", bills_refusal.formatTenthsGb(&buf, 455));
    try t.expectEqualStrings("0.5", bills_refusal.formatTenthsGb(&buf, 5));
    try t.expectEqualStrings("46.0", bills_refusal.formatTenthsGbDecimal(&buf, 460));
    try t.expectEqualStrings("45.5", bills_refusal.formatTenthsGbDecimal(&buf, 455));
}

test "budget flags: duplicate weight alias exclusion and alias warning messages" {
    const t = std.testing;
    try checkBudgetFlagConflict(0, 0);
    try checkBudgetFlagConflict(460, 0);
    try checkBudgetFlagConflict(0, 41 << 30);
    try expectError(error.ConflictingBudgetFlags, checkBudgetFlagConflict(460, 41 << 30));
    try t.expect(std.mem.indexOf(u8, budget_flags_conflict_msg, "--weight-budget-gb") != null);
    try t.expect(std.mem.indexOf(u8, budget_flags_conflict_msg, "--ssd-budget-gb") != null);
    try t.expect(std.mem.indexOf(u8, budget_mod.budget_settings_conflict_msg, "weight_budget_gb") != null);
    try t.expect(std.mem.indexOf(u8, budget_mod.budget_settings_conflict_msg, "ssd_budget_gb") != null);
    try t.expect(std.mem.indexOf(u8, ssd_budget_flag_deprecated_msg, "--weight-budget-gb") != null);
    try t.expect(std.mem.indexOf(u8, ssd_budget_flag_deprecated_msg, "--ssd-budget-gb") != null);
    try t.expect(std.mem.indexOf(u8, ssd_budget_setting_deprecated_msg, "weight_budget_gb") != null);
    try t.expect(std.mem.indexOf(u8, ssd_budget_setting_deprecated_msg, "ssd_budget_gb") != null);
}

test "resolveStreamedColdLoadGate: total_memory keeps ev.breakdown.total_need_bytes (including cooler_bytes) and weights_only uses planned config plus ledgerBesideLoadBytes" {
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = t.allocator;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("../fixtures/model-configs/qwen4_exp.json") });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var cfg = try model_parse.parseConfig(io, a, root);
    defer cfg.deinit(a);
    cfg.expert_quant_codebook = .spec1;
    @import("../cooler_side.zig").forTest(&cfg, true);

    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_expert: u64 = 1_600_000;
    const assistant_bytes: u64 = 750 * 1024 * 1024;
    const geom: StreamingGeometry = .{
        .layout = .exl3_k4,
        .raw_split = .{ .trunk = 12 * gib, .mtp = 0, .vision = 0 },
        .bill = .{
            .expert_bytes = per_expert,
            .shape = .{
                .all_bytes = layers * experts * per_expert,
                .pool_bytes = cfg.expertPoolBytes(),
            },
        },
    };
    const pack = packFromGeometry(&geom, &cfg, assistant_bytes);
    try t.expect(bills_ledger.ledgerArch(&pack.streamed));
    const total_budget: u64 = 48 * gib;
    const ev = (try solveMemoryBudgetForPack(&pack, total_budget, false, 0, false)).fits;
    try t.expect(ev.breakdown.cooler_bytes >= bills_machine.billMarginBytes());
    try t.expectEqual(bills_mlx.ledgerBesideLoadBytes(&ev.config), ev.breakdown.cooler_bytes);

    // (a) Under .total_memory: Stage-1 eviction estimate MUST equal ev.breakdown.total_need_bytes (including cooler_bytes).
    const gate_total = (try resolveStreamedColdLoadGate(&pack, .total_memory, total_budget, false, false, false)).gate_bytes;
    try t.expectEqual(ev.breakdown.total_need_bytes, gate_total);

    // (b) Under .weights_only: Stage-1 eviction estimate MUST apply plan to a config copy and include ledgerBesideLoadBytes + assistant_bytes.
    const w_budget = ev.breakdown.weights_budget_bytes;
    const plan = try planFromPack(&pack, w_budget, false);
    var planned = pack.streamed;
    applyStreamingPlan(&planned, plan, w_budget);
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    const want_weights = bills_mlx.loadRequirementBytes(&planned, resident, false, 0) +| bills_mlx.ledgerBesideLoadBytes(&planned);
    const gate_weights = (try resolveStreamedColdLoadGate(&pack, .weights_only, w_budget, false, false, false)).gate_bytes;
    try t.expectEqual(want_weights, gate_weights);
    try t.expect(gate_weights >= resident +| bills_mlx.ledgerBesideLoadBytes(&planned));
}

test "the expert cache resolves from --ssd-budget-gb" {
    const t = testing;
    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 48;
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 10;
    cfg.hidden_size = 2560;
    cfg.moe_intermediate_size = 640;
    const split = model_weights.ResidentSplit{ .trunk = 9_900_000_000, .mtp = 5_200_000_000 };
    const GiB: u64 = 1 << 30;
    const fused: u64 = 9_830_400;

    const from_budget = try resolveExpertCache(60 * GiB, &cfg, split, false, fused);
    try t.expect(from_budget.ledger != null);
    try t.expectEqual(@as(u16, 104), from_budget.ledger.?.slots_per_layer);
    try t.expectEqual(from_budget.ledger.?.cache_bytes, from_budget.cache_bytes);

    const with_mtp = try resolveExpertCache(60 * GiB, &cfg, split, true, fused);
    try t.expectEqual(@as(u16, 93), with_mtp.ledger.?.slots_per_layer);

    const no_budget = try resolveExpertCache(0, &cfg, split, false, fused);
    try t.expectEqual(@as(u64, 0), no_budget.cache_bytes);
    try t.expect(no_budget.ledger == null);

    try expectError(error.SsdBudgetBelowResident, resolveExpertCache(14 * GiB, &cfg, split, false, fused));
}

test "streamed vision: the tower comes out of the ssd budget only when asked, refused by name when it does not fit" {
    const t = testing;
    const cfg = model_mod.ModelConfig{
        .num_hidden_layers = 48,
        .num_experts = 512,
        .num_experts_per_tok = 10,
        .hidden_size = 2560,
        .moe_intermediate_size = 640,
        .has_vision = true,
        .qwen_vision = true,
        .qv_heads = 16,
        .qv_hidden = 1152,
        .qv_intermediate = 4304,
        .qv_out_hidden = 2560,
        .qv_patch = 16,
        .qv_temporal_patch = 2,
        .qv_merge = 2,
    };
    const split = model_weights.ResidentSplit{ .trunk = 9_900_000_000, .mtp = 0, .vision = 897_862_112 };
    const GiB: u64 = 1 << 30;
    const fused: u64 = 9_830_400;
    const encode = arch_media.largestImageEncodeBytes(&cfg);
    try t.expect(encode > 0);

    const off = try resolveStreamedVision(60 * GiB, &cfg, split, fused, false);
    try t.expect(!off.cost.on);
    try t.expectEqual(@as(u64, 0), off.resolved.ledger.?.vision_bytes);
    const on = try resolveStreamedVision(60 * GiB, &cfg, split, fused, true);
    try t.expect(on.cost.on);
    try t.expectEqual(split.vision, on.resolved.ledger.?.vision_bytes);
    try t.expectEqual(encode, on.cost.encode_bytes);
    try t.expectEqual(off.resolved.ledger.?.slots_per_layer, on.cost.slots_without);
    try t.expectEqual(on.resolved.ledger.?.slots_per_layer, on.cost.slots_with.?);
    try t.expect(on.cost.slots_with.? < on.cost.slots_without);
    // Off, the plan still prices what --vision would take.
    try t.expectEqual(on.cost.slots_with, off.cost.slots_with);

    const fixed = split.trunk + 522 * fused + expert_plan.BOUNCE_BYTES;
    const tight = fixed + 2 * 48 * fused;
    try t.expectEqual(@as(?u16, null), (try resolveStreamedVision(tight, &cfg, split, fused, false)).cost.slots_with);
    try expectError(error.SsdBudgetBelowVision, resolveStreamedVision(tight, &cfg, split, fused, true));
    try expectError(error.SsdBudgetBelowResident, resolveStreamedVision(14 * GiB, &cfg, split, fused, true));

    var bare = split;
    bare.vision = 0;
    try t.expect(!(try resolveStreamedVision(60 * GiB, &cfg, bare, fused, true)).cost.on);
}

test "the vision load line names its source, and what --vision would cost a streamed load" {
    const t = testing;
    var buf: [256]u8 = undefined;
    const cost = VisionCost{ .tower_bytes = 900_000_000, .encode_bytes = 1_700_000_000, .slots_without = 103, .slots_with = 101 };
    const off = visionLoadLine(&buf, .{ .on = false, .source = .default }, true, cost);
    try t.expectEqualStrings("[vision] off under expert streaming; pass --vision to load the tower (+0.90 GB, -2 slots/layer)", off);
    var on_cost = cost;
    on_cost.on = true;
    try t.expectEqualStrings("[vision] on (--vision): tower 0.90 GB in the ssd budget (-2 slots/layer); an image encode up to 1.70 GB is billed per request", visionLoadLine(&buf, .{ .on = true, .source = .flag }, true, on_cost));
    var cache_cost = cost;
    cache_cost.slots_with = null;
    cache_cost.slots_without = 0;
    try t.expectEqualStrings("[vision] off under expert streaming; pass --vision to load the tower (+0.90 GB resident)", visionLoadLine(&buf, .{ .on = false, .source = .default }, true, cache_cost));
    cache_cost.on = true;
    try t.expectEqualStrings("[vision] on (model-settings.json): tower 0.90 GB resident beside the expert cache; an image encode up to 1.70 GB is billed per request", visionLoadLine(&buf, .{ .on = true, .source = .model_settings }, true, cache_cost));
    cache_cost.on = false;
    cache_cost.slots_without = 103;
    try t.expectEqualStrings("[vision] off under expert streaming; pass --vision to load the tower (+0.90 GB: more than this ssd budget holds)", visionLoadLine(&buf, .{ .on = false, .source = .default }, true, cache_cost));
    try t.expectEqualStrings("[vision] off (--no-vision)", visionLoadLine(&buf, .{ .on = false, .source = .flag }, true, cost));
    try t.expectEqualStrings("[vision] on (default)", visionLoadLine(&buf, .{ .on = true, .source = .default }, false, .{}));
    try t.expectEqualStrings("[vision] off (model-settings.json)", visionLoadLine(&buf, .{ .on = false, .source = .model_settings }, false, .{}));
}

test "a load with no flag and no setting takes its RAM tier's budget" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const GB: u64 = 1_000_000_000;
    // Tiers read from physical RAM within a few percent, never from exact bytes.
    try t.expectEqual(RamTier.gb96, ramTier(96 * GiB).?);
    try t.expectEqual(RamTier.gb128, ramTier(137_438_953_472).?);
    try t.expectEqual(RamTier.gb128, ramTier(127 * GiB).?);
    try t.expectEqual(RamTier.gb192, ramTier(192 * GiB).?);
    try t.expectEqual(RamTier.gb256, ramTier(256 * GiB).?);
    try t.expectEqual(RamTier.gb512, ramTier(512 * GiB).?);
    // Any other size has no default: the budget stays required.
    try t.expectEqual(@as(?RamTier, null), ramTier(1024 * GiB));
    try t.expectEqual(@as(?RamTier, null), ramTier(0));

    // Roomy limits: 96 GB takes 80; 128 GB takes 108 only with the wired limit raised to 120000 MB or more.
    const roomy = bills_machine.BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 125 * GB, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = 125 * GB, .user_wire_name = "vm.user_wire_limit", .user_wire_margin = GiB };
    const beside = 5 * GB;
    const tp0: TestPreflight = .{};
    const d128 = ramDefaultBudget(.gb128, 0, beside, roomy, tp0.needPlanner());
    try t.expectEqual(108 * GiB, d128.bytes);
    try t.expectEqual(@as(u64, 125_000), d128.wired_limit_mb);
    try t.expect(!d128.resident);
    try t.expectEqualStrings("", d128.bound_by);
    try t.expectEqual(80 * GiB, ramDefaultBudget(.gb96, 0, beside, roomy, tp0.needPlanner()).bytes);
    var at = roomy;
    at.wired_limit = 120_000 << 20;
    try t.expectEqual(108 * GiB, ramDefaultBudget(.gb128, 0, beside, at, tp0.needPlanner()).bytes);
    for ([_]u64{ 0, 119_999 << 20 }) |below| {
        var unset = roomy;
        unset.wired_limit = below;
        const d = ramDefaultBudget(.gb128, 0, beside, unset, tp0.needPlanner());
        try t.expectEqual(96 * GiB, d.bytes);
        try t.expectEqual(@as(u64, 0), d.wired_limit_mb);
        // The 96 GB tier does not read the wired limit.
        try t.expectEqual(80 * GiB, ramDefaultBudget(.gb96, 0, beside, unset, tp0.needPlanner()).bytes);
    }

    // The flag wins, and the setting outranks the default; neither reaches `ramDefaultBudget`.
    try t.expectEqual(60 * GiB, resolveSsdBudget(60 * GiB, 40, true).bytes);
    const settings = resolveSsdBudget(0, 40, true);
    try t.expectEqual(40 * GiB, settings.bytes);
    try t.expectEqual(SsdBudgetOrigin.model_settings, settings.origin);
    // A 64 GB Mac has no tier: the choice stays unset and the load refuses by name.
    try t.expectEqual(SsdBudgetOrigin.none, resolveSsdBudget(0, 0, true).origin);

    // A low wire limit steps the default down to the largest whole GiB the limit holds, and names the limit.
    const low = bills_machine.BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 100 * GB, .ceiling_name = "the GPU working set", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    const stepped = ramDefaultBudget(.gb128, 0, beside, low, tp0.needPlanner());
    const room = 100 * GB - GiB - beside;
    try t.expectEqual(room / GiB * GiB, stepped.bytes);
    try t.expect(stepped.bytes < 108 * GiB);
    try t.expectEqual(108 * GiB, stepped.wanted_bytes);
    try t.expectEqualStrings("the GPU working set", stepped.bound_by);
    // With no GPU limit declared the user-wire cap binds when it is the lower one, and holds what stands beside the weights as the ceiling does.
    const wired = bills_machine.BudgetLimits{ .ceiling = 125 * GB, .ceiling_name = "the GPU working set", .margin = GiB, .user_wire = 100 * GB, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
    const by_wire = ramDefaultBudget(.gb128, 0, beside, wired, tp0.needPlanner());
    try t.expect(beside > 0);
    try t.expectEqual((100 * GB - GiB - beside) / GiB * GiB, by_wire.bytes);
    try t.expectEqualStrings("vm.global_user_wire_limit", by_wire.bound_by);
    // The step-down never lands on a budget the wired-limit preflight refuses.
    try t.expect(by_wire.bytes + beside + GiB <= 125 * GB);
}

test "a declared GPU limit above the user-wire sysctls keeps a 36 GB Mac's pack resident" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const tp0: TestPreflight = .{};
    const need: u64 = 27 * GiB;
    const beside: u64 = 1_400_000_000;
    const declared = bills_machine.BudgetLimits{ .wired_limit = 34_000 << 20, .ceiling = 33_247 << 20, .ceiling_name = "iogpu.wired_limit_mb", .margin = 0, .user_wire = 30_537_217_474, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
    const d = ramDefaultBudget(.gb36, need, beside, declared, tp0.needPlanner());
    try t.expect(d.resident);
    try t.expectEqual(need, d.bytes);
    var undeclared = declared;
    undeclared.wired_limit = 0;
    const s = ramDefaultBudget(.gb36, need, beside, undeclared, tp0.needPlanner());
    try t.expect(!s.resident);
    try t.expectEqualStrings("vm.global_user_wire_limit", s.bound_by);
}

test "192, 256 and 512 GB Macs load the shipped pack fully resident, a pack too big for the limits streams instead" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const GB: u64 = 1_000_000_000;
    // The shipped STQ pack: trunk 4.25 + DSpark 3.92 + tower 0.50 + Engram rows 0.57, the 1 GiB decode pool, 119.6 GB of experts.
    const shipped: u64 = 9_240_000_000 + GiB + 119_600_000_000;
    const beside = 3_400_000_000 + 1_600_000_000;
    const tp0: TestPreflight = .{};
    for ([_]struct { tier: RamTier, ceiling: u64, wire: u64 }{
        .{ .tier = .gb192, .ceiling = 172 * GB, .wire = 175 * GB },
        .{ .tier = .gb256, .ceiling = 230 * GB, .wire = 233 * GB },
        .{ .tier = .gb512, .ceiling = 460 * GB, .wire = 466 * GB },
    }) |c| {
        const limits = bills_machine.BudgetLimits{ .ceiling = c.ceiling, .ceiling_name = "the GPU working set", .margin = GiB, .user_wire = c.wire, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
        const d = ramDefaultBudget(c.tier, shipped, beside, limits, tp0.needPlanner());
        try t.expect(d.resident);
        try t.expectEqual(shipped, d.bytes);
        try t.expectEqualStrings("", d.bound_by);
        // A pack that cannot be resident here streams at the largest budget that fits.
        const big = ramDefaultBudget(c.tier, c.ceiling, beside, limits, tp0.needPlanner());
        try t.expect(!big.resident);
        try t.expect(big.bytes < c.ceiling);
        try t.expectEqual(c.ceiling, big.wanted_bytes);
        try t.expectEqualStrings("the GPU working set", big.bound_by);
        // A pack with no resident layout (need 0) streams with nothing to warn about.
        const none = ramDefaultBudget(c.tier, 0, beside, limits, tp0.needPlanner());
        try t.expect(!none.resident);
        try t.expectEqualStrings("", none.bound_by);
    }
    // 128 and 96 GB never take the resident arm, whatever the pack.
    const roomy = bills_machine.BudgetLimits{ .ceiling = 400 * GB, .ceiling_name = "x", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    try t.expect(!ramDefaultBudget(.gb128, shipped, beside, roomy, tp0.needPlanner()).resident);
    try t.expect(!ramDefaultBudget(.gb96, shipped, beside, roomy, tp0.needPlanner()).resident);
    // The flag still wins on any tier.
    try t.expectEqual(50 * GiB, resolveSsdBudget(50 * GiB, 0, true).bytes);
}

/// The load preflight's need at a budget, as `BudgetPlanner.needAt` gives it: the budget plus what it bills past it.
const TestPreflight = struct {
    over: u64 = 0,

    pub fn needAt(p: TestPreflight, budget: u64) ?u64 {
        return budget + p.over;
    }

    fn needPlanner(p: *const TestPreflight) NeedPlanner {
        return NeedPlanner.from(TestPreflight, p);
    }
};

test "a default budget the load's free RAM cannot hold steps down to the largest its preflight admits; 128 GB keeps 96 and 108 where free RAM holds them" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    // 256 GB, the FP8-trunk FP4-expert release checkpoint: too big to be resident, so the 248 GB wired limit steps the
    // default down to 237; the preflight then needs 239.8 GB against 217.3 GB free.
    const preflight = TestPreflight{ .over = 28 * GiB / 10 };
    var limits = bills_machine.BudgetLimits{ .wired_limit = 248 << 30, .ceiling = 248 * GiB, .ceiling_name = "iogpu.wired_limit_mb", .margin = 8 * GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    const release_resident: u64 = 300 * GiB;
    try t.expectEqual(237 * GiB, ramDefaultBudget(.gb256, release_resident, 3 * GiB, limits, preflight.needPlanner()).bytes);
    limits.free = 2173 * GiB / 10;
    const d = ramDefaultBudget(.gb256, release_resident, 3 * GiB, limits, preflight.needPlanner());
    try t.expectEqual(214 * GiB, d.bytes);
    try t.expect(preflight.needAt(d.bytes).? <= limits.free.?);
    try t.expect(preflight.needAt(d.bytes + GiB).? > limits.free.?);
    try t.expect(!d.resident);
    try t.expectEqualStrings("free RAM", d.bound_by);
    // A resident default free RAM cannot hold streams at the largest budget it does.
    var roomy256 = limits;
    roomy256.free = 120 * GiB;
    const shipped = ramDefaultBudget(.gb256, 130 * GiB, 3 * GiB, roomy256, preflight.needPlanner());
    try t.expect(!shipped.resident);
    try t.expectEqual(117 * GiB, shipped.bytes);
    roomy256.free = 140 * GiB;
    try t.expect(ramDefaultBudget(.gb256, 130 * GiB, 3 * GiB, roomy256, preflight.needPlanner()).resident);

    // 128 GB: an idle Mac's free RAM holds 108 (wired limit raised) and 96 (not): both kept, as with no reading.
    const GB: u64 = 1_000_000_000;
    var at = bills_machine.BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 125 * GB, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = 125 * GB, .user_wire_name = "vm.user_wire_limit", .user_wire_margin = GiB, .free = 118 * GiB };
    const d108 = ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight.needPlanner());
    try t.expectEqual(108 * GiB, d108.bytes);
    try t.expectEqual(@as(u64, 125_000), d108.wired_limit_mb);
    try t.expectEqualStrings("", d108.bound_by);
    var unset = at;
    unset.wired_limit = 0;
    try t.expectEqual(96 * GiB, ramDefaultBudget(.gb128, 0, 5 * GB, unset, preflight.needPlanner()).bytes);
    // Other apps holding RAM step it down instead of a refused load; an unread reading never does.
    at.free = 100 * GiB;
    const held = ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight.needPlanner());
    try t.expectEqual(97 * GiB, held.bytes);
    try t.expectEqual(@as(u64, 0), held.wired_limit_mb);
    try t.expectEqualStrings("free RAM", held.bound_by);
    at.free = null;
    try t.expectEqual(108 * GiB, ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight.needPlanner()).bytes);
    // Free RAM too short for any budget leaves the default to the preflight, which refuses it by name.
    at.free = GiB;
    try t.expectEqual(108 * GiB, ramDefaultBudget(.gb128, 0, 5 * GB, at, preflight.needPlanner()).bytes);
}

test "the 96, 128, 192 and 256 GB tiers choose what they chose before the 48 and 64 GB tiers joined" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const roomy = bills_machine.BudgetLimits{ .ceiling = 400 * GiB, .ceiling_name = "the GPU working-set limit", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    var raised = roomy;
    raised.wired_limit = 125_000 << 20;
    var tight = roomy;
    tight.ceiling = 60 * GiB;
    const cases = [_]struct { tier: RamTier, limits: bills_machine.BudgetLimits, need: u64, bytes: u64, resident: bool, wanted: u64, bound: []const u8 }{
        .{ .tier = .gb96, .limits = roomy, .need = 90 * GiB, .bytes = 80 * GiB, .resident = false, .wanted = 80 * GiB, .bound = "" },
        .{ .tier = .gb96, .limits = tight, .need = 0, .bytes = 52 * GiB, .resident = false, .wanted = 80 * GiB, .bound = "the GPU working-set limit" },
        .{ .tier = .gb128, .limits = roomy, .need = 0, .bytes = 96 * GiB, .resident = false, .wanted = 96 * GiB, .bound = "" },
        .{ .tier = .gb128, .limits = raised, .need = 0, .bytes = 108 * GiB, .resident = false, .wanted = 108 * GiB, .bound = "" },
        .{ .tier = .gb128, .limits = tight, .need = 0, .bytes = 52 * GiB, .resident = false, .wanted = 96 * GiB, .bound = "the GPU working-set limit" },
        .{ .tier = .gb192, .limits = roomy, .need = 130 * GiB, .bytes = 130 * GiB, .resident = true, .wanted = 130 * GiB, .bound = "" },
        .{ .tier = .gb192, .limits = tight, .need = 130 * GiB, .bytes = 52 * GiB, .resident = false, .wanted = 130 * GiB, .bound = "the GPU working-set limit" },
        .{ .tier = .gb256, .limits = roomy, .need = 130 * GiB, .bytes = 130 * GiB, .resident = true, .wanted = 130 * GiB, .bound = "" },
        .{ .tier = .gb256, .limits = tight, .need = 0, .bytes = 52 * GiB, .resident = false, .wanted = 0, .bound = "" },
    };
    const tp0: TestPreflight = .{};
    for (cases) |c| {
        const d = ramDefaultBudget(c.tier, c.need, 7 * GiB, c.limits, tp0.needPlanner());
        errdefer std.debug.print("{s}: {d} GiB resident {}, wanted {d} GiB, bound by '{s}'\n", .{ @tagName(c.tier), d.bytes >> 30, d.resident, d.wanted_bytes >> 30, d.bound_by });
        try t.expectEqual(c.bytes, d.bytes);
        try t.expectEqual(c.resident, d.resident);
        try t.expectEqual(c.wanted, d.wanted_bytes);
        try t.expectEqualStrings(c.bound, d.bound_by);
    }
}

test "a 48 and a 64 GB Mac are RAM tiers within 3% of their size; a 32 or 36 GB Mac has none and its load refuses by name" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    try t.expectEqual(@as(?RamTier, .gb64), ramTier(64 * GiB));
    try t.expectEqual(@as(?RamTier, .gb48), ramTier(48 * GiB));
    try t.expectEqual(@as(?RamTier, .gb64), ramTier(64 * GiB * 103 / 100));
    try t.expectEqual(@as(?RamTier, .gb64), ramTier(621 * GiB / 10));
    try t.expectEqual(@as(?RamTier, null), ramTier(614 * GiB / 10));
    try t.expectEqual(@as(?RamTier, null), ramTier(32 * GiB));
    try t.expectEqual(@as(?RamTier, null), ramTier(36 * GiB));
    // A model that asks for a RAM default takes it on the Mac the machine reports, and a load with no budget source on a
    // Mac with no tier refuses.
    const asks = ModelConfig{ .serve_defaults = .{ .ram_budget = true } };
    const was = status.total_mem_override;
    defer status.total_mem_override = was;
    status.total_mem_override = 64 * GiB;
    try t.expectEqual(@as(?RamTier, .gb64), ramDefaultTierFor(&asks));
    try requireBudgetSource(.{ .bytes = 0, .origin = .none, .setting_ignored = false }, ramDefaultTierFor(&asks));
    status.total_mem_override = 512 * GiB;
    try t.expectEqual(@as(?RamTier, .gb512), ramDefaultTierFor(&asks));
    try requireBudgetSource(.{ .bytes = 0, .origin = .none, .setting_ignored = false }, ramDefaultTierFor(&asks));
    status.total_mem_override = 36 * GiB;
    try expectError(error.ExpertStreamingRequired, requireBudgetSource(.{ .bytes = 0, .origin = .none, .setting_ignored = false }, ramDefaultTierFor(&asks)));
}

/// A streamed plan's preflight need as the user's 64 GB Mac read it: a budget holds the pack resident from 46 GiB (47.2
/// GiB needed in all) and, streamed, adds 4.2 GiB of warmup and context to the budget.
const SixtyFourPreflight = struct {
    pub fn needAt(_: SixtyFourPreflight, budget: u64) ?u64 {
        const GiB: u64 = 1 << 30;
        return @min(budget + 42 * GiB / 10, 472 * GiB / 10);
    }

    fn needPlanner() NeedPlanner {
        const p: SixtyFourPreflight = .{};
        return NeedPlanner.fromStateless(struct {
            fn call(budget: u64) ?u64 {
                return p.needAt(budget);
            }
        }.call);
    }
};

test "a 64 GB Mac with no budget flag loads the pack resident where it fits, else at the largest streamed budget its preflight admits, never a refusal while one fits" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    // `iogpu.wired_limit_mb=60000` and both user-wire limits raised.
    const wired: u64 = 60_000 << 20;
    const limits = bills_machine.BudgetLimits{ .wired_limit = wired, .ceiling = wired, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = wired, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
    const resident_need = 472 * GiB / 10;
    const beside = 3 * GiB;
    const pf = SixtyFourPreflight.needPlanner();
    // 45.2 GiB free: the resident default does not fit it, so it steps down to what does.
    var idle = limits;
    idle.free = 452 * GiB / 10;
    const d = ramDefaultBudget(.gb64, resident_need, beside, idle, pf);
    errdefer std.debug.print("64 GB: {d} GiB resident {}, wanted {d} B, bound by '{s}'\n", .{ d.bytes >> 30, d.resident, d.wanted_bytes, d.bound_by });
    try t.expectEqual(41 * GiB, d.bytes);
    try t.expect(!d.resident);
    try t.expectEqual(resident_need, d.wanted_bytes);
    try t.expectEqualStrings("free RAM", d.bound_by);
    try t.expect(SixtyFourPreflight.needAt(.{}, d.bytes).? <= idle.free.?);
    try t.expect(SixtyFourPreflight.needAt(.{}, d.bytes + GiB).? > idle.free.?);
    // Free RAM that holds the pack loads it resident, and the load line names no limit.
    idle.free = 50 * GiB;
    const resident = ramDefaultBudget(.gb64, resident_need, beside, idle, pf);
    try t.expect(resident.resident);
    try t.expectEqual(resident_need, resident.bytes);
    try t.expectEqualStrings("", resident.bound_by);
    // A pack the limits cannot hold resident, or one with no resident layout, streams at the largest budget they admit.
    const big = ramDefaultBudget(.gb64, 90 * GiB, beside, limits, pf);
    try t.expect(!big.resident);
    try t.expectEqual((wired - GiB - beside) / GiB * GiB, big.bytes);
    const none = ramDefaultBudget(.gb64, 0, beside, limits, pf);
    try t.expect(!none.resident);
    try t.expectEqual((wired - GiB - beside) / GiB * GiB, none.bytes);
    // The 48 GB Mac reads the same rule at its own limits.
    const wired48: u64 = 36_000 << 20;
    var lim48 = bills_machine.BudgetLimits{ .wired_limit = wired48, .ceiling = wired48, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = wired48, .user_wire_name = "vm.global_user_wire_limit", .user_wire_margin = GiB };
    lim48.free = 30 * GiB;
    const small = ramDefaultBudget(.gb48, 20 * GiB, beside, lim48, pf);
    try t.expect(small.resident);
    try t.expectEqual(20 * GiB, small.bytes);
    const stepped = ramDefaultBudget(.gb48, resident_need, beside, lim48, pf);
    try t.expect(!stepped.resident);
    try t.expect(stepped.bytes > 0 and stepped.bytes <= 25 * GiB);
    try t.expect(SixtyFourPreflight.needAt(.{}, stepped.bytes).? <= lim48.free.?);
}

test "only a model with serve defaults takes a RAM-tier default, and the load lines name the arm" {
    const t = testing;
    try t.expectEqual(@as(?RamTier, null), ramDefaultTierFor(&ModelConfig{ .model_type = "qwen4_exp" }));
    try t.expectEqual(@as(?RamTier, null), ramDefaultTierFor(&ModelConfig{ .model_type = "glm5_next" }));
    var buf: [160]u8 = undefined;
    const GiB: u64 = 1 << 30;
    try t.expectEqualStrings("[expert-stream] ssd budget: resident (RAM default)", budgetOriginLine(&buf, .{ .bytes = 130 * GiB, .origin = .ram_default, .setting_ignored = false }, true));
    try t.expectEqualStrings("[expert-stream] ssd budget: streamed 108 GB (RAM default)", budgetOriginLine(&buf, .{ .bytes = 108 * GiB, .origin = .ram_default, .setting_ignored = false }, false));
    try t.expectEqualStrings("[expert-stream] ssd budget: streamed 108 GB (RAM default, iogpu.wired_limit_mb 125000)", budgetOriginLine(&buf, .{ .bytes = 108 * GiB, .origin = .ram_default, .setting_ignored = false, .wired_limit_mb = 125_000 }, false));
    try t.expectEqualStrings("[expert-stream] ssd budget 60 GiB (--ssd-budget-gb)", budgetOriginLine(&buf, .{ .bytes = 60 * GiB, .origin = .flag, .setting_ignored = false }, false));
    try t.expectEqualStrings("[expert-stream] ssd budget 40 GiB (model-settings.json)", budgetOriginLine(&buf, .{ .bytes = 40 * GiB, .origin = .model_settings, .setting_ignored = false }, false));
    const d = RamDefault{ .bytes = 102 * GiB, .resident = false, .wanted_bytes = 108 * GiB, .bound_by = "the GPU working-set limit" };
    try t.expectEqualStrings("[expert-stream] default ssd budget 108 GiB does not fit the GPU working-set limit; using 102 GiB streamed", stepDownLine(&buf, d));
}

test "the ssd budget falls back to the per-model setting, and a non-streaming model ignores it" {
    const t = testing;
    const GiB: u64 = 1 << 30;

    const flag_wins = resolveSsdBudget(60 * GiB, 40, true);
    try t.expectEqual(60 * GiB, flag_wins.bytes);
    try t.expectEqual(SsdBudgetOrigin.flag, flag_wins.origin);
    try t.expect(!flag_wins.setting_ignored);

    const from_setting = resolveSsdBudget(0, 60, true);
    try t.expectEqual(60 * GiB, from_setting.bytes);
    try t.expectEqual(SsdBudgetOrigin.model_settings, from_setting.origin);
    try t.expect(!from_setting.setting_ignored);

    const neither = resolveSsdBudget(0, 0, true);
    try t.expectEqual(@as(u64, 0), neither.bytes);
    try t.expectEqual(SsdBudgetOrigin.none, neither.origin);

    const not_streaming = resolveSsdBudget(0, 60, false);
    try t.expectEqual(@as(u64, 0), not_streaming.bytes);
    try t.expect(not_streaming.setting_ignored);
    try t.expect(!resolveSsdBudget(0, 0, false).setting_ignored);

    var cfg = model_mod.ModelConfig{};
    cfg.num_hidden_layers = 48;
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 10;
    cfg.hidden_size = 2560;
    cfg.moe_intermediate_size = 640;
    const split = model_weights.ResidentSplit{ .trunk = 9_900_000_000, .mtp = 5_200_000_000 };
    const via_setting = try resolveExpertCache(resolveSsdBudget(0, 60, true).bytes, &cfg, split, false, 9_830_400);
    try t.expectEqual(@as(u16, 104), via_setting.ledger.?.slots_per_layer);
}

test "EXL3 streaming CPU settings budget engages the EXL3 loader" {
    try test_note.needArchs(&.{"qwen4"});
    // The streamed load refuses an EXL3 layout by name; the budget used to engage it anyway, so a
    // settings-file budget made the pack unloadable with a "re-convert the pack" 503.
    const t = std.testing;
    var q4 = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 4,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .hidden_size = 128,
        .moe_intermediate_size = 128,
        .expert_layout = .exl3_k4,
    };
    q4.overrides.ssd_budget_gb = 60;
    try t.expect(q4.supportsExpertStreaming());
    const budget = resolveSsdBudget(0, q4.overrides.ssd_budget_gb, q4.supportsExpertStreaming());
    try t.expect(!budget.setting_ignored);
    try t.expectEqual(@as(u64, 60 << 30), budget.bytes);
    try t.expect(expert_plan.expertStreamingEngaged(q4.supportsExpertStreaming(), q4.expertStreamingRequired(), budget.bytes));
}

test "resolveBudget: explicit CLI flag overrides settings and switches modes cleanly; legacy ssd_budget_gb preserved" {
    const GiB: u64 = 1 << 30;
    // CLI --memory-budget-gb overrides saved ssd_budget_gb (switches mode cleanly).
    const cli_mem = resolveBudget(455, 0, 0, 40, true);
    try testing.expectEqual(BudgetMode.total_memory, cli_mem.mode);
    try testing.expectEqual(SsdBudgetOrigin.flag, cli_mem.origin);
    try testing.expectEqual(@as(u32, 455), cli_mem.tenths);
    try testing.expectEqual((@as(u64, 455) * GiB) / 10, cli_mem.bytes);

    // CLI --ssd-budget-gb overrides saved memory_budget_gb (preserves weights-only 1.x behavior).
    const cli_ssd = resolveBudget(0, 41 * GiB, 455, 0, true);
    try testing.expectEqual(BudgetMode.weights_only, cli_ssd.mode);
    try testing.expectEqual(SsdBudgetOrigin.flag, cli_ssd.origin);
    try testing.expectEqual(@as(u64, 41) * GiB, cli_ssd.bytes);

    // Model-settings memory_budget_gb when no CLI flag.
    const set_mem = resolveBudget(0, 0, 460, 0, true);
    try testing.expectEqual(BudgetMode.total_memory, set_mem.mode);
    try testing.expectEqual(SsdBudgetOrigin.model_settings, set_mem.origin);
    try testing.expectEqual(@as(u32, 460), set_mem.tenths);
    try testing.expectEqual(@as(u64, 46) * GiB, set_mem.bytes);

    // Model-settings ssd_budget_gb when no CLI flag (weights-only preserved).
    const set_ssd = resolveBudget(0, 0, 0, 41, true);
    try testing.expectEqual(BudgetMode.weights_only, set_ssd.mode);
    try testing.expectEqual(SsdBudgetOrigin.model_settings, set_ssd.origin);
    try testing.expectEqual(@as(u64, 41) * GiB, set_ssd.bytes);

    // Non-streaming model ignores either setting.
    try testing.expect(resolveBudget(0, 0, 455, 0, false).setting_ignored);
    try testing.expect(resolveBudget(0, 0, 0, 41, false).setting_ignored);
    try testing.expect(!resolveBudget(0, 0, 0, 0, false).setting_ignored);
}

fn syntheticQwenPack(io: std.Io, allocator: std.mem.Allocator, on_cooler: bool, with_all_bytes: bool, vision_bytes: u64) !StreamingPack {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("../fixtures/model-configs/qwen4_exp.json") });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var cfg = try model_parse.parseConfig(io, allocator, root);
    cfg.expert_layout = .exl3_k4;
    cfg.expert_quant_codebook = .spec1;
    @import("../cooler_side.zig").forTest(&cfg, on_cooler);
    cfg.has_vision = vision_bytes > 0;
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const per_expert: u64 = 1_600_000;
    cfg.expert_shape = .{
        .all_bytes = if (with_all_bytes) layers * experts * per_expert else 0,
        .pool_bytes = cfg.expertPoolBytes(),
    };
    const GiB: u64 = 1 << 30;
    return .{
        .streamed = cfg,
        .split = .{ .trunk = 12 * GiB, .mtp = 0, .vision = vision_bytes },
        .per_expert = per_expert,
    };
}

test "solveMemoryBudgetForPack: unpinned resident arm prices heldPointsBill and --prefill-chunk-min with zero gap and no double-count" {
    try test_note.needArchs(&.{"qwen4"});
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    var pack = try syntheticQwenPack(io, a, true, true, 0);
    defer pack.streamed.deinit(a);
    const layers: u64 = pack.streamed.expertLayerCount();
    const experts: u64 = pack.streamed.keptExperts();
    pack.per_expert = 1_450_000;
    pack.streamed.expert_shape.all_bytes = layers * experts * pack.per_expert;
    pack.streamed.overrides.max_concurrent = 4;
    pack.streamed.max_concurrent = 4;

    const saved_disk = bills_server_state.prefix_cache_disk_flag;
    const saved_ram = bills_server_state.prefix_cache_mem_flag;
    const saved_stride = bills_server_state.ssm_checkpoint_stride;
    const saved_min_chunk = settings_resolve.launch.prefill_chunk_min;
    defer {
        bills_server_state.prefix_cache_disk_flag = saved_disk;
        bills_server_state.prefix_cache_mem_flag = saved_ram;
        bills_server_state.ssm_checkpoint_stride = saved_stride;
        settings_resolve.launch.prefill_chunk_min = saved_min_chunk;
    }

    // 1. Enable SSD-first tier with max_concurrent=4 so heldPointsBill > 0 (committed on `bill.host` at seal).
    bills_server_state.prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 64 * GiB, .source = .flag };
    bills_server_state.prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    bills_server_state.ssm_checkpoint_stride = 8192;
    settings_resolve.launch.prefill_chunk_min = null;

    const ev_512 = (try solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false)).fits;
    try testing.expect(ev_512.breakdown.resident);
    const held_pts = bills_policy.heldPointsBill(&ev_512.config);
    try testing.expect(held_pts > 0);
    const margin = bills_machine.billMarginBytes();
    const warm_512 = bills_mlx.warmFloorChunkBytes(&ev_512.config);
    try testing.expectEqual(margin +| held_pts +| warm_512, ev_512.breakdown.cooler_bytes);

    // At the exact solved budget `B = ev_512.breakdown.total_need_bytes`, `static_bill.open` subtracts
    // `weights + billMarginBytes + heldPointsBill`; remaining room must still hold `warm_512` + one 512-tok request.
    const terms_512 = bills_ledger.ledgerTermsAt(&ev_512.config, bills_policy.defaultKvBits(&ev_512.config), 512).?;
    const open_room_512 = ev_512.breakdown.total_need_bytes -| ev_512.breakdown.weights_budget_bytes -| margin -| held_pts;
    try testing.expect(open_room_512 >= warm_512 +| terms_512.at(512));

    // Verify `ledgerDesiredBudget` does NOT double-count `heldPointsBill` (both at resolved concurrency and at max_concurrent=4).
    const conc: u64 = @max(1, ev_512.config.max_concurrent);
    const desired = bills_mlx.ledgerDesiredBudget(&ev_512.config, ev_512.breakdown.weights_budget_bytes);
    const full_req = bills_ledger.ledgerRequestBeforeLoad(&ev_512.config, bills_ledger.ledgerWindow(&ev_512.config)).?;
    try testing.expectEqual(
        ev_512.breakdown.weights_budget_bytes +| margin +| held_pts +| warm_512 +| conc *| full_req,
        desired,
    );
    var cfg_4 = ev_512.config;
    cfg_4.max_concurrent = 4;
    const held_pts_4 = bills_policy.heldPointsBill(&cfg_4);
    try testing.expect(held_pts_4 > held_pts);
    try testing.expectEqual(
        ev_512.breakdown.weights_budget_bytes +| margin +| held_pts_4 +| warm_512 +| 4 *| full_req,
        bills_mlx.ledgerDesiredBudget(&cfg_4, ev_512.breakdown.weights_budget_bytes),
    );

    // `residentContextTradeDownLine` subtracts `cooler_bytes` (including `heldPointsBill`): at `B = total_need_bytes`
    // it reports a reduced context below default rather than overestimating room by `heldPointsBill`.
    var td_buf: [256]u8 = undefined;
    const tight_tenths = bytesToMemoryBudgetTenthsCeil(ev_512.breakdown.total_need_bytes);
    const td = residentContextTradeDownLine(&td_buf, tight_tenths, ev_512.breakdown.total_need_bytes, ev_512);
    try testing.expect(td != null);

    // 2. Pin `--prefill-chunk-min 2048`: `warmFloorChunkBytes` and `cooler_bytes` must price at 2048 (not 512)
    //    so `static_bill.open` + `seal` still hold the 2048-row arena floor + one 2048-tok request with zero gap!
    settings_resolve.launch.prefill_chunk_min = 2048;
    const ev_2048 = (try solveMemoryBudgetForPack(&pack, 120 * GiB, false, 0, false)).fits;
    try testing.expect(ev_2048.breakdown.resident);
    const warm_2048 = bills_mlx.warmFloorChunkBytes(&ev_2048.config);
    try testing.expect(warm_2048 > warm_512);
    try testing.expectEqual(margin +| held_pts +| warm_2048, ev_2048.breakdown.cooler_bytes);
    const terms_2048 = bills_ledger.ledgerTermsAt(&ev_2048.config, bills_policy.defaultKvBits(&ev_2048.config), 2048).?;
    const open_room_2048 = ev_2048.breakdown.total_need_bytes -| ev_2048.breakdown.weights_budget_bytes -| margin -| held_pts;
    try testing.expect(open_room_2048 >= warm_2048 +| terms_2048.at(2048));
    try testing.expect(ev_2048.breakdown.total_need_bytes > ev_512.breakdown.total_need_bytes);
}

test "solveMemoryBudgetForPack: streamed Hy4 fills slabs in place with zero fill peak, matching resident warm floor, and billing capture workspace" {
    if (comptime !@hasField(@import("../arch/registry.zig").Tag, "hy4flash")) {
        test_note.notePartSkipped("hy4flash: not in this build (-Darchs)");
        return error.SkipZigTest;
    }
    try test_note.needArchs(&.{"hy4flash"});
    const own = try arch_config.releaseOwn("hy4flash") orelse return error.SkipZigTest;
    const GiB: u64 = 1 << 30;

    var cfg: ModelConfig = .{
        .model_type = "hy_v4_flash",
        .num_hidden_layers = own.layers,
        .first_k_dense_replace = own.dense_layers,
        .num_experts = own.experts,
        .num_experts_per_tok = own.top_k,
        .hidden_size = own.dim,
        .intermediate_size = own.dense_inter,
        .moe_intermediate_size = own.moe_inter,
        .expert_hidden = own.moe_inter,
        .num_attention_heads = own.sparse_heads,
        .num_key_value_heads = own.sparse_heads,
        .head_dim = own.qkDim(),
        .max_position_embeddings = own.max_pos,
        .expert_layout = .exl3_k4,
        .expert_union_within_cache = true,
        .stream_mtp_head = true,
        .has_vision = true,
        .hy4flash = own,
        .serve_defaults = arch_config.releaseServeDefaults("hy4flash"),
    };
    @import("../cooler_side.zig").forTest(&cfg, true);

    // 2.25bpw release pack geometry: ~2.009 MB/expert, 41 MoE layers x 512 experts, 671 KiB union_meta_bytes.
    const per_expert: u64 = 2_009_000;
    const layers: u64 = cfg.expertLayerCount();
    const experts: u64 = cfg.keptExperts();
    const union_meta: u64 = layers * experts * 32;
    cfg.expert_shape = .{
        .union_sets = 1,
        .union_meta_bytes = union_meta,
        .all_bytes = layers * experts * per_expert,
        .pool_bytes = cfg.expertPoolBytes(),
    };
    const pack: StreamingPack = .{
        .streamed = cfg,
        .split = .{ .trunk = 6_280_000_000, .mtp = 492_000_000, .vision = 933_000_000 },
        .per_expert = per_expert,
    };

    const saved_kv = bills_server_state.configured_kv_quant;
    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_min_chunk = settings_resolve.launch.prefill_chunk_min;
    defer {
        bills_server_state.configured_kv_quant = saved_kv;
        bills_server_state.server_config.max_context_size = saved_ctx;
        settings_resolve.launch.prefill_chunk_min = saved_min_chunk;
    }
    bills_server_state.configured_kv_quant = @import("../trunk.zig").KVQuantConfig.engine_default;
    bills_server_state.server_config.max_context_size = 500_000;
    settings_resolve.launch.prefill_chunk_min = null;

    // 1. Legacy --ssd-budget-gb 41 plan: raw prefill_peak_bytes is > 2 GB, yet billed expert_fill_peak_bytes is 0,
    //    loadStagingBytes equals workspace_bytes (union_meta_bytes only), and warmFloorChunkBytes matches resident.
    const plan_41 = try planFromPack(&pack, 41 * GiB, true);
    try testing.expect(!plan_41.cache.resident);
    try testing.expect(plan_41.cache.prefill_peak_bytes > 2_000_000_000);
    var planned = pack.streamed;
    applyStreamingPlan(&planned, plan_41, 41 * GiB);
    try testing.expectEqual(@as(u64, 0), planned.expert_fill_peak_bytes);
    try testing.expectEqual(union_meta, planned.expert_workspace_bytes);
    const staging = bills_policy.loadStagingBytes(&planned, planned.expert_fill_peak_bytes, planned.expert_workspace_bytes);
    try testing.expectEqual(union_meta, staging);

    const resident_weights = plan_41.split.trunk + plan_41.split.mtp + plan_41.split.vision;
    const req_bytes = bills_mlx.loadRequirementBytes(&planned, resident_weights, true, 0);
    const warmup_and_ctx = req_bytes -| resident_weights -| planned.expert_cache_bytes;
    try testing.expectEqual(staging +| planned.expert_bounce_bytes +| bills_mlx.warmNeedBytes(&planned), warmup_and_ctx);
    // Warmup + bounce + union_meta stays well under 1.5 GiB (was ~4+ GiB with phantom fill_peak).
    try testing.expect(warmup_and_ctx < GiB + GiB / 2);

    var res_cfg = planned;
    res_cfg.expert_streaming = false;
    res_cfg.expert_resident = true;
    try testing.expectEqual(bills_mlx.warmFloorChunkBytes(&res_cfg), bills_mlx.warmFloorChunkBytes(&planned));

    // 2. Canonical --memory-budget-gb 48 solver:
    //    - vision=on: keeps_tower is propagated, warmFloorChunkBytes honestly covers the D97 vision encode
    //      wide+narrow arena (~2.74 GiB measured on release at 9,216 patches, bounded tightly < 3.1 GiB),
    //      preventing PrefillChunkDoesNotFit at openLedger while still saving the ~3.4 GiB phantom fill_peak.
    //    - vision=off: keeps_tower is false and warmFloorChunkBytes drops to the text-only chunk-512 floor
    //      (~1.57 GiB), matching resident text-only and freeing > 1 GiB for additional cached expert slots.
    const solved_48 = try solveMemoryBudgetForPack(&pack, 48 * GiB, true, 0, true);
    const ev = switch (solved_48) {
        .fits => |e| e,
        .too_small => return error.TestUnexpectedResult,
    };
    try testing.expect(!ev.breakdown.resident);
    try testing.expect(ev.config.keeps_tower);
    try testing.expectEqual(@as(u64, 0), ev.config.expert_fill_peak_bytes);
    const warm_vis = bills_mlx.warmFloorChunkBytes(&ev.config);
    try testing.expect(warm_vis >= 2_792 * (1 << 20));
    try testing.expect(warm_vis < 3_100 * (1 << 20));
    try testing.expectEqual(
        bills_machine.billMarginBytes() +| bills_policy.heldPointsBill(&ev.config) +| bills_mlx.ledgerArenaFloorBytes(&ev.config),
        ev.breakdown.cooler_bytes,
    );
    try testing.expect(ev.breakdown.reserved_chunk >= 2048);
    try testing.expect(ev.breakdown.slots_per_layer >= 380);

    const solved_48_novis = try solveMemoryBudgetForPack(&pack, 48 * GiB, false, 0, true);
    const ev_novis = switch (solved_48_novis) {
        .fits => |e| e,
        .too_small => return error.TestUnexpectedResult,
    };
    try testing.expect(!ev_novis.config.keeps_tower);
    var res_novis = ev_novis.config;
    res_novis.expert_streaming = false;
    res_novis.expert_resident = true;
    const warm_novis = bills_mlx.warmFloorChunkBytes(&ev_novis.config);
    try testing.expectEqual(bills_mlx.warmFloorChunkBytes(&res_novis), warm_novis);
    try testing.expect(warm_novis < 1_700 * (1 << 20));
    try testing.expect(warm_vis >= warm_novis + GiB);
    try testing.expect(ev_novis.breakdown.slots_per_layer > ev.breakdown.slots_per_layer);

    // 3. Offline layer-major capture disables union_within_cache: loadStagingBytes honestly bills the full union workspace.
    var cap_pack = pack;
    cap_pack.streamed.expert_union_within_cache = false;
    const cap_plan = try planFromPack(&cap_pack, 20 * GiB, false);
    var cap_cfg = cap_pack.streamed;
    applyStreamingPlan(&cap_cfg, cap_plan, 20 * GiB);
    try testing.expectEqual(@as(u64, 0), cap_cfg.expert_fill_peak_bytes);
    const expected_union: u64 = experts * per_expert + union_meta;
    try testing.expectEqual(expected_union, cap_cfg.expert_workspace_bytes);
    try testing.expectEqual(
        expected_union,
        bills_policy.loadStagingBytes(&cap_cfg, cap_cfg.expert_fill_peak_bytes, cap_cfg.expert_workspace_bytes),
    );
}

test "bill pin: the machine-limit arithmetic" {
    var got = fixtures.PinGot{};
    const mb: u64 = 1 << 20;
    got.add(bills_machine.physicalMemoryCeiling(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 20 * fixtures.pin_gib));
    got.add(bills_machine.physicalMemoryCeiling(100 * fixtures.pin_gib, 90 * fixtures.pin_gib, 20 * fixtures.pin_gib));
    got.add(bills_machine.wiredLimitFloor(120_000 * mb, 128 * fixtures.pin_gib, fixtures.pin_gib));
    got.add(bills_machine.wiredLimitFloor(90 * fixtures.pin_gib, 128 * fixtures.pin_gib, fixtures.pin_gib));
    got.add(bills_machine.wiredLimitFloor(null, 128 * fixtures.pin_gib, fixtures.pin_gib));
    got.add((bills_machine.Ceiling{ .working_set = 100 * fixtures.pin_gib }).planning());
    got.add((bills_machine.Ceiling{ .declared = 110 * fixtures.pin_gib, .working_set = 100 * fixtures.pin_gib }).planning());
    got.add(ssdBudgetAdmits(80 * fixtures.pin_gib, 10 * fixtures.pin_gib, 100 * fixtures.pin_gib));
    got.add(ssdBudgetAdmits(95 * fixtures.pin_gib, 10 * fixtures.pin_gib, 100 * fixtures.pin_gib));
    got.add(wiredLimitMbForBudget(80 * fixtures.pin_gib, 10 * fixtures.pin_gib));
    got.add(bills_machine.wiredUnplannedBytes(fixtures.pin_gib, 0));
    got.add(bills_machine.wiredUnplannedBytes(fixtures.pin_gib, 900 * mb));
    got.add(bills_machine.gpuFloorFrom(28_960 * mb, 28_280 * mb, 60 * mb));
    got.add(bills_machine.gpuCeilingWithWiredFloor(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 20 * fixtures.pin_gib, null));
    got.add(bills_machine.gpuCeilingWithWiredFloor(100 * fixtures.pin_gib, 10 * fixtures.pin_gib, 20 * fixtures.pin_gib, 90 * fixtures.pin_gib));
    got.add(bills_machine.cadenceInflightBytes(50));
    got.add(bills_machine.cadenceInflightBytes(1000));
    got.add(bills_machine.mlxDefaultMbPerBuffer(.s));
    got.add(bills_machine.mlxDefaultOpsPerBuffer(.p));
    got.add(bills_machine.mlxPerBufferFromEnv("1000", 50));
    got.add(bills_machine.mlxCacheLimitBytes(128 * fixtures.pin_gib));
    got.add(bills_machine.mlxCacheLimitBytes(16 * fixtures.pin_gib));
    got.add(bills_machine.wireLimitMbFor(100 * fixtures.pin_gib));
    got.add(rowSsdBudgetGb(96 * fixtures.pin_gib, 80));
    got.add(rowSsdBudgetGb(0, 80));
    got.add(bills_policy.effectiveSsmCheckpointStride(256, false, 4 * fixtures.pin_gib));
    got.add(bills_policy.effectiveSsmCheckpointStride(256, false, 0));
    try fixtures.pinEq("machineLimits", &.{
        32212254720, 107374182400, 124755378176, 95563022336, 0,          107374182400, 118111600640, 1,
        0,           92160,        1073741824,   1480589312,  650117120,  32212254720,  96636764160,  0,
        1120665600,  50,           20,           1000,        8589934592, 2147483648,   102400,       96,
        80,          256,          0,
    }, got.slice());
}

test "bill pin: the streamed-load fit" {
    try fixtures.pinConfigs("expertStreaming", &.{
        262144,     4026630144, 9383286272, 6174113792, 1,          0,          262144,     3384765312,
        8682114400, 5532248960, 1,          0,          262144,     1900855808, 6803941080, 4048339456,
        1,          0,          262144,     239611904,  6731210565, 2387095552, 1,          0,
    }, struct {
        fn run(c: *const fixtures.PinCfg, g: *fixtures.PinGot) void {
            var s = c.*;
            s.expert_streaming = true;
            s.expert_cache_bytes = 10 * fixtures.pin_gib;
            s.expert_bounce_bytes = fixtures.pin_gib;
            s.expert_workspace_bytes = fixtures.pin_gib;
            s.expert_vision_encode_bytes = 2 * fixtures.pin_gib;
            g.add(bills_ledger.expertStreamingPlannedSeq(&s));
            g.add(bills_mlx.expertStreamingPlannedKvBytes(&s));
            g.add(bills_mlx.expertStreamingServingBytes(&s));
            g.add(expertStreamingBesideBudgetBytes(&s));
            g.add(expertStreamingConfigFits(&s, 100 * fixtures.pin_gib, 5 * fixtures.pin_gib, 20 * fixtures.pin_gib));
            g.add(expertStreamingConfigFits(&s, 20 * fixtures.pin_gib, 5 * fixtures.pin_gib, 20 * fixtures.pin_gib));
        }
    }.run);
}

test "R4M-08: resolveExpertCache, solveMemoryBudgetForPack, and checkedExpertGeometry reject counts exceeding u16 max" {
    const t = std.testing;
    const raw =
        \\{"model_type":"qwen3_5_moe","num_hidden_layers":4,"num_experts":70000,"num_experts_per_tok":2,"hidden_size":128,"moe_intermediate_size":128}
    ;
    var cfg = try @import("../model_parse.zig").parseConfigFromJson(t.allocator, raw);
    defer cfg.deinit(t.allocator);

    try expectError(error.InvalidExpertGeometry, cfg.checkedExpertGeometry());
    try expectError(error.InvalidExpertGeometry, resolveExpertCache(1 << 30, &cfg, .{ .trunk = 0, .mtp = 0 }, false, 1024));
    const pack = StreamingPack{ .streamed = cfg, .split = .{ .trunk = 0, .mtp = 0 }, .per_expert = 1024 };
    try expectError(error.InvalidExpertGeometry, solveMemoryBudgetForPack(&pack, 1 << 30, false, 0, false));

    // Also verify layers and top_k exceeding maxInt(u16) return InvalidExpertGeometry cleanly, and expertGeometry clamps without panic.
    var hi_layers = model_mod.ModelConfig{ .num_hidden_layers = 70_000, .num_experts = 8, .num_experts_per_tok = 2 };
    try expectError(error.InvalidExpertGeometry, hi_layers.checkedExpertGeometry());
    try expectError(error.InvalidExpertGeometry, resolveExpertCache(1 << 30, &hi_layers, .{ .trunk = 0, .mtp = 0 }, false, 1024));
    try t.expectEqual(std.math.maxInt(u16), hi_layers.expertGeometry().layers);

    var hi_topk = model_mod.ModelConfig{ .num_hidden_layers = 4, .num_experts = 8, .num_experts_per_tok = 70_000 };
    try expectError(error.InvalidExpertGeometry, resolveExpertCache(1 << 30, &hi_topk, .{ .trunk = 0, .mtp = 0 }, false, 1024));
    const pack_topk = StreamingPack{ .streamed = hi_topk, .split = .{ .trunk = 0, .mtp = 0 }, .per_expert = 1024 };
    try expectError(error.InvalidExpertGeometry, solveMemoryBudgetForPack(&pack_topk, 1 << 30, false, 0, false));
}

test "solveMemoryBudgetForPack: --max-concurrent scales planned KV and serving across Cooler and off-ledger MLX with zero gap at min_tenths" {
    if (comptime !@hasField(@import("../arch/registry.zig").Tag, "hy4flash")) {
        test_note.notePartSkipped("hy4flash: not in this build (-Darchs)");
        return error.SkipZigTest;
    }
    try test_note.needArchs(&.{ "hy4flash", "qwen4" });
    const own = try arch_config.releaseOwn("hy4flash") orelse return error.SkipZigTest;
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_conc = bills_server_state.max_concurrent_flag;
    const saved_kv = bills_server_state.configured_kv_quant;
    const saved_min_chunk = settings_resolve.launch.prefill_chunk_min;
    defer {
        bills_server_state.server_config.max_context_size = saved_ctx;
        bills_server_state.max_concurrent_flag = saved_conc;
        bills_server_state.configured_kv_quant = saved_kv;
        settings_resolve.launch.prefill_chunk_min = saved_min_chunk;
    }
    bills_server_state.configured_kv_quant = @import("../trunk.zig").KVQuantConfig.engine_default;
    bills_server_state.server_config.max_context_size = 262_144;
    settings_resolve.launch.prefill_chunk_min = null;

    // 1. Cooler static-bill pack (joined rows supported resident & streamed):
    //    resident cap respects max_concurrent, demoting to streamed when resident + 4 slots exceeds B
    //    and staying resident when resident + 4 slots fits.
    var hy_cfg: ModelConfig = .{
        .model_type = "hy_v4_flash",
        .num_hidden_layers = own.layers,
        .first_k_dense_replace = own.dense_layers,
        .num_experts = own.experts,
        .num_experts_per_tok = own.top_k,
        .hidden_size = own.dim,
        .intermediate_size = own.dense_inter,
        .moe_intermediate_size = own.moe_inter,
        .expert_hidden = own.moe_inter,
        .num_attention_heads = own.sparse_heads,
        .num_key_value_heads = own.sparse_heads,
        .head_dim = own.qkDim(),
        .max_position_embeddings = own.max_pos,
        .expert_layout = .exl3_k4,
        .expert_union_within_cache = true,
        .stream_mtp_head = false,
        .has_vision = false,
        .hy4flash = own,
        .serve_defaults = arch_config.releaseServeDefaults("hy4flash"),
    };
    @import("../cooler_side.zig").forTest(&hy_cfg, true);
    const hy_per_expert: u64 = 2_009_000;
    const hy_layers: u64 = hy_cfg.expertLayerCount();
    const hy_experts: u64 = hy_cfg.keptExperts();
    hy_cfg.expert_shape = .{
        .union_sets = 1,
        .union_meta_bytes = hy_layers * hy_experts * 32,
        .all_bytes = hy_layers * hy_experts * hy_per_expert,
        .pool_bytes = hy_cfg.expertPoolBytes(),
    };
    const cooler_pack: StreamingPack = .{
        .streamed = hy_cfg,
        .split = .{ .trunk = 6_280_000_000, .mtp = 0, .vision = 0 },
        .per_expert = hy_per_expert,
    };

    bills_server_state.max_concurrent_flag = 1;
    const res1 = (try solveMemoryBudgetForPack(&cooler_pack, 120 * GiB, false, 0, false)).fits;
    try testing.expect(res1.breakdown.resident);
    try testing.expectEqual(@as(u32, 1), res1.config.max_concurrent);
    const kv1 = bills_mlx.expertStreamingPlannedKvBytes(&res1.config);

    bills_server_state.max_concurrent_flag = 4;
    const res4 = (try solveMemoryBudgetForPack(&cooler_pack, 120 * GiB, false, 0, false)).fits;
    try testing.expect(res4.breakdown.resident);
    try testing.expectEqual(@as(u32, 4), res4.config.max_concurrent);
    try testing.expectEqual(4 *| kv1, bills_mlx.expertStreamingPlannedKvBytes(&res4.config));
    try testing.expect(res4.breakdown.total_need_bytes > res1.breakdown.total_need_bytes);

    // Budget right at res1.breakdown.total_need_bytes: fits resident for conc=1, demotes to streamed for conc=4.
    const tight_res_b = res1.breakdown.total_need_bytes;
    const tight4 = (try solveMemoryBudgetForPack(&cooler_pack, tight_res_b, false, 0, false)).fits;
    try testing.expect(!tight4.breakdown.resident);
    try testing.expectEqual(@as(u32, 4), tight4.config.max_concurrent);
    try testing.expect(tight4.breakdown.total_need_bytes <= tight_res_b);

    // 2. Single-row-capped streamed Cooler pack: --max-concurrent 4 clamps to 1 via rowCap, never over-billing 4 slots.
    var qwen_pack = try syntheticQwenPack(io, a, true, true, 0);
    defer qwen_pack.streamed.deinit(a);
    bills_server_state.max_concurrent_flag = 1;
    const cap1 = (try solveMemoryBudgetForPack(&qwen_pack, 120 * GiB, false, 0, false)).fits;
    bills_server_state.max_concurrent_flag = 4;
    const cap4 = (try solveMemoryBudgetForPack(&qwen_pack, 120 * GiB, false, 0, false)).fits;
    try testing.expectEqual(@as(u32, 1), cap4.config.max_concurrent);
    try testing.expectEqual(cap1.breakdown.total_need_bytes, cap4.breakdown.total_need_bytes);

    // 3. Off-ledger MLX streamed pack (reuses parsed config above with Cooler turned off): planned KV and serving
    //    scale with max_concurrent, shrinking expert slots and keeping zero gap at min_tenths.
    bills_server_state.server_config.max_context_size = 131_072;
    var mlx_pack = qwen_pack;
    @import("../cooler_side.zig").forTest(&mlx_pack.streamed, false);
    const layers: u64 = mlx_pack.streamed.expertLayerCount();
    const experts: u64 = mlx_pack.streamed.keptExperts();
    mlx_pack.per_expert = 1_450_000;
    mlx_pack.streamed.expert_shape.all_bytes = layers * experts * mlx_pack.per_expert;
    mlx_pack.streamed.expert_shape.pool_bytes = mlx_pack.streamed.expertPoolBytes();

    bills_server_state.max_concurrent_flag = 1;
    const mlx1 = (try solveMemoryBudgetForPack(&mlx_pack, 40 * GiB, false, 0, false)).fits;
    bills_server_state.max_concurrent_flag = 3;
    const mlx3 = (try solveMemoryBudgetForPack(&mlx_pack, 40 * GiB, false, 0, false)).fits;
    try testing.expectEqual(@as(u32, 3), mlx3.config.max_concurrent);
    try testing.expect(mlx3.breakdown.slots_per_layer < mlx1.breakdown.slots_per_layer);
    try testing.expect(mlx3.breakdown.total_need_bytes <= 40 * GiB);
    try testing.expectEqual(
        3 *| bills_mlx.expertStreamingPlannedKvBytes(&mlx1.config),
        bills_mlx.expertStreamingPlannedKvBytes(&mlx3.config),
    );
    try testing.expect(bills_mlx.expertStreamingServingBytes(&mlx3.config) > bills_mlx.expertStreamingServingBytes(&mlx1.config));

    // Zero gap at min_tenths for max_concurrent = 3.
    const tiny = try solveMemoryBudgetForPack(&mlx_pack, 1 * GiB, false, 0, false);
    const min_t = tiny.too_small.min_tenths;
    try testing.expect((try solveMemoryBudgetForPack(&mlx_pack, memoryBudgetTenthsToBytes(min_t - 1), false, 0, false)) == .too_small);
    try testing.expect((try solveMemoryBudgetForPack(&mlx_pack, memoryBudgetTenthsToBytes(min_t), false, 0, false)) == .fits);
}

test "issue #469: packFromGeometry bills streamedRerankCoarseBill for Qwen4 MTP and reserves Cooler ledger floor across 12-25 GiB" {
    try test_note.needArchs(&.{"qwen4"});
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_kvq = bills_server_state.configured_kv_quant;
    const saved_disk = bills_server_state.prefix_cache_disk_flag;
    const saved_ram = bills_server_state.prefix_cache_mem_flag;
    const saved_conc = bills_server_state.max_concurrent_flag;
    defer {
        bills_server_state.server_config.max_context_size = saved_ctx;
        bills_server_state.configured_kv_quant = saved_kvq;
        bills_server_state.prefix_cache_disk_flag = saved_disk;
        bills_server_state.prefix_cache_mem_flag = saved_ram;
        bills_server_state.max_concurrent_flag = saved_conc;
    }

    // Reproduce issue #469 settings: Qwen4 Cooler STQ pack, ctx_size=200000, kv_quant=6, mtp=true, vision=off.
    bills_server_state.server_config.max_context_size = 200_000;
    bills_server_state.configured_kv_quant = .{ .scheme = .affine, .bits = 6, .group_size = 64 };
    bills_server_state.prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    bills_server_state.prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    bills_server_state.max_concurrent_flag = 1;

    var base = try syntheticQwenPack(io, a, true, true, 0);
    defer base.streamed.deinit(a);
    base.streamed.stream_mtp_head = true;
    const layers: u64 = base.streamed.expertLayerCount();
    const experts: u64 = base.streamed.keptExperts();
    const per_expert: u64 = 1_240_000;
    const geom: StreamingGeometry = .{
        .layout = .exl3_k4,
        .raw_split = .{ .trunk = 3_790 * MiB, .mtp = 1_300 * MiB, .vision = 0 },
        .bill = .{
            .expert_bytes = per_expert,
            .shape = .{
                .union_sets = 1,
                .union_meta_bytes = layers * experts * 32,
                .all_bytes = layers * experts * per_expert,
                .pool_bytes = base.streamed.expertPoolBytes(),
            },
        },
    };

    // 1. packFromGeometry must bill streamedRerankCoarseBill on Qwen4 when stream_mtp_head=true and split.mtp>0.
    const pack_mtp = packFromGeometry(&geom, &base.streamed, 0);
    const rerank_bill = bills_policy.streamedRerankCoarseBill(geom.raw_split, &base.streamed);
    try testing.expect(rerank_bill > 200 * MiB);
    try testing.expect(pack_mtp.split.trunk >= geom.raw_split.trunk + rerank_bill);
    try testing.expectEqual(geom.raw_split.mtp, pack_mtp.split.mtp);

    // When MTP is off (stream_mtp_head=false), streamedRerankCoarseBill must be 0 and split.mtp zeroed.
    var cfg_no_mtp = base.streamed;
    cfg_no_mtp.stream_mtp_head = false;
    const pack_no_mtp = packFromGeometry(&geom, &cfg_no_mtp, 0);
    try testing.expectEqual(@as(u64, 0), bills_policy.streamedRerankCoarseBill(geom.raw_split, &cfg_no_mtp));
    try testing.expectEqual(@as(u64, 0), pack_no_mtp.split.mtp);
    try testing.expectEqual(pack_mtp.split.trunk - rerank_bill, pack_no_mtp.split.trunk);

    // Other streamed archs without buildDraftRerank must bill 0 for streamedRerankCoarseBill.
    for ([_][]const u8{ "deepseek_v41", "hy_v4_flash", "step5_vl", "mimo_v2" }) |mt| {
        var other = ModelConfig{ .model_type = mt, .vocab_size = 248_320, .hidden_size = 2560, .stream_mtp_head = true };
        try testing.expectEqual(@as(u64, 0), bills_policy.streamedRerankCoarseBill(geom.raw_split, &other));
    }

    // 2. Too-small budget must be rejected BEFORE load with an exact min_tenths that fits with zero gap.
    const too_small = try solveMemoryBudgetForPack(&pack_mtp, 8 * GiB, false, 0, true);
    try testing.expect(too_small == .too_small);
    const min_t = too_small.too_small.min_tenths;
    try testing.expect((try solveMemoryBudgetForPack(&pack_mtp, memoryBudgetTenthsToBytes(min_t - 1), false, 0, true)) == .too_small);

    // 3. Every fitting budget (exact min_tenths, 15 GiB, 20 GiB, 25 GiB) must reserve the exact Cooler floor
    //    so expert-cache slots never steal room needed by static_bill.open + chooseLedgerPrefillChunk.
    const budgets = [_]u64{ memoryBudgetTenthsToBytes(min_t), 15 * GiB, 20 * GiB, 25 * GiB };
    var prev_slots: u16 = 0;
    for (budgets) |budget| {
        const res = try solveMemoryBudgetForPack(&pack_mtp, budget, false, 0, true);
        try testing.expect(res == .fits);
        const ev = res.fits;
        try testing.expect(!ev.breakdown.resident);
        try testing.expect(ev.breakdown.total_need_bytes <= budget);
        try testing.expect(ev.breakdown.slots_per_layer >= prev_slots);
        prev_slots = ev.breakdown.slots_per_layer;

        const margin = bills_machine.billMarginBytes();
        const held_pts = bills_policy.heldPointsBill(&ev.config);
        const warm_floor = bills_mlx.warmFloorChunkBytes(&ev.config);
        const bounds = bills_ledger.chunkBoundsOf(&ev.config);
        const terms_min = bills_ledger.ledgerTermsAt(&ev.config, 6, bounds.min).?;
        const open_room = budget -| ev.breakdown.weights_budget_bytes -| margin -| held_pts;
        try testing.expect(open_room >= warm_floor +| terms_min.at(200_000));

        const ArenaStub = struct {
            cfg: *const ModelConfig,
            pub fn of(self: @This(), rows: u32) anyerror!u64 {
                return bills_mlx.warmChunkPeakBytes(self.cfg, 6, rows);
            }
        };
        const choice = try bills_ledger.chooseLedgerPrefillChunk(&ev.config, bounds, .{
            .room = open_room,
            .arena = ArenaStub{ .cfg = &ev.config },
        });
        try testing.expect(choice == .chunk);
        try testing.expect(choice.chunk >= bounds.min);
    }
}

test "issue #469: multi-slot Cooler (--max-concurrent > 1, pinned_context, --prefill-chunk-max) and Qwen4 MLX+MTP reserve slots before expert cache" {
    if (comptime !@hasField(@import("../arch/registry.zig").Tag, "hy4flash")) {
        test_note.notePartSkipped("hy4flash: not in this build (-Darchs)");
        return error.SkipZigTest;
    }
    try test_note.needArchs(&.{ "hy4flash", "qwen4" });
    const own = try arch_config.releaseOwn("hy4flash") orelse return error.SkipZigTest;
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_kvq = bills_server_state.configured_kv_quant;
    const saved_disk = bills_server_state.prefix_cache_disk_flag;
    const saved_ram = bills_server_state.prefix_cache_mem_flag;
    const saved_conc = bills_server_state.max_concurrent_flag;
    const saved_max_chunk = settings_resolve.launch.prefill_chunk_max;
    defer {
        bills_server_state.server_config.max_context_size = saved_ctx;
        bills_server_state.configured_kv_quant = saved_kvq;
        bills_server_state.prefix_cache_disk_flag = saved_disk;
        bills_server_state.prefix_cache_mem_flag = saved_ram;
        bills_server_state.max_concurrent_flag = saved_conc;
        settings_resolve.launch.prefill_chunk_max = saved_max_chunk;
    }

    bills_server_state.server_config.max_context_size = 0;
    bills_server_state.configured_kv_quant = @import("../trunk.zig").KVQuantConfig.engine_default;
    bills_server_state.prefix_cache_disk_flag = .{ .mode = .off, .bytes = 0, .source = .flag };
    bills_server_state.prefix_cache_mem_flag = .{ .enabled = false, .bytes = 0, .source = .flag };
    settings_resolve.launch.prefill_chunk_max = 1024;

    // 1. Multi-row Cooler arch (hy_v4_flash): session-pinned reload up to max_position_embeddings (#420),
    //    explicit --prefill-chunk-max=1024, and --max-concurrent > 1 (#418/#450) under tight --memory-budget-gb.
    var hy_cfg: ModelConfig = .{
        .model_type = "hy_v4_flash",
        .num_hidden_layers = own.layers,
        .first_k_dense_replace = own.dense_layers,
        .num_experts = own.experts,
        .num_experts_per_tok = own.top_k,
        .hidden_size = own.dim,
        .intermediate_size = own.dense_inter,
        .moe_intermediate_size = own.moe_inter,
        .expert_hidden = own.moe_inter,
        .num_attention_heads = own.sparse_heads,
        .num_key_value_heads = own.sparse_heads,
        .head_dim = own.qkDim(),
        .max_position_embeddings = own.max_pos,
        .expert_layout = .exl3_k4,
        .expert_union_within_cache = true,
        .stream_mtp_head = false,
        .has_vision = false,
        .hy4flash = own,
        .serve_defaults = arch_config.releaseServeDefaults("hy4flash"),
    };
    @import("../cooler_side.zig").forTest(&hy_cfg, true);
    // Pin context to full model window (max_position_embeddings) without --ctx-size (D89 reload + #420).
    hy_cfg.pinned_context = hy_cfg.contextCap();
    const hy_per_expert: u64 = 2_009_000;
    const hy_layers: u64 = hy_cfg.expertLayerCount();
    const hy_experts: u64 = hy_cfg.keptExperts();
    hy_cfg.expert_shape = .{
        .union_sets = 1,
        .union_meta_bytes = hy_layers * hy_experts * 32,
        .all_bytes = hy_layers * hy_experts * hy_per_expert,
        .pool_bytes = hy_cfg.expertPoolBytes(),
    };
    const hy_pack: StreamingPack = .{
        .streamed = hy_cfg,
        .split = .{ .trunk = 6_280_000_000, .mtp = 0, .vision = 0 },
        .per_expert = hy_per_expert,
    };

    const kv_bits = bills_policy.defaultKvBits(&hy_cfg);
    for ([_]u32{ 2, 4 }) |conc_flag| {
        bills_server_state.max_concurrent_flag = conc_flag;
        const too_small = try solveMemoryBudgetForPack(&hy_pack, 1 * GiB, false, 0, false);
        try testing.expect(too_small == .too_small);
        const min_t = too_small.too_small.min_tenths;
        try testing.expect((try solveMemoryBudgetForPack(&hy_pack, memoryBudgetTenthsToBytes(min_t - 1), false, 0, false)) == .too_small);

        const min_b = memoryBudgetTenthsToBytes(min_t);
        for ([_]u64{ min_b, min_b + 8 * GiB, min_b + 24 * GiB }) |budget| {
            const res = try solveMemoryBudgetForPack(&hy_pack, budget, false, 0, false);
            try testing.expect(res == .fits);
            const ev = res.fits;
            try testing.expect(ev.breakdown.total_need_bytes <= budget);
            try testing.expect(ev.config.max_concurrent >= 1 and ev.config.max_concurrent <= conc_flag);

            const conc: u64 = @max(1, ev.config.max_concurrent);
            const margin = bills_machine.billMarginBytes();
            const held_pts = bills_policy.heldPointsBill(&ev.config);
            const warm_floor = bills_mlx.warmFloorChunkBytes(&ev.config);
            const bounds = bills_ledger.chunkBoundsOf(&ev.config);
            try testing.expectEqual(@as(u32, 1024), bounds.max);
            const terms_min = bills_ledger.ledgerTermsAt(&ev.config, kv_bits, bounds.min).?;
            const open_room = budget -| ev.breakdown.weights_budget_bytes -| margin -| held_pts;
            try testing.expect(open_room >= warm_floor +| conc *| terms_min.at(hy_cfg.pinned_context));

            const ArenaStub = struct {
                cfg: *const ModelConfig,
                bits: u64,
                pub fn of(self: @This(), rows: u32) anyerror!u64 {
                    return bills_mlx.warmChunkPeakBytes(self.cfg, self.bits, rows);
                }
            };
            const choice = try bills_ledger.chooseLedgerPrefillChunk(&ev.config, bounds, .{
                .room = open_room,
                .arena = ArenaStub{ .cfg = &ev.config, .bits = kv_bits },
            });
            try testing.expect(choice == .chunk);
            try testing.expect(choice.chunk >= bounds.min and choice.chunk <= 1024);
        }
    }

    // At a mid-range streamed budget where slots allow streamedRowsCap >= 4, conc=4 must trade down expert cache slots
    // relative to conc=1 so all 4 concurrent slots are reserved before filling expert cache (#418).
    const streamed_mid: u64 = 48 * GiB;
    bills_server_state.max_concurrent_flag = 1;
    const hy_c1 = (try solveMemoryBudgetForPack(&hy_pack, streamed_mid, false, 0, false)).fits;
    bills_server_state.max_concurrent_flag = 4;
    const hy_c4 = (try solveMemoryBudgetForPack(&hy_pack, streamed_mid, false, 0, false)).fits;
    try testing.expect(!hy_c1.breakdown.resident and !hy_c4.breakdown.resident);
    try testing.expect(hy_c4.config.max_concurrent > 1);
    try testing.expect(hy_c4.breakdown.slots_per_layer < hy_c1.breakdown.slots_per_layer);
    try testing.expect(hy_c4.breakdown.total_need_bytes <= streamed_mid);

    // 2. Qwen4 MLX + MTP (cooler_side=false, stream_mtp_head=true) with --max-concurrent=3:
    //    must reserve streamedRerankCoarseBill AND all 3 concurrent slots before expert cache with zero gap at min_tenths.
    settings_resolve.launch.prefill_chunk_max = null;
    bills_server_state.server_config.max_context_size = 131_072;
    var qwen_base = try syntheticQwenPack(io, a, false, true, 0);
    defer qwen_base.streamed.deinit(a);
    @import("../cooler_side.zig").forTest(&qwen_base.streamed, false);
    qwen_base.streamed.stream_mtp_head = true;
    const q_layers: u64 = qwen_base.streamed.expertLayerCount();
    const q_experts: u64 = qwen_base.streamed.keptExperts();
    const q_per_expert: u64 = 1_450_000;
    const q_geom: StreamingGeometry = .{
        .layout = .exl3_k4,
        .raw_split = .{ .trunk = 3_790 * MiB, .mtp = 1_300 * MiB, .vision = 0 },
        .bill = .{
            .expert_bytes = q_per_expert,
            .shape = .{
                .union_sets = 1,
                .union_meta_bytes = q_layers * q_experts * 32,
                .all_bytes = q_layers * q_experts * q_per_expert,
                .pool_bytes = qwen_base.streamed.expertPoolBytes(),
            },
        },
    };
    const q_mlx_mtp = packFromGeometry(&q_geom, &qwen_base.streamed, 0);
    const mlx_rerank = bills_policy.streamedRerankCoarseBill(q_geom.raw_split, &qwen_base.streamed);
    try testing.expect(mlx_rerank > 200 * MiB);
    try testing.expect(q_mlx_mtp.split.trunk >= q_geom.raw_split.trunk + mlx_rerank);

    bills_server_state.max_concurrent_flag = 1;
    const mlx_c1 = (try solveMemoryBudgetForPack(&q_mlx_mtp, 40 * GiB, false, 0, true)).fits;
    bills_server_state.max_concurrent_flag = 3;
    const mlx_c3 = (try solveMemoryBudgetForPack(&q_mlx_mtp, 40 * GiB, false, 0, true)).fits;
    try testing.expectEqual(@as(u32, 3), mlx_c3.config.max_concurrent);
    try testing.expect(mlx_c3.breakdown.slots_per_layer < mlx_c1.breakdown.slots_per_layer);
    try testing.expect(mlx_c3.breakdown.resident_bytes >= q_geom.raw_split.trunk + q_geom.raw_split.mtp + mlx_rerank);
    try testing.expect(mlx_c3.breakdown.total_need_bytes <= 40 * GiB);
    try testing.expectEqual(
        3 *| bills_mlx.expertStreamingPlannedKvBytes(&mlx_c1.config),
        bills_mlx.expertStreamingPlannedKvBytes(&mlx_c3.config),
    );

    const mlx_tiny = try solveMemoryBudgetForPack(&q_mlx_mtp, 1 * GiB, false, 0, true);
    try testing.expect(mlx_tiny == .too_small);
    const mlx_min_t = mlx_tiny.too_small.min_tenths;
    try testing.expect((try solveMemoryBudgetForPack(&q_mlx_mtp, memoryBudgetTenthsToBytes(mlx_min_t - 1), false, 0, true)) == .too_small);
    try testing.expect((try solveMemoryBudgetForPack(&q_mlx_mtp, memoryBudgetTenthsToBytes(mlx_min_t), false, 0, true)) == .fits);
}

test "issue #483: streamed --loop memory-budget-gb bills loop weights and extra looped layers before loadTrunk" {
    try test_note.needArchs(&.{"qwen4"});
    const a = testing.allocator;
    const io = testing.io;
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_conc = bills_server_state.max_concurrent_flag;
    const saved_chunk_max = settings_resolve.launch.prefill_chunk_max;
    const saved_chunk_min = settings_resolve.launch.prefill_chunk_min;
    defer {
        bills_server_state.server_config.max_context_size = saved_ctx;
        bills_server_state.max_concurrent_flag = saved_conc;
        settings_resolve.launch.prefill_chunk_max = saved_chunk_max;
        settings_resolve.launch.prefill_chunk_min = saved_chunk_min;
    }
    bills_server_state.server_config.max_context_size = 131_072;
    bills_server_state.max_concurrent_flag = 1;
    settings_resolve.launch.prefill_chunk_max = null;
    settings_resolve.launch.prefill_chunk_min = null;

    var pack_off = try syntheticQwenPack(io, a, true, true, 0);
    defer pack_off.streamed.deinit(a);
    pack_off.streamed.pinned_context = 131_072;

    // Pre-load state after `stampLoopAvailability` probes a depth-3 adapter (core [16, 32), 400 MiB weights),
    // while `loop.active` is still false before `loadTrunk`.
    var pack_loop_preload = try syntheticQwenPack(io, a, true, true, 0);
    defer pack_loop_preload.streamed.deinit(a);
    pack_loop_preload.streamed.pinned_context = 131_072;
    const loop_adapter_weights: u64 = 400 * MiB;
    pack_loop_preload.streamed.loop = .{
        .spec = .{ .enabled = true, .depth = 3 },
        .baked_available = true,
        .active = false,
        .planned_active = true,
        .depth = 3,
        .trained_passes = 3,
        .core_start = 16,
        .core_end = 32,
        .resident_bytes = loop_adapter_weights,
        .source = .model,
    };
    const ple_cache_bytes = admission.residentExtra(&pack_off.streamed);
    pack_off.split.trunk +|= ple_cache_bytes;
    pack_loop_preload.split.trunk +|= admission.residentExtra(&pack_loop_preload.streamed);
    try testing.expect(!pack_loop_preload.streamed.loop.active);
    try testing.expectEqual(ple_cache_bytes + loop_adapter_weights, admission.residentExtra(&pack_loop_preload.streamed));

    // 1. At 23 GiB with 131k context, stock fits while depth-3 looped reasoning honestly returns `.too_small`
    //    (previously the solver ignored loop weights & extra layers, promised `.fits`, and crashed at `open`/`seal`).
    const tight_budget: u64 = 23 * GiB;
    const tight_off = try solveMemoryBudgetForPack(&pack_off, tight_budget, false, 0, false);
    const tight_loop = try solveMemoryBudgetForPack(&pack_loop_preload, tight_budget, false, 0, false);
    try testing.expect(tight_off == .fits);
    try testing.expect(tight_loop == .too_small);

    // 2. At a budget that fits looped reasoning (32 GiB), the pre-load solver reserves loop adapter weights
    //    and extra looped KV/GDN/QSA layers, shrinking expert slots so post-load `chooseLedgerPrefillChunk` fits.
    const budget: u64 = 32 * GiB;
    const res_off = (try solveMemoryBudgetForPack(&pack_off, budget, false, 0, false)).fits;
    const res_preload = (try solveMemoryBudgetForPack(&pack_loop_preload, budget, false, 0, false)).fits;

    try testing.expect(res_preload.breakdown.resident_bytes >= res_off.breakdown.resident_bytes + loop_adapter_weights);
    try testing.expect(res_preload.breakdown.slots_per_layer < res_off.breakdown.slots_per_layer);
    try testing.expect(res_preload.breakdown.weights_budget_bytes < res_off.breakdown.weights_budget_bytes);

    // After `loadTrunk` activates the exact same depth-3 loop adapter, pre-load and post-load ledger terms match
    // and `chooseLedgerPrefillChunk` succeeds inside the solved `budget`.
    var post_load_cfg = res_preload.config;
    post_load_cfg.loop.active = true;

    const kv_bits = bills_policy.defaultKvBits(&post_load_cfg);
    const bounds = bills_ledger.chunkBoundsOf(&post_load_cfg);
    const terms_preload = bills_ledger.ledgerTermsAt(&res_preload.config, kv_bits, bounds.min).?;
    const terms_post = bills_ledger.ledgerTermsAt(&post_load_cfg, kv_bits, bounds.min).?;
    try testing.expectEqual(terms_preload.at(131_072), terms_post.at(131_072));

    const margin = bills_machine.billMarginBytes();
    const held_pts = bills_policy.heldPointsBill(&post_load_cfg);
    const open_room = budget -| res_preload.breakdown.weights_budget_bytes -| margin -| held_pts;

    const ArenaStub = struct {
        cfg: *const ModelConfig,
        bits: u64,
        pub fn of(self: @This(), rows: u32) anyerror!u64 {
            return bills_mlx.warmChunkPeakBytes(self.cfg, self.bits, rows);
        }
    };
    const choice_post = try bills_ledger.chooseLedgerPrefillChunk(&post_load_cfg, bounds, .{
        .room = open_room,
        .arena = ArenaStub{ .cfg = &post_load_cfg, .bits = kv_bits },
    });
    try testing.expect(choice_post == .chunk);
}

test "plannedRamDefaultBeside: min-only prefill_chunk_min = 16384 matches explicit prefill_chunk_max = 16384" {
    const server_state = @import("../server_state.zig");
    const saved_max = settings_resolve.launch.prefill_chunk_max;
    const saved_min = settings_resolve.launch.prefill_chunk_min;
    const saved_ctx = server_state.server_config.max_context_size;
    defer {
        settings_resolve.launch.prefill_chunk_max = saved_max;
        settings_resolve.launch.prefill_chunk_min = saved_min;
        server_state.server_config.max_context_size = saved_ctx;
    }
    server_state.server_config.max_context_size = 0;

    var cfg: ModelConfig = .{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 1_048_576,
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .serve_defaults = .{ .context = 262_144 },
        .expert_streaming = true,
        .cooler = .{ .for_test = true },
    };
    cfg.prefix_cache.stamped = true;
    cfg.prefix_cache.plan = .{
        .disk = .{ .mode = .off, .bytes = 0, .source = .flag },
        .ram = .{ .enabled = true, .bytes = 1 << 30, .source = .flag },
    };

    settings_resolve.launch.prefill_chunk_max = 16384;
    settings_resolve.launch.prefill_chunk_min = null;
    const explicit_16k = plannedRamDefaultBeside(&cfg);

    settings_resolve.launch.prefill_chunk_max = null;
    settings_resolve.launch.prefill_chunk_min = 16384;
    const min_only_16k = plannedRamDefaultBeside(&cfg);

    try testing.expectEqual(@as(u64, 16384), bills_ledger.chunkBeforeLoad(&cfg));
    try testing.expectEqual(explicit_16k, min_only_16k);
}

test "streamed expert budget and preflight account for kv_offload_slab_bytes exactly once" {
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const saved_ctx = bills_server_state.server_config.max_context_size;
    defer bills_server_state.server_config.max_context_size = saved_ctx;
    bills_server_state.server_config.max_context_size = 250_000;

    const base_cfg: ModelConfig = .{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 1_048_576,
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .hidden_size = 2560,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
        .num_experts = 512,
        .num_experts_per_tok = 8,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .expert_layout = .exl3_k4,
        .expert_quant_codebook = .spec1,
        .stream_mtp_head = true,
        .expert_streaming = true,
        .cooler = .{ .for_test = true },
        .kv_offload_active = true,
        .kv_offload_slab_bytes = 0,
    };
    const split: model_weights.ResidentSplit = .{
        .trunk = 4_070_000_000,
        .mtp = 1_360_000_000,
        .vision = 0,
    };
    const per_expert: u64 = 1_313_000;
    const budget_26g: u64 = 26 * GiB;

    const pack0: StreamingPack = .{ .streamed = base_cfg, .split = split, .per_expert = per_expert };
    const solve0 = try solveMemoryBudgetForPack(&pack0, budget_26g, false, 0, true);
    try testing.expect(solve0 == .fits);

    var off_cfg = base_cfg;
    const slab_1g: u64 = 1024 * MiB;
    off_cfg.kv_offload_slab_bytes = slab_1g;
    const pack1: StreamingPack = .{ .streamed = off_cfg, .split = split, .per_expert = per_expert };
    const solve1 = try solveMemoryBudgetForPack(&pack1, budget_26g, false, 0, true);
    try testing.expect(solve1 == .fits);

    // Adding 1 GiB of `kv_offload_slab_bytes` must carve ~1 GiB (counted ONCE, not twice!) out of expert_cache.
    const slots0 = solve0.fits.breakdown.slots_per_layer;
    const slots1 = solve1.fits.breakdown.slots_per_layer;
    try testing.expect(slots1 < slots0);
    const freed_cache = solve0.fits.breakdown.cache_bytes -| solve1.fits.breakdown.cache_bytes;
    try testing.expect(freed_cache >= slab_1g - 100 * MiB);
    try testing.expect(freed_cache <= slab_1g + 200 * MiB);

    // Every live check (`beside`, `fit_need`, `loadRequirementBytes`) includes `kv_offload_slab_bytes` exactly once.
    const cfg_check = solve1.fits.config;
    var cfg_no_slab = cfg_check;
    cfg_no_slab.kv_offload_slab_bytes = 0;
    try testing.expectEqual(
        expertStreamingBesideBudgetBytes(&cfg_no_slab) + slab_1g,
        expertStreamingBesideBudgetBytes(&cfg_check),
    );
    try testing.expectEqual(
        expertStreamingFitNeed(&cfg_no_slab, 0, solve1.fits.resident) + slab_1g,
        expertStreamingFitNeed(&cfg_check, 0, solve1.fits.resident),
    );
    try testing.expectEqual(
        bills_mlx.loadRequirementBytes(&cfg_no_slab, solve1.fits.resident, true, 0) + slab_1g,
        bills_mlx.loadRequirementBytes(&cfg_check, solve1.fits.resident, true, 0),
    );
}

test "plannedRamDefaultBeside: auto-ctx conc floor preserves single-request, explicit --ctx-size, ledger, and off-ledger MLX transient+margin" {
    try test_note.needArchs(&.{"qwen4"});
    const server_state = @import("../server_state.zig");
    const saved_ctx = server_state.server_config.max_context_size;
    defer server_state.server_config.max_context_size = saved_ctx;

    // 1. Ledger arch (qwen4_exp Cooler): auto-ctx conc > 1 takes max(terms.at(def_ctx), conc * terms.at(floor)),
    //    single-request keeps terms.at(def_ctx), and explicit --ctx-size returns exact expertStreamingBesideBudgetBytes.
    var qcfg: ModelConfig = .{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 1_048_576,
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .serve_defaults = .{ .context = 262_144 },
        .expert_streaming = true,
        .expert_resident = true,
        .cooler = .{ .for_test = true },
    };
    qcfg.prefix_cache.stamped = true;
    qcfg.prefix_cache.plan = .{
        .disk = .{ .mode = .off, .bytes = 0, .source = .flag },
        .ram = .{ .enabled = false, .bytes = 0, .source = .flag },
    };
    server_state.server_config.max_context_size = 0;
    qcfg.max_concurrent = 1;
    const q_c1 = plannedRamDefaultBeside(&qcfg);
    qcfg.max_concurrent = 4;
    const q_c4 = plannedRamDefaultBeside(&qcfg);
    qcfg.max_concurrent = 16;
    const q_c16 = plannedRamDefaultBeside(&qcfg);
    try testing.expect(q_c4 >= q_c1);
    try testing.expect(q_c16 > q_c4);
    const q_terms = bills_ledger.ledgerTermsAt(&qcfg, bills_policy.defaultKvBits(&qcfg), bills_ledger.chunkBoundsOf(&qcfg).max).?;
    try testing.expectEqual(@max(q_terms.at(262_144), 16 *| q_terms.at(bills_ledger.AUTO_CONC_FLOOR_TOKENS)), q_c16);

    // Explicit --ctx-size bypasses auto-ctx math completely.
    server_state.server_config.max_context_size = 32_768;
    try testing.expectEqual(budget_mod.expertStreamingBesideBudgetBytes(&qcfg), plannedRamDefaultBeside(&qcfg));

    // 2. Off-ledger MLX path (`cooler = false`): auto-ctx conc > 1 keeps prefill working set + billMargin alongside
    //    concurrent slots (both when def_ctx <= AUTO_CONC_FLOOR_TOKENS and when def_ctx > AUTO_CONC_FLOOR_TOKENS).
    server_state.server_config.max_context_size = 0;
    var mcfg = qcfg;
    mcfg.cooler = .{ .for_test = false };
    mcfg.serve_defaults = .{ .context = 32_768 };
    mcfg.pinned_context = 32_768;
    mcfg.max_concurrent = 1;
    const m_c1 = plannedRamDefaultBeside(&mcfg);
    mcfg.max_concurrent = 4;
    const m_c4 = plannedRamDefaultBeside(&mcfg);
    const m_kv = bills_policy.defaultKvBits(&mcfg);
    const m_slot = bills_policy.sessionBytesPerToken(&mcfg, m_kv) *| 32_768 +| bills_policy.slotRingBytes(&mcfg, m_kv);
    try testing.expectEqual(m_c1 +| 3 *| m_slot, m_c4);
    try testing.expect(m_c4 > 4 *| m_slot);

    // Above AUTO_CONC_FLOOR_TOKENS (262K default context, conc = 8): still strictly above bare 8 * 64K KV/ring
    // because prefill working set + billMargin stay reserved alongside concurrent slots.
    mcfg.serve_defaults = .{ .context = 262_144 };
    mcfg.pinned_context = 65_536;
    mcfg.max_concurrent = 8;
    const m_wide = plannedRamDefaultBeside(&mcfg);
    const m_slot_64k = bills_policy.sessionBytesPerToken(&mcfg, m_kv) *| bills_ledger.AUTO_CONC_FLOOR_TOKENS +| bills_policy.slotRingBytes(&mcfg, m_kv);
    try testing.expect(m_wide > 8 *| m_slot_64k);
}

test "issue #1207: tail-aliasing safety guards (non-aliasing archs, low-borrow spillover, sole-arena, and co-resident ledger)" {
    try test_note.needArchs(&.{"qwen4"});
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const ledger_mod = @import("ledger.zig");
    const bills = @import("root.zig");

    const saved_ctx = bills_server_state.server_config.max_context_size;
    const saved_min = settings_resolve.launch.prefill_chunk_min;
    const saved_max = settings_resolve.launch.prefill_chunk_max;
    defer {
        bills_server_state.server_config.max_context_size = saved_ctx;
        settings_resolve.launch.prefill_chunk_min = saved_min;
        settings_resolve.launch.prefill_chunk_max = saved_max;
    }
    bills_server_state.server_config.max_context_size = 65_536;
    settings_resolve.launch.prefill_chunk_min = null;
    settings_resolve.launch.prefill_chunk_max = 8192;

    // 1. Non-aliasing arch (Qwen4 streamed with expert_borrow_bytes == 0): tailAliasesWideArena is false,
    //    tailAliasedArenaBytes returns exact unaliased_arena, and preferred cap stays 4096.
    var qcfg: ModelConfig = .{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 1_048_576,
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .hidden_size = 2560,
        .num_experts = 512,
        .num_experts_per_tok = 8,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .expert_streaming = true,
        .expert_cache_bytes = 24 * GiB,
        .expert_borrow_bytes = 0,
        .cooler = .{ .for_test = true },
    };
    try testing.expect(!bills_ledger.tailAliasesWideArena(&qcfg));
    try testing.expectEqual(@as(u64, 7200 * MiB), bills_ledger.tailAliasedArenaBytes(&qcfg, 7200 * MiB, 1000 * MiB, 1000 * MiB));
    var bbuf: [256]u8 = undefined;
    const qbounds = bills_ledger.prefillChunkBounds(&bbuf, &qcfg).bounds;
    try testing.expectEqual(@as(u32, 4096), bills_ledger.streamedPreferredChunkCapFor(&qcfg, qbounds));

    // Resident load with borrow_bytes > 0 still never tail-aliases (`isStreamedExperts == false`).
    var res_cfg = qcfg;
    res_cfg.expert_resident = true;
    res_cfg.expert_borrow_bytes = 12 * GiB;
    try testing.expect(!bills_ledger.tailAliasesWideArena(&res_cfg));
    try testing.expectEqual(@as(u64, 7200 * MiB), bills_ledger.tailAliasedArenaBytes(&res_cfg, 7200 * MiB, 1000 * MiB, 1000 * MiB));

    // 2. Low-borrow spillover guard: when `7/8 * expert_borrow_bytes` is smaller than the wide arena,
    //    `tailAliasedArenaBytes` bills the exact unaliased spillover (`unaliased - 7/8 * borrow`).
    var low_cfg = qcfg;
    low_cfg.expert_borrow_bytes = 4 * GiB; // 7/8 * 4 GiB = 3.5 GiB = 3584 MiB
    try testing.expect(bills_ledger.tailAliasesWideArena(&low_cfg));
    const low_net = bills_ledger.tailAliasedArenaBytes(&low_cfg, 7200 * MiB, 1000 * MiB, 1000 * MiB);
    try testing.expectEqual(@as(u64, 7200 * MiB - 3584 * MiB), low_net);
    // At base rung (512), unaliased == base_arena -> exact identity (`min_tenths` unchanged).
    try testing.expectEqual(@as(u64, 1000 * MiB), bills_ledger.tailAliasedArenaBytes(&low_cfg, 1000 * MiB, 1000 * MiB, 1000 * MiB));

    // 3. Static ledger co-residency, sole-arena, and #1345 auto-cap guards in `chooseLedgerPrefillChunkDetailed`:
    //    - under default bounds (512..8192), tail-aliasing caps at 4096 (never borrowing warm decoder slabs just to
    //      widen 4096 -> 8192, #1345), while unaliased 8192 still wins with `tail_alias == false` when room fits;
    //    - `open_sole_arena = false` or a second live ledger (`unseenBeside > 0`) disables tail-aliasing credit;
    //    - explicit `--prefill-chunk-min 8192` still admits tail-aliased 8192 (`tail_alias == true`) subject to `open_mount_room`.
    var alias_cfg = qcfg;
    alias_cfg.expert_borrow_bytes = 12 * GiB;
    alias_cfg.prefix_cache.stamped = true;
    alias_cfg.prefix_cache.plan = .{
        .disk = .{ .mode = .off, .bytes = 0, .source = .flag },
        .ram = .{ .enabled = false, .bytes = 0, .source = .flag },
    };
    try testing.expectEqual(@as(u32, 4096), bills_ledger.streamedPreferredChunkCapFor(&alias_cfg, qbounds));
    const MockArena = struct {
        fn at(_: *anyopaque, chunk: u32) anyerror!u64 {
            return switch (chunk) {
                512 => 1000 * MiB,
                1024 => 1452 * MiB,
                2048 => 2109 * MiB,
                4096 => 3748 * MiB,
                8192 => 7200 * MiB,
                else => 14_000 * MiB,
            };
        }
        var tok: u8 = 0;
        const iface: bills.ArenaAt = .{ .ctx = &tok, .at = at };
    };
    const kv = bills_policy.defaultKvBits(&alias_cfg);
    const req_4k = bills_ledger.ledgerTermsAt(&alias_cfg, kv, 4096).?.at(65_536);
    const eff_4k = bills_ledger.tailAliasedMeasuredArenaBytes(&alias_cfg, 3748 * MiB, 1000 * MiB);
    // Pick room that fits tail-aliased 4096 (`eff_4k + req_4k`) and unaliased 2048, but NOT unaliased 4096 (`3748 MiB + req_4k`).
    const room = @max(eff_4k + req_4k + 128 * MiB, 2109 * MiB + req_4k + 128 * MiB);
    try testing.expect(room < 3748 * MiB + req_4k);

    var l1: ledger_mod.Ledger = .{};
    l1.setBudget(50 * GiB);
    l1.open_sole_arena = true;
    l1.open_mount_room = 10 * GiB;
    defer l1.letGo();
    alias_cfg.static_ledger = &l1;
    defer alias_cfg.static_ledger = null;

    // Sole ledger + generous mount_room -> 4096 admitted via tail-aliasing (does NOT borrow slabs for 8192, #1345).
    const p_sole = try bills_ledger.chooseLedgerPrefillChunkDetailed(&alias_cfg, qbounds, .{ .room = room, .arena = MockArena.iface });
    try testing.expect(p_sole.choice == .chunk);
    try testing.expectEqual(@as(u32, 4096), p_sole.choice.chunk);
    try testing.expect(p_sole.tail_alias);

    // Roomy host where unaliased 4096 fits (but unaliased 8192 beside full auto_window does not):
    // chooses 4096 UNALIASED (`tail_alias == false`) so planBuild skips aliasing altogether (#1345).
    const room_unaliased_4k = 3748 * MiB + req_4k + 128 * MiB;
    const p_unaliased_4k = try bills_ledger.chooseLedgerPrefillChunkDetailed(&alias_cfg, qbounds, .{ .room = room_unaliased_4k, .arena = MockArena.iface });
    try testing.expect(p_unaliased_4k.choice == .chunk);
    try testing.expectEqual(@as(u32, 4096), p_unaliased_4k.choice.chunk);
    try testing.expect(!p_unaliased_4k.tail_alias);

    // Very roomy host where unaliased 8192 fits beside full auto_window: chooses 8192 UNALIASED (`tail_alias == false`).
    const req_8k_full = bills_ledger.ledgerTermsAt(&alias_cfg, kv, 8192).?.at(bills_ledger.ledgerAutoWindow(&alias_cfg));
    const p_unaliased_8k = try bills_ledger.chooseLedgerPrefillChunkDetailed(&alias_cfg, qbounds, .{ .room = 7200 * MiB + req_8k_full + 128 * MiB, .arena = MockArena.iface });
    try testing.expect(p_unaliased_8k.choice == .chunk);
    try testing.expectEqual(@as(u32, 8192), p_unaliased_8k.choice.chunk);
    try testing.expect(!p_unaliased_8k.tail_alias);

    // Tight `open_mount_room` (3 GiB < 3748 MiB) -> steps down to 2048 (2109 MiB <= 3 GiB).
    l1.open_mount_room = 3 * GiB;
    const p_mount = try bills_ledger.chooseLedgerPrefillChunkDetailed(&alias_cfg, qbounds, .{ .room = room, .arena = MockArena.iface });
    try testing.expect(p_mount.choice == .chunk);
    try testing.expectEqual(@as(u32, 2048), p_mount.choice.chunk);
    l1.open_mount_room = 10 * GiB;

    // `open_sole_arena = false` -> disables tail-aliasing credit, drops below 4096.
    l1.open_sole_arena = false;
    const p_shared = try bills_ledger.chooseLedgerPrefillChunkDetailed(&alias_cfg, qbounds, .{ .room = room, .arena = MockArena.iface });
    try testing.expect(p_shared.choice == .chunk);
    try testing.expect(p_shared.choice.chunk < 4096);
    try testing.expect(!p_shared.tail_alias);
    l1.open_sole_arena = true;

    // Second live ledger (`unseenBeside(&l1) > 0`) -> disables tail-aliasing credit, drops below 4096.
    var l2: ledger_mod.Ledger = .{};
    l2.setBudget(20 * GiB);
    l2.holdWhole(4 * GiB);
    defer l2.letGo();
    const p_beside = try bills_ledger.chooseLedgerPrefillChunkDetailed(&alias_cfg, qbounds, .{ .room = room, .arena = MockArena.iface });
    try testing.expect(p_beside.choice == .chunk);
    try testing.expect(p_beside.choice.chunk < 4096);
    try testing.expect(!p_beside.tail_alias);
    l2.letGo();

    // Explicit `--prefill-chunk-min 8192` still claims tail-aliasing credit for 8192 when sole + mount_room allows.
    settings_resolve.launch.prefill_chunk_min = 8192;
    defer settings_resolve.launch.prefill_chunk_min = null;
    const bounds_min8k = bills_ledger.prefillChunkBounds(&bbuf, &alias_cfg).bounds;
    try testing.expectEqual(@as(u32, 8192), bills_ledger.streamedPreferredChunkCapFor(&alias_cfg, bounds_min8k));
    const req_8k_floor = bills_ledger.ledgerTermsAt(&alias_cfg, kv, 8192).?.at(65_536);
    const eff_8k = bills_ledger.tailAliasedMeasuredArenaBytes(&alias_cfg, 7200 * MiB, 1000 * MiB);
    const room_min8k = eff_8k + req_8k_floor + 128 * MiB;
    try testing.expect(room_min8k < 7200 * MiB + req_8k_floor);
    const p_min8k = try bills_ledger.chooseLedgerPrefillChunkDetailed(&alias_cfg, bounds_min8k, .{ .room = room_min8k, .arena = MockArena.iface });
    try testing.expect(p_min8k.choice == .chunk);
    try testing.expectEqual(@as(u32, 8192), p_min8k.choice.chunk);
    try testing.expect(p_min8k.tail_alias);
    l1.open_mount_room = 5 * GiB; // < 7200 MiB transient mount ceiling -> refused cleanly
    const p_min8k_mount = try bills_ledger.chooseLedgerPrefillChunkDetailed(&alias_cfg, bounds_min8k, .{ .room = room_min8k, .arena = MockArena.iface });
    try testing.expect(p_min8k_mount.choice == .refused);
    l1.open_mount_room = 10 * GiB;
}

test "resident-expert priority shrinks auto kv_offload_slab_bytes before spilling experts to SSD" {
    try test_note.needArchs(&.{"qwen4"});
    const arch_kv_offload = @import("../arch/kv_offload.zig");
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const saved_ctx = bills_server_state.server_config.max_context_size;
    defer bills_server_state.server_config.max_context_size = saved_ctx;
    bills_server_state.server_config.max_context_size = 0;

    var cfg: ModelConfig = .{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 1_048_576,
        .num_hidden_layers = 40,
        .full_attention_interval = 4,
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .hidden_size = 2560,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
        .num_experts = 512,
        .num_experts_per_tok = 8,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .expert_layout = .exl3_k4,
        .expert_quant_codebook = .spec1,
        .stream_mtp_head = true,
        .max_concurrent = 1,
        .cooler = .{ .for_test = true },
    };
    const kv_bits: u8 = @intCast(bills_policy.defaultKvBits(&cfg));
    const floor = arch_kv_offload.minSlabPool(&cfg, kv_bits).?;
    arch_kv_offload.planOnConfig(&cfg, .{ .mode = .on }, kv_bits, 28 * GiB / 4, 0);
    try testing.expect(cfg.kv_offload_active);
    try testing.expect(!cfg.kv_offload_slab_pinned);
    const planned_slab = cfg.kv_offload_slab_bytes;
    try testing.expect(planned_slab > floor.min_bytes + 256 * MiB);

    const per_expert: u64 = 950_000; // ~19.45 GB total across 40 × 512 experts
    const all_experts: u64 = per_expert * 40 * 512;
    const geom: StreamingGeometry = .{
        .layout = .exl3_k4,
        .raw_split = .{ .trunk = 5 * GiB, .mtp = 1 * GiB, .vision = 0 },
        .bill = .{ .expert_bytes = per_expert, .shape = .{ .all_bytes = all_experts } },
    };

    var cfg_min = cfg;
    cfg_min.kv_offload_slab_bytes = floor.min_bytes;
    const pack_min = packFromGeometry(&geom, &cfg_min, 0);
    const pack_full = packFromGeometry(&geom, &cfg, 0);
    const w_res = pack_full.split.trunk +| pack_full.split.mtp +| all_experts;
    const ev_min = budget_mod.evaluateWeightsBudget(&pack_min, w_res, false, 0, true).?;
    const ev_full = budget_mod.evaluateWeightsBudget(&pack_full, w_res, false, 0, true).?;
    const tight_budget = ev_min.breakdown.total_need_bytes + 500 * MiB;
    try testing.expect(tight_budget < ev_full.breakdown.total_need_bytes);

    // Pinned override does NOT shrink -> spills experts to SSD streaming.
    var cfg_pinned = cfg;
    cfg_pinned.kv_offload_slab_pinned = true;
    const pack_pinned = packFromGeometry(&geom, &cfg_pinned, 0);
    const ev_pinned = (try solveMemoryBudgetForPack(&pack_pinned, tight_budget, false, 0, true)).fits;
    try testing.expect(!ev_pinned.breakdown.resident);
    try testing.expect(ev_pinned.breakdown.slots_per_layer < 512);

    // Auto shrinks slab pool while keeping all 512/512 experts resident AND reserving >= 384 MiB dynamic headroom.
    const ev_auto = (try solveMemoryBudgetForPack(&pack_full, tight_budget, false, 0, true)).fits;
    try testing.expect(ev_auto.breakdown.resident);
    try testing.expect(ev_auto.config.expert_resident);
    try testing.expectEqual(@as(u16, 512), ev_auto.breakdown.slots_per_layer);
    try testing.expect(ev_auto.config.kv_offload_slab_bytes >= floor.min_bytes);
    try testing.expect(ev_auto.config.kv_offload_slab_bytes < planned_slab);
    try testing.expectEqual(@as(u64, 0), ev_auto.config.kv_offload_slab_bytes % floor.page_bytes);
    try testing.expect(ev_auto.breakdown.total_need_bytes + budget_mod.resident_kv_slab_headroom_reserve_bytes <= tight_budget);
}

test "applyStreamingPlan clears expert_ssd_budget_bytes on resident plans even when gb96/gb128 tier pins 80/108 GiB" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const tp0: TestPreflight = .{};
    const roomy = bills_machine.BudgetLimits{ .wired_limit = 125_000 << 20, .ceiling = 125 * GiB, .ceiling_name = "iogpu.wired_limit_mb", .margin = GiB, .user_wire = 0, .user_wire_name = "", .user_wire_margin = GiB };
    const small_need = 40 * GiB;
    // Intentional tier contract: gb96/gb128 keep 80/108 GiB defaults (`dsv41_bills_test` issue #1156).
    const d96 = ramDefaultBudget(.gb96, small_need, 4 * GiB, roomy, tp0.needPlanner());
    try t.expectEqual(80 * GiB, d96.bytes);
    const d128 = ramDefaultBudget(.gb128, small_need, 4 * GiB, roomy, tp0.needPlanner());
    try t.expectEqual(108 * GiB, d128.bytes);

    // applyStreamingPlan clears expert_ssd_budget_bytes on resident plans even when ledger is non-null.
    var cfg: ModelConfig = .{ .model_type = "qwen4_exp", .num_hidden_layers = 48, .num_experts = 512, .num_experts_per_tok = 8 };
    const res_plan: budget_mod.StreamingPlan = .{
        .layout = .exl3_k4,
        .split = .{ .trunk = 4 * GiB, .mtp = 0 },
        .vision = .{},
        .resolved = .{
            .cache_bytes = 20 * GiB,
            .ledger = .{
                .budget_bytes = 108 * GiB,
                .trunk_bytes = 4 * GiB,
                .mtp_bytes = 0,
                .vision_bytes = 0,
                .workspace_bytes = 0,
                .selected_bytes = 0,
                .bounce_bytes = 0,
                .pool_bytes = 0,
                .kept_bytes = 0,
                .cache_bytes = 20 * GiB,
                .slots_per_layer = 512,
                .resident = true,
            },
        },
        .cache = .{ .resident = true, .slots_per_layer = 512, .expert_bytes = 0, .cache_bytes = 20 * GiB, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0 },
    };
    budget_mod.applyStreamingPlan(&cfg, res_plan, 108 * GiB);
    try t.expectEqual(@as(u64, 0), cfg.expert_ssd_budget_bytes);
}

test "chunkHoldingContext applies tail-aliasing only when canTailAliasNow holds" {
    try test_note.needArchs(&.{"qwen4"});
    const bills = @import("root.zig");
    const ledger_mod = @import("ledger.zig");
    const t = testing;
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    const saved_max = settings_resolve.launch.prefill_chunk_max;
    const saved_min = settings_resolve.launch.prefill_chunk_min;
    defer {
        settings_resolve.launch.prefill_chunk_max = saved_max;
        settings_resolve.launch.prefill_chunk_min = saved_min;
    }
    settings_resolve.launch.prefill_chunk_min = null;
    settings_resolve.launch.prefill_chunk_max = 8192;

    var cfg: ModelConfig = .{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 1_048_576,
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .hidden_size = 2560,
        .num_experts = 512,
        .num_experts_per_tok = 8,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .expert_streaming = true,
        .expert_cache_bytes = 24 * GiB,
        .expert_borrow_bytes = 12 * GiB,
        .cooler = .{ .for_test = true },
    };
    var bbuf: [256]u8 = undefined;
    const bounds = bills_ledger.prefillChunkBounds(&bbuf, &cfg).bounds;
    const MockArena = struct {
        fn at(_: *anyopaque, chunk: u32) anyerror!u64 {
            return switch (chunk) {
                512 => 1000 * MiB,
                1024 => 1452 * MiB,
                2048 => 2109 * MiB,
                4096 => 3748 * MiB,
                else => 7200 * MiB,
            };
        }
        var tok: u8 = 0;
        const iface: bills.ArenaAt = .{ .ctx = &tok, .at = at };
    };
    const kv = bills_policy.defaultKvBits(&cfg);
    const req_4k = bills_ledger.ledgerTermsAt(&cfg, kv, 4096).?.at(65_536);
    const eff_4k = bills_ledger.tailAliasedMeasuredArenaBytes(&cfg, 3748 * MiB, 1000 * MiB);
    const held: u64 = 20 * GiB;
    const budget = held + eff_4k + req_4k + 64 * MiB;
    try t.expect(budget < held + 3748 * MiB + req_4k);

    var l1: ledger_mod.Ledger = .{};
    l1.setBudget(budget);
    l1.open_sole_arena = true;
    l1.open_mount_room = 10 * GiB;
    defer l1.letGo();
    cfg.static_ledger = &l1;
    defer cfg.static_ledger = null;

    try t.expectEqual(@as(?u32, 4096), try bills_ledger.chunkHoldingContext(&cfg, bounds, 8192, 65_536, held, budget, MockArena.iface));
    l1.open_sole_arena = false;
    try t.expect((try bills_ledger.chunkHoldingContext(&cfg, bounds, 8192, 65_536, held, budget, MockArena.iface)) != @as(?u32, 4096));
}

test "plannedRamDefaultBeside: preserves kv_offload_slab_bytes on auto-ctx RAM defaults and uses defaultKvBits on non-ledger branch" {
    try test_note.needArchs(&.{"qwen4"});
    const GiB: u64 = 1 << 30;
    const saved_ctx = bills_server_state.server_config.max_context_size;
    defer bills_server_state.server_config.max_context_size = saved_ctx;
    bills_server_state.server_config.max_context_size = 0;

    var cfg: ModelConfig = .{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 1_048_576,
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .serve_defaults = .{ .context = 262_144 },
        .expert_streaming = true,
        .expert_resident = true,
        .max_concurrent = 1,
        .cooler = .{ .for_test = true },
    };
    cfg.prefix_cache.stamped = true;
    cfg.prefix_cache.plan = .{
        .disk = .{ .mode = .off, .bytes = 0, .source = .flag },
        .ram = .{ .enabled = false, .bytes = 0, .source = .flag },
    };
    const without_slab = plannedRamDefaultBeside(&cfg);
    cfg.kv_offload_active = true;
    cfg.kv_offload_slab_bytes = 1 * GiB;
    const with_slab = plannedRamDefaultBeside(&cfg);
    try testing.expectEqual(without_slab + 1 * GiB, with_slab);

    // Off-ledger MLX branch respects defaultKvBits instead of hardcoded 16-bit.
    var mcfg = cfg;
    mcfg.cooler = .{ .for_test = false };
    mcfg.pinned_context = 65_536;
    mcfg.kv_offload_active = false;
    mcfg.kv_offload_slab_bytes = 0;
    mcfg.overrides.kv_quant = .{ .scheme = .affine, .bits = 8, .group_size = 64 };
    const q8_beside = plannedRamDefaultBeside(&mcfg);
    mcfg.overrides.kv_quant = .dense;
    const fp16_beside = plannedRamDefaultBeside(&mcfg);
    try testing.expect(q8_beside < fp16_beside);
}

test "canTailAliasNow rejects sibling static ledger with unseen==0 and sibling non-ledger Cooler model" {
    try test_note.needArchs(&.{"qwen4"});
    const registry_mod = @import("../model_registry.zig");
    const ledger_mod = @import("ledger.zig");
    const GiB: u64 = 1 << 30;
    const saved_reg = bills_server_state.global_registry;
    defer bills_server_state.global_registry = saved_reg;

    const reg = try registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();
    bills_server_state.global_registry = reg;

    var cfg: ModelConfig = .{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 1_048_576,
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .hidden_size = 2560,
        .num_experts = 512,
        .num_experts_per_tok = 8,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .expert_streaming = true,
        .expert_cache_bytes = 24 * GiB,
        .expert_borrow_bytes = 12 * GiB,
        .cooler = .{ .for_test = true },
    };
    var l1: ledger_mod.Ledger = .{};
    l1.setBudget(40 * GiB);
    l1.open_sole_arena = true;
    defer l1.letGo();
    cfg.static_ledger = &l1;
    defer cfg.static_ledger = null;

    // Empty registry -> sole owner can tail-alias.
    try testing.expect(bills_ledger.canTailAliasNow(&cfg));

    // Sibling ready non-Cooler MLX model does NOT block tail-aliasing.
    const mlx_entry = try reg.registerStub("mlx-sib", "/tmp/mlx-sib", 1 * GiB);
    var mlx_cfg: ModelConfig = .{ .model_type = "qwen4_exp", .cooler = .{ .for_test = false } };
    mlx_entry.config = &mlx_cfg;
    mlx_entry.state = .ready;
    defer {
        mlx_entry.config = null;
        mlx_entry.state = .unloaded;
    }
    try testing.expect(bills_ledger.canTailAliasNow(&cfg));

    // Sibling ready static ledger whose unseen == 0 (seen == budget) blocks tail-aliasing.
    var l2: ledger_mod.Ledger = .{};
    l2.setBudget(20 * GiB);
    l2.holdWhole(20 * GiB);
    defer l2.letGo();
    try testing.expectEqual(@as(u64, 0), ledger_mod.unseenBeside(&l1));
    const led_entry = try reg.registerStub("led-sib", "/tmp/led-sib", 1 * GiB);
    var led_cfg: ModelConfig = .{ .model_type = "qwen4_exp", .cooler = .{ .for_test = true }, .static_ledger = &l2 };
    led_entry.config = &led_cfg;
    led_entry.state = .ready;
    defer {
        led_entry.config = null;
        led_entry.state = .unloaded;
    }
    try testing.expect(!bills_ledger.canTailAliasNow(&cfg));
    led_entry.state = .unloaded;

    // Sibling ready non-ledger Cooler model blocks tail-aliasing.
    const cooler_entry = try reg.registerStub("cooler-sib", "/tmp/cooler-sib", 1 * GiB);
    var cooler_cfg: ModelConfig = .{ .model_type = "qwen4_exp", .cooler = .{ .for_test = true } };
    cooler_entry.config = &cooler_cfg;
    cooler_entry.state = .ready;
    defer {
        cooler_entry.config = null;
        cooler_entry.state = .unloaded;
    }
    try testing.expect(!bills_ledger.canTailAliasNow(&cfg));
}

test "parseWeightBudgetGbTenths shares exact tenths semantics with memory budget parser" {
    const t = testing;
    try t.expectEqual(@as(u32, 420), try budget_mod.parseWeightBudgetGbTenths("42"));
    try t.expectEqual(@as(u32, 425), try budget_mod.parseWeightBudgetGbTenths("42.5"));
    try t.expectEqual(@as(u32, 5120), try budget_mod.parseWeightBudgetGbTenths("512.0"));
    try expectError(error.InvalidWeightBudgetGb, budget_mod.parseWeightBudgetGbTenths("0"));
    try expectError(error.InvalidWeightBudgetGb, budget_mod.parseWeightBudgetGbTenths("42.25"));
    try expectError(error.InvalidWeightBudgetGb, budget_mod.parseWeightBudgetGbTenths("513"));
}

test "resolveBudgetDual and resolveBudgetCheckedDual: independent axes, legacy aliases, conflict override, and W > M refusal" {
    const t = testing;
    const GiB: u64 = 1 << 30;

    // 1. M only
    const m_only = try budget_mod.resolveBudgetDual(530, 0, 0, 0, 0, 0, true);
    try t.expectEqual(BudgetMode.total_memory, m_only.mode);
    try t.expectEqual(@as(u32, 530), m_only.tenths);
    try t.expectEqual(@as(u32, 0), m_only.weight_cap_tenths);
    try t.expectEqual(@as(u64, 0), m_only.weight_cap_bytes);
    try t.expectEqual(SsdBudgetOrigin.none, m_only.weight_origin);
    try t.expect(!m_only.weight_from_legacy_ssd);

    // 2. W only (canonical --weight-budget-gb)
    const w_only = try budget_mod.resolveBudgetDual(0, 425, 0, 0, 0, 0, true);
    try t.expectEqual(BudgetMode.weights_only, w_only.mode);
    try t.expectEqual(@as(u32, 425), w_only.tenths);
    try t.expectEqual(@as(u32, 425), w_only.weight_cap_tenths);
    try t.expectEqual(memoryBudgetTenthsToBytes(425), w_only.bytes);
    try t.expectEqual(memoryBudgetTenthsToBytes(425), w_only.weight_cap_bytes);
    try t.expectEqual(SsdBudgetOrigin.flag, w_only.weight_origin);
    try t.expect(!w_only.weight_from_legacy_ssd);

    // 3. W only (legacy --ssd-budget-gb)
    const w_legacy = try budget_mod.resolveBudgetDual(0, 0, 42 * GiB, 0, 0, 0, true);
    try t.expectEqual(BudgetMode.weights_only, w_legacy.mode);
    try t.expectEqual(@as(u32, 420), w_legacy.weight_cap_tenths);
    try t.expectEqual(42 * GiB, w_legacy.weight_cap_bytes);
    try t.expect(w_legacy.weight_from_legacy_ssd);

    // 4. M + W composed (CLI M + file W, and CLI W + file M)
    const m_plus_w = try budget_mod.resolveBudgetDual(530, 420, 0, 0, 0, 0, true);
    try t.expectEqual(BudgetMode.total_memory, m_plus_w.mode);
    try t.expectEqual(@as(u32, 530), m_plus_w.tenths);
    try t.expectEqual(@as(u32, 420), m_plus_w.weight_cap_tenths);
    try t.expectEqual(42 * GiB, m_plus_w.weight_cap_bytes);
    try t.expectEqual(SsdBudgetOrigin.flag, m_plus_w.origin);
    try t.expectEqual(SsdBudgetOrigin.flag, m_plus_w.weight_origin);
    try t.expect(!m_plus_w.weight_from_legacy_ssd);

    const mixed = try budget_mod.resolveBudgetDual(530, 0, 0, 0, 420, 0, true);
    try t.expectEqual(BudgetMode.total_memory, mixed.mode);
    try t.expectEqual(@as(u32, 530), mixed.tenths);
    try t.expectEqual(SsdBudgetOrigin.flag, mixed.origin);
    try t.expectEqual(@as(u32, 420), mixed.weight_cap_tenths);
    try t.expectEqual(SsdBudgetOrigin.model_settings, mixed.weight_origin);

    // CLI M + legacy file ssd_budget_gb
    const mixed_legacy = try budget_mod.resolveBudgetDual(530, 0, 0, 0, 0, 40, true);
    try t.expectEqual(BudgetMode.total_memory, mixed_legacy.mode);
    try t.expectEqual(@as(u32, 400), mixed_legacy.weight_cap_tenths);
    try t.expect(mixed_legacy.weight_from_legacy_ssd);

    // 5. W == M allowed; W > M rejected
    const eq = try budget_mod.resolveBudgetDual(500, 500, 0, 0, 0, 0, true);
    try t.expectEqual(@as(u32, 500), eq.weight_cap_tenths);
    try expectError(error.WeightBudgetExceedsMemoryBudget, budget_mod.resolveBudgetDual(400, 420, 0, 0, 0, 0, true));
    try expectError(error.WeightBudgetExceedsMemoryBudget, budget_mod.resolveBudgetDual(400, 0, 42 * GiB, 0, 0, 0, true));
    try expectError(error.WeightBudgetExceedsMemoryBudget, budget_mod.resolveBudgetDual(400, 0, 0, 0, 450, 0, true));

    // 6. Non-streaming ignores settings
    const non_stream = try budget_mod.resolveBudgetDual(0, 0, 0, 0, 420, 0, false);
    try t.expect(non_stream.setting_ignored);
    try t.expectEqual(@as(u64, 0), non_stream.bytes);

    // 7. resolveBudgetCheckedDual: conflict fires ONLY when CLI did not override the weight axis
    var cfg = ModelConfig{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 8,
        .num_experts = 64,
        .num_experts_per_tok = 4,
        .hidden_size = 2048,
        .moe_intermediate_size = 512,
    };
    try t.expect(cfg.supportsExpertStreaming());
    cfg.overrides.budget_settings_conflict = true;
    var rbuf: [640]u8 = undefined;
    var rlen: usize = 0;
    try expectError(error.ConflictingBudgetSettings, budget_mod.resolveBudgetCheckedDual(&cfg, 530, 0, 0, &rbuf, &rlen));
    try t.expectEqualStrings(budget_mod.budget_settings_conflict_msg, rbuf[0..rlen]);

    // CLI weight flag overrides duplicate settings conflict cleanly
    const over = try budget_mod.resolveBudgetCheckedDual(&cfg, 530, 420, 0, &rbuf, &rlen);
    try t.expectEqual(BudgetMode.total_memory, over.budget.mode);
    try t.expectEqual(@as(u32, 420), over.budget.weight_cap_tenths);

    // W > M writes both values into refusal buffer
    cfg.overrides.budget_settings_conflict = false;
    rlen = 0;
    try expectError(error.WeightBudgetExceedsMemoryBudget, budget_mod.resolveBudgetCheckedDual(&cfg, 400, 455, 0, &rbuf, &rlen));
    const msg = rbuf[0..rlen];
    try t.expect(std.mem.indexOf(u8, msg, "45.5") != null);
    try t.expect(std.mem.indexOf(u8, msg, "40") != null);
}

test "dual-budget solver: M+W preserves serving headroom, W < min_slots flags below_weight_budget, W >= w_res allows resident, M+W==M matches M only" {
    try test_note.needArchs(&.{"qwen4"});
    const t = testing;
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const pack = try syntheticQwenPack(io, t.allocator, true, true, 0);
    var cfg_cleanup = pack.streamed;
    defer cfg_cleanup.deinit(t.allocator);

    const m_53 = 53 * GiB;
    const w_42 = 42 * GiB;

    // 1. M + W (53 + 42) caps weights <= 42 GiB and keeps >= 11 GiB serving headroom
    const m_only = (try budget_mod.solveMemoryBudgetForPackWith(&pack, m_53, false, 0, false, .{})).fits;
    const capped = (try budget_mod.solveMemoryBudgetForPackWith(&pack, m_53, false, 0, false, .{ .max_weights_bytes = w_42 })).fits;
    try t.expect(capped.breakdown.weights_budget_bytes <= w_42);
    try t.expect(m_53 -| capped.breakdown.weights_budget_bytes >= 11 * GiB);
    try t.expect(capped.breakdown.slots_per_layer <= m_only.breakdown.slots_per_layer);

    // 2. M + W == M matches M only
    const same = (try budget_mod.solveMemoryBudgetForPackWith(&pack, m_53, false, 0, false, .{ .max_weights_bytes = m_53 })).fits;
    try t.expectEqual(m_only.breakdown.weights_budget_bytes, same.breakdown.weights_budget_bytes);
    try t.expectEqual(m_only.breakdown.slots_per_layer, same.breakdown.slots_per_layer);
    try t.expectEqual(m_only.breakdown.resident, same.breakdown.resident);

    // 3. W < min_slots returns below_weight_budget = true with actionable min_weight_tenths
    const tiny_w = 1 * GiB;
    const too_small = try budget_mod.solveMemoryBudgetForPackWith(&pack, m_53, false, 0, false, .{ .max_weights_bytes = tiny_w });
    try t.expect(too_small == .too_small);
    try t.expect(too_small.too_small.below_weight_budget);
    try t.expect(too_small.too_small.min_weight_tenths > 0);
    // memoryBudgetThatFitsWith returns 0 when weight cap is below streamed floor, and searches strictly below upper_tenths
    const readings_53: bills_machine.FitReadings = .{
        .ceiling = .{ .working_set = m_53, .total_ram = 128 * GiB },
        .free = m_53,
    };
    try t.expectEqual(@as(u32, 0), budget_mod.memoryBudgetThatFitsWith(530, &pack, false, 0, false, readings_53, .{ .max_weights_bytes = tiny_w }));
    const strictly_below = budget_mod.memoryBudgetThatFitsWith(530, &pack, false, 0, false, readings_53, .{ .max_weights_bytes = w_42, .machine_room_bytes = m_53 });
    try t.expect(strictly_below > 0 and strictly_below < 530);

    // Raising W to min_weight_tenths succeeds
    const min_w_bytes = memoryBudgetTenthsToBytes(too_small.too_small.min_weight_tenths);
    const fits_min = try budget_mod.solveMemoryBudgetForPackWith(&pack, m_53, false, 0, false, .{ .max_weights_bytes = min_w_bytes });
    try t.expect(fits_min == .fits);

    // 4. W >= w_resident allows resident when total fits in M
    const res_m = (try budget_mod.solveMemoryBudgetForPackWith(&pack, 120 * GiB, false, 0, false, .{})).fits;
    if (res_m.breakdown.resident) {
        const res_capped = (try budget_mod.solveMemoryBudgetForPackWith(&pack, 120 * GiB, false, 0, false, .{ .max_weights_bytes = res_m.breakdown.weights_budget_bytes })).fits;
        try t.expect(res_capped.breakdown.resident);
        // One byte below w_resident forces streaming even though M = 120 GiB
        const forced_stream = (try budget_mod.solveMemoryBudgetForPackWith(&pack, 120 * GiB, false, 0, false, .{ .max_weights_bytes = res_m.breakdown.weights_budget_bytes - 1 })).fits;
        try t.expect(!forced_stream.breakdown.resident);
    }

    // 5. Breakdown line & origin line display both caps cleanly
    const dual_choice = try budget_mod.resolveBudgetDual(530, 420, 0, 0, 0, 0, true);
    var lbuf: [512]u8 = undefined;
    const orig_line = budgetOriginLine(&lbuf, dual_choice, false);
    try t.expect(std.mem.indexOf(u8, orig_line, "53 GiB") != null);
    try t.expect(std.mem.indexOf(u8, orig_line, "42 GiB") != null);
    const brk_line = budget_mod.memoryBudgetBreakdownLineDual(&lbuf, dual_choice, capped.plan, capped.breakdown);
    try t.expect(std.mem.indexOf(u8, brk_line, "(cap 42 GiB)") != null);
    try t.expect(std.mem.indexOf(u8, brk_line, "<= 53 GiB") != null);

    // 6. resolveStreamedColdLoadGateWith applies dual weight cap
    const gate_dual = try budget_mod.resolveStreamedColdLoadGateWith(&pack, dual_choice, false, false, false, null);
    try t.expectEqual(capped.breakdown.total_need_bytes, gate_dual.gate_bytes);
}

test "off-ledger streamed arch: effectiveCeilingForConfig caps ceiling and streamedOffLedgerArenaChunk stays monotonic across 48 -> 53 GiB" {
    try test_note.needArchs(&.{"qwen4"});
    const t = testing;
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    var pack = try syntheticQwenPack(io, t.allocator, false, true, 0);
    defer pack.streamed.deinit(t.allocator);
    pack.streamed.pinned_context = 65_536;
    // Scale experts so the pack stays streamed throughout the 48.0 -> 53.0 GiB sweep (no streamed->resident cliff).
    pack.per_expert = 2_400_000;
    pack.streamed.expert_shape.all_bytes = @as(u64, pack.streamed.expertLayerCount()) * @as(u64, pack.streamed.keptExperts()) * pack.per_expert;

    try t.expect(!bills_ledger.ledgerArch(&pack.streamed));

    // effectiveCeilingForConfig caps machine ceiling when expert_memory_budget_tenths > 0
    var c = pack.streamed;
    c.expert_memory_budget_tenths = 0;
    try t.expectEqual(96 * GiB, bills_mlx.effectiveCeilingForConfig(&c, 96 * GiB));
    c.expert_memory_budget_tenths = 530;
    try t.expectEqual(53 * GiB, bills_mlx.effectiveCeilingForConfig(&c, 96 * GiB));
    try t.expectEqual(48 * GiB, bills_mlx.effectiveCeilingForConfig(&c, 48 * GiB));

    // Sweep 48.0 -> 53.0 GiB in 0.5 GiB steps: reserved_chunk never decreases
    var prev_chunk: u32 = 0;
    var tenths: u32 = 480;
    while (tenths <= 530) : (tenths += 5) {
        const res = try budget_mod.solveMemoryBudgetForPackWith(&pack, memoryBudgetTenthsToBytes(tenths), false, 0, false, .{});
        if (res != .fits) continue;
        const ev = res.fits;
        try t.expect(!ev.breakdown.resident);
        if (ev.breakdown.reserved_chunk < prev_chunk) {
            std.debug.print("OFF-LEDGER NON-MONOTONIC B={d}.{d}G chunk={d} < prev={d} slots={d} cache={d}MB\n", .{
                tenths / 10, tenths % 10, ev.breakdown.reserved_chunk, prev_chunk, ev.breakdown.slots_per_layer, ev.breakdown.cache_bytes >> 20,
            });
        }
        try t.expect(ev.breakdown.reserved_chunk >= prev_chunk);
        prev_chunk = ev.breakdown.reserved_chunk;
    }
    try t.expect(prev_chunk > 0);
}

test "streamedLedgerArenaChunk ascending walk prevents cumulative-delta cliff sawtooth" {
    try test_note.needArchs(&.{"qwen4"});
    const t = testing;
    const GiB: u64 = 1 << 30;
    const io = std.Io.Threaded.global_single_threaded.io();
    const pack = try syntheticQwenPack(io, t.allocator, true, true, 0);
    var cfg = pack.streamed;
    defer cfg.deinit(t.allocator);

    const saved_min = settings_resolve.launch.prefill_chunk_min;
    const saved_max = settings_resolve.launch.prefill_chunk_max;
    defer {
        settings_resolve.launch.prefill_chunk_min = saved_min;
        settings_resolve.launch.prefill_chunk_max = saved_max;
    }
    settings_resolve.launch.prefill_chunk_min = null;
    settings_resolve.launch.prefill_chunk_max = 8192;

    cfg.expert_streaming = true;
    cfg.expert_resident = false;
    cfg.expert_borrow_bytes = 0;
    cfg.expert_cache_slots = 40;

    // Monotonicity sweep across cache sizes from 2 GiB to 64 GiB with fixed slot count
    // (simulating shrinking weights / growing cache headroom at constant per-slot bytes).
    var prev_chunk: u32 = 0;
    var cache_gb: u64 = 2;
    while (cache_gb <= 64) : (cache_gb += 1) {
        cfg.expert_cache_bytes = cache_gb * GiB;
        const ch = bills_mlx.streamedLedgerArenaChunk(&cfg);
        try t.expect(ch >= prev_chunk);
        prev_chunk = ch;
    }
}

test "resolveBudgetDual preserves sub-GiB/exact cli_ssd_bytes and standalone fractional weight-budget-gb origin formatting" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;

    // Sub-GiB floor (e.g. kld --layer-major capture floor): bytes preserved verbatim, mode == .weights_only
    const sub_gib: u64 = 512 * MiB;
    const c_sub = try budget_mod.resolveBudgetDual(0, 0, sub_gib, 0, 0, 0, true);
    try t.expectEqual(budget_mod.BudgetMode.weights_only, c_sub.mode);
    try t.expectEqual(sub_gib, c_sub.bytes);
    try t.expectEqual(sub_gib, c_sub.weight_cap_bytes);
    try t.expectEqual(budget_mod.bytesToMemoryBudgetTenthsCeil(sub_gib), c_sub.weight_cap_tenths);
    try t.expect(c_sub.weight_from_legacy_ssd);

    // Non-whole-GiB exact bytes (e.g. 4.37 GiB capture floor) preserved verbatim without >> 30 truncation
    const exact_floor: u64 = 4 * GiB + 370 * MiB;
    const c_exact = try budget_mod.resolveBudgetDual(0, 0, exact_floor, 0, 0, 0, true);
    try t.expectEqual(budget_mod.BudgetMode.weights_only, c_exact.mode);
    try t.expectEqual(exact_floor, c_exact.bytes);
    try t.expectEqual(exact_floor, c_exact.weight_cap_bytes);

    // Exact byte comparison for W > M (4.37 GiB > 4.0 GiB rejected; 4.37 GiB <= 4.5 GiB accepted)
    try expectError(error.WeightBudgetExceedsMemoryBudget, budget_mod.resolveBudgetDual(40, 0, exact_floor, 0, 0, 0, true));
    const c_combo = try budget_mod.resolveBudgetDual(45, 0, exact_floor, 0, 0, 0, true);
    try t.expectEqual(budget_mod.BudgetMode.total_memory, c_combo.mode);
    try t.expectEqual(exact_floor, c_combo.weight_cap_bytes);

    // Standalone fractional --weight-budget-gb 42.5 formats with 1 decimal and --weight-budget-gb label
    const c_frac = try budget_mod.resolveBudgetDual(0, 425, 0, 0, 0, 0, true);
    var lbuf: [160]u8 = undefined;
    try t.expectEqualStrings("[expert-stream] weight budget 42.5 GiB (--weight-budget-gb)", budgetOriginLine(&lbuf, c_frac, false));
    try t.expect(!c_frac.weight_from_legacy_ssd);

    // Dual budget where weight_origin == .model_settings prints (model-settings.json)
    const c_dual_file = try budget_mod.resolveBudgetDual(530, 0, 0, 0, 405, 0, true);
    try t.expectEqualStrings(
        "[expert-stream] memory budget 53 GiB (--memory-budget-gb), weight cap 40.5 GiB (model-settings.json)",
        budgetOriginLine(&lbuf, c_dual_file, false),
    );
    const c_dual_both_file = try budget_mod.resolveBudgetDual(0, 0, 0, 530, 405, 0, true);
    try t.expectEqualStrings(
        "[expert-stream] memory budget 53 GiB (model-settings.json), weight cap 40.5 GiB (model-settings.json)",
        budgetOriginLine(&lbuf, c_dual_both_file, false),
    );
}

test "P0-1: effectiveCeilingForConfig handles single off-ledger, co-resident off-ledger, static-ledger, and transferHeadroomNow" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    const gpu_mem = @import("../gpu_mem.zig");
    const status_mod = @import("../status.zig");
    const ledger_mod = @import("ledger.zig");
    const registry_mod = @import("../model_registry.zig");

    const saved_wired = bills_machine.wired_limit_mb_override.*;
    const saved_ceil = bills_machine.static_ceiling_override.*;
    const saved_active = gpu_mem.active_bytes_override;
    const saved_cache = gpu_mem.cache_bytes_override;
    const saved_engine_free = gpu_mem.engine_free_override;
    const saved_free = status_mod.available_mem_override;
    const saved_reg = bills_server_state.global_registry;
    defer {
        bills_machine.wired_limit_mb_override.* = saved_wired;
        bills_machine.static_ceiling_override.* = saved_ceil;
        gpu_mem.active_bytes_override = saved_active;
        gpu_mem.cache_bytes_override = saved_cache;
        gpu_mem.engine_free_override = saved_engine_free;
        status_mod.available_mem_override = saved_free;
        bills_server_state.global_registry = saved_reg;
    }

    bills_machine.wired_limit_mb_override.* = 0;
    bills_machine.static_ceiling_override.* = 120 * GiB;
    gpu_mem.cache_bytes_override = 0;
    gpu_mem.engine_free_override = 0;
    status_mod.available_mem_override = 120 * GiB;

    // (a) Single off-ledger model with M = 50 GiB, own = 38 GiB
    var off_cfg = ModelConfig{ .model_type = "qwen4_exp" };
    off_cfg.expert_memory_budget_tenths = 500;
    try t.expectEqual(50 * GiB, bills_policy.effectiveCeilingForConfig(&off_cfg, 120 * GiB));
    gpu_mem.active_bytes_override = 38 * GiB;
    try t.expectEqual(12 * GiB, bills_policy.headroomNow(&off_cfg, 0).live);

    // (b1) Co-resident off-ledger model (M = 50 GiB, own = 38 GiB) beside static-ledger sibling (budget = 35 GiB, seen = 20 GiB)
    var sib_ledger: ledger_mod.Ledger = .{};
    sib_ledger.setBudget(35 * GiB);
    sib_ledger.holdWhole(20 * GiB);
    defer sib_ledger.letGo();

    try t.expectEqual(35 * GiB, bills_policy.otherModelsPromised(&off_cfg));
    try t.expectEqual(85 * GiB, bills_policy.effectiveCeilingForConfig(&off_cfg, 120 * GiB));
    // Active GPU bytes = sibling seen (20 GiB) + own (38 GiB) = 58 GiB; promisedActive = 58 + unseen (15 GiB) = 73 GiB -> headroom = 85 - 73 = 12 GiB (NOT 0!)
    gpu_mem.active_bytes_override = 58 * GiB;
    try t.expectEqual(12 * GiB, bills_policy.headroomNow(&off_cfg, 0).live);

    // (b2) Co-resident off-ledger model beside another off-ledger sibling in ModelRegistry (35 GiB)
    const reg = try registry_mod.ModelRegistry.init(t.allocator, t.io, null, 4, 0, null);
    defer reg.deinit();
    bills_server_state.global_registry = reg;
    const sib_entry = try reg.registerStub("sib-off", "/tmp/sib-off", 35 * GiB);
    var sib_off_cfg = ModelConfig{ .model_type = "qwen4_exp" };
    sib_entry.config = &sib_off_cfg;
    defer sib_entry.config = null;
    const own_entry = try reg.registerStub("own-off", "/tmp/own-off", 38 * GiB);
    own_entry.config = &off_cfg;
    defer own_entry.config = null;

    // Release static-ledger sibling so only off-ledger sibling is present
    sib_ledger.letGo();
    reg.mutex.lockUncancelable(t.io);
    reg.markReadyLocked(sib_entry, 35 * GiB);
    reg.mutex.unlock(t.io);
    // While own is loading (before markReadyLocked), otherModelsPromised == 35 GiB
    try t.expectEqual(35 * GiB, bills_policy.otherModelsPromised(&off_cfg));
    try t.expectEqual(85 * GiB, bills_policy.effectiveCeilingForConfig(&off_cfg, 120 * GiB));
    // After own is marked ready (38 GiB), otherModelsPromised is STILL 35 GiB (not 73 GiB)
    reg.mutex.lockUncancelable(t.io);
    reg.markReadyLocked(own_entry, 38 * GiB);
    reg.mutex.unlock(t.io);
    try t.expectEqual(35 * GiB, bills_policy.otherModelsPromised(&off_cfg));
    try t.expectEqual(85 * GiB, bills_policy.effectiveCeilingForConfig(&off_cfg, 120 * GiB));
    gpu_mem.active_bytes_override = 73 * GiB;
    try t.expectEqual(12 * GiB, bills_policy.headroomNow(&off_cfg, 0).live);
    // When own allocates 10 GiB of KV cache (active = 83 GiB), headroom drops to 2 GiB (still capped at M = 50 GiB)
    gpu_mem.active_bytes_override = 83 * GiB;
    try t.expectEqual(2 * GiB, bills_policy.headroomNow(&off_cfg, 0).live);

    // (c) Static-ledger model with M = 53 GiB: effectiveCeilingForConfig returns machine_ceiling untouched
    var led: ledger_mod.Ledger = .{};
    led.setBudget(53 * GiB);
    led.holdWhole(40 * GiB);
    defer led.letGo();
    var led_cfg = ModelConfig{ .model_type = "qwen4_exp" };
    led_cfg.static_ledger = &led;
    led_cfg.expert_memory_budget_tenths = 530;
    try t.expectEqual(120 * GiB, bills_policy.effectiveCeilingForConfig(&led_cfg, 120 * GiB));

    // (d) transferHeadroomNow is NOT zeroed by M (uses global machine_ceiling, not M)
    bills_machine.static_ceiling_override.* = 112 * GiB;
    gpu_mem.active_bytes_override = 80 * GiB;
    // promisedActive(80 GiB, null) = 80 GiB + led.unseen (13 GiB) = 93 GiB; global headroom = 112 - 93 = 19 GiB (NOT 0!)
    try t.expectEqual(19 * GiB, bills_policy.transferHeadroomNow(&led_cfg, 0).live);
    try t.expectEqual(19 * GiB, bills_policy.transferHeadroomNow(&off_cfg, 0).live);
}

test "P2-3: loadMemoryRefusalText mentions lowering weight budget when dual-budget fits_tenths < weight_cap_tenths" {
    const t = testing;
    const GiB: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const text = bills_refusal.loadMemoryRefusalText(&buf, .{
        .needed = 60 * GiB,
        .avail = .{ .bytes = 46 * GiB, .free = 46 * GiB, .gpu = 96 * GiB },
        .wired_beside = 0,
        .knob = .{ .memory_budget = .{
            .tenths = 600,
            .fits_tenths = 450,
            .from_flag = true,
            .weight_cap_tenths = 500,
            .weight_from_flag = true,
        } },
    });
    try t.expect(std.mem.indexOf(u8, text, "--memory-budget-gb 45") != null);
    try t.expect(std.mem.indexOf(u8, text, "--weight-budget-gb to 45 or less (it is 50)") != null);
}

test "ModelConfig: billing helpers saturate cleanly without trapping on extreme config dimensions" {
    var cfg = ModelConfig{
        .num_hidden_layers = 8,
        .full_attention_interval = 2,
        .indexer_budget = 1,
        .indexer_n_heads = 2_147_483_648,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .linear_num_value_heads = 32,
        .linear_value_head_dim = 1 << 29,
        .linear_key_head_dim = 1 << 29,
        .num_key_value_heads = 1 << 30,
        .head_dim = 1 << 30,
    };
    try testing.expectEqual(@as(u64, 512), cfg.qsaScoreBankBytesPerToken());
    try testing.expectEqual(std.math.maxInt(u64), cfg.ssmCheckpointBytes());
    try testing.expectEqual(std.math.maxInt(u64), cfg.kvBytesPerToken());

    cfg.mla_kv_lora_rank = 1;
    cfg.num_attention_heads = 1;
    cfg.mla_qk_nope_head_dim = std.math.maxInt(u32);
    cfg.mla_qk_rope_head_dim = 1;
    cfg.mla_v_head_dim = 0;
    try testing.expectEqual(@as(u64, 1) << 35, cfg.kvBytesPerToken());

    cfg.indexer_n_heads = 1;
    cfg.indexer_head_dim = std.math.maxInt(u32);
    cfg.num_hidden_layers = std.math.maxInt(u32);
    try testing.expectEqual(@as(u64, 9_223_372_030_412_324_865), cfg.qsaScoreBankBytesPerToken());
}
