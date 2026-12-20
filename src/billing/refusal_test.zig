// Unit tests for src/billing/refusal.zig.
const std = @import("std");
const model_mod = @import("../model.zig");
const bills_machine = @import("machine.zig");
const refusal = @import("refusal.zig");
const testing = std.testing;
const BudgetFloor = refusal.BudgetFloor;
const FloorPlanner = refusal.FloorPlanner;
const LoadMemoryRefusal = refusal.LoadMemoryRefusal;
const Mem = refusal.Mem;
const MemUnit = refusal.MemUnit;
const MemoryBudgetFloor = refusal.MemoryBudgetFloor;
const loadMemoryRefusalText = refusal.loadMemoryRefusalText;
const memoryBudgetBelowText = refusal.memoryBudgetBelowText;
const preflightLine = refusal.preflightLine;
const residentBudgetRefusalText = refusal.residentBudgetRefusalText;
const smallestBudgetGb = refusal.smallestBudgetGb;
const ssdBudgetBelowText = refusal.ssdBudgetBelowText;
const sushiAvailableLine = refusal.sushiAvailableLine;
const userWireWarning = refusal.userWireWarning;

test "the user-wire warning fires when the wired bytes pass the lower macOS limit" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    // M5 Max 128 GB: `vm.global_user_wire_limit` defaults to memsize less 20.62 GB.
    const ram: u64 = 137_438_953_472;
    const default_limit: u64 = 116_820_000_000;
    // A streamed DeepSeek load's owned bytes are its ssd budget less the 1 GiB MLX pool.
    const owned = struct {
        fn at(budget_gib: u64) u64 {
            return (budget_gib - 1) * (1 << 30);
        }
    }.at;
    var buf: [384]u8 = undefined;
    try t.expect(userWireWarning(&buf, owned(108), .{ default_limit, default_limit }, 125_000 << 20, ram) == null);
    for ([_]u64{ 111, 114 }) |b| {
        const line = userWireWarning(&buf, owned(b), .{ default_limit, default_limit }, 125_000 << 20, ram) orelse return error.TestExpectedWarning;
        try t.expect(std.mem.indexOf(u8, line, "vm.global_user_wire_limit is 108.7 GB") != null);
        // The declared GPU limit covers the load: the user-wire limits match it.
        try t.expect(std.mem.indexOf(u8, line, "sudo sysctl iogpu.wired_limit_mb=125000 vm.global_user_wire_limit=131072000000 vm.user_wire_limit=131072000000") != null);
    }
    const line = userWireWarning(&buf, owned(111), .{ default_limit, default_limit }, 0, ram).?;
    try t.expect(std.mem.indexOf(u8, line, "wires 111.0 GB") != null);
    try t.expect(std.mem.indexOf(u8, line, "iogpu.wired_limit_mb=113700 vm.global_user_wire_limit=119223091200 ") != null);
    try t.expect(userWireWarning(&buf, owned(114), .{ 125_000_000_000, 125_000_000_000 }, 125_000 << 20, ram) == null);
    // The per-process limit binds when it is the lower one; unreadable limits never warn.
    try t.expect(std.mem.indexOf(u8, userWireWarning(&buf, owned(111), .{ 125_000_000_000, default_limit }, 0, ram).?, "vm.user_wire_limit is") != null);
    try t.expect(userWireWarning(&buf, owned(114), .{ 0, 0 }, 0, ram) == null);
    // A 96 GB Mac: the default limit is 15% under memsize; the suggestion stays 12 GB under RAM.
    const ram96: u64 = 103_079_215_104;
    const limit96: u64 = 87_600_000_000;
    try t.expect(userWireWarning(&buf, 80 * GiB, .{ limit96, limit96 }, 0, ram96) == null);
    const l96 = userWireWarning(&buf, 83 * GiB, .{ limit96, limit96 }, 0, ram96).?;
    try t.expect(std.mem.indexOf(u8, l96, "iogpu.wired_limit_mb=86100 vm.global_user_wire_limit=90282393600 ") != null);
    // Past what the Mac may wire, raising the limit cannot help: the line says so.
    const none = userWireWarning(&buf, 95 * GiB, .{ limit96, limit96 }, 0, ram96).?;
    try t.expect(std.mem.indexOf(u8, none, "sudo") == null);
    try t.expect(std.mem.indexOf(u8, none, "--memory-budget-gb") != null);
}

test "bill pin: the wire-limit sentences" {
    const gib: u64 = 1 << 30;
    var buf: [384]u8 = undefined;
    var cmd: [192]u8 = undefined;
    try std.testing.expectEqualStrings("sudo sysctl iogpu.wired_limit_mb=120000 vm.global_user_wire_limit=125829120000 vm.user_wire_limit=125829120000", bills_machine.wireLimitsCommand(&cmd, 120_000));
    const cannot = userWireWarning(&buf, 117 * gib, .{ 116 * gib, 116 * gib }, 0, 128 * gib).?;
    try std.testing.expectEqualStrings("[mem] warning: this load wires 118.0 GB but vm.global_user_wire_limit is 116.0 GB: prefill will run slower. This Mac cannot wire that much: use a lower --memory-budget-gb", cannot);
    const raise = userWireWarning(&buf, 100 * gib, .{ 96 * gib, 96 * gib }, 0, 128 * gib).?;
    try std.testing.expectEqualStrings("[mem] warning: this load wires 101.0 GB but vm.global_user_wire_limit is 96.0 GB: prefill will run slower. Raise it: sudo sysctl iogpu.wired_limit_mb=103500 vm.global_user_wire_limit=108527616000 vm.user_wire_limit=108527616000 (resets at reboot)", raise);
    try std.testing.expect(userWireWarning(&buf, 10 * gib, .{ 116 * gib, 116 * gib }, 0, 128 * gib) == null);
}

test "a refused load's message names the bound in words, the shortfall and the bound's first action" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const has = struct {
        fn f(text: []const u8, part: []const u8) !void {
            errdefer std.debug.print("missing \"{s}\" in:\n{s}\n", .{ part, text });
            try testing.expect(std.mem.indexOf(u8, text, part) != null);
        }
    }.f;
    // Free RAM binds: 12 GB free under a 28 GB floor, a 20 GB load.
    const by_free = bills_machine.sushiAvailable(12 * gib, 0, 29 * gib, 0, 28 * gib);
    try testing.expectEqual(bills_machine.SushiAvailable.Bound.free_ram, by_free.bound());
    const free_text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_free, .wired_limit_mb = 29696, .wired_beside = 1 * gib, .total_ram = 32 * gib, .knob = .{ .ctx_size = .{ .requested = 262144, .fits = 65536 } } });
    try has(free_text, "Not enough memory to load this model.\n");
    try has(free_text, "only 12.0 GB of RAM is free right now (other apps and the system hold the rest); your GPU memory limit would allow 28.0 GB");
    try has(free_text, "Free about 8.0 GB more.");
    try has(free_text, "To load it:\n- Quit other apps or unload another model to free about 8.0 GB, then retry");
    try has(free_text, "- Lower Context length in this model's settings (--ctx-size) to 65536 or less (it is 262144).");
    try testing.expect(std.mem.endsWith(u8, free_text, "the load can then fail later or stall the Mac."));
    // The declared limit binds: its floor less 10 GB loaded leaves 18 GB; the raise holds the load, the loaded and the margin.
    const by_floor = bills_machine.sushiAvailable(40 * gib, 0, 29 * gib, 10 * gib, 28 * gib);
    try testing.expectEqual(bills_machine.SushiAvailable.Bound.wired_limit, by_floor.bound());
    const floor_text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_floor, .wired_limit_mb = 29696, .wired_beside = 11 * gib, .total_ram = 64 * gib, .knob = .{ .ssd_budget = .{ .gb = 18, .fits_gb = 15 } } });
    try has(floor_text, "the GPU memory limit (iogpu.wired_limit_mb = 29696 MB) leaves 18.0 GB beside what is already loaded: about 2.0 GB short.");
    // The command the Settings page builds (`#wiredCmd`): the GPU limit and both user wire limits, from one rule.
    try has(floor_text, "To load it:\n- Raise the GPU memory limit in Terminal: sudo sysctl iogpu.wired_limit_mb=31800 vm.global_user_wire_limit=33344716800 vm.user_wire_limit=33344716800 (it resets at reboot), then restart sushi: the limit is read when sushi starts.");
    try has(floor_text, "- Lower Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to 15 (it is 18)");
    // A limit this Mac cannot wire is not offered.
    const no_raise = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_floor, .wired_limit_mb = 29696, .wired_beside = 11 * gib, .total_ram = 32 * gib });
    try has(no_raise, "This Mac cannot give the GPU enough memory for it");
    try testing.expect(std.mem.indexOf(u8, no_raise, "sudo sysctl") == null);
    // The shortfall rounds up to a tenth of a GB.
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib + 1, .avail = by_free, .wired_beside = 0 }), "Free about 8.1 GB more.");
    // The preflight line names the bound in words.
    try testing.expectEqualStrings("bound by free RAM, 12.0 GB; the GPU memory limit allows 28.0 GB", sushiAvailableLine(&buf, by_free, 29696));
    try testing.expectEqualStrings("bound by the GPU memory limit (iogpu.wired_limit_mb = 29696 MB): 18.0 GB beside what is already loaded; 40.0 GB of RAM free", sushiAvailableLine(&buf, by_floor, 29696));
}

test "a load refused by free RAM with the GPU limit short too names both actions, and doing both loads it" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // 64 GB Mac at macOS's default limit (a 48 GB working set), an 11 GB model loaded, 12 GB of RAM free; a 40 GB load.
    const before = bills_machine.sushiAvailable(12 * gib, 0, 48 * gib, 11 * gib, null);
    const r = LoadMemoryRefusal{ .needed = 40 * gib, .avail = before, .wired_beside = 12 * gib, .total_ram = 64 * gib };
    const text = loadMemoryRefusalText(&buf, r);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expectEqual(bills_machine.SushiAvailable.Bound.free_ram, before.bound());
    try testing.expect(std.mem.indexOf(u8, text, "your GPU memory limit allows only 37.0 GB, about 3.0 GB short as well. Free about 28.0 GB more.") != null);
    try testing.expect(std.mem.indexOf(u8, text, "- Quit other apps or unload another model to free about 28.0 GB") != null);
    const mb = r.wiredLimitThatFits().?;
    var cmd: [192]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, text, bills_machine.wireLimitsCommand(&cmd, mb)) != null);
    // Freeing what it names and raising the limit to what it names admits the load.
    const after = bills_machine.sushiAvailable(12 * gib + 28 * gib, 0, mb << 20, 11 * gib, null);
    try testing.expect(!bills_machine.memInsufficientForLoad(30 * gib, after.bytes, 40 * gib));
}

test "a GPU-limit refusal says to restart sushi after the sysctl, as Settings does: the limit is read once per process" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const by_floor = bills_machine.sushiAvailable(40 * gib, 0, 29 * gib, 10 * gib, 28 * gib);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_floor, .wired_limit_mb = 29696, .wired_beside = 11 * gib, .total_ram = 64 * gib });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "sudo sysctl") != null);
    try testing.expect(std.mem.indexOf(u8, text, "then restart sushi") != null);
    try testing.expect(std.mem.indexOf(u8, text, "then retry.") == null);
}

test "a refusal's memory figures: need up, available down, the shortfall their printed difference, one unit" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var buf: [128]u8 = undefined;
    const u = MemUnit.of(2 * gib + gib / 4);
    try testing.expectEqual(MemUnit.gb, u);
    // 2.25 GiB needed, 0.08 GiB available: 2.3 GB, 0.0 GB, 2.3 GB short.
    try testing.expectEqualStrings("2.3 GB, 0.0 GB, 2.3 GB", try std.fmt.bufPrint(&buf, "{f}, {f}, {f}", .{ Mem.need(2 * gib + gib / 4, u), Mem.have(gib / 12, u), Mem.short(2 * gib + gib / 4, gib / 12, u) }));
    // One byte apart never prints equal.
    try testing.expectEqualStrings("5.1 GB > 5.0 GB", try std.fmt.bufPrint(&buf, "{f} > {f}", .{ Mem.need(5 * gib + 1, .gb), Mem.have(5 * gib + 1 - 1, .gb) }));
    try testing.expectEqualStrings("1.0 GB", try std.fmt.bufPrint(&buf, "{f}", .{Mem.need(gib, .gb)}));
    // Under 1 GB the text counts whole MB, so a 20 MB gap does not read as 0.3 GB against 0.2 GB.
    const small = MemUnit.of(297 * mib);
    try testing.expectEqual(MemUnit.mb, small);
    try testing.expectEqualStrings("298 MB, 276 MB, 22 MB", try std.fmt.bufPrint(&buf, "{f}, {f}, {f}", .{ Mem.need(297 * mib + 1, small), Mem.have(277 * mib - 1, small), Mem.short(297 * mib + 1, 277 * mib - 1, small) }));
    try testing.expectEqualStrings("0 MB", try std.fmt.bufPrint(&buf, "{f}", .{Mem.short(10 * mib, 20 * mib, small)}));
}

test "a load refused a byte short never shows its need equal to what is free, and its shortfall adds up" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const by_free = bills_machine.sushiAvailable(20 * gib, 0, 60 * gib, 0, null);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib + 1, .avail = by_free, .wired_beside = 0 });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "It needs 20.1 GB, and only 20.0 GB of RAM is free right now") != null);
    try testing.expect(std.mem.indexOf(u8, text, "Free about 0.1 GB more.") != null);
}

test "an ssd budget below what a streamed pack holds is refused naming the smallest budget that plans, and what it holds" {
    const gib: u64 = 1 << 30;
    // The planner plans from 21 GiB; what it holds beside its cache is 19.5 GiB.
    const Planner = struct {
        fn heldAt(budget: u64) ?u64 {
            return if (budget >= 21 * gib) 19 * gib + gib / 2 else null;
        }
        fn never(_: u64) ?u64 {
            return null;
        }
    };
    const planner = FloorPlanner.fromStateless(Planner.heldAt);
    var buf: [1024]u8 = undefined;
    const text = ssdBudgetBelowText(&buf, 12, smallestBudgetGb(12, planner), .setting, false);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) is 12, and this pack holds 19.5 GB beside its expert cache") != null);
    try testing.expect(std.mem.indexOf(u8, text, "Set it to 21 or more.") != null);
    // A RAM default the GPU memory limit left no room for names the setting unset, never a value the user chose.
    const unset = ssdBudgetBelowText(&buf, 0, smallestBudgetGb(0, planner), .ram_default, true);
    try testing.expect(std.mem.indexOf(u8, unset, "(--ssd-budget-gb) is unset; the GPU memory limit leaves room for a default of 0, and this pack holds 19.5 GB") != null);
    try testing.expect(std.mem.indexOf(u8, unset, "set it to 21 or more, or use a smaller pack.") != null);
    try testing.expectEqual(@as(?BudgetFloor, null), smallestBudgetGb(12, FloorPlanner.fromStateless(Planner.never)));
}

test "a load refusal names the setting it asks to lower by its Settings label and flag, and the flag alone when the flag set it" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const avail = bills_machine.sushiAvailable(12 * gib, 0, 29 * gib, 0, 28 * gib);
    const has = struct {
        fn f(text: []const u8, part: []const u8) !void {
            errdefer std.debug.print("missing \"{s}\" in:\n{s}\n", .{ part, text });
            try testing.expect(std.mem.indexOf(u8, text, part) != null);
        }
    }.f;
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ctx_size = .{ .requested = 262144, .fits = 65536 } } }), "- Lower Context length in this model's settings (--ctx-size) to 65536 or less (it is 262144).");
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ctx_size = .{ .requested = 262144, .fits = 65536, .from_flag = true } } }), "- Restart sushi with --ctx-size 65536 or less (it is 262144; the flag outranks Context length in Settings).");
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ssd_budget = .{ .gb = 18, .fits_gb = 15 } } }), "- Lower Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to 15 (it is 18)");
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ssd_budget = .{ .gb = 18, .fits_gb = 15, .from_flag = true } } }), "- Restart sushi with --ssd-budget-gb 15 (it is 18; the flag outranks Memory for SSD streaming (GiB) in Settings)");
}

test "a load this Mac can never give the GPU enough memory for offers no free-RAM action, which cannot help" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // M1's 32 GB gate: 47.2 GB needed, 20.1 GB of RAM free, the GPU limit allows 26.3 GB.
    const avail = bills_machine.sushiAvailable(20 * gib + gib / 10, 0, 26 * gib + gib * 3 / 10, 0, null);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 47 * gib + gib / 5, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
    try testing.expect(std.mem.indexOf(u8, text, "Quit other apps or unload another model to free about") == null);
    try testing.expect(std.mem.indexOf(u8, text, "Free about") == null);
}

test "a resident load of a pack that can stream names the ssd budget that fits" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const avail = bills_machine.sushiAvailable(20 * gib, 0, 26 * gib, 0, null);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib, .stream_fits_gb = 17 });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "- Stream its experts from the SSD: set Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to 17 or less") != null);
}

test "the resident-model budget refusal gives its figures in one unit and its actions" {
    const gib: u64 = 1 << 30;
    var buf: [768]u8 = undefined;
    const text = residentBudgetRefusalText(&buf, 20 * gib + 1, 48 * gib, 40 * gib, 2);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "it needs 20.1 GB, and the resident-model budget (--max-resident-mem, 48.0 GB) has 8.0 GB left beside the 2 loaded model(s), each in use.\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "\n- Unload a model on the Models page") != null);
}

test "a streamed load's preflight line names its expert cache as its own term" {
    const gib: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    cfg.expert_cache_bytes = 12 * gib + gib / 5;
    var buf: [256]u8 = undefined;
    const line = preflightLine(&buf, &cfg, 5 * gib, 20 * gib, "bound by free RAM, 30.0 GB");
    errdefer std.debug.print("{s}\n", .{line});
    try testing.expectEqualStrings("weights 5.0 GB, expert cache 12.2 GB, warmup and context 2.8 GB: needs 20.0 GB (bound by free RAM, 30.0 GB)", line);
    var resident = cfg;
    resident.expert_streaming = false;
    try testing.expectEqualStrings("weights 5.0 GB, warmup and context 15.0 GB: needs 20.0 GB (bound by free RAM, 30.0 GB)", preflightLine(&buf, &resident, 5 * gib, 20 * gib, "bound by free RAM, 30.0 GB"));
}

test "a refusal under a limit declared past the RAM names the cap, so the limit it states is what it leaves plus what stays unplanned" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // A 32 GB Mac at iogpu.wired_limit_mb 40000: the limit binds at the RAM, its floor 31 GiB under the 1 GiB margin.
    const text = loadMemoryRefusalText(&buf, .{ .needed = 40 * gib, .avail = .{ .bytes = 31 * gib, .free = null, .declared = 31 * gib }, .wired_limit_mb = 40000, .wired_beside = gib, .total_ram = 32 * gib, .check = .budget });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "(iogpu.wired_limit_mb = 40000 MB, capped at the 32.0 GB of RAM) leaves 31.0 GB once 1.0 GB stays unplanned under it") != null);
}

test "a load refusal that points to the options below lists one" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // Past what this Mac can ever wire: each check, with and without a smaller pack and a budget that fits.
    for ([_]LoadMemoryRefusal.Check{ .preflight, .fit, .budget }) |check| for ([_]LoadMemoryRefusal.SmallerPack{ .none, .exists, .unknown }) |smaller| for ([_]u64{ 0, 7 }) |fits| {
        const avail: bills_machine.SushiAvailable = .{ .bytes = 20 * gib, .free = if (check == .budget) null else 24 * gib, .gpu = 20 * gib };
        const text = loadMemoryRefusalText(&buf, .{ .needed = 40 * gib, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib, .check = check, .smaller_pack = smaller, .knob = .{ .ssd_budget = .{ .gb = 30, .fits_gb = fits } } });
        errdefer std.debug.print("{s}\n", .{text});
        try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
        const at = std.mem.indexOf(u8, text, "the options below") orelse continue;
        try testing.expect(std.mem.indexOf(u8, text[at..], "\n- ") != null);
    };
}

test "a load refusal offers a smaller pack only when the build lists one, and names none when that is unknown" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const avail = bills_machine.sushiAvailable(20 * gib, 0, 26 * gib, 0, null);
    try testing.expect(std.mem.indexOf(u8, loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .smaller_pack = .none }), "smaller pack") == null);
    try testing.expect(std.mem.indexOf(u8, loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .smaller_pack = .exists }), "- Use a smaller pack of this model.\n") != null);
    // A pack the build does not list: the text never names an action the server has not checked.
    try testing.expect(std.mem.indexOf(u8, loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0 }), "smaller pack") == null);
    // Streaming, when it fits, is the first action.
    const streamed = loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib, .stream_fits_gb = 17 });
    try testing.expect(std.mem.indexOf(u8, streamed, "To load it:\n- Stream its experts from the SSD") != null);
}

test "memoryBudgetBelowText and LoadMemoryRefusal .memory_budget knob format exact tenths and breakdowns" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    var buf: [1024]u8 = undefined;
    const floor: MemoryBudgetFloor = .{
        .min_tenths = 423,
        .total_need_bytes = (@as(u64, 423) * gib) / 10,
        .weights_and_scratch_bytes = 35 * gib,
        .cache_floor_bytes = 2 * gib,
        .serving_bytes = 5 * gib,
    };
    const flag_msg = memoryBudgetBelowText(&buf, 385, floor, .flag, false);
    try t.expect(std.mem.indexOf(u8, flag_msg, "--memory-budget-gb 42.3 or more") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "is 38.5") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "weights and scratch") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "expert cache floor") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "serving/KV/arena") != null);

    const setting_msg = memoryBudgetBelowText(&buf, 380, floor, .setting, false);
    try t.expect(std.mem.indexOf(u8, setting_msg, "Set Memory budget (GiB) (--memory-budget-gb) to 42.3 or more.") != null);

    const avail: bills_machine.SushiAvailable = .{ .bytes = 40 * gib, .free = 40 * gib, .gpu = 64 * gib };
    const refusal_flag = loadMemoryRefusalText(&buf, .{
        .needed = 46 * gib,
        .avail = avail,
        .wired_beside = 0,
        .knob = .{ .memory_budget = .{ .tenths = 460, .fits_tenths = 395, .from_flag = true } },
    });
    try t.expect(std.mem.indexOf(u8, refusal_flag, "Restart sushi with --memory-budget-gb 39.5 (it is 46;") != null);

    const refusal_stream = loadMemoryRefusalText(&buf, .{
        .needed = 64 * gib,
        .avail = avail,
        .wired_beside = 0,
        .stream_fits_tenths = 395,
    });
    try t.expect(std.mem.indexOf(u8, refusal_stream, "Memory budget (GiB) in this model's settings (--memory-budget-gb) to 39.5 or less") != null);
}

test "weightBudgetBelowText formats flag, setting, and minimum streamed floor cleanly" {
    const t = std.testing;
    var buf: [512]u8 = undefined;
    const flag_msg = refusal.weightBudgetBelowText(&buf, 200, 285, .flag);
    try t.expect(std.mem.indexOf(u8, flag_msg, "--weight-budget-gb 20") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "28.5 GiB") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "Restart sushi with --weight-budget-gb 28.5 or more.") != null);

    const set_msg = refusal.weightBudgetBelowText(&buf, 205, 285, .setting);
    try t.expect(std.mem.indexOf(u8, set_msg, "weight_budget_gb (20.5 GiB)") != null);
    try t.expect(std.mem.indexOf(u8, set_msg, "Set weight_budget_gb to 28.5 or more.") != null);
}
