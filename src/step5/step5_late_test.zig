//! Step-5-Preview late-kernel verification on a Sushi Cooler load: verifies that after `Model.warmKernels`
//! and `cooler_warm.warmServed`, image encode + splice and joined decode ticks compile zero late Metal pipelines.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const contract = @import("../cooler_contract_test.zig");
const step5_config = @import("step5_config.zig");
const step5_contract = @import("step5_contract.zig");
const step5_vision = @import("step5_vision.zig");
const step5_plan = @import("step5_plan.zig");

const ResidentStep5 = struct {
    pub fn prepare(a: std.mem.Allocator, config: *model_mod.ModelConfig, dir: []const u8) !void {
        try step5_contract.prepare(a, config, dir);
        config.expert_resident = true;
        config.expert_cache_bytes = std.math.maxInt(u64) / 2;
    }
};

fn endSlot(sv: *contract.Served, slot: *contract.Served.scheduler.Slot) void {
    sv.sch.complete(slot);
    sv.sch.drainCleanupQueue();
}

fn submitPending(sv: *contract.Served, prompt: []const u32, n: u32) !*contract.Served.scheduler.Slot {
    const slot = try sv.sch.submit(.{
        .model = sv.entry,
        .prompt_ids = prompt,
        .sampling = .{ .temperature = 0.0 },
        .eos_token_ids = &.{},
        .max_tokens = n,
        .enable_mtp = false,
        .mtp = null,
    });
    _ = sv.sch.pending.orderedRemove(0);
    return slot;
}

test "step5 late: after a Cooler load's served warm, image encode + splice and joined ticks compile no kernel (STEP5_BF16_TINY)" {
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("STEP5_BF16_TINY") orelse return error.SkipZigTest);
    var cooler: contract.Load = undefined;
    try cooler.prepare(ResidentStep5, dir, true);
    cooler.vision = true;
    cooler.config.max_concurrent = @max(cooler.config.max_concurrent, 16);
    try cooler.load(dir);
    var tower = @import("../media_types.zig").VisionEncoder.init(a, cooler.config, &cooler.weights) catch |e| {
        cooler.discard();
        return e;
    };
    defer _ = cooler.close();
    defer tower.deinit();
    try cooler.serve();

    const late = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();

    // 1. Vision encode + splice at overview and crop grids.
    const v = step5_config.ofPtr(&cooler.config).?.vision_config.?;
    const base = v.baseGrid();
    const crop: u32 = if (base >= 52) 36 else if (base >= 4) base / 2 else base;
    const grids = [_]u32{ base, crop };
    const n_grids: usize = if (crop != base and crop > 0) 2 else 1;
    var first_grid: ?u32 = null;
    for (grids[0..n_grids]) |g| {
        const side: usize = @as(usize, g) * v.patch_size;
        const rows_n = step5_vision.Tower.rowsOf(g, g);
        const rows = blk: {
            const px_host = try a.alloc(f32, @as(usize, v.num_channels) * side * side);
            defer a.free(px_host);
            @memset(px_host, 0);
            const pv = pat: {
                const host = mlx.engine.enter(tower.s);
                defer host.end();
                break :pat try mlx.newData(px_host.ptr, &[_]c_int{ 1, @intCast(v.num_channels), @intCast(side), @intCast(side) }, .float32);
            };
            defer _ = mlx.mlx_array_free(pv);
            break :blk try tower.forwardPatches(pv, g, g);
        };
        defer _ = mlx.mlx_array_free(rows);
        const ids = try a.alloc(u32, rows_n + 6);
        defer a.free(ids);
        for (ids, 0..) |*t, i| t.* = if (i >= 3 and i < 3 + rows_n) cooler.config.image_token_id else @intCast((11 + 7 * i) % cooler.config.vocab_size);
        var ctx = cooler.xfm.defaultCtx();
        ctx.vision_embeddings = rows;
        var got = try contract.serialWith(&cooler, ids, 1, .{ .temperature = 0 }, .{ .ctx = ctx });
        got.deinit(a);
        if (first_grid == null and mlx.engine.latePipelines() != late) first_grid = g;
    }
    errdefer if (first_grid) |fg| std.debug.print("step5 late: from grid {d}x{d}, an image request compiled:\n{f}", .{ fg, fg, mlx.engine.late_names.snapshot() });

    // 2. Joined decode ticks across concurrent requests up to `max_joined_slots` (16 on NAX, 8 on SIMD).
    const rows = step5_plan.joinedRows(&cooler.config);
    if (rows >= 2) {
        const prompt_ids = try step5_contract.prompt(a, dir);
        defer a.free(prompt_ids);
        var sv: contract.Served = undefined;
        try sv.init(&cooler, dir);
        defer sv.deinit();
        const max_slots = @import("step5_forward.zig").max_joined_slots;
        const n_conc = @min(rows, max_slots);
        sv.sch.queue_cap = @intCast(n_conc);
        var slots: [max_slots]*contract.Served.scheduler.Slot = undefined;
        var made: usize = 0;
        defer for (0..made) |i| endSlot(&sv, slots[i]);
        for (0..n_conc) |i| {
            slots[i] = try submitPending(&sv, prompt_ids[i % 4 .. @min(prompt_ids.len, 12 + i % 4)], @intCast(2 + (i % 4)));
            made = i + 1;
            try contract.Served.scheduler.runPrefill(&sv.sch, slots[i]);
            try sv.sch.decoding.append(a, slots[i]);
        }
        var ticks: usize = 0;
        while (ticks < 4 * max_slots) : (ticks += 1) {
            var act: [max_slots]*contract.Served.scheduler.Slot = undefined;
            var k: usize = 0;
            for (slots[0..made]) |s| if (s.joinsTick()) {
                act[k] = s;
                k += 1;
            };
            if (k == 0) break;
            try contract.Served.scheduler.runDecodeTick(&sv.sch, act[0..k]);
            contract.Served.scheduler.cullDecoding(&sv.sch);
        }
        for (slots[0..made]) |s| try testing.expect(s.error_code == null);
    }

    errdefer std.debug.print("step5 late: late pipelines compiled:\n{f}", .{mlx.engine.late_names.snapshot()});
    try testing.expectEqual(late, mlx.engine.latePipelines());
}
