//! Host-only adaptive serving contracts.
const expectError = @import("test_expect.zig").expectError;
test {
    _ = @import("adaptive_config.zig");
}

test "RDMA storage marks belong to one queue even when the replacement starts at the same sequence" {
    const t = @import("std").testing;
    const storage = @import("tensor/storage.zig");
    var retained: storage.StoreFences = .{};
    retained.update().* = .{ .read_seq = .from(500), .write_seq = .from(499) };
    try t.expectEqual(storage.RdmaSeq.from(500), retained.get().last());
    storage.changeRdmaQueue();
    try t.expectEqual(storage.RdmaSeq.none, retained.get().last());
    retained.update().read_seq = .from(1);
    try t.expectEqual(storage.RdmaSeq.none, retained.get().write_seq);
    storage.changeRdmaQueue();
    retained.update().write_seq = .from(1);
    try t.expectEqual(storage.RdmaSeq.none, retained.get().read_seq);
    try t.expectEqual(storage.RdmaSeq.from(1), retained.get().last());
    comptime {
        @import("std").debug.assert(storage.PassSeq != storage.RdmaSeq);
    }
}

test "Sushi peer snapshot round trip preserves model, tokens and KV rows and rejects corruption" {
    const std = @import("std");
    const t = std.testing;
    const meta = @import("dsv41/dsv41_transfer_meta.zig");
    const transfer = @import("cache_transfer.zig");
    const kv = [_]u8{ 0xff, 0, 0x33, 0x57, 0x20 };
    const tokens = [_]u32{ 19, 0xf312 };
    const id: transfer.Identity = .{ .pack_identity = @splat(9), .settings_key = @splat(16) };
    const payload = try meta.encode(t.allocator, &kv, true, null);
    defer t.allocator.free(payload);
    const wire = try transfer.encode(t.allocator, id, &tokens, payload);
    defer t.allocator.free(wire);
    const imported = try transfer.decode(wire, id);
    try t.expectEqual(tokens.len * 4, imported.token_bytes.len);
    for (tokens, 0..) |token, i| try t.expectEqual(token, imported.token(i));
    const decoded = try meta.decode(imported.payload);
    try t.expectEqualSlices(u8, &kv, decoded.rows);
    try t.expect(decoded.has_tools);
    wire[wire.len - 33] ^= 1;
    try expectError(error.BadChecksum, transfer.decode(wire, id));
}

test "SH-06: guard registry OOM keeps the slab releasable exactly once" {
    const std = @import("std");
    const storage = @import("tensor/storage.zig");
    const trace = @import("timeline_trace.zig");
    const level = trace.memGuardLevel();
    trace.setMemGuardLevelForTest(1);
    defer trace.setMemGuardLevelForTest(level);
    defer trace.resetGuardFaultCountForTest();

    const release = struct {
        fn release(_: ?*anyopaque) callconv(.c) void {}
    }.release;
    var byte: [1]u8 = .{0};
    // Register distinct slabs with host allocation failing until one insert needs to grow the registry.
    const slabs = try std.testing.allocator.alloc(storage.MappedSlab, 1 << 15);
    defer std.testing.allocator.free(slabs);
    var n: usize = 0;
    storage.test_host_alloc.fail_alloc = true;
    while (n < slabs.len) {
        slabs[n] = .{ .buffer = .{ .raw = null }, .ptr = &byte, .len = 1, .payload = null, .release_fn = release };
        storage.registerGuardSlab(&slabs[n], @returnAddress());
        n += 1;
        if (slabs[n - 1].guard_reg_oom) break;
    }
    // The registry is now at its growth threshold, so a second insert also fails: two live OOM slabs.
    var second: storage.MappedSlab = .{ .buffer = .{ .raw = null }, .ptr = &byte, .len = 1, .payload = null, .release_fn = release };
    storage.registerGuardSlab(&second, @returnAddress());
    storage.test_host_alloc.fail_alloc = false;
    try std.testing.expect(slabs[n - 1].guard_reg_oom);
    try std.testing.expect(second.guard_reg_oom);
    const oom = &slabs[n - 1];
    try std.testing.expect(storage.checkGuardSlabLive(oom, @returnAddress()));
    try std.testing.expectEqual(storage.GuardSlabDetach.freed, storage.guardDetachMappedSlab(oom, null, @returnAddress()));
    try std.testing.expectEqual(@as(u64, 0), trace.guardFaultCount());
    // With `second` still OOM-live, the freed OOM slab must read as dead and its re-release as a double free.
    try std.testing.expect(!storage.checkGuardSlabLive(oom, @returnAddress()));
    try std.testing.expectEqual(storage.GuardSlabDetach.abort, storage.guardDetachMappedSlab(oom, null, @returnAddress()));
    try std.testing.expectEqual(@as(u64, 2), trace.guardFaultCount());
    try std.testing.expectEqual(storage.GuardSlabDetach.freed, storage.guardDetachMappedSlab(&second, null, @returnAddress()));
    trace.resetGuardFaultCountForTest();
    for (slabs[0 .. n - 1]) |*s| {
        try std.testing.expectEqual(storage.GuardSlabDetach.freed, storage.guardDetachMappedSlab(s, null, @returnAddress()));
    }
    // A registered slab released twice is still a double free.
    try std.testing.expectEqual(storage.GuardSlabDetach.abort, storage.guardDetachMappedSlab(&slabs[0], null, @returnAddress()));
    try std.testing.expect(trace.guardFaultCount() >= 1);
}

test "SH-07: Pool.room covers a page-sized pool request under deep guard" {
    const std = @import("std");
    const Pool = @import("tensor/pool.zig").Pool;
    const classes = @import("tensor/pool_class.zig");
    const trace = @import("timeline_trace.zig");
    const level = trace.memGuardLevel();
    trace.setMemGuardLevelForTest(2);
    defer trace.setMemGuardLevelForTest(level);

    var pool: Pool = .{ .pool_limit = 0 };
    pool.room(&.{classes.page_bytes});
    try std.testing.expectEqual(classes.poolBytes(classes.page_bytes + Pool.guard_redzone_bytes), pool.pool_limit.?);
}
