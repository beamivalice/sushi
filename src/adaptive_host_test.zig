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
