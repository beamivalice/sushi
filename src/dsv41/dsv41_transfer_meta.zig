//! Shape is implicit in the same-build model, its KV settings and token count.
const std = @import("std");
const ablation = @import("../ablation.zig");
const expectError = @import("../test_expect.zig").expectError;
const magic = "DS41KV01";
pub const size = magic.len + 1 + 8 + 4 + 8;

pub fn encode(a: std.mem.Allocator, rows: []const u8, tools: bool, active: ?ablation.Active) ![]u8 {
    const out = try a.alloc(u8, try std.math.add(usize, size, rows.len));
    @memcpy(out[0..8], magic);
    out[8] = @intFromBool(tools);
    std.mem.writeInt(u64, out[9..17], if (active) |v| v.hash else 0, .little);
    std.mem.writeInt(u32, out[17..21], if (active) |v| @bitCast(v.strength) else 0, .little);
    std.mem.writeInt(u64, out[21..29], rows.len, .little);
    @memcpy(out[size..], rows);
    return out;
}

pub const Descriptor = struct {
    rows: []const u8,
    has_tools: bool,
    hash: u64,
    strength: f32,

    pub fn active(d: Descriptor, reg: ?*const ablation.Registry, hidden: u32, config_sha: [32]u8) !?ablation.Active {
        if (d.strength == 0) return null;
        const profiles = reg orelse return error.IdentityMismatch;
        const hex = std.fmt.bytesToHex(config_sha, .lower);
        for (profiles.profiles, 0..) |p, i| {
            if (p.hash == d.hash and p.refused == null and p.direction.len == hidden and std.mem.eql(u8, &hex, &p.config_sha256)) return .{ .direction = p.direction, .strength = d.strength, .hash = p.hash, .profile_idx = @intCast(i) };
        }
        return error.IdentityMismatch;
    }
};

pub fn decode(b: []const u8) !Descriptor {
    if (b.len <= size or !std.mem.eql(u8, b[0..8], magic) or b[8] > 1 or std.mem.readInt(u64, b[21..29], .little) != b.len - size) return error.InvalidEnvelope;
    const hash = std.mem.readInt(u64, b[9..17], .little);
    const bits = std.mem.readInt(u32, b[17..21], .little);
    const strength: f32 = @bitCast(bits);
    if (!(strength >= 0 and strength <= 1) or (strength == 0 and (hash != 0 or bits != 0))) return error.InvalidEnvelope;
    return .{ .rows = b[size..], .has_tools = b[8] == 1, .hash = hash, .strength = strength };
}

test "DeepSeek snapshot round trip rejects corrupt lengths, flags and strengths" {
    const t = std.testing;
    const raw = try encode(t.allocator, "tensor rows", true, null);
    defer t.allocator.free(raw);
    const view = try decode(raw);
    try t.expectEqualStrings("tensor rows", view.rows);
    try t.expect(view.has_tools);
    try t.expectEqual(null, try view.active(null, 1, @splat(0)));
    for ([_]usize{ 0, 8, 9, 20, 21 }) |offset| {
        raw[offset] ^= 0xff;
        try expectError(error.InvalidEnvelope, decode(raw));
        raw[offset] ^= 0xff;
    }
    try expectError(error.InvalidEnvelope, decode(raw[0 .. raw.len - 1]));
}

test "import binds the snapshot direction to a usable profile on this pack" {
    const t = std.testing;
    const d: Descriptor = .{ .rows = "kv", .has_tools = false, .hash = 42, .strength = 0.75 };
    var profiles = [_]ablation.Profile{.{ .name = "axis", .direction = &.{ 1, 0 }, .hash = 42 }};
    var reg: ablation.Registry = .{ .arena = .init(t.allocator), .profiles = &profiles, .key_digest = @splat(0) };
    defer reg.arena.deinit();
    const a = (try d.active(&reg, 2, @splat(0))).?;
    try t.expectEqual(d.hash, a.hash);
    try t.expectEqual(d.strength, a.strength);
    try expectError(error.IdentityMismatch, d.active(null, 2, @splat(0)));
    try expectError(error.IdentityMismatch, d.active(&reg, 3, @splat(0)));
    try expectError(error.IdentityMismatch, d.active(&reg, 2, @splat(1)));
    profiles[0].refused = "bad profile";
    try expectError(error.IdentityMismatch, d.active(&reg, 2, @splat(0)));
}

test "Sushi peer snapshot round trip preserves model, tokens and KV rows and rejects corruption" {
    const t = std.testing;
    const transfer = @import("../cache_transfer.zig");
    const kv = [_]u8{ 0xff, 0, 0x33, 0x57, 0x20 };
    const tokens = [_]u32{ 19, 0xf312 };
    const id: transfer.Identity = .{ .pack_identity = @splat(9), .settings_key = @splat(16) };
    const payload = try encode(t.allocator, &kv, true, null);
    defer t.allocator.free(payload);
    const wire = try transfer.encode(t.allocator, id, &tokens, payload);
    defer t.allocator.free(wire);
    const imported = try transfer.decode(wire, id);
    try t.expectEqual(tokens.len * 4, imported.token_bytes.len);
    for (tokens, 0..) |token, i| try t.expectEqual(token, imported.token(i));
    const decoded = try decode(imported.payload);
    try t.expectEqualSlices(u8, &kv, decoded.rows);
    try t.expect(decoded.has_tools);
    wire[wire.len - 33] ^= 1;
    try t.expectError(error.BadChecksum, transfer.decode(wire, id));
}
